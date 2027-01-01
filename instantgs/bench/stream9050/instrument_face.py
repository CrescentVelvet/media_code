"""Add read-only ROI probes to the isolated replay HAP only."""
import json
from pathlib import Path
import sys

project = Path(sys.argv[1]).resolve()
entry = project/'entry/src/main'
if (project/'.git').exists() or 'studio_stream60' not in (entry/'ets/services/StudioStore.ets').read_text(encoding='utf8'):
    raise ValueError('Prepare an isolated capture replay first')
runtime = entry/'cpp/runtime'
boxes = json.loads((Path(__file__).with_name('face_schedule')/'train_boxes.json').read_bytes())


def patch(name, edits):
    path = runtime/name
    text = path.read_text(encoding='utf8')
    for before, after in edits:
        if text.count(before) != 1:
            raise ValueError((name, before))
        text = text.replace(before, after)
    path.write_text(text, encoding='utf8', newline='\n')


# B_TILE_GRAD holds the PRE-event bank after ApplyDensity swaps the buffers.
# Reconstruct the exact tie breaks of K_DENS_APPLY in original row order.
patch('vk_igs/igs_vk_trainer.h', [('    struct DensityResult {', r'''
    template<typename Fn>
    bool AuditRows(uint32_t n,Fn observe) {
        if(!bank_ || !InvalidateWhole(bufs_[B_TILE_GRAD]) || !InvalidateWhole(bufs_[B_SLOTS]))return false;
        const auto* key=static_cast<const uint32_t*>(bufs_[B_SLOTS].mapped);
        const auto* meta=static_cast<const uint32_t*>(bufs_[B_TILE_META].mapped)+OverflowIndex()+5u;
        const auto* old=static_cast<const unsigned char*>(bufs_[B_TILE_GRAD].mapped);
        uint32_t tieA=0,tieB=0;
        for(uint32_t i=0;i<n;++i) {
            uint32_t k=key[i];
            bool dead=k==0xffffffffu;
            bool recycle=!dead && ((k>=0x80000000u && k<meta[5]) || (k==meta[5] && ++tieB<=meta[6]));
            bool split=k<meta[3] || (k==meta[3] && ++tieA<=meta[4]);
            float p[3];
            std::memcpy(p,old+16u*((i/32u)*32u*22u+i%32u),sizeof(p));
            observe(p,dead,recycle,split);
        }
        return true;
    }
    struct DensityResult {''')])


def rows(case):
    return '{'+','.join('{'+','.join(f'{v:.6f}f' for v in b)+'}' for b in boxes[case]['boxes'])+'}'


roi = r'''
// Diagnostic only. No path from boxes to rankings, loss or scheduling.
struct AuditBox {float left,top,w,h;};
static const AuditBox trainRoi[3][40]={TRAIN_BOXES};
static int faceSet(const std::string& tag) {
    if(tag.find("_FACETRACE")==std::string::npos)return -1;
    return tag.find("_CASE004")!=std::string::npos?0:tag.find("_CASE034")!=std::string::npos?1:
           tag.find("_CASE037")!=std::string::npos?2:-1;
}

struct FaceFrustum {
    const std::vector<View>& cameras;
    const AuditBox* boxes;
    int refs[5]{},count=0;
    FaceFrustum(const std::vector<View>& views,int fixture):cameras(views),boxes(trainRoi[fixture]) {
        // Sample up to five detected training cameras from the current
        // prefix's second half. Require two hits >=3 camera indices apart.
        int available[40],size=0;
        for(int i=int(views.size())/2;i<int(views.size());++i)
            if(boxes[i].w>0 && boxes[i].h>0)available[size++]=i;
        count=std::min(5,size);
        if(count>=2)for(int i=0;i<count;++i)refs[i]=available[i*(size-1)/(count-1)];
    }
    bool hit(const float* xyz) const {
        int first=-1;
        for(int k=0;k<count;++k) {
            int i=refs[k];
            const auto& b=boxes[i];
            const auto& v=cameras[i];
            V p=v.camera({xyz[0],xyz[1],xyz[2]});
            if(p.z<=.01f)continue;
            float x=(v.fx*p.x/p.z+v.cx)/W,y=(v.fy*p.y/p.z+v.cy)/W;
            if(x>=b.left && x<b.left+b.w && y>=b.top && y<b.top+b.h) {
                if(first<0)first=i;
                else if(i-first>=3)return true;
            }
        }
        return false;
    }
};
'''.replace('TRAIN_BOXES', ',\n'.join(rows(c) for c in ('004','034','037')))

guard = 'struct LiveFaceGuard' in (runtime/'vk_igs/igs_online.inl').read_text(encoding='utf8')
args = 'const LiveFaceGuard& faceGuard,int shield' if guard else 'bool parallelCopy,bool layers'
call = 'faceGuard,locked?shield:0' if guard else 'parallelCopy,splitLive'
patch('vk_igs/igs_online.inl', [
    ('#include "igs_retention.inl"', '#include "igs_retention.inl"\n'+roi),
    (args + ') {', args + ',int fixture) {'),
    ('            for(size_t i=0;i<count;++i) {\n                const auto& g=candidates[i];', r'''
            if(fixture>=0) {
                FaceFrustum roi(now,fixture);
                int prior=0,evicted=0,born=0;
                for(auto& g:states)prior+=roi.hit(g.pSigma);
                for(size_t i=0;i<count;++i) {
                    evicted+=roi.hit(states[replaced[i]].pSigma);
                    auto p=ToGpu(candidates[i]);
                    born+=roi.hit(p.pSigma);
                }
                report<<R"(,"facePrior":)"<<prior<<R"(,"faceEvict":)"<<evicted<<R"(,"faceNew":)"<<born;
            }
            for(size_t i=0;i<count;++i) {
                const auto& g=candidates[i];''')
])

patch('instantgs_mobile.cpp', [
    ('    std::ostringstream streamLog;', '''    const int fixture=faceSet(j.name);
    std::ostringstream faceHistory;
    std::ostringstream streamLog;'''),
    (call + '))', call + ',fixture))'),
    ('                    model.densityAdded+=int(moved.added);', r'''
                    if(fixture>=0) {
                        if(!locked)return fail("ROI needs locked prefixes");
                        FaceFrustum roi(views,fixture);
                        uint32_t dead=0,recycled=0,split=0;
                        int face=0,cut=0,removed=0,divided=0;
                        if(!vkTrainer->AuditRows(liveNow,[&](const float* xyz,bool d,bool e,bool s) {
                            dead+=d; recycled+=e; split+=s;
                            if(!roi.hit(xyz))return;
                            ++face;cut+=d;removed+=e;divided+=s;
                        }) || dead!=moved.pruned || recycled!=moved.replaced || split!=moved.added+recycled)
                            return fail("Density accounting mismatch");
                        faceHistory<<(gpuEvents?",":"")<<'['<<sn<<','<<n<<','<<face<<','<<cut<<','<<removed<<','<<divided<<']';
                    }
                    model.densityAdded+=int(moved.added);'''),
    ('    if(online)r<<R"(,"stream":[)"', '''    if(fixture>=0)r<<R"(,"faceHistory":[)"<<faceHistory.str()<<']';
    if(online)r<<R"(,"stream":[)"''')
])
