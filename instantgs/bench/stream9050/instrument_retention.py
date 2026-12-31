"""Enable historical alternatives ONLY on an isolated, prepared replay scratch tree."""
import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('scratch', type=Path)
parser.add_argument('stage', choices=('votes', 'depth', 'radius', 'recovery'))
args = parser.parse_args()
root = args.scratch.resolve()
cpp = root / 'entry/src/main/cpp/runtime'
if (root / '.git').exists() or 'studio_stream60' not in (
        root / 'entry/src/main/ets/services/StudioStore.ets').read_text(encoding='utf8'):
    raise ValueError('Prepare the isolated replay copy first')


def patch(path, *edits):
    text = path.read_text(encoding='utf8')
    for old, new in edits:
        if text.count(old) != 1:
            raise ValueError((path, old))
        text = text.replace(old, new)
    path.write_text(text, encoding='utf8', newline='\n')


patch(cpp/'instantgs_mobile.cpp',
      ('const bool retainLive=quickLive && j.name.find("_RETAIN")!=std::string::npos;',
       'const int retainLive=quickLive ? knob("_GUARD",99) : 0;'),
      ('n<24?80:n<32?128:', 'n<24?knob("_EARLY",96,80):n<32?128:'))
patch(cpp/'vk_igs/igs_online.inl',
      ('bool inject,bool retain)', 'bool inject,int retain)'),
      ('RetainLive(states,now,common,report)', 'RetainLive(states,now,common,report,retain,count)'))

# Keep projection and image sampling shared with production. Remove branches
# that were absent from the first two builds to preserve their work per point.
file = cpp/'vk_igs/igs_retention.inl'
changes = [
    ('const std::vector<IgsGaussGpu>& states,', 'std::vector<IgsGaussGpu>& states,'),
    ('std::ostringstream& report)', 'std::ostringstream& report,int mode,size_t count)'),
    ('nearMismatch=0,broad=0;', 'nearMismatch=0,broad=0,space=0,fit=0;'),
    ('nearMismatch+=o.mismatch;', '''nearMismatch+=o.mismatch;
            space=std::max(space,o.space);
            fit=std::max(fit,o.space*o.match);'''),
    ('ranks[i]=a+(bonus-.10f*penalty);', '''float base=.35f*space*(.6f+.4f*vis)*(.55f+.45f*(.6f*best+.4f*second));
        float simple=.40f*space+.045f*vis+.035f*second;
        if(mode==1 || mode==2 || mode==4 || mode==7)
            bonus=((mode&1) ? .12f*vis:0.f)+((mode&2) ? .20f*second:0.f)+((mode&4) ? .28f*space:0.f);
        if(mode==8)bonus=(.16f+.55f*fit)*(second*(.4f+.6f*vis));
        if(mode==11)bonus=base;
        if(mode==12)bonus=simple;
        if(mode==13 || mode==30 || mode==32)bonus=base-.12f*penalty;
        if(mode==14)bonus=simple-.12f*penalty;
        if(mode==22 || mode==31 || mode==33)bonus-=.10f*penalty;
        ranks[i]=a+bonus;''')]
if args.stage in ('votes','depth'):
    changes += [
        ('float radius=std::max(g.pSigma[3],std::max(g.axes[0],g.axes[1]))*view.fx/p.z;', ''),
        ('row[i].width=std::min(1.f,radius*.25f);', ''),
        ('broad=std::max(broad,o.width*o.space*(.7f+.3f*o.match));', ''),
        (',width=0;', ';')]
if args.stage == 'votes':
    changes += [(',depth(side*side+1)', ''), ('depth[bin]+=p.z*g.colorAlpha[3];', ''),
                ('row[i].z=p.z;', ''), (',z=0,mismatch=0;', ';'),
                ('o.mismatch=total>2.f && o.z*total<.75f*depth[o.cell]?1.f-o.match:0.f;', ''),
                ('nearMismatch+=o.mismatch;', '')]
if args.stage == 'recovery':
    changes += [('int matched=0,seen=0;', 'std::vector<float> trustMask(n); int matched=0,seen=0;'),
                ('matched+=second>.25f;', 'trustMask[i]=second*(.6f+.4f*vis); matched+=second>.25f;'),
                ('    report<<R"(,"match2":)"', '''    std::vector<uint32_t> ids(n);
    std::iota(ids.begin(),ids.end(),0u);
    std::nth_element(ids.begin(),ids.begin()+count,ids.end(),[&](auto u,auto v){return ranks[u]<ranks[v];});
    TrainFor(samples,[&](int k,int){
        auto* row=obs.data()+k*n;
        std::vector<float> loss(side*side+1);
        for(size_t j=0;j<count;++j) {
            auto i=ids[j];
            if(row[i].cell)loss[row[i].cell]+=states[i].colorAlpha[3];
        }
        for(int i=0;i<n;++i) {
            auto& o=row[i];
            if(!o.cell)continue;
            float removed=loss[o.cell];
            float rest=std::max(0.f,4.f/o.space-4.f-removed);
            o.width=(1.f-o.mismatch)*o.match*std::min(.6f,removed/(rest+1.f));
        }
    });
    int restored=0;
    for(size_t j=count;j<ids.size();++j) {
        auto i=ids[j];
        auto& g=states[i];
        float recovery=0;
        for(int k=0;k<samples;++k)recovery=std::max(recovery,obs[k*n+i].width);
        float rate=(mode>=32?1.5f:.75f)*recovery*trustMask[i];
        if(rate>0.f && g.colorAlpha[3]<.90f) {
            float a=g.colorAlpha[3];
            g.colorAlpha[3]=a+rate*a*(1.f-a);
            if(g.corr[2]>0.f)g.corr[2]+=rate*g.corr[2]*(1.f-g.corr[2]);
            ++restored;
        }
    }
    report<<R"(,"recovered":)"<<restored;
    report<<R"(,"match2":)"''')]
patch(file, *changes)
