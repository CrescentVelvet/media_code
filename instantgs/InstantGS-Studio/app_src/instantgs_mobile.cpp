// Experimental mobile optimizer. SH1, multiscale RGB loss, optional CPU ellipsoids and higher SH.
// A band owns its pixels. It accumulates projected derivatives in a private
// list so the backward pass needs no floating-point atomics.
#include "instantgs_mobile.h"
#include "vk_igs/igs_visit_budget.h"
#ifndef IGS_STANDALONE
#include "gs_npu_common.h"
#endif
#ifndef IGS_REPLAY
#include "gs_renderer.h"
#include "gs_pipeline.h"
#include "gs_ar_capture.h"
#endif
#include "vk_igs/igs_vk_forward.h"
#include "vk_igs/igs_vk_trainer.h"
#if defined(IGS_NNRT_PROBE) && !defined(IGS_CANN_PROBE)
#define IGS_ENABLE_MOMENT_NPU
#include "vk_igs/igs_nnrt_moments.h"
#endif
#include <atomic>
#include <chrono>
#include <future>
#include <thread>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <ctime>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define IGS_HAS_NEON 1
#else
#define IGS_HAS_NEON 0
#endif
#include <memory>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <iomanip>
#include <sstream>
#include <sys/stat.h>
#include <vulkan/vulkan.h>

namespace loopgs::igs {
namespace {
constexpr int W = Side, Band = 14, Threads = 8;

// The shared pool only waits for threads dispatched to the current call.
// In particular, a six-band 84x84 image followed by an eight-worker pass
// must not leave two late observers of an earlier generation. Use a fixed
// participant count. The two extra workers do no pixel work but acknowledge
// the same barrier as the others. Retain cyclic, deterministic ownership.
template<class Fn> inline void TrainFor(int n,Fn&& fn) {
    if (n<=1) { if (n==1) fn(0,0); return; }
    ParallelForCommon(Threads,std::max(Threads,n),[&](int i,int tid) {
        if (i<n) fn(i,tid);
    });
}
std::mutex inputMutex;
Input pending;
std::atomic<bool> cancelled{false}, busy{false};
#ifndef IGS_STANDALONE
// No waiting for compilation on the UI or training thread.
struct WarmTask {
    napi_async_work work=nullptr;
    bool prepare=false;
    unsigned generation=0;
    std::unique_ptr<IgsVkTrainer> release;
};
std::mutex warmMutex;
std::unique_ptr<IgsVkTrainer> warmDevice;
unsigned warmGeneration=0;
bool warming=false;
double warmMs=0;
#endif
struct Job {
    std::string work, scene, name, result;
#ifdef IGS_REPLAY
    std::string testFile;
    double replayStartMs=0;
#endif
#ifndef IGS_STANDALONE
    napi_deferred deferred{};
    napi_async_work handle{};
#endif
};
struct V {
    float x, y, z;
    V operator+(V v) const { return {x+v.x, y+v.y, z+v.z}; }
    V operator-(V v) const { return {x-v.x, y-v.y, z-v.z}; }
    V operator*(float s) const { return {x*s,y*s,z*s}; }
    V operator*(V v) const { return {x*v.x,y*v.y,z*v.z}; }
    V &operator+=(V v) { x+=v.x; y+=v.y; z+=v.z; return *this; }
    float dot(V v) const { return x*v.x+y*v.y+z*v.z; }
};
struct View {
    V right, down, z, eye;
    float fx, fy, cx, cy;
    std::vector<V> hi, lo, quarter;
    void makeQuarter() {
        constexpr int w=W/2;
        static_assert((W/4)%Band==0,"quarter resolution must contain whole bands");
        quarter.resize(w*w/4);
        for (int y=0;y<w;y+=2) for (int x=0;x<w;x+=2) {
            int i=y*w+x;
            quarter[(y/2)*(w/2)+x/2]=(lo[i]+lo[i+1]+lo[i+w]+lo[i+w+1])*.25f;
        }
    }
    V camera(V p) const {
        V d = p-eye;
        return {right.dot(d), down.dot(d), z.dot(d)};
    }
    V ray(float u, float v) const {
        return right*((u-cx)/fx) + down*((v-cy)/fy) + z;
    }
    void init(const CameraPose &c, const std::vector<uint8_t> &rgb) {
        auto axis = [&](int i) { return V{c.c2w[i],c.c2w[i+4],c.c2w[i+8]}; };
        right=axis(0); down=axis(1); z=axis(2); eye=axis(3);
        fx=c.K[0]; fy=c.K[4]; cx=c.K[2]; cy=c.K[5];
        hi.resize(W*W); lo.resize(W*W/4);
        for (int i=0; i<W*W; ++i)
            hi[i]=V{float(rgb[3*i]),float(rgb[3*i+1]),float(rgb[3*i+2])}*(1.f/255);
        for (int y=0; y<W; y+=2) for (int x=0; x<W; x+=2) {
            int i=y*W+x;
            lo[(y/2)*(W/2)+x/2]=(hi[i]+hi[i+1]+hi[i+W]+hi[i+W+1])*0.25f;
        }
    }
};

// Both area filters cover three input pixels per axis. The first and
// last overlap depend on the phase of the rational sampling grid.
template<int side,int unit> static bool LoadDetail(const std::string& path,std::vector<uint8_t>& out) {
    constexpr int src=1008, span=2*unit+1;
    static_assert(side*span==src*unit);
    FILE* fp=std::fopen(path.c_str(),"rb");
    if(!fp)return false;
    uint32_t header[4]{};
    std::vector<uint8_t> raw(src*src*3);
    bool ok=std::fread(header,sizeof(header),1,fp)==1 && header[0]==0x31424752u &&
        header[1]==src && header[2]==src && header[3]==3 &&
        std::fread(raw.data(),1,raw.size(),fp)==raw.size();
    std::fclose(fp);
    if(!ok)return false;
    int w[unit][3];
    for(int i=0;i<unit;++i) {w[i][0]=unit-i; w[i][1]=unit; w[i][2]=1+i;}
    out.resize(side*side*3);
    for(int y=0;y<side;++y)for(int x=0;x<side;++x) {
        const uint8_t* p=raw.data()+3*((span*y/unit)*src+span*x/unit);
        const auto& wx=w[x%unit];
        const auto& wy=w[y%unit];
        for(int c=0;c<3;++c) {
            int sum=0;
            for(int j=0;j<3;++j) {
                const auto* q=p+3*j*src+c;
                sum+=wy[j]*(wx[0]*q[0]+wx[1]*q[3]+wx[2]*q[6]);
            }
            out[3*(y*side+x)+c]=uint8_t((sum+span*span/2)/(span*span));
        }
    }
    return true;
}

// Only points observed by this camera certify a surface. A single occupied
// cell, or empty space behind the nearest surface, gives no evidence.
static IgsVkTrainer::GuardView GuardCamera(const View& v,const Input& input,size_t id,int& cells) {
    static_assert(W==336);
    IgsVkTrainer::GuardView out{};
    out.right={v.right.x,v.right.y,v.right.z,v.fx};
    out.down={v.down.x,v.down.y,v.down.z,v.fy};
    out.z={v.z.x,v.z.y,v.z.z,v.cx};
    out.eye={v.eye.x,v.eye.y,v.eye.z,v.cy};
    if(id>=input.observed.size())return out;
    float grid[11][11]{};
    int valid=0;
    for(int index:input.observed[id]) {
        if(size_t(index)>=input.landmarks.size())continue;
        const auto& p=input.landmarks[index];
        V q=v.camera({p[0],p[1],p[2]});
        if(!(q.z>0.f))continue;
        float x=v.fx*q.x/q.z+v.cx, y=v.fy*q.y/q.z+v.cy;
        if(!(x>=0 && y>=0 && x<W && y<W))continue;
        float& z=grid[int(y)/32][int(x)/32];
        if(!z || q.z<z)z=q.z;
        ++valid;
    }
    if(valid<16)return out;
    for(int y=0;y<11;++y) for(int x=0;x<11;++x) {
        int count=0;
        float nearest=0;
        for(int j=std::max(0,y-1);j<=std::min(10,y+1);++j)
            for(int i=std::max(0,x-1);i<=std::min(10,x+1);++i) if(grid[j][i]>0) {
                if(!count++ || grid[j][i]<nearest)nearest=grid[j][i];
            }
        if(count>=2) { out.depth[11*y+x]=nearest; ++cells; }
    }
    return out;
}

// A crop targets an adjacent finer pyramid level. Projection and its
// adjoint multiply the camera intrinsics by width/W. Encode the doubled
// focal length and the principal point change in the uploaded camera only.
struct TrainCrop {
    static void fill(const View& v,int width,int x0,int y0,IgsTrainViewGpu& t,IgsFloat4* dst) {
        const auto& pixels=width==W/2?v.hi:v.lo;
        t.intr[0]=2.f*v.fx; t.intr[1]=2.f*v.fy;
        t.intr[2]=2.f*v.cx-float(x0*W/width);
        t.intr[3]=2.f*v.cy-float(y0*W/width);
        for(int y=0;y<width;++y) {
            const V* row=pixels.data()+(y+y0)*(2*width)+x0;
            for(int x=0;x<width;++x) {
                V p=row[x];
                *dst++={p.x,p.y,p.z,0.f};
            }
        }
    }
    static uint32_t hash(uint32_t x) {
        x^=x>>16u; x*=0x7feb352du; x^=x>>15u; x*=0x846ca68bu;
        return x^(x>>16u);
    }
};

struct Gaussian {
    V p, color;
    float sigma, alpha;
    V sh[3]{};                 // SH1: sh[0]=R, sh[1]=G, sh[2]=B (3 coeffs in xyz)
    float m[19]{}, v[19]{};    // xyz, color, sigma, alpha, 9 SH, sigmaY/Z
    float corr1=0, corr2=0;    // Adam bias correction accumulators
    V intervalGrad{};
    float score=0, intervalScore=0, maxScreenSigma=0;
    int vis=0, intervalVis=0;
    bool everVisible=false;
    float sigmaY=0, sigmaZ=0; // sigma is the first principal scale.
    int slot=-1; // Shared row index for optional high-order SH and orientations.
};

// One-time spatial order before creating the rotation/optimizer arrays.
// Discard the outer 1% only when defining the quantizer. Every seed is
// retained, with deterministic ID tie breaks even in clamped cells.
static auto BySeedScore(const std::vector<Gaussian>& gaussians) {
    return [&gaussians](uint32_t a,uint32_t b){
        float x=gaussians[a].score,y=gaussians[b].score;
        return x==y?a<b:x>y;
    };
}

static std::vector<uint32_t> RankByPosition(std::vector<Gaussian>& gaussians,bool cells) {
    if(gaussians.size()<2) return {};
    std::vector<uint32_t> key(gaussians.size());
    auto spread=[](uint32_t v) {
        v=(v|(v<<16))&0x030000ffu;
        v=(v|(v<<8))&0x0300f00fu;
        v=(v|(v<<4))&0x030c30c3u;
        v=(v|(v<<2))&0x09249249u;
        return v;
    };
    std::vector<float> values(key.size());
    for(int dim=0;dim<3;++dim) {
        auto coord=[dim](const V& v){return dim==0?v.x:dim==1?v.y:v.z;};
        for(size_t i=0;i<key.size();++i) {
            float x=coord(gaussians[i].p);
            if(!std::isfinite(x)) return {};
            values[i]=x;
        }
        size_t l=key.size()/100,r=key.size()-1-l;
        std::nth_element(values.begin(),values.begin()+l,values.end());
        float lo=values[l];
        std::nth_element(values.begin()+l+1,values.begin()+r,values.end());
        float span=values[r]-lo;
        if(!(span>0) || !std::isfinite(span)) continue;
        for(size_t i=0;i<key.size();++i) {
            float v=std::clamp((coord(gaussians[i].p)-lo)/span,0.f,1.f);
            key[i]|=spread(uint32_t(v*1023.f+.5f))<<dim;
        }
    }
    std::vector<uint32_t> order(gaussians.size());
    std::iota(order.begin(),order.end(),0u);
    // Three stable 10-bit radix passes. Move the large records only once.
    std::vector<uint32_t> tmp(order.size());
    for(uint32_t shift=0;shift<30u;shift+=10u) {
        uint32_t offset[1024]={};
        for(uint32_t i:order)++offset[(key[i]>>shift)&1023u];
        uint32_t first=0;
        for(auto& n:offset){uint32_t end=first+n;n=first;first=end;}
        for(uint32_t i:order)tmp[offset[(key[i]>>shift)&1023u]++]=i;
        order.swap(tmp);
    }
    // Optional selection from an oversampled training grid. First rank
    // observations within each coarse cell, then give diminishing weight to
    // duplicates. Raw photometric confidence is retained as a separate control.
    if(cells) {
        auto better=BySeedScore(gaussians);
        for(size_t a=0,b=0;a<order.size();a=b) {
            uint32_t cell=key[order[a]]>>9u;
            for(b=a+1;b<order.size() && (key[order[b]]>>9u)==cell;++b) {}
            std::copy(order.begin()+a,order.begin()+b,tmp.begin()+a);
            std::sort(tmp.begin()+a,tmp.begin()+b,better);
            for(size_t i=a;i<b;++i) gaussians[tmp[i]].score+=.55f/(1.f+float(i-a));
        }
    }
    return order;
}

// The quota depends on the resident count after the last density event.
// Keep the original stable spatial order until that count is known.
static void KeepRanked(std::vector<Gaussian>& gaussians,size_t keep,std::vector<uint32_t> order) {
    if(order.empty())return;
    if(keep && keep<order.size()) {
        auto better=BySeedScore(gaussians);
        auto tmp=order;
        std::nth_element(tmp.begin(),tmp.begin()+keep,tmp.end(),better);
        std::vector<uint8_t> chosen(order.size());
        for(size_t i=0;i<keep;++i) chosen[tmp[i]]=1;
        order.erase(std::remove_if(order.begin(),order.end(),[&](uint32_t i){return !chosen[i];}),order.end());
    }
    std::vector<Gaussian> sorted;
    sorted.reserve(order.size());
    for(uint32_t i:order) {
        sorted.push_back(gaussians[i]);
        if(keep) sorted.back().score=0.f;
    }
    gaussians.swap(sorted);
}

void OrderByPosition(std::vector<Gaussian>& gaussians,size_t keep=0,bool cells=false) {
    auto order=RankByPosition(gaussians,cells && keep && keep<gaussians.size());
    KeepRanked(gaussians,keep,std::move(order));
}

IgsGaussGpu ToGpu(const Gaussian &g) {
    IgsGaussGpu s{};
    s.pSigma[0]=g.p.x; s.pSigma[1]=g.p.y; s.pSigma[2]=g.p.z; s.pSigma[3]=g.sigma;
    s.colorAlpha[0]=g.color.x; s.colorAlpha[1]=g.color.y; s.colorAlpha[2]=g.color.z; s.colorAlpha[3]=g.alpha;
    for (int c=0;c<3;++c) {
        s.sh[c][0]=g.sh[c].x; s.sh[c][1]=g.sh[c].y; s.sh[c][2]=g.sh[c].z;
    }
    s.stats0[0]=g.score; s.stats0[1]=g.intervalScore; s.stats0[2]=g.maxScreenSigma;
    s.intervalGrad[0]=g.intervalGrad.x; s.intervalGrad[1]=g.intervalGrad.y; s.intervalGrad[2]=g.intervalGrad.z;
    s.flags[0]=uint32_t(std::max(0,g.vis)); s.flags[1]=uint32_t(std::max(0,g.intervalVis));
    s.flags[2]=g.everVisible?1u:0u; s.flags[3]=0u;
    for (int k=0;k<18;++k) { s.m[k]=g.m[k]; s.v[k]=g.v[k]; }
    s.corr[0]=g.corr1; s.corr[1]=g.corr2;
    s.axes[0]=g.sigmaY; s.axes[1]=g.sigmaZ; s.axes[2]=g.m[18]; s.axes[3]=g.v[18];
    s.quat[0]=1.f;
    return s;
}

Gaussian FromGpu(const IgsGaussGpu &s) {
    Gaussian g;
    g.p={s.pSigma[0],s.pSigma[1],s.pSigma[2]}; g.sigma=s.pSigma[3];
    g.color={s.colorAlpha[0],s.colorAlpha[1],s.colorAlpha[2]}; g.alpha=s.colorAlpha[3];
    for (int c=0;c<3;++c) g.sh[c]={s.sh[c][0],s.sh[c][1],s.sh[c][2]};
    g.score=s.stats0[0]; g.intervalScore=s.stats0[1]; g.maxScreenSigma=s.stats0[2];
    g.intervalGrad={s.intervalGrad[0],s.intervalGrad[1],s.intervalGrad[2]};
    g.vis=int(s.flags[0]); g.intervalVis=int(s.flags[1]); g.everVisible=s.flags[2]!=0u;
    for (int k=0;k<18;++k) { g.m[k]=s.m[k]; g.v[k]=s.v[k]; }
    g.corr1=s.corr[0]; g.corr2=s.corr[1];
    g.sigmaY=s.axes[0]; g.sigmaZ=s.axes[1]; g.m[18]=s.axes[2]; g.v[18]=s.axes[3];
    return g;
}

float Med(std::vector<float> &a) {
    auto m=a.begin()+a.size()/2;
    std::nth_element(a.begin(),m,a.end());
    return *m;
}

float Sad(V a, V b) {
    V d=a-b;
    return std::abs(d.x)+std::abs(d.y)+std::abs(d.z);
}

// Multi-baseline stereo from training views only. The narrowest two
// baselines alone can be ambiguous along an occluder or a flat surface.
// Search a broad inverse-depth interval at half resolution, then refine
// two competing local minima with subpixel samples and a colour patch.
struct StereoSeed {
    struct Target {const View* view; V a,b;};
    static V bilinear(const V* rgb,int stride,int at,float u,float v) {
        auto row=[&](int i){return rgb[i]+(rgb[i+1]-rgb[i])*u;};
        V a=row(at);
        return a+(row(at+stride)-a)*v;
    }
    static float depth(const View &ref,int x,int y,V ray,float prior,
                       const std::vector<View>& views,const std::vector<int>& nearby,
                       float& finalCost) {
        std::array<Target,5> cameras{};
        size_t r=0;
        V nearOffset=views[nearby[1]].eye-ref.eye;
        float disparity=ref.fx*std::sqrt(nearOffset.dot(nearOffset))/prior;
        const int shortSet[]={0,1,2,3,4};
        const int longSet[]={0,1,3,5,8};
        for(int j=0;j<5;++j) {
            int k=disparity<32?longSet[j]:shortSet[j];
            const auto& v=views[nearby[std::min(k,int(nearby.size())-1)]];
            V a={ray.dot(v.right),ray.dot(v.down),ray.dot(v.z)};
            cameras[r++]={&v,a,v.camera(ref.eye)*(1.f/prior)};
        }
        int at=y*W+x;
        V color=ref.hi[at];
        V low=ref.lo[(y/2)*(W/2)+x/2];
        auto evaluate=[&](float inv,bool fine) {
            float sum=0,largest=0,next=0;
            for (const auto& c:cameras) {
                const View& v=*c.view;
                V q=c.a+c.b*inv;
                float cost=.95f;
                if(q.z>.01f*inv/prior) {
                    float u=v.fx*q.x/q.z+v.cx, w=v.fy*q.y/q.z+v.cy;
                    if(!fine) {
                        if(u>=0 && u<W && w>=0 && w<W) {
                            cost=Sad(low,v.lo[int(w*.5f)*(W/2)+int(u*.5f)]);
                        }
                    } else if(u>=1.5f && u<W-1.5f && w>=1.5f && w<W-1.5f) {
                        u-=.5f;w-=.5f;
                        int ix=int(u),iy=int(w),b=iy*W+ix;
                        u-=ix;w-=iy;
                        const V* hi=v.hi.data();
                        cost=.5f*Sad(color,bilinear(hi,W,b,u,w));
                        for(int p:{-W,-1,1,W})
                            cost+=.125f*Sad(ref.hi[at+p],bilinear(hi,W,b+p,u,w));
                    }
                }
                cost=std::min(cost,.95f);
                sum+=cost;
                next=std::max(next,std::min(largest,cost));
                largest=std::max(largest,cost);
            }
            // Trim one occluded camera, downweight the next worst.
            return sum-largest-.75f*next+.065f*std::abs(inv-1.f);
        };
        float score[49];
        float spacing=disparity<32?.04f:.03f;
        int best=0;
        for(int i=0;i<49;++i){
            score[i]=evaluate(1.f+(i-24)*spacing,false);
            if(score[i]<score[best]) best=i;
        }
        int other=24;
        float second=1e9f;
        for(int i=1;i<48;++i) if(std::abs(i-best)>=3 && score[i]<=score[i-1] &&
            score[i]<=score[i+1] && score[i]<second) {other=i;second=score[i];}
        float inv=1.f;
        finalCost=evaluate(inv,true);
        auto refine=[&](float center,float step,int n) {
            for(int i=-n;i<=n;++i) {
                float t=center+step*i;
                if(t<.035f || t>2.1f) continue;
                float v=evaluate(t,true);
                if(v<finalCost) {inv=t;finalCost=v;}
            }
        };
        refine(1.f+(best-24)*spacing,spacing*.25f,4);
        if(other!=best) refine(1.f+(other-24)*spacing,spacing*.25f,4);
        refine(inv,spacing*.0625f,3);
        // Match the confidence thresholds of the original two-camera SAD.
        finalCost*=1.45f;
        return prior/inv;
    }
};

// Alternative initializations for a posed sequence. The mobile record has
// XYZ only, so all colours come from projections into training RGB images.
// Restrict the quadratic 3-NN calculation to a bounded landmark sample.
void SeedTracks(const std::vector<View>& views,const std::vector<V>& points,
                std::vector<Gaussian>& result,float unit,bool tracks,bool hull) {
    if(points.size()<4) return;
    const int n=int(std::min<size_t>(points.size(),8192));
    std::vector<V> xyz(n);
    for(int i=0;i<n;++i) xyz[i]=points[size_t(i)*points.size()/n];
    if(tracks) {
        std::vector<Gaussian> seeds(n);
        TrainFor(n,[&](int i,int) {
            const V p=xyz[i];
            float d0=1e30f,d1=d0,d2=d0;
            for(int j=0;j<n;++j) if(j!=i) {
                V v=p-xyz[j];
                float d=v.dot(v);
                if(d<d2) {
                    d2=d;
                    if(d2<d1)std::swap(d2,d1);
                    if(d1<d0)std::swap(d1,d0);
                }
            }
            std::array<float,64> red{},green{},blue{};
            int votes=0;
            int nv=std::min(64,int(views.size()));
            for(int j=0;j<nv;++j) {
                const auto& v=views[(size_t(j)*(views.size()-1)+(nv-1)/2)/(nv-1)];
                V q=v.camera(p);
                if(q.z<.05f*unit) continue;
                float u=v.fx*q.x/q.z+v.cx-.5f,w=v.fy*q.y/q.z+v.cy-.5f;
                if(!(u>=0 && u<W-1 && w>=0 && w<W-1)) continue;
                int x=int(u),y=int(w);
                V col=StereoSeed::bilinear(v.hi.data(),W,y*W+x,u-x,w-y);
                red[votes]=col.x;green[votes]=col.y;blue[votes++]=col.z;
            }
            if(!votes) return;
            auto middle=[votes](auto& a) {
                auto m=a.begin()+votes/2;
                std::nth_element(a.begin(),m,a.begin()+votes);
                return *m;
            };
            float radius=std::sqrt((d0+d1+d2)/3.f);
            seeds[i]={p,{middle(red),middle(green),middle(blue)},
                      std::clamp(radius,.00035f*unit,.05f*unit),.20f};
        });
        for(auto& g:seeds)if(g.alpha>0)result.push_back(g);
    }
    if(!hull) return;
    // Same number of face samples and initial opacity as InstantGS.
    float lo[3]={xyz[0].x,xyz[0].y,xyz[0].z},hi[3]={lo[0],lo[1],lo[2]};
    for(V v:xyz) {
        float a[3]={v.x,v.y,v.z};
        for(int d=0;d<3;++d){lo[d]=std::min(lo[d],a[d]);hi[d]=std::max(hi[d],a[d]);}
    }
    constexpr int side=16;
    float r=((hi[0]-lo[0])+(hi[1]-lo[1])+(hi[2]-lo[2]))/(3*side);
    r=std::clamp(r,.00035f*unit,.05f*unit);
    for(int face=0;face<6;++face) for(int a=0;a<side;++a) for(int b=0;b<side;++b) {
        float p[3];
        int dim=face/2,i=(dim+1)%3,j=(dim+2)%3;
        p[dim]=(face&1)?hi[dim]:lo[dim];
        p[i]=lo[i]+float(a)/(side-1)*(hi[i]-lo[i]);
        p[j]=lo[j]+float(b)/(side-1)*(hi[j]-lo[j]);
        result.push_back({{p[0],p[1],p[2]},{.5f,.5f,.5f},r,.05f});
    }
}

// Coarse depth from the nearest BA point in the image, then a local
// inverse-depth search with two neighboring cameras. All views train.
void Seed(const std::vector<View> &views, const std::vector<V> &points,
          int index, std::vector<Gaussian> &out, bool spatial=false, bool wide=false, float seedBudget=72000.f,
          bool stereo=false,bool thin=false,bool faint=false,bool broad=false,bool rankSeeds=false,
          bool guardHorizon=false) {
    const View &ref=views[index];
    std::vector<V> samples;
    std::vector<float> depths;
    for (V p : points) {
        V q=ref.camera(p);
        if (q.z<=0.01f) continue;
        float u=ref.fx*q.x/q.z+ref.cx, v=ref.fy*q.y/q.z+ref.cy;
        if (u>=0 && u<W && v>=0 && v<W) {
            samples.push_back({u,v,q.z});
            depths.push_back(q.z);
        }
    }
    if (samples.size()<6) return;
    const float median=Med(depths);
    int n=int(views.size()), gap=std::max(1,n/9);
    int left=index>=gap ? index-gap : index+gap;
    int right=index+gap<n ? index+gap : index-gap;
    if (right==left) right=index<gap ? index+2*gap : index-2*gap;
    std::vector<int> neighbors;
    if (spatial) {
        for (int j=0;j<n;++j) if (j!=index) neighbors.push_back(j);
        auto distance=[&](int j) {
            V d=ref.eye-views[j].eye;
            return d.dot(d)/(median*median)+1.f-ref.z.dot(views[j].z);
        };
        std::stable_sort(neighbors.begin(),neighbors.end(),
                         [&](int a,int b){ return distance(a)<distance(b); });
        left=neighbors[0]; right=neighbors[1];
    }
    // For a large camera trajectory, spread the same order of seed budget
    // across all training images. Jitter the grid phase deterministically.
    const int stride=wide ? std::max(4,int(std::ceil(W*std::sqrt(n/seedBudget)))) : 4;
    // Use the second neighbor's baseline as a parallax proxy. Keep the
    // tail intact while the estimate is above two pixels.
    float horizon=0;
    if(guardHorizon && spatial && stereo) {
        V delta=views[right].eye-ref.eye;
        horizon=std::max(8.f*median,.5f*ref.fx*std::sqrt(delta.dot(delta)));
    }
    const int xStart=wide ? 1+(index*37+3)%stride : 2;
    const int yStart=wide ? 1+(index*53+7)%stride : 2;
    out.reserve(W*W/(stride*stride));
    for (int y=yStart; y<W-1; y+=stride) for (int x=xStart; x<W-1; x+=stride) {
        float best=1e9f, depth=median;
        for (V s : samples) {
            float d=(x-s.x)*(x-s.x)+(y-s.y)*(y-s.y);
            if (d<best && s.z>median*.2f && s.z<median*4) { best=d; depth=s.z; }
        }
        V ray=ref.ray(x+.5f,y+.5f);
        float cost=1e9f, chosen=depth;
        const int at=y*W+x;
        if(stereo && neighbors.size()>=5) {
            chosen=StereoSeed::depth(ref,x,y,ray,depth,views,neighbors,cost);
        } else for (int t=-9; t<=12; ++t) {
            float z=depth/(1+t*.06f);
            V world=ref.eye+ray*z;
            float loss=.012f*std::abs(t);
            for (int j : {left,right}) {
                const View &other=views[j];
                V p=other.camera(world);
                if (p.z<=.01f) { loss+=1; continue; }
                int u=int(other.fx*p.x/p.z+other.cx), v=int(other.fy*p.y/p.z+other.cy);
                if (u<1 || u>=W-1 || v<1 || v>=W-1) { loss+=1; continue; }
                int b=v*W+u;
                float e=Sad(ref.hi[at],other.hi[b]);
                for (int k : {-W,-1,1,W}) e+=.35f*Sad(ref.hi[at+k],other.hi[b+k]);
                loss+=std::min(e,1.f);
            }
            if (loss<cost) { cost=loss; chosen=z; }
        }
        // Single-view guesses on occlusion boundaries become floating dots.
        // Require support outside the two views used for depth search.
        V world=ref.eye+ray*chosen;
        int support=0;
        for (int k=1;k<n && support<2;++k) {
            int j=spatial ? neighbors[k-1] : index+(k%2 ? (k+1)/2 : -k/2);
            if (j<0 || j>=n || j==left || j==right) continue;
            const auto &other=views[j];
            V p=other.camera(world);
            if (p.z<=.01f) continue;
            float u=other.fx*p.x/p.z+other.cx, v=other.fy*p.y/p.z+other.cy;
            if (u>=0 && u<W && v>=0 && v<W &&
                Sad(ref.hi[at],other.hi[int(v)*W+int(u)])<.24f) ++support;
        }
        if (wide) {
            if (!support && cost>1.f) continue;
            bool confident=cost<.55f && support;
            float radius=std::min(thin?1.85f:broad?5.25f:3.5f,.48f*stride);
            float opacity=faint?(confident?.16f:.06f):(confident?.55f:.22f);
            // Match on the original rays first. Map the far tail smoothly
            // into [horizon, 2*horizon) and preserve its angular radius.
            if(horizon>0 && chosen>horizon) {
                chosen=horizon*(2.f-horizon/chosen);
                world=ref.eye+ray*chosen;
            }
            out.push_back({world,ref.hi[at],chosen*radius/ref.fx,opacity});
            out.back().slot=index;
            if(rankSeeds) {
                float edge=Sad(ref.hi[at-W],ref.hi[at+W])+Sad(ref.hi[at-1],ref.hi[at+1]);
                out.back().score=.55f/(1.f+cost*2.f)+.1f*support+.25f*std::min(1.f,edge);
            }
        } else {
            if (support==0 || (cost>1.f && support<2)) continue;
            out.push_back({world,ref.hi[at],chosen*1.75f/ref.fx,cost<.45f?.36f:.16f});
        }
    }
}

constexpr float kShC1 = 0.4886025119029199f;
constexpr float kSsimC1 = 0.0001f;
constexpr float kSsimC2 = 0.0009f;
constexpr float kSsimEdge = 0.384397341753f;
constexpr float kSsimSide = 0.307801329123f;
constexpr int kMaxGaussians = kTrainDenseGauss;

inline float SignF(float x) { return x > 0.f ? 1.f : (x < 0.f ? -1.f : 0.f); }
inline float CompOf(const V &v, int c) { return c == 0 ? v.x : (c == 1 ? v.y : v.z); }
inline void AddComp(V &v, int c, float x) {
    if (c == 0) v.x += x; else if (c == 1) v.y += x; else v.z += x;
}
inline void FinishSsim(float sx,float sy,float sxx,float syy,float sxy,
                       float &mx,float &my,float &da,float &db,float &dc) {
    float vx=std::max(0.f,sxx-sx*sx), vy=std::max(0.f,syy-sy*sy), vxy=sxy-sx*sy;
    float A=2.f*sx*sy+kSsimC1, B=2.f*vxy+kSsimC2;
    float C=sx*sx+sy*sy+kSsimC1, D=vx+vy+kSsimC2;
    float invC=1.f/C, invD=1.f/D;
    mx=sx; my=sy;
    da=(2.f*sy*C-2.f*sx*A)*invC*invC*B*invD;
    db=-A*B*invC*invD*invD;
    dc=2.f*A*invC*invD;
}

// Effective bbox radius factor from alpha: require alpha*exp(-0.5*d2) >= 0.003.
// Quantize alpha upward so the table never under-estimates the radius.
float RadiusFactorForAlpha(float alpha) {
    static const std::array<float,4096> table=[](){
        std::array<float,4096> t{};
        for (int q=0;q<4096;++q) {
            float hi=(q+1)/4096.f;
            if (hi<=0.003f) { t[q]=0.f; continue; }
            float d2=std::min(10.f, 2.f*std::log(hi/0.003f));
            t[q]=std::sqrt(std::max(0.f,d2));
        }
        return t;
    }();
    int q=std::min(4095,std::max(0,int(alpha*4096.f)));
    return table[q];
}

inline float FastExpNegHalfScalar(float d2) {
    // exp(-d2/2) on d2 in [0, ~40], degree-6 Horner after range reduction (~2 ULP).
    float x=-0.5f*d2;
    float n=std::nearbyint(x*1.4426950408889634f);
    float r=x-n*0.6931471805599453f;
    float p=1.3888888888888889e-3f;
    p=p*r+8.333333333333333e-3f;
    p=p*r+4.1666666666666664e-2f;
    p=p*r+1.6666666666666666e-1f;
    p=p*r+5.0e-1f;
    p=p*r+1.0f;
    p=p*r+1.0f;
    uint32_t bits=uint32_t(int(n)+127)<<23;
    float scale;
    std::memcpy(&scale,&bits,sizeof(scale));
    return scale*p;
}

#if IGS_HAS_NEON
inline float32x4_t FastExpNegHalfVec(float32x4_t d2) {
    float32x4_t x=vmulq_n_f32(d2,-0.5f);
    float32x4_t n=vrndnq_f32(vmulq_n_f32(x,1.4426950408889634f));
    float32x4_t r=vfmaq_f32(x,n,vdupq_n_f32(-0.6931471805599453f));
    float32x4_t p=vdupq_n_f32(1.3888888888888889e-3f);
    p=vfmaq_f32(vdupq_n_f32(8.333333333333333e-3f),p,r);
    p=vfmaq_f32(vdupq_n_f32(4.1666666666666664e-2f),p,r);
    p=vfmaq_f32(vdupq_n_f32(1.6666666666666666e-1f),p,r);
    p=vfmaq_f32(vdupq_n_f32(5.0e-1f),p,r);
    p=vfmaq_f32(vdupq_n_f32(1.0f),p,r);
    p=vfmaq_f32(vdupq_n_f32(1.0f),p,r);
    int32x4_t bits=vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n),vdupq_n_s32(127)),23);
    return vmulq_f32(vreinterpretq_f32_s32(bits),p);
}
#endif

// For a conic, s,xy,yy are the three entries of sum(dL/da * a * q*q^T).
struct Grad { V rgb; float u,v,s,a,xy,yy; };
enum class Shape { Isotropic, Pinhole, AxisAligned };
struct Conic { float xx, xy, yy, majorSigma; };
struct Orientation {
    // Unit quaternion (w,x,y,z). R maps the principal axes to world axes.
    float w=1.f;
    V xyz{};
    static V cross(V a,V b) {
        return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
    }
    bool normalize() {
        float n=w*w+xyz.dot(xyz);
        if (!(n>1e-12f && std::isfinite(n))) return false;
        float inv=1.f/std::sqrt(n);
        w*=inv; xyz=xyz*inv;
        return true;
    }
    V world(V local) const {
        V t=cross(xyz,local)*2.f;
        return local+t*w+cross(xyz,t);
    }
    V local(V world) const {
        V t=cross(xyz,world)*2.f;
        return world-t*w+cross(xyz,t);
    }
    std::array<float,4> gradient(V torque) const {
        // dq = q * (0, dtheta/2) for a local rotation. The resulting
        // gradient 2 q * (0, torque) is tangent to the unit sphere.
        const V d=(torque*w+cross(xyz,torque))*2.f;
        return {-2.f*xyz.dot(torque),d.x,d.y,d.z};
    }
};
struct RotationState {
    Orientation q;
    V torque{};
    float m[4]{},v[4]{};
    bool update(float invViews,float decay,float invCorr1,float invCorr2) {
        const auto grad=q.gradient(torque*invViews);
        float a[4]={q.w,q.xyz.x,q.xyz.y,q.xyz.z};
        for (int k=0;k<4;++k) {
            const float d=grad[k];
            if (!std::isfinite(d*d)) return false;
            m[k]=.6f*m[k]+.4f*d;
            v[k]=.9985f*v[k]+.0015f*d*d;
            a[k]-=.004f*decay*(m[k]*invCorr1)/(std::sqrt(v[k]*invCorr2)+1e-8f);
        }
        q={a[0],{a[1],a[2],a[3]}};
        return q.normalize();
    }
};
struct Jacobian {
    V a, b; // Rows of J R diag(scale).
    V r0, r1;
    Jacobian(const View &view,float f,float u,float v,float z,V scale,const Orientation *q=nullptr) {
        r0=(view.right*(view.fx*f)-view.z*(u-view.cx*f))*(1.f/z);
        r1=(view.down*(view.fy*f)-view.z*(v-view.cy*f))*(1.f/z);
        if (q) { r0=q->local(r0); r1=q->local(r1); }
        a=r0*scale;
        b=r1*scale;
    }
    V torque(V scale,const Grad &d) const {
        // For B = (J R)^T M (J R), each rotation derivative is an
        // off-diagonal of B times a difference of squared principal scales.
        // Equal axes yield exactly zero, including at initialization.
        V t0=r0*d.s+r1*d.xy, t1=r0*d.xy+r1*d.yy;
        V s=scale*scale;
        return {(s.y-s.z)*(t0.y*r0.z+t1.y*r1.z),
                (s.z-s.x)*(t0.z*r0.x+t1.z*r1.x),
                (s.x-s.y)*(t0.x*r0.y+t1.x*r1.y)};
    }
};
struct Projected {
    float u=0,v=0,z=0,invVar=1,scaleFrac=0,alpha=1;
    int x0=0,x1=0,y0=0,y1=0;
    V color{}, basis{};
};
struct alignas(16) Pixel { V rgb{}; float trans=1; };
struct BandSlot { int b0=-1, n=0; int s[8]{}; };
struct PParam {
    V dp{}, dcolor{}, dsh[3]{}, gradDir{};
    float ds=0, da=0, score=0, maxSigma=0;
    int vis=0;
    float dsY=0, dsZ=0;
};

// Same front-to-back traversal twice. Given final color C and prefix P,
// dC/da = (T * rgb - (C - P)) / (1 - a), with P taken before the splat.
template<bool Back, bool Ellipse=false, bool SkipEmpty=false>
void Raster(const std::vector<Projected> &proj,
            const std::vector<int> &items, Grad *itemGrads, int band, int width, Pixel *acc,
            const V *finalRgb, const V *lossGrad, const Conic *conics=nullptr) {
    const int row=band*Band;
    const int yBegin=row, yEnd=row+Band;
    for (size_t itemIdx=0; itemIdx<items.size(); ++itemIdx) {
        const int itemId=items[itemIdx];
        const auto &p=proj[itemId];
        const V &color=p.color;
        Conic c{};
        if constexpr (Ellipse) c=conics[itemId];
        Grad grad{};
#if IGS_HAS_NEON
        alignas(16) static const float kLaneOffsets[4]={0.f,1.f,2.f,3.f};
        const float32x4_t lane=vld1q_f32(kLaneOffsets);
        const float32x4_t zero=vdupq_n_f32(0.f);
        const float32x4_t one=vdupq_n_f32(1.f);
        const float32x4_t colorR=vdupq_n_f32(color.x);
        const float32x4_t colorG=vdupq_n_f32(color.y);
        const float32x4_t colorB=vdupq_n_f32(color.z);
        const float32x4_t alphaV=vdupq_n_f32(p.alpha);
        const float32x4_t invVarV=vdupq_n_f32(p.invVar);
        const float32x4_t scaleFracV=vdupq_n_f32(p.scaleFrac);
        const float32x4_t threshA=vdupq_n_f32(.003f);
        const float32x4_t threshT=vdupq_n_f32(.002f);
        const float32x4_t threshD2=vdupq_n_f32(10.f);
        float32x4_t gr=zero, gg=zero, gb=zero, ga=zero, gu=zero, gv=zero, gs=zero;
        float32x4_t gxy=zero, gyy=zero;
#endif
        for (int y=std::max(yBegin,p.y0); y<std::min(yEnd,p.y1); ++y) {
            float dy=y+.5f-p.v;
            int x=p.x0;
#if IGS_HAS_NEON
            const float32x4_t dy2V=vdupq_n_f32(dy*dy);
            for (; x+3<p.x1; x+=4) {
                int ii=(y-row)*width+x;
                float *ptrf=reinterpret_cast<float*>(acc+ii);
                float32x4x4_t px=vld4q_f32(ptrf);
                float32x4_t r=px.val[0], grc=px.val[1], b=px.val[2], t=px.val[3];
                if constexpr (SkipEmpty) if (vmaxvq_f32(t)<.002f) continue;
                float32x4_t dx=vaddq_f32(vdupq_n_f32(float(x)+.5f-p.u),lane);
                float32x4_t qx, qy, d2;
                if constexpr (Ellipse) {
                    qx=vfmaq_n_f32(vdupq_n_f32(dy*c.xy),dx,c.xx);
                    qy=vfmaq_n_f32(vdupq_n_f32(dy*c.yy),dx,c.xy);
                    d2=vmaxq_f32(zero,vfmaq_f32(vmulq_n_f32(qy,dy),dx,qx));
                } else {
                    d2=vmulq_f32(vaddq_f32(vmulq_f32(dx,dx),dy2V),invVarV);
                }
                // Far corners of tilted ellipses can exceed the exponent
                // approximator's range. Mask on the original distance.
                float32x4_t kernel=FastExpNegHalfVec(Ellipse?vminq_f32(d2,threshD2):d2);
                float32x4_t a=vmulq_f32(alphaV,kernel);
                uint32x4_t mask=vandq_u32(vcgeq_f32(t,threshT),
                    vandq_u32(vcleq_f32(d2,threshD2),vcgeq_f32(a,threshA)));
                if constexpr (SkipEmpty) if (vmaxvq_u32(mask)==0u) continue;
                a=vbslq_f32(mask,a,zero);
                float32x4_t w=vmulq_f32(a,t);
                if constexpr (Back) {
                    float32x4x3_t d3=vld3q_f32(reinterpret_cast<const float*>(lossGrad+ii));
                    float32x4x3_t f3=vld3q_f32(reinterpret_cast<const float*>(finalRgb+ii));
                    gr=vfmaq_f32(gr,d3.val[0],w);
                    gg=vfmaq_f32(gg,d3.val[1],w);
                    gb=vfmaq_f32(gb,d3.val[2],w);
                    float32x4_t nr=vfmaq_f32(vsubq_f32(vmulq_f32(colorR,t),f3.val[0]),one,r);
                    float32x4_t ng=vfmaq_f32(vsubq_f32(vmulq_f32(colorG,t),f3.val[1]),one,grc);
                    float32x4_t nb=vfmaq_f32(vsubq_f32(vmulq_f32(colorB,t),f3.val[2]),one,b);
                    float32x4_t num=vmulq_f32(d3.val[0],nr);
                    num=vfmaq_f32(num,d3.val[1],ng);
                    num=vfmaq_f32(num,d3.val[2],nb);
                    float32x4_t da=vbslq_f32(mask,vdivq_f32(num,vsubq_f32(one,a)),zero);
                    ga=vfmaq_f32(ga,da,kernel);
                    float32x4_t daa=vmulq_f32(da,a);
                    if constexpr (Ellipse) {
                        float32x4_t wx=vmulq_f32(daa,qx), wy=vmulq_f32(daa,qy);
                        gu=vaddq_f32(gu,wx); gv=vaddq_f32(gv,wy);
                        gs=vfmaq_f32(gs,wx,qx); gxy=vfmaq_f32(gxy,wx,qy); gyy=vfmaq_f32(gyy,wy,qy);
                    } else {
                        gu=vfmaq_f32(gu,vmulq_f32(daa,dx),invVarV);
                        gv=vfmaq_f32(gv,vmulq_f32(daa,vdupq_n_f32(dy)),invVarV);
                        gs=vfmaq_f32(gs,vmulq_f32(daa,d2),scaleFracV);
                    }
                }
                r=vfmaq_f32(r,colorR,w);
                grc=vfmaq_f32(grc,colorG,w);
                b=vfmaq_f32(b,colorB,w);
                t=vmulq_f32(t,vsubq_f32(one,a));
                float32x4x4_t out;
                out.val[0]=r; out.val[1]=grc; out.val[2]=b; out.val[3]=t;
                vst4q_f32(ptrf,out);
            }
#endif
            for (; x<p.x1; ++x) {
                int ii=(y-row)*width+x;
                auto &dst=acc[ii];
                if (dst.trans<.002f) continue;
                float dx=x+.5f-p.u, qx, qy, d2;
                if constexpr (Ellipse) {
                    qx=c.xx*dx+c.xy*dy;
                    qy=c.xy*dx+c.yy*dy;
                    d2=std::max(0.f,dx*qx+dy*qy);
                } else d2=(dx*dx+dy*dy)*p.invVar;
                if (d2>10.f) continue;
                float kernel=FastExpNegHalfScalar(d2), a=p.alpha*kernel;
                if (a<.003f) continue;
                float w=a*dst.trans;
                if constexpr (Back) {
                    V d=lossGrad[ii];
                    grad.rgb=grad.rgb+d*w;
                    float da=d.dot(color*dst.trans-(finalRgb[ii]-dst.rgb))/(1-a);
                    grad.a+=da*kernel;
                    if constexpr (Ellipse) {
                        float wx=da*a*qx, wy=da*a*qy;
                        grad.u+=wx; grad.v+=wy;
                        grad.s+=wx*qx; grad.xy+=wx*qy; grad.yy+=wy*qy;
                    } else {
                        grad.u+=da*a*dx*p.invVar;
                        grad.v+=da*a*dy*p.invVar;
                        grad.s+=da*a*d2*p.scaleFrac;
                    }
                }
                dst.rgb=dst.rgb+color*w;
                dst.trans*=1-a;
            }
        }
#if IGS_HAS_NEON
        if constexpr (Back) {
            grad.rgb.x+=vaddvq_f32(gr);
            grad.rgb.y+=vaddvq_f32(gg);
            grad.rgb.z+=vaddvq_f32(gb);
            grad.a+=vaddvq_f32(ga);
            grad.u+=vaddvq_f32(gu);
            grad.v+=vaddvq_f32(gv);
            grad.s+=vaddvq_f32(gs);
            if constexpr (Ellipse) {
                grad.xy+=vaddvq_f32(gxy);
                grad.yy+=vaddvq_f32(gyy);
            }
        }
#endif
        if constexpr (Back) itemGrads[itemIdx]=grad;
    }
}

struct Harmonics {
    V coeff[12]{}, m[12]{}, v[12]{};
};
struct HarmonicGrad { V d[12]; };

inline void EvalHigherSH(V dir, int degree, float *b) {
    const float x=dir.x, y=dir.y, z=dir.z, xx=x*x, yy=y*y, zz=z*z;
    b[0]=1.09254843f*x*y; b[1]=-1.09254843f*y*z;
    b[2]=.315391565f*(2*zz-xx-yy);
    b[3]=-1.09254843f*x*z; b[4]=.546274215f*(xx-yy);
    if (degree<3) return;
    b[5]=-.59004359f*y*(3*xx-yy);
    b[6]=2.89061144f*x*y*z;
    b[7]=-.45704580f*y*(4*zz-xx-yy);
    b[8]=.37317633f*z*(2*zz-3*xx-3*yy);
    b[9]=-.45704580f*x*(4*zz-xx-yy);
    b[10]=1.44530572f*z*(xx-yy);
    b[11]=-.59004359f*x*(xx-3*yy);
}

struct Trainer {
    bool live=false, solo=false, cut=false, grow=false, antialias=false, siblings=false;
    template<class Fn> void visit(int count,bool indexed,Fn fn) {
        if (!live) { TrainFor(count,fn); return; }
        // Independent Gaussians. Keep neighboring IDs on the same worker.
        int end=indexed?int(ids.size()):count;
        TrainFor(Threads,[&](int t,int) {
            for (int k=end*t/Threads;k<end*(t+1)/Threads;++k) fn(indexed?ids[k]:k,t);
        });
    }
    bool rotate=false;
    std::vector<RotationState> rotations;
    IgsGaussGpu packGpu(const Gaussian &g) const {
        auto s=ToGpu(g);
        if (rotate) {
            const auto &a=rotations[g.slot];
            s.quat[0]=a.q.w; s.quat[1]=a.q.xyz.x; s.quat[2]=a.q.xyz.y; s.quat[3]=a.q.xyz.z;
            for (int k=0;k<4;++k) { s.quatM[k]=a.m[k]; s.quatV[k]=a.v[k]; }
        }
        return s;
    }
    void unpackGpu(int i,const IgsGaussGpu &s) {
        gs[i]=FromGpu(s);
        if (rotate) {
            gs[i].slot=i;
            auto &a=rotations[i];
            a.q={s.quat[0],{s.quat[1],s.quat[2],s.quat[3]}};
            a.torque={};
            for (int k=0;k<4;++k) { a.m[k]=s.quatM[k]; a.v[k]=s.quatV[k]; }
        }
    }
    void enableRotation() {
        rotate=true;
        rotations.resize(gs.size());
        for (int i=0;i<int(gs.size());++i) gs[i].slot=i;
    }
    const Orientation *orientation(const Gaussian &g) const {
        return rotate ? &rotations[g.slot].q : nullptr;
    }
    bool phaseSample=false;
    int degree=1;
    std::vector<Harmonics> extra;
    std::vector<HarmonicGrad> extraGrad;
    int higherCount() const { return degree==3?12:5; }
    void enableHigher(int next) {
        if (degree==1 && next>1) {
            extra.resize(gs.size());
            for (int i=0;i<int(gs.size());++i) gs[i].slot=i;
        }
        degree=next;
    }
    void compactSideData() {
        // Offspring inherit colour and orientation but start with fresh
        // moments (corr1 == 0). Both arrays follow the same live order.
        std::vector<Harmonics> packed(degree>1?gs.size():0);
        std::vector<RotationState> packedRot(rotate?gs.size():0);
        for (int i=0;i<int(gs.size());++i) {
            auto &g=gs[i];
            if (degree>1) {
                if (g.corr1!=0) packed[i]=extra[g.slot];
                else std::copy_n(extra[g.slot].coeff,12,packed[i].coeff);
            }
            if (rotate) {
                if (g.corr1!=0) packedRot[i]=rotations[g.slot];
                else packedRot[i].q=rotations[g.slot].q;
            }
            g.slot=i;
        }
        extra.swap(packed);
        rotations.swap(packedRot);
    }
    // The same SH2/3 layout and opacity filter are used by both writers.
    bool fillHigher(float* row,size_t& j) const {
        while (j<gs.size() && gs[j].alpha<.04f) ++j;
        if (j==gs.size()) return false;
        const auto &sh=extra[gs[j++].slot];
        for (int k=0;k<higherCount();++k) for (int c=0;c<3;++c) {
            const float value=CompOf(sh.coeff[k],c);
            if (!std::isfinite(value)) return false;
            row[12+15*c+k]=value;
        }
        return true;
    }
    bool writeHigher(const std::string &path, size_t count) const {
        const auto closeFile=[](FILE *f) { std::fclose(f); };
        std::unique_ptr<FILE,decltype(closeFile)> fp(std::fopen(path.c_str(),"rb+"),closeFile);
        if (!fp) return false;
        char header[128];
        do {
            if (!std::fgets(header,sizeof header,fp.get())) return false;
        } while (std::strcmp(header,"end_header\n")!=0);
        const long payload=std::ftell(fp.get());
        if (payload<0 || std::fseek(fp.get(),0,SEEK_END) ||
            std::ftell(fp.get())!=payload+long(count*62*sizeof(float))) return false;
        std::vector<float> buf(4096*62);
        size_t j=0;
        for (size_t row=0;row<count;row+=4096) {
            const size_t n=std::min<size_t>(4096,count-row);
            const long off=payload+long(row*62*sizeof(float));
            if (std::fseek(fp.get(),off,SEEK_SET) || std::fread(buf.data(),sizeof(float),n*62,fp.get())!=n*62)
                return false;
            for (size_t i=0;i<n;++i) {
                if (!fillHigher(buf.data()+i*62,j)) return false;
            }
            if (std::fseek(fp.get(),off,SEEK_SET) || std::fwrite(buf.data(),sizeof(float),n*62,fp.get())!=n*62)
                return false;
        }
        return std::fclose(fp.release())==0;
    }
    bool quarter=false;
    bool splitAxis=false;
    int liveLimit=kTrainMaxGauss;
    Shape shape=Shape::Isotropic;
    std::vector<Conic> conics;
    V scales(const Gaussian &g) const {
        return shape==Shape::AxisAligned ? V{g.sigma,g.sigmaY,g.sigmaZ} : V{g.sigma,g.sigma,g.sigma};
    }
    float longestAxis(const Gaussian &g) const {
        return shape==Shape::AxisAligned ? std::max({g.sigma,g.sigmaY,g.sigmaZ}) : g.sigma;
    }
    std::vector<Gaussian> gs;
    std::vector<Projected> proj;
    std::vector<BandSlot> slots;
    std::vector<PParam> params;
    std::vector<Pixel> fullAcc;
    std::vector<V> finalRgb, lossGrad;
    std::vector<V> muX, muY, dA, dB, dC;
    std::vector<int> order, ids;
    std::array<std::vector<int>,Threads> threadIds;
    std::vector<int> bands[W/Band];
    std::unique_ptr<Grad[]> bandGrads;
    size_t gradCapacity=0;
    std::array<size_t,W/Band+1> bandOffsets{};
    std::array<std::array<int,W/Band>,Threads> bandCounts{};
    std::array<std::array<int,W/Band>,Threads> bandBase{};
    std::array<int,4096> count{};
    float depthUnit=1;
    int densifyEvents=0, pruneEvents=0;
    double profProject=0, profForward=0, profForwardRest=0, profLoss=0;
    double profBackward=0, profReduce=0, profApply=0, profDensify=0;
    double profProjCompute=0, profProjSort=0, profProjBands=0;

    void project(const View &view, int width, float f, bool training=false) {
        const int n=int(gs.size());
        for (int i:ids) if (i<int(proj.size())) proj[i].z=0.f;
        ids.clear(); count.fill(0);
        proj.resize(n);
        if (shape!=Shape::Isotropic) conics.resize(n);
        slots.resize(n);
        double pt0=MonoNowMs();
        const float fx=view.fx*f, fy=view.fy*f;
        for (auto &v:threadIds) v.clear();
        TrainFor(Threads,[&](int tid,int) {
            const int i0=int((int64_t)n*tid/Threads), i1=int((int64_t)n*(tid+1)/Threads);
            auto &outIds=threadIds[tid];
            for (int i=i0; i<i1; ++i) {
                const auto &g=gs[i];
                V c=view.camera(g.p);
                if (c.z<.05f*depthUnit) continue;
                float u=fx*c.x/c.z+view.cx*f, v=fy*c.y/c.z+view.cy*f;
                float alphaScale=RadiusFactorForAlpha(g.alpha);
                // Training only. Evaluation always uses the full kernel.
                if (training && cut) alphaScale=std::min(alphaScale,2.25f);
                if (alphaScale<=0.f) continue;
                float rx, ry, invVar=1.f, scaleFrac=0.f, opacity=g.alpha;
                if (shape==Shape::Isotropic) {
                    float s=g.sigma*fx/c.z;
                    float var=s*s+.3f;
                    rx=ry=std::min(16.f,alphaScale*std::sqrt(var));
                    invVar=1.f/var;
                    scaleFrac=s*s/var;
                } else {
                    if (!(u>=-16.f && u<width+16.f && v>=-16.f && v<width+16.f)) continue;
                    const Jacobian j(view,f,u,v,c.z,scales(g),orientation(g));
                    const V &a=j.a, &b=j.b;
                    const float aa=a.dot(a), ab=a.dot(b), bb=b.dot(b);
                    const bool compensate=training && antialias;
                    const float filter=compensate?(phaseSample?.025f:.1f):.3f;
                    const float xx=aa+filter, yy=bb+filter;
                    // det(J S² Jᵀ + filter I), avoiding xx*yy - ab*ab cancellation.
                    const V cross{a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
                    const float raw=cross.dot(cross);
                    const float det=raw+filter*(aa+bb)+(compensate?(phaseSample?filter*filter:.01f):.09f);
                    if (!(det>0.f && std::isfinite(det))) continue;
                    if (compensate) {
                        // Preserve integrated opacity as in the reference CUDA projection.
                        if (!(raw>1e-20f)) continue;
                        scaleFrac=std::sqrt(raw/det);
                        opacity*=scaleFrac;
                        if (opacity<.003f) continue;
                        alphaScale=std::min(alphaScale,RadiusFactorForAlpha(opacity));
                    }
                    const float h=.5f*(xx-yy), invDet=1.f/det;
                    conics[i]={yy*invDet,-ab*invDet,xx*invDet,
                               std::sqrt(.5f*(xx+yy)+std::sqrt(h*h+ab*ab))};
                    rx=std::min(16.f,alphaScale*std::sqrt(xx));
                    ry=std::min(16.f,alphaScale*std::sqrt(yy));
                }
                if (!(u>=-rx && u<width+rx && v>=-ry && v<width+ry)) continue;
                V dir=g.p-view.eye;
                float dl=std::sqrt(dir.dot(dir));
                if (dl<1e-8f) dir={0,0,1}; else dir=dir*(1.f/dl);
                V b{-dir.y,dir.z,-dir.x};
                float shR=g.sh[0].x*b.x+g.sh[0].y*b.y+g.sh[0].z*b.z;
                float shG=g.sh[1].x*b.x+g.sh[1].y*b.y+g.sh[1].z*b.z;
                float shB=g.sh[2].x*b.x+g.sh[2].y*b.y+g.sh[2].z*b.z;
                auto clip=[](float x){ return std::clamp(x,0.f,1.f); };
                V col{clip(g.color.x+shR*kShC1),clip(g.color.y+shG*kShC1),clip(g.color.z+shB*kShC1)};
                if (degree>1) {
                    float basis[12]; EvalHigherSH(dir,degree,basis);
                    V c0=g.color+V{shR,shG,shB}*kShC1;
                    const auto &sh=extra[g.slot];
                    for (int k=0;k<higherCount();++k) c0+=sh.coeff[k]*basis[k];
                    col={clip(c0.x),clip(c0.y),clip(c0.z)};
                }
                V basis{b.x*kShC1,b.y*kShC1,b.z*kShC1};
                proj[i]={u,v,c.z,invVar,scaleFrac,opacity,std::max(0,int(u-rx)),std::min(width,int(u+rx+1)),
                         std::max(0,int(v-ry)),std::min(width,int(v+ry+1)),col,basis};
                outIds.push_back(i);
            }
        });
        for (int tid=0; tid<Threads; ++tid)
            ids.insert(ids.end(),threadIds[tid].begin(),threadIds[tid].end());
        profProjCompute+=MonoNowMs()-pt0;
        double pt1=MonoNowMs();
        auto key=[&](int i) { return int(4095.f/(1.f+depthUnit/proj[i].z)); };
        for (int i:ids) ++count[key(i)];
        int total=0;
        for (int &c:count) { int size=c; c=total; total+=size; }
        order.resize(total);
        for (int i:ids) order[count[key(i)]++]=i;
        profProjSort+=MonoNowMs()-pt1;
        double pt2=MonoNowMs();
        const int nOrder=int(order.size());
        TrainFor(Threads,[&](int tid,int) {
            auto &cnt=bandCounts[tid];
            cnt.fill(0);
            const int k0=int((int64_t)nOrder*tid/Threads);
            const int k1=int((int64_t)nOrder*(tid+1)/Threads);
            for (int kk=k0; kk<k1; ++kk) {
                const auto &p=proj[order[kk]];
                for (int b=p.y0/Band; b*Band<p.y1; ++b) ++cnt[b];
            }
        });
        size_t totalEntries=0;
        for (int b=0; b<W/Band; ++b) {
            int acc=0;
            for (int tid=0; tid<Threads; ++tid) {
                bandBase[tid][b]=acc;
                acc+=bandCounts[tid][b];
            }
            bandOffsets[b]=totalEntries;
            totalEntries+=size_t(acc);
            bands[b].resize(acc);
        }
        bandOffsets[W/Band]=totalEntries;
        TrainFor(Threads,[&](int tid,int) {
            auto pos=bandBase[tid];
            const int k0=int((int64_t)nOrder*tid/Threads);
            const int k1=int((int64_t)nOrder*(tid+1)/Threads);
            for (int kk=k0; kk<k1; ++kk) {
                int i=order[kk];
                const auto &p=proj[i];
                int b0=p.y0/Band;
                BandSlot &sl=slots[i];
                sl.b0=b0; int k=0;
                for (int b=b0; b*Band<p.y1 && k<8; ++b,++k) {
                    int idx=pos[b]++;
                    bands[b][idx]=i;
                    sl.s[k]=idx;
                }
                sl.n=k;
            }
        });
        if (totalEntries>gradCapacity) {
            gradCapacity=std::max(totalEntries,gradCapacity*2+1024);
            bandGrads.reset(new Grad[gradCapacity]);
        }
        profProjBands+=MonoNowMs()-pt2;
    }

    void computeLossGrad(int width, const std::vector<V> &target) {
        const int N=width*width;
        muX.resize(N); muY.resize(N); dA.resize(N); dB.resize(N); dC.resize(N);
        const float wCorner=kSsimSide*kSsimSide;
        const float wEdge=kSsimSide*kSsimEdge;
        const float wCenter=kSsimEdge*kSsimEdge;
        TrainFor(width,[&](int y,int) {
            const int yy0=std::max(0,y-1), yy2=std::min(width-1,y+1);
            const V *f0=finalRgb.data()+size_t(yy0)*width, *f1=finalRgb.data()+size_t(y)*width, *f2=finalRgb.data()+size_t(yy2)*width;
            const V *t0=target.data()+size_t(yy0)*width, *t1=target.data()+size_t(y)*width, *t2=target.data()+size_t(yy2)*width;
            for (int x=0; x<width; ++x) {
                const int xm=std::max(0,x-1), xp=std::min(width-1,x+1);
                V sx{}, sy{}, sxx{}, syy{}, sxy{};
                auto tap=[&](const V &fv,const V &tv,float w) {
                    sx += fv*w; sy += tv*w;
                    sxx += (fv*fv)*w; syy += (tv*tv)*w; sxy += (fv*tv)*w;
                };
                tap(f0[xm],t0[xm],wCorner); tap(f0[x],t0[x],wEdge); tap(f0[xp],t0[xp],wCorner);
                tap(f1[xm],t1[xm],wEdge); tap(f1[x],t1[x],wCenter); tap(f1[xp],t1[xp],wEdge);
                tap(f2[xm],t2[xm],wCorner); tap(f2[x],t2[x],wEdge); tap(f2[xp],t2[xp],wCorner);
                const int i=y*width+x;
                FinishSsim(sx.x,sy.x,sxx.x,syy.x,sxy.x,muX[i].x,muY[i].x,dA[i].x,dB[i].x,dC[i].x);
                FinishSsim(sx.y,sy.y,sxx.y,syy.y,sxy.y,muX[i].y,muY[i].y,dA[i].y,dB[i].y,dC[i].y);
                FinishSsim(sx.z,sy.z,sxx.z,syy.z,sxy.z,muX[i].z,muY[i].z,dA[i].z,dB[i].z,dC[i].z);
            }
        });
        TrainFor(width,[&](int y,int) {
            const int yy0=std::max(0,y-1), yy2=std::min(width-1,y+1);
            for (int x=0; x<width; ++x) {
                const int xm=std::max(0,x-1), xp=std::min(width-1,x+1);
                const V pixX=finalRgb[y*width+x], pixY=target[y*width+x];
                V gs{};
                auto tap=[&](int j,float w) {
                    V term=dA[j]+(dB[j]*(pixX-muX[j]))*2.f+dC[j]*(pixY-muY[j]);
                    gs += term*w;
                };
                tap(yy0*width+xm,wCorner); tap(yy0*width+x,wEdge); tap(yy0*width+xp,wCorner);
                tap(y*width+xm,wEdge); tap(y*width+x,wCenter); tap(y*width+xp,wEdge);
                tap(yy2*width+xm,wCorner); tap(yy2*width+x,wEdge); tap(yy2*width+xp,wCorner);
                lossGrad[y*width+x]=lossGrad[y*width+x]-gs*1.3f;
            }
        });
    }

    float renderForward(const View &view, bool high, int width, bool profile=false, bool wantLossGrad=false) {
        const int rows=width/Band;
        const float f=float(width)/W;
        double t0=MonoNowMs();
        project(view,width,f,wantLossGrad);
        if (profile) profProject+=MonoNowMs()-t0;
        double t1=MonoNowMs();
        fullAcc.assign(size_t(width)*width, Pixel{});
        TrainFor(rows,[&](int b,int) {
            Pixel *pixels=fullAcc.data()+size_t(b)*Band*width;
            if (shape==Shape::Isotropic) Raster<false>(proj,bands[b],nullptr,b,width,pixels,nullptr,nullptr);
            else if (live) Raster<false,true,true>(proj,bands[b],nullptr,b,width,pixels,nullptr,nullptr,conics.data());
            else Raster<false,true>(proj,bands[b],nullptr,b,width,pixels,nullptr,nullptr,conics.data());
        });
        if (profile) profForward+=MonoNowMs()-t1;
        double t2=MonoNowMs();
        finalRgb.resize(size_t(width)*width);
        if (wantLossGrad) lossGrad.resize(size_t(width)*width);
        const auto &target=high?view.hi:(width==W/4?view.quarter:view.lo);
        std::array<double,W/Band> bandErr{};
        TrainFor(rows,[&](int b,int) {
            int y0=b*Band, y1=std::min(width,y0+Band);
            double e=0;
            for (int y=y0; y<y1; ++y) for (int x=0; x<width; ++x) {
                int i=y*width+x;
                finalRgb[i]=fullAcc[i].rgb;
                V d=finalRgb[i]-target[i];
                e+=d.dot(d);
                if (wantLossGrad) {
                    V l1{SignF(d.x)*.35f,SignF(d.y)*.35f,SignF(d.z)*.35f};
                    lossGrad[i]=l1+d*12.f;
                }
            }
            bandErr[b]=e;
        });
        double err=0;
        for (int b=0; b<rows; ++b) err+=bandErr[b];
        if (profile) profForwardRest+=MonoNowMs()-t2;
        return float(err/(3.0*width*width));
    }

    float viewGrads(const View &view, bool high, std::vector<PParam> &out) {
        const int width=high?W:(quarter?W/4:W/2);
        const int rows=width/Band;
        const float f=float(width)/W, fx=view.fx*f, fy=view.fy*f;
        const auto &target=high?view.hi:(quarter?view.quarter:view.lo);
        float mse=renderForward(view,high,width,true,true);
        double tLoss=MonoNowMs();
        computeLossGrad(width,target);
        profLoss+=MonoNowMs()-tLoss;
        double tBack=MonoNowMs();
        const int n=int(gs.size());
        TrainFor(rows,[&](int b,int) {
            int row=b*Band;
            Pixel *acc=fullAcc.data()+size_t(row)*width;
            std::fill_n(acc,size_t(width)*Band,Pixel{});
            auto *grads=bandGrads.get()+bandOffsets[b];
            auto *rgb=finalRgb.data()+size_t(row)*width;
            auto *loss=lossGrad.data()+size_t(row)*width;
            if (shape==Shape::Isotropic) Raster<true>(proj,bands[b],grads,b,width,acc,rgb,loss);
            else if (live) Raster<true,true,true>(proj,bands[b],grads,b,width,acc,rgb,loss,conics.data());
            else Raster<true,true>(proj,bands[b],grads,b,width,acc,rgb,loss,conics.data());
        });
        profBackward+=MonoNowMs()-tBack;
        double tReduce=MonoNowMs();
        visit(n,true,[&](int i,int) {
            const auto &p=proj[i];
            if (p.z<=0.f) return;
            const BandSlot &sl=slots[i];
            Grad d{};
            for (int k=0;k<sl.n;++k) {
                const Grad &h=bandGrads[bandOffsets[sl.b0+k]+sl.s[k]];
                d.rgb=d.rgb+h.rgb; d.u+=h.u; d.v+=h.v; d.s+=h.s; d.a+=h.a;
                if (shape!=Shape::Isotropic) { d.xy+=h.xy; d.yy+=h.yy; }
            }
            auto &pp=out[i];
            if (solo && live) pp=PParam{};
            if (degree>1 && pp.vis==0) extraGrad[i]=HarmonicGrad{};
            if (rotate && pp.vis==0) rotations[gs[i].slot].torque={};
            pp.vis+=1;
            pp.maxSigma=std::max(pp.maxSigma,shape==Shape::Isotropic?std::sqrt(1.f/p.invVar):conics[i].majorSigma);
            pp.score+=std::abs(d.u)+std::abs(d.v);
            if (d.a==0.f && d.s==0.f && d.xy==0.f && d.yy==0.f && d.u==0.f && d.v==0.f && d.rgb.dot(d.rgb)==0.f) return;
            float radial=d.s;
            if (shape!=Shape::Isotropic) {
                const V scale=scales(gs[i]);
                const Orientation *q=orientation(gs[i]);
                const Jacobian j(view,f,p.u,p.v,p.z,scale,q);
                if (antialias) {
                    // Add d log(sqrt(det C / det(C + fI))) to the same
                    // symmetric second-moment matrix used by the kernel gradient.
                    const V &a=j.a, &b=j.b;
                    const V cross{a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
                    const float invRaw=1.f/std::max(cross.dot(cross),1e-20f);
                    const auto &c=conics[i];
                    float dlog=d.a*p.alpha;
                    d.s+=dlog*(b.dot(b)*invRaw-c.xx);
                    d.xy+=dlog*(-a.dot(b)*invRaw-c.xy);
                    d.yy+=dlog*(a.dot(a)*invRaw-c.yy);
                    d.a*=p.scaleFrac;
                }
                if (q) rotations[gs[i].slot].torque+=j.torque(scale,d);
                // H = M (J R diag(scale)). The two rows give the derivatives
                // of the loss w.r.t. the two scaled projection rows.
                const V h0=j.a*d.s+j.b*d.xy, h1=j.a*d.xy+j.b*d.yy;
                const V dlog=j.a*h0+j.b*h1;
                radial=dlog.x+dlog.y+dlog.z;
                // The Jacobian itself varies with the projected center.
                const V depthAxis=scale*(q?q->local(view.z):view.z);
                d.u-=h0.dot(depthAxis)/p.z;
                d.v-=h1.dot(depthAxis)/p.z;
                if (shape==Shape::AxisAligned) {
                    d.s=dlog.x; pp.dsY+=dlog.y; pp.dsZ+=dlog.z;
                } else d.s=radial;
            }
            float dz=-(d.u*(p.u-view.cx*f)+d.v*(p.v-view.cy*f)+radial)/p.z;
            V dp=view.right*(d.u*fx/p.z)+view.down*(d.v*fy/p.z)+view.z*dz;
            pp.dp=pp.dp+dp; pp.gradDir=pp.gradDir+dp; pp.ds+=d.s; pp.da+=d.a;
            V dc{d.rgb.x*(p.color.x>1e-4f&&p.color.x<.9999f?1.f:0.f),
                 d.rgb.y*(p.color.y>1e-4f&&p.color.y<.9999f?1.f:0.f),
                 d.rgb.z*(p.color.z>1e-4f&&p.color.z<.9999f?1.f:0.f)};
            pp.dcolor=pp.dcolor+dc;
            if (degree>1) {
                float basis[12];
                EvalHigherSH(V{-p.basis.z,-p.basis.x,p.basis.y}*(1.f/kShC1),degree,basis);
                for (int k=0;k<higherCount();++k) extraGrad[i].d[k]+=dc*basis[k];
            }
            for (int c=0; c<3; ++c) pp.dsh[c]=pp.dsh[c]+p.basis*CompOf(dc,c);
        });
        profReduce+=MonoNowMs()-tReduce;
        return mse;
    }

    bool applyParams(float decay, int viewsInStep) {
        const int n=int(gs.size());
        const float invViews=1.f/std::max(1,viewsInStep);
        const int channels=shape==Shape::AxisAligned?19:17;
        std::atomic<bool> finite{true};
        visit(n,solo,[&](int i,int) {
            auto &g=gs[i]; const auto &p=params[i];
            if (p.vis==0) return;
            float grad[19], upd[19];
            grad[0]=p.dp.x*invViews; grad[1]=p.dp.y*invViews; grad[2]=p.dp.z*invViews;
            grad[3]=p.dcolor.x*invViews; grad[4]=p.dcolor.y*invViews; grad[5]=p.dcolor.z*invViews;
            grad[6]=p.ds*invViews; grad[7]=p.da*invViews;
            for (int c=0; c<3; ++c) {
                grad[8+c*3+0]=p.dsh[c].x*invViews;
                grad[8+c*3+1]=p.dsh[c].y*invViews;
                grad[8+c*3+2]=p.dsh[c].z*invViews;
            }
            if (shape!=Shape::Isotropic) {
                grad[17]=p.dsY*invViews; grad[18]=p.dsZ*invViews;
                float norm2=0.f;
                for (int k=0;k<channels;++k) norm2+=grad[k]*grad[k];
                if (!std::isfinite(norm2+p.maxSigma+p.score)) { finite.store(false); return; }
            }
            g.corr1=.6f*g.corr1+.4f;
            g.corr2=.9985f*g.corr2+.0015f;
            const float invCorr1=1.f/g.corr1, invCorr2=1.f/g.corr2;
#if IGS_HAS_NEON
            const float32x4_t v06=vdupq_n_f32(.6f), v04=vdupq_n_f32(.4f);
            const float32x4_t v9985=vdupq_n_f32(.9985f), v0015=vdupq_n_f32(.0015f);
            const float32x4_t vIC1=vdupq_n_f32(invCorr1), vIC2=vdupq_n_f32(invCorr2);
            const float32x4_t vEps=vdupq_n_f32(1e-8f), vDecay=vdupq_n_f32(decay);
            for (int k=0; k<16; k+=4) {
                float32x4_t m=vld1q_f32(g.m+k), v=vld1q_f32(g.v+k), gr=vld1q_f32(grad+k);
                m=vfmaq_f32(vmulq_f32(m,v06),gr,v04);
                v=vfmaq_f32(vmulq_f32(v,v9985),vmulq_f32(gr,gr),v0015);
                vst1q_f32(g.m+k,m); vst1q_f32(g.v+k,v);
                float32x4_t mh=vmulq_f32(m,vIC1);
                float32x4_t vh=vmulq_f32(v,vIC2);
                float32x4_t u=vmulq_f32(vDecay,vdivq_f32(mh,vaddq_f32(vsqrtq_f32(vh),vEps)));
                vst1q_f32(upd+k,u);
            }
            constexpr int scalarStart=16;
#else
            constexpr int scalarStart=0;
#endif
            for (int k=scalarStart; k<channels; ++k) {
                g.m[k]=.6f*g.m[k]+.4f*grad[k];
                g.v[k]=.9985f*g.v[k]+.0015f*grad[k]*grad[k];
                upd[k]=decay*(g.m[k]*invCorr1)/(std::sqrt(g.v[k]*invCorr2)+1e-8f);
            }
            float dpStep=depthUnit*.00043f;
            if (rotate && !rotations[g.slot].update(invViews,decay,invCorr1,invCorr2)) {
                finite.store(false);
                return;
            }
            if (degree>1) {
                auto &sh=extra[g.slot];
                for (int k=0;k<higherCount();++k) {
                    V d=extraGrad[i].d[k]*invViews;
                    V m=sh.m[k]=sh.m[k]*.6f+d*.4f;
                    V v=sh.v[k]=sh.v[k]*.9985f+(d*d)*.0015f;
                    auto update=[&](float m0,float v0) {
                        return .003f*decay*m0*invCorr1/(std::sqrt(v0*invCorr2)+1e-8f);
                    };
                    sh.coeff[k]+=V{-update(m.x,v.x),-update(m.y,v.y),-update(m.z,v.z)};
                }
            }
            g.p.x-=upd[0]*dpStep;
            g.p.y-=upd[1]*dpStep;
            g.p.z-=upd[2]*dpStep;
            auto clip=[](float x){ return std::clamp(x,0.f,1.f); };
            g.color={clip(g.color.x-upd[3]*.010f),
                     clip(g.color.y-upd[4]*.010f),
                     clip(g.color.z-upd[5]*.010f)};
            for (int c=0; c<3; ++c) {
                g.sh[c].x-=upd[8+c*3+0]*.003f;
                g.sh[c].y-=upd[8+c*3+1]*.003f;
                g.sh[c].z-=upd[8+c*3+2]*.003f;
            }
            g.sigma=std::clamp(g.sigma*std::exp(-.017f*upd[6]),.00035f*depthUnit,.05f*depthUnit);
            if (shape==Shape::AxisAligned) {
                g.sigmaY=std::clamp(g.sigmaY*std::exp(-.017f*upd[17]),.00035f*depthUnit,.05f*depthUnit);
                g.sigmaZ=std::clamp(g.sigmaZ*std::exp(-.017f*upd[18]),.00035f*depthUnit,.05f*depthUnit);
            }
            g.alpha=std::clamp(g.alpha-.016f*upd[7],.005f,.98f);
            g.everVisible=true; g.vis+=p.vis; g.score+=p.score;
            g.intervalVis+=p.vis; g.intervalScore+=p.score;
            g.maxScreenSigma=std::max(g.maxScreenSigma,p.maxSigma);
            g.intervalGrad=g.intervalGrad+p.gradDir;
        });
        return finite.load();
    }

    bool RunVkForwardProbe(const View &view, IgsVkForward &runner,
                           double &cpuMs, double &buildMs, double &uploadMs, double &gpuMs,
                           double &readbackMs, double &warmGpuMs, double &maxDiff, double &meanDiff,
                           uint32_t &tiles, uint32_t &entries, uint32_t &maxTileCount, uint32_t &numGauss,
                           std::string &err) {
        const double tc0=MonoNowMs();
        renderForward(view,true,W,false,false);
        cpuMs=MonoNowMs()-tc0;
        const double tb0=MonoNowMs();
        const int width=W, height=W;
        const int visible=int(order.size());
        numGauss=uint32_t(visible);
        std::vector<IgsProjGpu> pv(visible);
        for (int k=0;k<visible;++k) {
            const Projected &p=proj[order[k]];
            IgsProjGpu g{};
            g.u=p.u; g.v=p.v; g.invVar=p.invVar; g.alpha=p.alpha;
            g.colorR=p.color.x; g.colorG=p.color.y; g.colorB=p.color.z;
            const float var=1.f/std::max(1e-12f,p.invVar);
            g.wide=(RadiusFactorForAlpha(p.alpha)*std::sqrt(var)>16.f)?1.f:0.f;
            g.x0=p.x0; g.x1=p.x1; g.y0=p.y0; g.y1=p.y1;
            pv[k]=g;
        }
        constexpr int kTileW=8, kTileH=8;
        const int tilesX=(width+kTileW-1)/kTileW;
        const int tilesY=(height+kTileH-1)/kTileH;
        const int numTiles=tilesX*tilesY;
        std::vector<std::vector<uint32_t>> lists(numTiles);
        uint32_t maxCount=0;
        for (int k=0;k<visible;++k) {
            const IgsProjGpu &g=pv[k];
            if (g.x1<=g.x0 || g.y1<=g.y0) continue;
            const int tx0=std::max(0,g.x0/kTileW), tx1=std::min(tilesX-1,(g.x1-1)/kTileW);
            const int ty0=std::max(0,g.y0/kTileH), ty1=std::min(tilesY-1,(g.y1-1)/kTileH);
            for (int ty=ty0;ty<=ty1;++ty)
                for (int tx=tx0;tx<=tx1;++tx) lists[ty*tilesX+tx].push_back(uint32_t(k));
        }
        std::vector<uint32_t> ids;
        std::vector<IgsTileMeta> meta(numTiles);
        for (int t=0;t<numTiles;++t) {
            meta[t].offset=uint32_t(ids.size());
            meta[t].count=uint32_t(lists[t].size());
            maxCount=std::max(maxCount,meta[t].count);
            ids.insert(ids.end(),lists[t].begin(),lists[t].end());
        }
        buildMs=MonoNowMs()-tb0;
        tiles=uint32_t(numTiles);
        entries=uint32_t(ids.size());
        maxTileCount=maxCount;
        std::vector<float> out;
        IgsVkForward::Timings tm;
        if (!runner.Run(pv,ids,meta,width,height,tilesX,tilesY,out,tm,err)) return false;
        uploadMs=tm.uploadMs; gpuMs=tm.gpuMs; readbackMs=tm.readbackMs;
        IgsVkForward::Timings tw;
        constexpr uint32_t kWarmBatch=64u;
        if (!runner.Run(pv,ids,meta,width,height,tilesX,tilesY,out,tw,err,kWarmBatch)) return false;
        warmGpuMs=tw.gpuMs;
        double maxd=0.0, sumd=0.0;
        for (int i=0;i<width*height;++i) {
            const V &c=finalRgb[i];
            const double dr=double(c.x)-double(out[4*i+0]);
            const double dg=double(c.y)-double(out[4*i+1]);
            const double db=double(c.z)-double(out[4*i+2]);
            const double e=std::sqrt(dr*dr+dg*dg+db*db);
            if (e>maxd) maxd=e;
            sumd+=e;
        }
        maxDiff=maxd;
        meanDiff=sumd/double(width*height);
        return true;
    }

    float stepPair(const View &a, const View &b, bool high, float decay) {
        if (degree>1) extraGrad.resize(gs.size());
        if (solo && live) params.resize(gs.size());
        else params.assign(gs.size(),PParam{});
        float ea=viewGrads(a,high,params);
        float eb=solo?ea:viewGrads(b,high,params);
        double tApply=MonoNowMs();
        if (!applyParams(decay,solo?1:2)) return std::numeric_limits<float>::quiet_NaN();
        profApply+=MonoNowMs()-tApply;
        return .5f*(ea+eb);
    }

    float evalView(const View &view) {
        return renderForward(view,true,W);
    }

    // Both CPU and Vulkan accumulate these statistics in Gaussian. Mode 0
    // keeps the original schedule, 1 refills/recycles slots, 2 also changes
    // the split geometry. Counts exclude the initial seeds and all prunes.
    int densityMode=0, densityAdded=0, densityReplaced=0;

    static void ResetChild(Gaussian &h, float sigmaScale, float alphaScale) {
        h.sigma*=sigmaScale;
        h.sigmaY*=sigmaScale;
        h.sigmaZ*=sigmaScale;
        h.alpha=std::clamp(h.alpha*alphaScale,.005f,.98f);
        std::fill_n(h.m,19,0.f);
        std::fill_n(h.v,19,0.f);
        h.corr1=h.corr2=0.f;
        h.score=0.f; h.intervalScore=0.f; h.maxScreenSigma=0.f;
        h.vis=0; h.intervalVis=0; h.intervalGrad={}; h.everVisible=true;
    }

    void densifyAndPrune(int step, int total, bool densifyNow, bool pruneNow, bool resetNow) {
        if (resetNow) {
            for (auto &g:gs) {
                g.alpha=std::clamp(g.alpha*.90f,.005f,.98f);
                g.m[7]=0.f; g.v[7]=0.f;
            }
        }
        const bool afterWarm=step>=std::max(5,total/10);
        const float pruneAlpha=pruneNow?.045f:(step>total/2?.03f:.01f);
        auto discard=[&](const Gaussian &g) {
            return !std::isfinite(g.p.dot(g.p)+g.color.dot(g.color)+g.sigma+g.alpha+g.sigmaY+g.sigmaZ)
                   || (afterWarm && !g.everVisible) || g.alpha<pruneAlpha;
        };
        const bool refill=densityMode!=0, rebalance=densityMode==2;
        if (refill) {
            // Stable in-place compaction retains the allocation at saturation.
            gs.erase(std::remove_if(gs.begin(),gs.end(),discard),gs.end());
        } else {
            std::vector<Gaussian> keep;
            keep.reserve(std::min<size_t>(gs.size(),kMaxGaussians));
            for (const auto &g:gs) if (!discard(g)) keep.push_back(g);
            gs.swap(keep);
        }
        const int room=std::max(0,std::min(liveLimit,kMaxGaussians)-int(gs.size()));
        const bool late=step*10>=total*4;
        const int recycle=refill && late && !resetNow ? int(gs.size())/100 : 0;
        if (densifyNow && (room || recycle)) {
            const bool expand=grow && late;
            float rate=expand?.16f:.06f;
            int cap=expand?12288:4096;
            if (refill) {
                if (grow) rate=late?.16f:.12f;
                else if (late) rate=liveLimit<=64000?.09f:.13f;
                cap=liveLimit<=64000?5760:12288;
            }
            int want=std::min({int(gs.size()*rate),room+recycle,cap});
            using Ranked=std::pair<float,int>;
            std::vector<Ranked> cand, weak;
            cand.reserve(gs.size());
            for (int i=0; i<int(gs.size()); ++i) {
                const auto &g=gs[i];
                if (g.intervalVis<=0) continue;
                if (g.alpha<=.08f) {
                    // Victims cannot be split parents. Protect new, rarely seen
                    // and currently unseen points even when the pool is full.
                    if (want>room && g.vis>=6 && std::isfinite(g.score+g.intervalScore)) {
                        weak.emplace_back(std::max(g.score/g.vis,g.intervalScore/g.intervalVis),i);
                    }
                    continue;
                }
                if (longestAxis(g)<=.0007f*depthUnit) continue;
                // Add one zero observation to temper single-view spikes.
                float rank=g.intervalScore/(g.intervalVis+int(refill));
                if (refill && (!(rank>0.f) || !std::isfinite(rank))) continue;
                if (rebalance && g.maxScreenSigma>1.6f) rank*=1.25f;
                cand.emplace_back(rank,i);
            }
            want=std::min({want,int(cand.size()),room+int(weak.size())});
            if (want>0 && !cand.empty()) {
                auto better=[refill](const Ranked &a,const Ranked &b) {
                    return refill && a.first==b.first ? a.second<b.second : a.first>b.first;
                };
                if (int(cand.size())>want) {
                    std::nth_element(cand.begin(),cand.begin()+want,cand.end(),better);
                    cand.resize(want);
                }
                int replace=std::max(0,want-room);
                if (replace) {
                    // Reuse a slot only with a clear score margin against
                    // even the weakest selected parent. No extra render pass.
                    const float limit=.1f*std::max_element(cand.begin(),cand.end(),better)->first;
                    weak.erase(std::remove_if(weak.begin(),weak.end(),
                               [limit](const Ranked &p){return p.first>=limit;}),weak.end());
                    if (int(weak.size())<replace) {
                        replace=int(weak.size());
                        std::nth_element(cand.begin(),cand.begin()+room+replace,cand.end(),better);
                        cand.resize(room+replace);
                    } else if (int(weak.size())>replace) {
                        std::nth_element(weak.begin(),weak.begin()+replace,weak.end());
                    }
                }
                std::vector<Gaussian> added; added.reserve(cand.size());
                for (const auto &ce:cand) {
                    int idx=ce.second; Gaussian &g=gs[idx];
                    V dir=g.intervalGrad; float len2=dir.dot(dir);
                    if (len2<1e-8f) dir={0,1,0}; else dir=dir*(1.f/std::sqrt(len2));
                    if (splitAxis) {
                        // InstantGS long-axis geometry. Retain mobile gradient ranking
                        // and the per-event growth limit to bound the raster cost.
                        const V s=scales(g);
                        int axis=s.y>s.x ? 1 : 0;
                        if (s.z>CompOf(s,axis)) axis=2;
                        V off{}; AddComp(off,axis,CompOf(s,axis));
                        if (rotate) off=rotations[g.slot].q.world(off);
                        Gaussian a=g;
                        // The alternative preserves the parent covariance:
                        // .8^2 + .6^2 = 1 along the split axis, others unchanged.
                        // Thin splats conserve mass (2*.8*.625=1), with a
                        // modest opacity allowance for overlap on opaque ones.
                        const float major=rebalance?.8f:.55f;
                        if (rebalance) {
                            off=off*.6f;
                            ResetChild(a,1.f,.625f+.125f*g.alpha);
                        } else ResetChild(a,.89302855f,.8f);
                        if (axis==0) a.sigma=major*s.x;
                        if (axis==1) a.sigmaY=major*s.y;
                        if (axis==2) a.sigmaZ=major*s.z;
                        Gaussian b=a;
                        a.p=g.p-off; b.p=g.p+off;
                        gs[idx]=a; added.push_back(b);
                    } else if (g.maxScreenSigma<1.6f) {
                        Gaussian child=g; ResetChild(child,1.f,.85f);
                        added.push_back(child);
                    } else {
                        Gaussian a=g,b=g;
                        V off=dir*(g.sigma*.35f);
                        if (shape==Shape::AxisAligned) {
                            V scaled=(rotate?rotations[g.slot].q.local(dir):dir)*scales(g);
                            off=dir*(std::sqrt(scaled.dot(scaled))*.35f);
                        }
                        a.p=g.p-off; b.p=g.p+off;
                        // Equal isotropic children cannot preserve the full
                        // covariance. Match the trace at the existing .35 offset.
                        const float shrink=rebalance?.97937055f:.78f;
                        const float opacity=rebalance?.52f+.24f*g.alpha:.82f;
                        ResetChild(a,shrink,opacity); ResetChild(b,shrink,opacity);
                        gs[idx]=a; added.push_back(b);
                    }
                }
                if (siblings) {
                    // Same stable survivor order and adjacent children as
                    // the Vulkan scan. Remove victims first so expansion
                    // can proceed backwards without overwriting a source.
                    const int old=int(gs.size());
                    std::vector<int> birth(old,-1);
                    for(int i=0;i<replace;++i)birth[weak[i].second]=-2;
                    for(int i=0;i<int(cand.size());++i)birth[cand[i].second]=i;
                    int keep=old;
                    if(replace) {
                        keep=0;
                        for(int i=0;i<old;++i)if(birth[i]!=-2){
                            if(i!=keep){gs[keep]=gs[i];birth[keep]=birth[i];}
                            ++keep;
                        }
                    }
                    int end=keep+int(added.size());
                    gs.resize(end);
                    for(int i=keep-1;i>=0;--i){
                        if(birth[i]>=0)gs[--end]=added[birth[i]];
                        --end;
                        if(i==end)break; // the remaining prefix stays in place
                        gs[end]=gs[i];
                    }
                } else {
                    for (int i=0;i<replace;++i) gs[weak[i].second]=added[i];
                    gs.insert(gs.end(),added.begin()+replace,added.end());
                }
                densityReplaced+=replace;
                densityAdded+=int(added.size())-replace;
            }
        }
        for (auto &g:gs) {
            g.intervalScore=0.f; g.intervalVis=0; g.intervalGrad={}; g.maxScreenSigma=0.f;
        }
        if (densifyNow) ++densifyEvents;
        if (pruneNow) ++pruneEvents;
        if (degree>1 || rotate) compactSideData();
    }
};

#ifdef IGS_REPLAY
bool ScoreHeldOut(Trainer &model, const std::string &path, std::string &metrics);
#endif

// Reuse the two per-view MSEs returned at segment completion. A change of
// resolution changes the noise floor, so comparisons never cross a level.
#include "vk_igs/igs_sampling.inl"
#include "vk_igs/igs_depth_seed.inl"

struct ViewProgress {
    struct Camera {
        double db=0, gain=0;
        int visits=0, extra=0, last=-1;
    };
    std::vector<Camera> level;
    std::vector<int> visits, full;
    int swaps=0;
    explicit ViewProgress(int n):level(n),visits(n),full(n) {}
    void reset() { std::fill(level.begin(),level.end(),Camera{}); }
    void observe(int i, int k, double mse, bool high) {
        auto &v=level[i];
        const double q=-10.*std::log10(std::max(1e-12,mse));
        if(v.visits) {
            v.gain=.65*v.gain+.35*(q-v.db);
            v.db+=.5*(q-v.db);
        } else v.db=q;
        ++v.visits; v.last=k;
        ++visits[i];
        if(high) ++full[i];
    }
    void assign(int &a, int &b, int k) {
        const int n=int(level.size());
        // The original plan shuffles every floor(n/2) pairs. Protect an
        // entire sweep out of two. Only move a well-covered, easy slot.
        if(n<4 || (k/(n/2))%2==0 || k%2) return;
        double mean=0;
        for(const auto &v:level) {
            if(v.visits<2) return;
            mean+=v.db/n;
        }
        auto priority=[&](int i) {
            const auto &v=level[i];
            return std::clamp((mean-v.db)*.2,-1.,1.)+
                   std::clamp(v.gain*2.,-.5,.8)-.45*v.extra;
        };
        int &donor=priority(a)<priority(b)?a:b;
        if(level[donor].extra<=-2 || priority(donor)>0.) return;
        int best=-1;
        double target=priority(donor)+.45;
        for(int i=0;i<n;++i) {
            if(i==a || i==b || level[i].extra>=3 || k-level[i].last<4) continue;
            double p=priority(i);
            if(p>target) {target=p; best=i;}
        }
        if(best<0) return;
        --level[donor].extra;
        ++level[best].extra;
        donor=best;
        ++swaps;
    }
    // Compare the same cameras once per two sweeps at 168. A single hard
    // image cannot hold the entire run at half resolution.
    std::vector<double> anchor, gains;
    int switchStep=0;
    bool plateau(int step,int total,bool relative) {
        std::vector<double> diff;
        for(size_t i=0;i<level.size();++i) {
            if(!level[i].visits) return false;
            if(!anchor.empty()) diff.push_back(level[i].db-anchor[i]);
        }
        anchor.clear();
        for(const auto &v:level) anchor.push_back(v.db);
        if(diff.empty()) return false;
        std::sort(diff.begin(),diff.end());
        gains.push_back(diff[(diff.size()*3)/5]);
        if(gains.size()<2 || step*100<(relative?62:68)*total) return false;
        // The absolute threshold can miss a slowdown on high-contrast
        // subjects. Compare two windows against half the initial pace.
        double threshold=relative?std::max(.12,.25*(gains[0]+gains[1])):.12;
        if(std::max(gains.back(),gains[gains.size()-2])>threshold) return false;
        switchStep=step;
        return true;
    }
    std::string report() const {
        std::ostringstream s;
        s<<",\"switchOnPlateau\":"<<switchStep<<",\"halfGainDb\":[";
        for(size_t i=0;i<gains.size();++i) s<<(i?",":"")<<gains[i];
        s<<"],\"viewReassignments\":"<<swaps;
        for(auto *counts:{&visits,&full}) {
            s<<(counts==&visits?",\"viewVisits\":[":",\"fullVisits\":[");
            for(size_t i=0;i<counts->size();++i)s<<(i?",":"")<<(*counts)[i];
            s<<"]";
        }
        return s.str();
    }
};

int ParsePairSteps(const std::string &name) {
    constexpr int kDefaultPairSteps=1000;
    const auto pos=name.find("QP");
    if (pos!=std::string::npos) {
        int v=0; bool any=false;
        for (size_t i=pos+2;i<name.size() && name[i]>='0' && name[i]<='9';++i) {
            v=v*10+(name[i]-'0'); any=true;
        }
        if (any && v>=16 && v<=2000) return v;
    }
    return kDefaultPairSteps;
}

static void DumpInput(const Input &input, const std::string &work) {
    FILE *fp=std::fopen((work + "/igs_mobile_input.bin").c_str(), "wb");
    if (!fp) return;
    const char magic[8]={'I','G','S','I','N','P','0','1'};
    const int32_t n=int32_t(input.cameras.size()), m=int32_t(input.landmarks.size()), w=int32_t(Side);
    std::fwrite(magic, 1, 8, fp);
    std::fwrite(&n, 4, 1, fp); std::fwrite(&m, 4, 1, fp); std::fwrite(&w, 4, 1, fp);
    for (const auto &c : input.cameras) {
        std::fwrite(c.c2w, sizeof(float), 16, fp);
        std::fwrite(c.K, sizeof(float), 9, fp);
        std::fwrite(&c.width, sizeof(float), 1, fp);
        std::fwrite(&c.height, sizeof(float), 1, fp);
    }
    const size_t rgbBytes=size_t(Side)*Side*3;
    std::vector<uint8_t> zeros(rgbBytes, 0);
    for (int32_t i=0;i<n;++i) {
        const auto &rgb=input.rgb[static_cast<size_t>(i)];
        if (rgb.size()>=rgbBytes) std::fwrite(rgb.data(), 1, rgbBytes, fp);
        else std::fwrite(zeros.data(), 1, rgbBytes, fp);
    }
    for (const auto &p : input.landmarks) std::fwrite(p.data(), sizeof(float), 3, fp);
    std::fclose(fp);
}

// Diagnostics only. The optimizer runs independently of the Vulkan driver.
std::string GpuInfo() {
    VkApplicationInfo a{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    a.apiVersion=VK_API_VERSION_1_1;
    VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ci.pApplicationInfo=&a;
    VkInstance inst{};
    if (vkCreateInstance(&ci,nullptr,&inst)!=VK_SUCCESS) return "unavailable";
    VkPhysicalDevice dev{};
    uint32_t n=1;
    std::string name="unknown";
    if (vkEnumeratePhysicalDevices(inst,&n,&dev)>=0 && n) {
        VkPhysicalDeviceProperties p{};
        vkGetPhysicalDeviceProperties(dev,&p);
        name=p.deviceName;
        VkPhysicalDeviceShaderAtomicFloatFeaturesEXT af{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT};
        VkPhysicalDeviceFeatures2 f{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        f.pNext=&af;
        vkGetPhysicalDeviceFeatures2(dev,&f);
        name+=af.shaderBufferFloat32AtomicAdd?" atomicAddF32=yes":" atomicAddF32=no";
    }
    vkDestroyInstance(inst,nullptr);
    return name;
}

// A faint splat in front of a surface in several views may be floating in
// free space. Veto removal if even one view has nearby opaque support.
static std::vector<uint8_t> Floaters(const std::vector<Gaussian> &gs,const std::vector<View> &views) {
    constexpr int side=W/4;
    auto project=[](const View &v,V p,float &z) {
        const V q=v.camera(p);
        z=q.z;
        if (!(z>0)) return -1;
        const float x=v.fx*q.x/z+v.cx, y=v.fy*q.y/z+v.cy;
        if (!(x>=0 && x<W && y>=0 && y<W)) return -1;
        return (int(y)/4)*side+int(x)/4;
    };
    const int count=int(views.size());
    std::vector<std::vector<float>> depth(count,std::vector<float>(side*side));
    TrainFor(count,[&](int i,int) {
        for(const auto &g:gs) if(g.alpha>=.50f) {
            float z;
            int k=project(views[i],g.p,z);
            if(k>=0 && (!depth[i][k] || z<depth[i][k])) depth[i][k]=z;
        }
    });
    std::vector<uint8_t> drop(gs.size());
    TrainFor(int(gs.size()),[&](int j,int) {
        const auto &g=gs[j];
        if(!(g.alpha>=.04f && g.alpha<.30f)) return;
        int first=count,last=-1,votes=0;
        for(int i=0;i<count;++i) {
            float z;
            int k=project(views[i],g.p,z);
            if(k<0) continue;
            const float d=depth[i][k];
            if(std::abs(z-d)<.12f*d) return;
            if(z<.72f*d) {
                first=std::min(i,first);
                last=i;
                ++votes;
            }
        }
        drop[j]=votes>=4 && last-first>=4;
    });
    return drop;
}

#include "vk_igs/igs_online.inl"
#include "vk_igs/igs_refine.inl"

void Execute(void *,void *ptr) {
    Job &j=*static_cast<Job*>(ptr);
    auto fail=[&](std::string msg) { j.result="{\"ok\":false,\"error\":\""+JsonEscapeCommon(msg)+"\"}"; };
    if(j.name=="REFINE_NEXT" || j.name=="REFINE_RELEASE") {
        if(!viewerTraining || viewerTraining->scene!=j.scene || j.work!=j.scene)
            return fail("No matching viewer session");
        std::string err;
        if(j.name=="REFINE_RELEASE") {
            viewerTraining.reset();
            j.result=R"({"ok":true})";
        } else if(!viewerTraining->next(j,err)) {
            viewerTraining.reset();
            fail(err.empty()?"Viewer refinement failed":err);
        } else if(viewerTraining->done==viewerTraining->endStep) viewerTraining.reset();
        return;
    }
    viewerTraining.reset();
    double start=MonoNowMs();
    const bool online=j.name.find("_ONLINE")!=std::string::npos;
    const bool quickLive=online && j.name.find("_QUICKLIVE")!=std::string::npos;
    const bool guardHorizon=quickLive && j.name.find("_FARB08")!=std::string::npos;
    const auto window=j.work+"/rolling";
    Input input;
    {
        std::lock_guard<std::mutex> lock(inputMutex);
        if (pending.directory!=(online?window:j.work)) return fail("请重新进行 AR 采集，未取得稠密相机");
        input=std::move(pending);
        pending=Input{};
    }
#ifndef IGS_REPLAY
    if(!online) {
        ArOverlapDrainAndReleaseAllModels();
        ReleaseEarlyStageAPreload();
    }
#endif
    int n=int(input.cameras.size());
    if (n<10 || input.landmarks.size()<24)
        return fail("有效相机或三角点不足，请对准纹理清晰的静物平稳移动");
    if (!online && j.name.find("DUMP_INPUT") != std::string::npos) DumpInput(input, j.work);
    const bool aniso=j.name.find("_ANISO")!=std::string::npos;
    const bool rotate=j.name.find("_ROT")!=std::string::npos;
    if (rotate && !aniso) return fail("_ROT requires _ANISO");
    const bool pinhole=j.name.find("_PINHOLE")!=std::string::npos;
    if (aniso && pinhole) return fail("Choose _ANISO or _PINHOLE");
    const bool pyramid=j.name.find("_PYR")!=std::string::npos;
    const bool fine=j.name.find("_FINE")!=std::string::npos;
    const int desiredSH=j.name.find("_SH3")!=std::string::npos?3:(j.name.find("_SH2")!=std::string::npos?2:1);
    const bool timed=j.name.find("_LIMIT")!=std::string::npos;
    const bool solo=j.name.find("_SOLO")!=std::string::npos;
    const bool live=j.name.find("_LIVE")!=std::string::npos;
    const bool cut=j.name.find("_CUT")!=std::string::npos;
    const bool late=j.name.find("_LATE")!=std::string::npos;
    const bool vkShape=j.name.find("_VKELL")!=std::string::npos;
    const bool occVk=j.name.find("_OCC")!=std::string::npos;
    const bool sparseVk=j.name.find("_SPARSE")!=std::string::npos;
    const bool warpVk=j.name.find("_WARP")!=std::string::npos;
    const bool pickVk=j.name.find("_PICK")!=std::string::npos;
    const bool rankVk=pickVk || j.name.find("_RANK")!=std::string::npos;
    const bool localVk=j.name.find("_LOCAL")!=std::string::npos;
    const bool atomVk=j.name.find("_ATOM")!=std::string::npos;
    if (atomVk && (!warpVk || j.name.find("_MASK")==std::string::npos)) return fail("_ATOM requires _MASK and _WARP");
    if (localVk && !vkShape) return fail("_LOCAL requires _VKELL");
    if (rankVk && !warpVk) return fail("_RANK requires _WARP");
    const bool blockVk=j.name.find("_BLOCK")!=std::string::npos;
    const bool fuseVk=j.name.find("_FUSE")!=std::string::npos;
    const bool patchVk=j.name.find("_PATCH")!=std::string::npos;
    if (patchVk && !fuseVk) return fail("_PATCH requires _FUSE");
    const bool mergeVk=j.name.find("_MERGE")!=std::string::npos;
    const uint32_t leanVk=j.name.find("_MASK")!=std::string::npos ? 3u : j.name.find("_NATIVE")!=std::string::npos ? 2u : j.name.find("_LEAN")!=std::string::npos ? 1u:0u;
    if ((mergeVk && !vkShape) || (leanVk && !(occVk && sparseVk)))
        return fail("Use VKELL for MERGE and OCC+SPARSE for LEAN/NATIVE");
    const bool tuneVk=j.name.find("_TUNE")!=std::string::npos;
    if ((fuseVk||tuneVk) && !occVk) return fail("_FUSE and _TUNE require _OCC");
    const uint32_t cacheVk=j.name.find("_CACHE")!=std::string::npos ? 3u :
        j.name.find("_FCACHE")!=std::string::npos ? 1u : j.name.find("_BCACHE")!=std::string::npos ? 2u : 0u;
    if (cacheVk && !occVk) return fail("_CACHE requires _OCC");
    if (blockVk && !occVk) return fail("_BLOCK requires _OCC");
    if (warpVk && !(sparseVk||occVk)) return fail("_WARP requires _OCC or _SPARSE");
    const bool gpuDensity=j.name.find("_GPUD")!=std::string::npos;
    const bool absRank=j.name.find("_ABS")!=std::string::npos;
    const bool momentVk=j.name.find("_MOMENT")!=std::string::npos;
    if (momentVk && (!atomVk || absRank)) return fail("_MOMENT needs ATOM without ABS");
    const bool slowXYZ=j.name.find("_DRIFT")!=std::string::npos;
    const bool slowRGB=j.name.find("_CHROMA")!=std::string::npos;
    const bool logit=j.name.find("_LOGIT")!=std::string::npos;
    const bool touched=j.name.find("_TOUCH")!=std::string::npos;
    const bool areaNorm=j.name.find("_AREA")!=std::string::npos;
    const bool dssimOne=j.name.find("_DSSIM")!=std::string::npos;
    const bool stretch=j.name.find("_STRETCH")!=std::string::npos;
    // Two decimal digits per optional ablation knob. Only consume complete
    // tokens. For example, _LATE does not set the opacity learning rate.
    auto knob=[&](const char *tag,int maxVal,int defaultVal=0) {
        size_t i=j.name.find(tag);
        while(i!=std::string::npos) {
            const size_t start=i+std::strlen(tag);
            if(start+2<=j.name.size() && (start+2==j.name.size()||j.name[start+2]=='_') &&
               j.name[start]>='0' && j.name[start]<='9' && j.name[start+1]>='0' && j.name[start+1]<='9') {
                int v=(j.name[start]-'0')*10+j.name[start+1]-'0';
                return v>0 && v<=maxVal?v:-1;
            }
            i=j.name.find(tag,i+1);
        }
        return defaultVal;
    };
    const int ls=knob("_LS",63),la=knob("_LA",31),lx=knob("_LX",63),lc=knob("_LC",63),lr=knob("_LR",63);
    const int l1=knob("_LL",99),ss=knob("_SS",99);
    const uint32_t pool=j.name.find("_PHOTO")!=std::string::npos?1u:
                        j.name.find("_QUAD")!=std::string::npos?2u:
                        j.name.find("_POOL")!=std::string::npos?4u:0u;
    if((pool||l1||ss) && (!fuseVk || !vkShape || patchVk || l1<0 || ss<0))
        return fail("Loss options need VKELL FUSE without PATCH");
    if(std::min({ls,la,lx,lc,lr})<0) return fail("Learning-rate override out of range");
    const uint32_t rates=(uint32_t(ls)<<3)|(uint32_t(la)<<9)|(uint32_t(lx)<<14)|
                         (uint32_t(lc)<<20)|(uint32_t(lr)<<26);
    const bool cool=j.name.find("_COOL")!=std::string::npos;
    if((touched||areaNorm||dssimOne||stretch||cool||rates) && (!vkShape||!mergeVk))
        return fail("GPU optimizer variants need VKELL and MERGE");
    const bool burst=j.name.find("_BURST")!=std::string::npos;
    const bool ramp=j.name.find("_RAMP")!=std::string::npos;
    const int curve=knob("_CV",60),splitStart=knob("_DS",95,10),splitEnd=knob("_DE",98,75);
    const int freq=knob("_DN",50,25),pruneCut=knob("_PT",99,45);
    if(std::min({curve,splitStart,splitEnd,freq,pruneCut})<0 || splitStart>=splitEnd ||
       (curve && (burst||ramp)) || ((curve||splitStart!=10||splitEnd!=75||freq!=25||pruneCut!=45) && !gpuDensity))
        return fail("Check GPU growth schedule. CV, RAMP and BURST are mutually exclusive");
    const int clip=knob("_CL",99);
    if(clip && (clip<0 || !gpuDensity))return fail("CL needs GPUD");
    if(ramp && (burst||!gpuDensity)) return fail("RAMP needs GPUD without BURST");
    if (absRank && (!gpuDensity || !atomVk)) return fail("_ABS needs ATOM and GPUD");
    if (burst && !gpuDensity) return fail("_BURST needs GPUD");
    if ((slowXYZ||slowRGB||logit) && !vkShape) return fail("GPU rate variants require VKELL");
    const bool residentVk=gpuDensity || j.name.find("_RES")!=std::string::npos;
    const bool bankVk=j.name.find("_BANK")!=std::string::npos;
    const bool eyes=j.name.find("_EYES")!=std::string::npos;
    if(eyes && (!bankVk || !atomVk || j.name.find("_NPUM")!=std::string::npos))
        return fail("EYES requires BANK and ATOM without NPUM");
    const bool regVk=j.name.find("_REG")!=std::string::npos;
    const uint32_t order=uint32_t(j.name.find("_ORDER")!=std::string::npos)|
                         (uint32_t(j.name.find("_BINS")!=std::string::npos)<<1u);
    if (order && (regVk||!rankVk)) return fail("ORDER and BINS need PICK/RANK without REG");
    const bool duoVk=j.name.find("_DUO")!=std::string::npos;
    const uint32_t light=j.name.find("_LIGHT32")!=std::string::npos?32u:
                         j.name.find("_LIGHT64")!=std::string::npos?64u:
                         j.name.find("_LIGHT")!=std::string::npos?128u:0u;
    if(light && (!atomVk || !rankVk || !duoVk))
        return fail("LIGHT needs ATOM PICK DUO");
    const uint32_t waveUntil=j.name.find("_WAVE2")!=std::string::npos?168u:
                             j.name.find("_WAVE")!=std::string::npos?84u:0u;
    const uint32_t laneVk=j.name.find("_TWIN")!=std::string::npos?3u:
                          j.name.find("_SPAN")!=std::string::npos?4u:
                          j.name.find("_LANEADD")!=std::string::npos?2u:
                          j.name.find("_LANE")!=std::string::npos?1u:0u;
    if(waveUntil && (!duoVk || (!tuneVk && !blockVk)))return fail("WAVE needs DUO TUNE or DUO BLOCK");
    const bool midBins=j.name.find("_GPU40")!=std::string::npos;
    const uint32_t joint=midBins ? 168u : j.name.find("_JOINT4")!=std::string::npos?84u:
                         j.name.find("_JOINT")!=std::string::npos?168u:0u;
    if(joint && (!light || waveUntil<joint))return fail("JOINT needs WAVE2 and LIGHT");
    if(laneVk && !atomVk) return fail("LANE requires ATOM");
    const int alphaFloor=knob("_VIS",80), transCut=knob("_END",80), emaPct=knob("_EMA",99);
    const bool mass=j.name.find("_MASS")!=std::string::npos;
    const bool narrow=j.name.find("_NARROW")!=std::string::npos;
    const bool align=j.name.find("_ALIGN")!=std::string::npos;
    const bool footprint=j.name.find("_FOOT")!=std::string::npos;
    if(std::min({alphaFloor,transCut,emaPct})<0 || (mass&&narrow))return fail("Invalid training window");
    if((alphaFloor||transCut)&&(!duoVk||!bankVk||leanVk!=3u))
        return fail("VIS and END require DUO BANK MASK");
    if((mass||narrow||align||footprint||emaPct) && (!gpuDensity||!bankVk))
        return fail("Split and EMA variants require GPUD and BANK");
    const bool morton=j.name.find("_MORTON")!=std::string::npos;
    const bool nearby=j.name.find("_SIBLING")!=std::string::npos;
    if(nearby && vkShape && !gpuDensity) return fail("Vulkan SIBLING requires GPUD");
    const bool row8=j.name.find("_ROW8")!=std::string::npos;
    const bool privateGrad=j.name.find("_GPU04")!=std::string::npos;
    const bool unique=privateGrad || j.name.find("_UNIQUE")!=std::string::npos;
    if(privateGrad && (row8 || !warpVk || !aniso || !bankVk || !rankVk))
        return fail("GPU04 requires banked WARP RANK anisotropic gradients without ROW8");
    if((row8 || unique) && (!atomVk||eyes||!fuseVk)) return fail("ROW8 and UNIQUE need ATOM FUSE without EYES");
    const uint32_t options=uint32_t(mass)|(uint32_t(narrow)<<1u)|(uint32_t(align)<<2u)|
        (uint32_t(footprint)<<3u)|(uint32_t(nearby)<<4u)|(uint32_t(row8)<<5u)|(uint32_t(unique)<<6u)|(uint32_t(privateGrad)<<7u);
    const bool dotVk=j.name.find("_DOT")!=std::string::npos;
    const bool affineVk=j.name.find("_AFFINE")!=std::string::npos;
    const uint32_t sweepVk=j.name.find("_BAND")!=std::string::npos?1u:j.name.find("_SWEEP")!=std::string::npos?2u:0u;
    if(sweepVk && !affineVk) return fail("BAND/SWEEP require AFFINE");
    uint32_t stripVk=j.name.find("_PIXEL")!=std::string::npos ? 2u : j.name.find("_STRIP")!=std::string::npos ? 1u:0u;
    const bool pairVk=j.name.find("_MATPAIR")!=std::string::npos;
    const bool fetchVk=j.name.find("_FETCH")!=std::string::npos;
    const uint32_t contractVk=pairVk?1u:fetchVk?2u:0u;
    if (contractVk && (pairVk==fetchVk || !atomVk || dotVk || absRank || stripVk || momentVk!=pairVk ||
                      j.name.find("_NPUM")!=std::string::npos))
        return fail("MATPAIR needs MOMENT and FETCH needs direct ATOM");
    if(stripVk && (!atomVk||momentVk||absRank||dotVk)) return fail("STRIP and PIXEL require plain ATOM");
    if (affineVk && (patchVk || !fuseVk)) return fail("AFFINE requires FUSE without PATCH");
    if((regVk&&!rankVk) || (duoVk&&leanVk!=3u) || (dotVk&&(!atomVk||momentVk||absRank)))
        return fail("REG needs PICK/RANK, DUO needs MASK, DOT needs plain ATOM");
    if(bankVk && (!fuseVk || !mergeVk || !residentVk)) return fail("_BANK requires FUSE MERGE and resident state");
    if ((occVk||sparseVk||residentVk) && !vkShape) return fail("Use VKELL for stream/resident modes");
    const bool traceVk=j.name.find("_TRACE")!=std::string::npos && vkShape && !solo;
    const bool externalMoments=j.name.find("_NPUM")!=std::string::npos;
    if(externalMoments && (!momentVk || !vkShape || traceVk || j.name.find("_PREVIEW")==std::string::npos))
        return fail("_NPUM requires VKELL MOMENT PREVIEW without TRACE");
#ifndef IGS_ENABLE_MOMENT_NPU
    if(externalMoments) return fail("Build with NNRt moment support");
#endif
    const bool fastVk=j.name.find("_FASTVK")!=std::string::npos;
    const bool cullVk=fastVk || j.name.find("_CULL")!=std::string::npos;
    if (cullVk && !vkShape) return fail("_CULL and _FASTVK require _VKELL");
    if (vkShape && (!aniso || j.name.find("CPU_FORCE")!=std::string::npos))
        return fail("_VKELL requires _ANISO and no CPU_FORCE");
    const int shStart=knob("_HS",99,35);
    const bool grouped=j.name.find("_GROUP")!=std::string::npos;
    const bool compactPair=j.name.find("_GPU05")!=std::string::npos;
    if(compactPair && (!grouped || solo || !mergeVk || !residentVk))
        return fail("GPU05 requires paired resident GROUP SH3 MERGE");
    const bool lowerBand=grouped && desiredSH<3;
    if(grouped && (!vkShape || (lowerBand && (!gpuDensity || !bankVk || !mergeVk ||
           j.name.find(desiredSH==1?"_SH1":"_SH2")==std::string::npos))))
        return fail("Grouped SH needs VKELL with an explicit SH degree and resident bank");
    if(shStart<0) return fail("Invalid SH activation percentage");
    if(vkShape && desiredSH>1 && (!gpuDensity || !bankVk || eyes || externalMoments ||
       j.name.find("_PREVIEW")==std::string::npos))
        return fail("Higher Vulkan SH needs GPUD BANK PREVIEW without EYES or NPUM");
    const bool cpuProjection=!vkShape && (aniso || pinhole || pyramid || desiredSH>1 || timed || solo || live || cut || late);
    // Leave time for a last prune and PLY/metadata writes. The standalone
    // replay clock includes opening and reading the input. In the app, poses
    // and frames have already been delivered to Execute.
#ifdef IGS_REPLAY
    const double budgetStart=j.replayStartMs;
#else
    const double budgetStart=start;
#endif
    // The app can subtract time already spent in pose estimation, in
    // tenths of a second. Existing benchmark runs keep the 9.1 s default.
    const int budget10=knob("_BUDGET",95,91);
    if (budget10<10 || (!timed && budget10!=91))
        return fail("Use _LIMIT_BUDGET10..95 for a timed run");
    const double stopMs=budget10*100.;
    std::string gpu=cpuProjection?"disabled for CPU projection":vkShape?"Vulkan ellipsoids":GpuInfo();
    ViewerNotifyTierReady(1,3,"多视角深度初始化");
    std::vector<View> views(n);
    TrainFor(n,[&](int i,int) { views[i].init(input.cameras[i],input.rgb[i]); });
    if (pyramid || late) TrainFor(n,[&](int i,int) { views[i].makeQuarter(); });
    const bool pcCloud=j.name.find("_DPSEED")!=std::string::npos;
    const bool pcMix=j.name.find("_DPMIX")!=std::string::npos;
    std::vector<Gaussian> pcSeeds;
    if(pcMix && !pcCloud)return fail("DPMIX needs DPSEED");
    if(pcCloud && !LoadPcSeeds(j.work+"/igs_pc_seeds.bin",input,views,pcSeeds))
        return fail("Missing or incompatible PC seed cloud");
    input.rgb.clear();
    std::vector<V> points;
    std::vector<float> depths;
    for (auto &p:input.landmarks) {
        V v{p[0],p[1],p[2]};
        if (!std::isfinite(v.dot(v))) continue;
        points.push_back(v);
        float z=views[n/2].camera(v).z;
        if (z>.01f) depths.push_back(z);
    }
    if (depths.size()<12) return fail("稀疏深度不足，请重新采集");
    Trainer model;
    model.live=live; model.solo=solo; model.cut=cut;
    model.antialias=j.name.find("_MIP")!=std::string::npos;
    if (model.antialias && !aniso && !pinhole) return fail("_MIP requires _ANISO or _PINHOLE");
    model.shape=aniso?Shape::AxisAligned:(pinhole?Shape::Pinhole:Shape::Isotropic);
    model.depthUnit=Med(depths);
    const bool wide=j.name.find("_WIDE")!=std::string::npos;
    model.splitAxis=j.name.find("_AXIS")!=std::string::npos;
    model.siblings=nearby;
    if(nearby && !model.splitAxis) return fail("SIBLING requires AXIS");
    if (model.splitAxis && !aniso) return fail("_AXIS requires _ANISO");
    const bool slim=j.name.find("_SLIM")!=std::string::npos;
    if (slim && !wide) return fail("_SLIM requires _WIDE");
    model.grow=j.name.find("_GROW")!=std::string::npos;
    model.densityMode=j.name.find("_REBAL")!=std::string::npos ? 2 : j.name.find("_REFILL")!=std::string::npos ? 1 : 0;
    if (model.grow && (!slim || !aniso)) return fail("_GROW requires _ANISO and _SLIM");
    const bool largePool=j.name.find("_BIG16")!=std::string::npos;
    if(largePool && (!model.grow || !grouped || !atomVk || !privateGrad || !gpuDensity ||
                     timed || solo || j.name.find("_GPU08")!=std::string::npos))
        return fail("BIG16 needs fixed-step GROW GROUP SH3 GPUD GPU04 pairs with four slots");
    const bool denseFine=j.name.find("_BIG19")!=std::string::npos;
    if(denseFine && !largePool)return fail("BIG19 requires BIG16 fine pool");
    if(largePool) model.liveLimit=denseFine?kTrainDenseGauss:kTrainFineGauss;
    if (slim && !model.grow) model.liveLimit=64000;
    const int capacity=knob("_MAX",99);
    if (capacity && (capacity<36||!slim||model.grow)) return fail("MAX requires 36..99 and SLIM without GROW");
    if (capacity) model.liveLimit=capacity*1000;
    const bool dense=j.name.find("_DENSE")!=std::string::npos;
    const bool fixedPool=j.name.find("_FIXED")!=std::string::npos;
    int seedBudget=dense?156000:slim?36000:72000;
    const bool tracks=j.name.find("_TRACKS")!=std::string::npos;
    const bool mixed=j.name.find("_MIX")!=std::string::npos;
    const bool hull=j.name.find("_HULL")!=std::string::npos;
    const int gridK=knob("_GRID",99);
    if((tracks && mixed) || gridK<0 || (gridK && tracks) ||
       ((tracks || mixed || hull || gridK) && (dense || !wide)))
        return fail("Choose WIDE with TRACKS or MIX / GRID, without DENSE");
    if(gridK) seedBudget=gridK*1000;
    if (j.name.find("_START18")!=std::string::npos) seedBudget=18000;
    if (j.name.find("_START9")!=std::string::npos) seedBudget=9000;
    if (seedBudget<36000 && (!slim || dense)) return fail("Reduced seed budgets require SLIM and no DENSE");
    if (gpuDensity && (!model.splitAxis || !model.densityMode || fixedPool))
        return fail("_GPUD requires _VKELL, _AXIS and _REFILL or _REBAL");
    if (fixedPool && (!dense || desiredSH!=1 || model.densityMode!=0)) return fail("_FIXED requires DENSE, SH1 and no density variant");
    if (dense && (!wide || model.liveLimit!=120000)) return fail("_DENSE requires WIDE and a 120k limit");
    const bool spatial=wide || j.name.find("_NEAR")!=std::string::npos;
    const int anchors=wide?n:8;
    const bool stereo=j.name.find("_STEREO")!=std::string::npos;
    const bool thin=j.name.find("_THIN")!=std::string::npos;
    const bool faint=j.name.find("_FAINT")!=std::string::npos;
    const bool broad=j.name.find("_BROAD")!=std::string::npos;
    const int flat=knob("_FLAT",99),keep=knob("_KEEP",99);
    const bool cells=j.name.find("_CELL")!=std::string::npos;
    if(flat<0 || (flat && (!wide||!rotate||!aniso||tracks)))return fail("FLAT requires WIDE ANISO ROT seeds");
    if(keep<0 || (cells&&!keep) || (keep && (keep<6 || keep*1000>model.liveLimit || !wide ||
        !morton || tracks || mixed || hull || dense)))return fail("KEEP needs a WIDE MORTON grid within the live limit");
    if(broad && (thin||!wide)) return fail("BROAD requires WIDE without THIN");
    if((stereo||thin||faint) && !wide) return fail("STEREO, THIN and FAINT require WIDE");
    std::vector<std::vector<Gaussian>> seeds(tracks?0:anchors);
    if(pcCloud && (keep!=44 || largePool || !stereo || !gpuDensity || timed || solo))
        return fail("DPSEED needs balanced 44k STEREO training");
    if(!tracks && (!pcCloud || pcMix)) TrainFor(anchors,[&](int a,int) {
        Seed(views,points,a*(n-1)/(anchors-1),seeds[a],spatial,wide,float(seedBudget),stereo,thin,faint,broad,keep>0,guardHorizon);
    });
    for (auto &v:seeds) model.gs.insert(model.gs.end(),v.begin(),v.end());
    const size_t pcCount=pcMix?22000u:pcSeeds.size();
    const size_t gridCandidates=model.gs.size()+pcCount;
    if(pcCount) {
        // Keep the density schedule and the initial count identical across
        // arms. In the hybrid, keep half of each source before Morton sorting.
        if(pcMix) {
            if(model.gs.size()<pcCount)return fail("Insufficient stereo seeds");
            OrderByPosition(model.gs,pcCount,cells);
            model.gs.insert(model.gs.end(),pcSeeds.begin(),pcSeeds.begin()+pcCount);
        } else model.gs.swap(pcSeeds);
        std::vector<Gaussian>().swap(pcSeeds);
        OrderByPosition(model.gs);
    } else if(keep) OrderByPosition(model.gs,size_t(keep)*1000,cells);
    const size_t gridPoints=model.gs.size();
    if(tracks || mixed || hull)SeedTracks(views,points,model.gs,model.depthUnit,tracks||mixed,hull);
    const size_t extraSeeds=model.gs.size()-gridPoints;
    if (model.gs.size()>size_t(model.liveLimit)) {
        // Stratified selection across the full camera sequence, never padding
        // with duplicated or unobserved Gaussians to hit the capacity target.
        for (size_t i=0;i<size_t(model.liveLimit);++i)
            model.gs[i]=model.gs[i*model.gs.size()/size_t(model.liveLimit)];
        model.gs.resize(model.liveLimit);
    }
    if(morton && !keep) OrderByPosition(model.gs);
    if (fine) for (auto &g:model.gs) g.sigma*=.57f;
    if (aniso) for (auto &g:model.gs) g.sigmaY=g.sigmaZ=g.sigma;
    if (flat) {
        // For equal tangent radii only the principal normal is needed. Choose
        // the hemisphere with a non-negative z to avoid the antipodal case.
        model.rotations.resize(model.gs.size());
        for(size_t i=0;i<model.gs.size();++i) {
            auto &g=model.gs[i];
            if(g.slot<0 || g.slot>=n) continue; // Added sparse / boundary seeds.
            auto a=views[g.slot].z;
            if(a.z<0.f)a=a*(-1.f);
            auto &q=model.rotations[i].q;
            q={1.f+a.z,{-a.y,a.x,0.f}};
            if(!q.normalize())return fail("Invalid seed camera axis");
            g.sigmaZ=g.sigma*(.01f*flat);
        }
    }
    if (rotate) model.enableRotation();
    seeds.clear();
    const size_t initialGaussians=model.gs.size();
    if (fixedPool && initialGaussians!=120000) return fail("Not enough seed observations for a fixed 120k pool");
    if (model.gs.size()<(tracks?1024u:5000u)) return fail("初始化失败，请增加视角重叠");
    const double init=MonoNowMs();
    const bool keyframes=j.name.find("_KF2")!=std::string::npos;
    const bool countOnly=j.name.find("_VCOUNT")!=std::string::npos;
    // Keep every gradient source. Angular redundancy only estimates a
    // budget on full captures. Incomplete or degenerate clips stay at 900.
    const auto angularIds=TrainingViews(views,keyframes || (countOnly && n==40));
    auto trainIds=keyframes?angularIds:TrainingViews(views,false);
    // The full schedule (including IM01's last sweep) always has 40 cameras.
    // Replace only the pairs actually submitted before the final frontend.
    if(online) { trainIds.resize(40); std::iota(trainIds.begin(),trainIds.end(),0); }
    const int trainN=int(trainIds.size());
    const bool allHigh=j.name.find("_ALLHD")!=std::string::npos;
    if(allHigh && !keyframes)return fail("ALLHD needs KF2");
    const bool allMid=j.name.find("_MIDALL")!=std::string::npos;
    if(allMid && (!allHigh || n!=40))return fail("MIDALL requires ALLHD and 40 posed views");
    const auto fullIds=allHigh?TrainingViews(views,false):trainIds;
    const int fullN=int(fullIds.size());
    const int requestedPairs=ParsePairSteps(j.name);
    const bool autoPairs=j.name.find("_AUTOPAIR")!=std::string::npos;
    if(countOnly && (keyframes || autoPairs || requestedPairs!=900 || timed || solo || largePool || !gpuDensity))
        return fail("VCOUNT requires balanced 900 with all training views");
    if(autoPairs && (!keyframes || !late || requestedPairs!=900 || n!=40))
        return fail("AUTOPAIR requires 40 posed views and the 900-step KF2 preset");
    // Match visits per retained camera, not seconds. Round to full groups
    // of 20 so the density and prune clocks keep their original proportions.
    const int budgetN=online?40:int(angularIds.size());
    const int proportional=20*((requestedPairs*budgetN+10*n)/(20*n));
    const int pairSteps=countOnly?std::max(720,proportional):autoPairs?proportional:requestedPairs;
    int trainEnd=pairSteps;
    const float rate=j.name.find("_BOOST")!=std::string::npos ? 3.f :
                     j.name.find("_RAPID")!=std::string::npos ? 2.f : 1.f;
    auto decayAt=[&](int k){return rate*(1.f-.85f*float(k+1)/std::max(1,pairSteps));};
    const int quarterPct=knob("_Q",99,late?50:pyramid?40:0);
    const int halfEndPct=knob("_H",99,late?80:pyramid||j.name.find("_COARSE")!=std::string::npos?60:10);
    if (quarterPct<0||halfEndPct<quarterPct||(quarterPct&&!pyramid&&!late)) return fail("Invalid pyramid schedule");
    const int quarterSteps=pairSteps*quarterPct/100;
    const bool adaptiveScale=j.name.find("_ASCALE")!=std::string::npos;
    const bool relativeScale=j.name.find("_AREL")!=std::string::npos;
    if(relativeScale && !adaptiveScale) return fail("AREL needs ASCALE");
    int lowSteps=adaptiveScale?pairSteps*(relativeScale?80:84)/100:std::max(2,pairSteps*halfEndPct/100);
    // GPU submissions stay homogeneous. The 336 phase takes 16..32% (AREL 20..38%) of
    // the budget, with a single transition and the original density clock.
    auto checkGain=[&](int sn) {
        return adaptiveScale && sn>quarterSteps && sn<lowSteps && (sn-quarterSteps)%n==0;
    };
    const bool polish=j.name.find("_POLISH")!=std::string::npos;
    const bool wash=j.name.find("_RESTART")!=std::string::npos;
    const bool refineColor=polish || j.name.find("_TINT")!=std::string::npos;
    const bool fullSupport=j.name.find("_WINGS")!=std::string::npos;
    const int rf=knob("_RF",99);
    const int fs=knob("_FZ",63,polish?12:ls),fxRate=knob("_FX",63,polish?4:lx);
    const int fa=knob("_FA",31,polish?(logit?4:5):la),fr=knob("_FR",63,polish?10:lr);
    if(std::min({fs,fxRate,fa,fr,rf})<0)return fail("Invalid refinement rates");
    const uint32_t tailRates=(uint32_t(fs)<<3)|(uint32_t(fa)<<9)|(uint32_t(fxRate)<<14)|
                             (uint32_t(lc)<<20)|(uint32_t(fr)<<26);
    int fineStart=rf?std::max(1,pairSteps*rf/100):lowSteps;
    if((rf || tailRates!=rates || refineColor || fullSupport || wash) && (!vkShape||!mergeVk||!gpuDensity))
        return fail("Refinement requires GPUD and MERGE");
    auto restartAt=[&](int sn) {return wash && sn==fineStart;};
    const int densifyStart=std::max(5,pairSteps*splitStart/100);
    const int densifyEnd=std::min(pairSteps-1,std::max(densifyStart,pairSteps*splitEnd/100));
    const int densifyInterval=std::max(8,pairSteps/freq);
    const int splitEvents=1+(densifyEnd-densifyStart)/densifyInterval;
    const int structureInterval=std::max(20,pairSteps/5);
    const int structureDelay=std::max(8,pairSteps/20);
    const int pruneInterval=std::max(20,pairSteps/4);
    const bool phased=j.name.find("_PHASE")!=std::string::npos;
    const bool imFree=j.name.find("_IM03")!=std::string::npos;
    const bool imAxes=j.name.find("_IM04")!=std::string::npos;
    const int axisPixels=!imAxes?0:j.name.find("_PX12")!=std::string::npos?12:
                         j.name.find("_PX20")!=std::string::npos?20:16;
    if((imFree || imAxes) && (!bankVk || !vkShape || traceVk))
        return fail("IM03/04 needs banked Vulkan without TRACE");
    int depthViews=0,depthCells=0,guardPasses=0;
    uint32_t attenuated=0,axesClamped=0;
    const bool imQuality=j.name.find("_IM01")!=std::string::npos;
    const bool parallelUpload=j.name.find("_PUSH")!=std::string::npos;
    const bool crop=j.name.find("_CROP")!=std::string::npos;
    const bool crop4=j.name.find("_CROP4")!=std::string::npos;
    const bool jitter=j.name.find("_JITTER")!=std::string::npos;
    const bool singleCrop=j.name.find("_ONEBOX")!=std::string::npos;
    const int cropPct=knob("_CP",99,crop?(crop4?1:quarterPct):0);
    const int cropEnd=knob("_CE",99,crop?halfEndPct:0);
    if((parallelUpload && !vkShape) || (!crop && (jitter||singleCrop||cropPct||cropEnd)) ||
       (crop && (!vkShape || phased || !model.antialias || cropPct<0 || cropPct>=cropEnd ||
                 cropEnd>halfEndPct || (!crop4 && cropPct<quarterPct))))
        return fail("CROP needs VKELL MIP without PHASE and a valid CP/CE interval before full resolution");
    auto cropAt=[&](int i,bool second) {
        return crop && i>=0 && (!singleCrop || !second) &&
            i>=pairSteps*cropPct/100 && i<pairSteps*cropEnd/100;
    };
    const bool phase4=j.name.find("_PHASE4")!=std::string::npos;
    const int phaseStart=knob("_ZP",99);
    if((phaseStart && !phased) || phaseStart<0 || (phased && (!vkShape || !model.antialias)))
        return fail("PHASE needs Vulkan ellipsoids and MIP. ZP sets the first sampled percentage");
    auto usePhase=[&](int i) {
        return phased && i>=0 && i*100>=pairSteps*phaseStart && i<lowSteps && (phase4 || i>=quarterSteps);
    };
    struct PairPlan { int ia, ib, phaseA=0, phaseB=0; };
    std::vector<PairPlan> plan(pairSteps);
    int croppedViews=0;
    {
        auto sequence=trainIds;
        std::mt19937 rng(9050);
        int pool=trainN, cursor=pool;
        for (int step=0; step<pairSteps; step+=solo?2:1) {
            // Restore close-by observations in the high-resolution phase:
            // a small camera angle does not rule out parallax at boundaries.
            if(allHigh && step==(allMid?quarterSteps:lowSteps)) {
                sequence=fullIds;
                pool=cursor=fullN;
            }
            if (cursor+2>pool) {
                // In an odd-length sweep, pair the last camera with a different
                // camera from the next sweep instead of silently dropping it.
                if(keyframes && cursor<pool) {
                    const int last=sequence[cursor];
                    std::shuffle(sequence.begin(),sequence.end(),rng);
                    if(sequence[0]==last)std::swap(sequence[0],sequence[1]);
                    plan[step]={last,sequence[0]};
                    cursor=1;
                    continue;
                }
                std::shuffle(sequence.begin(),sequence.end(),rng);
                cursor=0;
            }
            plan[step]={sequence[cursor++],sequence[cursor++]};
            if (solo && step+1<pairSteps) plan[step+1]={plan[step].ib,plan[step].ia};
        }
    }
    if(crop) {
        // A camera visits every quadrant once per four occurrences at the
        // same resolution. An optional uniform crop tests centre weighting.
        std::vector<uint32_t> ticks(2*n);
        for(int k=0;k<pairSteps;++k) {
            auto pick=[&](int id) {
                uint32_t bin=(k<quarterSteps?n:0)+id;
                uint32_t t=ticks[bin]++;
                if(jitter) return int(TrainCrop::hash(bin+9050u+t*65537u)&0x7fffffffu);
                return int((TrainCrop::hash(bin+9050u)+3u*t)&3u);
            };
            auto& item=plan[k];
            if(cropAt(k,false)) item.phaseA=pick(item.ia);
            if(!solo && cropAt(k,true)) item.phaseB=pick(item.ib);
        }
    }
    if(phased) {
        // Each camera cycles through all 2x2 phases. Only training images
        // participate. Segment length and wall-clock stopping have no effect.
        std::vector<int> ticks(n);
        std::iota(ticks.begin(),ticks.end(),0);
        for(int k=0;k<pairSteps;++k) if(usePhase(k)) {
            auto& item=plan[k];
            item.phaseA=(ticks[item.ia]++)&3;
            if(!solo) item.phaseB=(ticks[item.ib]++)&3;
        }
    }
    // For a timed run we cannot predict the last visit. Overwrite its small
    // summary on each full-resolution visit, retaining only completed calls.
    const bool adaptiveViews=j.name.find("_AVIEW")!=std::string::npos;
    if(keyframes && (adaptiveViews || adaptiveScale || !gpuDensity || !imQuality || solo ||
                     timed || phased || crop || pairSteps<8*n || largePool))
        return fail("KF2 requires fixed paired balanced training");
    const bool feedback=adaptiveViews || adaptiveScale || autoPairs;
    if(adaptiveScale && (quarterPct!=50 || halfEndPct!=80 || rf || wash || pairSteps<12*n))
        return fail("ASCALE needs the default LATE schedule and at least 12 steps per camera");
    if(feedback && (!gpuDensity || solo || timed || !late || phased || crop || !imQuality || pairSteps<8*n))
        return fail("Adaptive training requires full-frame LATE IM01 GPU pairs and at least 8 steps per camera");
    ViewProgress progress(n);
    // Pair plan indexes the final 40 cameras even if the first batch is smaller.
    std::vector<int> lastVisit(online?40:n,-1);
    if(imQuality) {
        if(!vkShape || crop || phased) return fail("IM01 needs full-frame Vulkan");
        for(int k=lowSteps;k<pairSteps;++k) {
            lastVisit[plan[k].ia]=k;
            if(!solo) lastVisit[plan[k].ib]=k;
        }
    }
    // The full-resolution tail can end early after the last density reset.
    // Always leave a complete final sweep for per-camera scores and EMA.
    std::vector<double> prevDb, tailGains;
    auto checkTail=[&](int sn) {
        // With all 40 cameras and a ~145-step tail, two-sweep checks
        // cannot fit two gain windows plus the protected final sweep.
        const int interval=allMid?fullN/2:fullN;
        return autoPairs && trainEnd==pairSteps && sn>lowSteps &&
            (sn-lowSteps)%interval==0 && sn+fullN<pairSteps;
    };
    auto adaptTail=[&](int sn) {
        std::vector<double> db, diff;
        for(int id:fullIds) {
            const auto& v=progress.level[id];
            if(v.visits<1)return;
            if(!prevDb.empty())diff.push_back(v.db-prevDb[db.size()]);
            db.push_back(v.db);
        }
        prevDb.swap(db);
        if(diff.empty())return;
        std::sort(diff.begin(),diff.end());
        tailGains.push_back(diff[diff.size()*3/5]);
        if(tailGains.size()<2 || tailGains.back()>.16 || tailGains.back()<-.05 ||
           tailGains[tailGains.size()-2]>.32 || sn<=densifyEnd ||
           sn<structureDelay+4*structureInterval || sn<3*pruneInterval)return;
        // Never skip an intermediate density event. Protect all final scores
        // even for odd sets whose last pair crosses a shuffle boundary.
        std::vector<int> last(n,-1);
        for(int k=sn;k<sn+fullN;k++)last[plan[k].ia]=last[plan[k].ib]=k;
        for(int id:fullIds)if(last[id]<sn || lastVisit[id]<sn)return;
        trainEnd=sn+fullN;
        lastVisit.swap(last);
    };
    // Optional control: keep the pose arrival and every pair unchanged.
    // Move one split within its interval so new rows see at least 8 pairs.
    // Reserve the penultimate split for the complete camera set if the
    // last handoff has not settled by step 410. Never wait for the solver.
    bool finalGap=online && !fixedPool && pairSteps==600 && quarterSteps==300 &&
        curve==26 && densifyStart==60 && densifyInterval==24 && densifyEnd==450 &&
        j.name.find("_FINALGAP")!=std::string::npos;
    int shiftedSplit=0;
    auto densifyAt=[&](int stepNo) {
        if(finalGap && (stepNo==420 || stepNo==434))return stepNo==434;
        if(shiftedSplit && stepNo==shiftedSplit)return false;
        if(shiftedSplit && stepNo==shiftedSplit+8)return true;
        return !fixedPool && stepNo>=densifyStart && stepNo<=densifyEnd && ((stepNo-densifyStart)%densifyInterval==0);
    };
    auto structureAt=[&](int stepNo) {
        return !fixedPool && stepNo%structureInterval==0 && stepNo<pairSteps*4/5;
    };
    auto pruneAt=[&](int stepNo) {
        return !fixedPool && ((stepNo%pruneInterval==0 && stepNo>=pruneInterval) || stepNo==pairSteps);
    };
    auto resetAt=[&](int stepNo) {
        return !fixedPool && stepNo>structureDelay && ((stepNo-structureDelay)%structureInterval==0);
    };
    auto notifyStep=[&](int stepNo) {
        auto label=std::to_string(n)+" 帧 · 质量训练 "+std::to_string(stepNo)+"/"+std::to_string(pairSteps);
        ViewerNotifyTierReady(1,8+86.*(stepNo)/std::max(1,pairSteps),label.c_str());
    };
    const int notifyEvery=std::max(1,pairSteps/20);
    const bool forceCpu=cpuProjection || j.name.find("CPU_FORCE")!=std::string::npos;
    const bool pipelineBackward=!cpuProjection && j.name.find("_PIPE")!=std::string::npos;
    const int segmentLimit=j.name.find("_SEG2")!=std::string::npos ? 2 : j.name.find("_SEG16")!=std::string::npos ? 16 : 8;
    bool vkTrainInitOk=false, vkTrainUsed=false, vkTrainFallback=false, vkTrainComplete=false;
    std::string vkTrainDevice, vkTrainErr;
    uint32_t vkTrainSubgroup=0, vkTrainSegments=0, vkTrainOverflow=0;
    uint32_t vkDenseTileMax=0;
    uint32_t vkSubgroupOps=0,vkTrainSharedBytes=0,vkDescriptorLimit=0;
    uint32_t vkModelMem=0,vkScratchMem=0,vkTargetMem=0,vkShaderFeatures=0;
    uint64_t vkAllocated=0; uint32_t vkPipelines=0;
    struct PhaseTrace {
        int steps=0,samples=0;
        uint64_t counters[3]{},hist[7]{};
        double gpu=0, liveSum=0;
        double parts[14]{};
        IgsVkTrainer::OpTimes operators;
    };
    PhaseTrace traces[3];
    int stateUploads=0, stateDownloads=0;
    int gpuEvents=0,gpuPruned=0;
    struct GrowthPoint { int step,before,limit,pruned,replaced,added,after; double ms; };
    std::vector<GrowthPoint> growth;
    if(gpuDensity)growth.reserve(72);
    double gpuDensityMs=0;
    uint64_t stateInBytes=0,stateOutBytes=0;
    double vkTrainInitMs=0, vkSegUploadMs=0, vkSegRecordMs=0, vkSegGpuMs=0, vkSegReadbackMs=0;
    double pipelinePrepMs=0;
    bool pipelineReused=false;
    double vkLastViewMse=0, vkDbgFinalX=0, vkDbgTargetX=0, vkDbgMsePixel=0, vkDbgLossX=0, vkDbgViewMse=0, vkDbgTileGrad0=0;
    double vkProfClearMs=0, vkProfProjectMs=0, vkProfBinCountMs=0, vkProfPrefixMs=0, vkProfBinFillMs=0;
    double vkProfSortMs=0, vkProfForwardMs=0, vkProfLossBaseMs=0, vkProfSsim1Ms=0, vkProfSsim2Ms=0;
    double vkProfReduceMseMs=0, vkProfBackwardMs=0, vkProfReduceParamsMs=0, vkProfAdamMs=0;
    double vkStepCpuMs=0, vkStepGpuMs=0, vkStepMseCpu=0, vkStepMseGpu=0;
    double vkStepMaxParamDiff=0, vkStepMaxMomentDiff=0, vkStepMeanAbsDiff=0;
    double vkStepParamRelL2=0, vkStepAdamRelL2=0;
    double vkStepFwdMaxDiff=0, vkStepLossMaxDiff=0, vkStepPPDpMax=0, vkStepPPDcolorMax=0;
    double vkStepPPDshMax=0, vkStepPPMiscMax=0, vkStepBadDx=0, vkStepBadCpu=0, vkStepBadGpu=0;
    bool vkStepCheckOk=false;
    double vkStepScaleMax=0, vkStepQuatMax=0, vkStepRotMomentMax=0, vkStepTorqueMax=0;
    double vkFwdGpuMs=0, vkFwdMaxDiff=0, vkFwdMeanDiff=0;
    uint32_t vkFwdTiles=0, vkFwdEntries=0, vkFwdMaxTileCount=0;
#ifdef IGS_ENABLE_MOMENT_NPU
    NpuMoments npu;
    double bridgeMs=0,bridgeWaitMs=0;
#endif
    std::unique_ptr<IgsVkTrainer> vkTrainer;
    // Crops and sample phases depend on the step. Retain their original stream.
    const bool cacheLevel=j.name.find("_IM02")!=std::string::npos && vkShape &&
                          n<=int(kPackedMaxViews) && !crop && !phased;
    const bool adaptiveTile=j.name.find("_GPU03")!=std::string::npos;
    const uint32_t tileCut=!adaptiveTile?0u:j.name.find("_TC64")!=std::string::npos?64u:
        j.name.find("_TC256")!=std::string::npos?256u:128u;
    if(tileCut && (!tuneVk || !light || !atomVk || !occVk || !duoVk || waveUntil>=336u))
        return fail("GPU03 needs Studio TUNE LIGHT ATOM and 336 DUO");
    const bool hiBack=j.name.find("_GPU06")!=std::string::npos;
    IgsVkTrainer::AdamLog adamLog;
    const bool adamReplay=j.name.find("_ADPLAY")!=std::string::npos;
    if(adamReplay) {
        const unsigned pct[]={24,43,52,68,87};
        for(int i=0;i<5;++i)adamLog.targets[i]=pairSteps*pct[i]/100;
    }
    IgsVkTrainer::ReplayLog replayLog;
    const bool replay=j.name.find("_RPLAY")!=std::string::npos;
    const bool replay168=j.name.find("_RPLAY168")!=std::string::npos;
    const bool replay84=j.name.find("_RPLAY84")!=std::string::npos;
    if(replay168 || replay84) {
        if(replay168 && replay84)return fail("Choose a single replay resolution");
        replayLog.side=replay84?84:168;
        // First completed segment at or beyond the centre of each third.
        const int start=replay84?0:quarterSteps, stop=replay84?quarterSteps:lowSteps;
        if(stop<=start)return fail("Missing replay stage");
        for(int i=0;i<3;++i)replayLog.targets[i]=start+(stop-start)*(2*i+1)/6;
    }
    IgsVkTrainer::BackwardStats backwardStats;
    const bool bpStats=traceVk && j.name.find("_BPSTAT")!=std::string::npos;
    const uint32_t hiVariant=!hiBack?0u:
        j.name.find("_GPU30")!=std::string::npos?24u:
        j.name.find("_GPU29")!=std::string::npos?23u:
        j.name.find("_GPU28")!=std::string::npos?22u:
        j.name.find("_GPU27")!=std::string::npos?21u:
        j.name.find("_GPU26")!=std::string::npos?20u:
        j.name.find("_GPU25")!=std::string::npos?19u:
        j.name.find("_GPU24")!=std::string::npos?18u:
        j.name.find("_GPU21")!=std::string::npos?17u:
        j.name.find("_GPU20")!=std::string::npos?16u:
        j.name.find("_GPU19")!=std::string::npos?15u:
        j.name.find("_GPU18")!=std::string::npos?14u:
        j.name.find("_GPU17")!=std::string::npos?13u:
        j.name.find("_GPU16")!=std::string::npos?12u:
        j.name.find("_BPX3")!=std::string::npos?10u:
        j.name.find("_BPAT")!=std::string::npos?11u:
        j.name.find("_GPU13")!=std::string::npos?9u:
        j.name.find("_GPU11")!=std::string::npos?(j.name.find("_IDSONLY")!=std::string::npos?8u:7u):
        j.name.find("_VEC2")!=std::string::npos?5u:
        j.name.find("_HIT2")!=std::string::npos?6u:j.name.find("_RESID")!=std::string::npos?3u:
        j.name.find("_XOR9")!=std::string::npos?4u:j.name.find("_ACCDOT")!=std::string::npos?2u:1u;
    if(hiBack && (!tileCut || !privateGrad)) return fail("GPU06 needs GPU03 and GPU04");
    if((hiVariant==10u || hiVariant==11u) && !traceVk) return fail("Backward probes require TRACE");
    const bool hiSort=j.name.find("_GPU07")!=std::string::npos;
    const uint32_t sortVariant=!hiSort?0u:j.name.find("_GPU10")!=std::string::npos?3u:
        j.name.find("_HISTO")!=std::string::npos?2u:1u;
    if(hiSort && (!tileCut || !pickVk || light!=128u)) return fail("GPU07 needs GPU03 PICK LIGHT128");
    const bool hiReduce=j.name.find("_GPU08")!=std::string::npos;
    if(hiVariant==14u && (hiReduce || !hiSort || largePool || !grouped))
        return fail("GPU18 needs standard four-slot GPU07");
    if(bpStats && ((hiVariant!=5u && hiVariant!=12u) || hiReduce || tileCut!=128u))
        return fail("BPSTAT needs VEC2, TC128 and four private slots");
    const uint32_t hiSlots=!hiReduce?0u:j.name.find("_SLOT2")!=std::string::npos?2u:
        j.name.find("_SLOT5")!=std::string::npos?5u:j.name.find("_SLOT6")!=std::string::npos?6u:8u;
    if(hiReduce && !privateGrad) return fail("GPU08 needs GPU04");
    const bool shPlanes=j.name.find("_GPU14")!=std::string::npos;
    if(shPlanes && (!compactPair || !privateGrad || !grouped))
        return fail("GPU14 needs compact pair and grouped SH");
    const bool bandAdam=j.name.find("_GPU45")!=std::string::npos;
    const bool fourSlots=j.name.find("_GPU12")!=std::string::npos;
    if(fourSlots && (hiReduce || !privateGrad || !compactPair))
        return fail("GPU12 needs four private slots and compact pair reduction");
    const bool hiReduceFast=j.name.find("_GPU09")!=std::string::npos;
    if(shPlanes && (fourSlots || hiReduceFast)) return fail("GPU14 uses its own reduction pipeline");
    if(hiReduceFast && (!privateGrad || !compactPair)) return fail("GPU09 needs GPU04 and GPU05");
    const bool dualGpu=j.name.find("_GPU02")!=std::string::npos;
    const bool oneAdam=j.name.find("_GPU47")!=std::string::npos;
    if(oneAdam && !bandAdam)return fail("GPU47 needs GPU45");
    if(bandAdam && (!shPlanes || !dualGpu || adamReplay))return fail("GPU45 needs paired GPU14");
    const auto midVariant=j.name.find("_GPU34")!=std::string::npos ? IgsVkTrainer::MidVectorFold :
        j.name.find("_GPU33")!=std::string::npos ? IgsVkTrainer::MidFold :
        j.name.find("_GPU32")!=std::string::npos ? IgsVkTrainer::MidMirror :
        IgsVkTrainer::MidRow;
    // The capture quality experiment reuses the 18-bit point IDs of the
    // fine pool. Keep the 192k offline path separate.
    const bool liveQuality=online && !quickLive && pairSteps==600 && fullN==40 &&
                           lowSteps==480 && !denseFine && !timed && !replay;
    if(midVariant!=IgsVkTrainer::MidRow && (hiVariant!=24u || !dualGpu || !compactPair ||
       !privateGrad || hiReduce || (largePool && !liveQuality) || (replay && !replay84) || waveUntil!=168u))
        return fail("168 backward variants require balanced GPU30");
    const auto lowVariant=j.name.find("_GPU38")!=std::string::npos ? IgsVkTrainer::MidVectorFold :
        j.name.find("_GPU37")!=std::string::npos ? IgsVkTrainer::MidFold :
        j.name.find("_GPU36")!=std::string::npos ? IgsVkTrainer::MidMirror :
        IgsVkTrainer::MidRow;
    if(lowVariant!=IgsVkTrainer::MidRow && (midVariant!=IgsVkTrainer::MidVectorFold ||
       !quarterSteps || replay))
        return fail("84 backward variants require balanced GPU34 without replay");
    if(midBins && (sortVariant!=3u || lowVariant!=IgsVkTrainer::MidVectorFold || replay))
        return fail("GPU40 needs GPU10 and GPU38");
    const bool midAll=j.name.find("_GPU42")!=std::string::npos;
    if(midAll && (midBins || joint || sortVariant!=3u || lowVariant!=IgsVkTrainer::MidVectorFold || replay))
        return fail("GPU42 needs GPU10 and GPU38 without JOINT or GPU40");
    const bool maskLast=j.name.find("_GPU41")!=std::string::npos;
    if(maskLast && (lowVariant!=IgsVkTrainer::MidVectorFold || replay || light!=128u))
        return fail("GPU41 needs balanced GPU38 LIGHT");
    // Optional bounded approximation. Keep the final two 40-view sweeps
    // and all per-camera IM01 scores at the original visibility thresholds.
    const int gate=online?knob("_GATE",60):0;
    const int transGate=online?knob("_TRCUT",60):0;
    if(transGate && (!gate || transGate<2))return fail("TRCUT needs GATE");
    if(gate && (gate<3 || pairSteps!=600 || !maskLast || hiVariant!=24u ||
                !dualGpu || fullN!=40 || lowSteps!=480 || timed || replay))
        return fail("GATE needs the 600-step online 336 recipe");
    const bool weave=j.name.find("_GPU80")!=std::string::npos;
    if(weave && (!online || hiVariant!=24u || !dualGpu || replay))
        return fail("GPU80 requires paired online GPU30");
    const bool opTimes=j.name.find("_OPTIMES")!=std::string::npos;
    if(opTimes && (traceVk || replay || !vkShape || !dualGpu || timed || externalMoments))
        return fail("OPTIMES requires fixed dual GPU training without TRACE or replay");
    if(adamReplay && (!dualGpu || !compactPair || !shPlanes || !maskLast || !midAll || largePool ||
                      pairSteps!=900 || replay || opTimes || traceVk || timed || externalMoments))
        return fail("ADPLAY requires fixed balanced 900 without other instrumentation");
    if(replay84 && midVariant!=IgsVkTrainer::MidVectorFold)
        return fail("RPLAY84 needs balanced GPU30 and GPU34");
    if(replay && (hiVariant!=((replay168 || replay84)?24u:5u) || hiReduce || tileCut!=128u || traceVk ||
                  !dualGpu || !compactPair || largePool))
        return fail("Replay needs balanced VEC2 (GPU30 for 84/168), four slots, compact pairs and no TRACE");
    if(dualGpu && (!cacheLevel || !bankVk || !atomVk || solo || externalMoments))
        return fail("GPU02 needs Studio IM02 paired ATOM without external moments");
    const bool ultra=j.name.find("_HD480")!=std::string::npos;
    const bool requestDetail=ultra || j.name.find("_HD432")!=std::string::npos;
    if(requestDetail && ((online ? !liveQuality : !largePool) || !cacheLevel || !imQuality || !dualGpu || replay || traceVk || timed))
        return fail("High resolution requires packed fine training");
    std::vector<std::vector<uint8_t>> detail;
    int highSide=W;
    auto prepareDetail=[&] {
        if(input.rawPaths.size()!=size_t(n))return;
        detail.resize(n);
        TrainFor(n,[&](int i,int){
            if(ultra)LoadDetail<kTrainUltraSide,10>(input.rawPaths[i],detail[i]);
            else LoadDetail<kTrainDetailSide,3>(input.rawPaths[i],detail[i]);
        });
        if(std::all_of(detail.begin(),detail.end(),[](const auto& v){return !v.empty();}))
            highSide=ultra?kTrainUltraSide:kTrainDetailSide;
        else detail.clear(); // Legacy clips may no longer have raw frames.
    };
    // Waiting for all final cameras is essential. The initial 10-view
    // prefix does not describe the 40 targets used by the high phase.
    if(requestDetail && !online)prepareDetail();
    const int reservedSide=requestDetail && online ?
        (ultra?kTrainUltraSide:kTrainDetailSide) : highSide;
    uint32_t dualSteps=0;
    int packedWidth=0, targetUploads=0;
    uint64_t targetBytes=0;
    const bool streamViews=vkShape || n>int(kTrainMaxViews);
    bool portableBackward=!cpuProjection && j.name.find("_PORTABLE")!=std::string::npos;
    const int boostFace=knob("_ROI",60);
    if(boostFace<0 || (boostFace && (!cacheLevel || !affineVk || !gpuDensity)))
        return fail("ROI requires IM02 AFFINE GPUD");
    struct FaceBox { float x=0,y=0,w=0,h=0; };
    std::vector<FaceBox> faces(online?40:n);
    int faceViews=0,faceMs=0,faceErrors=0;
    if(boostFace) {
        FILE *file=std::fopen((j.scene+"/face_weights.txt").c_str(),"r");
        if(file) {
            int count=0;
            if(std::fscanf(file,"%d%d%d",&count,&faceMs,&faceErrors)==3 && count==n) {
                for(auto &box:faces) {
                    FaceBox b;
                    if(std::fscanf(file,"%f%f%f%f",&b.x,&b.y,&b.w,&b.h)!=4) break;
                    if(!(b.w>.03f && b.h>.03f && b.w<=1 && b.h<=1 && b.x>=-.1f &&
                         b.y>=-.1f && b.x+b.w<=1.1f && b.y+b.h<=1.1f)) continue;
                    box=b;
                    ++faceViews;
                }
            }
            std::fclose(file);
        }
    }
    auto uploadViews=[&](const std::vector<int> &ids,std::string &err,int width=W,int startStep=-1) {
        if (vkShape) {
            ++targetUploads;
            targetBytes+=uint64_t(ids.size())*width*width*sizeof(IgsFloat4);
            return vkTrainer->UploadLevelWith(uint32_t(ids.size()),width,[&](uint32_t i,IgsTrainViewGpu &t,IgsFloat4 *dst) {
                const auto &v=views[ids[i]];
                auto store=[](float *out,V p) { out[0]=p.x; out[1]=p.y; out[2]=p.z; };
                store(t.right,v.right); store(t.down,v.down); store(t.zdir,v.z); store(t.eye,v.eye);
                t.intr[0]=v.fx; t.intr[1]=v.fy; t.intr[2]=v.cx; t.intr[3]=v.cy;
                const int k=startStep<0?-1:startStep+int(i)/(solo?1:2);
                bool second=!solo && (i&1u);
                if(cropAt(k,second)) {
                    int code=second?plan[k].phaseB:plan[k].phaseA;
                    int x0=jitter?(code&65535)%(width+1):(code&1)*width;
                    int y0=jitter?(code>>16)%(width+1):(code>>1)*width;
                    TrainCrop::fill(v,width,x0,y0,t,dst);
                    return;
                }
                if(usePhase(k)) {
                    const int offset=(solo||!(i&1))?plan[k].phaseA:plan[k].phaseB;
                    int dx=offset&1,dy=offset>>1;
                    // Pixel centre 2*x + dx + .5 at level 2w maps to x+.5.
                    float shift=.5f*W/width;
                    t.intr[2]+=(.5f-dx)*shift;
                    t.intr[3]+=(.5f-dy)*shift;
                    const auto& src=width==W/2?v.hi:v.lo;
                    for(int y=0;y<width;++y) {
                        const auto* row=src.data()+(2*y+dy)*(2*width)+dx;
                        for(int x=0;x<width;++x) {
                            const auto& p=row[2*x];
                            *dst++={p.x,p.y,p.z,0.f};
                        }
                    }
                    return;
                }
                auto *pixels=dst;
                if(width>W) {
                    const auto& raw=detail[ids[i]];
                    constexpr float scale=1.f/255.f;
                    for(size_t j=0;j<raw.size();j+=3)
                        *dst++={raw[j]*scale,raw[j+1]*scale,raw[j+2]*scale,0.f};
                } else {
                    const auto &rgb=width==W?v.hi:width==W/2?v.lo:v.quarter;
                    for(const auto &p:rgb)*dst++={p.x,p.y,p.z,0.f};
                }
                // Reuse target alpha. Taper to zero outside the face, keep
                // the original MSE for scheduling and ignore the 84px level.
                const auto &f=faces[ids[i]];
                if(width>=W/2 && f.w>0) {
                    float cx=(f.x+.5f*f.w)*width,cy=(f.y+.5f*f.h)*width;
                    float rx=.72f*f.w*width,ry=.72f*f.h*width;
                    float gain=boostFace*(width==highSide?.1f:.05f);
                    for(int y=std::max(0,int(cy-ry));y<std::min(width,int(cy+ry+1));++y)
                    for(int x=std::max(0,int(cx-rx));x<std::min(width,int(cx+rx+1));++x) {
                        float dx=(x+.5f-cx)/rx,dy=(y+.5f-cy)/ry;
                        pixels[y*width+x].w=gain*std::clamp(1.6f*(1-dx*dx-dy*dy),0.f,1.f);
                    }
                }
            },err,[&](uint32_t count,auto fn) {
                if(parallelUpload && count>1 && width>=W/2)
                    TrainFor(int(count),[&](int i,int){fn(uint32_t(i));});
                else for(uint32_t i=0;i<count;++i) fn(i);
            });
        }
        std::vector<IgsTrainViewGpu> tviews(ids.size());
        std::vector<IgsFloat4> hi(ids.size()*kTrainMaxN), lo(ids.size()*kTrainLowN);
        for (size_t i=0;i<ids.size();++i) {
            auto &t=tviews[i];
            const View &v=views[ids[i]];
            auto store=[](float *out,const V &v) { out[0]=v.x; out[1]=v.y; out[2]=v.z; };
            store(t.right,v.right); store(t.down,v.down); store(t.zdir,v.z); store(t.eye,v.eye);
            t.intr[0]=v.fx; t.intr[1]=v.fy; t.intr[2]=v.cx; t.intr[3]=v.cy;
            for (size_t k=0;k<v.hi.size();++k)
                hi[i*kTrainMaxN+k]={v.hi[k].x,v.hi[k].y,v.hi[k].z,0.f};
            for (size_t k=0;k<v.lo.size();++k)
                lo[i*kTrainLowN+k]={v.lo[k].x,v.lo[k].y,v.lo[k].z,0.f};
        }
        return vkTrainer->UploadScene(tviews,hi,lo,err);
    };
    // A LIMIT timer starts when the first prefix arrives. Never use it
    // for the capture path, whose budget spans several seconds of idle time.
    const bool retain=online && j.name.find("_VIEWMORE")!=std::string::npos &&
        (quickLive || pairSteps==600) && !externalMoments && !traceVk && !replay && !opTimes;
    const int layerGain=online && pairSteps==600 && highSide==W ? knob("_OPAQUE",30) : 0;
    if(layerGain<0)return fail("Invalid background gain");
    std::unique_ptr<IdleCoverage> primary;
    const bool softFront=online && pairSteps==600 && highSide==W &&
        j.name.find("_SOFTFRONT")!=std::string::npos;
    const int sheet=softFront?knob("_SHEET",16):0;
    if(sheet<0)return fail("Invalid surface expansion");
    const bool litGap=sheet && j.name.find("_LITGAP")!=std::string::npos;
    const bool areaDC=sheet && j.name.find("_AREADC")!=std::string::npos;
    unsigned primaryCount=0,primaryFilled=0,primarySoftened=0,primaryExtended=0;
    std::array<bool,40> sampled{};
    double primaryMs=0;
    if(layerGain || softFront)primary=std::make_unique<IdleCoverage>();
    const int reserveMid=quickLive?knob("_RESV",32,12):0;
    const bool retainLive=quickLive && j.name.find("_RETAIN")!=std::string::npos;
    const bool splitLive=retainLive && j.name.find("_LAYERS")!=std::string::npos;
    const bool parallelCopy=retainLive && j.name.find("_PBANK")!=std::string::npos;
    const bool plus36=quickLive && j.name.find("_PLUS36")!=std::string::npos;
    if(quickLive && (pairSteps!=240 || quarterSteps!=120 || lowSteps!=192 ||
                     model.liveLimit!=64000 || reserveMid<0 || !weave))
        return fail("Invalid quick capture budget");
    if(online && (!cacheLevel || !gpuDensity || !residentVk || !imQuality || !late || !dualGpu ||
                  !bankVk || !clip || n>=40 || solo || timed || feedback || pcCloud || (largePool && !liveQuality) ||
                  desiredSH!=3 || keyframes || boostFace || imAxes || imFree || (!quickLive && pairSteps<400)))
        return fail("Online mode requires a supported SH3 schedule, 10..39 initial views and 40 final views");
    if (!forceCpu) {
        const double tv0=MonoNowMs();
#ifndef IGS_STANDALONE
        if(!adamReplay && j.name.find("_PRIME")!=std::string::npos && imQuality && dualGpu && !largePool && reservedSide==W) {
            std::lock_guard<std::mutex> lock(warmMutex);
            if(warmDevice) {
                vkTrainer=std::move(warmDevice);
                pipelinePrepMs=warmMs;
            }
        }
#endif
        if(!vkTrainer) vkTrainer=std::make_unique<IgsVkTrainer>();
        if(imFree || imAxes) {
            std::vector<IgsVkTrainer::GuardView> frames;
            for(int i=0;i<n;++i) {
                int before=depthCells;
                frames.push_back(GuardCamera(views[i],input,i,depthCells));
                depthViews+=depthCells!=before;
            }
            if(imAxes || depthViews>=3)vkTrainer->SetGuard(std::move(frames));
        }
        if(imQuality) vkTrainer->SetQualityViews(online?40:n,j.name.find("_DQS")!=std::string::npos);
        vkTrainer->SetGeometry(aniso,rotate,cut,model.antialias,cullVk,fastVk);
        vkTrainer->SetStream(occVk,sparseVk,traceVk,warpVk,blockVk,cacheVk);
        vkTrainer->SetFusion(fuseVk,mergeVk,leanVk);
        vkTrainer->SetRankSort(rankVk,pickVk);
        vkTrainer->PreferDeviceMemory(localVk);
        vkTrainer->SetAtom(atomVk);
        vkTrainer->SetMoment(momentVk);
        vkTrainer->SetBank(bankVk);
        vkTrainer->SetFinePool(largePool,reservedSide,denseFine);
        vkTrainer->SetCompactPair(compactPair);
        vkTrainer->SetDual(dualGpu);
        // token is one-based. Match CPU k*100 >= pairSteps*percent.
        // Preserve the grouped bank, prewarmed descriptors and density copies.
        // A disabled band never gets projected or updated (tokens are one-based).
        vkTrainer->SetHigher(grouped?3:desiredSH,
                             desiredSH<2?~0u:1u+(pairSteps*shStart+99)/100,
                             desiredSH<3?~0u:1u+(pairSteps*std::min(shStart+20,99)+99)/100,grouped);
        vkTrainer->SetVariants(regVk,duoVk,dotVk);
        vkTrainer->SetOrder(order);
        vkTrainer->SetLight(light,joint);
        vkTrainer->SetRaster(waveUntil,laneVk);
        vkTrainer->SetTileCut(tileCut);
        vkTrainer->SetHighBackward(hiVariant,weave);
        vkTrainer->SetMidBackward(midVariant);
        vkTrainer->SetLowBackward(lowVariant);
        vkTrainer->SetAdamReplay(adamReplay?&adamLog:nullptr);
        vkTrainer->SetReplay(replay?&replayLog:nullptr);
        vkTrainer->SetHighSort(sortVariant,midBins || midAll);
        vkTrainer->SetMaskLast(maskLast);
        vkTrainer->SetBandAdam(bandAdam,oneAdam);
        vkTrainer->SetHighSlots(hiSlots);
        vkTrainer->SetHighReduce(hiReduceFast,fourSlots,shPlanes);
        vkTrainer->SetLoss(pool,.05f*l1,.05f*ss);
        vkTrainer->SetEyes(eyes);
        vkTrainer->SetTrainingWindow(options,uint32_t(4*pairSteps/5+1),emaPct*.01f,alphaFloor*.001f,transCut*.001f);
        vkTrainer->SetAffine(affineVk);
        vkTrainer->SetSweep(sweepVk);
        vkTrainer->SetStrip(stripVk);
        vkTrainer->SetContraction(contractVk);
#ifdef IGS_ENABLE_MOMENT_NPU
        if(externalMoments) {
            bool half=j.name.find("_HALFIO")!=std::string::npos;
            bool bits=j.name.find("_BITS")!=std::string::npos;
            bool radix16=j.name.find("_HEXMAT")!=std::string::npos;
            npu.fastHex=j.name.find("_HEXFAST")!=std::string::npos;
            if((npu.fastHex&&!radix16) || (half&&(bits||radix16))) return fail("Digit planes require FP32 rows and HEXFAST requires HEXMAT");
            if((half && (bits || radix16)) || (bits && radix16))return fail("Choose only one matrix encoding");
            uint32_t batch=j.name.find("_B16K")!=std::string::npos?16384u:
                           j.name.find("_B64K")!=std::string::npos?65536u:32768u;
            if(!npu.init(half,j.name.find("_VERIFY")!=std::string::npos,batch,vkTrainErr,bits,radix16)) return fail(vkTrainErr);
            vkTrainer->SetMomentReducer([&npu](void* a,uint32_t rows,std::string& err){
                return npu.reduce(a,rows,err);
            },half);
        }
#endif
        vkTrainer->SetQuality(absRank,slowXYZ,logit,slowRGB,touched,areaNorm,dssimOne,stretch,cool);
        vkTrainer->SetRates(rates);
        if(clip) {
            std::vector<IgsFloat4> centers(online?40:n);
            for(int i=0;i<n;++i) {
                V p=views[i].eye;
                centers[i]={p.x,p.y,p.z,0.f};
            }
            if(!vkTrainer->SetCenters(centers))return fail("Camera path too long");
        }
        vkTrainer->SetPatchLoss(patchVk);
        if (vkShape && (timed || j.name.find("_PREVIEW")!=std::string::npos)) vkTrainer->SetPreviewMode(gpuDensity,tuneVk);
        vkTrainer->SetPipelineBackward(pipelineBackward);
        vkTrainer->SetPortableBackward(portableBackward);
        if (vkTrainer->Init(vkTrainErr)) {
            pipelineReused=vkTrainer->ReusedPipelines();
            vkTrainDevice=vkTrainer->DeviceName();
            if (vkShape) gpu=vkTrainDevice;
            vkTrainSubgroup=vkTrainer->SubgroupSize();
            vkSubgroupOps=vkTrainer->SubgroupOps();
            vkTrainSharedBytes=vkTrainer->SharedMemoryBytes();
            vkDescriptorLimit=vkTrainer->DescriptorLimit();
            vkModelMem=vkTrainer->ModelMemory();vkScratchMem=vkTrainer->ScratchMemory();
            vkTargetMem=vkTrainer->TargetMemory();vkAllocated=vkTrainer->AllocatedBytes();
            vkShaderFeatures=vkTrainer->ShaderFeatures();
            vkPipelines=vkTrainer->PipelineCount();
            portableBackward=vkTrainer->PortableBackward();
            std::vector<int> ids(n);
            std::iota(ids.begin(),ids.end(),0);
            vkTrainInitOk=streamViews || uploadViews(ids,vkTrainErr);
            if (!vkTrainInitOk) vkTrainer.reset();
        } else {
            vkTrainer.reset();
        }
        vkTrainInitMs=MonoNowMs()-tv0;
        if (residentVk && !vkTrainInitOk) return fail(vkTrainErr);
        if (vkShape && !vkTrainInitOk) vkTrainFallback=true;
    } else {
        vkTrainErr=aniso?"ANISO_CPU_ONLY":(pinhole?"PINHOLE_CPU_ONLY":"CPU_FORCE");
    }
    double firstFullMse=0, lastFullMse=0;
    int step=0, vkSteps=0, peakLive=int(model.gs.size()), fullCapacitySteps=0;
    double lastPairMs=0;
    double peakSubmitMs=0;
    int peakSubmitStep=0,peakSubmitPairs=0;
    std::vector<IgsGaussGpu> inG,outG;
    bool finalized=!online;
    const bool parallelBuild=online && j.name.find("_ASYNCSEED")!=std::string::npos;
    const bool rankLive=parallelBuild && j.name.find("_SEEDRANK")!=std::string::npos;
    const bool injectLive=online && j.name.find("_INJECT")!=std::string::npos;
    std::future<LiveBatch> building;
    int buildStep=0;
    std::vector<int> available;
    const int visitRate=online?knob("_VISIT",99):0;
    // Once the last cameras arrive there are fewer mid-res slots left
    // with an earlier start. Spend extra credit here, never in the HD sweeps.
    const int finalRate=online?knob("_LAST",50):0;
    const int highVisitRate=online?knob("_HVIS",50):0;
    const bool catchUp=online && j.name.find("_CATCHUP")!=std::string::npos;
    if(visitRate<0 || finalRate<0 || highVisitRate<0 || (catchUp && (visitRate || finalRate)))return fail("Invalid visit budget");
    // Score readback indices belong to the original last sweep. Verify
    // they all fall inside the protected tail before editing earlier pairs.
    if(highVisitRate && (pairSteps!=600 || fullN!=40 || lowSteps!=480 ||
            *std::min_element(lastVisit.begin(),lastVisit.end())<pairSteps-40))
        return fail("High visit budget requires a complete 600-step plan");
    const int goal=online?knob("_DEBT",30):0;
    const int cover=online?knob("_COVER",30):0;
    if(cover && (!goal || cover<12))return fail("COVER requires DEBT and a valid target");
    // The balanced ablation changes only the 84/168 boundary. COVER
    // still forecasts the remaining pairs from the actual pose handoff.
    const bool testedSplit=quarterPct==50 || (cover && (quarterPct==60 || quarterPct==66 || quarterPct==70));
    if(goal && (goal<12 || highVisitRate || catchUp || pairSteps!=600 || fullN!=40 ||
                lowSteps!=480 || !testedSplit ||
                finalRate!=40 || visitRate!=25 ||
                adaptiveViews || solo || timed))
        return fail("DEBT needs the fixed online 600 visit plan");
    VisitBudget budget;
    std::vector<VisitBudget::Pair> adjusted;
    int midTransfers=0,highTransfers=0;
    std::ostringstream forecastLog;
    const bool dumpPairs=online && j.name.find("DUMP_INPUT")!=std::string::npos;
    std::ostringstream visitLog;
    if(online && !budget.bind(input.rawPaths,n))return fail("Invalid initial camera identities");
    std::mt19937 liveRng(6060);
    size_t cursor=0;
    auto resetPairs=[&] {
        available.resize(n);
        std::iota(available.begin(),available.end(),0);
        cursor=available.size();
    };
    if(online)resetPairs();
    // A newly fitted prefix can arrive just before a split. Give the
    // old rows the rest of that interval, then inject into the new one.
    // Never hold the final pose or wait for an unpublished camera.
    const bool guardSplit=goal && cover && pairSteps==600 && quarterSteps==300 &&
        densifyInterval==24 && j.name.find("_SPLITGAP")!=std::string::npos;
    auto poseBarrier=[&](int at) {
        if(!guardSplit || n!=24 || at<quarterSteps || at>=densifyEnd)return at;
        int next=at+(densifyInterval-(at-densifyStart)%densifyInterval)%densifyInterval;
        return next-at<=8 && next<=densifyEnd ? next : at;
    };
    const int shield=quickLive?knob("_SHIELD",50):0;
    LiveFaceGuard faceGuard;
    const int bankMode=(quickLive || (goal && cover))?knob("_XFER",2):0;
    std::vector<IgsGaussGpu> liveState;
    std::vector<IgsRebaseRow> compactState;
    LiveVotes voteCache;
    const bool reuseVotes=quickLive && j.name.find("_FASTKEEP")!=std::string::npos;
    if(bankMode==1)liveState.reserve(model.liveLimit);
    if(bankMode==2)compactState.reserve(model.liveLimit);
    const bool requestLock=quickLive && j.name.find("_SYNCPOSE")!=std::string::npos;
    bool locked=requestLock && plus36 && n==16 && pairSteps==QuickPosePlan::steps &&
                visitRate==25 && finalRate==40 && !catchUp && !highVisitRate;
    int tailEdits=0;
    if(locked) {
        adjusted=QuickPosePlan::build(plan);
        tailEdits=QuickPosePlan::reinforceEnd(adjusted,knob("_ENDHD",4));
        if(adjusted.empty())return fail("Invalid fixed quick pairs");
    }
    std::ostringstream streamLog;
    double firstSubmit=0, captureGpu=0, peakChunk=0;
    std::ostringstream earlyTimes;
    int earlySteps=0;
    // Keep ordered pairs and every structural edit. After the full set has
    // arrived there is no capture traffic to protect while BuildLive runs.
    const int fenceMode=locked ? knob("_FENCE",2) : 0;
    // Balanced poses arrive asynchronously (10/12, 24, 32, 40).
    // Only the fixed 600-step plan may coalesce short submissions.
    const bool liveBatch=goal && cover && parallelBuild && j.name.find("_BATCH02")!=std::string::npos;
    // Commit a complete prefix at a step boundary rather than on CPU
    // completion. The regular grid leaves 9/11/10 steps before split 228,
    // split 324 and reset 390. Never block the camera publication thread.
    bool poseGrid=liveBatch && n==10 && quarterSteps==300 && curve==26 &&
        densifyStart==60 && densifyInterval==24 && densifyEnd==450 && !guardSplit &&
        j.name.find("_POSEGRID")!=std::string::npos;
    const bool paceGrowth=liveBatch && !poseGrid && curve==26 && quarterSteps==300 &&
        splitStart==10 && splitEnd==75 && freq==25 && j.name.find("_PACED")!=std::string::npos;
    const bool paceBySpan=paceGrowth && j.name.find("_CADENCE")!=std::string::npos;
    double paceBegin=0, paceMs=0, frameMs=0;
#ifndef IGS_REPLAY
    if((paceBySpan || poseGrid) && (n==10 || n==12)) {
        // Only read the immutable, already published prefix. No camera calls.
        std::vector<ArFrameMetaRecord> frames;
        if(ReadArFramesMeta(window+"/ar_frames_meta.bin",frames) && frames.size()==size_t(n)) {
            bool ordered=true;
            for(int i=1;i<n;++i)
                ordered=ordered && frames[i].timestampMs>frames[i-1].timestampMs;
            const double span=frames.back().timestampMs-frames.front().timestampMs;
            if(ordered && std::isfinite(span))frameMs=span/(n-1);
        }
    }
#endif
    // A short arc (estimated 40-frame duration under 7.8 seconds)
    // needs the complete set earlier. Select once from capture timestamps,
    // never from CPU/GPU completion times. Both grids preserve all splits.
    const bool shortGrid=poseGrid && frameMs>0 && frameMs<200.;
    const auto gridEnd=[&] {
        if (shortGrid) return n==10 ? 177 : n==24 ? 253 : n==32 ? 313 : lowSteps;
        return n==10 ? 219 : n==24 ? 313 : n==32 ? 380 : lowSteps;
    };
    // Approach the requested population smoothly over three splits.
    // Preserve the measured early pace and the last 120k capacity.
    const int midCurve=goal && cover && pairSteps==600 && quarterSteps==300 &&
        curve==26 && densifyStart==60 && densifyInterval==24 && densifyEnd==450
        ? knob("_MIDCV",60) : 0;
    if(midCurve<0 || (midCurve && midCurve<26))return fail("Invalid mid-stage curve");
    // A shifted split has just introduced a fresh batch of Gaussians.
    // Avoid a second population change while they are still settling.
    const bool splitSafe=midCurve && j.name.find("_SPLITSAFE")!=std::string::npos;
    int growthCurve=curve;
    bool finalQueued=false;
    int previewGrouped=0,postGrouped=0;
    double previewPeakMs=0;
    const auto wall=[](){return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();};
    while (step<trainEnd) {
        if (cancelled.load()) return fail("已取消");
        if(!finalized) {
            if(MonoNowMs()-start>30000)return fail("Timed out waiting for final cameras");
            if(!building.valid()) {
                Input next;
                {
                    std::lock_guard<std::mutex> lock(inputMutex);
                    if(pending.directory==window || pending.directory==j.work) {
                        next=std::move(pending);
                        pending=Input{};
                    }
                }
                if(!next.directory.empty()) {
                    const bool final=next.directory==j.work;
                    const size_t count=next.cameras.size();
                    if(count<10 || count>40 || next.rgb.size()!=count || next.rawPaths.size()!=count ||
                       next.landmarks.size()<24 || (final && count!=40))
                        return fail("Incomplete online pose update");
                    // Never wait for a skipped prefix or apply its sequence
                    // to reordered cameras. Continue with the live budget.
                    if(locked) {
                        locked=int(count)==QuickPosePlan::next(n) && final==(count==40);
                        for(int i=0;locked && i<n;++i)
                            locked=LiveLeaf(input.rawPaths[i])==LiveLeaf(next.rawPaths[i]);
                        if(!locked)adjusted.clear();
                    }
                    // A short capture can skip a prefix. Never wait for a
                    // missing one or apply a boundary to the wrong camera set.
                    if(poseGrid && (count!=size_t(n==10?24:n==24?32:40) || final!=(count==40)))
                        poseGrid=false;
                    finalQueued=final;
                    buildStep=step;
                    // Deferred fallback also handles thread resource pressure.
                    const auto policy=parallelBuild ? std::launch::async | std::launch::deferred
                                                    : std::launch::deferred;
                    building=std::async(policy,BuildLive,std::move(next),input.rawPaths,
                                        injectLive,final && dumpPairs,rankLive,
                                        quickLive && j.name.find("_NOVEL")!=std::string::npos,guardHorizon);
                }
            }
            if(building.valid() && (!locked || step>=QuickPosePlan::limit(n)) &&
               (!poseGrid || step>=gridEnd()) &&
               (finalQueued || step>=poseBarrier(step)) && (step>=lowSteps ||
                building.wait_for(std::chrono::seconds(0))!=std::future_status::timeout)) {
                const double change=MonoNowMs();
                auto batch=building.get();
                auto& next=batch.input;
                auto& updated=batch.views;
                const bool final=next.directory==j.work;
                const int count=int(updated.size());
                if(!final && n==24 && count==32 && goal && cover && pairSteps==600 && quarterSteps==300 &&
                   densifyStart==60 && densifyInterval==24 && densifyEnd==450 &&
                   step>=quarterSteps && j.name.find("_LATESPLIT")!=std::string::npos) {
                    const int next=step+24-(step-densifyStart)%24;
                    // Only the first split after the 84 -> 168 transition
                    // has replicated gains. Later windows remain replay-only.
                    const bool first=next==quarterSteps+densifyInterval;
                    if(first && next-step<=8 && next+8<=densifyEnd && !structureAt(next+8) &&
                       !pruneAt(next+8) && !resetAt(next+8))shiftedSplit=next;
                }
                if(batch.depths.size()<12)return fail("Missing online scale");
                streamLog<<(streamLog.tellp()>0?",":"")<<R"({"at":)"<<step<<R"(,"from":)"<<n
                         <<R"(,"to":)"<<count<<R"(,"final":)"<<int(final)
                         <<R"(,"built":)"<<buildStep<<R"(,"buildMs":)"<<batch.buildMs;
                if(locked && shield>0)faceGuard.read(window);
                if(j.name.find("_REBASE")!=std::string::npos && step) {
                    auto rebase=[&](auto& rows) {
                        return RebaseLive(input,next,views,updated,*vkTrainer,streamLog,batch,injectLive,
                                          retainLive,parallelCopy,splitLive,rows,reuseVotes?&voteCache:nullptr,
                                          locked && final?knob("_FARSHIFT",8):0,
                                          locked && final?knob("_BACKGAIN",50):0,
                                          locked && final?knob("_SEPARATE",65):0,
                                          goal && cover && pairSteps==600 && j.name.find("_KEEPVIEW")!=std::string::npos,
                                          faceGuard,locked?shield:0);
                    };
                    if(!(bankMode==2?rebase(compactState):rebase(liveState)))
                        return fail("Unstable online pose registration");
                }
                if(final || !bankMode)std::vector<IgsGaussGpu>().swap(liveState);
                if(final) {
                    std::vector<IgsRebaseRow>().swap(compactState);
                    voteCache=LiveVotes{};
                }
                if(final) {
                    std::vector<IgsFloat4> centers;
                    for(const auto& v:updated)centers.push_back({v.eye.x,v.eye.y,v.eye.z,0.f});
                    if(!vkTrainer->RefreshCenters(centers))return fail("Final center upload failed");
                }
                streamLog<<R"(,"ms":)"<<(MonoNowMs()-change)<<'}';
                if(!budget.bind(next.rawPaths,count))return fail("Invalid camera identities");
                views.swap(updated);
                points.swap(batch.points);
                model.depthUnit=Med(batch.depths);
                input=std::move(next);
                n=count;
                packedWidth=0;
                finalized=final;
                if(final && step<=410)finalGap=false;
                if(final && goal) {
                    std::vector<VisitBudget::Pair> pairs(pairSteps);
                    for(int k=step;k<pairSteps;++k)
                        pairs[k]={uint32_t(plan[k].ia),uint32_t(plan[k].ib)};
                    adjusted=budget.forecast(std::move(pairs),step,lowSteps,finalRate);
                    if(dumpPairs)for(int k=step;k<pairSteps;++k)
                        forecastLog<<(k==step?"":",")<<adjusted[k][0]<<','<<adjusted[k][1];
                    midTransfers=budget.coverTail(adjusted,step,std::max(step,quarterSteps),
                                                  lowSteps,goal,1);
                    // The last two batches (24->32->40) arrive late. Budget
                    // at most two HD transfers per view, preserving IM01.
                    if(cover)highTransfers=budget.coverTail(adjusted,step,lowSteps,pairSteps-40,
                                                           cover,2,16,2);
                }
                resetPairs();
            }
            // Pace by actual registered cameras. Save mid-resolution
            // slots for late surfaces and every HD step for the final poses.
            const int prefixEnd=locked?QuickPosePlan::limit(n):poseGrid?gridEnd():!quickLive?lowSteps:
                (n<16?60:n<24?80:n<32?128:plus36 && n<36?150:lowSteps-reserveMid);
            if(!finalized && step>=prefixEnd) {
                std::this_thread::sleep_for(std::chrono::milliseconds(4));
                continue;
            }
        }
        bool resume=residentVk && vkTrainer && vkTrainer->ResidentCount()!=0;
        int liveNow=resume?int(vkTrainer->ResidentCount()):int(model.gs.size());
        peakLive=std::max(peakLive,liveNow);
        if (vkTrainer && vkTrainInitOk) {
            int segEnd=step;
            int limit=finalized?segmentLimit:1;
            if (fenceMode && locked && !finalized) {
                // Don't batch across a pose boundary. Under live preview
                // only group short steps in the 32-view 84² phase.
                if (finalQueued) limit=segmentLimit;
                else if (fenceMode==2 && n==32 && step<quarterSteps && lastPairMs>0 && lastPairMs<=14.)
                    limit=std::min(segmentLimit,2);
                limit=std::min(limit,QuickPosePlan::limit(n)-step);
            }
            if (liveBatch && !finalized) {
                // Yield promptly to a ready camera update. Never consume a
                // 336² pair before the final handoff, even on a long take.
                if (finalQueued) limit=segmentLimit;
                else if (step<quarterSteps && lastPairMs>0 && lastPairMs<=14. && !building.valid())
                    limit=std::min(segmentLimit,2);
                limit=std::min(limit,(poseGrid?gridEnd():lowSteps)-step);
            }
            if (timed) {
                const double remain=stopMs-(MonoNowMs()-budgetStart);
                limit=std::clamp(int(remain/std::max(50.,lastPairMs*1.4)),1,segmentLimit);
            }
            for (; segEnd<trainEnd; ++segEnd) {
                int sn=segEnd+1;
                if (segEnd-step+1>=limit || densifyAt(sn) || structureAt(sn) || pruneAt(sn) || resetAt(sn) ||
                    sn==quarterSteps || sn==lowSteps || sn==trainEnd || restartAt(sn) || checkGain(sn) || checkTail(sn)) break;
            }
            double tPack=MonoNowMs();
            if (!resume) {
                inG.resize(model.gs.size());
                TrainFor(liveNow,[&](int i,int) { inG[i]=model.packGpu(model.gs[i]); });
                ++stateUploads; stateInBytes+=inG.size()*sizeof(IgsGaussGpu);
            }
            vkSegUploadMs+=MonoNowMs()-tPack;
            std::vector<IgsVkTrainer::StepDesc> seg;
            seg.reserve(segEnd-step+1);
            if(feedback && (step==quarterSteps || step==lowSteps)) progress.reset();
            for (int k=step;k<=segEnd;++k) {
                IgsVkTrainer::StepDesc d;
                // Freeze the last complete sweep, including every IM01 readback.
                if(adaptiveViews && k>=quarterSteps && k<pairSteps-n && k<lastVisit[plan[k].ia] && k<lastVisit[plan[k].ib])
                    progress.assign(plan[k].ia,plan[k].ib,k);
                d.viewA=uint32_t(plan[k].ia); d.viewB=uint32_t(plan[k].ib);
                if(!finalized && !locked) {
                    if(cursor+2>available.size()) {
                        std::shuffle(available.begin(),available.end(),liveRng);
                        cursor=0;
                    }
                    d.viewA=available[cursor++];
                    d.viewB=available[cursor++];
                }
                if(online) {
                    if(!adjusted.empty()) {
                        d.viewA=adjusted[k][0];
                        d.viewB=adjusted[k][1];
                        budget.assign(d.viewA,d.viewB,0);
                    } else if(k>=lowSteps && k<pairSteps-40 && highVisitRate)
                        budget.assignHigh(d.viewA,d.viewB,highVisitRate);
                    else if(catchUp && k>=quarterSteps && k<lowSteps)
                        budget.assignMid(d.viewA,d.viewB);
                    else
                        budget.assign(d.viewA,d.viewB,k>=lowSteps?0:(finalized && finalRate?finalRate:visitRate));
                    if(dumpPairs)visitLog<<(k?",":"")<<d.viewA<<','<<d.viewB;
                }
                d.token=uint32_t(k+1);
                if(imAxes || (imFree && depthViews>=3)) {
                    constexpr int ticks[]={380,570,740,865,935};
                    constexpr float weight[]={.24f,.38f,.45f,.42f,.15f};
                    for(int g=0;g<5;++g) if(k+1==(ticks[g]*pairSteps+500)/1000) {
                        d.guardStrength=imFree && depthViews>=3?weight[g]:0.f;
                        d.axisPixels=float(axisPixels);
                        ++guardPasses;
                        break;
                    }
                }
                d.high=k>=lowSteps;
                if(gate && d.high && k<pairSteps-40) {
                    // GATE03 isolates residual transmittance. Keep the
                    // projection support and per-hit threshold unchanged.
                    d.visibility=gate==3?.003f:gate*.001f;
                    // TRCUT02 keeps the default termination test bit-for-bit.
                    d.transmittance=transGate==2?.002f:(transGate?transGate:gate)*.001f;
                }
                if(imQuality && d.high) {
                    if(timed || lastVisit[plan[k].ia]==k)d.scoreA=plan[k].ia;
                    if(!solo && (timed || lastVisit[plan[k].ib]==k))d.scoreB=plan[k].ib;
                }
                d.quarter=k<quarterSteps;
                d.phase=usePhase(k);
                croppedViews+=int(cropAt(k,false))+int(!solo && cropAt(k,true));
                if(k>=fineStart) {
                    d.rateOverride=tailRates;
                    d.refineColor=refineColor;
                    d.fullSupport=fullSupport;
                }
                d.solo=solo;
                d.decay=decayAt(k);
                if(trainEnd<pairSteps) {
                    const int start=trainEnd-fullN;
                    const float u=float(k+1-start)/fullN;
                    d.decay=(1.f-u)*decayAt(start-1)+u*decayAt(pairSteps-1);
                }
                seg.push_back(d);
            }
            IgsVkTrainer::Timings tm;
            uint32_t ov=0; std::string segErr;
            std::vector<double> vmse;
            bool ok=true;
            if(online && requestDetail && step==lowSteps) {
                if(!finalized || n!=fullN)return fail("Detail targets need all final cameras");
                prepareDetail();
            }
            const int levelWidth=step>=lowSteps?highSide:step<quarterSteps?W/4:W/2;
            if(cacheLevel) {
                // Segment boundaries already split at both pyramid transitions.
                // Keep global view IDs for projection, target lookup and SH gradients.
                if(packedWidth!=levelWidth) {
                    const double t=MonoNowMs();
                    std::vector<int> ids(n);
                    std::iota(ids.begin(),ids.end(),0);
                    ok=uploadViews(ids,segErr,levelWidth);
                    if(ok)packedWidth=levelWidth;
                    if(ok && levelWidth>W)detail.clear();
                    vkSegUploadMs+=MonoNowMs()-t;
                }
            } else if (streamViews) {
                // Keep the original pair plan. Only the descriptor-local IDs change.
                double t=MonoNowMs();
                std::vector<int> ids;
                for (auto &d:seg) {
                    ids.push_back(int(d.viewA)); d.viewA=uint32_t(ids.size()-1);
                    if (!solo) { ids.push_back(int(d.viewB)); d.viewB=uint32_t(ids.size()-1); }
                }
                ok=uploadViews(ids,segErr,levelWidth,step);
                vkSegUploadMs+=MonoNowMs()-t;
            }
            if (tuneVk) vkTrainer->SetStream(occVk,sparseVk,traceVk,warpVk,step<lowSteps || tileCut!=0u,step<quarterSteps?1u:0u);
            vkTrainer->SetProfile(traceVk);
            if(opTimes)vkTrainer->SetOpTimes(&traces[step>=lowSteps?2:step<quarterSteps?0:1].operators);
            if(online && !firstSubmit)firstSubmit=double(wall());
            if (ok) ok=vkTrainer->RunSegment(inG,seg,model.depthUnit,tm,ov,vmse,outG,segErr,resume,residentVk,
                                             bpStats?&backwardStats:nullptr);
            vkTrainer->SetProfile(false);
            if(opTimes)vkTrainer->SetOpTimes(nullptr);
#ifdef IGS_ENABLE_MOMENT_NPU
            if(externalMoments) {
                bridgeMs=vkTrainer->MomentBridgeMs();
                bridgeWaitMs=vkTrainer->MomentWaitMs();
            }
#endif
            if (ok) {
                // The last unscored dual pair in each completed segment
                // owns the two work buffers. Never sample serial IM01 draws.
                if(primary && finalized && n==40 && segEnd>=pairSteps-80 && !seg.empty() &&
                   seg.back().high && !seg.back().solo && seg.back().scoreA<0 && seg.back().scoreB<0 &&
                   vkTrainer->DualSteps()>0 && primaryCount<primary->samples.size()) {
                    const double begin=MonoNowMs();
                    for(int eye=0;eye<2 && primaryCount<primary->samples.size();++eye) {
                        auto id=eye?seg.back().viewB:seg.back().viewA;
                        if(id>=40 || sampled[id])continue;
                        auto& s=primary->samples[primaryCount];
                        if(!vkTrainer->IdleTransmittance(eye!=0,s.trans,id,litGap?&s.deficit:nullptr))continue;
                        int cells=0;
                        s.camera=GuardCamera(views[id],input,id,cells);
                        s.ready=sampled[id]=true;
                        ++primaryCount;
                    }
                    primaryMs+=MonoNowMs()-begin;
                }
                dualSteps=vkTrainer->DualSteps();
                auto &a=traces[step>=lowSteps?2:step<quarterSteps?0:1];
                a.steps+=int(seg.size());
                a.liveSum+=double(liveNow)*seg.size();
                a.gpu+=tm.gpuMs;
                // Non-TRACE segments reserve stream counters for geometry diagnostics.
                if(imFree)attenuated+=vkTrainer->StreamCount(0);
                if(imAxes)axesClamped+=vkTrainer->StreamCount(1);
                if (traceVk) {
                    for(unsigned k=0;k<3;++k)a.counters[k]+=vkTrainer->StreamCount(k);
                    for(unsigned k=0;k<7;++k)a.hist[k]+=vkTrainer->TileStat(k);
                }
                const auto &prof=vkTrainer->ProfileMs();
                // Take the first pair of each homogeneous segment only.
                if (traceVk && prof.size()>=27) {
                    ++a.samples;
                    for (int k=0;k<13;++k) a.parts[k]+=prof[k]+prof[13+k];
                    a.parts[13]+=prof[26];
                }
            }
            vkSegUploadMs+=tm.uploadMs; vkSegRecordMs+=tm.recordMs;
            vkSegGpuMs+=tm.gpuMs; vkSegReadbackMs+=tm.readbackMs;
            if(tm.gpuMs>peakSubmitMs) {
                peakSubmitMs=tm.gpuMs;
                peakSubmitStep=step+1;
                peakSubmitPairs=int(seg.size());
            }
            vkTrainOverflow|=ov;
            vkDenseTileMax=vkTrainer->DenseTileMax();
            if (!vmse.empty()) vkLastViewMse=vmse.back();
            ++vkTrainSegments;
            if (ok && (residentVk ? vkTrainer->ResidentCount()==uint32_t(liveNow) : outG.size()==inG.size())) {
                vkTrainUsed=true;
                vkSteps+=int(seg.size());
                if (liveNow>=model.liveLimit) fullCapacitySteps+=int(seg.size());
                for (int k=step;k<=segEnd;++k) {
                    int j=k-step;
                    double pairMse=solo?vmse[j]:0.5*(vmse[size_t(2*j)]+vmse[size_t(2*j+1)]);
                    if (!std::isfinite(pairMse)) return fail("优化数值异常");
                    bool high=k>=lowSteps;
                    if(feedback) {
                        progress.observe(plan[k].ia,k,vmse[2*j],high);
                        progress.observe(plan[k].ib,k,vmse[2*j+1],high);
                    }
                    if (high) { if (firstFullMse==0) firstFullMse=pairMse; lastFullMse=pairMse; }
                }
                int sn=segEnd+1;
                if(checkTail(sn))adaptTail(sn);
                if(checkGain(sn) && progress.plateau(sn,pairSteps,relativeScale)) {
                    lowSteps=fineStart=sn;
                }
                bool d=densifyAt(sn), s=structureAt(sn), p=pruneAt(sn), r=resetAt(sn);
                const bool finish=(timed && MonoNowMs()-budgetStart>=stopMs) ||
                                  (trainEnd<pairSteps && sn==trainEnd);
                if (finish) { d=s=r=false; p=!fixedPool; }
                const bool restart=!finish && restartAt(sn);
                const bool event=d || p || r || s || restart;
                if (gpuDensity && event) {
                    double tDens=MonoNowMs();
                    IgsVkTrainer::Density cfg;
                    IgsVkTrainer::DensityResult moved;
                    const bool atLate=sn*10>=pairSteps*4;
                    cfg.capacity=uint32_t(model.liveLimit);
                    cfg.reset=r;
                    cfg.restart=restart;
                    cfg.commitEma=emaPct>0 && (finish||sn==pairSteps);
                    if(clip && (finish||sn==pairSteps))cfg.limitRadius=uint32_t(clip);
                    cfg.warm=sn>=std::max(5,pairSteps/10);
                    cfg.recycle=d && atLate && !r;
                    cfg.rebalance=model.densityMode==2;
                    cfg.rate=model.grow?(atLate?.16f:.12f):atLate?(model.liveLimit<=64000?.09f:.13f):.06f;
                    cfg.cap=d?(model.liveLimit<=64000?5760u:12288u):0u;
                    if (burst) {
                        cfg.rate=atLate?.235f:.18f;
                        if (d) cfg.cap=12288u;
                    }
                    if(ramp && d) {
                        // Aim for the live limit at the last split, accounting
                        // for past pruning. Delay expensive splats until they
                        // have enough gradient evidence to compete.
                        int remain=1+(densifyEnd-sn)/densifyInterval;
                        float ratio=float(model.liveLimit)/std::max(1,liveNow);
                        float needed=std::pow(std::max(ratio,1.f),1.f/remain)-1.f;
                        cfg.rate=std::clamp(needed+.035f,.045f,.65f);
                        cfg.cap=24000u;
                    }
                    if(paceGrowth && d && !finalized && n<=12 && !building.valid()) {
                        if(sn==60)paceBegin=MonoNowMs();
                        if(sn==156 && paceBegin>0) {
                            paceMs=(MonoNowMs()-paceBegin)/96.;
                            if(!paceBySpan) {
                                if(paceMs>14.5)growthCurve=60;
                            } else if(frameMs>0) {
                                // Credit only extra time above a 10 s capture,
                                // spread over the full 600-step budget. A slow
                                // take can afford more early geometry.
                                const double credit=std::max(0.,frameMs-10000./39.)*(40-n)/pairSteps;
                                const double pressure=std::clamp((paceMs-credit-14.)/.5,0.,1.);
                                growthCurve=curve+int(std::lround((60-curve)*pressure));
                            }
                        }
                    }
                    if(curve && d) {
                        // Use the actual post-prune count on device. The cap
                        // is an upper bound on live splats, never a request to
                        // pad the model or to split an unobserved parent.
                        int k=1+(sn-densifyStart)/densifyInterval;
                        float u=std::pow(float(k)/splitEvents,growthCurve*.1f);
                        if(midCurve && !(splitSafe && shiftedSplit) && k>=13 && k<splitEvents && n>=32) {
                            const float target=std::pow(float(k)/splitEvents,midCurve*.1f);
                            u+=(target-u)*std::min(1.f,(k-12)/3.f);
                        }
                        int ceiling=int(initialGaussians)+int(std::lround((model.liveLimit-int(initialGaussians))*u));
                        // A later expansion curve can fall below the current
                        // population. Leave room for new geometry at each split.
                        if(growthCurve!=curve)ceiling=std::max(ceiling,liveNow+128);
                        cfg.capacity=uint32_t(std::clamp(ceiling,liveNow,model.liveLimit));
                        cfg.rate=.65f;
                        cfg.cap=36000u;
                        cfg.recycle=cfg.recycle && k==splitEvents;
                    }
                    cfg.minRadius=.0007f*model.depthUnit;
                    cfg.alphaCut=p?(pruneCut==45?.045f:pruneCut*.001f):sn>pairSteps/2?.03f:.01f;
                    if(restart && !d && !p && !r && !s) {cfg.alphaCut=0.f;cfg.warm=false;}
                    if (!vkTrainer->ApplyDensity(cfg,moved,segErr)) return fail(segErr);
                    model.densityAdded+=int(moved.added); model.densityReplaced+=int(moved.replaced);
                    model.densifyEvents+=int(d); model.pruneEvents+=int(p);
                    gpuEvents++; gpuPruned+=int(moved.pruned); gpuDensityMs+=moved.gpuMs;
                    growth.push_back({sn,liveNow,int(cfg.capacity),int(moved.pruned),int(moved.replaced),
                                      int(moved.added),int(vkTrainer->ResidentCount()),moved.gpuMs});
                    peakLive=std::max(peakLive,int(vkTrainer->ResidentCount()));
                    model.profDensify+=MonoNowMs()-tDens;
                }
                if (!residentVk || finish || sn==pairSteps || (!gpuDensity && event)) {
                    double tUnpack=MonoNowMs();
                    if (residentVk && !vkTrainer->ReadState(outG,segErr,retain && sn==pairSteps)) return fail(segErr);
                    ++stateDownloads; stateOutBytes+=outG.size()*sizeof(IgsGaussGpu);
                    model.gs.resize(outG.size());
                    if (rotate) model.rotations.resize(outG.size());
                    TrainFor(int(outG.size()),[&](int i,int) { model.unpackGpu(i,outG[i]); });
                    const auto activeSH=vkTrainer->HigherTerms(uint32_t(sn));
                    if(activeSH) {
                        model.enableHigher(activeSH==12?3:2);
                        TrainFor(int(outG.size()),[&](int i,int) {
                            for(uint32_t k=0;k<activeSH;++k) {
                                const auto v=vkTrainer->ReadSH(i,k);
                                model.extra[i].coeff[k]=V{v.x,v.y,v.z};
                            }
                        });
                        stateOutBytes+=outG.size()*vkTrainer->SHPlanes(activeSH)*16u;
                    }
                    vkSegReadbackMs+=MonoNowMs()-tUnpack;
                }
                lastPairMs=(MonoNowMs()-tPack)/seg.size();
                if (!gpuDensity && event) {
                    double tDens=MonoNowMs();
                    model.densifyAndPrune(sn,pairSteps,d,p,r);
                    model.profDensify+=MonoNowMs()-tDens;
                }
                for (int k=step;k<=segEnd;++k) {
                    if (k%notifyEvery==0 || k+1==pairSteps) notifyStep(k+1);
                }
                if(!finalized) {
                    // A fence establishes completion of the whole segment.
                    // Credit all its steps only at that instant.
                    const auto done=wall();
                    for(size_t i=0;i<seg.size();++i)earlyTimes<<(earlySteps++?",":"")<<done;
                    if(seg.size()>1)(finalQueued ? postGrouped : previewGrouped)++;
                    if(!finalQueued)previewPeakMs=std::max(previewPeakMs,MonoNowMs()-tPack);
                    captureGpu+=tm.gpuMs;
                    peakChunk=std::max(peakChunk,MonoNowMs()-tPack);
                }
                step=segEnd+1;
                if (finish) break;
                continue;
            }
            vkTrainErr=segErr;
            if (residentVk) return fail("Resident segment rejected: "+segErr);
            vkTrainFallback=true;
            vkTrainer.reset();
        }
        int ia=plan[step].ia, ib=plan[step].ib;
        bool high=step>=lowSteps;
        model.quarter=step<quarterSteps;
        if (desiredSH>1 && step*100>=pairSteps*shStart)
            model.enableHigher(desiredSH==3 && step*100>=pairSteps*std::min(99,shStart+20)?3:2);
        float decay=decayAt(step);
        float pairMse=model.stepPair(views[ia],views[ib],high,decay);
        if (liveNow>=model.liveLimit) ++fullCapacitySteps;
        if (!std::isfinite(pairMse)) return fail("优化数值异常");
        if (high) { if (firstFullMse==0) firstFullMse=pairMse; lastFullMse=pairMse; }
        int stepNo=step+1;
        bool d=densifyAt(stepNo), s=structureAt(stepNo), p=pruneAt(stepNo), r=resetAt(stepNo);
        const bool finish=timed && MonoNowMs()-budgetStart>=stopMs;
        if (finish) { d=s=r=false; p=!fixedPool; }
        if (d || p || r || s) {
            double tDens=MonoNowMs();
            model.densifyAndPrune(stepNo,pairSteps,d,p,r);
            model.profDensify+=MonoNowMs()-tDens;
        }
        if (step%notifyEvery==0 || step+1==pairSteps) notifyStep(stepNo);
        ++step;
        if (finish) break;
    }
    vkTrainComplete=vkTrainInitOk && vkTrainUsed && !vkTrainFallback && vkTrainErr.empty() && vkSteps==step;
    if (vkTrainer) vkTrainSegments=vkTrainer->SegmentCount();
    const double trained=MonoNowMs();
    double imPsnr=0, imSsim=0;
    int imScored=0;
    if(imQuality && vkTrainComplete) {
        std::vector<int> seen(n,-1);
        for(int k=lowSteps;k<step;++k) {
            seen[plan[k].ia]=k+1;
            if(!solo)seen[plan[k].ib]=k+1;
        }
        std::ostringstream scores;
        scores<<"{\"source\":\"last_full_training_draw\",\"rows\":12,\"cols\":16,\"views\":[";
        for(int id=0;id<n;++id) if(seen[id]>0) {
            const auto *cells=vkTrainer->QualityRow(id);
            const auto count=IgsVkTrainer::kQualityCells;
            double mse=0,ssim=0;
            scores<<(imScored?",":"")<<"{\"view\":"<<id<<",\"step\":"<<seen[id]<<",\"mseGrid\":[";
            for(uint32_t k=0;k<count;++k) {
                const auto& v=cells[k];
                if(v.z!=float(seen[id]) || !std::isfinite(v.x+v.y) || v.x<0)
                    return fail("Invalid quality readback");
                mse+=v.x; ssim+=v.y;
                scores<<(k?",":"")<<v.x;
            }
            double db=-10.*std::log10(std::max(mse/count,1e-12));
            scores<<"],\"psnr\":"<<db<<",\"ssim\":"<<ssim/count<<"}";
            imPsnr+=db; imSsim+=ssim/count; ++imScored;
        }
        scores<<"]}";
        const std::string body=scores.str();
        FILE *out=std::fopen((j.scene+"/im_quality.json").c_str(),"wb");
        if(!out)return fail("Cannot create quality report");
        bool wrote=std::fwrite(body.data(),1,body.size(),out)==body.size();
        if(std::fclose(out) || !wrote)return fail("Cannot write quality report");
    }
    // A production preview can skip diagnostic renders. This never changes
    // training, export, or the independent held-out benchmark.
    const bool diagnostics=!timed && j.name.find("_PREVIEW")==std::string::npos;
    if (diagnostics) ViewerNotifyTierReady(1,95,"输入视角重放评估");
    const double evalStart=MonoNowMs();
    double evalSum=0;
    if (diagnostics) for (int i=0;i<n;++i) evalSum+=model.evalView(views[i]);
    const double evalMs=diagnostics?MonoNowMs()-evalStart:0;
    const double evalMse=evalSum/std::max(1,n);
    const double evalPsnr=evalMse>1e-12? -10.0*std::log10(evalMse):99.0;
    ViewerNotifyTierReady(1,96,"写入高斯场景");
    const double exportStart=MonoNowMs();
    int floatersRemoved=0;
    double floaterMs=0;
    // Research only. Sparse opaque coverage can misclassify valid translucent surfaces.
    const bool filter=j.name.find("_FDEPTH")!=std::string::npos && gpuDensity && !fixedPool &&
                      j.name.find("_DUMP_INPUT")!=std::string::npos;
    const bool angular=j.name.find("_ANG04")!=std::string::npos && gpuDensity && !fixedPool;
    const bool audit=(filter || angular) && j.name.find("_FBEFORE")!=std::string::npos &&
                     j.name.find("_DUMP_INPUT")!=std::string::npos;
    std::vector<uint8_t> drop;
    if(filter) drop=Floaters(model.gs,views);
    // Keep slot indices stable for the second SH3 pass. Both passes use
    // exactly the same .04 opacity threshold.
    auto suppress=[&]() {
        for(size_t i=0;i<drop.size();++i) if(drop[i]) {
            model.gs[i].alpha=0;
            ++floatersRemoved;
        }
    };
    if(primary && primaryCount==primary->samples.size() && vkTrainComplete) {
        const double begin=MonoNowMs();
        IdleDepth layers;
        layers.enabled=layers.soften=softFront;
        layers.compensation=.01f*layerGain;
        layers.extent=.01f*sheet;
        layers.needDark=litGap;
        layers.balance=areaDC;
        layers.publish(model,*primary,model.depthUnit);
        primaryFilled=layers.filled;
        primarySoftened=layers.softened;
        primaryExtended=layers.extended;
        primaryMs+=MonoNowMs()-begin;
    }
    if(filter && !audit) suppress();
    if(filter) floaterMs=MonoNowMs()-exportStart;
    std::vector<GaussianSplat> splats;
    std::vector<float> axes[3];
    if(!PackStudioSplats(model,fixedPool,aniso,rotate,splats,axes)) return fail("无效高斯");
    if (splats.empty() || cancelled.load()) return fail("重建终止");
    SceneMeta meta;
    meta.id=j.scene.substr(j.scene.find_last_of('/')+1);
    meta.name=j.name;
    meta.createdAtMs=std::time(nullptr)*1000LL;
    meta.preset=rotate?"instantgs_rot_cpu":(aniso?"instantgs_aniso_cpu":(pinhole?"instantgs_pinhole_cpu":"instantgs_lite_cpu"));
    if (vkShape && vkTrainComplete) meta.preset=rotate?"instantgs_rot_vk":"instantgs_aniso_vk";
    meta.numInputViews=n; meta.numSplats=int(splats.size());
    for (int i=0;i<3;++i) {
        auto &axis=axes[i]; std::sort(axis.begin(),axis.end());
        meta.boundsMin[i]=axis[axis.size()/20]; meta.boundsMax[i]=axis[axis.size()*19/20];
        meta.centroid[i]=axis[axis.size()/2];
    }
#ifdef _WIN32
    _mkdir(j.scene.c_str());
#else
    mkdir(j.scene.c_str(),0755);
#endif
    std::string ply=j.scene+"/scene.ply",err;
    if(audit) {
        const auto before=j.scene+"/before.ply";
        if(!WriteGaussianPly(before,splats,&meta.plyBytes,err)) return fail(err);
        if(model.degree>1 && !model.writeHigher(before,splats.size())) return fail("SH audit failed");
    }
    if(audit && filter) {
        size_t src=0,dst=0;
        for(size_t i=0;i<drop.size();++i) if(model.gs[i].alpha>=.04f) {
            if(!drop[i]) splats[dst++]=splats[src];
            ++src;
        }
        if(!dst || src!=splats.size()) return fail("Invalid floater mask");
        splats.resize(dst);
        meta.numSplats=int(dst);
        suppress();
    }
    int scaleLimited=0;
    double scaleMs=0;
    if(angular) {
        // Limit only the long axes of near-camera splats. Keep the learned
        // orientation and colour, even if the centre sits just off screen.
        const double t=MonoNowMs();
        scaleLimited=ClampStudioAxes(splats,views);
        scaleMs=MonoNowMs()-t;
    }
    const bool directPly=quickLive && model.degree==3 && !fixedPool && !audit &&
                         j.name.find("_PLYONCE")!=std::string::npos;
    const auto writeStart=MonoNowMs();
    if (directPly) {
        struct Rows { const Trainer* source; size_t cursor; } rows{&model,0};
        auto append=[](void *ctx,float *out) {
            auto& data=*static_cast<Rows*>(ctx);
            return data.source->fillHigher(out,data.cursor);
        };
        const bool handoff=j.name.find("_FIRSTVIEW")!=std::string::npos;
        Rows parallel{&model,0};
        const bool overlap=handoff && j.name.find("_VIEWPACK")!=std::string::npos;
        if(!WriteGaussianPly(ply,splats,&meta.plyBytes,err,&rows,append,handoff,overlap?&parallel:nullptr))
            return fail(err);
    } else {
        if (!WriteGaussianPly(ply,splats,&meta.plyBytes,err)) return fail(err);
        if (model.degree>1 && !model.writeHigher(ply,splats.size())) return fail("SH export failed");
    }
    const double sceneWriteMs=MonoNowMs()-writeStart;
    meta.totalMs=MonoNowMs()-start;
    meta.hostMs=init-start; meta.stageCMs=trained-init; meta.plyMs=MonoNowMs()-exportStart;
    if (!WriteSceneJson(j.scene,meta,input.cameras,err)) return fail(err);
#ifdef IGS_REPLAY
    const double readyMs=MonoNowMs()-j.replayStartMs;
    std::string testMetrics;
    if (!j.testFile.empty() && !ScoreHeldOut(model,j.testFile,testMetrics))
        return fail("Invalid test input or non-finite test output");
#endif
    if (diagnostics && vkTrainer && vkTrainer->IsReady() && vkTrainUsed && !model.gs.empty()) {
        std::vector<IgsGaussGpu> checkG;
        checkG.reserve(model.gs.size());
        for (const auto &g:model.gs) checkG.push_back(model.packGpu(g));
        std::vector<float> outRgba;
        IgsVkTrainer::ForwardStats fstats;
        std::string checkErr;
        const auto &last=plan.back();
        bool checkReady=!streamViews || uploadViews({n/2,last.ia,last.ib},checkErr);
        if (checkReady && vkTrainer->RunForward(checkG,streamViews?0u:uint32_t(n/2),true,model.depthUnit,outRgba,fstats,checkErr)) {
            model.renderForward(views[n/2],true,W,false,false);
            double maxd=0.0, sumd=0.0;
            for (int i=0;i<W*W;++i) {
                const V &c=model.finalRgb[i];
                const double dr=double(c.x)-double(outRgba[4*i+0]);
                const double dg=double(c.y)-double(outRgba[4*i+1]);
                const double db=double(c.z)-double(outRgba[4*i+2]);
                const double e=std::sqrt(dr*dr+dg*dg+db*db);
                if (e>maxd) maxd=e;
                sumd+=e;
            }
            vkFwdMaxDiff=maxd; vkFwdMeanDiff=sumd/double(W*W);
            vkFwdGpuMs=fstats.timings.gpuMs;
            vkFwdTiles=fstats.tiles; vkFwdEntries=fstats.entries; vkFwdMaxTileCount=fstats.maxTileCount;
        }
        Trainer cpuCheck;
        cpuCheck.gs=model.gs;
        cpuCheck.depthUnit=model.depthUnit;
        cpuCheck.shape=model.shape;
        cpuCheck.rotate=model.rotate;
        cpuCheck.rotations=model.rotations;
        cpuCheck.antialias=model.antialias;
        cpuCheck.cut=model.cut;
        // A two-view step makes it possible to check accumulation even after SOLO runs.
        int checkStep=std::max(0,pairSteps-1);
        int ca=plan[checkStep].ia, cb=plan[checkStep].ib;
        float cdecay=decayAt(checkStep);
        const double tc0=MonoNowMs();
        float cpuPairMse=cpuCheck.stepPair(views[ca],views[cb],true,cdecay);
        vkStepCpuMs=MonoNowMs()-tc0;
        IgsVkTrainer::StepDesc one;
        one.viewA=streamViews?1u:uint32_t(ca); one.viewB=streamViews?2u:uint32_t(cb); one.high=true;
        one.decay=cdecay; one.token=uint32_t(pairSteps+1000);
        IgsVkTrainer::Timings stm;
        uint32_t sov=0; std::string serr;
        std::vector<double> smse;
        std::vector<IgsGaussGpu> sout;
        const double tg0=MonoNowMs();
        vkTrainer->SetProfile(true);
        bool sok=checkReady && vkTrainer->RunSegment(checkG,{one},model.depthUnit,stm,sov,smse,sout,serr);
        vkTrainer->SetProfile(false);
        const auto &prof=vkTrainer->ProfileMs();
        if (prof.size()>=27) {
            vkProfClearMs=prof[0]+prof[13]; vkProfProjectMs=prof[1]+prof[14];
            vkProfBinCountMs=prof[2]+prof[15]; vkProfPrefixMs=prof[3]+prof[16];
            vkProfBinFillMs=prof[4]+prof[17]; vkProfSortMs=prof[5]+prof[18];
            vkProfForwardMs=prof[6]+prof[19]; vkProfLossBaseMs=prof[7]+prof[20];
            vkProfSsim1Ms=prof[8]+prof[21]; vkProfSsim2Ms=prof[9]+prof[22];
            vkProfReduceMseMs=prof[10]+prof[23]; vkProfBackwardMs=prof[11]+prof[24];
            vkProfReduceParamsMs=prof[12]+prof[25]; vkProfAdamMs=prof[26];
        }
        vkDbgFinalX=vkTrainer->DebugFinalX(); vkDbgTargetX=vkTrainer->DebugTargetX();
        vkDbgMsePixel=vkTrainer->DebugMsePixel(); vkDbgLossX=vkTrainer->DebugLossX();
        vkDbgViewMse=vkTrainer->DebugViewMse();
        vkDbgTileGrad0=vkTrainer->DebugTileGrad0();
        vkStepGpuMs=MonoNowMs()-tg0;
        if (sok && sout.size()==cpuCheck.gs.size()) {
            const IgsFloat4 *gw=vkTrainer->WorkData();
            const IgsPParamGpu *gpp=vkTrainer->PParamData();
            for (int pi=0;pi<W*W;++pi) {
                const V &cf=cpuCheck.finalRgb[pi];
                double fd=std::sqrt(std::pow(double(cf.x)-gw[pi].x,2.0)+std::pow(double(cf.y)-gw[pi].y,2.0)+std::pow(double(cf.z)-gw[pi].z,2.0));
                if (fd>vkStepFwdMaxDiff) vkStepFwdMaxDiff=fd;
                const V &cl=cpuCheck.lossGrad[pi];
                double ld=std::sqrt(std::pow(double(cl.x)-gw[kTrainMaxN+pi].x,2.0)+std::pow(double(cl.y)-gw[kTrainMaxN+pi].y,2.0)+std::pow(double(cl.z)-gw[kTrainMaxN+pi].z,2.0));
                if (ld>vkStepLossMaxDiff) vkStepLossMaxDiff=ld;
            }
            for (size_t i=0;i<cpuCheck.params.size();++i) {
                const PParam &cp=cpuCheck.params[i];
                const IgsPParamGpu empty{};
                const IgsPParamGpu &gp=gpp[i].flags[1]==one.token ? gpp[i] : empty;
                auto ad=[](double x,double y){return std::abs(x-y);};
                vkStepPPDpMax=std::max({vkStepPPDpMax,ad(cp.dp.x,gp.dp[0]),ad(cp.dp.y,gp.dp[1]),ad(cp.dp.z,gp.dp[2])});
                vkStepPPDcolorMax=std::max({vkStepPPDcolorMax,ad(cp.dcolor.x,gp.dcolor[0]),ad(cp.dcolor.y,gp.dcolor[1]),ad(cp.dcolor.z,gp.dcolor[2])});
                for (int c=0;c<3;++c) vkStepPPDshMax=std::max({vkStepPPDshMax,ad(cp.dsh[c].x,gp.dsh[c][0]),ad(cp.dsh[c].y,gp.dsh[c][1]),ad(cp.dsh[c].z,gp.dsh[c][2])});
                vkStepPPMiscMax=std::max({vkStepPPMiscMax,ad(cp.ds,gp.misc[0]),ad(cp.da,gp.misc[1]),ad(cp.score,gp.misc[2]),ad(cp.maxSigma,gp.misc[3])});
                if (aniso) vkStepPPMiscMax=std::max({vkStepPPMiscMax,ad(cp.dsY,gp.dp[3]),ad(cp.dsZ,gp.dcolor[3])});
                if (rotate && cp.vis) {
                    const auto t=cpuCheck.rotations[cpuCheck.gs[i].slot].torque;
                    vkStepTorqueMax=std::max({vkStepTorqueMax,ad(t.x,gp.dsh[0][3]),ad(t.y,gp.dsh[1][3]),ad(t.z,gp.dsh[2][3])});
                }
            }
            vkStepMseCpu=cpuPairMse;
            if (smse.size()>=2) vkStepMseGpu=.5*(smse[0]+smse[1]);
            double maxParam=0.0, maxMoment=0.0, sumAbs=0.0;
            double paramSq=0, paramRef=0, adamSq=0, adamRef=0;
            size_t cnt=0;
            auto diff=[&](double a,double b,bool param,double &mx) {
                double d=std::abs(a-b);
                if (param) {paramSq+=d*d; paramRef+=a*a;}
                if (d>mx) mx=d;
                sumAbs+=d; ++cnt;
            };
            for (size_t i=0;i<sout.size();++i) {
                IgsGaussGpu c=cpuCheck.packGpu(cpuCheck.gs[i]);
                const IgsGaussGpu &g=sout[i];
                if (aniso) {
                    diff(c.pSigma[3],g.pSigma[3],false,vkStepScaleMax);
                    for (int k=0;k<2;++k) {
                        diff(c.axes[k],g.axes[k],true,vkStepScaleMax);
                        diff(c.axes[k+2],g.axes[k+2],false,maxMoment);
                        adamSq+=std::pow(double(c.axes[k+2])-g.axes[k+2],2);
                        adamRef+=std::pow(double(c.axes[k+2]),2);
                    }
                    maxParam=std::max(maxParam,vkStepScaleMax);
                }
                if (rotate) for (int k=0;k<4;++k) {
                    diff(c.quat[k],g.quat[k],true,vkStepQuatMax);
                    diff(c.quatM[k],g.quatM[k],false,vkStepRotMomentMax);
                    diff(c.quatV[k],g.quatV[k],false,vkStepRotMomentMax);
                    adamSq+=std::pow(double(c.quatM[k])-g.quatM[k],2)+std::pow(double(c.quatV[k])-g.quatV[k],2);
                    adamRef+=std::pow(double(c.quatM[k]),2)+std::pow(double(c.quatV[k]),2);
                    maxParam=std::max(maxParam,vkStepQuatMax);
                    maxMoment=std::max(maxMoment,vkStepRotMomentMax);
                }
                for (int k=0;k<4;++k) { diff(c.pSigma[k],g.pSigma[k],true,maxParam); diff(c.colorAlpha[k],g.colorAlpha[k],true,maxParam); }
                for (int cidx=0;cidx<3;++cidx) for (int k=0;k<3;++k) diff(c.sh[cidx][k],g.sh[cidx][k],true,maxParam);
                for (int k=0;k<18;++k) {
                    double dm=std::abs(double(c.m[k])-double(g.m[k]));
                    double dv=std::abs(double(c.v[k])-double(g.v[k]));
                    adamSq+=dm*dm+dv*dv;
                    adamRef+=double(c.m[k])*c.m[k]+double(c.v[k])*c.v[k];
                    if (dm>maxMoment) { maxMoment=dm; vkStepBadDx=double(i*64+k*2); vkStepBadCpu=c.m[k]; vkStepBadGpu=g.m[k]; }
                    if (dv>maxMoment) { maxMoment=dv; vkStepBadDx=double(i*64+k*2+1); vkStepBadCpu=c.v[k]; vkStepBadGpu=g.v[k]; }
                    diff(c.m[k],g.m[k],false,maxMoment); diff(c.v[k],g.v[k],false,maxMoment);
                }
                for (int k=0;k<2;++k) diff(c.corr[k],g.corr[k],false,maxMoment);
                for (int k=0;k<3;++k) {
                    diff(c.stats0[k],g.stats0[k],false,maxMoment);
                    diff(c.intervalGrad[k],g.intervalGrad[k],false,maxMoment);
                    diff(double(c.flags[k]),double(g.flags[k]),false,maxMoment);
                }
            }
            vkStepMaxParamDiff=maxParam;
            vkStepMaxMomentDiff=maxMoment;
            vkStepMeanAbsDiff=cnt?sumAbs/double(cnt):0.0;
            if (!std::isfinite(sumAbs+paramSq+paramRef+adamSq+adamRef))
                return fail("Non-finite GPU check");
            vkStepParamRelL2=std::sqrt(paramSq/std::max(1e-30,paramRef));
            vkStepAdamRelL2=std::sqrt(adamSq/std::max(1e-30,adamRef));
            vkStepCheckOk=true;
        }
        vkTrainer.reset();
    } else if (vkTrainer && retain && vkTrainComplete && vkTrainer->ResidentCount() &&
               views.size()==40 && angular && rotate && aniso && !fixedPool && clip==6) {
        auto session=std::make_unique<ViewerTraining>();
        session->scene=j.scene;
        session->gpu=std::move(vkTrainer);
        session->base=pairSteps;
        if(!quickLive && pairSteps==600 && j.name.find("_IDLE240")!=std::string::npos)
            session->endStep=240;
        session->adaptive=session->endStep==240 && j.name.find("_IDLEADAPT")!=std::string::npos;
        if(session->endStep==240 && highSide==W && j.name.find("_IDLECOVER")!=std::string::npos) {
            session->cover.enabled=true;
            session->cover.steady=j.name.find("_IDLEHOLD")!=std::string::npos;
            session->cover.feedback=session->cover.steady && j.name.find("_IDLEFIT")!=std::string::npos;
            session->local.enabled=session->cover.feedback && j.name.find("_LOCALSAFE")!=std::string::npos;
            if(session->local.enabled) {
                session->local.keepScale=j.name.find("_AXISHOLD")!=std::string::npos;
                session->local.rest=knob("_RESTED",2);
                if(session->local.rest<0)return fail("Invalid idle stop rule");
                if(j.name.find("_IDLEANCHOR")!=std::string::npos)session->local.trust=2;
                else if(j.name.find("_IDLELOCK")!=std::string::npos)session->local.trust=1;
            }
            session->layers.compensation=.01f*layerGain;
            const int idleSheet=session->local.enabled?knob("_RESTGAP",16):0;
            if(idleSheet<0 || (idleSheet && sheet))return fail("Invalid idle coverage rule");
            session->layers.extent=.01f*(idleSheet?idleSheet:sheet);
            session->cover.measureGap=litGap;
            session->layers.needDark=litGap || idleSheet;
            session->layers.balance=areaDC || idleSheet;
            session->layers.enabled=session->local.enabled && j.name.find("_DEPTHVOTE")!=std::string::npos;
            int cells=0;
            for(size_t i=0;i<session->cover.samples.size();++i) {
                size_t id=5*i+2;
                session->cover.samples[i].camera=GuardCamera(views[id],input,id,cells);
            }
        }
        session->limit=model.liveLimit;
        session->depth=model.depthUnit;
        for(size_t i=0;i<40;++i) session->cameras[i].eye=views[i].eye;
        viewerTraining=std::move(session);
    } else if (vkTrainer) {
        vkTrainer.reset();
    }
    double vkCpuMs=0, vkBuildMs=0, vkUploadMs=0, vkGpuMs=0, vkReadbackMs=0, vkWarmGpuMs=0;
    double vkMaxDiff=0, vkMeanDiff=0;
    uint32_t vkTiles=0, vkEntries=0, vkMaxTileCount=0, vkGaussians=0;
    bool vkProbeOk=false, vkAtomicF32=false;
    uint32_t vkMaxWg=0, vkSharedBytes=0, vkSubgroup=0;
    std::string vkDevice, vkProbeErr;
    if (diagnostics && !cpuProjection && !vkShape) {
        IgsVkForward vkRunner;
        std::string initErr;
        if (vkRunner.Init(initErr)) {
            vkDevice=vkRunner.DeviceName();
            vkAtomicF32=vkRunner.AtomicFloatBuffer();
            vkMaxWg=vkRunner.MaxWorkGroupInvocations();
            vkSharedBytes=vkRunner.MaxSharedMemoryBytes();
            vkSubgroup=vkRunner.SubgroupSize();
            vkProbeOk=model.RunVkForwardProbe(views[n/2],vkRunner,vkCpuMs,vkBuildMs,vkUploadMs,vkGpuMs,
                vkReadbackMs,vkWarmGpuMs,vkMaxDiff,vkMeanDiff,vkTiles,vkEntries,vkMaxTileCount,vkGaussians,vkProbeErr);
        } else {
            vkProbeErr=initErr;
        }
    }
    std::string engineName = vkTrainComplete ? "InstantGS Quality Vulkan" : (vkTrainUsed ? "InstantGS Quality Vulkan+CPU" : "InstantGS Quality CPU");
    std::ostringstream r;
    r<<"{\"ok\":true,\"plyPath\":\""<<JsonEscapeCommon(ply)<<"\",\"camPath\":\""
     <<JsonEscapeCommon(j.scene+"/cameras.json")<<"\",\"sceneDir\":\""<<JsonEscapeCommon(j.scene)
     <<"\",\"engine\":\""<<JsonEscapeCommon(engineName)<<"\",\"gpu\":\""<<JsonEscapeCommon(gpu)
     <<"\",\"numPosedViews\":"<<n<<",\"landmarks\":"<<points.size()<<",\"numSplats\":"<<splats.size()
     <<",\"steps\":"<<step<<",\"viewPasses\":"<<step*(solo?1:2)
     <<",\"gpuMemory\":"<<(compactPair?80:128)
     <<",\"gpuReduce\":"<<(privateGrad?4:unique?1:0)
     <<",\"gpuTile\":"<<tileCut
     <<",\"gpuLowBackward\":"<<uint32_t(lowVariant)
     <<",\"gpuMidBackward\":"<<uint32_t(midVariant)
     <<",\"gpuHighBackward\":"<<hiVariant<<",\"gpuWeave\":"<<int(weave)<<",\"visibilityGate\":"<<gate
     <<",\"transGate\":"<<transGate;
    if(online) {
        r<<R"(,"catchUp":)"<<int(catchUp)<<R"(,"finalRate":)"<<finalRate<<R"(,"visitRate":)"<<visitRate<<R"(,"highVisitRate":)"<<highVisitRate<<R"(,"visitCounts":[)";
        for(int i=0;i<n;++i)r<<(i?",":"")<<budget.visits(i);
        r<<']';
        r<<R"(,"debtGoal":)"<<goal<<R"(,"midTransfers":)"<<midTransfers
         <<R"(,"coverGoal":)"<<cover<<R"(,"highTransfers":)"<<highTransfers;
        if(goal && dumpPairs)r<<R"(,"forecast":[)"<<forecastLog.str()<<']';
        if(requestLock)r<<R"(,"poseLocked":)"<<int(locked)<<R"(,"tailEdits":)"<<(locked?tailEdits:0);
        if(dumpPairs)r<<R"(,"visitPairs":[)"<<visitLog.str()<<']';
    }
    if(primary)r<<R"(,"primaryViews":)"<<primaryCount<<R"(,"primaryFilled":)"<<primaryFilled
                <<R"(,"primaryExtended":)"<<primaryExtended<<R"(,"primarySoftened":)"<<primarySoftened<<R"(,"primaryMs":)"<<primaryMs;
    if(online)r<<R"(,"directPly":)"<<int(directPly)<<R"(,"sceneWriteMs":)"<<sceneWriteMs;
    if(online)r<<R"(,"stream":[)"<<streamLog.str()<<R"(],"beforeFinal":)"<<earlySteps
               <<R"(,"firstSubmit":)"<<int64_t(firstSubmit)<<R"(,"beforeGpuMs":)"<<captureGpu
               <<R"(,"previewGrouped":)"<<previewGrouped<<R"(,"postGrouped":)"<<postGrouped
               <<R"(,"previewPeakMs":)"<<previewPeakMs
               <<R"(,"peakChunkMs":)"<<peakChunk<<R"(,"earlyTicks":[)"<<earlyTimes.str()<<']';
    if(poseGrid)r<<R"(,"poseGrid":true,"growthCurve":)"<<growthCurve
                 <<R"(,"captureIntervalMs":)"<<frameMs;
    if(paceGrowth)r<<R"(,"paceMs":)"<<std::setprecision(10)<<paceMs
                    <<R"(,"captureIntervalMs":)"<<frameMs<<std::setprecision(6)
                    <<R"(,"growthCurve":)"<<growthCurve;
    backwardStats.Write(r);
    replayLog.Write(r);
    adamLog.Write(r);
    r<<",\"oneAdam\":"<<(oneAdam?"true":"false");
    r<<",\"bandAdam\":"<<(bandAdam?"true":"false");
    r
     <<",\"gpuHighSort\":"<<sortVariant<<",\"gpuMidBins\":"<<int(midBins)<<",\"gpuMaskLast\":"<<int(maskLast)<<",\"gpuMidAll\":"<<int(midAll)
     <<",\"gpuHighSlots\":"<<hiSlots
     <<",\"gpuSHPlanes\":"<<(shPlanes?"true":"false")
     <<",\"gpuFourSlots\":"<<(fourSlots?"true":"false")
     <<",\"gpuHighReduce\":"<<(hiReduceFast?"true":"false")
     <<",\"gpuPair\":"<<dualSteps
     <<",\"highSide\":"<<highSide<<",\"imPacked\":"<<(cacheLevel?"true":"false")
     <<",\"imTargetUploads\":"<<targetUploads<<",\"imTargetBytes\":"<<targetBytes
     <<",\"imDepthViews\":"<<depthViews<<",\"imDepthCells\":"<<depthCells
     <<",\"imGuardPasses\":"<<guardPasses<<",\"imAttenuated\":"<<attenuated
     <<",\"imAxisPixels\":"<<axisPixels<<",\"imAxesClamped\":"<<axesClamped
     <<",\"budgetViews\":"<<budgetN<<",\"midTrainViews\":"<<(allMid?n:trainN)
     <<",\"fullTrainViews\":"<<fullN<<SampleReport(trainIds)
     <<",\"imScored\":"<<imScored
     <<",\"imPsnr\":"<<(imScored?std::to_string(imPsnr/imScored):"null")
     <<",\"imSsim\":"<<(imScored?std::to_string(imSsim/imScored):"null")
     <<",\"activeOnly\":"<<(live?"true":"false")<<",\"cutTraining\":"<<(cut?"true":"false")
     <<",\"requestedSteps\":"<<requestedPairs<<",\"plannedSteps\":"<<pairSteps
     <<",\"tailChecks\":"<<tailGains.size()<<",\"tailGainDb\":"<<(tailGains.empty()?0.:tailGains.back())
     <<",\"stopMs\":"<<(timed?stopMs:0.)
     <<",\"earlyStop\":"<<(step<requestedPairs?"true":"false")
     <<",\"peakLive\":"<<peakLive<<",\"fullCapacitySteps\":"<<fullCapacitySteps
     <<",\"densityMode\":"<<model.densityMode<<",\"densityAdded\":"<<model.densityAdded
     <<",\"densityReplaced\":"<<model.densityReplaced<<",\"vkSteps\":"<<vkSteps
     <<",\"vkEllipsoids\":"<<(vkShape?"true":"false")
     <<",\"vkCull\":"<<(cullVk?"true":"false")<<",\"vkScatter\":"<<(fastVk && !portableBackward && !pipelineBackward?"true":"false")
     <<",\"faceViews\":"<<faceViews<<",\"faceMs\":"<<faceMs<<",\"faceErrors\":"<<faceErrors
     <<",\"floatersRemoved\":"<<floatersRemoved<<",\"floaterMs\":"<<floaterMs
     <<",\"scaleLimited\":"<<scaleLimited<<",\"scaleMs\":"<<scaleMs
     <<(feedback?progress.report():"")
     <<",\"lowSteps\":"<<std::min(lowSteps,step)
     <<",\"quarterSteps\":"<<std::min(quarterSteps,step)<<",\"seedScale\":"<<(fine?.57f:1.f)
     <<",\"shStart\":"<<shStart<<",\"shDegree\":"<<model.degree<<",\"pairViews\":"<<(solo?"false":"true")<<",\"densityControl\":"<<(fixedPool?"false":"true")
     <<",\"projection\":\""<<(rotate?"rotated":(aniso?"axis_aligned":(pinhole?"pinhole":"isotropic")))<<"\""
     <<",\"longAxisSplit\":"<<(model.splitAxis?"true":"false")<<",\"liveLimit\":"<<model.liveLimit
     <<",\"lateGrowth\":"<<(model.grow?"true":"false")
     <<",\"compensateTraining\":"<<(model.antialias?"true":"false")
     <<",\"spatialNeighbors\":"<<(spatial?"true":"false")
     <<",\"pcSeeds\":"<<pcCount
     <<",\"seedViews\":"<<anchors<<",\"initialGaussians\":"<<initialGaussians<<",\"rateMultiplier\":"<<rate
     <<",\"vkPipelineBackward\":"<<((pipelineBackward&&!portableBackward)?"true":"false")<<",\"vkSegmentLimit\":"<<segmentLimit
     <<",\"vkPortableBackward\":"<<(portableBackward?"true":"false")<<",\"vkStreamViews\":"<<(streamViews&&!forceCpu?"true":"false")
     <<",\"densifyEvents\":"<<model.densifyEvents<<",\"pruneEvents\":"<<model.pruneEvents
     <<",\"plyBytes\":"<<meta.plyBytes<<",\"chainMs\":"<<meta.stageCMs
     <<",\"evalMs\":"<<evalMs<<",\"totalMs\":"<<meta.totalMs<<",\"preprocMs\":"<<meta.hostMs
     <<",\"firstFullMse\":"<<firstFullMse<<",\"lastFullMse\":"<<lastFullMse
     <<",\"diagnostics\":"<<(diagnostics?"true":"false");
    if (diagnostics) r<<",\"evalMse\":"<<evalMse<<",\"evalPsnr\":"<<evalPsnr;
    else r<<",\"evalMse\":null,\"evalPsnr\":null";
    r
#ifdef IGS_REPLAY
     <<",\"readyMs\":"<<readyMs<<testMetrics
#endif
     <<",\"profProjectMs\":"<<model.profProject<<",\"profForwardMs\":"<<model.profForward
     <<",\"profForwardRestMs\":"<<model.profForwardRest<<",\"profLossMs\":"<<model.profLoss
     <<",\"profBackwardMs\":"<<model.profBackward<<",\"profReduceMs\":"<<model.profReduce
     <<",\"profApplyMs\":"<<model.profApply<<",\"profDensifyMs\":"<<model.profDensify
     <<",\"profProjComputeMs\":"<<model.profProjCompute<<",\"profProjSortMs\":"<<model.profProjSort
     <<",\"profProjBandsMs\":"<<model.profProjBands
     <<",\"vkTrainInitOk\":"<<(vkTrainInitOk?"true":"false")
     <<",\"vkTrainUsed\":"<<(vkTrainUsed?"true":"false")
     <<",\"vkTrainComplete\":"<<(vkTrainComplete?"true":"false")
     <<",\"vkTrainFallback\":"<<(vkTrainFallback?"true":"false")
     <<",\"vkTrainErr\":\""<<JsonEscapeCommon(vkTrainErr)<<"\""
     <<",\"vkTrainDevice\":\""<<JsonEscapeCommon(vkTrainDevice)<<"\""
     <<",\"vkTrainSubgroup\":"<<vkTrainSubgroup
     <<",\"vkTrainSegments\":"<<vkTrainSegments<<",\"vkTrainOverflow\":"<<vkTrainOverflow<<",\"vkDenseTileMax\":"<<vkDenseTileMax
     <<",\"vkTrainInitMs\":"<<vkTrainInitMs
     <<",\"pipelinePrepMs\":"<<pipelinePrepMs<<",\"pipelineReused\":"<<(pipelineReused?"true":"false")
     <<",\"vkTrainSegUploadMs\":"<<vkSegUploadMs<<",\"vkTrainSegRecordMs\":"<<vkSegRecordMs
     <<",\"vkTrainSegGpuMs\":"<<vkSegGpuMs<<",\"vkTrainSegReadbackMs\":"<<vkSegReadbackMs
     <<",\"vkPeakSubmitMs\":"<<peakSubmitMs<<",\"vkPeakStep\":"<<peakSubmitStep
     <<",\"vkPeakPairs\":"<<peakSubmitPairs
     <<",\"vkStepCheckOk\":"<<(vkStepCheckOk?"true":"false")
     <<",\"vkStepScaleMax\":"<<vkStepScaleMax<<",\"vkStepQuatMax\":"<<vkStepQuatMax
     <<",\"vkStepRotMomentMax\":"<<vkStepRotMomentMax<<",\"vkStepTorqueMax\":"<<vkStepTorqueMax
     <<",\"vkStepCpuMs\":"<<vkStepCpuMs<<",\"vkStepGpuMs\":"<<vkStepGpuMs
     <<",\"vkStepMseCpu\":"<<vkStepMseCpu<<",\"vkStepMseGpu\":"<<vkStepMseGpu
     <<",\"vkStepMaxParamDiff\":"<<vkStepMaxParamDiff
     <<",\"vkStepMaxMomentDiff\":"<<vkStepMaxMomentDiff
     <<",\"vkStepMeanAbsDiff\":"<<vkStepMeanAbsDiff
     <<",\"vkStepParamRelL2\":"<<vkStepParamRelL2<<",\"vkStepAdamRelL2\":"<<vkStepAdamRelL2
     <<",\"vkStepFwdMaxDiff\":"<<vkStepFwdMaxDiff<<",\"vkStepLossMaxDiff\":"<<vkStepLossMaxDiff
     <<",\"vkStepPPDpMax\":"<<vkStepPPDpMax<<",\"vkStepPPDcolorMax\":"<<vkStepPPDcolorMax
     <<",\"vkStepPPDshMax\":"<<vkStepPPDshMax<<",\"vkStepPPMiscMax\":"<<vkStepPPMiscMax
     <<",\"vkStepBadDx\":"<<vkStepBadDx<<",\"vkStepBadCpu\":"<<vkStepBadCpu<<",\"vkStepBadGpu\":"<<vkStepBadGpu
     <<",\"vkLastViewMse\":"<<vkLastViewMse
     <<",\"vkDbgFinalX\":"<<vkDbgFinalX<<",\"vkDbgTargetX\":"<<vkDbgTargetX
     <<",\"vkDbgMsePixel\":"<<vkDbgMsePixel<<",\"vkDbgLossX\":"<<vkDbgLossX
     <<",\"vkDbgViewMse\":"<<vkDbgViewMse<<",\"vkDbgTileGrad0\":"<<vkDbgTileGrad0
     <<",\"vkProfClearMs\":"<<vkProfClearMs<<",\"vkProfProjectMs\":"<<vkProfProjectMs
     <<",\"vkProfBinCountMs\":"<<vkProfBinCountMs<<",\"vkProfPrefixMs\":"<<vkProfPrefixMs
     <<",\"vkProfBinFillMs\":"<<vkProfBinFillMs<<",\"vkProfSortMs\":"<<vkProfSortMs
     <<",\"vkProfForwardMs\":"<<vkProfForwardMs<<",\"vkProfLossBaseMs\":"<<vkProfLossBaseMs
     <<",\"vkProfSsim1Ms\":"<<vkProfSsim1Ms<<",\"vkProfSsim2Ms\":"<<vkProfSsim2Ms
     <<",\"vkProfReduceMseMs\":"<<vkProfReduceMseMs<<",\"vkProfBackwardMs\":"<<vkProfBackwardMs
     <<",\"vkProfReduceParamsMs\":"<<vkProfReduceParamsMs<<",\"vkProfAdamMs\":"<<vkProfAdamMs
     <<",\"vkFwdGpuMs\":"<<vkFwdGpuMs
     <<",\"vkFwdMaxDiff\":"<<vkFwdMaxDiff<<",\"vkFwdMeanDiff\":"<<vkFwdMeanDiff
     <<",\"vkFwdTiles\":"<<vkFwdTiles<<",\"vkFwdEntries\":"<<vkFwdEntries
     <<",\"vkFwdMaxTileCount\":"<<vkFwdMaxTileCount
     <<",\"hwThreads\":"<<std::thread::hardware_concurrency()
     <<",\"vkProbeOk\":"<<(vkProbeOk?"true":"false")
     <<",\"vkProbeErr\":\""<<JsonEscapeCommon(vkProbeErr)<<"\""
     <<",\"vkProbeDevice\":\""<<JsonEscapeCommon(vkDevice)<<"\""
     <<",\"vkProbeAtomicF32\":"<<(vkAtomicF32?"true":"false")
     <<",\"vkProbeMaxWg\":"<<vkMaxWg<<",\"vkProbeSharedBytes\":"<<vkSharedBytes<<",\"vkProbeSubgroup\":"<<vkSubgroup
     <<",\"vkProbeCpuMs\":"<<vkCpuMs<<",\"vkProbeBuildMs\":"<<vkBuildMs
     <<",\"vkProbeUploadMs\":"<<vkUploadMs<<",\"vkProbeGpuMs\":"<<vkGpuMs
     <<",\"vkProbeReadbackMs\":"<<vkReadbackMs<<",\"vkProbeWarmGpuMs\":"<<vkWarmGpuMs
     <<",\"vkProbeMaxDiff\":"<<vkMaxDiff<<",\"vkProbeMeanDiff\":"<<vkMeanDiff
     <<",\"vkProbeTiles\":"<<vkTiles<<",\"vkProbeEntries\":"<<vkEntries
     <<",\"vkProbeMaxTileCount\":"<<vkMaxTileCount<<",\"vkProbeGaussians\":"<<vkGaussians
     <<"}";
    if (vkShape) {
        std::string base=r.str();
        if (base.empty() || base.back()!='}') return fail("Invalid metrics");
        base.pop_back();
        r.str(""); r.clear();
        r<<base<<",\"vkSubgroupOps\":"<<vkSubgroupOps<<",\"vkSharedBytes\":"<<vkTrainSharedBytes
          <<",\"vkDescriptorLimit\":"<<vkDescriptorLimit
          <<",\"vkOcc\":"<<(occVk?"true":"false")<<",\"vkSparse\":"<<(sparseVk?"true":"false")
          <<",\"vkResident\":"<<(residentVk?"true":"false")
          <<",\"vkWarpSort\":"<<(warpVk?"true":"false")
          <<",\"vkRankSort\":"<<(rankVk?"true":"false")
          <<",\"vkAdaptiveRank\":"<<(pickVk?"true":"false")
          <<",\"vkPreferDevice\":"<<(localVk?"true":"false")<<",\"vkModelMem\":"<<vkModelMem
          <<",\"vkScratchMem\":"<<vkScratchMem<<",\"vkTargetMem\":"<<vkTargetMem
          <<",\"vkAllocatedBytes\":"<<vkAllocated<<",\"vkShaderFeatures\":"<<vkShaderFeatures
          <<",\"vkPipelines\":"<<vkPipelines<<",\"vkAtom\":"<<(atomVk?"true":"false")
          <<",\"vkMoment\":"<<(momentVk?"true":"false")
          <<",\"vkBank\":"<<(bankVk?"true":"false")
          <<",\"vkRegisterSort\":"<<(regVk?"true":"false")<<",\"vkDuo\":"<<(duoVk?"true":"false")
          <<",\"vkDot\":"<<(dotVk?"true":"false")
          <<",\"vkAffine\":"<<(affineVk?"true":"false")
          <<",\"vkSweep\":"<<sweepVk
          <<",\"vkEyes\":"<<(eyes?"true":"false")
          <<",\"vkWaveUntil\":"<<waveUntil<<",\"vkLane\":"<<laneVk
          <<",\"vkLight\":"<<light
          <<",\"vkJoint\":"<<joint
          <<",\"vkGroupedSH\":"<<(grouped?"true":"false")
          <<",\"vkPool\":"<<pool<<",\"vkLL\":"<<l1<<",\"vkSS\":"<<ss
#ifdef IGS_LEGACY_PROJECTION
          <<",\"vkHotProjection\":false"
#else
          <<",\"vkHotProjection\":true"
#endif
          <<",\"vkSortOrder\":"<<order<<",\"vkStrip\":"<<stripVk<<",\"vkContraction\":"<<contractVk
          <<",\"vkTouched\":"<<(touched?"true":"false")<<",\"vkAreaNorm\":"<<(areaNorm?"true":"false")
          <<",\"vkDssimOne\":"<<(dssimOne?"true":"false")<<",\"vkStretch\":"<<(stretch?"true":"false")
          <<",\"vkRateBits\":"<<rates<<",\"seedBroad\":"<<(broad?"true":"false")
          <<",\"vkOptions\":"<<options<<",\"vkEma\":"<<emaPct<<",\"vkVis\":"<<alphaFloor<<",\"vkEnd\":"<<transCut
          <<",\"morton\":"<<(morton?"true":"false")<<",\"siblings\":"<<(nearby?"true":"false")
          <<",\"vkCool\":"<<(cool?"true":"false")
          <<",\"vkPatchLoss\":"<<(patchVk?"true":"false")
          <<",\"vkAbsRank\":"<<(absRank?"true":"false")<<",\"vkSlowXYZ\":"<<(slowXYZ?"true":"false")
          <<",\"vkSlowRGB\":"<<(slowRGB?"true":"false")<<",\"vkLogit\":"<<(logit?"true":"false")
          <<",\"vkBurst\":"<<(burst?"true":"false")<<",\"seedBudget\":"<<seedBudget
          <<",\"seedStereo\":"<<(stereo?"true":"false")<<",\"seedThin\":"<<(thin?"true":"false")
          <<",\"gridPoints\":"<<gridPoints<<",\"extraSeeds\":"<<extraSeeds
          <<",\"seedFlat\":"<<flat<<",\"seedKeep\":"<<keep<<",\"seedCell\":"<<(cells?"true":"false")
          <<",\"gridCandidates\":"<<gridCandidates
          <<",\"vkRamp\":"<<(ramp?"true":"false")
          <<",\"vkCurve\":"<<curve<<",\"vkSplitStart\":"<<splitStart<<",\"vkSplitEnd\":"<<splitEnd
          <<",\"vkSplitFreq\":"<<freq<<",\"vkPruneCut\":"<<pruneCut
          <<",\"vkPhase\":"<<(phase4?4:phased?2:0)<<",\"vkPhaseStart\":"<<phaseStart
          <<",\"vkPush\":"<<(parallelUpload?"true":"false")<<",\"vkCrop\":"<<croppedViews
          <<",\"vkCropStart\":"<<cropPct<<",\"vkCropEnd\":"<<cropEnd
          <<",\"vkJitter\":"<<(jitter?"true":"false")<<",\"vkSingleCrop\":"<<(singleCrop?"true":"false")
          <<",\"vkTailStep\":"<<fineStart<<",\"vkTailRates\":"<<tailRates
          <<",\"vkRestart\":"<<(wash?"true":"false")<<",\"vkTint\":"<<(refineColor?"true":"false")
          <<",\"vkWings\":"<<(fullSupport?"true":"false")
          <<",\"vkClip\":"<<clip
          <<",\"seedFaint\":"<<(faint?"true":"false")
          <<",\"vkBlockBackward\":"<<(blockVk?"true":"false")
          <<",\"vkCacheMode\":"<<cacheVk
          <<",\"vkFused\":"<<(fuseVk?"true":"false")<<",\"vkTuned\":"<<(tuneVk?"true":"false")
          <<",\"vkMergeAdam\":"<<(mergeVk?"true":"false")<<",\"vkLean\":"<<leanVk
          <<",\"gpuDensity\":"<<(gpuDensity?"true":"false")<<",\"gpuEvents\":"<<gpuEvents
          <<",\"gpuPruned\":"<<gpuPruned<<",\"gpuDensityMs\":"<<gpuDensityMs
          <<",\"stateUploads\":"<<stateUploads<<",\"stateDownloads\":"<<stateDownloads
          <<",\"stateInBytes\":"<<stateInBytes<<",\"stateOutBytes\":"<<stateOutBytes<<",\"vkPhases\":[";
        for (int i=0;i<3;++i) {
            const auto &a=traces[i];
            r<<(i?",":"")<<"{\"side\":"<<(i==2?highSide:(84<<i))<<",\"steps\":"<<a.steps<<",\"meanLive\":"<<a.liveSum/std::max(1,a.steps)
              <<",\"entries\":"<<a.counters[0]<<",\"backwards\":"<<a.counters[1]<<",\"writes\":"<<a.counters[2]
              <<",\"gpuMs\":"<<a.gpu<<",\"samples\":"<<a.samples;
            if(traceVk) {
                r<<",\"privateWrites\":"<<a.hist[6];
                r<<",\"tilesByLength\":[";
                for(int k=0;k<6;++k)r<<(k?",":"")<<a.hist[k];
                r<<"],\"pairStages\":[\"clear\",\"project\",\"count\",\"prefix\",\"fill\",\"sort\",\"forward\","
                    "\"lossBase\",\"loss1\",\"loss2\",\"mse\",\"backward\",\"reduceAndUpdate\",\"adam\"]";
            }
            if(opTimes) {
                r<<",\"operators\":{";
                bool first=true;
                for(const auto& [key,value]:a.operators) {
                    r<<(first?"":",")<<"\""<<key<<"\":{\"calls\":"<<value.calls<<",\"ms\":"<<value.ms<<"}";
                    first=false;
                }
                r<<"}";
            }
            r<<",\"pairMs\":[";
            for (int k=0;k<14;++k) r<<(k?",":"")<<a.parts[k]/std::max(1,a.samples);
            r<<"]}";
        }
        r<<R"(],"vkGrowth":[)";
        for(size_t i=0;i<growth.size();++i) {
            const auto& g=growth[i];
            r<<(i?",":"")<<R"({"step":)"<<g.step<<R"(,"before":)"<<g.before<<R"(,"limit":)"<<g.limit
             <<R"(,"pruned":)"<<g.pruned<<R"(,"replaced":)"<<g.replaced<<R"(,"added":)"<<g.added
             <<R"(,"after":)"<<g.after<<R"(,"ms":)"<<g.ms<<'}';
        }
        r<<']';
#ifdef IGS_ENABLE_MOMENT_NPU
        if(externalMoments) {
            r<<R"(,"momentBridgeMs":)"<<bridgeMs<<R"(,"momentWaitMs":)"<<bridgeWaitMs;
            npu.report(r);
        }
#endif
        r<<'}';
    }
    j.result=r.str();
}
#ifndef IGS_STANDALONE
void Complete(napi_env env,napi_status status,void *ptr) {
    auto *j=static_cast<Job*>(ptr);
    napi_value value;
    if (status!=napi_ok || j->result.empty()) j->result=R"({"ok":false,"error":"优化任务中断"})";
    napi_create_string_utf8(env,j->result.c_str(),NAPI_AUTO_LENGTH,&value);
    // Resolving can synchronously resume the ArkTS continuation. Release
    // this finished job first and never clear a successor's busy flag.
    busy=false;
    napi_resolve_deferred(env,j->deferred,value);
    napi_delete_async_work(env,j->handle);
    delete j;
}
#endif
} // namespace

void Publish(Input data) {
    std::lock_guard<std::mutex> lock(inputMutex);
    pending=std::move(data);
}
void Cancel() { cancelled=true; }

#ifndef IGS_STANDALONE
napi_value ForgetPreview(napi_env env,napi_callback_info) {
    napi_value result;
    napi_get_undefined(env,&result);
    std::lock_guard<std::mutex> lock(inputMutex);
    if(!busy.load()) pending=Input{};
    return result;
}

napi_value WarmBalanced(napi_env env,napi_callback_info info) {
    napi_value result,label,arg;
    napi_get_undefined(env,&result);
    size_t argc=1;
    bool enable=false;
    if(napi_get_cb_info(env,info,&argc,&arg,nullptr,nullptr)!=napi_ok || argc!=1 ||
       napi_get_value_bool(env,arg,&enable)!=napi_ok) return result;
    std::unique_lock<std::mutex> lock(warmMutex);
    if(enable && (warming || warmDevice || busy.load())) return result;
    if(!enable) {
        ++warmGeneration;
        if(!warmDevice) return result;
    }
    auto *task=new WarmTask();
    task->prepare=enable;
    task->generation=warmGeneration;
    if(enable) warming=true;
    else task->release=std::move(warmDevice);
    auto execute=[](napi_env,void *data) {
        auto &t=*static_cast<WarmTask*>(data);
        if(!t.prepare) { t.release.reset(); return; }
        const double start=MonoNowMs();
        auto device=std::make_unique<IgsVkTrainer>();
        std::string err;
        const bool ok=device->PrepareBalanced(err);
        std::lock_guard<std::mutex> guard(warmMutex);
        if(ok && t.generation==warmGeneration) {
            warmDevice=std::move(device);
            warmMs=MonoNowMs()-start;
        }
        warming=false;
    };
    auto complete=[](napi_env e,napi_status status,void *data) {
        auto *t=static_cast<WarmTask*>(data);
        if(status!=napi_ok && t->prepare) {
            std::lock_guard<std::mutex> guard(warmMutex);
            warming=false;
        }
        napi_delete_async_work(e,t->work);
        delete t;
    };
    if(napi_create_string_utf8(env,"StudioWarm",NAPI_AUTO_LENGTH,&label)!=napi_ok ||
       napi_create_async_work(env,nullptr,label,execute,complete,task,&task->work)!=napi_ok ||
       napi_queue_async_work(env,task->work)!=napi_ok) {
        if(enable) warming=false;
        lock.unlock();
        if(task->work) napi_delete_async_work(env,task->work);
        delete task;
    }
    return result;
}

napi_value Start(napi_env env,napi_callback_info info) {
    size_t argc=3;
    napi_value argv[3],promise,label;
    napi_get_cb_info(env,info,&argc,argv,nullptr,nullptr);
    if (argc!=3 || busy.exchange(true)) {
        napi_throw_error(env,nullptr,"Invalid arguments or optimizer busy");
        return nullptr;
    }
    cancelled=false;
    auto *j=new Job();
    auto read=[&](napi_value arg,std::string &s) {
        size_t n=0;
        if (napi_get_value_string_utf8(env,arg,nullptr,0,&n)!=napi_ok || !n || n>4096) return false;
        s.resize(n+1);
        if (napi_get_value_string_utf8(env,arg,s.data(),s.size(),&n)!=napi_ok) return false;
        s.resize(n);
        return true;
    };
    if (!read(argv[0],j->work) || !read(argv[1],j->scene) || !read(argv[2],j->name) ||
        napi_create_promise(env,&j->deferred,&promise)!=napi_ok ||
        napi_create_string_utf8(env,"InstantGS",NAPI_AUTO_LENGTH,&label)!=napi_ok ||
        napi_create_async_work(env,nullptr,label,[](napi_env env,void *p){Execute(env,p);},Complete,j,&j->handle)!=napi_ok ||
        napi_queue_async_work(env,j->handle)!=napi_ok) {
        if (j->handle) napi_delete_async_work(env,j->handle);
        delete j; busy=false;
        napi_throw_error(env,nullptr,"InstantGS startup failed");
        return nullptr;
    }
    return promise;
}
#endif
} // namespace loopgs::igs
