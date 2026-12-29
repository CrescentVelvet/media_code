// Experimental mobile optimizer. Isotropic Gaussians, SH0, multiscale RGB loss.
// A band owns its pixels. It accumulates projected derivatives in a private
// list so the backward pass needs no floating-point atomics.
#include "instantgs_mobile.h"
#include "gs_npu_common.h"
#include "gs_renderer.h"
#include "gs_pipeline.h"
#include "gs_ar_capture.h"
#include "vk_igs/igs_vk_forward.h"
#include "vk_igs/igs_vk_trainer.h"
#include <atomic>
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
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <sys/stat.h>
#include <vulkan/vulkan.h>

namespace loopgs::igs {
namespace {
constexpr int W = Side, Band = 14, Threads = 8;
std::mutex inputMutex;
Input pending;
std::atomic<bool> cancelled{false}, busy{false};
struct Job {
    std::string work, scene, name, result;
    napi_deferred deferred{};
    napi_async_work handle{};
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
    std::vector<V> hi, lo;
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

struct Gaussian {
    V p, color;
    float sigma, alpha;
    V sh[3]{};                 // SH1: sh[0]=R, sh[1]=G, sh[2]=B (3 coeffs in xyz)
    float m[18]{}, v[18]{};    // xyz, color, sigma, alpha, 9 SH
    float corr1=0, corr2=0;    // Adam bias correction accumulators
    V intervalGrad{};
    float score=0, intervalScore=0, maxScreenSigma=0;
    int vis=0, intervalVis=0;
    bool everVisible=false;
};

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

// Coarse depth from the nearest BA point in the image, then a local
// inverse-depth search with two neighboring cameras. All views train.
void Seed(const std::vector<View> &views, const std::vector<V> &points,
          int index, std::vector<Gaussian> &out) {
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
    constexpr int stride=4;
    out.reserve(W*W/(stride*stride));
    for (int y=2; y<W-1; y+=stride) for (int x=2; x<W-1; x+=stride) {
        float best=1e9f, depth=median;
        for (V s : samples) {
            float d=(x-s.x)*(x-s.x)+(y-s.y)*(y-s.y);
            if (d<best && s.z>median*.2f && s.z<median*4) { best=d; depth=s.z; }
        }
        V ray=ref.ray(x+.5f,y+.5f);
        float cost=1e9f, chosen=depth;
        const int at=y*W+x;
        for (int t=-9; t<=12; ++t) {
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
            int j=index+(k%2 ? (k+1)/2 : -k/2);
            if (j<0 || j>=n || j==left || j==right) continue;
            const auto &other=views[j];
            V p=other.camera(world);
            if (p.z<=.01f) continue;
            float u=other.fx*p.x/p.z+other.cx, v=other.fy*p.y/p.z+other.cy;
            if (u>=0 && u<W && v>=0 && v<W &&
                Sad(ref.hi[at],other.hi[int(v)*W+int(u)])<.24f) ++support;
        }
        if (support==0 || (cost>1.f && support<2)) continue;
        out.push_back({world,ref.hi[at],chosen*1.75f/ref.fx,cost<.45f?.36f:.16f});
    }
}

constexpr float kShC1 = 0.4886025119029199f;
constexpr float kSsimC1 = 0.0001f;
constexpr float kSsimC2 = 0.0009f;
constexpr float kSsimEdge = 0.384397341753f;
constexpr float kSsimSide = 0.307801329123f;
constexpr int kMaxGaussians = 120000;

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

struct Grad { V rgb; float u,v,s,a; };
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
};

// Same front-to-back traversal twice. Given final color C and prefix P,
// dC/da = (T * rgb - (C - P)) / (1 - a), with P taken before the splat.
template<bool Back>
void Raster(const std::vector<Projected> &proj,
            const std::vector<int> &items, Grad *itemGrads, int band, int width, Pixel *acc,
            const V *finalRgb, const V *lossGrad) {
    const int row=band*Band;
    const int yBegin=row, yEnd=row+Band;
    for (size_t itemIdx=0; itemIdx<items.size(); ++itemIdx) {
        const int itemId=items[itemIdx];
        const auto &p=proj[itemId];
        const V &color=p.color;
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
                float32x4_t dx=vaddq_f32(vdupq_n_f32(float(x)+.5f-p.u),lane);
                float32x4_t d2=vmulq_f32(vaddq_f32(vmulq_f32(dx,dx),dy2V),invVarV);
                float32x4_t kernel=FastExpNegHalfVec(d2);
                float32x4_t a=vmulq_f32(alphaV,kernel);
                uint32x4_t mask=vandq_u32(vcgeq_f32(t,threshT),
                    vandq_u32(vcleq_f32(d2,threshD2),vcgeq_f32(a,threshA)));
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
                    gu=vfmaq_f32(gu,vmulq_f32(daa,dx),invVarV);
                    gv=vfmaq_f32(gv,vmulq_f32(daa,vdupq_n_f32(dy)),invVarV);
                    gs=vfmaq_f32(gs,vmulq_f32(daa,d2),scaleFracV);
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
                float dx=x+.5f-p.u, d2=(dx*dx+dy*dy)*p.invVar;
                if (d2>10.f) continue;
                float kernel=FastExpNegHalfScalar(d2), a=p.alpha*kernel;
                if (a<.003f) continue;
                float w=a*dst.trans;
                if constexpr (Back) {
                    V d=lossGrad[ii];
                    grad.rgb=grad.rgb+d*w;
                    float da=d.dot(color*dst.trans-(finalRgb[ii]-dst.rgb))/(1-a);
                    grad.a+=da*kernel;
                    grad.u+=da*a*dx*p.invVar;
                    grad.v+=da*a*dy*p.invVar;
                    grad.s+=da*a*d2*p.scaleFrac;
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
        }
#endif
        if constexpr (Back) itemGrads[itemIdx]=grad;
    }
}

struct Trainer {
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

    void project(const View &view, int width, float f) {
        const int n=int(gs.size());
        for (int i:ids) if (i<int(proj.size())) proj[i].z=0.f;
        ids.clear(); count.fill(0);
        proj.resize(n);
        slots.resize(n);
        double pt0=MonoNowMs();
        const float fx=view.fx*f, fy=view.fy*f;
        for (auto &v:threadIds) v.clear();
        ParallelForCommon(Threads,Threads,[&](int tid,int) {
            const int i0=int((int64_t)n*tid/Threads), i1=int((int64_t)n*(tid+1)/Threads);
            auto &outIds=threadIds[tid];
            for (int i=i0; i<i1; ++i) {
                const auto &g=gs[i];
                V c=view.camera(g.p);
                if (c.z<.05f*depthUnit) continue;
                float u=fx*c.x/c.z+view.cx*f, v=fy*c.y/c.z+view.cy*f;
                float alphaScale=RadiusFactorForAlpha(g.alpha);
                if (alphaScale<=0.f) continue;
                float s=g.sigma*fx/c.z;
                float var=s*s+.3f, radius=std::min(16.f,alphaScale*std::sqrt(var));
                if (!(u>=-radius && u<width+radius && v>=-radius && v<width+radius)) continue;
                V dir=g.p-view.eye;
                float dl=std::sqrt(dir.dot(dir));
                if (dl<1e-8f) dir={0,0,1}; else dir=dir*(1.f/dl);
                V b{-dir.y,dir.z,-dir.x};
                float shR=g.sh[0].x*b.x+g.sh[0].y*b.y+g.sh[0].z*b.z;
                float shG=g.sh[1].x*b.x+g.sh[1].y*b.y+g.sh[1].z*b.z;
                float shB=g.sh[2].x*b.x+g.sh[2].y*b.y+g.sh[2].z*b.z;
                auto clip=[](float x){ return std::clamp(x,0.f,1.f); };
                V col{clip(g.color.x+shR*kShC1),clip(g.color.y+shG*kShC1),clip(g.color.z+shB*kShC1)};
                V basis{b.x*kShC1,b.y*kShC1,b.z*kShC1};
                proj[i]={u,v,c.z,1.f/var,s*s/var,g.alpha,std::max(0,int(u-radius)),std::min(width,int(u+radius+1)),
                         std::max(0,int(v-radius)),std::min(width,int(v+radius+1)),col,basis};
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
        ParallelForCommon(Threads,Threads,[&](int tid,int) {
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
        ParallelForCommon(Threads,Threads,[&](int tid,int) {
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
        ParallelForCommon(Threads,width,[&](int y,int) {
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
        ParallelForCommon(Threads,width,[&](int y,int) {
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
        const float f=high?1.f:.5f;
        double t0=MonoNowMs();
        project(view,width,f);
        if (profile) profProject+=MonoNowMs()-t0;
        double t1=MonoNowMs();
        fullAcc.assign(size_t(width)*width, Pixel{});
        ParallelForCommon(Threads,rows,[&](int b,int) {
            Raster<false>(proj,bands[b],nullptr,b,width,fullAcc.data()+size_t(b)*Band*width,nullptr,nullptr);
        });
        if (profile) profForward+=MonoNowMs()-t1;
        double t2=MonoNowMs();
        finalRgb.resize(size_t(width)*width);
        if (wantLossGrad) lossGrad.resize(size_t(width)*width);
        const auto &target=high?view.hi:view.lo;
        std::array<double,W/Band> bandErr{};
        ParallelForCommon(Threads,rows,[&](int b,int) {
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
        const int width=high?W:W/2;
        const int rows=width/Band;
        const float f=high?1.f:.5f, fx=view.fx*f, fy=view.fy*f;
        const auto &target=high?view.hi:view.lo;
        float mse=renderForward(view,high,width,true,true);
        double tLoss=MonoNowMs();
        computeLossGrad(width,target);
        profLoss+=MonoNowMs()-tLoss;
        double tBack=MonoNowMs();
        const int n=int(gs.size());
        ParallelForCommon(Threads,rows,[&](int b,int) {
            Pixel acc[W*Band];
            int row=b*Band;
            Raster<true>(proj,bands[b],bandGrads.get()+bandOffsets[b],b,width,acc,finalRgb.data()+size_t(row)*width,lossGrad.data()+size_t(row)*width);
        });
        profBackward+=MonoNowMs()-tBack;
        double tReduce=MonoNowMs();
        ParallelForCommon(Threads,n,[&](int i,int) {
            const auto &p=proj[i];
            if (p.z<=0.f) return;
            const BandSlot &sl=slots[i];
            Grad d{};
            for (int k=0;k<sl.n;++k) {
                const Grad &h=bandGrads[bandOffsets[sl.b0+k]+sl.s[k]];
                d.rgb=d.rgb+h.rgb; d.u+=h.u; d.v+=h.v; d.s+=h.s; d.a+=h.a;
            }
            auto &pp=out[i];
            pp.vis+=1;
            pp.maxSigma=std::max(pp.maxSigma,std::sqrt(1.f/p.invVar));
            pp.score+=std::abs(d.u)+std::abs(d.v);
            if (d.a==0.f && d.s==0.f && d.u==0.f && d.v==0.f && d.rgb.dot(d.rgb)==0.f) return;
            float dz=-(d.u*(p.u-view.cx*f)+d.v*(p.v-view.cy*f)+d.s)/p.z;
            V dp=view.right*(d.u*fx/p.z)+view.down*(d.v*fy/p.z)+view.z*dz;
            pp.dp=pp.dp+dp; pp.gradDir=pp.gradDir+dp; pp.ds+=d.s; pp.da+=d.a;
            V dc{d.rgb.x*(p.color.x>1e-4f&&p.color.x<.9999f?1.f:0.f),
                 d.rgb.y*(p.color.y>1e-4f&&p.color.y<.9999f?1.f:0.f),
                 d.rgb.z*(p.color.z>1e-4f&&p.color.z<.9999f?1.f:0.f)};
            pp.dcolor=pp.dcolor+dc;
            for (int c=0; c<3; ++c) pp.dsh[c]=pp.dsh[c]+p.basis*CompOf(dc,c);
        });
        profReduce+=MonoNowMs()-tReduce;
        return mse;
    }

    void applyParams(float decay, int viewsInStep) {
        const int n=int(gs.size());
        const float invViews=1.f/std::max(1,viewsInStep);
        ParallelForCommon(Threads,n,[&](int i,int) {
            auto &g=gs[i]; const auto &p=params[i];
            if (p.vis==0) return;
            float grad[18], upd[18];
            grad[0]=p.dp.x*invViews; grad[1]=p.dp.y*invViews; grad[2]=p.dp.z*invViews;
            grad[3]=p.dcolor.x*invViews; grad[4]=p.dcolor.y*invViews; grad[5]=p.dcolor.z*invViews;
            grad[6]=p.ds*invViews; grad[7]=p.da*invViews;
            for (int c=0; c<3; ++c) {
                grad[8+c*3+0]=p.dsh[c].x*invViews;
                grad[8+c*3+1]=p.dsh[c].y*invViews;
                grad[8+c*3+2]=p.dsh[c].z*invViews;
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
            {
                g.m[16]=.6f*g.m[16]+.4f*grad[16];
                g.v[16]=.9985f*g.v[16]+.0015f*grad[16]*grad[16];
                upd[16]=decay*(g.m[16]*invCorr1)/(std::sqrt(g.v[16]*invCorr2)+1e-8f);
            }
#else
            for (int k=0; k<17; ++k) {
                g.m[k]=.6f*g.m[k]+.4f*grad[k];
                g.v[k]=.9985f*g.v[k]+.0015f*grad[k]*grad[k];
                upd[k]=decay*(g.m[k]*invCorr1)/(std::sqrt(g.v[k]*invCorr2)+1e-8f);
            }
#endif
            float dpStep=depthUnit*.00043f;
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
            g.alpha=std::clamp(g.alpha-.016f*upd[7],.005f,.98f);
            g.everVisible=true; g.vis+=p.vis; g.score+=p.score;
            g.intervalVis+=p.vis; g.intervalScore+=p.score;
            g.maxScreenSigma=std::max(g.maxScreenSigma,p.maxSigma);
            g.intervalGrad=g.intervalGrad+p.gradDir;
        });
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
        params.assign(gs.size(),PParam{});
        float ea=viewGrads(a,high,params);
        float eb=viewGrads(b,high,params);
        double tApply=MonoNowMs();
        applyParams(decay,2);
        profApply+=MonoNowMs()-tApply;
        return .5f*(ea+eb);
    }

    float evalView(const View &view) {
        return renderForward(view,true,W);
    }

    static void ResetChild(Gaussian &h, float sigmaScale, float alphaScale) {
        h.sigma*=sigmaScale;
        h.alpha=std::clamp(h.alpha*alphaScale,.005f,.98f);
        std::fill(h.m,h.m+18,0.f);
        std::fill(h.v,h.v+18,0.f);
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
        std::vector<Gaussian> keep;
        keep.reserve(std::min<size_t>(gs.size(),kMaxGaussians));
        for (const auto &g:gs) {
            if (!std::isfinite(g.p.dot(g.p)+g.color.dot(g.color)+g.sigma+g.alpha)) continue;
            if (afterWarm && !g.everVisible) continue;
            if (g.alpha<pruneAlpha) continue;
            keep.push_back(g);
        }
        gs.swap(keep);
        if (densifyNow && gs.size()<kMaxGaussians) {
            std::vector<std::pair<float,int>> cand;
            cand.reserve(gs.size());
            for (int i=0; i<int(gs.size()); ++i) {
                const auto &g=gs[i];
                if (g.intervalVis<=0 || g.alpha<=.08f || g.sigma<=.0007f*depthUnit) continue;
                cand.push_back({g.intervalScore/std::max(1,g.intervalVis),i});
            }
            int want=std::min<int>({int(gs.size()*.06f),int(kMaxGaussians-gs.size()),4096});
            if (want>0 && !cand.empty()) {
                if (int(cand.size())>want) {
                    std::nth_element(cand.begin(),cand.begin()+want,cand.end(),
                                     [](const auto &a,const auto &b){return a.first>b.first;});
                    cand.resize(want);
                }
                std::vector<Gaussian> added; added.reserve(cand.size());
                for (const auto &ce:cand) {
                    int idx=ce.second; Gaussian &g=gs[idx];
                    V dir=g.intervalGrad; float len2=dir.dot(dir);
                    if (len2<1e-8f) dir={0,1,0}; else dir=dir*(1.f/std::sqrt(len2));
                    if (g.maxScreenSigma<1.6f) {
                        Gaussian child=g; ResetChild(child,1.f,.85f);
                        added.push_back(child);
                    } else {
                        Gaussian a=g,b=g;
                        V off=dir*(g.sigma*.35f);
                        a.p=g.p-off; b.p=g.p+off;
                        ResetChild(a,.78f,.82f); ResetChild(b,.78f,.82f);
                        gs[idx]=a; added.push_back(b);
                    }
                }
                if (gs.size()+added.size()>kMaxGaussians) added.resize(kMaxGaussians-gs.size());
                gs.insert(gs.end(),added.begin(),added.end());
            }
        }
        for (auto &g:gs) {
            g.intervalScore=0.f; g.intervalVis=0; g.intervalGrad={}; g.maxScreenSigma=0.f;
        }
        if (densifyNow) ++densifyEvents;
        if (pruneNow) ++pruneEvents;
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
        if (any && v>=100 && v<=2000) return v;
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

void Execute(napi_env,void *ptr) {
    Job &j=*static_cast<Job*>(ptr);
    auto fail=[&](std::string msg) { j.result="{\"ok\":false,\"error\":\""+JsonEscapeCommon(msg)+"\"}"; };
    double start=MonoNowMs();
    Input input;
    {
        std::lock_guard<std::mutex> lock(inputMutex);
        if (pending.directory!=j.work) return fail("请重新进行 AR 采集，未取得稠密相机");
        input=std::move(pending);
        pending=Input{};
    }
    ArOverlapDrainAndReleaseAllModels();
    ReleaseEarlyStageAPreload();
    int n=int(input.cameras.size());
    if (n<10 || input.landmarks.size()<24)
        return fail("有效相机或三角点不足，请对准纹理清晰的静物平稳移动");
    if (j.name.find("DUMP_INPUT") != std::string::npos) DumpInput(input, j.work);
    std::string gpu=GpuInfo();
    ViewerNotifyTierReady(1,3,"多视角深度初始化");
    std::vector<View> views(n);
    ParallelForCommon(Threads,n,[&](int i,int) { views[i].init(input.cameras[i],input.rgb[i]); });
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
    model.depthUnit=Med(depths);
    constexpr int anchors=8;
    std::array<std::vector<Gaussian>,anchors> seeds;
    ParallelForCommon(Threads,anchors,[&](int a,int) {
        Seed(views,points,a*(n-1)/(anchors-1),seeds[a]);
    });
    for (auto &v:seeds) model.gs.insert(model.gs.end(),v.begin(),v.end());
    if (model.gs.size()<5000) return fail("初始化失败，请增加视角重叠");
    const double init=MonoNowMs();
    const int pairSteps=ParsePairSteps(j.name);
    const int densifyStart=std::max(5,pairSteps/10);
    const int densifyEnd=std::max(densifyStart,pairSteps*3/4);
    const int densifyInterval=std::max(8,pairSteps/25);
    const int structureInterval=std::max(20,pairSteps/5);
    const int structureDelay=std::max(8,pairSteps/20);
    const int pruneInterval=std::max(20,pairSteps/4);
    struct PairPlan { int ia, ib; };
    std::vector<PairPlan> plan(pairSteps);
    {
        std::vector<int> sequence(n);
        std::iota(sequence.begin(),sequence.end(),0);
        std::mt19937 rng(9050);
        int cursor=n;
        for (int step=0; step<pairSteps; ++step) {
            if (cursor+2>n) { std::shuffle(sequence.begin(),sequence.end(),rng); cursor=0; }
            plan[step]={sequence[cursor++],sequence[cursor++]};
        }
    }
    auto densifyAt=[&](int stepNo) {
        return stepNo>=densifyStart && stepNo<=densifyEnd && ((stepNo-densifyStart)%densifyInterval==0);
    };
    auto structureAt=[&](int stepNo) {
        return stepNo%structureInterval==0 && stepNo<pairSteps*4/5;
    };
    auto pruneAt=[&](int stepNo) {
        return (stepNo%pruneInterval==0 && stepNo>=pruneInterval) || stepNo==pairSteps;
    };
    auto resetAt=[&](int stepNo) {
        return stepNo>structureDelay && ((stepNo-structureDelay)%structureInterval==0);
    };
    auto notifyStep=[&](int stepNo) {
        auto label=std::to_string(n)+" 帧 · 质量训练 "+std::to_string(stepNo)+"/"+std::to_string(pairSteps);
        ViewerNotifyTierReady(1,8+86.*(stepNo)/std::max(1,pairSteps),label.c_str());
    };
    const int notifyEvery=std::max(1,pairSteps/20);
    const bool forceCpu=j.name.find("CPU_FORCE")!=std::string::npos;
    bool vkTrainInitOk=false, vkTrainUsed=false, vkTrainFallback=false, vkTrainComplete=false;
    std::string vkTrainDevice, vkTrainErr;
    uint32_t vkTrainSubgroup=0, vkTrainSegments=0, vkTrainOverflow=0;
    double vkTrainInitMs=0, vkSegUploadMs=0, vkSegRecordMs=0, vkSegGpuMs=0, vkSegReadbackMs=0;
    double vkLastViewMse=0, vkDbgFinalX=0, vkDbgTargetX=0, vkDbgMsePixel=0, vkDbgLossX=0, vkDbgViewMse=0, vkDbgTileGrad0=0;
    double vkProfClearMs=0, vkProfProjectMs=0, vkProfBinCountMs=0, vkProfPrefixMs=0, vkProfBinFillMs=0;
    double vkProfSortMs=0, vkProfForwardMs=0, vkProfLossBaseMs=0, vkProfSsim1Ms=0, vkProfSsim2Ms=0;
    double vkProfReduceMseMs=0, vkProfBackwardMs=0, vkProfReduceParamsMs=0, vkProfAdamMs=0;
    double vkStepCpuMs=0, vkStepGpuMs=0, vkStepMseCpu=0, vkStepMseGpu=0;
    double vkStepMaxParamDiff=0, vkStepMaxMomentDiff=0, vkStepMeanAbsDiff=0;
    double vkStepFwdMaxDiff=0, vkStepLossMaxDiff=0, vkStepPPDpMax=0, vkStepPPDcolorMax=0;
    double vkStepPPDshMax=0, vkStepPPMiscMax=0, vkStepBadDx=0, vkStepBadCpu=0, vkStepBadGpu=0;
    bool vkStepCheckOk=false;
    double vkFwdGpuMs=0, vkFwdMaxDiff=0, vkFwdMeanDiff=0;
    uint32_t vkFwdTiles=0, vkFwdEntries=0, vkFwdMaxTileCount=0;
    std::unique_ptr<IgsVkTrainer> vkTrainer;
    if (!forceCpu) {
        const double tv0=MonoNowMs();
        vkTrainer=std::make_unique<IgsVkTrainer>();
        if (vkTrainer->Init(vkTrainErr)) {
            vkTrainDevice=vkTrainer->DeviceName();
            vkTrainSubgroup=vkTrainer->SubgroupSize();
            std::vector<IgsTrainViewGpu> tviews(n);
            for (int i=0;i<n;++i) {
                IgsTrainViewGpu &t=tviews[i];
                t.right[0]=views[i].right.x; t.right[1]=views[i].right.y; t.right[2]=views[i].right.z;
                t.down[0]=views[i].down.x; t.down[1]=views[i].down.y; t.down[2]=views[i].down.z;
                t.zdir[0]=views[i].z.x; t.zdir[1]=views[i].z.y; t.zdir[2]=views[i].z.z;
                t.eye[0]=views[i].eye.x; t.eye[1]=views[i].eye.y; t.eye[2]=views[i].eye.z;
                t.intr[0]=views[i].fx; t.intr[1]=views[i].fy; t.intr[2]=views[i].cx; t.intr[3]=views[i].cy;
            }
            std::vector<IgsFloat4> hi(size_t(n)*kTrainMaxN), lo(size_t(n)*kTrainLowN);
            for (int i=0;i<n;++i) {
                for (int k=0;k<W*W;++k) {
                    hi[size_t(i)*kTrainMaxN+k]={views[i].hi[k].x,views[i].hi[k].y,views[i].hi[k].z,0.f};
                }
                for (int k=0;k<(W/2)*(W/2);++k) {
                    lo[size_t(i)*kTrainLowN+k]={views[i].lo[k].x,views[i].lo[k].y,views[i].lo[k].z,0.f};
                }
            }
            std::string upErr;
            if (vkTrainer->UploadScene(tviews,hi,lo,upErr)) vkTrainInitOk=true;
            else { vkTrainErr=upErr; vkTrainer.reset(); }
        } else {
            vkTrainer.reset();
        }
        vkTrainInitMs=MonoNowMs()-tv0;
    } else {
        vkTrainErr="CPU_FORCE";
    }
    double firstFullMse=0, lastFullMse=0;
    int step=0;
    while (step<pairSteps) {
        if (cancelled.load()) return fail("已取消");
        if (vkTrainer && vkTrainInitOk) {
            int segEnd=step;
            for (; segEnd<pairSteps; ++segEnd) {
                int sn=segEnd+1;
                if (segEnd-step+1>=2 || densifyAt(sn) || structureAt(sn) || pruneAt(sn) || resetAt(sn) || segEnd+1==pairSteps) break;
            }
            std::vector<IgsGaussGpu> inG, outG;
            inG.reserve(model.gs.size());
            for (const auto &g:model.gs) inG.push_back(ToGpu(g));
            std::vector<IgsVkTrainer::StepDesc> seg;
            seg.reserve(segEnd-step+1);
            for (int k=step;k<=segEnd;++k) {
                IgsVkTrainer::StepDesc d;
                d.viewA=uint32_t(plan[k].ia); d.viewB=uint32_t(plan[k].ib);
                d.token=uint32_t(k+1);
                d.high=k>=std::max(2,pairSteps/10);
                d.decay=1.f-.85f*float(k+1)/std::max(1,pairSteps);
                seg.push_back(d);
            }
            IgsVkTrainer::Timings tm;
            uint32_t ov=0; std::string segErr;
            std::vector<double> vmse;
            bool ok=vkTrainer->RunSegment(inG,seg,model.depthUnit,tm,ov,vmse,outG,segErr);
            vkSegUploadMs+=tm.uploadMs; vkSegRecordMs+=tm.recordMs;
            vkSegGpuMs+=tm.gpuMs; vkSegReadbackMs+=tm.readbackMs;
            vkTrainOverflow=ov;
            if (!vmse.empty()) vkLastViewMse=vmse.back();
            ++vkTrainSegments;
            if (ok && outG.size()==inG.size()) {
                vkTrainUsed=true;
                for (int k=step;k<=segEnd;++k) {
                    int j=k-step;
                    double pairMse=0.5*(vmse[size_t(2*j)]+vmse[size_t(2*j+1)]);
                    if (!std::isfinite(pairMse)) return fail("优化数值异常");
                    bool high=k>=std::max(2,pairSteps/10);
                    if (high) { if (firstFullMse==0) firstFullMse=pairMse; lastFullMse=pairMse; }
                }
                model.gs.resize(outG.size());
                for (size_t i=0;i<outG.size();++i) model.gs[i]=FromGpu(outG[i]);
                int sn=segEnd+1;
                bool d=densifyAt(sn), s=structureAt(sn), p=pruneAt(sn), r=resetAt(sn);
                if (d || p || r || s) {
                    double tDens=MonoNowMs();
                    model.densifyAndPrune(sn,pairSteps,d,p,r);
                    model.profDensify+=MonoNowMs()-tDens;
                }
                for (int k=step;k<=segEnd;++k) {
                    if (k%notifyEvery==0 || k+1==pairSteps) notifyStep(k+1);
                }
                step=segEnd+1;
                continue;
            }
            vkTrainErr=segErr;
            vkTrainFallback=true;
            vkTrainer.reset();
        }
        int ia=plan[step].ia, ib=plan[step].ib;
        bool high=step>=std::max(2,pairSteps/10);
        float decay=1.f-.85f*float(step+1)/std::max(1,pairSteps);
        float pairMse=model.stepPair(views[ia],views[ib],high,decay);
        if (!std::isfinite(pairMse)) return fail("优化数值异常");
        if (high) { if (firstFullMse==0) firstFullMse=pairMse; lastFullMse=pairMse; }
        int stepNo=step+1;
        bool d=densifyAt(stepNo), s=structureAt(stepNo), p=pruneAt(stepNo), r=resetAt(stepNo);
        if (d || p || r || s) {
            double tDens=MonoNowMs();
            model.densifyAndPrune(stepNo,pairSteps,d,p,r);
            model.profDensify+=MonoNowMs()-tDens;
        }
        if (step%notifyEvery==0 || step+1==pairSteps) notifyStep(stepNo);
        ++step;
    }
    vkTrainComplete=vkTrainInitOk && vkTrainUsed && !vkTrainFallback && vkTrainErr.empty();
    if (vkTrainer) vkTrainSegments=vkTrainer->SegmentCount();
    const double trained=MonoNowMs();
    ViewerNotifyTierReady(1,95,"输入视角重放评估");
    const double evalStart=MonoNowMs();
    double evalSum=0;
    for (int i=0;i<n;++i) evalSum+=model.evalView(views[i]);
    const double evalMs=MonoNowMs()-evalStart;
    const double evalMse=evalSum/std::max(1,n);
    const double evalPsnr=evalMse>1e-12? -10.0*std::log10(evalMse):99.0;
    ViewerNotifyTierReady(1,96,"写入高斯场景");
    const double exportStart=MonoNowMs();
    std::vector<GaussianSplat> splats;
    std::vector<float> axes[3];
    for (auto &g:model.gs) {
        if (g.alpha<.04f) continue;
        if (!std::isfinite(g.p.dot(g.p)+g.color.dot(g.color)+g.sigma+g.alpha)) return fail("无效高斯");
        GaussianSplat s;
        s.x=g.p.x; s.y=g.p.y; s.z=g.p.z;
        axes[0].push_back(s.x); axes[1].push_back(s.y); axes[2].push_back(s.z);
        std::fill_n(s.log_scale,3,std::log(g.sigma));
        s.opacity_logit=std::log(g.alpha/(1-g.alpha));
        V dc=(g.color-V{.5f,.5f,.5f})*3.5449077f;
        s.f_dc[0]=dc.x; s.f_dc[1]=dc.y; s.f_dc[2]=dc.z;
        s.f_rest[0]=g.sh[0].x; s.f_rest[1]=g.sh[0].y; s.f_rest[2]=g.sh[0].z;
        s.f_rest[3]=g.sh[1].x; s.f_rest[4]=g.sh[1].y; s.f_rest[5]=g.sh[1].z;
        s.f_rest[6]=g.sh[2].x; s.f_rest[7]=g.sh[2].y; s.f_rest[8]=g.sh[2].z;
        splats.push_back(s);
    }
    if (splats.empty() || cancelled.load()) return fail("重建终止");
    SceneMeta meta;
    meta.id=j.scene.substr(j.scene.find_last_of('/')+1);
    meta.name=j.name;
    meta.createdAtMs=std::time(nullptr)*1000LL;
    meta.preset="instantgs_lite_cpu";
    meta.numInputViews=n; meta.numSplats=int(splats.size());
    for (int i=0;i<3;++i) {
        auto &axis=axes[i]; std::sort(axis.begin(),axis.end());
        meta.boundsMin[i]=axis[axis.size()/20]; meta.boundsMax[i]=axis[axis.size()*19/20];
        meta.centroid[i]=axis[axis.size()/2];
    }
    mkdir(j.scene.c_str(),0755);
    std::string ply=j.scene+"/scene.ply",err;
    if (!WriteGaussianPly(ply,splats,&meta.plyBytes,err)) return fail(err);
    meta.totalMs=MonoNowMs()-start;
    meta.hostMs=init-start; meta.stageCMs=trained-init; meta.plyMs=MonoNowMs()-exportStart;
    if (!WriteSceneJson(j.scene,meta,input.cameras,err)) return fail(err);
    if (vkTrainer && vkTrainer->IsReady() && vkTrainUsed && !model.gs.empty()) {
        std::vector<IgsGaussGpu> checkG;
        checkG.reserve(model.gs.size());
        for (const auto &g:model.gs) checkG.push_back(ToGpu(g));
        std::vector<float> outRgba;
        IgsVkTrainer::ForwardStats fstats;
        std::string checkErr;
        if (vkTrainer->RunForward(checkG,uint32_t(n/2),true,model.depthUnit,outRgba,fstats,checkErr)) {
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
        int checkStep=std::max(0,pairSteps-1);
        int ca=plan[checkStep].ia, cb=plan[checkStep].ib;
        float cdecay=1.f-.85f*float(checkStep+1)/std::max(1,pairSteps);
        const double tc0=MonoNowMs();
        float cpuPairMse=cpuCheck.stepPair(views[ca],views[cb],true,cdecay);
        vkStepCpuMs=MonoNowMs()-tc0;
        IgsVkTrainer::StepDesc one;
        one.viewA=uint32_t(ca); one.viewB=uint32_t(cb); one.high=true;
        one.decay=cdecay; one.token=uint32_t(pairSteps+1000);
        IgsVkTrainer::Timings stm;
        uint32_t sov=0; std::string serr;
        std::vector<double> smse;
        std::vector<IgsGaussGpu> sout;
        const double tg0=MonoNowMs();
        vkTrainer->SetProfile(true);
        bool sok=vkTrainer->RunSegment(checkG,{one},model.depthUnit,stm,sov,smse,sout,serr);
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
                const IgsPParamGpu &gp=gpp[i];
                auto ad=[](double x,double y){return std::abs(x-y);};
                vkStepPPDpMax=std::max({vkStepPPDpMax,ad(cp.dp.x,gp.dp[0]),ad(cp.dp.y,gp.dp[1]),ad(cp.dp.z,gp.dp[2])});
                vkStepPPDcolorMax=std::max({vkStepPPDcolorMax,ad(cp.dcolor.x,gp.dcolor[0]),ad(cp.dcolor.y,gp.dcolor[1]),ad(cp.dcolor.z,gp.dcolor[2])});
                for (int c=0;c<3;++c) vkStepPPDshMax=std::max({vkStepPPDshMax,ad(cp.dsh[c].x,gp.dsh[c][0]),ad(cp.dsh[c].y,gp.dsh[c][1]),ad(cp.dsh[c].z,gp.dsh[c][2])});
                vkStepPPMiscMax=std::max({vkStepPPMiscMax,ad(cp.ds,gp.misc[0]),ad(cp.da,gp.misc[1]),ad(cp.score,gp.misc[2]),ad(cp.maxSigma,gp.misc[3])});
            }
            vkStepMseCpu=cpuPairMse;
            if (smse.size()>=2) vkStepMseGpu=.5*(smse[0]+smse[1]);
            double maxParam=0.0, maxMoment=0.0, sumAbs=0.0;
            size_t cnt=0;
            auto diff=[&](double a,double b,bool param,double &mx) {
                double d=std::abs(a-b);
                if (d>mx) mx=d;
                sumAbs+=d; ++cnt;
            };
            for (size_t i=0;i<sout.size();++i) {
                IgsGaussGpu c=ToGpu(cpuCheck.gs[i]);
                const IgsGaussGpu &g=sout[i];
                for (int k=0;k<4;++k) { diff(c.pSigma[k],g.pSigma[k],true,maxParam); diff(c.colorAlpha[k],g.colorAlpha[k],true,maxParam); }
                for (int cidx=0;cidx<3;++cidx) for (int k=0;k<3;++k) diff(c.sh[cidx][k],g.sh[cidx][k],true,maxParam);
                for (int k=0;k<18;++k) {
                    double dm=std::abs(double(c.m[k])-double(g.m[k]));
                    double dv=std::abs(double(c.v[k])-double(g.v[k]));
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
            vkStepCheckOk=true;
        }
        vkTrainer.reset();
    } else if (vkTrainer) {
        vkTrainer.reset();
    }
    double vkCpuMs=0, vkBuildMs=0, vkUploadMs=0, vkGpuMs=0, vkReadbackMs=0, vkWarmGpuMs=0;
    double vkMaxDiff=0, vkMeanDiff=0;
    uint32_t vkTiles=0, vkEntries=0, vkMaxTileCount=0, vkGaussians=0;
    bool vkProbeOk=false, vkAtomicF32=false;
    uint32_t vkMaxWg=0, vkSharedBytes=0, vkSubgroup=0;
    std::string vkDevice, vkProbeErr;
    {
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
     <<",\"steps\":"<<pairSteps<<",\"viewPasses\":"<<pairSteps*2
     <<",\"shDegree\":1,\"pairViews\":true,\"densityControl\":true"
     <<",\"densifyEvents\":"<<model.densifyEvents<<",\"pruneEvents\":"<<model.pruneEvents
     <<",\"plyBytes\":"<<meta.plyBytes<<",\"chainMs\":"<<meta.stageCMs
     <<",\"evalMs\":"<<evalMs<<",\"totalMs\":"<<meta.totalMs<<",\"preprocMs\":"<<meta.hostMs
     <<",\"firstFullMse\":"<<firstFullMse<<",\"lastFullMse\":"<<lastFullMse
     <<",\"evalMse\":"<<evalMse<<",\"evalPsnr\":"<<evalPsnr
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
     <<",\"vkTrainSegments\":"<<vkTrainSegments<<",\"vkTrainOverflow\":"<<vkTrainOverflow
     <<",\"vkTrainInitMs\":"<<vkTrainInitMs
     <<",\"vkTrainSegUploadMs\":"<<vkSegUploadMs<<",\"vkTrainSegRecordMs\":"<<vkSegRecordMs
     <<",\"vkTrainSegGpuMs\":"<<vkSegGpuMs<<",\"vkTrainSegReadbackMs\":"<<vkSegReadbackMs
     <<",\"vkStepCheckOk\":"<<(vkStepCheckOk?"true":"false")
     <<",\"vkStepCpuMs\":"<<vkStepCpuMs<<",\"vkStepGpuMs\":"<<vkStepGpuMs
     <<",\"vkStepMseCpu\":"<<vkStepMseCpu<<",\"vkStepMseGpu\":"<<vkStepMseGpu
     <<",\"vkStepMaxParamDiff\":"<<vkStepMaxParamDiff
     <<",\"vkStepMaxMomentDiff\":"<<vkStepMaxMomentDiff
     <<",\"vkStepMeanAbsDiff\":"<<vkStepMeanAbsDiff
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
    j.result=r.str();
}
void Complete(napi_env env,napi_status status,void *ptr) {
    auto *j=static_cast<Job*>(ptr);
    napi_value value;
    if (status!=napi_ok || j->result.empty()) j->result=R"({"ok":false,"error":"优化任务中断"})";
    napi_create_string_utf8(env,j->result.c_str(),NAPI_AUTO_LENGTH,&value);
    napi_resolve_deferred(env,j->deferred,value);
    napi_delete_async_work(env,j->handle);
    delete j;
    busy=false;
}
} // namespace

void Publish(Input data) {
    std::lock_guard<std::mutex> lock(inputMutex);
    pending=std::move(data);
}
void Cancel() { cancelled=true; }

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
        napi_create_async_work(env,nullptr,label,Execute,Complete,j,&j->handle)!=napi_ok ||
        napi_queue_async_work(env,j->handle)!=napi_ok) {
        if (j->handle) napi_delete_async_work(env,j->handle);
        delete j; busy=false;
        napi_throw_error(env,nullptr,"InstantGS startup failed");
        return nullptr;
    }
    return promise;
}
} // namespace loopgs::igs
