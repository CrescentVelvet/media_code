// Experimental mobile optimizer. Isotropic Gaussians, SH0, multiscale RGB loss.
// A band owns its pixels. It accumulates projected derivatives in a private
// list so the backward pass needs no floating-point atomics.
#include "instantgs_mobile.h"
#include "gs_npu_common.h"
#include "gs_renderer.h"
#include "gs_pipeline.h"
#include "gs_ar_capture.h"
#include <atomic>
#include <array>
#include <cstdio>
#include <cstdint>
#include <ctime>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <sys/stat.h>
#include <vulkan/vulkan.h>

namespace loopgs::igs {
namespace {
constexpr int W = Side, Band = 14, Threads = 6;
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
inline float SsimWeight(int d) { return d == 0 ? kSsimEdge : kSsimSide; }

struct Grad { V rgb{}; float u=0,v=0,s=0,a=0; };
struct Projected {
    float u=0,v=0,z=0,invVar=1,scaleFrac=0;
    int x0=0,x1=0,y0=0,y1=0;
    V color{}, basis{};
};
struct Pixel { V rgb{}; float trans=1; };
struct Entry { int id; Grad grad; };
struct PParam {
    V dp{}, dcolor{}, dsh[3]{}, gradDir{};
    float ds=0, da=0, score=0, maxSigma=0;
    int vis=0;
};

// Same front-to-back traversal twice. Given final color C and prefix P,
// dC/da = (T * rgb - (C - P)) / (1 - a), with P taken before the splat.
template<bool Back>
void Raster(const std::vector<Gaussian> &gs, const std::vector<Projected> &proj,
            std::vector<Entry> &items, int band, int width, Pixel *acc,
            const V *finalRgb, const V *lossGrad) {
    const int row=band*Band;
    for (auto &item:items) {
        const auto &p=proj[item.id];
        const auto &g=gs[item.id];
        const V &color=p.color;
        Grad grad;
        for (int y=std::max(row,p.y0); y<std::min(row+Band,p.y1); ++y) {
            float dy=y+.5f-p.v;
            for (int x=p.x0; x<p.x1; ++x) {
                int ii=(y-row)*width+x;
                auto &dst=acc[ii];
                if (dst.trans<.002f) continue;
                float dx=x+.5f-p.u, d2=(dx*dx+dy*dy)*p.invVar;
                if (d2>10.f) continue;
                float kernel=std::exp(-.5f*d2), a=g.alpha*kernel;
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
        if constexpr (Back) item.grad=grad;
    }
}

struct Trainer {
    std::vector<Gaussian> gs;
    std::vector<Projected> proj;
    std::vector<Grad> grads;
    std::vector<PParam> params;
    std::vector<Pixel> fullAcc;
    std::vector<V> finalRgb, lossGrad;
    std::vector<float> muX, muY, dA, dB, dC;
    std::vector<int> order, ids;
    std::vector<Entry> bands[W/Band];
    std::array<int,4096> count{};
    float depthUnit=1;
    int densifyEvents=0, pruneEvents=0;

    void project(const View &view, int width, float f) {
        const int n=int(gs.size());
        proj.assign(n, Projected{});
        ids.clear(); count.fill(0);
        const float fx=view.fx*f, fy=view.fy*f;
        for (int i=0; i<n; ++i) {
            const auto &g=gs[i];
            V c=view.camera(g.p);
            if (c.z<.05f*depthUnit) continue;
            float u=fx*c.x/c.z+view.cx*f, v=fy*c.y/c.z+view.cy*f;
            float s=g.sigma*fx/c.z;
            float var=s*s+.3f, radius=std::min(16.f,3.17f*std::sqrt(var));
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
            proj[i]={u,v,c.z,1.f/var,s*s/var,std::max(0,int(u-radius)),std::min(width,int(u+radius+1)),
                     std::max(0,int(v-radius)),std::min(width,int(v+radius+1)),col,basis};
            ids.push_back(i);
        }
        auto key=[&](int i) { return int(4095.f/(1.f+depthUnit/proj[i].z)); };
        for (int i:ids) ++count[key(i)];
        int total=0;
        for (int &c:count) { int size=c; c=total; total+=size; }
        order.resize(total);
        for (int i:ids) order[count[key(i)]++]=i;
        for (auto &b:bands) b.clear();
        for (int i:order) {
            const auto &p=proj[i];
            for (int b=p.y0/Band; b*Band<p.y1; ++b) bands[b].push_back({i,{}});
        }
    }

    void computeLossGrad(int width, const std::vector<V> &target) {
        const int N=width*width;
        lossGrad.resize(N);
        ParallelForCommon(Threads,width,[&](int y,int) {
            for (int x=0; x<width; ++x) {
                int i=y*width+x;
                V diff=finalRgb[i]-target[i];
                V l1{SignF(diff.x)*.35f,SignF(diff.y)*.35f,SignF(diff.z)*.35f};
                lossGrad[i]=l1+diff*12.f;
            }
        });
        muX.resize(N); muY.resize(N); dA.resize(N); dB.resize(N); dC.resize(N);
        for (int c=0; c<3; ++c) {
            ParallelForCommon(Threads,width,[&](int y,int) {
                for (int x=0; x<width; ++x) {
                    float sx=0,sy=0,sxx=0,syy=0,sxy=0;
                    for (int dy=-1; dy<=1; ++dy) {
                        int yy=std::clamp(y+dy,0,width-1);
                        for (int dx=-1; dx<=1; ++dx) {
                            int xx=std::clamp(x+dx,0,width-1);
                            float w=SsimWeight(dx)*SsimWeight(dy);
                            int j=yy*width+xx;
                            float xv=CompOf(finalRgb[j],c), yv=CompOf(target[j],c);
                            sx+=w*xv; sy+=w*yv; sxx+=w*xv*xv; syy+=w*yv*yv; sxy+=w*xv*yv;
                        }
                    }
                    float vx=std::max(0.f,sxx-sx*sx), vy=std::max(0.f,syy-sy*sy), vxy=sxy-sx*sy;
                    float A=2.f*sx*sy+kSsimC1, B=2.f*vxy+kSsimC2;
                    float C=sx*sx+sy*sy+kSsimC1, D=vx+vy+kSsimC2;
                    float invC=1.f/C, invD=1.f/D;
                    int i=y*width+x;
                    muX[i]=sx; muY[i]=sy;
                    dA[i]=(2.f*sy*C-2.f*sx*A)*invC*invC*B*invD;
                    dB[i]=-A*B*invC*invD*invD;
                    dC[i]=2.f*A*invC*invD;
                }
            });
            ParallelForCommon(Threads,width,[&](int y,int) {
                for (int x=0; x<width; ++x) {
                    int i=y*width+x;
                    float pixX=CompOf(finalRgb[i],c), pixY=CompOf(target[i],c);
                    float gs=0;
                    for (int dy=-1; dy<=1; ++dy) {
                        int yy=std::clamp(y+dy,0,width-1);
                        for (int dx=-1; dx<=1; ++dx) {
                            int xx=std::clamp(x+dx,0,width-1);
                            float w=SsimWeight(dx)*SsimWeight(dy);
                            int j=yy*width+xx;
                            gs+=w*(dA[j]+2.f*dB[j]*(pixX-muX[j])+dC[j]*(pixY-muY[j]));
                        }
                    }
                    AddComp(lossGrad[i],c,-1.3f*gs);
                }
            });
        }
    }

    float renderForward(const View &view, bool high, int width) {
        const int rows=width/Band;
        const float f=high?1.f:.5f;
        project(view,width,f);
        fullAcc.assign(size_t(width)*width, Pixel{});
        ParallelForCommon(Threads,rows,[&](int b,int) {
            Raster<false>(gs,proj,bands[b],b,width,fullAcc.data()+size_t(b)*Band*width,nullptr,nullptr);
        });
        finalRgb.resize(size_t(width)*width);
        ParallelForCommon(Threads,rows,[&](int b,int) {
            int y0=b*Band, y1=std::min(width,y0+Band);
            for (int y=y0; y<y1; ++y) for (int x=0; x<width; ++x) {
                int i=y*width+x; finalRgb[i]=fullAcc[i].rgb;
            }
        });
        const auto &target=high?view.hi:view.lo;
        double err=0;
        for (int i=0; i<width*width; ++i) { V d=finalRgb[i]-target[i]; err+=d.dot(d); }
        return float(err/(3.0*width*width));
    }

    float viewGrads(const View &view, bool high, std::vector<PParam> &out) {
        const int width=high?W:W/2;
        const int rows=width/Band;
        const float f=high?1.f:.5f, fx=view.fx*f, fy=view.fy*f;
        const auto &target=high?view.hi:view.lo;
        float mse=renderForward(view,high,width);
        computeLossGrad(width,target);
        const int n=int(gs.size());
        grads.assign(n,Grad{});
        ParallelForCommon(Threads,rows,[&](int b,int) {
            Pixel acc[W*Band];
            int row=b*Band;
            Raster<true>(gs,proj,bands[b],b,width,acc,finalRgb.data()+size_t(row)*width,lossGrad.data()+size_t(row)*width);
        });
        for (int b=0; b<rows; ++b) for (auto &e:bands[b]) {
            auto &d=grads[e.id]; auto &h=e.grad;
            d.rgb=d.rgb+h.rgb; d.u+=h.u; d.v+=h.v; d.s+=h.s; d.a+=h.a;
        }
        ParallelForCommon(Threads,n,[&](int i,int) {
            const auto &p=proj[i];
            if (p.z<=0.f) return;
            auto &pp=out[i];
            pp.vis+=1;
            pp.maxSigma=std::max(pp.maxSigma,std::sqrt(1.f/p.invVar));
            const auto &d=grads[i];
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
        return mse;
    }

    void applyParams(float decay, int viewsInStep) {
        const int n=int(gs.size());
        const float invViews=1.f/std::max(1,viewsInStep);
        ParallelForCommon(Threads,n,[&](int i,int) {
            auto &g=gs[i]; const auto &p=params[i];
            if (p.vis==0) return;
            g.corr1=.6f*g.corr1+.4f;
            g.corr2=.9985f*g.corr2+.0015f;
            auto update=[&](int k,float v) {
                g.m[k]=.6f*g.m[k]+.4f*v;
                g.v[k]=.9985f*g.v[k]+.0015f*v*v;
                float mh=g.m[k]/std::max(1e-8f,g.corr1);
                float vh=g.v[k]/std::max(1e-8f,g.corr2);
                return decay*mh/(std::sqrt(vh)+1e-8f);
            };
            float dpStep=depthUnit*.00043f;
            g.p.x-=update(0,p.dp.x*invViews)*dpStep;
            g.p.y-=update(1,p.dp.y*invViews)*dpStep;
            g.p.z-=update(2,p.dp.z*invViews)*dpStep;
            auto clip=[](float x){ return std::clamp(x,0.f,1.f); };
            g.color={clip(g.color.x-update(3,p.dcolor.x*invViews)*.010f),
                     clip(g.color.y-update(4,p.dcolor.y*invViews)*.010f),
                     clip(g.color.z-update(5,p.dcolor.z*invViews)*.010f)};
            for (int c=0; c<3; ++c) {
                g.sh[c].x-=update(8+c*3+0,p.dsh[c].x*invViews)*.003f;
                g.sh[c].y-=update(8+c*3+1,p.dsh[c].y*invViews)*.003f;
                g.sh[c].z-=update(8+c*3+2,p.dsh[c].z*invViews)*.003f;
            }
            g.sigma=std::clamp(g.sigma*std::exp(-.017f*update(6,p.ds*invViews)),.00035f*depthUnit,.05f*depthUnit);
            g.alpha=std::clamp(g.alpha-.016f*update(7,p.da*invViews),.005f,.98f);
            g.everVisible=true; g.vis+=p.vis; g.score+=p.score;
            g.intervalVis+=p.vis; g.intervalScore+=p.score;
            g.maxScreenSigma=std::max(g.maxScreenSigma,p.maxSigma);
            g.intervalGrad=g.intervalGrad+p.gradDir;
        });
    }

    float stepPair(const View &a, const View &b, bool high, float decay) {
        params.assign(gs.size(),PParam{});
        float ea=viewGrads(a,high,params);
        float eb=viewGrads(b,high,params);
        applyParams(decay,2);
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
    std::vector<int> sequence(n);
    std::iota(sequence.begin(),sequence.end(),0);
    std::mt19937 rng(9050);
    int cursor=n;
    double firstFullMse=0, lastFullMse=0;
    const int notifyEvery=std::max(1,pairSteps/20);
    for (int step=0; step<pairSteps; ++step) {
        if (cancelled.load()) return fail("已取消");
        if (cursor+2>n) { std::shuffle(sequence.begin(),sequence.end(),rng); cursor=0; }
        int ia=sequence[cursor++], ib=sequence[cursor++];
        bool high=step>=std::max(2,pairSteps/10);
        float decay=1.f-.85f*float(step+1)/std::max(1,pairSteps);
        float pairMse=model.stepPair(views[ia],views[ib],high,decay);
        if (!std::isfinite(pairMse)) return fail("优化数值异常");
        if (high) { if (firstFullMse==0) firstFullMse=pairMse; lastFullMse=pairMse; }
        int stepNo=step+1;
        bool densifyNow=stepNo>=densifyStart && stepNo<=densifyEnd && ((stepNo-densifyStart)%densifyInterval==0);
        bool structureNow=stepNo%structureInterval==0 && stepNo<pairSteps*4/5;
        bool pruneNow=(stepNo%pruneInterval==0 && stepNo>=pruneInterval) || stepNo==pairSteps;
        bool resetNow=stepNo>structureDelay && ((stepNo-structureDelay)%structureInterval==0);
        if (densifyNow || pruneNow || resetNow || structureNow) {
            model.densifyAndPrune(stepNo,pairSteps,densifyNow,pruneNow,resetNow);
        }
        if (step%notifyEvery==0 || step+1==pairSteps) {
            auto label=std::to_string(n)+" 帧 · 质量训练 "+std::to_string(stepNo)+"/"+std::to_string(pairSteps);
            ViewerNotifyTierReady(1,8+86.*(stepNo)/std::max(1,pairSteps),label.c_str());
        }
    }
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
    std::ostringstream r;
    r<<"{\"ok\":true,\"plyPath\":\""<<JsonEscapeCommon(ply)<<"\",\"camPath\":\""
     <<JsonEscapeCommon(j.scene+"/cameras.json")<<"\",\"sceneDir\":\""<<JsonEscapeCommon(j.scene)
     <<"\",\"engine\":\"InstantGS Quality CPU\",\"gpu\":\""<<JsonEscapeCommon(gpu)
     <<"\",\"numPosedViews\":"<<n<<",\"landmarks\":"<<points.size()<<",\"numSplats\":"<<splats.size()
     <<",\"steps\":"<<pairSteps<<",\"viewPasses\":"<<pairSteps*2
     <<",\"shDegree\":1,\"pairViews\":true,\"densityControl\":true"
     <<",\"densifyEvents\":"<<model.densifyEvents<<",\"pruneEvents\":"<<model.pruneEvents
     <<",\"plyBytes\":"<<meta.plyBytes<<",\"chainMs\":"<<meta.stageCMs
     <<",\"evalMs\":"<<evalMs<<",\"totalMs\":"<<(MonoNowMs()-start)<<",\"preprocMs\":"<<meta.hostMs
     <<",\"firstFullMse\":"<<firstFullMse<<",\"lastFullMse\":"<<lastFullMse
     <<",\"evalMse\":"<<evalMse<<",\"evalPsnr\":"<<evalPsnr<<"}";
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
