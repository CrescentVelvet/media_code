// Standalone check of the actual online retention pass. Replace the platform
// thread pool with a serial loop, keeping the projection and score unchanged.
#ifdef NDEBUG
#error "Run with assertions enabled"
#endif
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <vector>

constexpr int W=336;
struct V {float x,y,z;};
struct View {
    float fx=1,fy=1,cx=168,cy=168;
    std::vector<V> lo=std::vector<V>(W*W/4,V{.5f,.5f,.5f});
    V camera(V p)const{return p;}
};
struct IgsGaussGpu {
    float pSigma[4]={0,0,1,4},axes[2]={};
    float colorAlpha[4]={.5f,.5f,.5f,.2f};
    uint32_t flags[4]={32};
};
static float Sad(V a,V b) {
    return std::abs(a.x-b.x)+std::abs(a.y-b.y)+std::abs(a.z-b.z);
}
static double MonoNowMs(){return 0;}
template<class Fn> static void TrainFor(int n,Fn f){for(int i=0;i<n;++i)f(i,0);}

#include "../../InstantGS-Studio/app_src/vk_igs/igs_retention.inl"

int main() {
    std::vector<View> views(7);
    std::vector<int> shared={0,1,2,3,4,5};
    std::ostringstream log;
    auto rank=[&](std::vector<IgsGaussGpu> states) {
        auto ranks=RetainLive(states,views,shared,log);
        assert(ranks.size()==states.size());
        for(float s:ranks)assert(std::isfinite(s));
        return ranks[0];
    };
    IgsGaussGpu supported;
    assert(RetainLive({},views,shared,log).empty());
    assert(RetainLive({supported},views,{0},log).empty());
    float stable=rank({supported});
    auto newPoint=supported;
    newPoint.flags[0]=0;
    assert(rank({newPoint})<stable);
    newPoint.flags[0]=900;
    assert(rank({newPoint})==stable);
    assert(rank(std::vector<IgsGaussGpu>(64,supported))<stable);
    auto off=supported;
    off.pSigma[2]=-1;
    assert(rank({off})<stable);
    off.pSigma[2]=1;
    off.pSigma[0]=168;
    assert(rank({off})<stable);
    off.pSigma[0]=-168;
    assert(rank({off})==stable);
    auto bad=supported;
    bad.colorAlpha[1]=0;
    assert(rank({bad})<stable);
    auto small=supported;
    small.pSigma[3]=.1f;
    assert(rank({small})<stable);
    std::vector<IgsGaussGpu> layer(24,supported);
    layer.front()=bad;
    layer.front().pSigma[3]=16.f;
    float onSurface=rank(layer);
    layer.front().pSigma[2]=.35f;
    assert(rank(layer)<onSurface);
    layer.front().pSigma[2]=1.6f;
    assert(rank(layer)==onSurface);
    layer.front()=supported;
    layer.front().pSigma[3]=16.f;
    float consistent=rank(layer);
    layer.front().pSigma[2]=.35f;
    assert(rank(layer)==consistent);
    // Ignore the new camera. One lucky color match is weaker than two.
    int px=84*168+84;
    for(int j=1;j<=5;++j)views[j].lo[px]=V{};
    float one=rank({supported});
    views.back().lo[px]=V{};
    assert(rank({supported})==one);
    views[3].lo[px]=V{.5f,.5f,.5f};
    assert(rank({supported})>one);
    assert(rank({supported})==stable);
    // Equal color/width points at two well-separated depths.
    IgsGaussGpu bg=supported;
    bg.pSigma[2]=3;
    bg.pSigma[3]=12;
    std::vector<IgsGaussGpu> scene(6,bg);
    scene.insert(scene.end(),12,supported);
    auto score=[&](bool layered) {
        return RetainLive(scene,views,shared,log,layered);
    };
    for(auto& v:views)v.lo[px]=V{.5f,.5f,.5f};
    auto old=score(false), split=score(true);
    assert(split.back()>old.back() && split.front()<old.front());
    assert(split.front()>bg.colorAlpha[3]); // retain some shared coverage
    // A front layer without color support cannot occlude the back.
    for(int i=6;i<18;++i)scene[i]=bad;
    auto clear=score(true);
    assert(clear.front()>score(false).front());
    assert(clear.back()<score(false).back());
    // If neither layer agrees, depth alone cannot disqualify the near one.
    for(int i=0;i<6;++i)scene[i].colorAlpha[1]=0;
    assert(score(true).back()==score(false).back());
    for(int i=0;i<6;++i)scene[i]=bg;
    // Restore the occluder in all but one camera, then expose the back
    // in a second one. A blocked view must not cast a color vote.
    for(auto& v:views)v.lo[px]=V{.5f,0,.5f};
    views[0].lo[px]=V{.5f,.5f,.5f};
    auto once=score(true);
    assert(once.front()>split.front() && once.front()<clear.front());
    views[1].lo[px]=V{.5f,.5f,.5f};
    assert(score(true).front()==clear.front());
    // A minority point does not split a surface. Neither does a small
    // gradient, nor a cell where all depths agree.
    for(auto& g:scene)g=supported;
    scene.front()=bg;
    assert(score(true)==score(false));
    for(int i=0;i<6;++i)scene[i].pSigma[2]=1.10f;
    assert(score(true)==score(false));
    for(auto& g:scene)g=supported;
    assert(score(true)==score(false));
    // Deliberately reuse stale cells across changes of size, projection,
    // layer and opacity. Check each score as well as all camera totals.
    LiveVotes cache;
    for(int count:{46504,59435,64000,1025,64000}) {
        scene.resize(count);
        for(int i=0;i<count;++i) {
            auto& g=scene[i];
            g=i%5?bg:supported;
            g.pSigma[0]=float((i*71)%660-330);
            g.pSigma[1]=float((i*53)%660-330);
            if(i%11==0)g.pSigma[2]=-1;
            if(i%7==0)g.colorAlpha[1]=0;
            g.flags[0]=i%30;
        }
        for(bool layered:{true,false,true}) {
            std::ostringstream a,b;
            auto serial=RetainLive(scene,views,shared,a,layered);
            auto cached=RetainLive(scene,views,shared,b,layered,&cache);
            assert(serial==cached && a.str()==b.str());
        }
    }
    std::puts("retention: projection bounds, visibility, color and coverage OK");
}
