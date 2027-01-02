"""Compile and exercise the shipping idle policy with host-only test doubles."""
from pathlib import Path
import subprocess
import tempfile


def main():
    app = Path(__file__).resolve().parents[2] / "InstantGS-Studio/app_src"
    source = (app / "vk_igs/igs_refine.inl").read_text(encoding="utf-8")
    policy = source[source.index("struct IdleProgress"):source.index("struct ViewerTraining")]
    start = source.index("            for(size_t i=0;i<state.size();++i)", source.index("if(cover.feedback"))
    feedback = source[start:source.index("            if(!gpu->RestoreGeometry", start)]
    code = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <vector>
constexpr int W=336;
struct V {
    float x,y,z;
    V operator-(V a) const {return {x-a.x,y-a.y,z-a.z};}
    V operator*(float s) const {return {x*s,y*s,z*s};}
};
struct Gaussian {V p,color; float alpha; int vis;};
struct IgsFloat4 {float x,y,z,w;};
struct IgsVkTrainer {
    struct GuardView {IgsFloat4 right,down,z,eye; float depth[121]{};};
    bool IdleTransmittance(bool,std::array<float,42*42>&,unsigned,std::array<float,42*42>*) const {return false;}
};
""" + policy + r"""
int main() {
    IdleProgress progress;
    for(unsigned i=0;i<80;i++) {
        unsigned a=2*(i%20);
        progress.observe(i,a,a+1,{i<40?.01:.008,.01});
    }
    assert(((progress.rates(0,2)>>14)&63)==19);
    assert(((progress.rates(0,1)>>14)&63)==3);
    IdleCoverage grid;
    for(auto& s:grid.samples) {
        s.camera.right={1,0,0,168}; s.camera.down={0,1,0,168};
        s.camera.z={0,0,1,168}; s.camera.eye={0,0,0,168};
        s.trans.fill(.2f);
    }
    auto point=[](float x,float a){return Gaussian{{x,0,1},{.2f,.3f,.4f},a,10};};
    for(int n=0;n<=8;n++) {
        for(int i=0;i<8;i++)grid.samples[i].ready=i<n;
        auto edge=point(.7f,.042f);
        grid.publish(edge);
        assert(n<3?edge.alpha==0:edge.alpha>.042f);
    }
    auto centre=point(0,.3f);
    grid.publish(centre);
    assert(centre.alpha==.3f);
    for(auto& s:grid.samples)std::fill_n(s.camera.depth,121,2.f);
    auto floating=point(.7f,.25f);
    grid.publish(floating);
    assert(floating.alpha>0 && floating.alpha<.25f);

    struct IdleLocal {enum : unsigned {stopBit=0x80000000u};};
    struct State {float corr[4]{},colorAlpha[4]{}; unsigned flags[4]{};};
    struct Model {std::vector<Gaussian> gs;} model;
    std::vector<State> state(4);
    state[3].flags[3]=IdleLocal::stopBit|4u;
    for(auto &g:state)g.colorAlpha[3]=.1f;
    state[1].corr[2]=state[2].corr[2]=.1f;
    model.gs={point(0,.15f),point(0,.15f),point(0,0),point(0,.15f)};
""" + feedback + r"""
    assert(state[3].colorAlpha[3]==.1f);
    assert(state[0].corr[2]==0 && state[0].colorAlpha[3]==.15f);
    assert(state[1].corr[2]==.15f && state[1].colorAlpha[3]==.15f);
    assert(state[2].corr[2]==.1f && state[2].colorAlpha[3]==.1f);
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp)/"check_idle"
        subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-x", "c++", "-", "-o", binary],
                       input=code, text=True, check=True)
        subprocess.run([binary], check=True)
    print("Idle convergence, visibility, clipping and EMA sentinel passed")


if __name__ == "__main__":
    main()
