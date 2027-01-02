"""Exercise shipping patch voting, pruned-ID alignment and export on the host."""
from pathlib import Path
import subprocess
import tempfile


def main():
    app = Path(__file__).resolve().parents[2] / "InstantGS-Studio/app_src/vk_igs"
    native = (app / 'igs_refine.inl').read_text(encoding="utf-8")
    trainer = (app / 'igs_vk_trainer.h').read_text(encoding="utf-8")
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
    V operator+(V a) const {return {x+a.x,y+a.y,z+a.z};}
    V operator*(float s) const {return {x*s,y*s,z*s};}
    V operator-(V a) const {return {x-a.x,y-a.y,z-a.z};}
};
struct Orientation {float w; V xyz;};
struct Gaussian {V p,color,sh[3]; float sigma,sigmaY,sigmaZ,alpha;};
struct IgsFloat4 {float x,y,z,w;};
struct IgsGaussGpu {uint32_t flags[4];};
struct Trainer {
    struct Rotation {Orientation q;};
    struct Extra {V coeff[12];};
    std::vector<Gaussian> gs;
    std::vector<Rotation> rotations;
    std::vector<Extra> extra;
    Trainer(int n):gs(n),rotations(n),extra(n){}
};
template<class F> void TrainFor(int n,F task){for(int i=0;i<n;++i)task(i,0);}
struct IgsVkTrainer {
    struct GuardView {IgsFloat4 right,down,z,eye;};
    bool ready_=true,dual_=true;
    unsigned packed_width_=W,high_side_=W,n_views_=2;
    enum { B_WORK, B_TARGET };
    struct Buf {const void *mapped;};
    Buf bufs_[2]{},second_[2]{};
""" + trainer[trainer.index('    bool IdleTransmittance'):trainer.index('    // For validation after a completed segment.')] + r"""
};
struct Coverage {
    struct Sample {IgsVkTrainer::GuardView camera; bool ready; std::array<float,42*42> trans,deficit;};
    std::array<Sample,8> samples{};
};
""" + native[native.index('struct IdleLocal'):native.index('// Every 20 idle steps')] + r"""
int main() {
    IgsVkTrainer gpu;
    std::vector<IgsFloat4> target(W*W*2),work(W*W);
    gpu.bufs_[1].mapped=target.data();
    gpu.second_[0].mapped=work.data();
    target[W*W+8]={1,1,1,0};
    std::array<float,42*42> cells;
    assert(!gpu.IdlePatchError(2,true,cells));
    assert(gpu.IdlePatchError(1,true,cells) && cells[1]==1.f/64 && cells[0]==0);
    work[337].w=.8f;
    target[W*W+337]={.2f,.4f,.6f,0};
    std::array<float,42*42> diff;
    assert(gpu.IdleTransmittance(true,cells,1,&diff));
    assert(std::abs(cells[0]-.05f)<1e-6f && std::abs(diff[0]-.025f)<1e-6f);
    std::array<float,42*42> fused;
    assert(gpu.IdlePatchError(1,true,cells,&fused) && fused==diff);
    assert(!gpu.IdleTransmittance(true,cells,2,&diff));
    target[W*W+8].x=NAN;
    assert(!gpu.IdlePatchError(1,true,cells));
    Coverage cover;
    IdleLocal local;
    local.enabled=true;
    for(auto &s:cover.samples) {
        s.camera={{168,0,0,1},{0,168,0,1},{0,0,1,168},{0,0,0,168}};
        s.ready=true;
    }
    for(auto& e:local.patches) {
        e.ready=true;
        e.anchor.fill(.0003f);
        e.current.fill(.0001f);
    }
    assert(!local.settled(cover,{0,0,1}));
    for(int i=0;i<4;++i)local.patches[i].current.fill(.0004f);
    assert(local.settled(cover,{0,0,1}));
    assert(!local.settled(cover,{0,0,-1}) && !local.settled(cover,{1,0,1}));
    cover.samples[0].trans.fill(.5f);
    assert(!local.settled(cover,{0,0,1}));
    cover.samples[0].trans.fill(0);
    Trainer model(4);
    std::vector<IgsGaussGpu> rows(4);
    for(auto &g:model.gs){g.p={0,0,1};g.alpha=.7f;}
    model.gs[3].p.x=.25f;
    model.extra[3].coeff[11].x=7;
    model.rotations[3].q.w=1;
    local.keepScale=true;
    model.gs[3].sigma=.04f;
    model.gs[3].sigmaY=.02f;
    local.publish(model,rows,cover,80);
    for(auto& prev:local.previous){prev.ready=true;prev.current.fill(.0003f);}
    local.rest=1;
    local.pause(model,rows,cover,80);
    assert(!local.stopped);
    local.rest=2;
    local.pause(model,rows,cover,80);
    assert(local.stopped==4 && rows[3].flags[3]==(IdleLocal::stopBit|4u));
    for(auto& patch:local.patches)patch.current.fill(.004f);
    local.pause(model,rows,cover,160);
    assert(local.resumed==4 && !local.stopped && rows[3].flags[3]==4u);
    for(auto& patch:local.patches)patch.current.fill(.0003f);
    local.rest=1;
    local.pause(model,rows,cover,160);
    assert(local.stopped==4);
    for(int i=4;i<8;++i)local.patches[i].current.fill(.0001f);
    rows.resize(3);
    rows[0].flags[3]=0; rows[1].flags[3]=42; rows[2].flags[3]=4|IdleLocal::stopBit;
    local.publish(model,rows,cover,160);
    assert(local.protectedCount==1 && std::abs(model.gs[2].p.x-.15f)<1.e-6f);
    assert(model.extra[2].coeff[11].x==0 && model.rotations[2].q.w==0);
    model.gs[2].alpha=0;
    local.publish(model,rows,cover,240);
    assert(!local.protectedCount && model.gs[2].alpha==0);
    local.trust=1;
    model.gs[2].sigma=.01f;
    model.gs[2].sigmaY=.04f;
    model.gs[2].alpha=.7f;
    model.gs[2].p.x=0;
    local.publish(model,rows,cover,240);
    assert(local.protectedCount==1 && model.gs[2].p.x==.25f);
    assert(std::abs(model.gs[2].sigma-.02f)<1.e-6f && model.gs[2].sigmaY==.04f);
    assert(IdleLocal::floorScale(0,.1f)==0);
    // A neighbouring plateau alone should retain the softer baseline.
    for(auto& patch:local.patches)patch.current[21*42+26]=.00001f;
    model.gs[2].p.x=0;
    local.publish(model,rows,cover,240);
    assert(std::abs(model.gs[2].p.x-.15f)<1.e-6f);
    assert(model.extra[2].coeff[11].x==0 && model.rotations[2].q.w==0);
    local.trust=2;
    model.gs[2].p.x=0;
    local.publish(model,rows,cover,240);
    assert(local.protectedCount==1 && model.gs[2].p.x==.25f);
    IdleDepth depth;
    depth.enabled=true;
    IdleDepth::Histogram hist;
    hist.mass[0]=1; hist.mass[47]=4; hist.total=5;
    hist.finish();
    assert(hist.window(0)==1 && hist.window(47)==4 && hist.mode>=46);
    IdleDepth::Vote v;
    for(int i=0;i<3;++i)v.add(hist,0,0);
    assert(v.reject(.12f) && !v.reject(.22f));
    v.thin=2;
    assert(!v.reject(.1f));
    v.thin=0;
    v.add(hist,47,0); v.add(hist,47,0);
    assert(!v.reject(.12f));
    Trainer layers(10);
    for(auto& g:layers.gs) {
        g.p={0,0,2}; g.alpha=.7f;
        g.sigma=g.sigmaY=g.sigmaZ=1;
    }
    layers.gs[0].p.z=.5f; layers.gs[0].alpha=.1f;
    layers.gs[1].p.z=8; layers.gs[1].alpha=.1f;
    for(int i=2;i<8;++i)cover.samples[i].ready=false;
    depth.publish(layers,cover,1);
    assert(!depth.removed);
    cover.samples[2].ready=true;
    depth.publish(layers,cover,1);
    assert(depth.removed==1 && layers.gs[0].alpha==0 && layers.gs[1].alpha==.1f);
    depth.soften=true;
    layers.gs[0].alpha=.10f;
    depth.publish(layers,cover,1);
    assert(!depth.softened && layers.gs[0].alpha==.10f);
    for(auto& g:layers.gs)g.p.x=.7f*g.p.z;
    depth.publish(layers,cover,1);
    assert(depth.softened==1 && depth.removed==0 && layers.gs[0].alpha==.04f);
    layers.gs[0].alpha=.10f;
    cover.samples[0].trans.fill(.2f);
    depth.publish(layers,cover,1);
    assert(!depth.softened && layers.gs[0].alpha==.10f);
    cover.samples[0].trans.fill(0);
    for(auto& g:layers.gs)g.p.x=0;
    layers.gs[0].alpha=0;
    depth.soften=false;
    IdleDepth::Vote gate;
    gate.observeSurface(hist,47,.2f,21*42+20);
    gate.observeSurface(hist,0,.2f,0);
    gate.observeSurface(hist,47,.55f,0);
    gate.observeSurface(hist,47,.05f,0);
    assert(!gate.surface);
    gate.observeSurface(hist,47,.2f,0);
    assert(gate.surface==1);
    Gaussian patch{};
    patch.sigma=2;patch.sigmaY=1;patch.sigmaZ=3;patch.alpha=.8f;
    depth.extent=.1f;
    depth.needDark=true;
    gate.seen=gate.surface=3;gate.gap=1;
    assert(!depth.extend(patch,gate));
    gate.dark=2;gate.front=1;
    assert(!depth.extend(patch,gate));
    gate.front=0;
    assert(depth.extend(patch,gate) && patch.sigma>2 && patch.sigmaY==1 && patch.sigmaZ>3);
    depth.balance=true;
    patch.color={1,1,1};
    assert(depth.extend(patch,gate) && std::abs(patch.color.x-.925f)<1.e-6f);
    depth.extent=0;
    depth.compensation=.18f;
    depth.enabled=false;
    for(auto& s:cover.samples)s.trans.fill(.2f);
    depth.publish(layers,cover,1);
    assert(!depth.filled);
    for(auto& g:layers.gs){g.p.x=.7f*g.p.z;g.color.x=1;g.sh[1].z=.25f;}
    cover.samples[2].ready=false;
    depth.publish(layers,cover,1);
    assert(!depth.filled);
    cover.samples[2].ready=true;
    depth.publish(layers,cover,1);
    assert(depth.filled==8 && !depth.removed && layers.gs[0].alpha==0);
    for(int i=2;i<10;++i){
        auto& g=layers.gs[i];
        assert(g.alpha>.7f && g.alpha<1 && g.color.x<1 && g.sh[1].z==.25f);
    }
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp)/"check_local"
        subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-x", "c++", "-", "-o", binary],
                       input=code, text=True, check=True)
        subprocess.run([binary], check=True)
    print("Patch sampling, camera votes and survivor identities passed")


if __name__ == "__main__":
    main()
