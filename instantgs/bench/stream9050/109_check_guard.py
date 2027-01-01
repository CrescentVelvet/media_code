"""Exercise the actual optional detector reader and voting logic on synthetic data."""
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[1] / 'InstantGS-Studio/app_src/vk_igs/igs_online.inl'
PROLOGUE = r"""
#include <array>
#include <cassert>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <sstream>
#include <vector>
constexpr int W=336, Threads=8;
struct Input { std::vector<std::string> rawPaths; };
struct V {float x,y,z;};
struct View {
    float fx=336,fy=336,cx=168,cy=168;
    V camera(V p)const{return p;}
};
struct IgsGaussGpu {
    float pSigma[4]={0,0,1,1};
    unsigned flags[4]={2};
};
template<class Fn> static void TrainFor(int n,Fn f){for(int i=0;i<n;++i)f(i,i%Threads);}
"""
MAIN = r"""
int main() {
    Input next;
    std::vector<View> views(32);
    for(int i=0;i<32;++i) {
        char path[40];
        std::snprintf(path,sizeof(path),"images/raw_%04d.rgb",i);
        next.rawPaths.emplace_back(path);
    }
    std::vector<IgsGaussGpu> states(4);
    states[1].flags[0]=1;
    states[2].pSigma[2]=-1;
    states[3].pSigma[0]=.6f;
    LiveFaceGuard guard;
    auto expect=[&](float vote){
        std::vector<float> scores(4);
        std::ostringstream log;
        guard.apply(next,views,states,scores,.18f,log);
        assert(scores==std::vector<float>({vote,0,0,0}));
    };
    auto publish=[](int n,std::string roi){
        std::ofstream out("face_weights.txt");
        out<<"9 123 0\n";
        for(int i=0;i<9;++i)out<<(i<n?roi:"0 0 0 0")<<"\n";
    };
    guard.read(".");
    expect(0);
    publish(4,"0.1 0.1 1 1");
    guard.read(".");
    assert(!guard.loaded);
    publish(4,"0.1 0.1 nan 0.2");
    guard.read(".");
    assert(!guard.loaded);
    std::ofstream("face_weights.txt")<<"9 10 0\n0 0 1 1";
    guard.read(".");
    assert(!guard.loaded);
    for(int i=2;i<=3;++i) {
        guard=LiveFaceGuard{};
        publish(i,"0.4 0.4 0.2 0.2");
        guard.read(".");
        assert(guard.loaded);
        expect(i==3?.18f:0);
    }
    views[6].cx=0;
    expect(0);
    views[6].cx=168;
    next.rawPaths[6]="unexpected";
    expect(0);
    std::puts("Missing, corrupt, nonfinite, short, reordered and three-view cases passed");
}
"""


def main():
    source = SRC.read_text(encoding="utf8")
    leaf = source[source.index("static std::string LiveLeaf"):source.index("static LiveBatch BuildLive")]
    guard = source[source.index("struct LiveFaceGuard"):source.index("// Register the two pose solutions")]
    with tempfile.TemporaryDirectory() as work:
        test = Path(work) / "vote.cpp"
        test.write_text(PROLOGUE + leaf + guard + MAIN, encoding="utf8")
        subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-O2",
                        "-fsanitize=undefined", str(test), "-o", "vote"], cwd=work, check=True)
        subprocess.run(["./vote"], cwd=work, check=True)


if __name__ == "__main__":
    main()
