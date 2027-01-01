"""Exercise prefix identity checks and calibrated pair snapshots without a phone."""
import subprocess
import tempfile
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "InstantGS-Studio/app_src"
CODE = r"""
#include <cassert>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>
struct FrameFeatures { std::vector<int> kpts1008; };
struct FrameMetaRecord {};
struct ArFrameMetaRecord { int id,stamp,pose; };
struct StreamedArPairEntry {
    bool valid{};
    int srcI{},srcJ{};
    std::vector<int> kpI,kpJ;
    double F[9]{};
};
namespace arsfm {
struct ArMatchedPair {
    int i,j;
    std::vector<int> kpI,kpJ;
    double F(int r,int c) const {return 10*r+c;}
};
}
uint64_t PackOverlapPairKey(int a,int b) {return uint64_t(a)<<32 | unsigned(b);}
#include "igs_pose_prefix.inl"
int main() {
    auto& p=igsLastPrefix;
    std::vector<ArFrameMetaRecord> frames;
    for(int i=0;i<40;++i)frames.push_back({i,100*i,i*3});
    assert(!p.matches("A",60,frames));
    p.clip="A"; p.fov=60;
    // The short retry must not supply a pair cache to the <=14-frame
    // solver. Its cache heuristic would skip some new candidate pairs.
    for (int n : {10,12,24,32}) {
        p.features.resize(n);
        p.meta.assign(frames.begin(), frames.begin()+n);
        auto next = frames;
        next.resize(n == 10 ? 12 : n == 12 ? 24 : n == 24 ? 32 : 40);
        assert(p.matches("A",60,next));
        ++next[n-1].stamp;
        assert(!p.matches("A",60,next));
    }
    p.features.resize(36);
    p.meta.assign(frames.begin(),frames.begin()+36);
    assert(p.matches("A",60,frames));
    assert(!p.matches("A",60,p.meta));
    assert(!p.matches("A",59,frames) && !p.matches("B",60,frames));
    for(auto field : {&ArFrameMetaRecord::id,&ArFrameMetaRecord::stamp,&ArFrameMetaRecord::pose}) {
        auto changed=frames;
        ++(changed[35].*field);
        assert(!p.matches("A",60,changed));
    }
    std::swap(frames[0],frames[1]);
    assert(!p.matches("A",60,frames));
    std::swap(frames[0],frames[1]);
    p.features[0].kpts1008={1};
    p.features[35].kpts1008={1};
    p.remember({{0,35,{0},{0}},{35,0,{},{}},{0,36,{},{}},{1,35,{},{}}});
    const auto& row=p.pairs.at(PackOverlapPairKey(0,35));
    assert(p.pairs.size()==1 && row.valid && row.srcJ==35 && row.F[5]==12);
    p.features.pop_back();
    assert(!p.matches("A",60,frames));
    assert(igsQualityPath("A","f")==igsQualityPath("A/rolling","f"));
}
"""

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp)/"test"
        subprocess.run(["g++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-O2", "-fsanitize=undefined", "-fno-sanitize-recover=all",
                        "-I", str(APP), "-x", "c++", "-", "-o", str(binary)],
                       input=CODE, text=True, check=True)
        subprocess.run([binary], check=True)
    print("Capture, order, pose, intrinsics, timestamps and match reuse checks passed.")
