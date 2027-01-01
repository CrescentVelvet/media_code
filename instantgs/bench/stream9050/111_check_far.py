"""Exercise the actual depth-tail correction with known rays and baselines."""
from pathlib import Path
import subprocess
import tempfile

NATIVE = Path(__file__).resolve().parents[2]/'InstantGS-Studio/app_src'
PROBE = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <sstream>
#include <vector>
constexpr int W=336, Band=14;
TYPES
struct Row {
    uint32_t flags[4]={8};
    float colorAlpha[4]={.5f,.5f,.5f,.4f};
    float pSigma[4]={0,0,2,.1f},axes[2]={.2f,.3f},m[3]={},intervalGrad[3]={},v[3]={};
};
TAIL
int main() {
    std::ostringstream report;
    std::vector<View> views(40);
    for(auto& c:views){
        c.fx=c.fy=300;c.cx=c.cy=168;c.eye={1,0,0};
        c.right={1,0,0};c.down={0,1,0};c.z={0,0,1};
    }
    std::vector<Row> rows(64000);
    for(auto& g:rows)g.pSigma[0]=1.25f;
    const auto test=[&](int limit){LimitFarTail(rows,views,limit,report);};
    for(int i=0;i<1000;++i)rows[i].pSigma[2]=80;
    views.front().eye.x=0;
    test(3);
    assert(rows.front().pSigma[2]==80); // isolated outliers cannot activate it
    for(int i=0;i<12000;++i)rows[i].pSigma[2]=80;
    views.front().eye.x=1;
    test(3);
    assert(rows.front().pSigma[2]==80);
    views.front().eye.x=0;
    test(0);
    assert(rows.front().pSigma[2]==80);
    rows[1].pSigma[2]=-1;
    rows[2].pSigma[0]=90;
    test(3);
    const auto& g=rows.front();
    float z=g.pSigma[2];
    assert(z<80 && z>=5 && 300*(1/z-1.f/80)<=3.00001f);
    assert(std::abs((g.pSigma[0]-1)/z-.25f/80)<1.e-6f);
    assert(std::abs(g.pSigma[3]/z-.1f/80)<1.e-6f);
    assert(std::abs(g.axes[0]/z-.2f/80)<1.e-6f);
    assert(rows[1].pSigma[2]==-1 && rows[2].pSigma[2]==80);
    assert(rows.back().pSigma[2]==2);
    rows[3].flags[0]=1;
    rows[4].colorAlpha[3]=.05f;
    LimitFarTail(rows,views,0,report,30);
    assert(rows[0].pSigma[2]==z && rows[0].colorAlpha[3]>.4f);
    assert(rows[3].colorAlpha[3]==.4f && rows[4].colorAlpha[3]==.05f);
    assert(rows.back().colorAlpha[3]==.4f);
    rows.back().pSigma[2]=.5f;
    LimitFarTail(rows,views,0,report,0,50);
    assert(rows.back().colorAlpha[3]==.4f && rows[4].colorAlpha[3]<.05f);
    assert(rows[3].colorAlpha[3]==.4f && rows[5].colorAlpha[3]>.4f);
    std::puts("Depth distribution gate, projected size, direction, inverse-depth bound and exclusions passed");
}
"""


def main():
    cpp = (NATIVE/'instantgs_mobile.cpp').read_text(encoding="utf-8")
    online = (NATIVE/'vk_igs/igs_online.inl').read_text(encoding="utf-8")
    types = cpp[cpp.index("struct V {"):cpp.index("    void init(const CameraPose")] + "};\n"
    types += cpp[cpp.index("float Med("):cpp.index("float Sad(")]
    tail = online[online.index("// Correct only very"):online.index("// Optional sparse training-frame")]
    with tempfile.TemporaryDirectory() as work:
        binary = Path(work)/'verify'
        subprocess.run(["g++", "-x", "c++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-O2", "-fsanitize=undefined", "-o", str(binary), "-"],
                       input=PROBE.replace('TYPES', types).replace('TAIL', tail), text=True, check=True)
        subprocess.run([binary], check=True)


if __name__ == "__main__":
    main()
