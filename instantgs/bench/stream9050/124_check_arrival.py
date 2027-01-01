"""Exercise the actual balanced handoff and densification predicates on the host."""
from pathlib import Path
import subprocess
import tempfile


def main():
    src = Path(__file__).resolve().parents[2] / "InstantGS-Studio/app_src/instantgs_mobile.cpp"
    cpp = src.read_text(encoding="utf-8")

    def block(start, end):
        i = cpp.index(start)
        return cpp[i:cpp.index(end, i)]

    code = r"""
#include <cassert>
#include <string>
struct Job {std::string name;};
void test(int at, int n, int count, bool final, Job j, int expected, int barrier) {
    constexpr int quarterSteps=300, pairSteps=600, goal=14, cover=16;
    constexpr int densifyStart=60, densifyInterval=24, densifyEnd=450;
    constexpr int structureInterval=120, structureDelay=30, pruneInterval=150;
    constexpr bool fixedPool=false;
    int step=at;
""" + block('    int shiftedSplit=', '    auto notifyStep=') + block(
        '    const bool guardSplit=', '    const int shield=') + block(
        '                if(!final && n==24 && count==32 && goal', '                if(batch.depths.size()<12)') + r"""
    assert(shiftedSplit==expected && poseBarrier(step)==barrier);
    int splits=0, events=0;
    for(int sn=1;sn<=600;++sn) {
        splits+=densifyAt(sn);
        events+=densifyAt(sn) || pruneAt(sn) || resetAt(sn) || structureAt(sn);
    }
    assert(splits==17 && events==26);
    if(expected)assert(!densifyAt(expected) && densifyAt(expected+8));
}
int main() {
    Job delay{"_LATESPLIT"};
    for(int at=0;at<600;++at) {
        int next=0;
        for(int s:{324,348,372,396,420})if(s>at && s<=at+8)next=s;
        test(at,24,32,false,delay,next,at);
        test(at,24,32,false,{},0,at);
        test(at,24,40,true,delay,0,at);
        test(at,10,24,false,delay,0,at);
    }
    test(323,24,32,false,{"_SPLITGAP"},0,324);
    test(315,24,32,false,{"_SPLITGAP"},0,315);
    test(323,32,40,true,{"_SPLITGAP"},0,323);
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp) / 'arrival'
        subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-x", "c++", "-", "-o", binary],
                       input=code, text=True, check=True)
        subprocess.run([binary], check=True)
    print("600 switch times, final pose, disabled controls and all density events passed")


if __name__ == "__main__":
    main()
