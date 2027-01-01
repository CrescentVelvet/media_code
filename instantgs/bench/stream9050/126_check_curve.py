"""Exercise the balanced capacity curve and ordinary cap safeguards on the host."""
from pathlib import Path
import tempfile
import subprocess


def main():
    source = Path(__file__).resolve().parents[2] / "InstantGS-Studio/app_src/instantgs_mobile.cpp"
    cpp = source.read_text(encoding="utf-8")
    a = cpp.index("                        int k=1+(sn-densifyStart)/densifyInterval;")
    b = cpp.index("                        cfg.rate=.65f;", a)
    code = r"""
#include <cassert>
#include <algorithm>
#include <cmath>
#include <cstdint>
int cap(int growthCurve,int midCurve,int n,int sn,int liveNow,bool splitSafe=false,int shiftedSplit=0) {
    constexpr int splitEvents=17,densifyStart=60,densifyInterval=24,curve=26,initialGaussians=44000;
    struct {int liveLimit=120000;} model;
    struct {uint32_t capacity=0;} cfg;
""" + cpp[a:b] + r"""
    return int(cfg.capacity);
}
int main() {
    for(int growth=26;growth<=60;++growth) {
        for(int target:{0,26,44,60}) {
            int old=44000;
            for(int k=1;k<=17;++k) {
                int sn=60+(k-1)*24;
                int next=cap(growth,target,32,sn,old);
                assert(next>=old && next<=120000);
                if(k<=12 || k==17)assert(next==cap(growth,0,32,sn,old));
                if(k==16)assert(next==cap(growth,target,32,434,old));
                if(k==12)assert(next==cap(growth,target,32,332,old));
                assert(cap(growth,target,24,sn,old)==cap(growth,0,24,sn,old));
                assert(cap(growth,target,32,sn,old,true,324)==cap(growth,0,32,sn,old));
                assert(cap(growth,target,32,sn,old,true,0)==next);
                assert(cap(growth,target,32,sn,old,false,324)==next);
                old=next;
            }
            assert(old==120000);
        }
    }
}
"""
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp)/'growth'
        subprocess.run(["c++","-std=c++17","-Wall","-Wextra","-Werror","-x","c++","-","-o",binary],
                       input=code,text=True,check=True)
        subprocess.run([binary],check=True)
    print("All measured pace values, capacity changes and shifted splits passed")


if __name__ == '__main__':
    main()
