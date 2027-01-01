"""Compare both Studio PLY paths using the prepared runtime and the real SH writer."""
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2] / "InstantGS-Studio"
RUNTIME = ROOT / "entry/src/main/cpp/runtime"
CODE = r"""
#include "gs_ply.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <memory>
#include <fstream>
#include <iterator>
using namespace loopgs;
struct V { float x,y,z; };
struct H { V coeff[12]; };
struct G { float alpha; size_t slot; };
inline float CompOf(const V& v,int c) { return c==0?v.x:c==1?v.y:v.z; }
struct Model {
    std::vector<G> gs;
    std::vector<H> extra;
    size_t cursor=0;
    int higherCount() const { return 12; }
    METHODS
};
bool append(void *ctx,float *out) {
    auto& data=*static_cast<Model*>(ctx);
    return data.fillHigher(out,data.cursor);
}
std::string bytes(const char* path) {
    std::ifstream in(path,std::ios::binary);
    return {std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>()};
}
int main() {
    for(size_t n : {1u,8191u,8192u,8193u,64000u}) {
        Model m;
        std::vector<GaussianSplat> splats(n);
        m.extra.resize(n);
        for(size_t i=0;i<n;++i) {
            if(i%11==0)m.gs.push_back({.03f,0});
            m.gs.push_back({.04f,n-i-1});
            splats[i].x=float(i);
            splats[i].rot[0]=i%2 ? 0.f : 2.f;
            splats[i].f_rest[7]=float(i)*.01f;
            for(int k=0;k<12;++k)m.extra[i].coeff[k]={float(i+k),-float(i),float(2*i+5*k)};
        }
        uint64_t sa=0,sb=0;
        std::string err;
        assert(WriteGaussianPly("old.ply",splats,&sa,err) && m.writeHigher("old.ply",n));
        assert(WriteGaussianPly("new.ply",splats,&sb,err,&m,append));
        assert(sa==sb && sa>n*248 && bytes("old.ply")==bytes("new.ply"));
        assert(!WriteGaussianPly("bad.ply",splats,&sb,err,&m,append));
        m.cursor=0;
        assert(WriteGaussianPly("handoff.ply",splats,&sb,err,&m,append,true));
        std::vector<GaussianSplat> disk,ram;
        std::vector<uint16_t> diskSh,ramSh;
        assert(LoadGaussianPly("handoff.ply",disk,0,err,&diskSh));
        assert(!ConsumeStudioView("old.ply",ram,ramSh));
        assert(ConsumeStudioView("handoff.ply",ram,ramSh));
        assert(disk.size()==n && ram.size()==n && ramSh.size()==n*48 && ramSh==diskSh);
        assert(!std::memcmp(ram.data(),disk.data(),n*sizeof(GaussianSplat)));
        assert(!ConsumeStudioView("handoff.ply",ram,ramSh));
        m.cursor=0;
        Model parallel=m;
        assert(WriteGaussianPly("parallel.ply",splats,&sb,err,&m,append,true,&parallel));
        assert(ConsumeStudioView("parallel.ply",ram,ramSh));
        assert(diskSh==ramSh && disk.size()==ram.size() && parallel.cursor==m.cursor);
        assert(!std::memcmp(ram.data(),disk.data(),n*sizeof(GaussianSplat)));
        assert(bytes("old.ply")==bytes("parallel.ply"));
        m.cursor=0;
        assert(WriteGaussianPly("replaced.ply",splats,&sb,err,&m,append,true));
        std::ofstream("replaced.ply",std::ios::app) << "!";
        assert(!ConsumeStudioView("replaced.ply",ram,ramSh));
        m.cursor=0;
        m.extra.back().coeff[11].y=std::nanf("");
        assert(!WriteGaussianPly("bad.ply",splats,&sb,err,&m,append));
    }
}
"""

if __name__ == "__main__":
    trainer = (ROOT / 'app_src/instantgs_mobile.cpp').read_text(encoding="utf-8")
    start = trainer.index("    bool fillHigher(")
    end = trainer.index("\n    }", trainer.index("    bool writeHigher(",start))+6
    with tempfile.TemporaryDirectory() as tmp:
        binary = Path(tmp)/"test"
        subprocess.run(["g++", "-std=c++17", "-D__fp16=_Float16", "-O2",
                        "-pthread", "-fsanitize=undefined", "-fno-sanitize-recover=all",
                        "-I", str(RUNTIME), str(RUNTIME/"gs_ply.cpp"), "-x", "c++", "-",
                        "-o", str(binary)], input=CODE.replace("METHODS",trainer[start:end]),
                       text=True, check=True)
        subprocess.run([binary], check=True, cwd=tmp)
    print("SH3 PLY matches for 1, 8191, 8192, 8193 and 64000 rows. First-view data matches disk. Invalid, stale and repeated requests rejected.")
