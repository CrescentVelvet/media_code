"""Bit-exact reference for compact reads, selective writes and new rows."""
from pathlib import Path
import subprocess
import tempfile

HEADER = Path(__file__).resolve().parents[2]/'InstantGS-Studio/app_src/vk_igs/igs_vk_trainer.h'
CODE = r"""
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

LAYOUT

int main() {
    constexpr size_t map[]={0,1,6,7,8,12,13,18,19};
    for(bool opacity:{true,false})for(size_t n:{1,31,32,33,1023,1024,1025,46504,59435,64000,73167,101707,119999,120000}) {
        const size_t padded=(n+31)/32*32+32;
        std::vector<unsigned char> gpu(padded*352,0x55);
        std::vector<IgsGaussGpu> full(n);
        auto at=[](size_t i,size_t k){return 16*((i/32)*32*22+32*k+i%32);};
        auto raw=[](auto& row){return reinterpret_cast<unsigned char*>(&row);};
        for(size_t i=0;i<n;++i)for(size_t k=0;k<22;++k) {
            for(int j=0;j<16;++j)raw(full[i])[16*k+j]=(193*i+37*k+17*j+(i>>10))&255;
            std::memcpy(&gpu[at(i,k)],raw(full[i])+16*k,16);
        }
        auto expected=gpu;
        std::vector<IgsRebaseRow> compact(n);
        IgsRebaseRow::Copy<false>(gpu.data(),compact.data(),n);
        for(size_t i=0;i<n;++i)for(size_t k=0;k<9;++k){
            auto* dst=raw(compact[i])+16*k;
            assert(!std::memcmp(dst,raw(full[i])+16*map[k],16));
            for(int j=0;j<16;++j)dst[j]^=0xa9;
            if((opacity || k!=1) && k!=3)std::memcpy(&expected[at(i,map[k])],dst,16);
        }
        IgsRebaseRow::Copy<true>(gpu.data(),compact.data(),n,opacity);
        assert(gpu==expected);
        for(size_t i=0;i<n;++i)if(i%7==0 || i==n-1){
            auto& src=full[n-1-i];
            IgsRebaseRow::Insert(gpu.data(),i,src);
            for(size_t k=0;k<22;++k)std::memcpy(&expected[at(i,k)],raw(src)+16*k,16);
        }
        assert(gpu==expected);
    }
    std::puts("Compact reads, selective stores, replacements and padding match for 1..120000 rows");
}
"""


def main():
    hdr = HEADER.read_text(encoding="utf-8")
    layout = hdr[hdr.index('struct alignas(16) IgsGaussGpu {'):hdr.index('// Allocation size and optional')]
    with tempfile.TemporaryDirectory() as work:
        binary = Path(work)/'verify'
        subprocess.run(["g++", "-x", "c++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-O2", "-fsanitize=undefined", "-o", str(binary), "-"],
                       input=CODE.replace('LAYOUT', layout), text=True, check=True)
        subprocess.run([binary], check=True)


if __name__ == "__main__":
    main()
