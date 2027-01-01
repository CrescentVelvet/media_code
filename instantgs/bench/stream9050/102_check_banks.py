"""Exercise the actual Vulkan bank copier on host memory without a device."""
import argparse
from pathlib import Path
import subprocess
import tempfile

HEADER = Path(__file__).resolve().parents[2]/'InstantGS-Studio/app_src/vk_igs/igs_vk_trainer.h'
CODE = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

GAUSS
struct Transfer {
    bool bank_=true;
    DISPATCH
    TRANSPOSE
};

static void workers(int count,const std::function<void(int,int)>& job) {
    std::vector<std::thread> group;
    for(int k=0;k<4;++k)group.emplace_back([&,k]{
        for(int i=k;i<count;i+=4)job(i,k);
    });
    for(auto& th:group)th.join();
}
int main() {
    for(bool banked:{false,true})for(size_t n:{1,31,32,33,1023,1024,1025,46504,59435,64000}) {
        Transfer t{banked};
        const size_t size=sizeof(IgsGaussGpu), padded=((n+31)/32*32+1)*size;
        std::vector<unsigned char> in(padded,111), a(padded,99), b=a, out(padded,111);
        for(size_t i=0;i<n*size;++i)in[i]=static_cast<unsigned char>((i*73)^(i>>12)^(i>>17));
        t.CopyBank<true>(a.data(),in.data(),n);
        t.CopyBank<true>(b.data(),in.data(),n,workers);
        assert(a==b);
        t.CopyBank<false>(out.data(),b.data(),n,workers);
        assert(out==in);
    }
    std::puts("Bank transfer OK, including partial blocks, guards and SH/Adam fields");
}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--header', type=Path, default=HEADER)
    text = parser.parse_args().header.read_text(encoding="utf-8")
    gauss = text[text.index("struct alignas(16) IgsGaussGpu {"):].split("};",1)[0] + "};"
    signature = text[text.index("using BankDispatch="):].split(";",1)[0] + ";"
    start = text.index("    void CopyBank(")
    copy = text[text.rindex("template<bool upload>",0,start):text.index("    VkDeviceSize StateBytes",start)]
    src = CODE.replace("GAUSS", gauss).replace("DISPATCH", signature).replace("TRANSPOSE", copy)
    with tempfile.TemporaryDirectory() as temp:
        binary = Path(temp)/'verify'
        subprocess.run(["g++", "-x", "c++", "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        "-O2", "-fsanitize=undefined", "-pthread", "-o", str(binary), "-"],
                       input=src, text=True, check=True)
        subprocess.run([binary], check=True)


if __name__ == "__main__":
    main()
