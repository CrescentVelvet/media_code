"""Host stress test of the thread pool from the prepared Studio runtime."""
from pathlib import Path
import subprocess
import tempfile


def main():
    source = Path(__file__).resolve().parents[2]/'InstantGS-Studio/entry/src/main/cpp/runtime/gs_npu_common.h'
    s = source.read_text(encoding="utf-8")
    pool = s[s.index('class CommonThreadPool {'):s.index('inline CommonThreadPool &GetCommonThreadPool()')]
    assert 'dispatchWorkers = maxThreads_ - 1;' in pool
    # Deliberately delay one observer between reading gen_ and accessing
    # the shared dispatch. A 4-lane call must still wait for observer 7.
    hook = 'seenGen = curGen;'
    assert pool.count(hook) == 1
    pool = pool.replace(hook, hook + """
            if (tid == 7 && curGen % 97 == 1)
                std::this_thread::sleep_for(std::chrono::microseconds(80));""")
    with tempfile.TemporaryDirectory() as work:
        cpp = Path(work)/'stress.cpp'
        exe = Path(work)/'stress'
        cpp.write_text("""
#include <algorithm>
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
""" + pool + """
int main() {
    auto pool = new CommonThreadPool(8);
    int widths[] = {4,8,6,8,2,7,3,8};
    for (int k=0;k<20000;++k) {
        const int n=widths[k%8];
        std::atomic<int> mask{0};
        pool->Run(n,[&](int tid){
            assert(tid>=0 && tid<n);
            assert(!(mask.fetch_or(1<<tid) & (1<<tid)));
        });
        assert(mask.load()==(1<<n)-1);
    }
}
""", encoding="utf-8")
        subprocess.run(['g++','-std=c++17','-pthread','-O2','-Wall','-Werror','-fsanitize=undefined',
                        str(cpp),'-o',str(exe)],check=True)
        subprocess.run([str(exe)],check=True,timeout=60)
    print('20000 mixed-width generations passed')


if __name__ == '__main__':
    main()
