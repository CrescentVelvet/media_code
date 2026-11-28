#!/usr/bin/env python3
"""并行分段下载 HF 大文件（curl 子进程；urllib 在本机会被 CDN reset）。

用法: python 01b_fetch.py <url> <dst> [n_conn]
已完整则跳过；段文件保留可续传。
"""
import os
import subprocess
import sys
import time

URL = sys.argv[1]
DST = sys.argv[2]
NCONN = int(sys.argv[3]) if len(sys.argv) > 3 else 8
CHUNK = 24 * 1024 * 1024
UA = "Mozilla/5.0 (X11; Linux x86_64) ilrm-fetch/1.0"


def curl(args, timeout=None):
    return subprocess.run(["curl", "-sS", "--noproxy", "*", "-A", UA] + args,
                          capture_output=True, text=True, timeout=timeout)


def head_size(url, tries=6):
    """HF 直连会间歇性 reset，逐个重试；末尾命中 CDN 时 content-length 才是真实长度。"""
    err = ""
    for t in range(tries):
        p = curl(["-I", "-L", url], timeout=90)
        sizes = [ln.split(":", 1)[1].strip() for ln in p.stdout.splitlines()
                 if ln.lower().startswith("content-length")]
        if sizes:
            return int(sizes[-1])
        err = (p.stderr or "").strip()
        time.sleep(2)
    sys.exit(f"❌ 拿不到 content-length ({tries} 次): {err[:200]}")


def fetch_range(url, start, end, path, tries=6):
    expect = end - start + 1
    for t in range(tries):
        got = os.path.getsize(path) if os.path.exists(path) else 0
        if got >= expect:
            return
        p = subprocess.run(
            ["curl", "-sS", "--noproxy", "*", "-A", UA, "-L",
             "--retry", "3", "--retry-all-errors", "--connect-timeout", "20",
             "-r", f"{start + got}-{end}", "-o", path, url],
            capture_output=True, text=True)
        if os.path.exists(path) and os.path.getsize(path) >= expect:
            return
        print(f"  ⚠️ 段 {start}-{end} 第 {t + 1} 次未完成 ({(p.stderr or '').strip()[:120]})")
        time.sleep(2)
    raise RuntimeError(f"段 {start}-{end} 失败")


def main():
    size = head_size(URL)
    name = os.path.basename(DST)
    print(f"📦 {name}: {size / 1e9:.2f} GB, 并发 {NCONN}")
    if os.path.exists(DST) and os.path.getsize(DST) == size:
        print("⏭️  已完整，跳过")
        return
    segdir = DST + ".seg"
    os.makedirs(segdir, exist_ok=True)
    ranges = []
    s, i = 0, 0
    while s < size:
        e = min(s + CHUNK - 1, size - 1)
        ranges.append((i, s, e))
        s, i = e + 1, i + 1

    t0 = time.time()
    for k in range(0, len(ranges), NCONN):
        batch = ranges[k:k + NCONN]
        procs = []
        for i, s, e in batch:
            seg = os.path.join(segdir, f"{i:05d}")
            got = os.path.getsize(seg) if os.path.exists(seg) else 0
            if got >= e - s + 1:
                continue
            procs.append(subprocess.Popen(
                ["curl", "-sS", "--noproxy", "*", "-A", UA, "-L", "--retry", "3",
                 "--retry-all-errors", "--connect-timeout", "20",
                 "-r", f"{s + got}-{e}", "-o", seg, URL],
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
        for p in procs:
            p.wait()
        done = sum(os.path.getsize(os.path.join(segdir, f"{i:05d}"))
                   for i, _, _ in ranges if os.path.exists(os.path.join(segdir, f"{i:05d}")))
        print(f"  ⏳ {done / 1e9:.2f}/{size / 1e9:.2f} GB ({time.time() - t0:.0f}s)")

    missing = [r for r in ranges
               if not (os.path.exists(os.path.join(segdir, f"{r[0]:05d}"))
                       and os.path.getsize(os.path.join(segdir, f"{r[0]:05d}")) == r[2] - r[1] + 1)]
    for i, s, e in missing:
        fetch_range(URL, s, e, os.path.join(segdir, f"{i:05d}"))

    with open(DST + ".part", "wb") as out:
        for i, _, _ in ranges:
            with open(os.path.join(segdir, f"{i:05d}"), "rb") as f:
                while True:
                    buf = f.read(8 * 1024 * 1024)
                    if not buf:
                        break
                    out.write(buf)
    got = os.path.getsize(DST + ".part")
    if got != size:
        sys.exit(f"❌ 合并大小不符 {got} != {size}")
    os.replace(DST + ".part", DST)
    for i, _, _ in ranges:
        os.remove(os.path.join(segdir, f"{i:05d}"))
    os.rmdir(segdir)
    dt = time.time() - t0
    print(f"✅ {name} {size / 1e9:.2f} GB, {dt:.0f}s ({size / dt / 1e6:.1f} MB/s)")


if __name__ == "__main__":
    main()
