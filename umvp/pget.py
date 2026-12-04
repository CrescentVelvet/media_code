#!/usr/bin/env python3
"""多线程分块下载（HTTP Range），用于大 wheel / 权重的慢速单连接场景。

用法:
  python pget.py URL OUT [--conn 8] [--proxy http://host:port]

设计:
  - 先 HEAD/GET Range 探总长度与是否支持 206
  - 按 --conn 切成 N 段，各自 Range 并发写到 .part<i>
  - 完成后按序拼接成 OUT，校验大小一致后删分片
  - 已有 OUT 且大小正确则直接跳过（幂等，可反复跑）

Env vars: 无（参数走命令行）
"""
from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import urllib.error
import urllib.request

CHUNK = 4 * 1024 * 1024  # 每段内部 4MB 递进读取，便于统计进度


def _opener(proxy: str | None):
    handlers = []
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    else:
        handlers.append(urllib.request.ProxyHandler({}))
    handlers.append(urllib.request.HTTPSHandler(context=_ssl_ctx()))
    return urllib.request.build_opener(*handlers)


def _ssl_ctx():
    import ssl
    return ssl.create_default_context()


def probe(opener, url: str) -> tuple[int, bool]:
    req = urllib.request.Request(url, method="GET", headers={"Range": "bytes=0-0"})
    with opener.open(req, timeout=60) as r:
        code = r.status
        if code == 206:
            cr = r.headers.get("Content-Range", "")
            # bytes 0-0/717391362
            total = int(cr.rsplit("/", 1)[-1]) if "/" in cr else -1
            return total, True
        total = int(r.headers.get("Content-Length", "-1"))
        return total, False


def download_range(opener, url: str, start: int, end: int, part: str,
                   progress: dict, idx: int, n: int) -> None:
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    got = 0
    with opener.open(req, timeout=120) as r, open(part, "wb") as f:
        while True:
            buf = r.read(CHUNK)
            if not buf:
                break
            f.write(buf)
            got += len(buf)
            progress[idx] = got
            done = sum(progress.values())
            rate = ""
            print(f"\r  [{n} 线程] {done/1e6:.1f} MB", end="", flush=True)
    progress[idx] = got


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("out")
    p.add_argument("--conn", type=int, default=8)
    p.add_argument("--proxy", default=os.environ.get("PGET_PROXY", ""))
    a = p.parse_args()

    out = os.path.abspath(a.out)
    op = _opener(a.proxy or None)

    total, ranged = probe(op, a.url)
    print(f"🔍 {total/1e6:.1f} MB, range={ranged}")
    if total <= 0:
        print("❌ 取不到总长度", file=sys.stderr)
        return 1
    if os.path.exists(out) and os.path.getsize(out) == total:
        print(f"⏭️  已存在且大小一致: {out}")
        return 0
    if not ranged:
        print("⚠️  服务端不支持 Range，退回单线程")
        a.conn = 1

    n = max(1, a.conn)
    span = total // n
    bounds = []
    for i in range(n):
        s = i * span
        e = total - 1 if i == n - 1 else (i + 1) * span - 1
        bounds.append((s, e))

    parts = [f"{out}.part{i}" for i in range(n)]
    progress = {i: 0 for i in range(n)}
    threads = []
    t0 = time.time()
    for i, (s, e) in enumerate(bounds):
        t = threading.Thread(target=download_range,
                             args=(op, a.url, s, e, parts[i], progress, i, n))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    dt = time.time() - t0
    print()

    for i, (s, e) in enumerate(bounds):
        want = e - s + 1
        got = os.path.getsize(parts[i]) if os.path.exists(parts[i]) else 0
        if got != want:
            print(f"❌ 分片 {i} 不完整 {got}/{want}", file=sys.stderr)
            return 1

    with open(out, "wb") as f:
        for pth in parts:
            with open(pth, "rb") as g:
                while True:
                    buf = g.read(8 * 1024 * 1024)
                    if not buf:
                        break
                    f.write(buf)
    for pth in parts:
        os.remove(pth)

    sz = os.path.getsize(out)
    print(f"✅ {sz/1e6:.1f} MB -> {out}  ({sz/dt/1e6:.2f} MB/s, {n} 线程)")
    return 0 if sz == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
