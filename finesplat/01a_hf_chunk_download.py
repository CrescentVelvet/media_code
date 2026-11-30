"""Range-parallel HTTP downloader（HF 直连/镜像单连接慢时用；断点续传，分块落盘后合并）。

背景：本机直连 huggingface.co 会 000，hf-mirror.com 单连接只有 ~0.5 MB/s，
`finesplat_224res.pt` 5.63 GB 要下 3 小时。8 并发分块能到 2~3 MB/s（仍受镜像带宽限制，
但至少不是单连接瓶颈），且断了能续。

用法：
    python 01a_hf_chunk_download.py <url> <out_path> [--workers 8] [--chunk-mb 64]

每块写成 `<out>.partNNNN`，重跑时已下载的块从末尾续传（服务器需支持 Range）。
全部完成后按块序合并，并校验总长度等于 Content-Length；不匹配就报错保留分块，方便排查。
"""
from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time

import requests

CHUNK = 1 << 20


def _with_retries(fn, attempts: int = 4, delay: float = 2.0):
    """镜像会随机 RemoteDisconnected，重试几次再放弃。"""
    last = None
    for i in range(attempts):
        try:
            return fn()
        except requests.RequestException as exc:
            last = exc
            time.sleep(delay * (i + 1))
    raise RuntimeError(f"网络请求连续失败 {attempts} 次: {last}")


def head_size(url: str) -> int:
    """总字节数：优先 HF 的 `X-Linked-Size`（LFS 文件的真实大小），再 Content-Length。

    踩过的坑：`Content-Length` 在 307 重定向那一跳是重定向桩的短长度（238），真值在
    `X-Linked-Size`；小文件上 `Range: bytes=0-0` 又会退回 200 整份返回，单独用都不稳。
    """
    def probe() -> int | None:
        # 先不跟随重定向：HF 的 X-Linked-Size 挂在 307 那一跳上，跟随之后反而拿不到。
        resp = requests.head(url, allow_redirects=False, timeout=60)
        resp.raise_for_status()
        headers = [resp.headers]
        if resp.is_redirect:
            headers.append(requests.head(url, allow_redirects=True, timeout=60).headers)
        for head in headers:
            for header in ("X-Linked-Size", "Content-Length"):
                value = head.get(header)
                if value and value.isdigit() and int(value) > 0:
                    return int(value)
        return None

    size = _with_retries(probe)
    if not size:
        raise RuntimeError("无法确定文件大小：HEAD 既无 X-Linked-Size 也无 Content-Length")
    return size


def fetch_range(url: str, path: str, start: int, end: int, errors: queue.Queue, label: str) -> None:
    """下载闭区间 [start, end] 到 path；断线后按已落盘长度续传，最多 4 次。"""
    expected = end - start + 1
    last = ""
    for attempt in range(4):
        have = os.path.getsize(path) if os.path.exists(path) else 0
        if have >= expected:
            return
        try:
            with requests.get(url, headers={"Range": f"bytes={start + have}-{end}"},
                              stream=True, timeout=120) as resp:
                if resp.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status_code}")
                with open(path, "ab") as fh:
                    for block in resp.iter_content(CHUNK):
                        fh.write(block)
        except (requests.RequestException, RuntimeError) as exc:
            last = str(exc)
            time.sleep(2 * (attempt + 1))
    have = os.path.getsize(path) if os.path.exists(path) else 0
    if have < expected:
        errors.put(f"{label}: 只下到 {have}/{expected} 字节（{last}）")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk-mb", type=int, default=64)
    args = ap.parse_args()

    total = head_size(args.url)
    span = args.chunk_mb << 20
    parts = [(i * span, min(total - 1, (i + 1) * span - 1))
             for i in range((total + span - 1) // span)]
    print(f"📦 {total / 1e9:.2f} GB，{len(parts)} 块 × {args.chunk_mb} MB，{args.workers} 并发",
          flush=True)

    todo: queue.Queue = queue.Queue()
    for idx, (start, end) in enumerate(parts):
        part = f"{args.out}.part{idx:04d}"
        if not (os.path.exists(part) and os.path.getsize(part) >= end - start + 1):
            todo.put((idx, start, end))
    errors: queue.Queue = queue.Queue()
    started = time.time()

    def worker() -> None:
        while True:
            try:
                idx, start, end = todo.get_nowait()
            except queue.Empty:
                return
            fetch_range(args.url, f"{args.out}.part{idx:04d}", start, end, errors, f"part{idx}")

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(args.workers)]
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        done = sum(os.path.getsize(f"{args.out}.part{i:04d}") for i in range(len(parts))
                   if os.path.exists(f"{args.out}.part{i:04d}"))
        rate = done / max(time.time() - started, 1e-6) / 1e6
        print(f"\r  {done / total * 100:5.1f}%  {done / 1e9:.2f}/{total / 1e9:.2f} GB  "
              f"{rate:.1f} MB/s", end="", flush=True)
        time.sleep(2)
    print()
    if not errors.empty():
        print("❌ 有块失败：", errors.get(), file=sys.stderr)
        return 1

    with open(args.out, "wb") as out:
        for idx, (start, end) in enumerate(parts):
            part = f"{args.out}.part{idx:04d}"
            with open(part, "rb") as fh:
                data = fh.read()
            if len(data) != end - start + 1:
                print(f"❌ part{idx} 长度 {len(data)} != {end - start + 1}", file=sys.stderr)
                return 1
            out.write(data)
    size = os.path.getsize(args.out)
    if size != total:
        print(f"❌ 合并后 {size} != {total}", file=sys.stderr)
        return 1
    for idx in range(len(parts)):
        os.remove(f"{args.out}.part{idx:04d}")
    print(f"🎉 {args.out}  {size / 1e9:.2f} GB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
