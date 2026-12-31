#!/usr/bin/env python3
"""86_make_posters.py — 从 walkthrough.mp4 抽首帧作 PPT 视频封面（84 号默认不保留 frames）。

用法（WSL）：python 86_make_posters.py [--root /mnt/d/output/results/hisilicon_bench/feedforward_threeway_video]
"""
from __future__ import annotations
import argparse, os, subprocess
import imageio_ffmpeg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/mnt/d/output/results/hisilicon_bench/feedforward_threeway_video")
    a = ap.parse_args()
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    n = 0
    for uid in sorted(os.listdir(a.root)):
        d = os.path.join(a.root, uid)
        if not os.path.isdir(d) or uid == "cases":
            continue
        for arm in ("b000", "b003", "b006"):
            mp4 = os.path.join(d, arm, "walkthrough.mp4")
            if not os.path.isfile(mp4):
                continue
            fr = os.path.join(d, arm, "frames", "frame_0000.png")
            post = os.path.join(d, arm, "poster.png")
            if os.path.isfile(fr) and os.path.isfile(post) and os.path.getmtime(post) >= os.path.getmtime(fr):
                continue
            if os.path.isfile(fr):
                import shutil; shutil.copyfile(fr, post); n += 1; continue
            subprocess.run([ff, "-y", "-loglevel", "error", "-i", mp4, "-vframes", "1", post], check=False)
            if os.path.isfile(post): n += 1
    print(f"✅ posters: {n}")

if __name__ == "__main__":
    main()