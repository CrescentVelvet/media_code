#!/usr/bin/env python3
"""为每个 case 抽取四宫格视频的中间帧作 PPT 海报，并复制到 assets/vid/。

为什么要中间帧而不是首帧：首帧落在轨迹起点（某个输入相机原位），
四格差异小、看不出内插质量；第 108 帧在路径中点，最能体现视角间衔接。

用法（WSL）：
  python umvp/30_make_posters.py --dataset /mnt/d/dataset/.../v2 --out /mnt/d/ppt/_src/<proj>/assets/vid
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path


def find_ffmpeg() -> str:
    """conda env 里通常没有 ffmpeg 可执行文件，但 imageio_ffmpeg 带了一份。"""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


FFMPEG = find_ffmpeg()


def grab(video: Path, frame: int, out: Path) -> bool:
    cmd = [
        FFMPEG, "-v", "error", "-y",
        "-i", str(video),
        "-vf", f"select=eq(n\\,{frame})",
        "-frames:v", "1",
        str(out),
    ]
    r = subprocess.run(cmd, capture_output=True)
    return r.returncode == 0 and out.is_file()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frame", type=int, default=108)
    a = ap.parse_args()

    ds, out = Path(a.dataset), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    made, missing = 0, []
    for case_dir in sorted(ds.glob("case*_nopose_recentered"),
                           key=lambda p: int(p.name.split("_")[0].replace("case", ""))):
        n = int(case_dir.name.split("_")[0].replace("case", ""))
        video = case_dir / "compare_4way.mp4"
        if not video.is_file():
            missing.append(n)
            continue
        poster = out / f"poster_case{n}.png"
        if poster.is_file():
            made += 1
            continue
        if grab(video, a.frame, poster):
            made += 1
        else:
            missing.append(n)

    print("posters ready:", made, "missing:", missing, flush=True)


if __name__ == "__main__":
    main()
