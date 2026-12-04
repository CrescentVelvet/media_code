#!/usr/bin/env python3
"""把四方法的内插视频拼成同步四宫格对比视频（PPT 内嵌用）。

为什么四宫格必须同步：四个方法各自在**自己的世界坐标**里渲染，但轨迹是同一套
数学（`_orbit_traj`，同一 PCA 排序、同一 Catmull-Rom + smoothstep、同一 pingpong）。
只要四边的帧数、每段帧数、FPS 一致，第 i 帧就是「同一个运动进度」，
拼起来可以直接横向比清晰度/覆盖，不需要再做时间对齐。

输入：<case>/{hisi,finesplat_orbit,mvp,umvp}/orbit/orbit.mp4
输出：<case>/compare_4way.mp4 + 首/中/末帧 PNG + compare_4way.json

用法：
  python umvp/22_make_fourway.py --case-dir <case> [--cell 448] [--out <mp4>]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# 四方法顺序固定：海思（竞品基准）→ FineSplat → MVP → UMVP（本次新增）
METHODS = [
    dict(key="hisi", dir="hisi", name="海思竞品 stage-1",
         meta="端侧导出 PLY · 124 万高斯", color="#D9534F"),
    dict(key="fs_s1_p", dir="finesplat_orbit", name="FineSplat Stage-1",
         meta="竞品输入位姿 · 12.5 万高斯", color="#1E4FA8"),
    dict(key="mvp", dir="mvp", name="MVP",
         meta="10 视角 gs=2 · 522 万高斯", color="#965A14"),
    dict(key="umvp", dir="umvp", name="U-MVP",
         meta="16 视角（10+6 补）· 836 万高斯", color="#1E965A"),
]

FONT_CANDIDATES = [
    "/mnt/c/Windows/Fonts/msyh.ttc",
    "/mnt/c/Windows/Fonts/msyhbd.ttc",
]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    idx = 1 if bold else 0
    for p in FONT_CANDIDATES[idx:idx + 1] + FONT_CANDIDATES:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def ffmpeg() -> str:
    from shutil import which
    p = which("ffmpeg")
    if p:
        return p
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def read_meta(d: Path) -> dict:
    p = d / "orbit" / "orbit.json"
    if p.is_file():
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case-dir", required=True)
    ap.add_argument("--cell", type=int, default=448)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--out", default="")
    ap.add_argument("--crf", default="20")
    ap.add_argument("--layout", default="1x4", choices=["1x4", "2x2"],
                    help="1x4=一行四列（默认，适合 PPT 16:9 内嵌）；2x2=两行两列")
    a = ap.parse_args()

    case_dir = Path(a.case_dir)
    case = case_dir.name

    avail = []
    for m in METHODS:
        mp4 = case_dir / m["dir"] / "orbit" / "orbit.mp4"
        fr = sorted((case_dir / m["dir"] / "orbit" / "frames").glob("frame_*.png"))
        if mp4.is_file() and fr:
            avail.append((m, mp4, fr, read_meta(case_dir / m["dir"])))
        else:
            print(f"  ⚠️  {m['name']} 缺 {mp4.parent}")
    if len(avail) < 2:
        sys.exit("❌ 可用方法不足 2 个")

    n = min(len(x[2]) for x in avail)
    print(f"🎬 {case}：{len(avail)} 方法 × {n} 帧 @ {a.fps}fps")

    S = a.cell
    MARGIN, GAP, HEAD, FOOT = 16, 10, 104, 44
    cols = len(avail) if a.layout == "1x4" else 2
    rows = (len(avail) + cols - 1) // cols
    Wv = MARGIN * 2 + S * cols + GAP * (cols - 1)
    Hv = HEAD + (S + FOOT) * rows + 8
    Hv += Hv % 2
    Wv += Wv % 2

    out = Path(a.out) if a.out else (case_dir / "compare_4way.mp4")
    f_title = font(22, bold=True)
    f_name = font(24, bold=True)
    f_meta = font(15)
    f_foot = font(14)

    first = Image.open(avail[0][2][0]).convert("RGB")
    if first.size != (S, S):
        S = first.size[0]
        Wv = MARGIN * 2 + S * cols + GAP * (cols - 1)
        Hv = HEAD + (S + FOOT) * rows + 8
        Hv += Hv % 2
        Wv += Wv % 2

    proc = subprocess.Popen(
        [ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{Wv}x{Hv}", "-r", str(a.fps), "-i", "-", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", str(a.crf), "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE)

    keep = {}
    for i in range(n):
        canvas = Image.new("RGB", (Wv, Hv), "white")
        dr = ImageDraw.Draw(canvas)
        title = f"{case} · 四方法输入视角内插 · 同一轨迹/fps/帧数（{n} 帧）"
        tw = dr.textlength(title, font=f_title)
        dr.text(((Wv - tw) / 2, 14), title, font=f_title, fill="#1A2230")
        sub = "轨迹：PCA 主轴排序 + Catmull-Rom + SLERP + smoothstep，单程后倒放；四格严格同步"
        sw = dr.textlength(sub, font=f_meta)
        dr.text(((Wv - sw) / 2, 48), sub, font=f_meta, fill="#6B7A8D")

        for k, (m, mp4, frames, meta) in enumerate(avail):
            r, c = divmod(k, cols)
            x = MARGIN + c * (S + GAP)
            y = HEAD + r * (S + FOOT)
            dr.text((x + 2, y - 66), m["name"], font=f_name, fill=m["color"])
            dr.text((x + 2, y - 36), m["meta"], font=f_meta, fill="#8B97A8")
            im = Image.open(frames[i]).convert("RGB")
            if im.size != (S, S):
                im = im.resize((S, S), Image.LANCZOS)
            canvas.paste(im, (x, y))
            # 帧号 + 覆盖率（若有）
            cov = meta.get("coverage_mean")
            note = f"frame {i + 1:03d}/{n}" + (f"  cover {cov:.3f}" if cov else "")
            dr.text((x + 4, y + S + 8), note, font=f_foot, fill="#B0BAC6")

        dr.text((MARGIN + 2, Hv - 30),
                "同一 case、同一批输入相机；四方法各自在自己的重建结果上渲染。轨迹穿过输入相机之间的空隙。",
                font=f_foot, fill="#8B97A8")
        proc.stdin.write(canvas.tobytes())
        if i in (0, n // 2, n - 1):
            keep[i] = canvas

    proc.stdin.close()
    if proc.wait() != 0:
        sys.exit("❌ ffmpeg 编码失败")
    for i, cv in keep.items():
        cv.save(out.parent / f"compare_4way_frame_{i:03d}.png")

    info = {
        "case": case, "n_frames": n, "fps": a.fps, "cell": S,
        "video": str(out), "n_methods": len(avail),
        "methods": [{"key": m["key"], "name": m["name"], "meta": m["meta"],
                     "video": str(mp4), "orbit": meta} for m, mp4, _, meta in avail],
        "sync_note": "四方法共用 _orbit_traj 同一轨迹数学，帧数与 fps 一致，逐帧可横向比",
    }
    with open(out.parent / "compare_4way.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    print(f"  🎉 {out}（{out.stat().st_size / 1e6:.2f} MB，{Wv}x{Hv}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
