"""把多份同轨迹渲染拼成网格视频，用来并排比较不同模型 / 不同运行口径。

`07_render_path.py` 一次只渲一个模型；要回答「哪一档更好」必须让它们在同一轨迹上并排，
否则视角不同、没法看。这里只做拼接与标注，渲染仍交给 07（保持单一职责）。

前提：各份渲染的**帧数与相对相机轨迹一致**。四份都来自同一批 context 相机、同一套插值
（位置 Catmull-Rom + 朝向 SLERP），只是各自在自己的坐标系里算——相对几何相同，所以拼起来
是「同一时刻的同一视角」，可以直接比。若帧数不一致会取最小值并告警。

    python 12_grid_video.py \
        --tile s1_np=~/output/fs_case1/orbit_s1_np/frames --tile ... \
        --labels "Stage-1 | no pose" "Stage-1 | given pose" \
        --notes "26.37 dB" "22.82 dB" \
        --cols 2 --out ~/output/fs_case1/case1_quad/case1_quad.mp4

标签用英文：渲染容器里通常只有 DejaVu，没有中文字体（PIL 会掉成豆腐块）。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEJAVU_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
DEJAVU_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Regular.ttf"


def _font(path: str, size: int):
    p = Path(path)
    return ImageFont.truetype(str(p), size) if p.exists() else ImageFont.load_default()


def parse_tiles(items: list[str]) -> list[tuple[str, Path]]:
    out = []
    for it in items:
        if "=" not in it:
            raise SystemExit(f"--tile 需要 tag=dir 形式：{it!r}")
        tag, d = it.split("=", 1)
        p = Path(d).expanduser()
        if not p.is_dir():
            raise SystemExit(f"帧目录不存在：{p}")
        out.append((tag, p))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tile", action="append", required=True, metavar="TAG=DIR")
    ap.add_argument("--labels", nargs="*", default=None, help="每格标题，缺省用 tag")
    ap.add_argument("--notes", nargs="*", default=None, help="每格右侧小字（通常放指标）")
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--tile-size", type=int, default=384, help="每格边长（px）")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--pad", type=int, default=8)
    ap.add_argument("--head", type=int, default=34, help="每格标题条高度")
    ap.add_argument("--bg", default="#101216")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tiles = parse_tiles(args.tile)
    labels = args.labels or [t for t, _ in tiles]
    notes = args.notes or [""] * len(tiles)
    if len(labels) != len(tiles) or len(notes) != len(tiles):
        raise SystemExit("--labels / --notes 的数量必须与 --tile 一致")

    frames = [sorted(p.glob("frame_*.png")) for _, p in tiles]
    if not all(frames):
        raise SystemExit("有帧目录是空的：" + str([len(f) for f in frames]))
    n = min(len(f) for f in frames)
    if len({len(f) for f in frames}) > 1:
        print(f"⚠️ 帧数不一致 {[len(f) for f in frames]}，取最小值 {n}")

    S, PAD, HEAD, COLS = args.tile_size, args.pad, args.head, args.cols
    rows = (len(tiles) + COLS - 1) // COLS
    W = S * COLS + PAD * (COLS + 1)
    H = (S + HEAD) * rows + PAD * (rows + 1)

    f_title = _font(DEJAVU_BOLD, max(16, S // 19))
    f_note = _font(DEJAVU_REG, max(14, S // 22))
    bg = tuple(int(args.bg[i:i + 2], 16) for i in (1, 3, 5))

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    for k in range(n):
        canvas = Image.new("RGB", (W, H), bg)
        draw = ImageDraw.Draw(canvas)
        for i, path in enumerate(frames):
            r, c = divmod(i, COLS)
            x = PAD + c * (S + PAD)
            y = PAD + HEAD + r * (S + HEAD + PAD)
            with Image.open(path[k]) as im:
                canvas.paste(im.convert("RGB").resize((S, S), Image.LANCZOS), (x, y))
            draw.rectangle([x, y - HEAD, x + S, y], fill=(28, 31, 38))
            draw.text((x + 10, y - HEAD + HEAD // 5), labels[i], font=f_title, fill=(232, 236, 244))
            if notes[i]:
                tw = draw.textlength(notes[i], font=f_note)
                draw.text((x + S - tw - 10, y - HEAD + HEAD // 4), notes[i],
                          font=f_note, fill=(120, 210, 255))
        if writer is None:
            writer = imageio.get_writer(str(out), fps=args.fps, codec="libx264",
                                        quality=8, macro_block_size=None)
        writer.append_data(np.asarray(canvas))

    writer.close()
    print(f"🎉 {out}  {W}×{H}  {n} 帧 @ {args.fps} fps  {out.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
