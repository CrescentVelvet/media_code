#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把三方轨迹视频用 CRF 重编码（不重跑 3D 渲染，直接吃已有 PNG 帧）。

背景：`26_render_threeway_video.write_video` 原来用恒定 8 Mbps，而 3DGS 渲染
画面平滑、帧间连贯，实测 CRF 18 在 video-PSNR 40.4 dB 下体积只有 1/9。
本脚本就地重编码已生成的 34×3 个 walkthrough.mp4，保持帧序、FPS、分辨率不变。

用法：
    python hisilicon_bench/30_reencode_videos.py                # 全量
    python hisilicon_bench/30_reencode_videos.py --case case1   # 单例
    CRF=20 python hisilicon_bench/30_reencode_videos.py         # 改质量
"""
import os
import sys
import argparse
from pathlib import Path

ARMS = ("hisi", "fs224", "fs448")


def encode_from_frames(frames_dir, out_mp4, fps, crf, preset):
    import imageio.v2 as imageio
    pngs = sorted(frames_dir.glob("frame_*.png"))
    if not pngs:
        return 0
    # 与 26 号脚本一致：正放 + 倒放（去掉末帧避免重复），pingpong
    seq = list(pngs) + list(reversed(pngs[:-1]))
    writer = imageio.get_writer(
        str(out_mp4), fps=fps, codec="libx264", quality=None,
        ffmpeg_params=["-crf", str(crf), "-preset", preset],
        ffmpeg_log_level="error", macro_block_size=1,
        output_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    try:
        for p in seq:
            writer.append_data(imageio.imread(p))
    finally:
        writer.close()
    return len(seq)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vid-root", default="/mnt/d/output/results/hisilicon_bench/threeway_video")
    ap.add_argument("--cases", default="", help="逗号分隔，空=全量")
    ap.add_argument("--crf", type=int, default=int(os.environ.get("CRF", 18)))
    ap.add_argument("--preset", default=os.environ.get("PRESET", "slow"))
    ap.add_argument("--fps", type=int, default=24)
    args = ap.parse_args()

    root = Path(args.vid_root)
    # ⚠️ 同目录下有 case_pages/（拼图产物），不是 case 目录，必须排除
    all_cases = sorted((d.name for d in root.glob("case*")
                        if d.is_dir() and d.name[4:].isdigit()),
                       key=lambda s: int(s[4:]))
    cases = ([c.strip() for c in args.cases.split(",") if c.strip()]
             if args.cases else all_cases)

    print(f"🔁 CRF={args.crf} preset={args.preset} fps={args.fps}  case 数={len(cases)}")
    tot_before = tot_after = 0
    n_ok = 0
    for i, case in enumerate(cases, 1):
        for arm in ARMS:
            fd = root / case / arm / "frames"
            mp4 = root / case / arm / "walkthrough.mp4"
            if not fd.is_dir():
                print(f"  ⚠️  {case}/{arm} 缺帧目录")
                continue
            before = mp4.stat().st_size if mp4.exists() else 0
            nf = encode_from_frames(fd, mp4, args.fps, args.crf, args.preset)
            after = mp4.stat().st_size
            tot_before += before
            tot_after += after
            n_ok += 1
        if i % 5 == 0 or i == len(cases):
            print(f"  ... {i}/{len(cases)} case（累计 {tot_before/1e6:.0f} → {tot_after/1e6:.0f} MB）")

    assert n_ok, "没有任何视频被处理"
    print(f"\n✅ {n_ok} 个视频重编码完成")
    print(f"   {tot_before/1e6:.1f} MB → {tot_after/1e6:.1f} MB "
          f"（压缩到 {tot_after/max(tot_before,1)*100:.1f}%，省 {(tot_before-tot_after)/1e9:.2f} GB）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
