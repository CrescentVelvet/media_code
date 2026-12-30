#!/usr/bin/env python3
"""把三方评测的 PLY 按 D:\\dataset\\实验结果 既有命名规范整理为独立目录。

PLY 用同盘 NTFS 硬链接，不额外占用约 35 GB；metrics / png / cameras 复制。
来源目录保留，汇总表里的路径仍然有效。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


MODEL_DIRS = {
    "B000": "B000-海思竞品-前馈式测试-重建ply",
    "B003": "E3-ABLATION_448_P8_GPP64-80K-前馈式测试-重建ply",
    "B006": "TwinSplat-B006-ABLATION_768_P8_GPP16-28K-前馈式测试-重建ply",
}
MODEL_INFO = {
    "B000": {"name": "海思竞品 portable Stage1", "input_res": 704,
             "ckpt": "hap_3dgs_model/stage1_cuda_model.pt"},
    "B003": {"name": "E3-ABLATION_448_P8_GPP64 80K", "input_res": 448,
             "ckpt": "twinsplatB003_448b_p8g64_80k.pt"},
    "B006": {"name": "TwinSplat B006 768b p8 gpp16 28K", "input_res": 768,
             "ckpt": "twinsplatB006_768b_p8g16_28k.pt"},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True, type=Path)
    ap.add_argument("--archive-root", required=True, type=Path)
    args = ap.parse_args()

    linked = 0
    copied = 0
    for model, dirname in MODEL_DIRS.items():
        src_model = args.out_root / model
        dst_model = args.archive_root / dirname
        dst_model.mkdir(parents=True, exist_ok=True)
        (dst_model / "README.txt").write_text(
            f"模型: {MODEL_INFO[model]['name']}\n"
            f"输入分辨率: {MODEL_INFO[model]['input_res']}x{MODEL_INFO[model]['input_res']}\n"
            f"权重: {MODEL_INFO[model]['ckpt']}\n"
            f"评测: 前馈式测试物体 14 例 + 人像 38 例，704x704 self PSNR，10 输入视角。\n"
            f"汇总: {args.out_root / 'summary'}\n",
            encoding="utf-8",
        )
        for split in ("object", "portrait"):
            src_split = src_model / split
            if not src_split.is_dir():
                continue
            for case_dir in sorted(p for p in src_split.iterdir() if p.is_dir() and p.name.startswith("case")):
                dst_case = dst_model / split / case_dir.name
                dst_case.mkdir(parents=True, exist_ok=True)
                for src in sorted(case_dir.iterdir()):
                    if not src.is_file():
                        continue
                    dst = dst_case / src.name
                    if src.suffix.lower() == ".ply":
                        if dst.exists():
                            if dst.stat().st_size == src.stat().st_size:
                                linked += 1
                                continue
                            dst.unlink()
                        try:
                            os.link(src, dst)
                        except OSError:
                            shutil.copy2(src, dst)
                            copied += 1
                            continue
                        if dst.stat().st_ino != src.stat().st_ino:
                            raise RuntimeError(f"hardlink inode 不一致: {dst}")
                        linked += 1
                    else:
                        shutil.copy2(src, dst)
                        copied += 1
        print(f"✅ {dirname}: object+portrait")
    print(f"🎉 归档完成：PLY 硬链接 {linked} 个，元数据复制 {copied} 个 → {args.archive_root}")


if __name__ == "__main__":
    main()
