#!/usr/bin/env python3
"""按「方案 A」筛 91 组：radius>=150 且 多帧投票判定脸未出画。

背景见 finesplat/ADAPT_UE_PORTRAIT_448.md §2.8。
方案 A = 417 组全量 + 91 组筛后，合并 457 case。
本脚本只负责**判定 91 组哪些 case 保留**，产出清单，不改动源数据。

判据（两条同时满足）：
  1. radius >= --min-radius（默认 150，单位 cm，取自 info.json 的
     location_data[0][0]，new schema 回退到 distance）
  2. 脸未出画：对每 case 均匀采 --frames 帧（默认 5），用深度锁人物层
     mask = |depth - radius| < --tol（默认 1.2 m），主体 bbox 顶边 < --top-ratio
     （默认 0.005）记为该帧「触顶」；触顶票数 > 半数 → 判脸出画，剔除。

深度解码：mm = (B<<16)|(G<<8)|R（B 为高位），与 mvp/42_check_ue_stats.py:227 一致。

输出（默认写到 91 组根目录）：
  ue_screen_91.csv    逐 case 判定（含票数、中位主体高、保留/剔除原因）
  ue_keep_91.txt      保留清单，每行 <batch>/<case>，供后续合并使用

用法：
  python 45_screen_ue_91.py --root /path/to/UE-20261208-91组
  python 45_screen_ue_91.py --root ... --dry-run     # 只判定不落盘
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Optional

import numpy as np
from PIL import Image

DEFAULT_MIN_RADIUS = 150      # cm
DEFAULT_TOL_M = 1.2           # 人物深度层半宽
DEFAULT_FRAMES = 5            # 每 case 采样帧数
DEFAULT_TOP_RATIO = 0.005     # bbox 顶边小于此比例视为触顶


def parse_case(name: str):
    p = name.split("_and_")
    return (p[0] if p else "?"), (p[1] if len(p) > 1 else "?")


def find_cases(root: str):
    """返回 [(batch, case, cdir)]，只认含 cameras.json 的目录。"""
    out = []
    for batch in sorted(os.listdir(root)):
        bdir = os.path.join(root, batch)
        if not os.path.isdir(bdir):
            continue
        for case in sorted(os.listdir(bdir)):
            cdir = os.path.join(bdir, case)
            if os.path.isfile(os.path.join(cdir, "cameras.json")):
                out.append((batch, case, cdir))
    return out


def read_radius(cdir: str) -> Optional[float]:
    """渲染半径（cm）。location_data[0][0] 优先，new schema 回退 distance。"""
    p = os.path.join(cdir, "info.json")
    if not os.path.isfile(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        return None
    if not isinstance(d, dict):
        return None
    ld = d.get("location_data")
    if isinstance(ld, list) and ld and isinstance(ld[0], list) and ld[0]:
        try:
            return float(ld[0][0])
        except (TypeError, ValueError):
            pass
    d2 = d.get("distance")
    try:
        return float(d2) if d2 is not None else None
    except (TypeError, ValueError):
        return None


def decode_depth(path: str) -> np.ndarray:
    """24-bit 打包深度 → 米。文件 B 通道为高位字节。"""
    im = np.asarray(Image.open(path).convert("RGB"), dtype=np.uint32)
    mm = (im[:, :, 2] << 16) | (im[:, :, 1] << 8) | im[:, :, 0]
    return mm.astype(np.float64) / 1000.0


def screen_case(cdir: str, radius_cm: float, n_frames: int, tol_m: float,
                top_ratio: float, min_frac: float = 0.003):
    """返回 dict(votes, n_used, median_h, face_out) 或 None（无 depths）。"""
    ddir = os.path.join(cdir, "depths")
    if not os.path.isdir(ddir):
        return None
    fs = sorted(f for f in os.listdir(ddir) if f.endswith(".png"))
    if not fs:
        return None

    k = min(n_frames, len(fs))
    if k == 1:
        idxs = [0]
    else:
        # 均匀覆盖（含首尾），round 保证确定性
        idxs = sorted({int(round(i * (len(fs) - 1) / (k - 1))) for i in range(k)})

    r_m = radius_cm / 100.0
    votes = 0
    used = 0
    heights = []
    for i in idxs:
        try:
            m = decode_depth(os.path.join(ddir, fs[i]))
        except Exception:
            continue
        H = m.shape[0]
        mask = np.abs(m - r_m) < tol_m
        frac = float(mask.mean())
        if frac < min_frac:
            continue
        rows = np.where(mask.any(axis=1))[0]
        if rows.size == 0:
            continue
        used += 1
        heights.append(float(rows[-1] - rows[0]) / H)
        if rows[0] / H < top_ratio:
            votes += 1

    if used == 0:
        return None
    return {
        "votes": votes,
        "n_used": used,
        "median_h": float(np.median(heights)),
        "face_out": votes * 2 > used,       # 严格多数票
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="方案 A：91 组筛选")
    ap.add_argument("--root", required=True, help="91 组数据集根目录")
    ap.add_argument("--min-radius", type=float, default=DEFAULT_MIN_RADIUS,
                    help=f"最小渲染半径 cm（默认 {DEFAULT_MIN_RADIUS}）")
    ap.add_argument("--tol", type=float, default=DEFAULT_TOL_M,
                    help=f"人物深度层半宽 m（默认 {DEFAULT_TOL_M}）")
    ap.add_argument("--frames", type=int, default=DEFAULT_FRAMES,
                    help=f"每 case 采样帧数（默认 {DEFAULT_FRAMES}）")
    ap.add_argument("--top-ratio", type=float, default=DEFAULT_TOP_RATIO,
                    help=f"触顶阈值（默认 {DEFAULT_TOP_RATIO}）")
    ap.add_argument("--out-csv", default="ue_screen_91.csv")
    ap.add_argument("--out-keep", default="ue_keep_91.txt")
    ap.add_argument("--dry-run", action="store_true", help="只打印判定，不写文件")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        print(f"❌ 根目录不存在: {root}", file=sys.stderr)
        return 2

    cases = find_cases(root)
    if not cases:
        print(f"❌ 未找到任何含 cameras.json 的 case: {root}", file=sys.stderr)
        return 2

    print(f"🚀 方案 A 筛选：{root}")
    print(f"  case 数: {len(cases)}")
    print(f"  判据: radius >= {args.min_radius} cm 且 脸未出画"
          f"（{args.frames} 帧投票 / 锁定 |depth-r|<{args.tol}m）")
    print()

    rows = []
    for batch, case, cdir in cases:
        scene, char = parse_case(case)
        r = read_radius(cdir)
        rec = {"batch": batch, "case": case, "scene": scene, "char": char,
               "radius": r, "votes": "", "n_used": "", "median_h": "",
               "keep": 0, "reason": ""}

        if r is None:
            rec["reason"] = "radius_missing"
        elif r < args.min_radius:
            rec["reason"] = f"radius<{args.min_radius:g}({r:g})"
        else:
            v = screen_case(cdir, r, args.frames, args.tol, args.top_ratio)
            if v is None:
                rec["reason"] = "no_depth_or_empty"
            else:
                rec["votes"] = v["votes"]
                rec["n_used"] = v["n_used"]
                rec["median_h"] = round(v["median_h"], 4)
                if v["face_out"]:
                    rec["reason"] = f"face_out({v['votes']}/{v['n_used']})"
                else:
                    rec["keep"] = 1
                    rec["reason"] = "keep"
        rows.append(rec)

    keep = [r for r in rows if r["keep"] == 1]
    n_r = sum(1 for r in rows if r["reason"].startswith("radius<"))
    n_f = sum(1 for r in rows if r["reason"].startswith("face_out"))
    n_x = len(rows) - len(keep) - n_r - n_f

    print(f"{'radius':>7} {'frames':>7} {'votes':>7} {'medH':>7} {'keep':>5}  scene / char")
    for r in sorted(rows, key=lambda x: ((x["radius"] if x["radius"] is not None else -1),
                                         x["scene"], x["char"])):
        rr = f"{r['radius']:g}" if r["radius"] is not None else "—"
        vv = f"{r['votes']}/{r['n_used']}" if r["votes"] != "" else "—"
        print(f"{rr:>7} {'':>7} {vv:>7} {r['median_h'] if r['median_h'] != '' else '—':>7} "
              f"{'✔' if r['keep'] else '·':>5}  {r['scene'][:26]} / {r['char']}")

    print()
    print(f"  保留 {len(keep)} / {len(rows)}")
    print(f"    radius < {args.min_radius:g} cm : {n_r}")
    print(f"    脸出画                : {n_f}")

    # 无 depths 的 case 单列，它是「数据不在这台机器上」的强信号，不是真的判定为剔除。
    # 典型场景：在蓝区跑本脚本，但 91 组的 depths 当初按 --no-depths 上传，目录存在却为空。
    n_nodepth = sum(1 for r in rows if r["reason"] == "no_depth_or_empty")
    if n_x - n_nodepth:
        print(f"    其它（缺 info/radius）  : {n_x - n_nodepth}")
    if n_nodepth:
        print(f"    无可用 depths          : {n_nodepth}")

    # ⚠️ 硬失败两条：否则会静默产出空/残缺的 keep 清单，一路传到 41 号变成「91 组白丢」。
    #   ① 一张都没保留 —— 后面 41 号会拿空 --keep 过滤出 0 个 case；
    #   ② 过半 case 没有 depths —— 说明这份数据在本机没有 depths（多半是在蓝区跑的），
    #      此时结论不可用，**不要**写出 keep 清单让人误用。
    if not keep:
        print(f"\n❌ 没有任何 case 通过筛选，拒绝写出 {args.out_keep}。", file=sys.stderr)
        print(f"   最常见原因：根目录 {root} 下没有 depths（或 depths 为空）。", file=sys.stderr)
        print(f"   本脚本需要 depths 判「脸出画」，请在有 depths 的机器上跑"
              f"（本地 {root}）。", file=sys.stderr)
        return 1
    if n_nodepth * 2 > len(rows):
        print(f"\n❌ {n_nodepth}/{len(rows)} 个 case 没有可用 depths，筛选结论不可用，"
              f"拒绝写出 {args.out_keep}。", file=sys.stderr)
        print(f"   请确认 depths 已上传：find '<root>' -path '*/depths/*.png' | wc -l",
              file=sys.stderr)
        return 1

    if args.dry_run:
        print("\n(dry-run，未写文件)")
        return 0

    csv_path = os.path.join(root, args.out_csv)
    with open(csv_path, "w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["source", "rel_path", "scene", "character", "radius_cm",
                    "touch_votes", "frames_used", "median_body_h", "in_planA", "reason"])
        for r in rows:
            w.writerow(["91", f"{r['batch']}/{r['case']}", r["scene"], r["char"],
                        r["radius"] if r["radius"] is not None else "",
                        r["votes"], r["n_used"], r["median_h"], r["keep"], r["reason"]])

    keep_path = os.path.join(root, args.out_keep)
    with open(keep_path, "w", encoding="utf-8", newline="\n") as f:
        for r in keep:
            f.write(f"{r['batch']}/{r['case']}\n")

    print(f"\n  ✅ 判定表: {csv_path}")
    print(f"  ✅ 保留清单: {keep_path}（{len(keep)} 行）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
