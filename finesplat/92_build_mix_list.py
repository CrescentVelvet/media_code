#!/usr/bin/env python3
"""92_build_mix_list.py —— E6 混合臂训练清单：DL3DV（无深度）+ Hypersim（有深度）合并为一个 list。

背景（2026-12-18 黄区全量结果）：E6-pure（纯 Hypersim 续训）几何改善（target 深度 −33%、
DL3DV 一致性 −32%）但 DL3DV PSNR −2.6 dB（外观遗忘）。按方案 §4.2 转混合臂：两份清单合并，
DL3DV 样本无 depth_path → valid 全 0 → 深度 loss 只作用在 Hypersim 样本（§3.2「无深度样本跳过」）。

做三件事：
  1. 把两份清单的行解析成**绝对路径**（81 号的 Hypersim 清单是相对路径，合并后基准目录会变）；
  2. 按目标比例 `--hs-frac`（Hypersim 占比，默认 0.5）**重复采样较小的一方**（数据集按清单行均匀
     抽场景，行数比 = 样本比）；重复行 = 该轨迹被抽中的权重变大，不改数据；
  3. 固定种子打乱后写出（无注释行——2Xplat `_load_scene_paths` 逐行 readlines，不保证跳过 #）。

用法：
  python finesplat/92_build_mix_list.py \
    --dl3dv $(dirname "$HISI_B200_CODE_ROOT")/dl3dv_960_fs/dl3dv_train.txt \
    --hypersim ~/w00950754/dataset/Hypersim_e6_converted/lists/train.txt \
    --out ~/w00950754/dataset/Hypersim_e6_converted/lists/train_mix.txt --hs-frac 0.5
"""
import argparse
import os
import random
import sys


def read_list(path: str) -> list:
    base = os.path.dirname(os.path.abspath(path))
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            out.append(line if os.path.isabs(line) else os.path.normpath(os.path.join(base, line)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="E6 混合臂清单：DL3DV + Hypersim")
    ap.add_argument("--dl3dv", required=True, help="DL3DV train 清单（相机 json 绝对路径，无深度）")
    ap.add_argument("--hypersim", required=True, help="81 号 lists/train.txt（相对路径自动转绝对）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hs-frac", type=float, default=0.5, help="Hypersim 行占比（=样本占比），默认 0.5")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--check", type=int, default=20, help="抽查前 N 行 json 是否存在（0 关闭）")
    args = ap.parse_args()

    dl = read_list(args.dl3dv)
    hs = read_list(args.hypersim)
    print(f"📋 DL3DV {len(dl)} 行，Hypersim {len(hs)} 行；目标 Hypersim 占比 {args.hs_frac:.2f}")
    if not dl or not hs:
        print("❌ 有一份清单为空"); return 1
    if not (0.0 < args.hs_frac < 1.0):
        print("❌ --hs-frac 必须在 (0,1)"); return 1

    # 重复较小一方，使行数比达到目标比例
    # 目标：n_hs / (n_hs + n_dl) = f  →  n_hs = f/(1-f) * n_dl
    if len(hs) / (len(hs) + len(dl)) < args.hs_frac:
        target_hs = int(round(args.hs_frac / (1 - args.hs_frac) * len(dl)))
        reps = max(1, -(-target_hs // len(hs)))        # ceil
        hs = hs * reps
        print(f"   Hypersim 重复 {reps}× → {len(hs)} 行")
    else:
        target_dl = int(round((1 - args.hs_frac) / args.hs_frac * len(hs)))
        reps = max(1, -(-target_dl // len(dl)))
        dl = dl * reps
        print(f"   DL3DV 重复 {reps}× → {len(dl)} 行")
    frac = len(hs) / (len(hs) + len(dl))
    print(f"   实际 Hypersim 占比 {frac:.3f}（{len(hs)}/{len(hs) + len(dl)}）")

    rng = random.Random(args.seed)
    mix = hs + dl
    rng.shuffle(mix)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(mix) + "\n")
    print(f"✅ 已写 {args.out}（{len(mix)} 行）")

    if args.check:
        bad = [p for p in mix[:args.check] if not os.path.isfile(p)]
        if bad:
            print(f"❌ 前 {args.check} 行有 {len(bad)} 个 json 不存在，例如 {bad[0]}"); return 1
        print(f"✅ 前 {args.check} 行 json 均存在")
    print("MIX_LIST_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
