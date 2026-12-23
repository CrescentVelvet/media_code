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

多份清单（E6-2 v3，2026-12-23）：每份清单一个 --part，格式 name=list路径:占比（占比不必和为 1，自动归一化；
只重复、不抽样——每份清单的行至少出现一次，小清单按比例多重复几遍）：
  python finesplat/92_build_mix_list.py \
    --part dl3dv=dl3dv_960_fs/dl3dv_train.txt:0.70 \
    --part ue=ue_fs/lists/train.txt:0.15 \
    --part hypersim=hypersim_fs/lists/train.txt:0.075 \
    --part wildrgbd=wildrgbd_fs/lists/train.txt:0.075 \
    --out lists/train_mix_e6_2B.txt
  输出每份清单的重复倍数与实际占比；--check 抽查前 N 行 json 是否存在。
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
    ap = argparse.ArgumentParser(description="E6 混合清单：两源（旧接口）或多源 --part（E6-2 v3）")
    ap.add_argument("--dl3dv", default="", help="[旧接口] DL3DV train 清单（相机 json 绝对路径，无深度）")
    ap.add_argument("--hypersim", default="", help="[旧接口] 81 号 lists/train.txt（相对路径自动转绝对）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hs-frac", type=float, default=0.5, help="Hypersim 行占比（=样本占比），默认 0.5")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--check", type=int, default=20, help="抽查前 N 行 json 是否存在（0 关闭）")
    ap.add_argument("--part", action="append", default=[], metavar="NAME=LIST:FRAC",
                    help="多源模式：每份清单一个，可重复；占比自动归一化。给了 --part 时忽略 --dl3dv/--hypersim/--hs-frac")
    args = ap.parse_args()

    # ── 解析成统一的 (name, rows, frac) 列表：旧接口两源 / 新接口多源 ──
    parts = []          # [(name, rows, frac)]
    if args.part:
        names = set()
        for spec in args.part:
            try:
                name, rest = spec.split("=", 1)
                path, frac_s = rest.rsplit(":", 1)
                frac = float(frac_s)
            except ValueError:
                print(f"❌ --part 格式应为 name=list:frac，收到 {spec!r}"); return 1
            if not name or name in names:
                print(f"❌ --part 名称为空或重复：{spec!r}"); return 1
            names.add(name)
            if not os.path.isfile(path):
                print(f"❌ 清单不存在：{path}"); return 1
            rows = read_list(path)
            if not rows:
                print(f"❌ 清单为空：{path}"); return 1
            if frac <= 0:
                print(f"❌ --part 占比必须 > 0：{spec!r}"); return 1
            parts.append((name, rows, frac))
        total_f = sum(f for _, _, f in parts)
        parts = [(n, r, f / total_f) for n, r, f in parts]
        print("📋 多源模式：" + "，".join(f"{n} {len(r)} 行@{f:.3f}" for n, r, f in parts))
    else:
        if not (args.dl3dv and args.hypersim):
            print("❌ 旧接口需要 --dl3dv 与 --hypersim；多源请用 --part name=list:frac"); return 1
        if not (0.0 < args.hs_frac < 1.0):
            print("❌ --hs-frac 必须在 (0,1)"); return 1
        dl = read_list(args.dl3dv)
        hs = read_list(args.hypersim)
        if not dl or not hs:
            print("❌ 有一份清单为空"); return 1
        parts = [("DL3DV", dl, 1 - args.hs_frac), ("Hypersim", hs, args.hs_frac)]
        print(f"📋 DL3DV {len(dl)} 行，Hypersim {len(hs)} 行；目标 Hypersim 占比 {args.hs_frac:.2f}")

    # ── 覆盖优先的过采样：公共单位 U = max_i(n_i / f_i)，每份目标 target_i = f_i·U ≥ n_i ──
    #     整数部分 = 整倍重复；小数部分 = 按种子随机追加该比例的行（覆盖不变：每行至少出现一次，
    #     追加行相当于权重 2）。这样占比误差从「每份清单 1 行的量化」降到 ≈0，又不需要对大清单抽样。
    rng_rep = random.Random(args.seed + 1)
    unit = max(len(r) / f for _, r, f in parts)
    scaled = []
    for name, rows, f in parts:
        target = f * unit
        reps = max(1.0, target / len(rows))
        full = int(reps)
        frac = reps - full
        extra = rng_rep.sample(rows, int(round(frac * len(rows)))) if frac > 1e-9 else []
        out_rows = rows * full + extra
        scaled.append((name, out_rows, reps))
        print(f"   {name:10s} {len(rows):>6} 行 × {reps:.2f} → {len(out_rows)} 行"
              f"（整倍 {full} + 追加 {len(extra)}；目标 ≈{int(round(target))}）")
    total = sum(len(r) for _, r, _ in scaled)
    for name, r, _ in scaled:
        print(f"   实际 {name} 占比 {len(r) / total:.3f}")

    rng = random.Random(args.seed)
    mix = [line for _, r, _ in scaled for line in r]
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
