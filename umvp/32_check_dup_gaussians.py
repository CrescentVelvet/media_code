#!/usr/bin/env python3
"""检查补帧产生的重复视角，是否真的产出重复高斯。

关键问题：若 6 个 all_dup 副本产出与末帧**逐位相同**的高斯，
那等价于同一批高斯被叠加绘制 6 次，alpha 混合 1-(1-a)^6 会明显过曝，
补帧就不是「无信息的冗余」而是**主动降质**。

用法（umvp env）：python umvp/32_check_dup_gaussians.py --case case1
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DS = Path("/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")
UMVP_REPO = Path.home() / "repos/UMVP"
UMVP_W = Path("/mnt/d/wheel/umvp/umvp_960x540.pt")
RS = 704
PER_VIEW = 960 * 544


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="case1,case6,case10")
    a = ap.parse_args()

    u11 = load_mod("u11", HERE / "11_infer_case.py")
    o27 = load_mod("o27", HERE / "27_eval_fair_704.py")
    import re

    def find_case(cn: str) -> Path:
        num = cn[4:] if cn.startswith("case") else cn
        pat = re.compile(rf"^case{re.escape(str(num))}_")
        for d in sorted(DS.iterdir()):
            if d.is_dir() and pat.match(d.name):
                return d
        raise SystemExit(f"找不到 case{num}")

    print("🚀 加载 U-MVP")
    model, cfg = u11.build_model(UMVP_REPO, UMVP_REPO / "configs/inference.yaml", UMVP_W)

    for cn in [x.strip() for x in a.cases.split(",") if x.strip()]:
        case_dir = find_case(cn)
        print(f"\n{'='*66}\n📁 {case_dir.name}")
        base = o27.base_case(case_dir, u11)

        # all_dup 到 16：槽位 10..15 是末帧(索引9)的副本
        idx = list(range(10)) + [9] * 6
        imgs = torch.stack([base["canvas"][i].clone() for i in idx])
        KI = torch.from_numpy(np.asarray(base["intrs_canvas"][idx], np.float32))
        CI = torch.from_numpy(np.asarray(base["c2ws"][idx], np.float64)).float()
        i_c2w, _ = u11.normalize_c2w(CI, CI.clone())

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            g = model.predict_gaussians(imgs.unsqueeze(0).cuda(), KI.unsqueeze(0).cuda(),
                                        i_c2w.unsqueeze(0).cuda())
        xyz = g["xyz"][0].float()          # (N, 3)
        opac = g["opacity"][0].float()     # (N, K, 1)
        N = xyz.shape[0]
        print(f"  总高斯 {N:,}（{N//PER_VIEW} 视角 × {PER_VIEW:,}）")

        # 按视角切块，比较第 9 块（末帧真实）与第 10..15 块（副本）
        blk = xyz.view(len(idx), PER_VIEW, 3)
        ref = blk[9]
        for slot in range(10, 16):
            d_xyz = (blk[slot] - ref).abs().max().item()
            same = torch.equal(blk[slot], ref)
            print(f"    槽位{slot:2d} vs 末帧真实(9): max|Δxyz| = {d_xyz:.3e}  逐位相同={same}")

        # 若逐位相同，数一下「完全重合的高斯」有多少
        # 以 xyz 四舍五入到 1e-4 做去重
        key = (blk.view(len(idx), PER_VIEW, 3) * 1e4).round().to(torch.int64)
        flat = key.view(-1, 3)
        uniq = torch.unique(flat, dim=0).shape[0]
        print(f"  去重后唯一位置数 {uniq:,} / 总数 {N:,} = {uniq/N*100:.1f}%")
        print(f"  重复高斯 {N-uniq:,}（{(N-uniq)/N*100:.1f}%）")

        # 结论性检查：末帧真实块内部的相邻高斯是否本来就有重复（前馈每像素一个，不该重复）
        k9 = (blk[9] * 1e4).round().to(torch.int64)
        u9 = torch.unique(k9, dim=0).shape[0]
        print(f"  单视角内部唯一率 {u9:,}/{PER_VIEW:,} = {u9/PER_VIEW*100:.1f}%（应≈100%）")

        del g, xyz, opac, blk, key, flat
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
