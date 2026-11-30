"""对官方仓做一次「论文 vs 代码」静态审计，全部判据都能回到具体 file:line。

动机：调研笔记里指出的坑（stage2 默认 patch_size=1024 会误导、scale_bias 必须与推理一致、
每 patch 高斯数必须是完全平方、贡献剪枝预算 10368、误差图必须 detach）都是「读代码不读
配置就会踩」的类型。复现前把它们固化成断言，比人工看一遍可靠。

用法：
    python 04_audit_repro.py [--repo ~/repos/FineSplat] [--config DL3DV/eval/6v/posed.yaml]
退出码非 0 表示有断言失败。
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import yaml

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"
rows: list[tuple[str, str, str, str]] = []


def check(name: str, ok: bool | None, detail: str, where: str) -> None:
    rows.append((name, PASS if ok else (SKIP if ok is None else FAIL), detail, where))


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("FINESPLAT_REPO", str(Path.home() / "repos/FineSplat")))
    ap.add_argument("--config", default="DL3DV/eval/6v/posed.yaml")
    args = ap.parse_args()

    repo = Path(args.repo)
    if not (repo / "src/model/stage1.py").exists():
        sys.exit(f"❌ 找不到官方仓: {repo}（先跑 00a_setup_env.sh）")
    cfg_path = repo / "src/configs" / args.config
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    m, g, d, inf, s2 = cfg["model"], cfg["model"]["gaussians"], cfg["data"], cfg["inference"], cfg["stage2"]
    stage1_src = text(repo / "src/model/stage1.py")
    stage2_src = text(repo / "src/model/stage2.py")
    prune_src = text(repo / "src/commands/eval_prune.py")
    ds_src = text(repo / "src/utils/dataset_utils.py")

    print(f"📄 官方仓: {repo}")
    print(f"📄 配置  : {cfg_path.relative_to(repo)}\n")

    # ── 1. 架构参数（论文 §4.1 / §8.1 / A.1）
    check("patch 边长 = 4", m["patch_size"] == 4, f"patch_size={m['patch_size']}", "config.model.patch_size")
    check("每 patch 4 个高斯", m["gaussians_per_patch"] == 4, f"gaussians_per_patch={m['gaussians_per_patch']}",
          "config.model.gaussians_per_patch")
    check("金字塔宽度 256/512/1024", [m["dim1"], m["dim2"], m["dim3"]] == [256, 512, 1024],
          f"{m['dim1']}/{m['dim2']}/{m['dim3']}", "config.model.dim1..3")
    check("Stage 1 head_dim = 64", m["head_dim"] == 64, f"head_dim={m['head_dim']}", "config.model.head_dim")
    check("层数 2/4/8（合计 14）", [m["stage1_nlayer"], m["stage2_nlayer"], m["stage3_nlayer"]] == [2, 4, 8],
          f"{m['stage1_nlayer']}/{m['stage2_nlayer']}/{m['stage3_nlayer']}", "config.model.stage*_nlayer")
    check("view-group 组大小 = 2", m["group_size"] == 2, f"group_size={m['group_size']}", "config.model.group_size")
    check("in_channels = 12（ray_o+ray_d+o×d+rgb）", m["in_channels"] == 12, f"in_channels={m['in_channels']}",
          "config.model.in_channels")

    # ── 2. 高斯属性（论文 §8.1）
    check("SH degree = 1（每通道 4 系数 → 颜色 12 维）", g["sh_degree"] == 1, f"sh_degree={g['sh_degree']}", "config.model.gaussians")
    check("opacity 与视角无关（degree 0）", g["opacity_degree"] == 0, f"opacity_degree={g['opacity_degree']}",
          "config.model.gaussians")
    expected_bias = -6.9 + math.log(4)
    check("scale_bias = -6.9 + ln4", abs(g["scale_bias"] - expected_bias) < 5e-4,
          f"{g['scale_bias']} vs {expected_bias:.4f}", "config.model.gaussians.scale_bias")
    check("scale_max = -1.2 / opacity_bias = 4.0", g["scale_max"] == -1.2 and g["opacity_bias"] == 4.0,
          f"{g['scale_max']} / {g['opacity_bias']}", "config.model.gaussians")
    check("max_dist = 500（sigmoid 深度尺度）", g["max_dist"] == 500.0, f"{g['max_dist']}",
          "config.model.gaussians.max_dist")
    per_unit = 1 + 2 + 3 * (g["sh_degree"] + 1) ** 2 + 3 + 4 + 1 * (g["opacity_degree"] + 1) ** 2
    head_formula = "(1 + 2 + self.color_dim + 3 + 4 + self.opacity_dim)"
    # 注意：调研笔记 §3.1 写「SH degree 1 → 16 维」「每高斯 27 维」，与源码不符。
    # color_dim = 3*(sh_degree+1)^2（stage1.py `self.color_dim = 3 * (self.sh_degree + 1) ** 2`），
    # degree 1 是每通道 4 个系数共 12 维，每高斯合计 23 维。审计以源码为准。
    check("高斯头每单元 23 维（SH1=12 而非 16）", per_unit == 23 and head_formula in stage1_src,
          f"推导={per_unit}", "src/model/stage1.py:810")

    # ── 3. Stage 2（论文 §5 / A.1）
    check("Stage 2 迭代 4 步", s2["num_steps"] == 4, f"num_steps={s2['num_steps']}", "config.stage2.num_steps")
    check("序列化窗口 S = 8（yaml 覆盖）", s2["network"]["patch_size"] == 8,
          f"network.patch_size={s2['network']['patch_size']}", "config.stage2.network.patch_size")
    default_window = '"patch_size": 1024,  # window = min(points per scene, patch_size)'
    check("代码默认 patch_size=1024（读源码必踩的坑）", default_window in stage2_src,
          "default_conf 写 1024，所有 yaml 覆盖成 8", "src/model/stage2.py:40")
    check("误差图复用 Stage 1 最细特征", s2["error"]["image_embed"] == "mvp_s1",
          f"image_embed={s2['error']['image_embed']}", "config.stage2.error.image_embed")
    check("误差图 stride = 4（56×56）", s2["error"]["stride"] == 4, f"stride={s2['error']['stride']}",
          "config.stage2.error.stride")
    check("可见性容差 ε = 0.15", '"occlusion_tol": 0.15' in stage2_src, "occlusion_tol",
          "src/model/stage2.py:49")
    check("Stage 2 注意力 head dim = 16（不是 64）",
          '"attn_channels": 256' in stage2_src and '"num_heads": 16' in stage2_src,
          "256/16 = 16", "src/model/stage2.py:38-39")
    check("体素网格 384³", '"grid_resolution": 384' in stage2_src, "grid_resolution", "src/model/stage2.py:43")
    check("误差图渲染必须 detach", "with_grad=False" in stage2_src and "RGB+ED" in stage2_src,
          "同一 step 先无梯度渲误差图，再另开可微渲染", "src/model/stage2.py:752-763")

    # ── 4. 约束与剪枝
    check("gaussians_per_patch 必须完全平方",
          "gaussians_per_patch must be a perfect square" in stage1_src, "两条 assert",
          "src/model/stage1.py:747-750")
    check("贡献剪枝预算 10368/视角", inf["prune_keep_per_view"] == [10368] and "10368" in prune_src,
          f"{inf['prune_keep_per_view']}", "config.inference.prune_keep_per_view + eval_prune.py:88")
    check("剪枝用 d(sum(render))/d(color) 打分", "torch.autograd.grad(render.sum(), colors)" in prune_src,
          "一次 backward 拿全部遮挡关系", "src/commands/eval_prune.py:60")
    check("评测分辨率 224", d["resize_h"] == 224 and d["resize_w"] == 224, f"{d['resize_h']}×{d['resize_w']}",
          "config.data.resize_h/w")

    # ── 5. 派生量：高斯数（用于和论文表 1 的 75K/151K/301K 对齐）
    per_view = (d["resize_h"] // m["patch_size"]) * (d["resize_w"] // m["patch_size"]) * m["gaussians_per_patch"]
    derived = {v: per_view * v for v in (6, 12, 24)}
    check("每视角 12,544 = 56×56×4", per_view == 12544, f"{per_view}", "由 config 推导")
    check("6v/12v/24v = 75K/151K/301K",
          [round(derived[v] / 1000) for v in (6, 12, 24)] == [75, 151, 301],
          f"{derived[6]}/{derived[12]}/{derived[24]}", "论文表 1 未剪枝行")
    check("剪枝预算 62K@6v 对齐 ZipSplat",
          10368 * 6 == 62208, f"{10368 * 6}", "论文 §8.3")

    # ── 6. 复现自建脚本的存在理由（位姿归一化会除零）
    check("官方数据集按 max|t| 归一化位姿（故需自建 pose-free 数据集）",
          "input_c2ws[:, :3, 3].abs().max()" in ds_src,
          "占位单位位姿会使该除法除零 → ext_dataset.py 绕过",
          "src/utils/dataset_utils.py:188")

    width = max(len(r[0]) for r in rows)
    for name, status, detail, where in rows:
        mark = {PASS: "✅", FAIL: "❌", SKIP: "⏭️"}[status]
        print(f"{mark} {name:<{width}}  {detail:<34} {where}")
    failed = sum(1 for r in rows if r[1] == FAIL)
    print(f"\n{'🎉 全部通过' if not failed else f'❌ {failed} 项不符'}（共 {len(rows)} 项）")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
