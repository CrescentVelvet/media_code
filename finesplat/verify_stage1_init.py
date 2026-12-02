# -*- coding: utf-8 -*-
"""verify_stage1_init.py —— Stage-1 初始化与模型接口验收（执行计划「初始化与模型」关）。

四项验证（twoxplat env，GPU 节点）：

A. 官方 stage1_224res.pt 结构解析：顶层键、model 键数、是否含 EMA/optimizer。
B. 1-b→c 直通：TwoExpertModel 构建 + load_ckpt(ckpt_1b)，捕获官方加载报告。
C. 官方权重 strict 对拍：TwoExpertModel.state_dict() vs 官方 model 权重
   - missing / unexpected / shape mismatch，按两级前缀聚合
   - 加载覆盖率 = 形状匹配键数 / 模型总键数
D. DA3 非空：pose_regressor backbone 参数范数 > 0 且与 da3_giant.safetensors
   键对应（prune 后剩余块）。
E. ckpt_1a 结构：顶层键、model 键数（1-a→b 转换在 1-b 加载时发生，
   转换对拍见 test_stage1c_conversion.py / 1-b 冒烟日志 All keys matched）。

用法：
  python verify_stage1_init.py --yaml <1c yaml> --official-ckpt <stage1_224res.pt> \
      --ckpt-1b <ckpt_1b pt> --ckpt-1a <ckpt_1a pt> --da3 <da3_giant.safetensors> \
      --out <report.json>
退出码 0 = 全部通过（C 的 missing/unexpected 需白名单人工确认时仍以 0 退出并标注）。
"""
import argparse
import collections
import importlib
import json
import sys

import torch
from omegaconf import OmegaConf


def agg_by_prefix(keys, depth=2):
    c = collections.Counter()
    for k in keys:
        parts = k.split(".")
        c[".".join(parts[:depth])] += 1
    return dict(sorted(c.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True,
                    help="2Xplat 仓路径（加入 sys.path 供 src.* 导入）")
    ap.add_argument("--yaml", required=True)
    ap.add_argument("--official-ckpt", required=True)
    ap.add_argument("--ckpt-1-b", dest="ckpt_1b", required=True)
    ap.add_argument("--ckpt-1-a", dest="ckpt_1a", required=True)
    ap.add_argument("--da3", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    report = {"pass": True, "checks": {}}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sys.path.insert(0, args.repo)

    # ---------- A. 官方 ckpt 结构 ----------
    print(f"[A] 加载官方 ckpt {args.official_ckpt} ...", flush=True)
    ckpt = torch.load(args.official_ckpt, map_location="cpu", weights_only=False)
    top = {k: type(v).__name__ for k, v in ckpt.items()} if isinstance(ckpt, dict) else {}
    # 官方 Stage-1 成品只存 EMA（顶层 {'ema': OrderedDict, 'step': int}）
    official_sd = None
    src_key = None
    for cand in ("model", "ema", "weights"):
        if isinstance(ckpt, dict) and isinstance(ckpt.get(cand), dict):
            official_sd, src_key = ckpt[cand], cand
            break
    if official_sd is None:
        official_sd, src_key = ckpt, "<整个文件>"
    report["checks"]["A_official_ckpt"] = {
        "top_level": top,
        "weights_source": src_key,
        "model_keys": len(official_sd),
        "has_ema": "ema" in top,
        "has_optimizer": "optimizer" in top,
        "step": ckpt.get("step") if isinstance(ckpt, dict) else None,
    }
    print(f"    顶层 {top}，权重取自 '{src_key}'，键 {len(official_sd)}", flush=True)

    # ---------- B. 构建模型 + 1-b→c 直通 ----------
    print("[B] 构建 TwoExpertModel + load_ckpt(ckpt_1b) ...", flush=True)
    cfg = OmegaConf.load(args.yaml)
    cfg.model.mvp_weights_path = args.ckpt_1b
    module_path, class_name = cfg.model.class_name.rsplit(".", 1)
    ModelClass = importlib.import_module(module_path).__dict__[class_name]
    model = ModelClass(cfg).to(device)
    load_msg = model.load_ckpt(args.ckpt_1b)
    report["checks"]["B_load_ckpt_1b_to_1c"] = {"message": str(load_msg)[:2000]}
    print(f"    {str(load_msg)[:300]}", flush=True)

    # ---------- C. 官方权重 strict 对拍 ----------
    print("[C] 官方权重 vs TwoExpertModel.state_dict() ...", flush=True)
    my_sd = model.state_dict()
    my_keys = set(my_sd)
    off_keys = set(official_sd)
    missing = sorted(my_keys - off_keys)      # 模型有、官方无
    unexpected = sorted(off_keys - my_keys)   # 官方有、模型无
    shape_bad = sorted(
        k for k in my_keys & off_keys
        if tuple(my_sd[k].shape) != tuple(official_sd[k].shape)
    )
    matched = (my_keys & off_keys) - set(shape_bad)
    cov = len(matched) / max(len(my_keys), 1)
    report["checks"]["C_official_strict"] = {
        "model_total_keys": len(my_keys),
        "official_total_keys": len(off_keys),
        "matched_shape_ok": len(matched),
        "coverage": round(cov, 6),
        "missing_count": len(missing),
        "missing_by_prefix": agg_by_prefix(missing),
        "missing_sample": missing[:15],
        "unexpected_count": len(unexpected),
        "unexpected_by_prefix": agg_by_prefix(unexpected),
        "unexpected_sample": unexpected[:15],
        "shape_mismatch_count": len(shape_bad),
        "shape_mismatch": {k: [list(my_sd[k].shape), list(official_sd[k].shape)]
                           for k in shape_bad[:15]},
    }
    print(f"    覆盖 {cov*100:.2f}%  missing {len(missing)}  unexpected {len(unexpected)}"
          f"  shape mismatch {len(shape_bad)}", flush=True)

    # ---------- D. DA3 非空 + safetensors 对应 ----------
    print("[D] DA3 backbone 非空 + safetensors 键对应 ...", flush=True)
    from safetensors import safe_open

    # safetensors 键 = pose_regressor 内部命名（'model.backbone.pretrained.blocks.*'），
    # 模型侧多一层 'pose_regressor.' 前缀
    prefix = "pose_regressor."
    bb_params = {k: v for k, v in model.named_parameters()
                 if k.startswith(prefix + "model.backbone.pretrained.")}
    zero_norm = [k for k, v in bb_params.items() if v.detach().float().norm().item() == 0.0]
    with safe_open(args.da3, framework="pt") as f:
        da_keys = set(f.keys())
    hit = [k for k in bb_params if k[len(prefix):] in da_keys]
    unmatched_sample = [k for k in bb_params if k[len(prefix):] not in da_keys][:8]
    report["checks"]["D_da3_nonempty"] = {
        "backbone_param_count": len(bb_params),
        "zero_norm_params": zero_norm[:10],
        "zero_norm_count": len(zero_norm),
        "matched_in_safetensors": len(hit),
        "coverage": round(len(hit) / max(len(bb_params), 1), 6),
        "unmatched_sample": unmatched_sample,
    }
    da_ok = not zero_norm and len(hit) == len(bb_params)
    report["checks"]["D_da3_nonempty"]["pass"] = da_ok
    print(f"    backbone 参数 {len(bb_params)}，零范数 {len(zero_norm)}，"
          f"safetensors 对应 {len(hit)}/{len(bb_params)}", flush=True)

    # ---------- E. ckpt_1a 结构 ----------
    print("[E] ckpt_1a 结构 ...", flush=True)
    c1a = torch.load(args.ckpt_1a, map_location="cpu", weights_only=False)
    top1a = {k: type(v).__name__ for k, v in c1a.items()} if isinstance(c1a, dict) else {}
    m1a = c1a.get("model", c1a)
    report["checks"]["E_ckpt_1a"] = {
        "top_level": top1a,
        "model_keys": len(m1a) if isinstance(m1a, dict) else None,
        "has_optimizer": "optimizer" in top1a,
        "has_scheduler": "scheduler" in top1a,
    }
    print(f"    顶层 {top1a}，model 键 {report['checks']['E_ckpt_1a']['model_keys']}",
          flush=True)

    # ---------- 总结 ----------
    c = report["checks"]
    report["pass"] = (
        c["D_da3_nonempty"]["pass"]
        and c["C_official_strict"]["shape_mismatch_count"] == 0
        and c["C_official_strict"]["coverage"] > 0.95
    )
    report["note"] = ("missing/unexpected 是否全属阶段接口白名单需人工核对分组；"
                      "coverage<100% 的主要来源见 missing_by_prefix。")
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(f"\n{'🎉 PASS' if report['pass'] else '⚠️ 有未过项'} → {args.out}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
