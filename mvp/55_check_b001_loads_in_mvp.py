#!/usr/bin/env python3
"""55: 验证 B001 能否零改动加载进 MVP `MVPModel`（0-c 的决定性测试）。

背景：B001 的 163 个非 loss 键实测为
  stage1(16) stage2(32) stage3(64) merge_block1/2 resize_block1/2 dpt_head(37)
  image_tokenizer(2) gaussian_decoder(2) register_token_init(1) _image_offset_version(1)
**没有任何 DA3 / pose_regressor / geometry 键**。而 `MVPModel` 的结构恰好是这一组，
`stage1.Stage1Model` 则是这一组 **+ DA3**。所以：

  若 B001 → MVPModel 全部命中且 0 缺失 / 0 shape 不匹配，则 0-c 不需要改模型代码，
  只需要改 config（train_stage=1、448²、resize_cover、freeze_prev=false）。

本脚本只做**结构性**验证（构建 + load_state_dict），不跑前向，CPU 即可。
注意：`model.loss` 依赖配置，若 import 失败会明确报出，不静默跳过。

用法（WSL，MVP env）：
  python /mnt/c/code/media_code/mvp/55_check_b001_loads_in_mvp.py \
      --mvp /mnt/c/code/MVP --ckpt /mnt/d/wheel/finesplat/finesplat_448res_hr_stage1_B001.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mvp", default="/mnt/c/code/MVP")
    ap.add_argument("--ckpt", default="/mnt/d/wheel/finesplat/finesplat_448res_hr_stage1_B001.pt")
    ap.add_argument("--size", type=int, default=448)
    ap.add_argument("--out", default="", help="可选：把结论写成 json")
    a = ap.parse_args()

    sys.path.insert(0, a.mvp)
    import torch
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(os.path.join(a.mvp, "configs", "train_stage3.yaml"))
    # 尝试对齐 B001：448²、cover 口径、Prope 按 resize_w/h 参数化、不冻结
    cfg.data.resize_h = a.size
    cfg.data.resize_w = a.size
    cfg.data.square_crop = True
    cfg.data.resize_cover = True
    cfg.model.freeze_prev = False
    cfg.training.train_stage = 1
    # 占位清单，__init__ 要读
    listp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_tmp_empty.txt")
    with open(listp, "w", encoding="utf-8", newline="\n") as f:
        f.write("")
    cfg.data.data_path = listp

    print("🚀 [1] 构建 MVPModel（train_stage=1, 448², freeze_prev=False）")
    from model.mvp import MVPModel
    model = MVPModel(cfg)
    own = model.state_dict()
    print(f"   模型 state_dict 键数: {len(own)}")

    # Prope 网格自检：train_stage==1 时应按 resize_w/h 算
    px2 = getattr(model.attention2, "patches_x", None)
    py2 = getattr(model.attention2, "patches_y", None)
    px3 = getattr(model.attention3, "patches_x", None)
    print(f"   attention2 网格: {px2}x{py2}（期望 448//16=28）")
    print(f"   attention3 网格: {px3}（期望 448//32=14）")

    print("\n🚀 [2] 加载 B001")
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    b001 = ck["model"]
    b001_app = {k: v for k, v in b001.items() if not k.startswith("loss_computer")}
    b001_loss = {k: v for k, v in b001.items() if k.startswith("loss_computer")}
    print(f"   B001 appearance 键: {len(b001_app)}  loss 键: {len(b001_loss)}")

    own_keys = set(own)
    app_keys = set(b001_app)
    missing = sorted(app_keys - own_keys)          # B001 有、模型无 → 严重
    unexpected = sorted(own_keys - app_keys - {k for k in own_keys if k.startswith("loss_computer")})
    shape_bad = []
    for k in sorted(app_keys & own_keys):
        if tuple(own[k].shape) != tuple(b001_app[k].shape):
            shape_bad.append((k, tuple(own[k].shape), tuple(b001_app[k].shape)))

    print("\n🚀 [3] 逐键比对")
    fails = []

    def chk(name, cond, detail=""):
        print(f"  {'✅' if cond else '❌'} {name}{('  ' + detail) if detail else ''}")
        if not cond:
            fails.append(name)

    chk("appearance 键全部在模型中（missing=0）", len(missing) == 0,
        f"missing={len(missing)}" + (f" 例: {missing[:3]}" if missing else ""))
    chk("shape 无不匹配", len(shape_bad) == 0,
        f"{len(shape_bad)}" + (f" 例: {shape_bad[:2]}" if shape_bad else ""))
    print(f"  ℹ️ 模型多出的非 loss 键: {len(unexpected)}"
          + (f"  例: {unexpected[:5]}" if unexpected else ""))

    # 真正 load（strict=False），统计未加载项
    print("\n🚀 [4] load_state_dict(strict=False) 实测")
    sd_app = {k: v for k, v in b001_app.items()}
    ret = model.load_state_dict(sd_app, strict=False)
    print(f"   missing_keys: {len(ret.missing_keys)}"
          + (f"  例: {ret.missing_keys[:5]}" if ret.missing_keys else ""))
    print(f"   unexpected_keys: {len(ret.unexpected_keys)}"
          + (f"  例: {ret.unexpected_keys[:5]}" if ret.unexpected_keys else ""))
    # missing 里允许有 loss_computer（B001 的 loss 未传）
    miss_nonloss = [k for k in ret.missing_keys if not k.startswith("loss_computer")]
    chk("加载后无非 loss 缺失键", len(miss_nonloss) == 0,
        f"{len(miss_nonloss)}" + (f" 例: {miss_nonloss[:5]}" if miss_nonloss else ""))
    chk("加载后无 unexpected 键", len(ret.unexpected_keys) == 0,
        f"{len(ret.unexpected_keys)}")

    print("\n🚀 [5] 权重值抽查（确认不是空加载）")
    for k in ("stage3.7.mlp.c_proj.weight", "gaussian_decoder.1.weight",
              "dpt_head.scratch.output_conv2.weight"):
        if k in b001_app and k in own:
            d = float((model.state_dict()[k].float() - b001_app[k].float()).abs().max())
            print(f"   {k}: max|Δ|={d:g}")

    print("\n" + "=" * 62)
    if fails:
        print(f"❌ {len(fails)} 项未通过：")
        for f in fails:
            print(f"   - {f}")
        code = 1
    else:
        print("🎉 B001 可零改动加载进 MVPModel：0-c 只需改 config，不改模型代码")
        code = 0

    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"ok": code == 0,
                       "missing_app": missing[:20], "n_missing_app": len(missing),
                       "shape_mismatch": shape_bad[:10], "n_shape_bad": len(shape_bad),
                       "unexpected_nonloss": unexpected[:20],
                       "load_missing_nonloss": miss_nonloss[:20],
                       "prope_grid": [px2, py2, px3]}, f, ensure_ascii=False, indent=1)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
