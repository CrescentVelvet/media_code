"""从官方 `finesplat_224res.pt` 抽出 Stage 1 权重，做出「只用 Stage 1」的 ckpt。

官方 README 给的两条控制组路线是：
  * Stage 1 单独评测：`inference.checkpoint.ckpt_path=null inference.ckpt_path=<stage1_224res.pt>`
  * 完整模型：`inference.checkpoint.ckpt_path=<finesplat_224res.pt>`

我们只下了前者里没有的 `finesplat_224res.pt`（Stage 1 + Stage 2），而它的 `ema` 里 Stage 1
的权重带 `model.` 前缀（`FineSplat` 把 Stage 1 注册成子模块 `self.model`）。直接用
`Stage1Model.load_ckpt()` 读这个文件会因为键名不匹配而**静默加载不到任何权重**
（`strict=False`），所以这里显式剥前缀另存一份。

剥出来的 Stage 1 是端到端微调后的版本，正好是「同一 Stage 1、只去掉 Stage 2」的干净对照。

用法：
  python finesplat/09_make_stage1_ckpt.py \
      --ckpt ~/model/finesplat/finesplat_224res.pt \
      --out  ~/model/finesplat/stage1_from_finesplat_224res.pt
"""
from __future__ import annotations

import argparse
import os

import torch

STAGE2_PREFIXES = ("stage2.", "error.", "lifter.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, help="官方 finesplat_224res.pt")
    ap.add_argument("--out", required=True, help="输出 Stage-1-only ckpt 路径")
    ap.add_argument("--force", action="store_true", help="目标已存在时覆盖")
    args = ap.parse_args()

    out = os.path.abspath(os.path.expanduser(args.out))
    if os.path.exists(out) and not args.force:
        print(f"⏭  已存在，跳过：{out}（要重做加 --force）")
        return

    ckpt = torch.load(os.path.abspath(os.path.expanduser(args.ckpt)),
                      map_location="cpu", weights_only=False)
    state = ckpt.get("ema") or ckpt.get("state") or ckpt
    stage1 = {k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}
    if not stage1:
        raise SystemExit(f"❌ {args.ckpt} 里没有 model.* 键，无法抽取 Stage 1")

    kept = sorted({k.split(".")[0] for k in state} - {"model"} - {p.rstrip(".") for p in STAGE2_PREFIXES})
    print(f"源 ckpt：{len(state)} 个张量，step={ckpt.get('step')}")
    print(f"抽出 Stage 1：{len(stage1)} 个张量")
    print(f"丢弃 Stage 2 侧：{[p.rstrip('.') for p in STAGE2_PREFIXES]}")
    if kept:
        print(f"⚠️  未归类的顶层键（原样丢弃）：{kept}")

    # 官方 load_ckpt 读的是 checkpoint["ema"]，这里保持同构，方便直接接 inference.ckpt_path
    torch.save({"ema": stage1, "step": ckpt.get("step")}, out)
    size_gib = os.path.getsize(out) / 2**30
    print(f"✅ 写入 {out}（{size_gib:.2f} GiB）")


if __name__ == "__main__":
    main()
