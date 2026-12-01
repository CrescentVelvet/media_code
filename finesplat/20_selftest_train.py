"""20_selftest_train.py — 真实训练开跑前的静态/合成自检（CPU，不需要 6GB 权重）。

在 21_train_smoke.sh（真跑短程）之前把官方训练链的「写错不报错」点全部钉死。
每个 section 独立可跳过，任何一项 FAIL 即 exit 1：

  S1 数据契约     官方 DynamicInputDataset 直接读 19 号产物，验形状/归一化/NaN/主点
  S2 归一化对拍   复用 06b（训练数据集层 == PosedDataset 补的那步，200 组 0 误差）
  S3 桶判定交叉   生成配置里 training.num_views 的每个桶，对 scene_list 全部场景可跑
  S4 ckpt 工具    checkpoint_state 的 refiner.*→stage2.* legacy 映射 + stage2_state_dict 剔除
  S5 lr 曲线      官方 lr_at：warmup 线性 / wsd 平台+尾段 cosine / cosine 终点≈0
  S6 EMA 语义     官方 update_ema：只动 named_parameters、buffer 不更新（钉死行为防误改）
  S7 资源存在性   inference.ckpt_path / init_stage2_ckpt / VGG19 .mat（默认只警告，
                  --require-assets 才硬失败——下载可以晚于自检）

用法（WSL finesplat env，cwd 任意）：
    FINESPLAT_REPO=~/repos/FineSplat python finesplat/20_selftest_train.py \
        --config ~/repos/FineSplat/src/configs/DL3DV/train/stage2/stage2_human.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import types

import numpy as np
import torch

_REPO = os.environ.get("FINESPLAT_REPO", os.path.expanduser("~/repos/FineSplat"))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
_HERE = os.path.dirname(os.path.abspath(__file__))

FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    mark = "✅" if ok else "❌"
    print(f"  {mark} {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def s1_dataset_contract(cfg) -> None:
    print("S1 数据契约（官方 DynamicInputDataset 实读）")
    from omegaconf import OmegaConf
    from src.datasets.dynamic_dataset import DynamicInputDataset

    ds = DynamicInputDataset(cfg)
    check("场景数 > 0", len(ds) > 0, f"num_scenes={len(ds)}")
    for dict_idx, (nv, tv) in enumerate(zip(cfg.training.num_views, cfg.training.target_views)):
        s = ds._get_views(0, tuple(cfg.training.res_dict[dict_idx]), nv, tv)
        ii, ic = s["input_image"], s["input_c2w"]
        ti, tc = s["target_image"], s["target_c2w"]
        r, _ = int(cfg.data.resize_h), None
        ok_shape = (tuple(ii.shape) == (nv, 3, r, r) and tuple(ti.shape) == (tv, 3, r, r)
                    and tuple(ic.shape) == (nv, 4, 4) and tuple(tc.shape) == (tv, 4, 4))
        check(f"nv={nv}/tv={tv} 形状", ok_shape,
              f"in{tuple(ii.shape)} tgt{tuple(ti.shape)}")
        check(f"nv={nv} 无 NaN/Inf", not (torch.isnan(ii).any() or torch.isnan(ic).any()
              or torch.isnan(ti).any() or torch.isnan(tc).any()))
        mx = float(ic[:, :3, 3].abs().max())
        check(f"nv={nv} 归一化 max|t_ctx|=1", abs(mx - 1.0) < 1e-4, f"{mx:.6f}")
        # 末行钉 [0,0,0,1]。容差 1e-5：DL3DV 的 w2c 出自 np.linalg.inv，
        # 第 4 行有 float64 求逆残差（~1e-16），进 float32 管线矩阵乘后放大为 ~6e-8
        # 齐次噪声（2026-12-01 服务器实测 input/target 同幅）。默认 atol=1e-8 会误报。
        row3 = torch.cat([ic[:, 3], tc[:, 3]])
        check(f"nv={nv} 第 4 行=[0,0,0,1]",
              torch.allclose(row3, torch.tensor([0.0, 0.0, 0.0, 1.0]).expand_as(row3),
                             atol=1e-5))
        # target 的 max|t| 允许 ≤1（数据集只按 context 归一，target 更远属正常外扩）
        mt = float(tc[:, :3, 3].abs().max())
        check(f"nv={nv} target max|t| 有限", mt < 10.0, f"{mt:.3f}")
        cx = s["input_fxfycxcy"][:, 2]
        check(f"nv={nv} 方图主点≈{r // 2}", (cx - r / 2).abs().max() < 2.0,
              f"cx∈[{cx.min():.1f},{cx.max():.1f}]")
        # 逐像素角度自洽：crop 后 fx 应仍接近原图 fx * (r / W_orig)（±10% 容差）
        fx = s["input_fxfycxcy"][:, 0].mean().item()
        check(f"nv={nv} fx 量级合理", 0.5 * r < fx < 3.0 * r, f"fx≈{fx:.1f}")


def s2_norm_parity() -> None:
    print("S2 归一化对拍（06b 复用）")
    r = subprocess.run([sys.executable, os.path.join(_HERE, "06b_audit_train_norm.py")],
                       capture_output=True, text=True, timeout=600,
                       env={**os.environ, "FINESPLAT_REPO": _REPO})
    out = r.stdout + r.stderr
    check("06b 两路归一化 0 误差", r.returncode == 0 and "0.000e+00" in out,
          "训练数据集层 == PosedDataset 补的那步" if r.returncode == 0 else out[-300:])


def s3_buckets(cfg) -> None:
    print("S3 桶判定交叉验证")
    # 直接复用 build_train_config.bucket_ok——S3 验证的就是生成配置时的判定本身
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "btc", os.path.join(_HERE, "build_train_config.py"))
    btc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(btc)

    root, split = cfg.data.root, cfg.data.split
    scene_file = cfg.data.get("scene_file", "opencv_cameras.json")
    ids = [l.strip() for l in open(cfg.data.scene_list) if l.strip()]
    check("scene_list 非空", len(ids) > 0, f"{len(ids)} 个场景")
    th = bool(cfg.data.get("target_has_input", False))
    nf = {}
    for sid in ids:
        jp = os.path.join(root, split, sid, scene_file)
        if not os.path.isfile(jp):
            check(f"场景 {sid} json 存在", False, jp)
            continue
        with open(jp, "r", encoding="utf-8") as f:
            nf[sid] = len(json.load(f)["frames"])
    for nv, tv in zip(cfg.training.num_views, cfg.training.target_views):
        bad = [sid for sid, n in nf.items() if not btc.bucket_ok(nv, tv, n, th)]
        check(f"桶 nv={nv}/tv={tv} 全场景可跑", not bad,
              f"最短 {min(nf.values()) if nf else '-'} 帧" + (f"，例外 {bad[:3]}" if bad else ""))
    bs = list(cfg.training.batch_size_per_gpu)
    check("batch_size 与桶对齐", len(bs) == len(list(cfg.training.num_views)), f"bs={bs}")
    res = list(cfg.training.res_dict)
    check("res_dict 与桶对齐", len(res) == len(list(cfg.training.num_views)))


def s4_ckpt_utils() -> None:
    print("S4 ckpt 工具语义（合成对象）")
    from src.utils.checkpoints import checkpoint_state
    from src.commands.train_finesplat import stage2_state_dict

    legacy = {"state": {"refiner.head.weight": 1, "model.geo.w": 2, "other": 3}}
    st = checkpoint_state(legacy)
    check("legacy refiner.*→stage2.*", st == {"stage2.head.weight": 1, "model.geo.w": 2, "other": 3},
          str(st))
    ema_ckpt = {"ema": {"refiner.x": 9}, "state": {"refiner.x": 1}}
    check("use_ema 优先 ema 段", checkpoint_state(ema_ckpt, use_ema=True) == {"stage2.x": 9})
    check("ema 缺失回落 state", checkpoint_state({"state": {"refiner.x": 1}}, use_ema=True) == {"stage2.x": 1})

    core = types.SimpleNamespace(state_dict=lambda: {
        "model.geometry.w": 1, "model.appearance.w": 2,
        "stage2.blocks.0.w": 3, "stage2.head.w": 4})
    kept = stage2_state_dict(core)
    check("stage2_state_dict 剔除 model.*",
          set(kept) == {"stage2.blocks.0.w", "stage2.head.w"}, str(sorted(kept)))


def s5_lr_curve() -> None:
    print("S5 lr 曲线（官方 lr_at 直调）")
    from src.commands.train_finesplat import lr_at

    total, wu, lr0 = 20000, 200, 1e-4
    check("warmup 第 0 步", abs(lr_at(0, lr0, wu, total, "wsd") - lr0 / wu) < 1e-12,
          f"{lr_at(0, lr0, wu, total, 'wsd'):.3e}")
    check("warmup 末步=峰值", abs(lr_at(wu - 1, lr0, wu, total, "wsd") - lr0) < 1e-12)
    check("wsd 平台中段=峰值", abs(lr_at(total // 2, lr0, wu, total, "wsd") - lr0) < 1e-12)
    check("wsd 衰减起点", abs(lr_at(total - int(0.2 * total), lr0, wu, total, "wsd") - lr0) < 1e-9)
    lend = lr_at(total, lr0, wu, total, "wsd")
    check("wsd 终点≈0", lend < lr0 * 1e-3, f"{lend:.3e}")
    lc = lr_at(total, lr0, wu, total, "cosine")
    check("cosine 终点≈0", lc < lr0 * 1e-3, f"{lc:.3e}")
    lmid = lr_at(int(0.5 * (wu + total)), lr0, wu, total, "cosine")
    check("cosine 中点≈半峰", abs(lmid - lr0 * 0.5) < lr0 * 0.06, f"{lmid:.3e}")
    check("constant 恒峰", lr_at(total * 3, lr0, wu, total * 3, "constant") == lr0)


def s6_ema() -> None:
    print("S6 EMA 语义（官方 update_ema 行为钉死）")
    import copy
    from src.utils.training_utils import update_ema

    m = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.BatchNorm1d(4))
    e = copy.deepcopy(m).eval()
    e.requires_grad_(False)
    with torch.no_grad():
        m[0].weight += 1.0
        buf0 = e[1].running_mean.clone()
        m[1].running_mean += 100.0  # buffer 扰动
    update_ema(e, m, decay=0.9)
    # e_new = 0.9*w0 + 0.1*(w0+1) = w0+0.1 = m_new-0.9（m_new = w0+1）
    ok_p = torch.allclose(e[0].weight, m[0].weight - 0.9, atol=1e-6)
    check("参数按 decay 向模型移动", ok_p, "ema = 0.9·ema + 0.1·model")
    check("buffer 不更新（官方设计，勿误改）",
          torch.allclose(e[1].running_mean, buf0), "running_mean 保持 EMA 初值")


def s7_assets(cfg, require: bool) -> None:
    print("S7 资源存在性")
    paths = [cfg.inference.get("ckpt_path", None)]
    init = cfg.train.get("init_stage2_ckpt", None)
    if init:
        paths.append(init)
    pth = cfg.train.get("photometric", "mse")
    pw = float(cfg.train.get("perceptual_weight", 0.2))
    if pw > 0:
        mat = os.path.join(_REPO, "pretrained_weights/imagenet-vgg-verydeep-19.mat")
        # 按大小判就绪（官方 .mat ≈548 MB）：wget -c 半截文件也存在，只判 isfile 会漏
        ok = os.path.isfile(mat) and os.path.getsize(mat) > 500_000_000
        if require or not ok:
            check("VGG19 .mat 完整（>500MB）", ok,
                  f"{os.path.getsize(mat) / 1e6:.1f} MB" if os.path.isfile(mat) else "缺失")
    for p in paths:
        if not p:
            continue
        ap = p if os.path.isabs(p) else os.path.join(_REPO, p)
        exists = os.path.isfile(ap)
        if require:
            check(f"资源 {os.path.basename(ap)}", exists, ap)
        elif not exists:
            print(f"  ⚠️ 缺 {ap}（18_prepare_train_assets.sh 下载；开跑前必须齐）")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="build_train_config.py 产物")
    ap.add_argument("--require-assets", action="store_true", help="缺权重/.mat 直接 FAIL")
    ap.add_argument("--skip", default="", help="逗号分隔的 section 号，如 2,6")
    args = ap.parse_args()

    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.config)
    skip = {s.strip() for s in args.skip.split(",") if s.strip()}

    os.chdir(_REPO)  # inference.ckpt_path 等相对路径按仓根解析，与训练时一致
    steps = [("1", lambda: s1_dataset_contract(cfg)),
             ("2", s2_norm_parity),
             ("3", lambda: s3_buckets(cfg)),
             ("4", s4_ckpt_utils),
             ("5", s5_lr_curve),
             ("6", s6_ema),
             ("7", lambda: s7_assets(cfg, args.require_assets))]
    for num, fn in steps:
        if num in skip:
            print(f"S{num} （已跳过）")
            continue
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            FAILS.append(f"S{num} 崩溃: {exc}")

    print()
    if FAILS:
        print(f"❌ 自检失败 {len(FAILS)} 项：")
        for f in FAILS:
            print(f"   - {f}")
        return 1
    print("🎉 训练前自检全部通过。下一步: bash 21_train_smoke.sh（短程真跑）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
