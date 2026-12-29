#!/usr/bin/env python3
"""13b_build_run_yaml.py — 从机器无关的实验 yaml 生成一次运行的 yaml，并跑 01g 断言。

把 yellow_hisi_b200/15_formal_85k.sh 里内嵌的 yaml 生成逻辑抽成通用脚本（机器无关），
供 canada_h100/61–63 号（E8，蓝区 H100）使用；黄区 14/15 号保持原样不动。

做的事（与 15 号 heredoc 同语义）：
  1. 覆写运行期键：data_path / mvp_weights_path / checkpoint_dir / api_key_path /
     class_name / stop_steps / checkpoint_every / batch_size_per_gpu
  2. 可选覆写：lr / warmup / target_frame_select_type / perceptual_loss_weight
  3. 启动语义：--resume 0 → resume_ckpt="" + reset_training_state=true，且 checkpoint_dir
     必须为空（官方 `resume_ckpt or checkpoint_dir` 会 fallback 误加载旧模型）；
     --resume 1 → resume_ckpt=checkpoint_dir + reset_training_state=false，且目录里必须有 .pt
  4. 可选硬断言：--expect-opacity-bias / --expect-scale-bias（E8 用它锁住 +4.0 / -5.5137）
  5. 调 01g_check_exp448_2xplat_config.py，按 yaml 里的 res / gpp 自动传 --expect-res / --expect-gpp

用法：
  python 13b_build_run_yaml.py --src <实验 yaml> --dst <运行 yaml> \
      --data-list <清单> --init-ckpt <E3 C80K> --ckpt-dir <ckpt 目录> \
      --api-keys <api_keys.yaml> --stop-steps 120000 --ckpt-every 2000 --batch 1
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import subprocess
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))


def _setk(txt: str, key: str, val) -> str:
    """覆写唯一键（`key:` 行整行替换）。恰好 1 处，否则源配置结构变了，直接失败。"""
    new, n = re.subn(rf"(?m)^(\s*{key}:\s*).*$", lambda m: m.group(1) + str(val), txt)
    if n != 1:
        raise SystemExit(f"❌ 键 {key} 期望出现 1 次，实际 {n} 次 —— 源配置结构变了？")
    return new


def _getk(txt: str, key: str) -> str:
    m = re.search(rf"(?m)^\s*{key}:\s*(.+?)\s*(?:#.*)?$", txt)
    if not m:
        raise SystemExit(f"❌ yaml 里找不到键 {key}")
    return m.group(1).strip().strip('"').strip("'")


def main() -> int:
    ap = argparse.ArgumentParser(description="生成运行 yaml 并跑 01g 断言")
    ap.add_argument("--src", required=True, help="机器无关的实验 yaml")
    ap.add_argument("--dst", required=True, help="运行 yaml 落点")
    ap.add_argument("--data-list", required=True, help="相机 json 绝对路径清单")
    ap.add_argument("--init-ckpt", required=True, help="mvp_weights_path（只取 ema 权重的起点）")
    ap.add_argument("--ckpt-dir", required=True, help="checkpoint_dir")
    ap.add_argument("--api-keys", required=True, help="api_keys.yaml 落点（离线 wandb 占位）")
    ap.add_argument("--stop-steps", required=True, type=int)
    ap.add_argument("--ckpt-every", required=True, type=int)
    ap.add_argument("--batch", required=True, type=int, help="batch_size_per_gpu（单桶）")
    ap.add_argument("--resume", default="0", choices=["0", "1"],
                    help="0=首次启动（只取权重，步数从 0）/ 1=断点恢复（接着步数走）")
    ap.add_argument("--lr", default="", help="覆写 training.lr（空=保持源值）")
    ap.add_argument("--warmup", default="", help="覆写 training.warmup（空=保持源值）")
    ap.add_argument("--target-select", default="", help="覆写 data.target_frame_select_type")
    ap.add_argument("--train-steps", default="", help="覆写 training.train_steps（cosine horizon；E6-2 分段 60K 用。空=保持源值）")
    ap.add_argument("--depth-w", default="", help="覆写 training.depth_loss_weight（E6 深度监督；空=保持源值）")
    ap.add_argument("--a5-target-depth-w", default="", help="覆写 A5 target rendered depth 系数")
    ap.add_argument("--a5-coverage-w", default="", help="覆写 A5 surface coverage 系数")
    ap.add_argument("--a5-chamfer-w", default="", help="覆写 A5 bidirectional Chamfer 系数")
    ap.add_argument("--a6-manifest", default="", help="覆写 data.a6_manifest（A6 动态采样清单）")
    ap.add_argument("--a6-input-distance-w", default="", help="覆写 A6 input distance 系数")
    ap.add_argument("--a6-target-depth-w", default="", help="覆写 A6 target rendered depth 系数")
    ap.add_argument("--a6-coverage-w", default="", help="覆写 A6 coverage 系数")
    ap.add_argument("--a6-chamfer-w", default="", help="覆写 A6 Chamfer 系数")
    ap.add_argument("--a6-init-ckpt", default="", help="A6 起点 EMA 路径（写进 training.a6_init_ckpt 供指纹使用；默认=--init-ckpt）")
    ap.add_argument("--a6-calibration-file", default="", help="锁定的 A6 标定 JSON（写进 training.a6_calibration_file）")
    ap.add_argument("--no-perceptual", action="store_true",
                    help="perceptual_loss_weight=0（偏离官方 0.2，报告必须写明）")
    ap.add_argument("--class-name", default="src.commands.exp448_entry.KnownCameraTwoExpert")
    ap.add_argument("--expect-opacity-bias", default="", help="硬断言 model.gaussians.opacity_bias")
    ap.add_argument("--expect-scale-bias", default="", help="硬断言 model.gaussians.scale_bias")
    ap.add_argument("--skip-01g", action="store_true", help="跳过 01g（只调试 yaml 生成时用）")
    a = ap.parse_args()

    for p, label in ((a.src, "源 yaml"), (a.data_list, "数据清单"),
                     (a.init_ckpt, "起点权重"), (a.api_keys, "api_keys")):
        if not os.path.isfile(p):
            raise SystemExit(f"❌ {label}不存在: {p}")

    txt = open(a.src, encoding="utf-8").read()
    gpp = _getk(txt, "gaussians_per_patch")
    res = _getk(txt, "resize_h")

    # ── 可选硬断言：先查再改，E8 的 +4.0 / -5.5137 不被手改悄悄破坏 ──
    for key, want in (("opacity_bias", a.expect_opacity_bias), ("scale_bias", a.expect_scale_bias)):
        if not want:
            continue
        got = _getk(txt, key)
        if abs(float(got) - float(want)) > 1e-6:
            raise SystemExit(f"❌ model.gaussians.{key} = {got}，期望 {want}（续训谱系锁定的值）")
        print(f"  ✅ {key} = {got}")

    # ── 启动语义：必须在写 yaml 之前按目录实际内容判定 ──
    ckpts = sorted(glob.glob(os.path.join(a.ckpt_dir, "*.pt")))
    if a.resume == "1":
        if not ckpts:
            raise SystemExit(f"❌ --resume 1 但 {a.ckpt_dir} 里没有 .pt —— 假恢复，拒绝启动")
        print(f"  ♻️  断点恢复：{len(ckpts)} 个 ckpt，用最后一个 {os.path.basename(ckpts[-1])}")
    else:
        if ckpts:
            names = ", ".join(os.path.basename(c) for c in ckpts[:3])
            raise SystemExit(
                f"❌ 首次启动但 {a.ckpt_dir} 已有 {len(ckpts)} 个 .pt（{names}…）：\n"
                "   官方 `resume_ckpt or checkpoint_dir` 会 fallback 误加载旧模型并覆盖。\n"
                "   → 接着跑用 --resume 1；从 E3 重新开始请换新的 checkpoint_dir")
        print(f"  🆕 首次启动：{a.ckpt_dir} 为空，只取 {os.path.basename(a.init_ckpt)} 的权重，步数从 0")

    txt = _setk(txt, "data_path", f'"{a.data_list}"')
    txt = _setk(txt, "mvp_weights_path", f'"{a.init_ckpt}"')
    txt = _setk(txt, "checkpoint_dir", f'"{a.ckpt_dir}"')
    txt = _setk(txt, "api_key_path", f'"{a.api_keys}"')
    txt = _setk(txt, "class_name", f'"{a.class_name}"')
    txt = _setk(txt, "stop_steps", a.stop_steps)
    txt = _setk(txt, "checkpoint_every", a.ckpt_every)
    txt = _setk(txt, "batch_size_per_gpu", f"[{a.batch}]")
    if a.resume == "1":
        txt = _setk(txt, "resume_ckpt", f'"{a.ckpt_dir}"')
        txt = _setk(txt, "reset_training_state", "false")
    else:
        txt = _setk(txt, "resume_ckpt", '""')
        txt = _setk(txt, "reset_training_state", "true")

    overridden = []
    if a.lr:
        txt = _setk(txt, "lr", a.lr); overridden.append(f"lr={a.lr}")
    if a.warmup:
        txt = _setk(txt, "warmup", a.warmup); overridden.append(f"warmup={a.warmup}")
    if a.target_select:
        txt = _setk(txt, "target_frame_select_type", f'"{a.target_select}"')
        overridden.append(f"target_frame_select_type={a.target_select}")
    if a.train_steps:
        txt = _setk(txt, "train_steps", a.train_steps); overridden.append(f"train_steps={a.train_steps}")
    if a.depth_w:
        txt = _setk(txt, "depth_loss_weight", a.depth_w); overridden.append(f"depth_loss_weight={a.depth_w}")
    if a.a5_target_depth_w:
        txt = _setk(txt, "a5_target_depth_weight", a.a5_target_depth_w)
        overridden.append(f"a5_target_depth_weight={a.a5_target_depth_w}")
    if a.a5_coverage_w:
        txt = _setk(txt, "a5_target_coverage_weight", a.a5_coverage_w)
        overridden.append(f"a5_target_coverage_weight={a.a5_coverage_w}")
    if a.a5_chamfer_w:
        txt = _setk(txt, "a5_chamfer_weight", a.a5_chamfer_w)
        overridden.append(f"a5_chamfer_weight={a.a5_chamfer_w}")
    if a.a6_manifest:
        txt = _setk(txt, "a6_manifest", f'"{a.a6_manifest}"')
        overridden.append(f"a6_manifest={a.a6_manifest}")
    if a.a6_input_distance_w:
        txt = _setk(txt, "a6_input_distance_weight", a.a6_input_distance_w)
        overridden.append(f"a6_input_distance_weight={a.a6_input_distance_w}")
    if a.a6_target_depth_w:
        txt = _setk(txt, "a6_target_depth_weight", a.a6_target_depth_w)
        overridden.append(f"a6_target_depth_weight={a.a6_target_depth_w}")
    if a.a6_coverage_w:
        txt = _setk(txt, "a6_coverage_weight", a.a6_coverage_w)
        overridden.append(f"a6_coverage_weight={a.a6_coverage_w}")
    if a.a6_chamfer_w:
        txt = _setk(txt, "a6_chamfer_weight", a.a6_chamfer_w)
        overridden.append(f"a6_chamfer_weight={a.a6_chamfer_w}")
    if a.a6_init_ckpt:
        if not os.path.isfile(a.a6_init_ckpt):
            raise SystemExit(f"❌ --a6-init-ckpt 不存在: {a.a6_init_ckpt}")
        txt = _setk(txt, "a6_init_ckpt", f'"{a.a6_init_ckpt}"')
        overridden.append(f"a6_init_ckpt={a.a6_init_ckpt}")
    elif "A6TwoExpert" in a.class_name:
        txt = _setk(txt, "a6_init_ckpt", f'"{a.init_ckpt}"')
    if a.a6_calibration_file:
        if not os.path.isfile(a.a6_calibration_file):
            raise SystemExit(f"❌ --a6-calibration-file 不存在: {a.a6_calibration_file}")
        txt = _setk(txt, "a6_calibration_file", f'"{a.a6_calibration_file}"')
        overridden.append(f"a6_calibration_file={a.a6_calibration_file}")
    if a.no_perceptual:
        txt = _setk(txt, "perceptual_loss_weight", "0.0")
        overridden.append("perceptual_loss_weight=0.0（⚠️ 偏离官方 0.2）")

    os.makedirs(os.path.dirname(os.path.abspath(a.dst)), exist_ok=True)
    with open(a.dst, "w", encoding="utf-8", newline="\n") as f:
        f.write(txt)
    print(f"  ✅ 已写 {a.dst}")

    # ── 起点 ckpt 与 yaml 的 gpp 一致性（2026-12-23）：防止「448/gpp64 配置 + 768/gpp16 起点」这类错配。
    #    解码器权重行数 = gpp × 23（每高斯 depth 1 + offset 2 + feature 12 + scale 3 + rot 4 + opacity 1），
    #    与分辩率无关，所以只能查 gpp；分辩率错配靠调用方显式 export E6_2_CFG_SRC 并在 01g 的 --expect-res 看。
    if True:
        import torch
        ck = torch.load(a.init_ckpt, map_location="cpu", weights_only=False)
        if not isinstance(ck, dict):
            raise SystemExit(f"❌ 起点 ckpt 不是 dict: {a.init_ckpt}")
        if "A6TwoExpert" in a.class_name:
            if not isinstance(ck.get("ema"), dict):
                raise SystemExit(f"❌ A6 起点必须是含 'ema' 状态字（selected A5 EMA）的 ckpt: {a.init_ckpt}")
            sd = ck["ema"]
            if isinstance(ck.get("model"), dict) and set(ck["model"]) != set(sd):
                raise SystemExit(f"❌ 起点 ckpt 的 model/ema state_dict 键集合不一致: {a.init_ckpt}")
        else:
            sd = ck.get("ema") if isinstance(ck.get("ema"), dict) else ck.get("model", {})
        rows = next((v.shape[0] for k, v in sd.items() if k.endswith("gaussian_decoder.1.weight")), None)
        if rows is None:
            raise SystemExit(f"❌ 起点 ckpt 里找不到 gaussian_decoder.1.weight：{a.init_ckpt}")
        gpp_ckpt = rows // 23
        gpp_yaml = int(float(_getk(txt, "gaussians_per_patch")))
        print(f"  🔎 起点 ckpt 解码器 {rows} 行 → gpp={gpp_ckpt}；yaml gpp={gpp_yaml}")
        if rows % 23 or gpp_ckpt != gpp_yaml:
            raise SystemExit(
                f"❌ 起点 ckpt gpp={gpp_ckpt}（{rows} 行）与 yaml gpp={gpp_yaml} 不一致 —— 配置源选错了"
                f"（r0 应为 exp768_p8_gpp16_e6_2_depth.yaml）"
            )
        print("  ✅ 起点 ckpt 与 yaml 的 gpp 一致")
    print(f"     res={res} gpp={gpp} stop_steps={a.stop_steps} ckpt_every={a.ckpt_every} "
          f"batch=[{a.batch}] resume={a.resume}")
    if overridden:
        print(f"     ⚠️ override: {', '.join(overridden)}")

    if a.skip_01g:
        return 0
    cmd = [sys.executable, os.path.join(_THIS_DIR, "01g_check_exp448_2xplat_config.py"),
           "--config", a.dst, "--expect-res", res, "--expect-gpp", gpp]
    print("  🔍 01g:", " ".join(cmd[1:]))
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
