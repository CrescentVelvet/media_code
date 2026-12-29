#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6-5-3 独立重载 / 冻结验收 / 恢复验证。

由 21 号在 200 步短测训练进程退出后，用新的 8 卡进程运行：
  1. 加载原始 A1 G + ckpt_{step}.pt 的 C EMA（新进程独立重载）。
  2. 在固定 8 个验证场景重算并核对 reload_expectations_step_{step}.json：
     几何、渲染器实际参数、alpha、期望深度、SH、RGB 与散列。
  3. 用完整 C 模型（A1 + 训练后 refinenet1 + output_conv1 + 颜色行）复核完整双路径与共享
     前段路径逐位一致（rank0）。
  4. 若存在 resume.pt 且 step < schedule_steps：独立加载优化器/当前权重/EMA，
     用固定 batch 再走一步（短测即 200 -> 201），确认三组梯度、更新、几何冻结
     与多卡权重一致。
  5. 生成 reload_report.json 与短测报告 markdown。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _load_trainer():
    spec = importlib.util.spec_from_file_location("_e653_153", HERE / "153_train_e6_5_3.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m = _load_trainer()


def log(*args):
    print(*args, flush=True)


def _require(cond, msg):
    if not cond:
        raise RuntimeError(f"❌ {msg}")


def _compare_expectations(got: dict, want: dict, label: str) -> dict:
    diffs = {}
    for k in ("scene", "inputs", "targets"):
        if got.get(k) != want.get(k):
            raise RuntimeError(f"❌ {label}.{k} 不一致: {got.get(k)} != {want.get(k)}")
    for k in (
        "geometry_max_abs", "opacity_precompute_max_abs",
        "hook_target_max_geom_abs", "hook_self_max_geom_abs",
        "alpha_rgb_target_max_abs", "alpha_rgb_self_max_abs",
        "ed_max_abs", "ed_alpha_max_abs",
    ):
        if got.get(k) is not None and got.get(k) != 0.0:
            raise RuntimeError(f"❌ {label}.{k}={got.get(k)} 非零")
    for k in (
        "self", "heldout", "self_mse_psnr", "heldout_mse_psnr",
        "self_perceptual", "heldout_perceptual",
        "feature_max_abs_vs_a1", "feature_mean_abs_vs_a1",
        "render_self_max_abs_vs_a1", "render_heldout_max_abs_vs_a1",
    ):
        if k in want:
            diffs[k] = abs(float(got[k]) - float(want[k]))
    gh = got.get("hashes") or {}
    wh = want.get("hashes") or {}
    if wh:
        if set(gh) != set(wh):
            raise RuntimeError(f"❌ {label} hashes 键不一致: {sorted(gh)} vs {sorted(wh)}")
        for k, v in wh.items():
            if gh.get(k) != v:
                raise RuntimeError(f"❌ {label}.hashes.{k} 不一致: {gh.get(k)} != {v}")
    bad = {k: v for k, v in diffs.items() if not math.isfinite(v) or v > 1e-9}
    if bad:
        raise RuntimeError(f"❌ {label} 指标超差: {bad}")
    return {"max_metric_abs_diff": max(diffs.values()) if diffs else 0.0,
            "hash_count": len(wh), "hashes_equal": True}


def _install_c_into_full_model(model_c, branch, ckpt):
    ids = branch.row_ids.to(model_c.gaussian_decoder[1].weight.device)
    ema = ckpt["ema"]
    with torch.no_grad():
        for n, p in model_c.dpt_head.scratch.refinenet1.named_parameters():
            p.copy_(ema[f"refinenet1.{n}"].to(p.device))
        model_c.dpt_head.scratch.output_conv1.weight.copy_(ema["output_conv1.weight"].to(model_c.dpt_head.scratch.output_conv1.weight.device))
        model_c.dpt_head.scratch.output_conv1.bias.copy_(ema["output_conv1.bias"].to(model_c.dpt_head.scratch.output_conv1.bias.device))
        model_c.gaussian_decoder[1].weight[ids] = ema["gaussian_decoder_color_rows"].to(ids.device)


def _full_dual_trained_check(model, model_c, branch, ckpt, pair, baseline):
    """完整 C 模型（model_c 已由所有 rank 同步构造）对拍共享前段路径。"""
    _install_c_into_full_model(model_c, branch, ckpt)
    inp, tgt = pair[0], pair[1]
    with torch.no_grad():
        cam_g, g_field = m.full_model_field(model, inp, tgt, amp=False)
        cam_c, c_field = m.full_model_field(model_c, inp, tgt, amp=False)
        full_merged = m.merge_with_color(g_field, c_field.feature)
        shared_meta = m.shared_prefix_and_g_field(model, inp, tgt)
        shared_feature = branch.decode_feature_from_shared(
            shared_meta["refine_x"], shared_meta["refine_y"], model.dpt_head, model.gaussian_decoder[0],
            h=shared_meta["h"], w=shared_meta["w"], patch=model.patch_size, v=shared_meta["v"],
        )
        shared_merged = m.merge_with_color(shared_meta["g_field"], shared_feature)
        full_render, full_losses, full_hook = m.render_and_capture(
            model, full_merged, cam_g, tgt["image"], expect_geom=baseline["geom"],
        )
        shared_render, shared_losses, shared_hook = m.render_and_capture(
            model, shared_merged, shared_meta["cameras"], tgt["image"], expect_geom=baseline["geom"],
        )
    geom = {k: m._max_abs(getattr(full_merged, k), baseline["geom"][k]) for k in m.GEOM_FIELDS}
    feat_vs_shared = m._max_abs(full_merged.feature, shared_merged.feature)
    render_vs_shared = m._max_abs(full_render, shared_render)
    geom_max = max(list(geom.values()) + [feat_vs_shared, render_vs_shared])
    _require(geom_max == 0.0, f"训练后完整双路径 vs 共享路径非零差: geom={geom} feat={feat_vs_shared} render={render_vs_shared}")
    _require(full_hook["max_abs"]["feature_arg"] == 0.0 and shared_hook["max_abs"]["feature_arg"] == 0.0,
             "训练后渲染器 feature 与合并场不一致")
    _require(max(full_hook["max_abs"][k] for k in ("xyz", "rotation", "scale", "opacity")) == 0.0,
             "完整双路径渲染器几何输入非零")
    _require(max(shared_hook["max_abs"][k] for k in ("xyz", "rotation", "scale", "opacity")) == 0.0,
             "共享路径渲染器几何输入非零")
    return {
        "geometry_max_abs": {k: float(v) for k, v in geom.items()},
        "feature_full_vs_shared_max_abs": float(feat_vs_shared),
        "render_full_vs_shared_max_abs": float(render_vs_shared),
        "full_loss_l2": float(full_losses["l2_loss"].detach()),
        "shared_loss_l2": float(shared_losses["l2_loss"].detach()),
        "full_render_sha256": m.tensor_sha256(full_render),
        "shared_render_sha256": m.tensor_sha256(shared_render),
        "full_geom_hash": {k: m.tensor_sha256(getattr(full_merged, k)) for k in m.GEOM_FIELDS},
        "hook_target": m._compare_hook(full_hook),
    }

def _optimizer_steps(opt) -> list[int]:
    sd = opt.state_dict()
    vals = []
    for _k, v in sd.get("state", {}).items():
        st = v.get("step")
        if torch.is_tensor(st):
            vals.append(int(st.item()))
        elif st is not None:
            vals.append(int(st))
    return sorted(vals)


def _resume_step_verify(model, branch, cfg, ckpt, device, rank, world, out, spec,
                        schedule_steps, lr_fusion, lr_conv, lr_rgb, ema_decay, step):
    resume_path = out / "resume.pt"
    if not resume_path.is_file():
        return {"skipped": True, "reason": "resume.pt 不存在"}
    if step >= schedule_steps:
        return {"skipped": True, "reason": f"step={step} 已达 schedule_steps，无法再走正学习率一步"}
    state = torch.load(str(resume_path), map_location="cpu", weights_only=False)
    _require(state.get("spec") == spec, "resume.pt spec 与当前 spec 不一致")
    _require(int(state.get("step", -1)) == step, f"resume.pt step={state.get('step')} != {step}")
    for key in m.EMA_KEYS:
        _require(torch.equal(state["ema"][key].cpu(), ckpt["ema"][key].cpu()),
                 f"resume.ema.{key} 与 ckpt EMA 不一致")
    m.load_state_into_branch(branch, state["current"], device)
    opt = m.make_optimizer(branch, lr_fusion, lr_conv, lr_rgb)
    opt.load_state_dict(m._optimizer_state_to_device(state["opt"], device))
    steps_before = _optimizer_steps(opt)
    _require(bool(steps_before) and all(x == step for x in steps_before),
             f"恢复后 Adam state step={steps_before}，期望全为 {step}")
    ema = {k: state["ema"][k].to(device).clone() for k in m.EMA_KEYS}
    from src.datasets import get_train_data_loader
    loader = get_train_data_loader(cfg, num_workers=cfg.training.num_workers)
    loader.batch_sampler.set_epoch(0)
    batch = next(iter(loader))
    event, gathered = m.one_step(
        model, branch, opt, ema, batch, step=step + 1,
        schedule_steps=schedule_steps, lr_fusion=lr_fusion, lr_conv=lr_conv, lr_rgb=lr_rgb,
        ema_decay=ema_decay, device=device, world=world,
        check_geometry=True, capture_update=True, sync_check=True,
    )
    steps_after = _optimizer_steps(opt)
    _require(bool(steps_after) and all(x == step + 1 for x in steps_after),
             f"恢复更新后 Adam state step={steps_after}，期望全为 {step + 1}")
    return {
        "skipped": False,
        "loaded_step": step,
        "ran_one_step_to": step + 1,
        "optimizer_steps_before": steps_before,
        "optimizer_steps_after": steps_after,
        "event": event,
        "ranks": gathered,
    }

def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def _fmt(x, nd=4):
    if x is None:
        return "—"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        if not math.isfinite(x):
            return "nan"
        return f"{x:.{nd}f}"
    return str(x)


def _write_report(out: Path, report: dict, verify_step: int):
    run_cfg = json.loads((out / "run_config.json").read_text(encoding="utf-8")) if (out / "run_config.json").is_file() else {}
    preflight = json.loads((out / "preflight.json").read_text(encoding="utf-8")) if (out / "preflight.json").is_file() else {}
    timing = json.loads((out / "timing.json").read_text(encoding="utf-8")) if (out / "timing.json").is_file() else {}
    val_rows = _read_jsonl(out / "validation.jsonl")
    by_step = {int(r["step"]): r for r in val_rows}

    lines = []
    lines.append("# E6-5-3 双前向颜色适配短测报告" if verify_step == 200 else f"# E6-5-3 双前向颜色适配评测报告 step={verify_step}")
    lines.append("")
    spec = report.get("spec", run_cfg.get("spec", {}))
    lines.append("## 1. 代码与权重")
    lines.append(f"- verify_step: {verify_step}")
    lines.append(f"- git commit (env): {os.environ.get('E653_GIT_COMMIT', '')}")
    lines.append('- A1 init: ' + str(spec.get('init', '')))
    lines.append('- A1 sha256: ' + str(spec.get('init_sha256', '')))
    lines.append('- checkpoint: ' + str(report.get('checkpoint', '')))
    lines.append('- checkpoint sha256: ' + str(report.get('checkpoint_sha256', '')))
    hashes = spec.get('hashes', {})
    lines.append('- config sha256: ' + str(hashes.get('config', '')))
    lines.append('- train list sha256: ' + str(hashes.get('train_list', '')))
    lines.append('- val list sha256: ' + str(hashes.get('val_list', '')))
    for k in sorted(hashes):
        if k.endswith('.py'):
            lines.append('- ' + k + ' sha256: ' + str(hashes[k]))
    lines.append("")
    lines.append("## 2. 可训练参数与结构")
    tm = run_cfg.get("trainable", {})
    lines.append(f"- 实际可训练参数总数：**{tm.get('total', '—')}**")
    for p in tm.get("params", []):
        lines.append(f"  - {p['name']}: shape={p['shape']}, numel={p['numel']}, lr={p['lr']}, group={p['group']}")
    lines.append(f"- 共享前段：{run_cfg.get('shared_prefix', 'dpt_head.scratch.refinenet1 output')}")
    lines.append(f"- 几何来源：{run_cfg.get('geometry_source', 'A1 60K EMA frozen')}")
    lines.append(f"- 颜色来源：{run_cfg.get('color_source', 'independent output_conv1 + 192 SH rows')}")
    lines.append(f"- 存储隔离：{tm.get('storage_isolation', {})}")
    lines.append("")
    lines.append("## 3. 单批次预检（step 0 / 完整双路径 / 8 卡同步）")
    if preflight:
        fc = preflight.get("full_dual", {})
        lines.append(f"- full dual geometry max_abs: {fc.get('geometry_max_abs')}")
        lines.append(f"- full dual feature vs A1: {fc.get('feature_max_abs_vs_a1')}")
        lines.append(f"- full dual render vs A1: {fc.get('render_heldout_max_abs_vs_a1')}")
        lines.append(f"- G/C refinenet1 shared max_abs: {fc.get('shared_refinenet1_max_abs_g_vs_c')}")
        ctl = preflight.get("controls_rank0", {})
        for label in ("b4_row_only", "dual_frozen_conv", "dual_open_conv"):
            c = ctl.get(label, {})
            if c:
                lines.append(f"- {label}: loss={_fmt(c.get('loss'), 6)}, rows_grad={_fmt(c.get('rows_grad_norm_preclip'), 6)}, "
                             f"conv_grad={_fmt(c.get('conv_grad_norm_preclip'), 6)}, rows_update={c.get('update_rows')}, "
                             f"conv_update={c.get('update_conv')}")
        cmp = ctl.get("b4_vs_dual_frozen", {})
        lines.append(f"- B4 仅颜色行 vs 双路径冻结卷积: loss_diff={_fmt(cmp.get('loss_abs_diff'), 9)}, "
                     f"rows_grad_diff={_fmt(cmp.get('rows_grad_norm_abs_diff'), 9)}, "
                     f"rows_update_diff={_fmt(cmp.get('rows_update_l2_abs_diff'), 9)}")
        s1 = preflight.get("sync_step1", {})
        lines.append(f"- 8 卡 step1: conv_grad_norm={_fmt(s1.get('synced_conv_grad_norm'), 6)}, "
                     f"rows_grad_norm={_fmt(s1.get('synced_rows_grad_norm'), 6)}, "
                     f"param_hash={s1.get('param_hash', '')}")
        lines.append(f"- step0 per-rank cases: {len(preflight.get('rank_cases', []))}，"
                     f"geometry/hook/alpha/ED 最大值均为 "
                     f"{max((r.get('geometry_max_abs', 0) for r in preflight.get('rank_cases', [])), default=0)}/"
                     f"{max((r.get('hook_target_max_geom_abs', 0) for r in preflight.get('rank_cases', [])), default=0)}/"
                     f"{max((r.get('alpha_rgb_target_max_abs', 0) for r in preflight.get('rank_cases', [])), default=0)}/"
                     f"{max((r.get('ed_max_abs', 0) for r in preflight.get('rank_cases', [])), default=0)}")
    else:
        lines.append("- preflight.json 不存在")
    lines.append("")
    lines.append("## 4. 第 0 / 1 / 200 步画质变化（固定 8 场景，EMA）")
    lines.append("| step | self PSNR | heldout PSNR | self perceptual | heldout perceptual | SH max_abs | heldout RGB max_abs | geometry max_abs |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for st in (0, 1, 200):
        r = by_step.get(st)
        if not r:
            continue
        mm = r.get("means", {})
        lines.append(f"| {st} | {_fmt(mm.get('self'), 4)} | {_fmt(mm.get('heldout'), 4)} | "
                     f"{_fmt(mm.get('self_perceptual'), 6)} | {_fmt(mm.get('heldout_perceptual'), 6)} | "
                     f"{_fmt(mm.get('feature_max_abs_vs_a1'), 6)} | "
                     f"{_fmt(mm.get('render_heldout_max_abs_vs_a1'), 6)} | {_fmt(mm.get('geometry_max_abs'), 6)} |")
    train_rows = _read_jsonl(out / "train_log.jsonl")
    train_by_step = {int(r["step"]): r for r in train_rows}
    lines.append("")
    lines.append("### 第 1 / 200 步三组梯度与参数更新")
    lines.append("| step | fusion grad norm | conv grad norm | rows grad norm | clip norm | fusion update l2 / max | conv update l2 / max | rows update l2 / max | lr_fusion | lr_conv | lr_rows |")
    lines.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for st in (1, 200):
        r = train_by_step.get(st)
        if not r:
            continue
        uf = r.get("update_fusion") or {}
        uc = r.get("update_conv") or {}
        ur = r.get("update_rows") or {}
        lines.append(f"| {st} | {_fmt(r.get('synced_fusion_grad_norm'), 6)} | {_fmt(r.get('synced_conv_grad_norm'), 6)} | {_fmt(r.get('synced_rows_grad_norm'), 6)} | "
                     f"{_fmt(r.get('clip_norm'), 6)} | {_fmt(uf.get('l2'), 8)} / {_fmt(uf.get('max_abs'), 8)} | "
                     f"{_fmt(uc.get('l2'), 8)} / {_fmt(uc.get('max_abs'), 8)} | "
                     f"{_fmt(ur.get('l2'), 8)} / {_fmt(ur.get('max_abs'), 8)} | "
                     f"{r.get('lr_fusion', '')} | {r.get('lr_conv', '')} | {r.get('lr_rgb', '')} |")
    lines.append("")
    lines.append("## 5. 独立重载与恢复验证")
    ckpts = sorted(p.name for p in out.glob("ckpt_*.pt"))
    lines.append("- saved checkpoints: " + ", ".join(ckpts))
    rr = report.get("reload", {})
    lines.append(f"- 独立新进程重载 EMA：{'通过' if rr.get('ok') else '失败'}（world={rr.get('world')}，max_metric_diff={rr.get('max_metric_abs_diff')}）")
    lines.append(f"- 重载逐场景几何/hook/alpha/ED 最大绝对值：{rr.get('geometry_max_abs')} / {rr.get('hook_max_abs')} / {rr.get('alpha_max_abs')} / {rr.get('ed_max_abs')}")
    fd = report.get("full_dual_trained_rank0", {})
    lines.append(f"- 训练后完整双路径 vs 共享路径：feature={fd.get('feature_full_vs_shared_max_abs')}, render={fd.get('render_full_vs_shared_max_abs')}, geometry={fd.get('geometry_max_abs')}")
    rs = report.get("resume", {})
    if rs.get("skipped"):
        lines.append(f"- 恢复验证：跳过（{rs.get('reason')}）")
    else:
        ev = rs.get("event", {})
        lines.append(f"- 恢复验证：resume step {rs.get('loaded_step')} -> {rs.get('ran_one_step_to')} 通过；"
                     f"optimizer_step {rs.get('optimizer_steps_before')} -> {rs.get('optimizer_steps_after')}；"
                     f"conv_grad={_fmt(ev.get('synced_conv_grad_norm'), 6)}，rows_grad={_fmt(ev.get('synced_rows_grad_norm'), 6)}，"
                     f"geom_ref_max={ev.get('geom_ref_max_abs')}")
    lines.append("")
    lines.append("## 6. 显存、步速与 12K 预计")
    if timing:
        lines.append(f"- 8 卡训练步速（剔除 step1 后 mean）：{_fmt(timing.get('mean_step_s_after_step1'), 4)} s/step")
        lines.append(f"- 最慢 rank 平均步速：{_fmt(timing.get('max_rank_mean_step_s_after_step1'), 4)} s/step")
        lines.append(f"- 12K 预计：mean={_fmt(timing.get('estimated_12k_hours_mean'), 2)} h，max_rank={_fmt(timing.get('estimated_12k_hours_max_rank'), 2)} h")
        lines.append(f"- 峰值 allocated / reserved：{_fmt(timing.get('peak_allocated_gib_max'), 2)} / {_fmt(timing.get('peak_reserved_gib_max'), 2)} GiB")
    else:
        lines.append("- timing.json 不存在")
    lines.append("")
    lines.append("## 7. 正式训练启动方式（本轮未自动启动）")
    lines.append("    E6_5_2_MODE=formal E6_5_2_STOP_STEPS=12000 bash dubai_h100/21_e6_5_2_short.sh")
    lines.append("")
    lines.append("注意：正式训练会重新从 A1 60K EMA 初始化，不继承短测权重/优化器；schedule_steps 固定 12000。")
    lines.append("")
    target = out / ("short_test_report.md" if verify_step == 200 else "eval_report.md")
    target.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    log(f"✅ 报告写入 {target}")


def main() -> int:
    ap = argparse.ArgumentParser(description="E6-5-3 独立重载与冻结验收")
    ap.add_argument("--verify-step", type=int, default=None)
    args = ap.parse_args()

    required = ("REPO", "INIT", "CONFIG", "TRAIN", "VAL", "OUT")
    vals = {}
    for key in required:
        v = os.getenv(f"E653_{key}")
        if not v:
            raise SystemExit(f"❌ 缺环境变量 E653_{key}")
        vals[key] = Path(v).expanduser().resolve()
    repo, init_path, cfg_path = vals["REPO"], vals["INIT"], vals["CONFIG"]
    train_list, val_list, out = vals["TRAIN"], vals["VAL"], vals["OUT"]
    schedule_steps = int(os.getenv("E653_SCHEDULE_STEPS", str(m.SCHEDULE_STEPS_DEFAULT)))
    stop_steps = int(os.getenv("E653_STOP_STEPS", str(schedule_steps)))
    lr_fusion = float(os.getenv("E653_LR_FUSION", "2e-6"))
    lr_conv = float(os.getenv("E653_LR_CONV", "5e-6"))
    lr_rgb = float(os.getenv("E653_LR_RGB", "1e-4"))
    ema_decay = float(os.getenv("E653_EMA", "0.99"))
    verify_step = int(args.verify_step if args.verify_step is not None else os.getenv("E653_VERIFY_STEP", str(stop_steps)))

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.manual_seed(m.TRAIN_SEED + rank)
    random.seed(m.TRAIN_SEED + rank)
    np.random.seed(m.TRAIN_SEED + rank)

    cfg = m.load_config(cfg_path, train_list, repo)
    val_paths = m.read_list(val_list)[-world:]
    _require(len(set(val_paths)) == world, f"验证清单不足 world={world}")
    model_class = m._model_class(repo)
    base_state = m.load_a1_state(init_path)
    model = m.build_model(model_class, cfg, base_state, device, freeze=True)
    branch = m.build_branch(model, device)
    spec = m._spec_fingerprint(
        init_path, cfg_path, train_list, val_list, schedule_steps, stop_steps,
        lr_fusion, lr_conv, lr_rgb, ema_decay, world, os.getenv("E653_INIT_SHA256") or None,
    )

    ckpt_path = out / f"ckpt_{verify_step:016d}.pt"
    _require(ckpt_path.is_file(), f"缺 checkpoint {ckpt_path}")
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    _require(ckpt.get("format") == "E6-5-3-C-EMA-v1", f"checkpoint format={ckpt.get('format')}")
    _require(int(ckpt.get("step", -1)) == verify_step, f"checkpoint step={ckpt.get('step')} != {verify_step}")
    _require(ckpt.get("spec") == spec, "checkpoint spec 与当前 A1/配置/清单/脚本散列不一致")
    _require(int(ckpt.get("trainable", {}).get("total", -1)) == m.EXPECTED_TOTAL,
             f"checkpoint 可训练参数={ckpt.get('trainable', {}).get('total')}")
    _require(sorted(ckpt["ema"]) == sorted(m.EMA_KEYS), "checkpoint EMA 键不完整")
    m.load_ema_into_branch(branch, ckpt["ema"], device)

    val_pair = m.validation_pair(val_paths[rank], cfg, device)
    baseline = m.build_baseline(model, val_pair)
    probe = m.probe_dual(model, branch, baseline, ckpt["ema"], step=verify_step, want_hashes=True)
    compact = m._compact_probe(probe)
    exp_path = out / f"reload_expectations_step_{verify_step:05d}.json"
    _require(exp_path.is_file(), f"缺 reload expectations {exp_path}")
    expectations = json.loads(exp_path.read_text(encoding="utf-8"))
    _require(int(expectations.get("world", -1)) == world, "reload expectations world 不一致")
    _require(expectations.get("spec") == spec, "reload expectations spec 不一致")
    scenes = expectations.get("scenes", [])
    _require(len(scenes) == world, f"expectations scenes={len(scenes)} != world={world}")
    cmp = _compare_expectations(compact, scenes[rank], f"reload rank={rank} scene={compact['scene']}")

    full_check = None
    # PerceptualLoss.__init__ 内含 dist.barrier；第二份完整模型必须所有 rank 一起构造，
    # 否则 rank0 与其余 rank 的 collective 序列会错位。
    model_c = m.build_model(model_class, cfg, base_state, device, freeze=True)
    try:
        if rank == 0:
            full_check = _full_dual_trained_check(
                model, model_c, branch, ckpt, val_pair, baseline,
            )
            log(f"✅ 训练后完整双路径 vs 共享路径全部逐位一致: {full_check}")
    finally:
        del model_c
        torch.cuda.empty_cache()
    if dist.is_initialized():
        dist.barrier()

    # 恢复验证：所有 rank 同时加载 resume、走同一固定 batch 的一步，核对 Adam step
    # 和同步后的参数哈希；验证完不写回任何 checkpoint。
    resume = _resume_step_verify(
        model, branch, cfg, ckpt, device, rank, world, out, spec,
        schedule_steps, lr_fusion, lr_conv, lr_rgb, ema_decay, verify_step,
    )
    rank_result = {
        "rank": rank,
        "scene": compact["scene"],
        "compare": cmp,
        "geometry_max_abs": compact["geometry_max_abs"],
        "hook_max_abs": compact["hook_target_max_geom_abs"],
        "alpha_max_abs": compact["alpha_rgb_target_max_abs"],
        "ed_max_abs": compact["ed_max_abs"],
        "ed_alpha_max_abs": compact["ed_alpha_max_abs"],
        "hash_count": cmp["hash_count"],
        "full_dual_trained_rank0": full_check,
        "resume": resume if rank == 0 else {"rank_completed": True, "skipped": resume.get("skipped"), "event": resume.get("event")},
    }
    all_results = m._gather_object(rank_result)
    if rank == 0:
        reload_info = {
            "ok": True,
            "world": world,
            "verify_step": verify_step,
            "max_metric_abs_diff": max(r["compare"]["max_metric_abs_diff"] for r in all_results),
            "geometry_max_abs": max(r["geometry_max_abs"] for r in all_results),
            "hook_max_abs": max(r["hook_max_abs"] for r in all_results),
            "alpha_max_abs": max(r["alpha_max_abs"] for r in all_results),
            "ed_max_abs": max(r["ed_max_abs"] for r in all_results),
            "ed_alpha_max_abs": max(r["ed_alpha_max_abs"] for r in all_results),
            "hash_count": min(r["hash_count"] for r in all_results),
            "scenes": [{
                "rank": r["rank"], "scene": r["scene"],
                "max_metric_abs_diff": r["compare"]["max_metric_abs_diff"],
                "hashes_equal": r["compare"]["hashes_equal"],
            } for r in all_results],
        }
        report = {
            "format": "E6-5-3-reload-report-v1",
            "verify_step": int(verify_step),
            "checkpoint": str(ckpt_path),
            "checkpoint_sha256": m._sha256_file(ckpt_path),
            "spec": spec,
            "reload": reload_info,
            "full_dual_trained_rank0": full_check,
            "resume": all_results[0].get("resume"),
            "pass": True,
        }
        m.write_json(out / "reload_report.json", report)
        _write_report(out, report, verify_step)
        log("✅ E6_5_3_EVAL_DONE")
    dist.barrier()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
