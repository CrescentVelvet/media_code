#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""71_diag_gaussian_health.py — 阶段 0 诊断：判定 R1/R2/R3，决定第二轮跑 E1/E2/E3。

方案 `finesplat/ABLATION_448_P8_GPP64_NEXT_ROUND.md` §5。诊断**不花训练钱**：
用第一轮（448/p8/gpp64/10v，4gpu_b2）已有的 ckpt 时间轴 + 训练日志，判定退化机制。

判定框架（先给结论，推导见方案 §5）
═══════════════════════════════════════════════════════════════
  R1 优化失稳（lr 相对 batch=8 偏大 + warmup=0）→ 跑 E1（lr 1e-5 + warmup 2000）
  R2 几何退化（uniform+uniform 严格自重建 → 作弊几何）→ 跑 E2（target=random）
  R3 R1+R2 叠加 → 跑 E3（lr 1e-5 + warmup 2000 + random target）
  UNKNOWN 两类信号都不足 → 数据/口径问题，重新排查，不急着跑训练

三段诊断
═══════════════════════════════════════════════════════════════
  段 1 · 日志分析（R1 信号）：loss/psnr 序列、NaN/Inf 跳步、波动模式、loss 上升幅度。
         复用 16_plot_train_curve.py::parse。grad_norm 不在 console 日志
         （只进 wandb offline，training_utils.py:319-343），段 2 标注【可选/不可得】。
  段 2 · wandb grad_norm（可选）：offline run 可读则取尖峰，否则标注不可得，
         R1 用段 1 的波动模式兜底。
  段 3 · ckpt 前向诊断（R2 信号，核心新增）：各档位 ckpt load（复用 70 号 build_model），
         hook predict_gaussians 拿 GaussianField（model.py:1069），hook rasterization 拿 alpha。
         统计 xyz/scale/opacity 分布（scale 是 log-space 用 exp、opacity 是 SH pre-sigmoid
         用 sigmoid，依据 gaussians.py:70-71 的 render 变换）+ alpha 覆盖率。

阈值是【推导值，可按实测校准】，都在 argparse 里可调。判定规则见方案 §5.2。

用法（黄区，2xplat env，需 GPU + gsplat + 数据）：
  python finesplat/71_diag_gaussian_health.py \\
      --repo <2Xplat仓> --ckpt-dir <第一轮ckpt目录> \\
      --config <正式yaml> --data-list <相机json清单> \\
      --log <训练日志> --out <报告json> \\
      [--ckpts 5000,10000,...] [--scenes 2] [--wandb-dir <wandb目录>]

🔴 黄区约束：打印 git HEAD；输出贴回友好（emoji + VERDICT 一行）。
   数据/ckpt 在黄区，AI 无法接触，由峰哥执行后贴回输出。
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def log(msg: str):
    print(msg, flush=True)


def _import_file(name: str, path: str):
    """数字开头的文件名不能普通 import，用 importlib 加载。"""
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ════════════════════════════════════════════════════════════════
# 段 1：日志分析（R1 信号）
# ════════════════════════════════════════════════════════════════

def analyze_log(log_path: str, baseline: float, rise_ratio: float) -> dict:
    """复用 16 号 parse，分析 loss/psnr 序列。返回 R1 信号与统计。"""
    out = {"available": False, "signals": {}, "stats": {}, "notes": []}
    if not log_path:
        out["notes"].append("--log 为空字符串（HISI_B200_MODEL_DIR 等变量为空？"
                            "先 source _paths.sh 再跑），段 1 跳过")
        return out
    if not os.path.isfile(log_path):
        out["notes"].append(f"训练日志不存在: {log_path}（变量为空会展开成 "
                            f"/exp448/... 这种半截路径；先 source _paths.sh）")
        return out
    try:
        _sc16 = _import_file("_diag16", os.path.join(
            SCRIPT_DIR, "16_plot_train_curve.py"))
        rows = _sc16.parse(log_path)
    except Exception as e:
        out["notes"].append(f"日志解析失败: {type(e).__name__}: {e}")
        return out
    if not rows:
        out["notes"].append("日志没解析到 step 记录")
        return out

    out["available"] = True
    pts = [(r["step"], r["vals"]["psnr"]) for r in rows if "psnr" in r["vals"]]
    losses = [(r["step"], r["vals"]["loss"]) for r in rows if "loss" in r["vals"]]
    n = len(pts)
    ps = [p[1] for p in pts]
    steps = [p[0] for p in pts]

    # NaN/Inf 跳步（15 号汇总同款 grep）
    nan_cnt = 0
    try:
        with open(log_path, encoding="utf-8", errors="replace") as f:
            nan_cnt = sum(1 for line in f if "NaN or Inf loss" in line)
    except Exception:
        pass
    out["stats"]["nan_inf_skips"] = nan_cnt
    out["signals"]["nan_inf_skips"] = nan_cnt > 0

    # psnr 波动模式（升降段比 + 爬回能力）
    deltas = [ps[i + 1] - ps[i] for i in range(n - 1)]
    up = sum(1 for d in deltas if d > 0)
    dn = sum(1 for d in deltas if d < 0)
    balance = abs(up - dn) / max(up + dn, 1)
    # 爬回能力：末段仍能到达的高位（首段中位数附近或以上）
    import statistics
    head_med = statistics.median(ps[: max(n // 10, 10)]) if n >= 10 else ps[0]
    tail_max = max(ps[-max(n // 10, 10):]) if n >= 10 else ps[-1]
    climb_back = tail_max >= head_med
    out["stats"]["up_segments"] = up
    out["stats"]["down_segments"] = dn
    out["stats"]["balance"] = round(balance, 3)
    out["stats"]["head_median_psnr"] = round(head_med, 3)
    out["stats"]["tail_max_psnr"] = round(tail_max, 3)
    # 震荡但能爬回 = 优化不稳特征（模型没坏，崩了的爬不回来）
    out["signals"]["oscillate_with_climbback"] = (balance < 0.35) and climb_back

    # collapse 占比（低于均值填充基线）
    below = [i for i in range(n) if ps[i] < baseline]
    collapse_ratio = len(below) / n if n else 0.0
    out["stats"]["collapse_ratio"] = round(collapse_ratio, 4)
    out["stats"]["collapse_count"] = len(below)
    out["signals"]["collapse"] = collapse_ratio > 0.05

    # loss 从最小值到末值上升幅度（8K 后一路上升是核心现象）
    rise = None
    if losses:
        lv = [v for _, v in losses]
        lmin = min(lv)
        lend = sum(lv[-min(len(lv), 20):]) / min(len(lv), 20)
        rise = (lend - lmin) / lmin if lmin > 0 else None
        out["stats"]["loss_min"] = round(lmin, 6)
        out["stats"]["loss_tail_mean"] = round(lend, 6)
        out["stats"]["loss_min_step"] = losses[lv.index(lmin)][0]
        out["stats"]["loss_rise_ratio"] = (round(rise, 3) if rise is not None else None)
        out["signals"]["loss_rise"] = (rise is not None and rise > rise_ratio)

    out["stats"]["n_records"] = n
    out["stats"]["step_range"] = [steps[0], steps[-1]] if steps else []
    out["stats"]["psnr_max"] = round(max(ps), 4) if ps else None
    out["stats"]["psnr_min"] = round(min(ps), 4) if ps else None
    out["stats"]["psnr_tail"] = round(ps[-1], 4) if ps else None
    return out


# ════════════════════════════════════════════════════════════════
# 段 2：wandb grad_norm（可选）
# ════════════════════════════════════════════════════════════════

def analyze_wandb(wandb_dir: str) -> dict:
    """尝试从 wandb offline 读 grad_norm。黄区 offline run 是二进制 sync
    格式，自动解析不可靠——标注【可选/不可得】，用段 1 波动兜底。"""
    out = {"available": False, "signals": {}, "stats": {}, "notes": []}
    if not wandb_dir or not os.path.isdir(wandb_dir):
        out["notes"].append("wandb 目录未提供或不存在，段 2 跳过（grad_norm 不可得）")
        return out
    # 找 summary json（wandb offline 也会写 files/wandb-summary.json）
    summ = glob.glob(os.path.join(wandb_dir, "**", "wandb-summary.json"),
                     recursive=True)
    if summ:
        try:
            with open(summ[0], encoding="utf-8", errors="replace") as f:
                data = json.load(f)
            gn = data.get("grad_norm") or data.get("_wandb", {}).get("grad_norm")
            if isinstance(gn, (int, float)) and math.isfinite(gn):
                out["available"] = True
                out["stats"]["grad_norm_final"] = gn
                out["notes"].append("只拿到 summary 终值，无时间序列（尖峰无法判定）")
                return out
        except Exception as e:
            out["notes"].append(f"summary 解析失败: {e}")
    out["notes"].append("wandb offline 二进制格式未自动解析；grad_norm 时间序列不可得，"
                        "用段 1 的 psnr 震荡模式作为 R1 代理信号")
    return out


# ════════════════════════════════════════════════════════════════
# 段 3：ckpt 前向诊断（R2 信号，核心新增）
# ════════════════════════════════════════════════════════════════

def _dist_stats(vals):
    """一组数值的分布统计（中位数/p10/p90/均值）。"""
    import statistics
    vs = sorted(vals)
    if not vs:
        return {}
    n = len(vs)

    def pct(p):
        return vs[min(max(int(n * p), 0), n - 1)]
    return {
        "mean": round(sum(vs) / n, 6),
        "median": round(statistics.median(vs), 6),
        "p10": round(pct(0.10), 6),
        "p90": round(pct(0.90), 6),
    }


def diag_one_ckpt(ckpt_path: str, repo: str, cfg_path: str, scenes: list,
                  in_res: int, tgt_res: int, dev, sc70) -> dict:
    """单档 ckpt 的前向诊断：hook predict_gaussians 拿 GaussianField，
    hook rasterization 拿 alpha，统计 xyz/scale/opacity 分布 + alpha 覆盖率。"""
    import numpy as np
    import torch
    from unittest.mock import patch

    model, cfg, info = sc70.build_model(repo, cfg_path, ckpt_path, in_res, False, dev)
    from src.model import gaussians as _gmod
    from src.utils.dataset_utils import (
        _build_avg_camera_frame, _load_frame_image_and_intrinsics, _w2c_stack_to_c2w)

    per_scene = []
    for (frames, scene_dir, in_idx, out_idx, sname) in scenes:
        # 构造 inp/tgt（与 70 号 render_scene 同口径，但不渲染——hook forward）
        crop = bool(cfg.data.get("square_crop", True))

        def load(idx, res):
            imgs, intr = [], []
            for i in idx:
                try:
                    t, k = _load_frame_image_and_intrinsics(
                        frames[i], scene_dir, res, res, crop)
                except TypeError:
                    t, k = _load_frame_image_and_intrinsics(
                        frames[i], scene_dir, res, res, crop, "lanczos")
                imgs.append(t)
                intr.append(k)
            return (torch.stack(imgs),
                    torch.from_numpy(np.array(intr, dtype=np.float32)),
                    _w2c_stack_to_c2w([frames[i] for i in idx]))

        im_in, kk_in, c2w_in = load(in_idx, in_res)
        im_out, kk_out, c2w_out = load(out_idx, tgt_res)
        w2a = torch.inverse(_build_avg_camera_frame(c2w_in))
        in_n = torch.matmul(w2a.unsqueeze(0), c2w_in)
        out_n = torch.matmul(w2a.unsqueeze(0), c2w_out).clone()
        scale_f = 1.0 / (float(cfg.data.get("scene_scale", 1.0))
                         * in_n[:, :3, 3].abs().max())
        in_n[:, :3, 3] *= scale_f
        out_n[:, :3, 3] *= scale_f
        inp = {"image": im_in[None].to(dev), "fxfycxcy": kk_in[None].to(dev),
               "c2w": in_n[None].to(dev)}
        tgt = {"image": im_out[None].to(dev), "fxfycxcy": kk_out[None].to(dev),
               "c2w": out_n[None].to(dev)}

        # hook predict_gaussians 拿 GaussianField + hook rasterization 拿 alpha
        captured = {}
        alphas = []
        orig_pg = model.appearance_expert.predict_gaussians
        orig_rast = _gmod.rasterization

        def cap_pg(*args, **kwargs):
            gf = orig_pg(*args, **kwargs)
            captured["field"] = gf
            return gf

        def cap_rast(*args, **kwargs):
            rgb, alpha, infox = orig_rast(*args, **kwargs)
            alphas.append(alpha.detach())
            return rgb, alpha, infox

        with torch.no_grad(), \
                patch.object(model.appearance_expert, "predict_gaussians", cap_pg), \
                patch.object(_gmod, "rasterization", cap_rast):
            model(inp, tgt)

        gf = captured.get("field")
        if gf is None:
            log(f"    ⚠️ {sname}: predict_gaussians 未被捕获，跳过")
            continue

        # ── 高斯分布统计（render 同款变换：scale→exp、opacity→sigmoid，gaussians.py:70-71）──
        xyz = gf.xyz[0].detach().float().cpu()          # (N, 3)
        scale_e = gf.scale[0].detach().float().cpu().exp()   # (N, 3) log→真实
        opa = gf.opacity[0].detach().float().cpu()       # (N, D, 1) pre-sigmoid
        # opacity_degree=0 → D=1（SH DC），sigmoid 后每高斯一个 α
        alpha_vals = opa.sigmoid().squeeze(-1).reshape(-1)   # (N*D,)

        # depth 近似：归一化相机坐标系下 xyz 的 z 分量分布（near_plane=0.01）
        z = xyz[:, 2].tolist()
        sc = scale_e.reshape(-1).tolist()
        av = alpha_vals.tolist()

        entry = {
            "scene": sname,
            "n_gaussians": int(xyz.shape[0]),
            "depth_z": _dist_stats(z),
            "scale_exp": _dist_stats(sc),
            "opacity_alpha": _dist_stats(av),
            "alpha_frac_lt_0.1": round(sum(1 for a in av if a < 0.1) / len(av), 4),
            "alpha_frac_gt_0.9": round(sum(1 for a in av if a > 0.9) / len(av), 4),
        }

        # alpha 覆盖率（渲染的第一个 target 视角）
        if alphas:
            a0 = alphas[0]
            cov = (a0.squeeze(-1) > 0.5).float().mean().item()
            entry["alpha_coverage"] = round(cov, 4)
        else:
            entry["alpha_coverage"] = None
        per_scene.append(entry)

    # 汇总各场景（取中位数，避免单场景难度偏置）
    def med(key, sub):
        vals = [s[key][sub] for s in per_scene
                if s.get(key) and isinstance(s[key], dict) and sub in s[key]]
        return round(sum(vals) / len(vals), 6) if vals else None

    return {
        "ckpt": os.path.basename(ckpt_path),
        "load_missing": info.get("missing"),
        "n_scenes": len(per_scene),
        "depth_z_median": med("depth_z", "median"),
        "depth_z_p10": med("depth_z", "p10"),
        "scale_exp_median": med("scale_exp", "median"),
        "scale_exp_p90": med("scale_exp", "p90"),
        "opacity_alpha_median": med("opacity_alpha", "median"),
        "alpha_frac_lt_0.1": med("alpha_frac_lt_0.1", None) or None,
        "alpha_frac_gt_0.9": med("alpha_frac_gt_0.9", None) or None,
        "alpha_coverage": med("alpha_coverage", None) or None,
        "per_scene": per_scene,
    }


def run_ckpt_diag(repo: str, cfg_path: str, ckpt_dir: str, data_list: str,
                  ckpt_steps: list, n_scenes: int, in_res: int, tgt_res: int,
                  dev_name: str, seed: int) -> dict:
    """各档位 ckpt 的时间轴诊断。"""
    out = {"available": False, "timeline": [], "signals": {}, "stats": {},
           "notes": []}
    # data_list 前置检查放最前（不依赖 torch/70号，环境缺依赖也能给出明确报错）
    if not data_list:
        out["notes"].append("--data-list 为空字符串（HISI_B200_DATA_LIST 未设置；"
                            "先 source _paths.sh 再跑）")
        return out
    if not os.path.isfile(data_list):
        out["notes"].append(f"data_list 不存在: {data_list}")
        return out
    try:
        lines = [ln.strip() for ln in open(data_list, encoding="utf-8")
                 if ln.strip()]
        cam_jsons = lines[:n_scenes]
    except Exception as e:
        out["notes"].append(f"读 data_list 失败: {e}")
        return out
    if not cam_jsons:
        out["notes"].append(f"data_list 为空文件: {data_list}")
        return out
    try:
        sc70 = _import_file("_diag70", os.path.join(
            SCRIPT_DIR, "70_eval_abc_dl3dv.py"))
    except Exception as e:
        out["notes"].append(f"无法加载 70_eval_abc_dl3dv.py: {e}")
        return out

    import torch
    dev = torch.device(dev_name if torch.cuda.is_available()
                       or dev_name == "cpu" else "cpu")

    # 取固定场景（同一批，各档可比；seed 固定；cam_jsons 已在开头检查过）
    scenes = []
    for cj in cam_jsons:
        frames = sc70.load_frames(cj)
        scene_dir = os.path.dirname(os.path.abspath(cj))
        sname = os.path.basename(os.path.dirname(cj))
        in_idx, out_idx = sc70.pick_indices(
            len(frames), 10, 10, heldout=False, seed=seed)
        scenes.append((frames, scene_dir, in_idx, out_idx, sname))

    # 档位选择：首档（健康参考）+ 末档（退化最严重）+ 指定档
    pts = sorted(glob.glob(os.path.join(ckpt_dir, "*.pt")))
    def step_of(p):
        m = re.search(r"(\d+)", os.path.basename(p))
        return int(m.group(1)) if m else -1
    pts = [p for p in pts if step_of(p) >= 0]
    pts.sort(key=step_of)
    if ckpt_steps:
        want = set(int(s) for s in ckpt_steps)
        sel = [p for p in pts if step_of(p) in want]
    else:
        sel = pts
    if not sel:
        out["notes"].append(f"ckpt 目录无可用档位: {ckpt_dir}")
        return out
    # 保证首档+末档在（时间轴两端最关键）
    if sel[0] != pts[0] and pts:
        sel = [pts[0]] + sel
    if sel[-1] != pts[-1] and pts:
        sel = sel + [pts[-1]]
    # 去重保持顺序
    seen = set()
    sel = [p for p in sel if not (p in seen or seen.add(p))]

    out["stats"]["ckpt_steps"] = [step_of(p) for p in sel]
    timeline = []
    for p in sel:
        log(f"  🔍 诊断档位 {os.path.basename(p)} …")
        try:
            timeline.append(diag_one_ckpt(p, repo, cfg_path, scenes,
                                          in_res, tgt_res, dev, sc70))
        except Exception as e:
            log(f"    ⚠️ 档位 {os.path.basename(p)} 诊断失败: "
                f"{type(e).__name__}: {e}")
    if len(timeline) < 2:
        out["notes"].append("可用档位 < 2，时间轴对比不可做")
        out["timeline"] = timeline
        out["available"] = bool(timeline)
        return out

    out["available"] = True
    out["timeline"] = timeline
    return out


def eval_r2_signals(timeline: list, depth_drop: float, scale_half: float,
                    scale_double: float, cov_drop: float) -> dict:
    """从时间轴首档→末档的对比算 R2 信号。"""
    first, last = timeline[0], timeline[-1]
    sig = {}

    def ratio(k):
        a, b = first.get(k), last.get(k)
        if a is None or b is None or a == 0:
            return None
        return round(b / a, 3)

    dr = ratio("depth_z_median")
    sig["depth_ratio"] = dr
    sig["depth_collapse"] = (dr is not None and dr < depth_drop)

    sr = ratio("scale_exp_median")
    sig["scale_ratio"] = sr
    sig["scale_collapse"] = (sr is not None and sr < scale_half)
    sig["scale_explode"] = (sr is not None and sr > scale_double)

    cr = ratio("alpha_coverage")
    sig["coverage_ratio"] = cr
    sig["coverage_drop"] = (cr is not None and cr < cov_drop)

    # opacity 两极化（末档 alpha<0.1 占比高 = 透明消失；>0.9 占比高 = 全不透明）
    lt = last.get("alpha_frac_lt_0.1")
    gt = last.get("alpha_frac_gt_0.9")
    sig["opacity_vanish_frac"] = lt
    sig["opacity_saturate_frac"] = gt
    sig["opacity_vanish"] = (lt is not None and lt > 0.5)
    sig["opacity_saturate"] = (gt is not None and gt > 0.5)

    return sig


# ════════════════════════════════════════════════════════════════
# 判定
# ════════════════════════════════════════════════════════════════

def verdict(r1_signals: dict, r2_signals: dict) -> dict:
    r1_hits = [k for k, v in r1_signals.items() if v is True]
    r2_hits = [k for k, v in r2_signals.items() if v is True]
    r1_score = len(r1_hits)
    r2_score = len(r2_hits)
    if r1_score >= 2 and r2_score <= 1:
        v, rec = "R1", "E1"
        why = "优化失稳为主：lr 相对 batch=8 偏大 + warmup=0"
    elif r2_score >= 2 and r1_score <= 1:
        v, rec = "R2", "E2"
        why = "几何退化为主：uniform+uniform 自重建作弊几何"
    elif r1_score >= 2 and r2_score >= 2:
        v, rec = "R3", "E3"
        why = "优化失稳 + 几何退化叠加"
    else:
        v, rec = "UNKNOWN", "不急着跑训练"
        why = "两类信号都不足 → 数据/口径问题，重新排查"
    return {"verdict": v, "recommend": rec, "why": why,
            "r1_score": r1_score, "r2_score": r2_score,
            "r1_hits": r1_hits, "r2_hits": r2_hits}


# ════════════════════════════════════════════════════════════════
# 输出
# ════════════════════════════════════════════════════════════════

def print_report(rep: dict):
    v = rep["verdict"]
    log("")
    log("=" * 78)
    log("阶段 0 诊断报告")
    log("=" * 78)
    la = rep.get("log_analysis", {})
    if la.get("available"):
        st = la["stats"]
        log("")
        log("段 1 · 日志分析（R1 信号）")
        log(f"  记录 {st.get('n_records')} 条 step {st.get('step_range')}")
        log(f"  psnr 峰 {st.get('psnr_max')} / 谷 {st.get('psnr_min')} / "
            f"末 {st.get('psnr_tail')}")
        log(f"  NaN/Inf 跳步 = {st.get('nan_inf_skips')}")
        log(f"  升段 {st.get('up_segments')} / 降段 {st.get('down_segments')} "
            f"（balance {st.get('balance')}）")
        log(f"  loss 最小 {st.get('loss_min')} @ {st.get('loss_min_step')} → "
            f"末段均值 {st.get('loss_tail_mean')}（上升 {st.get('loss_rise_ratio')}）")
        log(f"  collapse 占比 {st.get('collapse_ratio')}（{st.get('collapse_count')} 条）")
        for k, vv in la["signals"].items():
            log(f"    {'🔴' if vv else '✅'} {k}")
    else:
        log("")
        log("段 1 · 日志分析：不可用")
        for n in la.get("notes", []):
            log(f"  ⚠️ {n}")

    wa = rep.get("wandb_analysis", {})
    log("")
    log("段 2 · wandb grad_norm（可选）")
    for n in wa.get("notes", []):
        log(f"  ⚠️ {n}")

    ck = rep.get("ckpt_diag", {})
    if ck.get("available"):
        log("")
        log("段 3 · ckpt 前向诊断（R2 信号）")
        log(f"  档位: {ck['stats'].get('ckpt_steps')}")
        tl = ck["timeline"]
        log(f"  {'指标':<22s} {'首档':>12s} {'末档':>12s} {'比值':>8s}")
        r2 = rep.get("r2_signals", {})
        rows = [
            ("depth_z_median", "depth_ratio"),
            ("scale_exp_median", "scale_ratio"),
            ("alpha_coverage", "coverage_ratio"),
        ]
        for key, rk in rows:
            a = tl[0].get(key)
            b = tl[-1].get(key)
            r = r2.get(rk)
            log(f"  {key:<22s} {str(a):>12s} {str(b):>12s} {str(r):>8s}")
        log(f"  末档 opacity α<0.1 占比 {tl[-1].get('alpha_frac_lt_0.1')}   "
            f"α>0.9 占比 {tl[-1].get('alpha_frac_gt_0.9')}")
        for k, vv in [(k, v) for k, v in r2.items()
                      if isinstance(v, bool)]:
            log(f"    {'🔴' if vv else '✅'} {k}")
    else:
        log("")
        log("段 3 · ckpt 前向诊断：不可用")
        for n in ck.get("notes", []):
            log(f"  ⚠️ {n}")

    log("")
    log("─" * 78)
    log(f"R1 命中 {v['r1_score']} 项: {v['r1_hits']}")
    log(f"R2 命中 {v['r2_score']} 项: {v['r2_hits']}")
    log("")
    log(f"VERDICT: {v['verdict']} → 建议跑 {v['recommend']}")
    log(f"依据: {v['why']}")
    log("─" * 78)


def main():
    ap = argparse.ArgumentParser(
        description="阶段 0 诊断：判定 R1/R2/R3，决定跑 E1/E2/E3")
    ap.add_argument("--repo", required=True, help="2Xplat 仓路径")
    ap.add_argument("--ckpt-dir", required=True, help="第一轮 ckpt 目录")
    ap.add_argument("--config", required=True, help="正式 yaml（第一轮生成）")
    ap.add_argument("--data-list", required=True, help="相机 json 清单")
    ap.add_argument("--log", default="", help="训练日志（段 1，可选）")
    ap.add_argument("--wandb-dir", default="", help="wandb 目录（段 2，可选）")
    ap.add_argument("--out", default="", help="报告 json 输出路径")
    ap.add_argument("--ckpts", default="",
                    help="要诊断的档位步数（逗号分隔，空=全部档位）")
    ap.add_argument("--scenes", type=int, default=2, help="前向诊断场景数")
    ap.add_argument("--in-res", type=int, default=448, help="输入分辨率")
    ap.add_argument("--tgt-res", type=int, default=448, help="渲染分辨率")
    ap.add_argument("--device", default="cuda", help="设备（cuda/cpu）")
    ap.add_argument("--seed", type=int, default=777, help="取帧 seed")
    # 阈值（推导值，可按实测校准）
    ap.add_argument("--baseline", type=float, default=13.45,
                    help="均值填充基线 psnr（collapse 判定）")
    ap.add_argument("--rise-ratio", type=float, default=0.5,
                    help="loss 从最小值上升幅度阈值（R1）")
    ap.add_argument("--depth-drop", type=float, default=0.7,
                    help="末档/首档 depth 中位数比值低于此值判退化（R2）")
    ap.add_argument("--scale-half", type=float, default=0.5,
                    help="末档/首档 scale 中位数比值低于此值判坍缩（R2）")
    ap.add_argument("--scale-double", type=float, default=2.0,
                    help="末档/首档 scale 中位数比值高于此值判膨胀（R2）")
    ap.add_argument("--cov-drop", type=float, default=0.7,
                    help="末档/首档 alpha 覆盖率比值低于此值判退化（R2）")
    args = ap.parse_args()

    log("🚀 71_diag_gaussian_health — 阶段 0 诊断（判定 R1/R2/R3）")
    try:
        head = os.popen(f"git -C {SCRIPT_DIR} rev-parse HEAD").read().strip()
        log(f"  HEAD: {head}")
    except Exception:
        pass
    log(f"  repo: {args.repo}")
    log(f"  ckpt-dir: {args.ckpt_dir}")
    log(f"  config: {args.config}")
    log(f"  data-list: {args.data_list or '(空！)'}")
    log(f"  log: {args.log or '(未提供，段 1 跳过)'}")
    log(f"  scenes: {args.scenes}  in_res: {args.in_res}  tgt_res: {args.tgt_res}")
    # 提前发现「变量为空展开出半截路径」：非空参数必须是以 / 开头的绝对路径
    for name, val in [("--repo", args.repo), ("--ckpt-dir", args.ckpt_dir),
                      ("--config", args.config), ("--data-list", args.data_list),
                      ("--log", args.log)]:
        if val and not val.startswith("/"):
            log(f"  ⚠️ {name}={val!r} 不是绝对路径——变量为空展开成半截路径？"
                f"先 source _paths.sh 再跑")

    ckpt_steps = [s for s in args.ckpts.split(",") if s.strip()]
    ckpt_steps = [int(s) for s in ckpt_steps] if ckpt_steps else []

    la = analyze_log(args.log, args.baseline, args.rise_ratio)
    wa = analyze_wandb(args.wandb_dir)
    ck = run_ckpt_diag(args.repo, args.config, args.ckpt_dir, args.data_list,
                       ckpt_steps, args.scenes, args.in_res, args.tgt_res,
                       args.device, args.seed)

    r2_signals = {}
    if ck.get("available") and len(ck.get("timeline", [])) >= 2:
        r2_signals = eval_r2_signals(ck["timeline"], args.depth_drop,
                                     args.scale_half, args.scale_double,
                                     args.cov_drop)
    r1_signals = dict(la.get("signals", {}))
    r1_signals.update(wa.get("signals", {}))

    rep = {"log_analysis": la, "wandb_analysis": wa, "ckpt_diag": ck,
           "r2_signals": r2_signals}
    rep["verdict"] = verdict(r1_signals, r2_signals)

    print_report(rep)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(rep, f, ensure_ascii=False, indent=2)
        log(f"📄 JSON 报告: {args.out}")


if __name__ == "__main__":
    main()
