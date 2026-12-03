#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""evaluate_stage1_native.py —— 1-a / 1-b 原生模型的固定验证集评测器。

## 为什么必须单独写一个（不能改 26 号 MINE 复用 c 段评测器）

三层机制性原因，均已实测：

1. **键集不同（不是配置疏漏）**。1-a ckpt 的 `model`/`ema` 各 **228** 键，官方
   `train/stage1_224res.pt` 的 `ema` 是 **914** 键。`evaluate_stage1.py:342-349`
   有硬门 `if ks != kr: return fail(...)`（该门用于替官方 `strict=False` 把关，
   本身合理）。把 26 号 MINE 改指 1-a 只会得到 `EVAL_FAILED`，一个数字都出不来。
   本脚本因此把门改成**自一致门**：`ckpt.ema` 的键集与形状必须等于本模型自身的
   `state_dict()`。既保留"不许静默混入别的权重"的约束，又不需要官方参照。

2. **模型形态不同**。1-a/1-b 是纯 MVP（`model.mvp.MVPModel` /
   `model.mvp_offset.MVPModel`），没有 DA3 `pose_regressor`，也不经 FineSplat 的
   Stage-2 外壳。本脚本按训练 yaml 直接构建 MVP 侧模型。

3. **必须走训练分支，不能走推理分支**（本轮实测，最容易踩的坑）。
   `mvp.py:254` 的 `inference_mode` 分支把 Prope 网格**硬编码为 60x34**（对应
   960x544）；而 1-a 配置是 224x224、patch_size=4，需要 28x28（stage2）与 14x14
   （stage3）。`prope_custom.py:223` 有
   `assert seqlen == cameras * patches_x * patches_y`，走推理分支在 224 下会直接
   assert 失败。故本脚本构建模型时**不给 config 加 `inference` 段**
   （即 `inference_mode=False`），拿到与训练完全一致的 Prope 网格与
   `GaussianRenderer.apply` 渲染路径。

## 协议（与 c 段同帧身份，但数字不可与 c 段相减）

- 场景集：`--scene-set monitor31` 读入仓固定清单（31 项，缺一即失败）。
  monitor31 与训练清单 10347 **零重叠**（实测）。
- 帧身份：读官方 `eval_ctx{N}_tgt8.json`，context/target 逐帧固定，与 c 段同一份
  fixture；`context ∩ target` 必须为空（有断言，否则等于拿看过的视角当未见视角）。
- 预处理：直接调用 FineSplat `src/utils/dataset_utils.py`（lanczos
  resize-to-cover 224² + 中心方裁 + w2c→c2w + 平均相机帧归一化），与官方推理路径
  逐函数相同，不自己重写一份。
- 指标：直接调用 FineSplat `src/utils/metric_utils.py::_save_metrics`
  （PSNR 内部 clamp、SSIM win=11 gaussian、LPIPS vgg），分辨率 224。
  **渲染以未 clamp 的 raw 值进入评分**：官方 `metric_utils.py:257-259` 明确
  "Deliberately unclamped"，只有 PSNR 内部 clamp。故 raw 交给 `_save_metrics`，
  另存 clamp 副本仅用于 PNG 与诊断；report 记录 raw min/max 与越界比例。

**边界**：本脚本的数只用于 **1-a 各 ckpt 之间的趋势比较**，以及 1-b 交接连续性
判断。参照物是 `train/stage1_224res.pt`（官方 README 明确它是 Stage-1 训练产物，
供 Stage-2 使用），**不是**端到端微调的 `finesplat_224res.pt`；即便对这份
Stage-1 权重也不能直接相减——官方是 92 通道（gpp4+SH1）且经过 1-b 及后续增训，
本轮是 224 通道（patch4/16高斯/SH0），**模型形态不同**。本报告也不代表官方
1-a 120K 终点，更不代表完整 Stage-1。

**质量诊断不是判定门，但必须出现在报告里**（否则等于把"能跑"当"效果好"）：
`flat_baseline_psnr`（逐视角 PSNR 再取均值，**与模型 summary 同构**）、
`render_vs_gt_corr`、`grad_energy_ratio`（相邻像素差分能量比，仅描述高频细节量，
**不是锐度百分比、不是几何精度**）。若模型 PSNR 不高于平坦基线 + 0.2，报告显式打
`[WARN render near-flat]`；但低 PSNR 也可能来自错位或曝光偏差，不能仅凭该阈值
断定画面塌成单色，须结合渲染图与 corr。

## 判定门（可被负例检出，见 test_eval_native.py）

- ckpt 存在 / 非目录 / 有 ema / 键集与形状自一致        → 不符即 fail
- 场景可用性（json 存在、帧数够、ctx∩tgt 空、在 fixture 内）→ --strict 缺一即 fail
- 每场景三指标有限、per_view 帧集合 == fixture target
- 无重复目录 / 无缺场景 / 无集外场景
- 渲染值非有限                                          → fail

**质量诊断不是判定门，但必须出现在报告里**（否则等于把"能跑"当"效果好"）：
`flat_baseline_psnr`（用 GT 逐通道均值填满得到的 PSNR）、`render_vs_gt_corr`、
`grad_energy_ratio`。若模型 PSNR 不高于平坦基线 + 0.2，报告显式打
`[WARN render near-flat]`，不允许只印 EVAL_OK 就结束。

## 用法

  python evaluate_stage1_native.py \
    --repo /data/00950754/repos/MVP \
    --fs-repo /data/00950754/repos/FineSplat \
    --config /data/sata/00950754/stage1_formal/yaml/1a.yaml \
    --ckpt /data/sata/00950754/stage1_formal/ckpt_1a/ckpt_0000000000012000.pt \
    --data-root /data/sata/00950754/dl3dv/dl3dv_480_fs \
    --scene-set monitor31 --views 6 --strict \
    --out-base /data/00950754/output/stage1_eval_native

负例回归（CPU、无需 GPU/无需真模型）：
  python test_eval_native.py evaluate_stage1_native.py /tmp/w
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

METRICS = ("psnr", "lpips", "ssim")
# 与 c 段一致的聚合容差：summary 必须约等于 mean(per_view)，防"指标独立注入"
AGG_TOL = {"psnr": 1e-4, "ssim": 1e-4, "lpips": 2e-3}
AGG_REL_TOL = {"psnr": 1e-3, "ssim": 2e-3, "lpips": 5e-3}
# 质量告警阈值：模型 PSNR 不高于"平坦填色基线"这么多，就认为渲染几乎无结构
NEAR_FLAT_MARGIN = 0.2


# --------------------------------------------------------------------------- #
# 纯函数层：身份 / 场景预检 / 产物判定（不依赖 torch，CPU 可回归）
# --------------------------------------------------------------------------- #
def sha256_full(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_partial(path, head=16 << 20):
    """大 ckpt 身份 hash：大小 + 首尾各 head 字节，避免对 5GB 全量哈希。"""
    h = hashlib.sha256()
    size = os.path.getsize(path)
    h.update(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(head))
        if size > 2 * head:
            f.seek(-head, os.SEEK_END)
            h.update(f.read(head))
    return h.hexdigest()


def is_finite(v):
    return isinstance(v, (int, float)) and v == v and abs(v) != float("inf")


def ckpt_identity(ckpt):
    """返回 (存在? , 类型, hash)。缺文件不让 sha256 抛栈。"""
    if os.path.isdir(ckpt):
        return True, "DIR", "DIR"
    if not os.path.isfile(ckpt):
        return False, "MISSING", "MISSING"
    return True, "FILE", sha256_partial(ckpt)


def check_ckpt_against(ck, expected_shapes):
    """自一致门：ckpt['ema'] 的键集与形状必须等于本模型 state_dict。

    为什么不用官方参照：1-a 是 228 键、官方成品 914 键，两者模型形态本就不同
    （1-a 无 DA3 位姿分支；高斯头 224 通道 = patch4/16高斯/SH0，官方 92 通道 =
    gpp4/SH1）。拿官方键集当门会把正确的 1-a 权重判死。改用"与本模型自一致"，
    仍能拦住 Stage-2 权重、别的阶段 ckpt、以及键在但形状被改过的破损文件。
    """
    if not isinstance(ck, dict):
        return False, "ckpt 顶层不是 dict（类型 %s）" % type(ck).__name__
    if "ema" not in ck:
        return False, "ckpt 缺 'ema' 键（顶层=%s）" % list(ck)[:8]
    ema = ck["ema"]
    if not isinstance(ema, dict):
        return False, "ckpt['ema'] 不是 dict"
    ks, ke = set(ema), set(expected_shapes)
    if ks != ke:
        miss, extra = sorted(ke - ks)[:5], sorted(ks - ke)[:5]
        return (False, "ema 键集 != 本模型 state_dict（缺 %d 项 e.g. %s；多 %d 项 e.g. %s）"
                % (len(ke - ks), miss, len(ks - ke), extra))
    bad = []
    for k in sorted(ke):
        got = tuple(getattr(ema[k], "shape", ()))
        want = tuple(expected_shapes[k])
        if got != want:
            bad.append("%s ckpt%s vs model%s" % (k, got, want))
    if bad:
        return False, "ema 形状不符 %d 处（e.g. %s）" % (len(bad), bad[:3])
    return True, ""


def load_fixture(json_path):
    with open(json_path, encoding="utf-8") as f:
        d = json.load(f)
    if isinstance(d, list):
        return {it["scene_name"]: it for it in d}
    if not isinstance(d, dict):
        raise ValueError("fixture 格式不支持: %s" % type(d))
    return d


def check_scenes(data_root, ids, fixture):
    """返回 (可用场景, [(id, 原因)])。"""
    ok, bad = [], []
    for sid in ids:
        # 先判协议身份再判数据：不在 fixture 里是**协议错误**（比缺数据更严重），
        # 若先报"缺 json"会把协议问题误诊成数据问题。
        info = fixture.get(sid)
        if info is None:
            bad.append((sid, "not_in_fixture"))
            continue
        jp = os.path.join(data_root, "test", sid, "opencv_cameras.json")
        if not os.path.isfile(jp):
            bad.append((sid, "no opencv_cameras.json"))
            continue
        ctx = list(info.get("context") or [])
        tgt = list(info.get("target") or [])
        if not ctx or not tgt:
            bad.append((sid, "fixture context/target 为空"))
            continue
        ov = sorted(set(ctx) & set(tgt))
        if ov:
            # target 与 context 重合 = 拿"看过的视角"当"未见视角"，指标虚高
            bad.append((sid, "context/target 重合 %s" % ov[:4]))
            continue
        try:
            with open(jp, encoding="utf-8") as f:
                nfr = len(json.load(f).get("frames", []))
        except Exception as e:  # noqa: BLE001
            bad.append((sid, "bad_json:%s" % e))
            continue
        need = max(ctx + tgt) + 1
        if nfr < need:
            bad.append((sid, "frames %d < need %d" % (nfr, need)))
            continue
        ok.append(sid)
    return ok, bad


def collect_metrics(out_dir):
    """扫描 per-scene 目录，返回原始逐目录记录（不折叠 key，供唯一性检查）。"""
    recs = []
    if not os.path.isdir(out_dir):
        return recs
    for d in sorted(os.listdir(out_dir)):
        sub = os.path.join(out_dir, d)
        mjp = os.path.join(sub, "metrics.json")
        if not os.path.isdir(sub) or not os.path.isfile(mjp):
            continue
        m = re.fullmatch(r"\d+_(.+)", d)
        rec = {"dir": d, "scene": m.group(1) if m else d, "has_summary": False,
               "metrics": {}, "views": [], "pv_mean": {}, "per_view_ok": False,
               "issues": [], "diag": {}}
        try:
            with open(mjp, encoding="utf-8") as f:
                mm = json.load(f)
        except Exception as e:  # noqa: BLE001
            rec["issues"].append("metrics.json 不可读: %s" % e)
            rec["diag"] = _read_diag(sub)
            recs.append(rec)
            continue
        summ = mm.get("summary")
        if not isinstance(summ, dict):
            rec["issues"].append("无 'summary' 块（schema 不符）")
            rec["diag"] = _read_diag(sub)
            recs.append(rec)
            continue
        rec["has_summary"] = True
        sname = summ.get("scene_name")
        if not sname:
            rec["issues"].append("summary.scene_name 缺失/空（身份未核）")
        elif sname != rec["scene"]:
            rec["issues"].append("summary.scene_name %r != 目录 %r"
                                 % (sname, rec["scene"]))
        for k in METRICS:
            v = summ.get(k)
            rec["metrics"][k] = float(v) if is_finite(v) else None
            if rec["metrics"][k] is None:
                rec["issues"].append("summary.%s 缺失/非有限" % k)
        pv = mm.get("per_view")
        if not isinstance(pv, list) or not pv:
            rec["issues"].append("per_view 空/缺失")
        else:
            views, pv_bad = [], 0
            acc = {k: [] for k in METRICS}
            for it in pv:
                if isinstance(it, dict):
                    views.append(it.get("view"))
                    for k in METRICS:
                        if is_finite(it.get(k)):
                            acc[k].append(float(it[k]))
                    if not all(is_finite(it.get(k)) for k in METRICS):
                        pv_bad += 1
                else:
                    pv_bad += 1
            rec["views"] = views
            # 转 set 之前先查重复：条目级重复帧会被 set 折叠后查不出
            dups = sorted({v for v in views if views.count(v) > 1})
            if dups:
                rec["issues"].append("per_view 帧重复: %s" % dups[:4])
            rec["per_view_ok"] = (pv_bad == 0)
            if pv_bad:
                rec["issues"].append("%d 条 per_view 指标非有限" % pv_bad)
            rec["pv_mean"] = {k: (sum(vs) / len(vs) if len(vs) == len(pv) else None)
                              for k, vs in acc.items()}
        rec["diag"] = _read_diag(sub)
        recs.append(rec)
    return recs


def _read_diag(sub):
    p = os.path.join(sub, "diagnostics.json")
    if not os.path.isfile(p):
        return {}
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:  # noqa: BLE001
        return {}


def judge(recs, good, fixture, strict_structure=True):
    """判定每场景指标是否可用。返回 (per_scene, failures, structural)。"""
    raw = [r["scene"] for r in recs]
    dup = sorted({s for s in raw if raw.count(s) > 1})
    got = set(raw)
    missing = sorted(set(good) - got)
    unexpected = sorted(got - set(good))
    structural = {"duplicate_scenes": dup,
                  "missing_scenes": missing[:40],
                  "unexpected_scenes": unexpected[:40],
                  "dirs_with_metrics": len(recs)}

    failures = []
    if strict_structure:
        if dup:
            failures.append("重复场景目录: %s" % dup[:5])
        if missing:
            failures.append("%d 个场景无产物（e.g. %s）" % (len(missing), missing[:3]))
        if unexpected:
            failures.append("集外场景产出指标: %s（疑随机替换）" % unexpected[:5])

    per_scene = {}
    goodset = set(good)
    for r in recs:
        s = r["scene"]
        if s not in goodset:
            continue
        if not r["has_summary"] or any(r["metrics"].get(k) is None for k in METRICS):
            failures.append("%s: summary 缺失/非有限" % s[:12])
            continue
        tgt = set(fixture[s]["target"])
        if len(r["views"]) != len(tgt):
            failures.append("%s: per_view %d 条 != target %d（疑帧重复/缺失）"
                            % (s[:12], len(r["views"]), len(tgt)))
            continue
        if set(r["views"]) != tgt:
            failures.append("%s: per_view 帧集合 != fixture target" % s[:12])
            continue
        if not r["per_view_ok"]:
            failures.append("%s: per_view 有非有限项" % s[:12])
            continue
        bad_agg = []
        for k in METRICS:
            pm = r["pv_mean"].get(k)
            if pm is None:
                continue
            dv = abs(r["metrics"][k] - pm)
            rel = dv / max(abs(pm), 1e-12)
            if dv > AGG_TOL[k] and rel > AGG_REL_TOL[k]:
                bad_agg.append("%s:%.2e" % (k, dv))
        if bad_agg:
            failures.append("%s: summary != mean(per_view)（%s，非官方聚合）"
                            % (s[:12], ", ".join(bad_agg)))
            continue
        if r["issues"]:
            failures.append("%s: %s" % (s[:12], r["issues"][0]))
            continue
        per_scene[s] = dict(r["metrics"])
    return per_scene, failures, structural


def summarize_diag(recs, per_scene):
    """把逐场景诊断汇总；返回 (agg, near_flat_scenes)。"""
    flats, cors, ratios = [], [], []
    raws_lo, raws_hi, oobs = [], [], []
    near = []
    for r in recs:
        if r["scene"] not in per_scene:
            continue
        d = r["diag"] or {}
        f = d.get("flat_baseline_psnr")
        c = d.get("render_vs_gt_corr")
        ra = d.get("grad_energy_ratio")
        if is_finite(f):
            flats.append(float(f))
        if is_finite(c):
            cors.append(float(c))
        if is_finite(ra):
            ratios.append(float(ra))
        for key, bucket, fn in (("raw_render_min", raws_lo, min),
                                ("raw_render_max", raws_hi, max)):
            v = d.get(key)
            if is_finite(v):
                bucket.append(float(v))
        o = d.get("raw_render_out_of_range_frac")
        if is_finite(o):
            oobs.append(float(o))
        if is_finite(f) and per_scene[r["scene"]]["psnr"] <= float(f) + NEAR_FLAT_MARGIN:
            near.append(r["scene"])
    agg = {
        "flat_baseline_psnr_mean": (sum(flats) / len(flats)) if flats else None,
        "render_vs_gt_corr_mean": (sum(cors) / len(cors)) if cors else None,
        "grad_energy_ratio_mean": (sum(ratios) / len(ratios)) if ratios else None,
        "raw_min": min(raws_lo) if raws_lo else None,
        "raw_max": max(raws_hi) if raws_hi else None,
        "raw_out_of_range_frac_mean": (sum(oobs) / len(oobs)) if oobs else None,
        "n_with_diag": len(flats),
    }
    return agg, near


def _mean_median(vals):
    vs = sorted(vals)
    n = len(vs)
    if not n:
        return None, None
    mean = sum(vs) / n
    med = vs[n // 2] if n % 2 else (vs[n // 2 - 1] + vs[n // 2]) / 2
    return mean, med


# --------------------------------------------------------------------------- #
# 推理 + 指标（需要 torch / GPU）
# --------------------------------------------------------------------------- #
def build_model(config_path, repo):
    """按训练 yaml 构建原生模型（inference_mode=False，即与训练同一条分支）。

    关键：**不给 config 加 `inference` 段**。加了会走 mvp.py:254 的推理分支，
    那里 Prope 网格硬编码 60x34（960x544），224 分辨率下 assert 失败。
    """
    sys.path.insert(0, repo)
    # cwd 必须留在 MVP 仓：`model/loss.py:37` 用**相对路径**
    # `./imagenet-vgg-verydeep-19.mat` 加载 VGG 权重，且文件缺失时会 `os.system(wget ...)`
    # ——在评测机上绝不能因 cwd 不对而触发联网下载或静默换权重。
    os.chdir(repo)
    mat = os.path.join(repo, "imagenet-vgg-verydeep-19.mat")
    if not os.path.isfile(mat):
        raise SystemExit(
            "MVP 仓缺 imagenet-vgg-verydeep-19.mat（LossComputer 的相对路径依赖）。"
            "该文件缺失时 model/loss.py 会尝试 wget 联网下载，评测不允许这种静默副作用。"
            "路径: %s" % mat)

    from omegaconf import OmegaConf
    from easydict import EasyDict as edict
    import importlib

    cfg = OmegaConf.load(config_path)
    if "inference" in cfg:
        raise SystemExit(
            "配置含 inference 段 → 会走推理分支（Prope 网格硬编码 60x34/960x544），"
            "224 分辨率下不可用。请传训练 yaml（如 yaml/1a.yaml）。")
    mcfg = edict(OmegaConf.to_container(cfg, resolve=True))
    if not mcfg.model.get("class_name"):
        raise SystemExit("配置缺 model.class_name")
    mod, cls = mcfg.model.class_name.rsplit(".", 1)
    Model = importlib.import_module(mod).__dict__[cls]
    model = Model(mcfg)

    h = int(mcfg.data.resize_h)
    w = int(mcfg.data.get("resize_w", h))
    ps = int(mcfg.model.patch_size)
    want2 = (w // (ps * 2), h // (ps * 2))
    want3 = (w // (ps * 4), h // (ps * 4))
    a2, a3 = model.attention2, model.attention3
    if (a2.patches_x, a2.patches_y) != want2:
        raise SystemExit("Prope 网格不符：attention2=%s 期望 %s"
                         % ((a2.patches_x, a2.patches_y), want2))
    if (a3.patches_x, a3.patches_y) != want3:
        raise SystemExit("Prope 网格不符：attention3=%s 期望 %s"
                         % ((a3.patches_x, a3.patches_y), want3))

    meta = {
        "class_name": mcfg.model.class_name,
        "resize_h": h, "resize_w": w,
        "patch_size": ps,
        "sh_degree": int(mcfg.model.gaussians.sh_degree),
        "opacity_degree": int(mcfg.model.gaussians.opacity_degree),
        "train_stage": mcfg.training.get("train_stage", None),
        "state_dict_n": len(model.state_dict()),
        "prope_grid_stage2": list(want2),
        "prope_grid_stage3": list(want3),
        "inference_mode": False,
    }
    return model, mcfg, meta


def load_ema_weights(model, ck):
    import torch
    ema = ck["ema"]
    shapes = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    ok, why = check_ckpt_against(ck, shapes)
    if not ok:
        raise SystemExit("CKPT_MISMATCH: %s" % why)
    # strict=True：键集/形状已逐项核对过，这里再禁一次静默缺键
    model.load_state_dict({k: ema[k] for k in shapes}, strict=True)
    step = ck.get("param_update_step", ck.get("fwdbwd_pass_step", ck.get("step", "?")))
    return step


def eval_one_scene(model, mcfg, fs_repo, scene_dir, scene_name, info, out_dir):
    """单场景：官方预处理 → 前向 → 指标 + 诊断。返回 (metrics_summary, diag)。"""
    import numpy as np
    import torch
    import torchvision

    from src.utils.dataset_utils import (
        _build_avg_camera_frame, _load_frame_image_and_intrinsics,
        _w2c_stack_to_c2w,
    )
    from src.utils.metric_utils import _save_metrics

    with open(os.path.join(scene_dir, "opencv_cameras.json"), encoding="utf-8") as f:
        frames = json.load(f)["frames"]
    h = int(mcfg.data.resize_h)
    w = int(mcfg.data.get("resize_w", h))
    crop = bool(mcfg.data.get("square_crop", True))

    def load(idx):
        imgs, intr = [], []
        for i in idx:
            t, k = _load_frame_image_and_intrinsics(frames[i], scene_dir, h, w,
                                                    crop, "lanczos")
            imgs.append(t)
            intr.append(k)
        return (torch.stack(imgs),
                torch.from_numpy(np.array(intr, dtype=np.float32)),
                _w2c_stack_to_c2w([frames[i] for i in idx]))

    ctx, tgt_idx = list(info["context"]), list(info["target"])
    ti, ti_k, ti_c = load(tgt_idx)
    ii, ii_k, ii_c = load(ctx)

    # 与官方 `_normalize_poses_to_input_frame` 逐行等价
    w2a = torch.inverse(_build_avg_camera_frame(ii_c))
    ii_c = torch.matmul(w2a.unsqueeze(0), ii_c)
    ti_c = torch.matmul(w2a.unsqueeze(0), ti_c)
    scale = 1.0 / (float(mcfg.data.get("scene_scale", 1.0))
                   * ii_c[:, :3, 3].abs().max())
    ii_c[:, :3, 3] *= scale
    ti_c[:, :3, 3] *= scale

    dev = next(model.parameters()).device
    inp = {"image": ii[None].to(dev), "fxfycxcy": ii_k[None].to(dev),
           "c2w": ii_c[None].to(dev)}
    tgt = {"image": ti[None].to(dev), "fxfycxcy": ti_k[None].to(dev),
           "c2w": ti_c[None].to(dev)}

    with torch.no_grad():
        out = model(inp, tgt)
    render = out["render"]
    if not torch.isfinite(render).all():
        n_bad = int((~torch.isfinite(render)).sum())
        raise RuntimeError("渲染含 %d 个非有限值（NaN/Inf）" % n_bad)

    # **原始渲染值必须原样进入官方评分**（2026-12-03 审查 P2）：
    # FineSplat `metric_utils.py:257-259` 明确"Deliberately unclamped"——只有
    # compute_psnr 内部 clamp，SSIM/LPIPS 不 clamp。若先把渲染截到 [0,1] 再算，
    # LPIPS/SSIM 就与官方口径不一致。故：
    #   raw  → 交给 _save_metrics（官方评分）
    #   r01  → 只用于存 PNG / 诊断（显示与视觉产物）
    # 同时记录 raw min/max 与越界比例，使"越界多少"可核查，而不是靠猜。
    raw = render[0].detach().float()
    g_raw = ti.to(dev).float()          # GT 本身在 [0,1]，但仍不 clamp，保持一致
    r = raw.clamp(0, 1)                 # 仅用于落盘 PNG / 诊断

    below = int((raw < 0).sum())
    above = int((raw > 1).sum())
    tot = raw.numel()
    oob = {
        "raw_min": float(raw.min()),
        "raw_max": float(raw.max()),
        "raw_below0_frac": below / tot if tot else 0.0,
        "raw_above1_frac": above / tot if tot else 0.0,
        "raw_out_of_range_frac": (below + above) / tot if tot else 0.0,
    }

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "rendering"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "target"), exist_ok=True)
    for i in range(r.shape[0]):
        torchvision.utils.save_image(r[i], os.path.join(out_dir, "rendering", "%d.png" % i))
        torchvision.utils.save_image(g_raw[i], os.path.join(out_dir, "target", "%d.png" % i))
    with open(os.path.join(out_dir, "target_indices.txt"), "w", encoding="utf-8",
              newline="\n") as f:
        f.write("\n".join(str(i) for i in tgt_idx) + "\n")
    with open(os.path.join(out_dir, "input_indices.txt"), "w", encoding="utf-8",
              newline="\n") as f:
        f.write("\n".join(str(i) for i in ctx) + "\n")

    # 指标用官方实现；传 raw（未 clamp），与官方评测路径同口径
    _save_metrics(g_raw, raw, np.array(tgt_idx), out_dir, scene_name)
    with open(os.path.join(out_dir, "metrics.json"), encoding="utf-8") as f:
        summ = json.load(f)["summary"]

    # ---- 质量诊断（不是判定门，但不许省略）----
    def psnr(a, b):
        mse = ((a.clamp(0, 1) - b.clamp(0, 1)) ** 2).mean()
        return float(-10 * torch.log10(mse.clamp_min(1e-12)))

    flat = g_raw.mean(dim=(2, 3), keepdim=True).expand_as(g_raw)  # 每视角逐通道均值填满

    def corr(a, b):
        a = a.flatten() - a.flatten().mean()
        b = b.flatten() - b.flatten().mean()
        d = float(a.norm() * b.norm())
        return float((a @ b) / d) if d > 0 else 0.0

    def grad_energy(x):
        dx = (x[..., 1:] - x[..., :-1]).abs().mean()
        dy = (x[..., 1:, :] - x[..., :-1, :]).abs().mean()
        return float(dx + dy)

    ge_r, ge_g = grad_energy(r), grad_energy(g_raw)

    # **聚合口径必须与模型 PSNR 同构**（2026-12-03 审查 P2）：
    # 模型 summary 是"逐视角 PSNR 再取均值"，平坦基线若用"所有视角 pooled MSE 再取
    # log"，log 非线性会让基线系统性偏低（实测 13.4298 vs 13.4538，差 0.024dB），
    # 从而夸大"超出基线的收益"。故此处一律先逐视角算 PSNR，再跨视角取均值。
    # 同时保留 pooled 值仅作诊断留痕，不参与任何判定或对外引用。
    pv_psnr = [psnr(r[i], g_raw[i]) for i in range(r.shape[0])]
    pv_flat = [psnr(flat[i], g_raw[i]) for i in range(r.shape[0])]
    flat_pv_mean = float(sum(pv_flat) / len(pv_flat))
    diag = {
        "flat_baseline_psnr": flat_pv_mean,          # 主口径：逐视角均值（与模型同构）
        "flat_baseline_psnr_pooled": psnr(flat, g_raw),  # 仅留痕，禁止用于比较
        "flat_baseline_aggregation": "per_view_mean",
        "render_vs_gt_corr": float(np.mean([corr(r[i], g_raw[i]) for i in range(r.shape[0])])),
        "grad_energy_ratio": (ge_r / ge_g) if ge_g > 0 else None,
        "grad_energy_note": "相邻像素差分的平均绝对能量比；不是锐度百分比，也不代表几何精度",
        "render_std": float(r.std()),
        "gt_std": float(g_raw.std()),
        "render_mean": float(r.mean()),
        "gt_mean": float(g_raw.mean()),
        "per_view_psnr": pv_psnr,
        "per_view_flat_psnr": pv_flat,
        # raw 渲染值域留痕：官方评分用未 clamp 的 raw，这里记录越界程度
        "raw_render_min": oob["raw_min"],
        "raw_render_max": oob["raw_max"],
        "raw_render_below0_frac": oob["raw_below0_frac"],
        "raw_render_above1_frac": oob["raw_above1_frac"],
        "raw_render_out_of_range_frac": oob["raw_out_of_range_frac"],
    }
    with open(os.path.join(out_dir, "diagnostics.json"), "w", encoding="utf-8",
              newline="\n") as f:
        json.dump(diag, f, ensure_ascii=False, indent=2)
    return summ, diag

def resolve_scene_ids(args):
    """返回 (scene_ids, 说明dict)。monitor31 必须读入仓固定清单，不运行时推导。"""
    note = {}
    if args.scene_set == "monitor31":
        # 必须读入仓清单：运行时从 test_scenes.txt 推导会让协议随上游静默改名
        pin = args.scenes_file or os.path.join(SCRIPT_DIR, "monitor31_scenes.txt")
        if not os.path.isfile(pin):
            raise SystemExit("monitor31 清单不存在: %s" % pin)
        with open(pin, encoding="utf-8") as f:
            ids = sorted(l.strip() for l in f if l.strip())
        if len(ids) != 31:
            raise SystemExit("monitor31 清单应为 31 项，实际 %d: %s" % (len(ids), pin))
        note = {"scene_list_path": pin, "scene_list_sha256": sha256_full(pin),
                "protocol_family": "monitor31"}
        return ids, note
    p = args.scenes_file or args.scene_set
    if not os.path.isfile(p):
        raise SystemExit("场景清单不存在: %s" % p)
    with open(p, encoding="utf-8") as f:
        ids = sorted(l.strip() for l in f if l.strip())
    note = {"scene_list_path": p, "scene_list_sha256": sha256_full(p),
            "protocol_family": os.path.basename(p)}
    return ids, note


def main():
    ap = argparse.ArgumentParser(
        description="1-a / 1-b 原生 MVP 模型固定验证集评测器")
    ap.add_argument("--repo", required=True, help="MVP 部署根（含 model/、data/）")
    ap.add_argument("--fs-repo", required=True,
                    help="FineSplat 部署根（借用其 dataset_utils / metric_utils）")
    ap.add_argument("--config", required=True,
                    help="训练 yaml（1-a/1-b 的实际 yaml）；不得含 inference 段")
    ap.add_argument("--ckpt", required=True, help="显式 .pt 文件（禁目录）")
    ap.add_argument("--data-root", required=True,
                    help="含 test/<id>/opencv_cameras.json 的根")
    ap.add_argument("--views", type=int, default=6, choices=[6, 12, 24],
                    help="context 视角数；决定读哪个 fixture")
    ap.add_argument("--scene-set", default="monitor31",
                    help="monitor31 | <txt 文件路径>")
    ap.add_argument("--scenes-file", default="", help="自定义清单路径")
    ap.add_argument("--out-base", required=True)
    ap.add_argument("--label", default="", help="报告子目录名（默认 ckpt stem）")
    ap.add_argument("--strict", action="store_true",
                    help="场景不全即失败（默认剔除并标 incomplete）")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 个场景（调试用）")
    args = ap.parse_args()

    tag = args.label or os.path.splitext(os.path.basename(args.ckpt))[0]
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    # ---- 先建运行身份目录：任何失败都能落盘报告 ----
    exists, kind, ck_hash = ckpt_identity(args.ckpt)
    identity = "run_%s_%d_%s" % (time.strftime("%Y%m%d_%H%M%S"), os.getpid(),
                                 ck_hash[:8] if len(ck_hash) == 64 else "bad")
    out_run = os.path.join(args.out_base, "%dv" % args.views, tag, identity)
    os.makedirs(out_run, exist_ok=True)

    report = {
        "started": started, "kind": "stage1_native",
        "ckpt": args.ckpt, "ckpt_sha256_head_tail": ck_hash,
        "config": args.config, "repo": args.repo, "fs_repo": args.fs_repo,
        "views": args.views, "scene_set": args.scene_set,
        "run_dir": out_run, "label": tag,
        "status": "running", "fail_reasons": [],
    }

    def write_report():
        tmp = os.path.join(out_run, "report.json.tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        os.replace(tmp, os.path.join(out_run, "report.json"))

    def fail(reason):
        report.setdefault("fail_reasons", []).append(reason)
        report["status"] = "failed"
        report["ended"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        try:
            write_report()
        except Exception as e:  # noqa: BLE001
            print("report 写入失败: %s" % e, file=sys.stderr)
        print("EVAL_FAILED: %s" % reason)
        return 2

    # ---- 1. ckpt 身份（存在性先于 hash，缺文件不抛栈）----
    if kind == "DIR":
        return fail("ckpt 是目录；必须给显式文件")
    if kind == "MISSING":
        return fail("ckpt 文件不存在: %s" % args.ckpt)
    import torch  # noqa: PLC0415  (env python 才有 torch)
    try:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    except Exception as e:  # noqa: BLE001
        return fail("torch.load ckpt 失败: %s" % e)
    report["ckpt_top_keys"] = list(ck)[:12] if isinstance(ck, dict) else str(type(ck))

    # ---- 2. 构建原生模型（inference_mode=False）+ 自一致门 ----
    try:
        model, mcfg, meta = build_model(args.config, args.repo)
    except SystemExit as e:
        return fail("模型构建失败: %s" % e)
    report["model"] = meta
    print("model: %s  state_dict %d  keys  prope2=%s prope3=%s" % (
        meta["class_name"], meta["state_dict_n"],
        meta["prope_grid_stage2"], meta["prope_grid_stage3"]))

    try:
        step = load_ema_weights(model, ck)
    except SystemExit as e:
        return fail(str(e).replace("CKPT_MISMATCH: ", "ema 自一致门失败: "))
    report["step"] = step
    report["ema_keys"] = len(ck["ema"])
    print("ckpt ok: %d ema keys, step=%s（与本模型 state_dict 逐键同形）"
          % (len(ck["ema"]), step))

    # ---- 3. 场景预检 ----
    try:
        ids, snote = resolve_scene_ids(args)
        report.update(snote)
    except SystemExit as e:
        return fail(str(e))
    fixture_path = os.path.join(args.fs_repo,
                                "src/data/DL3DV/eval_ctx%d_tgt8.json" % args.views)
    if not os.path.isfile(fixture_path):
        return fail("fixture 不存在: %s" % fixture_path)
    report["fixture_path"] = fixture_path
    report["fixture_sha256"] = sha256_full(fixture_path)
    fixture = load_fixture(fixture_path)

    good, bad = check_scenes(args.data_root, ids, fixture)
    # **完整性以"原始请求集合"为准，不以截断后的 good 为准**（2026-12-03 审查 P2）。
    # 原实现先设 complete_protocol 再被 --limit 截断，导致 `--strict --limit 2`
    # 会报 status=succeeded / complete_protocol=true / n_scenes=2，把 2/31 写成完整成功。
    report["scenes_wanted"] = len(ids)
    report["scenes_usable"] = len(good)
    report["scenes_rejected"] = [(s, r) for s, r in bad][:40]
    report["complete_protocol"] = (len(good) == len(ids))
    print("scenes: want=%d usable=%d rejected=%d" % (len(ids), len(good), len(bad)))
    for s, why in bad[:10]:
        print("  REJECT %s… %s" % (s[:16], why))
    if not good:
        return fail("无可用场景（0/%d）" % len(ids))
    if bad and args.strict:
        return fail("--strict: %d 个场景不可用（usable %d/%d）— 协议不完整"
                    % (len(bad), len(good), len(ids)))
    if args.limit < 0:
        return fail("--limit 不能为负（传 %d）" % args.limit)
    if args.limit:
        # 调试子集必须显式降级身份：它是子集，永远不是完整协议。
        good = good[:args.limit]
        report["limited_to"] = len(good)
        report["complete_protocol"] = False
        print("--limit: 只跑 %d/%d 个场景（调试，结果不可作正式引用）"
              % (len(good), len(ids)))
        if args.strict:
            # strict 的语义是"协议必须完整"；子集与之直接冲突，不能报成功。
            return fail("--strict 与 --limit 冲突：%d/%d 场景是调试子集，"
                        "不是完整协议（协议不完整即失败）"
                        % (len(good), len(ids)))

    # ---- 4. 逐场景推理 ----
    # FineSplat 的 `src` 包必须在 sys.path 上（eval_one_scene 里 `from src.utils...`
    # 读的是 fs_repo 的 dataset_utils / metric_utils，不是 MVP 仓的）。
    # 注意 build_model 已 os.chdir 到 MVP 仓（LossComputer 的相对路径依赖），
    # cwd 不在 fs_repo，所以这里必须显式加绝对路径，不能靠 cwd 兜底。
    fs_abs = os.path.abspath(args.fs_repo)
    if fs_abs not in sys.path:
        sys.path.insert(0, fs_abs)
    for m, p in (("src", os.path.join(fs_abs, "src")),):
        if not os.path.isdir(p):
            return fail("fs-repo 结构不符，缺 %s（需 FineSplat 部署根）" % p)
    try:
        import src.utils.dataset_utils as _du  # noqa: F401,PLC0415
        import src.utils.metric_utils as _mu   # noqa: F401,PLC0415
    except Exception as e:  # noqa: BLE001
        return fail("无法导入 FineSplat 工具模块（sys.path 未命中 %s）: %s: %s"
                    % (fs_abs, type(e).__name__, e))
    for mod_, want in ((_du, "dataset_utils"), (_mu, "metric_utils")):
        got = os.path.abspath(getattr(mod_, "__file__", ""))
        if not got.startswith(fs_abs + os.sep):
            return fail("导入到的 %s 不在 fs-repo 内：%s（期望前缀 %s）"
                        % (want, got, fs_abs))
    report["fs_modules"] = {
        "dataset_utils": os.path.abspath(_du.__file__),
        "metric_utils": os.path.abspath(_mu.__file__),
    }
    print("fs utils: %s / %s" % (os.path.basename(_du.__file__),
                                 os.path.basename(_mu.__file__)))

    model = model.cuda()
    model.eval()   # 注意：MVPModel 覆写 train() 不返回 self，不能链式 .eval().cuda()
    n_param = sum(p.numel() for p in model.parameters())
    report["n_params"] = n_param
    print("moved to cuda, params=%d" % n_param)

    t_all = time.time()
    per_diag = {}
    for i, sid in enumerate(good):
        sdir = os.path.join(args.data_root, "test", sid)
        odir = os.path.join(out_run, "%06d_%s" % (i + 1, sid))
        t0 = time.time()
        try:
            summ, diag = eval_one_scene(model, mcfg, args.fs_repo, sdir, sid,
                                        fixture[sid], odir)
        except Exception as e:  # noqa: BLE001
            return fail("场景 %s… 推理/指标失败: %s: %s"
                        % (sid[:16], type(e).__name__, e))
        per_diag[sid] = diag
        print("[%2d/%2d] %s… psnr=%.3f (flat %.3f) corr=%.3f ge=%.3f  %.1fs"
              % (i + 1, len(good), sid[:16], summ["psnr"],
                 diag["flat_baseline_psnr"], diag["render_vs_gt_corr"],
                 diag["grad_energy_ratio"] or 0.0, time.time() - t0))
    report["infer_seconds"] = round(time.time() - t_all, 1)

    # ---- 5. 产物判定 ----
    recs = collect_metrics(out_run)
    per_scene, failures, structural = judge(recs, good, fixture)
    report.update(structural)
    if failures:
        report["scene_failures"] = failures[:40]
        return fail("%d 项产物判定失败（e.g. %s）" % (len(failures), failures[:3]))
    if len(per_scene) != len(good):
        return fail("通过判定的场景 %d != 预期 %d" % (len(per_scene), len(good)))

    # ---- 6. 汇总 ----
    mean, median = {}, {}
    for k in METRICS:
        vs = [v[k] for v in per_scene.values()]
        mean[k], median[k] = _mean_median(vs)
    agg, near_flat = summarize_diag(recs, per_scene)

    report["status"] = "succeeded"
    report["mean"] = mean
    report["median"] = median
    report["n_scenes"] = len(per_scene)
    report["per_scene"] = per_scene
    report["per_scene_diag"] = per_diag
    report["diag_agg"] = agg
    report["near_flat_scenes"] = near_flat[:20]
    report["near_flat_margin"] = NEAR_FLAT_MARGIN
    report["incomplete_note"] = ("" if report["complete_protocol"] else
                                 "实际 %d/%d 场景，非完整固定协议"
                                 % (len(good), len(ids)))
    report["scope_note"] = (
        "本结果的数只用于 1-a/1-b 各 ckpt 之间的趋势比较与交接连续性判断。"
        "参照物是 `train/stage1_224res.pt`（官方 README 明确它是 **Stage-1 训练产物**，"
        "供 Stage-2 使用），**不是**端到端微调后的 `finesplat_224res.pt`。"
        "即便如此也不能直接相减：官方那份是 92 通道（gpp4 + SH1）并经过 1-b 及后续增训，"
        "本轮是 224 通道（patch4/16高斯/SH0），模型形态不同。"
        "本报告也不代表官方 1-a 120K 终点。")
    report["quality_note"] = (
        "`grad_energy_ratio` 是相邻像素差分能量比，只能说明渲染有多少高频细节，"
        "**不是锐度百分比、不是几何精度、不是 SSIM 的替代**。"
        "PSNR 偏低可能来自错位、曝光/颜色偏差或细节缺失，"
        "因此**不能仅凭该比值低于某阈值就断定画面塌成单色**；"
        "是否单色要看渲染图与 `render_vs_gt_corr`。")
    report["ended"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    write_report()

    # per-scene csv
    import csv
    with open(os.path.join(out_run, "per_scene.csv"), "w", encoding="utf-8",
              newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["scene", "psnr", "lpips", "ssim",
                    "flat_baseline_psnr", "render_vs_gt_corr", "grad_energy_ratio"])
        for s in good:
            m = per_scene[s]
            d = per_diag.get(s, {})
            w.writerow([s, m["psnr"], m["lpips"], m["ssim"],
                        d.get("flat_baseline_psnr", ""),
                        d.get("render_vs_gt_corr", ""),
                        d.get("grad_energy_ratio", "")])

    # ---- 7. 打印（含质量告警，绝不只印 OK）----
    print("")
    print("== stage1 native eval: %s ==" % tag)
    print("  ckpt step        : %s" % report["step"])
    print("  scenes           : %d" % len(per_scene))
    print("  PSNR   mean/med   : %.3f / %.3f" % (mean["psnr"], median["psnr"]))
    print("  LPIPS  mean/med   : %.4f / %.4f" % (mean["lpips"], median["lpips"]))
    print("  SSIM   mean/med   : %.4f / %.4f" % (mean["ssim"], median["ssim"]))
    print("  flat baseline PSNR: %.3f  (逐视角均值，与模型 PSNR 同口径；模型须明显高于此值)"
          % (agg["flat_baseline_psnr_mean"] if agg["flat_baseline_psnr_mean"] is not None
             else float("nan")))
    print("  raw render range  : [%.3f, %.3f]  越界 %.4f%%（官方评分用未 clamp 的 raw）"
          % (agg["raw_min"] if agg["raw_min"] is not None else float("nan"),
             agg["raw_max"] if agg["raw_max"] is not None else float("nan"),
             100.0 * (agg["raw_out_of_range_frac_mean"] or 0.0)))
    print("  render-vs-GT corr : %.3f  (0=无结构相关)"
          % (agg["render_vs_gt_corr_mean"] if agg["render_vs_gt_corr_mean"] is not None
             else float("nan")))
    print("  grad energy ratio : %.4f  (相邻像素差分能量比；不是锐度百分比)"
          % (agg["grad_energy_ratio_mean"] if agg["grad_energy_ratio_mean"] is not None
             else float("nan")))
    if near_flat:
        print("")
        print("[WARN render near-flat] %d/%d 场景的 PSNR 不高于平坦基线+%.1f：%s"
              % (len(near_flat), len(per_scene), NEAR_FLAT_MARGIN,
                 [s[:12] for s in near_flat[:5]]))
        print("  → 这些场景的渲染几乎没有超出「整幅平均色」的信息量。")
        print("  → 但低 PSNR 也可能来自错位/曝光偏差，须结合渲染图与 corr 判断，"
              "不能仅凭本行断定单色塌缩。")
    note = "" if report["complete_protocol"] else " [INCOMPLETE]"
    print("")
    print("EVAL_OK run=%s%s" % (out_run, note))
    if not report["complete_protocol"] and args.strict:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
