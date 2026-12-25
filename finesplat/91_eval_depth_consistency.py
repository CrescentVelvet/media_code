#!/usr/bin/env python3
"""91_eval_depth_consistency.py —— E6 几何评测②：无 GT 深度的数据（DL3DV test），跨视角深度一致性。

回答的问题：「E6 在 Hypersim 上学到的几何，能否迁移到没有深度 GT 的真实数据？」
17 号的 PSNR 对几何不敏感（窗口内插值基线小，深度错了像素几乎不动），这里直接测几何：

  · 输入视角渲染 z 深度 → 按内参/位姿反投影成 3D 点 → 投影到每个 target 视角
  · 与 target 视角自身渲染的 z 深度比较：|z_proj − z_tgt| / z_tgt
    几自洽的几何在任何视角对下都应一致；floater/坍缩的几何会在跨视角时对不上。
  · 另给输入视角 dist 的变异系数 cv（std/mean，越小越坍缩）与 p5/p50/p95，作 71 号同款诊断。

深度渲染复用 90 号的版本无关实现（距离/深度当颜色 + alpha 归一化）。
B/C 并排：B=E3 C80K，C=E6 各档位。用法见 23 号薄壳。
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("_e90", os.path.join(SCRIPT_DIR, "90_eval_depth_geometry.py"))
e90 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e90)
log = e90.log


def reproj_consistency(z_in, a_in, c2w_in, k_in, z_t, a_t, c2w_t, k_t, stride=4):
    """输入视角反投影 → target 视角投影，与 target 渲染 z 比对。返回 (absrel 均值, p90, 样本数) 或 None。"""
    H, W = z_in.shape[-2:]
    dev = z_in.device
    ys, xs = torch.meshgrid(torch.arange(0, H, stride, device=dev), torch.arange(0, W, stride, device=dev),
                            indexing="ij")
    ys, xs = ys.reshape(-1), xs.reshape(-1)
    all_rel = []
    for i in range(z_in.shape[0]):
        z = z_in[i][ys, xs]
        ok = (a_in[i][ys, xs] > 0.5) & (z > 1e-6)
        if not ok.any():
            continue
        fx, fy, cx, cy = [float(v) for v in k_in[i]]
        x = (xs - cx) / fx * z
        y = (ys - cy) / fy * z
        p_cam = torch.stack([x, y, z], -1)                      # (M,3) 输入相机系
        p_w = p_cam @ c2w_in[i][:3, :3].T + c2w_in[i][:3, 3]    # 世界系
        for t in range(z_t.shape[0]):
            q = (p_w - c2w_t[t][:3, 3]) @ c2w_t[t][:3, :3]      # target 相机系（= R_tᵀ(p−c)）
            zq = q[:, 2]
            ok_t = ok & (zq > 1e-6)
            if not ok_t.any():
                continue
            fxt, fyt, cxt, cyt = [float(v) for v in k_t[t]]
            u = torch.round(q[:, 0] / zq * fxt + cxt).long()
            v = torch.round(q[:, 1] / zq * fyt + cyt).long()
            inb = ok_t & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            if not inb.any():
                continue
            uc, vc = u.clamp(0, W - 1), v.clamp(0, H - 1)
            zt = z_t[t][vc, uc]
            m = inb & (a_t[t][vc, uc] > 0.5) & (zt > 1e-6)
            if m.any():
                all_rel.append(((zq - zt).abs() / zt)[m])
    if not all_rel:
        return None
    rel = torch.cat(all_rel)
    return float(rel.mean()), float(torch.quantile(rel, 0.9)), int(rel.numel())


def evaluate_ckpt_no_gt(model, cfg, frames, scene_dir, in_idx, out_idx, res, dev, near, far, degree):
    inp, tgt, scale, gt_img = e90.build_scene(frames, scene_dir, in_idx, out_idx, res, cfg, dev)
    g, render = e90.gaussians_of(model, inp, tgt)
    h = w = res
    rec = {}
    # 输入视角 dist 诊断（无 GT，只看分布形态）
    # stride 感知（2026-12-25）：gpp16 下高斯网格为 (H/2, W/2)，与 90 号 / 12d 同口径
    _s = int(getattr(model.appearance_expert, "gaussian_stride", 1) or 1)
    dist_in = e90.mod12d.recover_dist_map(g.xyz, inp["c2w"], h // _s, w // _s)[0]
    ds = e90.dist_stats(dist_in, torch.ones_like(dist_in, dtype=torch.bool))
    if ds:
        rec.update(dist_p5=ds["p5"], dist_p50=ds["p50"], dist_p95=ds["p95"], dist_cv=ds["cv"])
    rec["opacity_mean"] = float(g.opacity[..., 0].sigmoid().mean())
    # 跨视角 z 深度一致性
    z_in, a_in = e90.render_depth_views(g.xyz[0], g.rotation[0], g.scale[0], g.opacity[0],
                                        inp["c2w"][0], inp["fxfycxcy"][0], h, w, degree, near, far, mode="z")
    z_t, a_t = e90.render_depth_views(g.xyz[0], g.rotation[0], g.scale[0], g.opacity[0],
                                      tgt["c2w"][0], tgt["fxfycxcy"][0], h, w, degree, near, far, mode="z")
    rc = reproj_consistency(z_in, a_in, inp["c2w"][0], inp["fxfycxcy"][0], z_t, a_t, tgt["c2w"][0],
                            tgt["fxfycxcy"][0])
    if rc:
        rec.update(cons_absrel=rc[0], cons_p90=rc[1], cons_n=rc[2])
    rec["psnr"] = e90.psnr_of(render, gt_img)
    return rec


def summarize(rows):
    out = {}
    for k in ("cons_absrel", "cons_p90", "dist_cv", "psnr", "opacity_mean"):
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = float(np.mean(vals)) if vals else None
        out[k + "_n"] = len(vals)
    return out


def main():
    ap = argparse.ArgumentParser(description="E6 几何评测②：无 GT（DL3DV test）跨视角深度一致性")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--scenes-file", required=True, help="DL3DV test 清单（17 号同款，每行一个 json 绝对路径）")
    ap.add_argument("--ckpt", action="append", default=[], required=True, help="标签=路径，可多次；第一个为参照")
    ap.add_argument("--cfg", default=os.path.join(SCRIPT_DIR, "configs/stage1/exp448_p8_gpp64_2xplat.yaml"))
    ap.add_argument("--num-input", type=int, default=10)
    ap.add_argument("--num-target", type=int, default=10)
    ap.add_argument("--res", type=int, default=448)
    ap.add_argument("--windows-per-scene", type=int, default=1)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = torch.device("cuda")
    import gsplat
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(args.cfg)
    degree = int(cfg.model.gaussians.opacity_degree)
    near, far = float(cfg.model.gaussians.near_plane), float(cfg.model.gaussians.far_plane)
    ckpts = [(it.split("=", 1)[0], it.split("=", 1)[1]) for it in args.ckpt]
    for _, p in ckpts:
        if not os.path.isfile(p):
            raise SystemExit(f"❌ ckpt 不存在：{p}")
    scenes = e90.resolve_scene_paths(args.scenes_file)
    if args.limit:
        scenes = scenes[:args.limit]
    log(f"🚀 [91] 跨视角深度一致性：{len(scenes)} 场景 × {len(ckpts)} ckpt；gsplat={getattr(gsplat, '__version__', '?')}")

    result = {"scenes_file": args.scenes_file, "gsplat": getattr(gsplat, "__version__", "?"),
              "seed": args.seed, "ckpts": {}}
    t0 = time.time()
    for label, path in ckpts:
        log(f"\n🏋️ 载入 {label}: {path}")
        model, cfg, loadinfo = e90.mod70.build_model(args.repo, args.cfg, path, args.res, False, dev)
        model.eval()   # ⚠️ 官方 train() 重写未 return self，.eval() 不能链式取值（model.py:918）
        log(f"    load_state_dict: missing={loadinfo.get('missing')} unexpected={loadinfo.get('unexpected')}"
            + ("  ⚠️ unexpected≠0：ckpt 与 yaml 结构不匹配，结果不可信" if loadinfo.get("unexpected") else ""))
        rows = []
        for si, sj in enumerate(scenes):
            frames = e90.mod70.load_frames(sj)
            rng = np.random.default_rng(args.seed + si)
            for wi in range(args.windows_per_scene):
                pv = e90.pick_views(len(frames), args.num_input, args.num_target, rng)
                if pv is None:
                    log(f"  ⚭ {os.path.basename(sj)} 帧 {len(frames)} 不够，跳过")
                    break
                in_idx, out_idx = pv
                try:
                    rec = evaluate_ckpt_no_gt(model, cfg, frames, os.path.dirname(sj), in_idx, out_idx,
                                              args.res, dev, near, far, degree)
                except Exception as e:  # noqa: BLE001
                    log(f"  ⚠️ {os.path.basename(sj)} w{wi} 失败：{type(e).__name__}: {e}")
                    continue
                rec.update(scene=os.path.basename(sj), window=wi)
                rows.append(rec)
                log(f"  {label} {os.path.basename(sj)} w{wi}: cons_absrel={rec.get('cons_absrel', float('nan')):.4f} "
                    f"p90={rec.get('cons_p90', float('nan')):.3f} cv={rec.get('dist_cv', float('nan')):.3f} "
                    f"psnr={rec.get('psnr', float('nan')):.2f}")
        result["ckpts"][label] = {"path": path, "rows": rows, "summary": summarize(rows)}
        del model
        torch.cuda.empty_cache()

    log("\n===== 汇总（场景平均；括号内 = 相对参照的差） =====")
    ref_label = ckpts[0][0]
    ref = result["ckpts"][ref_label]["summary"]
    cols = [("cons_absrel", "一致性AbsRel"), ("cons_p90", "一致性p90"), ("dist_cv", "dist cv"), ("psnr", "PSNR")]
    log("指标".ljust(16) + "".join(l.rjust(18) for l, _ in ckpts))
    for k, name in cols:
        line = name.ljust(16)
        for l, _ in ckpts:
            v = result["ckpts"][l]["summary"].get(k)
            if v is None:
                line += "—".rjust(18)
            elif l == ref_label or ref.get(k) is None:
                line += f"{v:.4f}".rjust(18)
            else:
                line += f"{v:.4f}({v - ref[k]:+.4f})".rjust(18)
        log(line)
    log(f"\n⏱️ {time.time() - t0:.0f}s")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    log(f"✅ 已写 {args.out}")
    log("E6_CONSISTENCY_EVAL_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
