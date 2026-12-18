#!/usr/bin/env python3
"""93_vis_depth.py —— E6 深度监督可视化：GT 图 / 渲染图 / GT 深度 / 预测深度 / 深度差异。

每个测试窗口输出一张图：
  行 = 各 ckpt（第一个为参照 B，其余为 E6 / E6-mix 各档位，并排对比）
  每 ckpt 两行：输入视角（被深度监督）与 target 视角（未被监督，真 3D 一致性）
  五列：GT RGB | 渲染 RGB | GT 深度(米) | 预测深度(米) | |预测−GT|(米)
深度图同一色标（0 ～ 该窗口 GT 深度 p98），无效像素灰；差异图固定 [0, err_clamp]。
预测深度 = 渲染 expected ray-distance（90 号同款，版本无关实现）÷ scale_f。

用法（黄区由 24 号薄壳调用）：
  python 93_vis_depth.py --repo <2Xplat> --scenes-file <hypersim test.txt> \
    --ckpt B=<E3 C80K> --ckpt D40K=<ckpt> --out-dir <dir> [--limit 4] [--windows-per-scene 1]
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
_cmap_depth = None   # 在 main 里初始化（需要先 import matplotlib）：无效像素统一灰色
_cmap_err = None


def to_u8(img):
    """(3,H,W) float[0,1] → (H,W,3) uint8（渲染可能越界，clamp）。"""
    return (img.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)


def run_ckpt_panel(model, cfg, frames, scene_dir, in_idx, out_idx, res, dev, near, far, degree, t_idx, i_idx):
    """返回一个 ckpt 的两组面板：输入视角 i_idx、target 视角 t_idx（均含真实渲染）。

    要展示的输入视角被追加到渲染列表末尾（out_idx + [in_idx[i_idx]]），这样它也有一张渲染图；
    位姿归一化仍只用输入相机（build_scene 的口径不变）。"""
    out_idx_v = list(out_idx) + [in_idx[i_idx]]
    inp, tgt, scale, gt_img = e90.build_scene(frames, scene_dir, in_idx, out_idx_v, res, cfg, dev)
    g, render = e90.gaussians_of(model, inp, tgt)
    h = w = res
    out = {}

    # 所有渲染视角（target T 个 + 末尾 1 个输入视角）一次渲染 expected ray-distance
    gt_t_m, v_t = e90.load_gt_depth(frames, scene_dir, out_idx_v, res, cfg.data.get("square_crop", True))
    ed, al = e90.render_depth_views(g.xyz[0], g.rotation[0], g.scale[0], g.opacity[0],
                                    tgt["c2w"][0], tgt["fxfycxcy"][0],
                                    h, w, degree, near, far, mode="ray")

    def _panel(k, gt_rgb, render_rgb):
        """第 k 个渲染视角的面板；深度指标换回米制。"""
        gt_d_m = gt_t_m[k, 0].numpy()
        # 三种掩码分开：
        #   gt_full    = GT 本身有效（NaN/≤0 除外）——腐蚀只影响指标，不遮盖 GT 深度面板
        #   pred_full  = 渲染置信 alpha>0.5 —— 预测深度面板只在没渲染到处置灰
        #   valid      = 训练/指标口径（腐蚀后 & GT 有效 & alpha）——只用于差异图与指标
        gt_full = gt_d_m > 0
        pred_full = (al[k] > 0.5).cpu().numpy()
        valid = pred_full & v_t[k, 0].to(dev).to(torch.bool).cpu().numpy() & gt_full
        m = e90.depth_metrics(ed[k], (gt_t_m[k, 0] * scale).to(dev), torch.from_numpy(valid).to(dev),
                              floater_min_scene=0.5 * scale) or {}
        return {
            "gt_rgb": gt_rgb, "render_rgb": render_rgb,
            "gt_depth": gt_d_m, "pred_depth": (ed[k] / scale).detach().cpu().numpy(),
            "valid": valid, "gt_full": gt_full, "pred_full": pred_full,
            "mae_m": m.get("mae", float("nan")) / scale if m else float("nan"),
            "absrel": m.get("absrel", float("nan")), "delta1": m.get("delta1", float("nan")),
            "floater": m.get("floater_frac", float("nan")),
            "psnr": e90.psnr_of(render[k], gt_img[k]),
        }

    T = len(out_idx)
    out["target"] = _panel(t_idx, to_u8(gt_img[t_idx]), to_u8(render[t_idx]))
    out["input"] = _panel(T, to_u8(gt_img[T]), to_u8(render[T]))       # 末尾 = 输入视角自重建
    return out


def main():
    ap = argparse.ArgumentParser(description="E6 深度监督可视化（GT/渲染/GT 深度/预测深度/差异）")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--scenes-file", required=True)
    ap.add_argument("--ckpt", action="append", default=[], required=True, help="标签=路径，可多次")
    ap.add_argument("--cfg", default=os.path.join(SCRIPT_DIR, "configs/stage1/exp448_p8_gpp64_2xplat.yaml"))
    ap.add_argument("--num-input", type=int, default=10)
    ap.add_argument("--num-target", type=int, default=10)
    ap.add_argument("--res", type=int, default=448)
    ap.add_argument("--windows-per-scene", type=int, default=1)
    ap.add_argument("--limit", type=int, default=4, help="前 N 个场景")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--target-idx", type=int, default=0, help="展示第几个 target 视角")
    ap.add_argument("--input-idx", type=int, default=0, help="展示第几个输入视角")
    ap.add_argument("--err-clamp", type=float, default=1.0, help="差异图色标上限（米）")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from omegaconf import OmegaConf
    global _cmap_depth, _cmap_err
    _cmap_depth = plt.cm.turbo_r.copy()
    _cmap_depth.set_bad("#b0b0b0")
    _cmap_err = plt.cm.magma.copy()
    _cmap_err.set_bad("#b0b0b0")

    dev = torch.device("cuda")
    cfg0 = OmegaConf.load(args.cfg)
    degree = int(cfg0.model.gaussians.opacity_degree)
    near, far = float(cfg0.model.gaussians.near_plane), float(cfg0.model.gaussians.far_plane)
    ckpts = [(it.split("=", 1)[0], it.split("=", 1)[1]) for it in args.ckpt]
    for _, p in ckpts:
        if not os.path.isfile(p):
            raise SystemExit(f"❌ ckpt 不存在：{p}")
    scenes = e90.resolve_scene_paths(args.scenes_file)[:args.limit]
    os.makedirs(args.out_dir, exist_ok=True)
    log(f"🖼️ [93] {len(scenes)} 场景 × {len(ckpts)} ckpt → {args.out_dir}")

    # 先构造所有 (scene, window) 的输入，再逐 ckpt 跑（模型只加载一次/ckpt）
    jobs = []
    for si, sj in enumerate(scenes):
        frames = e90.mod70.load_frames(sj)
        rng = np.random.default_rng(args.seed + si)
        for wi in range(args.windows_per_scene):
            pv = e90.pick_views(len(frames), args.num_input, args.num_target, rng)
            if pv is None:
                log(f"  ⚭ {os.path.basename(sj)} 帧不够，跳过"); break
            jobs.append((sj, frames, os.path.dirname(sj), pv[0], pv[1], wi))
    results = {j: {} for j in range(len(jobs))}

    for label, path in ckpts:
        log(f"\n🏋️ 载入 {label}: {path}")
        model, cfg, loadinfo = e90.mod70.build_model(args.repo, args.cfg, path, args.res, False, dev)
        model.eval()
        log(f"    load_state_dict: missing={loadinfo.get('missing')} unexpected={loadinfo.get('unexpected')}")
        for ji, (sj, frames, sdir, in_idx, out_idx, wi) in enumerate(jobs):
            try:
                panels = run_ckpt_panel(model, cfg, frames, sdir, in_idx, out_idx, args.res, dev,
                                        near, far, degree, args.target_idx, args.input_idx)
            except Exception as e:  # noqa: BLE001
                log(f"  ⚠️ {os.path.basename(sj)} w{wi} 失败：{type(e).__name__}: {e}"); continue
            results[ji][label] = panels
        del model
        torch.cuda.empty_cache()

    # ---- 画图：每 (scene, window) 一张；行 = ckpt × (输入视角, target 视角) ----
    index = []
    for ji, (sj, frames, sdir, in_idx, out_idx, wi) in enumerate(jobs):
        if not results[ji]:
            continue
        labels = [l for l, _ in ckpts if l in results[ji]]
        # 全窗口统一深度色标：GT 深度 p98（所有 ckpt 共用，便于横向比较）
        all_gt = np.concatenate([results[ji][l][k]["gt_depth"][results[ji][l][k]["valid"]]
                                 for l in labels for k in ("input", "target")
                                 if results[ji][l][k]["valid"].any()] or [np.array([5.0])])
        vmax = float(np.percentile(all_gt, 98))
        nrows, ncols = 2 * len(labels), 5
        # 图内一律英文：matplotlib 默认字体无 CJK 字形（本机实测方块），黄区大概率同样
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.0 * ncols, 2.7 * nrows), squeeze=False,
                                 constrained_layout=True)
        for li, l in enumerate(labels):
            # 第一个 ckpt（B = 初始权重）即「训练前」baseline：行标签写明，对照在行方向（B 行 vs D 行）
            _row_tag = f"{l} = baseline (before)" if li == 0 else f"{l} (after)"
            for ri, kind in enumerate(("input", "target")):
                p = results[ji][l][kind]
                r = 2 * li + ri
                # GT/预测深度显示完整图（无效处灰色），差异图才按指标掩码排除（灰色=不计入指标）
                gt_d = np.ma.masked_where(~p["gt_full"], p["gt_depth"])
                pr_d = np.ma.masked_where(~p["pred_full"], p["pred_depth"])
                err = np.ma.masked_where(~p["valid"], np.abs(p["pred_depth"] - p["gt_depth"]))
                axes[r, 0].imshow(p["gt_rgb"]); axes[r, 0].set_ylabel(
                    f"{_row_tag}\n{'input (supervised)' if kind == 'input' else 'target (unsupervised)'}", fontsize=9)
                axes[r, 1].imshow(p["render_rgb"])
                axes[r, 1].set_title(f"render  PSNR {p['psnr']:.2f} dB", fontsize=8)
                im2 = axes[r, 2].imshow(gt_d, cmap=_cmap_depth, vmin=0, vmax=vmax)
                axes[r, 2].set_title(f"GT depth  p98={vmax:.1f} m", fontsize=8)
                axes[r, 3].imshow(pr_d, cmap=_cmap_depth, vmin=0, vmax=vmax)
                axes[r, 3].set_title(f"pred depth  MAE={p['mae_m']:.3f} m  d1={p['delta1']:.2f}", fontsize=8)
                im4 = axes[r, 4].imshow(err, cmap=_cmap_err, vmin=0, vmax=args.err_clamp)
                axes[r, 4].set_title(f"|pred - GT|  <= {args.err_clamp:.1f} m", fontsize=8)
                for c in range(ncols):
                    axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
        fig.colorbar(im2, ax=axes[:, 2:4].ravel().tolist(), shrink=0.7, label="depth (m)")
        fig.colorbar(im4, ax=axes[:, 4].ravel().tolist(), shrink=0.7, label="error (m)")
        scene = os.path.basename(sj).replace(".json", "")
        fig.suptitle(f"{scene}  window#{wi}  target#{args.target_idx}   rows: first ckpt = baseline (before training),"
                     f" others = after; compare pred-depth / |pred-GT| columns row by row", fontsize=10)
        out_png = os.path.join(args.out_dir, f"{scene}__w{wi}.png")
        fig.savefig(out_png, dpi=110); plt.close(fig)
        log(f"  🖼️ {out_png}")
        index.append({"png": out_png, "scene": scene, "window": wi,
                      "per_ckpt": {l: {k: {kk: results[ji][l][k][kk] for kk in ("mae_m", "absrel", "delta1", "floater", "psnr")}
                                       for k in ("input", "target")} for l in labels}})
    with open(os.path.join(args.out_dir, "index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, ensure_ascii=False, indent=1)
    log(f"✅ {len(index)} 张图 + index.json → {args.out_dir}")
    log("E6_VIS_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
