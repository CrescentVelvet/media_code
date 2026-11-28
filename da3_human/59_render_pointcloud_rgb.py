#!/usr/bin/env python3
"""回投渲染：把三档 DA3 点云投到留出的相机上，与原始视图逐像素对比。

为什么必须 leave-one-out：用视角 j 自己的点渲染 j，反投影后再投回去近似恒等，
PSNR 必然接近无损、没有信息量。只有剔除来源视角，"渲染得像不像"才等价于
跨视角的几何 + 颜色自洽性 —— 这正是三档相机输入的差异所在。

口径（缺一不可）：
  1. 渲染相机固定为 stage1 米制（capture 档的 K/w2c），三档共用同一台虚拟相机；
  2. rgb 档点云套 55 号同款事后 Sim(3)，sfm 档套相机刚体 Sim(3) 到米制；
  3. GT 用 DA3 的 processed_images（与 depth 严格对齐），不用原图 resize —— 后者
     会把 DA3 预处理里的 crop/pad 差异混进 PSNR；
  4. PSNR 分三种口径：本档自身覆盖区 / 三档共同覆盖区（公平比较）/ 中心区（主体）。

Env:
  CASE, OUT_DIR(默认 CASE/depthanything3_pointcloud), MODES=rgb,capture,sfm
  VIEWS=0,4,5（渲染的目标视角）, CONF_PCT=40, SUB=1（点云像素步长）
  FILL_PX=2.5（空洞最近邻填充上限，像素）, PROCESS_RES=704
  MAX_DIST=0（>0 时剔除离渲染相机中心超过该米数的点，压飞点）
  USE_NPZ=1（复读 55 号 npz，不重跑推理；要求 55 号带 SAVE_IMAGES=1）
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

DEFAULT_CASE = "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case1_nopose_recentered"
MODEL_DIR = "/mnt/d/wheel/da3_human_ms"
MODE_LABEL = {"rgb": "无位姿", "capture": "采集位姿", "sfm": "SfM 位姿"}


def dump_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)


def as44_batch(ext):
    ext = np.asarray(ext, dtype=np.float64)
    if ext.shape[1:] == (4, 4):
        return ext
    h = np.tile(np.eye(4, dtype=np.float64), (len(ext), 1, 1))
    h[:, :3, :4] = ext
    return h


def to_uint8(imgs):
    """processed_images 可能是 uint8 或 float[0,1]；直接 astype(uint8) 会把 float 全归零。"""
    a = np.asarray(imgs)
    if a.dtype == np.uint8:
        return a
    if a.max() <= 1.0 + 1e-3:
        return np.clip(a * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return np.clip(a, 0, 255).astype(np.uint8)


def unproject_colored(depth, conf, K, w2c, imgs, thr_list, sub):
    """逐视角反投影，带颜色与来源视角标签。"""
    n, h, w = depth.shape
    pts, cols, ids = [], [], []
    for i in range(n):
        d = depth[i]
        valid = np.isfinite(d) & (d > 0)
        if thr_list is not None:
            valid &= conf[i] >= thr_list[i]
        vidx = np.flatnonzero(valid.reshape(-1))
        if sub > 1 and vidx.size:
            uu0, vv0 = vidx % w, vidx // w
            vidx = vidx[(uu0 % sub == 0) & (vv0 % sub == 0)]
        if vidx.size == 0:
            continue
        uu = (vidx % w).astype(np.float64)
        vv = (vidx // w).astype(np.float64)
        z = d.reshape(-1)[vidx].astype(np.float64)
        k_inv = np.linalg.inv(np.asarray(K[i], dtype=np.float64))
        rays = k_inv @ np.stack([uu, vv, np.ones_like(uu)])
        xc = rays * z[None, :]
        c2w = np.linalg.inv(as44_batch(w2c[i:i + 1])[0])
        xw = (c2w @ np.vstack([xc, np.ones((1, xc.shape[1]))]))[:3].T
        pts.append(xw.astype(np.float64))
        cols.append(imgs[i].reshape(-1, 3)[vidx].astype(np.uint8))
        ids.append(np.full(vidx.size, i, dtype=np.int16))
    if not pts:
        z3 = np.zeros((0, 3))
        return z3, np.zeros((0, 3), np.uint8), np.zeros((0,), np.int16)
    return np.vstack(pts), np.vstack(cols), np.concatenate(ids)


def render(pts, cols, K, w2c, H, W, fill_px):
    """点云 → 图像：每像素取最近点颜色，再用最近邻填充 <= fill_px 的空洞。"""
    from scipy.ndimage import distance_transform_edt

    xyz1 = np.hstack([pts, np.ones((len(pts), 1))])
    xc = (xyz1 @ w2c.T)[:, :3]
    z = xc[:, 2]
    keep = z > 0.05
    xc, z, cc = xc[keep], z[keep], cols[keep]
    if not len(z):
        return np.zeros((H, W, 3), np.uint8), np.zeros((H, W), bool)

    u = K[0, 0] * xc[:, 0] / z + K[0, 2]
    v = K[1, 1] * xc[:, 1] / z + K[1, 2]
    ok = (u >= -0.5) & (u <= W - 0.5) & (v >= -0.5) & (v <= H - 0.5)
    u, v, z, cc = u[ok], v[ok], z[ok], cc[ok]
    if not len(z):
        return np.zeros((H, W, 3), np.uint8), np.zeros((H, W), bool)

    lin = (np.rint(v).astype(np.int64) * W + np.rint(u).astype(np.int64))
    # 每像素取 z 最小的点（z-buffer 的向量化写法）
    zmin = np.full(H * W, np.inf, np.float64)
    np.minimum.at(zmin, lin, z)
    hit = z <= zmin[lin] + 1e-6
    lin_h, c_h = lin[hit], cc[hit]
    _, first = np.unique(lin_h, return_index=True)

    buf = np.zeros((H * W, 3), np.uint8)
    mask = np.zeros(H * W, bool)
    buf[lin_h[first]] = c_h[first]
    mask[lin_h[first]] = True
    img = buf.reshape(H, W, 3)
    mask = mask.reshape(H, W)

    if fill_px > 0 and not mask.all():
        dist, (iy, ix) = distance_transform_edt(~mask, return_indices=True)
        fill = (~mask) & (dist <= fill_px)
        img[fill] = img[iy[fill], ix[fill]]
        mask = mask | fill
    return img, mask


def psnr(a, b, mask):
    if mask.sum() == 0:
        return None
    d = a.astype(np.float64)[mask] - b.astype(np.float64)[mask]
    mse = float((d * d).mean())
    return 99.0 if mse <= 1e-10 else float(10.0 * np.log10(255.0 ** 2 / mse))


def fmt_db(v, nd=2):
    """PSNR 可能是 None（该视角一个点都没覆盖），直接 :.2f 会 TypeError 中断整批。"""
    return "n/a" if v is None else f"{v:.{nd}f}"


def main():
    case = Path(os.environ.get("CASE", DEFAULT_CASE))
    out_root = Path(os.environ.get("OUT_DIR", str(case / "depthanything3_pointcloud")))
    modes = [m.strip() for m in os.environ.get("MODES", "rgb,capture,sfm").split(",") if m.strip()]
    views = [int(x) for x in os.environ.get("VIEWS", "0,4,5").split(",") if x.strip()]
    conf_pct = float(os.environ.get("CONF_PCT", "40"))
    sub = int(os.environ.get("SUB", "1"))
    fill_px = float(os.environ.get("FILL_PX", "2.5"))
    process_res = int(os.environ.get("PROCESS_RES", "704"))
    max_dist = float(os.environ.get("MAX_DIST", "0"))
    if "capture" not in modes:
        sys.exit("❌ 渲染相机取自 capture 档的 stage1 米制相机，MODES 必须含 capture")

    fig_dir = out_root / "figures_render"
    render_dir = out_root / "renders"
    fig_dir.mkdir(parents=True, exist_ok=True)
    render_dir.mkdir(parents=True, exist_ok=True)

    work_root = out_root / "modes"
    export55 = _load_export_module()
    from depth_anything_3.utils.pose_align import align_poses_umeyama
    use_npz = os.environ.get("USE_NPZ", "0") == "1"

    # USE_NPZ=1：直接复用 55 号的 npz（含 SAVE_IMAGES=1 存下的 processed_images），
    # 不再重跑三模式推理。批量场景每案例省 3 次前向（约 35s/案例）。
    model = None
    if not use_npz:
        import torch
        from depth_anything_3.api import DepthAnything3
        model = DepthAnything3.from_pretrained(MODEL_DIR).to("cuda").eval()

    data = {}
    for mode in modes:
        npz_path = work_root / mode / "da3_depth.npz"
        if use_npz:
            print(f"\n{'=' * 70}\n📂 复用 {npz_path}（不重跑推理）", flush=True)
            if not npz_path.is_file():
                sys.exit(f"❌ 缺 {npz_path}；先跑 55 号 MODES={mode} SAVE_IMAGES=1")
            z = np.load(npz_path)
            if z["images"].size == 0:
                sys.exit(f"❌ {npz_path} 未存 images（55 号需 SAVE_IMAGES=1）；"
                         f"回投渲染缺与 depth 严格对齐的 GT")
            depth = z["depth"].astype(np.float32)
            conf = z["conf"].astype(np.float32)
            K = z["intrinsics"].astype(np.float64)
            w2c = as44_batch(z["extrinsics"])
            imgs = z["images"].astype(np.uint8)
            names = [str(x) for x in z["image_names"]]
            ext_in = (as44_batch(z["camera_input_extrinsics"])
                      if z["camera_input_extrinsics"].size else None)
            ext_target = (as44_batch(z["camera_target_extrinsics"])
                          if z["camera_target_extrinsics"].size else None)
            prov = {"source": f"55 号 npz 复用: {npz_path}", "mode": mode}
        else:
            print(f"\n{'=' * 70}\n🚀 推理 {mode}", flush=True)
            files, ext_in, ixt_in, ext_target, prov = export55.load_pose_inputs(
                mode, case, work_root / f"{mode}_input")
            torch.manual_seed(42)
            np.random.seed(42)
            pred = model.inference(
                [str(p) for p in files], extrinsics=ext_in, intrinsics=ixt_in,
                process_res=process_res, infer_gs=True,
                ref_view_strategy="saddle_balanced", export_dir=None, export_format="")
            depth = np.asarray(pred.depth, dtype=np.float32)
            conf = np.asarray(pred.conf, dtype=np.float32)
            K = np.asarray(pred.intrinsics, dtype=np.float64)
            w2c = as44_batch(pred.extrinsics)
            imgs = to_uint8(pred.processed_images)
            names = [Path(p).name for p in files]
            del pred
        thr = np.array([np.percentile(conf[i], conf_pct) for i in range(len(conf))])
        data[mode] = {"depth": depth, "conf": conf, "K": K, "w2c": w2c, "imgs": imgs,
                      "names": names, "thr": thr, "ext_in": ext_in, "ext_target": ext_target,
                      "prov": prov}
        print(f"   depth {depth.shape} imgs {imgs.shape}/{imgs.dtype} "
              f"K0={np.round(K[0, 0, 0], 2)} 视角 {len(names)}", flush=True)

    ref = data["capture"]
    ref_ext = ref["ext_target"] if ref["ext_target"] is not None else ref["ext_in"]
    H, W = ref["depth"].shape[1:]
    idx_ref = {n: i for i, n in enumerate(ref["names"])}

    # ---------- 统一到 stage1 米制 ----------
    unify = {}
    for mode in modes:
        D = data[mode]
        if mode == "capture":
            unify[mode] = {"T": (np.eye(3), np.zeros(3), 1.0), "how": "官方归一后即 stage1 米制",
                           "view_ref": np.arange(len(D["names"]))}
            continue
        if mode == "rgb":
            R, t, s = align_poses_umeyama(ref_ext, D["w2c"], ransac=True, random_state=42)
            how = "事后 Umeyama Sim(3)（与 55 号同款参数）"
            view_ref = np.arange(len(D["names"]))
        else:
            idx = [idx_ref[n] for n in D["names"]]
            R, t, s = align_poses_umeyama(ref_ext[idx], D["w2c"], ransac=len(idx) >= 10,
                                          random_state=42)
            how = "相机刚体 Sim(3)：SfM 世界 → stage1 米制（仅用于比较，非官方步骤）"
            view_ref = np.asarray(idx)
        c = np.linalg.inv(D["w2c"])[:, :3, 3]
        c_ref = np.linalg.inv(ref_ext[view_ref])[:, :3, 3]
        err = np.linalg.norm(s * (c @ R.T) + t - c_ref, axis=1)
        unify[mode] = {"T": (R, t, s), "how": how, "view_ref": view_ref,
                       "cam_err_mean_m": round(float(err.mean()), 5),
                       "cam_err_max_m": round(float(err.max()), 5)}
        print(f"🧭 {mode} → stage1: scale={s:.6f} 相机误差 mean={err.mean():.4f} "
              f"max={err.max():.4f} m", flush=True)

    # ---------- 渲染（结果留在内存，供共同覆盖区复用） ----------
    results, cache = {}, {}
    for mode in modes:
        D = data[mode]
        R, t, s = unify[mode]["T"]
        P, C, src = unproject_colored(D["depth"], D["conf"], D["K"], D["w2c"], D["imgs"],
                                      D["thr"], sub)
        P = s * (P @ R.T) + t
        src_ref = unify[mode]["view_ref"][src]
        if max_dist > 0:
            cc = np.linalg.inv(ref_ext)[:, :3, 3].mean(0)
            far = np.linalg.norm(P - cc, axis=1) > max_dist
            P, C, src_ref = P[~far], C[~far], src_ref[~far]
            print(f"\n✂️ {mode}: 剔除 {int(far.sum()):,} 个 >{max_dist:g}m 的点", flush=True)
        print(f"\n🎨 {mode}: {len(P):,} 点 / {len(D['names'])} 视角", flush=True)
        per_view = {}
        for j in views:
            keep = src_ref != j  # leave-one-out：不用该视角自己的点
            img, mask = render(P[keep], C[keep], ref["K"][j], ref_ext[j], H, W, fill_px)
            # 未覆盖像素填浅灰：仅显示用，PSNR 仍只在 mask 内统计
            img_show = img.copy()
            img_show[~mask] = np.array([236, 236, 236], np.uint8)
            cache[(mode, j)] = (img, mask, img_show)
            gt = ref["imgs"][j]
            view = {"psnr_own": psnr(img, gt, mask),
                    "coverage": round(float(mask.mean()), 4)}
            cy, cx = H // 2, W // 2
            ry, rx = int(H * 0.35), int(W * 0.35)
            center = np.zeros_like(mask)
            center[cy - ry:cy + ry, cx - rx:cx + rx] = True
            view["psnr_center"] = psnr(img, gt, mask & center)
            per_view[f"view_{j:02d}"] = view
            _save_png(render_dir / f"{mode}_view{j:02d}.png", img_show)
            keep_self = src_ref == j
            img_s, mask_s = render(P[keep_self], C[keep_self], ref["K"][j], ref_ext[j],
                                   H, W, fill_px)
            view["psnr_self_only"] = psnr(img_s, gt, mask_s)
            print(f"   视角 {j}: PSNR={fmt_db(view['psnr_own'])} dB 覆盖={view['coverage']:.1%} "
                  f"中心={fmt_db(view['psnr_center'])} dB | 自检(仅自身视角)="
                  f"{fmt_db(view['psnr_self_only'])} dB", flush=True)
        results[mode] = per_view

    # ---------- 共同覆盖区（同一批像素上比较，避免"覆盖多反而吃亏"） ----------
    common = {}
    for j in views:
        m_common = np.logical_and.reduce([cache[(m, j)][1] for m in modes])
        for mode in modes:
            q = results[mode][f"view_{j:02d}"]
            q["psnr_common"] = psnr(cache[(mode, j)][0], ref["imgs"][j], m_common)
            q["coverage_common"] = round(float(m_common.mean()), 4)
        common[f"view_{j:02d}"] = round(float(m_common.mean()), 4)
        line = " | ".join(f"{MODE_LABEL.get(m, m)} {fmt_db(results[m]['view_%02d' % j]['psnr_common'])}"
                          for m in modes)
        print(f"🤝 视角 {j}: 共同覆盖 {m_common.mean():.1%} | {line} dB", flush=True)

    summary = {
        "case": case.name, "protocol": "leave_one_out_point_cloud_render",
        "modes": modes, "render_views": views, "conf_percentile_per_view": conf_pct,
        "pixel_stride": sub, "fill_px": fill_px, "process_res": process_res,
        "max_dist_m": max_dist or None,
        "render_camera": "stage1 米制（capture 档 K/w2c），三档共用",
        "gt": "DA3 processed_images（与 depth 严格对齐）",
        "per_mode": results, "common_coverage": common,
        "frame_unification": {m: {k: v for k, v in u.items() if k not in ("T", "view_ref")}
                              for m, u in unify.items()},
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scope": "leave-one-out 回投渲染，PSNR 反映跨视角几何+颜色自洽，非真值精度；"
                 "空洞按最近邻填充 <= fill_px，未填充区域不计入 PSNR",
    }
    dump_json(out_root / "render_summary.json", summary)
    _figures(modes, results, views, render_dir, fig_dir, summary, H, W, ref, data)
    print(f"\n🎉 完成: {out_root / 'render_summary.json'}", flush=True)


def _save_png(path, img):
    import cv2
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


def _load_export_module():
    from importlib.util import module_from_spec, spec_from_file_location
    spec = spec_from_file_location("export55", SCRIPT_DIR / "55_export_da3_pointcloud.py")
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _figures(modes, results, views, render_dir, fig_dir, summary, H, W, ref, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    for fp in ("/home/velvet/.local/share/fonts/msyh.ttc",
               "/usr/share/fonts/truetype/msttcorefonts/msyh.ttc",
               "/mnt/c/Windows/Fonts/msyh.ttc"):
        if Path(fp).is_file():
            try:
                fm.fontManager.addfont(fp)
                break
            except Exception:
                pass
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "figure.facecolor": "white",
                         "axes.facecolor": "white", "savefig.dpi": 200})

    import cv2
    rows = [("原始视图（GT）", None)] + [(MODE_LABEL.get(m, m), m) for m in modes]
    fig, axes = plt.subplots(len(rows), len(views), figsize=(3.6 * len(views),
                                                            3.55 * len(rows)))
    if len(views) == 1:
        axes = axes[:, None]
    for r, (label, mode) in enumerate(rows):
        for c, j in enumerate(views):
            ax = axes[r][c]
            if mode is None:
                img = ref["imgs"][j]
            else:
                img = cv2.cvtColor(cv2.imread(str(render_dir / f"{mode}_view{j:02d}.png")),
                                   cv2.COLOR_BGR2RGB)
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(f"视角 {j}", fontsize=14, pad=6)
            if c == 0:
                ax.set_ylabel(label, fontsize=15, labelpad=10)
            if mode is not None:
                q = results[mode][f"view_{j:02d}"]
                ax.text(0.02, 0.02, f"{fmt_db(q['psnr_own'], 1)} dB", transform=ax.transAxes,
                        fontsize=12, color="white",
                        bbox=dict(facecolor="black", alpha=0.55, pad=2.5, lw=0))
    fig.suptitle("点云回投渲染（leave-one-out）· 与原始视图逐像素对比 · 角标为 PSNR\n"
                 "灰色 = 该视角无点覆盖（剔除自身视角的正常结果），不计入 PSNR",
                 fontsize=12.5, y=0.998)
    fig.tight_layout(rect=[0.015, 0, 0.995, 0.955])
    fig.savefig(fig_dir / "f04_render_vs_gt.png")
    plt.close(fig)

    # 横置版（3 视角 × 4 列 = GT + 三档），给 16:9 幻灯片用
    cols = [("原始视图（GT）", None)] + [(MODE_LABEL.get(m, m), m) for m in modes]
    fig, axes = plt.subplots(len(views), len(cols), figsize=(12.8, 9.4))
    if len(views) == 1:
        axes = axes[None, :]
    for r, j in enumerate(views):
        for c, (label, mode) in enumerate(cols):
            ax = axes[r][c]
            if mode is None:
                img = ref["imgs"][j]
            else:
                img = cv2.cvtColor(cv2.imread(str(render_dir / f"{mode}_view{j:02d}.png")),
                                   cv2.COLOR_BGR2RGB)
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if r == 0:
                ax.set_title(label, fontsize=15, pad=7)
            if c == 0:
                ax.set_ylabel(f"视角 {j}", fontsize=15, labelpad=10)
            if mode is not None:
                q = results[mode][f"view_{j:02d}"]
                ax.text(0.025, 0.025, f"{fmt_db(q['psnr_own'], 1)} dB", transform=ax.transAxes,
                        fontsize=12.5, color="white",
                        bbox=dict(facecolor="black", alpha=0.55, pad=2.5, lw=0))
    fig.tight_layout(rect=[0.012, 0, 0.998, 0.985])
    fig.savefig(fig_dir / "f06_render_grid.png")
    plt.close(fig)

    # 指标柱状图：三档 × 三视角 PSNR
    fig, ax = plt.subplots(figsize=(9.6, 4.4))
    COL = {"rgb": "#1A3358", "capture": "#3C6795", "sfm": "#6E90B8"}
    x = np.arange(len(views))
    w = 0.26
    for k, mode in enumerate(modes):
        vals = [results[mode][f"view_{j:02d}"]["psnr_own"] or 0 for j in views]
        ax.bar(x + (k - 1) * w, vals, w, color=COL.get(mode, "#666"),
               label=MODE_LABEL.get(mode, mode))
        for xi, v in zip(x + (k - 1) * w, vals):
            ax.text(xi, v + 0.25, f"{v:.1f}", ha="center", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels([f"视角 {j}" for j in views], fontsize=13)
    ax.set_ylabel("PSNR（dB，越高越好）", fontsize=13)
    ax.set_title("回投渲染质量：同机位、同点位、同 GT", fontsize=14)
    ax.grid(True, axis="y", color="#eeeeee")
    ax.legend(frameon=False, fontsize=12)
    fig.tight_layout()
    fig.savefig(fig_dir / "f05_render_psnr.png")
    plt.close(fig)
    print(f"🖼️ 图已输出: {fig_dir}", flush=True)


if __name__ == "__main__":
    main()
