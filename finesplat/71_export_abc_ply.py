#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""71_export_abc_ply.py —— 把 70 号评测点的**高斯点云**导出成 PLY，供人工查看。

## 为什么单独写（不在 70 号里加）

70 号是**指标评测**脚本，输出 json + 拼图；本脚本专注**几何导出**。
两者解耦：70 号的改动（口径/自检/诊断）不会影响这里，反之亦然。

## ⚠️ 关键口径：与渲染一致

官方渲染（`2Xplat/src/model/gaussians.py:70-71`）做了两步变换：

```python
opacity = opacity.sigmoid().squeeze(-1)   # pre-sigmoid → 概率
scale   = scale.exp()                      # log-scale → 真实尺度
```

**PLY 必须存变换后的值**，否则用任何查看器（CloudCompare / MeshLab /
SuperSplat）打开都会看到**尺度错得离谱**的点云。这是 3DGS 导出的常见坑。

## 颜色怎么算

`feature` 是 SH 系数 `(N, D, 3)`，`opacity` 是 SH 不透明度 `(N, D, 1)`。
导出时取 **DC 项（0 阶）** 近似颜色（与 `opacity_degree=0` 时的不透明度同理）：

    rgb = 0.5 + C0 * feature[..., 0, :]        其中 C0 = 0.28209479177387814
    alpha = sigmoid(C0 * opacity[..., 0, 0])   # 🔴 2026-12-13 修：opacity 也要乘 C0

🔴 **opacity 的 C0（2026-12-13 修）**：官方渲染链路是
`opacity → _spherical_harmonics(degree=0) → sigmoid`（`model.py:997-1000` +
`gaussians.py:70`），SH 即使 0 阶也会乘 DC 常数 C0。原实现直接
`sigmoid(opacity)` **漏了 C0** → alpha 低估 2~16000 倍（logit=-8.25 时
native 0.0889 vs 漏 C0 的 0.00026，差 340×）→ 高斯几乎全透明 →
PLY 光栅化与 SuperSplat 打开都**发白过曝**。实测对照：native forward
`std=66.15`（正常）vs 漏 C0 的 PLY 渲染 `std=30.15`。
PLY 的 `opacity` 字段存 `C0 * opacity`（等价 logit），viewer 做 sigmoid 即得正确 alpha。

⚠️ 这是**与渲染不完全等价的近似**：渲染走完整 SH 求值（依赖视角），
这里只取 DC 项 → 颜色是无方向的平均色。**看几何形状够用，看颜色细节不准。**

## 坐标：已归一化的模型系

70 号的 `render_scene`（`70_eval_abc_dl3dv.py:411-418`）把相机归一化到
**平均输入相机系 + 单位尺度**（`w2a = inverse(_build_avg_camera_frame(c2w_in))`，
再乘 `1/max|in_n 位置|`）。PLY 里的点在**同一归一化系**下，
所以**与同一次评测的拼图/渲染图对应**，但**不是原始米制**。

## 用法

    # 挑 20 个场景（默认 --limit 20），导出全部评测点
    python finesplat/71_export_abc_ply.py \\
        --repo <2Xplat 仓根> \\
        --scenes-file <测试清单> \\
        --ckpt-a ... --ckpt-b ... --ckpt-c ... \\
        --ckpt-extra C5K=... --ckpt-extra C10K=... \\
        --ply-dir /path/ply_out \\
        --limit 20

    # 只导某一点
    python finesplat/71_export_abc_ply.py ... --only c

每个场景每个点评测点一个 PLY：
    {ply_dir}/{点标签}/{场景}.ply

## 🔴 保密约束（AGENTS.md:72）

**PLY 是黄区的数据产物，绝不入库、绝不 git add。**
只写黄区本地磁盘；需要给 AI 看就贴数字/截图描述，不传文件。
"""
import argparse
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

# 复用 70 号的全部逻辑（取帧/归一化/建模型），不重复实现
import importlib.util
_spec = importlib.util.spec_from_file_location(
    "_abc70", os.path.join(SCRIPT_DIR, "70_eval_abc_dl3dv.py"))
abc70 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(abc70)

SH_C0 = 0.28209479177387814     # 3DGS 标准 0 阶 SH 常数


def log(*a):
    print(*a, flush=True)


def write_ply(path, xyz, f_dc, opacity_logit, scale_log, rot, f_rest=None):
    """写**标准 3DGS PLY**（对齐 graphdeco-inria `GaussianModel.save_ply`）。

    🔴 2026-12-12 修（峰哥报「放进 SuperSplat 里看是黑的」）：
    上一版存的是**激活后**的值，而所有 splat 查看器（SuperSplat / SIBR /
    RealityKit / web player）都按**未激活的原始参数**解析并自己施加激活：

    | 属性 | 标准存法 | viewer 端 | 上一版错在哪 |
    |---|---|---|---|
    | `opacity` | logit（未 sigmoid） | `sigmoid()` | 存了概率 → 被再 sigmoid 一次 |
    | `scale_0..2` | **log**（未 exp） | `exp()` | 存了真实尺度 ~1e-3 → `exp(0.001)≈1.001` 高斯巨大 → 糊成一片/发黑 |
    | `f_dc_0..2` | SH DC **系数** | `0.5 + C0·f_dc` | 存了已换算的 RGB → 颜色算错 |
    | `f_rest_*` | 高阶 SH 系数 | 视角相关颜色 | **完全缺失** → 解析可能异常 |

    标准格式（已核实多个来源一致）：属性顺序为
      x y z / nx ny nz / f_dc_0..2 / f_rest_0..N / opacity / scale_0..2 / rot_0..3
    · `f_rest` 按 **channel-major** 存：先全部 R，再全部 G，最后全部 B。
    · 数量由 SH 阶数定：degree=1 → 3 个/通道 → 共 9 个；degree=3 → 15/通道 → 45。
    · `nx ny nz` 写 0（3DGS 原版就是从点云写入器改的，viewer 不用）。
    · `rot` 是 **w-first** 单位四元数。
    """
    import numpy as np
    n = xyz.shape[0]
    if f_rest is None:
        f_rest = np.zeros((n, 0), dtype=np.float32)
    n_rest = f_rest.shape[1]

    props = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    props += [f"f_rest_{i}" for i in range(n_rest)]
    props += ["opacity", "scale_0", "scale_1", "scale_2",
              "rot_0", "rot_1", "rot_2", "rot_3"]

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment written by finesplat/71_export_abc_ply.py (standard 3DGS layout)\n"
        f"element vertex {n}\n"
        + "".join(f"property float {p}\n" for p in props)
        + "end_header\n"
    )
    nrm = np.zeros((n, 3), dtype=np.float32)
    parts = [xyz.astype(np.float32), nrm, f_dc.astype(np.float32)]
    if n_rest:
        parts.append(f_rest.astype(np.float32))
    parts += [opacity_logit.reshape(n, 1).astype(np.float32),
              scale_log.astype(np.float32),
              rot.astype(np.float32)]
    data = np.concatenate(parts, axis=1)
    assert data.shape[1] == len(props), \
        f"列数 {data.shape[1]} 与属性数 {len(props)} 不符"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(header.encode("ascii"))
        f.write(data.tobytes())
    return os.path.getsize(path)


def export_scene_ply(model, cfg, frames, scene_dir, in_idx, out_idx, dev,
                     in_res, tgt_res, ply_path, point_label):
    """跑一次 forward 拿 gaussians，写 PLY。返回统计 dict。"""
    import numpy as np      # 放在函数开头：下面 load() 里就要用
    import torch

    # 复刻 70 号 render_scene 的归一化（保证与评测口径同坐标系）
    crop = bool(cfg.data.get("square_crop", True))
    from src.utils.dataset_utils import (
        _build_avg_camera_frame,
        _load_frame_image_and_intrinsics,
        _w2c_stack_to_c2w,
    )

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
                # 🔴 2026-12-12 修：原写 `dtype=torch.float32` —— numpy 不认
                #    torch 的 dtype，抛 `TypeError: Cannot interpret
                #    'torch.float32' as a data type`（18 号全部场景失败的原因）。
                #    70 号第 458 行用的是 `np.float32`，这里抄错了。
                torch.from_numpy(np.array(intr, dtype=np.float32)),
                _w2c_stack_to_c2w([frames[i] for i in idx]))

    im_in, kk_in, c2w_in = load(in_idx, in_res)
    im_out, kk_out, c2w_out = load(out_idx, tgt_res)

    w2a = torch.inverse(_build_avg_camera_frame(c2w_in))
    in_n = torch.matmul(w2a.unsqueeze(0), c2w_in)
    out_n = torch.matmul(w2a.unsqueeze(0), c2w_out).clone()
    scale_n = 1.0 / (float(cfg.data.get("scene_scale", 1.0))
                     * in_n[:, :3, 3].abs().max())
    in_n[:, :3, 3] *= scale_n
    out_n[:, :3, 3] *= scale_n

    inp = {"image": im_in[None].to(dev), "fxfycxcy": kk_in[None].to(dev),
           "c2w": in_n[None].to(dev)}
    tgt = {"image": im_out[None].to(dev), "fxfycxcy": kk_out[None].to(dev),
           "c2w": out_n[None].to(dev)}

    with torch.no_grad():
        out = model(inp, tgt)

    g = out.get("gaussians")
    if g is None:
        raise RuntimeError(
            "forward 没返回 gaussians —— 薄壳的 _want_gaussians 没生效。"
            "检查 11_known_camera_two_expert.py 的 forward 是否已打本仓库的补丁")

    xyz = g.xyz[0]                       # (N,3)
    feat = g.feature[0]                  # (N,D,3) SH 系数，**未激活**
    opac_sh = g.opacity[0]               # (N,D_o,1) pre-sigmoid SH
    scale_raw = g.scale[0]               # (N,3) **log-scale**
    rot = g.rotation[0]                  # (N,4)

    # 🔴 2026-12-12 改：**存未激活的原始参数**（标准 3DGS 约定），
    #    viewer 自己施加 sigmoid/exp。上一版存激活后的值 → SuperSplat 再激活一次
    #    → scale 变巨大、颜色算错 → **画面发黑**（峰哥实测）。
    f_dc = feat[:, 0, :]                              # (N,3) SH DC 系数
    # opacity：模型侧是 pre-sigmoid 的 SH 系数；标准 PLY 存 logit，viewer 做 sigmoid。
    # 本模型 opacity_degree=0 → D_o=1，直接取第 0 项即可。
    opacity_logit = opac_sh[:, 0, 0]                  # (N,)
    # 🔴 2026-12-13 修（峰哥质疑「机位帧为啥也发白」追到的根因）：
    #   官方渲染链路是 `opacity → _spherical_harmonics(opacity_degree=0) → sigmoid`
    #   （model.py:997-1000 + gaussians.py:70），SH 即使 0 阶也会乘 DC 常数 C0。
    #   原实现直接 `sigmoid(opacity)` **漏了 C0** → alpha 被低估 2~16000 倍
    #   （logit=-8.25 时 native 0.0889 vs 漏 C0 的 0.00026，差 340×）
    #   → 高斯几乎全透明 → PLY 光栅化/SuperSplat 打开**发白过曝**。
    #   实测：native forward std=66.15（正常）vs 漏 C0 的 PLY 渲染 std=30.15。
    #   颜色侧 `0.5 + C0*f_dc` 一直是乘了 C0 的，只有 opacity 漏了。
    #   标准 3DGS PLY 的 `opacity` 字段是「viewer 直接 sigmoid」的 logit，
    #   所以这里存 `C0 * opacity`（等价 logit），viewer sigmoid 后即得正确 alpha。
    opacity_logit = opacity_logit * SH_C0
    scale_log = scale_raw                             # (N,3) 已是 log

    # f_rest：高阶 SH，**channel-major**（先全部 R，再 G，再 B）
    D = feat.shape[1]
    if D > 1:
        # feat: (N, D, 3) → rest: (N, D-1, 3) → channel-major 展平
        rest = feat[:, 1:, :]                         # (N, D-1, 3)
        f_rest = rest.permute(0, 2, 1).reshape(feat.shape[0], -1)   # (N, 3*(D-1))
    else:
        f_rest = None

    # rot 归一化为单位四元数（w-first，gsplat/3DGS 约定）
    rot = rot / rot.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    # 统计仍用激活后的值（便于人工判读）
    alpha_stat = torch.sigmoid(opacity_logit)
    scale_stat = torch.exp(scale_log)

    geo = _geometry_report(xyz, scale_stat, alpha_stat, in_n[:, :3, 3])

    n = xyz.shape[0]
    sz = write_ply(ply_path,
                   xyz.float().cpu().numpy(),
                   f_dc.float().cpu().numpy(),
                   opacity_logit.float().cpu().numpy(),
                   scale_log.float().cpu().numpy(),
                   rot.float().cpu().numpy(),
                   f_rest.float().cpu().numpy() if f_rest is not None else None)
    out = {
        "n_points": int(n),
        "bytes": int(sz),
        "scale_mean": float(scale_stat.mean()),
        "alpha_mean": float(alpha_stat.mean()),
        "xyz_min": [float(v) for v in xyz.min(0).values],
        "xyz_max": [float(v) for v in xyz.max(0).values],
    }
    out.update(geo)
    return out


def _geometry_report(xyz, scale_true, alpha, cam_centers):
    """几何健康诊断（只读统计，不改 PLY）。

    🔴 2026-12-12 新增：峰哥报「17 号渲染 30dB 正常，但 18 号导出的 PLY 在
    SuperSplat 里只有几片漂浮高斯、转不出可观测视角」。

    为什么要加（机理已在源码核过）：
      · 渲染器 `src/model/gaussians.py` 对 xyz **不做任何变换** → 导出的点就是
        渲染用的点，几何在**输入视角**上成立。
      · `src/model/loss.py:186-257` **没有深度监督**；飞点在自己的视角上投影
        是亚像素（px = scale_true·fx/dist，dist=50 时约 0.0075px）→ 对 L2 贡献
        ≈0 → 梯度≈0 → **永远不会被优化掉**。这是退化解，不是导出 bug。
      · `max_dist=500`（exp448 yaml:84）+ 场景半径≈1 → 正确几何要求 depth logit
        落在 −6.9~−5.1 的窄带，偏大即飞到几十倍半径。

    判读（`frac_far` 是核心指标）：
      · frac_far(r>5) 接近 0 → 几何健康，PLY 的"几片"是查看器取景问题
      · frac_far(r>5) 显著（>5%）→ **退化解坐实**：大量高斯堆在场景外，
        包围盒被撑大 → SuperSplat 按包围盒取景，真实几何缩成中心一个点。
    """
    import numpy as np
    import torch

    p = xyz.detach().float()
    r = p.norm(dim=1)                        # 到归一化系原点的距离
    c = cam_centers.detach().float().to(p.device)

    rep = {}
    rep["r_p50"] = float(r.median())
    rep["r_p90"] = float(torch.quantile(r, 0.90))
    rep["r_p99"] = float(torch.quantile(r, 0.99))
    rep["r_max"] = float(r.max())
    rep["bbox_diag"] = float((p.max(0).values - p.min(0).values).norm())
    for thr in (2.0, 5.0, 20.0):
        rep["frac_far_r%g" % thr] = float((r > thr).float().mean())

    # 可见性：投影半径（像素）。fx 用 448 输入的量级 372 做估计，只作量级判读。
    # 亚像素（<0.05px）的高斯在训练视角上贡献≈0 → 不受惩罚 → 不会被优化掉。
    px = scale_true.detach().float().mean(dim=1) * 372.0 / r.clamp_min(1e-6)
    rep["proj_px_p50"] = float(px.median())
    rep["frac_subpixel"] = float((px < 0.05).float().mean())

    # 每视角分层：gaussians 按 (v, ...) 排布，V 等分。若点数不能整除则跳过。
    n = p.shape[0]
    for v in (10, 6, 12, 24, 32):
        if n % v == 0:
            per = n // v
            rr = r.reshape(v, per)
            rep["per_view_r_med"] = [float(x) for x in rr.median(dim=1).values]
            rep["per_view_frac_far_r5"] = [
                float(x) for x in (rr > 5.0).float().mean(dim=1)]
            break
    rep["n_cams"] = int(c.shape[0])
    return rep


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--scenes-file", required=True)
    ap.add_argument("--ckpt-a", default="")
    ap.add_argument("--ckpt-b", default="")
    ap.add_argument("--ckpt-c", default="")
    ap.add_argument("--ckpt-extra", action="append", default=[])
    ap.add_argument("--cfg-448", default=os.path.join(
        SCRIPT_DIR, "configs/stage1/exp448_p8_gpp64_2xplat.yaml"))
    ap.add_argument("--only", default="", help="只导某点：a / b / c / x0…（逗号分隔）")
    ap.add_argument("--render-res", type=int, default=448)
    ap.add_argument("--input-res-a", type=int, default=224)
    ap.add_argument("--input-res-bc", type=int, default=448)
    ap.add_argument("--ply-dir", required=True, help="PLY 输出根目录")
    ap.add_argument("--heldout-mode", default="official",
                    choices=["official", "strict"],
                    help="与 70 号同：official=对齐官方（target/input 独立选、允许重叠）")
    ap.add_argument("--limit", type=int, default=20,
                    help="只导前 N 个场景（默认 20；0=全部）")
    args = ap.parse_args()

    args.repo = os.path.abspath(args.repo)
    args.scenes_file = os.path.abspath(args.scenes_file)
    args.ply_dir = os.path.abspath(args.ply_dir)

    with open(args.scenes_file, encoding="utf-8") as f:
        cam_paths = [l.strip() for l in f if l.strip()]
    if args.limit:
        cam_paths = cam_paths[:args.limit]
    if not cam_paths:
        raise SystemExit(f"清单为空或 --limit 太小: {args.scenes_file}")

    # ── 评测点（与 70 号一致的构造方式）──
    points = {}
    if args.ckpt_a:
        points["a"] = {"ckpt": args.ckpt_a, "is_a": True,
                       "in_res": args.input_res_a, "label": "A_official224"}
    if args.ckpt_b:
        points["b"] = {"ckpt": args.ckpt_b, "is_a": False,
                       "in_res": args.input_res_bc, "label": "B_migrated448"}
    if args.ckpt_c:
        points["c"] = {"ckpt": args.ckpt_c, "is_a": False,
                       "in_res": args.input_res_bc, "label": "C_finetuned"}
    for i, item in enumerate(args.ckpt_extra or []):
        if "=" not in item:
            raise SystemExit(f"--ckpt-extra 格式应为 `标签=路径`：{item!r}")
        lb, path = item.split("=", 1)
        points[f"x{i}"] = {"ckpt": path.strip(), "is_a": False,
                           "in_res": args.input_res_bc,
                           "label": lb.strip().replace("/", "_")}
    if args.only:
        want = {x.strip().lower() for x in args.only.split(",") if x.strip()}
        points = {k: v for k, v in points.items() if k in want}
    if not points:
        raise SystemExit("没有评测点（检查 --ckpt-* / --only）")

    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log("=" * 78)
    log("A/B/C 高斯点云导出 PLY")
    log("=" * 78)
    log(f"  2Xplat 仓 : {args.repo}")
    log(f"  场景数     : {len(cam_paths)}（--limit {args.limit}）")
    log(f"  评测点     : {list(points.keys())}")
    log(f"  输出目录   : {args.ply_dir}")
    log(f"  设备       : {dev}")
    log("  ⚠️ PLY 是黄区数据产物，**绝不入库 / 绝不 git add**（AGENTS.md:72）")
    log("")

    os.makedirs(args.ply_dir, exist_ok=True)
    stats = {}
    n_ok = n_fail = 0

    for pname, pinfo in points.items():
        log(f"─── 评测点 {pname} ({pinfo['label']}) ckpt={os.path.basename(pinfo['ckpt'])} ───")
        model, cfg, _ = abc70.build_model(
            args.repo, args.cfg_448, pinfo["ckpt"], pinfo["in_res"],
            pinfo["is_a"], dev)
        # 🔴 打开薄壳的 gaussians 透出（默认关闭，不影响 70 号评测）
        model._want_gaussians = True

        out_dir = os.path.join(args.ply_dir, pinfo["label"])
        os.makedirs(out_dir, exist_ok=True)
        stats[pname] = {}

        for cjp in cam_paths:
            scene_dir = os.path.dirname(cjp)
            scene_name = os.path.basename(scene_dir)
            try:
                frames = abc70.load_frames(cjp)
                # 用 heldout 口径取帧（与 70 号一致，固定 SEED）
                in_idx, out_idx = abc70.pick_indices(
                    len(frames), abc70.NUM_INPUT, abc70.NUM_TARGET_HELDOUT,
                    heldout=True, seed=abc70.SEED,
                    heldout_mode=args.heldout_mode)
                ply_path = os.path.join(out_dir, f"{scene_name}.ply")
                st = export_scene_ply(
                    model, cfg, frames, scene_dir, in_idx, out_idx, dev,
                    in_res=pinfo["in_res"], tgt_res=args.render_res,
                    ply_path=ply_path, point_label=pinfo["label"])
                stats[pname][scene_name] = st
                n_ok += 1
                log(f"    ✅ {scene_name}: {st['n_points']:,} 点 "
                    f"{st['bytes']/1e6:.1f} MB  scale均值 {st['scale_mean']:.5f} "
                    f"alpha均值 {st['alpha_mean']:.3f}")
                # 🔴 几何健康（判「几片漂浮」到底是导出问题还是退化解）
                log(f"       半径 r: p50 {st['r_p50']:.3f} p90 {st['r_p90']:.3f} "
                    f"p99 {st['r_p99']:.3f} max {st['r_max']:.1f} | "
                    f"包围盒对角 {st['bbox_diag']:.1f}")
                log(f"       场景外占比: r>2 {st['frac_far_r2']*100:.2f}%  "
                    f"r>5 {st['frac_far_r5']*100:.2f}%  r>20 {st['frac_far_r20']*100:.2f}%  "
                    f"| 亚像素高斯 {st['frac_subpixel']*100:.2f}%")
                if "per_view_r_med" in st:
                    pv = st["per_view_r_med"]
                    pf = st["per_view_frac_far_r5"]
                    log(f"       逐视角 r 中位数: "
                        + " ".join(f"{v:.2f}" for v in pv))
                    log(f"       逐视角 r>5 占比: "
                        + " ".join(f"{v*100:.1f}%" for v in pf))
            except Exception as e:
                n_fail += 1
                log(f"    ⚠️ {scene_name} 失败: {type(e).__name__}: {e}")
                stats[pname][scene_name] = {"error": f"{type(e).__name__}: {e}"}

        del model
        try:
            del cfg
        except NameError:
            pass
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log("")

    # ── 汇总 ──
    log("=" * 78)
    log("导出汇总")
    log("=" * 78)
    log(f"  成功 {n_ok} / 失败 {n_fail}")
    for pname, per in stats.items():
        ok = [v for v in per.values() if "error" not in v]
        if not ok:
            log(f"  {pname} ❌ 无成功场景")
            continue
        npts = [v["n_points"] for v in ok]
        log(f"  {pname} ({points[pname]['label']}): "
            f"{len(ok)}/{len(per)} 场景，点数 min {min(npts):,} / max {max(npts):,}")
        # 🔴 几何健康汇总（把这一段贴回给 AI 就能定论）
        far5 = [v["frac_far_r5"] for v in ok]
        sub = [v["frac_subpixel"] for v in ok]
        rmax = [v["r_max"] for v in ok]
        r99 = [v["r_p99"] for v in ok]
        log(f"      场景外(r>5)占比 均值 {sum(far5)/len(far5)*100:.2f}%  "
            f"最大 {max(far5)*100:.2f}%")
        log(f"      亚像素高斯占比  均值 {sum(sub)/len(sub)*100:.2f}%  "
            f"最大 {max(sub)*100:.2f}%")
        log(f"      r_p99 均值 {sum(r99)/len(r99):.2f}   r_max 最大 {max(rmax):.1f}")
        _verdict = _geometry_verdict(sum(far5) / len(far5), sum(sub) / len(sub))
        log(f"      判定: {_verdict}")
    log("")
    log(f"  PLY 根目录: {args.ply_dir}")
    log("  🔴 保密：这些 PLY 含场景几何，**留在黄区本地，不要上传/不要入库**")
    log("  ⚠️ 颜色是 SH DC 项近似（无方向），看形状可靠、看颜色细节不准")
    log("  ⚠️ 判读要点（别用「17 号渲染 30dB」当几何正常的证据）：")
    log("     · 渲染器对 xyz 零变换 → 导出的点就是渲染用的点；几何只在**输入视角**成立")
    log("     · loss.py:186-257 无深度监督 → 亚像素飞点梯度≈0，**永远优化不掉**")
    log("     · 包围盒被飞点撑大 → SuperSplat 按包围盒取景，真实几何缩成中心一点")
    log("     · 训练是纯自重建（target≡input，159/159 实测）→ 跨视角一致性压力为零")
    return 0 if n_ok else 2


def _geometry_verdict(frac_far5: float, frac_subpixel: float) -> str:
    """按场景外占比与亚像素占比给一句可判读的结论。"""
    if frac_far5 < 0.01 and frac_subpixel < 0.01:
        return ("✅ 几何健康（场景外/亚像素均 <1%）——"
                "SuperSplat 里的「几片」是查看器取景/缩放问题，不是模型退化")
    if frac_far5 >= 0.05:
        return (f"🔴 退化解坐实：{frac_far5*100:.1f}% 高斯堆在 r>5（场景半径≈1），"
                f"包围盒被撑大 → 真实几何在 SuperSplat 里缩成一点。"
                f"根因是无深度监督 + 纯自重建，**不是导出 bug**")
    return (f"⚠️ 轻中度漂浮：场景外 {frac_far5*100:.2f}% / "
            f"亚像素 {frac_subpixel*100:.2f}%，介于健康与退化之间，"
            f"建议加 --heldout-mode strict 复测")


if __name__ == "__main__":
    sys.exit(main())
