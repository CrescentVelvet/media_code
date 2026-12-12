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
    alpha = sigmoid(opacity[..., 0, 0])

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


def write_ply(path, xyz, rgb, alpha, scale, rot):
    """写二进制 PLY（含标准 3DGS 属性：scale/rot/opacity）。

    属性名沿用 3DGS 惯例（CloudCompare / SuperSplat / gsplat 都能识别）：
      x y z, nx ny nz, f_dc_0..2, opacity, scale_0..2, rot_0..3
    ⚠️ 这里存的 scale 是**已 exp 的真实尺度**，与 3DGS 官方导出的 log-scale 不同。
       若用 SuperSplat 这类按 log-scale 解析的查看器，颜色/尺度会显示异常，
       但**几何位置是对的** —— 看形状用 CloudCompare/MeshLab 更稳。
    """
    import numpy as np
    n = xyz.shape[0]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
        "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
        "end_header\n"
    )
    nrm = np.zeros((n, 3), dtype=np.float32)
    data = np.concatenate(
        [xyz.astype(np.float32),
         nrm,
         rgb.astype(np.float32),
         alpha.reshape(n, 1).astype(np.float32),
         scale.astype(np.float32),
         rot.astype(np.float32)],
        axis=1,
    )
    assert data.shape[1] == 17, f"列数应为 17，实际 {data.shape[1]}"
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

    # 🔴 与渲染一致的两步变换（gaussians.py:70-71）
    xyz = g.xyz[0]                       # (N,3)
    feat = g.feature[0]                  # (N,D,3) SH
    opac_sh = g.opacity[0]               # (N,D,1) pre-sigmoid SH
    scale_raw = g.scale[0]               # (N,3) log-scale
    rot = g.rotation[0]                  # (N,4)

    opacity = torch.sigmoid(opac_sh).squeeze(-1)        # (N,D)
    scale = torch.exp(scale_raw)                        # (N,3) 真实尺度

    # 颜色取 DC 项（见模块 docstring 的近似说明）
    rgb = (0.5 + SH_C0 * feat[:, 0, :]).clamp(0, 1)     # (N,3)
    alpha = opacity[:, 0]                               # (N,)

    # rot 归一化（gsplat 要求单位四元数）
    rot = rot / rot.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    n = xyz.shape[0]
    sz = write_ply(ply_path,
                   xyz.float().cpu().numpy(),
                   rgb.float().cpu().numpy(),
                   alpha.float().cpu().numpy(),
                   scale.float().cpu().numpy(),
                   rot.float().cpu().numpy())
    return {
        "n_points": int(n),
        "bytes": int(sz),
        "scale_mean": float(scale.mean()),
        "alpha_mean": float(alpha.mean()),
        "xyz_min": [float(v) for v in xyz.min(0).values],
        "xyz_max": [float(v) for v in xyz.max(0).values],
    }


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
                    heldout=True, seed=abc70.SEED)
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
    log("")
    log(f"  PLY 根目录: {args.ply_dir}")
    log("  🔴 保密：这些 PLY 含场景几何，**留在黄区本地，不要上传/不要入库**")
    log("  ⚠️ 颜色是 SH DC 项近似（无方向），看形状可靠、看颜色细节不准")
    log("  ⚠️ 尺度已 exp（与 3DGS 官方导出的 log-scale 不同），")
    log("     SuperSplat 类查看器尺度/颜色可能异常 → 用 CloudCompare / MeshLab 看几何")
    return 0 if n_ok else 2


if __name__ == "__main__":
    sys.exit(main())
