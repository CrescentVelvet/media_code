#!/usr/bin/env python3
"""⚠️ 已废弃（2026-12-04）：本脚本报 960x544 原生口径，与另三方的 704² 不可比。

保留原因：它记录了 U-MVP 在自己原生分辨率下的真实水平（34 case mean 27.288 dB），
写文档时需要引用「原生 960×544」这个数。**做横向对比请用 27_eval_fair_704.py**，
那个脚本把四方法统一到「渲染 704² vs 原图 704² GT」，是唯一严格可比的口径。

下面是原说明，保留供追溯。
---
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DS = Path("/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")
UMVP_REPO = Path(os.environ.get("UMVP_REPO", str(Path.home() / "repos/UMVP")))
WEIGHT = os.environ.get("UMVP_WEIGHT", "/mnt/d/wheel/umvp/umvp_960x540.pt")
RW, RH = 960, 544


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse <= 0 else 10.0 * np.log10(1.0 / mse)


def evaluate_one(model, u11, cfg, case_dir: Path, frames_json: Path,
                 n_in: int, prep: str, render_size: int = 0) -> dict:
    case = case_dir.name
    blob = json.loads(frames_json.read_text(encoding="utf-8"))
    frames = blob["frames"]
    n_avail = len(frames)
    group = cfg.model.get("group_size", 4)
    in_idx, pad, n_used = u11.pick_input_frames(n_avail, n_in, group)

    from PIL import Image
    imgs, intrs, c2ws, gts, bounds = [], [], [], [], []
    for i in sorted(set(in_idx)):
        f = frames[i]
        arr = np.array(Image.open(case_dir / f["file_path"]).convert("RGB"))
        t, k, bd = u11.prep_image(arr, f["fx"], f["fy"], f["cx"], f["cy"], prep)
        imgs.append(t)
        intrs.append(k)
        bounds.append(bd)
        c2ws.append(np.asarray(f["w2c"], dtype=np.float64).copy())
        gts.append(arr)
    uniq = len(imgs)
    if pad:
        imgs += [imgs[-1].clone() for _ in range(pad)]
        intrs += [intrs[-1]] * pad
        c2ws += [c2ws[-1].copy()] * pad

    I = torch.stack(imgs)
    KI = torch.tensor(intrs, dtype=torch.float32)
    CI = torch.from_numpy(np.stack(c2ws)).float()
    i_c2w, _ = u11.normalize_c2w(CI, CI.clone())

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        g = model.predict_gaussians(I.unsqueeze(0).cuda(), KI.unsqueeze(0).cuda(),
                                    i_c2w.unsqueeze(0).cuda())
    torch.cuda.synchronize()
    dt = time.time() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30

    from model.umvp import GaussianRenderer
    gc = cfg.model.gaussians
    k0 = np.asarray(intrs[0], dtype=np.float64)
    if render_size:
        # 分辨率对齐口径：内容区（letterbox 有效宽）放大填满 render_size² 方图。
        # 必须按内容区换算，不能按 960 画布（否则横向压扁 57%，实测掉 17 dB）。
        pad_l, pad_r = int(bounds[0][0]), int(bounds[0][1])
        cw = pad_r - pad_l
        sc = render_size / float(cw)
        HH = WW = render_size
        K = np.array([[k0[0] * sc, 0, (k0[2] - pad_l) * sc],
                      [0, k0[1] * sc, k0[3] * sc], [0, 0, 1]], dtype=np.float64)
    else:
        HH, WW = RH, RW
        sx, sy = 1.0, 1.0
        K = np.array([[k0[0] * sx, 0, k0[2] * sx],
                      [0, k0[1] * sy, k0[3] * sy], [0, 0, 1]], dtype=np.float64)
    fxfycxcy = torch.tensor([K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
                            dtype=torch.float32, device="cuda")
    c2w_np = i_c2w.cpu().numpy().astype(np.float64)

    per_view = []
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
        for i in range(I.shape[0]):
            c2w_i = torch.from_numpy(c2w_np[i]).float().cuda()
            rgb = GaussianRenderer.render(
                g["xyz"].float(), g["feature"].float(), g["scale"].float(),
                g["rotation"].float(), g["opacity"].float(),
                c2w_i.unsqueeze(0).unsqueeze(0), fxfycxcy.unsqueeze(0).unsqueeze(0),
                WW, HH, gc.sh_degree, gc.near_plane, gc.far_plane, gc.opacity_degree)
            r = rgb[0, 0].clamp(0, 1).cpu().numpy()
            if render_size:
                # GT 必须取**模型实际拟合的那一块**：letterbox 预处理后的内容区
                # （544x544，由 704 原图缩放而来），再放大到 render_size²。
                #
                # 不能直接用原图 centercrop——那是「原图 704 方形」，与「704→544→704
                # 往返重采样后的内容区」不是同一个信号，实测差 3.4 dB（case32：
                # 原图 GT 21.84 vs 内容区 GT 25.28）。这个差随场景高频含量变化，
                # 所以表现为「有些 case 掉 1.5 dB、有些掉 6 dB」，不是渲染错误。
                #
                # 索引按 uniq 取模：补帧视角复用最后一帧的内容区（本就是同一张图）。
                gi = min(i, len(gts) - 1)
                pl_, pr_ = int(bounds[gi][0]), int(bounds[gi][1])
                content = imgs[gi][:, :, pl_:pr_]  # (3, 544, 544) 模型实际看到的
                content_u8 = (content.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
                gta = np.asarray(
                    Image.fromarray(content_u8).resize((WW, HH), Image.LANCZOS),
                    dtype=np.float32) / 255.0
            else:
                # GT = 同一张 letterbox 预处理图（含灰边），与前向输入逐像素同域
                gta = imgs[i].permute(1, 2, 0).numpy().astype(np.float32)
            per_view.append(psnr(r, gta))

    real = per_view[:uniq]  # 补帧视角是重复帧，不参与均值
    return {
        "case": case, "model": "umvp", "n_in": int(I.shape[0]), "n_unique_in": uniq,
        "n_pad": int(pad), "prep": prep, "resolution": [RW, RH],
        "psnr_mean": float(np.mean(real)),
        "render_size": render_size or 0,
        "psnr_per_view": [round(float(x), 3) for x in real],
        "n_gaussians": int(g["xyz"].shape[1]),
        "forward_s": round(dt, 3), "peak_gib": round(peak, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--n-in", type=int, default=16)
    ap.add_argument("--prep", default="letterbox", choices=["letterbox", "stretch"])
    ap.add_argument("--prep-dir", default="/home/velvet/output/umvp_results/prepared")
    ap.add_argument("--out", default="/mnt/d/output/results/umvp_results/summary_umvp.json")
    ap.add_argument("--repo", default=str(UMVP_REPO))
    ap.add_argument("--ckpt", default=WEIGHT)
    ap.add_argument("--config", default="configs/inference.yaml")
    ap.add_argument("--render-size", type=int, default=0,
                    help="0=按原生 544x960 画布；非 0 时渲染该边长方图（内容区放大，用于分辨率对齐）")
    a = ap.parse_args()

    if a.all:
        cases = sorted((d for d in DS.glob("*_nopose_recentered") if d.is_dir()),
                       key=lambda p: int("".join(ch for ch in p.name.split("_")[0] if ch.isdigit())))
    elif a.cases:
        cases = [DS / c if not Path(c).is_absolute() else Path(c) for c in a.cases]
    else:
        sys.exit("❌ 需要 --cases 或 --all")

    spec = importlib.util.spec_from_file_location("u11", HERE / "11_infer_case.py")
    u11 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(u11)
    repo = Path(a.repo).expanduser().resolve()
    model, cfg = u11.build_model(repo, repo / a.config, Path(a.ckpt), False)

    prep_dir = Path(a.prep_dir)
    rows = []
    for i, cd in enumerate(cases, 1):
        fj = prep_dir / f"{cd.name}.json"
        if not fj.is_file():
            # 现场转（幂等；只读原图与相机）
            import subprocess
            subprocess.run([sys.executable, str(HERE / "10_convert_hisilicon_cameras.py"),
                            "--case-dir", str(cd), "--out", str(fj),
                            "--scene-name", cd.name], check=True,
                           capture_output=True)
        r = evaluate_one(model, u11, cfg, cd, fj, a.n_in, a.prep, a.render_size)
        rows.append(r)
        print(f"[{i}/{len(cases)}] {cd.name}: {r['psnr_mean']:.3f} dB "
              f"({r['n_unique_in']}+{r['n_pad']} 视角, {r['n_gaussians']:,} 高斯, "
              f"{r['forward_s']}s)", flush=True)

    ps = [r["psnr_mean"] for r in rows]
    summary = {
        "model": "umvp", "n_cases": len(rows),
        "resolution": ([a.render_size, a.render_size] if a.render_size else [RH, RW]),
        "prep": a.prep, "n_in": a.n_in, "ckpt": a.ckpt,
        "mean": float(np.mean(ps)), "median": float(np.median(ps)),
        "min": float(np.min(ps)), "max": float(np.max(ps)),
        "gaussians_mean": float(np.mean([r["n_gaussians"] for r in rows])),
        "forward_s_mean": float(np.mean([r["forward_s"] for r in rows])),
        "peak_gib_max": float(np.max([r["peak_gib"] for r in rows])),
        "note": "输入视角上算 PSNR；10 帧按 all_dup 补到 16，补帧视角不参与均值",
        "cases": rows,
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n📊 UMVP {len(rows)} case：mean {summary['mean']:.3f}  "
          f"median {summary['median']:.3f}  min {summary['min']:.3f}  "
          f"max {summary['max']:.3f}  @{summary['resolution'][1]}x{summary['resolution'][0]}")
    print(f"✅ {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
