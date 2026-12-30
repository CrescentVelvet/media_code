#!/usr/bin/env python3
"""批量调用 B000（海思竞品）的 portable Stage1，并以 common gsplat 口径算 704² self PSNR。

推理本体不改：逐用例 subprocess 调 `run_video_to_3dgs.py`（dynamic / fp16_fast），
输出标准 PLY + cameras.json。渲染复用 01_render_case.py 的 load_ply/psnr 约定：
原始 SH 系数、opacity sigmoid、alpha 合成白底、整图 PSNR。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_infer(case: dict, prepared_root: Path, out_root: Path, repo: Path,
              ckpt: Path, force: bool) -> tuple[str, int, float]:
    case_dir = out_root / "B000" / case["split"] / case["case_id"]
    case_dir.mkdir(parents=True, exist_ok=True)
    ply = case_dir / "stage1_recentered_full.ply"
    log = case_dir / "infer.log"
    if ply.is_file() and not force:
        return case["case_id"], 0, 0.0

    src = prepared_root / case["split"] / case["case_name"]
    cmd = [
        sys.executable, str(repo / "scripts" / "run_video_to_3dgs.py"),
        "--frames-dir", str(src / "images"),
        "--cameras-json", str(src / "b000_cameras.json"),
        "--num-views", "10",
        "--engine", "dynamic",
        "--mode", "fp16_fast",
        "--stage1-ckpt", str(ckpt),
        "--device", "cuda",
        "--out", str(case_dir),
        "--overwrite",
    ]
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    t0 = time.perf_counter()
    with log.open("w", encoding="utf-8", errors="replace") as fh:
        fh.write("$ " + " ".join(cmd) + "\n")
        fh.flush()
        proc = subprocess.run(cmd, cwd=repo, env=env, stdout=fh, stderr=subprocess.STDOUT)
    return case["case_id"], proc.returncode, time.perf_counter() - t0


def make_2x2(gt0: np.ndarray, r0: np.ndarray, gt5: np.ndarray, r5: np.ndarray,
             labels: tuple[str, str, str, str], out_path: Path) -> None:
    tiles = [gt0, r0, gt5, r5]
    h, w = tiles[0].shape[:2]
    head = 28
    pad = 4
    canvas = Image.new("RGB", (2 * w + 3 * pad, 2 * (h + head) + 3 * pad), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for k, (tile, label) in enumerate(zip(tiles, labels)):
        row, col = divmod(k, 2)
        x = pad + col * (w + pad)
        y = pad + row * (h + head + pad)
        draw.rectangle([x, y, x + w, y + head - 1], fill=(24, 34, 48))
        draw.text((x + 8, y + 7), label, fill=(255, 255, 255))
        arr = np.clip(tile * 255.0 + 0.5, 0, 255).astype(np.uint8)
        canvas.paste(Image.fromarray(arr), (x, y + head))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def score_one(case: dict, prepared_root: Path, out_root: Path, repo: Path,
              renderer, camera_io, torch, rasterization, s: int = 704) -> dict:
    split, cid, cname = case["split"], case["case_id"], case["case_name"]
    case_dir = out_root / "B000" / split / cid
    ply_path = case_dir / "stage1_recentered_full.ply"
    cam_path = case_dir / "cameras.json"
    if not ply_path.is_file():
        raise FileNotFoundError(f"缺 B000 PLY: {ply_path}（先看 {case_dir / 'infer.log'}）")
    if not cam_path.is_file():
        raise FileNotFoundError(f"缺 B000 cameras.json: {cam_path}")

    means, scales, quats, opacities, colors, deg = renderer.load_ply(str(ply_path))
    cam_info = camera_io.load_cameras_json(str(cam_path), target_size=s)
    c2ws = cam_info["c2w_rec"]
    intrinsics = cam_info["intrinsics"]

    viewmats = []
    Ks = []
    for c2w, k in zip(c2ws, intrinsics):
        R = c2w[:3, :3].astype(np.float64)
        C = c2w[:3, 3].astype(np.float64)
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3, :3] = R.T
        w2c[:3, 3] = -R.T @ C
        viewmats.append(w2c)
        Ks.append([
            [float(k[0]), 0.0, float(k[2])],
            [0.0, float(k[1]), float(k[3])],
            [0.0, 0.0, 1.0],
        ])

    with torch.no_grad():
        rc, ra, _ = rasterization(
            means=torch.from_numpy(means).cuda(),
            quats=torch.from_numpy(quats).cuda(),
            scales=torch.from_numpy(scales).cuda(),
            opacities=torch.from_numpy(opacities).cuda(),
            colors=torch.from_numpy(colors).cuda(),
            viewmats=torch.from_numpy(np.stack(viewmats)).cuda().float(),
            Ks=torch.from_numpy(np.asarray(Ks, dtype=np.float32)).cuda().float(),
            width=s, height=s, sh_degree=deg, render_mode="RGB", packed=False,
        )
    rgbs = rc.clamp(0, 1).cpu().numpy()
    alphas = ra.cpu().numpy()
    renders = np.clip(rgbs + (1.0 - alphas), 0.0, 1.0)

    src_img_dir = prepared_root / split / cname / "images"
    names = sorted(p.name for p in src_img_dir.glob("*.png"))
    if len(names) != len(renders):
        raise RuntimeError(f"{cid}: 渲染 {len(renders)} 视角 != 输入 {len(names)} 张")
    gts = []
    per_view = []
    for i, name in enumerate(names):
        gt = np.asarray(Image.open(src_img_dir / name).convert("RGB"), dtype=np.float32) / 255.0
        gts.append(gt)
        per_view.append(float(renderer.psnr(renders[i], gt)))

    sheet = case_dir / f"b000_{cid}_2x2.png"
    v1 = min(5, len(renders) - 1)
    make_2x2(
        gts[0], renders[0], gts[v1], renders[v1],
        (
            f"GT view_00",
            f"B000 view_00 | mean {np.mean(per_view):.3f} dB",
            f"GT view_{v1:02d}",
            f"B000 view_{v1:02d} | {per_view[v1]:.3f} dB",
        ),
        sheet,
    )

    metrics = {
        "label": "b000_704",
        "ckpt": "stage1_cuda_model.pt",
        "in_res": s,
        "tgt_res": s,
        "seed": 0,
        "scenes": [{
            "scene": cname,
            "n_frames": len(names),
            "input_idx": list(range(len(names))),
            "overlap_official": len(names),
            "overlap_strict": None,
            "views": {
                "self": {
                    "psnr": float(np.mean(per_view)),
                    "psnr_per_view": per_view,
                    "n_views": len(per_view),
                },
                "official": {
                    "psnr": float(np.mean(per_view)),
                    "psnr_per_view": per_view,
                    "n_views": len(per_view),
                },
            },
            "window_compressed": True,
            "strict_unavailable": True,
            "ply": str(ply_path),
            "ply_stats": {
                "n_points": int(len(means)),
                "bytes": int(ply_path.stat().st_size),
                "scale_mean": float(scales.mean()),
                "alpha_mean": float(opacities.mean()),
            },
            "renderer": "gsplat_common_b000_cameras",
            "alpha_mean": float(alphas.mean()),
            "png": str(sheet),
        }],
    }
    with (case_dir / "metrics_b000_704.json").open("w", encoding="utf-8", newline="\n") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    return {
        "split": split, "case_id": cid, "psnr": float(np.mean(per_view)),
        "n_points": int(len(means)), "alpha": float(alphas.mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out-root", required=True, type=Path)
    ap.add_argument("--b000-repo", required=True, type=Path)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--skip-infer", action="store_true")
    ap.add_argument("--skip-render", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cases = manifest["cases"]
    prepared_root = Path(manifest["prepared_root"])
    repo = args.b000_repo.resolve()
    ckpt = args.ckpt.resolve()
    args.out_root.mkdir(parents=True, exist_ok=True)

    if not args.skip_infer:
        print(f"🚀 B000 推理：{len(cases)} 例 | workers={args.workers} | engine=dynamic/fp16_fast")
        failures = []
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
            futs = {
                ex.submit(run_infer, c, prepared_root, args.out_root, repo, ckpt, args.force): c
                for c in cases
            }
            done = 0
            for fut in as_completed(futs):
                c = futs[fut]
                cid, rc, dt = fut.result()
                done += 1
                if rc == 0:
                    print(f"  ✅ [{done:02d}/{len(cases)}] {c['split']}/{cid} {dt:.1f}s")
                else:
                    failures.append((c["split"], cid, rc))
                    print(f"  ❌ [{done:02d}/{len(cases)}] {c['split']}/{cid} rc={rc}")
        if failures:
            sys.exit(f"❌ B000 推理失败 {len(failures)} 例: {failures[:10]}")

    if args.skip_render:
        print("⏭️ 跳过 B000 PSNR 渲染")
        return

    # 延迟到所有推理进程结束再初始化 CUDA/gsplat，避免多线程调用时占额外显存。
    import torch
    from gsplat import rasterization
    here = Path(__file__).resolve().parent
    renderer = _load_module("_render_case", here / "01_render_case.py")
    sys.path.insert(0, str(repo))
    from hap3dgs import camera_io

    print(f"🚀 B000 common-gsplat 渲染：{len(cases)} 例 | res=704")
    rows = []
    failures = []
    for i, c in enumerate(cases, 1):
        case_dir = args.out_root / "B000" / c["split"] / c["case_id"]
        metric_path = case_dir / "metrics_b000_704.json"
        if metric_path.is_file() and not args.force:
            print(f"  ⏭️ [{i:02d}/{len(cases)}] {c['split']}/{c['case_id']} 已有指标，跳过")
            continue
        try:
            r = score_one(c, prepared_root, args.out_root, repo, renderer,
                          camera_io, torch, rasterization, 704)
            rows.append(r)
            print(f"  ✅ [{i:02d}/{len(cases)}] {c['split']}/{c['case_id']} "
                  f"PSNR={r['psnr']:.4f} dB | n={r['n_points']}")
        except Exception as e:
            failures.append((c["split"], c["case_id"], f"{type(e).__name__}: {e}"))
            print(f"  ❌ [{i:02d}/{len(cases)}] {c['split']}/{c['case_id']}: {e}")
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if failures:
        sys.exit(f"❌ B000 渲染失败 {len(failures)} 例: {failures[:10]}")
    print(f"🎉 B000 完成：{len(rows)} 例，结果在 {args.out_root / 'B000'}")


if __name__ == "__main__":
    main()
