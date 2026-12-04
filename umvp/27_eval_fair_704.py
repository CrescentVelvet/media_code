#!/usr/bin/env python3
"""四方法公平横评：统一到「原图 704² 方形」口径（唯一四者都能严格对齐的坐标系）。

为什么最终选 704² 原图口径
--------------------------------
试过的三种统一口径，只有这一种是真正可比的：

| 方案 | 问题 |
|---|---|
| 各自原生（海思 704 / fs 224 / MVP 704 / UMVP 960×544） | 分辨率不同，UMVP 960×544 虚高 2~3 dB |
| 统一 544 内容区（UMVP letterbox 内容区） | MVP 是**各向异性拉伸**画布，没有内容区概念，强行换算出的 544 带与原图 704 方形的对应关系错位，PSNR 掉到 9~11 dB |
| **统一原图 704² 方形（本脚本）** | 四者都能无损对齐：海思/fs/MVP 原生就是 704²；UMVP 把 544 内容区放大 1.29× 到 704 |

MVUP 放大这一步有代价（实测掉约 2 dB），但那是**同一块像素上的重采样损失**，
四者面前的条件一致，不是给某个方法放水或加罚。

MVP 的 `psnr.json` 是**旧版脚本**留下的分数，与当前代码重跑不一致
（case10: 存 24.836，重跑 25.166）。本脚本一律以当前代码实测为准。

用法：
  # 阶段 1（umvp env）
  python umvp/27_eval_fair_704.py --all --methods hisi,fs_s1_p,umvp
  # 阶段 2（mvp env）
  python umvp/27_eval_fair_704.py --all --methods mvp
  # 合并
  python umvp/27_eval_fair_704.py --all --methods "" --merge-umvp <a.json> --merge-mvp <b.json>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics as st
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DS = Path("/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")
UMVP_REPO = Path(os.environ.get("UMVP_REPO", str(Path.home() / "repos/UMVP")))
UMVP_W = os.environ.get("UMVP_WEIGHT", "/mnt/d/wheel/umvp/umvp_960x540.pt")
MVP_REPO = Path("/mnt/c/code/media_code/mvp")
MVP_W = Path.home() / "model/mvp/mvp.pt"
MVP_CAMS = Path("/mnt/d/output/results/mvp_results/mvp")
PREP = Path("/home/velvet/output/umvp_results/prepared")
RS = 704  # 评测边长（原图本就是 704）


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse <= 0 else 10.0 * np.log10(1.0 / mse)


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def base_case(case_dir: Path, u11) -> dict:
    """公共数据：原图 704² GT、UMVP 画布与两套内参、原始 c2w。"""
    from PIL import Image
    prep = PREP / f"{case_dir.name}.json"
    if not prep.is_file():
        import subprocess
        subprocess.run([sys.executable, str(HERE / "10_convert_hisilicon_cameras.py"),
                        "--case-dir", str(case_dir), "--out", str(prep),
                        "--scene-name", case_dir.name], check=True, capture_output=True)
    blob = json.loads(prep.read_text(encoding="utf-8"))
    frames = blob["frames"]
    gts, canvas, intrs_canvas, c2ws = [], [], [], []
    for f in frames:
        arr = np.array(Image.open(case_dir / f["file_path"]).convert("RGB"))
        gts.append(arr.astype(np.float32) / 255.0)  # 原图 704²，不缩放
        t, k, bd = u11.prep_image(arr, f["fx"], f["fy"], f["cx"], f["cy"], "letterbox")
        canvas.append(t.clone())
        intrs_canvas.append(list(k))
        c2ws.append(np.asarray(f["w2c"], dtype=np.float64).copy())
    return {"frames": frames, "gts": gts, "canvas": canvas,
            "intrs_canvas": np.asarray(intrs_canvas), "c2ws": np.asarray(c2ws),
            "bounds": bd}


# ── 海思 / FineSplat ──────────────────────────────────────────────
def eval_ply(o14, ply: Path, c2ws: np.ndarray, gts, k0) -> list[float]:
    from gsplat import rasterization
    means, scales, quats, opac, colors, deg = o14.load_ply(str(ply))
    K = np.array([[k0[0], 0, k0[2]], [0, k0[1], k0[3]], [0, 0, 1]], dtype=np.float64)
    Kt = torch.from_numpy(K).float().cuda()[None]
    G = {k: torch.from_numpy(v).cuda() for k, v in
         dict(means=means, quats=quats, scales=scales, opac=opac, sh=colors).items()}
    bg = torch.ones(3, device="cuda")[None]
    out = []
    with torch.no_grad():
        for i in range(len(gts)):
            w2c = torch.from_numpy(np.linalg.inv(c2ws[i])).float().cuda()[None]
            img, _, _ = rasterization(G["means"], G["quats"], G["scales"], G["opac"],
                                     G["sh"], w2c, Kt, RS, RS, sh_degree=deg,
                                     packed=False, backgrounds=bg, render_mode="RGB")
            out.append(psnr(img[0].clamp(0, 1).cpu().numpy(), gts[i]))
    del G
    torch.cuda.empty_cache()
    return out


# ── U-MVP ─────────────────────────────────────────────────────────
def eval_umvp(model, cfg, u11, base) -> list[float]:
    from model.umvp import GaussianRenderer
    gc = cfg.model.gaussians
    imgs = [c.clone() for c in base["canvas"]]
    c2w_all = [c.copy() for c in base["c2ws"]]
    while len(imgs) < 16:  # all_dup
        imgs.append(imgs[-1].clone())
        c2w_all.append(c2w_all[-1].copy())
    I = torch.stack(imgs)
    KI = torch.tensor(base["intrs_canvas"], dtype=torch.float32)
    KI = torch.cat([KI, KI[-1:].repeat(len(imgs) - KI.shape[0], 1)], 0)
    CI = torch.from_numpy(np.stack(c2w_all)).float()
    i_c2w, _ = u11.normalize_c2w(CI, CI.clone())
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        gs = model.predict_gaussians(I.unsqueeze(0).cuda(), KI.unsqueeze(0).cuda(),
                                     i_c2w.unsqueeze(0).cuda())
    # 704 方图：内容区 544 → 704，内参按内容区等比放大
    pl, pr = int(base["bounds"][0]), int(base["bounds"][1])
    cw = pr - pl
    sc = RS / float(cw)
    k0 = np.asarray(base["intrs_canvas"][0], dtype=np.float64)
    K = np.array([[k0[0] * sc, 0, (k0[2] - pl) * sc],
                  [0, k0[1] * sc, k0[3] * sc], [0, 0, 1]], dtype=np.float64)
    fx = torch.tensor([K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
                      dtype=torch.float32, device="cuda")
    c2w_np = i_c2w.cpu().numpy().astype(np.float64)
    out = []
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
        for i in range(len(base["gts"])):
            c2w_i = torch.from_numpy(c2w_np[i]).float().cuda()
            rgb = GaussianRenderer.render(
                gs["xyz"].float(), gs["feature"].float(), gs["scale"].float(),
                gs["rotation"].float(), gs["opacity"].float(),
                c2w_i.unsqueeze(0).unsqueeze(0), fx.unsqueeze(0).unsqueeze(0),
                RS, RS, gc.sh_degree, gc.near_plane, gc.far_plane, gc.opacity_degree)
            out.append(psnr(rgb[0, 0].clamp(0, 1).cpu().numpy(), base["gts"][i]))
    del gs
    torch.cuda.empty_cache()
    return out


# ── MVP ───────────────────────────────────────────────────────────
def eval_mvp(m11, model, case_dir: Path, base) -> list[float] | None:
    from gsplat import rasterization
    cams = MVP_CAMS / case_dir.name / "cameras_mvp.json"
    if not cams.is_file():
        return None
    images, intr, c2w, _g, _s, _n = m11.load_case(
        str(case_dir), str(MVP_CAMS / case_dir.name), m11.IN_H, m11.IN_W)
    cfg = model.config.model.gaussians
    batch = {"image": images.unsqueeze(0).cuda(),
             "fxfycxcy": intr.unsqueeze(0).cuda(),
             "c2w": c2w.unsqueeze(0).cuda()}
    with torch.no_grad():
        g = m11.extract_gaussians(model, batch)
    # 内参：MVP 前向是 960x544，渲染 704² 时按宽高分别缩放（其原生口径）
    k0 = intr[0].cpu().numpy().astype(np.float64)
    K = np.array([[k0[0] * RS / m11.IN_W, 0, k0[2] * RS / m11.IN_W],
                  [0, k0[1] * RS / m11.IN_H, k0[3] * RS / m11.IN_H],
                  [0, 0, 1]], dtype=np.float64)
    Kt = torch.from_numpy(K).float().cuda()[None]
    c2w_np = c2w.cpu().numpy().astype(np.float64)
    out = []
    with torch.no_grad():
        for i in range(len(base["gts"])):
            w2c = torch.from_numpy(np.linalg.inv(c2w_np[i])).float().cuda()[None]
            img, alpha, _ = rasterization(
                g["xyz"][0], g["rotation"][0], g["scale"][0].exp(),
                g["opacity"][0], g["feature"][0], w2c, Kt, RS, RS,
                sh_degree=cfg.sh_degree, sh_degree_opacity=cfg.opacity_degree,
                near_plane=cfg.near_plane, far_plane=cfg.far_plane,
                packed=False, absgrad=False, sparse_grad=False,
                render_mode="RGB", backgrounds=None, rasterize_mode="classic")
            r = (img[0] + (1.0 - alpha[0, ..., :1])).clamp(0, 1).cpu().numpy()
            out.append(psnr(r, base["gts"][i]))
    del g
    torch.cuda.empty_cache()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--methods", default="hisi,fs_s1_p,umvp",
                    help="hisi/fs_s1_p/umvp 可在 umvp env；mvp 必须单独在 mvp env")
    ap.add_argument("--out", default="/mnt/d/output/results/umvp_results/fair_704.json")
    ap.add_argument("--merge", nargs="*", default=[],
                    help="把其它 json 的对应字段合并（跨 env 两段式）")
    a = ap.parse_args()
    wanted = {m.strip() for m in a.methods.split(",") if m.strip()}

    if a.all:
        cases = sorted((d for d in DS.glob("*_nopose_recentered") if d.is_dir()),
                       key=lambda p: int("".join(c for c in p.name.split("_")[0] if c.isdigit())))
    elif a.cases:
        cases = [DS / c for c in a.cases]
    else:
        sys.exit("❌ 需要 --cases 或 --all")

    u11 = load_mod("u11", HERE / "11_infer_case.py")
    o14 = None
    if wanted & {"hisi", "fs_s1_p"}:
        o14 = load_mod("o14", HERE / "14_render_orbit_ply.py")
    um = None
    if "umvp" in wanted:
        um = u11.build_model(UMVP_REPO, UMVP_REPO / "configs/inference.yaml",
                             Path(UMVP_W), False)
    mv = None
    if "mvp" in wanted:
        m11 = load_mod("mvp11", MVP_REPO / "11_infer_case.py")
        from model.mvp import MVPModel
        mv = MVPModel(m11.build_config(m11.GROUP_SIZE)).cuda()
        ck = torch.load(str(MVP_W), map_location="cpu", weights_only=True)
        mv.load_state_dict(ck.get("ema", ck), strict=False)
        mv.eval()

    rows = []
    for i, cd in enumerate(cases, 1):
        case = cd.name
        base = base_case(cd, u11)
        k0 = [base["frames"][0]["fx"], base["frames"][0]["fy"],
              base["frames"][0]["cx"], base["frames"][0]["cy"]]
        rec = {"case": case, "n_views": len(base["gts"]), "size": RS}

        if "hisi" in wanted:
            p = cd / f"{case.replace('_recentered', '')}_stage1_recentered.ply"
            if p.is_file():
                c2w, _, _, _, _ = o14.hisi_cameras(str(cd))
                rec["hisi"] = float(np.mean(eval_ply(o14, p, c2w, base["gts"], k0)))
        if "fs_s1_p" in wanted:
            p = cd / "finesplat" / "ply" / f"{case}_s1_p.ply"
            if p.is_file():
                c2w, _, _, _, _ = o14.fs_cameras(str(cd), "s1_p")
                rec["fs_s1_p"] = float(np.mean(eval_ply(o14, p, c2w, base["gts"], k0)))
        if "mvp" in wanted and mv is not None:
            v = eval_mvp(m11, mv, cd, base)
            if v:
                rec["mvp"] = float(np.mean(v))
        if "umvp" in wanted and um is not None:
            rec["umvp"] = float(np.mean(eval_umvp(um[0], um[1], u11, base)))

        rows.append(rec)
        parts = "  ".join(f"{k}={rec[k]:.2f}" for k in ("hisi", "fs_s1_p", "mvp", "umvp")
                          if k in rec)
        print(f"[{i}/{len(cases)}] {case}: {parts}", flush=True)

    # 合并其它阶段的结果
    for mf in a.merge:
        p = Path(mf)
        if not p.is_file():
            print(f"⚠️  合并源不存在 {p}")
            continue
        with open(p, encoding="utf-8") as f:
            other = json.load(f)
        oth = {r["case"]: r for r in other.get("cases", [])}
        for r in rows:
            for k in ("hisi", "fs_s1_p", "mvp", "umvp"):
                if k not in r and k in oth.get(r["case"], {}):
                    r[k] = oth[r["case"]][k]

    names = [("hisi", "海思竞品 stage-1"), ("fs_s1_p", "FineSplat Stage-1"),
             ("mvp", "MVP"), ("umvp", "U-MVP")]
    print("\n" + "=" * 88)
    print(f"四方法公平横评（统一口径：渲染 704² vs 原图 704² GT，10 个输入视角）")
    print("=" * 88)
    print(f"{'方法':<20}{'n':>4}{'mean':>9}{'median':>9}{'min':>9}{'max':>9}")
    print("-" * 88)
    summary = {}
    for k, name in names:
        vals = [r[k] for r in rows if k in r]
        if not vals:
            continue
        summary[k] = {"name": name, "n": len(vals), "mean": st.mean(vals),
                      "median": st.median(vals), "min": min(vals), "max": max(vals)}
        print(f"{name:<20}{len(vals):>4}{st.mean(vals):>9.3f}{st.median(vals):>9.3f}"
              f"{min(vals):>9.3f}{max(vals):>9.3f}")

    keys = [k for k, _ in names if k in summary]
    print("\n两两比较（Δmean = 行 − 列，括号＝行胜出数）")
    print(f"{'':<14}" + "".join(f"{k:>20}" for k in keys))
    pairs = {}
    for kr in keys:
        line = f"{kr:<14}"
        for kc in keys:
            if kr == kc:
                line += f"{'—':>20}"
                continue
            common = [r for r in rows if kr in r and kc in r]
            if not common:
                line += f"{'—':>20}"
                continue
            diffs = [r[kr] - r[kc] for r in common]
            wins = sum(1 for d in diffs if d > 0)
            pairs[f"{kr}-{kc}"] = {"n": len(diffs), "mean_diff": st.mean(diffs),
                                    "wins": wins, "min": min(diffs), "max": max(diffs)}
            line += f"{st.mean(diffs):>+11.3f}({wins}/{len(diffs)})"
        print(line)

    out = {"protocol": {"size": RS, "gt": "原图 704²（不缩放）", "target": "10 个输入视角",
                        "umvp_note": "UMVP 把 544 内容区放大 1.29× 到 704，约掉 2 dB 重采样损失"},
           "summary": summary, "pairs": pairs, "cases": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n✅ {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
