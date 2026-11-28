#!/usr/bin/env python3
"""Where do the surviving points of the filtered cloud come from?

The filtered arm (B2) keeps only points that another view re-observes. If the
subject barely moves, many frames vote for the same surface; if it moves, one
frame dominates and the "fusion" is really a single-view paste. This script
recomputes the support mask and reports, per frame, how many of its own points
survive inside the subject region.

Env vars: CASE_DIR, OUT_DIR, PLY_DIR unused; SUBJECT_RADIUS_M (default 1.0),
TOL_ABS_M (default 0.01), TOL_REL (default 0.02).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_case1_fusion import depth_to_world, support_filter, write_json  # noqa: E402


def main():
    case_dir = Path(os.environ["CASE_DIR"])
    out = Path(os.environ.get("OUT_DIR", str(case_dir / "depth_pro_2")))
    radius = float(os.environ.get("SUBJECT_RADIUS_M", "1.0"))
    tol_abs = float(os.environ.get("TOL_ABS_M", "0.01"))
    tol_rel = float(os.environ.get("TOL_REL", "0.02"))

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    frames = manifest["frames"]
    n = len(frames)
    scales = json.loads((out / "scales.json").read_text(encoding="utf-8"))["per_frame"]
    scale_vec = np.array([scales[str(i)]["scale"] for i in range(n)])
    rgbs = [np.asarray(Image.open(out / "rgb" / f"{i:02d}.png").convert("RGB")) for i in range(n)]
    depths = [np.load(out / "depth" / f"{i:02d}.npz")["depth"].astype(np.float64) for i in range(n)]
    Ks = [np.asarray(fr["K"]) for fr in frames]
    c2ws = [np.asarray(fr["c2w"]) for fr in frames]

    valid = [np.isfinite(d).ravel() & (d.ravel() > 0.02) for d in depths]
    xyz = np.concatenate([depth_to_world(d * scale_vec[i], Ks[i], c2ws[i])[v]
                          for i, (d, v) in enumerate(zip(depths, valid))])
    owner = np.concatenate([np.full(int(v.sum()), i, np.uint8) for i, v in enumerate(valid)])
    keep = support_filter(xyz, frames, depths, scale_vec, owner, tol_abs=tol_abs, tol_rel=tol_rel)
    print(f"✅ kept {keep.sum()}/{len(xyz)} ({keep.mean() * 100:.1f}%)")

    subj = np.linalg.norm(xyz, axis=1) < radius
    rows = []
    for i in range(n):
        m = (owner == i)
        ms = m & subj
        rows.append({
            "frame": i,
            "points_all": int(m.sum()),
            "kept_all": int((m & keep).sum()),
            "kept_all_fraction": float((m & keep).sum() / max(int(m.sum()), 1)),
            "points_subject": int(ms.sum()),
            "kept_subject": int((ms & keep).sum()),
            "kept_subject_fraction": float((ms & keep).sum() / max(int(ms.sum()), 1)),
        })
    kept_subj_total = int((subj & keep).sum())
    for r in rows:
        r["share_of_kept_subject"] = float(r["kept_subject"] / max(kept_subj_total, 1))

    # how deep is the fused subject along the frame-0 optical axis? a static
    # surface collapses to one slab; per-frame metric offsets widen it.
    c0 = c2ws[0]
    sel = subj & keep
    z0 = ((xyz[sel] - c0[:3, 3]) @ c0[:3, :3])[:, 2]
    print(f"\n🧍 subject region (|p| < {radius} m): {int(subj.sum())} pts, "
          f"kept {kept_subj_total} ({kept_subj_total / max(int(subj.sum()), 1) * 100:.1f}%)")
    print(f"   depth slab in frame0: p05/p50/p95 = "
          f"{np.quantile(z0, .05):.3f}/{np.median(z0):.3f}/{np.quantile(z0, .95):.3f} m, "
          f"IQR = {np.quantile(z0, .75) - np.quantile(z0, .25):.3f} m")
    print(f"\n{'frame':>5} {'all kept%':>10} {'subj pts':>9} {'subj kept%':>11} {'share':>7}")
    for r in rows:
        print(f"{r['frame']:>5} {r['kept_all_fraction'] * 100:>9.1f}% "
              f"{r['points_subject']:>9d} {r['kept_subject_fraction'] * 100:>10.1f}% "
              f"{r['share_of_kept_subject'] * 100:>6.1f}%")

    dst = out / "support_provenance.json"
    write_json(dst, {
        "case": manifest.get("scene", case_dir.name),
        "definition": "support_filter: a point survives if any OTHER frame re-observes it "
                      f"within {tol_abs:.3f} m + {tol_rel:.2f}*z",
        "subject_region": f"|world point| < {radius} m (recentered origin = subject)",
        "kept_fraction_all": float(keep.mean()),
        "kept_fraction_subject": float((subj & keep).sum() / max(int(subj.sum()), 1)),
        "subject_depth_slab_frame0_m": {
            "p05": float(np.quantile(z0, .05)), "p50": float(np.median(z0)),
            "p95": float(np.quantile(z0, .95)),
            "iqr": float(np.quantile(z0, .75) - np.quantile(z0, .25))},
        "per_frame": rows,
    })
    print(f"🎉 {dst}")


if __name__ == "__main__":
    main()
