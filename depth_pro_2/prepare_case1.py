#!/usr/bin/env python3
"""Build the Depth Pro 2 input package for a nopose_recentered sample (N views).

Uses the recentered metric prior poses (prior_camera.json, OpenCV c2w) and the
stage1 intrinsics (PINHOLE, no distortion params). Images are copied byte-wise.
The SfM OPENCV distortion (k1~0.10) is NOT removed: prior poses and DP2 depths
come from the same raw images, so fusion stays self-consistent.

The stage1 camera file is discovered by glob (*_stage1_cameras.json) so the same
script serves case1 / case2 / ... without a hard-coded case name.

Env vars: CASE_DIR (sample dir), OUT_DIR (<CASE_DIR>/depth_pro_2), GPU unused.
"""
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    case_dir = Path(os.environ["CASE_DIR"])
    out = Path(os.environ["OUT_DIR"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "rgb").mkdir(exist_ok=True)

    prior = json.loads((case_dir / "prior_camera.json").read_text(encoding="utf-8"))
    stage1_files = sorted(case_dir.glob("*_stage1_cameras.json"))
    if len(stage1_files) != 1:
        raise ValueError(f"expected exactly one *_stage1_cameras.json in {case_dir}, "
                         f"got {[p.name for p in stage1_files]}")
    intr = json.loads(stage1_files[0].read_text(encoding="utf-8"))
    extrinsics = {e["camera_id"]: np.asarray(e["matrix"], dtype=np.float64)
                  for e in prior["extrinsics"]}
    views = sorted(intr["views"], key=lambda v: v["sourceIndex"])
    if len(views) != len(extrinsics):
        raise ValueError(f"view count mismatch: {len(views)} intr vs {len(extrinsics)} extr")

    manifest = {
        "scene": case_dir.name, "source_dir": str(case_dir),
        "source_size": [int(intr["imageWidth"]), int(intr["imageHeight"])],
        "coordinate_convention": "OpenCV: x right, y down, z forward",
        "metric_scale": True,
        "pose_source": "prior_camera.json = stage1 recentered metric poses, OpenCV c2w",
        "distortion_note": ("stage1 prior K is PINHOLE; SfM estimated OPENCV k1~0.10. "
                            "Not undistorted: poses and DP2 depths share the same raw images."),
        "frames": [],
    }
    for i, view in enumerate(views):
        name = f"view_{i:02d}_source_{view['sourceIndex']:03d}.png"
        src = case_dir / "images" / name
        if not src.is_file():
            raise ValueError(f"missing image: {src}")
        cid = next(k for k in extrinsics if k.startswith(f"view_{i:02d}_"))
        c2w = extrinsics[cid]
        if not np.allclose(c2w[3], [0, 0, 0, 1]):
            raise ValueError(f"bad c2w last row: {cid}")
        # rotation sanity: orthonormal
        R = c2w[:3, :3]
        if np.max(np.abs(R.T @ R - np.eye(3))) > 1e-4:
            raise ValueError(f"non-orthonormal rotation: {cid}")
        K = np.array([[view["fx"], 0, view["cx"]], [0, view["fy"], view["cy"]], [0, 0, 1.0]])
        im = Image.open(src)
        if im.size != tuple(manifest["source_size"]):
            raise ValueError(f"unexpected image size {im.size} for {name}")
        shutil.copyfile(src, out / "rgb" / f"{i:02d}.png")
        manifest["frames"].append({
            "index": i, "name": name, "source": str(src),
            "source_sha256": sha256(src), "source_index": int(view["sourceIndex"]),
            "width": manifest["source_size"][0], "height": manifest["source_size"][1],
            "K": K.tolist(), "c2w": c2w.tolist(), "w2c": np.linalg.inv(c2w).tolist(),
            "camera_id": cid,
        })
        print(f"✅ frame {i}: {name} K fx={K[0,0]:.2f} fy={K[1,1]:.2f} C=({c2w[0,3]:.3f},{c2w[1,3]:.3f},{c2w[2,3]:.3f})")
    fx = [fr["K"][0][0] for fr in manifest["frames"]]
    if not np.allclose(fx, fx[0], rtol=1e-4):
        raise ValueError("joint inference requires one shared focal length")
    write_json(out / "manifest.json", manifest)
    print(f"🎉 {case_dir.name} manifest: {out / 'manifest.json'} "
          f"({len(manifest['frames'])} frames, metric prior poses)")


if __name__ == "__main__":
    main()
