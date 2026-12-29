#!/usr/bin/env python3
"""用 17a 的训练和评测相机渲染 B005 的 139 号 NPZ，复用 110 号。"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    meta = json.loads((args.scene / "cameras.json").read_text())
    poses = np.array([c["c2w"] for c in meta["cameras"]], np.float32)
    k = np.array([c["K"] for c in meta["cameras"]], np.float32)
    intr = k[:, [0, 1, 0, 1], [0, 1, 2, 2]]
    render = Path(__file__).resolve().parents[1] / "finesplat/110_render_ply_ref.py"
    with tempfile.TemporaryDirectory() as tmp, np.load(args.npz) as data:
        np.testing.assert_allclose(data["c2w"], poses[:10], atol=1e-5)
        expected = data["fxfycxcy"].copy()
        if not meta.get("edge"):
            expected[:, 2:] -= (4, 1)
        np.testing.assert_allclose(expected, intr[:10], atol=0.25)
        adjusted = Path(tmp) / "eval.npz"
        np.savez(adjusted, **{**dict(data), "c2w": poses, "fxfycxcy": intr})
        subprocess.run([sys.executable, str(render), "--scene", str(args.scene), "--npz", str(adjusted),
                        "--npz-opacity-is-logit", "--imgs-bin", str(args.scene / "gt.bin"), "--res", "496",
                        "--views", str(len(poses)), "--out", str(args.out)], check=True)
    scores = json.loads((args.out / "psnr.json").read_text())["psnr_db"]
    print("✅ 输入", np.mean(scores[:10]), "中间", np.mean(scores[10:17] if meta.get("edge") else scores[10:]))
    if meta.get("edge"):
        print("✅ 端点", scores[17:], np.mean(scores[17:]))


if __name__ == "__main__":
    main()
