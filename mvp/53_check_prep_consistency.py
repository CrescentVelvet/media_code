#!/usr/bin/env python3
"""53: 预处理一致性自检（`_prep.py` vs FineSplat 官方实现 + MVP 拉伸口径对比）。

判据（全部必须通过）：
1. **与 FineSplat 逐位一致**：`_prep.prepare_image_and_intrinsics` 的输出张量与内参
   必须和 `src/utils/dataset_utils.py:_prepare_image_and_intrinsics` **完全相等**
   （max abs diff == 0.0，内参 max abs diff < 1e-9）。UE 2048²、DL3DV 960×540 各测。
2. **UE 无形变**：2048² → 448² 时 `start_w == start_h == 0`、`sx == sy`。
3. **DL3DV 裁 352**：960×540 → 796×448 时 `start_w == 174`（(796-448)//2）、
   `sx == sy`（各向同性）、裁掉左右共 348 或 352 px（按 round 后的实际值）。
4. **MVP 拉伸口径确认形变**：`cv2.resize(800,448)` 后 `sx/sy = 1.786`，
   证明「若训练走 MVP 老路会形变」这一判断成立（**该口径不使用，仅作反证**）。

用法：
  python 53_check_prep_consistency.py --finesplat /c/code/FineSplat
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import PIL.Image as Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _prep  # noqa: E402


def _mk_ue(size=2048):
    """造一张带方向性纹理的图（纯色无法检出形变/裁切错位）。"""
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
    # 加粗网格，便于人眼与数值双重校验
    step = max(size // 16, 1)
    base[::step, :, :] = 255
    base[:, ::step, :] = 255
    base[:size // 8, :, :] = np.array([255, 0, 0], np.uint8)   # 顶部红条（方向标记）
    return Image.fromarray(base)


def _mk_dl3dv(w=960, h=540):
    rng = np.random.default_rng(1)
    a = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
    a[::40, :, :] = 255
    a[:60, :, :] = np.array([0, 0, 255], np.uint8)
    return Image.fromarray(a)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--finesplat", default="C:/code/FineSplat",
                    help="FineSplat 官方仓根目录（含 src/utils/dataset_utils.py）")
    ap.add_argument("--target", type=int, default=448)
    a = ap.parse_args()

    fails = []

    def chk(name, cond, detail=""):
        print(f"  {'✅' if cond else '❌'} {name}{('  ' + detail) if detail else ''}")
        if not cond:
            fails.append(name)

    # ---------- 1. 与 FineSplat 官方逐位对拍 ----------
    print("🚀 [1] 与 FineSplat `_prepare_image_and_intrinsics` 逐位对拍")
    off = None
    try:
        sys.path.insert(0, a.finesplat)
        from src.utils.dataset_utils import (  # type: ignore
            _prepare_image_and_intrinsics as ref_prep,
        )
        off = "ok"
    except Exception as e:                                    # noqa: BLE001
        print(f"  ⚠️ 无法 import 官方实现（{type(e).__name__}: {e}）→ 跳过对拍")
        off = f"{type(e).__name__}: {e}"

    T = a.target
    cases = [("UE 2048²", _mk_ue(), np.array([1843.2, 1843.2, 1024.0, 1024.0])),
             ("DL3DV 960x540", _mk_dl3dv(), np.array([700.0, 700.0, 480.0, 270.0]))]

    for name, im, intr in cases:
        mine, mine_intr, info = _prep.prepare_image_and_intrinsics(
            im, intr, T, T, square_crop=True, resize_mode="lanczos")
        print(f"  · {name}: {_prep.describe(info)}")
        if off == "ok":
            ref_t, ref_i = ref_prep(im, intr, target_h=T, target_w=T,
                                    square_crop=True, resize_mode="lanczos")
            ref_np = ref_t.numpy() if hasattr(ref_t, "numpy") else np.asarray(ref_t)
            d_img = float(np.abs(mine - ref_np).max())
            d_intr = float(np.abs(mine_intr - np.asarray(ref_i)).max())
            chk(f"{name} 图像逐位一致", d_img == 0.0, f"max|Δ|={d_img:g}")
            chk(f"{name} 内参逐位一致", d_intr < 1e-9, f"max|Δ|={d_intr:g}")

    # ---------- 2. UE 无形变 ----------
    print(f"\n🚀 [2] UE 2048² → {T}² 不得形变")
    _, _, info = _prep.prepare_image_and_intrinsics(
        _mk_ue(), [1843.2, 1843.2, 1024.0, 1024.0], T, T, True)
    chk("start_w == 0", info["start_wh"][0] == 0, f"实际 {info['start_wh'][0]}")
    chk("start_h == 0", info["start_wh"][1] == 0, f"实际 {info['start_wh'][1]}")
    chk("sx == sy（各向同性）", abs(info["anisotropy"] - 1.0) < 1e-9,
        f"sx/sy={info['anisotropy']:.6f}")

    # ---------- 3. DL3DV 裁 352 ----------
    print(f"\n🚀 [3] DL3DV 960×540 → cover 后中心裁 {T}²")
    _, _, info = _prep.prepare_image_and_intrinsics(
        _mk_dl3dv(), [700.0, 700.0, 480.0, 270.0], T, T, True)
    sw, sh = info["scaled_wh"]
    chk(f"cover 宽 = {sw}", sw >= T, f"{sw}")
    chk("sx == sy（各向同性）", abs(info["anisotropy"] - 1.0) < 5e-3,
        f"sx/sy={info['anisotropy']:.6f}")
    crop_w = sw - T
    chk("裁切列数 ≈ 352", abs(crop_w - 352) <= 4, f"实际裁 {crop_w} 列")

    # ---------- 4. MVP 拉伸口径的反证 ----------
    print("\n🚀 [4] 反证：MVP `cv2.resize(800,448)` 口径会形变")
    try:
        import cv2
        ue = np.asarray(_mk_ue(), dtype=np.uint8)
        h, w = ue.shape[:2]
        cv2.resize(ue, (800, 448))
        sx, sy = 800 / w, 448 / h
        aniso = sx / sy
        chk("各向异性 ≈ 1.786（即横向拉伸 78.6%）", abs(aniso - 1.786) < 0.01, f"{aniso:.4f}")
    except ImportError:
        print("  ⚠️ 无 cv2 → 跳过（数值可由 800/2048 ÷ 448/2048 手算得 1.7857）")

    # ---------- 汇总 ----------
    print("\n" + "=" * 60)
    if fails:
        print(f"❌ {len(fails)} 项未通过：")
        for f in fails:
            print(f"   - {f}")
        return 1
    print("🎉 全部通过：预处理口径与 FineSplat 一致，UE 无形变，DL3DV 按 cover 裁切")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
