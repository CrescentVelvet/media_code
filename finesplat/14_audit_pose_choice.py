"""诊断「给位姿 vs 自预测位姿」这组对比：两套相机差多少、指标差在哪、画面糊不糊。

为什么需要它：端侧样例里「给外部位姿」的 PSNR 可以比无位姿高，也可以低 4 dB，
单看一个聚合数完全判断不了是位姿问题还是链路问题。这个脚本把三件事一次算完：

1. **两套相机差多少**（与全局坐标系无关的量）
   - 帧间相对旋转差：`angle((R_b_i^T R_b_j)^T (R_a_i^T R_a_j))`，对全局旋转免疫。
   - Umeyama **Sim(3)**（含尺度）把 b 的相机中心对齐到 a，再报残差与逐帧朝向差。
     必须对齐：端侧管线的 world frame 与 DA3 差约 180°，直接比中心差向量会得到 94° 这种假数。
2. **两套相的指标差在哪**：逐视角 PSNR 差值（不能只看均值——两份样例里都出现过正负混合）。
3. **画面糊不糊**：拉普拉斯方差比（rendering / target）。位姿不一致会让高斯沿视线被拉长，
   表现为条纹 + 高频丢失，PSNR 反而可能不降。

用法（两个目录都是 02_run_inference.sh 的输出，含 `000001_<scene>/`）：

    python 14_audit_pose_choice.py \
        --run-a ~/output/fs_case1/s2_np --run-b ~/output/fs_case1/s2_p

约定 `--run-a` 是无位姿（DA3 自预测）那一次，差值一律按 `b − a` 报。
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def _scene_dir(run: Path) -> Path:
    """输出目录里只有一个 000001_<scene>/。"""
    cands = sorted(p for p in run.iterdir() if p.is_dir() and p.name[:6].isdigit())
    if len(cands) != 1:
        sys.exit(f"❌ {run} 下应恰好有一个 000001_<scene>/，实际 {len(cands)} 个")
    return cands[0]


def _load_cams(path: Path) -> np.ndarray:
    blob = json.loads(path.read_text(encoding="utf-8"))
    return np.asarray(blob["context"]["c2w"], dtype=np.float64)


def _rot_angle(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))


def _lap_var(path: Path) -> float:
    a = np.asarray(Image.open(path).convert("L"), dtype=np.float64) / 255.0
    h, w = a.shape
    out = np.zeros((h - 2, w - 2))
    for dy, dx, k in ((0, 1, 1.0), (1, 0, 1.0), (1, 2, 1.0), (2, 1, 1.0), (1, 1, -4.0)):
        out += k * a[dy:h - 2 + dy, dx:w - 2 + dx]
    return float(out.var())


def compare_poses(ca: np.ndarray, cb: np.ndarray) -> dict:
    n = len(ca)
    pairs = list(itertools.combinations(range(n), 2))
    rel = []
    for i, j in pairs:
        # 相对旋转本身：R_i^T R_j，与全局坐标系无关；两套之差取 A^T B 的角度
        A = ca[i, :3, :3].T @ ca[j, :3, :3]
        B = cb[i, :3, :3].T @ cb[j, :3, :3]
        rel.append((_rot_angle(A.T @ B), (i, j)))
    rel_vals = np.array([v for v, _ in rel])

    A, B = ca[:, :3, 3], cb[:, :3, 3]
    ma, mb = A.mean(0), B.mean(0)
    Xa, Xb = A - ma, B - mb
    U, S, Vt = np.linalg.svd(Xb.T @ Xa)
    D = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        D[2, 2] = -1.0
    R = U @ D @ Vt
    s = float((S * np.diag(D)).sum() / (Xb ** 2).sum())
    res = np.linalg.norm((s * (R @ Xb.T)).T + ma - A, axis=1)
    base = np.linalg.norm(A[:, None, :] - A[None, :, :], axis=-1)
    perp = np.array([_rot_angle(cb[i, :3, :3].T @ R.T @ ca[i, :3, :3]) for i in range(n)])
    return {
        "rel_rot_mean": float(rel_vals.mean()),
        "rel_rot_max": float(rel_vals.max()),
        "global_rot": _rot_angle(R),
        "scale": s,
        "center_residual_pct": float((res / base[base > 0].mean()).mean() * 100),
        "center_residual_max_pct": float((res / base[base > 0].mean()).max() * 100),
        "perp_mean": float(perp.mean()),
        "perp_max": float(perp.max()),
        "perp_per_view": perp,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-a", required=True, help="无位姿那一次的输出目录")
    ap.add_argument("--run-b", required=True, help="给位姿那一次的输出目录（差值按 b−a）")
    args = ap.parse_args()

    da, db = _scene_dir(Path(args.run_a)), _scene_dir(Path(args.run_b))
    ca, cb = _load_cams(da / "cameras.json"), _load_cams(db / "cameras.json")
    if len(ca) != len(cb):
        sys.exit(f"❌ 两次运行的视角数不同：{len(ca)} vs {len(cb)}")

    p = compare_poses(ca, cb)
    print(f"帧数 {len(ca)}")
    print(f"帧间相对旋转差：mean {p['rel_rot_mean']:.3f}°  max {p['rel_rot_max']:.3f}°")
    print(f"Sim(3) 对齐 b→a：s={p['scale']:.4f}  全局旋转 {p['global_rot']:.2f}°"
          f"（≈180° 说明两套 world frame 整体翻转，对渲染无害）")
    print(f"相机中心残差（占平均基线）：mean {p['center_residual_pct']:.2f}%  max {p['center_residual_max_pct']:.2f}%")
    print(f"对齐后逐帧朝向差：mean {p['perp_mean']:.3f}°  max {p['perp_max']:.3f}°")
    print("  逐帧：" + "  ".join(f"{v:.2f}" for v in p["perp_per_view"]))

    ma = json.loads((da / "metrics.json").read_text(encoding="utf-8"))
    mb = json.loads((db / "metrics.json").read_text(encoding="utf-8"))
    pa = [v["psnr"] for v in ma["per_view"]]
    pb = [v["psnr"] for v in mb["per_view"]]
    delta = [b - a for a, b in zip(pa, pb)]
    print(f"\nPSNR：a {ma['summary']['psnr']:.3f}  b {mb['summary']['psnr']:.3f}  "
          f"Δ {mb['summary']['psnr'] - ma['summary']['psnr']:+.3f} dB")
    print(f"LPIPS：a {ma['summary']['lpips']:.4f}  b {mb['summary']['lpips']:.4f}")
    print("逐视角 Δ：" + "  ".join(f"v{i}{d:+.2f}" for i, d in enumerate(delta)))
    print(f"  {sum(d > 0 for d in delta)} 赢 / {sum(d < 0 for d in delta)} 输，"
          f"range {min(delta):+.2f} … {max(delta):+.2f}")

    for tag, d in (("a(无位姿)", da), ("b(给位姿)", db)):
        ratios = [_lap_var(d / "rendering" / f.name) / max(_lap_var(d / "target" / f.name), 1e-9)
                  for f in sorted((d / "target").glob("*.png"))]
        print(f"锐度比 {tag}：{np.mean(ratios):.3f}（laplacian var, rend/target）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
