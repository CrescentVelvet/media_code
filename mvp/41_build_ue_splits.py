#!/usr/bin/env python3
"""生成 UE 数据集的训练/测试/诊断划分与冻结评测视角清单。

输出（都写在数据集根目录，清单行相对于数据集根目录）：
- ue_train_86.txt     训练清单（Cooper 以外全部非空 case），每行 '<batch>/<case>/opencv_cameras.json'
- ue_test_cooper_4.txt 测试清单（Cooper 全部 case，角色级零泄漏）
- ue_diag_2.txt       诊断清单（训练集子集：Danielle/Bernice 各 1 个，帧数最多者）
- ue_eval_views.json  Cooper 4 case 的冻结评测清单（10 输入 + 2 内插，§4.2 口径）
- ue_manifest.json    上述文件的 sha256 清单

评测视角选择规则（§4.2，确定性、无随机）：
1. 轨迹分段：源 cameras.json 的 'w2c' 字段实为 c2w，取相机位置；连续位置间距 >
   3×中位数 即分段。环闭合段（首末位置距离 < 2×连续间距中位数）识别为重复端点，
   末帧从候选池剔除。
2. 10 输入：按段长比例分配名额（最大余数法凑整到 10；段数 > 10 时取最大的 10 段），
   段内沿弧等距取点；若等距取点撞重，按「与已选点最小距离最大」补足。
3. 2 内插 target：同段内相邻已选输入之间、间隙最大的弧段中点（帧必须未入选），
   两张分布在**不同段**；记录两端输入对、段号、所在高度层与方位角。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

N_INPUT = 10
N_INTERP = 2
SEG_BREAK_K = 3.0      # 连续间距 > 3×中位数 → 分段
RING_K = 2.0           # 首末距离 < 2×中位数 → 环闭合（重复端点）


def _parse_case(case: str):
    parts = case.split("_and_")
    return (parts[0] if parts else "?"), (parts[1] if len(parts) > 1 else "?")


def _scan(root: str):
    """返回 rows: dict(relpath, batch, case, scene, char, n_images)。"""
    rows = []
    for batch in sorted(os.listdir(root)):
        bdir = os.path.join(root, batch)
        if not os.path.isdir(bdir):
            continue
        for case in sorted(os.listdir(bdir)):
            cdir = os.path.join(bdir, case)
            if not os.path.isdir(cdir):
                continue
            img = os.path.join(cdir, "images")
            n = len(os.listdir(img)) if os.path.isdir(img) else 0
            scene, char = _parse_case(case)
            rows.append({"relpath": f"{batch}/{case}", "batch": batch, "case": case,
                         "scene": scene, "char": char, "n_images": n, "cdir": cdir})
    return rows


def _positions(cdir: str):
    """从源 cameras.json 取 (positions, forwards, frame_rgb_paths)。"""
    with open(os.path.join(cdir, "cameras.json"), encoding="utf-8") as f:
        blob = json.load(f)
    P, F, paths = [], [], []
    for fr in blob["frames"]:
        c2w = np.asarray(fr["w2c"], dtype=np.float64).reshape(4, 4)
        P.append(c2w[:3, 3])
        F.append(c2w[:3, 2])
        paths.append(fr["rgb_path"].replace("\\", "/"))
    return np.asarray(P), np.asarray(F), paths


def _segments(P: np.ndarray):
    """返回 (seg_id 数组, 每段 dict(start,end,ring,layer_y))。"""
    n = len(P)
    if n < 2:
        return np.zeros(n, int), [{"start": 0, "end": n - 1, "ring": False,
                                   "layer_y": float(P[0, 1]) if n else 0.0}]
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    med = float(np.median(d))
    thr = max(SEG_BREAK_K * med, 1e-9)
    seg_id = np.zeros(n, int)
    sid = 0
    for i in range(n - 1):
        if d[i] > thr:
            sid += 1
        seg_id[i + 1] = sid
    segs = []
    for s in range(sid + 1):
        idx = np.where(seg_id == s)[0]
        ring = bool(np.linalg.norm(P[idx[0]] - P[idx[-1]]) < RING_K * med) if len(idx) > 1 else False
        segs.append({"start": int(idx[0]), "end": int(idx[-1]), "ring": ring,
                     "layer_y": float(P[idx, 1].mean())})
    return seg_id, segs


def _largest_remainder_quota(lengths, total):
    """按段长比例分配 total 个名额，每段至少 1（段数<=total 时），最大余数法凑整。"""
    n_seg = len(lengths)
    if n_seg > total:
        keep = np.argsort(np.asarray(lengths))[::-1][:total]
        mask = np.zeros(n_seg, bool)
        mask[keep] = True
        lengths = [l if mask[i] else 0 for i, l in enumerate(lengths)]
    s = float(sum(lengths))
    raw = [total * l / s if l > 0 else 0.0 for l in lengths]
    quota = [max(1, int(np.floor(r))) if l > 0 else 0 for r, l in zip(raw, lengths)]
    quota = [min(q, l) for q, l in zip(quota, lengths)]   # 名额不超候选数
    while sum(quota) > total:
        i = int(np.argmax([q - 1 for q in quota]))
        quota[i] -= 1
    while sum(quota) < total:
        # 给余数最大且还能加的分
        rem = [(raw[i] - np.floor(raw[i])) if quota[i] < lengths[i] and lengths[i] > 0 else -1
               for i in range(n_seg)]
        i = int(np.argmax(rem))
        if rem[i] < 0:
            break
        quota[i] += 1
    return quota


def _pick_in_segment(cand_idx, k):
    """在段候选帧（升序帧号）沿弧等距取 k 个；撞重则按最小距离最大补足。"""
    n = len(cand_idx)
    k = min(k, n)
    picks = sorted(set(int(round(x)) for x in np.linspace(0, n - 1, k)))
    while len(picks) < k:
        rest = [i for i in range(n) if i not in picks]
        best = max(rest, key=lambda i: min(abs(i - p) for p in picks))
        picks.append(best)
    return sorted(cand_idx[i] for i in picks)


def _eval_views(cdir: str):
    """为单个 Cooper case 生成 10 输入 + 2 内插清单。"""
    P, F, paths = _positions(cdir)
    seg_id, segs = _segments(P)
    # 候选池：剔除环闭合段的重复末帧
    cand = []
    for s, seg in enumerate(segs):
        idx = list(range(seg["start"], seg["end"] + 1))
        if seg["ring"] and len(idx) > 1:
            idx = idx[:-1]
        cand.append(idx)
    lengths = [len(c) for c in cand]
    quota = _largest_remainder_quota(lengths, N_INPUT)

    inputs, input_set = [], set()
    for s, (c, q) in enumerate(zip(cand, quota)):
        for fi in _pick_in_segment(c, q):
            inputs.append({"frame_idx": int(fi), "file": paths[fi], "seg": int(s),
                           "layer_y": round(segs[s]["layer_y"], 4),
                           "reason": f"seg{s} 弧等距分层选点"})
            input_set.add(int(fi))
    assert len(inputs) == N_INPUT, f"输入数 {len(inputs)} ≠ {N_INPUT}"

    # 内插候选：同段内相邻已选输入的间隙
    gaps = []
    for s, seg in enumerate(segs):
        chosen = sorted(i["frame_idx"] for i in inputs if i["seg"] == s)
        for a, b in zip(chosen[:-1], chosen[1:]):
            if b - a >= 2:  # 中间至少 1 帧
                mid = (a + b) // 2
                if mid not in input_set:
                    gaps.append({"gap": b - a, "seg": int(s), "a": int(a), "b": int(b), "mid": int(mid)})
    gaps.sort(key=lambda g: -g["gap"])
    interps, used_seg = [], set()
    for g in gaps:
        if len(interps) >= N_INTERP:
            break
        if g["seg"] in used_seg and len(interps) < N_INTERP:
            continue  # 两张分布在不同段
        a_file, b_file = paths[g["a"]], paths[g["b"]]
        interps.append({"frame_idx": g["mid"], "file": paths[g["mid"]], "seg": g["seg"],
                        "layer_y": round(segs[g["seg"]]["layer_y"], 4),
                        "between_inputs": [a_file, b_file],
                        "reason": f"seg{g['seg']} 相邻输入 {os.path.basename(a_file)}~{os.path.basename(b_file)} 弧段中点（间隙 {g['gap']} 帧）"})
        used_seg.add(g["seg"])
    if len(interps) < N_INTERP:
        raise RuntimeError(f"合格内插帧不足（只有 {len(interps)} 张），需人工修订清单")

    # 校验：输入无重复位姿、输入与 target 不重叠
    pin = P[[i["frame_idx"] for i in inputs]]
    dmin = min(np.linalg.norm(pin[i] - pin[j])
               for i in range(len(pin)) for j in range(i + 1, len(pin)))
    if dmin < 1e-6:
        raise RuntimeError(f"输入存在重复位姿（min dist {dmin:.2e}）")
    if any(t["frame_idx"] in input_set for t in interps):
        raise RuntimeError("内插 target 与输入重叠")
    return {"inputs": inputs, "interp_targets": interps,
            "segments": [{"seg": s, "start": seg["start"], "end": seg["end"],
                          "ring": seg["ring"], "layer_y": round(seg["layer_y"], 4)}
                         for s, seg in enumerate(segs)]}


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="UE 数据集根目录")
    p.add_argument("--expect-train", type=int, default=86)
    p.add_argument("--expect-test", type=int, default=4)
    p.add_argument("--test-char", default="Cooper")
    p.add_argument("--diag-chars", default="Danielle,Bernice")
    a = p.parse_args()

    rows = _scan(a.root)
    valid = [r for r in rows if r["n_images"] > 0]
    train = [r for r in rows if r["char"] != a.test_char and r["n_images"] > 0]
    test = [r for r in rows if r["char"] == a.test_char and r["n_images"] > 0]
    empty = [r for r in rows if r["n_images"] == 0]
    print(f"扫描: {len(rows)} case，有效 {len(valid)}，空图 {len(empty)}")
    for r in empty:
        print(f"  ⚠️ 空图跳过: {r['relpath']}")
    if len(train) != a.expect_train:
        sys.exit(f"❌ 训练集 {len(train)} ≠ 预期 {a.expect_train}")
    if len(test) != a.expect_test:
        sys.exit(f"❌ 测试集 {len(test)} ≠ 预期 {a.expect_test}")

    diag = []
    for ch in a.diag_chars.split(","):
        cand = sorted([r for r in train if r["char"] == ch.strip()],
                      key=lambda r: (-r["n_images"], r["relpath"]))
        if not cand:
            sys.exit(f"❌ 诊断角色 {ch} 在训练集中无候选")
        diag.append(cand[0])
        print(f"诊断 {ch}: {cand[0]['relpath']}（frames={cand[0]['n_images']}，规则：帧数最多者）")

    def _line(r):
        return f"{r['relpath']}/opencv_cameras.json"

    def _write_list(name, rows_):
        path = os.path.join(a.root, name)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(_line(r) for r in rows_) + "\n")
        return path

    p_train = _write_list(f"ue_train_{len(train)}.txt", train)
    p_test = _write_list(f"ue_test_{a.test_char.lower()}_{len(test)}.txt", test)
    p_diag = _write_list(f"ue_diag_{len(diag)}.txt", diag)

    # 冻结评测清单（仅测试集）
    eval_views = {"note": ("UE held-out eval views, frozen by 41_build_ue_splits.py. "
                           "10 input views (gs=2) + 2 interp targets per case; "
                           "see UE_DATA_EXPERIMENT.md §4.2. 输入顺序固定为下表顺序。"),
                  "n_input": N_INPUT, "n_interp": N_INTERP, "cases": {}}
    for r in test:
        ev = _eval_views(r["cdir"])
        eval_views["cases"][r["relpath"]] = ev
        segs = ev["segments"]
        print(f"评测清单 {r['relpath']}: {len(segs)} 段"
              f"（ring={sum(1 for s in segs if s['ring'])}），"
              f"输入 {N_INPUT} + 内插 {len(ev['interp_targets'])}")
    p_eval = os.path.join(a.root, "ue_eval_views.json")
    with open(p_eval, "w", encoding="utf-8", newline="\n") as f:
        json.dump(eval_views, f, ensure_ascii=False, indent=1)

    manifest = {os.path.basename(p): _sha256(p) for p in (p_train, p_test, p_diag, p_eval)}
    p_man = os.path.join(a.root, "ue_manifest.json")
    with open(p_man, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"note": "sha256 of split lists and eval views",
                   "root": os.path.basename(a.root.rstrip("/\\")),
                   "sha256": manifest}, f, ensure_ascii=False, indent=1)

    print("\n✅ 写出:")
    for p_ in (p_train, p_test, p_diag, p_eval, p_man):
        print(f"  {p_}")
    print("sha256:")
    for k, v in manifest.items():
        print(f"  {k}: {v[:16]}...")
    print(f"\n训练 {len(train)} / 测试 {len(test)} / 诊断 {len(diag)}（诊断含在训练内）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
