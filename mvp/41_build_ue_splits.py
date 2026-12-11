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
   两张分布在**不同段**；并做**局部内插资格检查**（见下），不满足就换下一个候选。

内插资格（v1.9 新增，原版只看帧号间隔 → 实测出过 45.4°/48.4° 夹角与 ±1.43 m 的 Y 跳变）：
  - `nearest_input_deg`   ：target 光轴与**最近输入**光轴的夹角 ≤ MAX_INTERP_DEG；
  - `endpoint_span_deg`   ：target 所夹两端输入的光轴夹角 ≤ MAX_SPAN_DEG
                            （两端 >180° 说明是绕到背面，帧号在中间 ≠ 视角在中间）；
  - `y_span_in_seg`       ：同段内相机高度范围 ≤ MAX_SEG_Y_SPAN（整段均值掩盖上下层）；
  - 默认收紧为「真正相邻的一对输入」优先，间隙最大不再是唯一排序依据。
  全部指标写进 ue_eval_views.json，评测前可复核；不满足则整个脚本失败而非静默降级。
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

# 内插资格门槛（v1.9）。依据：本轮实测若只看"最大帧号间隙中点"，会选出
# 最近输入夹角 27.9°~48.4°、段内 Y 跨度 ±1.43 m 的 target —— 那已经不是
# "局部视角过渡"，而是跨层/转到背面，用作辅榜会失真。
MAX_INTERP_DEG = 20.0   # target 到最近输入的夹角上限（局部）
MAX_SPAN_DEG = 90.0     # target 两端输入的夹角上限（同一段弧，非绕背）
MAX_SEG_Y_SPAN = 0.6    # 同段内相机高度跨度上限（m），防"整段均值掩盖上下层"
STRICT_INTERP = False   # True = 未达门槛即失败；False = 写清单但标 qualified=false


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


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """两个光轴（已归一化或未归一化均可）的夹角，度。"""
    na = np.linalg.norm(a) + 1e-12
    nb = np.linalg.norm(b) + 1e-12
    c = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def _eval_views(cdir: str):
    """为单个 Cooper case 生成 10 输入 + 2 内插清单（含资格指标）。"""
    P, F, paths = _positions(cdir)
    Fn = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12)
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
    if not gaps:
        raise RuntimeError("没有任何段内间隙可做内插候选")

    # ---- 资格评分（v1.9）：把三项几何指标算出来，按「是否真局部」排序 ----
    for g in gaps:
        m, a, b = g["mid"], g["a"], g["b"]
        g["nearest_input_deg"] = round(_angle_deg(Fn[m], Fn[a]) if
                                       _angle_deg(Fn[m], Fn[a]) <= _angle_deg(Fn[m], Fn[b])
                                       else _angle_deg(Fn[m], Fn[b]), 2)
        g["endpoint_span_deg"] = round(_angle_deg(Fn[a], Fn[b]), 2)
        seg = segs[g["seg"]]
        ys = P[seg["start"]:seg["end"] + 1, 1]
        g["y_span_in_seg"] = round(float(ys.max() - ys.min()), 4)
        g["qualified"] = (g["nearest_input_deg"] <= MAX_INTERP_DEG
                          and g["endpoint_span_deg"] <= MAX_SPAN_DEG
                          and g["y_span_in_seg"] <= MAX_SEG_Y_SPAN)
        # 排序：先合格，再按 (夹角和, 段内Y跨度) 从小到大 —— 真正"最近邻过渡"优先，
        # 不再把"帧号间隙最大"当首选（那正是选出 45° 夹角的原因）。
        g["_key"] = (0 if g["qualified"] else 1,
                     g["nearest_input_deg"] + g["endpoint_span_deg"],
                     g["y_span_in_seg"],
                     -g["gap"])
    gaps.sort(key=lambda x: x["_key"])

    interps, used_seg = [], set()
    for g in gaps:
        if len(interps) >= N_INTERP:
            break
        if g["seg"] in used_seg:
            continue  # 两张分布在不同段
        a_file, b_file = paths[g["a"]], paths[g["b"]]
        interps.append({"frame_idx": g["mid"], "file": paths[g["mid"]], "seg": g["seg"],
                        "layer_y": round(segs[g["seg"]]["layer_y"], 4),
                        "between_inputs": [a_file, b_file],
                        "nearest_input_deg": g["nearest_input_deg"],
                        "endpoint_span_deg": g["endpoint_span_deg"],
                        "y_span_in_seg": g["y_span_in_seg"],
                        "qualified": g["qualified"],
                        "reason": (f"seg{g['seg']} 相邻输入 "
                                   f"{os.path.basename(a_file)}~{os.path.basename(b_file)} "
                                   f"弧段中点；距最近输入 {g['nearest_input_deg']:.1f}°，"
                                   f"两端跨度 {g['endpoint_span_deg']:.1f}°，"
                                   f"段内 Y 跨度 {g['y_span_in_seg']:.2f}m"
                                   f"{'' if g['qualified'] else '（⚠️ 未达局部内插门槛）'}")})
        used_seg.add(g["seg"])
    if len(interps) < N_INTERP:
        raise RuntimeError(f"合格内插帧不足（只有 {len(interps)} 张），需人工修订清单")

    # ---- 未达门槛怎么办（v1.9 定论）----
    # 实测真相：10 个输入覆盖 360° 整圈，任意相邻输入的平均夹角 = 360/10 = 36°，
    # 而实际四点最小间隙是 84°/105°/116°/170° —— **在 10 输入整圈覆盖的前提下，
    # 「最近邻输入夹角 ≤20°」在几何上不可能满足**。这不是脚本 bug，改阈值也改不出来。
    # 因此：
    #   默认 -> 照常写清单，但每条 target 标 qualified=false，并在清单顶层写
    #           interp_is_local=false；辅榜只能作「跨视角一致性探测」，不得称为
    #           「局部视角过渡已验收」（与文档 §1/§4.2 的披露口径一致）。
    #   --strict-interp -> 直接失败，适用于将来改用更密输入（如 24v）时强制验收。
    unq = [t for t in interps if not t["qualified"]]
    if unq and STRICT_INTERP:
        detail = "; ".join(
            f"seg{t['seg']} frame{t['frame_idx']}（最近输入 {t['nearest_input_deg']:.1f}°，"
            f"跨度 {t['endpoint_span_deg']:.1f}°，Y 跨度 {t['y_span_in_seg']:.2f}m）"
            for t in unq)
        raise RuntimeError(
            f"--strict-interp：内插 target 未达局部过渡门槛 —— {detail}\n"
            f"  （10 输入整圈覆盖时 20° 门槛几何上不可达；只有提高输入密度才能满足）")
    if unq:
        print(f"  ⚠️ {len(unq)} 张内插 target 未达局部门槛（夹角 "
              f"{min(t['nearest_input_deg'] for t in unq):.0f}°~"
              f"{max(t['nearest_input_deg'] for t in unq):.0f}°）→ 标 qualified=false，"
              f"辅榜降级为跨视角一致性探测")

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
    p.add_argument("--strict-interp", action="store_true",
                   help="内插 target 未达局部过渡门槛即失败（默认只标记 qualified=false）")
    a = p.parse_args()
    global STRICT_INTERP
    STRICT_INTERP = a.strict_interp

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
                  "n_input": N_INPUT, "n_interp": N_INTERP, "cases": {},
                  "interp_gate": {"max_interp_deg": MAX_INTERP_DEG,
                                  "max_span_deg": MAX_SPAN_DEG,
                                  "max_seg_y_span": MAX_SEG_Y_SPAN},
                  "interp_is_local": None}
    _all_q = []
    for r in test:
        ev = _eval_views(r["cdir"])
        _all_q += [bool(t["qualified"]) for t in ev["interp_targets"]]
        eval_views["cases"][r["relpath"]] = ev
        segs = ev["segments"]
        print(f"评测清单 {r['relpath']}")
        print(f"  {len(segs)} 段（ring={sum(1 for s in segs if s['ring'])}），"
              f"输入 {N_INPUT} + 内插 {len(ev['interp_targets'])}")
        for t in ev["interp_targets"]:
            print(f"    target frame{t['frame_idx']:>4} seg{t['seg']}: "
                  f"最近输入 {t['nearest_input_deg']:>5.1f}° / 两端跨度 "
                  f"{t['endpoint_span_deg']:>5.1f}° / 段内Y跨度 "
                  f"{t['y_span_in_seg']:.2f}m -> "
                  f"{'✅ 局部' if t['qualified'] else '⚠️ 非局部'}")
    eval_views["interp_is_local"] = bool(_all_q) and all(_all_q)
    if not eval_views["interp_is_local"]:
        eval_views["note"] += (" ⚠️ 内插 target 未达局部过渡门槛（10 输入整圈覆盖，"
                               "相邻输入夹角 ≥84°），辅榜只能作跨视角一致性探测，"
                               "不得表述为「局部视角过渡已验收」。")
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
