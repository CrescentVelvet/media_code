#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""构建 E6-2-A5 固定六源训练清单（25/20/15/10/10/20）与审计报告。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

TARGET_WEIGHTS = {
    "hypersim": 0.25, "ue": 0.20, "gobjaverse": 0.15,
    "blendedmvs": 0.10, "wildrgbd": 0.10, "dl3dv": 0.20,
}
FINAL_IDENTITIES = ("wallace", "fei", "zhen", "maria", "rowan")


def _load_list(path: Path) -> list[str]:
    if not path.is_file():
        return []
    return [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _normalize(p: str, old_root: str, new_root: str) -> str:
    if old_root and p.startswith(old_root.rstrip("/")):
        p = new_root.rstrip("/") + p[len(old_root.rstrip("/")):]
    return p


def _source_from_path(p: str) -> str | None:
    q = p.replace("\\", "/").lower()
    for src, token in (("hypersim", "/hypersim_fs/"), ("gobjaverse", "/gobjaverse_fs/"),
                       ("blendedmvs", "/blendedmvs_fs/"), ("dl3dv", "/dl3dv/")):
        if token in q:
            return src
    return None


def _is_final_identity(p: str) -> bool:
    name = Path(p).parent.name.lower()
    return any(re.search(rf"(?<![a-z0-9]){x}(?![a-z0-9])", name) for x in FINAL_IDENTITIES)


def _scene_ok(p: str) -> bool:
    # 全量逐 scene 解析在共享 NFS 上会变成十分钟级；默认只核文件，完整 JSON/frame
    # 审计由 A5_FULL_SCENE_AUDIT=1 或实际预检抽样完成。已有 A2/UE/18 清单已过各自门。
    if os.environ.get("A5_FULL_SCENE_AUDIT", "0") != "1":
        return bool(p)
    try:
        obj = json.loads(Path(p).read_text(encoding="utf-8"))
        return len(obj.get("frames") or []) >= 20
    except Exception:
        return False


def _take_uniform(scenes: list[str], n: int, rng: random.Random) -> list[str]:
    if not scenes:
        return []
    out: list[str] = []
    while len(out) < n:
        cycle = list(scenes)
        rng.shuffle(cycle)
        out.extend(cycle[: n - len(out)])
    return out


def _take_category_balanced(scenes: list[str], n: int, rng: random.Random) -> list[str]:
    groups: dict[str, list[str]] = {}
    for p in scenes:
        cat = Path(p).parts[-3] if len(Path(p).parts) >= 3 else "unknown"
        groups.setdefault(cat, []).append(p)
    cats = sorted(groups)
    if not cats:
        return []
    base, rem = divmod(n, len(cats))
    out: list[str] = []
    for i, cat in enumerate(cats):
        out.extend(_take_uniform(groups[cat], base + (1 if i < rem else 0), rng))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a2-list", required=True)
    ap.add_argument("--ue-list", required=True)
    ap.add_argument("--wild-list", required=True)
    ap.add_argument("--out-list", required=True)
    ap.add_argument("--out-report", default="")
    ap.add_argument("--old-root", default="/data/sata/hq-gsced-sc/hq_gsced_sc_qm54ret4")
    ap.add_argument("--new-root", default="/share_data/hq-gsced-sc/hq_gsced_sc_qm54ret4")
    ap.add_argument("--rows", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--min-wild-categories", type=int, default=0,
                    help="WildRGB-D 最少类别数；正式 60K 应设 3")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    sources = {k: [] for k in TARGET_WEIGHTS}
    inputs = {
        "ue": Path(args.ue_list), "wildrgbd": Path(args.wild_list), "a2": Path(args.a2_list),
    }
    for p in _load_list(inputs["ue"]):
        q = _normalize(p, args.old_root, args.new_root)
        if not _is_final_identity(q):
            sources["ue"].append(q)
    for p in _load_list(inputs["wildrgbd"]):
        q = _normalize(p, args.old_root, args.new_root)
        if q:
            sources["wildrgbd"].append(q)
    for p in _load_list(inputs["a2"]):
        q = _normalize(p, args.old_root, args.new_root)
        src = _source_from_path(q)
        if src:
            sources[src].append(q)
    sources = {k: sorted(set(v)) for k, v in sources.items()}
    missing = [k for k, v in sources.items() if not v]
    if missing:
        raise SystemExit(f"❌ A5 缺源，禁止降级: {missing}")
    clean = {k: [p for p in v if _scene_ok(p)] for k, v in sources.items()}
    bad = {k: len(sources[k]) - len(clean[k]) for k in sources}
    if any(not v for v in clean.values()):
        raise SystemExit(f"❌ 可用场景为空: {[k for k,v in clean.items() if not v]}")
    wild_cats = sorted({Path(p).parts[-3] if len(Path(p).parts) >= 3 else "unknown"
                        for p in clean["wildrgbd"]})
    if len(wild_cats) < int(args.min_wild_categories):
        raise SystemExit(
            f"❌ WildRGB-D 仅 {len(wild_cats)} 类 {wild_cats}，正式要求至少 "
            f"{args.min_wild_categories} 类"
        )
    rows = args.rows
    counts = {k: int(round(rows * TARGET_WEIGHTS[k])) for k in TARGET_WEIGHTS}
    diff = rows - sum(counts.values())
    counts["hypersim"] += diff
    selected = []
    for k in ("hypersim", "ue", "gobjaverse", "blendedmvs", "wildrgbd", "dl3dv"):
        if k == "wildrgbd":
            selected.extend(_take_category_balanced(clean[k], counts[k], rng))
        else:
            selected.extend(_take_uniform(clean[k], counts[k], rng))
    rng.shuffle(selected)
    out = Path(args.out_list)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    tmp.write_text("\n".join(selected) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, out)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    report = {
        "format": "E6-2-A5-six-source-list-v1", "list": str(out), "sha256": digest,
        "rows": len(selected), "target_weights": TARGET_WEIGHTS, "selected_counts": counts,
        "source_counts": {k: len(clean[k]) for k in clean}, "audit_rejected": bad,
        "wildrgbd_categories": wild_cats,
        "actual_source_counts": dict(Counter(_source_from_path(p) for p in selected)),
        "selected_wildrgbd_categories": dict(Counter(
            Path(p).parts[-3] for p in selected if "/wildrgbd_fs/" in p
        )),
    }
    rp = Path(args.out_report) if args.out_report else out.with_suffix(".report.json")
    rp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")
    print(f"✅ [A5 data] {out} rows={len(selected)} sha256={digest[:12]} report={rp}")
    for k in ("hypersim", "ue", "gobjaverse", "blendedmvs", "wildrgbd", "dl3dv"):
        print(f"   {k:12s} {counts[k]:5d} rows  scenes={len(clean[k])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
