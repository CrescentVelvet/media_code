#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6-2-A6 data preparation and audit.

A6 intentionally does not copy A5's fixed 20K manifest.  It builds a new
full-pool training list and a manifest consumed by ``a6_step_sampler.py``.
The sampler applies the 20/20/10/5/10/35 weights dynamically at every step.
WildRGB-D category pools are kept separately so the sampler can rotate
without replacement inside each category and keep category exposure balanced.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

SOURCE_NAMES = ("hypersim", "ue", "gobjaverse", "blendedmvs", "wildrgbd", "dl3dv")
TARGET_WEIGHTS = {"hypersim": 0.20, "ue": 0.20, "gobjaverse": 0.10,
                  "blendedmvs": 0.05, "wildrgbd": 0.10, "dl3dv": 0.35}
DEPTH_SOURCES = {"hypersim", "ue", "gobjaverse", "blendedmvs", "wildrgbd"}
FINAL_UE_IDENTITIES = {"wallace", "fei", "zhen", "maria", "rowan"}


def log(*args: Any) -> None:
    print(*args, flush=True)


def _norm_abs(p: str | Path) -> str:
    return os.path.normpath(os.path.abspath(str(p).replace("\\", "/")))


def _replace_root(p: str, old_root: str, new_root: str) -> str:
    q = str(p).replace("\\", "/")
    if old_root and q.startswith(old_root.rstrip("/")):
        return new_root.rstrip("/") + q[len(old_root.rstrip("/")):]
    return q


def _read_list(path: Path) -> list[str]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = Path(line)
        if not p.is_absolute():
            p = path.parent / p
        out.append(_norm_abs(p))
    return out


def _write_list(path: Path, rows: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    text = "\n".join(rows) + ("\n" if rows else "")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _source_from_path(p: str) -> str | None:
    q = p.replace("\\", "/").lower()
    if "hypersim_fs" in q:
        return "hypersim"
    if "gobjaverse_fs" in q:
        return "gobjaverse"
    if "blendedmvs_fs" in q:
        return "blendedmvs"
    if "dl3dv" in q:
        return "dl3dv"
    return None


def _is_ue_final(p: str, obj: dict[str, Any] | None = None) -> bool:
    vals = []
    if obj:
        for k in ("identity", "character", "role", "subject", "actor", "character_name"):
            if obj.get(k):
                vals.append(str(obj[k]))
    vals.append(p)
    hay = " ".join(vals).lower()
    return any(re.search(r"(?<![a-z0-9])" + re.escape(x) + r"(?![a-z0-9])", hay)
               for x in FINAL_UE_IDENTITIES)


def _ue_identity(p: str, obj: dict[str, Any]) -> str:
    for k in ("identity", "character", "role", "subject", "actor", "character_name"):
        if obj.get(k):
            return re.sub(r"\s+", " ", str(obj[k]).strip().lower())
    return "unknown"


def _scene_category(path: str, obj: dict[str, Any] | None, wild_root: str = "") -> str | None:
    if obj:
        for k in ("category", "class", "object_class", "synset"):
            if obj.get(k):
                return str(obj[k]).strip().lower()
    p = Path(path)
    if len(p.parts) >= 3:
        return p.parent.parent.name.lower() or None
    return None


def _resolve_asset(scene_path: str, raw: str, old_root: str, new_root: str) -> str | None:
    if not raw:
        return None
    q = str(raw).replace("\\", "/")
    cand = q if os.path.isabs(q) else os.path.join(os.path.dirname(scene_path), q)
    cand = _norm_abs(cand)
    if os.path.exists(cand):
        return cand
    repl = _replace_root(q, old_root, new_root)
    if repl != q:
        cand2 = repl if os.path.isabs(repl) else os.path.join(os.path.dirname(scene_path), repl)
        cand2 = _norm_abs(cand2)
        if os.path.exists(cand2):
            return cand2
    return cand


def _load_depth_fraction(path: str, max_dist: float, valid_upper: float = 0.95) -> tuple[float, float, str]:
    """Return (finite-positive fraction, finite-positive-under-max fraction, error)."""
    try:
        p = Path(path)
        if p.suffix.lower() == ".npy":
            arr = np.load(p, allow_pickle=False)
        elif p.suffix.lower() == ".npz":
            z = np.load(p, allow_pickle=False)
            if not z.files:
                return 0.0, 0.0, "npz 空文件"
            arr = z[z.files[0]]
        else:
            from PIL import Image
            arr = np.asarray(Image.open(p))
        arr = np.asarray(arr)
        if arr.ndim == 3:
            arr = arr[..., 0]
        arr = arr.astype(np.float64)
        finite = np.isfinite(arr)
        pos = finite & (arr > 0)
        good = pos & (arr < float(valid_upper) * float(max_dist))
        return (float(pos.mean()) if arr.size else 0.0,
                float(good.mean()) if arr.size else 0.0, "")
    except Exception as exc:
        return 0.0, 0.0, f"{type(exc).__name__}: {exc}"



def _opaque_mask_hits(scene_path: str, source: str, obj: dict[str, Any], frame_idxs: list[int]) -> dict[str, Any]:
    """Find explicit/annotated opaque masks without claiming unsupported subsets."""
    frames = obj.get("frames") or []
    scene_dir = os.path.dirname(scene_path)
    found = []
    for fi in frame_idxs:
        if fi < 0 or fi >= len(frames):
            continue
        fr = frames[fi]
        keys = ("opaque_mask_path", "face_inner_mask_path", "face_mask_path") if source == "ue" else ("opaque_mask_path",)
        hit = None
        for k in keys:
            if fr.get(k):
                raw = str(fr[k]).replace("\\", "/")
                cand = raw if os.path.isabs(raw) else os.path.join(scene_dir, raw)
                if os.path.isfile(cand):
                    hit = cand
                    break
        if hit is None:
            dirs = []
            if source == "ue":
                dirs += [os.path.join(scene_dir, "face_masks", "inner"),
                         os.path.join(scene_dir, "face_masks")]
            if obj.get("opaque_masks_dir"):
                raw_d = str(obj["opaque_masks_dir"]).replace("\\", "/")
                dirs.append(raw_d if os.path.isabs(raw_d) else os.path.join(scene_dir, raw_d))
            dirs.append(os.path.join(scene_dir, "opaque_masks"))
            stems = [f"frame.{fi:05d}", Path(str(fr.get("file_path", ""))).stem, f"{fi:05d}", f"{fi:06d}"]
            for d in dirs:
                for stem in stems:
                    for ext in (".png", ".npy", ".npz"):
                        cand = os.path.join(d, stem + ext)
                        if os.path.isfile(cand):
                            hit = cand
                            break
                    if hit:
                        break
                if hit:
                    break
        if hit:
            found.append(hit)
    return {"checked": len(frame_idxs), "found": len(found), "rate": (len(found) / len(frame_idxs)) if frame_idxs else None,
            "files_examples": found[:3]}

def _audit_scene(path: str, source: str, audit_frames: int, min_frames: int,
                 max_dist: float, old_root: str, new_root: str,
                 open_images: bool = False) -> dict[str, Any]:
    errs: list[str] = []
    rec: dict[str, Any] = {"scene_path": path, "source": source, "num_frames": 0,
                           "category": None, "identity": None,
                           "sampled_frames": 0, "valid_depth_rates": [], "errors": errs}
    try:
        obj = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as exc:
        errs.append(f"scene_json 读取失败 {type(exc).__name__}: {exc}")
        return rec
    frames = obj.get("frames") or []
    rec["num_frames"] = len(frames)
    rec["category"] = _scene_category(path, obj)
    if source == "ue":
        rec["identity"] = _ue_identity(path, obj)
    if len(frames) < int(min_frames):
        errs.append(f"frames={len(frames)} < min_frames={min_frames}")
        return rec
    n = max(1, min(int(audit_frames), len(frames)))
    idxs = sorted(set(int(round(i * (len(frames) - 1) / max(1, n - 1))) for i in range(n))) if n > 1 else [0]
    rec["sampled_frames"] = len(idxs)
    scene_dir = os.path.dirname(path)
    rec["opaque_mask"] = _opaque_mask_hits(path, source, obj, idxs)
    for fi in idxs:
        fr = frames[fi]
        if not isinstance(fr, dict):
            errs.append(f"frame {fi} 非 dict")
            continue
        rgb = _resolve_asset(path, str(fr.get("file_path", "")), old_root, new_root)
        if not rgb or not os.path.isfile(rgb):
            errs.append(f"frame {fi} RGB 不存在: {rgb or fr.get('file_path')!r}")
        elif open_images:
            try:
                from PIL import Image
                with Image.open(rgb) as im:
                    im.verify()
            except Exception as exc:
                errs.append(f"frame {fi} RGB 无法解码: {type(exc).__name__}: {exc}")
        try:
            w, h = float(fr.get("w", 0)), float(fr.get("h", 0))
            fx, fy, cx, cy = (float(fr.get(k, 0)) for k in ("fx", "fy", "cx", "cy"))
            if not (w > 0 and h > 0 and math.isfinite(w) and math.isfinite(h)):
                raise ValueError(f"w/h={w}/{h}")
            if not (fx > 0 and fy > 0 and math.isfinite(fx) and math.isfinite(fy)):
                raise ValueError(f"fx/fy={fx}/{fy}")
            if not (math.isfinite(cx) and math.isfinite(cy) and -0.05 * w <= cx <= 1.05 * w and -0.05 * h <= cy <= 1.05 * h):
                raise ValueError(f"cx/cy={cx}/{cy} w/h={w}/{h}")
        except Exception as exc:
            errs.append(f"frame {fi} 内参/尺寸非法: {exc}")
        depth_raw = fr.get("depth_path", "")
        if source in DEPTH_SOURCES or depth_raw:
            depth = _resolve_asset(path, str(depth_raw), old_root, new_root)
            if not depth_raw or not depth or not os.path.isfile(depth):
                errs.append(f"frame {fi} depth 不存在: {depth or depth_raw!r}")
            else:
                vp, vg, derr = _load_depth_fraction(depth, max_dist)
                if derr:
                    errs.append(f"frame {fi} depth 无法读取: {derr}")
                rec["valid_depth_rates"].append(vg)
                if vg <= 0.0:
                    errs.append(f"frame {fi} depth 有效率为 0")
    return rec

def _official_val_names(raw_root: str, cat: str) -> tuple[set[str] | None, str | None]:
    if not raw_root:
        return None, "未提供 --wild-raw-root"
    root = Path(raw_root)
    cands = [root / cat / cat / "nvs_list.json", root / cat / "nvs_list.json",
             root / cat / cat / "camera_eval_list.json", root / cat / "camera_eval_list.json"]
    for p in cands:
        if p.is_file():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                out = set()
                for x in d.get("val", []):
                    q = str(x).replace("\\", "/").strip()
                    out.add(q)
                    out.add(Path(q).name)
                    if q.startswith("scenes/"):
                        out.add(q.split("scenes/", 1)[1])
                return out, None
            except Exception as exc:
                return None, f"{p}: {type(exc).__name__}: {exc}"
    return None, f"找不到 {cat} 的官方划分文件"


def _a4_lists(manifest_path: str) -> dict[str, list[str] | None]:
    out: dict[str, list[str] | None] = {}
    if not manifest_path:
        return out
    p = Path(manifest_path)
    if not p.is_file():
        return out
    try:
        m = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return out
    srcs = m.get("sources") or {}
    def take(src: str, key: str) -> list[str] | None:
        lp = (srcs.get(src) or {}).get(key)
        if not lp:
            return None
        rows = _read_list(Path(lp))
        return rows if rows else None
    out.update({
        "ue_dev": take("ue", "dev_list"), "ue_test": take("ue", "test_list"),
        "hypersim_val": take("hypersim", "val_list"),
        "wildrgbd_original": take("wildrgbd", "val_list"),
        "dl3dv_dev": take("dl3dv", "dev_list"),
    })
    return out


def _load_val_list(path: str, old_root: str, new_root: str) -> list[str]:
    if not path:
        return []
    rows = _read_list(Path(path))
    return sorted({_norm_abs(_replace_root(x, old_root, new_root)) for x in rows})


def main() -> int:
    ap = argparse.ArgumentParser(description="E6-2-A6 六源全量清单与 WildRGB-D 审计")
    ap.add_argument("--a2-list", required=True)
    ap.add_argument("--ue-list", required=True)
    ap.add_argument("--wild-train-list", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--wild-val-original", default="")
    ap.add_argument("--wild-val-expanded", default="")
    ap.add_argument("--hypersim-val", default="")
    ap.add_argument("--dl3dv-dev", default="")
    ap.add_argument("--ue-dev", default="")
    ap.add_argument("--ue-test", default="")
    ap.add_argument("--a4-manifest", default="")
    ap.add_argument("--wild-raw-root", default="")
    ap.add_argument("--wild-prep-done", default="")
    ap.add_argument("--old-root", default="")
    ap.add_argument("--new-root", default="")
    ap.add_argument("--expect-wild-categories", type=int, default=0)
    ap.add_argument("--audit-frames", type=int, default=3)
    ap.add_argument("--min-frames", type=int, default=20)
    ap.add_argument("--max-depth", type=float, default=500.0)
    ap.add_argument("--open-images", action="store_true")
    ap.add_argument("--require-official-split", action="store_true")
    ap.add_argument("--require-val", action="store_true")
    ap.add_argument("--drop-invalid", action="store_true")
    ap.add_argument("--allow-blockers", action="store_true")
    a = ap.parse_args()
    out = Path(a.out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    blockers: list[str] = []
    warnings: list[str] = []

    for p, label in ((a.a2_list, "A2 list"), (a.ue_list, "UE list"),
                     (a.wild_train_list, "WildRGB-D train list")):
        if not os.path.isfile(p):
            blockers.append(f"{label} 不存在: {p}")
    if a.wild_prep_done and not os.path.isfile(a.wild_prep_done):
        blockers.append(f"WildRGB-D _PREP_DONE 不存在: {a.wild_prep_done}")
    if blockers:
        report = {"format": "E6-2-A6-manifest-v1", "status": "blocked", "blockers": blockers,
                  "warnings": warnings}
        (out / "a6_manifest.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8", newline="\n")
        for b in blockers:
            log(f"❌ BLOCKER: {b}")
        return 0 if a.allow_blockers else 1

    sources: dict[str, set[str]] = {s: set() for s in SOURCE_NAMES}
    for p in _read_list(Path(a.a2_list)):
        q = _norm_abs(_replace_root(p, a.old_root, a.new_root))
        src = _source_from_path(q)
        if src:
            sources[src].add(q)
    ue_skipped_final = 0
    for p in _read_list(Path(a.ue_list)):
        q = _norm_abs(_replace_root(p, a.old_root, a.new_root))
        obj = None
        try:
            obj = json.loads(Path(q).read_text(encoding="utf-8"))
        except Exception:
            pass
        if _is_ue_final(q, obj):
            ue_skipped_final += 1
            continue
        sources["ue"].add(q)
    for p in _read_list(Path(a.wild_train_list)):
        q = _norm_abs(_replace_root(p, a.old_root, a.new_root))
        sources["wildrgbd"].add(q)
    sources = {s: sorted(v) for s, v in sources.items()}
    for s in SOURCE_NAMES:
        if not sources[s]:
            blockers.append(f"训练源为空: {s}")

    a4_lists = _a4_lists(a.a4_manifest)
    val_paths = {
        "wildrgbd_original": a.wild_val_original,
        "wildrgbd_expanded": a.wild_val_expanded,
        "hypersim_val": a.hypersim_val,
        "dl3dv_dev": a.dl3dv_dev,
        "ue_dev": a.ue_dev,
        "ue_test": a.ue_test,
    }
    for key in ("wildrgbd_original", "hypersim_val", "dl3dv_dev", "ue_dev", "ue_test"):
        if not val_paths[key] and a4_lists.get(key):
            val_paths[key] = "__A4__:" + key
    validations: dict[str, list[str]] = {}
    for key, lp in val_paths.items():
        if lp.startswith("__A4__:"):
            rows = [_norm_abs(_replace_root(x, a.old_root, a.new_root)) for x in (a4_lists.get(lp.split(":", 1)[1]) or [])]
        else:
            rows = _load_val_list(lp, a.old_root, a.new_root) if lp else []
        if not rows and key == "wildrgbd_original" and a.wild_val_expanded:
            rows = _load_val_list(a.wild_val_expanded, a.old_root, a.new_root)
            if rows:
                warnings.append("wildrgbd_original 未单独提供，暂按 expanded 清单记录；正式评测需补原始 30 场景")
        if not rows and key == "wildrgbd_expanded" and a.wild_val_original:
            rows = _load_val_list(a.wild_val_original, a.old_root, a.new_root)
            if rows:
                warnings.append("wildrgbd_expanded 未单独提供，暂按 original 清单记录")
        validations[key] = rows
        if a.require_val and not rows:
            blockers.append(f"验证集为空/未提供: {key}")
        elif not rows:
            warnings.append(f"验证集未提供: {key}")
    val_queue = [(k, x) for k, rows in validations.items() for x in rows]
    bad_val_files = [f"{k}: {p}" for k, p in val_queue if not os.path.isfile(p)]
    if bad_val_files:
        blockers.append(f"验证集路径不存在 {len(bad_val_files)} 个；示例={bad_val_files[:3]}")
    train_all = {p for rows in sources.values() for p in rows}
    val_all = {p for _, p in val_queue}
    overlap = sorted(train_all & val_all)
    if overlap:
        blockers.append(f"训练/验证路径重叠 {len(overlap)} 个；示例={overlap[:3]}")

    ue_train_ids, ue_val_ids = set(), set()
    for p in sources["ue"]:
        try:
            ue_train_ids.add(_ue_identity(p, json.loads(Path(p).read_text(encoding="utf-8"))))
        except Exception:
            ue_train_ids.add("unknown")
    for key in ("ue_dev", "ue_test"):
        for p in validations.get(key, []):
            try:
                ue_val_ids.add(_ue_identity(p, json.loads(Path(p).read_text(encoding="utf-8"))))
            except Exception:
                ue_val_ids.add("unknown")
    ue_id_overlap = sorted((ue_train_ids & ue_val_ids) - {"unknown"})
    if ue_id_overlap:
        blockers.append(f"UE train/val identity 重叠: {ue_id_overlap}")

    audit_sources: dict[str, Any] = {}
    clean: dict[str, list[str]] = {}
    invalid_scenes: dict[str, list[str]] = {}
    for src in SOURCE_NAMES:
        recs, bad = [], []
        for p in sources[src]:
            r = _audit_scene(p, src, a.audit_frames, a.min_frames, a.max_depth,
                             a.old_root, a.new_root, a.open_images)
            recs.append(r)
            if r["errors"]:
                bad.append(p)
        invalid_scenes[src] = bad
        clean[src] = [p for p in sources[src] if p not in set(bad)]
        rates = [float(v) for r in recs for v in r.get("valid_depth_rates", [])]
        opaque_checked = sum(int((r.get("opaque_mask") or {}).get("checked", 0)) for r in recs)
        opaque_found = sum(int((r.get("opaque_mask") or {}).get("found", 0)) for r in recs)
        opaque_rate = (float(opaque_found) / opaque_checked) if opaque_checked else None
        audit_sources[src] = {
            "scenes": len(sources[src]), "audited_scenes": len(recs),
            "audit_frames_per_scene": int(a.audit_frames),
            "invalid_scenes": len(bad), "invalid_examples": bad[:5],
            "valid_depth_rate_mean": float(np.mean(rates)) if rates else None,
            "valid_depth_rate_median": float(np.median(rates)) if rates else None,
            "sampled_depth_pixels": int(len(rates)),
            "opaque_mask_frames_checked": opaque_checked, "opaque_mask_files_found": opaque_found,
            "opaque_mask_hit_rate": opaque_rate,
            "opaque_mask_note": "0.98 增强仅对已找到的可靠不透明掩码启用；未命中不计作已启用" if opaque_found == 0 else "仅命中帧的子集启用 0.98，其余 N 有效表面沿用 0.90",
            "warnings": [],
        }
        if opaque_found == 0:
            warnings.append(f"{src} 抽样未找到可靠不透明掩码；0.98 增强未启用（N 其余有效表面仍为 0.90）")
        if bad and not a.drop_invalid:
            blockers.append(f"{src} 有 {len(bad)} 个场景审计失败；示例={bad[:3]}")
        if src in DEPTH_SOURCES and rates and max(rates) <= 0.0:
            blockers.append(f"{src} 抽样 depth 有效率全为 0")
        if src in DEPTH_SOURCES and not rates:
            blockers.append(f"{src} 无可用 depth 抽样（缺 depth_path 或路径错误）")
        if src != "dl3dv" and not clean[src]:
            blockers.append(f"{src} 审计后无可用训练场景")

    wild_categories: dict[str, list[str]] = defaultdict(list)
    for p in clean["wildrgbd"]:
        try:
            cat = _scene_category(p, json.loads(Path(p).read_text(encoding="utf-8")))
        except Exception:
            cat = None
        if not cat:
            blockers.append(f"WildRGB-D 场景缺类别: {p}")
            continue
        wild_categories[cat].append(p)
    wild_categories = {k: sorted(v) for k, v in sorted(wild_categories.items())}
    actual_cats = sorted(wild_categories)
    if a.expect_wild_categories > 0 and len(actual_cats) < a.expect_wild_categories:
        blockers.append(f"WildRGB-D 类别不足: 实际 {len(actual_cats)} / 目标 {a.expect_wild_categories}; actual={actual_cats}")

    official_info: dict[str, Any] = {"raw_root": a.wild_raw_root, "checked_categories": 0,
                                     "train_in_official_val": [], "val_not_in_official_val": [],
                                     "missing_split_files": []}
    if a.wild_raw_root:
        for cat in actual_cats:
            ov, err = _official_val_names(a.wild_raw_root, cat)
            if err:
                official_info["missing_split_files"].append({"category": cat, "error": err})
                continue
            official_info["checked_categories"] += 1
            for p in wild_categories[cat]:
                sname = Path(p).parent.name
                if sname in ov or f"scenes/{sname}" in ov or f"wildrgbd__{cat}__{sname}" in ov:
                    official_info["train_in_official_val"].append(p)
            for key in ("wildrgbd_original", "wildrgbd_expanded"):
                for p in validations.get(key, []):
                    if Path(p).parent.parent.name.lower() == cat:
                        sname = Path(p).parent.name
                        if sname not in ov and f"scenes/{sname}" not in ov and f"wildrgbd__{cat}__{sname}" not in ov:
                            official_info["val_not_in_official_val"].append(p)
    if a.require_official_split and not a.wild_raw_root:
        blockers.append("要求核对 WildRGB-D 官方划分，但未提供 --wild-raw-root")
    if official_info["train_in_official_val"]:
        blockers.append(f"WildRGB-D 训练场景落入官方 val {len(official_info['train_in_official_val'])} 个")
    if official_info["val_not_in_official_val"]:
        blockers.append(f"WildRGB-D val 场景不在官方 val {len(official_info['val_not_in_official_val'])} 个")
    if official_info["missing_split_files"]:
        msg = f"WildRGB-D 官方划分文件缺失 {len(official_info['missing_split_files'])} 个类别"
        (blockers if a.require_official_split else warnings).append(msg)

    status = "ok" if not blockers else "blocked"
    val_dir = out / "validation"
    val_written: dict[str, Any] = {}
    for key, rows in validations.items():
        if rows:
            vp = val_dir / f"{key}.txt"
            h = _write_list(vp, rows)
            val_written[key] = {"list": str(vp), "count": len(rows), "sha256": h,
                                "categories": dict(Counter(Path(p).parent.parent.name.lower() for p in rows))}
        else:
            val_written[key] = {"list": None, "count": 0, "sha256": None, "categories": {}}
    train_rows = [p for src in SOURCE_NAMES for p in clean[src]]
    train_list = out / "lists" / "train_a6.txt"
    train_sha = _write_list(train_list, train_rows)
    source_hashes = {src: hashlib.sha256("\n".join(clean[src]).encode("utf-8")).hexdigest()
                     for src in SOURCE_NAMES}
    manifest = {
        "format": "E6-2-A6-manifest-v1", "status": status,
        "blockers": blockers, "warnings": warnings,
        "target_weights": TARGET_WEIGHTS, "train_list": str(train_list),
        "train_list_sha256": train_sha, "train_rows": len(train_rows),
        "source_scene_counts": {s: len(clean[s]) for s in SOURCE_NAMES},
        "source_scene_lists": {s: clean[s] for s in SOURCE_NAMES},
        "source_list_sha256": source_hashes,
        "wildrgbd_categories": wild_categories,
        "wildrgbd_category_counts": {c: len(v) for c, v in wild_categories.items()},
        "wildrgbd_expected_categories": int(a.expect_wild_categories),
        "wildrgbd_actual_categories": len(actual_cats),
        "validations": val_written,
        "audit": {"sources": audit_sources,
                  "invalid_scenes_total": {s: len(v) for s, v in invalid_scenes.items()},
                  "ue_final_identities_filtered": ue_skipped_final,
                  "ue_train_identities": sorted(ue_train_ids),
                  "ue_val_identities": sorted(ue_val_ids),
                  "ue_identity_overlap": ue_id_overlap,
                  "train_val_path_overlap": overlap[:50],
                  "train_val_path_overlap_count": len(overlap),
                  "wildrgbd_official_split": official_info},
        "created_with": {"audit_frames": int(a.audit_frames), "min_frames": int(a.min_frames),
                         "max_depth": float(a.max_depth), "drop_invalid": bool(a.drop_invalid)},
    }
    mp = out / "a6_manifest.json"
    tmp = mp.with_name(mp.name + ".part")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, mp)
    (out / "a6_audit.json").write_text(json.dumps(manifest["audit"], ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8", newline="\n")
    log(f"📝 [A6 data] manifest={mp} status={status} train_rows={len(train_rows)} sha256={train_sha[:12]}")
    for s in SOURCE_NAMES:
        log(f"   {s:12s} scenes={len(clean[s]):5d} invalid={len(invalid_scenes[s])}")
    log(f"   WildRGB-D categories: {len(actual_cats)} / target {a.expect_wild_categories or 'actual'}")
    for b in blockers:
        log(f"❌ BLOCKER: {b}")
    for w in warnings:
        log(f"⚠️  WARNING: {w}")
    return 0 if (not blockers or a.allow_blockers) else 1


if __name__ == "__main__":
    raise SystemExit(main())