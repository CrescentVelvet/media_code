#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E6-2-A4 五源数据审计 / 清单构建（UE 身份隔离、脸区掩码、WildRGB-D 准入）。

训练只接受五源（UE / Hypersim / G-Objaverse / BlendedMVS / WildRGB-D）；
DL3DV 只进 manifest 的评测槽，训练计数必须为 0。 发现缺源/缺掩码/
WildRGB-D 不足 3 类/无 val/缺 DL3DV dev 时写 blockers 并以非零退出，绝不降级。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def _load_file(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


a4 = _load_file("_a4_core", HERE / "143_a4_geometry_core.py")
m144 = _load_file("_a4_144", HERE / "144_train_a4.py")

FINAL_LOWER = {x.lower() for x in a4.FINAL_TEST_IDENTITIES}
EXPECTED_SAMPLE_COUNTS = {
    "ue": 120000, "hypersim": 150000, "gobjaverse": 90000,
    "blendedmvs": 60000, "wildrgbd": 60000,
}


def log(*args: Any) -> None:
    print(*args, flush=True)


def _read_list(path: Path) -> list[Path]:
    """快速读列表：绝对路径不逐行 realpath（NFS 上 1 万行 resolve 会拖慢数分钟）。"""
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = Path(line)
        out.append(p if p.is_absolute() else Path(os.path.abspath(str(path.parent / p))))
    return out


def _write_list(path: Path, rows: list[Path]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text("\n".join(os.path.abspath(str(p)) for p in rows) + ("\n" if rows else ""), encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _sha256_list(path: Path) -> str:
    return a4.sha256_file(path) if path.is_file() else ""


def _norm_identity(s: Any) -> str:
    txt = str(s or "").strip().lower()
    txt = re.sub(r"[\s_\-]+", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt or "unknown"


def _identity_from_source_info(sjson: dict) -> tuple[str, str] | None:
    """UE 原始 info.json 的角色名最可靠：char_asset 或 character.char_path。"""
    src = str(sjson.get("source") or "").strip()
    if not src:
        return None
    info = Path(src) / "info.json"
    if not info.is_file():
        return None
    try:
        d = json.loads(info.read_text(encoding="utf-8"))
    except Exception:
        return None
    raw = d.get("char_asset") or d.get("character")
    src_tag = "info.json.char_asset"
    if isinstance(raw, dict):
        raw = raw.get("char_path") or raw.get("name")
        src_tag = "info.json.character.char_path"
    if not raw:
        return None
    nm = str(raw).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].strip()
    if nm.startswith("BP_"):
        nm = nm[3:]
    if nm.endswith(" MH"):
        nm = nm[:-3]
    if not nm:
        return None
    return _norm_identity(nm), src_tag


def infer_identity(scene_path: Path, sjson: dict, identity_map: dict | None) -> tuple[str, str]:
    """优先显式 identity/映射 → info.json 角色 → 已知最终身份 → scene_name fallback。"""
    keys = (str(scene_path), str(scene_path.resolve()), scene_path.name, scene_path.parent.name)
    if identity_map:
        for k in keys:
            if k in identity_map:
                return _norm_identity(identity_map[k]), "identity_map"
    for k in ("identity", "character", "role", "subject", "actor", "character_name"):
        v = sjson.get(k)
        if v:
            return _norm_identity(v), f"json.{k}"
    info_id = _identity_from_source_info(sjson)
    if info_id is not None:
        return info_id
    hay = " ".join([str(scene_path), str(sjson.get("scene_name", "")), str(sjson.get("source", ""))]).lower()
    for name in a4.FINAL_TEST_IDENTITIES:
        if re.search(r"(?<![a-z0-9])" + re.escape(name.lower()) + r"(?![a-z0-9])", hay):
            return _norm_identity(name), "matched_final_identity"
    name = str(sjson.get("scene_name") or scene_path.parent.name)
    return _norm_identity(name), "fallback_scene_name"


def infer_category(scene_path: Path, sjson: dict, root: Path | None) -> str:
    for k in ("category", "class", "object_class", "synset"):
        if sjson.get(k):
            return str(sjson[k]).strip().lower()
    if root is not None:
        try:
            rel = scene_path.resolve().relative_to(root.resolve())
            if len(rel.parts) >= 2:
                return rel.parts[0].lower()
        except Exception:
            pass
    # 23j 目录：.../<category>/<scene>/opencv_cameras.json
    if len(scene_path.parents) >= 3:
        return scene_path.parents[2].name.lower()
    return "unknown"


def _probe_depth(path: Path) -> tuple[bool, dict]:
    try:
        a = np.load(path, mmap_mode="r")
        if a.ndim == 3:
            a = a[..., 0]
        if a.ndim != 2 or a.size == 0:
            return False, {"shape": list(a.shape)}
        # 抽样正像素，避免把 mmap 全读进内存。
        flat = a.reshape(-1)
        step = max(1, flat.size // 4096)
        vals = np.asarray(flat[::step], dtype=np.float32)
        return bool(np.isfinite(vals).any() and (vals > 0).any()), {"shape": list(a.shape), "sample_positive": int((vals > 0).sum())}
    except Exception as exc:
        return False, {"error": f"{type(exc).__name__}: {exc}"}


def audit_scene(scene_path: Path, source: str, identity_map: dict | None = None,
                wildrgb_root: Path | None = None, audit_files: bool = True) -> dict[str, Any]:
    rec: dict[str, Any] = {"scene_path": os.path.abspath(str(scene_path)), "source": source, "ok": False, "reasons": []}
    if not scene_path.is_file():
        rec["reasons"].append("scene_json_missing")
        return rec
    try:
        sjson = json.loads(scene_path.read_text(encoding="utf-8"))
    except Exception as exc:
        rec["reasons"].append(f"scene_json_bad:{type(exc).__name__}")
        return rec
    frames = sjson.get("frames") or []
    rec["n_frames"] = len(frames)
    rec["scene_name"] = str(sjson.get("scene_name") or scene_path.parent.name)
    rec["frame_window_mode"] = str(sjson.get("frame_window_mode", "video"))
    if len(frames) < 2:
        rec["reasons"].append(f"too_few_frames({len(frames)})")
    scene_dir = scene_path.parent
    n_rgb = n_depth = n_depth_valid = n_face = n_face_nonempty = n_region = 0
    sample_depth_checks = []
    mask_dirs = (scene_dir / "face_masks", scene_dir / "face_masks" / "inner")
    reg_dirs = (scene_dir / "face_masks" / "regions", scene_dir / "face_regions")
    has_mask_dir = any(d.is_dir() for d in mask_dirs)
    has_reg_dir = any(d.is_dir() for d in reg_dirs)
    if source == "ue" and not audit_files:
        # 快速模式只做清单级快速计数；正式 strict 禁止 skip-file-audit，必须逐帧验文件。
        n_face = len(frames) if has_mask_dir else 0
        n_region = len(frames) if has_reg_dir else 0

    # 同一目录只 listdir 一次（NFS 上逐帧 stat 太慢）；文件是否齐全仍逐帧按文件名核对。
    dir_cache: dict[Path, set[str]] = {}

    def _names(d: Path) -> set[str]:
        d = Path(d)
        if d not in dir_cache:
            try:
                dir_cache[d] = set(os.listdir(d)) if d.is_dir() else set()
            except OSError:
                dir_cache[d] = set()
        return dir_cache[d]

    for i, fr in enumerate(frames):
        fp = fr.get("file_path")
        if fp:
            if not audit_files:
                n_rgb += 1
            else:
                p = Path(fp) if Path(fp).is_absolute() else scene_dir / fp
                if p.name in _names(p.parent):
                    n_rgb += 1
                else:
                    rec["reasons"].append(f"missing_rgb:{i}")
        dp = fr.get("depth_path") or ""
        if dp:
            if not audit_files:
                n_depth += 1
            else:
                p = Path(dp) if Path(dp).is_absolute() else scene_dir / dp
                if p.name in _names(p.parent):
                    n_depth += 1
                    if i in (0, len(frames) // 2, len(frames) - 1):
                        okd, info = _probe_depth(p)
                        sample_depth_checks.append({"frame": i, "ok": okd, **info})
                        n_depth_valid += int(okd)
                else:
                    rec["reasons"].append(f"missing_depth:{i}")
        if source == "ue" and audit_files:
            stem = Path(str(fr.get("file_path", ""))).stem
            explicit_mask = any(fr.get(k) for k in ("face_mask_path", "face_inner_mask_path"))
            mp = None
            if explicit_mask:
                mp = m144._mask_path_for(fr, scene_dir, sjson, i)
            elif has_mask_dir:
                for d in mask_dirs:
                    for ext in (".png", ".jpg", ".npy"):
                        if stem + ext in _names(d):
                            mp = d / (stem + ext)
                            break
                    if mp is not None:
                        break
                if mp is None:
                    mp = m144._mask_path_for(fr, scene_dir, sjson, i)
            if mp is not None:
                n_face += 1
                if i in (0, len(frames) // 2, len(frames) - 1):
                    try:
                        from PIL import Image
                        arr = np.asarray(Image.open(mp).convert("L"))
                        if arr.ndim == 2 and (arr > 0).any():
                            n_face_nonempty += 1
                            rec["face_mask_example"] = str(mp)
                    except Exception:
                        pass
            explicit_reg = any(fr.get(k) for k in ("face_regions_path", "regions_path"))
            rp = None
            if explicit_reg:
                rp = m144._region_path_for(fr, scene_dir, sjson, i)
            elif has_reg_dir:
                for d in reg_dirs:
                    for ext in (".npz", ".npy"):
                        if stem + ext in _names(d):
                            rp = d / (stem + ext)
                            break
                    if rp is not None:
                        break
                if rp is None:
                    rp = m144._region_path_for(fr, scene_dir, sjson, i)
            if rp is not None:
                n_region += 1
    rec.update({
        "identity": infer_identity(scene_path, sjson, identity_map)[0],
        "identity_source": infer_identity(scene_path, sjson, identity_map)[1],
        "category": infer_category(scene_path, sjson, wildrgb_root) if source in ("wildrgbd", "dl3dv") else None,
        "rgb_present": n_rgb, "depth_present": n_depth,
        "depth_sample": sample_depth_checks,
        "face_mask_present": n_face, "face_mask_nonempty_samples": n_face_nonempty,
        "face_mask_complete": bool(len(frames) > 0 and n_face == len(frames)),
        "region_present": n_region, "region_complete": bool(len(frames) > 0 and n_region == len(frames)),
        "fast_audit": bool(source == "ue" and not audit_files),
    })
    if len(frames) and n_rgb < len(frames):
        rec["reasons"].append(f"rgb_incomplete({n_rgb}/{len(frames)})")
    if source != "dl3dv":
        if n_depth == 0:
            rec["reasons"].append("no_depth")
        elif audit_files and not any(x.get("ok") for x in sample_depth_checks):
            rec["reasons"].append("depth_samples_no_valid")
    rec["ok"] = len(rec["reasons"]) == 0
    return rec


# ---------------------------------------------------------------------------
# 清单与审计
# ---------------------------------------------------------------------------


def _audit_rows(rows: list[Path], source: str, identity_map: dict | None = None,
                wildrgb_root: Path | None = None, audit_files: bool = True,
                limit: int = 0, audit_workers: int = 8) -> list[dict]:
    if limit > 0:
        rows = rows[:limit]
    n = len(rows)
    t0 = time.time()

    def _one(ip):
        i, p = ip
        rec = audit_scene(Path(os.path.abspath(str(p))), source, identity_map, wildrgb_root, audit_files)
        rec["list_index"] = i
        return rec

    if n == 0:
        return []
    if audit_workers > 1 and n > 1:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        out: list[dict | None] = [None] * n
        with ThreadPoolExecutor(max_workers=min(int(audit_workers), n)) as ex:
            futs = [ex.submit(_one, (i, p)) for i, p in enumerate(rows)]
            done = 0
            for fut in as_completed(futs):
                rec = fut.result()
                out[int(rec["list_index"])] = rec
                done += 1
                if done % 200 == 0 or done == n:
                    ok_n = sum(1 for x in out if x is not None and x["ok"])
                    log(f"  [{source}] {done}/{n} 通过 {ok_n}  {time.time()-t0:.1f}s")
        return [x for x in out if x is not None]
    out = []
    for i, p in enumerate(rows):
        rec = _one((i, p))
        out.append(rec)
        if (i + 1) % 200 == 0 or i + 1 == n:
            log(f"  [{source}] {i+1}/{n} 通过 {sum(x['ok'] for x in out)}  {time.time()-t0:.1f}s")
    return out


def _summarize_audit(rows: list[dict]) -> dict[str, Any]:
    n = len(rows)
    ok = sum(bool(r["ok"]) for r in rows)
    reas = Counter(x for r in rows for x in r.get("reasons", []))
    return {
        "scenes": n, "ok_scenes": ok, "failed_scenes": n - ok,
        "reason_counts": dict(reas),
        "frames": sum(int(r.get("n_frames", 0)) for r in rows),
        "rgb_present": sum(int(r.get("rgb_present", 0)) for r in rows),
        "depth_present": sum(int(r.get("depth_present", 0)) for r in rows),
        "depth_scene_with_valid_sample": sum(any(x.get("ok") for x in r.get("depth_sample", [])) for r in rows),
        "face_mask_present_frames": sum(int(r.get("face_mask_present", 0)) for r in rows),
        "face_mask_complete_scenes": sum(bool(r.get("face_mask_complete")) for r in rows),
        "region_complete_scenes": sum(bool(r.get("region_complete")) for r in rows),
        "unique_identities": len({r.get("identity") for r in rows}),
        "identity_sources": dict(Counter(r.get("identity_source", "?") for r in rows)),
        "categories": sorted({str(r.get("category")) for r in rows if r.get("category") not in (None, "", "unknown")}),
    }


def _original_dl3dv_id(scene_path: Path) -> str:
    try:
        s = json.loads(scene_path.read_text(encoding="utf-8"))
        name = str(s.get("scene_name") or s.get("scene") or scene_path.parent.name).lower()
    except Exception:
        name = scene_path.parent.name.lower()
    # 去掉分辨率/切片后缀，保留原始场景 ID；仅做保守去重。
    name = re.sub(r"(_+|-)(480|512|768|960|1024|1440|2k|4k)$", "", name)
    name = re.sub(r"(__|--).*$", "", name)
    return name


def prepare(args) -> int:
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.strict and (args.audit_limit or args.skip_file_audit):
        log("❌ 严格门禁止 --audit-limit / --skip-file-audit；必须完整审计全部场景和文件")
        return 1
    identity_map = {}
    if args.ue_identity_map:
        p = Path(args.ue_identity_map).resolve()
        if p.is_file():
            identity_map = json.loads(p.read_text(encoding="utf-8"))
        else:
            log(f"⚠️ UE identity map 不存在: {p}")
    start_files = {"ue": Path(args.ue_list) if args.ue_list else None,
                   "hypersim": Path(args.hypersim_train) if args.hypersim_train else None,
                   "gobjaverse": Path(args.gobjaverse_train) if args.gobjaverse_train else None,
                   "blendedmvs": Path(args.blendedmvs_train) if args.blendedmvs_train else None,
                   "wildrgbd": Path(args.wildrgbd_train) if args.wildrgbd_train else None}
    blockers: list[str] = []
    source_rows: dict[str, list[dict]] = {}
    source_lists: dict[str, list[Path]] = {}
    dropped_scenes: dict[str, list[str]] = {}
    list_hashes: dict[str, str] = {}
    for src, lp in start_files.items():
        if lp is None or not lp.is_file():
            blockers.append(f"缺 {src} 训练清单: {lp}")
            source_lists[src] = []
            source_rows[src] = []
            continue
        rows = _read_list(lp)
        source_lists[src] = rows
        list_hashes[f"{src}_train_src"] = _sha256_list(lp)
        log(f"🔍 审计 {src} train：{len(rows)} 场景")
        source_rows[src] = _audit_rows(rows, src, identity_map,
                                       wildrgb_root=Path(args.wildrgbd_root).resolve() if args.wildrgbd_root else None,
                                       audit_files=not args.skip_file_audit, limit=args.audit_limit,
                                       audit_workers=args.audit_workers)
        if args.strict and not args.audit_limit:
            bad = [r for r in source_rows[src] if not r.get("ok")]
            if bad:
                bad_set = {os.path.abspath(str(r["scene_path"])) for r in bad}
                source_lists[src] = [p for p in source_lists[src] if os.path.abspath(str(p)) not in bad_set]
                dropped_scenes[src] = sorted(bad_set)
                log(f"⚠️ strict: {src} 训练清单剔除 {len(bad)} 个审计失败场景")
    # UE 身份隔离：先锁 5 个最终测试身份，再 seed=777 抽 3 个开发身份，其余训练。
    ue_rows = source_rows.get("ue", [])
    by_identity: dict[str, list[Path]] = defaultdict(list)
    for r in ue_rows:
        if not r.get("ok"):
            continue
        by_identity[str(r.get("identity") or "unknown")].append(Path(r["scene_path"]))
    final_ids = sorted([i for i in by_identity if i in FINAL_LOWER])
    remaining = sorted([i for i in by_identity if i not in FINAL_LOWER])
    rng = np.random.default_rng(a4.TRAIN_SEED)
    if len(remaining) >= 3:
        dev_ids = sorted(rng.choice(remaining, size=3, replace=False).tolist())
    else:
        dev_ids = remaining[:]
    train_ids = sorted(set(remaining) - set(dev_ids))
    ue_splits = {
        "final_test": sorted(sum((by_identity[i] for i in final_ids), [])),
        "dev": sorted(sum((by_identity[i] for i in dev_ids), [])),
        "train": sorted(sum((by_identity[i] for i in train_ids), [])),
    }
    if len(final_ids) < 5:
        blockers.append(f"UE 最终测试身份不足 5: found={final_ids}")
    if len(dev_ids) < 3:
        blockers.append(f"UE 开发身份不足 3: found={dev_ids}")
    if not ue_splits["train"]:
        blockers.append("UE 训练身份为空")
    # UE 掩码完整性：不能只用 mask_path 空白/没有文件时“继续训练”。
    ue_ok_rows = [r for r in ue_rows if r.get("ok")]
    ue_mask_complete = sum(bool(r.get("face_mask_complete")) for r in ue_rows)
    ue_mask_any = sum(int(r.get("face_mask_present", 0)) for r in ue_rows)
    if not ue_rows or ue_mask_any == 0:
        blockers.append("UE 人脸掩码缺失：转换清单没有任何可用 face mask 文件（需要 face_mask_path/face_masks 目录）")
    elif ue_mask_complete < len(ue_rows):
        blockers.append(f"UE 人脸掩码不完整：完整场景 {ue_mask_complete}/{len(ue_rows)}，不能静默缺脸启动")
    if args.require_regions:
        ue_region_complete = sum(bool(r.get("region_complete")) for r in ue_rows)
        if ue_region_complete < len(ue_rows):
            blockers.append(f"UE 人脸子区（鼻/眼/嘴/轮廓）标注不完整: {ue_region_complete}/{len(ue_rows)}")
    for src in ("hypersim", "gobjaverse", "blendedmvs", "wildrgbd"):
        bad = [r for r in source_rows.get(src, []) if not r.get("ok")]
        if not source_rows.get(src):
            blockers.append(f"{src} 没有可审计场景")
        elif bad:
            # DL3DV/非严格抽样失败先记录；正式严格门要求每源有足够有效场景，具体抽样留给 preflight。
            if len(source_rows[src]) - len(bad) == 0:
                blockers.append(f"{src} 所有场景审计失败: {dict(Counter(x for r in bad for x in r.get('reasons', [])))}")
    # Hypersim val：12 个开发场景（严格门至少 12）。
    hs_val = _read_list(Path(args.hypersim_val).resolve()) if args.hypersim_val else []
    hs_val_audit = _audit_rows(hs_val, "hypersim", audit_files=not args.skip_file_audit, limit=args.audit_limit, audit_workers=args.audit_workers) if hs_val else []
    if args.strict and not args.audit_limit and hs_val_audit:
        ok_set = {os.path.abspath(str(r["scene_path"])) for r in hs_val_audit if r.get("ok")}
        dropped = sorted(os.path.abspath(str(p)) for p in hs_val if os.path.abspath(str(p)) not in ok_set)
        if dropped:
            dropped_scenes["hypersim_val"] = dropped
            hs_val = [p for p in hs_val if os.path.abspath(str(p)) in ok_set]
            log(f"⚠️ strict: hypersim_val 剔除 {len(dropped)} 个审计失败场景")
    if not hs_val:
        blockers.append("缺 Hypersim val 清单（开发基线/画质窗口）")
    elif len(hs_val) < 12:
        blockers.append(f"Hypersim val 场景不足 12: {len(hs_val)}")
    if hs_val and len([r for r in hs_val_audit if r["ok"]]) == 0:
        blockers.append("Hypersim val 无有效深度场景")
    # WildRGB-D：共享转换产物、至少 3 个类别、train/val 与类别均衡审计。
    wr_val = _read_list(Path(args.wildrgbd_val).resolve()) if args.wildrgbd_val else []
    wr_val_audit = _audit_rows(wr_val, "wildrgbd", wildrgb_root=Path(args.wildrgbd_root).resolve() if args.wildrgbd_root else None,
                               audit_files=not args.skip_file_audit, limit=args.audit_limit, audit_workers=args.audit_workers) if wr_val else []
    if args.strict and not args.audit_limit and wr_val_audit:
        ok_set = {os.path.abspath(str(r["scene_path"])) for r in wr_val_audit if r.get("ok")}
        dropped = sorted(os.path.abspath(str(p)) for p in wr_val if os.path.abspath(str(p)) not in ok_set)
        if dropped:
            dropped_scenes["wildrgbd_val"] = dropped
            wr_val = [p for p in wr_val if os.path.abspath(str(p)) in ok_set]
            log(f"⚠️ strict: wildrgbd_val 剔除 {len(dropped)} 个审计失败场景")
    wr_cats = sorted({str(r.get("category")) for r in source_rows.get("wildrgbd", []) if r.get("category") not in (None, "", "unknown")})
    if not wr_val:
        blockers.append("缺 WildRGB-D 官方 val 清单")
    if len(wr_cats) < 3:
        blockers.append(f"WildRGB-D 已验收类别不足 3: {wr_cats}")
    wr_train_set = {os.path.abspath(str(p)) for p in source_lists.get("wildrgbd", [])}
    wr_val_set = {os.path.abspath(str(p)) for p in wr_val}
    if wr_train_set & wr_val_set:
        blockers.append("WildRGB-D train/val 场景重叠")
    if args.wildrgbd_prep_done and not Path(args.wildrgbd_prep_done).is_file():
        blockers.append(f"WildRGB-D 缺 _PREP_DONE 标记: {args.wildrgbd_prep_done}")
    # DL3DV：只评测；dev/test 与 E6-5-1 最终测试按原始 ID 隔离。
    dl_dev = _read_list(Path(args.dl3dv_dev).resolve()) if args.dl3dv_dev else []
    dl_test = _read_list(Path(args.dl3dv_test).resolve()) if args.dl3dv_test else []
    dl_e651 = _read_list(Path(args.dl3dv_e651_test).resolve()) if args.dl3dv_e651_test else []
    dl_dev_ids = sorted({_original_dl3dv_id(p) for p in dl_dev})
    dl_test_ids = sorted({_original_dl3dv_id(p) for p in dl_test})
    dl_e651_ids = sorted({_original_dl3dv_id(p) for p in dl_e651})
    if dl_dev_ids and dl_test_ids and set(dl_dev_ids) & set(dl_test_ids):
        blockers.append(f"DL3DV dev/test 原始场景重叠: {sorted(set(dl_dev_ids)&set(dl_test_ids))[:5]}")
    if dl_dev_ids and dl_e651_ids and set(dl_dev_ids) & set(dl_e651_ids):
        blockers.append(f"DL3DV dev 与 E6-5-1 最终测试重叠: {sorted(set(dl_dev_ids)&set(dl_e651_ids))[:5]}")
    if args.strict and not dl_dev:
        blockers.append("严格门缺 DL3DV 24 开发场景清单（--dl3dv-dev）")
    elif args.strict and len(dl_dev) < 24:
        blockers.append(f"DL3DV dev 场景不足 24: {len(dl_dev)}")
    # 五源训练里绝不能混入 DL3DV。
    dl_train_count = 0
    for src, rows in source_lists.items():
        for p in rows:
            if "dl3dv" in str(p).lower() or "dl3dv" in str(src).lower():
                dl_train_count += 1
    if dl_train_count:
        blockers.append(f"训练清单出现 DL3DV 行: {dl_train_count}")
    # 写分源清单。
    lists_dir = out / "lists"
    lists_dir.mkdir(parents=True, exist_ok=True)
    write_paths = {
        "ue_train": ue_splits["train"], "ue_dev": ue_splits["dev"], "ue_final_test": ue_splits["final_test"],
        "hypersim_train": source_lists.get("hypersim", []), "hypersim_val": hs_val,
        "gobjaverse_train": source_lists.get("gobjaverse", []),
        "blendedmvs_train": source_lists.get("blendedmvs", []),
        "wildrgbd_train": source_lists.get("wildrgbd", []), "wildrgbd_val": wr_val,
        "dl3dv_dev": dl_dev, "dl3dv_test": dl_test,
    }
    paths_written = {}
    for name, rows in write_paths.items():
        p = lists_dir / f"{name}.txt"
        _write_list(p, rows)
        paths_written[name] = str(p.resolve())
        list_hashes[name] = _sha256_list(p)
    scene_meta = {}
    for src, rows in source_rows.items():
        for r in rows:
            scene_meta[os.path.abspath(str(r["scene_path"]))] = {
                "source": src, "identity": r.get("identity"), "identity_source": r.get("identity_source"),
                "category": r.get("category"), "scene_name": r.get("scene_name"),
            }
    final_test_set = {os.path.abspath(str(x)) for x in ue_splits["final_test"]}
    dev_set = {os.path.abspath(str(x)) for x in ue_splits["dev"]}
    for r in ue_rows:
        sp_abs = os.path.abspath(str(r["scene_path"]))
        scene_meta[sp_abs]["ue_split"] = (
            "final_test" if sp_abs in final_test_set
            else "dev" if sp_abs in dev_set
            else "train")
    manifest = {
        "format": "E6-2-A4-manifest-v1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "status": "ok" if not blockers else "blocked",
        "blockers": blockers,
        "sources": {
            "ue": {"train_list": paths_written["ue_train"], "dev_list": paths_written["ue_dev"],
                   "test_list": paths_written["ue_final_test"], "final_test_identities": final_ids,
                   "dev_identities": dev_ids, "train_identities": train_ids},
            "hypersim": {"train_list": paths_written["hypersim_train"], "val_list": paths_written["hypersim_val"]},
            "gobjaverse": {"train_list": paths_written["gobjaverse_train"]},
            "blendedmvs": {"train_list": paths_written["blendedmvs_train"]},
            "wildrgbd": {"train_list": paths_written["wildrgbd_train"], "val_list": paths_written["wildrgbd_val"],
                         "categories": wr_cats},
            "dl3dv": {"train_count": 0, "dev_list": paths_written["dl3dv_dev"],
                       "test_list": paths_written["dl3dv_test"], "dev_scene_ids": dl_dev_ids,
                       "test_scene_ids": dl_test_ids, "e651_test_scene_ids": dl_e651_ids},
        },
        "dl3dv_train_count": dl_train_count,
        "dropped_failed_scenes": dropped_scenes,
        "source_weights": a4.SOURCE_WEIGHTS,
        "source_slots_16": list(a4.SOURCE_SLOTS_16),
        "expected_sample_counts_60k": EXPECTED_SAMPLE_COUNTS,
        "scene_meta": scene_meta,
        "audit": {
            "sources": {src: _summarize_audit(source_rows.get(src, [])) for src in a4.SOURCES},
            "hypersim_val": _summarize_audit(hs_val_audit),
            "wildrgbd_val": _summarize_audit(wr_val_audit),
            "ue_face_mask_frames": ue_mask_any,
            "ue_face_mask_complete_scenes": ue_mask_complete,
            "ue_scenes": len(ue_rows),
            "ue_region_complete_scenes": sum(bool(r.get("region_complete")) for r in ue_rows),
            "wildrgbd_categories": wr_cats,
            "dl3dv_train_count": dl_train_count,
            "dl3dv_dev_scenes": len(dl_dev), "dl3dv_test_scenes": len(dl_test),
            "complete_audit": bool(not args.audit_limit and not args.skip_file_audit),
        },
        "list_sha256": list_hashes,
    }
    mp = out / "a4_manifest.json"
    tmp = mp.with_name(mp.name + ".part")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, mp)
    manifest["_sha256"] = a4.sha256_file(mp)
    a4.write_json(out / "data_audit.json", manifest["audit"])
    log(f"📝 manifest={mp} status={manifest['status']} blockers={len(blockers)}")
    for b in blockers:
        log(f"❌ BLOCKER: {b}")
    if args.strict and blockers:
        return 1
    return 0


def verify_manifest(args) -> int:
    mp = Path(args.verify_manifest).resolve()
    if not mp.is_file():
        log(f"❌ manifest 不存在: {mp}")
        return 1
    m = json.loads(mp.read_text(encoding="utf-8"))
    errs = []
    if m.get("format") != "E6-2-A4-manifest-v1":
        errs.append(f"format={m.get('format')}")
    if m.get("status") != "ok":
        errs.append(f"status={m.get('status')} blockers={m.get('blockers', [])[:6]}")
    if int(m.get("dl3dv_train_count", -1)) != 0:
        errs.append(f"dl3dv_train_count={m.get('dl3dv_train_count')}")
    for src in a4.SOURCES:
        ent = (m.get("sources") or {}).get(src, {})
        lp = ent.get("train_list")
        if not lp or not Path(lp).is_file():
            errs.append(f"{src} train_list 不存在: {lp}")
        elif not _read_list(Path(lp)):
            errs.append(f"{src} train_list 为空: {lp}")
        if src == "ue":
            if int((m.get("audit") or {}).get("ue_face_mask_frames", 0)) <= 0:
                errs.append("UE 无 face mask（audit.ue_face_mask_frames=0）")
            if int((m.get("audit") or {}).get("ue_face_mask_complete_scenes", 0)) < int((m.get("audit") or {}).get("ue_scenes", 1)):
                errs.append("UE 脸区掩码不完整")
            if args.strict and int((m.get("audit") or {}).get("ue_region_complete_scenes", 0)) < int((m.get("audit") or {}).get("ue_scenes", 1)):
                errs.append("UE 人脸子区（鼻/眼/嘴/轮廓）标注不完整")
            if args.strict and not bool((m.get("audit") or {}).get("complete_audit", False)):
                errs.append("manifest 来自不完整审计（audit_limit/skip_file_audit），strict 不接受")
            if not ent.get("test_list") or len(_read_list(Path(ent["test_list"]))) == 0:
                errs.append("UE 最终测试清单为空")
        if src == "wildrgbd":
            if not ent.get("val_list") or not Path(ent["val_list"]).is_file() or not _read_list(Path(ent["val_list"])):
                errs.append("WildRGB-D val 清单缺失/为空")
            if len(ent.get("categories") or []) < 3:
                errs.append(f"WildRGB-D 类别不足 3: {ent.get('categories')}")
    dl = (m.get("sources") or {}).get("dl3dv", {})
    if args.strict:
        if not dl.get("dev_list") or not Path(dl["dev_list"]).is_file() or not _read_list(Path(dl["dev_list"])):
            errs.append("DL3DV dev 清单缺失/为空")
        elif len(_read_list(Path(dl["dev_list"]))) < 24:
            errs.append(f"DL3DV dev 场景不足 24: {len(_read_list(Path(dl['dev_list'])))}")
        if not dl.get("test_list") or not Path(dl["test_list"]).is_file() or len(_read_list(Path(dl["test_list"]))) < 24:
            errs.append("DL3DV test 清单缺失/不足 24")
        if len(dl.get("e651_test_scene_ids") or []) < 24:
            errs.append(f"DL3DV E6-5-1 test ID 不足 24: {len(dl.get('e651_test_scene_ids') or [])}")
        ue = (m.get("sources") or {}).get("ue", {})
        sets = {}
        for k in ("train_list", "dev_list", "test_list"):
            lp = ue.get(k)
            sets[k] = {str(x) for x in _read_list(Path(lp))} if lp and Path(lp).is_file() else set()
        if sets["train_list"] & sets["dev_list"] or sets["train_list"] & sets["test_list"] or sets["dev_list"] & sets["test_list"]:
            errs.append("UE train/dev/final_test 场景重叠")
        ids_by = {}
        for k, key in (("train_list", "train_identities"), ("dev_list", "dev_identities"), ("test_list", "final_test_identities")):
            ids_by[k] = set(ue.get(key) or [])
        if ids_by["train_list"] & ids_by["dev_list"] or ids_by["train_list"] & ids_by["test_list"] or ids_by["dev_list"] & ids_by["test_list"]:
            errs.append("UE train/dev/final_test 身份重叠")
        dropped = {str(x) for arr in (m.get("dropped_failed_scenes") or {}).values() for x in arr}
        if dropped:
            for src in list(a4.SOURCES) + ["hypersim_val", "wildrgbd_val"]:
                ent = (m.get("sources") or {}).get(src, {})
                for lk in ("train_list", "val_list", "dev_list", "test_list"):
                    lp = ent.get(lk)
                    if lp and Path(lp).is_file():
                        hit = dropped & {str(x) for x in _read_list(Path(lp))}
                        if hit:
                            errs.append(f"{src}.{lk} 仍含审计失败场景 {len(hit)} 个")
    if errs:
        for e in errs:
            log(f"❌ manifest gate: {e}")
        return 1
    log(f"✅ manifest gate 通过: {mp}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="E6-2-A4 五源数据审计 / manifest 构建")
    ap.add_argument("--out", default="")
    ap.add_argument("--ue-list", default="")
    ap.add_argument("--ue-identity-map", default="")
    ap.add_argument("--hypersim-train", default="")
    ap.add_argument("--hypersim-val", default="")
    ap.add_argument("--gobjaverse-train", default="")
    ap.add_argument("--blendedmvs-train", default="")
    ap.add_argument("--wildrgbd-train", default="")
    ap.add_argument("--wildrgbd-val", default="")
    ap.add_argument("--wildrgbd-root", default="")
    ap.add_argument("--wildrgbd-prep-done", default="")
    ap.add_argument("--dl3dv-dev", default="")
    ap.add_argument("--dl3dv-test", default="")
    ap.add_argument("--dl3dv-e651-test", default="")
    ap.add_argument("--audit-limit", type=int, default=0)
    ap.add_argument("--audit-workers", type=int, default=8)
    ap.add_argument("--skip-file-audit", action="store_true")
    ap.add_argument("--require-regions", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--verify-manifest", default="", help="只校验已有 manifest 的门禁（提交前用）")
    a = ap.parse_args()
    if a.verify_manifest:
        return verify_manifest(a)
    if not a.out:
        raise SystemExit("❌ 构建 mode 需要 --out")
    return prepare(a)


if __name__ == "__main__":
    sys.exit(main())
