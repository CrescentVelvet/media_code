#!/usr/bin/env python3
"""E6-2-A6 LONG Hisilicon 34-case evaluator with per-case JSONL output.

Reuses the frozen 160 evaluator functions and keeps the exact 160 metric/ROI
semantics while saving raw per-case rows for downstream paired analysis.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def _load_160():
    spec = importlib.util.spec_from_file_location("_a6_eval160_for_long", HERE / "160_eval_a6.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(8 * 1024 * 1024)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", action="append", default=[], required=True, help="LABEL=PATH; first is reference")
    ap.add_argument("--hisi-root", required=True)
    ap.add_argument("--hisi-cases", default="")
    ap.add_argument("--roi-json", default="")
    ap.add_argument("--save-visuals", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    a = ap.parse_args()

    t0 = time.time()
    E = _load_160()
    M145 = E.M145
    M144 = E.M144
    repo = Path(a.repo).resolve(strict=True)
    cfg_path = Path(a.cfg).resolve(strict=True)
    manifest_path = Path(a.manifest).resolve(strict=True)
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    ckpts: dict[str, Path] = {}
    for item in a.ckpt:
        if "=" not in item:
            raise SystemExit(f"❌ --ckpt 格式应为 LABEL=PATH: {item}")
        lab, p = item.split("=", 1)
        if lab in ckpts:
            raise SystemExit(f"❌ 重复标签: {lab}")
        ckpts[lab] = Path(p).expanduser().resolve(strict=True)
    labels = list(ckpts)
    ref_label = labels[0]

    M144._ensure_imports(repo)
    cfg = E._load_cfg(cfg_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Model = M144._model_class(repo)
    roi_map = E._load_roi_json(a.roi_json)

    all_by_label: dict[str, list[dict]] = {}
    case25_by_label: dict[str, object] = {}
    ckpt_meta: dict[str, dict] = {}
    failures: list[dict] = []
    raw_dir = out / "raw_rows"
    per_scene_dir = out / "per_scene" / "hisilicon"
    raw_dir.mkdir(parents=True, exist_ok=True)
    per_scene_dir.mkdir(parents=True, exist_ok=True)

    for lab in labels:
        print(f"🚀 [A6-LONG hisi] {lab} <- {ckpts[lab]}", flush=True)
        model, info = M145.load_ckpt_model(lab, ckpts[lab], cfg, Model, device)
        ckpt_meta[lab] = info
        try:
            res = E.evaluate_hisilicon_a6(
                model, lab, a.hisi_root, a.hisi_cases, cfg, device, roi_map,
                out / "visuals" if a.save_visuals else None,
            )
        except Exception as exc:
            msg = f"{type(exc).__name__}: {exc}"
            print(f"❌ [A6-LONG hisi] {lab} 失败: {msg}", file=sys.stderr, flush=True)
            failures.append({"label": lab, "scene": "*", "error": msg})
            if a.strict:
                raise
            res = {"rows": [], "case25": None}
        raw_rows = res.get("rows") or []
        with (raw_dir / f"{lab}.jsonl").open("w", encoding="utf-8") as f:
            for r in raw_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        rows = [E._hisi_flatten(r) for r in raw_rows]
        with (per_scene_dir / f"{lab}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        all_by_label[lab] = rows
        if res.get("case25") is not None:
            case25_by_label[lab] = res["case25"]
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ids = sorted({int(r["case_id"]) for rows in all_by_label.values() for r in rows if r.get("case_id") is not None})
    cases = sorted({str(r["scene"]) for rows in all_by_label.values() for r in rows})
    requested = E._hisi_requested_ids(a.hisi_cases)
    scope = "full" if requested == set(range(1, 35)) else "subset"
    plan_issues = [] if scope == "full" else [f"hisilicon: diagnostic subset {len(requested)}/34 case，不是完整验收全集"]
    issues = E.validate_hisilicon_rows(all_by_label, labels, "")
    issues.extend(plan_issues)
    ok_keys = {
        lab: {str(r.get("case_id")) for r in all_by_label[lab]
              if r.get("case_id") is not None and not E._hisi_row_issues(r, lab)}
        for lab in labels
    }
    if a.save_visuals:
        issues.extend(E._blind_key_issues(out / "visuals" / "blind_key.json", labels))

    planned = 34
    labels_summary = {lab: E._mean_metrics(all_by_label[lab], E.HISI_METRICS) for lab in labels}
    norm = {lab: [{**r, "case_key": str(r.get("case_id"))} for r in all_by_label[lab]] for lab in labels}
    paired = E.paired_domain(
        norm,
        ["self_psnr", "self_lpips", "input_alpha_alpha_lt_0.90", "midpoint_alpha_alpha_lt_0.90"],
        ref_label,
        unit="case_key",
    )
    worst = {lab: E._worst3(all_by_label[lab], "self_psnr", lab) for lab in labels}
    acc = E._accounting(planned, ok_keys, failures, ref_label, labels, worst3_metrics=worst)
    cov = {lab: E._metric_coverage(all_by_label[lab], E.REQUIRED_METRICS["hisilicon"], planned, lab) for lab in labels}
    dom = {
        "status": acc["status"],
        "planned": planned,
        "accounting": acc,
        "n_cases": len(ids),
        "n_rows": len(all_by_label[labels[0]]),
        "scope": scope,
        "plan": {"expected": 34, "requested": sorted(requested)},
        "validation_issues": list(dict.fromkeys(issues)),
        "labels": labels_summary,
        "paired": paired,
        "case25": case25_by_label,
        "case11_16": {lab: [r for r in all_by_label[lab] if r.get("case_id") in (11, 16)] for lab in labels},
        "metric_coverage": cov,
        "missing_required_metrics": {
            lab: [m for m, c in cv.items() if not c["complete"]]
            for lab, cv in cov.items() if any(not c["complete"] for c in cv.values())
        },
    }
    all_issues = list(dict.fromkeys(issues + [
        f"hisilicon {lab}: 必要指标不完整/为 NaN/空分母: {miss}"
        for lab, miss in dom["missing_required_metrics"].items()
    ]))
    summary = {
        "format": "E6-2-A6-eval-run-v3",
        "status": "ok" if not all_issues else ("blocked" if a.strict else "partial"),
        "metrics_weighted": False,
        "background": "white",
        "quantization": "uint8_round",
        "split": a.split,
        "reference_label": ref_label,
        "hs_mask_index_sha256": None,
        "ue_windows_sha256": None,
        "ckpts": ckpt_meta,
        "manifest": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "domains": {"hisilicon": dom},
        "issues": all_issues,
        "strict": bool(a.strict),
        "elapsed_s": time.time() - t0,
        "lpips": {"net": "alex", "version": "0.1",
                  "state_sha256": getattr(M145.scaled_lpips, "_model_sha256", None)},
    }
    _write_json(out / "run_config.json", {
        "format": summary["format"], "metrics_weighted": False, "background": "white",
        "quantization": "uint8_round", "ckpts": ckpt_meta, "manifest": summary["manifest"],
        "manifest_sha256": summary["manifest_sha256"], "split": a.split, "labels": labels,
    })
    _write_json(out / "summary.json", summary)
    _write_json(out / "paired.json", {"hisilicon": paired})
    E._write_summary(out / "summary.md", summary)
    if a.strict and all_issues:
        print("❌ [A6-LONG hisi] strict 门禁失败:", file=sys.stderr)
        for x in all_issues:
            print("   - " + x, file=sys.stderr)
        return 2
    print(f"🎉 [A6-LONG hisi] 完成 out={out} status={summary['status']} cases={len(ids)} labels={len(labels)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())