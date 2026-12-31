"""Versioned regional denominators and per-unit A7 evaluation evidence."""
import json
from pathlib import Path
from a7_model import require, sha
from a7_audit import digest

REGIONS = ("wall","floor")
VERSION = "A7-dev-v2"


def hs_contract(audit, index_hash):
    rows = {}
    for r in audit["scenes"]:
        key = r["scene"]
        ids = r["target_indices"]
        require(key not in rows and len(ids)==len(set(ids))==10, "HS scene or window")
        row = dict(targets=ids)
        for region in REGIONS:
            st = r[region]
            require(st["missing"]==st["invalid"]==0 and st["present"]==r["frames"]
                    and {x["frame"] for x in st["target_pixels"]}==set(ids), "missing HS mask "+key)
            count = st["target_valid_pixels"]
            reason = "valid" if count else {"empty_sequence":"missing_label",
                                            "no_fixed_label":"invisible"}.get(st["reason"])
            require(reason and bool(count)==st["complete"], "unresolved HS support "+key)
            row[region] = dict(pixels=count,reason=reason)
        rows[key] = row
    require(len(rows)==75, "HS full 75")
    counts = {k:sum(r[k]["pixels"]>0 for r in rows.values()) for k in REGIONS}
    counts["both"] = sum(all(r[k]["pixels"] for k in REGIONS) for r in rows.values())
    require(min(counts.values())>0, "empty HS region")
    return dict(version=VERSION,index=index_hash,rows=rows,counts=counts)


def install_hs(ev, policy):
    # Called on 165's private 160 module. A6 strict metrics remain unchanged.
    original = ev._missing_required
    coverage = ev._metric_coverage
    metrics = ev.REQUIRED_METRICS["hypersim"]

    def check(row, required):
        if required is not metrics:
            return original(row,required)
        unit = policy["rows"][row["unit_key"]]
        require(row["target_indices"]==unit["targets"],"HS target mismatch")
        keep = list(required)
        for reg in REGIONS:
            n = unit[reg]["pixels"]
            require(row[reg+"_pixels"]==n and (not n or row[reg+"_status"]=="ok"),"HS pixel denominator changed")
            if not n:
                require(row[reg+"_status"]=="no_valid_pixels","HS invalid exemption")
                keep = [m for m in keep if not m.startswith(reg+"_")]
        return original(row,keep)

    def cover(rows, required, planned, label, denominators=None):
        require(denominators is None, "conflicting A6/A7 denominator policies")
        result = coverage(rows,required,planned,label)
        if required is metrics:
            for m in required:
                reg = m.split("_")[0]
                if reg in REGIONS:
                    result[m] = coverage(rows,[m],policy["counts"][reg],label)[m]
        return result

    flatten = ev._flatten_hypersim
    def filtered(rec):
        row = flatten(rec)
        if row.get("source")=="hypersim":
            for reg in REGIONS:
                if row[reg+"_status"]=="no_valid_pixels":
                    for metric in metrics:
                        if metric.startswith(reg+"_"):
                            row[metric] = None
        return row
    ev._missing_required,ev._metric_coverage,ev._flatten_hypersim = check,cover,filtered


def paired_rows(out, report, ev, policy, roi):
    labels = list(report["ckpts"])
    pairs = {}
    for domain in report["domains"]:
        if domain not in ev.REQUIRED_METRICS and (domain!="wildrgbd_expanded"
                or report["domains"][domain]["status"]=="not_enabled"):
            continue
        per = {}
        for label in labels:
            if domain=="hisilicon":
                raw = json.loads((out/f"{label}_hisi.json").read_text())
                novel = {r["scene"]:r for r in raw["heldout82_768"]}
                require(len(novel)==len(raw["heldout82_768"])==len(raw["self704"]) and
                        set(novel)=={r["scene"] for r in raw["self704"]}, "海思留出重复或缺失")
                rows = []
                for row in raw["self704"]:
                    require(row["case_id"]==ev.parse_case_id(row["scene"]), "海思 case ID 与场景不符")
                    r = ev._hisi_flatten(row)
                    other = novel[r["scene"]]
                    r.update(other)
                    r["unit_key"] = str(row["case_id"])
                    for group, values in raw["predicted_ed_contributions"][r["unit_key"]].items():
                        for field in ("front_contrib_frac","large_radius_contrib_frac"):
                            r[group+"_"+field] = values[field]
                    rows.append(r)
            else:
                if domain=="ue" and label==labels[0]:
                    continue
                rows = [json.loads(x) for x in (out/"per_scene"/domain/(label+".jsonl")).read_text().splitlines()]
            for row in rows:
                require(row["labels"]==labels if domain=="ue" else row["label"]==label,
                        "原始评测模型标签错误 "+domain+"/"+label)
                key = row["scene_path"] if domain=="ue" else row["unit_key"]
                window = {k:row[k] for k in ("input_indices","target_indices","camera_signature",
                           "context","novel","identity","window_kind","window","camera") if k in row}
                if domain!="hisilicon":
                    window["camera"] = sha(row["scene_path"])
                    if domain=="wildrgbd_expanded":
                        require(key==row["scene_path"] and row["input_hash"], "Wild46 input identity")
                        window["input_hash"] = row["input_hash"]
                else:
                    window["roi"] = roi
                item = per.setdefault(key,dict(window=window,scores={}))
                require(item["window"]==window and label not in item["scores"],"unpaired window "+key)
                if domain=="ue":
                    for lab,side in ((labels[0],"ref"),(label,"cur")):
                        scores = row[side+"_scene"]
                        scores["common_mae"] = row["common_scene"][side+"_common_mae"]
                        item["scores"][lab] = scores
                else:
                    item["scores"][label] = {k:v for k,v in row.items() if isinstance(v,(float,int))}
        pairs[domain] = per
    report.update(protocol=VERSION,units=pairs,regions=policy,roi=roi)
    report["raw_files"] = {str(p.relative_to(out)):sha(p) for p in
                           [*(out/"per_scene").glob("*/*.jsonl"), *out.glob("*_hisi.json")]}
    if "hisilicon" in pairs:
        visuals = out/"visuals"
        report["blind"] = {str(p.relative_to(visuals)):sha(p) for p in visuals.rglob("*") if p.is_file()}
