#!/usr/bin/env python3
"""只输出 SH1 候选决策。复核自 5K 起每个连续 5K 的同窗原始 summary 和人工盲评。"""
import argparse
import json
import importlib
import math
import numpy as np
from a6_step_sampler import DEFAULT_WEIGHTS
from a7_audit import HEALTH,digest
from a7_evidence import VERSION
import os
from pathlib import Path

from a7_model import ACTIVATION, A2_DIGESTS, require, sha
from a7_probe import write

A5 = "5a3e35367966e3b62f3f49c575dfda29802621c52592a4a7b651b00ac18b6abc"
COUNTS = dict(hypersim=75, dl3dv=24, hisilicon=34, scannetpp=100, wildrgbd_original=30, ue=9)
SCORES = dict(hypersim="heldout", dl3dv="heldout", hisilicon="self")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def point(doc):
    require(doc["format"] == "E6-2-A7-eval-v1" and doc["strict"] and doc["status"] == "ok"
            and not doc["issues"] and doc["split"] == "dev" and doc["reference_label"] == "A5"
            and doc["ckpts"]["A5"]["sha256"] == A5 and not doc["metrics_weighted"]
            and doc["background"] == "white", "缺严格同窗 A5-60K 开发证据")
    version = doc["versions"]["A7"]
    require(version["phase"] == "SH0" and version["activation"] == ACTIVATION, "需要 SH0")
    signature = [version["run"], doc["manifest_sha256"], doc["hs_mask_index_sha256"],
                 doc["ue_windows_sha256"], doc["cfg_sha256"], doc["lpips"]["state_sha256"],
                 doc["quantization"]]
    require(all(signature), "同窗绑定不全")
    domains = doc["domains"]
    for d, count in COUNTS.items():
        result = domains[d]
        acc = result["accounting"]
        require(result["status"] == "ok" and result["scope"] == "full" and not result["validation_issues"]
                and not result["missing_required_metrics"] and acc["planned"] == acc["n_common_paired"] == count,
                f"{d} 缺完整配对")
    require(all(doc["heldout82_768"]["paired"]["A7-A5"][metric]["n"] == 34
                for metric in ("heldout_psnr","heldout_lpips")), "海思 8+2 缺失")
    return version["step"], signature


RULE = "A7-sh0-v4"
prep = importlib.import_module("164_prepare_a7_data")
THRESHOLDS = dict(psnr=.10,lpips=.005,mae_factor=1.05,coverage=.01,
                  saturation=.95,ed_min=.5,ed_drop=.05,clipping=.25)
ACTIONS = dict(INSUFFICIENT_EVIDENCE="补测缺项并重新生成同窗证据",
               ROLLBACK="停止并复核安全档",STALLED_LOW_QUALITY="检查 DC、学习率、数据和几何",
               CONTINUE_SH0="继续 SH0，最多 5K", READY_FOR_SH1="可人工选择解锁")
PLATEAU = {(d,p+"_"+m): (.1 if m=="psnr" else .005)
           for d,p in SCORES.items() for m in ("psnr","lpips")}
GEO = {("hypersim",r+"_"+m):tol for r in ("wall","floor")
       for m,tol in (("mae_m","relative"),("coverage_0.9",-.01),("off_plane_frac",0),("large_frac",0))}
GEO.update({("ue","coverage_0.9"):-.01,("ue","F_mean"):0,("ue","gap_rate"):0})
GEO.update({("hisilicon",k+"_alpha_alpha_lt_"+t):0 for k in ("input","midpoint") for t in ("0.90","0.99")})
TREND = {("ue","common_mae"),("dl3dv","cons_absrel"),("hypersim","tgt_floater"),
         ("hypersim","vis_large_radius_contrib_frac"),("hypersim","vis_front_contrib_frac")}
TREND.update(("hisilicon",k+"_"+m) for k in ("input","midpoint")
             for m in ("front_contrib_frac","large_radius_contrib_frac"))
REAL = {("hisilicon","heldout_psnr"),("hisilicon","heldout_lpips")}
METRICS = sorted(set(PLATEAU)|set(GEO)|TREND|REAL)


def units(doc, label):
    result = {}
    for domain, metric in METRICS:
        groups = {}
        for key,item in sorted(doc["units"][domain].items()):
            if domain=="hypersim" and metric.startswith(("wall_","floor_")):
                region = doc["regions"]["rows"][key][metric.split("_")[0]]
                if not region["pixels"]:
                    require(metric not in item["scores"][label], "HS exemption filled "+key)
                    continue
            unit = item["window"]["identity"] if domain=="ue" else key
            val = item["scores"][label][metric]
            require(math.isfinite(val),f"{domain}/{key}/{metric}")
            groups.setdefault(unit,[]).append(val)
        require(len(groups)==3 if domain=="ue" else bool(groups),domain+" empty denominator")
        values = {k:float(np.mean(v)) for k,v in groups.items()}
        stated = (doc["heldout82_768"]["labels"][label] if (domain,metric) in REAL
                  else doc["domains"][domain]["labels"][label])
        if metric in stated or (domain,metric) not in TREND:
            require(abs(float(np.mean(list(values.values())))-stated[metric])<1e-6,
                    f"{domain}/{metric} summary mismatch")
        result[domain,metric] = values
    return result


def mean(scores,key):
    return float(np.mean(list(scores[key].values())))


def paired(a,b):
    out = {}
    rng = np.random.default_rng(777)
    for key in METRICS:
        require(a[key].keys()==b[key].keys(), str(key)+" keys")
        ids = sorted(a[key])
        v = np.array([b[key][i]-a[key][i] for i in ids])
        better = v if key[1].endswith(("psnr","coverage_0.9")) else -v
        ci = np.percentile(rng.choice(v,(2000,len(v))).mean(1),[2.5,97.5])
        out["/".join(key)] = dict(n=len(v),delta=float(v.mean()),ci95=ci.tolist(),
            wins=int((better>0).sum()),ties=int((better==0).sum()),losses=int((better<0).sum()),
            worst=[ids[j] for j in better.argsort()[:3]])
    return out


def violations(base,cur,history=False):
    issues = []
    for key in sorted(set(GEO)|REAL|set(PLATEAU)):
        ref, val = mean(base,key),mean(cur,key)
        if key in GEO:
            tol = GEO[key]
            bad = (val > ref*1.05+1e-12 if tol=="relative" else
                   val < ref+tol-1e-12 if tol<0 else val>ref+1e-12)
        elif key[1].endswith("lpips"):
            bad = val>ref+.01+1e-12
        else:
            bad = val<ref-(0 if key==("hisilicon","self_psnr") and not history else .1)-1e-12
        if bad:
            issues.append("/".join(key))
    return issues


def health(version):
    stats = version["health"]
    require(set(stats)==set(DEFAULT_WEIGHTS),"missing source logs")
    bad, averages = [], {}
    for src,w in DEFAULT_WEIGHTS.items():
        s = stats[src]
        n = s["samples"]
        require(n==round(40000*w) and all(math.isfinite(x) for x in s.values()),src+" missing/nonfinite logs")
        v = {k:s[k]/n for k in (*HEALTH,"dc_grad","dc_delta","lr")}
        averages[src] = v
        lr = version["joint_lr"]
        if (min(s["min_dc_grad"],s["min_dc_delta"],s["min_lr"])<=0 or s["lr_errors"]
                or (version["step"]>5000 and max(abs(s[k]-lr) for k in ("max_lr","min_lr"))>1e-12)
                or v["dc_saturated"]>=.95 or v["sh1_saturated"]!=0 or not 0<v["opacity_mean"]<1
                or max(v["rgb_over"],v["rgb_under"])>.25):
            bad.append(src+" DC/LR/opacity/clipping")
        if src!="dl3dv":
            require(v["n_target_valid"]>0 and v["n_input_valid"]>0,src+" empty GT")
            v["support"] = v["n_ed_supported"]/v["n_target_valid"]
            if not .5<=v["support"]<=1:
                bad.append(src+" ED support")
    return bad, averages


def validate_units(d):
    v = d["versions"]["A7"]
    regions = d["regions"]
    require(d["protocol"]==VERSION and regions["version"]==VERSION and regions["approval"]
            and regions["index"]==d["hs_mask_index_sha256"] and v["calibrated"]
            and v["manifest"]==d["manifest_sha256"] and d["roi"] and "blind_key.json" in d["blind"],
            "protocol/approval/blind evidence")
    require(set(regions["rows"])==set(d["units"]["hypersim"]), "HS scene mismatch")
    rows = list(regions["rows"].values())
    counts = {k:sum(r[k]["pixels"]>0 for r in rows) for k in ("wall","floor")}
    counts["both"] = sum(r["wall"]["pixels"]>0 and r["floor"]["pixels"]>0 for r in rows)
    require(counts==regions["counts"] and min(counts.values())>0, "HS denominator mismatch")
    require(set(d["units"]["hisilicon"])=={str(i) for i in range(1,35)}, "海思 case ID")
    scan = d["domains"]["scannetpp"]
    plan = scan["plan"]
    diagnostic = plan.get("diagnostic_only")
    poses = plan.get("pose_review",{})
    require(d["data_policy"] in (prep.POLICY,prep.AVAILABLE), "missing A7 data policy")
    if diagnostic:
        require(d["data_policy"]==prep.AVAILABLE and d["scan_diagnostic"]==[diagnostic]
                and set(poses)=={diagnostic} and poses[diagnostic].get("review_required"),
                "unapproved scan diagnostic")
        clean = scan["clean_49"]["paired"]["A7-A5"]
        require(clean["n_common"]==clean["n_ref"]==clean["n_cur"]==98 and
                all(info["n"]==98 for info in clean.values() if isinstance(info,dict)),
                "incomplete clean 49x2")
        units = d["units"]["scannetpp"]
        scenes = {key.rsplit(":",1)[0] for key in units}
        require(len(scenes)==50 and diagnostic in scenes and
                all(units[p+":"+wk]["window"]["window_kind"]==wk for p in scenes for wk in ("short","long")),
                "scan short/long pairing")
    else:
        require(not poses and not d["scan_diagnostic"],"unresolved pose")
    for dom,n in COUNTS.items():
        rows = d["units"][dom]
        require(len(rows)==n,dom+" pair count")
        for key,item in rows.items():
            w = item["window"]
            require(w["camera"] and len(w["input_indices"])==len(set(w["input_indices"]))==10 and set(item["scores"])=={"A5","A7"},
                    f"{dom}/{key} input")
            if dom=="hisilicon":
                require(len(w["context"])==8 and len(w["novel"])==2 and len(set(w["context"]+w["novel"]))==10
                        and set(w["context"]+w["novel"])==set(w["input_indices"])==set(w["target_indices"])
                        and all(s["n_inputs"]==s["target_view_count"]==10 and s["n_midpoints"]==9
                                for s in item["scores"].values())
                        and w["roi"]==d["roi"],"8+2/ROI/midpoint")
            if dom in ("hypersim","dl3dv"):
                require(len(w["target_indices"])==len(set(w["target_indices"]))==10 and
                        set(w["target_indices"]).isdisjoint(w["input_indices"]),"heldout leakage "+key)
            if dom=="hypersim":
                require(regions["rows"][key]["targets"]==w["target_indices"],"HS window mismatch")
    return digest([{dom:{k:u["window"] for k,u in rows.items()} for dom,rows in d["units"].items()},
                   regions,d["roi"],v["calibrated"],d["data_policy"],d["scan_diagnostic"]])


def review_ok(record,doc,ref):
    require(record["sha256"]==doc["ckpts"]["A7"]["sha256"] and record["reviewer"].strip()
            and record["note"].strip() and record["blind"]==digest(doc["blind"])
            and record["reference"]==ref, "review binding")
    fields = ("frame","face","hand","watch","case11","case16")
    require(all(record[k] in ("better","same","worse") for k in fields),"review labels")
    return (all(record[k]!="worse" for k in fields) and record["no_flicker"] is True
            and record["no_new_floaters"] is True)


def outcome(status, reasons, **details):
    action = ACTIONS[status]
    if status=="CONTINUE_SH0" and details.get("step")==40000:
        action = "40K 停止复盘"
    return dict(rule=RULE,status=status,reasons=reasons,action=action,thresholds=THRESHOLDS,**details)


def _decide(docs, review):
    require(3<=len(docs)<=8,"need history from 5K and at least three checkpoints")
    points = [point(d) for d in docs]
    last, signature = points[-1]
    require(points==[(5000*(i+1),signature) for i in range(len(docs))],"nonconsecutive/mixed history")
    require(len({validate_units(d) for d in docs})==1,"frame/ROI/denominator drift")
    ids = [d["ckpts"]["A7"]["sha256"] for d in docs]
    require(len(set(ids))==len(ids),"repeated checkpoint")
    for i,d in enumerate(docs):
        require(d["versions"]["A7"]["parents"]=={str(points[j][0]):ids[j] for j in range(i)},
                "broken parent chain")
    scores = [units(d,"A7") for d in docs]
    refs = [units(d,"A5") for d in docs]
    health_rows = [health(d["versions"]["A7"]) for d in docs]
    safe = None
    judgments = []
    for i,d in enumerate(docs):
        approved = review_ok(review["reviews"][ids[i]],d,ids[safe] if safe is not None else A5)
        problems = violations(refs[i],scores[i])
        if safe is not None:
            problems += violations(scores[safe],scores[i],True)
        judgments.append((approved,problems))
        if i<len(docs)-1 and approved and not problems and not health_rows[i][0]:
            def rank(j):
                return (mean(scores[j],("hisilicon","self_psnr")),
                        -mean(scores[j],("hisilicon","self_lpips")),-j)
            if safe is None or rank(i)>rank(safe):
                safe=i
    indices = [-3,-2,-1]
    changes = [paired(scores[i],scores[j]) for i,j in ((-3,-2),(-2,-1),(-3,-1))]
    rollback, moving = [], []
    for key in METRICS:
        name = "/".join(key)
        a,b,c = [r[name]["delta"] for r in changes]
        if key in PLATEAU:
            threshold = PLATEAU[key]-1e-12
            if max(abs(a),abs(b),abs(c))>=threshold:
                moving.append(name)
            sign = -1 if key[1].endswith("psnr") else 1
            if sign*c>=threshold and (a*b>0 or min(sign*a,sign*b)>=0):
                rollback.append(name+" cumulative")
        elif key in GEO and safe is None:
            sign = -1 if key[1].endswith("coverage_0.9") else 1
            if sign*a>0 and sign*b>0 and name in violations(scores[-3],scores[-1],True):
                rollback.append(name+" geometry decline without safe history")
        elif key in TREND and a>0 and b>0 and changes[-1][name]["ci95"][0]>0:
            rollback.append(name+" continuous deterioration")
    approved, problems = judgments[-1]
    if not approved:
        rollback.append("portrait/flicker")
    if safe is not None:
        rollback.extend(problems)
    abnormal = [str(points[i][0])+" "+v for i in indices for v in health_rows[i][0]]
    for src,v in health_rows[-1][1].items():
        if src!="dl3dv" and v["support"]<health_rows[-3][1][src]["support"]-.05:
            rollback.append(src+" ED support loss")
    if rollback:
        status = "ROLLBACK"
    elif abnormal or (not moving and problems):
        status = "STALLED_LOW_QUALITY"
    elif moving:
        status = "CONTINUE_SH0"
    else:
        status = "READY_FOR_SH1"
    ref = None if safe is None else dict(step=points[safe][0],sha256=ids[safe],reason="safe / self PSNR / LPIPS / earliest")
    return outcome(status,sorted(set(rollback+abnormal+moving+problems)),step=last,sha256=ids[-1],
                  data_policy=docs[-1]["data_policy"],scan_diagnostic=docs[-1]["scan_diagnostic"],
                  rollback=ref,changes=changes,health=[list(h) for h in health_rows[-3:]],
                  baseline=[paired(refs[i],scores[i]) for i in indices],
                  safe_pair=paired(scores[safe],scores[-1]) if safe is not None else None,
                  values=[{"/".join(k):mean(scores[i],k) for k in METRICS} for i in indices])


def decide(docs,review):
    try:
        return _decide(docs,review)
    except (ValueError,TypeError,IndexError,KeyError,AttributeError,ArithmeticError) as exc:
        return outcome("INSUFFICIENT_EVIDENCE",[str(exc)])


def merge_hisi(doc, local):
    # GPU 集群五域与本地实拍只允许以同一个评测断点和同一口径合并。
    require(set(local["domains"]) == {"hisilicon"} and "hisilicon" not in doc["domains"]
            and list(doc["ckpts"]) == list(local["ckpts"]) == ["A5","A7"]
            and all(local["ckpts"][k]["sha256"] == doc["ckpts"][k]["sha256"] for k in doc["ckpts"]),
            "本地实拍与开发档不配对")
    for key in ("format","strict","status","issues","split","reference_label","metrics_weighted",
                "background","quantization","cfg_sha256","versions","lpips","manifest_sha256","data_policy","scan_diagnostic"):
        require(local[key] == doc[key], "实拍评测不匹配 "+key)
    return dict(doc, units={**doc["units"],**local["units"]},blind=local["blind"],roi=local["roi"],
                domains={**doc["domains"], **local["domains"]}, heldout82_768=local["heldout82_768"])


def check_wild46(doc, manifest):
    domain = "wildrgbd_expanded"
    result = doc["domains"][domain]
    acc = result["accounting"]
    rows = doc["units"][domain]
    fixed = manifest["wild46"]["windows"]
    require(result["status"]==acc["status"]=="ok" and result["scope"]=="full"
            and not result["validation_issues"] and not result["missing_required_metrics"]
            and acc["planned"]==acc["n_common_paired"]==len(rows)==430 and rows.keys()==fixed.keys()
            and set(doc["units"]["wildrgbd_original"])==set(manifest["validations"]["wildrgbd_original"]),
            "Wild46 missing evaluation")
    for path, pair in rows.items():
        w = pair["window"]
        require(w["camera"]==fixed[path]["camera"] and w["input_indices"]==fixed[path]["indices"]
                and w["input_hash"] and set(pair["scores"])=={"A5","A7"}
                and all(v["n_valid_cells"]>0 for v in pair["scores"].values()), "Wild46 pairing "+path)


def bind_archive(doc):
    """The cluster's full checkpoint, not a user-supplied log aggregate, owns these fields."""
    import torch
    from a7_state import check_integrity
    if doc["data_policy"]==prep.AVAILABLE:
        manifest = read(doc["manifest"])
        require(sha(doc["manifest"])==doc["manifest_sha256"] and prep.available_policy(manifest)
                and manifest["scan_diagnostic"]==doc["scan_diagnostic"], "available manifest mismatch")
        if "wild46" in manifest:
            check_wild46(doc, manifest)
    ref = doc["ckpts"]["A7"]
    path = Path(ref["path"])
    require(sha(path)==ref["sha256"], "training checkpoint SHA mismatch")
    require(sha(doc["ckpts"]["A5"]["path"])==doc["ckpts"]["A5"]["sha256"]==A5,
            "A5 archive changed")
    ck = torch.load(path,map_location="cpu",mmap=True,weights_only=True)
    check_integrity(ck)
    v = doc["versions"]["A7"]
    require(digest([ck["config"],ck["calibration"]])==v["run"],"training identity mismatch")
    require(not ck["preflight"] and ck["phase"]=="SH0" and ck["step"]==v["step"]
            and ck["parents"]==v["parents"] and ck["health"]==v["health"]
            and ck["config"]["manifest"]==doc["manifest_sha256"]
            and ck["config"]["recipe"]["a7.joint_dc_lr"]==v["joint_lr"]
            and ck["calibration"]["sha256"]==v["calibrated"],"archive/log mismatch")
    lock = ck["calibration"]
    require(sha(lock["report"])==lock["sha256"] and sha(lock["initial"])==lock["checkpoint"]
            and read(lock["report"])["locked"]==lock["weights"],"calibration/1K mismatch")


def rebuild(path, doc):
    # Recreate every per-scene value from the evaluator's files before using
    # the aggregates. Only the dev side reopens camera JSONs on the cluster.
    import a7_evidence as evidence
    ev = importlib.import_module("160_eval_a6")
    replay = dict(ckpts=doc["ckpts"], domains=doc["domains"])
    policy = doc.get("regions")
    if "hypersim" in replay["domains"] and doc["data_policy"]==prep.AVAILABLE:
        audit = read(path.parent/"region_mask_audit.json")
        require(ev.available_hs(audit["scenes"]) and
                dict(evidence.hs_contract(audit,doc["hs_mask_index_sha256"]),approval=policy["approval"])==policy,
                "HS support changed")
    if "hisilicon" in replay["domains"]:
        issues = ev._blind_key_issues(path.parent/"visuals"/"blind_key.json",list(doc["ckpts"]))
        require(not issues, f"盲评文件不完整 {issues}")
    evidence.paired_rows(path.parent,replay,ev,policy,doc["roi"])
    for k in ("units","raw_files","blind"):
        require(replay.get(k)==doc.get(k), "summary differs from raw "+k)


def bind_files(path):
    doc = read(path)
    require(doc["raw_files"], "missing raw evidence")
    rebuild(path,doc)
    for name,checksum in doc["raw_files"].items():
        require(sha(path.parent/name)==checksum, "raw evidence changed "+name)
    if "hisilicon" in doc["domains"]:
        require(len(doc["blind"])>1,"missing blind images")
        for name,checksum in doc["blind"].items():
            require(sha(path.parent/"visuals"/name)==checksum, "blind file changed "+name)


def evaluate(paths, review, local, root, a2=None):
    require(len(paths)>=3,"need at least three checkpoints")
    docs = [read(root/p) for p in paths]
    for doc in docs:
        bind_archive(doc)
    for p in [*paths,*local]:
        bind_files(root/p)
    if local:
        require(len(local)==len(docs), "缺少相同档位的海思文件")
        docs = [merge_hisi(d, read(root/p)) for d,p in zip(docs, local, strict=True)]
    result = decide(docs, read(root/review))
    if a2:
        bind_files(root/a2)
        base = read(root/a2)
        require(base["ckpts"]["A2"]["sha256"] in A2_DIGESTS and base["ckpts"]["A5"]["sha256"]==A5
                and base["strict"] and base["status"]=="ok" and base["reference_label"]=="A5"
                and all(base[k]==docs[0][k] for k in ("protocol","manifest_sha256","regions",
                        "ue_windows_sha256","cfg_sha256","quantization","background")), "A2 reference mismatch")
        trend = {}
        for dom,metric in sorted(GEO):
            if dom=="hisilicon":
                continue
            require({k:u["window"] for k,u in base["units"][dom].items()}==
                    {k:u["window"] for k,u in docs[0]["units"][dom].items()},"A2 window mismatch")
            trend[dom+"/"+metric] = [base["domains"][dom]["labels"]["A2"][metric]] + [
                d["domains"][dom]["labels"]["A7"][metric] for d in docs]
        result["a2_geometry"] = trend
    elif result.get("rollback") is None and result["status"]=="READY_FOR_SH1":
        result = outcome("INSUFFICIENT_EVIDENCE",["no safe history, supply --a2 geometry reference"])
    return dict(**result, summaries=paths, review=review, hisi=local,a2=a2,
                evidence=[sha(root/p) for p in [*paths,*local,review]+([a2] if a2 else [])])


def recheck(path):
    dec = read(path)
    require(dec["status"]=="READY_FOR_SH1" and dec["rule"]==RULE and dec == evaluate(dec["summaries"], dec["review"], dec["hisi"], Path(path).parent,dec["a2"]),
            "决策证据已变化")
    return dec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summaries", nargs="+", type=Path)
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--a2",type=Path,help="无安全历史时对照同窗 A5/A2 几何")
    p.add_argument("--hisi", nargs="+", type=Path, default=[], help="各档对应的独立海思 summary，顺序同开发档")
    a = p.parse_args()
    try:
        root = a.out.resolve().parent
        def rel(path):
            return os.path.relpath(path.resolve(), root)
        result = evaluate(list(map(rel, a.summaries)), rel(a.review), list(map(rel, a.hisi)), root,rel(a.a2) if a.a2 else None)
    except (KeyError, ValueError, TypeError, OSError, AttributeError,RuntimeError,EOFError) as exc:
        result = outcome("INSUFFICIENT_EVIDENCE",[str(exc)])
    write(a.out,result)
    lines = ["# "+result["status"],result["action"],*result["reasons"],"",
             "|域与指标|早|中|末|前段 Δ|后段 Δ|累计 Δ|累计 95% CI|","|---|---|---|---|---|---|---|---|"]
    if "changes" in result:
        for key in result["values"][0]:
            values = [r[key] for r in result["values"]]+[r[key]["delta"] for r in result["changes"]]
            lines.append("|"+key+"|"+"|".join(f"{x:.6g}" for x in values)+"|"+
                         str(result["changes"][-1][key]["ci95"])+"|")
    lines += ["","~~~json",json.dumps({k:result.get(k) for k in
              ("rule","data_policy","scan_diagnostic","rollback","thresholds","evidence","summaries","a2_geometry","health")},ensure_ascii=False,indent=2),"~~~"]
    a.out.with_suffix(".md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(result["status"],result["action"])
    if result["status"]=="INSUFFICIENT_EVIDENCE":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
