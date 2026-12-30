#!/usr/bin/env python3
"""只输出 SH1 候选决策。复核三个连续 5K 的同窗原始 summary 和人工盲评。"""
import argparse
import json
import math
import os
from pathlib import Path

from a7_model import ACTIVATION, require, sha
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


def value(doc, domain, label, metric):
    v = doc["domains"][domain]["labels"][label][metric]
    require(math.isfinite(v), f"{domain} {metric} 非有限")
    return v


def quality(doc):
    def pair(d, m):
        return [value(doc, d, label, m) for label in ("A5","A7")]
    for domain, group in SCORES.items():
        ref, cur = pair(domain, group+"_psnr")
        require(cur >= ref - (.1 if group == "heldout" else 0.), domain+" 低位停滞")
        ref, cur = pair(domain, group+"_lpips")
        require(cur <= ref + .01, domain+" LPIPS 退化")
    for region in ("wall","floor"):
        for metric, mult, margin in (("mae_m",1.05,0),("off_plane_frac",1,0),("large_frac",1,0)):
            ref, cur = pair("hypersim", region+"_"+metric)
            require(cur <= mult*ref + margin, region+" "+metric+" 退化")
        ref, cur = pair("hypersim", region+"_coverage_0.9")
        require(cur >= ref-.01, region+" 覆盖退化")
    for metric, sign, tol in (("coverage_0.9",-1,.01), ("F_mean",1,0), ("gap_rate",1,0)):
        ref, cur = pair("ue",metric)
        require(sign*(cur-ref) <= tol, "UE "+metric+" 退化")
    for group in ("input","midpoint"):
        for threshold in ("0.90","0.99"):
            ref, cur = pair("hisilicon", group+"_alpha_alpha_lt_"+threshold)
            require(cur <= ref, group+" 低覆盖面积增加")


def decide(docs, review):
    points = [point(d) for d in docs]
    last, signature = points[-1]
    require(15000 <= last <= 40000 and last % 5000 == 0 and
            points == [(last-i,signature) for i in (10000,5000,0)], "非连续同窗或不在决策范围")
    changes = []
    for left, right in zip(docs, docs[1:]):
        delta = {}
        for d, group in SCORES.items():
            psnr = value(right,d,"A7",group+"_psnr") - value(left,d,"A7",group+"_psnr")
            lpips = value(right,d,"A7",group+"_lpips") - value(left,d,"A7",group+"_lpips")
            require(abs(psnr) < .1 - 1e-12 and lpips <= .01, f"{d} 未收敛或 LPIPS 回退")
            delta[d] = dict(psnr=psnr,lpips=lpips)
        changes.append(delta)
    quality(docs[-1])
    digest = docs[-1]["ckpts"]["A7"]["sha256"]
    require(len({d["ckpts"]["A7"]["sha256"] for d in docs}) == 3, "重复 checkpoint")
    require(review["sha256"] == digest and review["reviewer"].strip() and review["note"].strip()
            and all(review[k] in ("better","same") for k in ("frame","hand","case11","case16"))
            and review["no_flicker"] is True and review["no_new_floaters"] is True, "缺盲评或人物退化")
    return dict(step=last, sha256=digest, changes=changes, status="eligible", action="manual_unlock")


def merge_hisi(doc, local):
    # GPU 集群五域与本地实拍只允许以同一个评测断点和同一口径合并。
    require(set(local["domains"]) == {"hisilicon"} and "hisilicon" not in doc["domains"]
            and list(doc["ckpts"]) == list(local["ckpts"]) == ["A5","A7"]
            and all(local["ckpts"][k]["sha256"] == doc["ckpts"][k]["sha256"] for k in doc["ckpts"]),
            "本地实拍与开发档不配对")
    for key in ("format","strict","status","issues","split","reference_label","metrics_weighted",
                "background","quantization","cfg_sha256","versions","lpips","manifest_sha256"):
        require(local[key] == doc[key], "实拍评测不匹配 "+key)
    return dict(doc, domains={**doc["domains"], **local["domains"]}, heldout82_768=local["heldout82_768"])


def evaluate(paths, review, local, root):
    docs = [read(root/p) for p in paths]
    if local:
        docs = [merge_hisi(d, read(root/p)) for d,p in zip(docs, local, strict=True)]
    result = decide(docs, read(root/review))
    return dict(**result, summaries=paths, review=review, hisi=local,
                evidence=[sha(root/p) for p in [*paths,*local,review]])


def recheck(path):
    dec = read(path)
    require(dec == evaluate(dec["summaries"], dec["review"], dec["hisi"], Path(path).parent),
            "决策证据已变化")
    return dec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("summaries", nargs=3, type=Path)
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--hisi", nargs=3, type=Path, default=[], help="可选的三份独立海思 summary，顺序同开发档")
    a = p.parse_args()
    try:
        root = a.out.resolve().parent
        def rel(path):
            return os.path.relpath(path.resolve(), root)
        result = evaluate(list(map(rel, a.summaries)), rel(a.review), list(map(rel, a.hisi)), root)
    except (KeyError, ValueError, TypeError, OSError, AttributeError) as exc:
        write(a.out, dict(status="blocked",reason=str(exc)))
        raise SystemExit(f"❌ 不解锁 {exc}")
    write(a.out,result)
    print(f"✅ SH0 {result['step']} 可人工决定是否解锁")


if __name__ == "__main__":
    main()
