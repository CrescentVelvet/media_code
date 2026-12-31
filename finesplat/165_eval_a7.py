#!/usr/bin/env python3
"""复用 160 的严格同窗评测。A7 用带版本的 EMA，海思另做独立的 8+2。"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import a7_evidence as evidence
from a7_audit import digest

from a7_model import CONFIG, activate, private_module, require, sha, validate
from a7_probe import write
from a7_state import FORMAT, check_integrity

ev = private_module("160_eval_a6")
prep = private_module("164_prepare_a7_data")
# 160 dispatches both HS denominators and ScanNet++ dual reporting through
# this hook. Only this private copy reads the A7 policy and integrity digest.
ev.available_policy = prep.available_policy
apply_support = ev.apply_hs_support


def checked_support(rec, gt):
    apply_support(rec, gt)
    for region in evidence.REGIONS:
        require(rec[region+"_pixels"]==gt[region]["target_valid_pixels"], "HS pixel denominator changed")


ev.apply_hs_support = checked_support
legacy = ev.M145.load_ckpt_model
self704 = ev.evaluate_hisilicon_a6
expansion = ev._gaussian_expansion


def expansion_stats(g, *args):
    stats = expansion(g, *args)
    if g.xyz.numel():
        stats["opacity_mean"] = float(g.opacity_precompute[:, 0].detach().sigmoid().mean())
    return stats


def load_model(label, path, cfg, Model, device, versions, recipe):
    ck = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if ck.get("format") != FORMAT:
        require(label not in ("A7", "SH0") and "activation" not in ck, "A7 缺激活版本")
        return legacy(label, path, cfg, Model, device)
    check_integrity(ck)
    require(not ck["preflight"] and label != "A5" and ck["config"]["recipe"] == recipe
            and (label != "SH0" or ck["phase"] == "SH0"), "预检、配方或标签错误")
    model = Model(cfg)
    ev.A4.load_state_compatible(model, ck["ema"], label)
    activate(model)
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    info = {key: ck[key] for key in ("step","phase","switch","activation")}
    info["run"] = hashlib.sha256(json.dumps([ck["config"],ck["calibration"]],
                                            sort_keys=True).encode()).hexdigest()
    info.update(parents=ck["parents"],health=ck["health"],manifest=ck["config"]["manifest"],
                calibrated=ck["calibration"]["sha256"] if ck["calibration"] else None,
                joint_lr=cfg.a7.joint_dc_lr, activation_version=ck["activation"])
    versions[label] = info
    return model, info


def export(g, path):
    from torch.nn.functional import normalize
    writer = private_module("71_export_abc_ply")
    f = g.feature[0]
    data = (g.xyz[0], f[:,0], g.opacity[0,:,0,0]*0.28209479177387814, g.scale[0],
            normalize(g.rotation[0], dim=-1), f[:,1:].transpose(1,2).flatten(1))
    path.parent.mkdir(parents=True, exist_ok=True)
    writer.write_ply(str(path), *(x.detach().float().cpu().numpy() for x in data))


@torch.no_grad()
def hisi(model, label, root, cases, cfg, device, roi, save_dir, out, ply):
    from unittest.mock import patch
    m140 = private_module("140_eval_dual_forward")
    args = SimpleNamespace(hisi_root=root, hisi_cases=cases, hisi_limit=0, hisi_skip_self704=False,
                           hisi_skip_heldout82=True, in_res=768, hisi_tgt_res=704)
    scenes = list(m140.iter_tasks("hisilicon", args, {}))
    contributions = {}
    alpha_fn = ev._alpha_map_for_cams
    index = 0

    def diagnostics(m, g, cams, intr, h, w):
        nonlocal index
        ed, al, meta = alpha_fn(m, g, cams, intr, h, w)
        # 160 顺序为目标、输入、9 中点。无实测深度，只报告相对于预测 ED 的前方贡献。
        cid = ev.parse_case_id(scenes[index//3]["scene"])
        kind = ("target", "input", "midpoint")[index%3]
        index += 1
        if kind == "target" and ply:
            export(g, out/"ply"/label/f"case{cid}.ply")
        if kind != "target":
            valid = (al > .05) & torch.isfinite(ed) & (ed > 0)
            result = ev._visible_contribution_stats(g, ed, al, cams, intr, ed, valid,
                                                    1., h, w, meta)
            contributions.setdefault(cid, {})[kind] = {
                k:result[k] for k in ("front_contrib_frac","large_radius_contrib_frac",
                                       "visible_contrib_pixels")}
        return ed, al, meta

    forward = ev._forward_batch
    with patch.object(ev, "_alpha_map_for_cams", diagnostics):
        result = self704(model, label, root, cases, cfg, device, roi, save_dir)
    require(index == len(scenes)*3, "海思相机捕获数不符")
    args.hisi_skip_self704, args.hisi_skip_heldout82 = True, False
    rows = []
    for task in m140.iter_tasks("hisilicon", args, {}):
        ci, ni = task["in_idx"], task["out_idx"]
        require(len(set(ci+ni)) == 10 and len(ci) == 8 and len(ni) == 2, "8+2 泄漏")
        require(len({Path(task["scene_dir"], task["frames"][i]["file_path"]).resolve()
                     for i in ci+ni}) == 10, "8+2 图片重复")
        inp, tgt, _, gt = m140.build_scene_res(task["frames"], task["scene_dir"], ci, ni,
                                              768, 768, cfg, device)
        batch = {"input_"+k: v for k,v in inp.items()}
        batch.update({"target_"+k:tgt[k] for k in ("c2w","fxfycxcy")})
        g, _ = forward(model, batch, device)
        r = ev.M145._render_rgb_views(model, g, tgt["c2w"], tgt["fxfycxcy"], 768, 768)
        pred, gt = ev._to_u8(r[0]), ev._to_u8(gt)
        rows.append(dict(scene=task["scene"], camera=sha(Path(task["scene_dir"])/"cameras_mvp.json"), context=ci, novel=ni,
                         heldout_psnr=ev.M145._psnr_viewavg(pred, gt),
                         heldout_lpips=ev.M145.scaled_lpips(gt, pred, device)))
    require(len(rows) == len(scenes), "缺 8+2")
    write(out/f"{label}_hisi.json", dict(self704=result["rows"], heldout82_768=rows,
          predicted_ed_contributions=contributions, unit="normalized; no GT"))
    return result


def wild_extension(manifest):
    from collections import Counter
    valid = manifest["validations"]
    old, new = valid["wildrgbd_original"], valid["wildrgbd_expanded"]
    spec = manifest["wild46"]
    windows = spec["windows"]
    cats = set(spec["categories"])
    require(len(old)==30 and len(new)==430 and len(set(old+new))==460
            and len(cats)==46 and cats==set(manifest["wildrgbd_categories"])
            and set(new)==set(windows) and set(old+new).isdisjoint(manifest["source_scene_lists"]["wildrgbd"])
            and Counter(Path(p).parts[-3] for p in old)=={c:10 for c in prep.data.WILD}
            and Counter(Path(p).parts[-3] for p in old+new)=={c:10 for c in cats}, "Wild46 split")

    def evaluate(model, label, path, cfg, device, seed):
        fixed = windows[str(path)]
        ids = fixed["indices"]
        require(sha(path)==fixed["camera"] and len(set(ids))==len(ids)==10, "Wild46 camera/window")
        row = ev.M145.evaluate_wildrgbd_scene(model, label, path, cfg, device, seed,
                                              path.parts[-3], index_override=(ids, []))
        require(row["input_indices"]==ids and row["n_valid_cells"]>0, "Wild46 invalid evaluation")
        return row
    return evaluate


def main():
    if "-h" in sys.argv or "--help" in sys.argv:
        print(__doc__, "附加 --ply 可导出海思场。--register-hs 生成候选契约，--hs-policy 读取已审定契约。")
        return ev.main()
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--ply", action="store_true")
    p.add_argument("--hs-policy",type=Path)
    p.add_argument("--register-hs",action="store_true")
    p.add_argument("--hs-mask-index",type=Path)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--roi-json",type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--cfg", type=Path, default=CONFIG)
    p.add_argument("--ckpt", action="append", default=[])
    a, rest = p.parse_known_args()
    policy = None
    manifest = json.loads(a.manifest.read_text(encoding="utf8"))
    available = prep.available_policy(manifest)
    for k in ("manifest","hs_mask_index","roi_json"):
        if getattr(a,k):
            rest.extend(["--"+k.replace("_","-"),str(getattr(a,k).resolve())])
    roi = digest([ev.CASE25_RECTS,sha(a.roi_json) if a.roi_json else None])
    if a.hs_policy or a.register_hs:
        index = json.loads(a.hs_mask_index.read_text())
        audit = ev.audit_region_masks(manifest,mask_index=index)
        if available:
            require(audit["available_eligible"],"不在 A6 已确认的 HS 缺标范围内")
        policy = evidence.hs_contract(audit,sha(a.hs_mask_index))
        if a.register_hs:
            require(not a.out.exists(),"HS registration already exists")
            write(a.out,dict(contract=policy,reviewer="",basis=""))
            return 0
        signed = json.loads(a.hs_policy.read_text())
        require(signed["contract"]==policy and signed["reviewer"].strip() and signed["basis"].strip(),
                "HS registration drift or not reviewed")
        policy["approval"] = sha(a.hs_policy)
        if not available:
            evidence.install_hs(ev,policy)
    for item in a.ckpt:
        require(re.fullmatch(r"[A-Za-z0-9_-]+", item.partition("=")[0]), "无效模型标签")
        rest.extend(["--ckpt", item])
    out, cfg = a.out.resolve(), a.cfg.resolve()
    from omegaconf import OmegaConf
    from a6_runtime import effective_config
    raw = OmegaConf.load(cfg)
    validate(raw)
    recipe = effective_config(raw)
    require(not out.exists(), "评测目录必须新建")
    require(not any(os.getenv(k) == "1" for k in ("A4_EVAL_NO_LPIPS","A6_EVAL_NO_LPIPS")),
            "禁止关闭 LPIPS")
    versions = {}
    from unittest.mock import patch
    with patch.object(ev.M145,"load_ckpt_model",lambda *x: load_model(*x, versions, recipe)), \
         patch.object(ev,"_gaussian_expansion",expansion_stats), \
         patch.object(ev,"evaluate_hisilicon_a6",lambda *x: hisi(*x, out, a.ply)), \
         patch.object(sys, "argv", [sys.argv[0], "--out", str(out), "--cfg", str(cfg), *rest]):
        rc = ev.main(expanded_wild=wild_extension(manifest)) if "wild46" in manifest else ev.main()
    path = out/"summary.json"
    if not path.exists():
        return rc
    report = json.loads(path.read_text(encoding="utf8"))
    report.update(format="E6-2-A7-eval-v1", versions=versions, cfg_sha256=sha(cfg),
                  data_policy=manifest["integrity_policy"],scan_diagnostic=manifest.get("scan_diagnostic",[]))
    if available and "hypersim" in report["domains"] and not rc:
        audit = json.loads((out/"region_mask_audit.json").read_text())
        require(audit["available_eligible"], "HS GT support")
        measured = evidence.hs_contract(audit,sha(a.hs_mask_index))
        if policy:
            require(dict(measured,approval=policy["approval"])==policy, "HS registration drift")
        else:
            policy = dict(measured,approval=prep.AVAILABLE)
    if "hisilicon" in report["domains"] and not rc:
        by_label = {k: json.loads((out/f"{k}_hisi.json").read_text(encoding="utf8"))["heldout82_768"]
                    for k in report["ckpts"]}
        metrics = ["heldout_psnr","heldout_lpips"]
        report["heldout82_768"] = dict(labels={k:ev._mean_metrics(v, metrics) for k,v in by_label.items()},
            paired=ev.paired_domain(by_label, metrics, report["reference_label"]))
    if report["status"]=="ok" and len(report["ckpts"])==2:
        evidence.paired_rows(out,report,ev,policy,roi)
    write(path, report)
    run = out/"run_config.json"
    write(run, dict(json.loads(run.read_text(encoding="utf8")), format="E6-2-A7-eval-run-v1",
                    versions=versions, cfg_sha256=sha(cfg)))
    md = out/"summary.md"
    body = md.read_text(encoding="utf8").replace("E6-2-A6 evaluation", "E6-2-A7 evaluation")
    if "heldout82_768" in report:
        body += "\n## 海思 8 输入、2 真实留出 @768\n\n"
        for label, scores in report["heldout82_768"]["labels"].items():
            body += f"- {label}　PSNR {scores['heldout_psnr']} dB，LPIPS {scores['heldout_lpips']}\n"
    md.write_text(body, encoding="utf8")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
