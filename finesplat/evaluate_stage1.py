#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage-1 评测闭环包装器（执行计划"评测闭环"关卡）。

流程（对应 STAGE1_EXECUTION_PLAN.md 评测入口核对要点 1-5）：
  1. 前置校验：ckpt 文件显式存在；torch.load 后检查 ema 键与参照（官方
     stage1_224res.pt 的 ema 键集）完全一致——官方 load_ckpt 是 strict=False
     且失败只 print None 不退出，本包装替它把关，失败即非零退出。
  2. 评测数据校验：test_scenes 各场景 <root>/test/<id>/opencv_cameras.json
     存在，逐场景核对 fixture（eval_ctxN_tgt8.json）帧数足够；不合格场景
     进缺失清单（默认剔除出本次评测集并披露，--strict 时直接失败）。
  3. 官方推理：cwd=FineSplat repo，跑 src.commands.inference_finesplat，
     覆盖 data.root/split/scene_list/json_path、inference.ckpt_path、
     inference.checkpoint.ckpt_path=''、inference.out_dir/run/ckpt_tag、
     协议开关（camera_mode/pose_optimization/prune）。
  4. 身份核对：out_dir 下 per-scene 目录集合 == 评测集场景集合（官方
     dataset 读取失败会随机替换场景，只能靠这里抓重复/缺失，不能按文件数）。
  5. 报告：逐场景指标 + scene mean + 失败列表 + 配置/权重/fixture hash，
     写 report.json；任何一步失败 → 非零退出并写明原因，不伪装成功。

用法示例（H100 上）：
  python evaluate_stage1.py --repo /data/00950754/repos/FineSplat \
    --ckpt /path/stage1_224res.pt --ref-ckpt /data/00950754/repos/FineSplat/pretrained_weights/train/stage1_224res.pt \
    --protocol main --views 6 --scene-set monitor32 --out-base /data/00950754/output/stage1_eval
"""
import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time

PROTOCOLS = {
    # 主监测：前馈几何+外观本身（EPA 关、不剪枝）
    "main": dict(camera_mode="pred_pose_pred_intr", pose_optimization=False,
                 prune=False),
    # 定位对照：GT 相机，分离相机误差与外观误差
    "gt": dict(camera_mode="gt_pose_gt_intr", pose_optimization=False,
               prune=False),
    # 官方口径：EPA=200 + 贡献剪枝 10368/视角
    "official": dict(camera_mode="pred_pose_pred_intr", pose_optimization=True,
                     prune=True),
}


def sha256(path: str, nbytes: int = 0) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if nbytes:
            h.update(f.read(nbytes))
        else:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def load_fixture(json_path: str) -> dict:
    with open(json_path, encoding="utf-8") as f:
        d = json.load(f)
    return d if isinstance(d, dict) else {it["scene_name"]: it for it in d}


def check_scenes(root: str, ids: list, fixture: dict, views: int) -> tuple[list, list]:
    """返回 (合格场景, [(id, 原因)])。帧数需 >= max(context∪target)+1。"""
    ok, bad = [], []
    for sid in ids:
        jp = os.path.join(root, "test", sid, "opencv_cameras.json")
        if not os.path.isfile(jp):
            bad.append((sid, "no_converted_json"))
            continue
        info = fixture.get(sid)
        if info is None:
            bad.append((sid, "not_in_fixture"))
            continue
        try:
            with open(jp, encoding="utf-8") as f:
                nfr = len(json.load(f).get("frames", []))
        except Exception as e:  # noqa: BLE001
            bad.append((sid, f"bad_json:{e}"))
            continue
        need = max(info["context"] + info["target"]) + 1
        if nfr < need:
            bad.append((sid, f"frames {nfr} < fixture need {need}"))
            continue
        ok.append(sid)
    return ok, bad


def run_official_infer(repo: str, cfg: str, ckpt: str, out_dir: str,
                       root: str, scene_list: str, fixture: str, views: int,
                       proto: dict, log_path: str, extra_overrides: list) -> int:
    overrides = [
        f"data.root={root}",
        "data.split=test",
        f"data.scene_list={scene_list}",
        f"data.json_path={fixture}",
        f"data.num_input_frames={views}",
        f"inference.ckpt_path={ckpt}",
        # 要点 2：默认 FineSplat Stage-2 权重必须置空，否则覆盖 Stage-1
        "inference.checkpoint.ckpt_path=null",
        f"inference.camera_mode={proto['camera_mode']}",
        f"inference.pose_optimization={proto['pose_optimization']}",
    ]
    # 要点 5：prune_mode 只在 eval_prune 生效——官方口径走 eval_prune，
    # 主监测/对照走 inference_finesplat 且不开剪枝/EPA
    if proto["prune"]:
        overrides += ["inference.prune_mode=contribution",
                      "inference.prune_keep_per_view=[10368]",
                      "inference.epa_steps=200",
                      f"inference.out_dir={out_dir}"]
        cmd = [sys.executable, "-m", "src.commands.eval_prune", cfg] + overrides
    else:
        overrides += [f"inference.out_dir={out_dir}"]
        cmd = [sys.executable, "-m", "src.commands.inference_finesplat",
               "--config", cfg] + overrides
    cmd += extra_overrides
    with open(log_path, "w", encoding="utf-8") as lf:
        p = subprocess.run(cmd, cwd=repo, stdout=lf, stderr=subprocess.STDOUT)
    return p.returncode


def collect_metrics(out_dir: str) -> dict:
    """读 per-scene metrics.json，返回 {scene: {psnr,ssim,lpips}}。"""
    res = {}
    for d in sorted(os.listdir(out_dir)):
        mjp = os.path.join(out_dir, d, "metrics.json")
        if not os.path.isdir(os.path.join(out_dir, d)) or not os.path.isfile(mjp):
            continue
        m = re.fullmatch(r"\d+_(.+)", d)
        if not m:
            continue
        with open(mjp, encoding="utf-8") as f:
            mm = json.load(f)
        scene = mm.get("scene_name", m.group(1))
        vals = {}
        for k in ("psnr", "ssim", "lpips"):
            for kk, vv in mm.items():
                if kk.lower() == k and isinstance(vv, (int, float)):
                    vals[k] = float(vv)
                    break
        res[scene] = vals
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="FineSplat 部署根")
    ap.add_argument("--ckpt", required=True, help="Stage-1 ckpt 文件（显式，禁目录）")
    ap.add_argument("--ref-ckpt", required=True,
                    help="键集参照：官方 train/stage1_224res.pt")
    ap.add_argument("--data-root", required=True,
                    help="含 test/<id>/opencv_cameras.json 的根")
    ap.add_argument("--protocol", choices=list(PROTOCOLS), default="main")
    ap.add_argument("--views", type=int, choices=[6, 12], default=6)
    ap.add_argument("--scene-set", default="monitor32",
                    help="monitor32 | official-list | <txt 文件路径>")
    ap.add_argument("--scenes-file", default="",
                    help="official-list/自定义时用的 id 清单；monitor32 从 "
                         "test_scenes.txt 生成")
    ap.add_argument("--test-scenes", default="",
                    help="官方 test_scenes.txt（monitor32 的来源；默认 repo 内路径）")
    ap.add_argument("--out-base", required=True)
    ap.add_argument("--label", default="", help="报告子目录名（默认权重文件 stem）")
    ap.add_argument("--strict", action="store_true",
                    help="存在不合格场景即失败（默认剔除并披露）")
    args = ap.parse_args()

    tag = args.label or os.path.splitext(os.path.basename(args.ckpt))[0]
    proto = PROTOCOLS[args.protocol]
    report = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "ckpt": args.ckpt, "ckpt_sha256": sha256(args.ckpt),
        "protocol": args.protocol, "views": args.views, "proto": proto,
        "fail_reasons": [],
    }

    def fail(reason: str) -> int:
        report["fail_reasons"].append(reason)
        report["status"] = "failed"
        os.makedirs(out_base_run, exist_ok=True)
        with open(os.path.join(out_base_run, "report.json"), "w",
                  encoding="utf-8", newline="\n") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        print(f"EVAL_FAILED: {reason}")
        return 2

    # ---- 1. ckpt 结构 + ema 键集校验（替官方 strict=False 把关）----
    import torch  # noqa: PLC0415  (env python 才有 torch)
    if os.path.isdir(args.ckpt):  # 要点 1：禁目录
        return fail("ckpt is a directory; explicit file required")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    if "ema" not in ck:
        return fail(f"ckpt has no 'ema' key (top={list(ck)[:8]})")
    ref = torch.load(args.ref_ckpt, map_location="cpu", weights_only=True)["ema"]
    ks, kr = set(ck["ema"]), set(ref)
    if ks != kr:
        return fail(f"ema keys != official reference: "
                    f"missing={sorted(kr - ks)[:5]} extra={sorted(ks - kr)[:5]}")
    report["ema_keys"] = len(ks)
    report["step"] = ck.get("param_update_step", ck.get("step", "?"))
    print(f"ckpt ok: {len(ks)} ema keys, step={report['step']}")

    # ---- 2. 评测集构建与数据校验 ----
    test_scenes = args.test_scenes or os.path.join(
        args.repo, "src/data/DL3DV/test_scenes.txt")
    with open(test_scenes, encoding="utf-8") as f:
        all_ids = sorted(l.strip() for l in f if l.strip())
    if args.scene_set == "monitor32":
        want = all_ids[:32]
    elif args.scene_set == "official-list":
        with open(args.scenes_file or test_scenes, encoding="utf-8") as f:
            want = sorted(l.strip() for l in f if l.strip())
    else:
        with open(args.scene_set, encoding="utf-8") as f:
            want = sorted(l.strip() for l in f if l.strip())
    fixture = load_fixture(os.path.join(
        args.repo, f"src/data/DL3DV/eval_ctx{args.views}_tgt8.json"))
    good, bad = check_scenes(args.data_root, want, fixture, args.views)
    report["scenes_wanted"] = len(want)
    report["scenes_usable"] = len(good)
    report["scenes_rejected"] = bad[:20]
    print(f"scenes: want={len(want)} usable={len(good)} rejected={len(bad)}")
    for b in bad[:10]:
        print(f"  REJECT {b[0][:16]}… {b[1]}")
    if not good or (bad and args.strict):
        return fail(f"usable scenes {len(good)}/{len(want)}")

    out_base_run = os.path.join(args.out_base, args.protocol,
                                f"{args.views}v", tag)
    os.makedirs(out_base_run, exist_ok=True)
    scene_list_path = os.path.join(out_base_run, "scene_ids.txt")
    with open(scene_list_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(good) + "\n")

    # ---- 3. 官方推理 ----
    cfg = os.path.join(args.repo, f"src/configs/DL3DV/eval/{args.views}v/unposed.yaml")
    log_path = os.path.join(out_base_run, "inference.log")
    t0 = time.time()
    rc = run_official_infer(args.repo, cfg, args.ckpt, out_base_run,
                            args.data_root, scene_list_path,
                            os.path.join(args.repo,
                                         f"src/data/DL3DV/eval_ctx{args.views}_tgt8.json"),
                            args.views, proto, log_path, [])
    report["infer_rc"] = rc
    report["infer_seconds"] = round(time.time() - t0, 1)
    print(f"infer rc={rc} in {report['infer_seconds']}s (log: {log_path})")

    # ---- 4. 身份核对（抓官方 dataset 随机替换场景）----
    # eval_prune 的结果在 <out_dir>/step4_prune/ 下一层
    metrics_root = (os.path.join(out_base_run, "step4_prune")
                    if proto["prune"] else out_base_run)
    metrics = collect_metrics(metrics_root) if os.path.isdir(metrics_root) else {}
    got = list(metrics.keys())
    dup = sorted({s for s in got if got.count(s) > 1})
    missing = sorted(set(good) - set(got))
    report["scenes_evaluated"] = len(set(got))
    report["duplicate_scenes"] = dup
    report["missing_scenes"] = missing[:20]
    if rc != 0:
        return fail(f"inference exit {rc}")
    if dup or missing or set(got) != set(good):
        return fail(f"identity check: dup={dup[:3]} missing={len(missing)}")

    # ---- 5. 报告 ----
    per = {s: metrics[s] for s in good}
    mean = {}
    for k in ("psnr", "ssim", "lpips"):
        vs = [v[k] for v in per.values() if k in v]
        if vs:
            mean[k] = sum(vs) / len(vs)
    report["status"] = "succeeded"
    report["mean"] = mean
    report["per_scene"] = per
    report["ended"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    with open(os.path.join(out_base_run, "report.json"), "w",
              encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_base_run, "per_scene.csv"), "w",
              encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["scene", "psnr", "ssim", "lpips"])
        for s in good:
            m = per[s]
            w.writerow([s, m.get("psnr", ""), m.get("ssim", ""), m.get("lpips", "")])
    print(f"EVAL_OK mean={ {k: round(v, 4) for k, v in mean.items()} } "
          f"n={len(good)} report={out_base_run}/report.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
