#!/usr/bin/env python3
"""84_render_feedforward_videos.py — 前馈式测试用例（B000 / B003 / B006）三臂内插轨迹视频。

数据：`D:\\dataset\\实验结果\\前馈式测试用例-B000-B003-B006-三方评测`（52 例 = 物体 14 + 人像 38）
      prepared 目录在 `D:\\output\\results\\hisilicon_bench\\feedforward_test_threeway\\prepared`
三臂（各自坐标系，相机各用各的）：
  B000 海思竞品   PLY = B000/<split>/<case>/stage1_recentered_full.ply；相机 = 该目录 cameras.json
                  （hisi-format，走 01_render_case.hisi_cameras —— 与 83_batch_b000 的 c2w_rec 逐位等价）
  B003 448 p8/g64 PLY = B003/<split>/<case>/b003_448_704_<case>_nopose_r.ply；相机 = prepared cameras_mvp.json
  B006 768 p8/g16 PLY = B006/<split>/<case>/b006_768_704_<case>_nopose_r.ply；相机 = prepared cameras_mvp.json
都复用 26 号的开链 Catmull-Rom + SLERP 轨迹与 gsplat 渲染（704²，白底 alpha，CRF 20，正放倒放）。

用法（WSL，finesplat env）：
  python 84_render_feedforward_videos.py [--cases obj:case001 ...] [--arms b000,b003,b006]
                                          [--workers 2] [--keep-frames] [--force]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = "/mnt/d/dataset/实验结果/前馈式测试用例-B000-B003-B006-三方评测"
PREP = "/mnt/d/output/results/hisilicon_bench/feedforward_test_threeway/prepared"
OUT = "/mnt/d/output/results/hisilicon_bench/feedforward_threeway_video"
HB = os.path.dirname(os.path.abspath(__file__))
S = 704
FPS = 24
FPS_PER_SEG = 12
CRF = 20


def uid(split, case):
    return f"{split[:3]}_{case}"          # obj_case001 / por_case001


def _arm_specs(split, case):
    u = uid(split, case)
    bdir = Path(ROOT) / "B000" / split / case
    return {
        "b000": (str(bdir / "stage1_recentered_full.ply"), None),
        "b003": (str(Path(ROOT) / "B003" / split / case / f"b003_448_704_{case}_nopose_r.ply"), u),
        "b006": (str(Path(ROOT) / "B006" / split / case / f"b006_768_704_{case}_nopose_r.ply"), u),
    }


def prep_case_dir(split, case):
    """建一个 26 号能吃的工作 case 目录：hisi 相机命名成 *_stage1_cameras.json + cameras_mvp.json。"""
    u = uid(split, case)
    d = Path(OUT) / "cases" / u
    d.mkdir(parents=True, exist_ok=True)
    b_cam = Path(ROOT) / "B000" / split / case / "cameras.json"
    mvp = Path(PREP) / split / f"{case}_nopose_recentered" / "cameras_mvp.json"
    shutil.copyfile(b_cam, d / f"{u}_nopose_stage1_cameras.json")
    shutil.copyfile(mvp, d / "cameras_mvp.json")
    return str(d)


def render_one(args):
    split, case, arms, keep_frames, force = args
    os.environ.setdefault("FLOP_CONFIG", "/mnt/c/code/media_code/finesplat/configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml")
    sys.path.insert(0, HB)
    from importlib import import_module
    m26 = import_module("26_render_threeway_video")
    u = uid(split, case)
    case_dir = prep_case_dir(split, case)
    specs = _arm_specs(split, case)
    res = {}
    for arm in arms:
        ply, cam_tag = specs[arm]
        if not os.path.isfile(ply):
            res[arm] = f"missing ply {ply}"
            continue
        outd = Path(OUT) / u / arm
        frames = outd / "frames"
        mp4 = outd / "walkthrough.mp4"
        if mp4.is_file() and not force:
            res[arm] = "skip(existing)"
            continue
        cam_json = None if cam_tag is None else str(Path(OUT) / "cases" / u / "cameras_mvp.json")
        t0 = time.time()
        # 26 号内部按 arm 名选相机：hisi → hisi_cameras；b003 → cams_from_mvp_json（两个 2Xplat 臂都走这条）
        arm_kind = "hisi" if arm == "b000" else "b003"
        n, nt = m26.render_arm(arm_kind, ply, cam_json, case_dir, FPS_PER_SEG, S, frames, "cuda")
        if n == 0:
            res[arm] = f"render failed ({n} frames)"
            continue
        nv = m26.write_video(frames, mp4, FPS, crf=CRF)
        if not keep_frames:
            shutil.rmtree(frames, ignore_errors=True)
        res[arm] = f"ok {n}f/{nv}v {time.time()-t0:.0f}s"
    return u, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="", help="逗号分隔 <split>:<case>；缺省全部 52 例")
    ap.add_argument("--arms", default="b000,b003,b006")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--keep-frames", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    arms = a.arms.split(",")

    # 用例清单（顺序 = 物体 case001..014，然后人像 case001..038）
    meta = {}
    rows = list(csv.DictReader(open(os.path.join(ROOT, "PSNR_PER_CASE.csv"), encoding="utf-8")))
    for r in rows:
        if r["model"] == "B000":
            meta[(r["split"], r["case_id"])] = r
    if a.cases:
        todo = [tuple(x.split(":")) for x in a.cases.split(",")]
    else:
        todo = [("object", f"case{i:03d}") for i in range(1, 15)] + \
               [("portrait", f"case{i:03d}") for i in range(1, 39)]
    Os = Path(OUT); Os.mkdir(parents=True, exist_ok=True)
    jobs = [(sp, c, arms, a.keep_frames, a.force) for sp, c in todo]
    t0 = time.time(); fail = 0
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, (u, res) in enumerate(ex.map(render_one, jobs), 1):
            bad = [v for v in res.values() if v.startswith(("missing", "render failed"))]
            fail += bool(bad)
            print(f"[{i:2d}/{len(jobs)}] {u}: " + " | ".join(f"{k}={v}" for k, v in res.items()) + ("  ❌" if bad else ""), flush=True)
    print(f"🎉 done {len(jobs)-fail}/{len(jobs)} in {time.time()-t0:.0f}s → {OUT}")


if __name__ == "__main__":
    main()