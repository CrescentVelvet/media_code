#!/usr/bin/env python3
"""在 PC 官方 InstantGS 上跑手机端 dump 的同一组输入，并与手机 Lite 对照。

用法：
  python instantgs/18c_eval_mobile_input.py --scene <pc_scene_30> --out <out> \
      --steps 100 250 --mode single --lambda-dssim 0.65
  python instantgs/18c_eval_mobile_input.py --scene <pc_scene_30> --out <out> \
      --steps 250 --mode pair --lambda-dssim 0.65
场景由 18b_convert_mobile_input.py 生成。所有相机同时作为训练和评测视角，指标是输入重放 PSNR。
"""
import argparse
import importlib
import json
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, nargs="+", default=[100, 250])
    ap.add_argument("--mode", choices=("single", "pair", "scaled"), default="single")
    ap.add_argument("--lambda-dssim", type=float, default=0.65)
    ap.add_argument("--resolution", type=int, default=336)
    ap.add_argument("--repo", type=Path, default=Path.home() / "repos/InstantGS")
    args = ap.parse_args()
    count = len(json.loads((args.scene / "cameras.json").read_text())["cameras"])
    sys.path.insert(0, str(args.repo.resolve()))
    from arguments import add_scene_arguments, add_training_arguments, check_arguments
    from utils.scene_manager import SceneManager
    probe = importlib.import_module("17_probe_mobile_budget")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    add_scene_arguments(parser, training=True)
    add_training_arguments(parser)
    jobs = []
    for steps in args.steps:
        out = args.out / f"exact_v{count}_{args.mode}_{steps}_d{args.lambda_dssim:g}"
        job = parser.parse_args([
            "-s", str(args.scene.resolve()), "-m", str(out.resolve()),
            "--eval", "--metrics_only", "--skip_lpips", "--compact_box_mult", "0.25",
            "--lambda_dssim", str(args.lambda_dssim), "--resolution", str(args.resolution),
        ])
        job.quiet = False
        probe.configure(job, steps, args.mode)
        jobs.append(job)
    check_arguments(jobs)
    # 全部相机既作训练输入也作重放评测。
    probe.split = lambda n, c, edge: {"train": list(range(n))}
    manager = SceneManager(jobs, training=True)
    for job in manager:
        probe.run(job, manager, count=count, edge=False)


if __name__ == "__main__":
    main()
