#!/usr/bin/env python3
"""在官方 CUDA 实现上测短日程的画质与工作量。用法见 ONDEVICE_FEASIBILITY.md。"""
import argparse
import csv
import json
import math
import os
import statistics
import sys
from pathlib import Path


def configure(job, steps, mode):
    # 缩放时保持结构加密、普通分裂与剪枝的相对位置，避免只截到低分辨率阶段。
    for key in ("res_downscale_until_iter", "sh_degree_iterations", "batch_size_until_iter", "prune_iterations"):
        setattr(job, key, [round(x * steps / 1000) for x in getattr(job, key)])
    for key in ("densify_from_iter", "densify_until_iter", "densification_interval",
                "structure_densification_interval", "opacity_reset_after_structure_densify",
                "opacity_entropy_window", "freq_stats_interval"):
        setattr(job, key, max(1, round(getattr(job, key) * steps / 1000)))
    job.iterations = steps
    if mode == "single":
        # 每步只取一张，整个日程仍覆盖全部训练相机。
        job.batch_sizes, job.batch_size_until_iter = [1], []
        job.sh_degree_iterations = [steps + i for i in (1, 2, 3)]
    elif mode == "pair":
        job.batch_sizes, job.batch_size_until_iter = [2], []
        job.sh_degree_iterations[1:] = [steps + 1, steps + 2]


def split(n, count, edge=False):
    if n == 10 and count == 8:
        groups = {"held": [0, 8]}
    elif n == 10 and count == 10:
        groups = {}
    elif (n, edge) in ((64, False), (57, True)) and count in (10, 30, n - 9):
        groups = split(19, 10, edge)
        # 前 10 个锚点和 9 个留出相机不变。追加帧按原视频帧号排列。
        extra = count - 10
        groups["train"] += [19 + round(i * (n - 20) / (extra - 1)) for i in range(extra)]
        return groups
    elif n == 19 and count == 10:
        groups = {"inside": list(range(10, 19))}
        if edge:
            groups = {"inside": list(range(10, 17)), "edge": [17, 18]}
    elif n == 40 and count in (10, 30):
        groups = {"edge": [0, 1, 2, 37, 38, 39], "inside": [7, 15, 24, 32]}
    else:
        raise ValueError((n, count))
    pool = [i for i in range(n) if all(i not in v for v in groups.values())]
    groups["train"] = [pool[round(i * (len(pool) - 1) / (count - 1))] for i in range(count)]
    return groups


def run(job, manager, count, edge):
    import torch
    import train
    from arguments.schedule import training_schedule
    from scene import dataset_readers as reader
    from instantgs import prepare_render_state
    from utils.image_utils import view_batches, image_ops

    original = reader.read_colmap_scene_info
    groups = {}

    def read(*args, **kwargs):
        info = original(*args, **kwargs)
        cameras = info.train_cameras
        rows = sorted(range(len(cameras.info)), key=lambda i: cameras.info[i].image_name)
        groups.update(split(len(rows), count, edge))
        cameras.indices = [rows[i] for i in groups["train"]]
        # metrics_only 在评测前释放训练相机，独立加载评测相机以便同时评估重放。
        info.test_cameras.indices = rows
        return info._replace(radius=reader.get_scene_radius(cameras, info.point_cloud.points))

    @torch.no_grad()
    def evaluate(args, scene):
        state = prepare_render_state(scene, args.compact_box_mult)
        views = sorted(scene.get_test_cameras(), key=lambda v: v.image_name)
        scores = []
        for _, chunk in view_batches(views, quiet=True):
            for pred, cam in zip(state.render_byte_images(chunk), chunk):
                image, gt = image_ops.metric_image_pair(pred, cam.original_image)
                scores.append(-10 * torch.log10((image - gt).square().mean()))
        values = torch.stack(scores).tolist()
        if len(values) != len(views) or not all(map(math.isfinite, values)):
            raise ValueError(values)
        folder = Path(args.model_path)
        stats = json.loads((folder / "results.json").read_text())[f"ours_{args.iterations}"]
        plan = training_schedule(args)
        scales = [1] + [x[0] for x in plan.resolution_schedule]
        work = plan.iteration_plan[1:args.iterations]
        result = dict(stats, groups=groups, shape=views[0].resolution_key,
                      frames=[v.image_name for v in views], psnr=values,
                      view_passes=sum(b for b, r in work),
                      full_view_equiv=sum(b / scales[r] ** 2 for b, r in work),
                      means={k: statistics.mean(values[i] for i in v) for k, v in groups.items()})
        (folder / "budget.json").write_text(json.dumps(result, indent=2) + "\n")
        print("✅", folder.name, stats["gaussian_number"], result["means"], flush=True)

    old_eval = train.evaluate_test_views
    reader.read_colmap_scene_info, train.evaluate_test_views = read, evaluate
    try:
        train.train(job, manager)
    finally:
        reader.read_colmap_scene_info, train.evaluate_test_views = original, old_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path(os.environ.get("INSTANTGS_DIR", Path.home() / "repos/InstantGS")))
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--hybrid", type=Path, help="含 hybrid_summary.csv 和各 case/igs/config.json")
    source.add_argument("--remy", type=Path, help="03 转好的 40 帧采集")
    source.add_argument("--phone", type=Path, help="17a 转好的罐子采集")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--views", required=True, type=int)
    ap.add_argument("--steps", type=int, nargs="+",
                    choices=(100, 200, 250, 500, 750, 1000, 1200, 1375), required=True)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--single", action="store_const", dest="mode", const="single", help="每步 1 张 + SH0")
    modes.add_argument("--pair", action="store_const", dest="mode", const="pair", help="每步 2 张 + SH1")
    ap.set_defaults(mode="scaled")
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo.resolve()))
    from arguments import add_scene_arguments, add_training_arguments, check_arguments
    from utils.scene_manager import SceneManager
    from utils.system_utils import exit_process

    parser = argparse.ArgumentParser(allow_abbrev=False)
    add_scene_arguments(parser, training=True)
    add_training_arguments(parser)
    sources = {}
    has_edge = False
    if args.hybrid:
        with (args.hybrid / "hybrid_summary.csv").open() as f:
            for row in csv.DictReader(f):
                if math.isfinite(float(row["igs_holdout2"])):
                    cfg = args.hybrid / row["case"] / "igs/config.json"
                    sources[row["case"]] = json.loads(cfg.read_text())["source_path"]
    elif args.phone:
        meta = json.loads((args.phone / "cameras.json").read_text())
        has_edge = meta.get("edge", False)
        name = "inner" if has_edge else "jar"
        sources[name + ("dense" if len(meta["ids"]) > 19 else "")] = str(args.phone.resolve())
    else:
        sources["remy"] = str(args.remy.resolve())
    jobs = []
    for steps in args.steps:
        for name, path in sources.items():
            out = args.out / f"{name}_v{args.views}_{args.mode}_{steps}"
            options = ["-w"] if args.hybrid else (["-r", "608"] if args.remy else [])
            job = parser.parse_args(["-s", path, "-m", str(out), "--eval", "--metrics_only",
                                     "--skip_lpips", "--compact_box_mult", "0.25", "--lambda_dssim", "0.65",
                                     *options])
            job.quiet = False
            configure(job, steps, args.mode)
            jobs.append(job)
    if not jobs:
        sys.exit("❌ 没有配对场景")
    check_arguments(jobs)
    manager = SceneManager(jobs, training=True)
    for job in manager:
        run(job, manager, args.views, has_edge)
    exit_process()


if __name__ == "__main__":
    main()
