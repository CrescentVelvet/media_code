#!/usr/bin/env python3
"""核验 FineSplat Stage-1 三段配置与公开 MVP/2Xplat 的关键接口（CPU）。

Env vars: FINESPLAT_REPO, MVP_REPO, TWOXPLAT_REPO, AUDIT_OUT。
不加载权重、不启动训练、不修改官方仓。退出码 2 表示发现接口阻塞，非测试程序崩溃。
仅覆盖明确列出的接口；零阻塞也不等于已通过完整前向/反向或复现验收。
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from torch import nn
from torch.utils.data import DataLoader
from omegaconf import OmegaConf


def revision(root: Path) -> dict:
    result = subprocess.run(
        ["git", "-c", f"safe.directory={root}", "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True, text=True, check=False,
    )
    return {"path": str(root), "commit": result.stdout.strip() if result.returncode == 0 else None}


def scene_ids(path: Path) -> set[str]:
    lines = [line.strip().replace("\\", "/") for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {line.split("/")[-2] if line.endswith(".json") else line for line in lines}


def decoder_probe(path: Path, class_name: str, cfg) -> dict:
    """只执行原源码的 gaussian_decoder 赋值，隔离 CUDA/DA3/VGG 等重依赖。"""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    assignment = next(
        node for node in ast.walk(cls)
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
            and target.value.id == "self" and target.attr == "gaussian_decoder"
            for target in node.targets
        )
    )
    probe = nn.Module()
    probe.config = cfg
    probe.dim3 = cfg.model.dim3
    probe.patch_size = cfg.model.patch_size
    probe.gaussians_per_patch = cfg.model.get("gaussians_per_patch", probe.patch_size ** 2)
    probe.color_dim = 3 * (cfg.model.gaussians.sh_degree + 1) ** 2
    probe.opacity_dim = (cfg.model.gaussians.opacity_degree + 1) ** 2
    isolated = ast.fix_missing_locations(ast.Module(body=[assignment], type_ignores=[]))
    # 执行的是已拉取并审核的官方赋值节点；不执行模块顶层或整个模型构造函数。
    exec(compile(isolated, str(path), "exec"), {"self": probe, "nn": nn})
    return {"source": str(path), "line": assignment.lineno,
            "weight_shape": list(probe.gaussian_decoder[1].weight.shape)}


def main() -> int:
    sibling = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--finesplat", default=os.environ.get("FINESPLAT_REPO", str(sibling / "FineSplat")))
    ap.add_argument("--mvp", default=os.environ.get("MVP_REPO", str(sibling / "MVP")))
    ap.add_argument("--twoxplat", default=os.environ.get("TWOXPLAT_REPO", str(sibling / "2Xplat")))
    ap.add_argument("--output", default=os.environ.get("AUDIT_OUT"), required=not os.environ.get("AUDIT_OUT"))
    ap.add_argument("--raw-root", help="可选：只读盘点 DL3DV 原始 zip 的 1K…11K 覆盖，不解压")
    ap.add_argument("--converted-list", help="可选：当前转换产物的 scene_id 清单")
    args = ap.parse_args()
    fs, mvp, two = (Path(p).expanduser().resolve() for p in (args.finesplat, args.mvp, args.twoxplat))
    base = fs / "src/configs/DL3DV/train/stage1"
    config_paths = [base / f"{name}.yaml" for name in ("app_backbone_pretrain", "app_backbone_finetune", "stage1")]
    configs = [OmegaConf.load(path) for path in config_paths]
    checks, blockers = [], []

    def check(name: str, passed: bool, detail: dict) -> None:
        checks.append({"name": name, "passed": passed, **detail})
        if not passed:
            blockers.append(name)
        print(f"{'✅' if passed else '❌'} {name}: {detail}")

    for label, root, cfg in zip(("1-a", "1-b", "1-c"), (mvp, mvp, two), configs):
        module, cls = cfg.model.class_name.rsplit(".", 1)
        file = root / (module.replace(".", "/") + ".py")
        exists = file.is_file() and any(
            isinstance(node, ast.ClassDef) and node.name == cls
            for node in ast.parse(file.read_text(encoding="utf-8")).body
        )
        check(f"{label}_model_class", exists, {"class": cfg.model.class_name, "file": str(file)})

    train = (mvp / "train.py").read_text(encoding="utf-8")
    tree = ast.parse(train)
    direct_batch = any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "DataLoader"
        and any(kw.arg == "batch_size" and isinstance(kw.value, ast.Name)
                and kw.value.id == "batch_size_per_gpu" for kw in node.keywords)
        for node in ast.walk(tree)
    )
    error = None
    if direct_batch:
        try:
            DataLoader(range(64), batch_size=list(configs[0].training.batch_size_per_gpu))
        except (ValueError, TypeError) as exc:
            error = str(exc)
    check("MVP_train.py_batch_contract", not (direct_batch and error),
          {"direct_DataLoader_batch_size": direct_batch, "cpu_probe_error": error,
           "dynamic_alternative_exists": (mvp / "train_stage3.py").is_file()})

    upstream = decoder_probe(two / "src/model/model.py", "TwoExpertModel", configs[2])
    expected = decoder_probe(fs / "src/model/stage1.py", "Stage1Model", configs[2])
    check("1-c_gaussian_head_shape", upstream["weight_shape"] == expected["weight_shape"],
          {"2Xplat": upstream, "FineSplat": expected})
    mismatch_error = None
    if upstream["weight_shape"] != expected["weight_shape"]:
        src_head = nn.Linear(expected["weight_shape"][1], expected["weight_shape"][0], bias=False)
        dst_head = nn.Linear(upstream["weight_shape"][1], upstream["weight_shape"][0], bias=False)
        try:
            dst_head.load_state_dict(src_head.state_dict(), strict=False)
        except RuntimeError as exc:
            mismatch_error = str(exc)

    lists = {
        "FineSplat": scene_ids(fs / "src/data/DL3DV/train_scenes.txt"),
        "MVP": scene_ids(mvp / "data/dl3dv_train.txt"),
        "2Xplat": scene_ids(two / "src/data/dl3dv_train.txt"),
    }
    reference = lists["FineSplat"]
    data_report = {
        name: {"unique_scenes": len(ids), "overlap_with_FineSplat": len(ids & reference),
               "missing_from_FineSplat": len(reference - ids), "extra_to_FineSplat": len(ids - reference)}
        for name, ids in lists.items()
    }
    if args.raw_root:
        raw_root = Path(args.raw_root).expanduser().resolve()
        per_volume = {folder.name: {p.stem for p in folder.glob("*.zip")} for folder in raw_root.iterdir()
                      if folder.is_dir() and folder.name.endswith("K") and folder.name[:-1].isdigit()}
        raw_ids = set().union(*per_volume.values())
        data_report["raw_zip_coverage"] = {
            "volumes": {name: {"zips": len(ids), "official_train": len(ids & reference)}
                        for name, ids in sorted(per_volume.items())},
            "unique_zip_ids": len(raw_ids), "official_train_found": len(raw_ids & reference),
            "official_train_missing": sorted(reference - raw_ids),
        }
    if args.converted_list:
        converted = scene_ids(Path(args.converted_list).expanduser())
        test = scene_ids(fs / "src/data/DL3DV/test_scenes.txt")
        data_report["converted"] = {"scenes": len(converted), "official_train": len(converted & reference),
                                    "official_train_missing": len(reference - converted),
                                    "test_overlap": sorted(converted & test),
                                    "outside_train": sorted(converted - reference)}
    report = {
        "scope": "source contracts + isolated CPU probes; no full model, GPU training or convergence validation",
        "repositories": {name: revision(root) for name, root in (("FineSplat", fs), ("MVP", mvp), ("2Xplat", two))},
        "config_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in config_paths},
        "torch": torch.__version__, "checks": checks, "blockers": blockers,
        "strict_false_shape_probe": mismatch_error, "datasets": data_report,
        "yaml_step_budget": sum(int(cfg.training.train_steps) for cfg in configs),
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"📋 数据清单: {data_report}")
    print(f"✅ 审计报告: {output}")
    print(f"{'❌' if blockers else '✅'} 已检测阻塞 {len(blockers)}；尚未执行完整训练验证")
    return 2 if blockers else 0


if __name__ == "__main__":
    sys.exit(main())
