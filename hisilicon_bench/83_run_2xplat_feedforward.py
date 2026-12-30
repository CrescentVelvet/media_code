#!/usr/bin/env python3
"""按 split 分批并行调用 43_batch_b003.sh，复用已验证的 72/B003/B006 推理链。"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


def chunks(items: list[str], n: int) -> list[list[str]]:
    return [items[i::n] for i in range(min(n, len(items)))]


def run_chunk(batch_script: Path, repo: Path, ckpt: Path, config: Path,
              data_root: Path, out_root: Path, label: str, in_res: int,
              cases: list[str], force: bool, log_path: Path) -> tuple[int, float, str]:
    env = os.environ.copy()
    env.update({
        "REPO": str(repo),
        "CKPT": str(ckpt),
        "CONFIG": str(config),
        "DATA_ROOT": str(data_root),
        "OUT_ROOT": str(out_root),
        "LABEL": label,
        "IN_RES": str(in_res),
        "TGT_RES": "704",
        "CASES": " ".join(cases),
        "FORCE": "1" if force else "0",
        "PYTHONUNBUFFERED": "1",
    })
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(
            ["bash", str(batch_script)], cwd=batch_script.parent.parent,
            env=env, stdout=fh, stderr=subprocess.STDOUT,
        )
    return proc.returncode, time.perf_counter() - t0, log_path.name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, type=Path)
    ap.add_argument("--out-root", required=True, type=Path,
                    help="模型输出根（下面自动分 B003/B006？不，调用方传模型根；本脚本使用 --model-subdir）")
    ap.add_argument("--model-subdir", required=True, help="B003 或 B006")
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--label", required=True)
    ap.add_argument("--in-res", required=True, type=int)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--batch-script", required=True, type=Path)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    prepared_root = Path(manifest["prepared_root"])
    model_root = args.out_root / args.model_subdir
    failures = []

    for split in ("object", "portrait"):
        cases = [c["case_id"] for c in manifest["cases"] if c["split"] == split]
        if not cases:
            continue
        parts = chunks(cases, max(1, args.workers))
        print(f"🚀 {args.model_subdir}/{split}: {len(cases)} 例，拆 {len(parts)} 个 worker，"
              f"label={args.label}, in_res={args.in_res}")
        with ThreadPoolExecutor(max_workers=len(parts)) as ex:
            futs = {}
            for wi, part in enumerate(parts):
                log = model_root / split / "logs" / f"worker_{wi:02d}.log"
                fut = ex.submit(
                    run_chunk, args.batch_script.resolve(), args.repo.resolve(),
                    args.ckpt.resolve(), args.config.resolve(),
                    prepared_root / split, model_root / split, args.label,
                    args.in_res, part, args.force, log,
                )
                futs[fut] = (wi, part)
            for fut in as_completed(futs):
                wi, part = futs[fut]
                rc, dt, log_name = fut.result()
                print(f"  {'✅' if rc == 0 else '❌'} {split} worker {wi}: "
                      f"n={len(part)} rc={rc} {dt:.1f}s → {log_name}")
                if rc != 0:
                    failures.append((split, wi, rc, log_name))

    if failures:
        sys.exit(f"❌ {args.model_subdir} 有 worker 失败: {failures}")
    print(f"🎉 {args.model_subdir} 批处理结束 → {model_root}")


if __name__ == "__main__":
    main()
