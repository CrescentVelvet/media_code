# -*- coding: utf-8 -*-
"""collect_freeze_manifest.py —— 代码/配置冻结留档（执行计划「代码/配置冻结」关）。

收集：三份上游仓 commit 与工作区脏文件、media_code commit、适配补丁/重建文件与
生效 YAML 的 SHA256、训练/渲染 env 关键包版本、关键权重文件 SHA256。
输出 JSON（默认 stdout 或 --out）。在服务器以登录节点权限运行，只读。

用法（服务器）：
  python collect_freeze_manifest.py --out stage1_runs/preflight/code_freeze_manifest.json
"""
import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys

MEDIA_CODE = "/data/00950754/code/media_code"
FS_DIR = os.path.join(MEDIA_CODE, "finesplat")


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def git_state(repo):
    if not os.path.isdir(repo):
        return {"error": "missing"}
    head = subprocess.run(["git", "log", "-1", "--format=%H %s"], cwd=repo,
                          capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=repo,
                           capture_output=True, text=True).stdout.strip()
    return {"path": repo, "commit": head,
            "dirty_files": [l for l in dirty.splitlines() if l]}


def pkg_version(env_python, pkg):
    try:
        out = subprocess.run([env_python, "-c",
                              f"import {pkg}; print(getattr({pkg}, '__version__', 'n/a'))"],
                             capture_output=True, text=True, timeout=60)
        return out.stdout.strip() or out.stderr.strip().splitlines()[-1][:200]
    except Exception as e:
        return f"error: {e}"


def file_record(path):
    p = pathlib.Path(path)
    if not p.is_file():
        return {"path": path, "missing": True}
    return {"path": path, "size": p.stat().st_size, "sha256": sha256(str(p))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    ap.add_argument("--hash-weights", action="store_true",
                    help="也计算大权重文件 SHA256（~12GB，约 1-2 分钟）")
    args = ap.parse_args()

    m = {"collected_at": subprocess.run(["date", "-Is"], capture_output=True,
                                        text=True).stdout.strip(),
         "host": os.uname().nodename}

    m["repos"] = {
        "FineSplat": git_state("/data/00950754/repos/FineSplat"),
        "MVP": git_state("/data/00950754/repos/MVP"),
        "2Xplat": git_state("/data/00950754/repos/2Xplat"),
        "media_code": git_state(MEDIA_CODE),
    }

    m["patches"] = {}
    for rel in ("patches/2xplat_stage1c_offset.patch",
                "patches/2xplat_stage1_resume.patch",
                "mvp_offset.py", "stage1ab_setup.py", "stage1c_setup.py",
                "stage1_resume_wrapper.sh", "23_prepare_dl3dv.py",
                "audit_dl3dv_coverage.py", "compare_resume_ckpts.py",
                "test_stage1ab_preprocess.py", "test_stage1c_intrinsic_grad.py"):
        m["patches"][rel] = file_record(os.path.join(FS_DIR, rel))

    m["configs"] = {}
    for rel in ("configs/stage1/stage1.server.yaml",
                "configs/stage1/app_backbone_pretrain.server.yaml",
                "configs/stage1/app_backbone_finetune.server.yaml"):
        m["configs"][rel] = file_record(os.path.join(FS_DIR, rel))

    m["envs"] = {
        "finesplat": {p: pkg_version("/data/00950754/envs/finesplat/bin/python", p)
                      for p in ("torch", "gsplat", "numpy")},
        "mvp": {p: pkg_version("/data/00950754/envs/mvp/bin/python", p)
                for p in ("torch", "gsplat", "numpy")},
        "twoxplat": {p: pkg_version("/data/00950754/envs/twoxplat/bin/python", p)
                     for p in ("torch", "gsplat", "numpy")},
    }

    if args.hash_weights:
        m["weights"] = {
            "da3_giant": file_record("/data/00950754/weights/da3_giant.safetensors"),
            "official_stage1": file_record(
                "/data/00950754/repos/FineSplat/pretrained_weights/train/stage1_224res.pt"),
        }
    else:
        m["weights"] = {"note": "未带 --hash-weights，大文件 hash 跳过"}

    txt = json.dumps(m, ensure_ascii=False, indent=1)
    if args.out:
        pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.out).write_text(txt + "\n", encoding="utf-8")
        print(f"-> {args.out}")
    else:
        print(txt)


if __name__ == "__main__":
    main()
