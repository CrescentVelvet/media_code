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

# 2026-12-02 「干净副本重建」关：路径全部可覆盖，才能对重建副本生成同结构清单
# 与现网工作副本做逐文件对拍（旧版写死服务器路径，无法用于别的副本）。
DEF_MEDIA_CODE = "/data/00950754/code/media_code"
DEF_FS_DIR = os.path.join(DEF_MEDIA_CODE, "finesplat")
DEF_REPO_ROOTS = {
    "FineSplat": "/data/00950754/repos/FineSplat",
    "MVP": "/data/00950754/repos/MVP",
    "2Xplat": "/data/00950754/repos/2Xplat",
}

MEDIA_CODE = DEF_MEDIA_CODE
FS_DIR = DEF_FS_DIR
REPO_ROOTS = dict(DEF_REPO_ROOTS)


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
    # 2026-12-02「干净副本重建」关：允许指向重建副本，生成同结构清单做对拍
    ap.add_argument("--finesplat-root", default=DEF_REPO_ROOTS["FineSplat"])
    ap.add_argument("--mvp-root", default=DEF_REPO_ROOTS["MVP"])
    ap.add_argument("--twoxplat-root", default=DEF_REPO_ROOTS["2Xplat"])
    ap.add_argument("--media-code", default=DEF_MEDIA_CODE)
    ap.add_argument("--media-code-finesplat", default="",
                    help="默认 <media-code>/finesplat；重建副本可用独立清单目录")
    ap.add_argument("--label", default="live", help="清单标签（live / fresh），便于对拍识别")
    args = ap.parse_args()

    global MEDIA_CODE, FS_DIR
    MEDIA_CODE = args.media_code
    FS_DIR = args.media_code_finesplat or os.path.join(MEDIA_CODE, "finesplat")
    REPO_ROOTS.update({"FineSplat": args.finesplat_root,
                       "MVP": args.mvp_root,
                       "2Xplat": args.twoxplat_root})

    m = {"label": args.label,
         "collected_at": subprocess.run(["date", "-Is"], capture_output=True,
                                        text=True).stdout.strip(),
         "host": os.uname().nodename}

    m["repos"] = {k: git_state(v) for k, v in REPO_ROOTS.items()}
    m["repos"]["media_code"] = git_state(MEDIA_CODE)

    m["patches"] = {}
    for rel in ("patches/2xplat_stage1c_offset.patch",
                "patches/2xplat_stage1_resume.patch",
                # 2026-12-02 补漏：grad-ckpt 补丁此前未入清单，但它决定 1-c 能否
                # 在官方 batch 下不 OOM（数学无损），属于必须冻结的部署产物。
                "patches/2xplat_da3_grad_ckpt.patch",
                "mvp_offset.py", "stage1ab_setup.py", "stage1c_setup.py",
                "stage1_resume_wrapper.sh", "23_prepare_dl3dv.py",
                "audit_dl3dv_coverage.py", "compare_resume_ckpts.py",
                "test_stage1ab_preprocess.py", "test_stage1c_intrinsic_grad.py",
                # 2026-12-02 再审 W0：新增的补丁/判定/部署文件必须进冻结清单，
                # 否则「按清单重建」得不到本次已验证状态。
                "fix_ema_resume.py", "patch_stop_cap.py",
                "verify_ema_restore_instant.py", "stage1_deploy.py",
                "evaluate_stage1.py", "test_eval_negatives.py",
                "recheck_existing_eval.py", "pin_monitor31.py",
                # 2026-12-02 干净副本重建关：对拍器与协议清单同样决定「重建结论」，
                # 不冻结它们，就无法复现本次 PASS 的判定方式。
                "freeze_rebuild_verify.py", "monitor31_scenes.txt",
                "protocols/monitor31.md"):
        m["patches"][rel] = file_record(os.path.join(FS_DIR, rel))

    # 训练侧生效源码：记录 SHA + 补丁标记在位情况（清单要能证明"这两个文件
    # 就是被验证过的版本"，而不只是 media_code 里脚本的版本）
    m["trainers"] = {}
    for name, path, marks in (
        ("MVP/train_stage3.py", os.path.join(REPO_ROOTS["MVP"], "train_stage3.py"),
         ("[stage1-repro]", "[stage1c-w5]")),
        ("MVP/training_utils.py", os.path.join(REPO_ROOTS["MVP"], "training_utils.py"),
         ("[stage1-repro]",)),
        ("2Xplat/src/commands/train.py",
         os.path.join(REPO_ROOTS["2Xplat"], "src/commands/train.py"),
         ("[stage1c]", "[stage1c-w5]")),
        ("2Xplat/src/utils/training_utils.py",
         os.path.join(REPO_ROOTS["2Xplat"], "src/utils/training_utils.py"),
         ("[stage1c]",)),
    ):
        rec = file_record(path)
        try:
            with open(path, encoding="utf-8") as f:
                src = f.read()
            rec["patch_markers"] = {mk: src.count(mk) for mk in marks}
            # EMA 覆盖修复的语义标记（fix_ema_resume 的 print 行）
            rec["ema_conditional"] = "keep EMA restored by auto_resume_job" in src
        except OSError as e:
            rec["patch_markers"] = {"error": str(e)}
        m["trainers"][name] = rec

    m["configs"] = {}
    for rel in ("configs/stage1/stage1.server.yaml",
                "configs/stage1/app_backbone_pretrain.server.yaml",
                "configs/stage1/app_backbone_finetune.server.yaml"):
        m["configs"][rel] = file_record(os.path.join(FS_DIR, rel))

    # 2026-12-02「干净副本重建」关：数据清单是 setup 的可重建产物，也是训练数据范围
    # 的身份。只记行数不够——要能证明重建副本拿到的是同一份 10347 行清单。
    m["data_lists"] = {}
    for rel, root in (("MVP/data/dl3dv_train.txt", REPO_ROOTS["MVP"]),
                      ("2Xplat/src/data/dl3dv_train.txt", REPO_ROOTS["2Xplat"])):
        p = os.path.join(root, rel.split("/", 1)[1])
        rec = file_record(p)
        try:
            with open(p, encoding="utf-8") as f:
                rec["lines"] = sum(1 for ln in f if ln.strip())
        except OSError:
            pass
        m["data_lists"][rel] = rec

    # 2026-12-02「干净副本重建」关：FineSplat 在服务器是非 git 解压部署，
    # 只能靠关键文件 SHA256 冻结。干净副本从 GitHub 同 commit 克隆后，
    # 用这一段与现网解压副本对拍，才能证明「重建得到同一份推理/训练源码」。
    m["finesplat_sources"] = {}
    for rel in ("src/model/stage1.py",
                "src/commands/train_finesplat.py",
                "src/commands/inference_finesplat.py",
                "src/commands/eval_prune.py",
                "src/datasets/dataset.py",
                "src/model/gaussians.py",
                "src/data/DL3DV/train_scenes.txt",
                "src/data/DL3DV/test_scenes.txt",
                "src/data/DL3DV/eval_ctx6_tgt8.json",
                "src/data/DL3DV/eval_ctx12_tgt8.json"):
        m["finesplat_sources"][rel] = file_record(
            os.path.join(REPO_ROOTS["FineSplat"], rel))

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
