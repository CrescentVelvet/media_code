# -*- coding: utf-8 -*-
"""stage1c_setup.py —— 服务器幂等部署 FineSplat Stage-1 1-c 段（2Xplat 侧）适配。

做四件事（全部幂等，可重复执行）：
1. 克隆 2Xplat 公开仓（含 submodule）到指定根目录（如已存在则校验）。
2. 应用 finesplat/patches/2xplat_stage1c_offset.patch（[stage1c] 标记已存在则跳过；
   锚点不符会 git apply 失败而非静默错改）。
3. 生成 2Xplat 数据清单 src/data/dl3dv_train.txt（逐行 scene JSON 绝对路径，与 MVP
   清单同格式，直接复制 1-a/1-b 已生成的清单）。
4. 写 api_keys.yaml 占位（wandb 离线，仅过 init 断言）。

用法（服务器）：
  python3 /data/00950754/code/media_code/finesplat/stage1c_setup.py \
      --xplat-root /data/00950754/repos/2Xplat \
      --media-code-finesplat /data/00950754/code/media_code/finesplat \
      --mvp-data-txt /data/00950754/repos/MVP/data/dl3dv_train.txt
"""
import argparse
import os
import shutil
import subprocess
import sys

XPLAT_REPO = "https://github.com/HwasikJeong/2Xplat.git"
MARKER = "[stage1c]"


def run(cmd, **kw):
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True, **kw)


def ensure_repo(root):
    if os.path.isdir(os.path.join(root, "src", "model")):
        head = subprocess.run(["git", "log", "--oneline", "-1"], cwd=root,
                              capture_output=True, text=True).stdout.strip()
        print(f"2Xplat 已存在: {root} ({head})")
        return
    os.makedirs(os.path.dirname(root.rstrip("/")), exist_ok=True)
    run(["git", "clone", "--recurse-submodules", XPLAT_REPO, root])


def apply_patch(root, patch_path):
    model_py = os.path.join(root, "src", "model", "model.py")
    src = open(model_py, encoding="utf-8").read()
    if MARKER in src:
        print(f"补丁标记 {MARKER} 已存在，跳过 apply")
        return
    run(["git", "apply", "--check", patch_path], cwd=root)
    run(["git", "apply", patch_path], cwd=root)
    assert MARKER in open(model_py, encoding="utf-8").read(), "apply 后仍未见标记"
    print("补丁已应用")


def apply_resume_patch(root, patch_path):
    """2026-12-02 复审补丁：auto_resume fail-fast + EMA 恢复（[stage1c] 标记）。"""
    tu = os.path.join(root, "src", "utils", "training_utils.py")
    src = open(tu, encoding="utf-8").read()
    if "[stage1c] 传入则恢复 ckpt 内 EMA" in src:
        print("resume 补丁标记已存在，跳过 apply")
        return
    run(["git", "apply", "--check", patch_path], cwd=root)
    run(["git", "apply", patch_path], cwd=root)
    assert "[stage1c]" in open(tu, encoding="utf-8").read(), "apply 后仍未见标记"
    print("resume 补丁已应用")


def apply_grad_ckpt_patch(root, patch_path):
    """2026-12-02 P1 补丁：官方 grad_checkpoint_every 接线（[stage1c] 标记）。

    2Xplat 把 FineSplat 的 DA3 梯度检查点机制注释成死代码、model.py 未接线，
    导致官方 batch 单卡必 OOM；补丁把实现补回官方语义（数学无损）。
    """
    model_py = os.path.join(root, "src", "model", "model.py")
    src = open(model_py, encoding="utf-8").read()
    if "self.grad_ckpt_every = (" in src:
        print("grad-ckpt 补丁标记已存在，跳过 apply")
        return
    run(["git", "apply", "--check", patch_path], cwd=root)
    run(["git", "apply", patch_path], cwd=root)
    assert "grad_ckpt_every" in open(model_py, encoding="utf-8").read(), "apply 后仍未见标记"
    print("grad-ckpt 补丁已应用")


def install_data_list(root, mvp_data_txt, check=False):
    dst_dir = os.path.join(root, "src", "data")
    dst = os.path.join(dst_dir, "dl3dv_train.txt")
    if check:
        same = (os.path.isfile(dst) and os.path.isfile(mvp_data_txt)
                and open(dst, encoding="utf-8").read() == open(mvp_data_txt, encoding="utf-8").read())
        n = sum(1 for line in open(dst, encoding="utf-8") if line.strip()) if os.path.isfile(dst) else 0
        print(f"{'✅' if same else '❌'} 数据清单与 MVP 一致: {dst}（{n} 场景）")
        return same
    os.makedirs(dst_dir, exist_ok=True)
    shutil.copyfile(mvp_data_txt, dst)
    n = sum(1 for line in open(dst, encoding="utf-8") if line.strip())
    print(f"数据清单 {dst}: {n} 场景")
    return True


def write_api_keys(root, check=False):
    dst = os.path.join(root, "src", "configs", "api_keys.yaml")
    if check:
        ok = os.path.isfile(dst)
        print(f"{'✅' if ok else '❌'} api_keys 占位: {dst}")
        return ok
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        with open(dst, "w", encoding="utf-8", newline="\n") as f:
            f.write("wandb: offline-placeholder\n")
    print(f"api_keys 占位: {dst}")
    return True


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--xplat-root", required=True)
    ap.add_argument("--media-code-finesplat", default=here)
    ap.add_argument("--mvp-data-txt", required=True,
                    help="1-a/1-b 已生成的逐行 scene JSON 清单（绝对路径格式）")
    ap.add_argument("--check", action="store_true", help="只核验不修改（审计重建副本用）")
    args = ap.parse_args()

    patch_path = os.path.join(args.media_code_finesplat, "patches",
                              "2xplat_stage1c_offset.patch")
    assert os.path.isfile(patch_path), f"补丁不存在: {patch_path}"
    resume_patch = os.path.join(args.media_code_finesplat, "patches",
                                "2xplat_stage1_resume.patch")
    assert os.path.isfile(resume_patch), f"补丁不存在: {resume_patch}"
    grad_ckpt_patch = os.path.join(args.media_code_finesplat, "patches",
                                   "2xplat_da3_grad_ckpt.patch")
    assert os.path.isfile(grad_ckpt_patch), f"补丁不存在: {grad_ckpt_patch}"

    if args.check:
        ok = True
        model_py = os.path.join(args.xplat_root, "src", "model", "model.py")
        tu = os.path.join(args.xplat_root, "src", "utils", "training_utils.py")
        for path, mark, desc in (
            (model_py, MARKER, "1-c offset 补丁"),
            (tu, "[stage1c] 传入则恢复 ckpt 内 EMA", "resume 补丁"),
            (model_py, "self.grad_ckpt_every = (", "grad-ckpt 补丁"),
        ):
            hit = os.path.isfile(path) and mark in open(path, encoding="utf-8").read()
            print(f"{'✅' if hit else '❌'} {desc}: {path}")
            ok &= hit
        ok &= install_data_list(args.xplat_root, args.mvp_data_txt, check=True)
        ok &= write_api_keys(args.xplat_root, check=True)
        print("== 1-c check 通过 ==" if ok else "== 1-c 存在未就绪项 ==")
        sys.exit(0 if ok else 1)

    ensure_repo(args.xplat_root)
    apply_patch(args.xplat_root, patch_path)
    apply_resume_patch(args.xplat_root, resume_patch)
    apply_grad_ckpt_patch(args.xplat_root, grad_ckpt_patch)
    install_data_list(args.xplat_root, args.mvp_data_txt)
    write_api_keys(args.xplat_root)
    print("\n🎉 1-c 部署完成。剩余前置：da3_giant.safetensors、1-b 85K ckpt、"
          "2Xplat 依赖包（在 mvp env 基础上补装 2Xplat/requirements.txt 差异项）")


if __name__ == "__main__":
    main()
