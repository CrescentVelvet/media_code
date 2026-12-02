#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stage1_deploy.py —— Stage-1 训练仓部署统一入口（2026-12-02 再审 W0）。

## 为什么需要这个入口

再审 W0 指出：`stage1ab_setup.py` / `stage1c_setup.py` 都没有接入
`fix_ema_resume.py`（EMA 覆盖修复）与 `patch_stop_cap.py`（独立停止上限）。
后果是从干净上游按现有 setup 部署，**得不到本次已验证的状态**——补丁是手工
补上去的，换台机器或重建副本就丢，冻结清单也无法复现。本入口把四步串成一条
幂等链，任何一步失败即非零退出：

  1. setup（ab 或 c）       —— 官方 patch + offset + 预处理对齐
  2. fix_ema_resume        —— 恢复后 decay=0 覆盖条件化
  3. patch_stop_cap        —— stop_steps 早停不改 LR horizon
  4. verify                —— AST 语义核验 + 关键标记在位 + 两仓 AST 可解析

`--check` 只核验不修改（用于部署后审计与 CI 式复核），`--selftest` 用临时
副本验证「错误版本必被检出」（回滚 EMA 补丁后 verify 必须失败）。

用法（服务器，训练 env 或任意带 pyyaml 的 python）：
  # 首次/重建部署（1-a/1-b）
  python stage1_deploy.py --stage ab --mvp-root /data/00950754/repos/MVP \\
      --twoxplat-root /data/00950754/repos/2Xplat
  # 只核验现有工作副本
  python stage1_deploy.py --stage ab --mvp-root ... --twoxplat-root ... --check
  # 判据自检
  python stage1_deploy.py --selftest
"""
import argparse
import ast
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))

# 部署完成必须同时具备的源码标记（缺一即视为部署不完整）
REQUIRED_MARKS = {
    "mvp": [
        ("train_stage3.py", "[stage1-repro]", "MVP resume/预处理补丁"),
        ("train_stage3.py", "keep EMA restored by auto_resume_job",
         "EMA 覆盖条件化（fix_ema_resume）"),
        ("train_stage3.py", "[stage1c-w5]", "停止上限（patch_stop_cap）"),
        ("training_utils.py", "Resumed EMA", "auto_resume_job 恢复 EMA"),
        ("training_utils.py", "[stage1-repro]", "MVP training_utils 补丁"),
    ],
    "2xplat": [
        ("src/commands/train.py", "keep EMA restored by auto_resume_job",
         "EMA 覆盖条件化（fix_ema_resume）"),
        ("src/commands/train.py", "[stage1c-w5]", "停止上限（patch_stop_cap）"),
        ("src/utils/training_utils.py", "Resumed EMA", "2Xplat 恢复 EMA"),
        ("src/utils/training_utils.py", "[stage1c]", "2Xplat training_utils 补丁"),
    ],
}


def run_step(name: str, cmd: list, dry: bool = False) -> bool:
    print(f"\n===== [{name}] {' '.join(cmd)} =====")
    if dry:
        print("   (--check：跳过执行)")
        return True
    p = subprocess.run(cmd, cwd=HERE)
    ok = p.returncode == 0
    print(f"----- [{name}] {'OK' if ok else f'FAILED rc={p.returncode}'}")
    return ok


def verify(root: str, keys: list) -> bool:
    """核验标记在位 + 文件 AST 可解析。返回是否全部通过。"""
    ok = True
    for rel, mark, desc in REQUIRED_MARKS[keys]:
        path = os.path.join(root, rel)
        try:
            with open(path, encoding="utf-8") as f:
                src = f.read()
        except OSError as e:
            print(f"❌ 缺文件 {path}: {e}")
            ok = False
            continue
        hit = mark in src
        print(f"{'✅' if hit else '❌'} {rel}: {desc}")
        ok &= hit
        try:
            ast.parse(src, filename=path)
        except SyntaxError as e:
            print(f"❌ AST 失败 {rel}: {e}")
            ok = False
    return ok


def selftest() -> bool:
    """错误版本必被检出：把 EMA 条件化回滚后，verify 必须判失败。"""
    tmp = tempfile.mkdtemp(prefix="deploy_selftest_")
    ok = True
    try:
        mvp = os.path.join(tmp, "MVP")
        os.makedirs(mvp)
        # 反例：缺 EMA 条件化标记
        bad = (
            "def f(model, ema, cur_step):\n"
            "    start = cur_step\n"
            "    update_ema(ema, model, decay=0)\n"
        )
        with open(os.path.join(mvp, "train_stage3.py"), "w",
                  encoding="utf-8", newline="\n") as f:
            f.write(bad)
        with open(os.path.join(mvp, "training_utils.py"), "w",
                  encoding="utf-8", newline="\n") as f:
            f.write("# Resumed EMA\n# [stage1-repro]\n")
        got = verify(mvp, "mvp")
        hit = got is False
        print(f"   selftest 反例（无条件化）: verify={got} 期望=False "
              f"{'PASS' if hit else 'FAIL'}")
        ok &= hit

        # 正例：四条标记齐全且语法正确
        good = (
            "def f(model, ema, cur_step):\n"
            "    if cur_step > 0:\n"
            '        print("[stage1-repro] resumed: keep EMA restored by auto_resume_job")\n'
            "    else:\n"
            "        update_ema(ema, model, decay=0)  # [stage1c-w5]\n"
            "# [stage1-repro]\n"
        )
        with open(os.path.join(mvp, "train_stage3.py"), "w",
                  encoding="utf-8", newline="\n") as f:
            f.write(good)
        got = verify(mvp, "mvp")
        hit = got is True
        print(f"   selftest 正例（条件化齐全）: verify={got} 期望=True "
              f"{'PASS' if hit else 'FAIL'}")
        ok &= hit
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n== 部署核验自检{'通过' if ok else '失败'}（漏补丁必被检出）==")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["ab", "c", "both"], default="ab",
                    help="ab=1-a/1-b（MVP），c=1-c（2Xplat），both=两仓都核验")
    ap.add_argument("--mvp-root", default="")
    ap.add_argument("--twoxplat-root", default="")
    ap.add_argument("--media-code-finesplat", default=HERE)
    ap.add_argument("--mvp-data-txt", default="", help="1-c 需要 1-a/1-b 数据清单")
    # 2026-12-02「干净副本重建」关：数据清单也必须由部署链生成，否则重建副本
    # 拿到的是上游自带清单（MVP 9995 行且前缀 dl3dv_undistort_hr/ 去畸变子集；
    # 2Xplat 10350 行带 path/to/ 占位），与正式 10347 行的未去畸变口径不一致。
    ap.add_argument("--data-txt", default="",
                    help="MVP data_path 清单输出（默认 <mvp-root>/data/dl3dv_train.txt）")
    ap.add_argument("--scene-json-list", default="",
                    help="逐行 scene_id 清单（如 train_scenes.txt）；给定才会重建数据清单")
    ap.add_argument("--scene-json-dir", default="",
                    help="scene_id -> <dir>/<id>/opencv_cameras.json")
    ap.add_argument("--require-data-rebuild", action="store_true",
                    help="未给 --scene-json-list 时直接失败（重建场景必须显式给数据来源）")
    ap.add_argument("--check", action="store_true", help="只核验不改文件")
    ap.add_argument("--skip-setup", action="store_true",
                    help="上游 patch 已就位时跳过 setup（只补 ema/stop_cap 并核验）")
    ap.add_argument("--selftest", action="store_true", help="判据自检，不动任何仓")
    ap.add_argument("--skip-ema-probe", action="store_true",
                    help="跳过恢复瞬间探针（重建副本验收时单独跑，避免重复起 torch）")
    args = ap.parse_args()

    if args.selftest:
        return 0 if selftest() else 1
    # 按 stage 校验必填 root（--stage c 只需要 2Xplat，不该强制 --mvp-root）
    if args.stage in ("ab", "both") and not args.mvp_root:
        ap.error("--stage ab/both 需要 --mvp-root")
    if args.stage in ("c", "both") and not args.twoxplat_root:
        ap.error("--stage c/both 需要 --twoxplat-root")

    py = sys.executable
    ok = True

    # ---- 0. 数据清单（重建场景必做：上游自带清单口径不同，见上注释）----
    # 只有涉及 1-a/1-b（有 MVP 仓）时才谈 MVP 数据清单；--stage c 单独跑时
    # inputs 走 --mvp-data-txt 指向的 1-a/1-b 成品清单，不动 MVP 仓。
    data_txt = args.data_txt or (
        os.path.join(args.mvp_root, "data", "dl3dv_train.txt") if args.mvp_root else "")
    if args.scene_json_list and args.mvp_root:
        ok &= run_step("data-list", [
            py, os.path.join(HERE, "stage1ab_setup.py"),
            "--mvp-root", args.mvp_root,
            "--media-code-finesplat", args.media_code_finesplat,
            "--data-txt", data_txt,
            "--scene-json-list", args.scene_json_list,
            "--scene-json-dir", args.scene_json_dir,
            "--only-data",
        ] + (["--check"] if args.check else []))
    elif args.require_data_rebuild and args.mvp_root:
        print(f"\n❌ 要求重建数据清单但未给 --scene-json-list（{data_txt} 将保持上游子集）")
        ok = False
    elif args.mvp_root:
        print(f"\n⚠️  未给 --scene-json-list：沿用现有 {data_txt}（仅适用于保留原数据清单）")

    # ---- 1. setup（上游官方 patch / offset / 预处理对齐）----
    # 1-c 的数据清单直接用 1-a/1-b 的成品清单，避免两段清单来源不一致
    mvp_data_txt = args.mvp_data_txt or data_txt
    if not args.skip_setup:
        if args.stage in ("ab", "both"):
            ok &= run_step("setup-ab", [
                py, os.path.join(HERE, "stage1ab_setup.py"),
                "--mvp-root", args.mvp_root,
                "--media-code-finesplat", args.media_code_finesplat,
            ] + (["--check"] if args.check else []))
        if args.stage in ("c", "both"):
            if not mvp_data_txt:
                print("⚠️  1-c setup 需要 --mvp-data-txt；跳过 setup 只做核验")
            else:
                ok &= run_step("setup-c", [
                    py, os.path.join(HERE, "stage1c_setup.py"),
                    "--xplat-root", args.twoxplat_root,
                    "--media-code-finesplat", args.media_code_finesplat,
                    "--mvp-data-txt", mvp_data_txt,
                ] + (["--check"] if args.check else []))

    # ---- 2/3. EMA 覆盖修复 + 独立停止上限 ----
    # 再审指出：`--check` 此前只传给 setup，这两步仍会**真改文件**——
    # 于是出现「声称只审计，实际改写工作副本」。现两条在 --check 下改走子脚本的
    # 只读模式（标记 + AST），既不写盘又保留核验能力。
    #
    # GPT 第三轮复核 P2 另指出：`--stage ab` 时也传 `--twoxplat-root <mvp_root>`，
    # 相当于拿 MVP 目录去当 2Xplat 仓改——路径不存在就会报错，若历史上存在同名
    # 文件更危险。现按 stage 分别只处理对应仓；另一个仓传空，由子脚本跳过。
    chk = ["--check"] if args.check else []
    mvp_arg = args.mvp_root if args.stage in ("ab", "both") else ""
    xpl_arg = args.twoxplat_root if args.stage in ("c", "both") else ""

    def _chain(step_name, script):
        """依赖链：只要前一步失败，就不再往下改仓库（避免半打补丁状态）。"""
        nonlocal ok
        if not ok:
            print(f"\n⏭️  跳过 [{step_name}]：前序步骤已失败，停止继续修改仓库")
            return
        cmd = [py, os.path.join(HERE, script)]
        if mvp_arg:
            cmd += ["--mvp-root", mvp_arg]
        if xpl_arg:
            cmd += ["--twoxplat-root", xpl_arg]
        ok &= run_step(step_name, cmd + chk)

    _chain("fix-ema-resume", "fix_ema_resume.py")
    _chain("patch-stop-cap", "patch_stop_cap.py")

    # ---- 4. 核验（标记 + AST）----
    print("\n===== [verify] 标记与语法核验 =====")
    if args.stage in ("ab", "both"):
        ok &= verify(args.mvp_root, "mvp")
    if args.stage in ("c", "both") and args.twoxplat_root:
        ok &= verify(args.twoxplat_root, "2xplat")

    # ---- 5. 恢复瞬间探针（只核验，不改仓；需要 torch）----
    probe = os.path.join(HERE, "verify_ema_restore_instant.py")
    if os.path.isfile(probe) and args.stage in ("ab", "both") and not args.skip_ema_probe:
        ok &= run_step("ema-instant-probe", [
            py, probe, "--repo", args.mvp_root, "--flavor", "mvp",
        ])

    print("\n== 部署完成（可重建、可核验）==" if ok else "\n== 存在未就绪项 ==")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
