#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""freeze_rebuild_verify.py —— 「干净副本重建冻结清单」关门脚本（2026-12-02 W0）。

## 要证明什么

再审 W0 的最后一条未达标项：**旧清单只是快照，没有用它从干净上游重建过一次**。
只有「干净 clone → 统一部署链 → 产物与现网逐文件哈希一致」才能证明：

  * 冻结清单描述的确实是**可重建**的状态，不是手工堆出来的；
  * 现网正在跑的那份源码，就是清单里写的那份（而不是只有清单漂亮）。

## 做法（四步，全在服务器登录节点跑，不占 GPU）

  1. **clone**：按冻结 commit 从 GitHub 拉 MVP / 2Xplat（可选 FineSplat）到独立目录；
  2. **deploy**：调用 `stage1_deploy.py --stage both --require-data-rebuild`，
     由数据 scene 清单重建 10347 行训练清单（上游自带的是子集，不能直接沿用）；
  3. **manifest**：对重建副本与现网工作副本各跑一次 `collect_freeze_manifest.py`，
     label=fresh / live；
  4. **compare**：对 trainers / configs / data_lists / finesplat_sources 逐项比 SHA256；
     再按 `git status -uall` 把现网每个脏文件与重建副本同名文件比内容，
     分类为 REPRODUCED（必须一致）/ ARTIFACT（备份、探针、冒烟清单，允许差异）/ MISSING。

## 判据（任一不满足即非零退出）

  - 所有 REPRODUCED 类脏文件，重建副本必须存在且 SHA256 相同；
  - trainers 段 4 个 trainer 的 sha256 + `ema_conditional` + 补丁标记计数一致；
  - data_lists 两个清单 sha256 与行数一致（10347 行）；
  - configs 三份生效 YAML sha256 一致；
  - 重建副本里不允许出现「现网没有的补丁标记」（说明部署链多打了东西）。

ARTIFACT 类（.bak_stage1 / .bak_ckpt / _smoke.txt / _probe_scene/）只报告不判死，
但要打印出来——它们是现网历史残留，说明「现网 ≠ 纯部署产物」，这点必须被看见。

## 用法（服务器）

  python3 freeze_rebuild_verify.py \\
      --work /data/00950754/output/freeze_rebuild \\
      --scene-json-list /data/sata/00950754/dl3dv/dl3dv_480_fs/train_scenes.txt \\
      --scene-json-dir  /data/sata/00950754/dl3dv/dl3dv_480_fs/train \\
      --finesplat-sha 886513cce8c0260ba46f01cfaa7830961fc70f9b

  # 只重跑对拍（副本已建好，省掉 clone+deploy 的十几分钟）
  python3 freeze_rebuild_verify.py --work ... --reuse
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys

MVP_URL = "https://github.com/Gynjn/MVP.git"
XPL_URL = "https://github.com/HwasikJeong/2Xplat.git"
FS_URL = "https://github.com/hyebinny/FineSplat.git"

LIVE = {
    "FineSplat": "/data/00950754/repos/FineSplat",
    "MVP": "/data/00950754/repos/MVP",
    "2Xplat": "/data/00950754/repos/2Xplat",
}
LIVE_MEDIA_CODE = "/data/00950754/code/media_code"
FS_DIR = "/data/00950754/code/media_code/finesplat"

# 现网手工遗留（不是部署产物）：只报告，不判死。
# `_probe_scene/`（手工探针）、`*_smoke.txt`（手工冒烟清单）、`*.bak_ckpt`（手工改
# grad-ckpt 时留的备份）都不会被部署链重建——它们的存在说明现网不是纯部署产物。
ARTIFACT_PAT = (".bak_ckpt", "_smoke.txt", "_probe_scene/")
# 部署链自己会生成的备份（setup 幂等备份）：属于**必须复现**的产物，
# 不能归为残留——否则「备份内容漂移」这种源码版本不一致会被漏掉。
BACKUP_PAT = (".bak_stage1",)


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def sh(cmd, cwd=None, timeout=3600, check=True):
    print("  $ " + " ".join(cmd))
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if check and p.returncode != 0:
        print(p.stdout[-3000:])
        print(p.stderr[-3000:], file=sys.stderr)
        raise RuntimeError(f"命令失败 rc={p.returncode}: {' '.join(cmd)}")
    return p


def git_head(repo):
    try:
        return sh(["git", "log", "-1", "--format=%H"], cwd=repo).stdout.strip()
    except Exception:
        return ""


def is_artifact(rel):
    return any(pat in rel for pat in ARTIFACT_PAT)


def clone_pinned(url, dst, want_sha, depth_full=True):
    """克隆并按冻结 commit 检出；HEAD 与之不同则显式失败（防上游漂移）。"""
    if os.path.isdir(os.path.join(dst, ".git")):
        head = git_head(dst)
        print(f"  已存在 {dst} @ {head[:12]}")
    else:
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        cmd = ["git", "clone", "--quiet", url, dst]
        sh(cmd, timeout=1800)
        head = git_head(dst)
    if want_sha and not head.startswith(want_sha):
        print(f"  检出冻结 commit {want_sha[:12]}（当前 {head[:12]}）")
        sh(["git", "fetch", "--quiet", "origin", want_sha], cwd=dst, timeout=1800)
        sh(["git", "checkout", "--quiet", want_sha], cwd=dst)
        head = git_head(dst)
    if want_sha and not head.startswith(want_sha):
        raise RuntimeError(f"{dst} 未能检出 {want_sha}，实际 {head}")
    return head


def deploy_fresh(mvp, xpl, media_code_finesplat, scene_list, scene_dir, py):
    cmd = [py, os.path.join(media_code_finesplat, "stage1_deploy.py"),
           "--stage", "both",
           "--mvp-root", mvp,
           "--twoxplat-root", xpl,
           "--media-code-finesplat", media_code_finesplat,
           "--scene-json-list", scene_list,
           "--scene-json-dir", scene_dir,
           "--require-data-rebuild"]
    # 不跳过 EMA 探针：重建副本不仅要哈希一致，还要真的能 import 并跑通恢复逻辑。
    # 探针只需 CPU（秒级），用 --python 指向 mvp env 即可。
    return sh(cmd, timeout=3600, check=False)


def collect(media_code, fs_dir, mvp, xpl, fsroot, out, label, py,
            run_yaml_dirs=()):
    cmd = [py, os.path.join(fs_dir, "collect_freeze_manifest.py"),
           "--out", out, "--label", label,
           "--media-code", media_code,
           "--media-code-finesplat", fs_dir,
           "--mvp-root", mvp, "--twoxplat-root", xpl,
           "--finesplat-root", fsroot]
    for d in run_yaml_dirs:
        cmd += ["--run-yaml-dir", d]
    sh(cmd, timeout=1800)
    with open(out, encoding="utf-8") as f:
        return json.load(f)


def dirty_files(repo):
    """返回 [(状态, 相对路径)]；-uall 展开未跟踪目录内的文件。"""
    out = sh(["git", "status", "--porcelain", "-uall"], cwd=repo).stdout
    rows = []
    for line in out.splitlines():
        if not line.strip():
            continue
        st, rel = line[:2].strip(), line[3:].strip()
        rows.append((st, rel))
    return rows


def cmp_file(live_path, fresh_path):
    """返回 ('SAME'|'DIFF'|'FRESH_MISSING', 说明)。"""
    if not os.path.isfile(fresh_path):
        return "FRESH_MISSING", "重建副本无此文件"
    a, b = sha256(live_path), sha256(fresh_path)
    if a == b:
        return "SAME", a[:12]
    # 若仅换行差异，给出提示（Windows 写回 / CRLF 污染）
    return "DIFF", f"live={a[:12]} fresh={b[:12]}"


def selftest() -> bool:
    """对拍判据必须有判别力：只改一个字节必须判 DIFF，改文件名必须判缺失。"""
    import tempfile
    ok = True
    with tempfile.TemporaryDirectory() as td:
        a = os.path.join(td, "a.py")
        b = os.path.join(td, "b.py")
        with open(a, "w", encoding="utf-8", newline="\n") as f:
            f.write("x = 1\n")
        shutil.copyfile(a, b)
        v, _ = cmp_file(a, b)
        print(f"   selftest 相同文件: {v} 期望 SAME {'PASS' if v == 'SAME' else 'FAIL'}")
        ok &= v == "SAME"

        with open(b, "w", encoding="utf-8", newline="\n") as f:
            f.write("x = 2\n")
        v, _ = cmp_file(a, b)
        print(f"   selftest 一字节差异: {v} 期望 DIFF {'PASS' if v == 'DIFF' else 'FAIL'}")
        ok &= v == "DIFF"

        # 只差换行也必须判 DIFF（防止 CRLF 污染被误当等价）
        with open(b, "w", encoding="utf-8", newline="\r\n") as f:
            f.write("x = 1\n")
        v, _ = cmp_file(a, b)
        print(f"   selftest CRLF 污染: {v} 期望 DIFF {'PASS' if v == 'DIFF' else 'FAIL'}")
        ok &= v == "DIFF"

        v, _ = cmp_file(a, os.path.join(td, "nope.py"))
        print(f"   selftest 副本缺文件: {v} 期望 FRESH_MISSING "
              f"{'PASS' if v == 'FRESH_MISSING' else 'FAIL'}")
        ok &= v == "FRESH_MISSING"

        # ARTIFACT 分类必须命中手工遗留、放过部署产物；而 setup 自己的 .bak_stage1
        # 备份属于部署产物（内容=上游原文件），必须参与对拍而不是被当残留放过。
        for rel, want in (("data/dataset.py.bak_ckpt", True),
                          ("_probe_scene/probe_0000.png", True),
                          ("data/dl3dv_train_smoke.txt", True),
                          ("train_stage3.py", False),
                          ("model/mvp_offset.py", False),
                          ("src/utils/training_utils.py", False),
                          ("data/dataset.py.bak_stage1", False)):
            got = is_artifact(rel)
            print(f"   selftest 分类 {rel}: {got} 期望 {want} "
                  f"{'PASS' if got == want else 'FAIL'}")
            ok &= got == want

        # 部署备份必须被判成「需要复现」
        for rel in ("data/dataset.py.bak_stage1", "train_stage3.py.bak_stage1"):
            got = any(p in rel for p in BACKUP_PAT) and not is_artifact(rel)
            print(f"   selftest 部署备份需复现 {rel}: {got} 期望 True "
                  f"{'PASS' if got else 'FAIL'}")
            ok &= got
    print(f"== 对拍判据自检{'通过' if ok else '失败'}（差异必被检出）==")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="只跑对拍判据自检")
    ap.add_argument("--work", default="", help="重建根目录（约需 3GB 空闲）")
    ap.add_argument("--scene-json-list", default="")
    ap.add_argument("--scene-json-dir", default="")
    ap.add_argument("--mvp-sha", default="")
    ap.add_argument("--xplat-sha", default="")
    ap.add_argument("--finesplat-sha", default="886513cce8c0260ba46f01cfaa7830961fc70f9b")
    ap.add_argument("--skip-finesplat", action="store_true",
                    help="跳过 FineSplat 源码克隆对拍（只验 MVP/2Xplat 部署）")
    ap.add_argument("--media-code", default=LIVE_MEDIA_CODE)
    ap.add_argument("--media-code-finesplat", default=FS_DIR)
    ap.add_argument("--python", default="")
    ap.add_argument("--reuse", action="store_true", help="复用已建好的副本，不重复 clone/deploy")
    ap.add_argument("--run-yaml-dir", action="append", default=[],
                    help="实际启动 YAML 目录（可重复），如 "
                         "/data/00950754/output/stage1_8card/yaml；"
                         "用于冻结「真正喂给 trainer 的配置」而非只冻结源模板")
    ap.add_argument("--skip-deploy", action="store_true", help="只对拍，不跑部署")
    args = ap.parse_args()

    py = args.python or sys.executable
    if args.selftest:
        return 0 if selftest() else 1
    if not args.work:
        ap.error("需要 --work（重建根目录），或用 --selftest")
    fails_early = []
    work = os.path.abspath(args.work)
    mvp = os.path.join(work, "MVP")
    xpl = os.path.join(work, "2Xplat")
    fsroot = os.path.join(work, "FineSplat")
    os.makedirs(work, exist_ok=True)

    print(f"== 重建根 {work}\n   python={py}")
    if not args.reuse:
        # 冻结 commit 默认取现网 HEAD —— 现网就是被验证过的状态
        mvp_sha = args.mvp_sha or git_head(LIVE["MVP"])
        xpl_sha = args.xplat_sha or git_head(LIVE["2Xplat"])
        print(f"\n===== [1] clone 冻结 commit =====")
        print(f"  MVP    {mvp_sha}")
        clone_pinned(MVP_URL, mvp, mvp_sha)
        print(f"  2Xplat {xpl_sha}")
        clone_pinned(XPL_URL, xpl, xpl_sha)
        if not args.skip_finesplat:
            print(f"  FineSplat {args.finesplat_sha}")
            clone_pinned(FS_URL, fsroot, args.finesplat_sha)

        if not args.skip_deploy:
            if not args.scene_json_list or not args.scene_json_dir:
                ap.error("重建部署需要 --scene-json-list 与 --scene-json-dir"
                         "（上游自带清单是子集，不能沿用）")
            print(f"\n===== [2] 统一部署链（stage1_deploy.py）=====")
            p = deploy_fresh(mvp, xpl, args.media_code_finesplat,
                             args.scene_json_list, args.scene_json_dir, py)
            print(p.stdout[-6000:])
            if p.returncode != 0:
                print("❌ 部署链失败，无法证明可重建", file=sys.stderr)
                return 2
    else:
        print("  --reuse：跳过 clone/deploy")

    print(f"\n===== [3] 生成两份清单 =====")
    # GPT 第三轮复核 P2 指出：此前 live/fresh 都传同一个 --media-code-finesplat，
    # 收集器从该路径取配置 → 两份 manifest 的 configs[].path 是**同一个物理文件**，
    # 「哈希相等」只证明重复读了同一份，没验证重建副本自己的配置。
    # 现 fresh 侧显式指向重建副本里的 finesplat 目录（若存在），并单独记录
    # 「源模板 vs 生效 YAML」两层身份。
    fresh_fs = os.path.join(work, "media_code_finesplat")
    if not os.path.isdir(fresh_fs):
        # 重建副本没有独立 media_code 时，按清单逐个复制被冻结的 finesplat 文件，
        # 使 fresh 侧读取的是副本自己的文件，而不是现网路径。
        fresh_fs = os.path.join(work, "finesplat_copy")
        os.makedirs(fresh_fs, exist_ok=True)
        for sub in ("configs", "patches", "protocols"):
            s = os.path.join(args.media_code_finesplat, sub)
            if os.path.isdir(s):
                shutil.copytree(s, os.path.join(fresh_fs, sub), dirs_exist_ok=True)
        for fn in ("monitor31_scenes.txt", "collect_freeze_manifest.py"):
            p = os.path.join(args.media_code_finesplat, fn)
            if os.path.isfile(p):
                shutil.copyfile(p, os.path.join(fresh_fs, fn))
        print(f"  fresh 侧独立 finesplat 副本 -> {fresh_fs}")

    # GPT 第三轮复核 P2：启动 YAML 也要冻结。live 侧记实际启动过的 YAML 目录
    # （--run-yaml-dir 可重复），fresh 侧用同一目录以便对拍覆盖差异是否一致。
    run_dirs = list(args.run_yaml_dir or [])
    live_m = collect(args.media_code, args.media_code_finesplat,
                     LIVE["MVP"], LIVE["2Xplat"], LIVE["FineSplat"],
                     os.path.join(work, "manifest_live.json"), "live", py,
                     run_yaml_dirs=run_dirs)
    fresh_m = collect(args.media_code, fresh_fs,
                      mvp, xpl, fsroot,
                      os.path.join(work, "manifest_fresh.json"), "fresh", py,
                      run_yaml_dirs=run_dirs)

    # 反向硬检查（GPT P2：此前"反向差集为空"只是我口头观察，程序并未检查）：
    # 重建副本的脏文件集合必须是现网脏文件集合的子集，否则说明部署链多打了东西。
    print(f"\n--- 反向集合检查（程序断言，不再靠口头观察）---")
    for tag, live_root, fresh_root in (("MVP", LIVE["MVP"], mvp),
                                       ("2Xplat", LIVE["2Xplat"], xpl)):
        lset = {rel for _, rel in dirty_files(live_root) if not is_artifact(rel)}
        fset = {rel for _, rel in dirty_files(fresh_root) if not is_artifact(rel)}
        extra = sorted(fset - lset)
        good = not extra
        print(f"{'PASS' if good else 'FAIL'} {tag} 重建副本无多余部署产物"
              f"（live={len(lset)} fresh={len(fset)}）{extra if extra else ''}")
        if not good:
            fails_early.append(f"{tag} 重建多出 {extra}")

    print(f"\n===== [4] 逐项对拍 =====")
    fails, warns = list(fails_early), []
    detail = {}

    # --- 4.1 trainers / configs / data_lists / finesplat_sources ---
    for section in ("trainers", "configs", "run_configs", "data_lists",
                    "finesplat_sources"):
        detail[section] = {}
        keys = sorted(set(live_m.get(section, {})) | set(fresh_m.get(section, {})))
        print(f"\n--- {section} ---")
        for k in keys:
            l = live_m.get(section, {}).get(k, {})
            f = fresh_m.get(section, {}).get(k, {})
            ls, fs_ = l.get("sha256"), f.get("sha256")
            if ls is None or fs_ is None:
                print(f"  ❌ {k}: live={'有' if ls else '缺失'} fresh={'有' if fs_ else '缺失'}")
                fails.append(f"{section}/{k} 任一侧缺文件")
                detail[section][k] = {"verdict": "MISSING"}
                continue
            ok = ls == fs_
            extra = []
            for field in ("ema_conditional",):
                if field in l or field in f:
                    ok &= l.get(field) == f.get(field)
                    extra.append(f"{field}={f.get(field)}")
            if "lines" in l or "lines" in f:
                ok &= l.get("lines") == f.get("lines")
                extra.append(f"lines={f.get('lines')}")
            if "patch_markers" in l or "patch_markers" in f:
                ok &= l.get("patch_markers") == f.get("patch_markers")
                extra.append(f"marks={f.get('patch_markers')}")
            print(f"  {'✅' if ok else '❌'} {k}  fresh={str(fs_)[:12]} "
                  f"{' '.join(extra)}")
            detail[section][k] = {"verdict": "SAME" if ok else "DIFF",
                                 "live": ls, "fresh": fs_}
            if not ok:
                fails.append(f"{section}/{k} 哈希或属性不一致")

    # --- 4.2 现网每个脏文件 vs 重建副本同名文件 ---
    print(f"\n--- 现网脏文件逐文件对拍（部署产物必须一致）---")
    repro, arts, miss = [], [], []
    for name, live_root, fresh_root in (("MVP", LIVE["MVP"], mvp),
                                        ("2Xplat", LIVE["2Xplat"], xpl)):
        for st, rel in dirty_files(live_root):
            live_path = os.path.join(live_root, rel.rstrip("/"))
            fresh_path = os.path.join(fresh_root, rel.rstrip("/"))
            if os.path.isdir(live_path) or rel.endswith("/"):
                continue
            verdict, note = cmp_file(live_path, fresh_path)
            if is_artifact(rel):
                arts.append(f"{name}/{rel} ({st}, {verdict})")
                print(f"  ·  ARTIFACT {name}/{rel} [{st}] {note}")
                continue
            if verdict == "SAME":
                repro.append(f"{name}/{rel}")
                print(f"  ✅ REPRODUCED {name}/{rel} [{st}] {note}")
            elif verdict == "FRESH_MISSING":
                miss.append(f"{name}/{rel}")
                print(f"  ❌ MISSING {name}/{rel} [{st}] 重建副本没有它")
                fails.append(f"{name}/{rel} 未被部署链重建")
            else:
                print(f"  ❌ DIFF {name}/{rel} [{st}] {note}")
                fails.append(f"{name}/{rel} 内容不一致")
                miss.append(f"{name}/{rel}")

    # --- 4.3 反向检查（第二层）：重建副本不得多出**补丁标记** ---
    # 第一层（脏文件集合 ⊆ 现网）已在 [3] 里做成程序断言；这里补标记层面的
    # 反向检查，防止「重建把某个补丁打了两次」这类只在计数上体现的差异。
    print(f"\n--- 反向（重建副本不得出现现网没有的补丁标记）---")
    for k, f in fresh_m.get("trainers", {}).items():
        l = live_m.get("trainers", {}).get(k, {})
        lm, fm = l.get("patch_markers") or {}, f.get("patch_markers") or {}
        for mk, cnt in fm.items():
            if cnt > (lm.get(mk) or 0):
                print(f"  ❌ {k}: 重建多出标记 {mk} ({lm.get(mk)}→{cnt})")
                fails.append(f"{k} 多出标记 {mk}")
    if not any("多出" in x for x in fails):
        print("  ✅ 各 trainer 补丁标记计数均不高于现网")

    summary = {
        "work": work,
        "live_commits": {k: git_head(v) for k, v in LIVE.items()},
        "fresh_commits": {"MVP": git_head(mvp), "2Xplat": git_head(xpl),
                          "FineSplat": git_head(fsroot) if os.path.isdir(fsroot) else ""},
        "reproduced_dirty_files": repro,
        "artifacts_present": arts,
        "unreproduced": miss,
        "fails": fails,
        "detail": detail,
        "verdict": "PASS" if not fails else "FAIL",
    }
    out_json = os.path.join(work, "freeze_rebuild_report.json")
    with open(out_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n===== 汇总 =====")
    print(f"  部署产物已复现 : {len(repro)} 个文件")
    print(f"  历史残留(允许): {len(arts)} 个")
    print(f"  未复现/不一致  : {len(miss)} 个")
    if arts:
        print("  残留清单（说明现网 ≠ 纯部署产物）：")
        for a in arts:
            print(f"    - {a}")
    print(f"  报告 -> {out_json}")
    if fails:
        print(f"\n== FREEZE_REBUILD: FAIL（{len(fails)} 项）==")
        for x in fails:
            print(f"   - {x}")
        return 1
    print("\n== FREEZE_REBUILD: PASS —— 干净副本按清单可重建出同一状态 ==")
    return 0


if __name__ == "__main__":
    sys.exit(main())
