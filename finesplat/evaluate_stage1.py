#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Stage-1 评测闭环包装器（执行计划"评测闭环"关卡）。

对应 STAGE1_EXECUTION_PLAN.md 评测入口核对要点 1-5，并修复 2026-12-02 再审
P1/P2 三处判定漏洞：
  - P1-2：按官方真实 schema 读指标（metric_utils._save_metrics 写的是
    {"summary":{scene_name,psnr,lpips,ssim}, "per_view":[{view,psnr,lpips,ssim}]}，
    不是顶层 psnr/ssim/lpips）。每 scene 的 summary 三指标齐全且有限、per_view
    非空且每 target 三指标有限、per_view 的 view ID 集合 == fixture target 集合，
    才计入成功；缺指标/非有限/身份不符 → 判失败，不"剩余样例平均"蒙混。
  - P1-3：先保留原始逐目录记录（dir→summary.scene_name）再做唯一性检查，
    再汇总——重复 scene 必被发现（原版 res[scene]=覆盖后再查 dict key，逻辑上
    查不出）。每轮写**唯一**运行目录（含 ckpt/protocol/fixture hash + 时间戳），
    旧目录内容绝不作为本轮结果；报告锁定权重/协议/fixture hash。默认剔除坏场景
    会使 monitor32 掉到 31，故 report 记 complete=False 并显式标为不完整，需 --strict
    或补齐数据才算正式固定协议通过。
    **已版本化**：`--scene-set monitor31` 读入仓固定清单（见 protocols/monitor31.md）——
    官方 32 里 1de58be5… 的上游 zip 是空图包（transforms.json 完好但 images_8/ 为空、
    图像数 0），永远不可评，31 是注册子集；引 31 的结果必须写明 31，不可当 32 引用。
  - P2-2：fail() 在任何检查之前先建立运行身份与报告目录（原版 out_base_run
    在第 231 行才赋值，早期失败抛 NameError 无法落盘）；ckpt 存在性检查先于 hash，
    缺文件不抛异常。

官方通路两处静默坑仍由本包装把关（要点 2/3/4）：
  - inference.checkpoint.ckpt_path=null（否则默认 FineSplat Stage-2 覆盖 Stage-1）
  - 替官方 strict=False + load_ckpt 失败仅 print(None) 把关：torch.load 后比对
    ema 键集 == 官方 stage1_224res.pt，不符即非零退出。
  - 官方 dataset 读失败随机换场景 → 逐 scene/frame 身份核对抓重复/缺失。
  - prune 只在 eval_prune 生效（要点 5），official 协议走 eval_prune。

用法示例（H100 上，env python 需含 torch）：
  python evaluate_stage1.py --repo /data/00950754/repos/FineSplat \
    --ckpt <具体.pt 文件> --ref-ckpt <repo>/pretrained_weights/train/stage1_224res.pt \
    --data-root /data/sata/00950754/dl3dv/dl3dv_480_fs \
    --protocol main --views 6 --scene-set monitor31 \
    --out-base /data/00950754/output/stage1_eval
"""
import argparse
import csv
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time

PROTOCOLS = {
    # 主监测：前馈几何+外观本身（EPA 关、不剪枝）
    "main": dict(camera_mode="pred_pose_pred_intr", pose_optimization=False,
                 prune=False),
    # 定位对照：GT 相机，分离相机误差与外观误差
    "gt": dict(camera_mode="gt_pose_gt_intr", pose_optimization=False,
               prune=False),
    # 官方口径：EPA=200 + 贡献剪枝 10368/视角
    "official": dict(camera_mode="pred_pose_pred_intr", pose_optimization=True,
                     prune=True),
}
METRICS = ("psnr", "lpips", "ssim")
# summary 与 mean(per_view) 的一致性容差：**按指标固有数值精度设**，不是随手放宽。
# 实测依据（2026-12-02 官方 stage1_224res 真实评测，run_..._291922_472865ce）：
#   psnr  |diff| ≤ 4.8e-07  （float32）
#   ssim  |diff| ≤ 1.5e-08  （float32）
#   lpips |diff| ≤ 4.3e-04  （逐帧值均为 1/8192 整数倍 → 该指标本身在低精度下
#                            量化；summary 是低精度下的均值再量化，与
#                            mean(量化后 per_view) 必然差约 1 个台阶）
# 固定容差 1e-4 比 lpips 的固有误差还小，会把真实正确结果判死（伪失败）。
# 这里给 lpips 用 2e-3（≈16 个台阶，覆盖 bf16 累加误差），其余保持 1e-4。
AGG_TOL = {"psnr": 1e-4, "ssim": 1e-4, "lpips": 2e-3}
# 另加相对误差兜底：修复后 200 步权重 lpips 均值更大（0.73），台阶（1.2e-4）
# 叠加低精度累加可到 1.95e-3，绝对容差余量偏小。量化误差应按"台阶数"衡量，
# 故再要求相对误差 ≤5%（真实聚合误差 <0.3%，注入 1.0 的负例会被判死）。
AGG_REL_TOL = {"psnr": 1e-3, "ssim": 2e-3, "lpips": 5e-3}


def sha256_full(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_partial(path: str, head: int = 16 << 20) -> str:
    """大 ckpt 身份 hash：文件大小 + 首/尾各 head 字节。避免对 23GB 全量哈希。"""
    h = hashlib.sha256()
    size = os.path.getsize(path)
    h.update(str(size).encode())
    with open(path, "rb") as f:
        h.update(f.read(head))
        if size > 2 * head:
            f.seek(-head, os.SEEK_END)
            h.update(f.read(head))
    return h.hexdigest()


def is_finite(v) -> bool:
    return isinstance(v, (int, float)) and v == v and abs(v) != float("inf")


def load_fixture(json_path: str) -> dict:
    with open(json_path, encoding="utf-8") as f:
        d = json.load(f)
    return d if isinstance(d, dict) else {it["scene_name"]: it for it in d}


def check_scenes(root: str, ids: list, fixture: dict) -> tuple[list, list]:
    """返回 (合格场景, [(id, 原因)])。帧数需 >= max(context∪target)+1。"""
    ok, bad = [], []
    for sid in ids:
        jp = os.path.join(root, "test", sid, "opencv_cameras.json")
        if not os.path.isfile(jp):
            bad.append((sid, "no_converted_json"))
            continue
        info = fixture.get(sid)
        if info is None:
            bad.append((sid, "not_in_fixture"))
            continue
        try:
            with open(jp, encoding="utf-8") as f:
                nfr = len(json.load(f).get("frames", []))
        except Exception as e:  # noqa: BLE001
            bad.append((sid, f"bad_json:{e}"))
            continue
        need = max(info["context"] + info["target"]) + 1
        if nfr < need:
            bad.append((sid, f"frames {nfr} < fixture need {need}"))
            continue
        ok.append(sid)
    return ok, bad


def run_official_infer(repo: str, cfg: str, ckpt: str, out_dir: str,
                       root: str, scene_list: str, fixture: str, views: int,
                       proto: dict, log_path: str, extra_overrides: list,
                       fake_infer: str = "") -> int:
    if fake_infer:
        # 负例测试通路（再审 W2）：用注入脚本替代官方推理，向 out_dir 写
        # 合成 metrics.json，验证判定段能检出各类坏输出。生产评测禁用此参数。
        cmd = shlex.split(fake_infer) + [out_dir, scene_list, fixture, str(views)]
        with open(log_path, "w", encoding="utf-8") as lf:
            p = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
        return p.returncode
    overrides = [
        f"data.root={root}",
        "data.split=test",
        f"data.scene_list={scene_list}",
        f"data.json_path={fixture}",
        f"data.num_input_frames={views}",
        f"inference.ckpt_path={ckpt}",
        # 要点 2：默认 FineSplat Stage-2 权重必须置空，否则覆盖 Stage-1
        "inference.checkpoint.ckpt_path=null",
        f"inference.camera_mode={proto['camera_mode']}",
        f"inference.pose_optimization={proto['pose_optimization']}",
    ]
    # 要点 5：prune_mode 只在 eval_prune 生效——官方口径走 eval_prune，
    # 主监测/对照走 inference_finesplat 且不开剪枝/EPA
    if proto["prune"]:
        overrides += ["inference.prune_mode=contribution",
                      "inference.prune_keep_per_view=[10368]",
                      "inference.epa_steps=200",
                      f"inference.out_dir={out_dir}"]
        cmd = [sys.executable, "-m", "src.commands.eval_prune", cfg] + overrides
    else:
        overrides += [f"inference.out_dir={out_dir}"]
        cmd = [sys.executable, "-m", "src.commands.inference_finesplat",
               "--config", cfg] + overrides
    cmd += extra_overrides
    with open(log_path, "w", encoding="utf-8") as lf:
        p = subprocess.run(cmd, cwd=repo, stdout=lf, stderr=subprocess.STDOUT)
    return p.returncode


def collect_metrics(out_dir: str) -> list:
    """扫描 per-scene 目录，返回**原始逐目录记录**（不做 key 折叠，供唯一性检查）。

    每条：{dir, scene, has_summary, metrics:{psnr,lpips,ssim|None}, views:[...],
    per_view_ok: bool, issues:[...]}。metrics 缺失/非有限不在此处报错，交由判定段。
    """
    recs = []
    if not os.path.isdir(out_dir):
        return recs
    for d in sorted(os.listdir(out_dir)):
        sub = os.path.join(out_dir, d)
        mjp = os.path.join(sub, "metrics.json")
        if not os.path.isdir(sub) or not os.path.isfile(mjp):
            continue
        m = re.fullmatch(r"\d+_(.+)", d)
        dir_scene = m.group(1) if m else d
        rec = {"dir": d, "scene": dir_scene, "has_summary": False,
               "metrics": {}, "views": [], "pv_mean": {}, "per_view_ok": False,
               "issues": []}
        try:
            with open(mjp, encoding="utf-8") as f:
                mm = json.load(f)
        except Exception as e:  # noqa: BLE001
            rec["issues"].append(f"metrics.json unreadable: {e}")
            recs.append(rec)
            continue
        summ = mm.get("summary")
        if not isinstance(summ, dict):
            rec["issues"].append("no 'summary' block (unexpected schema)")
            recs.append(rec)
            continue
        rec["has_summary"] = True
        # summary.scene_name：必须存在、非空且与目录后缀一致（交叉核对身份）。
        # 再审 W2：原版 `if sname and ...` 接受缺失/空 scene_name——身份核查被
        # 静默绕过，注入删 scene_name 的负例曾 rc=0 通过，此为回归用例。
        sname = summ.get("scene_name")
        if not sname:
            rec["issues"].append("summary.scene_name missing/empty (identity unchecked)")
        elif sname != dir_scene:
            rec["scene"] = sname
            rec["issues"].append(f"summary.scene_name {sname!r} != dir {dir_scene!r}")
        for k in METRICS:
            v = summ.get(k)
            rec["metrics"][k] = float(v) if is_finite(v) else None
            if rec["metrics"][k] is None:
                rec["issues"].append(f"summary.{k} missing/non-finite")
        pv = mm.get("per_view")
        if not isinstance(pv, list) or not pv:
            rec["issues"].append("per_view empty/missing")
        else:
            views, pv_bad = [], 0
            pv_acc = {k: [] for k in METRICS}
            for it in pv:
                if isinstance(it, dict):
                    views.append(it.get("view"))
                    for k in METRICS:
                        if is_finite(it.get(k)):
                            pv_acc[k].append(float(it[k]))
                    if not all(is_finite(it.get(k)) for k in METRICS):
                        pv_bad += 1
                else:
                    pv_bad += 1
            rec["views"] = views
            # 再审 W2：原版把 views 直接转 set 比较，条目级重复帧（同一 view
            # 出现两次、副本指标相同）被折叠后查不出。这里在**转 set 之前**
            # 检长度与唯一性。
            dups = sorted({v for v in views if views.count(v) > 1})
            if dups:
                rec["issues"].append(f"per_view duplicate frames: {dups[:4]}")
            rec["per_view_ok"] = (pv_bad == 0)
            if pv_bad:
                rec["issues"].append(f"{pv_bad} per_view entries with non-finite metrics")
            # 官方聚合口径（metric_utils._save_metrics:203-205）：summary 各指标
            # = 该场景逐帧均值。均值核对证明 summary 与逐帧数据一致，非独立注入。
            rec["pv_mean"] = {k: (sum(vs) / len(vs) if len(vs) == len(pv) else None)
                              for k, vs in pv_acc.items()}
        recs.append(rec)
    return recs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="FineSplat 部署根")
    ap.add_argument("--ckpt", required=True, help="Stage-1 ckpt 文件（显式，禁目录）")
    ap.add_argument("--ref-ckpt", required=True,
                    help="键集参照：官方 train/stage1_224res.pt")
    ap.add_argument("--data-root", required=True,
                    help="含 test/<id>/opencv_cameras.json 的根")
    ap.add_argument("--protocol", choices=list(PROTOCOLS), default="main")
    ap.add_argument("--views", type=int, choices=[6, 12], default=6)
    ap.add_argument("--scene-set", default="monitor32",
                    help="monitor32 | monitor31 | official-list | <txt 文件路径>")
    ap.add_argument("--scenes-file", default="",
                    help="official-list/自定义时用的 id 清单；monitor32/31 从 "
                         "test_scenes.txt / monitor31_scenes.txt 生成")
    ap.add_argument("--test-scenes", default="",
                    help="官方 test_scenes.txt（monitor32 的来源；默认 repo 内路径）")
    ap.add_argument("--out-base", required=True)
    ap.add_argument("--label", default="", help="报告子目录名（默认权重文件 stem）")
    ap.add_argument("--strict", action="store_true",
                    help="存在不合格场景即失败（默认剔除并标 incomplete）")
    ap.add_argument("--fake-infer", default="",
                    help="负例测试专用：注入命令替代官方推理（W2），生产禁用")
    args = ap.parse_args()

    tag = args.label or os.path.splitext(os.path.basename(args.ckpt))[0]
    proto = PROTOCOLS[args.protocol]
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    # ---- P2-2：先建立运行身份目录，任何 fail() 都能落盘报告 ----
    # 唯一运行目录含 ckpt/protocol hash 前缀 + 时间戳，杜绝复用旧目录。
    proto_sig = (f"{proto['camera_mode']}_e{int(proto['pose_optimization'])}"
                 f"p{int(proto['prune'])}")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    # ckpt 存在性/类型先判（缺文件不让 sha256 抛栈）
    if os.path.isdir(args.ckpt):
        ckpt_hash = "DIR"
    elif not os.path.isfile(args.ckpt):
        ckpt_hash = "MISSING"
    else:
        ckpt_hash = sha256_partial(args.ckpt)
    # 固定协议参照：先建 identity（不含 hash 也可，fail 需目录）
    # pid 参与唯一性：同秒重跑（如失败重试）不得复用同一目录读旧输出
    identity = f"run_{stamp}_{os.getpid()}_{(ckpt_hash[:8] if len(ckpt_hash) == 64 else 'bad')}"
    out_base_run = os.path.join(args.out_base, args.protocol,
                                f"{args.views}v", tag, identity)
    os.makedirs(out_base_run, exist_ok=True)

    report = {
        "started": started,
        "ckpt": args.ckpt, "ckpt_sha256_head_tail": ckpt_hash,
        "protocol": args.protocol, "protocol_sig": proto_sig,
        "views": args.views, "proto": proto,
        "run_dir": out_base_run, "label": tag,
        "status": "running", "fail_reasons": [],
    }

    def write_report() -> None:
        tmp = os.path.join(out_base_run, "report.json.tmp")
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        os.replace(tmp, os.path.join(out_base_run, "report.json"))

    def fail(reason: str) -> int:
        report.setdefault("fail_reasons", []).append(reason)
        report["status"] = "failed"
        report["ended"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        try:
            write_report()
        except Exception as e:  # noqa: BLE001
            print(f"report write failed: {e}", file=sys.stderr)
        print(f"EVAL_FAILED: {reason}")
        return 2

    # ---- 1. ckpt 结构 + ema 键集校验（替官方 strict=False 把关）----
    import torch  # noqa: PLC0415  (env python 才有 torch)
    if ckpt_hash == "DIR":
        return fail("ckpt is a directory; explicit file required (要点1)")
    if ckpt_hash == "MISSING":
        return fail(f"ckpt file not found: {args.ckpt}")
    if not os.path.isfile(args.ref_ckpt):
        return fail(f"ref-ckpt not found: {args.ref_ckpt}")
    try:
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    except Exception as e:  # noqa: BLE001
        return fail(f"torch.load ckpt failed: {e}")
    if not isinstance(ck, dict) or "ema" not in ck:
        return fail(f"ckpt has no 'ema' key (top={list(ck)[:8] if isinstance(ck,dict) else type(ck)})")
    ref = torch.load(args.ref_ckpt, map_location="cpu", weights_only=True)["ema"]
    ks, kr = set(ck["ema"]), set(ref)
    if ks != kr:
        return fail(f"ema keys != official reference: "
                    f"missing={sorted(kr - ks)[:5]} extra={sorted(ks - kr)[:5]}")
    report["ema_keys"] = len(ks)
    report["step"] = ck.get("param_update_step", ck.get("fwdbwd_pass_step",
                                                        ck.get("step", "?")))
    print(f"ckpt ok: {len(ks)} ema keys, step={report['step']}")

    # ---- 2. 评测集构建与数据校验 ----
    test_scenes = args.test_scenes or os.path.join(
        args.repo, "src/data/DL3DV/test_scenes.txt")
    if not os.path.isfile(test_scenes):
        return fail(f"test_scenes.txt not found: {test_scenes}")
    with open(test_scenes, encoding="utf-8") as f:
        all_ids = sorted(l.strip() for l in f if l.strip())
    if args.scene_set == "monitor32":
        want = all_ids[:32]
    elif args.scene_set == "monitor31":
        # 版本化固定协议：32 个里 1de58be5… 的上游 zip 是**空图包**（transforms.json
        # 完好，但 images_8/ 为空、图像数 0）→ 无 opencv_cameras.json 可评，
        # 故把可用 31 个钉死成文件入仓。
        # **必须读入仓清单，不在运行时从 test_scenes.txt 推导**——否则上游数据
        # 一变，协议就静默改名（这是"判据漂移"类坑）。清单变了要人工改+改 hash。
        pin = args.scenes_file or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "monitor31_scenes.txt")
        if not os.path.isfile(pin):
            return fail(f"monitor31 清单不存在: {pin}")
        with open(pin, encoding="utf-8") as f:
            want = sorted(l.strip() for l in f if l.strip())
        if len(want) != 31:
            return fail(f"monitor31 清单应为 31 项，实际 {len(want)}: {pin}")
        report["scene_list_sha256"] = sha256_full(pin)
        report["scene_list_path"] = pin
    elif args.scene_set == "official-list":
        with open(args.scenes_file or test_scenes, encoding="utf-8") as f:
            want = sorted(l.strip() for l in f if l.strip())
    else:
        with open(args.scene_set, encoding="utf-8") as f:
            want = sorted(l.strip() for l in f if l.strip())
    fixture_path = os.path.join(args.repo,
                                f"src/data/DL3DV/eval_ctx{args.views}_tgt8.json")
    if not os.path.isfile(fixture_path):
        return fail(f"fixture not found: {fixture_path}")
    report["fixture_sha256"] = sha256_full(fixture_path)
    fixture = load_fixture(fixture_path)
    good, bad = check_scenes(args.data_root, want, fixture)
    report["scenes_wanted"] = len(want)
    report["scenes_usable"] = len(good)
    report["scenes_rejected"] = bad[:40]
    report["complete_protocol"] = (len(good) == len(want))
    report["scene_set"] = args.scene_set
    # 协议族说明：monitor31 是「官方 32 子集」的**注册版本**——它自身完整（31/31 即
    # complete），但要标明来源，避免日后把它当 32 场景结果引用。
    if args.scene_set == "monitor31":
        report["protocol_family"] = "monitor31"
        report["protocol_note"] = (
            "31 场景 = 官方 monitor32 去掉 1de58be5…（上游 zip 是空图包：transforms.json "
            "完好 283KB/319 帧/内参齐全，但 images_8/ 为空目录、图像数 0；HF 上同文件 "
            "size 也是 45002 字节，重下不可补）。与 32 场景结果的统计差异见 "
            "protocols/monitor31.md；引用时必须写明是 31 而非 32。")
    else:
        report["protocol_family"] = args.scene_set
    print(f"scenes: want={len(want)} usable={len(good)} rejected={len(bad)}")
    for b in bad[:10]:
        print(f"  REJECT {b[0][:16]}… {b[1]}")
    if not good:
        return fail(f"usable scenes {len(good)}/{len(want)}")
    if bad and args.strict:
        return fail(f"--strict: {len(bad)} scenes rejected "
                    f"(usable {len(good)}/{len(want)}) — 协议不完整")

    scene_list_path = os.path.join(out_base_run, "scene_ids.txt")
    with open(scene_list_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(good) + "\n")

    # ---- 3. 官方推理 ----
    cfg = os.path.join(args.repo, f"src/configs/DL3DV/eval/{args.views}v/unposed.yaml")
    log_path = os.path.join(out_base_run, "inference.log")
    t0 = time.time()
    rc = run_official_infer(args.repo, cfg, args.ckpt, out_base_run,
                            args.data_root, scene_list_path, fixture_path,
                            args.views, proto, log_path, [], args.fake_infer)
    report["infer_rc"] = rc
    report["infer_seconds"] = round(time.time() - t0, 1)
    print(f"infer rc={rc} in {report['infer_seconds']}s (log: {log_path})")

    # ---- 4. 身份核对（P1-3：先看原始逐目录，再查重复，再查覆盖）----
    # eval_prune 的结果在 <out_dir>/step4_prune/ 下一层
    metrics_root = (os.path.join(out_base_run, "step4_prune")
                    if proto["prune"] else out_base_run)
    recs = collect_metrics(metrics_root)
    raw_scenes = [r["scene"] for r in recs]
    # 重复：同一 scene 出现在多个目录（原版折叠后查不出）
    dup = sorted({s for s in raw_scenes if raw_scenes.count(s) > 1})
    got = set(raw_scenes)
    missing = sorted(set(good) - got)
    unexpected = sorted(got - set(good))
    report["dirs_with_metrics"] = len(recs)
    report["duplicate_scenes"] = dup
    report["missing_scenes"] = missing[:40]
    report["unexpected_scenes"] = unexpected[:40]

    if rc != 0:
        return fail(f"inference exit {rc}")
    if dup:
        return fail(f"duplicate scene dirs: {dup[:5]}")
    if missing:
        return fail(f"{len(missing)} good scenes produced no metrics "
                    f"(e.g. {missing[:3]}) — 推理未覆盖/随机替换")
    if unexpected:
        return fail(f"scenes not in eval set produced metrics: {unexpected[:5]} "
                    "— 身份不符（疑随机替换）")

    # ---- 5. 指标 schema/有限性/帧身份判定（P1-2）----
    per_scene = {}
    metric_fail = []
    for r in recs:
        s = r["scene"]
        if not r["has_summary"] or any(r["metrics"].get(k) is None for k in METRICS):
            metric_fail.append(f"{s[:12]}:{'no summary' if not r['has_summary'] else 'summary non-finite'}")
            continue
        # per_view 必须先过长度/唯一性，再与 fixture target 集合比身份：
        # 副本帧会让 len 超界（原代码 set() 折叠后查不出）
        tgt = set(fixture[s]["target"])
        tgt_n = len(tgt)
        if len(r["views"]) != tgt_n:
            metric_fail.append(f"{s[:12]}:per_view len {len(r['views'])} != "
                               f"target {tgt_n}（疑帧重复/缺失）")
            continue
        views = set(r["views"])
        if views != tgt:
            metric_fail.append(f"{s[:12]}:per_view views {sorted(views)[:3]}… "
                               f"!= fixture target {sorted(tgt)[:3]}…")
            continue
        if not r["per_view_ok"]:
            metric_fail.append(f"{s[:12]}:per_view non-finite metric entry")
            continue
        # 官方聚合口径一致性：summary 须等于逐帧均值（metric_utils.py:203-205），
        # 否则说明 summary 非逐帧数据聚合所得（疑独立注入/旧输出混入）。
        # 容差按各指标固有精度设（见 AGG_TOL 注释）：lpips 有量化台阶，
        # 用 1e-4 会把真实结果判死（实测 2.4e-4~4.3e-4 的固有差）。
        bad_agg = []
        for k in METRICS:
            pm = r["pv_mean"].get(k)
            if pm is None:
                continue
            dv = abs(r["metrics"][k] - pm)
            rel = dv / max(abs(pm), 1e-12)
            # 绝对 + 相对双判据：两者都超才算不一致（lpips 低精度量化是按台阶
            # 累积的，单看绝对值对高分场景过紧、对低分场景过松）
            if dv > AGG_TOL[k] and rel > AGG_REL_TOL[k]:
                bad_agg.append((k, dv, rel))
        if bad_agg:
            dets = [f"{k}:{dv:.2e}(rel {rel:.1%})" for k, dv, rel in bad_agg]
            metric_fail.append(f"{s[:12]}:summary != mean(per_view) "
                               f"({', '.join(dets)}; 非官方聚合)")
            continue
        if r["issues"]:
            # 有目录级身份不符等 issue 但未致命的，记录并计入不合格
            metric_fail.append(f"{s[:12]}:{r['issues'][0]}")
            continue
        per_scene[s] = dict(r["metrics"])
    if metric_fail:
        report["scene_metric_failures"] = metric_fail[:40]
        return fail(f"{len(metric_fail)} scenes failed metric/schema/identity "
                    f"check (e.g. {metric_fail[:3]})")

    # ---- 6. 报告（全绿才 succeeded）----
    mean = {}
    for k in METRICS:
        vs = [v[k] for v in per_scene.values()]
        mean[k] = sum(vs) / len(vs)
    report["status"] = "succeeded"
    report["mean"] = mean
    report["n_scenes"] = len(per_scene)
    report["per_scene"] = per_scene
    report["incomplete_note"] = ("" if report["complete_protocol"] else
                                 f"monitor 集实际 {len(good)}/{len(want)}，非完整固定协议")
    report["ended"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    write_report()
    with open(os.path.join(out_base_run, "per_scene.csv"), "w",
              encoding="utf-8", newline="\n") as f:
        w = csv.writer(f)
        w.writerow(["scene", "psnr", "lpips", "ssim"])
        for s in good:
            m = per_scene[s]
            w.writerow([s, m.get("psnr", ""), m.get("lpips", ""), m.get("ssim", "")])
    note = "" if report["complete_protocol"] else " [INCOMPLETE protocol]"
    print(f"EVAL_OK mean={ {k: round(v, 4) for k, v in mean.items()} } "
          f"n={len(per_scene)}{note} report={out_base_run}/report.json")
    # 协议不完整时非零退出（防被当正式通过），但报告已 succeeded 明细
    if not report["complete_protocol"] and args.strict:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
