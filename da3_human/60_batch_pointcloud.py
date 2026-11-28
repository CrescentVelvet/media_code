#!/usr/bin/env python3
"""批量跑整个海思数据集的 DA3 点云三模式导出 + 一致性 + 回投渲染。

每个案例按 55（导出点云）→ 58（跨视角一致性）→ 59（回投渲染 PSNR）串行；
60 只做编排，不碰任何几何逻辑，所有口径仍在 55/58/59 里。

关键约定：
  1. 模式按输入可用性降级：sfm 需要 colmap_sfm_results/sparse/0/images.bin，
     缺它只跑 rgb+capture（当前数据集里 case5/case6 属于这类）；
  2. 55 带 SAVE_IMAGES=1，把 processed_images 存进 npz，59 用 USE_NPZ=1 复用，
     每案例省掉 3 次重跑推理；
  3. 跳过判定看三个 summary 是否齐全且模式覆盖，不按文件时间戳（时间戳不可靠）；
  4. 单个案例失败不中断整批，状态写 batch_status.json，可中断后续跑。

Env:
  DATA_ROOT     数据集根（默认 海思v2）
  CASES         逗号分隔的案例名；空=扫 DATA_ROOT/case*_nopose_recentered
  SKIP_DONE     1=已完整产出则跳过（默认 1）
  FORCE_MODES   强制模式（如 rgb,capture），空=按输入自动判定
  PROCESS_RES   默认 704
  CONF_PCTS     55 号导出的 conf 档，默认 0,40,80
  CONF_PCT      58/59 分析用的单档，默认 40
  VIEWS         59 号渲染视角，默认 0,4,5
  STEP_TIMEOUT  单步超时秒，默认 1800
  DRY_RUN       1=只打印计划不执行
"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_ROOT = "/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2"
ALL_MODES = ("rgb", "capture", "sfm")
# 每个案例的完整产出判据：文件 + 该文件里必须覆盖的模式
REQUIRED = ("modes/modes_summary.json", "consistency_summary.json", "render_summary.json")


def dump_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=4, ensure_ascii=False)
    os.replace(tmp, path)


def available_modes(case: Path, force: list):
    """按输入可用性返回该案例能跑的模式；force 非空时以 force 为准但仍校验输入。"""
    modes = ["rgb", "capture"]
    has_sfm = (case / "colmap_sfm_results/sparse/0/images.bin").is_file()
    if has_sfm:
        modes.append("sfm")
    if force:
        modes = [m for m in force if m in modes]
    return modes, has_sfm


def is_done(case: Path, modes: list):
    """三个 summary 齐全且模式集合覆盖。缺一个就重跑（重跑是幂等的）。"""
    root = case / "depthanything3_pointcloud"
    got = set()
    for rel in REQUIRED:
        p = root / rel
        if not p.is_file():
            return False, f"缺 {rel}"
        try:
            d = json.load(open(p, encoding="utf-8"))
        except Exception as exc:
            return False, f"{rel} 解析失败: {exc}"
        key = "modes" if "modes" in d else "per_mode"
        vals = set(d.get(key) or [])
        if rel == "modes/modes_summary.json":
            vals = set(d.get("per_mode") or [])
        if not vals:
            return False, f"{rel} 无模式记录"
        if rel.endswith("modes_summary.json"):
            got = vals
        elif not set(modes) <= vals:
            return False, f"{rel} 模式不全 {sorted(vals)}"
    if not set(modes) <= got:
        return False, f"modes_summary 模式不全 {sorted(got)}"
    return True, "完整"


def run_step(name, script, env, timeout, log_dir):
    """跑一步并把完整日志落盘（批量时 stdout 很长，只回显尾部）。"""
    t0 = time.time()
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{name}.log"
    print(f"    ▶️ {name} ...", flush=True)
    with open(log_path, "w", encoding="utf-8", newline="\n") as lf:
        proc = subprocess.run([sys.executable, str(SCRIPT_DIR / script)],
                              cwd=str(SCRIPT_DIR), env=env,
                              stdout=lf, stderr=subprocess.STDOUT, timeout=timeout)
        rc = proc.returncode
    dt = time.time() - t0
    lines = log_path.read_text(encoding="utf-8", errors="replace").strip().splitlines()
    tail = lines[-12:]
    for line in tail:
        print(f"      {line}", flush=True)
    if rc != 0:
        print(f"      ❌ {name} 退出码 {rc}，完整日志: {log_path}", flush=True)
    return {"rc": rc, "seconds": round(dt, 1), "log": str(log_path),
            "stdout_tail": tail}


def main():
    root = Path(os.environ.get("DATA_ROOT", DEFAULT_ROOT))
    skip_done = os.environ.get("SKIP_DONE", "1") == "1"
    force = [m.strip() for m in os.environ.get("FORCE_MODES", "").split(",") if m.strip()]
    process_res = os.environ.get("PROCESS_RES", "704")
    conf_pcts = os.environ.get("CONF_PCTS", "0,40,80")
    conf_pct = os.environ.get("CONF_PCT", "40")
    views = os.environ.get("VIEWS", "0,4,5")
    timeout = int(os.environ.get("STEP_TIMEOUT", "1800"))
    dry = os.environ.get("DRY_RUN", "0") == "1"

    if not root.is_dir():
        sys.exit(f"❌ 数据集根不存在: {root}")

    cases_env = [c.strip() for c in os.environ.get("CASES", "").split(",") if c.strip()]
    if cases_env:
        cases = [root / c for c in cases_env]
    else:
        cases = sorted((p for p in root.iterdir()
                        if p.is_dir() and p.name.startswith("case")
                        and p.name.endswith("_nopose_recentered")),
                       key=lambda p: int(p.name.replace("case", "").split("_")[0]))

    print(f"🚀 [60] 批量点云：{len(cases)} 个案例 @ {root}")
    print(f"    process_res={process_res} conf 档={conf_pcts}/{conf_pct} 视角={views} "
          f"skip_done={skip_done} force={force or '自动'}")

    status_path = root / "depthanything3_pointcloud_batch_status.json"
    state = {"root": str(root), "started_at": datetime.now(timezone.utc).isoformat(),
             "process_res": int(process_res), "conf_pcts": conf_pcts,
             "conf_pct": float(conf_pct), "views": views, "cases": []}
    if status_path.is_file():  # 续跑：保留历史，按案例名覆盖本次结果
        try:
            prev = json.load(open(status_path, encoding="utf-8"))
            state["cases"] = [c for c in prev.get("cases", [])
                              if c.get("case") not in {p.name for p in cases}]
            print(f"📜 续跑：沿用 {len(state['cases'])} 条历史记录")
        except Exception as exc:
            print(f"⚠️ 旧状态文件读取失败，重建: {exc}")

    t_all = time.time()
    for i, case in enumerate(cases, 1):
        if not case.is_dir():
            print(f"\n[{i}/{len(cases)}] ⚠️ 目录不存在，跳过: {case}")
            continue
        modes, has_sfm = available_modes(case, force)
        print(f"\n[{i}/{len(cases)}] 📁 {case.name} | 模式={','.join(modes)}"
              f"{'' if has_sfm else '（sfm 缺 sparse/0，降级）'}")
        rec = {"case": case.name, "modes": modes, "has_sfm": has_sfm, "steps": {}}

        if not modes:
            rec["status"] = "skipped_no_mode"
            print("    ⏭️ 无可用模式")
            state["cases"].append(rec)
            dump_json(status_path, state)
            continue

        done, why = is_done(case, modes)
        if done and skip_done:
            rec["status"] = "skipped_done"
            print(f"    ⏭️ 已有完整产出（{why}）")
            state["cases"].append(rec)
            dump_json(status_path, state)
            continue
        if done and not skip_done:
            print(f"    ♻️ 已完整但 SKIP_DONE=0，重跑（{why}）")

        out_root = case / "depthanything3_pointcloud"
        env = dict(os.environ)
        env.update({
            "CASE": str(case), "DA3_MODEL_DIR": os.environ.get("DA3_MODEL_DIR", ""),
            "MODES": ",".join(modes), "PROCESS_RES": process_res,
            "CONF_PCTS": conf_pcts, "CONF_PCT": conf_pct,
            "OUT_DIR": str(out_root), "SAVE_IMAGES": "1", "USE_NPZ": "1",
            "OVERWRITE": "1", "VERIFY_SCALE": "1", "NEIGHBOR_CHECK": "1",
            "VIEWS": views,
        })
        # 55 的 OUT_DIR 语义是 modes 目录，58/59 是 depthanything3_pointcloud 根
        steps = [
            ("55_export", "55_export_da3_pointcloud.py", str(out_root / "modes")),
            ("58_consistency", "58_pointcloud_consistency.py", str(out_root)),
            ("59_render", "59_render_pointcloud_rgb.py", str(out_root)),
        ]
        if dry:
            print("    🔎 DRY_RUN：将依次跑 " + " → ".join(s[0] for s in steps))
            state["cases"].append({**rec, "status": "dry_run"})
            continue

        status = "ok"
        log_dir = out_root / "logs_batch"
        for name, script, out_dir in steps:
            env["OUT_DIR"] = out_dir
            try:
                r = run_step(name, script, env, timeout, log_dir)
            except subprocess.TimeoutExpired:
                r = {"rc": -9, "seconds": timeout, "log": str(log_dir / f"{name}.log"),
                     "stdout_tail": [f"超时 >{timeout}s"]}
                print(f"      ❌ {name} 超时", flush=True)
            rec["steps"][name] = r
            if r["rc"] != 0:
                status = f"failed_at_{name}"
                break
        rec["status"] = status
        rec["total_seconds"] = round(sum(s["seconds"] for s in rec["steps"].values()), 1)
        print(f"    {'✅' if status == 'ok' else '❌'} {status} | {rec['total_seconds']}s")
        state["cases"].append(rec)
        dump_json(status_path, state)

    ok = sum(1 for c in state["cases"] if c.get("status") == "ok")
    skip = sum(1 for c in state["cases"] if str(c.get("status", "")).startswith("skipped"))
    bad = [c["case"] for c in state["cases"] if str(c.get("status", "")).startswith("failed")]
    state["finished_at"] = datetime.now(timezone.utc).isoformat()
    state["summary"] = {"total": len(state["cases"]), "ok": ok, "skipped": skip,
                        "failed": len(bad), "failed_cases": bad,
                        "wall_seconds": round(time.time() - t_all, 1)}
    dump_json(status_path, state)
    print(f"\n🎉 批量结束：ok={ok} skipped={skip} failed={len(bad)} "
          f"| 耗时 {(time.time() - t_all) / 60:.1f} min")
    if bad:
        print(f"⚠️ 失败案例: {', '.join(bad)}")
    print(f"📋 状态: {status_path}")


if __name__ == "__main__":
    main()
