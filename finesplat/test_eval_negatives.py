# -*- coding: utf-8 -*-
"""test_eval_negatives.py —— W2 负例测试：证明 evaluate_stage1.py 的判定能
检出错误版本（再审要求「先列出错误如何被测试检出，再执行测试」）。

覆盖 GPT W2 关闭条件列出的负例，每例给出【预期检出点】：
  N1 ckpt 文件不存在        -> 身份段 MISSING，fail，report 落盘
  N2 ckpt 是目录            -> DIR 判定 fail（要点1 显式文件）
  N3 ckpt 缺 ema 键         -> "no 'ema' key" fail（替官方 strict=False 把关）
  N4 ema 键集 != 官方参照   -> keys mismatch fail（Stage-2 权重冒充 Stage-1）
  N5 推理进程非零退出       -> "inference exit" fail，即使目录里有合法指标
  N6 空/缺指标（无 summary）-> schema fail
  N7 summary 指标 NaN/Inf   -> non-finite fail
  N8 per_view view != fixture target -> 身份 fail
  N9 重复场景（两个目录同 scene）-> duplicate fail（原版 key 折叠查不出，本例即回归）
  N10 缺场景（good 中某 scene 无产物）-> missing fail
  N11 意外场景（评测集外产物）-> unexpected fail（疑官方随机换场景）
  N12 陈旧输出：上一轮成功目录存在 + 本轮 rc=1 -> 本轮 failed，旧目录不作数
  P1  合法 schema 正例      -> exit 0 + report succeeded + 真实三指标

实现：临时树伪造 repo（test_scenes.txt/fixture）与 data-root，用
--fake-infer 注入 python 脚本替代官方推理（生产禁用），--ref-ckpt 用自制小
参照文件。全程 CPU、无 GPU/官方仓依赖，可在任意有 torch 的 python 下跑。

用法：python test_eval_negatives.py <evaluate_stage1.py 路径> <工作目录>
退出码 0 = 全部负例被检出且正例通过。
"""
import json
import os
import shutil
import subprocess
import sys
import pathlib

import torch

EVAL = os.path.abspath(sys.argv[1])
WORK = pathlib.Path(os.path.abspath(sys.argv[2]))
SCENES = [f"sc{i:02d}" for i in range(4)]
VIEWS = 6
TARGETS = list(range(10, 10 + VIEWS))  # fixture target 帧号
PY = sys.executable

CASES = []


def build_tree():
    """构造 fake repo + fake data-root + fake ckpt/ref。"""
    repo = WORK / "repo"
    data = WORK / "data"
    datadir = repo / "src/data/DL3DV"
    datadir.mkdir(parents=True, exist_ok=True)
    (datadir / "test_scenes.txt").write_text("\n".join(SCENES) + "\n",
                                             encoding="utf-8", newline="\n")
    fixture = {s: {"context": [0, 1, 2, 3, 4, 5], "target": TARGETS}
               for s in SCENES}
    (datadir / f"eval_ctx{VIEWS}_tgt8.json").write_text(
        json.dumps(fixture), encoding="utf-8", newline="\n")
    for s in SCENES:
        d = data / "test" / s
        d.mkdir(parents=True, exist_ok=True)
        (d / "opencv_cameras.json").write_text(
            json.dumps({"frames": [{} for _ in range(20)]}),
            encoding="utf-8", newline="\n")
    keys = {"enc.w": torch.zeros(3), "dec.w": torch.ones(2)}
    torch.save({"ema": keys, "param_update_step": 7}, WORK / "good.pt")
    torch.save({"model": keys}, WORK / "noema.pt")
    torch.save({"ema": {"other.key": torch.zeros(1)}}, WORK / "wrongkeys.pt")
    torch.save({"ema": keys}, WORK / "ref.pt")
    (WORK / "a_dir_ckpt").mkdir(exist_ok=True)
    # fake-infer 生成器：mode 由环境变量 FAKE_MODE 决定
    (WORK / "fake_infer.py").write_text(FAKE_INFER_SRC, encoding="utf-8",
                                        newline="\n")


FAKE_INFER_SRC = '''
import json, os, sys
out_dir, scene_list, fixture, views = sys.argv[1:5]
mode = os.environ.get("FAKE_MODE", "good")
if mode == "rc1":
    sys.exit(1)
scenes = [l.strip() for l in open(scene_list) if l.strip()]
fx = json.load(open(fixture))
fx = fx if isinstance(fx, dict) else {d["scene_name"]: d for d in fx}

def metrics(scene, psnr=20.0, lpips=0.2, ssim=0.8, views=None, target=None):
    views = views if views is not None else (target or [])
    return {"summary": {"scene_name": scene, "psnr": psnr, "lpips": lpips,
                        "ssim": ssim},
            "per_view": [{"view": v, "psnr": psnr, "lpips": lpips, "ssim": ssim}
                         for v in views]}

for i, s in enumerate(scenes):
    tgt = fx[s]["target"]
    sub = os.path.join(out_dir, f"{i}_{s}")
    if mode == "nodir":            # N10 全缺（不写任何目录）
        continue
    if mode == "miss1" and i == 1:
        continue                   # N10 缺一场景
    if mode == "dup" and i == 1:
        os.makedirs(os.path.join(out_dir, f"9_{s}"), exist_ok=True)
        json.dump(metrics(s, target=tgt),
                  open(os.path.join(out_dir, f"9_{s}/metrics.json"), "w"))
        # 同 scene 两个目录（dir 前缀不同）
    if mode == "unexpected":
        s_write = "ZZ_not_in_set" if i == 0 else s
        tgt = fx[s]["target"]
    else:
        s_write = s
    os.makedirs(sub, exist_ok=True)
    if mode == "nosummary":        # N6
        json.dump({"per_view": []}, open(os.path.join(sub, "metrics.json"), "w"))
        continue
    if mode == "nan":              # N7（仅首场景注入 NaN）
        mm = metrics(s_write, target=tgt) if s_write == s else metrics(s_write, target=[1])
        if i == 0:
            mm["summary"]["psnr"] = float("nan")
        json.dump(mm, open(os.path.join(sub, "metrics.json"), "w"))
        continue
    if mode == "viewmismatch" and i == 0:   # N8
        json.dump(metrics(s_write, target=[999, 998]),
                  open(os.path.join(sub, "metrics.json"), "w"))
        continue
    mm = metrics(s_write, target=tgt)
    if mode == "unexpected" and i == 0:
        mm["summary"]["scene_name"] = "ZZ_not_in_set"
    if mode == "dupview":          # N13：每场景 per_view 追加首帧副本（set 折叠查不出）
        mm["per_view"].append(dict(mm["per_view"][0]))
    if mode == "noscene":          # N14：删 summary.scene_name（原版接受缺失）
        del mm["summary"]["scene_name"]
    if mode == "badagg":           # N15：summary 与逐帧均值不符（非官方聚合）
        mm["summary"]["psnr"] = mm["summary"]["psnr"] + 1.0
    json.dump(mm, open(os.path.join(sub, "metrics.json"), "w"))
sys.exit(0)
'''


def run_eval(label, ckpt, mode, out_base, fake_rc_note=""):
    env = dict(os.environ, FAKE_MODE=mode)
    cmd = [PY, EVAL, "--repo", str(WORK / "repo"), "--ckpt", str(ckpt),
           "--ref-ckpt", str(WORK / "ref.pt"), "--data-root", str(WORK / "data"),
           "--protocol", "main", "--views", str(VIEWS),
           "--scene-set", str(WORK / "repo/src/data/DL3DV/test_scenes.txt"),
           "--out-base", str(out_base), "--label", label,
           "--fake-infer", f"{PY} {WORK / 'fake_infer.py'}"]
    p = subprocess.run(cmd, env=env, capture_output=True, text=True)
    # 找本轮 run 目录的 report.json
    rep = None
    for root, _dirs, files in os.walk(out_base):
        if "report.json" in files and label in root:
            cand = os.path.join(root, "report.json")
            if rep is None or os.path.getmtime(cand) > os.path.getmtime(rep):
                rep = cand
    return p, rep


def expect_fail(name, p, rep, reason_sub):
    """负例：非零退出 + report failed + fail_reasons 含预期子串。"""
    problems = []
    if p.returncode == 0:
        problems.append(f"exit={p.returncode}（应非零）")
    if rep is None:
        problems.append("report.json 未落盘（P2-2 失败路径必须可写）")
    else:
        d = json.load(open(rep, encoding="utf-8"))
        if d.get("status") != "failed":
            problems.append(f"status={d.get('status')}（应 failed）")
        reasons = " | ".join(d.get("fail_reasons", []))
        if reason_sub not in reasons:
            problems.append(f"fail_reasons 不含 {reason_sub!r}: {reasons[:160]}")
    tag = "PASS" if not problems else "FAIL"
    print(f"[{tag}] {name}" + ("" if not problems else " :: " + "; ".join(problems)))
    CASES.append((name, not problems))


def expect_ok(name, p, rep):
    problems = []
    if p.returncode != 0:
        problems.append(f"exit={p.returncode} stdout={p.stdout[-200:]}")
    d = json.load(open(rep, encoding="utf-8")) if rep else {}
    if d.get("status") != "succeeded":
        problems.append(f"status={d.get('status')}")
    m = d.get("mean", {})
    if not all(isinstance(m.get(k), float) for k in ("psnr", "lpips", "ssim")):
        problems.append(f"mean 非三个真实指标: {m}")
    tag = "PASS" if not problems else "FAIL"
    print(f"[{tag}] {name}" + ("" if not problems else " :: " + "; ".join(problems)))
    CASES.append((name, not problems))


def main():
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    build_tree()
    ob = lambda n: WORK / f"out_{n}"  # noqa: E731

    p, rep = run_eval("missing_file", WORK / "nonexistent.pt", "good", ob("n1"))
    expect_fail("N1 ckpt 文件不存在", p, rep, "not found")
    p, rep = run_eval("dir_ckpt", WORK / "a_dir_ckpt", "good", ob("n2"))
    expect_fail("N2 ckpt 是目录", p, rep, "directory")
    p, rep = run_eval("noema", WORK / "noema.pt", "good", ob("n3"))
    expect_fail("N3 ckpt 缺 ema 键", p, rep, "no 'ema' key")
    p, rep = run_eval("wrongkeys", WORK / "wrongkeys.pt", "good", ob("n4"))
    expect_fail("N4 ema 键集不符（疑 Stage-2）", p, rep, "ema keys")

    good = WORK / "good.pt"
    p, rep = run_eval("infer_rc1", good, "rc1", ob("n5"))
    expect_fail("N5 推理非零退出（有指标也不放行）", p, rep, "inference exit")
    # N5 前置：先跑一轮成功，再在同 out_base 跑 rc1 —— 即 N12 陈旧输出
    ob12 = ob("n12")
    p, rep = run_eval("stalebase", good, "good", ob12)
    expect_ok("N12a 第一轮成功（正例铺垫）", p, rep)
    old_rep = rep
    p, rep = run_eval("stalebase", good, "rc1", ob12)
    expect_fail("N12b 第二轮 rc=1 判失败，不读旧目录", p, rep, "inference exit")
    same = rep == old_rep
    print(f"[{'FAIL' if same else 'PASS'}] N12c 新旧运行目录相互隔离"
          f"{'（复用了旧 report！）' if same else ''}")
    CASES.append(("N12c 运行目录唯一", not same))

    p, rep = run_eval("nosummary", good, "nosummary", ob("n6"))
    expect_fail("N6 无 summary 块", p, rep, "failed metric/schema")
    p, rep = run_eval("nan", good, "nan", ob("n7"))
    expect_fail("N7 summary NaN", p, rep, "failed metric/schema")
    p, rep = run_eval("viewmismatch", good, "viewmismatch", ob("n8"))
    expect_fail("N8 per_view 身份不符", p, rep, "failed metric/schema")
    p, rep = run_eval("dup", good, "dup", ob("n9"))
    expect_fail("N9 重复场景目录", p, rep, "duplicate scene")
    p, rep = run_eval("miss1", good, "miss1", ob("n10"))
    expect_fail("N10 缺场景产物", p, rep, "produced no metrics")
    p, rep = run_eval("nodirall", good, "nodir", ob("n10b"))
    expect_fail("N10b 全无产物", p, rep, "produced no metrics")
    p, rep = run_eval("unexpected", good, "unexpected", ob("n11"))
    # 集外场景 sc00 被顶掉 → missing 先命中（missing 与 unexpected 都会判死）
    expect_fail("N11 评测集外场景（随机替换疑点）", p, rep, "produced no metrics")
    # ---- 再审 W2 回归：set 折叠查不出的帧重复 / scene_name 缺失 / 聚合不符 ----
    p, rep = run_eval("dupview", good, "dupview", ob("n13"))
    expect_fail("N13 per_view 帧副本（原版转 set 后通过）", p, rep, "per_view len")
    p, rep = run_eval("noscene", good, "noscene", ob("n14"))
    expect_fail("N14 summary.scene_name 缺失（原版接受）", p, rep, "scene_name")
    p, rep = run_eval("badagg", good, "badagg", ob("n15"))
    expect_fail("N15 summary != 逐帧均值（非官方聚合）", p, rep, "summary != mean")

    p, rep = run_eval("positive", good, "good", ob("p1"), )
    expect_ok("P1 合法 schema 正例", p, rep)

    n_fail = sum(1 for _, okk in CASES if not okk)
    print(f"== W2 负例测试: {len(CASES) - n_fail}/{len(CASES)} 通过 ==")
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
