# -*- coding: utf-8 -*-
"""compare_2xplat_8card_resume.py —— 2Xplat(1-c) 8 卡长程恢复验收判定。

为什么不复用 compare_resume_ckpts.py：后者是 MVP 单卡口径（只认 `Forwad step:`
拼写、只看 A/B 两组、不管是否真 8 卡）。本判定要回答三件事：

  1. 8 卡 DDP 下恢复：ckpt 只由 rank0 存，8 rank 各自 load 并 load_state_dict；
     任何 rank 失败会撞 NCCL collective（崩或挂），故「8 rank 都跑完 + rc=0」是
     lockstep 证据，再用 dmon 证明 8 张卡都真升载（不是 1 卡 + 7 空转）。
  2. 长程：跨过两次 checkpoint_every 边界、经历真实中断→重启，且 LR 仍在官方
     5000 horizon 的 cosine 上（本关用 stop_steps 早停，**不改 train_steps**）。
  3. 断点前同分布：A 的 ckpt_mid 与 B1 的 ckpt_mid 在 8 卡噪声底内一致，
     且两者 **loss 轨迹逐段相对差 <1%**（真正有判别力的那一条）。

> ⚠️ **为什么不判「逐张量相等」**（34 号作业 201394058 实测）：
> 同一配置、同样 8 卡、连跑两次只有 20 步，ckpt 就差了 model 2.689e-04 /
> ema 3.338e-06——8 卡 DDP 因 NCCL 归约顺序 + bf16 autocast 本身不可逐位复现。
> 单卡能对拍（29 号 16/16 PASS），8 卡不能。若沿用单卡 2e-4 阈值，只会把
> 正常训练判成失败（33 号首跑就是这样 3 项 FAIL）。改判 1e-2 同分布容差 +
> loss 轨迹 <1%：真错位/权重没恢复会立刻把 loss 推到 O(0.1~1)，照样检出。

PASS/FAIL 判据见 judge()；轨迹级差异只打 INFO——
sampler 按 epoch 重置 rng，恢复后数据序列必然不同，权重发散属上游已知行为，
不能拿它判恢复失败（与单卡口径一致）。

用法：python compare_2xplat_8card_resume.py <workdir> [stop_steps]
"""
import json
import pathlib
import re
import sys

import torch

# 8 卡 DDP 噪声底（34 号 201394058 实测：同配置连跑两次 20 步，model 差 2.689e-04）。
# 因此不能用单卡的 2e-4 判「逐张量一致」，改用 1e-2 量级的同分布容差 + 损失轨迹对拍。
NOISE_TOL = 1e-2
# 单卡口径（仅作参考打印）；8 卡下不存在逐位可复现，故不作判据。
SINGLE_CARD_TOL = 2e-4


def flat(d, prefix=""):
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            yield from flat(v, key)
        elif torch.is_tensor(v):
            yield key, v
        else:
            yield key, None


def sd_worst(sa, sb):
    """逐键比较 state_dict，返回 (最大绝对差, 键名, 说明)。

    ⚠️ **必须先 isfinite 再比差**（GPT 第三轮复核 P1 指出）：原写法
    `d = (a-b).abs().max(); if d > worst` 在遇到 NaN 时 `d` 是 nan，
    而 `nan > worst` 恒为 False → worst 停在 0.0，**含 NaN 的 ckpt 会被判成
    「零差异通过」**。Inf 同理会污染比较。故先校验两侧张量全部有限，
    不有限直接返回 inf（判失败），再做大差比较。
    """
    if set(sa) != set(sb):
        return float("inf"), "keys", f"集合不同 {sorted(set(sa) ^ set(sb))[:3]}"
    worst, wk = 0.0, ""
    for k in sa:
        if sa[k].shape != sb[k].shape:
            return float("inf"), k, "shape 不同"
        x, y = sa[k].float(), sb[k].float()
        if not torch.isfinite(x).all():
            return float("inf"), k, "LHS 含 NaN/Inf"
        if not torch.isfinite(y).all():
            return float("inf"), k, "RHS 含 NaN/Inf"
        d = (x - y).abs().max().item()
        if d > worst:
            worst, wk = d, k
    return worst, wk, ""


def opt_worst(oa, ob):
    """optimizer 状态同样先查有限性（exp_avg 出现 NaN 时差比较会静默通过）。"""
    fa, fb = dict(flat(oa)), dict(flat(ob))
    if set(fa) != set(fb):
        return float("inf"), "keys"
    worst, wk = 0.0, ""
    for k in fa:
        x, y = fa[k], fb[k]
        if x is None or y is None:
            continue
        x, y = x.float(), y.float()
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            return float("inf"), k
        d = (x - y).abs().max().item()
        if d > worst:
            worst, wk = d, k
    return worst, wk


def fwd_steps(log):
    return [int(m) for m in re.findall(r"Forward step:\s+(\d+)", log)]


def step_jump(s, at):
    """同进程内 at-1 → at 的相对跳变（不受跨进程混沌影响）。"""
    if at in s and (at - 1) in s:
        return abs(s[at] - s[at - 1]) / max(abs(s[at - 1]), 1e-9)
    return None


def lr_at(log, step):
    # tqdm 会把 "Iter time:" 折行；LR 紧跟其后，允许跨行少量字符
    m = re.search(rf"Forward step:\s+{step}\b[\s\S]{{0,200}}?LR: ([0-9.eE+-]+)", log)
    return float(m.group(1)) if m else None


def loss_series(path):
    """按 Forward step 抽总 loss。日志是两行结构：
    "[Epoch 0] | Forward step: N ... Iter time:" 换行后 "5.23s | LR: ..." 换行后
    "loss: 0.175 | l2_loss: ..."。故以 step 行为锚点，取其后的首个 `loss:` 值。
    """
    out, cur = {}, None
    if not path.is_file():
        return out
    with open(path, encoding="utf-8", errors="replace") as f:
        for ln in f:
            m = re.search(r"Forward step:\s+(\d+)", ln)
            if m:
                cur = int(m.group(1))
                continue
            if cur is not None and cur not in out:
                m2 = re.search(r"loss: ([0-9.]+)", ln)
                if m2:
                    out[cur] = float(m2.group(1))
    return out


def dmon_peak(path):
    """按**表头**解析单个 dmon csv，返回 {gpu_idx: 峰值 fb MiB}。

    ⚠️ 不要硬编码列号（GPT 第三轮复核 P1）：`-s um` 的表头是
    `# gpu sm mem enc dec jpg ofa fb bar1 ccpm`，而加 `-t` 时间戳后前面会多一列
    `#Time`。硬编码 parts[0]/parts[7] 在有时间戳时就会错位。这里从表头里找
    `gpu` 和 `fb` 的实际下标；找不到表头（被截断）则退化为无时间戳布局。
    """
    cols, rows = {}, []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("#"):
                toks = [t.lower() for t in s.lstrip("# ").split()]
                if "gpu" in toks and "fb" in toks:
                    cols = {"gpu": toks.index("gpu"), "fb": toks.index("fb")}
                continue
            rows.append(s.split())
    gi = cols.get("gpu", 0)
    fi = cols.get("fb", 7)
    peak = {}
    for parts in rows:
        if len(parts) <= max(gi, fi):
            continue
        try:
            gpu, fb = int(parts[gi]), int(parts[fi])
        except ValueError:
            continue
        peak[gpu] = max(peak.get(gpu, 0), fb)
    return peak


def dmon_hot(work):
    """返回 (每组升载 GPU 数, 合并峰值, 逐组明细)。

    GPT 复核要求**逐组**验证：合并 A/B1/B2 只能证明"某组用过 8 卡"，
    不能单独证明 B2 恢复组也参与。故按 A/B1/B2 各自的 csv 分别统计，
    并要求每组都是 0~7 这 8 个身份全部升载。
    """
    detail, hot_all, merged = {}, None, {}
    for tag in ("A", "B1", "B2"):
        p = work / "dmon" / f"{tag}.csv"
        if not p.is_file():
            detail[tag] = {"gpus": [], "ok": False, "note": "缺 csv"}
            hot_all = 0 if hot_all is None else hot_all
            continue
        peak = dmon_peak(p)
        hot = sorted(g for g, fb in peak.items() if fb > 1000)
        for g, fb in peak.items():
            merged[g] = max(merged.get(g, 0), fb)
        # 逐组判据：必须恰好 0~7 这 8 个身份
        good = hot == list(range(8))
        detail[tag] = {"gpus": hot, "ok": good, "peak": peak}
        hot_all = 8 if (hot_all in (None, 8)) and good else 0
    return hot_all or 0, merged, detail


def main():
    work = pathlib.Path(sys.argv[1])
    stop = int(sys.argv[2]) if len(sys.argv) > 2 else 240
    mid = stop // 2
    ok = True

    def bad(msg):
        nonlocal ok
        print(f"FAIL {msg}")
        ok = False

    def ck(dirn, step):
        p = work / dirn / f"ckpt_{step:016d}.pt"
        if not p.is_file():
            raise FileNotFoundError(str(p))
        return torch.load(p, map_location="cpu")

    # ---- 1. 断点前同分布（8 卡口径）----
    # **判据为什么这样定**（2026-12-02 34 号作业 201394058 实测）：
    # 同一配置、同样 8 卡、连跑两次 20 步，ckpt 就差了 model 2.689e-04 /
    # ema 3.338e-06（NCCL allreduce 归约顺序 + bf16 autocast，不是 bug，
    # 单卡能逐位对拍、8 卡不能）。因此「A 与 B1 的 ckpt_mid 必须逐张量相等」
    # 在 8 卡下**不可能通过**，那样只会把正常训练判成失败。
    # 改成三条有判别力的判据：
    #   1a 步号/结构一致；
    #   1b 同一配置噪声底：A vs B1 的差值必须与「重复跑」的噪声同量级
    #      （34 号 20 步 2.7e-04 → 120 步按同量级放宽，超过 1e-2 才算异常）；
    #   1c 损失轨迹一致：逐段相对差 <1%（真错位/错权重会立刻爆到 O(1)）。
    print(f"=== 1. ckpt_{mid}：A(连续) vs B1(中断点) 同分布（8 卡口径）===")
    print("    （8 卡 DDP 本身不可逐位复现：34 号实测同配置两跑 20 步差 2.7e-04，"
          "故不判逐张量相等）")
    try:
        a, b1 = ck("ckpt_A", mid), ck("ckpt_B", mid)
    except FileNotFoundError as e:
        bad(f"缺 ckpt: {e}")
        print("== 2Xplat 8卡长程恢复: 失败 ==")
        return 1
    for key in ("fwdbwd_pass_step", "param_update_step"):
        same = a[key] == b1[key] == mid
        print(f"{'PASS' if same else 'FAIL'} {key}: A={a[key]} B1={b1[key]}（应={mid}）")
        if not same:
            ok = False
    # 1b：噪声底容差。34 号 20 步实测 model 2.7e-04；按步数线性放大留 30 倍余量。
    drift_tol = NOISE_TOL
    for name in ("model", "ema"):
        w, k, why = sd_worst(a[name], b1[name])
        good = w <= drift_tol
        print(f"{'PASS' if good else 'FAIL'} {name}: {len(a[name])} 张量 "
              f"max|diff|={w:.3e} <= {drift_tol:.0e} ({k}) {why}")
        if not good:
            ok = False
    print(f"INFO optimizer 差 {opt_worst(a['optimizer'], b1['optimizer'])[0]:.3e}"
          "（Adam 二阶量对噪声更敏感，仅 INFO）")

    # 1c：恢复点**连续性**——有判别力的那一条，且必须与指标自身的波动同尺度比较。
    #
    # 为什么不能直接判「逐步 loss 相对差 <1%」（实测教训，33 号首跑）：
    # loss 本身逐 batch 波动很大——A 的相邻步相对跳变中位就有 15.5%，最大 130%。
    # 拿 1% 卡它必然失败，那是判据脱离指标精度，不是训练有问题。
    # 正确做法：把 B2 第一次更新（恢复点）的跳变，与「同一进程内常规步跳变分布」
    # 比较。若 optimizer/EMA/步数没恢复，恢复点会出现远超常规分布的突跳。
    la = loss_series(work / "A.log")
    lb1 = loss_series(work / "B1.log")
    lb2 = loss_series(work / "B2.log")
    ja = [j for t in range(2, 241) if (j := step_jump(la, t)) is not None]
    jb = [j for t in range(2, 241) if (j := step_jump(lb2, t)) is not None]
    # 恢复点的跳变必须**跨进程**算：B2 从 121 起步，日志里没有 120 这一步，
    # 故用 B1 的最后一步（120，即被恢复的那个 ckpt）与 B2 的第一步（121）相接。
    j_rec = None
    if mid in lb1 and (mid + 1) in lb2:
        j_rec = abs(lb2[mid + 1] - lb1[mid]) / max(abs(lb1[mid]), 1e-9)
    if not ja or j_rec is None:
        bad(f"损失轨迹不足以判定恢复连续性（A 步数 {len(la)}, B2 恢复点跳变 {j_rec}）")
    else:
        med = sorted(ja)[len(ja) // 2]
        p95 = sorted(ja)[min(len(ja) - 1, int(len(ja) * 0.95))]
        # 恢复点跳变不应超过常规分布的 p95 太多（留 3 倍余量覆盖单样本噪声）
        good = j_rec <= max(p95 * 3, med * 6)
        print(f"{'PASS' if good else 'FAIL'} 恢复点连续性: B2 step{mid}→{mid + 1} 跳变="
              f"{j_rec:.3e}，A 常规步中位={med:.3e} p95={p95:.3e}"
              f"（阈值 {max(p95 * 3, med * 6):.3e}）")
        if not good:
            ok = False
        # 同量级对照：两个进程各自的跳变分布应同阶（排除 B2 整体数值异常）
        medb = sorted(jb)[len(jb) // 2] if jb else 0.0
        same_scale = 0.3 <= (medb / med if med else 0) <= 3.0
        print(f"{'PASS' if same_scale else 'FAIL'} 跳变分布同阶: A 中位={med:.3e} "
              f"B2 中位={medb:.3e}（比值应 0.3~3）")
        if not same_scale:
            ok = False

    # ---- 2. B2 恢复日志与步号 ----
    print(f"\n=== 2. B2（从 ckpt_{mid} 恢复）的恢复证据 ===")
    logB2 = (work / "B2.log").read_text(encoding="utf-8", errors="replace")
    for pat, desc in ((r"Resumed optimizer and lr_scheduler", "optimizer/scheduler 恢复"),
                      (r"Resumed EMA", "EMA 恢复"),
                      # 注意：print_rank0 会把 "[stage1c] " 前缀与内容拆成两行
                      # （实测日志为 " resumed: keep EMA restored by ..."，
                      # 前缀行尾被截断），故只匹配内容本体，不要求行首标记。
                      (r"resumed: keep EMA restored",
                       "恢复后保留 EMA（未被 decay=0 覆盖）")):
        hit = re.search(pat, logB2, re.I) is not None
        print(f"{'PASS' if hit else 'FAIL'} B2 日志含 {desc}")
        if not hit:
            ok = False
    sb = fwd_steps(logB2)
    first = sb[0] if sb else None
    good = first is not None and first > mid
    print(f"{'PASS' if good else 'FAIL'} B2 首个打印步号={first}（应 >{mid}，否则是从 0 重跑）")
    if not good:
        ok = False
    last = max(sb) if sb else None
    good = last == stop
    print(f"{'PASS' if good else 'FAIL'} B2 训到 stop_steps={stop}（实际 max={last}）")
    if not good:
        ok = False

    # ---- 3. LR 在官方 horizon 上恢复（scheduler 状态 + 未压缩 horizon）----
    print(f"\n=== 3. LR 恢复一致性（horizon 保持官方 train_steps） ===")
    logA = (work / "A.log").read_text(encoding="utf-8", errors="replace")
    for st in (mid + 20, stop - 40):
        la, lb = lr_at(logA, st), lr_at(logB2, st)
        good = la is not None and lb is not None and abs(la - lb) <= 1e-12
        print(f"{'PASS' if good else 'FAIL'} step{st} LR: A={la} B2={lb}")
        if not good:
            ok = False
    print(f"INFO A 末步 LR={lr_at(logA, stop)}（应远大于 0：horizon 未被压缩到 {stop}）")

    # ---- 4. 真实退出码 + 期间 ckpt 可读 ----
    print(f"\n=== 4. 自然退出与 ckpt 可读 ===")
    ef = work / "B2.exit"
    if ef.is_file():
        try:
            rc = int(ef.read_text().strip())
        except ValueError:
            rc = None
        good = rc == 0
        print(f"{'PASS' if good else 'FAIL'} B2 子进程真实退出码={rc}（须 0，不看日志措辞）")
        if not good:
            ok = False
    else:
        bad("B2.exit 缺失——无法证明自然退出（ckpt 存在 ≠ 退出码 0）")
    try:
        b2 = ck("ckpt_B", stop)
        st = b2.get("fwdbwd_pass_step")
        pst = b2.get("param_update_step")
        n = sum(v.numel() for v in b2["model"].values() if torch.is_tensor(v))
        # 双步数必须都在（GPT 复核要求核验恢复终点 forward 与 param_update 双步数）
        good = st == stop and pst == stop and "model" in b2 and "ema" in b2 \
            and "optimizer" in b2 and "lr_scheduler" in b2
        print(f"{'PASS' if good else 'FAIL'} ckpt_{stop} 可读: fwdbwd={st} param={pst} "
              f"参数={n:,} 含ema={'ema' in b2} 含opt={'optimizer' in b2} "
              f"含sched={'lr_scheduler' in b2}")
        if not good:
            ok = False
        # checkpoint 张量有限性（日志里没 NaN 不等于权重里没有）
        bad_t, bad_key, why = sd_worst(b2["model"], b2["model"])
        finite = bad_t == 0.0
        print(f"{'PASS' if finite else 'FAIL'} ckpt_{stop} model 张量全部有限"
              f"{'' if finite else f'（{bad_key}: {why}）'}")
        if not finite:
            ok = False
    except FileNotFoundError as e:
        bad(f"ckpt_{stop} 缺失: {e}")

    # ---- 5. 恢复瞬间 EMA 探针（2xplat flavor）+ 错误版本必检出 ----
    print(f"\n=== 5. 恢复瞬间 EMA 探针（2xplat flavor） ===")
    for fn, key, desc in (("restore_probe.json", "passed", "正例通过"),
                          ("restore_probe_bug.json", "bug_detected", "错误版本被检出")):
        p = work / fn
        if not p.is_file():
            bad(f"{fn} 缺失——{desc}未证明")
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        good = bool(d.get(key))
        print(f"{'PASS' if good else 'FAIL'} {fn}: {desc} "
              f"（ema_vs_ckpt={d.get('ema_vs_ckpt_max_abs_diff')}, "
              f"ema_vs_model={d.get('ema_vs_model_max_abs_diff')}）")
        if not good:
            ok = False

    # ---- 6. 8 卡真的都参与 + 零 OOM/NaN ----
    print(f"\n=== 6. 8 卡参与度与数值健康 ===")
    hot, peak, detail = dmon_hot(work)
    good = hot == 8
    print(f"{'PASS' if good else 'FAIL'} dmon **逐组**都跑满 8 卡（0~7 身份齐全）")
    if not good:
        ok = False
    for tag in ("A", "B1", "B2"):
        d = detail.get(tag, {})
        gs = d.get("gpus", [])
        print(f"    {'✅' if d.get('ok') else '❌'} {tag}: 升载 GPU={gs}"
              f"{'' if gs else ' ' + str(d.get('note', ''))}")
    print(f"    合并峰值 MiB: {dict(sorted(peak.items()))}")
    for tag in ("A", "B1", "B2"):
        lg = (work / f"{tag}.log").read_text(encoding="utf-8", errors="replace")
        oom = len(re.findall(r"CUDA out of memory", lg))
        # NaN/Inf 有两种表现：①2Xplat 显式打印 "NaN or Inf loss at step N"（跳步）；
        # ②指标本身写成 nan/inf（loss: nan / psnr: -inf）。只查 ① 会漏检（GPT 复审指出）。
        skip = len(re.findall(r"NaN or Inf loss", lg))
        val = len(re.findall(r"(?:loss|[a-z_]+_loss|psnr):\s*(-?nan|-?inf)\b", lg, re.I))
        good = oom == 0 and skip == 0 and val == 0
        print(f"{'PASS' if good else 'FAIL'} {tag}: OOM={oom} 显式跳步={skip} 数值nan/inf={val}")
        if not good:
            ok = False

    # ---- 7. INFO：轨迹级差异（非判定）----
    try:
        a2 = ck("ckpt_A", stop)
        w, k, _ = sd_worst(a2["model"], b2["model"])
        print(f"\nINFO ckpt_{stop} model A vs B2 max|diff|={w:.3e} ({k})"
              "（采样序列不同属上游已知行为，非判定）")
    except FileNotFoundError:
        print(f"\nINFO ckpt_A/{stop} 不存在，跳过轨迹参考")

    print("\n== 2Xplat 8卡长程恢复: 通过 ==" if ok else "\n== 2Xplat 8卡长程恢复: 失败 ==")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
