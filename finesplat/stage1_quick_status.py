#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stage1_quick_status.py —— 一屏看完 1-a 训练：进度 / 耗时 / 存档 / loss / 评测 psnr。

为什么单独写：36 号原本在 shell 里拼 grep+awk+多段表格，输出近百行，重点被淹。
这里一次解析完，只打印核心几行，异常才追加告警。

颜色：默认 auto（只在 tty 下上色），NO_COLOR=1 或 --color=never 可关。
loss / psnr 给最近 3 个分箱的均值，便于看趋势（单条日志值噪声大，不能看方向）。

用法：
  python stage1_quick_status.py --log <train.log> [--curve <curve.json>]
         [--elapsed-sec N] [--time-limit-sec N] [--target 120000]
         [--ckpt-dir <dir>] [--ckpt-every 5000]
         [--trend-bins 3] [--trend-width 2000] [--color auto]
"""
import argparse
import json
import math
import os
import re
import sys
import time

STEP_RE = re.compile(r"For[a-z]*d step:\s*(\d+)")      # Forwad 是官方拼写错误，别改
PSNR_RE = re.compile(r"psnr:\s*(-?[0-9.]+)")
LOSS_RE = re.compile(r"(?<![a-z_])loss:\s*(-?[0-9.]+)")
ITER_RE = re.compile(r"Iter Time:\s*([0-9.]+)s")
CKPT_RE = re.compile(r"Saved checkpoint at step (\d+)")


# ── 颜色 ────────────────────────────────────────────────────────
class C:
    on = False
    R = "\033[0m"
    B = "\033[1m"
    DIM = "\033[2m"
    RED = "\033[31m"
    GRN = "\033[32m"
    YEL = "\033[33m"
    BLU = "\033[34m"
    MAG = "\033[35m"
    CYN = "\033[36m"
    GRY = "\033[90m"


def setup_color(mode):
    if mode == "always":
        C.on = True
    elif mode == "never":
        C.on = False
    else:  # auto
        C.on = sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def col(s, c):
    # 空串不套色：否则会多出一对多余的 reset 转义码
    return ("%s%s%s" % (c, s, C.R)) if (C.on and s) else s


# ── 解析 ────────────────────────────────────────────────────────
def parse_log(path):
    """返回 (steps, iter_s, psnr[(step,val)], loss[(step,val)], saved_steps)。

    step 行与 psnr/loss 行是相邻两行，故按「当前 step」状态机跨行取值。
    """
    steps, iters, psnrs, losses, saved = [], [], [], [], []
    cur = None
    with open(path, errors="ignore") as f:
        for line in f:
            m = STEP_RE.search(line)
            if m:
                cur = int(m.group(1))
                steps.append(cur)
                it = ITER_RE.search(line)
                if it:
                    iters.append(float(it.group(1)))
                continue
            ms = CKPT_RE.search(line)
            if ms:
                saved.append(int(ms.group(1)))
                continue
            if cur is None:
                continue
            mp = PSNR_RE.search(line)
            if mp:
                psnrs.append((cur, float(mp.group(1))))
                ml = LOSS_RE.search(line)
                if ml:
                    losses.append((cur, float(ml.group(1))))
    return steps, iters, psnrs, losses, saved


def recent_bins(pairs, last_step, width, n=3):
    """从末步往前切 n 个 width 步的箱，返回 [(lo, hi, mean)]，时间升序。

    用箱均值而不是单条日志值：print_every=20 的单点噪声足以掩盖真实趋势。
    """
    out = []
    for i in range(n):
        hi = last_step - i * width
        lo = hi - width
        vals = [v for s, v in pairs if lo < s <= hi]
        if vals:
            out.append((lo, hi, sum(vals) / len(vals)))
    out.reverse()
    return out


def trend_split(vals, lower_is_better, tol_abs=0.0, tol_rel=0.0):
    """整段（首→末）与末档（次末→末）分开判，返回 [(箭头, 颜色), (箭头, 颜色)]。

    这里以前是单箭头、只比末两档、且 loss/psnr 共享一个 1% 相对阈值（旧
    trend_arrow）。后果是「0.1917 → 0.0875 → 0.0885」这种整段降 54%、末档升
    1.1% 的行只显示一个红 ↑，被读成「loss 在上升」；同一次里 psnr 末档 −0.168
    又因 1% 阈值（0.19 dB）判成 '='，一行里两个指标互相打脸。

    现在两段各判各的，阈值按指标给：loss 用相对（--tol-loss-pct），psnr 用
    绝对 dB（--tol-psnr-db）。理由见 2026-12-07 的 39 号报告问题。
    """
    if len(vals) < 2:
        return ("", C.GRY), ("", C.GRY)

    def judge(d, base):
        tol = max(tol_abs, abs(base) * tol_rel)
        if abs(d) <= tol:
            return "=", C.YEL
        better = (d < 0) if lower_is_better else (d > 0)
        return ("↓" if d < 0 else "↑"), (C.GRN if better else C.RED)

    # 整段的容差基准取首箱（跨度大，基准必须是起点），末档取次末箱。
    return (judge(vals[-1] - vals[0], vals[0]),
            judge(vals[-1] - vals[-2], vals[-2]))


def bar(pct, width=22):
    """进度条；颜色按完成度分档，扫一眼就知道走到哪。"""
    filled = int(round(width * pct / 100.0))
    filled = max(0, min(width, filled))
    body = "█" * filled + "░" * (width - filled)
    if pct >= 90:
        c = C.GRN
    elif pct >= 50:
        c = C.CYN
    elif pct >= 20:
        c = C.BLU
    else:
        c = C.YEL
    return col(body, c)


def hhmm(ts):
    return time.strftime("%m-%d %H:%M", time.localtime(ts))


def dur(sec):
    """秒 -> 人读时长：分钟级给 m，小时级给 h，长于两天给 d+h。"""
    if sec < 0:
        return "-"
    h = sec / 3600.0
    if h < 1:
        return "%.0fm" % (sec / 60.0)
    if h < 48:
        return "%.1fh" % h
    return "%.1fd" % (h / 24.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--curve", default="")
    ap.add_argument("--elapsed-sec", type=int, default=0)
    ap.add_argument("--time-limit-sec", type=int, default=0)
    ap.add_argument("--target", type=int, default=120000)
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--ckpt-every", type=int, default=5000)
    ap.add_argument("--trend-bins", type=int, default=3)
    ap.add_argument("--trend-width", type=int, default=2000)
    ap.add_argument("--tol-loss-pct", type=float, default=1.0,
                    help="loss 趋势容差（相对百分比）；箱均值噪声约 1%%")
    ap.add_argument("--tol-psnr-db", type=float, default=0.05,
                    help="psnr 趋势容差（绝对 dB）；不能用相对百分比，"
                         "18dB 的 1%%=0.19dB 会把真实的 0.17dB 变化藏掉")
    ap.add_argument("--window", type=int, default=0,
                    help="末段均值窗口，0 表示取 trend-width")
    ap.add_argument("--ctx-tgt-tol", type=float, default=0.5)
    ap.add_argument("--no-eval", action="store_true",
                    help="该阶段根本不产出 curve.json（如 1-c 换 2Xplat 仓，"
                         "50/51 评测栈构造不出 TwoExpertModel）。"
                         "此时不要打印「还没有 curve.json」——那是能力缺失，"
                         "不是还没跑到，天天刷会让人当成评测挂了。")
    ap.add_argument("--color", default="auto", choices=("auto", "always", "never"))
    a = ap.parse_args()
    setup_color(a.color)

    if not os.path.exists(a.log):
        print("❌ 没有日志 %s" % a.log)
        return 1
    steps, iters, psnrs, losses, saved = parse_log(a.log)
    if not steps:
        print("❌ 日志里没解析到 step（格式可能变了）")
        return 1

    first, last = steps[0], steps[-1]
    now = time.time()
    window = a.window or a.trend_width
    warns = []
    notes = []   # 预期内的说明，不算告警（如 watchdog 已停导致的评测落后）

    # ── 步速与时间基准 ──
    med = sorted(iters)[len(iters) // 2] if iters else 0.0
    # 有效步速：真实墙钟 / 本日志实际推进的步数（含存盘、评测抢占）
    eff = (a.elapsed_sec / float(last - first)) if (a.elapsed_sec > 0 and last > first) else med

    def eta(sec):
        return now + sec

    # ── 🎯 进度 ──
    pct = 100.0 * last / a.target if a.target else 0.0
    print("")
    print("%s   %s / %s   %s   %s" % (
        col("🎯 进度", C.B),
        col("{:,}".format(last), C.B),
        "{:,}".format(a.target),
        bar(pct),
        col("%.1f%%" % pct, C.B)))

    # ── ⏱️ 耗时（含距下次存档倒计时） ──
    nxt_ck = (last // a.ckpt_every + 1) * a.ckpt_every
    parts = []
    if a.elapsed_sec > 0:
        tl = ("/%.0fh" % (a.time_limit_sec / 3600.0)) if a.time_limit_sec else ""
        parts.append("已跑 %s%s" % (col(dur(a.elapsed_sec), C.CYN), tl))
    if med:
        parts.append("%.2fs/步" % med)
    if nxt_ck <= a.target and eff:
        sec = (nxt_ck - last) * eff
        parts.append("%s 还有 %s（约 %s）" % (
            col("距下个存档 " + "{:,}".format(nxt_ck), C.MAG),
            col(dur(sec), C.MAG), hhmm(eta(sec))))
    rem = max(0, a.target - last)
    if eff and rem:
        parts.append("剩余 %s" % col(dur(rem * eff), C.CYN))
        parts.append("预计完成 %s" % col(hhmm(eta(rem * eff)), C.CYN))
    print("%s   %s" % (col("⏱️ 耗时", C.B), "  ·  ".join(parts)))

    # ── 💾 存档 ──
    # 目录是跨轮次共享的：R1 日志末步 25,660 时目录里已有 R2 的 40,000。
    # 只认「落盘步 <= 日志末步」，否则会把后续轮次当成这一轮进度。
    ck = []
    if saved:
        ck.append("最近 %s" % col("{:,}".format(saved[-1]), C.B))
    cnt = 0
    if a.ckpt_dir and os.path.isdir(a.ckpt_dir):
        on_disk = []
        for p in os.listdir(a.ckpt_dir):
            if not p.endswith(".pt"):
                continue
            m = re.search(r"(\d+)", p.replace("ckpt_", ""))
            if m:
                st = int(m.group(1))
                if st <= last:
                    on_disk.append((st, p))
        cnt = len(on_disk)
        if on_disk:
            st, p = max(on_disk)
            mt = hhmm(os.path.getmtime(os.path.join(a.ckpt_dir, p)))
            ck.append("落盘 {:,} @ {}".format(st, mt))
    if cnt:
        ck.append(col("共 %d 份" % cnt, C.GRY))
    if nxt_ck <= a.target:
        ck.append("下次 %s" % col("{:,}".format(nxt_ck), C.MAG))
    print("%s   %s" % (col("💾 存档", C.B), "  ·  ".join(ck) if ck else "-"))

    # ── 📉 loss / 📈 psnr：最近 N 个分箱 ──
    # emoji 是指标身份（loss 越小越好），不表示方向；方向一律看箭头。
    # 箭头分「整段」「末档」两段给，避免把整段下降读成上升。
    for label, pairs, lower_better, digits, unit, (ta, tr) in (
            ("📉 loss", losses, True, 4, "", (0.0, a.tol_loss_pct / 100.0)),
            ("📈 psnr", psnrs, False, 3, "  训练集", (a.tol_psnr_db, 0.0))):
        bins = recent_bins(pairs, last, a.trend_width, a.trend_bins)
        if not bins:
            print("%s   -" % col(label, C.B))
            continue
        vals = [b[2] for b in bins]
        (ga, gc), (la, lc) = trend_split(vals, lower_better, ta, tr)
        pct = 100.0 * (vals[-1] - vals[0]) / abs(vals[0]) if vals[0] else 0.0
        seq = col(" → ".join("%.*f" % (digits, v) for v in vals), gc)
        span = col("[每 %s 步]" % "{:,}".format(a.trend_width), C.GRY)
        # 整段箭头后面带上总变化幅度，否则「0.1917 → 0.0885」的方向要靠自己算
        bits = [seq]
        if len(vals) >= 2:
            bits.append(col(la, lc) + "末档")
        if ga:
            bits.append(col("%s 整段 %+.1f%%" % (ga, pct), gc))
        bits.append(span)
        if unit:
            bits.append(col(unit.strip(), C.GRY))
        print("%s   %s" % (col(label, C.B), "  ".join(bits)))

    # ── 🔬 评测曲线：末 3 点 + 峰值 ──
    # --no-eval：该阶段压根没有 curve.json（评测栈不支持其模型类），整段跳过。
    if a.no_eval:
        pass
    elif a.curve and os.path.exists(a.curve):
        try:
            rows = json.load(open(a.curve, encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            rows = []
            warns.append("curve.json 读取失败: %s" % e)
        if rows:
            rows.sort(key=lambda r: r.get("step", 0))
            # curve.json 全轮次累积：只看「评测步 <= 日志末步」，否则张冠李戴
            rows = [r for r in rows if (r.get("step") or 0) <= last] or rows
            best = max(rows, key=lambda r: r.get("ctx_psnr_mean") or -1e9)
            tail = rows[-3:]
            for i, r in enumerate(tail):
                d = (r.get("ctx_psnr_mean") or 0) - (best.get("ctx_psnr_mean") or 0)
                if r is best:
                    tag = col("← 峰值", C.GRN + C.B)
                else:
                    tag = col("%+.2f vs 峰值" % d, C.RED if d < -1 else C.YEL)
                lab = col("🔬 评测", C.B) if i == 0 else " " * 8
                print("%s   %s   ctx %s   tgt %s   %s" % (
                    lab,
                    "{:,}".format(r.get("step", 0)),
                    col("%.3f" % (r.get("ctx_psnr_mean") or 0), C.CYN),
                    col("%.3f" % (r.get("tgt_psnr_mean") or 0), C.GRY),
                    tag))
            lastev = rows[-1]
            dm = lastev.get("ctx_minus_tgt_db")
            # ctx = 已观测视角自重建，tgt = held-out。新版评测口径（50 号
            # 980822d 起）下两者本就有 ~1dB 的泛化落差，**绝对差不是异常**，
            # 只有「差在持续扩大」才说明模型往过拟合/退化走。旧版按 |dm|>0.5
            # 判会把这个正常落差天天报成告警（1-a 的 115K/120K、1-b 全程都中招）。
            if dm is not None:
                dprev = rows[-2].get("ctx_minus_tgt_db") if len(rows) >= 2 else None
                if dprev is not None and (dm - dprev) > a.ctx_tgt_tol:
                    warns.append("ctx/tgt 差在扩大 %.2f→%.2f dB（步进 >%.1f）"
                                 % (dprev, dm, a.ctx_tgt_tol))
                elif abs(dm) > 3.0:
                    warns.append("ctx/tgt 差 %.2fdB 过大，需核查评测口径" % dm)
            if len(rows) >= 3:
                g1 = rows[-3].get("ctx_gain_over_flat_db")
                g2 = rows[-1].get("ctx_gain_over_flat_db")
                if g1 is not None and g2 is not None and (g2 - g1) < 0.2:
                    warns.append("ctx 增益停滞（末两点 %+.2f dB）" % (g2 - g1))
            ev = lastev.get("step")
            if ev and last - ev > 6000:
                # watchdog 已停（slurm 停用后评测随作业一起被杀），这条落后
                # 会一直存在且是预期内的，不能再当告警刷存在感，降为说明。
                notes.append("评测停在 {:,}（落后训练 {:,} 步）：watchdog 已停，属预期".format(
                    ev, last - ev))
    else:
        print("%s   ⏳ 还没有 curve.json" % col("🔬 评测", C.B))

    # ── 健康：正常一行带过，异常才啰嗦 ──
    oom = 0
    nan = 0
    with open(a.log, errors="ignore") as f:
        for line in f:
            if "CUDA out of memory" in line:
                oom += 1
            elif "NaN or Inf loss detected" in line:
                nan += 1
    if oom:
        warns.append("OOM %d 行" % oom)
    if nan:
        warns.append("NaN 跳步 %d 次" % nan)
    if notes:
        print("%s   %s" % (col("ℹ️  说明", C.GRY),
                           col("  ·  ".join(notes), C.GRY)))
    if warns:
        print("%s   %s" % (col("⚠️  告警", C.YEL + C.B),
                           col("  ·  ".join(warns), C.YEL)))
    else:
        print("%s   %s" % (col("✅ 健康", C.B),
                           col("OOM 0 · NaN 0 · 无需干预", C.GRN)))
    print("")
    return 0


if __name__ == "__main__":
    sys.exit(main())
