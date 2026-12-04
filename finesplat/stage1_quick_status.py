#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""stage1_quick_status.py —— 一屏看完 1-a 训练：step / 耗时 / ckpt / loss / 评测 psnr。

为什么单独写：36 号原本在 shell 里拼 grep+awk+多段表格，输出近百行，重点被淹。
这里一次解析完，只打印 6 行核心 + 最多 3 行评测，异常才追加告警行。

用法：
  python stage1_quick_status.py --log <train.log> [--curve <curve.json>]
         [--elapsed-sec N] [--target 120000] [--ckpt-dir <dir>] [--window 5000]

--elapsed-sec 由调用方从 squeue %M 传入（日志本身没有时间戳，算不出真实墙钟）。
不给则不报"已跑/预计完成"，只报按步速推算的剩余时长。
"""
import argparse
import json
import os
import re
import sys
import time

STEP_RE = re.compile(r"For[a-z]*d step:\s*(\d+)")      # Forwad 是官方拼写错误，别改
PSNR_RE = re.compile(r"psnr:\s*(-?[0-9.]+)")
LOSS_RE = re.compile(r"(?<![a-z_])loss:\s*(-?[0-9.]+)")
ITER_RE = re.compile(r"Iter Time:\s*([0-9.]+)s")
CKPT_RE = re.compile(r"Saved checkpoint at step (\d+)")


def parse_log(path):
    """返回 (steps, iter_s, psnr, loss, saved_steps)。step 与指标分属相邻两行。"""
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


def bin_mean(pairs, last_step, width):
    """取末段 width 步的均值；返回 (mean, 上一段 mean or None, 该段步数)。"""
    lo = last_step - width
    prev_lo = last_step - 2 * width
    cur = [v for s, v in pairs if s > lo]
    prev = [v for s, v in pairs if prev_lo < s <= lo]
    cm = sum(cur) / len(cur) if cur else None
    pm = sum(prev) / len(prev) if prev else None
    return cm, pm, len(cur)


def arrow(cur, prev, digits=4):
    """数值 + 环比箭头；prev 缺失就只给数值。"""
    if cur is None:
        return "-"
    s = "%.*f" % (digits, cur)
    if prev is None:
        return s
    d = cur - prev
    if abs(d) < 10 ** (-digits) * 5:
        return s + "  ="
    return s + "  " + ("↑" if d > 0 else "↓") + ("%.*f" % (digits, abs(d)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--curve", default="")
    ap.add_argument("--elapsed-sec", type=int, default=0)
    ap.add_argument("--time-limit-sec", type=int, default=0)
    ap.add_argument("--target", type=int, default=120000)
    ap.add_argument("--ckpt-dir", default="")
    ap.add_argument("--window", type=int, default=5000)
    ap.add_argument("--ctx-tgt-tol", type=float, default=0.5)
    a = ap.parse_args()

    if not os.path.exists(a.log):
        print("❌ 没有日志 %s" % a.log)
        return 1
    steps, iters, psnrs, losses, saved = parse_log(a.log)
    if not steps:
        print("❌ 日志里没解析到 step（格式可能变了）")
        return 1

    first, last = steps[0], steps[-1]
    now = time.time()

    # ── step ──
    pct = 100.0 * last / a.target if a.target else 0.0
    print("step     {:,} / {:,}   {:.1f}%".format(last, a.target, pct))

    # ── 耗时：优先用真实墙钟，没有就只按步速推 ──
    med = sorted(iters)[len(iters) // 2] if iters else 0.0
    eff = (a.elapsed_sec / (last - first)) if (a.elapsed_sec > 0 and last > first) else med
    part = []
    if a.elapsed_sec > 0:
        el_h = a.elapsed_sec / 3600.0
        tl = (" / %.0fh" % (a.time_limit_sec / 3600.0)) if a.time_limit_sec else ""
        part.append("已跑 %.1fh%s" % (el_h, tl))
    if med:
        part.append("%.2fs/step 中位" % med)
    rem = max(0, a.target - last)
    eta_s = rem * eff if eff else 0
    if eta_s:
        part.append("剩余 %.1fh" % (eta_s / 3600.0))
        part.append("预计 %s 完成" % time.strftime("%m-%d %H:%M", time.localtime(now + eta_s)))
        if a.elapsed_sec > 0:
            part.append("按当前步速全程 %.0fh" % ((a.elapsed_sec + eta_s) / 3600.0))
    print("耗时     " + "  ·  ".join(part))

    # ── ckpt ──
    # 目录是跨轮次共享的，R1 日志末步 25,660 时目录里已有 40,000（R2 产物）。
    # 只认「落盘步 <= 日志末步」的，否则会把后续轮次当成这一轮的进度。
    ck_line = []
    if saved:
        ck_line.append("最近存 {:,}".format(saved[-1]))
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
        if on_disk:
            st, p = max(on_disk)
            mt = time.strftime("%m-%d %H:%M", time.localtime(
                os.path.getmtime(os.path.join(a.ckpt_dir, p))))
            ck_line.append("落盘 {:,} @ {}".format(st, mt))
    nxt = (last // 5000 + 1) * 5000
    if nxt <= a.target:
        ck_line.append("下一个 {:,}（每 5K）".format(nxt))
    print("ckpt     " + "  ·  ".join(ck_line) if ck_line else "ckpt     -")

    # ── loss / 训练 psnr ──
    lm, lprev, ln = bin_mean(losses, last, a.window)
    if lm:
        print("loss     %s   末段 %s 步均值" % (arrow(lm, lprev), "{:,}".format(ln)))
    else:
        print("loss     -")
    pm, pprev, _ = bin_mean(psnrs, last, a.window)
    if pm:
        print("psnr     %s   训练集（非泛化）" % arrow(pm, pprev, digits=3))
    else:
        print("psnr     -")

    # ── 评测曲线：末 3 点 + 峰值 ──
    warns = []
    if a.curve and os.path.exists(a.curve):
        try:
            rows = json.load(open(a.curve, encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            rows = []
            warns.append("curve.json 读取失败: %s" % e)
        if rows:
            rows.sort(key=lambda r: r.get("step", 0))
            # curve.json 是全轮次累积的：只看「评测步 <= 日志末步」的点，
            # 否则看 R1 日志会显示 R2 后来跑出来的评测，张冠李戴。
            rows = [r for r in rows if (r.get("step") or 0) <= last] or rows
            best = max(rows, key=lambda r: r.get("ctx_psnr_mean") or -1e9)
            for r in rows[-3:]:
                d = (r.get("ctx_psnr_mean") or 0) - (best.get("ctx_psnr_mean") or 0)
                tag = "  ← 峰值" if r is best else ("  %+.2f vs 峰值" % d)
                print("评测     {:,}  ctx {:.3f}  tgt {:.3f}  {}".format(
                    r.get("step", 0), r.get("ctx_psnr_mean") or 0,
                    r.get("tgt_psnr_mean") or 0, tag))
            lastev = rows[-1]
            dm = lastev.get("ctx_minus_tgt_db")
            if dm is not None and abs(dm) > a.ctx_tgt_tol:
                warns.append("ctx/tgt 脱钩 %.2fdB（阈值 %.1f）" % (dm, a.ctx_tgt_tol))
            # 停滞：末两点 ctx 增益增幅
            if len(rows) >= 3:
                g1 = rows[-3].get("ctx_gain_over_flat_db")
                g2 = rows[-1].get("ctx_gain_over_flat_db")
                if g1 is not None and g2 is not None and (g2 - g1) < 0.2:
                    warns.append("ctx 增益停滞（末两点 %+.2f dB）" % (g2 - g1))
            latest = rows[-1]
            ev = latest.get("step")
            if ev and last - ev > 6000:
                warns.append("最新评测停在 {:,}，落后训练 {:,} 步".format(ev, last - ev))
    else:
        print("评测     ⏳ 还没有 curve.json")

    # ── 健康：只在异常时说话，正常不占行 ──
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
    if warns:
        print("⚠️  " + "  ·  ".join(warns))
    else:
        print("✅  OOM 0 · NaN 0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
