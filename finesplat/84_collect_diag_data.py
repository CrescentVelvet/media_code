#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""84 号：从服务器抓取 Stage-1 诊断所需的全部数字，落成 JSON（供 85 号生成 HTML）。

## 为什么单独一个抓取脚本
HTML 里的每个数字都必须能回原文核对。本脚本只做「读日志/读 ckpt → 写 JSON」，
不做任何推断；推断写在 85 号的模板里，且每条都标出处。

## 数据源（全部在蓝区 H100）
| 用途 | 路径 |
|---|---|
| 1-a 训练曲线 | `/data/sata/00950754/stage1_formal/logs/1a_r2.log`（120K 完整） |
| 1-b 训练曲线 | `/data/sata/00950754/stage1_formal/logs/1b_formal.log`（**只到 57800**） |
| 1-b 全档评测 | `/data/sata/00950754/ctx_fit_1b/step*/ctxfit/summary.json`（17 档） |
| 1-c 训练日志 | `/data/sata/00950754/stage1_formal/logs/1c_formal.log` |
| 1-b ckpt 完整性 | `/data/sata/00950754/stage1_formal/ckpt_1b/*.pt` |
| 桶探针 | `/data/sata/00950754/probe_1c_buckets/*_20.log` |
| 暖启动对照 | `/data/sata/00950754/warmstart_ab/{warm,cold}_200.log` |
| 官方 1-c | `/data/00950754/repos/FineSplat/pretrained_weights/train/stage1_224res.pt` |

⚠️ **1-b 日志缺口（已核实）**：`1b_formal.log` mtime 12-08 22:03、末步 57800；
   而 85K ckpt 是 12-09 18:10 落盘 ⇒ **57800→85000 那 27200 步的日志不存在**。
   1-b 的 85K 段只能用 `ctx_fit_1b` 的评测数字与 ckpt 内部 `param_update_step` 佐证。

## 用法（在服务器上跑）
    python 84_collect_diag_data.py --out /tmp/stage1_diag.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics
import sys

PAT = ("Param update step: +([0-9]+)[)] * [|] *Iter [Tt]ime: *([0-9.]+)s * [|] *"
       "LR: *([0-9.eE+-]+) *loss: *([0-9.]+) * [|] *l2_loss: *([0-9.]+) * [|] *"
       "psnr: *([0-9.]+)")

S = "/data/sata/00950754/stage1_formal"
OUT = {
    "1a_curve": [], "1b_curve": [], "1c_curve": [],
    "1b_eval": [], "1b_ckpt": [], "buckets": {}, "warmstart": {},
    "notes": {},
}


def parse_train_log(path):
    """解析训练日志 → [{step, iter, lr, loss, l2, psnr}]（按 step 升序）。"""
    if not os.path.isfile(path):
        return []
    txt = open(path, errors="replace").read().replace("\n", " ")
    rows = sorted([(int(m[0]), float(m[1]), float(m[2]), float(m[3]),
                    float(m[4]), float(m[5])) for m in re.findall(PAT, txt)])
    return [{"step": r[0], "iter": r[1], "lr": r[2], "loss": r[3],
             "l2": r[4], "psnr": r[5]} for r in rows]


def window_agg(rows, width):
    """按步数窗口聚合（均值），用于画曲线。"""
    if not rows:
        return []
    out, lo = [], 0
    top = rows[-1]["step"]
    while lo < top:
        seg = [r for r in rows if lo < r["step"] <= lo + width]
        if seg:
            out.append({
                "lo": lo, "hi": lo + width, "n": len(seg),
                "loss": statistics.mean(r["loss"] for r in seg),
                "psnr": statistics.mean(r["psnr"] for r in seg),
                "l2": statistics.mean(r["l2"] for r in seg),
                "lr": statistics.mean(r["lr"] for r in seg),
                "iter": statistics.mean(r["iter"] for r in seg),
            })
        lo += width
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    # ---- 1. 三段训练曲线 ----
    for key, path in (("1a_curve", os.path.join(S, "logs/1a_r2.log")),
                      ("1b_curve", os.path.join(S, "logs/1b_formal.log")),
                      ("1c_curve", os.path.join(S, "logs/1c_formal.log"))):
        rows = parse_train_log(path)
        OUT[key] = rows
        OUT["notes"][key] = {
            "path": path,
            "n_rows": len(rows),
            "step_min": rows[0]["step"] if rows else None,
            "step_max": rows[-1]["step"] if rows else None,
            "mtime": os.path.getmtime(path) if os.path.isfile(path) else None,
        }
        print("%-10s %6d 条  step %s..%s"
              % (key, len(rows),
                 rows[0]["step"] if rows else "-", rows[-1]["step"] if rows else "-"))

    # ---- 2. 1-b 全档 ctx-fit 评测 ----
    ev = []
    for d in sorted(glob.glob("/data/sata/00950754/ctx_fit_1b/step*")):
        sp = int(os.path.basename(d).replace("step", ""))
        sj = os.path.join(d, "ctxfit", "summary.json")
        if not os.path.isfile(sj):
            continue
        j = json.load(open(sj, encoding="utf-8"))
        ev.append({"step": sp,
                   "tgt_psnr": j.get("tgt_psnr_mean"),
                   "ctx_psnr": j.get("ctx_psnr_mean"),
                   "ctx_minus_tgt": j.get("ctx_minus_tgt_db"),
                   "tgt_flat": j.get("tgt_flat_baseline"),
                   "tgt_gain": j.get("tgt_gain_over_flat_db"),
                   "n_scenes": j.get("n_scenes"),
                   "ckpt_sha_partial": j.get("ckpt_sha256_partial", "")[:16]})
    ev.sort(key=lambda r: r["step"])
    OUT["1b_eval"] = ev
    print("1b_eval    %6d 档" % len(ev))

    # ---- 2b. 1-a 全档 ctx-fit 评测（86 号产出）----
    # ⚠️ summary.json 直接在 step 目录下，**不在 ctxfit/ 子目录**——
    #    那是 ctx_fit_1b 那次的额外包装层（50 号把 --out 当最终目录）。
    a_ev = []
    for d in sorted(glob.glob("/data/sata/00950754/ctx_fit_1a/step*")):
        sp = int(os.path.basename(d).replace("step", ""))
        sj = os.path.join(d, "summary.json")
        if not os.path.isfile(sj):
            continue
        j = json.load(open(sj, encoding="utf-8"))
        if j.get("tgt_psnr_mean") is None:
            continue
        a_ev.append({"step": sp,
                     "tgt_psnr": j.get("tgt_psnr_mean"),
                     "ctx_psnr": j.get("ctx_psnr_mean"),
                     "ctx_minus_tgt": j.get("ctx_minus_tgt_db"),
                     "tgt_flat": j.get("tgt_flat_baseline"),
                     "tgt_ge_ratio": j.get("tgt_ge_ratio"),
                     "n_scenes": j.get("n_scenes"),
                     "verdict": (j.get("verdict") or "")[:60],
                     "ckpt_sha_partial": j.get("ckpt_sha256_partial", "")[:16]})
    a_ev.sort(key=lambda r: r["step"])
    OUT["1a_eval"] = a_ev
    print("1a_eval    %6d 档" % len(a_ev))

    # ---- 2c. 1-a ckpt 完整性（逐份 torch.load，25 份）----
    # ⚠️ import torch 必须在**首次使用之前**；原本在 1-b 段才 import，
    #    新增的 1-a 段在它前面 → 会 NameError。
    import torch
    a_ck = []
    for p in sorted(glob.glob(os.path.join(S, "ckpt_1a/ckpt_*.pt"))):
        name = os.path.basename(p)
        item = {"name": name, "size_gb": round(os.path.getsize(p) / 1e9, 2)}
        try:
            c = torch.load(p, map_location="cpu", weights_only=False)
            item["ok"] = True
            item["step"] = c.get("param_update_step")
            item["last_lr"] = (c.get("lr_scheduler", {}).get("_last_lr") or [None])[0]
        except Exception as e:
            item["ok"] = False
            item["err"] = "%s: %s" % (type(e).__name__, str(e)[:90])
        a_ck.append(item)
    OUT["1a_ckpt"] = a_ck
    print("1a_ckpt    %6d 份，损坏 %d" % (len(a_ck), sum(1 for x in a_ck if not x["ok"])))

    # ---- 3. 1-b ckpt 完整性（只读顶层键，快）----
    ck = []
    for p in sorted(glob.glob(os.path.join(S, "ckpt_1b/*.pt"))):
        name = os.path.basename(p)
        item = {"name": name, "size_gb": round(os.path.getsize(p) / 1e9, 2)}
        try:
            c = torch.load(p, map_location="cpu", weights_only=False)
            item["ok"] = True
            item["step"] = c.get("param_update_step")
            item["last_epoch"] = c.get("lr_scheduler", {}).get("last_epoch")
            item["last_lr"] = (c.get("lr_scheduler", {}).get("_last_lr") or [None])[0]
        except Exception as e:
            item["ok"] = False
            item["err"] = "%s: %s" % (type(e).__name__, str(e)[:90])
        ck.append(item)
    OUT["1b_ckpt"] = ck
    print("1b_ckpt    %6d 份，损坏 %d" % (len(ck), sum(1 for x in ck if not x["ok"])))

    # ---- 4. 桶探针 ----
    for tag in ("baseline", "b24", "b32"):
        p = "/data/sata/00950754/probe_1c_buckets/%s_20.log" % tag
        rows = parse_train_log(p)
        if not rows:
            continue
        OUT["buckets"][tag] = {
            "n_rows": len(rows),
            "step_max": rows[-1]["step"],
            "iter_last": rows[-1]["iter"],
            "psnr_last": rows[-1]["psnr"],
            "loss_last": rows[-1]["loss"],
            "oom": open(p, errors="replace").read().lower().count("out of memory"),
        }
    # full 用 full2_20.log（修正 res_dict 后重跑的那次）
    p = "/data/sata/00950754/probe_1c_buckets/full2_20.log"
    rows = parse_train_log(p)
    if rows:
        OUT["buckets"]["full"] = {
            "n_rows": len(rows), "step_max": rows[-1]["step"],
            "iter_last": rows[-1]["iter"], "psnr_last": rows[-1]["psnr"],
            "loss_last": rows[-1]["loss"],
            "oom": open(p, errors="replace").read().lower().count("out of memory"),
        }
    print("buckets    %s" % list(OUT["buckets"]))

    # ---- 5. 暖启动对照 ----
    for arm in ("warm", "cold"):
        p = "/data/sata/00950754/warmstart_ab/%s_200.log" % arm
        rows = parse_train_log(p)
        if rows:
            OUT["warmstart"][arm] = {
                "n_rows": len(rows),
                "first": rows[0], "last": rows[-1],
                "loss_first20": statistics.mean(r["loss"] for r in rows[:20]),
                "loss_last20": statistics.mean(r["loss"] for r in rows[-20:]),
                "psnr_first20": statistics.mean(r["psnr"] for r in rows[:20]),
                "psnr_last20": statistics.mean(r["psnr"] for r in rows[-20:]),
                "rows": rows,
            }
    print("warmstart  %s" % list(OUT["warmstart"]))

    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(OUT, f, ensure_ascii=False, indent=1)
    print("\n💾 %s  %.1f MB" % (a.out, os.path.getsize(a.out) / 1e6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
