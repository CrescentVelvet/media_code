#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Context 数量扫描：同一份 ckpt 下，用 2/4/6 个 context 视角渲染同一批 target，
看 PSNR 是否随 context 增加而饱和（收敛判据之一）。

设计要点（与正式评测同源，不另建口径）：
- 直接 import evaluate_stage1_native 的 build_model / load_ema_weights /
  eval_one_scene，数值路径与 55_eval_local_31.sh 完全一致。
- context 取 ctx6 fixture 的前 N 个（fixture 本身按固定顺序给出），target 始终是
  完整 8 帧，**不裁剪 target**，因此不同 N 的 PSNR 可直接相减。
- N 只取偶数：mvp.py:408 用 `g = v // self.group_size` 且 group_size=2，
  奇数视角会在 rearrange 处形状不匹配。

输出：<out_base>/ctxscan/<label>/ctx<N>/<scene>/metrics.json + 汇总 summary.json
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import evaluate_stage1_native as ev  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--fs-repo", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--scenes-file", default="")
    ap.add_argument("--scene-set", default="monitor31")
    ap.add_argument("--ctx-counts", default="2,4,6")
    ap.add_argument("--out-base", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import torch

    # FineSplat 的 `src` 包必须在 sys.path 上（eval_one_scene 内部
    # `from src.utils.dataset_utils import ...`）。主评测在 main() 里做同样的事，
    # 见 evaluate_stage1_native.py:799-805。
    fs_abs = os.path.abspath(os.path.expanduser(args.fs_repo))
    if fs_abs not in sys.path:
        sys.path.insert(0, fs_abs)

    counts = sorted({int(x) for x in args.ctx_counts.split(",") if x.strip()})
    for n in counts:
        if n % 2 != 0:
            raise SystemExit("ctx 数量必须为偶数（group_size=2），收到 %d" % n)
        if n < 2:
            raise SystemExit("ctx 数量至少 2，收到 %d" % n)

    # 复用主评测的清单解析与 fixture 校验
    class A:
        pass
    a = A()
    a.scene_set = args.scene_set
    a.scenes_file = args.scenes_file
    a.data_root = args.data_root
    a.fs_repo = args.fs_repo
    a.views = 6
    a.strict = False
    scene_ids, note = ev.resolve_scene_ids(a)

    fixture_path = os.path.join(args.fs_repo, "src/data/DL3DV/eval_ctx6_tgt8.json")
    fixture = ev.load_fixture(fixture_path)
    good, bad = ev.check_scenes(args.data_root, scene_ids, fixture)
    if bad:
        print("不可用场景 %d 个:" % len(bad))
        for s, why in bad[:10]:
            print("  %s %s" % (s[:12], why))
    ids = [s for s in scene_ids if s in set(good)] if good else scene_ids
    if args.limit:
        ids = ids[:args.limit]
    if not ids:
        raise SystemExit("没有可用场景")
    print("场景数: %d（不可用 %d）" % (len(ids), len(bad)))

    model, mcfg, meta = ev.build_model(args.config, args.repo)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    step = ev.load_ema_weights(model, ck)
    print("ckpt step=%s params=%d prope2=%s" %
          (step, sum(p.numel() for p in model.parameters()),
           meta["prope_grid_stage2"]))
    # 注意：MVPModel 覆写 train() 且不返回 self，`model.cuda().eval()` 会得到 None。
    # 见 evaluate_stage1_native.py:827-828 的同一处提醒。
    model = model.cuda()
    model.eval()

    label = args.label or os.path.splitext(os.path.basename(args.ckpt))[0]
    summary = {"ckpt": os.path.abspath(args.ckpt), "label": label, "step": str(step),
               "fixture": fixture_path, "n_scenes": len(ids), "ctx_counts": counts,
               "per_ctx": {}, "per_scene": {}}
    for n in counts:
        print("\n=== ctx=%d ===" % n)
        root = os.path.join(args.out_base, "ctxscan", label, "ctx%d" % n)
        os.makedirs(root, exist_ok=True)
        psnrs, ssims, lpipss, flats, corrs = [], [], [], [], []
        for k, sid in enumerate(ids):
            info = fixture[sid]
            ctx = list(info["context"])[:n]
            if len(ctx) < n:
                print("  [skip] %s fixture ctx 不足 %d" % (sid[:12], n))
                continue
            sub = {"context": ctx, "target": list(info["target"])}
            out_dir = os.path.join(root, sid)
            scene_dir = os.path.join(args.data_root, "test", sid)
            summ, diag = ev.eval_one_scene(model, mcfg, args.fs_repo, scene_dir,
                                          sid, sub, out_dir)
            psnrs.append(float(summ["psnr"]))
            ssims.append(float(summ["ssim"]))
            lpipss.append(float(summ["lpips"]))
            flats.append(float(diag["flat_baseline_psnr"]))
            corrs.append(float(diag["render_vs_gt_corr"]))
            summary["per_scene"].setdefault(sid, {})["ctx%d" % n] = {
                "psnr": float(summ["psnr"]),
                "ssim": float(summ["ssim"]),
                "lpips": float(summ["lpips"]),
                "flat_baseline_psnr": float(diag["flat_baseline_psnr"]),
                "render_vs_gt_corr": float(diag["render_vs_gt_corr"]),
            }
            print("  [%2d/%2d] %s psnr=%.3f flat=%.3f"
                  % (k + 1, len(ids), sid[:12], summ["psnr"],
                     diag["flat_baseline_psnr"]), flush=True)

        def m(v):
            return sum(v) / len(v) if v else float("nan")
        summary["per_ctx"]["ctx%d" % n] = {
            "n": len(psnrs),
            "psnr_mean": m(psnrs), "ssim_mean": m(ssims), "lpips_mean": m(lpipss),
            "flat_mean": m(flats), "corr_mean": m(corrs),
            "gain_over_flat": m(psnrs) - m(flats),
        }
        print("  -> PSNR mean %.6f  flat %.6f  gain %+.4f"
              % (m(psnrs), m(flats), m(psnrs) - m(flats)))

    # 相邻 ctx 的边际增益：判断是否饱和
    print("\n=== 边际增益（同一批场景、同一 target）===")
    prev = None
    for n in counts:
        cur = summary["per_ctx"]["ctx%d" % n]["psnr_mean"]
        if prev is not None:
            print("  ctx%d → ctx%d: %+0.4f dB" % (prev[0], n, cur - prev[1]))
        prev = (n, cur)

    sp = os.path.join(args.out_base, "ctxscan", label, "summary.json")
    os.makedirs(os.path.dirname(sp), exist_ok=True)
    with open(sp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("\nsummary: %s" % sp)


if __name__ == "__main__":
    main()
