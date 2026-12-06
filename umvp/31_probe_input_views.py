#!/usr/bin/env python3
"""U-MVP 输入视角数约束的量化探针（回答「补帧给对比实验带来什么变化」）。

三个问题，逐个用数值回答：

  Q1 补帧数量有没有害？      v=16(all_dup) / 16(uniform) / 32 / 48
  Q2 能不能改 gs 来少补帧？   v=16 下 gs=1/2/4；v=12 下 gs=3（只需补 2 帧）
  Q3 重复帧是否让高斯数虚高？ 直接数 predict_gaussians 输出形状

统一口径：渲染 704² vs 原图 704² GT，与 27_eval_fair_704.py 的 eval_umvp 完全同构，
只改「输入视角的构造方式」，这样差异全部归因于视角构造。

用法（umvp env）：
  python umvp/31_probe_input_views.py --cases case1,case6
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

DS = Path("/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2")
UMVP_REPO = Path(os.environ.get("UMVP_REPO", str(Path.home() / "repos/UMVP")))
UMVP_W = os.environ.get("UMVP_WEIGHT", "/mnt/d/wheel/umvp/umvp_960x540.pt")
PREP = Path("/home/velvet/output/umvp_results/prepared")
RS = 704


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return float("inf") if mse <= 0 else 10.0 * np.log10(1.0 / mse)


def load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def make_index(n_avail: int, n_in: int, mode: str) -> tuple[list[int], int]:
    """构造 n_in 个槽位的视角索引。

    all_dup  — 官方 root dataset.py 语义：前面用真实帧，末尾循环复制最后一帧。
    uniform  — 均匀重复：np.linspace 取整（真实帧被摊平，没有单一视角被放大）。
    """
    if n_in <= n_avail:
        return [int(round(x)) for x in np.linspace(0, n_avail - 1, n_in)], 0
    pad = n_in - n_avail
    if mode == "all_dup":
        return list(range(n_avail)) + [n_avail - 1] * pad, pad
    if mode == "uniform":
        return [int(round(x)) for x in np.linspace(0, n_avail - 1, n_in)], pad
    raise ValueError(mode)


def run_cfg(model, cfg, u11, base, n_in: int, mode: str, gs: int | None) -> dict:
    from model.umvp import GaussianRenderer
    gc = cfg.model.gaussians
    n_avail = len(base["canvas"])
    idx, pad = make_index(n_avail, n_in, mode)

    imgs = [base["canvas"][i].clone() for i in idx]
    k_np = base["intrs_canvas"][idx]
    c2w_np_in = base["c2ws"][idx]

    I = torch.stack(imgs)
    KI = torch.from_numpy(np.asarray(k_np, dtype=np.float32))
    CI = torch.from_numpy(np.asarray(c2w_np_in, dtype=np.float64)).float()
    GT = torch.from_numpy(np.asarray(base["c2ws"], dtype=np.float64)).float()

    # 归一化矩阵由**喂进网络的那批相机**决定（与 27_eval_fair_704 完全一致），
    # 但把它同时作用到全部 10 个 GT 相机上 —— 这才是渲染要用的相机。
    # normalize_c2w 对两个参数施加同一个 inv 与同一个尺度 s，所以第二参数
    # 传 GT 就得到「同坐标系下的 10 个真实视角」，n_in<10 时也不会越界。
    # 不要自己手算矩阵：s 依赖归一化**前**的平移，重算一次会把尺度平方，掉 8 dB。
    i_c2w, gt_norm = u11.normalize_c2w(CI, GT)

    old_gs = model.group_size
    if gs is not None:
        model.group_size = gs
    try:
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            gs_out = model.predict_gaussians(I.unsqueeze(0).cuda(), KI.unsqueeze(0).cuda(),
                                             i_c2w.unsqueeze(0).cuda())
        torch.cuda.synchronize()
        fwd_s = time.time() - t0
        peak = torch.cuda.max_memory_allocated() / 2**30
    finally:
        model.group_size = old_gs

    n_gauss = int(gs_out["xyz"].shape[1])

    # 704 方图：letterbox 内容区 544 → 704，内参按内容区等比放大
    pl, pr = int(base["bounds"][0]), int(base["bounds"][1])
    cw = pr - pl
    sc = RS / float(cw)
    k0 = np.asarray(base["intrs_canvas"][0], dtype=np.float64)
    K = np.array([[k0[0] * sc, 0, (k0[2] - pl) * sc],
                  [0, k0[1] * sc, k0[3] * sc], [0, 0, 1]], dtype=np.float64)
    fx = torch.tensor([K[0, 0], K[1, 1], K[0, 2], K[1, 2]],
                      dtype=torch.float32, device="cuda")
    c2w_np = gt_norm.cpu().numpy().astype(np.float64)

    vals = []
    with torch.no_grad(), torch.autocast(device_type="cuda", enabled=False):
        for i in range(len(base["gts"])):
            c2w_i = torch.from_numpy(c2w_np[i]).float().cuda()
            rgb = GaussianRenderer.render(
                gs_out["xyz"].float(), gs_out["feature"].float(), gs_out["scale"].float(),
                gs_out["rotation"].float(), gs_out["opacity"].float(),
                c2w_i.unsqueeze(0).unsqueeze(0), fx.unsqueeze(0).unsqueeze(0),
                RS, RS, gc.sh_degree, gc.near_plane, gc.far_plane, gc.opacity_degree)
            vals.append(psnr(rgb[0, 0].clamp(0, 1).cpu().numpy(), base["gts"][i]))
    del gs_out
    torch.cuda.empty_cache()

    uniq_groups = []
    g = (gs if gs is not None else old_gs)
    for s in range(0, n_in, g):
        uniq_groups.append(len(set(idx[s:s + g])))
    return {"n_in": n_in, "mode": mode, "pad": pad, "gs": g,
            "n_gauss": n_gauss, "forward_s": round(fwd_s, 3),
            "peak_gib": round(peak, 3), "psnr": float(np.mean(vals)),
            "stage2_unique_per_group": uniq_groups}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="case1,case6")
    ap.add_argument("--only-keys", default="",
                    help="只跑指定配置，逗号分隔的 key（如 base,v32,v12,v8）。空=全跑")
    ap.add_argument("--out", default=str(Path.home() / "output/umvp_results/probe_views.json"))
    a = ap.parse_args()

    u11 = load_mod("u11", HERE / "11_infer_case.py")
    o27 = load_mod("o27", HERE / "27_eval_fair_704.py")

    print("🚀 加载 U-MVP 权重")
    model, cfg = u11.build_model(UMVP_REPO, UMVP_REPO / "configs/inference.yaml", Path(UMVP_W))
    print(f"  官方 group_size={model.group_size}")

    CFGS = [
        # (key,  n_in, mode,        gs,   说明)
        ("base", 16, "all_dup", None, "现状：16=10真实+6复制末帧，gs=4"),
        ("v12",  12, "all_dup", 3, "12=10真实+2复制，gs=3 —— 补帧最少的合法解"),
        ("v8",    8, "all_dup", 2, "8=抽8帧，gs=2 —— 只喂 8 个真实视角，零补帧"),
        ("v32",  32, "all_dup", None, "32=10真实+22复制，gs=4"),
        ("v48",  48, "all_dup", None, "48=10真实+38复制，gs=4"),
        ("uni",  16, "uniform", None, "16 但重复均匀摊开，gs=4"),
        ("gs2",  16, "all_dup", 2, "gs=2（权重按 gs=4 训，仅测可行性）"),
        ("gs1",  16, "all_dup", 1, "gs=1"),
    ]
    only = {x.strip() for x in a.only_keys.split(",") if x.strip()}
    if only:
        CFGS = [c for c in CFGS if c[0] in only]

    import re

    def find_case(cn: str) -> Path:
        """精确匹配 case 号：case1_* 的通配会先命中 case10_*，必须用词边界。"""
        num = cn[4:] if cn.startswith("case") else cn
        pat = re.compile(rf"^case{re.escape(str(num))}_")
        for d in sorted(DS.iterdir()):
            if d.is_dir() and pat.match(d.name):
                return d
        raise SystemExit(f"找不到 case{num} 目录（{DS}）")

    all_res = {}
    for cn in [x.strip() for x in a.cases.split(",") if x.strip()]:
        case_dir = find_case(cn)
        print(f"\n{'='*70}\n📁 {case_dir.name}")
        base = o27.base_case(case_dir, u11)
        rows = []
        for key, n_in, mode, gs, desc in CFGS:
            try:
                r = run_cfg(model, cfg, u11, base, n_in, mode, gs)
                r["desc"] = desc
                r["key"] = key
                rows.append(r)
                print("  v=%-2d %-7s gs=%d  PSNR %6.3f  高斯 %8d  前向 %.2fs  显存 %.2fG  组内唯一 %s"
                      % (r["n_in"], r["mode"], r["gs"], r["psnr"], r["n_gauss"],
                         r["forward_s"], r["peak_gib"], r["stage2_unique_per_group"]))
            except Exception as e:
                print("  v=%-2d %-7s gs=%s  ❌ %s" % (n_in, mode, gs, str(e)[:90]))
                rows.append({"n_in": n_in, "mode": mode, "gs": gs, "desc": desc,
                             "key": key, "error": str(e)[:200]})
        all_res[case_dir.name] = rows

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"rs": RS, "cases": all_res}, ensure_ascii=False, indent=1),
                   encoding="utf-8", newline="\n")
    print(f"\n💾 {out}")

    # 汇总：相对现状的 Δ
    print("\n" + "=" * 70)
    print("相对「v=16 all_dup gs=4」的 ΔPSNR")
    for cn, rows in all_res.items():
        ref = next((r for r in rows if r.get("n_in") == 16 and r.get("mode") == "all_dup"
                    and r.get("gs") == 4), None)
        if not ref or "psnr" not in ref:
            continue
        print(f"  {cn}  基准 {ref['psnr']:.3f}")
        for r in rows:
            if "psnr" not in r:
                continue
            tag = "v=%-2d %-7s gs=%d" % (r["n_in"], r["mode"], r["gs"])
            print("    %-22s %6.3f  %+6.3f   高斯 %8d（%+.0f%%）"
                  % (tag, r["psnr"], r["psnr"] - ref["psnr"], r["n_gauss"],
                     (r["n_gauss"] / ref["n_gauss"] - 1) * 100))
    return 0


if __name__ == "__main__":
    sys.exit(main())
