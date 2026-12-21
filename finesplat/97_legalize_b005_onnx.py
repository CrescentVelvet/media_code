#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""97 号：把 96 号导出的 B005 ONNX 里 `omg` 不支持的 Einsum 改写成 MatMul / Mul，并 ORT 对拍。

Kirin 9050 `omg` 预检：Einsum 整类不支持。B005 图里只出现 3 种方程：
  1. "m,d->md"               DPT 正弦位置编码外积        → Unsqueeze + Mul
  2. "...ij,...jk->...ik"    PRoPE 投影矩阵 P / P_inv     → MatMul（天然支持 batch 广播）
  3. "bcij,bncpkj->bncpki"   PRoPE 逐相机投影 q/k/v/o    → Transpose + Unsqueeze + MatMul + Transpose
全部静态 shape，改写后数值应与原图一致（ORT 对拍 cos ≥ 0.99999）。

用法：
    python 97_legalize_b005_onnx.py --onnx ~/b005_onnx/b005_appearance_v10_r256.onnx
"""
from __future__ import annotations

import argparse
import collections
import os
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def log(msg: str) -> None:
    print(f"[97] {msg}", flush=True)


class Ctx:
    def __init__(self, g: onnx.GraphProto):
        self.g = g
        self.n_const = 0

    def i64(self, vals) -> str:
        name = f"_b005_c{self.n_const}"; self.n_const += 1
        self.g.initializer.append(numpy_helper.from_array(np.array(vals, dtype=np.int64), name))
        return name


def eq_of(n) -> str:
    return next(a.s.decode() for a in n.attribute if a.name == "equation").replace(" ", "")


def slice_of(nodes: list, ctx: Ctx, src: str, start: int, end: int, name: str) -> str:
    """Shape 向量的 [start:end] 切片（axis 0），节点追加到 nodes，返回输出名。"""
    o = f"{name}_sl"
    nodes.append(helper.make_node("Slice", [src, ctx.i64([start]), ctx.i64([end]), ctx.i64([0])], [o], name=o))
    return o


def shape_bc_m_j(nodes: list, ctx: Ctx, bsh: str, prefix: str) -> str:
    """Reshape 目标 shape = [0, 0, -1, j]：前两维照抄（0 = 复制输入对应维；1 是字面值，不能用来复制），中间合并，j 从 Shape(bt) 取。"""
    o = f"{prefix}b4shape"
    nodes.append(helper.make_node(
        "Concat", [ctx.i64([0, 0, -1]), slice_of(nodes, ctx, bsh, 5, 6, f"{prefix}j")], [o], name=o, axis=0))
    return o


def rewrite(g: onnx.GraphProto) -> collections.Counter:
    ctx = Ctx(g)
    stats: collections.Counter = collections.Counter()
    new_nodes = []
    for n in g.node:
        if n.op_type != "Einsum":
            new_nodes.append(n)
            continue
        eq = eq_of(n)
        out = n.output[0]
        nm = n.name or out
        if eq == "m,d->md":
            ua, ub = f"{nm}_ua", f"{nm}_ub"
            new_nodes.append(helper.make_node("Unsqueeze", [n.input[0], ctx.i64([1])], [ua], name=ua))
            new_nodes.append(helper.make_node("Unsqueeze", [n.input[1], ctx.i64([0])], [ub], name=ub))
            new_nodes.append(helper.make_node("Mul", [ua, ub], [out], name=f"{nm}_mul"))
            stats["outer"] += 1
        elif eq == "...ij,...jk->...ik":
            new_nodes.append(helper.make_node("MatMul", [n.input[0], n.input[1]], [out], name=f"{nm}_mm"))
            stats["matmul"] += 1
        elif eq == "...ij,...j->...i":
            # 矩阵乘向量：ONNX MatMul 不接受 1D，先升到 (...,j,1) 再降回
            vu = f"{nm}_vu"
            new_nodes.append(helper.make_node("Unsqueeze", [n.input[1], ctx.i64([-1])], [vu], name=vu))
            mo = f"{nm}_mo"
            new_nodes.append(helper.make_node("MatMul", [n.input[0], vu], [mo], name=f"{nm}_mm"))
            new_nodes.append(helper.make_node("Squeeze", [mo, ctx.i64([-1])], [out], name=f"{nm}_sq"))
            stats["matvec"] += 1
        elif eq == "bcij,bncpkj->bncpki":
            # A(b,c,i,j) @ B(b,n,c,p,k,j)^T。ORT/omg 的 MatMul 对 batch 维跨度大的广播支持差，
            # 所以把两边都整理成以 (b,c) 为 batch 的 4 维、只依赖最基础的 MatMul：
            #   B → (b,c,n·p·k,j)，A^T → (b,c,j,i) → (b,c,n·p·k,i) → Reshape 回 (b,c,n,p,k,i) → 转回 (b,n,c,p,k,i)
            a, b = n.input
            bt = f"{nm}_bt"
            new_nodes.append(helper.make_node("Transpose", [b], [bt], name=bt, perm=[0, 2, 1, 3, 4, 5]))
            bsh = f"{nm}_bsh"
            new_nodes.append(helper.make_node("Shape", [bt], [bsh], name=bsh))
            b4s = f"{nm}_b4s"
            new_nodes.append(helper.make_node("Reshape", [bt, shape_bc_m_j(new_nodes, ctx, bsh, f"{nm}_")], [b4s], name=b4s))  # (b,c,M,j)
            at = f"{nm}_at"
            new_nodes.append(helper.make_node("Transpose", [a], [at], name=at, perm=[0, 1, 3, 2]))  # (b,c,j,i)
            ash = f"{nm}_ash"
            new_nodes.append(helper.make_node("Shape", [at], [ash], name=ash))
            mo = f"{nm}_mo"
            new_nodes.append(helper.make_node("MatMul", [b4s, at], [mo], name=f"{nm}_mm"))  # (b,c,M,i)
            tgt = f"{nm}_tgt"
            new_nodes.append(helper.make_node("Concat", [slice_of(new_nodes, ctx, bsh, 0, 5, f"{nm}_s1"), slice_of(new_nodes, ctx, ash, 3, 4, f"{nm}_s2")], [tgt], name=tgt, axis=0))
            mr = f"{nm}_mr"
            new_nodes.append(helper.make_node("Reshape", [mo, tgt], [mr], name=mr))  # (b,c,n,p,k,i)
            new_nodes.append(helper.make_node("Transpose", [mr], [out], name=f"{nm}_tp", perm=[0, 2, 1, 3, 4, 5]))
            stats["projmat"] += 1
        else:
            sys.exit(f"❌ 未处理的 Einsum 方程: {eq} ({nm})")
    del g.node[:]
    g.node.extend(new_nodes)
    # 清掉过期 value_info，让 ORT / omg 重新推断
    del g.value_info[:]
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--views", type=int, default=10)
    args = ap.parse_args()
    out = args.out or args.onnx.replace(".onnx", "_legal.onnx")

    m = onnx.load(args.onnx)
    before = collections.Counter(n.op_type for n in m.graph.node)
    log(f"载入 {args.onnx}: {sum(before.values())} 节点, Einsum={before['Einsum']}")
    stats = rewrite(m.graph)
    log(f"改写: {dict(stats)}")
    onnx.checker.check_model(m)
    onnx.save(m, out)
    log(f"保存 → {out} ({os.path.getsize(out)/2**20:.1f} MiB)")

    import onnxruntime as ort
    rng = np.random.default_rng(0)
    feeds = {
        "image": rng.random((1, args.views, 3, args.res, args.res), dtype=np.float32),
        "fxfycxcy": np.tile(np.array([[args.res * 1.2, args.res * 1.2, args.res / 2, args.res / 2]], np.float32), (1, args.views, 1)),
    }
    # 用 96 号同款合成相机（环绕 + 归一化）保证数值范围真实
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import importlib.util
    spec = importlib.util.spec_from_file_location("_b005_exp", os.path.join(os.path.dirname(os.path.abspath(__file__)), "96_export_b005_onnx.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    import torch
    repo = os.environ.get("TWOXPLAT_REPO", "/mnt/c/code/2Xplat")
    if repo not in sys.path:
        sys.path.insert(0, repo)
    fx, c2w = mod.synthetic_cameras(args.views, args.res, "cpu")
    feeds["fxfycxcy"], feeds["c2w"] = fx.numpy(), c2w.numpy()

    o1 = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"]).run(None, feeds)
    o2 = ort.InferenceSession(out, providers=["CPUExecutionProvider"]).run(None, feeds)
    names = ["xyz", "feature", "scale", "rotation", "opacity"]
    worst = 1.0
    for nm, a, b in zip(names, o1, o2):
        cos = float((a.ravel() @ b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        worst = min(worst, cos)
        log(f"  {nm}: cos={cos:.7f} mae={np.abs(a - b).mean():.3e}")
    if worst < 0.99999:
        sys.exit(f"❌ 改写后数值不一致 min cos={worst}")
    log("✅ 改写后 ORT 对拍通过")


if __name__ == "__main__":
    main()
