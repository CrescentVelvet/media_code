#!/usr/bin/env python3
"""把已导出的 B005 p5 ONNX 在 gaussian_decoder 的 MatMul 后截断，得到纯 DPT raw 段。

原 p5 图在 decoder 之后还有像素重排 transpose(0,2,1,3)（K9050 上落慢速
executor_permute_0213_single_col_loop_twobyte）和相机/高斯解码（tanh/sqrt/div/
stack/matmul，落 CPU 子图），真机 10 视角合计 5.76 s。截断后的图只保留
DPT head + gaussian_decoder，输出 g_raw [1, 9216, 368]；像素重排与解码移到 App CPU。

用法（WSL，mvp python + dopt_pydeps）：
  python 136_cut_b005_dpt_raw.py \
    --src ~/b005_onnx/b005_k9050_v10_r768_p5_dpt_b_v1.onnx \
    --calib ~/b005_dpt_calib/dpt_ref.npz \
    --out ~/b005_dpt_calib/p5_raw.onnx
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, "/home/velvet/dopt_pydeps")
import onnx  # noqa: E402
import onnxruntime as ort  # noqa: E402
from onnx import TensorProto, helper, shape_inference  # noqa: E402


def decode_numpy(g_raw: np.ndarray, fx4: np.ndarray, c2w: np.ndarray,
                 h1: int = 96, gs: int = 4, stride: int = 2,
                 scale_bias: float = -6.9, scale_max: float = -1.2,
                 opacity_bias: float = -2.0, max_dist: float = 500.0):
    """复刻 98 号 p5_dpt_b_decode 的 CPU 参考实现（用于校验截断图和 C++ 映射）。"""
    dd = 23
    g = g_raw.reshape(h1, h1, gs, gs, dd).transpose(0, 2, 1, 3, 4).reshape(h1 * gs, h1 * gs, dd)
    n = (h1 * gs) * (h1 * gs)
    g = g.reshape(n, dd)
    depth, off, feat = g[:, 0:1], g[:, 1:3], g[:, 3:15]
    scale, rot, opa = g[:, 15:18], g[:, 18:22], g[:, 22:23]
    fx, fy, cx, cy = (float(v) for v in fx4)
    grid = (np.arange(h1 * gs, dtype=np.float32) + 0.5) * stride
    ix = np.tile(grid, h1 * gs)[:, None]
    iy = np.repeat(grid, h1 * gs)[:, None]
    tanh_off = 2.0 / (1.0 + np.exp(-2.0 * off)) - 1.0
    r0 = (ix + 0.5 * stride * tanh_off[:, 0:1] - cx) / fx
    r1 = (iy + 0.5 * stride * tanh_off[:, 1:2] - cy) / fy
    nrm = np.sqrt(r0 * r0 + r1 * r1 + 1.0)
    u = np.concatenate([r0 / nrm, r1 / nrm, 1.0 / nrm], axis=1)   # [N, 3]
    ray_d = u @ c2w[:3, :3].T
    ray_o = c2w[:3, 3][None, :]
    scale = np.minimum(scale + scale_bias, scale_max)
    opa = (opa + opacity_bias) * 0.28209479177387814
    xyz = (1.0 / (1.0 + np.exp(-depth))) * max_dist * ray_d + ray_o
    feat = feat.reshape(n, 3, 4).transpose(0, 2, 1)               # [N, 4, 3]
    return xyz.astype(np.float32), feat.astype(np.float32), scale.astype(np.float32), \
        rot.astype(np.float32), opa.astype(np.float32)


def cos(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.expanduser("~/b005_onnx/b005_k9050_v10_r768_p5_dpt_b_v1.onnx"))
    ap.add_argument("--calib", default=os.path.expanduser("~/b005_dpt_calib/dpt_ref.npz"))
    ap.add_argument("--out", default=os.path.expanduser("~/b005_dpt_calib/p5_raw.onnx"))
    ap.add_argument("--view", type=int, default=0)
    args = ap.parse_args()

    m = onnx.load(args.src)
    g = m.graph
    target = None
    for n in g.node:
        if n.op_type == "MatMul" and n.name == "/gaussian_decoder.1/MatMul":
            target = n
            break
    if target is None:
        sys.exit("❌ 找不到 /gaussian_decoder.1/MatMul")
    tname = target.output[0]
    print(f"🚀 [136] src={args.src} target={tname}")

    # 1) 截断前确认目标节点是 gaussian_decoder 的线性层（形状 [1,9216,368]），后续节点全是像素重排/解码
    consumer = {i: n for n in g.node for i in n.input}
    nxt = consumer.get(tname)
    if nxt is None or nxt.op_type != "Reshape":
        sys.exit(f"❌ {tname} 的下游不是 Reshape（got {nxt.op_type if nxt else None}）")
    print(f"  target consumer: {nxt.op_type} {nxt.name}")
    z = np.load(args.calib, mmap_mode="r")
    v = args.view
    feeds = {
        "r2out": np.ascontiguousarray(z["r2out"][v:v + 1]),
        "s1": np.ascontiguousarray(z["s1"][v:v + 1]),
    }

    # 2) 截断：只保留 target 及它的祖先节点
    init_names = {i.name for i in g.initializer}
    producer = {o: n for n in g.node for o in n.output}
    need_nodes, need_init, need_in = set(), set(), set()
    stack = [tname]
    seen = set()
    while stack:
        t = stack.pop()
        if t in seen:
            continue
        seen.add(t)
        if t in init_names:
            need_init.add(t)
            continue
        if t in {i.name for i in g.input}:
            need_in.add(t)
            continue
        n = producer.get(t)
        if n is None:
            continue
        if n.name not in need_nodes:
            need_nodes.add(n.name)
            for x in n.input:
                if x:
                    stack.append(x)

    # 3) 重组图：改名输出为 g_raw，删掉解码节点与无用常量
    nodes = []
    for n in g.node:
        if n.name not in need_nodes:
            continue
        nn = onnx.NodeProto()
        nn.CopyFrom(n)
        for i, o in enumerate(nn.output):
            if o == tname:
                nn.output[i] = "g_raw"
        nodes.append(nn)
    inits = [i for i in g.initializer if i.name in need_init]
    inputs = [i for i in g.input if i.name in need_in]
    side = feeds["r2out"].shape[-1]
    if feeds["r2out"].shape[-2] != side or feeds["s1"].shape[1:] != (side * side, 256):
        sys.exit("❌ p5 calibration shapes disagree")
    out_vi = helper.make_tensor_value_info("g_raw", TensorProto.FLOAT, [1, side * side, 368])
    new_g = helper.make_graph(nodes, g.name, inputs, [out_vi], initializer=inits)
    new_m = helper.make_model(new_g, opset_imports=m.opset_import)
    new_m.ir_version = m.ir_version
    new_m = shape_inference.infer_shapes(new_m, check_type=False, strict_mode=False)
    onnx.checker.check_model(new_m)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    onnx.save(new_m, args.out)
    print(f"  ✅ cut: nodes={len(nodes)} initializers={len(inits)} inputs={[i.name for i in inputs]} "
          f"size={os.path.getsize(args.out) / 2**20:.1f} MiB")

    # 4) 截断图 ORT 跑一次（关掉内存池，避免 50+ GB arena）+ numpy decode 对拍
    so = ort.SessionOptions()
    so.enable_cpu_mem_arena = False
    so.enable_mem_pattern = False
    s2 = ort.InferenceSession(args.out, sess_options=so, providers=["CPUExecutionProvider"])
    got = s2.run(["g_raw"], {"r2out": feeds["r2out"], "s1": feeds["s1"]})[0]
    print(f"  raw shape={got.shape} min={got.min():.4g} max={got.max():.4g}")

    fx4 = z["fxfycxcy"][v].astype(np.float32)
    c2w = z["c2w"][v].astype(np.float32)
    dec = decode_numpy(got[0], fx4, c2w, h1=side)
    for name, a in zip(["xyz", "feature", "scale", "rotation", "opacity"], dec):
        # opacity 的参考多一个尾维，直接相减会广播成 N×N。
        b = z[f"ref_{name}"][v].reshape(a.shape)
        if not cos(a, b) >= 0.9999:
            sys.exit(f"❌ p5 raw decode mismatch: {name}")
        print(f"  numpy decode {name}: cos={cos(a, b):.7f} max|Δ|={np.abs(a - b).max():.3e}")
    print(f"🎉 [136] 写出 {args.out}")


if __name__ == "__main__":
    main()
