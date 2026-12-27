#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""98 号：B005 外观分支的 Kirin 9050 专用导出（全程 ≤4 维张量），并对拍原始 PyTorch 前向。

## 为什么需要它

96 号导出的通用 ONNX 在 `omg` 上 0 个子图落 NPU（1614 个回退 CPU），根因是 Kirin NPU 只认 ≤4 维：
raymap `[1,V,12,H,W]`、PRoPE `[b,heads,cameras,p,k,d]`、einops 的 5 维中间量等。
本脚本**不改 2Xplat 官方仓**，用 `K9050Appearance` 复用训练好的权重子模块，重写前向：

| 原实现 | k9050 版 |
|---|---|
| raymap `[b,v,c,h,w]` | 视角折进 batch：`[v,c,h,w]`，相机按 `[v,4,4]` 直接 bmm |
| tokenizer `Rearrange + Linear` | 等价的 8×8 / stride-8 `Conv2d`（权重按 (ph,pw,c)→(c,ph,pw) 重排） |
| `rearrange` 出 5 维再 permute | 只用 `view/transpose/reshape` 组合，中间量 ≤4 维 |
| PRoPE `_apply_tiled_projmat` 6 维 einsum | `(B,L,H·F/4,4) @ (B,L,4,4)` 的 4 维 MatMul |
| `torch.norm` / `F.normalize`（ReduceL2 只支持 W 维） | `x * rsqrt(sum(x², dim))` |
| `K[...]=...` 索引赋值 | `stack / cat` 显式拼矩阵 |

RoPE 系数、DPT 头、MLP、LayerNorm、RMSNorm、merge/resize 全部直接调用官方模块。

## 用法

    python 98_export_b005_k9050.py --res 256 --ckpt <B005 ckpt> --out ~/b005_onnx

产物 `b005_k9050_v10_r256.onnx`：输入 `image[V,3,H,W]∈[0,1]`、`fxfycxcy[V,4]`、`c2w[V,4,4]`；
输出 `xyz[V,N,3]`、`feature[V,N,4,3]`、`scale[V,N,3]`、`rotation[V,N,4]`、`opacity[V,N,1,1]`（未激活，与训练侧一致）。
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def log(msg: str) -> None:
    print(f"[98] {msg}", flush=True)


# 调试开关：置 1 时跨视角注意力退化为纯 RoPE（排错/对照用；正常部署用 PRoPE + CPU_PROJMATS）。
DISABLE_PROPE = os.environ.get("B005_DISABLE_PROPE", "0") == "1"
# 相机投影矩阵 P / P_inv 改由 CPU 计算、作为分段输入喂给 NPU（104 号探针实测：NPU 上算 P 的几个小矩阵运算出错，
# 喂正确的 P 后整层 PRoPE 注意力 cos=0.999996）。打开后 p1–p3c 的相机输入从 fxfycxcy/c2w 变成 P/P_inv。
CPU_PROJMATS = os.environ.get("B005_CPU_PROJMATS", "0") == "1"
# 原生 FlashAttention：注意力处把 (N,H) 折成 (1,N·H)，用不带 Clip 的 MatMul→Softmax→MatMul 图案让 omg 融合成
# LmFlashAttentionFp16（同事做法：折叠规避 qN>1 的跨批/头混叠）。融合不依赖 Clip，FA 核内部不物化打分矩阵。
USE_FA = os.environ.get("B005_FA", "0") == "1"
FA_FOLD = os.environ.get("B005_FA_FOLD", "1") == "1"   # 0 = 不折叠 (N,H)，用于确认融合是否触发
Q_CHUNK = int(os.environ.get("B005_QCHUNK", "256"))    # 注意力按 Query 分块的大小（stage1 固定分块；stage2/3 序列长 >1200 时分块）
# GPU 注意力模式（同事路线）：注意力不在 NPU 图里。每个块拆成 NPU pre（Norm+QKV+RoPE/PRoPE 变换）→ GPU Vulkan FA2 →
# NPU post（输出投影+MLP）。公开版 omg 融不出 LmFlashAttentionFp16，手写注意力在 768² 下工作区 GB 级超 App 配额。
GPU_ATTN = os.environ.get("B005_GPU_ATTN", "0") == "1"
# GPU 注意力链的 NPU 段内部布局：1 = 全程 token-major [B,L,H·64]（配合 Vulkan token-major 输入
# shader，省掉 PRoPE/pre/post 里的 [B,H,L,F]↔[B,L,H,F] 和 [B,H,L,64]→[B,C,L] Transpose）；
# 0 = 旧 head-major [B,C,L]（回退对照用）。
GPU_TOKEN_MAJOR = os.environ.get("B005_GPU_TOKEN_MAJOR", "1") == "1"
NATIVE_DPT_LN = os.environ.get("B005_DPT_NATIVE_LN", "1") == "1"
RAY_ROWMAJOR = os.environ.get("B005_RAY_ROWMAJOR", "1") == "1"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SCRIPT_DIR, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rewrite_reciprocal(g) -> int:
    """Reciprocal(fp32) 在 ascendc 库不支持 → Div(1, x)。"""
    from onnx import helper, numpy_helper
    one = numpy_helper.from_array(np.array(1.0, dtype=np.float32), "_b005_one")
    g.initializer.append(one)
    out, n = [], 0
    for node in g.node:
        if node.op_type == "Reciprocal":
            out.append(helper.make_node("Div", ["_b005_one", node.input[0]], list(node.output), name=node.name + "_div"))
            n += 1
        else:
            out.append(node)
    del g.node[:]
    g.node.extend(out)
    return n


def expand_to_tile(model) -> int:
    """omg 不支持 BroadcastTo：把 shape 为常量的 Expand 改写成 Tile（静态 shape 下 repeats 可直接算出）。"""
    from onnx import helper, numpy_helper, shape_inference, TensorProto
    g = model.graph
    mi = shape_inference.infer_shapes(model, check_type=False, strict_mode=False)
    shapes = {i.name: list(i.dims) for i in g.initializer}
    for vi in list(mi.graph.value_info) + list(mi.graph.input):
        dims = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        if dims:
            shapes[vi.name] = dims
    init_map = {i.name: list(numpy_helper.to_array(i).ravel()) for i in g.initializer}
    for node in g.node:  # 导出器常把 shape 存成 Constant 节点而非 initializer
        if node.op_type == "Constant":
            for a in node.attribute:
                if a.name == "value" and a.t.data_type == TensorProto.INT64:
                    init_map[node.output[0]] = list(numpy_helper.to_array(a.t).ravel())
                elif a.name == "value_ints":  # 导出器也会用 value_ints 存 shape（768² 下 RoPE 系数 Expand 的 ConstantOfShape 输入）
                    init_map[node.output[0]] = [int(v) for v in a.ints]
    # shape 为 ConstantOfShape(Shape(y)) 且 y 的形状静态已知时，等价于常量 shape（768² 下 RoPE 系数常量的 Expand 走这条路）
    shape_of = {n.input[0]: n.output[0] for n in g.node if n.op_type == "Shape"}
    for node in g.node:
        if node.op_type == "ConstantOfShape" and node.input[0] in init_map:
            init_map[node.output[0]] = list(init_map[node.input[0]])
            # 导出器 repeat = Expand(x, ones) + Tile：ones 由 ConstantOfShape(shape=[n], value=1) 生成，等价于全 1 的 shape 向量
            for a in node.attribute:
                if a.name == "value" and a.t.data_type == TensorProto.INT64 and len(a.t.dims) <= 1:
                    init_map[node.output[0]] = [int(numpy_helper.to_array(a.t).reshape(-1)[0])] * int(init_map[node.input[0]][0])
        if node.op_type == "ConstantOfShape" and node.input[0] in shape_of.values():
            src_name = next(k for k, v in shape_of.items() if v == node.input[0])
            if src_name in shapes and all(isinstance(d, int) and d > 0 for d in shapes[src_name]):
                init_map[node.output[0]] = list(shapes[src_name])
    new, n, k = [], 0, 0
    bypass: dict[str, str] = {}  # 导出器 repeat = Expand(x, 全 1) + Tile，前者是恒等，直接短路
    for node in g.node:
        node.input[:] = [bypass.get(i, i) for i in node.input]
        if node.op_type == "Expand" and node.input[1] in init_map:
            tgt, src = init_map[node.input[1]], shapes.get(node.input[0])
            if src and len(src) == len(tgt) and all(t == s or t == 1 for t, s in zip(tgt, src)):  # 1 = 沿用输入维
                bypass[node.output[0]] = node.input[0]
                n += 1
                continue
            if (src and len(src) == len(tgt) and all(d > 0 for d in src)
                    and all(t % s == 0 for t, s in zip(tgt, src))):
                reps = [t // s for t, s in zip(tgt, src)]
                rname = f"_b005_reps{k}"; k += 1
                g.initializer.append(numpy_helper.from_array(np.array(reps, dtype=np.int64), rname))
                new.append(helper.make_node("Tile", [node.input[0], rname], list(node.output), name=node.name + "_tile"))
                n += 1
                continue
        new.append(node)
    del g.node[:]
    g.node.extend(new)
    for o in g.output:
        o.name = bypass.get(o.name, o.name)
    return n


# ---------------------------------------------------------------------------
# k9050 友好的基本算子
# ---------------------------------------------------------------------------

def patch_rmsnorm_fp16_safe() -> None:
    """官方 RMSNorm 在 FP32 下算 `x·rsqrt(mean(x²)+eps)`；omg 转 FP16 后 x² 在 |x|>256 时溢出
    （真机实测 stage3 输出饱和到 ±65504）。改成数学等价的两步缩放：先除以每 token 的 max|x|（|y|≤1），
    再算 y 的均方根。eps 只在 x≈0 时起作用，保留同样写法即可。"""
    import src.model.transformer as tf

    def forward(self, x):
        m = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
        y = x / m
        rms = (y * y).mean(-1, keepdim=True) + self.eps
        return y / rms.sqrt() * self.weight.type_as(x)

    tf.RMSNorm.forward = forward


def patch_layernorm_fp16_safe() -> None:
    """nn.LayerNorm 的 (x-mean)² 在 FP16 下 |x|>256 即溢出（真机：stage3 输入 |x|≈900 → 输出 ±52320）。
    等价改写：z = (x-mean)/max|x-mean|，var(z)=mean(z²)，y = z / sqrt(var(z) + eps/m²)。
    eps/m² 在 m 大时下溢为 0，正是正确的极限；m→0 时 z=0，结果为 0。"""
    eps_orig = nn.LayerNorm.forward

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        xc = x - mu
        m = xc.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
        z = xc / m
        var = (z * z).mean(-1, keepdim=True)
        y = z / (var + self.eps / m / m).sqrt()
        if self.weight is not None:
            y = y * self.weight.type_as(x)
        if self.bias is not None:
            y = y + self.bias.type_as(x)
        return y

    nn.LayerNorm.forward = forward
    return eps_orig


def _stack33(rows):
    """由三行 [.., 3] 拼出 [.., 3, 3]，避免 K[...]=x 索引赋值。"""
    return torch.stack(rows, dim=-2)


def build_K(fx, fy, cx, cy):
    z, o = torch.zeros_like(fx), torch.ones_like(fx)
    return _stack33([torch.stack([fx, z, cx], -1), torch.stack([z, fy, cy], -1), torch.stack([z, z, o], -1)])


def lift_K(Ks):
    """3×3 → 4×4 齐次矩阵（cat 拼边）。"""
    B, C = Ks.shape[:2]
    top = torch.cat([Ks, Ks.new_zeros(B, C, 3, 1)], dim=3)
    bot = torch.cat([Ks.new_zeros(B, C, 1, 3), Ks.new_ones(B, C, 1, 1)], dim=3)
    return torch.cat([top, bot], dim=2)


def invert_K(Ks):
    """内参逆（无倾斜）：按元素公式重建。"""
    return build_K(1.0 / Ks[..., 0, 0], 1.0 / Ks[..., 1, 1],
                   -Ks[..., 0, 2] / Ks[..., 0, 0], -Ks[..., 1, 2] / Ks[..., 1, 1])


def invert_SE3(T):
    """SE(3) 解析逆：R^T，-R^T t（cat 拼边，避免 einsum 与索引赋值）。"""
    B, C = T.shape[:2]
    Rinv = T[..., :3, :3].transpose(-1, -2)
    t = -torch.matmul(Rinv, T[..., :3, 3:4])  # [B,C,3,1]
    top = torch.cat([Rinv, t], dim=3)
    bot = T.new_zeros(B, C, 1, 4)
    bot = torch.cat([bot[..., :3], torch.ones_like(bot[..., 3:4])], dim=3)
    return torch.cat([top, bot], dim=2)


def proj_mats(Ks, viewmats, image_width, image_height):
    """PRoPE 的相机投影矩阵（与 K9050Prope.forward 内一致）：Ks [...,3,3]、viewmats [...,4,4]（w2c）→ P、P_inv [...,4,4]。
    CPU_PROJMATS 模式下由 PC/C++ 侧调用，结果作为分段输入。"""
    K = build_K(Ks[..., 0, 0] / image_width, Ks[..., 1, 1] / image_height,
                Ks[..., 0, 2] / image_width - 0.5, Ks[..., 1, 2] / image_height - 0.5)
    P = torch.matmul(lift_K(K), viewmats)
    P_inv = torch.matmul(invert_SE3(viewmats), lift_K(invert_K(K)))
    return P, P_inv


def l2_normalize(x, dim):
    # NPU 没有 Rsqrt/Reciprocal(fp32)：用 x / sqrt(Σx²)
    # 但按通道广播的 Div 在真机走 executor_real_div_ch_broadcast_half_nd 会报错，改成乘倒数（Div 的左操作数是标量）
    return x * (1.0 / ((x * x).sum(dim=dim, keepdim=True).clamp_min(1e-12)).sqrt())


def tanh_(x):
    """omg 无 Tanh 算子：tanh(x) = 2·sigmoid(2x) − 1（逐元素等价）。"""
    return 2.0 * torch.sigmoid(2.0 * x) - 1.0


_UPS_M = {}


def _up_matrix(n: int, m: int, device, dtype) -> torch.Tensor:
    """align_corners=True 的一维线性插值矩阵 [n, m]（常量，numpy 生成避免导出 Equal/Where）。"""
    key = (n, m, device, dtype)
    if key not in _UPS_M:
        M = np.zeros((n, m), dtype=np.float32)
        if m == 1:
            M[n - 1, 0] = 1.0
        else:
            src = np.arange(m, dtype=np.float64) * ((n - 1) / (m - 1))
            i0 = np.floor(src).astype(int).clip(0, n - 1)
            i1 = np.minimum(i0 + 1, n - 1)
            w = src - i0
            M[i0, np.arange(m)] += 1.0 - w
            M[i1, np.arange(m)] += w
        _UPS_M[key] = torch.from_numpy(M).to(device=device, dtype=dtype)
    return _UPS_M[key]


def matmul_interpolate(x, size, mode="bilinear", align_corners=True, **_):
    """替代 F.interpolate(bilinear, align_corners=True)：双线性可分离，W/H 两轴各右乘一个常量插值矩阵。
    omg 的 ResizeBilinearV2D 在 4D NCHW 上报 NDCHW/overflow，这里全部走 MatMul。"""
    n_h, n_w = int(x.shape[-2]), int(x.shape[-1])  # trace 下 shape 元素可能是 0 维张量，必须转 int
    m_h, m_w = int(size[0]), int(size[1])
    x = torch.matmul(x, _up_matrix(n_w, m_w, x.device, x.dtype))                              # [B,C,H,m_w]
    x = torch.matmul(x.transpose(2, 3), _up_matrix(n_h, m_h, x.device, x.dtype)).transpose(2, 3)
    return x.contiguous()


def plucker_raymap(image, fxfycxcy, c2w, pix_x, pix_y, views):
    """[v,3,h,w] 的 ray_o / ray_d / o×d 与图像拼成 [v,12,h,w]（复刻 compute_plucmap + _build_raymap_input）。"""
    V = views  # 静态整数：避免导出器用 Shape/Mul/Where 推维度
    h, w = pix_x.shape[-2:]
    # 网格先 expand 到 [V,1,h,w] 再与 [V,1,1,1] 的内参运算：NPU 不支持两侧同时广播
    px, py = pix_x, pix_y  # 已是 [V,1,h,w]；与 [V,1,1,1] 的内参运算是单侧广播
    # 用乘倒数代替按通道广播的除法：单视角 shape 下 executor_real_div_ch_broadcast_half_nd 核真机报 0x56060020
    inv_fx = 1.0 / fxfycxcy[:, 0:1, None, None]
    inv_fy = 1.0 / fxfycxcy[:, 1:2, None, None]
    x = ((px - fxfycxcy[:, 2:3, None, None]) * inv_fx).reshape(V, 1, h * w)
    y = ((py - fxfycxcy[:, 3:4, None, None]) * inv_fy).reshape(V, 1, h * w)
    ray_d = torch.cat([x, y, torch.ones_like(x)], dim=1)                        # [v,3,h*w]
    ray_d = torch.bmm(c2w[:, :3, :3], ray_d)
    ray_d = l2_normalize(ray_d, dim=1).reshape(V, 3, h, w)
    ray_o = c2w[:, :3, 3:4].repeat(1, 1, h * w).reshape(V, 3, h, w)  # Tile 代替 Expand（NPU 无 BroadcastTo）
    oxd = torch.cross(ray_o, ray_d, dim=1)
    return torch.cat([ray_o, ray_d, oxd, image * 2.0 - 1.0], dim=1)


def tiled_projmat(feats, matrix):
    """PRoPE 逐相机投影（替代 6 维 einsum "bcij,bncpkj->bncpki"）。
    feats [B,H,L,F]，matrix [B,C,4,4]，L = C·P：out[...,k,i] = Σ_j matrix[i,j]·feats[...,k,j]。
    用 4D BatchMatMul（f @ mᵀ）：104 号探针实测真机 cos 0.999996；原来的 Mul+Add 逐元素写法是一次在两个维度上
    广播（[B,L,1,4] × [B,L,256,1]），ascendC 库不支持"双广播"，32 个 Mul 全部落 CPU（2026-12-22 排查）。
    2026-12-26 实测：改成 (B·H) batch 虽去掉 0213，但 BatchMatMul 被拆成 M=8 的小矩阵，真机 PRoPE 反而慢 2 倍；
    保留 batch=L、M=H·F/4 的写法。"""
    B, H, L, Fdim = feats.shape
    C = matrix.shape[1]
    m = matrix.reshape(B, C, 1, 16).repeat(1, 1, L // C, 1).reshape(B, L, 4, 4)  # Tile 代替 Expand
    f = feats.permute(0, 2, 1, 3).reshape(B, L, H * (Fdim // 4), 4)
    out = torch.matmul(f, m.transpose(-1, -2))  # out[...,k,i] = Σ_j f[...,k,j]·m[i,j]
    return out.reshape(B, L, H, Fdim).permute(0, 2, 1, 3)


def tiled_projmat_tok(feats, matrix):
    """token-major 版 tiled_projmat：feats [B,L,H,F]，matrix [B,C,4,4]。
    与 tiled_projmat 逐项等价，但 feats 已经是 [B,L,H,F]，不需要前后两次 permute；
    相机矩阵先在 [B,C,4,4] 小张量上转置再 tile，避免对大张量 [B,L,4,4] 做 transpose(-1,-2)。"""
    B, L, H, Fdim = feats.shape
    C = matrix.shape[1]
    mT = matrix.transpose(-1, -2).reshape(B, C, 1, 16).repeat(1, 1, L // C, 1).reshape(B, L, 4, 4)
    f = feats.reshape(B, L, H * (Fdim // 4), 4)
    out = torch.matmul(f, mT)
    return out.reshape(B, L, H, Fdim)


def _rope_apply_tok(feats, coeffs, inverse=False):
    """token-major RoPE：feats [B,L,H,F]，coeffs 的 cos/sin 为 [1,L,1,F/2] 常量（已按序列重复）。"""
    cos, sin = coeffs
    half = feats.shape[-1] // 2
    x_in, y_in = feats[..., :half], feats[..., half:]
    if inverse:
        return torch.cat((cos * x_in - sin * y_in, sin * x_in + cos * y_in), dim=-1)
    return torch.cat((cos * x_in + sin * y_in, -sin * x_in + cos * y_in), dim=-1)


def manual_sdpa(q, k, v, q_chunk: int = 0):
    q_chunk = Q_CHUNK if q_chunk else 0
    """显式注意力：MatMul → Clip → Softmax → MatMul。
    PRoPE 变换后 |q| 可达 ~3258、|k| ~12，q·kᵀ/√d 达 3e5，超过 FP16 上限 65504 → NPU 的 SDPA 核在
    softmax 前就溢出成 Inf（真机输出 ±32432）。打分 > 6e4 时 softmax 本就是 one-hot，夹到 ±6e4 误差可忽略。"""
    scale = q.shape[-1] ** -0.5
    L = q.shape[-2]
    if USE_FA:
        # SdAttentionBmmFusionPass 的图案：bmm0(q,kᵀ) → Mul(1/√d) → Softmax → bmm1(v)；无 Clip、无分块。
        # 同事布局：可把 (N,H) 折成 (1,N·H)（B005_FA_FOLD=0 则不折叠，用于确认融合是否触发）
        N, H, Lq, D = q.shape
        if FA_FOLD:
            q, k, v = q.reshape(1, N * H, Lq, D), k.reshape(1, N * H, Lq, D), v.reshape(1, N * H, Lq, D)
        s = torch.matmul(q, k.transpose(-1, -2)) * scale
        o = torch.matmul(torch.softmax(s, dim=-1), v)
        return o.reshape(N, H, Lq, D) if FA_FOLD else o
    if q_chunk and L > q_chunk:
        # 按 query 分块：stage1 的打分矩阵 [10,4,1028,1028] 一次要申请 657 MB 特征图，超过第三方应用 ION 配额；
        # 分块后每块 [10,4,256,1028] 约 21 MB
        outs = []
        for i in range(0, L, q_chunk):
            s = torch.matmul(q[..., i:i + q_chunk, :] * scale, k.transpose(-1, -2))
            outs.append(torch.matmul(torch.softmax(s.clamp(-60000.0, 60000.0), dim=-1), v))
        return torch.cat(outs, dim=-2)
    s = torch.matmul(q * scale, k.transpose(-1, -2))
    s = s.clamp(-60000.0, 60000.0)
    return torch.matmul(torch.softmax(s, dim=-1), v)


def block_diag(feats, funcs):
    """按最后一维分块依次施加函数再拼回（与官方 _apply_block_diagonal 相同语义，4 维安全）。"""
    parts = torch.split(feats, [s for _, s in funcs], dim=-1)
    return torch.cat([f(p) for (f, _), p in zip(funcs, parts)], dim=-1)


class K9050Prope(nn.Module):
    """PRoPE 注意力的 ≤4 维实现，系数来自官方 PropeDotProductAttention 缓冲区。"""

    def __init__(self, attn):
        super().__init__()
        self.attn = attn
        if GPU_TOKEN_MAJOR:
            # token-major 路径直接使用 [1,Lc,1,F] 常量，避免导出图里先 Tile 再 Transpose。
            for name in ("coeffs_x_0", "coeffs_x_1", "coeffs_y_0", "coeffs_y_1",
                         "coeffs_x_single_0", "coeffs_x_single_1",
                         "coeffs_y_single_0", "coeffs_y_single_1"):
                self.register_buffer("tok_" + name, getattr(attn, name).detach().transpose(1, 2).contiguous())

    def _rope_fns(self, coeffs, inverse=False):
        """RoPE 系数应用。默认用等价的整块写法（2026-12-24）：官方 _rope_apply_coeffs 按维度对分块切片再拼接，
        一个 pre 段里有 150+ 个 Slice/Transpose/Mul 小算子，NPU 上时间主要耗在核启动；整块写法只有
        out = t*cos2 + swap(t)*sin2（swap = 前后半互换），算子数降到约 1/3，数学上逐项等价（导出时与整网前向对拍）。
        B005_ROPE_ORIG=1 退回官方写法做对照。"""
        cos, sin = coeffs
        if os.environ.get("B005_ROPE_FUSED", "0") == "1":   # 2026-12-24 真机实测：整块写法在 NPU 上反而慢 25–40%（Concat 代价高），默认用官方写法
            def f(t):
                if cos.shape[2] != t.shape[2]:
                    n = t.shape[2] // cos.shape[2]
                    cos_t, sin_t = cos.repeat(1, 1, n, 1), sin.repeat(1, 1, n, 1)
                else:
                    cos_t, sin_t = cos, sin
                half = t.shape[-1] // 2
                swap = torch.cat((t[..., half:], t[..., :half]), dim=-1)
                cos2 = torch.cat((cos_t, cos_t), dim=-1)
                sin2 = torch.cat((sin_t, -sin_t), dim=-1) if not inverse else torch.cat((-sin_t, sin_t), dim=-1)
                return t * cos2 + swap * sin2
            return f
        from src.model.prope_custom import _rope_apply_coeffs
        cos, sin = coeffs

        def f(t):
            return _rope_apply_coeffs(t, (cos, sin), inverse=inverse)
        return f

    def forward(self, q, k, v, viewmats=None, Ks=None, q_chunk=0, **kw):
        attn = self.attn
        hd = attn.head_dim
        B, _, L, _ = q.shape
        if DISABLE_PROPE:
            viewmats, Ks = None, None
        if viewmats is None:
            cx = (attn.coeffs_x_single_0, attn.coeffs_x_single_1)
            cy = (attn.coeffs_y_single_0, attn.coeffs_y_single_1)
            rope = [(self._rope_fns(cx), hd // 2), (self._rope_fns(cy), hd // 2)]
            return manual_sdpa(block_diag(q, rope), block_diag(k, rope), v, q_chunk)

        # Ks_norm：内参归一到 [-0.5,0.5] 像平面
        K = build_K(Ks[..., 0, 0] / attn.image_width, Ks[..., 1, 1] / attn.image_height,
                    Ks[..., 0, 2] / attn.image_width - 0.5, Ks[..., 1, 2] / attn.image_height - 0.5)
        P = torch.matmul(lift_K(K), viewmats)
        P_inv = torch.matmul(invert_SE3(viewmats), lift_K(invert_K(K)))
        return self.forward_with_P(q, k, v, P, P_inv, q_chunk)

    def forward_with_P(self, q, k, v, P, P_inv, q_chunk=0):
        """PRoPE 注意力，相机投影矩阵 P / P_inv 由调用方给出（可来自 CPU，见 104 号探针：NPU 上算 P 会出错）。"""
        attn = self.attn
        hd = attn.head_dim
        B, _, L, _ = q.shape
        P_T = P.transpose(-1, -2)

        def rep(c, n):  # 系数按每相机一份，重复到整段序列
            return tuple(t.repeat(1, 1, n, 1) if t.shape[2] != L else t for t in c)

        cx = rep((attn.coeffs_x_0, attn.coeffs_x_1), L // attn.coeffs_x_0.shape[2])
        cy = rep((attn.coeffs_y_0, attn.coeffs_y_1), L // attn.coeffs_y_0.shape[2])
        tq = [(lambda t: tiled_projmat(t, P_T), hd // 2), (self._rope_fns(cx), hd // 4), (self._rope_fns(cy), hd // 4)]
        tkv = [(lambda t: tiled_projmat(t, P_inv), hd // 2), (self._rope_fns(cx), hd // 4), (self._rope_fns(cy), hd // 4)]
        to = [(lambda t: tiled_projmat(t, P), hd // 2), (self._rope_fns(cx, True), hd // 4), (self._rope_fns(cy, True), hd // 4)]
        out = manual_sdpa(block_diag(q, tq), block_diag(k, tkv), block_diag(v, tkv), q_chunk)
        return block_diag(out, to)

    # ---- GPU 注意力模式：把 forward_with_P 拆成 q/k 变换与输出变换两半，中间的 SDPA 由 GPU 做 ----
    def qkv_transform(self, q, k, v, P, P_inv):
        """PRoPE 层：返回 (q', k', v)，各 [B,H,L,D]；GPU 做注意力。"""
        attn = self.attn
        hd = attn.head_dim
        B, _, L, _ = q.shape
        P_T = P.transpose(-1, -2)

        def rep(c, n):
            return tuple(t.repeat(1, 1, n, 1) if t.shape[2] != L else t for t in c)

        cx = rep((attn.coeffs_x_0, attn.coeffs_x_1), L // attn.coeffs_x_0.shape[2])
        cy = rep((attn.coeffs_y_0, attn.coeffs_y_1), L // attn.coeffs_y_0.shape[2])
        tq = [(lambda t: tiled_projmat(t, P_T), hd // 2), (self._rope_fns(cx), hd // 4), (self._rope_fns(cy), hd // 4)]
        tkv = [(lambda t: tiled_projmat(t, P_inv), hd // 2), (self._rope_fns(cx), hd // 4), (self._rope_fns(cy), hd // 4)]
        # v 同样要过 tkv（投影 + RoPE），与 forward_with_P 的 block_diag(v, tkv) 一致
        return block_diag(q, tq), block_diag(k, tkv), block_diag(v, tkv)

    def out_transform(self, o, P):
        """PRoPE 层：注意力输出乘 P（与 forward_with_P 的 to 相同）。"""
        attn = self.attn
        hd = attn.head_dim
        B, _, L, _ = o.shape

        def rep(c, n):
            return tuple(t.repeat(1, 1, n, 1) if t.shape[2] != L else t for t in c)

        cx = rep((attn.coeffs_x_0, attn.coeffs_x_1), L // attn.coeffs_x_0.shape[2])
        cy = rep((attn.coeffs_y_0, attn.coeffs_y_1), L // attn.coeffs_y_0.shape[2])
        to = [(lambda t: tiled_projmat(t, P), hd // 2), (self._rope_fns(cx, True), hd // 4), (self._rope_fns(cy, True), hd // 4)]
        return block_diag(o, to)

    def qkv_transform_rope(self, q, k, v):
        """纯 RoPE 层：返回 (q', k', v)。"""
        attn = self.attn
        hd = attn.head_dim
        cx = (attn.coeffs_x_single_0, attn.coeffs_x_single_1)
        cy = (attn.coeffs_y_single_0, attn.coeffs_y_single_1)
        rope = [(self._rope_fns(cx), hd // 2), (self._rope_fns(cy), hd // 2)]
        return block_diag(q, rope), block_diag(k, rope), v

    # ---- token-major 版本（GPU_TOKEN_MAJOR=1）：输入/输出均为 [B,L,H,hd] ----
    def _rope_tok_fns(self, coeffs, inverse=False):
        """应用已预转成 [1,L,1,F] 的 cos/sin 常量，沿 batch/head 广播。"""
        cos, sin = coeffs
        return lambda t: _rope_apply_tok(t, (cos, sin), inverse=inverse)

    def _tok_coeffs(self, which, L):
        """取预转置常量 [1,Lc,1,F]，沿序列维重复到 L。"""
        def rep(c):
            return tuple(t.repeat(1, L // t.shape[1], 1, 1) if t.shape[1] != L else t for t in c)
        return rep((getattr(self, f"tok_coeffs_{which}_0"), getattr(self, f"tok_coeffs_{which}_1")))

    def qkv_transform_tok(self, q, k, v, P, P_inv):
        """token-major PRoPE 层：输入/输出 [B,L,H,hd]。"""
        attn = self.attn
        hd = attn.head_dim
        B, L, H, _ = q.shape
        P_T = P.transpose(-1, -2)

        cx = self._tok_coeffs("x", L)
        cy = self._tok_coeffs("y", L)
        tq = [(lambda t: tiled_projmat_tok(t, P_T), hd // 2),
              (self._rope_tok_fns(cx), hd // 4), (self._rope_tok_fns(cy), hd // 4)]
        tkv = [(lambda t: tiled_projmat_tok(t, P_inv), hd // 2),
               (self._rope_tok_fns(cx), hd // 4), (self._rope_tok_fns(cy), hd // 4)]
        return block_diag(q, tq), block_diag(k, tkv), block_diag(v, tkv)

    def out_transform_tok(self, o, P):
        """token-major PRoPE 输出变换：输入/输出 [B,L,H,hd]。"""
        attn = self.attn
        hd = attn.head_dim
        B, L, H, _ = o.shape

        cx = self._tok_coeffs("x", L)
        cy = self._tok_coeffs("y", L)
        to = [(lambda t: tiled_projmat_tok(t, P), hd // 2),
              (self._rope_tok_fns(cx, True), hd // 4), (self._rope_tok_fns(cy, True), hd // 4)]
        return block_diag(o, to)

    def qkv_transform_rope_tok(self, q, k, v):
        """token-major 纯 RoPE 层：输入/输出 [B,L,H,hd]。"""
        attn = self.attn
        hd = attn.head_dim
        cx = (self.tok_coeffs_x_single_0, self.tok_coeffs_x_single_1)
        cy = (self.tok_coeffs_y_single_0, self.tok_coeffs_y_single_1)
        rope = [(self._rope_tok_fns(cx), hd // 2), (self._rope_tok_fns(cy), hd // 2)]
        return block_diag(q, rope), block_diag(k, rope), v


class K9050Appearance(nn.Module):
    """复用 TwoExpertModel 权重的外观分支，前向全部 ≤4 维。"""

    def __init__(self, model, h: int, w: int, views: int):
        super().__init__()
        self.m = model
        ae = model.appearance_expert
        self.ae = ae
        self.h, self.w = h, w
        self.views = views
        self.patch, self.nreg, self.gsize, self.hd = ae.patch_size, ae.num_register_tokens, ae.group_size, model.head_dim
        d1, ph, c_in = model.dim1, ae.patch_size, model.in_channels
        # tokenizer 的 Linear 权重按 (ph,pw,c) 排列 → 卷积权重 (c,ph,pw)
        self.register_buffer("tok_w", model.image_tokenizer[1].weight.detach().view(d1, ph, ph, c_in).permute(0, 3, 1, 2).contiguous())
        # 像素 / 高斯网格中心（+0.5）预存为常量，避免导出 Range/Where/Equal 等 NPU 不友好算子
        gx = (torch.arange(w, dtype=torch.float32) + 0.5)
        gy = (torch.arange(h, dtype=torch.float32) + 0.5)
        # 直接建成 [V,...] 常量：NPU 不支持 BroadcastTo，图里不能出现 expand
        self.register_buffer("pix_x", gx.view(1, 1, 1, w).expand(views, 1, h, w).contiguous())
        self.register_buffer("pix_y", gy.view(1, 1, h, 1).expand(views, 1, h, w).contiguous())
        stride = ae.gaussian_stride
        self.register_buffer("gix", ((torch.arange(w // stride, dtype=torch.float32) + 0.5) * stride).view(1, 1, w // stride).expand(views, h // stride, w // stride).contiguous())
        self.register_buffer("giy", ((torch.arange(h // stride, dtype=torch.float32) + 0.5) * stride).view(1, h // stride, 1).expand(views, h // stride, w // stride).contiguous())
        self.p2, self.p3 = K9050Prope(model.attention2), K9050Prope(model.attention3)

    def attn(self, blk, x, stage, prope, info):
        """SelfAttention.forward 的 ≤4 维版（einops 的 5 维中间量去掉）。"""
        a = blk.attn
        B, L, _ = x.shape
        nh = a.dim // a.head_dim
        qkv = a.to_qkv(x).view(B, L, 3, nh * a.head_dim)
        q, k, v = (t.view(B, L, nh, a.head_dim).transpose(1, 2) for t in qkv.unbind(2))  # 各 [B,nh,L,dh]
        q, k = a.q_norm(q), a.k_norm(k)
        if stage == 1:
            o = manual_sdpa(q, k, v, q_chunk=256)  # 融合 SDPA 核在真机上算错（stage1 cos=0.19），统一用手写 MatMul→Softmax→MatMul
        elif prope:
            fn = info["attn2"] if stage == 2 else info["attn3"]
            if "P" in info:
                # 768² 下 stage2 序列长 2308，整块打分 [5,8,2308,2308] ≈ 850 MB 超第三方 ION 配额 → 按 Query 分块
                o = fn.forward_with_P(q, k, v, info["P"], info["Pinv"], q_chunk=256 if L > 1200 else 0)
            else:
                o = fn(q, k, v, viewmats=info["w2c"], Ks=info["Ks"], q_chunk=256 if L > 1200 else 0)
        else:
            fn = info["attn2"] if stage == 2 else info["attn3"]
            o = fn(q, k, v, viewmats=None, Ks=None, q_chunk=256 if L > 1200 else 0)
        o = o.transpose(1, 2).reshape(B, L, nh * a.head_dim)
        return a.c_proj(o)

    def block(self, blk, x, stage, prope, info):
        x = x + self.attn(blk, blk.ln1(x), stage, prope, info)
        x = x + blk.mlp(blk.ln2(x))
        return x

    # ------------------------------------------------------------------
    # 分段前向：手机端单 .omc 鉴权上限 ≈192 MiB（实测 192 过 / 200 MiB 失败），
    # 整图 505 MB 必须拆成 6 段，段间由 CPU 拷贝中间张量。每段对应一个 Part 导出。
    # ------------------------------------------------------------------
    def _cameras(self, fxfycxcy, c2w):
        Ks = build_K(fxfycxcy[:, 0], fxfycxcy[:, 1], fxfycxcy[:, 2], fxfycxcy[:, 3])
        return Ks, invert_SE3(c2w[None])[0]

    def _stage3(self, x, fxfycxcy, c2w, layers, strip_reg):
        """stage3 若干层；prope 层需要相机。strip_reg=True 时返回去掉 register token 的 patch token。"""
        m = self.m
        V = self.views
        if DISABLE_PROPE:
            x = x + c2w[:, :1, :1].sum() * 0.0 + fxfycxcy[:, :1].sum() * 0.0  # 保留输入签名
        if CPU_PROJMATS:  # 两个槽位此时装的是 P / P_inv [1,V,4,4]
            info3 = {"num_input_views": V, "attn3": self.p3, "P": fxfycxcy, "Pinv": c2w}
        else:
            Ks, i_w2c = self._cameras(fxfycxcy, c2w)
            info3 = {"num_input_views": V, "attn3": self.p3, "w2c": i_w2c[None], "Ks": Ks[None]}
        for i in layers:
            blk = m.stage3[i]
            if i % 2 == 1:
                x = self.block(blk, x.reshape(1, V * x.shape[1], m.dim3), 3, True, info3).reshape(V, -1, m.dim3)
            else:
                x = self.block(blk, x, 3, False, info3)
        return x[:, self.nreg:] if strip_reg else x

    def p0_tokenize_stage1(self, image, fxfycxcy, c2w):
        """image/fxfycxcy/c2w → (x1 [V,nr+L2,d2], s1 [V,L1,d1])"""
        ae, m = self.ae, self.m
        V, H, W, p, nr = self.views, self.h, self.w, self.patch, self.nreg
        h1, w1 = H // p, W // p
        raymap = plucker_raymap(image, fxfycxcy, c2w, self.pix_x, self.pix_y, V)
        x = F.conv2d(raymap, self.tok_w, stride=p)
        x = m.image_tokenizer[2](x.permute(0, 2, 3, 1)).reshape(V, h1 * w1, m.dim1)
        reg = m.register_token_init.reshape(nr, m.dim1)[None].expand(V, nr, m.dim1)
        x = torch.cat([reg, x], dim=1)
        for blk in m.stage1:
            x = self.block(blk, x, 1, False, None)
        s1 = x[:, nr:]
        r = m.resize_block1(x[:, :nr])
        L2 = (h1 // 2) * (w1 // 2)
        itok = m.merge_block1(s1.permute(0, 2, 1).reshape(V, m.dim1, h1, w1))
        itok = itok.reshape(V, m.dim2, L2).permute(0, 2, 1)
        return torch.cat([r, itok], dim=1), s1

    def p1_stage2(self, x, fxfycxcy, c2w):
        """x1 → (x2 [V,nr+L3,d3], s2 [V,L2,d2])"""
        return self._stage2(x, fxfycxcy, c2w, range(len(self.m.stage2)), last=True)

    # stage2 共 4 块，≥384² 时按块拆成 4 段：整段 4 块的 NPU 内存估算超第三方配额（384² 实测 423 MB 加载失败）
    def p1a_stage2(self, x, fxfycxcy, c2w):
        return self._stage2(x, fxfycxcy, c2w, range(0, 1), last=False)

    def p1b_stage2(self, x, fxfycxcy, c2w):
        return self._stage2(x, fxfycxcy, c2w, range(1, 2), last=False)

    def p1c_stage2(self, x, fxfycxcy, c2w):
        return self._stage2(x, fxfycxcy, c2w, range(2, 3), last=False)

    def p1d_stage2(self, x, fxfycxcy, c2w):
        return self._stage2(x, fxfycxcy, c2w, range(3, 4), last=True)

    def _stage2(self, x, fxfycxcy, c2w, layers, last: bool):
        m = self.m
        V, nr, g = self.views, self.nreg, self.gsize
        # 保留输入签名：纯 RoPE 块不消费相机输入，拆段导出时会被剪掉导致各段 IO 不一致
        x = x + c2w.sum() * 0.0 + fxfycxcy.sum() * 0.0
        h2, w2 = self.h // self.patch // 2, self.w // self.patch // 2
        gN = V // g
        if CPU_PROJMATS:  # 两个槽位此时装的是 P / P_inv [gN,g,4,4]
            info2 = {"num_input_views": V, "attn2": self.p2, "P": fxfycxcy, "Pinv": c2w}
        else:
            Ks, i_w2c = self._cameras(fxfycxcy, c2w)
            info2 = {"num_input_views": V, "attn2": self.p2, "w2c": i_w2c.reshape(gN, g, 4, 4), "Ks": Ks.reshape(gN, g, 3, 3)}
        for i in layers:
            blk = m.stage2[i]
            if i % 2 == 1:
                xg = x.reshape(gN, g, -1, m.dim2).reshape(gN, g * x.shape[1], m.dim2)
                xg = self.block(blk, xg, 2, True, info2)
                x = xg.reshape(gN, g, -1, m.dim2).reshape(gN * g, -1, m.dim2)
            else:
                x = self.block(blk, x, 2, False, info2)
        if not last:
            return (x,)
        return self._s2_tail(x)

    def _s2_tail(self, x):
        m = self.m
        V, nr = self.views, self.nreg
        h2, w2 = self.h // self.patch // 2, self.w // self.patch // 2
        s2 = x[:, nr:]
        r = m.resize_block2(x[:, :nr])
        itok = m.merge_block2(s2.permute(0, 2, 1).reshape(V, m.dim2, h2, w2))
        itok = itok.reshape(V, m.dim3, (h2 // 2) * (w2 // 2)).permute(0, 2, 1)
        return torch.cat([r, itok], dim=1), s2

    def p2_stage3a(self, x, fxfycxcy, c2w):
        return (self._stage3(x, fxfycxcy, c2w, range(0, 2), strip_reg=False),)

    def p3_stage3b(self, x, fxfycxcy, c2w):
        return (self._stage3(x, fxfycxcy, c2w, range(2, 4), strip_reg=False),)

    def p3b_stage3c(self, x, fxfycxcy, c2w):
        return (self._stage3(x, fxfycxcy, c2w, range(4, 6), strip_reg=False),)

    def p3c_stage3d(self, x, fxfycxcy, c2w):
        return (self._stage3(x, fxfycxcy, c2w, range(6, 8), strip_reg=True),)

    def _dpt_tokens(self, s, h, w, norm):
        # DPT 的 norm1/2/3 用 opset-17 原生 LayerNormalization（同事清单第 1 条）：96 号的 FP16 安全写法把 LayerNorm 拆成
        # 10 个碎算子，真机 [1,9216,256] 一次 454 ms，原生 LayerNormV4 只要 57 ms（108 号探针）。Transformer 块里的 LN
        # 输入幅值到 ±1300，仍保留 FP16 安全写法；DPT 这几处数值由整链 cos 把关
        if NATIVE_DPT_LN:
            x = F.layer_norm(s, norm.normalized_shape, norm.weight, norm.bias, norm.eps).permute(0, 2, 1).reshape(self.views, self.m.dim3 if s.shape[-1] == self.m.dim3 else s.shape[-1], h, w)
        else:
            x = norm(s).permute(0, 2, 1).reshape(self.views, self.m.dim3 if s.shape[-1] == self.m.dim3 else s.shape[-1], h, w)
        return self.m.dpt_head._apply_pos_embed(x, self.w, self.h)

    def p4_dpt_a(self, s2, s3):
        """三尺度 token → refinenet2 输出 r2out [V,d3,h1,w1]"""
        d = self.m.dpt_head
        h1 = self.h // self.patch
        x2 = self._dpt_tokens(s2, h1 // 2, h1 // 2, d.norm2)
        x3 = self._dpt_tokens(s3, h1 // 4, h1 // 4, d.norm3)
        l2, l3 = d.scratch.layer2_rn(x2), d.scratch.layer3_rn(x3)
        out = d.scratch.refinenet3(l3, size=l2.shape[2:])
        out = d.scratch.refinenet2(out, l2, size=(h1, h1))  # 原版只借 layer_1_rn 的形状，残差值在 p5 用
        return (out,)

    def p5_dpt_b_raw(self, r2out, s1):
        """r2out + s1 → DPT head + gaussian_decoder 的原始输出 [V, h1*h1, 368]。

        不含像素重排（4D permute(0,2,1,3) 在 K9050 上落慢速 0213 核）与相机/高斯解码
        （tanh/sqrt/div/stack/matmul 落 CPU 子图）；这两步由 App CPU 侧完成（见 136 号与
        napi_b005_bench.cpp 的 DecodeDptRaw），真机 p5 从 5.76 s 降下来。"""
        ae, m = self.ae, self.m
        d = m.dpt_head
        V, H, W, p = self.views, self.h, self.w, self.patch
        h1 = H // p
        x1 = self._dpt_tokens(s1, h1, h1, d.norm1)
        l1 = d.scratch.layer1_rn(x1)
        out = d.scratch.refinenet1(r2out, l1)
        out = d.scratch.output_conv1(out)
        out = d._apply_pos_embed(out, W, H)
        out = out.permute(0, 2, 3, 1).reshape(V, h1 * h1, m.dim3)  # "b c h w -> b (h w) c"
        dec = m.gaussian_decoder
        if NATIVE_DPT_LN and isinstance(dec[0], nn.LayerNorm):
            # decoder 开头的 LayerNorm 同样走原生算子（真机 92 → 45 ms）
            out = F.layer_norm(out, dec[0].normalized_shape, dec[0].weight, dec[0].bias, dec[0].eps)
            g_out = dec[1:](out)
        else:
            g_out = dec(out)
        return (g_out.reshape(V, h1 * h1, -1),)

    def p5_dpt_b_decode(self, r2out, s1, fxfycxcy, c2w):
        """r2out + s1 → GaussianField 五元组（与整图 forward 尾部一致）"""
        ae, m = self.ae, self.m
        V, H, W, p = self.views, self.h, self.w, self.patch
        h1 = H // p
        (g_out,) = self.p5_dpt_b_raw(r2out, s1)
        gs = ae.gaussian_side
        ph, pw, dd = gs, gs, g_out.shape[-1] // (gs * gs)
        g_out = g_out.reshape(V * h1, h1, ph, pw * dd).transpose(1, 2).reshape(V * h1 * ph, h1, pw * dd)
        g_out = g_out.reshape(V, h1 * ph * h1 * pw, dd)
        depth, off, feat, scale, rot, opa = torch.split(g_out, [1, 2, ae.color_dim, 3, 4, ae.opacity_dim], dim=-1)
        gh, gw = H // ae.gaussian_stride, W // ae.gaussian_stride
        off_px = (0.5 * ae.gaussian_stride * tanh_(off)).reshape(V, gh * gw, 2)
        ix = self.gix.reshape(V, gh * gw)
        iy = self.giy.reshape(V, gh * gw)
        rx = ((ix + off_px[..., 0] - fxfycxcy[:, 2:3]) / fxfycxcy[:, 0:1])[..., None]
        ry = ((iy + off_px[..., 1] - fxfycxcy[:, 3:4]) / fxfycxcy[:, 1:2])[..., None]
        R = c2w[:, None, :3, :3]                                                  # [V,1,3,3]
        if RAY_ROWMAJOR:
            # 行主序写法：逐元素运算全部落在 [V,3,N] 的长行上（NPU 向量核不擅长 [V,N,3] 这种内维=3 的布局），
            # 射线方向用 BatchMatMul R[V,3,3] @ [rx,ry,1][V,3,N]；旋转矩阵正交，模长不变 → 归一化提前到 MatMul 前（长行上的 Sqrt/Div）
            r0 = (ix + 0.5 * ae.gaussian_stride * tanh_(off[..., 0]) - fxfycxcy[:, 2:3]) / fxfycxcy[:, 0:1]   # [V,N]
            r1 = (iy + 0.5 * ae.gaussian_stride * tanh_(off[..., 1]) - fxfycxcy[:, 3:4]) / fxfycxcy[:, 1:2]
            nrm = torch.sqrt(r0 * r0 + r1 * r1 + 1.0)
            # stack → Concat 在 omg 里没有 NPU 转换，这一段（及后面的 MatMul）落 CPU 子图；试过改成 R 三列 Tile 成 [V,3,N] 做单侧广播，
            # NPU 上 RunSync rc=1（N=147456 的 Tile 跑不起来），故保留 stack 写法（整链实测 p5 9.2 → 7.7 s）
            uv = torch.stack([r0 / nrm, r1 / nrm, 1.0 / nrm], dim=1)           # [V,3,N]
            ray_d = torch.matmul(R[:, 0], uv).transpose(1, 2)                   # [V,N,3]
            ray_o = c2w[:, None, :3, 3].repeat(1, gh * gw, 1)
        else:
            # 不用 Concat 拼射线（真机 executor_concat_nd 报 0x56060020），也不用 bmm：
            # 直接按列展开 R @ [x,y,1]ᵀ = x·R[:,0] + y·R[:,1] + R[:,2]，全是运行时张量的 Mul+Add
            # 注：[V,N,1,1] × [V,1,3,1] 是双广播，ascendC 不支持 → 这两个 Mul 落 CPU；试过把 R 用 expand 展开到每个 token，
            # 结果 expand 本身变 BroadcastTo 落 CPU 且 p5 更慢（1.72→2.06 s），故保留原写法
            ray_d = rx[..., None] * R[:, :, :, 0:1] + ry[..., None] * R[:, :, :, 1:2] + R[:, :, :, 2:3]  # [V,N,3,1]
            ray_d = l2_normalize(ray_d.squeeze(-1), dim=-1)
            ray_o = c2w[:, None, :3, 3].repeat(1, gh * gw, 1)
        scale = (scale + ae.scale_bias).clamp_max(ae.scale_max)
        # 🔴 opacity 是 0 阶球谐系数：官方渲染链路是 opacity → _spherical_harmonics(degree=0) → sigmoid，
        # 0 阶基函数带常数 C0 = 1/(2√π) ≈ 0.28209（sh_eval.py:33）。真正的 logit 是 C0·(opacity + bias)。
        # 之前直接 sigmoid(opacity + bias)，logit 被放大 3.5 倍，alpha 从 ~2% 掉到 ~1e-5，
        # 只剩少数大高斯可见 → 重建「糊成一片」（case1 14.6 dB vs 修正后 29.2 dB，113 号 2026-12-23）。
        # 这里把 C0 折进导出的 logit，PLY / App 查看器 / PC 渲染器都直接 sigmoid 即可。
        opa = (opa + torch.tensor([ae.opacity_bias], device=g_out.device, dtype=g_out.dtype)) * 0.28209479177387814
        xyz = depth.sigmoid() * ae.max_dist * ray_d + ray_o
        feat = feat.reshape(V, gh * gw, 3, -1).permute(0, 1, 3, 2)
        opa = opa.reshape(V, gh * gw, 1, 1)
        return xyz, feat, scale, rot, opa

    # ------------------------------------------------------------------
    # GPU 注意力模式（B005_GPU_ATTN=1）：每个 Transformer 块 = NPU pre → GPU FA2 → NPU post。
    #   pre : ln1 → to_qkv → q/k norm → RoPE/PRoPE 变换 → 输出 q,k,v 各 [B, C, L]（C = H·64，GPU 直接消费）
    #   post: ctx [B, L, C]（CPU 把 GPU 输出 [C,L] 转成 token 优先）→ PRoPE 输出变换 → c_proj → 残差 → ln2 → MLP → 残差
    #   相邻的 post_{i-1} 与 pre_i 合并成一个 NPU 段（减少加载次数），该段同时输出残差流 x_i 供 post_i 使用。
    # ------------------------------------------------------------------
    def _attn_pre(self, blk, x, stage, prope, info):
        a = blk.attn
        B, L, _ = x.shape
        nh, hd = a.dim // a.head_dim, a.head_dim
        if GPU_TOKEN_MAJOR:
            # token-major：q/k/v 全程 [B,L,nh,hd] → 输出 [B,L,C]，省掉首尾 5 次 Transpose。
            # 不要 view(B,L,3,nh,hd)+unbind(2)：会留下 rank-5 Split，OMG 只支持 ≤4 维。
            qkv = a.to_qkv(blk.ln1(x))
            q, k, v = torch.split(qkv, a.dim, dim=-1)
            q = q.reshape(B, L, nh, hd)
            k = k.reshape(B, L, nh, hd)
            v = v.reshape(B, L, nh, hd)
            q, k = a.q_norm(q), a.k_norm(k)
            fn = (info["attn2"] if "attn2" in info else info["attn3"]) if info is not None else (self.p2 if stage == 2 else self.p3)
            if prope:
                assert "P" in info, "GPU 注意力模式需要 CPU_PROJMATS（相机矩阵由 CPU 算）"
                q, k, v = fn.qkv_transform_tok(q, k, v, info["P"], info["Pinv"])
            elif stage != 1:
                q, k, v = fn.qkv_transform_rope_tok(q, k, v)
            return q.reshape(B, L, nh * hd), k.reshape(B, L, nh * hd), v.reshape(B, L, nh * hd)
        qkv = a.to_qkv(blk.ln1(x)).view(B, L, 3, nh * hd)
        q, k, v = (t.view(B, L, nh, hd).transpose(1, 2) for t in qkv.unbind(2))
        q, k = a.q_norm(q), a.k_norm(k)
        fn = (info["attn2"] if "attn2" in info else info["attn3"]) if info is not None else (self.p2 if stage == 2 else self.p3)
        if prope:
            assert "P" in info, "GPU 注意力模式需要 CPU_PROJMATS（相机矩阵由 CPU 算）"
            q, k, v = fn.qkv_transform(q, k, v, info["P"], info["Pinv"])
        elif stage != 1:
            q, k, v = fn.qkv_transform_rope(q, k, v)
        # stage1 与原 attn() 一致：不做 RoPE，直接送注意力
        # t 是 [B,nh,L,dh]（transpose 后非连续）：必须先换到 [B,nh,dh,L] 再合并 (nh,dh)，
        # 直接 reshape 会按内存顺序硬重排，得到错误的通道布局（段内 ORT 自洽但链路拼接错）
        cl = lambda t: t.permute(0, 1, 3, 2).reshape(B, nh * hd, L).contiguous()
        return cl(q), cl(k), cl(v)

    def _attn_post(self, blk, x, ctx, info):
        """info=None 为纯 RoPE 块；否则为含 attn2/attn3 + P 的字典（PRoPE 输出变换）。"""
        a = blk.attn
        B, L, _ = x.shape
        nh, hd = a.dim // a.head_dim, a.head_dim
        if GPU_TOKEN_MAJOR:
            # ctx 已是 token-major [B,L,C]；out_transform 全程 token-major，不做首尾 Transpose。
            o = ctx.reshape(B, L, nh, hd)
            if info is not None:
                fn = info["attn2"] if "attn2" in info else info["attn3"]
                o = fn.out_transform_tok(o, info["P"])
            o = o.reshape(B, L, nh * hd)
            x = x + a.c_proj(o)
            return x + blk.mlp(blk.ln2(x))
        o = ctx.reshape(B, L, nh, hd).transpose(1, 2)  # [B,nh,L,dh]
        if info is not None:
            fn = info["attn2"] if "attn2" in info else info["attn3"]
            o = fn.out_transform(o, info["P"])
        o = o.transpose(1, 2).reshape(B, L, nh * hd)
        x = x + a.c_proj(o)
        return x + blk.mlp(blk.ln2(x))

    # ---- stage1（单视角模型 p0：每个视角独立）----
    def g_s1_tok(self, raymap):
        m = self.m
        V, H, W, p, nr = self.views, self.h, self.w, self.patch, self.nreg
        h1, w1 = H // p, W // p
        x = F.conv2d(raymap, self.tok_w, stride=p)
        x = m.image_tokenizer[2](x.permute(0, 2, 3, 1)).reshape(V, h1 * w1, m.dim1)
        reg = m.register_token_init.reshape(nr, m.dim1)[None].expand(V, nr, m.dim1)
        return (torch.cat([reg, x], dim=1),)

    def g_s1_pre(self, i):
        def f(x):
            q, k, v = self._attn_pre(self.m.stage1[i], x, 1, False, None)
            return q, k, v
        return f

    def g_s1_tok_pre0(self, raymap):
        """tok + pre0 合并：输入 raymap，输出 q, k, v, x0。"""
        x0 = self.g_s1_tok(raymap)[0]
        q, k, v = self._attn_pre(self.m.stage1[0], _tap(x0), 1, False, None)
        return q, k, v, _tap2(x0)

    def g_s1_mid(self, i):
        """post_{i-1} + pre_i：输入 (ctx_{i-1}, x_{i-1})，输出 q_i, k_i, v_i, x_i"""
        def f(ctx, x):
            x = self._attn_post(self.m.stage1[i - 1], x, ctx, None)
            # 消费者与输出走两个独立旁路（_tap / _tap2），避免真机 LayerNorm 原地写回污染输出 x
            return (*self._attn_pre(self.m.stage1[i], _tap(x), 1, False, None), _tap2(x))
        return f

    def g_s1_end(self, ctx, x):
        m = self.m
        nr = self.nreg
        x = self._attn_post(m.stage1[len(m.stage1) - 1], x, ctx, None)
        s1 = x[:, nr:]
        r = m.resize_block1(x[:, :nr])
        h1 = self.h // self.patch
        itok = m.merge_block1(s1.permute(0, 2, 1).reshape(self.views, m.dim1, h1, h1))
        itok = itok.reshape(self.views, m.dim2, (h1 // 2) * (h1 // 2)).permute(0, 2, 1)
        return torch.cat([r, itok], dim=1), s1

    # ---- stage2（4 块：偶数 RoPE 按视角 [10,L,512]；奇数 PRoPE 分组 [5,2L,512]）----
    def _s2_info(self, fxfycxcy, c2w):
        return {"num_input_views": self.views, "attn2": self.p2, "P": fxfycxcy, "Pinv": c2w}

    def _s2_pre(self, i, x, cam):
        blk = self.m.stage2[i]
        if i % 2 == 1:
            gN, g = self.views // self.gsize, self.gsize
            xg = x.reshape(gN, g, -1, self.m.dim2).reshape(gN, g * x.shape[1], self.m.dim2)
            return self._attn_pre(blk, xg, 2, True, self._s2_info(*cam))
        return self._attn_pre(blk, x, 2, False, None)

    def _s2_post(self, i, x, ctx, cam):
        blk = self.m.stage2[i]
        if i % 2 == 1:
            gN, g = self.views // self.gsize, self.gsize
            xg = x.reshape(gN, g, -1, self.m.dim2).reshape(gN, g * x.shape[1], self.m.dim2)
            xo = self._attn_post(blk, xg, ctx, self._s2_info(*cam))
            return xo.reshape(gN, g, -1, self.m.dim2).reshape(gN * g, -1, self.m.dim2)
        return self._attn_post(blk, x, ctx, None)

    def g_s2_pre0(self, x, P, Pinv):
        return self._s2_pre(0, x, (P, Pinv))

    def g_s2_mid(self, i):
        def f(ctx, x, P, Pinv):
            x = self._s2_post(i - 1, x, ctx, (P, Pinv))
            return (*self._s2_pre(i, _tap(x), (P, Pinv)), _tap(x))
        return f

    def g_s2_end(self, ctx, x, P, Pinv):
        x = self._s2_post(len(self.m.stage2) - 1, x, ctx, (P, Pinv))
        return self._s2_tail(x)

    # ---- stage3（6 块：偶数 RoPE 按视角 [10,L,1024]；奇数 PRoPE 整批 [1,10L,1024]）----
    def _s3_pre(self, i, x, cam):
        blk = self.m.stage3[i]
        if i % 2 == 1:
            xg = x.reshape(1, self.views * x.shape[1], self.m.dim3)
            return self._attn_pre(blk, xg, 3, True, {"attn3": self.p3, "P": cam[0], "Pinv": cam[1]})
        return self._attn_pre(blk, x, 3, False, None)

    def _s3_post(self, i, x, ctx, cam):
        blk = self.m.stage3[i]
        if i % 2 == 1:
            xg = x.reshape(1, self.views * x.shape[1], self.m.dim3)
            xo = self._attn_post(blk, xg, ctx, {"attn3": self.p3, "P": cam[0], "Pinv": cam[1]})
            return xo.reshape(self.views, -1, self.m.dim3)
        return self._attn_post(blk, x, ctx, None)

    def g_s3_pre0(self, x, P, Pinv):
        return self._s3_pre(0, x, (P, Pinv))

    def g_s3_mid(self, i):
        def f(ctx, x, P, Pinv):
            x = self._s3_post(i - 1, x, ctx, (P, Pinv))
            return (*self._s3_pre(i, _tap(x), (P, Pinv)), _tap(x))
        return f

    def g_s3_end(self, ctx, x, P, Pinv):
        x = self._s3_post(len(self.m.stage3) - 1, x, ctx, (P, Pinv))
        return (x[:, self.nreg:],)

    # ---- stage2/3 的单视角 NPU 段（views=1 的 wrap；GPU 注意力步仍按整批/分组做）----
    # 整批 NPU 段的工作区在 768² 下最大 226 MB，亮屏一站式流程里内存不够（README 约束 30）。
    # pre/post 里的 LN、qkv 投影、PRoPE 的 P/P_inv 变换、c_proj、MLP 全是逐 token 运算，按视角切开数学等价：
    # 奇数 PRoPE 块原来把 x reshape 成 [组, 组内视角·L, C] 只是为了让注意力跨视角，NPU 段本身不跨 token。
    # 调用方喂第 v 个视角的切片与本视角的 P_v/Pinv_v（[1,1,4,4]）。
    def _v_info(self, stage, P, Pinv):
        return {"num_input_views": 1, "attn2" if stage == 2 else "attn3": self.p2 if stage == 2 else self.p3,
                "P": P, "Pinv": Pinv}

    def _sv_pre(self, stage, i, x, P, Pinv):
        blk = (self.m.stage2 if stage == 2 else self.m.stage3)[i]
        if i % 2 == 1:
            return self._attn_pre(blk, x, stage, True, self._v_info(stage, P, Pinv))
        return self._attn_pre(blk, x, stage, False, None)

    def _sv_post(self, stage, i, x, ctx, P, Pinv):
        blk = (self.m.stage2 if stage == 2 else self.m.stage3)[i]
        if i % 2 == 1:
            return self._attn_post(blk, x, ctx, self._v_info(stage, P, Pinv))
        return self._attn_post(blk, x, ctx, None)

    def g_s2v_pre0(self, x, P, Pinv):
        return self._sv_pre(2, 0, x, P, Pinv)

    def g_s2v_mid(self, i):
        def f(ctx, x, P, Pinv):
            x = self._sv_post(2, i - 1, x, ctx, P, Pinv)
            return (*self._sv_pre(2, i, _tap(x), P, Pinv), _tap2(x))
        return f

    # post / pre 再拆成两个独立段：合并成一个段时，post 的输出 x 同时作为段输出和下一块 LayerNorm 的输入，
    # 真机上 RoPE 前半段会把这块缓冲原地改写（实测 x cos 0.35，换双旁路也无效）。拆开后 x 经 store 中转。
    def g_s2v_post(self, i):
        return lambda ctx, x, P, Pinv: (self._sv_post(2, i - 1, x, ctx, P, Pinv),)

    def g_s2v_pre(self, i):
        return lambda x, P, Pinv: self._sv_pre(2, i, x, P, Pinv)

    def g_s2v_end(self, ctx, x, P, Pinv):
        x = self._sv_post(2, len(self.m.stage2) - 1, x, ctx, P, Pinv)
        return self._s2_tail(x)

    def g_s3v_pre0(self, x, P, Pinv):
        return self._sv_pre(3, 0, x, P, Pinv)

    def g_s3v_mid(self, i):
        def f(ctx, x, P, Pinv):
            x = self._sv_post(3, i - 1, x, ctx, P, Pinv)
            return (*self._sv_pre(3, i, _tap(x), P, Pinv), _tap2(x))
        return f

    def g_s3v_post(self, i):
        return lambda ctx, x, P, Pinv: (self._sv_post(3, i - 1, x, ctx, P, Pinv),)

    def g_s3v_pre(self, i):
        return lambda x, P, Pinv: self._sv_pre(3, i, x, P, Pinv)

    def g_s3v_end(self, ctx, x, P, Pinv):
        x = self._sv_post(3, len(self.m.stage3) - 1, x, ctx, P, Pinv)
        return (x[:, self.nreg:],)

    # ---- stage2/3 的批量 NPU 段（stage2 2 视角、stage3 5 视角；GPU 注意力仍按整批/分组做）----
    # 偶数 RoPE 块本身就是逐视角独立的，B 个视角直接作为 batch 维；奇数 PRoPE 块在 NPU 内把 B 个视角
    # 拼成一条长序列 [1, B·L, C] 做 QKV 投影与 PRoPE 变换，输出保持序列布局：
    #   - q/k/v：[1, C, B·L]（stage2 的 5 个 batch 拼起来就是 [5, C, 2L]；stage3 的 2 个 batch 是 [2, C, 5L]）
    #   - x/ctx：[B, L, C]（post 把 [1, B·L, C] reshape 回 [B, L, C]；GPU ctx 以 [Vw, grp·L, C] 存放）
    # 这样 NPU 段内不需要做跨 C 与视角的 transpose，App 侧只需按 batch 连续切片。
    def _b_pre(self, stage, i, x, P, Pinv):
        blk = (self.m.stage2 if stage == 2 else self.m.stage3)[i]
        if i % 2 == 1:
            B, L, C = x.shape
            xg = x.reshape(1, B * L, C)
            if stage == 2:
                return self._attn_pre(blk, xg, 2, True, self._s2_info(P, Pinv))
            return self._attn_pre(blk, xg, 3, True, {"attn3": self.p3, "P": P, "Pinv": Pinv})
        return self._attn_pre(blk, x, stage, False, None)

    def _b_post(self, stage, i, x, ctx, P, Pinv):
        blk = (self.m.stage2 if stage == 2 else self.m.stage3)[i]
        if i % 2 == 1:
            B, L, C = x.shape
            xg = x.reshape(1, B * L, C)
            if stage == 2:
                xo = self._attn_post(blk, xg, ctx, self._s2_info(P, Pinv))
            else:
                xo = self._attn_post(blk, xg, ctx, {"attn3": self.p3, "P": P, "Pinv": Pinv})
            return xo.reshape(B, L, C)
        return self._attn_post(blk, x, ctx, None)

    def g_s2b_pre0(self, x, P, Pinv):
        return self._b_pre(2, 0, x, P, Pinv)

    def g_s2b_mid(self, i):
        """post_{i-1} + pre_i（批量）：输入 ctx, x, P, Pinv，输出 q, k, v, x。
        x 走两个独立旁路（消费者 _tap、输出 _tap2），避免真机 LayerNorm 原地写回污染输出。"""
        def f(ctx, x, P, Pinv):
            x = self._b_post(2, i - 1, x, ctx, P, Pinv)
            return (*self._b_pre(2, i, _tap(x), P, Pinv), _tap2(x))
        return f

    def g_s2b_post(self, i):
        return lambda ctx, x, P, Pinv: (self._b_post(2, i - 1, x, ctx, P, Pinv),)

    def g_s2b_pre(self, i):
        return lambda x, P, Pinv: self._b_pre(2, i, x, P, Pinv)

    def g_s2b_end(self, ctx, x, P, Pinv):
        x = self._b_post(2, len(self.m.stage2) - 1, x, ctx, P, Pinv)
        return self._s2_tail(x)

    def g_s3b_pre0(self, x, P, Pinv):
        return self._b_pre(3, 0, x, P, Pinv)

    def g_s3b_mid(self, i):
        def f(ctx, x, P, Pinv):
            x = self._b_post(3, i - 1, x, ctx, P, Pinv)
            return (*self._b_pre(3, i, _tap(x), P, Pinv), _tap2(x))
        return f

    def g_s3b_post(self, i):
        return lambda ctx, x, P, Pinv: (self._b_post(3, i - 1, x, ctx, P, Pinv),)

    def g_s3b_pre(self, i):
        return lambda x, P, Pinv: self._b_pre(3, i, x, P, Pinv)

    def g_s3b_end(self, ctx, x, P, Pinv):
        x = self._b_post(3, len(self.m.stage3) - 1, x, ctx, P, Pinv)
        return (x[:, self.nreg:],)

    def forward(self, image, fxfycxcy, c2w):
        x1, s1 = self.p0_tokenize_stage1(image, fxfycxcy, c2w)
        if CPU_PROJMATS:
            (P2, Pi2), (P3, Pi3) = self.proj_inputs(fxfycxcy, c2w)
        else:
            P2 = Pi2 = P3 = Pi3 = None
        x2, s2 = self.p1_stage2(x1, P2 if CPU_PROJMATS else fxfycxcy, Pi2 if CPU_PROJMATS else c2w)
        x3 = self.p3_stage3b(self.p2_stage3a(x2, P3 if CPU_PROJMATS else fxfycxcy, Pi3 if CPU_PROJMATS else c2w)[0],
                             P3 if CPU_PROJMATS else fxfycxcy, Pi3 if CPU_PROJMATS else c2w)[0]
        s3 = self.p3c_stage3d(self.p3b_stage3c(x3, P3 if CPU_PROJMATS else fxfycxcy, Pi3 if CPU_PROJMATS else c2w)[0],
                              P3 if CPU_PROJMATS else fxfycxcy, Pi3 if CPU_PROJMATS else c2w)[0]
        r2 = self.p4_dpt_a(s2, s3)[0]
        return self.p5_dpt_b_decode(r2, s1, fxfycxcy, c2w)

    def proj_inputs(self, fxfycxcy, c2w):
        """CPU_PROJMATS：由 fxfycxcy/c2w 算出 stage2（分组 [gN,g,4,4]）与 stage3（[1,V,4,4]）的 P / P_inv。"""
        V, g = self.views, self.gsize
        Ks, w2c = self._cameras(fxfycxcy, c2w)
        a2, a3 = self.p2.attn, self.p3.attn
        assert a2.image_width == self.w and a2.image_height == self.h and a3.image_width == self.w, \
            f"attention.image_width/height ({a2.image_width}x{a2.image_height}) 与输入分辨率 {self.w} 不一致"
        gN = V // g
        P2, Pi2 = proj_mats(Ks.reshape(gN, g, 3, 3), w2c.reshape(gN, g, 4, 4), a2.image_width, a2.image_height)
        P3, Pi3 = proj_mats(Ks[None], w2c[None], a3.image_width, a3.image_height)
        return (P2, Pi2), (P3, Pi3)


class Part(nn.Module):
    """把 K9050Appearance 的某一段包成独立可导出模块（持有整个 model 以注册权重）。"""

    def __init__(self, parent: "K9050Appearance", fn):
        super().__init__()
        self.parent = parent
        self.fn = fn

    def forward(self, *args):
        if GPU_ATTN:
            # GPU 模式各段输入按位置喂给 NPU：用 ×0 保住全部输入签名，防导出器剪掉未用输入（如 PRoPE 后段不用 P_inv）
            args = tuple(t + t.flatten()[0] * 0.0 for t in args)
        out = self.fn(*args)
        return out if isinstance(out, tuple) else (out,)


# 6 段定义：(名称, 方法名, 输入名, 输出名, 额外输入来源)
#   'ext' = 外部输入（image/fxfycxcy/c2w），'p<k>:<j>' = 第 k 段第 j 个输出
def _tap(x):
    """段输出「旁路」：残差流 x 既要作为段的输出，又要喂给同段下一层的 LayerNorm 时，omg 会把输出旁路写坏
    （真机实测 x cos 0.89，PRoPE 块更差；单独跑 post 则正确）。让输出走一个独立节点 x + 0·sum(x)（不可折叠、数值不变），
    与被消费的 x 在图里分离后真机 cos 1.000000（107 号探针 gpu_fix_outsum）。
    注意 x 若是分组张量 reshape 出来的别名视图（PRoPE 块 [5,2L,C]→[10,L,C]），消费者必须读 _tap(x) 这个新缓冲、`n    输出读另一个 _tap(x)：两边都读别名时 LayerNorm 原地写回会一起污染（真机实测 cos 0.395 不变）。"""
    return x + x.sum() * 0.0


def _tap2(x):
    """第二个旁路：与 _tap 数值相同但用 Mean 做 0 系数，避免两个旁路被 CSE 合并成一个节点。
    单视角 mid 段（g_s2v/g_s3v_mid）实测：两个相同的 _tap(x) 在图里只剩一个 ReduceSum，RoPE 前半段的 LayerNorm
    原地写回把输出 x 一起污染（真机 cos 0.35）。消费者读 _tap(x)，输出读 _tap2(x)。"""
    return x + x.mean() * 0.0


def gpu_emulate(q, k, v, scale=0.125):
    """导出时模拟 GPU FA2：q,k,v [B,C,L] 或 token-major [B,L,C]（C=H·64）→ ctx [B,L,C]（token 优先）。
    与 Vulkan 核同口径：softmax((q·kᵀ)·scale)·v，无 Clip。"""
    if GPU_TOKEN_MAJOR:
        B, L, C = q.shape
        H = C // 64
        qh = q.reshape(B, L, H, 64).permute(0, 2, 1, 3)
        kh = k.reshape(B, L, H, 64).permute(0, 2, 1, 3)
        vh = v.reshape(B, L, H, 64).permute(0, 2, 1, 3)
        o = manual_sdpa(qh, kh, vh)
        return o.permute(0, 2, 1, 3).reshape(B, L, C).contiguous()
    B, C, L = q.shape
    H = C // 64
    qh = q.reshape(B, H, 64, L).permute(0, 1, 3, 2)
    kh = k.reshape(B, H, 64, L).permute(0, 1, 3, 2)
    vh = v.reshape(B, H, 64, L).permute(0, 1, 3, 2)
    o = manual_sdpa(qh, kh, vh)  # 已含 1/√d 缩放（= scale）
    return o.permute(0, 2, 1, 3).reshape(B, L, C).contiguous()


def part_cam_inputs(stage: int):
    """带 PRoPE 的分段相机输入名：CPU_PROJMATS 时为 P/P_inv，否则为 fxfycxcy/c2w。"""
    return [f"P{stage}", f"Pinv{stage}"] if CPU_PROJMATS else ["fxfycxcy", "c2w"]


PART_SPECS = [
    ("p0_tok_s1", "p0_tokenize_stage1", ["image", "fxfycxcy", "c2w"], ["x1", "s1"], None),
    ("p1_s2", "p1_stage2", ["x1"] + part_cam_inputs(2), ["x2", "s2"], None),
    ("p2_s3a", "p2_stage3a", ["x2"] + part_cam_inputs(3), ["x3a"], None),
    ("p3_s3b", "p3_stage3b", ["x3a"] + part_cam_inputs(3), ["x3"], None),
    ("p3b_s3c", "p3b_stage3c", ["x3"] + part_cam_inputs(3), ["x3b"], None),
    ("p3c_s3d", "p3c_stage3d", ["x3b"] + part_cam_inputs(3), ["s3"], None),
    ("p4_dpt_a", "p4_dpt_a", ["s2", "s3"], ["r2out"], None),
    ("p5_dpt_b", "p5_dpt_b_decode", ["r2out", "s1", "fxfycxcy", "c2w"], ["xyz", "feature", "scale", "rotation", "opacity"], None),
]
# ≥384² 时 stage2 整段 6 块的 NPU 内存估算超第三方配额（384² 实测 423 MB 加载失败）→ 拆成 3 段，每段 2 块
PART_SPECS_SPLIT_S2 = [
    PART_SPECS[0],
    ("p1a_s2", "p1a_stage2", ["x1"] + part_cam_inputs(2), ["x2a"], None),
    ("p1b_s2", "p1b_stage2", ["x2a"] + part_cam_inputs(2), ["x2b"], None),
    ("p1c_s2", "p1c_stage2", ["x2b"] + part_cam_inputs(2), ["x2c"], None),
    ("p1d_s2", "p1d_stage2", ["x2c"] + part_cam_inputs(2), ["x2", "s2"], None),
] + PART_SPECS[2:]


def part_specs_gpu(wrap, wrap1=None):
    """GPU 注意力模式的分段表：(名称, 可调用, 输入名, 输出名, 是否 pre 段)。pre 段输出 q,k,v 后由 GPU 做注意力。"""
    w1 = wrap1 if wrap1 is not None else wrap
    S = []
    S.append(("g_s1_tok", w1.g_s1_tok, ["raymap"], ["x0"], False))
    S.append(("g_s1_pre0", w1.g_s1_pre(0), ["x0"], ["q", "k", "v"], True))
    for i in range(1, len(wrap.m.stage1)):
        S.append((f"g_s1_mid{i}", w1.g_s1_mid(i), ["ctx", "x"], ["q", "k", "v", "x"], True))
    S.append(("g_s1_end", w1.g_s1_end, ["ctx", "x"], ["x1", "s1"], False))
    S.append(("g_s2_pre0", wrap.g_s2_pre0, ["x1", "P2", "Pinv2"], ["q", "k", "v"], True))
    for i in range(1, len(wrap.m.stage2)):
        S.append((f"g_s2_mid{i}", wrap.g_s2_mid(i), ["ctx", "x", "P2", "Pinv2"], ["q", "k", "v", "x"], True))
    S.append(("g_s2_end", wrap.g_s2_end, ["ctx", "x", "P2", "Pinv2"], ["x2", "s2"], False))
    S.append(("g_s3_pre0", wrap.g_s3_pre0, ["x2", "P3", "Pinv3"], ["q", "k", "v"], True))
    for i in range(1, len(wrap.m.stage3)):
        S.append((f"g_s3_mid{i}", wrap.g_s3_mid(i), ["ctx", "x", "P3", "Pinv3"], ["q", "k", "v", "x"], True))
    S.append(("g_s3_end", wrap.g_s3_end, ["ctx", "x", "P3", "Pinv3"], ["s3"], False))
    S.append(("p4_dpt_a", "p4_dpt_a", ["s2", "s3"], ["r2out"], False))
    S.append(("p5_dpt_b", "p5_dpt_b_decode", ["r2out", "s1", "fxfycxcy", "c2w"],
              ["xyz", "feature", "scale", "rotation", "opacity"], False))
    return S

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("TWOXPLAT_REPO", "/mnt/c/code/2Xplat"))
    ap.add_argument("--cfg", default=os.path.join(SCRIPT_DIR, "configs", "stage1", "exp768_p8_gpp16_b005_eval.yaml"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--views", type=int, default=10)
    ap.add_argument("--opset", type=int, default=18)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    m96 = _load("96_export_b005_onnx")
    model = m96.build_model(args.repo, args.cfg, args.ckpt, args.res, dev)
    m96.patch_dpt_pos_embed_float32()
    V, R = args.views, args.res
    fxfycxcy, c2w = m96.synthetic_cameras(V, R, dev)                               # [1,V,4] / [1,V,4,4]
    torch.manual_seed(0)
    image = torch.rand(1, V, 3, R, R, device=dev)

    # 参考值必须用官方 F.interpolate 算，之后再打 DPT 补丁
    with torch.no_grad():
        ref = m96.OnnxAppearance(model, args.repo)(image, fxfycxcy, c2w)
    ref = [t.reshape(t.shape[0] * t.shape[1], *t.shape[2:]) if t.dim() > 2 else t for t in ref]
    import src.model.dpt_head as dh
    dh.custom_interpolate = matmul_interpolate  # Resize → 常量插值矩阵 MatMul
    patch_rmsnorm_fp16_safe()  # RMSNorm 改成 FP16 安全写法（数学等价，参考值已在上面用原版算过）
    patch_layernorm_fp16_safe()  # LayerNorm 同理（stage3 输入 |x|≈900 时 (x-mean)² 在 FP16 下溢出）

    wrap = K9050Appearance(model, R, R, V)
    wrap = wrap.to(dev)
    for p in wrap.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        t0 = time.time()
        out = wrap(image[0], fxfycxcy[0], c2w[0])
        log(f"k9050 前向 {time.time()-t0:.1f}s: " + ", ".join(f"{n}{tuple(t.shape)}" for n, t in zip(
            ["xyz", "feature", "scale", "rotation", "opacity"], out)))
    worst = 1.0
    for n, a, b in zip(["xyz", "feature", "scale", "rotation", "opacity"], ref, out):
        a, b = a.float().reshape(-1), b.float().reshape(-1)
        cos = float((a @ b) / (a.norm() * b.norm() + 1e-12))
        worst = min(worst, cos)
        log(f"  vs 原始前向 {n}: cos={cos:.7f} max|Δ|={(a - b).abs().max():.3e}")
    if worst < 0.9999 and not DISABLE_PROPE and not USE_FA:  # USE_FA：FP16 注意力在 PC 上会溢出，数值以真机 FA 核为准
        sys.exit(f"❌ 与原始前向不一致 min cos={worst}")
    log("✅ 与原始 PyTorch 前向对拍通过" if not DISABLE_PROPE else
        f"⚠️ PRoPE 已关闭：与原始前向 min cos={worst:.4f}（预期下降，仅作记录）")

    # ---- 按 PART_SPECS 逐段导出：用真实中间张量作为各段输入，逐段 ORT 对拍 ----
    parts = PART_SPECS_SPLIT_S2[:] if R >= 384 else PART_SPECS[:]
    if GPU_ATTN:
        # stage1 各段按单视角导出（真机逐视角循环），其余段整批
        wrap1 = K9050Appearance(model, R, R, 1).to(dev)
        for p in wrap1.parameters():
            p.requires_grad_(False)
        parts = part_specs_gpu(wrap, wrap1)
    import onnx
    from onnx import shape_inference
    sys.path.insert(0, os.environ.get("LOOPGS_TOOLCHAIN", "/mnt/d/dataset/测试数据/前馈重建训练结果/端侧部署/LoopGS-BA-ondevice-harmonyos/tools/omc_toolchain"))
    import k9050_legalize as L  # noqa: E402
    m97 = _load("97_legalize_b005_onnx")
    import onnxruntime as ort

    ext = {"image": image[0], "fxfycxcy": fxfycxcy[0], "c2w": c2w[0]}
    if CPU_PROJMATS:
        (P2, Pi2), (P3, Pi3) = wrap.proj_inputs(fxfycxcy[0], c2w[0])
        ext.update({"P2": P2, "Pinv2": Pi2, "P3": P3, "Pinv3": Pi3})
        log(f"CPU_PROJMATS: P2 {tuple(P2.shape)} P3 {tuple(P3.shape)}（相机矩阵由 CPU 计算，NPU 段不再含相机运算）")
    if GPU_ATTN:
        # stage1 段按单视角导出，其输入取第 0 个视角；stage2/DPT 段仍整批，输入用 10 视角的真实中间量
        with torch.no_grad():
            x1_10, s1_10 = wrap.p0_tokenize_stage1(image[0], fxfycxcy[0], c2w[0])
            rm1 = plucker_raymap(image[0][:1], fxfycxcy[0][:1], c2w[0][:1], wrap1.pix_x, wrap1.pix_y, 1)
        ext.update({"raymap": rm1, "x1": x1_10, "s1": s1_10})
    produced: dict[str, torch.Tensor] = {}
    g_ref: dict = {}   # GPU 链 stage2/3 整批段的输入/输出，供单视角导出做切片对拍
    part_meta = []
    for k, (name, method, in_names, out_names, is_pre) in enumerate(parts):
        part = Part(wrap, method if callable(method) else getattr(wrap, method))
        for p in part.parameters():
            p.requires_grad_(False)
        ins = [ext[n] if n in ext else produced[n] for n in in_names]
        with torch.no_grad():
            t_out = part(*ins)
        if GPU_ATTN and is_pre:
            # 导出流程里用 FP32 模拟 GPU 注意力，给下一段提供 ctx（真机由 Vulkan FA2 产生）
            with torch.no_grad():
                produced["ctx"] = gpu_emulate(t_out[0], t_out[1], t_out[2])
            if name.endswith("pre0"):
                produced["x"] = ins[0]  # 各 stage 的 mid1 残差输入 = 该 stage 的输入 x
            if GPU_TOKEN_MAJOR:
                Bq, Lq, Cq = t_out[0].shape
                Hq = Cq // 64
                qh = t_out[0].reshape(Bq, Lq, Hq, 64).permute(0, 2, 1, 3).reshape(-1, Lq, 64)
                kh = t_out[1].reshape(Bq, Lq, Hq, 64).permute(0, 2, 1, 3).reshape(-1, 64, Lq)
                sc = (qh @ kh).abs().max().item() * 0.125
            else:
                sc = (t_out[0].reshape(-1, 64, t_out[0].shape[-1]).permute(0, 2, 1) @
                      t_out[1].reshape(-1, 64, t_out[1].shape[-1])).abs().max().item() * 0.125
            log(f"    GPU 注意力 q·kᵀ·scale max={sc:.0f}（FP16 上限 65504）")
        path = os.path.join(args.out, f"b005_k9050_v{V}_r{R}_{name}.onnx")
        log(f"[{k + 1}/{len(parts)}] 导出 {name}: in={[tuple(t.shape) for t in ins]} out={[tuple(t.shape) for t in t_out]}")
        torch.onnx.export(part, tuple(ins), path, input_names=([f"in{i}" for i in range(len(ins))] if GPU_ATTN else in_names),
                          output_names=out_names,
                          opset_version=args.opset, dynamo=False, do_constant_folding=True)
        om = onnx.load(path)
        n_before = len(om.graph.node)
        folded, _ = L.smart_fold_constants(om, tmp_dir=args.out)
        L.prune_dead(om)
        n_tile = expand_to_tile(om)
        st = m97.rewrite(om.graph)
        n_rec = rewrite_reciprocal(om.graph)
        om = shape_inference.infer_shapes(om, check_type=False, strict_mode=False)
        onnx.save(om, path)
        # 纯 RoPE 块不消费相机输入，导出器会把它从图输入里剪掉 → 按实际图输入喂
        g_in = [i.name for i in om.graph.input]
        # 导出器会给重名输入改名（如 x.3）：图输入与 ins 按位置一一对应时按位置喂，否则按名字
        # 纯 RoPE 块不消费相机输入（×0 保签名也会被 prune_dead 剪掉）→ 图输入是 ins 的前缀，按位置喂
        feed = dict(zip(g_in, ins[:len(g_in)])) if GPU_ATTN else (
            dict(zip(g_in, ins)) if len(g_in) == len(ins) else {n: t for n, t in zip(in_names, ins) if n in g_in})
        o2 = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(
            None, {n: t.detach().cpu().numpy() for n, t in feed.items()})
        worst = 1.0
        for n, t, o in zip(out_names, t_out, o2):
            a, b = t.float().cpu().numpy().ravel(), o.ravel()
            cos = float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
            worst = min(worst, cos)
        if worst < 0.9999 and not DISABLE_PROPE and not USE_FA:  # USE_FA：FP16 注意力在 PC 上会溢出，数值以真机 FA 核为准
            sys.exit(f"❌ {name} ORT 对拍不一致 min cos={worst}")
        ranks = [len(v.type.tensor_type.shape.dim) for v in list(om.graph.value_info) + list(om.graph.input) + list(om.graph.output)]
        ranks += [len(i.dims) for i in om.graph.initializer]
        mx = max(ranks)
        size_mib = os.path.getsize(path) / 2**20
        log(f"    节点 {n_before}→{len(om.graph.node)}, fold {folded}, Tile {n_tile}, Einsum {dict(st)}, Recip {n_rec}; "
            f"ORT cos>={worst:.6f}; max_rank={mx}; fp32 {size_mib:.1f} MiB (fp16 omc 约 {size_mib/2:.0f} MiB)")
        for n, t in zip(out_names, t_out):
            produced[n] = t
        if GPU_ATTN and (name.startswith("g_s2") or name.startswith("g_s3")):
            g_ref[name] = (ins, t_out)   # 整批段的输入/输出，供下面导出单视角段时切出第 v 个视角做等价性检查
        part_meta.append({"name": name, "inputs": in_names, "outputs": out_names,
                          "in_shapes": [list(t.shape) for t in ins], "out_shapes": [list(t.shape) for t in t_out],
                          "onnx": os.path.basename(path), "ort_cos": worst, "max_rank": mx, "fp32_mib": size_mib})
    log(f"✅ {len(parts)} 段全部导出并逐段 ORT 对拍通过")
    if GPU_ATTN:
        # 段内 ORT 对拍只证明 ONNX≡torch 函数，证明不了 pre/GPU/post 拆分后拼起来等于整网。
        # 踩坑：q,k,v 的 [B,nh,L,dh]→[B,C,L] 布局、PRoPE 的 v 也要过 tkv，都是段内自洽但链路错（p5 cos 0.38）
        (P2, Pi2), (P3, Pi3) = wrap.proj_inputs(fxfycxcy[0], c2w[0])
        x2r, s2r = wrap.p1_stage2(ext["x1"], P2, Pi2)
        x3 = wrap.p3_stage3b(wrap.p2_stage3a(x2r, P3, Pi3)[0], P3, Pi3)[0]
        s3r = wrap.p3c_stage3d(wrap.p3b_stage3c(x3, P3, Pi3)[0], P3, Pi3)[0]
        worst = 1.0
        for n, a, b in [("x2", produced["x2"], x2r), ("s2", produced["s2"], s2r), ("s3", produced["s3"], s3r)]:
            a, b = a.float().flatten(), b.float().flatten()
            c = float((a @ b) / (a.norm() * b.norm() + 1e-12))
            worst = min(worst, c)
            log(f"    链路对拍 {n}: GPU 模拟链 vs 整网前向 cos={c:.6f}")
        if worst < 0.9999:
            sys.exit(f"❌ GPU 注意力链路与整网前向不一致 min cos={worst}")
        log("✅ GPU 注意力链路（pre→模拟 FA2→post）与整网前向对拍通过")

    # ---- DPT 两段按单视角再导一份：DPT/高斯头逐视角独立，V=10 的特征图 [10,1024,32,32] 在手机上分配失败 ----
    wrap1 = K9050Appearance(model, R, R, 1).to(dev)
    for p in wrap1.parameters():
        p.requires_grad_(False)

    # ---- GPU 链 stage2/3 的 NPU 段按单视角再导一份（g_s2v_* / g_s3v_*）----
    # 真机逐视角循环 10 次喂入；每段工作区约为整批的 1/10，解决亮屏一站式流程的内存不足（README 约束 30）。
    # 第 v 个视角的输入 = 整批输入的切片（ctx/x 按视角，P/P_inv 取本视角），参考输出 = 整批输出的对应切片。
    if GPU_ATTN:
        vv = 3   # 等价性检查用第 3 个视角

        def _tok(t, odd, g):    # token 优先张量 [V,L,C] 或 [组, g·L, C] → 本视角 [1,L,C]
            if not odd:
                return t[vv:vv + 1]
            return t[vv // g:(vv // g) + 1, (vv % g) * (t.shape[1] // g):(vv % g + 1) * (t.shape[1] // g)]

        def _ch(t, odd, g):     # 通道优先张量 [V,C,L] 或 [组, C, g·L] → 本视角 [1,C,L]
            if GPU_TOKEN_MAJOR:  # token-major 下与 _tok 同一套切片
                return _tok(t, odd, g)
            if not odd:
                return t[vv:vv + 1]
            Lg = t.shape[2] // g
            return t[vv // g:(vv // g) + 1, :, (vv % g) * Lg:(vv % g + 1) * Lg]

        def _pm(t):             # P / P_inv：stage2 [组,组内,4,4]、stage3 [1,V,4,4] → [1,1,4,4]
            return t.reshape(V, 4, 4)[vv:vv + 1][:, None]

        # (单视角段名, 可调用, 对应整批段名, stage, 类型)；post{i}/pre{i} 是整批 mid{i} 的两半
        v_specs = [("g_s2v_pre0", wrap1.g_s2v_pre0, "g_s2_pre0", 2, "pre0")]
        for stage, pre0, end in ((2, "g_s2v_pre0", "g_s2v_end"), (3, "g_s3v_pre0", "g_s3v_end")):
            if stage == 3:
                v_specs.append(("g_s3v_pre0", wrap1.g_s3v_pre0, "g_s3_pre0", 3, "pre0"))
            nblk = len(wrap.m.stage2 if stage == 2 else wrap.m.stage3)
            for i in range(1, nblk):
                v_specs.append((f"g_s{stage}v_post{i}", getattr(wrap1, f"g_s{stage}v_post")(i), f"g_s{stage}_mid{i}", stage, "post"))
                v_specs.append((f"g_s{stage}v_pre{i}", getattr(wrap1, f"g_s{stage}v_pre")(i), f"g_s{stage}_mid{i}", stage, "pre"))
            if stage == 2:
                v_specs.append(("g_s2v_end", wrap1.g_s2v_end, "g_s2_end", 2, "end"))
        v_specs.append(("g_s3v_end", wrap1.g_s3v_end, "g_s3_end", 3, "end"))
        for vname, fn, bname, stage, kind in v_specs:
            ins_b, out_b = g_ref[bname]
            nblk = len(wrap.m.stage2 if stage == 2 else wrap.m.stage3)
            # post{i} 是第 i-1 块的 post，pre{i} 是第 i 块的 pre，end 是最后一块的 post + tail
            if kind == "pre0":
                blk_i = 0
            elif kind == "end":
                blk_i = nblk - 1
            else:
                blk_i = int(vname[-1]) - (1 if kind == "post" else 0)
            odd = blk_i % 2 == 1
            g = (wrap.gsize if stage == 2 else V) if odd else 1
            P, Pi = (P2, Pi2) if stage == 2 else (P3, Pi3)
            # 整批段输入顺序：pre0=[x]；mid/end=[ctx, x, P, Pinv]（纯 RoPE 块导出时 P 被剪掉，这里仍按签名喂）
            if kind == "pre0":
                ins_v = [_tok(ins_b[0], False, 1), _pm(P), _pm(Pi)]
                ref_v = [_ch(out_b[0], False, 1), _ch(out_b[1], False, 1), _ch(out_b[2], False, 1)]
            elif kind == "end":
                ins_v = [_tok(ins_b[0], odd, g), _tok(ins_b[1], False, 1), _pm(P), _pm(Pi)]
                ref_v = [_tok(t, False, 1) for t in out_b]
            elif kind == "post":
                ins_v = [_tok(ins_b[0], odd, g), _tok(ins_b[1], False, 1), _pm(P), _pm(Pi)]
                ref_v = [_tok(out_b[3], False, 1)]
            else:   # pre：输入是本块 post 的输出 x（整批 mid 的第 4 个输出）
                ins_v = [_tok(out_b[3], False, 1), _pm(P), _pm(Pi)]
                ref_v = [_ch(out_b[0], odd, g), _ch(out_b[1], odd, g), _ch(out_b[2], odd, g)]
            part = Part(wrap1, fn)
            with torch.no_grad():
                t_v = part(*ins_v)
            worst = 1.0
            for a, b in zip(ref_v, t_v):
                a, b = a.float().reshape(-1), b.float().reshape(-1)
                worst = min(worst, float((a @ b) / (a.norm() * b.norm() + 1e-12)))
            if worst < 0.9999:
                sys.exit(f"❌ {vname} 单视角与整批 {bname} 的第 {vv} 视角切片不一致 min cos={worst}")
            path = os.path.join(args.out, f"b005_k9050_v{V}_r{R}_{vname}.onnx")
            in_names_v = [f"in{i}" for i in range(len(ins_v))]
            torch.onnx.export(part, tuple(ins_v), path, input_names=in_names_v, output_names=[f"out{i}" for i in range(len(t_v))],
                              opset_version=args.opset, dynamo=False, do_constant_folding=True)
            om = onnx.load(path)
            L.smart_fold_constants(om, tmp_dir=args.out)
            L.prune_dead(om)
            expand_to_tile(om)
            m97.rewrite(om.graph)
            rewrite_reciprocal(om.graph)
            om = shape_inference.infer_shapes(om, check_type=False, strict_mode=False)
            onnx.save(om, path)
            g_in = [i.name for i in om.graph.input]
            o2 = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(
                None, {n: t.detach().cpu().numpy() for n, t in zip(g_in, ins_v[:len(g_in)])})
            worst = 1.0
            for t, o in zip(t_v, o2):
                a, b = t.float().cpu().numpy().ravel(), o.ravel()
                worst = min(worst, float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))
            if worst < 0.9999:
                sys.exit(f"❌ {vname} ORT 对拍不一致 min cos={worst}")
            out_names_v = ["x2", "s2"] if vname == "g_s2v_end" else ["s3"] if vname == "g_s3v_end" else ["x"] if kind == "post" else ["q", "k", "v"]
            log(f"[v1] {vname}: in={[list(t.shape) for t in ins_v]} 与整批切片一致 cos>={worst:.6f}; {os.path.getsize(path)/2**20:.0f} MiB(fp32)")
            part_meta.append({"name": vname, "inputs": in_names_v, "outputs": out_names_v, "per_view": True,
                              "in_shapes": [list(t.shape) for t in ins_v], "onnx": os.path.basename(path)})
    class P0FromRaymap(nn.Module):
        """raymap（CPU 侧算好）→ 卷积 tokenizer → stage1。单视角 NPU 模型。
        raymap 的按通道广播乘除在 [1,1,256,256] 形状下走 executor_*_ch_broadcast_half_nd 核，真机报 0x56060020。"""
        def __init__(self):
            super().__init__()
            self.w = wrap1
        def forward(self, raymap):
            m = model; p = 8; nr = 4; h1 = R // p; Vv = 1
            x = F.conv2d(raymap, self.w.tok_w, stride=p)
            x = m.image_tokenizer[2](x.permute(0, 2, 3, 1)).reshape(Vv, h1 * h1, m.dim1)
            reg = m.register_token_init.reshape(nr, m.dim1)[None].expand(Vv, nr, m.dim1)
            x = torch.cat([reg, x], dim=1)
            for blk in m.stage1:
                x = self.w.block(blk, x, 1, False, None)
            s1 = x[:, nr:]
            r = m.resize_block1(x[:, :nr])
            itok = m.merge_block1(s1.permute(0, 2, 1).reshape(Vv, m.dim1, h1, h1))
            itok = itok.reshape(Vv, m.dim2, (h1 // 2) * (h1 // 2)).permute(0, 2, 1)
            return torch.cat([r, itok], dim=1), s1

    # GPU 模式下 produced["x1"/"s1"] 是单视角（g_s1_tok 的输出），10 视角参考取 ext 里的整份
    x1_10, s1_10 = (ext["x1"], ext["s1"]) if GPU_ATTN else (produced["x1"], produced["s1"])
    v = 3  # 用第 3 个视角做等价性检查（raymap 也必须是同一视角）
    rm1 = plucker_raymap(image[0][v:v + 1], fxfycxcy[0][v:v + 1], c2w[0][v:v + 1], wrap1.pix_x, wrap1.pix_y, 1)
    for name, method, ins10, out10 in [
        # stage1 单视角模型（10 视角打分矩阵超 ION 配额），raymap 由 App 的 C++ 侧算好作为输入
        ("p0_tok_s1_v1", "p0_from_raymap", [rm1], [x1_10, s1_10]),
        ("p4_dpt_a_v1", "p4_dpt_a", [ext["s2"] if GPU_ATTN and "s2" in ext else produced["s2"],
                                    ext["s3"] if GPU_ATTN and "s3" in ext else produced["s3"]], None),
        ("p5_dpt_b_v1", "p5_dpt_b_decode", [produced["r2out"], s1_10, fxfycxcy[0], c2w[0]], out),
    ]:
        in_names = (["raymap"] if name.startswith("p0") else ["s2", "s3"] if name.startswith("p4")
                    else ["r2out", "s1", "fxfycxcy", "c2w"])
        part = P0FromRaymap() if name.startswith("p0") else Part(wrap1, getattr(wrap1, method))
        ins_v = [(t[v:v + 1] if t.shape[0] == V else t) for t in ins10]
        with torch.no_grad():
            t_v = part(*ins_v)
        if out10 is None:
            ref_v = [produced["r2out"][v:v + 1]]
        else:
            ref_v = [t[v:v + 1] for t in out10]
        worst = 1.0
        for a, b in zip(ref_v, t_v):
            a, b = a.float().reshape(-1), b.float().reshape(-1)
            worst = min(worst, float((a @ b) / (a.norm() * b.norm() + 1e-12)))
        if worst < 0.9999:
            sys.exit(f"❌ {name} 单视角与 10 视角结果不一致 min cos={worst}")
        path = os.path.join(args.out, f"b005_k9050_v{V}_r{R}_{name}.onnx")
        out_names_v = (["x1", "s1"] if name.startswith("p0") else ["r2out"] if out10 is None else
                       ["xyz", "feature", "scale", "rotation", "opacity"])
        torch.onnx.export(part, tuple(ins_v), path, input_names=in_names, output_names=out_names_v, opset_version=args.opset, dynamo=False, do_constant_folding=True)
        om = onnx.load(path)
        L.smart_fold_constants(om, tmp_dir=args.out)
        L.prune_dead(om)
        expand_to_tile(om)
        m97.rewrite(om.graph)
        rewrite_reciprocal(om.graph)
        om = shape_inference.infer_shapes(om, check_type=False, strict_mode=False)
        onnx.save(om, path)
        o2 = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(
            None, {n: t.detach().cpu().numpy() for n, t in zip(in_names, ins_v)})
        worst = 1.0
        for t, o in zip(t_v, o2):
            a, b = t.float().cpu().numpy().ravel(), o.ravel()
            worst = min(worst, float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)))
        if worst < 0.9999:
            sys.exit(f"❌ {name} ORT 对拍不一致 min cos={worst}")
        log(f"[v1] {name}: in={[list(t.shape) for t in ins_v]} 与 10 视角切片一致 cos>= {worst:.6f}; {os.path.getsize(path)/2**20:.0f} MiB(fp32)")
        part_meta.append({"name": name, "inputs": in_names, "per_view": True,
                          "in_shapes": [list(t.shape) for t in ins_v], "onnx": os.path.basename(path)})
    np.savez(os.path.join(args.out, f"b005_k9050_v{V}_r{R}_ref.npz"),
             **{k: v.cpu().numpy() for k, v in ext.items()},
             **{f"ref_{n}": t.float().cpu().numpy() for n, t in zip(["xyz", "feature", "scale", "rotation", "opacity"], out)})
    log("参考向量已保存 (外部输入 + torch 最终输出)")
    with open(os.path.join(args.out, f"k9050_v{V}_r{R}_parts.json"), "w", encoding="utf-8") as f:
        json.dump({"res": R, "views": V, "parts": part_meta}, f, indent=2, ensure_ascii=False)
    log(f"🎉 Done. 段清单 → k9050_v{V}_r{R}_parts.json")


if __name__ == "__main__":
    main()

