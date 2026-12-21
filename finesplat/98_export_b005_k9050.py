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


def l2_normalize(x, dim):
    # NPU 没有 Rsqrt/Reciprocal(fp32)：用 x / sqrt(Σx²)
    return x / ((x * x).sum(dim=dim, keepdim=True).clamp_min(1e-12)).sqrt()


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
    x = ((px - fxfycxcy[:, 2:3, None, None]) / fxfycxcy[:, 0:1, None, None]).reshape(V, 1, h * w)
    y = ((py - fxfycxcy[:, 3:4, None, None]) / fxfycxcy[:, 1:2, None, None]).reshape(V, 1, h * w)
    ray_d = torch.cat([x, y, torch.ones_like(x)], dim=1)                        # [v,3,h*w]
    ray_d = torch.bmm(c2w[:, :3, :3], ray_d)
    ray_d = l2_normalize(ray_d, dim=1).reshape(V, 3, h, w)
    ray_o = c2w[:, :3, 3:4].repeat(1, 1, h * w).reshape(V, 3, h, w)  # Tile 代替 Expand（NPU 无 BroadcastTo）
    oxd = torch.cross(ray_o, ray_d, dim=1)
    return torch.cat([ray_o, ray_d, oxd, image * 2.0 - 1.0], dim=1)


def tiled_projmat(feats, matrix):
    """PRoPE 逐相机投影（替代 6 维 einsum "bcij,bncpkj->bncpki"）。
    feats [B,H,L,F]，matrix [B,C,4,4]，L = C·P：out[...,k,i] = Σ_j matrix[i,j]·feats[...,k,j]。"""
    B, H, L, Fdim = feats.shape
    C = matrix.shape[1]
    m = matrix.reshape(B, C, 1, 16).repeat(1, 1, L // C, 1).reshape(B, L, 4, 4)  # Tile 代替 Expand
    f = feats.permute(0, 2, 1, 3).reshape(B, L, H * (Fdim // 4), 4)
    out = torch.matmul(f, m.transpose(-1, -2))   # [B,L,H·F/4,4]
    return out.reshape(B, L, H, Fdim).permute(0, 2, 1, 3)


def block_diag(feats, funcs):
    """按最后一维分块依次施加函数再拼回（与官方 _apply_block_diagonal 相同语义，4 维安全）。"""
    parts = torch.split(feats, [s for _, s in funcs], dim=-1)
    return torch.cat([f(p) for (f, _), p in zip(funcs, parts)], dim=-1)


class K9050Prope(nn.Module):
    """PRoPE 注意力的 ≤4 维实现，系数来自官方 PropeDotProductAttention 缓冲区。"""

    def __init__(self, attn):
        super().__init__()
        self.attn = attn

    def _rope_fns(self, coeffs, inverse=False):
        from src.model.prope_custom import _rope_apply_coeffs
        cos, sin = coeffs

        def f(t):
            return _rope_apply_coeffs(t, (cos, sin), inverse=inverse)
        return f

    def forward(self, q, k, v, viewmats=None, Ks=None, **kw):
        attn = self.attn
        hd = attn.head_dim
        B, _, L, _ = q.shape
        if viewmats is None:
            cx = (attn.coeffs_x_single_0, attn.coeffs_x_single_1)
            cy = (attn.coeffs_y_single_0, attn.coeffs_y_single_1)
            rope = [(self._rope_fns(cx), hd // 2), (self._rope_fns(cy), hd // 2)]
            return F.scaled_dot_product_attention(block_diag(q, rope), block_diag(k, rope), v)

        # Ks_norm：内参归一到 [-0.5,0.5] 像平面
        K = build_K(Ks[..., 0, 0] / attn.image_width, Ks[..., 1, 1] / attn.image_height,
                    Ks[..., 0, 2] / attn.image_width - 0.5, Ks[..., 1, 2] / attn.image_height - 0.5)
        P = torch.matmul(lift_K(K), viewmats)
        P_inv = torch.matmul(invert_SE3(viewmats), lift_K(invert_K(K)))
        P_T = P.transpose(-1, -2)

        def rep(c, n):  # 系数按每相机一份，重复到整段序列
            return tuple(t.repeat(1, 1, n, 1) if t.shape[2] != L else t for t in c)

        cx = rep((attn.coeffs_x_0, attn.coeffs_x_1), L // attn.coeffs_x_0.shape[2])
        cy = rep((attn.coeffs_y_0, attn.coeffs_y_1), L // attn.coeffs_y_0.shape[2])
        tq = [(lambda t: tiled_projmat(t, P_T), hd // 2), (self._rope_fns(cx), hd // 4), (self._rope_fns(cy), hd // 4)]
        tkv = [(lambda t: tiled_projmat(t, P_inv), hd // 2), (self._rope_fns(cx), hd // 4), (self._rope_fns(cy), hd // 4)]
        to = [(lambda t: tiled_projmat(t, P), hd // 2), (self._rope_fns(cx, True), hd // 4), (self._rope_fns(cy, True), hd // 4)]
        out = F.scaled_dot_product_attention(block_diag(q, tq), block_diag(k, tkv), block_diag(v, tkv))
        return block_diag(out, to)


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
            o = F.scaled_dot_product_attention(q, k, v)
        elif prope:
            fn = info["attn2"] if stage == 2 else info["attn3"]
            o = fn(q, k, v, viewmats=info["w2c"], Ks=info["Ks"])
        else:
            fn = info["attn2"] if stage == 2 else info["attn3"]
            o = fn(q, k, v, viewmats=None, Ks=None)
        o = o.transpose(1, 2).reshape(B, L, nh * a.head_dim)
        return a.c_proj(o)

    def block(self, blk, x, stage, prope, info):
        x = x + self.attn(blk, blk.ln1(x), stage, prope, info)
        x = x + blk.mlp(blk.ln2(x))
        return x

    def forward(self, image, fxfycxcy, c2w):
        ae, m = self.ae, self.m
        V, H, W = self.views, self.h, self.w  # 全部用构造时的静态值，不让导出器从 Shape 推
        p, nr, g = self.patch, self.nreg, self.gsize
        h1, w1 = H // p, W // p
        raymap = plucker_raymap(image, fxfycxcy, c2w, self.pix_x, self.pix_y, self.views)  # [V,12,H,W]
        Ks = build_K(fxfycxcy[:, 0], fxfycxcy[:, 1], fxfycxcy[:, 2], fxfycxcy[:, 3])  # [V,3,3]
        i_w2c = invert_SE3(c2w[None])[0]                                           # [V,4,4]

        # ---- tokenizer：等价卷积 + LayerNorm（通道放最后一维）----
        x = F.conv2d(raymap, self.tok_w, stride=p)                                # [V,d1,h1,w1]
        x = m.image_tokenizer[2](x.permute(0, 2, 3, 1)).reshape(V, h1 * w1, m.dim1)
        reg = m.register_token_init.reshape(nr, m.dim1)[None].expand(V, nr, m.dim1)
        x = torch.cat([reg, x], dim=1)                                             # [V,nr+L1,d1]
        for blk in m.stage1:
            x = self.block(blk, x, 1, False, None)
        s1 = x[:, nr:]                                                             # [V,L1,d1]
        r = m.resize_block1(x[:, :nr])                                             # [V,nr,d2]
        L2 = (h1 // 2) * (w1 // 2)
        itok = m.merge_block1(s1.permute(0, 2, 1).reshape(V, m.dim1, h1, w1))      # [V,d2,h1/2,w1/2]
        itok = itok.reshape(V, m.dim2, L2).permute(0, 2, 1)
        x = torch.cat([r, itok], dim=1)                                            # [V,nr+L2,d2]
        gN = V // g
        x = x.reshape(gN, g, -1, m.dim2).reshape(gN * g, -1, m.dim2)              # 不改变顺序，只是分组视图
        info2 = {"num_input_views": V, "attn2": self.p2,
                 "w2c": i_w2c.reshape(gN, g, 4, 4), "Ks": Ks.reshape(gN, g, 3, 3)}
        for i, blk in enumerate(m.stage2):
            prope = (i % 2 == 1)
            if prope:
                xg = x.reshape(gN, g, -1, m.dim2).reshape(gN, g * x.shape[1], m.dim2)
                xg = self.block(blk, xg, 2, True, info2)
                x = xg.reshape(gN, g, -1, m.dim2).reshape(gN * g, -1, m.dim2)
            else:
                x = self.block(blk, x, 2, False, info2)
        s2 = x[:, nr:]                                                             # [V,L2,d2]
        r = m.resize_block2(x[:, :nr])                                             # [V,nr,d3]
        h2, w2 = h1 // 2, w1 // 2
        itok = m.merge_block2(s2.permute(0, 2, 1).reshape(V, m.dim2, h2, w2))
        itok = itok.reshape(V, m.dim3, h2 // 2 * (w2 // 2)).permute(0, 2, 1)
        x = torch.cat([r, itok], dim=1)                                            # [V,nr+L3,d3]
        info3 = {"num_input_views": V, "attn3": self.p3, "w2c": i_w2c[None], "Ks": Ks[None]}
        for i, blk in enumerate(m.stage3):
            prope = (i % 2 == 1)
            if prope:
                x = self.block(blk, x.reshape(1, V * x.shape[1], m.dim3), 3, True, info3).reshape(V, -1, m.dim3)
            else:
                x = self.block(blk, x, 3, False, info3)
        s3 = x[:, nr:]                                                             # [V,L3,d3]

        out = m.dpt_head([s1, s2, s3], [H, W], p)                                  # [V,L1,d3]
        g_out = m.gaussian_decoder(out)                                            # [V,L1,16*23]
        gs = ae.gaussian_side
        ph, pw, d = gs, gs, g_out.shape[-1] // (gs * gs)
        # "b (v hh ww) (ph pw d) -> b (v hh ph ww pw) d" 的 ≤4 维等价重排
        g_out = g_out.reshape(V * h1, w1, ph, pw * d).transpose(1, 2).reshape(V * h1 * ph, w1, pw * d)
        g_out = g_out.reshape(V, h1 * ph * w1 * pw, d)                            # [V,N,d]
        depth, off, feat, scale, rot, opa = torch.split(
            g_out, [1, 2, ae.color_dim, 3, 4, ae.opacity_dim], dim=-1)
        # 深度 + 偏移 → 世界坐标（复刻 _compute_offset_rays，b=1）
        gh, gw = H // ae.gaussian_stride, W // ae.gaussian_stride
        off_px = (0.5 * ae.gaussian_stride * tanh_(off)).reshape(V, gh * gw, 2)
        ix = self.gix.reshape(V, gh * gw)
        iy = self.giy.reshape(V, gh * gw)
        rx = ((ix + off_px[..., 0] - fxfycxcy[:, 2:3]) / fxfycxcy[:, 0:1])[..., None]
        ry = ((iy + off_px[..., 1] - fxfycxcy[:, 3:4]) / fxfycxcy[:, 1:2])[..., None]
        ray_d = torch.cat([rx, ry, torch.ones_like(rx)], dim=-1)                  # [V,N,3]
        ray_d = l2_normalize(torch.bmm(c2w[:, :3, :3], ray_d.transpose(1, 2)).transpose(1, 2), dim=-1)
        ray_o = c2w[:, None, :3, 3].repeat(1, gh * gw, 1)
        scale = (scale + ae.scale_bias).clamp_max(ae.scale_max)
        opa = opa + torch.tensor([ae.opacity_bias], device=x.device, dtype=x.dtype)
        xyz = depth.sigmoid() * ae.max_dist * ray_d + ray_o
        feat = feat.reshape(V, gh * gw, 3, -1).permute(0, 1, 3, 2)                 # "b n (c d) -> b n d c", c=3
        opa = opa.reshape(V, gh * gw, 1, 1)
        return xyz, feat, scale, rot, opa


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
    if worst < 0.9999:
        sys.exit(f"❌ 与原始前向不一致 min cos={worst}")
    log("✅ 与原始 PyTorch 前向对拍通过")

    onnx_path = os.path.join(args.out, f"b005_k9050_v{V}_r{R}.onnx")
    log(f"导出 ONNX → {onnx_path}")
    t0 = time.time()
    torch.onnx.export(wrap, (image[0], fxfycxcy[0], c2w[0]), onnx_path,
                      input_names=["image", "fxfycxcy", "c2w"],
                      output_names=["xyz", "feature", "scale", "rotation", "opacity"],
                      opset_version=args.opset, dynamo=False, do_constant_folding=True)
    log(f"ONNX 导出完成 {time.time()-t0:.1f}s, {os.path.getsize(onnx_path)/2**20:.1f} MiB")

    # ---- 后处理：折叠 Shape/Where/ConstantOfShape 等常量子图 → 改写 DPT 残留的 Einsum → ORT 复核 ----
    import onnx
    from onnx import shape_inference
    sys.path.insert(0, os.environ.get("LOOPGS_TOOLCHAIN", "/mnt/d/dataset/测试数据/前馈重建训练结果/LoopGS-BA-ondevice-harmonyos/tools/omc_toolchain"))
    import k9050_legalize as L  # noqa: E402
    m97 = _load("97_legalize_b005_onnx")
    om = onnx.load(onnx_path)
    n_before = len(om.graph.node)
    folded, _ = L.smart_fold_constants(om, tmp_dir=args.out)
    pruned, _ = L.prune_dead(om)
    n_tile = expand_to_tile(om)
    st = m97.rewrite(om.graph)
    n_rec = rewrite_reciprocal(om.graph)
    om = shape_inference.infer_shapes(om, check_type=False, strict_mode=False)
    onnx.save(om, onnx_path)
    log(f"后处理: 折叠 {folded} 个常量节点, 剪枝 {pruned}, Expand→Tile {n_tile}, Einsum→{dict(st)}, Reciprocal→Div {n_rec}; 节点 {n_before} → {len(om.graph.node)}")
    import onnxruntime as ort
    feeds = {"image": image[0].cpu().numpy(), "fxfycxcy": fxfycxcy[0].cpu().numpy(), "c2w": c2w[0].cpu().numpy()}
    o2 = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"]).run(None, feeds)
    worst = 1.0
    for n, t, o in zip(["xyz", "feature", "scale", "rotation", "opacity"], out, o2):
        a, b = t.float().cpu().numpy().ravel(), o.ravel()
        cos = float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        worst = min(worst, cos)
        log(f"  ORT vs torch {n}: cos={cos:.7f} mae={np.abs(a - b).mean():.3e}")
    if worst < 0.9999:
        sys.exit(f"❌ ORT 对拍不一致 min cos={worst}")
    log("✅ 后处理 ONNX 的 ORT 对拍通过")
    # 留一份测试向量：上机后用同一组输入跑 .omc，与 torch 参考输出比对
    np.savez(os.path.join(args.out, f"b005_k9050_v{V}_r{R}_ref.npz"),
             **feeds, **{f"ref_{n}": t.float().cpu().numpy() for n, t in zip(
                 ["xyz", "feature", "scale", "rotation", "opacity"], out)})
    log("参考向量已保存 (输入 + torch 输出)")

    # 统计最大维数，确认 ≤4
    om = shape_inference.infer_shapes(onnx.load(onnx_path), check_type=False, strict_mode=False)
    ranks = {}
    for vi in list(om.graph.value_info) + list(om.graph.input) + list(om.graph.output):
        ranks[vi.name] = len(vi.type.tensor_type.shape.dim)
    for init in om.graph.initializer:
        ranks[init.name] = len(init.dims)
    mx = max(ranks.values())
    over = sorted(k for k, r in ranks.items() if r > 4)
    log(f"张量最大维数 = {mx}; >4 维的张量 {len(over)} 个" + (f"，例: {over[:8]}" if over else ""))
    ops = {}
    for n in om.graph.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    log(f"算子统计: {dict(sorted(ops.items(), key=lambda kv: -kv[1]))}")
    with open(os.path.join(args.out, f"k9050_v{V}_r{R}_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"res": R, "views": V, "max_rank": mx, "ops": ops, "onnx": os.path.basename(onnx_path)}, f, indent=2)


if __name__ == "__main__":
    main()
