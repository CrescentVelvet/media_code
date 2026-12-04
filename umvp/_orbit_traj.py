#!/usr/bin/env python3
"""共享的相机轨迹工具：给 PLY 类与神经网络类（MVP / UMVP）渲染器复用。

抽出来的唯一理由：轨迹数学必须**逐字节一致**，否则四个方法的视频轨迹不可比。
差异只在「世界坐标从哪来」——PLY 类是场景尺度，MVP/UMVP 是网络归一化尺度
（`normalize_c2w` 之后，平移量级 O(1)）。轨迹构造本身完全同一套代码。
"""
from __future__ import annotations

import math

import numpy as np


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    m00, m01, m02 = R[0]
    m10, m11, m12 = R[1]
    m20, m21, m22 = R[2]
    tr = m00 + m11 + m22
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s]
    elif m00 > m11 and m00 > m22:
        s = math.sqrt(1.0 + m00 - m11 - m22) * 2
        q = [(m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s]
    elif m11 > m22:
        s = math.sqrt(1.0 + m11 - m00 - m22) * 2
        q = [(m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s]
    else:
        s = math.sqrt(1.0 + m22 - m00 - m11) * 2
        q = [(m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s]
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q)


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    d = float(np.dot(q0, q1))
    if d < 0:  # 同一旋转两个符号，走短弧
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + t * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = math.acos(max(-1.0, min(1.0, d)))
    s = math.sin(theta)
    return (math.sin((1 - t) * theta) * q0 + math.sin(t * theta) * q1) / s


def catmull_rom(p0, p1, p2, p3, t: float) -> np.ndarray:
    t2, t3 = t * t, t * t * t
    return 0.5 * ((2 * p1) + (-p0 + p2) * t
                  + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2
                  + (-p0 + 3 * p1 - 3 * p2 + p3) * t3)


def order_cameras(c2ws: np.ndarray, mode: str = "pca"):
    """按位置主成分轴排序相机，得到不自交的链。

    为什么不用方位角排序：海思这批 case 是**小基线平移**（相机中心散布约 2m、
    全部大致朝同一方向），不是绕物体的环绕拍摄。case10 实测 10 个相机的朝向
    只差 ±20°，用方位角排序会把链排成来回穿越主体。
    """
    C = c2ws[:, :3, 3]
    if mode == "time":
        return np.arange(len(C)), np.array([0.0, 0.0, 1.0])
    ctr = C.mean(0)
    rel = C - ctr
    _, _, vt = np.linalg.svd(rel, full_matrices=False)
    axis = vt[0]
    proj = rel @ axis
    if proj.std() < 1e-9:
        return np.arange(len(C)), axis
    return np.argsort(proj), axis


def build_path(c2ws: np.ndarray, order: np.ndarray, frames_per_seg: int,
               pingpong: bool, target_fwd=None):
    """沿排序链做 Catmull-Rom + SLERP，返回每帧 (center, R, 段号, 进度)。

    target_fwd 非 None 时（神经网络方法用），朝向不取 SLERP 而是每帧重新
    look-at 公共注视点——因为 MVP/UMVP 的高斯是从输入视角的像素发射生成的，
    沿着输入相机链走时朝向若也跟着 SLERP，视锥会扫到那些没被任何输入视角
    覆盖的方向；固定注视点更贴近这批数据「相机平移到不同位置看同一主体」的实际情况。
    """
    Cs = c2ws[order][:, :3, 3].astype(np.float64)
    Rs = c2ws[order][:, :3, :3].astype(np.float64)
    n = len(Cs)
    quats = [rotmat_to_quat(Rs[i]) for i in range(n)]
    for i in range(1, n):
        if np.dot(quats[i], quats[i - 1]) < 0:
            quats[i] = -quats[i]

    out = []
    for i in range(n - 1):
        p0 = Cs[max(i - 1, 0)]
        p1, p2 = Cs[i], Cs[i + 1]
        p3 = Cs[min(i + 2, n - 1)]
        for k in range(frames_per_seg):
            t = k / frames_per_seg
            u = t * t * (3 - 2 * t)  # smoothstep：段两端速度为 0
            C = catmull_rom(p0, p1, p2, p3, u)
            if target_fwd is not None:
                R = look_at_R(C, target_fwd, Rs[i, :, 1])
            else:
                R = quat_to_rotmat(slerp(quats[i], quats[i + 1], u))
            out.append((C, R, i, u))
    C, R = Cs[-1], Rs[-1]
    if target_fwd is not None:
        R = look_at_R(C, target_fwd, Rs[-1, :, 1])
    out.append((C, R, n - 2, 1.0))
    if pingpong:
        out = out + out[-2:0:-1]
    return out


def look_at_R(eye: np.ndarray, target: np.ndarray, up_hint: np.ndarray) -> np.ndarray:
    """OpenCV 相机朝向：+z 指向 target，+y 朝上。"""
    z = target - eye
    z = z / (np.linalg.norm(z) + 1e-12)
    up = up_hint - z * (up_hint @ z)
    if np.linalg.norm(up) < 1e-6:
        up = np.array([0.0, 1.0, 0.0]) - z * z[1]
    up /= np.linalg.norm(up) + 1e-12
    x = np.cross(up, z)  # OpenCV: x = up × z
    x /= np.linalg.norm(x) + 1e-12
    y = np.cross(z, x)
    return np.stack([x, y, z], 1)
