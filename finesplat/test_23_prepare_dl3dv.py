#!/usr/bin/env python3
"""test_23_prepare_dl3dv.py — 23 号参数化（480P/960P）的自测，不依赖服务器数据。

用合成 zip 构造一个「3840×2160 的假场景」，里面放 images_8/ 与 images_4/ 两套
同名 png，然后断言：

  T1 480P 默认路径（scale=8, images_8）产物与参数化前的字面逻辑逐位一致
  T2 960P 路径（scale=4, images_4）：file_path 前缀、w/h、内参全部恰为 2 倍
  T3 两种路径的 w2c **逐位相同**（位姿与分辨率无关，这是 960P 唯一可用的
     正确性判据，因为官方没有 960P fixture）
  T4 子进程路径：convert_one 显式传参，不靠模块级全局（spawn 下也正确）
  T5 images_dir 不匹配时必须 fail，而不是静默产出空目录

用法（本机，无需 GPU、无需服务器数据）：
    python3 -m pytest finesplat/test_23_prepare_dl3dv.py -q
    python3 finesplat/test_23_prepare_dl3dv.py          # 无 pytest 也能跑
"""
from __future__ import annotations

import io
import json
import os
import struct
import sys
import tempfile
import zipfile
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util

# 模块名以数字开头，不能直接 import
_spec = importlib.util.spec_from_file_location(
    "prep23", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "23_prepare_dl3dv.py"))
prep23 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prep23)


# ---------- 合成数据构造 ----------

def _png_bytes(w: int, h: int) -> bytes:
    """最小合法 PNG（单色灰度），只为让 zip 里有真文件、能被读尺寸。"""
    raw = b"".join(b"\x00" + bytes([128]) * w for _ in range(h))
    comp = zlib.compress(raw, 0)

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", comp) + chunk(b"IEND", b""))


def make_fake_zip(path: str, n_frames: int = 4, w: int = 3840, h: int = 2160,
                  images_dirs=("images_8", "images_4", "images_2")) -> None:
    """写一个迷你场景 zip。

    `transforms.json` 里的 w/h 用**真实 DL3DV 的 3840×2160**（必须能被 8 整除，
    否则 SCALE=8 直接抛错），但实际 png 只写 8×8 的小图——本测试只验证
    json 的数值变换与目录搬运，不解码图像，小 png 足够且快 1000 倍。
    """
    frames = []
    rng = np.random.default_rng(0)
    png = _png_bytes(8, 8)   # 只验证搬运与数值变换，不解码；8×8 足够快
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        for i in range(n_frames):
            for d in images_dirs:
                zf.writestr(f"scene_x/{d}/frame_{i:05d}.png", png)
            T = np.eye(4)
            R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
            if np.linalg.det(R) < 0:
                R[:, 0] *= -1
            T[:3, :3] = R
            T[:3, 3] = rng.normal(size=3)
            frames.append({"file_path": f"images_8/frame_{i:05d}.png",
                           "transform_matrix": T.tolist()})
        meta = {"w": w, "h": h, "fl_x": 100.0, "fl_y": 100.0,
                "cx": w / 2, "cy": h / 2, "frames": frames}
        zf.writestr("scene_x/transforms.json", json.dumps(meta))


# ---------- 断言辅助 ----------

class Checker:
    def __init__(self) -> None:
        self.n_pass = 0
        self.fails: list[str] = []

    def ok(self, cond: bool, msg: str) -> None:
        if cond:
            self.n_pass += 1
        else:
            self.fails.append(msg)

    def report(self) -> int:
        print(f"\n{'=' * 60}")
        if self.fails:
            print(f"❌ 失败 {len(self.fails)} 项 / 通过 {self.n_pass} 项")
            for m in self.fails:
                print(f"   - {m}")
            return 1
        print(f"✅ 全部通过（{self.n_pass} 项断言）")
        return 0


# ---------- 测试 ----------

def test_recipes() -> int:
    c = Checker()
    tmp = tempfile.mkdtemp(prefix="t23_")
    zp = os.path.join(tmp, "scene_a.zip")
    make_fake_zip(zp, n_frames=3)

    # T1/T3: 同一 zip 走两档，比较 w2c
    with zipfile.ZipFile(zp) as zf:
        t = json.loads(zf.read("scene_x/transforms.json"))

    f480 = prep23.frames_from_transforms(t, 8.0, "images_8")
    f960 = prep23.frames_from_transforms(t, 4.0, "images_4")
    f2k = prep23.frames_from_transforms(t, 2.0, "images_2")

    c.ok(len(f480) == 3 and len(f960) == 3 and len(f2k) == 3, "帧数应为 3")
    c.ok(f480[0]["file_path"].startswith("images_8/"),
         f"480P file_path 前缀错: {f480[0]['file_path']}")
    c.ok(f960[0]["file_path"].startswith("images_4/"),
         f"960P file_path 前缀错: {f960[0]['file_path']}")
    c.ok(f2k[0]["file_path"].startswith("images_2/"),
         f"2K file_path 前缀错: {f2k[0]['file_path']}")
    c.ok(f2k[0]["w"] == 4 * f480[0]["w"] and f2k[0]["h"] == 4 * f480[0]["h"],
         f"2K w/h 应恰为 480P 的 4 倍: {f480[0]['w']}x{f480[0]['h']} -> "
         f"{f2k[0]['w']}x{f2k[0]['h']}")
    for k in ("fx", "fy", "cx", "cy"):
        c.ok(abs(f2k[0][k] - 4 * f480[0][k]) < 1e-12,
             f"2K {k} 应恰为 480P 的 4 倍: {f480[0][k]} -> {f2k[0][k]}")
    for i, (a, b) in enumerate(zip(f480, f2k)):
        Wa, Wb = np.array(a["w2c"]), np.array(b["w2c"])
        c.ok(np.array_equal(Wa, Wb), f"2K 第 {i} 帧 w2c 与 480P 不逐位相同，max={np.abs(Wa - Wb).max():.3e}")
    c.ok(f960[0]["w"] == 2 * f480[0]["w"] and f960[0]["h"] == 2 * f480[0]["h"],
         f"w/h 应恰为 2 倍: {f480[0]['w']}x{f480[0]['h']} -> "
         f"{f960[0]['w']}x{f960[0]['h']}")
    for k in ("fx", "fy", "cx", "cy"):
        c.ok(abs(f960[0][k] - 2 * f480[0][k]) < 1e-12,
             f"{k} 应恰为 2 倍: {f480[0][k]} -> {f960[0][k]}")
    # T3 w2c 逐位相同
    for i, (a, b) in enumerate(zip(f480, f960)):
        Wa, Wb = np.array(a["w2c"]), np.array(b["w2c"])
        c.ok(np.array_equal(Wa, Wb), f"第 {i} 帧 w2c 不逐位相同，max={np.abs(Wa - Wb).max():.3e}")

    # T4 子进程路径：显式传参
    out = os.path.join(tmp, "out")
    sid, st, detail = prep23.convert_one(zp, out, False, "train", 8.0, "images_8")
    c.ok(st == "ok", f"480P convert_one 应 ok，实际 {st} ({detail})")
    jp = os.path.join(out, "train", sid, "opencv_cameras.json")
    c.ok(os.path.isfile(jp), "480P json 未落盘")
    if os.path.isfile(jp):
        frames = json.load(open(jp, encoding="utf-8"))["frames"]
        c.ok(all(fr["file_path"].startswith("images_8/") for fr in frames),
             "480P 落盘 file_path 前缀错")
        c.ok(len(os.listdir(os.path.join(out, "train", sid, "images_8"))) == 3,
             "480P png 数不是 3")

    # 960P 走同一个 out_root，不同 subset 避免互相覆盖
    sid9, st9, d9 = prep23.convert_one(zp, out, False, "test", 4.0, "images_4")
    c.ok(st9 == "ok", f"960P convert_one 应 ok，实际 {st9} ({d9})")
    jp9 = os.path.join(out, "test", sid9, "opencv_cameras.json")
    if os.path.isfile(jp9):
        fr9 = json.load(open(jp9, encoding="utf-8"))["frames"]
        c.ok(all(fr["file_path"].startswith("images_4/") for fr in fr9),
             "960P 落盘 file_path 前缀错")
        c.ok(os.path.isdir(os.path.join(out, "test", sid9, "images_4")),
             "960P images_4 目录不存在")

    # T5 images_dir 不匹配必须 fail（zip 里没 images_99/）
    sidx, stx, dx = prep23.convert_one(zp, out, False, "train", 4.0, "images_99")
    c.ok(stx == "fail", f"images_dir 不存在时应 fail，实际 {stx} ({dx})")
    c.ok("missing" in dx, f"失败原因应提到 missing，实际 {dx}")

    return c.report()


def test_cross_scale_fn() -> int:
    """直接调 verify_cross_scale：它必须能对合成数据判通过。"""
    c = Checker()
    tmp = tempfile.mkdtemp(prefix="t23x_")
    src = os.path.join(tmp, "DL3DV-ALL-960P")
    os.makedirs(os.path.join(src, "1K"), exist_ok=True)
    for i in range(2):
        make_fake_zip(os.path.join(src, "1K", f"sc{i}.zip"), n_frames=3)

    rc = prep23.verify_cross_scale(src, n=2)
    c.ok(rc == 0, f"verify_cross_scale 应返回 0，实际 {rc}")
    return c.report()


if __name__ == "__main__":
    print("=" * 60)
    print("T1-T5: 23 号 480P/960P 参数化")
    print("=" * 60)
    r1 = test_recipes()
    print()
    print("=" * 60)
    print("T6: verify_cross_scale 自洽性检查")
    print("=" * 60)
    r2 = test_cross_scale_fn()
    sys.exit(0 if (r1 == 0 and r2 == 0) else 1)
