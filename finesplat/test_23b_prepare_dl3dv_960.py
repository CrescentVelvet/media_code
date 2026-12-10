#!/usr/bin/env python3
"""test_23b_prepare_dl3dv_960.py — 960P 薄壳的端到端自测（合成数据，十几秒）。

验证 23b 相对 23 号新增的三件事是否真的生效：

  T1 `--subset` 必填：不传必须非零退出并给出原因
  T2 train / test 分开落盘到各自子目录，且 file_path 前缀是 `images_4/`
  T3 清单核对：缺口能被检出（scenes-file 里有、磁盘没有 → 报 MISSING）
  T4 train/test 交集检测：故意让两份清单重叠 1 个场景 → 必须报错
  T5 `_manifest_<subset>.json` 真的写出来且字段齐全

用法：
    python3 finesplat/test_23b_prepare_dl3dv_960.py
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import zipfile
import zlib

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SHELL = os.path.join(SCRIPT_DIR, "23b_prepare_dl3dv_960.py")


def _png() -> bytes:
    raw = b"".join(b"\x00" + bytes([128]) * 8 for _ in range(8))
    comp = zlib.compress(raw, 0)

    def ch(tag, data):
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    return (b"\x89PNG\r\n\x1a\n"
            + ch(b"IHDR", struct.pack(">IIBBBBB", 8, 8, 8, 0, 0, 0, 0))
            + ch(b"IDAT", comp) + ch(b"IEND", b""))


def build_fixture(tmp: str, ids: list[str]) -> tuple[str, str, str, str]:
    src = os.path.join(tmp, "DL3DV-ALL-960P")
    os.makedirs(os.path.join(src, "1K"), exist_ok=True)
    rng = np.random.default_rng(7)
    png = _png()
    for sid in ids:
        frames = []
        with zipfile.ZipFile(os.path.join(src, "1K", sid + ".zip"), "w",
                             zipfile.ZIP_STORED) as zf:
            for i in range(3):
                zf.writestr(f"{sid}/images_4/frame_{i:05d}.png", png)
                T = np.eye(4)
                T[:3, :3] = np.linalg.qr(rng.normal(size=(3, 3)))[0]
                T[:3, 3] = rng.normal(size=3)
                frames.append({"file_path": f"images_4/frame_{i:05d}.png",
                               "transform_matrix": T.tolist()})
            zf.writestr(f"{sid}/transforms.json", json.dumps(
                {"w": 3840, "h": 2160, "fl_x": 100.0, "fl_y": 100.0,
                 "cx": 1920, "cy": 1080, "frames": frames}))
    tr = os.path.join(tmp, "train.txt")
    te = os.path.join(tmp, "test.txt")
    open(tr, "w", encoding="utf-8").write("\n".join(ids[:4]) + "\n")
    # 故意与 train 重叠 1 个（ids[3]），用来验 T4
    open(te, "w", encoding="utf-8").write("\n".join(ids[3:]) + "\n")
    out = os.path.join(tmp, "dl3dv_960_fs")
    return src, tr, te, out


class Checker:
    def __init__(self):
        self.n = 0
        self.bad: list[str] = []

    def ok(self, cond, msg):
        if cond:
            self.n += 1
        else:
            self.bad.append(msg)

    def report(self) -> int:
        print()
        if self.bad:
            print(f"❌ 失败 {len(self.bad)} / 通过 {self.n}")
            for m in self.bad:
                print("   -", m)
            return 1
        print(f"✅ 全部通过（{self.n} 项）")
        return 0


def main() -> int:
    c = Checker()
    tmp = tempfile.mkdtemp(prefix="t23b_")
    ids = [f"scene{i:02d}" for i in range(6)]
    src, tr, te, out = build_fixture(tmp, ids)

    # ---- T1：不传 --subset 必须失败
    r = subprocess.run([sys.executable, SHELL, "--src", src, "--out", out],
                       capture_output=True, text=True)
    c.ok(r.returncode != 0, f"T1 不传 --subset 应非零退出，实际 {r.returncode}")
    c.ok("--subset" in (r.stdout + r.stderr), "T1 报错应提到 --subset")

    # ---- T2/T3/T5：train 全跑（清单 4 个都在）
    r = subprocess.run([sys.executable, SHELL, "--subset", "train",
                        "--src", src, "--out", out,
                        "--scenes-file", tr, "--workers", "2"],
                       capture_output=True, text=True)
    c.ok(r.returncode == 0, f"T2 train 退回码 {r.returncode}\n{r.stderr[-500:]}")
    tdir = os.path.join(out, "train")
    got = sorted(os.listdir(tdir)) if os.path.isdir(tdir) else []
    c.ok(got == ids[:4], f"T2 train 场景应 {ids[:4]}，实际 {got}")
    jp = os.path.join(tdir, ids[0], "opencv_cameras.json")
    if os.path.isfile(jp):
        fr = json.load(open(jp, encoding="utf-8"))["frames"]
        c.ok(all(f["file_path"].startswith("images_4/") for f in fr),
             "T2 960P file_path 前缀不是 images_4/")
        c.ok(fr[0]["w"] == 960 and fr[0]["h"] == 540,
             f"T2 960P w/h 应为 960×540，实际 {fr[0]['w']}×{fr[0]['h']}")
    else:
        c.ok(False, "T2 json 未落盘")
    c.ok(os.path.isdir(os.path.join(tdir, ids[0], "images_4")),
         "T2 images_4 目录不存在")

    man = os.path.join(out, "_manifest_train.json")
    c.ok(os.path.isfile(man), "T5 _manifest_train.json 未写")
    if os.path.isfile(man):
        m = json.load(open(man, encoding="utf-8"))
        for k in ("subset", "n_have", "n_want", "n_gap", "images_dir", "scale"):
            c.ok(k in m, f"T5 manifest 缺字段 {k}")
        c.ok(m.get("n_gap") == 0, f"T5 train 缺口应为 0，实际 {m.get('n_gap')}")
        c.ok(m.get("images_dir") == "images_4", "T5 manifest images_dir 错")

    # ---- T3：缺口能被检出（test 清单有 3 个，只转 1 个 → 应报缺口并退非零）
    te_part = os.path.join(tmp, "test_part.txt")
    open(te_part, "w", encoding="utf-8").write("\n".join(ids[4:]) + "\n")
    r = subprocess.run([sys.executable, SHELL, "--subset", "test",
                        "--src", src, "--out", out,
                        "--scenes-file", te_part, "--workers", "2",
                        "--limit", "1"],
                       capture_output=True, text=True)
    c.ok("MISSING" in r.stdout, f"T3 应报 MISSING，stdout:\n{r.stdout[-600:]}")
    c.ok(r.returncode != 0, f"T3 有缺口应非零退出，实际 {r.returncode}")

    # ---- T4：train/test 交集（ids[3] 同时在两份清单）
    r = subprocess.run([sys.executable, SHELL, "--subset", "test",
                        "--src", src, "--out", out,
                        "--scenes-file", te, "--workers", "2"],
                       capture_output=True, text=True)
    c.ok("交集" in r.stdout, f"T4 应报 train/test 交集，stdout:\n{r.stdout[-600:]}")

    return c.report()


if __name__ == "__main__":
    sys.exit(main())
