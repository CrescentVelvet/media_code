#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""23c_prepare_dl3dv_dir.py — 已解压 DL3DV 目录 → 2Xplat / FineSplat 训练格式。

## 为什么需要它（2026-12-11）

23 号（`23_prepare_dl3dv.py`）只吃 **zip**：`convert_one()` 第一句就是
`zipfile.ZipFile(zip_path)`。黄区 B200 上的 DL3DV-10K **已经是解压后的目录**
（`transforms.json` + `images_4/`），zip 路径完全不可用。

本文件**复用 23 号的 `frames_from_transforms`**（位姿换基 `inv(A4 @ T @ C_FLIP)`
在 480P 官方 fixture 上逐位对拍过的那一份），只替换两件事：

1. **输入源**：目录遍历，而非 zip 解包。
2. **图像落地**：默认**软链**（23 号是复制 png 字节）。960P 全量约 2.8 TB，
   复制在黄区可能写不下；软链对 2Xplat 透明 —— 官方读的是
   `os.path.join(image_base_dir, frame["file_path"])`（`dynamic_dataset.py:process_frames`
   → `dataset_utils.py:_load_frame_image_and_intrinsics`），不关心是不是链接。

**不复制第二份换基公式**：位姿写错不报错、只会让 PSNR 莫名偏低
（23 号 docstring 第 4 条：C 漏掉 → 每个相机朝向反 180°，前景 z 全负）。
两处实现必然漂移，所以只 import。

## ⚠️ 目录布局未知 —— 先跑 --probe

官方 DL3DV-10K 的布局**至少有两种**写法（均见于公开 loader）：
`<root>/<scene>/transforms.json` 与 `<root>/<res>/<scene>/transforms.json`。
本文件**不猜**：`--probe` 会把实际结构打全，转换前必须先跑一次。

## ⚠️ scale 不猜

23 号默认信 `transforms.json` 的 `w`/`h`（960P 档是 3840×2160 → scale=4.0）。
但 DL3DV-10K 的 `w`/`h` 未必是原始 4K 尺寸。`--scale` **必须显式给**，
缺省直接退出；`--probe` 会打印「`w`/`h` 实测比值」与「images_4 实际像素尺寸」，
两者不一致时本脚本拒绝转换（见 `_check_scale`）。

## 用法

    # 0) 探测（只读，不写任何东西）
    python 23c_prepare_dl3dv_dir.py --src <DL3DV-10K 根> --probe

    # 1) 试转 3 个场景（dry，不写盘）
    python 23c_prepare_dl3dv_dir.py --src <根> --out <out> --scale 4.0 --limit 3 --dry

    # 2) 正式转换（train）
    python 23c_prepare_dl3dv_dir.py --src <根> --out <out> --scale 4.0 \\
        --subset train --scenes-file <官方 train scene_id 清单> --workers 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PREP23 = os.path.join(SCRIPT_DIR, "23_prepare_dl3dv.py")

# 复用 23 号的换基实现；文件名以数字开头，不能用 import 语句。
try:
    import importlib.util as _ilu
    _spec = _ilu.spec_from_file_location("_prep23", PREP23)
    _prep23 = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_prep23)
    frames_from_transforms = _prep23.frames_from_transforms
except Exception as e:  # pragma: no cover
    print(f"❌ 无法加载 {PREP23}: {type(e).__name__}: {e}", file=sys.stderr)
    print("   23 号必须与本文件同目录（它持有位姿换基公式的唯一实现）。", file=sys.stderr)
    raise SystemExit(2)


# --------------------------------------------------------------------------- #
# 场景发现
# --------------------------------------------------------------------------- #

def find_scenes(src: str, max_depth: int = 3) -> list[str]:
    """返回**含 transforms.json 的目录**列表（升序）。

    不假设层级：DL3DV-10K 可能是 `<root>/<scene>/` 或 `<root>/<res>/<scene>/`。
    找到 transforms.json 就认为该目录是一个场景，不再往下递归
    （场景内部不应再嵌套场景）。
    """
    hits: list[str] = []
    root_depth = src.rstrip("/").count("/")
    for dirpath, dirnames, filenames in os.walk(src):
        depth = dirpath.rstrip("/").count("/") - root_depth
        if depth >= max_depth:
            dirnames[:] = []
        if "transforms.json" in filenames:
            hits.append(dirpath)
            dirnames[:] = []          # 场景内不继续找
    return sorted(hits)


def scene_id_of(scene_dir: str) -> str:
    return os.path.basename(scene_dir.rstrip("/"))


# --------------------------------------------------------------------------- #
# 探测（只读）
# --------------------------------------------------------------------------- #

def _peek_json(path: str, n_frames: int = 1) -> None:
    """打印一个 json 的顶层键与前若干 frame 的键/数值样例。"""
    try:
        with open(path, encoding="utf-8") as f:
            j = json.load(f)
    except Exception as e:
        print(f"    ❌ 读不了 {path}: {type(e).__name__}: {e}")
        return
    if not isinstance(j, dict):
        print(f"    ⚠️ 顶层不是 dict，是 {type(j).__name__}；len={len(j) if hasattr(j,'__len__') else '?'}")
        return
    print(f"    顶层键: {sorted(j.keys())}")
    for k in ("w", "h", "fl_x", "fl_y", "cx", "cy", "camera_model",
              "k1", "k2", "p1", "p2", "applied_transform", "scene_name"):
        if k in j:
            v = j[k]
            vs = json.dumps(v) if isinstance(v, (list, dict)) else repr(v)
            print(f"      {k} = {vs[:120]}")
    fr = j.get("frames")
    if isinstance(fr, list):
        print(f"    frames: {len(fr)} 个")
        for i, one in enumerate(fr[:n_frames]):
            if isinstance(one, dict):
                print(f"      frame[{i}] 键: {sorted(one.keys())}")
                for kk, vv in one.items():
                    s = json.dumps(vv) if isinstance(vv, (list, dict)) else repr(vv)
                    print(f"        {kk} = {s[:160]}")
            else:
                print(f"      frame[{i}] 不是 dict: {type(one).__name__}")
    else:
        print(f"    ⚠️ 没有 frames 列表（keys 里没有 'frames'）")


def _image_size(path: str):
    """返回 (w, h)；读不了返回 None。只用 PIL，不引入 cv2。"""
    try:
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    except Exception as e:
        print(f"    ⚠️ 读不了图片 {path}: {type(e).__name__}: {e}")
        return None


def probe(src: str, images_dir: str, limit: int) -> int:
    print(f"🔍 探测 {src}  (images_dir={images_dir})")
    if not os.path.isdir(src):
        print(f"❌ 不是目录: {src}")
        return 1

    print("\n## 1. 顶层条目（前 20）")
    try:
        entries = sorted(os.listdir(src))
    except Exception as e:
        print(f"❌ 列不了目录: {e}")
        return 1
    for name in entries[:20]:
        p = os.path.join(src, name)
        tag = "DIR " if os.path.isdir(p) else "FILE"
        print(f"  {tag} {name}")
    if len(entries) > 20:
        print(f"  ...（共 {len(entries)} 项）")

    print("\n## 2. 找 transforms.json（最多下探 3 层）")
    scenes = find_scenes(src)
    print(f"  含 transforms.json 的目录: {len(scenes)} 个")
    if not scenes:
        print("  ❌ 一个都没找到 —— 布局与预期不符，需要人工确认根目录")
        return 1
    for s in scenes[:5]:
        print(f"    {s}")
    if len(scenes) > 5:
        print(f"    ...（共 {len(scenes)}）")

    sample = scenes[: max(1, limit)]
    print(f"\n## 3. 抽 {len(sample)} 个场景看内部")
    for sd in sample:
        sid = scene_id_of(sd)
        print(f"\n  ── scene_id = {sid}")
        print(f"     目录内容: {sorted(os.listdir(sd))[:20]}")
        print("   transforms.json:")
        _peek_json(os.path.join(sd, "transforms.json"))

        idir = os.path.join(sd, images_dir)
        if not os.path.isdir(idir):
            print(f"   ❌ 没有 {images_dir}/ ；该场景下有: "
                  f"{[d for d in sorted(os.listdir(sd)) if os.path.isdir(os.path.join(sd, d))]}")
        else:
            names = sorted(os.listdir(idir))
            print(f"   {images_dir}/: {len(names)} 个文件，前 3: {names[:3]}")
            pngs = [n for n in names if n.lower().endswith((".png", ".jpg", ".jpeg"))]
            if pngs:
                sz = _image_size(os.path.join(idir, pngs[0]))
                if sz:
                    print(f"   实际图片尺寸: {sz[0]}×{sz[1]}  （{pngs[0]}）")
            else:
                print(f"   ⚠️ {images_dir}/ 里没有 png/jpg")

        for extra in ("nearest_cameras.json", "wan2_caption.json"):
            ep = os.path.join(sd, extra)
            if os.path.isfile(ep):
                print(f"   {extra} 存在（{os.path.getsize(ep)} 字节）:")
                _peek_json(ep)

    print("\n## 4. scale 推断线索（关键，转换前必须对上）")
    sd = sample[0]
    try:
        with open(os.path.join(sd, "transforms.json"), encoding="utf-8") as f:
            t = json.load(f)
    except Exception as e:
        print(f"  ❌ 读不了: {e}")
        return 1
    tw, th = t.get("w"), t.get("h")
    idir = os.path.join(sd, images_dir)
    real = None
    if os.path.isdir(idir):
        pngs = sorted(n for n in os.listdir(idir) if n.lower().endswith((".png", ".jpg")))
        if pngs:
            real = _image_size(os.path.join(idir, pngs[0]))
    print(f"  transforms.json  w={tw} h={th}")
    print(f"  {images_dir} 实测   w={real[0] if real else '?'} h={real[1] if real else '?'}")
    if tw and real and real[0]:
        ratio = tw / real[0]
        print(f"  ⇒ scale = w/实际宽 = {ratio:.6f}"
              f"   {'（整数，可用）' if abs(ratio - round(ratio)) < 1e-6 else '（⚠️ 非整数，不能用）'}")
        if th:
            ry = th / real[1]
            if abs(ry - ratio) > 1e-6:
                print(f"  ⚠️ 纵向比值 {ry:.6f} 与横向 {ratio:.6f} 不一致 —— "
                      f"images_{images_dir} 可能不是等比降采样")
    else:
        print("  ⚠️ 拿不到两边尺寸，无法推断 scale")

    print("\n🎉 PROBE_DONE —— 把上面整段贴回给 AI")
    return 0


# --------------------------------------------------------------------------- #
# 转换
# --------------------------------------------------------------------------- #

def _check_scale(t: dict, scale: float, real_size, images_dir: str) -> None:
    """图片实测尺寸必须等于 transforms.json 的 w/h 除以 scale，否则拒绝转换。"""
    tw, th = t.get("w"), t.get("h")
    if not (tw and th):
        raise ValueError("transforms.json 缺 w/h")
    if tw % scale or th % scale:
        raise ValueError(f"w={tw} h={th} 不能被 scale={scale} 整除")
    ew, eh = int(tw / scale), int(th / scale)
    if real_size and (real_size[0] != ew or real_size[1] != eh):
        raise ValueError(
            f"scale={scale} 推出 {ew}×{eh}，但 {images_dir}/ 实测 {real_size[0]}×{real_size[1]} —— "
            f"scale 给错了（若实测更小，说明 transforms.json 的 w/h 不是原始 4K 尺寸）"
        )


def convert_one(scene_dir: str, out_root: str, subset: str, scale: float,
                images_dir: str, link_mode: str, dry: bool):
    """单场景转换。返回 (scene_id, status, detail)。status: ok/skip/fail。"""
    sid = scene_id_of(scene_dir)
    sdir = os.path.join(out_root, subset, sid)
    jp = os.path.join(sdir, "opencv_cameras.json")
    try:
        with open(os.path.join(scene_dir, "transforms.json"), encoding="utf-8") as f:
            t = json.load(f)
        frames = frames_from_transforms(t, scale, images_dir)
    except Exception as e:
        return sid, "fail", f"transforms: {type(e).__name__}: {e}"

    src_idir = os.path.join(scene_dir, images_dir)
    if not os.path.isdir(src_idir):
        return sid, "fail", f"缺 {images_dir}/"
    have = set(os.listdir(src_idir))
    need = {os.path.basename(fr["file_path"]) for fr in frames}
    missing = sorted(need - have)
    if missing:
        return sid, "fail", f"{len(missing)} 张图不在 {images_dir}/（例 {missing[0]}）"

    try:
        pngs = sorted(n for n in have if n.lower().endswith((".png", ".jpg", ".jpeg")))
        real = _image_size(os.path.join(src_idir, pngs[0])) if pngs else None
        _check_scale(t, scale, real, images_dir)
    except Exception as e:
        return sid, "fail", f"scale: {e}"

    if dry:
        return sid, "ok", f"dry {len(frames)} frames"

    # 断点续跑：json 帧数一致 + 图像目录已就位
    dst_idir = os.path.join(sdir, images_dir)
    if os.path.isfile(jp):
        try:
            with open(jp, encoding="utf-8") as f:
                old = json.load(f)
            if len(old.get("frames", [])) == len(frames) and os.path.isdir(dst_idir):
                if len(os.listdir(dst_idir)) >= len(need):
                    return sid, "skip", f"{len(frames)} frames"
        except Exception:
            pass  # 损坏则重转

    try:
        os.makedirs(sdir, exist_ok=True)
        tmp = jp + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"scene_name": sid, "frames": frames}, f)
        os.replace(tmp, jp)

        if link_mode == "symlink":
            if os.path.islink(dst_idir) or os.path.exists(dst_idir):
                if os.path.islink(dst_idir) and os.path.realpath(dst_idir) == \
                        os.path.realpath(src_idir):
                    return sid, "ok", f"{len(frames)} frames（链接已就位）"
                return sid, "fail", f"{dst_idir} 已存在且不是指向源的链接，请人工处理"
            os.symlink(os.path.abspath(src_idir), dst_idir)
        else:
            os.makedirs(dst_idir, exist_ok=True)
            for n in sorted(need):
                s = os.path.join(src_idir, n)
                d = os.path.join(dst_idir, n)
                if os.path.isfile(d) and os.path.getsize(d) == os.path.getsize(s):
                    continue
                with open(s, "rb") as fi, open(d, "wb") as fo:
                    fo.write(fi.read())
    except Exception as e:
        return sid, "fail", f"write: {type(e).__name__}: {e}"
    return sid, "ok", f"{len(frames)} frames"


def _worker(args):
    return convert_one(*args)


def main() -> int:
    ap = argparse.ArgumentParser(description="已解压 DL3DV 目录 → 训练格式")
    ap.add_argument("--src", required=True, help="DL3DV 根目录（解压后）")
    ap.add_argument("--out", default="", help="输出根；--probe 时可省")
    ap.add_argument("--images-dir", default="images_4")
    ap.add_argument("--scale", type=float, default=None,
                    help="⚠️ 必须显式给（w/h ÷ 实际图片尺寸）；不填直接退出")
    ap.add_argument("--subset", default="train", choices=["train", "test"])
    ap.add_argument("--scenes-file", default="", help="每行一个 scene_id，只转这些")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--link-mode", default="symlink", choices=["symlink", "copy"])
    ap.add_argument("--probe", action="store_true", help="只读探测，不写任何东西")
    ap.add_argument("--probe-n", type=int, default=2, help="--probe 抽几个场景")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()

    if args.probe:
        return probe(args.src, args.images_dir, args.probe_n)

    if args.scale is None:
        print("❌ --scale 必须显式给出（不猜）。先跑 --probe 看「scale 推断线索」一节。",
              file=sys.stderr)
        return 2
    if not args.out:
        print("❌ 转换需要 --out", file=sys.stderr)
        return 2
    if not args.scenes_file:
        print("⚠️ 未给 --scenes-file：将转换磁盘上全部场景，"
              "可能混入官方 test 场景，正式训练前必须核对清单")

    want = None
    if args.scenes_file:
        with open(args.scenes_file, encoding="utf-8") as f:
            want = {ln.strip() for ln in f if ln.strip()}
        print(f"📋 scenes-file: {len(want)} 个 id")

    scenes = find_scenes(args.src)
    if want is not None:
        scenes = [s for s in scenes if scene_id_of(s) in want]
    if args.limit:
        scenes = scenes[: args.limit]
    print(f"🚀 待转 {len(scenes)} 个场景 → {args.out}/{args.subset}/  "
          f"scale={args.scale} images_dir={args.images_dir} "
          f"link={args.link_mode} workers={args.workers}"
          f"{'  [DRY]' if args.dry else ''}")
    if not scenes:
        print("❌ 没有匹配场景（scenes-file 的 id 与磁盘目录名对不上？）")
        return 1

    os.makedirs(os.path.join(args.out, args.subset), exist_ok=True)
    ok_ids, fails = [], []
    n_ok = n_skip = 0
    jobs = [(s, args.out, args.subset, args.scale, args.images_dir,
             args.link_mode, args.dry) for s in scenes]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_worker, j) for j in jobs]
        done = 0
        for fu in as_completed(futs):
            done += 1
            try:
                sid, st, detail = fu.result()
            except Exception as e:
                sid, st, detail = "?", "fail", f"{type(e).__name__}: {e}"
            if st == "ok":
                n_ok += 1
                ok_ids.append(sid)
            elif st == "skip":
                n_skip += 1
                ok_ids.append(sid)
            else:
                fails.append((sid, detail))
            if done % 50 == 0 or done == len(jobs):
                print(f"  [{done}/{len(jobs)}] ok={n_ok} skip={n_skip} fail={len(fails)}",
                      flush=True)

    if not args.dry and ok_ids:
        # 清单写「相机 json 的绝对路径」，与 2Xplat 官方 dl3dv_train.txt 同格式
        # （dynamic_dataset.py:_load_scene_paths 逐行读，绝对路径原样用）
        lst = os.path.join(args.out, f"dl3dv_{args.subset}.txt")
        with open(lst, "w", encoding="utf-8", newline="\n") as f:
            for sid in sorted(ok_ids):
                f.write(os.path.join(args.out, args.subset, sid, "opencv_cameras.json") + "\n")
        print(f"✅ 清单 {lst}（{len(ok_ids)} 行，绝对路径）")
    if fails:
        print(f"⚠️ 失败 {len(fails)}（不阻塞；前 10）：")
        for sid, d in fails[:10]:
            print(f"   {sid[:24]}… {d}")
    print("🎉 DONE")
    return 0 if len(fails) < len(jobs) else 1


if __name__ == "__main__":
    sys.exit(main())
