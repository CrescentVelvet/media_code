#!/usr/bin/env python3
"""23_prepare_dl3dv.py — DL3DV-ALL 原始 zip → FineSplat 官方训练格式（480P / 960P 两档）。

**默认 480P（SCALE=8.0、images_8），行为与旧版逐位一致。**
960P 用 `--scale 4.0 --images-dir images_4`，或直接用薄壳 `23b_prepare_dl3dv_960.py`。

为什么参数化而不是另写一份 23b：转换逻辑 380 行，双份必然漂移；
而 960P 与 480P 的差异只有两件事——**降采样倍率**（3840/8=480 vs 3840/4=960）
与 **zip 内目录名**（`images_8` vs `images_4`）。位姿换基 `inv(A4 @ T @ C_FLIP)`
完全不变（只看 transform_matrix，与分辨率无关）。

历史转换仅覆盖 1K/4K/8K 三卷（3037 zip / 官方 train 交集 2916），不是官方全量。
默认保留该子集以免旧命令意外扩大任务；全量必须显式 --volumes 1K,2K,...,11K
并用 --scenes-file 指向官方 train_scenes.txt，避免混入 test。详见 STAGE1_REPRO_AUDIT.md。
数据契约已用官方处理包 `HwasikJeong/FineSplat_Datasets` 的 dl3dv_480 逐项对拍
（fixture：finesplat/fixtures/opencv_cameras_e883bd3e_official.json，场景 e883bd3e…）：

  1) 图像      —— 原样复制 zip 内 images_8/*.png 字节（与官方处理包逐字节 md5 一致，
                   480×270；官方未做去畸变，k1..p2 直接丢弃）。
  2) 帧序      —— 官方 frames 顺序 == transforms.json 的 frames 顺序（已验 True），
                   file_path 写成 "images_8/<basename>"。
  3) 内参      —— fx=fl_x/8, fy=fl_y/8, cx=cx/8, cy=cy/8, w/8, h/8
                   （1645.1792170207407/8=205.64740212759258 与官方分毫不差）。
  4) 位姿      —— w2c = inv(A4 @ transform_matrix @ C)，
                   A4 = [[0,1,0],[1,0,0],[0,0,-1]] 扩 4×4（transforms.json 顶层
                   applied_transform 即此 3×3），C = diag(1,-1,-1)。
                   6 帧 × 全组合枚举，仅此式旋转+平移误差同时为 0。
                   两个因子分工不同（24_audit_dl3dv_pose.py 实测 2026-12-03）：
                   A4 是世界侧左乘，被训练侧 _normalize_poses_to_input_frame
                   完全吸收（写错不影响渲染）；C 是相机侧右乘，归一化吸收不掉，
                   漏掉会让每个相机朝向反 180°（前景 z 全负）→ 图像模糊/重影
                   但不报错。改动此式后必须重跑 24 号的 P2 逐位对拍。
  5) json 结构 —— {"scene_name": <id>, "frames": [{"file_path","w2c","h","w",
                   "fx","fy","cx","cy"}, ...]}，键序与官方一致，4×4 嵌套 list。

**960P 档（2026-12-10 新增）的实测依据**：`DL3DV-ALL-960P` 共 11 卷 10,581 zip，
zip 内图像在 `images_4/`（不是 `images_8/`），实测 960×540；`transforms.json`
仍写 `w=3840 h=2160`，故 `SCALE=4.0`。10,347 个 id 与官方 train 清单重合。
⚠️ 960P **没有**对应的官方对拍 fixture（`opencv_cameras_e883bd3e_official.json`
是 480P 口径），所以 `--verify` 对 960P 只做**自洽性**检查（见下）。

输出布局（= 官方 stage2.yaml data.root 直接可用）：
  <out_root>/<subset>/<scene_id>/opencv_cameras.json
  <out_root>/<subset>/<scene_id>/<images_dir>/frame_XXXXX.png
  <out_root>/train_scenes.txt        （转换成功的 id，一行一个）

用法（服务器，~/code/media_code/finesplat 下）：
  python 23_prepare_dl3dv.py --verify                     # 先跑 fixture 对拍自测（480P）
  python 23_prepare_dl3dv.py --src /data/sata/00950754/dl3dv/DL3DV-ALL-480P \
      --out /data/sata/00950754/dl3dv/dl3dv_480_fs \
      --scenes-file /tmp/train_scenes.txt --workers 16 [--limit N]
  # 960P（train + test 两套都要转）
  python 23_prepare_dl3dv.py --960 --subset train \
      --scenes-file /tmp/dl3dv_train_ids.txt --volumes 1K,2K,...,11K
  python 23_prepare_dl3dv.py --960 --subset test \
      --scenes-file /tmp/dl3dv_test_ids.txt  --volumes 1K,2K,...,11K
仅依赖 stdlib + numpy。断点续跑：json 存在且帧数一致即跳过。
默认 --out 与 canada_h100/17_finesplat_* 的 FINESPLAT_TRAIN_DATA 一致（sata，
/data 放不下 ~320GB 转换产物）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

# 对拍钉死的常量（见模块 docstring 第 4 条）
APPLIED = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], dtype=np.float64)
A4 = np.eye(4)
A4[:3, :3] = APPLIED
C_FLIP = np.diag([1.0, -1.0, -1.0, 1.0])

# 两档配方（2026-12-10）：默认值 = 旧 480P 行为，逐位不变。
# 用模块级可变全局而不是到处传参，是因为 convert_one 跑在 ProcessPoolExecutor
# 子进程里；fork 会继承、spawn 不会。改成显式参数更稳，见 convert_one 签名。
RECIPES = {
    "480p": (8.0, "images_8"),   # 3840×2160 -> 480×270
    "960p": (4.0, "images_4"),   # 3840×2160 -> 960×540
    "2k":   (2.0, "images_2"),   # 3840×2160 -> 1920×1080（2026-12-20 实测）
}
VOLS = ["1K", "2K", "3K", "4K", "5K", "6K", "7K", "8K", "9K", "10K", "11K"]
SCALE = 8.0   # 兼容旧引用；实际以 convert_one 的 scale 参数为准
IMAGES_DIR = "images_8"


def frames_from_transforms(t: dict, scale: float = SCALE,
                           images_dir: str = IMAGES_DIR) -> list[dict]:
    """原始 transforms.json dict → 官方 frames 列表（键序与官方一致）。"""
    w, h = t["w"], t["h"]
    if w % scale or h % scale:
        raise ValueError(f"分辨率 {w}x{h} 不能被 scale={scale} 整除")
    out = []
    for fr in t["frames"]:
        T = np.array(fr["transform_matrix"], dtype=np.float64)
        if T.shape != (4, 4):
            raise ValueError(f"transform_matrix 非 4×4: {T.shape}")
        W = np.linalg.inv(A4 @ T @ C_FLIP)
        name = os.path.basename(fr["file_path"])
        # np.linalg.inv 在 float64 下给第 4 行留 ~1e-16 残差；解析上 w2c 第 4 行
        # 恒为 [0,0,0,1]，源头清掉，免得进训练 float32 管线放大成 ~6e-8 齐次噪声
        # （2026-12-01 20 号自检 S1 第 4 行 FAIL 的定位结论）。
        W[3] = (0.0, 0.0, 0.0, 1.0)
        out.append({
            "file_path": f"{images_dir}/{name}",
            "w2c": W.tolist(),
            "h": int(h / scale),
            "w": int(w / scale),
            "fx": t["fl_x"] / scale,
            "fy": t["fl_y"] / scale,
            "cx": t["cx"] / scale,
            "cy": t["cy"] / scale,
        })
    return out


def _preresize_one_frame(png_bytes: bytes, frame: dict, size: int, loader_repo: str,
                         png_level: int) -> tuple[bytes, dict]:
    """把一帧原生 PNG 按 **训练 loader 的同一套函数** 预缩到 size×size。

    为什么能逐位等价（2026-12-20 H100 实测）：loader 对每帧做
      `_resize_to_cover(im, size, size)` → `_center_square_crop(im, K, size)`，
    其中 K = [fx,fy,cx,cy]·[sw/ow, sh/oh, sw/ow, sh/oh] 再减裁剪起点。
    这里直接 import 2Xplat 的这两个函数做同样两步，写出 size×size PNG 与换算后的 K。
    loader 之后拿到的图是 size×size：`_resize_to_cover` 同尺寸 → 像素逐位相同，
    `_center_square_crop` 起点为 0 → 内参逐位相同（两者均实测 True）。
    ⚠️ 必须用训练 env 的 python 跑（PIL 版本一致）；--loader-repo 指向训练用的 2Xplat 仓。
    PNG 无损，不多引入误差；compress_level=1 换编码速度（6→1：259ms→~50ms/帧）。
    """
    import io
    from PIL import Image
    if loader_repo not in sys.path:
        sys.path.insert(0, loader_repo)
    from src.utils.dataset_utils import _resize_to_cover, _center_square_crop
    im = Image.open(io.BytesIO(png_bytes))
    im.load()
    im, ow, oh, sw, sh = _resize_to_cover(im, size, size)
    K = np.array([frame["fx"], frame["fy"], frame["cx"], frame["cy"]], dtype=np.float64)
    K = K * np.array([sw / ow, sh / oh, sw / ow, sh / oh])
    im, K = _center_square_crop(im, K, size)
    buf = io.BytesIO()
    im.save(buf, format="PNG", compress_level=png_level)   # 保留原 mode（RGB/RGBA），与 loader 看到的一致
    new = dict(frame)
    new.update({"h": int(im.size[1]), "w": int(im.size[0]),
                "fx": float(K[0]), "fy": float(K[1]), "cx": float(K[2]), "cy": float(K[3])})
    return buf.getvalue(), new

def convert_one(zip_path: str, out_root: str, dry: bool = False,
                subset: str = "train", scale: float = SCALE,
                images_dir: str = IMAGES_DIR, preresize: int = 0,
                loader_repo: str = "", png_level: int = 1) -> tuple[str, str, str]:
    """转换单个 zip 到 <out_root>/<subset>/<scene_id>/。返回 (scene_id, status, detail)。
    status: ok/skip/fail。subset=test 用于评测数据（官方 root/split 约定）。
    scale/images_dir 显式入参（不靠全局），因为本函数跑在子进程里。
    preresize>0：输出目录名改为 images_<size>/，帧图与内参按 loader 同款函数预缩（见 _preresize_one_frame）。"""
    scene_id = os.path.splitext(os.path.basename(zip_path))[0]
    sdir = os.path.join(out_root, subset, scene_id)
    out_images_dir = f"images_{preresize}" if preresize else images_dir
    jp = os.path.join(sdir, "opencv_cameras.json")

    try:
        zf = zipfile.ZipFile(zip_path)
    except Exception as e:  # 半截 zip 等
        return scene_id, "fail", f"open: {e}"
    with zf:
        names = set(zf.namelist())
        tf_names = [n for n in zf.namelist() if n.endswith("transforms.json")]
        if not tf_names:
            return scene_id, "fail", "no transforms.json"
        try:
            t = json.loads(zf.read(tf_names[0]))
            frames = frames_from_transforms(t, scale, images_dir)
            for fr in frames:   # 输出目录名（预缩时不是 zip 内的原目录名）
                fr["file_path"] = f"{out_images_dir}/{os.path.basename(fr['file_path'])}"
        except Exception as e:
            return scene_id, "fail", f"transforms: {e}"

        # 断点续跑：json 已存在且帧数一致 **且所有 png 都在盘上**
        # （2026-12-01 冒烟失败的真因：只查 json 会把上次中断留的残次场景当 done，
        #  数据集读缺失图片直接炸）
        if os.path.isfile(jp):
            try:
                with open(jp, encoding="utf-8") as f:
                    old = json.load(f)
                # 预缩档位也必须一致：同一目录里旧的原生产物不能被当成「已完成」
                if (len(old.get("frames", [])) == len(frames)
                        and int(old.get("preresize", 0) or 0) == preresize):
                    ids = {os.path.basename(fr["file_path"]) for fr in frames}
                    idir = os.path.join(sdir, out_images_dir)
                    have = set(os.listdir(idir)) if os.path.isdir(idir) else set()
                    if ids <= have:
                        return scene_id, "skip", f"{len(frames)} frames"
            except Exception:
                pass  # 损坏则重转

        # 需要的 png 必须都在 zip 里（basename 命中 <images_dir>/ 路径）
        png_names = {os.path.basename(n) for n in names
                     if f"/{images_dir}/" in ("/" + n) and n.endswith(".png")}
        missing = [fr["file_path"] for fr in frames if fr["file_path"].split("/")[-1] not in png_names]
        if missing:
            return scene_id, "fail", f"{len(missing)} png missing in {images_dir}/"

        if dry:
            return scene_id, "ok", f"dry {len(frames)} frames"

        os.makedirs(os.path.join(sdir, out_images_dir), exist_ok=True)
        out_json = {"scene_name": scene_id, "frames": frames}
        pngs: list[tuple[str, bytes]] = []   # 预缩模式：(basename, 重编码后的 PNG 字节)
        if preresize:
            # 预缩：先把全部帧在内存里转好、内参定稿，再写 json 与 png ——
            # 这样中断在任何时刻都不会留下「json 已标 preresize 但内参/图是原生」的半成品
            by_name = {os.path.basename(f["file_path"]): f for f in frames}
            for n in sorted(names):
                if f"/{images_dir}/" in "/" + n and n.endswith(".png"):
                    bn = os.path.basename(n)
                    # zip 里可能有不带相机参数的多余帧（transforms 未引用）；它们进不了训练，跳过
                    if bn not in by_name:
                        continue
                    raw, fr_new = _preresize_one_frame(zf.read(n), by_name[bn], preresize,
                                                       loader_repo, png_level)
                    by_name[bn].update(fr_new)
                    pngs.append((bn, raw))
            out_json["preresize"] = preresize
            out_json["preresize_source"] = {"images_dir": images_dir, "scale": scale,
                                            "loader_repo": os.path.abspath(loader_repo)}
            # json 先写 tmp 再原子替换，防中断留半截（此时内参已定稿）
            tmp = jp + ".tmp"
            with open(tmp, "w", encoding="utf-8", newline="\n") as f:
                json.dump(out_json, f)
            os.replace(tmp, jp)
            for bn, raw in pngs:
                with open(os.path.join(sdir, out_images_dir, bn), "wb") as w:
                    w.write(raw)
            return scene_id, "ok", f"{len(frames)} frames preresize={preresize}"
        # ── 原生路径（480P 已 md5 对拍 = 不解码不转码；960P/2K 同样不解码）—— 与旧版逐位一致 ──
        tmp = jp + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump(out_json, f)
        os.replace(tmp, jp)
        for n in sorted(names):
            if f"/{images_dir}/" in "/" + n and n.endswith(".png"):
                dst = os.path.join(sdir, out_images_dir, os.path.basename(n))
                if os.path.isfile(dst) and os.path.getsize(dst) == zf.getinfo(n).file_size:
                    continue
                with open(dst, "wb") as w:
                    w.write(zf.read(n))
        return scene_id, "ok", f"{len(frames)} frames"


def rebuild_list(out_root: str, want: set) -> tuple[list, dict]:
    """扫描 out_root/train 全部 scene 目录，按官方清单 want 过滤后重写 train_scenes.txt。

    与旧的「按本次运行 ok_ids 写清单」不同：部分运行/断点续跑不会把已转换场景
    从清单里抹掉（2026-12-02 扩转前修复的覆盖隐患）。同时输出 diff manifest：
    排除的 test/非官方场景、坏 json 场景（各带样例），以及短场景信息（仅披露不剔除）。
    """
    train_dir = os.path.join(out_root, "train")
    kept, excl_other, excl_bad, short_info = [], [], [], []
    for sid in sorted(os.listdir(train_dir)):
        sdir = os.path.join(train_dir, sid)
        if not os.path.isdir(sdir):
            continue
        if sid not in want:
            excl_other.append(sid)
            continue
        jp = os.path.join(sdir, "opencv_cameras.json")
        try:
            with open(jp, encoding="utf-8") as f:
                j = json.load(f)
            n = len(j.get("frames", []))
            if n == 0:
                raise ValueError("0 frames")
        except Exception as e:
            excl_bad.append([sid, str(e)])
            continue
        if n < 30:
            short_info.append([sid, n])
        kept.append(sid)
    diff = {"kept": len(kept),
            "excluded_test_or_not_in_official": len(excl_other),
            "excluded_test_or_not_in_official_sample": excl_other[:10],
            "excluded_bad_json": len(excl_bad),
            "excluded_bad_json_sample": excl_bad[:10],
            "short_scenes_below_30_frames_info_only": short_info}
    lst = os.path.join(out_root, "train_scenes.txt")
    tmp = lst + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(kept) + "\n")
    os.replace(tmp, lst)
    with open(os.path.join(out_root, "train_scenes.diff.json"), "w",
              encoding="utf-8", newline="\n") as f:
        json.dump(diff, f, ensure_ascii=False, indent=1)
    return kept, diff

def verify(out_root: str, src_480: str = "") -> int:
    """用官方 fixture 场景 e883bd3e 全量对拍本脚本产物（逐字段，atol=1e-12）。

    只对 480P 有效——官方处理包 `HwasikJeong/FineSplat_Datasets` 的 dl3dv_480
    是唯一有对拍基准的一档。960P 无 fixture，改用 verify_cross_scale 间接验证。
    """
    here = os.path.dirname(os.path.abspath(__file__))
    fx_path = os.path.join(here, "fixtures", "opencv_cameras_e883bd3e_official.json")
    if not os.path.isfile(fx_path):
        print(f"❌ 缺 fixture: {fx_path}")
        return 1
    fixture = json.load(open(fx_path, encoding="utf-8"))
    sid = fixture["scene_name"]
    # 找 zip
    src = None
    bases = [src_480] if src_480 else ["/data/sata/00950754/dl3dv/DL3DV-ALL-480P"]
    for base in bases:
        for v in VOLS:
            p = os.path.join(base, v, sid + ".zip")
            if os.path.isfile(p):
                src = p
                break
        if src:
            break
    if src is None:
        print(f"❌ 找不到 {sid} 的 480P zip（--src-480?）")
        return 1
    print(f"verify zip={src}")
    rdir = os.path.join(out_root, "_verify")
    sid_, st, detail = convert_one(src, rdir)
    print(f"convert: {st} {detail}")
    if st not in ("ok", "skip"):
        return 1
    mine = json.load(open(os.path.join(rdir, "train", sid, "opencv_cameras.json"),
                          encoding="utf-8"))
    if mine["scene_name"] != fixture["scene_name"]:
        print("❌ scene_name 不一致")
        return 1
    if len(mine["frames"]) != len(fixture["frames"]):
        print(f"❌ 帧数 {len(mine['frames'])} != {len(fixture['frames'])}")
        return 1
    worst_r = worst_t = worst_i = 0.0
    for a, b in zip(mine["frames"], fixture["frames"]):
        if list(a.keys()) != list(b.keys()):
            print(f"❌ 键序不一致 {list(a.keys())} vs {list(b.keys())}")
            return 1
        if a["file_path"] != b["file_path"]:
            print(f"❌ file_path {a['file_path']} vs {b['file_path']}")
            return 1
        Wa, Wb = np.array(a["w2c"]), np.array(b["w2c"])
        worst_r = max(worst_r, np.abs(Wa[:3, :3] - Wb[:3, :3]).max())
        worst_t = max(worst_t, np.abs(Wa[:3, 3] - Wb[:3, 3]).max())
        for k in ("fx", "fy", "cx", "cy", "w", "h"):
            worst_i = max(worst_i, abs(a[k] - b[k]))
    print(f"frames={len(mine['frames'])} rot_max={worst_r:.3e} trans_max={worst_t:.3e} intr_max={worst_i:.3e}")
    if worst_r > 1e-9 or worst_t > 1e-9 or worst_i > 1e-6:
        print("❌ 对拍超差")
        return 1
    print("✅ verify 通过：与官方处理包数值一致")
    return 0


def verify_cross_scale(src: str, n: int = 3, scale: float = 4.0,
                       images_dir: str = "images_4") -> int:
    """非 480P 档没有官方 fixture → 用「位姿与分辨率无关」这个不变量间接验证。

    对同一份 transforms.json 分别按 480P 基线（SCALE=8 / images_8）与目标档
    （scale / images_dir，960P=4.0/images_4、2K=2.0/images_2）各算一次：
      - w2c 必须**逐位相同**（位姿只依赖 transform_matrix，与分辨率无关）
      - 内参与 w/h 必须**恰好 k 倍关系**（k = 8/scale；960P k=2、2K k=4）
      - zip 里必须真有 <images_dir>/ 目录且文件名能对上
    任一不成立，说明该档的 SCALE 或 images_dir 用错了。
    """
    if not os.path.isdir(src):
        print(f"❌ 无目录 {src}")
        return 1
    zips = []
    for v in VOLS:
        d = os.path.join(src, v)
        if os.path.isdir(d):
            zips += [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith(".zip")]
        if len(zips) >= n:
            break
    if not zips:
        print(f"❌ {src} 下没找到 zip")
        return 1
    zips = zips[:n]
    k = 8.0 / scale
    if abs(k - round(k)) > 1e-9 or k < 1:
        print(f"❌ scale={scale} 相对 480P 基线倍率 k={k} 不是整数（档位配方有问题）")
        return 1
    k = int(round(k))
    print(f"🔍 跨档自洽性检查（{len(zips)} 个 zip；基线 8.0/images_8 ↔ {scale}/{images_dir}，k={k}）")
    for zp in zips:
        sid = os.path.splitext(os.path.basename(zp))[0][:12]
        with zipfile.ZipFile(zp) as zf:
            tf = [x for x in zf.namelist() if x.endswith("transforms.json")]
            if not tf:
                print(f"  ⚠️ {sid} 无 transforms.json")
                continue
            t = json.loads(zf.read(tf[0]))
            names = {os.path.basename(x) for x in zf.namelist()
                     if f"/{images_dir}/" in ("/" + x)}
        try:
            f480 = frames_from_transforms(t, 8.0, "images_8")
            ftgt = frames_from_transforms(t, scale, images_dir)
        except Exception as e:
            print(f"  ❌ {sid} 转换抛错: {e}")
            return 1
        if len(f480) != len(ftgt):
            print(f"  ❌ {sid} 帧数不一致")
            return 1
        wr = 0.0
        for a, b in zip(f480, ftgt):
            wr = max(wr, float(np.abs(np.array(a["w2c"]) - np.array(b["w2c"])).max()))
        wh_ok = all(b["w"] == k * a["w"] and b["h"] == k * a["h"]
                    for a, b in zip(f480, ftgt))
        intr_ok = all(abs(b["fx"] - k * a["fx"]) <= 1e-9 * abs(b["fx"])
                      and abs(b["cx"] - k * a["cx"]) <= 1e-9 * abs(b["cx"])
                      for a, b in zip(f480, ftgt))
        dir_ok = names >= {os.path.basename(fr["file_path"]) for fr in ftgt[:5]}
        print(f"  {sid}: frames={len(ftgt)} w2c_max={wr:.2e} wh_{k}x={wh_ok} "
              f"intr_{k}x={intr_ok} {images_dir}={dir_ok}")
        if wr > 1e-12 or not wh_ok or not intr_ok or not dir_ok:
            print("  ❌ 跨档自洽性不成立")
            return 1
    print(f"✅ 跨档自洽性通过：w2c 逐位相同、内参/wh 恰 {k} 倍、{images_dir} 存在")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/data/sata/00950754/dl3dv/DL3DV-ALL-480P")
    ap.add_argument("--out", default="/data/sata/00950754/dl3dv/dl3dv_480_fs")
    ap.add_argument("--scenes-file", default="", help="id 列表（每行 scene_id），只转这些")
    ap.add_argument("--volumes", default="1K,4K,8K", help="默认仅三卷子集；完整数据需显式指定 1K 至 11K")
    ap.add_argument("--workers", type=int, default=2,
                    help="默认 2。实测 /data/sata 是 linear LVM（单盘），"
                         "workers>2 反而更慢：w2 6.34 场景/min、w4 只有 2.33。"
                         "详见 NOTES.md 第 48 条")
    ap.add_argument("--subset", default="train", choices=["train", "test"],
                    help="转换落点子目录；test 用于官方评测数据（root/split 约定）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--verify", action="store_true",
                    help="480P 官方 fixture 对拍")
    # ---- 960P 档（2026-12-10）----
    ap.add_argument("--960", dest="use_960", action="store_true",
                    help="切 960P 配方（SCALE=4.0 / images_4），并改默认 src/out")
    # ---- 2K 档（2026-12-20，实测 images_2 / 1920×1080，scale=2.0）----
    ap.add_argument("--2k", dest="use_2k", action="store_true",
                    help="切 2K 配方（SCALE=2.0 / images_2），并改默认 src/out")
    ap.add_argument("--scale", type=float, default=None,
                    help="显式指定降采样倍率；不填则由 --960/--2k 决定（8.0 / 4.0 / 2.0）")
    ap.add_argument("--images-dir", default="",
                    help="zip 内图像目录名；不填则由 --960/--2k 决定（images_8 / images_4 / images_2）")
    ap.add_argument("--verify-cross-scale", dest="verify_cross",
                    action="store_true",
                    help="960P/2K 用：对同一 zip 验 w2c 与分辨率无关、内参恰为整数倍")
    ap.add_argument("--verify-n", type=int, default=3,
                    help="--verify-cross-scale 抽几个 zip")
    ap.add_argument("--preresize", type=int, default=0,
                    help=">0：转换时按训练 loader 同款函数把每帧预缩成 N×N（E8 用 768），"
                         "输出目录名 images_<N>/，json 写换算后的内参与 preresize 标记。"
                         "必须用训练 env 的 python 跑（PIL 版本一致），见 --loader-repo")
    ap.add_argument("--loader-repo", default="/data/00950754/repos/2Xplat",
                    help="--preresize 时 import `_resize_to_cover/_center_square_crop` 的 2Xplat 仓根"
                         "（必须是训练实际用的那份）")
    ap.add_argument("--png-level", type=int, default=1,
                    help="预缩 PNG 的 compress_level（默认 1；6 会让编码耗时 5×，CPU 成瓶颈）")
    args = ap.parse_args()

    if args.use_960 and args.use_2k:
        print("❌ --960 与 --2k 只能选一个")
        return 1

    # 各档默认路径（显式 --src/--out 仍优先，靠 argparse 默认值区分）
    D480 = "/data/sata/00950754/dl3dv/DL3DV-ALL-480P"
    O480 = "/data/sata/00950754/dl3dv/dl3dv_480_fs"
    D960 = "/data/sata/00950754/dl3dv/DL3DV-ALL-960P"
    O960 = "/data/sata/00950754/dl3dv/dl3dv_960_fs"
    D2K = "/data/sata/00950754/dl3dv/DL3DV-ALL-2K"
    O2K = "/data/sata/00950754/dl3dv/dl3dv_2k_fs"
    if args.use_960 or args.use_2k:
        if args.src == D480:
            args.src = D960 if args.use_960 else D2K
        if args.out == O480:
            args.out = O960 if args.use_960 else O2K
        if not args.volumes or args.volumes == "1K,4K,8K":
            args.volumes = ",".join(VOLS)

    if args.scale:
        scale = args.scale
    elif args.use_960:
        scale = 4.0
    elif args.use_2k:
        scale = 2.0
    else:
        scale = 8.0
    if args.images_dir:
        images_dir = args.images_dir
    elif args.use_960:
        images_dir = "images_4"
    elif args.use_2k:
        images_dir = "images_2"
    else:
        images_dir = "images_8"
    recipe_name = "960P" if args.use_960 else ("2K" if args.use_2k else "480P")
    # 只做一致性提醒，不阻止（允许非标准组合，由 verify 兜底）
    for name, (sc, idir) in RECIPES.items():
        if sc == scale and idir != images_dir:
            print(f"⚠️ scale={scale} 通常配 {idir}，你指定了 {images_dir}（{name} 配方不匹配）")

    if args.verify:
        if args.use_960 or args.use_2k:
            print("❌ --verify 只用于 480P（官方 fixture 只有 dl3dv_480 一档）。")
            print(f"   {recipe_name} 请用 --verify-cross-scale（验 w2c 与分辨率无关、内参恰为整数倍）。")
            return 1
        return verify(args.out, args.src)
    if args.verify_cross:
        return verify_cross_scale(args.src, args.verify_n, scale, images_dir)

    print(f"📋 配置: scale={scale} images_dir={images_dir} ({recipe_name})")
    if args.preresize:
        if args.preresize < 64:
            print("❌ --preresize 太小"); return 1
        if not os.path.isfile(os.path.join(args.loader_repo, "src", "utils", "dataset_utils.py")):
            print(f"❌ --loader-repo {args.loader_repo} 下没有 src/utils/dataset_utils.py"); return 1
        try:
            import PIL
            from PIL import Image  # noqa: F401
        except ImportError:
            print("❌ 当前 python 没有 PIL —— 预缩必须用训练 env（twoxplat）的 python 跑"); return 1
        print(f"📋 预缩: {args.preresize}×{args.preresize}，loader={args.loader_repo}，"
              f"PIL {PIL.__version__}（必须与训练 env 一致），PNG level={args.png_level}")
    print(f"📋 扫描分卷: {args.volumes}（不代表官方全量，需与官方清单核对覆盖）")
    if not args.scenes_file:
        print("⚠️ 未提供 --scenes-file：转换清单可能含官方 test 场景，不可直接用于正式训练")

    want = None
    if args.scenes_file:
        want = {l.strip() for l in open(args.scenes_file) if l.strip()}
        print(f"scenes-file: {len(want)} ids")

    zips = []
    for v in args.volumes.split(","):
        d = os.path.join(args.src, v.strip())
        if not os.path.isdir(d):
            print(f"⚠️ 无目录 {d}")
            continue
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".zip"):
                if want is None or fn[:-4] in want:
                    zips.append(os.path.join(d, fn))
    if args.limit:
        zips = zips[: args.limit]
    print(f"待转 zip: {len(zips)} → {args.out}/{args.subset}/  workers={args.workers}")
    if not zips:
        print("❌ 没有匹配 zip")
        return 1

    os.makedirs(os.path.join(args.out, args.subset), exist_ok=True)
    ok_ids, fails = [], []
    n_ok = n_skip = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(convert_one, zp, args.out, args.dry, args.subset,
                          scale, images_dir, args.preresize, args.loader_repo, args.png_level): zp
                for zp in zips}
        done = 0
        for fu in as_completed(futs):
            done += 1
            try:
                sid, st, detail = fu.result()
            except Exception as e:  # worker 内逃逸异常（如 zip 读取 EIO）：记失败不阻塞整体
                sid = os.path.basename(futs[fu])[:-4]
                st, detail = "fail", f"{type(e).__name__}: {e}"
            if st == "ok":
                n_ok += 1
                ok_ids.append(sid)
            elif st == "skip":
                n_skip += 1
                ok_ids.append(sid)  # 续跑场景仍进 scene_list
            else:
                fails.append((sid, detail))
            if done % 50 == 0 or done == len(zips):
                print(f"  [{done}/{len(zips)}] ok={n_ok} skip={n_skip} fail={len(fails)}", flush=True)

    # 训练 scene_list（与官方 txt 同为排序）；subset=test 不动训练清单，
    # 官方评测直接吃 root/split + test_scenes.txt，这里只核对转换缺口
    if not args.dry and args.subset == "test" and want is not None:
        have = {d for d in os.listdir(os.path.join(args.out, "test"))
                if os.path.isfile(os.path.join(args.out, "test", d, "opencv_cameras.json"))}
        gaps = sorted(want - have)
        print(f"✅ test 就绪 {len(have)}/{len(want)}；缺口 {len(gaps)}")
        for g in gaps[:20]:
            print(f"   MISSING {g}")
    if not args.dry and ok_ids and args.subset == "train":
        if want is not None:
            # 官方清单在场：按磁盘全量目录重建 ∩ 官方清单，部分运行不会抹掉旧场景；
            # 排除项（test/非官方/坏 json）与短场景披露进 train_scenes.diff.json
            kept, diff = rebuild_list(args.out, want)
            print(f"✅ train_scenes.txt（磁盘重建 ∩ 官方清单）: {len(kept)} 个；"
                  f"排除 test/非官方 {diff['excluded_test_or_not_in_official']}、"
                  f"坏 json {diff['excluded_bad_json']}；"
                  f"短场景(<30帧) {len(diff['short_scenes_below_30_frames_info_only'])}（仅披露）")
        else:
            lst = os.path.join(args.out, "train_scenes.txt")
            with open(lst, "w", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(sorted(ok_ids)) + "\n")
            print(f"⚠️ 无 --scenes-file：train_scenes.txt 仅含本次运行 {len(ok_ids)} 个，"
                  f"可能覆盖全量清单，正式训练前必须核对")
    if fails:
        print(f"⚠️ 失败 {len(fails)}（不阻塞；前 10）：")
        for sid, d in fails[:10]:
            print(f"   {sid[:16]}… {d}")
    return 0 if len(fails) < len(zips) else 1


if __name__ == "__main__":
    sys.exit(main())
