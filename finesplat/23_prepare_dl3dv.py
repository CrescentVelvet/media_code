#!/usr/bin/env python3
"""23_prepare_dl3dv.py — DL3DV-ALL-480P 原始 zip → FineSplat 官方训练格式。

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

输出布局（= 官方 stage2.yaml data.root 直接可用）：
  <out_root>/train/<scene_id>/opencv_cameras.json
  <out_root>/train/<scene_id>/images_8/frame_XXXXX.png
  <out_root>/train_scenes.txt        （转换成功的 id，一行一个）

用法（服务器，~/code/media_code/finesplat 下）：
  python 23_prepare_dl3dv.py --verify                     # 先跑 fixture 对拍自测
  python 23_prepare_dl3dv.py --src /data/sata/00950754/dl3dv/DL3DV-ALL-480P \
      --out /data/sata/00950754/dl3dv/dl3dv_480_fs \
      --scenes-file /tmp/train_scenes.txt --workers 16 [--limit N]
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
SCALE = 8.0  # 480P zip: 3840×2160 -> images_8 480×270


def frames_from_transforms(t: dict) -> list[dict]:
    """原始 transforms.json dict → 官方 frames 列表（键序与官方一致）。"""
    w, h = t["w"], t["h"]
    if w % SCALE or h % SCALE:
        raise ValueError(f"分辨率非 8 整除: {w}x{h}")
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
            "file_path": f"images_8/{name}",
            "w2c": W.tolist(),
            "h": int(h / SCALE),
            "w": int(w / SCALE),
            "fx": t["fl_x"] / SCALE,
            "fy": t["fl_y"] / SCALE,
            "cx": t["cx"] / SCALE,
            "cy": t["cy"] / SCALE,
        })
    return out


def convert_one(zip_path: str, out_root: str, dry: bool = False,
                subset: str = "train") -> tuple[str, str, str]:
    """转换单个 zip 到 <out_root>/<subset>/<scene_id>/。返回 (scene_id, status, detail)。
    status: ok/skip/fail。subset=test 用于评测数据（官方 root/split 约定）。"""
    scene_id = os.path.splitext(os.path.basename(zip_path))[0]
    sdir = os.path.join(out_root, subset, scene_id)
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
            frames = frames_from_transforms(t)
        except Exception as e:
            return scene_id, "fail", f"transforms: {e}"

        # 断点续跑：json 已存在且帧数一致 **且所有 png 都在盘上**
        # （2026-12-01 冒烟失败的真因：只查 json 会把上次中断留的残次场景当 done，
        #  数据集读缺失图片直接炸）
        if os.path.isfile(jp):
            try:
                with open(jp, encoding="utf-8") as f:
                    old = json.load(f)
                if len(old.get("frames", [])) == len(frames):
                    ids = {os.path.basename(fr["file_path"]) for fr in frames}
                    have = set(os.listdir(os.path.join(sdir, "images_8"))) \
                        if os.path.isdir(os.path.join(sdir, "images_8")) else set()
                    if ids <= have:
                        return scene_id, "skip", f"{len(frames)} frames"
            except Exception:
                pass  # 损坏则重转

        # 需要的 png 必须都在 zip 里（basename 命中 images_8/ 路径）
        png_names = {os.path.basename(n) for n in names
                     if "/images_8/" in ("/" + n) and n.endswith(".png")}
        missing = [fr["file_path"] for fr in frames if fr["file_path"].split("/")[-1] not in png_names]
        if missing:
            return scene_id, "fail", f"{len(missing)} png missing"

        if dry:
            return scene_id, "ok", f"dry {len(frames)} frames"

        os.makedirs(os.path.join(sdir, "images_8"), exist_ok=True)
        # json 先写 tmp 再原子替换，防中断留半截
        tmp = jp + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            json.dump({"scene_name": scene_id, "frames": frames}, f)
        os.replace(tmp, jp)
        # png 原样复制（已 md5 对拍 = 不解码不转码）
        for n in sorted(names):
            if "/images_8/" in "/" + n and n.endswith(".png"):
                dst = os.path.join(sdir, os.path.relpath(n).split(os.sep)[-2],
                                   os.path.basename(n))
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

def verify(out_root: str) -> int:
    """用官方 fixture 场景 e883bd3e 全量对拍本脚本产物（逐字段，atol=1e-12）。"""
    here = os.path.dirname(os.path.abspath(__file__))
    fx_path = os.path.join(here, "fixtures", "opencv_cameras_e883bd3e_official.json")
    if not os.path.isfile(fx_path):
        print(f"❌ 缺 fixture: {fx_path}")
        return 1
    fixture = json.load(open(fx_path, encoding="utf-8"))
    sid = fixture["scene_name"]
    # 找 zip
    src = None
    for base in ("/data/sata/00950754/dl3dv/DL3DV-ALL-480P",):
        for v in ("1K", "2K", "4K", "8K", "16K"):
            p = os.path.join(base, v, sid + ".zip")
            if os.path.isfile(p):
                src = p
                break
    if src is None:
        print("❌ 找不到 e883bd3e 的 zip（--src?）")
        return 1
    print(f"verify zip={src}")
    rdir = os.path.join(out_root, "_verify")
    sid_, st, detail = convert_one(src, rdir)
    print(f"convert: {st} {detail}")
    if st != "ok":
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/data/sata/00950754/dl3dv/DL3DV-ALL-480P")
    ap.add_argument("--out", default="/data/sata/00950754/dl3dv/dl3dv_480_fs")
    ap.add_argument("--scenes-file", default="", help="id 列表（每行 scene_id），只转这些")
    ap.add_argument("--volumes", default="1K,4K,8K", help="默认仅三卷子集；完整数据需显式指定 1K 至 11K")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--subset", default="train", choices=["train", "test"],
                    help="转换落点子目录；test 用于官方评测数据（root/split 约定）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    if args.verify:
        return verify(args.out)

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
        futs = {ex.submit(convert_one, zp, args.out, args.dry, args.subset): zp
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
