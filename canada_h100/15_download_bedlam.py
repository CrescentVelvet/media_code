#!/usr/bin/env python3
"""BEDLAM / BEDLAM2 选择性下载器（断点续传 + 进度条）。

数据集（MPI-IS，gated auto，需先在网页点 Agree 再带 HF token）:
  Intelligent-Systems/BEDLAM          RGB+GT+mask  2.2TB 深度另见 -depth
  Intelligent-Systems/BEDLAM-depth    深度 EXR 32bit 3.8TB，30/30 目录 100% 覆盖
  Intelligent-Systems/BEDLAM2         RGB+GT       11TB  深度另见 -depth
  Intelligent-Systems/BEDLAM2-depth   深度 EXR 16bit 15TB，仅 25/66 目录、约 44% 图像

⚠️ 深度包不含图像也不含 GT（官方 README 明写），要深度必须成对下载同一目录的两份。

为什么不直接复用 14：14 的清单是「顶层目录 = 分卷」的两层结构；BEDLAM 是
「<序列组目录>/<数据类型>/<xxx.tar>」三层，且 tar 动辄 40–65GB、单目录 449–495GiB，
必须能按 part 和目录裁剪，否则起步就是 TB 级。下载引擎/进度面板/续传逻辑直接
import 14，避免同一套代码维护两遍。

实测（2026-12-08，读 HF 清单 + 下载 GT 包核对）:
  - v1 序列内相机完全静止（跨度精确 0.00），零视差 → 不能做多视角前馈重建
  - v2 序列内相机真实运动（跨度 2.4–5.2m，相邻帧 4–5cm），可做
  - 单目录：v1 1000 序列 = 495GiB；v2 250 序列 = 449GiB（深度 345 + RGB 104）
  - 名字最像人像的 portrait 三个目录【无深度】
  - ⚠️ upperbody 是「仅旋转」机位，**零视差**，对多视角前馈重建无价值（实测见 CAMERA_MOTION）

用法（服务器上）:
  export HF_TOKEN=hf_xxxxxx
  ./15_download_bedlam.py --list                          # 看目录/数据类型 + 相机运动分组
  ./15_download_bedlam.py --list --both                   # 同时看 RGB 与 depth 两侧
  ./15_download_bedlam.py --both --parts gt \\             # 只下 GT 小包（MB 级）先验证
      --dirs 20240806_1_250_ai1101_vcam
  ./15_download_bedlam.py --both --parts gt,rgb,depth \\    # 正式下载（约 449GB/目录）
      --dirs 20240806_1_250_ai1101_vcam --max-bytes 500G

设计要点:
  - 断点/.part/Range 续传、401 立即中止、进度条，全部来自 14_download_dl3dv.py
  - 三层遍历按需触发：--list 只看目录与数据类型（便宜），选中目录才列到底（贵）
  - --max-bytes 在下载前卡总量，避免一条命令误拉 TB 级
  - 目标目录按 repo 隔离（DL3DV 不比 BEDLAM：同名 tar 不存在，但仍分开好管理）
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_engine():
    """import 14 的下载引擎。文件名以数字开头，不能用普通 import。"""
    path = os.path.join(HERE, "14_download_dl3dv.py")
    if not os.path.isfile(path):
        sys.exit(f"❌ 找不到下载引擎 {path}\n   15 依赖同目录的 14_download_dl3dv.py，请一起 checkout。")
    spec = importlib.util.spec_from_file_location("dl3dv_engine", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


dl = _load_engine()

REPOS = {
    "BEDLAM": "Intelligent-Systems/BEDLAM",
    "BEDLAM-depth": "Intelligent-Systems/BEDLAM-depth",
    "BEDLAM2": "Intelligent-Systems/BEDLAM2",
    "BEDLAM2-depth": "Intelligent-Systems/BEDLAM2-depth",
}

# 每个 repo 内部的数据类型子目录 → 统一 part 名。用于 --parts 过滤。
PART_MAP = {
    "BEDLAM": {"ground_truth": "gt", "png": "rgb", "masks": "mask", "mp4": "mp4"},
    "BEDLAM-depth": {"depth": "depth"},
    "BEDLAM2": {"ground_truth": "gt", "png": "rgb", "mp4": "mp4", "overview": "overview"},
    "BEDLAM2-depth": {"exr_depth": "depth", "ground_truth": "gt"},
}
# --parts 的合法取值（含缩写别名）
PART_ALIAS = {"gt": "gt", "rgb": "rgb", "depth": "depth", "mask": "mask",
              "masks": "mask", "mp4": "mp4", "overview": "overview"}

# 相机运动分组（2026-12-08 实测 20 个候选目录，权威口径 = 逐帧 meta 的 curPos）
#
# 分类依据是「序列内相机位置极差」，不是名字像不像人像。前馈几何头要的是同一
# 静态场景的多视角视差；只有旋转的机位等于单目重复采样，加视角不加信息。
#
# ⚠️ 坐标单位是 **cm**。三证：config 里 camera_height_min/max、be_seq.csv 的
# ground_height_world=-140、首帧 curPos/z=12.98（+ ground 140 = 离地 153cm）。
# 早期记录把 cm 当 m 写过「vcam 3–5m」，量级差 100 倍，已推翻。
#
# ⚠️ 不要用 be_camera_animations.json 判运动：cam_follow_*_shake 类（tracking）
# 里 cameraroot/camera_local 全是 null，会测出 0 极差假象。必须读逐帧 meta。
#
# 评级用字符串枚举，别用 True/False/None —— None 同时表达「评级未知」和
# 「命名看不出机位」，第一版就这么混用，结果已实测的 vcam 被归到"未知"档。
RATING = {
    "ok": "视差充足，优先",
    "weak": "视差偏小，勉强可用",
    "zero": "零视差，不要用",
    "unknown": "未实测",
}

# 实测极差（cm，p50 / max）—— 20 个目录共 5000 个序列抽样（每目录前 40 序列全帧）
CAMERA_MOTION = {
    "MEASURED": {
        # —— 强视差：位置极差 1–5m，真正的多视角 ——
        # 极差 483 / 707cm，yaw 32°，busstation 街景
        "20241001_5-10_250_busstation_orbit_zoom": ("orbit_zoom", "483 / 707cm", "ok"),
        # 极差 409 / 479cm，逼近人（approach），yaw 仅 9°
        "20250206_4-7_250_yakohama_vcamego_approach": ("vcamego_approach", "409 / 479cm", "ok"),
        # 极差 328 / 526cm，yaw 32°，罗马街景
        "20241211_5-10_250_rome_orbit_zoom": ("orbit_zoom", "328 / 526cm", "ok"),
        # —— 中等视差：1–3m ——
        "20241210_5-10_250_rome_dollyz_zoom": ("dollyz_zoom", "266 / 393cm", "ok"),
        "20241213_1_250_rome_tracking": ("tracking", "248 / 553cm", "ok"),
        "20250123_1_250_chemicalplant_vcamego": ("vcamego", "237 / 319cm", "ok"),
        "20250103_1_250_rome_vcam": ("vcam", "213 / 248cm", "ok"),
        "20250114_4-5_250_chemicalplant_dolly_zoom": ("dolly_zoom", "188 / 327cm", "ok"),
        "20241219_5_250_chemicalplant_dollyz_zoom": ("dollyz_zoom", "186 / 292cm", "ok"),
        "20241212_5-10_250_rome_dolly_zoom": ("dolly_zoom", "183 / 337cm", "ok"),
        "20250110_1_250_chemicalplant_vcam": ("vcam", "181 / 360cm", "ok"),
        "20240813_1_250_ai1004_tracking": ("tracking", "178 / 711cm", "ok"),
        "20250113_1_250_rome_vcam": ("vcam", "137 / 200cm", "ok"),
        "20250219_3-4_250_middleeast_vcam_approach": ("vcam_approach", "110 / 370cm", "ok"),
        # —— 弱视差：几十厘米 ——
        "20250131_1_250_ai1102_vcamego": ("vcamego", "68 / 135cm", "weak"),
        # —— 几乎零视差：几厘米（早期被误记成 3–5m）——
        "20240806_1_250_ai1101_vcam": ("vcam", "4.4 / 46cm", "weak"),
        "20240809_1_250_ai1102_vcam": ("vcam", "5.9 / 45cm", "weak"),
        "20241217_1_250_rome_vcam": ("vcam", "5.2 / 45cm", "weak"),
        "20240808_1_250_ai1105_vcam": ("vcam", "5.1 / 36cm", "weak"),
        # —— 零平移：hdri 是纯转台/环境贴图，位置极差精确 0 ——
        "20241114_1_4619_hdri": ("hdri", "0 / 0cm", "zero"),
        "20241204_1_2120_hdri": ("hdri", "0 / 0cm", "zero"),
        "20250211_1_250_ai1105_upperbody": ("upperbody", "零平移", "zero"),
    },
    # v1 全库同类问题：序列内相机跨度精确 0.00（6 序列验证），只能做单目监督
    "V1_ALL_ZERO_PARALLAX": True,
}

# 无深度的目录，即便运动合格也做不了几何监督
NO_DEPTH_HINT = "portrait 三个目录【无深度】"


def motion_note(name):
    """给一个目录名，返回 (分组, 平移量, 评级, 是否实测)。

    评级是 RATING 里的字符串（ok / weak / zero / unknown），不要用 True/False/None
    —— None 会同时表达「评级未知」和「命名看不出机位」，已踩过一次。

    四个字段都显式返回：也不要靠字符串里有没有「推断」二字反推可信度 —— 第一版
    就是这么写的，结果 hdri 目录（内容里根本没这个词）被当成"已实测"。
    """
    row = CAMERA_MOTION["MEASURED"].get(name)
    if row:
        return row + (True,)
    low = name.lower()
    # 按命名后缀推断机位类型（未实测），统一标「推断」
    for suf, mag in (("upperbody", "零平移"), ("orbit_zoom", "数十–数百"),
                     ("dolly_zoom", "数"), ("tracking", "百米级"),
                     ("dollyz_zoom", "数"), ("vcamego", "数"),
                     ("approach", "数"), ("vcam", "数")):
        if suf in low:
            rating = "zero" if suf == "upperbody" else "ok"
            return (suf, mag + "〔推断〕", rating, False)
    # 命名看不出机位类型（hdri 等）：不敢断言能用，也不敢断言不能用
    return ("unknown", "未知（命名无法判断）", "unknown", False)


def default_out_for(repo):
    name = repo
    return (f"D:\\dataset\\训练数据\\{name}" if os.name == "nt"
            else f"/data/sata/00950754/bedlam/{name}")


class BedlamHF(dl.HF):
    """在 14 的 HF 基础上加「三层遍历」。"""

    def children(self, path=""):
        """列一层子项（目录+文件），带 429 退避。"""
        url = f"{self.endpoint}/api/datasets/{dl.REPO}/tree/main" + (f"/{path}" if path else "")
        out = []
        while url:
            data, link = self._get_json(url)
            out.extend(data)
            url = link.split("<")[1].split(">")[0] if 'rel="next"' in link else None
        return out

    def subdirs(self, path=""):
        return sorted(x["path"].rsplit("/", 1)[-1] for x in self.children(path)
                      if x.get("type") == "directory")

    def files_under(self, path, parts, want_dirs, budget=None):
        """列 <dir>/<part>/*.tar 到底。只对 want_dirs 里的目录下探，避免上百次请求。"""
        part_map = PART_MAP.get(_repo_short(), {})
        files = []
        dirs = [d for d in self.subdirs(path) if not want_dirs or d in want_dirs]
        skipped = [d for d in want_dirs if d not in dirs]
        if skipped:
            print(f"⚠️ 这些目录在 {dl.REPO} 里不存在，已跳过: {', '.join(skipped[:5])}")
        total = len(dirs)
        for i, d in enumerate(dirs, 1):
            subs = self.subdirs(f"{path}/{d}" if path else d)
            picked = [s for s in subs if part_map.get(s) in parts]
            if not picked:
                continue
            for s in picked:
                rel_dir = f"{path}/{d}/{s}" if path else f"{d}/{s}"
                items = self.children(quote(rel_dir, safe="/"))
                got = 0
                for it in items:
                    if it.get("type") != "file":
                        continue
                    name = it["path"].rsplit("/", 1)[-1]
                    if not (name.endswith(".tar") or name.endswith(".tar.gz")):
                        continue  # 跳过 .xxh128 校验文件
                    size = int(it.get("size") or 0)
                    files.append({"path": it["path"], "size": size, "sha256": None})
                    got += size
                print(f"  [{i}/{total}] {d}/{s}  {dl.fmt_size(got)}")
                if budget and sum(f["size"] for f in files) > budget:
                    print(f"⚠️ 已超出 --max-bytes {dl.fmt_size(budget)}，停止列清单")
                    return files
        return files


def _repo_short():
    return dl.REPO.rsplit("/", 1)[-1]


def resolve_repos(spec, both):
    """--repo 接短名/BEDLAM/BEDLAM-depth/...；--both 自动带 -depth 配对。"""
    names = [x.strip() for x in (spec or "BEDLAM2").split(",") if x.strip()]
    out = []
    for n in names:
        key = n if n in REPOS else None
        if key is None:
            low = n.lower().replace("_", "").replace("-", "")
            for k in REPOS:
                if k.lower().replace("-", "").replace("2", "") == low.replace("2", ""):
                    key = k
                    break
            if key is None:
                key = n
        out.append(key)
        if both and not key.endswith("-depth") and f"{key}-depth" in REPOS:
            out.append(f"{key}-depth")
    # 去重保序
    seen, res = set(), []
    for k in out:
        if k in seen:
            continue
        seen.add(k)
        if k not in REPOS:
            sys.exit(f"❌ 不认识的 repo: {k}\n   可选: {', '.join(REPOS)}")
        res.append(k)
    return res


def print_overview(cfgs):
    print()
    print(f"{'repo':<18}{'顶层目录数':>10}   数据类型（该 repo 内可用的 --parts）")
    print("-" * 78)
    for repo, subs in cfgs.items():
        parts = sorted(set(PART_MAP.get(repo, {}).values()))
        print(f"{repo:<18}{len(subs):>10}   {', '.join(parts)}")
    print()
    print("各 repo 的 <顶层目录>/<数据类型>/ 映射:")
    for repo, subs in cfgs.items():
        print(f"  [{repo}]")
        for d, v in sorted(PART_MAP.get(repo, {}).items()):
            print(f"      {d:<16} → --parts {v}")
    print()
    print("提示: --parts 取值 " + " / ".join(sorted(set(
        v for m in PART_MAP.values() for v in m.values()))))

    # 有深度的目录集合 = 出现在任一 -depth repo 里的顶层目录
    depth_dirs = set()
    for repo, subs in cfgs.items():
        if repo.endswith("-depth"):
            depth_dirs |= set(subs)
    have_depth_info = bool(depth_dirs)
    if not have_depth_info:
        # 只看 RGB 侧时无法判断有无深度，退回用主 repo 的目录，只按相机运动分组
        for repo, subs in cfgs.items():
            if not repo.endswith("-depth"):
                depth_dirs |= set(subs)
    if not depth_dirs:
        print()
        return

    # 按 RATING 分档
    buckets = {"ok": [], "weak": [], "zero": [], "unknown": []}
    for d in sorted(depth_dirs):
        group, mag, rating, measured = motion_note(d)
        buckets[rating].append((d, group, mag, measured))
    usable, weak, zero_motion, unknown = (
        buckets["ok"], buckets["weak"], buckets["zero"], buckets["unknown"])

    head = f"📷 有深度的目录 {len(depth_dirs)} 个" if have_depth_info \
        else f"📷 目录 {len(depth_dirs)} 个（未加 --both，无法判断有无深度）"
    print()
    print(f"{head}，按相机运动分组：")
    print("-" * 78)
    print(f"  ✅ 有明确视差，可用于多视角前馈重建（{len(usable)} 个）")
    shown = 0
    for d, g, mag, measured in usable:
        # 66 个目录全量打印太长，实测过的必须列全，推断的最多列 6 个
        if not measured and shown >= 6:
            continue
        tag = "" if measured else "  【推断】"
        print(f"      {d:<44} {g:<12} {mag}{tag}")
        if not measured:
            shown += 1
    rest = len(usable) - shown - sum(1 for u in usable if u[3])
    if rest > 0:
        print(f"      …另有 {rest} 个目录省略（命名推断有运动，量级未实测）")
    if weak:
        print()
        print(f"  ⚠️ 视差偏小或量级待核，能用但需先验（{len(weak)} 个）")
        for d, g, mag, measured in weak:
            tag = "" if measured else "  【推断】"
            print(f"      {d:<44} {g:<12} {mag}{tag}")
    if zero_motion:
        print()
        print(f"  ❌ 仅旋转/零平移，零视差，不要用（{len(zero_motion)} 个）")
        for d, g, mag, measured in zero_motion:
            tag = "" if measured else "  【推断】"
            print(f"      {d:<44} {g:<12} {mag}{tag}")
    if unknown:
        print()
        print(f"  ❓ 命名看不出机位类型，用前须自己抽序列验（{len(unknown)} 个）")
        for d, g, mag, measured in unknown[:8]:
            print(f"      {d}")
        if len(unknown) > 8:
            print(f"      …另有 {len(unknown) - 8} 个，全量列表见 --repo <x> --list 输出")
    print()
    print("  说明：「实测」= 2026-12-08 读逐帧 meta 的 curPos（每目录前 40 序列全帧），")
    print("        数字是序列内相机位置极差 p50 / max，单位 cm；yaw 未列。")
    print("        ⚠️ 不要用 be_camera_animations.json 判运动：tracking 类那里面")
    print("           cameraroot/camera_local 全是 null，会测出 0 极差的假象。")
    print("        标【推断】的只按命名推测，用前先自己抽 1 个序列验一下。")
    if have_depth_info:
        print(f"        另注：{NO_DEPTH_HINT}")
    else:
        print("        另注：深度覆盖不易猜，选目录前建议加 --both 看一眼。")
    if CAMERA_MOTION["V1_ALL_ZERO_PARALLAX"]:
        print("        v1（BEDLAM）全库序列内也是零视差，只能做单目监督。")


def main():
    dl.setup_stdout()
    p = argparse.ArgumentParser(
        description="BEDLAM / BEDLAM2 选择性下载器（断点续传 + 进度条）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--repo", default="BEDLAM2",
                   help="BEDLAM / BEDLAM2 / BEDLAM-depth / BEDLAM2-depth，可逗号分隔（默认 BEDLAM2）")
    p.add_argument("--both", action="store_true", help="自动配对下载 <repo> + <repo>-depth")
    p.add_argument("--parts", default="gt",
                   help="下载哪类数据，逗号分隔：gt,rgb,depth,mask,mp4（默认 gt）")
    p.add_argument("--dirs", nargs="*", help="只下这些顶层目录（不给则全部）")
    p.add_argument("--max-bytes", type=float, default=None,
                   help="总量上限，支持 500G / 2T 写法（超了在列清单阶段就停）")
    p.add_argument("--out", help="输出根目录（默认 /data/sata/00950754/bedlam/<repo>）")
    p.add_argument("--list", action="store_true", help="只列出目录与数据类型，不下载")
    p.add_argument("--dry-run", action="store_true", help="列清单并统计总量后退出")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--retries", type=int, default=5)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--endpoint", default=os.environ.get("HF_ENDPOINT", "https://huggingface.co"))
    p.add_argument("--token")
    p.add_argument("--proxy", nargs="?", const="", default=None)
    p.add_argument("--insecure", action="store_true")
    p.add_argument("--refresh", action="store_true")
    p.add_argument("--plain", action="store_true")
    args = p.parse_args()

    parts = {PART_ALIAS.get(x.strip().lower(), x.strip().lower())
             for x in args.parts.split(",") if x.strip()}
    bad = parts - set(PART_ALIAS.values())
    if bad:
        sys.exit(f"❌ --parts 有未知取值: {bad}\n   可选: gt / rgb / depth / mask / mp4 / overview")

    max_bytes = None
    if args.max_bytes:
        max_bytes = parse_size_arg(args.max_bytes)

    repos = resolve_repos(args.repo, args.both)
    token = dl.find_token(args.token)

    # --list：只看目录结构，不下探到 tar（省上百次请求）
    if args.list:
        cfgs = {}
        for repo in repos:
            dl.REPO = REPOS[repo]
            client = BedlamHF(args.endpoint, token, args.proxy, args.timeout, args.insecure)
            try:
                subs = client.subdirs("")
            except dl.AuthError as e:
                sys.exit(f"❌ 无权访问 {repo}（{e}）\n   到 https://huggingface.co/datasets/{dl.REPO} 点 Agree，再确认 token。")
            cfgs[repo] = subs
            time.sleep(2)  # 镜像对连续请求会 429
        print_overview(cfgs)
        return 0

    grand = 0
    for repo in repos:
        dl.REPO = REPOS[repo]
        out = os.path.abspath(args.out or default_out_for(repo))
        print()
        print("=" * 62)
        print(f"[配置] repo     : {dl.REPO}")
        print(f"[配置] 目标目录 : {out}")
        print(f"[配置] 数据类型 : {sorted(parts)}")
        print(f"[配置] 目录     : {args.dirs if args.dirs else '全部'}")
        print(f"[配置] token    : {'***' + token[-4:] if token else '未设置（gated 会 401）'}")
        print("=" * 62)

        client = BedlamHF(args.endpoint, token, args.proxy, args.timeout, args.insecure)
        try:
            files = client.files_under("", parts, set(args.dirs) if args.dirs else None,
                                       budget=max_bytes)
        except dl.AuthError as e:
            sys.exit(f"❌ 无权访问（{e}）\n   1) 打开 https://huggingface.co/datasets/{dl.REPO} 点 Agree\n"
                     "   2) 确认 HF_TOKEN 是该账号的 read token")
        except (URLError, HTTPError, OSError) as e:
            sys.exit(f"❌ 拉清单失败: {e}")

        if not files:
            print(f"⚠️ {repo} 没有匹配 --parts {sorted(parts)} 的文件")
            continue

        total = sum(f["size"] for f in files)
        print(f"\n[清单] {len(files)} 个 tar / {dl.fmt_size(total)}")
        grand += total

        if args.dry_run:
            print("[dry-run] 不下载。")
            continue

        os.makedirs(out, exist_ok=True)
        free = dl.shutil.disk_usage(dl.nearest_existing(out)).free
        print(f"[空间] 可用 {dl.fmt_size(free)}")
        if free < total:
            sys.exit(f"❌ 空间不足：需要 {dl.fmt_size(total)}，可用 {dl.fmt_size(free)}")

        have = 0
        for f in files:
            final = os.path.join(out, *f["path"].split("/"))
            if os.path.exists(final) and os.path.getsize(final) == f["size"]:
                have += f["size"]
        print(f"[计划] 已完成 {dl.fmt_size(have)}，还需 {dl.fmt_size(total - have)}")

        if not token:
            print("⚠️ 未找到 HF token：gated 仓库需要 token。")

        ansi = (not args.plain) and dl.enable_ansi() and sys.stdout.isatty()
        ctx = dl.Ctx(out, client, args.jobs, args.retries, False, total, len(files))
        ctx.done_bytes = have
        panel = dl.Panel(1 + args.jobs, ansi)
        run_pool(ctx, files, panel, args.jobs)
        print(f"✅ {repo} 完成\n")

    if args.dry_run:
        print(f"\n[dry-run] 合计需下载 {dl.fmt_size(grand)}")
    return 0


def run_pool(ctx, files, panel, jobs):
    """与 14 的下载循环一致：线程池 + 面板刷新 + 401 立即中止。"""
    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(max_workers=jobs)
    stop = {"auth": None}

    def worker(item):
        if ctx.stopping.is_set():
            return
        try:
            dl.download_one(ctx, item)
        except dl.AuthError as e:
            stop["auth"] = str(e)
            ctx.stopping.set()
        except Exception as e:
            ctx.record_fail(item["path"], f"{type(e).__name__}: {e}")

    try:
        fs = [pool.submit(worker, it) for it in files]
        while not all(f.done() for f in fs):
            panel.render(ctx.lines())
            time.sleep(0.2)
            if stop["auth"]:
                break
    except KeyboardInterrupt:
        ctx.stopping.set()
        print("\n⚠️ 已中断，重跑同一命令即续传。")
    finally:
        pool.shutdown(wait=not stop["auth"], cancel_futures=True)
        panel.render(ctx.lines())
        panel.close()

    if stop["auth"]:
        sys.exit(f"❌ 下载过程中鉴权失败：{stop['auth']}\n"
                 f"   到 https://huggingface.co/datasets/{dl.REPO} 确认已 Agree。")


def parse_size_arg(v):
    """500G / 2T / 800M → 字节。"""
    s = str(v).strip().upper()
    mult = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30, "T": 1 << 40}
    if s and s[-1] in mult:
        return float(s[:-1]) * mult[s[-1]]
    return float(s)


if __name__ == "__main__":
    main()
