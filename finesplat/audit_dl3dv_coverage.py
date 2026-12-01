# -*- coding: utf-8 -*-
"""audit_dl3dv_coverage.py —— DL3DV 数据覆盖只读盘点（2026-12-02 执行计划「数据完整」关）。

不解压、不转换，只读取文件名与清单文本，输出：
  1. 各卷 zip 数量、与官方 FineSplat train 清单（10350）交集/缺少、test 混入；
  2. 官方 train/test 清单自身重复检查；MVP/2Xplat 清单与官方 train 的缺少/额外；
  3. 已转换目录（dl3dv_480_fs/train）现有覆盖与官方 train 的差距；
  4. zip 有效性抽查（仅读 central directory，不解压）。

用法（服务器）：
  python audit_dl3dv_coverage.py --raw-root .../DL3DV-ALL-480P \
      --converted .../dl3dv_480_fs --repo-finesplat .../FineSplat \
      --repo-mvp .../MVP --repo-2xplat .../2Xplat --json-out audit.json
"""
import argparse
import json
import pathlib
import sys
import zipfile


def read_list(path):
    """逐行读取 scene_id；返回 (ids 保序列表, 重复项列表)。空文件/缺失返回 ([], [])。

    行可以是裸 scene_id，也可以是 JSON 路径（MVP/2Xplat data_path 指向
    <scene>/opencv_cameras.json），此时取上级目录名作为 scene_id。
    """
    p = pathlib.Path(path)
    if not p.exists():
        return [], []
    ids, seen, dups = [], set(), []
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        pp = pathlib.PurePosixPath(s)
        sid = pp.parent.name if pp.suffix == ".json" else pp.stem
        if sid in seen:
            dups.append(sid)
        seen.add(sid)
        ids.append(sid)
    return ids, dups


def vol_stats(raw_root, vol, official_train, official_test):
    vdir = pathlib.Path(raw_root) / vol
    stats = {"volume": vol, "zips": 0, "bad_zip": [], "in_train": 0,
             "in_test": 0, "not_in_official": [], "missing_from_vol": []}
    if not vdir.is_dir():
        stats["error"] = "volume dir missing"
        return stats
    names = sorted(vdir.glob("*.zip"))
    ids = []
    for z in names:
        sid = z.stem
        ids.append(sid)
        if not zipfile.is_zipfile(z):
            stats["bad_zip"].append(sid)
        if sid in official_train:
            stats["in_train"] += 1
        elif sid in official_test:
            stats["in_test"] += 1
        else:
            stats["not_in_official"].append(sid)
    stats["zips"] = len(ids)
    stats["dup_zip_ids"] = sorted({s for s in ids if ids.count(s) > 1})
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", required=True)
    ap.add_argument("--converted", required=True, help="dl3dv_480_fs 目录")
    ap.add_argument("--repo-finesplat", required=True)
    ap.add_argument("--repo-mvp", required=True)
    ap.add_argument("--repo-2xplat", required=True)
    ap.add_argument("--volumes", default="1K,2K,3K,4K,5K,6K,7K,8K,9K,10K,11K")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    fs_data = pathlib.Path(args.repo_finesplat) / "src/data/DL3DV"
    train_ids, train_dups = read_list(fs_data / "train_scenes.txt")
    test_ids, test_dups = read_list(fs_data / "test_scenes.txt")
    mvp_ids, _ = read_list(pathlib.Path(args.repo_mvp) / "data/dl3dv_train.txt")
    x2_ids, _ = read_list(pathlib.Path(args.repo_2xplat) / "src/data/dl3dv_train.txt")

    train_set, test_set = set(train_ids), set(test_ids)
    report = {
        "official_train": {"count": len(train_ids), "unique": len(train_set),
                           "dups": train_dups},
        "official_test": {"count": len(test_ids), "unique": len(test_set),
                          "dups": test_dups},
        "train_test_overlap": sorted(train_set & test_set),
        "volumes": [],
    }
    for vol in args.volumes.split(","):
        report["volumes"].append(vol_stats(args.raw_root, vol, train_set, test_set))

    tot = {"zips": 0, "in_train": 0, "in_test": 0, "bad_zip": 0,
           "not_in_official": 0}
    extra_all, raw_union = [], set()
    for v in report["volumes"]:
        tot["zips"] += v.get("zips", 0)
        tot["in_train"] += v.get("in_train", 0)
        tot["in_test"] += v.get("in_test", 0)
        tot["bad_zip"] += len(v.get("bad_zip", []))
        tot["not_in_official"] += len(v.get("not_in_official", []))
        extra_all += v.get("not_in_official", [])
        for z in (pathlib.Path(args.raw_root) / v["volume"]).glob("*.zip"):
            raw_union.add(z.stem)
    report["raw_totals"] = tot
    # 官方 train 全局缺口 = 官方 train − 全卷 zip 并集
    gap = sorted(train_set - raw_union)
    report["train_missing_in_raw"] = {"count": len(gap), "sample": gap[:10]}

    conv = pathlib.Path(args.converted)
    conv_train_dir = conv / "train"
    conv_ids = sorted(p.name for p in conv_train_dir.iterdir()
                      if p.is_dir()) if conv_train_dir.is_dir() else []
    conv_list_ids, conv_list_dups = read_list(conv / "train_scenes.txt")
    report["converted"] = {
        "scene_dirs": len(conv_ids),
        "train_scenes_txt": len(conv_list_ids),
        "train_scenes_txt_dups": conv_list_dups,
        "dirs_not_in_official_train": sorted(set(conv_ids) - train_set),
        "official_train_not_converted_count": len(train_set - set(conv_ids)),
        "official_test_mixed_in_dirs": sorted(set(conv_ids) & test_set),
        "official_train_not_converted_sample":
            sorted(train_set - set(conv_ids))[:10],
    }

    def list_vs(name, ids):
        s = set(ids)
        return {name: {"count": len(ids), "unique": len(s),
                       "missing_vs_official_train": len(train_set - s),
                       "extra_vs_official_train_sample":
                           sorted(s - train_set)[:5],
                       "extra_count": len(s - train_set)}}

    report.update(list_vs("mvp_list", mvp_ids))
    report.update(list_vs("x2plat_list", x2_ids))

    print("== DL3DV 覆盖只读盘点 ==")
    print(f"官方 train {len(train_ids)}（重复 {len(train_dups)}）/ "
          f"test {len(test_ids)}（重复 {len(test_dups)}）/ "
          f"train∩test {len(report['train_test_overlap'])}")
    print(f"raw 全卷 zip 合计 {tot['zips']}，其中官方 train 命中 {tot['in_train']}、"
          f"test 混入 {tot['in_test']}、不在官方清单 {tot['not_in_official']}、"
          f"坏 zip {tot['bad_zip']}")
    print(f"官方 train 在 raw 缺口 {report['train_missing_in_raw']['count']}，"
          f"示例 {report['train_missing_in_raw']['sample'][:5]}")
    c = report["converted"]
    print(f"已转换 scene 目录 {c['scene_dirs']}，train_scenes.txt {c['train_scenes_txt']}；"
          f"未转官方 train {c['official_train_not_converted_count']}；"
          f"test 混入 {len(c['official_test_mixed_in_dirs'])}")
    for v in report["volumes"]:
        print(f"  卷 {v['volume']}: zip {v.get('zips', 0)}, 命中 train "
              f"{v.get('in_train', 0)}, test 混入 {v.get('in_test', 0)}, "
              f"坏 zip {len(v.get('bad_zip', []))}")
    print(f"MVP 清单缺官方 train {report['mvp_list']['missing_vs_official_train']}；"
          f"2Xplat 缺 {report['x2plat_list']['missing_vs_official_train']}")

    if args.json_out:
        pathlib.Path(args.json_out).write_text(
            json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"JSON -> {args.json_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
