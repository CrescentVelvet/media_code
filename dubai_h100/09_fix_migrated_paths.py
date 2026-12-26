#!/usr/bin/env python3
"""把账号目录迁移前写死的旧路径，批量改为迁移后的目录（dubai_h100 专用，一次性运维工具）。

背景：2026-12-23 管理员把 /data/00950754 与 /data/sata/00950754 迁到新目录，且不建软链接。转换产物的 json
（file_path / depth_path / bg_path）、训练清单 txt、yaml 里都是旧绝对路径，加载器按绝对路径读文件会直接报不存在。
本脚本只做字节级字符串替换，其余内容（缩进、换行、编码）原样保留。

用法（服务器登录节点）：
  python dubai_h100/09_fix_migrated_paths.py --root "$DATA_SATA/datasets" --root "$DATA_SATA/dl3dv"            # dry-run：只统计
  python dubai_h100/09_fix_migrated_paths.py --root ... --apply --backup-dir "$DATA_SATA/_path_fix_backup_$(date +%Y%m%d)"
  # 迁到共享目录后，对共享目录里的副本改路径（可多次 --map；先写更长的前缀）：
  python dubai_h100/09_fix_migrated_paths.py --root "$SHARE_ROOT/datasets" \
      --map "/data/sata/hq-gsced-sc/hq_gsced_sc_qm54ret4/=$SHARE_ROOT/" --map "/data/hq-gsced-sc/hq_gsced_sc_qm54ret4/=$SHARE_ROOT/" --apply --backup-dir "$SHARE_ROOT/_path_fix_backup"

Env（与 _env.sh 同名，未设则用本机默认）：
  DATA_SSD, DATA_SATA
"""
import argparse
import os
import shutil
import sys
import time

DATA_SSD = os.environ.get("DATA_SSD", "/data/hq-gsced-sc/hq_gsced_sc_qm54ret4")
DATA_SATA = os.environ.get("DATA_SATA", "/data/sata/hq-gsced-sc/hq_gsced_sc_qm54ret4")
EXTS = (".json", ".txt", ".yaml", ".yml", ".csv")


def main() -> int:
    ap = argparse.ArgumentParser(description="迁移后旧路径批量改写（默认 dry-run）")
    ap.add_argument("--root", action="append", required=True, help="要扫描的目录，可重复")
    ap.add_argument("--apply", action="store_true", help="真正改写；默认只统计")
    ap.add_argument("--backup-dir", default="", help="--apply 时必填：被改文件的原件按相对路径复制到这里")
    ap.add_argument("--map", action="append", default=[], help="OLD=NEW 路径前缀映射，可重复；给了就不再用默认的两条规则")
    a = ap.parse_args()
    if a.apply and not a.backup_dir:
        sys.exit("❌ --apply 必须同时给 --backup-dir")
    if a.map:
        RULES = []
        for m in a.map:
            if "=" not in m:
                sys.exit(f"❌ --map 要写成 OLD=NEW：{m}")
            old, new = m.split("=", 1)
            RULES.append((old.rstrip("/").encode() + b"/", new.rstrip("/").encode() + b"/"))
        RULES.sort(key=lambda r: -len(r[0]))   # 先替换更长的前缀，避免前缀互相吞并
    else:
        # 默认规则：迁移前旧账号目录 → 迁移后的本地目录；先替换更长的 sata 前缀
        RULES = [
            (b"/data/sata/00950754/", DATA_SATA.rstrip("/").encode() + b"/"),
            (b"/data/00950754/", DATA_SSD.rstrip("/").encode() + b"/"),
        ]
    if a.apply and not os.path.isdir(a.backup_dir):
        os.makedirs(a.backup_dir, exist_ok=True)

    tot_files = tot_hit = tot_rep = 0
    t0 = time.time()
    for root in a.root:
        root = os.path.abspath(root)
        if not os.path.isdir(root):
            print(f"⚠️  跳过不存在的目录: {root}")
            continue
        n_files = n_hit = n_rep = n_err = 0
        for dp, _, fns in os.walk(root):
            for fn in fns:
                if not fn.endswith(EXTS):
                    continue
                p = os.path.join(dp, fn)
                n_files += 1
                try:
                    with open(p, "rb") as f:
                        raw = f.read()
                    hits = sum(raw.count(old) for old, _ in RULES)
                    if not hits:
                        continue
                    n_hit += 1
                    n_rep += hits
                    if a.apply:
                        rel = os.path.relpath(p, root)
                        dst = os.path.join(a.backup_dir, os.path.basename(root), rel)
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        shutil.copy2(p, dst)
                        new = raw
                        for old, rep in RULES:
                            new = new.replace(old, rep)
                        tmp = p + ".pathfix.tmp"
                        with open(tmp, "wb") as f:
                            f.write(new)
                        os.replace(tmp, p)
                except Exception as e:  # noqa: BLE001 —— 单个文件失败不中断整批，但要报出来
                    n_err += 1
                    print(f"  ❌ {p}: {type(e).__name__}: {e}")
        print(f"{'✅ 已改写' if a.apply else '🔍 dry-run'}  {root}\n"
              f"   文本文件 {n_files}  含旧路径 {n_hit}  替换处 {n_rep}  失败 {n_err}")
        tot_files += n_files; tot_hit += n_hit; tot_rep += n_rep
    print(f"{'🎉' if a.apply else '🔍'} 合计：含旧路径文件 {tot_hit} / {tot_files}，替换 {tot_rep} 处，用时 {time.time() - t0:.0f}s"
          + (f"\n   备份：{a.backup_dir}" if a.apply else "\n   这是 dry-run；确认数字后加 --apply --backup-dir <目录> 执行"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
