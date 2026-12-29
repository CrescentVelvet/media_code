#!/usr/bin/env python3
"""68b_merge_split_zip.py — 把 `zip -s` 分卷（.z01 .z02 … .zip）合并成单个完整 zip。

🔴 2026-12-23 结论：**分卷不能靠「拼接 + 清标记」修好。** Info-ZIP 分卷中央目录里的 header_offset
不是按 z01→zip 拼接后的绝对位置写的（实测 CD 偏移 = 其余分卷总长 + 条目在本卷内位置 − 30），
清掉多卷标记后 zipfile 虽能打开，但绝大多数条目报 "Bad magic number for file header"。
正确做法就是官方的 `zip -s 0 <末卷>.zip --out <合并>`（或 `zip -FF`）：它重算全部偏移。
H100 上用 conda-forge 的 zip 装在 /data/00950754/envs/zipenv（无需 root）：
  conda create -y -p /data/00950754/envs/zipenv -c conda-forge zip unzip
本脚本：有 zip → 用 zip -s 0（8 GB 实测 6 s）；没有 → 退回 python 拼接 + 清标记（**只适用于 zipfile
能读的条目，不保证正确**，并给出警告）。

用法：python3 68b_merge_split_zip.py --out t.zip t.z01 t.z02 t.zip
      python3 68b_merge_split_zip.py --out t.zip --patch-only   # 合并文件已存在，只清标记（重试用）
环境变量 ZIP_BIN / UNZIP_BIN 可覆盖默认路径。
"""
import argparse
import os
import shutil
import struct
import subprocess
import sys
import zipfile

EOCD = b"PK\x05\x06"      # 经典 EOCD（22 字节）：+4 盘号(2) +6 中央目录盘号(2)
EOCD64 = b"PK\x06\x06"    # zip64 EOCD：+16 盘号(4) +20 中央目录盘号(4)
LOC64 = b"PK\x06\x07"     # zip64 EOCD locator：+4 盘号(4)  +16 总卷数(4)  ← zipfile 的判定点


def merge(parts, out):
    with open(out, "wb") as w:
        for p in parts:
            with open(p, "rb") as r:
                while True:
                    b = r.read(64 << 20)
                    if not b:
                        break
                    w.write(b)


def patch_disk_numbers(path):
    """把末尾 EOCD / zip64 EOCD locator 的盘号字段清零。返回改写的字段数。
    解析一律在已读入的尾部缓冲上做（H100 实测：对 95 GB 合并文件 seek+回读会越界抛 struct.error），
    只对确需修改的字段 seek 写入。"""
    size = os.path.getsize(path)
    n = 0
    with open(path, "r+b") as f:
        tail_start = max(0, size - (1 << 20))
        f.seek(tail_start)
        tail = f.read()
        i = tail.rfind(EOCD)
        if i < 0:
            raise SystemExit("❌ 找不到 EOCD（不是 zip？）")
        base = tail_start + i
        if i + 22 > len(tail):
            raise SystemExit("❌ EOCD 记录被截断（分卷不完整？）")
        for off in (4, 6):   # 盘号 / 中央目录所在盘号（记录仅 22 字节，之前误写 +34/+36 已越界）
            if struct.unpack("<H", tail[i + off:i + off + 2])[0] != 0:
                f.seek(base + off); f.write(struct.pack("<H", 0)); n += 1
        # locator 固定紧挨在经典 EOCD 之前（20 字节）
        if i >= 20 and tail[i - 20:i - 16] == LOC64:
            base = tail_start + i - 20
            for off, val in ((4, 0), (16, 1)):
                if struct.unpack("<I", tail[i - 20 + off:i - 16 + off])[0] != val:
                    f.seek(base + off); f.write(struct.pack("<I", val)); n += 1
        j = tail.rfind(EOCD64, 0, i)
        if j >= 0 and j + 56 <= len(tail):
            base = tail_start + j
            for off in (16, 20):
                if struct.unpack("<I", tail[j + off:j + off + 4])[0] != 0:
                    f.seek(base + off); f.write(struct.pack("<I", 0)); n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--patch-only", action="store_true", help="跳过合并，只对已存在的 --out 清标记")
    ap.add_argument("parts", nargs="*")
    a = ap.parse_args()
    zip_bin = os.environ.get("ZIP_BIN", "")
    if not zip_bin:
        # 默认从 <account_root>/envs/zipenv/bin/zip 找（out 在 <root>/datasets/wildrgbd/parts/ 下）
        root4 = os.path.dirname(os.path.abspath(a.out))
        for _ in range(3):
            root4 = os.path.dirname(root4)
        for cand in (os.path.join(root4, "envs/zipenv/bin/zip"), shutil.which("zip") or ""):
            if cand and os.path.isfile(cand):
                zip_bin = cand
                break
    if not a.patch_only and zip_bin and os.path.isfile(zip_bin) and a.parts:
        # zip 自己按 .z01…zNN 读取同目录的分卷；--out 必须是另一个文件名
        last = [p for p in a.parts if p.endswith(".zip")]
        if last:
            if os.path.abspath(last[0]) == os.path.abspath(a.out):
                raise SystemExit("❌ --out 不能与末卷 .zip 同名")
            if os.path.exists(a.out):
                os.remove(a.out)
            r = subprocess.run([zip_bin, "-s", "0", last[0], "--out", a.out], capture_output=True, text=True)
            if r.returncode != 0:
                raise SystemExit(f"❌ zip -s 0 失败 rc={r.returncode}: {r.stderr[-300:]}")
            with zipfile.ZipFile(a.out) as zf:
                n = len(zf.namelist())
            print(f"✅ zip -s 0 合并 {len(a.parts)} 卷 → {a.out}  {os.path.getsize(a.out)/1e9:.1f} GB  条目 {n}")
            return 0
    if not a.patch_only:
        print("⚠️  未找到 zip 二进制，退回 python 拼接 + 清标记：分卷偏移不会重算，解压很可能失败（见 docstring）", file=sys.stderr)
    if not a.patch_only:
        if not a.parts:
            raise SystemExit("❌ 需要 parts（或 --patch-only）")
        merge(a.parts, a.out)
    elif not os.path.isfile(a.out):
        raise SystemExit(f"❌ --patch-only 但 {a.out} 不存在")
    n = patch_disk_numbers(a.out)
    with zipfile.ZipFile(a.out) as zf:
        cnt = len(zf.namelist())
    print(f"✅ 合并 {len(a.parts)} 卷 → {a.out}  {os.path.getsize(a.out)/1e9:.1f} GB  清零盘号字段 {n} 处  条目 {cnt}")


if __name__ == "__main__":
    sys.exit(main())
