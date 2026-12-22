#!/usr/bin/env python3
"""68b_merge_split_zip.py — 把 `zip -s` 分卷（.z01 .z02 … .zip）合并成单个可被 python zipfile 打开的 zip。

为什么不能直接 cat：python zipfile 的判定在 **zip64 EOCD locator**（`PK\x06\x07`，CPython `_EndRecData64`）：
`diskno != 0 or disks > 1` 就报 `BadZipFile: zipfiles that span multiple disks are not supported`
（H100 razor 实测）。`zip -s` 分卷的最后一卷里 locator 的盘号 = 末卷序号、总卷数 = N。
官方 `zip -F` 做的事就是重算偏移并清掉这些多卷标记；分卷按序拼接后偏移本来就是对的，
所以只需把 locator 的盘号清 0、总卷数置 1（顺带清掉 zip64 EOCD / 经典 EOCD 里的盘号字段）。

用法：python3 68b_merge_split_zip.py --out t.zip t.z01 t.z02 t.zip
"""
import argparse
import os
import struct
import sys
import zipfile

EOCD = b"PK\x05\x06"      # 经典 EOCD：+34 盘号(2) +36 中央目录盘号(2)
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
    """把末尾 EOCD / zip64 EOCD 的盘号字段清零。返回改写的字段数。"""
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
        for off, fmt in ((34, "<H"), (36, "<H")):
            f.seek(base + off)
            if struct.unpack(fmt, f.read(2))[0] != 0:
                f.seek(base + off); f.write(struct.pack(fmt, 0)); n += 1
        # locator 固定紧挨在经典 EOCD 之前（20 字节）
        if i >= 20 and tail[i - 20:i - 16] == LOC64:
            base = tail_start + i - 20
            for off, val in ((4, 0), (16, 1)):
                f.seek(base + off)
                if struct.unpack("<I", f.read(4))[0] != val:
                    f.seek(base + off); f.write(struct.pack("<I", val)); n += 1
        j = tail.rfind(EOCD64, 0, i)
        if j >= 0:
            base = tail_start + j
            for off in (16, 20):
                f.seek(base + off)
                if struct.unpack("<I", f.read(4))[0] != 0:
                    f.seek(base + off); f.write(struct.pack("<I", 0)); n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("parts", nargs="+")
    a = ap.parse_args()
    merge(a.parts, a.out)
    n = patch_disk_numbers(a.out)
    with zipfile.ZipFile(a.out) as zf:
        cnt = len(zf.namelist())
    print(f"✅ 合并 {len(a.parts)} 卷 → {a.out}  {os.path.getsize(a.out)/1e9:.1f} GB  清零盘号字段 {n} 处  条目 {cnt}")


if __name__ == "__main__":
    sys.exit(main())
