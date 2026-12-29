#!/usr/bin/env bash
# 68 号：WildRGB-D 分卷 zip（.z01 .z02 … .zip）→ 合并 → 解压 → 删分卷。
#
# 官方 download.py 用 `zip -F` + `unzip`；节点没有这两个工具（无 sudo），这里用
# 68b（按序拼接 + 清掉 zip64 EOCD locator 的多卷标记）+ python zipfile。
# ⚠️ 直接 cat 不行：locator 里盘号≠0，zipfile 报 "zipfiles that span multiple disks"（razor 实测）。
#
# 前置：先用 14 号把分卷下到 $ROOT/parts/：
#   python3 canada_h100/14_download_dl3dv.py --repo hongchi/wildrgbd --repo-type model \
#       --out /data/sata/00950754/datasets/wildrgbd/parts --jobs 4 [--include '^bottle']
# 用法（可反复跑，已解压的类别自动跳过）：
#   bash canada_h100/68_wildrgbd_extract.sh              # 全部已下齐的类别
#   bash canada_h100/68_wildrgbd_extract.sh bottle cup   # 指定类别
#   KEEP_PARTS=1 bash …                                  # 解压后保留分卷（默认删）
# 体积：分卷共 3.37 TB，解压后约 4 TB；按类别逐个处理，峰值 ≈ 该类别 ×2。
# 产物：$ROOT/data/<category>/{scenes/scenes_<id>/{rgb,depth,mask?}/<frame>.png, metadata, cam_poses.txt}, types.json, nvs_list.json, camera_eval_list.json
set -uo pipefail
ROOT="${WR_ROOT:-/data/sata/00950754/datasets/wildrgbd}"
PARTS="$ROOT/parts"; OUT="$ROOT/data"; LOGD="$ROOT/logs"
mkdir -p "$OUT" "$LOGD"
# zip/unzip 从 <account_root>/envs/zipenv/bin 找（ROOT=<root>/datasets/wildrgbd，往上 4 层）
BASE4="$(cd "$ROOT/../../../.." 2>/dev/null && pwd)"
export ZIP_BIN="${ZIP_BIN:-$BASE4/envs/zipenv/bin/zip}"
UNZIP_BIN="${UNZIP_BIN:-$BASE4/envs/zipenv/bin/unzip}"
log() { echo "[$(date '+%F %T')] $*"; }
log "zip=$ZIP_BIN  unzip=$UNZIP_BIN"
cd "$PARTS" || { echo "❌ 缺 $PARTS"; exit 2; }

# 类别 = 去掉 .zNN/.zip 后缀的文件名集合
cats=$(ls | sed -E 's/\.(z[0-9]+|zip)$//' | sort -u)
[ $# -gt 0 ] && cats="$*"
for cat in $cats; do
  if [ -d "$OUT/$cat/scenes" ] || [ -d "$OUT/$cat/$cat/scenes" ]; then log "skip $cat（已解压）"; continue; fi
  # 分卷齐不齐：必须有 .zip，且 zNN 从 01 连续
  [ -f "$cat.zip" ] || { log "⏳ $cat：分卷未下齐（缺 $cat.zip），跳过"; continue; }
  parts=$(ls "$cat".z[0-9][0-9] "$cat".zip 2>/dev/null | sort)
  log "合并 $cat：$(echo "$parts" | wc -l) 个分卷 → $cat-full.zip"
  rm -f "$cat-full.zip"
  # 合并文件已在（上次清标记失败）→ 只清标记，不重复几十 GB 的拼接
  if [ -f "$cat-full.zip" ]; then
    python3 "$(dirname "$0")/68b_merge_split_zip.py" --out "$cat-full.zip" --patch-only \
      || { log "❌ 清标记失败 $cat（合并文件保留，可重试）"; continue; }
  else
    python3 "$(dirname "$0")/68b_merge_split_zip.py" --out "$cat-full.zip" $parts \
      || { log "❌ 合并失败 $cat（合并文件保留，修好后 --patch-only 重试，不再重拼）"; continue; }
  fi
  t0=$(date +%s)
  if [ -x "$UNZIP_BIN" ]; then
    # 有真 unzip 就用它（zip -s 0 产物 + unzip 是官方组合；python zipfile 兜底见下）
    ionice -c2 -n6 "$UNZIP_BIN" -q -o "$cat-full.zip" -d "$OUT/$cat" && [ -d "$OUT/$cat/scenes" ] && echo "  unzip ok" || { echo "  unzip FAILED"; false; }
  elif python3 - "$cat-full.zip" "$OUT" "$cat" <<'PY'
import sys, zipfile, os
zp, out, cat = sys.argv[1:4]
import os
# 不用 testzip()：它对分卷包里的目录条目也做 CRC，而目录无数据、CRC 可能非 0，会误报（razor 实测）。
# 改为逐文件解压——zipfile 读每个文件时自动校验 CRC，只有文件级错误才算失败。
n = f = 0; bad = []
with zipfile.ZipFile(zp) as zf:
    for i in zf.infolist():
        if i.is_dir():
            os.makedirs(os.path.join(out, i.filename), exist_ok=True)
            continue
        try:
            zf.extract(i, out); n += 1
        except Exception as e:
            f += 1; bad.append((i.filename, str(e)[:80]))
print(f"  files ok={n} failed={f}")
for b in bad[:5]:
    print("   BAD", b)
if f:
    raise SystemExit(f"{f} 个文件解压/CRC 失败")
if not os.path.isdir(os.path.join(out, cat, "scenes")):
    raise SystemExit(f"解压后缺 {cat}/scenes/")
PY
  then
    log "✅ $cat 解压完成 $(( $(date +%s) - t0 ))s → $OUT/$cat"
    rm -f "$cat-full.zip"
    [ "${KEEP_PARTS:-0}" = "1" ] || rm -f $parts
  else
    log "❌ $cat 解压失败，分卷与合并文件都保留（修好后 --patch-only 或重跑解压，不重拼）"
  fi
done
log "🎉 68 号结束：已解压类别 $(ls -d "$OUT"/*/ 2>/dev/null | wc -l) / 46"
