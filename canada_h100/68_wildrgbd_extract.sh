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
log() { echo "[$(date '+%F %T')] $*"; }
cd "$PARTS" || { echo "❌ 缺 $PARTS"; exit 2; }

# 类别 = 去掉 .zNN/.zip 后缀的文件名集合
cats=$(ls | sed -E 's/\.(z[0-9]+|zip)$//' | sort -u)
[ $# -gt 0 ] && cats="$*"
for cat in $cats; do
  if [ -d "$OUT/$cat/scenes" ]; then log "skip $cat（已解压）"; continue; fi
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
  if python3 - "$cat-full.zip" "$OUT" "$cat" <<'PY'
import sys, zipfile, os
zp, out, cat = sys.argv[1:4]
with zipfile.ZipFile(zp) as zf:
    names = zf.namelist()
    bad = zf.testzip()  # 读一遍 CRC，拼接错/分卷缺会在这里暴露
    if bad is not None:
        raise SystemExit(f"CRC 失败于 {bad}（分卷缺失或顺序错）")
    zf.extractall(out)
if not os.path.isdir(os.path.join(out, cat, "scenes")):
    raise SystemExit(f"解压后缺 {cat}/scenes/")
print(f"  ok {len(names)} entries")
PY
  then
    log "✅ $cat 解压完成 $(( $(date +%s) - t0 ))s → $OUT/$cat"
    rm -f "$cat-full.zip"
    [ "${KEEP_PARTS:-0}" = "1" ] || rm -f $parts
  else
    log "❌ $cat 解压失败，分卷保留在 $PARTS（重跑 14 号可校验/补下）"
    rm -f "$cat-full.zip"
  fi
done
log "🎉 68 号结束：已解压类别 $(ls -d "$OUT"/*/ 2>/dev/null | wc -l) / 46"
