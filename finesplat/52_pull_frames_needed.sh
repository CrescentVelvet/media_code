#!/usr/bin/env bash
# 52 号：只拉评测真正需要的帧（ctx 6 + tgt 8 = 14 帧/场景）。
#
# 依据（2026-12-03 实测）：
#   fixture eval_ctx6_tgt8.json 给每个场景指定了 6 个 context 帧 + 8 个 target 帧，
#   共 14 帧；而完整 DL3DV 场景有 42~300 帧。
#   evaluate_stage1_native.py 的 load() 只按 context/target 索引取帧，其余帧不读。
#   → 拉全场景有 2/3 以上是白传。按需只拉 14 帧可把数据量降到 ~1/3。
#
# 为什么仍需 opencv_cameras.json：帧的 file_path / w2c / 内参都在里面，且评测器
# 会读整个 json 的 frames 长度做边界校验（frames 数必须 > max(ctx+tgt)）。
# 所以 json 必须完整（它只有几十 KB），只有 PNG 按需拉。
#
# 用法：
#   wsl -d Ubuntu2404 -- bash .../52_pull_frames_needed.sh
#   ... --views 6          # 默认，对应 eval_ctx6_tgt8.json
#   ... --retries 6
set -uo pipefail
HOST="${H100_HOST:-h100}"
SSH_KEY="${SSH_KEY:-/home/velvet/.ssh/id_ed25519_h100}"
R_SCENES="${R_SCENES:-/data/sata/00950754/dl3dv/dl3dv_480_fs/test}"
R_LIST="${R_LIST:-/data/00950754/code/media_code/finesplat/monitor31_scenes.txt}"
FS_REPO="${FS_REPO:-/home/velvet/repos/FineSplat}"
D_SCENES="${D_SCENES:-/home/velvet/datasets/dl3dv_480_fs/test}"
VIEWS=6
RETRIES=6

while [ $# -gt 0 ]; do
  case "$1" in
    --views)   VIEWS="${2:?}"; shift 2 ;;
    --retries) RETRIES="${2:?}"; shift 2 ;;
    -h|--help) sed -n '2,25p' "$0"; exit 0 ;;
    *)         echo "未知参数：$1" >&2; exit 2 ;;
  esac
done

SSH="ssh -n -i $SSH_KEY -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -o Compression=no"
log() { echo "[$(date '+%H:%M:%S')] $*"; }

FIXTURE="$FS_REPO/src/data/DL3DV/eval_ctx${VIEWS}_tgt8.json"
[ -f "$FIXTURE" ] || { echo "❌ 找不到 fixture: $FIXTURE"; exit 1; }

mkdir -p "$D_SCENES"
IDS=$($SSH "$HOST" "cat $R_LIST" | tr -d '\r')
TOTAL=$(echo "$IDS" | wc -l)
log "清单 $TOTAL 项，fixture ctx=$VIEWS"

TMPF=/tmp/.frameplan_$$
"${PY:-/home/velvet/miniconda3/envs/mvp/bin/python}" - "$FIXTURE" $IDS > "$TMPF" <<'PYEOF'
import json
import sys

fx = json.load(open(sys.argv[1], encoding="utf-8"))
for sid in sys.argv[2:]:
    info = fx.get(sid)
    if not info:
        print("%s\t" % sid)
        continue
    need = sorted(set(info["context"]) | set(info["target"]))
    print("%s\t%s" % (sid, ",".join(str(i) for i in need)))
PYEOF

OK=0; SKIP=0; FAIL=0; BAD=""
i=0
while IFS=$'\t' read -r sid frames; do
  i=$((i+1))
  dst="$D_SCENES/$sid"
  if [ -z "$frames" ]; then
    log "⚠️  ${sid:0:10} 不在 fixture，跳过"
    SKIP=$((SKIP+1)); continue
  fi
  # 需要哪些文件名：json 的 frames[idx].file_path 的 basename
  # 先确保 json 在本地（几十 KB）
  mkdir -p "$dst/images_8"
  if [ ! -f "$dst/opencv_cameras.json" ]; then
    a=1
    while [ "$a" -le "$RETRIES" ]; do
      if $SSH "$HOST" "cat $R_SCENES/$sid/opencv_cameras.json" > "$dst/opencv_cameras.json.tmp" 2>/dev/null \
         && [ -s "$dst/opencv_cameras.json.tmp" ]; then
        mv "$dst/opencv_cameras.json.tmp" "$dst/opencv_cameras.json"; break
      fi
      rm -f "$dst/opencv_cameras.json.tmp"; sleep $((a*2)); a=$((a+1))
    done
  fi
  [ -f "$dst/opencv_cameras.json" ] || { log "❌ ${sid:0:10} json 失败"; FAIL=$((FAIL+1)); BAD="$BAD $sid"; continue; }

  # 由 json + frames 列表算出要拉的文件名
  LIST=/tmp/.need_$sid
  "${PY:-/home/velvet/miniconda3/envs/mvp/bin/python}" - "$dst/opencv_cameras.json" "$frames" > "$LIST" <<'PYEOF'
import json
import os
import sys

d = json.load(open(sys.argv[1], encoding="utf-8"))
idx = [int(x) for x in sys.argv[2].split(",") if x != ""]
for i in idx:
    if i < len(d["frames"]):
        print(os.path.basename(d["frames"][i]["file_path"]))
PYEOF

  ndone=0; nneed=0
  while read -r fn; do
    [ -z "$fn" ] && continue
    nneed=$((nneed+1))
    # 清掉可能残留的半截文件（上次被中断时留下的 .tmp）
    [ -f "$dst/images_8/$fn.tmp" ] && rm -f "$dst/images_8/$fn.tmp"
    [ -s "$dst/images_8/$fn" ] && { ndone=$((ndone+1)); continue; }
    a=1
    while [ "$a" -le "$RETRIES" ]; do
      if $SSH "$HOST" "cat $R_SCENES/$sid/images_8/$fn" > "$dst/images_8/$fn.tmp" 2>/dev/null \
         && [ -s "$dst/images_8/$fn.tmp" ]; then
        mv "$dst/images_8/$fn.tmp" "$dst/images_8/$fn"; ndone=$((ndone+1)); break
      fi
      rm -f "$dst/images_8/$fn.tmp"; sleep $((a*2)); a=$((a+1))
    done
  done < "$LIST"
  rm -f "$LIST"

  printf "\r[%2d/%2d] %s  %d/%d 帧" "$i" "$TOTAL" "${sid:0:10}" "$ndone" "$nneed"
  if [ "$ndone" = "$nneed" ]; then OK=$((OK+1)); else FAIL=$((FAIL+1)); BAD="$BAD $sid"; fi
done < "$TMPF"
rm -f "$TMPF"
echo
log "完成 $OK / 跳过 $SKIP / 失败 $FAIL"
[ "$FAIL" -eq 0 ] || { echo "失败:$BAD" >&2; exit 1; }

echo "=== 数据总量"
du -sh "$D_SCENES" 2>/dev/null
