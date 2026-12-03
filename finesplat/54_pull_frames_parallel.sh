#!/usr/bin/env bash
# 54 号：多路并行拉场景帧（每个并行槽负责一个完整场景）。
#
# 依据：53 号单连接串行，一个场景约 4 分钟（14 帧共 ~900KB，时间几乎全在
# SSH/TCP 往返）。这类"延迟主导、字节极小"的传输，**并发多个独立连接**能
# 线性提速（与 46 号分块并行同理，但这里按场景切分更自然）。
#
# 幂等：已完整场景跳过。每次运行都会重扫，中断后重跑即续。
#
# 用法：
#   wsl -d Ubuntu2404 -- bash .../54_pull_frames_parallel.sh
#   ... --jobs 6 --views 6
set -uo pipefail
HOST="${H100_HOST:-h100}"
SSH_KEY="${SSH_KEY:-/home/velvet/.ssh/id_ed25519_h100}"
R_SCENES="${R_SCENES:-/data/sata/00950754/dl3dv/dl3dv_480_fs/test}"
R_LIST="${R_LIST:-/data/00950754/code/media_code/finesplat/monitor31_scenes.txt}"
FS_REPO="${FS_REPO:-/home/velvet/repos/FineSplat}"
D_SCENES="${D_SCENES:-/home/velvet/datasets/dl3dv_480_fs/test}"
PY="${PY:-/home/velvet/miniconda3/envs/mvp/bin/python}"
VIEWS=6
JOBS=6
RETRIES=5

while [ $# -gt 0 ]; do
  case "$1" in
    --jobs)  JOBS="${2:?}"; shift 2 ;;
    --views) VIEWS="${2:?}"; shift 2 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *)       echo "未知参数：$1" >&2; exit 2 ;;
  esac
done

SSH="ssh -n -i $SSH_KEY -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=10 -o ServerAliveCountMax=3 -o Compression=no"
log() { echo "[$(date '+%H:%M:%S')] $*"; }

FIXTURE="$FS_REPO/src/data/DL3DV/eval_ctx${VIEWS}_tgt8.json"
[ -f "$FIXTURE" ] || { echo "❌ 缺 fixture $FIXTURE"; exit 1; }
mkdir -p "$D_SCENES"
IDS=$($SSH "$HOST" "cat $R_LIST" | tr -d '\r')
TOTAL=$(echo "$IDS" | wc -l)
log "清单 $TOTAL 项，并发 $JOBS，ctx=$VIEWS"

# 单场景处理（在子进程里跑）
pull_scene() {
  local sid="$1"
  local dst="$D_SCENES/$sid"
  local tmp="$D_SCENES/.infl_$sid"

  local need
  need=$("$PY" - "$FIXTURE" "$sid" <<'PYEOF'
import json
import sys
fx = json.load(open(sys.argv[1], encoding="utf-8"))
info = fx.get(sys.argv[2])
print(",".join(str(x) for x in sorted(set(info["context"]) | set(info["target"])))
      if info else "")
PYEOF
)
  [ -z "$need" ] && { echo "SKIP_NOTINFIX $sid"; return 0; }

  # 先确保 json。**必须校验可解析**：`cat` 被中断会留下恰为 32KB 整数倍的截断
  # 文件（实测 size=32768），评测到 load() 阶段才炸 JSONDecodeError。
  if [ ! -f "$dst/opencv_cameras.json" ] || ! "$PY" -c "
import json,sys
json.load(open(sys.argv[1], encoding='utf-8'))
" "$dst/opencv_cameras.json" 2>/dev/null; then
    mkdir -p "$dst/images_8"
    rm -f "$dst/opencv_cameras.json"
    local ja=1
    while [ "$ja" -le 3 ]; do
      $SSH "$HOST" "cat $R_SCENES/$sid/opencv_cameras.json" > "$dst/opencv_cameras.json.tmp" 2>/dev/null
      if "$PY" -c "
import json,sys
json.load(open(sys.argv[1], encoding='utf-8'))
" "$dst/opencv_cameras.json.tmp" 2>/dev/null; then
        mv "$dst/opencv_cameras.json.tmp" "$dst/opencv_cameras.json"
        break
      fi
      rm -f "$dst/opencv_cameras.json.tmp"
      ja=$((ja+1)); sleep $((ja*2))
    done
    [ -f "$dst/opencv_cameras.json" ] || return 1
  fi

  local a=1
  while [ "$a" -le "$RETRIES" ]; do
    local fnames
    fnames=$("$PY" - "$dst/opencv_cameras.json" "$need" "$dst/images_8" <<'PYEOF'
import json
import os
import sys

d = json.load(open(sys.argv[1], encoding="utf-8"))
idx = [int(x) for x in sys.argv[2].split(",") if x]
im = sys.argv[3]
out = []
for i in idx:
    if i >= len(d["frames"]):
        continue
    fn = os.path.basename(d["frames"][i]["file_path"])
    p = os.path.join(im, fn)
    if not (os.path.isfile(p) and os.path.getsize(p) > 0):
        out.append(fn)
print(" ".join(out))
PYEOF
)
    [ -z "$fnames" ] && return 0

    rm -rf "$tmp"; mkdir -p "$tmp"
    if $SSH "$HOST" "cd $R_SCENES/$sid/images_8 && tar -cf - $fnames 2>/dev/null" \
         | tar -xf - -C "$tmp" 2>/dev/null; then
      mv -f "$tmp"/*.png "$dst/images_8/" 2>/dev/null
      rm -rf "$tmp"
      # 检验是否真的补齐
      local left
      left=$("$PY" - "$dst/opencv_cameras.json" "$need" "$dst/images_8" <<'PYEOF'
import json
import os
import sys

d = json.load(open(sys.argv[1], encoding="utf-8"))
idx = [int(x) for x in sys.argv[2].split(",") if x]
im = sys.argv[3]
n = 0
for i in idx:
    if i >= len(d["frames"]):
        continue
    fn = os.path.basename(d["frames"][i]["file_path"])
    p = os.path.join(im, fn)
    if not (os.path.isfile(p) and os.path.getsize(p) > 0):
        n += 1
print(n)
PYEOF
)
      [ "$left" = "0" ] && return 0
    fi
    rm -rf "$tmp"; sleep $((a*3)); a=$((a+1))
  done
  return 1
}

# ---- 并发调度 ----
FAILED=/tmp/.failed_$$
: > "$FAILED"
pids=""
running=0
for sid in $IDS; do
  ( pull_scene "$sid" || echo "$sid" >> "$FAILED" ) &
  running=$((running+1))
  if [ "$running" -ge "$JOBS" ]; then
    wait -n 2>/dev/null
    running=$((running-1))
  fi
done
wait

NF=$(wc -l < "$FAILED" 2>/dev/null || echo 0)
GOT=$("$PY" - "$D_SCENES" "$FIXTURE" <<'PYEOF'
import json
import os
import sys

base, fix = sys.argv[1], sys.argv[2]
fx = json.load(open(fix, encoding="utf-8"))
ok = 0
for sid in os.listdir(base):
    p = os.path.join(base, sid)
    if not os.path.isdir(p) or sid.startswith("."):
        continue
    j = os.path.join(p, "opencv_cameras.json")
    if not os.path.isfile(j) or sid not in fx:
        continue
    d = json.load(open(j, encoding="utf-8"))
    idx = sorted(set(fx[sid]["context"]) | set(fx[sid]["target"]))
    im = os.path.join(p, "images_8")
    if all(os.path.isfile(os.path.join(im, os.path.basename(d["frames"][i]["file_path"])))
           and os.path.getsize(os.path.join(im, os.path.basename(d["frames"][i]["file_path"]))) > 0
           for i in idx if i < len(d["frames"])):
        ok += 1
print(ok)
PYEOF
)
log "完整场景 $GOT/$TOTAL，失败 $NF"
[ "$NF" -gt 0 ] && { echo "失败清单:"; cat "$FAILED"; }
rm -f "$FAILED"
du -sh "$D_SCENES" 2>/dev/null
[ "$GOT" = "$TOTAL" ] && log "🎉 全部就位" || log "重跑本脚本续传"
