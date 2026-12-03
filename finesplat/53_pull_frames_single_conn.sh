#!/usr/bin/env bash
# 53 号：按需拉评测帧（单场景单连接，服务端批量打包）。
#
# 为什么要改：52 号每帧建一次 SSH 连接，14 帧 = 14 次握手。在 147ms RTT 下
# 每次握手 10~20s，一个场景要 4 分钟，31 个场景近 2 小时。而 14 帧总共才
# ~900KB —— 时间几乎全花在握手上，不是带宽。
#
# 本脚本：每场景**一次**连接，服务端把 14 帧打成一个 tar 流出来，本机解开。
# 一个场景应该 10~30s。
#
# 幂等：已完整的场景跳过；残留 .tmp 自动清理。
set -uo pipefail
HOST="${H100_HOST:-h100}"
SSH_KEY="${SSH_KEY:-/home/velvet/.ssh/id_ed25519_h100}"
R_SCENES="${R_SCENES:-/data/sata/00950754/dl3dv/dl3dv_480_fs/test}"
R_LIST="${R_LIST:-/data/00950754/code/media_code/finesplat/monitor31_scenes.txt}"
FS_REPO="${FS_REPO:-/home/velvet/repos/FineSplat}"
D_SCENES="${D_SCENES:-/home/velvet/datasets/dl3dv_480_fs/test}"
PY="${PY:-/home/velvet/miniconda3/envs/mvp/bin/python}"
VIEWS=6
RETRIES=5

while [ $# -gt 0 ]; do
  case "$1" in
    --views)   VIEWS="${2:?}"; shift 2 ;;
    --retries) RETRIES="${2:?}"; shift 2 ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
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
log "清单 $TOTAL 项，ctx=$VIEWS"

OK=0; SKIP=0; FAIL=0; BAD=""
i=0
for sid in $IDS; do
  i=$((i+1))
  dst="$D_SCENES/$sid"

  # 需要哪些帧（由 fixture 决定）
  NEED=$("$PY" - "$FIXTURE" "$sid" <<'PYEOF'
import json
import sys
fx = json.load(open(sys.argv[1], encoding="utf-8"))
info = fx.get(sys.argv[2])
if not info:
    print("")
else:
    print(",".join(str(x) for x in sorted(set(info["context"]) | set(info["target"]))))
PYEOF
)
  if [ -z "$NEED" ]; then
    log "⚠️  ${sid:0:10} 不在 fixture"; SKIP=$((SKIP+1)); continue
  fi

  # 已完整则跳过（按 json 里对应 frame 文件名逐个判）
  if [ -f "$dst/opencv_cameras.json" ]; then
    MISS=$("$PY" - "$dst/opencv_cameras.json" "$NEED" "$dst/images_8" <<'PYEOF'
import json
import os
import sys

d = json.load(open(sys.argv[1], encoding="utf-8"))
idx = [int(x) for x in sys.argv[2].split(",") if x]
im = sys.argv[3]
miss = []
for i in idx:
    if i >= len(d["frames"]):
        continue
    fn = os.path.basename(d["frames"][i]["file_path"])
    if not (os.path.isfile(os.path.join(im, fn))
            and os.path.getsize(os.path.join(im, fn)) > 0):
        miss.append(fn)
print(" ".join(miss))
PYEOF
)
    if [ -z "$MISS" ]; then
      SKIP=$((SKIP+1)); printf "\r[%2d/%2d] ⏭️  %s" "$i" "$TOTAL" "${sid:0:10}"; continue
    fi
  else
    MISS="__ALL__"
  fi

  printf "\r[%2d/%2d] ⬇️  %s ..." "$i" "$TOTAL" "${sid:0:10}"

  # 单连接：取 json + 所需帧，服务端打包
  a=1; done_ok=0
  while [ "$a" -le "$RETRIES" ]; do
    TMP="$D_SCENES/.infl_$sid"
    rm -rf "$TMP"; mkdir -p "$TMP"
    # 服务端先把要发的文件名算出来，再 tar 这些文件
    REMOTE_CMD="cd $R_SCENES/$sid && cat opencv_cameras.json > /dev/null 2>&1 && \
      FILES=\$(printf '%s\n' opencv_cameras.json; \
        if [ '$MISS' = '__ALL__' ]; then \
          printf '%s\n' $NEED | while read k; do :; done; fi)
      true"
    # 直接用 python 在远端算文件名太绕，这里改成本地已知：先拉 json（若缺），再按 NEED 拉
    if [ ! -f "$dst/opencv_cameras.json" ]; then
      $SSH "$HOST" "cat $R_SCENES/$sid/opencv_cameras.json" > "$TMP/opencv_cameras.json" 2>/dev/null
      [ -s "$TMP/opencv_cameras.json" ] || { rm -rf "$TMP"; sleep $((a*3)); a=$((a+1)); continue; }
    else
      cp "$dst/opencv_cameras.json" "$TMP/opencv_cameras.json"
    fi
    # 由 json + NEED 算出缺失文件名
    FNAMES=$("$PY" - "$TMP/opencv_cameras.json" "$NEED" "$dst/images_8" <<'PYEOF'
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
    if not (os.path.isfile(os.path.join(im, fn))
            and os.path.getsize(os.path.join(im, fn)) > 0):
        out.append(fn)
print(" ".join(out))
PYEOF
)
    if [ -z "$FNAMES" ]; then
      mkdir -p "$dst/images_8"
      [ -f "$dst/opencv_cameras.json" ] || mv "$TMP/opencv_cameras.json" "$dst/opencv_cameras.json"
      rm -rf "$TMP"; done_ok=1; break
    fi
    # 一次连接拉全部：服务端 tar 这些 png
    if $SSH "$HOST" "cd $R_SCENES/$sid/images_8 && tar -cf - $FNAMES 2>/dev/null" \
         | tar -xf - -C "$TMP" 2>/dev/null; then
      mkdir -p "$dst/images_8"
      mv -f "$TMP"/*.png "$dst/images_8/" 2>/dev/null
      [ -f "$dst/opencv_cameras.json" ] || mv "$TMP/opencv_cameras.json" "$dst/opencv_cameras.json"
      rm -rf "$TMP"; done_ok=1; break
    fi
    rm -rf "$TMP"; sleep $((a*3)); a=$((a+1))
  done

  if [ "$done_ok" = "1" ]; then OK=$((OK+1)); else FAIL=$((FAIL+1)); BAD="$BAD $sid"; fi
done
echo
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
    if not os.path.isfile(j):
        continue
    info = fx.get(sid)
    if not info:
        continue
    d = json.load(open(j, encoding="utf-8"))
    idx = sorted(set(info["context"]) | set(info["target"]))
    im = os.path.join(p, "images_8")
    allok = all(
        os.path.isfile(os.path.join(im, os.path.basename(d["frames"][i]["file_path"])))
        and os.path.getsize(os.path.join(im, os.path.basename(d["frames"][i]["file_path"]))) > 0
        for i in idx if i < len(d["frames"]))
    if allok:
        ok += 1
print(ok)
PYEOF
)
log "新增完成 $OK / 跳过 $SKIP / 失败 $FAIL | 完整场景 $GOT/$TOTAL"
[ "$FAIL" -eq 0 ] || echo "失败:$BAD" >&2
du -sh "$D_SCENES" 2>/dev/null
