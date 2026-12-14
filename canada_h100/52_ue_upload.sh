#!/usr/bin/env bash
# 把 UE 渲染数据集上传到蓝区 H100（ca-uae / 迪拜）。
# **默认 UE-20261214-417组；传 91 组用 --src/--dest 显式指定（见末尾"历史数据集"）。**
#
# 在 **WSL** 里跑（Windows 侧没有 rsync）：
#   wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/canada_h100/52_ue_upload.sh --dry-run
#   wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/canada_h100/52_ue_upload.sh raw
#   wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/canada_h100/52_ue_upload.sh converted
#   wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/canada_h100/52_ue_upload.sh weights
#   wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/canada_h100/52_ue_upload.sh all
#
# 落点 SATA（峰哥 2026-12-09 定：数据进 SATA 110T 余 99T，SSD 只存训练权重）：
#   数据  /data/sata/00950754/datasets/ue_20261214_417/（DL3DV 同盘，HDD dataloader 既有惯例）
#   权重  /data/00950754/model/mvp/mvp.pt（SSD model/<algo>/ 惯例）
#
# ⚠️ **体积口径（2026-12-14 实测，逐文件 stat，非抽样）**
#   417 组全量           176.2 GB  = 164.1 GiB（Windows 属性页显示 164 GB）
#     其中 depths/       109.1 GiB  → 本脚本跳过
#     其中 *.exr          15.7 GiB  → 本脚本跳过（见下）
#   实际传输             **42.2 GB**
#   ⚠️ 别把本地目录大小直接当传输量：**Windows 属性页是 GiB、rsync 报 GB**，
#      同一个数会差 7.4%。报"传了多少"必须说明是哪个口径。
#
# 三段（可单独跑，默认 all 按 raw→converted→weights 顺序）：
#   raw        原始数据：images + cameras.json + info.json。
#              **跳过 depths/**：本轮纯 RGB，深度第二阶段用；需要时去掉 exclude 再跑一次 rsync
#              即增量补上（rsync 只补差异，不会重传已完成的）。
#              **跳过 *.exr**：case 根目录散落的 `FinalImage.*.exr` 是 UE 渲染残留，
#              `cameras.json` 一个都不引用，纯冗余。417 组 10 个 case 就占 15.7 GiB；
#              91 组当时漏排除，白传 11.8 GiB（约 6.5 h @ 500KB/s）——不要再犯。
#   converted  40/41/42 本机产物（opencv_cameras.json + ue_*.txt + ue_eval_views.json
#              + ue_manifest.json + ue_split_report.csv），几 MB，传进同一数据树。
#   weights    mvp.pt 初始权重（~965MB），远端已存在且大小一致则跳过（幂等）。
#
# 断点续传/重试/对拍机制与 13_rsync_dataset.sh 一致：
#   rsync 跳过「大小+mtime 一致」的已完成文件；--partial-dir 保留半截文件块级续传；
#   失败退避重试；收尾 dry-run 对拍，仍有待传条目退出码 5。
#
# 历史数据集（需要时显式指定，不与 417 组混）
#   91 组  --src /mnt/d/dataset/训练数据/UE-20261208-91组/ \
#          --dest /data/sata/00950754/datasets/ue_20261208_91/    （22 GB，已在蓝区）

set -uo pipefail

HOST="${H100_HOST:-69.48.159.15}"
USER_NAME="${H100_USER:-00950754}"
PORT="${H100_PORT:-22}"

SRC_DEFAULT="/mnt/d/dataset/训练数据/UE-20261214-417组/"
DEST_DEFAULT="/data/sata/00950754/datasets/ue_20261214_417/"
WEIGHT_SRC="$HOME/model/mvp/mvp.pt"
WEIGHT_DEST="/data/00950754/model/mvp/"

WIN_KEY="/mnt/c/Users/wangyufeng/.ssh/id_ed25519_h100"
WSL_KEY="$HOME/.ssh/id_ed25519_h100"

DRY_RUN=0
VERIFY=0
COMPRESS=1
WITH_DEPTHS=0
WITH_EXR=0
BW_LIMIT=""
RETRIES=5
STAGE="all"
SRC="$SRC_DEFAULT"
DEST="$DEST_DEFAULT"

usage() {
  awk 'NR>1 { if ($0 !~ /^#/) exit; sub(/^# ?/, ""); print }' "$0"
  cat <<'EOF'

参数：
  STAGE            raw | converted | weights | all（默认 all）
  --src PATH       本机源目录（默认 /mnt/d/dataset/训练数据/UE-20261214-417组/）
  --dest PATH      远端数据目录（默认 /data/sata/00950754/datasets/ue_20261214_417/）
  --with-depths    连 depths/ 一起传（默认跳过，+109 GiB；本轮纯 RGB 不需要）
  --with-exr       连 *.exr 一起传（默认跳过，+15.7 GiB；cameras.json 不引用，纯冗余）
  --dry-run        只列清单不传输（首次必跑，看清单和总大小）
  --verify         只对拍不传输：跳过传输，直接报还有多少条目未同步
  --bwlimit KBPS   限速（VPN 额度紧张时用，如 --bwlimit=8000 ≈ 64 Mbps）
  --no-compress    关闭 -z（JPG/PNG 已压缩，CPU 换不来带宽时用）
  --retries N      断线自动重试次数（默认 5）
  -h, --help       显示本帮助

体积参考（417 组实测）：全量 176.2 GB = 164.1 GiB；
  跳 depths + exr 后 **42.2 GB** 是实际传输量。注意 GiB≠GB（差 7.4%）。

退出码：0 成功；2 参数错误；3 远端空间不足；4 传输重试耗尽；5 对拍不一致。
EOF
}

die() { echo "❌ $1" >&2; exit "${2:-1}"; }
log() { echo "[$(date '+%H:%M:%S')] $*"; }

while [ $# -gt 0 ]; do
  case "$1" in
    raw|converted|weights|all) STAGE="$1"; shift ;;
    --src)          SRC="${2:?--src 需要路径}"; shift 2 ;;
    --dest)         DEST="${2:?--dest 需要路径}"; shift 2 ;;
    --dry-run)      DRY_RUN=1; shift ;;
    --verify)       VERIFY=1; shift ;;
    --bwlimit)      BW_LIMIT="${2:?--bwlimit 需要数值}"; shift 2 ;;
    --with-depths)  WITH_DEPTHS=1; shift ;;
    --with-exr)     WITH_EXR=1; shift ;;
    --no-compress)  COMPRESS=0; shift ;;
    --retries)      RETRIES="${2:?--retries 需要数值}"; shift 2 ;;
    -h|--help)      usage; exit 0 ;;
    *)              echo "未知参数：$1" >&2; usage >&2; exit 2 ;;
  esac
done

command -v rsync >/dev/null || die "找不到 rsync。本脚本要在 WSL 里跑：wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/canada_h100/52_ue_upload.sh ..." 2
command -v ssh   >/dev/null || die "找不到 ssh" 2
case "$RETRIES" in ''|*[!0-9]*) die "--retries 必须是正整数，收到 '$RETRIES'" 2 ;; esac
[ -d "$SRC" ] || die "源目录不存在：$SRC" 2

# 源目录/目标目录末尾统一补斜杠（13 号教训：否则远端多出一层同名目录）
case "$SRC" in */) ;; *) SRC="$SRC/" ;; esac
case "$DEST" in */) ;; *) DEST="$DEST/" ;; esac

# ---------- SSH 准备（Windows 私钥拷到 WSL 家目录 chmod 600，同 13 号） ----------
if [ ! -f "$WSL_KEY" ]; then
  [ -f "$WIN_KEY" ] || die "找不到私钥 $WIN_KEY，也没有 $WSL_KEY" 2
  mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
  cp "$WIN_KEY" "$WSL_KEY" && chmod 600 "$WSL_KEY" || die "复制私钥到 WSL 失败"
  log "已把 Windows 私钥复制到 $WSL_KEY（chmod 600）"
fi

SSH_CMD="ssh -p $PORT -i $WSL_KEY -o IdentitiesOnly=yes"
SSH_CMD="$SSH_CMD -o StrictHostKeyChecking=accept-new -o ServerAliveInterval=30 -o ServerAliveCountMax=6"
SSH_CMD="$SSH_CMD -o ConnectTimeout=20 -o Compression=no"
REMOTE="$USER_NAME@$HOST"

log "目标：$REMOTE:$DEST（stage=$STAGE）"

# ---------- 远端预检：连得上、建目录、空间够 ----------
# ⚠️ 体积必须按**与 rsync 完全相同的排除规则**算，否则预估时间会错。
#    旧版用 `du -sb --exclude='depths'`：① 漏算 *.exr 的 15.7 GiB；
#    ② GNU du 的 --exclude 只匹配 basename，写 'depths' 在别的目录名含 depths 时会误伤。
#    这里改用 find 显式 prune，规则与 RSYNC 的 --exclude 一一对应。
measure_bytes() {
  find "$SRC" \
    \( -name 'depths' -type d \) -prune -o \
    \( -name '*.exr' -type f \) -prune -o \
    \( -name '*.npy' -type f \) -prune -o \
    -type f -printf '%s\n' 2>/dev/null | awk '{t+=$1} END{printf "%d", t+0}'
}
# 按开关放宽：--with-depths / --with-exr 时把对应项从 prune 里去掉
# ⚠️ 这里重建函数而不是"数组模式替换"：后者对含引号的 pattern 不可靠，实测会残留空串。
if [ "$WITH_DEPTHS" -eq 1 ] || [ "$WITH_EXR" -eq 1 ]; then
  measure_bytes() {
    local args=()
    if [ "$WITH_DEPTHS" -eq 0 ]; then args+=(\( -name 'depths' -type d \) -prune -o); fi
    if [ "$WITH_EXR"    -eq 0 ]; then args+=(\( -name '*.exr'  -type f \) -prune -o); fi
    args+=(\( -name '*.npy' -type f \) -prune -o)
    find "$SRC" "${args[@]}" -type f -printf '%s\n' 2>/dev/null \
      | awk '{t+=$1} END{printf "%d", t+0}'
  }
fi

log "正在统计源目录体积（/mnt/d 上逐文件 stat，40 GB 级需 1~3 min）..."
LOCAL_BYTES=$(measure_bytes)
[ -n "${LOCAL_BYTES:-}" ] && [ "$LOCAL_BYTES" -gt 0 ] || die "无法统计源目录大小" 2
log "源目录：$SRC"
log "  待传 $(numfmt --to=si --suffix=B "$LOCAL_BYTES")（已排除:$([ "$WITH_DEPTHS" -eq 0 ] && printf ' depths/' || printf '')$([ "$WITH_EXR" -eq 0 ] && printf ' *.exr' || printf '') *.npy）"
# 反向提示：被排除的量，避免"我本地明明 164 GB 怎么只传 42 GB"的困惑
if [ "$WITH_DEPTHS" -eq 0 ] || [ "$WITH_EXR" -eq 0 ]; then
  ALL_BYTES=$(find "$SRC" -type f -printf '%s\n' 2>/dev/null | awk '{t+=$1} END{printf "%d", t+0}')
  SKIP_BYTES=$(( ALL_BYTES - LOCAL_BYTES ))
  ALL_GIB=$(awk -v b="$ALL_BYTES" 'BEGIN{printf "%.1f", b/1073741824}')
  log "  本地全量 $(numfmt --to=si --suffix=B "$ALL_BYTES")（≈${ALL_GIB} GiB = Windows 属性页显示值），本次跳过 $(numfmt --to=si --suffix=B "$SKIP_BYTES")"
fi

REMOTE_REPORT=$($SSH_CMD "$REMOTE" "mkdir -p '$DEST' && df -Pk '$DEST' | tail -1" 2>&1) \
  || die "ssh 连不上或无法建目录：\n$REMOTE_REPORT" 4
AVAIL_KB=$(echo "$REMOTE_REPORT" | awk '{print $4}')
AVAIL_BYTES=$(( AVAIL_KB * 1024 ))
log "远端可用：$(numfmt --to=si --suffix=B "$AVAIL_BYTES")"
if [ "$DRY_RUN" -eq 0 ] && [ "$VERIFY" -eq 0 ] && [ "$AVAIL_BYTES" -lt "$LOCAL_BYTES" ]; then
  echo "❌ 远端空间不足：需要 $(numfmt --to=si --suffix=B "$LOCAL_BYTES")，可用 $(numfmt --to=si --suffix=B "$AVAIL_BYTES")" >&2
  exit 3
fi

# ---------- rsync 公共参数 ----------
RSYNC_BASE=(-a --human-readable --info=progress2,stats1 --partial --partial-dir=.rsync-partial
            --timeout=300 --exclude=.rsync-partial/ --exclude=.DS_Store --exclude=Thumbs.db)
[ "$COMPRESS" -eq 1 ] && RSYNC_BASE+=(-z)
[ -n "$BW_LIMIT" ] && RSYNC_BASE+=(--bwlimit="$BW_LIMIT")
[ "$DRY_RUN" -eq 1 ] && RSYNC_BASE+=(--dry-run)

run_stage() {
  # $1 = stage 名；$2.. = rsync 额外参数（exclude/include 规则）
  local name="$1"; shift
  log "📦 stage=$name 开始"
  ATTEMPT=0
  while :; do
    ATTEMPT=$((ATTEMPT + 1))
    rsync "${RSYNC_BASE[@]}" "$@" -e "$SSH_CMD" "$SRC" "$REMOTE:$DEST"
    RC=$?
    if [ "$RC" -eq 0 ]; then log "stage=$name rsync 正常结束"; break; fi
    if [ "$RC" -eq 24 ] || [ "$ATTEMPT" -ge "$RETRIES" ]; then
      die "stage=$name rsync 退出码 $RC，第 $ATTEMPT 次失败，停止" 4
    fi
    WAIT=$((ATTEMPT * 20))
    log "stage=$name rsync 退出码 $RC（网络类），${WAIT}s 后续传"
    sleep "$WAIT"
  done
}

verify_stage() {
  # 对拍：dry-run + itemize，数真正需要变更的条目；$1 = stage 名，$2.. = rsync 额外参数
  local name="$1"; shift
  LEFT=$(rsync "${RSYNC_BASE[@]}" "$@" --dry-run --itemize-changes -e "$SSH_CMD" \
          "$SRC" "$REMOTE:$DEST" 2>/dev/null | grep -cE '^(<f|>f|cd|\.f|hf)')
  if [ "$LEFT" -eq 0 ]; then
    log "✅ stage=$name 对拍一致，无待传文件"
    return 0
  fi
  echo "⚠️  stage=$name 仍有 $LEFT 个条目未同步，重跑本脚本继续续传" >&2
  return 5
}

RC_FINAL=0

# ---------- stage: raw（原始数据，跳过 depths + exr） ----------
# ⚠️ `--exclude='*.exr'` 必须在这里；91 组当时漏了，白传 11.8 GiB（约 6.5 h）。
#    417 组的 15.7 GiB exr 同样零引用。
# 用显式条件构造而非数组模式替换：后者在带引号的 pattern 上不可靠。
RAW_EXCL=()
[ "$WITH_DEPTHS" -eq 0 ] && RAW_EXCL+=(--exclude='depths/')
[ "$WITH_EXR"    -eq 0 ] && RAW_EXCL+=(--exclude='*.exr')
RAW_EXCL+=(--exclude='*.npy'
           --exclude='opencv_cameras.json' --exclude='ue_*.txt'
           --exclude='ue_eval_views.json' --exclude='ue_manifest.json' --exclude='ue_split_report.csv')
if [ "$STAGE" = "raw" ] || [ "$STAGE" = "all" ]; then
  if [ "$VERIFY" -eq 0 ]; then run_stage raw "${RAW_EXCL[@]}"; fi
  [ "$DRY_RUN" -eq 1 ] && [ "$VERIFY" -eq 0 ] && { log "dry-run 结束"; exit 0; }
  verify_stage raw "${RAW_EXCL[@]}" || RC_FINAL=$?
fi

# ---------- stage: converted（40/41/42 产物，只传白名单小文件） ----------
# 注意 --include='*/' 会连 depths/ 这类空目录一起建出来（本机 depths 只传目录名不传内容），
# 加 --exclude='depths/' 且置于 include 之前，避免远端出现几百个空 depths 壳。
CONV_INCL=(--exclude='depths/' --exclude='*.exr' --include='*/'
           --include='opencv_cameras.json' --include='ue_*.txt'
           --include='ue_eval_views.json' --include='ue_manifest.json'
           --include='ue_split_report.csv' --exclude='*')
if [ "$STAGE" = "converted" ] || [ "$STAGE" = "all" ]; then
  if [ "$VERIFY" -eq 0 ]; then run_stage converted "${CONV_INCL[@]}"; fi
  [ "$DRY_RUN" -eq 1 ] && [ "$VERIFY" -eq 0 ] && [ "$STAGE" != "all" ] && { log "dry-run 结束"; exit 0; }
  verify_stage converted "${CONV_INCL[@]}" || RC_FINAL=$?
fi

# ---------- stage: weights（mvp.pt 初始权重，幂等） ----------
if [ "$STAGE" = "weights" ] || [ "$STAGE" = "all" ]; then
  [ -f "$WEIGHT_SRC" ] || die "本机权重不存在：$WEIGHT_SRC" 2
  LOCAL_SZ=$(stat -c %s "$WEIGHT_SRC" 2>/dev/null || stat -f %z "$WEIGHT_SRC")
  REMOTE_SZ=$($SSH_CMD "$REMOTE" "mkdir -p '$WEIGHT_DEST' && stat -c %s '$WEIGHT_DEST/mvp.pt' 2>/dev/null || echo 0" 2>/dev/null)
  if [ "$REMOTE_SZ" = "$LOCAL_SZ" ]; then
    log "✅ 远端 mvp.pt 已存在且大小一致（$(numfmt --to=si --suffix=B "$LOCAL_SZ")），跳过"
  else
    log "📦 上传 mvp.pt（$(numfmt --to=si --suffix=B "$LOCAL_SZ")）→ $WEIGHT_DEST"
    rsync -a --human-readable --info=progress2,stats1 --partial --partial-dir=.rsync-partial \
          --timeout=300 -e "$SSH_CMD" "$WEIGHT_SRC" "$REMOTE:$WEIGHT_DEST" \
      || die "mvp.pt 上传失败" 4
    REMOTE_SZ2=$($SSH_CMD "$REMOTE" "stat -c %s '$WEIGHT_DEST/mvp.pt' 2>/dev/null || echo 0" 2>/dev/null)
    [ "$REMOTE_SZ2" = "$LOCAL_SZ" ] || die "mvp.pt 对拍不一致（local=$LOCAL_SZ remote=$REMOTE_SZ2）" 5
    log "✅ mvp.pt 上传完成"
  fi
fi

# ---------- 源数据体检（只读，秒级）：拦住会让 40 号整批失败的坏 case ----------
# 40_convert_ue_cameras.py 遇到坏 cameras.json 会 sys.exit(1)，**整批一个都不写**。
# 417 组实测有 1 个：cameras.json 是裸数组 [216][3][4][4]（无 dict 头），40 号报「缺顶层字段 fl_x」。
# 这里只报告、不中断（坏 case 可以事后单独排除），但必须让人看见。
if [ "$STAGE" = "raw" ] || [ "$STAGE" = "all" ]; then
  log "源数据体检（坏 cameras.json 会让 40 号整批失败）..."
  BAD=$(
    find "$SRC" -maxdepth 3 -name 'cameras.json' -print0 2>/dev/null \
    | while IFS= read -r -d '' j; do
        # 只认「首个非空白字符是 {」的；40 号要求 dict 且有 fl_x
        if ! head -c 4000 "$j" | tr -d '[:space:]' | grep -q '^{'; then
          echo "  ⚠️ 非 dict 头: ${j#$SRC}"
        fi
      done
  )
  if [ -n "$BAD" ]; then
    echo "$BAD" >&2
    echo "  → 传完后先跑 40 号，它会 exit 1；用 --only 跳过上面这些 case，或先剔除再转" >&2
  else
    log "  ✅ 未发现非 dict 头的 cameras.json"
  fi
fi

REMOTE_DU=$($SSH_CMD "$REMOTE" "du -sh '$DEST' 2>/dev/null | cut -f1" 2>/dev/null)
log "远端 $DEST 共 $REMOTE_DU（含历史遗留的 depths/exr，会大于本次传输量）"
[ "$RC_FINAL" -eq 0 ] && log "🎉 全部 stage 完成" || exit "$RC_FINAL"
exit 0
