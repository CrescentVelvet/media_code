#!/usr/bin/env bash
# 把 FineSplat-448 B001 基模权重上传到蓝区 H100（ca-uae / 迪拜）**SSD**。
#
# 在 **WSL** 里跑（Windows 侧没有 rsync）：
#   wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/canada_h100/57_finesplat_b001_upload.sh --dry-run
#   wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/canada_h100/57_finesplat_b001_upload.sh
#   wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/canada_h100/57_finesplat_b001_upload.sh --verify
#
# 落点 **SSD**（峰哥 2026-12-09 定：数据进 SATA，权重进 SSD）：
#   /data/00950754/model/finesplat/finesplat_448res_hr_stage1_B001.pt
#   /data/00950754/model/finesplat/finesplat_448res_hr_stage1_B001.sha256
#
# 与本机完全一致的文件名——远端脚本要按这个名字引用，不要改名：
#   本机  D:\wheel\finesplat\finesplat_448res_hr_stage1_B001.pt   （4,975,894,479 B ≈ 4.63 GiB）
#   sha256 60737843d6cadcabbbed...（见伴生 .sha256 文件）
#
# 为什么用 rsync 而不是 scp：
#   - 单文件 4.98GB 经 VPN，半路断线是常态。`--partial` 保留半截文件，
#     重跑从断点续传，不必从 0 开始（52 号实测：链路拥塞时 22G 要跑几小时）。
#   - `--append-verify` 让已存在的半截文件在**校验前提下**续写，而不是丢弃重传。
#
# 幂等 + 对拍：
#   远端已存在且大小一致 → 跳过传输，只做 sha256 复核（--verify 同路径）。
#   sha256 不一致 → 退出码 6，不静默放过（记忆里的教训：只看大小会漏掉中间块损坏）。

set -uo pipefail

HOST="${H100_HOST:-69.48.159.15}"
USER_NAME="${H100_USER:-00950754}"
PORT="${H100_PORT:-22}"

SRC_DIR_DEFAULT="/mnt/d/wheel/finesplat/"
DEST_DIR_DEFAULT="/data/00950754/model/finesplat/"
BASENAME_DEFAULT="finesplat_448res_hr_stage1_B001"

# 期望值（本机实测 2026-12-11）。远端对拍用，不匹配就是传坏了或传错了。
EXPECT_SIZE=4975894479
EXPECT_SHA256="60737843d6cadcabbbed"

WIN_KEY="/mnt/c/Users/wangyufeng/.ssh/id_ed25519_h100"
WSL_KEY="$HOME/.ssh/id_ed25519_h100"

DRY_RUN=0
VERIFY=0
BW_LIMIT=""
RETRIES=5
SRC_DIR="$SRC_DIR_DEFAULT"
DEST_DIR="$DEST_DIR_DEFAULT"
BASENAME="$BASENAME_DEFAULT"

usage() {
  awk 'NR>1 { if ($0 !~ /^#/) exit; sub(/^# ?/, ""); print }' "$0"
  cat <<'EOF'

参数：
  --src DIR        本机源目录（默认 /mnt/d/wheel/finesplat/）
  --dest DIR       远端目录（默认 /data/00950754/model/finesplat/，SSD）
  --name NAME      文件基名（默认 finesplat_448res_hr_stage1_B001，不带扩展名）
  --dry-run        只列清单不传输（首次必跑）
  --verify         只对拍不传输：远端已存在则只做 sha256 复核
  --bwlimit KBPS   限速（VPN 额度紧张时用，如 --bwlimit=8000 ≈ 64 Mbps）
  --retries N      断线自动重试次数（默认 5）
  -h, --help       显示本帮助

退出码：0 成功；2 参数错误；3 远端空间不足；4 传输重试耗尽；
        5 远端缺文件；6 sha256 不匹配；7 远端缺 sha256sum 命令。
EOF
}

die() { echo "❌ $1" >&2; exit "${2:-1}"; }
log() { echo "[$(date '+%H:%M:%S')] $*"; }
hr()  { printf '%s\n' "────────────────────────────────────────────────────────────"; }
human() { awk -v b="$1" 'BEGIN{ split("B KiB MiB GiB TiB",u," "); i=1;
  while (b>=1024 && i<5) { b/=1024; i++ } printf "%.2f %s", b, u[i] }'; }

while [ $# -gt 0 ]; do
  case "$1" in
    --src)      SRC_DIR="${2:?--src 需要路径}"; shift 2 ;;
    --dest)     DEST_DIR="${2:?--dest 需要路径}"; shift 2 ;;
    --name)     BASENAME="${2:?--name 需要名称}"; shift 2 ;;
    --dry-run)  DRY_RUN=1; shift ;;
    --verify)   VERIFY=1; shift ;;
    --bwlimit)  BW_LIMIT="${2:?--bwlimit 需要数值}"; shift 2 ;;
    --retries)  RETRIES="${2:?--retries 需要数值}"; shift 2 ;;
    -h|--help)  usage; exit 0 ;;
    *) die "未知参数: $1（-h 看帮助）" 2 ;;
  esac
done

SRC_PT="$SRC_DIR/${BASENAME}.pt"
SRC_SHA="$SRC_DIR/${BASENAME}.sha256"
DEST_PT="${DEST_DIR%/}/${BASENAME}.pt"
DEST_SHA="${DEST_DIR%/}/${BASENAME}.sha256"

# ── 本机前置检查 ──────────────────────────────────────────────
[ -f "$SRC_PT" ]  || die "缺源权重: $SRC_PT" 2
[ -f "$SRC_SHA" ] || die "缺伴生 sha256: $SRC_SHA（远端复核要用）" 2

SRC_SIZE=$(stat -c%s "$SRC_PT" 2>/dev/null || stat -f%z "$SRC_PT")
if [ "$SRC_SIZE" != "$EXPECT_SIZE" ]; then
  log "⚠️  源文件大小 $SRC_SIZE ≠ 脚本记录的 $EXPECT_SIZE"
  log "    若你确实换了权重，请同步更新本脚本的 EXPECT_SIZE / EXPECT_SHA256"
fi

# ssh 私钥：优先 WSL 原生，其次从 Windows 侧拷
if [ ! -f "$WSL_KEY" ]; then
  if [ -f "$WIN_KEY" ]; then
    mkdir -p "$(dirname "$WSL_KEY")"; cp "$WIN_KEY" "$WSL_KEY"; chmod 600 "$WSL_KEY"
    log "已从 Windows 侧复制私钥 → $WSL_KEY"
  else
    die "找不到 ssh 私钥：$WSL_KEY 或 $WIN_KEY" 2
  fi
fi
SSH_CMD="ssh -p $PORT -i $WSL_KEY -o StrictHostKeyChecking=accept-new -o ConnectTimeout=25"
RSYNC_SSH="$SSH_CMD"

hr
echo "🚀 [57] FineSplat-448 B001 权重上传（→ 蓝区 SSD）"
echo "  🏠 远端   : ${USER_NAME}@${HOST}:${PORT}"
echo "  📦 文件   : ${BASENAME}.pt"
echo "  📁 源     : $SRC_PT"
echo "  💾 目标   : $DEST_PT"
echo "  📏 大小   : $SRC_SIZE B ($(human "$SRC_SIZE"))"
echo "  期望 sha256: ${EXPECT_SHA256}…"
[ "$DRY_RUN" = "1" ] && echo "  🧪 模式   : dry-run（不传输）"
[ "$VERIFY"  = "1" ] && echo "  🔍 模式   : verify（只对拍）"
[ -n "$BW_LIMIT" ]   && echo "  🚦 限速   : ${BW_LIMIT} KB/s"
hr

# ── 连通性 + 远端环境 ─────────────────────────────────────────
log "检测 SSH 连通…"
if ! $SSH_CMD "${USER_NAME}@${HOST}" 'echo ok' >/dev/null 2>&1; then
  die "SSH 连不上 ${HOST}:${PORT}（查出口 IP 白名单 / WiFi 认证 / VPN）" 2
fi
echo "  ✅ SSH 通"

REMOTE_CHECK=$($SSH_CMD "${USER_NAME}@${HOST}" "
  command -v sha256sum >/dev/null 2>&1 || { echo NOSHA; exit 0; }
  mkdir -p '$DEST_DIR' 2>/dev/null || { echo NODIR; exit 0; }
  AVAIL=\$(df -PB1 '$DEST_DIR' 2>/dev/null | awk 'NR==2{print \$4}')
  echo \"OK \$AVAIL\"
" 2>/dev/null)

case "$REMOTE_CHECK" in
  NOSHA) die "远端没有 sha256sum，无法校验" 7 ;;
  NODIR) die "远端无法创建目录 $DEST_DIR（权限？）" 2 ;;
  OK*)   AVAIL=$(echo "$REMOTE_CHECK" | awk '{print $2}') ;;
  *)     die "远端预检失败: $REMOTE_CHECK" 2 ;;
esac

# 需要的空间 = 源大小 + 512MB 余量（rsync 临时文件 + 安全边际）
NEED=$(( SRC_SIZE + 536870912 ))
if [ -n "${AVAIL:-}" ] && [ "$AVAIL" -lt "$NEED" ] 2>/dev/null; then
  die "远端空间不足：可用 $(human "$AVAIL") < 需要 $(human "$NEED")（$DEST_DIR）" 3
fi
echo "  ✅ 远端空间可用 $(human "${AVAIL:-0}") ≥ 需要 $(human "$NEED")"

# 远端现有状态
REMOTE_STATE=$($SSH_CMD "${USER_NAME}@${HOST}" "
  if [ -f '$DEST_PT' ]; then echo \"PT: \$(stat -c%s '$DEST_PT')\"; else echo 'PT: none'; fi
  if [ -f '$DEST_SHA' ]; then echo 'SHA: yes'; else echo 'SHA: no'; fi
" 2>/dev/null)
R_PT_SIZE=$(echo "$REMOTE_STATE" | awk '/^PT: /{print $2}')
R_HAS_SHA=$(echo "$REMOTE_STATE" | awk '/^SHA: /{print $2}')
echo "  远端现状: pt=${R_PT_SIZE/ none/未上传} sha256文件=${R_HAS_SHA}"

# ── verify 模式 / 已完整则跳过传输 ────────────────────────────
do_verify() {
  hr
  log "远端 sha256 复核（4.98GB，通常 1~3 分钟）…"
  R_SHA=$($SSH_CMD "${USER_NAME}@${HOST}" "sha256sum '$DEST_PT' 2>/dev/null | cut -d' ' -f1" 2>/dev/null)
  [ -n "$R_SHA" ] || die "远端 sha256sum 无输出（文件缺失或不可读）" 5
  echo "  远端 : $R_SHA"
  echo "  本机 : $(cut -d' ' -f1 "$SRC_SHA" | head -c64)"
  if [ "$R_SHA" != "$(cut -d' ' -f1 "$SRC_SHA" | head -c64)" ]; then
    die "sha256 不匹配 —— 传输损坏或版本不一致，删掉远端文件重传" 6
  fi
  echo "  ✅ sha256 一致"
}

if [ "$VERIFY" = "1" ]; then
  [ "$R_PT_SIZE" != "none" ] || die "远端还没有该文件，先去掉 --verify 跑一次上传" 5
  do_verify
  log "✅ verify 通过：远端权重与本机一致"
  exit 0
fi

if [ "$R_PT_SIZE" = "$SRC_SIZE" ]; then
  log "远端已存在同大小文件（$R_PT_SIZE B），跳过传输"
  if [ "$R_HAS_SHA" = "no" ]; then
    log "补传伴生 .sha256（远端缺）…"
    $SSH_CMD "${USER_NAME}@${HOST}" "cat > '$DEST_SHA'" < "$SRC_SHA" 2>/dev/null \
      || die "补传 .sha256 失败" 4
  fi
  do_verify
  log "🎉 完成（本次未传输，仅对拍）"
  exit 0
fi

if [ "$DRY_RUN" = "1" ]; then
  hr
  echo "浅色清单（dry-run 不传输）："
  echo "  ${BASENAME}.pt        $(human "$SRC_SIZE")"
  echo "  ${BASENAME}.sha256    101 B"
  echo "  → $DEST_DIR"
  exit 0
fi

# ── 正式传输 ─────────────────────────────────────────────────
# -a           保留时间戳（rsync 默认按大小+mtime 判重）
# --partial    断线保留半截文件；--append-verify 续写前校验已有部分
# --inplace    大文件直接写目标位置，省一份临时空间（SSD 上安全）
# -h --progress 人读进度
RSYNC_OPTS=(-a --partial --append-verify --inplace -h --progress --stats)
[ -n "$BW_LIMIT" ] && RSYNC_OPTS+=(--bwlimit="$BW_LIMIT")

hr
log "开始传输 $(human "$SRC_SIZE")（断线自动重试 ${RETRIES} 次，可 Ctrl-C 后重跑续传）"
ATTEMPT=0
while : ; do
  ATTEMPT=$(( ATTEMPT + 1 ))
  log "第 ${ATTEMPT}/${RETRIES} 次尝试…"
  rsync "${RSYNC_OPTS[@]}" -e "$RSYNC_SSH" \
        "$SRC_PT" "${USER_NAME}@${HOST}:${DEST_PT}"
  RC=$?
  [ "$RC" -eq 0 ] && break
  if [ "$ATTEMPT" -ge "$RETRIES" ]; then
    die "传输失败（rsync 退出码 $RC，已重试 ${RETRIES} 次）。已传部分保留在远端，直接重跑本脚本续传" 4
  fi
  BACKOFF=$(( ATTEMPT * 10 ))
  log "⚠️  rsync 退出码 $RC，${BACKOFF}s 后重试（已传部分会续传）"
  sleep "$BACKOFF"
done

# 伴生 sha256：远端复核要用同一份期望值
log "上传伴生 .sha256…"
$SSH_CMD "${USER_NAME}@${HOST}" "cat > '$DEST_SHA'" < "$SRC_SHA" \
  || die "伴生 .sha256 上传失败（权重已传好，可单独重跑本脚本补齐）" 4

# ── 收尾对拍 ─────────────────────────────────────────────────
hr
log "收尾核对远端文件大小…"
FINAL=$($SSH_CMD "${USER_NAME}@${HOST}" "
  ls -l '$DEST_PT' '$DEST_SHA' 2>/dev/null
  echo \"SIZE \$(stat -c%s '$DEST_PT' 2>/dev/null)\"
" 2>/dev/null)
echo "$FINAL" | sed 's/^/  /'
F_SIZE=$(echo "$FINAL" | awk '/^SIZE /{print $2}')
if [ "${F_SIZE:-0}" != "$SRC_SIZE" ]; then
  die "远端大小 ${F_SIZE:-?} ≠ 本机 $SRC_SIZE（传输不完整，重跑本脚本续传）" 4
fi
echo "  ✅ 大小一致"

do_verify

hr
log "🎉 [57] 完成"
echo ""
echo "远端权重："
echo "  ${USER_NAME}@${HOST}:${DEST_PT}"
echo ""
echo "⚠️  下一步（2026-12-11 实测状态，权重就位但训练链未通）："
echo "  1) B001 由 MVP 的 train_stage3.py 训练链产生（ckpt 字段/优化器 80+82 分组/接口全部吻合），"
echo "     但 MVPModel 直接 load 会因 gaussian_decoder 宽度不符报错："
echo "     B001 是 patch=4/gpp=4/sh=1/op=0 -> 92 维，MVP 是 patch=8/像素对齐 -> 1984 维。"
echo "  2) FineSplat 的 Stage1Model 也不可行：__init__ 强制加载 da3_giant.safetensors，"
echo "     而 B001 完全不含 DA3 权重。"
echo "  3) 三条候选路径（C-1 给 MVP 加 gaussians_per_patch 开关 / C-2 用 Stage1Model /"
echo "     C-3 换基线）见 mvp/UE_DATA_EXPERIMENT.md §9.1a，尚未决策。"
exit 0
