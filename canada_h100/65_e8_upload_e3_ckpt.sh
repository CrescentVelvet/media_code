#!/usr/bin/env bash
# 65 号：把 E3（B003）C80K 训练权重从本机传到蓝区 H100 —— E8 的续训起点。
#
# 在 **WSL** 里跑（Windows 侧没有 rsync；13 号会自动把私钥拷进 WSL）：
#   wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/canada_h100/65_e8_upload_e3_ckpt.sh --dry-run
#   wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/canada_h100/65_e8_upload_e3_ckpt.sh
#
# 源：D:\dataset\测试数据\前馈重建训练结果\B003-ABLATION_448_P8_GPP64_e3\ckpt_0000000000080000.pt（4.66 GiB）
# 落点：/data/sata/00950754/model/exp448/e3_c80k/ckpt_0000000000080000.pt（README §6.8 约定，SATA 91T 可用）
#
# 做法：调 13 号 rsync（断点续传 + 断线重试；.pt 关压缩），传完**两端全量 sha256 对拍**
# —— 大小/mtime 一致不代表内容一致（项目踩过中间块损坏），对拍不过就删远端重传。
#
# 耗时：2026-12-20 实测上行 0.86 MB/s（12-14 为 1.22 MB/s）→ 4.66 GiB 约 70–95 分钟。
# 终端断了直接重跑同一条命令，rsync 会跳过已传完的部分。
# VPN 额度紧张时加 --bwlimit=8000（64 Mbps，单位 KB/s）。
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DEFAULT="/mnt/d/dataset/测试数据/前馈重建训练结果/B003-ABLATION_448_P8_GPP64_e3/"
DEST_DEFAULT="/data/sata/00950754/model/exp448/e3_c80k/"
FILE="ckpt_0000000000080000.pt"
SRC="${SRC_DEFAULT}"
DEST="${DEST_DEFAULT}"
DRY_RUN=0
BW=""
ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --bwlimit) BW="$2"; shift 2 ;;
    --src) SRC="$2"; shift 2 ;;
    --dest) DEST="$2"; shift 2 ;;
    *) echo "未知参数 $1（支持 --dry-run / --bwlimit KBPS / --src / --dest）" >&2; exit 2 ;;
  esac
done
case "$SRC" in */) ;; *) SRC="$SRC/" ;; esac
case "$DEST" in */) ;; *) DEST="$DEST/" ;; esac

log() { echo "[$(date '+%H:%M:%S')] $*"; }
die() { echo "❌ $*" >&2; exit "${2:-1}"; }
[ -f "$SRC$FILE" ] || die "源文件不存在：$SRC$FILE" 2
SIZE=$(stat -c %s "$SRC$FILE")
log "源：$SRC$FILE  $(numfmt --to=si --suffix=B "$SIZE")"
log "落点：$DEST$FILE"

# ── 1. 传输（13 号：断点续传 / 重试 / 传后 size+mtime 对拍）──
RS=(--src "$SRC" --dest "$DEST" --no-compress --retries 8)
[ -n "$BW" ] && RS+=(--bwlimit="$BW")
[ "$DRY_RUN" -eq 1 ] && RS+=(--dry-run)
bash "$SCRIPT_DIR/13_rsync_dataset.sh" "${RS[@]}" || exit $?
[ "$DRY_RUN" -eq 1 ] && { log "dry-run 结束，未传输"; exit 0; }

# ── 2. 全量 sha256 对拍（大小/mtime 一致 ≠ 内容一致）──
SSH="ssh -p 22 -i $HOME/.ssh/id_ed25519_h100 -o IdentitiesOnly=yes -o Compression=no -o ConnectTimeout=20 00950754@69.48.159.15"
log "本地 sha256（D 盘读 4.66 GiB，约 1–3 分钟）…"
L_SHA=$(sha256sum "$SRC$FILE" | awk '{print $1}')
log "远端 sha256（SATA 读，约 1 分钟）…"
R_SHA=$($SSH "sha256sum '$DEST$FILE'" | awk '{print $1}')
echo "  local : $L_SHA"
echo "  remote: ${R_SHA:-<取不到>}"
if [ -n "$L_SHA" ] && [ "$L_SHA" = "$R_SHA" ]; then
  log "✅ 两端 sha256 一致：$DEST$FILE"
  echo "   把这行记进方案 §11：E3 C80K sha256 = $L_SHA"
  echo "   下一步：sbatch --export=ALL,E8_E3_CKPT=$DEST$FILE canada_h100/61_e8_gate_job.bash"
  exit 0
fi
die "sha256 不一致 —— 远端文件损坏。处置：ssh 删掉 '$DEST$FILE' 后重跑本脚本" 6
