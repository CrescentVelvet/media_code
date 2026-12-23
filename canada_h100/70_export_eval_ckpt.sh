#!/usr/bin/env bash
# 70 号：蓝区 H100 —— 把训练 ckpt 导出成**仅评测用**的瘦身 pt（只留 EMA），供下载回本机评测。
#
# 对应黄区 `yellow_hisi_b200/20_export_eval_ckpt.sh`，底层同是 `finesplat/77_export_eval_ckpt.py`
# （算法目录的通用工具），本文件只填蓝区路径与 Python。在 H100 节点上跑（CPU，几十秒/个）。
#
# 为什么能瘦身：训练 ckpt 4.98 GB = model 1.60 + ema 1.60 + optimizer 1.93；评测只读 `ema`
#   （`finesplat/70_eval_abc_dl3dv.py` 与官方 `load_ckpt` 都优先读 ema）→ 导出 1.43 GB，逐字节等价。
# 红线：原始 ckpt 只读不改；不做 fp16/量化；导出 pt **不能续训**（缺 optimizer）。
#
# 用法（节点上）：
#   EXPORT_STEPS=40000 bash canada_h100/70_export_eval_ckpt.sh
#   EXPORT_STEPS=10000,40000 EXPORT_CKPT_DIR=/data/sata/00950754/stage1_e8/formal_8gpu_b1/ckpt_formal \
#     bash canada_h100/70_export_eval_ckpt.sh
# 变量：
#   EXPORT_STEPS      要导的步数，逗号分隔（**必填**，防手滑把 60 个 ckpt 全导）
#   EXPORT_CKPT_DIR   源 ckpt 目录（默认 E8 正式目录）
#   EXPORT_OUT_DIR    输出目录（默认 <源目录父目录>/ckpt_eval；不得等于源目录）
#   EXPORT_FORCE      1 = 覆盖已存在的导出文件
#   E8_PY             训练 env 的 python（默认 twoxplat）
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd 2>/dev/null || echo /data/00950754/code/media_code/canada_h100)"
MC="${E8_MC:-$(dirname "$SCRIPT_DIR")}"   # E8_MC：经 stdin 远程执行时（BASH_SOURCE 为空）指定仓根
EXPORTER="$MC/finesplat/77_export_eval_ckpt.py"
PY="${E8_PY:-/data/00950754/envs/twoxplat/bin/python}"
EXPORT_CKPT_DIR="${EXPORT_CKPT_DIR:-/data/sata/00950754/stage1_e8/formal_8gpu_b1/ckpt_formal}"
EXPORT_STEPS="${EXPORT_STEPS:?❌ 请设置 EXPORT_STEPS（如 40000 或 10000,40000）}"
EXPORT_OUT_DIR="${EXPORT_OUT_DIR:-$(dirname "$EXPORT_CKPT_DIR")/ckpt_eval}"

ok()   { echo "  ✅ $*"; }
die()  { echo "❌ 终止: $*"; exit 1; }

echo "🚀 [70] 导出评测用 ckpt $(date -Is)  HEAD $(git -C "$MC" rev-parse --short HEAD 2>/dev/null || echo FAILED)"
echo "  源目录: $EXPORT_CKPT_DIR"
echo "  步数  : $EXPORT_STEPS"
echo "  输出  : $EXPORT_OUT_DIR"
[ -d "$EXPORT_CKPT_DIR" ] || die "源目录不存在"
[ "$EXPORT_OUT_DIR" != "$EXPORT_CKPT_DIR" ] || die "输出目录不能等于源目录"
[ -f "$EXPORTER" ] || die "缺 $EXPORTER"
[ -x "$PY" ] || die "缺 python $PY"
for s in ${EXPORT_STEPS//,/ }; do
    f="$EXPORT_CKPT_DIR/ckpt_$(printf '%016d' "$s").pt"
    [ -f "$f" ] || die "缺 $f（该步数还没存，或目录不对）"
done
mkdir -p "$EXPORT_OUT_DIR"

ARGS=(--ckpt-dir "$EXPORT_CKPT_DIR" --steps "$EXPORT_STEPS" --out-dir "$EXPORT_OUT_DIR")
[ "${EXPORT_FORCE:-0}" = "1" ] && ARGS+=(--force)
"$PY" "$EXPORTER" "${ARGS[@]}" || die "77 号导出失败"

echo
echo "## 📤 指纹与下载命令"
for s in ${EXPORT_STEPS//,/ }; do
    f="$EXPORT_OUT_DIR/ckpt_$(printf '%016d' "$s").pt"
    [ -f "$f" ] || die "导出后找不到 $f"
    h=$(sha256sum "$f" | awk '{print $1}')
    echo "$h  $(basename "$f")" > "$EXPORT_OUT_DIR/sha256_$s.txt"
    ok "$(basename "$f")  $(du -h "$f" | cut -f1)  sha256 ${h:0:16}…  → $EXPORT_OUT_DIR/sha256_$s.txt"
done
cat <<EOF
  本机下载（WSL 里跑，48 并发分块 + 断点续传；DEST 换成你的目录）：
    wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/finesplat/65_pull_ckpt.sh \\
      $EXPORT_OUT_DIR/ckpt_$(printf '%016d' "${EXPORT_STEPS%%,*}").pt ckpt_$(printf '%016d' "${EXPORT_STEPS%%,*}")_ema.pt \\
      2097152 48 "/mnt/d/dataset/测试数据/前馈重建训练结果/<目录>"
  下载完在本机核对：certutil -hashfile <文件> SHA256  应等于上面 sha256_<step>.txt 里的值。
EOF
echo "🎉 70 号完成"
