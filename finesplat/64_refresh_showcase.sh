#!/usr/bin/env bash
# 64 号：新增检查点后的一键更新（评测 → 重画图表 → 刷新 HTML）
#
# 用法：
#   bash 64_refresh_showcase.sh                 # 用已有评测结果，只重画图表（约 12s）
#   bash 64_refresh_showcase.sh --eval 45000    # 先评测 45K，再重画（评测用 D 盘权重）
#
# 权重默认从 D:\output\model\finesplat 读，不再占用 WSL/C 盘空间。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC=/mnt/c/code/media_code
PY=/home/velvet/miniconda3/envs/mvp/bin/python
CKPT_DIR="${CKPT_DIR:-/mnt/d/output/model/finesplat}"
OB="${OB:-/home/velvet/output/stage1_eval_local}"
OUT="${OUT:-/mnt/d/output/results/finesplat_results/20261204_stage1_showcase}"

EVAL_STEP=""
while [ $# -gt 0 ]; do
    case "$1" in
        --eval) EVAL_STEP="$2"; shift 2 ;;
        --out)  OUT="$2"; shift 2 ;;
        *) echo "❌ 未知参数 $1"; exit 1 ;;
    esac
done

if [ -n "$EVAL_STEP" ]; then
    NAME=$(printf "ckpt_%016d_ema.pt" "$EVAL_STEP")
    F="$CKPT_DIR/$NAME"
    if [ ! -f "$F" ]; then
        echo "❌ 找不到权重 $F"
        echo "   请先导出并拉取，或把已有权重放到 $CKPT_DIR"
        exit 1
    fi
    echo "🚀 [64] 评测 ${EVAL_STEP} 步"
    echo "  🏋️ 权重: $F ($(stat -c%s "$F") bytes)"

    # 6v 全量
    if ls "$OB/6v/ckpt_${EVAL_STEP}_ema"/run_*/report.json >/dev/null 2>&1; then
        echo "  ⏭️  6v 已有报告，跳过"
    else
        CKPT="$F" LABEL="ckpt_${EVAL_STEP}_ema" bash "$SCRIPT_DIR/55_eval_local_31.sh" \
            > "/tmp/e6v_${EVAL_STEP}.log" 2>&1
        rc=$?
        grep -aE "PSNR   mean|EVAL_EXIT" "/tmp/e6v_${EVAL_STEP}.log" | tail -2
        [ "$rc" != "0" ] && { echo "❌ 6v 评测失败，见 /tmp/e6v_${EVAL_STEP}.log"; exit 1; }
    fi

    # ctx 扫描
    if [ -f "$OB/ctxscan/ckpt_${EVAL_STEP}_ema/summary.json" ]; then
        echo "  ⏭️  ctx 已有 summary，跳过"
    else
        bash "$SCRIPT_DIR/_run_ctxscan.sh" "$NAME" "ckpt_${EVAL_STEP}_ema" 0 "2,4,6" \
            > "/tmp/ectx_${EVAL_STEP}.log" 2>&1
        grep -aE "PSNR mean" "/tmp/ectx_${EVAL_STEP}.log" | tail -3
    fi
fi

echo "🎨 [64] 重画图表并刷新 HTML"
"$PY" "$SCRIPT_DIR/60_make_showcase.py" --out "$OUT" --only charts 2>&1 | tail -6
rc=$?

echo "📊 [64] 校验产物"
"$PY" - "$OUT" <<'PYEOF'
import re, sys
from pathlib import Path
out = Path(sys.argv[1])
h = (out / "index.html").read_text(encoding="utf-8")
srcs = re.findall(r'<img[^>]+src="([^"]+)"', h)
missing = [s for s in srcs if not (out / s).exists()]
tot = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
print(f"  图片 {len(srcs)} 张，缺失 {len(missing)}")
if missing:
    print("  ❌", missing[:5])
print(f"  体积 {tot/1048576:.1f} MB")
steps = re.findall(r'<div class="step">([^<]+)</div>\s*<div class="psnr">([\d.]+)<span>', h)
print(f"  阶段 {len(steps)}: " + " ".join(f"{a}={b}" for a, b in steps))
PYEOF

[ "$rc" = "0" ] && echo "🎉 Done. → $OUT/index.html" || echo "❌ 生成失败"
