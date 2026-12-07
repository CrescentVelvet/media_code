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
    # ⚠️ 判断"已有报告"必须查 status，不能只看文件存在。
    # 2026-12-07 踩到：ckpt 中间块损坏，评测器写了 1301 字节的 report.json
    # （status=failed），本脚本当成"已完成"跳过，页面继续用旧阶段列表。
    report_ok() {
        local d="$1"
        [ -f "$d" ] || return 1
        # 正常报告约 51KB；失败报告只有 1KB 级，且 status != ok
        [ "$(stat -c%s "$d")" -gt 10000 ] || return 1
        ! grep -qa '"status": *"failed"' "$d"
    }
    RPT=$(ls "$OB/6v/ckpt_${EVAL_STEP}_ema"/run_*/report.json 2>/dev/null | tail -1)
    if [ -n "$RPT" ] && report_ok "$RPT"; then
        echo "  ⏭️  6v 已有报告，跳过"
    else
        [ -n "$RPT" ] && echo "  ⚠️  已有报告不可用（失败或过小），重新评测"
        CKPT="$F" LABEL="ckpt_${EVAL_STEP}_ema" bash "$SCRIPT_DIR/55_eval_local_31.sh" \
            > "/tmp/e6v_${EVAL_STEP}.log" 2>&1
        rc=$?
        grep -aE "PSNR   mean|EVAL_EXIT" "/tmp/e6v_${EVAL_STEP}.log" | tail -2
        if [ "$rc" != "0" ]; then
            echo "❌ 6v 评测失败（rc=$rc），见 /tmp/e6v_${EVAL_STEP}.log"
            echo "   常见原因：ckpt 中间块损坏（sha256_partial 只查首尾 16MB，查不出）"
            echo "   核对方法：sha256sum 本机文件 vs 服务器导出处记录的全量哈希"
            exit 1
        fi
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
steps = re.findall(r'<div class="step">([^<]+)</div>\s*<div class="psnr">([\d.]+)<span>', h)
scn = [s for s in srcs if "scenes" in s]
tot = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())

print(f"  图片 {len(srcs)} 张，缺失 {len(missing)}")
if missing:
    print("  ❌", missing[:5])
print(f"  场景图 {len(scn)} 张   体积 {tot/1048576:.1f} MB")
print(f"  阶段 {len(steps)}: " + " ".join(f"{a}={b}" for a, b in steps))

# 只查"引用能否解析"会漏掉"整体变少"这一类回归：少图不算缺失。
# 2026-12-05 就因此把 31 张单场景图缩成 6 张而自检报"缺失 0"。必须核期望数量。
N_SCENES = 31  # monitor31 fixture 固定 31 个场景
bad = []
if len(scn) != N_SCENES:
    bad.append(f"场景图 {len(scn)} 张，期望 {N_SCENES} 张")
if len(steps) < 2:
    bad.append(f"阶段数 {len(steps)}，异常")
figs = [s for s in srcs if s.startswith("figures/fig") and "scenes" not in s]
if len(figs) < 5:
    bad.append(f"汇总图 {len(figs)} 张，期望 5 张")
if bad:
    print("  ❌ 数量校验失败：")
    for b in bad:
        print(f"     - {b}")
    sys.exit(1)
print("  ✅ 数量校验通过")
PYEOF
rc=$?

[ "$rc" = "0" ] && echo "🎉 Done. → $OUT/index.html" || echo "❌ 生成失败（见上方数量校验）"
