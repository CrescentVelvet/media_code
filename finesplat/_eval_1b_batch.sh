#!/usr/bin/env bash
# 1-b 多档评测批处理（在 WSL 里跑，经 wsl.exe 调用）
#
# 用法（Windows 侧）：
#   wsl -d Ubuntu2404 -- bash -lc 'bash /mnt/c/code/media_code/finesplat/_eval_1b_batch.sh 45000 50000 55000 60000'
#
# 做两件事，与 64 号同一套口径，但**不刷页面**（多档跑完只刷一次）：
#   1. 6v 全量主评测（55 号，31 场景 / 6 views / strict）
#   2. ctx 扫描（58 号，2/4/6）
#
# ⚠️ 已完成判定必须查 report.json 的 status 与体积，不能只看文件存在：
#    2026-12-07 曾因 ckpt 中间块损坏，评测器写出 1301 字节的 status=failed 报告，
#    被当成"已完成"跳过，页面继续显示旧数据。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CKPT_DIR="${CKPT_DIR:-/mnt/d/output/model/finesplat/1b}"
OB="${OB:-/home/velvet/output/stage1_eval_local_1b}"

report_ok() {
    local d="$1"
    [ -f "$d" ] || return 1
    [ "$(stat -c%s "$d")" -gt 10000 ] || return 1
    ! grep -qa '"status": *"failed"' "$d"
}

FAILED=0
for st in "$@"; do
    name=$(printf "ckpt_%016d_ema.pt" "$st")
    label=$(printf "ckpt_%d_ema" "$st")
    f="$CKPT_DIR/$name"
    if [ ! -f "$f" ]; then
        echo "❌ 缺权重 $f，跳过 $st"
        FAILED=$((FAILED + 1))
        continue
    fi
    sz=$(stat -c%s "$f")
    echo ""
    echo "=========== $st  ($sz bytes) ==========="

    RPT=$(ls "$OB/6v/$label"/run_*/report.json 2>/dev/null | tail -1)
    if [ -n "$RPT" ] && report_ok "$RPT"; then
        echo "⏭  6v 已有合格报告，跳过"
    else
        [ -n "$RPT" ] && echo "⚠️  已有报告不可用（失败或过小），重新评测"
        CKPT="$f" LABEL="$label" OUT_BASE="$OB" \
            bash "$SCRIPT_DIR/55_eval_local_31.sh" > "/tmp/e6v_${st}.log" 2>&1
        rc=$?
        grep -aE "PSNR   mean|EVAL_EXIT" "/tmp/e6v_${st}.log" | tail -2
        if [ "$rc" != "0" ]; then
            echo "❌ $st 6v 评测失败 rc=$rc，见 /tmp/e6v_${st}.log"
            tail -20 "/tmp/e6v_${st}.log"
            FAILED=$((FAILED + 1))
            continue
        fi
    fi

    if [ -f "$OB/ctxscan/$label/summary.json" ]; then
        echo "⏭  ctx 已有 summary，跳过"
    else
        CKPT_DIR="$CKPT_DIR" OUT_BASE="$OB" \
            bash "$SCRIPT_DIR/_run_ctxscan.sh" "$name" "$label" 0 "2,4,6" \
            > "/tmp/ectx_${st}.log" 2>&1
        grep -aE "PSNR mean|CTXSCAN_EXIT" "/tmp/ectx_${st}.log" | tail -4
        grep -qa "CTXSCAN_EXIT=0" "/tmp/ectx_${st}.log" || {
            echo "❌ $st ctx 扫描失败，见 /tmp/ectx_${st}.log"; FAILED=$((FAILED + 1)); }
    fi
done

echo ""
if [ "$FAILED" -gt 0 ]; then
    echo "ALL_EVAL_DONE_WITH_$FAILED_FAILURE"
    exit 1
fi
echo "ALL_EVAL_OK"
