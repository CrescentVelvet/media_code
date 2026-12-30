#!/usr/bin/env bash
# 15 号：MVHumanNet++（ModelScope `GAP-Lab/MVHumanNet_plusplus`）下载薄壳，接替旧 canada_h100/66 号路径。
# 数据（12-23 实测清单）：main/main_data.tar.gz.part_000…023（24 卷 ≈1.11 TB）、depth/…part_000…009（≈0.45 TB）、
#   normal/…part_000…004（≈0.22 TB）。每套是单个 tar.gz 切成的分卷，下齐后按序 cat 再解压（解压脚本待写）。
#
# ⚠️ 2026-12-30 改版：**单文件、低并发、逐一下载**。
#   旧版 8 路并发下 ModelScope SDK 大文件反复触发 _DownloadTooSlowError / 恢复预算耗尽（28/39 验证后停住一天）；
#   新版固定 --max-workers 1 + 一次只传一个文件（显式 files 参数），并 关闭 SDK 慢速判定
#   （MODELSCOPE_DOWNLOAD_MIN_BYTES_PER_SECOND=0）、强制单连接（PARALLEL_THRESHOLD_MB 设很大）、放宽空闲超时。
#   失败只重试**当前文件**（继承 .incomplete 续传）；当前文件没成功不会跳到下一个。
#   若 SDK 仍报 DEFERRED，--retry-failed 会在每次调用时重置恢复预算（先 --continue-on-error 才允许 --retry-failed）。
#
# 用法（登录节点）：
#   bash dubai_h100/15_mvhumannet_download.sh run            # 后台单文件串行；MVH_SETS="main depth normal" 可多套
#   bash dubai_h100/15_mvhumannet_download.sh status         # 各套完成/未完成数 + 最新日志末行
#   bash dubai_h100/15_mvhumannet_download.sh list           # 列远端文件清单（顺带验证授权）
#   MVH_SETS="main depth normal" MVH_FILE_RETRIES=20 MVH_RETRY_SLEEP=30 bash ... run
#   bash dubai_h100/15_mvhumannet_download.sh run-serial     # 前台直接跑（调试用；run 会 nohup 调它）
# ⚠️ 令牌：优先读 $DATASETS_DIR/_tools/ms_token，其次 $HOME/.ms_token；都没有则匿名（12-24 实测可下）。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"
MVH_ROOT="${MVH_ROOT:-$DATASETS_DIR/mvhumannet_pp}"
RAW="$MVH_ROOT/raw"; LOGD="$MVH_ROOT/logs"; mkdir -p "$RAW" "$LOGD"
MS_PY="${DATA_SSD}/envs/msenv/bin/python"
# ⚠️ 不直接调 envs/msenv/bin/modelscope：迁移后它的 shebang 仍指向旧账号的 python（No such file），
#    改为显式用 $MS_PY 走同一个入口（console_scripts 里就是 run_cmd()）
ms_cli() { "$MS_PY" -c 'import sys; from modelscope_hub.cli.main import run_cmd; sys.exit(run_cmd())' "$@"; }
REPO=GAP-Lab/MVHumanNet_plusplus
MVH_SETS="${MVH_SETS:-main}"
MVH_FILE_RETRIES="${MVH_FILE_RETRIES:-20}"
MVH_RETRY_SLEEP="${MVH_RETRY_SLEEP:-30}"
TOKEN_FILE="${DATASETS_DIR}/_tools/ms_token"
[ -x "$MS_PY" ] || die "缺 $MS_PY"
if [ -z "${MODELSCOPE_API_TOKEN:-}" ]; then
    for _tf in "$TOKEN_FILE" "$HOME/.ms_token"; do
        if [ -f "$_tf" ]; then
            export MODELSCOPE_API_TOKEN; MODELSCOPE_API_TOKEN="$(tr -d '[:space:]' < "$_tf")"
            break
        fi
    done
    unset _tf
fi
cmd="${1:-run}"
expected() { case "$1" in main) echo 24;; depth) echo 10;; normal) echo 5;; *) echo "?";; esac; }

if [ "$cmd" = "list" ]; then
    "$MS_PY" - <<'PY'
from modelscope.hub.api import HubApi
files = HubApi().get_dataset_files(repo_id="GAP-Lab/MVHumanNet_plusplus", revision="master", root_path="/")
tot = 0
for f in files:
    if str(f.get("Type", f.get("type", ""))).lower() in ("tree", "directory"):
        continue
    sz = int(f.get("Size") or f.get("size") or 0); tot += sz
    print(f"{sz/1e9:9.1f} GB  {f.get('Path') or f.get('Name') or f.get('path')}")
print(f"合计 {tot/1e12:.2f} TB")
PY
    exit $?
fi

if [ "$cmd" = "status" ]; then
    running=0
    for p in $(pgrep -f "[G]AP-Lab/MVHumanNet_plusplus" || true); do [ "$(cut -c1-6 /proc/$p/comm 2>/dev/null)" = "python" ] && running=$((running + 1)); done
    echo "🔍 [15] MVHumanNet++  下载进程：$running   实传目录：$RAW"
    for s in main depth normal; do
        [ -d "$RAW/$s" ] || { printf "  %-7s ⬜ 未开始（目标 %s 卷）\n" "$s" "$(expected $s)"; continue; }
        done_n=$(ls "$RAW/$s" 2>/dev/null | grep -c '\.part_[0-9]*$')
        inc_n=$(ls "$RAW/$s" 2>/dev/null | grep -c '\.incomplete$')
        printf "  %-7s ✅ %s/%s 卷  ⏳ %s 卷未完\n" "$s" "$done_n" "$(expected $s)" "$inc_n"
    done
    lastlog=$(ls -t "$LOGD"/serial_*.log "$LOGD"/download_*.log 2>/dev/null | head -1)
    [ -n "$lastlog" ] && echo "   最新日志：$lastlog（末行：$(tail -n 1 "$lastlog" | cut -c1-140)）"
    exit 0
fi

if [ "$cmd" = "run-serial" ]; then
    # 单文件串行 loop（由 `run` 在 nohup 里调用，也可前台调试）
    export MODELSCOPE_DOWNLOAD_MIN_BYTES_PER_SECOND="${MVH_MIN_BPS:-0}"          # 0 = 关闭 <1KB/s 判慢（默认 1024 B/s）
    export MODELSCOPE_DOWNLOAD_TIMEOUT="${MVH_IDLE_TIMEOUT:-180}"               # 读空闲超时（默认 60s）
    export MODELSCOPE_DOWNLOAD_PARALLEL_THRESHOLD_MB="${MVH_PARALLEL_THRESHOLD_MB:-1048576}"  # 强制单连接（文件 <1PB）
    export MODELSCOPE_DOWNLOAD_MAX_RETRIES="${MVH_SDK_RETRIES:-3}"
    files=()
    for s in $MVH_SETS; do
        case "$s" in
            main)   base="main/main_data.tar.gz.part_";   n=24 ;;
            depth)  base="depth/absdepth.tar.gz.part_";   n=10 ;;
            normal) base="normal/normal_unit8.tar.gz.part_"; n=5 ;;
            *) die "未知集合 $s（支持 main depth normal）" ;;
        esac
        for ((i = 0; i < n; i++)); do files+=("$base$(printf '%03d' "$i")"); done
    done
    echo "🚀 [15-serial] sets=[$MVH_SETS] files=${#files[@]}  逐文件下载；单文件重试 $MVH_FILE_RETRIES 次 / 间隔 ${MVH_RETRY_SLEEP}s；min_bps=$MODELSCOPE_DOWNLOAD_MIN_BYTES_PER_SECOND idle_timeout=$MODELSCOPE_DOWNLOAD_TIMEOUT"
    ok_n=0; fail_n=0
    for rel in "${files[@]}"; do
        dst="$RAW/$rel"
        if [ -f "$dst" ]; then echo "[$(date '+%F %T')] ⏭️ skip $rel（已完成）"; ok_n=$((ok_n + 1)); continue; fi
        ok=0
        for ((a = 1; a <= MVH_FILE_RETRIES; a++)); do
            inc="$dst.incomplete"
            sz=0; [ -f "$inc" ] && sz=$(stat -c %s "$inc" 2>/dev/null || echo 0)
            echo "[$(date '+%F %T')] ▶ $rel  第 $a/$MVH_FILE_RETRIES 次  (已有 ${sz} bytes)"
            ms_cli download --repo-type dataset --local-dir "$RAW" --max-workers 1 --continue-on-error --retry-failed "$REPO" "$rel"
            rc=$?
            if [ -f "$dst" ]; then echo "[$(date '+%F %T')] ✅ $rel 完成（rc=$rc）"; ok=1; ok_n=$((ok_n + 1)); break; fi
            new_sz=0; [ -f "$inc" ] && new_sz=$(stat -c %s "$inc" 2>/dev/null || echo 0)
            echo "[$(date '+%F %T')] ⚠️ $rel 未完成（rc=$rc；${sz} → ${new_sz} bytes），${MVH_RETRY_SLEEP}s 后重试同一文件"
            sleep "$MVH_RETRY_SLEEP"
        done
        if [ "$ok" != "1" ]; then
            echo "[$(date '+%F %T')] ❌ $rel 重试 $MVH_FILE_RETRIES 次失败，停止在此文件（续跑重试本文件）"; fail_n=$((fail_n + 1)); break
        fi
    done
    echo "🎉 [15-serial] 结束：完成 $ok_n / ${#files[@]}，失败 $fail_n"
    [ "$fail_n" = "0" ]
    exit $?
fi

[ "$cmd" = "run" ] || die "未知子命令 $cmd（run | run-serial | status | list）"
log="$LOGD/serial_$(date +%Y%m%d_%H%M%S).log"
export MVH_ROOT MVH_SETS MVH_FILE_RETRIES MVH_RETRY_SLEEP
export MODELSCOPE_API_TOKEN="${MODELSCOPE_API_TOKEN:-}"
echo "🚀 [15] MVHumanNet++ $REPO sets=[$MVH_SETS] → $RAW（单文件串行，--max-workers 1）"
echo "   日志：$log"
nohup bash "$0" run-serial > "$log" 2>&1 < /dev/null &
echo "   pid $!"