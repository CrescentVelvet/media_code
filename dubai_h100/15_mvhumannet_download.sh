#!/usr/bin/env bash
# 15 号：MVHumanNet++（ModelScope `GAP-Lab/MVHumanNet_plusplus`）下载薄壳，接替旧 canada_h100/66 号（路径已随账号迁移失效）。
# 数据（12-23 实测清单）：main/main_data.tar.gz.part_000…023（24 卷 ≈1.11 TB）、depth/…part_000…009（≈0.45 TB）、
#   normal/…part_000…004（≈0.22 TB）。每套是单个 tar.gz 切成的分卷，下齐后按序 cat 再解压（解压脚本待写）。
# 断点：modelscope SDK 对 .incomplete 续传；本脚本外层再套重试循环。
# ⚠️ 2026-12-29：高并发反复断线后 SDK 会把文件标 DEFERRED（E1020 recovery budget exhausted）且不再自动重试，
#    必须带 --retry-failed 才能重置预算——已写进命令；并发别开太高（12 路实测打满预算，改 8 路）。
#
# 用法（登录节点）：
#   bash dubai_h100/15_mvhumannet_download.sh run            # nohup + ionice -c3 后台下 main（默认）；MVH_SETS="main depth" 可多套
#   bash dubai_h100/15_mvhumannet_download.sh status         # 各套分卷完成数 / 未完成数 / 体积 / 进程
#   bash dubai_h100/15_mvhumannet_download.sh list           # 列远端文件清单（顺带验证授权）
#   可选环境变量：MVH_JOBS=4（并发文件数）MVH_RETRIES=20
# ⚠️ 令牌：12-24 实测匿名即可列清单与下载；若报 dataset not found，把 ModelScope 访问令牌写入
#    $DATASETS_DIR/_tools/ms_token（chmod 600，不入库），本脚本会读到并 export MODELSCOPE_API_TOKEN。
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
MVH_JOBS="${MVH_JOBS:-4}"
MVH_RETRIES="${MVH_RETRIES:-20}"
TOKEN_FILE="${DATASETS_DIR}/_tools/ms_token"
expected() { case "$1" in main) echo 24;; depth) echo 10;; normal) echo 5;; *) echo "?";; esac; }
[ -x "$MS_PY" ] || die "缺 $MS_PY"
if [ -z "${MODELSCOPE_API_TOKEN:-}" ] && [ -f "$TOKEN_FILE" ]; then
    export MODELSCOPE_API_TOKEN; MODELSCOPE_API_TOKEN="$(tr -d '[:space:]' < "$TOKEN_FILE")"
fi
cmd="${1:-run}"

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
        printf "  %-7s ✅ %s/%s 卷  ⏳ %s 卷未完   %s\n" "$s" "$done_n" "$(expected $s)" "$inc_n" "$(du -sh "$RAW/$s" 2>/dev/null | cut -f1)"
    done
    echo "   日志：$LOGD/download_*.log（末行：$(tail -n 1 "$LOGD"/download_*.log 2>/dev/null | tail -1 | cut -c1-100)）"
    exit 0
fi

[ "$cmd" = "run" ] || die "未知子命令 $cmd（run | status | list）"
inc=(); for s in $MVH_SETS; do inc+=(--include "$s/*"); done
log="$LOGD/download_$(date +%Y%m%d_%H%M%S).log"
echo "🚀 [15] MVHumanNet++ $REPO sets=[$MVH_SETS] jobs=$MVH_JOBS → $RAW"
echo "   日志：$log"
# 日志里可能出现带签名的下载 URL，落盘前把凭据参数打码
nohup bash -c '
for i in $(seq 1 '"$MVH_RETRIES"'); do
    echo "[$(date "+%F %T")] 第 $i 次启动"
    ionice -c3 nice -n 10 "'"$MS_PY"'" -c "import sys; from modelscope_hub.cli.main import run_cmd; sys.exit(run_cmd())" \
        download --dataset "'"$REPO"'" --local_dir "'"$RAW"'" '"${inc[*]}"' \
        --max-workers '"$MVH_JOBS"' --continue-on-error --retry-failed && { echo "[$(date "+%F %T")] ✅ 下载完成"; exit 0; }
    echo "[$(date "+%F %T")] ⚠️ 第 $i 次中断，$((i * 30))s 后续传"; sleep $((i * 30))
done
echo "❌ 重试耗尽，重跑 run 续传"; exit 1' </dev/null 2>&1 | sed -u -E "s/(token|Token|Signature|Credential|security-token|AccessKeyId)=[^& \"]+/\1=<TOKEN>/g" >> "$log" &
echo "   pid $!"
