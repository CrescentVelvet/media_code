#!/usr/bin/env bash
# 16 号：WildRGB-D（HF model 仓 `hongchi/wildrgbd`，93 个分卷 ≈3.37 TB，46 类）下载薄壳。
# 复用 canada_h100/14_download_dl3dv.py（通用 HF 下载器：Range 续传、.part + _manifest.json、sha256/size 校验），
# 这里只做新路径 + nohup + 重试。解压仍用 canada_h100/68 号（分卷 zip 拼接 + python 解压）。
#
# 用法（登录节点）：
#   bash dubai_h100/16_wildrgbd_download.sh run          # nohup 下载全部类别（默认排除已下完的 razor）
#   bash dubai_h100/16_wildrgbd_download.sh status       # 各类别分卷是否下齐、体积、进程
#   WR_INCLUDE='^(bottle|cup)' bash ... run              # 只下指定类别（正则，匹配文件路径开头）
#   可选：WR_JOBS=4（并发文件数）WR_RETRIES=10
# ⚠️ HF 令牌读 ~/.cache/huggingface/token（14 号自带）；gated 仓需先在网页 Agree。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"
WR_ROOT="${WR_ROOT:-$DATASETS_DIR/wildrgbd}"
PARTS="$WR_ROOT/parts"; LOGD="$WR_ROOT/logs"; mkdir -p "$PARTS" "$LOGD"
DL14="${REPO_DIR:-$(dirname "$SCRIPT_DIR")}/canada_h100/14_download_dl3dv.py"
# 用系统 python3（14 号是纯标准库）：twoxplat 环境的 python 没有系统 CA，HF 的 HTTPS 会报 CERTIFICATE_VERIFY_FAILED
WR_PY="${WR_PY:-python3}"
WR_JOBS="${WR_JOBS:-4}"
WR_RETRIES="${WR_RETRIES:-10}"
WR_INCLUDE="${WR_INCLUDE:-^(?!razor)}"
cmd="${1:-run}"

if [ "$cmd" = "status" ]; then
    running=0
    for p in $(pgrep -f "[h]ongchi/wildrgbd" || true); do [ "$(cut -c1-6 /proc/$p/comm 2>/dev/null)" = "python" ] && running=$((running + 1)); done
    echo "🔍 [16] WildRGB-D  下载进程：$running   分卷目录：$PARTS"
    cats=$(ls "$PARTS" | sed -E 's/\.part$//; s/\.(z[0-9]+|zip)$//' | grep -v '^_' | sort -u)
    full=0; part=0
    for c in $cats; do
        if [ -f "$PARTS/$c.zip" ] && ! ls "$PARTS/$c".*.part >/dev/null 2>&1; then full=$((full + 1)); else part=$((part + 1)); echo "  ⏳ $c：$(ls "$PARTS/$c".* 2>/dev/null | wc -l) 个文件（含 .part）"; fi
    done
    echo "   下齐类别：$full / 46；进行中：$part；体积：$(du -sh "$PARTS" 2>/dev/null | cut -f1)；解压产物：$(ls "$WR_ROOT/data" 2>/dev/null | tr '\n' ' ')"
    echo "   日志：$(ls -t "$LOGD"/*.log 2>/dev/null | head -1)"
    [ -n "$(ls -t "$LOGD"/*.log 2>/dev/null | head -1)" ] && tail -n 2 "$(ls -t "$LOGD"/*.log | head -1)" | cut -c1-120
    exit 0
fi

[ "$cmd" = "run" ] || die "未知子命令 $cmd（run | status）"
[ -f "$DL14" ] || die "缺 $DL14"
log="$LOGD/download_$(date +%Y%m%d_%H%M%S).log"
echo "🚀 [16] WildRGB-D → $PARTS  include='$WR_INCLUDE'  jobs=$WR_JOBS  HEAD=$(git -C "${REPO_DIR:-$(dirname "$SCRIPT_DIR")}" rev-parse --short HEAD 2>/dev/null || echo na)"
echo "   日志：$log"
nohup bash -c '
for i in $(seq 1 '"$WR_RETRIES"'); do
    echo "[$(date "+%F %T")] 第 $i 次启动"
    ionice -c3 nice -n 10 "'"$WR_PY"'" "'"$DL14"'" --repo hongchi/wildrgbd --repo-type model --out "'"$PARTS"'" \
        --jobs '"$WR_JOBS"' --include "'"$WR_INCLUDE"'" && { echo "[$(date "+%F %T")] ✅ 下载完成"; exit 0; }
    echo "[$(date "+%F %T")] ⚠️ 第 $i 次中断，$((i * 30))s 后续传"; sleep $((i * 30))
done
echo "❌ 重试耗尽，重跑 run 续传"; exit 1' </dev/null >> "$log" 2>&1 &
echo "   pid $!"
