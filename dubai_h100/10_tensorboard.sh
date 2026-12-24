#!/usr/bin/env bash
# 10 号：在登录节点后台启动 TensorBoard（只监听 127.0.0.1:6006），再看本机怎么转发。
# 用法：bash dubai_h100/10_tensorboard.sh                 # 默认看最新的 formal_* 运行目录
#       TB_DIR=<目录> PORT=6007 bash dubai_h100/10_tensorboard.sh
#       TB_DIR=. 多个运行并排看时，把 TB_DIR 指到 $E6_2_BASE（各 formal_* 子目录会显示为不同 run）
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh"
PORT="${PORT:-6006}"
if [ -z "${TB_DIR:-}" ]; then
    LATEST=$(ls -1dt "$E6_2_BASE"/formal_*_8gpu_b* 2>/dev/null | head -1)
    [ -n "$LATEST" ] || die "未找到 $E6_2_BASE/formal_*_8gpu_b*；用 TB_DIR=<目录> 指定"
    TB_DIR="$LATEST/tb"
fi
[ -d "$TB_DIR" ] || die "TB_DIR 不是目录: $TB_DIR"
mkdir -p "$E6_2_BASE/logs"
LOG="$E6_2_BASE/logs/tensorboard_${PORT}.log"
ENV_BIN="$(dirname "$E6_2_PY")"
[ -f "$ENV_BIN/tensorboard" ] || die "环境里没有 tensorboard：$ENV_BIN/tensorboard"

# 环境里的 tensorboard 启动脚本的 shebang 指向迁移前的路径，所以用 python 直接运行它
if ss -tln 2>/dev/null | grep -q ":${PORT} "; then
    warn "端口 $PORT 已被占用，沿用已有服务（不重复启动）"
else
    nohup "$E6_2_PY" "$ENV_BIN/tensorboard" --logdir "$TB_DIR" --host 127.0.0.1 --port "$PORT" > "$LOG" 2>&1 < /dev/null &
    sleep 6
    ss -tln 2>/dev/null | grep -q ":${PORT} " && ok "TensorBoard 已启动（pid $!，日志 $LOG）" || die "启动失败，看 $LOG"
fi
echo "📊 logdir : $TB_DIR"
echo "   本机 PowerShell 执行（保持窗口运行），然后浏览器打开 http://127.0.0.1:${PORT} ："
echo "   ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L ${PORT}:127.0.0.1:${PORT} $H100_SSH"
echo "   停止：pkill -f 'tensorboard.*--port ${PORT}'"
