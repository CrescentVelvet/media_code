#!/usr/bin/env bash
# 417 组上传的**托管入口**：两段式 + tmux 防断线 + 可续跑。
#
# 为什么要这层：42.24 GB 的 RGB 段约 9.6 h、补齐 depths 再 117.15 GB 约 26.7 h，
# 一次跑满 36 h 期间 WSL 会话关闭 / Windows 重启 / SSH 抖动都会杀掉前台进程。
# 直接 `bash 52_ue_upload.sh` 是前台进程，关终端就没；这里把它挂到 tmux 会话下。
#
# 在 **Windows 侧**一条命令（推荐，不用先进 WSL）：
#   wsl -d Ubuntu2404 -- bash /mnt/c/code/media_code/canada_h100/52b_run_upload.sh
#
# 在 **WSL 内**等价：
#   bash /mnt/c/code/media_code/canada_h100/52b_run_upload.sh
#
# 参数：
#   all           （默认）段1 RGB 42.24 GB → 段2 补 depths 117.15 GB
#   rgb           只跑段1（42.24 GB，训练立刻能开）
#   depths        只跑段2（补 depths；段1 已传过则 rsync 秒过）
#   --attach      前台 attach 到 tmux（默认后台起，打印监控命令）
#   --dry-run     两段都加 --dry-run，只列清单不传（首次建议先跑一次）
#   --self-test   用假命令验证控制流/日志/退出码，不碰真实数据（本机验证用）
#   -h, --help    帮助
#
# 监控：
#   tmux attach -t ue_upload_417                     # 实时看进度（Ctrl-b d 脱离）
#   tail -c 3000 ~/ue_upload_logs/latest/seg1_rgb.log | tr '\r' '\n' | tail -3
#   cat ~/ue_upload_logs/latest/STATUS               # ok / failed <exit> / running
#
# 断线续跑：直接重跑同一条命令。rsync 跳过「大小+mtime 一致」的已完成文件，
#   --partial-dir 保留半截文件块级续传，不会从头来。
#
# ⚠️ **脚本快照（2026-12-15 加，血的教训）**：
#   bash 执行脚本时是**按字节偏移边读边执行**，不是先全载入内存。若在运行期间
#   编辑同一个 .sh 文件（行数变长/变短），读指针会落到字符串中间，报出莫名其妙
#   的 `unexpected EOF while looking for matching '"'`。
#   实测事故：2026-12-14 22:25 起跑，跑到 04:47 rsync 已 100% 完成、对拍也通过，
#   却在脚本末尾报"第 340 行引号未闭合"退出码 2，害得整段被记成 failed。
#   → 本脚本现在启动时把 52 号 **copy 到日志目录跑**，源文件之后怎么改都不影响。
#
# 退出码沿用 52 号：0 成功 / 2 参数错误 / 3 远端空间不足 / 4 重试耗尽 / 5 对拍不一致

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 允许外部指定 52 号的真实位置：本脚本被快照到 ~/.cache 后运行时，
# SCRIPT_DIR 变成快照目录（里面没有 52 号），必须靠这个变量回指真实仓库。
UPLOAD="${UE_UPLOAD_SCRIPT:-$SCRIPT_DIR/52_ue_upload.sh}"
SESSION="ue_upload_417"
MODE="all"
DRY=0
ATTACH=0
SELF_TEST=0

while [ $# -gt 0 ]; do
  case "$1" in
    all|rgb|depths) MODE="$1"; shift ;;
    --attach)       ATTACH=1; shift ;;
    --dry-run)      DRY=1; shift ;;
    --self-test)    SELF_TEST=1; shift ;;
    -h|--help)
      awk 'NR>1 { if ($0 !~ /^#/) exit; sub(/^# ?/, ""); print }' "$0"
      exit 0 ;;
    *) echo "未知参数：$1（用 --help 看用法）" >&2; exit 2 ;;
  esac
done

[ -f "$UPLOAD" ] || { echo "❌ 找不到 $UPLOAD" >&2; exit 2; }
command -v tmux >/dev/null 2>&1 || {
  echo "❌ 找不到 tmux。装一个：sudo apt install -y tmux" >&2; exit 2; }

# ---------- 自动进入 tmux ----------
# 已在 tmux 内（$TMUX 非空）或 self-test 时不再嵌套
if [ -z "${TMUX:-}" ] && [ "$SELF_TEST" -eq 0 ]; then
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "⚠️  tmux 会话 '$SESSION' 已存在，说明上一次还在跑。"
    echo "    看进度：tmux attach -t $SESSION"
    echo "    确认已死后重开：tmux kill-session -t $SESSION 再跑本脚本"
    [ "$ATTACH" -eq 1 ] && exec tmux attach -t "$SESSION"
    exit 2
  fi
  # 把当前参数原样带到 tmux 里的自己（去掉 --attach 避免递归歧义）
  ARGS=("$MODE")
  [ "$DRY" -eq 1 ] && ARGS+=(--dry-run)

  # ⚠️ tmux 里跑**本脚本的快照**，不是源文件。
  # 原因同上：tmux 内的 52b 进程会一直阻塞在 seg_run 的 `bash "$SNAP" | tee` 上，
  # 整个上传期间（最长 36 h）都活着；任务结束后它还要继续读自己的后续行。
  # 若不冻结，运行期间编辑 52b 同样会读到错位的字节偏移。
  SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"
  RUNNER_DIR="$HOME/.cache/ue_upload_runner"
  mkdir -p "$RUNNER_DIR" || { echo "❌ 无法创建 $RUNNER_DIR" >&2; exit 2; }
  RUNNER="$RUNNER_DIR/52b_$(date '+%Y%m%d_%H%M%S').sh"
  cp -p "$SELF" "$RUNNER" || { echo "❌ 无法创建自身快照 $RUNNER" >&2; exit 2; }
  bash -n "$RUNNER" || { echo "❌ 自身快照语法不合法：$RUNNER" >&2; exit 2; }

  echo "🚀 后台启动 tmux 会话 '$SESSION'（mode=$MODE dry=$DRY）"
  echo "   自身快照：$RUNNER"
  tmux new-session -d -s "$SESSION" \
    "UE_UPLOAD_SCRIPT='$UPLOAD' bash '$RUNNER' ${ARGS[*]}"
  sleep 1
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "   ✅ 已起。会话存在说明任务在跑（或刚结束）"
  else
    echo "   ❌ tmux 会话没起来，改为前台执行以便看报错" >&2
    exec bash "$0" "$MODE" $([ "$DRY" -eq 1 ] && echo --dry-run)
  fi
  echo ""
  echo "监控命令（复制即用）："
  echo "  tmux attach -t $SESSION"
  echo "  tail -c 3000 ~/ue_upload_logs/latest/seg*.log | tr '\\r' '\\n' | tail -5"
  echo "  cat ~/ue_upload_logs/latest/STATUS"
  [ "$ATTACH" -eq 1 ] && exec tmux attach -t "$SESSION"
  exit 0
fi

# ---------- 以下在 tmux 内执行 ----------
LOG_ROOT="$HOME/ue_upload_logs"
RUN_TS="$(date '+%Y%m%d_%H%M%S')"
LOG_DIR="$LOG_ROOT/$RUN_TS"
mkdir -p "$LOG_DIR"
ln -sfn "$LOG_DIR" "$LOG_ROOT/latest"
STATUS="$LOG_DIR/STATUS"

log()  { echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a "$LOG_DIR/run.log"; }
set_status() { echo "$*" > "$STATUS"; }

# ---------- 冻结 52 号快照 ----------
# 必须：bash 是边读边执行，跑着的脚本被编辑会读错位（见文件头说明）。
# copy 而非 symlink：symlink 指向的还是源文件，改动照样穿透。
SNAP="$LOG_DIR/52_ue_upload.snapshot.sh"
if [ "$SELF_TEST" -eq 0 ]; then
  cp -p "$UPLOAD" "$SNAP" || { echo "❌ 无法创建脚本快照 $SNAP" >&2; exit 2; }
  # 校验快照自身语法，避免快照半截（cp 期间被写）
  bash -n "$SNAP" || { echo "❌ 快照语法不合法（源文件可能正在被写）：$SNAP" >&2; exit 2; }
  chmod +x "$SNAP" 2>/dev/null || true
fi

set_status "running mode=$MODE dry=$DRY start=$RUN_TS"
log "════ 417 组上传开始 mode=$MODE dry=$DRY ════"
log "日志目录：$LOG_DIR"
[ "$SELF_TEST" -eq 0 ] && log "脚本快照：$SNAP（源文件此后可安全编辑）"

# 段定义：名字 | 说明 | 52 号参数
seg_run() {
  local name="$1" desc="$2"; shift 2
  local logf="$LOG_DIR/${name}.log"
  local extra=("$@")
  [ "$DRY" -eq 1 ] && extra+=(--dry-run)

  log "── 段 $name 开始：$desc"
  log "   命令：52_ue_upload.snapshot.sh ${extra[*]}"

  if [ "$SELF_TEST" -eq 1 ]; then
    # self-test：用一个假命令走完全部控制流（含失败分支验证在 seg_run 外的 SELF_TEST_FAIL）
    if [ "${SELF_TEST_FAIL:-0}" = "1" ]; then
      echo "fake failure" >&2; return 7
    fi
    echo "fake upload ok $name ${extra[*]}" | tee -a "$logf"
    return 0
  fi

  # 跑**快照**而不是 $UPLOAD：源文件在跑期间被编辑不会污染已启动的进程
  # 管道 + PIPESTATUS：tee 会吞退出码，必须取 rsync 那个
  bash "$SNAP" "${extra[@]}" 2>&1 | tee -a "$logf"
  local rc=${PIPESTATUS[0]}
  if [ "$rc" -eq 0 ]; then
    log "✅ 段 $name 完成（退出码 0）"
  else
    log "❌ 段 $name 失败（退出码 $rc），详见 $logf"
  fi
  return "$rc"
}

RC=0
case "$MODE" in
  all)
    seg_run seg1_rgb    "段1 纯 RGB 42.24 GB（不含 depths）"  raw --no-depths || RC=$?
    if [ "$RC" -eq 0 ]; then
      seg_run seg2_depths "段2 补齐 depths 117.15 GB（段1 已传部分会跳过）" raw
      RC=$?
    else
      log "⛔ 段1 未成功，跳过段2（先修好再重跑；已传文件不会重传）"
    fi
    ;;
  rgb)
    seg_run seg1_rgb "段1 纯 RGB 42.24 GB（不含 depths）" raw --no-depths; RC=$?
    ;;
  depths)
    seg_run seg2_depths "段2 补齐 depths 117.15 GB" raw; RC=$?
    ;;
esac

if [ "$RC" -eq 0 ]; then
  set_status "ok mode=$MODE finish=$(date '+%Y%m%d_%H%M%S')"
  log "🎉 全部完成。远端目录见 52 号末尾的 du 输出。"
else
  set_status "failed rc=$RC mode=$MODE finish=$(date '+%Y%m%d_%H%M%S')"
  log "❌ 失败退出码=$RC。修好后重跑同一条命令即可续传。"
fi
exit "$RC"
