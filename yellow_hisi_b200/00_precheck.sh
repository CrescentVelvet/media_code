#!/usr/bin/env bash
# 00_precheck.sh —— 黄区海思 B200 单机一次性自检（只读，不写任何东西、不占 GPU）
#
# AI 无法登录这台机器，所以本脚本的目的只有一个：
#   把「我判断不了、必须你告诉我」的东西一次打全，省掉挤牙膏式来回。
#
# 用法（在服务器上）：
#   cd <代码仓>/media_code/yellow_hisi_b200
#   HQ_MODEL_DIR=/path/model HQ_DATA_DIR=/path/data HQ_OUT_DIR=/path/out \
#     bash 00_precheck.sh 2>&1 | tee ~/precheck_$(date +%Y%m%d_%H%M).log
#
# 变量都可缺省：缺哪个就报哪个，不中断，方便你一次看到全部缺口。
# 末尾必须有 HQ_PRECHECK_DONE，没看到说明脚本中途死了。
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"

hr() { printf '%s\n' "────────────────────────────────────────────────────────────"; }
sec() { echo; echo "## $*"; hr; }

echo "🚀 [00_precheck] 黄区保密服务器自检  $(date '+%Y-%m-%d %H:%M:%S %Z')"

sec "1. 代码版本（贴日志必须带，否则不知道对应哪版）"
if [ -d "$REPO_DIR/.git" ]; then
  echo "repo   : $REPO_DIR"
  echo "HEAD   : $(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo FAILED)"
  echo "branch : $(git -C "$REPO_DIR" rev-parse --abbrev-ref HEAD 2>/dev/null || echo FAILED)"
  echo "describe: $(git -C "$REPO_DIR" describe --always --dirty 2>/dev/null || echo FAILED)"
  echo "commit : $(git -C "$REPO_DIR" log --oneline -1 2>/dev/null || echo FAILED)"
  dirty=$(git -C "$REPO_DIR" status --porcelain 2>/dev/null | wc -l)
  if [ "${dirty:-0}" -gt 0 ]; then
    echo "⚠️  工作区有 $dirty 处未提交改动 —— 这不是干净版本，结果不可与 commit 对应"
    git -C "$REPO_DIR" status --porcelain 2>/dev/null | head -20
  else
    echo "✅ 工作区干净"
  fi
else
  echo "❌ $REPO_DIR 不是 git 仓库（代码怎么来的？手动拷贝？）"
fi

sec "2. 机器与系统"
echo "hostname : $(hostname 2>/dev/null || echo '?')"
echo "kernel   : $(uname -srm 2>/dev/null || echo '?')"
echo "os       : $( (grep -h '^PRETTY_NAME' /etc/os-release 2>/dev/null || echo '未知') | cut -d= -f2- | tr -d '\"')"
echo "cpu      : $(nproc 2>/dev/null || echo '?') 核"
echo "内存     : $(free -g 2>/dev/null | awk '/^Mem:/{print $2" GiB total, "$7" GiB avail"}' || echo '?')"
echo "容器     : $( [ -f /.dockerenv ] && echo 'docker 容器内' || echo '非 docker（或其它容器）' )"
echo "sudo     : $( command -v sudo >/dev/null 2>&1 && echo '有' || echo '无' )"

sec "3. GPU（本机应为 B200：compute_cap 10.0 / CUDA ≥ 12.4 / 驱动 ≥ 550）"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu \
             --format=csv,noheader 2>/dev/null || echo "❌ nvidia-smi 执行失败"
  echo
  # compute_cap 是判断"卡是否被正确识别"的关键。B200 必须是 10.0；
  # 若显示 9.0 说明驱动回退或拿错卡，此时编译/训练的一切结论都不可信。
  _cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
  if [ -n "$_cap" ]; then
    case "$_cap" in
      10.0) echo "compute_cap       : $_cap  ✅ B200/Blackwell，符合预期" ;;
      9.0)  echo "compute_cap       : $_cap  ⚠️ 这是 Hopper（H100/H200），不是 B200！确认拿没拿错机器" ;;
      *)    echo "compute_cap       : $_cap  —— 与本机预期的 10.0 不符，请核对" ;;
    esac
  else
    echo "compute_cap       : 取不到 —— 多半是驱动 < 550，或 nvidia-smi 版本过旧"
  fi
  echo "CUDA 版本（驱动侧）: $(nvidia-smi 2>/dev/null | grep -o 'CUDA Version: [0-9.]*' | head -1)  —— B200 需 ≥ 12.4"
  echo "nvcc              : $(nvcc --version 2>/dev/null | grep -o 'release [0-9.]*' | head -1 || echo '未找到 nvcc（若需编译 CUDA 扩展会失败）')"
  echo "gcc / g++         : $(gcc --version 2>/dev/null | head -1 || echo '未找到 gcc')"
  echo
  echo "💡 sm_100 扩展编译是首要风险点：flash-attn / gsplat 等若在预编译 wheel 里无 sm_100，"
  echo "   需要现场编译（耗时长、易失败）。编译失败请把完整 stderr 贴回，不要只贴最后一行。"
else
  echo "❌ 没有 nvidia-smi —— 驱动未装（B200 需驱动 ≥ 550），或这台机器不带 GPU"
fi

sec "4. Python / conda"
for p in python3 python; do
  if command -v "$p" >/dev/null 2>&1; then
    echo "$p : $("$p" -c 'import sys;print(sys.version.split()[0], "|", sys.executable)' 2>/dev/null)"
  fi
done
echo "conda    : $(command -v conda >/dev/null 2>&1 && conda --version 2>/dev/null || echo '不在 PATH')"
echo "CONDA_PREFIX: ${CONDA_PREFIX:-（未激活环境）}"
echo "torch    : $(python3 -c 'import torch;print(torch.__version__, "cuda_avail=", torch.cuda.is_available(), "devs=", torch.cuda.device_count())' 2>/dev/null || echo '未安装 / 当前解释器无 torch')"

sec "5. 约定环境变量（缺哪个请补上再跑训练）"
for v in HQ_MODEL_DIR HQ_DATA_DIR HQ_OUT_DIR HQ_CONDA_ENV; do
  val=$(eval "echo \"\${$v:-}\"")
  if [ -n "$val" ]; then
    echo "✅ $v = $val"
  else
    echo "⚠️  $v 未设置"
  fi
done

sec "6. 目录可写性"
check_dir() {
  local label="$1" d="$2"
  if [ -z "$d" ]; then echo "⚠️  $label 未设置，跳过"; return; fi
  if [ ! -d "$d" ]; then echo "❌ $label 不存在: $d"; return; fi
  if [ -w "$d" ]; then
    echo "✅ $label 可写: $d"
    echo "   条目数: $(ls -1 "$d" 2>/dev/null | wc -l)"
    echo "   剩余空间: $(df -h "$d" 2>/dev/null | awk 'NR==2{print $4" / "$2" ("$5" used)"}')"
  else
    echo "❌ $label 存在但不可写: $d"
  fi
}
check_dir "权重根 HQ_MODEL_DIR" "$HQ_MODEL_DIR"
check_dir "数据根 HQ_DATA_DIR"  "$HQ_DATA_DIR"
check_dir "输出根 HQ_OUT_DIR"   "$HQ_OUT_DIR"

sec "7. 下载通道（黄区单向网络：出向拉取应通，上行上传被策略阻断）"
# 只测拉取方向。不要测 POST/上传 —— 在保密机上探测上行可能触发安全审计，收益为零。
_probe() {
  # $1=标签 $2=URL
  local label="$1" url="$2"
  if ! command -v curl >/dev/null 2>&1; then return; fi
  # -m 6 超时返回非 0，但仍可能收到响应头 → 用 http_code 判断，不看退出码
  local out rc code time
  out=$(curl -sS -m 8 -o /dev/null -w "%{http_code} %{time_total}" "$url" 2>/dev/null)
  rc=$?
  code=$(echo "$out" | awk '{print $1}')
  time=$(echo "$out" | awk '{print $2}')
  if [ "$code" = "000" ] || [ -z "${code:-}" ] || [ "$rc" -ne 0 ]; then
    printf '%-16s: ❌ 拉取不通 (rc=%s) —— 该源需人工搬运或换镜像\n' "$label" "$rc"
  else
    printf '%-16s: ✅ HTTP %s, %ss\n' "$label" "$code" "$time"
  fi
}
_probe "github.com"     "https://github.com"
_probe "pypi.org"       "https://pypi.org/simple/"
_probe "huggingface.co" "https://huggingface.co"
_probe "hf-mirror.com"  "https://hf-mirror.com"

echo
echo "⚠️  上行（git push / scp 上传）按策略应被阻断，本脚本**不测试**，请勿手动探测。"
echo "   pip 源: $(pip3 config get global.index-url 2>/dev/null || echo '未配置，走官方源')"

sec "8. 调度方式（决定训练脚本怎么写）"
if command -v sbatch >/dev/null 2>&1; then
  echo "sbatch 存在 —— 这台机器有 Slurm，训练可能需要 sbatch 提交"
else
  echo "无 sbatch —— 直接前台/nohup 跑；多卡用 torchrun"
fi
echo "tmux/screen: $(command -v tmux >/dev/null 2>&1 && echo tmux || echo '无 tmux'); $(command -v screen >/dev/null 2>&1 && echo screen || echo '无 screen')"

sec "9. 缺口汇总（这几项没填，我写不出能跑的脚本）"
missing=0
[ -z "${HQ_MODEL_DIR:-}" ] && { echo "  · HQ_MODEL_DIR 未设置"; missing=$((missing+1)); }
[ -z "${HQ_DATA_DIR:-}" ]  && { echo "  · HQ_DATA_DIR 未设置";  missing=$((missing+1)); }
[ -z "${HQ_OUT_DIR:-}" ]   && { echo "  · HQ_OUT_DIR 未设置";   missing=$((missing+1)); }
[ "$missing" -eq 0 ] && echo "  ✅ 路径变量齐了（仅代表已设置，是否真存在见第 6 节）"

echo
echo "🎉 HQ_PRECHECK_DONE  —— 把上面整段贴回给 AI"
