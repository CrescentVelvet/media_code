#!/usr/bin/env bash
# 02_p_probe2.sh —— 第二轮细化探针（针对 01_probe 的三个异常）
#
# 01_probe 实测（2026-12-11）：
#   G=B200x7  但物理 8 张 → 有卡不可见？
#   NV=LOW12.1 → 系统 CUDA 12.1，编不出 sm_100（需 >= 12.8）
#   T=NOTORCH / C=NOCONDA → torch 与 conda 都不在 PATH
#   N=net=hf,pt → github 与 pypi 不通
#
# 本脚本只回答这 5 个问题，终端仍只打一行 VERDICT2，细节落日志。
#
# 用法：
#   bash yellow_hisi_b200/02_p_probe2.sh
#   # 贴 VERDICT2 那一行即可
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
LOG="${PROBE_LOG:-/tmp/hisi_b200_probe2.log}"
: > "$LOG" 2>/dev/null || LOG="/dev/null"
log() { printf '%s\n' "$*" >> "$LOG" 2>/dev/null; }
log "=== probe2 $(date '+%F %T %Z') ==="

# ═════ Q1. 8 张卡去哪了（决定用卡编号）═════
# 关键坑：若 CUDA_VISIBLE_DEVICES 已设，程序内编号会被重排（设 "4,5" → 程序里是 0,1）
VIS="none"; NVN="?"
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  VIS="$CUDA_VISIBLE_DEVICES"
  NVN=$(echo "$CUDA_VISIBLE_DEVICES" | awk -F, '{print NF}')
  log "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES  (可见 $NVN 张，程序内编号已重排为 0..$((NVN-1)))"
else
  log "CUDA_VISIBLE_DEVICES 未设置 → 程序内编号 == 物理编号"
fi

NSMI=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')
log "nvidia-smi -L 看到 $NSMI 张"
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.used --format=csv,noheader >> "$LOG" 2>&1
nvidia-smi -L >> "$LOG" 2>&1
# 容器/权限会隐藏 GPU；看有没有 cgroup 或 MIG 相关线索
log "--- 隐藏线索 ---"
[ -f /.dockerenv ] && log "在 docker 容器内" || log "非 docker（.dockerenv 不存在）"
log "NVIDIA_VISIBLE_DEVICES=${NVIDIA_VISIBLE_DEVICES:-未设置}"
log "可读 /proc/driver/nvidia/gpus: $(ls /proc/driver/nvidia/gpus 2>/dev/null | wc -l | tr -d ' ') 个条目"
# 驱动日志里是否提到某卡掉线
# ⚠️ `grep -c` 无匹配时**已打印 0 并返回 1**，`|| echo 0` 会叠成 "0\n0"，
#    后续若做数值比较会报 integer expression expected（07 号踩过，commit 6afdf11 之后）。
_dmesg=$(dmesg 2>/dev/null | grep -ci "Xid\|fallen off\|GPU has fallen" || true)
log "dmesg Xid/掉卡计数: $_dmesg"

# GPU 总数判定
if [ "$NSMI" = "8" ]; then GP="8of8"
elif [ "$NSMI" = "7" ]; then GP="7of8?"     # 与物理 8 张不符
else GP="${NSMI}of8?"; fi

# ═════ Q2. conda 到底在哪（01 说 NOCONDA）═════
# conda 定位（2026-12-11 修）：可执行文件与安装根分开存。
# 原写法剥 /bin/conda 后又拼 /bin/conda，遇 condabin/conda 就成了不存在的路径。
CND=""
for c in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniconda" "$HOME/anaconda" \
         /opt/conda /opt/miniconda3 /usr/local/miniconda3 /usr/local/anaconda3; do
  if [ -x "$c/bin/conda" ]; then CND="$c/bin/conda"; break; fi
  if [ -x "$c/condabin/conda" ]; then CND="$c/condabin/conda"; break; fi
done
if [ -z "$CND" ] && command -v conda >/dev/null 2>&1; then
  CND="$(command -v conda)"
fi
CO="${CND%/condabin/conda}"; CO="${CO%/bin/conda}"
[ -z "$CO" ] && CO="none"
log "conda 可执行: ${CND:-none}  根目录: $CO"
[ "$CO" != "none" ] && ls "$CO/envs" 2>/dev/null >> "$LOG"

# 系统 python 有没有 torch（01 说 NOTORCH）
PYT="none"
for p in python3 python; do
  command -v "$p" >/dev/null 2>&1 || continue
  if "$p" -c "import torch,sys;print(torch.__version__)" >/dev/null 2>&1; then
    PYT="$p:$("$p" -c 'import torch;print(torch.__version__)' 2>/dev/null)"; break
  fi
done
log "带 torch 的 python: $PYT"

# ═════ Q3. 能否用 conda 装 CUDA 12.8（绕过系统 12.1）═════
# 这决定「现场编译 sm_100」这条路线是否可行
CU="unknown"
if [ "$CO" != "none" ] && [ "$CO" != "found" ]; then
  _ch=$(ls -d "$CO/pkgs"/cuda-nvcc* 2>/dev/null | head -1)
  [ -n "$_ch" ] && CU="has-pkg"
  # 看能不能列出 cuda-nvcc 这个包（不实际安装）
  if "$CND" search -c nvidia cuda-nvcc 2>/dev/null | tail -3 > /tmp/_csearch.$$ 2>&1; then
    _ver=$(grep -o '12\.[0-9]*\.[0-9]*\|13\.[0-9]*' /tmp/_csearch.$$ 2>/dev/null | sort -u | tail -3 | tr '\n' '/')
    [ -n "$_ver" ] && CU="can:$_ver"
  fi
  rm -f /tmp/_csearch.$$ 2>/dev/null
fi
log "conda 装 CUDA Toolkit 可行性: $CU"

# ═════ Q4. github 不通，那官方仓怎么拿（HYPIR/FineSplat/gsplat）═════
GH=""
if command -v curl >/dev/null 2>&1; then
  for pair in "codeload|https://codeload.github.com/XPixelGroup/HYPIR/tar.gz/refs/heads/main" \
              "ghproxy|https://ghproxy.com" \
              "gitee|https://gitee.com" \
              "pypi-ts|https://pypi.tuna.tsinghua.edu.cn/simple/" \
              "aliyun|https://mirrors.aliyun.com/pypi/simple/" \
              "pytorch-whl|https://download.pytorch.org/whl/cu128/torch/" \
              "hf-mirror|https://hf-mirror.com" \
              "modelscope|https://www.modelscope.cn"; do
    _k=${pair%%|*}; _u=${pair#*|}
    _c=$(curl -sS -m 10 -o /dev/null -w '%{http_code}' "$_u" 2>/dev/null); _rc=$?
    if [ "$_c" = "000" ] || [ -z "${_c:-}" ] || [ "$_rc" -ne 0 ]; then
      log "$_k 不通 rc=$_rc"
    else
      log "$_k 通 code=$_c"
      GH="${GH:+${GH},}${_k}"
    fi
  done
  [ -z "$GH" ] && GH="NONE"
fi

# ═════ Q5. 能否 pip install（pypi 不通时的实际可用通道）═════
PIP="?"
if command -v pip3 >/dev/null 2>&1 || command -v pip >/dev/null 2>&1; then
  _pip=$(command -v pip3 || command -v pip)
  log "pip=$_pip  index=$("$_pip" config get global.index-url 2>/dev/null || echo '未配置')"
  PIP="pip@$(echo "$_pip" | sed 's|/bin/pip.*||' | awk -F/ '{print $NF}')"
fi

echo "VERDICT2: GP=$GP NSMI=$NSMI VIS=$VIS CO=$CO PYT=$PYT CU=$CU GH=$GH PIP=$PIP"
echo "（细节见 $LOG ；只贴 VERDICT2 那一行即可）"
