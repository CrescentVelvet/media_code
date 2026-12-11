#!/usr/bin/env bash
# 03_p_conda_cuda.sh —— 确认 conda 能否提供 CUDA ≥ 12.8（绕开系统 nvcc 12.1）
#
# 背景（2026-12-11 实测）：
#   系统 nvcc = 12.1 → 编不出 sm_100 kernel（Blackwell 需 CUDA Toolkit ≥ 12.8）
#   → 任何需现场编译的扩展（gsplat / flash-attn）默认必失败
#   → 唯一出路：conda 自带 CUDA Toolkit ≥ 12.8，不动系统 CUDA
#
# 本脚本只查「能不能装」和「装哪个版本」，**不实际安装**。
# 用法：
#   source ~/miniconda3/etc/profile.d/conda.sh   # 先 source，否则 conda 不在 PATH
#   bash yellow_hisi_b200/03_p_conda_cuda.sh
#   # 贴 VERDICT3 那一行即可
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG="${PROBE_LOG:-/tmp/hisi_b200_cuda.log}"
: > "$LOG" 2>/dev/null || LOG="/dev/null"
log() { printf '%s\n' "$*" >> "$LOG" 2>/dev/null; }
log "=== conda_cuda $(date '+%F %T %Z') ==="

# conda 定位（2026-12-11 修）：必须把「可执行文件」和「安装根」分开。
# 原写法 `command -v conda | sed 's|/bin/conda$||'` 只剥 /bin/conda，
# 遇到 condabin/conda 时 CO 会带上文件名，再拼 /bin/conda 就成了不存在的路径
# → CV/ENVS/FOUND 全空、FOUND=NONE 是假阴性（实测踩过）。
CND=""
for c in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniconda" "$HOME/anaconda" \
         /opt/conda /opt/miniconda3 /usr/local/miniconda3 /usr/local/anaconda3; do
  if [ -x "$c/bin/conda" ]; then CND="$c/bin/conda"; break; fi
  if [ -x "$c/condabin/conda" ]; then CND="$c/condabin/conda"; break; fi
done
if [ -z "$CND" ] && command -v conda >/dev/null 2>&1; then
  CND="$(command -v conda)"        # 直接用，不剥不拼
fi
# 从 CND 反推根目录：剥掉 /bin/conda 或 /condabin/conda
CO="${CND%/condabin/conda}"; CO="${CO%/bin/conda}"
[ -z "$CO" ] && CO="none"

# 2. conda 版本（老版本可能不支持新 channel 布局）
CV=$("$CND" --version 2>/dev/null | awk '{print $NF}')
log "conda version=$CV"

# 3. 已装环境
ENVS=$("$CND" env list 2>/dev/null | grep -v '^#' | awk '{print $1}' | grep -v '^$' | tr '\n' ',' | sed 's/,$//')
log "envs=$ENVS"

# 4. channel 是否可达（nvidia / conda-forge 装 CUDA 12.8 必需）
CH=""
for pair in "nvidia|https://conda.anaconda.org/nvidia/noarch/repodata.json" \
            "forge|https://conda.anaconda.org/conda-forge/noarch/repodata.json" \
            "defaults|https://repo.anaconda.com/pkgs/main/noarch/repodata.json" \
            "tsinghua|https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main/noarch/repodata.json" \
            "aliyun|https://mirrors.aliyun.com/anaconda/pkgs/main/noarch/repodata.json"; do
  _k=${pair%%|*}; _u=${pair#*|}
  _c=$(curl -sS -m 10 -o /dev/null -w '%{http_code}' "$_u" 2>/dev/null); _rc=$?
  if [ "$_c" = "000" ] || [ -z "${_c:-}" ] || [ "$_rc" -ne 0 ]; then
    log "$_k 不通 rc=$_rc"
  else
    log "$_k 通 code=$_c"
    CH="${CH:+${CH},}${_k}"
  fi
done
[ -z "$CH" ] && CH="NONE"

# 5. 关键：能否查到 cuda-nvcc / cuda-toolkit 的 12.8+
#    只搜索不安装；-c 指定 channel，--override-channels 避免走 defaults 拖慢
FOUND=""
for pkg in cuda-nvcc cuda-toolkit cuda-runtime; do
  _r=$("$CND" search -c nvidia --override-channels "$pkg" 2>/dev/null \
        | grep -oE '1[23]\.[0-9]+\.[0-9]+' | sort -uV | tail -6 | tr '\n' '/')
  log "$pkg 可用版本(尾部): $_r"
  [ -n "$_r" ] && FOUND="${FOUND:+${FOUND};}${pkg}=${_r}"
done
[ -z "$FOUND" ] && FOUND="NONE"

# 6. 系统 nvcc 现状（对照用）
SYSNV=$(nvcc --version 2>/dev/null | grep -o 'release [0-9.]*' | head -1 | awk '{print $2}')
[ -z "$SYSNV" ] && SYSNV="none"
log "系统 nvcc=$SYSNV"

# 7. pytorch cu128 wheel 是否可下（预编译路线的关键）
TW="?"
if command -v curl >/dev/null 2>&1; then
  _c=$(curl -sS -m 10 -o /dev/null -w '%{http_code}' \
       "https://download.pytorch.org/whl/cu128/torch/" 2>/dev/null)
  _rc=$?
  if [ "$_c" = "000" ] || [ "$_rc" -ne 0 ]; then TW="no"; else TW="yes($_c)"; fi
fi
log "pytorch cu128 wheel 可达=$TW"

echo "VERDICT3: CO=$CO CV=$CV ENVS=$ENVS CH=$CH FOUND=$FOUND SYSNV=$SYSNV TW=$TW"
echo "（细节见 $LOG ；只贴 VERDICT3 那一行即可）"
