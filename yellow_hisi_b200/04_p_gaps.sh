#!/usr/bin/env bash
# 04_p_gaps.sh —— 建环境前的最后一轮：补齐 4 个未查清项
#
# 为什么需要（2026-12-11 实测后梳理）：
#   前三轮已确认：GPU 7 张可用、conda 26.9.4、CUDA 12.8/13.x 可装、cu128 wheel 可达。
#   但 10 号建环境还会踩这 4 处，任一不通都会中途失败：
#     ① **pypi 不通** → requirements.txt 装不了（实测 N=net=hf,pt，pypi 不在其中）
#     ② **vlfeat.org 不通** → VGG19 权重(548MB)下不到，11 号会卡，且 os.system 失败不报错
#     ③ **github 不通** → 2Xplat 仓 / gsplat fork / glm 头拿不到（codeload 是否可用要确认）
#     ④ **系统 gcc 版本** → 装 gxx_linux-64=12 编 gsplat，glibc 太旧会失败
#   ①③ 是网络、②是网络+静默失败、④是编译链，都只能实测。
#
# 用法：
#   bash yellow_hisi_b200/04_p_gaps.sh
#   # 贴 VERDICT4 那一行即可（细节在 /tmp/hisi_b200_gaps.log）
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG="${PROBE_LOG:-/tmp/hisi_b200_gaps.log}"
: > "$LOG" 2>/dev/null || LOG="/dev/null"
log() { printf '%s\n' "$*" >> "$LOG" 2>/dev/null; }
log "=== gaps $(date '+%F %T %Z') ==="

# ── ① pypi 替代源（pypi.org 实测不通，找一个通的）──
PYPI=""
if command -v curl >/dev/null 2>&1; then
  for pair in \
      "tuna|https://pypi.tuna.tsinghua.edu.cn/simple/numpy/" \
      "aliyun|https://mirrors.aliyun.com/pypi/simple/numpy/" \
      "ustc|https://mirrors.ustc.edu.cn/pypi/simple/numpy/" \
      "tencent|https://mirrors.cloud.tencent.com/pypi/simple/numpy/" \
      "huawei|https://repo.huaweicloud.com/repository/pypi/simple/numpy/" \
      "pypi|https://pypi.org/simple/numpy/" \
      "files|https://files.pythonhosted.org/"; do
    _k=${pair%%|*}; _u=${pair#*|}
    _c=$(curl -sS -m 10 -o /dev/null -w '%{http_code}' "$_u" 2>/dev/null); _rc=$?
    if [ "$_c" = "000" ] || [ -z "${_c:-}" ] || [ "$_rc" -ne 0 ]; then
      log "pypi-$_k 不通 rc=$_rc"
    else
      log "pypi-$_k 通 code=$_c"
      PYPI="${PYPI:+${PYPI},}${_k}"
    fi
  done
fi
[ -z "$PYPI" ] && PYPI="NONE"

# ── ② vlfeat.org（VGG19 权重 548MB，os.system wget 失败不报错）──
VL="?"
if command -v curl >/dev/null 2>&1; then
  _c=$(curl -sS -m 12 -o /dev/null -w '%{http_code}' \
       "https://www.vlfeat.org/matconvnet/models/imagenet-vgg-verydeep-19.mat" 2>/dev/null)
  _rc=$?
  # 只发 HEAD 探测，不真下 548MB
  _c2=$(curl -sS -m 12 -I -o /dev/null -w '%{http_code}' \
        "https://www.vlfeat.org/matconvnet/models/imagenet-vgg-verydeep-19.mat" 2>/dev/null)
  _rc2=$?
  log "vlfeat GET code=$_c rc=$_rc ; HEAD code=$_c2 rc=$_rc2"
  if [ "$_c2" = "200" ] || [ "$_c" = "200" ]; then VL="yes"; else VL="NO"; fi
  # 备用镜像
  for pair in "hf|https://huggingface.co" "hm|https://hf-mirror.com"; do
    _k=${pair%%|*}; _u=${pair#*|}
    _cc=$(curl -sS -m 8 -o /dev/null -w '%{http_code}' "$_u" 2>/dev/null); _rr=$?
    log "vlfeat 备选 $_k code=$_cc rc=$_rr"
  done
fi

# ── ③ github：HTTPS 与 SSH 分开测，且要重试 ──
# ⚠️ 2026-12-11 踩坑：原探针只测 HTTPS(443)，得出 GH=NONE，
#    但峰哥的 media_code 远端是 git@github.com（SSH 22 端口）且 clone 成功
#    → **SSH 和 HTTPS 可能一个通一个不通**，必须分开测。
# ⚠️ 且 github 时通时断（01 轮 net=hf,pt 不含 gh；02 轮 GH=pytorch-whl 通），
#    所以每个源重试 3 次、间隔 2 秒，**一次不通不等于不可用**。
GH=""

# 3a. HTTPS 侧（curl）
if command -v curl >/dev/null 2>&1; then
  for pair in \
      "https-gh|https://github.com/HwasikJeong/2Xplat" \
      "https-cl2x|https://codeload.github.com/HwasikJeong/2Xplat/tar.gz/refs/heads/main" \
      "https-clgs|https://codeload.github.com/QitaoZhao/gsplat/tar.gz/refs/heads/main" \
      "https-clglm|https://codeload.github.com/g-truc/glm/tar.gz/refs/heads/master" \
      "https-gitee|https://gitee.com" ; do
    _k=${pair%%|*}; _u=${pair#*|}
    _hit=""
    for _try in 1 2 3; do
      _c=$(curl -sS -m 15 -o /dev/null -w '%{http_code}' "$_u" 2>/dev/null); _rc=$?
      if [ "$_c" != "000" ] && [ -n "${_c:-}" ] && [ "$_rc" -eq 0 ]; then
        _hit="$_c"; break
      fi
      log "gh-$_k 第${_try}次 不通 rc=$_rc code=$_c"
      [ "$_try" -lt 3 ] && sleep 2
    done
    if [ -n "$_hit" ]; then
      log "gh-$_k 通 code=$_hit"
      GH="${GH:+${GH},}${_k}"
    fi
  done
fi

# 3b. SSH 侧（22 端口）：git ls-remote 是最接近「真能 clone」的判据
#     比 curl 更可信 —— 10 号实际用的是 git clone，不是 curl
if command -v git >/dev/null 2>&1; then
  for pair in \
      "ssh-2xplat|git@github.com:HwasikJeong/2Xplat.git" \
      "ssh-gsplat|git@github.com:QitaoZhao/gsplat.git" \
      "ssh-glm|git@github.com:g-truc/glm.git" ; do
    _k=${pair%%|*}; _u=${pair#*|}
    _hit=""
    _why=""
    for _try in 1 2 3; do
      _err=$(GIT_TERMINAL_PROMPT=0 \
             GIT_SSH_COMMAND="ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=15" \
             git ls-remote --heads "$_u" 2>&1 >/dev/null)
      if [ $? -eq 0 ]; then _hit="yes"; break; fi
      # 区分失败原因：网络层 vs 认证层 vs 仓库层 —— 混为一谈会误导判断
      case "$_err" in
        *"Connection timed out"*|*"Connection refused"*|*"Could not resolve"*|*"Network is unreachable"*|*"Operation timed out"*)
            _why="NET" ;;
        *"Permission denied"*|*"publickey"*)
            _why="AUTH" ;;                      # 端口通但 key 不认 → 这台机器没配 GitHub key
        *"Repository not found"*|*"not found"*)
            _why="REPO" ;;                      # 仓不存在或无权限
        *)  _why="OTHER" ;;
      esac
      log "gh-$_k 第${_try}次 失败 原因=$_why  stderr=$(echo "$_err" | head -2 | tr '\n' ' ')"
      [ "$_try" -lt 3 ] && sleep 2
    done
    if [ -n "$_hit" ]; then
      log "gh-$_k SSH 可达"
      GH="${GH:+${GH},}${_k}"
    else
      # 把失败原因也带进短码，避免「不通」被误解成「不可用」
      GH="${GH:+${GH},}${_k}:${_why:-?}"
    fi
  done
  # 单独测 22 端口连通性（不依赖 key 是否配好）
  if command -v timeout >/dev/null 2>&1; then
    if timeout 8 bash -c 'cat < /dev/null > /dev/tcp/github.com/22' 2>/dev/null; then
      log "github.com:22 端口 TCP 可达"
      GH="${GH:+${GH},}tcp22"
    else
      log "github.com:22 端口 TCP 不可达"
    fi
    if timeout 8 bash -c 'cat < /dev/null > /dev/tcp/github.com/443' 2>/dev/null; then
      log "github.com:443 端口 TCP 可达"
      GH="${GH:+${GH},}tcp443"
    else
      log "github.com:443 端口 TCP 不可达"
    fi
  fi
fi
[ -z "$GH" ] && GH="NONE"

# ── ④ 编译链：系统 gcc / glibc（装 gxx_linux-64=12 编 gsplat）──
GCC="none"
if command -v gcc >/dev/null 2>&1; then
  GCC=$(gcc -dumpfullversion 2>/dev/null || gcc -dumpversion 2>/dev/null || echo "?")
fi
# ⚠️ 不能简单抓末尾数字：`ldd (cygwin) 3.6.9` 会抓成 6.9（本机实测踩过）。
#    Linux 是 `ldd (GNU libc) 2.31`，只认 2.x 这种形态。
GLIBC="?"
if command -v ldd >/dev/null 2>&1; then
  _l=$(ldd --version 2>/dev/null | head -1)
  # 优先取 "GNU libc) X.Y" / "glibc X.Y" 形态
  _g=$(echo "$_l" | grep -oE '(GNU libc|glibc)[^0-9]*([0-9]+\.[0-9]+)' | grep -oE '[0-9]+\.[0-9]+' | head -1)
  if [ -n "$_g" ]; then
    GLIBC="$_g"
  else
    # 回退：取整行里第一个 2.x 形态（glibc 主版本一直是 2）
    _g2=$(echo "$_l" | grep -oE '\b2\.[0-9]+' | head -1)
    [ -n "$_g2" ] && GLIBC="$_g2" || GLIBC="unknown"
  fi
  log "ldd 首行: $_l"
fi
# conda-forge 的包通常要求 glibc >= 2.17；太旧会装不上或运行时报错
log "gcc=$GCC glibc=$GLIBC"
log "g++: $(command -v g++ >/dev/null 2>&1 && g++ -dumpversion 2>/dev/null || echo none)"
log "make: $(command -v make >/dev/null 2>&1 && echo yes || echo no)"
log "cmake: $(command -v cmake >/dev/null 2>&1 && cmake --version 2>/dev/null | head -1 || echo none)"
log "ninja: $(command -v ninja >/dev/null 2>&1 && echo yes || echo no)"

# glibc 是否够（< 2.17 会出问题）
GL="unknown"
case "$GLIBC" in
  2.*) _gm=$(echo "$GLIBC" | cut -d. -f2)
       if [ -n "$_gm" ] && [ "$_gm" -ge 17 ] 2>/dev/null; then GL="ok"
       elif [ -n "$_gm" ]; then GL="OLD:$GLIBC"
       fi ;;
esac

# ── ⑤ 额外：2Xplat 要 python 3.12，确认 conda 能建 ──
PY312="no-conda"
if [ -n "$(command -v conda 2>/dev/null)" ] || [ -f "$HOME/miniconda3/bin/conda" ] || [ -f "$HOME/miniconda3/condabin/conda" ]; then
  # shellcheck disable=SC1091
  source "$SCRIPT_DIR/_conda.sh" 2>/dev/null
  if hq_conda_ensure 2>/dev/null; then
    PY312=$(conda search -c conda-forge --override-channels "python=3.12" 2>/dev/null \
            | grep -oE '3\.12\.[0-9]+' | tail -1)
    [ -z "$PY312" ] && PY312="NONE"
    log "python 3.12 可用: $PY312"
  fi
fi

# ── ⑥ 已有 env 能不能直接用（省掉建环境）──
EXIST="no-conda"
if hq_conda_ensure 2>/dev/null; then
  # finesplat env 里有没有 torch + gsplat
  _fp="$(conda info --base 2>/dev/null)/envs/finesplat"
  if [ -d "$_fp" ]; then
    _t=$("$_fp/bin/python" -c 'import torch;print(torch.__version__)' 2>/dev/null || echo none)
    _g=$("$_fp/bin/python" -c 'import gsplat;print(gsplat.__version__)' 2>/dev/null || echo none)
    log "finesplat env: torch=$_t gsplat=$_g"
    EXIST="fp:torch=${_t},gsplat=${_g}"
  else
    EXIST="nofp"
  fi
fi

# V=脚本版本：确认跑的是含 SSH 探测的新版（2=含 HTTPS/SSH 分测+重试+端口探测）
VER=2
echo "VERDICT4: V=$VER PYPI=$PYPI VL=$VL GH=$GH GCC=$GCC GLIBC=$GLIBC GL=$GL PY312=$PY312 EXIST=$EXIST"
echo "（细节见 $LOG ；只贴 VERDICT4 那一行即可）"
