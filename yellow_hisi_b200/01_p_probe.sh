#!/usr/bin/env bash
# 01_p_probe.sh —— 黄区 B200 紧凑探针：把环境判定压缩成「一行短码」
#
# 设计目标：黄区回传信息越长越麻烦，所以
#   · 终端只输出 1 行 VERDICT 短码（贴这一行就够，几十个字符）
#   · 完整细节写进本地日志（需要时再单独取某段）
#
# 用法（在仓库任意位置）：
#   bash yellow_hisi_b200/01_p_probe.sh
#   # 终端只会看到一行 VERDICT: ...，把它贴回给 AI 即可
#
# 详细日志默认在：/tmp/hisi_b200_probe.log  （可用 PROBE_LOG=改路径）
#
# 只读：不写业务文件、不占 GPU 训练、不测上传通道（保密机探测上行可能触发审计）。
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
LOG="${PROBE_LOG:-/tmp/hisi_b200_probe.log}"

: > "$LOG" 2>/dev/null || LOG="/dev/null"
log() { printf '%s\n' "$*" >> "$LOG" 2>/dev/null; }

log "=== probe $(date '+%F %T %Z') ==="
log "repo: $REPO_DIR"

# ───────── 1. 仓库 ─────────
R="?"
if [ -d "$REPO_DIR/.git" ]; then
  _h=$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo "??")
  _d=$(git -C "$REPO_DIR" status --porcelain 2>/dev/null | wc -l | tr -d ' ')
  if [ "${_d:-0}" -gt 0 ]; then R="dirty@$_h"; else R="clean@$_h"; fi
  log "git HEAD=$_h  未提交改动=$_d"
  git -C "$REPO_DIR" status --porcelain 2>/dev/null | head -15 >> "$LOG"
else
  R="NOGIT"
  log "非 git 仓库：$REPO_DIR"
fi

# ───────── 2. GPU / 驱动 ─────────
G="?"; D="?"
if command -v nvidia-smi >/dev/null 2>&1; then
  log "--- nvidia-smi ---"
  nvidia-smi --query-gpu=index,name,driver_version,memory.total,compute_cap \
             --format=csv,noheader >> "$LOG" 2>&1
  _cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
  _drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
  _n=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')
  case "$_cap" in
    10.0) G="B200x$_n" ;;
    9.0)  G="HOPPERx$_n" ;;
    "")   G="NOCAP" ;;
    *)    G="CAP$_cap" ;;
  esac
  # 驱动主版本 >= 550 才认 B200
  _dmaj=$(echo "$_drv" | cut -d. -f1)
  if [ -n "$_dmaj" ] && [ "$_dmaj" -ge 550 ] 2>/dev/null; then D="drv$_drv"; else D="DRVOLD:${_drv:-none}"; fi
  log "cap=$_cap drv=$_drv ngpu=$_n"
else
  G="NOSMI"; D="NOSMI"
  log "没有 nvidia-smi"
fi

# ───────── 3. nvcc（编 sm_100 需 >= 12.8）─────────
NV="?"
if command -v nvcc >/dev/null 2>&1; then
  _nv=$(nvcc --version 2>/dev/null | grep -o 'release [0-9.]*' | head -1 | awk '{print $2}')
  _maj=$(echo "$_nv" | cut -d. -f1); _min=$(echo "$_nv" | cut -d. -f2)
  # 分开判断，避免 &&/|| 混用带来的优先级歧义
  _ok=0
  if [ -n "$_maj" ] && [ -n "$_min" ]; then
    if [ "$_maj" -gt 12 ] 2>/dev/null; then _ok=1
    elif [ "$_maj" -eq 12 ] 2>/dev/null && [ "$_min" -ge 8 ] 2>/dev/null; then _ok=1
    fi
  fi
  if [ "$_ok" = "1" ]; then NV="ok$_nv"; else NV="LOW${_nv:-?}"; fi
  log "nvcc=$_nv  can_build_sm100=$_ok"
else
  NV="NONE"
  log "无 nvcc"
fi
log "gcc: $(gcc --version 2>/dev/null | head -1 || echo none)"

# ───────── 4. torch 真跑一次（识别到≠能用）─────────
T="?"
_py=""
for p in python3 python; do command -v "$p" >/dev/null 2>&1 && { _py="$p"; break; }; done
if [ -z "$_py" ]; then
  T="NOPY"
  log "无 python"
else
  log "--- torch ($_py) ---"
  T=$("$_py" - "$LOG" <<'PY' 2>>"$LOG"
import sys
logf = sys.argv[1] if len(sys.argv) > 1 else "/dev/null"
def w(s):
    with open(logf, "a") as f:
        f.write(s + "\n")
try:
    import torch
except Exception as e:
    w(f"import torch 失败: {e}")
    print("NOTORCH"); raise SystemExit
w(f"torch={torch.__version__} cuda={torch.version.cuda}")
if not torch.cuda.is_available():
    w("cuda 不可用")
    print("NOCUDA"); raise SystemExit
try:
    n = torch.cuda.device_count()
    cap = torch.cuda.get_device_capability(0)
    nm = torch.cuda.get_device_name(0)
    w(f"devs={n} cap={cap} name={nm}")
    a = torch.randn(512, 512, device="cuda")
    b = torch.randn(512, 512, device="cuda")
    (a @ b).sum().item()
    w("matmul OK")
    try:
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        (x @ x).sum().item()
        w("bf16 OK")
    except Exception as e:
        w(f"bf16 失败: {e}")
    # cap 走 torch 侧再确认一次
    if cap[0] == 10:
        print(f"OK-sm{cap[0]}{cap[1]}")
    elif cap[0] == 9:
        print(f"OK-HOPPER")
    else:
        print(f"OK-cap{cap[0]}.{cap[1]}")
except Exception as e:
    w(f"计算失败: {type(e).__name__}: {e}")
    print("COMPUTEFAIL")
PY
)
  [ -z "$T" ] && T="PYERR"
fi

# ───────── 5. conda ─────────
# ⚠️ conda 装完不进 PATH，需 source <prefix>/etc/profile.d/conda.sh；
#    只查 `command -v conda` 会把「装了但没 source」误判成 NOCONDA（2026-12-11 实测踩过）。
#    所以这里同时按常见安装路径直接找 bin/conda（脚本自己找，不需要手动 source）。
C="?"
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
if [ -n "$CND" ]; then
  _CO="$CO"
  _envs=$("$CND" env list 2>/dev/null | grep -v '^#' | awk '{print $1}' | grep -v '^$' | tr '\n' ',' | sed 's/,$//')
  if [ -n "$_envs" ]; then C="$_envs"; else C="NOENV"; fi
  log "conda=$_CO  envs=$_envs"
  [ "$_CO" = "$HOME/miniconda3" ] || [ "$_CO" = "$HOME/anaconda3" ] || log "注意：conda 在非默认路径 $_CO"
else
  C="NOCONDA"
  log "conda 既不在 PATH，常见路径下也没有 bin/conda"
fi

# ───────── 6. 网络（只测拉取，绝不测上传）─────────
# 记法：只列出「通」的源，前面加 net= 前缀；没列出的就是不通。
#   例 net=gh,hm,pt  → github / hf-mirror / pytorch 通，pypi 与 huggingface 不通
N="net="
if command -v curl >/dev/null 2>&1; then
  _ok_list=""
  for pair in "gh|https://github.com" "py|https://pypi.org/simple/" \
              "hf|https://huggingface.co" "hm|https://hf-mirror.com" \
              "pt|https://download.pytorch.org/whl"; do
    _k=${pair%%|*}; _u=${pair#*|}
    _c=$(curl -sS -m 8 -o /dev/null -w '%{http_code}' "$_u" 2>/dev/null)
    _rc=$?
    if [ "$_c" = "000" ] || [ -z "${_c:-}" ] || [ "$_rc" -ne 0 ]; then
      log "$_k 不通 rc=$_rc code=$_c"
    else
      _ok_list="${_ok_list:+${_ok_list},}${_k}"
      log "$_k 通 code=$_c"
    fi
  done
  N="net=${_ok_list:-NONE}"
else
  N="net=NOCURL"
fi

# ───────── 7. 调度 ─────────
if command -v sbatch >/dev/null 2>&1; then S="SLURM"; else S="NOSLURM"; fi
log "sbatch: $S ; tmux=$(command -v tmux >/dev/null 2>&1 && echo y || echo n)"

# ───────── 8. 磁盘（仓库所在盘）─────────
K=$(df -h "$REPO_DIR" 2>/dev/null | awk 'NR==2{print $4}')
[ -z "$K" ] && K="?"
log "repo 所在盘可用: $K"
log "=== end ==="

# ───────── 唯一一行结论 ─────────
echo "VERDICT: R=$R G=$G D=$D NV=$NV T=$T C=$C N=$N S=$S K=$K"
echo "（细节见 $LOG ；贴上面 VERDICT 那一行即可）"
