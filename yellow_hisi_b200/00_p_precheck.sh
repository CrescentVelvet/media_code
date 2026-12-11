#!/usr/bin/env bash
# 00_p_precheck.sh —— 黄区 B200 单机一次性自检（只读，不写任何东西、不占 GPU）
#
# AI 无法登录这台机器，所以本脚本的目的只有一个：
#   把「我判断不了、必须你告诉我」的东西一次打全，省掉挤牙膏式来回。
#
# 用法（在服务器上，仓库任意位置均可）：
#   cd <代码仓>/media_code/yellow_hisi_b200
#   HISI_B200_MODEL_DIR=/path/model HISI_B200_DATA_DIR=/path/data HISI_B200_OUT_DIR=/path/out \
#     bash 00_p_precheck.sh 2>&1 | tee ~/precheck_$(date +%Y%m%d_%H%M).log
#
# 变量都可缺省：缺哪个就报哪个，不中断，方便你一次看到全部缺口。
# 末尾必须有 HISI_B200_PRECHECK_DONE，没看到说明脚本中途死了。
#
# 变量命名：一律 HISI_B200_ 前缀（机器专属），不用泛化的 HQ_*。
#   理由：将来若有第二台黄区机器，HQ_ 无法区分归属；一台机器一套前缀，互不串味。
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"

hr() { printf '%s\n' "────────────────────────────────────────────────────────────"; }
sec() { echo; echo "## $*"; hr; }
ok()   { echo "  ✅ $*"; }
warn() { echo "  ⚠️  $*"; }
bad()  { echo "  ❌ $*"; }

echo "🚀 [00_precheck] 黄区 B200 自检  $(date '+%Y-%m-%d %H:%M:%S %Z')"

# ════════════════════════════════════════════════════════════
sec "1. 代码版本（贴日志必须带，否则不知道对应哪版）"
if [ -d "$REPO_DIR/.git" ]; then
  echo "  repo    : $REPO_DIR"
  echo "  HEAD    : $(git -C "$REPO_DIR" rev-parse HEAD 2>/dev/null || echo FAILED)"
  echo "  branch  : $(git -C "$REPO_DIR" rev-parse --abbrev-ref HEAD 2>/dev/null || echo FAILED)"
  echo "  describe: $(git -C "$REPO_DIR" describe --always --dirty 2>/dev/null || echo FAILED)"
  echo "  commit  : $(git -C "$REPO_DIR" log --oneline -1 2>/dev/null || echo FAILED)"
  dirty=$(git -C "$REPO_DIR" status --porcelain 2>/dev/null | wc -l)
  if [ "${dirty:-0}" -gt 0 ]; then
    warn "工作区有 $dirty 处未提交改动 —— 这不是干净版本，结果不可与 commit 对应"
    echo "     （若你在服务器上改过文件调试，请说明改了哪些，否则结论我无法归因）"
    git -C "$REPO_DIR" status --porcelain 2>/dev/null | head -20 | sed 's/^/     /'
  else
    ok "工作区干净"
  fi
else
  bad "$REPO_DIR 不是 git 仓库（代码怎么来的？手动拷贝？）
      → 手动拷贝无法对应版本，贴回来的任何结论我都不敢用作依据"
fi

# ════════════════════════════════════════════════════════════
sec "2. 机器与系统"
echo "  hostname : $(hostname 2>/dev/null || echo '?')"
echo "  内核     : $(uname -srm 2>/dev/null || echo '?')"
echo "  系统     : $( (grep -h '^PRETTY_NAME' /etc/os-release 2>/dev/null || echo '未知') | cut -d= -f2- | tr -d '\"')"
echo "  CPU      : $(nproc 2>/dev/null || echo '?') 核"
echo "  内存     : $(free -g 2>/dev/null | awk '/^Mem:/{print $2" GiB total, "$7" GiB avail"}' || echo '?')"
echo "  swap     : $(free -g 2>/dev/null | awk '/^Swap:/{print $2" GiB"}' || echo '?')"
echo "  容器     : $( [ -f /.dockerenv ] && echo 'docker 容器内（注意容器内可能看不到宿主全部 GPU）' || echo '非 docker（或其它容器）' )"
echo "  用户     : $(whoami 2>/dev/null || echo '?')"
echo "  sudo     : $( command -v sudo >/dev/null 2>&1 && (sudo -n true 2>/dev/null && echo '有且免密' || echo '有但需密码') || echo '无' )"
# 是否有 ulimit 限制（大模型加载常见坑：cpu 内存被 ulimit 卡住）
echo "  ulimit -v: $(ulimit -v 2>/dev/null || echo '?')  (KB, unlimited=不限制)"

# ════════════════════════════════════════════════════════════
sec "3. GPU（本机应为 B200：compute_cap 10.0 / nvcc ≥ 12.8 才能编 sm_100）"
if ! command -v nvidia-smi >/dev/null 2>&1; then
  bad "没有 nvidia-smi —— 驱动未装（B200 需驱动 ≥ 550），或这台机器不带 GPU"
else
  nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu \
             --format=csv,noheader 2>/dev/null | sed 's/^/  /' || bad "nvidia-smi 执行失败"

  # compute_cap：判断卡是否被正确识别。B200 必须是 10.0；9.0 = 拿错机器。
  _cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')
  echo
  if [ -z "$_cap" ]; then
    bad "compute_cap 取不到 —— 多半是驱动 < 550，或 nvidia-smi 版本过旧
      → 驱动版本：$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
  else
    case "$_cap" in
      10.0) ok "compute_cap = $_cap  B200/Blackwell，符合预期" ;;
      9.0)  bad "compute_cap = $_cap  ⚠️⚠️ 这是 Hopper（H100/H200），不是 B200！
      → 确认拿没拿错机器；若确实是 B200，则是驱动回退导致" ;;
      *)    warn "compute_cap = $_cap  与本机预期的 10.0 不符，请核对机型" ;;
    esac
  fi

  _drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
  echo "  驱动版本  : ${_drv:-?}   （B200 需 ≥ 550）"
  echo "  驱动侧CUDA: $(nvidia-smi 2>/dev/null | grep -o 'CUDA Version: [0-9.]*' | head -1)"
  echo "  驱动侧CUDA 只代表「这张驱动最多能跑到哪个 CUDA 运行时」，不代表 nvcc 能编译 sm_100。"

  # 编译链：编 sm_100 kernel 需 CUDA Toolkit >= 12.8（NVIDIA 官方架构矩阵）
  echo
  if command -v nvcc >/dev/null 2>&1; then
    _nvccfull=$(nvcc --version 2>/dev/null | grep -o 'release [0-9.]*' | head -1 | awk '{print $2}')
    echo "  nvcc      : release ${_nvccfull:-?}   ($(command -v nvcc))"
    # 只取主次版本比较（12.8 -> 12.8）
    _maj=$(echo "$_nvccfull" | cut -d. -f1)
    _min=$(echo "$_nvccfull" | cut -d. -f2)
    if [ -n "$_maj" ] && [ -n "$_min" ]; then
      if [ "$_maj" -gt 12 ] || { [ "$_maj" -eq 12 ] && [ "$_min" -ge 8 ]; }; then
        ok "nvcc ≥ 12.8，可以编译 sm_100 kernel"
      else
        bad "nvcc = ${_nvccfull} < 12.8 —— **编不出 sm_100 kernel**
      → 需要 sm_100 的扩展（flash-attn / gsplat 等）会编译失败；
        要么升级 CUDA Toolkit ≥ 12.8，要么只装官方已带 sm_100 的预编译 wheel"
      fi
    fi
  else
    warn "未找到 nvcc —— 若要现场编译任何 CUDA 扩展都会失败（纯推理可行性取决于是否用预编译 wheel）"
  fi
  echo "  gcc / g++ : $(gcc --version 2>/dev/null | head -1 || echo '未找到 gcc（编译 CUDA 扩展需要）')"

  # 多卡拓扑：决定 DDP/torchrun 怎么写
  _ngpu=$(nvidia-smi -L 2>/dev/null | wc -l)
  echo "  GPU 数    : $_ngpu"
  if [ "$_ngpu" -gt 1 ]; then
    echo "  拓扑      : $(nvidia-smi topo -m 2>/dev/null | sed -n '2,3p' | tr '\n' ' ' | cut -c1-100)"
  fi
fi

# ════════════════════════════════════════════════════════════
sec "4. GPU 可用性实测（torch 侧，比 nvidia-smi 更能反映实际能不能跑）"
for p in python3 python; do
  command -v "$p" >/dev/null 2>&1 || continue
  echo "  --- $p: $("$p" -c 'import sys;print(sys.version.split()[0])' 2>/dev/null) ($(command -v "$p")) ---"
  "$p" - <<'PY' 2>/dev/null | sed 's/^/    /' || echo "    ⚠️ 该解释器无 torch"
import torch, sys
print(f"torch      = {torch.__version__}")
print(f"torch 编译CUDA = {torch.version.cuda}")
print(f"cuda 可用   = {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU 数     = {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        cap = torch.cuda.get_device_capability(i)
        name = torch.cuda.get_device_name(i)
        tot = torch.cuda.get_device_properties(i).total_memory / 1024**3
        print(f"  GPU{i}: {name}  cap={cap}  {tot:.1f} GiB")
        if cap[0] == 10:
            print(f"    → Blackwell sm_10{cap[1]}：sm_100 kernel 需要，检查是否已编译")
        elif cap[0] == 9:
            print(f"    → Hopper sm_9{cap[1]}：不是 B200，若预期 B200 则是驱动回退/拿错机器")
    # 真跑一次矩阵乘，确认不是"识别到但用不了"
    try:
        a = torch.randn(256, 256, device="cuda")
        b = torch.randn(256, 256, device="cuda")
        (a @ b).sum().item()
        print("实际计算   = ✅ 通过（矩阵乘成功）")
    except Exception as e:
        print(f"实际计算   = ❌ 失败: {type(e).__name__}: {e}")
    # bf16 支持：B200 关键路径常依赖
    try:
        x = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        (x @ x).sum().item()
        print("bf16       = ✅ 支持")
    except Exception as e:
        print(f"bf16       = ❌ 失败: {e}")
else:
    print("❌ torch.cuda 不可用 —— 装的是 CPU 版 torch，或驱动/容器映射有问题")
PY
done

# ════════════════════════════════════════════════════════════
sec "5. Python / conda 环境"
echo "  conda    : $(command -v conda >/dev/null 2>&1 && conda --version 2>/dev/null || echo '不在 PATH')"
echo "  CONDA_PREFIX : ${CONDA_PREFIX:-（未激活环境）}"
if command -v conda >/dev/null 2>&1; then
  echo "  conda env 列表（这台机器上已建的环境）:"
  conda env list 2>/dev/null | grep -v '^#' | grep -v '^\s*$' | sed 's/^/    /' | head -20
fi
echo "  mamba    : $(command -v mamba >/dev/null 2>&1 && echo '有' || echo '无')"

# ════════════════════════════════════════════════════════════
sec "6. 约定环境变量（HISI_B200_ 前缀；缺哪个请补上再跑训练）"
for v in HISI_B200_MODEL_DIR HISI_B200_DATA_DIR HISI_B200_OUT_DIR HISI_B200_CONDA_ENV; do
  val=$(eval "echo \"\${$v:-}\"")
  if [ -n "$val" ]; then ok "$v = $val"; else warn "$v 未设置"; fi
done
# 旧名提示：避免沿用泛化 HQ_ 造成混淆
for v in HQ_MODEL_DIR HQ_DATA_DIR HQ_OUT_DIR; do
  [ -n "$(eval "echo \"\${$v:-}\"")" ] && warn "$v 已废弃 → 请改用 HISI_B200_${v#HQ_}"
done

# ════════════════════════════════════════════════════════════
sec "7. 目录可写性与容量"
check_dir() {
  local label="$1" d="$2"
  if [ -z "$d" ]; then warn "$label 未设置，跳过"; return; fi
  if [ ! -d "$d" ]; then bad "$label 不存在: $d"; return; fi
  if [ -w "$d" ]; then
    ok "$label 可写: $d"
    echo "     条目数: $(ls -1A "$d" 2>/dev/null | wc -l)"
    echo "     容量  : $(df -h "$d" 2>/dev/null | awk 'NR==2{print $4" 可用 / "$2" 总 ("$5" 已用)"}')"
    echo "     inode : $(df -i "$d" 2>/dev/null | awk 'NR==2{print $4" 可用 / "$2" 总 ("$5" 已用)"}')"
  else
    bad "$label 存在但不可写: $d"
  fi
}
check_dir "权重根 HISI_B200_MODEL_DIR" "$HISI_B200_MODEL_DIR"
check_dir "数据根 HISI_B200_DATA_DIR"  "$HISI_B200_DATA_DIR"
check_dir "输出根 HISI_B200_OUT_DIR"   "$HISI_B200_OUT_DIR"

# 仓库所在盘也要有空间（否则 ckpt 写不动）
check_dir "仓库所在盘" "$REPO_DIR"

# ════════════════════════════════════════════════════════════
sec "8. 下载通道（单向网络：出向拉取应通；上行按策略阻断，本脚本不测）"
if ! command -v curl >/dev/null 2>&1; then
  warn "curl 未安装，跳过网络探测"
else
  _probe() {
    local label="$1" url="$2"
    local out rc code t
    out=$(curl -sS -m 8 -o /dev/null -w "%{http_code} %{time_total}" "$url" 2>/dev/null)
    rc=$?
    code=$(echo "$out" | awk '{print $1}')
    t=$(echo "$out" | awk '{print $2}')
    if [ "$code" = "000" ] || [ -z "${code:-}" ] || [ "$rc" -ne 0 ]; then
      printf '  %-16s ❌ 拉取不通 (rc=%s) —— 需换镜像或人工搬运\n' "$label" "$rc"
    else
      printf '  %-16s ✅ HTTP %s, %.2fs\n' "$label" "$code" "$t"
    fi
  }
  _probe "github.com"     "https://github.com"
  _probe "pypi.org"       "https://pypi.org/simple/"
  _probe "huggingface.co" "https://huggingface.co"
  _probe "hf-mirror.com"  "https://hf-mirror.com"
  _probe "pytorch.org"    "https://download.pytorch.org/whl"
fi
echo "  pip 源   : $(pip3 config get global.index-url 2>/dev/null || echo '未配置，走官方源')"
echo "  HF_ENDPOINT: ${HF_ENDPOINT:-（未设置）}"
echo "  git 代理 : $(git config --get http.proxy 2>/dev/null || echo '无')"

# ════════════════════════════════════════════════════════════
sec "9. 调度与作业管理（决定训练脚本形态）"
if command -v sbatch >/dev/null 2>&1; then
  warn "sbatch 存在 —— 这台机器有 Slurm，训练需要 sbatch 提交（与蓝区不同！请确认队列/分区名）"
  echo "     分区: $(sinfo -h -o '%P' 2>/dev/null | tr '\n' ' ' || echo '取不到')"
else
  ok "无 sbatch —— 直接前台/nohup 跑；多卡用 torchrun"
fi
echo "  tmux : $(command -v tmux >/dev/null 2>&1 && echo 有 || echo 无)   screen : $(command -v screen >/dev/null 2>&1 && echo 有 || echo 无)"
echo "  nohup: $(command -v nohup >/dev/null 2>&1 && echo 有 || echo 无)"

# ════════════════════════════════════════════════════════════
sec "10. 磁盘现状（找权重/数据时用；只看顶层，不递归扫）"
for d in "$HISI_B200_MODEL_DIR" "$HISI_B200_DATA_DIR" "$HISI_B200_OUT_DIR"; do
  [ -n "$d" ] && [ -d "$d" ] || continue
  echo "  --- $d ---"
  ls -1A "$d" 2>/dev/null | head -12 | sed 's/^/    /'
  n=$(ls -1A "$d" 2>/dev/null | wc -l)
  [ "$n" -gt 12 ] && echo "    ...(共 $n 项，只显示前 12)"
done

# ════════════════════════════════════════════════════════════
sec "11. 缺口汇总（这几项不填，我写不出能跑的脚本）"
missing=0
for v in HISI_B200_MODEL_DIR HISI_B200_DATA_DIR HISI_B200_OUT_DIR; do
  if [ -z "$(eval "echo \"\${$v:-}\"")" ]; then echo "  · $v 未设置"; missing=$((missing+1)); fi
done
[ "$missing" -eq 0 ] && ok "路径变量齐了（是否真存在见第 7 节）"

echo
echo "🎉 HISI_B200_PRECHECK_DONE  —— 把上面整段贴回给 AI"
echo "   （如果某段明显卡住很久没输出，说明那一项有问题，也可以先说卡在哪）"
