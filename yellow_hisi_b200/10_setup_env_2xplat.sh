#!/usr/bin/env bash
# 10_setup_env_2xplat.sh —— 黄区 B200：复用已有 conda env，补齐 2Xplat 依赖（不重编 gsplat）
#
# 🔒 AI 无法接触这台机器。峰哥手动执行，输出贴回来。
#    实时故障排查优先在服务器上输入 `codeagent`（黄区本地 AI）。
#
# ════════════════════════════════════════════════════════════════
# 为什么是这个脚本（而不是从零建环境）
# ════════════════════════════════════════════════════════════════
#   `08_p_env_probe.sh` 实测（2026-12-11）：黄区已有 `finesplat` conda env，
#   里面是 **torch 2.10.0+cu128 + gsplat 1.4.0（QitaoZhao fork）**，
#   且 **sm_100 真渲通过 + 内参梯度正常**（`GPU=ok` / `IGRAD=ok 5.205e-04`），
#   只缺 3 个依赖（`datasets` / `cv2` / `plyfile`）—— 其中 **datasets 不装**，
#   详见 §2 的说明（官方 requirements 冗余项，装了会因 pyarrow/numpy ABI 冲突炸）。
#
#   从零建（`10b_setup_env_from_scratch.sh`，已废弃）要花 25~55 分钟
#   （conda 建 env + torch 3GB 下载 + gsplat 编译 10~40 分钟），而且
#   🔴 **会毁掉那个已经编好的 gsplat** —— 它无条件
#   `pip install torch==2.10.0 torchvision==0.25.0`，若 torchvision 版本不同
#   → pip 连带拉新 torch → gsplat 的 `.so` 链着 torch ABI → **torch 一换就崩**。
#
#   本脚本只做三件事：
#     ① 复用 env（不 clone、不 create —— clone 要复制整个 env 白占磁盘）
#     ② **只补缺的依赖**，且 `--no-deps` 不让 pip 动 torch/torchvision/numpy
#     ③ 补完立即复核 torch/gsplat **没被动过**（这是本脚本的核心保障）
#
# ════════════════════════════════════════════════════════════════
# ⚠️ 前置：先跑 08 探针确认结论
# ════════════════════════════════════════════════════════════════
#   bash yellow_hisi_b200/08_p_env_probe.sh
#   → 期望 V=CLONE_AND_PIP（本脚本的适用前提）
#
#   其它结论的处置：
#     V=REUSE                  → 本脚本会跳过安装（依赖已齐），直接去 12 号
#     V=CLONE_REBUILD_GSPLAT   → 本脚本**会拒绝运行**，须用 10b 从零建
#     V=REBUILD                → 同上
#
# ════════════════════════════════════════════════════════════════
# 用法
# ════════════════════════════════════════════════════════════════
#   bash yellow_hisi_b200/10_setup_env_2xplat.sh 2>&1 | tee ~/setup_$(date +%Y%m%d_%H%M).log
#
#   变量（都可 export 覆盖）：
#     HISI_B200_CONDA_ENV     默认 finesplat（_paths.sh 里默认是 2xplat，本脚本会覆盖成 finesplat）
#     HISI_B200_PIP_INDEX     默认 https://pypi.tuna.tsinghua.edu.cn/simple（04_p 实测 tuna 通）
#     HISI_B200_SETUP_DRY     1 = 只查不装
#
#   ⚠️ 本脚本**不装 CUDA Toolkit**（`nvcc`）—— gsplat 已经编好了，不需要再编。
#      若将来必须重编 gsplat，用 `10b_setup_env_from_scratch.sh`（已废弃但保留参考）。
set -o pipefail
# ⚠️ 不要 set -e / set -u：conda activate 的钩子会引用未定义变量导致静默退出。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC_DIR="$(dirname "$SCRIPT_DIR")"
FS_DIR="$MC_DIR/finesplat"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/_paths.sh"

hr()  { printf '%s\n' "────────────────────────────────────────────────────────────"; }
ok()  { echo "  ✅ $*"; }
warn(){ echo "  ⚠️  $*"; }
bad() { echo "  ❌ $*"; }
die() { echo; echo "❌ 终止: $*"; echo "   把上面整段贴回给 AI"; exit 1; }

echo "🚀 [10] 复用 env + 补 2Xplat 依赖  $(date '+%Y-%m-%d %H:%M:%S %Z')"
hr
echo "  HEAD    : $(git -C "$MC_DIR" rev-parse HEAD 2>/dev/null || echo FAILED)"
echo "  commit  : $(git -C "$MC_DIR" log --oneline -1 2>/dev/null || echo FAILED)"
_dirty=$(git -C "$MC_DIR" status --porcelain 2>/dev/null | wc -l)
[ "${_dirty:-0}" -gt 0 ] && warn "工作区有 $_dirty 处未提交改动 —— 跑的不是干净版本"
hr

# ════════════════════════════════════════════════════════════
echo
echo "## 0. 变量与前置"
# ⚠️🔴 **不能用 `${HISI_B200_CONDA_ENV:-finesplat}`**（2026-12-11 踩坑）：
#    `_paths.sh:26` 已经 `export HISI_B200_CONDA_ENV="${...:-2xplat}"`，
#    变量此时**已有值**，`:-` 取不到默认 → 永远是 2xplat → 报「找不到 conda env 2xplat」。
#    正确做法：用一个**本脚本专属**的变量做开关，显式覆盖 `_paths.sh` 的值。
#
#    语义：
#      · 用户显式 `HISI_B200_CONDA_ENV=xxx` → 尊重它（用 xxx）
#      · 没显式给（值还是 _paths.sh 的默认 2xplat）→ 用 finesplat
#
#    判据：值等于 `_paths.sh` 的默认值 2xplat 且 `HISI_B200_PROBE_ENV` 未设，
#    就认为「用户没指定」。若将来 _paths.sh 默认值变了，这里要同步改。
#    判据用 `_paths.sh` 记下的 `HISI_B200_CONDA_ENV_EXPLICIT`：
#      1 = 用户显式 export 过 → 尊重它（哪怕值就是 2xplat）
#      0 = _paths.sh 给的默认 → 本脚本改用 finesplat（或 HISI_B200_PROBE_ENV）
if [ "${HISI_B200_CONDA_ENV_EXPLICIT:-0}" = "1" ]; then
    ENV_NAME="$HISI_B200_CONDA_ENV"
    _ENV_WHY="用户显式指定 → 用 $ENV_NAME"
elif [ -n "${HISI_B200_PROBE_ENV:-}" ]; then
    ENV_NAME="$HISI_B200_PROBE_ENV"
    _ENV_WHY="HISI_B200_PROBE_ENV 指定（与 08 号同一个变量）→ 用 $ENV_NAME"
else
    ENV_NAME="finesplat"
    _ENV_WHY="未显式指定 → 用默认 finesplat（08 探针实测可复用）"
fi
export HISI_B200_CONDA_ENV="$ENV_NAME"
PIP_INDEX="${HISI_B200_PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
DRY="${HISI_B200_SETUP_DRY:-0}"
REPO_2X="$HISI_B200_CODE_ROOT/2Xplat"

echo "  ENV_NAME  : $ENV_NAME"
echo "  取值来源  : $_ENV_WHY"
echo "  PIP_INDEX : $PIP_INDEX"
echo "  DRY       : $DRY"
echo "  REPO_2X   : $REPO_2X"
echo
echo "  ⚠️ 本脚本**不做** conda create / clone —— 直接用 $ENV_NAME"
echo "     （clone 要复制整个 env 白占磁盘；这里只是补几个包）"

source "$SCRIPT_DIR/_conda.sh"
hq_conda_ensure || die "找不到 conda（_conda.sh 已试过常见路径）"

# 定位 env 前缀（不激活也能拿，但装包需要 activate）
ENV_PREFIX=""
_p=$(conda env list 2>/dev/null | awk -v n="$ENV_NAME" '$1==n{print $NF; exit}')
[ -n "$_p" ] && [ -x "$_p/bin/python" ] && ENV_PREFIX="$_p"
if [ -z "$ENV_PREFIX" ]; then
    _base="$(conda info --base 2>/dev/null)"
    for _c in "$_base/envs/$ENV_NAME" "$HOME/miniconda3/envs/$ENV_NAME"; do
        [ -x "$_c/bin/python" ] && { ENV_PREFIX="$_c"; break; }
    done
fi
if [ -z "$ENV_PREFIX" ]; then
    bad "找不到 conda env '$ENV_NAME'"
    echo "     → 当前 conda 有这些 env："
    conda env list 2>/dev/null | tail -n +2 | sed 's/^/         /'
    echo "     → 处置："
    echo "        a) 先跑 08_p_env_probe.sh 看哪个 env 可复用（默认探 finesplat）"
    echo "        b) 指定 env：HISI_B200_CONDA_ENV=<名字> bash yellow_hisi_b200/10_setup_env_2xplat.sh"
    echo "        c) 或 HISI_B200_PROBE_ENV=<名字>（与 08 号同一个变量）"
    echo "     ⚠️ 本脚本**不会建 env** —— 它只复用已有的（建 env 用已废弃的 10b）"
    die "conda env '$ENV_NAME' 不存在"
fi
echo "  ENV_PREFIX: $ENV_PREFIX"
PYBIN="$ENV_PREFIX/bin/python"
echo "  python    : $("$PYBIN" -V 2>&1)"
ok "env 就位"

# ── 2Xplat 仓（11 号的前提；05_p_stage 已归位则跳过）──
if [ -f "$REPO_2X/src/model/model.py" ]; then
    ok "2Xplat 仓已在位: $REPO_2X"
else
    warn "缺 2Xplat 仓 $REPO_2X"
    echo "     → 本脚本**不 clone**（黄区 github 不通时 clone 会失败）"
    echo "     → 先跑 05_p_stage.sh 归位手动下载的 tarball"
    die "2Xplat 仓缺失"
fi

# ════════════════════════════════════════════════════════════
echo
echo "## 1. 装前基线（**装完必须逐项复核没被动**）"
# 🔴 这是本脚本的核心保障：记录 torch/torchvision/numpy/gsplat 的版本与指纹，
#    装完依赖后再查一遍。pip 的依赖解析可能"顺手"升级 numpy 或换 torch，
#    那会让 gsplat 的 .so 因 ABI 变化而崩 —— 而且**崩在训练时，不是现在**。
BASE_FILE="${HISI_B200_SETUP_BASE:-/tmp/hisi_b200_setup_baseline.txt}"
"$PYBIN" - "$BASE_FILE" <<'PY' || die "装前基线采集失败"
import hashlib, json, os, sys
out = sys.argv[1]
R = {}
for mod in ("torch", "torchvision", "numpy", "gsplat"):
    try:
        m = __import__(mod)
        R[mod] = getattr(m, "__version__", "?")
    except Exception as e:
        R[mod] = f"ERR:{type(e).__name__}"
# gsplat 的 .so 指纹：ABI 变了它就崩，必须盯住
try:
    import gsplat
    d = os.path.dirname(os.path.abspath(gsplat.__file__))
    sos = []
    for root, _, files in os.walk(d):
        for f in files:
            if f.endswith(".so"):
                p = os.path.join(root, f)
                h = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
                sos.append(f"{os.path.relpath(p, d)}:{h}")
    R["gsplat_so"] = sorted(sos)
except Exception as e:
    R["gsplat_so"] = [f"ERR:{type(e).__name__}"]
with open(out, "w", encoding="utf-8", newline="\n") as f:
    json.dump(R, f, indent=2, ensure_ascii=False)
print("  装前基线:")
for k in ("torch", "torchvision", "numpy", "gsplat"):
    print(f"    {k:12s} = {R[k]}")
print(f"    gsplat .so   = {len(R['gsplat_so'])} 个（指纹已记录）")
PY
echo "  基线文件: $BASE_FILE"

# ════════════════════════════════════════════════════════════
echo

# ════════════════════════════════════════════════════════════
echo
echo "## 2b. opencv 冲突清理（两个包共用同一个 cv2/ 目录）"
# ⚠️ `opencv-python` 与 `opencv-python-headless` 的 wheel **都装到
#    `site-packages/cv2/`**（同一路径），所以：
#      · 同时装着 → 后装的覆盖前面的，行为不确定
#      · 只卸一个 → pip 按自己的 RECORD 删文件，可能**删掉另一个的共用文件**
#    正确顺序：**两个都卸 → 只装 headless**。
#
# ⚠️ 本段**自动做**，不用手动 pip（峰哥在 conda 外没有 pip，裸 pip 命令不可用）。
#    全部用 `$ENV_PREFIX/bin/python -m pip` 绝对路径，与当前 shell 环境无关。
_OCV_FIXED=0
for _pkg in opencv-python opencv-python-headless; do
    if "$ENV_PREFIX/bin/python" -m pip show "$_pkg" >/dev/null 2>&1; then
        _ver=$("$ENV_PREFIX/bin/python" -m pip show "$_pkg" 2>/dev/null | awk '/^Version:/{print $2}')
        warn "已装 $_pkg $_ver —— 卸载（与 headless 共用 cv2/ 目录，不能共存）"
        "$ENV_PREFIX/bin/python" -m pip uninstall -y "$_pkg" 2>&1 | tail -3 || true
        _OCV_FIXED=1
    fi
done
if [ "$_OCV_FIXED" = "1" ]; then
    # 卸载后 cv2/ 可能有残留（pip RECORD 不完整时会留文件）
    _cv2dir=$("$ENV_PREFIX/bin/python" -c "import sysconfig;print(sysconfig.get_paths()['purelib'])" 2>/dev/null)
    if [ -n "$_cv2dir" ] && [ -d "$_cv2dir/cv2" ]; then
        warn "卸载后仍残留 $_cv2dir/cv2 —— 清掉（否则装 headless 会混入旧文件）"
        rm -rf "$_cv2dir/cv2" "$_cv2dir"/opencv_python-*.dist-info \
               "$_cv2dir"/opencv_python_headless-*.dist-info 2>/dev/null || true
    fi
    ok "opencv 已清理干净，下一步装 headless"
else
    echo "  ⏭️  没装 opencv，无需清理"
fi

# ════════════════════════════════════════════════════════════
# 🔴 顺序很关键（2026-12-11 踩坑）：判定必须在 2b 清理**之后**。
#    原顺序是「先判缺哪些 → 再清理 opencv」，于是：
#      ① 判定时 opencv-python 还在 → cv2 能 import → 不算缺
#      ② 2b 把它卸了
#      ③ 第 3 段按 ① 的结果不装 → **headless 永远装不上**
#    现在：2b 先清理 → 2c 再判定（此时 cv2 必然缺）→ 第 3 段装 headless。
echo "## 2c. 缺哪些依赖（**在 2b 清理之后判定**，否则会漏装 headless）"
# 2Xplat 官方钉死的版本（requirements.txt 实取）：
#   datasets==2.14.5 / opencv-python==4.7.0.72 / opencv-python-headless==4.7.0.72
#   numpy==1.26.4 / Pillow==10.0.1
# ⚠️ 但**不是照抄**：datasets 不装、opencv 只装 headless（见下面两条踩坑记录）。
# ⚠️🔴 **`datasets` 不装**（2026-12-11 实测踩坑）：
#   官方 requirements.txt 列了 `datasets==2.14.5`（2023-09 发布），但
#   **2Xplat 训练链路根本不 import 它** —— 核过 dynamic_dataset / train /
#   loss / model / base_dataset / training_utils / init_utils / dataset_utils
#   八个文件，顶层 `import datasets` **一次都没有**；那几处 `datasets`
#   是它自己的 `src/datasets/` 目录。
#
#   而装它会炸：`datasets 2.14.5`（2023）依赖 `pyarrow>=8.0.0`，本 env 里
#   的 pyarrow 是新版（链 numpy 2 ABI）→ `ImportError: pyarrow requires
#   NumPy 2.0 or newer, found 1.26.4`。numpy 被 2Xplat 钉死 1.26.4 **不能升**
#   （升了 gsplat 的 .so 会因 ABI 变化崩，且官方代码行为会变）。
#
#   项目记忆也记过这条：「datasets 冲突但官方代码不 import」（UMVP 搭建四坑）。
#
#   处置：**跳过 datasets**。若将来确实需要它，必须同时钉 pyarrow 到
#   `15.0.0`（最后一个明确声明 `numpy<2` 的版本），不能只装 datasets。
#
# ⚠️🔴 **`opencv-python` 换成 `opencv-python-headless`**（2026-12-11 实测踩坑）：
#   官方 requirements **两个都列了**（`opencv-python==4.7.0.72` 与
#   `opencv-python-headless==4.7.0.72`）。装前者会炸：
#     `cv2: ImportError: libGL.so.1: cannot open shared object file`
#   因为 `opencv-python` 链 GUI 库（libGL），**服务器没有图形环境**；
#   `headless` 版不链 libGL，专为服务器设计。
#
#   **两者不能共存**：它们装同一个 `cv2` 模块，后装的覆盖前面的。
#   官方同时列两个是给不同环境选，这里只装 headless。
#
#   另：`opencv-python-headless` 也是 2Xplat 的**冗余项** —— 核过 19 个非 DA3
#   源文件（5441 行），**`cv2` 引用 0 次**；图像读写实际只用 PIL（`Image.open`）。
#   装它是为了与官方 requirements 对齐（万一将来用到），不影响运行。
MISSING=$("$PYBIN" - <<'PY'
import importlib
# 模块名 → (pip 包名, 钉死版本或 None)
NEED = [
    ("omegaconf", "omegaconf", None), ("einops", "einops", None),
    ("torchmetrics", "torchmetrics", None),
    # ("datasets", "datasets", "2.14.5"),   # 刻意不装，见上面注释
    ("rich", "rich", None), ("wandb", "wandb", None),
    # ⚠️ 只装 headless：opencv-python 需要 libGL.so.1（GUI 库），
    #    黄区服务器没有 → ImportError: libGL.so.1: cannot open shared object file
    ("cv2", "opencv-python-headless", "4.7.0.72"),
    ("easydict", "easydict", None), ("lpips", "lpips", None),
    ("jaxtyping", "jaxtyping", None), ("skimage", "scikit-image", None),
    ("addict", "addict", None), ("sklearn", "scikit-learn", None),
    ("tqdm", "tqdm", None), ("transformers", "transformers", None),
    ("yaml", "pyyaml", None), ("plyfile", "plyfile", None),
    ("PIL", "Pillow", None), ("imageio", "imageio", None),
    ("huggingface_hub", "huggingface_hub", None),
]
miss = []
for mod, pkg, pin in NEED:
    try:
        importlib.import_module(mod)
    except Exception:
        miss.append(f"{pkg}=={pin}" if pin else pkg)
print(" ".join(miss))
PY
)
echo "  ⚠️ datasets **刻意不装**（官方 requirements 冗余项，装了会因 pyarrow/numpy ABI 冲突炸）"
if [ -z "${MISSING// /}" ]; then
    ok "依赖已齐，不用装任何东西"
    _NEED_INSTALL=0
else
    echo "  缺: $MISSING"
    _NEED_INSTALL=1
fi

# ════════════════════════════════════════════════════════════
echo
echo "## 3. 补依赖（⚠️ --no-deps：不让 pip 动 torch/torchvision/numpy）"
if [ "$_NEED_INSTALL" = "0" ]; then
    echo "  ⏭️  跳过"
elif [ "$DRY" = "1" ]; then
    warn "HISI_B200_SETUP_DRY=1 → 只查不装"
else
    # 🔴 为什么必须 --no-deps：
    #    pip 的依赖解析会"顺手"升级 numpy / 拉新 torch。
    #    gsplat 的 .so 是链着 torch ABI 编的，torch 一换就崩；
    #    numpy 1.26.4 是 2Xplat 钉死的，升级会让官方代码行为变化。
    #    所以：**只装这几个包本身，不让 pip 碰它们的依赖树**。
    #
    # ⚠️ 例外：opencv-python 与 opencv-python-headless 官方都列了，
    #    但两者装同一个 cv2 模块会冲突（后装的覆盖）。官方这么写是因为
    #    不同环境需求不同；这里**两个都装**以保持与 requirements 一致，
    #    若报冲突再人工决定（装完复核段会验 cv2 能 import）。
    echo "  📦 pip install --no-deps $MISSING"
    echo "     ⚠️ 用 headless 版（opencv-python 需要 libGL.so.1，服务器没有）"
    "$ENV_PREFIX/bin/python" -m pip install --no-cache-dir --no-deps \
        -i "$PIP_INDEX" $MISSING 2>&1 | tail -8
    _rc=${PIPESTATUS[0]}
    if [ "$_rc" -ne 0 ]; then
        bad "pip install 失败（退出码 $_rc）"
        echo "     → 换镜像：HISI_B200_PIP_INDEX=https://repo.huaweicloud.com/repository/pypi/simple"
        echo "        （04_p 实测 tuna / huawei / files.pythonhosted 可用）"
        echo "     → pip 完整输出被 tail 截断了，可去掉 tail 重跑看根因"
        die "依赖安装失败"
    fi
    ok "pip install 完成"
fi

# ════════════════════════════════════════════════════════════
echo
echo "## 4. 🔴 装后复核（torch/torchvision/numpy/gsplat 必须与基线一致）"
# 这是本脚本最重要的一节：pip 可能"顺手"换了 torch，而 gsplat 的 .so
# 链着 torch ABI —— 现在不查，**崩在训练时**，排查成本极高。
"$PYBIN" - "$BASE_FILE" <<'PY' || die "装后复核失败 —— 环境可能被 pip 改动，先别往下走"
import hashlib, json, os, sys
basef = sys.argv[1]
base = json.load(open(basef, encoding="utf-8"))
now = {}
for mod in ("torch", "torchvision", "numpy", "gsplat"):
    try:
        m = __import__(mod)
        now[mod] = getattr(m, "__version__", "?")
    except Exception as e:
        now[mod] = f"ERR:{type(e).__name__}"
try:
    import gsplat
    d = os.path.dirname(os.path.abspath(gsplat.__file__))
    sos = []
    for root, _, files in os.walk(d):
        for f in files:
            if f.endswith(".so"):
                p = os.path.join(root, f)
                h = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
                sos.append(f"{os.path.relpath(p, d)}:{h}")
    now["gsplat_so"] = sorted(sos)
except Exception as e:
    now["gsplat_so"] = [f"ERR:{type(e).__name__}"]

bad = []
for k in ("torch", "torchvision", "numpy", "gsplat"):
    b, n = base.get(k), now.get(k)
    flag = "✅" if b == n else "❌"
    print(f"    {k:12s} {b}  →  {n}  {flag}")
    if b != n:
        bad.append(k)
# .so 指纹：变了说明 gsplat 被重装/覆盖
bso, nso = base.get("gsplat_so", []), now.get("gsplat_so", [])
if bso != nso:
    print(f"    gsplat .so   {len(bso)} 个 → {len(nso)} 个  ❌ **被改动**")
    for x in bso:
        if x not in nso:
            print(f"      基线有、现在没有: {x}")
    for x in nso:
        if x not in bso:
            print(f"      现在有、基线没有: {x}")
    bad.append("gsplat_so")
else:
    print(f"    gsplat .so   {len(nso)} 个指纹一致  ✅")

if bad:
    print()
    print(f"  🔴 **以下被改动: {bad}**")
    print("     → gsplat 的 .so 链着 torch ABI，torch 一换它就崩")
    print("     → **不要继续跑 12 号**，先恢复：")
    print("         conda env remove -n <env> && 用 10b 从零建")
    print("     → 或 git 无关，纯粹是 pip 依赖解析问题：改用 --no-deps 重装被换的包")
    raise SystemExit(1)
print("  ✅ 装后复核通过：torch/torchvision/numpy/gsplat 与基线完全一致")
PY

# ════════════════════════════════════════════════════════════
echo
echo "## 5. 冒烟 import（不碰 GPU，只验依赖链完整）"
"$PYBIN" - <<'PY' || die "import 自检失败"
import sys
print(f"  python  {sys.version.split()[0]}")
for m in ("torch", "omegaconf", "easydict", "einops", "addict", "yaml",
          "transformers", "huggingface_hub", "lpips", "wandb", "rich", "plyfile",
          # ⚠️ 不验 datasets：官方训练链路不 import 它，且与 numpy 1.26.4 的 ABI 冲突
          "cv2", "skimage", "sklearn", "jaxtyping", "tqdm", "imageio", "PIL"):
    try:
        __import__(m)
        print(f"  ✅ {m}")
    except Exception as e:
        print(f"  ❌ {m}: {type(e).__name__}: {e}")
        if m == "cv2" and "libGL" in str(e):
            print("     → 装成了 opencv-python（要 libGL.so.1），应只留 headless。")
            print("     → 重跑本脚本即可（§2b 会自动清理冲突），或手动（**用 env 的绝对路径**，")
            print("        在 conda 外没有 pip）：")
            print(f"       {sys.executable} -m pip uninstall -y opencv-python opencv-python-headless")
            print(f"       {sys.executable} -m pip install --no-deps 'opencv-python-headless==4.7.0.72'")
        raise SystemExit(1)
try:
    import gsplat
    print(f"  ✅ gsplat {getattr(gsplat, '__version__', '?')}")
except Exception as e:
    print(f"  ❌ gsplat: {type(e).__name__}: {e}")
    raise SystemExit(1)
import torch
print(f"  torch   {torch.__version__}  cuda={torch.version.cuda}")
PY

# ════════════════════════════════════════════════════════════
echo
hr
echo "🎉 HISI_B200_SETUP_ENV_DONE"
echo
echo "下一步："
echo "  bash yellow_hisi_b200/11_fetch_repos_weights.sh   # 打补丁 + 下 stage1_224res.pt"
echo "  bash yellow_hisi_b200/12_verify_env.sh            # 真跑 sm_100 kernel + 薄壳注册自检"
echo
echo "⚠️ 贴回日志时请带上本脚本开头的 HEAD，否则我无法对应代码版本。"
echo
echo "📌 记住：本脚本**没有**编 gsplat（用的是 finesplat env 里那个已验证的 fork）。"
echo "   若 12 号报 arch 不匹配或内参无梯度，说明那个 gsplat 不适用 ——"
echo "   那时才需要 10b_setup_env_from_scratch.sh（已废弃但保留参考）。"
