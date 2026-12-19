#!/usr/bin/env bash
# 17_eval_abc.sh —— 黄区 B200：调 finesplat/70_eval_abc_dl3dv.py 做 A/B/C 三点配对评测。
#
# 🔒 AI 无法接触这台机器。峰哥手动执行，输出贴回来。
#    实时故障排查优先在服务器上输入 `codeagent`（黄区本地 AI）。
#
# ════════════════════════════════════════════════════════════════
# 为什么是薄壳（不把 py 搬进来）
# ════════════════════════════════════════════════════════════════
#   按 AGENTS.md「机器目录 vs 算法目录」：
#     · `finesplat/70_eval_abc_dl3dv.py` 是**通用评测工具**（无黄区路径、不碰集群
#       概念），本机 WSL / 蓝区 H100 都能跑 → **留在 finesplat/**。
#     · 本文件只做黄区特化：填三个权重地址、定位清单、激活 env、落结果。
#
# ════════════════════════════════════════════════════════════════
# 三个评测点（70 号头部有完整口径声明，务必先读）
# ════════════════════════════════════════════════════════════════
#   A = 224²/p4/gpp4 + 官方 opacity，官方 stage1_224res.pt      → 原模型基线
#   B = 448²/p8/gpp64，迁移产物**未训练**                      → 结构迁移本身的变化
#   C = 同 B，续训后 ckpt                                      → 训练收益
#   C−B 续训是否有效；C−A 整套方案净收益；B−A 迁移与配置变化的影响
#
#   ⚠️ **C−A 不能读作「p8/gpp64 带来 X dB」** —— A 与 B/C 混了两个差异
#      （结构 + opacity 参数化），方案 §2.1 明确本轮不归因单项改动。
#   ⚠️ **self ≠ 泛化** —— self 渲染输入视角自身（模型看过这些图），
#      heldout 才是真泛化，两者分开报。
#
# ════════════════════════════════════════════════════════════════
# E5 级联（cascade）用法（2026-12-15 加）
# ════════════════════════════════════════════════════════════════
#   E5 的 C 点 ckpt 键带 m1./m2./m3. 前缀（CascadeTwoExpert wrapper），
#   必须带 env HISI_B200_ENTRY=cascade —— 70 号按它选 12b 注册器构造
#   Cascade 模型；不带则构造 14 层 KC，602 键全 unexpected 被硬门拦。
#   A 点（官方 ckpt）恒用 KC 构造，不受该 env 影响（70 号 build_model 内部分支）。
#   ⚠️ B 点地址必须 override 为 81 号产物（cascade 未训练，方案 §5 的 B 点定义）：
#     HISI_B200_ENTRY=cascade \
#     ABC_CKPT_B=~/w00950754/model/exp448/stage1_448_p8_gpp64_cascade.pt \
#     ABC_CKPT_DIR=~/w00950754/model/exp448/4gpu_b2_e5/ckpt_formal \
#     ABC_STEPS=10000,40000,80000,120000 bash 17_eval_abc.sh
#
# ════════════════════════════════════════════════════════════════
# 用法
# ════════════════════════════════════════════════════════════════
#   # 三点一起评（推荐；三点必须同场景同帧才有可比性）
#   bash yellow_hisi_b200/17_eval_abc.sh
#
#   # 只评单点（调试）
#   ABC_ONLY=c bash yellow_hisi_b200/17_eval_abc.sh
#
#   # 训练中先小试 3 个场景（默认走 0 号卡，不碰训练的 3,4,5,6）
#   ABC_LIMIT=3 bash yellow_hisi_b200/17_eval_abc.sh
#
#   # 换卡
#   ABC_GPUS=1 bash yellow_hisi_b200/17_eval_abc.sh
#
#   # 默认对比 A/B/C80K/C10K/C40K（2026-12-14 起 E3 默认：主点 80K 固定 + 额外 10K/40K）
#   bash yellow_hisi_b200/17_eval_abc.sh
#
#   # 🔴 2026-12-15 取消「主点」：所有 C 类点平权，训练中途也能评
#   # 指定要评的档位（不存在的档位跳过并警告，不 die）
#   ABC_STEPS=10000,50000 bash yellow_hisi_b200/17_eval_abc.sh
#
#   # 什么都不设 → 自动取目录里**最新且完整**的 ckpt（跳过正在落盘的）
#   bash yellow_hisi_b200/17_eval_abc.sh
#
#   # 完全自定义额外点
#   ABC_EXTRA="C5k=/p/ckpt_0000000000005000.pt,C10k=/p/ckpt_0000000000010000.pt" \
#     bash yellow_hisi_b200/17_eval_abc.sh
#   ABC_CKPT_C=/path/ckpt_0000000000040000.pt bash yellow_hisi_b200/17_eval_abc.sh
#
#   变量（都可 export 覆盖）：
#     ABC_CKPT_A / ABC_CKPT_B                A/B 权重（见下方默认值）
#       🔴 B 点 = 本实验的**起点**，随实验而变（2026-12-19 峰哥确认）：
#         E3/E4 → 迁移产物 stage1_448_p8_gpp64.pt（默认）；E5 → 81 号级联初始 ckpt；
#         **E6 / e6mix2 → E3 C80K**（E6 是从它续训的，用迁移产物当 B 会把 E3 的 80K 步算进 E6 的提升）
#     ABC_CKPT_C                             指定单个 C 类权重文件（优先级最高）
#     ABC_SCENES_FILE   测试场景清单（每行一个 opencv_cameras.json 绝对路径）
#     ABC_GPUS          评测用卡（默认 0；训练占 3,4,5,6，与 0 号不冲突）
#     ABC_STEPS         要评的 C 类步数，逗号分隔（默认空 = 自动取最新完整 ckpt）
#                       ⚠️ ABC_MAIN_STEP / ABC_EXTRA_STEPS 已废弃（2026-12-15）
#     ABC_EXTRA_STEPS   额外 C 类点的步数，逗号分隔（默认 "10000,40000"）
#     ABC_EXTRA         完全自定义额外点："标签=路径,标签=路径"（优先于 STEPS）
#     ABC_ONLY          只评某点：a / b / c / x0 / x1（逗号分隔；默认全评）
#     ABC_POINT_ORDER   评测顺序（验证顺序污染用），例 "x0,x1,a,b,c"
#     ABC_LIMIT         只评前 N 个场景（默认 0=全量；先小试再全量）
#     ABC_OUT           结果 json 落点
#     ABC_SHEET_DIR     拼图输出目录（默认 $OUT_DIR/sheets）
set -o pipefail
# ⚠️ 不要 set -e / set -u：conda activate 的钩子会引用未定义变量导致静默退出。

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC_DIR="$(dirname "$SCRIPT_DIR")"
FS_DIR="$MC_DIR/finesplat"

# shellcheck disable=SC1091
source "$SCRIPT_DIR/_paths.sh"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/_conda.sh"

die() { echo; echo "❌ 终止: $*"; echo "   把上面整段贴回给 AI"; exit 1; }
ok()  { echo "  ✅ $*"; }
warn(){ echo "  ⚠️  $*"; }
hr()  { printf '%s\n' "────────────────────────────────────────────────────────────"; }

echo "════════════════════════════════════════════════════════════"
echo "  🧪 17_eval_abc.sh —— A/B/C 三点配对评测"
echo "  🔖 git HEAD: $(git -C "$MC_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')"
echo "════════════════════════════════════════════════════════════"

REPO_2X="$HISI_B200_CODE_ROOT/2Xplat"

# ── 1. 三个权重 ────────────────────────────────────────────────
# A/B 与 13 号的约定一致（13_gate_checks.sh:85/87）；C 是 15 号产物（CKPT_DIR=ckpt_formal）。
CKPT_A="${ABC_CKPT_A:-$HISI_B200_MODEL_DIR/stage1_224res.pt}"
CKPT_B="${ABC_CKPT_B:-$HISI_B200_MODEL_DIR/exp448/stage1_448_p8_gpp64.pt}"

# C 点目录：与 15 号的 `CKPT_DIR="$OUT_DIR/ckpt_formal"` 一致（15 号第 105 行）。
# 15 号 OUT_DIR 默认 `$HISI_B200_MODEL_DIR/exp448/{N}gpu_b{B}`，
# 本轮 E3 是 4 卡 × batch 2 → `4gpu_b2_e3`。目录名不对时用 ABC_CKPT_C 直接指定。
# 🔴 2026-12-14 峰哥定：默认指向 E3（第二轮），第一轮 4gpu_b2 注释保留。
#   要评第一轮设 ABC_CKPT_DIR=~/w00950754/model/exp448/4gpu_b2/ckpt_formal。
#   （2026-12-12/14 踩坑：多轮并存时裸跑会静默评错对象，故默认目录随当前轮次更新，
#     且下方有多轮警告列出全部候选。）
if [ -n "${ABC_CKPT_DIR:-}" ]; then
    _C_DIR="$ABC_CKPT_DIR"
    [ -d "$_C_DIR" ] || die "ABC_CKPT_DIR 指定的目录不存在: $_C_DIR"
else
    # 第一轮（uniform+uniform 自重建，已废弃）：
    # _C_DIR="$HISI_B200_MODEL_DIR/exp448/4gpu_b2/ckpt_formal"
    _C_DIR="$HISI_B200_MODEL_DIR/exp448/4gpu_b2_e3/ckpt_formal"
    if [ ! -d "$_C_DIR" ]; then
        # 兜底：exp448 下任意 *gpu_b*/ckpt_formal（换了卡数/batch 时）
        _C_DIR=$(find "$HISI_B200_MODEL_DIR/exp448" -maxdepth 2 -name ckpt_formal \
                 -type d 2>/dev/null | head -1)
        [ -n "$_C_DIR" ] && warn "4gpu_b2_e3/ckpt_formal 不存在，自动定位到：$_C_DIR"
    fi
fi
# 多轮训练并存时防静默评错：列出所有候选目录，默认指向哪个必须显性可见
_cands=$(find "$HISI_B200_MODEL_DIR/exp448" -maxdepth 2 -name ckpt_formal \
         -type d 2>/dev/null | sort)
if [ "$(echo "$_cands" | grep -c .)" -gt 1 ]; then
    warn "exp448 下存在多轮 ckpt_formal 目录（防静默评错对象）："
    echo "$_cands" | sed 's/^/     /'
    echo "     → 本次评: $_C_DIR（要评其它轮请设 ABC_CKPT_DIR=<目录>）"
else
    echo "  C 点目录           : $_C_DIR"
fi

# ── 1. C 类评测点（🔴 2026-12-15 峰哥定：取消「主点」概念）────────────
# 为什么取消：训练中途就想看效果时，写死的 80K 主点还不存在 → 整个脚本 die。
#   现在所有 C 类点**平权**，由 ABC_STEPS 决定评哪些档位：
#     · ABC_STEPS 显式给   → 只评这些步数（不存在的档位跳过并警告，不 die）
#     · ABC_STEPS 不设     → 自动取目录里**最新且完整**的 ckpt（训练中途也能跑）
#     · ABC_CKPT_C         → 仍支持，指定单个文件（兼容旧用法；优先级最高）
#   ⚠️ 兼容：`ABC_MAIN_STEP` / `ABC_EXTRA_STEPS` 旧变量已废弃，统一走 ABC_STEPS。
#      仍传旧变量会打印警告并按新语义解释（MAIN_STEP 视为单点、EXTRA_STEPS 视为追加点）。
C_POINTS=()        # "标签=路径"
if [ -n "${ABC_CKPT_C:-}" ]; then
    [ -f "$ABC_CKPT_C" ] || die "ABC_CKPT_C 指定的权重不存在: $ABC_CKPT_C"
    C_POINTS+=("C=$ABC_CKPT_C")
    echo "  🅲  C 类点：显式 ABC_CKPT_C（跳过自动选点）"
elif [ -n "${ABC_MAIN_STEP:-}" ] || [ -n "${ABC_EXTRA_STEPS:-}" ]; then
    warn "ABC_MAIN_STEP / ABC_EXTRA_STEPS 已废弃（2026-12-15 取消主点概念）"
    warn "  → 改用 ABC_STEPS=<步数列表>；本次按新语义解释：MAIN_STEP 视为一个点、EXTRA_STEPS 视为追加点"
    _steps="${ABC_MAIN_STEP:-},${ABC_EXTRA_STEPS:-}"
    _steps=$(printf '%s' "$_steps" | sed 's/^,*//; s/,*$//; s/,,*/,/g')
    [ -n "$_steps" ] || _steps=""
    # max 是旧语义（取最大步），新语义下等价于「不设 → 自动取最新」
    if [ "$_steps" = "max" ]; then
        _steps=""
        echo "     → ABC_MAIN_STEP=max 等价于不设 ABC_STEPS（自动取最新完整 ckpt）"
    fi
    # 🔴 这里**只解析成 _steps，不直接 add**——下面「ABC_STEPS 显式给定时」那一段
    #    统一负责按步数取点。旧版这里 add 一次、下面又 add 一次 → 同一点重复两次。
else
    _steps="${ABC_STEPS:-}"
fi

# 自动取最新且完整的 ckpt（ABC_STEPS 未设 / 旧变量解析为空时）
# 🔴 为什么要校验完整性：训练还在跑时，`sort | tail -1` 可能拿到**正在写入**的 ckpt，
#    torch.load 会报 `PytorchStreamReader failed reading data`（项目踩过 115K corrupted）。
#    判据：文件非 0 字节 + mtime 距今 > 120 秒（还在写的不取）+ 逐个回退试。
if [ -z "${ABC_CKPT_C:-}" ] && [ -z "${_steps:-}" ]; then
    _all=$(find "$_C_DIR" -maxdepth 1 -name 'ckpt_*.pt' 2>/dev/null | sort -r)
    [ -n "$_all" ] || die "C 点目录里没有任何 ckpt_*.pt: $_C_DIR（15 号还没开始存 ckpt？）"
    _now=$(date +%s)
    _picked=""
    _n_skip=0
    while IFS= read -r _p; do
        [ -n "$_p" ] || continue
        _sz=$(stat -c %s "$_p" 2>/dev/null || echo 0)
        _mt=$(stat -c %Y "$_p" 2>/dev/null || echo 0)
        _age=$((_now - _mt))
        if [ "$_sz" -le 0 ]; then
            warn "跳过 $(basename "$_p")（0 字节）"; _n_skip=$((_n_skip + 1)); continue
        fi
        if [ "$_age" -lt 120 ]; then
            warn "跳过 $(basename "$_p")（${_age}s 前刚写过，可能还在落盘）"
            _n_skip=$((_n_skip + 1)); continue
        fi
        _picked="$_p"; break
    done <<EOF
$_all
EOF
    [ -n "$_picked" ] || die "$_C_DIR 里没有可用的完整 ckpt（全部 0 字节或刚落盘）"
    _bs=$(basename "$_picked" .pt); _st=${_bs#ckpt_}; _st=$((10#$_st))
    if [ $((_st % 1000)) -eq 0 ]; then _lb="C$((_st / 1000))K"; else _lb="C${_st}"; fi
    C_POINTS+=("$_lb=$_picked")
    echo "  🅲  C 类点：自动取最新完整 ckpt → $_lb ($_picked)"
    [ "$_n_skip" -gt 0 ] && warn "已跳过 $_n_skip 个不完整/刚落盘的 ckpt"
fi

# ABC_STEPS 显式给定时按步数取（不存在的跳过，不 die）
if [ -z "${ABC_CKPT_C:-}" ] && [ -n "${_steps:-}" ]; then
    _IFS_OLD="$IFS"; IFS=','
    for _st in $_steps; do
        [ -n "$_st" ] || continue
        _f=$(printf 'ckpt_%016d.pt' "$_st" 2>/dev/null) || die "ABC_STEPS 里有非数字: $_st"
        _pth="$_C_DIR/$_f"
        if [ ! -f "$_pth" ]; then
            warn "跳过 $_st（不存在: $_pth）—— 训练还没到这一步？"
            continue
        fi
        if [ $((_st % 1000)) -eq 0 ]; then _lb="C$((_st / 1000))K"; else _lb="C${_st}"; fi
        C_POINTS+=("$_lb=$_pth")
    done
    IFS="$_IFS_OLD"
    [ ${#C_POINTS[@]} -gt 0 ] \
        || die "ABC_STEPS=$_steps 里的档位在 $_C_DIR 都不存在（现有: $(ls "$_C_DIR" 2>/dev/null | grep -c '^ckpt_') 个）"
fi

echo "  🅰️  A (官方 224² 基线) : $CKPT_A"
echo "  🅱️  B (迁移未训练)     : $CKPT_B"
for _x in "${C_POINTS[@]}"; do
    echo "  🅲  C 类点 ${_x%%=*}  : ${_x#*=}"
done
[ -f "$CKPT_A" ] || die "A 点权重不存在: $CKPT_A（先跑 11 号下载，或设 ABC_CKPT_A）"
[ -f "$CKPT_B" ] || die "B 点权重不存在: $CKPT_B（先跑 11/13 号迁移，或设 ABC_CKPT_B）"
# 防呆（2026-12-19）：评 E6/e6mix 却用了默认 B（迁移产物）→ D−B 会虚高，警告不拦
case "${ABC_CKPT_DIR:-}" in
  *e6*) case "$CKPT_B" in *stage1_448_p8_gpp64.pt)
        warn "ABC_CKPT_DIR 含 e6 但 B 点是迁移产物（E6 的起点不是它）——E6/e6mix 的 B 应为 E3 C80K："
        warn "  ABC_CKPT_B=~/w00950754/model/exp448/4gpu_b2_e3/ckpt_formal/ckpt_0000000000080000.pt";;
      esac;;
esac
ok "A/B 在；C 类点 ${#C_POINTS[@]} 个"

# ⚠️ sha256_partial 查不出中间块损坏（项目踩过：115K corrupted 被当合格），
#    这里只做「文件存在 + 非零」，完整性需交付前全量 sha256sum 比对。
for _f in "$CKPT_A" "$CKPT_B" "${C_POINTS[@]#*=}"; do
    _sz=$(stat -c %s "$_f" 2>/dev/null || echo 0)
    [ "$_sz" -gt 0 ] || die "权重文件是 0 字节: $_f"
done

# ── 2. 场景清单 ────────────────────────────────────────────────
# 70 号要求：每行一个 opencv_cameras.json 的**绝对路径**。
# ⚠️ 70 号的用法示例里写了 `--data-root`，但**argparse 里没有这个参数**
#    （2026-12-12 核实）—— 它是从 json 路径反推场景目录的，不需要 data-root。
#    照示例写会直接报 unrecognized arguments。
# 默认找 07 号产出的 test 清单（07 号 SUBSET 默认 train，test 要显式指定）：
#   HISI_B200_SUBSET=test bash 07_p_convert_dl3dv.sh  → dl3dv_test.txt
SCENES_FILE="${ABC_SCENES_FILE:-$(dirname "$HISI_B200_CODE_ROOT")/dl3dv_960_fs/dl3dv_test.txt}"
echo "  📋 场景清单           : $SCENES_FILE"
[ -f "$SCENES_FILE" ] || die "场景清单不存在: $SCENES_FILE
   → 07 号默认只转 train；test 清单要显式指定：
     HISI_B200_SUBSET=test bash 07_p_convert_dl3dv.sh
   → 或 export ABC_SCENES_FILE=<你的 test 清单绝对路径>"

# 🔴 2026-12-12 修（GPT 审查指出，已用合法清单复现）：
#    `grep -c` **无匹配时输出 `0` 但返回码为 1** → 触发 `|| echo 0`
#    → 变量变成两行 `0\n0` → `[ "$_bad" -eq 0 ]` 报 integer expected，
#    **合法的清单会被误拒**（阻塞评测）。
#    改为：`grep ... | head -1` 取首行 + `case` 校验纯数字，
#    并区分「没有匹配（合法，0）」与「读取失败（空）」。
_n_scene=$(grep -cve '^[[:space:]]*$' "$SCENES_FILE" 2>/dev/null | head -1)
case "$_n_scene" in ''|*[!0-9]*) _n_scene=0 ;; esac
echo "  🔢 清单行数           : $_n_scene"
[ "$_n_scene" -gt 0 ] || die "清单是空的或读不到: $SCENES_FILE"

# 13 号门 3 的同款硬要求：每行必须 .json 结尾（这里提前拦，别等 70 号跑一半才炸）
_bad=$(grep -vc '\.json$' "$SCENES_FILE" 2>/dev/null | head -1)
case "$_bad" in ''|*[!0-9]*) _bad=0 ;; esac
if [ "$_bad" -ne 0 ]; then
    echo "  不以 .json 结尾的行（前 5 条）:"
    grep -vn '\.json$' "$SCENES_FILE" 2>/dev/null | head -5 | sed 's/^/     /'
    die "清单有 $_bad 行不以 .json 结尾（70 号要的是相机 json 绝对路径，不是 scene_id）"
fi
ok "清单格式校验通过（$_n_scene 行，全部 .json 结尾）"

# ── 3. env ─────────────────────────────────────────────────────
if ! hq_conda_activate "$HISI_B200_CONDA_ENV"; then
    die "activate $HISI_B200_CONDA_ENV 失败（先 conda env list 确认）"
fi
ok "env: $HISI_B200_CONDA_ENV → $(command -v python)"

# ── 3b. GPU 选择（默认 0 号卡，与训练的 3,4,5,6 隔离）────────────
# 70 号第 453 行是 `dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")`
# —— **它不认卡号，只用 cuda:0**。所以必须靠 CUDA_VISIBLE_DEVICES 把
# 目标物理卡映射成"第 0 张可见卡"。
# ⚠️ 不设这个变量时，70 号会直接用**物理 0 号卡**（碰运气，训练若也占 0 就撞）。
# 峰哥的用法：训练占 3,4,5,6，评测固定走 0 号 → 互不干扰。
ABC_GPUS="${ABC_GPUS:-0}"
export CUDA_VISIBLE_DEVICES="$ABC_GPUS"
echo "  🎮 评测用卡   : $ABC_GPUS（CUDA_VISIBLE_DEVICES 已设；70 号只认 cuda:0，靠这个映射）"
echo "     ⚠️ 训练中跑评测仍会抢整机 CPU/IO，拖慢 s/step；"
echo "        若只是验证脚本能跑通，用 ABC_LIMIT=3 小试即可。"
# 用 -i 直接查这几张卡（不用行号算——多卡时 sed -n Np 会错位）
_nv=$(nvidia-smi --query-gpu=index,name,memory.used --format=csv,noheader \
      -i "$ABC_GPUS" 2>/dev/null || true)
if [ -n "$_nv" ]; then
    echo "$_nv" | sed 's/^/     该卡当前: /'
else
    warn "nvidia-smi 查不到卡 $ABC_GPUS（卡号写错？共 7 张：0-6）"
fi
[ -f "$REPO_2X/src/model/model.py" ] || die "缺 2Xplat 仓: $REPO_2X（先跑 11 号）"

# ── 4. 跑评测 ──────────────────────────────────────────────────
ABC_ONLY="${ABC_ONLY:-}"
ABC_LIMIT="${ABC_LIMIT:-0}"
ABC_OUT="${ABC_OUT:-$HISI_B200_MODEL_DIR/exp448/abc_eval_$(date +%Y%m%d_%H%M).json}"
ABC_SHEET_DIR="${ABC_SHEET_DIR:-$(dirname "$ABC_OUT")/sheets}"
mkdir -p "$(dirname "$ABC_OUT")" "$ABC_SHEET_DIR" 2>/dev/null || true

echo
hr
echo "## 🚀 开始评测"
echo "  🖼️  渲染分辨率 : 448²（三点统一；A 的输入 224²、B/C 的输入 448²）"
echo "  🎯 模式       : self,heldout（self=自重建非泛化，heldout=真泛化，分开报）"
echo "  🎚️  只评       : ${ABC_ONLY:-全部点}"
echo "  📊 评测点数   : A/B 2 基础 + C 类 ${#C_POINTS[@]} 个"
echo "  🔢 场景上限   : ${ABC_LIMIT}（0=全量）"
echo "  💾 结果 json  : $ABC_OUT"
echo "  🖼️  拼图目录   : $ABC_SHEET_DIR"
# 🔴 2026-12-14 峰哥要求：70 号加了进度条（零依赖，不引入 tqdm）。
#    终端直连 → 每步 \r 原地刷新，带 ETA；重定向到日志文件 → 自动降级为
#    10% 跳变打一行（否则 \r 会把日志刷成几十万字符的单行）。
echo "  ⏳ 进度条     : 终端直连=实时刷新带 ETA；重定向到日志=10% 跳变打印"
echo "     → 贴回日志时进度行是稀疏的 10% 档，完整日志见 \$ABC_OUT 同目录或 nohup.out"
hr
echo

ARGS=(--repo "$REPO_2X"
      --scenes-file "$SCENES_FILE"
      --ckpt-a "$CKPT_A"
      --ckpt-b "$CKPT_B"
      --out "$ABC_OUT"
      --sheet-dir "$ABC_SHEET_DIR")
# 🔴 2026-12-15 取消主点：所有 C 类点都走 `--ckpt-extra 标签=路径`（70 号
#    `:875` 只在 `--ckpt-c` 非空时才加 points["c"]，所以不传它就是「无主点」）。
#    这样 70 号的「基础三点」退化成 A/B 两点 + N 个 C 类点，汇总表并列不设主次。
for _x in "${C_POINTS[@]}"; do
    ARGS+=(--ckpt-extra "$_x")
done
[ -n "$ABC_ONLY" ] && ARGS+=(--only "$ABC_ONLY")
# 评测顺序（验证「顺序污染」用；留空 = 默认 a,b,c,x0,x1 即额外点排最后）
[ -n "${ABC_POINT_ORDER:-}" ] && ARGS+=(--point-order "$ABC_POINT_ORDER")
[ "$ABC_LIMIT" != "0" ] && ARGS+=(--limit "$ABC_LIMIT")

python "$FS_DIR/70_eval_abc_dl3dv.py" "${ARGS[@]}" || die "70 号评测失败（见上面输出）"

# ── 5. 汇总 ────────────────────────────────────────────────────
echo
hr
echo "## 📊 ABC 汇总（把这一段贴回来）"
hr
if [ -f "$ABC_OUT" ]; then
    echo "  💾 结果 json : $ABC_OUT  ($(stat -c %s "$ABC_OUT" 2>/dev/null) 字节)"
else
    echo "  ❌ 结果 json 没生成: $ABC_OUT"
fi
_n_sheet=$(find "$ABC_SHEET_DIR" -maxdepth 1 -name '*.png' 2>/dev/null | wc -l)
echo "  🖼️  拼图      : $_n_sheet 张 → $ABC_SHEET_DIR"
echo
echo "  ⚠️ 报数纪律（70 号头部口径声明，必须随数字一起写）："
echo "     · C−A 只能读作「整套方案净收益」，**不能说「p8/gpp64 带来 X dB」**"
echo "       （A 与 B/C 混了结构 + opacity 两个差异，本轮不归因单项）"
echo "     · self 是自重建（模型看过这些图），**不能当泛化**；heldout 才是真泛化"
echo "     · A 的高斯数是 B/C 的 1/4（224²/p4/gpp4=50,176 vs 448²/p8/gpp64=200,704）"
echo "       —— 这是模型能力差异，本来就该体现在数字里"
echo "  ⚠️ 结果与拼图都在黄区本地，AI 看不到。要看图请用 codeagent 或走审批导出。"
echo
echo "🎉 Done."
