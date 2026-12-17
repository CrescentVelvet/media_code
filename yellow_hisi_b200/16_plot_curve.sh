#!/usr/bin/env bash
# 16_plot_curve.sh —— 黄区 B200：对 14/15 号的训练日志画 loss/psnr 曲线。
#
# 🔒 AI 无法接触这台机器。峰哥手动执行，输出贴回来。
#    实时故障排查优先在服务器上输入 `codeagent`（黄区本地 AI）。
#
# ════════════════════════════════════════════════════════════════
# 为什么是薄壳（而不是把 py 搬进来）
# ════════════════════════════════════════════════════════════════
#   按 AGENTS.md §「机器目录 vs 算法目录」：
#     · 通用脚本 → 各自算法目录（`finesplat/`），跨机可跑
#     · 只在这台机器上跑的 → `yellow_hisi_b200/`
#   `finesplat/16_plot_train_curve.py` **没有任何黄区专属内容**
#   （无 /srv 路径、无 HISI_* 变量、不碰 GPU），纯粹「读日志 → 出图」，
#   本机 WSL / 蓝区 H100 都能用 → **留在 finesplat/**，是通用工具。
#   本文件只做黄区特化：定位日志、激活 env、把图落到 OUT_DIR。
#
# ════════════════════════════════════════════════════════════════
# 用法
# ════════════════════════════════════════════════════════════════
#   # 画 15 号正式训练（自动找最新日志）
#   bash yellow_hisi_b200/16_plot_curve.sh
#
#   # 画 14 号冒烟
#   PLOT_TARGET=smoke bash yellow_hisi_b200/16_plot_curve.sh
#
#   # 指定日志
#   PLOT_LOG=/path/to/xxx.log bash yellow_hisi_b200/16_plot_curve.sh
#
#   变量（都可 export 覆盖）：
#     PLOT_TARGET       formal（默认）| smoke
#     PLOT_LOG          直接指定日志路径（优先于 PLOT_TARGET）
#     PLOT_SMOOTH       平滑窗口（按记录数，默认 50≈1000 步；0=只画原始线）
#                       ⚠️ 只影响趋势红线；原始线永远画，诊断用原始记录不受影响
#     PLOT_FULL         1 = 额外画分项 loss / lr / s-step（默认 0 只画 loss+psnr）
#     PLOT_ALPHA        1 = 加 E7 alpha 栏（alpha_dense_loss 独立栏 + log y 轴；
#                       mean/sat 默认不画只打摘要——稳态无波动且信息冗余）；
#                       默认 0 不画；日志无 alpha_* 键时自动跳过（E3 基线）
#     PLOT_ALPHA_STAT   1 = 在 PLOT_ALPHA 基础上加回 mean/sat 栏（默认 0 不画）
#     PLOT_DIAG         1 = 训练健康诊断（默认 1；峰值/骤降/基线/l2 占比，纯文本）
#     PLOT_TABLE        step↔psnr 配对表每 N 条取一条（默认 200；0=不打印）
#     PLOT_BASELINE     均值填充基线 psnr（默认 13.45）
#     PLOT_AUTO_INSTALL 缺 matplotlib 时自动装（默认 1）；0 = 只提示不装
#     HISI_B200_PIP_INDEX  pip 源（默认清华，04_p 实测通）
#     HISI_B200_OUT_DIR 与 14/15 号同一个变量，指定则直接用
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
echo "  16_plot_curve.sh —— 训练曲线绘图"
echo "  git HEAD: $(git -C "$MC_DIR" rev-parse --short HEAD 2>/dev/null || echo '?')"
echo "════════════════════════════════════════════════════════════"

# ── 1. 定位日志 ────────────────────────────────────────────────
PLOT_TARGET="${PLOT_TARGET:-formal}"
PLOT_LOG="${PLOT_LOG:-}"

if [ -n "$PLOT_LOG" ]; then
    echo "  日志来源  : PLOT_LOG 显式指定"
elif [ "$PLOT_TARGET" = "smoke" ]; then
    OUT_DIR="${HISI_B200_OUT_DIR:-$HISI_B200_MODEL_DIR/exp448_smoke}"
    LOG_DIR="$OUT_DIR/logs"
    echo "  日志来源  : 14 号冒烟（$LOG_DIR）"
elif [ "$PLOT_TARGET" = "formal" ]; then
    # 15 号的 OUT_DIR 取决于 NPROC/BATCH（见 15 号第 99-102 行），
    # 这里不猜具体子目录，直接在 exp448/ 下找最新的 formal_*.log。
    OUT_DIR="${HISI_B200_OUT_DIR:-$HISI_B200_MODEL_DIR/exp448}"
    LOG_DIR="$OUT_DIR/logs"
    echo "  日志来源  : 15 号正式（$LOG_DIR，含各 gpu_bN 子目录的兜底搜索）"
else
    die "PLOT_TARGET=$PLOT_TARGET 无效（只能是 formal 或 smoke）"
fi

if [ -z "$PLOT_LOG" ]; then
    [ -d "$OUT_DIR" ] || die "输出根不存在: $OUT_DIR（14/15 号还没跑过？）"
    # ⚠️ 15 号的日志在 `exp448/<N>gpu_b<B>/logs/`（多一层子目录，见 15 号第 99-106 行），
    #    所以这里用 maxdepth 4 兜住 `logs/*.log` 与 `*/logs/*.log` 两种布局。
    PLOT_LOG=$(find "$OUT_DIR" -maxdepth 4 -name '*.log' -printf '%T@ %p\n' 2>/dev/null \
               | sort -rn | head -1 | cut -d' ' -f2-)
    [ -n "$PLOT_LOG" ] || die "$OUT_DIR 下没找到 .log（maxdepth 4）"
    echo "  选中日志  : $PLOT_LOG（最新的一个）"
fi
[ -f "$PLOT_LOG" ] || die "日志不存在: $PLOT_LOG"

# ── 2. env（需要 matplotlib）────────────────────────────────────
# 绘图不碰 GPU，但需要 finesplat env 里的 matplotlib。
if ! hq_conda_activate "$HISI_B200_CONDA_ENV"; then
    die "activate $HISI_B200_CONDA_ENV 失败（先确认 conda env list）"
fi
ok "env: $HISI_B200_CONDA_ENV → $(command -v python)"

if ! python -c "import matplotlib" 2>/dev/null; then
    echo "  ⚠️  $HISI_B200_CONDA_ENV 缺 matplotlib"

    if [ "${PLOT_AUTO_INSTALL:-1}" != "1" ]; then
        echo "     → PLOT_AUTO_INSTALL=0 → 不自动装，手动执行："
        echo "        python -m pip install --no-deps matplotlib"
        die "缺 matplotlib，无法画图"
    fi

    # ── 自动装（⚠️ 必须不破坏 env）──────────────────────────────
    # 🔴 为什么不能裸 `pip install matplotlib`：
    #    pip 的依赖解析会"顺手"升级 numpy / 拉新 torch。
    #    · numpy 1.26.4 是 2Xplat 钉死的（WSL finesplat env 实测就是这个版本），
    #      升级会让官方代码行为变化；
    #    · gsplat 的 .so 链着 torch ABI 编的，torch 一换就崩
    #      —— 10 号第 316 行对同一件事有详细说明。
    #    所以与 10 号一致：**--no-deps 只装 matplotlib 本身，不碰依赖树**。
    #
    # ⚠️ --no-deps 的代价：matplotlib 的依赖（contourpy/cycler/fonttools/
    #    kiwisolver/packaging/pillow/pyparsing/python-dateutil）不会被自动装。
    #    WSL 的 finesplat env 实测已有 matplotlib 3.11.2，说明这些依赖
    #    大概率已在 env 里（torch 生态常带 pillow/pyparsing）。
    #    装完会**逐个 import 验证**，缺哪个明确报出来，不静默留坑。
    echo "  📦 自动安装（--no-deps，不碰 numpy/torch）…"

    # 装前记录关键包版本，装后复核 —— 被改动就报警（照 10 号的做法）
    # 用 finesplat/01h_key_pkg_versions.py 而非 `python -c`：后者缺包会整体抛错，
    # 拿不到任何版本，且 shell 引号嵌套极易出错。
    _before=$(python "$FS_DIR/01h_key_pkg_versions.py" 2>/dev/null || true)
    echo "     装前: ${_before:-<取不到>}"

    _pip_index="${HISI_B200_PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"
    echo "     源  : $_pip_index（04_p 实测 tuna 通）"
    python -m pip install --no-cache-dir --no-deps -i "$_pip_index" matplotlib 2>&1 | tail -6
    _rc=${PIPESTATUS[0]}
    if [ "$_rc" -ne 0 ]; then
        echo "     → 换镜像重试：HISI_B200_PIP_INDEX=https://repo.huaweicloud.com/repository/pypi/simple"
        echo "     → pip 完整输出被 tail 截断，可去掉 tail 重跑看根因"
        die "pip install matplotlib 失败（退出码 $_rc）"
    fi

    _after=$(python "$FS_DIR/01h_key_pkg_versions.py" 2>/dev/null || true)
    echo "     装后: ${_after:-<取不到>}"
    if [ -n "$_before" ] && [ -n "$_after" ] && [ "$_before" != "$_after" ]; then
        warn "numpy/torch 版本变了（$_before → $_after）—— 与预期不符，请人工确认 env 状态"
    else
        ok "numpy/torch 未被改动"
    fi

    # ── 验证 import，缺依赖就自动补（仍 --no-deps，守住 numpy/torch）──
    # 🔴 2026-12-12 峰哥实测：WSL 探测时 pyparsing 恰好在 env 里，黄区**没有**
    #    → `--no-deps` 装完 import 失败。这是 --no-deps 的固有代价，
    #    必须有「自动补装缺失依赖」这一层，否则每次都要人工介入。
    #
    # 补装策略：从 import 报错里抓 `No module named 'X'`，映射成 pip 包名，
    #   · 白名单内（matplotlib 的纯 Python 依赖）→ 自动 `pip install --no-deps`
    #   · **numpy / torch / torchvision → 绝不自动装**（红线，见下）
    #   · 其它不认识的名字 → 停下来贴回给 AI，不瞎猜
    #
    # 🔴 为什么 numpy/torch 是红线：
    #   · numpy 1.26.4 是 2Xplat 钉死的，升级会让官方代码行为变化
    #   · gsplat 的 .so 链着 torch ABI 编的，torch 一换就崩（10 号第 316 行）
    _try_import() {
        python -c "import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot" 2>&1
    }

    # import 名 → pip 包名（不一致的要单独映射）
    _PIP_NAME() {
        case "$1" in
            PIL)      echo "pillow" ;;
            dateutil) echo "python-dateutil" ;;
            yaml)     echo "pyyaml" ;;
            cv2)      echo "opencv-python-headless" ;;
            *)        echo "$1" ;;
        esac
    }
    # 红线：这些绝不能自动装
    _IS_REDLINE() {
        case "$1" in
            numpy|torch|torchvision|gsplat) return 0 ;;
            *) return 1 ;;
        esac
    }

    _round=0
    while :; do
        _round=$((_round + 1))
        _imp_err=$(_try_import 2>&1)
        if [ -z "$_imp_err" ]; then
            ok "matplotlib 及依赖 import 通过（补装 $_((_round - 1)) 轮）"
            break
        fi
        echo "     ⚠️  import 失败（第 $_round 轮）:"
        echo "$_imp_err" | tail -3 | sed 's/^/        /'

        if [ "$_round" -gt 8 ]; then
            die "补装 8 轮仍失败，停止（避免无限循环）"
        fi

        # 抓缺失模块名
        _mod=$(echo "$_imp_err" | grep -oE "No module named ['\"][A-Za-z0-9_.]+['\"]" \
               | head -1 | sed "s/.*['\"]\([^'\"]*\)['\"].*/\1/")
        if [ -z "$_mod" ]; then
            echo "     → 不是「缺模块」类错误（可能是 ABI/权限问题），不自动处理"
            die "matplotlib import 失败（非缺依赖）"
        fi
        # 只取顶层包名（matplotlib.backends → matplotlib）
        _mod="${_mod%%.*}"
        _pip_pkg=$(_PIP_NAME "$_mod")

        if _IS_REDLINE "$_mod"; then
            echo "     🔴 缺的是 **$_mod** —— 这是本 env 的红线包，**不自动装**"
            echo "        · numpy 1.26.4 是 2Xplat 钉死的；torch 换了 gsplat 的 .so 就崩"
            echo "        → 贴回给 AI 判断（可能该换 env，而不是补包）"
            die "缺红线包 $_mod，需人工决策"
        fi

        echo "     📦 补装缺失依赖：$_mod → pip 包 $_pip_pkg（--no-deps）"
        python -m pip install --no-cache-dir --no-deps -i "$_pip_index" "$_pip_pkg" 2>&1 | tail -3
        _rc=${PIPESTATUS[0]}
        if [ "$_rc" -ne 0 ]; then
            echo "     → 装 $_pip_pkg 失败（退出码 $_rc）"
            die "补装依赖失败"
        fi
    done
fi
ok "matplotlib $(python -c 'import matplotlib;print(matplotlib.__version__)' 2>/dev/null)"

# ── 3. 画图 ────────────────────────────────────────────────────
echo
hr
# 🔴 2026-12-12 改（峰哥定）：py 侧的 `--step-window` 已删除（它把 85K 压成
#    85 点、尖峰全被平均掉），换成 `--smooth`（按记录数分箱求均值），
#    且**原始线永远会画**。这里同步换参数，否则 argparse 会直接报
#    unrecognized arguments。
# 🔴 2026-12-14 峰哥定：默认 20 → 50（约 1000 步一个点），趋势线更干净。
#    ⚠️ 这只影响**红线（看趋势）**：原始淡蓝细线永远画全部尖峰，且
#    `diagnose()` 用的是**原始逐条记录**（不吃平滑），所以峰值/骤降/collapse
#    判定**不受影响**。要看清某段细节仍可 `PLOT_SMOOTH=20` 或 `0`（只画原始线）。
PLOT_SMOOTH="${PLOT_SMOOTH:-50}"
PLOT_FULL="${PLOT_FULL:-0}"
# 🔴 2026-12-17 E7：alpha 图组开关（alpha_dense_loss_weight>0 的日志才有这些键）
PLOT_ALPHA="${PLOT_ALPHA:-0}"
PLOT_ALPHA_STAT="${PLOT_ALPHA_STAT:-0}"
# 🔴 2026-12-12：诊断默认**开**（峰哥跑完没看到峰值就是因为薄壳没传 --diag）
PLOT_DIAG="${PLOT_DIAG:-1}"
PLOT_TABLE="${PLOT_TABLE:-200}"
PLOT_BASELINE="${PLOT_BASELINE:-13.45}"
PLOT_BATCH="${PLOT_BATCH:-2}"   # 每卡 batch（仅用于解释波动幅度）
PLOT_OUT="$OUT_DIR/curve_$(basename "$PLOT_LOG" .log).png"
PLOT_CSV="$OUT_DIR/curve_$(basename "$PLOT_LOG" .log).csv"

echo "## 绘图"
echo "  日志     : $PLOT_LOG"
echo "  平滑窗口 : smooth=$PLOT_SMOOTH 条记录（≈ $((PLOT_SMOOTH * 20)) 步）；原始线总是会画"
echo "  图内容   : loss + psnr 两张$([ "$PLOT_FULL" = "1" ] && echo '（+ 分项/lr/s-step）' || echo '')"
echo "  alpha 栏 : $([ "$PLOT_ALPHA" = "1" ] && echo "开（alpha_dense_loss 独立 log 轴——偶发尖峰不再压扁基线波动；mean/sat 摘要打印不画图，PLOT_ALPHA_STAT=1 可加回）" || echo "关（默认）")"
echo "  健康诊断 : $([ "$PLOT_DIAG" = "1" ] && echo "开（峰值/骤降/基线/l2 占比）" || echo 关)"
echo "  配对表   : $([ "${PLOT_TABLE:-0}" -gt 0 ] 2>/dev/null && echo "每 $PLOT_TABLE 条" || echo 关)"
echo "  基线     : $PLOT_BASELINE dB（均值填充）"
echo "  输出 png : $PLOT_OUT"
echo "  输出 csv : $PLOT_CSV"
echo

_ARGS=(--out "$PLOT_OUT" --csv "$PLOT_CSV" --smooth "$PLOT_SMOOTH")
[ "$PLOT_FULL" = "1" ] && _ARGS+=(--full)
[ "$PLOT_ALPHA" = "1" ] && _ARGS+=(--alpha)
[ "$PLOT_ALPHA_STAT" = "1" ] && _ARGS+=(--alpha-stat)
# 🔴 诊断与配对表：纯文本，缺 matplotlib 也能跑（--diag 不 import matplotlib）
[ "$PLOT_DIAG" = "1" ] && _ARGS+=(--diag)
[ "${PLOT_TABLE:-0}" -gt 0 ] 2>/dev/null && _ARGS+=(--table "$PLOT_TABLE")
_ARGS+=(--baseline "$PLOT_BASELINE")
_ARGS+=(--batch "$PLOT_BATCH")
python "$FS_DIR/16_plot_train_curve.py" "$PLOT_LOG" "${_ARGS[@]}" \
    || die "绘图失败（见上面输出）"

# ── 4. 汇总 ────────────────────────────────────────────────────
echo
hr
echo "## PLOT 汇总（把这一段贴回来）"
hr
if [ -f "$PLOT_OUT" ]; then
    echo "  曲线图 : $PLOT_OUT  ($(stat -c %s "$PLOT_OUT" 2>/dev/null) 字节)"
else
    echo "  ❌ 曲线图没生成：$PLOT_OUT"
fi
[ -f "$PLOT_CSV" ] && echo "  指标表 : $PLOT_CSV  ($(wc -l < "$PLOT_CSV" 2>/dev/null) 行)"
echo
echo "  ⚠️ 图在黄区本地，AI 看不到。要看图请："
echo "     · 用 codeagent（黄区本地 AI）描述，或"
echo "     · 把 png 想办法弄出来（黄区上行被阻断，可能需要走审批）"
echo "  ⚠️ 判读提醒："
echo "     · 首步 loss 量级本就不可预期（p4→p8、gpp4→64 结构变了），别当失败判据"
echo "     · loss 降但 psnr 不升 = 过拟合或 lr 太高"
echo "     · s/step 首条偏大（含编译/预热），看均值或中位数"
echo
echo "🎉 Done."
