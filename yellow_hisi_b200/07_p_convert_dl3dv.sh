#!/usr/bin/env bash
# 07_p_convert_dl3dv.sh —— 黄区 B200：DL3DV 已解压目录 → 2Xplat 训练格式（一键）
#
# 🔒 AI 无法接触这台机器。峰哥手动执行，输出贴回来。
#
# ════════════════════════════════════════════════════════════════
# 为什么放在 07_p（探针段）而不是 16（实操段）
# ════════════════════════════════════════════════════════════════
#   它**不建 env、不装包、不占 GPU**，只做文件搬运 + json 重写；
#   依赖只有 `numpy` + `PIL`（系统 python3 就有）。
#   与 06_p 一样**与 2Xplat env 无关**，所以归在探针/准备段，
#   可以和 `10_setup_env_2xplat.sh` **并行跑**（那个也只补依赖，不占 GPU）。
#
# ════════════════════════════════════════════════════════════════
# ⚠️ 三个必须先想清楚的事（错了会静默出错）
# ════════════════════════════════════════════════════════════════
#   1) **口径**：必须先跑 `06_p_transforms.sh` 拿到 `CONV=RAW_OPENGL`。
#      若 `CONV=ALREADY_OPENCV`，本脚本**拒绝转换** —— 23c 会多乘一次 C_FLIP，
#      把每个相机绕 x 轴翻 180°（前景 z 全负 → 模糊/重影，**但不报错**）。
#   2) **--scale**：23c **不给默认值**，缺了直接退。值取自 06 的 `SC=`
#      （= `transforms.w ÷ 实际图片宽`，960P 档应为 4.0）。
#   3) **清单格式**：官方 2Xplat 的 `src/data/dl3dv_train.txt` 是**路径**格式
#      （`path/to/dl3dv/<scene_id>/opencv_cameras.json`），而 23c 的
#      `--scenes-file` 要**纯 scene_id**。本脚本自动抽 scene_id，不用你手写 sed。
#      ⚠️ 官方清单是 **9228 行**，蓝区用的是 10347 行 —— **不是同一份**。
#      转换后以「磁盘实际场景」为准，不盲信任何一份清单。
#
# ════════════════════════════════════════════════════════════════
# 用法
# ════════════════════════════════════════════════════════════════
#   bash yellow_hisi_b200/07_p_convert_dl3dv.sh 2>&1 | tee ~/convert_$(date +%Y%m%d_%H%M).log
#
#   变量（都可 export 覆盖）：
#     HISI_B200_DL3DV_ROOT   ⚠️ 必须  DL3DV-10K 根（解压后）
#     HISI_B200_FS_OUT       输出根（默认 $HISI_B200_CODE_ROOT/../dl3dv_960_fs）
#     HISI_B200_DL3DV_SCALE  默认 4.0（应等于 06 的 SC=）
#     HISI_B200_SUBSET       train | test（默认 train）
#     HISI_B200_LIMIT        只转 N 个（0=全量；先小试再全量）
#     HISI_B200_LINK_MODE    symlink（默认，不占磁盘）| copy
#     HISI_B200_SCENES_FILE  ⚠️ 官方清单路径（默认从 2Xplat 仓取，仓不在就报）
#     HISI_B200_WORKERS      默认 2
#     HISI_B200_DRY          1 = dry（不写盘）
#
#   跑完把「CONVERT 汇总」那一段贴回来。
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

echo "🚀 [07_p] DL3DV 目录 → 训练格式  $(date '+%Y-%m-%d %H:%M:%S %Z')"
hr
echo "  HEAD    : $(git -C "$MC_DIR" rev-parse HEAD 2>/dev/null || echo FAILED)"
echo "  commit  : $(git -C "$MC_DIR" log --oneline -1 2>/dev/null || echo FAILED)"
_dirty=$(git -C "$MC_DIR" status --porcelain 2>/dev/null | wc -l)
[ "${_dirty:-0}" -gt 0 ] && warn "工作区有 $_dirty 处未提交改动 —— 跑的不是干净版本"
hr

# ════════════════════════════════════════════════════════════
echo
echo "## 0. 必填变量与前置"

# ── 数据根：给本机默认值（候选里第一个存在的），已设的变量不覆盖 ──
# ⚠️ 前缀是 **/srv**（不是 /src）—— commit 9bab58c 已按 VERDICT3 的实测 conda
#    路径 `/srv/kirin_descartes_software/...` 更正。写错会因 SRC 不存在而 die。
SRC="${HISI_B200_DL3DV_ROOT:-}"
if [ -z "$SRC" ]; then
    for _c in \
        "$HISI_B200_CODE_ROOT/../DL3DV/DL3DV-10K" \
        "/srv/kirin_descartes_software/home/y00882697/DL3DV/DL3DV-10K" \
        "/srv/kirin_descartes_software/home/y00882697/DL3DV/DL3DV-ALL-960P" \
        "$HOME/DL3DV/DL3DV-10K" ; do
        if [ -d "$_c" ]; then SRC="$_c"; break; fi
    done
fi
[ -n "$SRC" ] || SRC="/srv/kirin_descartes_software/home/y00882697/DL3DV/DL3DV-10K"
OUT="${HISI_B200_FS_OUT:-$(dirname "$HISI_B200_CODE_ROOT")/dl3dv_960_fs}"
SCALE="${HISI_B200_DL3DV_SCALE:-4.0}"
SUBSET="${HISI_B200_SUBSET:-train}"
LIMIT="${HISI_B200_LIMIT:-0}"
LINK_MODE="${HISI_B200_LINK_MODE:-symlink}"
WORKERS="${HISI_B200_WORKERS:-2}"
DRY="${HISI_B200_DRY:-0}"
REPO_2X="$HISI_B200_CODE_ROOT/2Xplat"
CONV="$FS_DIR/23c_prepare_dl3dv_dir.py"

echo "  SRC        : $SRC"
echo "  OUT        : $OUT"
echo "  SCALE      : $SCALE   （应等于 06 的 SC=）"
echo "  SUBSET     : $SUBSET"
echo "  LIMIT      : $LIMIT   （0=全量）"
echo "  LINK_MODE  : $LINK_MODE"
echo "  WORKERS    : $WORKERS"
echo "  DRY        : $DRY"

[ -d "$SRC" ] || die "SRC 不是目录: $SRC"
[ -f "$CONV" ] || die "缺 $CONV（media_code 仓不完整？push 前先确认已 commit）"
ok "输入齐"

# ── 口径门：06 没确认 RAW_OPENGL 就不许转 ──
#   这里不重跑 06（它要扫场景、耗时），只检查用户有没有明确声明。
#   ⚠️ 不自动跑 06 是因为它与本脚本可能同时在跑（并行），重复扫盘没意义。
echo
echo "  口径确认（06_p_transforms.sh 的 CONV= 字段）："
# ── 优先级：显式 env > 06 落盘的 verdict > 报错 ──
# ⚠️ **故意不给 RAW_OPENGL 默认值**。理由：
#   默认值 = 隐式声明「我确认过口径」，而口径没确认就转的后果是
#   **静默出错** —— 数据若已转 OpenCV，23c 会多乘一次 C_FLIP，
#   每个相机绕 x 轴翻 180°（前景 z 全负、像素偏差中位 550px、
#   模糊重影）但**不抛异常**，要等训练完看 PSNR 莫名偏低才发现。
#   改成「读 06 的 verdict 文件」既免手输，又不绕过这道门。
VERDICT_FILE="${HISI_B200_TFM_VERDICT:-/tmp/hisi_b200_tfm_verdict.txt}"
CONV_SRC="显式 HISI_B200_CONV"
if [ -z "${HISI_B200_CONV:-}" ] && [ -f "$VERDICT_FILE" ]; then
    _v=$(grep -oE 'CONV=[A-Z_]+' "$VERDICT_FILE" 2>/dev/null | tail -1 | cut -d= -f2)
    if [ -n "$_v" ]; then
        HISI_B200_CONV="$_v"
        CONV_SRC="$VERDICT_FILE"
        _mtime=$(stat -c %Y "$VERDICT_FILE" 2>/dev/null || echo 0)
        _age=$(( $(date +%s) - _mtime ))
        echo "  从 06 的 verdict 自动读取: CONV=$HISI_B200_CONV（$_age 秒前跑的）"
        [ "$_age" -gt 86400 ] && warn "06 的 verdict 超过 24 小时 —— 数据若换过请重跑 06"
    fi
fi
if [ -z "${HISI_B200_CONV:-}" ]; then
    bad "口径未确认（既无 HISI_B200_CONV，也没找到 06 的 verdict）"
    echo "     → 先跑 06（它会把 CONV 写到 $VERDICT_FILE，本脚本自动读）："
    echo "         bash yellow_hisi_b200/06_p_transforms.sh"
    echo "     → 或手动声明：HISI_B200_CONV=RAW_OPENGL bash yellow_hisi_b200/07_p_convert_dl3dv.sh"
    echo "     → 若 06 报 CONV=ALREADY_OPENCV，**不要转**：23c 会多乘一次 C_FLIP"
    echo "        把每个相机绕 x 轴翻 180°（前景 z 全负 → 模糊/重影，但不报错）"
    echo "     → 若 06 报 SEV=UNKNOWN / KIND=ambiguous，判据失效，须先逐位对拍"
    die "口径未确认（这是刻意的：不确认就转 = 静默出错）"
fi
echo "  CONV 来源: $CONV_SRC"
case "$HISI_B200_CONV" in
    RAW_OPENGL)
        ok "CONV=RAW_OPENGL —— 原生 OpenGL c2w，23c 的换基公式适用" ;;
    ALREADY_OPENCV)
        bad "CONV=ALREADY_OPENCV —— **数据已转 OpenCV，23c 不能用**"
        echo "     → 23c 会多乘一次 C_FLIP：每个相机绕 x 轴翻 180°，"
        echo "        45/45 前景点 z 变负（落到相机背后），像素偏差中位 550px"
        echo "        → 图像模糊/重影，**但不抛异常**（蓝区实测，EXPERIMENTS.md 2026-12-03）"
        echo "     → 需要先改 23 号/23c 的换基公式（去掉 C_FLIP），不是调参"
        die "口径不符，拒绝转换" ;;
    *)
        die "HISI_B200_CONV=$HISI_B200_CONV 无法识别（只接受 RAW_OPENGL / ALREADY_OPENCV）" ;;
esac

# ════════════════════════════════════════════════════════════
echo
echo "## 1. 解释器（23c 只要 numpy + PIL，不需要 torch）"
# ⚠️ 不要用 2xplat env：它可能还没建（10 号未跑）。系统 python3 就够。
PY=""
for _c in python3 python; do
    command -v "$_c" >/dev/null 2>&1 || continue
    if "$_c" -c "import numpy, PIL" 2>/dev/null; then PY="$_c"; break; fi
done
if [ -z "$PY" ]; then
    # 退而求其次：找任意带 numpy+PIL 的解释器（含 conda env）
    for _c in "$HOME"/miniconda3/envs/*/bin/python /opt/conda/envs/*/bin/python; do
        [ -x "$_c" ] || continue
        if "$_c" -c "import numpy, PIL" 2>/dev/null; then PY="$_c"; break; fi
    done
fi
if [ -z "$PY" ]; then
    bad "找不到带 numpy + PIL 的 python"
    echo "     → 23c 只依赖这两个，但必须有："
    echo "         python3 -c 'import numpy, PIL'  # 验证"
    echo "     → 装：pip install numpy pillow（走可用镜像，见 README §6.6 F）"
    die "解释器不满足"
fi
echo "  解释器: $PY ($("$PY" -V 2>&1))"
echo "  numpy  : $("$PY" -c 'import numpy;print(numpy.__version__)' 2>/dev/null)"
echo "  PIL    : $("$PY" -c 'import PIL;print(PIL.__version__)' 2>/dev/null)"
ok "解释器就绪"

# ════════════════════════════════════════════════════════════
echo
echo "## 2. scene_id 清单（官方清单是路径格式，自动抽 id）"
# 官方 2Xplat 的 src/data/dl3dv_train.txt 每行是
#   path/to/dl3dv/<scene_id>/opencv_cameras.json
# 23c 的 --scenes-file 要纯 scene_id（一行一个）。
SCENES_FILE="${HISI_B200_SCENES_FILE:-}"
if [ -z "$SCENES_FILE" ]; then
    _cand="$REPO_2X/src/data/dl3dv_${SUBSET}.txt"
    if [ -f "$_cand" ]; then
        SCENES_FILE="$_cand"
        ok "用 2Xplat 仓内官方清单: $SCENES_FILE"
    else
        warn "找不到 $_cand（2Xplat 仓还没归位？05_p_stage.sh 跑了吗）"
        echo "     → 两条路："
        echo "        a) 先跑 05_p_stage.sh + 10 号，让 2Xplat 仓就位；"
        echo "        b) 设 HISI_B200_SCENES_FILE=/你的清单路径（路径格式或纯 id 都行）"
        die "没有 scene 清单，无法保证与官方 train 集合一致"
    fi
fi
[ -f "$SCENES_FILE" ] || die "SCENES_FILE 不存在: $SCENES_FILE"

# 抽 scene_id：兼容「路径格式」与「纯 id」两种输入
ID_LIST="$OUT/_ids_${SUBSET}.txt"
mkdir -p "$OUT" || die "建输出根失败: $OUT"
"$PY" - "$SCENES_FILE" "$ID_LIST" <<'PY' || die "抽 scene_id 失败"
import os, re, sys
src, dst = sys.argv[1], sys.argv[2]
ids, bad = [], []
with open(src, encoding="utf-8", errors="replace") as f:
    for ln, line in enumerate(f, 1):
        s = line.strip()
        if not s:
            continue
        if s.endswith(".json"):
            # path/to/dl3dv/<scene_id>/opencv_cameras.json → 取父目录名
            sid = os.path.basename(os.path.dirname(s))
        else:
            sid = s
        # scene_id 是 64 位十六进制 sha256；不匹配只警告不拒绝
        # （不同版本清单格式可能有别的 id 形态）
        if not re.fullmatch(r"[0-9a-f]{64}", sid):
            bad.append((ln, s[:70]))
        ids.append(sid)
uniq = sorted(set(ids))
with open(dst, "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(uniq) + "\n")
print(f"  输入 {len(ids)} 行 → 去重 {len(uniq)} 个 scene_id")
print(f"  已写 {dst}")
if bad:
    print(f"  ⚠️ {len(bad)} 行不是 64 位十六进制 id（前 3）：")
    for ln, s in bad[:3]:
        print(f"       L{ln}: {s}")
    print("     → 若这是官方清单，可能是版本差异；先核对 06 的场景数是否对得上")
PY
_n_ids=$(grep -c . "$ID_LIST" 2>/dev/null || true)
echo "  scene_id 清单: $ID_LIST (${_n_ids:-0} 个)"

# ── 覆盖率核对：清单 id 数 vs 磁盘实际场景数 ──
# 23c 的 scenes = find_scenes(src) ∩ want（`:375-377`），即**磁盘上必须真有**才转。
# 清单比产出多，只可能是「磁盘上没这个场景」—— 这不是 bug，但要看得见，
# 否则「官方 9228 行 → 产出 7880 行」的缺口无从解释。
_n_disk=$("$PY" - "$SRC" <<'PYX'
import os, sys
src = sys.argv[1]
root_depth = src.rstrip("/").count("/")
n = 0
for dirpath, dirnames, filenames in os.walk(src):
    if dirpath.rstrip("/").count("/") - root_depth >= 3:
        dirnames[:] = []
    if "transforms.json" in filenames:
        n += 1
        dirnames[:] = []
print(n)
PYX
)
_n_disk="${_n_disk:-0}"
echo "  磁盘场景数  : $_n_disk（含 transforms.json 的目录）"
if [ "${_n_ids:-0}" -gt 0 ] && [ "$_n_disk" -gt 0 ]; then
    if [ "$_n_disk" -lt "$_n_ids" ]; then
        warn "磁盘只有 $_n_disk 个场景 < 清单 $_n_ids 个 —— 缺的 $((_n_ids - _n_disk)) 个不会被转"
        echo "     → 23c 的 scenes = 磁盘场景 ∩ 清单 id（23c:375-377），磁盘没有就跳过"
        echo "     → 这不是错误：DL3DV-ALL-960P 只下了部分卷时本来就对不上"
        echo "     → 训练用产出清单即可（它只列真转成功的），但报告要写明实际场景数"
    else
        ok "磁盘场景数 ≥ 清单 id 数"
    fi
fi

# ════════════════════════════════════════════════════════════
echo
echo "## 3. 先 dry 3 个场景（不写盘，验 scale 与图像落位）"
# ⚠️ dry 是必须的：23c 的 _check_scale 会在实测尺寸与推算不符时拒绝，
#    但那要真跑到那一步。先 dry 能在秒级发现 --scale 给错。
# ⚠️ 第 3 节**永远**是 dry（不写盘）—— 它的职责就是秒级验证 --scale 与图像落位。
#    `_DRY_ARGS` 只在第 4 节用（决定正式转换是否也 dry）。
"$PY" "$CONV" --src "$SRC" --out "$OUT" \
    --scale "$SCALE" --images-dir images_4 \
    --subset "$SUBSET" --scenes-file "$ID_LIST" \
    --limit 3 --workers 1 --dry || die "dry 失败 —— 先看上面报错（常见：--scale 给错）"
ok "dry 3 个场景通过"

# ════════════════════════════════════════════════════════════
echo
echo "## 4. 正式转换"
if [ "$DRY" = "1" ]; then
    warn "HISI_B200_DRY=1 → 全程 dry，不写盘。到此结束。"
else
    _LIM=""
    [ "$LIMIT" != "0" ] && _LIM="--limit $LIMIT"
    echo "  转 $SUBSET 集，workers=$WORKERS，link=$LINK_MODE ${_LIM:+limit=$LIMIT}"
    echo "  ⚠️ 全量 960P 约 2.8 TB；symlink 模式不占额外空间，copy 模式要预留同等空间"
    # 转换日志落盘：23c 的 ok/skip/fail 统计与失败明细只在 stdout，
    # 不落盘的话「清单比官方少 1348 个」这类缺口事后无从追溯。
    mkdir -p "$OUT/_logs" || true
    _CONV_LOG="$OUT/_logs/convert_${SUBSET}_$(date +%Y%m%d_%H%M).log"
    echo "  转换日志: $_CONV_LOG"
    _T0=$(date +%s)
    "$PY" "$CONV" --src "$SRC" --out "$OUT" \
        --scale "$SCALE" --images-dir images_4 \
        --subset "$SUBSET" --scenes-file "$ID_LIST" \
        --workers "$WORKERS" --link-mode "$LINK_MODE" $_LIM 2>&1 | tee "$_CONV_LOG"
    _RC=${PIPESTATUS[0]}
    _T1=$(date +%s)
    echo "  墙钟 = $((_T1 - _T0)) 秒   退出码 = $_RC"
    # ⚠️ 23c 的退出码是 `0 if len(fails) < len(jobs) else 1`，
    #    少量失败不阻塞（这是刻意的：个别场景缺图不该拦住全量转换）。
    #    但必须把失败数显式打出来，不能让人以为「全转成功了」。
    [ "$_RC" -ne 0 ] && die "转换失败（退出码 $_RC）—— 看 $_CONV_LOG"
fi

# ════════════════════════════════════════════════════════════
echo
echo "## 5. CONVERT 汇总（把这一段贴回来）"
hr
LST="$OUT/dl3dv_${SUBSET}.txt"
_n_scenes=$(find "$OUT/$SUBSET" -maxdepth 1 -mindepth 1 -type d 2>/dev/null | wc -l)
_n_json=$(find "$OUT/$SUBSET" -maxdepth 2 -name opencv_cameras.json 2>/dev/null | wc -l)
echo "  场景目录数   : $_n_scenes"
echo "  相机 json 数 : $_n_json"
# 23c 的 ok/skip/fail 统计（从转换日志里提；dry 或日志缺失时为空）
if [ -n "${_CONV_LOG:-}" ] && [ -f "$_CONV_LOG" ]; then
    _last=$(grep -oE 'ok=[0-9]+ skip=[0-9]+ fail=[0-9]+' "$_CONV_LOG" 2>/dev/null | tail -1)
    [ -n "$_last" ] && echo "  23c 统计     : $_last"
    _nf=$(grep -c '⚠️ 失败' "$_CONV_LOG" 2>/dev/null || true)
    if [ "${_nf:-0}" -gt 0 ]; then
        warn "有失败场景（23c 只列前 10 个），完整原因在转换日志"
        grep -A11 '⚠️ 失败' "$_CONV_LOG" 2>/dev/null | head -12 | sed 's/^/     /'
    fi
fi
if [ "$DRY" != "1" ]; then
    echo "  训练清单     : $LST"
    if [ -f "$LST" ]; then
        _nl=$(grep -c . "$LST" 2>/dev/null || true)
        echo "  清单行数     : $_nl"
        echo "  首 2 行:"
        head -2 "$LST" 2>/dev/null | sed 's/^/    /'
        # 13 号门 3 的硬要求：每行必须以 .json 结尾
        _bad=$(grep -vc '\.json$' "$LST" 2>/dev/null || true)
        if [ "${_bad:-0}" -gt 0 ]; then
            bad "清单有 $_bad 行不以 .json 结尾 —— 13 号门 3 会直接 fail"
        else
            ok "清单每行都是 .json 路径（13 号门 3 的格式要求）"
        fi
    else
        warn "没找到 $LST（dry 模式不会产出）"
    fi
    # 断点续跑/抽检：随机 2 个场景验结构
    echo
    echo "  抽检 2 个场景："
    "$PY" - "$OUT" "$SUBSET" <<'PY' || warn "抽检失败（不阻塞，但必须人工看）"
import json, os, sys
import numpy as np
out, subset = sys.argv[1], sys.argv[2]
base = os.path.join(out, subset)
if not os.path.isdir(base):
    print("    （无场景目录）"); raise SystemExit(0)
scenes = sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)))
if not scenes:
    print("    （没有场景）"); raise SystemExit(0)
need = {"file_path", "w2c", "h", "w", "fx", "fy", "cx", "cy"}
for sid in scenes[:2]:
    jp = os.path.join(base, sid, "opencv_cameras.json")
    try:
        with open(jp, encoding="utf-8") as f:
            j = json.load(f)
    except Exception as e:
        print(f"    ❌ {sid[:20]}… 读不了: {e}"); continue
    fr = j.get("frames", [])
    if not fr:
        print(f"    ❌ {sid[:20]}… frames 为空"); continue
    miss = need - set(fr[0].keys())
    if miss:
        print(f"    ❌ {sid[:20]}… frame 缺键 {sorted(miss)}"); continue
    W = np.array(fr[0]["w2c"], dtype=np.float64)
    if W.shape != (4, 4) or not np.allclose(W[3], [0, 0, 0, 1], atol=1e-9):
        print(f"    ❌ {sid[:20]}… w2c 末行不是 [0,0,0,1]"); continue
    img = os.path.join(base, sid, fr[0]["file_path"])
    if not os.path.isfile(img):
        print(f"    ❌ {sid[:20]}… 首帧图片不在盘上: {img}")
        print("       → symlink 模式跨盘/挂载点会断，改 HISI_B200_LINK_MODE=copy")
        continue
    print(f"    ✅ {sid[:20]}… frames={len(fr)} {fr[0]['w']}×{fr[0]['h']} "
          f"fx={fr[0]['fx']:.1f} 首帧在盘")
PY
fi
hr
echo "🎉 HISI_B200_CONVERT_DONE"
echo
echo "下一步（数据线完成）："
echo "  · 另一条线：bash yellow_hisi_b200/10_setup_env_2xplat.sh（复用 env 补依赖，可并行）"
echo "  · 汇合：HISI_B200_DATA_LIST=$LST bash yellow_hisi_b200/13_gate_checks.sh"
echo
echo "⚠️ 两条提醒："
echo "   ① 官方 dl3dv_train.txt 是 9228 行，蓝区用的是 10347 行 —— **不是同一份**。"
echo "      本脚本按你给的清单转；若要复现蓝区口径，需拿到蓝区那份清单。"
echo "   ② 50 号评测读 <data_root>/test/，所以 --subset test 也要转一份"
echo "      （HISI_B200_SUBSET=test 再跑一次），否则评测会全部跳过。"
