#!/usr/bin/env bash
# 批量渲染四方法的内插对比视频，产物落在**样例目录的子文件夹**里。
#
#   海思竞品      <case>/hisi/orbit/orbit.mp4
#   FineSplat s1  <case>/finesplat_orbit/orbit/orbit.mp4
#   MVP           <case>/mvp/orbit/orbit.mp4
#   UMVP          <case>/umvp/orbit/orbit.mp4
#
# 为什么写进数据集目录：用户明确要求「结果也保存在样例文件夹的子文件夹中」。
# 原始文件（images/、*_cameras.json、*_stage1_recentered.ply）一律只读不改。
#
# 用法：
#   PX=448 bash umvp/21_render_orbit_batch.sh          # 全部 34 case
#   CASES="case10 case20" bash umvp/21_render_orbit_batch.sh
#   METHODS="hisi,mvp" bash umvp/21_render_orbit_batch.sh
#   FORCE=1 ...                                        # 已有 mp4 也重渲
set -o pipefail

DS="${DS:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
PX="${PX:-448}"   # 不叫 SIZE：conda activate 会把 SIZE 改成编译器工具路径（实测踩过）
FPSV="${FPSV:-24}"  # 同理：FPS 也可能被工具链占用
FPS_PER_SEG="${FPS_PER_SEG:-12}"
METHODS="${METHODS:-hisi,fs_s1_p,mvp,umvp}"
CASES="${CASES:-}"
FORCE="${FORCE:-0}"
UMVP_PREP="${UMVP_PREP:-/home/velvet/output/umvp_results/prepared}"
MVP_CAMS="${MVP_CAMS:-/mnt/d/output/results/mvp_results/mvp}"
LOG_DIR="${LOG_DIR:-/home/velvet/output/umvp_results/orbit_logs}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p "$LOG_DIR"

src_conda() {
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
}

has() { case ",$METHODS," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }

# 选 case 列表
if [ -n "$CASES" ]; then
    CASE_DIRS=""
    for c in $CASES; do
        CASE_DIRS="$CASE_DIRS $(ls -d "$DS"/${c}*_nopose_recentered 2>/dev/null | head -1)"
    done
else
    CASE_DIRS=$(ls -d "$DS"/*_nopose_recentered 2>/dev/null | sort -V)
fi
N=$(echo $CASE_DIRS | wc -w)
echo "🚀 内插视频批量渲染"
echo "  数据  $DS"
echo "  方法  $METHODS"
echo "  case  $N 个 | ${PX}² @ ${FPSV}fps | 每段 ${FPS_PER_SEG} 帧"
echo ""

i=0
FAIL=0
for d in $CASE_DIRS; do
    [ -d "$d" ] || continue
    i=$((i + 1))
    case_name=$(basename "$d")
    echo "[$i/$N] $case_name"

    # ── 海思竞品 ──
    if has hisi; then
        out="$d/hisi/orbit/orbit.mp4"
        if [ -f "$out" ] && [ "$FORCE" != "1" ]; then
            echo "   ⏭  hisi 已有"
        else
            src_conda; conda activate umvp
            ORBIT_CASE_DIR="$d" ORBIT_OUT_DIR="$d/hisi/orbit" ORBIT_RENDER_SIZE="$PX" \
            ORBIT_FPS="$FPSV" ORBIT_FRAMES_PER_SEG="$FPS_PER_SEG" \
                python "$SCRIPT_DIR/14_render_orbit_ply.py" --model hisi \
                > "$LOG_DIR/${case_name}_hisi.log" 2>&1
            if [ $? -eq 0 ]; then echo "   ✅ hisi"; else echo "   ❌ hisi（见 $LOG_DIR/${case_name}_hisi.log）"; FAIL=$((FAIL + 1)); fi
        fi
    fi

    # ── FineSplat stage-1（竞品输入位姿）──
    if has fs_s1_p; then
        out="$d/finesplat_orbit/orbit/orbit.mp4"
        if [ -f "$out" ] && [ "$FORCE" != "1" ]; then
            echo "   ⏭  fs_s1_p 已有"
        else
            src_conda; conda activate umvp
            ORBIT_CASE_DIR="$d" ORBIT_OUT_DIR="$d/finesplat_orbit/orbit" ORBIT_RENDER_SIZE="$PX" \
            ORBIT_FPS="$FPSV" ORBIT_FRAMES_PER_SEG="$FPS_PER_SEG" \
                python "$SCRIPT_DIR/14_render_orbit_ply.py" --model fs_s1_p \
                > "$LOG_DIR/${case_name}_fs_s1_p.log" 2>&1
            if [ $? -eq 0 ]; then echo "   ✅ fs_s1_p"; else echo "   ❌ fs_s1_p（见 $LOG_DIR/${case_name}_fs_s1_p.log）"; FAIL=$((FAIL + 1)); fi
        fi
    fi

    # ── MVP ──
    if has mvp; then
        out="$d/mvp/orbit/orbit.mp4"
        if [ -f "$out" ] && [ "$FORCE" != "1" ]; then
            echo "   ⏭  mvp 已有"
        else
            if [ ! -f "$MVP_CAMS/$case_name/cameras_mvp.json" ]; then
                echo "   ⚠️  mvp 缺 cameras_mvp.json，跳过"
            else
                src_conda; conda activate mvp
                ORBIT_CASE_DIR="$d" ORBIT_OUT_DIR="$d/mvp/orbit" ORBIT_RENDER_SIZE="$PX" \
                ORBIT_FPS="$FPSV" ORBIT_FRAMES_PER_SEG="$FPS_PER_SEG" \
                ORBIT_CAMS_DIR="$MVP_CAMS/$case_name" \
                    python "$SCRIPT_DIR/16_render_orbit_mvp.py" \
                    > "$LOG_DIR/${case_name}_mvp.log" 2>&1
                if [ $? -eq 0 ]; then echo "   ✅ mvp"; else echo "   ❌ mvp（见 $LOG_DIR/${case_name}_mvp.log）"; FAIL=$((FAIL + 1)); fi
            fi
        fi
    fi

    # ── UMVP ──
    if has umvp; then
        out="$d/umvp/orbit/orbit.mp4"
        fj="$UMVP_PREP/${case_name}.json"
        if [ -f "$out" ] && [ "$FORCE" != "1" ]; then
            echo "   ⏭  umvp 已有"
        else
            # prepared json 不存在就现场转（幂等，只读原图与相机）
            if [ ! -f "$fj" ]; then
                src_conda; conda activate umvp
                python "$SCRIPT_DIR/10_convert_hisilicon_cameras.py" \
                    --case-dir "$d" --out "$fj" --scene-name "$case_name" \
                    > "$LOG_DIR/${case_name}_prep.log" 2>&1
            fi
            src_conda; conda activate umvp
            ( cd /home/velvet/repos/UMVP && PYTHONPATH=/home/velvet/repos/UMVP \
              ORBIT_CASE_DIR="$d" ORBIT_OUT_DIR="$d/umvp/orbit" ORBIT_RENDER_SIZE="$PX" \
              ORBIT_FPS="$FPSV" ORBIT_FRAMES_PER_SEG="$FPS_PER_SEG" \
              ORBIT_FRAMES_JSON="$fj" \
                python "$SCRIPT_DIR/18_render_orbit_umvp.py" \
                > "$LOG_DIR/${case_name}_umvp.log" 2>&1 )
            if [ $? -eq 0 ]; then echo "   ✅ umvp"; else echo "   ❌ umvp（见 $LOG_DIR/${case_name}_umvp.log）"; FAIL=$((FAIL + 1)); fi
        fi
    fi
done

echo ""
echo "完成：$N 个 case，失败 $FAIL 项"
[ "$FAIL" -eq 0 ] || exit 1
