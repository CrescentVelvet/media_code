#!/usr/bin/env bash
# instantgs/11_hybrid_hisi.sh — 海思端侧数据 v2 上的三路对比（同一 8/2 划分、同一 704² 白底整图 PSNR）
#
#   B005       部署版 FineSplat（E8-1-A1 50K，768²/p8/gpp16）。10 视角自重建分数直接读既有结果；
#              另跑一次 8 视角重建，得到它自己的留出分数，并为混合路提供初始化点云。
#   igs        InstantGS，COLMAP 稀疏点初始化（05 号转出的场景）。
#   igs10      InstantGS，10 帧全部训练（对齐 B005 的 10 视角自重建口径，无留出）。
#   hyb        B005-8v 的高斯中心写进 points3D.bin 做初始化，其余与 igs 完全相同。
#   hyb_geo    同上初始化，但冻结位置与旋转（lr=0）、关闭加密与剪枝，只学尺度/不透明度/颜色。
#              动机：hyb 在 case2 上训练视角 42 dB、留出 16.6 dB ≈ 纯 InstantGS，先验被优化抹掉了。
#
#   切分：InstantGS 规则 rows[::8] → 第 0、8 帧留出，其余 8 帧训练。B005-8v 只喂这 8 帧。
#   背景：三路统一白底（InstantGS 加 -w；B005 按 alpha 合成白底）。
#   ⚠️ igs/igs10/hyb 的 train_time 不含 COLMAP 与 structure tensor；B005 的耗时不含模型加载。
#
# 用法：
#   bash instantgs/11_hybrid_hisi.sh                       # 全部 34 例
#   CASES="case1 case6" bash instantgs/11_hybrid_hisi.sh  # 指定 case
#   HYB_MAX_POINTS=400000 bash instantgs/11_hybrid_hisi.sh
#   FORCE=1 bash instantgs/11_hybrid_hisi.sh               # 已有 summary 行也重跑
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

HISI_ROOT="${HISI_ROOT:-/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2}"
INSTANTGS_DATA_DIR="${INSTANTGS_DATA_DIR:-$HOME/data/instantgs}"
INSTANTGS_RESULTS_DIR="${INSTANTGS_RESULTS_DIR:-$HOME/output/instantgs_results}"
INSTANTGS_DIR="${INSTANTGS_DIR:-$HOME/repos/InstantGS}"
B005_10V_ROOT="${B005_10V_ROOT:-/mnt/d/dataset/实验结果/E8-1-A1-ABLATION_768_P8_GPP16-50K-重建ply}"
B005_CKPT="${B005_CKPT:-/mnt/d/dataset/测试数据/前馈重建训练结果/E8-1-A1-ABLATION_768_P8_GPP16/stage1_768b_p8g16_step_0050000.pt}"
MC_DIR="$(dirname "$SCRIPT_DIR")"
B005_CONFIG="${B005_CONFIG:-$MC_DIR/finesplat/configs/stage1/exp768_p8_gpp16_b005_eval.yaml}"
REPO_2X="${REPO_2X:-/mnt/c/code/2Xplat}"
IGS_ROOT="$INSTANTGS_DATA_DIR/hisi"          # 05 号转出的 COLMAP 场景
SPLIT_ROOT="$INSTANTGS_DATA_DIR/b005_8v"     # 8 帧 cameras_mvp.json + images 软链
HYB_ROOT="$INSTANTGS_DATA_DIR/hisi_hyb"      # B005 初始化的 InstantGS 场景
OUT_ROOT="${OUT_ROOT:-$INSTANTGS_RESULTS_DIR/hybrid}"
CSV="${CSV:-$OUT_ROOT/hybrid_summary.csv}"
ITERS="${ITERS:-1000}"
HYB_MAX_POINTS="${HYB_MAX_POINTS:-0}"
# hyb_geo：位置/旋转学习率置 0，关闭加密与剪枝（--prune_iterations 后面不跟数字 = 空列表）
HYB_GEO_FLAGS="${HYB_GEO_FLAGS:---position_lr_init 0 --position_lr_final 0 --rotation_lr_init 0 --rotation_lr_final 0 --densify_until_iter 0 --prune_iterations}"
# hyb_it100：100 步的压缩调度，官方 1000 步各节点 ÷10（sh 阶数 / 分辨率 / batch / 加密 / 剪枝）
HYB_SHORT_FLAGS="${HYB_SHORT_FLAGS:---iterations 100 --sh_degree_iterations 15 35 55 --res_downscale_until_iter 40 60 --batch_size_until_iter 80 --densify_until_iter 70 --prune_iterations 50 75 --structure_densification_interval 10 --densification_interval 4 --densify_from_iter 6}"
FORCE="${FORCE:-0}"
TAG_10V="${TAG_10V:-e8a1_50k_v2}"

# 两个 env 严格分开（2026-12-26 实测）：本脚本的主 shell 不激活任何 conda env。
#   fs_py  ：B005 相关步骤，显式给 PATH/CUDA_HOME/CC，与 43 号一致（gsplat JIT 用 gcc-12 + vggt_human 的 CUDA）
#   igs_py ：InstantGS 步骤，在子 shell 里 source _env.sh 激活 instantgs env
# 主 shell 若先激活 instantgs，其 activate 脚本导出的 CFLAGS/CXXFLAGS/NVCC_PREPEND_FLAGS 会把
# finesplat env 里 gsplat 的 JIT 编译引到 instantgs 的 gcc 上而失败。
FS_ENV="${FS_ENV:-$HOME/miniconda3/envs/finesplat}"
CU="${CU:-$HOME/miniconda3/envs/vggt_human}"
GCC="${GCC:-$HOME/miniconda3/envs/flashworld/bin}"
fs_py() {
    PATH="$GCC:$CU/bin:$FS_ENV/bin:/usr/bin:/bin" CUDA_HOME="$CU" \
        CC="$GCC/gcc" CXX="$GCC/g++" "$FS_ENV/bin/python" "$@"
}
igs_py() {
    ( source "$SCRIPT_DIR/_env.sh" && cd "$INSTANTGS_DIR" && exec python -u "$@" )
}

if [ -n "${CASES:-}" ]; then
    CASE_LIST="$CASES"
else
    CASE_LIST=$(cd "$HISI_ROOT" && ls -d case*_nopose_recentered 2>/dev/null \
        | sed 's/_nopose_recentered$//' | sort -V)
fi
N=$(echo "$CASE_LIST" | wc -w)

for f in "$B005_CKPT" "$B005_CONFIG" "$REPO_2X/src"; do
    [ -e "$f" ] || { echo "❌ 缺 $f" >&2; exit 1; }
done
mkdir -p "$SPLIT_ROOT" "$HYB_ROOT" "$OUT_ROOT"
[ -f "$CSV" ] || fs_py "$SCRIPT_DIR/12_hybrid_metrics.py" --header > "$CSV"

echo "=============================================================="
echo " 三路对比：B005 / InstantGS / B005 初始化 + InstantGS"
echo " InstantGS HEAD: $(git -C "$INSTANTGS_DIR" rev-parse --short HEAD) | 迭代 $ITERS"
echo " B005 ckpt    : $(basename "$B005_CKPT")（768² 输入）"
echo " case 数      : $N   划分: 第 0/8 帧留出"
echo " GPU          : $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo " 汇总         : $CSV"
echo "=============================================================="

run_igs() {  # $1=场景 $2=模型目录 $3=--eval 或空 $4=额外参数 $5=迭代数(默认 $ITERS)；之后渲 test（有留出时）与 train
    local scene="$1" md="$2" ev="$3" extra="$4" it="${5:-$ITERS}"
    rm -rf "$md"; mkdir -p "$md"
    # shellcheck disable=SC2086
    # $extra 放最后：hyb_it100 要用它覆盖 --iterations
    igs_py train.py -s "$scene" -m "$md" $ev -w \
        --iterations "$it" -i images --compact_box_mult 0.25 --lambda_dssim 0.65 $extra \
        > "$md/train.log" 2>&1 || { echo "  ❌ 训练失败，见 $md/train.log" >&2; return 1; }
    if [ -n "$ev" ]; then
        igs_py render.py -m "$md" --iteration "$it" -w --skip_metrics \
            > "$md/render_test.log" 2>&1 || { echo "  ❌ test 渲染失败" >&2; return 1; }
    fi
    igs_py render.py -m "$md" --iteration "$it" -w --skip_metrics \
        --render_train --skip_test > "$md/render_train.log" 2>&1 || { echo "  ❌ train 渲染失败" >&2; return 1; }
}

find_scene() {  # 05 号的历史产物目录名不统一（case1 / case1_nopose_recentered 两种都有）
    local c
    for c in "$IGS_ROOT/$1" "$IGS_ROOT/${1}_nopose_recentered"; do
        [ -f "$c/sparse/0/images.bin" ] && { echo "$c"; return 0; }
    done
    return 1
}

IDX=0
for CASE in $CASE_LIST; do
    IDX=$((IDX+1))
    CD="$HISI_ROOT/${CASE}_nopose_recentered"
    OUT="$OUT_ROOT/$CASE"
    echo ""
    echo "──────── [$IDX/$N] $CASE ────────"
    [ -f "$CD/cameras_mvp.json" ] || { echo "  ⚠️ 缺 cameras_mvp.json，跳过"; continue; }
    # COLMAP 注册不全的 case（case5/case6 只注册 2/10）没有可用的 SfM 位姿与稀疏点，InstantGS 跑不了
    if [ -f "$CD/colmap_sfm_results/quality_report.txt" ] && ! grep -qE '注册图像: *10/10' "$CD/colmap_sfm_results/quality_report.txt"; then
        echo "  ⏭ COLMAP 注册不全（$(grep -oE '注册图像: *[0-9]+/[0-9]+' "$CD/colmap_sfm_results/quality_report.txt")），跳过"; continue
    fi
    if ! SCENE=$(find_scene "$CASE"); then
        echo "  📦 首次转换 COLMAP 场景（05 号：OPENCV→PINHOLE 去畸变）"
        igs_py "$SCRIPT_DIR/05_convert_hisi.py" --case_dir "$CD" --out_dir "$IGS_ROOT/${CASE}_nopose_recentered" \
            > "$OUT_ROOT/${CASE}_convert.log" 2>&1 || { echo "  ❌ 转换失败，见 $OUT_ROOT/${CASE}_convert.log"; continue; }
        SCENE=$(find_scene "$CASE") || { echo "  ❌ 转换后仍找不到场景"; continue; }
    fi
    echo "  📁 InstantGS 场景: $SCENE"
    if [ "$FORCE" != "1" ] && grep -q "^$CASE," "$CSV"; then
        echo "  ⏭ 已有结果，跳过（FORCE=1 重跑）"; continue
    fi
    mkdir -p "$OUT"

    # 1) 8 帧切分
    fs_py "$SCRIPT_DIR/10_hybrid_prepare.py" split --case-dir "$CD" --out-dir "$SPLIT_ROOT/$CASE" || continue

    # 2) B005 8 视角重建（finesplat env；72 号原生链路，输入 768²、渲染 704²）
    if [ "$FORCE" = "1" ] || ! ls "$OUT/b005_8v"/b005_8v_*.ply >/dev/null 2>&1; then
        rm -rf "$OUT/b005_8v"
        echo "  ▶ B005 8 视角重建"
        fs_py "$MC_DIR/finesplat/72_rebuild_views.py" \
            --repo "$REPO_2X" --config "$B005_CONFIG" --ckpt "$B005_CKPT" --label b005_8v \
            --scenes-glob "$SPLIT_ROOT/$CASE/cameras_mvp.json" --n-scenes 1 \
            --in-res 768 --tgt-res 704 --num-input 8 --num-target 8 \
            --out "$OUT/b005_8v" --ply > "$OUT/b005_8v.log" 2>&1 || {
            echo "  ❌ B005 推理失败，见 $OUT/b005_8v.log"; tail -5 "$OUT/b005_8v.log" >&2; continue; }
    fi
    grep -E 'self +PSNR' "$OUT/b005_8v.log" | head -1 | sed 's/^/    /'
    PLY=$(ls "$OUT/b005_8v"/b005_8v_*.ply | head -1)

    # 3) B005 留出渲染 + 构造混合路初始化场景
    echo "  ▶ B005 留出渲染 + 混合初始化场景"
    fs_py "$SCRIPT_DIR/10_hybrid_prepare.py" init \
        --case-dir "$CD" --split-dir "$SPLIT_ROOT/$CASE" --ply "$PLY" \
        --igs-scene "$SCENE" --out-scene "$HYB_ROOT/$CASE" --out-dir "$OUT/b005_8v" \
        --repo "$REPO_2X" --config "$B005_CONFIG" --max-points "$HYB_MAX_POINTS" \
        > "$OUT/b005_init.log" 2>&1 || { echo "  ❌ init 失败"; tail -8 "$OUT/b005_init.log" >&2; continue; }
    grep -E '🎯|📐|🔍|✅' "$OUT/b005_init.log" | sed 's/^/    /'

    # 4) InstantGS ×3（instantgs env）
    echo "  ▶ InstantGS（COLMAP 初始化，8/2）";  run_igs "$SCENE" "$OUT/igs" --eval
    echo "  ▶ InstantGS（COLMAP 初始化，10 帧）"; run_igs "$SCENE" "$OUT/igs10" ""
    echo "  ▶ InstantGS（B005 初始化，8/2）";      run_igs "$HYB_ROOT/$CASE" "$OUT/hyb" --eval ""
    echo "  ▶ InstantGS（B005 初始化，冻结几何）"; run_igs "$HYB_ROOT/$CASE" "$OUT/hyb_geo" --eval "$HYB_GEO_FLAGS"
    echo "  ▶ InstantGS（B005 初始化，100 步）";  run_igs "$HYB_ROOT/$CASE" "$OUT/hyb_it100" --eval "$HYB_SHORT_FLAGS" 100

    # 5) 汇总一行
    fs_py "$SCRIPT_DIR/12_hybrid_metrics.py" --out "$OUT" --iters "$ITERS" \
        --b005-10v "$B005_10V_ROOT/${CASE}/metrics_${TAG_10V}.json" | tee "$OUT/row.txt"
    grep -v "^$CASE," "$CSV" > "$CSV.tmp" 2>/dev/null; mv "$CSV.tmp" "$CSV"
    cat "$OUT/row.txt" >> "$CSV"
    tail -1 "$CSV" | sed 's/^/  ✅ /'
done

echo ""
echo "=============================================================="
echo " 汇总（均值；留出列只统计有留出的 case）"
echo "=============================================================="
fs_py - "$CSV" <<'PY'
import csv, sys, statistics as st
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["hyb_holdout2"] not in ("", "nan")]
def mean(k, rs=rows):
    v = [float(r[k]) for r in rs if r.get(k) not in ("", "nan", None)]
    return f"{st.mean(v):.3f}" if v else "nan"
print(f"  case 数            : {len(rows)}")
for k, label in [("b005_self10","B005 10 视角自重建"), ("b005_self8","B005 8 视角自重建"),
                 ("b005_holdout2","B005 留出 2 视角"), ("igs_self10","InstantGS 10 视角自重建"),
                 ("igs_train8","InstantGS 8 训练视角"), ("igs_holdout2","InstantGS 留出 2 视角"),
                 ("hyb_train8","混合 8 训练视角"), ("hyb_holdout2","混合 留出 2 视角"),
                 ("hyb_geo_train8","混合(冻结几何) 训练视角"), ("hyb_geo_holdout2","混合(冻结几何) 留出视角")]:
    print(f"  {label:18s}: {mean(k)}")
for k, label in [("hyb_it100_train8","混合(100 步) 训练视角"), ("hyb_it100_holdout2","混合(100 步) 留出视角")]:
    print(f"  {label:18s}: {mean(k)}")
for a, b in [("hyb_holdout2","igs_holdout2"), ("hyb_holdout2","b005_holdout2"),
             ("hyb_geo_holdout2","b005_holdout2"), ("hyb_geo_holdout2","igs_holdout2"),
             ("hyb_it100_holdout2","b005_holdout2"), ("hyb_it100_holdout2","igs_holdout2")]:
    d = [float(r[a]) - float(r[b]) for r in rows if r[a] not in ("", "nan") and r[b] not in ("", "nan")]
    if d: print(f"  {a} − {b}: mean {st.mean(d):+.3f}  胜 {sum(x>0 for x in d)}/{len(d)}")
PY
echo "CSV: $CSV"
