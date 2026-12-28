#!/usr/bin/env bash
# 20 号：E6-5-1 双前向几何/颜色交叉组合评测（DL3DV 24 + Hypersim 12，蓝区 H100 单卡）。
#
# 数据窗口与权重来源：--paired-b4 = B4 的 paired.json（E8_50K / A1 / B4_val / B4_last），
# --paired-b3 = B3 的 paired.json（A2）。140 号自动从 paired-b4 加 B4_8K(=B4_val) 与 B4_12K(=B4_last)
# 两个单模型参照行；窗口与 B3 逐行校验；同源回放与历史指标对拍（容差 PSNR 1e-3 / geom 1e-5）。
#
# 用法（本机）：
#   bash dubai_h100/20_e6_5_1_eval.sh                 # 提交（登录节点快照 + sbatch 单卡作业）
#   E6_5_1_DOMAINS=dl3dv bash dubai_h100/20_e6_5_1_eval.sh    # 只跑一个域
#   E6_5_1_PLY_SCENES=2 E6_5_1_PLY_COMBOS="E8/E8,A1/E8,ref:B4_12K" ...
# 输出：$E6_2_BASE/e6_5_1_dual_forward_<时间戳>/（per_scene、acceptance、figures、ply、summary.*、run.log）
# 完成标记：日志末行 E6_5_1_DUAL_FORWARD_DONE
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ "${1:-}" = worker ]; then
    cd "$E651_OUT" || exit 1
    echo "🚀 E6-5-1 job=$SLURM_JOB_ID $(date -Is) 版本=$(cat snapshot/version 2>/dev/null || echo na)"
    export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TORCH_CUDA_ARCH_LIST=9.0 CUBLAS_WORKSPACE_CONFIG=:4096:8
    export E65_GIT_COMMIT="$(cat snapshot/version 2>/dev/null || echo na)"
    exec "$E6_2_PY" "$E651_OUT/snapshot/140_eval_dual_forward.py" \
        --repo "$E651_REPO_2X" \
        --cfg "$E651_OUT/snapshot/config.yaml" \
        --paired-b4 "$E651_PAIRED_B4" \
        --paired-b3 "$E651_PAIRED_B3" \
        --domains "$E651_DOMAINS" \
        --in-res "${E6_2_RES:-768}" \
        --out "$E651_OUT" \
        --ply-scenes "$E651_PLY_SCENES" \
        --ply-combos "$E651_PLY_COMBOS" \
        --git-commit "$E65_GIT_COMMIT" \
        --cmd "dubai_h100/20_e6_5_1_eval.sh job=$SLURM_JOB_ID"
fi

REPO_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/_env.sh" || exit 1
FS="$REPO_DIR/finesplat"

export E651_REPO_2X="$E6_2_REPO_2X"
export E651_PAIRED_B4="${E651_PAIRED_B4:-$E6_2_BASE/formal_B4_color_20261228_022640/paired.json}"
export E651_PAIRED_B3="${E651_PAIRED_B3:-$E6_2_BASE/formal_B3_color_20261227_175203/paired.json}"
export E651_DOMAINS="${E6_5_1_DOMAINS:-dl3dv,hypersim}"
export E651_PLY_SCENES="${E6_5_1_PLY_SCENES:-2}"
export E651_PLY_COMBOS="${E6_5_1_PLY_COMBOS:-E8/E8,A1/E8,ref:B4_12K}"
export E651_OUT="${E6_5_1_OUT:-$E6_2_BASE/e6_5_1_dual_forward_$(date +%Y%m%d_%H%M%S)}"

[ -x "$E6_2_PY" ] || die "缺评测环境 $E6_2_PY（见 dubai_h100/README.md）"
for f in "$E651_PAIRED_B4" "$E651_PAIRED_B3" "$E6_2_CFG_SRC" "$E6_2_REPO_2X"; do
    [ -e "$f" ] || die "缺 $f"
done
for f in 140_eval_dual_forward.py 70_eval_abc_dl3dv.py 90_eval_depth_geometry.py \
         91_eval_depth_consistency.py 71_export_abc_ply.py 11_known_camera_two_expert.py \
         12_register_known_camera_model.py 12d_register_depth_supervision_model.py; do
    [ -s "$FS/$f" ] || die "缺 $FS/$f"
done
[ "${E651_OUT:0:1}" = / ] || die "输出目录须为共享盘绝对路径"
mkdir "$E651_OUT" || die "请使用新的输出目录（$E651_OUT 已存在？）"

snap="$E651_OUT/snapshot"
snapshot_scripts "$snap" "$SCRIPT_DIR/20_e6_5_1_eval.sh" || die "快照失败"
cp "$FS"/{140_eval_dual_forward,70_eval_abc_dl3dv,90_eval_depth_geometry,91_eval_depth_consistency,71_export_abc_ply,11_known_camera_two_expert,12_register_known_camera_model,12d_register_depth_supervision_model}.py "$snap/" \
    || die "Python 快照失败"
cp "$E6_2_CFG_SRC" "$snap/config.yaml" || die "配置快照失败"
ver=$(git -C "$REPO_DIR" rev-parse HEAD) || die "版本读取失败"
if [ -n "$(git -C "$REPO_DIR" status --porcelain 2>/dev/null)" ]; then
    ver="${ver}-dirty"
fi
echo "$ver" > "$snap/version" || die "版本写入失败"

# 权重与 paired 预检（140 也会再查，此处避免占卡到启动才失败）
"$E6_2_PY" - "$E651_PAIRED_B4" "$E651_PAIRED_B3" <<'PY' || die "paired/权重预检失败"
import json, os, sys
b4 = json.load(open(sys.argv[1])); b3 = json.load(open(sys.argv[2]))
need = [("B4 paired", b4, k) for k in ("E8_50K", "A1", "B4_val", "B4_last")] + \
       [("B3 paired", b3, k) for k in ("A2",)]
for tag, d, k in need:
    if k not in d:
        raise SystemExit(f"❌ {tag} 缺 {k}")
    p = d[k]["path"]
    if not os.path.isfile(p):
        raise SystemExit(f"❌ {tag} {k} 权重不存在: {p}")
for tag, d in (("B4", b4), ("B3", b3)):
    for dom in ("DL3DV", "Hypersim"):
        n = len(d["E8_50K"][dom]["rows"])
        print(f"  {tag} {dom}: {n} 行")
print("✅ paired/权重预检通过")
PY

echo "🚀 E6-5-1 双前向评测提交"
echo "  paired-b4: $E651_PAIRED_B4"
echo "  paired-b3: $E651_PAIRED_B3"
echo "  domains  : $E651_DOMAINS"
echo "  ply      : scenes=$E651_PLY_SCENES combos=$E651_PLY_COMBOS"
echo "  输出     : $E651_OUT"

job=$(sbatch --parsable --job-name="e6_5_1_eval" --partition="$SLURM_PARTITION" \
    --nodes=1 --ntasks=1 --cpus-per-task=8 --gres=gpu:h100:1 \
    --mem=80G --time=04:00:00 --export=ALL \
    --output="$E651_OUT/eval_%j.log" "$snap/20_e6_5_1_eval.sh" worker) || die "提交失败"
job="${job%%;*}"
echo "✅ 评测作业 $job"
echo "   日志: $E651_OUT/eval_${job}.log"
echo "   完成标记: E6_5_1_DUAL_FORWARD_DONE"
