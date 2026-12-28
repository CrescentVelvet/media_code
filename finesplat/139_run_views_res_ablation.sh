#!/usr/bin/env bash
# 139：PC 端 FP32 对照，拆开输入视角数（4 vs 10）与模型分辨率（640 vs 768）对重建质量的影响。
# 输入：手机一段采集的 504² imgs_01.bin 与归一化 cameras.json；输出：各组合 npz + 110 号 PSNR。
# 导出的 opacity 已含 SH 常数 C0，渲染时须带 --npz-opacity-is-logit，否则再乘一次 C0 会掉到 7 dB。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

B005_CKPT="${B005_CKPT:?❌ 请设置 B005_CKPT}"
IMGS_BIN="${IMGS_BIN:?❌ 请设置 IMGS_BIN（504² imgs_01.bin）}"
CAMERAS="${CAMERAS:?❌ 请设置 CAMERAS（十个相机的 cameras.json）}"
OUT_DIR="${OUT_DIR:?❌ 请设置 OUT_DIR}"
RENDER_RES="${RENDER_RES:-504}"

source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}" || exit 1
conda activate finesplat || exit 1
# gsplat 首次运行需要 JIT 编译；本机 CUDA 工具链装在 conda 环境里，~/.bashrc 的 /usr/local/cuda-12.4 已不存在
export CUDA_HOME="${CUDA_HOME:-$CONDA_PREFIX}"
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include:$CPATH"
# 独立的 JIT 构建目录，避免与其它会话同时编译 gsplat 时互相破坏缓存
export TORCH_EXTENSIONS_DIR="$OUT_DIR/torch_ext"
mkdir -p "$OUT_DIR" || exit 1

echo "🚀 [139] FP32 对照"
echo "  🖼️ 输入: $IMGS_BIN"
echo "  📐 相机: $CAMERAS"
echo "  💾 输出: $OUT_DIR"
python "$SCRIPT_DIR/139_eval_b005_views_res.py" --imgs-bin "$IMGS_BIN" --cameras "$CAMERAS" \
  --ckpt "$B005_CKPT" --out-dir "$OUT_DIR" --res 640 --res 768 --views 0,3,6,9 --views 0,1,2,3,4,5,6,7,8,9 \
  --eval-res "$RENDER_RES" || exit 1

for npz in "$OUT_DIR"/r*_v*.npz; do
  name="$(basename "$npz" .npz)"
  echo "🔍 [139] 渲染 $name"
  python "$SCRIPT_DIR/110_render_ply_ref.py" --scene "$name" --npz "$npz" --imgs-bin "$IMGS_BIN" \
    --res "$RENDER_RES" --views 10 --npz-opacity-is-logit --out "$OUT_DIR/$name" || exit 1
done

python - "$OUT_DIR" <<'EOF' || exit 1
import glob, json, os, sys
import numpy as np
out = sys.argv[1]
fast_idx = {0, 3, 6, 9}
print("\n汇总（504² 整图 PSNR，dB）")
print(f"{'配置':<16}{'输入 4 帧':>10}{'其余 6 帧':>10}{'十帧均值':>10}")
for p in sorted(glob.glob(os.path.join(out, "r*_v*", "psnr.json"))):
    s = np.array(json.load(open(p))["psnr_db"], dtype=np.float64)
    a = np.array([i in fast_idx for i in range(len(s))])
    stem = os.path.basename(os.path.dirname(p))          # r640_v0-3-6-9
    res, view_part = stem[1:].split("_v", 1)
    name = f"{res}² / {view_part.count('-') + 1} 视角"
    print(f"{name:<16}{s[a].mean():>10.2f}{s[~a].mean():>10.2f}{s.mean():>10.2f}")
EOF
echo "🎉 Done."