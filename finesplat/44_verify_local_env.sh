#!/usr/bin/env bash
# 本机环境验收：符号/API 探针 + GPU smoke + 评测器负例回归
set -o pipefail
source /home/velvet/miniconda3/etc/profile.d/conda.sh
conda activate mvp

PY=/home/velvet/miniconda3/envs/mvp/bin/python
MC=/mnt/c/code/media_code

echo "===== [1] 版本与 API 探针 ====="
"$PY" - <<'PYEOF'
import inspect, torch, gsplat
from gsplat import rasterization
print("torch     ", torch.__version__, "| cuda", torch.version.cuda)
print("gsplat    ", gsplat.__version__, "|", gsplat.__file__)
sig = inspect.signature(rasterization).parameters
ok = "sh_degree_opacity" in sig
print("sh_degree_opacity   in rasterization:", ok)
assert ok, "FORK_NOT_ACTIVE: rasterization 缺 sh_degree_opacity"
import sh_cuda
from sh_cuda.mvp_cuda import spherical_harmonics_opacity
print("sh_cuda   ", sh_cuda.__file__)
print("spherical_harmonics_opacity:", spherical_harmonics_opacity)
print("device    ", torch.cuda.get_device_name(0),
      "| capability", torch.cuda.get_device_capability())
print("PROBE_OK")
PYEOF
echo "PROBE_EXIT=$?"

echo ""
echo "===== [2] GPU smoke（render + backward，不只是加载）====="
"$PY" "$MC/canada_h100/27_gsplat_gpu_smoke.py" 2>&1 | tail -15
echo "SMOKE_EXIT=${PIPESTATUS[0]}"

echo ""
echo "===== [3] 评测器负例回归（49 项）====="
cd "$MC/finesplat" || { echo "CD_FAIL"; exit 1; }
"$PY" test_eval_native.py evaluate_stage1_native.py /tmp/ev_native_local 2>&1 | tail -8
echo "REGRESS_EXIT=${PIPESTATUS[0]}"
