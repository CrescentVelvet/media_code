#!/usr/bin/env bash
# server_precheck.sh —— 评测闭环重跑前的服务器现状核验（只读，不改任何东西）
set -u
echo "== git =="
cd /data/00950754/code/media_code && git log --oneline -1

echo "== EMA fix deployed? =="
for f in /data/00950754/repos/MVP/train_stage3.py /data/00950754/repos/2Xplat/src/commands/train.py; do
    n=$(grep -c "keep EMA restored" "$f" 2>/dev/null || true)
    echo "$f : $n"
done

echo "== repro markers =="
grep -c "stage1-repro" /data/00950754/repos/MVP/src/utils/training_utils.py 2>/dev/null || echo "MVP training_utils: 0"
grep -c "\[stage1c\]" /data/00950754/repos/2Xplat/src/utils/training_utils.py 2>/dev/null || echo "2Xplat training_utils: 0"

echo "== finesplat env gsplat =="
/data/00950754/envs/finesplat/bin/python - <<'PYEOF'
try:
    import gsplat, os
    print("gsplat", gsplat.__version__, "from", os.path.dirname(gsplat.__file__))
    from gsplat.cuda._backend import _C
    for s in ("fully_fused_projection_fwd", "fully_fused_projection_bwd", "rasterize_to_pixels_fwd"):
        print("symbol", s, hasattr(_C, s))
except Exception as e:
    print("GSPLAT_IMPORT_FAIL:", e)
PYEOF

echo "== eval assets =="
ls -la /data/00950754/output/stage1_eval/ 2>/dev/null | head -10
echo "-- ours ckpt --"
ls -la /data/00950754/output/stage1_8card/ckpt_1c/*.pt 2>/dev/null | tail -3
echo "-- official ckpt --"
ls -la /data/00950754/repos/FineSplat/pretrained_weights/train/stage1_224res.pt 2>/dev/null || echo MISSING
echo "-- data root scenes --"
ls /data/sata/00950754/dl3dv/dl3dv_480_fs/test 2>/dev/null | wc -l

echo "== gpu (login node may fail, ok) =="
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null | head -8 || echo "no NVML on login"
echo PRECHECK_DONE
