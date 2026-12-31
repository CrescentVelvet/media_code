#!/usr/bin/env bash
# 30 号：E6-2-A6 七源 10 context + 5 novel 联合精修入口。
#
# 模式：parity / calib / chamfer / preflight(200) / short(0->5K) / recover4k(4K->5K) / resume(5K->20K)
# 正式训练只有一条 20K 曲线：先 A6_MODE=short 停 5K，评测通过后用
# A6_MODE=resume 从同一 ckpt 目录续到 20K。formal 直接 20K 已禁用。
# 起点 A6_INIT 必须显式给（A5 30K/40K/50K/60K 中选定 EMA 的 .pt），不写死 60K。
# A6_AVAILABLE_DATA=1 在首次建清单时选用已批准的合格场景口径。复用清单时以其摘要绑定的口径为准。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ckpt_name() { printf "ckpt_%016d.pt" "$1"; }

check_a6_inputs() {
    "$E6_2_PY" - "$SNAP" "$A6_MANIFEST" "$A6_DATA_LIST" <<'PY' || return 1
import importlib, json, sys
from pathlib import Path
snap, manifest, rows = map(Path, sys.argv[1:])
sys.path.insert(0, str(snap))
importlib.import_module("157_prepare_a6_data").verify(
    json.loads(manifest.read_text()), rows.read_text().splitlines())
PY
    "$E6_2_PY" "$SNAP/160_eval_a6.py" --manifest "$A6_MANIFEST" --hs-mask-index "$SNAP/hs_masks.json" \
        --out "$A6_OUT/hs_audit" --audit-region-masks
}

if [ "${1:-}" = worker ]; then
    : "${A6_OUT:?缺 A6_OUT}" "${A6_OUT_MODE:?缺 A6_OUT_MODE}" "${A6_SRC_REPO:?缺 A6_SRC_REPO}" \
      "${A6_INIT:?缺 A6_INIT}" "${E6_2_PY:?缺 E6_2_PY}" "${A6_MANIFEST:?缺 A6_MANIFEST}" \
      "${A6_DATA_LIST:?缺 A6_DATA_LIST}" "${A6_CKPT_DIR:?缺 A6_CKPT_DIR}" \
      "${A6_STOP_STEPS:?缺 A6_STOP_STEPS}" "${A6_BATCH_PER_GPU:?缺 A6_BATCH_PER_GPU}" \
      "${A6_NPROC_JOB:?缺 A6_NPROC_JOB}" "${A6_INPUT_W:?缺 A6_INPUT_W}" \
      "${A6_TARGET_DEPTH_W:?缺 A6_TARGET_DEPTH_W}" "${A6_COVERAGE_W:?缺 A6_COVERAGE_W}" \
      "${A6_CHAMFER_W:?缺 A6_CHAMFER_W}"
    cd "$A6_OUT" || exit 1
    export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 TORCH_CUDA_ARCH_LIST=9.0 CUBLAS_WORKSPACE_CONFIG=:4096:8
    SNAP="$A6_OUT/snapshot"
    REPO="$A6_OUT/repo_2x"
    echo "🚀 E6-2-A6 worker job=${SLURM_JOB_ID:-local} mode=$A6_OUT_MODE steps=$A6_STOP_STEPS $(date -Is)"
    if [ ! -f "$REPO/src/model/model.py" ]; then
        "$E6_2_PY" "$SNAP/158_patch_a6_repo.py" --prepare-copy "$A6_SRC_REPO" "$REPO" --require-vgg || { echo "❌ 隔离副本创建/VGG 校验失败: $A6_SRC_REPO -> $REPO"; exit 1; }
    fi
    [ -f "$REPO/.a6-isolated" ] || { echo "❌ 运行仓缺 .a6-isolated 标记（拒绝给已有目录补标）: $REPO"; exit 1; }
    if [ "${A6_WORKER_STOP_AFTER:-}" = copy ]; then echo "⏸️ [A6] worker stop-after=copy"; exit 0; fi
    "$E6_2_PY" "$SNAP/158_patch_a6_repo.py" --repo "$REPO" || { echo "❌ 158 隔离补丁失败"; exit 1; }
    if [ "${A6_WORKER_STOP_AFTER:-}" = patch ]; then echo "⏸️ [A6] worker stop-after=patch"; exit 0; fi
    API_KEYS_PATH="$REPO/src/configs/api_keys.yaml"
    if [ ! -f "$API_KEYS_PATH" ]; then
        mkdir -p "$(dirname "$API_KEYS_PATH")" && printf "wandb: offline-placeholder\n" > "$API_KEYS_PATH" || { echo "❌ api_keys 占位失败: $API_KEYS_PATH"; exit 1; }
    fi
    export HISI_B200_EXP448_REPO="$REPO" HISI_B200_ENTRY=a6
    export WANDB_MODE=offline WANDB_SILENT=true
    mkdir -p "$A6_CKPT_DIR" || exit 1
    RESUME=0
    [ "$A6_OUT_MODE" = resume ] && RESUME=1
    if [ "$A6_OUT_MODE" = recover4k ]; then
        [ "$A6_STOP_STEPS" = 5000 ] && [ "$A6_NPROC_JOB" = 8 ] && [ "$A6_BATCH_PER_GPU" = 1 ] || exit 1
        RESUME=1
    fi
    ATTEMPT="$A6_OUT"
    if [[ "$A6_OUT_MODE" = short || "$A6_OUT_MODE" = recover4k ]] && [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]; then
        # Slurm reuses the original short command. Only atomic, intermediate
        # checkpoints can resume here. 13b and a6_runtime still verify the run.
        [ "$A6_STOP_STEPS" = 5000 ] || exit 1
        for path in "$A6_CKPT_DIR"/*.pt; do
            [ -e "$path" ] || continue
            case "${path##*/}" in
                "$(ckpt_name 2000)"|"$(ckpt_name 4000)")
                    [ -s "$path" ] || { echo "❌ 空断点 $path"; exit 1; }
                    RESUME=1 ;;
                *) echo "❌ short 重排只允许 2K / 4K 中间断点，请核查 $path"; exit 1 ;;
            esac
        done
        ATTEMPT="$A6_OUT/recovery_${SLURM_JOB_ID:-local}_$SLURM_RESTART_COUNT"
        mkdir -p "$ATTEMPT" || exit 1
        if [ -f "$A6_OUT/a6_samples_rank0.jsonl" ]; then
            wc -l "$A6_OUT"/a6_samples_rank*.jsonl > "$ATTEMPT/previous_rows.txt" || exit 1
        fi
    fi
    FINAL_YAML="$ATTEMPT/a6_run.yaml"
    A6_ARGS=(--src "$SNAP/a6_base.yaml" --dst "$FINAL_YAML"
             --data-list "$A6_DATA_LIST" --init-ckpt "$A6_INIT" --ckpt-dir "$A6_CKPT_DIR"
             --api-keys "$API_KEYS_PATH" --stop-steps "$A6_STOP_STEPS"
             --ckpt-every 2000 --batch "$A6_BATCH_PER_GPU" --resume "$RESUME"
             --lr 1.5e-6 --warmup 500 --train-steps 20000
             --class-name src.commands.exp448_entry.A6TwoExpert
             --expect-opacity-bias -2.0 --expect-scale-bias -6.9
             --a6-manifest "$A6_MANIFEST" --a6-init-ckpt "$A6_INIT"
             --a6-code-dir "$SNAP"
             --a6-register "$SNAP/156_register_a6_model.py" --repo "$REPO" --verify-init-model
             --a6-input-distance-w "$A6_INPUT_W" --a6-target-depth-w "$A6_TARGET_DEPTH_W"
             --a6-coverage-w "$A6_COVERAGE_W" --a6-chamfer-w "$A6_CHAMFER_W" --skip-01g)
    case "$A6_OUT_MODE" in
      preflight|short|recover4k|resume) A6_ARGS+=(--a6-require-calibration) ;;
    esac
    if [ -n "${A6_CALIB_FILE:-}" ]; then
        A6_ARGS+=(--a6-calibration-file "$A6_CALIB_FILE")
    fi
    (cd "$REPO" && "$E6_2_PY" "$SNAP/13b_build_run_yaml.py" "${A6_ARGS[@]}") || { echo "❌ 13b yaml 生成/校验失败"; exit 1; }
    if [ "${A6_WORKER_STOP_AFTER:-}" = yaml ]; then echo "⏸️ [A6] worker stop-after=yaml"; exit 0; fi
    check_a6_inputs || { echo "❌ A6 worker 数据或墙地门禁失败"; exit 1; }
    if [ "$A6_OUT_MODE" = recover4k ]; then
        CUDA_VISIBLE_DEVICES="" "$E6_2_PY" "$A6_OUT/169_prepare_a6_recovery.py" \
            --out "$A6_OUT" --verify-yaml "$FINAL_YAML" || exit 1
        [ "${A6_RECOVERY_CHECK_ONLY:-0}" = 1 ] && exit 0
    fi

    if [ "$A6_OUT_MODE" = calib ]; then
        echo "🧪 [A6] 固定 32 窗梯度标定 (step=3000, 4/6/4/4/3/6/5)"
        CUDA_VISIBLE_DEVICES=0 "$E6_2_PY" "$SNAP/161_calibrate_a6.py" \
            --repo "$REPO" --cfg "$FINAL_YAML" --init "$A6_INIT" --manifest "$A6_MANIFEST" \
            --out "$A6_OUT/a6_calibration.json" --batches 32 || { echo "❌ 标定失败或门禁阻断，见 a6_calibration.json"; exit 1; }
        date -Is > "$A6_OUT/A6_CALIB_DONE"
        echo "🎉 E6-2-A6 calib 完成 $(date -Is)"
        exit 0
    fi
    if [ "$A6_OUT_MODE" = parity ] || [ "$A6_OUT_MODE" = chamfer ]; then
        echo "🧪 [A6] GPU preflight mode=$A6_OUT_MODE"
        (cd "$REPO" && "$E6_2_PY" "$SNAP/159_check_a6.py" --suite gpu-preflight \
            --repo "$REPO" --cfg "$FINAL_YAML" --init "$A6_INIT" --manifest "$A6_MANIFEST" \
            --mode "$A6_OUT_MODE" --out "$A6_OUT/preflight.json" --cuda-gsplat) || exit 1
        date -Is > "$A6_OUT/A6_PREFLIGHT_DONE"
        echo "🎉 E6-2-A6 preflight 完成 $(date -Is)"
        exit 0
    fi
    if [ "$A6_OUT_MODE" = preflight ]; then
        echo "🧪 [A6] 200 步前先跑 GPU 0 步对拍 + 3K 双向梯度预检"
        (cd "$REPO" && "$E6_2_PY" "$SNAP/159_check_a6.py" --suite gpu-preflight \
            --repo "$REPO" --cfg "$FINAL_YAML" --init "$A6_INIT" --manifest "$A6_MANIFEST" \
            --mode all --out "$A6_OUT/preflight_math.json" --cuda-gsplat) || exit 1
    fi
    LOG="$ATTEMPT/train.log"
    echo "🏋️ [A6] torchrun mode=$A6_OUT_MODE stop=$A6_STOP_STEPS nproc=$A6_NPROC_JOB resume=$RESUME $(date -Is)"
    "$E6_2_PY" -m torch.distributed.run --standalone --nproc_per_node="$A6_NPROC_JOB" \
        "$SNAP/13_exp448_train.py" --repo "$REPO" --config "$FINAL_YAML" > "$LOG" 2>&1
    rc=$?
    echo "train rc=$rc $(date -Is)"
    [ "$rc" -eq 0 ] || { tail -100 "$LOG"; exit "$rc"; }
    case "$A6_OUT_MODE" in
      preflight) want="$(ckpt_name 200)" ;;
      short|recover4k) want="$(ckpt_name 5000)" ;;
      resume)    want="$(ckpt_name 20000)" ;;
      *)         want="" ;;
    esac
    if [ -n "$want" ]; then
        [ -f "$A6_CKPT_DIR/$want" ] || { echo "❌ 训练退出 0 但缺终点 ckpt: $A6_CKPT_DIR/$want"; exit 1; }
    fi
    if [ "$A6_OUT_MODE" = resume ]; then
        for s in 5000 15000 20000; do
            f="$(ckpt_name "$s")"
            [ -f "$A6_CKPT_DIR/$f" ] || { echo "❌ 缺检查点 $A6_CKPT_DIR/$f（5K/15K/20K 必须显式保存）"; exit 1; }
        done
    fi
    date -Is > "$A6_OUT/A6_DONE"
    echo "🎉 E6-2-A6 完成 mode=$A6_OUT_MODE step=$A6_STOP_STEPS $(date -Is)"
    exit 0
fi

REPO_DIR="$(dirname "$SCRIPT_DIR")"
source "$SCRIPT_DIR/_env.sh" || exit 1
FS="$REPO_DIR/finesplat"
export A6_MODE="${A6_MODE:-${1:-preflight}}"
case "$A6_MODE" in
  parity|calib|chamfer) A6_STOP_STEPS=1; A6_NPROC_JOB=1; A6_BATCH_PER_GPU=1; JOB_TIME="${A6_TIME:-00:30:00}" ;;
  preflight) A6_STOP_STEPS=200; A6_NPROC_JOB=8; A6_BATCH_PER_GPU=1; JOB_TIME="${A6_TIME:-04:00:00}" ;;
  short|recover4k) A6_STOP_STEPS=5000; A6_NPROC_JOB=8; A6_BATCH_PER_GPU=1; JOB_TIME="${A6_TIME:-08:00:00}" ;;
  resume) A6_STOP_STEPS=20000; A6_NPROC_JOB=8; A6_BATCH_PER_GPU=1; JOB_TIME="${A6_TIME:-36:00:00}" ;;
  formal) die "formal 已禁用：请用 A6_MODE=short 先跑到 5K，评测后用 A6_MODE=resume 续到 20K（同一 20K 周期）" ;;
  *) die "A6_MODE 只能是 parity / calib / chamfer / preflight / short / recover4k / resume" ;;
esac
if [ "$A6_MODE" = recover4k ]; then
    [ "${A6_RECOVER_FROM:0:1}" = / ] || die "A6_RECOVER_FROM 须为原 short 绝对路径"
    [ -z "${A6_CKPT_DIR:-}" ] || die "recover4k 必须使用新目录的独立 4K 副本"
    [ -z "${A6_WORKER_STOP_AFTER:-}" ] || die "recover4k 不接受提前跳出 worker"
    export A6_SRC_REPO="$A6_RECOVER_FROM/repo_2x"
    export A6_MANIFEST="$A6_RECOVER_FROM/snapshot/a6_manifest.json"
    export A6_DATA_LIST="$A6_RECOVER_FROM/snapshot/a6_train_list.txt"
    export A6_CALIB_FILE="$A6_RECOVER_FROM/snapshot/a6_calibration.json"
    export A6_HS_MASK_INDEX="$A6_RECOVER_FROM/snapshot/hs_masks.json"
fi
[ -n "${A6_INIT:-}" ] || die "必须显式设置 A6_INIT（选定 A5 EMA .pt，支持 30K/40K/50K/60K，不写死 60K）"
[ -f "$A6_INIT" ] || die "缺 A6 起点 EMA: $A6_INIT"
[ -x "$E6_2_PY" ] || die "缺训练环境: $E6_2_PY"
export A6_SRC_REPO="${A6_SRC_REPO:-$E6_2_REPO_2X}"
[ -d "$A6_SRC_REPO" ] || die "缺 2Xplat 源仓: $A6_SRC_REPO"
export A6_INIT A6_OUT_MODE="$A6_MODE" A6_STOP_STEPS A6_NPROC_JOB A6_BATCH_PER_GPU
export A6_AUDIT_FRAMES="${A6_AUDIT_FRAMES:-3}"
export A6_INPUT_W="${A6_INPUT_W:-1000.0}"
export A6_TARGET_DEPTH_W="${A6_TARGET_DEPTH_W:-358.85989}"
export A6_COVERAGE_W="${A6_COVERAGE_W:-0.83713135}"
export A6_CHAMFER_W="${A6_CHAMFER_W:-177.83908}"
export A6_CALIB_FILE="${A6_CALIB_FILE:-}"
case "$A6_MODE" in
  preflight|short|recover4k|resume)
    [ -f "$A6_CALIB_FILE" ] || die "$A6_MODE 必须给 A6_CALIB_FILE（已锁定标定；先跑 A6_MODE=calib）"
    _LOCKED="$("$E6_2_PY" - "$A6_CALIB_FILE" <<'PY'
import json, sys
x = json.load(open(sys.argv[1], encoding="utf-8"))
if x.get("format") != "E6-2-A6-calibration-v3" or x.get("status") != "ok":
    raise SystemExit("calibration not ok: %r %r" % (x.get("format"), x.get("status")))
w = x.get("locked_weights") or {}
v = [w.get("input_distance"), w.get("target_depth"), w.get("target_coverage"), w.get("chamfer")]
if not all(isinstance(z, (int, float)) and z > 0 for z in v):
    raise SystemExit("bad locked_weights: %r" % (v,))
print(" ".join(repr(float(z)) for z in v))
PY
)" || die "A6_CALIB_FILE 校验失败（需 E6-2-A6-calibration-v3 且 status=ok）: $A6_CALIB_FILE"
    read -r A6_INPUT_W A6_TARGET_DEPTH_W A6_COVERAGE_W A6_CHAMFER_W <<< "$_LOCKED"
    export A6_INPUT_W A6_TARGET_DEPTH_W A6_COVERAGE_W A6_CHAMFER_W
    echo "🎯 [A6] 使用标定 locked_weights: input=$A6_INPUT_W depth=$A6_TARGET_DEPTH_W coverage=$A6_COVERAGE_W chamfer=$A6_CHAMFER_W"
    ;;
esac

A6_OUT="${A6_OUT:-$E6_2_BASE/e6_2_a6_${A6_MODE}_$(date +%Y%m%d_%H%M%S)}"
[ "${A6_OUT:0:1}" = "/" ] || die "A6_OUT 须为绝对路径: $A6_OUT"
mkdir "$A6_OUT" || die "输出目录已存在: $A6_OUT"
export A6_OUT
SNAP="$A6_OUT/snapshot"
snapshot_scripts "$SNAP" "$SCRIPT_DIR/30_e6_2_a6.sh" || die "脚本快照失败"
SNAP_PY=(156_register_a6_model 157_prepare_a6_data 158_patch_a6_repo 159_check_a6 160_eval_a6
         161_calibrate_a6 162_prepare_a6_hs_masks 159b_check_a6_data_eval 159c_check_a6_integrity
         23_prepare_dl3dv a6_data a6_step_sampler a6_runtime
         13_exp448_train 13b_build_run_yaml 11_known_camera_two_expert 12_register_known_camera_model
         12b_register_cascade_model 12c_register_alpha_bg_model 12d_register_depth_supervision_model
         143_a4_geometry_core 144_train_a4 145_eval_a4 146_prepare_a4_data 23j_prepare_wildrgbd 23g_prepare_blendedmvs
         147_register_a5_model 140_eval_dual_forward 70_eval_abc_dl3dv 71_export_abc_ply
         90_eval_depth_geometry 91_eval_depth_consistency 01g_check_exp448_2xplat_config)
if [ "$A6_MODE" = recover4k ]; then
    "$E6_2_PY" "$FS/169_prepare_a6_recovery.py" --stage-from "$A6_RECOVER_FROM" --out "$A6_OUT" || die "原 4K 恢复快照校验失败"
    cp "$FS/169_prepare_a6_recovery.py" "$A6_OUT/" || die "恢复检查快照失败"
    A6_CKPT_DIR="$A6_OUT/ckpt_short"
else
    for f in "${SNAP_PY[@]}"; do
        [ -s "$FS/$f.py" ] || die "缺 $FS/$f.py"
        cp "$FS/$f.py" "$SNAP/" || die "Python 快照失败: $f.py"
    done
    cp "$FS/configs/stage1/exp768_p8_gpp16_e6_2_a6.yaml" "$SNAP/a6_base.yaml" || die "配置快照失败"
fi

if [ -n "${A6_MANIFEST:-}" ] || [ -n "${A6_DATA_LIST:-}" ]; then
    [ -s "$A6_MANIFEST" ] && [ -s "$A6_DATA_LIST" ] || die "必须同时提供有效的 manifest 和训练列表"
    echo "⏭️  [A6] 使用显式 A6_MANIFEST / A6_DATA_LIST，跳过 157"
    cp "$A6_MANIFEST" "$SNAP/a6_manifest.json" || die "manifest 快照失败"
    cp "$A6_DATA_LIST" "$SNAP/a6_train_list.txt" || die "清单快照失败"
    export A6_MANIFEST="$SNAP/a6_manifest.json" A6_DATA_LIST="$SNAP/a6_train_list.txt"
else
    A6_A4_MANIFEST="${A6_A4_MANIFEST:-$E6_2_BASE/a4_data/a4_manifest.json}"
    A6_A2_LIST="${A6_A2_LIST:-$E6_2_BASE/lists/train_mix_e6_2A.txt}"
    A6_WILD_RAW_ROOT="${A6_WILD_RAW_ROOT:-$SHARE_ROOT/datasets/wildrgbd/data}"
    A6_SCAN_ROOT="${A6_SCAN_ROOT:-$SHARE_ROOT/datasets/scannetpp_fs}"
    for f in "$A6_A4_MANIFEST" "$A6_A2_LIST"; do [ -f "$f" ] || die "缺数据清单: $f"; done
    [ -d "$A6_WILD_RAW_ROOT" ] || die "缺 WildRGB-D 原始目录: $A6_WILD_RAW_ROOT"
    [ -d "$A6_SCAN_ROOT" ] || die "缺 ScanNet++ 转换目录: $A6_SCAN_ROOT"
    echo "🔍 [A6] 七源数据审计与独立 manifest (157)"
    DATA_ARGS=()
    case "${A6_AVAILABLE_DATA:-0}" in
        1) DATA_ARGS+=(--available-data) ;;
        0) ;;
        *) die "A6_AVAILABLE_DATA 只能为 0 或 1" ;;
    esac
    "$E6_2_PY" "$SNAP/157_prepare_a6_data.py" \
        "${DATA_ARGS[@]}" \
        --a4-manifest "$A6_A4_MANIFEST" --a2-list "$A6_A2_LIST" \
        --wild-raw-root "$A6_WILD_RAW_ROOT" --scan-root "$A6_SCAN_ROOT" \
        --dl-zip-root "${A6_DL_ZIP_ROOT:-$SHARE_ROOT/dl3dv/DL3DV-ALL-2K}" --loader-repo "$A6_SRC_REPO" \
        --out-dir "$A6_OUT/data" --audit-frames "$A6_AUDIT_FRAMES" || die "A6 数据审计失败（禁止缺源回退）"
    cp "$A6_OUT/data/a6_manifest.json" "$SNAP/a6_manifest.json" || die "manifest 快照失败"
    cp "$A6_OUT/data/lists/train_a6.txt" "$SNAP/a6_train_list.txt" || die "清单快照失败"
    export A6_MANIFEST="$SNAP/a6_manifest.json" A6_DATA_LIST="$SNAP/a6_train_list.txt"
fi
echo "🎯 [A6] manifest=$A6_MANIFEST rows=$(wc -l < "$A6_DATA_LIST")"
[ -s "$A6_HS_MASK_INDEX" ] || die "缺 A6_HS_MASK_INDEX（162 生成的固定 75 例索引）"
cp "$A6_HS_MASK_INDEX" "$SNAP/hs_masks.json" || die "墙地索引快照失败"
check_a6_inputs || die "A6 清单或 HS 固定 75 例有效分母审计失败"

if [ -n "$A6_CALIB_FILE" ]; then
    [ -f "$A6_CALIB_FILE" ] || die "A6_CALIB_FILE 不存在: $A6_CALIB_FILE"
    cp "$A6_CALIB_FILE" "$SNAP/a6_calibration.json" || die "标定文件快照失败"
    export A6_CALIB_FILE="$SNAP/a6_calibration.json"
fi
if [ "$A6_MODE" = resume ]; then
    [ -n "${A6_CKPT_DIR:-}" ] || die "resume 必须显式给 A6_CKPT_DIR（short 用的同一目录）"
    [ -n "$(find "$A6_CKPT_DIR" -maxdepth 1 -name 'ckpt_*.pt' -print -quit 2>/dev/null)" ] || die "resume 缺 checkpoint: $A6_CKPT_DIR"
    _ck5="$(ckpt_name 5000)"
    [ -f "$A6_CKPT_DIR/$_ck5" ] || die "resume 缺 5K checkpoint: $A6_CKPT_DIR/$_ck5"
fi
A6_CKPT_DIR="${A6_CKPT_DIR:-$A6_OUT/ckpt_${A6_MODE}}"
[ "${A6_CKPT_DIR:0:1}" = "/" ] || die "A6_CKPT_DIR 须为绝对路径"
export A6_CKPT_DIR
if [ "$A6_MODE" = short ] || [ "$A6_MODE" = preflight ]; then
    [ -z "$(find "$A6_CKPT_DIR" -maxdepth 1 -name '*.pt' -print -quit 2>/dev/null)" ] || die "首次启动但 $A6_CKPT_DIR 已有 .pt；续训请用 A6_MODE=resume"
fi

if [ "${A6_RECOVERY_CHECK_ONLY:-0}" = 1 ]; then
    [ "$A6_MODE" = recover4k ] || die "A6_RECOVERY_CHECK_ONLY 仅允许 recover4k"
    export A6_RECOVERY_CHECK_ONLY CUDA_VISIBLE_DEVICES=""
    exec bash "$SNAP/30_e6_2_a6.sh" worker
fi
echo "🚀 [A6] 提交 mode=$A6_MODE steps=$A6_STOP_STEPS nproc=$A6_NPROC_JOB init=$A6_INIT data=$A6_DATA_LIST"
job=$(sbatch --parsable --job-name="e6_2_a6_${A6_MODE}" --partition="$SLURM_PARTITION" \
    --nodes=1 --ntasks-per-node="$A6_NPROC_JOB" --cpus-per-task=12 \
    --gres="gpu:h100:$A6_NPROC_JOB" --mem="$((A6_NPROC_JOB * ${A6_MEM_PER_GPU:-70}))G" \
    --time="$JOB_TIME" --requeue --open-mode=append --export=ALL \
    --output="$A6_OUT/train_%j.log" "$SNAP/30_e6_2_a6.sh" worker) || die "提交失败"
job="${job%%;*}"
echo "✅ 作业 $job  output=$A6_OUT  log=$A6_OUT/train_${job}.log"
echo "   评测入口: 160_eval_a6.py；5K 评测通过后以 A6_MODE=resume A6_CKPT_DIR=$A6_CKPT_DIR 续训。"
