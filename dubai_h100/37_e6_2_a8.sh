#!/usr/bin/env bash
# Run only inside a user-authorized allocation. No submission and no phase chaining.
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_env.sh" || exit 1
if [[ "$E6_2_PY" != /* || ! -x "$E6_2_PY" ]]; then
    echo "❌ invalid E6_2_PY: $E6_2_PY" >&2
    exit 2
fi
mode="$1"
shift || exit 2
case "$mode" in
    data|parity|tile|physical|calibrate|eval) workers=1 ;;
    resources|preflight|short|resume) workers=8 ;;
    *) echo "❌ expected data, parity, tile, physical, calibrate, resources, preflight, short, resume or eval" >&2; exit 2 ;;
esac
: "${A8_OUT:?set A8_OUT to a new absolute directory}"
: "${A8_UPSTREAM:?set A8_UPSTREAM to the original 2Xplat}"
if [[ "$A8_OUT" != /* || -e "$A8_OUT" ]]; then
    echo "❌ need a new absolute run directory" >&2
    exit 2
fi
mkdir -p "$(dirname "$A8_OUT")" || exit 1
mkdir "$A8_OUT" || exit 1
snapshot="$A8_OUT/snapshot"
repo="$A8_OUT/run_repo"
mkdir -p "$snapshot/configs/stage1" || exit 1
src="$SCRIPT_DIR/../finesplat"
cp "$src"/*.py "$snapshot/" || exit 1
cp "$src"/configs/stage1/*_a[678].yaml "$snapshot/configs/stage1/" || exit 1
cp "$SCRIPT_DIR/37_e6_2_a8.sh" "$snapshot/worker.sh" || exit 1
bash -n "$snapshot/worker.sh" || exit 1
git -C "$SCRIPT_DIR" rev-parse HEAD > "$A8_OUT/revision" || exit 1
export PYTHONPATH="$snapshot:$repo${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
vgg=()
if [[ -n "$A8_VGG_SOURCE" ]]; then vgg=(--vgg-source "$A8_VGG_SOURCE"); fi
"$E6_2_PY" "$snapshot/158_patch_a6_repo.py" --prepare-copy "$A8_UPSTREAM" "$repo" --require-vgg "${vgg[@]}" || exit 1
"$E6_2_PY" "$snapshot/158_patch_a6_repo.py" --repo "$repo" || exit 1
cd "$repo" || exit 1
args=(--repo "$repo" --out "$A8_OUT/$mode")
case "$mode" in
    data) exec "$E6_2_PY" "$snapshot/175_prepare_a8_data.py" "${args[@]}" "$@" ;;
    eval) exec "$E6_2_PY" "$snapshot/178_eval_a8.py" "${args[@]}" "$@" ;;
esac
: "${A8_INIT:?original A5 full checkpoint}"
: "${A8_MANIFEST:?A8 manifest.json}"
: "${A8_POLICY:?pre-registered A8 policy}"
args+=(--init "$A8_INIT" --manifest "$A8_MANIFEST" --policy "$A8_POLICY")
if [[ "$workers" == 8 ]]; then
    exec "$E6_2_PY" -m torch.distributed.run --standalone --nproc-per-node=8 "$snapshot/176_train_a8.py" "$mode" "${args[@]}" "$@"
fi
exec "$E6_2_PY" "$snapshot/176_train_a8.py" "$mode" "${args[@]}" "$@"
