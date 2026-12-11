#!/usr/bin/env bash
# 02_fetch_repos_weights.sh —— 黄区 B200：给 2Xplat 打补丁 + 下载 FineSplat Stage-1 权重
#
# 🔒 AI 无法接触这台机器。峰哥手动执行，输出贴回来。
#
# ════════════════════════════════════════════════════════════════
# 覆盖两件事
# ════════════════════════════════════════════════════════════════
#   A. 打 4 个补丁到 2Xplat 官方仓（**官方仓不改逻辑，补丁全部来自 finesplat/patches/**）
#   B. 下载 FineSplat 官方 `train/stage1_224res.pt`（本实验起点）
#
# ════════════════════════════════════════════════════════════════
# ⚠️ 只下一个权重，不是三个 —— 5.1G + 5.6G 是白省
# ════════════════════════════════════════════════════════════════
#   本实验起点是 **train/stage1_224res.pt**（外观分支，914 键）。
#   不需要 `finesplat_224res.pt`（5.6 GB，那是 Stage1+Stage2 端到端评测权重）。
#   不需要 `da3_giant.safetensors`（5.1 GB）：
#     finesplat/11_known_camera_two_expert.py 覆盖 `_build_geometry_modules`，
#     把 `pose_regressor` 置 None，DA3 权重根本不会被打开。
#     但 **da3.py 仍会被 import**（model.py 顶部 `from src.model.depth_anything.da_model.da3
#     import DepthAnything3`），所以 `addict`/`huggingface_hub` 依赖不能省 —— 01 号已装。
#
# ════════════════════════════════════════════════════════════════
# 补丁清单与「为什么必须有」
# ════════════════════════════════════════════════════════════════
#   1) 2xplat_stage1c_offset.patch   [stage1c]
#      官方 model.py 的高斯头是 `patch_size² × (3 xyz + C + 3 + 4 + O)`，
#      **没有** gaussians_per_patch / depth+offset 布局。
#      本实验要 gpp=64、depth+image_offset 参数化，必须打这个补丁。
#      ⚠️ 顺带修正：10 号脚本与方案 §2.4.1 把 per_gaussian 写成
#         「1 depth + 2 image_offset」，而**官方是 3 通道 xyz**（`torch.split(..., [3, C, 3, 4, O])`）。
#         两者都是 23 维、迁移是整行复制，**当前实现不受影响**；但注释口径不同，
#         将来若做段内重排会踩。
#
#   2) 2xplat_exp448_stop_v10.patch  [exp448-stop] [exp448-v10]
#      官方 `total_forward_steps = train_steps * grad_accum_steps`，
#      **没有 stop_steps**：写进 yaml 也不生效，训练会跑满 120K horizon。
#      同补丁给 `_FRAME_DIST_BY_NUM_INPUTS` 加 `10:` 条目 —— 官方白名单只有
#      {6,12,24,32}，缺 10 会 NotImplementedError → __getitem__ 重试 10 次 → RuntimeError。
#      ⚠️ 10: (40,75) 是**按相邻两档线性内插**，不是官方实测值。
#
#   3) 2xplat_stage1_resume.patch    [stage1c]
#      修两个会「静默出错」的问题：① 显式指定的 .pt 缺失时静默回退随机初始化；
#      ② 断点恢复不恢复 EMA（`update_ema(..., decay=0)` 会把 EMA 覆盖成当前 model）。
#      本实验首次启动 `resume_ckpt=""`，走不到 resume 分支，但**断点恢复时必须有**。
#
#   4) 2xplat_da3_grad_ckpt.patch
#      ⚠️ **本实验不打**。它给 DA3 开 gradient checkpointing，
#      而 11 号薄壳把 pose_regressor 置 None，DA3 根本不参与前向。
#      打上无害但也无用，且多一处与官方分叉 —— 不打。
#
# ════════════════════════════════════════════════════════════════
# 顺序有依赖，不能乱打
# ════════════════════════════════════════════════════════════════
#   offset 补丁改 model.py；resume 补丁改 train.py + training_utils.py；
#   stop_v10 补丁改 train.py + dynamic_dataset.py。
#   ⚠️ resume 与 stop_v10 **都改 train.py**，实测按
#     offset → stop_v10 → resume 的顺序在干净树上可连打（本机已验）。
#   本脚本对每个补丁先 `git apply --check` 再 apply，失败即停，不静默跳过。
#
# 用法：
#   HISI_B200_CODE_ROOT=/path/parent HISI_B200_MODEL_DIR=/path/model \
#   HISI_B200_CONDA_ENV=2xplat \
#     bash yellow_hisi_b200/02_fetch_repos_weights.sh 2>&1 | tee ~/fetch_$(date +%Y%m%d_%H%M).log
#
#   HF_ENDPOINT=https://hf-mirror.com 可选（境外源不通时用镜像）。
#   SKIP_WEIGHTS=1 只打补丁不下权重。
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC_DIR="$(dirname "$SCRIPT_DIR")"
FS_DIR="$MC_DIR/finesplat"
PATCH_DIR="$FS_DIR/patches"

hr()  { printf '%s\n' "────────────────────────────────────────────────────────────"; }
ok()  { echo "  ✅ $*"; }
warn(){ echo "  ⚠️  $*"; }
bad() { echo "  ❌ $*"; }
die() { echo; echo "❌ 终止: $*"; echo "   把上面整段贴回给 AI"; exit 1; }

echo "🚀 [02] 黄区 B200 补丁 + 权重  $(date '+%Y-%m-%d %H:%M:%S %Z')"
hr
echo "  HEAD    : $(git -C "$MC_DIR" rev-parse HEAD 2>/dev/null || echo FAILED)"
echo "  commit  : $(git -C "$MC_DIR" log --oneline -1 2>/dev/null || echo FAILED)"
_dirty=$(git -C "$MC_DIR" status --porcelain 2>/dev/null | wc -l)
[ "${_dirty:-0}" -gt 0 ] && warn "工作区有 $_dirty 处未提交改动 —— 跑的不是干净版本"
hr

echo
echo "## 0. 必填变量"
: "${HISI_B200_CODE_ROOT:?❌ 请设置 HISI_B200_CODE_ROOT（与 01 号一致）}"
: "${HISI_B200_MODEL_DIR:?❌ 请设置 HISI_B200_MODEL_DIR（权重根，例：/xxx/model）}"
: "${HISI_B200_CONDA_ENV:?❌ 请设置 HISI_B200_CONDA_ENV（与 01 号一致）}"

REPO_2X="$HISI_B200_CODE_ROOT/2Xplat"
MODEL_DIR="$HISI_B200_MODEL_DIR"
echo "  REPO_2X  : $REPO_2X"
echo "  MODEL_DIR: $MODEL_DIR"
echo "  HF_ENDPOINT: ${HF_ENDPOINT:-（未设置，直连 huggingface.co）}"

# ── 前置检查（README §4.3：先校验输入，再建输出目录）
[ -f "$REPO_2X/src/model/model.py" ] || die "缺 2Xplat 仓 $REPO_2X（先跑 01_setup_env_2xplat.sh）"
[ -d "$PATCH_DIR" ] || die "缺补丁目录 $PATCH_DIR"
if [ ! -d "$MODEL_DIR" ]; then
    bad "HISI_B200_MODEL_DIR 不存在: $MODEL_DIR"
    echo "     → 本脚本不自动建（避免建到错误的盘上）。请先 mkdir 并确认空间。"
    die "MODEL_DIR 不存在"
fi
[ -w "$MODEL_DIR" ] || die "MODEL_DIR 不可写: $MODEL_DIR"
echo "  MODEL_DIR 容量: $(df -h "$MODEL_DIR" 2>/dev/null | awk 'NR==2{print $4" 可用 / "$2" 总 ("$5" 已用)"}')"

# ════════════════════════════════════════════════════════════
echo
echo "## 1. 打补丁到 2Xplat 官方仓"
# 幂等判据：按各补丁自己的标记串 grep。标记已在就跳过，绝不重复 apply。
apply_patch() {
    local name="$1" marker_file="$2" marker="$3"
    local pp="$PATCH_DIR/$name"
    [ -f "$pp" ] || die "缺补丁文件 $pp"
    if grep -q "$marker" "$REPO_2X/$marker_file" 2>/dev/null; then
        ok "$name 已打过（标记 '$marker' 在 $marker_file）"
        return 0
    fi
    echo "  🔧 $name → $marker_file"
    # git apply 要求在仓根执行；--check 先验锚点，不符就失败而非静默错改
    if ! git -C "$REPO_2X" apply --check "$pp" 2>/tmp/_pa_err; then
        bad "$name 锚点不符，apply --check 失败："
        sed 's/^/       /' /tmp/_pa_err | head -12
        echo "       → 官方仓版本可能不是 main HEAD。先核："
        echo "         git -C \"$REPO_2X\" log --oneline -1"
        echo "         本补丁在本机验过的基线：main HEAD（model.py 1067 行 / train.py 273 行）"
        die "$name 打不上"
    fi
    git -C "$REPO_2X" apply "$pp" || die "$name apply 失败"
    grep -q "$marker" "$REPO_2X/$marker_file" 2>/dev/null \
        || die "$name apply 后仍找不到标记 '$marker'（补丁内容与预期不符）"
    ok "$name 已应用"
}

if [ ! -d "$REPO_2X/.git" ]; then
    warn "$REPO_2X 不是 git 仓库（01 号可能走了 tarball 回退）"
    echo "     → git apply 仍可工作（不需要 .git），但失败时无法 git diff 排查"
fi

apply_patch "2xplat_stage1c_offset.patch"  "src/model/model.py"              "\[stage1c\]"
apply_patch "2xplat_exp448_stop_v10.patch" "src/commands/train.py"           "exp448-stop"
apply_patch "2xplat_stage1_resume.patch"   "src/utils/training_utils.py"    "\[stage1c\] 传入则恢复 ckpt 内 EMA"

echo
echo "  补丁标记计数（贴日志时带上，便于我核对）："
for _f in src/model/model.py src/utils/training_utils.py \
          src/commands/train.py src/datasets/dynamic_dataset.py; do
    _p="$REPO_2X/$_f"
    [ -f "$_p" ] || { bad "缺 $_f"; continue; }
    printf '    %-38s stage1c=%s exp448=%s\n' "$_f" \
        "$(grep -c '\[stage1c\]' "$_p" 2>/dev/null || echo 0)" \
        "$(grep -c 'exp448-' "$_p" 2>/dev/null || echo 0)"
done

# 关键语义复核：gpp 分支 + stop_steps + 10 视角窗口都在
echo
echo "  关键语义复核："
grep -q 'self.gaussians_per_patch = getattr(config.model, "gaussians_per_patch"' \
    "$REPO_2X/src/model/model.py" \
    && ok "gaussians_per_patch 分支在（model.py）" \
    || die "model.py 缺 gaussians_per_patch 分支 —— offset 补丁不完整"
grep -q 'config.training.get("stop_steps"' "$REPO_2X/src/commands/train.py" \
    && ok "stop_steps 分支在（train.py）" \
    || die "train.py 缺 stop_steps 分支 —— 训练会跑满 horizon"
grep -qE '^\s*10:\s*\(40' "$REPO_2X/src/datasets/dynamic_dataset.py" \
    && ok "10 视角窗口在（dynamic_dataset.py）" \
    || die "dynamic_dataset.py 缺 10 视角条目 —— num_views=[10] 会 NotImplementedError"

# ════════════════════════════════════════════════════════════
echo
echo "## 2. 下载 FineSplat Stage-1 权重"
# 官方 HF: HyebinKim/FineSplat，路径 train/stage1_224res.pt
# （finesplat/01_download_models.sh 的 WITH_TRAIN=1 分支就是它）
CKPT="$MODEL_DIR/stage1_224res.pt"

if [ "${SKIP_WEIGHTS:-0}" = "1" ]; then
    warn "SKIP_WEIGHTS=1 → 跳过权重下载"
else
    # shellcheck disable=SC1091
    if command -v conda >/dev/null 2>&1; then
        source "$(conda info --base)/etc/profile.d/conda.sh" 2>/dev/null || true
        conda activate "$HISI_B200_CONDA_ENV" 2>/dev/null || warn "activate $HISI_B200_CONDA_ENV 失败，用当前 python"
    fi

    if [ -f "$CKPT" ]; then
        echo "  ⏭️  已存在 $CKPT ($(du -h "$CKPT" 2>/dev/null | cut -f1))"
        echo "     ⚠️ 本脚本不校验完整性。sha256_partial 只算大小+首尾 16MB，"
        echo "        **查不出中间块损坏**（项目已踩过：115K 的 corrupted 被当合格）。"
        echo "        交付前请全量比对：sha256sum \"$CKPT\""
    else
        HF_CLI=""
        if command -v hf >/dev/null 2>&1; then HF_CLI="hf"
        elif command -v huggingface-cli >/dev/null 2>&1; then HF_CLI="huggingface-cli"
        else
            echo "  📦 安装 huggingface_hub CLI"
            python -m pip install -q huggingface_hub 2>&1 | tail -2 || die "装 huggingface_hub 失败"
            HF_CLI="hf"
        fi
        if [ -n "${HF_ENDPOINT:-}" ]; then
            export HF_ENDPOINT
            echo "  🌐 使用镜像 $HF_ENDPOINT"
        else
            echo "  🌐 直连 huggingface.co（不通则加 HF_ENDPOINT=https://hf-mirror.com 重跑）"
        fi
        echo "  📥 $HF_CLI download HyebinKim/FineSplat train/stage1_224res.pt --local-dir $MODEL_DIR"
        # --local-dir 保留 train/ 子目录结构 → 落 $MODEL_DIR/train/stage1_224res.pt
        if ! $HF_CLI download HyebinKim/FineSplat train/stage1_224res.pt \
                --local-dir "$MODEL_DIR" 2>&1 | tail -8; then
            die "权重下载失败（网络问题先跑 00_precheck.sh 第 8 节）"
        fi
        # 落点可能是 $MODEL_DIR/train/stage1_224res.pt；统一成 $CKPT 便于后续脚本引用
        if [ ! -f "$CKPT" ] && [ -f "$MODEL_DIR/train/stage1_224res.pt" ]; then
            echo "  🔗 落点是 train/ 子目录，软链到 $CKPT"
            ln -sfn "$MODEL_DIR/train/stage1_224res.pt" "$CKPT" \
                || die "建软链失败"
        fi
        [ -f "$CKPT" ] || die "下载完成但找不到 $CKPT（也试过 train/stage1_224res.pt）"
        ok "权重就位: $CKPT ($(du -h "$CKPT" 2>/dev/null | cut -f1))"
    fi
    echo "  sha256: $(sha256sum "$CKPT" 2>/dev/null | awk '{print $1}' || echo '取不到')"
    echo "  （把这个值贴回来；后续 04 号会再核一次，两次不一致说明文件被动过）"
fi

# ════════════════════════════════════════════════════════════
echo
hr
echo "🎉 HISI_B200_FETCH_DONE"
echo
echo "下一步："
echo "  bash yellow_hisi_b200/03_verify_env.sh    # 真跑 sm_100 kernel + 权重结构自检"
echo
echo "⚠️ 04 号之前不要起训练：10 号迁移产物、11 号薄壳 229 键、数据清单格式"
echo "   三道硬门都还没验（04_gate_checks.sh）。"
