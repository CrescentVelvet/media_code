#!/usr/bin/env bash
# 01 号：2Xplat 仓**登录节点**准备，不占 GPU。原 canada_h100/60_e8_prepare.sh。
#   ① 2Xplat_e8 worktree 链接自检（目录迁移后 .git 指向旧路径会让 git 失效，这里先拦）
#   ② 2Xplat 仓补丁幂等复核（标记全命中 = 已打过；否则 git apply --check 后再打）
#   ③ VGG19 .mat 归位到 2Xplat 仓（感知损失的相对路径读取点）
#   ④ 训练 env（twoxplat）import 自检
# 不 clone、不下权重、不碰数据。可以反复跑。
set -o pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${DUBAI_MC:-$(dirname "$SCRIPT_DIR")}"
source "$SCRIPT_DIR/_env.sh"
FS="$REPO_DIR/finesplat"
REPO_2X="$E8_REPO_2X"          # 干净 worktree@40e7a22；共享仓有历史改动，exp448 补丁锚点对不上
PY2X="$E8_PY"
VGG_SRC="$E8_VGG19_SRC"
VGG_DST="$REPO_2X/pretrained_weights/imagenet-vgg-verydeep-19.mat"
VGG_BYTES=534904783

echo "🚀 [01] 2Xplat 登录节点准备 $(date -Is)"
echo "  HEAD    : $(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || echo FAILED)"
echo "  REPO_2X : $REPO_2X"
echo "  PY      : $PY2X"
[ -f "$REPO_2X/src/model/model.py" ] || die "缺 $REPO_2X/src/model/model.py —— 不是 2Xplat 仓"
[ -x "$PY2X" ] || die "训练 env 的 python 不存在: $PY2X"
[ -d "$FS/patches" ] || die "缺 $FS/patches"

# ── ① worktree 链接：.git 是文件时，它和主仓 .git/worktrees/<name>/gitdir 必须互相指向当前路径 ──
if [ -f "$REPO_2X/.git" ]; then
    GITDIR=$(sed -n 's/^gitdir: *//p' "$REPO_2X/.git")
    if [ ! -d "$GITDIR" ]; then
        WT="$E6_2_REPO_2X_MAIN/.git/worktrees/$(basename "$REPO_2X")"
        die "worktree 链接失效：$REPO_2X/.git -> $GITDIR（不存在）。
  目录迁移后要改两个只含路径的文件：
    1) $REPO_2X/.git            内容改为：gitdir: $WT
    2) $WT/gitdir               内容改为：$REPO_2X/.git
  改完重跑本脚本。"
    fi
    BACK=$(cat "$GITDIR/gitdir" 2>/dev/null)
    [ "$BACK" = "$REPO_2X/.git" ] || die "主仓 worktree 记录指回的是 '$BACK'，不是 $REPO_2X/.git —— 在 $GITDIR/gitdir 里改成当前路径"
    ok "worktree 链接正常（$(git -C "$REPO_2X" rev-parse --short HEAD 2>/dev/null)）"
fi

# ── ② 补丁：与 yellow_hisi_b200/11 号同一清单、同一顺序（nan_guard 必须最后）──
apply_patch() {
    local name="$1"; shift
    local all=1 n_hit=0 n_total=0
    while [ $# -gt 0 ]; do
        local f="$1" m="$2"; shift 2
        n_total=$((n_total + 1))
        grep -qF -- "$m" "$REPO_2X/$f" 2>/dev/null && n_hit=$((n_hit + 1)) || all=0
    done
    if [ "$all" = "1" ]; then
        ok "$name 已打过（$n_hit/$n_total 个标记全命中）"
        return 0
    fi
    if [ "$n_hit" -gt 0 ]; then
        warn "$name 部分标记命中（$n_hit/$n_total）—— 可能是旧版补丁，下面尝试 git apply --check 看锚点"
    fi
    local p="$FS/patches/$name"
    [ -f "$p" ] || die "缺补丁文件 $p"
    local err; err=$(mktemp)
    if git -C "$REPO_2X" apply --check "$p" 2>"$err"; then
        git -C "$REPO_2X" apply "$p" && ok "$name 已打" || die "$name git apply 失败"
    else
        sed 's/^/       /' "$err"
        die "$name 标记不全且 git apply --check 失败 —— 仓状态与补丁锚点不一致，先 git -C $REPO_2X status/diff 排查"
    fi
    rm -f "$err"
}

apply_patch 2xplat_stage1c_offset.patch \
    "src/model/model.py" "[stage1c]"
apply_patch 2xplat_exp448_stop_v10.patch \
    "src/commands/train.py" "exp448-stop"
apply_patch 2xplat_stage1_resume.patch \
    "src/utils/training_utils.py" "[stage1c] 传入则恢复 ckpt 内 EMA" \
    "src/commands/train.py" "[stage1c-ema]"
apply_patch 2xplat_exp448_loadckpt.patch \
    "src/model/model.py" "exp448-loadckpt"
apply_patch 2xplat_exp448_depth_supervision.patch \
    "src/datasets/dynamic_dataset.py" "[exp448-depth] E6 深度监督：仅 data.depth_mode=on" \
    "src/commands/train.py" "[exp448-depth] E6 深度监督三键透传"
apply_patch 2xplat_exp448_depth_erosion2.patch \
    "src/datasets/dynamic_dataset.py" "[exp448-depth-erosion2] E6 §3.2 第 4 条修订"
apply_patch 2xplat_exp448_window_cfg.patch \
    "src/datasets/dynamic_dataset.py" "[exp448-window] E6 §3.3 退路"
apply_patch 2xplat_exp448_random_view.patch \
    "src/datasets/dynamic_dataset.py" "[exp448-random-view] E6-2 §1.4 ⑤"
apply_patch 2xplat_exp448_dataset_retry_log.patch \
    "src/datasets/base_dataset.py" "[exp448-retry-log]"
apply_patch 2xplat_exp448_nan_guard.patch \
    "src/commands/train.py" "[exp448-nan] 2026-12-11 审查项 1" \
    "src/commands/train.py" "if not (math.isfinite(grad_norm)" \
    "src/commands/train.py" "cur_step >= total_forward_steps"

if grep -qE '^\s+state_dict = self\._expand_gaussian_head\(state_dict\)\s*$' "$REPO_2X/src/model/model.py"; then
    die "构造期仍调 _expand_gaussian_head（loadckpt 补丁未生效）—— E3 权重会被静默损坏"
fi
ok "构造期不做 layout 转换（exp448-loadckpt 生效）"

if [ -n "$(git -C "$REPO_2X" status --porcelain 2>/dev/null)" ]; then
    warn "2Xplat 仓工作区有改动/未跟踪文件（补丁本身会体现为改动；若还有别的手改请自己确认）："
    git -C "$REPO_2X" status --porcelain | head -12 | sed 's/^/       /'
fi

# ── ③ VGG19 ──
sz=0; [ -f "$VGG_DST" ] && sz=$(stat -c %s "$VGG_DST" 2>/dev/null || echo 0)
if [ "$sz" = "$VGG_BYTES" ]; then
    ok "VGG19 .mat 在位（$sz 字节）"
else
    [ -f "$VGG_SRC" ] || die "VGG19 缺失且无源可拷：$VGG_DST（$sz 字节）/ 源 $VGG_SRC 不存在。手动下到 $VGG_DST，大小必须 = $VGG_BYTES"
    mkdir -p "$(dirname "$VGG_DST")"
    cp "$VGG_SRC" "$VGG_DST" || die "拷贝 VGG19 失败"
    sz=$(stat -c %s "$VGG_DST")
    [ "$sz" = "$VGG_BYTES" ] || die "VGG19 拷贝后大小 $sz != $VGG_BYTES"
    ok "VGG19 .mat 已拷到 2Xplat 仓（$sz 字节）"
fi

# ── ④ env import ──
"$PY2X" - <<'PY' || die "训练 env import 自检失败"
import importlib
for m in ("torch", "gsplat", "einops", "omegaconf", "wandb", "scipy", "numpy", "PIL"):
    mod = importlib.import_module(m)
    print(f"  ✅ {m:9s} {getattr(mod, '__version__', '?')}")
import torch
print(f"  ✅ torch {torch.__version__} / cuda {torch.version.cuda}（登录节点无 GPU 属正常）")
try:
    import tensorboard
    print(f"  ✅ tensorboard {tensorboard.__version__}（tb 桥可用）")
except ImportError:
    print("  ⚠️  tensorboard 未装 —— 13_exp448_train 的 tb 桥会自动跳过；要曲线就 pip install tensorboard")
PY

echo "🎉 01 号完成。下一步：02 号（E6-2 准备与门）"
