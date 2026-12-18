#!/usr/bin/env bash
# 11_fetch_repos_weights.sh —— 黄区 B200：给 2Xplat 打补丁 + 下载 FineSplat Stage-1 权重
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
# ⚠️ 还要下一个你可能没料到的：VGG19 感知损失权重（548 MB）
# ════════════════════════════════════════════════════════════════
#   配置里 `perceptual_loss_weight: 0.2`（官方 stage1.yaml 值）→ `LossComputer.__init__`
#   会无条件 `PerceptualLoss()` → `_load_weights()` → **os.system("wget https://www.vlfeat.org/...")**。
#   这是**运行时隐式下载**，走的是 vlfeat.org（不是 HF、不是 pypi），黄区可能不通。
#   ⚠️ `os.system` 的失败**不抛异常**：wget 挂了就留一个 0 字节/HTML 文件，
#      接着 `scipy.io.loadmat` 才炸，报错点离真因很远。
#   所以本脚本**预先下好并校验**，让 `_load_weights` 的 `if not weight_file.exists()` 短路。
#   落点必须是 **2Xplat 仓根下的 pretrained_weights/**（loss.py:107 写死相对路径，
#   而训练 cwd 就是仓根）。
#   若这个权重下不到，唯一的替代是把 `perceptual_loss_weight` 设 0 —— 那是**改配方**，
#   与官方 stage1.yaml 不再一致，必须在报告里写明，不要悄悄改。
#
# ════════════════════════════════════════════════════════════════
# ⚠️ 只下一个 Stage-1 权重，另两个大件是白省（5.1G + 5.6G）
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
#   3) 2xplat_stage1_resume.patch    [stage1c] / [stage1c-ema]
#   5) 2xplat_exp448_nan_guard.patch [exp448-nan]  ← 审查项 1/2/3/6，**必须最后打**
#      修两个会「静默出错」的问题：① 显式指定的 .pt 缺失时静默回退随机初始化；
#      ② 断点恢复不恢复 EMA（`update_ema(..., decay=0)` 会把 EMA 覆盖成当前 model）。
#      本实验首次启动 `resume_ckpt=""`，走不到 resume 分支，但**断点恢复时必须有**。
#
#   4) 2xplat_exp448_loadckpt.patch  [exp448-loadckpt]
#      🔴 **本实验最容易静默损坏权重的一处**。构造期 `_build_appearance_modules`
#      会把 `mvp_weights_path` 交给 `_expand_gaussian_head`，而 10 号迁移产物
#      **缺 `_image_offset_version` 标记**：
#        ① `if image_offset and w.shape == ...` 因 image_offset=False **短路**，
#           shape 检查根本不执行；
#        ② 1472 % 23 == 0、side_old=8、8 % 8 == 0 → 循环正常 break；
#        ③ k=1 时 rearrange+mean 是 no-op，但 `split(..., [3, C, ...])` 把
#           `[depth, off_x, off_y]` 当 xyz 三行 → **depth 被三者平均、offset 清零**。
#      ⇒ 权重静默损坏且不报错。本补丁让构造期只做形状预检、**不做 layout 转换**，
#        真正的加载交给紧随其后的 `model.load_ckpt(mvp_weights_path)`
#        （`train.py::load_model`，它直接读 ema 不转换）。
#
#   ✋ 2xplat_da3_grad_ckpt.patch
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
#     bash yellow_hisi_b200/11_fetch_repos_weights.sh 2>&1 | tee ~/fetch_$(date +%Y%m%d_%H%M).log
#
#   HF_ENDPOINT=https://hf-mirror.com 可选（境外源不通时用镜像）。
#   SKIP_WEIGHTS=1 只打补丁不下权重。
#
# ════════════════════════════════════════════════════════════════
# ✅ 可以与 10 号并行（PATCH_ONLY=1）
# ════════════════════════════════════════════════════════════════
#   10 号要跑很久（conda 建 env + 编 gsplat 10~40 分钟）。它跑的时候本脚本
#   **可以同时跑补丁段** —— 依据：
#     · 2Xplat 仓已由 05_p_stage.sh 归位（10 号的 clone 段会跳过它）
#     · 打补丁是纯 `git apply`，**不需要 python / 不需要 conda env**
#     · 10 号只在「仓不存在时」才 clone，已存在就 `⏭️ 跳过`
#   ⚠️ 但**权重下载段需要 env**（`hf` CLI / huggingface_hub），
#      所以并行时用 PATCH_ONLY=1 只跑补丁，权重等 10 号完了再补：
#        PATCH_ONLY=1 bash yellow_hisi_b200/11_fetch_repos_weights.sh
#      之后 10 号完成，再跑一次（幂等，补丁会跳过，只补权重）：
#        bash yellow_hisi_b200/11_fetch_repos_weights.sh
#
#   ⚠️ 两者都会写 2Xplat 仓，但**写的是不同文件**：
#      10 号只在仓不存在时 clone；本脚本只改 4 个源文件（git apply）。
#      不存在竞争条件。
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 黄区本机默认路径（已设的变量不覆盖）；必须在 : "${VAR:?}" 校验之前
# shellcheck disable=SC1091
source "$SCRIPT_DIR/_paths.sh"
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
[ -f "$REPO_2X/src/model/model.py" ] || die "缺 2Xplat 仓 $REPO_2X（先跑 05_p_stage.sh 归位；10 号不 clone）"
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
# ── 幂等判据：按各补丁自己的标记串 grep（**全部命中**才算已打过）──
#
# 🔴 **2026-12-11 审查指出并实测确认的缺陷（已修）**：
#   旧版每个补丁只查**一个**标记，且 resume 补丁查的是 `training_utils.py` 的
#   `[stage1c] 传入则恢复 ckpt 内 EMA` —— 但该补丁**同时改 `train.py`**
#   （加 `if not _ema_restored:` 的 EMA 保护，标记 `[stage1c-ema]`）。
#   于是「旧版补丁」（只有 training_utils 那半）的机器会被判「已打过」→
#   **`train.py` 的 EMA 保护永远装不上** → 断点恢复时 `update_ema(decay=0)`
#   把刚恢复的 EMA 全部覆盖，与连续训练不一致。
#
#   修法：每个补丁声明**所有**标记（文件+串），**全部命中**才算已打过；
#   部分命中 → 判「旧版补丁」并**拒绝**（不静默跳过、也不强行重打，
#   因为重打会因锚点已变而失败）。让用户显式处理，而不是掩盖版本问题。
apply_patch() {
    local name="$1"; shift
    local pp="$PATCH_DIR/$name"
    [ -f "$pp" ] || die "缺补丁文件 $pp"

    # 剩余参数成对：marker_file marker
    # ⚠️ 标记串一律用 `grep -qF`（**固定串**，不当正则解释）—— 2026-12-11 踩坑：
    #    用 `grep -q` 时标记里的 `(` / `[` 被当 BRE 元字符，
    #    `if not \(math\.isfinite(grad_norm)` 匹配不到实际文本
    #    `if not (math.isfinite(grad_norm) and ...` → 误判「补丁没打上」。
    local n_total=0 n_hit=0 n_miss=0
    local miss_desc=""
    local own_pairs=""          # 🔴 **只**存本补丁自己的标记对，apply 后只复核它
    while [ "$#" -ge 2 ]; do
        local mf="$1" mk="$2"; shift 2
        n_total=$((n_total + 1))
        # ⚠️ 必须用**真换行**分隔（$NL 在 heredoc/函数里可能未定义，改用 printf）
        own_pairs="${own_pairs}${mf}|${mk}
"
        if grep -qF "$mk" "$REPO_2X/$mf" 2>/dev/null; then
            n_hit=$((n_hit + 1))
        else
            n_miss=$((n_miss + 1))
            miss_desc="${miss_desc}\n         $mf 缺 '$mk'"
        fi
    done

    if [ "$n_miss" -eq 0 ]; then
        ok "$name 已打过（$n_hit/$n_total 个标记全命中）"
        return 0
    fi

    if [ "$n_hit" -gt 0 ]; then
        # 🔴 部分命中 = 旧版补丁。**拒绝**，不静默跳过也不强行重打。
        bad "$name **只命中 $n_hit/$n_total 个标记 —— 这是旧版补丁**"
        printf '%b\n' "$miss_desc"
        echo "     → 旧版补丁的锚点已变，git apply 会失败；强行重打会掩盖版本问题。"
        echo "     → 处置（都要贴回告诉我）："
        if [ -d "$REPO_2X/.git" ]; then
            echo "        a) 恢复官方仓到干净基线后重跑本脚本："
            echo "           git -C \"$REPO_2X\" checkout -- src/"
            echo "           （⚠️ 会丢掉所有已打补丁，确认仓里没有你的手改）"
            echo "        b) 手工把缺失的那半补上（按 \"$pp\" 的 diff 改）"
        else
            echo "        ⚠️ **$REPO_2X 不是 git 仓库**（05 号从 tarball 解压的），"
            echo "           所以 `git checkout` 不可用（会报 not a git repository）。"
            echo "        a) **从 tarball 重新解压一份干净仓**（推荐）："
            echo "           # ① 备份当前仓（里面有你打过的 4 个补丁）"
            echo "           mv \"$REPO_2X\" \"${REPO_2X}_old_$(date +%Y%m%d_%H%M)\""
            echo "           # ② 重新解压（05 号的源目录）"
            echo "           HISI_B200_STAGE_SRC=\"\${HISI_B200_STAGE_SRC:-\$HOME/w00950754/dataset}\""
            echo "           bash yellow_hisi_b200/05_p_stage.sh"
            echo "           # ③ 重跑本脚本（干净基线上 5 个补丁会全部正常 apply）"
            echo "           bash yellow_hisi_b200/11_fetch_repos_weights.sh"
            echo "        b) 手工把缺失的那半补上（按 \"$pp\" 的 diff 改，**不推荐**："
            echo "           容易漏改，且改完无法用 git diff 复核）"
            echo "        c) 反向卸载旧补丁再重打（需 git 仓，tarball 不可用）"
        fi
        echo "     → **不要**用 FORCE 之类的方式绕过：EMA 保护缺失会让断点恢复"
        echo "        与连续训练不一致，而这种不一致不会报错，只会体现在指标上。"
        die "$name 补丁版本不一致"
    fi

    echo "  🔧 $name → 应用（$n_total 个标记待验证）"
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
    # 🔴 apply 后**只复核本补丁自己的标记**（own_pairs），不能用全局 _MARKER_PAIRS！
    #    2026-12-11 踩坑：原来用全局（5 个补丁共 8 个标记）复核，导致
    #    **第 1 个补丁 apply 成功后报「缺 7 个标记」** —— 那些是后面 4 个补丁的标记，
    #    此刻本来就该缺。已改。
    local _post_miss=0
    while IFS= read -r _pair; do
        [ -z "$_pair" ] && continue
        local _f="${_pair%%|*}" _m="${_pair#*|}"
        grep -qF "$_m" "$REPO_2X/$_f" 2>/dev/null \
            || { _post_miss=$((_post_miss+1)); echo "       本补丁应留下的标记缺失: $_f: '$_m'"; }
    done <<< "$own_pairs"
    [ "$_post_miss" -eq 0 ] \
        || die "$name apply 后本补丁的 $_post_miss 个标记仍找不到（补丁内容与预期不符）"
    ok "$name 已应用（本补丁 $n_total/$n_total 标记已验）"
}

if [ ! -d "$REPO_2X/.git" ]; then
    warn "$REPO_2X 不是 git 仓库（01 号可能走了 tarball 回退）"
    echo "     → git apply 仍可工作（不需要 .git），但失败时无法 git diff 排查"
fi

# ⚠️ 每个补丁**必须列全它改的所有文件与标记** —— 少列一个就会把「旧版补丁」
#    误判成「已打过」（审查项 4 的根因）。补丁改的文件见各自 diff 的 `+++` 行。
#
#   2xplat_stage1_resume.patch 改两个文件：
#     · training_utils.py  加 ema 参数与 ema_restored 返回  → [stage1c] 传入则恢复 ckpt 内 EMA
#     · train.py           加 `if not _ema_restored:` 保护  → [stage1c-ema]
#   ⚠️ 旧版只有前半；只查前半会把「EMA 保护未装」判成「已打过」。

# ⚠️ **不要**在这里维护一个全局「所有标记」列表给 apply_patch 复核用！
#   2026-12-11 踩坑：全局 `_MARKER_PAIRS`（5 补丁共 8 标记）被用在 apply 后复核，
#   导致**第 1 个补丁 apply 成功后报「缺 7 个标记」** —— 那些是后面 4 个补丁的标记，
#   此刻本来就该缺。现在 apply_patch 只复核**自己参数里的**标记对（own_pairs）。

apply_patch "2xplat_stage1c_offset.patch"  \
    "src/model/model.py" "[stage1c]"

apply_patch "2xplat_exp448_stop_v10.patch" \
    "src/commands/train.py" "exp448-stop"

apply_patch "2xplat_stage1_resume.patch"   \
    "src/utils/training_utils.py" "[stage1c] 传入则恢复 ckpt 内 EMA" \
    "src/commands/train.py" "[stage1c-ema]"

apply_patch "2xplat_exp448_loadckpt.patch" \
    "src/model/model.py" "exp448-loadckpt"

# 🔴 E6 深度监督数据侧补丁（2026-12-17）：dynamic_dataset 深度加载 + train.py 三键透传。
#   只改数据路径、以 data.depth_mode=on 为开关（off 时与原版逐键相同）；放在 nan_guard 之前。
apply_patch "2xplat_exp448_depth_supervision.patch" \
    "src/datasets/dynamic_dataset.py" "[exp448-depth] E6 深度监督：仅 data.depth_mode=on" \
    "src/commands/train.py" "[exp448-depth] E6 深度监督三键透传"
apply_patch "2xplat_exp448_depth_erosion2.patch" \
    "src/datasets/dynamic_dataset.py" "[exp448-depth-erosion2] E6 §3.2 第 4 条修订"
apply_patch "2xplat_exp448_window_cfg.patch" \
    "src/datasets/dynamic_dataset.py" "[exp448-window] E6 §3.3 退路"

# 🔴 [2026-12-11 审查项 1/2/3/6] 非有限值守卫。
#   ⚠️ **必须最后打**：它改的 `clip_and_step` 与训练循环是其它补丁之后才稳定的锚点。
apply_patch "2xplat_exp448_nan_guard.patch" \
    "src/commands/train.py" "[exp448-nan] 2026-12-11 审查项 1" \
    "src/commands/train.py" "if not (math.isfinite(grad_norm)" \
    "src/commands/train.py" "cur_step >= total_forward_steps"

echo
echo "  补丁标记计数（贴日志时带上，便于我核对）："
for _f in src/model/model.py src/utils/training_utils.py \
          src/commands/train.py src/datasets/dynamic_dataset.py; do
    _p="$REPO_2X/$_f"
    [ -f "$_p" ] || { bad "缺 $_f"; continue; }
    printf '    %-38s stage1c=%s exp448=%s nan=%s\n' "$_f" \
        "$(grep -cF '[stage1c]' "$_p" 2>/dev/null || true)" \
        "$(grep -cF 'exp448-' "$_p" 2>/dev/null || true)" \
        "$(grep -cF 'exp448-nan' "$_p" 2>/dev/null || true)"
done

# 关键语义复核：gpp 分支 + stop_steps + 10 视角窗口都在
echo
echo "  关键语义复核："
grep -q 'self.gaussians_per_patch = getattr(config.model, "gaussians_per_patch"' \
    "$REPO_2X/src/model/model.py" \
    && ok "gaussians_per_patch 分支在（model.py）" \
    || die "model.py 缺 gaussians_per_patch 分支 —— offset 补丁不完整"

# 🔴 EMA 保护（审查项 4 的核心）：train.py 必须有 `if not _ema_restored:`
#    否则 `update_ema(ema, model.module, decay=0)` 会把 auto_resume_job
#    刚恢复的 EMA 全部覆盖 → 断点恢复与连续训练**不一致**（不报错，只体现在指标上）。
grep -qF 'if not _ema_restored:' "$REPO_2X/src/commands/train.py" \
    && ok "EMA 恢复保护在（train.py 有 if not _ema_restored）" \
    || die "train.py 缺 EMA 恢复保护 —— 断点恢复会覆盖 EMA（审查项 4）"
grep -qF '_ema_restored = auto_resume_job' "$REPO_2X/src/commands/train.py" \
    && ok "auto_resume_job 的 _ema_restored 返回值被接收（train.py）" \
    || die "train.py 没接收 auto_resume_job 的第 5 个返回值 —— 恢复语义不完整（审查项 4）"
grep -qF 'ema_restored' "$REPO_2X/src/utils/training_utils.py" \
    && ok "auto_resume_job 内部有 ema_restored 分支（training_utils.py）" \
    || die "training_utils.py 缺 ema_restored —— auto_resume_job 未实现 EMA 恢复（审查项 4）"

# 🔴 非有限值守卫（审查项 1/2/3/6）—— 三条语义必须都在
grep -qF 'if not (math.isfinite(grad_norm)' "$REPO_2X/src/commands/train.py" \
    && ok "梯度有限性检查在（clip_and_step 不让 inf/NaN 进 optimizer）" \
    || die "train.py 缺梯度有限性检查 —— 非有限梯度会污染参数（审查项 1）"
grep -qF 'dist.all_reduce(bad_t' "$REPO_2X/src/commands/train.py" \
    && ok "跨卡异常状态汇总在（all_reduce MAX，各 rank 一致动作）" \
    || die "train.py 缺跨卡汇总 —— 各 rank 独立跳步会导致参数分裂（审查项 2）"
grep -qF 'cur_step >= total_forward_steps' "$REPO_2X/src/commands/train.py" \
    && ok "停止条件用 >=（恢复步数超目标能停）" \
    || die "train.py 停止条件还是 == —— 恢复步数超目标时会永远不满足（审查项 6）"
grep -qF '[exp448-nan] non-finite loss/grad' "$REPO_2X/src/commands/train.py" \
    && ok "异常统一终止在（raise 而非跳过）" \
    || die "train.py 缺异常终止 —— 异常后会继续推进 scheduler/EMA（审查项 3）"
grep -q 'config.training.get("stop_steps"' "$REPO_2X/src/commands/train.py" \
    && ok "stop_steps 分支在（train.py）" \
    || die "train.py 缺 stop_steps 分支 —— 训练会跑满 horizon"
grep -qE '^\s*10:\s*\(40' "$REPO_2X/src/datasets/dynamic_dataset.py" \
    && ok "10 视角窗口在（dynamic_dataset.py）" \
    || die "dynamic_dataset.py 缺 10 视角条目 —— num_views=[10] 会 NotImplementedError"
# 🔴 最关键的一条：构造期必须**不再**调用 _expand_gaussian_head。
#    若这行还在，迁移产物会被当 xyz 布局重写 → depth 被平均、offset 清零，静默损坏。
if grep -qE '^\s+state_dict = self\._expand_gaussian_head\(state_dict\)\s*$' \
        "$REPO_2X/src/model/model.py"; then
    bad "构造期仍在调用 _expand_gaussian_head —— 迁移产物会被静默损坏！"
    echo "     → 缺 2xplat_exp448_loadckpt.patch。重跑本脚本（它是幂等的）"
    die "loadckpt 补丁未生效"
fi
ok "构造期不走 _expand_gaussian_head（迁移产物不会被二次转换）"

# ════════════════════════════════════════════════════════════
echo
echo "## 2. 下载 FineSplat Stage-1 权重"
# 官方 HF: HyebinKim/FineSplat，路径 train/stage1_224res.pt
# （finesplat/01_download_models.sh 的 WITH_TRAIN=1 分支就是它）
CKPT="$MODEL_DIR/stage1_224res.pt"

if [ "${PATCH_ONLY:-0}" = "1" ]; then
    warn "PATCH_ONLY=1 → 只打补丁，跳过权重下载与 VGG19（10 号并行模式）"
    echo "     → 10 号跑完后重跑本脚本（幂等）补权重："
    echo "         bash yellow_hisi_b200/11_fetch_repos_weights.sh"
elif [ "${SKIP_WEIGHTS:-0}" = "1" ]; then
    warn "SKIP_WEIGHTS=1 → 跳过权重下载"
else
    # 原来写成 `if command -v conda` → 没预先 source 时整块跳过、静默不激活。
    # 改用 _conda.sh 无条件 ensure；仍保留「激活失败只 warn」的宽松语义。
    source "$SCRIPT_DIR/_conda.sh"
    # 🔴 2026-12-11 峰哥踩到：原先「激活失败只 warn」→ 带着系统 python 继续跑，
    #    到 loadmat 才报 `No module named 'scipy'`，**报错离真因很远**。
    #    真因其实是 env 名不对（_paths.sh 默认 2xplat，而 10 号实际用 finesplat）。
    #    改为：激活失败直接停，并提示可能的原因。
    if ! hq_conda_activate "$HISI_B200_CONDA_ENV"; then
        echo "  ❌ activate $HISI_B200_CONDA_ENV 失败"
        echo "     → 先确认 env 存在：conda env list"
        echo "     → 10 号用的是 finesplat（不做 conda create），_paths.sh 默认已对齐"
        echo "     → 若确实要别的 env：export HISI_B200_CONDA_ENV=<名字> 后重跑"
        die "conda env 激活失败：$HISI_B200_CONDA_ENV"
    fi
    ok "已激活 $HISI_B200_CONDA_ENV → $(command -v python)"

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
            die "权重下载失败（网络问题先跑 00_p_precheck.sh 第 8 节）"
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
echo "## 3. VGG19 感知损失权重（perceptual_loss_weight=0.2 的隐式依赖）"
# 落点必须精确：loss.py:107 写死 `Path("pretrained_weights/imagenet-vgg-verydeep-19.mat")`
# （相对 cwd = 2Xplat 仓根）。放别处不会被识别，运行时又会去 wget。
MAT="$REPO_2X/pretrained_weights/imagenet-vgg-verydeep-19.mat"
MAT_URL="https://www.vlfeat.org/matconvnet/models/imagenet-vgg-verydeep-19.mat"

# ── PATCH_ONLY：整段跳过（**含下面的 scipy 校验**）──
# ⚠️ 2026-12-11 踩坑：原来只拦了下载，校验段在 if/elif 之外，
#    于是 PATCH_ONLY 时仍跑 `python - "$MAT"` → 黄区无 `python`（只有 python3）
#    → 「python: command not found」→ 误报「VGG19 .mat 校验失败」。
_VGG_SKIP=0
# 2026-12-17：优先用仓内已有或 dataset/ 下的手动副本，避免再去 vlfeat.org 慢速下载
if _m="$(hq_ensure_vgg19 "$REPO_2X")"; then
    ok "VGG19 .mat 已落位 $MAT（仓内已有，或已从 ${HISI_B200_VGG19_SRC:-$HISI_B200_STAGE_SRC} 复制）"
fi
if [ "${PATCH_ONLY:-0}" = "1" ]; then
    warn "PATCH_ONLY=1 → 跳过 VGG19 整段（10 号并行模式；05_p_stage 已归位则无需重下）"
    _VGG_SKIP=1
elif [ "${SKIP_WEIGHTS:-0}" = "1" ]; then
    warn "SKIP_WEIGHTS=1 → 跳过 VGG19 权重"
    _VGG_SKIP=1
elif [ -f "$MAT" ] && [ "$(stat -c %s "$MAT" 2>/dev/null || echo 0)" -gt 100000000 ]; then
    ok "已存在 $MAT ($(du -h "$MAT" 2>/dev/null | cut -f1))"
else
    # ⚠️ 可能是上次 wget 挂掉留的 0 字节 / HTML 错误页 —— 必须清掉，
    #    否则 `_load_weights` 的 `if not exists()` 会短路，随后 loadmat 报无关错误。
    if [ -f "$MAT" ]; then
        warn "$MAT 存在但大小可疑（$(stat -c %s "$MAT" 2>/dev/null || echo '?') 字节），删除重下"
        rm -f "$MAT" || die "删不掉损坏的 $MAT（请人工处理）"
    fi
    mkdir -p "$(dirname "$MAT")" || die "建 pretrained_weights/ 失败"
    echo "  📥 wget $MAT_URL  (≈548 MB，非 HF/非 pypi，境外站)"
    if ! wget -c --tries=3 --timeout=60 -O "$MAT" "$MAT_URL" 2>&1 | tail -4; then
        bad "vlfeat.org 下载失败"
        echo "     → 这是**运行时隐式依赖**：不下好的话，LossComputer 构造期会自己 wget，"
        echo "        失败不抛异常（os.system），只留坏文件，到 scipy.io.loadmat 才炸。"
        echo "     → 处置二选一（都要贴回告诉我）："
        echo "        a) 换源/代理后重跑本脚本；"
        echo "        b) 把 perceptual_loss_weight 改 0 —— **这是改配方**，"
        echo "           与官方 stage1.yaml（0.2）不再一致，报告必须写明。"
        die "VGG19 权重缺失"
    fi
    ok "已下载 $MAT ($(du -h "$MAT" 2>/dev/null | cut -f1))"
fi

# ⚠️ 校验段必须受 _VGG_SKIP 约束（否则 PATCH_ONLY 时仍会跑，见上面踩坑记录）
if [ "$_VGG_SKIP" = "0" ] && [ -f "$MAT" ]; then
    # ⚠️ 不能硬编码 `python`：黄区实测**只有 python3**（06 号已记过同样问题）。
    #    10 号跑完后重跑本脚本时 env 已激活，此时 `python` 才有；
    #    PATCH_ONLY 并行模式下 env 未激活，必须用 python3 或直接跳过。
    _PY=""
    for _c in python python3; do
        command -v "$_c" >/dev/null 2>&1 && { _PY="$_c"; break; }
    done
    if [ -z "$_PY" ]; then
        warn "找不到 python/python3，跳过 .mat 校验（12 号会再验）"
        _PY=""
    fi
    [ -n "$_PY" ] && "$_PY" - "$MAT" <<'PY' || die "VGG19 .mat 校验失败（多半下到了 HTML 错误页）"
import os, sys
p = sys.argv[1]
sz = os.path.getsize(p)
print(f"  大小 = {sz/1024**2:.1f} MiB")
if sz < 100 * 1024 * 1024:
    print(f"  ❌ 只有 {sz} 字节 —— 不是 548MB 的 .mat")
    raise SystemExit(1)
with open(p, "rb") as f:
    head = f.read(64)
if not head.startswith(b"MATLAB"):
    print(f"  ❌ 文件头不是 MATLAB 格式: {head[:32]!r}")
    print("     → 下到的是 HTML 错误页，删掉重下")
    raise SystemExit(1)
try:
    import scipy.io
    d = scipy.io.loadmat(p)
except Exception as e:
    print(f"  ❌ loadmat 失败: {type(e).__name__}: {e}")
    raise SystemExit(1)
if "layers" not in d:
    print(f"  ❌ 缺 'layers' 键（实际键 {[k for k in d if not k.startswith('__')][:5]}）")
    raise SystemExit(1)
n = d["layers"][0].shape[0]
print(f"  ✅ .mat 校验通过：layers {n} 项（loss.py 需要 16 个 layer 的权重）")
if n < 35:
    print(f"  ⚠️ layers 只有 {n} 项，loss.py 的 layer_indices 最大到 34，可能不够")
PY
fi

# ════════════════════════════════════════════════════════════
echo
hr
if [ "${PATCH_ONLY:-0}" = "1" ]; then
    echo "🎉 HISI_B200_PATCH_DONE（并行模式：只打了补丁）"
    echo
    echo "下一步："
    echo "  1) 等 10 号跑完（建 env + 编 gsplat）"
    echo "  2) 重跑本脚本补权重与 VGG19（幂等，补丁会跳过）："
    echo "       bash yellow_hisi_b200/11_fetch_repos_weights.sh"
    echo "  3) bash yellow_hisi_b200/12_verify_env.sh"
    exit 0
fi
echo "🎉 HISI_B200_FETCH_DONE"
echo
echo "下一步："
echo "  bash yellow_hisi_b200/12_verify_env.sh    # 真跑 sm_100 kernel + 权重结构自检"
echo
echo "⚠️ 04 号之前不要起训练：10 号迁移产物、11 号薄壳 229 键、数据清单格式"
echo "   三道硬门都还没验（13_gate_checks.sh）。"
