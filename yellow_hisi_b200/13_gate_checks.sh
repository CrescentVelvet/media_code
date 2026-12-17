#!/usr/bin/env bash
# 13_gate_checks.sh —— 黄区 B200：起训前的四道硬门（不占 GPU 也能全跑）
#
# 🔒 AI 无法接触这台机器。峰哥手动执行，输出贴回来。
#
# ════════════════════════════════════════════════════════════════
# 为什么必须先过门再冒烟
# ════════════════════════════════════════════════════════════════
#   方案 §2.2 列的阻断点里，有几个「不报错但结果是错的」：
#     · 数据清单格式错 → 每行 open() 失败 → dataset 静默重试 → 训练跑起来但全是随机场景
#     · 迁移产物形状不对 → load_state_dict 报 size mismatch（这个会报错，还算好）
#     · 相机损失没置 0 → 白耗算力，但 PSNR 看不出异常
#   所以这里把它们做成硬门：任一失败直接退非零，**一秒钟都不训练**。
#
# ════════════════════════════════════════════════════════════════
# 四道门
# ════════════════════════════════════════════════════════════════
#   门 1  权重迁移产物（finesplat/10_migrate_stage1_p4_to_p8.py --verify）
#         逐键形状 + tokenizer 子块一致性 + 高斯头子块一致性
#   门 2  配置语义（finesplat/01g_check_exp448_2xplat_config.py，58 项断言）
#         路线身份 / 几何算术 / 桶 / 步数 / 启动语义 / 自重建 / 段落
#   门 3  数据清单格式 + 场景可读性
#         data_path 必须是「相机 json 绝对路径」清单（**不是 scene_id**），
#         抽 N 个场景实际 open + 读首帧 + 验 images_4 里的图在盘上
#   门 4  自重建索引等价（真 batch 断言）
#         sorted(input_indices) == sorted(target_indices)，且对应图像内容一致。
#         ⚠️ 这道门**需要 2Xplat 仓可 import**，会在 CPU 上真读一批数据。
#
# ════════════════════════════════════════════════════════════════
# ⚠️ 门 4 是本脚本唯一会读真实图片的门，可能慢
# ════════════════════════════════════════════════════════════════
#   抽 3 个场景 × 10 视角 × 448² ≈ 30 次 PNG 解码，单核约 1~2 分钟。
#   GATE4_SAMPLES 可调（默认 3）。SKIP_GATE4=1 可跳过，但**不建议**：
#   方案 §3.0.3 明确说「数学巧合不是代码保证」，必须实测断言。
#
# 用法：
#   HISI_B200_CODE_ROOT=... HISI_B200_MODEL_DIR=... HISI_B200_CONDA_ENV=2xplat \
#   HISI_B200_DATA_LIST=/path/dl3dv_train.txt \
#     bash yellow_hisi_b200/13_gate_checks.sh 2>&1 | tee ~/gate_$(date +%Y%m%d_%H%M).log
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 黄区本机默认路径（已设的变量不覆盖）；必须在 : "${VAR:?}" 校验之前
# shellcheck disable=SC1091
source "$SCRIPT_DIR/_paths.sh"
MC_DIR="$(dirname "$SCRIPT_DIR")"
FS_DIR="$MC_DIR/finesplat"
# E6（2026-12-17）：可用 HISI_B200_CFG_SRC 指向 depth_supervision yaml，让门 2 跑 12.6 深度两键断言
CFG="${HISI_B200_CFG_SRC:-$FS_DIR/configs/stage1/exp448_p8_gpp64_2xplat.yaml}"

hr()  { printf '%s\n' "────────────────────────────────────────────────────────────"; }
ok()  { echo "  ✅ $*"; }
warn(){ echo "  ⚠️  $*"; }
bad() { echo "  ❌ $*"; }
die() { echo; echo "❌ 终止: $*"; echo "   把上面整段贴回给 AI"; exit 1; }

echo "🚀 [04] 黄区 B200 起训硬门  $(date '+%Y-%m-%d %H:%M:%S %Z')"
hr
echo "  HEAD    : $(git -C "$MC_DIR" rev-parse HEAD 2>/dev/null || echo FAILED)"
echo "  commit  : $(git -C "$MC_DIR" log --oneline -1 2>/dev/null || echo FAILED)"
_dirty=$(git -C "$MC_DIR" status --porcelain 2>/dev/null | wc -l)
[ "${_dirty:-0}" -gt 0 ] && warn "工作区有 $_dirty 处未提交改动 —— 跑的不是干净版本"
hr

echo
echo "## 0. 必填变量与前置"
: "${HISI_B200_CODE_ROOT:?❌ 请设置 HISI_B200_CODE_ROOT}"
: "${HISI_B200_MODEL_DIR:?❌ 请设置 HISI_B200_MODEL_DIR}"
: "${HISI_B200_CONDA_ENV:?❌ 请设置 HISI_B200_CONDA_ENV}"
# ⚠️ _paths.sh 已给默认值（07 号产出位置），这里不再用 :? 硬停 ——
#    改成「给默认值 + 文件不存在时明确提示」，否则用户只看到「请设置变量」，
#    不知道其实是要先跑 07 号转换（2026-12-11 峰哥踩到）。
DATA_LIST="${HISI_B200_DATA_LIST:-}"
if [ -z "$DATA_LIST" ]; then
    die "HISI_B200_DATA_LIST 为空（_paths.sh 应已给默认值，检查是否被覆盖成空）"
fi
if [ ! -f "$DATA_LIST" ]; then
    echo "❌ 数据清单不存在：$DATA_LIST"
    echo "   → 它由 07_p_convert_dl3dv.sh（→ finesplat/23c）产出："
    echo "     23c 写 {out}/dl3dv_{subset}.txt，默认 dl3dv_960_fs/dl3dv_train.txt"
    echo "   → 先跑 07 号，或 export HISI_B200_DATA_LIST=<实际清单绝对路径>"
    die "缺数据清单（13 号门 3 需要）"
fi

REPO_2X="$HISI_B200_CODE_ROOT/2Xplat"
SRC_CKPT="$HISI_B200_MODEL_DIR/stage1_224res.pt"
# 迁移产物落点：由调用方定，默认放在权重根下的 exp448 子目录（不覆盖源权重）
MIG_CKPT="${HISI_B200_MIGRATED_CKPT:-$HISI_B200_MODEL_DIR/exp448/stage1_448_p8_gpp64.pt}"

echo "  REPO_2X  : $REPO_2X"
echo "  SRC_CKPT : $SRC_CKPT"
echo "  MIG_CKPT : $MIG_CKPT  ${HISI_B200_MIGRATED_CKPT:-(默认)}"
echo "  DATA_LIST: $DATA_LIST"
echo "  CFG      : $CFG"
echo "  GATE4_SAMPLES: ${GATE4_SAMPLES:-3}   SKIP_GATE4: ${SKIP_GATE4:-0}"

# ── 先检查输入，再建输出目录（README §4.3）
[ -f "$REPO_2X/src/model/model.py" ] || die "缺 2Xplat 仓（先跑 01）"
[ -f "$SRC_CKPT" ] || die "缺源权重 $SRC_CKPT（先跑 02）"
[ -f "$CFG" ] || die "缺配置 $CFG（media_code 仓不完整？）"
# DATA_LIST 已在前面检查过（带「先跑 07 号」的提示），这里不重复
for _f in 10_migrate_stage1_p4_to_p8.py 01g_check_exp448_2xplat_config.py; do
    [ -f "$FS_DIR/$_f" ] || die "缺 $FS_DIR/$_f（media_code 仓不完整？）"
done
ok "输入齐"

# ── 补丁状态（03 号已验过，这里再确认一次：补丁掉了后面门 4 会假通过）
for _pair in "src/model/model.py|\[stage1c\]|offset 布局" \
             "src/commands/train.py|exp448-stop|stop_steps" \
             "src/datasets/dynamic_dataset.py|exp448-v10|10 视角窗口" \
             "src/model/model.py|exp448-loadckpt|构造期不做 layout 转换"; do
    _f="${_pair%%|*}"; _rest="${_pair#*|}"; _m="${_rest%%|*}"; _label="${_rest#*|}"
    grep -q "$_m" "$REPO_2X/$_f" 2>/dev/null \
        || die "补丁未打：$_label（$_f）。重跑 11_fetch_repos_weights.sh"
done
# 🔴 独立复核：构造期不能再调 _expand_gaussian_head（只查标记不够）
if grep -qE '^\s+state_dict = self\._expand_gaussian_head\(state_dict\)\s*$' \
        "$REPO_2X/src/model/model.py"; then
    bad "构造期仍在调用 _expand_gaussian_head"
    echo "     → 迁移产物会被当 xyz 布局重写：depth 被 (depth+off_x+off_y)/3 污染、"
    echo "        offset 清零，**不报错**。门 1 的形状核验查不出这个问题。"
    die "权重会在构造期静默损坏，重跑 02"
fi
ok "2Xplat 四个关键补丁在位（构造期不做 layout 转换已独立复核）"

# 原来没 source 时整块跳过 → 静默不激活；改用 _conda.sh 无条件 ensure
source "$SCRIPT_DIR/_conda.sh"
hq_conda_activate "$HISI_B200_CONDA_ENV" || die "activate $HISI_B200_CONDA_ENV 失败（conda 前缀：$(hq_conda_prefix)）"
echo "  python   : $(python -V 2>&1) @ $(command -v python)"

# ════════════════════════════════════════════════════════════
echo
echo "## 门 1：权重迁移产物（p4/gpp4 → p8/gpp64）"
# 幂等：产物已在就只核验，不重跑迁移（迁移是纯 CPU，秒级，重跑也无害，
# 但不想覆盖已核过的文件）
if [ ! -f "$MIG_CKPT" ]; then
    echo "  📦 生成迁移产物 → $MIG_CKPT"
    _migdir="$(dirname "$MIG_CKPT")"
    if [ ! -d "$_migdir" ]; then
        echo "     建目录 $_migdir"
        mkdir -p "$_migdir" || die "建目录失败（先确认 HISI_B200_MODEL_DIR 可写）"
    fi
    python "$FS_DIR/10_migrate_stage1_p4_to_p8.py" \
        --src "$SRC_CKPT" --dst "$MIG_CKPT" || die "迁移失败"
else
    echo "  ⏭️  产物已存在，只核验（不覆盖）：$MIG_CKPT ($(du -h "$MIG_CKPT" 2>/dev/null | cut -f1))"
fi

echo "  🔍 --verify 逐键核验（**必须带 --src**：要与源重算的期望值逐位比）"
# ⚠️ 2026-12-11 审查项 5 后 verify 已改：不给 --src 会直接失败
#    （只查形状会放过错误的复制方式 —— 旧版正是这样放过了 tile/repeat_interleave 的差异）。
python "$FS_DIR/10_migrate_stage1_p4_to_p8.py" --verify "$MIG_CKPT" --src "$SRC_CKPT" \
    || die "门 1 失败：迁移产物核验不过（看上面是形状/期望值/外观键哪一项）"

echo
echo "  🔍 源 ckpt 与迁移产物的键数对账"
python - "$SRC_CKPT" "$MIG_CKPT" <<'PY' || die "门 1 失败：键数对账不过"
import sys
import torch

src_p, dst_p = sys.argv[1], sys.argv[2]
src = torch.load(src_p, map_location="cpu", weights_only=False)
dst = torch.load(dst_p, map_location="cpu", weights_only=False)
sd_src = src.get("ema", src.get("model", src))
sd_dst = dst["ema"] if "ema" in dst else dst

n_src = len(sd_src)
n_pose_src = sum(1 for k in sd_src if k.startswith("pose_regressor"))
n_dst = len(sd_dst)
n_pose_dst = sum(1 for k in sd_dst if k.startswith("pose_regressor"))
print(f"  源: {n_src} 键（pose_regressor {n_pose_src}，外观 {n_src - n_pose_src}）")
print(f"  产物: {n_dst} 键（pose_regressor {n_pose_dst}，外观 {n_dst - n_pose_dst}）")

# 迁移脚本默认丢弃 pose_regressor（--keep-pose 未给）
if n_pose_dst != 0:
    print(f"  ❌ 产物里还有 {n_pose_dst} 个 pose_regressor 键")
    print("     → 本实验彻底关掉 DA3，产物不该带这些。检查迁移时是否传了 --keep-pose")
    raise SystemExit(1)
if n_dst != n_src - n_pose_src:
    print(f"  ❌ 产物键数 {n_dst} != 源外观键 {n_src - n_pose_src}")
    raise SystemExit(1)
print(f"  ✅ 丢弃 {n_pose_src} 个 pose_regressor，外观键 {n_dst} 全保留")

KEY_TOK = "image_tokenizer.1.weight"
KEY_HEAD = "gaussian_decoder.1.weight"
for k, exp in ((KEY_TOK, (256, 768)), (KEY_HEAD, (1472, 1024))):
    got = tuple(sd_dst[k].shape)
    flag = "✅" if got == exp else "❌"
    print(f"  {flag} {k}: {got}（期望 {exp}）")
    if got != exp:
        raise SystemExit(1)

# 其余键必须与源逐位相等（拷贝语义）；两个迁移键除外
n_same = n_diff = 0
for k, v in sd_dst.items():
    if k in (KEY_TOK, KEY_HEAD) or k.startswith("_"):
        continue
    if k not in sd_src:
        print(f"  ❌ 产物多了源里没有的键 {k}")
        raise SystemExit(1)
    if not torch.equal(v, sd_src[k]):
        print(f"  ❌ {k} 与源不逐位相等（应为拷贝）")
        raise SystemExit(1)
    n_same += 1
print(f"  ✅ {n_same} 个拷贝键与源逐位相等")
PY

# ════════════════════════════════════════════════════════════
echo
echo "## 门 2：配置语义（58 项断言）"
python "$FS_DIR/01g_check_exp448_2xplat_config.py" --config "$CFG" \
    || die "门 2 失败：配置语义断言不过（先改配置，别改断言）"

# ════════════════════════════════════════════════════════════
echo
echo "## 门 3：数据清单格式 + 场景可读性"
# ⚠️ 最容易错的一处：2Xplat 的 data_path 是「相机 json 路径清单」，
#    不是 scene_id 清单（那是 MVP/FineSplat 侧的 train_scenes.txt 格式）。
#    依据 dynamic_dataset.py::_load_scene_paths：逐行 readlines，
#    非绝对路径会拼到「清单文件所在目录」下。
echo "  清单行数: $(grep -cve '^\s*$' "$DATA_LIST" 2>/dev/null || true)"
echo "  前 3 行:"
head -3 "$DATA_LIST" 2>/dev/null | sed 's/^/    /'

python - "$DATA_LIST" "${GATE3_SAMPLES:-5}" <<'PY' || die "门 3 失败：数据清单不可用"
import json, os, sys

lst, n_s = sys.argv[1], int(sys.argv[2])
with open(lst, encoding="utf-8") as f:
    lines = [ln.strip() for ln in f if ln.strip()]
if not lines:
    print("  ❌ 清单是空的")
    raise SystemExit(1)

# ① 每行必须以 .json 结尾
bad_ext = [ln for ln in lines if not ln.endswith(".json")]
if bad_ext:
    print(f"  ❌ 有 {len(bad_ext)} 行不以 .json 结尾 —— 清单格式错了")
    print("     2Xplat 的 data_path 要的是「相机 json 路径」，不是 scene_id。")
    print("     依据 src/datasets/dynamic_dataset.py::_load_scene_paths：")
    print("       data_folder = data_list_file.rsplit('/', 1)[0]")
    print("       逐行 readlines()，非绝对路径拼 os.path.join(data_folder, p)")
    print(f"     例：{bad_ext[0]!r}")
    raise SystemExit(1)
print(f"  ✅ {len(lines)} 行都以 .json 结尾")

# ② 绝对路径还是相对路径（相对路径会拼到清单所在目录，要能解析）
base = os.path.dirname(os.path.abspath(lst))
n_abs = sum(1 for ln in lines if ln.startswith("/"))
print(f"  绝对路径 {n_abs} / 相对路径 {len(lines)-n_abs}（相对路径基准目录 {base}）")

# ③ 抽 n 个场景实际 open + 校验结构 + 首帧图片在盘上
import random
random.seed(0)
sample = random.sample(lines, min(n_s, len(lines)))
# h/w 可选（2026-12-17）：2Xplat 加载器只读 file_path/w2c/fx/fy/cx/cy（+E6 的 depth_path），
# h/w 仅用于下面的分辨率提示；81 号 Hypersim json 不写它们，不该拦。
need_keys = {"file_path", "w2c", "fx", "fy", "cx", "cy"}
for p in sample:
    full = p if p.startswith("/") else os.path.join(base, p)
    if not os.path.isfile(full):
        print(f"  ❌ 文件不存在: {full}")
        print("     → 相对路径解析基准是清单所在目录，确认清单与数据的相对位置")
        raise SystemExit(1)
    try:
        with open(full, encoding="utf-8") as f:
            j = json.load(f)
    except Exception as e:
        print(f"  ❌ 读不了 {full}: {type(e).__name__}: {e}")
        raise SystemExit(1)
    for k in ("scene_name", "frames"):
        if k not in j:
            print(f"  ❌ {full} 缺顶层键 '{k}'（当前键 {sorted(j.keys())}）")
            raise SystemExit(1)
    frames = j["frames"]
    if not frames:
        print(f"  ❌ {full} frames 为空")
        raise SystemExit(1)
    miss = need_keys - set(frames[0].keys())
    if miss:
        print(f"  ❌ {full} frame 缺键 {sorted(miss)}")
        print(f"     当前 frame 键: {sorted(frames[0].keys())}")
        raise SystemExit(1)
    # 首帧图片必须在盘上（image_base_dir = scene_path 所在目录）
    idir = os.path.dirname(full)
    img = os.path.join(idir, frames[0]["file_path"])
    if not os.path.isfile(img):
        print(f"  ❌ 首帧图片不在盘上: {img}")
        print("     → 23c 用 symlink 模式时，确认链接目标可达（跨盘/挂载点会断）")
        raise SystemExit(1)
    # w2c 末行必须是 [0,0,0,1]（23 号的修正）
    import numpy as np
    W = np.array(frames[0]["w2c"], dtype=np.float64)
    if W.shape != (4, 4):
        print(f"  ❌ w2c 形状 {W.shape} != (4,4)")
        raise SystemExit(1)
    if not np.allclose(W[3], [0, 0, 0, 1], atol=1e-9):
        print(f"  ❌ w2c 末行 {W[3].tolist()} != [0,0,0,1]")
        print("     → 齐次残差会进 float32 管线放大成 ~6e-8 噪声")
        raise SystemExit(1)
    # 分辨率应为 960×540（scale=4 口径），但只警告不硬退：
    # 少数场景的 960P zip 只有 480×270（公开文档提到约 4%）
    w0, h0 = frames[0].get("w", "?"), frames[0].get("h", "?")
    tag = ("  （json 无 h/w，加载器不读）" if w0 == "?"
           else "" if (w0, h0) == (960, 540) else "  ⚠️ 非 960×540")
    print(f"  ✅ {os.path.basename(idir)[:28]:28s} frames={len(frames):4d} "
          f"{w0}×{h0}{tag}")
print(f"  🎉 抽样 {len(sample)} 个场景结构与首帧图片全部 OK")
PY

# ════════════════════════════════════════════════════════════
echo
echo "## 门 4：采样语义（真 batch 断言）"
# 2026-12-12 按 E2/E3 checklist 参数化（方案 §7）：
#   HISI_B200_TARGET_SELECT 空/uniform（默认，E1）→ 断言 sorted(input)==sorted(target)
#   HISI_B200_TARGET_SELECT=random（E2/E3）→ override cfg 后断言：
#     target ⊆ input 窗口（min/max 包含）+ 交集 <10（不全重合）+ 交集帧内容一致
TARGET_SEL="${HISI_B200_TARGET_SELECT:-uniform}"
if [ "$TARGET_SEL" != "uniform" ] && [ "$TARGET_SEL" != "random" ]; then
    die "HISI_B200_TARGET_SELECT=$TARGET_SEL 非法（只允许 uniform 或 random）"
fi
if [ "${SKIP_GATE4:-0}" = "1" ]; then
    warn "SKIP_GATE4=1 → 跳过"
    echo "     ⚠️ 方案 §3.0.3 明确说「数学巧合不是代码保证」。"
    echo "        跳过这道门，等于没验证采样语义符合训练假设。"
else
echo "  target 采样模式: $TARGET_SEL（uniform=E1 自重建 / random=E2/E3 held-out）"
python - "$REPO_2X" "$CFG" "$DATA_LIST" "${GATE4_SAMPLES:-3}" "$TARGET_SEL" <<'PY' || die "门 4 失败：采样语义断言未过（uniform 查索引等价 / random 查窗口包含+不全重合）"
import os, sys
import torch

repo, cfg_path, lst, n_s, tsel = (sys.argv[1], sys.argv[2], sys.argv[3],
                                  int(sys.argv[4]), sys.argv[5])
sys.path.insert(0, repo)
os.chdir(repo)

from omegaconf import OmegaConf
from src.datasets.dynamic_dataset import DynamicInputDataset

cfg = OmegaConf.load(cfg_path)
cfg.data.data_path = lst
cfg.model.da_model_weights_path = ""
cfg.model.mvp_weights_path = ""
# random 模式：基线 yaml 是 uniform，必须 override 后构造 DataLoader，
# 否则验证的还是 uniform 采样（查了个寂寞）
if tsel == "random":
    cfg.data.target_frame_select_type = "random"
    print("  ⚠️ override cfg.data.target_frame_select_type=random（验证 E2/E3 真实采样）")

ds = DynamicInputDataset(cfg)
print(f"  场景数 = {len(ds)}  num_views={cfg.training.num_views} "
      f"target_views={cfg.training.target_views} res={cfg.training.res_dict}")

# 断言：10 视角窗口必须在（否则 NotImplementedError）
try:
    from src.datasets.dynamic_dataset import _frame_dist_bounds
    lo, hi = _frame_dist_bounds(10)
    print(f"  10 视角窗口 = ({lo}, {hi})  ← 来自 exp448-v10 补丁（内插设定，非官方实测）")
except Exception as e:
    print(f"  ❌ _frame_dist_bounds(10) 失败: {type(e).__name__}: {e}")
    raise SystemExit(1)

fail = 0
for i in range(n_s):
    idx = (i, 0)                      # (sample_idx, dict_idx)
    try:
        d = ds[idx]
    except Exception as e:
        print(f"  ❌ 取样 {i} 失败: {type(e).__name__}: {e}")
        raise SystemExit(1)

    inp = d["input_indices"].flatten().tolist()
    tgt = d["target_indices"].flatten().tolist()
    ni, nt = len(inp), len(tgt)

    # ① 数量
    if ni != 10 or nt != 10:
        print(f"  ❌ 取样 {i}: input {ni} / target {nt} 帧，期望各 10")
        fail += 1; continue
    # ② 各自无重复
    if len(set(inp)) != 10 or len(set(tgt)) != 10:
        print(f"  ❌ 取样 {i}: 帧有重复 input={inp} target={tgt}")
        fail += 1; continue

    ii = d["input_image"].float().mean(dim=(2, 3))     # (10, 3)
    ti = d["target_image"].float().mean(dim=(2, 3))
    ipos = {v: k for k, v in enumerate(inp)}
    tpos = {v: k for k, v in enumerate(tgt)}

    if tsel == "uniform":
        # ③ 同一组帧（顺序无关 —— reverse_input_prob=0.5 会整体倒序）
        if sorted(inp) != sorted(tgt):
            inter = set(inp) & set(tgt)
            print(f"  ❌ 取样 {i}: input/target 不是同一组帧，交集仅 {len(inter)}/10")
            print(f"     input={inp}")
            print(f"     target={tgt}")
            print("     → E1 要求 target_frame_select_type == uniform")
            fail += 1; continue
        # ④ 顺序是否被倒序（仅披露，不作门）
        order = "倒序" if inp != tgt else "同序"
        # ⑤ 对应内容一致（防索引相同但读错图）：按 input 的顺序重排 target 后逐帧比较
        ti_r = ti[[tpos[v] for v in inp]]
        dmax = (ii - ti_r).abs().max().item()
        if dmax > 1e-3:
            print(f"  ❌ 取样 {i}: 索引同组但图像内容不一致 max|Δ|={dmax:.3e}")
            fail += 1; continue
        print(f"  ✅ 取样 {i}: 10/10 同组（{order}），图像 max|Δ|={dmax:.2e}，"
              f"shape={tuple(d['input_image'].shape)}")
    else:
        # ── random 模式（E2/E3）：新断言 ──
        # ③' target ⊆ input 窗口（input 是窗口 linspace，min/max 即窗口两端）
        if not all(min(inp) <= t <= max(inp) for t in tgt):
            print(f"  ❌ 取样 {i}: target 越出 input 窗口 "
                  f"[{min(inp)}, {max(inp)}]：{tgt}")
            fail += 1; continue
        # ③'' 交集 <10（不全重合；期望 ~1.77，完全重合说明 override 没生效）
        inter = sorted(set(inp) & set(tgt))
        if len(inter) == 10:
            print(f"  ❌ 取样 {i}: random 模式下 input/target 完全重合——"
                  f"override 未生效？cfg={cfg.data.target_frame_select_type}")
            fail += 1; continue
        # ⑤' 交集帧内容一致（防读错图；无交集时跳过——蒙特卡洛 12.7% 概率，正常）
        if inter:
            dmax = max((ii[ipos[v]] - ti[tpos[v]]).abs().max().item()
                       for v in inter)
            if dmax > 1e-3:
                print(f"  ❌ 取样 {i}: 交集帧内容不一致 max|Δ|={dmax:.3e}")
                fail += 1; continue
            extra = f"交集 {len(inter)}/10 帧内容一致 max|Δ|={dmax:.2e}"
        else:
            extra = "本样本无交集帧（12.7% 概率，正常），内容检查跳过"
        print(f"  ✅ 取样 {i}: target ⊆ 窗口 [{min(inp)},{max(inp)}]，{extra}，"
              f"shape={tuple(d['input_image'].shape)}")

if fail:
    print(f"  ❌ {fail} 个取样未通过")
    raise SystemExit(1)
if tsel == "uniform":
    print(f"  🎉 {n_s} 个真 batch 全部满足 sorted(input)==sorted(target) 且图像一致")
else:
    print(f"  🎉 {n_s} 个真 batch 全部满足 target ⊆ 窗口 + 交集 <10 + 交集内容一致")
PY
fi

# ════════════════════════════════════════════════════════════
echo
hr
echo "🎉 HISI_B200_GATE_DONE —— 四道门全过，可以冒烟"
echo
echo "下一步："
echo "  bash yellow_hisi_b200/14_smoke_200.sh   # 200 步实测 s/step 与显存峰值"
echo
echo "⚠️ 起训前再确认两件事（脚本会自己打，但你要看）："
echo "   ① 迁移产物路径与 14/15 号的 HISI_B200_MIGRATED_CKPT 一致"
echo "   ② batch 由 14 号实测决定；15 号的 HISI_B200_BATCH 不给默认值，必须显式传"
