#!/usr/bin/env bash
# 12_verify_env.sh —— 黄区 B200：环境真跑验证（比 00_p_precheck 更深，会占 GPU）
#
# 🔒 AI 无法接触这台机器。峰哥手动执行，输出贴回来。
#
# ════════════════════════════════════════════════════════════════
# 与 00_p_precheck.sh 的分工
# ════════════════════════════════════════════════════════════════
#   00_p_precheck.sh  只读、不占 GPU：机器/GPU/conda/网络/目录 —— 上机第一件事
#   12_verify_env.sh 占 GPU、真算：验「环境装对了没」—— 01/02 跑完后
#
# ════════════════════════════════════════════════════════════════
# 为什么必须真跑一次 kernel（不能只看 import 成功）
# ════════════════════════════════════════════════════════════════
#   sm_100 上「import 成功」≠「kernel 能跑」。三种典型假通过：
#     ① gsplat 编成了 sm_86/90 → import OK，一跑就
#        `CUDA error: no kernel image is available for execution on the device`
#     ② 编了 sm_100 但驱动太旧 → 同上报错
#     ③ fork 版本不对（缺 render_mode / rasterize_mode / intrinsic gradient）
#        → import OK，调用时 TypeError 或内参梯度丢失
#   所以这里做三件事：
#     A. 打印 arch 编译产物（gsplat 扩展的 sm_xx 集合）
#     B. 真渲一次 448² 高斯（走 GaussianRenderer.apply 同一条 rasterization 路径）
#     C. 内参梯度探针（本实验 offset 布局依赖 intrinsic gradient；
#        2Xplat README 明确要求 QitaoZhao fork 就是为了它）
#
# ════════════════════════════════════════════════════════════════
# ⚠️ GPU 选卡
# ════════════════════════════════════════════════════════════════
#   峰哥当前用 4、5 两卡。本脚本只占**一张**做验证，避免和别的任务抢。
#   用 HISI_B200_VERIFY_GPU 指定（默认 4）；卡号变了改这个变量即可。
#   ⚠️ 04/05/06 号的 GPU 变量是独立的一套，不要混用。
#
# 用法：
#   HISI_B200_CODE_ROOT=... HISI_B200_MODEL_DIR=... HISI_B200_CONDA_ENV=2xplat \
#   HISI_B200_VERIFY_GPU=4 \
#     bash yellow_hisi_b200/12_verify_env.sh 2>&1 | tee ~/verify_$(date +%Y%m%d_%H%M).log
#
#   SKIP_KERNEL=1 跳过真渲（只做 import + 权重结构检查）。
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 黄区本机默认路径（已设的变量不覆盖）；必须在 : "${VAR:?}" 校验之前
# shellcheck disable=SC1091
source "$SCRIPT_DIR/_paths.sh"
MC_DIR="$(dirname "$SCRIPT_DIR")"
FS_DIR="$MC_DIR/finesplat"

hr()  { printf '%s\n' "────────────────────────────────────────────────────────────"; }
ok()  { echo "  ✅ $*"; }
warn(){ echo "  ⚠️  $*"; }
bad() { echo "  ❌ $*"; }
die() { echo; echo "❌ 终止: $*"; echo "   把上面整段贴回给 AI"; exit 1; }

echo "🚀 [03] 黄区 B200 环境真跑验证  $(date '+%Y-%m-%d %H:%M:%S %Z')"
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

REPO_2X="$HISI_B200_CODE_ROOT/2Xplat"
CKPT="$HISI_B200_MODEL_DIR/stage1_224res.pt"
GPU="${HISI_B200_VERIFY_GPU:-4}"
echo "  REPO_2X : $REPO_2X"
echo "  CKPT    : $CKPT"
echo "  验证 GPU: $GPU  （只占一张；SKIP_KERNEL=${SKIP_KERNEL:-0}）"

# ── 先检查输入，再动环境（README §4.3）
[ -f "$REPO_2X/src/model/model.py" ] || die "缺 2Xplat 仓 $REPO_2X（先跑 01）"
[ -f "$REPO_2X/src/commands/train.py" ] || die "2Xplat 仓不完整"
if [ ! -f "$CKPT" ]; then
    bad "缺权重 $CKPT"
    echo "     → 先跑 11_fetch_repos_weights.sh（它会下 train/stage1_224res.pt）"
    die "权重不在"
fi
ok "输入齐"

# ── 补丁必须已打（02 号的产物），否则后面的验证没有意义
echo
echo "  补丁状态（02 号应已打好）："
for _pair in "src/model/model.py|\[stage1c\]|offset 布局" \
             "src/commands/train.py|exp448-stop|stop_steps" \
             "src/datasets/dynamic_dataset.py|exp448-v10|10 视角窗口" \
             "src/utils/training_utils.py|\[stage1c\] 传入则恢复 ckpt 内 EMA|EMA 恢复" \
             "src/model/model.py|exp448-loadckpt|构造期不做 layout 转换"; do
    _f="${_pair%%|*}"; _rest="${_pair#*|}"; _m="${_rest%%|*}"; _label="${_rest#*|}"
    if grep -q "$_m" "$REPO_2X/$_f" 2>/dev/null; then
        ok "$_label 已打（$_f）"
    else
        bad "$_label **未打**（$_f 里找不到 '$_m'）"
        echo "     → 重跑 11_fetch_repos_weights.sh"
        die "补丁不全，别往下验"
    fi
done

# 🔴 独立复核：构造期**不能**再调 _expand_gaussian_head。
#    只查标记不够（标记可能被手工加在别处），直接查那一行还在不在。
if grep -qE '^\s+state_dict = self\._expand_gaussian_head\(state_dict\)\s*$' \
        "$REPO_2X/src/model/model.py"; then
    bad "构造期仍在调用 _expand_gaussian_head"
    echo "     → 10 号迁移产物缺 _image_offset_version，会被当 xyz 布局重写："
    echo "        depth 被 (depth+off_x+off_y)/3 污染、offset 被清零，**不报错**"
    echo "     → 重跑 02（幂等）"
    die "权重会在构造期静默损坏"
fi
ok "构造期不走 _expand_gaussian_head（独立复核，非仅查标记）"

# ── 环境
# 原写法 `if command -v conda; then source ...; fi` 在没预先 source 时会**整块跳过**，
# 等于静默不激活 env（2026-12-11 查出）。改用 _conda.sh 无条件 ensure。
source "$SCRIPT_DIR/_conda.sh"
hq_conda_activate "$HISI_B200_CONDA_ENV" || die "activate $HISI_B200_CONDA_ENV 失败（conda 前缀：$(hq_conda_prefix)）"
export CUDA_VISIBLE_DEVICES="$GPU"
echo "  python  : $(python -V 2>&1) @ $(command -v python)"
echo "  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

# ════════════════════════════════════════════════════════════
echo
echo "## 1. torch / GPU 实际能力"
python - <<'PY' || die "torch 自检失败"
import torch
print(f"  torch        = {torch.__version__}  编译CUDA={torch.version.cuda}")
print(f"  cuda 可用    = {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    print("  ❌ torch.cuda 不可用 —— CPU 版 torch，或驱动/容器映射问题")
    raise SystemExit(1)
n = torch.cuda.device_count()
print(f"  可见 GPU 数  = {n}  （CUDA_VISIBLE_DEVICES 限定的结果）")
for i in range(n):
    cap = torch.cuda.get_device_capability(i)
    name = torch.cuda.get_device_name(i)
    tot = torch.cuda.get_device_properties(i).total_memory / 1024**3
    print(f"    GPU{i}: {name}  cap={cap}  {tot:.1f} GiB")
    if cap != (10, 0):
        print(f"    ⚠️ cap={cap} 不是 (10,0)：不是 B200/Blackwell，或驱动回退")
# 真算一次（识别到 ≠ 能用）
a = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
b = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
(a @ b).sum().item()
print("  bf16 矩阵乘  = ✅ 通过")
# arch 列表：torch 编译时带的目标架构
try:
    print(f"  torch arch_list = {torch.cuda.get_arch_list()}")
except Exception as e:
    print(f"  (get_arch_list 不可用: {e})")
PY

# ════════════════════════════════════════════════════════════
echo
echo "## 2. gsplat：arch 产物 + API 形状 + 内参梯度"
if [ "${SKIP_KERNEL:-0}" = "1" ]; then
    warn "SKIP_KERNEL=1 → 跳过 gsplat 真渲（**不能据此认为环境可用**）"
else
python - "$REPO_2X" <<'PY' || die "gsplat 验证失败"
import glob, inspect, os, sys
import torch

repo = sys.argv[1]
print(f"  gsplat 文件: {__import__('gsplat').__file__}")
try:
    import gsplat
    print(f"  gsplat 版本: {getattr(gsplat, '__version__', '?')}")
except Exception as e:
    print(f"  ❌ import gsplat 失败: {e}")
    raise SystemExit(1)

# ── A. 已编译的 CUDA 扩展里有没有 sm_100
#    找 _C*.so，用 cuobjdump/strings 看 sm_xx。本机没有 cuobjdump 就只看文件名。
so_hits = []
for pat in ("**/gsplat/_C*.so", "**/gsplat*.so", "**/gsplat/**/*.so"):
    so_hits += glob.glob(os.path.join(os.path.dirname(gsplat.__file__), "**", "*.so"),
                         recursive=True)
so_hits = sorted(set(so_hits))
print(f"  找到 {len(so_hits)} 个 .so")
arches = set()
for so in so_hits[:6]:
    try:
        with open(so, "rb") as f:
            blob = f.read()
        # sm_100 在 cubin 里以 "sm_100" 字符串出现；这是粗查，够发现「编成了 sm_86」
        for tag in (b"sm_100", b"sm_90", b"sm_86", b"sm_80", b"sm_120"):
            if tag in blob:
                arches.add(tag.decode())
    except Exception:
        pass
print(f"  .so 内出现的 arch 标签: {sorted(arches) if arches else '（未检出，可能被 strip）'}")
if arches and "sm_100" not in arches:
    print("  ❌ **.so 里没有 sm_100** —— gsplat 不是为本机编译的")
    print("     → 典型原因：TORCH_CUDA_ARCH_LIST 被设成了 8.6/9.0（finesplat/_env.sh:84 就是 8.6）")
    print("     → 重装：pip uninstall -y gsplat && 重跑 01（它钉 TORCH_CUDA_ARCH_LIST=10.0）")
    raise SystemExit(1)

# ── B. API 形状：2Xplat gaussians.py 调的 rasterization 需要这些参数
from gsplat import rasterization
sig = set(inspect.signature(rasterization).parameters)
print(f"  rasterization 参数数 = {len(sig)}")
need = {"render_mode", "rasterize_mode", "sh_degree", "near_plane", "far_plane"}
missing = need - sig
if missing:
    print(f"  ❌ rasterization 缺参数 {sorted(missing)} —— 装的是官方 gsplat，不是 QitaoZhao fork")
    print("     → 2Xplat README 要求 fork（intrinsic gradient 版）")
    raise SystemExit(1)
print(f"  ✅ rasterization 含 {sorted(need)}")

# ── C. 真渲一次 + 内参梯度（本实验 offset 布局依赖它）
dev = "cuda"
N = 4096                      # 少量高斯，验证 kernel 正确性而非性能
torch.manual_seed(0)
means = torch.randn(N, 3, device=dev) * 0.5
quats = torch.randn(N, 4, device=dev); quats = quats / quats.norm(dim=-1, keepdim=True)
scales = torch.rand(N, 3, device=dev) * 0.05 + 0.01
opacities = torch.rand(N, device=dev) * 0.5 + 0.5
colors = torch.rand(N, 3, device=dev)
W = H = 448                   # 与实验同分辨率，确保 448 路径没坑
viewmats = torch.eye(4, device=dev)[None]
viewmats[0, 2, 3] = 3.0
# 内参要 requires_grad：fork 的卖点就是内参可导
Ks = torch.tensor([[[300.0, 0.0, 224.0], [0.0, 300.0, 224.0], [0.0, 0.0, 1.0]]],
                  device=dev, requires_grad=True)
try:
    out, alpha, info = rasterization(
        means=means, quats=quats, scales=scales, opacities=opacities, colors=colors,
        viewmats=viewmats, Ks=Ks, width=W, height=H,
        render_mode="RGB", sh_degree=None, near_plane=0.01, far_plane=1e6,
        packed=True, rasterize_mode="classic",
    )
except TypeError as e:
    print(f"  ❌ rasterization 调用失败: {e}")
    raise SystemExit(1)
except RuntimeError as e:
    msg = str(e)
    print(f"  ❌ rasterization 运行失败: {msg[:300]}")
    if "no kernel image" in msg or "invalid device function" in msg:
        print("     → **arch 不匹配**：扩展不是为 sm_100 编的")
    raise SystemExit(1)

print(f"  ✅ 渲染成功: out={tuple(out.shape)} alpha={tuple(alpha.shape)}")
if tuple(out.shape) != (1, H, W, 3):
    print(f"  ❌ 输出形状 {tuple(out.shape)} != 期望 (1,{H},{W},3)")
    raise SystemExit(1)
fin = torch.isfinite(out).all().item()
print(f"  数值有限: {'✅' if fin else '❌ 出现 NaN/Inf'}")
if not fin:
    raise SystemExit(1)
print(f"  值域: min={out.min().item():.4f} max={out.max().item():.4f} "
      f"mean={out.mean().item():.4f}  alpha_mean={alpha.mean().item():.4f}")

# 内参梯度：官方 gsplat 的 Ks 不参与 autograd（只有 fork 支持）
loss = out.mean()
loss.backward()
if Ks.grad is None:
    print("  ❌ **内参无梯度** —— 装的不是 intrinsic-gradient fork")
    print("     → 本实验 offset 布局的 _compute_offset_rays 依赖内参可导")
    raise SystemExit(1)
g = Ks.grad
print(f"  ✅ 内参梯度存在: |grad|_max={g.abs().max().item():.3e}  "
      f"fx={g[0,0,0].item():.3e} cx={g[0,0,2].item():.3e}")
if not torch.isfinite(g).all().item():
    print("  ❌ 内参梯度含 NaN/Inf")
    raise SystemExit(1)
print("  🎉 gsplat sm_100 真渲 + 内参梯度全部通过")
PY
fi

# ════════════════════════════════════════════════════════════
echo
echo "## 3. 官方权重结构自检（确认是 914 键的外观+位姿全量）"
# 10 号迁移脚本期望：914 键 = 229 外观 + 685 pose_regressor
python - "$CKPT" <<'PY' || die "权重结构不符合 10 号迁移脚本的输入预期"
import sys
import torch

p = sys.argv[1]
print(f"  加载 {p}")
ck = torch.load(p, map_location="cpu", weights_only=False)
print(f"  顶层键: {sorted(ck.keys()) if isinstance(ck, dict) else type(ck).__name__}")
sd = ck.get("ema", ck.get("model", ck)) if isinstance(ck, dict) else ck
if not isinstance(sd, dict):
    print("  ❌ 拿不到 state_dict")
    raise SystemExit(1)
n = len(sd)
n_pose = sum(1 for k in sd if k.startswith("pose_regressor"))
n_app = n - n_pose
print(f"  张量总数     = {n}")
print(f"  pose_regressor = {n_pose}")
print(f"  外观分支      = {n_app}   （10 号/11 号期望 229）")

KEY_TOK = "image_tokenizer.1.weight"
KEY_HEAD = "gaussian_decoder.1.weight"
for k, exp in ((KEY_TOK, (256, 192)), (KEY_HEAD, (92, 1024))):
    if k not in sd:
        print(f"  ❌ 缺 {k}")
        raise SystemExit(1)
    got = tuple(sd[k].shape)
    flag = "✅" if got == exp else "❌"
    print(f"  {flag} {k}: {got}  （10 号期望源形状 {exp}）")
    if got != exp:
        print(f"     → 与 10 号的 SRC_PATCH=4/SRC_GPP=4 假设不符，迁移会 assert 失败")
        raise SystemExit(1)

if n_app != 229:
    print(f"  ⚠️ 外观键 {n_app} != 229。11 号薄壳自检会断言 229 —— 若确为别的数量，"
          f"需先核 2Xplat 版本与补丁再决定要不要改 11 号的期望值")
else:
    print("  ✅ 外观分支 229 键，与 11 号薄壳期望一致")
if n != 914:
    print(f"  ⚠️ 总键数 {n} != 914（方案 §2.4.2 实测值）。不影响迁移，但请贴回让我核")
PY

# ════════════════════════════════════════════════════════════
echo
echo "## 4. 2Xplat 模型可构造（CPU，只验配置语义，不占显存）"
# 用官方 stage1.yaml + 本实验配置各构一次，确认 gaussians_per_patch 分支与
# side/stride 断言能过。**不加载 DA3 权重**（da_model_weights_path 给空）。
python - "$REPO_2X" "$FS_DIR" <<'PY' || die "模型构造验证失败"
import os, sys
import torch

repo, fsdir = sys.argv[1], sys.argv[2]
sys.path.insert(0, repo)
os.chdir(repo)

from omegaconf import OmegaConf

cfg_path = os.path.join(fsdir, "configs", "stage1", "exp448_p8_gpp64_2xplat.yaml")
cfg = OmegaConf.load(cfg_path)
# 构造期不碰权重/清单
cfg.model.da_model_weights_path = ""
cfg.model.mvp_weights_path = ""

m = cfg.model
side = int(m.gaussians_per_patch ** 0.5)
stride = m.patch_size // side
print(f"  配置: patch={m.patch_size} gpp={m.gaussians_per_patch} "
      f"→ side={side} stride={stride}")
assert side * stride == m.patch_size, "side*stride != patch（官方补丁里的断言）"
cd_ = 3 * (m.gaussians.sh_degree + 1) ** 2
od = 1 * (m.gaussians.opacity_degree + 1) ** 2
pg = 1 + 2 + cd_ + 3 + 4 + od
print(f"  per_gaussian = 1+2+{cd_}+3+4+{od} = {pg}")
print(f"  期望 head 行数 = {m.gaussians_per_patch}×{pg} = {m.gaussians_per_patch*pg}  "
      f"（10 号迁移产物是 1472）")
print(f"  期望 tokenizer 输入 = {m.in_channels}×{m.patch_size}² = "
      f"{m.in_channels*m.patch_size**2}  （10 号迁移产物是 768）")
assert m.gaussians_per_patch * pg == 1472, "head 行数与 10 号产物不符"
assert m.in_channels * m.patch_size ** 2 == 768, "tokenizer 输入与 10 号产物不符"

# 真正构造：走 11 号薄壳（不建 DA3），验 229 键
import importlib.util
spec = importlib.util.spec_from_file_location(
    "kc", os.path.join(fsdir, "11_known_camera_two_expert.py"))
kc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kc)
Model = kc._make_class(repo)
model = Model(cfg)
sd = model.state_dict()
n_all = len(sd)
n_pose = sum(1 for k in sd if k.startswith("pose_regressor"))
n_app = n_all - n_pose
print(f"  构造成功: 总键 {n_all} / pose_regressor {n_pose} / 外观 {n_app}")
print(f"  pose_regressor 属性 = {model.pose_regressor}")
print(f"  实际 head 形状 = {tuple(sd['gaussian_decoder.1.weight'].shape)}")
print(f"  实际 tokenizer = {tuple(sd['image_tokenizer.1.weight'].shape)}")
if n_pose != 0:
    print("  ❌ pose_regressor 未被彻底排除（DA3 会被白跑一遍）")
    raise SystemExit(1)
if n_app != 229:
    print(f"  ❌ 外观分支应为 229 键，实得 {n_app}")
    raise SystemExit(1)
if tuple(sd["gaussian_decoder.1.weight"].shape) != (1472, 1024):
    print(f"  ❌ head 形状 {tuple(sd['gaussian_decoder.1.weight'].shape)} != (1472,1024)")
    raise SystemExit(1)
if tuple(sd["image_tokenizer.1.weight"].shape) != (256, 768):
    print(f"  ❌ tokenizer 形状 {tuple(sd['image_tokenizer.1.weight'].shape)} != (256,768)")
    raise SystemExit(1)
print("  🎉 薄壳构造通过：DA3 已排除，外观 229 键，形状与 10 号迁移产物对齐")

# ── 注册器自检：官方 train.py 用 class_name 字符串取类，薄壳必须能被取到 ──
# 依据 src/commands/train.py::load_model：
#   module_path, class_name = config.model.class_name.rsplit(".", 1)
#   ModelClass = importlib.import_module(module_path).__dict__[class_name]
# 11 号的类是 _make_class() 内部动态生成的，不在任何模块 __dict__ 里，
# 所以必须由 12_register_known_camera_model.py 注册成模块属性。
# 不验这一条，14/15 号跑起来会 ModuleNotFoundError。
spec2 = importlib.util.spec_from_file_location(
    "reg", os.path.join(fsdir, "12_register_known_camera_model.py"))
reg = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(reg)
dotted = reg.register(repo, verbose=False)
module_path, class_name = dotted.rsplit(".", 1)
try:
    Got = importlib.import_module(module_path).__dict__[class_name]
except Exception as e:
    print(f"  ❌ 官方取类路径失败: {type(e).__name__}: {e}")
    raise SystemExit(1)
# 🔴 2026-12-11 实测纠正两处**必然误判**（原实现会无条件失败）：
#
# ① `Got is Model` 必然 False：
#    `register()` 内部会**再调一次** `kc._make_class(repo)`（见 12_register:99），
#    每次执行类定义都创建**新类对象** → 两者是不同实例，`is` 恒为 False，
#    即使实现完全一致。实测：两次 _make_class 后 `A is B = False`。
#    改为比对**行为与关键属性**（同类 + 同基类 + 同方法签名）。
if Got is Model:
    print("  ℹ️  注册器取到的类与直接构造的是同一对象（register 未重新生成）")
else:
    # 不比身份，比「是否同源同构」
    if Got.__name__ != Model.__name__:
        print(f"  ❌ 类名不同: {Got.__name__} vs {Model.__name__}")
        raise SystemExit(1)
    _gb, _mb = Got.__mro__[1], Model.__mro__[1]
    if (_gb.__module__, _gb.__name__) != (_mb.__module__, _mb.__name__):
        print(f"  ❌ 基类不同: {_gb.__module__}.{_gb.__name__} vs {_mb.__module__}.{_mb.__name__}")
        raise SystemExit(1)
    for _m in ("_build_geometry_modules", "forward"):
        if not hasattr(Got, _m):
            print(f"  ❌ 注册的类缺方法 {_m}")
            raise SystemExit(1)

import inspect as _insp
if "pose_regressor = None" not in _insp.getsource(Got._build_geometry_modules):
    print("  ❌ 注册的类没有覆盖 _build_geometry_modules —— DA3 仍会被构造")
    raise SystemExit(1)

# ② 字符串搜 `predict_cameras` 会误判：
#    `forward` 的 **docstring 里就写着「不调 predict_cameras」**，
#    源码字符串包含该词 → 判失败，但实际调用次数为 0（实测复现）。
#    改为 **AST 检查真实调用**（Call 节点），不看字符串/注释/docstring。
import ast as _ast
import textwrap as _tw
# ⚠️ `inspect.getsource` 返回的是**带缩进的方法体**（class 内的相对缩进），
#    直接 ast.parse 会 IndentationError → 必须先 textwrap.dedent。
_src = _tw.dedent(_insp.getsource(Got.forward))
_tree = _ast.parse(_src)
_calls = [n for n in _ast.walk(_tree)
          if isinstance(n, _ast.Call) and isinstance(n.func, _ast.Attribute)
          and n.func.attr == "predict_cameras"]
if _calls:
    print(f"  ❌ 注册的类 forward 真的调用了 predict_cameras {len(_calls)} 次 —— 位姿仍由 DA3 预测")
    raise SystemExit(1)
print(f"  ✅ 注册器自检通过：class_name = {dotted}")
print("     官方 importlib.import_module 能取到，且确认覆盖了 geometry/forward")
PY

# ════════════════════════════════════════════════════════════
echo
hr
echo "🎉 HISI_B200_VERIFY_DONE"
echo
echo "下一步："
echo "  bash yellow_hisi_b200/13_gate_checks.sh   # 迁移产物 + 数据清单 + 自一致 四道硬门"
echo "  bash yellow_hisi_b200/14_smoke_200.sh     # 200 步冒烟（测 s/step 与显存峰值）"
echo
echo "⚠️ 若第 2 节报 arch 不匹配，别改 TORCH_CUDA_ARCH_LIST 硬试 ——"
echo "   那是编译期目标，10.0 是对的；先看 10 号的 nvcc 是否真 >= 12.8。"
