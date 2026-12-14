#!/usr/bin/env bash
# 蓝区 mvp env 体检（verify-only，缺项即失败，**不做任何安装/修复**；修复另设步骤）。
#
# 在服务器上跑（login node 可做 CPU 检查；GPU 检查需 srun/sbatch 拿卡）：
#   bash /data/00950754/code/media_code/canada_h100/53_mvp_env_verify.sh            # CPU 部分
#   srun --gpus=1 --pty bash .../53_mvp_env_verify.sh --gpu                          # 含 GPU 最小渲染/反向
#
# 检查项（对应 finesplat/ADAPT_UE_PORTRAIT_448.md §6.0a 53 行，GPT 复审问题 2 已并入）：
#   1. python / torch（版本+CUDA）/ omegaconf / cv2 / easydict / einops / torchvision / lpips
#   2. 定制 gsplat fork：rasterization 签名必须含 sh_degree_opacity（model/mvp.py:96 依赖），
#      普通 gsplat 能 import 不代表该接口可用 → 显式断言签名
#   3. sh_cuda CUDA 扩展：from sh_cuda.mvp_cuda import spherical_harmonics_opacity（model/mvp.py:25）
#   4. 训练数据链 import：from data import get_train_data_loader（train_stage3.py 真实入口）
#   5. VGG 感知损失权重 ./imagenet-vgg-verydeep-19.mat（model/loss.py:37 按 CWD 相对路径，
#      大小必须 = 534904783）
#   6. 评测依赖 lpips（metric_utils.py:45）
#   7. A1 臂 DL3DV 数据链：清单 data/dl3dv_train.txt（10347 行）与数据根存在
#   8. GPU 部分（--gpu）：torch.cuda 可见性 + 定制 rasterization 最小前向/反向
#
# 退出码：0 全部通过；1 有缺项；2 环境/参数错误。
set -uo pipefail

REPO="${MVP_REPO:-/data/00950754/repos/MVP}"
ENV_PY="${MVP_ENV_PY:-/data/00950754/envs/mvp/bin/python}"
DL3DV_LIST="${DL3DV_LIST:-$REPO/data/dl3dv_train.txt}"
DL3DV_ROOT="${DL3DV_ROOT:-/data/sata/00950754/dl3dv/dl3dv_480_fs/train}"
export MVP_REPO="$REPO" DL3DV_LIST DL3DV_ROOT
VGG_MAT_SIZE=534904783
NEED_GPU=0

for a in "$@"; do
  case "$a" in
    --gpu) NEED_GPU=1 ;;
    -h|--help) awk 'NR>1 { if ($0 !~ /^#/) exit; sub(/^# ?/, ""); print }' "$0"; exit 0 ;;
    *) echo "未知参数：$a" >&2; exit 2 ;;
  esac
done

die() { echo "❌ $1" >&2; exit "${2:-1}"; }

echo "🚀 [53] mvp env 体检（verify-only）"
echo "  📁 repo: $REPO"
echo "  🐍 env:  $ENV_PY"

cd "$REPO" || die "repo 不存在：$REPO" 2
echo "  📌 repo HEAD: $(git rev-parse HEAD 2>/dev/null || echo '非 git 仓')"
echo "  📌 repo 状态: $(git status --porcelain 2>/dev/null | head -5 || true)（应为空=干净）"
[ -x "$ENV_PY" ] || die "env python 不存在或不可执行：$ENV_PY" 2

GPU_FLAG="$NEED_GPU" "$ENV_PY" - <<'PYEOF'
import inspect
import os
import sys

REPO = os.environ.get("MVP_REPO", "/data/00950754/repos/MVP")
NEED_GPU = os.environ.get("GPU_FLAG", "0") == "1"
VGG_MAT_SIZE = 534904783

sys.path.insert(0, REPO)
os.chdir(REPO)  # loss.py:37 按 CWD 相对路径找 .mat

fails = []

def check(name, fn):
    try:
        detail = fn()
        print(f"  ✅ {name}: {detail}")
    except Exception as e:
        print(f"  ❌ {name}: {type(e).__name__}: {e}")
        fails.append(name)

def _torch():
    import torch
    return f"{torch.__version__} cuda={torch.version.cuda} avail={torch.cuda.is_available()} n={torch.cuda.device_count()}"

def _gsplat_sig():
    import gsplat
    from gsplat import rasterization
    sig = inspect.signature(rasterization)
    assert "sh_degree_opacity" in sig.parameters, \
        f"签名缺 sh_degree_opacity（普通 gsplat，非定制 fork）：{sorted(sig.parameters)[:8]}..."
    return gsplat.__file__

def _sh_cuda():
    from sh_cuda.mvp_cuda import spherical_harmonics_opacity  # noqa: F401
    return "spherical_harmonics_opacity import ok"

def _data_entry():
    from data import get_train_data_loader  # noqa: F401
    return "data.get_train_data_loader import ok（train_stage3.py 真实入口）"

def _vgg():
    p = os.path.join(REPO, "imagenet-vgg-verydeep-19.mat")
    sz = os.path.getsize(p) if os.path.exists(p) else -1
    assert sz == VGG_MAT_SIZE, f"{p} 大小 {sz} ≠ {VGG_MAT_SIZE}"
    return f"{p} ({sz} bytes)"

def _lpips():
    import lpips
    from importlib.metadata import version
    from lpips import LPIPS  # noqa: F401  # 真实用到的只有 LPIPS class（metric_utils.py:45）
    try:
        v = version("lpips")
    except Exception:
        v = "unknown"  # lpips 0.1.4 不暴露 __version__，别用属性探测
    return f"lpips {v}, LPIPS class ok"

def _dl3dv():
    lst = os.environ.get("DL3DV_LIST")
    root = os.environ.get("DL3DV_ROOT")
    n = sum(1 for _ in open(lst))
    assert os.path.isdir(root), f"DL3DV 数据根不存在：{root}"
    assert n > 0, f"清单为空：{lst}"
    return f"{lst} {n} 行；数据根存在"

def _mods():
    for m in ("omegaconf", "cv2", "easydict", "einops", "torchvision", "PIL"):
        __import__(m)
    return "omegaconf/cv2/easydict/einops/torchvision/PIL ok"

def _gpu_render():
    import torch
    assert torch.cuda.is_available(), "无可用 GPU（login node 请加 --gpu 经 srun 拿卡）"
    from gsplat import rasterization
    dev = torch.device("cuda")
    N, C = 8, 1
    sh_degree, sh_degree_opacity = 1, 2
    K, K_op = (sh_degree + 1) ** 2, (sh_degree_opacity + 1) ** 2
    xyz = torch.randn(N, 3, device=dev) * 0.5
    xyz.requires_grad_(True)
    rot = torch.nn.functional.normalize(torch.randn(N, 4, device=dev), dim=-1)
    scale = torch.rand(N, 3, device=dev) * 0.05 + 0.01
    opacity = torch.rand(N, K_op, 1, device=dev) * 0.5
    feature = torch.rand(N, K, 3, device=dev) * 0.5
    w2c = torch.eye(4, device=dev).unsqueeze(0).repeat(C, 1, 1)
    w2c[:, 2, 3] = 3.0  # 相机退后 3 米看向原点
    intr = torch.zeros(C, 3, 3, device=dev)
    intr[:, 0, 0] = intr[:, 1, 1] = 300.0
    intr[:, 0, 2] = intr[:, 1, 2] = 128.0
    intr[:, 2, 2] = 1.0
    bg = torch.ones(C, 3, device=dev)
    out, _, _ = rasterization(xyz, rot, scale, opacity, feature, w2c, intr, 256, 256,
                              sh_degree=sh_degree, sh_degree_opacity=sh_degree_opacity,
                              near_plane=0.01, far_plane=1e6, packed=False,
                              absgrad=False, sparse_grad=False, render_mode="RGB",
                              backgrounds=bg, rasterize_mode="classic")
    assert out.shape == (C, 256, 256, 3), out.shape
    loss = out.sum()
    loss.backward()
    assert xyz.grad is not None and torch.isfinite(xyz.grad).all(), "反向梯度缺失或含非有限值"
    return f"fwd (C,256,256,3) + bwd ok（sh_degree_opacity={sh_degree_opacity}）"

print("== 基础模块 ==")
check("python", lambda: sys.version.split()[0])
check("torch", _torch)
check("基础模块", _mods)
print("== 定制扩展 ==")
check("gsplat 定制签名", _gsplat_sig)
check("sh_cuda 扩展", _sh_cuda)
print("== 训练/评测依赖 ==")
check("训练入口 import", _data_entry)
check("VGG .mat", _vgg)
check("lpips", _lpips)
check("DL3DV 数据链", _dl3dv)
print("== GPU 渲染 ==")
check("GPU 最小渲染/反向", _gpu_render)

if NEED_GPU and not __import__("torch").cuda.is_available():
    fails.append("--gpu 指定但无可用 GPU")

if fails:
    print(f"\n❌ {len(fails)} 项失败：{fails}")
    sys.exit(1)
print("\n🎉 mvp env 体检全部通过")
PYEOF

RC=$?
if [ "$RC" -ne 0 ]; then
  echo "❌ 体检未通过（verify-only，未做任何改动）。缺什么修什么，修复另设步骤。" >&2
  exit 1
fi
echo "🎉 [53] done."
exit 0
