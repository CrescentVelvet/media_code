#!/usr/bin/env bash
# 08_p_env_probe.sh —— 黄区 B200：探「已有 finesplat conda env 能不能直接用」
#
# 🔒 AI 无法接触这台机器。峰哥手动执行，**只贴最后一行 `ENVP:`**。
#
# ════════════════════════════════════════════════════════════════
# 为什么必须探（env 名叫 finesplat ≠ 能用）
# ════════════════════════════════════════════════════════════════
#   `finesplat` env 是**蓝区 FineSplat 路线**建的（走 MVP 仓），
#   本实验走的是 **2Xplat** 路线。两者对 gsplat 的要求**不同**：
#
#   | 项 | FineSplat（MVP） | 2Xplat（本实验） |
#   |---|---|---|
#   | gsplat | 官方 PyPI 版够用 | **必须 QitaoZhao fork** |
#   | 内参梯度 | 不需要 | **必须可导**（offset 布局依赖它） |
#   | arch | sm_90（H100） | **sm_100（B200）** |
#
#   ⚠️ 04_p_gaps 只查了版本号（`EXIST=fp:torch=2.10.0+cu128,gsplat=1.4.0`），
#   **版本号对 ≠ 是 fork ≠ 为 sm_100 编的**。
#
#   🔴 **最阴险的失败模式**：官方 gsplat 也能 `import gsplat` 成功、版本号也显示
#   1.4.0，但 `Ks.grad is None`（内参不参与 autograd）。
#   → 训练**不报错**，但内参永远不动 → offset 分支学不到东西，
#   表现为 PSNR 莫名偏低，**排查成本极高**。
#
# ════════════════════════════════════════════════════════════════
# 本脚本只读：不激活 env、不装包、不改任何文件
# ════════════════════════════════════════════════════════════════
#   用 `$_ENV/bin/python` 直接跑，**不做 conda activate** —— 避免改动当前 shell，
#   也避免激活钩子引入副作用（10/11 号的 env 可能正在被别的终端用）。
#
#   ⚠️ 例外：**真渲一次要占 GPU**（第 5 节，判 sm_100）。
#      跑之前确认有空闲卡；只读前 4 节不需要 GPU。
#      设 `ENVP_SKIP_GPU=1` 可跳过真渲（那就判不出 arch）。
#
# ════════════════════════════════════════════════════════════════
# 用法
# ════════════════════════════════════════════════════════════════
#   bash yellow_hisi_b200/08_p_env_probe.sh
#   # 贴 ENVP: 那一行
#
#   变量：
#     HISI_B200_PROBE_ENV   默认 finesplat（也可探 2xplat）
#     ENVP_SKIP_GPU         1 = 不跑真渲（不占 GPU，但判不出 sm_100）
#     HISI_B200_GPUS        真渲用哪张卡（默认不设，用 cuda:0）
set -o pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MC_DIR="$(dirname "$SCRIPT_DIR")"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/_conda.sh"
LOG="${PROBE_LOG:-/tmp/hisi_b200_envp.log}"
: > "$LOG" 2>/dev/null || LOG="/dev/null"
log() { printf '%s\n' "$*" >> "$LOG" 2>/dev/null; }
log "=== env 复用探测 $(date '+%F %T %Z') ==="

hr() { printf '%s\n' "────────────────────────────────────────────────────────────"; }

echo "🚀 [08_p] 探测已有 conda env 能否复用  $(date '+%Y-%m-%d %H:%M:%S %Z')"
hr
echo "  HEAD    : $(git -C "$MC_DIR" rev-parse HEAD 2>/dev/null || echo FAILED)"
echo "  commit  : $(git -C "$MC_DIR" log --oneline -1 2>/dev/null || echo FAILED)"
hr

ENV_NAME="${HISI_B200_PROBE_ENV:-finesplat}"
SKIP_GPU="${ENVP_SKIP_GPU:-0}"

# ── 定位 env 前缀（**不激活**，只用绝对路径调 python）──
# ⚠️ 不做 conda activate：避免改动当前 shell / 触发激活钩子，
#    也避免与正在用这个 env 的其它终端互相干扰。
ENV_PREFIX=""
# ① 显式指定最优先（探别的 env 时用）
if [ -n "${HISI_B200_PROBE_ENV_PREFIX:-}" ] && [ -x "${HISI_B200_PROBE_ENV_PREFIX}/bin/python" ]; then
    ENV_PREFIX="$HISI_B200_PROBE_ENV_PREFIX"
fi
# ② conda 报出的 envs 目录
if [ -z "$ENV_PREFIX" ] && hq_conda_ensure 2>/dev/null; then
    _base="$(conda info --base 2>/dev/null)"
    for _p in "$_base/envs/$ENV_NAME" "$HOME/miniconda3/envs/$ENV_NAME" \
              "$HOME/anaconda3/envs/$ENV_NAME" /opt/conda/envs/"$ENV_NAME"; do
        if [ -x "$_p/bin/python" ]; then ENV_PREFIX="$_p"; break; fi
    done
fi
# ③ conda env list 里按名字找（覆盖 env 不在默认 envs/ 下的情况）
if [ -z "$ENV_PREFIX" ] && hq_conda_ensure 2>/dev/null; then
    _p=$(conda env list 2>/dev/null | awk -v n="$ENV_NAME" '$1==n{print $NF; exit}')
    [ -n "$_p" ] && [ -x "$_p/bin/python" ] && ENV_PREFIX="$_p"
fi
if [ -z "$ENV_PREFIX" ]; then
    echo "ENVP: FAIL=no_env  NAME=$ENV_NAME  （设 HISI_B200_PROBE_ENV=别的名字再试）"
    log "找不到 env 前缀"
    exit 0
fi
echo "  ENV_NAME  : $ENV_NAME"
echo "  ENV_PREFIX: $ENV_PREFIX"
PYBIN="$ENV_PREFIX/bin/python"
echo "  python    : $("$PYBIN" -V 2>&1)"
[ "$SKIP_GPU" = "1" ] && echo "  ⚠️ ENVP_SKIP_GPU=1 → 不跑真渲（判不出 sm_100）"
echo

# ════════════════════════════════════════════════════════════
# 主体：一次 python 跑完五项判定，输出键值对供 shell 组短码
# ════════════════════════════════════════════════════════════
_RES=$("$PYBIN" - "$SKIP_GPU" "$LOG" 2>>"$LOG" <<'PY'
import json, os, subprocess, sys

skip_gpu = sys.argv[1] == "1"
logf = sys.argv[2] if len(sys.argv) > 2 else "/dev/null"
R = {}          # 结果键值
def out(k, v):
    R[k] = v
    print(f"@@{k}={v}", flush=True)

# ── 1. torch / torchvision / numpy / python 版本 ──
# ⚠️ torchvision 必须查：10 号会装 torchvision==0.25.0，若 env 里是别的版本，
#    pip 替换它会**连带拉新的 torch** → gsplat 的 .so 链着 torch ABI，
#    torch 一换就崩（2026-12-11 补这个盲区）。
try:
    import torch
    out("TORCH", torch.__version__)
    out("TCUDA", torch.version.cuda or "none")
    out("PY", sys.version.split()[0])
    out("TARCH", ",".join(torch.cuda.get_arch_list()) if torch.cuda.is_available() else "?")
except Exception as e:
    out("TORCH", f"ERR:{type(e).__name__}")
    out("TCUDA", "none")
    out("PY", sys.version.split()[0])
    out("TARCH", "?")
try:
    import torchvision
    out("TV", torchvision.__version__)
except Exception as e:
    out("TV", f"ERR:{type(e).__name__}")
try:
    import numpy
    out("NP", numpy.__version__)
except Exception as e:
    out("NP", f"ERR:{type(e).__name__}")

# ── 2. gsplat 版本 + 安装来源 ──
gsplat_ok = False
try:
    import gsplat
    out("GSPLAT", getattr(gsplat, "__version__", "?"))
    gp = os.path.dirname(os.path.abspath(gsplat.__file__))
    out("GPATH", gp)
    # 判来源：fork 装出来的目录里通常有 .git 或 dist-info 带 direct_url
    du = None
    for d in os.listdir(os.path.dirname(gp)):
        if d.startswith("gsplat-") and d.endswith(".dist-info"):
            p = os.path.join(os.path.dirname(gp), d, "direct_url.json")
            if os.path.isfile(p):
                try:
                    du = json.load(open(p, encoding="utf-8"))
                except Exception:
                    pass
    if du:
        url = du.get("url", "")
        out("GSRC", "fork" if "QitaoZhao" in url else ("pypi" if "pypi" in url or url.startswith("file") is False else "local"))
        out("GURL", url[:110])
    else:
        out("GSRC", "unknown")
        out("GURL", "")
    gsplat_ok = True
except Exception as e:
    out("GSPLAT", f"ERR:{type(e).__name__}")
    out("GSRC", "none")
    out("GURL", "")

# ── 3. API 形状：rasterization 必须有 render_mode / rasterize_mode ──
fork_sig = False
if gsplat_ok:
    try:
        import inspect
        from gsplat import rasterization
        sig = set(inspect.signature(rasterization).parameters)
        need = {"render_mode", "rasterize_mode", "sh_degree", "near_plane", "far_plane"}
        miss = need - sig
        out("SIGMISS", ",".join(sorted(miss)) if miss else "none")
        out("SIGN", str(len(sig)))
        fork_sig = not miss
    except Exception as e:
        out("SIGMISS", f"ERR:{type(e).__name__}")
        out("SIGN", "0")
else:
    out("SIGMISS", "nogsplat")
    out("SIGN", "0")

# ── 4. 2Xplat 依赖是否齐（缺了要补，但补是 pip install 的事，不是重编）──
REQ = {
    "omegaconf": "2.1.1", "einops": None, "torchmetrics": None, "datasets": "2.14.5",
    "rich": None, "wandb": "0.28.1", "cv2": None, "easydict": "1.13", "lpips": "0.1.4",
    "jaxtyping": "0.3.1", "skimage": None, "numpy": "1.26.4", "addict": "2.4.0",
    "sklearn": None, "tqdm": None, "transformers": None, "yaml": None, "plyfile": None,
    "PIL": None, "imageio": None, "huggingface_hub": None,
}
miss_dep, ver_note = [], []
for mod, want in REQ.items():
    try:
        m = __import__(mod)
        got = getattr(m, "__version__", "?")
        if want and got != "?" and not got.startswith(want):
            ver_note.append(f"{mod}:{got}!={want}")
    except Exception:
        miss_dep.append(mod)
out("DEPMISS", ",".join(miss_dep) if miss_dep else "none")
out("DEPVER", ",".join(ver_note[:6]) if ver_note else "none")

# ── 5. 真渲一次 + 内参梯度（判 sm_100 与 fork 的真判据）──
#    ⚠️ 这是**唯一能判出 sm_100 的办法**：import 成功不代表 kernel 能跑，
#    arch 不匹配要到真调 kernel 才报 `no kernel image available`。
gpu_ok = False
intrin_grad = False
arch_err = ""
if skip_gpu:
    out("GPU", "skipped")
    out("IGRAD", "skipped")
    out("ARCHERR", "")
else:
    try:
        if not torch.cuda.is_available():
            out("GPU", "nocuda")
            out("IGRAD", "n/a")
            out("ARCHERR", "torch.cuda 不可用")
        else:
            dev = "cuda"
            cap = torch.cuda.get_device_capability(0)
            out("CCAP", f"{cap[0]}.{cap[1]}")
            from gsplat import rasterization
            N = 4096
            torch.manual_seed(0)
            means = torch.randn(N, 3, device=dev) * 0.5
            quats = torch.randn(N, 4, device=dev)
            quats = quats / quats.norm(dim=-1, keepdim=True)
            scales = torch.rand(N, 3, device=dev) * 0.05 + 0.01
            opacities = torch.rand(N, device=dev) * 0.5 + 0.5
            colors = torch.rand(N, 3, device=dev)
            W = H = 448
            viewmats = torch.eye(4, device=dev)[None]
            viewmats[0, 2, 3] = 3.0
            Ks = torch.tensor([[[300.0, 0.0, 224.0], [0.0, 300.0, 224.0], [0.0, 0.0, 1.0]]],
                              device=dev, requires_grad=True)
            o, a, info = rasterization(
                means=means, quats=quats, scales=scales, opacities=opacities, colors=colors,
                viewmats=viewmats, Ks=Ks, width=W, height=H,
                render_mode="RGB", sh_degree=None, near_plane=0.01, far_plane=1e6,
                packed=True, rasterize_mode="classic",
            )
            fin = torch.isfinite(o).all().item()
            out("GPU", "ok" if fin else "nonfinite")
            gpu_ok = fin
            o.mean().backward()
            if Ks.grad is None:
                out("IGRAD", "NONE")
            else:
                g = Ks.grad
                gf = torch.isfinite(g).all().item()
                out("IGRAD", "ok" if gf else "nonfinite")
                out("IGMAX", f"{g.abs().max().item():.3e}")
                intrin_grad = gf
            out("ARCHERR", "")
    except TypeError as e:
        out("GPU", "typeerr")
        out("IGRAD", "n/a")
        out("ARCHERR", f"TypeError:{str(e)[:90]}")
    except RuntimeError as e:
        msg = str(e)
        if "no kernel image" in msg or "invalid device function" in msg:
            out("GPU", "ARCH")
            out("ARCHERR", "no kernel image（**不是为 sm_100 编的**）")
        elif "out of memory" in msg.lower():
            out("GPU", "OOM")
            out("ARCHERR", "显存不足（换张卡或设 HISI_B200_GPUS）")
        else:
            out("GPU", "runerr")
            out("ARCHERR", msg[:110])
        out("IGRAD", "n/a")
    except Exception as e:
        out("GPU", f"err:{type(e).__name__}")
        out("IGRAD", "n/a")
        out("ARCHERR", f"{type(e).__name__}:{str(e)[:90]}")

# ── 结论 ──
# 三个必须同时成立才能「直接用」：
#   a) gsplat 是 fork（签名齐 + 内参可导）
#   b) kernel 真能在 sm_100 上跑（没 no kernel image）
#   c) 依赖齐（缺的能 pip 补，不算致命）
gsplat_ver = R.get("GSPLAT", "")
if not gsplat_ok:
    verdict = "REBUILD"          # 没 gsplat，等于要从零
    why = "env 里没有 gsplat"
elif not fork_sig:
    verdict = "CLONE_REBUILD_GSPLAT"
    why = f"rasterization 缺参数 {R.get('SIGMISS')} —— 是官方 gsplat，不是 QitaoZhao fork"
elif R.get("GPU") == "skipped":
    verdict = "CLONE_REBUILD_GSPLAT"
    why = "签名像 fork，但没跑真渲（判不出 sm_100 与内参梯度）"
elif R.get("GPU") == "ARCH":
    verdict = "CLONE_REBUILD_GSPLAT"
    why = "kernel 不是为 sm_100 编的（no kernel image）"
elif R.get("IGRAD") != "ok":
    verdict = "CLONE_REBUILD_GSPLAT"
    why = "内参无梯度 —— 不是 intrinsic-gradient fork"
elif R.get("DEPMISS") not in ("none", ""):
    verdict = "CLONE_AND_PIP"
    why = f"gsplat 与 arch 都没问题，但缺依赖 {R.get('DEPMISS')}（pip 能补）"
else:
    verdict = "REUSE"
    why = "gsplat 是 fork + sm_100 可跑 + 内参可导 + 依赖齐"

out("VERDICT", verdict)
out("WHY", why[:150])
PY
)

# ── 解析 @@KEY=VALUE ──
# ⚠️ 必须剥掉 \r 与换行：python 的 stdout 若带 CRLF（本机 Windows 自测时出现），
#    \r 会留在值里 → 短码被拆成多行（2026-12-11 自测踩到）。
#    黄区是 Linux 不会有，但防御成本极低。
declare -A K
while IFS= read -r _l; do
    _l="${_l%$'\r'}"                       # 剥 CR
    case "$_l" in
        @@*)
            _kv="${_l#@@}"; _k="${_kv%%=*}"; _v="${_kv#*=}"
            _v="${_v//$'\n'/ }"             # 换行折成空格
            _v="${_v//$'\r'/}"              # 再保险
            K["$_k"]="$_v"
            ;;
    esac
done <<< "$_RES"

# 详细打印（给人看）
echo "## 1. torch / python"
echo "  python     : ${K[PY]:-?}"
echo "  torch      : ${K[TORCH]:-?}  (cuda ${K[TCUDA]:-?})"
echo "  torchvision: ${K[TV]:-?}  ⚠️ 10 号要 0.25.0，不同则 pip 会连带换 torch"
echo "  numpy      : ${K[NP]:-?}  （2Xplat 钉死 1.26.4）"
echo "  arch list  : ${K[TARCH]:-?}"
echo "  cc         : ${K[CCAP]:-?}"
echo
echo "## 2. gsplat"
echo "  版本     : ${K[GSPLAT]:-?}"
echo "  来源     : ${K[GSRC]:-?}  ${K[GURL]:-}"
echo "  签名参数 : ${K[SIGN]:-?} 个，缺 ${K[SIGMISS]:-?}"
echo
echo "## 3. 依赖（缺了能 pip 补，不是重编）"
echo "  缺       : ${K[DEPMISS]:-?}"
echo "  版本不符 : ${K[DEPVER]:-?}"
echo
echo "## 4. 真渲 + 内参梯度（判 sm_100 与 fork 的真判据）"
echo "  真渲     : ${K[GPU]:-?}"
echo "  内参梯度 : ${K[IGRAD]:-?}  ${K[IGMAX]:-}"
[ -n "${K[ARCHERR]:-}" ] && echo "  错误     : ${K[ARCHERR]}"
echo
echo "## 5. 结论"
echo "  ${K[VERDICT]:-?}"
echo "  理由: ${K[WHY]:-?}"
hr

# ── 唯一一行短码 ──
_v() { printf '%s' "${K[$1]:-?}"; }
_short() { printf '%s' "$1" | tr ',' ' ' | cut -c1-60; }
echo "ENVP: ENV=$ENV_NAME V=$(_v VERDICT) T=$(_v TORCH) TV=$(_v TV) NP=$(_v NP) TC=$(_v TCUDA) G=$(_v GSPLAT) SRC=$(_v GSRC) SIGMISS=$(_short "$(_v SIGMISS)") GPU=$(_v GPU) IGRAD=$(_v IGRAD) DEPMISS=$(_short "$(_v DEPMISS)") WHY=$(printf '%s' "$(_v WHY)" | tr ' ' '_' | cut -c1-110)"
log "ENVP 行已输出"

# ── 下一步建议 ──
echo
case "${K[VERDICT]:-}" in
  REUSE)
    echo "✅ **可以直接用** $ENV_NAME env："
    echo "   HISI_B200_CONDA_ENV=$ENV_NAME bash yellow_hisi_b200/12_verify_env.sh"
    echo "   → 跳过 10 号的建 env 与编 gsplat（省 10~40 分钟 + torch 3GB）"
    echo "   ⚠️ 但 10 号还会做别的（CUDA Toolkit / 补丁 / 冒烟 import），"
    echo "      若 12 号直接过，那些都可以跳过"
    ;;
  CLONE_REBUILD_GSPLAT)
    echo "⚠️ **torch 与依赖可复用，但 gsplat 必须重编**（sm_100 + fork 双重要求）："
    echo "   conda create --clone $ENV_NAME -n 2xplat   # 省掉 torch 3GB 与依赖安装"
    echo "   然后跑 10 号（它会自动 pip uninstall -y gsplat 并从本地 fork 重编）"
    echo "   → 只编 gsplat 一个包（10~40 分钟），比从零建环境快得多"
    ;;
  CLONE_AND_PIP)
    echo "🟢 **gsplat 与 arch 都没问题，只缺依赖 —— 最快的路**："
    echo "   ⚠️ **不要跑 10 号**！它会无条件 \`pip install torch==... torchvision==0.25.0\`，"
    echo "      若 torchvision 版本不同会连带换 torch → gsplat 的 .so 链着 torch ABI，"
    echo "      torch 一换就崩（那个 gsplat 是 fork + sm_100 编好的，别毁掉它）"
    echo
    echo "   直接补依赖（钉死 2Xplat 要求的版本，且**不许动 torch/torchvision/numpy**）："
    echo "     conda activate $ENV_NAME"
    echo "     pip install --no-deps datasets==2.14.5 plyfile"
    echo "     pip install 'opencv-python==4.7.0.72' 'opencv-python-headless==4.7.0.72'"
    echo "     # ⚠️ --no-deps 是关键：不让 pip 顺手升级 numpy / 拉新 torch"
    echo
    echo "   然后直接验证（跳过 10 号）："
    echo "     HISI_B200_CONDA_ENV=$ENV_NAME bash yellow_hisi_b200/12_verify_env.sh"
    echo
    echo "   省下：conda 建 env + torch 3GB 下载 + gsplat 编译 ≈ 25~55 分钟"
    ;;
  REBUILD)
    echo "🔴 **这个 env 没有 gsplat，等于要从零建**："
    echo "   bash yellow_hisi_b200/10b_setup_env_from_scratch.sh   # ⛔ 已废弃，仅在必须从零建时参考"
    ;;
esac
echo
echo "详细日志: $LOG"
