"""本机环境能力探针：逐个验证评测真正依赖的接口。

不只看"能 import"，而是验到「fork 的 sh_degree_opacity 分支真的被调用」这一层。
"""
import inspect
import sys

import torch

print("=" * 60)
print("torch     ", torch.__version__, "| cuda", torch.version.cuda)
print("cuda avail", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device    ", torch.cuda.get_device_name(0),
          "| cap", torch.cuda.get_device_capability())

# ---- 1. gsplat 必须是 MVP/rendering_cuda 那份 fork ----
import gsplat
from gsplat import rasterization
print("gsplat    ", gsplat.__version__)
print("gsplat loc", gsplat.__file__)
sig = inspect.signature(rasterization).parameters
has_sdo = "sh_degree_opacity" in sig
print("rasterization(sh_degree_opacity=...) ->", has_sdo)
if not has_sdo:
    print("PROBE_FAIL: gsplat 不是 MVP 的 fork（缺 sh_degree_opacity）")
    sys.exit(1)

# ---- 2. sh_cuda：MVP 的 mvp.py 用 `from sh_cuda.mvp_cuda import`，---
# ----    这要求 MVP 仓根在 sys.path 上（服务器也是靠 cwd=MVP 根） ----
sys.path.insert(0, "/mnt/c/code/MVP")
try:
    from sh_cuda.mvp_cuda import spherical_harmonics_opacity as sho
    print("sh_cuda   OK:", sho)
except Exception as e:
    print("sh_cuda   FAIL:", type(e).__name__, e)
    sys.exit(1)

# ---- 3. 真跑一次 sh_degree_opacity 分支（1-a 配置是 opacity_degree=0）----
try:
    N = 8
    dirs = torch.randn(N, 3, device="cuda")
    # opacity 形状 (N, (d+1)^2, 1)，d=0 → (N,1,1)
    op = torch.randn(N, 1, 1, device="cuda")
    out = sho(0, dirs, op)
    print("sho(degree=0) ->", tuple(out.shape), "finite:",
          bool(torch.isfinite(out).all()))
except Exception as e:
    print("sho       FAIL:", type(e).__name__, e)
    sys.exit(1)

# ---- 4. 模型能否构建（需要 yaml 与 MVP 仓在 sys.path）----
try:
    from omegaconf import OmegaConf
    from easydict import EasyDict as edict
    import importlib
    cfg_path = ("/mnt/c/code/media_code/finesplat/configs/stage1/"
                "app_backbone_pretrain.server.yaml")
    cfg = OmegaConf.load(cfg_path)
    if "inference" in cfg:
        print("MODEL_WARN: 配置含 inference 段，评测会走错分支")
    mcfg = edict(OmegaConf.to_container(cfg, resolve=True))
    mod, cls = mcfg.model.class_name.rsplit(".", 1)
    Model = importlib.import_module(mod).__dict__[cls]
    model = Model(mcfg)
    n = sum(p.numel() for p in model.parameters())
    print("model     ", mcfg.model.class_name, "| params", n,
          "| state_dict keys", len(model.state_dict()))
    a2, a3 = model.attention2, model.attention3
    print("prope grid stage2", (a2.patches_x, a2.patches_y),
          "stage3", (a3.patches_x, a3.patches_y))
except Exception as e:
    import traceback
    traceback.print_exc()
    print("model     FAIL:", type(e).__name__, e)
    sys.exit(1)

print("=" * 60)
print("PROBE_ALL_OK")
