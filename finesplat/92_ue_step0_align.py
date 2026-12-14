#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""92 号：阶段 0-f Step-0 对齐（**硬门**：不过这里，后面全部无意义）。

方案 `finesplat/ADAPT_UE_PORTRAIT_448.md` §9.1 的 0-f / §9.2 第 1~2 条。

## 为什么不能照文档字面写「迁移前后 PSNR 差 <0.01 dB」

§9.1 的原话是「同一 case 的渲染 PSNR 与迁移前逐位或近似（差 <0.01 dB）」。**这句话
在当前设置下不可执行**，原因不是懒得实现，而是迁移把结构一起改了：

| | 迁移前 | 迁移后 |
|---|---|---|
| patch / gpp | p4 / gpp4 | p8 / gpp64 |
| 高斯头形状 | `(92, 1024)` | `(1472, 1024)` |
| tokenizer | `(256, 192)` | `(256, 768)` |

两者**不是同一个函数**，输出不可能相等；拿「差 <0.01 dB」当门槛，只会逼人放宽到
「看着差不多」，那就等于没门槛。真正要回答的是两个不同的问题，必须分开量：

**G1（硬门）链有没有接错。** 判据不是「像不像」，而是**同一份权重、两个实现必须出同一个数**：
把 10 号迁移产物分别装进 FineSplat 的 `Stage1Model` 与 2Xplat 的 `KnownCameraTwoExpert`
薄壳（即正式训练入口），同一输入、同一预处理、同一相机，渲染必须逐位接近。
两边不等 → 说明 shell 的接线（GT 相机注入、归一化次数、preprocess）有问题，
**这才是「链没接错」的唯一硬证据**。

**G2（不设涨点要求）迁移造成了多少变化。** 用官方权重在**同样的 448 输入**上跑一遍作参照
（官方权重是 p4/gpp4 结构，在 448 上照样能跑），得到 `Δ = PSNR(迁移) − PSNR(官方)`。
⚠️ 这个 Δ 是「迁移 + 结构变化（p4→p8）+ 官方权重本为 224 训练」的**合计差**，
**不是纯迁移损失**——纯迁移损失无法单独分离，因为不存在「p8 结构的未迁移权重」。
报告里必须这样标注，不许写成「迁移损失 X dB」。

因此本脚本跑四个臂（同一 case、同一视角、同一预处理）：

    T0  官方权重 + p4/gpp4 @ 224 输入   ← 官方原生口径，sanity：确认我们复现了官方行为
    T1  官方权重 + p4/gpp4 @ 448 输入   ← 「迁移前」在目标分辨率下的参照
    T3  迁移权重 + p8/gpp64 @ 448 输入  ← FineSplat 实现
    T2  迁移权重 + p8/gpp64 @ 448 输入  ← 2Xplat 正式训练入口（**必须与 T3 同数**）

## 判据

| 门 | 条件 | 不过怎么办 |
|---|---|---|
| **G1** | `abs(PSNR(T2) − PSNR(T3)) < 0.01 dB` 且逐像素 `max|Δ| < 1e-3` | 停。查归一化次数（`_shared_scene_normalization` 只做一次）、相机是否真被 GT 注入、preprocess 是否同一函数 |
| **G2** | 几何不崩：迁移权重的高斯 scale/opacity/半径分布不坍缩，且 T3 的 PSNR 不低于 T1 太多（默认门 `−3.0 dB`，只用来看「有没有把几何弄坏」，不是涨点要求） | 停。先查 `scale_bias`（p8/gpp64 应为 −6.9，不是官方的 −5.5137）与 10 号是否误缩放 |
| **G3** | T0 只报数，不设阈值（官方 224 数字没有本机可比的服务器口径） | 仅记录，供人工判断 |

## 用法

    python finesplat/92_ue_step0_align.py \\
        --migrated /data/00950754/model/finesplat/train/stage1_448_p8_gpp64_ue.pt \\
        --official /data/00950754/model/finesplat/train/stage1_224res.pt \\
        --data-root /data/00950754/datasets/ue_20261208_91 \\
        --views /data/00950754/datasets/ue_20261208_91/ue_eval_views.json \\
        --cfg finesplat/configs/stage1/exp448_p8_gpp64_2xplat.yaml \\
        --out ~/output/ue_step0_align.json

    # 只跑一个 case 冒烟（默认跑全部 4 个 Cooper case）
    python finesplat/92_ue_step0_align.py ... --max-cases 1

## 本机可验证的部分

迁移数学、相机归一化、四臂的键对齐检查都能在 CPU 上自检（`--dry-check`），
**不需要 GPU**：它只加载权重 + 建模型 + 比对 state_dict 键，不跑前向。
真正的渲染必须在有 GPU 的机器上跑。

## 纪律

- 不改官方仓任何文件（与 11 号同一约束）。
- 不写训练、不写 ckpt、只在 `--out` 落一份 json + 可选渲染图。
- 失败即非零退出，不静默降级（`BAD：只 warn 不 fail` 是 55 号踩过的坑）。
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# 两仓路径的**唯一来源**（由 main 在解析 CLI 后写入；工具函数只读）
_REPOS = {"finesplat": "", "2xplat": ""}


def _finesplat_repo() -> str:
    """FineSplat 仓根。评测侧预处理与 `GeometryBackbone` 都固定取这一仓。

    见 `prepare_arm_inputs` 的注释：两仓同名函数不同，动态解析会踩空/类型不符。
    """
    if not _REPOS["finesplat"]:
        raise RuntimeError("FineSplat 仓路径未设置（应在 main 里写入 _REPOS）")
    return _REPOS["finesplat"]


# 与 10 号保持一致（迁移产物的结构常量）
PER_GAUSS = 23          # depth 1 + offset 2 + feature 12 + scale 3 + rot 4 + opacity 1
COLOR_DIM = 12          # 3 * (sh_degree+1)^2, sh_degree=1


# --------------------------------------------------------------------------- #
# 小工具
# --------------------------------------------------------------------------- #
def _import_file(name: str, path: str):
    """数字开头的文件名不能普通 import，用 importlib 加载。"""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"缺 {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """全图 PSNR（[0,1] 浮点，覆盖 H×W×3）。与 §4.2 第 6 条同式。"""
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 0.0:
        return float("inf")
    return -10.0 * np.log10(mse)


def _pct(vals, p):
    vs = sorted(float(v) for v in vals)
    if not vs:
        return None
    i = min(max(int(len(vs) * p), 0), len(vs) - 1)
    return round(vs[i], 6)


# --------------------------------------------------------------------------- #
# 数据层：复刻官方 cover 预处理（§4.2 第 5 条 / §6.2）
# --------------------------------------------------------------------------- #
def _read_rgb(path: str):
    from PIL import Image
    with Image.open(path) as im:
        return im.convert("RGB")


def prepare_arm_inputs(case_dir: str, files: list, resize: int, intr0: np.ndarray):
    """返回 (images (V,3,H,W) float32, fxfycxcy (V,4))，走官方 cover 口径。

    ## 预处理**必须固定用 FineSplat 的那一份**（不再按 sys.path 动态解析）

    两仓的同名函数**签名和返回类型都不同**（已实测）：

    | | FineSplat `dataset_utils.py:81` | 2Xplat `dataset_utils.py` |
    |---|---|---|
    | 函数名 | `_prepare_image_and_intrinsics` | **没有这个函数**（只有 `_load_frame_image_and_intrinsics`） |
    | 返回图像 | `torch.Tensor` CHW | `PIL.Image`（`_resize_to_cover` 直接返回 PIL） |
    | `resize_mode` | 支持 `lanczos`/`bilinear_antialias` | 无此参数 |

    ⚠️ 如果按 `sys.path` 动态解析，而 2Xplat 仓已经插到最前面（`build_2xplat` 里
    `sys.path.insert(0, repo)`），这里会 **ImportError**（2Xplat 没有该函数）；
    即便有，返回 PIL 也会让 `torch.stack` 直接失败。

    ∴ 本脚本的**评测侧预处理固定走 FineSplat**：它是官方 `Stage1Model` 的评测路径，
    也是 §4.2 口径 5 指定的那一个（`_resize_to_cover` + `_center_square_crop`）。
    四个臂**共用同一份预处理**，这正是 G1「同输入」的前提。
    """
    import torch

    fs = _finesplat_repo()
    mod = _import_file("_fs_dataset_utils",
                       os.path.join(fs, "src", "utils", "dataset_utils.py"))
    _prepare = mod._prepare_image_and_intrinsics

    imgs, intrs = [], []
    for fn in files:
        p = os.path.join(case_dir, fn.replace("/", os.sep))
        im = _read_rgb(p)
        # square_crop=True：cover 到 >= resize 后中心裁成 resize²
        t, k = _prepare(im, intr0.copy(), resize, resize, True, "lanczos")
        imgs.append(t)
        intrs.append(k)
    return torch.stack(imgs, 0).float(), torch.from_numpy(np.asarray(intrs, dtype=np.float32))


def prepare_gt(files: list, case_dir: str, score_size: int):
    """GT 从原图**独立**缩到 score_size²，与输入缩放路径分离。"""
    import torch
    from PIL import Image
    out = []
    for fn in files:
        p = os.path.join(case_dir, fn.replace("/", os.sep))
        im = _read_rgb(p)
        w, h = im.size
        # 与输入同样先 cover 再中心裁，但目标是 score_size —— 两条路互不回采样。
        # 显式用 Image.LANCZOS，不写字面量 1/3（Pillow 版本间常量值会变）。
        scale = max(score_size / h, score_size / w)
        sw, sh = round(w * scale), round(h * scale)
        im2 = im.resize((sw, sh), Image.LANCZOS)
        left, top = (sw - score_size) // 2, (sh - score_size) // 2
        im2 = im2.crop((left, top, left + score_size, top + score_size))
        arr = np.asarray(im2, dtype=np.float32) / 255.0
        out.append(torch.from_numpy(arr).permute(2, 0, 1))
    return torch.stack(out, 0).float()


def normalize_cameras(c2w_in, c2w_tgt, scene_scale=1.0):
    """**只做一次** `_shared_scene_normalization`（11 号头注释的核心警告）。

    数据侧已归一化过（40 号脚本不归一化，训练集由 dataset 层归一化），
    但本脚本是**离线评估**，输入的 c2w 来自源 cameras.json（未归一化），
    所以这里必须做一次——且**只此一次**，四个臂共用同一份结果。

    ## ⚠️ 必须固定用 FineSplat 的实现

    `_shared_scene_normalization` 是 **`GeometryBackbone` 的 staticmethod**，
    而 2Xplat 仓**没有** `src/model/stage1.py`（它的几何类叫 `GeometryExpert`，
    在 `src/model/model.py`）。若按 `sys.path` 动态解析，`build_2xplat` 把
    2Xplat 插到最前后这里会 `ModuleNotFoundError: src.model.stage1`。

    ∴ 固定走 FineSplat。这也是**唯一正确**的选择：它是四臂共用的同一份变换，
    与 `prepare_arm_inputs` 同源，保证 G1「同输入、同相机系」。
    """
    import torch

    fs = _finesplat_repo()
    # 优先用 `sys.modules` 里**已经导入过**的规范模块（build_stage1 建 T0 时就导入了），
    # 避免 `_import_file` 生成的重复模块对象带出另一个 `GeometryBackbone` 类。
    mod = sys.modules.get("src.model.stage1")
    if mod is None:
        if fs not in sys.path:
            sys.path.insert(0, fs)
        import importlib
        mod = importlib.import_module("src.model.stage1")
    with torch.no_grad():
        c, t = mod.GeometryBackbone._shared_scene_normalization(
            c2w_in.clone(), c2w_tgt.clone(), scene_scale=scene_scale)
    return c, t


def c2w_from_source(case_dir: str, files: list):
    """取各帧 c2w。源 `w2c` 字段实测存的是 c2w（§6.1），**不再求逆**。"""
    import torch
    with open(os.path.join(case_dir, "cameras.json"), encoding="utf-8") as f:
        blob = json.load(f)
    by_path = {}
    for fr in blob["frames"]:
        by_path[fr["rgb_path"].replace("\\", "/")] = fr
    mats = []
    for fn in files:
        key = fn.replace("\\", "/")
        if key not in by_path:
            raise KeyError(f"{case_dir} 的 cameras.json 里找不到 {key}")
        mats.append(np.asarray(by_path[key]["w2c"], dtype=np.float64).reshape(4, 4))
    return torch.from_numpy(np.stack(mats, 0)).float()


# --------------------------------------------------------------------------- #
# 模型构建
# --------------------------------------------------------------------------- #
def _cfg_dict(cfg_path: str, resize: int, patch: int, gpp: int, infer: bool = True):
    """读基线 yaml 并按臂改写结构参数。**改完必须回读断言**（70 号的教训）。"""
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(cfg_path)
    c = OmegaConf.to_container(cfg, resolve=True)
    c["model"]["patch_size"] = patch
    c["model"]["gaussians_per_patch"] = gpp
    # p8/gpp64 的 scale_bias 应为 -6.9；p4/gpp4 保持官方 -5.5137（两条几何约定）
    c["model"]["gaussians"]["scale_bias"] = -6.9 if (patch == 8 and gpp == 64) else -5.5137
    c["data"]["resize_h"] = resize
    c["data"]["resize_w"] = resize
    c["data"]["square_crop"] = True
    c["model"]["mvp_weights_path"] = ""
    c["model"]["da_model_weights_path"] = ""
    if infer:
        c["inference"] = {
            "if_inference": True,
            "camera_mode": "gt_pose_gt_intr",
            "pose_optimization": False,
            "use_amp": False,
        }
    # 回读断言：防止 override 写成带点的脏键而静默没生效
    got = {"patch": c["model"]["patch_size"], "gpp": c["model"]["gaussians_per_patch"],
           "resize": c["data"]["resize_h"], "scale_bias": c["model"]["gaussians"]["scale_bias"]}
    want = {"patch": patch, "gpp": gpp, "resize": resize,
            "scale_bias": -6.9 if (patch == 8 and gpp == 64) else -5.5137}
    if got != want:
        raise RuntimeError(f"配置改写未生效: {got} != {want}")
    return c


def _make_stage1_noda3(repo: str):
    """动态生成「不构造 DA3」的 Stage1Model 子类。

    ## 为什么必须这么做（写第一版时漏了，实测会炸）

    FineSplat `stage1.py:861` 的 `_build_geometry_modules` **无条件**
    `DepthAnything3(model_name=...)`，即：
      · 构造就要 ~5 GB 参数在内存里；
      · `state_dict()` 会多出 685 个 `pose_regressor.*` 键 →
        拿迁移产物（已丢弃这 685 键）`strict=True` 装入**必然失败**。

    ## 但**不需要**重写 forward（比 11 号更省）

    `GeometryBackbone.predict_cameras` 第 131-138 行有早退：

        if self.inference_mode and self.camera_mode == "gt_pose_gt_intr":
            return CameraBundle(pred_* = gt_*, ...)

    它在**使用 pose_regressor 之前**就返回了。所以只要
    ① `config.inference.camera_mode == "gt_pose_gt_intr"`（`_cfg_dict` 已设），
    ② `pose_regressor` 为 None（不构造），
    就能走 GT 分支而**完全不碰** DA3——不必像 11 号那样重写整个 `forward`。

    11 号之所以重写 forward，是因为 2Xplat 的 `TwoExpertModel` 在**训练模式**下
    没有这条早退（训练必须真跑 DA3 或注入 GT），而本脚本只走推理。
    """
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from src.model.stage1 import Stage1Model

    class Stage1NoDA3(Stage1Model):
        def _build_geometry_modules(self):
            # 不构造 DepthAnything3、不加载 5.1G 权重、不注册 pose_regressor.*
            self.pose_regressor = None

    return Stage1NoDA3


def build_stage1(repo: str, cfg_path: str, resize: int, patch: int, gpp: int,
                 ckpt: str, dev, allow_head_convert: bool = False,
                 layout: str = "auto"):
    """FineSplat `Stage1Model`（T0/T1/T3 臂），不构造 DA3。"""
    import torch
    from easydict import EasyDict
    _REPOS["finesplat"] = repo     # 供 prepare_arm_inputs / normalize_cameras 取
    os.chdir(repo)
    Model = _make_stage1_noda3(repo)

    c = _cfg_dict(cfg_path, resize, patch, gpp, infer=True)
    model = Model(EasyDict(c)).to(dev).eval()
    if model.pose_regressor is not None:
        raise RuntimeError("pose_regressor 未被置空 —— DA3 会占 5GB 且污染 state_dict")
    _load_weights(model, ckpt, tag=f"Stage1@{patch}/{gpp}", strict=True,
                  allow_head_convert=allow_head_convert, layout=layout)
    return model



def build_2xplat(repo: str, cfg_path: str, resize: int, patch: int, gpp: int,
                 ckpt: str, dev, allow_head_convert: bool = False,
                 layout: str = "auto"):
    """2Xplat `KnownCameraTwoExpert`（T2 臂，= 正式训练入口）。"""
    import torch
    from easydict import EasyDict
    _REPOS["2xplat"] = repo
    if repo not in sys.path:
        sys.path.insert(0, repo)
    os.chdir(repo)
    kc = _import_file("_kc11", os.path.join(SCRIPT_DIR, "11_known_camera_two_expert.py"))
    Model = kc._make_class(repo)

    c = _cfg_dict(cfg_path, resize, patch, gpp, infer=True)
    model = Model(EasyDict(c)).to(dev).eval()
    n_pose = sum(1 for k in model.state_dict() if k.startswith("pose_regressor"))
    if n_pose != 0:
        raise RuntimeError(f"pose_regressor 未被排除（{n_pose} 键）—— DA3 还活着，接线错了")
    # 2Xplat 的 `_inference_forward` **默认不返回 gaussians**
    # （只在 11 号的 `_want_gaussians` 为真时挂上去），而 G2 判据要 scale/opacity 分布。
    model._want_gaussians = True
    _load_weights(model, ckpt, tag=f"TwoExpert@{patch}/{gpp}", strict=True,
                  allow_head_convert=allow_head_convert, layout=layout)
    return model


def _load_weights(model, ckpt: str, tag: str, strict: bool,
                  allow_head_convert: bool = False,
                  layout: str = "auto"):
    """**逐键核对**装入。不接受 `strict=False` 没报错就算成功（09 号踩过的坑）。

    ## 参数 `layout`：显式声明「这份权重的高斯头该不该被改写」

    | 取值 | 含义 | 用于 |
    |---|---|---|
    | `"auto"` | 不检查改写（只做深浅两级的键核对） | 不确定时 |
    | `"may_convert"` | **允许**头被改写（旧 pixel-xyz 布局的正常转换） | T0/T1（官方 p4 权重） |
    | `"must_identity"` | **禁止**头被改写（已是 depth+offset） | T3/T2（10 号迁移产物） |

    🔴 **为什么必须由调用方显式声明，而不能自动判别**：

    `_expand_gaussian_head`（`stage1.py:1094`）用 `"_image_offset_version" in state_dict`
    判布局。缺这个键时**有两种截然不同的情形**，而权重文件本身分不出来：

    1. **旧 pixel-xyz 布局**（官方 `stage1_224res.pt` 的 p4/gpp4 形态）→ 转换是**等价**的：
       旧布局的 `xyz` 三行只有均值有用（`dist = xyz.mean(-1).sigmoid()*max_dist`），
       转换后 `depth = xyz.mean`、offset 清零 → `dist` **完全一致**，不丢信息。
    2. **已是 depth+offset 布局但缺 marker**（10 号迁移产物的典型形态）→ 转换是**破坏**：
       `[depth, off_x, off_y]` 三行被当 xyz 求平均、offset 被清零，
       **形状不对错、不报错、权重静默损坏**（2Xplat `model.py:847-861` 记录的真事故）。

    第一种**必须放行**，第二种**必须拦**。同一份「形状相等 + 无 marker」的权重
    既可能是 1 也可能是 2 —— 所以按臂声明，不猜。

    ## 另：`strict` 与 `load_state_dict(strict=...)` 是两件事

    本函数用 `strict` 参数控制「缺键就 raise」；而真正调 `load_state_dict` 时必须
    传 `strict=False`，因为训练专用键（`loss_computer.*` 66 个）在推理模型里不存在。
    """
    import torch
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("ema", ck.get("model", ck))
    if not isinstance(sd, dict):
        raise RuntimeError(f"{ckpt} 里没有 ema/model 字典（顶层：{list(ck)}）")
    own = model.state_dict()

    # ── 布局转换：不做静态猜测，做**加载后实测** ──────────────────────────
    # 我先后写错过两版静态闸（都是用「形状是否相等 / 有没有 `_image_offset_version`」
    # 去推断布局），用假模型实测都误伤：
    #   · 官方 p4 权重装 p4 模型时形状本就相等，但它是旧布局、**需要**转换 → 被误拦；
    #   · FineSplat 无条件 `register_buffer("_image_offset_version")`（stage1.py:801），
    #     所以 p4 模型的 `state_dict()` 里**也有**它 ⇒「模型要标记」恒为 True，判别不了。
    #
    # 正确做法：**让加载发生，然后比对模型实际重量与源权重是否一致**。
    #   若 `_expand_gaussian_head` 改写了头（depth 被当 xyz 求平均），加载后
    #   模型里的 `gaussian_decoder.1.weight` 就**不再等于**源值 —— 这是事实，不是推断。
    #   形状不等（真旧布局转换）时两值本来就不等于，属正常，不判为损坏。
    k_head = "gaussian_decoder.1.weight"
    src_head = sd.get(k_head)
    expect_identity = (src_head is not None and k_head in own
                       and tuple(src_head.shape) == tuple(own[k_head].shape))

    miss = [k for k in own if k not in sd]
    unexp = [k for k in sd if k not in own]
    shape_bad = [k for k in own if k in sd and tuple(own[k].shape) != tuple(sd[k].shape)]

    # ══════════════════════════════════════════════════════════════════════
    # 三类「权重有、模型没有」的键**都不是错误**，必须从 unexp 里摘掉，
    # 否则 `strict=True` 必然失败 —— 第一次真机运行就会卡在这里。
    #
    # ① `_image_offset_version`：**buffer**，由 `register_buffer` 注册
    #    （stage1.py:801），走转换分支时由 `_expand_gaussian_head` 补上
    #    （stage1.py:1155）。把它算 missing 会让官方 p4 权重（真旧布局、
    #    本来就该走转换）永远装不进去 —— 已用假模型实测复现过。
    #
    # ② `loss_computer.*`（66 个键）：**只在训练模式构造**
    #    （`stage1.py:798` / `model.py:775`：`if not self.inference_mode`）。
    #    官方 ckpt 含它（10 号头注释：229 外观键 = ... + loss_computer 66 键），
    #    而本脚本一律 `infer=True` 建模型 ⇒ 模型 state_dict 里根本没有它。
    #    ⚠️ 这是**结构性不对等，不是权重问题**：用 strict=True 会得到
    #    「66 个键多余」的假失败，且报错信息完全不指向真因。
    #
    # ③ 其余 `TRAIN_ONLY_PREFIXES`：同②的理由（只服务训练的前向/损失）。
    #    保守起见只列确认过的前缀，不泛化 —— 泛化会掩盖真正的接线错误。
    # ══════════════════════════════════════════════════════════════════════
    BUF_KEY = "_image_offset_version"
    TRAIN_ONLY_PREFIXES = ("loss_computer.",)

    _buf_missing = BUF_KEY in own and BUF_KEY not in sd
    _train_only_extra = [k for k in unexp if k.startswith(TRAIN_ONLY_PREFIXES)]
    miss = [k for k in miss if k != BUF_KEY]
    unexp = [k for k in unexp
             if k != BUF_KEY and not k.startswith(TRAIN_ONLY_PREFIXES)]

    # 头部形状不等时**不能**算 shape_bad：`_expand_gaussian_head` 本来就是设计来
    # 把旧布局（p4/pixel-xyz）转到当前布局的，形状不等是它的正常工作输入。
    # 形状不等的键只**打印告警**，真正的损坏检测由「加载后比对」负责。
    print(f"    [{tag}] 权重 {len(sd)} 键 | 模型参数 {len(own)} 键"
          f" | 头形状{'相等（应原样装入）' if expect_identity else '不等（走 _expand_gaussian_head 转换）'}"
          + (f" | buffer `{BUF_KEY}` 权重无、由转换补" if _buf_missing else "")
          + (f" | 训练专用 {len(_train_only_extra)} 键（推理模型不含，已豁免）"
             if _train_only_extra else ""))
    if miss or unexp:
        print(f"      ❌ 参数缺失 {len(miss)} / 多余 {len(unexp)}")
        for k in miss[:6]:
            print(f"         缺: {k}  {tuple(own[k].shape)}")
        for k in unexp[:6]:
            print(f"         余: {k}")
        if strict:
            raise RuntimeError(f"{tag} 参数不匹配（缺失{len(miss)}/多余{len(unexp)}），"
                               f"不允许带病前向")
    if shape_bad:
        print(f"      ⚠️ {len(shape_bad)} 个键形状与模型不同，将尝试由 _expand_gaussian_head 转换：")
        for k in shape_bad[:6]:
            print(f"         {k}: 模型{tuple(own[k].shape)} vs 权重{tuple(sd[k].shape)}")

    # ⚠️ 这里必须 `strict=False`：见上面②，训练专用键在推理模型里不存在，
    # `strict=True` 会一律失败。**严格性由上方的 miss/unexp 自查承担**
    # （缺一个就 raise），不依赖 strict 参数 —— 这与 70 号的做法一致
    # （70_eval_abc_dl3dv.py:484 用 strict=False + 关键键硬报错）。
    model.load_state_dict(sd, strict=False)

    # ── 加载后实测：头有没有被改写 ──
    # 判据由调用方用 `layout` 声明（见函数 docstring 的表格）：
    #   · must_identity → 被改写 = 权重损坏，必须 raise（T3/T2 迁移产物）
    #   · may_convert   → 被改写是等价的正常转换，只打印（T0/T1 官方旧布局）
    #   · auto          → 不判，只报告
    got = model.state_dict()[k_head] if k_head in model.state_dict() else None
    wrote_back = False
    if expect_identity and got is not None:
        got_c = got.detach().float().cpu()
        want = src_head.detach().float().cpu()
        wrote_back = (got_c.shape != want.shape or not torch.equal(got_c, want))

    if layout == "must_identity" and wrote_back and not allow_head_convert:
        got_c = model.state_dict()[k_head].detach().float().cpu()
        want = src_head.detach().float().cpu()
        d = (got_c - want).abs().max().item() if got_c.shape == want.shape else float("nan")
        raise RuntimeError(
            f"[{tag}] **高斯头在装入过程中被改写了**（max|Δ|={d:.3e}）。\n"
            f"    源头形状已等于模型期望，本臂声明必须原样装入；被改写说明\n"
            f"    `_expand_gaussian_head` 把它误判成旧 pixel-xyz 布局，\n"
            f"    将 [depth, offset_x, offset_y] 当 xyz 求平均、offset 清零\n"
            f"    （2Xplat model.py:847-861 记录的真事故：形状对、不报错、权重损坏）。\n"
            f"    → 这是 0-e 迁移产物（p8/gpp64、已是 depth+offset 布局）的典型情形：\n"
            f"      它缺 `_image_offset_version` 标记，于是走了转换分支。\n"
            f"    → 修法（都不要改官方仓）：\n"
            f"      ① python finesplat/93_fix_image_offset_marker.py --ckpt <迁移产物> --apply\n"
            f"         （给 ckpt 补 `_image_offset_version = tensor(1)`，推荐，语义正确）\n"
            f"      ② 确认无误要强行直通时加 `--allow-head-convert`。")

    if not expect_identity:
        print(f"      ✅ 装入成功（头形状不等 ⇒ 走 _expand_gaussian_head 转换，属正常旧布局）")
    elif wrote_back:
        if layout == "may_convert":
            print(f"      ✅ 装入成功；头被转换（本臂声明 may_convert，旧 pixel-xyz 布局的"
                  f"等价转换：dist=xyz.mean 不变，不丢信息）")
        elif allow_head_convert:
            print(f"      ⚠️ 头被转换，但已按 --allow-head-convert 显式放行（本臂本应 must_identity）")
        else:
            print(f"      ⚠️ 装入成功，但头被转换。本臂 layout=auto，**未做判定**；"
                  f"若这是深度+偏移布局的产物，需确认是否被损坏")
    else:
        print(f"      ✅ 装入成功，且高斯头**逐位等于源值**（未被改写）")


# --------------------------------------------------------------------------- #
# 前向 + 渲染
# --------------------------------------------------------------------------- #
def run_arm(model, imgs, intr, c2w_in, c2w_tgt, score_size: int, dev):
    """跑一次前向，返回 (逐视角渲染 (T,3,S,S) numpy, GaussianField 统计 dict)。

    两仓的 data dict 键名完全一致（`image`/`fxfycxcy`/`c2w`），差别只在模型类，
    所以本函数两臂共用。

    ⚠️ target 的 `image` 在 `inference_mode` 下**只被用来取 H×W**
    （`_inference_forward` 第一句 `h, w = target_data_dict["image"].shape[-2:]`），
    不参与渲染内容，所以这里给零张量即可——**不把 GT 塞进来**，
    避免「渲染用了 GT」这种看不见的口径污染。
    """
    import torch

    n_tgt = c2w_tgt.shape[0]
    resize = int(imgs.shape[-1])
    s = score_size / float(resize)

    inp = {"image": imgs[None].to(dev), "fxfycxcy": intr[None].to(dev),
           "c2w": c2w_in[None].to(dev)}
    # 内参按 score_size/resize 缩放（§4.2 第 5 条：渲染边长变化时内参同步）。
    # ⚠️ `intr[:n_tgt]` 取的是**前 n_tgt 个输入视角**的内参，严格说不是 target 视角的。
    #    这在本数据上**结果正确**，因为 UE 是合成渲染、全部帧共用同一份
    #    `fl_x/fl_y/cx/cy`（已实测 cameras.json：顶层只有一份内参，帧里无 fx/cx 字段）。
    #    但它依赖「全帧内参相同」这个前提 —— 换数据集（如海思真实拍摄）会静默算错。
    #    这里显式断言，避免换成异内参数据时无声失效。
    if n_tgt > intr.shape[0]:
        raise RuntimeError(f"target 视角数 {n_tgt} > 输入视角数 {intr.shape[0]}，无法借内参")
    if not bool(getattr(run_arm, "_intr_uniform_checked", False)):
        _cpu = intr.detach().float().cpu()
        spread = float((_cpu - _cpu[0][None]).abs().max())
        if spread > 1e-6:
            raise RuntimeError(f"输入视角内参不一致（max|Δ|={spread:.3e}）。本函数用 "
                               f"intr[:n_tgt] 借 target 内参，前提是全帧内参相同；"
                               f"换数据后需改为按 target 视角读内参")
        run_arm._intr_uniform_checked = True
    tgt_intr = intr[:n_tgt]
    tgt = {
        "image": torch.zeros(1, n_tgt, 3, score_size, score_size, device=dev),
        "fxfycxcy": (tgt_intr * s)[None].to(dev),
        "c2w": c2w_tgt[None].to(dev),
    }

    with torch.no_grad():
        out = model(inp, tgt)

    render = out["render"]                          # (1, T, 3, H, W)
    if render.shape[-1] != score_size or render.shape[-2] != score_size:
        raise RuntimeError(f"渲染边长 {tuple(render.shape[-2:])} != ({score_size},{score_size})")

    g = out.get("gaussians")
    stats = {}
    if g is not None:
        sc = g.scale[0].detach().float().cpu().numpy().reshape(-1, 3)
        op = g.opacity[0].detach().float().cpu().numpy()
        xyz = g.xyz[0].detach().float().cpu().numpy()
        stats = {
            "n_gaussians": int(xyz.shape[0]),
            "scale_log_mean": round(float(sc.mean()), 5),
            "scale_log_p50": _pct(sc.ravel(), 0.5),
            "scale_log_p99": _pct(sc.ravel(), 0.99),
            "scale_frac_below_-12": round(float((sc < -12).mean()), 5),   # 坍缩风险
            "opacity_pre_mean": round(float(op.mean()), 5),
            "opacity_sigmoid_mean": round(float(1 / (1 + np.exp(-op.mean()))), 5),
            "xyz_absmax": round(float(np.abs(xyz).max()), 5),
            "xyz_norm_p99": _pct(np.linalg.norm(xyz, axis=1), 0.99),
        }
    return render[0].detach().float().cpu().numpy(), stats


def score_views(render: np.ndarray, gt: np.ndarray):
    """逐视角 PSNR + 汇总。render/gt 都是 (T,3,S,S)，[0,1]。"""
    if render.shape != gt.shape:
        raise RuntimeError(f"shape 不符: render {render.shape} vs gt {gt.shape}")
    per = []
    for i in range(render.shape[0]):
        r = np.clip(np.transpose(render[i], (1, 2, 0)), 0.0, 1.0)   # CHW->HWC，clamp 与官方一致
        g = np.transpose(gt[i], (1, 2, 0))
        per.append(round(float(psnr(r, g)), 4))
    return per


def compare_renders(a: np.ndarray, b: np.ndarray):
    """两臂渲染的逐像素差（G1 判据）。"""
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {"max_abs": float(d.max()), "mean_abs": float(d.mean()),
            "p99_abs": float(np.percentile(d, 99))}


def report_module_origins():
    """报告 `src.*` 各模块**实际从哪个仓**加载 —— G1 独立性的诚实性检查。

    ## 为什么必须有这个函数

    两仓的顶层包**都叫 `src`**（`FineSplat/src/...` 与 `2Xplat/src/...`），
    且都**没有 `__init__.py`**（namespace package）。已在临时目录实测：

        sys.path = [FineSplat, 2Xplat]；先 import src.model.stage1
        ⇒ sys.modules['src'].__path__ == [FineSplat/src, 2Xplat/src]（动态扩展）
        ⇒ 之后 2Xplat 的 `from src.model.gaussians import ...` 拿到的是
          **FineSplat 的那一份**（sys.modules 已缓存）

    ∴ **先建 FineSplat 臂，再建 2Xplat 臂**时，2Xplat 会复用 FineSplat 的同名模块。
    逐文件实测差异（本机 `diff`）：

        gaussians.py        16 行（FineSplat 多一个 `render_mode` 参数，默认同为 "RGB"）
        loss.py / dpt_head.py / transformer.py / prope_custom.py / sh_eval.py
        / camera_utils.py   **0 行差异**

    所以当前**数值上不影响**（唯一差异是未被使用的 `render_mode="RGB+ED"` 路径），
    但必须如实记录：G1 证明的是「两条**外壳**（FineSplat `Stage1Model` 的
    GT 早退 vs 2Xplat `TwoExpertModel` + 11 号薄壳）给出同一结果」，
    **不是**「两份完全独立的代码实现给出同一结果」。
    """
    mods = ["src.model.gaussians", "src.model.dpt_head", "src.model.prope_custom",
            "src.model.transformer", "src.model.sh_eval", "src.utils.camera_utils",
            "src.model.stage1", "src.model.model"]
    if not (_REPOS["finesplat"] and _REPOS["2xplat"]):
        print("  🔬 `src.*` 模块来源：路径未设置，跳过（不影响判据）")
        return
    fs = os.path.normcase(os.path.abspath(_REPOS["finesplat"]))
    two = os.path.normcase(os.path.abspath(_REPOS["2xplat"]))
    print("  🔬 `src.*` 模块来源（G1 独立性检查）")
    warns = []
    for name in mods:
        mod = sys.modules.get(name)
        if mod is None:
            print(f"     {name:28s} 未加载")
            continue
        f = os.path.normcase(os.path.abspath(getattr(mod, "__file__", "") or ""))
        who = "FineSplat" if f.startswith(fs) else ("2Xplat" if f.startswith(two) else "?")
        print(f"     {name:28s} ← {who}")
        # stage1 只应来自 FineSplat，model 只应来自 2Xplat；其余共用可接受但需记录
        if name == "src.model.stage1" and who != "FineSplat":
            warns.append(f"{name} 来自 {who}（应只有 FineSplat 有 stage1.py）")
        if name == "src.model.model" and who != "2Xplat":
            warns.append(f"{name} 来自 {who}（应只有 2Xplat 有 model.py）")
    for w in warns:
        print(f"     ⚠️ {w}")
    print("     ℹ️ 同名共用模块（gaussians/dpt_head/...）两仓实测 0~16 行差异，")
    print("        仅 gaussians 的 `render_mode` 参数不同且默认同为 RGB → 数值不受影响；")
    print("        G1 结论口径：**两条外壳接线一致**，非「两份独立实现一致」。")


# --------------------------------------------------------------------------- #
# dry-check：不跑前向，只验「键能否对上 + 结构是否如预期」
# --------------------------------------------------------------------------- #
def dry_check(args) -> int:
    """CPU 上验证四臂的模型构建与权重装入（不跑前向，不需要 GPU）。

    这一步能在**任何机器**上跑，用于在占用显卡前先排除「权重装不进去」这类问题。
    """
    import torch
    dev = torch.device("cpu")
    cfg = args.cfg
    # dry-check 也要能独立跑（不依赖 main 里那段赋值）
    _REPOS.setdefault("finesplat", args.repo_finesplat)
    _REPOS["finesplat"] = _REPOS["finesplat"] or args.repo_finesplat
    _REPOS["2xplat"] = _REPOS["2xplat"] or args.repo_2xplat
    arms = [
        # 第 7 项 = layout（见 _load_weights docstring）
        ("T0", "stage1", 224, 4, 4, args.official, "may_convert"),
        ("T1", "stage1", 448, 4, 4, args.official, "may_convert"),
        ("T3", "stage1", 448, 8, 64, args.migrated, "must_identity"),
        ("T2", "2xplat", 448, 8, 64, args.migrated, "must_identity"),
    ]
    print("🔎 dry-check：只建模型 + 装权重，不跑前向\n")
    ok = True
    for name, kind, res, p, g, ckpt, layout in arms:
        print(f"  臂 {name}: {kind} patch={p} gpp={g} @{res}² layout={layout}"
              f"  ← {os.path.basename(ckpt)}")
        try:
            if kind == "stage1":
                build_stage1(args.repo_finesplat, cfg, res, p, g, ckpt, dev,
                             allow_head_convert=args.allow_head_convert, layout=layout)
            else:
                build_2xplat(args.repo_2xplat, cfg, res, p, g, ckpt, dev,
                             allow_head_convert=args.allow_head_convert, layout=layout)
        except Exception as e:
            print(f"      ❌ {type(e).__name__}: {e}")
            ok = False
    print()
    # 建完四臂后报告 `src.*` 的来源（G1 独立性口径，见 report_module_origins）
    if ok:
        report_module_origins()
        print()
    if ok:
        print("🎉 dry-check 通过：四臂都能建出来并装入权重")
        print("   下一步（需 GPU）：去掉 --dry-check 正式跑，得到 T0/T1/T3/T2 的 PSNR")
        return 0
    print("❌ dry-check 失败，先修上面报错的臂，不要急着上卡")
    return 1


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(
        description="0-f Step-0 对齐（四臂：链是否接错 + 迁移损失多大）",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--migrated", default="/data/00950754/model/finesplat/train/stage1_448_p8_gpp64_ue.pt",
                    help="0-e 产物（p8/gpp64）")
    ap.add_argument("--official", default="/data/00950754/model/finesplat/train/stage1_224res.pt",
                    help="官方权重（p4/gpp4）")
    ap.add_argument("--data-root", default="/data/00950754/datasets/ue_20261208_91",
                    help="UE 数据集根（含 ue_eval_views.json 与各 case 目录）")
    ap.add_argument("--views", default="",
                    help="ue_eval_views.json；缺省用 <data-root>/ue_eval_views.json")
    ap.add_argument("--cfg", default=os.path.join(SCRIPT_DIR, "configs/stage1/exp448_p8_gpp64_2xplat.yaml"))
    ap.add_argument("--repo-finesplat", default=os.environ.get("FINESPLAT_REPO", ""))
    ap.add_argument("--repo-2xplat", default=os.environ.get("TWOXPLAT_REPO", ""))
    ap.add_argument("--score-size", type=int, default=704, help="渲染/评分边长（§4.2：704²）")
    ap.add_argument("--max-cases", type=int, default=0, help="只跑前 N 个 case（0=全部）")
    ap.add_argument("--out", default="", help="报告 json 落点")
    ap.add_argument("--save-render", default="", help="给目录则落渲染 png（对比图用）")
    # 判据阈值（可调，但报告里必须写出实际用的值）
    ap.add_argument("--g1-psnr-tol", type=float, default=0.01, help="G1：T2 vs T3 PSNR 容差")
    ap.add_argument("--g1-pixel-tol", type=float, default=1e-3, help="G1：T2 vs T3 逐像素 max|Δ|")
    ap.add_argument("--g2-drop-tol", type=float, default=-3.0,
                    help="G2：T3 相对 T1 的 PSNR 允许下降（只防把几何弄坏）")
    ap.add_argument("--allow-head-convert", action="store_true",
                    help="允许 load_state_dict 走 _expand_gaussian_head 转换（源是旧 pixel-xyz 布局才加）")
    ap.add_argument("--dry-check", action="store_true", help="只验模型构建与权重装入（CPU）")
    args = ap.parse_args()

    # ── 两仓路径必须在**任何工具函数被调用之前**落到 _REPOS ──
    # `prepare_arm_inputs` / `normalize_cameras` 固定从 FineSplat 取实现
    # （原因见那两个函数的注释），dry_check 也会用到，所以这段放在 dry-check 之前。
    if not args.repo_finesplat:
        args.repo_finesplat = os.environ.get("FINESPLAT_REPO", os.path.expanduser("~/repos/FineSplat"))
    if not args.repo_2xplat:
        args.repo_2xplat = os.environ.get("TWOXPLAT_REPO", os.path.expanduser("~/repos/2Xplat"))
    _REPOS["finesplat"] = args.repo_finesplat
    _REPOS["2xplat"] = args.repo_2xplat

    if args.dry_check:
        return dry_check(args)

    # ── 环境与路径 ──
    import torch
    if not args.views:
        args.views = os.path.join(args.data_root, "ue_eval_views.json")

    for p, what in ((args.migrated, "迁移产物"), (args.official, "官方权重"),
                    (args.views, "评测清单"), (args.cfg, "基线配置")):
        if not os.path.exists(p):
            print(f"❌ {what}不存在: {p}", file=sys.stderr)
            if what == "迁移产物":
                print("   → 先跑 0-e：bash finesplat/91_migrate_ue_stage1.sh", file=sys.stderr)
            return 1
    for p, what in ((args.repo_finesplat, "FineSplat 仓"), (args.repo_2xplat, "2Xplat 仓")):
        if not os.path.isdir(p):
            print(f"❌ {what}不存在: {p}", file=sys.stderr)
            return 1

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 [92] 阶段 0-f Step-0 对齐")
    print(f"  📥 迁移权重: {args.migrated}")
    print(f"  📥 官方权重: {args.official}")
    print(f"  📋 清单    : {args.views}")
    print(f"  🖥  设备    : {dev}")
    print(f"  📐 渲染/评分: {args.score_size}²")
    print(f"  🔧 判据    : G1 |ΔPSNR|<{args.g1_psnr_tol} & max|Δpx|<{args.g1_pixel_tol} ; "
          f"G2 T3-T1>={args.g2_drop_tol} dB")
    print(f"     sha256(迁移) = {_sha256(args.migrated)[:16]}...")
    print(f"     sha256(官方) = {_sha256(args.official)[:16]}...")

    with open(args.views, encoding="utf-8") as f:
        views = json.load(f)
    cases = list(views["cases"].keys())
    if args.max_cases:
        cases = cases[:args.max_cases]
    print(f"  🎯 cases   : {len(cases)} 个（清单共 {len(views['cases'])}）\n")

    # ── 建四臂模型（各建一次，逐 case 复用）──
    print("🏗  建模型（四臂）")
    arms = {}
    ahc = args.allow_head_convert
    # layout 按**权重形态**声明（见 _load_weights docstring 的表格）：
    #   T0/T1 官方 p4/gpp4 = 旧 pixel-xyz 布局，头必须被转换 → may_convert
    #   T3/T2 10 号迁移产物 = 已是 depth+offset，**禁止**被改写 → must_identity
    arms["T0"] = ("stage1", 224, build_stage1(args.repo_finesplat, args.cfg, 224, 4, 4,
                                              args.official, dev, ahc, "may_convert"))
    arms["T1"] = ("stage1", 448, build_stage1(args.repo_finesplat, args.cfg, 448, 4, 4,
                                              args.official, dev, ahc, "may_convert"))
    arms["T3"] = ("stage1", 448, build_stage1(args.repo_finesplat, args.cfg, 448, 8, 64,
                                              args.migrated, dev, ahc, "must_identity"))
    arms["T2"] = ("2xplat", 448, build_2xplat(args.repo_2xplat, args.cfg, 448, 8, 64,
                                              args.migrated, dev, ahc, "must_identity"))
    print()
    # G1 的独立性口径必须随报告落盘（见 report_module_origins 的说明）
    report_module_origins()
    print()

    # ── 逐 case 跑 ──
    report = {
        "stage": "0-f",
        "note": ("四臂 Step-0 对齐。T2 vs T3 = 链是否接错（G1，硬门）；"
                 "T3 vs T1 = 迁移+结构变化的合计差（G2，不是纯迁移损失，见文件头）。"),
        "args": {k: v for k, v in vars(args).items()},
        "criterion": {"g1_psnr_tol": args.g1_psnr_tol, "g1_pixel_tol": args.g1_pixel_tol,
                      "g2_drop_tol": args.g2_drop_tol},
        "sha256": {"migrated": _sha256(args.migrated), "official": _sha256(args.official),
                   "views": _sha256(args.views)},
        "cases": {}, "verdict": {}, "pass": None,
    }

    for ci, relpath in enumerate(cases):
        case_dir = os.path.join(args.data_root, relpath.replace("/", os.sep))
        print(f"── [{ci+1}/{len(cases)}] {relpath}")
        if not os.path.isdir(case_dir):
            print(f"  ❌ case 目录不存在: {case_dir}")
            report["cases"][relpath] = {"error": "case_dir_missing"}
            continue

        blob = views["cases"][relpath]
        files_in = [it["file"] for it in blob["inputs"]]
        files_tgt = [it["file"] for it in blob["interp_targets"]]
        with open(os.path.join(case_dir, "cameras.json"), encoding="utf-8") as f:
            src = json.load(f)
        intr0 = np.array([src["fl_x"], src["fl_y"], src["cx"], src["cy"]], dtype=np.float64)

        c2w_in_raw = c2w_from_source(case_dir, files_in)
        c2w_tgt_raw = c2w_from_source(case_dir, files_tgt)
        # 四个臂**共用同一份归一化结果**（只做一次）
        c2w_in, c2w_tgt = normalize_cameras(c2w_in_raw, c2w_tgt_raw)

        gt_in = prepare_gt(files_in, case_dir, args.score_size)
        gt_tgt = prepare_gt(files_tgt, case_dir, args.score_size)

        case_rep = {"arms": {}, "per_view": {}, "diffs": {}}
        renders = {}

        for name in ("T0", "T1", "T3", "T2"):
            kind, res, model = arms[name]
            print(f"   ▶ {name} ({kind} @{res}²)")
            imgs, intr = prepare_arm_inputs(case_dir, files_in, res, intr0)
            imgs = imgs.to(dev)
            intr = intr.to(dev)
            ci_dev = c2w_in.to(dev)
            ct_dev = c2w_tgt.to(dev)

            try:
                # 输入视角（自重建，G1 主判据用它）
                r_in, st_in = run_arm(model, imgs, intr, ci_dev, ci_dev,
                                      args.score_size, dev)
                # 未输入的内插 target（辅读数）
                r_tg, st_tg = run_arm(model, imgs, intr, ci_dev, ct_dev,
                                      args.score_size, dev)
            except Exception as e:
                print(f"      ❌ 前向失败 {type(e).__name__}: {e}")
                case_rep["arms"][name] = {"error": f"{type(e).__name__}: {e}"}
                continue

            ps_in = score_views(r_in, gt_in.numpy())
            ps_tg = score_views(r_tg, gt_tgt.numpy())
            renders[name] = {"input": r_in, "interp": r_tg}

            case_rep["arms"][name] = {
                "kind": kind, "resize": res,
                "psnr_input_mean": round(float(np.mean(ps_in)), 4),
                "psnr_interp_mean": round(float(np.mean(ps_tg)), 4),
                "stats_input": st_in,
            }
            case_rep["per_view"][name] = {"input": ps_in, "interp": ps_tg}
            print(f"      PSNR 输入 {np.mean(ps_in):.4f} dB | 内插 {np.mean(ps_tg):.4f} dB"
                  f" | 高斯 {st_in.get('n_gaussians', '?')}")

            if args.save_render:
                _save_render(args.save_render, relpath, name, r_in, gt_in.numpy(), "input")
                _save_render(args.save_render, relpath, name, r_tg, gt_tgt.numpy(), "interp")

        # ── 判据 ──
        d = {}
        if "T2" in renders and "T3" in renders:
            d["G1_t2_vs_t3"] = compare_renders(renders["T2"]["input"], renders["T3"]["input"])
            d["G1_t2_vs_t3_psnr_delta"] = abs(
                case_rep["arms"]["T2"]["psnr_input_mean"]
                - case_rep["arms"]["T3"]["psnr_input_mean"])
        if "T1" in renders and "T3" in renders:
            d["G2_t3_minus_t1"] = round(
                case_rep["arms"]["T3"]["psnr_input_mean"]
                - case_rep["arms"]["T1"]["psnr_input_mean"], 4)
        case_rep["diffs"] = d
        report["cases"][relpath] = case_rep

        if "G1_t2_vs_t3" in d:
            g1_ok = (d["G1_t2_vs_t3_psnr_delta"] < args.g1_psnr_tol
                     and d["G1_t2_vs_t3"]["max_abs"] < args.g1_pixel_tol)
            print(f"      {'✅' if g1_ok else '❌'} G1 T2 vs T3: "
                  f"ΔPSNR={d['G1_t2_vs_t3_psnr_delta']:.6f} dB, "
                  f"max|Δpx|={d['G1_t2_vs_t3']['max_abs']:.2e}")
        if "G2_t3_minus_t1" in d:
            print(f"      {'✅' if d['G2_t3_minus_t1'] >= args.g2_drop_tol else '❌'} G2 "
                  f"T3−T1 = {d['G2_t3_minus_t1']:+.4f} dB")
        print()

    # ── 汇总判定 ──
    g1_all, g2_all, reasons = [], [], []
    for relpath, cr in report["cases"].items():
        if "error" in cr or "arms" not in cr:
            continue
        d = cr.get("diffs", {})
        if "G1_t2_vs_t3" in d:
            ok = (d["G1_t2_vs_t3_psnr_delta"] < args.g1_psnr_tol
                  and d["G1_t2_vs_t3"]["max_abs"] < args.g1_pixel_tol)
            g1_all.append(ok)
            if not ok:
                reasons.append(f"{relpath}: G1 不过（ΔPSNR={d['G1_t2_vs_t3_psnr_delta']:.4f}, "
                               f"max|Δpx|={d['G1_t2_vs_t3']['max_abs']:.2e}）")
        if "G2_t3_minus_t1" in d:
            ok = d["G2_t3_minus_t1"] >= args.g2_drop_tol
            g2_all.append(ok)
            if not ok:
                reasons.append(f"{relpath}: G2 不过（T3−T1={d['G2_t3_minus_t1']:+.4f} dB）")

    report["verdict"] = {
        "G1_all_pass": bool(g1_all) and all(g1_all),
        "G2_all_pass": bool(g2_all) and all(g2_all),
        "G1_cases": len(g1_all), "G2_cases": len(g2_all),
        "reasons": reasons,
    }
    report["pass"] = bool(g1_all) and all(g1_all) and bool(g2_all) and all(g2_all)

    print("═" * 64)
    v = report["verdict"]
    print(f"G1（链是否接错，T2 vs T3）: {'✅ 全过' if v['G1_all_pass'] else '❌ 有不过'}"
          f"  覆盖 {v['G1_cases']} case")
    print(f"G2（几何是否被迁移弄坏）  : {'✅ 全过' if v['G2_all_pass'] else '❌ 有不过'}"
          f"  覆盖 {v['G2_cases']} case")
    if reasons:
        print("\n不过的原因：")
        for r in reasons:
            print(f"  · {r}")
    print()
    if report["pass"]:
        print("🎉 0-f 通过：链已对齐、几何未崩，可以进入 0-g（UE 榜评测器）")
    else:
        print("⛔ 0-f 未通过 —— **不要起训**。排查顺序：")
        print("   1) G1 不过 → 归一化是否做了两次？相机是否真走 GT（pose_regressor 必须 None）？")
        print("      预处理是否同一函数（必须都是 _prepare_image_and_intrinsics + cover）？")
        print("   2) G2 不过 → scale_bias 是否 -6.9（p8/gpp64）？10 号是否误缩放了高斯头？")
        print("   3) 顺带核对 T0（官方 224）是否合理：它离谱说明连基础口径都没复现")

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(report, f, ensure_ascii=False, indent=1)
        print(f"\n📄 报告: {args.out}")

    return 0 if report["pass"] else 2


def _save_render(root: str, relpath: str, arm: str, rend: np.ndarray,
                 gt: np.ndarray, tag: str):
    """落一张 [渲染 | GT] 横向拼接图，仅供目检，不参与评分。"""
    from PIL import Image
    d = os.path.join(root, relpath.replace("/", "_"))
    os.makedirs(d, exist_ok=True)
    i = 0
    r = np.clip(np.transpose(rend[i], (1, 2, 0)), 0, 1)
    g = np.clip(np.transpose(gt[i], (1, 2, 0)), 0, 1)
    both = np.concatenate([r, np.ones((r.shape[0], 4, 3)), g], axis=1)
    Image.fromarray((both * 255).astype(np.uint8)).save(
        os.path.join(d, f"{arm}_{tag}_view0.png"))


if __name__ == "__main__":
    sys.exit(main())




