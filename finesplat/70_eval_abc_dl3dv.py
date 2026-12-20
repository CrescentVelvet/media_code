#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""70_eval_abc_dl3dv.py —— A/B/C 三点配对评测（DL3DV 独立测试集）。

## 三个评测点

| 点 | 配置 | 权重 | 回答什么 |
|---|---|---|---|
| **A** | 224²/p4/gpp4 + **官方 opacity 参数** | 原官方 `stage1_224res.pt` | 原模型基线 |
| **B** | 448²/p8/gpp64 | 迁移产物，**未训练** | 结构迁移本身带来多少变化 |
| **C** | 同 B | 续训后（如 40K） | 训练收益 + 最终净收益 |

- **C−B** → 续训是否有效
- **C−A** → 整套方案净收益
- **B−A** → 迁移与配置变化的影响

## 🔴 口径声明（必须随数字一起报，不可省略）

1. **A vs B/C 差三项**（2026-12-12 更正）：结构（p4→p8、gpp4→64）**与** `scale_bias`
   （−5.5137→−6.9，由 gpp 决定：gpp=4 配 2×2 cell 需 ln4 补偿，gpp=64 配 1×1 cell 不需）。
   ⚠️ **opacity 参数化两者相同**（都是 `degree=0` / `bias=4.0`，官方 stage1.yaml 值）——
   原说明写「混了 opacity 差异(degree 2→0, bias −2.0→4.0)」是**错的**，那是本脚本
   早先的 bug 值（嵌套赋值没生效才"碰巧"与官方一致），已修。
   方案 §2.1 明确「**本轮不归因单项改动**」—— 所以 C−A 只能读作
   「**整套方案的净收益**」，**不能**说「p8/gpp64 带来了 X dB」。

2. **A 在 448² 上是外推**：A 用 224² 训练，让它在 448² 上推理属于
   **超分辨率外推**，不是它训练时的分布。该口径的数字**必须标「外推」**。

3. **自重建 ≠ 泛化**：`self` 口径渲染的是**输入视角自身**（模型已经"看过"这些图），
   属自一致性检查，**不能当泛化能力**。

   ⚠️ **2026-12-12 改名**：`heldout` → **`uniform`**。
   448 配置是 `uniform`+`uniform`+`target_has_input: true`，实测 **target 的 4 帧
   全部落在 input 的 10 帧里（4/4 重叠）** —— 评的是「**输入视角子集的重渲染**」，
   **不是真留出**，叫 heldout 名不副实。
   · `uniform` 与训练同分布 → **可与官方/历史数字对比**，但**不能宣称泛化**
   · 真留出 = `--heldout-mode strict`（剔除 target 再选 input）
   · 官方 stage1 用 `random`，实测 target 与 input 通常只重叠 0~1/4 —— 那才是真留出

4. **分辨率口径（2026-12-12 峰哥纠正）**：**输入分辨率 ≠ 渲染分辨率**。
   - **输入分辨率**决定 token 数与**高斯数**（`model.py:419-420`
     `h_patches = h // patch_size`），也决定模型是否在训练分布内；
   - **渲染分辨率**只由 `target_data_dict["image"].shape` 决定（`model.py:915`），
     光栅化对**任意**分辨率都成立。

   所以 **A 用 224² 输入生成高斯、再渲染到 448² 是合法的，不是外推**。
   真正的外推是「A 用 448² **输入**」（它训练时只见过 224² 输入）。

   本脚本**统一 448² 渲染/评分**（本实验目的分辨率）；
   输入分辨率 A=224（默认）、B/C=448。

   ⚠️ **A 的高斯数是 B/C 的 1/16**（224²/p4/gpp4 = **12,544** vs
   448²/p8/gpp64 = 200,704）—— 这是**模型能力差异**，本来就该体现在数字里，
   不是评测口径问题。
   （2026-12-12 更正：原写「1/4、50,176」是错的 —— 50,176 是 224²/p8/gpp64 的值，
   A 用 p4/gpp4 应为 12,544，差 16 倍。）

## 取帧（不依赖官方 fixture）

官方 `InferenceDataset` 要 `json_path` fixture（只有 ctx6/12/24 + tgt8），
**10 视角不在任何 fixture 里**。所以本脚本自建取帧，但**严格复刻训练时的取帧逻辑**：

- 窗口：`_FRAME_DIST_BY_NUM_INPUTS[10] = (40, 75)`（我们补丁加的，**内插值**）
- 输入：`uniform`（与 yaml `input_frame_select_type` 一致）
- 目标：`uniform`（与官方 `target_has_input: true` 一致，**不剔除**）；`strict` 时才剔除
  `dynamic_dataset.py:178-183` 的 `target_has_input=false` 分支）
- **seed 固定**，三点用**同一组帧索引**（否则三点不可比）

## 归一化与渲染

复用 `50_eval_context_fit.py::render_split` 的逻辑（该函数已修正
「tgt 分支把 target 当输入」导致的自重建虚高 0.81 dB 问题）：
- 归一化只用**输入相机**建 avg frame，被渲染相机跟随同一变换
- 预处理走官方 `_load_frame_image_and_intrinsics`（Lanczos + 方形中心裁剪）

## 用法

    # 三点一起评（推荐：三点必须同场景同帧才有可比性）
    python 70_eval_abc_dl3dv.py \\
        --repo /path/2Xplat \\
        --scenes-file /path/test20.txt \\
        --data-root /path/dl3dv_960_fs/test \\
        --ckpt-a /path/stage1_224res.pt \\
        --ckpt-b /path/stage1_448_p8_gpp64.pt \\
        --ckpt-c /path/ckpt_0000000000040000.pt \\
        --out /path/abc_eval.json

    # 只评单点（调试）
    python 70_eval_abc_dl3dv.py --repo ... --ckpt-a ... --only a

    # 渲染分辨率默认 448；A 的输入分辨率默认 224（**不要**改成 448 —— 那是外推）
    python 70_eval_abc_dl3dv.py ... --render-res 448 --input-res-a 224
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re as _re
import sys
import time

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------- #
# 常量（与训练 yaml 一致，改这里必须同步改 yaml）
# --------------------------------------------------------------------------- #
NUM_INPUT = 10          # yaml: num_views: [10]
NUM_TARGET_HELDOUT = 4  # 峰哥定（2026-12-12）
SEED = 777              # yaml: data.seed
FRAME_DIST_10 = (40, 75)  # 我们的补丁加的内插值，**不是官方实测**

# A 点的模型配置（复现官方 stage1，**不能**用 448 的那份）
#
# 🔴 2026-12-12 修正（GPT 审查指出，已用官方 yaml 与本脚本双向核实）：
#
# ① **原实现有嵌套赋值 bug**：`k.split(".", 1)` 对 `model.gaussians.opacity_degree`
#    只切一次 → `sec="model"`、`key="gaussians.opacity_degree"`，
#    写进 `cfg["model"]["gaussians.opacity_degree"]` 这个**带点的无效键**，
#    真正的 `cfg["model"]["gaussians"]` **没被更新**（实测已复现）。
#    改为按 `.` 全切、逐层下钻。
#
# ② **原值也是错的**：`opacity_degree=2 / opacity_bias=-2.0` 与官方
#    `stage1.yaml:26,31` 的 **`opacity_degree=0 / opacity_bias=4.0`** 相反
#    （-2.0 是 MVP 路线「bias 加在 SH DC 系数上」的另一种参数化，
#     448 配置第 48-50 行已明确警告「不要套用 MVP 路线的 -2.0」）。
#    ⚠️ 巧的是：因为 ① 的 bug，这两个错值**恰好没生效**，所以 A 用的
#    一直是 B/C 的 0/4.0 —— **与官方真值一致**。但这不是"碰巧对"，
#    修好 ① 之后若不改 ② 就会真的错，所以两条一起改。
#
# ③ **scale_bias 必须恢复官方值**（这条是真错，之前漏了）：
#    官方 gpp=4 / stride=2（1 高斯覆盖 2×2 像素 cell）→ `scale_bias: -5.5137`
#      （= -6.9 + ln(4)，ln4 是二维各放大 2 倍的补偿，见官方 yaml:29 注释）
#    本实验 B/C gpp=64 / stride=1（1×1 cell，不需要补偿）→ `-6.9`
#      （448 配置第 34-43 行有完整推导 + MVP 原配方佐证）
#    **A 是 gpp=4 → 必须用 -5.5137**，沿用 -6.9 会让 A 的高斯尺度系统性偏小。
#
# ✅ 结论：A = 官方 stage1 的 gaussians 参数（degree=0 / bias=4.0 / scale_bias=-5.5137），
#    配 p4/gpp4；B/C = 448 配置（degree=0 / bias=4.0 / scale_bias=-6.9）配 p8/gpp64。
#    **A 与 B/C 的差异是 patch_size / gpp / scale_bias 三项**
#    —— 注意：**opacity 参数化两者相同**（都是 0/4.0），
#    所以头部原说明「A vs B/C 混了 opacity 参数化差异」是**错的**，已一并更正。
A_CFG_OVERRIDES = {
    "model.patch_size": 4,
    "model.gaussians_per_patch": 4,
    "model.gaussians.opacity_degree": 0,        # 官方 stage1.yaml:26
    "model.gaussians.opacity_bias": 4.0,        # 官方 stage1.yaml:31
    "model.gaussians.scale_bias": -5.5137,      # 官方 stage1.yaml:29（gpp=4 的补偿值）
}
# A 点**必须**与官方一致的硬断言值（改上面这里要同步改这里）
A_EXPECT = {
    "patch_size": 4,
    "gaussians_per_patch": 4,
    "opacity_degree": 0,
    "opacity_bias": 4.0,
    "scale_bias": -5.5137,
}
# ⚠️ **不**在这里设 resize：输入分辨率由 `--input-res-a/bc` 统一控制
#    （A 必须 224，不能给 448 —— 那是外推；B/C 用 448）。


_TTY = sys.stdout.isatty()
_PG = None     # 当前活跃的进度条；log() 靠它避免与 \r 刷新行打架


def log(*a):
    # 🔴 进度条用 \r 原地刷新时，中途插入的日志必须先换行，
    #    否则会写在进度行中间、把那一行弄花。
    if _TTY and _PG is not None and _PG._inner is not None:
        print("", flush=True)
    print(*a, flush=True)


# --------------------------------------------------------------------------- #
# 进度条（零依赖，2026-12-14 峰哥要求）
# --------------------------------------------------------------------------- #
# 为什么自己写而不是用 tqdm：
#   · 70 号是**通用评测脚本**，本机 WSL / 蓝区 H100 / 黄区 B200 都要跑，
#     引入新依赖会给每个 env 增加安装负担（黄区未必装 tqdm）。
#   · 输出可能被重定向到日志文件 —— `\r` 刷新在非 TTY 下会变成
#     「一行几十万个字符」的巨型行，反而更难读。所以**非 TTY 自动降级**：
#     只在整数百分比跳变时打一行。
_TTY = sys.stdout.isatty()


def _fmt_eta(sec):
    if sec is None or sec != sec or sec < 0:
        return "--:--"
    sec = int(sec)
    if sec >= 3600:
        return f"{sec // 3600:d}h{(sec % 3600) // 60:02d}m"
    return f"{sec // 60:02d}:{sec % 60:02d}"


class Progress:
    """三层嵌套进度（点 → 模式 → 场景）。

    用法：
        pg = Progress(total, title="评测")
        for ...:
            pg.begin(item, inner_total)   # 进入子任务
            for ...:
                pg.step(detail="场景名")
            pg.end()
    """

    BAR_W = 28

    def __init__(self, total, title="", file=None):
        global _PG
        self.total = max(int(total), 1)
        _PG = self
        self.title = title
        self.file = file or sys.stdout
        self.done = 0
        self.t0 = time.time()
        self._inner = None
        self._inner_total = 0
        self._last_pct = -1
        self._closed = False

    def _bar(self, cur, tot, width=None):
        w = width or self.BAR_W
        if tot <= 0:
            return " " * w
        fill = int(w * cur / tot)
        return "█" * fill + "░" * (w - fill)

    def _render(self, extra=""):
        el = time.time() - self.t0
        rate = self.done / el if el > 0 and self.done else 0
        eta = (self.total - self.done) / rate if rate > 0 else None
        if self._inner is not None:
            ib = self._bar(self._inner, self._inner_total, 16)
            inner = f" │ {ib} {self._inner}/{self._inner_total}"
        else:
            inner = ""
        return (f"  ⏳ {self.title} [{self._bar(self.done, self.total)}] "
                f"{self.done}/{self.total}{inner}  "
                f"⏱ {_fmt_eta(el)}  ETA {_fmt_eta(eta)}{extra}")

    def begin(self, item, inner_total):
        """进入一个子任务（如某个评测点），inner_total 是子任务内的步数。"""
        self._inner = 0
        self._inner_total = int(inner_total)
        if _TTY:
            print(f"\n  ▶ {item}  ({inner_total} 步)", file=self.file, flush=True)

    def step(self, detail=""):
        """子任务内推进一步。"""
        self.done += 1
        if self._inner is not None:
            self._inner += 1
        if _TTY:
            # \r 原地刷新，尾巴补空格擦掉上一帧的残留
            line = self._render(f"  {detail}")
            print("\r" + line + " " * 8, end="", file=self.file, flush=True)
        else:
            # 非 TTY：只在 10% 跳变时打一行，避免刷爆日志
            pct = int(100 * self.done / self.total)
            if pct // 10 != self._last_pct // 10 or self.done == self.total:
                self._last_pct = pct
                el = time.time() - self.t0
                rate = self.done / el if el > 0 and self.done else 0
                eta = (self.total - self.done) / rate if rate > 0 else None
                print(f"  ⏳ [{pct:3d}%] {self.done}/{self.total}  "
                      f"⏱ {_fmt_eta(el)}  ETA {_fmt_eta(eta)}  {detail}",
                      file=self.file, flush=True)

    def end(self):
        """结束当前子任务。"""
        if _TTY:
            print("", file=self.file, flush=True)   # 换行，让子任务有独立一行
        self._inner = None
        self._inner_total = 0

    def close(self):
        if self._closed:
            return
        self._closed = True
        el = time.time() - self.t0
        # 🔴 极快完成时（el→0）速率会是天文数字，显示成垃圾数字。
        #    低于 1ms/步 时改报单步耗时，更可读。
        if el >= max(self.done, 1) * 0.001:
            perf = f"平均 {self.done / el:.2f} 步/秒"
        elif self.done:
            perf = f"平均 {el / self.done * 1000:.1f} ms/步"
        else:
            perf = "无步数"
        print(f"  ✅ {self.title} 完成：{self.done}/{self.total} 步  "
              f"⏱ 总耗时 {_fmt_eta(el)}  {perf}",
              file=self.file, flush=True)


# --------------------------------------------------------------------------- #
# 场景与取帧
# --------------------------------------------------------------------------- #
def load_frames(cam_json: str) -> list:
    """读 opencv_cameras.json，返回 frames 列表。"""
    with open(cam_json, encoding="utf-8") as f:
        d = json.load(f)
    frames = d.get("frames", d if isinstance(d, list) else [])
    if not frames:
        raise RuntimeError(f"{cam_json} 里没有 frames")
    return frames


def pick_indices(n_total: int, num_input: int, num_target: int,
                 heldout: bool, seed: int, heldout_mode: str = "official"):
    """复刻 dynamic_dataset 的取帧逻辑，返回 (input_idx, target_idx)。

    heldout=False → target ≡ input（自重建）
    heldout=True  → target 与 input **独立**从候选池选（official，允许重叠）
                    或 target 先选、剔除后再选 input（strict，真留出）
    🔴 448 配置 uniform+uniform 下 official 的 target ⊂ input（4/4 重叠）
                    （对应官方 `target_has_input=false`，见 dynamic_dataset.py:178-183）
    """
    lo, hi = FRAME_DIST_10
    lo = min(lo, n_total - 1)
    hi = min(hi, n_total - 1)
    if lo > hi:
        raise RuntimeError(f"场景只有 {n_total} 帧，窗口 {FRAME_DIST_10} 不可用")

    # ⚠️ 场景帧数不足时窗口被压缩 → 视角跨度小于训练分布 (40,75)，
    #    相邻帧重叠度变高、基线变短，数字与训练分布**不可比**。必须可见，不能静默。
    if hi < FRAME_DIST_10[0]:
        log(f"    ⚠️ 场景仅 {n_total} 帧 → 窗口压缩到 ({lo},{hi})，"
            f"小于训练分布 {FRAME_DIST_10}；该场景数字**与训练分布不可比**")

    # 🔴 2026-12-12 修（峰哥确认「heldout 明显转偏了，大块颜色位置与 GT 不一致」）：
    #   448 yaml:102 是 `target_has_input: true` → 官方语义是 **target 与 input 允许重叠**，
    #   两路**独立**从同一候选池选（`dynamic_dataset.py:165-169, 175-182`）：
    #       min_required = max(num_input, num_target) - 1      # 允许重叠
    #       （target_has_input=false 才是 num_input + num_target - 1）
    #   而原实现**强制剔除** target 后再选 input：
    #       cand_in = [x for x in cand if x not in tgt]
    #   → 输入视角被挤在剩余帧里，**分布偏离训练时的输入分布** → 几何推断错位 → 转偏。
    #   ✅ self 不受影响（out_idx == in_idx，不走剔除分支）—— 与峰哥观察一致。
    #   ✅ 审计也抓不到（审计只验 gsplat 收到的 == tgt["c2w"] 的逆，输入本身选错时照样通过）。
    #
    #   heldout_mode:
    #     official（默认）—— 严格对齐官方，两路独立选、允许重叠
    #     strict          —— 旧行为（剔除 target 再选 input），仅作对照用
    has_input = (heldout_mode == "official")
    min_required = (max(num_input, num_target) - 1 if (has_input or not heldout)
                    else num_input + num_target - 1)
    if lo < min_required:
        # 窗口下界不够时抬到刚好够（不静默截断 num_input）
        lo = min_required
        if lo > hi:
            raise RuntimeError(
                f"场景 {n_total} 帧 < 需要的 {min_required + 1} 帧"
                f"（{num_input} 输入 + {num_target} 留出）")

    rng = np.random.RandomState(seed)
    frame_dist = rng.randint(lo, hi + 1)
    start = rng.randint(0, n_total - frame_dist)
    cand = list(range(start, start + frame_dist + 1))

    def uniform(pool, n):
        if len(pool) < n:
            raise RuntimeError(f"候选池 {len(pool)} 帧 < 要选的 {n} 帧")
        li = np.linspace(0, len(pool) - 1, n, dtype=int)
        return sorted(pool[i] for i in li)

    if not heldout:
        inp = uniform(cand, num_input)
        tgt = list(inp)                                   # 自重建：target ≡ input
    elif heldout_mode == "official":
        # 严格对齐官方（dataset_utils.py:217-230 / 162-181）：
        #   target: np.linspace(start, end, num_target)  —— 值上的 linspace
        #   input : [cand[i] for i in np.linspace(0, len(cand)-1, num_input)] —— 索引上的 linspace
        #   **不剔除**，两路独立
        c0, c1 = cand[0], cand[-1]
        tgt = sorted(int(v) for v in np.linspace(c0, c1, num_target, dtype=int))
        inp = uniform(cand, num_input)
    else:
        # strict：旧行为（仅对照用）
        tgt = uniform(cand, num_target)
        cand_in = [x for x in cand if x not in tgt]
        inp = uniform(cand_in, num_input)
    return inp, tgt


# --------------------------------------------------------------------------- #
# 模型构建（走 2Xplat 的 load_model + 薄壳注册）
# --------------------------------------------------------------------------- #
def build_model(repo: str, cfg_path: str, ckpt_path: str, in_res: int,
                is_a: bool, dev):
    """用官方 load_model 建模型，再灌 EMA（或 model）权重。

    🔴 评测走 `inference_mode=True`（model.py:617 是 `hasattr(config, "inference")`），
    所以必须给 config 注入 `inference` 段，否则走的是训练 forward（要 GT loss）。
    """
    import torch
    if repo not in sys.path:
        sys.path.insert(0, repo)
    os.chdir(repo)

    # 薄壳注册（否则 class_name 取不到动态生成的类）。
    # 🔴 2026-12-15 审查修（E5 评测阻断）：原先注册器写死 12 号，class_name 恒被
    #    覆写成 KC —— E5 的 Cascade ckpt 会被构造为 14 层 KC，602 个 m1./m2./m3.
    #    键全部 unexpected 被硬门拦，E5 训完无法评测。
    #    改为按点选注册器：
    #      A 点（is_a，官方 ckpt 键无前缀）→ 恒用 12 号 KC（Cascade 会全 missing）
    #      B/C 点 → env HISI_B200_ENTRY=cascade 时用 12b（Cascade），否则 12 号
    #    12b.register 内部已调 12 号 register（KC 共存注册），相互不覆盖。
    _entry = os.environ.get("HISI_B200_ENTRY", "")
    if is_a:
        _reg_file = "12_register_known_camera_model.py"
    else:
        _reg_file = ("12b_register_cascade_model.py" if _entry == "cascade"
                     else "12_register_known_camera_model.py")
    reg_path = os.path.join(SCRIPT_DIR, _reg_file)
    import importlib.util
    spec = importlib.util.spec_from_file_location("_exp448_reg", reg_path)
    reg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reg)
    dotted = reg.register(repo, verbose=False)

    from omegaconf import OmegaConf
    cfg = OmegaConf.load(cfg_path)
    cfg = OmegaConf.to_container(cfg, resolve=True)

    # 🔴 注入 inference 段 → 走 _inference_forward（返回 render）
    cfg["inference"] = {
        "if_inference": True,
        "camera_mode": "gt_pose_gt_intr",   # 已知相机：位姿与内参都用 GT
        "pose_optimization": False,          # 评测不做位姿精炼（否则不可比）
        "amp_dtype": "bf16",
        "use_amp": False,                    # 评测关 AMP，避免数值差异
    }
    cfg["model"]["class_name"] = dotted

    if is_a:
        # 🔴 2026-12-12 修：原 `k.split(".", 1)` 只切一次，三层键
        #    （model.gaussians.opacity_degree）会写成 `cfg["model"]["gaussians.opacity_degree"]`
        #    这个**带点的无效键**，真正的 gaussians 段没被更新（实测复现）。
        #    改为按 `.` 全切、逐层下钻。
        for k, v in A_CFG_OVERRIDES.items():
            parts = k.split(".")
            node = cfg
            for p in parts[:-1]:
                if p not in node or not isinstance(node[p], dict):
                    raise RuntimeError(f"A 点 override 路径 {k} 的中间段 {p!r} 不存在或不是 dict")
                node = node[p]
            node[parts[-1]] = v

        # ✅ 硬断言：改完必须真的生效（不靠"应该对"）
        #    A 必须与官方 stage1.yaml 一致：p4/gpp4/degree0/bias4.0/scale_bias-5.5137
        _g = cfg["model"]["gaussians"]
        _got = {
            "patch_size": cfg["model"]["patch_size"],
            "gaussians_per_patch": cfg["model"]["gaussians_per_patch"],
            "opacity_degree": _g["opacity_degree"],
            "opacity_bias": _g["opacity_bias"],
            "scale_bias": _g["scale_bias"],
        }
        for _k, _want in A_EXPECT.items():
            if _got[_k] != _want:
                raise RuntimeError(
                    f"A 点配置未生效：{_k} = {_got[_k]!r}，期望 {_want!r}（官方 stage1.yaml）"
                )
        log(f"  [A] 配置断言通过: {_got}")
        # ⚠️ 断言不能只查 model 顶层有没有带点的脏键（那只是症状），
        #    上面查的是**实际读到的值**，才是真正要保证的。
        _dirty = [k for k in cfg["model"] if "." in k]
        if _dirty:
            raise RuntimeError(f"model 段出现带点的无效键（override 写错了）：{_dirty}")

    # 输入分辨率决定 token 数与高斯数（model.py:419-420）
    cfg["data"]["resize_h"] = in_res
    cfg["data"]["resize_w"] = in_res

    from easydict import EasyDict
    cfg = EasyDict(cfg)

    # 直接构造模型类（不包 DDP：评测单进程）
    import importlib
    mod_path, cls_name = cfg.model.class_name.rsplit(".", 1)
    ModelClass = importlib.import_module(mod_path).__dict__[cls_name]
    model = ModelClass(cfg)
    model = model.to(dev)
    model.eval()

    # 灌权重：优先 ema（与主评测一致），A 点官方 ckpt 只有 ema
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("ema", ck.get("model", ck))
    if not isinstance(sd, dict):
        raise RuntimeError(f"{ckpt_path} 里没有 ema/model 字典")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    n_miss = len(missing)
    n_unexp = len(unexpected)
    log(f"    load_state_dict: missing={n_miss} unexpected={n_unexp}")
    # 🔴 2026-12-15 补（E4 42 层 ckpt 评测引出）：unexpected（ckpt 有、模型没有的键）
    #    原先**只打印个数不拦** —— 错配 yaml（如基线 14 层 yaml + depth3x 42 层 ckpt）
    #    时 28 层键被**静默丢弃**，等于用 14 层模型跑 E4 前 14 层权重，
    #    结果完全错还看似正常。
    #    合法场景（A 官方 / B 迁移产物 / E3/E4 同结构 ckpt）unexpected 恒为 0，
    #    非 0 即错配 → 按模块归类打印后硬拦。已知例外用 ABC_ALLOW_UNEXPECTED=1 放行。
    if unexpected:
        _unexp_by_mod = {}
        for k in unexpected:
            _unexp_by_mod.setdefault(k.split(".", 1)[0], []).append(k)
        # 🔴 2026-12-15 修：补 `loss_computer` 精确白名单（不是全局放行）。
        #    `model.py:775-777` 只有 `if not self.inference_mode` 才构造 loss_computer，
        #    **推理模式下模型根本不含该模块** → ckpt 里的 loss_computer.* 必然 unexpected，
        #    这是设计使然、不是结构错配。实测 B003（E3 80K）同样是这 66 键且结果正确。
        #    硬门注释原写「合法场景 unexpected 恒为 0」**是错的**（漏了这条）。
        #
        # 🔴 2026-12-16 修（E5 cascade 评测被误拦）：原白名单按**顶层前缀**判
        #    （`k.split(".",1)[0] in {"loss_computer"}`），但 E5 的 Cascade ckpt
        #    键带段前缀 —— `m1.loss_computer.perceptual_loss_module...` 的顶层是
        #    `m1`/`m2`/`m3` 而非 `loss_computer` → 3×66=198 个**良性**键被误判成
        #    「结构错配」硬拦（实测 missing=0 证明结构其实对得上）。
        #    改为**按子串判**，对带不带段前缀都成立。
        #
        # 🔴 2026-12-16 再补 `pose_regressor.`（DA3）：A 点官方 `stage1_224res.pt`
        #    自带 DA3 的 685 个参数（与 `11_known_camera_two_expert.py:28` 记的数字
        #    精确吻合），而 11 号薄壳 `_build_geometry_modules` 置
        #    `self.pose_regressor = None`（`:111`，**不注册为 nn.Module 故不进
        #    state_dict**）→ 喂进来必然 685 键 unexpected。**同性质：模型侧不构造**。
        #    12b cascade 自检也硬断言 `pose_regressor=0`（`:290-291`）。
        #    ⚠️ E5 的 B/C 点**不该**有这些键 —— 81 号 `:135-138` 硬断言源不含
        #    pose_regressor。所以这条只对 **A 点官方权重**生效。
        _BENIGN = ("loss_computer.", "pose_regressor.")
        # 🔴 2026-12-21 补 PRoPE 预计算系数（E8 768/p8/gpp16 的 B005 ckpt 被误拦）：
        #    `prope_custom.py:369-376` 把 `coeffs_{x,y}[_single]_[01]` 注册为
        #    `persistent=False` buffer，注释写明「初始化按 patch 网格现算，不得从 ckpt 加载
        #    （相机数会变）」。黄区训练侧的 2Xplat 版本仍把它们写进了 ckpt（attention2/3
        #    各 8 键 = 16 键），评测侧模型不含 → unexpected。按**精确键名**放行，不是全局放行。
        _PROPE_RE = _re.compile(r"^(?:m\d+\.)?attention[23]\.coeffs_(?:x|y)(?:_single)?_[01]$")

        def _is_benign(key):
            return (any(key.startswith(p) or ("." + p) in key for p in _BENIGN)
                    or bool(_PROPE_RE.match(key)))

        def _kind(key):
            """判良性键属于哪一类（用于显式提示，不静默）。"""
            for p in _BENIGN:
                if key.startswith(p) or ("." + p) in key:
                    return p.rstrip(".")
            if _PROPE_RE.match(key):
                return "prope_coeffs"
            return ""

        _benign_keys = [k for k in unexpected if _is_benign(k)]
        _bad_keys = [k for k in unexpected if not _is_benign(k)]
        # 按顶层模块归类**坏键**（良性键已剔除，避免 m1/m2/m3 整段被算进坏键）
        _bad = {}
        for k in _bad_keys:
            _bad.setdefault(k.split(".", 1)[0], []).append(k)
        if _bad:
            log(f"    ❌ {len(_bad_keys)} 个 unexpected 键将被静默丢弃"
                f"（ckpt 与模型结构错配）：")
            for _m, _ks in sorted(_bad.items(), key=lambda x: -len(x[1]))[:12]:
                log(f"       {_m:26s} 弃 {len(_ks):4d} 键  例: {_ks[0]}")
            if os.environ.get("ABC_ALLOW_UNEXPECTED", "0") != "1":
                raise RuntimeError(
                    f"unexpected={len(_bad_keys)}：ckpt 与模型结构不匹配"
                    f"（如 42 层 depth3x ckpt 配基线 14 层 yaml）。模块：{sorted(_bad)}。"
                    f"确知要丢弃才设 ABC_ALLOW_UNEXPECTED=1")
        # 良性键**显式分类提示**（不静默）：两类原因不同，必须分开写清。
        if _benign_keys:
            _by_kind = {}
            for k in _benign_keys:
                _by_kind.setdefault(_kind(k), []).append(k)
            _n_lc = len(_by_kind.get("loss_computer", []))
            _n_pr = len(_by_kind.get("pose_regressor", []))
            _n_pp = len(_by_kind.get("prope_coeffs", []))
            if _n_pp:
                log(f"    ✅ 忽略 {_n_pp} 个 PRoPE 预计算系数键（attention2/3.coeffs_*）"
                    f"（prope_custom.py:369-376 persistent=False，按 patch 网格现算，不从 ckpt 加载；非结构错配）")
            if _n_lc:
                _segs = sorted({k.split(".", 1)[0] for k in _by_kind["loss_computer"]
                                if not k.startswith("loss_computer.")})
                _seg_note = f"（级联段：{'/'.join(_segs)}）" if _segs else ""
                log(f"    ✅ 忽略 {_n_lc} 个 loss_computer 键{_seg_note}"
                    f"（推理模式不构造该模块，model.py:775-777；非结构错配）")
            if _n_pr:
                log(f"    ✅ 忽略 {_n_pr} 个 pose_regressor 键（DA3）"
                    f"（KC 薄壳 pose_regressor=None，11 号:111 不注册为 Module；"
                    f"A 点官方权重含 DA3 是已知情况，非结构错配）")
                log("       ⚠️ 若这是 B/C 点，说明 ckpt 未经 10/81 号迁移（会带 DA3）"
                    "—— 请核对，别把它当 A 点基线用")
    # 🔴 关键键缺失必须报错（否则可能静默用了随机初始化）
    # 🔴 2026-12-12 峰哥报「5K/10K 渲染图**位姿错了**」（40K 正常）。
    #    原白名单只覆盖 3 个模块，而模型有 14 个顶层模块（model.py:363-382）：
    #      image_tokenizer ✅  stage1 ✅  gaussian_decoder ✅
    #      stage2 ❌ stage3 ❌ merge_block1/2 ❌ resize_block1/2 ❌
    #      attention2/3 ❌ dpt_head ❌ register_token_init ❌
    #    → **其余模块缺失会静默用随机初始化**。`dpt_head`（DPT 深度头）与
    #      位姿/几何相关，缺它很可能就是位姿错的根因。
    #
    #    改为：**任何模块级缺失都报警**（不只三类白名单）。
    #    ⚠️ 但**不直接 raise** —— A 点官方 ckpt 可能本来就不含某些模块
    #      （如 stage2/stage3 在 stage-1 训练时未启用），一刀切报错会误杀。
    #    做法：按顶层模块归类缺失键，打印清单；并用 --strict-missing 让它变成硬错误。
    _miss_by_mod = {}
    for k in missing:
        _miss_by_mod.setdefault(k.split(".", 1)[0], []).append(k)
    if _miss_by_mod:
        log(f"    ⚠️  有 {len(missing)} 个键缺失，涉及 {len(_miss_by_mod)} 个模块：")
        for _m, _ks in sorted(_miss_by_mod.items(), key=lambda x: -len(x[1]))[:12]:
            log(f"       {_m:26s} 缺 {len(_ks):4d} 键  例: {_ks[0]}")
        log("       → 这些模块会**用随机初始化**（strict=False）！")
        log("       → 若怀疑权重结构差异，用 torch.load 对比各 ckpt 的 state_dict 键")
        if os.environ.get("ABC_STRICT_MISSING", "0") == "1":
            raise RuntimeError(
                f"ABC_STRICT_MISSING=1 且有 {len(missing)} 键缺失（模块："
                f"{sorted(_miss_by_mod)})")

    # 原三类白名单保持硬报错（这几个缺了模型基本不可用）
    crit = [k for k in missing
            if k.startswith(("image_tokenizer.", "gaussian_decoder.", "stage1."))]
    if crit:
        raise RuntimeError(f"关键权重缺失 {len(crit)} 个（前 5）：{crit[:5]}")

    # 🔴 ABC_OPACITY_HIST=1（2026-12-17 E7 专项）：捕获**高斯级** σ 分布。
    #    背景：E7 微调 60K 后 alpha_mean≈1.0 / alpha_sat≈0.5 / alpha_dense_loss≈0
    #    三指标全程水平——像素级 α（compositing 累积覆盖率）从 C80K 起点就饱和；
    #    但 α_pixel 是累积量（多个半透明 σ 堆叠同样出 α≈1），lazy 解若存在只能
    #    藏在**高斯级 σ**（单个 opacity logit），像素级监控不可见。
    #    GaussianField.opacity 存原始 logits（含 bias，inference 下也保留，
    #    model.py:571-578；precompute 才是 None），hook `_render_target_views`
    #    即可捕获；统计挂 model._op_hist，eval 尾部汇总打印。
    if os.environ.get("ABC_OPACITY_HIST", "0") == "1":
        model._op_hist = []
        _orig_rtv = model._render_target_views

        def _capture_rtv(gaussians, *args, **kwargs):
            op = getattr(gaussians, "opacity", None)
            if op is not None:
                model._op_hist.append(op.detach())
            return _orig_rtv(gaussians, *args, **kwargs)

        model._render_target_views = _capture_rtv
        log("    📊 ABC_OPACITY_HIST=1：捕获高斯级 σ（hook _render_target_views，"
            "eval 尾部汇总）")

    return model, cfg, {"missing": n_miss, "unexpected": n_unexp,
                        "missing_by_mod": {m: len(v) for m, v in _miss_by_mod.items()}}


# --------------------------------------------------------------------------- #
# 单场景前向（复刻 50 号 render_split 的口径）
# --------------------------------------------------------------------------- #
def _fingerprint(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().float().contiguous().cpu().numpy())
    return h.hexdigest()[:16]


def _audit_forward(model, inp, tgt, renderer, audit):
    """单线程诊断。截取 2Xplat 实际调用 gsplat 的参数，检查逐视角返回顺序。"""
    import torch
    from unittest.mock import patch

    # forward 前独立保存期望值，避免原地修改让实际与期望一起变化。
    c2w = tgt["c2w"][0].detach().cpu().double()
    expected_view = torch.linalg.inv(c2w).float()
    intr = tgt["fxfycxcy"][0].detach().cpu()
    expected_k = torch.eye(3).repeat(len(intr), 1, 1)
    expected_k[:, [0, 1, 0, 1], [0, 1, 2, 2]] = intr
    audit["target"] = _fingerprint(c2w, intr, tgt["image"])
    audit["input"] = _fingerprint(inp["c2w"], inp["fxfycxcy"], inp["image"])
    rasterize = renderer.rasterization
    calls = []
    first_field = []

    def capture(*args, **kwargs):
        # src/model/gaussians.py::render 每次传单视角，前九项是位置参数。
        if not calls:
            first_field.extend(args[:5])  # xyz、旋转、尺度、不透明度、颜色
        view, k = args[5].clone(), args[6].clone()
        result = rasterize(*args, **kwargs)
        calls.append((view, k, result[0].clone()))
        return result

    with patch.object(renderer, "rasterization", capture):
        out = model(inp, tgt)
    if len(calls) != len(intr):
        raise RuntimeError(f"gsplat 调用 {len(calls)} 次，预期 {len(intr)} 次")
    rendered = out["render"][0]
    for i, (view, k, rgb) in enumerate(calls):
        for name, actual, expected in (
            ("w2c", view.cpu(), expected_view[i:i+1]),
            ("K", k.cpu(), expected_k[i:i+1]),
            ("RGB", rgb, rendered[i:i+1].permute(0, 2, 3, 1)),
        ):
            tol = 1e-5 if name == "w2c" else 0
            if actual.shape != expected.shape or not torch.allclose(
                    actual, expected, atol=tol, rtol=tol):
                raise RuntimeError(f"gsplat 视角 {i} 的 {name} 与预期不一致")
    audit["first_field"] = _fingerprint(*first_field)
    audit["rgb"] = [_fingerprint(x) for x in rendered]
    return out


def render_scene(model, cfg, frames, scene_dir, in_idx, out_idx, dev,
                 in_res: int, tgt_res: int, audit=None):
    """返回 (raw_render, gt)，都在归一化后的同一参考系。raw 未 clamp。

    🔴 **输入分辨率与渲染分辨率是两回事**（2026-12-12 峰哥纠正）：
      · **输入分辨率**决定 token 数与**高斯数**（`model.py:419-420`
        `h_patches = h // patch_size`），也决定模型是否在训练分布内。
      · **渲染分辨率**只由 `target_data_dict["image"].shape` 决定
        （`model.py:915`），光栅化对**任意**分辨率都成立。

      所以 A 用 224² 输入生成高斯、再渲染到 448² 是**合法的**，不是外推。
      真正的外推是「A 用 448² **输入**」（它训练时只见过 224² 输入）。

    参数：
      in_res  : 输入图分辨率（A=224，B/C=448）
      tgt_res : 渲染/评分分辨率（三点统一，本实验目的分辨率 448）
    """
    import torch
    from src.utils.dataset_utils import (
        _build_avg_camera_frame,
        _load_frame_image_and_intrinsics,
        _w2c_stack_to_c2w,
    )

    crop = bool(cfg.data.get("square_crop", True))

    def load(idx, res):
        imgs, intr = [], []
        for i in idx:
            # 🔴 签名自适应：2Xplat 的 `_load_frame_image_and_intrinsics`
            #    **只有 5 个参数**（无 resample），FineSplat 的有第 6 个。
            #    50 号给的是 FineSplat 仓所以带 resample，这里按实际签名传。
            try:
                t, k = _load_frame_image_and_intrinsics(
                    frames[i], scene_dir, res, res, crop)
            except TypeError:
                t, k = _load_frame_image_and_intrinsics(
                    frames[i], scene_dir, res, res, crop, "lanczos")
            imgs.append(t)
            intr.append(k)
        return (torch.stack(imgs),
                torch.from_numpy(np.array(intr, dtype=np.float32)),
                _w2c_stack_to_c2w([frames[i] for i in idx]))

    im_in, kk_in, c2w_in = load(in_idx, in_res)
    # 🔴 自重建时输入=输出帧，但**分辨率仍按 tgt_res 渲染**（GT 也取 tgt_res）
    im_out, kk_out, c2w_out = load(out_idx, tgt_res)

    # 归一化只用**输入相机**（与官方 `_normalize_poses_to_input_frame` 等价）
    w2a = torch.inverse(_build_avg_camera_frame(c2w_in))
    in_n = torch.matmul(w2a.unsqueeze(0), c2w_in)
    out_n = torch.matmul(w2a.unsqueeze(0), c2w_out).clone()
    scale = 1.0 / (float(cfg.data.get("scene_scale", 1.0))
                   * in_n[:, :3, 3].abs().max())
    in_n[:, :3, 3] *= scale
    out_n[:, :3, 3] *= scale

    inp = {"image": im_in[None].to(dev), "fxfycxcy": kk_in[None].to(dev),
           "c2w": in_n[None].to(dev)}
    tgt = {"image": im_out[None].to(dev), "fxfycxcy": kk_out[None].to(dev),
           "c2w": out_n[None].to(dev)}

    with torch.no_grad():
        if audit is None:
            out = model(inp, tgt)
        else:
            from src.model import gaussians
            out = _audit_forward(model, inp, tgt, gaussians, audit)
    raw = out["render"][0].detach().float()
    gt = im_out.to(dev).float()
    if raw.shape != gt.shape:
        raise RuntimeError(f"渲染形状 {tuple(raw.shape)} 与 GT {tuple(gt.shape)} 不符")
    if not torch.isfinite(raw).all():
        raise RuntimeError(
            f"渲染含 {int((~torch.isfinite(raw)).sum())} 个非有限值")
    return raw, gt


def metrics_of(raw, gt, want_lpips=True):
    """官方 metric_utils 的三项指标。

    🔴 2026-12-12 修（GPT 审查指出）：原实现在**算完之后**才由调用方 `m.pop("lpips")`
    —— 如果 LPIPS 依赖缺失（VGG19 权重没下），`compute_lpips` 早已抛错，
    `--no-lpips` **根本绕不过**。改为**计算前**判断，want_lpips=False 时不调用。
    """
    import torch
    from src.utils.metric_utils import compute_lpips, compute_psnr, compute_ssim
    r = raw.clamp(0, 1)
    g = gt.clamp(0, 1)
    out = {
        "psnr": float(compute_psnr(g, r).mean().item()),
        "ssim": float(compute_ssim(g, r).mean().item()),
        "flat_psnr": float(compute_psnr(
            g, g.mean(dim=(2, 3), keepdim=True).expand_as(g)).mean().item()),
    }
    if want_lpips:
        out["lpips"] = float(compute_lpips(g, r).mean().item())
    return out


def save_abc_sheet(sheet_dir: str, scene: str, mode: str, rows: list,
                   view_idx: int = 0, font_path: str = "") -> str:
    """2×2 对比图：GT / A / B / C 四格，每格上方标方法名与该场景 PSNR。

    ```
    ┌──────────────┬──────────────┐
    │ GT           │ A  28.12 dB  │
    │   [img]      │   [img]      │
    ├──────────────┼──────────────┤
    │ B  21.34 dB  │ C  26.70 dB  │
    │   [img]      │   [img]      │
    └──────────────┴──────────────┘
    ```

    rows: [(label, psnr_or_None, uint8_nchw), ...]，第一项必须是 GT。

    🔴 **保密约束**（AGENTS.md:72）：黄区的数据样本、**渲染图**一律不得提交。
    本函数只把图写到黄区本地，**绝不要** `git add` 这些产物。
    图像仅供人工目检，不参与任何指标计算。

    view_idx: 取第几个视角（heldout 口径取 0 = 第一个留出视角）。
    """
    from PIL import Image, ImageDraw

    tiles = [(lb, ps, arr) for lb, ps, arr in rows
             if arr is not None and arr.shape[0] > view_idx]
    if not tiles:
        return ""
    # 🔴 2026-12-12 修（峰哥报「自检只支持四格」）：原来硬编码「期望 4：GT/A/B/C」，
    #    加了 5K/10K 后是 6 格 → 每次都误报警。
    #    改为按**本次评测的点数**算期望值：GT(1) + len(points)。
    _n_expect = len(rows)                  # rows 第一项是 GT，其余每点一项
    if len(tiles) != _n_expect:
        log(f"    ⚠️ {scene} 只有 {len(tiles)} 格（期望 {_n_expect}：GT + {_n_expect - 1} 个评测点），"
            f"仍按现有排出图 —— **缺格通常是某点该场景渲染失败，必须查**")

    _, _, t0 = tiles[0]
    h, w = t0.shape[2], t0.shape[3]
    # 🔴 2026-12-12：标签变长（含配置与步数）→ 标注栏加高到 40，避免文字被裁
    lab_h = 40
    pad = 6
    # 列数按格数定：4 格 → 2×2；6 格（GT+5 点）→ 3×2；其它 → 尽量 3 列
    ncol = 2 if len(tiles) <= 4 else 3
    nrow = (len(tiles) + ncol - 1) // ncol
    W = ncol * (w + pad) + pad
    H = nrow * (h + lab_h + pad) + pad

    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    for k, (label, psnr, arr) in enumerate(tiles):
        r, c = divmod(k, ncol)
        x0 = pad + c * (w + pad)
        y0 = pad + r * (h + lab_h + pad)
        txt = label if psnr is None else f"{label}   {psnr:.2f} dB"
        # 文字超宽就缩小字号重画（默认 10px 放不下时退到 8px）
        try:
            from PIL import ImageFont
            _fs = 10
            _font = None
            if font_path:
                # 指定了字体（中文标题需要）→ 加载失败要报出来，不静默退回无中文的默认字体
                try:
                    _font = ImageFont.truetype(font_path, _fs)
                except Exception as _e:
                    raise RuntimeError(
                        f"--sheet-font 加载失败 {font_path}: {_e}（路径对吗？）")
            else:
                _font = ImageFont.load_default(size=_fs)
            # 超宽就缩字号
            while _fs > 7 and draw.textlength(txt, font=_font) > w - 8:
                _fs -= 1
                _font = (ImageFont.truetype(font_path, _fs) if font_path
                         else ImageFont.load_default(size=_fs))
            draw.text((x0 + 4, y0 + 5), txt, fill=(0, 0, 0), font=_font)
        except RuntimeError:
            raise
        except Exception:
            draw.text((x0 + 4, y0 + 5), txt, fill=(0, 0, 0))
        # (C,H,W) uint8 → (H,W,C)
        im = Image.fromarray(np.transpose(arr[view_idx], (1, 2, 0)))
        canvas.paste(im, (x0, y0 + lab_h))

    os.makedirs(sheet_dir, exist_ok=True)
    path = os.path.join(sheet_dir, f"{mode}__{scene}.png")
    canvas.save(path)
    return path


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def _finetuned_label(name, path):
    # 17 号可以指定任意 C，也会自动选择最新一步，不能固定标成 40K。
    match = _re.fullmatch(r"ckpt_(\d+)\.pt", os.path.basename(path))
    step = ""
    if match:
        n = int(match.group(1))
        step = f" {n // 1000}K" if n and n % 1000 == 0 else f" {n}"
    return f"{name}  finetuned{step} 448²/p8/gpp64"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="2Xplat 仓根（已打全部补丁）")
    ap.add_argument("--scenes-file", required=True,
                    help="测试场景清单：每行一个 opencv_cameras.json 绝对路径")
    ap.add_argument("--ckpt-a", default="")
    ap.add_argument("--ckpt-b", default="")
    ap.add_argument("--ckpt-c", default="")
    # 🔴 2026-12-12 峰哥要求：加两个中间步 C 点（5K/10K）与 40K 对比，看训练收益曲线。
    #    它们与 C 同配置（448²/p8/gpp64），只是步数不同 → 走 extra 通道。
    #    格式：`标签=路径`，可重复给；标签会成为拼图格子里的名字。
    ap.add_argument("--ckpt-extra", action="append", default=[],
                    help="额外评测点，格式 `标签=ckpt路径`，可重复（例："
                         "--ckpt-extra C5k=/p/ckpt_0000000000005000.pt "
                         "--ckpt-extra C10k=/p/ckpt_0000000000010000.pt）")
    ap.add_argument("--cfg-448", default=os.path.join(
        SCRIPT_DIR, "configs/stage1/exp448_p8_gpp64_2xplat.yaml"),
        help="B/C 用的配置（A 会在此基础上 override 回 224/p4/gpp4）")
    ap.add_argument("--only", default="", help="只评某一点：a / b / c（调试用）")
    ap.add_argument("--render-res", type=int, default=448,
                    help="渲染/评分分辨率（三点统一；本实验目的分辨率 448）")
    ap.add_argument("--input-res-a", type=int, default=224,
                    help="A 的**输入**分辨率。默认 224（官方 stage1 训练分辨率）。"
                         "⚠️ 不要设 448 —— A 训练时只见过 224² 输入，那是外推")
    ap.add_argument("--input-res-bc", type=int, default=448,
                    help="B/C 的**输入**分辨率（= 训练分辨率 448）")
    ap.add_argument("--modes", default="self,uniform",
                    help="self=自重建（target≡input）；uniform=输入视角子集重渲染"
                         "（target⊂input，**与训练同分布，但不是泛化**）；"
                         "heldout 是 uniform 的兼容别名")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sheet-dir", default="",
                    help="每场景出 A/B/C 四行对比图（GT/A/B/C）的输出目录。"
                         "⚠️ 图像只落黄区本地，**绝不入库**（AGENTS.md:72 保密约束）")
    ap.add_argument("--audit-views", action="store_true",
                    default=os.environ.get("ABC_AUDIT_VIEWS") == "1",
                    help="逐帧核对 gsplat 的 w2c、K、返回 RGB 顺序，并记录指纹（会增加开销）")
    # 🔴 2026-12-12 修 heldout 转偏：official = 对齐官方（target/input 独立选、允许重叠）
    ap.add_argument("--heldout-mode", default="official",
                    choices=["official", "strict"],
                    help="heldout 取帧口径：official（默认，对齐官方 target_has_input=true，"
                         "两路独立选、允许重叠）；strict（旧行为，剔除 target 再选 input，"
                         "仅作对照用——它会让输入分布偏离训练分布，导致渲染转偏）")
    ap.add_argument("--point-order", default="",
                    help="指定评测顺序，逗号分隔内部键名（a/b/c/x0/x1）。"
                         "例 --point-order x0,x1,a,b,c 让 5K/10K 先跑。"
                         "留空 = 默认 x0,x1,a,b,c（额外点优先）")
    ap.add_argument("--sheet-font", default="",
                    help="拼图标注字体路径（留空用 PIL 默认 Aileron，**无中文**）。"
                         "想用中文标题就指一个 CJK 字体，例 "
                         "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    ap.add_argument("--sheet-view", type=int, default=0,
                    help="拼图取第几个视角（默认 0 = 第一个；heldout 下即第一个留出视角）")
    ap.add_argument("--no-lpips", action="store_true",
                    help="跳过 LPIPS（省时间；VGG19 权重缺失时用）")
    args = ap.parse_args()

    # 所有外部路径先转绝对（build_model 内部会 os.chdir）
    args.repo = os.path.abspath(args.repo)
    args.scenes_file = os.path.abspath(args.scenes_file)
    args.cfg_448 = os.path.abspath(args.cfg_448)
    for k in ("ckpt_a", "ckpt_b", "ckpt_c"):
        v = getattr(args, k)
        if v:
            setattr(args, k, os.path.abspath(v))
    args.out = os.path.abspath(args.out)
    if args.sheet_dir:
        args.sheet_dir = os.path.abspath(args.sheet_dir)
        if glob.glob(os.path.join(args.sheet_dir, "*__*.png")):
            log("⚠️ 拼图目录已有历史图片。本轮失败或跳过的场景可能仍显示旧图。")

    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    points = {}
    # 🔴 2026-12-12 视角一致性自检用：(mode,scene) → {点: (in_idx,out_idx) / raw.shape}
    _sigs, _shapes = {}, {}
    _ov_warned = set()          # official 模式下重叠提示只打一次
    # 🔴 2026-12-12：每个点带 **label**（拼图格子里显示的完整名字），
    # ⚠️ **label 必须纯 ASCII** —— 拼图用 PIL 默认字体（Aileron），
    #    **实测中文会渲染成方块**（224² 这类 Latin-1 上标则正常）。
    #    想用中文标题请给 --sheet-font 指定中文字体（如 NotoSansCJK）。
    #    日志/JSON 里仍是完整中文口径说明，不受影响。
    #    不再用 `pname.upper()` 这种光秃秃的 A/B/C —— 峰哥要求标题写清楚。
    if args.ckpt_a:
        points["a"] = {"ckpt": args.ckpt_a, "is_a": True,
                       "in_res": args.input_res_a,
                       "label": "A  official baseline 224²/p4/gpp4"}
    if args.ckpt_b:
        points["b"] = {"ckpt": args.ckpt_b, "is_a": False,
                       "in_res": args.input_res_bc,
                       "label": "B  migrated, untrained 448²/p8/gpp64"}
    if args.ckpt_c:
        points["c"] = {"ckpt": args.ckpt_c, "is_a": False,
                       "in_res": args.input_res_bc,
                       "label": _finetuned_label("C", args.ckpt_c)}
    # 额外 C 类点（同 B/C 配置，只是步数不同）
    for _i, _item in enumerate(args.ckpt_extra or []):
        if "=" not in _item:
            raise SystemExit(f"--ckpt-extra 格式应为 `标签=路径`，实际：{_item!r}")
        _lb, _path = _item.split("=", 1)
        _lb, _path = _lb.strip(), _path.strip()
        if not _lb or not _path:
            raise SystemExit(f"--ckpt-extra 标签或路径为空：{_item!r}")
        _key = f"x{_i}"          # 内部键名，排序用
        if _key in points:
            raise SystemExit(f"内部键冲突 {_key}")
        points[_key] = {"ckpt": os.path.abspath(os.path.expanduser(_path)), "is_a": False,
                        "in_res": args.input_res_bc,
                        "label": _finetuned_label(_lb, _path)}
    if args.only:
        # --only 支持逗号分隔多点（调试用）
        _want = {x.strip().lower() for x in args.only.split(",") if x.strip()}
        points = {k: v for k, v in points.items() if k in _want}

    # 保留报告中的临时顺序。换序时也改了清理逻辑，单次观察无法确定因果。
    if not args.point_order:
        _extras = sorted(k for k in points if k.startswith("x"))
        if _extras:
            _rest = [k for k in points if not k.startswith("x")]
            points = {k: points[k] for k in (_extras + _rest)}
            log(f"  🔀 默认顺序（额外点优先）: {list(points.keys())}")

    # 按 --point-order 显式重排（覆盖默认）
    if args.point_order:
        _ord = [x.strip().lower() for x in args.point_order.split(",") if x.strip()]
        _unknown = [x for x in _ord if x not in points]
        if _unknown:
            raise SystemExit(f"--point-order 里有不存在的点 {_unknown}（现有：{sorted(points)}）")
        _rest = [k for k in points if k not in _ord]
        points = {k: points[k] for k in (_ord + _rest)}
        log(f"  🔀 评测顺序已指定: {list(points.keys())}")
    if not points:
        log("❌ 没有可评的点：至少给一个 --ckpt-a/b/c")
        return 1

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    with open(args.scenes_file, encoding="utf-8") as f:
        cam_paths = [l.strip() for l in f if l.strip()]
    if args.limit:
        cam_paths = cam_paths[: args.limit]
    scene_names = [os.path.basename(os.path.dirname(p)) for p in cam_paths]
    if not scene_names or len(set(scene_names)) != len(scene_names):
        raise SystemExit("场景清单为空或场景目录名重复，无法唯一匹配拼图和指标")
    # 🔴 2026-12-12 峰哥定（方案 A）：`heldout` **改名**为 `uniform`。
    #   原因：448 配置是 uniform+uniform + target_has_input=true，
    #   实测 **target 的 4 帧全部落在 input 的 10 帧里**（4/4 重叠）——
    #   评的是「输入视角子集的重渲染」，**不是真留出**，叫 heldout 名不副实。
    #   改名不改数字：`heldout` 仍作**兼容别名**接受（映射到 uniform）。
    #   真留出口径 = `--heldout-mode strict`（剔除 target 再选 input）。
    _ALIAS = {"heldout": "uniform"}
    modes = [_ALIAS.get(m, m) for m in (modes or [])]
    if not modes or any(m not in ("self", "uniform") for m in modes):
        raise SystemExit("--modes 只支持 self 和 uniform（heldout 是 uniform 的兼容别名）")
    if args.sheet_dir and not 0 <= args.sheet_view < (
            NUM_TARGET_HELDOUT if "heldout" in modes else NUM_INPUT):
        raise SystemExit("--sheet-view 超出所选模式的视角范围")

    log("=" * 78)
    log("A/B/C 三点配对评测（DL3DV 独立测试集）")
    log("=" * 78)
    log(f"  2Xplat 仓 : {args.repo}")
    log(f"  场景数     : {len(cam_paths)}")
    log(f"  评测点     : {sorted(points)}")
    log(f"  渲染分辨率 : {args.render_res}²（三点统一，本实验目的分辨率）")
    log(f"  输入分辨率 : A={args.input_res_a}²  B/C={args.input_res_bc}²")
    log(f"               （输入分辨率决定高斯数：A 12,544 vs B/C 200,704，差 16 倍）")
    log(f"  任务口径   : {modes}")
    log(f"  输入/留出  : {NUM_INPUT} / {NUM_TARGET_HELDOUT}")
    log(f"  seed       : {SEED}（三点用同一组帧索引）")
    log(f"  设备       : {dev}")
    log("")
    log("  🔴 口径声明（必须随数字一起报）：")
    log("     1) A vs B/C 差 patch_size/gpp/scale_bias 三项（opacity 参数化**相同**）")
    log("        → 不归因单项改动，C−A 只是整套方案净收益")
    log("     2) A 在 448² 上是**外推**（训练分辨率 224）")
    log("     3) self = 自重建上界；uniform = 输入子集重渲染（与训练同分布，**非泛化**）")
    log("        → 两者都不能宣称泛化能力；真留出要 --heldout-mode strict")
    log("     4) 输入分辨率≠渲染分辨率：A 用 224² 输入、渲染 448² 是**合法**的")
    log("        A 高斯数 12,544 vs B/C 200,704（差 16 倍）是模型能力差异，不是口径问题")
    log("")

    results = {}
    # 拼图缓存：{point: {mode: {scene: (render_u8, gt_u8)}}}
    sheets = {p: {m: {} for m in modes} for p in points}
    references = {}
    want_sheets = bool(args.sheet_dir)
    t0 = time.time()

    # 🔴 2026-12-14 峰哥要求加进度条。总步数 = 点 × 模式 × 场景，
    #    进度条覆盖整个评测（不是每个点单独一条），ETA 才准。
    _n_p, _n_m, _n_s = len(points), len(modes), len(cam_paths)
    pg = Progress(_n_p * _n_m * _n_s,
                  title=f"评测 {_n_p} 点 × {_n_m} 模式 × {_n_s} 场景")
    log(f"  📊 总步数 {_n_p}×{_n_m}×{_n_s} = {_n_p * _n_m * _n_s}"
        f"（进度条{'实时刷新' if _TTY else '非 TTY，10% 跳变打印'}）")
    log("")

    for pname, pinfo in points.items():
        log(f"─── 评测点 {pname.upper()}  ckpt={os.path.basename(pinfo['ckpt'])} ───")
        log(f"  输入 {pinfo['in_res']}² → 渲染 {args.render_res}²")
        model, cfg, loadinfo = build_model(
            args.repo, args.cfg_448, pinfo["ckpt"], pinfo["in_res"],
            pinfo["is_a"], dev)
        results[pname] = {}
        for mode in modes:
            n_tgt = NUM_TARGET_HELDOUT if mode == "uniform" else NUM_INPUT
            per_scene = {}
            pg.begin(f"{pname.upper()} / {mode}", _n_s)
            for cjp in cam_paths:
                scene_dir = os.path.dirname(cjp)
                scene_name = os.path.basename(scene_dir)
                try:
                    frames = load_frames(cjp)
                    in_idx, out_idx = pick_indices(
                        len(frames), NUM_INPUT, n_tgt,
                        heldout=(mode == "uniform"), seed=SEED,
                        heldout_mode=args.heldout_mode)
                    audit = {} if args.audit_views else None
                    raw, gt = render_scene(
                        model, cfg, frames, scene_dir, in_idx, out_idx, dev,
                        in_res=pinfo["in_res"], tgt_res=args.render_res, audit=audit)
                    # want_lpips=False 时 metrics_of 内部不调用 compute_lpips，
                    # 真正绕过依赖（不是算完再删）
                    m = metrics_of(raw, gt, want_lpips=not args.no_lpips)
                    m["n_frames"] = len(frames)
                    m["in_idx"] = in_idx
                    m["out_idx"] = out_idx
                    if audit is not None:
                        # A 的输入为 224，只有输入分辨率相同时才能逐像素比较输入。
                        for name, res in (("target", args.render_res), ("input", pinfo["in_res"])):
                            key = (mode, scene_name, name, res)
                            ref, digest = references.setdefault(key, (pname, audit[name]))
                            if digest != audit[name]:
                                raise RuntimeError(f"{pname} 与 {ref} 的 {name} 图像或相机不一致")
                        m["view_audit"] = audit
                        log(f"    [audit] {pname} {mode} {scene_name} "
                            f"in={audit['input']} tgt={audit['target']} "
                            f"gs0={audit['first_field']} rgb={','.join(audit['rgb'])}")
                    per_scene[scene_name] = m
                    # 🔴 2026-12-12 峰哥关键线索：**self 正常、heldout 视角错**。
                    #    self 时 out_idx == in_idx → 即使渲染错用了输入相机也看不出；
                    #    heldout 时两者必须不同，否则评的不是"泛化"而是自重建。
                    #    这里**硬断言**两者不相交，不相交才算真 heldout。
                    if mode == "heldout":
                        # 🔴 2026-12-12 修：原断言「out_idx 与 in_idx 不许有交集」
                        #    是按 **strict**（剔除）写的，与 **official** 直接冲突 ——
                        #    官方 target_has_input=true 下两路独立 linspace，
                        #    **必然都含窗口两端**（实测交集 = 全部 target 帧）。
                        #    改为按模式区分：
                        #      official → 只要求 out_idx ≠ in_idx（不是自重建即可）
                        #      strict   → 必须无交集（它本来就是剔除的）
                        _ov = sorted(set(in_idx) & set(out_idx))
                        if args.heldout_mode == "strict":
                            if _ov:
                                raise RuntimeError(
                                    f"{scene_name} strict 模式下 out_idx 与 in_idx "
                                    f"有交集 {_ov} —— strict 本该剔除，出现交集说明取帧错了")
                        else:
                            # official：允许重叠，但**不能完全相同**（否则退化成自重建）
                            if set(in_idx) == set(out_idx):
                                raise RuntimeError(
                                    f"{scene_name} heldout 口径下 out_idx 与 in_idx "
                                    f"完全相同 —— 退化成了自重建，评不出泛化！")
                            # 记录重叠情况（官方语义下重叠是正常的，仅提示）
                            if _ov and scene_name not in _ov_warned:
                                _ov_warned.add(scene_name)
                                log(f"    ℹ️  {scene_name}: target 与 input 重叠 {len(_ov)} 帧"
                                    f"（target_has_input=true 的正常表现）")
                    # 🔴 2026-12-12 峰哥报「5K/10K 渲染图**角度错了**」（40K 正常）。
                    #    逐点核对**帧索引与视角数**是否真的相同 —— 若不同，
                    #    拼图里各格取的第 view_idx 个视角就不是同一个视角（=角度错）。
                    _sig = (tuple(in_idx), tuple(out_idx))
                    _sigs.setdefault((mode, scene_name), {})[pname] = _sig
                    _shapes.setdefault((mode, scene_name), {})[pname] = tuple(raw.shape)
                    # 🔴 拼图用：uint8 量化（20 场景×2 模式×3 点×4 视角 ≈ 276 MB）
                    if want_sheets:
                        sheets[pname][mode][scene_name] = (
                            (raw.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy(),
                            (gt.clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy(),
                        )
                except Exception as e:
                    log(f"    ⚠️ {pname} {mode} {scene_name} 失败: {type(e).__name__}: {e}")
                    per_scene[scene_name] = {"error": f"{type(e).__name__}: {e}"}
                # 🔴 无论成功失败都推进：否则失败场景会让进度条永远停在 <100%
                pg.step(detail=f"{pname.upper()}/{mode} {scene_name[:20]}")
            pg.end()
            results[pname][mode] = per_scene
            ok_s = [v for v in per_scene.values() if "error" not in v]
            if ok_s:
                log(f"    {mode:8s} PSNR {np.mean([v['psnr'] for v in ok_s]):.4f}  "
                    f"SSIM {np.mean([v['ssim'] for v in ok_s]):.4f}  "
                    f"LPIPS {np.mean([v.get('lpips', float('nan')) for v in ok_s]):.4f}  "
                    f"({len(ok_s)}/{len(per_scene)} 场景)")
            else:
                log(f"    {mode:8s} ❌ 全部场景失败")

        # ── 高斯级 σ 分布汇总（ABC_OPACITY_HIST=1 时捕获；2026-12-17 E7 病灶定位）──
        _op_hist = getattr(model, "_op_hist", None)
        if _op_hist:
            _sig = torch.cat([x.flatten().float() for x in _op_hist]).sigmoid()
            _n = _sig.numel()
            _lo = float((_sig < 0.1).float().mean())
            _mid = float(((_sig >= 0.1) & (_sig <= 0.9)).float().mean())
            _hi = float((_sig > 0.9).float().mean())
            _hist = torch.histc(_sig, bins=10, min=0.0, max=1.0)
            log("    📊 高斯级 σ=sigmoid(opacity) 分布（E7 病灶定位；"
                "N 为全部场景×全部视角的高斯总数）：")
            log(f"       N={_n}  mean={float(_sig.mean()):.4f}  "
                f"σ<0.1 {_lo:.1%} / 中间态(0.1~0.9) {_mid:.1%} / σ>0.9 {_hi:.1%}")
            log(f"       10 桶直方图: {[int(x) for x in _hist.tolist()]}")
            if _mid < 0.05:
                log("       → 中间态 <5%：σ 已两极分化，C80K 解本就是稀疏不透明表面，")
                log("         「lazy 病灶」在高斯级不成立——像素级饱和是真饱和，E7 无病灶")
            elif _mid > 0.20:
                log("       → 中间态 >20%：lazy 解在高斯级坐实（半透明 σ 堆叠出饱和 α），")
                log("         alpha_dense_loss 打在错误层面——E7 变体应直接推高斯 σ（|1−σ| 或 bimodal 正则）")
            else:
                log("       → 中间态 5–20%：边界区，结合训练曲线与 E3 C80K 对比判读")

        # 🔴 2026-12-12 强化清理（峰哥观察：5K/10K 排在 40K 之后才出错）。
        #    原来只有 `del model` + `empty_cache()` —— 但：
        #      · `cfg` 是 EasyDict，可能被模型/回调持有引用
        #      · `register()` 每次新建类并覆盖 sys.modules[ENTRY_MODULE]，
        #        旧类对象可能还被别处引用
        #      · CUDA 缓存只清显存块，**不清 Python 侧的对象图**
        #    这里把能清的清掉，并强制 gc，减少跨点残留。
        try:
            del model
        except NameError:
            pass
        try:
            del cfg
        except NameError:
            pass
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        log("")

    pg.close()
    log("")

    # ── 视角一致性自检（排查「拼图角度错」）──
    # 🔴 2026-12-12 峰哥报 5K/10K 渲染图角度错、40K 正常。
    #    若各点的 (in_idx,out_idx) 或 raw.shape 不同，拼图里"第 view_idx 个视角"
    #    就不是同一个视角 → 看起来像角度错。**这里逐场景核对并报出来**。
    _bad_sig, _bad_shape = [], []
    for (_mode, _sc), _d in _sigs.items():
        _vals = set(_d.values())
        if len(_vals) > 1:
            _bad_sig.append((_mode, _sc, _d))
    for (_mode, _sc), _d in _shapes.items():
        _vals = set(_d.values())
        if len(_vals) > 1:
            _bad_shape.append((_mode, _sc, _d))
    log("=" * 78)
    log("视角一致性自检（排查拼图「角度错」）")
    log("=" * 78)
    complete = sum(all("error" not in results[p][m][s] for p in points)
                   for m in modes for s in scene_names)
    expected = len(modes) * len(scene_names)
    if complete != expected:
        log(f"  ⚠️ 仅 {complete}/{expected} 个场景×模式具有全部点，无法确认整体一致")
    if not _bad_sig and not _bad_shape and complete == expected:
        log("  ✅ 帧索引和形状匹配。仅凭这两项无法判断实际渲染视角。")
        if args.audit_views:
            log("  ✅ gsplat 的逐帧 w2c、K、RGB 顺序及跨点输入与目标指纹检查通过")
    if _bad_sig or _bad_shape:
        log(f"  ❌ 有 {len(_bad_sig)} 处帧索引不一致、{len(_bad_shape)} 处形状不一致！")
        for _mode, _sc, _d in _bad_sig[:5]:
            log(f"     [{_mode}] {_sc}:")
            for _pn, _v in _d.items():
                log(f"        {_pn}: in={_v[0]} out={_v[1]}")
        for _mode, _sc, _d in _bad_shape[:5]:
            log(f"     [shape] [{_mode}] {_sc}: {_d}")
        log("     → 存在配对风险，需核查上述场景")
    log("")

    # ── 汇总与两两差值 ──
    summary = {}
    for pname in results:
        summary[pname] = {}
        for mode in results[pname]:
            ok_s = {k: v for k, v in results[pname][mode].items()
                    if "error" not in v}
            if not ok_s:
                summary[pname][mode] = {"n": 0}
                continue
            summary[pname][mode] = {
                "n": len(ok_s),
                "psnr": float(np.mean([v["psnr"] for v in ok_s.values()])),
                "ssim": float(np.mean([v["ssim"] for v in ok_s.values()])),
                "lpips": float(np.mean([v.get("lpips", float("nan"))
                                        for v in ok_s.values()])),
                "flat_psnr": float(np.mean([v["flat_psnr"]
                                            for v in ok_s.values()])),
            }

    def pairwise(x, y, mode):
        """配对差值 + 胜率（只在两者都成功的场景上算）。"""
        sx = results.get(x, {}).get(mode, {})
        sy = results.get(y, {}).get(mode, {})
        common = [k for k in sx if k in sy
                  and "error" not in sx[k] and "error" not in sy[k]]
        if not common:
            return None
        d = np.array([sy[k]["psnr"] - sx[k]["psnr"] for k in common])
        win = int((d > 0).sum())
        return {
            "n_paired": len(common),
            "psnr_diff_mean": float(d.mean()),
            "psnr_diff_median": float(np.median(d)),
            "wins": win,
            "win_rate": f"{win}/{len(common)}",
        }

    comparisons = {}
    # 🔴 2026-12-12：原来硬编码 (a,b)(b,c)(a,c) 三对；加了 extra 点后要**全配对**，
    #    否则 5K/10K 与 40K 之间没有差值，看不出训练收益曲线。
    #    规则：所有点两两配对（x<y 按内部键序），键名用 label 里的短名。
    _keys = sorted(results.keys())
    for mode in modes:
        for _i, x in enumerate(_keys):
            for y in _keys[_i + 1:]:
                r = pairwise(x, y, mode)
                if r:
                    _nx = points.get(x, {}).get("label", x).split()[0]
                    _ny = points.get(y, {}).get("label", y).split()[0]
                    comparisons[f"{_ny}-{_nx}@{mode}"] = r

    log("=" * 78)
    log("汇总（把这一段连同口径声明一起贴回）")
    log("=" * 78)
    for pname in sorted(summary):
        for mode in summary[pname]:
            sv = summary[pname][mode]
            # 🔴 2026-12-12：用完整 label（含配置与步数），日志里也能直接贴
            _lb = points.get(pname, {}).get("label", pname.upper())
            if not sv.get("n"):
                log(f"  {_lb} | {mode:8s} ❌ 无有效场景")
                continue
            log(f"  {_lb} | {mode:8s} "
                f"PSNR {sv['psnr']:.4f}  SSIM {sv['ssim']:.4f}  "
                f"LPIPS {sv['lpips']:.4f}  (n={sv['n']}, 平坦基线 {sv['flat_psnr']:.3f})")
    log("")
    log("  配对差值（后 − 前，只在两者都成功的场景上算）：")
    for k, v in comparisons.items():
        log(f"    {k:32s} ΔPSNR {v['psnr_diff_mean']:+.4f} "
            f"(中位 {v['psnr_diff_median']:+.4f})  胜 {v['win_rate']}")
    log("")
    log("  🔴 读法：")
    log("     C−B → 续训是否有效")
    log("     C−A → **整套方案**净收益（混了结构与 opacity 两项，不归因单项）")
    log("     B−A → 迁移与配置变化的影响")
    log("     A 用 224² 输入渲染到 448² 是合法的（光栅化对任意分辨率成立）")
    log("     ⚠️ 但 A 的高斯数只有 B/C 的 1/16（12,544 vs 200,704）"
        "—— 差异来自模型，不是评测口径")
    log(f"  耗时: {time.time() - t0:.1f} s")

    # ── A/B/C 四行对比图（纯目检，不参与任何指标）──
    if want_sheets:
        log("")
        log(f"  🖼️  生成 {1 + len(points)} 格对比图")
        log(f"     视角索引: {args.sheet_view}（heldout 下即第一个留出视角）")
        log(f"     输出目录: {args.sheet_dir}")
        log("     🔴 **保密**：图像只落黄区本地，**绝不要** git add（AGENTS.md:72）")
        n_written = 0
        for mode in modes:
            # 只在三点都成功的场景上出图（否则缺行没意义）
            scenes = None
            for pname in sheets:
                ks = set(sheets[pname][mode].keys())
                scenes = ks if scenes is None else (scenes & ks)
            for scene in sorted(scenes or []):
                rows = []
                # 🔴 2026-12-12 修：原来 `sorted(sheets)` 按**内部键名**排序
                #    → a,b,c,x0,x1，即 **40K 排在 5K/10K 前面**，与时间顺序相反。
                #    改为按**步数**排（无步数的 A/B 排最前）。
                def _sort_key(pn):
                    _lb = points.get(pn, {}).get("label", pn)
                    _m = _re.search(r"(\d+)K\b", _lb)
                    if _m:
                        return (1, int(_m.group(1)))
                    return (0, 0)
                _ordered = sorted(sheets.keys(), key=_sort_key)
                # 第一行 GT（取任一点的 gt，各点同帧同分辨率）
                any_p = _ordered[0]
                gt_u8 = sheets[any_p][mode][scene][1]
                rows.append(("GT", None, gt_u8))
                for pname in _ordered:
                    if scene not in sheets[pname][mode]:
                        continue
                    r_u8, _ = sheets[pname][mode][scene]
                    m = results[pname][mode].get(scene, {})
                    # 🔴 2026-12-12：用 points 里的完整 label（含配置与步数），
                    #    不再用 `pname.upper()` 的光秃秃 A/B/C —— 峰哥要求标题写清楚
                    _lb = points.get(pname, {}).get("label", pname.upper())
                    rows.append((_lb, m.get("psnr"), r_u8))
                p = save_abc_sheet(args.sheet_dir, scene, mode, rows,
                                   args.sheet_view, args.sheet_font)
                if p:
                    n_written += 1
        log(f"     ✅ 写出 {n_written} 张对比图")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        json.dump({
            "config": {
                "repo": args.repo, "scenes_file": args.scenes_file,
                "num_input": NUM_INPUT, "num_target_heldout": NUM_TARGET_HELDOUT,
                "seed": SEED, "frame_dist_10": FRAME_DIST_10,
                "render_res": args.render_res,
                "input_res_a": args.input_res_a,
                "input_res_bc": args.input_res_bc,
                "modes": modes,
                "audit_views": args.audit_views, "point_order": list(points),
                "sheet_view": args.sheet_view,
                "ckpt": {k: v["ckpt"] for k, v in points.items()},
            },
            "caveats": [
                # 🔴 2026-12-12 更正（GPT 审查指出，已用算术核实）：
                #   ① A vs B/C 的差异是 **patch_size / gaussians_per_patch / scale_bias** 三项，
                #      **opacity 参数化两者相同**（都是 degree=0 / bias=4.0，官方 stage1.yaml 值）。
                #      原说明「混了 opacity 参数化(degree 2→0, bias -2.0→4.0)」是错的 ——
                #      那是原实现的 bug 值，因嵌套赋值没生效才"碰巧"与官方一致，已一并修掉。
                #   ② scale_bias 差异是 gpp 决定的、不是随意改：
                #      A gpp=4/stride=2（2×2 cell）→ -5.5137（= -6.9+ln4 补偿）
                #      B/C gpp=64/stride=1（1×1 cell）→ -6.9（不需补偿）
                "A vs B/C 的差异是 patch_size(4→8) / gaussians_per_patch(4→64) / "
                "scale_bias(-5.5137→-6.9) 三项；**opacity 参数化两者相同**"
                "（degree=0 / bias=4.0，均为官方 stage1.yaml 值）",
                "本轮不归因单项改动；C−A 只能读作整套方案净收益",
                "输入分辨率≠渲染分辨率：A 用 224² 输入、渲染 448² 是合法的（非外推）",
                # ③ 算术更正：A=12,544（224²/p4/gpp4），B/C=200,704（448²/p8/gpp64），**差 16 倍**
                #    原写「50,176 vs 200,704（差 4 倍）」是错的（50,176 是 224²/p8/gpp64 的值）。
                "A 高斯数 12,544 vs B/C 200,704（**差 16 倍**）是模型能力差异，不是口径问题",
                "self 口径是自一致性检查，不等于泛化；heldout 才是真泛化",
                "frame_dist 10=(40,75) 是内插设定，非官方实测值",
            ],
            "summary": summary,
            "comparisons": comparisons,
            "per_scene": results,
        }, f, ensure_ascii=False, indent=2)
    log(f"  ✅ 已写 {args.out}")

    # 🔴 2026-12-12 修（GPT 审查指出）：原实现**全部场景失败也 return 0**，
    #    评测失败会被当成功（下游脚本/报告拿到的数字全是空）。
    #    改为：统计有效配对，无有效结果必须非零退出。
    _n_total, _n_fail, _n_ok = 0, 0, 0
    for _p, _modes_d in results.items():
        for _m, _per in _modes_d.items():
            for _sc, _v in _per.items():
                _n_total += 1
                if "error" in _v:
                    _n_fail += 1
                else:
                    _n_ok += 1
    log(f"  场景×模式 统计: 成功 {_n_ok} / 失败 {_n_fail}（共 {_n_total}）")
    if args.audit_views and (_n_fail or _bad_sig or _bad_shape or
                             (want_sheets and n_written != expected)):
        log("  ❌ 视角诊断未通过或结果不完整，详见上面的失败位置")
        return 2
    if _n_ok == 0:
        log("  ❌ **没有任何有效配对结果** —— 评测失败，不能当成功")
        return 2
    if _n_fail > 0:
        log(f"  ⚠️  有 {_n_fail} 个场景×模式失败；"
            f"**正式结论必须只用固定的共同成功场景集合**，并报告失败数")
    return 0


if __name__ == "__main__":
    sys.exit(main())
