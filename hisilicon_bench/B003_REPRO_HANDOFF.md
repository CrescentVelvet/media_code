# B003 推理复现交付说明

> 目的：在另一台机器上独立跑通 B003（448²/p8/gpp64 消融 E3 80K）的推理与 704 渲染。
> 交付日：2026-12-15。产出脚本在 `hisilicon_bench/`，依赖 `finesplat/` 下的若干文件。

---

## 0. 一句话结论

B003 的权重是 **2Xplat 架构的训练 ckpt**（不是 PLY），所以走两段：

```
43_batch_b003.sh   →  72 号推理，导出 PLY + native self PSNR
44_render_b003_704.py →  用 PLY 走 gsplat 渲 704，得到与四方榜同口径的 PSNR
```

两段的 PSNR 已实测等价（34 例均值差 0.0001 dB），用哪一段的数字都行，但**报数时要写明用的哪一段**。

---

## 1. 需要拷的文件（共 9 个）

保持 `media_code/` 的目录结构，脚本靠相对路径互相 import，**不能只拷单个文件**。

```
media_code/
├── hisilicon_bench/
│   ├── 43_batch_b003.sh              ← 入口①：全量推理导 PLY
│   ├── 44_render_b003_704.py         ← 入口②：PLY 渲 704
│   └── 01_render_case.py             ← 44 号 import 它取 load_ply/psnr
└── finesplat/
    ├── 72_rebuild_views.py           ← 43 号调用的推理主体
    ├── 70_eval_abc_dl3dv.py          ← 72 号 import（build_model / render_scene）
    ├── 71_export_abc_ply.py          ← 72 号 --ply 时 import（export_scene_ply）
    ├── 73_interp_fourway_video.py    ← 44 号 import（cams_from_mvp_json 相机归一化）
    ├── 11_known_camera_two_expert.py ← 12 号 import（KnownCameraTwoExpert 薄壳）
    ├── 12_register_known_camera_model.py ← 70 号 import（注册薄壳类）
    └── configs/stage1/exp448_p8_gpp64_2xplat.yaml  ← 配置文件
```

**另有 2 个非脚本依赖**：

| 依赖 | 说明 |
|---|---|
| **2Xplat 仓**（约 1 GB） | 本机在 `C:\code\2Xplat`，**必须已打补丁**，见 §2 |
| **B003 权重**（5.0 GB） | `ckpt_0000000000080000.pt` |
| 海思数据（34 case） | 每 case 需 `cameras_mvp.json` + `images/` |

---

## 2. 2Xplat 仓的补丁（最容易漏，漏了不报错但结果错）

72 号启动时会自检两个标记，缺了会直接 die：

| 文件 | 必须含的标记 | 缺了会怎样 |
|---|---|---|
| `src/model/model.py` | `[exp448-loadckpt]` | **权重静默损坏**（depth 被平均、offset 清零） |
| `src/datasets/dynamic_dataset.py` | `10: (40,` | DataLoader 报 `NotImplementedError` |

本机 `C:\code\2Xplat` 实际改动 4 个文件：

```
src/commands/train.py           | 31 +++-     ← 2xplat_exp448_stop_v10 + nan_guard
src/datasets/dynamic_dataset.py |  4 ++       ← 2xplat_exp448_stop_v10（10 视角窗口）
src/model/model.py              | 231 +++++-   ← loadckpt + stage1c_offset
src/utils/training_utils.py     | 41 ++--     ← stage1c_offset（EMA）
```

**取法二选一**：

- **A（省事）**：直接拷本机已改好的 `C:\code\2Xplat` 整个目录
- **B（干净）**：clone 官方 2Xplat 后按序打 `finesplat/patches/` 下的补丁
  —— ⚠️ 但 `2xplat_stage1c_offset.patch` 涉及的 `training_utils.py`（41 行改动）
  **在 patch 目录里没有对应文件**，走 B 需自行确认这部分改动，否则 EMA 行为不一致

**推荐 A**，B 只在需要追责溯源时用。

---

## 3. 环境（三个 env 混搭，没有单一 env 能满足）

```bash
E=$HOME/miniconda3/envs/finesplat        # python（要 imageio/gsplat）
CU=$HOME/miniconda3/envs/vggt_human      # CUDA_HOME（要 include/cuda_runtime_api.h）
GCC=$HOME/miniconda3/envs/flashworld/bin # gcc 12.4（系统 13.3 报 unsupported）

export CUDA_HOME=$CU
export PATH=$GCC:$CU/bin:$E/bin:/usr/bin:/bin
export CC=$GCC/gcc
export CXX=$GCC/g++
```

**为什么必须混搭**：

| 资源 | `finesplat` | `vggt_human` |
|---|---|---|
| `include/cuda_runtime_api.h` | ❌ 没有 | ✅ 有 |
| gsplat 预编译缓存 | ❌ 无，须现场 JIT | ✅ 有 |
| `imageio` / `imageio_ffmpeg` | ✅ 有 | ❌ 无 |

`CUDA_HOME` 指错 env 时 gsplat JIT 失败，报错却伪装成
`ImportError: cannot import name 'csrc' from 'gsplat'` —— **与真因毫无相似**。

43 号脚本开头有前置断言（检查头文件在位），不用自己判断。

---

## 4. 跑法

```bash
cd media_code/hisilicon_bench

# ① 推理导 PLY（34 例约 12 分钟，单卡 3090）
bash 43_batch_b003.sh

# ② PLY 渲 704 算 PSNR（34 例约 2 分钟）
#    44 号是 python 脚本，需自己设 env（见 §3）
B003_ROOT=<43号输出根> DATA_ROOT=<海思数据根> REPO=<2Xplat仓根> \
  SAVE_RENDER=1 $E/bin/python 44_render_b003_704.py
```

**全部路径都可用环境变量覆盖**（43 号：`CKPT` / `REPO` / `CONFIG` / `DATA_ROOT` / `OUT_ROOT`；
44 号：`B003_ROOT` / `DATA_ROOT` / `REPO` / `OUT_ROOT` / `S` / `CASES`）：

```bash
# 例：只跑两个 case、换数据位置
CASES="case1 case6" \
DATA_ROOT=/data/hisilicon_v2 \
OUT_ROOT=/data/out/b003 \
CKPT=/data/weights/ckpt_0000000000080000.pt \
REPO=/data/2Xplat \
  bash 43_batch_b003.sh
```

---

## 5. 口径（报数时必须一起写）

| 项 | 值 |
|---|---|
| 输入分辨率 | **448**（= 训练分辨率，不外推） |
| 渲染分辨率 | **704**（强制统一，与四方榜同分母） |
| 评测视角 | **10 个输入视角自身**（self，自一致），不是留出视角 |
| 位姿 | `cameras_mvp.json`（海思端侧） |
| Stage | 只跑 Stage-1（2Xplat 无 stage-2 精修） |
| 背景 | alpha 合成白底 `rgb + (1-alpha)*1.0` |
| 指标 | 整图 PSNR，无 mask |

⚠️ **`--tgt-res` 默认是 448，不改就与主榜不同分母**。43 号已显式写 704，别改。

---

## 6. 已知限制（会影响结论解读）

**海思每 case 只有 10 帧**，72 号的取帧要求：

- 窗口 `(40, 75)` 需 ≥41 帧 → **窗口被压缩**（日志会打 `window_compressed: true`）
- strict 真留出需 ≥19 帧 → **不可用**（`strict_unavailable: true`）

后果：`official` 的 target **必然 ⊆ input**（实测 10/10），**`self` 与 `official` 的 PSNR 逐位相同**。
所以海思 34 例上**只能验证「模型没坏」，不能判断几何作弊**。

---

## 7. 踩坑清单（都实测过）

| 症状 | 根因 | 正解 |
|---|---|---|
| `ImportError: cannot import name 'csrc'` | `CUDA_HOME` 指到缺头文件的 env | §3 的混搭组合 |
| 编译报 `unsupported` | 系统 gcc 13.3 | 用 flashworld 的 gcc 12.4 |
| `glob 没匹配到场景` | 场景路径含中文，`*` 要跨两层 | 43 号已改为精确路径，不需通配 |
| `AttributeError: 'NoneType' has no attribute 'parameters'` | `.to(dev).eval()` 链式调用返回 None | 44/50 号已分开写 |
| `Expected all tensors to be on the same device` | `_build_avg_camera_frame` 有硬编码 CPU 张量 | 归一化先在 CPU 算完再 `.to(dev)` |
| 渲染发白/过曝 | opacity 漏乘 SH 常数 C0 | 71 号已修（`C0 * opacity`） |

---

## 8. 本机实测参考值（用于对拍）

**case1**：72 号 native self = **28.5242**；44 号 gsplat 渲 PLY = **28.5241**（差 0.0001 dB）

**34 例均值**：**23.5427 dB**，alpha 均值 0.9727

若你的 case1 数字明显偏离 28.52，先查：补丁是否在位（§2）→ env 组合（§3）→ `--tgt-res` 是否 704（§5）。
