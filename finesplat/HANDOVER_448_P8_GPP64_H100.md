# FineSplat Stage-1 · 448² / patch=8 / gpp=64 基线 —— 蓝区 H100 交接文档

> **给 AI 助手的话**：本文档是给「接手写这套训练代码」的 AI 看的规格书。
> 文中每个数字、路径、代码行号都已在蓝区 H100 服务器上**实测核实**（2026-12-19）。
> 标【待核实】的必须由你现场确认，**不要凭推测填**。
> 用户底线：**不接受编造**。不确定就明说，不要写一段读起来很顺但站不住的结论。

---

## 0. 一句话任务

在蓝区 H100 上，基于 **DL3DV 960P** 数据，训练 **FineSplat Stage-1**，结构为
**448×448 输入 / patch_size=8 / gaussians_per_patch=64 / 10 视角**。
交付物：一份可跑的训练代码（官方代码的副本 + 改好的 yaml）+ train / infer 的运行方式。

---

## 1. 结论先行：路线怎么走

### 1.1 三个已实测的关键事实（决定了路线）

| # | 事实 | 证据 | 影响 |
|---|---|---|---|
| **F1** | **官方 2Xplat（GitHub HEAD `40e7a22`）完全不支持 `gaussians_per_patch`** | `git show HEAD:src/model/model.py` 里 grep `gaussians_per_patch` / `gaussian_side` / `image_offset` **零命中**；高斯头写死 `model.py:685` `(self.patch_size ** 2) * (3 + color_dim + 3 + 4 + opacity_dim)` | 想用 2Xplat 入口训 Stage-1，**必须打补丁** |
| **F2** | **官方 FineSplat 仓的 `src/model/stage1.py` 原生支持 gpp** | `stage1.py:744-753` `getattr(config.model, "gaussians_per_patch", patch_size**2)` + 完全平方/整除断言；高斯头 `stage1.py:806-813` `gpp * (1 + 2 + color_dim + 3 + 4 + opacity_dim)` | **这是唯一「官方原生支持 p8/gpp64」的实现** |
| **F3** | 官方 FineSplat 仓**没有 Stage-1 训练入口脚本** | `src/commands/` 只有 `train_finesplat.py`（Stage-2/e2e）、`inference_finesplat.py`、`eval_prune.py`；README:128 明写 Stage-1 要「from the 2Xplat repository」跑 | 用 FineSplat 的 `Stage1Model` 训 Stage-1，**需要自己写训练循环** |

### 1.2 已实测：官方 `Stage1Model` 在 448/p8/gpp64 下能构建并加载

```
BUILD_OK head (1472, 1024) tok (256, 768) side 8
```

- 高斯头 `1472 = 64 × 23`（`1 depth + 2 image_offset + 12 color + 3 scale + 4 rot + 1 opacity`）
- tokenizer `(256, 768)` = `12 通道 × 8²`
- `gaussian_side = 8`、`gaussian_stride = 8 // 8 = 1` → **每像素 1 个高斯，密度 1.0**
- 每视角高斯数 `448² = 200,704`

**⚠️ 一个反直觉的算术事实（影响预算判断，别算错）：**

```
官方 224²/p4/gpp4 :  224 / 4 = 56  → merge1 28 → merge2 14 → stage3 每视角 196 + 4 reg
本任务 448²/p8/gpp64: 448 / 8 = 56  → merge1 28 → merge2 14 → stage3 每视角 196 + 4 reg
```

**patch token 网格完全相同（都是 56²）**，PRoPE 网格也一致
（`patches_x = 448 // (8×2) = 28`，与官方的 `224 // (4×2) = 28` 相同）。

**推论：贵的地方不在注意力**，而在两处线性项——**高斯数**与**像素数（渲染目标尺寸）**。
这两项是显存与步速的主要风险来源（每视角高斯是官方的 **16×**：12,544 → 200,704）。

> ⚠️ **两个「倍数」分母不同，别混**：
> - 每视角高斯 `200,704` 是**官方 Stage-1（12,544）的 16×**
> - 相对 1-a（224²/p4/gpp16，50,176）只是 **4×**（因为 448² 像素是 224² 的 4 倍，密度同为 1.0）

### 1.3 推荐路线（唯一能同时满足「纯官方实现」+「不改官方模型代码」的方案）

> **在官方 FineSplat 仓里，用它原生的 `src.model.stage1.Stage1Model` 训练，自己写一个薄壳训练入口。**

理由：
- F2 说明只有这个实现原生支持 gpp → **不用给官方模型代码打补丁**
- F3 说明入口缺失 → **补一个入口脚本是「新增」而非「改官方」**
- 官方 `Stage1Model` 有**完整训练分支**：`stage1.py:1025-1041 forward` → `not inference_mode` 时走
  `_training_forward`；`stage1.py:794-796` 训练时才建 `LossComputer`
- 官方训练工具齐全：`src/utils/training_utils.py` 有 `create_optimizer` / `create_lr_scheduler` /
  `auto_resume_job` / `save_checkpoint` / `update_ema` / `log_to_console` / `log_to_wandb`
- 官方数据加载齐全：`src/datasets/__init__.py::get_train_data_loader` + `dynamic_dataset.DynamicInputDataset`

**⚠️ 不要走 `train_finesplat.py` 的 `stage2.e2e: true`**（虽然实测能构建：e2e=True / image_size=448 /
side=56 / patch=8 / G=64 / 可训 1409.31M）：
`stage2.py:557-562` 会把 Stage-1 和 Stage-2 一起训，**Stage-1 不是唯一变量**，与「只训 Stage-1」的目标不符。

---

## 1.5 ⚠️ 这条路线已经做过哪些实验（**做改进前必读，避免重复踩坑**）

同事的目标是「基于这份基线做改进训练」。**下面这些路线我们已经跑过并有结论**，
请先确认你的改进点是否与之重叠（数据来源：本仓 `finesplat/ABLATION_448_P8_GPP64*.md` 系列）：

| 编号 | 改什么 | 结论 | 出处 |
|---|---|---|---|
| **第一轮** | `uniform+uniform` 自重建 + lr 2e-5 + warmup 0 | 🔴 **崩盘**（峰值 40.14@6700 → 谷 4.59@17460 → 末 15.27@46280） | `ABLATION_448_P8_GPP64.md` |
| **E3** | **random target + lr 1e-5 + warmup 2000** | ✅ **当前最好基线**，E4/E5/E6/E7 都以它为锚点 | `ABLATION_448_P8_GPP64_NEXT_ROUND.md` |
| **E4** | 网络加深 ×3（nlayer 6/12/24 = 42 层） | 🔴 **判负归档**：比 E3 **−0.1909 dB**（704² self 34 例，t=−7.82，2/34 胜，CI 不含零）。代价：参数 **1.95×**（240.70M→470.39M）、FLOPs **1.40×**（5189.68→7290.30 G）。**「算力换不到质量」** | `ABLATION_448_P8_GPP64_DEPTH3X.md` |
| **E5** | 级联（cascade，三段 MVP 特征级联） | ⏳ 训练中（2026-12-16：40K 已优于 E4 40K 同步数对比，具体数字【待回填】） | `ABLATION_448_P8_GPP64_CASCADE.md` |
| **E6** | GT 深度监督（depth loss，推理零改动） | ⚠️ **E6-pure（纯 Hypersim 续训）实测 DL3DV PSNR −2.6 dB，灾难性遗忘坐实** → 已转混合臂 E6-mix | `ABLATION_448_P8_GPP64_DEPTH_SUPERVISION.md` |
| **E7** | 随机背景 + alpha_dense_loss（**同事提案**） | 方案阶段（不改模型结构，state_dict 与 E3 同构） | `ABLATION_448_P8_GPP64_ALPHA_BG.md` |

**三条最该记住的教训：**

1. **E4 的归因 caveat**：`B004=40K` vs `B003=80K`，**步数变量混淆**——严格讲「深度无效」归因不干净
   （自训曲线 100K 峰值后单调退化，40K 远未到峰值段）。但代价确定且高，峰哥仍判负。
   **E4 的 28 个新增层是随机初始化，不是复制已有层**——所以 E4 只否了「层数倍增」，
   **没有否「复制堆叠」（duplicate stacking）**，后者仍是未被检验的独立假设。
2. **E6 的遗忘机制**：深度监督会把 `dist` 推到 DL3DV 从未用过的区间
   （p95 冲到 1280 > `max_dist=500`），这是纯 Hypersim 续训掉点的几何来源。
   **换域续训前先想清楚遗忘风险。**
3. **别拿「指标打架」下结论**：本项目出现过 110K 的 LPIPS/SSIM/锐度更好但 PSNR/corr 退化。
   **说「某配置更好」必须标明按哪个指标。**

---

## 2. 蓝区 H100 现有资产（已逐项实测）

登录：`ssh 加研H100服务器` · 账号 `00950754` · 节点 8×H100 PCIe 80GB / 192 核 / 1.35T 内存

| 资产 | 路径 | 实测状态 |
|---|---|---|
| 官方 FineSplat 仓 | `/data/00950754/repos/FineSplat` | ✅ 干净（**非 git 仓库**，无 `.git`） |
| 官方 2Xplat 仓 | `/data/00950754/repos/2Xplat` | ⚠️ **已被打过一堆实验补丁，不要给同事用** |
| env `finesplat` | `/data/00950754/envs/finesplat/bin/python` | ✅ py3.11.18 / torch 2.8.0+cu126 / gsplat 1.4.0 |
| env `twoxplat` | `/data/00950754/envs/twoxplat/bin/python` | ✅ py3.11.18 / torch 2.8.0+cu126 |
| 官方 Stage-1 权重 | `/data/00950754/model/finesplat/train/stage1_224res.pt` | ✅ 914 键，**p4/gpp4**（见 §4） |
| 官方 Stage-2 权重 | `/data/00950754/model/finesplat/train/stage2_224res.pt` | ✅ 55.6 MB（本任务不用） |
| DL3DV 960P 已转换 | `/data/sata/00950754/dl3dv/dl3dv_960_fs/train` | ✅ **10347 场景** |
| 960P 场景 ID 清单 | `/data/sata/00950754/dl3dv/dl3dv_960_fs/train_scenes.txt` | ✅ 10347 行，**裸 scene_id**（见 §5.2） |
| VGG19 感知损失权重 | `/data/00950754/repos/FineSplat/pretrained_weights/imagenet-vgg-verydeep-19.mat` | ✅ 534,904,783 B（官方值） |
| DA3 权重 | `/data/00950754/weights/da3_giant.safetensors` | ✅（本任务关掉 DA3，见 §6.3） |
| media_code 仓 | `/data/00950754/code/media_code` | HEAD `83303d6` |

### 2.1 单场景数据结构（已实测）

```
/data/sata/00950754/dl3dv/dl3dv_960_fs/train/<scene_id>/
├── opencv_cameras.json     # 顶层 {scene_name, frames}
└── images_4/               # frame_00001.png ... （实测某场景 317 帧）
```

`frames[i]` 键：`file_path` / `w2c` / `h` / `w` / `fx` / `fy` / `cx` / `cy`
实测首帧 `h=540, w=960, fx=437.00, fy=437.22, cx=480.0, cy=270.0`，
`file_path` 是**相对场景目录**的 `images_4/frame_00001.png`。

---

## 3. 环境（已实测可用）

```bash
/data/00950754/envs/finesplat/bin/python   # py3.11.18
# torch 2.8.0+cu126 · gsplat 1.4.0
```

**注意**：这个 env 的 torch 是 **2.8.0+cu126**，不是官方 README 写的
`torch==2.10.0+cu130`。**已实测能 import 并构建模型**，但如果你要严格对齐官方版本，需另建 env。

```bash
# ⚠️ gsplat fork：官方指定 QitaoZhao/gsplat --no-build-isolation
# 本 env 已有 gsplat 1.4.0，换 env 时必须重装，否则 GaussianRenderer 报错
```

---

## 4. 起点权重：必须做 p4/gpp4 → p8/gpp64 迁移

### 4.1 为什么必须迁移（已实测）

官方 `stage1_224res.pt` 是 **p4/gpp4**：

| 张量 | 官方 (p4/gpp4) | 目标 (p8/gpp64) | 倍率 |
|---|---|---|---|
| `image_tokenizer.1.weight` | `(256, 192)` = 12×4² | `(256, 768)` = 12×8² | 4× |
| `gaussian_decoder.1.weight` | `(92, 1024)` = 4×23 | `(1472, 1024)` = 64×23 | 16× |

**直接喂给 p8/gpp64 模型会被官方 `load_ckpt` 拒绝**（实测）：

```
ValueError: Expected a pixel-aligned MVP checkpoint or a marked image-offset checkpoint
with matching SH degree or SH0 for SH1 conversion; legacy world-space offsets require
explicit migration.
```

### 4.2 现成迁移脚本（已在蓝区实测跑通）

仓库里已有 `finesplat/10_migrate_stage1_p4_to_p8.py`，**在蓝区实测成功**：

```bash
/data/00950754/envs/finesplat/bin/python \
  /data/00950754/code/media_code/finesplat/10_migrate_stage1_p4_to_p8.py \
  --src /data/00950754/model/finesplat/train/stage1_224res.pt \
  --dst <输出路径>/stage1_448_p8_gpp64.pt
```

实测输出：
```
源张量数: 914
拷贝 227 / 重排 2 / 丢弃 685 / 新增 0  = 914
image_tokenizer.1.weight: (256, 192) → (256, 768)
gaussian_decoder.1.weight: (92, 1024) → (1472, 1024)
✅ 已写入 ...（1,598,766,284 B）
⚠️ 这是有损迁移：B 点（迁移未训练）必须实测损失，64 个高斯里只有 16 种独立取值。
```

**迁移产物能被官方 `load_ckpt` 接受**（实测返回 `0`）：
```
Loaded Stage 1 checkpoint from <迁移产物>
```

### 4.3 迁移的三个副作用（必须写进报告，不许省略）

1. **这是有损迁移，不是等价变换**。tokenizer 权重 4 倍复制后除以 4 → p8 内部失去 p4 的空间区分度。
2. **高斯头被 4×4 复制且不缩放** → 64 个高斯里只有 16 种独立取值。
3. **必须重新训练**才能让复制出的权重分化出空间差异。

### 4.4 用户已明确：已训 448 权重由同事自己传

> **同事会自己上传已训练的 448/p8/gpp64 权重到蓝区。**
> 所以训练入口的起点权重**必须做成可配置项**（环境变量或 yaml 键），**不要写死路径**。
>
> ⚠️ 提醒同事：**蓝区现存的 `finesplat_448res_hr_stage1_B001.pt`（4,975,894,479 B）不能用**——
> 实测它是 **p4/gpp4 结构**（`image_tokenizer.1.weight (256,192)`、`gaussian_decoder.1.weight (92,1024)`、229 键），
> 名字里的 `448res` 指训练分辨率，**不是 p8/gpp64 结构**。

---

## 5. yaml 该怎么改（逐项，全部有依据）

### 5.1 结构三键（主变量）

| 键 | 官方 stage1.yaml | 本任务 | 依据 |
|---|---|---|---|
| `model.patch_size` | 4 | **8** | 任务要求 |
| `model.gaussians_per_patch` | 4 | **64** | 任务要求；`side=sqrt(64)=8`，`stride=8//8=1` |
| `data.resize_h` / `resize_w` | 224 / 224 | **448 / 448** | 任务要求 |
| `training.res_dict` | `[[224,224]] ×4` | **`[[448,448]]`** | `stage1.py:728` `width/height` 来自 `data.resize_*`；`base_dataset.py:14-18` 读 `training.res_dict` |

> ⚠️ **`res_dict` 才是实际生效的分辨率**（数据集按它取样），`resize_h/w` 只影响模型的 `width/height`
> （PRoPE 网格 `stage1.py:822-828`）。**两者必须一致**，否则网格错位。

### 5.2 数据清单：`data.data_path` vs `root/split/scene_list`

官方 `src/datasets/scene_lists.py::resolve_scene_paths` 支持两种形式：

**形式 A（推荐，直接用现成数据）** —— 清单是相机 json 路径：
```yaml
data:
  data_path: /path/to/dl3dv_960_fs_train_json.txt   # 一行一个 opencv_cameras.json 的绝对路径
```
`scene_lists.py` 逐行 `readlines`，**非绝对路径会拼到「清单文件所在目录」下** → 必须写绝对路径。

**形式 B** —— 清单是裸 scene_id：
```yaml
data:
  root: /data/sata/00950754/dl3dv/dl3dv_960_fs
  split: train
  scene_list: /data/sata/00950754/dl3dv/dl3dv_960_fs/train_scenes.txt
  scene_file: opencv_cameras.json     # 默认值就是它
```

**现成的 `train_scenes.txt` 是裸 scene_id（实测首行 `0003dc82473f...`）**，所以走**形式 B** 最省事，
或者自己生成一份 json 绝对路径清单走形式 A。**二选一，别混**。

### 5.3 10 视角：必须改官方源码一处

**官方白名单没有 10**（实测 `FineSplat/src/datasets/dynamic_dataset.py:24-30`）：

```python
_FRAME_DIST_BY_NUM_INPUTS: dict[int, tuple[int, int]] = {
    2:  (30,  50),
    6:  (30,  50),
    12: (50,  100),
    24: (100, 150),
    32: (150, 200),
}
```

`dynamic_dataset.py:44-48` 缺档会 `raise NotImplementedError`，而 `base_dataset.py:20`
`max_num_retries = 10` → 重试 10 次后 `RuntimeError`。**必须加 `10:` 条目**。

> ⚠️ **`10: (40, 75)` 是按相邻两档（6→12）线性内插的推导值，不是官方实测值。**
> 报告里必须这样标注。内插依据：6 档 (30,50)、12 档 (50,100)，10 落在两者之间。

### 5.4 相机 / 位姿：注入 GT 相机（关掉 DA3）

**已实测可行**：`stage1.py:727` `self.inference_mode = hasattr(config, "inference")`，
`stage1.py:728-731` 在 `inference_mode` 下从 `config.inference.camera_mode` 取相机模式。

> ⚠️ **官方 `src/configs/DL3DV/train/stage1/stage1.yaml` 本身【没有】`inference:` 段**
> （实测：`omegaconf.errors.ConfigAttributeError: Missing key inference`）。
> 它是给 2Xplat 训练入口用的纯训练配置。
> **`stage2.yaml` / `end_to_end.yaml` 才有 `inference:` 段**（因为要走 `train_finesplat.py`）。
>
> → 所以本任务的 yaml **必须自己加 `inference:` 段**才能用 `camera_mode`。
> **加了之后的副作用见 §6.3 第 1 条（不建 `LossComputer`，已实测出解法）。**
> **基底建议用 `stage2.yaml` 改**（它已有 `inference:` 段），而不是 `stage1.yaml`。

设 `inference.camera_mode: gt_pose_gt_intr` 后，`stage1.py:131-139` 直接短路返回 GT 相机，
**完全跳过 DA3**（实测确认 `camera_mode: gt_pose_gt_intr` 生效）。

```yaml
model:
  da_model_weights_path: ""     # 空串，不要删键（见下方警告）
  mvp_weights_path: ""          # 起点权重走 inference.ckpt_path，不走这里
inference:
  camera_mode: gt_pose_gt_intr  # 注入 GT 相机，跳过 DA3
  ckpt_path: <迁移产物或同事上传的 448 权重>
  pose_optimization: false
```

> ⚠️ **留空字符串而不是删键**：`stage1.py:722` 是 `getattr(config.model, "da_model_weights_path", None)`，
> `stage1.py:863` 是 `if self.da_weights_path != ""` → 拿到 `None` 会走进加载分支，
> `load_file(None)` 直接炸。**必须留空串。**
>
> ⚠️ **DA3 仍会被构建**：`stage1.py:861-868 _build_geometry_modules` **无条件**
> `DepthAnything3(model_name=...)` + `prune_layers()`，只是 `da_weights_path == ""` 时不加载权重。
> 实测 `pose_regressor` 确实是 `DepthAnything3` 对象，`gt_pose_gt_intr` 下不跑前向。
> 所以 `addict` / `huggingface_hub` 依赖不能省（`stage1.py:31` 顶层 import）。

### 5.5 采样口径 —— ⚠️ 两个方案，第一轮已证伪其中一个

**这一节必须先读实验方案，否则会照抄到已被证伪的配置。**

| 方案 | target 采样 | lr | warmup | 状态 |
|---|---|---|---|---|
| **第一轮（基线 yaml）** | `uniform+uniform`（严格自重建） | `2e-5` | `0` | 🔴 **已崩盘**，见下 |
| **E3（当前最好基线）** | **`random`** | **`1e-5`** | **`2000`** | ✅ **已跑完，效果不错，E4/E5 都以它为锚点** |

**第一轮（uniform+uniform + lr 2e-5 + warmup 0）实测崩盘**（`ABLATION_448_P8_GPP64_NEXT_ROUND.md` §1）：

| 指标 | 值 |
|---|---|
| train PSNR 峰值 | 40.1364 @ step 6700 |
| 谷值 | **4.5919** @ 17460 |
| 末值 | 15.2687 @ 46280 |
| 有效 batch | 4 卡 × 2 = 8 |
| `NaN` / `exp448-nan` | 0 / 0（**不是数值问题，是配方问题**） |

诊断（`NEXT_ROUND.md` §5.3，黄区实测）命中两类：
- **R1 优化失稳**：`collapse`（PSNR 低于均值基线占比 >5%）+ `loss_rise`（loss 从最小值上升 >50%）
- **R2 几何退化**：`depth_collapse`（末档/首档 depth 中位数比值 < 0.7，高斯向 near_plane 集中）

**⚠️ R2 的机制**：`uniform+uniform` + `target_has_input: true` ⇒ target ≡ input ⇒ **完全没有新视角监督**
⇒ 模型可以走「高斯贴输入相机」的捷径（作弊几何）。**lr 调小治不了这个**——优化稳定后捷径仍在。

**E3 的修法（三项一起改，E3 一次消除两个机制）：**
```yaml
data:
  input_frame_select_type: uniform
  target_frame_select_type: random     # ← E3 关键改动：引入 held-out 监督，消除作弊自由度
  target_has_input: true
  shuffle_input_prob: 0.0
  reverse_input_prob: 0.5
  square_crop: true
  scene_scale: 1.0
  seed: 777
training:
  lr: 0.00001                         # ← E3：2e-5 → 1e-5（按有效 batch 8 vs 官方参考 16 线性缩放）
  warmup: 2000                        # ← E3：0 → 2000（2Xplat/FineSplat 原生支持，不需补丁）
  checkpoint_every: 2000              # ← E3：5000 → 2000（5000 档恰好漏掉 6700 峰值）
```

**⚠️ 换 `random` target 后必须知道的三件事：**

1. **train 曲线口径变了**：不再是纯自重建，变成「~82% held-out 混合」口径，
   **不能与第一轮的自重建曲线逐点比较**。
2. **best ckpt 判定要换指标**：`uniform`（自重建）下用 train loss 即可；
   `random` 下 train loss 是混合口径，**best 判定须改用 eval/heldout 指标**。
3. **评测必须 self / heldout 分开报**（`ABLATION_448_P8_GPP64.md` §2.1 明写
   「位姿已知 ≠ target 必须等于 context」——自重建与未输入视角重建是**两个任务**）。

**其余采样键的说明：**
- `dynamic_dataset.py:99-131` 读这些键。
- `square_crop: true` 是 2Xplat/FineSplat **原生**支持（`_resize_to_cover` + `_center_square_crop`，PIL LANCZOS），
  960×540 → scale=max(448/540, 448/960)=0.8296 → 796×448 → 中心裁 448²（**横裁 174 px**）。
- `reverse_input_prob: 0.5` 只改组顺序、不改组内成员（`group_size=2`）。
  **若做自重建断言必须用集合比较**（`sorted(input) == sorted(target)`），逐位比会失败。

> 📌 **给同事的一句话**：如果目标是「复现一个能用的 448/p8/gpp64 基线」，**直接用 E3 配方**
> （random + lr 1e-5 + warmup 2000 + ckpt_every 2000），**不要用第一轮的 uniform+uniform**——
> 那一轮已经用 46K 步的实测证明了它会崩。

### 5.6 高斯参数化（bias 必须跟 gpp 走）

```yaml
model:
  group_size: 2          # 10 // group_size 必须整除（_run_stage2_blocks 的 "(b g v)" rearrange）
  in_channels: 12        # raymap 9 + image 3
  gaussians:
    sh_degree: 1
    opacity_degree: 0    # view-independent opacity（官方 stage1.yaml 值）
    near_plane: 0.01
    far_plane: 1000000.0
    scale_bias: -6.9     # ⚠️ 见下方推导，**不是官方的 -5.5137**
    scale_max: -1.2
    opacity_bias: 4.0    # 官方 stage1.yaml（1-b 微调阶段）值
    align_to_pixel: true
    max_dist: 500.0
```

**`scale_bias` 为什么是 `-6.9` 而不是官方的 `-5.5137`：**

- 官方 `-5.5137 = -6.9 + ln(4)`，`ln(4)` 是「1 个高斯覆盖 2×2 像素 cell」的二维放大补偿
  （官方 gpp=4 → `side=2` → `stride=2`）。
- 本任务 gpp=64 → `side=8` / `stride=1`，1 个高斯覆盖 **1×1** 像素 cell，**不需要补偿** → 取 `-6.9`。
- 佐证：官方 1-a `app_backbone_pretrain.yaml` 就是 `-6.9`；2Xplat 官方
  `train_update_dynamic.yaml:23` 也是 `-6.9`；MVP 官方 `train_stage1.yaml:24` 也是 `-6.9`。
- ⚠️ **这是推导值**。若未训练基线（迁移后直接评测）异常，应把 `-6.9` 与 `-5.5137` 各跑一次对照。

**`opacity_bias: 4.0` 的真实链路（必须乘 C0）：**
```
alpha = sigmoid( Σ_k bases_k · coeffs_k ) = sigmoid( 0.2820948 × (dc_pred + bias) )
```
DC=0 时初始 α：`-2.0` → 0.363；`+4.0` → 0.756。
但**真实权重里 `dc_pred` 不是 0**（迁移产物训过 100K+ 步），所以 step-0 的 α 分布**要实测**，不能靠初始值推理。

### 5.7 训练超参（**E3 配方**，第一轮的值已证伪）

```yaml
training:
  use_amp: true
  use_tf32: true          # ⚠️ 2Xplat 的 train.py 硬编码 allow_tf32=False；自己写入口时自行决定
  amp_dtype: bf16

  num_views: [10]         # 单桶
  target_views: [10]
  res_dict:
    - [448, 448]
  batch_size_per_gpu: [1] # ⚠️ 显存未知，先 1，冒烟实测后再定（E3 实测是 4 卡 × 2 = 8）

  warmup: 2000            # ← E3 值（第一轮是 0，已证伪）；2000/120000 = 1.7% horizon
  weight_decay: 0.05
  beta1: 0.9
  beta2: 0.95
  lr: 0.00001             # ← E3 值（第一轮是 2e-5，已证伪）

  train_steps: 120000     # cosine horizon
  checkpoint_dir: <override>
  checkpoint_every: 2000  # ← E3 值（第一轮 5000 会漏掉峰值，如 6700）
  grad_accum_steps: 1
  grad_checkpoint_every: 1
  grad_clip_norm: 1.0     # ⚠️ 必须有（train.py::clip_and_step 无条件读，缺键 → AttributeError）

  l2_loss_weight: 1.0
  lpips_loss_weight: 0.0
  perceptual_loss_weight: 0.2
  # 注入 GT 相机后这三项恒为 0，但**必须显式设 0**：
  # 权重非 0 时 compute_relative_camera_loss 仍会跑（invert_SE3 + V×V 矩阵乘），白耗算力
  trans_loss_weight: 0.0
  rot_loss_weight: 0.0
  intrinsics_loss_weight: 0.0

  num_threads: 8
  num_workers: 4
  prefetch_factor: 2      # 官方是 8；单样本 20 张 448² float32 ≈ 48MB，8×4 workers 易吃满内存
  print_every: 20
```

> ⚠️ **`perceptual_loss_weight: 0.2` 会触发隐式下载**：`FineSplat/src/model/loss.py:105-119`
> `_load_weights()` 用 `os.system("wget https://www.vlfeat.org/...")`，落点写死
> `pretrained_weights/imagenet-vgg-verydeep-19.mat`（相对 cwd）。
> **`os.system` 失败不抛异常**：wget 挂了会留 0 字节/HTML 文件，接着 `scipy.io.loadmat` 才炸，报错点离真因很远。
> 蓝区已有完整文件（534,904,783 B）→ `if not weight_file.exists()` 会短路。**换仓/换 cwd 时必须先归位。**
> 若下不到，替代是把 `perceptual_loss_weight` 设 0 —— **那是改配方，必须在报告里写明**。

### 5.8 lr 推导（为什么是 1e-5 而不是官方的 2e-5）

`lr` 不是拍脑袋，按**有效 batch 线性缩放**推的（`NEXT_ROUND.md` §2）：

| 项 | 值 |
|---|---|
| 官方 `stage1.yaml` | `num_views: [6,12,24,32]` + `batch_size_per_gpu: [4,2,1,1]`，8 卡 |
| 官方各桶有效 batch | 32 / 16 / 8 / 8 → 桶均值 **16** |
| 与本任务 10v 单档最接近的官方档 | 12v（8×2 = **16**） |
| 参考 batch | **16**（两个口径一致） |
| 本任务有效 batch | 4 卡 × 2 = **8** |
| 线性缩放 | `2e-5 × 8/16` = **`1e-5`** |

> ⚠️ **早先按 batch=1 给出的 `5e-6` 是错的**（实际 batch=8）。`1e-5` 才是与 batch=8 匹配的线性缩放值。
> 若冒烟后 batch 被迫降到 1（有效 batch=4），**lr 要线性缩到 `5e-6`**，并在报告里写明 batch 差异。

**为什么第一轮的 2e-5 + warmup 0 会崩**（`NEXT_ROUND.md` §2.3）：
cosine horizon 120K，step 8000 处 `lr ≈ 2e-5 × cos(π/2 × 8000/120000) ≈ 1.99e-5`——
**发散开始时 lr 几乎还是满值**。配合 `warmup: 0`（Adam 早期二阶矩估计不准），
「lr 对 batch=8 偏大 + 无 warmup」是失稳的合理主因之一。

### 5.9 ⚠️ checkpoint 频率：2000 而不是 5000

`NEXT_ROUND.md` §3：第一轮峰值在 **step 6700**，而 5000 档（5000/10000/15000…）**恰好漏掉最优点**。
2000 档覆盖 6000/8000/10000，**抓住峰值邻域**。

**建议配套（`NEXT_ROUND.md` §3）**：
- **best ckpt**：train loss 滑动平均创新低时额外存一份。
  ⚠️ 但 `random` target 下 train loss 是「~82% held-out 混合」口径，
  **best 判定须改用 eval/heldout 指标**，不能用 train loss。
- **轮转清理**：只保留最近 N 个 + best。N 由实测单 ckpt 大小决定【待核实】。
- 85K 全程 2000 档 = 42 个 ckpt（5000 档是 17 个）。**先确认磁盘够**。

---

## 6. 训练入口该长什么样

### 6.1 官方有什么、缺什么

| 官方已有（直接用，别重写） | 位置 |
|---|---|
| `Stage1Model`（含训练分支 `_training_forward` + `LossComputer`） | `src/model/stage1.py` |
| `get_train_data_loader` | `src/datasets/__init__.py:44` |
| `create_optimizer` / `create_lr_scheduler` | `src/utils/training_utils.py:51` / `:110` |
| `auto_resume_job` / `save_checkpoint` / `update_ema` | `src/utils/training_utils.py:167` / `:222` / `:251` |
| `log_to_console` / `log_to_wandb` | `src/utils/training_utils.py:297` / `:319` |
| `init_config`（支持 `--config` + `key=value` CLI override） | `src/utils/init_utils.py:40-58` |

**缺**：Stage-1 的 DDP 训练主循环（官方 README 让你去 2Xplat 跑）。

### 6.2 入口脚本骨架（建议）

放在 `media_code` 仓的 `finesplat/` 下，**薄壳，转调官方 `Stage1Model`**，不要复制官方代码：

```
1. init_config()                      # 官方，支持 --config + key=value
2. init_distributed / DDP
3. model = Stage1Model(config)        # 官方；inference_mode 由 config 有无 inference 段决定
4. model.load_ckpt(config.inference.ckpt_path)   # 官方，读 ema
5. data_loader = get_train_data_loader(config, ...)
6. optimizer = create_optimizer(...)  # 官方
7. lr_scheduler = create_lr_scheduler(...)        # 官方
8. auto_resume_job(...)               # 官方
9. 训练循环：forward → loss → backward → clip_and_step → update_ema → save_checkpoint
```

### 6.3 ⚠️ 四个必须注意的实现点

1. **`inference_mode` 的双刃剑 —— 已实测出解法，照做**：
   配置含 `inference:` 段 → `stage1.py:727` `inference_mode=True` → **三个后果**：

   | # | 后果 | 位置 | 处置 |
   |---|---|---|---|
   | a | `camera_mode` 从 `config.inference.camera_mode` 取（**这是我们要的**） | `stage1.py:728-731` | ✅ 设 `gt_pose_gt_intr` 跳过 DA3 |
   | b | **不建 `LossComputer`** | `stage1.py:794-796` `if not self.inference_mode` | 🔴 手动补建（见下） |
   | c | **`forward` 走 `_inference_forward`，不返回 loss** | `stage1.py:1038-1040` | 🔴 **必须显式调训练分支**（见下） |

   **后果 c 是最容易踩的坑**：`stage1.py:1025-1040` 的 `forward` 末尾是
   ```python
   if not self.inference_mode:
       return self._training_forward(gaussians, cameras, target_data_dict, input_data_dict)
   return self._inference_forward(gaussians, cameras, target_data_dict, input_data_dict)
   ```
   `inference_mode=True` 时**永远走不到 `_training_forward`**，返回的 edict 里**没有 `loss_metrics`**
   （`_inference_forward` 只返回 `input/target/render/gaussians/cameras`）。
   → **光补 `LossComputer` 没用，训练循环拿不到 loss。**

   **实测可行解法**（已跑通）：入口里**不走 `model.forward()`**，而是显式调训练路径：

   ```python
   from src.model.loss import LossComputer
   model = Stage1Model(config)
   model.loss_computer = LossComputer(config)   # 补后果 b
   model.train()
   model.loss_computer.eval()                   # 见下方警告

   # 训练步：显式复刻 forward 的前半段 + 调 _training_forward（绕开后果 c）
   cameras = model.geometry_backbone.predict_cameras(input_dict, target_dict)
   raymap_images, Ks, i_w2c = model._build_raymap_input(
       input_dict, cameras.pred_i_fxfycxcy, cameras.pred_i_c2w)
   gaussians = model.appearance_backbone.predict_gaussians(
       raymap_images, i_w2c, Ks,
       cameras.pred_i_fxfycxcy, cameras.pred_i_c2w, cameras.pred_t_c2w)
   out = model._training_forward(gaussians, cameras, target_dict, input_dict)
   loss = out.loss_metrics["loss"]
   ```

   实测（补建 + train + load_ckpt 全部通过）：
   ```
   inference_mode: True camera_mode: gt_pose_gt_intr
   has loss_computer: False          ← 官方没建
   manual loss_computer OK: LossComputer
   appearance.training = True | loss_computer.training = True
   load_ckpt: 0
   ```

   > ⚠️ **`LossComputer.__init__` 依赖 `config.training` 的 loss 权重键**（`loss.py:197-209`）：
   > `lpips_loss_weight` / `perceptual_loss_weight`。这两个键**必须存在**。
   > `perceptual_loss_weight > 0` 会建 `PerceptualLoss()` → 触发 §5.7 末尾说的 VGG19 wget。
   >
   > ⚠️ **`loss_computer.training` 实测是 `True`**：`stage1.py:889-894` 的 `train()` 只在
   > `not self.inference_mode` 时才 `self.loss_computer.eval()`。手动补建后它不在那个分支里，
   > **`LossComputer` 里的 VGG/LPIPS 会处于 train 模式**（虽然 `_init_frozen_module` 已
   > `requires_grad_(False)` + `module.eval()`，但外层 `model.train()` 会再翻回来）。
   > **保险做法：补建后显式 `model.loss_computer.eval()`**，并在报告里记一笔。
   >
   > ⚠️ **调私有方法 `_training_forward` / `_build_raymap_input` / `predict_gaussians` 是
   > 「薄壳复用官方实现」的必要代价**（它们都是官方内部 API）。**必须在交付说明里写明这一点**，
   > 并说明「没有改动官方任何一行代码」。若不接受调私有方法，替代方案是自己写 loss
   > （photometric + perceptual），但那要重写 `LossComputer` 的加权逻辑，**不推荐**。
   >
   > 💡 **另一条更干净的思路（值得先评估）**：`predict_cameras` 在 `inference_mode=False` 时
   > **也会跑 DA3**（`stage1.py:143-151`，训练走 `_forward_and_normalize` 联合前向）。
   > 所以「训练分支 + GT 相机」在官方实现里**本身就不共存**——`camera_mode` 是 inference-only 的。
   > 若要「训练分支 + 跳过 DA3」，**只能**用上面的显式调用法，或给 `predict_cameras` 打补丁。
   > **二选一，别混。**

2. **`model.train()` 有自定义实现**：`stage1.py:889-894` 重写了 `train()`，
   会把 `appearance_backbone.training` 同步、把 `loss_computer` 设 eval（仅 `not inference_mode` 时）。
   **别绕过它**，直接调 `model.train()`。

3. **`use_tf32`**：官方 2Xplat `train.py:213-214` 硬编码 `allow_tf32=False`（数值稳定），
   `train_finesplat.py:222-223` 硬编码 `allow_tf32=True`。自己写入口时**必须显式选一个并记录**。

4. **wandb**：`training_utils.py:319 log_to_wandb` 需要 `wandb.init` 已调用。
   官方 `init_wandb_and_backup` 会断言 `api_keys.yaml` 存在且 `wandb` 非空。
   蓝区可联网，但**建议 `WANDB_MODE=offline`** 避免干扰；离线时 `api_keys.yaml` 只需 `wandb: <非空占位>`。

---

## 7. train / infer 运行方式（交付时必须写清）

### 7.1 训练（交付形态）

```bash
cd /data/00950754/repos/FineSplat        # 官方 init_wandb_and_backup 按相对路径找 pretrained_weights/
export PYTHONPATH=/data/00950754/repos/FineSplat:$PYTHONPATH

# 8 卡 DDP
torchrun --nproc_per_node 8 \
  /data/00950754/code/media_code/finesplat/<你的入口>.py \
  --config /path/to/exp448_p8_gpp64_stage1.yaml \
  model.patch_size=8 \
  model.gaussians_per_patch=64 \
  data.data_path=<清单> \
  inference.ckpt_path=<起点权重> \
  training.checkpoint_dir=<输出目录>
```

> 官方 `init_config`（`init_utils.py:46-58`）支持 `--config` + 任意 `key=value` override
> （`OmegaConf.from_cli`），**路径类键建议走 override 而不是写死 yaml**。

**⚠️ `train_steps` 与停机点必须分开（我们踩过的坑）：**

- `train_steps` 是 **cosine horizon**（决定 lr 曲线形状）
- 停机点决定实际跑多少步
- **两者不能混写**：混写会让 lr 曲线形状与历史对照不同，对照链失效

官方 FineSplat 的 `train_finesplat.py` 用的是 `train.num_steps`（**没有独立的 stop 键**），
而 2Xplat 的 `train.py` 是 `train_steps × grad_accum_steps`（**也没有 stop_steps**）。
→ **自己写入口时，必须自己实现「horizon 与停机点分离」**，别让两者绑定。

**先冒烟再正式**：200 步只测两件事——**显存峰值**（定 `batch_size_per_gpu` 能否到 2）、
**s/step**（估算总时长）。冒烟时 **`train_steps`（cosine horizon）必须保持 120000 不变**，
只改停机点，否则 lr 曲线形状变了、历史对照失效。

**冒烟通过后要回填的数字**（这些是【待核实】，必须实测）：
- 显存峰值 → 定 batch（E3 实测是 4 卡 × 2 = 8 有效）
- s/step → 估总时长
- 无 OOM / 无 NaN / 无 Inf
- 头形状必须是 `(1472, 1024)`，**missing 键只能来自 `loss_computer.*`**

### 7.2 推理（官方原生入口，直接用）

**Stage-1 单独评测**（官方 README:114 明写这个用法）：

```bash
cd /data/00950754/repos/FineSplat
python -m src.commands.inference_finesplat \
  --config src/configs/DL3DV/eval/6v/posed.yaml \
  inference.ckpt_path=<你的 stage1 权重> \
  inference.checkpoint.ckpt_path=null
```

> `inference_finesplat.py:3-5` 注释：空 `checkpoint.ckpt_path` → Stage-2 head 零初始化
> = **Stage-1-only 对照，走同一条 decode 路径**。

**⚠️ 推理的三个口径坑：**

1. **`inference.yaml` 的 bias 必须与训练一致**。官方 `inference.yaml` 用
   `scale_bias: -6.9` / `opacity_bias: -2.0` / `opacity_degree: 2`，而官方 `stage1.yaml` 用
   `scale_bias: -5.5137` / `opacity_bias: 4.0` / `opacity_degree: 0`。
   **本任务训练用 `-6.9` / `4.0` / `opacity_degree 0`，推理配置必须对齐**，否则高斯尺度/透明度系统性偏移。
2. **推理必须同样设 `patch_size=8` / `gaussians_per_patch=64` / `resize 448`**，
   否则 `load_ckpt` 形状不匹配。
3. **PSNR 必须说清是 self（输入视角）还是 heldout（留出视角），两个数分开报。**
   官方 `metric_utils.py` 评 target。**E3 用 random target，self/heldout 是两个不同口径**，
   混着报等于没报。参考 `ABLATION_448_P8_GPP64.md` §2.1：
   「位姿已知 ≠ target 必须等于 context」，自重建与未输入视角重建是**两个任务**。

---

## 8. 交付物清单

1. **训练入口脚本**（`media_code/finesplat/<编号>_*.py`，薄壳，转调官方 `Stage1Model`）
2. **改好的 yaml**（`media_code/finesplat/configs/stage1/exp448_p8_gpp64_stage1.yaml`）
3. **10 视角补丁**（`FineSplat/src/datasets/dynamic_dataset.py` 加 `10:` 条目）
   —— ⚠️ 这是**唯一必须改官方源码**的地方，**要在交付说明里显式列出**
4. **一份 README**：train / infer 的完整命令、起点权重怎么配、显存与步速实测值
5. **【待核实】清单**：所有推导值（`scale_bias=-6.9`、`10:(40,75)`、显存、步速）标注清楚

---

## 9. 已知风险与【待核实】

| # | 项 | 状态 |
|---|---|---|
| 1 | **`inference` 段 ↔ 训练分支的矛盾** | ✅ **已实测出解法**（§6.3 第 1 条：补 `LossComputer` + 显式调 `_training_forward`）。**这是本任务最大的实现风险点，先把这条路走通再写别的** |
| 2 | `scale_bias: -6.9` | 推导值，未在 p8/gpp64 上实测对照 `-5.5137` |
| 3 | `_FRAME_DIST_BY_NUM_INPUTS[10] = (40,75)` | **线性内插，非官方实测** |
| 4 | 448²/10v/200,704 高斯每视角的**显存峰值** | 【待核实】必须冒烟实测 |
| 5 | **s/step** 与总时长 | 【待核实】必须冒烟实测 |
| 6 | `batch_size_per_gpu` 取 1 还是 2 | 【待核实】由显存实测决定 |
| 7 | 迁移后 step-0 的 α 分布 | 【待核实】`dc_pred≠0`，不能靠初始值推理 |
| 8 | env 的 torch 2.8.0+cu126 vs 官方 README 的 2.10.0+cu130 | 已实测可用，但**与官方版本不一致** |
| 9 | `data_path` 清单（10347 场景）与官方 `src/data/dl3dv_train.txt`（20697 行，指向 **480P**）**不是同一份** | ⚠️ 别混用，见下 |

> ⚠️ **清单陷阱**：2Xplat 仓里的 `src/data/dl3dv_train.txt`（1345110 B / 20697 行）实测首行指向
> **`/data/sata/00950754/dl3dv/dl3dv_480_fs/train/...`**（480P）。
> 本任务要用 **960P**，必须用 `dl3dv_960_fs` 的清单。**不要直接抄 2Xplat 仓里那份。**

---

## 10. 纪律要求

- **代码只在本机 `C:\code\media_code` 改、本机 commit**；用户手动 push → 服务器 pull 后运行。
  **AI 不得 push。**
- commit：`<项目名>: <简短描述>`，标题一行 + 正文 ≤3 行，完成即提交。
- 官方仓（`/data/00950754/repos/FineSplat`）**除 §8 第 3 条的 10 视角补丁外，不要改**。
- **不要用 `/data/00950754/repos/2Xplat`**（已被打过一堆实验补丁，会把别人的实验配置带进来）。
- 长跑脚本运行期间**禁止编辑脚本自身**（bash 按字节偏移边读边执行，改动会导致语法错误）。
  启动时先 `cp` 一份快照到日志目录，跑快照。
- 数字、引文、代码路径**必须能回原文核对**；不确定就标【待核实】。
