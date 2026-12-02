# FineSplat 官方训练代码分析：Dataloader / 网络结构 / 训练参数 / 训练 Loss

> 分析对象是**三个官方仓的训练代码**，不是本仓的复现脚本：
>
> | 仓 | commit | 本机落点 |
> |---|---|---|
> | MVP | `a2030d43cd40d11fd3c244c272bf3300cc1ddecd` | `C:/code/MVP` |
> | 2Xplat | `40e7a224271d7df4eca6c2629acb7635bcf81d9b` | `C:/code/2Xplat` |
> | FineSplat | `886513cce8c0260ba46f01cfaa7830961fc70f9b` | `C:/code/FineSplat` |
>
> 每个结论后面都标了 `file:line`，可直接回去核对。凡"官方本身不一致"的地方单独标
> ⚠️，不偷偷抹平。复现侧的补丁见 [STAGE1_REPRO_AUDIT.md](STAGE1_REPRO_AUDIT.md) /
> [STAGE1_ALIGNMENT.md](STAGE1_ALIGNMENT.md)，本文只讲**官方代码本身怎么写的**。

---

## 速查：八个关键数一眼看完

> 后面全是推导。只想拿参数的人看这一节就够，每个数都标了出处章节。
>
> 1 输入图数 · 2 分辨率 · 3 预处理 · 4 子阶段网络 · 5 高斯数 · 6 token 数 ·
> 7 训练参数 · 8 损失函数

### ① **输入图数**：context 6/12/24/32，target 另算

**三段完全相同**，都是 `training.num_views = [6,12,24,32]`，
**每步随机抽一个桶**（不是按比例轮转，不是课程式切换）。

| 段 | context | target | 每样本图数 |
|---|---|---|---|
| 1-a / 1-b | **6 / 12 / 24 / 32** | **6 / 6 / 8 / 4** | 12 / 18 / 32 / 36 |
| 1-c | **6 / 12 / 24 / 32** | **6 / 6 / 6 / 1** | 12 / 18 / 30 / 33 |
| Stage-2 / e2e | **6 / 12 / 24 / 32** | **6 / 6 / 6 / 1** | 12 / 18 / 30 / 33 |

⚠️ **`data.num_input_frames: 32` 对训练无效** —— 它只被 `InferenceDataset` 读
（`src/datasets/dataset.py:115`），训练走 `DynamicInputDataset` 的
`num_views_to_input` 参数。改它不会改变训练采样。完整证据链见 §1.1-D。

### ② **分辨率**：一律 224×224，四桶同分辨率

| 段 | 计算分辨率 | 出处 |
|---|---|---|
| 1-a / 1-b | **224 × 224** | `res_dict` 4×`[224,224]`，`square_crop: true` |
| 1-c | **224 × 224** | `resize_h/w: 224`，`square_crop: true` |
| Stage-2 / e2e | **224 × 224** | `res_dict` 4×`[224,224]` |
| MVP `train_stage3.yaml`（另一条线） | **544 × 960** | `res_dict` 4×`[544,960]` |

**桶不改分辨率** —— 四档 `res_dict` 完全相同，视角多了不涨价分辨率，只涨价 attention。

⚠️ DL3DV 原图是 480×270 一带，224² 是**计算分辨率**，不是存储分辨率。

⚠️ **1-a 的 224 与 MVP 硬编码网格冲突（官方 bug，必须打补丁才跑得起来）**：
`model/mvp.py:216-229` 在 `train_stage == 1` 分支把 PRoPE 表**写死**成
`patches_x=30, patches_y=16, image 480×256`（那是 patch_size=8 的 480×256 配置），
而 1-a 的 yaml 是 `resize 224, patch 4` → stage2 网格 28×28、stage3 14×14。
`prope_custom.py:280` 有硬断言
`assert seqlen == cameras*patches_x*patches_y + cameras*num_register_tokens`，
**224 输入下必然触发 AssertionError**（以 6v 桶、group_size=2 → 每组 2 视角为例：
实际 `seqlen = 2×28×28 + 2×4 = 1576`，硬编码只认 `2×30×16 + 2×4 = 968`）。
FineSplat 的同名构造是参数化的（`patches_x = width // (patch_size*2)`,
`stage1.py:825-826`）—— 官方私有 MVP 必然也如此。
本仓适配见 `STAGE1_ALIGNMENT.md:341-349`（`stage1ab_setup.py` 字符串替换为参数化版）。

### ③ **输入预处理**：两仓做法不同，别混用

| | MVP 桶式（1-a/1-b） | FineSplat/2Xplat（1-c/Stage-2） |
|---|---|---|
| 缩放 | `cv2.resize` **直接拉伸到 224×224**（不管长宽比） | `resize_to_cover`：**等比放大到覆盖** 224×224 |
| 裁剪 | 无（拉伸已到位） | `center_square_crop` 居中裁到 224×224 |
| 重采样核 | **cv2 默认（bilinear）** | **LANCZOS**（`resize_mode: lanczos`） |
| 内参 | `fx*new_w/w`、`fy*new_h/h` | 先按等比 `scaled/orig` 缩，再减裁剪偏移 |
| 入口 | `MVP/data/dataset.py:18-40` | `src/utils/dataset_utils.py:34-75` |

**后果**：MVP 那条会把 16:9 的画面**横向压扁**（长宽比失真，FOV 变形）；
FineSplat 那条保住长宽比、裁掉两侧。同样的 224×224，**两仓看到的视野不一样**。
做数值对拍必须先统一这条，否则 PSNR 差几个 dB 也说不清是谁的问题。

四仓共同的两步（在以上之前/之后）：

1. **射线图构造**（`stage1.py:_compute_offset_rays`）：不动图像，把 `c2w` + `K` 烘成
   12 通道输入 `[ray_o(3), ray_d(3), o×d(3), image*2-1(3)]`
2. **位姿归一化**（`dataset_utils.py:_normalize_poses_to_input_frame`）：
   `world → 平均相机系` + 平移缩放到 `max|t| = 1`。**手性约定**
   `right = cross(down, forward)` 写反会导致重建镜像（§1.5）

### ④ **子阶段网络结构**：三段 Transformer，交替单视图/跨视图

| 段 | 层数 | 宽度 | 序列长度 | 注意力范围 | 降采样 |
|---|---|---|---|---|---|
| stage1 | **2** | **256** | **56×56 + 4 = 3140 / 视角** | **仅单视图** | 输出后 2×2 池化 |
| stage2 | **4** | **512** | **28×28 + 4 = 788 / 视角** | **组内**（group_size=2） | 输出后 2×2 池化 |
| stage3 | **8** | **1024** | **14×14 + 4 = 200 / 视角**，全局 `200×v` | **全局跨视图** | — |

**关键机制（决定显存）**：

- **偶数块单视图、奇数块跨视图**（`i % 2 == 0` → `prope=False`）。
  所以 stage1 全单视图、stage2/3 一半一半。代码：`_run_stage2_blocks` / `_run_stage3_blocks`
- **stage3 是全局跨视图**：`v` 个视角的 token 拼成一条 `200v` 长的序列做 self-attention。
  这才是 `O(v²)` 的来源 —— 视角翻倍，attention 面积翻 4 倍。
  **32v 桶 OOM 就是这条造成的，不是图数**（推导见 §1.3）
- **降采样靠 depthwise Conv2d(k=2,s=2)**（`merge_block1/2`），**不是** token 合并或 pooling
- **register tokens** 每视角 4 个，靠 `resize_block1/2`（`nn.Linear`）升维跟着走
- **PRoPE** 把相机几何编进 Q/K/V：`head_dim=64` 分三段 `[0:32]` 投影矩阵、
  `[32:48]` RoPE-x、`[48:64]` RoPE-y（§2.4）

### ⑤ **高斯数量**：每补丁 16 个 → 4 个，这是 1-b 的分水岭

| 段 | `patch_size` | 高斯/补丁 | 高斯/视角 | 每补丁输出行数 |
|---|---|---|---|---|
| 1-a | 4 | **16**（= `patch_size²`，4×4 子网格） | **50,176** | **224**（16×14 维） |
| 1-b | 4 | **4**（`gaussians_per_patch`，2×2 子网格） | **12,544** | **92**（4×23 维） |
| 1-c | 4 | **4** | **12,544** | **92** |
| Stage-2 / e2e | 4 | **4** | **12,544** | **92** |

⚠️ **1-a 的 16 不是配置项**：MVP 没有 `gaussians_per_patch` 这个键，高斯数是
`self.config.model.patch_size ** 2`（`MVP/model/mvp.py:306` 硬算），即**一个像素一个高斯**。
从 1-b 起才引入 `gaussians_per_patch: 4` 显式配置（`stage1.py:743-749`），
并校验它必须是完全平方数、且 `patch_size % sqrt(gpp) == 0`。

**raw 维度也换了布局**：1-a 是 `[xyz 3 | color | scale 3 | rot 4 | opacity]` = **14 维**；
1-b 起前面多插了 `[depth 1 | image_offset 2]` = **23 维**（§2.6）。

**每步总高斯量**（8 卡）：

| 段 | 6v 桶 | 32v 桶 |
|---|---|---|
| 1-a/1-b | 301,056 × 32 × 8 = **77.1 M** | 1,605,632 × 8 × 8 = **102.8 M** |
| 1-c/Stage-2 | 75,264 × 4 × 8 = **2.41 M** | 401,408 × 1 × 8 = **3.21 M** |

⚠️ **1-a/1-b 的高斯量恰好是 1-c 的 32 倍**（16 高斯/补丁 ÷ 4 = 4，batch 再差 8 倍，
`4×8 = 32`）。但 1-a/1-b **不跑 DA3** —— 两者的显存
瓶颈完全不在一个地方，不能互相外推（§1.3）。

### ⑥ **token 数量**：与高斯数是两回事

| 段 | token/视角 | 6v 全局 | 32v 全局 |
|---|---|---|---|
| stage1 输出（=高斯头输入） | 56×56 = **3136** | 18,816 | 100,352 |
| stage2 输出 | 28×28 = **784** | 4,704 | 25,088 |
| stage3 输入（含 register） | 14×14+4 = **200** | **1,200** | **6,400** |

`stage3` 的 `1,200 / 6,400` 就是 attention 序列长度，直接决定显存
（`batch × seq²`，见 §1.3）。**token 数 ∝ v，attention 显存 ∝ v²。**

### ⑦ **训练参数**：六份配置的主差异

| 项 | 1-a | 1-b | 1-c | Stage-2 | e2e |
|---|---|---|---|---|---|
| 步数 | **120K** | **120K** | **5K** | **20K** | **10K** |
| lr | **2e-4** | **2e-4** | **2e-5** | **1e-4** | **2e-5** |
| warmup | **3000** | **3000** | **0** | **200** | **200** |
| schedule | cosine | cosine | cosine | **wsd** | cosine |
| batch/GPU | **[32,16,8,8]** | 同 | **[4,2,1,1]** | **同 1-c** | 同 |
| grad clip | **无** | 无 | **1.0** | 1.0 | 1.0 |
| AMP | bf16 | bf16 | bf16 | bf16 | bf16 |
| tf32 实际值 | True | True | **False**（代码硬编码） | **True** | **True** |

完整六份（含 MVP stage3）见 §3.1；tf32 三方矛盾见 §3.4。

### ⑧ **损失函数**：三条路径，别混

| 路径 | 用在哪 | 组成 |
|---|---|---|
| **A** MVP `LossComputer` | 1-a / 1-b | `mse×1.0 + lpips×0 + perceptual×0.2` + **opacity 正则 ×0.001** |
| **B** FineSplat `LossComputer` | 1-c（2Xplat） | A 的四项 + `trans×10 + rot×0.1 + intrinsics×0.5` |
| **C** 手工拼 `train_finesplat.py` | Stage-2 / e2e | `mean_passes(mse) + 0.2×mean_passes(perceptual)`，**无相机项** |

三个要点：

- **1-a/1-b 没有任何相机 loss**（`LossComputer` 签名里就没有 `cam_info`）
- **相机项用相对位姿**，因为绝对位姿依赖坐标系 gauge（§4.2）
- **Stage-2 的分母是 4，e2e 是 5**（多一个 `render0`），跨阶段比 loss 数值是错的

---

## 0. 先看全貌：四段训练链与代码归属

FineSplat 的 Stage-1 不是"一个模型训一次"，而是**四段串联**，每段跑在**不同的官方仓**里。
这是理解后面所有细节的前提——同一个 `dim1=256` 在四段里指的可能是完全不同的采样器。

| 段 | 配置文件 | 入口脚本 | 所在仓 | 模型 class | 步数 | 训练什么 |
|---|---|---|---|---|---|---|
| 1-a | `stage1/app_backbone_pretrain.yaml` | `train_stage3.py`（见 §0.1） | MVP | `model.mvp.MVPModel` | 120K | 外观骨干，像素对齐头，SH0 |
| 1-b | `stage1/app_backbone_finetune.yaml` | `train_stage3.py` | MVP | `model.mvp_offset.MVPModel` | 120K（85K 交接） | 外观骨干，patch 头，SH1 |
| 1-c | `stage1/stage1.yaml` | `src/commands/train.py` | **2Xplat** | `src.model.model.TwoExpertModel` | 5K | 几何(DA3)+外观联合 |
| 2 | `stage2/stage2.yaml` | `train_finesplat.py` | FineSplat | `src.model.stage1.Stage1Model` | 20K | 加 Stage-2 误差反馈 |
| e2e | `finesplat/end_to_end.yaml` | `train_finesplat.py` | FineSplat | `src.model.stage1.Stage1Model` | 10K | 端到端解冻 |

**关键认知**：`stage1.yaml` 虽然物理上放在 FineSplat 仓的 `src/configs/` 下，但
`class_name` 指向 `src.model.model.TwoExpertModel`，而 FineSplat 仓**没有** `src/model/model.py`
（`ls FineSplat/src/model/` = `depth_anything/ dpt_head.py gaussians.py loss.py prope_custom.py
ptv3/ sh_eval.py stage1.py stage2.py transformer.py`）。它的注释也写明"Run from the 2Xplat
repository"（`FineSplat/src/configs/DL3DV/train/stage1/stage1.yaml:3-4`）。所以
**1-c 的实际代码是 2Xplat 仓**，FineSplat 只贡献了那份 yaml。

同理 `Stage1Model`（`src/model/stage1.py`）和 `TwoExpertModel`（2Xplat `src/model/model.py:659`）
是**两份平行的实现**，结构同源但代码不共享。Stage-2/e2e 用前者，1-c 用后者。

### 0.1 ⚠️ 官方入口的三个断链

这三处是公开仓的真实接口缺口，不是配置笔误。已在本仓审计文档中固化
（`STAGE1_REPRO_AUDIT.md`「三个阻塞及证据」）。

**(1) 1-a/1-b 指定的 `train.py` 吃不了桶化 batch。**
`app_backbone_pretrain.yaml:75-79` 写 `batch_size_per_gpu: [32, 16, 8, 8]`（list），
而 `MVP/train.py:75-80` 原样把它塞进 `DataLoader(batch_size=batch_size_per_gpu, ...)`。
torch 会报 `batch_size should be a positive integer`。
同仓的 `train_stage3.py:70-76` 走 `get_train_data_loader()`（`MVP/data/__init__.py:35`），
内部用 `batch_sampler=dataset.make_sampler(...)` 才能吃 list。

**(2) 1-b 的模型文件不存在。**
`app_backbone_finetune.yaml:9` 指定 `model.mvp_offset.MVPModel`，公开 MVP main 无
`model/mvp_offset.py`。本仓按 FineSplat 公开源码重建了一份，见
`finesplat/mvp_offset.py`（逐条出处写在文件头 1-31 行）与 §2.6。

**(3) 1-c 的头接不上 1-b 的头。**
同一 Stage-1 配置下 2Xplat 的 decoder 输出 `[368, 1024]`（16 高斯/补丁 × 23 维），
FineSplat 是 `[92, 1024]`（4 高斯/补丁 × 23 维）。2Xplat 构造路径**没有**
`_expand_gaussian_head` 转换（`FineSplat/src/model/stage1.py:1094-1162` 独有），
直接 `load_state_dict` 会因尺寸不匹配报错。

### 0.2 MVP 仓里有**两套并行**的数据入口

这一点极易踩坑，因为两套代码同名不同义：

| | 顶层 `dataset.py` | `data/` 包 |
|---|---|---|
| 类 | `class Dataset(torch.utils.data.Dataset)` | `class Dataset(BaseDataset)`（`data/dataset.py:44`） |
| 被谁用 | `train.py:71-74`（`dataset_name: dataset.Dataset`） | `train_stage3.py:13,70`（`from data import get_train_data_loader`） |
| batch | 固定 `batch_size_per_gpu`（标量） | 桶式 `DynamicBatchedMultiFeatureRandomSampler` |
| 需要 `config.training.num_views` | ❌ 不需要 | ✅ 必需（`data/base_dataset.py:11-13`） |
| 输入/目标分离 | **位置切片** `[:, :num_input]` / `[:, -num_target:]`（`train.py:158-159`） | 分开存 `input_*` / `target_*` |
| 对应 yaml | `train_stage1.yaml`、`train_stage2.yaml`（标量 batch） | `train_stage3.yaml`（list batch） |

`MVP/configs/train_stage3.yaml` 名字叫 stage3，但里面 `train_stage: 2`（第 74 行）、
`num_views: [16,32,64,128]`、`res_dict: [544,960]`——它是**高分辨率 stage-2 训练配置**，
只是走桶式入口。命名和行为不一致，读的时候不要被名字骗。

1-a/1-b 的 yaml 带 `num_views/target_views/res_dict` + list batch，因此**只能走 `data/` 桶式路径**，
也就是 `train_stage3.py`。本仓的 server 配置已在注释里固化这个判定
（`finesplat/configs/stage1/app_backbone_pretrain.server.yaml:8-12`）。

---

## 1. Dataloader

### 1.1 三套采样器的本质差异

这是三个仓最实质的分歧点。**不是"参数不同"，是"采样范式不同"**。

**A. MVP `train.py` — 普通 DistributedSampler，固定 batch**

> ⚠️ 这条路径只服务 `train_stage1.yaml` / `train_stage2.yaml`（标量 batch）。
> 1-a/1-b/1-c/Stage-2/e2e 五个实际训练段都**不**走它，详见 §1.1-D。

```
train.py:77   datasampler = DistributedSampler(dataset)
train.py:78-87 DataLoader(dataset, batch_size=batch_size_per_gpu, shuffle=False,
                          sampler=datasampler, drop_last=True, persistent_workers=True,
                          pin_memory=False, prefetch_factor=config.training.prefetch_factor)
```

- 每个 batch 的输入视角数**恒定**（由 `data.num_input_frames` 决定，标量，一次取完）
- 一个样本 = 一个 scene 的一段帧窗口，一次取完 input+target 全部帧
- 输入/目标靠**位置切片**分离：
  ```
  train.py:158  input_data_dict  = {k: v[:, :config.data.num_input_frames]  for k, v in batch.items()}
  train.py:159  target_data_dict = {k: v[:, -config.data.num_target_frames:] for k, v in batch.items()}
  ```
  所以 `dataset.py` 里 `torch.cat([input_images, target_images], dim=0)`（`dataset.py:243`）
  的拼接顺序就是这个切片能成立的前提

**B. 2Xplat / FineSplat — 桶式动态 batch**

`DynamicBatchedMultiFeatureRandomSampler`（`FineSplat/src/datasets/batched_sampler.py`，
2Xplat 同结构）：

```
__iter__:
  seed = self.epoch + 777                    # batched_sampler.py:96
  rng  = np.random.default_rng(seed)         # 每 epoch 固定种子，可复现
  sample_idxs = arange(total_size); rng.shuffle
  while ...:
      feat_idxs   = [rng.integers(pool) for pool in self.pool_sizes]   # 抽桶
      batch_size  = feature_to_batch_size_map[feat_idxs[scaling_feature_idx]]
      batch = [(sample_idxs[idx+i], *feat_idxs) for i in range(batch_size)]
      if batch_idx % world_size == rank: yield batch                  # round-robin 分发
```

- `pool_sizes = [len(num_views)]`，`scaling_feature_idx = 0`
  （`FineSplat/src/datasets/base_dataset.py:make_sampler`）
  → **只有一个特征维度**（视角数桶），不存在多特征笛卡尔积
- 每个样本的 tuple 第 2 项起是桶下标，`DynamicBatchDatasetWrapper.__getitem__`
  （`FineSplat/src/datasets/__init__.py:8-27`）见到 `batch_indices[0]` 是 tuple
  就返回**整个 batch 的样本列表**，绕开默认 collate
- `__len__` 用 `max_batch_size` 做**下界估计**（`total_batches = total_size // max_batch_size // world_size`），
  实际产出 batch 数随抽样变化，不是精确值
- key 差异：桶式路径的 `_get_views` 返回 **`input_*` / `target_*` 分开的字段**
  （`FineSplat/src/datasets/dynamic_dataset.py`），不是 MVP 那种拼在一起的 tensor

**C. 桶配置（1-a/1-b vs 1-c/Stage-2 vs 2Xplat）**

| 配置 | `num_views` | `target_views` | `batch_size_per_gpu` | `res_dict` |
|---|---|---|---|---|
| 1-a / 1-b（`app_backbone_*.yaml:75-83`） | `[6,12,24,32]` | `[6,6,8,4]` | `[32,16,8,8]` | 4×`[224,224]` |
| 1-c（FineSplat `stage1.yaml:64-72`） | `[6,12,24,32]` | `[6,6,6,1]` | `[4,2,1,1]` | 4×`[224,224]` |
| 2Xplat（`train_update_dynamic.yaml:44-52`） | `[6,12,24,32]` | `[6,6,6,1]` | `[4,2,1,1]` | 4×`[224,224]` |
| Stage-2 / e2e（`stage2.yaml:49-57`） | `[6,12,24,32]` | `[6,6,6,1]` | `[4,2,1,1]` | 4×`[224,224]` |
| MVP `train_stage3.yaml:60-67` | `[16,32,64,128]` | `[6,6,6,1]` | `[4,2,1,1]` | 4×`[544,960]` |

注意 1-a/1-b 的 batch 是 1-c 的**8 倍**（32 vs 4，在 6v 桶），因为 1-a/1-b 只训外观骨干、
不需要跑 DA3，显存占用完全不同。**不能把两段的 batch 互相套用。**

**D. 「输入图数」到底看哪个键 —— `num_input_frames` 与 `num_views` 的分工**

这是最容易读错的一处：1-a/1-b 的 yaml 里**同时存在** `data.num_input_frames: 32` 和
`training.num_views: [6,12,24,32]`，但**只有后者决定实际训练时的输入视角数**。

| 键 | 段 | 谁读 | 值 | 实际作用 |
|---|---|---|---|---|
| `data.num_input_frames` | `data:` | **只有 `InferenceDataset`**（`src/datasets/dataset.py:115`） | 标量 32 | 推理/评测固定取几帧 |
| `training.num_views` | `training:` | `BaseDataset._set_input_views`（`base_dataset.py:12`） | 列表 | **训练时每桶的 context 数** |

证据链（MVP 桶式路径，2Xplat/FineSplat 完全同构）：
```
MVP/data/base_dataset.py:12   self._set_input_views(config.training.num_views)
MVP/data/base_dataset.py:87   input_view = self._input_views[dict_idx]   # ← num_views[dict_idx]
MVP/data/base_dataset.py:91   views = self._get_views(idx, resolution, input_view, target_view)
MVP/data/dataset.py:89        def _get_views(..., num_views_to_input, num_views_to_target)
                              → 函数体全程用参数，从不读 config.data.num_input_frames
MVP/data/dataset.py           grep num_input_frames → 唯一命中在第 250 行，
                              且位于 if __name__ == "__main__": 块内（自测脚本）
```
FineSplat / 2Xplat 同构：`src/datasets/dataset.py:115` 的读点在 **`InferenceDataset`**
（该文件唯一类，被 `inference_finesplat.py:37` 与全部 `eval/*.yaml` 引用）；
训练用的 `DynamicInputDataset`（`dynamic_dataset.py:43`）走 `num_views_to_input` 参数。

**所以三段的每步输入（context）视角数完全相同：**

| 阶段 | 每步 context 视角数 | 来源 |
|---|---|---|
| 1-a / 1-b | **6 / 12 / 24 / 32**（每步随机抽一桶） | `training.num_views` |
| 1-c | **6 / 12 / 24 / 32**（同上） | `training.num_views` |
| Stage-2 / e2e | **6 / 12 / 24 / 32**（同上） | `training.num_views` |

`num_input_frames: 32` **对训练无效**，是推理配置的遗留键。三段差别只在
`target_views` 与 `batch_size_per_gpu`，不在 context 视角数。

> 复现提示：改 `num_input_frames` 不会改变训练采样；要改输入视角数必须改
> `training.num_views`，且必须与 `target_views` / `batch_size_per_gpu` / `res_dict`
> **等长**（`make_sampler` 用 `enumerate(batch_size_per_gpu)` 建映射，长度不齐会
> `KeyError` 被 `__getitem__` 的 10 次重试吞掉，表现为"样本加载失败"而非报错）。

### 1.2 帧窗口 `_FRAME_DIST_BY_NUM_INPUTS`

| 仓 | 表内容 | 出处 |
|---|---|---|
| FineSplat | `{2:(30,50), 6:(30,50), 12:(50,100), 24:(100,150), 32:(150,200)}` | `dynamic_dataset.py:24-30` |
| 2Xplat | `{6:(30,50), 12:(50,100), 24:(100,150), 32:(150,200)}`（**无 2 视角项**） | `dynamic_dataset.py:24-29` |

FineSplat 多一个 `2` 视角项（给 e2e 的 `num_views` 可能取 2 用）。未命中直接
`NotImplementedError`，**不做兜底**。

MVP 不用这张表，改用配置里的 `min_frame_dist` / `max_frame_dist`：
1-a/1-b 写 `min_frame_dist: all`（`app_backbone_*.yaml:40-41`），
代码把它翻译成 `min_frame_dist = len(frames) - 1; max_frame_dist = min_frame_dist`
（`dataset.py:136-138`）——即**整段视频用满**，只随 `start_frame_idx` 平移。

### 1.3 桶是不是"等算力"——不是，二次项差 7.11 倍

常见误推：四档配 `[4,2,1,1]`、每档 `batch × (context+target)` 恰好是
`4×12=48 / 2×18=36 / 1×30=30 / 1×33=33`（1-c 口径），看起来像"每步图数守恒"，
于是推断四档等算力、显存占用相同。**这个推断是错的**，原因有三层：

**① 图数根本不守恒。** 按 1-a/1-b 官方 `[32,16,8,8]` 与 `target_views [6,6,8,4]`：

| 桶 | context | target | 图/样本 | batch/GPU | 8 卡每步图数 |
|---|---|---|---|---|---|
| 6v | 6 | 6 | 12 | 32 | 256×12 = **3072** |
| 12v | 12 | 6 | 18 | 16 | 128×18 = **2304** |
| 24v | 24 | 8 | 32 | 8 | 64×32 = **2048** |
| 32v | 32 | 4 | 36 | 8 | 64×36 = **2304** |

1-a/1-b 每步在图数 **2048–3072** 之间跳；1-c 按 `[4,2,1,1]` 是 **240–384**。
所谓"凑成 24/24/24/32"在任何一档都对不上。

**② 真正的成本主项是 `batch × seq²`，不是图数。** stage3 是**全局跨视图 attention**
（`_stage3_global_cross_view`，`stage1.py:488-503`），序列长度
`seq = v × (196 + 4) = 200v`（224² / patch4 / 降采样两次 → 14×14=196 patch，+4 register）。
attention 显存与算力都是 `O(seq²)`，乘 batch：

| 桶 | v | batch(1-c) | seq = 200v | `batch × seq²` | 相对 6v |
|---|---|---|---|---|---|
| 6v | 6 | 4 | 1200 | 5.76 M | 1.00× |
| 12v | 12 | 2 | 2400 | 11.52 M | **2.00×** |
| 24v | 24 | 1 | 4800 | 23.04 M | **4.00×** |
| 32v | 32 | 1 | 6400 | 40.96 M | **7.11×** |

**batch 减半只抵掉 seq 翻倍的 2 倍，抵不掉 4 倍。** `[4,2,1,1]` 这个序列的设计意图是
"每步图数大致持平"，但它对 `seq²` 项完全没有约束力 —— 视角数翻倍时序列翻倍、
attention 矩阵面积翻 4 倍，而 batch 只降到 1（已经降无可降）。

**③ 显存还有与 batch 线性、与 v 无关的部分**（DA3 激活、高斯光栅化、优化器状态），
这部分不会因为"图数守恒"而守恒。

所以：**32v 桶在 H100 80GB 上 OOM 不是配置写错，是 `batch × seq²` 到 7.11× 的必然结果。**
官方全程 B200（192GB）能跑满四桶，硬件余量差一个量级（本仓 `TRAINING_REVIEW.md:87`）。

> 另注：1-a/1-b 的 `[32,16,8,8]` 在 32v 桶上 `batch × seq² = 327.68M`，是 6v 桶的 7.11×，
> 绝对值是 1-c 的 8 倍 —— 但 1-a/1-b **不跑 DA3**（`MVPModel` 无 `geometry_backbone`，
> 几何来自离线预计算的位姿），且 DA3-giant 是 1.16B fp32 全参数可训，
> 这部分才是 1-c 的主要显存项。两者 OOM 的**主因不同**，不能互相外推。

**常见误读三个，逐个拆掉：**

| 误读 | 为什么错 | 正确说法 |
|---|---|---|
| "1-a 输入 32 张图" | 把 `data.num_input_frames: 32` 当真了 | 那是推理键，训练是 6/12/24/32 随机抽桶（§1.1-D） |
| "四档配 `[4,2,1,1]` 凑成等算力" | 只算了图数，没算 `seq²` | `batch×seq²` = 1 : 2 : 4 : 7.11，**不是等算力** |
| "32v 桶 OOM 是因为图太多" | 32v 每步 2304 图，比 6v 的 3072 **还少** | attention 序列 6400 vs 1200（面积差 28.4 倍） |

第三条特别反直觉：**32v 桶的图数比 6v 桶少 25%，但单样本的 attention 面积大 28.4 倍。**
两个数不矛盾：28.4 倍是**单个 batch 元素内部**的面积比（`6400²/1200²`），
7.11 倍是**再乘上 batch 差 4 倍**后的总量比（`1×6400² / 4×1200²`）。
显存由后者主宰，所以"图少的那个反而爆"。

### 1.4 选帧逻辑（三仓同构）

以 MVP `data/dataset.py:89-179` 为准（桶式路径），2Xplat/FineSplat 的
`dynamic_dataset.py:_get_views` 同构，区别只在用 `dataset_utils.py` 的 `_pick_frame_window` /
`_select_*_frames` 工具函数拆着写。入参是 `num_views_to_input` / `num_views_to_target`
（**来自 `training.num_views`，不是 `data.num_input_frames`**，见 §1.1-D）：

1. `frame_dist = randint(min_dist, max_dist+1)`，`start = randint(0, len(frames)-frame_dist)`
2. `frame_idx = range(start, start+frame_dist+1)` —— 连续窗口
3. **先选 target**：`random`（`np.random.choice` 无放回）/ `uniform`（`linspace` 取整）/
   `uniform_every`（固定步长，此时 `num_target_frames` 被重算）
4. **再选 input**：若 `target_has_input=False` 先从候选里剔除 target
   （`dataset.py:172`）；`random` / `uniform` / `kmeans`
5. 排序，然后按概率 `reverse_input_prob`（0.5）反向、`shuffle_input_prob`（0.0）打乱

`kmeans` 分支读 json 的 `fold_8_kmeans_{n}_input` 键（`dataset.py:181`），
即官方预先算好的 k-means 选帧结果——只有 MVP 顶层 `dataset.py` 有这条路径，
`data/dataset.py:137-141` 只支持 `random`/`uniform`。

### 1.5 位姿归一化

三仓一致（MVP `dataset.py:203-232`，FineSplat `dataset_utils.py:_build_avg_camera_frame` /
`_normalize_poses_to_input_frame`）：

```
position_avg = c2ws[:, :3, 3].mean(0)
forward_avg  = normalize(c2ws[:, :3, 2].mean(0))
down_avg     = normalize(down_raw - (down_raw·forward_avg) * forward_avg)   # Gram-Schmidt
right_avg    = cross(down_avg, forward_avg)                                  # 注意顺序
avg_frame    = [[right, down, forward, position], [0,0,0,1]]
world_to_avg = inverse(avg_frame)
input/target = world_to_avg @ c2w
translation_scale = 1.0 / (scene_scale * |input_c2ws[:, :3, 3]|.max())
```

**`right = cross(down, forward)` 而不是 `cross(forward, down)`** —— 这个手性约定决定了
整个场景的坐标朝向，写反了重建会镜像。缩放只作用于**平移列**（`[:, :3, 3] *= scale`），
旋转不动。

### 1.6 图像预处理差异

| 项 | MVP | FineSplat |
|---|---|---|
| 宽高比 | 固定 `resize_w = int(resize_h/540*960)`（`dataset.py:69`） | 配置直给 `resize_h`/`resize_w` |
| 对齐 patch | `round(resize_h/patch)*patch`，`patch = patch_size * patch_factor` | 配置值已是 224 的倍数 |
| 方形裁剪 | `square_crop: true` 中心裁（`resize_and_crop`） | 同 |
| 随机裁剪 | `random_crop: 0.77`（仅 stage2/3）：先放大 `1/0.77` 再中心裁回，同时 `intrinsics[:, :2] *= mag/cur` | 无 |
| resize 插值 | `cv2.resize`（默认 bilinear） | `resize_mode` 可配，默认 `lanczos` |

⚠️ MVP 的 `random_crop_ratio` 只抽**一次**：先处理 target 拿到 ratio，再传给 input
复用（`dataset.py:190,196`）。两个视角集必须用同一裁剪，否则内参不一致。

### 1.7 `_validate_poses` 的硬断言

两仓都在拿数据后立刻断言（`dataset.py:188-201`）：

- `|t| > 1e3` → assert False（场景尺度失控）
- `det(R)` 有 nan → assert False
- `det(R)` 不≈1 → assert False（旋转矩阵不正交）

失败直接杀进程，不降级。这是刻意的——位姿错了后面全白训。

---

## 2. 网络结构

### 2.1 总体：几何专家 + 外观专家

```
              ┌─────────────────────────────────────────┐
 input images │  GeometryExpert (DA3)                    │→ 预测 input/target 相机
              └─────────────────────────────────────────┘         (c2w, fxfycxcy)
                              ↓
              ┌─────────────────────────────────────────┐
 ray maps(12ch)│  AppearanceExpert (三阶段 Transformer)  │→ tokens
              └─────────────────────────────────────────┘
                              ↓ DPTHead
              ┌─────────────────────────────────────────┐
              │  GaussianDecoder → 高斯参数 → 光栅化     │→ renderings
              └─────────────────────────────────────────┘
```

`Stage1Model.forward`（`FineSplat/src/model/stage1.py:1025-1038`）：
`predict_cameras` → `_build_raymap_input` → `predict_gaussians` →
（训练）`_training_forward` /（推理）`_inference_forward`。

**外观骨干不看原图，只看射线图**。图像信息进网络的方式是拼在射线的第 10-12 通道。

### 2.2 12 通道射线图输入

`_build_raymap_input`（`stage1.py:897-913`）：

```
ray_o, ray_d = compute_plucmap(fxfycxcy, c2w, h, w)     # 各 3 通道
o_cross_d    = cross(ray_o, ray_d)                       # 3 通道
image_norm   = image * 2 - 1                             # 3 通道，映射到 [-1,1]
concat → (B, V, 12, H, W)
```

`compute_plucmap`（`camera_utils.py`）：

```
x = (idx_x + 0.5 - cx) / fx      # 像素中心对齐（+0.5）
y = (idx_y + 0.5 - cy) / fy
z = 1
ray_d = normalize(c2w[:, :3, :3] @ [x,y,z])   # 世界系单位方向
ray_o = c2w[:, :3, 3]                          # 相机中心，整图广播
```

`+0.5` 是关键——少这个 0.5，所有射线偏半个像素，等价于内参系统性错位。
`o_cross_d` 提供 Plücker 表示的第三分量，与 `(o, d)` 一起构成完整的直线表示。

### 2.3 三阶段 Transformer

三阶段共享同一套 block 定义，差异在**注意力作用域**和**是否用 PRoPE**。

| stage | dim | nlayer | 注意力作用域 | PRoPE | 序列布局 |
|---|---|---|---|---|---|
| 1 | 256 | 2 | **单视图内** | ❌ 普通 SDPA | `(B*V, L, d)` |
| 2 | 512 | 4 | **组内跨视图** | ✅ `attention2` | `(B*g, V_g*L, d)` |
| 3 | 1024 | 8 | **全局跨视图** | ✅ `attention3` | `b (v l) d` |

**交替语义**（`_run_stage2_blocks` / `_run_stage3_blocks`，`stage1.py:659-689`）：
偶数下标 block 走**单视图**（`prope=False`，重排成 `(b v) l d`），
奇数下标 block 走**跨视图**（`prope=True`，保持 `(b g) (v l) d` / `b (v l) d`）。

```python
for i, block in enumerate(self.stage2):
    if i % 2 == 0:                      # 单视图
        x = rearrange(x, "(b g) (v l) d -> (b g v) l d", ...)
        x = block(x, False, 2, info)
        x = rearrange(x, "(b g v) l d -> (b g) (v l) d", ...)
    else:                               # 跨视图 + PRoPE
        x = block(x, True, 2, info)
```

所以 stage2 的 4 层 = 单/跨/单/跨，stage3 的 8 层 = 单/跨 ×4。

**三个 stage 之间的降采样**（`_stage1_tokenize_and_encode` / `_stage2_cross_view_and_downsample`）：

```
224/4 = 56×56 patch tokens
  stage1 → merge_block1: depthwise Conv2d(k=2,s=2,groups=dim1) → 28×28, dim 256→512
  stage2 → merge_block2: 同上                            → 14×14, dim 512→1024
  stage3 → 保持 14×14
```

register tokens 每阶段过 `resize_block1/2`（`nn.Linear`）升维，patch tokens 过
`merge_block` 降采样升维。两路 concat 后进下一阶段。

**dynamic_grouping**（`stage1.py:389-408`）：训练时每 forward 重新抽 `group_size`，
从 v 的因子（`[g for g in range(2,v) if v%g==0]`）里按 `weights=candidates` 加权抽
（大组概率高）。`end_to_end.yaml` 显式关掉它（`model.dynamic_grouping: false`），
`stage2.yaml` 不写该键 → 默认 false（`stage1.py:701` 的 `config.model.get(..., False)`）。
⚠️ 也就是说**两处默认都是 false**，代码里的"动态分组"实际没启用，除非显式打开。

### 2.4 PRoPE：把相机当相对位置编码

`prope_custom.py`（注释标明出自 *Cameras as Relative Positional Encoding*,
arXiv:2507.10496）。核心思想：**attention 的 Q/K/V 各乘一个由相机内外参构成的矩阵**，
让注意力天然知道"这两个 patch 是在哪个相机、哪个像素位置看到的"。

**head_dim=64 的三段分块**（`_prepare_apply_fns`）：

| 分块 | 大小 | 变换 | 含义 |
|---|---|---|---|
| `[0:32]` | 32 | `P_T`（Q/K）、`P_inv`（K/V）、`P`（O） | 完整投影矩阵（含平移） |
| `[32:48]` | 16 | RoPE-x | 图像平面 x 方向位置 |
| `[48:64]` | 16 | RoPE-y | 图像平面 y 方向位置 |

矩阵怎么来：

```
Ks_norm:  K[...,0,0]/W, K[...,1,1]/H, K[...,0,2]/W - 0.5, K[...,1,2]/H - 0.5   # 归一化到 [-0.5,0.5]
P     = lift_K(Ks_norm) @ viewmats        # 4×4，K 升成 4×4 后乘 w2c
P_T   = P^T
P_inv = invert_SE3(viewmats) @ lift_K(invert_K(Ks_norm))
```

- `transforms_q  = [(P_T, 32), (rope_x, 16), (rope_y, 16)]`
- `transforms_kv = [(P_inv, 32), ...]`
- `transforms_o  = [(P, 32), ...]`，且 RoPE 用 `inverse=True`

attention 的形态：`out = apply_o( SDPA( apply_q(q), apply_kv(k), apply_kv(v) ) )`
（`prope_dot_product_attention`）。

**RoPE 细节**：
- `freqs = freq_scale * freq_base ** (-arange(num_freqs)/num_freqs)`，`freq_base=100.0`、`freq_scale=1.0`
- **split 不是 interleaved**：`x_in = feats[:d/2]`、`y_in = feats[d/2:]`，
  正向 `[cos*x - sin*y, sin*x + cos*y]`，`inverse=True` 时符号取反
- 位置来自 `coeffs_x_input = tile(arange(patches_x), (patches_y,))` /
  `coeffs_y_input = repeat_interleave(arange(patches_y), patches_x)`

**register token 的位置**（`PropeDotProductAttention.__init__`）：
有 register 时 patch 索引整体 `+1`，register 自身位置设 0。
断言 `seqlen == cameras*patches_x*patches_y + cameras*num_register_tokens`。

**`viewmats is None` 的退化路径**：走 `_prepare_apply_fns_rope`，分块变成
`[head_dim//2, head_dim//2]`（32+32 两段 RoPE），且 `value=v` 不做变换。
即**纯 RoPE，无投影矩阵**——这是单视图 block（`prope=False`）走的路。

**8 个 coeffs buffer 全部 `persistent=False`**，且 `load_state_dict` 主动 pop 这些 key。
少这一步，加载官方 ckpt 会报 unexpected keys。

**patch 网格尺寸的来源**：
- FineSplat 按配置算：`patches_x = width // (patch_size * 2)`（attention2）、`* 4`（attention3）
  （`stage1.py:820-834`）；224 输入、patch4 → attention2 是 `28×28`，attention3 是 `14×14`
- MVP **硬编码**（`model/mvp.py:216-244`）：stage1 → `patches_x=30, patches_y=16`、
  图像 `480×256`；stage2 → `60×34` / `960×544`

⚠️ MVP 那个硬编码和 `resize_h: 224` 的配置**对不上**（224/4/2=28 ≠ 30）。
说明 MVP 官方是在 `resize_h=270` 左右的分辨率下训的（270/4/2≈34），或者这处是为
特定分辨率写死。复现时按配置实际尺寸自己算，别照抄。

### 2.5 DPTHead

`dpt_head.py`。三尺度特征（256@56²、512@28²、1024@14²）从粗到细融合：

```
norm1/2/3 (LayerNorm) → permute → reshape 到 (B, C, h, w)
  → _apply_pos_embed（create_uv_grid 正弦 UV，ratio=0.1）
  → _make_scratch: 三个 3×3 Conv2d(bias=False) 统一到 out_channels=[256,512,1024]
  → refinenet3（has_residual=False）→ refinenet2 → refinenet1
  → output_conv1 (3×3)
  → rearrange("b c h w -> b (h w) c")
```

`FeatureFusionBlock.forward`（`dpt_head.py`）：

```
output = xs[0]
if has_residual: output = skip_add.add(output, resConfUnit1(xs[1]))   # 加跳跃
output = resConfUnit2(output)
if size is not None: custom_interpolate(bilinear, align_corners=True)  # 上采样
out_conv(1×1)
```

⚠️ **FineSplat 版没有 `output_conv2`**，与标准 DPT 不同。加载官方权重时按实际
`state_dict` 的 key 来，别按论文结构猜。

`_make_fusion_block`：`ReLU(inplace=True)`、`deconv=False`、`bn=False`、`expand=False`、
`align_corners=True`。

### 2.6 高斯头：368 维 → 92 维的演进

这是 1-b/1-c 的核心改动。**头部行布局完全不同**：

**MVP / 1-a（像素对齐，`mvp.py`）**
```
每 patch 16 高斯（patch_size=8 → 8×8 像素网格，或 patch_size=4 → 4×4）
每高斯：[xyz 3 | color C | scale 3 | rotation 4 | opacity O]
raw_dim = 3 + C + 3 + 4 + O
```
1-a 配 `sh_degree=0` → `C=3`、`opacity_degree=0` → `O=1`，`raw_dim = 3+3+3+4+1 = 14`
→ `16 × 14 = 224` 行/补丁。

**FineSplat 1-c / 1-b（depth + offset，`stage1.py:604-656`）**
```
每 patch 4 高斯（4×4 patch 内的 2×2 子网格，stride=2px）
每高斯：[depth 1 | image_offset 2 | color C | scale 3 | rotation 4 | opacity O]
raw_dim = 1 + 2 + C + 3 + 4 + O
```
1-b/1-c 配 `sh_degree=1` → `C=12`、`opacity_degree=0` → `O=1`，`raw_dim = 1+2+12+3+4+1 = 23`
→ `4 × 23 = 92` 行/补丁。

**为什么值得改**：`xyz` 三通道表示位置，意味着网络直接回归世界坐标，尺度不敏感、深度
容易跑飞；改成 `depth`（sigmoid 到 `[0, max_dist]`）+ 2D `image_offset`（tanh 压到 ±0.5 cell）
后，**深度有强先验边界、平面内位置有明确物理范围**，一个高斯永远不会离开自己的 cell。

**offset → 光线**（`mvp_offset.py:_compute_offset_rays`，移植自 `stage1.py:505-545`）：
```
offset_px = 0.5 * stride * tanh(image_offset)              # 压到 ±0.5 cell = ±1px（stride=2）
x = ((idx_x + 0.5) * stride + offset_px[...,0] - cx) / fx  # 子格中心 + 偏移
ray_d = normalize(R @ [x,y,1]);  ray_o = c
dist  = sigmoid(depth) * max_dist
xyz   = dist * ray_d + ray_o
```

**scale/opacity 的 bias**：
- `scale = (scale + scale_bias).clamp(max=scale_max)`，`scale_bias = -5.5137`
  （= `-6.9 + ln(4)`，yaml 注释写明与 inference.yaml 对齐）
- `opacity = opacity + dc_bias`，`dc_bias[...,0] = opacity_bias = 4.0`
- ⚠️ `opacity` 的加法必须**out-of-place**：`opacity` 是 `torch.split` 的 view，
  token 需要梯度时 in-place 写入会报错（`mvp_offset.py:330-335` 有注释）

**1-a → 1-b 的头转换**（`_expand_gaussian_head`，`stage1.py:1094-1162`）：
```
判据："_image_offset_version" in state_dict
  有标记且 shape 匹配 → 直接过
  否则：2x2 子块 mean-pool（k = side_old / side_new）
        xyz 三行 → depth(均值) + image_offset(零)
        SH0 → SH1 零填充（按 RGB 分通道，R[SH], G[SH], B[SH]）
        打上 _image_offset_version
```
打标记的做法很实用：**转换后的 ckpt 自带标记，二次加载直接透传**，不会重复转换。

### 2.7 Stage-2：误差反馈精修

`stage2.py` + `ptv3/`。思路：把第 1 帧的渲染/真值差异当作"错误特征"，和点云一起
喂进 Point Transformer V3，让网络修正高斯。
配置（`stage2.yaml:83-89`）：
```yaml
stage2:
  num_steps: 4
  network:
    patch_size: 8
  error:
    image_embed: mvp_s1
    stride: 4
```

其余参数全用 `stage2.py:29-56` 的 `default_conf`。**yaml 只覆写 3 个键**，剩下 20 多个
超参都是代码默认值 —— 这是读 Stage-2 时最容易漏的地方：

```
mode                    token       一个 patch token 一个点，残差加在 token 上（由 Stage-1 头解码）
num_steps               4           每次 forward 精修几轮，每轮重渲 context 视图
network.width           512         点云特征宽度
network.depth           4           PTv3 block 数
network.attn_channels   256         q/k/v 宽度（== width 时退化为标准 PTv3 注意力）
network.num_heads       16
network.patch_size      1024        yaml 覆写为 8；真实窗口 = min(每场景点数, 8)
network.order           [z, z-trans, hilbert, hilbert-trans]   4 种序列化顺序轮换
network.drop_path       0.1         4 层线性从 0 到 0.1
network.grid_resolution 384         序列化 + xCPE 体素格（SplatFormer 的值）
error.stride            4           224 输入 → 56×56 误差图
error.width             128         每视角误差半宽，整图 = [error 128 | image 128]
error.lift_channels     256         提升层融合宽度
error.occlusion_tol     0.15        深度测试容差
error.reduce            mean        多视角可见性池化：mean | max
error.lift              mean+home   进 token 的内容：mean+home | mean | home
error.use_rgb_diff      True        渲染-真值的像素差分支
error.use_image_embed   True        真值图像旁路（提供"该长什么样"的信息）
error.backbone          resnet18    冻结误差特征提取器：resnet18 | vgg16_lpips
```

**`mode` 的另一半 `gaussian`**：一个高斯一个点，残差直接加在**激活前的 raw 参数**上。
`token` 是默认且训练用的路径；`gaussian` 影响的是 `self.patch` 取 `gaussian_stride`
还是 `patch_size`（`stage2.py:588-592`）。

**一轮完整的 Stage-2**（`stage2.py:701-832`）：

```
① 冻结的 Stage-1 前向
     cameras = geometry_backbone.predict_cameras(...)
     raymap → s1 → s2 → s3 → dpt_head 融合 → tokens
     raw = appearance.raw_from_tokens(tokens) → g0 = gaussians_from_raw(raw)
② 只算一次的量（跨 step 恒定）
     gt_feat = error.features(gt_images)          # 冻结 resnet18 特征
     img_map = error.image_map(gt, mvp_s1)        # 图像旁路
③ for step in range(num_steps):
     ctx_rgb, ctx_depth = _render_views(g, with_grad=False, "RGB+ED")   # 无梯度渲 context
     E   = error(ctx_rgb, ctx_gt, gt_feat, mvp_feat, img_map)           # [B,V,256,56,56]
     coord = _token_coord(g.xyz, v)               # 每 token 的高斯均值位置 [B,K,3]
     err, n_vis = lifter(E, ctx_depth, coord, i_c2w, i_fxfycxcy, patch, side, size)
     grids = _grids(coord, g0, B, K)              # 世界坐标体素格（g0 的 bounding box）
     points = points + _run_stage2(points, err, grids)                 # 残差
     g = appearance.decode_from_tokens(points)    # 复用 Stage-1 的高斯头
     render, _ = _render_views(g, pred_t_c2w, pred_t_fxfycxcy, with_grad=True)
     renders.append(render)
     points = points.detach()                     # ← 每个 pass 各自独立监督
```

三个要点：

1. **第 0 步严格等于冻结的 Stage-1 输出** —— `Stage2.head` 零初始化
   （`stage2.py:493-495`），残差恒为 0。这也是为什么 stage2 训练可以从"官方 stage1 权重
   原样输出"平滑起步。
2. **`points = points.detach()` 每步切断** —— 4 个 pass 是 4 条独立监督，梯度不回传上一步。
   这也是 loss 必须对 `num_steps` 求平均的原因（见 §4 路径 C）。
3. **context 视图渲一次拿深度、目标视图渲一次拿 RGB** —— `with_grad=False` 走逐视角
   `GaussianRenderer.render(..., "RGB+ED")`；`with_grad=True` 走 `GaussianRenderer.apply`
   **只出 RGB**（目标视图不需要深度，省一次 raster）。

`_token_coord`（`stage2.py:839-846`）注意 unfold 顺序：token 顺序是
`(v hh ph ww pw)`，直接 `(K, G)` reshape 会把相邻 token 的高斯混在一起，必须先
`rearrange("b (v hh ph ww pw) c -> b (v hh ww) (ph pw) c")` 再取 `mean(dim=2)`。

### 2.7.1 ErrorMapEncoder：误差图怎么造

`stage2.py:83-193`。输入渲染图和真值图，输出 `[N, 256, 56, 56]`（`width + img_width`）。

**误差分支**（`use_err = use_feat_diff or use_rgb_diff`）：

```
特征差：feat_proj( resnet18(render) − gt_feat )        256 → 128
  冻结 resnet18 切片：stem = conv1 / rest = [bn1, relu, maxpool, layer1] / layer2
  三尺度通道 64 + 64 + 128 = 256，各自 bilinear 到 grid_hw = 56×56 后 concat
像素差：rgb_proj( pixel_unshuffle(render − gt, stride=4) )   3*16 = 48 → 128
两路相加 → err_norm (LayerNorm(128))
```

⚠️ `vgg16_lpips` 备选的通道是 `64+128+256 = 448`，且**特征先做 L2 归一化**
（`stage2.py:155-156`）—— 与 resnet18 分支不同，切换时必须连 `feat_channels` 一起改。

⚠️ `train()` 被重写（`stage2.py:139-143`）：每次 `model.train()` 都把三个 backbone 切片
重新 `eval()`，**BN running stats 永远冻结**。少这一步，误差特征会随 batch 漂，
Stage-2 的输入分布就变了。

**图像分支**（`image_map`，`stage2.py:162-170`）：
- `image_embed: "mvp_s1"`（yaml 用的）→ Stage-1 的 patch token（`s1.detach()`）插值到
  56×56，再 `Linear(256 → 128)`
- `image_embed: "gt_rgb"` → 真值图 `pixel_unshuffle(4)` 得 `Linear(48 → 128)`

⚠️ **`image_map` 每次 forward 只算一次**（docstring 明写 "computed once per forward"），
而误差分支每个 step 都重算 —— 因为真值和 Stage-1 特征在 4 个 step 里不变，只有渲染图在变。

**`ErrorGlobalAttn`**（`stage2.py:214-246`）是**默认关闭的可选件**：跨视角在 1/4 分辨率上
做自注意力，`proj3` 零初始化 → 恒等起步。yaml 不写就不存在。

### 2.7.2 ErrorLifter：一个 token 从多个视角收特征

`stage2.py:249-325`。这是 Stage-2 里最"物理"的一段：**每个 token 在世界里有位置，
多个 context 视角看得到它（或被遮挡），怎么融合成一条特征。**

```
输入：E [B,V,C,h,w]、context 渲染深度 d_render [B,V,H,W]、token 坐标 coord [B,K,3]
      相机 i_c2w / i_fxfycxcy、patch、side、size

对每个 token × 每个视角：
  ① 投影：p_cam = w2c @ coord；pix = K @ p_cam / z
  ② in_frustum：0 <= px < W、0 <= py < H、z > 0
  ③ 深度测试：z <= d_render * (1 + occlusion_tol)
     ⚠️ d_render <= EPS 视为"空背景/无几何"，直接放行
        （否则背景 token 会被全部剔掉，因为它们本来就该在透明区域）
  ④ 通过后在 (px/stride, py/stride) 处双线性采样 E
     reduce = mean → index_add 累加后除以可见视角数
     reduce = max  → scatter_reduce(amax)
home 特征：在 token 自己的 patch 中心 ((j+0.5)*patch, (i+0.5)*patch) 采样
          ⚠️ home view 无条件计入，不做可见性判断

fuse = Linear(n_in * lift_channels → lift_channels) + LayerNorm
n_in = 2（mean + home）/ 1（只用其中一个）
```

**为什么 home 要单独留一路**：mean 池化会把"自己视角里的高分辨率残差"和"其它视角的
交叉验证"平均掉；home 那一份是唯一不经过多视角稀释的、位置精确对应的信号。
`lift="mean+home"` 就是两路都留。

`_sample` / `_sample_sparse`（`stage2.py:59-80`）是同一件事的两种实现，必须数值一致：

| | 坐标变换 | 用途 |
|---|---|---|
| `_sample` | `pix/size*2 − 1`、`align_corners=False` | 批量：全视角全 token 一次 `grid_sample` |
| `_sample_sparse` | `pix*(w/size) − 0.5` | 稀疏 gather：只取可见的 (token, view) 对 |

⚠️ `_GATHER_CHUNK_ELEMS = 1 << 27`（约 512MB fp32）是 gather 的分块上限
（`stage2.py:25`）—— 点数 × 视角数很容易爆显存，这里按元素数切块。

### 2.7.3 点云序列化与窗口注意力

`Stage2`（`stage2.py:464-549`）把 token 点云喂进 `depth=4` 个 PTv3 block：

```
token_proj = LayerNorm + Linear(token_dim → 512)
fuse       = Linear(512 + err_channels + aux → 512) + LayerNorm + GELU
blocks     = 4 × _block(W=512, attn_channels=256, heads=16, patch_size=8, drop_path=dp[i])
dp         = linspace(0, 0.1, 4) = [0, 0.033, 0.067, 0.1]
norm       = LayerNorm(512)
head       = Linear(512, z_dim)   零初始化
```

**窗口不是固定的 8**：`SerializedAttention.forward`（`ptv3.py:180-186`）每次都
`patch_size = min(bincount(offset).min(), patch_size_max)` —— 取**这批里最小的场景点数**
当窗口。小场景（token 少）实际就是全注意力，大场景才切窗。

**grid 从哪来**（`stage2.py:848-856`）：拿 **Stage-1 输出 `g0` 的 bounding box**，
按 `grid_resolution=384` 分格：
```
lo   = g0.xyz.amin(-2, keepdim)
span = (g0.xyz.amax(-2, keepdim) - lo).clamp(min=EPS)
grid = ((coord - lo) / span * 384).floor().int().clamp(0, 383)
offset = arange(1, B+1) * K
```
用 `g0` 而不是当前的 `g`，是为了**4 个 step 的格不变**，序列化顺序稳定。

**`_point` 每次 grid 变化就重建**（`stage2.py:498-510`）：`serialization(order, shuffle_orders=self.training)`
+ `sparsify()`。`shuffle_orders` 只在训练时开 —— 打乱 4 种序列化顺序的对应关系起正则作用。
4 个 block 按 `grids[i % len(grids)]` 轮换，但 `_grids` 只返回 1 个，所以实际 4 个 block
共享同一个格。

详见 §2.9 的 PTv3 结构。

### 2.7.4 推理期三种 attention 替换

`Stage2.attn_mode`（`stage2.py:489-533`）—— **只在推理时**用于消融/加速，训练走
`"serialized"`：

| `attn_mode` | 邻居定义 | 邻居数 |
|---|---|---|
| `serialized`（默认/训练） | PTv3 序列化窗口 | `min(点数, 8)` |
| `knn` | `_knn_indices`：世界坐标 kNN（`cdist` + `topk`，8192 分块） | `knn_k = 8` |
| `inframe` | 自身视角内 3×3 邻域（`stage2.py:407-412`） | 9 |
| `xframe` | 自身 4 邻 + 投影到 partner（`v ^ 1`）的 4 邻 | 10 |

`xframe` 的投影细节（`stage2.py:416-441`）：每个 token 投到 `v ^ 1` 视角，`in_frustum` +
`d <= EPS` 或 `z <= d*(1+tol)` 才算可见，投影失败**回落到 self 索引**（保证每个 token
都有邻居，不产生空行）。

`_knn_block_forward`（`stage2.py:342-378`）是**手工重放 PTv3 Block 的残差布局**，
复用 block 的权重：`cpe → norm1 → gather attention → proj → drop_path → norm2 → mlp`。
这样三种 gather 模式和 `serialized` 走的是同一套参数，可以直接对比。

`self.window = -idx.shape[1]`（负数标记 gather 模式）纯粹是给日志行用的符号约定。

### 2.8 Stage-2 与 e2e 的开关差异

两份 yaml 逐行对比（`stage2.yaml` vs `finesplat/end_to_end.yaml`），**只有 7 处不同**：

| 键 | stage2 | e2e | 含义 |
|---|---|---|---|
| `stage2.e2e` | （缺省 False） | `true` | Stage-1 解冻，端到端 |
| `model.dynamic_grouping` | （缺省） | `false` | 关闭动态分组 |
| `training.grad_checkpoint_every` | （缺省） | `1` | 每步梯度检查点 |
| `inference.camera_mode` | `gt_pose_gt_intr` | `pred_pose_pred_intr` | 用 GT 还是预测位姿 |
| `train.num_steps` | 20000 | 10000 | |
| `train.lr` | 1e-4 | 2e-5 | **5 倍差** |
| `train.lr_schedule` | `wsd` | `cosine` | |
| `train.keep_step_checkpoints` | （缺省 True） | `false` | |
| `train.init_stage2_ckpt` | — | `stage2_224res.pt` | **e2e 从 stage2 权重热启** |

**`e2e` 开关的实际作用**（`stage2.py:552-628`）：
```python
if not self.e2e:
    self.model.requires_grad_(False)
    self.model.eval()      # Stage-1 完全冻结
```
以及 `appearance.grouping(v, enabled=self.e2e and self.training)`
（`stage2.py:718`）—— **非 e2e 时连分组推理都关掉**。
⚠️ 对比 `stage1.py:411-429`：Stage-1 自己训练时是 `enabled=self.training`，两处判据不同。

**`init_stage2_ckpt` 的热启语义**（`train_finesplat.py:357-363`）：**只加载 Stage-2 权重，
step / optimizer / 调度器全部从头**。与 `resume` 是两回事。

**EMA 默认只在 e2e 打开**（`train_finesplat.py:241-248`）：`train.ema` 缺省时
`train.ema or core.e2e`，且**只在 rank0** 建，`deepcopy` + `requires_grad_(False)` + `eval()`，
`ema_decay` 默认 0.999。

**`render0` 的额外监督**（`train_finesplat.py:409-456`）：e2e 时 `out["render0"]`
（Stage-1 自身输出）也被算进 loss，且 `n += 1` —— 所以 e2e 的 loss 是
`(4 个 pass + 1 个 render0) / 5`，**尺度和纯 stage2 的 `/4` 不同**。跨阶段比 loss 数值
必须先确认这个分母。
### 2.9 PTv3 的四个"非标准"之处

`ptv3/ptv3.py` + `ptv3/structure.py`。这一份是 PTv3 的**裁剪版**，和开源实现有四处关键差异，
加载官方 Stage-2 ckpt 时全部对上：

**① xCPE 默认关闭**（`ptv3.py:23`）
```python
_DISABLE_CPE = os.getenv("PTV3_DISABLE_CPE", "1") == "1"
# 注释："Shipped Stage-2 checkpoints were trained without xCPE"
```
`_DISABLE_CPE` 为真时，`Block.cpe` 退化成 `PointSequential(nn.Linear(channels, channels),
norm_layer(channels))`（`ptv3.py:259-330`）；否则才是
`SubMConv3d(3×3, indice_key=...) + Linear + norm`。
→ **换环境变量会改变参数形状**，ckpt 直接不兼容。设 `PTV3_DISABLE_CPE=0` 之前先想清楚。

环境变量 `PTV3_SPCONV_ALGO`（`ptv3.py:17-23`）：`"default"` → `None`，否则
`spconv.ConvAlgo.Native`。xCPE 关了之后这条基本不起作用。

**② `enable_flash=False`** —— Stage-2 建 block 时硬传
（`stage2.py:445-461` 的 `_block`），走**手工 padded attention**，不用 `flash_attn`。
`SerializedAttention.__init__`（`ptv3.py:59-115`）里 `enable_flash=True` 时有三条 assert
（`rpe`/`upcast` 必须 False + `flash_attn` 必须装）；`False` 时
`patch_size_max = patch_size`、`patch_size = 0`，forward 时再按批次实际点数 clamp。
→ **不装 flash-attn 也能跑**，这是这个分支唯一的实际收益；代价是慢。

**③ 窗口自适应**（`ptv3.py:180-186`）
```python
if not self.enable_flash:
    self.patch_size = min(offset2bincount(point.offset).min().tolist(), self.patch_size_max)
```
取**本批最小场景的点数**当窗口。所以 `patch_size: 8` 只在点数 ≥ 8 的场景才生效。
`Stage2.forward` 末尾 `self.window = self.blocks[0].attn.patch_size` 就是把这个真实值报出来。

**④ `Block.forward` 是纯 pre-norm 且残差布局特殊**（`ptv3.py:330-350`）
```
shortcut = feat
feat = cpe(feat);  feat = shortcut + feat     ← cpe 自己有残差
shortcut = feat
feat = feat + drop_path(attn(norm1(feat)))
shortcut = feat
feat = feat + drop_path(mlp(norm2(feat)))
sparse_conv_feat = sparse_conv_feat.replace_feature(feat)   ← 稀疏张量特征跟着走
```
最后那行不能省 —— `Point` 里同时存 `feat`（稠密 `[N,C]`）和 `sparse_conv_feat`（带
`SparseConvTensor` 的特征），后续若走 xCPE 的 `SubMConv3d` 读的是后者。
`_knn_block_forward` 手工重放时也照着这个顺序（`stage2.py:342-378`）。

**序列化**（`structure.py:40-140`）
```
depth  = int(grid_coord.max()).bit_length()        # 缺省
assert depth*3 + len(offset).bit_length() <= 63
assert depth <= 16                                  # ← 硬上限
code   = stack([encode(grid_coord, order=o) for o in order])
order  = argsort(code)                              # 排序置换
shuffle_orders=True → perm = randperm 打乱三个张量（训练时正则）
```
`grid_resolution=384` → `depth ≈ 9`，远低于 16，安全。
`sparsify(pad=96)`：`sparse_shape = max(grid_coord, dim=0) + 96` —— 留 padding 给
`SubMConv3d` 的 3×3 核不越界。

## 3. 训练参数：六份 yaml 总表

四个仓一共 6 份实际会跑的配置。下表把**训练语义参数**横向对齐（环境路径与 wandb 名已剔除）。

### 3.1 主表

| 项 | 1-a pretrain | 1-b finetune | 1-c stage1 | Stage-2 | e2e | MVP stage3 |
|---|---|---|---|---|---|---|
| 文件 | `MVP/configs/app_backbone_pretrain.yaml` | `MVP/configs/app_backbone_finetune.yaml` | `FineSplat/src/configs/DL3DV/train/stage1/stage1.yaml` | `.../stage2/stage2.yaml` | `.../finesplat/end_to_end.yaml` | `MVP/configs/train_stage3.yaml` |
| 入口 | `train_stage3.py` | `train_stage3.py` | `2Xplat: src/commands/train.py` | `train_finesplat.py` | `train_finesplat.py` | `train_stage3.py` |
| `train_steps` | 120000 | 120000 | 5000 | 20000 | 10000 | 50000 |
| `lr` | 2e-4 | 2e-4 | 2e-5 | 1e-4 | 2e-5 | 2e-5 |
| `warmup` | 3000 | 3000 | 0 | 200 | 200 | 3000 |
| schedule | `cosine`（默认） | `cosine` | `cosine`（默认） | **`wsd`** | **`cosine`** | `cosine` |
| `weight_decay` | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 | 0.05 |
| beta | .9 / .95 | .9 / .95 | .9 / .95 | .9 / .95 | .9 / .95 | .9 / .95 |
| grad clip | —（无该项） | — | 1.0 | 1.0 | 1.0 | — |
| `grad_accum` | 1 | 1 | 1 | 1 | 1 | 1 |
| AMP | bf16 | bf16 | bf16 | bf16 | bf16 | bf16 |
| tf32 | **yaml true** | **yaml true** | **yaml true 但代码 False** | **代码 True** | **代码 True** | **yaml true** |
| `num_views` | [6,12,24,32] | 同 | [6,12,24,32] | [6,12,24,32] | 同 | **[16,32,64,128]** |
| `target_views` | **[6,6,8,4]** | 同 | [6,6,6,1] | [6,6,6,1] | 同 | [6,6,6,1] |
| `batch/gpu` | **[32,16,8,8]** | 同 | [4,2,1,1] | [4,2,1,1] | 同 | [4,2,1,1] |
| 分辨率 | 224² | 224² | 224² | 224² | 224² | **[544,960]** |
| `target_has_input` | true | true | true | **false** | **false** | — |
| loss | l2 1.0 / lpips 0 / perc 0.2 | 同 | +trans 10 / rot 0.1 / intr 0.5 | photo + 0.2·perc | 同 | l2/lpips/perc |
| ckpt 间隔 | 5000 | 5000 | 1000 | 1000 | 1000 | 5000 |

### 3.2 五处必须注意的陷阱

**① 1-a/1-b 的 batch 是 1-c 的 8 倍**
`[32,16,8,8]` vs `[4,2,1,1]`。配合 120K 步，1-a/1-b 的总样本量远大于 1-c。
且 `target_views [6,6,8,4]` 也比 1-c 的 `[6,6,6,1]` 大 —— 第三个桶多渲 2 个目标视角，
第四个桶多渲 3 个。
→ **1-c 只有 5K 步不是"训练不足"，是因为它只微调、且前置两个阶段已经把外观训透了。**

**② `train_stage3.yaml` 名不副实**
`train_stage: 2`、`num_views: [16,32,64,128]`、`res_dict: [544,960]` —— 这是
**高分辨率 stage-2 配置**，不是 stage-3。在 MVP 仓里它跟 `train_stage2.yaml` 是同一件事
的两个分辨率版本（`train_stage2.yaml` 是标量 batch 的老入口，`train_stage3.yaml` 是
桶式 batch 的新入口）。

**③ tf32 三方不一致**
- MVP `train.py:60-62` / `train_stage3.py:60-62`：`= config.training.use_tf32`（**读 yaml**）
- 2Xplat `train.py:213-215`：**硬编码 `False`**，注释 "for numerical stability in distributed training"
- FineSplat `train_finesplat.py:221-222`：**硬编码 `True`**

→ 1-c 的 yaml 写着 `use_tf32: true` 但**实际被代码强制关掉**。这是复现 1-c 时最容易
踩的一条：以为开了 tf32 提速，其实没有。

**④ 1-a/1-b 完全没有相机 loss**
MVP 的 `LossComputer` 签名里就没有 `cam_info`，yaml 也没有 `trans/rot/intrinsics` 键。
1-a/1-b 只训外观（几何来自 DA3），相机项从 1-c 才开始加。

**⑤ `target_has_input` 在 1-c 之后翻成 false**
1-a/1-b/1-c 是 `true`（允许 target 帧与 input 重叠）；Stage-2/e2e 是 `false`
（目标视角必须与输入完全不重叠）。这直接改 `min_required` 的算法（见 §1.4）。

### 3.3 高斯头配置差异

| | 1-a | 1-b | 1-c | 2Xplat 原版 | Stage-2/e2e |
|---|---|---|---|---|---|
| `gaussians_per_patch` | （无） | 4 | 4 | （无） | 4（继承 Stage-1） |
| 每 patch 高斯数 | 16（4²） | 4 | 4 | 16 | 4 |
| `sh_degree` | 0 | 1 | 1 | 1 | 1 |
| `opacity_degree` | 0 | 1 | 0 | **2** | 0 |
| `scale_bias` | −6.9 | −5.5137 | −5.5137 | −6.9 | −5.5137 |
| `opacity_bias` | −2.0 | 4.0 | 4.0 | −2.0 | 4.0 |
| `raw_dim` | 14 | 23 | 23 | 3+12+3+4+9=31 | 23 |
| 行/补丁 | 224 | 92 | 92 | 16×31=496 | 92 |

⚠️ **2Xplat 原版 `opacity_degree: 2`** → `opacity_dim = 9`，`raw_dim = 31`、
`16×31 = 496` 行。这和 FineSplat 的 92 差得远 —— 也是 1-c 若直接用 2Xplat yaml
必然形状不匹配的根因（见 §0.1 阻塞 #3）。1-c 必须显式写 `gaussians_per_patch: 4` +
`opacity_degree: 0`。

⚠️ `scale_bias` 从 `−6.9` 到 `−5.5137`（= `−6.9 + ln4`）的原因是**高斯数从 16 降到 4**：
每个高斯要覆盖 4 倍面积，尺度整体放大 2 倍 → `ln(2²) = ln4`。
`opacity_bias` 从 `−2.0` 到 `4.0` 同理（更少的高斯、每个更不透明）。

## 4. 训练 Loss：三条互不相同的路径

这是三个仓最容易混的一处：**同名的 `LossComputer` 在两仓里内容不同，而 Stage-2/e2e
根本不用它。**三条路径互不冲突：

| | 路径 A | 路径 B | 路径 C |
|---|---|---|---|
| 用在 | 1-a / 1-b | 1-c | Stage-2 / e2e |
| 代码 | `MVP/model/loss.py` | `FineSplat`/`2Xplat` `src/model/loss.py` | `train_finesplat.py:409-456` |
| 函数签名 | `forward(rendering, target)` | `forward(rendering, target, cam_info)` | 无（手写） |
| 项数 | 3 + 1 正则 | 6 | 2（photo + perceptual） |
| 相机项 | ❌ | ✅ trans 10 / rot 0.1 / intr 0.5 | ❌ |
| opacity 正则 | ✅ `×0.001` | ❌ | ❌ |
| 多 pass 平均 | ❌ | ❌ | ✅ `/num_steps`（e2e 再 +1） |

### 4.1 路径 A：MVP `LossComputer`（1-a / 1-b 用）

`C:/code/MVP/model/loss.py`。`forward(rendering, target)` **只吃两个参数，没有 `cam_info`**：

```
loss = 1.0 * l2_loss  +  lpips_w * lpips  +  perceptual_w * perceptual
```
1-a/1-b yaml：`l2 1.0 / lpips 0.0 / perceptual 0.2` → 实际就是
`mse + 0.2 * perceptual`。

返回 `edict(loss, l2_loss, psnr, lpips_loss, perceptual_loss, norm_perceptual_loss, norm_lpips_loss)`。

**外加一项 MVP 独有的正则**（`MVP/model/mvp.py:504-509`，`mvp_offset.py:355-380` 逐字继承）：
```python
rand_dirs = torch.randn_like(xyz, requires_grad=False)
opacity_random = spherical_harmonics_opacity(opacity_degree, rand_dirs, opacity).mean()
loss_metrics["opacity_loss"] = opacity_random * 0.001
loss_metrics["loss"] += loss_metrics["opacity_loss"]
```
随机方向上的 SH 均值 × 0.001 —— 压住 opacity 的高阶分量别乱涨。
⚠️ 2Xplat 也有这项（`2Xplat/src/model/model.py:952-960`），但**算完还 `.sigmoid()`**：
```python
opacity_random = _spherical_harmonics(...).sigmoid().mean()
```
MVP 版没有 `.sigmoid()`（`sh_cuda` 的 kernel 直接出 opacity）。**两者不是同一个量，不能横比**。

### 4.2 路径 B：FineSplat `LossComputer`（1-c 用，走 2Xplat）

`C:/code/FineSplat/src/model/loss.py` / `C:/code/2Xplat/src/model/loss.py`（两份一致）。
`forward(rendering, target, cam_info)` **六项**：

```
loss = l2_w * l2                                    # 1.0
     + lpips_w * lpips                              # 0.0
     + perceptual_w * perceptual                    # 0.2
     + trans_w * trans_loss                         # 10
     + rot_w * rot_loss                             # 0.1
     + intrinsics_w * intrinsics_loss               # 0.5
```

三个相机项（`loss.py:21-74`）：
- `compute_relative_camera_loss`：**全 pairwise 相对位姿**
  `pred_w2c_i @ pred_c2w_j`，mask 掉对角，`F.huber_loss(delta=0.1)` + 测地线角
- `rot_ang_loss`：`cos = (trace(Rᵀ R_gt) − 1)/2`，`acos(clamp(±1∓eps))`
- `compute_intrinsics_loss`：**只对 fx, fy 做 MSE，且除以 224.0** 归一化
  （写死 224，换分辨率时这一项尺度会变）

`PerceptualLoss`（`loss.py:81-178`）：vgg19 把**所有 `MaxPool2d` 换成 `AvgPool2d`**，
`layer_indices` 16 层、`output_indices = [0,4,9,14,23,32]` → 5 个 block，
预处理 `img*255 − [123.68, 116.779, 103.939]`：
```
e0（像素级）+ e1/2.6 + e2/4.8 + e3/3.7 + e4/5.6 + e5*10/1.5，最后 /255
```
权重文件 `pretrained_weights/imagenet-vgg-verydeep-19.mat`（wget 拉；rank0 先下再 barrier）。

### 4.3 路径 C：`train_finesplat.py` 手工拼（Stage-2 / e2e 用）

`train_finesplat.py:409-456`。**完全不碰 `LossComputer`**：

```python
with amp: out = model(input_data, target_data)
gt      = target_data["image"].float()
renders = out["renders"]                       # num_steps 个 pass
t_idx   = randperm if loss_target_views < T    # 目标视角可随机子采样
gt_pool = gt[:, t_idx] (+ context_gt)
photo_sum = perc_sum = lp_sum = 0
for p, r in enumerate(renders):
    rf = r.float().clamp(0, 1); rl = rf[:, t_idx] (+ ctx_renders[p])
    pi  = mse(rl, gt_pool) 或 l1(rl, gt_pool)     # photometric ∈ {mse, l1}
    pci = perceptual_fn(flat_rl, flat_gp) 或 0
    lpi = lpips_fn(flat_gp, flat_rl, normalize=True).mean() 或 0
    photo_sum += pi; perc_sum += pci; lp_sum += lpi
r0 = out.get("render0")                        # e2e 额外监督 Stage-1 自身输出
if r0 is not None: photo_sum += pi0; ...; n += 1
photo, perc, lp = photo_sum/n, perc_sum/n, lp_sum/n
loss = photo + perceptual_weight*perc + lpips_weight*lp
```

**没有相机项** —— Stage-2/e2e 的 loss 里 **trans/rot/intrinsics 权重根本不存在**，
因为 `train_finesplat.py` 不读 `config.training.trans_loss_weight`。
Stage-2 精修的是高斯，位姿是冻结输入（`camera_mode: gt_pose_gt_intr`）。

超参（两份 yaml 一致）：`photometric: mse`、`perceptual_weight: 0.2`、`lpips_weight: 0.0`。
→ 实际是 `mean_over_passes(mse) + 0.2 * mean_over_passes(perceptual)`。

⚠️ **分母 `n` 在 e2e 时是 `num_steps+1 = 5`**，纯 stage2 是 `4`。
跨阶段直接比 loss 数值是错的。

## 5. 学习率调度

四个仓用了**三套不同实现**，语义不完全等价。

### 5.1 MVP / 2Xplat：HuggingFace 三选一

`MVP/training_utils.py:72-81`、`2Xplat/src/utils/training_utils.py:110-138`（两份逐字一致）：
```python
def create_lr_scheduler(optimizer, param_update_steps, warm_up_steps, scheduler_type='cosine'):
    if   scheduler_type == 'linear':   get_linear_schedule_with_warmup(...)
    elif scheduler_type == 'cosine':   get_cosine_schedule_with_warmup(...)
    elif scheduler_type == 'constant': get_constant_schedule_with_warmup(...)
    else: raise ValueError(...)
```
- **线性 warmup + cosine 退火到 0**（HF 的 `get_cosine_schedule_with_warmup` 默认
  `num_cycles=0.5`，即半周期退到 0）
- yaml 不写 `scheduler_type` → **默认 `cosine`**（`MVP/train.py:116`、
  `MVP/train_stage3.py:101`、`2Xplat/train.py:245`）
- ⚠️ `warm_up_steps` 传的是**绝对步数**（不是比例）。1-c 的 `warmup: 0` 意味着
  第 0 步直接满 lr。

### 5.2 FineSplat：手写 `lr_at`

`train_finesplat.py:195-212`，**无 scheduler 对象，每步现算**：

```python
def lr_at(step, base_lr, warmup, total, schedule="constant", decay_ratio=0.2):
    warmup = warmup * total if 0 < warmup < 1 else warmup   # ← 小于 1 视为比例
    if warmup > 0 and step < warmup:
        return base_lr * min(1.0, (step + 1) / warmup)
    if schedule == "constant":
        return base_lr
    if schedule == "wsd":
        decay_steps = max(1.0, decay_ratio * total)
        decay_start = total - decay_steps
        if step < decay_start: return base_lr          # 保持峰值
        progress = (step - decay_start) / decay_steps  # 最后 20% 才退火
    else:                                              # cosine
        progress = (step - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1 + cos(pi * progress))
```

三种 schedule：
| schedule | 形状 | 谁用 |
|---|---|---|
| `constant` | warmup 后恒定，不退火 | 默认值，无 yaml 用 |
| `wsd` | warmup → **保持峰值到 80%** → 最后 20% cosine 退火 | `stage2.yaml` |
| `cosine` | warmup → 全程 cosine 退到 0 | `end_to_end.yaml` |

⚠️ **`warmup < 1` 视为比例**，`warmup >= 1` 视为绝对步数。`stage2.yaml` 的
`warmup_steps: 200` 是绝对步数（20000 的 1%）。这个重载语义要记住。

⚠️ `stage2.yaml` 用 `wsd`（保持 1e-4 到 16000 步），`end_to_end.yaml` 用 `cosine`
（从头退到 0）。**e2e 只训 10K 步且 lr 低 5 倍，还全程退火，学习容量比 stage2 小很多** ——
它是"轻推一下"，不是重训。

### 5.3 优化器参数分组：1 维参数不加 weight decay

四个仓一致（`MVP/training_utils.py:create_optimizer`、2Xplat 同、FineSplat 走
`create_optimizer(core, ...)`）：
```python
if param.dim() == 1 or getattr(param, '_no_weight_decay', False):
    nodecay_params.append(param)      # wd = 0
else:
    decay_params.append(param)        # wd = weight_decay
```
→ LayerNorm 的 `weight`/`bias`、所有 bias、`register_token_init` 全部不吃 wd。
AdamW，`betas=(0.9, 0.95)`，不用 fused（MVP 注释里 fused 被注释掉了）。

**`stage2_lr` 分组的特例**（`train_finesplat.py:269-288`）：`train.stage2_lr` 存在时，
按 `name.startswith("model.")` 拆成两组，各自 `peak_lr`。两份 yaml 都没写，
所以默认全参数同 lr。

⚠️ **`1-c` 的 `grad_clip_norm: 1.0` 与 `1-a/1-b` 的"无 clip"** 是真实差异：MVP 的
`train_stage3.py` 没有 clip 调用（grep 无 `clip_grad_norm_`），2Xplat 有
`clip_and_step(optimizer, optim_params, training_cfg.grad_clip_norm)`（`train.py:173`）。
1-c 训的是几何 + 外观联合，clip 是必需的。

## 6. 训练循环：一个 step 到底做了什么

四个仓的循环骨架不同，细节差异集中在"什么时候 eval / 什么时候存 ckpt"。

### 6.1 MVP `train.py` / `train_stage3.py`

```
total_train_steps = config.training.train_steps
total_train_steps *= grad_accum_steps          # ← 前向步数 = 更新步数 × 累积
total_param_update_steps = config.training.train_steps
total_batch_size = batch_size_per_gpu * world_size * grad_accum_steps
...
while cur_train_step <= total_train_steps:     # ← while，不是 for
    loss = model(...).loss_metrics.loss
    (loss / grad_accum_steps).backward()
    if 到累积边界:
        optimizer.step(); lr_scheduler.step(); optimizer.zero_grad()
```
- 调度器按 `total_param_update_steps` 建（**不含** accumulation）
- `train_stage3.py` 额外有 **NaN/Inf 检测**：loss 非有限 → 跳过该 iter 并把 loss 置零
  （`train_stage3.py:169-179`）。`train.py` 没有这段。
- 两者 `tf32` 都**读 yaml**（`train.py:60-62`）

### 6.2 2Xplat `src/commands/train.py`

```
param_update_steps     = config.training.train_steps
grad_accum_steps       = config.training.grad_accum_steps
total_forward_steps    = param_update_steps * grad_accum_steps
...
is_last_accum_step = ((cur_step+1) % grad_accum_steps == 0
                      or cur_step+1 == total_forward_steps)
backward_step(..., is_last_accum_step)         # 只在最后一步 AllReduce
if is_last_accum_step:
    if loss 有限:  grad_norm = clip_and_step(optimizer, optim_params, grad_clip_norm)
    else:         print_rank0("NaN or Inf loss ... skipping optimizer step")
    optimizer.zero_grad(set_to_none=True)
    lr_scheduler.step()
    update_ema(ema, model.module)
```
比 MVP 多三件事：**只在最后累积步 AllReduce**、**grad clip**、**EMA**。
NaN 时 `lr_scheduler.step()` 仍然执行（步数照走，权重不动）。

### 6.3 FineSplat `train_finesplat.py`

```
for epoch in range(start_epoch, 1_000_000):
    if step >= num_steps: break
    set_epoch(loader, epoch)                   # ← 采样器按 epoch 变 seed
    for batch_idx, batch in enumerate(loader):
        if step >= num_steps: break
        # evaluated before the update, so step N reflects exactly N updates (step 0 = Stage 1)
        if is_main and step % eval_every == 0:
            run_watchlist(step)                # ← 先 eval 再更新
        ...
        for group in opt.param_groups:
            group["lr"] = lr_at(step, group["peak_lr"], warmup, num_steps, lr_schedule, decay_ratio)
        unposed = unposed_ratio > 0 and torch.rand(()).item() < unposed_ratio
        core.model.geometry_backbone.camera_mode = "pred_pose_pred_intr" if unposed else posed_camera_mode
        with amp: out = model(input_data, target_data)
        ... 手工拼 loss ...                    # 见 §4 路径 C
        clip_grad_norm_(params, clip); opt.step(); optimizer.zero_grad()
        update_ema(...)
```

五个细节：

**① `eval_every = config.train.ckpt_every`**（`train_finesplat.py:320`）—— 评估和存 ckpt
**共用同一个间隔**。两份 yaml 都是 1000。

**② 先 eval 再更新**（注释明写 "step N reflects exactly N updates (step 0 = Stage 1)"）。
所以 step 0 的评估结果**就是冻结 Stage-1 原始效果**，是最好的基线。

**③ `unposed_ratio`**（默认 0.0，两份 yaml 都没写）—— 每步以该概率把相机模式切成
`pred_pose_pred_intr`，**让 Stage-2 见过带噪声的位姿**。这是训练期数据增广，
不是推理配置。

**④ `loss_views`**（默认 `{}`）—— `{target: N, context: M}`：
- `target` 缺省 = 全部目标视角；小于总数时**每步 `randperm` 随机子采样**（`t_idx`）
- `context` 可以是 int，也可以是按 `num_views` 对齐的 list（`stage2.py:301-305` 写进
  `core.context_loss_views`）
→ 两份 yaml 都没写，所以默认**全部目标视角、0 个 context 视角**进 loss。

**⑤ `grad_clip` 默认 `0.5`**（`train_finesplat.py:318`），两份 yaml 都写 `1.0`。
`0` 或 `None` → `inf`（不裁）。

## 7. 复现时必须对齐的 8 个点

按"最容易踩且后果最严重"排序：

| # | 事项 | 官方值 | 后果 |
|---|---|---|---|
| 1 | **1-c 的高斯头** | `gaussians_per_patch: 4` + `opacity_degree: 0` | 漏写 → 2Xplat 原版出 496 行，ckpt 形状不匹配 |
| 2 | **tf32** | 1-c 实际 False（代码硬编码） | 以为开了加速；且三方行为不同，跨阶段数值不可比 |
| 3 | **loss 分母** | stage2 = `/4`，e2e = `/5` | 直接比 loss 数值是错的 |
| 4 | **`opacity_bias` / `scale_bias`** | −5.5137 / 4.0（1-b 起） | 漏改 → 一开始就全黑或全透明 |
| 5 | **`PTV3_DISABLE_CPE`** | 默认 `"1"`（关闭） | 改成 0 → ckpt 参数形状变化，直接加载失败 |
| 6 | **`target_has_input`** | 1-a/b/c = true，Stage-2/e2e = false | 影响 `min_required` 算法，选帧范围错 |
| 7 | **`image_embed`** | `mvp_s1`（不是 `gt_rgb`） | 换成 gt_rgb 少了 Stage-1 特征旁路，误差图语义变了 |
| 8 | **1-c 的 `warmup: 0`** | 0（绝对步数，不是比例） | 与 FineSplat `lr_at` 的"<1 视为比例"规则**不同仓不同义** |

---

## 附录 A：file:line 索引

### Dataloader
| 内容 | 位置 |
|---|---|
| MVP 标量 batch 采样器 | `MVP/dataset.py:38` `class Dataset(Dataset)`；`__getitem__` 在 `:104` |
| MVP 桶式采样器 | `MVP/data/__init__.py:34` `get_train_data_loader`；wrapper 在 `:6` |
| 2Xplat 桶式采样器 | `2Xplat/src/datasets/__init__.py`（四文件与 FineSplat 同构） |
| FineSplat 桶式采样器 | `FineSplat/src/datasets/__init__.py:get_train_data_loader` |
| `DynamicBatchedMultiFeatureRandomSampler` | 各仓 `.../batched_sampler.py` |
| `__len__` 下界估计 | `batched_sampler.py:__len__`（`total // max_batch_size // world_size`） |
| `epoch + 777` 作为 seed | `batched_sampler.py:__iter__` |
| round-robin 分片 | `batched_sampler.py:__iter__`（`batch_idx % world_size == rank`） |
| 帧窗口表（2Xplat，无 `2:`） | `2Xplat/src/datasets/dynamic_dataset.py:24-30` |
| 帧窗口表（FineSplat，多 `2:`） | `FineSplat/src/datasets/dynamic_dataset.py:24-30` |
| MVP 用 yaml `min/max_frame_dist` | `MVP/data/dataset.py` |
| `_pick_frame_window` | `FineSplat/src/utils/dataset_utils.py` |
| `_select_input_frames` / `_select_target_frames` | `FineSplat/src/utils/dataset_utils.py` |
| `_normalize_poses_to_input_frame` | `FineSplat/src/utils/dataset_utils.py` |
| `_validate_poses` 三断言 | `FineSplat/src/utils/dataset_utils.py` |
| `_w2c_stack_to_c2w` 钉最后一行 | `FineSplat/src/utils/dataset_utils.py` |
| 重试 10 次 | `FineSplat/src/datasets/base_dataset.py:__getitem__` |

### Stage-1 网络
| 内容 | 位置 |
|---|---|
| 12 通道射线图 | `FineSplat/src/model/stage1.py:897-912` `_build_raymap_input`；MVP 在 `MVP/model/utils.py:5` `compute_plucmap` |
| 三阶段 transformer | `MVP/model/mvp.py`、`2Xplat/src/model/model.py`、`FineSplat/src/model/stage1.py:431-486` |
| 交替单视图/跨视图 | `stage1.py:664-685`（`_run_stage2_blocks` / `_run_stage3_blocks`） |
| PRoPE 三段分块 | `prope_custom.py`（`head_dim=64` → 32+16+16）；`_rope_precompute_coeffs` 在 `:15`、`_rope_apply_coeffs` 在 `:38` |
| `Ks_norm` 归一化 | `prope_custom.py` `PropeDotProductAttention.__init__` |
| 8 个 coeffs buffer `persistent=False` | `prope_custom.py:__init__` + `load_state_dict`（`coeffs_x`/`coeffs_y` 在 `:121-122`） |
| DPTHead | `dpt_head.py` |
| 高斯头 `raw_dim` | `stage1.py:604-657` `gaussians_from_raw`；`2Xplat/src/model/model.py:786-796` |
| offset → 光线 | `stage1.py:505-544` `_compute_offset_rays` |
| `_expand_gaussian_head` | `stage1.py:1094-1162`（`load_state_dict` 调用在 `:1164`） |
| `_shared_scene_normalization` | `stage1.py:228-295` |
| DA3 两遍推理 + Sim(3) | `stage1.py:162-188` `_run_da3_and_normalize` |
| `_stage1_tokenize_and_encode` | `stage1.py:431` |
| `fuse_tokens` | `stage1.py:562` |

### Stage-2
| 内容 | 位置 |
|---|---|
| `default_conf` | `FineSplat/src/model/stage2.py:29-56` |
| `ErrorMapEncoder` | `stage2.py:83-193` |
| `ErrorLifter` | `stage2.py:249-325` |
| `_knn_indices` | `stage2.py:328-339` |
| `_knn_block_forward` | `stage2.py:342-378` |
| `_grid_neighbors` | `stage2.py:381-442` |
| `_block` | `stage2.py:445-461` |
| `Stage2`（零初始化 head） | `stage2.py:464-549` |
| `FineSplat.forward` | `stage2.py:701-832` |
| `_token_coord` / `_grids` | `stage2.py:839-856` |
| `_grids` 用 `g0` 的 bbox | `stage2.py:848-856` |
| PTv3 `_DISABLE_CPE` | `ptv3/ptv3.py:23` |
| `SerializedAttention` | `ptv3/ptv3.py:59-186` |
| `Block.forward` 残差布局 | `ptv3/ptv3.py:330-350` |
| `serialization` / `sparsify` | `ptv3/structure.py:40-140` |

### Loss
| 内容 | 位置 |
|---|---|
| MVP `LossComputer`（三项） | `MVP/model/loss.py` |
| MVP `opacity_loss` | `MVP/model/mvp.py:504-509`；`mvp_offset.py:355-380` |
| FineSplat/2Xplat `LossComputer`（六项） | `FineSplat/src/model/loss.py:185-290`；`2Xplat/src/model/loss.py:185-290` |
| `compute_relative_camera_loss` | `loss.py:38-67` |
| `rot_ang_loss` | `loss.py:21-35` |
| `compute_intrinsics_loss`（/224） | `loss.py:70-74` |
| `PerceptualLoss`（vgg19 + AvgPool） | `loss.py:81-178` |
| `train_finesplat.py` 手工拼 loss | `train_finesplat.py:409-456` |
| `opacity_loss` 的 2Xplat 版（带 sigmoid） | `2Xplat/src/model/model.py:952-960` |

### 训练参数 / 调度
| 内容 | 位置 |
|---|---|
| `create_lr_scheduler`（MVP） | `MVP/training_utils.py:72-81` |
| `create_lr_scheduler`（2Xplat） | `2Xplat/src/utils/training_utils.py:110-138` |
| `lr_at`（FineSplat） | `train_finesplat.py:195-212` |
| `create_optimizer`（1 维不加 wd） | `MVP/training_utils.py:create_optimizer` |
| `clip_and_step` | `2Xplat/src/commands/train.py:114-120` |
| tf32（MVP） | `MVP/train.py:60-62`；`MVP/train_stage3.py:60-62` |
| tf32（2Xplat 硬编码 False） | `2Xplat/src/commands/train.py:213-215` |
| tf32（FineSplat 硬编码 True） | `train_finesplat.py:221-222` |
| EMA（仅 rank0） | `train_finesplat.py:241-248` |
| `stage2_lr` 分组 | `train_finesplat.py:269-288` |
| `init_stage2_ckpt` | `train_finesplat.py:357-363` |
| 先 eval 再更新 | `train_finesplat.py:397-398` |
| `grad_clip` 默认 0.5 | `train_finesplat.py:318` |
| `loss_views` / `unposed_ratio` | `train_finesplat.py:297-307` |
