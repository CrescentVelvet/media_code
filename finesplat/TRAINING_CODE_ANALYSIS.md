# FineSplat 官方训练代码分析：Dataloader / 网络结构 / 训练参数 / 训练 Loss

> ⚠️ **本文是「细节附录」，不是主线。**
> 按问答逐条追加而成（2700 行），结构是**问题导向**，不适合通读。
> **要理解整体结构与五段对照，先看 [TRAINING_OVERVIEW.md](TRAINING_OVERVIEW.md)**：
> 那份按「目标 → 入口 → 配置 → 网络 → 优化器 → 调度 → 损失 → 训练流程 → 推理」一条线组织。
>
> 本文的定位是：某个反直觉数字的**推导过程**、某个坑的**完整来龙去脉**、逐行 `file:line` 索引。
> 两文冲突时以本文的 `file:line` 为准（它是原始记录），但**结构以 OVERVIEW 为准**。
>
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

## 速查：九个关键数一眼看完

> 后面全是推导。只想拿参数的人看这一节就够，每个数都标了出处章节。
>
> 1 输入图数 · 2 分辨率 · 3 预处理 · 4 **各段训什么** · 5 **网络三级结构**（不是图像金字塔） · 6 高斯数 ·
> 7 token 数 · 8 训练参数 · 9 损失函数

### ① **输入图数与 context/target 的分工**

**context = 喂进网络的图；target = 只用来算 loss 的图。** 两者取自同一 scene 的同一连续
帧窗口，**不是训练集/测试集的划分**。

| | 进网络 | 算 loss | 代码键 |
|---|---|---|---|
| **context**（代码叫 `input`） | ✅ 唯一输入 | ❌ | `input_image` / `input_c2w` / `input_fxfycxcy` |
| **target** | ❌ | ✅ 唯一监督 | `target_image` / `target_c2w` / `target_fxfycxcy` |

**三段视角数完全相同**，都是 `training.num_views = [6,12,24,32]`，
**每步随机抽一个桶**（不是按比例轮转，不是课程式切换）：

| 段 | context | target | 每样本图数 |
|---|---|---|---|
| 1-a / 1-b | **6 / 12 / 24 / 32** | **6 / 6 / 8 / 4** | 12 / 18 / 32 / 36 |
| 1-c | **6 / 12 / 24 / 32** | **6 / 6 / 6 / 1** | 12 / 18 / 30 / 33 |
| Stage-2 / e2e | **6 / 12 / 24 / 32** | **6 / 6 / 6 / 1** | 12 / 18 / 30 / 33 |

⚠️ **32v 桶只有 1 张 target**（`target_views: [6,6,6,1]`），不是笔误。context 多是为了看得全，
target 少是因为**每渲一张都要跑 CUDA raster 且要反传**，纯算力权衡。

⚠️ **`target_has_input` 决定两组能不能重叠**：1-a/b/c = `true`（target 可同时出现在
context 里，任务偏易）；Stage-2/e2e = `false`（必须剔除，真新视角合成）。

⚠️ **`data.num_input_frames: 32` 对训练无效** —— 它只被 `InferenceDataset` 读
（`src/datasets/dataset.py:115`），训练走 `DynamicInputDataset` 的
`num_views_to_input` 参数。改它不会改变训练采样。完整证据链见 §1.0 与 §1.1 的 D 小节。

**batch 里怎么处理**：一批内**所有样本共享同一个桶号**，所以形状能 stack；
跨 batch 形状会变。`input_image` 形如 `[B, 6|12|24|32, 3, 224, 224]`，
`B = [4,2,1,1][桶号]`。这就是 `batch_size_per_gpu` 必须是**列表**的原因（§1.0.3）。

**"一个 batch 是不是随机读一个桶"—— 是，但只精确到"抽桶号"这一步**：

```
抽桶号(等概率1/4) → B=bs_map[桶号] → 取 sample_idxs[idx:idx+B] 连续B个 → idx+=B
```

批内 B 个 scene 在**打乱后的序列里相邻**（不是独立随机挑），且全部打同一桶号。
每卡按 `batch_idx % 8 == rank` **轮流领批**，所以**每卡批数相同、样本数可差 16–23%**。
⚠️ 更反直觉的是：`__len__` 用最大 batch 当除数，导致**每个 epoch 只覆盖约一半 scene**
（1-a/1-b 与 1-c 都恰好 50%）。完整推导、仿真数字与"epoch 数到底怎么算"见 §1.0.1。

⚠️ **`num_views` / `target_views` / `batch_size_per_gpu` / `res_dict` 必须等长** ——
它们是四张用同一桶号索引的平行表。缺项时 `batch_size_per_gpu` 会**静默降级成 1**
（`.get(k, 1)`），而另外三张表会抛 `KeyError` 被 10 次重试吞掉，最终报
`Failed to load a valid sample after 10 retries`（§1.0.4）。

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

⚠️ **DL3DV 从 4K 到 224 是四道工序**：① 480P 包已把 3840×2160 做成 **480×270**
（`images_8/`，`SCALE=8`）→ ② 内参 `/8` + w2c 换基（离线一次性）→
③ 每步 `resize_to_cover`(398×224) + `center_square_crop`(裁掉左右 174px) →
④ `*2-1` 归一化并烘进 12 通道射线图。

⚠️ **MVP 桶式路径完全不读 `square_crop`**（全文件唯一出现在 `__main__` 块），
所以它把 480×270 **直接拉伸**成 224×224，长宽比 1.778→1.0，画面横向压扁 44%；
FineSplat 走等比+裁剪，保住长宽比但只保留 **56% 视野宽**。**两者看到的画面不一样**，
对拍前必须统一（§1.8）。

### ④ **各段训什么**：1-a/1-b 不跑 DA3，1-c 才跑

**"跑不跑 DA3"= 几何模块的权重是否被优化器更新**，不是"用不用几何"。

| | 1-a | 1-b | 1-c |
|---|---|---|---|
| **有 DA3 吗** | ❌ 没有 | ❌ 没有 | ✅ `da3-giant` |
| 相机从哪来 | **GT 位姿** | **GT 位姿** | **DA3 现场预测**（带梯度） |
| 训练的参数 | 外观骨干 | 外观骨干 + 新高斯头 | **DA3 + 外观骨干（联合）** |
| `lr` / 步数 | 2e-4 / **120K** | 2e-4 / **85K**（视界 120K） | 2e-5 / **5K** |
| 初始化 | 从零 | 1-a 的 120K ckpt | 1-b 的 85K ckpt + DA3 预训练 |
| loss 项 | l2 + perc | l2 + perc | l2 + perc + **trans 10 / rot 0.1 / intr 0.5** |

**1-a 训的是"像素→高斯→图像"**：相机是 GT 常量，不需要学，`MVPModel` 全文件无
`DepthAnything`/`da3`。它只学外观（颜色/透明度/尺度/旋转）。

**1-b 训的是"4 个高斯怎么顶 16 个高斯的面积"**：换高斯头（16→4）是换参数化，
不是微调，所以主链要跑到 **85K**（官方发布用的就是这一档）。
⚠️ **yaml 的 `train_steps: 120000` 不是要跑 120K** —— 它只是 cosine 衰减的
**视界**，官方注释明确"发布的 Stage-1 是从这次训练的 85k-step checkpoint 初始化的"
（`app_backbone_finetune.yaml:5`）。85K 处 cosine 因子 ≈ **0.205**、lr ≈ **4.1e-5**，
即"跑到七成、lr 已降到五分之一"时停，**不能把 `train_steps` 改成 85000 来提前停**
（那样会改变 85K 之前整条 lr 曲线）。正确做法是保留 120K horizon + 独立停止上限
（本仓 `training.stop_steps: 85000`，见 `STAGE1_EXECUTION_PLAN.md`）。

**1-c 训的是"DA3 在 6~32 图下估出可用相机"**：`all_images = cat([input, target])`
一次全喂 DA3，预测位姿**带梯度**，loss 从渲染一路流回去。`trans` 权重给到 **10**
（外观项 1.0 的 10 倍）说明主矛盾是拉准位姿。

**为什么 1-c 只要 5K 步**：① 外观已过 205K 步（1-a 120K + 1-b 85K），只需适配新相机分布；
② `warmup: 0` + `lr` 小 10 倍 + `grad_clip 1.0` 三件套说明是"轻推"不是重训；
③ 几何输出维度极低（每帧 6 DoF + 4 内参），比"每视角 12,544 个高斯"低几个数量级；
④ `stage1_224res.pt` 就是它的产物，Stage-2 能用说明是官方验证过的收敛点。
⚠️ 但 5K 是**官方验证值不是通用下限** —— 换数据集/换 backbone 要重新估（§2.1.1）。

### ⑤ **子阶段网络结构**：一个骨干，三级 token 网格（不是图像金字塔）

⚠️ **先澄清最大的命名坑：代码里的 `stage1/stage2/stage3` 是网络的三个"深度级"，
跟训练阶段 1-a / 1-b / 1-c 毫无关系。** 前者是 `config.model.stage1_nlayer` 之类的
**网络超参**，后者是 `train_steps` 之类的**训练流程**。官方用了同一个词，极易混。

**它也不是图像金字塔**：输入**只有一种分辨率**（224×224），没有多尺度图像、
没有图像 resize 池化。所谓"三级"只发生在 **token 网格**上 —— 同一张图切出的
特征图被逐级降采样，然后三段 Transformer 各自在上面做注意力。

**整条前向链**（`MVP/model/mvp.py:347-440`，2Xplat `src/model/model.py:392-408` 同构）：

```
224×224×12 射线图
  → patch_embed (4×4 无重叠) ................. 56×56 = 3136 token，dim 256
  → [stage1: 2 层 Transformer，全单视图] ...... 留下 256@56²  → DPT 尺度 1
  → merge_block1: dwConv2d(k2s2) → 28×28 ..... dim 256→512
  → [stage2: 4 层，单/跨交替] ................. 留下 512@28²  → DPT 尺度 2
  → merge_block2: dwConv2d(k2s2) → 14×14 ..... dim 512→1024
  → [stage3: 8 层，单/跨交替] ................. 留下 1024@14² → DPT 尺度 3
  → DPTHead: 三尺度自粗向细融合，上采样回 56×56
  → gaussian_decoder: Linear(dim3 → 224 或 92)
```

⚠️ **真正的"金字塔"只有最后 DPTHead 那一步**：它把 14²、28²、56² 三个尺度
融合回 56²（`refinenet3→2→1` 逐级 bilinear 上采样，§2.5）。前面的降采样是
**单向的、不回头**——stage1 的 56² 分辨率是靠"提前留副本"保下来的，不是上采样回来的。

| 级 | 层数 | 宽度 | 序列长度 | 注意力范围 | 出口分辨率 |
|---|---|---|---|---|---|
| stage1 | **2** | **256** | **56×56 + 4 = 3140 / 视角** | **仅单视图** | 56×56 |
| stage2 | **4** | **512** | **28×28 + 4 = 788 / 视角** | **组内**（group_size=2） | 28×28 |
| stage3 | **8** | **1024** | **14×14 + 4 = 200 / 视角**，全局 `200×v` | **全局跨视图** | 14×14 |

**一句话记法**：**级数固定 2/4/8 层、宽度 256/512/1024、分辨率 56/28/14，
三次降采样（patch 4×4 + 两次 dwConv2d 2×2），只有宽度在涨、网格在缩。**

**这三段在四个仓里是同一套**：MVP、2Xplat `TwoExpertModel`、FineSplat `Stage1Model`
的 `merge_block1/2`、`resize_block1/2`、`dpt_head` 构造代码逐行相同。
唯一差异是 **PRoPE 的 patch 网格**：MVP 硬编码 30×16 / 480×256
（`MVP/model/mvp.py:218-244`），FineSplat/2Xplat 运行时算
（`patches_x = width // (patch_size*2)`，`stage1.py:820-834`）—— 这也是
1-a 的 `resize_h: 224` 与硬编码 480 冲突会 assert 失败的原因（§7 坑 1）。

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

### ⑥ **高斯数量**：每补丁 16 个 → 4 个，这是 1-b 的分水岭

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

**16 → 4 不是简单砍掉 3/4，而是配了三个旋钮一起换**（详见 §2.6.1）：

| 旋钮 | 1-a | 1-b 起 | 作用 |
|---|---|---|---|
| 高斯/补丁 | 16 | **4** | 点数 ÷4 |
| `scale_bias` | −6.9 | **−5.5137**（= −6.9 + ln4） | 线性尺度 ×4，投影面积 ×16 |
| `opacity_bias` | −2.0 | **+4.0** | 初始 α 从 **36%** 提到 **76%** |

净效果：**覆盖面积 ×4（超配），单点更实**。用 1/4 的点数画出同样实心的画面。

### ⑦ **token 数量**：与高斯数是两回事

| 段 | token/视角 | 6v 全局 | 32v 全局 |
|---|---|---|---|
| stage1 输出（=高斯头输入） | 56×56 = **3136** | 18,816 | 100,352 |
| stage2 输出 | 28×28 = **784** | 4,704 | 25,088 |
| stage3 输入（含 register） | 14×14+4 = **200** | **1,200** | **6,400** |

`stage3` 的 `1,200 / 6,400` 就是 attention 序列长度，直接决定显存
（`batch × seq²`，见 §1.3）。**token 数 ∝ v，attention 显存 ∝ v²。**

### ⑧ **训练参数**：六份配置的主差异

| 项 | 1-a | 1-b | 1-c | Stage-2 | e2e |
|---|---|---|---|---|---|
| 步数 | **120K** | **85K**（视界 120K） | **5K** | **20K** | **10K** |
| lr | **2e-4** | **2e-4** | **2e-5** | **1e-4** | **2e-5** |
| warmup | **3000** | **3000** | **0** | **200** | **200** |
| schedule | cosine | cosine | cosine | **wsd** | cosine |
| batch/GPU | **[32,16,8,8]** | 同 | **[4,2,1,1]** | **同 1-c** | 同 |
| grad clip | **无** | 无 | **1.0** | 1.0 | 1.0 |
| AMP | bf16 | bf16 | bf16 | bf16 | bf16 |
| tf32 实际值 | True | True | **False**（代码硬编码） | **True** | **True** |

完整六份（含 MVP stage3）见 §3.1；tf32 三方矛盾见 §3.4。

### ⑨ **损失函数**：三条路径，别混

| 路径 | 用在哪 | 组成 |
|---|---|---|
| **A** MVP `LossComputer` | 1-a / 1-b | `mse×1.0 + lpips×0 + perceptual×0.2` + **opacity 正则 ×0.001** |
| **B** FineSplat `LossComputer` | 1-c（2Xplat） | A 的四项 + `trans×10 + rot×0.1 + intrinsics×0.5` |
| **C** 手工拼 `train_finesplat.py` | Stage-2 / e2e | `mean_passes(mse) + 0.2×mean_passes(perceptual)`，**无相机项** |

三个要点：

- **1-a/1-b 没有任何相机 loss**（`LossComputer` 签名里就没有 `cam_info`）
- **相机项用相对位姿**，因为绝对位姿依赖坐标系 gauge（§4.2）
- **Stage-2 的分母是 4，e2e 是 5**（多一个 `render0`），跨阶段比 loss 数值是错的

⚠️ **opacity 正则只在 A、B 两条路径有**，Stage-2/e2e（路径 C，`train_finesplat.py` 手写）
**没有这一项**。所以从 1-a 日志切到 Stage-2 时，`opacity_loss` 会凭空消失，不是坏了。
另外**MVP 版和 2Xplat 版的这个量不是同一个东西**（后者多一次 `.sigmoid()`），
不能横比数值 —— 详见 §2.6.1 末节。

---

## 0. 先看全貌：四段训练链与代码归属

FineSplat 的 Stage-1 不是"一个模型训一次"，而是**四段串联**，每段跑在**不同的官方仓**里。
这是理解后面所有细节的前提——同一个 `dim1=256` 在四段里指的可能是完全不同的采样器。

| 段 | 配置文件 | 入口脚本 | 所在仓 | 模型 class | 步数 | 训练什么 |
|---|---|---|---|---|---|---|
| 1-a | `stage1/app_backbone_pretrain.yaml` | `train_stage3.py`（见 §0.1） | MVP | `model.mvp.MVPModel` | 120K | 外观骨干，像素对齐头，SH0 |
| 1-b | `stage1/app_backbone_finetune.yaml` | `train_stage3.py` | MVP | `model.mvp_offset.MVPModel` | **85K** | 外观骨干，patch 头，SH1 |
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
而 `MVP/train.py:75-80` 原样把它塞进 `DataLoader(batch_size=batch_size_per_gpu, ...)`，
torch 要求 `batch_size` 是正整数。同仓的 `train_stage3.py:70-76` 走
`get_train_data_loader()`（`MVP/data/__init__.py:35`），内部用
`batch_sampler=dataset.make_sampler(...)` 才吃 list。

⚠️ **顺带纠正一个流传的说法：`train.py` 不是死代码。** 它服务 MVP 原版
`train_stage1.yaml`（标量 `batch_size: 8`）和 `train_stage2.yaml`（标量 `batch_size: 2`），
两份配置都能正常运行，而且它们的 `resize_h`（270 / 544）与 `MVP/model/mvp.py:218-244`
里 PRoPE 的硬编码网格（`30×16/480×256` / `60×34/960×544`）**自洽**。
只有 FineSplat 的两份 `app_backbone_*.yaml`（list batch）跑不了它。
详见 §1.1 A 小节的用途对照表。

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

### 1.0 先分清 context 与 target：它们不是"训练集/测试集"

这是最容易误解的一处。**context（代码里叫 `input`）和 target 是同一个 scene、同一个
帧窗口里的两组视角，分工是"输入侧"与"渲染侧"，不是数据划分。**

```
一个 scene（DL3DV 一段视频，几百帧）
   └─ 随机取一个连续帧窗口 [_pick_frame_window，长度 30~200]
        ├─ target 帧：6 / 6 / 6 / 1 张（随桶变）  ← 只用作监督
        └─ context 帧：6 / 12 / 24 / 32 张（随桶变）← 只用作输入
```

**context（`input_*`）**：喂给网络的图像。网络只看这些帧的 RGB + 位姿/内参，
把它们的像素"提"成高斯点云。**训练时它的 GT 图不参与 loss**。

**target（`target_*`）**：只用来算 loss。网络输出高斯后，在 target 位姿上**渲一张图**，
再和 target 的 GT 图比。**target 的图从不进网络输入**。

一句话分工：

| | 进网络吗 | 算 loss 吗 | 代码键名 |
|---|---|---|---|
| **context / input** | ✅ 是唯一输入 | ❌ 不进（有个例外，见下） | `input_image` / `input_c2w` / `input_fxfycxcy` |
| **target** | ❌ 不进去 | ✅ 是唯一监督 | `target_image` / `target_c2w` / `target_fxfycxcy` |

**这个划分的三个反直觉后果**：

**① `target_has_input` 决定两组帧能不能重叠。**
1-a/1-b/1-c 是 `true` —— target 帧**允许同时出现在 context 里**，此时相当于"输入里给过这张图，
要它渲回来"，任务退化成自编码，偏容易。Stage-2/e2e 是 `false` —— target 帧必须从候选里
**剔除**（`dynamic_dataset.py:123`），变成真正的"新视角合成"。这也直接改了 `min_required`
的算法（`num_input + num_target - 1` vs `max(...) - 1`，见 §1.4）。

**② target 数远少于 context 数，因为渲染是 O(target) 次全图 raster。**
6v 桶是 6 context + 6 target，32v 桶是 32 context + 1 target。**context 多是为了让网络看得全，
target 少是因为每渲一张都要跑一遍 CUDA rasterizer 且要反传梯度**。这是纯算力权衡，
不是"32 视角时只关心 1 个新视角"这种语义。

**③ "context 不进 loss"有一个例外**：`context_loss_views`（`stage2.py:583`）。
默认 0（两份 yaml 都没写），设成 k>0 时会 `randperm(v)[:k]` 抽 k 个 context 视角
也算 photometric loss（`stage2.py:748-752`）。**这是 Stage-2 专属的正则**，Stage-1 没有。

**为什么这套设计能省一半显存**：如果把 context 也拿去做监督，就要在 context 位姿上再渲
一遍全图并反传。官方把"看"和"渲"分开，**每步只渲 target 那几张**，梯度只从这几次 raster
回流。这就是 `num_views` 能开到 32 而 target 只留 1 的原因。

### 1.0.1 iter / step / batch / epoch 的准确含义（含一个反直觉后果）

#### 先讲人话：batch 到底是什么

抛开代码，先看一个类比。**想象你是一个老师，要批改一摞作业。**

- 作业本 = 数据集里的 scene（DL3DV 一共 10347 个）
- 你一次**抱一摞**到桌上 = **一个 batch**
- 一摞改完、记一次分数 = **一个 step**
- 摞与摞之间不是按编号来的，是**先抽签决定这摞多厚**，再按顺序抓那么多本
- 整摞作业从头到尾抓过一遍 = **一个 epoch**

**关键就一句：这套系统里"一摞多厚"是每摞重新抽签决定的，不是固定的。**
抽到"厚"就抱 32 本，抽到"薄"就抱 8 本。这就是为什么 batch 的形状会漂。

**那"桶"是什么？** 桶就是"这摞作业里每本作业的规格"。

⚠️ **桶号是从"视角少"往"视角多"排的**（`num_views: [6,12,24,32]` → 下标 0 是 6 视角）：

```
桶 0 → 每本只要  6 张照片（6 个视角）+ 6 张答案    ← 最轻，一摞抱 32 本
桶 1 → 每本要 12 张照片 + 6 张答案                 ← 一摞抱 16 本
桶 2 → 每本要 24 张照片 + 8 张答案                 ← 一摞抱  8 本
桶 3 → 每本要 32 张照片 + 4 张答案                 ← 最重，一摞只抱 8 本
```

（以上是 1-a/1-b 的真实配置：`num_views: [6,12,24,32]`、`target_views: [6,6,8,4]`、
`batch_size_per_gpu: [32,16,8,8]`。三个列表**按下标对齐**，第 i 位就是同一个桶的三件事。）

为什么一摞里必须全是同一规格？因为要**叠成一个张量**送进 GPU。张量是矩形，32 张照片的
作业和 6 张照片的作业没法叠在一起。所以规则是：**抽一次桶号 → 整摞统一规格 → 整摞数量按该桶的 batch 定。**

于是有两个数量，**它们是一对死绑的关系，不是两个独立旋钮**：

| 抽到 | 一摞几本 | 每本图数（输入+答案） | 这摞图总数（单卡） |
|---|---|---|---|
| 桶 0（6v） | **32** 本 | 6 + 6 = 12 | **384** |
| 桶 1（12v） | 16 本 | 12 + 6 = 18 | **288** |
| 桶 2（24v） | 8 本 | 24 + 8 = 32 | **256** |
| 桶 3（32v） | 8 本 | 32 + 4 = 36 | **288** |

**注意最后一列：不是常数（384/288/256/288）。** 这就是"等算力"直觉崩掉的地方（详见 §1.3）。
官方把 batch 一路减到 8，是想"视角多的桶少抱几本，显存别炸"；但**视角数是平方进显存的**，
线性减本追不上平方增长，32v 桶反而最重（`batch×seq²` 是 6v 的 7.11 倍）。

**再讲清一个常见误解：不是"随机读一个桶"。** 随机的是"抽哪个桶"，抽完之后
那 B 本作业是**按顺序连着抓的**（`sample_idxs[idx : idx+B]`），不是随机挑 B 本。
整条顺序在 epoch 开头 `rng.shuffle` 只打乱一次，之后一路往下消费，不回头。

**再讲清一个常见误解：不是"随机读一个桶"。** 随机的是"抽哪个桶"，抽完之后
那 B 本作业是**按顺序连着抓的**（`sample_idxs[idx : idx+B]`），不是随机挑 B 本。
整条顺序在 epoch 开头 `rng.shuffle` 只打乱一次，之后一路往下消费，不回头。

#### 名词表

| 名词 | 准确定义 | 代码里对应什么 |
|---|---|---|
| **iter**（iteration） | **一次 `next(loader)`**，取出一批数据 | `for data_dict in data_loader:` 的一轮 |
| **batch** | 一个 iter 产出的**样本集合**，`B = batch_size_per_gpu[桶号]`（每卡） | `DynamicBatchDatasetWrapper` 返回的 list |
| **forward step** | 一次前向 + 反传（**不区分是否更新权重**） | `cur_train_step`（MVP）/ `cur_step`（2Xplat） |
| **param update step** | 一次 `optimizer.step()` | `cur_param_update_step` |
| **epoch** | **采样器 `__iter__` 自然耗尽一次** | `for epoch in range(1000000):` 的一轮 |

⚠️ **三个最容易混的点：**

**(1) 本仓训练里 `iter` 与 `forward step` 是 1:1**（`grad_accum_steps: 1`，六份 yaml 全是 1），
但代码**不保证**——只有 `grad_accum > 1` 时才会一个 step 跑多次 iter：

```python
# MVP/train_stage3.py:165-172
update_grads = (cur_train_step + 1) % grad_accum_steps == 0 or ...
```

2Xplat 的命名更直白：`total_forward_steps = param_update_steps × grad_accum_steps`
（`train.py`）。**读日志时 `Forward step` 和 `Param update step` 是两个数**，
`grad_accum=1` 时才相等。

**(2) epoch 数是"跑出来的"，不是配的。** 六份 yaml 都**没有** `num_epochs` 这个键。
外层是 `for epoch in range(1_000_000)`（MVP `train_stage3.py:132`、2Xplat `train.py:146`、
FineSplat `train_finesplat.py:385`），靠 `if step >= num_steps: break` 提前跳出来。
`train.py` 里那个 `total_num_epochs` 变量算出来了但**没人用**（`MVP/train.py:97`）。

**(3) 一个 batch 不是"随机读一个桶"——是先抽桶号，再在这个桶里取连续样本。**
见下面第二小节。

#### ★ 反直觉后果：每 epoch 有约一半 scene 完全没被看到

`__len__` 用**最大** batch 做除数（`batched_sampler.py:58-72`）：

```python
max_batch_size = max(feature_to_batch_size_map.values())     # 1-a/1-b 是 32
total_batches  = total_size // max_batch_size                 # 10347 // 32 = 323
return total_batches // world_size                            # 323 // 8 = 40
```

而 `__iter__` 的停机条件是**自己这个 rank 产满 `target_batches = len(self)` 批**就退出
（`batched_sampler.py:107-137`：`while idx < N and batches_yielded < target_batches`）。
每批实际消耗的样本是 `feature_to_batch_size_map[随机抽到的桶]`，**期望值 = 平均 batch**。

于是每 epoch 消费的样本数 ≈ `__len__ × world × 平均batch`，覆盖率是：

```
每 epoch 覆盖率 = 平均 batch ÷ 最大 batch
```

| 配置 | batch 列表 | 平均 | 最大 | 预测覆盖率 | 仿真实测 |
|---|---|---|---|---|---|
| 1-a / 1-b | `[32,16,8,8]` | 16 | 32 | **50.0%** | 49.6% |
| 1-c / Stage-2 / e2e | `[4,2,1,1]` | 2 | 4 | **50.0%** | 49.8% |
| 假设 `[8,8,8,8]` | 全等 | 8 | 8 | 100% | 99.6% |

仿真（DL3DV 10347 scene，8 卡，按 `__iter__` 逐行复刻）：

```
1-a/1-b: __len__=40/卡 → 全局 320 批 → 消费 5128 样本 = 49.6%
         ★ 每 epoch 有 5219 个 scene（50.4%）完全没被看到
1-c    : __len__=323/卡 → 全局 2584 批 → 消费 5156 样本 = 49.8%
         ★ 每 epoch 有 5191 个 scene（50.2%）完全没被看到
```

**影响有多大 —— 要看你是按"批"还是按"样本"数 epoch，两者差 4 倍：**

| 口径 | 1-a/1-b（120K 步） | 1-b（85K 步） | 1-c（5K 步） |
|---|---|---|---|
| 每 epoch 全局批数 | 320 | 320 | 2584 |
| **按批算**：`步数 ÷ 每 epoch 批数` | **375 epoch** | 266 epoch | **1.9 epoch** |
| 每步全局 scene 数（期望） | 128 | 128 | 16 |
| 总 scene 次 ÷ 10347 | 1484 | 1052 | 8 |

⚠️ **"1.9 epoch"不是训练不足**：5K 步对 1-c 只有不到 2 轮，但它做的事只是把相机来源换掉
（§2.1.1），不是重学外观。反过来，**别拿"按批算的 epoch 数"去估算数据是否看得够** ——
一个 epoch 只覆盖一半 scene，按批算会系统性高估（375 看着像 375 遍，实际是 375 遍
**各覆盖一半**）。

**它真正解释的现象**：为什么"一个 epoch 多少步"这个数，按 `10347 / (32×8)` 算出 40、
按 `10347 / (16×8)` 算出 80，**两个都不对**。真实值是 `__len__ × world` = **320**。
前两个数只是碰巧等于 `__len__`（40）或它的两倍。

#### 每卡分片：不是"平均分样本"，是"轮流领 batch"

`batched_sampler.py:133-136`：

```python
batch = [tuple([sample_idxs[idx + i]] + feat_idxs) for i in range(batch_size)]
if batch_idx % self.world_size == self.rank:      # ← round-robin
    yield batch
    batches_yielded += 1
batch_idx += 1
idx += batch_size
```

**执行顺序**（这是理解分片的关键）：

1. **每张卡都从 index 0 开始遍历同一个 `sample_idxs`**（同 seed → 同 shuffle 顺序）
2. 每张卡**各自**抽桶号、算 batch_size、推进 `idx`
   —— ⚠️ 但 `rng` 是每卡独立初始化的同种子 `np.random.default_rng(epoch+777)`，
   所以**各卡抽到的桶序列完全相同**
3. 第 `batch_idx` 批只交给 `batch_idx % world == rank` 那张卡 yield，其余卡跳过但仍推进

**后果：每卡批数完全相同（各 `__len__` 批），但每卡样本数不同** —— 因为各卡抽到的桶组合不同。
仿真值：

| 配置 | 每卡批数 | 每卡样本数 min / max | 差距 |
|---|---|---|---|
| 1-a/1-b | 各 40 批 | 560 / 688 | **22.9%** |
| 1-c | 各 323 批 | 601 / 697 | **16.0%** |

⚠️ **这就是最容易踩的坑：`DistributedSampler` 保证"每卡样本数差 ≤ 1"，这套采样器不保证。**
`batch_idx % world` 在**批**层面轮转，而批的大小本身不等，所以负载天然倾斜。
DDP 每步要 AllReduce 等最慢的卡，实际速度由样本最多的那张卡决定。

**为什么不能简单改成"按样本均分"：** batch 大小由桶号决定，而桶号是每卡独立抽的
（为了让各卡数据分布不同以增加随机性）。要均分样本就得让各卡协调桶序列，
那就退化成全局同步采样，牺牲了随机性。官方选了简单实现，代价是 16–23% 的负载不均。

---

### 1.0.2 batch 里图像数量怎么处理：同桶同 batch，四个张量形状随桶漂

#### 先回答"一个 batch 是不是随机读一个桶" —— 是，但"随机"只在桶号这一层

准确的执行顺序是 **"抽桶号 → 定 batch 大小 → 从这个桶里取连续若干 scene"**，
不是"随机挑 batch_size 个 scene"：

```
① 抽桶号：      feat = rng.integers(4)              → 0/1/2/3，等概率 25%
② 定 batch 大小：B   = [32,16,8,8][feat]（1-a/1-b）  → 这一批就是 B 个样本
③ 取 scene：    sample_idxs[idx : idx+B]            ← ★ 连续切片，不是随机挑
④ 全部打同一桶：batch = [(scene_i, feat) for scene_i in ③]
⑤ 交给某一张卡：if batch_idx % world == rank: yield batch
⑥ idx += B，回 ①
```

**第 ③ 步是重点**：`sample_idxs` 在 epoch 开头被 `rng.shuffle` 打乱过一次，
之后**顺序消费、不回头**。所以一批内的 B 个 scene 在打乱后的序列里是**相邻的**，
对原始 scene 顺序而言是随机的，但对彼此而言不是独立随机抽样。

**推论（影响 loss 曲线）：** 同一批里的 B 个 scene 共享同一个桶号，
所以**每批的输入视角数完全一致**，但**跨批会在 6/12/24/32 之间跳**。
这意味着 loss 的方差比"固定 batch 大小"的训练大得多 —— 看到一个尖峰，
先确认那一步是不是抽到了 32v 桶，而不是急着怀疑出了 bug。

**⚠️ 顺带纠正一个常见误解：桶号是"每批抽一次"，不是"每样本抽一次"。**
`feat_idxs` 在 `while` 循环**内部**（每批一次），然后 `batch = [tuple([sample_idxs[idx+i]] + feat_idxs) ...]`
把这**同一个** `feat_idxs` 灌给批内所有样本（`batched_sampler.py:129-131`）。
这是"同桶同 batch"的字面来源，也是张量能 stack 的唯一原因。

---

关键在于 **batch 的张量形状不是固定的，它跟着当前桶走**。整个机制分四层：

**第一层：采样器决定"这一批全是同一个桶"**

`DynamicBatchedMultiFeatureRandomSampler.__iter__`（`batched_sampler.py:85-137`）：

```python
feat_idxs   = [rng.integers(pool_size) for pool_size in self.pool_sizes]  # 本例只有 1 维 → 1 个数
scaling_feat = feat_idxs[0]                       # 这就是桶号 0/1/2/3
batch_size   = feature_to_batch_size_map[scaling_feat]   # [4,2,1,1][桶号]
batch        = [(sample_idx, 桶号) for i in range(batch_size)]
```

`pool_sizes = [len(num_views)] = [4]`，所以 `feat_idxs` 只有一个元素 = 桶号。
**一批里所有样本共享同一个桶号** —— 这是"桶式 batch"的全部含义，也是形状能 stack 的前提。

**第二层：`__getitem__` 按桶号查表拿视角数和分辨率**

`base_dataset.py:112-126` `_getitem_fn`：

```python
idx, dict_idx = idx                       # dict_idx = 桶号
resolution  = self._resolutions[dict_idx]     # (224,224)
input_view  = self._input_views[dict_idx]     # 6/12/24/32
target_view = self._target_views[dict_idx]    # 6/6/6/1
return self._get_views(idx, resolution, input_view, target_view)
```

三个 dict 都是 `dict(enumerate(列表))`，**桶号就是下标**。所以三张表必须等长，
否则 `KeyError`（见 §1.0.4）。

**第三层：每个样本出两个 `[N,3,224,224]` 张量，N 随桶变**

`_get_views` 返回的 `input_image` 是 `[6|12|24|32, 3, 224, 224]`，
`target_image` 是 `[6|6|6|1, 3, 224, 224]`。

**第四层：DataLoader 的默认 collate 把 list 叠成 batch**

`DynamicBatchDatasetWrapper.__getitem__`（`datasets/__init__.py:29-41`）收到的是
`batch_indices = [(idx,桶), (idx,桶), ...]`，返回 `[dataset[i] for i in ...]` —— 一个 **list of dict**。
DataLoader 的默认 collate 再把它叠成：

```
input_image  : [B, 6|12|24|32, 3, 224, 224]
target_image : [B, 6|6|6|1,    3, 224, 224]
input_c2w    : [B, 6|12|24|32, 4, 4]
input_fxfycxcy: [B, 6|12|24|32, 4]
```

其中 `B = [4,2,1,1][桶号]`。**跨 batch 形状会变，batch 内部完全一致** —— 这就是它可以
绕过 `DistributedSampler`（那个默认所有样本同形状）的原因，也是 `batch_size_per_gpu`
必须是**列表**而不是标量的原因。

**实测四个桶的完整形状（8 卡，1-c）**：

| 桶 | B/gpu | context | target | `input_image` | `target_image` | 每步图数（8卡） |
|---|---|---|---|---|---|---|
| 0 | 4 | 6 | 6 | `[4,6,3,224,224]` | `[4,6,3,224,224]` | 384 |
| 1 | 2 | 12 | 6 | `[2,12,3,224,224]` | `[2,6,3,224,224]` | 288 |
| 2 | 1 | 24 | 6 | `[1,24,3,224,224]` | `[1,6,3,224,224]` | 240 |
| 3 | 1 | 32 | 1 | `[1,32,3,224,224]` | `[1,1,3,224,224]` | 264 |

⚠️ **注意 target 第 4 桶只有 1 张**：32 context 视角 + 1 个目标视角。这是官方配置，
不是打字错误（`target_views: [6,6,6,1]`）。1-a/1-b 是 `[6,6,8,4]`，第 4 桶渲 4 张。

⚠️ **每步图数并不守恒**（384/288/240/264），所以"四个桶凑成等算力"这个直觉不成立，
真正的主项是 attention 二次项，详见 §1.3。

**1-a/1-b 的同一张表（`batch_size_per_gpu: [32,16,8,8]`、`target_views: [6,6,8,4]`）
差别很大，别把两组数混用**：

| 桶 | B/gpu | context | target | `input_image` | `target_image` | 每步图数（8卡） |
|---|---|---|---|---|---|---|
| 0 | 32 | 6 | 6 | `[32,6,3,224,224]` | `[32,6,3,224,224]` | **3072** |
| 1 | 16 | 12 | 6 | `[16,12,3,224,224]` | `[16,6,3,224,224]` | **2304** |
| 2 | 8 | 24 | 8 | `[8,24,3,224,224]` | `[8,8,3,224,224]` | **2048** |
| 3 | 8 | 32 | 4 | `[8,32,3,224,224]` | `[8,4,3,224,224]` | **2304** |

这组数里 **6v 桶的图数（3072）反而是 24v 桶（2048）的 1.5 倍**，和 1-c 的排序完全相反
（1-c 是 384/288/240/264，桶 0 最多、桶 3 居中）。原因是 1-a/1-b 的 batch 是 `[32,16,8,8]`，
**桶 2 和桶 3 的 batch 相同（都是 8）**，而桶 3 的 `target_views` 只有 4（桶 2 是 8），
所以桶 3 的图数 288 略高于桶 2 的 256。

**这两组配置的差别值得单独记一句**：1-a/1-b 用 **大 batch + 少 target**（想让外观骨干
在一步里看尽量多的场景），1-c/Stage-2 用 **小 batch + 多 target**（要渲更多视角来算 loss）。

### 1.0.3 round-robin 分片到底是什么：按批轮流发，不是按样本均分

`batched_sampler.py:132-137`：

```python
if batch_idx % self.world_size == self.rank:      # ← 只在自己轮到的批上 yield
    yield batch
    batches_yielded += 1
batch_idx += 1
idx += batch_size
```

**关键：每张卡都从 index 0 开始跑同一个 `sample_idxs` 序列，但只有一张卡在每批上真正 yield。**
不是"把数据集切成 8 份各拿一份"，而是"8 张卡一起看同一条序列，轮流拿走属于自己的那些批"。

**真实前 16 批（8 卡，seed=777，1-a/1-b 的 `[32,16,8,8]`）**：

```
批号   0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15
卡号   0   1   2   3   4   5   6   7   0   1   2   3   4   5   6   7
桶号   3   2   1   1   0   2   1   3   1   0   1   1   1   2   1   2
大小   8   8  16  16  32   8  16   8  16  32  16  16  16   8  16   8
```

- **卡号那行是死规律**：`batch_idx % 8`，卡 0 拿批 0/8/16/…，卡 4 拿批 4/12/…
- **大小那行完全随机**：因为它由桶号决定，而桶号是每批独立抽的
- 第一轮里**卡 4 抽到 32、卡 3 只拿到 16** —— 负载从这里就开始偏

**于是产生两个必须区分的结论**：

| 量 | 是否相等 | 原因 |
|---|---|---|
| 每卡**批数** | ✅ 完全相等（各 `__len__` 批） | `batch_idx % world` 严格轮转 |
| 每卡**样本数** | ❌ 可差 16–23% | 批大小不等，抽到 32 桶的卡吃亏 |

仿真（DL3DV 10347 scene）：1-a/1-b 每卡 560～688（**22.9%**），1-c 每卡 601～697（**16.0%**）。

⚠️ **这是与 `DistributedSampler` 的根本差别**：后者按**样本**切，保证每卡样本数差 ≤ 1；
这套采样器按**批**切，只保证批数相等。DDP 每步要 AllReduce 等最慢的卡，
所以**实际吞吐由样本最多的那张卡决定**，不是平均值。

**为什么官方不做成均分样本**：批大小由桶号决定，桶号又是每卡**独立抽**的
（为了各卡数据分布不同、增加随机性）。要均分样本就得让各卡协调桶序列，
那就退化成全局同步采样，牺牲了随机性。官方选了简单实现，代价是这 16–23% 的不均。

**怎么验证自己算对了**：在 `__iter__` 里统计每个 rank 的 `(批数, 样本数)` 直方图。
若各卡批数相等而样本数不等 → 正常；若**批数**都不相等 → 说明 `world_size` 传错了。

### 1.0.4 `num_views` / `target_views` / `batch_size_per_gpu` / `res_dict` 为什么必须等长

**因为它们是四个用同一个下标索引的平行表**，长度就是桶数。

`base_dataset.py:14-17` 三行构造三个 dict，`base_dataset.py:52-53` 再用 `len(num_views)`
当桶池大小：

```python
self.num_views = config.training.num_views              # 桶数的唯一定义
self._set_resolutions(config.training.res_dict)         # dict(enumerate(res_dict))
self._set_input_views(config.training.num_views)        # dict(enumerate(num_views))
self._set_target_views(config.training.target_views)    # dict(enumerate(target_views))

# make_sampler:
num_of_num_views = len(self.num_views)                  # ← 桶数 = 4
feature_to_batch_size_map = {i: bs for i, bs in enumerate(batch_size_per_gpu)}
pool_sizes = [num_of_num_views]
```

**四个约束逐条拆**：

**① `res_dict` / `target_views` 必须与 `num_views` 等长**
桶号 `dict_idx ∈ [0, len(num_views))`。少一项 → 该桶下 `self._resolutions[dict_idx]`
抛 `KeyError`。

**② `batch_size_per_gpu` 必须与 `num_views` 等长**
`feature_to_batch_size_map = dict(enumerate(batch_size_per_gpu))`。
注意这里**不会**报错：`__iter__` 用的是 `.get(scaling_feat, 1)`（`batched_sampler.py:120`），
**缺桶时静默降级成 batch=1**。表现是那个桶的吞吐量掉了 4 倍而**不报任何错**，
只有看 wandb 的 `samples/s` 才会发现。这是个很隐蔽的坑。

**③ 短的那一侧会拖低 `__len__`**
`__len__` 用 `max(feature_to_batch_size_map.values())` 估批数（`batched_sampler.py:60-82`）。
如果批量表被截短，`max` 变小 → `total_batches` 变大 → epoch 变长、每步桶分布跟着变。

**④ `res_dict` 每项必须是 `[h, w]` 二元组，不能写成 `224`**
`_set_resolutions` 里 `tuple(res)`，传标量会 `TypeError: 'int' object is not iterable`。

**真正危险的失败模式是它被吞掉**：`base_dataset.BatchDataset.__getitem__` 有
**10 次重试**（`base_dataset.py:128-150`）：

```python
for _ in range(self.max_num_retries + 1):
    try:
        return self._getitem_fn(idx)
    except Exception:                       # ← KeyError 也被吞
        idx = (np.random.randint(0, len(self)), idx[1])   # 换 scene，桶号不变
```

`KeyError` 被 `except Exception` 接住，然后换 scene 重试 —— **桶号 `idx[1]` 不变，
所以重试 10 次必然全失败**，最后抛的是
`RuntimeError: Failed to load a valid sample after 10 retries.`。
现场看着像"数据坏了/某几个 scene 有问题"，实际是配置表长短不一致。
本仓 `NOTES.md` 8a-2 记过这个症状的实际发生过程。

**正确写法**（以官方 1-c 为例，四张表都是 4 项）：

```yaml
training:
  num_views:          [6, 12, 24, 32]    # 桶数 = 4
  target_views:       [6, 6,  6,  1 ]    # 4 项 ✓
  batch_size_per_gpu: [4, 2,  1,  1 ]    # 4 项 ✓
  res_dict:                              # 4 项 ✓
    - [224, 224]
    - [224, 224]
    - [224, 224]
    - [224, 224]
```

**加桶/删桶的标准动作**：四张表**同时**改，且 `_FRAME_DIST_BY_NUM_INPUTS` 里要有对应的
`num_input_views` 键（`dynamic_dataset.py:33-40`），否则 `_frame_dist_bounds` 抛
`NotImplementedError`。例如加一个 48v 桶，要同时改四张表 + 在帧窗口表里加 `48: (200, 250)`。

⚠️ **这五个失败模式全部被 10 次重试掩盖**，现场一律表现为
`RuntimeError: Failed to load a valid sample after 10 retries.`。因为
`_frame_dist_bounds` 也在 `_get_views` 内部调用（`dynamic_dataset.py:105`），
而 `_getitem_fn → _get_views` 整条链在 `try` 里。**排查顺序**：
① 四张表长度是否一致 → ② `num_views` 每项在帧窗口表里有键吗 →
③ `assert min_dist >= min_required`（`dynamic_dataset.py:108-114`）是否被序列长度卡住。
把 `base_dataset.py:128-150` 的 `except Exception` 临时改成打印 `repr(e)` 是最快的定位手段。

### 1.1 三套采样器的本质差异

这是三个仓最实质的分歧点。**不是"参数不同"，是"采样范式不同"**。

**A. MVP `train.py` — 普通 DistributedSampler，固定 batch**

> ⚠️ **这条路径只服务 `train_stage1.yaml` / `train_stage2.yaml`（标量 batch），
> 它跟 1-a / 1-b 没有任何关系。** `train_stage3.yaml` 虽然名字里有 stage3，但它
> `batch_size_per_gpu` 是 list、`dataset_name` 写的是顶层 `dataset.Dataset`，
> 而 `train.py` 用 `DataLoader(batch_size=<list>)` 会直接报错 —— 所以它也跑不了 `train.py`。
> 1-a/1-b/1-c/Stage-2/e2e 五个实际训练段都**不**走这条路径，详见 D 小节。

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

**这条路径什么时候真的会被用到 —— 说清楚，别以为它是"死代码"：**

| 用途 | 能不能跑 | 依据 |
|---|---|---|
| **MVP 原版 stage-1 训练**（`train_stage1.yaml`：`batch_size: 8` 标量、`resize_h: 270`、`train_stage: 1`） | ✅ 能 | 标量 batch + prope 硬编码 `30×16 / 480×256` 与 270×480 自洽（§2.4 的推导） |
| **MVP 原版 stage-2 训练**（`train_stage2.yaml`：`batch_size: 2`、`resize_h: 544`、`train_stage: 2`） | ✅ 能 | 标量 batch + prope 硬编码 `60×34 / 960×544` 与 544×960 自洽 |
| **FineSplat 的 1-a / 1-b**（`app_backbone_*.yaml`） | ❌ **不能** | `batch_size_per_gpu` 是 `[32,16,8,8]`（list），`DataLoader` 拒收 |
| **MVP `train_stage3.yaml`** | ❌ 不能 | 同上（`[4,2,1,1]`） |
| **MVP `inference.yaml`** | ✅ 能 | `inference.py` 单独一份，`batch_size_per_gpu: 1` |

**所以"FineSplat 为什么写了 `train.py` 却用不上"的答案是：**
FineSplat 的 README（`README.md:123-127`）直接抄了 MVP 的启动命令 `train.py --config ...`，
但两份 `app_backbone_*.yaml` 是**按 MVP 的桶式入口 `train_stage3.py` 改的**（加了
`num_views` / `target_views` / `res_dict` / list batch），**没有回头改 README**。
这是官方文档与配置脱节，不是配置写错。

**1-a / 1-b 的真实入口是 `MVP/train_stage3.py`** —— 它读 `data/` 包（`get_train_data_loader`），
才是能吃 list batch 的那一套。这也是本仓 `finesplat/stage1ab_setup.py` 打补丁的对象。

**B. 2Xplat / FineSplat — 桶式动态 batch**

`DynamicBatchedMultiFeatureRandomSampler`（`FineSplat/src/datasets/batched_sampler.py`，
2Xplat 同结构）：

```
__iter__:
  seed = self.epoch + 777                    # batched_sampler.py:96
  rng  = np.random.default_rng(seed)         # 每 epoch 固定种子，可复现
  sample_idxs = arange(total_size); rng.shuffle   # ← 整个 epoch 只洗这一次
  idx = 0; batch_idx = 0
  while idx < len(sample_idxs) and batches_yielded < len(self):   # ← 双重停机条件
      feat_idxs   = [rng.integers(pool) for pool in self.pool_sizes]   # 每批抽一次桶
      batch_size  = feature_to_batch_size_map.get(feat_idxs[0], 1)     # 缺桶静默降级
      batch = [tuple([sample_idxs[idx+i]] + feat_idxs)
               for i in range(batch_size)]        # ★ 连续切片，不回头
      if batch_idx % world_size == rank: yield batch                   # round-robin
      batch_idx += 1; idx += batch_size
```

⚠️ **`batches_yielded < len(self)` 这个条件决定"一个 epoch 跑多远"**，而 `len(self)` 是
用**最大** batch 算出来的下界。所以每个 epoch 只消费约 `平均batch / 最大batch` 比例的样本
（1-a/1-b 与 1-c 都是 **50%**）。完整推导与仿真见 §1.0.1。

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
| "1-a 输入 32 张图" | 把 `data.num_input_frames: 32` 当真了 | 那是推理键，训练是 6/12/24/32 随机抽桶（§1.1 D 小节） |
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
（**来自 `training.num_views`，不是 `data.num_input_frames`**，见 §1.1 D 小节）：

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

> ⚠️ 本节讲的是 **MVP 标量路径**（`train.py` + 根目录 `dataset.py`）的实现。
> 1-a/1-b 走的是桶式路径（`data/dataset.py`），**那一份完全不读 `square_crop`**，
> 会把画面直接拉伸。**两套实现不同**，完整对比见 §1.8。

| 项 | MVP 标量路径 | FineSplat |
|---|---|---|
| 宽高比 | 固定 `resize_w = int(resize_h/540*960)`（`dataset.py:69`） | 配置直给 `resize_h`/`resize_w` |
| 对齐 patch | `round(resize_h/patch)*patch`，`patch = patch_size * patch_factor` | 配置值已是 224 的倍数 |
| 方形裁剪 | `square_crop: true` 中心裁（`resize_and_crop`） | 同 |
| 随机裁剪 | `random_crop` 默认 **1.0**（= 关闭）。只有 `train_stage2.yaml` / `train_stage3.yaml` 写 `0.77`：先放大 `1/0.77` 再中心裁回，同时 `intrinsics[:, :2] *= mag/cur`。**`train_stage1.yaml` 没写，1-a/1-b 实际不裁剪** | 无 |
| resize 插值 | `cv2.resize`（默认 bilinear） | `resize_mode` 可配，默认 `lanczos` |

⚠️ MVP 的 `random_crop_ratio` 只抽**一次**：先处理 target 拿到 ratio，再传给 input
复用（`dataset.py:190,196`）。两个视角集必须用同一裁剪，否则内参不一致。

### 1.7 `_validate_poses` 的硬断言

两仓都在拿数据后立刻断言（`dataset.py:188-201`）：

- `|t| > 1e3` → assert False（场景尺度失控）
- `det(R)` 有 nan → assert False
- `det(R)` 不≈1 → assert False（旋转矩阵不正交）

失败直接杀进程，不降级。这是刻意的——位姿错了后面全白训。

### 1.8 DL3DV 从原始 4K 到 224×224：一共四道工序

**"DL3DV 原始输入不是 224×224"这句话要拆成两层**：一个是**存储分辨率**（数据包就带这个），
一个是**计算分辨率**（训练时喂进网络的）。中间有四道工序，前三道在数据准备期做完，
第四道在每个 `__getitem__` 里实时做。

```
DL3DV-ALL-480P 原始 zip
   3840 × 2160  (4K, 8 倍下采样版)
        │
   ① 解包 + 8 倍空间下采样 → images_8/*.png
        ↓      （官方数据包已经做好，字节原样 copy）
   480 × 270    ← 这是"DL3DV 原始输入"的真实尺寸
        │
   ② 内参 /8、w2c 换基、写 opencv_cameras.json
        ↓      （一次性离线：23_prepare_dl3dv.py）
   480×270 + fx/fy/cx/cy + w2c  （磁盘上长期就是这份）
        │
   ③ 每帧读入 → resize_to_cover → center_square_crop
        ↓      （每个 __getitem__ 实时）
   224 × 224
        │
   ④ *2-1 归一化 + 烘进 12 通道射线图
        ↓
   [B, V, 12, 224, 224]
```

#### ① 存储层：为什么是 480×270 而不是 4K

DL3DV-ALL-**480P** 这个包名就是答案：官方已经把 3840×2160 按下采样做成了
**480×270**，存在 zip 内的 `images_8/` 目录里（"8" = 1/8 边长）。
`23_prepare_dl3dv.py:53` 的 `SCALE = 8.0` 就是这个关系：

```python
SCALE = 8.0  # 480P zip: 3840×2160 -> images_8 480×270
```

⚠️ **480P 包里没有 4K 原图**。想用更高清必须下 DL3DV-ALL-960P 或 1K/2K 卷，
但那不是官方 FineSplat 的训练口径 —— 官方 `data.root: datasets/dl3dv_480` 明确指向 480P。

⚠️ 480×270 是 **16:9**，但 `270 = 2×135` 是偶数、`480 = 2^5×15` 能被 16 整除，
所以 `/8` 之后仍可继续被 2 整除 —— 这点很重要，因为 `resize_to_cover` 之后要
`round` 到整数，如果原始不是 8 的倍数会直接抛
`ValueError: 分辨率非 8 整除`（`23_prepare_dl3dv.py:59-60`）。

#### ② 内参层：/8 与 w2c 换基（离线一次性）

`23_prepare_dl3dv.py:66-80` 做的三件事：

```python
"h": int(h/8), "w": int(w/8)                    # 尺寸 /8
"fx": t["fl_x"]/8, "fy": t["fl_y"]/8,           # 焦距 /8
"cx": t["cx"]/8,   "cy": t["cy"]/8              # 主点 /8
W = inv(A4 @ T @ C_FLIP)                        # 位姿换基
```

**内参为什么能直接 /8**：内参是像素单位的量，图像边长缩 8 倍，焦距和主点的像素坐标
同比例缩 8 倍，视线方向不变。这一步不需要重投影验证，因为 `x = fx·X/Z + cx` 里
`fx` 和 `cx` 都 ×1/8，`X/Z` 不变 → 归一化坐标不变。

**位姿为什么要换基**：NeRF 系（`transform_matrix`，OpenGL 约定，y 向上 z 向后）→
OpenCV 系（y 向下 z 向前），靠 `C_FLIP = diag(1,-1,-1)` 翻转 y/z 两轴；
顶层 `applied_transform` 是 DL3DV 的坐标系归一化矩阵，要一起乘进去。
本仓做过 6 帧全组合枚举，只有这一个式子能让旋转和平移误差同时为 0
（详见 `23_prepare_dl3dv.py:19-22` 的记录）。

**「这一步能不能省」已实测分层**（`24_audit_dl3dv_pose.py`，2026-12-03，经同日复审修订）：

| 漏掉哪步 | 性质 | 训练侧归一化能否吸收 | 后果 |
|---|---|---|---|
| 漏 `applied_transform`（A4） | 世界侧左乘（纯旋转） | ✅ **消去**（真实场景 平移差 1.2e-07、旋转差 1.2e-07） | 无影响——每场景 `_normalize_poses_to_input_frame` 本就是左乘一个平均相机系 |
| 漏 `C_FLIP`（相机侧 y/z 翻转） | 相机局部轴重定义 | ❌ **不吸收** | 相机中心逐位不变，但 `w2c_bad = C @ w2c_ok`：同一像素的世界射线夹角**中心恒 180.000°**、四角 143.44°；正确系下 z>0 的点全变 z<0（落到相机背后）。相对旋转变为 `C·R_rel·C`（实测残差 0.00e+00） |

所以**真正不能省的是 `C_FLIP`**，而不是常被强调的 A4。

⚠️ 判据别用"归一化后旋转差多少度"：那依赖平均相机系是否合法。六相机等角圆环会让
`forward` 均值退化为 ~1e-16、旋转块 det≈4e-10、正交误差 1.0，此时算出的角度是浮点
噪声（第一版曾据此写"180°"）。也**不要写"相对位姿不变"**——实测相对旋转差 2.75～20.3，
是变的。可靠判据是 P2 逐位对拍 + P3b 像素射线夹角。

实测（`24_audit_dl3dv_pose.py`）：原始 zip 的 `transform_matrix` 朝向判据中位 −0.874
（OpenGL，带 `applied_transform`）；现网产物 **12/12 逐位等于 `inv(A4 @ T @ C_FLIP)`**、
0/12 等于 `inv(A4 @ T)`；**正式训练实际读的 10347 条清单另抽 20/20 同样匹配**。

⚠️ **边界**：以上只证明「转换正确、漏 C 会毁监督」，**不构成 12K 模糊的归因**——
训练数据本身是对的（见 `STAGE1_ALIGNMENT.md` 同日复审）。

⚠️ **官方没有做去畸变**（`23_prepare_dl3dv.py:10` 明确记录）：`k1..p2` 五个畸变系数
**直接丢弃**。480P 包里已经过一轮重采样，残差畸变按官方口径就是"不建模"。

#### ③ 计算层：每帧实时 resize + crop，两仓做法不同

这是**唯一一道每步都跑的工序**，也是两仓最实质的分歧。DL3DV 的 480×270 是 16:9，
224×224 是 1:1 —— **必须二选一：压扁（丢长宽比）还是裁掉（丢视野）**。

**FineSplat / 2Xplat 走"裁掉"**（`dataset_utils.py:22-104`）：

```python
scale = max(target_h/orig_h, target_w/orig_w) = max(224/270, 224/480) = 0.8296
scaled_h = round(270 * 0.8296) = 224
scaled_w = round(480 * 0.8296) = 398          # ← 等比放大到"覆盖"224×224
image = resize(scaled_w=398, scaled_h=224, LANCZOS)
crop_size = min(224, 224) = 224
start_w = (398-224)//2 = 87                   # ← 左右各裁 87，总共裁掉 174 列
image = image[..., 0:224, 87:311]
intrinsics[2] -= 87                           # cx 跟着平移
```

**结果：保留 224/398 = 56% 的原始视野宽度，长宽比不失真。**

**MVP 桶式走"压扁"**（`MVP/data/dataset.py:18-40`）：

```python
image = cv2.resize(image, (224, 224))         # ← 480×270 硬拉成 224×224
new_fx = fx * (224/480); new_fy = fy * (224/270)   # fx/fy 缩放比不同 → 各向异性
```

长宽比从 1.778 变成 1.0，**画面横向压扁 44%**，等于把 FOV 人为改了。

⚠️ **MVP 桶式路径完全不读 `square_crop`** —— 全文件 `square_crop` 唯一出现在
`data/dataset.py:247`（`__main__` 自测块）。所以 yaml 写 `square_crop: true`
**对 1-a/1-b 无效**。这是官方两套入口分裂留下的坑，本仓
`stage1ab_setup.py:196-262` 打了补丁（把 `resize_and_crop` 改成接受 `square_crop`
并按 `resize_h/540*960` 保纵横比缩放到 patch 倍数再中心裁）。

**两者视野对比**：

| | 缩放 | 裁切 | 保留视野 | 长宽比 | 重采样 |
|---|---|---|---|---|---|
| FineSplat/2Xplat | 398×224（等比） | 左右各 87px | **56% 宽** | 保持 16:9 局部 | LANCZOS |
| MVP 桶式 | 224×224（拉伸） | 无 | **100% 宽但压扁** | **1.778→1.0** | cv2 bilinear |

⚠️ **做数值对拍必须先统一这条**。同样的 224×224 张量，两者看到的画面根本不一样，
PSNR 差几个 dB 说不清是谁的问题。本仓对齐口径见 `STAGE1_ALIGNMENT.md:175`。

#### ④ 张量层：归一化 + 12 通道射线图

预处理最后一步不是"变成张量"那么简单，而是**把相机信息烘进通道**：

```python
image = tensor / 255.0                       # [0,255] → [0,1]
i_normalized_image = image * 2.0 - 1.0       # [0,1] → [-1,1]
i_raymap_images = concat([ray_o, ray_d, o_cross_d, i_normalized_image], dim=2)
#                           3        3         3              3          = 12 通道
```

**所以进 Transformer 的不是 3 通道图，是 12 通道**。相机不再是外挂参数，
而是输入的一部分（详见 §2.2）。这也是"换相机不用改模型"的原因。

⚠️ **重采样核会影响报数**：`resize_mode` 两个选项 `lanczos`（PIL 重采样 uint8）
和 `bilinear_antialias`（torch 对 float 张量重采样）**不可互换** —— 核不同、
量化时机也不同。`dataset_utils.py` 的注释明确要求"报 PSNR 时必须声明用的哪个"。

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

### 2.1.1 三段各训什么：参数冻结表

**"不跑 DA3"和"跑 DA3"不是"用不用几何"，而是"几何模块的权重是不是被优化器更新"。**

先把三段的参数归属列清楚。整个模型只有两大块：

```
TwoExpertModel / MVPModel
  ├─ geometry_backbone / pose_regressor   ← DA3-giant（只有 1-c/Stage-2/e2e 有）
  └─ appearance_backbone                  ← 三阶段 Transformer + DPTHead + GaussianDecoder
                                              （三段都有，且三段都在训）
```

| | 1-a | 1-b | 1-c |
|---|---|---|---|
| 模型类 | `MVPModel`（MVP 仓） | `mvp_offset.MVPModel`（本仓重建） | `TwoExpertModel`（2Xplat 仓） |
| **有 DA3 吗** | ❌ **没有** | ❌ **没有** | ✅ **有**（`da3-giant`） |
| 几何（相机）从哪来 | **GT 位姿**（数据集直接给） | **GT 位姿** | **DA3 现场预测** |
| 训练的参数 | 外观骨干全部 | 外观骨干全部（含新高斯头） | **DA3 + 外观骨干**（联合） |
| 损失项 | l2 + perceptual | 同 | l2 + perceptual + **trans/rot/intr** |
| 初始化 | 从零（`from scratch`） | 从 1-a 的 120K ckpt 热启 | 从 1-b 的 85K ckpt 热启（外观）+ DA3 预训练权重 |
| 步数 | 120,000 | **85,000**（cosine 视界 120,000） | **5,000** |

**① 1-a 训练的是什么：只训"像素→高斯→图像"这一条通路**

`MVPModel.forward`（`MVP/model/mvp.py:347-519`）**完全不用 DA3** ——
全文件搜 `DepthAnything` / `da3` **零命中**。它直接读数据里的 GT 位姿：

```python
i_fxfycxcy = input_data_dict["fxfycxcy"]      # ← GT 内参
i_c2w      = input_data_dict["c2w"]           # ← GT 位姿
ray_o, ray_d = compute_plucmap(i_fxfycxcy, i_c2w, h, w)   # 直接烘成射线
```

所以 1-a 的训练目标非常单纯：**给定正确的相机，学会把图像变成能复原图像的高斯**。
它要学的是"外观"——颜色、透明度、尺度、旋转该长什么样。相机是已知常量，不需要学。

⚠️ **1-a 的 loss 里没有相机项**，因为 `MVP/LossComputer.forward(rendering, target)`
签名里根本没有 `cam_info` 参数（§4.1）。位姿是 GT，没有"预测得对不对"这回事。

**② 1-b 训练的是什么：换高斯头，重学"4 个高斯怎么表达 16 个高斯的面积"**

1-b 同样是纯外观训练、不用 DA3，但它把高斯头从"每 patch 16 个像素对齐高斯"
换成"每 patch 4 个 + depth/offset 参数化"（§2.6）。**参数量骤减 4 倍，但每个高斯要覆盖
4 倍面积**，所以 `scale_bias` 从 −6.9 改成 −5.5137（= −6.9 + ln4）、
`opacity_bias` 从 −2.0 改成 4.0。

它要重新学的是：**怎么用 1/4 的点数表达同样的表面**。这不是微调，是换了一套几何参数化。
所以也要跑到 85K（主链）—— 和 1-a 同量级，都不是"几步微调"能完成的。
⚠️ 但 1-b 的 `train_steps: 120000` 只是 cosine 视界，**实际发布用的是 85K**（见上）。

⚠️ 1-b 的模型类 `model.mvp_offset.MVPModel` **在公开 MVP 仓里不存在**
（见 §0.1 阻塞 #2），本仓按 FineSplat `stage1.py` 逐行移植重建（`finesplat/mvp_offset.py`）。

**③ 1-c 训练的是什么：让 DA3 学会"在只有 6~32 张图时估出可用相机"**

1-c 才第一次引入 DA3-giant（`stage1.yaml:36-38`）：

```yaml
da_model_name: da3-giant
da_model_weights_path: pretrained_weights/da3_giant.safetensors
mvp_weights_path: pretrained_weights/appearance_backbone.pt   # ← 1-b 的产物
```

`GeometryBackbone.predict_cameras`（`stage1.py:120-161`）**在训练期就是把
`input+target` 全部图像喂进 DA3**，拿走它预测的 `c2w` 和 `fxfycxcy`：

```python
all_images = cat([input_images, target_images], dim=1)   # 一次性全喂
output = self._forward_pose_regressor(all_images, gt_fxfycxcy)
i_c2w = output["extrinsics"][:, :v]                       # ← 预测位姿，不是 GT
```

**关键：这些预测位姿是带梯度的**。DA3 没有被冻结，梯度从渲染 loss 一路流回去，
所以 1-c 在教 DA3 **"你的相机要估到能让下游渲对图的程度"**。这是纯几何自监督
（photometric），不需要相机真值。

配套的 loss 也变了 —— 多了三项显式的相机约束（`stage1.yaml:84-86`）：

```yaml
trans_loss_weight: 10        # 相对平移
rot_loss_weight: 0.1         # 相对旋转（测地线角）
intrinsics_loss_weight: 0.5  # fx/fy 的 MSE
```

**trans 权重给到 10**，是外观项（l2=1.0）的 10 倍 —— 说明 1-c 的主要矛盾是**把位姿拉准**，
而不是把像素磨细。像素那边已经有 1-a/1-b 打好的底子。

⚠️ **1-c 是"联合训练"不是"只训 DA3"**：`stage1.yaml` 没有任何 `freeze` 键，
`create_optimizer(model, ...)` 收的是整个 `model` 的全部 `requires_grad=True` 参数
（`2Xplat/src/utils/training_utils.py:74-75`）。所以 DA3 和外观骨干**同时被更新**。
`mvp_weights_path` 只是**初始化**外观骨干，不是冻结它。

⚠️ **1-c 的 tf32 被代码强制关掉**（`2Xplat/src/commands/train.py:213-215` 硬编码 `False`），
虽然 yaml 写 `use_tf32: true`。联合训练对数值更敏感，官方选择了保守设置（§3.2 ③）。

#### 为什么 1-c 只用 5,000 步

这是用户最容易怀疑的一点：**前两段各跑 120K / 85K，第三段只有 5K，是不是训练不足？**

不是。三个理由，按权重排：

**① 它不是在"从零学习"，是在"改一个已经很不错的解的坐标系"**

进入 1-c 时，外观骨干已经过了 1-a（120K）+ 1-b（85K）= **205K 步**，
已经能把 DL3DV 的图像渲得很准。1-c 要做的事只有一件：**更换相机的来源** ——
从"数据集给的 GT 位姿"换成"DA3 现场预测的位姿"。外观不用重学，只需要**适配**
新的（带误差的）相机分布。

**② `warmup: 0` + `lr: 2e-5` 的组合说明它是"轻推"**

| | 1-a / 1-b | 1-c |
|---|---|---|
| `lr` | 2e-4 | **2e-5**（小 10 倍） |
| `warmup` | 3,000 | **0**（第 0 步直接满 lr） |
| `grad_clip_norm` | 无 | **1.0**（开始要裁剪） |

`warmup: 0` 是因为不需要"慢慢起步"—— 权重已经在一个好点上，直接给满 lr 也不会炸。
`lr` 小 10 倍是因为**大幅更新会破坏 205K 步积累的外观**。`grad_clip` 是因为
DA3 的梯度比外观骨干野得多，必须有闸门。

**③ 它要学的是一个"低维量的映射"，不是一个高维分布**

DA3 要输出的东西很小：每帧一个 `c2w`（6 自由度）+ 4 个内参。相比外观骨干要生成
**每视角 12,544 个高斯**（= 3136 patch × 4），几何的输出维度低几个数量级。
低维映射收敛快得多 —— 5K 步 × 8 卡 × 期望 batch 2.0（`[4,2,1,1]` 四桶均分）
≈ **8 万次样本更新**，对 6 DoF 的回归任务足够。

**④ 反证：如果 5K 步不够，官方不会这么发布**

`train/stage1_224res.pt` 就是 1-c 的产物，README 明确写它是 Stage-2 的输入
（`README.md:132-134`）。Stage-2 在这个权重上能用，说明 1-c 的 5K 步是**经官方验证过的收敛点**。

⚠️ **但不能反过来推"任意场景 5K 都够"**：官方是 8 卡 × 2215 个场景 × DL3DV 全域。
换数据集、换 DA3 backbone、或从零训 DA3 都要重新估算步数。本仓
`STAGE1_EXECUTION_PLAN.md` 明确禁止"自行减步数"，也是这个道理 —— 5K 是**官方验证值**，
不是**通用下限**。

#### 一句话总结三段，逐句核对

| 常见说法 | 判定 | 更准确的说法 |
|---|---|---|
| "1-a 在训练逐像素的高斯" | ✅ **基本对，但要补精度** | 1-a 是 **4×4 patch 内 16 个高斯**（stride 1，一像素一个），拼满才是逐像素。**只有 1-a 是 16/补丁** |
| "1-b 在训练 2×2 token 的高斯" | ⚠️ **半对，术语要拆** | 2×2 不是 token 数，是**每 patch 4 个高斯（2×2 子网格，stride 2px）**。token 仍是 56×56=3136/视角，**没变** |
| "1-c 在训练 DA3 相机估计" | ❌ **不完整，这是关键偏差** | 1-c 是 **DA3 + 外观骨干联合训练**，不是只训 DA3。而且 DA3 的输出也含**内参**，不只是相机位姿 |

**为什么第二句要拆术语**：`gaussians_per_patch: 4` 配的是 `patch_size: 4`，
即"一个 4×4 像素的 patch 里放 2×2 个高斯、每个高斯管 2×2 像素"（stride = 4/2 = 2px，
`stage1.py:752`）。**token 是 Transformer 的单位（56×56），高斯是 3D 表示的单位（12,544）**，
两者不是同一个层级 —— 详见 §2.6。

**为什么第三句是实质偏差**：`stage1.yaml` 里**没有任何 `freeze` 键**，`create_optimizer`
收的是整个 model 全部 `requires_grad=True` 的参数（`2Xplat/src/utils/training_utils.py:74-75`）。
`mvp_weights_path` 只是**初始化**外观骨干，**不是冻结它**。所以 1-c 同时在动两样东西：
- DA3：学"在只有 6~32 张图时估出可用相机"
- 外观骨干：适配"带误差的相机"这个新输入分布

如果 1-c 真的只训 DA3，那 5,000 步就完全说得通了；正因为**外观也在动**，
才需要 `lr` 降到 2e-5（防破坏 205K 步积累）+ `grad_clip_norm: 1.0`（DA3 梯度野）。

**最简版三句话**（推荐背这个）：

```
1-a：给定 GT 相机，学会「像素 → 16 个/补丁的高斯 → 渲回图像」，SH0 纯漫反射
1-b：同样给定 GT 相机，把高斯砍到 4 个/补丁（2×2 子网格），升到 SH1 补视角高光
1-c：首次引入 DA3，DA3 和外观骨干联合训练，让「预测相机 → 渲对图」这条链成立
```

**三段共同的骨架完全一致**（`dim 256/512/1024`、层数 `2/4/8`、`inter_multi 4`、
`head_dim 64`、`group_size 2`、`patch_size 4`、`in_channels 12`），
**变的只有三样：高斯头（16→4、raw 14→23）、SH 阶数（0→1）、几何来源（GT→DA3）。**
记这三样就够了。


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

### 2.5.1 SH（球谐）是什么：为什么一会儿 SH0 一会儿 SH1

#### 一句话：SH 管的是「同一颗高斯，从不同角度看颜色不一样」

普通点云只能给一个固定 RGB。但真实物体不是这样 —— **同一块表面，正对着看和斜着看，
颜色会变**（高光、金属反光、掠射角发亮）。3DGS 用**球谐函数（Spherical Harmonics, SH）**
来表达这种"颜色随视角变化"。

**机制**：颜色不再是一个数，而是一组**系数 × 一组基函数**：

```
c(view_dir) = Σ_k  b_k(view_dir) · coeff_k
```

- `b_k(view_dir)` 是**基函数**，只跟视角方向有关，是**固定不变**的数学函数（不用学）
- `coeff_k` 是**系数**，网络要预测的就是它
- `degree = d` 时，基函数个数是 **(d+1)²**

所以 SH 就是**"把颜色随视角的函数变化做了一次傅里叶式的展开"**：
degree 越高，能表达的视角变化越复杂。

| `sh_degree` | 基函数 | RGB 通道 | 每高斯颜色维度 | 能表达什么 |
|---|---|---|---|---|
| **0** | 1 | 3 | **3** | **纯漫反射**，颜色与视角无关（只有常数项） |
| **1** | 4 | 12 | **12** | 加一阶方向项，能表达**简单的高光/亮度渐变** |
| 2 | 9 | 27 | 27 | 更细的各向异性反射 |
| 3 | 16 | 48 | 48 | 接近镜面 |

`color_dim = 3 × (sh_degree + 1)²`（`stage1.py:740`、`mvp.py:172` 都是这个式子），
乘 3 是因为 R/G/B 各自独立一套系数，**按通道分块存**（R 的全部 SH 系数、G 的、B 的）。

#### SH0 为什么等于"纯漫反射"

degree=0 时只有一个基函数，它的值是个常数：

```
b_0 = 0.2820947917738781    （= 1/(2√π)，就是那个 pSH0）
c = 0.28209 · coeff_0
```

**常数基 × 系数 = 一个固定颜色，与看的角度完全无关。** 这就是"漫反射"的数学定义。

⚠️ 注意那个 0.28209 也解释了 opacity 那节为什么 `pSH0 · bias` 能直接算出初始 α ——
**α 也是一个 degree-0 的 SH**，用的是同一套机制，所以 1-b/1-c 全线 `opacity_degree: 0`
意思是"**这颗球的不透明度不随视角变**"（§2.6.1）。

#### 为什么 1-a 用 SH0、1-b 起改成 SH1

**这不是随手调的，是两段任务性质不同。**

| | 1-a | 1-b / 1-c / Stage-2 / e2e |
|---|---|---|
| `sh_degree` | **0** | **1** |
| 每高斯颜色维度 | 3 | **12** |
| `raw_dim` | 14 | **23** |
| 建模能力 | 纯漫反射 | 带方向性高光 |

**① 1-a 是"打地基"，不是"学反光"。** 1-a 从零训一个外观骨干，要解决的是"把像素提到
高斯点云、位置和尺度别跑飞"。这时候**加 SH1 只是多 9 个自由度和 9 行输出，纯增加优化难度**，
对"地基能不能站住"没有帮助。而且 1-a 是从零开始，颜色本来就要从头学 —— 先把"平均颜色"
学对，比学"高光随角度怎么变"重要得多。

**② 1-b 是"补细节"，这时候高光才有意义。** 1-b 从 1-a 的 ckpt 热启，位置/尺度/α 已经
基本就位，剩下的误差里**相当一部分是视角相关的外观差**（训练集里同一场景多视角，
同一个表面在不同相机下颜色确实不同）。SH1 正好补这块。

**③ 顺带一个显存账**：1-a 是 16 高斯/patch、1-b 是 4 高斯/patch。1-a 如果也用 SH1，
`raw_dim` 会从 14 涨到 23，每视角行数从 `50,176 × 14 = 70 万` 变成 `50,176 × 23 = 115 万`
—— 在 16 高斯/patch 已经最重的前提下，再加 SH1 会更炸。**先减高斯数（16→4），
再加 SH 阶数（0→1），是这个顺序的原因之一。**

#### 从 SH0 升到 SH1 时怎么不破坏已有权重

`_expand_gaussian_head`（`stage1.py:1108-1150`）的做法的关键一行是**新增系数填零**：

```python
color_w = rearrange(color_w, "ah aw (c d) D -> ah aw c d D", c=3)   # 拆成 R/G/B
color_w = torch.cat([color_w, zeros(...)], dim=-2)                  # 新 SH 阶补 0
```

**为什么必须补零**：SH1 的 3 个新增基函数在**系数为 0 时贡献为 0**，所以
"SH0 系数原样保留 + SH1 系数全零" = **初始渲染和原来完全一致**。

这意味着转换是**无损热启**：不会因为升阶导致第一步 loss 暴涨，网络从"等价于 SH0"
的位置开始，需要时才慢慢学出方向性。

⚠️ 反过来**降阶不能这么做**（SH1 → SH0 要丢信息），所以代码里的 `color_dims` 只接受
`(目标维度, 3)` 两种可能（`stage1.py:1108`：`(self.color_dim, 3) if self.color_dim == 12 else ...`），
即"已经是 12 就直接过，是 3 就升到 12"，**没有降阶分支**。

#### 一句话记住

**SH 是"颜色随视角怎么变"的展开式，degree 越高表达越复杂但参数越多。
1-a 用 SH0（纯漫反射，先把地基打稳），1-b 起用 SH1（补视角相关高光）；
升阶靠新增系数填零实现无损热启。**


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

### 2.6 高斯头：368 维 → 92 维的演进

这是 1-b/1-c 的核心改动。**头部行布局完全不同**：

**MVP / 1-a（像素对齐，`mvp.py`）**
```
每 patch 16 高斯（patch_size=4 → 4×4 子网格，一像素一高斯）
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

### 2.6.1 opacity（不透明度）到底是什么：一个 0~1 的"这个点算不算数"

#### 先用大白话讲：高斯点云是怎么画出图的

3DGS 不是"一个像素一个颜色"，而是**撒一大堆半透明的彩色小球**（就是高斯），然后
**从相机出发往画面里每条视线看过去，把挡在路上的小球按前后顺序叠起来**。

每个小球有两个属性决定它长什么样：

| 属性 | 管什么 | 大白话 |
|---|---|---|
| `xyz` / `scale` / `rotation` | 位置、大小、朝向 | 这个球**在哪、多大、怎么歪** |
| `color`（SH 系数） | 颜色 | 这个球**什么颜色** |
| **`opacity`** | **不透明度 α** | **这个球"实不实"——是块石头还是一团雾** |

`opacity` 就是这个球的**实心程度**，取值 0~1：

- `α = 1.0` → 完全不透明，**后面的东西全被它挡住**
- `α = 0.5` → 半透，前面的颜色和后面的颜色各混一半
- `α = 0.0` → 完全透明，**等于这个球不存在**（白占显存，一点贡献没有）

**渲染的合成公式**（alpha blending，从前往后累乘）：

```
C_pixel = Σ_i  α_i · T_i · c_i          T_i = Π_{j<i} (1 − α_j)
```

- `T_i` 叫**透射率**：走到第 i 个球时，"还剩多少光没被前面的球挡掉"
- 每经过一个球，`T` 就乘一次 `(1 − α_i)`。所以前面的球越不透明，后面的球越没机会露脸
- 最终 `T` 掉到 0 以下，后面的球就完全不参与计算了

**这就是 opacity 最重要的作用：它是渲染的"闸门"，也是稀疏化的天然开关。**
一个 α≈0 的球，梯度几乎为 0（它根本不影响画面），训练中会一直"躺在那儿吃显存"。

#### 代码里它长什么样：三个容易踩的点

**① 网络输出的不是 α，是"logit"，要过 sigmoid。**

```
网络 raw 输出 ──加 bias──→ SH 求值 ──→ sigmoid ──→ α ∈ (0,1)
```

- **1-a（MVP）**：`MVPRenderer` 里 `opacity[...,0] += opacity_bias`，之后 SH 求值时
  在 CUDA 核心里做 sigmoid（`sh_cuda/csrc/spherical_harmonics_kernel.cu:101-102`：
  `*opacity = 1.0f / (1.0f + expf(-sum))`）
- **1-b/1-c（FineSplat）**：加 bias → 预计算 `opacity_precompute` → 进
  `GaussianRenderer.render` 才 `opacity.sigmoid().squeeze(-1)`
  （`src/model/gaussians.py:73`）

所以**你永远看不到 α=0 或 α=1**，只有 (0,1) 开区间。想让球"死掉"只能靠训练把 logit 压到很负。

**② `opacity_degree: 0` 的含义：α 与视角无关。**

`opacity_dim = (opacity_degree + 1)²`。配 0 → 维度 1，只有一个 SH 直流分量：

```
α = sigmoid( pSH0 · c_0 )，  pSH0 = 0.2820947917738781
```

**只有 1 个系数 → 不管从哪个方向看，这个球的 α 都一样。** 如果用 `opacity_degree: 2`
（2Xplat 原版就是 2），维度变成 9，α 会随视线方向变化 —— 能表达"侧着看更透"这种效果，
但要多 8 个自由度、多 8 行输出，且容易过拟合。FineSplat 全线改 0，是**为了省参数也是为了让
α 稳定**（α 随视角闪变会让渲染结果抖动，对前馈预测是纯噪声）。

⚠️ 注意 **`opacity_degree` 和 `sh_degree` 是两个独立的 degree**：前者管不透明度，
后者管颜色。1-a 是 `sh_degree=0 / opacity_degree=0`，1-b/1-c 是 `sh_degree=1 / opacity_degree=0`。

**③ `opacity_bias` 是"开局让球有多实"的旋钮，不是普通偏置。**

因为 sigmoid 在 0 附近斜率最大，**bias 直接决定初始 α**：

```
z = pSH0 · (raw + bias)      raw 初始 ≈ 0（Linear bias=False，w ~ N(0,0.02)）
```

| 阶段 | `opacity_bias` | `z` | **初始 α** |
|---|---|---|---|
| 1-a（16 高斯/patch） | **−2.0** | −0.564 | **0.363** |
| 1-b / 1-c / Stage-2（4 高斯/patch） | **+4.0** | +1.128 | **0.756** |

**这一对数字必须连起来看，它解释了 1-b 为什么敢把高斯数砍到 1/4：**

| | 高斯数/patch | 单点 α | 同一点叠满的不透明度 `1−(1−α)^n` |
|---|---|---|---|
| 1-a | 16 | 0.363 | **99.93%** |
| 1-b | 4 | 0.756 | **99.64%** |

1-a 用"**很多个淡球**"堆出实心（16 个各 36%），1-b 用"**少量浓球**"顶替
（4 个各 76%）。两者叠满都能到 99%+，视觉上都够实心 —— **但 1-b 只用 1/4 的点**。
这是 1-b 的核心设计意图：**同样的覆盖，四分之一的成本**。

**再看 `scale_bias` 一起就完整了**：`−6.9 → −5.5137` 正好是 `+ln4`，
即**线性尺度放大 4 倍、投影面积放大 16 倍**。高斯数只减到 1/4，
所以 1-b 的覆盖其实是**超配**（面积 ×16 而点数 ÷4 → 净覆盖 ×4）。
配合 α 从 0.363 提到 0.756，1-b 的高斯是"又大又实"的。

⚠️ **这两个 bias 漏改的后果不对称**：
- 只改 `scale_bias` 不改 `opacity_bias` → 球变大但很淡，画面**发灰、有薄雾**
- 只改 `opacity_bias` 不改 `scale_bias` → 球很实但很小，画面**满是碎点、孔洞**
- 两个都漏 → 一开始就**全黑**（球太小太淡，渲染不出东西），loss 起步就很高

这也解释了为什么六份 yaml 里 `scale_bias` / `opacity_bias` 的 yaml 注释都写着
"must match inference.yaml" —— **训练和推理不一致会直接导致出图崩**。

#### opacity 正则：为什么 1-a/1-b 有、1-c 没有

MVP 和 2Xplat 的训练循环里各有一项 `opacity_loss`（权重 `×0.001`）：

```python
# MVP/model/mvp.py:503-509
rand_dirs = torch.randn_like(xyz, requires_grad=False)
opacity_random = spherical_harmonics_opacity(opacity_degree, rand_dirs, opacity).mean()
loss_metrics["opacity_loss"] = opacity_random * 0.001
loss_metrics["loss"] += loss_metrics["opacity_loss"]
```

**它在干什么**：在所有高斯上**随机采样视线方向**，求 α 的均值，期望它越小越好。
即"**别让球太实**" —— 这是一项**抑制不透明度膨胀**的正则。

**为什么需要它**：纯 photometric loss 有个退化解 —— **把少数几个球做得巨大又极实，
就足以覆盖整个画面**。这样 loss 也能降下去，但几何是假的（相当于拿几张大纸片糊住视角）。
正则项把这批"过实的球"往淡里拉，逼模型用**更多、更小的球**去覆盖，几何更细。

⚠️ **但 MVP 版和 2Xplat 版不是同一个量，不能横比**：

| 版本 | 代码 | 有没有 sigmoid |
|---|---|---|
| MVP | `spherical_harmonics_opacity(...)` | ❌ 无（sigmoid 在 CUDA kernel 里面做了） |
| 2Xplat | `_spherical_harmonics(...).sigmoid()` | ✅ 有（Python 侧补的） |

两边数值对不上，对比实验时不能直接拿这两个 loss 值比大小。

⚠️ **1-c（`stage1.yaml`）没有这项**，`train_finesplat.py` 的 loss 里也没有 ——
因为 1-c 的高斯是"1-b 训好的头 + DA3 换相机"，只需要适配，不需要重新约束稀疏性。
如果你从 1-a 的日志里习惯了 `opacity_loss` 这个数，切到 1-c 时它会**凭空消失**，别以为坏了。

#### 一句话记住

**opacity = 这个高斯"实不实"，0 是完全透明（等于不存在），1 是完全挡住后面。
它在代码里是 logit，要过 sigmoid 才是 α；`opacity_bias` 决定开局多实
（−2.0 → 36%，+4.0 → 76%），和高斯数 16→4 是一对配套改动。**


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
| `train_steps` | 120000 | 120000（**实跑 85000**） | 5000 | 20000 | 10000 | 50000 |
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
`[32,16,8,8]` vs `[4,2,1,1]`。配合 120K / 85K 步，1-a/1-b 的总样本量远大于 1-c。
且 `target_views [6,6,8,4]` 也比 1-c 的 `[6,6,6,1]` 大 —— 第三个桶多渲 2 个目标视角，
第四个桶多渲 3 个。
→ **1-c 只有 5K 步不是"训练不足"，是因为它只微调、且前置两个阶段已经把外观训透了。**

**①b 1-b 的 `train_steps: 120000` ≠ 要跑 120K**
yaml 里 1-b 和 1-a 都写 `train_steps: 120000`，但 1-b **官方发布点是 85K**
（`app_backbone_finetune.yaml:5`："The released Stage 1 was initialised from the
85k-step checkpoint of this run"）。120000 在这里的作用只有两个：cosine 的衰减视界、
以及 `checkpoint_every: 5000` 的保存节奏。
85K 处 cosine 因子 = `0.5*(1+cos(π*(85000-3000)/(120000-3000)))` ≈ **0.205**，
lr ≈ **4.1e-5**（满值的 1/5）—— 这是个"已基本收敛"的位置，不是半途而废。
⚠️ **不要为了跑 85K 而把 `train_steps` 改成 85000**：那会让 3000→85000 段的
lr 按 85K horizon 衰减（更陡），85K 之前的每一步 lr 都变了，权重也就和官方对不上了。
正确做法是保持 120K horizon + 在 85K 停机（本仓 `training.stop_steps: 85000`）。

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
