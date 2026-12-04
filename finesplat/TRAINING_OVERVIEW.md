# MVP / FineSplat 训练代码整体分析

> **本文是主线**。按「目标 → 入口 → 配置 → 网络 → 优化器 → 调度 → 损失 → 训练流程 → 推理」一条线走完，
> 不再按问题堆叠。逐条坑位详解见 [TRAINING_CODE_ANALYSIS.md](TRAINING_CODE_ANALYSIS.md)（细节附录）。
>
> **先看 §0.4**：MVP 原生三段（stage1/2/3）和本文的五段（1-a/1-b/1-c/Stage-2/e2e）是**两套编号**，
> 不是一一对应。搞错这一层，后面所有配置都会被读错。
>
> 代码基准（本机路径，均为公开仓 commit）：
> `C:/code/MVP` = `a2030d4` · `C:/code/2Xplat` = `40e7a22` · `C:/code/FineSplat` = `886513c`
>
> ⚠️ **`C:/code/MVP` 带本地补丁**（`mvp.py` / `train_stage3.py` / `training_utils.py` 三个 M 文件，
> 加一个新增的 `mvp_offset.py`）。本文凡引用这三处，都标明 `[官方]` 或 `[本仓补丁]`。
> 按官方 commit 核对时先看 `git diff`，不要以为读到的是原版。

---

## 0. 一页看懂：三个仓是什么关系

### 0.1 血缘

```
        MVP (Gynjn/MVP)                  2Xplat (HwasikJeong/2Xplat)
   像素对齐外观骨架 + 高斯光栅化        在 MVP 外观骨架上加 DA3 几何专家
            │                                      │
            │  <<外观骨干>>                         │  <<训练入口>>
            └──────────────►  FineSplat  ◄──────────┘
                           (FineSplat repo)
                      Stage-2 误差反馈精修 + e2e
```

**不是三个平行的实现，是一条链**：

| 仓 | 提供什么 | 不提供什么 |
|---|---|---|
| **MVP** | 外观骨干本体（三级 Transformer + 高斯头）、`LossComputer`、光栅化、**1-a/1-b 的训练入口** | 没有任何几何（相机）预测能力，全靠数据集给的 GT 位姿 |
| **2Xplat** | 几何专家（DA3-Giant 包装）、`TwoExpertModel`、相机 loss、**1-c 的训练入口** | 外观骨干是从 MVP 加载的，不是自己训 |
| **FineSplat** | Stage-2（`FineSplat` / PTv3 精修）、`train_finesplat.py`、推理与评测、**唯一带端到端推理配置的仓** | 自己的 `src/model/stage1.py` 是**推理用**（`Stage1Model`），训练阶段的 1-c 实际跑在 2Xplat |

一句话：**MVP 训外观，2Xplat 训几何，FineSplat 训精修并做推理与评测。**
三方共用同一套骨干超参，所以看起来像同一份代码的三个副本。

### 0.2 为什么是 5 段而不是 1 段

因为三件互相冲突的事不能同时学：

1. **像素 → 高斯的映射**（1-a）：从零开始，梯度最野，需要最稳的优化环境 → 给 GT 相机
2. **更省的高斯参数化**（1-b）：16 个/patch → 4 个/patch，是换参数化不是微调 → 也给 GT 相机
3. **相机从哪来**（1-c）：首次让网络自己估相机，此时外观不能再大改，否则互相破坏 → lr 降到 1/10
4. **残差精修**（Stage-2）：前三段已收敛，只学误差补偿 → Stage-1 冻结
5. **端到端（可选）**：Stage-2 训好后解冻全部一起微调 → 10K 步

分界线：**1-a/1-b 完全不跑 DA3**（外观纯学习），**1-c 起 DA3 进链路**。

### 0.3 三个「同名不同义」的陷阱（最容易读错）

| 名字 | 在一处的意思 | 在另一处的意思 |
|---|---|---|
| **`stage1 / stage2 / stage3`** | **网络内部的三个深度级**（`stage1_nlayer: 2` 等），特征分辨率 56²/28²/14² | **训练阶段 1-a / 1-b / 1-c**（`train_steps` 决定），完全无关 |
| **`stage1.yaml`** | FineSplat 里 `src/configs/DL3DV/train/stage1/stage1.yaml`，是**训练阶段 1-c 的配置** | 网络内部 stage1 没有任何 yaml |
| **`batch_size`** | 原生配置里的**标量**（`train_stage1.yaml: 8`） | 桶式配置里的**列表**（`[32,16,8,8]`），第 i 项对应第 i 个视角桶 |

第 3 条会直接导致跑不起来，见 §2.5。

### 0.4 MVP 原生三段 ↔ FineSplat 五段：到底怎么对应

**一句话结论：MVP 的三段（stage1 / stage2 / stage3）和 FineSplat 的 1-a / 1-b / 1-c 是两套独立的划分，不是一一对应的改名。FineSplat 复用了 MVP 的模型代码，但把训练配方从「3 段」重写成了「2 段 + 1 段几何」。**

最容易被误传成 `1-a=stage1`、`1-b=stage2`、`1-c=stage3`。这个对应**是错的**，有三个硬证据。

#### 证据一：官方配置自己把 1-a/1-b 叫作 "step 1 / step 2"，而不是 stage1/stage2

三份配置的头部注释是官方自己写的：

| 文件 | 官方原文（节选） |
|---|---|
| `app_backbone_pretrain.yaml:1-2` | `Appearance backbone, step 1: the original pixel-aligned MVP trained from scratch with view-independent opacity` |
| `app_backbone_finetune.yaml:1-2` | `Appearance backbone, step 2: fine-tune the step-1 model with the 4x4-patch head and SH degree 1` |
| `stage1/stage1.yaml:1-2` | `Stage 1: joint training of the geometry backbone (DA3) and the pretrained appearance backbone with the 2Xplat code base` |

也就是说，FineSplat 眼里的「Stage 1」= 1-a + 1-b + 1-c **三段合起来**；
而 MVP 眼里的 `stage1/stage2/stage3` 是它自己的三个训练阶段。**两个 "Stage 1" 的粒度差了一层。**

#### 证据二：按「做什么事」对齐，MVP 的中间那段在 FineSplat 里直接没有

| MVP 原生 | 做的事 | FineSplat 对应 | 对应关系 |
|---|---|---|---|
| **stage1**<br>`train_stage1.yaml` | 从零训像素对齐 MVP，`256×480`，`patch_size=8`，SH1，GT 相机 | **1-a**<br>`app_backbone_pretrain.yaml` | ✅ **角色相同**（从零、外观、无几何），但**配置是重写的**（见下表） |
| **stage2**<br>`train_stage2.yaml` | **升分辨率**续训，`256×480 → 544×960`，lr 降 10 倍，50K 步 | **无** | ❌ **被删掉**。FineSplat 全程锁定 `224×224`，没有升分辨率这一步 |
| **stage3**<br>`train_stage3.yaml` | 冻结前级、只训 stage3 的 8 层 + DPT + 高斯头，输入视图扩到 `[16,32,64,128]` | **无**（1-c 形似神不似） | ❌ `freeze_prev` 这个机制 FineSplat **一次都没开过**：1-a/1-b 显式写 `freeze_prev: false`，1-c 的配置连这个键都不存在 |
| — | — | **1-b**<br>`app_backbone_finetune.yaml` | ➕ **新增**：不升分辨率，改为换高斯参数化（16→4 个/patch）+ SH0→SH1 |
| — | — | **1-c**<br>`stage1/stage1.yaml` | ➕ **新增**：加 DA3 几何专家，**全模型一起训**（不是冻结前级） |

所以真实对应是：

```
MVP:        stage1 ──────► stage2 ──────► stage3
              │              (升分辨率)      (冻结前级+多视图)
              │                 ✗ 被删          ✗ 被删
              ▼
FineSplat:   1-a ─────────► 1-b ─────────► 1-c ─────► Stage-2 ──► e2e
           (从零,外观)   (换头+SH,不升分辨率)  (加DA3,全训)
```

**1-b 接了 MVP stage2 的「热启续训」壳子，但换了目的**：MVP stage2 续训是为了升分辨率，
FineSplat 1-b 续训是为了换高斯头。**这是最容易混的一处** —— 两者都叫「第二步、都热启前一段」。

#### 证据三：1-c 和 MVP stage3 是相反的

| | MVP stage3 | FineSplat 1-c |
|---|---|---|
| 冻结 | `freeze_prev: true`，冻结 tokenizer + stage1 + stage2 + 两个 merge/resize + register token，`no_grad` 前向 | **不冻结**，无任何 `freeze` 键 |
| 训什么 | 只训 stage3 的 8 层 + DPT + 高斯头 | 外观骨干 + DA3 **全部可训**（`create_optimizer` 收全模型） |
| 目的 | 让最后一层适应更多输入视图 | 让外观骨干适应「带误差的相机」这个新输入分布 |
| 分辨率 | 544×960 | 224×224 |
| 步数 | 50K | 5K |

**名字都带 "3"，做的事几乎相反。** 把 1-c 当 MVP stage3 理解，会得出「1-c 只训 DA3」的错误结论 ——
这正是 §3.5 开头那条澄清要防的东西。

#### 配置换算：同一套骨干，尺度被整体缩小

| 项 | MVP stage1 | MVP stage2/3 | FineSplat 1-a | FineSplat 1-b/1-c |
|---|---|---|---|---|
| 分辨率 | **256×480** | **544×960** | **224×224** | **224×224** |
| `patch_size` | **8** | **8** | **4** | **4** |
| `patch_factor`（只管 resize 对齐单位） | 4 | 2 | 2 | 2 |
| token 网格/视角 | `32×60 = 1920` | `68×120 = 8160` | `56×56 = 3136` | `56×56 = 3136` |
| 高斯/patch | `8² = 64` | `8² = 64` | `4² = 16` | **4**（2×2 子网格） |
| 高斯数/视角 | **122,880** | **522,240** | **50,176** | **12,544** |
| `group_size` | 4 | 4 | **2** | **2** |
| `sh_degree` | 1 | 1 | **0** | **1** |
| `opacity_degree` | **2** | **2** | **0** | **0** |
| batch | 标量 8 | 标量 2 / 桶 `[4,2,1,1]` | 桶 `[32,16,8,8]` | 桶 `[32,16,8,8]` |

三个反直觉点：

1. **像素少了，token 反而多了。** MVP stage1 是 `122,880` 像素 / `1920` token；
   FineSplat 是 `50,176` 像素 / `3136` token。因为 `patch_size` 从 8 砍到 4，
   单个 token 覆盖面积 ÷4，token 密度 ×4，抵消了分辨率的下降。
2. **`patch_factor` 不是 token 粒度。** 它只决定 resize 时按多少像素对齐
   （`MVP/dataset.py:65-71` 里 `patch_size * patch_factor` 只用于 `round()`）。
   token 粒度**永远等于 `patch_size`**。MVP stage1→stage2 `patch_factor` 从 4 降到 2，
   `patch_size` 始终是 8，所以粒度没变。别把它读成「4 个像素一个 token」。
3. **`opacity_degree` 从 2 降到 0。** MVP 原生是视角相关透明度（SH 二阶展开，9 个系数），
   FineSplat 全部改成视角无关（1 个系数）。这是**减少参数**的改动，配置注释写的是
   `view-independent opacity`。

#### 为什么 FineSplat 敢砍掉升分辨率段（推断，非官方说明）

配置和注释里没有写原因，以下是可从结果反推的：

- **下游全是 224。** `stage1/stage1.yaml`、`stage2/stage2.yaml`、`end_to_end.yaml`、
  所有 eval 配置都是 `resize_h: 224` + `resize_w: 224`。升到 544×960 再退回 224 是纯浪费。
- **产品目标是端侧。** 224² 是训练与推理的同一个分辨率，没有「训高分、推低分」的域差。
- **代价被 1-b/1-c 吸收。** MVP 靠 stage2 提分辨率来找高频细节；FineSplat 改由
  1-b 换 4 高斯/patch（更细的位置参数化）+ SH1（视角相关颜色）来补，1-c 再加 DA3 补几何。

⚠️ 这一段是推断，不要当官方设计动机引用。

#### 迁移时最容易踩的三个坑

1. **`train_stage` 这个键不是「第几段」，是 PRoPE 尺寸选择器。**
   `train_stage3.yaml:74` 写的是 `train_stage: 2`（不是 3），因为 stage2/stage3 共用 544×960。
   FineSplat 的 1-a/1-b 写 `train_stage: 1`；**1-c 走 2Xplat，整个仓 `grep train_stage` 零命中**，
   网格由 `config.data.resize_w/resize_h` 推导（`2Xplat/src/model/model.py:697-698, 806-816`）。
   这也是 1-c 能直接用 224×224 而不撞 PRoPE 断言的原因 —— 它压根不走 MVP 那段硬编码。
2. **MVP stage1→stage2 没有自动权重衔接。** `train_stage2.yaml` 的 `resume_ckpt` 是注释掉的，
   默认读同一个 `checkpoint_dir`；不手动填就会**从零开始**。
   FineSplat 1-b 反而写死了 `resume_ckpt: .../ckpt_0000000000120000.pt` + `reset_training_state: true`
   （`app_backbone_finetune.yaml:58-59`）—— **衔接是 FineSplat 显式补上的，不是 MVP 自带的**。
3. **`train.py` 与 `train_stage3.py` 吃两套 Dataset，键名不同。**
   `train.py` 走 `config.training.dataset_name`（`dataset.Dataset`，返回 `image/fxfycxcy/c2w`，`train.py:158-159` 按位置切片）；
   `train_stage3.py` 走 `data.dataset.Dataset`（返回 `input_image/target_image/...`，`train_stage3.py:159-168` 按显式键取）。
   两套不能互换，也不能把标量 batch 喂给后者、把桶式 batch 喂给前者（见 §2.5 断链 ①）。

---

## 1. 训练目标与整体策略

### 1.1 在解什么问题

**输入**：N 张同一场景的无位姿（或带位姿）RGB 图。
**输出**：一组 3D 高斯，能从任意新视角渲出正确的 RGB。

训练目标就是最小化「渲染图 vs 真值图」的差异。但**拆成 5 段是因为优化难度随训练进程剧烈变化**：

- 起点：网络输出完全随机，渲出来是噪声，梯度方向噪声极大
- 若这时同时要求它估相机：相机误差 → 射线图错 → 高斯位置错 → 反传到相机，闭环放大，极易崩
- 所以先**用 GT 相机把「图像→高斯→图像」这条通路训稳**，再**把相机换成预测值**，最后**补残差**

### 1.2 核心策略：分而治之 + 逐段热启

```
1-a  从零训练   → 拿到「16 高斯/补丁 + SH0」的外观骨干
      ↓ 热启 120K ckpt（reset 优化器状态）
1-b  换头部     → 4 高斯/补丁 + SH1，同分辨率同相机来源
      ↓ 热启 85K ckpt（发布衔接点）
1-c  引入 DA3   → 相机改为预测，外观适配新输入分布，lr 降 10 倍
      ↓ 热启（Stage-1 冻结）
Stage-2  加精修 → 误差图 → 点云反投影 → PTv3 → 残差
      ↓ 热启 Stage-2 权重（可选解冻全部）
e2e  联合微调
```

**每段只改一件事**，这样每段 loss 曲线都能独立判读，出问题能定位到唯一变量。

### 1.3 两仓分工：相同点与不同点

#### 相同的（共用设计哲学）

| 维度 | 两边一致的做法 |
|---|---|
| 骨干骨架 | 三级 Transformer，dim 256/512/1024，层数 2/4/8，`head_dim 64`，`inter_multi 4`，`qk_norm true`，`group_size 2` |
| 输入表示 | **12 通道** = 3 射线原点 + 3 射线方向 + 3 叉积 + 3 归一化 RGB |
| patch 化 | `patch_size 4`，224/4 = 56 → **3136 token + 4 register** |
| 注意力范围 | stage1 单视图 → stage2 组内（g=2）→ stage3 全局跨视图 |
| 交叉视图编码 | 都用 **PRoPE**（把相机当相对位置编码） |
| 出口 | 都是 DPTHead 三尺度融合 → gaussian_decoder |
| 优化器 | 都是 **AdamW**，`betas (0.9, 0.95)`，`weight_decay 0.05`，**1 维参数不加 wd** |
| 预热 + 余弦 | 主配置都是 `warmup → cosine` |
| 高斯激活 | `scale = (raw + scale_bias).clamp(max=scale_max)`；`opacity` 加 bias 后过 sigmoid |

#### 不同的（决定踩哪个坑）

| 维度 | MVP | FineSplat / 2Xplat |
|---|---|---|
| **相机来源** | 只有数据集给的 GT，**没有 DA3** | 1-c 起有 DA3-Giant；推理时三种模式可选 |
| **位置参数化** | 直接回归 `xyz`（3 通道） | `depth`(1, sigmoid×max_dist) + `image_offset`(2, tanh) |
| **raw_dim** | 14（1-a） | 23（1-b/1-c） |
| **高斯数/视角** | 50,176（16/patch） | 12,544（4/patch） |
| **相机 loss** | **没有**（`LossComputer` 签名就没有 cam_info） | trans 10 / rot 0.1 / intrinsics 0.5 |
| **dataloader** | 两套并存：`DistributedSampler`（标量 batch）+ 桶式 sampler（list batch） | 只有桶式 |
| **tf32** | 读 yaml `use_tf32` | **2Xplat 硬编码 False**；FineSplat 硬编码 True |
| **梯度裁剪** | 没有 | 2Xplat `grad_clip_norm 1.0`；FineSplat `clip_grad_norm_` |
| **EMA** | 有（decay 0.999，每步更新） | 2Xplat 有；FineSplat 只在 e2e 默认开且仅 rank0 |
| **权重保存** | 每 5K 存完整（model+ema+opt+sched+步数） | 1-c 每 1K；Stage-2 每 1K 只存 Stage-2 权重 |

### 1.4 五段训练目标对照

| 段 | 优化目标 | 本质一句话 |
|---|---|---|
| 1-a | `1.0×L2 + 0.2×Perceptual` | **学会渲染**（相机给定） |
| 1-b | 同上，但高斯参数化更省 | **学会少用点渲同一画面** |
| 1-c | 上式 + `10×trans + 0.1×rot + 0.5×intr` | **学会估相机 + 适配它的误差** |
| Stage-2 | `MSE + 0.2×Perc` 多 pass 平均 | **学会补残差**（Stage-1 冻结） |
| e2e | 同上 + Stage-1 自身输出也监督 | **联合微调** |

---

## 2. 训练入口与代码结构

### 2.1 五段入口矩阵

| 段 | 配置文件 | 入口脚本 | 所在仓 | 模型类 | 能否直接跑 |
|---|---|---|---|---|---|
| **1-a** | FineSplat `stage1/app_backbone_pretrain.yaml` | `train_stage3.py` | **MVP** | `model.mvp.MVPModel` | ✅ 需先打网格补丁 |
| **1-b** | FineSplat `stage1/app_backbone_finetune.yaml` | `train_stage3.py` | **MVP** | `model.mvp_offset.MVPModel` | ❌ **官方仓没这个文件** |
| **1-c** | FineSplat `stage1/stage1.yaml` | `src/commands/train.py` | **2Xplat** | `src.model.model.TwoExpertModel` | ⚠️ 见 §2.5 |
| **Stage-2** | FineSplat `stage2/stage2.yaml` | `src/commands/train_finesplat.py` | **FineSplat** | `FineSplat(ptv3)` | ✅ |
| **e2e** | FineSplat `finesplat/end_to_end.yaml` | 同上 | **FineSplat** | `FineSplat(ptv3, e2e=true)` | ✅ 显存重 |

启动命令（**注意 1-a/1-b 的 yaml 注释写错了入口，见 §2.5**）：

```bash
# 1-a / 1-b
cd /path/to/MVP
torchrun --nproc_per_node 8 train_stage3.py --config <yaml>

# 1-c
cd /path/to/2Xplat
torchrun --nproc_per_node 8 -m src.commands.train --config <FineSplat 的 stage1/stage1.yaml>

# Stage-2 / e2e
cd /path/to/FineSplat
torchrun --nproc_per_node 4 -m src.commands.train_finesplat --config src/configs/DL3DV/train/stage2/stage2.yaml
torchrun --nproc_per_node 8 -m src.commands.train_finesplat --config src/configs/DL3DV/train/finesplat/end_to_end.yaml
```

### 2.2 MVP 仓结构

```
MVP/
├── train.py            241 行  原生入口A：DistributedSampler + 标量 batch（服务 train_stage1/2.yaml）
├── train_stage3.py     253 行  原生入口B：桶式 sampler + list batch（1-a/1-b 实际走这个）
├── train_single.py     195 行  单卡调试版（无 DDP）
├── inference.py         74 行  推理
├── setup.py                     init_config / init_distributed / init_wandb_and_backup
├── training_utils.py            create_optimizer / create_lr_scheduler / auto_resume_job
├── data/
│   ├── __init__.py              get_train_data_loader（桶式）
│   ├── base_dataset.py          make_sampler / __getitem__（含 10 次重试）
│   └── dataset.py               Dataset + InferenceDataset
├── model/
│   ├── mvp.py                   1-a 模型（xyz 参数化，16/patch）
│   ├── mvp_offset.py            ⚠️ 本仓重建，官方 a2030d4 无此文件
│   ├── loss.py                  LossComputer（无相机项）
│   ├── dpt_head.py              DPTHead 三尺度融合
│   ├── transformer.py           TransformerBlock + SelfAttention
│   ├── prope_custom.py          PRoPE 实现
│   └── camera_utils.py          compute_plucmap / compute_rays
├── sh_cuda/                     SH 求值 CUDA 扩展（opacity 的 sigmoid 在这里）
└── configs/
    ├── train_stage1.yaml        patch8 / 270p / 标量 batch 8 / 100K 步（原生）
    ├── train_stage2.yaml        patch8 / 544p / 标量 batch 2 / 50K 步（原生）
    ├── train_stage3.yaml        list [4,2,1,1] / 544p / 50K（原生，名字骗人）
    └── inference.yaml
```

### 2.3 FineSplat 仓结构

```
FineSplat/
├── src/commands/
│   ├── train_finesplat.py   519 行  Stage-2 / e2e 训练（手工拼 loss、多 pass 平均）
│   ├── inference_finesplat.py      推理 + 评测（唯一带 EPA 的推理入口）
│   └── eval_prune.py               高斯剪枝评测
├── src/model/
│   ├── stage1.py           1184 行  Stage1Model = GeometryBackbone + AppearanceBackbone
│   ├── stage2.py                    FineSplat（PTv3）/ ErrorMapEncoder / ErrorLifter
│   ├── gaussians.py         197 行  GaussianRenderer（光栅化封装）
│   ├── loss.py                      LossComputer（含相机项）+ PerceptualLoss
│   └── sh_eval.py                   SH 基函数
├── src/datasets/
│   ├── __init__.py            84 行  get_train_data_loader（桶式）
│   ├── base_dataset.py       150 行  四张等长表 + 10 次重试
│   ├── batched_sampler.py    137 行  DynamicBatchedMultiFeatureRandomSampler
│   └── dynamic_dataset.py    162 行  DynamicInputDataset + 帧窗口表
├── src/utils/                       init_utils / training_utils / dataset_utils / checkpoints
└── src/configs/DL3DV/
    ├── train/stage1/{app_backbone_pretrain,app_backbone_finetune,stage1}.yaml
    ├── train/stage2/stage2.yaml
    ├── train/finesplat/end_to_end.yaml
    └── eval/{6v,12v,24v}/{posed,unposed}.yaml
```

### 2.4 2Xplat 仓结构

```
2Xplat/
├── src/commands/train.py      273 行  1-c 训练入口（模块化：training_loop / forward_step / backward_step）
├── src/commands/inference.py         推理
├── src/model/model.py        1254 行  TwoExpertModel = GeometryExpert + AppearanceExpert
├── src/model/loss.py                  LossComputer（带相机项，与 MVP 版差一次 sigmoid）
├── src/model/depth_anything/          DA3 包装（da3-giant / da3-large）
├── src/datasets/                      与 FineSplat 高度同构
└── src/configs/
    ├── train_update_dynamic.yaml      2Xplat 自己的配置（5000 步 / lr 2e-5）
    └── inference.yaml
```

### 2.5 ⚠️ 官方入口的三个断链

这三处不处理，直接按 yaml 注释的命令跑必失败。

#### 断链 ① `train.py` 吃不了桶式 batch

`app_backbone_pretrain.yaml:65` 写 `batch_size_per_gpu: [32, 16, 8, 8]`（list），
而 `MVP/train.py:80` 原样塞进 `DataLoader(batch_size=batch_size_per_gpu, ...)`
→ torch 报 `batch_size should be a positive integer`。

**正确做法**：用 `train_stage3.py:70-76` 的 `get_train_data_loader()`，
它内部走 `batch_sampler=dataset.make_sampler(...)`（`MVP/data/__init__.py:47-54`）。

但两份 yaml 的注释都写着
```
# Run from the MVP repository:
#   torchrun --nproc_per_node <num_gpus> train.py --config <this file>
```
（`app_backbone_pretrain.yaml:3-4`、`app_backbone_finetune.yaml:3-4`）—— **注释是错的**，抄了就撞。
这是官方文档与配置脱节，不是配置写错。

> 反过来要澄清：原生 `train_stage1.yaml`（标量 8）和 `train_stage2.yaml`（标量 2）**确实**走 `train.py`，
> 它们是能跑的活代码，不是死代码。

#### 断链 ② 1-b 的模型类不存在

`app_backbone_finetune.yaml:8` 写 `class_name: model.mvp_offset.MVPModel`，
但公开 MVP 仓 `a2030d4` **没有 `model/mvp_offset.py`**。

本仓 `C:/code/MVP/model/mvp_offset.py` 是**自己重建的**。文件头 1-17 行写明了逐行出处：

| 内容 | 出处 |
|---|---|
| 头部行布局 `[depth 1 \| image_offset 2 \| feature C \| scale 3 \| rotation 4 \| opacity O]`、`gaussians_per_patch=4` | `FineSplat/src/model/stage1.py:806-813`（`_build_appearance_modules` 里的 decoder 定义）|
| offset → 光线参数化（tanh 压 ±0.5 cell、子格中心投影、深度 sigmoid×max_dist） | 同文件 `505-545`、`604-656` |
| 1-a → 1-b 头部权重转换（2×2 mean-pool、xyz→depth+零 offset、SH0→SH1 零填充） | 同文件 `1094-1162` |

⚠️ 含义：1-b **不是「跑官方代码」，是「跑按公开源码重建的等价实现」**。
等价性要靠 §3.3 的头部形状与 §7 的 loss 双重核对，不能假定等价。

#### 断链 ③ 1-a 的 PRoPE 网格与分辨率冲突

`MVP/model/mvp.py` 官方原版在 `train_stage == 1` 分支**硬编码**
`patches_x=30, patches_y=16, image_width=480, image_height=256`
（对应 `resize_h=270`、`patch_size=8` 的原生 `train_stage1.yaml`）。

但 FineSplat 的 1-a/1-b 是 `resize_h=224` + `patch_size=4` → 应该是 `56/2=28` × `28/2=14`。
直接跑会触发 `assert seqlen == cameras*patches_x*patches_y + reg`（1576 vs 968）。

**本仓补丁**（`[本仓补丁]`，`mvp.py:218-240` 的 diff）改成按配置推导：

```python
_resize_w = config.data.get("resize_w", config.data.resize_h)
# attention2（stage2 级）
patches_x = _resize_w // (config.model.patch_size * 2)
patches_y = config.data.resize_h // (config.model.patch_size * 2)
# attention3（stage3 级）
patches_x = _resize_w // (config.model.patch_size * 4)
patches_y = config.data.resize_h // (config.model.patch_size * 4)
```

`resize_w` 在 1-a/1-b 的 yaml 里**不存在**（只有 `resize_h`），所以回退 —— 因为那两份
`square_crop: true` 且 `res_dict` 全是 `[224,224]`，宽高必然相等。
`resize_w` 只有 1-c 的 `stage1.yaml` 带（`resize_h: 224` + `resize_w: 224`）。

---

## 3. 每个子阶段的训练配置

> 本节只讲 FineSplat 五段。**MVP 原生三段（stage1/2/3）的配置与对应关系见 §0.4**，
> 两者编号不同、分辨率不同，不要混查。

### 3.1 主表

| 项 | **1-a** | **1-b** | **1-c** | **Stage-2** | **e2e** |
|---|---|---|---|---|---|
| 配置文件 | `stage1/app_backbone_pretrain.yaml` | `stage1/app_backbone_finetune.yaml` | `stage1/stage1.yaml` | `stage2/stage2.yaml` | `finesplat/end_to_end.yaml` |
| 入口 | MVP `train_stage3.py` | 同左 | 2Xplat `train.py` | `train_finesplat.py` | 同左 |
| 模型类 | `model.mvp.MVPModel` | `model.mvp_offset.MVPModel`⚠️ | `TwoExpertModel` | `FineSplat(ptv3)` | `FineSplat(ptv3,e2e)` |
| **分辨率** | **224×224** | **224×224** | **224×224** | **224×224** | **224×224** |
| **输入视图桶** | **[6,12,24,32]** | **[6,12,24,32]** | **[6,12,24,32]** | **[6,12,24,32]** | **[6,12,24,32]** |
| **target 视图** | **[6,6,8,4]** | **[6,6,8,4]** | **[6,6,6,1]** | **[6,6,6,1]** | **[6,6,6,1]** |
| **每卡 batch** | **[32,16,8,8]** | **[32,16,8,8]** | **[4,2,1,1]** | **[4,2,1,1]** | **[4,2,1,1]** |
| **步数** | **120K** | **120K**（发布用 **85K**） | **5K** | **20K** | **10K** |
| **lr** | **2e-4** | **2e-4** | **2e-5** | **1e-4** | **2e-5** |
| warmup | **3000** | **3000** | **0** | **200** | **200** |
| 调度 | cosine | cosine | cosine | **wsd** | cosine |
| wd / betas | 0.05 / (0.9,0.95) | 同左 | 同左 | 同左 | 同左 |
| grad clip | — | — | **1.0** | **1.0** | **1.0** |
| grad accum | 1 | 1 | 1 | 1 | 1 |
| 存 ckpt | 每 **5K** | 每 **5K** | 每 **1K** | 每 **1K** | 每 **1K** |
| **DA3** | ❌ 无 | ❌ 无 | ✅ Giant | ✅（冻结的 Stage-1 内） | ✅ 解冻 |
| **初始化** | 从零（无 `resume_ckpt`） | 1-a 的 **120K** ckpt + `reset_training_state: true` | 1-b 的 85K 外观 + DA3 预训练 | 官方 `stage1_224res.pt` | Stage-2 权重 + 解冻 |

### 3.2 三处容易读错的配置细节

**① 1-b 的 `train_steps: 120000` 不是要跑的步数。**
`app_backbone_finetune.yaml:5` 原话：
```
# The released Stage 1 was initialised from the 85k-step checkpoint of this run.
```
`120000` 只是 **cosine 衰减的视界**。85K 处：
`0.5*(1+cos(π*(85000-3000)/(120000-3000))) = 0.205` → lr ≈ `2e-4 × 0.205 = 4.1e-5`。
即「跑到七成、lr 已降到 1/5」时停。

⚠️ **不能把 `train_steps` 改成 85000 来提前停** —— 那样 3000→85000 段的 lr 会按 85K 视界衰减（更陡），
85K 之前每一步的 lr 都变了，权重与官方对不上。正确做法是保持 120K horizon + 在 85K 停机。

**② 1-b 的 `resume_ckpt` 指向 `ckpt_0000000000120000.pt`，即 1-a 的 120K，不是 85K。**
所以链是：1-a 跑满 120K → 1-b 从这里热启 → 1-b 跑到 85K 就发布。两处 85K 和 120K 不要混。

**③ 1-a/1-b 的 `target_views: [6,6,8,4]` 与 1-c 的 `[6,6,6,1]` 不同。**
第 4 桶（32 视角）1-a/1-b 渲 4 张 target，1-c 只渲 1 张。原因：1-c 每张 target 都要过 DA3 + 光栅化，
32 视角下 target 多了显存撑不住。这不是打字错误。

### 3.3 高斯头：1-b 的分水岭

| 项 | 1-a | 1-b / 1-c |
|---|---|---|
| `gaussians_per_patch` | 16（`patch_size**2` 硬算） | **4**（2×2 子网格） |
| `gaussian_side` / `gaussian_stride` | 4 / 1 px | **2 / 2 px** |
| 每视角高斯数 | `56×56×16 = 50,176` | `56×56×4 = 12,544` |
| 位置参数化 | `xyz` 直接回归（3 通道） | `depth`(1) + `image_offset`(2) |
| `raw_dim` | `3+3+3+4+1 = 14` | `1+2+12+3+4+1 = 23` |
| `sh_degree` | **0** → `color_dim=3` | **1** → `color_dim=12` |
| `color_dim = 3(sh+1)²` | `3×1=3` | `3×4=12` |
| 每视角行数 | `50,176 × 14 = 702,464` | `12,544 × 23 = 288,512` |
| `scale_bias` | **−6.9** | **−5.5137**（= −6.9 + ln4） |
| `opacity_bias` | **−2.0** → 初始 α **36.3%** | **+4.0** → 初始 α **75.6%** |
| `opacity_degree` | 0（视角无关） | 0（视角无关） |

**为什么 `scale_bias` 正好是 `−6.9 + ln4`**：高斯数从 16 降到 4，为保持覆盖，
单点线性尺度要 ×√4 = 2 —— 但实际配置是 ×4（`exp(−5.5137)/exp(−6.9) = 4.0`），
投影面积 ×16，而点数只 ÷4 → **净覆盖 ×4，是超配**。
配合 `opacity_bias` 从 −2.0 提到 +4.0（初始 α 36%→76%），构成
「1-a 用很多淡球堆实心」→「1-b 用少量浓球顶替」。

⚠️ **两个 bias 漏改的后果不对称**：

| 只改 scale | 只改 opacity | 都不改 |
|---|---|---|
| 球大而淡，画面**发灰薄雾** | 球小而实，画面**碎点孔洞** | 一开始就**全黑**，loss 起步极高 |

这就是 yaml 里那句 `# must match inference.yaml` 在防的东西。

### 3.4 耗时（实测，不是估算）

来自 8 卡 H100 短跑与正式 1-a 长跑：

| 段 | 步数 | 8 卡 s/step | 墙钟 | 依据 |
|---|---|---|---|---|
| **1-a** | 120K | **2.39** | **~79.7h（~3.3d）** | 单卡中位 2.0s，DDP 开销 ~20% |
| **1-b** | 85K（发布衔接） | **2.33** | **~55h（~2.3d）** | 保持 120K cosine horizon |
| 1-b | +35K（满额至 120K） | 2.33 | ~22.7h | 不在最终权重路径 |
| **1-c** | 5K | **5.23** | **~7.3h（~0.3d）** | 单卡 4.24s；DA3 让每步贵一倍多 |
| **Stage-2** | 20K（4 卡） | **1.09** | **~6.1h** | 两桶实测 1.09s/step；20K×1.09s÷3600 = 6.06h |
| **全链·发布衔接 210K** | | | **~142h（~5.9d）** | 120+85+5，纯训练墙钟 |
| **全链·满额 245K** | | | **~165h（~6.9d）** | 120+120+5 |

加评测/保存/重启 5~10% → **210K 全链 ≈ 150~157h（~6.2~6.5 节点日）**。

⚠️ 三个口径陷阱：
- **210K/245K 是三段加总，不是 1-c 的步数**（1-c 官方只有 5K）。早期拿 1-c 的 5.23s/step 乘全链步数，墙钟虚高约 3 倍。
- **1-c 的 5.23s/step 是单卡 4.24s × DDP 系数**，不是「DA3 让训练变慢 2 倍」这么简单 —— 它的 batch 也更小（`[4,2,1,1]`）。
- **短跑的 s/step 不能当正式预算**：随机初始化 + 热身段的数字偏乐观。

### 3.5 冻结与否：逐段矩阵

| 模块 | 1-a | 1-b | 1-c | Stage-2 | e2e |
|---|---|---|---|---|---|
| 外观骨干（三级 Transformer + DPT） | 全训 | 全训（热启） | 全训（lr 2e-5） | **冻结**（`requires_grad_(False)` + `.eval()`） | **解冻** |
| 高斯头 `gaussian_decoder` | 全训 | 全训（形状变了） | 全训 | — | 解冻 |
| DA3 `pose_regressor` | ❌ 不存在 | ❌ 不存在 | **全训**（无 `no_grad`） | 冻结（随 Stage-1） | 解冻 |
| Stage-2 PTv3 / ErrorLifter | — | — | — | 全训 | 全训 |
| 损失模块（VGG/LPIPS） | 冻结 | 冻结 | 冻结 | 冻结 | 冻结 |

**关键澄清（常被误读）**：1-c **不是只训 DA3**。

- `stage1/stage1.yaml` 里**没有任何 `freeze` 键**
- `2Xplat/src/commands/train.py:237` 的 `create_optimizer(model, ...)` 收的是整个 model 全部 `requires_grad=True` 的参数
- `model.mvp_weights_path` 只是**初始化**外观骨干（`2Xplat/src/commands/train.py:39` 的 `model.load_ckpt(...)`），**不是冻结**

所以 1-c 同时在动两样：DA3 学「只有 6~32 张图怎么估可用相机」，外观骨干适配「带误差的相机」这个新输入分布。
这正好解释了为什么 1-c 是 5K 步而不是更少，以及为什么 lr 要降到 2e-5 + `grad_clip_norm: 1.0`。

---

## 4. 网络结构

### 4.1 整体：两个专家 + 一个融合出口

```
输入 N 张 RGB
   │
   ├─▶ [几何专家] DA3-Giant ──▶ 每视角 c2w + fxfycxcy（+ 归一化到场景尺度）
   │
   └─▶ [构造 12 通道射线图] = 3 ray_o + 3 ray_d + 3 (o×d) + 3 RGB(归一化到 [-1,1])
          │
          ▼
   [外观专家] 三级 Transformer
     patch_embed 4×4 → 56×56 = 3136 token + 4 register
     stage1 ×2   单视图       dim 256   ← 存 s1 副本
     merge_block1 dwConv2d(2,2)  → 28×28  dim 512
     stage2 ×4   组内(g=2) + PRoPE       ← 存 s2 副本
     merge_block2 dwConv2d(2,2)  → 14×14  dim 1024
     stage3 ×8   全局跨视图 + PRoPE      ← 存 s3 副本
          │
          ▼
   DPTHead 三尺度融合（14²/28²/14² → 上采样回 56²）
          │
          ▼
   gaussian_decoder  Linear → 每 patch 224 行(1-a) / 92 行(1-b,1-c)
          │
          ▼
   解 raw → 高斯 → gsplat 光栅化 → 渲 target 视角
```

### 4.2 三级 token 网格：不是图像金字塔

**这是最容易被误读的一点。** 输入**只有一种分辨率** 224×224，不存在多尺度图像输入。

所谓「三级」只发生在**特征网格**上，靠**三次单向降采样**：

| 级 | 层数 | 宽度 | 网格 | 注意力 | 怎么来的 |
|---|---|---|---|---|---|
| stage1 | **2** | **256** | **56×56**（+4 reg） | 单视图 | `patch_embed` 4×4 无重叠 |
| stage2 | **4** | **512** | **28×28** | 组内 `group_size=2` | `merge_block1` = dwConv2d(k2,s2) |
| stage3 | **8** | **1024** | **14×14** | **全局跨视图** | `merge_block2` = dwConv2d(k2,s2) |

**三次降采样 = patch 4×4 + 两次 dwConv2d(2×2)，全部单向，不回头。**

stage1 的 56² 是靠「在 merge 之前把 `i_tokens1_prev` 存下来」保住的，**不是上采样还原的**。
三份副本（s1/s2/s3）就是 DPT 多尺度融合的输入。

「金字塔」这个词只该用在**最后的 DPTHead**：它把 14²/28²/56² 三个尺度自粗向细融合、
逐级 bilinear 上采样回 56²（`MVP/model/dpt_head.py:130-136`，`refinenet3→2→1` 逐级融合）。这是 DPT 的标准做法，
跟「输入多尺度图像」是两回事。

### 4.3 每步张量形状（按 1-c，4 高斯/补丁）

```
0  拼 12 通道射线图      [B,V,3,224,224]×4 → [B,V,12,224,224]
1  patch_embed+register  → [B·V, 3136+4, 256]
2  stage1 ×2 单视图       不变，存 s1 副本
3  merge_block1          → [B·g, V_g·784, 512]
4  stage2 ×4 单/跨交替    存 s2 副本
5  merge_block2          → [B, V·196, 1024]，取消分组
6  stage3 ×8 全局跨视图    ← O(V²) 唯一来源
7  DPTHead 三尺度融合      56²/28²/14² → 上采样回 56²
8  gaussian_decoder      → [B, V·3136, 92]（1-a 是 224）
9  解 raw → 高斯 → 渲染    12,544 高斯/视角
```

**第 6 步是唯一的显存悬崖**：前 5 步都是单视图或组内（g=2），只有 stage3 把全部 V 个视角
拼成 `196V` 一条序列 —— `batch × (196V)²` 就是 OOM 的来源。

### 4.4 12 通道输入的构成

```python
# MVP/model/mvp.py:357-370 / FineSplat/src/model/stage1.py:897-912
ray_o, ray_d = compute_plucmap(i_fxfycxcy, i_c2w, h, w)   # 各 3 通道
o_cross_d    = torch.cross(ray_o, ray_d, dim=2)            # 3 通道
rgb_norm     = image * 2.0 - 1.0                           # 3 通道，[-1,1]
raymap       = torch.concat([ray_o, ray_d, o_cross_d, rgb_norm], dim=2)  # 12 通道
```

**为什么要把射线和 RGB 拼在一起喂进去**：让网络从第一个 patch 就知道「我这一块像素对应哪条射线」，
而不是先提特征再补相机信息。这是像素对齐（pixel-aligned）的核心 —— 网络输出的高斯天然落在自己的 patch 里。

### 4.5 PRoPE：把相机当相对位置编码

普通注意力只在 token 位置上有编码，PRoPE（Projective Positional Encoding）额外把
**相机的投影矩阵**融进 Q/K：

```python
# 三级都用 PRoPE，但网格尺寸不同
attention2: patches_x = W // (patch_size*2)   # 28
attention3: patches_x = W // (patch_size*4)   # 14
```

⚠️ 这正是 §2.5 断链 ③ 的根源：官方 MVP 把 `30×16 / 480×256` **硬编码**了。

**为什么 stage1 没有 PRoPE**：stage1 是纯单视图自注意力，不需要跨视角相对位置；
PRoPE 从 stage2（组内跨视图）才开始用。

### 4.6 Stage-2 网络（可选精修）

```
Stage-1 输出 gaussians + cameras
   │
   ├─▶ 渲 target → 与 GT 比 → 误差图（RGB diff + 特征 diff）
   │        │
   │        ▼ ErrorMapEncoder（ResNet18 backbone，stride 4）
   │     每视角误差特征图
   │        │
   │        ▼ ErrorLifter（用相机把 2D 误差反投影到 3D 点）
   │     点云 + 每点误差特征
   │        │
   │        ▼ PTv3（Point Transformer V3，窗口注意力）
   │     点级残差 Δ
   │        │
   │        ▼ 加回 Stage-1 高斯
   └─▶ 重新渲 target → 输出
```

`self.model.requires_grad_(False)` + `self.model.eval()`（`src/model/stage2.py:560-562`）——
**Stage-2 默认冻结 Stage-1**，只训精修分支。`e2e=true` 时跳过这两行。

### 4.7 三仓网络实现差异

| 部件 | MVP (`model/mvp.py`) | 2Xplat (`src/model/model.py`) | FineSplat (`src/model/stage1.py`) |
|---|---|---|---|
| 顶层类 | `MVPModel`（单体，1713 行） | `TwoExpertModel` + 两个 Expert 类（1254 行） | `Stage1Model` + 两个 Backbone 类（1184 行） |
| 几何 | **无** | `GeometryExpert` | `GeometryBackbone` |
| 外观 | 内嵌在 `forward` | `AppearanceExpert` | `AppearanceBackbone` |
| token 化 | `_create_tokenizer` | `_stage1_tokenize_and_encode` | 同左 |
| 高斯出口 | `gaussian_decoder`（`patch_size**2` 硬算） | `_decode_gaussians` | `decode_from_tokens` |
| 位置解码 | `xyz` 直出 | `_compute_offset_rays` + `gaussians_from_raw` | 同左 |
| 训练/推理分叉 | `self.inference_mode` | 同左 | 同左 + `train()` 覆写以保持 loss 模块 eval |

**结构演进方向很明确**：MVP 是单体 → 2Xplat 拆成两个专家 → FineSplat 进一步拆成
「骨架类 + Backbone 包装类」。拆的理由是**训练/推理要复用同一套模块但走不同分支**，
所以把「跑什么」和「怎么组合」分离。

---

## 5. 优化器

### 5.1 三仓完全一致的设计

```python
# MVP/training_utils.py:31-70 · 2Xplat/src/utils/training_utils.py · FineSplat/src/utils/training_utils.py
decay_params, nodecay_params = [], []
for name, param in optimized_param_dict.items():
    if param.dim() == 1 or getattr(param, '_no_weight_decay', False):
        nodecay_params.append(param)      # bias / LayerNorm weight&bias → wd = 0
    else:
        decay_params.append(param)        # 权重矩阵 → wd = 0.05
optim_groups = [
    {'params': decay_params,   'weight_decay': weight_decay},
    {'params': nodecay_params, 'weight_decay': 0.0},
]
optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=betas)
```

| 项 | 值 | 说明 |
|---|---|---|
| 优化器 | **AdamW**（非 fused） | `MVP/training_utils.py:49` 注释掉了 `fused=True` |
| `betas` | **(0.9, 0.95)** | β2 比默认 0.999 小，响应更快 |
| `weight_decay` | **0.05**，**但 1 维参数为 0** | 见下 |
| `eps` | 默认 `1e-8` | 三仓都未改 |
| 参数分组 | **2 组** | decay / nodecay |

### 5.2 ⚠️ 「1 维参数不加 weight decay」的实际影响范围

`param.dim() == 1` 会命中：

- 所有 **bias**
- **LayerNorm 的 weight 和 bias**（它们都是 1 维）
- `register_token_init`（形状 `[1,1,4,dim]`，是 4 维，**不在**此列）
- 任何 `_no_weight_decay` 标记的参数

**所以别以为 yaml 写 `weight_decay: 0.05` 就是全局 0.05** —— 只有 2 维及以上的权重矩阵吃 wd。
这一条在大模型微调里是标准做法，但**不是所有框架都这么干**，迁移时容易搞错。

### 5.3 各段优化器状态差异

| 段 | 参数范围 | 特殊处理 |
|---|---|---|
| 1-a | 全模型 | — |
| 1-b | 全模型（热启 + `reset_training_state: true`） | 优化器动量**清零**，从零开始累积 |
| 1-c | 全模型（含 DA3） | `grad_clip_norm: 1.0` |
| Stage-2 | **只有 Stage-2 分支**（`core.named_parameters()` 里不以 `model.` 开头的） | `train.stage2_lr` 可给精修分支单独峰值 lr |
| e2e | 全模型 | `find_unused_parameters=True`（DA3 有 loss 到不了的 head） |

**Stage-2 的 lr 分组细节**（`train_finesplat.py:274-288`）：

```python
ref_ids = {id(p) for n, p in core.named_parameters() if not n.startswith("model.")}
for g in opt.param_groups:
    for is_ref in (False, True):
        ps = [p for p in g["params"] if (id(p) in ref_ids) == is_ref]
        if ps:
            groups.append({"params": ps, "weight_decay": g["weight_decay"],
                           "peak_lr": stage2_lr if is_ref else config.train.lr})
```

即：**在原有的 wd 分组之上，再按「是不是 Stage-2 参数」切一次**，形成最多 4 组。
`peak_lr` 是自定义键，实际 lr 在训练循环里逐组写入（见 §6.2）。

---

## 6. 学习率调度

### 6.1 两套流派

| 仓 | 实现 | 位置 |
|---|---|---|
| **MVP / 2Xplat** | HuggingFace 三选一（`linear` / `cosine` / `constant`） | `training_utils.py:72-81` |
| **FineSplat** | 手写 `lr_at()`，支持 `constant` / `cosine` / `wsd` | `train_finesplat.py:195-212` |

### 6.2 MVP / 2Xplat：HF 调度器

```python
# MVP/training_utils.py:72-81
if scheduler_type == 'linear':
    scheduler = get_linear_schedule_with_warmup(opt, warmup, param_update_steps)
elif scheduler_type == 'cosine':
    scheduler = get_cosine_schedule_with_warmup(opt, warmup, param_update_steps)
elif scheduler_type == 'constant':
    scheduler = get_constant_schedule_with_warmup(opt, warmup)
```

- **warmup 是绝对步数**（不传比例）
- **`step` 按 param update 计**，不是 forward step：`lr_scheduler.step()` 在 `optimizer.step()` 之后才调
  （`train_stage3.py:199`）。grad_accum > 1 时两者分离，但六份 yaml 全是 1，所以现在等价。
- 默认 `cosine`（`config.training.get("scheduler_type", "cosine")`）

### 6.3 FineSplat：手写 `lr_at`

```python
# train_finesplat.py:195-212
def lr_at(step, base_lr, warmup, total, schedule="constant", decay_ratio=0.2):
    warmup = warmup * total if 0 < warmup < 1 else warmup   # ★ 双单位
    if warmup > 0 and step < warmup:
        return base_lr * min(1.0, (step + 1) / warmup)     # 线性预热
    if schedule == "constant":
        return base_lr
    if schedule == "wsd":
        decay_steps = max(1.0, decay_ratio * total)
        decay_start = total - decay_steps
        if step < decay_start:
            return base_lr                              # 平台段
        progress = (step - decay_start) / decay_steps   # 尾部余弦
    else:
        progress = (step - warmup) / max(1, total - warmup)
    return base_lr * 0.5 * (1 + torch.cos(progress * π))
```

**⚠️ warmup 有两种单位**：`warmup < 1` 视为**比例**（乘 `total`），否则视为**绝对步数**。
两份 yaml 都写 `200`，所以是绝对步数。这个双单位设计很容易踩。

**三种调度的形状**：

| 调度 | 形状 | 用在哪 |
|---|---|---|
| `constant` | warmup 后恒定 | 默认值（但两份 yaml 都改成了别的） |
| `cosine` | warmup → 余弦降到 0 | e2e（`end_to_end.yaml`） |
| `wsd` | warmup → 平台 → 尾部 cosine（最后 `lr_decay_ratio=0.2`） | **Stage-2**（`stage2.yaml`） |

### 6.4 各段 lr 曲线实算

**1-a / 1-b（HF cosine，warmup 3000，total 120000）**：

| step | progress | cosine 因子 | lr |
|---|---|---|---|
| 0 | — | warmup | 0 |
| 3000 | 0.000 | 1.000 | **2.0e-4** |
| 30000 | 0.231 | 0.874 | 1.75e-4 |
| **85000** | 0.701 | **0.205** | **4.1e-5** ← 1-b 发布点 |
| 120000 | 1.000 | 0.000 | ≈0 |

**1-c（HF cosine，warmup 0，total 5000）**：从 `2e-5` 直接开始衰减，无预热。
warmup=0 意味着第一步就是满 lr —— 配合 `grad_clip_norm: 1.0` 兜底。

**Stage-2（wsd，warmup 200，total 20000，decay_ratio 0.2）**：
- 0~200：0 → 1e-4
- 200 ~ 16000：恒定 **1e-4**（平台占 80%）
- 16000 ~ 20000：余弦从 1e-4 → 0

**e2e（cosine，warmup 200，total 10000）**：0 → 2e-5 → 0

### 6.5 `chunk_size` 到底控制什么

六份 yaml 里 1-a/1-b 都写 `chunk_size: 4`，**它是活的**，但控制的东西和名字给人的印象不同。

```python
# MVP/model/mvp.py:177-180
if self.inference_mode:
    GaussianRenderer.CHUNK_SIZE = self.config.inference.get("chunk_size", 1)
else:
    GaussianRenderer.CHUNK_SIZE = self.config.training.get("chunk_size", 1)
```

它写入的是**类常量** `GaussianRenderer.CHUNK_SIZE`（默认值 1，在类定义处 `mvp.py:58`）。
实际用途在 `mvp.py:117-124` 和 `147`：**光栅化时按视角分块，逐块渲再拼**。

所以它控制的是**渲染侧的显存峰值**，不是数据加载分块，也不是梯度累积。
`chunk_size: 4` = 一次渲 4 个视角，渲完再渲下一批。

⚠️ 两个注意点：
- 它是**类常量**，不是实例属性 —— 多模型共存时会互相覆盖（同一进程里只该有一个渲染器在用）
- FineSplat 的 `src/model/stage2.py` 走 `gsplat` 而非 `MVP` 的 `GaussianRenderer`，
  所以 `chunk_size` 在 Stage-2 / e2e 的 yaml 里不存在是正常的

另一个真正无效的键：`training.dataset_name` 在 1-a/1-b **无效** ——
`train.py` 读它（`train.py:71`），`train_stage3.py` 不读（见 §2.5 断链 ①）。
六份 yaml 里都写着 `dataset_name: dataset.Dataset`，抄过去也不会生效。

---

## 7. 损失函数

### 7.1 三条互不相同的路径

**这是最容易混淆的地方 —— 三个仓各有一份 `LossComputer`，字段名像但内容不同。**

| 路径 | 文件 | 用在哪 | 有相机项 | opacity 正则 |
|---|---|---|---|---|
| **A** | `MVP/model/loss.py:125` | 1-a / 1-b | ❌ **没有** | ✅ 有（`×0.001`） |
| **B** | `2Xplat/src/model/loss.py:185` | 1-c | ✅ 有 | ✅ 有（**多一次 sigmoid**） |
| **C** | `FineSplat/src/commands/train_finesplat.py:292-456` | Stage-2 / e2e | ❌ 没有 | ❌ **没有** |

### 7.2 路径 A：MVP `LossComputer`（1-a / 1-b）

```python
# MVP/model/loss.py:171-192
l2_loss         = F.mse_loss(rendering, target)                       # 恒有
psnr            = -10.0 * torch.log10(l2_loss)                        # 只是指标
lpips_loss      = lpips_module(rgb*2-1, tgt*2-1).mean()               # weight=0 → 不算
perceptual_loss = perceptual_module(rendering, target)                # weight=0.2 → 算

loss = (l2_loss_weight         * l2_loss
      + lpips_loss_weight      * lpips_loss
      + perceptual_loss_weight * perceptual_loss)
```

配置：`l2_loss_weight: 1.0`、`lpips_loss_weight: 0.0`、`perceptual_loss_weight: 0.2`
→ **实际只有 `1.0×L2 + 0.2×Perceptual`**。LPIPS 权重为 0，模块压根不初始化（省显存）。

**输入形状**：`rendering` / `target` 都是 `[B, V, 3, H, W]`，内部 `reshape(B*V, 3, H, W)`。
若 target 是 4 通道（RGBA），会 `split([3,1])` 丢掉 alpha。

**opacity 正则**（`MVP/model/mvp.py:508-519`）：

```python
rand_dirs = torch.randn_like(xyz, requires_grad=False)
opacity_random = spherical_harmonics_opacity(opacity_degree, rand_dirs, opacity).mean()
loss_metrics["opacity_loss"] = opacity_random * 0.001
loss_metrics["loss"] += loss_metrics["opacity_loss"]
```

随机采视线方向求 α 均值，压它变小。作用是**破掉「少数巨大极实的球糊住整个画面」这个退化解**，
逼模型用更多小球覆盖，几何更细。

### 7.3 路径 B：2Xplat `LossComputer`（1-c）

与路径 A **同构，多三项**：

```python
# 2Xplat/src/model/loss.py:263-277
pose_loss_dict = compute_relative_camera_loss(cam_info)      # 用相对位姿，不是绝对
intrinsics_loss = compute_intrinsics_loss(cam_info)

loss = (l2_loss_weight         * l2_loss
      + lpips_loss_weight      * lpips_loss
      + perceptual_loss_weight * perceptual_loss
      + trans_loss_weight      * pose_loss_dict["trans_loss"]      # 10
      + rot_loss_weight        * pose_loss_dict["rot_loss"]        # 0.1
      + intrinsics_loss_weight * intrinsics_loss)                  # 0.5
```

| 项 | 权重 | 为什么这么大/小 |
|---|---|---|
| `trans_loss` | **10** | 平移误差的自然尺度比旋转小得多，权重要放大才能平衡 |
| `rot_loss` | **0.1** | 旋转用了更敏感的度量（见下），所以权重压小 |
| `intrinsics_loss` | **0.5** | 内参只有 4 个自由度，且通常比位姿好估 |

**为什么用相对位姿**：绝对位姿依赖坐标系 gauge —— 整个场景可以平移旋转而不改变几何，
用绝对位姿会给出无意义的惩罚。相对位姿（任意两视角间的变换）是 gauge-invariant 的。

⚠️ **路径 A 和 B 的 `opacity_loss` 不是同一个量**：
2Xplat 版在 SH 求值后**多一次 `.sigmoid()`**（`src/model/loss.py:957`），MVP 版在 CUDA kernel 里做。
**数值不可横比。**

### 7.4 路径 C：`train_finesplat.py` 手工拼（Stage-2 / e2e）

这里**不用 `LossComputer`**，在训练循环里手写。核心是**多 pass 平均**：

```python
# train_finesplat.py:426-456
per_pass, photo_sum, perc_sum, lp_sum = [], None, None, None
for p, r in enumerate(renders):                    # renders 是每个精修 step 的输出
    rf = r.float().clamp(0, 1)
    pi  = F.mse_loss(rl, gt_pool)                  # photometric
    pci = perceptual_fn(flat_rl, flat_gp)          # perceptual
    lpi = lpips_fn(flat_gp, flat_rl, normalize=True).mean()
    per_pass.append((pi, pci, lpi, rf))
    photo_sum = pi if photo_sum is None else photo_sum + pi
    ...

n = len(renders)
r0 = out.get("render0")                            # e2e: Stage-1 自身输出也监督
if r0 is not None:
    ...
    photo_sum, perc_sum, lp_sum = photo_sum + pi0, perc_sum + pc0, lp_sum + lp0
    n += 1

photo, perc, lp = photo_sum / n, perc_sum / n, lp_sum / n     # ★ 除以 pass 数
loss = photo + perceptual_weight * perc + lpips_weight * lp
```

**为什么要除以 `n`**：`stage2.num_steps: 4` 意味着每次 forward 出 4 个精修结果。
若直接求和，loss 量级会随 `num_steps` 线性变化，**改 step 数就要改 lr**。
平均后 loss 与 step 数解耦。

⚠️ **分母是 4（Stage-2）还是 5（e2e）**：

| 配置 | `renders` 长度 | 有无 `render0` | 分母 `n` |
|---|---|---|---|
| Stage-2 | 4（`num_steps: 4`） | 无 | **4** |
| e2e | 4 | 有（Stage-1 自身） | **5** |

**所以跨阶段横比 loss 数值是错的** —— 分母不同。

### 7.5 三路径对照速查

| 项 | A（1-a/1-b） | B（1-c） | C（Stage-2/e2e） |
|---|---|---|---|
| photometric | `L2`（`l2_loss_weight 1.0`） | `L2` | `MSE` 或 `L1`（`train.photometric`） |
| perceptual | `0.2 × VGG` | `0.2 × VGG` | `0.2 × VGG` |
| LPIPS | 权重 0（不算） | 权重 0（不算） | 权重 0（不算） |
| 相机 trans | — | **10** | — |
| 相机 rot | — | **0.1** | — |
| 内参 | — | **0.5** | — |
| opacity 正则 | **0.001** | **0.001**（异量） | **无** |
| 多 pass 平均 | — | — | **有**（÷4 或 ÷5） |
| 返回容器 | `edict` | `edict` | 循环内局部变量 |

### 7.6 一个必须记住的转换：从 1-a 切到 1-c，`opacity_loss` 会凭空消失

路径 A/B 有 opacity 正则，路径 C **没有**。所以：

- 跑 1-a/1-b 时日志里有 `opacity_loss` 这一项
- 跑 Stage-2/e2e 时**这一项不存在**

**这不是坏了，是设计如此。** 如果发现 Stage-2 的 loss 曲线"少了一项"就对不上 1-a，那是正常的。

---

## 8. 训练流程逐步拆解

### 8.1 MVP `train_stage3.py`（1-a / 1-b，253 行）

按执行顺序，逐段说明。

#### ① 初始化（第 45-68 行）

```python
config = init_config()                                    # 读 yaml + CLI 覆盖
os.environ["OMP_NUM_THREADS"] = str(config.training.get("num_threads", 1))
ddp_info = init_distributed(seed=777)                     # 固定种子 777
if ddp_info.is_main_process:
    init_wandb_and_backup(config)                         # ★ 会备份源码
dist.barrier()

torch.backends.cuda.matmul.allow_tf32 = config.training.use_tf32   # 读 yaml
torch.backends.cudnn.allow_tf32        = config.training.use_tf32
```

⚠️ `init_wandb_and_backup` **会把当前源码打包备份**，所以改完代码跑一次就多一份快照，长期跑要清理。
种子固定 777（不是 42），三仓一致。

#### ② 数据（第 70-76 行）

```python
data_loader = get_train_data_loader(
    config, num_workers=config.training.num_workers,
    shuffle=True, drop_last=True, pin_mem=True,
)
```

走桶式 sampler，不是 `DistributedSampler`。见 §9.1。

#### ③ 步数预算（第 78-83 行）

```python
total_train_steps   = config.training.train_steps                 # 120000
grad_accum_steps    = config.training.grad_accum_steps            # 1
total_param_update_steps = total_train_steps
total_train_steps   = total_train_steps * grad_accum_steps        # forward 数
stop_steps_cfg      = config.training.get("stop_steps", 0) or total_param_update_steps   # [本仓补丁]
total_forward_limit = (stop_steps_cfg * grad_accum_steps
                       if stop_steps_cfg < total_param_update_steps
                       else total_train_steps)                                    # [本仓补丁]
```

`stop_steps` 是 `[本仓补丁]` 新增的键，官方没有。作用是**墙钟截断**：不改 `train_steps`（保持 cosine horizon），
只提前退出。这样曲线仍可与官方对比。官方原版只能等 SLURM 的 `--time` 杀，而 `SIGTERM` 下能否保存末步未验证。

#### ④ 模型 + EMA（第 86-91 行）

```python
module, class_name = config.model.class_name.rsplit(".", 1)
MVP = importlib.import_module(module).__dict__[class_name]   # 按 yaml 的 class_name 动态导入
model = MVP(config).to(ddp_info.device)
ema = deepcopy(model).to(ddp_info.device)
requires_grad(ema, False)
model = DDP(model, device_ids=[ddp_info.local_rank])
```

**EMA 是一份完整深拷贝**，decay 0.999，每步更新。它占的显存是模型的两倍。
`requires_grad(ema, False)` 只关梯度，不省参数内存。

#### ⑤ 优化器 + 调度（第 94-109 行）

见 §5.1 与 §6.2。注意 `create_optimizer` 返回三元组 `(opt, optimized_dict, all_dict)`，
第三项只用于统计打印。

#### ⑥ 恢复（第 112-137 行）

```python
if config.training.get("resume_ckpt", "") != "":
    ckpt_load_path = config.training.resume_ckpt
else:
    ckpt_load_path = config.training.checkpoint_dir
reset_training_state = config.training.get("reset_training_state", False)
optimizer, lr_scheduler, cur_train_step, cur_param_update_step = auto_resume_job(
    ckpt_load_path, model, optimizer, lr_scheduler, reset_training_state,
    ema=ema,          # [本仓补丁]
)

if cur_train_step > 0:                                   # [本仓补丁]
    print_rank0("resumed: keep EMA restored by auto_resume_job")
else:
    update_ema(ema, model.module, decay=0)               # decay=0 强制同步
```

**三个行为分支**：

| 场景 | `resume_ckpt` | `reset_training_state` | 结果 |
|---|---|---|---|
| 1-a 从零 | 无 | — | `checkpoint_dir` 里没 ckpt → 打印 "start from scratch"，步数 0 |
| 1-b 热启 1-a | 指向 120K ckpt | **true** | 加载权重，但**步数归零、优化器重建、lr 从 warmup 开始** |
| 断点续训 | 指向 ckpt | false | 加载权重 + 优化器 + 调度 + 步数 + EMA |

⚠️ **`reset_training_state: true` 是 1-b 的关键**：它让 1-b 从「权重继承但优化器全新」开始，
所以 cosine 曲线完整跑 120K。若误设为 false，1-b 会从 1-a 的第 120K 步继续，而 `train_steps` 也是 120K
→ **一步都不跑就退出**。

#### ⑦ 训练循环（第 142-250 行）

外层 `for epoch in range(1000000)`，内层 `for data_dict in data_loader`。

```python
for epoch in range(1000000):
    # 把 epoch 传给所有可能的 sampler（三个 hasattr 检查）
    if hasattr(data_loader, "dataset")     and hasattr(..., "set_epoch"): ...
    if hasattr(data_loader, "sampler")     and hasattr(..., "set_epoch"): ...
    if hasattr(data_loader, "batch_sampler") and hasattr(..., "set_epoch"): ...

    for data_dict in data_loader:
        if cur_train_step == total_forward_limit:
            training_done = True                    # [本仓补丁] 原版只退内层
            break
        tic = time.time()

        # (a) 搬运 + 拆成两套 dict
        batch = {k: v.to(dev) for k, v in data_dict.items() if type(v) == torch.Tensor}
        input_data_dict  = {k: batch["input_"  + k] ...}   # 显式键名，不靠切片
        target_data_dict = {k: batch["target_" + k] ...}

        # (b) 前向（autocast）
        with torch.autocast(enabled=..., device_type="cuda", dtype=...):
            ret_dict = model(input_data_dict, target_data_dict)

        # (c) 反传（支持梯度累积）
        update_grads = (cur_train_step + 1) % grad_accum_steps == 0 or cur_train_step == total_forward_limit
        if update_grads:
            with model.no_sync():        # 累积步不 AllReduce
                (loss / grad_accum_steps).backward()
        else:
            (loss / grad_accum_steps).backward()
        cur_train_step += 1

        # (d) NaN/Inf 保护
        if torch.isnan(loss) or torch.isinf(loss):
            skip_optimizer_step = True
            loss.data = torch.zeros_like(loss)     # 清掉，避免污染

        # (e) 优化步（只在 update_grads 时）
        if update_grads:
            if not skip_optimizer_step:
                optimizer.step(); cur_param_update_step += 1
            optimizer.zero_grad(set_to_none=True)
            lr_scheduler.step()
            if not skip_optimizer_step:
                update_ema(ema, model.module)

        # (f) 日志 + 存档（只在 rank0）
        if ddp_info.is_main_process:
            ... print / wandb.log / torch.save ...
```

**六个必须知道的细节**：

1. **`input_` / `target_` 是显式前缀键**，不是位置切片。
   `train.py` 用 `value[:, :num_input_frames]` 切片，`train_stage3.py` 用键名 —— **两条路不同**。
2. **`model.no_sync()` 用在累积步**：`grad_accum_steps=1` 时 `update_grads` 恒真，
   所以每次都走 `no_sync` 分支，但里面只有一次反传 → 实际等于正常反传。
3. **`loss / grad_accum_steps`** 在反传前就除掉了，不是累加后再除。
4. **NaN 保护在反传之后**：先 `backward()` 再检查 loss 是否 NaN。若 loss 是 NaN，
   梯度已经是 NaN 了，`skip_optimizer_step` 只是不 `optimizer.step()`。梯度会在
   `optimizer.zero_grad()` 里清掉，所以能救回来。
5. **`lr_scheduler.step()` 无条件调**：即使 `skip_optimizer_step` 为真也 step。
   这意味着 NaN 的那些步也算进了 lr 曲线。官方原样如此，不是 bug 但要知情。
6. **`training_done` 是 `[本仓补丁]`**：官方原版 `break` 只退出内层 `for data_dict`，
   外层 `for epoch` 会继续空转（虽然下次进来立刻又 break，但会反复 set_epoch）。本仓补了一次外层 `break`。

#### ⑧ 收尾（第 252-253 行）

```python
dist.barrier()
dist.destroy_process_group()
```

**没有显式的最终保存** —— 末步存档依赖循环内 `cur_train_step == total_forward_limit` 那个分支
（`train_stage3.py:234`）。若程序被强杀，末步就没了。

### 8.2 2Xplat `src/commands/train.py`（1-c，273 行）

结构与 MVP 同，但**拆成了函数**，读起来更清楚：

```python
def training_loop(training_cfg, model, ema, data_loader, optimizer, lr_scheduler,
                  ddp_info, amp_context, start_step, cur_step, cur_param_step,
                  total_forward_steps, grad_accum_steps, optim_params):
    for epoch in range(1_000_000):
        set_epoch(data_loader, epoch)
        for batch_data in data_loader:
            if cur_step == total_forward_steps:
                return
            step_start_time = time.time()
            input_dict, target_dict = build_input_target_dicts(batch_data, ddp_info.device)
            model_output = forward_step(model, input_dict, target_dict, amp_context)

            is_last_accum_step = ((cur_step + 1) % grad_accum_steps == 0
                                  or cur_step + 1 == total_forward_steps)
            backward_step(model, model_output.loss_metrics.loss, grad_accum_steps, is_last_accum_step)
            cur_step += 1

            if is_last_accum_step:
                loss_is_finite = not (torch.isnan(loss) or torch.isinf(loss))
                if loss_is_finite:
                    grad_norm = clip_and_step(optimizer, optim_params, training_cfg.grad_clip_norm)
                    cur_param_step += 1
                else:
                    print_rank0(f"NaN or Inf loss at step {cur_step}, skipping optimizer step")
                optimizer.zero_grad(set_to_none=True)
                lr_scheduler.step()
                update_ema(ema, model.module)       # ← 无条件下有条件
            ...
```

**三处与 MVP 不同**：

| 项 | MVP | 2Xplat |
|---|---|---|
| 梯度裁剪 | **无** | `clip_grad_norm_(params, 1.0)`（`train.py:114-122`） |
| tf32 | 读 yaml（`use_tf32: true`） | **硬编码 False**（`train.py:213-215`），注释写 "for numerical stability" |
| EMA 更新 | 只在非 NaN 时 | **无条件**（NaN 步也会更新 EMA） |

**tf32 硬编码 False 是要留意的**：1-c 在 2Xplat 上跑，所以 1-c 实际**不开 tf32**，
而 1-a/1-b 在 MVP 上跑、读 yaml 是 `true`。同一个模型三段训练，数值精度不同。
这不算错，但跨段对比 loss 时要知情。

**`find_unused_parameters=True`**（`train.py:45`）：DA3 有些 head 的 loss 到不了，
不加这个 DDP 会报 "unused parameters" 错误。代价是每步多一次图遍历，慢 5~10%。

### 8.3 FineSplat `train_finesplat.py`（Stage-2 / e2e，519 行）

最复杂的一份，因为要同时管 Stage-1 冻结与解冻、多 pass、EMA、watchlist。

#### ① 分布式（`setup_distributed`, 184-192 行）

```python
if "RANK" not in os.environ:
    return 0, 1, 0              # 单卡时优雅降级
dist.init_process_group(backend="nccl")
```

**不是 torchrun 也能跑**（单卡）。这与 MVP/2Xplat 不同（它们直接用 `init_distributed`，无 torchrun 会挂）。

#### ② 加载 Stage-1（225-235 行）

```python
base = load_model(config, device)        # 来自 inference_finesplat
base.eval()
model, stage2_conf = build_finesplat(base, config)
model = model.to(device)
if world > 1:
    model = DistributedDataParallel(
        model, device_ids=[local_rank],
        find_unused_parameters=bool(config.train.get("ddp_find_unused", model.e2e)),
    )
```

`build_finesplat` 按 `stage2.arch` 选 `ptv3` 或 `resplat`，并把 yaml 的 `stage2:` 段
与 `default_conf` 做**深合并**。

#### ③ Stage-1 冻结（`src/model/stage2.py:557-562`）

```python
self.e2e = conf.get("e2e", False)
if not self.e2e:
    self.model.requires_grad_(False)      # 关梯度
    self.model.eval()                     # 关 dropout/BN（虽然 Stage-1 没有）
```

**这是 Stage-2 的核心**：只训精修分支。`e2e=true` 时这两行跳过。

#### ④ 优化器分组（268-288 行）

见 §5.3。关键点：`stage2_lr` 会**再切一次组**，形成最多 4 组，每组带 `peak_lr` 自定义键。

#### ⑤ 损失配置（292-313 行）

```python
photometric = config.train.get("photometric", "mse")     # mse 或 l1
perceptual_weight = config.train.get("perceptual_weight", 0.2)
lpips_weight = config.train.get("lpips_weight", 0.0)
perceptual_fn = PerceptualLoss(device=...).to(device).eval() if perceptual_weight > 0 else None
perceptual_fn.requires_grad_(False)
```

**VGG/LPIPS 显式冻结**，不参与优化。

#### ⑥ 训练循环（384-506 行）

```python
step, t0 = start_step, time.time()
for epoch in range(start_epoch, 1_000_000):
    if step >= num_steps: break
    set_epoch(loader, epoch)
    for batch_idx, batch in enumerate(loader):
        if step >= num_steps: break
        if epoch == start_epoch and batch_idx < skip_batches: continue   # ★ 断点续训跳过已处理批

        if is_main and step % eval_every == 0:
            run_watchlist(step)                     # 评测 + 存 ckpt

        input_data, target_data = build_input_target_dicts(batch, device)

        # ★ 逐组写 lr（因为用了自定义 peak_lr 键）
        for group in opt.param_groups:
            group["lr"] = lr_at(step, group.get("peak_lr", config.train.lr),
                                warmup, num_steps, lr_schedule, ...)

        # ★ unposed_ratio: 按概率切到「用 DA3 预测相机」
        unposed = unposed_ratio > 0 and torch.rand(()).item() < unposed_ratio
        core.model.geometry_backbone.camera_mode = (
            "pred_pose_pred_intr" if unposed else posed_camera_mode)

        with amp:
            out = model(input_data, target_data)
        ... 多 pass loss 平均（见 §7.4）...

        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, clip)
        opt.step()
        if ema is not None:
            update_ema(ema, core, decay=ema_decay)
        step += 1
```

**五个要点**：

1. **`step` 是手动递增的变量**，不依赖 enumerate —— 因为断点续训要从任意 step 开始。
2. **`skip_batches` 用于续训**：跳过本 epoch 已处理的批，避免重复。
3. **lr 是逐组写入的**，不是 `scheduler.step()`。因为分组是动态构造的，HF 调度器管不了。
4. **`unposed_ratio` 是「按概率换相机源」**：每个 rank、每步独立掷骰子。
   默认 0（Stage-2 全用 GT 相机）；调大能让精修分支见过预测相机的误差。
5. **`run_watchlist` 在 forward 之前调**（第 397 行），注释写明
   "evaluated before the update, so step N reflects exactly N updates (step 0 = Stage 1)"。

#### ⑦ 收尾（508-515 行）

```python
if is_main:
    run_watchlist(step)     # 循环退出前没评测 num_steps，这里补一次
    print("done")
```

**这就是 Stage-2 的「末步一定保存」机制** —— `run_watchlist` 内部会 `torch.save(finesplat_last.pt)`。

### 8.4 三份训练循环的对照

| 项 | MVP `train_stage3.py` | 2Xplat `train.py` | FineSplat `train_finesplat.py` |
|---|---|---|---|
| 循环写法 | 平铺在顶层 | 拆成 `training_loop()` | 拆成 `main()` 内联 |
| 步数变量 | `cur_train_step`（自动递增） | `cur_step`（手动） | `step`（手动） |
| 退出条件 | `cur_train_step == total_forward_limit` | `cur_step == total_forward_steps` | `step >= num_steps` |
| 外层退出 | `[本仓补丁]` 补了 break | `return` | `break` |
| 梯度裁剪 | ❌ 无 | ✅ `grad_clip_norm` | ✅ `train.grad_clip` |
| NaN 保护 | ✅ 跳过 optimizer.step | ✅ 同左 | ❌ **无** |
| EMA | ✅ decay 0.999 每步 | ✅ 同左 | ⚠️ 仅 e2e 默认 + 仅 rank0 |
| lr 更新 | `scheduler.step()` | 同左 | 逐组手写 `lr_at()` |
| 末步保存 | 循环内条件分支 | 同左 | `run_watchlist(step)` 收尾 |
| 断点续训 | 靠 `auto_resume_job` | 同左 | 自己处理 `skip_batches` |

**最该注意的差异**：**FineSplat 没有 NaN 保护**。Stage-2 一旦出 NaN，`opt.step()` 会真的执行，
整个模型就废了，只能回滚 ckpt。MVP/2Xplat 有保护。

---

## 9. Dataloader：一个 batch 怎么来

### 9.1 两套入口并存（MVP 特有）

| 入口 | sampler | batch 类型 | 谁在用 |
|---|---|---|---|
| `train.py` | `DistributedSampler` | **标量** | 原生 `train_stage1.yaml`（8）、`train_stage2.yaml`（2） |
| `train_stage3.py` | `DynamicBatchedMultiFeatureRandomSampler` | **列表** | FineSplat 的 1-a/1-b（`[32,16,8,8]`） |

`train.py:77-88`：
```python
datasampler = DistributedSampler(dataset)
dataloader = DataLoader(dataset, batch_size=batch_size_per_gpu, shuffle=False,
                        sampler=datasampler, drop_last=True, ...)
```
按**样本**切分，每卡样本数差 ≤ 1。

`train_stage3.py` → `data/__init__.py:47-60`：
```python
batch_sampler = dataset.make_sampler(batch_size_per_gpu=[32,16,8,8], world_size=..., rank=...)
DataLoader(DynamicBatchDatasetWrapper(dataset), batch_sampler=batch_sampler, ...)
```
按**批**切分，见 §9.3。

### 9.2 context / target 的语义

**不是「训练集/测试集」**：

| 名字 | 含义 | 进网络？ | 参与 loss？ |
|---|---|---|---|
| **context（input）** | 输入视角，网络的**已知条件** | ✅ 进（构射线图） | ❌ 不参与（除 Stage-2 的 `loss_views.context`） |
| **target** | 目标视角，网络要**预测并渲染** | ❌ 不进 | ✅ 参与（render vs GT） |

1-a/1-b/1-c 的 `target_has_input: true` → target 可以从 context 里选（同一帧既当输入又当监督）。
Stage-2/e2e 的 `target_has_input: false` → **强制不相交**。

**这个开关决定数据集里一行关键代码**（`dynamic_dataset.py:122-123`）：
```python
if not target_has_input:
    candidate_indices = [x for x in candidate_indices if x not in target_frame_idx]
```
先从候选池里剔掉 target，再选 context。所以 Stage-2 的 context 是纯粹的「另外几张图」。

### 9.3 采批：一个 batch 的生命周期

```
① 抽桶号   feat = rng.integers(len(pool))          # pool_sizes=[4]，等概率 25%
② 定大小   B = bs_map[feat]                        # [32,16,8,8][feat]
③ 连续取   batch = sample_idxs[idx : idx+B]        # ★ 不是随机挑 B 个
④ 打桶号   全部标同一 feat                          # 一批内必须同桶
⑤ 轮转发   if batch_idx % world_size == rank: yield batch
⑥ 前进     idx += B                                # 不回头
```

关键代码（`batched_sampler.py:96-135`）：

```python
seed = self.epoch + 777
rng = np.random.default_rng(seed)                 # 每 epoch 固定种子，可复现
sample_idxs = np.arange(total_size); rng.shuffle(sample_idxs)
while ...:
    feat_idxs = [rng.integers(pool) for pool in self.pool_sizes]
    batch_size = self.feature_to_batch_size_map.get(feat_idxs[scaling_feature_idx], 1)
    batch = [(sample_idxs[idx+i], *feat_idxs) for i in range(batch_size)]
    if batch_idx % world_size == rank:
        yield batch
```

**为什么一批必须同桶**：要叠成一个张量送 GPU。`[32, 3, 224, 224]` 和 `[16, 3, 224, 224]` 叠不到一起。

**桶号是每批抽一次，不是每样本抽一次** —— `feat_idxs` 在 while 循环内生成一次，赋给批内所有样本。

### 9.4 四张表必须等长（+ 第五处）

`base_dataset.py:14-19`：
```python
self.num_views = config.training.num_views              # [6,12,24,32]
self._set_resolutions(config.training.res_dict)         # dict {0:[224,224], ...}
self._set_input_views(config.training.num_views)        # dict {0:6, 1:12, ...}
self._set_target_views(config.training.target_views)    # dict {0:6, 1:6, ...}
```

四处都按**同一下标**查表（`_getitem_fn`，第 122-126 行）：
```python
idx, dict_idx = idx                       # dict_idx 就是桶号
resolution  = self._resolutions[dict_idx]
input_view  = self._input_views[dict_idx]
target_view = self._target_views[dict_idx]
```

**必须等长的四张表**：`num_views` / `target_views` / `batch_size_per_gpu` / `res_dict`

| 表 | 少一项的后果 |
|---|---|
| `res_dict` | `KeyError` |
| `num_views` | `KeyError`（`_input_views[dict_idx]`） |
| `target_views` | `KeyError` |
| **`batch_size_per_gpu`** | ⚠️ **不报错**：`bs_map.get(feat, 1)` 缺桶时**静默退化成 batch=1** |

**第五处最容易漏**：`_FRAME_DIST_BY_NUM_INPUTS`（`dynamic_dataset.py:24-30`）按
**input 视角数**（不是桶号）查表：

```python
_FRAME_DIST_BY_NUM_INPUTS = {
    2:  (30,  50),
    6:  (30,  50),
    12: (50,  100),
    24: (100, 150),
    32: (150, 200),
}
```

新增 `num_views: [..., 16]` 这种桶，必须同步加 `16: (x, y)` 一项，否则
`_frame_dist_bounds` 抛 `NotImplementedError`。

### 9.5 ⚠️ 10 次重试会吞掉一切异常

`base_dataset.py:140-150`：
```python
for _ in range(self.max_num_retries + 1):     # max_num_retries = 10，所以 11 次
    try:
        return self._getitem_fn(idx)
    except Exception:
        if isinstance(idx, tuple):
            idx_list = list(idx)
            idx_list[0] = np.random.randint(0, len(self))   # ★ 只换 scene
            idx = tuple(idx_list)                            # ★ 桶号不变
        else:
            idx = np.random.randint(0, len(self))
raise RuntimeError(f"Failed to load a valid sample after {self.max_num_retries} retries.")
```

**两个致命细节**：

1. **`except Exception` 无差别吞掉**：`KeyError`、`NotImplementedError`、`assert` 全部被吃，
   在 10 个随机 scene 上各试一遍才最终抛出。所以看到的是「随机某个 scene 挂了」，真因在配置。
2. **`idx_list[0]` 只换 scene，`dict_idx` 不变**：桶号保持原样。所以缺桶的 `KeyError` 会重现 11 次，
   每次都失败 —— 这反而让问题更容易复现，但报错信息完全不提桶。

**排查方法**：把 `max_num_retries` 临时改成 0，报错位置立刻清晰。

### 9.6 round-robin 分片：按批轮发，不是按样本均分

**不是「把数据集切成 8 份」，是「8 张卡一起看同一条序列，轮流领批」。**

真实前 16 批（8 卡，seed=777，1-a/1-b）：

```
批号   0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15
卡号   0   1   2   3   4   5   6   7   0   1   2   3   4   5   6   7   ← 死规律
桶号   3   2   1   1   0   2   1   3   1   0   1   1   1   2   1   2
大小   8   8  16  16  32   8  16   8  16  32  16  16  16   8  16   8   ← 全随机
```

卡号是 `batch_idx % 8`；但批大小由桶号决定，而桶号是每批独立抽的。
所以**第一轮里卡 4 就抽到 32、卡 3 只拿到 16**。

| 量 | 是否相等 | 原因 |
|---|---|---|
| 每卡**批数** | ✅ 各 `__len__` 批 | 严格轮转 |
| 每卡**样本数** | ❌ **差 16~23%** | 批大小不等 |

仿真（DL3DV 10347 scene，8 卡）：1-a/1-b 每卡 560~688（**22.9%**），1-c 601~697（**16.0%**）。

**与 `DistributedSampler` 的根本差别**：后者按样本切、保证差 ≤ 1；这套按批切、只保证批数相等。
DDP 每步要 AllReduce 等最慢的卡，所以**实际吞吐由样本最多的那张卡决定**。

官方不做均分，是因为桶号必须各卡独立抽（为了分布不同）；要均分就得协调桶序列，
退化成全局同步采样。**选择了简单实现，代价就是这 16~23%**。

### 9.7 每 epoch 只覆盖约一半 scene

`__len__` 用**最大** batch 做除数，停机条件又是「自己产满 `len(self)` 批」，
而每批实际消耗的是**平均** batch：

```
每 epoch 覆盖率 = 平均 batch ÷ 最大 batch
```

| 配置 | batch | 平均/最大 | 预测 | 仿真 |
|---|---|---|---|---|
| 1-a/1-b | `[32,16,8,8]` | 16/32 | **50%** | 49.6% |
| 1-c | `[4,2,1,1]` | 2/4 | **50%** | 49.8% |

DL3DV 10347 scene、8 卡：1-a/1-b 每 epoch 消费 5128 个，**5219 个（50.4%）完全没被看到**。

**这解释了一个常见困惑**：「一个 epoch 多少步」按 `10347/(32×8)` 算出 40、按 `10347/(16×8)` 算出 80，
**两个都不对** —— 真实值是 `__len__ × world` = **320**。（40 只是碰巧等于 `__len__`。）

**epoch 数两口径差 4 倍，不能混**：

| 口径 | 1-a/1-b (120K) | 1-c (5K) |
|---|---|---|
| 按批算 | 375 epoch | **1.9 epoch** |
| 按样本算 | 1484 | 8 |

「1-c 只有 1.9 epoch」不是训练不足 —— 它只负责更换相机来源，不重学外观。

### 9.8 每步图数（四桶不等）

**1-a/1-b**（`target_views: [6,6,8,4]`，`batch: [32,16,8,8]`）：

| 桶 | 视角 | batch | 每样本图数 | 单卡 | 8 卡 |
|---|---|---|---|---|---|
| 0 | 6 | 32 | 6+6 | 384 | **3072** |
| 1 | 12 | 16 | 12+6 | 288 | 2304 |
| 2 | 24 | 8 | 24+8 | 256 | 2048 |
| 3 | 32 | 8 | 32+4 | 288 | 2304 |

**1-c / Stage-2 / e2e**（`target_views: [6,6,6,1]`，`batch: [4,2,1,1]`）：

| 桶 | 视角 | batch | 每样本图数 | 单卡 | 8 卡 |
|---|---|---|---|---|---|
| 0 | 6 | 4 | 6+6 | 48 | **384** |
| 1 | 12 | 2 | 12+6 | 36 | 288 |
| 2 | 24 | 1 | 24+6 | 30 | 240 |
| 3 | 32 | 1 | 32+1 | 33 | 264 |

⚠️ **每步图数不守恒**，所以「四桶凑成等算力」这个直觉**不成立**。真正的主项是 attention 二次项：

```
6v : 32 × 1200² = 46.1M   ← 基准
12v: 16 × 2400² = 92.2M
24v:  8 × 4800² = 184.3M
32v:  8 × 6400² = 327.7M  ← 7.11×
```

（`seq = 200v`，1-a/1-b 的 stage3 全局跨视图序列长度。1-c 是 `196v`，比例相同。）

**反直觉点**：32v 的图数（2304）比 6v（3072）**还少 25%**，但 attention 成本高 7.11 倍。
所以「图少就不该 OOM」是错的。

---

## 10. 推理流程

### 10.1 三个推理入口

| 仓 | 入口 | 特点 |
|---|---|---|
| **MVP** | `inference.py`（74 行） | 最简单，无评测，无剪枝 |
| **2Xplat** | `src/commands/inference.py` | 与 MVP 同构，多相机模式选择 |
| **FineSplat** | `src/commands/inference_finesplat.py` | **唯一完整**：评测 + 剪枝 + EPA + 三种相机模式 |

### 10.2 MVP `inference.py` 逐步

```python
config = init_config()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ① 数据（无 sampler，顺序读）
Dataset = importlib.import_module(module).__dict__[class_name]
dataset = Dataset(config)                        # 通常是 InferenceDataset
dataloader = DataLoader(dataset, batch_size=config.inference.batch_size_per_gpu, shuffle=False, ...)

# ② 模型 + 权重
model = MVP(config).to(device)                   # config 有 inference 段 → inference_mode=True
msg = model.load_ckpt(config.inference.ckpt_path)
model.eval()

# ③ 推理
with torch.no_grad(), torch.autocast(...):
    for batch in dataloader:
        input_data_dict  = {k: v[:, :num_input_frames]  ...}   # ★ 位置切片！
        target_data_dict = {k: v[:, num_input_frames:]   ...}
        result = model(input_data_dict, target_data_dict)
        export_results(result, out_dir, compute_metrics=..., uid=cnt)
```

**与训练的三个关键差异**：

| 项 | 训练 | 推理 |
|---|---|---|
| 相机来源 | 数据集给的 GT | ✅ 仍用 GT（MVP 无 DA3） |
| target 切法 | 显式 `target_` 前缀键 | **位置切片** `v[:, num_input_frames:]` |
| 梯度 | 有 | `torch.no_grad()` |

⚠️ 位置切片能成立的前提：数据集把 input 和 target **按顺序 cat 在一起**
（`dataset.py:243` 的 `torch.cat([input_images, target_images], dim=0)`）。
换成桶式数据集（键名分开）就得改成键名取。

### 10.3 FineSplat 推理：三种相机模式

`GeometryBackbone.camera_mode` 三选一：

| 模式 | 相机来源 | 用途 |
|---|---|---|
| `gt_pose_gt_intr` | **完全用 GT**，跳过 DA3 | 「posed」评测，衡量外观上限 |
| `pred_pose_gt_intr` | 位姿预测，内参给 GT | 分离位姿误差与内参误差 |
| `pred_pose_pred_intr` | **全预测** | 「unposed」评测，真实产品场景 |

代码分支（`src/model/stage1.py:135-141`）：
```python
if self.inference_mode and self.camera_mode == "gt_pose_gt_intr":
    # Fully posed: skip DA3
    return CameraBundle(pred_* = gt_*, gt_* = gt_*)
```

**为什么 `gt_pose_gt_intr` 要跳过 DA3**：`_select_cameras` 本来就会把预测值丢掉换成 GT，
跑 DA3 是纯浪费（DA3-Giant 单次前向很贵）。这是明确的性能优化，不是绕过。

### 10.4 FineSplat 推理的额外机制

#### ① EPA（Evaluation-time Pose Alignment）

`inference.pose_optimization: true` 时，对**每个 target 视角**用 Adam 优化位姿若干步
（`epa_steps` 默认 200），让重投影更贴合。

```python
# _inference_forward, stage1.py:998-1010
if self.use_pose_optimization:
    prev_grad_state = torch.is_grad_enabled()
    torch.set_grad_enabled(True)                    # ★ 推理里临时开梯度
    renderings, _ = self.pose_optimization(...)
    torch.set_grad_enabled(prev_grad_state)         # ★ 恢复
```

⚠️ **EPA 是评测期作弊式的对齐**，只在评测用，不是产品能力。产品侧要看 `pose_optimization: false` 的数字。

#### ② 剪枝（`eval_prune.py` + `prune_keep_per_view`）

```yaml
prune_mode: contribution
prune_keep_per_view: [10368]
```

按贡献度保留每视角固定数量的高斯（10368 = 端侧预算）。这是**部署前的压缩**，不影响训练。

#### ③ 分档评测（`eval_steps: [4]`）

`stage2.num_steps: 4` 意味着一次 forward 出 4 个精修结果。`eval_steps` 指定报哪几档，
用来画「精修步数 vs 质量」曲线。

### 10.5 评测协议（Stage-1 必须遵守的）

固定 fixture，**不随机重新抽帧**：

```yaml
# src/configs/DL3DV/eval/6v/posed.yaml
data:
  json_path: src/data/DL3DV/eval_ctx6_tgt8.json       # 固定的 context/target 帧 ID
  input_frame_select_type: json_context               # 从 json 读，不采样
  target_frame_select_type: json_target
  num_input_frames: 6
  num_target_frames: 8
inference:
  camera_mode: gt_pose_gt_intr
  compute_metrics: true
  checkpoint:
    ckpt_path: pretrained_weights/finesplat_224res.pt
    use_ema: true
    full_state: true
```

⚠️ **`input_frame_select_type: json_context` 与训练的 `uniform` 不同** —— 评测不能随机选帧，
否则每次跑的数字不可比。

**必须分开报告的三种数字**：

| 口径 | 含义 | 能不能当泛化指标 |
|---|---|---|
| `gt_pose_gt_intr` + 独立 target | 给定 GT 相机，渲新视角 | ✅ 这是主指标 |
| `pred_pose_pred_intr` + 独立 target | 全预测 | ✅ 这是产品指标 |
| 重渲 context 视角 | 渲染输入的图 | ❌ **不是新视角**，不能当泛化 |

### 10.6 加载权重的三种语义

`load_ckpt` 在三仓的行为差异：

| 仓 | 方法 | 特殊处理 |
|---|---|---|
| MVP | `model.load_ckpt(path)` | 裸 `load_state_dict`，形状不匹配直接报错 |
| 2Xplat | 同左 | 同左 |
| FineSplat | `Stage1Model.load_ckpt` + `_expand_gaussian_head` | **自动升阶**（SH0→SH1、16→4 高斯） |

**`_expand_gaussian_head` 是 1-b 能热启 1-a 的关键**（`stage1.py:1094-1160`）：

```python
color_w = torch.cat([color_w, zeros(...)], dim=-2)    # SH1 新系数填 0
```

新 SH 阶的系数全填 0 → 基函数乘 0 贡献为 0 → **初始渲染与 SH0 完全一致**。
这是**无损热启**，第一步 loss 不会暴涨。

⚠️ **只有升阶，没有降阶**（`color_dims` 只接受 `12` 或 `3`）。降阶要丢信息，做不到无损。

### 10.7 推理配置总表

| 项 | MVP | FineSplat |
|---|---|---|
| 配置文件 | `configs/inference.yaml` | `src/configs/DL3DV/eval/{6v,12v,24v}/{posed,unposed}.yaml` |
| `num_input_frames` | 16 | 6 / 12 / 24（按目录） |
| `num_target_frames` | 0（只重建） | 8 |
| `batch_size_per_gpu` | 1 | 1（`assert == 1`） |
| `resize_h` | 540 | 224 |
| 相机模式 | 无（MVP 无 DA3） | 三选一 |
| 评测 | 无 | ✅ PSNR / SSIM / LPIPS |
| 剪枝 | 无 | ✅ contribution / keep_per_view |
| EPA | 无 | ✅ 默认 200 步，可关 |

---

## 11. 与官方对比时必须守的三条纪律

### 11.1 别把「本地补丁」当「官方代码」

`C:/code/MVP` 有 4 处去别于 `a2030d4`：

| 文件 | 改动 | 标号 |
|---|---|---|
| `model/mvp.py` | PRoPE 网格从硬编码改为按配置推导 | `[本仓补丁]` |
| `train_stage3.py` | 加 `stop_steps`、外层 break、EMA 恢复分支 | `[本仓补丁]` |
| `training_utils.py` | `auto_resume_job` 加 `ema` 参数、禁止静默回退 | `[本仓补丁]` |
| `model/mvp_offset.py` | **整个文件新增**（官方无） | `[本仓补丁]` |

**核对方法**：`cd C:/code/MVP && git diff` 看全部改动，`git status` 看未跟踪文件。

### 11.2 别跨段横比 loss 数值

三个原因：

1. **分母不同**：Stage-2 的 loss 除以 4，e2e 除以 5
2. **项不同**：1-a/1-b 有 opacity 正则且无相机项，1-c 两者都有，Stage-2 两者都无
3. **精度不同**：1-a/1-b 的 tf32 开（读 yaml），1-c 的 tf32 关（2Xplat 硬编码）

要比就比 **PSNR / SSIM / LPIPS**，那是可比的物理量。

### 11.3 别用短跑步速外推正式预算

短跑的问题：

- 随机初始化的前几步比稳态慢（或快，取决于 kernel 选择）
- 热身段 lr 小，梯度稀疏，可能偏快
- 单卡 vs 8 卡的 DDP 开销是 20% 量级，不是常数

**已实测的正式数字**（§3.4）：1-a `2.39s/step`、1-b `2.33`、1-c `5.23`。
其余数字都该标 `[估算]`。

---

## 12. 一页速记

```
三个仓：MVP 训外观 → 2Xplat 训几何 → FineSplat 训精修 + 推理

五段：1-a（从零，16/patch，SH0）
      1-b（换头，4/patch，SH1，85K 发布）
      1-c（上 DA3，联合训，5K，lr 降 10×）
      Stage-2（冻结 Stage-1，学残差，20K）
      e2e（解冻全部，10K）

固定不变的：224² · 12 通道射线图 · patch4 · 56²→28²→14² · dim 256/512/1024
            层数 2/4/8 · group_size 2 · AdamW(0.9,0.95) wd=0.05（1 维除外）

每段只改一样：
      高斯数 16→4 · 位置 xyz→depth+offset · SH 0→1 · 相机 GT→DA3 · 参数量 全训→全训→全训→冻结→解冻

最常踩的三个坑：
      ① yaml 注释写的 train.py 用不了（list batch）→ 用 train_stage3.py
      ② mvp_offset.py 官方没有 → 本仓重建的
      ③ 四张表必须等长，batch_size 缺桶静默降级
```

---

## 附录：与细节文档的分工

| 想查什么 | 去哪 |
|---|---|
| **整体结构、五段对照、训练/推理主线** | **本文** |
| 某个反直觉数字的推导过程 | [TRAINING_CODE_ANALYSIS.md](TRAINING_CODE_ANALYSIS.md) |
| 逐行 `file:line` 索引 | 同上，附录 A |
| Stage-1 复现的执行计划与验收 | [STAGE1_EXECUTION_PLAN.md](STAGE1_EXECUTION_PLAN.md) |
| 源码审计与阻塞清单 | [STAGE1_REPRO_AUDIT.md](STAGE1_REPRO_AUDIT.md) |
| 三段冒烟与对齐记录 | [STAGE1_ALIGNMENT.md](STAGE1_ALIGNMENT.md) |
