# 作废方案归档：448² / patch=8 从 `mvp.pt` 续训

> **归档日期：2026-12-11。本文档内容全部作废，仅作历史留档，不得作为执行依据。**
>
> **作废原因**：2026-12-11 领导指示改从 **FineSplat 官方 Stage-1 224 权重**
> 初始化外观分支。主线已改为「继承 FineSplat Stage-1 + 已知相机 + 448²/p8/gpp64」，
> 见 `ABLATION_448_P8_GPP64.md`。
>
> 保留本档的理由：其中对 **MVP 相关实现**的实测结论仍然有效（`mvp.pt` 只有 `ema`
> 键、`loss_computer` 66 键的行为、`mvp_offset._expand_gaussian_head` 的能力边界等），
> 将来若回到 MVP 路线可以直接引用，不必重测。
>
> ⚠️ **以下内容不要照做**：§2 的起点选择、§6 的 opacity 9→1 转换口径、
> §7 的 10 视角自一致 fixture 改造（评测口径将按新主线重写）。

---

## 目录（原文章节号保持不变，便于与旧讨论对照）

- §2 起点：为什么选 `mvp.pt`
- §6 转换正确性怎么验
- §7 评测：10 视角自一致口径

---

## 2. 起点：为什么选 `mvp.pt`（这一节是给领导看的）

> **一句话答案**：FineSplat 三段的 `patch_size` 都是 4，本配置要 8，
> **tokenizer 权重形状不兼容，原样 `load_state_dict` 必然失败**；
> 而服务器上现成的 `mvp.pt` 实测就是 patch=8，形状直接匹配、零转换。
>
> ⚠️ **措辞纠偏**：形状不匹配证明的是「不能原样加载」，**不等于「不能迁移」**。
> 跨 patch 转换技术上可做（代价见 §2.3），本实验**选择不做**——
> 这是决策，不是物理不可能。初稿写的「只能是 `mvp.pt`」结论正确但论证过强，已改。

### 2.1 结论先行

| 候选起点 | 能否用 | 判定依据 |
|---|---|---|
| 1-a（`ckpt_0000000000120000.pt`） | ❌ | tokenizer `(256, 192)` vs 需要 `(256, 768)` |
| 1-b（`ckpt_0000000000085000.pt`） | ❌ | 同上 |
| 1-c（`ckpt_*/stage1_joint`） | ❌ | 同上 |
| FineSplat 官方 `stage1_224res.pt` | ❌（本实验框架下） | 与本实验的 `mvp.MVPModel` **不是同一个模型**；原生路径见 §2.6 |
| **MVP 官方 `mvp.pt`** | ✅ | tokenizer **实测 `(256, 768)`**，直接匹配 |

### 2.6 领导指示改用 FineSplat Stage-1 续训：实测阻断点清单（2026-12-11）

> **背景**：2026-12-11 领导指示「用 FineSplat 的 stage-1 续训」。用户明确
> 「B001（正在上传的 `finesplat_448res_hr_stage1_B001.pt`）我也不清楚怎么训的，
> 与本实验无关」，故 B001 不入本路线。
> 本节只做一件事：**把 FineSplat 原生 Stage-1 路线真正跑通所需的阻断点逐条实测列出**，
> 而不是替换 §2 的结论。**这不是「换个权重」，而是换模型类 + 换代码库 + 换训练入口。**

#### 2.6.1 关键前提：官方 224 与 `TwoExpertModel` 是**完全同形**的（已实测通过）

此前的 §2.1 把 `stage1_224res.pt` 判为 ✅ 之外，理由只写了「模型类不同」，
**现已实测确认它在本模型内是零转换可加载的**，这一点必须先讲清楚，否则下面
的阻断点会被误读成「权重不能用」。

实测（`finesplat/_probe_twoexpert_load.py`，服务器 `/data/00950754/repos/2Xplat`）：

```
class_name = src.model.model.TwoExpertModel
[2] 构造 TwoExpertModel ...   → 参数张量 914
[3] ckpt 张量数 = 914
    ✅ strict=True 通过 —— 官方 224 与该模型完全同形，可直接原生续训
```

改成目标配置（`resize_h/w=448`、`num_views=[10]`、`target_views=[10]`、`batch=1`）后重测，
**`strict=True` 仍然通过**：

```
✅ 构造成功: 张量=914
  attention2 grid: 56 x 56
  attention3 grid: 28 x 28
  gaussian_decoder.1: (92, 1024)
✅ 官方224 strict=True 在 448 + 10v 下仍通过 → 形状与分辨率/视角数无关
```

**原因**：`2Xplat/src/model/model.py:702-703` 的 `self.width/height` 取自
`config.data.resize_w/resize_h`，`attention2/3` 的网格是 `width//(patch*2)` /
`width//(patch*4)` **现算**（`:813-824`），PRoPE 的 `patches_x/y` 是传参不是 buffer
（`prope_custom.py:265` 只做 `seqlen == cameras*px*py + cameras*reg` 断言）。
**换分辨率、换视角数都不改任何权重形状。**

#### 2.6.2 阻断点清单（逐条实测，含解法与代价）

| # | 阻断点 | 实测现象 | 解法 | 代价 | 状态 |
|---|---|---|---|---|---|
| **1** | 权重初始化路径存在但**内容为空** | `stage1.yaml` 的 `mvp_weights_path: pretrained_weights/appearance_backbone.pt`，全盘 `find` **不存在** | 该文件只是 `load_ckpt` 的初始占位，**随后被 `resume_ckpt` 的官方 224 覆盖**。建一个空 `{"ema":{}}` 占位即可（`load_ckpt` 用 `strict=False`，空字典不报错） | 极低 | ✅ 已验证 |
| **2** | DA3-Giant 权重路径不在仓内 | 仓内 `pretrained_weights/` 只有 `imagenet-vgg-verydeep-19.mat`；DA3 在 `/data/00950754/weights/da3_giant.safetensors`（5.1G） | `ln -sf` 接入（已执行） | 极低 | ✅ 已解决 |
| **3** | 训练入口在 **2Xplat 仓**，不在 FineSplat 仓 | FineSplat `src/commands/` 只有 `train_finesplat.py`（Stage-2/e2e）、`inference_finesplat.py`、`eval_prune.py`，**无 Stage-1 训练**；`stage1.yaml` 头部写明 `Run from the 2Xplat repository` | `cd /data/00950754/repos/2Xplat && torchrun --nproc_per_node N -m src.commands.train --config <stage1.yaml>` | 低（仓已在） | ✅ 已定位 |
| **4** | 本实验框架（`mvp.MVPModel`）**无法**加载官方 224 | §2.1/§2.2 已证：`mvp.MVPModel` 无 `pose_regressor`、`gaussian_decoder` 为 `(1984,1024)` vs 官方 `(92,1024)` | **不能混用**。走原生路线就必须整体切到 `TwoExpertModel`（下方 §2.6.3） | **高** | ⚠️ 决策点 |
| **5** | `load_ckpt` 是 `strict=False`，静默漏权重 | `2Xplat/src/model/model.py:1258` `self.load_state_dict(checkpoint["ema"], strict=False)`，注释掉 missing/unexpected 打印（`:1259-1260`） | 训练前必须**独立跑一次 strict=True 校验**（本次已做，914/914 命中）；否则「没报错」可能等于「一个都没加载」 | 低 | ✅ 已校验 |
| **6** | 数据清单指向 **480P**，本实验要 960P | `src/data/dl3dv_train.txt` 10347 行，实际 `head` 显示指向 `dl3dv_480_fs` | 换成 960P 清单（`dl3dv_960_fs`，转换中） | 中（等转换完成） | ⏳ 进行中 |
| **7** | 训练配置要改 5 处才符合本实验口径 | 官方 `num_views: [6,12,24,32]` / `target_views: [6,6,6,1]` / `resize 224²`；本实验要 10v 自一致 448² | 改 `resize_h/w=448`、`num_views=[10]`、`target_views=[10]`、`res_dict=[[448,448]]`、`batch_size_per_gpu=[1]`。**已实测构造通过且官方权重仍 strict 命中** | 低 | ✅ 已验证 |
| **8** | wandb 必填 | `wandb_entity/project/group/exp_name` 都是 `your_*` 占位 | 填真实值或离线模式 | 低 | ⚠️ 待定 |
| **9** | PRoPE 网格会随分辨率变，但**无硬编码** | `patches_x = width//(patch*2)`，224 时 28×28，448 时 56×56 | 无需改代码 | 无 | ✅ 已验证 |

#### 2.6.3 与 MVP 路线的本质差异（这是真正的决策点，不是技术细节）

| 维度 | MVP 路线（本实验原设计） | FineSplat 原生路线 |
|---|---|---|
| 模型类 | `mvp.MVPModel`（162 张量） | `TwoExpertModel`（**914 张量**，含 `pose_regressor` 686 项） |
| 代码库 | MVP 仓 | **2Xplat 仓**（FineSplat 只是配置+Stage-2） |
| 起点权重 | `mvp.pt`（需切片 `1984→1472` 降 opacity） | **官方 224，`strict=True` 零转换** ✅ |
| patch / gpp | 8 / 64（像素对齐） | **4 / 4**（`gaussians_per_patch: 4`，stride 2px） |
| group_size / opacity_degree | 4 → 需改 2 / 2 → 需降 0 | **2 / 0，原生匹配** ✅ |
| 每视角高斯（448²） | 200,704（=56²×64） | **125,440**（=56²×4×4，`gpp=4`） |
| 位姿来源 | 外部 raymap 输入 | **DA3-Giant 内部预测**（`pose_regressor`） |
| 训练入口成熟度 | 已验证（1-a/1-b/1-c 跑通） | **未在本仓验证过**，配置现成但无实测记录 |
| 与 Stage-2 衔接 | 无（产品不投 Stage-2） | **原生支持**（官方主线） |

**最重要的两条**：

1. **官方 224 的优势（group=2 / opacity_degree=0 / patch=4+gpp=4）是真实的**，
   而且和 `stage1.yaml` 逐字一致——这条路在「配方原生性」上确实优于 `mvp.pt`
   （后者要切 `1984→1472`、把 `group_size` 4 改 2）。
2. **但它换了模型类和代码库**。本实验文档 §3~§7 的评测口径、50 号改造、
   `mvp/_prep.py` 预处理移植、9 号权重转换脚本**全部作废**，需要按 `TwoExpertModel`
   重做。这不是成本估算问题，是**另一个实验**。

#### 2.6.4 若领导坚持，最短可执行路径（按依赖排序）

| 步 | 动作 | 前置 | 预估 |
|---|---|---|---|
| 0 | 建 `appearance_backbone.pt` 空占位 + `ln -sf da3_giant.safetensors` | 无 | ✅ 已完成 |
| 1 | strict=True 校验官方 224 命中 914/914 | 步 0 | ✅ 已完成 |
| 2 | 等 960P 转换完成（当前 4521/10347） | — | ~17h |
| 3 | 写 960P 清单（10347 行，指向 `dl3dv_960_fs`） | 步 2 | 分钟级 |
| 4 | 复制 `stage1.yaml` → `exp448_p4_10v.yaml`，改 5 处（见阻断点 7） | 无 | 分钟级 |
| 5 | 200 步冒烟：验证 `resume_ckpt` 生效（打印 `Loaded 2Xplat checkpoint` + step 从 5000 起）+ 显存/步速 | 步 3、4 | ~0.5h |
| 6 | 5K 阶段验收 → 85K 正式 | 步 5 | 待实测 |

**⚠️ 步 5 的验收口径**：`load_ckpt` 的 `strict=False` 与 `auto_resume_job` 是两条
独立路径。`resume_ckpt` 走后者（`train.py:259-266`），若它**静默失败**会从 step 0
随机重训而看不出异常。必须同时看三处：① 日志有 `Loaded 2Xplat checkpoint`；
② 起始 step 是 5000 而非 0；③ 首个 loss 明显低于随机初始化。

#### 2.6.5 尚未验证的风险（不得当成已通过）

| 风险 | 为什么没验证 | 怎么验 |
|---|---|---|
| 2Xplat 训练入口在本机环境能否真跑起来（依赖、`init_config`、`api_keys.yaml`） | 只做了 CPU 构造+加载，**没跑 DV 训练循环** | 步 5 冒烟 |
| 448²/10v 的真实显存峰值 | 无实测 | 步 5 冒烟 |
| `125,440` 高斯/视角（gpp=4）够不够表达 448² 细节 | 高斯数只有 MVP 路线的 **62.5%**（125440 vs 200704） | 5K 验收看 PSNR |
| DA3 在位姿上的增益/损失 | 官方主线用 DA3，但本实验原本固定外部位姿 | 需要独立对照 |

### 2.2 形状证据（实测，非推断）

`image_tokenizer` 的第一层是 `nn.Linear(in_channels × patch², dim1)`
（服务器 `MVP/model/mvp.py:320-330`，本机同源）。`in_channels=12`（raymap 9 + image 3）：

| patch | Linear 输入维度 | 实测权重形状 |
|---|---|---|
| 4 | 12 × 4² = **192** | 1-a/1-b/1-c 三段均为 `(256, 192)` |
| 8 | 12 × 8² = **768** | `mvp.pt` 实测 `(256, 768)` |

**`load_state_dict` 对 `nn.Linear` 的形状不匹配是硬报错**（`size mismatch for
image_tokenizer.1.weight`），不是「效果会差一点」。

**但这只证明「不能原样加载」，不证明「不能迁移」。** 跨 patch 转换有两条路（都可行）：

| 方案 | 做法 | 代价 |
|---|---|---|
| a | 把 192 维按 4 个 patch 位置拼成 768 维（等价 4×4 子块求平均后投影） | 第一步就抹掉 patch=8 的大感受野优势；引入未经训练的新映射 |
| b | 768 维随机初始化，只保留 LayerNorm | tokenizer 等于从头训 |

**本实验明确不做这件事**（用户 2026-12-10 确认）。理由：FineSplat 三段与本实验在
**patch、分辨率、视角数、模型类、预处理**五处都不同，转换 tokenizer 只解决第一处，
另四处仍要重新适应；而 `mvp.pt` 现成、形状完全匹配、还是官方 Stage-1 产物。
**收益是部分保留，成本是重写转换代码 + 引入未知行为。**

> 报告措辞统一为：**「本实验选择不转换 tokenizer，直接使用 MVP 官方 patch=8 权重」**，
> 不写「只能」「无法」「物理上不可能」。

### 2.3 `mvp.pt` 的训练配方可从高斯头反推（证明它就该用 patch=8）

实测 `mvp.pt` 的 `gaussian_decoder.1.weight` = **(1984, 1024)**。分解：

```
1984 = 64 × 31
  64 = 8²                                    → patch_size = 8  ✓ 与目标一致
  31 = 3(xyz) + 12(SH1 颜色) + 3(scale) + 4(rot) + 9(opacity)
       3    = xyz 三通道（per-pixel 布局，非 depth+offset）✓ 与目标一致
       12   = color_dim，sh_degree 1 → 3×(1+1)²       ✓ 与目标一致
       9    = opacity_dim，opacity_degree 2 → (2+1)²  ✗ 与目标（0 → 1）不同
```

校验：`mvp.MVPModel` 的 `gaussian_decoder` 定义（`mvp.py:312-318`）是
`(patch_size²) × (3 + color_dim + 3 + 4 + opacity_dim)`，代入
`patch_size=8, color_dim=12, opacity_dim=9` → `64 × 31 = 1984` ✓ 完全吻合。

对照服务器 `MVP/configs/train_stage1.yaml`：

```yaml
patch_size: 8
group_size: 4
sh_degree: 1
opacity_degree: 2        # ← 与本实验唯一的"阶数"差异
scale_bias: -6.9
opacity_bias: -2.0
resize_h: 270            # ← 训练时的分辨率
square_crop: false
```

**所以 `mvp.pt` 与本实验目标配置的差异是五处，不是三处**：

| # | 差异 | `mvp.pt` | 本实验 | 性质与处理 |
|---|---|---|---|---|
| 1 | **输入分辨率** | `resize_h: 270` | 448 | **主变量**（`square_crop` 同时变，见 5） |
| 2 | **视角数** | `num_input_frames: 32` / `num_target_frames: 12` | 10 / 10 | **主变量**（产品口径），见 §3 |
| 3 | **`group_size`** | 4 | **2** | **被迫附带**：10 不能被 4 整除（`mvp.py:408` 的 `rearrange(g=v//group_size)`） |
| 4 | **`opacity_degree`** | 2（9 系数） | 0（1 系数） | 附带，真实信息损失，见 §2.5 |
| 5 | **`square_crop`** | `false`（270×480 直接拉伸） | `true`（cover + 中心裁） | 附带，**图像与内参口径都变**，见 §4.3 |

只有第 1 项是分辨率。**报告不得把全部增益归因于分辨率**——`group_size` 4→2
本身就有实测影响（`mvp/README.md:65-71`：同权重只改 gs，10 视角 gs1 26.897 /
gs2 25.394 / gs5 24.220，**摆动 2.7 dB**），这一项不能省略不提。

**坐标表示不需要转换**——`mvp.pt` 是 per-pixel xyz 布局，本实验也走 per-pixel xyz
（`mvp.MVPModel`），两者一致。理由见 §2.4。

**主干（stage1/2/3 transformer、dpt_head、merge/resize block）与 SH 颜色阶数、patch 尺寸
全部一致，可直接复用。** 这比从 1-a/1-b 起要接近得多——后者连 tokenizer 都对不上。

### 2.4 模型类该怎么选：`mvp.MVPModel`，不是 `mvp_offset.MVPModel`

**这一点与之前的 gpp16 消融相反，必须写清。**

| 模型类 | 高斯头布局 | `gaussians_per_patch` 来源 | 本实验能否用 |
|---|---|---|---|
| `model.mvp.MVPModel`（MVP 官方） | **per-pixel xyz 3 通道** | 由 `patch_size²` 隐式决定（8² = 64） | ✅ **用这个** |
| `model.mvp_offset.MVPModel`（FineSplat 1-b） | depth 1 + offset 2 | 显式配置项，`gaussian_side=sqrt(gpp)` | ❌ 会引入额外改动 |

理由：

1. **`mvp.pt` 的 1984 行是 per-pixel xyz 布局**（`31 = 3 xyz + ...`），与
   `mvp.MVPModel` 的 `gaussian_decoder` 定义（`mvp.py:312-318`：
   `(patch_size²) × (3 + color_dim + 3 + 4 + opacity_dim)`）天然一致。
2. **`mvp.MVPModel` 里没有 `gaussians_per_patch` 这个键**——`gaussian_decoder` 输出
   维度写死 `patch_size²`（`mvp.py:312-318`），配合 `align_to_pixel: true`
   永远是「每像素 1 个高斯」。所以「patch=8」自动就是「每 patch 64 个」，
   **同一个事实的两种写法，不构成独立变量**，也**不需要做任何头转换**（除了 opacity 9→1）。
3. 用 `mvp_offset` 反而要多做一次 xyz→depth 的降维，而这一步**没有收益**
   ——本实验不是在测 offset 参数化的价值。

> **与 gpp16 消融的区别（v3 重写，v2 这段算错了）**：
>
> | 臂 | 模型类 | patch | gpp | stride | 每像素 |
> |---|---|---|---|---|---|
> | 1-a | `mvp.MVPModel` | 4 | 16（=4²，隐式） | 1 px | **1.0** |
> | gpp16 消融 | `mvp_offset` | 4 | 16 | **1 px** | **1.0** |
> | 1-b | `mvp_offset` | 4 | 4 | 2 px | **0.25** |
>
> **v2 写「gpp16 消融是 stride=2、每像素 0.25」是错的**——`side = sqrt(16) = 4`，
> `stride = 4 // 4 = 1`，密度仍是 1.0。**gpp16 消融与 1-a 的密度完全相同**，
> 那次的变量是「模型类（offset 参数化）+ SH1」，不是密度。
>
> 用 `mvp_offset` 的真正理由是：**1-b 的 gpp=4（stride=2px 稀疏子网格）只能在
> offset 类里表达**，而 gpp16 消融为了与 1-b 可比（同起点、同模型类）也跟着用了 offset 类。

**因此本实验相对 `mvp.pt` 的高斯头改动只有一处：opacity 9 行 → 1 行。**
（`gpp` 写不写都不影响——`mvp.MVPModel` 根本不读这个键。）

### 2.5 opacity 降阶：一次真实的信息损失，必须声明

```
mvp.pt 的 31 维/高斯：
  [0:3]   xyz           → 原样保留（3 行）
  [3:15]  SH1 颜色      → 原样保留（12 行）
  [15:18] scale         → 原样保留（3 行）
  [18:22] rotation      → 原样保留（4 行）
  [22:31] opacity SH2   → 只取 [22:23]（DC 分量），丢弃 8 个高阶系数
→ 23 维/高斯 × 64 = 1472 行
```

**依据（DC 顺序）**：`spherical_harmonics_opacity`（服务器 `MVP/model/mvp.py`）
断言 `(degrees_to_use+1)² <= coeffs.shape[-2]`，取前 `(deg+1)²` 个系数。
`degrees_to_use=0` 时只用第 0 个，即 DC 分量在 **index 0**。所以
`coeffs[..., 0:1, :]` 就是合法降阶。

**这次损失意味着什么（报告必须写）**：`mvp.pt` 学到的是「不透明度随观察角变化」，
降成 SH0 后变成**视角无关的不透明度**。对 3DGS 而言这是常见的简化（1-b/1-c 就是
`opacity_degree=0`），但它确实丢掉了掠射角下的通透感。

**`mvp.pt` 顶层只有一个键：`ema`。** 服务器实测 `list(ck) == ['ema']`（162 个张量），
没有 `model`、没有 `optimizer`、没有步数。这对 9 号脚本有直接影响：

- 落盘必须产出 `{"model":..., "ema":...}` 两份（训练读 `model`、50 号评测读 `ema`），
  而源头只有一份 → **把 EMA 权重复制成两份**，并在 `.meta.json` 里写
  `ema_copied_to_model: true` 留痕。语义是「以 EMA 权重作初始化」，无信息损失。
- ⚠️ 9 号脚本初版写成 `payload = {"model": new["model"], ...}`，对这份文件
  直接 `KeyError: 'model'`。**已在服务器真跑时暴露并修复**（抽成 `build_payload`
  纯函数 + 补单测覆盖四种容器）。

### 2.5.1 「只有 `ema`」到底有没有影响？——**没有，已实测到逐位**

这是领导最可能追问的一句，必须能当场答。分两层：

**① 只有 `ema` 反而更好，不是更差。** EMA（指数滑动平均）权重是训练全程的滑动平均，
按惯例**质量优于或等于**同 step 的瞬时权重（`train_stage3.py` 存盘时 `model` 与 `ema`
各存一份，正是为了让评测用 `ema`）。50 号评测器 `check_ckpt_against` 读的就是 `ema`。
所以「以 EMA 作初始化」在语义上是**取更好的那份**，不是降级。
**要注意的只有一点：它是 stage1 末的 EMA，不是「最优 step 的 EMA」**——这个差异与
「只有 ema」无关，任何 checkpoint 作起点都同样存在，已由 §3.2.1 的前 5K 适应期判定覆盖。

**② `mvp.pt` 的 162 个张量是不是「只有一部分权重」？——不是，是完整主干。**

用真实的 `MVPModel(cfg)` 构建后逐键对比（服务器实测，`configs/train_stage1.yaml`）：

| 项 | 数 | 结论 |
|---|---|---|
| 模型总键数（含 loss） | 228 | |
| `ema` 提供 | 162 | |
| 模型需要但 `ema` 没有 | **66** | **全部在 `loss_computer`**（VGG19 perceptual loss） |
| `ema` 有但模型不要 | 0 | 无冗余 |
| 形状不匹配 | 0 | 完全对得上 |

11 个主干模块**逐个 100% 覆盖**：

```
stage1 16/16  stage2 32/32  stage3 64/64  dpt_head 37/37
image_tokenizer 2/2  gaussian_decoder 2/2
merge_block1 2/2  resize_block1 2/2  merge_block2 2/2  resize_block2 2/2
```

**那 66 个 `loss_computer` 键为什么不在 checkpoint 里？因为它们本来就不该在。**
`model/loss.py:37-66`：VGG19 权重从**外部 `.mat` 文件**（`imagenet-vgg-verydeep-19.mat`，
服务器上 511 MiB、`Sep 30 2016` 的原始文件）读入，并以
`nn.Parameter(..., requires_grad=False)` **冻结**写入。它是固定常量的损失函数部件，
不参与训练、不需要被 checkpoint 保存。服务器上该 `.mat` 已在位。

**③ 会不会被静默随机初始化成垃圾？——不会，`strict=False` 之后逐位验证过。**

`training_utils.py:118` 用 `load_state_dict(..., strict=False)`，所以缺这 66 个键
**不报错**。这正是需要警惕的地方——`strict=False` 也能掩盖真正的缺失。实测：

```
load_state_dict(ema, strict=False)
  missing_keys = 66（全为 loss_computer.*）
  unexpected_keys = 0
  ema 的 162 个键载入后与 ema 逐位一致: 0 个不一致  ✅
```

**这 162 个键全部逐位相同，说明主干确实吃进了权重**；66 个 loss 键保持构造时的值
（`.mat` 里的冻结 VGG），不会变成随机数。

> **一句话答领导**：「`mvp.pt` 只存了模型主干（162 个张量，11 个模块全覆盖），
> 损失函数里那份 VGG19 是冻结的第三方权重，按设计就不进 checkpoint，从 `.mat`
> 单独加载。实测载入后主干 162 个键逐位一致、0 个意外键、0 个形状不匹配。」
>
> **⚠️ 唯一需要盯的**：`strict=False` 下若换成别的权重文件，缺关键键也不会报错。
> 所以 43/44 号的 preflight 已改为**只放行 `loss_computer.*` 前缀**的 missing，
> 出现任何其它前缀即 `LOAD_ASSERT_FAIL` 并终止作业。
>
> **这条断言本身也踩过一个坑**（记下来免得再犯）：抽取 `missing_keys=[...]` 时
> 用 `sed 's/.*missing_keys=\[\(.*\)\].*/\1/p'` **贪婪匹配会把后面的
> `unexpected_keys=[]` 一起吃进来**，导致「全是 loss_computer」也被判 FAIL。
> 必须用 `[^]]*` 非贪婪。已用 4 个场景（全 loss / 缺 gaussian_decoder /
> 缺 stage3 / 空 missing）喂真脚本片段验证，判定全部正确。

**降阶的实际信息损失可以量化，且比直觉小得多**（服务器实测 `mvp.pt` ema 权重）：

| 量 | 实测值 | 说明 |
|---|---|---|
| `mean|DC|` | 0.1515 | 单个 DC 系数的平均绝对值 |
| `mean|HIGH|` | 0.0678 | 8 个高阶系数**各自的**平均绝对值 |
| 单系数比 | DC 是每个高阶的 **2.24×** | 按均值比，DC 明显占优 |
| **求和口径** | 高阶占总 opacity L1 的 **78.2%** | ⚠️ **这是假象**：8 个系数对 1 个，求和自然放大 8 倍 |
| 每高斯高阶 L2 范数 | mean 0.242 / p99 0.713 / max 1.158 | |
| **α 最大变化**（8 个系数全部同向落在基函数峰值 1.09 上，**物理上不可达**） | mean 0.011 / p99 0.028 / **max 0.043** | **无一个高斯 > 0.05** |

结论：**「丢掉 78.2% 的 opacity 能量」这句话不能直接用**——它是 8:1 求和比的产物。
按 α 的实际影响算，即使取不可达的最坏同向叠加，α 变化上界也只有 0.043，
没有任何高斯超过 0.05。**这为 `opacity_degree=0` 提供了量化依据，而不是一句「常见简化」。**

（α 口径：`α = sigmoid(0.2821 × (dc + bias))`，bias 加在 SH **DC** 上而不是
sigmoid 之前，bias=-2 → α≈0.363，不是 sigmoid(-2)=0.119。已单测锁死。）

**⚠️ 但「转换写没写对」不能用 PSNR 判断。** 初稿写「step-0 PSNR 低于某阈值即
说明转换或 bias 有问题」——**这不可靠**：降阶损失、分辨率变化、视角数变化、
`square_crop` 变化、`group_size` 变化全都会让 PSNR 掉，无法从最终 PSNR 反推
转换正确性。**正确做法是等价性测试**，见 §6.1。

### 2.6 为什么不做 FineSplat → patch=8 的转换（领导可能追问）

技术上能强行做，但**不该做**。三种做法都不成立：

| 做法 | 问题 |
|---|---|
| 192 维权重复制 4 份再除 4 | 等于「假装 patch=8，实际仍是 patch=4 行为」，白丢增大感受野的意义 |
| 768 维随机初始化，只保留 LayerNorm | 等于从头训 tokenizer（12 通道 ray+image 输入层），85K 步未必训得动 |
| 用 4 个子块做外积/插值 | 无先验依据，属于发明新方法，不在本实验范围 |

**更根本的理由**：FineSplat 三段是 **patch=4 / 224² / 桶式视角**，与本实验的
**patch=8 / 448² / 10 视角**在**三处**都不同。转换 tokenizer 只解决第一处，
另两处照样要重新适应。**收益是部分保留，成本是重写转换代码 + 引入未知行为，
而 `mvp.pt` 是现成的形状完全匹配的权重。**

---


---

## 6. 转换正确性怎么验（**初稿的方法不可靠，已重写**）

### 6.1 等价性测试：这是唯一能证明「转换写对了」的手段

**先说初稿错在哪。** 初稿用「step-0 PSNR 是否低于 15/12 dB」判断转换正确性。
**这个判据无法成立**，因为同时有五个因素会让 PSNR 下降：

| 因素 | 影响 |
|---|---|
| opacity 9→1 降阶 | 真实信息损失 |
| 分辨率 270 → 448（配合 `square_crop` 从 false 改 true） | 裁剪区域变化 |
| 视角 32/12 → 10/10 | 聚合行为变化 |
| `group_size` 4 → 2 | 实测可摆动 2.7 dB |
| 训练/评测预处理不一致（§4.3） | 系统性偏移 |

**从最终 PSNR 反推转换对错，等于用五个未知数解一个方程。**

**正确做法：构造一个「应当逐位等价」的比较。**

```
参考模型 R：mvp.MVPModel，opacity_degree=2（原配方）
           权重 = mvp.pt 原样
           但把 8 个高阶 opacity 系数**手动置零**（opacity[..., 1:9] = 0）
           → 此时模型行为上等价于 SH0（因为高阶基函数乘以 0）

转换模型 T：mvp.MVPModel，opacity_degree=0
           权重 = mvp.pt 经转换（取 opacity[..., 0:1]）
           其余权重逐位相同

判定：同一输入图、同一相机、同一配置下
     |R.render - T.render|.max() < 1e-5   （fp32 容差）
     PSNR(R, T) > 60 dB
```

**为什么这能证明：** SH 在 `degree=0` 时只保留 `bases[..., 0] = 0.2820948`，
即 `opacity_used = 0.2820948 × (dc + bias)`。参考模型把高阶系数置零后，
`spherical_harmonics_opacity(deg=2, dirs, coeffs)` 的结果是
`0.2820948 × (dc+bias) + Σ(高阶基 × 0) = 0.2820948 × (dc+bias)`，
**与度数 0 完全相等**。所以两者的渲染必须逐位一致（差只来自浮点求和顺序）。

**若不一致（>1e-5），说明转换写错了**——比如切片错位、bias 加在了错误的通道、
或者 rearrange 的 `c/d` 维度换错了。**这是可判定的，而 PSNR 阈值不可判定。**

**实施**（不进训练，纯前向）：
1. 单卡载入 `mvp.pt` 建 `R`（`opacity_degree=2`），跑一次前向存 `render_R`
2. 转换权重建 `T`（`opacity_degree=0`），跑同一输入存 `render_T`
3. 断言 `max|R-T| < 1e-5`，同时断言两边 opacity 通道的有效值一致
4. 用 3~5 个场景、各 2~3 组视角重复

**这一步通过后，「转换正确」才被证明。** 后续 PSNR 高低只反映降阶损失与配方差异，
不再是「转换 bug」的嫌疑对象。

### 6.2 opacity_bias 的数值：初稿算错，必须改

**初稿写 `sigmoid(-2.0) ≈ 0.119`，这是错的。** 核 `MVP/model/mvp.py:464-466`：

```python
# opacity bias only for the sh0 component
opacity[..., 0] = opacity[..., 0] + self.config.model.gaussians.opacity_bias
```

**bias 加在 SH 的 DC 系数上**，不是加在 sigmoid 前的 logit 上。真实链路是：

```
alpha = sigmoid( Σ_k bases_k · coeffs_k )
      = sigmoid( 0.2820948 × (dc_pred + bias) )     ← degree=0 时
```

所以「预测 DC = 0」时的初始 α 是 `sigmoid(0.2820948 × (-2.0))`：

| bias | 真实初始 α（DC=0） | 初稿错误算法 `sigmoid(bias)` | 差 |
|---|---|---|---|
| **-2.0**（`mvp.pt` 原配方） | **0.363** | 0.119 | **3.0×** |
| +4.0（1-b 用） | **0.756** | 0.982 | 0.77× |

> **v3 修正**：v2 这张表里还有一行 `-6.9（scale_bias） | 0.125`，**已删**。
> `scale_bias` 走的是**指数变换**（`mvp.py:463` `scale = (scale + scale_bias).clamp(...)`
> 后由渲染器 `scale.exp()`，见 `mvp.py:335` `scale = scale.exp()`），
> **与 sigmoid 无关**，把它放进这张表是概念混淆。

**所以初稿的整个「近透明 / 近不透明」论证作废。** 正确表述：

- `opacity_bias=-2.0` 且预测 DC=0 时，初始 α ≈ **0.36**，是中等透明，**不过曝也不全透明**
- **但真实权重里 `dc_pred` 不是 0**——`mvp.pt` 训过 100K+ 步，它学到的 DC 是任意实数
- 因此 **step-0 的 α 分布必须实测**（统计转换后 `(dc+bias)×0.2821` 经 sigmoid 的
  分位数），不能靠初始值推理

**「64 层叠加」这个说法也不成立。** 64 是**每 patch 的高斯数**（= 8² 像素），
沿一条视线的实际叠加层数取决于场景深度与高斯尺度，**与 64 没有直接关系**。
初稿用「64 层」论证过曝风险，属于混淆了「空间密度」与「视线方向层数」。

### 6.3 定性检查（**v2 的 `[0,1]` 硬门会误杀正常模型，已降级为诊断项**）

等价性测试通过后，再做几项廉价检查，**全部是诊断项，不作硬门**：

| 检查 | 性质 | 判据 / 读法 | 若异常说明 |
|---|---|---|---|
| `render` 无 NaN/Inf | **硬门** | 必须通过 | 数值溢出（scale/depth 问题），必须停 |
| `render` 值域 | **诊断项** | 记录 `min/max/p1/p99`、超出 `[0,1]` 的比例 | **不设硬门**，见下 |
| 逐场景 `psnr vs flat_baseline` | **诊断项** | 报差值，不设「必须高于」 | 低于均值填充是**强提示**，但不是判决 |

**为什么删掉 `[0,1]` 硬门：** v2 写「渲染器已 clamp」，这是错的。
核 `MVP/model/mvp.py:484-499`（训练分支）：`GaussianRenderer.apply(...)` 返回的
`renderings` 直接进 `loss_computer`，**没有 clamp**；`clamp(0,1)` 只出现在
`:654` 的 **inference 分支**。颜色分支本身也只做下限截断。
所以**原始 render 完全可能 >1**（尤其高斯叠加密集时），用 `[0,1]` 当硬门会误杀。

**正确做法**：评分时统一用 `clamp(0,1)` 之后的图（`50_eval_context_fit.py` 的
`render_split` 已经是这个口径），**原始值只用来诊断**。若越界比例 >5%，
说明 scale 或 opacity 偏大，值得看一眼，但不构成停止理由。

**「低于 flat 就说明模型完全没工作」也要改成提示。** 低于均值填充可能来自：
训练还不够、opacity 全透明、深度塌陷、或该场景本身极难。**它是线索，不是结论。**

**`opacity_bias` / `scale_bias` 取 `mvp.pt` 原值（-2.0 / -6.9）**，理由不变：
它们是配 patch=8 + per-pixel 布局调的，与本实验这两项一致。
**但「一致」不等于「最优」**——若 5K 阶段验收发现渲染系统性偏暗/偏亮，
再考虑调 bias，且必须作为独立变更记录。

**实施**：等价性测试与定性检查都不需要训练，单卡 30 分钟内可跑完。
可复用 `50_eval_context_fit.py`（改造后支持 10 视角，见 §7），也可写一个最小前向脚本。

---


---

## 7. 评测：10 视角自一致口径（需要新增 fixture）

### 7.1 现状：10 视角目前跑不了（已实测）

服务器上只有三个 fixture：

```
/data/00950754/repos/FineSplat/src/data/DL3DV/
  eval_ctx6_tgt8.json    ctx=6  tgt=8  maxidx=49    140 场景
  eval_ctx12_tgt8.json   ctx=12 tgt=8  maxidx=99    140 场景
  eval_ctx24_tgt8.json   ctx=24 tgt=8  maxidx=149   140 场景
  ↑ 没有 eval_ctx10
```

而 `50_eval_context_fit.py:233` 的 `--views` 是 `choices=[6, 12, 24]`，
第 301 行直接 `open("eval_ctx%d_tgt8.json" % views)`。**10 视角 → FileNotFoundError。**

### 7.2 结论纠偏：50 号**不能**直接用来评自一致（初稿判断有误）

初稿说「50 号原生支持 `in_idx == out_idx`，所以能用」。**这是只看了 `render_split`
内部，没看外层循环。** 两处硬阻断：

**阻断 1：`50_eval_context_fit.py:331-333` 明确拒绝交集**

```python
if set(ctx) & set(tgt):
    skipped.append((sid, "ctx∩tgt not empty"))
    continue                      # ← 整个场景被跳过
```

**你的 fixture 若设 `tgt10 = ctx10`，则 100% 场景命中这一条，全部跳过**，
最后落到 `:372` 的 `ERROR: 没有一个场景可评`。**所以「只改 choices 和文件名」
是跑不起来的**——初稿的执行清单在这里是错的。

**阻断 2：即使绕过跳过，`ctx - tgt` 差值也失效**

`:359` 的 `gap = d_c["psnr_mean"] - d_t["psnr_mean"]` 是用来定位「自重建 vs 留出」
的差距。**两者人为设成同一组后，gap ≡ 0，这个诊断项彻底没用**，
summary 里的 `ctx_minus_tgt_db` 会变成恒 0 的噪声列。

### 7.3 正确的改造方式：加显式 `--self-consistency` 模式

**不是取消交集检查，而是把它变成模式分支：**

| 模式 | 参数 | 交集要求 | tgt 来源 |
|---|---|---|---|
| **held-out**（现有，默认） | 不加参数 | **必须为空**（保留 `:331` 断言） | fixture 的 `target` |
| **self-consistency**（新增） | `--self-consistency` | **必须完全相同**（新断言 `set(ctx) == set(tgt)`） | **直接用 `ctx`，忽略 fixture 的 target** |

**改动点（4 处，都在 50 号内部，不碰主评测器）：**

| 位置 | 现状 | 改为 |
|---|---|---|
| `:232-233` | `choices=[6,12,24]` | 去掉 `choices`（或加 `10`），新增 `--self-consistency` 开关 |
| `:301` | 固定 `eval_ctx%d_tgt8.json` | `--fixture` 参数显式传路径；自一致模式用 `eval_ctx10_self.json` |
| `:326-333` | 无条件拒绝交集 | `if self_consistency: assert set(ctx)==set(tgt)` else 原断言 |
| `:352-369` | 两种模式都渲染 tgt 并算 gap | 自一致模式下**不再渲染第二个 split**（浪费一倍时间），直接 `d_t = d_c`，`gap` 置 `None` 并在 summary 标 `"gap_valid": false` |

**这样 held-out 模式的原有语义完全不变**（回归风险可控），自一致是独立分支。

**报告口径**：自一致模式只报 `ctx_psnr_mean` 与 `flat_baseline`，
**不报 `ctx_minus_tgt_db`**（人为 0，无意义）。

**官方评测协议的偏离声明**：`evaluate_stage1_native.py` 强制的「ctx ∩ tgt = ∅」
是官方协议。本实验主动偏离，**报告里必须写**：「本实验采用自重建口径
（target ≡ context），PSNR 不可与官方 held-out 数字对比」。
这不是偷偷改标准——它是另一个任务（重建 vs 泛化）。

### 7.4 判定规则（预先冻结，**初稿的归因逻辑有缺陷，已改**）

**初稿的问题**：只比「85K 优于 step-0」和「85K 优于 mvp.pt 零样本」，就宣称
「证明 448² 有收益」。**这不成立**——恢复 opacity 降阶损失、适应新数据分布、
适应 10 视角与 `group_size=2`、`square_crop` 变化，**每一项都会贡献增益**。
你无法从一个单臂实验里分离出「分辨率的贡献」。

**必须二选一：**

**选项 A（推荐，成本不变）：把目标收窄，不做归因**

把本实验定位为「**448² + 10 视角 + opacity 降阶这套配置，续训是否可行、是否有收益**」，
**不声称「高分辨率带来 X dB」**。判定表：

| 判据 | 阈值 | 说明 |
|---|---|---|
| 转换等价性（§6.1） | `max|R-T| < 1e-5` | **硬门**，不过不训练 |
| 5K 阶段验收 | 逐场景配对增益中位数 > 0 | 未通过则暂停诊断（§3.2） |
| 85K vs step-0 | `ctx_psnr_mean` 提升 ≥ 3 dB【推测，待 step-0 实测后定】 | 证明训练有效 |
| 85K vs `mvp.pt` 零样本（同 448²/10v 口径） | 提升 > 0 | 证明续训有净增益 |
| 与 1-a/1-b | **不比较、不判定** | 体系不同 |

**选项 B（要归因则必须加对照臂，+1 次训练）**

**⚠️ v2 这里有个自相矛盾（v3 修正）**：v2 说「只差分辨率的对照臂」，同时又写
「448²/8 与 224²/4 的 token 数相同」——**后者意味着 patch 也要变，那就不止差分辨率**。
而且 patch 4→8 会引入 tokenizer 迁移问题（§2.2），彻底破坏单变量。

**正确做法：对照臂保持 `patch_size=8`，只改画幅。**

| 项 | 本实验 | 224² 对照臂 |
|---|---|---|
| 画幅 | 448×448 | **224×224** |
| `patch_size` | 8 | **8**（不变） |
| token 数/视角 | 56² = 3136 | **28² = 784**（4 倍少） |
| 每视角高斯 | 200,704 | 50,176 |
| `opacity_degree` / `group_size` / 视角数 | 0 / 2 / 10 | 同 |
| 有效 batch | 同 | 同 |
| 步数 | 85K | **85K（同）** |

**配平方式的正确表述（v2 写反了）：**

- **同步数 + 同有效 batch = 匹配「样本量」**。这是本实验该选的口径——
  因为要回答的是「同样的训练量下，画幅的影响」，不是「同样的 GPU 小时」。
- **匹配「算力预算」才需要 448 臂少跑步数**（因为 448² 每步更贵）。
  v2 写「按样本数配平需要 224 臂多跑步数」是**反的**：按样本数配平就是两者同步数；
  若 224 臂多跑，那是在**凑等算力**（224 每步便宜，多跑几步才能烧掉同样的 GPU 小时）。

**建议：本轮只做 A。** 把 B 列为「若 A 通过后，是否需要归因」的下一个决策，
并写明它需要额外 1 次训练（224² + patch8 臂，token 数 1/4，预估 30~50h）。

**必报的一列**：`flat_baseline_psnr`（均值填充基线，50 号 `:210` 每个场景都算）。

> **⚠️ v2 说它「跨场景、跨分辨率可比，比绝对 PSNR 稳」——这句话要削弱。**
> flat 基线是目标图的逐通道均值，**它本身受图像方差影响**；不同场景的 flat 值
> 可以差很多，跨分辨率时下采样也会改变方差。**正确说法**：flat 基线与目标图内容
> 强相关，是「该场景/该画幅下最低有效线」，**用于判断模型是否低于无信息基线**，
> 不宜当作跨场景、跨画幅的统一标尺。主指标仍是 PSNR 本身，配对差值才是判定依据。

**逐场景配对报告**：不能只报均值。必须出「每场景 85K − step-0」的配对差值表与胜率
（31 个场景里赢几个），参照 1-a 的做法（`LOCAL_EVAL.md` 的 31/31 场景提升）。

### 7.5 评测哪些步

| 步 | 用途 |
|---|---|
| 0 | §6.1 等价性 + §6.3 定性检查 |
| **5K** | **§3.2 阶段验收（关键门）** |
| 20K / 40K / 60K | 趋势 |
| 80K / 85K | 判定档 |

**5K 通过后不再逐档停机，让 watchdog 增量评。**

**⚠️ 场景完整性：v2 留了绕过口子，v3 封死。**

v2 写「`n_skipped == 0`（或所有 skip 原因都属于『该场景本就缺 json』）」——
**这第二个分支就是漏洞**：只要缺 json，场景就能被静默剔除，评测集悄悄缩水，
而不同步数之间缩水的集合还不同，均值不可比。

**正确做法（三步，缺一不可）：**

1. **冻结前处理缺失**：在生成 fixture 阶段，把「缺 json / 缺帧 / 缺图」的场景
   **逐个列出并修好**（重新转换或换场景）。不能留到评测阶段再跳过。
2. **冻结时命名并锁定场景集**：把最终场景列表写成 `exp448_eval_scenes.txt`，
   落盘 SHA256。**这份清单一旦冻结，任何步数的评测都必须跑完同样的集合。**
3. **评测后断言**：
   ```
   assert n_skipped == 0
   assert set(实际评的场景) == set(exp448_eval_scenes.txt)
   assert n_scenes == len(exp448_eval_scenes.txt)
   ```
   任一不成立 → 这次评测结果**不得进入对比表**。

**若确实只能评子集**（例如某些场景 960P 转换失败），必须**预先**把这个子集
命名冻结（如 `exp448_eval_subset_v1.txt`），并在报告里写清「本实验评测集为
N 个场景的子集，与 monitor31 不完全相同」，**不能默默按实际跑成功的算**。

**⚠️ 50 号的汇总与 verdict 必须一起改（v2 只改了循环内 `gap=None`，不够）。**

v2 说「自一致模式下令 `gap=None`」——但 `50_eval_context_fit.py:417-428` 的
**汇总段仍会重算 `gap = ctx_p - tgt_p` 并给出三种 verdict**：

```python
gap = ctx_p - tgt_p                                       # :417
if ctx_p - ctx_f < 1.0:        verdict = "A-强：..."      # :422
elif gap > 3.0:                verdict = "B：context 明显好于 target..."  # :424
else:                          verdict = "两者接近（+%.2f dB）→ 偏 A..."  # :426
```

自一致下 `ctx_p == tgt_p`，所以必然落到 `:426` 的「两者接近 +0.000 dB」，
**这个 verdict 是无意义的常数**，而且 `:424/:426` 的 `%.2f` 格式化遇到 `None` 会
`TypeError`（若真把 gap 设 None）。

**改动必须包含：**

| 位置 | 改动 |
|---|---|
| `:395` | `ctx_minus_tgt_db` 在自一致模式下写 `None`（不是 0） |
| `:403-404` | `note` 文案改成「自一致模式，gap 不适用」 |
| `:414-416` | 打印 tgt 行时若 `tgt_p is None` 则跳过，不格式化 |
| `:417-428` | **自一致模式直接跳过整个 verdict 分支**，输出 `verdict = "self-consistency: gap 不适用"` |

**结论：自一致模式不是「加个开关就行」，它要改动循环内、汇总、格式化、verdict 四处。**
这笔工作量要写进 §8 的执行清单（序 4）。

---

