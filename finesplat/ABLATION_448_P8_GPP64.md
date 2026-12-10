# 实验方案：448² / patch=8 / gpp=64 / 10 视角（MVP 官方配方延续）

> 立项 2026-12-10。**状态：方案定稿，未提交任何作业。**
> 服务器当前有训练在跑（1-b 正式段），本文件只做设计与论证。
> 凡标【推测】的数字，均须以首 5K 实测校正后回填。

---

## 0. 一句话

在 **448×448 输入、patch_size=8、gaussians_per_patch=64、SH1、opacity=0、group=2**
的前提下，**从 MVP 官方权重 `mvp.pt` 续训**，训练与评测都用 **10 视角自一致口径**
（context=10、target=10、`target_has_input=true`），回答「**更高分辨率 + 每 patch
更多高斯，在 10 视角这一产品口径下能不能带来实质 PSNR 增益**」。

**这不是 FineSplat 三段的延续**，而是「回到 MVP 官方配方（patch=8）+ 改三处
（分辨率、高斯数、视角数）」。起点、数据、评测三件都与 FineSplat 三段不同，
报告里不能与前三个臂并排比较。

---

## 1. 配置定义

### 1.1 目标配置

| 项 | 值 | 来源 |
|---|---|---|
| 输入分辨率 | **448 × 448** | 本实验自变量 |
| `patch_size` | **8** | MVP 官方 `train_stage1.yaml:17` |
| `patch_factor` | 4 | MVP 官方 `train_stage1.yaml:4`（`patch = 8×4 = 32` 用于 resize 对齐） |
| `gaussians_per_patch` | **64** | 本实验自变量（`gaussian_side=8`，`gaussian_stride=8//8=1` px） |
| `sh_degree` | 1 | 与 1-b/1-c 一致 |
| `opacity_degree` | **0** | 与 1-b/1-c 一致（**注意 `mvp.pt` 原配方是 2**，见 §2.3） |
| `group_size` | 2 | 与 1-a/1-b/1-c 一致 |
| `num_views` | **10** | 本实验自变量（单桶） |
| `target_views` | **10** | 自一致口径 |
| `target_has_input` | **true** | 官方三段均为 true |
| `resize_h` / `resize_w` | 448 / 448 | — |
| `square_crop` | true | 官方三段均为 true |

### 1.2 与四个已有臂的完整对照

| 项 | 1-a | 1-a 消融 gpp16+SH1 | 1-b | 1-c | **本实验** |
|---|---|---|---|---|---|
| 分辨率 | 224² | 224² | 224² | 224² | **448²** |
| `patch_size` | 4 | 4 | 4 | 4 | **8** |
| `gaussians_per_patch` | 16 | 16 | 4 | 4 | **64** |
| `gaussian_stride` | 1 px | 1 px | 2 px | 2 px | **1 px** |
| `sh_degree` | 0 | 1 | 1 | 1 | 1 |
| `opacity_degree` | 0 | 0 | 0 | 0 | 0 |
| head 行数 | 224 | 368 | 92 | 92 | **1472** |
| 每视角 token | 56² | 56² | 56² | 56² | **56²** |
| 每视角高斯 | 50,176 | 50,176 | 12,544 | 12,544 | **200,704** |
| 视角（context） | 6/12/24/32 | 6/12/24/32 | 6/12/24/32 | 6/12/24/32 | **10（单桶）** |
| 起点 | 随机 | 1-a 120K | 1-a 120K | 1-b 85K | **MVP 官方 `mvp.pt`** |
| 模型类 | `mvp.MVPModel` | `mvp_offset` | `mvp_offset` | `TwoExpertModel` | `mvp.MVPModel`（**注意**，见 §2.4） |

### 1.3 一个必须写在最前面的算术事实：token 数不变

```
1-a/1-b/1-c:  224 / 4 = 56  →  merge1 28  →  merge2 14  →  stage3 每视角 196 + 4 reg
本实验:        448 / 8 = 56  →  merge1 28  →  merge2 14  →  stage3 每视角 196 + 4 reg
```

**patch token 网格完全相同。** 依据：`mvp.py:320-330` 的 tokenizer 是
`Rearrange("b v c (hh ph) (ww pw) -> b (v hh ww) (ph pw c)")` + `Linear(ph·pw·c → dim1)`，
输出 token 数 = `(H/ph) × (W/pw)`；`merge_block1/2` 是该文件 `:265-279` 的
`Conv2d(k=2, s=2)`，与分辨率无关。

PRoPE 的网格也是同一组数（`mvp.py:224-232` 参数化版）：

```
patches_x = resize_w // (patch_size * 2) = 448 // 16 = 28
patches_y = resize_h // (patch_size * 2) = 448 // 16 = 28
attention3: // (patch_size * 4) = 448 // 32 = 14
```

与 1-a 的 `224//8 = 28`、`224//16 = 14` **完全一致**。DPT 的 `create_uv_grid`
是现算非 buffer（`dpt_head.py:108`），PRoPE 的 8 个 coeffs 是
`persistent=False` 按网格现算（`prope_custom.py:137-144`）。**换分辨率不改任何形状。**

**推论（重要，影响预算判断）**：本实验比 1-a 贵的地方**不在注意力**，
而在两处线性项——**高斯数 4×**（光栅化）与**像素数 4×**（渲染目标尺寸）。
这两项恰好是显存与步速的主要风险来源，见 §5。

---

## 2. 起点：为什么只能是 `mvp.pt`（这一节是给领导看的）

> **一句话答案**：FineSplat 三段的 `patch_size` 都是 4，新配置要 8，
> **tokenizer 权重形状不兼容，物理上载不进去**；而服务器上现成的 `mvp.pt`
> 就是 patch=8 训练出来的，且与目标配置只差两处可解释的项。

### 2.1 结论先行

| 候选起点 | 能否用 | 判定依据 |
|---|---|---|
| 1-a（`ckpt_0000000000120000.pt`） | ❌ | tokenizer `(256, 192)` vs 需要 `(256, 768)` |
| 1-b（`ckpt_0000000000085000.pt`） | ❌ | 同上 |
| 1-c（`ckpt_*/stage1_joint`） | ❌ | 同上 |
| **MVP 官方 `mvp.pt`** | ✅ | tokenizer **实测 `(256, 768)`**，直接匹配 |

### 2.2 形状证据（实测，非推断）

`image_tokenizer` 的第一层是 `nn.Linear(in_channels × patch², dim1)`
（服务器 `MVP/model/mvp.py:320-330`，本机同源）。`in_channels=12`（raymap 9 + image 3）：

| patch | Linear 输入维度 | 实测权重形状 |
|---|---|---|
| 4 | 12 × 4² = **192** | 1-a/1-b/1-c 三段均为 `(256, 192)` |
| 8 | 12 × 8² = **768** | `mvp.pt` 实测 `(256, 768)` |

**`load_state_dict` 对 `nn.Linear` 的形状不匹配是硬报错**（`size mismatch for
image_tokenizer.1.weight`），不是「效果会差一点」。所以这不是「要不要」的选择题，
而是「能不能」的事实题。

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

**所以 `mvp.pt` 与本实验目标配置的差异只有三处**：

| 差异 | `mvp.pt` | 本实验 | 处理方式 |
|---|---|---|---|
| 不透明度阶数 | `opacity_degree=2`（9 系数） | `opacity_degree=0`（1 系数） | 取 DC 分量，见 §2.5 |
| 训练分辨率 | `270`（`square_crop: false`，实际 `270×480` 拉伸） | 448² | 分辨率迁移，见 §5.3 |
| 训练视角 | stage-1 标量 `num_input_frames: 32`（非固定视角数）【待核实】 | 10 | 视角迁移，见 §3 |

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
2. **附带的 `gpp=64` 正是 `patch_size² = 8²`**。也就是说在 `mvp.MVPModel` 里
   「patch=8、gpp=64」是**同一个事实的两种写法**，不构成独立变量，
   **不需要做任何头转换**（除了 opacity 9→1）。
3. 用 `mvp_offset` 反而要多做一次 xyz→depth 的降维，而这一步**没有收益**
   ——本实验不是在测 offset 参数化的价值。

> **与 gpp16 消融的区别**：那次必须用 `mvp_offset`，因为「gpp=16 而 patch=4」
> 在 `mvp.MVPModel` 里无法表达（它只有 per-pixel 一种布局）。**这次反过来：
> gpp=64 恰好等于 patch²，`mvp.MVPModel` 原生支持，用它是更少改动。**

**因此本实验相对 `mvp.pt` 的高斯头改动只有一处：opacity 9 行 → 1 行。**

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
`opacity_degree=0`），但它确实丢掉了掠射角下的通透感。**不会导致前向失败，但
step-0 的 PSNR 会因此低于 `mvp.pt` 在 270×480 上的原始水平**——这是预期的，
不能当成「转换写错了」。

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

## 3. 视角数迁移：10 视角续训的风险与判定

### 3.1 风险是真实的，但小于直觉

你的疑问：「mvp 训练时用 16/32/128 这种超多视角，直接续训 10 视角会掉吧？」

**先给两条反驳直觉的证据，再给一条支持你担忧的证据。**

**证据 A：这个权重在 10 视角推理上已经是主榜最高分。**

`mvp/README.md:60-70` 记录的 10 视角主榜 **25.394 dB** 用的就是 `mvp.pt`。也就是说
**官方训练时没喂过 10 视角，推理时 10 视角可用且是主榜最好**。这至少证明 tokenizer
与主干对视角数不是硬绑定。

**证据 B：只有两个模块与视角数相关，且都是形状问题不是权重问题。**

| 模块 | 与 v 的关系 | 依据 |
|---|---|---|
| `image_tokenizer` | 无关（逐 patch 独立） | `mvp.py:320-330` |
| stage1（全单视图） | 无关（`i%2==0 → prope=False`） | `mvp.py:390-410` |
| **stage2（组内跨视图）** | `g = v // group_size`，`rearrange("(b g v) → (b g) v")` | `mvp.py:408,413,416` |
| **stage3（全局跨视图）** | 序列长度 = `v × (196+4)` | `mvp.py` stage3 拼接 |
| `dpt_head` / `gaussian_decoder` | 无关（逐 token） | `mvp.py:296-300` |

权重矩阵 `W_q/W_k/W_v` 与序列长度无关，v 变小只是序列变短，**不会形状报错**。

**证据 C（支持你的担忧）：跨视角聚合能力是训练出来的，且有实测敏感性。**

`mvp/README.md:65-71` 的 gs 敏感性表（同一权重、同一批输入、只改 `group_size`）：

| 视角数 | gs=1 | gs=2 | gs=4/5 | gs=8/10 |
|---|---|---|---|---|
| 10 视角 | 26.897 | **25.394** | 24.220 (gs=5) | 23.225 (gs=10) |
| 8 视角 | 28.288 | 26.394 | 23.881 (gs=4) | 22.413 (gs=8) |

**注意力分组结构一变，这个权重掉 1.2 dB。** 这说明它对「一次聚合几个视角」
确实敏感。10 视角 vs 训练时的 16/32/128 属于同类变化，**理论上存在退化风险**。

### 3.2 但三条理由让它可控

1. **要训 85K 步，不是零样本迁移。** stage2/3 的聚合行为会被 10 视角重新塑造。
2. **官方自己的桶里就有 6v**（1-a/1-b `num_views: [6,12,24,32]`）。6 视角能用，
   10 落在 6~12 之间，不是极端值。
3. **`train_stage1.yaml` 里根本没有 `num_views` 键，只有标量 `num_input_frames: 32`**
   （服务器实测）。32 是「从多少帧的窗口里选」的上限，不是「固定喂 32 个视角」。
   而 `train_stage3.yaml:60` 的 `[16,32,64,128]` 是 **stage 2/3（`resize_h: 544`）**
   的配置，不是本实验对应的 stage-1 段。**所以「mvp.pt 是用 128 视角训的」
   需要收敛为「用 stage-3 配方训过，stage-1 配方是标量 8」【待核实】。**

### 3.3 判定门：前 5K 的 ctx PSNR 是否上升（已确认）

| 步 | 判据 | 处置 |
|---|---|---|
| 0（转换后未训练） | §6 step-0 判定 | 见 §6 |
| 5K | `ctx_psnr_mean` **高于 step-0** | 适应成功，继续跑满 |
| 5K | **低于 step-0 或持平** | **停止**，说明 10 视角迁移失败；改回 16 视角或加大 warmup 重试 |
| 5K | 抖动但趋势向上 | 继续，10K 再判一次 |

**这个判定必须在 5K 就做，不能等到 85K**——方向错了，85K 算力就白烧了。

---

## 4. 数据：DL3DV-960P 可用性核查（已实测）

### 4.1 核查结果：可用，但需要新的转换脚本

| 检查项 | 结果 | 依据 |
|---|---|---|
| 目录存在 | ✅ `/data/sata/00950754/dl3dv/DL3DV-ALL-960P` | `ls` |
| 体积 | **2.8 T**，SATA 分区 **102 T 可用** | `du -sh` / `df -h` |
| 分卷完整 | ✅ 11 卷（1K~11K），共 **10,581** 个 zip | `ls */*.zip \| wc -l` |
| 图像分辨率 | **960 × 540**（在 `images_4/` 目录） | 读 PNG 头实测 |
| 原始变换 | ✅ 每 zip 内 `transforms.json`，`w=3840 h=2160` | `zipfile` 实测 |
| 场景覆盖 | **10,581 中 10,347 与现有训练清单完全重合** | `comm -12` 实测 |
| 场景 ID 一致 | ✅ 与 480P 逐一相同（前 3 个逐一比对） | `basename` 比对 |

**所以不需要重新筛选场景**，现有 `dl3dv_train.txt`（10,347 行）可直接对应。

### 4.2 但 `23_prepare_dl3dv.py` 不能直接用

硬编码了 480P 的比例（`23_prepare_dl3dv.py:58`）：

```python
SCALE = 8.0  # 480P zip: 3840×2160 -> images_8 480×270
```

960P 的实际关系：

```
3840 / 4 = 960 ,  2160 / 4 = 540     → SCALE = 4.0
目录名 images_4（不是 images_8）
```

**建议新增 `23b_prepare_dl3dv_960.py`**，不改编 23 号（避免破坏已验证的 480P 契约）：

| 项 | 480P（23 号） | 960P（新增 23b） |
|---|---|---|
| `SCALE` | 8.0 | **4.0** |
| 图像目录 | `images_8/` | **`images_4/`** |
| `file_path` 前缀 | `images_8/` | **`images_4/`** |
| `--src` 默认 | `DL3DV-ALL-480P` | `DL3DV-ALL-960P` |
| 卷默认 | `1K,4K,8K` | 全量 `1K..11K` |

**位姿换基（`A4 @ T @ C_FLIP`）与内参 `/SCALE` 逻辑无需改动**——只改比例常数。
改完必须重跑 `24_audit_dl3dv_pose.py` 对新产物做位姿对拍。

### 4.3 448² 从 960×540 来的真实倍率（这是 448 合法的前提）

```
resize_h = 448, patch = patch_size × patch_factor = 8 × 4 = 32
  resize_h = round(448/32)*32   = 448
  resize_w = round(796/32)*32   = 800     （796 = int(448/540*960)）
960×540  →  resize_to_cover 到 800×448（横向 0.833×、纵向 0.830×，等比）
         →  中心裁 448×448，横向裁掉 (800-448)/2 = 176 px
```

**从 960×540 到 448×448 是「横向裁剪 + 纵向 0.83× 轻微下采样」，不是上采样。**

这正是 448 现在可行的原因，也是与 `ABLATION_GPP16_SH1.md` §9 里被我否决的老方案
的根本区别：

| 数据源 | 有效区域 | 到 448² 的倍率 | 判定 |
|---|---|---|---|
| 480P（480×270） | 270×270 | **1.66× 上采样** | ❌ 训练超分自己的插值模糊 |
| **960P（960×540）** | **540×540** | **0.83× 下采样** | ✅ 有真实信息支撑 |

**换成 960P 后「4K 信息量」才真正到位。** 这是必须先把数据转换做好的理由。

### 4.4 转换成本【推测】

- 输入 2.8 T / 10,581 zip；输出预估 **≈ 2.8 T**（PNG 不重编码，只解包复制）
- SATA 剩 102 T，装得下
- 按 `--workers 12`、HDD 179 MB/s 写速，10,347 场景 **预估 6 ~ 10 小时【推测】**，
  瓶颈是 HDD 随机读 zip
- **若只做 30~50 场景小试，转换量降到分钟级**；全量转换是为正式训练

---

## 5. 显存与步速（最大未知，必须实测）

### 5.1 先算清楚规模

```
每视角 patch token = (448/8)² = 56² = 3136
每视角高斯        = 3136 × 64 = 200,704
10 视角总高斯     = 2,007,040  ≈ 200 万
```

| 配置 | 每视角高斯 | 10 视角总高斯 | 占 1-a 比例 |
|---|---|---|---|
| 1-a（224², p4, gpp16） | 50,176 | 501,760 | 1.0× |
| 1-b（224², p4, gpp4） | 12,544 | 125,440 | 0.25× |
| **本实验（448², p8, gpp64）** | **200,704** | **2,007,040** | **4.0×** |

**高斯数是 1-a 的 4 倍。** 1-a 在 224² 下 8 卡 dmon 峰值已 **58.1 GiB**
（`STAGE1_EXECUTION_PLAN.md:608`，80 GiB 卡）。

但要公平算：那个 58.1 GiB 含 stage3 的 `32v × 6400 token` attention（面积项）。
本实验是 **10v × 2000 token**（单样本比 32v 的 6400 小 3.2 倍），batch 也可很小。
**不是「4 倍高斯 = 4 倍显存」，必须实测。**

### 5.2 三个降级手段（按优先级）

| 优先 | 手段 | 代价 |
|---|---|---|
| 1 | `batch_size_per_gpu: 1` | 步速变慢，85K 仍可跑（§5.3） |
| 2 | `grad_checkpoint_every: 1` | 官方默认就是 1，无需改 |
| 3 | 降 `gpp`（64 → 32/16） | **破坏实验变量定义**，仅作救急且必须标注 |

**`patch_size` 不能降**——降了就退回 patch=4 体系，与 1-a 无区别。

### 5.3 步速预估【推测】

参照实测（`STAGE1_EXECUTION_PLAN.md:686-691`）：1-a 8 卡 **2.39 s/step**
（224²、gpp16、桶式最重档 32v）。

| 项 | 变化 | 影响 |
|---|---|---|
| stage3 注意力 | 32v×6400 → 10v×2000 | **变快**（面积 1/10.2） |
| 高斯数 | 50,176 → 200,704（4×） | 变慢（光栅化线性） |
| 渲染像素 | 224² → 448²（4×） | 变慢（线性） |
| batch | 桶 `[32,16,8,8]` → 单桶 1~2 | 变快（样本数大降） |

**方向互相抵消，净结果无法先验判断。** 猜测 **3 ~ 6 s/step【推测】**，
85K 步 **70 ~ 142 h（3 ~ 6 天）**。**区间太宽，必须先跑 200 步冒烟实测。**

### 5.4 三个时间口径

| 口径 | 步数 | 预估墙钟 |
|---|---|---|
| 5K 适应期判定（§3.3） | 5,000 | **4 ~ 8 h**【推测】 |
| 85K 正式 | 85,000 | **70 ~ 142 h（3 ~ 6 天）**【推测】 |
| 960P 数据转换 | — | **6 ~ 10 h**【推测】 |
| step-0 判定 | — | ~0.3 h |
| 200 步冒烟 | 200 | ~0.2 h |

**必须实测后才能给领导可信数字。**

---

## 6. step-0 判定门（必做，两件事）

转换后**不做任何梯度更新**，直接前向渲染，用来排除三类假象。

### 6.1 判据 A：opacity 降阶是否可接受

`mvp.pt` 是 `opacity_degree=2`（9 系数），本实验取 DC（1 系数）。理论上合法，但
**必须确认降阶后不是全黑/全透明**：

| 检查 | 判据 | 失败含义 |
|---|---|---|
| 渲染 `raw` 有限 | 无 NaN/Inf | 转换写错 |
| `raw` 值域 | 落在 `[-0.2, 1.2]` 附近 | 若全 ≈0 或全 ≈1，说明 opacity bias 或截断错误 |
| `render_std` | 与 `gt_std` 同量级（差 <2×） | 若远小，说明所有高斯都不透明/透明 |

**参考基线**：`mvp.pt` 在它自己的推理口径（960×544 输入、704² 渲染）能出 23~25 dB。
本实验 448² 输入的 step-0 **不应低于 15 dB**（粗估，非硬门）。若低于 12 dB，
说明转换或 bias 有问题，先排查再谈训练。

### 6.2 判据 B：`scale_bias=-6.9` / `opacity_bias=-2.0` 是否仍适用（已确认做）

**这两个值取 `mvp.pt` 原配方**（`train_stage1.yaml:24,26`），理由：
它们是配 **patch=8、per-pixel 布局、opacity SH2** 调的，而本实验的 patch 与布局
与 `mvp.pt` 完全一致（§2.4），**唯一变化是 opacity 阶数**。

- `scale_bias=-6.9`：尺度初始值，与 patch 密度强耦合 → **保持 -6.9**
- `opacity_bias=-2.0` → `sigmoid(-2.0) ≈ 0.119`（近透明）。**64 层叠加下偏透明是
  安全方向**（对比 1-b 的 `+4.0 ≈ 0.98` 是配 4 层稀疏布局）→ **保持 -2.0**

**风险**：本实验每视角 64 个高斯、`stride=1`，沿视线的实际叠加层数取决于场景深度
与像素间距，**不能简单等于 64**。若 step-0 渲染过暗，说明 0.119 在这个密度下
偏透明，此时才考虑升到 -1.0 左右——但这是改配方，须记录并单独标注。

### 6.3 实施方式

用 `50_eval_context_fit.py` 在 3~5 个场景上跑（改造后支持 10 视角，见 §7），
或临时写一个最小前向脚本。**不需要 GPU 卡留很久，单卡 10 分钟内。**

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

### 7.2 好消息：`evaluate_stage1_native.py` 本就不能用于自一致，50 号才是对的

| 评测器 | 能否评「10 进 10 出」 | 原因 |
|---|---|---|
| `evaluate_stage1_native.py` | ❌ **结构性禁止** | 第 34 行 docstring 与 `judge()` 断言 `context ∩ target = ∅`；`per_view 帧集合 == fixture target` |
| `50_eval_context_fit.py` | ✅ **原生支持** | `:153` 的 `if list(in_idx) == list(out_idx): im_out = im_in` 就是自重建分支 |

**所以本实验的评测主口径是 50 号，不是主评测器。** 代价是 **50 号只有 PSNR，没有
SSIM/LPIPS**（`EVAL_PROTOCOL.md:40` 已指出它 docstring 写「官方 `_save_metrics`」
但代码从未 import）。用户已确认接受。

### 7.3 需要新增的两件事

**① 生成 `eval_ctx10_tgt10.json`**（10 ctx + 10 target，自一致模式下两者相同）

建议方案：新脚本 `02b_make_ctx10_fixture.py`，从现有 `eval_ctx12_tgt8.json` 派生：

```python
# 从 12 视角里均匀取 10 个（保留 12 视角的帧身份，避免重新抽帧）
ctx10 = [ctx12[i] for i in round(linspace(0, 11, 10))]
tgt10 = ctx10          # 自一致：target ≡ context
```

**⚠️ 但要注意**：`eval_ctx12_tgt8.json` 的 context 是「从 12 视角里选的」，本实验
训练时也是 10 视角。**训练和评测的帧身份不要求一致**（训练是随机抽），
但**评测必须固定**，所以 fixture 生成一次后冻结并记录 SHA256。

**② 让 `50_eval_context_fit.py` 支持任意 views**

改动点（最小的三处）：

| 位置 | 现状 | 改为 |
|---|---|---|
| `:233` | `choices=[6, 12, 24]` | 去掉 `choices`，或加 `10` |
| `:301` | 固定读 `eval_ctx%d_tgt8.json` | 支持 `eval_ctx10_tgt10.json`（文件名规则需参数化） |
| 汇总 | `ctx_psnr_mean` / `tgt_psnr_mean` | 自一致模式下两者相同，报告只取一个并标注「自重建口径」 |

**这是改主评测器之外的独立脚本，不动 `evaluate_stage1_native.py`，风险可控。**

### 7.4 判定规则（预先冻结）

**本实验不与 1-a/1-b 比数字**（体系不同：分辨率、patch、视角数、起点全变）。
判定分两层：

| 层 | 判据 | 说明 |
|---|---|---|
| **自身进步** | 85K 的 `ctx_psnr_mean` **高于 step-0** ≥ +3 dB | 证明训练有效 |
| **横向对照** | 85K 的 `ctx_psnr_mean` **高于 `mvp.pt` 在同样 10 视角 / 448² 输入的零样本结果** | 证明续训有增益，而非只是「权重本来就好」 |
| **与 1-a 的关系** | **只作参考，不作判定** | 分辨率/口径不同，数字不可直接比 |

**必须报的一列**：`flat_baseline_psnr`（均值填充基线）。50 号每个场景都算了
（`:210` 的 `flat`），跨场景可比，比绝对 PSNR 更稳。

### 7.5 评测哪些步

| 步 | 用途 |
|---|---|
| 0 | §6 判定门 |
| **5K** | **§3.3 视角迁移判定（关键门）** |
| 20K / 40K / 60K | 趋势 |
| 80K / 85K | 判定档 |

**5K 之后若判定通过，就不再逐档停，让 watchdog 增量评。**

---

## 8. 执行步骤（编号脚本，落点按 AGENTS.md）

> 训练主体进 `finesplat/`；**只在蓝区 H100 跑的 sbatch 入口**进 `canada_h100/`（薄壳）。

| 序 | 落点 | 内容 | 依赖 |
|---|---|---|---|
| 1 | `finesplat/23b_prepare_dl3dv_960.py` | 960P 转换（`SCALE=4.0`、`images_4/`） | — |
| 2 | `finesplat/24_audit_dl3dv_pose.py` | 复用，对新产物做位姿对拍 | 1 |
| 3 | `finesplat/02b_make_ctx10_fixture.py` | 生成 `eval_ctx10_tgt10.json`（10 ctx = 10 tgt） | — |
| 4 | `finesplat/50_eval_context_fit.py` | 支持 `--views 10` 与自一致 fixture 命名 | 3 |
| 5 | `finesplat/mvp_pt_to_p8_gpp64.py` | `mvp.pt` → 目标模型的高斯头转换（opacity 9→1），**含单元测试** | — |
| 6 | `finesplat/configs/stage1/exp448_p8_gpp64_10v.server.yaml` | 完整配置，12 项语义断言 | 5 |
| 7 | `canada_h100/43_exp448_smoke_job.bash` | 200 步冒烟：验 loss 有限 / 8 卡同步 / 显存峰值 / ckpt 落盘 head 1472 行 | 1, 6 |
| 8 | `canada_h100/44_exp448_formal_job.bash` | 正式 85K，改自 `38` 号结构（preflight 断言 + watchdog 增量评测） | 7 |
| 9 | `canada_h100/45_exp448_report.sh` | 进度查看，改自 `39` 号 | — |
| 10 | `finesplat/test_mvp_offset_conversion.py` | **补用例 `(1472, ...)`**（现有 4 例只覆盖 224/92/368） | 5 |

**顺序**：1（转换，可与训练并行的空闲时段）→ 2（位姿对拍）→ 3 → 5 → 10（单测）
→ 6 → 7（冒烟）→ 6.1 step-0 判定 → 8（正式）→ 9（监控）→ 评测 → 回填
`EXPERIMENTS.md` 与本文件。

**⚠️ 全部等待 1-b 训练结束、用户明确指令后再执行。本文件只做设计。**

---

## 9. 已知陷阱

| # | 陷阱 | 后果 | 处置 |
|---|---|---|---|
| 1 | `23_prepare_dl3dv.py` 的 `SCALE=8.0` 与 `images_8` 是 480P 专用 | 用于 960P 会算出错误内参（差 2 倍） | 必须新增 23b，不改 23 |
| 2 | `50_eval_context_fit.py:233` 的 `choices=[6,12,24]` | 10 视角直接 argparse 报错 | 改造后才能跑 |
| 3 | 无 `eval_ctx10_tgt10.json` | `:301` FileNotFoundError | 新增 `02b` 生成 |
| 4 | `mvp.py:254-263` 的 `inference_mode` 分支把 PRoPE 写死 `960×544` | 用 inference 模式载入 448² 会 seqlen assert 失败 | **训练/评测都必须走 `train_stage == 1` 分支**（参数化版，`mvp.py:217-240`），绝不用 `inference` 段配 448² |
| 5 | `mvp.pt` 的 `opacity_degree=2` vs 目标 0 | 若直接 `strict=True` 加载会 shape mismatch | 必须走转换脚本，用 `strict=False` + 逐键断言 |
| 6 | `_expand_gaussian_head` 无法处理 1984 行 | 它会算 `1984/23=86.3` 不整除 → `ValueError` | 本实验**不用** `mvp_offset`，用 `mvp.MVPModel` + 新写的 9→1 转换（§2.4） |
| 7 | 10 视角不能被 `group_size=4` 整除 | `rearrange("(b g v)")` 除不尽 → RuntimeError | 本实验 `group_size` 用 **2**（10 = 5×2 ✓），**不能用官方的 4** |
| 8 | `55_eval_local_31.sh:40` 与 `51` 号按 `{224:"1a", 92:"1b"}` 自动判阶段 | 1472 行 → 判定空 → 报错退出 | 显式传 `CONFIG=`，或先扩这两个脚本的字典 |
| 9 | DDP 8 卡不可逐位复现 | 同配置重跑有 ~2.7e-4 差异 | 判定阈值不能设得过严（参照 `STAGE1_ALIGNMENT.md:465`） |
| 10 | 960P 转换产物与 480P 同名（`images_4` vs `images_8` 目录名不同，但场景 ID 相同） | 若误放同一 `data_path` 会静默混用 | **输出到独立根目录**，如 `dl3dv_960_fs`，配置里显式指向 |

---

## 10. 与领导汇报时必须写清的四句话

1. **「这不是 FineSplat 三段的第五个臂，是换体系。」** 分辨率 ×2、patch ×2、
   gpp ×4、视角数改 10、起点换成 MVP 官方权重，**与前三个臂的数字不可直接比**。

2. **「起点只能是 `mvp.pt`，这是形状硬约束不是选择。」** FineSplat 三段的
   `image_tokenizer` 是 `(256, 192)`（patch=4），目标需要 `(256, 768)`（patch=8），
   `load_state_dict` 直接报 size mismatch。`mvp.pt` 实测 `(256, 768)`，是唯一可用起点。

3. **「`mvp.pt` 与目标配置只差三处，且都可解释。」** 高斯头 `(1984,1024)` 反推为
   `patch=8 / gpp=64 / SH1 / opacity SH2`；目标只改 opacity（9→1，取 DC 分量），
   以及分辨率（270→448）与视角数（标量 8→固定 10）。**主干、SH 颜色阶数、patch
   尺寸、per-pixel xyz 布局全部一致。**

4. **「448² 现在有真实信息支撑了。」** 从 960×540 到 448² 是 0.83× 下采样 + 横向裁剪；
   而之前用 480P（480×270）做 448² 是 1.66× 上采样，等于训练超分自己的插值模糊。
   **960P 数据到位是这条路可行的前提。**

---

## 11. 待核实清单

| # | 项 | 核实方式 |
|---|---|---|
| 1 | 真实 s/step | 首 5K 后读 `Iter Time` 中位数，回填 §5.3/§5.4 |
| 2 | 显存峰值（batch 1 / 2） | 200 步冒烟 + dmon |
| 3 | `mvp.pt` 是否真的是「stage-1 标量 8 视角」训出 | 查官方 repo 的发布说明；`train_stage1.yaml` 无 `num_views` 键已实测 |
| 4 | opacity 9→1 后 step-0 的 PSNR 落点 | §6.1 |
| 5 | 960P 转换的实际耗时与产物体积 | 先转 30~50 场景小试测速 |
| 6 | `eval_ctx12_tgt8.json` 的帧身份在 960P 数据上是否仍可用 | 两套数据场景 ID 相同（已实测前 3 个），但帧数可能不同；**已核 960P 首三个场景为 330/358/355 帧，远多于 fixture 的 maxidx=99**，大概率可用，仍需逐场景比对 |
| 7 | `patch_factor=4` 的 resize 对齐 | **已核**：`dataset.py:65` 与 `data/dataset.py:83` 用 `patch = patch_size × patch_factor = 32`；448/32 = 14 ✓ 整除，无需改 |
