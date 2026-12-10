# 实验方案：448² / patch=8 / 10 视角严格自重建（MVP 官方配方延续）

> 立项 2026-12-10。**状态：v2（外部审查后修订），仍为设计稿，未提交任何作业。**
> 服务器当前有训练在跑（1-b 正式段），本文件只做设计与论证。
> 凡标【推测】的数字，均须以首 5K 实测校正后回填。

## 修订记录

| 版本 | 日期 | 变更 |
|---|---|---|
| v1 | 2026-12-10 | 初稿，622 行。**自我标为「定稿」，这个标注已被撤回** |
| **v2** | 2026-12-10 | 经外部静态审查后修订。**撤回「定稿」标注**，修正 1 个框架性错误（gpp 不是变量）、5 个事实错误（`target_has_input` 语义、50 号跳过、opacity 数值、`num_input_frames` 语义、`patch_factor`/`4K` 表述）、补 3 个缺失脚本（fixture 帧身份、预处理契约、自一致断言） |

### v2 修正清单（外部审查提出，逐条核实后采纳）

| # | 审查意见 | 我的核实 | 处置 |
|---|---|---|---|
| 1 | `target_has_input=true` ≠ 训练 10 进 10 出自重建 | ✅ **成立**。`dataset.py:148` 先随机抽 target、`:165` 再独立等距抽 input，两者不同组 | §3 重写；改 `target_frame_select_type: uniform` + 运行时断言 |
| 2 | 新 fixture 会被 50 号全部跳过 | ✅ **成立**。`:331-333` 明确拒绝交集，落到 `:372` 报错 | §7.3 新增 `--self-consistency` 分支，不再「只改 choices」 |
| 3 | 缺「高分辨率是否有收益」的训练对照 | ✅ **成立**。单臂无法分离五个差异 | §7.4 拆为选项 A（收窄目标，推荐）与 B（加 224² 对照臂） |
| 4 | opacity 数值解释错误（`sigmoid(-2)` 应为 `sigmoid(DC×bias)`） | ✅ **成立**。`mvp.py:464` 把 bias 加在 SH DC 上。真实 α=0.363，初稿写 0.119，**差 3 倍** | §6.2 重算；「64 层叠加」论证作废 |
| 5 | 预处理两条路径混写 | ✅ **成立**。训练 `resize_w=800`（32 对齐、cv2）vs 评测 `796`（Lanczos） | §4.3 重写，新增脚本 `01c_check_preproc_parity.py` |
| 6 | 缺 960P 测试集与清单重建 | ✅ **成立**。MVP 清单是 json 路径非场景 ID；50 号读 `data_root/test/` | §4.1.1 新增 |
| 7 | 5K 判定归因过早 | ✅ **成立**。改为「阶段验收」+ 冻结配方（lr/warmup/EMA/grad_accum） | §3.2 重写 |
| 8 | 「只能用 `mvp.pt`」过强 | ✅ **成立**。形状不匹配 ≠ 不能迁移 | §2 全文改措辞 |
| 9 | 「patch=4/gpp=16 在 MVP 无法表达」是错的 | ✅ **成立**。`16 = 4²` 同样满足 | §0.1 / §2.4 修正 |
| 10 | `num_input_frames=32` 是输入数量，不是窗口上限 | ✅ **成立**。初稿把 `min/max_frame_dist` 的职责错记到 `num_input_frames` | §3.1 修正，并删「stage-1 标量 8」 |
| 11 | 「只差三处」漏了 `group_size` 4→2 与裁剪方式 | ✅ **成立**。且 gs 的实测影响可达 1 dB 量级 | §2.3 改为五项差异表 |
| 12 | 「降 gpp 32/16」不是配置级选项 | ✅ **成立**。`mvp.MVPModel` 无此键，要换实现 | §5.2 删除该选项 |
| 13 | 不能称 960×540 为「4K 信息量」 | ✅ **成立**。它是 4K 降采样产物 | §4.4 改措辞 |

**审查提出但我判断需要保留/微调的：**

- 审查说「`evaluate_stage1_native.py` 结构性禁止自一致」——**这条正确**，但它没提
  50 号 `render_split:153` 内部确实有 `in_idx == out_idx` 分支（只是外层循环挡掉了）。
  我在 §7.2 两个阻断都写了，避免读者以为「改一行就能用」。
- 审查没提「MVP 仓的 `square_crop` 是否上游自带」——这是我补的 #8 待核实项。

---

## 0. 一句话

在 **448×448 输入、patch_size=8、SH1、opacity_degree=0、group_size=2** 的前提下，
**从 MVP 官方权重 `mvp.pt` 续训**，训练与评测都用 **10 视角严格自一致口径**
（context 与 target 是**同一组 10 帧**），回答「**把输入分辨率从 270/544 抬到 448²，
在 10 视角重建这一产品口径下能不能带来实质增益、这条路是否跑得通**」。

### 0.1 一个必须纠正的框架性错误（2026-12-10 复审）

初稿写成「更高分辨率 **+ 每 patch 更多高斯**」，**这是错的，必须删掉**。

`mvp.MVPModel` 的 `gaussian_decoder` 输出维度写死为
`patch_size² × (3 + color + 3 + 4 + opacity)`（本机 `MVP/model/mvp.py:313-318`），
配合 `align_to_pixel: true`，**永远是「每像素 1 个高斯」**。所以：

| 说法 | 判定 |
|---|---|
| 「每 patch 64 高斯」是比 MVP 更密 | ❌ **错**。MVP 原配方就是 `8² = 64`，一字未改 |
| 「gpp=64 是独立自变量」 | ❌ **错**。在 `mvp.MVPModel` 里 `gpp ≡ patch_size²`，不是可调的旋钮 |
| 「1-a 的 gpp16 在 MVP 里无法表达」 | ❌ **错**。`16 = 4²`，同样满足 `gpp = patch²`。1-a 用 `mvp_offset` 是因为要 `stride=2px` 的**子网格**布局，不是因为它「更密」 |

**三臂（1-a / `mvp.pt` / 本实验）的每像素高斯密度完全相同（都是 1 个）。**
本实验总高斯数是 1-a 的 4 倍，**唯一原因是有 4 倍的像素**，不是密度变了。

因此本实验真实的变量只有四个，且**全部相对 `mvp.pt` 原配方**：

| 变量 | `mvp.pt` 原配方 | 本实验 | 性质 |
|---|---|---|---|
| 输入分辨率 | `resize_h: 270`（stage-1） | 448 | 主变量 |
| 视角数 | `num_input_frames: 32` / `num_target_frames: 12` | 10 / 10 | 主变量（产品口径） |
| `group_size` | 4 | **2**（10 不能被 4 整除，见 §9 陷阱 7） | 被迫附带 |
| `opacity_degree` | 2 | 0 | 附带（降阶，有信息损失） |
| `square_crop` | `false`（拉伸） | **true**（cover + 中心裁） | 附带（见 §4.3） |

**这五个差异里，只有第一个是「分辨率」。** 报告不得把全部增益归因于分辨率——
见 §7.4 与 §12 第 3 条。

**这也不是 FineSplat 三段的延续**：起点、数据、预处理、评测口径、模型类五件全不同，
与前三个臂的数字不并排比较。

---

## 1. 配置定义

### 1.1 目标配置

| 项 | 值 | 来源 |
|---|---|---|
| 输入分辨率 | **448 × 448** | 本实验自变量 |
| `patch_size` | **8** | MVP 官方 `train_stage1.yaml:17` |
| `patch_factor` | 4 | MVP 官方 `train_stage1.yaml:4`（`patch = 8×4 = 32` 用于 resize 对齐） |
| 每像素高斯数 | **1**（`align_to_pixel: true`） | 与 `mvp.pt` 完全一致；**不是自变量**，见 §0.1 |
| `sh_degree` | 1 | 与 1-b/1-c 一致 |
| `opacity_degree` | **0** | 与 1-b/1-c 一致（**注意 `mvp.pt` 原配方是 2**，见 §2.5） |
| `group_size` | **2** | 与 1-a/1-b/1-c 一致；**10 个视角不能被 4 整除**，被迫从 `mvp.pt` 的 4 改 2 |
| 视角（训练） | context **10** / target **10**，**同一组帧** | 严格自重建，见 §3 |
| `target_has_input` | **true** | 官方三段均为 true，但**它只允许重叠、不保证同一组帧**，见 §3.1 |
| `resize_h` / `resize_w` | 448 / 448 | — |
| `square_crop` | true | **`mvp.pt` 原配方是 false（直接拉伸 270×480）**，见 §4.3 |

### 1.2 与四个已有臂的完整对照

| 项 | 1-a | 1-a 消融 gpp16+SH1 | 1-b | 1-c | **本实验** |
|---|---|---|---|---|---|
| 分辨率 | 224² | 224² | 224² | 224² | **448²** |
| `patch_size` | 4 | 4 | 4 | 4 | **8** |
| `gaussians_per_patch`（`mvp_offset` 才有） | 16 | 16 | 4 | 4 | **不适用** |
| `gaussian_stride`（同上） | 1 px | 1 px | 2 px | 2 px | **不适用** |
| 每像素高斯数（真实密度） | **1** | **1** | **0.25** | **0.25** | **1** |
| `sh_degree` | 0 | 1 | 1 | 1 | 1 |
| `opacity_degree` | 0 | 0 | 0 | 0 | 0 |
| head 行数 | 224 | 368 | 92 | 92 | **1472** |
| 每视角 token | 56² | 56² | 56² | 56² | **56²** |
| 每视角高斯 | 50,176 | 50,176 | 12,544 | 12,544 | **200,704** |
| 视角（context） | 6/12/24/32 | 6/12/24/32 | 6/12/24/32 | 6/12/24/32 | **10（单桶）** |
| 起点 | 随机 | 1-a 120K | 1-a 120K | 1-b 85K | **MVP 官方 `mvp.pt`** |
| 模型类 | `mvp.MVPModel` | `mvp_offset` | `mvp_offset` | `TwoExpertModel` | `mvp.MVPModel`（**注意**，见 §2.4） |

> **读表要点**：本实验每视角高斯 200,704 = `56² token × 8² 像素/token`，是
> **每像素一个高斯**，与 1-a（`4² = 16`，也是每像素一个）**密度完全相同**。
> 4 倍差异纯粹来自「448² 有 4 倍像素」。1-b/1-c 的 12,544 是稀疏子网格
> （`stride=2px`），真实密度只有 0.25/像素。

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
而在两处线性项——**高斯数 4×**（光栅化，且是 448² 有 4 倍像素所致，密度未变）
与**像素数 4×**（渲染目标尺寸）。这两项恰好是显存与步速的主要风险来源，见 §5。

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
| **MVP 官方 `mvp.pt`** | ✅ | tokenizer **实测 `(256, 768)`**，直接匹配 |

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

> **与 gpp16 消融的区别**：那次用 `mvp_offset` 是为了拿到 `stride=2px` 的**子网格**
> 布局（`gpp=16` 而 `patch=4` → 每像素 0.25 个高斯），**不是因为「gpp16 在 MVP 里
> 无法表达」**——`16 = 4²` 同样满足 `gpp = patch²`，MVP 完全能表达，只是它每像素
> 只能 1 个高斯、没有子网格选项。**初稿把这句写错，已改。**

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

## 3. 视角语义：严格自重建怎么实现（这是初稿最严重的缺陷）

### 3.0 先纠错：`target_has_input=true` **不等于**「10 进 10 出自重建」

初稿把两者画了等号，**这是错的**。核 `MVP/dataset.py:124-170` 的采样顺序：

```python
# 1) 先抽 target
target_frame_idx = np.random.choice(frame_idx, num_target_frames, replace=False)   # :148
# 2) 再抽 input（只受 target_has_input 影响候选池，不强制等于 target）
if not target_has_input:
    frame_idx = [x for x in frame_idx if x not in target_frame_idx]                # :161
input_frame_idx = [frame_idx[i] for i in np.linspace(0, len(frame_idx)-1,
                                                     num_input_frames, dtype=int)]  # :165
```

`target_has_input: true` 只是**不去掉** target 帧、允许重叠；`input_frame_select_type`
是独立的第二套抽样。**在 `mvp.pt` 原配方（`input: uniform` + `target: random`）下，
target 是**从窗口里随机挑 10 个**，input 是**等距挑 10 个**，两者通常不是同一组。**
即使各 10 个、都落在同一窗口里，交集也可能只有 3~5 个。

**所以「训练 10 进 10 出自重建」不是配置开关能拿到的，必须显式实现。**

### 3.0.1 两个候选语义，必须先选一个

| 方案 | 实现 | 学到的 | PSNR 含义 |
|---|---|---|---|
| **A. 严格自重建**（本实验采用） | target 与 input **是同一组 10 帧** | 10 视角互相约束，学跨视角一致性 | 重建质量，**不可与外部的 NVS 数字比** |
| B. 允许重叠的多视角监督 | 保留官方 `uniform` + `random` | 更接近官方训练分布 | 变成「部分留出」，口径含混，无法定义 |

**选 A。** 理由：你的产品口径就是「10 张进、渲这 10 张」，且这是唯一能让 PSNR
有确定含义的选法。B 的问题是每次 batch 的 target 里有多少张是「看过的」不确定，
PSNR 无法解释。

### 3.0.2 实现方式：把 target 的抽样类型也改成 `uniform`（**不改代码**）

我核过两条路径的索引公式，**它们逐位等价**：

```
target:  np.linspace(start, end, 10, dtype=int)
input :  [frame_idx[i] for i in np.linspace(0, end-start, 10, dtype=int)]
         其中 frame_idx[i] = start + i
```

`np.linspace(a, b, n, dtype=int)` 的整型截断对 `a + x` 与 `x` 完全一致（`a` 是整数），
所以两者给出**同一组索引**。数值验证（`start=0/13/100`，`end-start=64`）：

```
start=0  : tgt [0,7,14,21,28,35,42,49,56,64]  in [0,7,14,21,28,35,42,49,56,64]  same=True
start=13 : tgt [13,20,27,34,41,48,55,62,69,77] in [13,20,...]                 same=True
start=100: tgt [100,107,...164]                in [100,107,...164]              same=True
```

**所以只需在 yaml 里把 `target_frame_select_type: random` 改成 `uniform`，
并把 `num_target_frames` 从 12 改成 10（= `num_input_frames`），即可严格自重建。**

⚠️ **但这是「数学巧合成立」，不是「代码保证」。** 必须在执行清单里加一步
**运行时断言**（§8 第 7 项）：在真实 batch 上取 `data["index"]`，
校验 `index[:10] == index[10:]`（`dataset.py:237` 把两段拼成一个 `index` 张量）。
断言失败就停下来查，不靠推理。

还有一处要注意：`reverse_input_prob: 0.5` 会**倒序** input（`dataset.py:170-171`），
集合不变但顺序变。stage2 是**相邻成组**（`group_size=2`），倒序会改变分组配对。
本实验保留 0.5（属数据增广，且 target 侧不受影响），但要记录：
**训练时「哪两张在同一个 group」是随机的**。若后续怀疑分组影响，可单独设 0 复跑。

### 3.1 视角数迁移的风险（初稿这段有三处事实错误，已改正）

**先改错：`num_input_frames: 32` 就是「喂 32 个视角」，不是「窗口上限」。**

初稿写「32 是从多少帧的窗口里选的**上限**，不是固定喂 32 个视角」——**这是错的**。
核 `dataset.py:163,165`：`np.random.choice(frame_idx, num_input_frames)` 与
`np.linspace(0, len(frame_idx)-1, num_input_frames)` —— **它就是输入视角的个数**。
窗口由 `min_frame_dist` / `max_frame_dist` 控制（`dataset.py:105-136`），是另一个参数。
初稿把两者混为一谈。

同理，「stage-1 配方是标量 8」也是错的：`train_stage1.yaml:47` 是
`batch_size_per_gpu: 8`，标量 8 是**每卡 batch**，与视角数无关。

**改正后的事实表：**

| 配置 | `num_input_frames` | `num_target_frames` | `group_size` | `resize_h` | `square_crop` |
|---|---|---|---|---|---|
| `train_stage1.yaml` | **32** | 12 | 4 | 270 | false |
| `train_stage3.yaml` | 32（另有 `num_views: [16,32,64,128]` 桶） | 6 | 4 | 544 | false |
| `inference.yaml` | 16（`kmeans` 选取） | 0 | 4 | 540 | false |
| **本实验** | **10** | **10** | **2** | 448 | **true** |

**⚠️ 而且「`mvp.pt` 到底经过哪几段训练」这件事，我不能从头部形状或一份 yaml 断定。**
头部 `1984 = 64×31` 只能证明它的 `patch_size=8 / sh=1 / opacity_degree=2`，
**不能证明它跑过 stage3、更不能证明它用过 128 视角**。初稿那句「mvp.pt 是用
stage-3 配方训过」属于推断，已删除。这一点列为 §11 待核实项。

**风险判断（不依赖上述推断）：**

| 证据 | 内容 | 方向 |
|---|---|---|
| A | `mvp/README.md:60-70` 的 10 视角主榜 25.394 用的就是 `mvp.pt`，说明 10 视角能跑且是最好成绩 | 支持可用 |
| B | 只有 stage2/stage3 与视角数相关，且是**序列长度**问题，不是权重形状问题（`mvp.py:408,413,416`） | 支持可用 |
| C | 同权重只改 `group_size`：10 视角 gs1 26.897 / gs2 25.394 / gs5 24.220（`mvp/README.md:65-71`），**摆动 2.7 dB** | ⚠️ 说明对聚合结构敏感 |
| D | 本实验 `group_size` 必须从 4 改 2（10 不能被 4 整除），**这本身就是一个未测量的变量** | ⚠️ 与视角数迁移混在一起 |

**结论：风险中等，且无法与 `group_size` 4→2 的效应分离**（两者同时变）。
这一点必须在报告里声明，不能把 5K 的表现全归给「视角数迁移」。

### 3.2 阶段验收门（用词已改：不叫「迁移失败」）

初稿的「5K PSNR 不涨 = 10 视角迁移失败」**归因过强**：不涨可能来自学习率、
有效 batch（`batch_size_per_gpu` 1~2 vs 官方 8）、EMA、降阶损失、数据预处理差异。

**改为「阶段验收」，判据与处置分开：**

| 步 | 判据 | 处置 |
|---|---|---|
| 0 | §6.1 等价性测试通过（**这是转换正确性的唯一判据**） | 否则先修转换 |
| 5K | `ctx_psnr_mean` > step-0 且逐场景配对增益中位数为正 | 继续跑 |
| 5K | 未通过 | **暂停诊断**（不叫失败）：依次查 lr/warmup、有效 batch、EMA 开关、数据预处理、`group_size`；每项单独出结论 |

**必须冻结的配方（否则「同 85K 步」不等于「同训练量」）：**

| 项 | 值 | 理由 |
|---|---|---|
| `lr` | 2e-4（与 `train_stage1.yaml:55` 同） | 不因 batch 变小而改，否则引入第二个变量 |
| `warmup` | 3000（官方同） | 同上 |
| `grad_accum_steps` | 1（官方同） | 不用梯度累积凑等效 batch——那会改变优化动力学 |
| `batch_size_per_gpu` | 1 或 2（**实测决定，写死并记录**） | 变小后**有效 batch 必然小于官方 8**，这是本实验的既存差异，必须声明 |
| EMA | 与官方同（开启，decay 不覆盖） | 见 `STAGE1_ALIGNMENT.md` 的 EMA 恢复坑 |
| `train_steps` | 85,000 | 与 1-b 对齐 |

> ⚠️ **有效 batch 差异是硬伤，无法消除。** 官方 `batch_size_per_gpu: 8`（8 卡 = 64），
> 本实验若只能跑 1，8 卡 = 8，**相差 8 倍**。这会直接影响收敛速度与最终质量。
> 报告必须写明「本实验有效 batch = N，官方为 64」，不能让读者以为「85K 步等价」。
> 若显存允许 `batch_size_per_gpu=2`（8 卡 = 16），优先取 2。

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
| **训练集覆盖** | **10,581 中 10,347 与 `dl3dv_train.txt` 的场景 ID 重合** | `comm -12` 实测 |
| 场景 ID 一致 | ✅ 与 480P 逐一相同（前 3 个比对） | `basename` 比对 |

**⚠️ 这只证明训练集覆盖，不证明评测集可用。** 见 §4.1.1。

### 4.1.1 初稿漏了两件事：test 集与清单格式

**① 50 号读的是 `data_root/test/<sid>/`，而 §4.1 只核了训练集。**

`50_eval_context_fit.py:315`：

```python
scene_dir = os.path.join(args.data_root, "test", sid)
jp = os.path.join(scene_dir, "opencv_cameras.json")
```

现有 `23_prepare_dl3dv.py` 默认 `--subset train`（`:264`，`choices=["train","test"]`），
产出 `<out_root>/train/<sid>/`。**只转训练场景，评测目录 `test/` 不会自动出现**，
50 号会全部落进 `skipped`（`:317-319` "no json"）→ `:372` 直接 `ERROR 没有一个场景可评`。

**必须两套都转**：
- `23b --subset train` → `<out>/train/`（约 10,347 场景）
- `23b --subset test` → `<out>/test/`（monitor31 或 140 场景的 fixture 全集）

**还要检查 train/test 无交集**——`23_prepare_dl3dv.py` 的 `--scenes-file` 过滤是
「只转清单里有的」，但它**不阻止你把同一个 id 同时放进两个 subset**。
须在产物上跑一次 `comm -12 <(ls out/train) <(ls out/test)`，**结果必须为空**。

**② MVP 的清单是「相机 JSON 路径」，不是场景 ID，不能直接复用。**

实测两个仓的清单格式不同：

| 文件 | 格式 | 例 |
|---|---|---|
| 服务器 `MVP/data/dl3dv_train.txt`（10,347 行） | **绝对路径** | `/data/sata/.../dl3dv_480_fs/train/0003dc.../opencv_cameras.json` |
| 本机 `MVP/data/dl3dv_train.txt`（9,995 行） | **相对路径 + `dl3dv_undistort_hr` 前缀** | `dl3dv_undistort_hr/970a5c.../opencv_cameras.json` |

**两个仓的清单内容都不一样**（10347 vs 9995 行，前缀也不同）。所以「场景 ID 相同
就能复用清单」是错的——**必须为 960P 产物重建一份指向新路径的清单**：
- 训练清单：`<out>/train/<sid>/opencv_cameras.json` 的路径列表
- 评测清单：`monitor31_scenes.txt` 这类**纯场景 ID** 列表（50 号 `--scenes-file` 用它）

**③ fixture 必须逐场景核对帧身份，不能只查「总帧数 > 最大索引」。**

`50_eval_context_fit.py:334-337` 只检查 `max(ctx+tgt)+1 <= len(frames)`。
但 960P 与 480P 的**帧数可能不同**（实测 960P 前三个场景 330/358/355 帧，
fixture 的 `maxidx=99`），所以帧数检查会通过，**但索引 99 对应的到底是哪一帧、
它的相机与图像是否与 fixture 生成时一致，没被验证**。

必须加的检查（写进 `02b_make_ctx10_fixture.py`）：
1. 对每个场景，读 `opencv_cameras.json` 的 `frames[i]["file_path"]`，
   **把索引 → 文件名 的映射落盘**，与 480P 侧的同一映射逐项比对；
2. 若文件名不一致（帧抽样不同），**重新按 960P 生成 fixture，不复用 480P 的索引**；
3. fixture 的 SHA256 记录在案，后续所有评测必须用同一份。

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

### 4.3 预处理契约：**训练与评测是两条不同路径，必须显式对齐**（初稿混写成一条）

初稿把训练侧的补丁与评测侧的官方预处理混在一起描述。**它们是两套代码，参数不同：**

| 路径 | 实现 | 目标尺寸公式 | 插值 | 裁剪 |
|---|---|---|---|---|
| **训练**（MVP `dataset.py:59-79`） | `resize_and_crop`（本机 `MVP/dataset.py:15-36`） | `resize_h=round(448/32)*32=448`<br>`resize_w=round(int(448/540*960)/32)*32 = 800` | **`cv2.resize`**（默认 bilinear） | 裁 `448×448`，横裁 `(800-448)/2 = 176` px |
| **评测**（FineSplat `src/utils/dataset_utils.py:22-107`） | `_resize_to_cover` + `_center_square_crop` | `h = mcfg.data.resize_h`，`w = mcfg.data.resize_w` | **Lanczos**（`resize_mode="lanczos"`） | 裁 `min(h,w)`，横裁 `(w-h)/2` |

**两条路径的差异（在 448 下都会实际体现）：**

| 项 | 训练 | 评测 | 影响 |
|---|---|---|---|
| 宽度 | **800**（按 32 对齐） | **796**（不按 32 对齐） | 缩放到 448² 后的**采样相位不同**，同一像素对应的原图位置差约 0.5px |
| 插值核 | `cv2.resize` bilinear | Lanczos | 频域响应不同，LV 侧 PSNR 有系统性偏移 |
| 横裁量 | 176 px | 174 px | 裁掉的区域不同 |

**这是既存事实，无法在本实验内消除**——训练必须按 32 对齐（tokenizer 要求），
评测按原图比例。**必须做的事：**

1. **量化这个差异**：在同一帧上分别走两条路径，比对 `(h, w, 裁切偏移, 内参)`，
   输出到 CSV，写进报告。**不能假设「都 square_crop=true 就一致」**（初稿的错）。
2. **判断是否可忽略**：若 PSNR 差 < 0.1 dB，声明「可忽略」；若 > 0.3 dB，
   必须报「本实验的评测数字含约 X dB 的预处理偏移」，或改成
   评测侧也走 32 对齐（那会偏离官方评测协议，需单独授权）。
3. **补丁版本列入执行依赖**：`stage1ab_setup.py` 的 `square_crop` 补丁只作用于
   **FineSplat 仓的 `dataset.py`**（`NEW_PP_TAIL` 写的是 `cv2.resize` 那条）。
   MVP 仓是否已打补丁要单独确认——**我核过服务器 `MVP/dataset.py:59-79` 已带
   `square_crop` 参数，本机 sibling `MVP/` 也带**（`dataset.py:15`），
   但**这是 MVP 上游自带还是被我们改过，我没查 git blame**，列为 §11 待核实。

### 4.4 448² 从 960×540 来的真实倍率

```
resize_h = 448, patch = 8 × 4 = 32
  resize_h = round(448/32)*32   = 448
  resize_w = round(int(448/540*960)/32)*32 = round(796/32)*32 = 800
960×540  →  cover 到 800×448（横向 0.833×、纵向 0.830×，等比）
         →  中心裁 448×448，横裁 176 px
```

**从 960×540 到 448×448 是「横向裁剪 + 纵向 0.83× 轻微下采样」，不是上采样。**

| 数据源 | 有效区域 | 到 448² 的倍率 | 判定 |
|---|---|---|---|
| 480P（480×270） | 270×270 | **1.66× 上采样** | ❌ 训练超分自己的插值模糊 |
| **960P（960×540）** | **540×540** | **0.83× 下采样** | ✅ 有真实信息支撑 |

**⚠️ 措辞纠偏：不能称之为「4K 信息量」。** 960P 卷的原始 `transforms.json` 里
`w/h = 3840×2160`，但**实际图像是 960×540**（实测 PNG 头）。这个卷是从 4K 降采样来的
960P，**它不含 4K 的高频**。正确说法是「960×540 的 540 像素纵向有效区，
到 448² 是 0.83× 下采样，仍在上采样边界之内」。这样站得住，「4K 信息量」站不住。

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
每视角高斯        = 3136 × 8² = 200,704      ← 每像素 1 个，与 1-a 密度相同
10 视角总高斯     = 2,007,040  ≈ 200 万
```

| 配置 | 每视角高斯 | 真实密度（高斯/像素） | 10 视角总高斯 | 占 1-a |
|---|---|---|---|---|
| 1-a（224², p4, gpp16） | 50,176 | **1.0** | 501,760 | 1.0× |
| 1-b（224², p4, gpp4） | 12,544 | **0.25** | 125,440 | 0.25× |
| **本实验（448², p8）** | **200,704** | **1.0** | **2,007,040** | **4.0×** |

**高斯数是 1-a 的 4 倍，但密度完全相同——多出来的 4 倍全是像素。** 1-a 在 224² 下
8 卡 dmon 峰值已 **58.1 GiB**（`STAGE1_EXECUTION_PLAN.md:608`，80 GiB 卡）。

但要公平算：那个 58.1 GiB 含 stage3 的 `32v × 6400 token` attention（面积项）。
本实验是 **10v × 2000 token**（单样本比 32v 的 6400 小 3.2 倍），batch 也可很小。
**不是「4 倍高斯 = 4 倍显存」，必须实测。**

### 5.2 两个降级手段（**没有「降 gpp」这一项**）

| 优先 | 手段 | 代价 |
|---|---|---|
| 1 | `batch_size_per_gpu: 1` | 有效 batch 变小（见 §3.2 硬伤声明），步速变慢 |
| 2 | `grad_checkpoint_every: 1` | 官方默认就是 1，无需改 |
| ~~3~~ | ~~降 `gpp` 64→32/16~~ | ❌ **不成立**。`mvp.MVPModel` 的 `gaussian_decoder` 输出维度写死 `patch_size²`（`mvp.py:312-318`），没有 `gaussians_per_patch` 这个键。要「降低每 patch 高素数」必须**换实现**（改用 `mvp_offset` 的子网格），不是改配置。 |

**`patch_size` 也不能降**——降了就退回 patch=4 体系，与 1-a 无区别。

**所以显存不够时只有一条路：降 batch。** 若 `batch_size_per_gpu=1` 仍 OOM，
说明这个配置在 80 GiB 卡上不可行，必须回到设计层（降分辨率或换 `mvp_offset`
做子网格采样），那是新决策而非调参。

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
| 5K 阶段验收（§3.2） | 5,000 | **4 ~ 8 h**【推测】 |
| 85K 正式 | 85,000 | **70 ~ 142 h（3 ~ 6 天）**【推测】 |
| 960P 数据转换（train + test 两套） | — | **6 ~ 10 h**【推测】 |
| 转换等价性测试（§6.1） | — | ~0.5 h（纯 CPU 或单卡） |
| 200 步冒烟 | 200 | ~0.2 h |

**必须实测后才能给领导可信数字。**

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
| -6.9（scale_bias） | 0.125 | 0.001 | 125× |

**所以初稿的整个「近透明 / 近不透明」论证作废。** 正确表述：

- `opacity_bias=-2.0` 且预测 DC=0 时，初始 α ≈ **0.36**，是中等透明，**不过曝也不全透明**
- **但真实权重里 `dc_pred` 不是 0**——`mvp.pt` 训过 100K+ 步，它学到的 DC 是任意实数
- 因此 **step-0 的 α 分布必须实测**（统计转换后 `(dc+bias)×0.2821` 经 sigmoid 的
  分位数），不能靠初始值推理

**「64 层叠加」这个说法也不成立。** 64 是**每 patch 的高斯数**（= 8² 像素），
沿一条视线的实际叠加层数取决于场景深度与高斯尺度，**与 64 没有直接关系**。
初稿用「64 层」论证过曝风险，属于混淆了「空间密度」与「视线方向层数」。

### 6.3 仍然保留的定性检查（便宜，作为补充而非判据）

等价性测试通过后，再做三项廉价检查，用于**发现转换之外的问题**：

| 检查 | 判据 | 若失败说明 |
|---|---|---|
| `render` 无 NaN/Inf | 必须 | 数值溢出，可能是 scale 或 depth 问题 |
| `render` 值域 | 落在 `[0, 1]`（渲染器输出已 clamp 或近饱和） | 若大面积 0/1，查 `scale_bias` 是否适用 448 |
| 逐场景 `psnr vs flat_baseline` | 高于 flat 基线 | 若低于均值填充，说明模型完全没工作 |

**`opacity_bias` / `scale_bias` 取 `mvp.pt` 原值（-2.0 / -6.9）**，理由不变：
它们是配 patch=8 + per-pixel 布局调的，与本实验这两项一致。
**但「一致」不等于「最优」**——若 5K 阶段验收发现渲染系统性偏暗/偏亮，
再考虑调 bias，且必须作为独立变更记录。

**实施**：等价性测试与定性检查都不需要训练，单卡 30 分钟内可跑完。
可复用 `50_eval_context_fit.py`（改造后支持 10 视角，见 §7），也可写一个最小前向脚本。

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

若一定要回答「分辨率贡献多少」，需要**同起点、同数据、同视角、同 opacity/group、
同有效 batch、同步数**，只差分辨率的对照臂。问题：448²/8 与 224²/4 的 token 数相同
（都是 56²），所以 224² 臂的**计算量小很多**——两者「配平」要么按样本数（224 臂多跑
步数），要么按算力（448 臂少跑步数），**必须预先声明配平方式**，否则又是一笔糊涂账。

**建议：本轮只做 A。** 把 B 列为「若 A 通过后，是否需要归因」的下一个决策，
并写明它需要额外 1 次训练（224² 臂，步速约 1/3，预估 30~50h）。

**必报的一列**：`flat_baseline_psnr`（均值填充基线，50 号 `:210` 每个场景都算）。
它跨场景、跨分辨率可比，比绝对 PSNR 稳得多。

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

**⚠️ 场景完整性要求**：正式评测必须**固定场景集全跑成功**，不能只对「未跳过的子集」
报均值。50 号的 `summary.json` 里有 `n_scenes` / `n_skipped` / `skipped` 三项，
判定时必须检查 `n_skipped == 0`（或所有 skip 原因都属于「该场景本就缺 json」）。
**不同步数之间若跳过集合不同，均值不可比。**

---

## 8. 执行步骤（编号脚本，落点按 AGENTS.md）

> 训练主体进 `finesplat/`；**只在蓝区 H100 跑的 sbatch 入口**进 `canada_h100/`（薄壳）。

### 8.1 脚本清单

| 序 | 落点 | 内容 | 依赖 |
|---|---|---|---|
| 1 | `finesplat/23b_prepare_dl3dv_960.py` | 960P 转换（`SCALE=4.0`、`images_4/`、**`--subset train\|test` 两套**） | — |
| 2 | `finesplat/24_audit_dl3dv_pose.py` | 复用，对新产物做位姿对拍 | 1 |
| 3 | `finesplat/02b_make_ctx10_fixture.py` | 从 960P 产物生成 `eval_ctx10_self.json`（ctx≡tgt），**落盘索引→文件名映射 + SHA256** | 1 |
| 4 | `finesplat/50_eval_context_fit.py` | **加 `--self-consistency` 模式 + `--fixture` 参数**，`choices` 去限制 | 3 |
| 5 | `finesplat/mvp_pt_to_p8_op0.py` | `mvp.pt` → opacity 9→1 转换，**含 §6.1 等价性自检** | — |
| 6 | `finesplat/01c_check_preproc_parity.py` | **新增**：同一帧走训练/评测两条预处理，比对尺寸/内参/裁切偏移，落 CSV | 1 |
| 7 | `finesplat/configs/stage1/exp448_p8_10v.server.yaml` | 完整配置（`target_frame_select_type: uniform`、`num_target_frames: 10`、`group_size: 2`） | 5 |
| 8 | `finesplat/01d_check_self_consistency.py` | **新增**：在真实 batch 上断言 `index[:10] == index[10:]` | 7 |
| 9 | `canada_h100/43_exp448_smoke_job.bash` | 200 步冒烟：loss 有限 / 8 卡同步 / dmon 峰值 / ckpt head 1472 行 / **帧身份断言** | 1,7 |
| 10 | `canada_h100/44_exp448_formal_job.bash` | 正式 85K，改自 `38` 号（preflight 断言 + watchdog 增量评测） | 9 |
| 11 | `canada_h100/45_exp448_report.sh` | 进度查看，改自 `39` 号 | — |
| 12 | `finesplat/test_mvp_offset_conversion.py` | 补用例 `(1472, ...)`（现有 4 例只覆盖 224/92/368） | 5 |

**三项初稿漏掉的关键脚本，用粗体标出：序 3（fixture 帧身份）、序 6（预处理契约）、
序 8（自一致断言）。** 这三项不做，实验口径就是含混的。

### 8.2 执行顺序与门禁

```
1（数据转换，train+test 两套）
  → 1b 检查 train/test 无交集（comm -12 必须为空）
  → 2（位姿对拍，960P vs 480P 同场景位姿应逐位相同）
  → 6（预处理契约量化，产 CSV，决定是否需要额外声明）
  → 3（fixture + 帧身份映射）
  → 5（权重转换）+ 6.1 等价性测试【硬门，不过则停】
  → 12（单测）
  → 7（配置）+ 8（自一致断言）【硬门，不过则停】
  → 9（200 步冒烟）
  → §6.3 定性检查 + step-0 评测【硬门】
  → 10（正式 85K）
  → 11（监控）
  → 5K 阶段验收【关键决策点】
  → 评测 80K/85K
  → 回填 EXPERIMENTS.md 与本文件
```

**硬门（不过就停，不许往下）**：§6.1 等价性、序 8 自一致断言、step-0 定性检查。

**⚠️ 全部等待 1-b 训练结束、用户明确指令后再执行。本文件只做设计。**

---

## 9. 已知陷阱

| # | 陷阱 | 后果 | 处置 |
|---|---|---|---|
| 1 | `23_prepare_dl3dv.py` 的 `SCALE=8.0` 与 `images_8` 是 480P 专用 | 用于 960P 会算出错误内参（差 2 倍） | 必须新增 23b，不改 23 |
| 2 | `50_eval_context_fit.py:331` 拒绝 `ctx ∩ tgt ≠ ∅` | **自一致 fixture 100% 被跳过**，`:372` 报「没有一个场景可评」 | 加 `--self-consistency` 分支（§7.3），**不是**只改 choices |
| 3 | 无 `eval_ctx10` fixture | `:301` FileNotFoundError | 新增 `02b` 生成，且落盘帧身份映射 |
| 4 | `mvp.py:254-263` 的 `inference_mode` 分支把 PRoPE 写死 `960×544` | 用 inference 模式载入 448² 会 seqlen assert 失败 | **训练/评测都必须走 `train_stage == 1` 分支**，绝不用 `inference` 段配 448² |
| 5 | `mvp.pt` 的 `opacity_degree=2` vs 目标 0 | `strict=True` 加载会 shape mismatch | 走转换脚本 + `strict=False` + 逐键断言 + §6.1 等价性测试 |
| 6 | 对 1984 行调 `mvp_offset._expand_gaussian_head` 会抛 `ValueError` | 它按 `opacity_dim=1` 算 `d_old=23`，`1984/23=86.3` 不整除 | 本实验**不用** `mvp_offset`，用 `mvp.MVPModel` + 新写 9→1（§2.4） |
| 7 | 10 视角不能被 `group_size=4` 整除 | `mvp.py:408` 的 `rearrange(g=v//group_size)` 除不尽 → RuntimeError | 用 `group_size=2`（10=5×2 ✓）。**但这是相对 `mvp.pt` 的未测量变量**（同权重 gs4→gs2 可差 1 dB 量级），必须在报告里声明 |
| 8 | `55_eval_local_31.sh:40` 与 `51` 号按 `{224:"1a", 92:"1b"}` 自动判阶段 | 1472 行 → 判定空 → 报错退出 | 显式传 `CONFIG=`，或先扩这两个脚本的字典 |
| 9 | DDP 8 卡不可逐位复现 | 同配置重跑有 ~2.7e-4 差异 | 判定阈值不能设过严（参照 `STAGE1_ALIGNMENT.md:465`） |
| 10 | 960P 与 480P 场景 ID 相同、目录名不同 | 若误放同一 `data_path` 会静默混用 | 输出到独立根目录（`dl3dv_960_fs`），配置显式指向 |
| 11 | **MVP 训练清单是「json 路径」不是「场景 ID」** | 直接复用 480P 清单会仍指向 `dl3dv_480_fs` | 为 960P 产物重建清单（§4.1.1） |
| 12 | **50 号读 `data_root/test/`，而 23b 默认只转 train** | 评测全跳过 | `--subset train` 与 `--subset test` 都要跑 |
| 13 | **训练 `resize_w=800`（32 对齐）vs 评测 `796`** | 同一帧两条路径的像素相位差约 0.5px，PSNR 有系统偏移 | §4.3 量化并声明 |
| 14 | **`target_frame_select_type: random` 与 `input: uniform` 不同组** | 达不到「10 进 10 出自重建」 | 改 `uniform` + 运行时断言 `index[:10]==index[10:]` |
| 15 | **`opacity_bias` 加在 SH DC 上，不是 sigmoid 前** | 用 `sigmoid(-2)=0.119` 会把初始 α 低估 3 倍（真实 0.363） | §6.2 已修正，勿再用旧算法 |

---

## 10. 与领导汇报时必须写清的五句话（**初稿有三句过强，已改**）

1. **「这不是 FineSplat 三段的第五个臂，是换体系。」** 分辨率、patch、视角数、
   起点、模型类、预处理六项全变，**与前三个臂的数字不可直接比**。
   （纠正：初稿写「gpp ×4」——**gpp 不是变量**，MVP 永远是每像素 1 个高斯。）

2. **「本实验选择不转换 tokenizer，直接用 MVP 官方 patch=8 权重。」**
   FineSplat 三段的 `image_tokenizer` 是 `(256, 192)`（patch=4），本配置需要
   `(256, 768)`（patch=8），`load_state_dict` 原样加载会 size mismatch。
   `mvp.pt` 实测 `(256, 768)`，形状匹配、零转换。
   （纠正：初稿说「只能是 mvp.pt、物理上载不进去」——**形状不匹配 ≠ 不能迁移**，
   跨 patch 转换技术上可做，我们选择不做。）

3. **「`mvp.pt` 与目标配置差五项，其中只有第一项是分辨率。」**
   ① 分辨率 270→448（主变量）② 视角 32/12→10/10（主变量）
   ③ `group_size` 4→2（被迫，10 不被 4 整除）④ `opacity_degree` 2→0（信息损失）
   ⑤ `square_crop` false→true（预处理变了）。
   **报告不得把增益全部归因于分辨率**——`group_size` 4→2 的实测影响可达 1 dB 量级。
   （纠正：初稿说「只差三处」，漏了 ③ 和 ⑤。）

4. **「448² 有真实信息支撑，但不要说『4K 信息量』。」**
   从 960×540 到 448² 是 0.83× 下采样 + 横向裁剪；用 480P（480×270）做 448²
   则是 1.66× 上采样，等于训练超分自己的插值模糊。**960P 是前提。**
   但 960P 卷本身是 4K 降采样来的 960×540，**不含 4K 高频**。

5. **「本实验的 PSNR 是自重建口径，与官方 held-out 数字不可比。」**
   target ≡ context（同一组 10 帧），模型看过被评的图。官方
   `evaluate_stage1_native.py` 强制 `ctx ∩ tgt = ∅`，本实验主动偏离，
   **必须声明**。代价是只有 PSNR，没有 SSIM/LPIPS。

---

## 11. 待核实清单

| # | 项 | 核实方式 |
|---|---|---|
| 1 | 真实 s/step | 首 5K 后读 `Iter Time` 中位数，回填 §5.3/§5.4 |
| 2 | 显存峰值（batch 1 / 2） | 200 步冒烟 + dmon |
| 3 | **`mvp.pt` 实际经过哪些训练阶段** | **不能从头部形状或单份 yaml 断定**。查官方发布说明/训练日志；初稿「用 stage-3 配方训过」的推断已删除 |
| 4 | 转换后的 opacity α 实际分布 | §6.2 的定量统计：转换后 `(dc+bias)×0.2821` 经 sigmoid 的分位数（p5/p50/p95），**不能靠 DC=0 的初始值推理** |
| 5 | 960P 转换的实际耗时与产物体积 | 先转 30~50 场景小试测速 |
| 6 | fixture 帧身份在 960P 上是否仍可用 | **必须逐场景比对 `frames[i]["file_path"]`**，只查帧数不够（§4.1.1 ③） |
| 7 | `patch_factor=4` 的 resize 对齐 | **已核**：`dataset.py:65` 与 `data/dataset.py:83` 用 `patch = patch_size × patch_factor = 32`；448/32 = 14 ✓ 整除，无需改 |
| 8 | **MVP 仓的 `square_crop` 是上游自带还是我们改的** | `git -C MVP log -p -- dataset.py` 查；影响「预处理契约」的可信度 |
| 9 | **960P 的 `images_4` 与 `transforms.json` 的 w/h=3840×2160 关系** | 已实测图像是 960×540、json 写 3840×2160 → **必须确认 `/SCALE` 该用 4.0 而不是 8.0**，即图像是 4K 的 1/4 还是 1/8。用一张图的实际像素数反算（已确认 960，故 SCALE=4 正确） |
| 10 | **评测 fixture 与 960P 帧数是否兼容** | 960P 前三个场景 330/358/355 帧 > fixture maxidx=99，兼容；但需逐场景确认，短场景（若 <100 帧）会被 `:335` 跳过 |

---

## 12. 本轮不做什么（边界声明）

| 不做的事 | 原因 |
|---|---|
| 448² 之外的更高分辨率 | 数据源止于 960×540 |
| 单独消融 `group_size` 4→2 | 它是被迫附带，不单独成臂；但报告必须声明其影响 |
| 单独消融 `opacity_degree` 2→0 | 同上，且它同时是「信息损失」 |
| 归因「分辨率贡献多少」 | 单臂无法分离五个差异，见 §7.4 选项 A/B |
| 从 FineSplat 三段续训 | tokenizer 形状不兼容，且五处体系差异使迁移收益低 |
| 评测 SSIM/LPIPS | 50 号只算 PSNR；要三指标得改主评测器，另行评审 |
