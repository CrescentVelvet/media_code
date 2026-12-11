# 实验方案：448² / patch=8 / 10 视角严格自重建（MVP 官方配方延续）

> 立项 2026-12-10。**状态：v3（两轮外部审查后修订），仍为设计稿，未提交任何作业。**
> 服务器当前有训练在跑（1-b 正式段），本文件只做设计与论证。
> 凡标【推测】的数字，均须以首 5K 实测校正后回填。

## 修订记录

| 版本 | 日期 | 变更 |
|---|---|---|
| v1 | 2026-12-10 | 初稿，622 行。**自我标为「定稿」，标注已撤回** |
| v2 | 2026-12-10 | 第一轮审查后修订：修正 1 个框架性错误（gpp 不是变量）、5 个事实错误，补 3 个缺失脚本 |
| **v3** | 2026-12-10 | 第二轮审查后修订：**7 条全部成立**。修正 v2 新引入的 3 个错误（`index` 字段不存在、gpp 算术算错、`[0,1]` 硬门误杀），补 4 项缺失定义（动态桶配置键、训练状态语义、场景集冻结、50 号四处改动） |

### v3 修正清单（第二轮审查，逐条核实后全部采纳）

| # | 审查意见 | 我的核实 | 处置 |
|---|---|---|---|
| 1 | 自重建断言与倒序冲突，且取错 batch 字段 | ✅ **成立**。`data/dataset.py:214-220` 返回 `input_indices`/`target_indices`，**无 `index`**（那行被注释）；`reverse_input_prob=0.5` 会让逐位比失败 | §3.0.3 重写：改用 `sorted(input)==sorted(target)` 集合断言 |
| 2 | 没有统一训练入口，配置可能改了不生效 | ✅ **成立**。`38` 号跑 `train_stage3.py` → `data/base_dataset.py:11-13` 只读 `training.num_views/target_views/res_dict`（**列表**），不读 `data.num_target_frames` | §3.0.2 新增动态桶配置；§3.2.1 补训练状态语义 |
| 3 | 预处理补丁落点写错，「无法消除」理由不成立 | ✅ **成立**。`stage1ab_setup.py:264` 的 `MVP_PATCHES` 改的是 **`$MVP/data/dataset.py`**，不是 FineSplat；且 tokenizer 只要求最终 448 能被 8 整除，800/796 是协议选择 | §4.3 重写（错 1 + 错 2） |
| 4 | step-0 硬门可能误杀 | ✅ **成立**。`mvp.py:484-499` 训练分支返回 raw render **无 clamp**，`clamp(0,1)` 只在 `:654` inference 分支 | §6.3 降为诊断项；删 `scale_bias` 那行（走 exp 不走 sigmoid） |
| 5 | gpp 修正中又引入算术错误 | ✅ **成立**。`patch=4,gpp=16` → `side=4, stride=1`，密度 **1.0**；`patch=4,gpp=4` 才是 0.25。且 **1-a 用的是 `mvp.MVPModel`** 不是 `mvp_offset` | §0.1 / §2.4 重写，附正确 stride 表 |
| 6 | 备选对照臂仍不能隔离分辨率 | ✅ **成立**。v2 一边说「只差分辨率」一边改 patch。且「按样本数配平需 224 多跑」写反了 | §7.4 选项 B 改为 **同 patch=8**；配平表述修正 |
| 7 | 评测完整性有绕过口子，汇总改造未列全 | ✅ **成立**。「缺 json 可 skip」就是漏洞；`50:417-428` 仍算 gap 并出 verdict，`None` 会让 `%.2f` 抛 TypeError | §7.5 三步封死；50 号改 4 处 |

**另两句建议也已采纳：**

- 「flat baseline 不天然跨场景/跨分辨率可比」→ §7.4 削弱表述，主指标仍是 PSNR 配对差值。
- 「`mvp.pt` 是官方 Stage-1 产物、训过 100K+」与「履历待核实」口径矛盾 → §0.1 统一为
  **只知道权重形状，不知道训练履历**，凡涉履历一律【待核实】。

### v2 修正清单（第一轮，保留备查）

| # | 审查意见 | 核实 | 处置 |
|---|---|---|---|
| 1 | `target_has_input=true` ≠ 10 进 10 出自重建 | ✅ `dataset.py:148` 先随机抽 target、`:165` 独立抽 input | §3 重写 |
| 2 | 新 fixture 会被 50 号全部跳过 | ✅ `:331-333` 拒绝交集 | §7.3 `--self-consistency` |
| 3 | 缺分辨率对照 | ✅ 单臂无法分离差异 | §7.4 选项 A/B |
| 4 | opacity 数值错（`sigmoid(DC×bias)`） | ✅ `mvp.py:464` bias 加在 DC 上，α=0.363 非 0.119 | §6.2 重算 |
| 5 | 预处理两条路径混写 | ✅ 800(cv2) vs 796(Lanczos) | §4.3（v3 再改） |
| 6 | 缺 960P 测试集与清单重建 | ✅ 清单是 json 路径；50 号读 `test/` | §4.1.1 |
| 7 | 5K 判定归因过早 | ✅ | §3.2 阶段验收 |
| 8 | 「只能用 `mvp.pt`」过强 | ✅ 形状不匹配 ≠ 不能迁移 | §2 改措辞 |
| 9 | 「gpp16 在 MVP 无法表达」错 | ✅ `16 = 4²` | §0.1 |
| 10 | `num_input_frames=32` 非窗口上限 | ✅ 就是视角数 | §3.1 |
| 11 | 「只差三处」漏 group/裁剪 | ✅ | §2.3 五项表 |
| 12 | 降 gpp 不是配置级选项 | ✅ 无此键 | §5.2 删除 |
| 13 | 不能称「4K 信息量」 | ✅ | §4.4 改措辞 |

---

## 0. 一句话

在 **448×448 输入、patch_size=8、SH1、opacity_degree=0、group_size=2** 的前提下，
**从 MVP 官方权重 `mvp.pt` 续训**，训练与评测都用 **10 视角严格自一致口径**
（context 与 target 是**同一组 10 帧**），回答「**448² 这套配置续训是否可行、
相对零样本是否有实质增益**」。

> **v3 措辞纠正**：v2 写「把输入分辨率从 270/544 抬到 448²」，**不准确**。
> 相对 `train_stage1.yaml` 的 `resize_h: 270`，448 确实是提高；
> 但相对 `train_stage3.yaml` 的 `resize_h: 544`（**544×960 才是更大的画幅**），
> 448² 是**更小**的像素总量（448² = 200,704 vs 544×960 = 522,240），
> 只是纵横比从 16:9 变 1:1、且**每像素覆盖更大视野范围**。
> 所以不能说「提高分辨率」，只能说「换成 448² 方形画幅」。
> 见 §4.4 与 §7.4。

### 0.1 必须纠正的框架性错误：gpp 不是变量

初稿写成「更高分辨率 **+ 每 patch 更多高斯**」，**这是错的，必须删掉**。

`mvp.MVPModel` 的 `gaussian_decoder` 输出维度写死为
`patch_size² × (3 + color + 3 + 4 + opacity)`（本机 `MVP/model/mvp.py:313-318`），
配合 `align_to_pixel: true`，**永远是「每像素 1 个高斯」**。

**⚠️ v2 这一段又引入了新的算术错误（v3 修正）：**

| 说法 | 判定 |
|---|---|
| 「每 patch 64 高斯」是比 MVP 更密 | ❌ 错。MVP 原配方就是 `8² = 64`，未改 |
| 「gpp=64 是独立自变量」 | ❌ 错。`mvp.MVPModel` 里 `gpp ≡ patch_size²`，不是旋钮 |
| 「1-a 用 `mvp_offset`」 | ❌ **错**。核 `configs/stage1/app_backbone_pretrain.server.yaml:14` = `class_name: model.mvp.MVPModel`。**1-a 用的是 MVP 类**，不是 offset 类 |
| 「gpp16 在 MVP 里无法表达」 | ❌ 错。`16 = 4²` 完全满足，1-a 就是这个配置 |
| ~~「patch=4、gpp=16 → stride=2、每像素 0.25」~~ | ❌ **v2 的错**。见下方正解表 |

**正确的 stride / 密度对照**（`mvp_offset.py:72-76`：
`side = sqrt(gpp)`、`stride = patch_size // side`）：

| 配置 | side | stride | 每像素高斯 |
|---|---|---|---|
| `patch=8, gpp=64`（`mvp.pt` / 本实验） | 8 | **1 px** | **1.000** |
| `patch=4, gpp=16`（**1-a**，`mvp.MVPModel`） | — | **1 px**（MVP 类无此概念） | **1.000** |
| `patch=4, gpp=4`（1-b / 1-c） | 2 | **2 px** | **0.250** |

**所以 v2 那句「1-a 是 stride=2、0.25 个/像素」把 1-a 和 1-b 的配置搞混了。**
1-a 是 `patch=4 + gpp=16 + mvp.MVPModel`，密度 1.0，与本实验相同。

**三臂真实密度：**

| 臂 | 模型类 | patch | 每视角高斯 | 密度 |
|---|---|---|---|---|
| 1-a | `mvp.MVPModel` | 4 | 50,176 = 56²×16 | **1.0** |
| gpp16 消融 | `mvp_offset` | 4 | 50,176 = 56²×16 | **1.0** |
| 1-b / 1-c | `mvp_offset` | 4 | 12,544 = 56²×4 | **0.25** |
| **本实验** | `mvp.MVPModel` | 8 | 200,704 = 56²×64 | **1.0** |

**本实验总高斯是 1-a 的 4 倍，唯一原因是 448² 有 4 倍像素，密度完全相同。**

**本实验相对 `mvp.pt` 的真实差异（五项，只有第一项与分辨率有关）：**

| # | 变量 | `mvp.pt` 原配方 | 本实验 | 性质 |
|---|---|---|---|---|
| 1 | 输入画幅 | `resize_h: 270`，`square_crop: false`（拉伸） | 448²，`square_crop: true` | 主变量（见 §0 的措辞纠正） |
| 2 | 视角数 | `num_input_frames: 32` / `num_target_frames: 12` | 10 / 10 | 主变量（产品口径） |
| 3 | `group_size` | 4 | **2**（10 不能被 4 整除，见 §9 陷阱 7） | 被迫附带 |
| 4 | `opacity_degree` | 2 | 0 | 附带（降阶，有信息损失） |
| 5 | 训练入口 | `train_stage1.py` + `dataset.py` | **`train_stage3.py` + `data/dataset.py`** | 附带（接口不同，见 §3.0.2） |

**这五项里只有第 1 项是「画幅」。** 报告不得把全部增益归因于分辨率——见 §7.4。

**这也不是 FineSplat 三段的延续**：起点、数据、预处理、评测口径、模型类、训练入口
六项都不同，与前三个臂的数字不并排比较。

**⚠️ 证据口径一致性问题（v3 补）**：v2 正文说 `mvp.pt` 是「官方 Stage-1 产物、
训过 100K+ 步」，同时又把它的训练履历列为 §11 待核实——**两处自相矛盾**。
v3 统一为：**只知道它的权重形状（`(256,768)` / `(1984,1024)`），
不知道它跑过哪些训练段**。凡涉及训练履历的表述，一律加【待核实】。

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

### 3.0.2 实现必须在**动态桶入口**上做（这里是 v2 的第二个硬错）

**先说清一个前置事实：38 号入口跑的是 `train_stage3.py`，它用的是「动态桶 dataset」。**

核 `canada_h100/38_stage1_1b_formal_job.bash:191`：
`train_stage3.py --config "$YAML/1b.yaml"`；`train_stage3.py:13` 是
`from data import get_train_data_loader` → 走 `data/dataset.py` + `data/base_dataset.py`。
**不是** MVP 根目录那个 `dataset.py`。

这两个 dataset 的接口完全不同：

| | `MVP/dataset.py`（单桶） | `MVP/data/dataset.py`（动态桶，**本实验实际用**） |
|---|---|---|
| 视角数来源 | `data.num_input_frames` / `num_target_frames`（标量） | `training.num_views` / `training.target_views` / `training.res_dict`（**列表**） |
| `process_frames` | `(frames, image_base_dir)`，内部按 `config.data.resize_h` 算 | `(frames, image_base_dir, resolution)`，**按传进来的 `resolution`** |
| 返回字段 | `"input_indices"` / `"target_indices"` / `"index"` | **`"input_indices"` / `"target_indices"`（无 `index`）** |
| 预处理补丁 | 已打 `square_crop`（`dataset.py:15`） | **未打**（见 §4.3） |

**⚠️ 所以 v2 写的「改 `num_target_frames` 即可」是错的——那个键动态桶不读。**
`base_dataset.py:11-13` 只读 `config.training.res_dict / num_views / target_views`：

```python
self._set_resolutions(config.training.res_dict)      # 要求列表
self._set_input_views(config.training.num_views)     # 要求列表
self._set_target_views(config.training.target_views) # 要求列表
```

**正确的配置（冻结，不可省）**：

```yaml
training:
  num_views: [10]            # ← 不是 data.num_input_frames
  target_views: [10]         # ← 不是 data.num_target_frames
  res_dict:
    - [448, 448]
  batch_size_per_gpu: [1]    # 冒烟实测后可改 [2]
```

**⚠️ 但动态桶的 `_get_views(idx, resolution, input_view, target_view)` 传的是
`resolution`（来自 `res_dict`），而 `data/dataset.py:67` 是
`resize_w, resize_h = int(resolution[1]), int(resolution[0])` —— 直接拉伸到 448×448，
不按 `patch_factor=32` 对齐、也不 `square_crop`。** 这正好接上 §4.3 的补丁落点问题。

### 3.0.3 索引等价性 + 断言该检查什么（v2 的断言写法也是错的）

**先说为什么改 `target_frame_select_type: uniform` 仍然有效。**
两条路径的索引公式在数学上等价：

```
target:  np.linspace(start, end, 10, dtype=int)                          # data/dataset.py:128
input :  [frame_idx[i] for i in np.linspace(0, end-start, 10, dtype=int)] # :165 + :166
```

`np.linspace(a, b, n, dtype=int)` 的整型截断对 `a+x` 与 `x` 一致（`a` 是整数），
实测 `start=0/13/100`、`end-start=64` 三者全部相同。

**但断言不能写 `index[:10] == index[10:]`**，v2 这里犯了两个错：

**错 1：字段名。** 动态桶返回的是两个独立张量（`data/dataset.py:214-220`）：

```python
"input_indices":  input_indices,   # (num_input, 1)
"target_indices": target_indices,  # (num_target, 1)
```

**没有 `"index"`**（那行被注释掉了，`:216-218`）。v2 引用的是 MVP 根目录
`dataset.py:237` 的 `"index"`，那是另一个 dataset。

**错 2：`reverse_input_prob: 0.5` 会让逐位比较失败。** `data/dataset.py:143-144`
在 `sorted` 之后可能整体倒序 input，而 target 侧不倒序。同一组帧、顺序不同，
`index[:10] == index[10:]` 会**误报失败**。

**正确断言（集合 + 对应关系，不比顺序）：**

```python
inp = data["input_indices"].flatten().tolist()
tgt = data["target_indices"].flatten().tolist()
assert len(inp) == 10 and len(tgt) == 10
assert len(set(inp)) == 10 and len(set(tgt)) == 10      # 各自无重复
assert sorted(inp) == sorted(tgt)                        # 同一组帧，顺序无关
# 再核对应内容（防索引相同但读错图）
assert torch.allclose(data["input_image"][0].float().mean(dim=(1,2)),
                      data["target_image"][0].float().mean(dim=(1,2)), atol=1e-3)
```

**若坚持逐位一致，就必须把 `reverse_input_prob` 设 0。** 我建议：
**保留 0.5、用集合断言**——倒序是无害增广，强行关掉反而改变训练分布。

**顺带纠正 v2 一句错话**：「倒序会随机改变哪两张配对」是错的。10 帧按 2 分组后
整体反转，`[a,b,c,d] → [d,c,b,a]`，**每组内部成员不变**（`(a,b)` 仍相邻、
`(c,d)` 仍相邻），只改变组的先后顺序。`group_size=2` 下成员配对不受影响。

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

### 3.2.1 训练状态语义（v3 新增：**「改自 38 号」不足以定义这些行为**）

`38` 号脚本里有 `reset_training_state: true` 与 `stop_steps` 的处理逻辑，
但**首次载入转换权重**与**断点恢复**是两种完全不同的语义，必须分别写清：

| 场景 | `resume_ckpt` | `reset_training_state` | 期望行为 |
|---|---|---|---|
| **首次启动**（从 `mvp.pt` 转换后） | 转换产物路径 | **`true`** | 只载入**模型权重**；optimizer / scheduler / EMA / `cur_train_step` **全部重置**；`cur_train_step` 从 0 起算 |
| **断点恢复**（训练中断后） | 最近一次 `ckpt_*.pt` | **`false`** | 恢复模型 + **optimizer state + scheduler state + EMA + `cur_train_step`**；步数接着走 |

**为什么必须区分：** 若首次启动写成 `reset=false`，optimizer 会用空状态或报错；
若断点恢复写成 `reset=true`，**步数归零、cosine horizon 重算**，等于偷偷延长训练。
`STAGE1_ALIGNMENT.md` 已记过类似的 EMA 恢复被 decay 覆盖的坑。

**必须写进 `44` 号的 preflight 断言：**

```python
# 首次启动
assert cfg.training.resume_ckpt == CONVERTED_PT
assert cfg.training.reset_training_state is True
# 断点恢复（脚本带 --resume 时反转）
assert cfg.training.reset_training_state is False
# 两种情况下都断言：
assert cfg.training.stop_steps == 85000
assert cfg.training.train_steps == 120000      # cosine horizon 不因 stop 而改
```

**`stop_steps` 与 `train_steps` 分离**（1-b 的做法）：`train_steps=120000` 是
cosine 的 horizon，`stop_steps=85000` 是实际停机点。**两者不能混写**，
否则 cosine 曲线形状会变，与 1-b 不可比。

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

### 4.3 预处理契约（v2 这一节有**两处硬错**，已重写）

#### 错 1：补丁落点写错了，实际改的是 `data/dataset.py`

v2 写「`square_crop` 补丁只作用于 FineSplat 仓的 `dataset.py`」——**错**。
核 `stage1ab_setup.py:264` 的 `MVP_PATCHES` 字典：

```python
os.path.join("data", "dataset.py"): [      # ← 是 MVP/data/dataset.py
    (OLD_PP_SIG, NEW_PP_SIG),
    (OLD_PP_TAIL, NEW_PP_TAIL),
    (OLD_PP_PROC, NEW_PP_PROC),
],
```

并且补丁路径是 `os.path.join(mvp_root, rel)`（`:340` 附近 `patch_mvp_files`），
即 **`$MVP/data/dataset.py`**。**这正好是动态桶实际调用的那个文件**（§3.0.2）。

**反过来说：MVP 根目录的 `MVP/dataset.py`（`:15` 自带 `square_crop` 参数）是上游自带的，
不是我们打的补丁，而且它根本不是动态桶的入口。** v2 拿它当证据是错的。

**所以真正的验证方式：**

```bash
# 1) 确认补丁已落到动态桶入口
grep -c "\[stage1-repro\]" $MVP_ROOT/data/dataset.py     # 必须 > 0
# 2) 记录补丁后文件哈希，防止后续被覆盖
sha256sum $MVP_ROOT/data/dataset.py
# 3) 与 media_code 侧的补丁源比对（stage1ab_setup.py --check 模式）
python finesplat/stage1ab_setup.py --check --mvp-root $MVP_ROOT
```

**⚠️ 本机 sibling `MVP/data/dataset.py` 当前没有 `[stage1-repro]` 标记**（我核过：
`grep square_crop` 只命中 `:247` 的测试代码）。这不代表服务器没打，但**说明本机不能
作为「已打补丁」的证据**。服务器侧必须显式验证，列为 §11 待核实。

#### 错 2：「差异无法消除」的理由不成立

v2 说「训练必须按 32 对齐，这是 tokenizer 要求，所以 800 vs 796 无法消除」——**错**。

tokenizer 看到的是**最终 448×448**，它只要求 448 能被 `patch_size=8` 整除。
`patch_factor=32` 只影响「先缩到多宽再裁」，**与 tokenizer 无关**。
所以两条路都能收敛到 448×448，差异是**协议选择，不是技术约束**。

**三个可选契约，必须挑一个并写明：**

| 契约 | 训练侧 | 评测侧 | 代价 |
|---|---|---|---|
| **C1 跟随训练**（推荐用于本实验） | 800（32 对齐，`cv2`） | **改成 800 + `cv2`** | 偏离官方评测协议，需声明 |
| C2 跟随评测 | 改成 796 + Lanczos | 796（Lanczos） | 训练侧要改补丁，且 `cv2`→Lanczos 需重写 |
| C3 保留差异并量化 | 800（`cv2`） | 796（Lanczos） | 需报「数字含预处理偏移」，且**不能声称偏移 X dB** |

**⚠️ v2 说「PSNR 差 >0.3 dB 就报偏移了 X dB」也是错的。** 两张预处理图之间的
PSNR 只能说明两图多不同，**不能直接换算成模型评测的系统偏移**——模型对预处理
差异的敏感度与图像差异不是线性关系。正确表述：「训练/评测预处理存在差异，
其影响未单独标定，本实验数字含此项不确定性」。

**必须做的量化（不管选哪个契约）**：`01c_check_preproc_parity.py` 在同一帧上
走两条路径，输出 `(h, w, 裁切偏移, fx/fy/cx/cy, 两图 PSNR)`，
**只作为差异度量，不作为偏移量**。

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

### 4.5 转换成本【推测】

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

## 8. 执行步骤（编号脚本，落点按 AGENTS.md）

> 训练主体进 `finesplat/`；**只在蓝区 H100 跑的 sbatch 入口**进 `canada_h100/`（薄壳）。

### 8.1 脚本清单

**状态图例**：✅ 已写完并通过本机自测 ｜ 🔧 已写完但需服务器/GPU 才能验证 ｜ ⬜ 未写

| 序 | 落点 | 内容 | 状态 |
|---|---|---|---|
| 0 | `finesplat/00_run_local_selftests.py` | 本机自测总入口（7 项，全绿） | ✅ |
| 1 | `finesplat/23_prepare_dl3dv.py` | **参数化**（`--960` / `--scale` / `--images-dir`），默认值保持 480P 逐位不变；新增 `--verify-cross-scale` | ✅ 本机自测；`--verify` 需服务器 |
| 1b | `finesplat/23b_prepare_dl3dv_960.py` | 960P 薄壳：强制 `--subset`、清单核对、train/test 交集检测 | ✅ 本机自测 |
| 2 | `finesplat/24_audit_dl3dv_pose.py` | 复用，对新产物做位姿对拍 | ⬜ 未改（复用即可） |
| 3 | `finesplat/02b_make_ctx10_fixture.py` | 从 ctx12 派生 `eval_ctx10_self.json`（ctx≡tgt），落 SHA256 manifest | ✅ 本机自测（真 fixture 140/140） |
| 4 | `finesplat/50_eval_context_fit.py` | 加 `--self-consistency` + `--fixture`；**汇总段按模式分支**，自一致下 tgt/gap 全为 `None`、`gap_valid=false`；`choices` 去限制 | ✅ 本机自测（逻辑层） |
| 5 | `finesplat/01e_check_opacity_equiv.py` | 等价性：deg0 vs deg2+高阶置零，`max|Δα|` 必须为 0 | ✅ 数学层；`--full` 需 GPU |
| 6 | `finesplat/01c_check_preproc_parity.py` | 训练 800 vs 评测 796：尺寸/内参/裁切偏移量化 | ✅ 本机自测 |
| 7 | `finesplat/configs/stage1/exp448_p8_10v.server.yaml` | 动态桶格式完整配置（173 行） | ✅ |
| 7b | `finesplat/01f_check_exp448_config.py` | 配置语义断言 **40 项**（防 yaml 静默失效） | ✅ 本机自测 |
| 8 | `finesplat/01d_check_self_consistency.py` | 真实 batch 断言 `sorted(input_indices)==sorted(target_indices)`，字段名自动识别 | 🔧 需 torch + 真数据 |
| 9 | `finesplat/mvp_pt_to_p8_op0.py` | `mvp.pt` → opacity 9→1 的**独立转换**，产出可被 `train_stage3` 与 `50` 同时加载的权重 + `.meta.json` | ✅ **服务器真 `mvp.pt` 跑通**（dry + 真转 + `--check-only`）；单测 **43 项**全绿。修了「只有 ema 时 `KeyError`」的真 bug |
| 10 | `canada_h100/43_exp448_smoke_job.bash` | 200 步冒烟：测 s/step 与显存峰值，回填 §5.3 | 🔧 已写完，前置门本机验过；训练本体需服务器 |
| 11 | `canada_h100/44_exp448_formal_job.bash` | 正式 85K：含 01d 硬门、batch 由 43 号实测决定 | 🔧 已写完，前置门本机验过；训练本体需服务器 |
| 12 | `canada_h100/45_exp448_report.sh` | 进度查看（含 5K 阶段验收判定） | 🔧 已写完，本机跑到日志缺失即正确退出 |
| 12b | `canada_h100/46_exp448_eval_job.bash` | **10v 自一致增量评测**（44 号 watchdog 调它） | 🔧 已写完，前置门本机三分支均验证 |
| 13 | `finesplat/test_mvp_offset_conversion.py` | 补 `(368, gpp16)` 与 `(1472, gpp64)` 用例；`FakeSelf` 参数化 | 🔧 语法通过，本机无 torch 未执行 |

**四项初稿漏掉的关键项：序 3（fixture 帧身份）、序 6（预处理契约）、
序 8（自一致断言）、序 4 的四处改动。** 缺任何一项，实验口径就是含混的。

**⚠️ 序 7 的 yaml 键必须按动态桶写**（`training.num_views` 列表），
不是 `data.num_input_frames` 标量——见 §3.0.2。写错的话配置改了也不生效。

### 8.1.1 已写脚本的本机自测结果（2026-12-10）

```
python3 finesplat/00_run_local_selftests.py
  ✅ 23  参数化 480P/960P          20 项断言
  ✅ 23b 960P 薄壳                 19 项（合成 zip 端到端）
  ✅ 02b ctx10 fixture             30 项（含真 fixture 140/140 全部通过）
  ✅ 50  汇总分支                  19 项（自一致 vs 留出 + 静态源码检查）
  ✅ 01c 预处理差异                geometry 层
  ✅ 01e opacity 等价              max|Δα| = 0
  ✅ 01f 配置语义                  40 项
  7/7 通过
```

9 号转换逻辑另跑一套（需 torch，本机内置 Python 没有，走 WSL）：

```
wsl → ~/miniconda3/envs/mvp/bin/python finesplat/test_mvp_pt_to_p8_op0.py
  ✅ [1] 常量算术 1984 = 64×31、1472 = 64×23
  ✅ [2] decompose_rows：1984→(8,9)、1472→(8,1)、224+cd3→(4,1)、92→(2,1)，
         并验证 1985 / 31×10 / 224+cd12 **推不出**（不会乱猜）
  ✅ [3] 切片位置：前缀 22 维全量逐元素相同、DC 逐像素相同、
         行号映射 j → (j//23)*31 + j%23 正确；
         且三种错法（W[:1472] 截断 / 组内取 [8:31] / 取 offset 23 当 DC）**都能被判出**
  ✅ [4] spot_check 自证 + 丢弃高阶占 opacity L1 的 88.9%（合成权重）
  ✅ [5] 像素内区分（4 像素 × 23 维按 (像素, 偏移) 对齐）
  ✅ [6] alpha_stats：DC=0 时 α=0.362579 = sigmoid(0.2821×-2)，与错误算法 sigmoid(-2)=0.119 相差 >0.2
  ✅ [7] 误用防护：92 行权重被拒且给出可操作原因
  ✅ [8] build_payload：只有 ema / 只有 model / 两者都有 / 空与未知键
  43 项全过，rc=0
```

### 8.1.1 服务器实跑记录（2026-12-10，真实 `mvp.pt`）

在本机验证之外，服务器上已经跑过**真实权重**这一步，结论如下（可复查）：

```bash
# 环境：/data/00950754/envs/mvp/bin/python  →  Python 3.11.18
# 权重：/data/00950754/model/mvp/mvp.pt     →  921 MiB
#       sha256 = 85538e64b6d0babf452f1659546aa5e4523f322ba02b9ea9c2e53335a96157dc

python3 finesplat/mvp_pt_to_p8_op0.py --src .../mvp.pt --dry
  ✅ 源顶层键: ['ema']（只有 ema！）
  ✅ gaussian_decoder.1.weight = (1984,1024) → patch_side=8, opacity_dim=9
  ✅ 切分 (1984,1024) → (1472,1024)
  ✅ 前缀 0..21 全量逐元素相同；DC 逐像素相同；高阶不同 7/7
  ✅ 转换后 α: mean=0.3626 std=0.0106 p01=0.344 p50=0.362 p99=0.382
     （<0.01: 0.00%  >0.99: 0.00% —— 无退化到全透明/全不透的迹象）

python3 finesplat/mvp_pt_to_p8_op0.py --src .../mvp.pt --out .../ckpt_mvp_p8_op0.pt
  ❌ 初版在这里 KeyError: 'model'（见 §2.5，已修复）
```

**⚠️ 命令行参数与早期草稿不同**：实际是 `--dry` / `--check-only`，
不是 `--dry-run` / `--verify`；也没有 `--config`（`opacity_bias` 由 `--opacity-bias`
给，默认 -2.0）。文档旧段落若写 `--dry-run` 一律以本节为准。

**这轮还实测澄清了两个数**：

1. **「高阶占 opacity L1 的 78.2%」不是「丢了 78% 的信息」** —— 8 个高阶对 1 个 DC，
   求和口径天然放大 8 倍。按单系数均值，DC 是高阶的 **2.24×**。按 α 实际影响算，
   即使取不可达的最坏同向叠加，**α 变化上界只有 0.043，无一个高斯超过 0.05**。
2. **`mvp.pt` 顶层只有 `ema`**（162 个张量，无 `model` / 无 `optimizer` / 无步数），
   落盘必须把 EMA 复制成 `model`+`ema` 两份。

**必须说清的边界**：以上全部是**不占 GPU 的本机验证 + 不占 GPU 的权重转换**。
`test_mvp_offset_conversion.py`（需 torch）、`01d`（需真 batch）、
`01e --full`（需 mvp_cuda + gsplat 渲染）、`23 --verify`（需 480P zip）、
`23 --verify-cross-scale`（需 960P zip）**都还没跑过**，不能声称已验证。
**尤其 `01e --full` 才是「render 逐位等价」的唯一证据，9 号脚本不能替代它。**

43/44/46 号三个作业脚本**只验证了「前置门在错误条件下会停」**：
本机用假路径跑到 `PREFLIGHT_FAIL` 即退出；46 号另外用真配置 + 假 fixture 验了三条分支
（配置口径不符 → 拒；清单与 fixture 不一致 → 拒；数据目录缺 → 拒）。
**训练本体、显存、步速、评测数值全部未验证**，必须在服务器上跑才知道。

**数据现状（已核实）**：`DL3DV-ALL-960P` 完整在位（2.8T / 10581 zip / 12 个分档目录），
`/data/sata` 余量 102T；但**转换产物 `dl3dv_960_fs` 还不存在**，第 1 步必须先跑 23b。

### 8.2 执行顺序与门禁

```
0（本机自测 7 项，全绿才往下）+ 9 号单测（43 项，本机 WSL / 服务器都跑）
  → 1（数据转换，train + test 两套）
  → 1b 检查 train/test 无交集（23b 自动做，非零退出即停）
  → 2（位姿对拍：960P vs 480P 同场景 w2c 应逐位相同）
  → 6（预处理契约量化，定 800 vs 796 怎么声明）
  → 3（fixture：ctx10 自一致 + SHA256）
  → 7（配置）+ 7b（40 项语义断言）【硬门】
  → 9（权重转换）+ 01e 等价性【硬门，max|Δα| 不为 0 就停】
  → 13（单测 1472 用例）
  → 8（自一致断言，真 batch）【硬门】
  → 10（200 步冒烟，43 号）
  → §6.3 定性检查 + step-0 评测【硬门】
  → 11（正式 85K，44 号）
  → 12（监控，45 号）+ 12b（增量评测，46 号）
  → 5K 阶段验收【关键决策点】
  → 评测 80K/85K
  → 回填 EXPERIMENTS.md 与本文件
```

**硬门（不过就停，不许往下）**：7b 配置断言、01e 等价性、8 自一致断言、step-0 定性检查。

**⚠️ 全部等待 1-b 训练结束、用户明确指令后再执行。**

### 8.3 落地时新发现的三条约束（v3 后续补，均已在脚本里固化为断言）

写 43/44/45/46 时对着源码核出三条，都会让整套实验**静默失真**：

| # | 约束 | 依据 | 脚本里的处置 |
|---|---|---|---|
| 1 | **`data_path` 是「相机 json 清单」，不是场景 ID 清单** | `data/dataset.py:49-57` 逐行读，非绝对路径会拼 `<清单目录>/<行>`；23 号产出的 `train_scenes.txt` 里是 **scene_id** | 43/44 号 preflight 抽首行判 `*.json` 结尾 + 抽 3 行验存在；44 号还要求 ≥1000 行 |
| 2 | **`square_crop: true` 依赖 `$MVP/data/dataset.py` 的补丁，不打就静默忽略** | `data/dataset.py:34` 调的是 **3 参数** `resize_and_crop`（`cv2.resize` 直接拉伸）；4 参数版本在 MVP 根目录的 `dataset.py:15` | 43 号只告警并记录 `has_square_crop_patch`；**44 号直接 `fail`**（正式训练不接受非等比拉伸） |
| 3 | **不能复用 51 号评测**：它的 `cfg_for_ckpt` 只认 224/92 行 | `51_stage1_ctxfit_all_job.bash` 的 `cfg_for_ckpt` 分支只有 224/92；1472 会走「无法判定阶段」→ 写 `EVAL_SKIP` 跳过**每一个** ckpt | 新增 **46 号**：同 50 号引擎，但阶段与协议显式钉死（`--self-consistency` + 10v fixture + 冻结场景清单），并断言配置必须是 exp448 |

第 3 条尤其隐蔽：复用 51 号不会报错，只会 **`NO_RESULT`**，或在有人手动补 `CFG_STAGE` 后
跑成**留出协议**——数字看着有，却和本实验口径不是一回事。

**另外 45 号不能复用 39 号**：39 号断言 `Converted pretrained gaussian_decoder.1.weight`
（那是 `mvp_offset` 的**运行期**头转换），本实验用 `model.mvp.MVPModel`，永远不会打这行，
沿用会一直报假告警。45 号改成断言 `Loaded model from`，并把「出现 mvp_offset 转换日志」
当作**反例**（说明 yaml 的 `class_name` 被改了）。

### 8.4 服务器上的执行顺序（可直接复制）

```bash
# 0) 代码到位
cd /data/00950754/code/media_code && git pull

# 1) 本机不占 GPU 的那批（先跑，全绿再往下）
python3 finesplat/00_run_local_selftests.py
~/miniconda3/envs/mvp/bin/python finesplat/test_mvp_pt_to_p8_op0.py   # 或服务器 mvp env

# 2) 960P 数据（train + test 两套，预估 6~10h）
python finesplat/23b_prepare_dl3dv_960.py --verify-cross-scale        # 1 分钟，先验档
python finesplat/23b_prepare_dl3dv_960.py --subset test \
    --scenes-file /data/00950754/repos/FineSplat/src/data/DL3DV/test_scenes.txt
python finesplat/23b_prepare_dl3dv_960.py --subset train \
    --scenes-file /tmp/dl3dv_train_ids.txt --workers 12

# 3) ⚠️ data_path 要的是「相机 json 清单」，不是 train_scenes.txt（那是场景 ID）
#    由 train_scenes.txt 展开成绝对路径清单
cd /data/sata/00950754/dl3dv/dl3dv_960_fs
awk -v p="$PWD" '{print p"/train/"$0"/opencv_cameras.json"}' train_scenes.txt \
    > exp448_train_json.txt
wc -l exp448_train_json.txt    # 应等于 train_scenes.txt 行数
head -1 exp448_train_json.txt  # 必须以 .json 结尾
#    然后把 yaml 里的 data_path 指到它（或在生成 yaml 的 heredoc 里改）
#    ⚠️ 别指向 train_scenes.txt：43/44 号的 preflight 会因首行不是 .json 直接 fail

# 4) 转换起点权重（CPU，秒级）+ 硬门
python finesplat/mvp_pt_to_p8_op0.py --dry         # 先干跑看形状/α 分布
python finesplat/mvp_pt_to_p8_op0.py \
    --src /data/00950754/model/mvp/mvp.pt \
    --out /data/sata/00950754/stage1_exp448/ckpt_mvp_p8_op0.pt
python finesplat/mvp_pt_to_p8_op0.py \
    --out /data/sata/00950754/stage1_exp448/ckpt_mvp_p8_op0.pt --check-only
#    ↑ 事后复核已落盘文件（形状/键/抽检）；与 --dry 不同，它不信源头而信产物
#    产出旁边有 .meta.json，须含 "ema_copied_to_model": true（mvp.pt 只有 ema）
python finesplat/01e_check_opacity_equiv.py --full \
    --mvp-repo /data/00950754/repos/MVP \
    --ckpt /data/00950754/model/mvp/mvp.pt \
    --config /data/00950754/code/media_code/finesplat/configs/stage1/exp448_p8_10v.server.yaml
#    ↑ 必须 max|render_R − render_T| < 1e-5，否则停

# 5) 冻结评测场景清单（方案 §7.5）+ fixture
python finesplat/02b_make_ctx10_fixture.py \
    --data-root /data/sata/00950754/dl3dv/dl3dv_960_fs \
    --scenes-file /tmp/dl3dv_test_ids.txt --require-all-scenes
cp /tmp/dl3dv_test_ids.txt /data/sata/00950754/stage1_exp448/exp448_eval_scenes.txt
sha256sum /data/sata/00950754/stage1_exp448/exp448_eval_scenes.txt

# 6) 200 步冒烟（唯一目的：测 s/step 与显存）
sbatch canada_h100/43_exp448_smoke_job.bash
bash canada_h100/45_exp448_report.sh          # 另开一个 shell 看进度

# 7) 正式 85K（会自动读 43 号的显存决定 batch，并跑 01d 自一致硬门）
sbatch canada_h100/44_exp448_formal_job.bash
bash canada_h100/45_exp448_report.sh          # 每 5K 步看一次

# 8) 单独补评某个 ckpt（阶段验收用）
ONLY_STEP=5000 bash canada_h100/46_exp448_eval_job.bash
```

**⚠️ 第 3 步是最容易出错的一步。** `train_scenes.txt` 里是 `scene_id`（一行一个），
而 `data/dataset.py:49-57` 把每行当**文件路径**打开。指错了不会一开始就报错——
`open()` 会抛 `FileNotFoundError`，但如果在 `__getitem__` 里被 dataloader 吞掉，
表现是**训练步数不走**或**一路重试**。所以 43/44 号把它做成 preflight 硬断言。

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
| 13 | **训练/评测预处理参数不同**（见 §4.3，v3 已改：800 vs 796 是协议选择不是硬约束） | 采样相位与裁切区域不同 | 择一并声明（C1/C2/C3），量化只作差异度量 |
| 14 | **`target_frame_select_type: random` 与 `input: uniform` 不同组** | 达不到「10 进 10 出自重建」 | 改 `uniform` + 断言 **`sorted(input_indices)==sorted(target_indices)`**（**不是**逐位比） |
| 15 | **`opacity_bias` 加在 SH DC 上，不是 sigmoid 前** | 用 `sigmoid(-2)=0.119` 会把初始 α 低估 3 倍（真实 0.363） | §6.2 已修正，勿再用旧算法 |
| 16 | **配置写 `data.num_target_frames` 但入口是动态桶** | 该键不被读，改了也不生效 | 用 `training.num_views/target_views/res_dict` 列表（§3.0.2） |
| 17 | **`data/dataset.py` 返回 `input_indices`/`target_indices`，无 `index`** | 断言写 `data["index"]` 会 KeyError | §3.0.3 |
| 18 | **`reverse_input_prob=0.5` 与逐位断言冲突** | 误报断言失败 | 用集合比较，或把该值设 0 |
| 19 | **`square_crop` 补丁落点是 `$MVP/data/dataset.py`**（不是 FineSplat，也不是 MVP 根） | 补丁没落到动态桶入口 → `square_crop` 静默失效，仍是拉伸 | grep `[stage1-repro]` + sha256 + `stage1ab_setup.py --check`（§4.3） |
| 20 | **raw render 无上限 clamp**（`clamp` 只在 inference 分支 `:654`） | 用 `[0,1]` 当硬门会误杀 | 降为诊断项，评分统一 `clamp` 后（§6.3） |
| 21 | **50 号汇总段 `:417-428` 仍算 gap 并出 verdict** | 自一致下恒为「+0.000 dB」，且 `None` 会让 `%.2f` 抛 TypeError | 改 4 处（§7.5 表） |
| 22 | **不能复用 51 号评本实验的 ckpt** | 它的 `cfg_for_ckpt` 只认 224/92 行，1472 行 → 「无法判定阶段」→ 写 `EVAL_SKIP` 跳过**每一个** ckpt → `NO_RESULT`。手填 `CFG_STAGE` 更糟：会跑成留出协议，数字与自一致口径不可比 | 用 **46 号**（同 50 号引擎，协议与阶段显式钉死）。§8.3 第 3 条 |
| 23 | **不能复用 39 号看本实验进度** | 39 号断言 `Converted pretrained gaussian_decoder.1.weight`（`mvp_offset` 的运行期头转换）；本实验用 `model.mvp.MVPModel` 永不打印该行 → 每轮报假告警 | 用 **45 号**：断言 `Loaded model from`，并把 mvp_offset 转换日志当**反例**。§8.3 |
| 24 | **`data_path` 是相机 json 路径清单，不是场景 ID 清单** | 指到 `train_scenes.txt`（scene_id）会让 `open()` 全部失败；若被 dataloader 吞掉则表现为**步数不走**，很难看出根因 | 展开成 `.../train/<sid>/opencv_cameras.json` 绝对路径清单；43/44 号 preflight 断言首行 `*.json` + 抽样存在性 |

---

## 10. 与领导汇报时必须写清的五句话（**v2 有三句不准，v3 改**）

1. **「这不是 FineSplat 三段的第五个臂，是换体系。」** 画幅、patch、视角数、
   起点、模型类、训练入口六项全变，**与前三个臂的数字不可直接比**。
   （v2 纠正：初稿写「gpp ×4」——**gpp 不是变量**，MVP 恒每像素 1 个高斯。）

2. **「本实验选择不转换 tokenizer，直接用 MVP 官方 patch=8 权重。」**
   FineSplat 三段的 `image_tokenizer` 是 `(256, 192)`（patch=4），本配置需要
   `(256, 768)`（patch=8），`load_state_dict` 原样加载会 size mismatch。
   `mvp.pt` 实测 `(256, 768)`，形状匹配、零转换。
   （纠正：初稿说「只能是 mvp.pt、物理上载不进去」——**形状不匹配 ≠ 不能迁移**，
   跨 patch 转换技术上可做，我们选择不做。）

3. **「`mvp.pt` 与目标配置差五到六项，只有第一项与画幅有关。」**
   ① 画幅 270（拉伸）→ 448²（cover+crop，主变量）② 视角 32/12→10/10（主变量）
   ③ `group_size` 4→2（被迫，10 不被 4 整除）④ `opacity_degree` 2→0（信息损失）
   ⑤ 训练入口 `train_stage1.py`+`dataset.py` → **`train_stage3.py`+`data/dataset.py`**。
   **报告不得把增益归因于画幅**——`group_size` 4→2 的实测影响可达 1 dB 量级。
   （v3 纠正：v2 的 ⑤ 写的是 `square_crop`，已并入 ①；新增训练入口这一项。）

4. **「448² 有真实信息支撑，但不要说『提高分辨率』或『4K 信息量』。」**
   从 960×540 到 448² 是 0.83× 下采样 + 横向裁剪；用 480P（480×270）做 448²
   则是 1.66× 上采样，等于训练超分自己的插值模糊。**960P 是前提。**
   但 960P 卷本身是 4K 降采样来的 960×540，**不含 4K 高频**；
   而且相对 `stage3` 的 544×960（522,240 像素），448²（200,704）**像素更少**，
   只是变成 1:1 画幅。**统一说法：换成 448² 方形画幅。**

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
| 8 | **`square_crop` 补丁是否已落到 `$MVP/data/dataset.py`** | `grep -c "\[stage1-repro\]" $MVP/data/dataset.py` + `sha256sum` + `stage1ab_setup.py --check`。**本机 sibling 未打**，不能作为已打证据 |
| 9 | **960P 的 `images_4` 与 `transforms.json` w/h=3840×2160 的关系** | 已实测图像 960×540、json 写 3840×2160 → **`SCALE=4.0` 正确**（图像是 4K 的 1/4）。已用 PNG 头反算确认 |
| 10 | **评测 fixture 与 960P 帧数是否兼容** | 960P 前三个场景 330/358/355 帧 > maxidx=99；但短场景（<100 帧）会被 `:335` 跳过，**必须在冻结前逐个修** |
| 11 | **`data/dataset.py` 的 `process_frames` 是否真的忽略 `square_crop`** | 已核 `:63-80`：`resize_w, resize_h = int(resolution[1]), int(resolution[0])`，直接拉伸。**补丁未打时 `square_crop` 完全无效**（`resize_and_crop` 的 `square_crop` 参数在未打补丁版本里不存在） |
| 12 | **动态桶的 `resolution` 与 `data.resize_h` 谁生效** | `_getitem_fn` 传 `res_dict` 的 `resolution`；补丁生效后改读 `config.data.resize_h`。**两者必须一致**，否则 448 与 448 对齐但宽度算错 |
| 13 | **`mvp.pt` 的训练履历** | 只知道形状；**不得再写「训过 100K+」或「官方 Stage-1 产物」**，除非找到发布说明 |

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
