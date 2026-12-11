# 实验方案：448² / patch=8 / 10 视角严格自重建（MVP 官方配方延续）

> 立项 2026-12-10。**状态：v3（两轮外部审查后修订），仍为设计稿，未提交任何作业。**
> 服务器当前有训练在跑（1-b 正式段），本文件只做设计与论证。
> 凡标【推测】的数字，均须以首 5K 实测校正后回填。

## 修订记录

| 版本 | 日期 | 变更 |
|---|---|---|
| **v4** | **2026-12-11** | **改线 + 拆档**。领导指示改用 FineSplat 官方 Stage-1 起点：①主目标唯一化（§0/§2.0）；②§2 起点重写、MVP 路线归档至 `ARCHIVE_448_mvp_start.md`；③补两个 P0（位姿注入 §2.3、权重迁移 §2.4）；④**修正高斯数错算**（原写「125,440 / 62.5%」，正解 50,176 / 25%，目标为原模型 16×）；⑤评测改 A/B/C 三点（§2.1）；⑥启动规则改为「从 step 0 计 + 逐键权重核验」（§2.5）；⑦§6/§7/§8 标注作废 |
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

从 **FineSplat 官方 Stage-1 `stage1_224res.pt`** 初始化外观分支，
**输入外部已知相机内外参**，把输入改成 **448×448、patch_size=8、gaussians_per_patch=64**，
验证**权重迁移与训练链路能否续训**；用 A（原 Stage-1）/ B（迁移未训练）/ C（续训后）
三点配对评测判断整套配置是否获得净提升。**本轮不单独归因各项改动。**

> **2026-12-11 改线**：原「从 `mvp.pt` 续训」已作废（归档见 `ARCHIVE_448_mvp_start.md`）。
> 下方 §0.1 与 §1 中的对照表仍保留 MVP 臂，**仅作「已有臂」的历史参照**，
> 不再作为起点选择依据。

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

**本实验相对「原 FineSplat Stage-1」的差异（起点已改为官方 224，见 §2）：**

| # | 变量 | 原 Stage-1（`stage1.yaml`） | 本实验 | 性质 |
|---|---|---|---|---|
| 1 | 输入画幅 | `resize_h/w: 224` | **448²** | 主变量 |
| 2 | `patch_size` | 4 | **8** | 主变量（tokenizer 需迁移） |
| 3 | `gaussians_per_patch` | 4 | **64** | 主变量（高斯头需迁移） |
| 4 | 视角数 | `[6,12,24,32]` 动态桶 | **10** | 主变量（产品口径） |
| 5 | 位姿来源 | DA3 预测 | **外部已知相机** | 主变量（见 §2.3） |
| 6 | `group_size` | 2 | **2** | ✅ **原生一致，不需改** |
| 7 | `opacity_degree` | 0 | **0** | ✅ **原生一致，不需改** |
| 8 | `sh_degree` | 1 | **1** | ✅ **原生一致，不需改** |

**第 6~8 项原生一致，这是改用 FineSplat 起点的实际收益**（`mvp.pt` 路线要改
`group_size` 4→2、`opacity_degree` 2→0，是真实的信息与配方损失）。

**但第 2、3、5 三项是硬工作**：tokenizer 192→768、高斯头 92→1472、位姿改注入。
**报告不得把全部增益归因于画幅**——§2.1 的 A/B/C 三点设计正是为此。

**这也不是 FineSplat 三段的延续**：起点、数据、预处理、评测口径、模型类、训练入口
六项都不同，与前三个臂的数字不并排比较。

**⚠️ 证据口径一致性问题（v3 补）**：v2 正文说 `mvp.pt` 是「官方 Stage-1 产物、
训过 100K+ 步」，同时又把它的训练履历列为 §11 待核实——**两处自相矛盾**。
v3 统一为：**只知道它的权重形状（`(256,768)` / `(1984,1024)`），
不知道它跑过哪些训练段**。凡涉及训练履历的表述，一律加【待核实】。

---

## 1. 配置定义

### 1.1 目标配置

| 项 | 值 | 相对原 Stage-1 | 来源 |
|---|---|---|---|
| 起点 | **`stage1_224res.pt`**（914 键） | — | §2.0 |
| 输入分辨率 | **448 × 448** | 224 → 448 | 本实验自变量 |
| `patch_size` | **8** | **4 → 8**（tokenizer 需迁移） | 本实验自变量 |
| `gaussians_per_patch` | **64** | **4 → 64**（高斯头需迁移） | 本实验自变量 |
| 每视角高斯 @448 | **200,704** = 56²×64 | 12,544 → **16×** | 见 §5.1 |
| `sh_degree` | 1 | **1（原生一致）** | ✅ 不需改 |
| `opacity_degree` | **0** | **0（原生一致）** | ✅ 不需改 |
| `group_size` | **2** | **2（原生一致）** | ✅ 不需改 |
| 位姿来源 | **外部已知相机** | DA3 预测 → 注入 | §2.3（P0） |
| 视角（训练） | context **10** / target **10** | `[6,12,24,32]` → 10 | 见 §3 |
| `resize_h` / `resize_w` | 448 / 448 | 224 → 448 | — |
| `square_crop` | true | true（原生一致，走 `_resize_to_cover` 不变形） | 见 §4.3 |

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
| 起点 | 随机 | 1-a 120K | 1-a 120K | 1-b 85K | **FineSplat 官方 `stage1_224res.pt`** |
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

**推论（重要，影响预算判断）**：贵的地方**不在注意力**，而在两处线性项——
**高斯数**与**像素数（渲染目标尺寸）**。这两项是显存与步速的主要风险来源，见 §5。

> ⚠️ **新旧口径不同，别混用**：
> - 上面「token 网格 56² 相同」的推导是 **MVP 路线**（`mvp.py`，`patch=8` 配 `gpp=64`）的口径，
>   **结论有效**：token 数不变、高斯数是 1-a 的 4×。
> - **但新主线（FineSplat 起点）的高斯数是原 Stage-1 的 16×**
>   （原 12,544 → 目标 200,704），见 §5.1 与 §2.4.1。
>   两个「倍数」的分母不同，**§5.1 是判定资源风险的唯一依据**。

---

## 2. 起点：FineSplat 官方 Stage-1 224 权重

> **⚠️ 引用重定向（2026-12-11 拆档后）**：本文档的旧交叉引用需按下表换算。
> 修订记录（§修订清单）中的引用是**历史记录，保持原样不改**。

| 旧引用 | 现位置 |
|---|---|
| §2.2 / §2.3 / §2.4 / §2.5 / §2.6（MVP 起点相关） | **已归档** → `ARCHIVE_448_mvp_start.md` |
| §2.3（位姿）/ §2.4（权重迁移） | **新写** → 本文档 §2.3 / §2.4（同号但内容不同，见下） |
| §6.1 / §6.2 / §6.3（转换正确性、opacity 数值） | **已归档** → `ARCHIVE_448_mvp_start.md` |
| §7.1 ~ §7.5（10 视角自一致 fixture 改造） | **已归档** → `ARCHIVE_448_mvp_start.md`；新评测口径见 §2.1 |


> **2026-12-11 领导指示：改用 FineSplat Stage-1 续训，本节据此重写。**
> 原「为什么选 `mvp.pt`」全部论证已作废，见 `ARCHIVE_448_mvp_start.md`。
> **§0 与 §1 中凡以 `mvp.pt` 为起点的表述，均已被本节取代。**

### 2.0 主目标（唯一，不含第二目标）

> 从 **FineSplat 官方 `stage1_224res.pt`** 初始化**外观分支**，输入**外部已知相机内外参**，
> 将输入改为 **448×448、patch_size=8、gaussians_per_patch=64**。
> 验证权重迁移与训练链路能否续训，用 **A（原 Stage-1）/ B（迁移未训练）/ C（续训后）**
> 三点配对评测，判断整套配置是否获得净提升；**本轮不单独归因各项改动。**

### 2.1 三个评测点（替换旧的「85K vs mvp.pt」判定）

| 点 | 内容 | 回答什么 |
|---|---|---|
| **A** | 原 FineSplat Stage-1 + 已知相机 | 原模型基线 |
| **B** | 迁移成 448/p8/gpp64，**未训练** | 结构迁移本身带来多少变化 |
| **C** | B 经续训 | 训练收益 + 最终净收益 |

- **C vs B** → 续训是否有效
- **C vs A** → 整套改动最终是否有提升
- 三者必须**同测试场景、同输入帧、同目标相机、同评分分辨率、同预处理协议**；
  报逐场景 PSNR/SSIM/LPIPS + 显存 + 推理耗时。

**「位姿已知」≠「target 必须等于 context」**：自重建（target ≡ context）与
未输入视角重建是**两个任务，分开报**。

### 2.2 阻断点清单（实测，2026-12-11）

| # | 阻断点 | 实测现象 | 状态 |
|---|---|---|---|
| 1 | `pretrained_weights/appearance_backbone.pt` 不存在 | 全盘 `find` 无结果；它只是 `load_ckpt` 占位，随后被 `resume_ckpt` 覆盖 | ✅ 建 `{"ema":{}}` 空占位解决 |
| 2 | DA3-Giant 不在仓内 | 在 `/data/00950754/weights/da3_giant.safetensors`（5.1G） | ✅ `ln -sf` 接入 |
| 3 | 训练入口在 **2Xplat 仓** | FineSplat `src/commands/` 只有 `train_finesplat.py`(Stage-2)/`inference`/`eval_prune` | ✅ `cd 2Xplat && torchrun -m src.commands.train` |
| 4 | **位姿仍由 DA3 预测，与「已知相机」冲突** | 见 §2.3 | ⛔ **P0 未解** |
| 5 | **tokenizer/gaussian 头需 192→768、92→1472 迁移** | 见 §2.4 | ⛔ **P0 未解** |
| 6 | `load_ckpt` 是 `strict=False` 且打印被注释 | `model.py:1258`，`:1259-1260` 注释掉 missing/unexpected | ⚠️ 必须独立核验 |
| 7 | 数据清单 10347 行指向 **480P** | `src/data/dl3dv_train.txt` head 显示 `dl3dv_480_fs` | ⏳ 等 960P 转换 |
| 8 | 训练配置要改 5 处 | `resize 224→448`、`num_views=[10]`、`target_views=[10]`、`res_dict=[[448,448]]`、`batch=[1]` | ⬜ 待改 |
| 9 | wandb 四项 `your_*` 占位 | `stage1.yaml` training 段 | ⬜ 待填 |

### 2.3 【P0】位姿必须改为「已知相机输入」，不是预测

**问题**：`TwoExpertModel.forward()`（`2Xplat/src/model/model.py:1054`）**无条件**先调
`self.geometry_expert.predict_cameras(input, target)`，再用**预测**相机建 raymap、
定位高斯、渲染目标视角。`camera_mode` 的 docstring 明确写 **“ignored during training”**
（`model.py:120-125`），且 `_select_cameras` 只在 `if self.inference_mode:` 分支里调用
（`model.py:148-152`）。

**所以「设 `gt_pose_gt_intr`」和「冻结 DA3」都不成立**：
- 设 `camera_mode` → 训练路径根本不读它；
- 冻结 DA3 → 仍会运行、仍用其输出，只是不反向；
- 两者都做不到「用输入 GT 位姿建 raymap 与渲染」。

**目标语义（必须逐条满足）**：

1. 输入外参/内参**直接**用于 raymap、高斯定位、目标视角渲染；
2. **不运行**位姿预测、**不优化**位姿、**不使用**相机回归损失；
3. 裁剪/缩放后的内参、场景尺度**保持一致**（与 §4.3 预处理契约对齐）。

**实现落点（待验证，不是已定方案）**：

| 方案 | 做法 | 风险 |
|---|---|---|
| **G-1** 在 `train.py` 侧短路 `predict_cameras` | 传入 `gt_i_c2w/gt_t_c2w` 直接构造 `CameraBundle`，跳过 `_run_da3_and_normalize` | 需改 `two_expert.forward` 或加配置开关；DA3 权重可完全不加载 |
| **G-2** 改 `geometry_expert` 为 identity | 保留接口，`predict_cameras` 直接回传 GT | 改动小，但要处理 `_shared_scene_normalization` 的尺度归一 |
| **G-3** 优先核验外观分支独立入口 | 仓内已有 `finesplat/72_strip_pose_ckpt.py` 证明「剥掉 pose_regressor 后 `mvp_offset.MVPModel` 吃外部 `c2w`」可行 | **该脚本是评测导出工具，不等于训练入口就绪**；须验证逐键加载、原配置前向一致、反向可导 |

> **纠正旧表述**：§2.6.3 曾写「必须整体切到含 DA3 的 TwoExpertModel」，**过于绝对**。
> G-3（外观分支 + 外部相机）路径值得优先核验，代价可能远小于改 DA3。
> 但**目前不能认定训练入口已就绪**。

**✅ 已实现并验证（2026-12-11）**：`finesplat/11_known_camera_two_expert.py`

**决策（峰哥确认）**：**彻底关掉 DA3** + **薄壳 wrapper 不改官方仓**。

**为什么必须彻底关掉，而不是「保留但不用输出」**：
若把 `pred_*` 换成 GT，`compute_relative_camera_loss`（`loss.py:40-67`）比较的
`pred_c2w` 与 `gt_c2w` **恒等** → loss 恒 0 → **梯度为零**，DA3 完全不更新。
于是每次前向白跑 ViT-Giant 级推理、占 5.1G 权重内存，且留下「DA3 输出与 GT
尺度不一致」这类**不可预测误差**的入口——正是增训最该避免的。

**实现要点**：

| 项 | 做法 |
|---|---|
| 不改官方仓 | 动态生成 `KnownCameraTwoExpert(TwoExpertModel)` 子类，只重写 `_build_geometry_modules` 与 `forward` |
| 不构造 DA3 | 覆盖 `_build_geometry_modules` → `self.pose_regressor = None`（不注册为 Module，不进 state_dict） |
| GT 透传 | `_gt_cameras()` 直接用 `input/target_data_dict` 的 `c2w` / `fxfycxcy` 构造 `CameraBundle` |
| **不做二次归一化** | 数据集侧 `dataset.py:241` 已调 `_normalize_poses_to_input_frame`；官方对 DA3 预测值会再归一化一次（`model.py:189-193`），**注入 GT 时重复会让尺度错且不报错，只让 PSNR 莫名偏低** |
| 相机损失置 0 | `stage1.yaml` 三项权重非零（10/0.1/0.5）；注入 GT 后恒 0 但仍执行 `invert_SE3` + V×V 矩阵乘，配置须设 0 |

**实测结果（服务器，GPU）**：

| 项 | 结果 |
|---|---|
| 构造 | ✅ 229 个外观键完整，`pose_regressor.*` = **0** |
| 前向 | ✅ render `(1,10,3,448,448)`，loss 0.2635 / PSNR 9.53 |
| 相机损失 | ✅ trans/rot/intr **全为 0**（权重置 0 后） |
| **反向** | ✅ **162 个可训练参数全部拿到梯度，0 个无梯度**，grad norm 0.9954 |
| 关键层梯度 | tokenizer `1.48e-01`、高斯头 `2.75e-01`（都真的在更新） |
| **端到端** | ✅ 10 号迁移产物 `strict=True` 装入薄壳，229 键全对齐 |

**踩坑记录**：静态写 `class KnownCameraTwoExpert(TwoExpertModel)` 会失败——
官方 `__init__` 第一句是零参 `super().__init__()`，依赖 `__class__` 单元，
import 期才拿到父类时抛 `obj must be an instance or subtype of type`。
改用**动态生成子类**解决，官方仓仍一行不改。

**仍待验证**：真实 960P 数据上的显存峰值与 s/step（当前用合成 batch 冒烟）。

### 2.4 【P0】权重迁移：patch 4→8、gpp 4→64

**这是本轮真正的实现工作，不是配置改动。**

#### 2.4.1 维度的算术（已核）

`per_gaussian = 1(depth) + 2(image_offset) + 12(color,SH1) + 3(scale) + 4(rot) + 1(opacity,deg0) = 23`

| 参数 | 原 Stage-1（p4/gpp4） | 目标（p8/gpp64） | 倍率 |
|---|---:|---:|---:|
| tokenizer `image_tokenizer.1` | `(256, 192)` = 12×4² | `(256, 768)` = 12×8² | **4×** |
| `gaussian_decoder.1` | `(92, 1024)` = 4×23 | `(1472, 1024)` = 64×23 | **16×** |
| token/视角 @448 | 12,544 = 112² | **3,136 = 56²** | 1/4 |
| 高斯/视角 @448 | 50,176 | **200,704** | **4×** |

**高斯参数化必须保持一致**（depth + image_offset，不是 MVP 的 per-pixel xyz）。
**不得沿用旧方案的 opacity 9→1 转换**——那是 MVP 口径，与 FineSplat 无关。

#### 2.4.2 迁移方法（待实现 + 待验证）

| 张量 | 迁移方式 | 状态 |
|---|---|---|
| **其余所有键**（stage1/2/3 transformer、merge/resize block、dpt_head、register_token、loss_computer） | **形状完全相同，直接拷贝** | ✅ strict 已验证 |
| `image_tokenizer.1.weight` `(256,192)→(256,768)` | 4 个子块各占 48 维：把 patch=4 的 192 维**复制到 4 个 patch=8 子区域内**（等价「子块内重复」），或**零填充新位置**。两者都必须声明选择 | ⬜ 待实现 |
| `gaussian_decoder.1.weight` `(92,1024)→(1472,1024)` | 原 4 行/23 列 → 64 行/23 列：**子网格复制**（2×2 → 8×8 需 4×4 放大）或**零初始化新增行**。注意 `_expand_gaussian_head`（`mvp_offset.py:79+`）只支持**池化降采样**方向，**不能直接反用** | ⬜ 待实现 |

**`strict=False` 不能解决同名张量尺寸不一致**——`load_state_dict` 遇到 shape mismatch
即使 `strict=False` 也会**抛错**（不是跳过）。所以必须先离线重排张量，再加载。

**✅ 已实现并验证（2026-12-11）**：`finesplat/10_migrate_stage1_p4_to_p8.py`
+ `test_10_migrate_stage1_p4_to_p8.py`（**35 项断言全绿**）。

**实测结果**（服务器，真实官方权重）：

| 项 | 结果 |
|---|---|
| 四类计数 | 拷贝 **227** / 重排 **2** / 丢弃 **685**（pose_regressor）/ 新增 0 = **914** ✅ |
| 迁移后形状 | tokenizer `(256,768)`、高斯头 `(1472,1024)` ✅ |
| 目标模型对齐 | 外观分支 **229 键** missing=0 / unexpected=0 / 形状冲突=0 ✅ |
| 数值语义 | tokenizer tile+除4、高斯头 4×4 复制不缩放，**逐元素核对通过** ✅ |
| 目标配置 | `patch=8 gpp=64 → side=8 stride=1`，满足 `side*stride==patch` 断言 ✅ |

**两个关键设计决定（都踩过坑才定对）**：

1. **tokenizer 用 `tile`（整块重复）而非 `repeat_interleave`**，两者语义不同：
   - `tile`：`dst[ph2,pw2] = src[ph2 % 4, pw2 % 4] / 4` → p8 token = 覆盖范围内
     **4 个 p4 token 的均值**，保住 p4 的相对位置结构；
   - `repeat_interleave`：`src[ph2 // 2, pw2 // 2]` → 等于 p4 tokenizer 作用于
     2×2 池化后的 patch，**改变了预训练时的相对位置语义**。
   单测已验证前者：`p8 token == 4 个 p4 token 的均值`（max|Δ| < 1e-4）。
2. **高斯头复制后不缩放**（我第一版写成除 16，**是错的，已改**）：
   tokenizer 是 `nn.Linear` 对输入通道**求和**，复制会放大输出 → 必须除；
   高斯头**每行是独立高斯的参数，行间不求和**。源 1 个高斯覆盖 `stride=2` 的 2×2 cell，
   复制出的 4 个同参数高斯各覆盖 `stride=1` 的 1 像素 cell。
   **若把 depth 除 16 → 4 个高斯深度都变 1/16，几何完全错误；feature 除 16 → 颜色暗 16 倍。**

**已知代价（必须写进报告）**：这是**有损迁移**。64 个高斯里只有 **16 种独立取值**，
tokenizer 4 个子块共享权重 → p8 内部失去 p4 的空间区分度。**必须靠训练分化**，
所以 **B 点（迁移未训练）评测不可跳过**。

**仍待验证**：tokenizer 复制 vs 零填充两种初始化**未做对比**（当前只实现了复制）。
若 B 点损失异常大，应补零填充变体对照。

### 2.5 启动规则纠正：新实验从 step 0 计，不看步数看权重

**旧规则作废**：归档文档 §2.6.4 曾要求「起始 step 必须是 5000 才算加载成功」。
**这条对本实验不适用**——本实验改了结构（patch 4→8、gpp 4→64），
**加载预训练权重 ≠ 恢复旧 optimizer/scheduler/训练步数**，三件事必须分开。

| | 含义 | 本实验如何处理 |
|---|---|---|
| 加载预训练权重 | 把 914 键（迁移后）灌进模型 | ✅ 要做 |
| 恢复 optimizer/scheduler | 继承 Adam 矩估计与 LR 日程 | ❌ **不做**（`reset_training_state: true`） |
| 恢复训练步数 | 从 120K 起接着数 | ❌ **不做**（新实验从 step 0 计） |

**正确做法**：

1. **新实验从 step 0 计数**，同时在配置与日志里**记录源 checkpoint 步数**（`step=5000`），
   但**不把它当起始步**。
2. **初始化成功与否用逐键权重核验判定**，不看起始步数、不看首个 loss：
   - 迁移脚本输出「拷贝/重排/新增/丢弃」四类计数；
   - 加载后**抽样比对若干关键张量与源 ckpt 逐位相等**（被拷贝的那些）；
   - 新增行必须**确认是声明的初始化方式**（复制或零），不是随机。
3. **首个 loss 只作参考，不作判据**：结构变了，loss 量级本就不可预期。

> **为什么不能看步数**：`reset_training_state: true` 时 `auto_resume_job` 只取权重、
> 步数从 0 起（`training_utils.py:167+`）。此时「step 不是 5000」是**设计如此**，
> 不是加载失败。反过来，`strict=False` 会让「步数对、权重没加载」也能看起来正常。

### 2.6 执行顺序（改线后的真实路径）

| 步 | 动作 | 前置 | 状态 |
|---|---|---|---|
| 0 | 建 `appearance_backbone.pt` 空占位 `{"ema":{}}` + `ln -sf da3_giant.safetensors` | 无 | ✅ 已完成 |
| 1 | strict=True 校验官方 224 命中 914/914 | 步 0 | ✅ 已完成 |
| 2 | **【P0】位姿改造**：让 GT 内外参直达 raymap/高斯/渲染（§2.3） | 步 1 | ⬜ 未开始 |
| 3 | **【P0】权重迁移**：tokenizer 192→768、高斯头 92→1472（§2.4） | 步 1 | ⬜ 未开始 |
| 4 | 等 960P 转换完成 → 写 960P 清单（指向 `dl3dv_960_fs`） | — | ⏳ 4521/10347 |
| 5 | 复制 `stage1.yaml` → 改 5 处（`resize 448`、`num_views=[10]`、`target_views=[10]`、`res_dict=[[448,448]]`、`batch=[1]`） | 步 3 | ⬜ 未开始 |
| 6 | 200 步冒烟：显存峰值 / s-step / 反向可跑通 | 步 2、3、5 | ⬜ 未开始 |
| 7 | **B 点评测**（迁移未训练）→ 拿到「迁移本身损失多少」 | 步 6 | ⬜ 未开始 |
| 8 | 5K 验收 → 85K 正式 → **C 点评测** → 与 A 比对 | 步 7 | ⬜ 未开始 |

**步 2 与步 3 是并行独立的两个 P0，都必须完成才能起训。**
**步 7 不可跳过**——没有 B 点，C vs A 的提升无法区分「迁移的功劳」与「训练的功劳」。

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

> ⚠️ **有效 batch 差异是硬伤，无法消除。**
>
> 🔴 **2026-12-11 纠正**：旧文写的「官方 `batch_size_per_gpu: 8`（8 卡 = 64）」**是错的**。
> 官方 `train_update_dynamic.yaml:52-54` 实取是**按视角分桶的数组**：
>
> ```yaml
> num_views:          [6, 12, 24, 32]
> batch_size_per_gpu: [4,  2,  1,  1]
> ```
>
> | 视角桶 | 官方每卡 batch | 官方 8 卡有效 batch |
> |---|---|---|
> | 6 | 4 | 32 |
> | 12 | 2 | 16 |
> | 24 | 1 | 8 |
> | 32 | 1 | 8 |
>
> **官方没有 `8` 这个值**（最大是 4，6 视角桶）。
>
> 本实验是 **10 视角**，**无官方对应档**，最近的是 12 视角档（官方 8 卡 = 16）。
> 报告必须写明「本实验有效 batch = N，官方最近档（12 视角）为 16」，
> **不能让读者以为「85K 步等价」**。
>
> 📊 **2026-12-11 实测显存**：B200 dmon `fb` 列峰值 **134772 MiB ≈ 131.6 GiB**
> （卡 1，`sm=100%` 在训练）—— batch 翻倍预估 263 GiB **远超** 175 GB 上限，
> ⚠️ **不要把 batch 从 1 提到 2**。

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

### 4.6 ✅ 改线后（2Xplat 路线）：§4.3 的补丁落点与 800 vs 796 争议**不存在**

> **2026-12-11 核实。** §4.3 整节的纠结是 **MVP 路线**（`train_stage3.py` +
> `MVP/data/dataset.py` + `cv2` + `patch_factor=32`）的问题。
> **本实验 v4 改线走 2Xplat 入口，这两项都不成立。**

#### ① `square_crop` 不需要任何补丁

2Xplat 官方 `src/utils/dataset_utils.py` **原生实现**了 cover + 中心裁：

```python
def _resize_to_cover(image, target_h, target_w):
    """Scale image so both target dimensions are covered, preserving aspect ratio."""
    scale = max(target_h / orig_h, target_w / orig_w)
    scaled_h = round(orig_h * scale); scaled_w = round(orig_w * scale)
    image = image.resize((scaled_w, scaled_h), Image.LANCZOS)
    return image, orig_w, orig_h, scaled_w, scaled_h

def _center_square_crop(image, intrinsics, crop_size):
    w, h = image.size
    start_h = (h - crop_size) // 2; start_w = (w - crop_size) // 2
    image = image.crop((start_w, start_h, start_w + crop_size, start_h + crop_size))
    adjusted = intrinsics.copy(); adjusted[2] -= start_w; adjusted[3] -= start_h
    return image, adjusted
```

`_load_frame_image_and_intrinsics` 按 `square_crop` 开关二选一，
`DynamicInputDataset.process_frames` 直接传 `self.config.data.square_crop`。
**配置写 `square_crop: true` 就生效，不需要 `stage1-repro` 补丁。**

#### ② 重采样是 PIL **LANCZOS**，不是 `cv2`

这直接接上 MVP 项目已定的结论（`mvp/README.md`）：**LANCZOS 比 `cv2.resize` 高 0.30 dB**
（25.394 vs 25.090），且已排除「padding 刷分」。2Xplat 原生就是 LANCZOS，
**不需要像 MVP 路线那样纠结 `cv2` vs Lanczos**。

#### ③ 800 vs 796 争议消失 —— 实际是 **796×448 → 裁 448²**

2Xplat 没有 `patch_factor` 这个键。`_resize_to_cover` 只按目标尺寸算比例：

```
960×540 → scale = max(448/540, 448/960) = max(0.8296, 0.4667) = 0.8296
        → scaled_w = round(960 × 0.8296) = 796，scaled_h = round(540 × 0.8296) = 448
        → _center_square_crop(448) → 横裁 (796-448)/2 = 174 px
```

**结果：796×448 → 中心裁 448×448，横裁 174 px。**
没有「先缩到 800 再裁」的步骤，**§4.3 错 2 的三个契约（C1/C2/C3）全部不需要选**。

#### ④ 仍然成立的只有一条

`§4.3` 末尾那条**措辞纠偏依然有效**：960P 卷的 `transforms.json` 写 `w/h = 3840×2160`，
但实际图像是 960×540，**它不含 4K 的高频**。正确说法是「960×540 的 540 像素纵向有效区，
到 448² 是 0.83× 下采样」，**不能称「4K 信息量」**。

#### ⑤ 新增的、§4.3 没提的坑：`transforms.json` 口径必须先判

`finesplat/23c_prepare_dl3dv_dir.py` 的换基公式 `w2c = inv(A4 @ transform_matrix @ C_FLIP)`
里，`A4`/`C_FLIP` 是**硬编码常量**（`23_prepare_dl3dv.py:73-76`），只在 480P 官方 fixture
上逐位对拍过。但 DL3DV 目录至少两种布局：

| 布局 | 判据 | 换基该用 |
|---|---|---|
| 带 `applied_transform`（对拍过的口径） | `AT=present` | `A4@T@C` ✅ |
| nerfstudio 原生 OpenGL | `AT=absent` | `T@C` —— **不能直接转** |

⚠️ **写错不报错**：23 号 docstring 第 4 条已记过 —— `C` 漏掉会让每个相机朝向反 180°
（前景 z 全负）→ 图像模糊/重影，**但不抛异常**。

**判据已写成探针**：`yellow_hisi_b200/06_p_transforms.sh`，枚举 4 种换基组合、
按「相机是否朝向场景内部」打分，并检查 `applied_transform` 与旋转正交性。
已在合成数据上自测：23 号口径 → `BEST=A4@T@C`；OpenGL 原生 → `BEST=T@C W=DIFF_FROM_23`。

**`23c` 还有一个 `--scale` 必须显式给**（不猜）：`transforms.w ÷ 实际图片宽`。
960P 档是 4.0，但探针会实测（`SC=` 字段），因为少数场景的 960P zip 只有 480×270。

### 4.7 训练入口：为什么必须经 `13_exp448_train.py`（不能直接 `-m src.commands.train`）

官方入口是 `torchrun -m src.commands.train --config <yaml>`，它有两处本实验必须改：

| 官方行为 | 本实验需要 | 落点 |
|---|---|---|
| `load_model` 用 `class_name` 字符串取类 | 取 **11 号动态生成的薄壳类**（不在任何 `__dict__` 里） | `12_register_known_camera_model.py` 注册成 `src.commands.exp448_entry.KnownCameraTwoExpert` |
| `init_wandb_and_backup` 断言 `api_keys.yaml` 存在且 `wandb` 非空，然后 `wandb.init()` | 黄区上行被阻断，必须 **offline** | `13_exp448_train.py` 启动前设 `WANDB_MODE=offline` |

**为什么 11 号不能用静态子类**（该文件已写明）：官方 `TwoExpertModel.__init__` 第一句是
零参 `super().__init__()`，依赖 `__class__` 单元；静态子类若在 import 期才拿到父类，
零参 super 会抛 `obj must be an instance or subtype of type`。
所以必须是 `_make_class()` 动态生成 → 也就必须注册成模块属性才能被
`importlib.import_module(module_path).__dict__[class_name]` 取到。

**启动方式**：

```bash
cd <2Xplat 仓根>          # 官方 init_wandb_and_backup 按相对路径找 pretrained_weights/
HISI_B200_EXP448_REPO=<2Xplat 仓根> \
torchrun --nproc_per_node 2 \
    <media_code>/finesplat/13_exp448_train.py \
    --config <yaml> [key=value ...]
```

⚠️ 直接跑官方入口会 `ModuleNotFoundError: No module named 'src.commands.exp448_entry'`。

**`13_exp448_train.py` 只做三件启动前的事**，训练循环/优化器/EMA/checkpoint 全走官方：
1. `WANDB_MODE=offline`（`setdefault`，不覆盖已有设置）；
2. `api_keys.yaml` **不存在时**才建占位（绝不覆盖已有文件，可能含真 key）；
3. 注册薄壳类，然后 `sys.argv` 剥掉私有参数、转调官方 `main()`。

黄区侧的 `14_smoke_200.sh` / `15_formal_85k.sh` 是**薄壳**：只做路径解析、生成 yaml、
起 torchrun、汇总；训练本体就是本文件（算法侧通用入口，换机器也能跑）。

---

## 5. 显存与步速（最大未知，必须实测）

### 5.1 先算清楚规模

❌ **v3 此处两行算错，2026-12-11 外部审查指出并已核实纠正。**

正解：`每视角高斯 = (分辨率/patch)² × gpp`，**patch 与 gpp 要分开算**。

| 配置 | token/视角 | 高斯/视角 | 相对原 Stage-1 |
|---|---:|---:|---:|
| 原始：224 / p4 / gpp4 | 3,136 = 56² | 12,544 | 1× |
| 仅升分辨率：448 / p4 / gpp4 | 12,544 = **112²** | **50,176** | 4× |
| **目标：448 / p8 / gpp64** | 3,136 = 56² | **200,704** | **16×** |

**原文档把第二行写成 125,440、并据此算出 62.5%，均错。正确比例是 25%**
（50,176 / 200,704 = 0.25）。错误根源：把 448/p4 的网格当成 56²，
实际 448/4 = 112，是 **112² = 12,544**。

**对本实验最重要的两个推论**：

1. **目标与原始 Stage-1 的 token 数相同（都是 3,136），但高斯数是 16 倍。**
   所以**不能凭「token 数相同」推断显存/渲染耗时相近**——光栅化成本随高斯数线性增长。
2. 10 个输入视角 = **约 201 万高斯**。这个量级必须实测，不能靠推断。

**对照参考**：1-a（224²/p4/gpp16）8 卡 dmon 峰值 **58.1 GiB**
（`STAGE1_EXECUTION_PLAN.md:608`，80 GiB 卡）。但那个峰值含 stage3 的
`32v × 6400 token` attention（面积项），本实验是 10v × 2000token 级，
两项方向相反，**净结果无法先验判断，必须 200 步冒烟实测**。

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

## 6. 转换正确性怎么验 —— **已归档**

> 原 §6（转换等价性测试、`opacity_bias` 数值、定性检查）全部针对
> **MVP 路线的 opacity 9→1 转换**，已随起点改线归档至 `ARCHIVE_448_mvp_start.md`。
> **新主线不需要 opacity 转换**（`opacity_degree=0` 原生一致）。
> 新主线的正确性验证见 §2.4「逐键报告四类计数」+ §2.6 步 7「B 点评测」。

## 7. 评测口径 —— **已归档，新口径见 §2.1**

> 原 §7（10 视角自一致 fixture 改造、50 号 4 处改动、判定规则）已归档至
> `ARCHIVE_448_mvp_start.md`。
> **新主线改用 A/B/C 三点配对评测**（§2.1），不再依赖 50 号的
> `eval_ctx10_self.json` 改造。历史讨论仍可在归档文档查。

## 8. 执行步骤（编号脚本，落点按 AGENTS.md）

> ⛔ **本节整体作废（2026-12-11 改线）**。下方的 43/44/45/46 号作业与 9 号转换脚本
> 全部服务于**已归档的 MVP 路线**（`mvp.MVPModel` + `mvp.pt`），
> **不能用于 FineSplat 起点的新主线**。
>
> **新主线的执行顺序见 §2.6 的六步表**（改线后的真实路径）：
> 0. 建 `appearance_backbone.pt` 空占位 + `ln -sf da3_giant.safetensors` ✅ 已完成
> 1. strict=True 校验 914/914 ✅ 已完成
> 2. 等 960P 转换完成（4521/10347）
> 3. 写 960P 清单
> 4. 复制 `stage1.yaml` → 改 5 处配置
> 5. **先做 §2.3 位姿改造 + §2.4 权重迁移**（两个 P0，缺一不可）
> 6. 200 步冒烟 → B 点评测 → 5K 验收
>
> 保留本节仅供查考历史脚本用途。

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
| 2 | `50_eval_context_fit.py:331` 拒绝 `ctx ∩ tgt ≠ ∅` | **自一致 fixture 100% 被跳过**，`:372` 报「没有一个场景可评」 | 需加 `--self-consistency` 分支（原设计见 `ARCHIVE_448_mvp_start.md` §7.3）；**新评测口径按 §2.1 重做** |
| 3 | 无 `eval_ctx10` fixture | `:301` FileNotFoundError | 新增 `02b` 生成，且落盘帧身份映射 |
| 4 | `mvp.py:254-263` 的 `inference_mode` 分支把 PRoPE 写死 `960×544` | 用 inference 模式载入 448² 会 seqlen assert 失败 | **训练/评测都必须走 `train_stage == 1` 分支**，绝不用 `inference` 段配 448² |
| 5 | ~~`mvp.pt` 的 `opacity_degree=2` vs 目标 0~~ | — | **本实验已改线，不适用**。新起点 `opacity_degree=0` 原生一致；见 `ARCHIVE_448_mvp_start.md` |
| 6 | `mvp_offset._expand_gaussian_head` **只支持池化降采样方向** | 不能反用来做 p4→p8 扩展 | 本实验需**新写**迁移脚本（§2.4），不得复用该函数 |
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
| 22 | **`class_name` 字符串取不到 11 号的动态薄壳类** | 官方 `load_model` 用 `importlib.import_module(module_path).__dict__[class_name]`，而 `KnownCameraTwoExpert` 是 `_make_class()` 内部生成的，不在任何模块 `__dict__` 里 → 直接跑官方入口会 `ModuleNotFoundError` | 用 `finesplat/12_register_known_camera_model.py` 注册成 `src.commands.exp448_entry` 的属性，`class_name` 写 `src.commands.exp448_entry.KnownCameraTwoExpert`；**必须经 `finesplat/13_exp448_train.py` 启动**，不能直接 `-m src.commands.train`（§4.7） |
| 23 | **构造期 `_expand_gaussian_head` 会把迁移产物当 xyz 布局重写** | 迁移产物缺 `_image_offset_version` → `image_offset=False` 使 shape 检查短路 → `1472 % 23 == 0`、side_old=8、`8 % 8 == 0` 全部通过 → `split(..., [3, C, ...])` 把 `[depth, off_x, off_y]` 当 xyz 三行 → **depth 被三者平均、offset 清零，不报错** | 打 `finesplat/patches/2xplat_exp448_loadckpt.patch`（构造期只做形状预检，转换交给紧随的 `load_ckpt`）；12/13/14/15 号都有独立复核：grep 那一行还在就 die |
| 24 | **`_FRAME_DIST_BY_NUM_INPUTS` 白名单没有 10** | 官方只有 `{6,12,24,32}` → `num_views: [10]` 触发 `NotImplementedError` → `__getitem__` 重试 10 次后 `RuntimeError` | 打 `finesplat/patches/2xplat_exp448_stop_v10.patch` 补 `10: (40, 75)`。⚠️ 这是**按相邻两档线性内插**，不是官方实测值，报告必须标注 |
| 25 | **2Xplat 没有 `stop_steps`** | `total_forward_steps = train_steps * grad_accum_steps`，写进 yaml 也不生效，训练会跑满 120K horizon | 同上补丁补 `stop_steps`；**只改 stop_steps，不改 `train_steps`**（后者是 cosine horizon，改了 lr 曲线形状与 1-b 不可比） |
| 26 | **`wandb.init` 默认 online** | 黄区上行被策略阻断 → 挂住或失败 | `WANDB_MODE=offline`（`13_exp448_train.py` 会 `setdefault`，14/15 号再显式设一次双保险）。⚠️ 不能改成「跳过 wandb」：官方 `init_wandb_and_backup` 还负责 dump config + 备份源码，且 `log_to_wandb` 每 `wandb_log_every` 步都调 `wandb.log`，没有 `wandb.init` 会直接抛错 |
| 27 | **`api_keys.yaml` 两条 assert** | `init_wandb_and_backup` 断言文件存在 + `api_keys.wandb is not None`，缺了直接 AssertionError | `13_exp448_train.py` 在文件**不存在时**才建占位（绝不覆盖已有文件，可能含真 key）；offline 模式不联网鉴权 |
| 28 | **VGG19 权重是运行时隐式下载** | `perceptual_loss_weight: 0.2` → `LossComputer.__init__` 无条件 `os.system("wget https://www.vlfeat.org/...")`，**失败不抛异常**（只留 0 字节/HTML 文件），到 `scipy.io.loadmat` 才炸，报错离真因很远 | 预置到 `$REPO_2X/pretrained_weights/imagenet-vgg-verydeep-19.mat`（`loss.py:107` 写死相对路径，训练 cwd = 仓根）并校验 MATLAB 文件头 + `layers` 键；11 号已做。拿不到则 `perceptual_loss_weight=0` —— **那是改配方**（官方 0.2），报告必须写明 |
| 29 | **`transforms.json` 口径未判就转换** | `23c` 的 `A4`/`C_FLIP` 是硬编码常量，只在 480P fixture 上对拍过；OpenGL 原生布局该用 `T@C`。**写错不报错**，只让每个相机朝向反 180° → 图像模糊/重影 | 先跑 `yellow_hisi_b200/06_p_transforms.sh`，看 `BEST=` 是否 `A4@T@C`；`DIFF>0` 则不能直接转（§4.6 ⑤） |
| 30 | **`23c` 的 `--scale` 不给默认值** | `transforms.w ÷ 实际图片宽` 若与假设不符，内参整体差一个倍率，**不报错** | 探针的 `SC=` 字段实测（960P 档应为 4.0）；`23c` 缺 `--scale` 直接退出，且实测尺寸与推算不符时拒绝转换 |
| 22 | **不能复用 51 号评本实验的 ckpt** | 它的 `cfg_for_ckpt` 只认 224/92 行，1472 行 → 「无法判定阶段」→ 写 `EVAL_SKIP` 跳过**每一个** ckpt → `NO_RESULT`。手填 `CFG_STAGE` 更糟：会跑成留出协议，数字与自一致口径不可比 | 用 **46 号**（同 50 号引擎，协议与阶段显式钉死）。§8.3 第 3 条 |
| 23 | **不能复用 39 号看本实验进度** | 39 号断言 `Converted pretrained gaussian_decoder.1.weight`（`mvp_offset` 的运行期头转换）；本实验用 `model.mvp.MVPModel` 永不打印该行 → 每轮报假告警 | 用 **45 号**：断言 `Loaded model from`，并把 mvp_offset 转换日志当**反例**。§8.3 |
| 24 | **`data_path` 是相机 json 路径清单，不是场景 ID 清单** | 指到 `train_scenes.txt`（scene_id）会让 `open()` 全部失败；若被 dataloader 吞掉则表现为**步数不走**，很难看出根因 | 展开成 `.../train/<sid>/opencv_cameras.json` 绝对路径清单；43/44 号 preflight 断言首行 `*.json` + 抽样存在性 |

---

## 10. 与领导汇报时必须写清的五句话（2026-12-11 按改线重写）

1. **「起点是 FineSplat 官方 Stage-1 224，不是 MVP。」**
   领导指示已落实。原 `mvp.pt` 路线归档，不再作为执行依据。
   收益：`group_size=2` / `opacity_degree=0` / `sh_degree=1` **原生一致**，
   不需要像 `mvp.pt` 那样降阶或改组。

2. **「但这不是换权重，是换结构，要真做迁移。」**
   `patch_size` 4→8 使 tokenizer 从 `(256,192)` 变 `(256,768)`（4×）；
   `gpp` 4→64 使高斯头从 `(92,1024)` 变 `(1472,1024)`（16×）。
   `strict=False` 解决不了 shape mismatch（会抛错），必须离线重排张量。
   其余所有键形状相同，直接拷贝。

3. **「位姿改成输入，不预测——这是 P0，不是配置项。」**
   `forward()` 无条件调 `predict_cameras`，且 `camera_mode` 训练时被忽略。
   设 `gt_pose_gt_intr` 或冻结 DA3 **都不够**。要么短路 `predict_cameras`
   直接构造 `CameraBundle`，要么走外观分支独立入口（`72_strip_pose_ckpt.py`
   证明了可行性，但那是评测导出工具，训练入口未验证）。

4. **「高斯数是原模型的 16 倍，token 数却相同，不能凭 token 推资源。」**
   448/p4 = 50,176 高斯（4×）；448/p8/gpp64 = 200,704 高斯（**16×**）。
   10 视角约 **201 万**高斯。原文档算成「62.5%」是错的，正确比例 25%。
   显存与渲染耗时必须 200 步冒烟实测，不能推断。

5. **「评测是 A/B/C 三点，不是单臂。」**
   A=原 Stage-1+已知相机，B=迁移未训练，C=续训后。
   C vs B 看续训有效性，C vs A 看净收益。同场景/同帧/同相机/同分辨率/同预处理。
   自重建与未输入视角**分开报**。**本轮不归因单项改动。**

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

## 12. 本轮不做什么（边界声明，2026-12-11 改线后）

| 不做的事 | 原因 |
|---|---|
| 448² 之外更高分辨率 | 数据源止于 960×540 |
| 归因「分辨率贡献多少」 | 本轮只回答「整套配置是否更好」，见 §2.1 |
| 单独消融 `group_size` / `opacity_degree` | 新起点下这三项**原生一致**，无需消融 |
| 从 `mvp.pt` 续训 | **已改线**，归档于 `ARCHIVE_448_mvp_start.md` |
| 保留 DA3 位姿预测 | 与「已知相机」目标冲突，见 §2.3 |
| 沿用 MVP 的 opacity 9→1 转换 | 那是 MVP 口径，与 FineSplat 的 `opacity_degree=0` 无关 |
| 复用旧 optimizer/scheduler/步数 | 结构已变，见 §2.5 |
| 评测 SSIM/LPIPS 之外的新指标 | 三指标已足够；主评测器需改造，另行评审 |

---

## 11. 外部审查意见处理（2026-12-11，GPT 审查 6 条）

### 11.0 审查的边界声明

审查结论基于代码阅读与本地隔离测试，**未在黄区 B200 上完成真实训练验证**。
审查把「我们自己的代码」与「2Xplat 官方仓」混在一起列 —— 官方仓只能打补丁，不能改源。

| # | 问题 | 归属 | 核实 | 处置 |
|---|---|---|---|---|
| **5** | 迁移核验器与实际迁移方法不一致 | **我们的** | ✅ **实测成立** | ✅ **已修**（§11.1） |
| **4** | 11 号幂等标记太宽，旧补丁升级不了 | **我们的** | ✅ 成立 | ✅ **已修**（§11.2） |
| 3 | 15 号只查文件名判完成 | 我们（验收部分） | ✅ 成立 | ⬜ P1 待修 |
| 1 | 非有限梯度仍进 optimizer | 官方 `train.py` | ✅ 成立 | ⬜ P1 待修（需新补丁） |
| 2 | 多卡各自决定跳步 | 官方 `train.py` | ✅ 成立 | ⬜ P1 待修（需新补丁） |
| 6 | 恢复步数超目标仍继续（`==` 应 `>=`） | 官方 `train.py` | ✅ 成立 | ⬜ P2 待修（需新补丁） |

### 11.1 ✅ [P0] 迁移核验器与实际迁移方法不一致（审查项 5，已修）

#### 缺陷（实测确认）

旧 `verify()` 用**隔行隔列取样**判 tokenizer 子块一致：

```python
blk = v[:, 0::2, 0::2]                      # ← 隔行隔列
same = all(torch.equal(blk, v[:, i::2, j::2]) for i in range(2) for j in range(2))
```

但实际迁移是 **tile**（`10_migrate_stage1_p4_to_p8.py:125-127`）：

```
tile 语义: dst[ph2,pw2] = src[ph2 % 4, pw2 % 4] / 4
  dst[0,0]=src[0,0]  dst[0,1]=src[0,1]  dst[1,0]=src[1,0]  dst[1,1]=src[1,1]
  → 0::2 取到 src[0,0] src[2,0] src[0,2] src[2,2] —— **四个不同的值**
```

**numpy 复现**：tile 产物 verify **失败**，`repeat_interleave` 产物才通过 ——
旧核验器检查的是**另一种复制方式**，于是**正确的 tile 产物必然被拒绝**。

高斯头同理：旧版只比「首块」，失败仅打 `⚠️` **不置 `ok=False`**（静默放过）。

#### 修法

`verify(path, src)` 重写为三项（任一不过即失败，**不再有静默警告**）：

| 检查 | 内容 |
|---|---|
| ① 形状 | tokenizer / 高斯头必须是目标形状 |
| ② **与源重算的期望值逐位相等** | 把源张量再走一遍 `migrate_*`，与产物 `torch.equal` 比 —— **不依赖任何采样假设**，tile 与 repeat_interleave 都能正确区分 |
| ③ 其余外观键逐键核对 | 缺一个就失败（**禁止静默缺失**）；形状与数值都要与源逐位相等 |

另外：
- `--verify` **必须给源**（`--verify-src` 或复用 `--src`），不给直接失败 ——
  只查形状会放过错误的复制方式
- 保存时写 `_src_ref`（源路径）与 `_migration.method_tokenizer` / `method_head`（实际方法）
- 核验失败时会诊断「产物像是 repeat_interleave（本实现用的是 tile）」

#### 测试结果（WSL finesplat env，torch 2.8.0）

| 用例 | 期望 | 结果 |
|---|---|---|
| T1 正确 tile 产物 | 通过 | ✅ 通过 |
| T2 错误 repeat_interleave 产物 | 失败 | ✅ 失败（并诊断出「像是 repeat_interleave」） |
| T3 缺外观键 | 失败 | ✅ 失败 |
| T4 拷贝键数值被改 | 失败 | ✅ 失败 |
| T5 不给 `--src` | 失败 | ✅ 失败 |

**5/5 通过**（含审查要求的「错误产物必须失败」）。

### 11.2 ✅ [P0] 11 号幂等标记太宽，旧补丁升级不了（审查项 4，已修）

#### 缺陷

`2xplat_stage1_resume.patch` 改**两个文件**：

| 文件 | 改动 | 标记 |
|---|---|---|
| `training_utils.py` | 加 `ema` 参数与 `ema_restored` 返回 | `[stage1c] 传入则恢复 ckpt 内 EMA` |
| `train.py` | 加 `if not _ema_restored:` 的 EMA 保护 | `[stage1c-ema]` |

旧版 11 号**只 grep `training_utils.py` 的标记** → 「旧版补丁」（只有前半）的机器
被判「已打过」→ **`train.py` 的 EMA 保护永远装不上** → 断点恢复时
`update_ema(ema, model.module, decay=0)` 把刚恢复的 EMA 全部覆盖，
与连续训练**不一致**（不报错，只体现在指标上）。

#### 修法

`apply_patch()` 改为**多标记**：每个补丁声明它改的**所有**文件与标记，
**全部命中**才算已打过。

| 状态 | 旧行为 | 新行为 |
|---|---|---|
| 干净仓 | apply | apply ✅ |
| **旧版补丁（只前半）** | ❌ **误判「已打过」** | ✅ **REJECT**（明确报「旧版补丁」+ 缺哪个） |
| 新版（两半都在） | skip | skip ✅ |

拒绝时给出两条处置：① `git -C $REPO_2X checkout -- src/` 恢复干净基线后重跑
（⚠️ 会丢掉所有已打补丁）；② 手工按 diff 补上缺失那半。
**明确写「不要用 FORCE 绕过」** —— EMA 保护缺失不会报错，只会体现在指标上。

另加**三条语义复核**（不再只查通用标记）：

```
grep -q 'if not _ema_restored:'            train.py          → EMA 恢复保护在
grep -q '_ema_restored = auto_resume_job'  train.py          → 第 5 个返回值被接收
grep -q 'ema_restored'                     training_utils.py → auto_resume_job 内部有分支
```

### 11.3 ⬜ P1/P2 待修（需你确认策略）

| # | 问题 | 归属 | 需要的决策 |
|---|---|---|---|
| 1 | 非有限梯度仍进 optimizer | 官方 `train.py:114` | 无（检查梯度范数即可） |
| 2 | 多卡各自决定跳步 | 官方 `train.py:163` | ⚠️ 审查建议「**异常统一终止并诊断**」而非新增复杂跳步机制 —— **需你确认** |
| 3 | 15 号只查文件名判完成 | 我们的 15 号 | 无（读 ckpt 内部步数） |
| 6 | `cur_step == total_forward_steps` 应改 `>=` | 官方 `train.py:150` | 无 |

官方 `train.py` 的实际代码（main HEAD 已核）：

```python
loss_is_finite = not (isnan(loss) or isinf(loss))
if loss_is_finite:
    grad_norm = clip_and_step(...)   # ← 只查 loss，不查梯度（项 1）
    cur_param_step += 1
else:
    print_rank0("NaN or Inf loss ... skipping")
optimizer.zero_grad(set_to_none=True)
lr_scheduler.step()                  # ← 跳步也推进（项 3）
update_ema(ema, model.module)        # ← 跳步也更新 EMA（项 3）
```

### 11.4 配方差异（审查提出，我们已有依据）

| 项 | 审查要求 | 我们的状态 |
|---|---|---|
| `scale_bias`：官方 `-5.5137` vs 当前 `-6.9` | 保留需明确依据 + B 点诊断 | ✅ 已有两条独立证据（几何推导 + MVP per-pixel 原配方），并标注「B 点异常则 `-6.9` vs `-5.5137` 对照」—— 见配置文件 `:34-50` |
| 10 输入＝10 目标自重建 | 是实验选择，不能说「已知相机必然要求」 | ✅ 方案已按实验选择表述 |
| lr `2e-5` / AdamW / 外观损失权重 | 无依据不改 | ✅ 与官方 Stage-1 一致 |
| 85K/120K | 记录有效 batch、实际样本量、耗时 | ✅ 方案 §2.5 与 15 号已要求 |

### 11.5 审查的验收标准（我们认同）

> **不要仅以「语法通过、单测全绿、冒烟未报错」作为允许启动 85K 的依据。**

已按此补的验证：
- 迁移链路：**迁移→保存→核验**完整测试 + **错误产物必须失败**的测试（§11.1，5/5）
- 补丁：**旧版补丁必须被拒绝**而非误判跳过（§11.2，3/3）

⬜ 尚未补（审查第五节要求，列入正式长训前必做）：
1. **原结构一致性**：224/p4/gpp4 下用同一官方权重 + 已知相机，比较自定义封装与官方推理路径的高斯参数与渲染结果
2. **真实前后向**：黄区用正式配置短跑，确认 tokenizer / 主干 / 高斯头获得有限梯度并更新；DA3 不参与
3. **恢复一致性**：固定数据与随机条件，比较连续训练 vs 保存后恢复的 model / EMA / optimizer / scheduler / 步数
4. **提前评测**：训练前存 A、B，早期 ckpt 就评测 C（不等 85K 完成）

### 11.6 ✅ [P1/P2] 非有限值守卫 + 停止条件 + 内部步数验收（审查项 1/2/3/6，已修）

**采纳策略**：审查建议的「**异常统一终止并诊断**」而非新增复杂跳步机制。
理由：异常后继续跑出来的 checkpoint 本来也不可信，而「跳过」会掩盖问题并让各 rank 状态分裂。

#### 新增补丁 `finesplat/patches/2xplat_exp448_nan_guard.patch`（139 行，只改 `train.py`）

⚠️ **必须最后打**（11 号已排在第 5 位）：它改的 `clip_and_step` 与训练循环是其它
补丁之后才稳定的锚点。**生成方式**：在「已打前 4 个补丁并 commit」的树上做 diff，
避免把前 4 个补丁的 hunk 混进来（第一次生成时踩过，导出的 592 行补丁含无关改动）。

| 审查项 | 官方原实现 | 修复后 |
|---|---|---|
| **1** 非有限梯度进 optimizer | `clip_grad_norm_` 后**直接** `optimizer.step()` | `clip_and_step` 返回 `(grad_norm, stepped)`；`grad_norm` 非有限则**不 step** |
| **2** 多卡独立跳步 | 各 rank 自己判 `loss_is_finite` | `dist.all_reduce(bad_t, op=MAX)` 汇总，**所有 rank 一致动作** |
| **3** 跳步仍推进 scheduler/EMA | `lr_scheduler.step()` + `update_ema()` 无条件执行 | 异常时 **raise**，**不**推进 scheduler/EMA、**不**写 ckpt |
| **6** `==` 停止条件失效 | `if cur_step == total_forward_steps` | 改 `>=`；启动时核对恢复步数，超目标则报错退出 |

⚠️ **梯度裁剪不能代替数值检查**：`clip_grad_norm_` 只做缩放，inf/NaN 缩放后仍是 inf/NaN。

#### 实测（WSL finesplat env，torch 2.8.0）

| 用例 | 官方原实现 | 修复后 | 判定 |
|---|---|---|---|
| `loss=0` 但 `grad=inf` | 参数被污染成 NaN | `stepped=False`，参数未污染 | ✅ |
| 正常梯度 | 更新 | 更新（`grad_norm=1.0`） | ✅ |
| 连续 2 次异常 | scheduler 推进 2 步（lr 0.25） | raise，lr 未动（1.0） | ✅ |
| 恢复 step=3 / 目标 step=2 | 继续训练 | 立即停止 | ✅ |
| rank0 正常 / rank1 NaN | 参数分裂 | `all_reduce MAX` 后全局可见 | ✅ |

**5/5 通过**。

#### 15 号验收：新增 P1b「读 ckpt 内部步数」（审查项 3）

官方 `save_checkpoint`（`training_utils.py:222-243`）存了两个字段：

```python
"fwdbwd_pass_step": cur_step,      # 前向次数（**含被跳过的**）
"param_update_step": param_step,    # **成功更新次数**
```

所以「文件名步数到了」**不等于**「有效更新数到了」。15 号新增核验：

| 检查 | 判据 |
|---|---|
| 内部步数 | 读 `fwdbwd_pass_step` / `param_update_step`，缺任一即失败 |
| **跳步数** | `gap = fw - pu`；`gap > 0` 显式报出，`gap/fw > 5%` 直接失败 |
| 有限性 | `model` / `ema` 每个浮点张量 `torch.isfinite().all()`；`optimizer.state` 逐项查 |
| 步数达标 | `fw >= stop_steps`（不信文件名） |

> 若 `gap > 0`，15 号会提示「训练时用的不是打过 `nan_guard` 的仓」——
> 因为打了该补丁后异常会**统一终止**而非跳过，不该留下跳步。

#### 11 号接入

- 补丁清单加第 5 个（**最后打**），`apply_patch` 多标记判据覆盖它
- 标记计数段加 `nan=` 列
- 语义复核加 4 条：梯度有限性 / 跨卡汇总 / `>=` 停止条件 / 异常终止

**5 补丁连打验证**（干净基线，模拟 11 号顺序）：`stage1c_offset` → `stop_v10` →
`stage1_resume` → `exp448_loadckpt` → `nan_guard` **全部 apply 成功**，
4 条语义复核全命中，语法通过。

#### 至此审查 6 条全部处理完

| # | 问题 | 状态 |
|---|---|---|
| 1 | 非有限梯度进 optimizer | ✅ 补丁 `nan_guard` |
| 2 | 多卡独立跳步 | ✅ 补丁 `nan_guard`（统一终止） |
| 3 | 跳步推进 scheduler/EMA + 15 号只查文件名 | ✅ 补丁 + 15 号 P1b |
| 4 | 11 号幂等标记太宽 | ✅ §11.2 |
| 5 | 迁移核验器不一致 | ✅ §11.1 |
| 6 | `==` 停止条件 | ✅ 补丁 `nan_guard` |

⬜ **仍未补**（§11.5 列的四项，属正式长训前必做）：
原结构一致性、真实前后向、恢复一致性、提前评测。
