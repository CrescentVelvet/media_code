# ABLATION_448_P8_GPP64_CASCADE.md — 级联（cascade）架构消融方案 E5（正式）

> 立项 2026-12-15 草案；同日 20:0x 峰哥拍板转**正式**。
> 承接 `ABLATION_448_P8_GPP64.md`（第一轮）、
> `ABLATION_448_P8_GPP64_NEXT_ROUND.md`（E3 已闭合）、
> `ABLATION_448_P8_GPP64_DEPTH3X.md`（E4 已判负归档）。本文件是**第四轮消融（E5）**。
> 结论先行，推导在后。所有数字可回原文核对；不确定处标【待核实】。
> **焊死（不回头改，2026-12-15 峰哥拍板）**：
> ① 接口 = **(b) 特征级联**（stage3 dpt feature → 投影注入下一段）；
> ② 拓扑 = **三个 MVP 一步到位**（MVP₁ 冻结 + MVP₂/MVP₃ 联合训练，参数深度 3×14=42 与 E4 depth3x 数字对齐）；
> ③ 目的 = 网络加深提升**几何质量**；④ 资源 = 4 卡 0,2,3,6（E4 判负释放）；
> ⑤ 注入设计 = **P3**（s3 → proj(1024→1024) → add 到 stage3 输入；选型讨论与同事建议澄清见 §3.2）。
> E4 判负结果（−0.1909dB）已回填 §0/§1/§5；bug 审查记录见 §9。

═══════════════════════════════════════════════════════════════════

## 0. 状态快照（2026-12-15，E4 判负后更新）

| 项 | 状态 | 来源 |
|---|---|---|
| E4（depth3x 42 层） | **🔴 已判负归档（2026-12-15）**：B004（E4 **40K**）vs B003（E3 80K）**−0.1909dB**（704² self 34 例口径：B003 23.5427 / B004 23.3518，t=−7.82，2/34 胜，CI 不含零→显著），未达 +0.3dB 阈值 → 按 DEPTH3X §5 判定阴性「加深不值」，回退 E3 | hisilicon_bench 六方对比实测（日志 2026-12-15 §B004）；代价确定：参数量 240.70M→470.39M（**1.95×**）、FLOPs 5189.68→7290.30 G（**1.40×**，50 号实测） |
| ⚠️ 归因 caveat | B004=**40K** vs B003=**80K**，**步数变量混淆**——严格讲「深度无效」归因不干净（自训曲线 100K 峰值后单调退化，40K 远未到峰值段） | 峰哥知悉该 caveat 后仍判负：即使同步数追平，代价（1.95× 参数、1.40× FLOPs）确定且高——**算力换不到质量**；干净归因需同步数对比，成本不值得再投 |
| 同事经验输入 | 「层数倍增没有反复堆叠来的有效」 | **E4 阴性已给出本场景第一手证据支持前半句**：层数倍增（42 层，其中 28 层随机初始化）无效。⚠️ 但注意 **E4 ≠ duplicate stacking**——E4 的 28 个新增层是随机初始化，不是复制已有层；同事的「反复堆叠」若指**复制堆叠**，那仍是未被 E4 检验的独立假设 |
| E4 资源释放 | 0,2,3,6 四卡随 E4 归档释放（同事仍占 4,5） | §3 分支 6 升级为 4 卡方案 |
| E4 文档归档 | `ABLATION_448_P8_GPP64_DEPTH3X.md` §5 判定已回填 | 2026-12-15 |
| **E5 拍板（2026-12-15 20:0x）** | 接口 **(b) 特征级联** + **三段拓扑**（MVP₁ 冻结 + MVP₂/MVP₃ 联合，等效 42 层）+ 4 卡 0,2,3,6 | 峰哥决策；§3 全部分支焊死，草案转正式 |

## 1. 背景与动机

同事经验输入「层数倍增没有反复堆叠来的有效」。**E4 已用本场景第一手数据验证了前半句**：
42 层（depth3x）在参数量 1.95×、FLOPs 1.40× 的确定代价下，B004（40K）比 B003（80K）
**−0.1909dB**（704² self 34 例，t=−7.82，2026-12-15 六方对比实测），未达 +0.3dB 阈值，
判定阴性归档（归因 caveat 见 §0：步数变量混淆，但代价确定——算力换不到质量）。
这支持了同事的怀疑——加深这条路在本场景收效甚微。但 E4 的 28 个新增层是**随机初始化**
而非复制已有层，所以 E4 只否了「层数倍增」，没有否「复制堆叠」（duplicate stacking）
——后者仍是未被检验的独立假设。E5 按峰哥决策走 **cascade（首尾相连）** 路线。

2026-12-14 晚曾否决「三个 MVP 首尾相连」（方案 B），三条理由：①完整 MVP 输出是
**高斯参数**（经 dpt_head + gaussian_decoder）不是特征 → 接口语义断裂；②转换层全新 →
无法部分载、对照链断；③tokenizer/head/decoder 重复三份 → 参数×3 全量。
**峰哥拍板的 (b) 特征级联同样逐条化解这三条**：接口取 **stage3 dpt feature**（进 dpt_head
之前，是特征不是高斯）→ 语义不断裂；投影层全新但 **MVP₂/MVP₃ 主体 100% 全载**（tokenizer
12 通道不动、14 层结构不动，比渲染图方案的部分载还干净）；三段共用同款 head/decoder 结构，
MVP₁ 冻结复用 E3 C80K，只训两份。

**机制优势（cascade vs E4 depth3x 的核心差异）**：E4 把 28 个随机初始化层**插入**已训好的
14 层中间，插入点上下表征被随机层打散，85K 内修不完；cascade **完整冻结 MVP₁**，其表征
100% 保留，MVP₂/MVP₃ 从它的输出 feature 继续算——不存在「插入随机层破坏已有表征」的问题。
这是同事假设成立的机制解释，也是本消融要验证的假设。

## 2. 命名：E5，不是 E4-1

E 编号谱系按「一轮一个变量」：E1 lr/warmup、E2/E3 target random、E4 depth3x（深度）。
级联是**流水线拓扑变化**（三个模型串联 + 新增接口），初始化路径与 E4 不同族；
叫 E4-1 会误读为 E4 微变体。独立编号 **E5**，文档即本文件。

## 3. 焊死的分支（7 个，2026-12-15 峰哥拍板）

| # | 分支 | 焊死值 | 理由 / 备注 |
|---|---|---|---|
| 1 | **接口形态** | **(b) 特征级联**（stage3 dpt feature → 投影 → 注入下一段） | 峰哥拍板：唯一真「加深」（前向计算图相连，等效深度成立）+ 几何路径最直接（dpt feature 就是 dist/深度回归的输入）。(a) 渲染图级联是「迭代求精」非加深，(a+) 渲染 RGB+depth+alpha 变体留 backlog；(c) 高斯参数级联是细化范式，第一轮不做。 |
| 2 | **级联方向** | **input 视角 feature**（自重建理解传给后段） | 与 E3/E4 的 random target 语义一致（input 自重建 + target 泛化）；target 方向循环依赖不做。 |
| 3 | **训练方式** | **MVP₁ 冻结（E3 C80K）+ MVP₂/MVP₃ 联合训练** | 变量只有级联接口；MVP₁ 表征 100% 保留（规避 E4 插入随机层问题）；**不加中间监督**（m1/m2 输出不算 loss，变量少），留 follow-up。 |
| 4 | **MVP₂/MVP₃ 初始化** | **14 层迁移产物部分载 ×2**（E3 同起点） | (b) 下 tokenizer 不动、结构不动 → 主体 **100% 全载无 missing**（比渲染图方案干净）；新增仅 proj12/proj23（随机）。 |
| 5 | **预算/配方** | lr 1e-5、warmup 2000、random、stop 120K horizon 不动；**batch 冒烟实测定** | 算力 ≈ fwd×3 + bwd×2 ≈ **2.3× s/step**【推测】，墙钟 ≈ E3×2.3，C 档早判兜底；显存 ≈ 2× 单模型【推测】（MVP₁ `no_grad` 不存 backward 激活），batch 被迫降则 lr 线性缩、报告写明。 |
| 6 | **资源分配** | **4 卡 0,2,3,6**（E4 判负释放；4,5 同事占） | 与 E3/E4 同资源锚点，横向可比性最强。 |
| 7 | **「反复堆叠」定义** | **cascade 已拍板** | duplicate stacking 未被 E4 检验（28 层随机初始化 ≠ 复制层），留 backlog 支线。 |

### 3.1 为什么冻结 MVP₁（推导，2026-12-15 峰哥提问的存档）

冻结 MVP₁ 不是省算力的单一理由，是四重考量叠加的设计约束：

| # | 考量 | 机制 | 如果 MVP₁ 也训练会怎样 |
|---|---|---|---|
| 1 | **对照纪律**（消融硬约束） | E 编号谱系「一轮一个变量」。冻结 → 变量只有「级联接口」一个 | 变量变成「接口 + MVP₁ 自身微调」**两个**，归因混淆 |
| 2 | **机制优势**（对照 E4 的核心论据） | E4 判负的机制解释是「28 随机层**插入**已训 14 层中间，打散表征」。cascade 的卖点就是 MVP₁ 完整冻结、表征 100% 保留 | 梯度回传同样扰动其表征（虽不如插入随机层剧烈），「完整保留的前段」前提消失，对照 depth3x 的机制论据失效 |
| 3 | **判定锚定**（归因链完整性） | MVP₁ = E3 C80K，已评定、与判定锚点一致。冻结时 E5 =「E3 完整能力」+「级联增益」，增益干净归因 | E5 =「变化后的 MVP₁」+「级联」，增益说不清；若 MVP₁ 被后段梯度带坏，**已评定的 E3 C80K 好权重被污染**，横向判定「vs E3」的锚消失 |
| 4 | **资源与稳定性**（工程约束） | `no_grad` 前向不存 backward 激活、不算梯度——显存只多输出 feature（小），算力只多 1 fwd，总计 ≈2× 单模型【推测】 | 显存 ≈3×、算力 ≈ fwd×3+bwd×3 ≈ 3× s/step【推测】，batch 很可能被迫降到 1、lr 缩，墙钟 ≈ E3×3；且 **moving target**：proj12 学「投影到 MVP₂ 表征空间」，MVP₁ 在动 → 输入分布漂移 → proj12 不断重学 → 振荡、收敛拉长 |

外加 ⑤ **调试锚点**：MVP₁ 冻结时输出可离线复算校验（B 点对照、feature 目检），是 debug 的稳定参照物。

**「不冻结」的诚实权衡**：端到端联合训练理论上限更高（三段共调到全局最优，MVP₁ 的 feature
自适应成「更适合被注入」的形式），但上述四条全破，且崩溃时整个链路归因读不出来。
**中间方案（follow-up 候选）**：E5 判胜后解冻 MVP₁、小 lr 联合微调（curriculum 式逐段解冻）
——兼顾「干净归因先行」与「联合上限后探」。

### 3.2 注入设计选型记录（2026-12-15 晚讨论，峰哥拍板 P3 的推导存档）

**① 文档原方案否决（源码论证）**。转正式时的注入设计是「stage3 输出 → 注入下一段
stage1 输出后」。源码核实（`C:\code\2Xplat\src\model\model.py:396-483`）发现三个 stage 的
token 形状互不相同：s1 per-view 3136 token（56×56，dim1=256）、s2 per-view 784 token
（28×28，merge↓2×，dim2=512）、s3 global 混合 1960 token（14×14×10v，merge↓4×，dim3=1024）。
原方案源 (1960, 1024, global) vs 目标 (31360, 256, per-view)——**token 16 倍差 + dim 4 倍差 +
布局 global/per-view 语义断裂**，三重 mismatch 无法简单 add，写代码前否决。

**② 三个候选**（按形状对齐难度排序）：

| 候选 | 做法 | 优势 | 代价 |
|---|---|---|---|
| P1 同构三注入 | s1→s1、s2→s2、s3→s3 分别 add（同 dim 可零投影） | 零形状问题，最保守 | 「加深」语义弱（DenseNet 式复用，非串联） |
| P2 额外 token 拼接 | s3 proj→dim1 拼进 stage1 token 序列 | attention 天然支持变长（成本+6%） | 位置编码缺失需设计，语义模糊 |
| **P3 高层融合注入（焊死）** | s3 → proj(1024→1024) → add 到 stage3 输入 | **形状对齐**（patch 部分源/目标都是 per-view (196,·)×10v；⚠️ 2026-12-15 审查精确化：stage3 输入 x₂ 实为 (b,2000,512) **交错布局含 register** [v_r(4),v_p(196)]×10，注入须 per-view reshape 后 `x₂[:, reg:] += proj`，register 不动——12b 实现如此，不是简单整体 add），语义清晰（底层自算、高层参考） | 等效深度 14+8 弱于严格 42 层串联（措辞已修正） |

推荐当时是「P1+P3 组合冒烟」，峰哥直接拍板 **P3**（2026-12-15 20:2x）。

**③ 同事建议的澄清（同日）**。同事建议「一个 MVP 的输出用神经网络转换到符合下一个 MVP
输入的维度」。字面拆解是「输出 → 输入」，**严格说不是 P3**（P3 是高层输出 → 高层输入）：

| 同事说的 | 两种解读 | 评估 |
|---|---|---|
| 「输出」 | ① 高斯参数（完整输出） | = 已否决的 (c) 高斯参数级联 |
|  | ② stage3 feature（口语化） | → 注入「底层输入」= P4 上采样版：1960→31360 需 16 倍 token 扩展 + global→per-view 布局反转，adapter 必须很大，信息稀释 + 对照变量膨胀，违背消融纪律 |
| 「用神经网络转换」 | 单投影层 vs 多层网络 | P1/P3 的 `nn.Linear` 正是该思想的最小实例；多层大 adapter 会膨胀消融变量 |
| 「到输入维度」 | 底层（tokenizer 后） | 形状论证后唯一可行的落地是 **stage3 输入（高层）**，P3 = 同事建议在形状约束下的最干净落地 |

结论：P3 与同事建议在「用神经网络转换维度」思想上完全一致，分歧只在注入位置；
「输出=高斯还是 feature」「转换网络=单层还是多层」两点未向同事确认，但 P3 的 proj
思想方向一致，不阻塞拍板。

## 4. 技术设计（焊死路径：特征级联三段）

### 4.1 拓扑：三段串联 + 注入点

```
原图 ─→ [MVP₁ 冻结（E3 C80K，14 层）] ── s3 feature (b,1960,1024) ─→ [proj12 Linear(1024→1024)]
         │（no_grad 前向）                                            └─ add 到 MVP₂ **stage3 输入**
原图 ─→ [MVP₂ 训练（14 层）] ── s3 feature (b,1960,1024) ─→ [proj23 Linear(1024→1024)]
         │（fwd + bwd）                                               └─ add 到 MVP₃ **stage3 输入**（同法）
原图 ─→ [MVP₃ 训练（14 层）] ──→ dpt_head → gaussian_decoder → 高斯 → 渲染 target → loss
```

- **注入点 = P3（已焊死，2026-12-15 20:2x 峰哥拍板）**：MVP₁/MVP₂ 的 **stage3 输出 feature**
  （`_stage3_global_cross_view` 返回，model.py:468-483，进 dpt_head 前，信息最全、含几何——
  dist 回归的输入）→ `proj Linear(1024→1024, bias=False)` → **add 残差注入下一段 stage3 输入**
  （`_stage2_...` 输出 x，model.py:464-466，merge_block2 后、`_stage3_global_cross_view` 调用前）。
  **形状论证（源码核实，2026-12-15 审查精确化）**：源 m1_s3 是 per-view (b×v, 196, 1024)
  不含 register（`_stage3_global_cross_view` 返回 `x[:, reg:]`，model.py:483）；目标 x₂ 是
  (b, v×200, 512) **交错布局含 register** [v_r(4), v_p(196)]×10。patch 部分 token 数与布局
  per-view 对齐（196×10v），只差 dim，一个投影解决；**register 不注入**（精确实现：
  per-view reshape 后 `x₂[:, reg:] += proj`，12b `_inject`）。两级分工：MVP₂/MVP₃ 的
  stage1/stage2 自己从原图提取底层/中层特征，stage3 融合时参考前段高层理解。
- **投影层**：`nn.Linear(1024, 1024, bias=False)` ×2（proj12/proj23）。全新随机初始化。
  81 号自检要求：非零、非单位阵、全部有限。
- **等效深度语义（措辞修正）**：MVP₂/MVP₃ 各跑完整 14 层（stage1/2 自算 6 层 + stage3 融合
  8 层），总参数深度 3×14=42，但**严格串联语义弱于 E4 单体加深**（P3 下前段只提供高层
  feature，不是逐层串联）。横向判定「级联 vs 加深两种扩容路线」仍然成立，报告措辞据此调整。
- **级联方向**：input 视角 feature（分支 2 焊死）；MVP₃ 负责最终重建（target 泛化）。
- **备选注入点（留记录不采用）**：P1 同构三注入（s1→s1/s2→s2/s3→s3，零形状问题但加深语义最弱）、
  P2 额外 token 拼接（s3 拼进 stage1 序列，位置编码缺失需设计）——选型过程见 §3.2。

### 4.2 模型侧改动（2Xplat patch）

| 改动 | 位置 | 说明 |
|---|---|---|
| 暴露中间 feature 接口 | `model.py` TwoExpertModel | 现有 forward 已是分段方法（`_stage1_tokenize_and_encode` / `_stage2_cross_view_and_downsample` / `_stage3_global_cross_view`，model.py:403-405），wrapper 直接分段调用即可拿到 s3 feature（`x[:, num_register:]`，model.py:483）与 stage3 输入 x——**不需要新增 forward_features 接口**，改动比预想小 |
| `CascadeTwoExpert` wrapper | `model.py` 新增类 | 持有 m1/m2/m3 三个 `KnownCameraTwoExpert` + proj12/proj23；`m1.requires_grad_(False)` 且 forward 包 `torch.no_grad`；forward 顺序：m1 跑三段拿 m1_s3（no_grad）→ m2 跑 `_stage1`+`_stage2` 得 x₂ → 注入 `x₂[:, reg:] += proj12(m1_s3)` → m2 跑 `_stage3` 拿 m2_s3（**不 decode**——decode 三件套冻结，§4.3）→ m3 同理 `x₃[:, reg:] += proj23(m2_s3)` → m3 完整三段 + `_decode_gaussians` 出高斯算 loss |
| 注入实现 | wrapper forward 内 | **残差 add（2026-12-15 审查精确化）**：x₂ 是 (b, v×200, 512) **交错布局** [v_r(4), v_p(196)]×10（register 40 个 token 含在其中）；m1_s3 是 per-view (b×v, 196, 1024) 不含 register（`_stage3_global_cross_view` 返回 `x[:, reg:]`，model.py:483）。精确实现：x₂ per-view reshape `(b,v,l,d)` → `x₂[:, reg:] += proj12(m1_s3)` → reshape 回 (b, v×200, d)——**register 不注入、patch 部分 per-view 对齐**（12b `_inject`，自检冒烟验证 register 不动、patch 逐位对齐） |

⚠️ **tokenizer/dataset 完全不动**（12 通道不变、输入只有原图+相机）——这是 (b) 相对
渲染图方案的最大工程优势：评测链路（70/72/43/44 号）输入也不用加任何东西，
forward 内部自动跑三段。

### 4.3 训练侧改动（源码核实后：**零 patch**）

| 项 | 结论（源码证据） |
|---|---|
| optimizer | **零改动**——`create_optimizer` 只收集 trainable 参数（training_utils.py:71 docstring「optimized_param_dict contains only trainable parameters」），m1 `requires_grad_(False)` 与 m2 decode 三件套自然排除 |
| EMA | **零改动**——`ema = deepcopy(model)`（train.py:42）后 `requires_grad(ema, False)` 全关；`update_ema` 按参数名逐一 EMA，m1 值不变 → EMA(m1)=常量，无害且随 ckpt 保存（推理需要） |
| loss | **零改动**——`_training_forward` 用 m3.loss_computer，只算 m3 最终输出（终段监督） |
| DDP 连通性 | m1 全冻不进 buckets；**m2 的 decode 三件套（dpt_head/gaussian_decoder/loss_computer）冻结**——m2 不 decode 不算 loss，不冻结会报 unused parameters；scale_bias/opacity_bias 等是 float 构造参数（model.py:348-351）不进 state_dict；VGG 全 frozen（loss.py:142-143）。可训练参数键 287 个（12b 自检实测），全部连通 |
| 显存/算力 | MVP₁ `no_grad` fwd 不存 backward 激活；MVP₂/MVP₃ 各一份 fwd+bwd。总算力 ≈ **2.3× s/step**【推测】、显存 ≈ **2× 单模型**【推测】（另有三份 frozen VGG ≈432M 参数冗余，B200 下可接受），batch 由 14 号冒烟实测定 |

### 4.4 初始化（81 号）

`finesplat/81_cascade_init_ckpt.py`（media_code）生成 cascade 初始 ckpt：

| 部分 | 来源 | 自检 |
|---|---|---|
| m1 | **E3 C80K**（`4gpu_b2_e3/ckpt_formal/ckpt_0000000000080000.pt`，ema 键；⚠️ 命名是 `ckpt_{step:016}.pt`——training_utils.py:250，README ① 曾误写 step_* 已修） | 逐位 `torch.equal` |
| m2 / m3 | 14 层迁移产物（`stage1_448_p8_gpp64.pt`，E3 同起点） | 逐位 `torch.equal` |
| proj12 / proj23 | 随机初始化 `nn.Linear(1024, 1024, bias=False)`（dim3→dim3，⚠️2026-12-15 冒烟实测修正：x₂ 已被 resize_block2 升维到 dim3（model.py:831），非 dim2） | 非零、非单位阵、全部有限 |
| missing 集合 | == {`proj12.*`, `proj23.*`} 精确匹配 | 硬门 |

### 4.5 改动清单与落点（2026-12-15 落地后修正：**零 2Xplat patch**）

| # | 物 | 职责 | 落点 | 状态 |
|---|---|---|---|---|
| 81 | `finesplat/81_cascade_init_ckpt.py` | 三段部分载 + 投影随机 + 三项自检（§4.4）；**纯键拼接不构造模型**（比 80 号轻），本机假 ckpt 三场景验证通过 | media_code | ✅ 已落地 |
| 12b | `finesplat/12b_register_cascade_model.py` | `CascadeTwoExpert` wrapper（§4.2）+ 注册进 `src.commands.exp448_entry`（与 12 号 KC 共存）；自检含参数统计（602 键、可训练 357.5M/冻结 796.7M）、6 项冻结集合硬门、注入形状冒烟 | media_code | ✅ 已落地，自检全过 |
| — | ~~model/train patch~~ | **取消（源码核实后零 patch）**：wrapper 走 12 号同款 runtime 注册机制（importlib 装进 `sys.modules`），官方仓一行不改；optimizer/EMA 见 §4.3 | — | ✅ 修正 |
| — | 13 号入口 | `HISI_B200_ENTRY=cascade` 时加载 12b 注册器（内部已调 12 号，KC 共存）；无 env 行为与历史一致 | media_code | ✅ 已落地 |
| — | 14/15 号 heredoc | 同一 `HISI_B200_ENTRY=cascade` env 驱动 class_name（KC→Cascade），默认 KC 向后兼容 | media_code | ✅ 已落地 |
| — | 新 yaml | `exp448_p8_gpp64_cascade.yaml`：nlayer 2/4/8（每段 14 层）、class_name 占位注释、wandb 名区分；tokenizer 12 通道不变 | media_code | ✅ 已落地 |
| — | **01g gate 同步** | `_CN_OK` 白名单加 `CascadeTwoExpert`；tokenizer 768 断言不变；cascade yaml **60/60 全过** | media_code | ✅ 已落地 |
| — | 评测链路 | 70 号 `build_model` 认 cascade yaml → 构造 wrapper；输入只有原图，forward 自动三段。**不需要渲染图**（渲染图方案的评测漏洞随 (b) 失效）；43/44 号 B005 臂 `LABEL=b005_e5_cascade` | media_code | ⬜ 待执行时验证 |

> 注：渲染图方案的 82 号预渲染脚本、dataset 改动、训练-渲染同源风险（旧风险编号）**全部随 (b) 拍板取消**。

> 注：渲染图方案的 82 号预渲染脚本、dataset 改动、训练-渲染同源风险（旧风险编号）**全部随 (b) 拍板取消**。

## 5. 对照设计

| 点 | 定义 | 意义 |
|---|---|---|
| A | 官方 stage1_224res.pt | 与 E3/E4 同一点 |
| B | 级联架构未训练（81 号产物） | 验证「三段部分载 + 投影层随机」本身不引入退化——预期**低于** A（投影层随机、注入扰动），B→C 的爬升弧度是级联有效的第一手证据 |
| C | 级联训练后 | C10K/C40K/C80K/C120K（17 号同款参数化） |

**横向对比**：E5 C80K vs E4 C80K —— **「级联 vs 加深」两种扩容路线的并排**，直接检验同事假设。
（措辞修正 2026-12-15 20:2x：P3 注入下等效深度语义弱于严格 42 层串联——MVP₂/MVP₃ 的
stage1/2 自算、stage3 融合，前段只提供高层 feature；横向判定仍成立，但不再表述为
「等效深度相同的并排」。）
**E4 数字已出（2026-12-15）**：比 E3（B003）**−0.1909dB**（704² self 34 例口径），
E4 判负归档——「加深」锚点固定在 E3 之下 0.19dB：**E5 打平 E3 即胜 E4，达 +0.3dB 即 cascade 显著优于加深**。
⚠️ 变量纯洁性 caveat（已大幅解除）：(b) 下 E5 输入管线与 E3/E4 **完全一致**（只有原图+相机），
变量只剩「架构 + 投影层」；剩余 caveat 是 E4 B004 为 40K、E5 锚点为 80K 的步数差异（§0）。

## 6. 判定口径（焊死，不回头改）

| 判定 | 阈值 | 结论 |
|---|---|---|
| **主判定** | E5 heldout ≥ E3 C80K heldout + 0.3dB | 与 E4 同锚点，保证横向可比 |
| **横向判定** | E5 C80K vs E4 C80K 谁更高 | **级胜 = 同事假设成立**；深胜 = E4 路线更优；两者同档 = 架构收益等价，选便宜的 |
| 分级归因 | C80K 未达但 C120K 达 | 级联有效但收敛变慢（同 E4 分级归因） |
| 防作弊 | self PSNR 不劣于 E3 同档 | 自重建口径只防退化 |
| 防打架 | LPIPS/SSIM 只报告 | 不参与判定 |

⚠️ 判定锚点「E3 C80K heldout 精确值」仍是【待核实】（DEPTH3X §5 同一空缺），
从 17 号报告提取后回填，判定才可执行。

## 7. 风险清单

| 风险 | 表现 | 对策 |
|---|---|---|
| R1 投影层随机 | proj12/proj23 从零 → 注入扰动起步退化，B 点预期低于 A | 预期行为；看 C10K 是否低于 E3 同档、C40K 是否爬回；B→C 爬升弧度是级联有效的第一手证据 |
| R2 训练链路改动 | model/train patch（wrapper、注入、optimizer/EMA 覆盖范围） | 冒烟 200 步先过（14 号同款），别直接正式；patch 走 15 号复核通道 |
| R3 资源 | ~~E4 占 0,2,3,6~~ | **已解除（2026-12-15）**：E4 判负归档，0,2,3,6 四卡空闲；4,5 仍被同事占。E5 用 4 卡 batch=2 有效=8 lr 1e-5（与 E3 完全同资源） |
| R4 「反复堆叠」定义 | 峰哥已拍板 cascade | duplicate stacking 留作 backlog 支线 |
| R5 变量纯洁性 | (b) 下输入管线与 E3/E4 完全一致（只有原图+相机） | 变量只剩「架构 + 投影层」；剩余 caveat：E4 B004 为 40K vs E5 锚点 80K 的步数差异（§0），报告写明 |
| R6 E4 未判先开 | ~~E4 还在 40K→120K 途中~~ | **已解除（2026-12-15）** |
| R7 显存 | 三段 fwd+bwd ≈ **2× 单模型**【推测】（MVP₁ `no_grad` 省 backward 激活） | 14 号冒烟实测定 batch；被迫降到 1 则有效 batch=4、lr 线性缩 5e-6，报告写明与 E3 的 batch 差异 |
| R8 注入点 | ~~stage3→stage1 后 add 未验证~~ | **已焊死 P3（2026-12-15 20:2x）**：s3 → proj(1024→1024) → add 到 stage3 输入 patch 部分（register 不动、per-view reshape 对齐，12b `_inject` 自检冒烟验证）；选型与否决论证见 §3.2。残留风险：P3 实际收益未实测，B 点退化幅度待评 |
| R9 算力墙钟 | ≈ **2.3× s/step**【推测】（fwd×3 + bwd×2） | 120K horizon 不动；C 档早判兜底（C10K/C40K 未现爬升迹象可提前止损）；墙钟 ≈ E3×2.3 |

## 8. 执行清单 + 一页速查

| # | 任务 | 状态 |
|---|---|---|
| 1 | ~~先评 E4 中途档~~ | ✅ 已闭合（2026-12-15）：E4 完整评测判负 −0.19dB，归档 |
| 2 | ~~峰哥跟同事确认「反复堆叠」定义~~ | ✅ 已拍板 cascade（2026-12-15，§3 分支 7）；duplicate stacking 留 backlog |
| 3 | ~~峰哥拍板 §3 其余分支~~ | ✅ 已拍板（2026-12-15 20:0x）：接口 (b) + 三段拓扑 + 4 卡，文档转正式 |
| 4 | ~~写 81 号、model+train patch、01g 白名单、新 yaml；82 号取消~~ | ✅ 已闭合（2026-12-15）：81 号（三场景验证过）+ **12b 注册器（自检全过，零 2Xplat patch）** + cascade yaml（01g 60/60）+ 01g 白名单 + 13/14/15 `HISI_B200_ENTRY=cascade` 开关；model/train patch 源码核实后取消（§4.3/§4.5） |
| 5 | 黄区：81 号生成初始 ckpt → 13 门 → 14 冒烟（新 OUT_DIR、卡 2,3，**batch 实测定 + P3 注入验证**）→ 15 正式（卡 0,2,3,6 + ENTRY=cascade）→ 16/17 | ⬜ 命令段见 yellow_hisi_b200/README.md E5 段 |

```
判定：按 §6，heldout ≥ E3 C80K + 0.3dB？且与 E4 C80K 并排谁高？
```

> ⚠️ 与 E4 共用链路代码（13/14/15/17 号 override 通道、01g gate）都已参数化，
> E5 的改动集中在 §4.5 的新物（81 号 + 12b 注册器 + yaml + 01g 白名单 + ENTRY 开关），
> **不动训练链路既有代码、零 2Xplat patch**。

## 9. bug 审查记录（2026-12-15，峰哥要求「再审查一下 bug」的输出）

源码核实基线：`C:\code\2Xplat`（本机），与黄区同仓。

| # | 级别 | bug / 漏洞 | 证据 | 处置 |
|---|---|---|---|---|
| 1 | 🔴 方案错误 | 草案 §4.3「concat 成 6 通道」 | 渲染图在 `_build_raymap_input` 配 ray 后也是 12 通道（model.py:938），最终 concat **24 通道**；6 通道说法与 §4.2 自相矛盾 | 已修正（§4.2/§4.3） |
| 2 | 🔴 漏洞 | **评测链路漏渲染图**：只写了训练集预渲染 | 17 号 heldout、43/44 号 B005 臂评 E5 都要渲染图输入；评测集（31 场景 + 34 case）不渲染则 E5 ckpt 训完**无法评测** | 已写入 §4.3「评测侧渲染图」+ §8 清单第 5 条 |
| 3 | 🔴 漏洞 | **01g gate 会拦 E5 yaml**：line 77 硬编码 `DST_TOK_IN = 768`（12×8²），断言 5「tokenizer 输入=768」 | E5 yaml in_channels=24 → 24×64=**1536** ≠ 768，gate 直接判失败 | 已写入 §4.3「01g gate 同步」+ §8 清单第 4 条；yaml 落地前 01g 先参数化 |
| 4 | 🔴 工程约束缺失 | dataset/model 改动在 **2Xplat 仓**（黄区），media_code 改不了它（单向网络） | 黄区只能 pull media_code | 已写入 §4.3：两处改动做成 **patch 文件**走 15 号补丁复核通道 |
| 5 | 🟡 表述错误 | 草案 §4.2「第一层 conv 权重 768→1536 列」 | tokenizer 是 `nn.Linear(in_channels×patch², d_model)`（model.py:912），**不是 conv** | 已修正（§4.2） |
| 6 | 🟡 数字【待核实】 | §4.1 渲染规模按 **2915** 场景估算 17.5 GB | 2915 是旧转换默认子集；E3/E4 实际清单是 `dl3dv_train.txt`（官方清单 10350）。若按 10350 则 ≈ **62 GB**【推算：10350×10×448²×3 uint8】 | 维持【待核实】标注，黄区 `wc -l` 清单后回填 |
| 7 | ✅ 已确认 | E4 −0.1909dB 的口径 = **704² self 34 例**（hisilicon_bench 六方对比）；heldout（17 号）未评 | 日志 2026-12-15 §B004：B003 23.5427 / B004 23.3518，t=−7.82 | 归因 caveat 已写入 §0；DEPTH3X §5.1 同步 |
| 8 | ✅ 无此问题 | 训练-渲染同源是否泄漏 | 渲染图分布由冻结 MVP₁ 决定，训练/评测同源一致，不构成泄漏；过拟合风险由 heldout 兜底 | 已写入 §7 R8 |

> 审查结论（草案阶段）：方向（渲染图级联、冻结 MVP₁、14 层部分载）无需推翻；
> 漏洞集中在工程落地（评测渲染图、01g、patch 通道）与两处数字/表述错误，已全部回填修正。

> **审查结论更新（2026-12-15 20:0x，(b) 拍板后）**：#1（6 通道）、#2（评测渲染图）、
> #6（渲染规模）、#8（训练-渲染同源）**随 (b) 特征级联拍板自动失效**——渲染图整条链路取消、
> 82 号取消、dataset/tokenizer 不动。#3（01g 拦 24 通道）同步失效（tokenizer 12 通道不变，
> 768 断言保留）。仍有效的工程约束：#4（2Xplat patch 通道）转移到 model/train patch；
> #5/#7 已闭合。(b) 新增注意事项：显存 ≈2×【推测】（R7，冒烟实测定）。
> **后续更新（2026-12-15 20:2x）**：注入点已焊死 P3（R8 更新）；形状对齐已源码核实
> （per-view patch 对齐 + register 不动，§4.2）；`forward_features` 接口不需要——现有
> 分段方法（model.py:403-405）直接可用，改动比预想小。

> **训练前审查（2026-12-15 21:0x，峰哥要求「审查一下是否有 bug」第二轮）**——三项新增
> 发现全部修复：
>
> | # | 级别 | bug | 证据 | 处置 |
> |---|---|---|---|---|
> | 9 | 🔴 **致命** | `CascadeTwoExpert` 缺 `load_ckpt`：官方 `train.py:39` 调 `model.load_ckpt(config.model.mvp_weights_path)` 灌初始权重，wrapper 是独立 nn.Module 不继承 `TwoExpertModel`（model.py:1241） | E5 启动即 AttributeError | 已修：12b 加 `load_ckpt`（镜像官方 + missing/unexpected 打印），自检冒烟覆盖文件+目录分支 ✅。resume 走 `training_utils.load_checkpoint`（`model.load_state_dict`，nn.Module 自带）不受影响 ✅ |
> | 10 | 🔴 **评测阻断** | 70 号 `build_model` line 407 注册器写死 12 号 + line 426 `class_name=dotted` 强行覆写 | 评 Cascade ckpt 构造 14 层 KC，602 个 m1./m2./m3. 键全 unexpected 被硬门拦 | 已修：70 号按 `is_a` + env `HISI_B200_ENTRY=cascade` 选注册器（A 点恒 KC、B/C 按 env），四组合逻辑验证 ✅；17/43 号头部补 E5/B005 用法 |
> | 11 | 🟡 命名错误 | README ① `--m1-src .../step_0000000000080000.pt` | 官方 `save_checkpoint` 命名是 `ckpt_{step:016}.pt`（training_utils.py:250）——黄区跑 81 号会 FileNotFoundError | 已修（README ① + CASCADE.md §4.4） |
> | 12 | 🟡 文档-实现不一致 | §3.2/§4.2 的注入描述「(b,1960,·) 完美对齐、无需 reshape」 | stage3 输入 x₂ 实为 (b,2000,512) **交错布局含 register** [v_r(4),v_p(196)]×10，直接整体 add 会错位；12b `_inject` 用 per-view reshape + register 不动已正确处理 | 文档 5 处表述已精确化（§3.2 两处、§4.2、R8、§9 尾注） |
> | 13 | 🔴 **维度设计错误（冒烟实测发现）** | proj 输出维度设计成 dim2=512 | 黄区 14 号冒烟报 `tensor a(1024) vs b(512) mismatch`（`_inject` line 98）：**x₂（stage3 输入）的 patch token 已被 resize_block2=Linear(dim2,dim3)（2Xplat model.py:831）+ merge_block2 升维到 dim3=1024**，而 s2 是 resize 之前取的（dim2=512）——把 s2 的 dim 误当 x₂ 的 dim 是根因 | 已修：proj = **Linear(dim3→dim3)**（12b/81/本文档同步）；12b 自检冒烟 x₂ 形状改 (2,2000,1024) 重过 ✅；81 三场景回归过（proj shape (dim3,dim3)）✅。⚠️ **黄区旧 81 产物（proj weight (512,1024)）与新 Linear(1024,1024) 形状不匹配，必须重跑 81 号重新生成** |
