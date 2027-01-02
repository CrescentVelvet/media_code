# E6-2 · 分两段训练——A 段几何（多源深度）→ B 段产品域外观（方案，2026-12-22）

## 当前路线图（2026-12-30）

**几何主线为 [E6-2-A4](E6_2_A4_FACE_GEOMETRY.md)**，与 A2 同从 E8-1-A1 50K 启动，冻结 S1/S2，用五源深度训练 60K，DL3DV 仅评测。A3 承接六源原始配方的数据对照。[E6-2-A5](E6_2_A5_DATA_DRIVEN_REFINEMENT.md) 从 A2 60K EMA 暖启，不改网络，以六源联合训练、目标覆盖和双向可见表面 Chamfer 修复透明与漏覆盖。颜色侧 [E6-5-2](E6_5_DUAL_FORWARD.md) 已从 A1 60K 完成独立训练和 36 场景评测，[E6-5-3](E6_5_3_REFINENET1.md) 已评测，下一组为 [E6-5-5](E6_5_5_DPT_S3.md) 短测，B5 保留单前向对照。下图表示加载谁的权重，编号不代表依次续训。

```text
E8-1-A1 50K（共同起点，768² / p8 / gpp16）
├── E6-2-A1 60K  联合训练深度与外观，已完成
│   ├── E6-2-B1  保留颜色，V1，主干可训，训练中
│   ├── E6-2-B4  几何严格冻结，只训颜色，12K 完成，选 8K
│   ├── E6-2-B5  原结构、严格冻结，B5a / B5b 分别从 A1 起，B5c 按需补做
│   ├── E6-5-2   固定 A1 几何，颜色侧独立末卷积和 SH 行，12K 完成，选 8K
│   ├── E6-5-3   颜色侧增加 refinenet1，12K 完成，选 10K
│   ├── E6-5-4   颜色侧完整 DPT，条件对照
│   ├── E6-5-5   颜色侧完整 DPT + S3 最后两层，短测准备
│   └── E6-5-6   颜色侧完整 DPT + S3 全八层，条件预留
├── E6-2-A3      六源数据驱动，沿用 A1 联合损失，待数据验收
├── E6-2-A2 60K  只训练深度，已完成
│   ├── E6-2-B2  颜色清零，用 V1 继续训练，60K 已完成，留作对照
│   ├── E6-2-B3  几何严格冻结，只训颜色，12K 完成，选 10K
│   ├── E6-2-A7  清零颜色，SH0 → SH1，局部随机背景，无显式 α 损失，Wild 46 类占 5%，八卡 SH0 在 15K 触发回退，无安全档
│   └── E6-2-A5  从 A2 暖启动，60K 及最终快评完成，优先比较 50K / 60K
│       ├── E6-2-A6  原 20K 周期 5K 停训；独立 60K（134304641）已完成七档开发评测，均未过 §5，保留 A5
│       ├── E6-2-A8  同从 A5 60K EMA 起步，第四轮方案不变，第四轮代码修复待独立复审和真实标注，未标定、未训练
│       └── A5 +20K   原配方条件备选，无需先于 A6 进行
└── E6-2-A4 60K  固定 S1/S2，五源深度，只训 S3（含输入适配）、DPT 和几何头，待实现
```

**A5、A7、B2 与 B3 共用 A2 权重作起点，但训练状态分开。** A5 只加载 A2 60K EMA，重置优化器和调度器，允许几何与颜色一起变化。B3 不加载 B2 或 A5，也不依赖 B1 或六源 A3。E8-1-A1 是共同起点，E6-2-A1 是从它续训出的联合训练对照。

### A3 至 A8 的分工

- **A3** 与 A1 同起点、同单前向联合训练配方，60K。六源按 Hypersim / UE / G-Objaverse / BlendedMVS / WildRGB-D / DL3DV = 25 / 20 / 15 / 10 / 10 / 20。原 A4-5 并入此处。首轮保留输入距离 L1，暂不引入 §1.6 的 Chamfer 切换，避免同时改变数据和匹配方式。六源和身份隔离通过后才跑。
- **A4** 从 E8-1-A1 50K EMA 独立训练 60K。Hypersim / UE / G-Objaverse / BlendedMVS / WildRGB-D = 31.25 / 25 / 18.75 / 12.5 / 12.5。DL3DV 只评测，无教师。冻结 tokenizer、register、第一组 merge / resize、S1/S2 与 SH 行。开放 S3（含第二组 merge / resize）、DPT、解码器 LayerNorm 与 176 行几何权重。输入深度、渲染深度、覆盖和脸前干扰共同监督，UE 人脸加权。先验五源，再做 200 步短测，通过才正式训练。见 [A4 冻结 §3.2–3.3、遗忘 §4.5、交接 §9](E6_2_A4_FACE_GEOMETRY.md)。
- **A5** 从 A2 60K EMA 只加载权重，网络和 bias 不改，优化器、调度器、步数从零。六源固定 25 / 20 / 15 / 10 / 10 / 20，RGB 全开，五源深度保留输入 L1 并加目标渲染深度、alpha 覆盖和双向可见表面 Chamfer，DL3DV 只做外观。全部参数允许更新，以低学习率和几何锚保留 A2 的墙地平整收益，重点补回人物透明和漏覆盖。正式训练 134244162 已完成 30K 快评。HS 覆盖接近 A1，深度 MAE 在 64/75 个场景优于 A1。DL 留出仍低 2.08 dB，HS / DL 输入全图合计 0/99 胜。见 [30K 逐场景复盘](E6_2_A5_DATA_DRIVEN_REFINEMENT.md#a5-30k)。
- **A5 选档**　[50K / 60K 最终快评](E6_2_A5_DATA_DRIVEN_REFINEMENT.md#L361) 已完成。两档在 HS、DL 留出上基本平台。[同窗回查](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-real-audit)已覆盖 UE、DL、Wild 四档和 HS、ScanNet++ 两档。60K 的 DL 一致性较好，50K 的墙地离面贡献较低，两档在有标区域的离面贡献均高于 A2。已选 60K EMA 暖启动 A6，保留离面风险。
- **[A7](E6_2_A7_PROGRESSIVE_SH.md)** 从 A2-60K EMA 独立出发，只清零 SH 颜色行，保留 A2 旋转和 opacity，采用 B006 颜色限幅。真实单窗初始几何、合成非零 DC 解锁 RGB 最大差均为 0，正式 1K 的模型和 EMA 几何零漂移。
  - **当前数据**　[WildRGB-D 46 类](E6_2_A7_PROGRESSIVE_SH.md#a7-wild46)占 5%，21,676 个训练场景，原 30 例与新增 430 例分组评测。七源共 44,350 个训练场景，比例不变。ScanNet++ 仍为 851 个训练场景和 100/98 窗双口径。端侧兼容性在部署前必验。
  - **SH0**　[H100 零步和梯度通过](E6_2_A7_PROGRESSIVE_SH.md#a7-preflight)，[第 101 步重放和八卡 200 步复验](E6_2_A7_PROGRESSIVE_SH.md#a7-restart)通过。[扩类后独立复验](E6_2_A7_PROGRESSIVE_SH.md#a7-wild46) 1,600 窗一致，几何零漂移。[正式八卡 1K 和 32 窗标定](E6_2_A7_PROGRESSIVE_SH.md#a7-sh0-1k)通过。从[正式 5K](E6_2_A7_PROGRESSIVE_SH.md#a7-sh0-5k)继续到 10K、15K。[首次分段复核](E6_2_A7_PROGRESSIVE_SH.md#a7-sh0-review)按[五种结果](E6_2_A7_PROGRESSIVE_SH.md#a7-sh0-gate)判定 `ROLLBACK`。HS / DL 留出较 5K 提高 1.12 / .95 dB，墙地 MAE 降低，海思输入和中点低 α 面积却连续扩大至 10.65% / 12.46%。没有合格 SH0 历史档，15K 已停，未进入 20K。
  - **SH1**　仅 `READY_FOR_SH1` 加人工确认可进入[切换验收](E6_2_A7_PROGRESSIVE_SH.md#a7-sh1-gate)。模型与 EMA 分别验 T0–T2 无损、T3 首步漂移和中断恢复。通过后才到 +2K，再分段至最多 +20K。与 A5、最佳 SH0 同窗比较，留出或几何退化则回退。
- **[A6 5K 综合复盘](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-summary)**（2026-12-31）海思输入 +0.562 dB、真实留出 +0.317 dB。输入和插值 α<0.99 面积分别减少 13.24、13.52 个百分点，镜框复线、手指拖影和表盘模糊仍在。墙、地深度 MAE 增加 15.18%、16.29%，保留 A5 60K。[第四轮本地修复](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-round4-fix)已处理 [P0-H/I 对拍](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-parity-round4)及 P0-F/B、P1-A/C/G/J/H：`159` 35/35 项、`161` 自检、`156` 163-key 同构均通过，真实双进程 Gloo 证明异常步不推进训练状态，标定生成/消费与全量评测/掩码审计回归通过。[H100 启动复核](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-h100-review)中 gsplat 和 VGG 通过，[启动问题修复](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-launch-fix)已通过本地回归，[七源实审](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-real-audit)有 85 个训练候选被拒，HS 固定窗只有 71/75 例两类均有有效 GT，ScanNet++ 原始位姿存在异常跳变。[数据修复](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-integrity)并隔离 66 例后已用 A5 60K EMA 完成零步对拍，32 窗实测锁定四系数。按 [case25 和 34 例复盘](E6_2_A5_DATA_DRIVEN_REFINEMENT.md#a5-case25) 保留六项联合改动。10 输入 + 5 新视角分组监督、GT 可见性、可靠表面 α 0.98、局部随机背景、DL 新视角停止梯度 α 加权和真实域配比调整，单次前向，不改网络，不拆消融。
  - **[七源配方](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-data)** 按 Hypersim / UE / G-Objaverse / BlendedMVS / WildRGB-D / ScanNet++ / DL3DV = **15 / 20 / 10 / 5 / 5 / 10 / 35%**。六个深度源合计 65%。独立 A6 manifest，[七源实审](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-gpu-start)通过 23,534 例。Wild 三类 853/30，ScanNet++ 851/50，跨度 20–40。UE 372 训练，A5 已见的 9 例只作回归，34 例最终验收。
  - **[第四轮修复结果](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-round4-fix)**　`159` 用真实加载链绑定共享 A4 并统一 ED/α 维度，CPU 替身主流程 `parity`/`all` 正例与六类负例通过；`158` 把跨 rank 坏步归约提前到全部更新之前；`161→13b` 完成七源 RGB/六源几何、170 项零注入、真实 32 窗重试链与独立门禁重算；`160` 通过 HS 75、Wild 30、DL 24、ScanNet++ 50×2、UE 9/3 与 34/5、Hisi 1–34 全量门禁及墙地私有掩码/审计入口回归。原 P1-D 由 P0-H/I 联合验收。
  - **恢复与停训决策**　HS 整体 75 例，墙地按已核实有效分母。ScanNet++ 同时报 49 和 50 例。补充视角只作诊断。[等效 3K 双向双组梯度和独立 200 步预检](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-short)均通过。已从 A5 EMA 启动 `short` 到 5K。[第 4,104 步奇异位姿](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-4104)触发数据加载失败，4K 断点有效。`recover4k` 实测通过，134288693 沿用 20K 余弦周期恢复到 5K。[五域及海思开发评测](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-5k)完成，输入提升但墙地 MAE 连续两档越线，镜框重影仍在。原 20K 曲线停在 5K，保留 A5。优先查墙地误差和逐输入前方贡献。Wild 46 类需另验独立清单。
  - **[独立 60K 长周期对照](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-long)**（2027-01-01）从 A5 60K EMA 重新初始化，原七源与四项标定值不变。观察 5K / 10K / 20K / 30K / 40K / 50K / 60K，不因 5K 指标自动截短。选档仍执行原门槛。[H100 准备通过，8 卡作业 134304641 已启动](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-long-h100)。
- **[A8](E6_2_A8_SURFACE_CONTRIBUTION.md)**　从 A5 60K EMA 独立起步，保留 SH1、部署和四项联合优化。[第四轮审查](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-review4)新增 2 项 P0、4 项 P1。[可靠平面](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-ed)用法向偏差修正训练 ED，双向 Chamfer 锁定原射线。补充同层质量保底、共享参数更新方向、粗尺度边缘降权与尺度截断检查。按[七源配方](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-data)保留 Hypersim 20%、DL3DV 30%、WildRGB-D 46 类共 5%。先核实 P0-E 训练墙地与排除区、隔离 A6 背景掩码，独立复验 44,350 例并复现斜面反例。按 [T1–T43](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-tests) 分阶段验收，通过实装对拍后做[32 窗自然与激活前扰动标定、46 类补充诊断](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-calib)和 200 步预检。单组 20K 周期，2K 查趋势，5K 停下评测。[本地首版](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-code)已做合成斜面、双 worker 和双进程 Gloo 回归。[第一轮代码审查修复](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-fix1)覆盖 5 P0 与 7 P1。[第二轮代码修复](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-fix2)补齐局部遮挡、跨块与跨机位梯度对拍、标定证据、异常回滚及八卡资源预检入口。原 59 项全部保留。[第三轮代码修复](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-fix3)补齐独立标注覆盖层、H100 接口、B 表证据和跨卡恢复。[第四轮代码修复](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-fix4)覆盖原生光栅截断、标注裁切、B 表和 Q25 复算、跨卡审批及断点读回。CPU/Gloo 78 项、本机 3090 原生 CUDA 10 项通过。先独立复审，补齐固定训练窗真实标注，再核实 H100 同权对拍、逐点光栅、物理扰动和八卡资源峰值，未标定、未训练。
- **A4 判断顺序**。对 E8 核验原始权重、EMA、独立重载后的冻结参数和 S1/S2 特征，同时确认后段有更新。人脸几何对照 A2 60K，联查共同覆盖 MAE、前方可见贡献、覆盖和含空洞坏点率。真实域对照 E8 50K，分别看 S3/DPT 漂移、几何和原生及交换颜色后的画质。A3、A4 与 E6-5-2 各自独立。

### E6-5 双前向路线（E6-5-5 短测）

| 顺序 | 权重来源与操作 | 进度与判断 |
|---|---|---|
| **E6-5-1** | E8 / A1 / A2 三组同源回放和三组交叉换色 | H100 216 组检查通过。A1 换 E8 颜色留出下降 0.1016 / 0.3335 dB，海思全量待补 |
| **E6-5-2** | 从 A1 60K 起，颜色侧训练独立 DPT 末层 3×3 卷积和 SH 颜色行 | ✅ 200 步、12K、重载和 36 场景已完成，同进程冻结 72/72 通过。选 8K，较 B4 8K 留出 +0.0030 / +0.0018 dB，未达门槛。同进程复评、组件消融与海思 34 例已完成，self704 +0.0109 / heldout82 −0.0001 dB |
| **[E6-5-3](E6_5_3_REFINENET1.md)** | A1 起，C 训练 refinenet1、末卷积和 SH 行 | ✅ 选中 10K，较 E6-5-2 8K 的 DL3DV 留出 +0.0153 dB、海思留出 −0.0079 dB |
| E6-5-4 | A1 起，C 训练完整 DPT 和 SH 行 | ⬜ 条件对照。对 E6-5-3，检验其余多尺度解码 |
| E6-5-5 | A1 起，C 训练完整 DPT、SH 行和 S3 最后两层（6、7） | 🟨 [200 步短测准备](E6_5_5_DPT_S3.md)。与 E6-5-4 对照才能单独判断 Transformer 末两层的贡献 |
| E6-5-6 | A1 起，C 训练完整 DPT、SH 行和 S3 全八层（0–7） | ⬜ 条件预留。对 E6-5-5，检验更早的 S3 表示 |

E6-5-1 是诊断，不产生续训权重。E6-5-2 的复核与海思补测已完成，见总方案 §4.5–4.6。E6-5-3 至 E6-5-6 均独立从 A1 启动，固定 G 的全部几何和不透明度，只合并 C 的颜色。本轮 E6-5-5 仅做 200 步短测和独立诊断，后续相对 E6-5-3 的变化记为组合收益。详见 [E6-5 总方案](E6_5_DUAL_FORWARD.md) 和 [E6-5-3 实施清单与后续路线](E6_5_3_REFINENET1.md)。

### E6-2 各分支的对照关系

| 分支 | 想回答的问题 | 本轮如何使用 |
|---|---|---|
| A1 与 A2 | 放弃颜色监督，能否提高留出视角几何精度？ | 对照 E8 起点，看深度误差、漂浮点和覆盖率 |
| A3 | 在原单前向模型上换六源数据能否兼顾画质和几何？ | 与 A1 同配方，按身份隔离 UE，首轮不改匹配损失 |
| [A4](E6_2_A4_FACE_GEOMETRY.md) | 固定 S1/S2 后，五源深度训练能否减少脸部漂浮点并保留真实域能力？ | 先验冻结，再对 A2 评几何，对 E8 评真实域。只跑一组正式训练 |
| [A5](E6_2_A5_DATA_DRIVEN_REFINEMENT.md) | A2 的墙地平整收益能否保留，同时用六源联合训练修回人物透明、漏覆盖和颜色？ | 从 A2 暖启但重置训练状态，首轮一条联合精修，不占 B 编号；不预设严格几何保持 |
| [A6](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md) | 同一条训练能否恢复人物细节、减少轻微漏光，同时保留 A5 墙地几何和新视角能力？ | A5 选定 EMA 作直接对照，E8 作外观参照。先检查墙地几何与 HS/DL/ScanNet++ 独立留出，再按海思 34 例输入画质、人物盲评和覆盖选档 |
| [A7](E6_2_A7_PROGRESSIVE_SH.md) | 先重学视角无关颜色、再解锁一阶方向项，能否保住几何并改善实拍细节？ | A2 核清色几何，B2/B3 作历史对照。以 A5 与最佳 SH0 核 HS、DL、海思 self 和 8+2，复核 case25 镜框与手。与 E8、B006 同窗评测。见[切换与采用](E6_2_A7_PROGRESSIVE_SH.md#a7-sh1-gate) |
| [A8](E6_2_A8_SURFACE_CONTRIBUTION.md) | 保住 A5 墙地几何的同时，能否减少跨视角重影和错误遮挡？ | 对 A5 核原几何和留出底线，对 A6 同步数核输入及覆盖收益。依据[逐例与裁图复算](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-evidence)，分别验收几何误差、表面与来源贡献、主边及邻域、转动盲评。另按 [PLY 分解](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-ply)核径向与方向位移，分开检查 SH0 和 SH1 的留出与闪烁。[新增诊断](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-evidence3)核对逐点贡献 TV、离面距离长尾和前后抵消，另按[高覆盖交叉表与斜面反例](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-evidence4)对照原 ED、同层中心距离和修正 ED。保留全贡献原始评测。Wild 原 30 与新增 430 例分报。A7 只作独立模型参照。[第四轮代码修复及未验项](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-fix4) · [验收](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-gates) |
| B1 | 允许共享特征更新能否追回画质，几何会变化多少？ | 对照 A1、B4、E8 同窗口评测，V1 不保证冻结 |
| B2 | 只截断渲染到位置的直接梯度，能否在恢复颜色时保住几何？ | 取 4K、60K 与 A2 对照，检查几何是否退化 |
| B3 | 在 A2 几何固定时能恢复多少颜色？ | DL3DV 留出 +2.76 dB，仍落后 E8 7.44 dB，Hypersim 覆盖率仍为 0.808 |
| **B4** | 换成 A1 起点能否保住几何并追平 E8？ | 几何不变，DL3DV 留出仅比 A1 高 0.0048 dB，比 E8 低 0.6812 dB |
| [B5](E6_2_B5_COLOR_ONLY_FIXED_ARCH.md) | 不增加参数，改变损失和视角监督能否追回画质？ | B5a 与 B4 比纯 MSE 的效果，B5b 与 B5a 比固定 5+5 监督的效果。均未跑 |

见 [B3 结果](E6_2_B3_COLOR_ONLY.md)、[B4 配对结果与后续建议](E6_2_B4_COLOR_ONLY_FROM_A1.md) 和 [实验索引](EXPERIMENTS.md)。下文保留早期设计与修订历史，旧版排期及含 UE 配比不适用于本轮 B1 至 B4。

## 原方案与历次修订

> 2026-12-28 更新。下文保留历史配方。A3 首轮改为六源联合训练，不默认启用 Chamfer。A4 的数据、损失、选档与评测以 [专项方案](E6_2_A4_FACE_GEOMETRY.md) 为准。A5 单独验证 A2 暖启、六源、覆盖与双向 Chamfer 的组合，以 [A5 专项方案](E6_2_A5_DATA_DRIVEN_REFINEMENT.md) 为准。旧文中的 A40K 表示 A 段第 40K 步，与新增编号 A4 无关。

> 编号：**E6-1** = 已跑的混合臂（DL3DV + Hypersim 各半，`E6_1_DEPTH_SUPERVISION.md`）；
> **E6-2** = 本文。承接 E6-1 的结论：几何改善真实（target 深度 −33%、DL3DV 一致性 −32%），但海思 34 例
> 自一致 PSNR −1.01 dB，归因以数据域偏移为主（E6-1 §7）。E6-2 的目标是**把掉点压回基线附近，同时保住几何收益**。
> **2026-12-28 复核**：r0 的 A1、A2、B2 各完成 60K。实跑为 E8-1-A1 50K 起、768²/p8/gpp16，
> A1 和 A2 平行，B2 从 A2 的 60K EMA 起。B2 使用两源清单（DL3DV 92% / Hypersim 8%，无 UE），
> §4 含 UE 的三源配方尚未验证。下文保留各版设计与历史记录，实跑数据和建议见 [实验记录](EXPERIMENTS.md) 2026-12-28 条目。
> **判读更正**：下文「RGB 不动几何」仅指 V1 截断 RGB 经渲染位置的直接梯度。共享主干仍会更新，
> 后续预测的 xyz 可以变化。「深度样本占比」按样本统计，不能直接当作 8 卡全局步数占比。
> **2026-12-22 晚 v2**：峰哥提议加入开源多视角数据集，参考同事配比（DL3DV 36 / MVHumanNet++ 20 /
> G-Objaverse 18 / WildRGB-D 12 / Hypersim 8 / BlendedMVS 6）混训。动机见 E6 主文档 §7.1：E6 几何仍在
> 米级，未达渲染所需厘米级，需要更多带真实深度的多视角数据。
> **2026-12-22 深夜 v3（当前方案）**：峰哥决定不做「混训 vs 分步」对照（没有时间跑两次），**直接分两段**：
> A 段 60K 用深度密集配比学几何（深度样本 80%，按深度质量加权），B 段 60K 用产品域配比学外观并带 30% 深度样本（UE 15% + 锚 15%）。§1.1 / §1.3 为 v3 配方与阶段，
> §1.5 记录训练方式的取舍与风险，§1.0 保留 v1 记录。
> **2026-12-22 深夜（v3 补）**：原 E6-3（3D 最近邻 Chamfer 匹配）不再单独做消融臂——由 5K 冒烟判定，
> 有利则直接并入本方案两段（§1.6 判据，附录 A 实现要点）。原 `…_DEPTH_SUPERVISION_3_CHAMFER.md` 已删除、
> 内容整合至此。
> **2026-12-25 编号变更（峰哥定）**：原 E6-3 的编号**取消**——它未落入 E6-2-A2（r0 的 A1/A2 都是 pixel L1），
> **并入 E6-2-A3 备选**（2026-12-28 确定首轮关闭）。原 E6-4（深度梯度正则）顺位改号 **E6-3**。
> **2026-12-25（B 段定稿，峰哥定）**：① 深度监督是**像素级**的（每个输入像素一个高斯、逐像素对位 L1，§1.3 口径块）；
> ② B 段拆成 **E6-2-B1**（从 A1 起）/ **E6-2-B2**（从 A2 起），不再合并写「B 段」；③ **B1 / B2 都启用 V1**：
> 渲染侧对 xyz detach，RGB loss 不许动几何（§1.6）；④ **B2 颜色列零初始化**，避免 RGB 在 B 段起点带高 bias（§1.3 / §1.5）。

## 0. 一页看懂：E6 → E6-1 → E6-2（2026-12-23 加，详细依据见后文各节）

```
E6（机制提案）      深度只在训练期作为 loss 作用在 dist 上，推理零改动
   │
   ▼
E6-1（已跑，结论）   单段 120K 混训；深度源只有 Hypersim；几何变好、渲染不涨、真实域掉点
   │
   ▼
E6-2（本方案）       改三件事：怎么训（分两段）、用什么数据（五个深度源，A 段按深度质量加权）、在哪跑（蓝区 H100）
```

| | **E6**（机制提案） | **E6-1**（已跑） | **E6-2**（本方案，v3） |
|---|---|---|---|
 | **定位** | 回答「GT 深度监督能否在 E3 backbone 上修几何」 | E6 机制的第一次完整验证 | 回答「怎样把深度监督做成**不掉点**的产品配方」 |
| **模型 / loss** | 448²/p8/gpp64，E3 C80K 暖启；输入视角 `dist` 的 L1（÷max_dist），w 按梯度范数标定 = 1000；推理零改动 | 同 E6；深度 GT 只对输入视角，单侧腐蚀 1 px | **主体不变**（模型、loss、w=1000、腐蚀均沿用）。**深度是像素级的**：每个输入像素一个高斯，监督其沿射线的 `dist`（§1.3 口径块）。**V1（渲染侧 xyz detach）为 B 段默认，B1 / B2 都开**（2026-12-25 定，§1.6）；A 段不开。Chamfer 匹配仍由 5K 冒烟决定是否并入 A3（§1.6）。**r0 实况（2026-12-25）：Chamfer 未实现；V1 属 B 段已于 12-25 实现（§1.6），A1 / A2 都是 pixel L1 + 单侧腐蚀 1 px、A 段不开 V1** |
 | **数据** | Hypersim（合成，米制 GT） | E6-pure：纯 Hypersim；e6mix2：DL3DV 50 + Hypersim 50 | A 段（按深度质量加权）：Hypersim 25 / UE 20 / G-Objaverse 15 / BlendedMVS 10 / WildRGB-D 10 / DL3DV 20；B 段（按产品域加权）：DL3DV 70 / UE 15 / 深度锚 15（Hypersim + WildRGB-D 各 7.5） |
| **训练方式** | 单段 120K，lr 1e-5 | 单段 120K，lr 1e-5，C80K 暖启 | **分两段**：A 段 60K 学几何（1e-5，深度样本 80%，按深度质量加权）→ B 段 60K 学外观（5e-6，深度样本 30%，DL3DV 70%）。B 段分 **B1**（从 A1 起）/ **B2**（从 A2 起，颜色列零初始化）；**两者都开 V1：RGB 不许动几何** |
 | **深度源 / 深度样本占比** | 单一合成源 | 单一合成源；50% | 五个源（Hypersim / UE / G-Objaverse / BlendedMVS / WildRGB-D）；A 80%、B 30% |
 | **机器** | — | 黄区 B200（4 卡） | 蓝区 H100（8 卡，`canada_h100/70–73` 号） |
 | **结果** | — | 几何改善真实：target 深度 −33%、DL3DV 一致性 −32%、floater 33→23%。**渲染无收益**：海思 34 例 −1.01 dB、Hypersim 域内 +0.09、外推 ±0 | 待跑 |
 | **为什么没涨（E6 §7.1）** | — | 几何仍在米级（输入 MAE 0.62 m），未达渲染所需厘米级；自一致 PSNR 对深度失明；掉点来自合成域 | — |
 | **E6-2 针对什么** | — | — | ① 掉点 → 最终分布落在产品域（B 段 DL3DV 70%，Hypersim 7.5%）；② 深度曝光不足 → 多源加曝光（A 48K + B 18K，高于 E6-1 的 60K）；③ 几何精度 → A 段按深度质量加权、Chamfer 可选、边缘处理按源审计。⚠️ B 段 UE 15% 的域代价未测 |
 | **通过条件** | — | — | 海思 34 例 ≥ B003 − 0.3 dB；几何收益相对 B003 保留 ≥ 一半；两道闸门（A 段 A20/40/60K 趋势、B 段 71 号直方图不回塌） |

一句话：**E6 证明了「深度监督能修几何」，E6-1 证明了「修了几何也不涨 PSNR，还掉点」，E6-2 要证明「换训练方式和数据后，几何收益能保住、掉点能压回基线」。**

## 1. 改什么（v3：分两段 + 多数据集；相对 E6-1 只改清单、分段与数据转换，不改模型与 loss）

### 1.0 v1 配方记录（2026-12-22 下午，已被取代）

> ⚠️ 本表是 v1 的历史记录，其中 UE「RGB-only」已不成立——UE 深度 2026-12-23 更正为 24-bit 米制可用（§2），
> v1 / v2 的配比与「UE 不参与深度 loss」结论均被 v3 取代。当前配方以 §1.1 为准。

| 项 | E6-1 | E6-2 | 依据 |
|---|---|---|---|
| DL3DV（真实，无深度） | 50% 样本 | 50% | 保持真实域主体 |
| Hypersim（合成，有米制 GT） | 50% | 25% | 域偏移随占比近似线性（纯 100% 掉 2.6 dB，50% 掉 1.0 dB）→ 25% 预期掉 ≈0.5 dB |
| UE 人像（`ue_20261208_91` + `ue_20261214_417`，真实感渲染） | 0 | 25%（RGB-only） | 产品目标域是人像 |

v2（混训）曾把 Hypersim 降到 8%、加入 WildRGB-D 12% / BlendedMVS 6%；v3 改为分两段（§1.1）：
A 段深度密集（深度样本 80%）、B 段产品域并带 30% 深度样本（UE 15% + 锚 15%）。

### 1.1 v3 配方：分两段——A 段几何、B 段产品域外观

同事配比（峰哥转述，2026-12-22）是 6 个数据集的**场景抽样权重**：DL3DV 36% / MVHumanNet++ 20% /
G-Objaverse 18% / WildRGB-D 12% / Hypersim 8% / BlendedMVS 6%。E6-2 是从 E3 C80K 暖启的续训
（batch 8，共 120K 步 ≈ 96 万样本），产品榜是海思 34 例（室内/人像真实拍摄）。偏离同事配比的原则：
**拿不到的数据集，其份额由产品域最近的已到位数据集暂代，到位后接替**；**深度密集的数据集放 A 段，
产品域数据集放 B 段**。

**配比原则（2026-12-23 峰哥定）**：A 段学几何，按**深度质量**加权——标签越精确份额越高，域代价由 B 段洗掉；
B 段学外观，按**产品域**加权——DL3DV 为主，深度锚保几何，合成源压到最低。各源深度质量按 §1.2 / §1.4 核实结果分档：
★★★ = 精确 GT（无噪）；★★ = 场景内自洽但受重建 / 尺度限制；★ = 真实传感器，噪声未审计。

| 数据集 | 场景类型 | 深度质量 | 同事配比 | **A 段**（几何，60K） | **B 段**（外观，60K） | 备注 |
|---|---|---|---|---|---|---|
| Hypersim | 合成：室内 V-Ray 渲染 | ★★★ 精确米制 GT；d_n 中位 1.5 | 8% | **25%** | **7.5%**（锚） | B 段域代价 ≈ −0.15～−0.20 dB（剂量关系已测） |
| UE 人像 | **合成**：真实感渲染人像（本方案用它补人像份额） | ★★★ 渲染 24-bit mm z 深度，1 mm 分辨率（§2）；d_n 待 82 号 | **0**（同事无此数据） | **20%** | **15%** | A 段不怕合成；**B 段域代价未测**（UE 增训从未跑过），是 B 段最大未知量 |
| G-Objaverse Human-Shape | 合成：静态人形资产，40 视角完整环绕（10,324 物体） | ★★★ 渲染 z 深度，规范化单位跨物体一致（§1.4 ⑧）；⚠️ d_n≈0.45 低斜率区 | 18% | **15%** | 0 | 精度高但工作点差，低于同事的 18% |
| BlendedMVS | 真实场景多视角 MVS（CC BY 4.0） | ★★ 由 MVS 网格渲染，场景内自洽、非米制（§1.4 ⑦） | 6% | **10%** | 0 | 需 random-view 采样补丁（§1.4 ⑤）；未实现时 0%，并入 DL3DV |
| WildRGB-D | 真实：物体级 iPhone RGB-D，360° 环绕 | ★ LiDAR 米制，1–2 cm 噪声、256×192、边缘混合，旧设计时未审计（§1.4 ④）；d_n 0.5–2 | 12% | **10%** | **7.5%**（锚） | 本表保留原 A/B 设定。A6 三类 5%，见 §1.2 |
| DL3DV | 真实：室内 / 人像视频，**产品主域**（17 号 / 海思 34 例同族） | 无 | 36% | **20%** | **70%** | A 段防遗忘下限；B 段主体 |
| ScanNet++ | 真实室内，iPhone LiDAR | 已转换（§1.2） | **0**（同事配比无此项） | 0（旧配方） | 0 | A6 计划 10%，从 Hypersim、Wild 各调入 5 个百分点 |
| MVHumanNet++ | 人体多视角视频 | 无 | 20% | 0（不在 H100） | 0 | 到位后与 UE 分摊 B 段 15% |
| **合计** | | | | **100%**（深度样本 80%） | **100%**（深度样本 30%） | |

- **深度样本占比**：A 段 **80%**（Hypersim 25 + UE 20 + G-Objaverse 15 + BlendedMVS 10 + WildRGB-D 10；WildRGB-D 未到位时 70%），
  B 段 **30%**（UE 15 + 锚 15）。A 段的 60% 合成样本（Hypersim + UE + G-Objaverse）不产生域代价——最终分布由 B 段决定。
- **B 段的域代价构成**：Hypersim 7.5% 按 E6-1 剂量关系外推 ≈ −0.15～−0.20 dB【已测斜率】；**UE 15% 的域代价未测**
  （UE 增训 F2 臂从未跑过）——UE 是真实感渲染，不是真实拍摄，此前写的「UE 无域代价」是过度断言，已更正。若 B-120K 的
  PSNR 未过线，首先排查 UE 份额。⚠️ 不要把 UE 与 Hypersim 简单相加套剂量关系：两者外观统计不同，UE 大概率温和得多，但无数据。
- **WildRGB-D 缺位时的 B 段处置**（2026-12-23，开训前它大概率不在）：锚只剩 Hypersim 7.5%，深度样本从 30% 降到
  22.5%，按 §1.8 表 D 的口径相对强度从 E6-1 的 60% 掉到 ≈49%。处置：**Hypersim 保持 7.5%（不补合成域），B 段
  `DEPTH_W` 1000→1500**，相对强度回到 ≈73%，域代价预算不变；闸门 1 结束时按 A 段几何决定是否用到 2000。
  三源归一化后的实际配比是 DL3DV 75.7 / UE 16.2 / Hypersim 8.1（70/15/7.5 加起来只有 92.5，报告写归一化值）。
- **WildRGB-D 为何只给 10%**：它是唯一真实传感器深度，但噪声未审计（§1.4 ④），在审计通过前按「深度质量加权」原则压到最低档；
  审计通过后 A 段回 15–20%，从 Hypersim / UE 借份额。
- **深度曝光步数**：A 段 60K × 80% ≈ 48K 步深度样本，B 段 60K × 30% ≈ 18K，合计 ≈ 66K，**高于 E6-1 的 120K × 50% = 60K**。
  A 段 48K 已超过 E6-pure 唯一的已知收敛点 40K；但 E6-pure 只有 D40K / D80K / D120K 三个评测点，40K 之前没有曲线，
  「收敛快」仍是预期不是实测，够不够由 §5 闸门 1 的**趋势判据**判定（A20/40/60K 三点），不引用 D40K。
- **分源曝光**（步）：Hypersim 19.5K（A 15K + B 4.5K）、UE 21K（A 12K + B 9K）、G-Objaverse 9K、BlendedMVS 6K、
  WildRGB-D 10.5K（A 6K + B 4.5K）。
- BlendedMVS 的无序视角采样补丁已写（§1.4 ⑤，`2xplat_exp448_random_view.patch`，60/70 号已接入），本轮可用；
  若 70 号门上报标记缺失，A 段临时按 0% 跑，其 10% 并入 DL3DV。
- **分轮编号（2026-12-23 峰哥定）**：四源先行版（DL3DV / Hypersim / BlendedMVS / G-Objaverse，UE 与 WildRGB-D 未到位）
  为 **r0**，臂编号 **E6-2-A1**（现方案）/ **E6-2-A2**（depth-only 对照），归一化配比 Hypersim 35.7 / G-Objaverse 21.4 /
  BlendedMVS 14.3 / DL3DV 28.6，深度样本 71%，用 `E6_2_BASE=…/stage1_e6_2_r0` 隔离；六源完整配比版为 **E6-2-A3**
  （`E6_2_STAGE=A3`，设置同 A，OUT_DIR `formal_A3_*`；原 E6-3 的 Chamfer 已归入 A3 备选，首轮关闭），数据齐后跑。r0 的定位是管线验证 + 闸门 1 几何信号 +
  A1/A2 对照，B 段无 UE、不作产品判据。
  **r0 实际规格（2026-12-23 峰哥定）**：先跑 **A2（depth-only）**，起点改为 **E8-1-A1**（768²/p8/gpp16，
  `stage1_768b_p8g16_step_0050000.pt`，50K 步）续训 60K；配置用 `exp768_p8_gpp16_e6_2_depth.yaml`（E8 配置 + 深度三键）；
  DL3DV 用 `dl3dv_2k_fs_768`。由此 12d 改为 **stride 感知**（gpp16 下 GT 按 2×2 cell 中心降采样，gpp64 行为不变）；
  bias 按起点谱系定稿：**scale_bias −6.9 / opacity_bias −2.0**（E8-1-A1 为 12-19 黄区起训，偏离 E8 §1.1 设计但谱系
  永久绑定，E8 §12：不得在已有 ckpt 上改回 +4 续训；配置与 71/72 号断言均已按此设置）。768² 下有效 batch 仍为 8×1。

  **r0 配置表**（开训口径，以本表为准；脚本入口见 `canada_h100/README.md` §6.9）：

  | 项 | r0 设定 | 备注 |
  |---|---|---|
  | 臂 | **E6-2-A2**（depth-only 对照臂：`HISI_B200_DEPTH_ONLY=1`，RGB / perceptual / opacity 正则不进总损失，只训 depth） | A1（RGB+depth）另行排期；A3 = 六源版 |
  | 深度匹配方式 | **pixel L1 + 单侧腐蚀 1 px**（`depth_erode_px: 1`） | Chamfer 未实现、未启用（§1.6 实况）；A1 / A2 此项相同。V1 是 B 段项（B1 / B2 都开），A 段不用 |
  | 起点 ckpt | E8-1-A1 `stage1_768b_p8g16_step_0050000.pt`（50K 步；本机 `D:\dataset\测试数据\前馈重建训练结果\E8-1-A1-ABLATION_768_P8_GPP16\`，峰哥传 H100） | 只载权重（`reset_training_state: true`），步数从 0；变量名沿用 `E6_2_E3_CKPT` |
  | 结构 / 分辨率 | 768² / patch 8 / **gpp16**（stride 2，一个高斯管 2×2 像素）/ 10 输入 + 10 target | 与 E6 全系（448²/gpp64）不同；12d 已 stride 感知 |
  | `scale_bias` / `opacity_bias` | **−6.9 / −2.0** | 起点 E8-1-A1 的训练谱系（12-19 黄区起训），永久绑定，不得改回 +4 / −5.5137 |
  | 配置文件 | `configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml` | E8 yaml + 深度三键（`depth_mode: on` / `depth_erode_px: 1` / `depth_loss_weight`），bias 已按上行定稿 |
  | 清单 / 配比 | 四源 r0：Hypersim 25 / G-Objaverse 15 / BlendedMVS 10 / DL3DV 20 → 归一化 35.7 / 21.4 / 14.3 / 28.6；DL3DV 用 `dl3dv_2k_fs_768`（已转完） | 92 号 `--part` 生成；深度样本 71%；BlendedMVS 需 random-view 补丁（已写） |
  | lr / 步数 | 1e-5，warmup 2000，cosine horizon = stop = **60K** | 与 A 段同款曲线 |
  | `DEPTH_W` | 1000（71 号冒烟在 768² 下重印梯度比后确认） | 不重标（§1.8） |
  | 有效 batch | 8 卡 × 1 = 8 | 同 E3 口径 |
  | 机器 / 目录 | 蓝区 H100 8 卡；`E6_2_BASE=/data/sata/00950754/stage1_e6_2_r0`，OUT_DIR `formal_A2_8gpu_b1` | 整轮隔离，六源版用默认目录 |
  | 入口 | 70 号门 → 71 号冒烟 `E6_2_STAGE=A2` → 72 号 `A2` → 73 号监控 `E6_2_RES=768`；bias 断言 `E6_2_EXPECT_OPACITY_BIAS=-2.0 E6_2_EXPECT_SCALE_BIAS=-6.9` | 环境变量清单见 README §6.9 |

  **r0 开训前实测（2026-12-23，H100 登录节点直跑，来源：AI 经 SSH 执行并读日志）**：

  | 项 | 结果 |
  |---|---|
  | 60 号补丁 / VGG / env | ✅ 9 个补丁在位（random-view 新打），env import 全过 |
  | 75 号自检 | ✅ 12d 自检在 stride 2 下全过（整合用例 + 端到端；为此修了两处自检盲区：强制 gpp64、③ 用例按 stride 1 喂深度）；A2 护栏按预期拒绝 `depth_mode=off` |
  | 起点 ckpt 基线（E8-1-A1 50K，DL3DV test 4 场景） | α<0.1 的高斯占 94–97%（−2.0 谱系 + E3 血统的预期），depth_z 中位 ≈1.1 场景单位；作为 A2 的 step-0 参照（`selfcheck/init_diag.json`） |
  | 71 号 A2 冒烟（DL3DV 768 + Hypersim 0.7/0.3，200 步，8 卡） | ✅ status=ok，0.55 s/step，峰值显存 36.7 GB/卡，无 OOM/NaN；有深度样本的步 `depth_valid_frac` 0.90–0.99（Hypersim），`depth_delta1` 起步 ≈0.8；**深度/RGB 梯度比 `ratio=1.6e-4`（w=1 口径），与 448² 的 1e-4～4e-4 同量级 → `DEPTH_W=1000` 在 768/gpp16 下不需重标**；60K 外推 ≈9.2 h |
  | 数据 | BlendedMVS 200 个 json 已用 117 号补键（旧键 `scene` → `scene_name` + `frame_window_mode`）；Hypersim 蓝区 758 轨迹就位，但 `lists/all.txt` 路径拼错，清单须用 `part*/lists/train.txt`；G-Objaverse 转换中，76 号开训脚本会在开训前再补一次键 |

  **r0 正式开训核对（2026-12-24 06:26，迪拜 H100 `hq_h100`，Slurm 作业 `134239455`；来源：AI 经 SSH 读进程环境 / 运行 yaml / 训练日志，机器与路径见 `dubai_h100/README.md`）**：

  | 项 | 核对结果 |
  |---|---|
  | 臂 | ✅ **E6-2-A2 depth-only**：进程环境 `HISI_B200_DEPTH_ONLY=1`、`HISI_B200_ENTRY=depth`；yaml `class_name = DepthSupervisedTwoExpert`、`depth_mode: on`、`depth_loss_weight: 1000`；训练日志每个 rank 打印「depth-only 模式：RGB / perceptual / opacity 正则不进总损失」。yaml 里 `l2_loss_weight 1.0 / perceptual 0.2` 仍在，但由 12d 在运行时剔出总损失（日志 `rgb_excluded` 只作记录） |
  | 结构 / bias / 起点 | ✅ 768² / p8 / gpp16；`scale_bias −6.9 / opacity_bias −2.0`（E8-1-A1 谱系）；起点 `e8_1_a1_50k/stage1_768b_p8g16_step_0050000.pt`，`reset_training_state: true`、`resume_ckpt: ""`（只取权重，步数从 0） |
  | 配方 | ✅ lr 1e-5 / warmup 2000 / horizon = stop = 60K / ckpt 每 2000 / 8 卡 × batch 1 |
  | 清单 | ✅ `train_mix_e6_2A.txt` 50,476 行：DL3DV 768 14,421（28.6%）/ Hypersim 18,028（35.7%）/ G-Objaverse 10,816（21.4%）/ BlendedMVS 7,211（14.3%），与 r0 归一化配比一致；2Xplat_e8 仓 9 个补丁标记齐全（含 random-view） |
  | 运行 | 05:05 开训，06:26 至 step 5,680；iter 中位 **0.46 s**（60K 外推 ≈ 7.7 h）；OOM 0 / NaN 0 / Traceback 0；已存 `ckpt_0000000000004000.pt`；日志行中有深度样本占 74.5%（预期 ≈71%）；`depth_mae_m` 自起步 ≈1.6 m 降至 0.08–0.46 m（逐样本波动大，趋势以 73 号 / 23 号为准） |
  | 监控 | tensorboard 已在新机起（`stage1_e6_2_r0/logs/tensorboard_6006.log`，端口 6006，经跳板转发）；闸门 1：73 号 `E6_2_STAGE=A2 E6_2_RES=768 E6_2_CKPTS=20000,40000,60000` |
  | **A1 对照臂状态（2026-12-25 更新）**：冒烟 134241030 于 02:51 通过（0.86 s/step，36.6 GB/卡），正式 134241039 随即提交但**再次从队列消失，未开训**（无 formal_A1_8gpu_b1）；此前两次冒烟同样消失，待管理员。原记录（2026-12-24 06:59） | 峰哥决定同时跑 A1（全部 loss 正常；与 A2 同清单 `train_mix_e6_2A.txt`、同起点、同 lr / `DEPTH_W` / 60K，唯一变量 RGB 开关）。冒烟作业 `134239495`（`e6_2_A1_smoke`，PD 等 8 卡），ok 后由 `dubai_h100/13_e6_2_a1_launch.sh` 自动提正式（`e6_2_A1_formal` → `formal_A1_8gpu_b1`，`depth_only=0`）。两臂以作业名后缀、输出目录、`run_status` 的 `stage/depth_only` 区分，作业号记 `stage1_e6_2_r0/logs/runs_index.txt`。A1 的 04 号冒烟同时是 768² 下带 perceptual（VGG19）的首次显存实测。判读按 §1.5 对照臂设计：A-60K 比几何（Hypersim target 深度 MAE、留出深度 MAE）与 DL3DV 一致性（91 号），A2 的可证伪预测见该节 |
  | **A2 收尾 / A1 重提**（2026-12-25 01:27） | A2 正式跑完：`rc=0 finished=1`，30 档 ckpt，`ckpt_0000000000060000.pt`，OOM 0 / NaN 0。A1 冒烟此前三次在排队中消失（134239493 / 495 / 502，均无 out、无 sacct，原因待管理员答复）；A2 结束后重提 **冒烟 `134241002`**（`e6_2_A1_smoke`），PD(Resources)——集群 9 个节点 8/8 GPU 均被占，需等空节点；13 号守候进程在，冒烟 ok 后自动提正式 |
  | **B2 开训前核对**（2026-12-26，共享目录迁移后；来源：AI 经 SSH 核对 `/share_data` 产物与 12d / 04 / 05 源码） | **根因回顾**：12-25 作业 FAILED 是 `/data`、`/data/sata` 为 h100a011 本地盘所致（管理员确认），已整体迁到 `/share_data/hq-gsced-sc/hq_gsced_sc_qm54ret4`，清单与各源 json 内的绝对路径均已改写为共享路径（抽查 DL3DV 768 / Hypersim / G-Objaverse / BlendedMVS 全部命中），A1 正式已在非登录节点 h100a008 运行——迁移生效。**B2 代码审查（12d V1 + 颜色零初始化、04 / 05 的 B 分支）未发现会跑错的 bug**；两处补强：① 05 号加 `--requeue` / `--open-mode=append`，`SLURM_RESTART_COUNT>0` 时自动 `E6_2_RESUME=1`（迪拜保护期仅 30 min，被抢占不再丢整轮）；② 颜色零初始化只在首次启动做——`train.py` 先 `load_ckpt` 再 `auto_resume_job`，续跑时权重会被 ckpt 覆盖，但按 RESUME 关掉零初始化更保险。**B 段清单** `lists/train_mix_e6_2B.txt`：DL3DV 768 92% + Hypersim 8%（r0 无 UE / WildRGB-D；11,240 行）；`DEPTH_W=1500`（§1.1 WildRGB-D 缺位补偿）。入口 `dubai_h100/16_e6_2_b2_launch.sh`：冒烟 `e6_2_B2_smoke`（V1 + 零初始化，768² 带 perceptual 的显存实测）→ ok → 正式 `e6_2_B2_formal` → `formal_B_A2_8gpu_b1`，lr 5e-6 / warmup 1000 / 60K |
  | **B2 开训实况 + 共享目录路径补修**（2026-12-26 18:46，来源：AI 经 SSH 执行并核对日志） | **迁移漏项（本次补修）**：① `datasets/hypersim_raw/views/part*/<scene>` 457 个软链接在共享副本里仍指向 h100a011 本地盘 `/data/sata/...`（上次改的是登录节点本地副本），已全部改指 `$SHARE_ROOT/datasets/hypersim_raw/scenes/<scene>`，0 失效；② 转换产物 json 内的绝对路径仍是旧盘：G-Objaverse 10,347 / BlendedMVS 205 / Hypersim 765 / DL3DV-768 3,139 个文件，用 `dubai_h100/09_fix_migrated_paths.py --map` 改写为共享路径（备份在 `$SHARE_ROOT/_path_fix_backup_share/fix2_* / fix3_*`），A 清单 50,476 行同步改写，B 清单原本就是共享路径；③ 清单随机抽 60 行/份：json 无旧路径、首帧图像可读；G-Objaverse / BlendedMVS / Hypersim_fs / DL3DV-768 下无指向 `/data` 的软链接。登录节点仍能读到 `/data/sata` 旧副本，**在登录节点抽查会误判通过**，以后一律核对共享路径。**B2 冒烟 134242529 通过**（200 步，0.66 s/step，28.2 GB/卡，加载失败 0，V1=OK，颜色列清零 192 行）；**B2 正式 134242531 已运行**：起点 `formal_A2_8gpu_b1/ckpt_formal/ckpt_0000000000060000.pt`，`resume=0` 步数从 1 起，V1 + 颜色零初始化开，lr 5e-6 / warmup 1000 / 60K，`DEPTH_W=1500`，日志 `formal_B_A2_8gpu_b1/formal_20261226_184537.log`（同目录 17:18 的日志是迁移前被取消的那次，Hypersim 样本为 0，作废）。此前的 134242486 / 134242488（17:18）是路径补修前提交的，已取消。**A1 对照臂**经 `13_e6_2_a1_launch.sh` 重新提交：冒烟 134242534 通过（0.83 s/step，36.6 GB/卡，加载失败 0）→ 正式 134242535 排队中（输出 `formal_A1_8gpu_b1`；作业状态以 `logs/a1_launch_status.txt` / `runs_index.txt` 为准）。服务器 `media_code` 曾落后本地（`git pull` 被未提交改动与 scp 副本挡住），已 stash / 挪到 `_path_fix_backup_share/untracked_before_pull_*` 后 pull 到 `35d55f72`；之前一次 B2 冒烟 134242518 因旧版 04 号脚本（往 spool 目录拷 `_env.sh`）FAILED，属旧脚本问题 |
  | **A1 / B2 训完 60K + 本机评测权重**（2026-12-27，来源：AI 经 SSH 读 run_status；下载后本机 sha256 校验） | **B2**（134242531）`rc=0 finished=1 ckpts=30 oom=0 nan=0`，18:46 → 12:00 共 17.3 h（比冒烟估的 12 h 长，原因未查，无重排记录）；**A1**（134242535）`rc=0 finished=1 ckpts=30 oom=0 nan=0`，19:00 → 07:55 共 13.0 h，四源清单在计算节点上 `sample load failed = 0`（路径补修生效）。训练 batch PSNR 按 5K 步分块均值：B2 16.5～17.2 dB、A1 19.0～19.8 dB，两者配比不同**不可直接比**。**本机存档**（`D:\dataset\测试数据\前馈重建训练结果\`，77 号导出仅评测用 pt，各 1462 MB，sha256 与服务器 `eval_export/` 一致）：`E6-2-B2-ABLATION_768_P8_GPP16\ckpt_0000000000060000.pt`；`E6-2-A1-ABLATION_768_P8_GPP16\ckpt_{2,4,6}0000.pt`（闸门 1 的 20/40/60K 三档）。重建输出目录按 `D:\dataset\实验结果\<编号>-ABLATION_768_P8_GPP16-<步数>K-重建ply` 命名。下载经验：经温哥华跳板约 1.4 MB/s，单流 `ssh cat` / scp 几分钟后会卡死，多路并发互相截断同一文件；最终用 64 MB 分块（`tail -c +N | head -c LEN`）逐块校验长度后追加 |
  | **B3 / B4 本机评测权重**（2026-12-28，来源：AI 经 SSH 读 train_*.log，下载后本机 sha256 校验） | B3（`formal_B3_color_20261227_175203`，134243219）与 B4（`formal_B4_color_20261228_022640`）均训完 12K（`B3_DONE step=12000`，几何四项 max_abs 全 0）；训练脚本导出的 ckpt 本身即仅 EMA 的 pt（1533 MB），无需再过 77 号。**本机存档**（`D:\dataset\测试数据\前馈重建训练结果\`）：`E6-2-B3-ABLATION_768_P8_GPP16\ckpt_{4,12}K`（sha256 0d0e3505… / 4a600049…）、`E6-2-B4-ABLATION_768_P8_GPP16\ckpt_{4,12}K`（9cbebb9f… / e8b4c27b…），各附 README.txt 与 SHA256SUMS；取 4K / 12K 两档用于看颜色恢复趋势。下载补充：跳板机（温哥华 VPS）会周期性关闭 SSH 连接（约放行 25 min、拦截 25～30 min），表现为 `tail | head` 分块收到 0 字节；脚本改为 256 MB 分块 + 断点续传 + 每 2 min 探测，不再放弃 |
  | **E6-2-B1 选档评测 + 导出**（2026-12-29 01:29–01:45 UTC，Slurm 134244505，h100a013，1 卡；来源：AI 经 SSH 执行与核对） | **B1 60K 已训完**（134243610，`rc=0 finished=1 ckpts=30 oom=0 nan=0`，A1-60K 起、V1 开、lr 5e-6、warmup 1000、DEPTH_W 1500、B 清单 DL3DV 92% + Hypersim 8%，无颜色清零）。B1 无训练期 `validation.jsonl`、也不满足 91b 的颜色冻结假设，新写 [91c_eval_b1.py](91c_eval_b1.py)（提交 `cb212643`，`d3598f17` 修相对路径）：**选档** = dev 8 场景（DL3DV test 末 8 个，同 91b 窗口）上的 `heldout` PSNR 均值；**配对** = 91b 同一批 24 DL3DV + 12 Hypersim 窗口，2000 次 bootstrap / seed 777（脚本自检：E8_50K / A1_60K / B4_8K 的数值与既有 B3/B4 `paired.json` 逐位一致）。**选档**（dev heldout）：4K **24.0340** / 8K 21.1225 / 12K 18.4100 / 20K 16.7965 / 40K 16.2575 / 60K 16.1614 → **选 4K**（单调下降，与 B2 的 DL3DV 4K→60K 同向）。**配对结果**（DL3DV 留出 / Hypersim 留出，dB）：E8_50K 26.2060 / 18.9751；A1_60K 25.5200 / 19.1980；B4_8K 25.5248 / 19.2043；**B1_4K 24.4105 / 18.9423**；B1_8K 22.2188 / 18.7725；B1_60K 17.1168 / 18.7417。B1_4K − A1_60K：DL3DV −1.11（95% CI [−1.46, −0.79]，0/24 胜），Hypersim −0.26（[−0.42, −0.12]，2/12 胜）；B1_60K − A1_60K DL3DV −8.40。几何：DL3DV `cons_absrel` B1_4K 0.2566 略好于 A1 0.2651（Δ−0.0084，CI [−0.0163, −0.0003]），Hypersim `tgt_floater` 0.1743 低于 A1 0.1919，但 `tgt_mae_m` 1.1134 vs 1.1124 持平、`tgt_cov` 0.9439 vs 0.9471（−0.0032）、`in_mae_m` 0.6751 vs 0.6260 变差；B1_60K 连几何也退化（`cons_n` 2.26M vs 2.48M、`in_mae_m` 0.9225、`tgt_mae_m` 1.3501）。**结论**：B1 未追回画质（最好档 4K 仍低于 A1），4K 之后越训越差；V1 只截断渲染 xyz 的梯度，共享特征 / 不透明度 / 尺度仍随 RGB 变化，B1 不替换任何臂。输出 `e6_2_b1_eval_20261229_012740/{selection,paired,paired_extra}.json`。导出 `$B1/eval_export/B1/`（77 号，仅 EMA）：4K sha256 `9e9b0640…`、60K `dac2491c…` |
  | **B1 / B3-10K / B4-8K / E6-5-2 本机评测权重归档**（2026-12-29，来源：AI 经 SSH 读取与分块下载，本机 sha256 校验） | 统一放到峰哥指定的 `D:\dataset\模型结果\<编号>-<规格>\`：`E6-2-B1-ABLATION_768_P8_GPP16\`（4K 选中档 + 60K，77 号导出 EMA-only，1533038700 B，sha256 `9e9b0640…` / `dac2491c…`）；`E6-2-B3-ABLATION_768_P8_GPP16\` 补 10K 选中档（`8b767625…`，现 4K/10K/12K）；`E6-2-B4-ABLATION_768_P8_GPP16\` 补 8K 选中档（`d66f5230…`，现 4K/8K/12K）；`E6-5-2-DUAL_FORWARD_768_P8_GPP16\`（4K/8K/12K，38.5 MB EMA 增量 bundle，选中 8K `3e390d7c…`，需叠在 A1-60K 上）。各目录附 README.txt 与 SHA256SUMS。下载经验补：① 白天跳板对每条 SSH 连接限速约 0.15 MB/s，5 路并行可线性叠加（合计 ~0.75 MB/s），但会周期性断连（约每 30 min 拦一次，之后自动重试可续）；② **B1 的 77 号导出 pt 比 B3/B4 的 1,533,020,799 B 大 17,901 B（1,533,038,700 B）**，按旧大小下载会少最后一截、sha256 报 BAD，必须逐文件 `stat -c %s` 取大小（本次已补尾并校验通过） |
  | **A5 中途权重下载（20K / 30K）**（2026-12-29 06:22 UTC 查；14:24–14:57 北京时间下载） | A5 正式训练（134244162）到 35,660 / 60,000 步，`ckpt_formal` 每 2K 一档（2K–34K，4.98 GB 含 optimizer）。77 号导出 EMA-only（1,533,038,700 B）到 `eval_export/A5/`：20K `52cf3d45…`、30K `84486bbc…`、34K `38d3eedb…`（34K 按峰哥指示暂不下，等 40K 出来再取）。已下载并校验 20K / 30K 到 `D:\dataset\模型结果\E6-2-A5-ABLATION_768_P8_GPP16\`（附 README.txt、SHA256SUMS）。三路并行在白天此时段约 0.5–0.9 MB/s/路，单文件约 35 min 下完 |
  | **A5 40K 权重下载**（2026-12-29 08:28 UTC 查训练已到 42,120 步；16:29–16:44 下载） | 77 号导出 `ckpt_formal/ckpt_0000000000040000.pt` → `eval_export/A5/ckpt_0000000000040000.pt`（1,533,038,700 B，sha256 `7d2a5981ea22a69efc6e351afeec4fe42966f444f71c7a7c5ab99c6c04308950`），约 1.5 MB/s 用时 15 min 下完并校验，归档 `D:\dataset\模型结果\E6-2-A5-ABLATION_768_P8_GPP16\`（现 20K / 30K / 40K，README 与 SHA256SUMS 已更新）。34K 不下载；等 60K 收尾再取 60K（自动评测 134244590 会比较 A5-50K/60K） |
  | **A5 60K 收尾权重 + A2 原始完整 ckpt 下载**（2026-12-30 01:19 UTC 查；09:20–10:19 北京时间下载） | **A5 正式训练完成**：作业 134244162，`rc=0`，`step=60000`，20:53 UTC（19:35 UTC 从 54K 重排恢复后跑完）；77 号导出 60K EMA 到 `eval_export/A5/ckpt_0000000000060000.pt`（1,533,038,700 B，sha256 `5a3e3536…`），已下载并归档 `D:\dataset\模型结果\E6-2-A5-ABLATION_768_P8_GPP16\`（现 20K / 30K / 40K / 60K）。**E6-2-A2 原始完整 ckpt**（同事续训用）：`formal_A2_8gpu_b1/ckpt_formal/ckpt_0000000000060000.pt`，4,982,775,759 B，sha256 `05e1152e313c2ebdabf91d0cf4ee0a8f36ca647ad41fd23c64e9c1314d7954c6`（服务器端读取核对：`model`/`ema` 各 229 键 + `optimizer` + `lr_scheduler` + `param_update_step=60000`），切 3 段并行下载后拼接校验通过，放 `D:\dataset\模型结果\E6-2-A2-ABLATION_768_P8_GPP16\original_ckpt_formal\`（避免与上层同名评测 EMA pt 冲突；附 README 说明 cosine 已到 0、续训需重设 lr/horizon） |
  | **A2 step 20K 的 EMA 导出**（2026-12-24 11:08） | `77_export_eval_ckpt.py` 从 `formal_A2_8gpu_b1/ckpt_formal/ckpt_0000000000020000.pt` 导出仅评测用 pt（只留 `ema` + 步数，1.43 GB，无 optimizer，**不能续训**；评测读到的 state_dict 与原 ckpt 逐字节相同）。sha256 `8f791aa58149b44f2cfeabf40e7048c1858d08ca7c1311ef7ae56f4a5c3103aa`。本机落点 `D:\dataset\测试数据\前馈重建训练结果\E6-2-A2-ABLATION_768_P8_GPP16\`（`ckpt_0000000000020000.pt` + `.sha256` + `README.txt`，目录命名沿用 E8-1-A1 存档的 `<编号>-ABLATION_<配方>` 格式）。⚠️ 这是 depth-only 训出的权重，RGB 头未经训练，本机评测的外观指标不代表 A 段最终结果，几何指标（dist / 一致性）才是观察项 |
  | **A2 训完 60K**（2026-12-25 01:22，Slurm 134239455） | `run_status`：`finished=1 rc=0 ckpts=30 oom=0 nan=0`，iter 中位 ≈0.46 s（60K ≈7.7 h）。step 40K / 60K 的 EMA 已用 77 号导出并下载到同一目录 `E6-2-A2-ABLATION_768_P8_GPP16\`（40K sha256 `721ba254…f715`，60K `8ab32b83…5066`，本机对拍 OK；目录内 `SHA256SUMS` + `README.txt` 记三档）。下一步按 §5 闸门 1：73 号对 A20/40/60K 看 dist 直方图趋势 + 23 号几何（Hypersim target 深度 MAE）；A1 对照臂仍未起（冒烟排队三次消失，待管理员） |
  | **A2 step 20K 海思 34 例点云导出**（2026-12-24 晚，来源：本机 hisilicon_bench，AI 执行） | sha256 复核一致；43 号 → 72 号同 E8-1-A1 链路（`exp768_p8_gpp16_e6_2_depth.yaml`，768 输入 → 704 渲染，`cameras_mvp.json`），missing=0。自一致 PSNR 17.51（起点谱系 E8-1-A1 26K 24.67；RGB 未训，只作「没坏」参考）。点云：每例 1,474,560 高斯，opacity ≥0.1 占 23.2%（起点 25.3%），可见高斯 r90 22.6（起点 33.9，更紧凑）；但视角 0 到点云的中位距离相对起点臂在案例间跨度 0.20～5.4 倍（中位 0.92），6 例 <0.7、4 例 >1.1 —— **depth-only 后预测距离的尺度在海思上不稳定**，与 PSNR 掉幅同向。海思无深度 GT，几何对错仍以 23 / 90 / 91 号为准。产物 `D:\output\results\hisilicon_bench\e6_2_a2_20k\`（PLY + `pointcloud_stats.csv` + `summary_e6_2_a2_20k.json`），三视角对照图 `vis_cloud3_hisi_e6_2_a2_20k\`，记录见 `hisilicon_bench/EXPERIMENTS.md` 2026-12-24 节 |

**「深度样本占比」要拆成两个指标**（2026-12-22，WorkBuddy 建议修正版）：「A 段深度样本 80%」把两件
不同的事装进了一个数——深度监督的曝光量，与合成域的域代价。E6-1 的剂量关系（§7 原因 A）测的是**Hypersim 合成域
占比**（「外观分支适应合成图统计」），与深度监督本身无关。按现配比拆开：

| 指标 | A 段 | B 段 | 对应什么 | 怎么动 |
|---|---|---|---|---|
| **合成域占比 · Hypersim**（剂量关系已测） | 25% | 7.5% | B 段域代价 ≈ −0.15～−0.20 dB | 压域代价 → 降 Hypersim（但它是锚，不再降） |
| **合成域占比 · UE**（真实感渲染，**代价未测**） | 20% | 15% | A 段无代价；**B 段最大未知量** | A 段加深度曝光 → 升 UE；B 段 PSNR 不过线 → 先降 UE |
| 合成渲染 · G-Objaverse | 15% | 0 | 只在 A 段，无域代价 | — |
| **真实深度占比**（WildRGB-D / BlendedMVS） | 10% / 10% | 7.5% / 0 | 深度曝光；无合成域代价。⚠️ 真实物体域 / MVS 域的外观偏移**未测**，E6-1 只测了合成源 | WildRGB-D 审计通过后回 15–20% |
| DL3DV（无深度，产品主域） | 20% | 70% | 外观锚 | — |
| 深度样本合计 | 80% | 30% | 仅作曝光总量参考 | — |

两个旋钮分开后的直接含义：A 段加深度曝光不付域代价（B 段洗掉），所以 A 段可以放心按深度质量加权；
B 段则相反——每一个非 DL3DV 的份额都是潜在的域代价，UE 虽是锚源也只能给到「未测」风险可接受的水平。

**域代价预算（B 段）与剂量关系的口径**：

| 配比 | 合成域占比 | 海思 34 例相对 B003 | 口径 |
|---|---|---|---|
| E6-pure | 100% | −2.60 dB（实测） | **D40K + 双侧腐蚀**（旧补丁，细结构未受监督） |
| E6-1（e6mix2） | 50% | −1.01 dB（实测） | **120K + 单侧腐蚀 1 px** |
| E6-2 v1（已弃） | 25% | ≈ −0.50 ～ −0.65 dB | 外推 |
| **E6-2 B 段 · Hypersim** | **7.5%** | **≈ −0.15 ～ −0.20 dB** | 外推【粗略】 |
| **E6-2 B 段 · UE** | **15%** | **未知**【UE 域代价未测；不可套 Hypersim 斜率】 | 真实感渲染人像，与 Hypersim 外观统计不同；B-120K 评测时单独看 |

两个实测点相差时长与腐蚀两个变量，剂量关系只能当量级参考。0→50% 段斜率 ≈ −0.020 dB/%，50→100% 段 ≈ −0.032 dB/%
（低占比段更平缓，即「次线性」）；外推 7.5% 应用低占比段斜率（−0.15），按 −2.60 线性外推得 −0.20，取区间。
§5 通过条件「≥ B003 − 0.3 dB」留了余量。**B 段 Hypersim 7.5% 不再降**：它是两个深度锚源之一，且从 7.5% 降到 5%
按低占比斜率只省 ≈0.05 dB。次线性的成因（「少量合成样本即可拉偏外观」或「DL3DV 已锚定外观」）是【推测】，不作决策依据。

**深度曝光的分源含金量**：分源步数以上方「分源曝光」为准（配比定稿 2026-12-23：Hypersim 19.5K / UE 21K / G-Objaverse 9K /
BlendedMVS 6K / WildRGB-D 10.5K），此处不再重复数字以免两处漂移。WildRGB-D 来自噪声未审计的源（§1.4 ④），因此闸门 1 除了看总量曲线，
还要看**分源**是否都在被拟合：§7.10 的按源分桶训练 `depth_mae_m`（LiDAR 样本的 MAE 不降 → 问题在 WildRGB-D 的
转换，动 §1.4 ② 的腐蚀/审计而不是配比），以及留出 WildRGB-D 子集上对 LiDAR GT 的深度 MAE（唯一能隔离该源
泛化贡献的指标）。⚠️ 不要用「DL3DV 跨视角一致性」当「真实源贡献」：DL3DV 没有 GT，91 号反映的是全部深度源的
迁移效果——E6-1 只用 Hypersim 就把它改善了 32%。

### 1.2 数据现状与深度可用性（来源：`canada_h100/DATASETS.md`、`FEEDFORWARD_HUMAN_DATASETS.md`，2026-12-22，Wild 与 ScanNet++ 更新至 2026-12-30）

| 数据集 | H100 现状 | 规模 / 下载 | 深度格式 | 入训要点 |
|---|---|---|---|---|
| DL3DV | ✅ `dl3dv_960_fs` 10347 train | 已转 | 无 | 沿用 |
| Hypersim | ✅ **蓝区 raw 已全量到齐**（457/457 场景，`/data/sata/00950754/datasets/hypersim_raw/scenes`，67 号，12-23 完成）；黄区 `Hypersim_incomplete` 已转（81 号） | 457 公开场景（论文 461），~1.7 TB | 米制 GT（射线距离），已接 12d | 蓝区先跑 `84_inspect_hypersim.py` 七项验收，再用 81 号转 E6 格式（通用脚本，路径见 DATASETS.md §4） |
| UE | ✅ `ue_20261208_91` / `ue_20261214_417`（含 depths，159 GB） | 508 case（417 组中 5 个 case 的 depths 缺文件，体检时剔除） | **24-bit 打包毫米值**：`mm = (B<<16)\|(G<<8)\|R`（B 高位，PIL 读后先转 uint32 再移位），2048² **平面 z 深度（12-23 跨帧重投影实测判定，非射线距离）**，1 mm 分辨率，1000 m = 远景背景（单帧 10–50% 像素） | **✅ 417 组带深度转换 12-24 完成**（`23i` + `dubai_h100/14_ue_convert.sh`，产物 `ue_417_fs`：416 case / 79,728 帧，1 个坏 cameras.json 跳过，5 case 共 148 帧源数据缺深度）：§1.4 ① z→dist 换算、1000 m 判无效、源分辨率远侧腐蚀 2 px、深度 NEAREST 缩存 1024²；**不裁剪**（同 91 组全幅，loader cover-resize；23a 头肩裁剪是 224 时代样本的结论，417 组人物在下半部居中，不适用）。RGB/深度叠加目检轮廓贴合，跨帧视线汇聚 0.2–0.3 m。91 组的 41 case 仍走 23a（无深度，RGB-only） |
| BlendedMVS | ✅ plus 已解压（194 目录 / 104 GB）；`base` 目录为空（待查，DATASETS.md §6c） | plus 508 场景，768×576 | `rendered_depth_maps/*.pfm` float32，背景 0；**非米制**（40 场景深度中位 0.87–242），场景内自洽（深度/基线中位 0.79） | **可做深度监督**（§1.4 ⑦）；**COLMAP 无序视角**，需 random-view 采样（§1.4 ⑤）；目录 `/data/sata/00950754/datasets/blendedmvs/data/{plus,supp}` |
| WildRGB-D | 三类训练和验证清单已核，暂不依赖全量 | cake / cellphone / razor 合计 911 train、30 val | `23j` 已将毫米 z 换算为米制射线距离 | A6 读 `a4_data/lists/wildrgbd_{train,val}.txt`，三类均衡、类内轮转，仅可靠前景深度 |
| ScanNet++ | [23f](23f_prepare_scannetpp.py) 已转换，清单和完成标记已核 | 856 train / 50 val / 50 test，test 仅 RGB | iPhone RGB 1024×768，LiDAR 256×192，已转米制射线距离 | A6 用同设备图像和深度，10 输入 + 5 新视角，按 [§3.3](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-data) 验证短窗口 |
| G-Objaverse / MVHumanNet++ | G-Objaverse：✅ **Human-Shape 子集已到 H100**（70 号，10,324 物体，152 分片，`datasets/gobjaverse/data/<分片>/<id>/<id>/campos_512_v4/`）；MVHumanNet++：⏳ 申请审核中 | G-Objaverse 全集 265,232 物体 6.5 TB（不全下）；MVHumanNet++ 体积【待授权后查】 | G-Objaverse `_nd.exr` 4 通道（ch0–2 法线，**ch3 = z 深度**），规范化单位、跨物体一致（30 物体：深度中位 1.28–1.87，相机距离 1.51–1.96）；相机 json 为 Blender 约定；512² RGBA，人物 alpha 约 10%。MVHumanNet++ exr 绝对深度 + `camera.npz` | G-Objaverse **可做深度监督**，转换要点见 §1.4 ⑧，配比【待定】；MVHumanNet++ 等授权 |

许可：BlendedMVS CC BY 4.0 可商用；Hypersim CC BY-SA 3.0（传染性，只作训练不作再分发）；
ScanNet++ / MVHumanNet++ / WildRGB-D 的商用条款【待核实】，见 `FEEDFORWARD_HUMAN_DATASETS.md` 许可红线。

### 1.3 两段的训练配方与启动条件

| 段 | 起点 | 清单 | lr / 步数 | 目的 |
|---|---|---|---|---|
| **A（几何）** | E3 C80K，只载 model（`reset_training_state: true` + `MIG_CKPT`） | §1.1「A 段」列（WildRGB-D 未到位时其 10% 并入 DL3DV） | 1e-5，warmup 2000，cosine 60K 归零；与 E5/E6 同款曲线，horizon 改 60K | 深度密集训练几何（深度样本 80%，按深度质量加权）；DL3DV 20% 为防外观遗忘下限 |
| **B1（外观，主方案）** | **A1** 60K ckpt，只载 model，重新 warmup；外观列保留 A1 学到的值 | §1.1「B 段」列 | **5e-6**，warmup 1000，cosine 60K 归零 | 外观在最终几何上适应产品域；UE 15% + 锚 15% 拉住几何，合计深度样本 30%；UE 域代价未测，是评测首要排查项 |
| **B2（外观，A2 的后续）** | **A2** 60K ckpt，只载 model，重新 warmup；**颜色列零初始化**（`gaussian_decoder` 输出布局里 feature / 颜色 SH 各列的**权重行**清零——解码器 `nn.Linear(dim3, 1472, bias=False)` 没有偏置可清；depth / image_offset / scale / rotation / opacity 列保留 A2 值。落点在 `load_ckpt` 之后、`deepcopy(ema)` 之前（12d 覆盖 `load_ckpt`），写在 `__init__` 会被载入的 A2 权重覆盖。行号 = `(ph·4+pw)·23 + d`，d∈[3,15)，共 192 行；2026-12-25 已实现，自检 ①e 通过） | 同 B1 | 同 B1 | 同 B1；A2 的外观 60K 步无监督，没有保留价值。零初始化后 step 0 各高斯颜色一致，`(cᵢ − C) = 0`，RGB 对 xyz 的梯度天然≈0，随颜色分化自然恢复——即使没有 V1 也是一层保险 |

> **深度监督口径（像素级，2026-12-25 标注，避免遗忘）**：每个**输入像素**一个高斯（448² / p8 / gpp64 → stride 1；
> r0 的 768² / gpp16 → stride 2，一个高斯管 2×2 像素，GT 取 cell 中心像素），监督量是该高斯沿射线的距离
> `dist = ‖xyz − 光心‖`（12d `recover_dist_map`），**不是 z 深度**。loss 只在 10 个输入视角上做**逐像素对位 L1**
> （像素 (u,v) 的高斯 ↔ 像素 (u,v) 的 GT），target 视角不直接监督深度；GT 一律转成射线距离（§1.4 ①，Hypersim 由 81 号
> RAY_DISTANCE 处理，UE 的 z→dist 转换入训前要做，§2）；边缘单侧腐蚀 1 px。没有 Chamfer / 邻域匹配（A3 若并入另计）。

> **B 段两条硬规则（2026-12-25 峰哥定）**：① **B1 / B2 都开 V1**——渲染侧 `xyz_render = gaussians.xyz.detach()`，RGB /
> perceptual loss 对位置零梯度，**不许动几何**；几何在 B 段只由深度锚（30% 步）更新，深度 loss 走未 detach 的 xyz（§1.6）。
> scale / rotation / opacity / 颜色列照常受 RGB 训练（否则外观无法拟合）。② **B2 颜色列零初始化**（上表）。
> A 段不开 V1：A 需要 DL3DV 的多视角一致性当几何教师。

**两段的 loss 项与权重完全相同**（同一份 `exp448_p8_gpp64_depth_supervision.yaml`、同一套权重；71 / 72 号的
`case "$E6_2_STAGE"` 只切清单 / lr / warmup / 起点，`13b` 只覆写 lr / warmup / train_steps / depth_w）。
两段的差异在**有深度样本的步占比**（A 80% / B 30%）与 **RGB 梯度是否到达 xyz**（A 到达、B 被 V1 截断），不在 loss 权重：

| loss 项 | 权重 | 两段 | 说明 |
|---|---|---|---|
| `l2_loss_weight` | 1.0 | 相同 | 渲染 L2 |
| `perceptual_loss_weight` | 0.2 | 相同 | 两段都**未**传 `--no-perceptual`，保持官方值 |
| `lpips_loss_weight` | 0.0 | 相同 | 关 |
| `depth_loss_weight` | **1000** | 相同 | 71 / 72 号的 `${E6_2_DEPTH_W:-1000}`，两段同值 |
| `trans` / `rot` / `intrinsics` | 0.0 | 相同 | 注入 GT 相机后恒 0，显式设 0 省算力 |
| `opacity_loss` | ×0.001 | 相同 | 12d L147 无条件加，不随样本有无深度变化 |

**`DEPTH_W=1000` 的来源：按梯度范数标定，深度梯度 ≈ RGB 的 0.1–0.4 倍**（E6 §3.3 黄区 200 步实测，
探针在 xyz 节点，2026-12-17）：`‖∂depth/∂xyz‖`（w=1）≈ 1.5e-6，`‖∂l2/∂xyz‖` 在 3.7e-3～1.5e-2 间随
batch 波动，**ratio = 1e-4～4e-4**（几何均值 ≈2.3e-4）→ 取 w=1000 后深度梯度落在 RGB 的 0.1–0.4 倍。
设计意图是「足够强，又不在 `grad_clip_norm=1.0` 下挤占 RGB」，即**刻意取略弱于 RGB**。完整标定链见 §1.8 表 A。

⚠️ 两条读法提醒：① **1000 不是「深度比 RGB 重要 1000 倍」** —— 它同时补偿 `÷ max_dist`（=500）与 sigmoid
低斜率区（E6 §3.2 / §3.3），是为了把梯度量级配平，不是权重偏好；② 0.1–0.4 是 w=1000 下**实测梯度范数比**，
不是 loss 数值比，两者差 1000 倍（loss 数值上深度项 ≈ 1e-4 量级）。任何「深度权重是 RGB 的 1000 倍」的说法都是错的。

- **B 段 lr 取 5e-6 的理由**：E3 用 1e-5 纯 RGB 训 80K 导致 dist 坍缩（71 号）；B 段的目标是「外观适应、
  几何少漂」，低一档更稳。A 段保持 1e-5 以与 E5/E6 可比。
- **B 段深度锚**：`DEPTH_W` 保持 1000，只减样本占比（少一个变量）；锚由 WildRGB-D（真实传感器）与
  Hypersim（精确室内 GT）各半构成。
- **启动条件**：WildRGB-D 下载解压转换（≈1.5–2 天，与 2K 转换 / Hypersim 同盘需排队）+ BlendedMVS
  下载转换（27.5 GB，需 random-view 补丁）。排期不及则 A 段用退路配比先开跑。
- 上述启动条件属于原 A/B 方案。G-Objaverse 已用于 A5，ScanNet++ 已列入 A6 七源方案，不等待 Wild 全量。原 B 段设想中，
  MVHumanNet++ 进 B 段与 UE 分摊。

### 1.4 新增深度源需要的转换侧改动（加载器与 12d 不改）

| # | 项 | 做法 | 原因 |
|---|---|---|---|
| ① | 深度语义：z 深度 → 射线距离 | WildRGB-D / ScanNet++ 的 LiDAR 深度是沿光轴的 z【待核实：用 83 号平面性检验逐源确认】；转换时逐像素 `dist = z·√(1 + x² + y²)`，`x=(u−cx)/fx`、`y=(v−cy)/fy` | E6 的 GT 口径是沿射线的 `dist`（E6 §3.2），Hypersim 由 81 号按 RAY_DISTANCE 处理；新源若直接当 dist 用，会引入随视场边缘增大的系统偏差 |
| ② | 腐蚀在转换阶段做 | LiDAR 深度分辨率低（WildRGB-D 256×192【待核实】→ 448² NEAREST 放大 ≈1.75×），输出网格上的 1 px 单侧腐蚀不足 1 个 LiDAR 像素。转换时在 LiDAR 原分辨率上做单侧腐蚀 ≥1 px，与 `depth>0`、前景 mask 合成 valid 写入 npy | 加载器 `data.depth_erode_px` 是全局值，对 Hypersim 保持 1；LiDAR 源若也用 1，边缘混合像素基本没被剔除（E6 §11.2 的语义错配在 LiDAR 上更宽） |
| ③ | valid 判据 | `depth>0 & isfinite & fg_mask（WildRGB-D）& gt<0.95·max_dist`；NaN 处理沿用 `nan_to_num` | 物体级场景的背景常超出 LiDAR 量程，深度不可靠；12d 已对 `gt<0.95·max_dist` 判无效 |
| ④ | 噪声：先审计，不先筛（2026-12-22 改） | **转换后跑 LiDAR 噪声审计**（每类抽段）：hole 占比、mask 与深度一致性、**同一表面相邻帧深度的帧间重复误差**（噪声的直接量度，不依赖拟合假设）、平面残差直方图（只统计不筛选）。同时查发布包是否含 ARKit 逐像素置信度图（`ARDepthData.confidenceMap`）【待核实】——有则直接作 valid。审计通过前 A 段 WildRGB-D 20%（§1.1）。`DEPTH_W` 沿用 1000，冒烟按梯度范数复核 | **12-28 实测（razor 4 场景，23j --audit）**：相邻帧深度重复误差中位 0.6–1.1%、p90 1.8–5.0%；前景缺深度 0.3–2.1%；前景 RANSAC 平面残差中位 3–4 mm；发布包**无**逐像素置信度图。与下文「LiDAR 内部表面噪声 1–2 cm」同量级，结论不变：噪声不构成瓶颈。旧文「≈1% 距离可用」是未实测的估计。噪声不构成瓶颈的理由是**量级**而非归一化（2026-12-22 修正：按 valid 归一化只解决样本间量级，不消除样本内噪声）：E6-1 用精确 GT 训练 MAE 仍 0.1 m、测试 0.62 m，LiDAR 内部表面噪声 1–2 cm【待审计】比模型误差小 1–2 个数量级，L1 对离群不敏感；真正伤训练的是**边缘混合像素**，由 ② 的 LiDAR 原分辨率腐蚀处理。噪声是否拖慢学习由 §7.10 分源 MAE 直接检验。**不采纳**「局部平面拟合残差筛点」：残差大的除深度跳变外还有真实曲面与细结构（WildRGB-D 主体是瓶、杯），会误杀——与 E6 §11.2 双侧腐蚀删灯管是同类错误。**不采纳** AnySplat「只用置信度最高 30%」：那是给尺度未知的 VGGT 伪深度用的，米制 LiDAR 扔 70% 标签不划算 |
| ⑤ | 视角采样 | **已实现**（2026-12-23）：`patches/2xplat_exp448_random_view.patch`，**场景级开关** `opencv_cameras.json` 顶层 `"frame_window_mode": "random"`（23g 写入；同一清单可与视频场景混训），加载器把候选替换为全部帧，其余 target/input 选择不变；缺键 = 原视频窗口。60 号幂等接入、70 号核对标记 `[exp448-random-view]`。WildRGB-D 单段帧数【待核实】，不足 40 帧的段仍按视频窗口处理（如需也标 random） | 2Xplat 加载器默认按视频帧距 (40,75) 取窗口，对无序 / 短序列会取空；开关放 yaml 会让混训清单里的视频场景一起变成随机采样，所以必须是场景级 |
| ⑥ | 尺度验收 | 每个新深度源跑 82 号：d_n 分位与 `d_n<1` 占比。**d_n 只有一个定义**：`d_n = 深度 × scale_f = 深度 / max\|t_input\|`（输入基线归一化），模型 `dist` 也在同一归一化场景单位里，所以 `d_n = dist_n`；`÷500` 只用于反解 sigmoid 的 logit 位置（§1.8 表 C） | WildRGB-D 物体环绕：深度 1–2 m，输入基线【82 号实测——整段环绕时 `max\|t_input\|` 可能接近直径而非半径】→ d_n 预期 0.5–2，大概率落在 sigmoid 中段（优于 Hypersim）；ScanNet++ 室内与 Hypersim 同类。以实测为准 |
| ⑦ | BlendedMVS 的尺度（2026-12-23 核实） | 深度 PFM 与相机同一场景坐标系但**非米制**（各场景 SfM 任意尺度）。转换时深度×scale_f 与位姿同口径归一化，**不做**中位数/MAD 重标；valid = `depth>0`；相机解析跳过 `extrinsic`/`intrinsic` 标签行，K 取 3 数行、外参取 4 数行的前三行（world→cam）。该源的 `depth_mae_m` 按基线单位报或从米制聚合中剔除 | E6 的损失是基线相对的：深度与位姿同乘常数 c，`d_n = 深度/max\|t\|` 不变，绝对单位在归一化里自然约掉。这与 E6 §11.3 否决的 scale-invariant（按中位数重标、各视角独立）不是一回事，没有丢任何相对信息。**米制不是 E6 的前提**：E6 所说「绝对尺度」的实际含义是「同一场景内跨视角一致」 |
| ⑧ | G-Objaverse Human-Shape 的转换（2026-12-23 核实） | ① `_nd.exr` ch3 是 Blender Z pass（沿光轴 z），按 ① 转射线距离；② 相机 Blender→OpenCV：`R_c2w = [x, −y, −z]`（列），`t = origin`，`fx = fy = 256/tan(x_fov/2) ≈ 710`，`cx = cy = 256`，用 bbox 中心投影落在图像中心做对拍；③ 转换时从 DL3DV 随机抽帧 cover-resize 到 512² 按 alpha 合成背景（2026-12-23 峰哥定，23h 号实现，json 记 bg_path），valid = alpha>0 & depth>0；④ 读 EXR 需 `OPENCV_IO_ENABLE_OPENEXR=1`（环境无 OpenEXR 模块） | 尺度是规范化的（物体包围盒对角线 ≈1、相机距离 ≈1.7），**跨物体一致**，比 BlendedMVS 的逐场景尺度更整齐，同样直接可用。⚠️ 完整环绕的 10 输入视角 `max\|t\|` ≈ 直径 3.4，d_n≈0.45 落在 sigmoid 低斜率区（logit ≈ −6.1，与 Hypersim 中位 1.5 的 −5.8 相近），82 号分源验收；若学习偏慢，可把 10 个输入限制在部分弧线（target 仍可环绕）。性质：静态人形资产，非真人；底层 Objaverse 资产许可各异，保留物体 ID 以便署名 |

**相对 E6-1 不变**：E3 C80K 暖启、lr 1e-5 / warmup 2000 / cosine 120K、batch 8、opacity_bias +4、
距离 L1 + w=1000、Hypersim 单侧腐蚀 1 px、12d 模型子类。差异只来自清单、分两段与数据转换。

### 1.5 训练方式：为什么分两段，以及不做混训对照的代价（2026-12-22 峰哥定）

**问题**：多数据集是按比例混训 120K，还是先用深度数据训几何、再用产品域数据训外观？
分步能否避免几何与纹理相互影响？

**先澄清「相互影响」是什么**（E6-1 证据）：

| 现象 | E6-1 证据 | 性质 |
|---|---|---|
| 深度梯度挤占外观学习 | Hypersim 域内 target PSNR +0.09，同时深度 −33% | 域内几乎不存在 |
| 外观适应合成图统计 | DL3DV −2.6 dB（纯）→ −1.0 dB（50%），随占比线性 | **域偏移，是主因** |
| 几何变了外观要重新适应 | E3 的 RGB 是在坍缩几何上学出来的 | 真实存在，但是双向耦合 |

**结论**：分步**不能**让几何和纹理互不影响——高斯颜色挂在位置上，RGB loss 总在推几何、深度 loss
总在影响渲染，这是结构性的。分步能做的是**重排影响的发生时机**：A 段在产品榜不测量的阶段集中学
几何，B 段让外观在最终几何上适应产品域。它的真正收益是**训练结束时合成数据不在最终分布里**
（E6-1 掉点的原因 A），而不是隔离梯度。

**分步的结构性风险：B 段会把几何训回去。** E3 从 224 迁移 ckpt 出发、纯 RGB、lr 1e-5、80K 步，
几何坍缩。深度不是独立分支，而是同一 token 过线性层展开的 64 个输出之一，冻结解码器的 depth 列
也挡不住（backbone 一变 token 就变），所以只能靠**深度锚 + 低 lr**，并靠 71 号直方图监控（§5 闸门 2）。

**业界对「几何被 RGB loss 拉回去」的处理，及对 E6-2 的适用性**（2026-12-22；WorkBuddy 调研表，经核对修正——
原表三行的「适用性」有两处判断错，修正点见表后）：

| 方法 | 机制 | 对 E6-2 的适用性 |
|---|---|---|
| InfiniSplat v2 Stage II（arXiv 2610.20341） | 冻结几何分支，只学 opacity / scale / rotation / color，高斯中心固定在反投影点上【细节待核原文；仓内摘要见 `DEPTH_SUPERVISION_SURVEY.md` §附录】 | **❌ 结构上不可行，但原因不是「续训」**。InfiniSplat 的 Stage II 本身就是从 Stage I 续训 + 冻结几何，续训正是冻结适用的场景；「深度头需可学」只对 A 段成立，B 段的目标本来就是不改编几何（锚即为此）。不可行的原因是**2Xplat 的几何分支不管深度**（2026-12-23 源码订正，`model.py:104-111`）：`GeometryExpert` 只预测相机位姿与内参（DA3；KC 配置下位姿已知，`pose_regressor` 本就不用），深度在 `AppearanceExpert` 内、与颜色共享 stage1-3 与 token，是 `gaussian_decoder` 线性层输出的 64 列之一。冻结 GeometryExpert 对深度零作用；冻结解码器的 depth 列挡不住 token 变化；冻结 backbone 会把颜色 / opacity 依赖的同一批 token 一起冻住 |
| B 段变体（由上条派生，**候选**） | 冻结 `image_tokenizer` + stage1/2/3（token 固定），只训 `gaussian_decoder`（Linear 1024→1472，含 color / opacity / scale / rotation / depth 各列） | **⚠️ 结构上可行、未验证**。token 固定后 RGB loss 不再能经 token 牵动几何；**深度仍可学**——解码器的 64 个 depth 行可训，深度锚在 B 段继续起作用，只是深度变成 token 的线性函数、容量受限（2026-12-23 订正：此前写「深度列置零 lr 或交给锚」与「只训解码器」并列，自相矛盾）。外观适应只剩一个线性层的容量，能否吸收 Hypersim→DL3DV 的域差未知。**2026-12-25 起 B 段已用 V1 截断 RGB→xyz，本变体退为 V1 之后的结构性退路**（V1 仍让 RGB 经 token 影响颜色 / opacity 的共享表征，但不碰位置）。冻结范围已按 `TwoExpertModel._build_appearance_modules` 核实 |
| SHARP（arXiv 2512.10685） | 双层深度：只监督第一层（主可见表面）且只在输入视角；第二层（遮挡 / 视角相关）不直接监督，靠 TV 正则保持平滑 | **⚠️ 概念可借、本轮无动作**。E6 是单层 dist（每像素一个高斯），没有「第二层」可对应；最接近的对应物是表面后方低 opacity 的高斯，E6 对它们本就不加深度监督，且带官方弱 opacity 正则（E6 §5）。SHARP 表 8/9 还显示去深度监督后 DISTS 崩 2.4–3.6×，是「深度监督对感知质量重要」的旁证，与其机制无关 |
| InfiniSplat v2 的 opacity 诊断（**诊断，不是解法**） | 纯重建监督学出的 opacity 给几何不一致点打低分：0.01 阈值剪掉 51.8% 不一致点、只伤 7.5% 总点数【数字来源：WorkBuddy 转述，本机未核原文】 | **⚠️ 只作闸门 2 的辅助读数，不作判据**（§7.11）。该诊断成立于「纯重建监督 + 几何冻结」的设定；本仓 E3 有 94% 高斯 σ<0.1、E7 用 loss 推 80K 只到 90%，opacity 关着主要是槽位结构造成的，与几何不一致没有稳定对应。73 号的同一次前向已输出 opacity 分布，加入读数零成本；先在 E6-1 D40K / D80K 上验证它与几何改善是否同向，不同向则撤掉 |
| **E6-2 实际采用** | B 段 30% 深度样本（UE 15% + 锚 15%，`DEPTH_W` 1000）+ lr 5e-6 + **V1（B1 / B2 渲染侧 xyz detach）** + 71 号 dist 直方图监控（闸门 2） | **✅ 本轮方案（2026-12-25 定）**。RGB 对位置零梯度，「B 段被 RGB 训回去」这条结构性风险从根上消掉；几何在 B 段只剩深度锚一个力，lr 5e-6 只管外观适应的速度。闸门 2 由此从「止损」变成「实现正确性 + 锚迁移监测」：直方图若仍向 E3 坍缩分布退，先查 detach 是否漏（`opacity_precompute` 也要用 detach 版 xyz 重算），再谈锚强度（§5 / §6） |

**对原表的修正记录**（防止再被转述带偏）：① InfiniSplat 冻结几何「不适用」的理由由「续训 / 深度头需可学」改为
「2Xplat 无独立几何分支」——原理由在 B 段语境下恰好反了；② opacity 诊断从「✅ 直接可用」降为「⚠️ 辅助读数」，
并归为诊断而非解法；③ 51.8% / 7.5% 标待核实。原表「E6-2 只能靠锚 + 低 lr」的结论不变，但补了「冻结 backbone
只训解码器」这一结构性退路。

**不做混训对照臂**（峰哥决定：没有时间跑两次）：

| 失去 | 剩下（足够做配方决策） |
---|---|
| 不能说「分步优于混训」，以后也补不回来 | A-60K vs E3 C80K：几何是否学进去 |
| — | B-120K vs A-60K：B 段回收了多少 PSNR、退了多少几何 |
| — | B-120K vs **E6-1**（同起点、同 120K 的混训，配比不同；若 Chamfer 并入再多一项差异）：只作量级参照，不再是「两项都优即成立」的依据 |
| — | 配方成立的依据是 §5 的四项通过条件本身，不需要相对 E6-1 的优势 |

**与「高分辨率」的关系**：448² 下 DL3DV 960P 与 Hypersim 1024×768 都被重采样到同尺寸，B 段在 448²
没有分辨率优势。若日后 B 段改为 768² 续训（E8 配置），则与 FineSplat 谱系 stage 1（低分辩几何）→
stage 2（高分辨率续训）同构，且深度留在 448² 做更划算（768² 高斯数 2.94×）；本轮不做。

**决策记录：「A 段只开深度 loss、关闭 RGB loss」不作主方案，立对照臂 E6-2-A2**（2026-12-23，峰哥提问、WorkBuddy 分析、
codex 核对；同事建议跑对照，峰哥确认）。
动机是「让 A 段不付外观域代价」。四条理由，按硬度排序：

| # | 理由 | 证据性质 |
|---|---|---|
| 1 | **opacity 正则会单调压低 α，且对 100% 的步生效**。官方 `model.py:975`（12d L147 同款）无条件加 `opacity_loss = mean σ(SH(random dir)) × 0.001`，与样本有无深度无关。关掉 RGB 后，α 在所有步上都只剩这一个向下的力（深度 loss 不约束 opacity）：DL3DV 的 20% 步整个 loss 只剩它；其余 80% 的深度样本步里 α 同样没有反向约束。60K 步累积下来 α 分布会被压低——压多快**未实测**【推测】，但方向确定 | 源码核实 + 推测量级 |
| 2 | **「只开深度 loss」≠「只训几何」**。深度在 `AppearanceExpert` 内，是 `gaussian_decoder` 1472 列中的 64 列，与 color / opacity / scale / rotation / image_offset 同层同源；关 RGB 后这些列没有任何 loss，只能被深度梯度经共享 token 顺带推着漂 | 源码核实（§1.5 表） |
| 3 | **A 段 20% 的 DL3DV 步彻底空转**：无深度 → 深度 loss 恒 0；无 RGB → 几何与外观梯度都为 0。比 V1（RGB 梯度不经过位置，颜色仍学）更彻底地关掉了多视角一致性这个几何教师（E6 §7.1 ③） | 配比 + 机制 |
| 4 | **B 段能否把漂了 60K 的外观头拉回来未验证**：容量只有 60K × 5e-6，是 A 段 lr 的一半 | 【推测】风险大，无数据 |

更根本的一点：**这个动机本身不成立**。A 段的外观状态不需要保护——B 段会把合成域洗出最终分布（本节上文），
E6-1 的证据也表明合成数据伤的是外观、不是几何（§1.5 表：域内 +0.09、掉点随合成占比线性）。A 段没有理由为避开
一种「不构成问题的代价」去冒外观漂移和 α 下压的风险。掉点的主因是域偏移，关 RGB 治不了。

**对照臂 E6-2-A2（depth-only A 段）的设计**——把上面第 4 条「B 段能否训回」从推测变成数据，分两步跑：

| 臂 | 内容 | 唯一变量 |
|---|---|---|
| **E6-2-A1**（主方案） | A 段：RGB + perceptual + opacity 正则 + depth | — |
| **E6-2-A2**（对照臂） | A 段：只开 depth loss（`HISI_B200_DEPTH_ONLY=1`，12d 把 RGB / perceptual / opacity 正则剔出总损失，仍渲染以保留日志键） | RGB 开关 |

- **DEPTH_W 保持 1000，不重标**：A1 的几何更新量就是按 w=1000 标定的，A2 同 w 才是「只改 RGB 开关」；改 w 会让几何步长
  跟着变，归因失效。Adam 对单一 loss 的绝对量级归一化，不存在「没有 RGB 就要重新配平」。
- **opacity 正则必须关**（A2 内）：没有 RGB 反压时它是 α 上唯一的力，不关会把模型压透明（上表第 1 条）。
- **B2 的两条专属设置（2026-12-25 峰哥定）**：① 颜色列零初始化（§1.3 B2 行）——A2 的颜色输出漂了 60K 步（解码器颜色行本身在 depth-only 下零梯度、未更新，但共享 token 被深度 loss 改了 60K 步，颜色 = f(token) 随之漂移；「解码器行未动」不等于「颜色未动」），
  B2 起点若直接渲染，RGB 残差大且方向由外观失配主导；零初始化让颜色从一致开始分化。② V1（§1.6）——与 B1 同款，
  RGB 不碰位置。两条叠加后，B2 的几何变化只可能来自深度锚，A2-60K 的几何在 B2 里是「只被锚更新」。
  开训前用 71 / 73 号记一次 A2-60K 在 DL3DV / Hypersim 上的 step-0 PSNR（与 A1-60K 同口径），只作 B2 外观恢复幅度的参照，不作闸门。
- **DL3DV 的 20% 在 A2 里梯度为零**（无深度、无 RGB）：为清单一致保留，代价是 A2 有效曝光为 A1 的 80%。
- **可证伪预测**：A2 在深度源上的几何 ≈ A1（A1 已有 80% 样本带深度，RGB 对几何的边际贡献小）；**DL3DV 跨视角一致性
  差于 A1**（RGB 一致性这个几何教师被关掉）；B2 能训回部分 PSNR 但难追平 B1。
- **顺序（2026-12-26 峰哥定）**：**B2 不等 A1、不设「A2 不劣于 A1」前置判据**——A2 60K 跑完直接进 B2
  （72 号 `E6_2_STAGE=B E6_2_B_FROM=A2`）；**A1 与 B1 推迟到 B2 跑完之后再跑，两条线之间无先后依赖**
  （A2 → B2 先成线，A1 → B1 后成线；事后用同口径对比 A1-60K / A2-60K 与 B1 / B2）。
  A2-60K 的评测（Hypersim target 深度 MAE、留出 WildRGB-D / UE 深度 MAE、91 号 DL3DV 一致性、73 号 α 直方图）
  照做，但只作**记录 / 事后归因**，不作 B2 的放行闸门。
- 执行：71 / 72 号 `E6_2_STAGE=A2`，OUT_DIR `formal_A2_8gpu_b<BATCH>`，`run_status` 记 `depth_only=1`；A2 作业
  `--export=ALL` 不会把 `HISI_B200_DEPTH_ONLY` 带进 A / B（71 / 72 号在非 A2 分支显式 unset）。

**有约束的版本（A 段 l2 1.0→0.1–0.3、perceptual 0）本轮也不做**：机制上可行，但 13b 没有 l2 覆写口子、Chamfer / V1
尚未实现，不再叠第三个变量；且它同样要面对第 1 条——l2 很弱时 α 的下压力相对更强，需同步按段关掉 opacity 正则，
又是一处 12d 改动。若日后要试，前提是三件一起做：l2 覆写、opacity 正则按段开关、B 段接回能力的验证。

### 1.6 深度匹配方式：Chamfer 并入条件与 5K 判据（2026-12-22 峰哥定）

> **实况（2026-12-25 更新）**：**V1 已实现**（12d `HISI_B200_RENDER_XYZ_DETACH=1`：渲染器拿 `xyz.detach()` 副本，深度仍用原 xyz；梯度日志在 V1 下打 `V1=OK`；自检 ①d 通过）。04 / 05 / 06 号已按 B 段起点臂分目录（`formal_B_A1_*`（B1）/ `formal_B_A2_*`（B2）），B 段两臂都开 V1，只有 `B_FROM=A2` 开颜色列零初始化；**尚未做 B 段冒烟**（B 清单待 92 号生成，数据迁移中）。Chamfer 仍未实现（无 depth_match_mode，erosion3 补丁不存在），
> 5K 冒烟未做。r0 的 A2 与 A1 都以 **pixel L1 + 单侧腐蚀 1 px** 训练。**同日峰哥定：V1 不再是候选，B1 / B2 默认启用**
> （开 B 段前必须实现，§1.3 两条硬规则）；Chamfer 的 5K 判据保留，只对 A3 生效。

**问题**：原 E6-3 计划以 E6-2 的数据配方为底，单独跑一个 120K 臂比较「逐像素 L1 + 单侧腐蚀」与
「3D 最近邻 L1-Chamfer + 去掩码」。峰哥决定：**若确认有利，直接并入 E6-2 两段，不另立消融臂**
——E6-2 已不做归因（无混训对照、各段内多数据集），再花一整轮训练只换来「匹配方式」单项归因不值。
（2026-12-25 更新：该编号已取消，Chamfer 随 **E6-2-A3** 落地；r0 的 A1 / A2 都不含 Chamfer。）

**「确认有利」从哪来**：该方案此前未实现、未跑过，不跑消融就只能靠短冒烟。路径（几小时，与数据准备
并行；只需黄区已转好的 Hypersim，不依赖 WildRGB-D）：

1. 12d 加 `depth_match_mode: pixel_l1 | chamfer_3d`（附录 A.4），CPU 自检：单高斯解析用例、GT 点云与
   `recover_dist_map` 口径对拍、NaN 处理；
2. 黄区 200 步：Chamfer 梯度与 RGB 梯度范数之比定 `depth_chamfer_weight`（不沿用 1000，匹配方式变了
   量级不同），记录 s/step 与峰值显存；
3. 同一份清单、同一起点（E3 C80K），`pixel_l1`、`chamfer_3d` 各跑 **5K 步**，比较下表指标（V1 已定为 B 段默认，
   不再进这组 A 段冒烟；它的实现自检见下文）。

5K 足以分辨：深度项在前几 K 步明显下降（E6-pure），边缘/细结构差异在该尺度已可见；它不是完整验证，
只做「并入 / 不并入」的决定。

| 指标（5K 冒烟） | 并入要求 |
|---|---|
| 输入视角 dist MAE | Chamfer ≤ pixel L1 × 1.05（不能更差） |
| target 渲染深度 MAE | Chamfer **优于** pixel L1（换匹配方式的全部目的） |
| floater 占比 / 背景侧边缘误差（24/93 号可视化） | 不劣于 pixel L1 |
| s/step 增量、显存、NaN | s/step +≤15%，显存增量可忽略，无 NaN |
| **V1 专用**：91 号 DL3DV 跨视角一致性；23 号 self PSNR | 一致性不劣于 `pixel_l1`；self PSNR 不劣于 `pixel_l1` 同期 0.3 dB 以上（V1 关掉了无深度样本的几何梯度，这是它最大的风险，见下） |

**V1 · RGB 侧 detach 位置通路（2026-12-23 自 `DEPTH_SUPERVISION_SURVEY.md` §6.3 评审引入；2026-12-25 峰哥定为 B1 / B2 默认）**：
渲染用 `xyz_render = gaussians.xyz.detach()`（等价于 `dist.detach()·ray_d.detach() + ray_o`，连 `image_offset` 对射线方向的
贡献一起截断），RGB / perceptual loss 无法再改 depth logits、offset 与位置；深度 loss 走原路径仍监督未 detach 的 dist。
这里的截断只对当前计算图中经 xyz 回传的路径成立。颜色等分支与位置共用 token，更新后即使换回同一输入，
深度和偏移也可能漂移。又因射线方向已归一化，`‖xyz − 光心‖ = dist`，距离项无法直接校正 cell 内的偏移方向。
因此 V1 的梯度检查通过后，仍需检验固定输入下的几何变化和留出视角质量。
**实现约束**：① 12d 的 `recover_dist_map` 从 `gaussians.xyz` 反推 dist，若直接把 `gaussians.xyz` 整体 detach，
深度 loss 会随之失去梯度——必须让渲染与监督走**两条 xyz**（监督路径取未 detach 的 `gaussians.xyz`），梯度探针节点同步改。
② `opacity_precompute` 在官方 `predict_gaussians` 里由 `xyz − t_c2w` 求 SH 方向，12d 要用 detach 版 xyz 重算后再喂渲染器，
否则留下一条经 SH 方向到位置的细梯度（量级小，但「不许动几何」的口径要干净）。③ 只 detach 位置：scale / rotation /
opacity / 颜色列照常受 RGB 训练。④ 开训前 200 步自检：`‖∂l2/∂xyz‖`（未 detach 节点）应为 0，`‖∂depth/∂xyz‖` 非零；
self PSNR / 91 号一致性在 B 段前 1K 步记录一次作基线。
**V1 的代价**：无深度样本（B 段 70%）对几何的梯度归零，DL3DV 场景的几何在 B 段不再靠多视角一致性改进，
只能靠深度锚从深度源跨域迁移——所以 A-60K 时用 91 号先量 DL3DV 一致性，B 段闸门 2 若回退，先查实现再谈锚强度。
这正是「B 段不许动几何」的代价，峰哥已接受；A 段不开 V1，A 段仍保留多视角一致性这个几何教师。
V1 与 V3（冻结 backbone）的区别是 token 可不可训，不是深度可不可学；V3 退为 V1 之后的结构性退路（§1.5）。

**A 段起点的特殊问题与处理**：邻域匹配（附录 A.3）隐含「暖启后的高斯离正确位置只有几个像素」。
A 段起点 E3 C80K 是 depth_collapse 状态，高斯可能离 GT 表面很远，局部窗口早期会匹配到错误的点，只剩
全局下采样候选起作用。处理：**A 段前 2K 步用 pixel L1 把高斯拉到表面附近，再切 Chamfer**
（`depth_chamfer_switch_step: 2000`）；切换点前后 target 深度 MAE 的斜率在 5K 冒烟里一并看。
B 段从 A 段 ckpt 暖启，几何已在表面附近，直接用 Chamfer。

**结果处置**：

- 四项全过 → E6-2 两段都用 `chamfer_3d`，腐蚀置零 `depth_erode_px: -1`（A 段前 2K 步除外；**现有补丁的 0 不等于零掩码**，
  仍会剔掉边缘远侧 1 px，真零掩码需新补丁分支，见附录 A.1 注）；闸门 1（§5）同时检验
  分步与 Chamfer，不过时无法区分是哪一项的问题——这是并入的代价，接受。
- 任一项不过 → E6-2 保持 pixel L1 + 单侧腐蚀，5K 数据记入本节，Chamfer 路线按数据关闭或留待
  E6 §7.1 的「厘米级几何」条件成立后再议。

**并入后 E6-2 与 E6-1 的参照关系变松**：差异从「分步」一项变成「分步 + 匹配方式」两项，§1.5 已改口径。

### 1.7 深度权重与归一化口径：多源下要不要换分母（2026-12-22，WorkBuddy 两张表修正版）

**结论：不换。两源继续用 `÷ max_dist` + `DEPTH_W=1000`。** WorkBuddy 提议用 DET-GS 的 patch 双尺度归一化
「自动适应不同源的绝对尺度」，其前提（固定分母 + 两源绝对深度不同 → 梯度量级不同）不成立，见下。

**表 A · 业界 λ_depth 跨 5 个数量级的来源**（数字来自 `DEPTH_SUPERVISION_SURVEY.md` 与 E6 §11.3；【待核实】为本机未核原文）：

| 方法 | 监督量 | 归一化（分母） | loss | λ_depth | 备注 |
|---|---|---|---|---|---|
| Long-LRM | 视差（Depth Anything 伪 GT） | 减中位数 ÷ MAD（scale-invariant，量级 ≈1） | Smooth-L1 | 0.01 | 输入视角，per-pixel 高斯对齐射线（E6 §3.1b） |
| AsySplat | 视差 | scale-invariant | Smooth-L1 | 0.01 | 无 opacity 正则，无 loss 消融 |
| Lyra | 视差（ViPE 视频深度） | **median 中心化**（= scale-invariant 的前半步；Long-LRM 是「减中位数 ÷ MAD」，Lyra 是否再除 MAD【待核实】——不除则更弱一档。调研文档 §1.1 归入 A 类、§3 写 median 中心化，两处并不矛盾） | Smooth-L1 | 0.05 | 消融 −0.46 dB（表） |
| DET-GS | 深度（Depth Anything V2 伪 GT） | patch 双尺度：patch 内减均值 ÷ patch σ（式 5）+ 全图 σ_I（式 6） | L2 两项 | **γ=0.1（patch 项）/ η=1（全图项）**，不是一个 0.1 | 原表写「λ 0.1」不准确 |
| Gesplat | 渲染深度 | 直接 L1；深度来自光流 + 对极三角化，**是否米制【待核实】** | L1 | 0.1 | **逐场景优化**，不是前馈；λ 本就不可迁移 |
| **E6-1 / E6-2** | 射线距离 `dist`（米制 GT × scale_f） | ÷ max_dist（=500），绝对尺度（基线相对） | L1 | **1000，按梯度范数标定** | 1000 不是口径的一部分：它同时补偿 ÷500 与 sigmoid 低斜率区（E6 §3.2），由 `‖∂depth/∂xyz‖ / ‖∂l2/∂xyz‖` 的实测比值定 |

λ 不可搬的原因有四层，分母只是其一：① 分母（MAD 归一化量级 ≈1 vs ÷500）；② 监督量不同（视差 vs 距离 vs 渲染深度）；
③ loss 形式与平均方式（Smooth-L1 在二次区梯度更小；逐像素均值 vs 逐 patch）；④ E6 特有的 sigmoid 参数化——
`∂dist/∂logit = 500·σ′`，工作点在低斜率区时梯度再小 1–2 个数量级。

**多源下的「分母问题」为什么不成立**（对 WorkBuddy 建议的逐条核对）：

| WorkBuddy 的前提 | 核对结果 |
|---|---|
| 「÷ max_dist 是全局固定分母，Hypersim 1–5 m、WildRGB-D 1–2 m，绝对深度分布不同」 | E6 的损失**不在米制空间**：`d_n = 深度 / max\|t_input\|`（深度 ÷ 输入基线，E6 §3.3）。Hypersim 中位 d_n≈1.5（82 号实测），WildRGB-D 预期 1–2——两源在归一化空间里**比在米制空间更近**，比较的空间选错了 |
| 「同一 DEPTH_W 在两源上产生的实际梯度量级不同」 | L1 对 dist 的梯度 `∂\|dist−gt\|/∂dist = sign`，量级恒为 `w/(max_dist·N_valid)`，**与深度绝对值和误差大小无关**。两源真正不同的是 **sigmoid 工作点**：Hypersim 有 d_n<1 的尾部（σ′ 小），WildRGB-D 在中段（σ′ 大）。这才是 per-source 梯度差异的来源，而它正是 82 号 `d_n<1 占比` 要测的量（§1.4 ⑥），与分母无关 |
| 「DET-GS patch 双尺度能自动适应不同源的绝对尺度，且用全图 σ_I 保留了米制绝对尺度」 | **不保留米制尺度**：patch 项减去 patch 均值（绝对深度消失），全图项除以逐视角 σ_I——保留的是「patch 相对全图」的相对尺度。它存在的原因是伪深度尺度未知；E6 两源都是米制 GT（Hypersim 精确、WildRGB-D LiDAR），该问题不存在。采纳它等于重新触发 E6 §11.3 否决 C 类的理由②③（丢弃米制信息、偏离暖启尺度约定）；理由①（逐视角各自满足尺度）是否成立取决于 σ_I 是否只取 GT【待核实】 |

**两源差异的现有处理（不需要新机制）**：(a) 82 号逐源测 d_n 分位与 `d_n<1` 占比 → 工作点差异量化；(b) §7.10 按源分桶的
`depth_mae_m` → 学习速度是否失衡；(c) §7.5 按源降权只在 (b) 显示失衡时启用，若坚持 12d 不改，可在转换阶段对
LiDAR 源的 valid 做概率抽稀实现等效降权（不优雅但无侵入）。**DET-GS patch 双尺度归一化：不采纳**，记入表 B。

**表 B · 明确不借鉴清单（修正版；❌ 为不借鉴，理由见右列）**：

| 项 | 结论与理由 |
|---|---|
| 深度监督降频（DET-GS 每 5 iter） | ❌ E6-2 A 段深度曝光 48K 已过 E6-pure 唯一已知收敛点 40K，但再降频到 1/5 仍是反向操作；DET-GS 是逐场景 30K iter、伪深度一次推理几乎免费，条件不同（E6 §11.3 第 4 条） |
| scale-invariant（减中位数 ÷ MAD） | ❌ E6 §9 / §11.3 已定：丢弃米制绝对尺度；**两源都是米制 GT**，没有「尺度未知」需要容忍 |
| DET-GS patch 双尺度归一化 | ❌ 见上表：不保留米制尺度，解决的问题在 E6 不存在；L1 梯度量级不随深度变化，无需按源自适应分母 |
| 冻结几何分支（InfiniSplat v2） | ❌ 原因是**结构性的**——2Xplat 无独立几何分支（§1.5 表）；A 段需修几何，B 段可用「冻结 backbone 只训解码器」的变体作退路。原表「E6-2 目标是修几何，冻结与之冲突」只对 A 段成立 |
| 照搬任何论文的 λ | ❌ 上文四层差异（分母 / 监督量 / loss 形式 / sigmoid 参数化）；E6 的 1000 是按梯度范数标定，不是口径 |
| 渲染深度监督（Gesplat / Stipple / SHARP） | ❌ **作为输入视角监督**：E6 §3.1b 三个问题（alpha 合成语义模糊、梯度被 alpha 稀释、与 RGB 的 opacity 需求冲突）；「200 万高斯下更严重」是推断【未验证】。⚠️ **target 视角例外**：target 没有 dist，渲染深度是其唯一深度通道，E6 §3.1b 辩证补充与 §7.1（厘米级几何）把它列为后续选项 |

### 1.8 RGB 与深度权重的标定、d_n 口径与 B 段锚的相对强度（2026-12-22，WorkBuddy 分析修正版）

**表 A · 标定链（E6 §3.3，200 步冒烟，探针在 xyz 节点）**：

| 项 | 数值 / 说法 | 核对 |
|---|---|---|
| `‖∂depth/∂xyz‖`（w=1） | ≈1.5e-6 | ✅ 黄区实测 |
| `‖∂l2/∂xyz‖` | 3.7e-3 ～ 1.5e-2，随 batch 波动 | ✅ |
| ratio | 1e-4 ～ 4e-4（几何均值 ≈2.3e-4） | ✅ |
| `DEPTH_W=1000` → 深度梯度 ≈ RGB 的 0.1–0.4 倍 | 「足够强，又不在 grad clip=1.0 下挤占 RGB」 | ✅ 刻意取「略弱于 RGB」 |
| 「业界 λ 全是直接给常数，E6 按梯度范数标定是原创优势」 | Long-LRM 0.01 / Lyra 0.05 / DET-GS 0.1 / Gesplat 0.1 / EVA-Gaussian 1.0 | ⚠️ **「原创」言过其实**：按梯度范数配平多任务损失是常规做法（GradNorm 一类）。E6 的长处是**把标定过程、探针节点和数值入档并可复现**（71 / 82 号、§3.3），这值得保留；方法本身不是首创 |

**表 B · `DEPTH_W` 1000→300 对照：不跑**（E6 §11.4 原建议，评审后降级）：

| 原判断 | 核对与修正 |
|---|---|
| 「与 §7 原因 C『证据弱』自相矛盾，假设已被 E6-pure 域内 PSNR 持平否定」 | 结论对，理由过强。域内持平（+0.09）只排除「深度梯度干扰 **Hypersim 域内**的 RGB 拟合」，不排除混合训练中经共享权重 / 优化器状态的跨样本干扰。但该份额被剂量关系（随 Hypersim 占比线性）压得很小，且对照无论正负都不改变主因归因、不产生新决策——**这才是不跑的理由** |
| 「占排期」 | ✅ E6-2 已有两道闸门 |
| 「若要测强度曲线，在 B 段做 1000 / 3000 / 100 三点」 | 记为**可选、本轮不做**：B 段的深度占比（30%）已与合成占比（Hypersim 7.5% + UE 15%）解耦，深度强度在那里才是独立变量；代价是 2 个额外 60K |

**表 C · 「d_n 口径矛盾」：不存在，是误读**：

| 原文 | 核对 |
|---|---|
| 「§1.4⑥ 说 WildRGB-D d_n≈1–2，但 d_n = dist/500，1–2 m 应是 0.002–0.004」 | `d_n` 在全文只有一个定义：`深度 × scale_f = 深度 / max\|t_input\|`（E6 §3.3）；模型 `dist` 本身就在这个归一化场景单位里，所以 `d_n = dist_n`。`÷500` 不是 d_n，是反解 sigmoid 工作点的中间量：`logit = ln(d_n / (500 − d_n))`。原文把米制深度直接除以 500，漏乘了 scale_f |
| 「Hypersim 1–5 m → d_n 0.002–0.01，低斜率区」 | 同一错误。Hypersim 40–75 帧窗口的输入基线 ≈9 m → d_n ≈0.1–0.55；82 号实测中位 1.53、20% 像素 <1（E6 §3.3）。低斜率区的是尾部，不是主体 |
| 「WildRGB-D d_n≈1–2」 | 与定义一致，但「基线 ≈1 m」是假设：整段环绕时 `max\|t_input\|` 可能接近直径（≈2 m）→ d_n 预期 0.5–2，由 82 号实测 |
| 「同一 DEPTH_W 在两源上有效梯度不同，因为 σ′ 取决于 d_n」 | ✅ 正确，与 §1.7 一致。但标题「分母口径与源的绝对尺度不匹配」错了——分母相同，不同的是 **sigmoid 工作点** |
| 「按源降权可先用转换侧平面拟合残差筛点替代」 | ❌ 已在 §1.4 ④ 否决（误杀曲面 / 细结构）。按源降权若需要，用 12d 逐样本权重或转换阶段 valid 抽稀 |
| 「Chamfer / 矩项的 weight 须重标」 | ✅ 已在 §1.6 与附录 A.4 写明 |

**表 D · B 段深度锚的相对强度**：

| 项 | 正确口径 |
|---|---|
| 相对强度怎么算 | loss 按 valid 像素归一化，深度梯度的**量级**不随样本占比变，变的是**出现频率**。深度相对 RGB 的强度 ∝ 深度样本占比 × `DEPTH_W`。B 段 vs E6-1 = (0.30 × 1000) / (0.5 × 1000) = **60%**（UE 降到 15% 前为 80%，UE 不计入时为 30%） |
| 原文「× lr → 15%」 | ❌ lr 不是相对旋钮：它同等缩放 RGB 与深度两侧的更新，也同等放慢 RGB 对几何的牵引。乘进「等效深度强度」算错了对象。lr 5e-6 的作用是整体慢下来（含回塌速度），代价是外观适应也慢 |
| 60% 够不够 | B 段起点是 A-60K 的几何而非 E3 的坍缩几何，所需锚强度低于 E6-1 从零修几何；UE 15% 计入后锚强度为 E6-1 的 60%，高于最初设计的 30%，闸门 2 回塌的先验风险不大。原文「叠加可能是闸门 2 触发的机制来源」方向对，但量级已不是 15%。UE 再往下降会同时削弱锚，二者冲突时以几何为准（§6） |
| 旋钮换算 | `DEPTH_W`→2000 → 相对强度 120%（60% × 2）；锚 15%→25% → 80%（深度样本 30%→40%，合成占比 7.5%→12.5%）。**优先动 w**：不改数据分布 |
| 回塌时的方向 | **提高**深度相对强度：`DEPTH_W` 1000→2000 或锚 15%→25%。lr 再降（5e-6→3e-6）同等放慢两侧，不作为回塌对策（§6 已改） |
| **2026-12-25 V1 之后本表的读法** | 上两行的「深度 vs RGB 相对强度」在 B 段**不再成立为竞争关系**：V1 下 RGB 对位置零梯度，几何只被深度锚推动，「60% 够不够」不再是锚与 RGB 的拔河，而是锚能否把 A 段几何维持 / 迁移到 DL3DV 场景。锚强度仍是旋钮（`DEPTH_W` / 锚占比），但闸门 2 回退时的第一排查项改为 **detach 实现是否漏**（§1.6 ②），其次才是锚强度 |

## 2. UE 数据事实（2026-12-22 蓝区只读核实）

| 项 | 实测 |
|---|---|
| 位置 | H100 `/data/sata/00950754/datasets/ue_20261214_417`（6 个 archive → 417 case）、`ue_20261208_91`（90 有效） |
| 结构 | `case/{images/rgb_XXX.jpg, depths/depth_XXX.png, cameras.json, info.json}`，2048²，单例 270 帧 |
| 相机 | `cameras.json`：OPENCV 模型，`fl_x=fl_y=1884.16`，每帧 `rgb_path/depth_path/w2c`，与 2Xplat `opencv_cameras.json` 同族（需加 `fx/fy/cx/cy` 字段，23c 同款） |
| **depth** | **24-bit 打包的度量深度**（2026-12-23 更正，此前误记为 8-bit 彩色化）：`depth_NNN.png` 为 2048² RGB 8-bit PNG，`mm = (B<<16) \| (G<<8) \| R`（**B 高位**；PIL 读后先转 uint32 再移位，`mvp/42_check_ue_stats.py:227` 与 `ADAPT_UE_PORTRAIT_448.md` §6.3 已写对）。单帧实测 32,913 个不同深度值（R/G/B unique 256/153/2）正是 24-bit 打包的表现，不是伪彩；1 mm 分辨率；平面 z 深度；1000 m 为远背景。来源：EXR 通道 R → 米 → clip [0,1000] → 毫米 uint32 打包。原始 exr 不需要 |
| 结论 | **UE 参与 E6-2 深度监督**（A 20% / B 15%，以 §1.1 配比定稿为准）。入训前三件事：① 按 §1.4 ① 把 z 深度转成射线距离；② 1000 m 远景判无效（`gt<0.95·max_dist` 已覆盖）；③ 字节序按 §6.3 核对（BGR 落盘坑）。417 组中 5 个 case 的 depths 文件数少于 frames（`AncientTempleRuins_Bernice` 仅 1/134），体检时剔除 |

## 3. 为什么加 UE（以及它带来的混淆）

- **产品对准**：海思 34 例多为人物/室内，E6-1 掉点主要来自外观域偏移；UE 是真实感渲染的人像，纹理/光照比
  Hypersim 更接近真实拍摄，预期能把一部分外观先验拉回来。
- **⚠️ 混淆**：各段内部仍是多数据集（A 段 5 份、B 段 4 份），PSNR 若回升，无法区分是哪个数据集的
  功劳。本轮目的是**产品配方**（找到不掉点且保几何的配比），不做逐数据集归因；本方案唯一的内部
  对照是 B-120K vs A-60K（§1.5）。如需归因，再补单数据集剔除臂。
- **UE 清单口径**：沿用 `ADAPT_UE_PORTRAIT_448.md` v3.1 的筛选（417 全量 + 91 筛后 41 = 457 case），
  417 组用 23i 转为带深度契约（`ue_417_fs/lists/train.txt`，12-24 已完成 416 case），91 组的 41 case 沿用 23a 产物（无深度）；
  两者都是全幅 2048，cover-resize 由 loader 做。
  帧窗口：UE 单例 270 帧环绕，用与 DL3DV 相同的 (40,75) 窗口与 10 输入 / random target。

## 4. 清单构建

E6-1 用 `92_build_mix_list.py` 合并两份清单；E6-2 每段 4–5 份，扩展为「多份清单 + 各自占比」
（重复采样较小一方、固定种子打乱，逻辑同 92 号）。两段各出一份清单：

```bash
# A 段（按深度质量加权，2026-12-23；路径按 DATASETS.md 实际位置替换）
python finesplat/92_build_mix_list.py \
  --part dl3dv=dl3dv_960_fs/dl3dv_train.txt:0.20 \
  --part ue=ue_20261214_417/lists/train.txt:0.20 \
  --part hypersim=Hypersim_e6_converted/lists/train.txt:0.25 \
  --part gobjaverse=gobjaverse_human/lists/train.txt:0.15 \
  --part blendedmvs=blendedmvs_fs/lists/train.txt:0.10 \
  --part wildrgbd=wildrgbd_fs/lists/train.txt:0.10 \
  --out lists/train_mix_e6_2A.txt

# B 段（2026-12-26 口径 A 定稿：UE 到位、WildRGB-D 缺位 → DL3DV 70 / UE 15 / Hypersim 7.5；
#   归一化 75.7 / 16.2 / 8.1、深度样本 24.3%；04 / 05 另设 `E6_2_DEPTH_W=1500`（§1.1 缺位处置））
# ⚠️ dl3dv_train_2k.txt 内是 /data/sata 路径，计算节点用 /share_data：先转前缀再喂 92 号
#   （先 `source dubai_h100/_env.sh` 拿 $SHARE_ROOT / $E6_2_BASE）
sed 's#^/data/sata/#/share_data/#' "$SHARE_ROOT/dl3dv/dl3dv_2k_fs_768/dl3dv_train_2k.txt" \
  > "$SHARE_ROOT/dl3dv/dl3dv_2k_fs_768/dl3dv_train_2k_share.txt"
python finesplat/92_build_mix_list.py \
  --part dl3dv="$SHARE_ROOT/dl3dv/dl3dv_2k_fs_768/dl3dv_train_2k_share.txt":0.70 \
  --part ue="$SHARE_ROOT/datasets/ue_417_fs/lists/train.txt":0.15 \
  --part hypersim="$SHARE_ROOT/datasets/hypersim_fs/lists/train.txt":0.075 \
  --out "$E6_2_BASE/lists/train_mix_e6_2B.txt"
```

两段用不同 `OUT_DIR`（15 号会从旧 OUT_DIR 自动续跑，不能复用目录）；B 段开训前跑 12d 自检并打印
α 直方图，应与 A 段 60K 一致（暖启未受扰动）。深度 loss 对无 `depth_path` 的样本（只有 DL3DV）自动为 0；
其余五源清单行都带 `depth_path`。各清单由对应转换脚本产出（进度表见 `canada_h100/DATASETS.md` §6e）：DL3DV 现成、
Hypersim 81；BlendedMVS = `23g_prepare_blendedmvs.py`（已写，待 3 场景对拍）；G-Objaverse = `23h_prepare_gobjaverse.py`
（已写，含 DL3DV 背景合成，待 3 物体对拍）；UE = `23i_prepare_ue_depth.py`（待写，先补传 depths）；WildRGB-D = `23j`（待写）。
深度处理按 §1.4 ①–⑧。01g 的「清单首行必须有 depth_path」检查改为「任一行有」。

> 92 号 `--part` 已实现（2026-12-23）：占比自动归一化（**各 --part 的占比不必和为 1，报告写归一化后的目标值**）；
> 覆盖优先的过采样——整倍重复 + 按种子随机追加小数部分的行（每行至少出现一次，追加行相当于权重 2），占比误差 ≈0。
> 按真实行数实测（WorkBuddy 审查给的 DL3DV 10347 / Hypersim 254 / UE 457 / G-Objaverse 10324）：A 段四源
> 0.333/0.278/0.222/0.167、B 段三源 0.757/0.162/0.081，与归一化目标一致。旧的 `--dl3dv/--hypersim/--hs-frac` 两源接口保留。

## 5. 评测与通过条件

> **r0 复核建议（2026-12-28）**：下面保留原验收线。评估本轮增益时以实际暖启点 E8-1-A1 50K 为主对照，
> B003 仅作历史参考。B2 增评 2/4/6K，联看留出 RGB、渲染深度和覆盖率。蓝区现用入口见
> [迪拜 H100 说明](../dubai_h100/README.md) 及 14 号脚本，训练结束状态与评测通过分开记录。

**执行环境：蓝区 H100**（与 E6-1 的黄区 B200 不同）。薄壳在 `canada_h100/`，流程见其 README §6.9：
70 号准备 + 门（登录节点）→ 71 号冒烟（`E6_2_STAGE=A1|A2|B`）→ 72 号正式（同参数，一段一作业，自动续提）
→ 73 号几何监控（71 号 dist 直方图，闸门 1 / 闸门 2 共用）。2Xplat 仓复用 `/data/00950754/repos/2Xplat_e8`
（补丁已全，含 E6 深度两个）；`13b` 新增 `--train-steps` / `--depth-w` 覆写用于分段 horizon 与深度权重。

| 评测 | 口径 | 通过条件 |
|---|---|---|
| 海思 34 例（43/44/62b，本机） | 704² · 10 输入视角自一致 | **E6-2 ≥ B003 − 0.3 dB**（E6-1 为 −1.01） |
| 17 号 DL3DV（黄区，self/heldout 分开） | 960P test 20 场景 | heldout 不劣于 B003 −0.3 dB；self/heldout 差值同时用于 E6-1 的归因补证 |
| 23 号几何（黄区） | Hypersim test（有 GT）+ DL3DV 一致性 | target 深度 MAE 与一致性相对 B003 的改善**保留 ≥ 一半**（E6-1 为 −33% / −32%） |
| 24/73c 可视化 | 细长物体 / floater | 定性：细长物体仍立在预测深度与点云里 |

**两道闸门（都不需要额外训练）**：

| 闸门 | 时点 | 看什么 | 判据 / 处置 |
|---|---|---|---|
| **1 · 几何是否学进去 / 曝光是否够** | **A20K / A40K / A60K 三点**（趋势判据，2026-12-22 改） | 23 号几何（Hypersim target 深度 MAE 为主指标；DL3DV 一致性为辅）+ 73 号 DL3DV test dist 直方图 | 按下方趋势表判读：走平 → 进 B 段；仍在降 → A 段延长 / 加深占比；早早走平且远未到 E6-1 的 −33% → 精度上限问题。此点 PSNR 预期掉，不作判据 |
| **2 · B 段几何是否回塌** | B20K / B40K / B60K 每个 ckpt（B1 / B2 各自对各自的 A 起点） | **71 号 DL3DV test dist 直方图**（推理级开销，训练机顺手跑） | 分布停留在 A-60K 附近、不向 E3 坍缩分布退 → 继续；回退 → **先查 V1 实现是否漏**（12d 自检 ④：l2 对未 detach xyz 的梯度应为 0），再查锚迁移；仍回退则提前在 B20/B40 收手（用该 ckpt，PSNR 换几何）或接受退化。V1 已截断 RGB→位置，闸门 2 从「止损」变为「实现正确性 + 锚迁移监测」，价值仍是**尽早知道** |

**闸门 1 趋势判据**（A 段 target 深度 MAE 相对 E3 C80K 的曲线；2026-12-22 由「A-60K 单点明显改善」改为趋势，
因为 E6-pure 只有 40K 之后才有评测点，而 A 段曝光 48K（多源计入前 27K）刚过这个点，单点判定区分不了「曝光不足」和「精度上限」）：

| A20K / A40K / A60K 曲线形态 | 判读 | 动作 |
|---|---|---|
| A40K 后走平 | 曝光够 | 进 B 段 |
| A60K 仍明显下降 | 曝光不足 | **A 段延长到 80K、B 段缩到 40K**（深度占比已 80%，再加空间小）；不必等 B 段 |
| A20K 起就平，且远未到 E6-1 的 −33% | 不是曝光问题 | 按 E6 §7.1 评估精度上限；若本轮未启用 Chamfer，用 §1.6 的 5K 冒烟补测匹配方式 |
| 三点都不降 | 深度项没生效 | 先查 §1.4 / 12d 自检与 `depth_mae_m` 日志，再谈路线 |

23 号需要 Hypersim test GT（H100 raw 排队中）；开训时若未到位，退路是训练日志里**按深度来源分桶**的
`depth_mae_m`（需 12d 按 `depth_path` 来源分桶打印，§7.10），以曲线形态为准、不以绝对值为准。

最终评测在 B-120K 上做（上表四项 + 94 号外推）；A-60K 同口径评一遍作为段间对照。

## 6. 决策树

- 四项全过 → E6-2 作为「含深度监督的产品配方」候选，进入与 E7/E8 的合并讨论；A-60K 作为几何优先的
  副产物保留。
- 闸门 1「仍在降」→ A 段延长到 80K，B 段缩到 40K（总步数不变）；**在 A 段就处理，不等 B 段**。
- 闸门 1「早早走平且远未到 −33%」→ 不是曝光问题，B 段照跑完，E6 路线按 E6 §7.1 评估精度上限；若本轮未启用
  Chamfer，用 §1.6 的 5K 冒烟补测匹配方式是否是瓶颈。
- 闸门 2 回塌 → 先查 V1 实现是否漏（12d 自检 ④）；实现无误则取 B20/B40 ckpt 评测，按「PSNR vs 几何」由峰哥定取舍；
  下一轮**提高锚强度**：`DEPTH_W` 1000→2000（优先，不改数据分布）或锚 15%→25%（深度样本 30%→40%，合成占比随之
  7.5%→12.5%）。lr 再降同等放慢两侧，不作为回塌对策（§1.8 表 D）。
- PSNR 回到基线但几何收益 < 一半 → 对照闸门 1 的曲线：A 段已走平则是 B 段锚拉不住（下一轮 `DEPTH_W`→2000
  或锚 15%→25%）；A 段仍在降则本轮已按上面一支延长过，仍不够说明剂量不是瓶颈。
- PSNR 仍掉 ≈1 dB → B 段已是产品域 85%，掉点不是合成占比造成的，重点转向原因 B（自一致 PSNR 与正确几何
  的冲突），讨论 KPI 而非继续调配方。

## 7. 开放问题

后续：原 E6-3（3D 最近邻 Chamfer 匹配）已并入本方案 **E6-2-A3**（§1.6 判据、附录 A 实现），不另立臂；该编号已取消。

1. UE 深度（24-bit 毫米，已核实可用）入训前的三件事：z→dist 转换（§1.4 ①）、1000 m 远景无效、字节序核对（§6.3）；另需把 417 组的 depths（117 GB）传到 H100（52 号默认跳过 depths）。
2. E6-1 的 17 号 self/heldout 两栏尚未跑（本机无 DL3DV 测试集）——黄区一条命令或蓝区 H100 评测，二选一。
3. UE 的 448² 预处理：2048² → cover-resize 448²（缩 4.57×），人物占比小的 case 细节损失大，是否先裁人物 ROI 待定。
4. ~~BlendedMVS 深度是否米制~~ → 已核实（§1.4 ⑦，2026-12-23）：非米制但场景内自洽，可直接作深度监督。剩余：`base` 包解压为空待查；random-view 采样补丁（§1.4 ⑤）是它入训的前置。
5. LiDAR 深度是否按源降权（Hypersim 1.0 / LiDAR 0.5）：**不是分母问题**（§1.7：L1 梯度量级与深度无关，两源都用 ÷ max_dist），
   只在 §7.10 的按源分桶 MAE 显示失衡时启用；实现可用 12d 逐样本权重，或转换阶段对 LiDAR valid 概率抽稀（12d 不改）。
6. A6 已选 ScanNet++ iPhone RGB 与同设备深度。按转换后的同步内参裁剪到 768²，无需另做 DSLR mesh 深度。
7. 物体级 360° 数据（WildRGB-D / UE）能否改善外推：外推评测（94 号）的 DL3DV 轨迹是部分弧线，训练分布里出现完整环绕后外推行为可能改变——B-120K 用 94 号复评，作为「数据覆盖 vs 几何精度」哪个更关键的旁证。
8. A 段深度曝光 ≈48K 步（多源计入前 27K），已过 E6-pure 唯一的已知收敛点 40K：是否够由闸门 1 的趋势判据定（§5）。
9. B 段若日后改为 768² 续训（E8 配置），锚样本的深度需在 768² 网格上重做腐蚀（§1.4 ②），且 2M→5.9M 高斯下显存需重新核算；本轮不做。
10. **12d 按深度来源分桶打印 `depth_mae_m`**（Hypersim / WildRGB-D 各一列）：Hypersim test 未到位时闸门 1 的退路，
    也是判断「LiDAR 噪声是否拖慢学习」的直接证据（两列的下降速度应一致；WildRGB-D 明显更慢 → 回到 §1.4 ④）。
    改动在 12d 的日志路径，不碰 loss；与 §1.4「加载器与 12d 不改」的约束有冲突，故只在闸门 1 退路需要时做。
    配套：留出一小部分 WildRGB-D 段（按官方 nvs 划分或按类别留出）不进训练清单，用 23 号同口径算对 LiDAR GT 的
    深度 MAE——这是唯一能隔离「WildRGB-D 源是否带来泛化几何」的指标；Hypersim test 与 DL3DV 一致性都不承担这个角色
    （§1.1「分源含金量」）。
11. **opacity 作为闸门 2 的辅助读数（WorkBuddy 建议，部分采纳）**：73 号的 `71_diag_gaussian_health.py` 一次前向
    已输出 opacity 分布与 alpha 覆盖率，加进读数表零成本。但**不作判据**：InfiniSplat 的「低 opacity = 几何不一致」
    成立于纯重建监督 + 几何冻结的设定；本仓 E3 有 94% 高斯 σ<0.1、E7 用 loss 推 80K 只到 90%（E7 分析），
    opacity 关着主要是槽位结构造成的，与几何不一致没有稳定对应。验证：先在 E6-1 的 D40K/D80K ckpt 上看
    opacity 分布是否随几何改善（−33%）出现一致方向的移动；没有就撤掉这个读数。
    **验证成本**：71 号在 E6-1 的 D40K / D80K 两个已有 ckpt 上各跑一次（推理级开销，无训练），几何侧直接引用
    23 号已有结果。两档 ckpt 在黄区（E6-pure 保留），71 号在黄区跑；若 ckpt 已传 H100 则 73 号同款。
12. **DET-GS 误差容忍带不采纳**（WorkBuddy 调研中替代「降频」的建议）：它的作用是让噪声主导的小误差像素不再输出
    随机方向梯度，前提是模型误差已降到噪声量级。E6 训练误差 0.1 m，容忍带设 2 cm 几乎无像素落入、设 0.1 m 等于
    砍掉大半损失；它属于 E6 §7.1 所说「精度上限」解决之后（厘米级）的工具。降频同样不适用（曝光已不足）。
    记入 E6 主文档 §11.3，避免重复讨论。

## 8. 修订记录

| 日期 | 改动 | 原因 |
|---|---|---|
| 2026-12-23（r0 / A3） | 分轮编号：四源先行版 r0 = A1/A2，六源版 = A3；§1.4 ⑤ 改为已实现（random-view 场景级补丁）；23g/23h 的 `scene_name` 键名修正 | 峰哥定：先训四源版，六源编号 A3；BlendedMVS 本轮打补丁。核补丁时发现 23g/23h 把契约键 `scene_name` 写成 `scene`（加载器首样本 KeyError），顺手修正；70 号加清单契约抽查 |
| 2026-12-23（A2 对照臂） | §1.5 决策记录改为「不作主方案、立对照臂 E6-2-A2」，附设计（DEPTH_W 不重标、opacity 正则关、DL3DV 20% 空转、可证伪预测、分两步与判据）；12d 加 `HISI_B200_DEPTH_ONLY`；71 / 72 号加 A2 分支与 `E6_2_B_FROM` | 同事建议 A 段跑 depth-only 对照，峰哥确认。对照能把「B 段能否训回」从推测变成数据；为不干扰主方案，A2 只在 A 段判据通过时才跑 B2 |
| 2026-12-23（权重口径） | §1.3 新增「两段的 loss 完全相同」表（l2 1.0 / perceptual 0.2 / lpips 0 / depth 1000 / 相机三项 0 / opacity ×0.001，逐项标两段同值）与 `DEPTH_W=1000` 标定来源段（ratio 1e-4～4e-4 → 深度梯度 ≈ RGB 的 0.1–0.4 倍，附两条读法提醒）；PPT 第 4 页同步加 loss 口径条 | 峰哥要求把「depth loss ×1000、相对 RGB 0.1–0.4 倍」写入 PPT 与方案。此前该信息只在 E6 主文档 §3.3 与本文件 §1.8 表 A，§1.3 两段配方表里没有，容易被读成「两段 loss 不同」或「深度权重是 RGB 的 1000 倍」 |
 §1.5 加决策记录「A 段只开深度 loss、关闭 RGB：不采纳」，四条理由 + 动机不成立 + 有约束版本的前提 | 峰哥问为何不考虑 A 段关 RGB。WorkBuddy 分析基本正确；codex 核对后修正一处：opacity 正则对 100% 的步无条件生效（`model.py:975`），不只是无深度的 20% 步；「B 段接不回来」标为推测 |
| 2026-12-23（配比定稿） | §1.1 表改为「场景类型 / 深度质量 / A 段 / B 段」四列并写入配比原则；A 段 Hypersim 25 / UE 20 / G-Objaverse 15 / BlendedMVS 10 / WildRGB-D 10 / DL3DV 20（深度样本 80%，曝光 48K）；B 段 DL3DV 70 / UE 15 / 锚 15（深度样本 30%，曝光 18K）；**更正「UE 无域代价」为「合成域、域代价未测」**；两指标表、域代价预算表、§0 / §1.3 / §1.5 / §1.7 / §1.8 / §4 / §5 / §6 / §7 同步 | 峰哥定：A 段按深度质量加权（域代价由 B 段洗掉），B 段按产品域加权；UE 是合成域，与 DL3DV 不同域，B 段不超配 |
| 2026-12-23（G-Objaverse 核实） | §1.1 G-Objaverse 行改为「✅ 可用，配比待定」；§1.2 行更新格式与尺度；§1.4 新增 ⑧（Blender→OpenCV 相机、z→dist、RGBA 合成、d_n≈0.45 提示）；DATASETS.md §6d 同步 | 峰哥告知 Human-Shape 子集 10,324 物体已到 H100。只读抽样 30 物体：`_nd.exr` ch3 为 z 深度，深度中位 1.28–1.87、相机距离 1.51–1.96、比值 0.94，跨物体一致的规范化单位。配比需峰哥定（五源已满 100%） |
| 2026-12-23（BlendedMVS 核实） | §1.1 BlendedMVS 行由「❌ 尺度待核实」改为「✅ 可用」；§1.2 行更新格式与状态；§1.4 新增 ⑦（非米制但场景内自洽，E6 基线相对损失可直接用，相机解析口径）；§7.4 关闭 | 峰哥告知 BlendedMVS 下载完成。只读登录 H100 实测 plus 前 40 场景：PFM float32、深度中位 0.87–242、基线 0.45–875、深度/基线中位 0.79。顺带发现 `data/base` 为空，DATASETS.md 已更正 |
| 2026-12-23（调研评审） | §1.5 订正冻结几何的否决理由（GeometryExpert 只管相机，深度在 AppearanceExpert 内共享 backbone）；B 段变体改为「token 冻结、解码器含 depth 列可训」，删「深度列置零 lr」的自相矛盾写法；§1.6 加 V1（RGB 侧 detach 位置通路）为 5K 冒烟候选，附两条 xyz 分离的实现约束与 91 号判据 | 评审 `DEPTH_SUPERVISION_SURVEY.md`：其 §6.2 源码核实正确（model.py:104-111 / 12d L161），采纳；V3「深度也不能学」与「只训解码器」自相矛盾，订正；V1 漏写「无深度样本几何梯度归零」的风险，补判据。调研文档的其余错误见其文末「评审修正」 |
| 2026-12-23（评审小修） | §7.11 补 opacity 验证成本（71 号在两个已有 ckpt 上各跑一次，无训练）；§1.7 表 A Lyra 行口径闭环（median 中心化 = scale-invariant 前半步，是否除 MAD 待核实） | WorkBuddy 两条小建议：避免读者误以为要重训；调研文档两处口径其实不矛盾，统一表述 |
| 2026-12-23（UE 深度更正） | §1.1 UE 行改为深度源（24-bit 毫米 z 深度）；深度样本占比 A 45→60% / B 15→40%，两指标表加「产品域深度」行；曝光 A 36K + B 24K = 60K（追平 E6-1），分源含金量加 UE 24K；§1.2 / §1.3 / §1.5 / §1.7 / §1.8（B 段相对强度 30%→80%）/ §5 / §6 / §7.1 / §7.8 同步；§2 UE 深度事实更正 | 峰哥更正：UE 深度是无损 24-bit 度量值，可直接用。此前 §2「8-bit 三通道彩色化、无米制」是误读——32,913 个不同值正是 24-bit 打包的表现；DATASETS.md §3 与 ADAPT_UE_PORTRAIT_448.md §6.3 已有正确解码口径 |
| 2026-12-22 深夜（权重） | 新增 §1.8（标定链核对 / DEPTH_W=300 对照不跑 / d_n 口径澄清 / B 段锚相对强度 30% 与旋钮换算）；§1.4 ⑥ 加 d_n 定义；§6 闸门 2 退路改为提高深度相对强度（w 优先），删「lr 5e-6→3e-6」 | 峰哥要求核对 WorkBuddy 的权重分析。修正：d_n 全文只有一个定义，原文漏乘 scale_f（Hypersim 0.002–0.01 应为 0.1–0.55）；lr 同等缩放两侧，不能乘进深度相对强度（15% 应为 30%）；回塌对策应是提高深度强度；「梯度范数标定是原创」改为「过程入档可复现」 |
| 2026-12-22 深夜（配比指标） | §1.1 加「合成域占比 vs 真实深度占比」拆分表、域代价预算表（注明两个实测点的时长/腐蚀口径差异、低占比段斜率）、分源曝光含金量（Hypersim 19.5K / WildRGB-D 16.5K）与分源判据的正确归属；§1.4 ④ 噪声理由改为量级论证；§7.10 加留出 WildRGB-D 子集评测 | 峰哥要求核对 WorkBuddy 的配比分析。核心采纳：两个指标拆开，暴露「升 WildRGB-D 不付域代价」的路径。修正：原文用对冲前的旧配比（曝光拆分数字反了）；WildRGB-D「无域偏移」是未测断言；噪声论证靠量级而非归一化；「DL3DV 一致性 = 真实源贡献」归因错位（E6-1 仅 Hypersim 即改善 32%）；剂量两点口径不同，7.5% 预算改 −0.15～−0.20 |
| 2026-12-22 深夜（口径表） | 新增 §1.7「深度权重与归一化口径」：表 A（λ 跨 5 个数量级的来源，修正 DET-GS / Gesplat / Lyra / E6 四行）+ 多源「分母问题」逐条核对 + 表 B 不借鉴清单（修正冻结几何与渲染深度两条，新增 patch 双尺度归一化）；§7.5 改写 | 峰哥要求核对 WorkBuddy 两张表。核心修正：E6 损失在基线相对空间，L1 梯度量级与深度无关，两源差异来自 sigmoid 工作点（82 号已覆盖）；DET-GS patch 双尺度不保留米制尺度，所解决的问题在 E6 不存在 |
| 2026-12-22 深夜（评审表） | §1.5 加「业界对几何回塌的处理及适用性」表（InfiniSplat 冻结几何 / B 段冻结 backbone 候选 / SHARP / opacity 诊断 / E6-2 实际方案）+ 修正记录 | 峰哥要求核对 WorkBuddy 的三行表并入档。修正两处适用性判断：冻结几何的不可行原因是「无独立几何分支」而非「续训」；opacity 诊断降为辅助读数。补一条结构性退路（冻结 backbone 只训解码器，候选） |
| 2026-12-22 深夜（评审） | WorkBuddy 三条建议的处理：① A 段 WildRGB-D 25→20 / Hypersim 20→25（审计后恢复），§1.4 ④ 改为「先审计不先筛」，不采纳平面拟合筛点与 AnySplat 30% 筛选；② 闸门 1 改为 A20/40/60K 趋势判据，「曝光不足」分支前移到 A 段，§1.1 删掉「D40K 证明收敛快」的反向依据；③ opacity 作闸门 2 辅助读数（不作判据，先在 E6-1 ckpt 验证）；DET-GS 误差容忍带不采纳 | 峰哥要求逐条分析：采纳的注明理由，不采纳的写清结论以免重复讨论。核心事实：E6-pure 只有 40K/80K/120K 三个评测点，「收敛快」无实测；E6 瓶颈不在标签噪声而在边缘混合与精度上限；E3 的 opacity 关着是结构性的 |
| 2026-12-25（编号变更） | 原 E6-3（Chamfer 匹配）**取消编号、并入 E6-2-A3**；原 E6-4（深度梯度正则）改号 **E6-3**（文档 `E6_3_DEPTH_GRAD.md`）。`EXPERIMENTS.md` 索引同步：删原 E6-3 行、A3 加 Chamfer、新增 E6-2-B 行、E6-4→E6-3 | 峰哥定：Chamfer 未落入 E6-2-A2（r0 两臂都是 pixel L1），而 E6-2-A3 原本只改数据集、改动量太小，故合并 |
| 2026-12-25（B 段定稿） | ① §1.3 加「深度监督口径（像素级）」标注块；② B 段拆为 **E6-2-B1**（从 A1 起）/ **E6-2-B2**（从 A2 起，**颜色列零初始化**），§0 表、§1.3 表、§1.5 A2 设计、§5 闸门 2 同步；③ **V1 由候选改为 B1 / B2 默认**（A 段不开），§1.6 补实现约束（两条 xyz、`opacity_precompute` 用 detach 版重算、200 步梯度自检），闸门 2 / §1.8 表 D 的读法随之改为「先查 detach 再谈锚强度」；`EXPERIMENTS.md` 索引拆 B1 / B2 两行 | 峰哥定：深度是像素级要标注出来；B2 用颜色列零初始化避免 RGB 起步高 bias；B1 / B2 都 detach，不许动几何；文档与索引里 B1 / B2 分开写，不合并成 B |
| 2026-12-26（B2 口径 A 定稿） | §4 B 段清单命令改为三源（DL3DV 70 / UE 15 / Hypersim 7.5，归一化 75.7 / 16.2 / 8.1、深度样本 24.3%，`E6_2_DEPTH_W=1500`），并注明 dl3dv_train_2k.txt 的 `/data/sata` 前缀须转 `/share_data`；§1.1 缺位处置即此配比 | 峰哥定：B2 按现行口径 A 跑（V1 + 颜色零初始化 + B 清单含 UE/锚，几何由深度锚推动、不冻结）；UE 已到位（416 行，23i 深度含 z→dist），WildRGB-D 未到位 |
| 2026-12-26（B2 顺序） | §1.5 去掉「A2 不劣于 A1 才跑 B2」的前置判据：B2 不等 A1，A2 60K 后直接进 B2；A1 / B1 推迟到 B2 之后，两条线无先后依赖；A2-60K 评测降为记录 / 事后归因；`EXPERIMENTS.md` B1 / B2 状态列同步 | 峰哥定：先把 B2 跑完，再跑 A1 和 B1，两条线不要先后关系 |
| 2026-12-22 深夜（补） | 新增 §1.6「Chamfer 并入条件与 5K 判据」与附录 A（整合自原 E6-3 文档）；删除 `ABLATION_448_P8_GPP64_DEPTH_SUPERVISION_3_CHAMFER.md`；§1.5 / §6 / §7 的 E6-3 引用改向 | 峰哥决定：Chamfer 若确认有利直接并入 E6-2，不单独做 120K 消融。确认方式 = 200 步梯度标定 + 5K 步 pixel L1 vs Chamfer 对照（四项判据）；A 段前 2K 步保留 pixel L1 以应对坍缩起点 |
| 2026-12-22 深夜 | **v3：改为分两段训练**。§1.1 配比表改为 A 段 / 退路 / B 段三列；§1.3 改为两段训练配方（A 1e-5/60K，B 5e-6/60K，B 带 15% 深度锚）；新增 §1.5 训练方式取舍；§3 混淆、§4 两份清单命令、§5 两道闸门、§6 决策树、§7 开放问题同步；标题同步 | 峰哥评估「混训 vs 分步」后决定：没有时间跑两次，直接分步。分步的收益是最终分布落在产品域、合成数据被 B 段洗掉；风险是 B 段几何回塌，靠锚 + 低 lr + 71 号监控 |
| 2026-12-22 晚 | §1 改为 v2 多数据集混训（§1.0 保留 v1；新增 §1.1 配比表、§1.2 数据现状、§1.3 分阶段、§1.4 转换侧改动）；§3 混淆说明、§4 清单命令、§6 决策树、§7 开放问题同步 | 峰哥提议参考同事配比（DL3DV 36 / MVHumanNet++ 20 / G-Objaverse 18 / WildRGB-D 12 / Hypersim 8 / BlendedMVS 6）加入开源数据集；按 H100 数据可得性分阶段，拿不到的份额由 DL3DV 暂代 |
| 2026-12-22 | 初版 v1（DL3DV 50 / Hypersim 25 / UE 25） | E6-1 掉点归因于合成域，降占比并补人像域 |

---

## 附录 A · Chamfer 匹配实现要点（整合自原 E6-3 方案，2026-12-22；该编号 2026-12-25 取消、并入 E6-2-A3；启动条件见 §1.6）

> 来源：WorkBuddy 2026-12-22 对 PM-Loss（arXiv 2506.05327v1，3DV 2026）的调研 + codex 评审更正；
> 文献综述见 E6 主文档 §11.3 B 类。

### A.1 机制：为什么 3D 最近邻能绕开掩码

逐像素 L1 要求「像素 (u,v) 的 dist = 像素 (u,v) 的 GT 深度」。RGB 用 LANCZOS 缩放（混合多个源像素）、
深度用 NEAREST（取单一源像素），边缘像素的 RGB 是混合色、深度标签只对应其中一种成分——语义错配，
只能靠腐蚀剔除，这是 E6 §11.2 细长物体问题的根源。3D 最近邻只要求「高斯中心离 GT 表面点云最近」：
边缘像素的高斯匹配到隔壁像素的 GT 点完全合法，**不需要判断像素该不该掩**，腐蚀应整体关闭。

> ⚠️ **`depth_erode_px: 0` 不是零掩码**（2026-12-23 WorkBuddy 核补丁发现）。`2xplat_exp448_depth_erosion2.patch:40-52` 的循环是
> `for _s in range(1 + max(0, _n_px))`，`_n_px=0` 时仍跑 `_s=0` 这一轮，把边缘**远侧那一格**标进 `big` 后从 valid 剔除——
> 即「单侧 1 px、不向背景扩」，比默认值 1 少的只是向背景方向再扩的那一排。要真正零掩码，须加分支：`_n_px < 0` 时跳过整个
> `if v_t.any()` 块（建议新补丁 `2xplat_exp448_depth_erosion3.patch`，标记 `[exp448-depth-erosion3]`，附录 A.4）。
> 补丁落地前，Chamfer 冒烟里两边都带远侧 1 px 剔除，只能测「匹配方式」的差，测不出「零掩码」这条收益。

**不搬的部分**：PM-Loss 的点图伪真值与 Umeyama 对齐在 E6 上都是降级或无用（E6 有米制 GT、位姿同源）；
唯一有价值的是「3D 最近邻重新匹配」机制。

### A.2 三条口径更正（源码核实）

1. **不存在 target 视角高斯。** `predict_gaussians` 只在 10 个输入视角上运行一次，每个输入像素一个高斯
   （10 × 200,704 ≈ 201 万），target 视角用同一批高斯渲染。Chamfer 的跨视角增量是：GT 点云由**全部输入
   视角**的 GT 深度反投影而成，视角 j 的高斯可匹配到视角 k 的 GT 点——逐像素 L1 做不到。
2. **Chamfer 不解决 sigmoid 低斜率区。** 梯度仍经 `xyz = ray_o + dist·ray_d`，`∂dist/∂logit = 500·σ′`
   原样存在（E6 §3.3）；量级由 weight 处理，冒烟重标。
3. **细长物体收益相对现状有限。** E6-mix2 已是单侧 1 px 腐蚀，细长物体已保留。Chamfer 的边际收益 =
   去掉背景侧 1 px 与腐蚀超参、获得跨视角匹配；判据是「背景侧边缘与跨视角一致性是否优于 pixel L1」。

### A.3 GT 点云与匹配实现（成本控制的关键）

对每个样本的每个输入视角 j、每个有效像素 (u,v)：`p = o_j + d_j,u,v · r_j,u,v`，d = GT 深度 × scale_f
（归一化场景单位），o_j 为归一化后的光心，r 为单位射线——**必须与模型 `_compute_offset_rays`
（model.py:580-621）同源**（同一内参缩放、同一 sub-cell 网格）。有效点判据沿用 E6：
`depth_valid & gt>0 & isfinite & gt<0.95·max_dist`；`nan_to_num` 保留。腐蚀整体关闭：`depth_erode_px: -1`（需补丁分支；
现有补丁写 0 仍剔远侧 1 px，见 A.1 注）。

全量 Chamfer 201 万 × 201 万不可行；PM-Loss 45.9 万点单向 Chamfer 为 64.1 ms/step，线性外推约 280 ms【待实测】。
利用暖启后的先验（高斯通常离正确位置几个像素内）：

- 每个高斯只在**本视角 ±k 像素（k=4–8）邻域内的 GT 点**里找最近邻——细长物体的 GT 点就在邻域里；
- 再加 **5k 个全局下采样 GT 点**作候选，兜住远离表面的 floater；
- 代价从数百毫秒降到毫秒级；显存增量可忽略（不引入点图模型）。

⚠️ A 段起点是 depth_collapse，该先验在最初几 K 步不成立——处理见 §1.6（前 2K 步 pixel L1）。

### A.4 损失与改动清单（沿用 E6 分工：官方仓只改数据路径，模型侧走 finesplat 子类）

**L1 形式的单向 Chamfer**：`L = (1/N) Σ_μ min_p ‖μ − p‖ / max_dist`，μ 遍历预测高斯中心，p 遍历候选
GT 点；除以 `max_dist` 一次，保持与 E6 的 weight 框架可比。

- 为什么 L1 而不是 PM-Loss 的平方 L2：平方 L2 的梯度随距离线性增长，离群高斯（floater、暖启初期的
  错位高斯）会主导梯度；E6 的 weight 体系基于 L1。平方 L2 作为后续可选消融。
- 为什么单向（预测 → GT）：双向会给「GT 点附近没有高斯」加约束，可能与 RGB loss 的 opacity 需求打架；
  第一轮只做单向。
- weight 不沿用 1000：匹配方式变了梯度量级不同，按 200 步冒烟的梯度范数重标（Chamfer 梯度 ≈ RGB 的 0.1–0.4 倍）。

| 层 | 文件 | 改动 |
|---|---|---|
| 模型 | `finesplat/12d_register_depth_supervision_model.py` | 新增 `chamfer_depth_supervision()`；`recover_dist_map` 保留（评测仍需 dist MAE）；`depth_match_mode` 开关，默认 `pixel_l1`；`depth_chamfer_switch_step`（A 段前 N 步用 pixel L1） |
| 数据补丁 | `finesplat/patches/2xplat_exp448_depth_erosion3.patch`（**新增**） | `dynamic_dataset.py` 腐蚀块加 `_n_px < 0 → 跳过整块` 分支，标记 `[exp448-depth-erosion3]`；缺键 / 0 / 1 行为不变。落地时 `canada_h100/60_e8_prepare.sh` 与 `70_e6_2_prepare.sh` 的标记清单同步加一行 |
| 配置 | `configs/stage1/exp448_p8_gpp64_depth_supervision.yaml` | `data.depth_match_mode: pixel_l1 \| chamfer_3d`；chamfer 模式下 `depth_erode_px: -1`（真零掩码，需上面的补丁）；`training.depth_chamfer_weight`、`training.depth_chamfer_switch_step` |
| 自检 | 12d 自检 | 单高斯解析用例（已知偏移 → 最近邻距离精确）、GT 点云与 `recover_dist_map` 口径对拍、NaN 处理、切换步前后 loss 有限 |
| 断言 | `01g_check_exp448_2xplat_config.py` | 新键成对断言（12.6 同款） |
| GT 点云 | — | 无需新增数据：由已有 `input_depth` + 位姿现算（数据侧只需上面那一个「零掩码分支」补丁） |

### A.5 失败形态与退路

| 失败形态 | 诊断 | 退路 |
|---|---|---|
| target 深度 MAE 与 pixel L1 持平 | 跨视角匹配无额外收益 | Chamfer 路线关闭，E6-2 保持 pixel L1 |
| 输入 MAE 降、target 不降 | 仍学成逐视角回归 | 检查全局候选是否生效；试双向 Chamfer |
| 梯度失控 / NaN | 离群高斯、NaN 点 | 全局候选截断、`ignore_large_loss` |
| s/step 增量不可接受 | 邻域窗口过大 | 缩小 k；下采样预测点 |
| DL3DV PSNR 明显掉 | 遗忘 | B 段已是产品域 85%，若仍掉则降 weight |

### A.6 论文数字速查（PM-Loss）

| 项 | 值 | 出处 |
|---|---|---|
| 外推增益 | DepthSplat +2.31 / +2.05 dB（DL3DV / RE10K） | Table 1 |
| 内插增益 | DepthSplat +0.81 / MVSplat +0.22 dB | 附录 Table A |
| 3D NN vs 2D（DTU 2-view） | 0.106 vs 0.114；Acc 0.232 vs 0.254 | Table 3 |
| 耗时 @458,752 点 | Chamfer 64.1 ms + Umeyama 0.9 ms | Table 5 |
| 对齐 | Umeyama 0.9 ms vs ICP 238.3 ms（265×） | Table 6 |
| 显存 | 在线 VGGT +6.09 GB；离线点图 +0.96 GB | Table 7 / B |
| λ_PM | 0.005 | `config/loss/pcd.yaml` |

订正旧口径：E6 主文档 §11.3 曾写「PM-Loss 显存 51.79→57.88 GB，E6 推理 22 GB 在 3090 上直接 OOM」——
那是拿 PM-Loss 训练显存与 E6 推理显存相比，口径不同；E6 训练在 B200（峰值 131.6 GiB，余量约 60 GB），
且 Chamfer 不引入点图模型，「OOM」推论不成立。
