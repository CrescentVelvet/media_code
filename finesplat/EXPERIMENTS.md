# EXPERIMENTS — FineSplat 复现记录

按日期倒序。所有数字都标了口径；**没跑过的就写「未跑」，不填估计值**。

> **E6-2 r0 进度（2026-12-28）**　B3、[B4](E6_2_B4_COLOR_ONLY_FROM_A1.md) 均实现严格冻结。B4 比 A1 的 DL3DV 留出只高 0.0048 dB，仍低于 E8 0.6812 dB。保留 E8 作画质基线、A1 作几何起点。B1 60K 已评（[91c](91c_eval_b1.py)，2026-12-29）：选 4K，DL3DV 留出 24.41 dB，低于 A1 1.11 dB，8K/60K 更低；不替换任何臂。[B5 方案](E6_2_B5_COLOR_ONLY_FIXED_ARCH.md)不改结构，首组为 B5a，未训练。见 [当前路线图](E6_2_TWO_STAGE_TRAINING.md)。
>
> **[E6-2-A4 人脸几何](E6_2_A4_FACE_GEOMETRY.md)** 与 A2 同从 E8-1-A1 50K EMA 起训。固定 S1/S2，五源深度训练 60K，只更新 S3（含输入适配）、DPT 和几何头。DL3DV 仅评测。冻结验证见 §3.3，图像域遗忘见 §4.5，WorkBuddy 指令见 §9。
>
> **[E6-2-A5 六源联合精修](E6_2_A5_DATA_DRIVEN_REFINEMENT.md#L361)**　60K 和三域快评已完成，50K→60K 基本平台。已选 A5 60K EMA 作为 A6 起点，保留[实拍细节](E6_2_A5_DATA_DRIVEN_REFINEMENT.md#a5-case25)和墙地离面风险。
>
> **[E6-2-A6 独立 60K 对照](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-long) · 2027-01-01**　用户确认从 A5 60K EMA 重新起训，沿用原标定、七源清单与验收标准。[H100 准备通过，8 卡作业 134304641 已启动](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-long-h100)。
>
> **[E6-2-A6 独立 60K 七档评测与最终复盘](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-long-final) · 2027-01-02**　作业 134304641 完成（32/32 checkpoint，20K 重排恢复连续，七源比例精确）。七档 EMA-only 权重已下载并核对 SHA256；H100 21/21 个开发评测任务（strict ok、0 失败）、海思 34 例 × 11 模型 160/91/71 与七档 PLY 重建完成。**七档均未通过 §5：墙/地 MAE 仍 +11.3%～+16.3%，墙/地离面贡献持续高于 A5；海思输入 PSNR 60K +0.816 dB、8+2 留出 20K 峰值 +0.372 dB，DL3DV/ScanNet++ 改善，但一致性 AbsRel 始终略差，镜框/手指重影未消除。保留 A5 60K，A6 LONG 60K 仅作研究对照。**

> **[E6-2-A6 七源联合精修 · 5K 综合复盘](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-summary) · 2026-12-31**　已按[第四轮审查](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-review4)完成本地代码修复：`159` 35/35 项、`161 --self-check`、`156` 163-key 同构均通过；CPU 替身走通 `parity`/`all` 主流程，两进程 Gloo 验证异常步全状态不推进，标定生成/消费与 HS/Wild/DL/UE/海思全量门禁及掩码审计回归通过。[H100 启动复核](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-h100-review)已通过单卡探针。[启动问题修复](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-launch-fix)通过本地 35+7 项。[实审与选档](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-real-audit)中 23,600 个训练候选有 85 个被拒，HS 固定窗有效墙地 71/75，ScanNet++ 配对 100/100 但发现异常位姿。A5 60K 人物覆盖与深度改善，墙地离面贡献较 A2 升高。[数据修复与复核](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-integrity)本地 35+7+7 项通过，原 85 例仍有至少 61 例缺合格来源，补充窗仅作诊断。2026-12-31 已确认[按合格场景推进](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-available)，七源比例不变。[5K 开发评测](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-5k)完成。海思输入 +0.562 dB、真实留出 +0.317 dB，输入和插值低 α 面积均缩小。镜框与手指重影仍在，表盘未改善，墙地 MAE 连续两档越线，停在 5K。
>
> **[E6-2-A7 分阶段重学颜色](E6_2_A7_PROGRESSIVE_SH.md) · 2027-01-02**　[八卡 SH0 在 15K 触发停训](E6_2_A7_PROGRESSIVE_SH.md#a7-sh0-review)。从[正式 5K](E6_2_A7_PROGRESSIVE_SH.md#a7-sh0-5k)恢复，保持 [Wild 46 类](E6_2_A7_PROGRESSIVE_SH.md#a7-wild46)与[三系数](E6_2_A7_PROGRESSIVE_SH.md#a7-sh0-1k)不变。HS / DL 留出回升 1.12 / 0.95 dB，仍低于 A5 1.47 / 0.84 dB。墙地覆盖低于 A5 11.85 / 24.66 个百分点。海思输入和中点低 α 面积连续扩大，七个人物框仍低于 A5 和 A6。判定 `ROLLBACK`，无合格历史档，未解锁 SH1。
>
> **[E6-2-A8 真实表面可见贡献与跨视角联合精修](E6_2_A8_SURFACE_CONTRIBUTION.md) · 2027-01-01 [第四轮方案修订](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-review4)**　[原 A6 5K 逐例复算](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-evidence4)中，墙 72/72、地 71/71 均满足平均 α 不降且 α<0.99 面积不增，仍有墙 51/72、地 49/71 的 MAE 比 A5 高逾 5%。新增 2 项 P0、4 项 P1，优先核验可靠平面上的 ED 与双向匹配、HS 训练墙地和原随机背景的掩码隔离。[A8 首版代码](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-code)已做本地反例、双 worker 和双进程 Gloo 检查，[第一轮代码审查 5 P0、7 P1 修复](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-fix1)已做本地回归。[第二轮代码修复](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-fix2)补了局部跨层泄漏、双机位光栅、标定证据、回滚及资源预检，59 项本地通过。[第三轮代码修复](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-fix3)处理 5 P0、5 P1，CPU 73 项及本机 3090 原生 CUDA 5 项通过。[第四轮代码修复](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-fix4)对齐原生贡献集合及透射率，核验标注、两类 B 表、Q25、八卡资源证据与恢复状态。原 78 项加 10 项本地通过。真实标注及 H100 八卡待验，交独立复审。未锁系数、未训练。
>
> **[E6-5 双前向](E6_5_DUAL_FORWARD.md) 当前推进 [E6-5-5](E6_5_5_DPT_S3.md) 200 步短测及监督诊断。** E6-5-3 选中 10K，相对 E6-5-2 8K 的 DL3DV 留出 +0.0153 dB、海思 self704 +0.0189 dB、heldout82 −0.0079 dB，暂不替换 E8。

## E 编号与方案文档索引

文件名沿用 `E6_2_B4` 的写法，下划线对应编号中的连字符。E0-1、E0-2 是两份早期方案的归档编号。E1 至 E3 共用一份文档，E6-5 总方案收录前两组结果和全系列路线，E6-5-3 单列实施方案。E9、E10 的子实验各按系列合卷。既有训练产物目录名保持不变。

状态图例：✅ 已闭合 / 已出结论　🟦 已跑、结论待回填　🟨 方案、待跑　🟪 调研完成、待决策　⏸ 暂停（可续跑）　⬜ 预留 / 等数据，未开跑　❌ 判负归档　🔁 并入其他臂、不单独跑

按实验编号排列。点击「方案文档」列可打开对应方案，预留实验沿用所属系列的文档。

| 编号 | 主题 | 配方 / 改动 | 状态与结论 | 方案文档 |
|---|---|---|---|---|
| E0-1 | 早期 gpp16 + SH1 | 224² / p4，在 1-b 基础上取消高斯降采样 | ⬜ 早期方案归档，未据此判定训练结果 | [E0_1_GPP16_SH1.md](E0_1_GPP16_SH1.md) |
| E0-2（第一轮） | 448² / p8 / gpp64 改线 | MVP₁ → 2Xplat TwoExpert（KC 薄壳），448² 自重建 | ✅ 已闭合 | [E0_2_448_P8_GPP64.md](E0_2_448_P8_GPP64.md) |
| E1 | lr 1e-5 + warmup 2000 | 只改优化参数 | ✅ 已闭合 | [E1_E2_E3_TRAINING_CONTROLS.md](E1_E2_E3_TRAINING_CONTROLS.md) |
| E2 | target random 采样 | lr 2e-5 + warmup 2000 + random target | ✅ 已闭合；E3 跑完，C80K 最佳，为后续各臂暖启起点 | [E1_E2_E3_TRAINING_CONTROLS.md](E1_E2_E3_TRAINING_CONTROLS.md) |
| E3 | lr 1e-5 + warmup 2000 + random target | E1 + random target | ✅ 已闭合；85K 跑完，C80K 最佳，为后续各臂暖启起点 | [E1_E2_E3_TRAINING_CONTROLS.md](E1_E2_E3_TRAINING_CONTROLS.md) |
| E4 | 网络加深 ×3（42 层） | 6 / 12 / 24 层，from scratch 120K | ❌ 判负归档（海思 B004 −0.19 dB） | [E4_DEPTH3X.md](E4_DEPTH3X.md) |
| E5 | 三级联 CascadeTwoExpert | 3×14 层，E3 C80K + 迁移产物 + proj 随机 | ✅ 已出结论、归档（2026-12-26 回填；704² self 34 例）：E5 23.689 vs E3/B003 23.543，**+0.146 dB**（33/34 胜，CI95 [0.105, 0.188]，显著）；对海思 −0.90、对 fs448 −0.09（CI 跨零）。**未达 +0.3 dB 主判定阈值**（CASCADE §6）；heldout（17 号）与 E4 一样未评。横向：级联（E5）> 加深（E4 40K 23.352），但增益小、代价 ≈2.3× s/step【推测】，不进产品配方 | [E5_CASCADE.md](E5_CASCADE.md) §0 |
| E6-1 | GT 深度监督（距离 L1，仅输入视角） | Hypersim 米制 GT，w=1000，单侧腐蚀 1 px；纯臂 → DL3DV + Hypersim 各半混合臂 | ✅ 已出结论：几何改善（target 深度 −33%），海思自一致 −1.01 dB（见 2026-12-18 / 12-22 条目） | [E6_1_DEPTH_SUPERVISION.md](E6_1_DEPTH_SUPERVISION.md) |
| E6-2-A1 | 四源联合训练（r0 主方案） | E8-1-A1 50K 起，768²/p8/gpp16，深度 L1 + RGB + perceptual + opacity 正则，深度样本约 71.4%，w=1000 | ✅ 已评：DL3DV 留出 25.52（−0.69 dB vs E8），Hypersim +0.22（n.s.）；留出深度 MAE −0.57 m、漂浮点 −0.11、覆盖率不变，**几何收益成立**。见 2026-12-28 B3 结果条目 | [E6_2_TWO_STAGE_TRAINING.md](E6_2_TWO_STAGE_TRAINING.md) |
| E6-2-A2 | 四源仅深度（r0 对照） | 同 A1 起点、清单、学习率，关闭 RGB、perceptual 和 opacity 正则 | ✅ 已评：输入 MAE 最低（0.556 m）但留出覆盖率 0.944 → 0.808，留出 MAE 下降不成立为改善；DL3DV 留出 16.01（−10.20 dB） | [E6_2_TWO_STAGE_TRAINING.md](E6_2_TWO_STAGE_TRAINING.md) §1.5 |
| E6-2-A3 | 六源数据驱动联合训练，单前向 | 从 E8 50K 按 A1 配方训 60K。Hypersim / UE / G-Objaverse / BlendedMVS / WildRGB-D / DL3DV = 25 / 20 / 15 / 10 / 10 / 20。首轮沿用输入距离 L1，Chamfer 仅保留为可选项 | ⬜ 原 A4-5 并入此处。待六源与身份隔离验收，对照 A1 | [路线图](E6_2_TWO_STAGE_TRAINING.md) |
| **E6-2-A4** | **冻结 S1/S2，五源人脸几何** | E8-1-A1 50K EMA 起，60K。Hypersim / UE / G-Objaverse / BlendedMVS / WildRGB-D = 31.25 / 25 / 18.75 / 12.5 / 12.5。只训练 S3（含输入适配）、DPT、几何头，SH 行固定 | 🟨 开发基线 `134296815` 完成 225 条。短测 `134300334` 完成 200 步，冻结与独立重载通过。201 步固定梯度回放完全一致，独立反向相对差 0.246%。八卡 `134304153`、`134304965` 定位渲染、DPT 上采样和 S3 注意力反向差异。修复首次渲染加载 Rich 的随机消耗后，八卡复验 `134322815` 通过。正式 60K `134327822` 已独立起训，8 卡预检及首步冻结同步通过，前 200 步五源共 1,600 个样本，运行中 | [运行证据](E6_2_A4_FACE_GEOMETRY.md#8-回填表) |
| **E6-2-A5** | **A2 暖启，六源联合精修，双向 Chamfer** | A2 60K EMA 只载权重，网络不改，优化器 / 调度器 / 步数从零。六源 25 / 20 / 15 / 10 / 10 / 20。RGB 全开，五源保留输入距离、加目标渲染深度、alpha 覆盖与可见表面双向 Chamfer，DL3DV 不造伪深度 | 🟦 已完成 60K 和三域快评，50K / 60K 待人物、墙地与实拍同窗选档 | [最终快评](E6_2_A5_DATA_DRIVEN_REFINEMENT.md#L361) · [实拍诊断](E6_2_A5_DATA_DRIVEN_REFINEMENT.md#a5-case25) · [评测与决策](E6_2_A5_DATA_DRIVEN_REFINEMENT.md#a5-eval) |
| **E6-2-A6** | **七源联合精修，输入细节与新视角覆盖** | A5 60K EMA，10 输入 + 5 新视角 RGB 分组 0.6 / 0.4。六个深度源 65%（含 ScanNet++ 10%、Wild 三类 5%）做 GT 可见性，可靠表面 α 0.98、局部随机背景，DL3DV 35% 用停止梯度 α 软权重 | [H100 实测](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-gpu-start)通过 23,534 例，零步对拍最大差 0，32 窗标定通过。[8 卡 200 步预检通过](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-short)，[2K 海思](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-requeue)输入 +0.307 dB，4,104 步取数失败。[奇异位姿和 4K 恢复修复](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-4104)通过，134288693 到 5K。[五域及海思评测](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-5k)海思输入 +0.562 dB，输入 α<0.99 面积 37.34% → 24.10%，镜框与手指重影仍在，墙地 MAE +15.18% / +16.29%，原曲线停在 5K。[独立 60K](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-long-h100) 准备通过，8 卡作业 134304641 已启动 | [画质、透明、重影与几何复盘](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-summary) · [第四轮记录](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-round4-fix) · [原始审查](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-review4) |
| **E6-2-A7** | **A2 清色，SH0 → SH1** | A2-60K EMA 清零 192 行颜色，保留 176 行几何与可见性。前 1K 只训 DC，局部随机背景、无显式 α 损失、颜色用 2 tanh | 🟨 [SH0 15K 提前停训](E6_2_A7_PROGRESSIVE_SH.md#a7-sh0-review)，低 α 面积与大半径贡献连续上升，无安全档 | [方案](E6_2_A7_PROGRESSIVE_SH.md#a7-plan) · [数据](E6_2_A7_PROGRESSIVE_SH.md#a7-wild46) · [复审](E6_2_A7_PROGRESSIVE_SH.md#a7-review2) |
| **E6-2-A8** | **真实表面可见贡献与跨视角联合精修** | A5 60K EMA，保留 10+5、SH1 和部署。可信覆盖兼顾同层质量、离面纠偏、跨来源定位及边缘邻域。平面区修正训练 ED，双向 Chamfer 锁定原射线，原始评测不变 | Hypersim 20%、DL3DV 30%、WildRGB-D 46 类共 5%。七源 44,350 例待复验，单组 20K，2K 查趋势，5K 停评。[第四轮代码修复，CPU/Gloo 78 项与 3090 CUDA 10 项通过，待独立复审、真实标注与 H100 验证](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-fix4)，未标定、未训练 | [设计](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-loss) · [标定](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-calib) · [T1–T43](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-tests) · [实测与反例](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-evidence4) · [配方](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-data) · [验收](E6_2_A8_SURFACE_CONTRIBUTION.md#a8-gates) |
| **E6-2-B1** | A1 起，保留颜色行，主干可训 | V1 开，lr 5e-6，warmup 1000，深度权重 1500，60K | ✅ 60K 训完（134243610）；91c 选档 **4K**：DL3DV / Hypersim 留出 24.41 / 18.94，低于 A1（25.52 / 19.20）1.11 / 0.26 dB；8K 22.22、60K 17.12，越训越差，不替换 | [E6_2_TWO_STAGE_TRAINING.md](E6_2_TWO_STAGE_TRAINING.md) §1.3 |
| **E6-2-B2** | A2 起，颜色行清零，主干可训 | V1 开，lr 5e-6，warmup 1000，深度权重 1500，60K | ✅ 4K → 60K 的 DL3DV 留出 21.12 → 16.86，Hypersim 17.16 → 18.40，几何也有变化 | [E6_2_TWO_STAGE_TRAINING.md](E6_2_TWO_STAGE_TRAINING.md) §1.1 实况 |
| **E6-2-B3** | A2 起，冻结几何，保留颜色初值 | 只训 192 行 SH 颜色，lr 1e-4，12K | ✅ 选 10K。相对 A2 留出 +2.76 / +0.83 dB，但覆盖率仍为 0.808 | [结果](E6_2_B3_COLOR_ONLY.md) |
| **E6-2-B4** | A1 起，冻结几何，保留颜色初值 | 同 B3 配方，12K | ✅ 选 8K。相对 A1 留出 +0.0048 / +0.0063 dB，几何不变，未达替换要求 | [结果](E6_2_B4_COLOR_ONLY_FROM_A1.md) |
| E6-2-B5 | 固定 A1 几何和网络结构，调整颜色监督 | 各组从 A1 60K 独立起训。B5a 只去掉 VGG，B5b 用 MSE 和 5+5 视角，B5c 为条件对照 | ⬜ 仅方案，先 B5a，未实现、未训练 | [B5 方案](E6_2_B5_COLOR_ONLY_FIXED_ARCH.md) |
| E6-3 | 深度梯度正则（DepthSplat β 项）—— 靶子 ②：深度连续性 / 边缘平滑 | 在 12d 的 `_add_depth_loss` 里对 `dist_map`（高斯网格）做相邻差分：`β·mean(abs(∂x dist)+abs(∂y dist))`，掩码与 L1 用**同一套**细化 valid（`valid & isfinite & >0 & <0.95·max_dist`），量纲同 ÷max_dist；β 按梯度范数标定（与 `DEPTH_W` 同款，不照搬 DepthSplat 的 20——逆深度空间不可比）；不动模型 / 光栅器 / 数据 | 🟨 方案，待跑（启动条件 = E6-2 闸门 1 通过：先有正确深度再平滑）；先 200 步标定 β → 5K 冒烟（β=0 vs β>0）→ 过则 60K | [E6_3_DEPTH_GRAD.md](E6_3_DEPTH_GRAD.md) |
| E6-4 | token 级深度矩监督（领导建议：像素级 → token 内均值 + 方差） | r0 配方（768² / p8 / gpp16，一个 token = 16 高斯 ↔ 64 GT 像素）上三臂对照：**R 替换**（关像素 L1，token μ / σ 的 L1，÷max_dist 绝对尺度）、**S 补充**（像素 L1 不动 + 仅边缘 token 的方差项）、对照 = E6-2-A1；可选 Rd 在 A2 depth-only 上重复 R。矩权重按梯度范数重标；GT 矩用腐蚀前 valid；E6-3 β=0。新增边缘指标：边缘带 MAE / 边缘带坏点率 / 物体侧边缘召回 | 🟨 方案，未实现（12d 加 `token_moment_loss` + 三模式 + 守卫；自检含「置换不变」用例）；6K 冒烟 ×3 ≈ 4.5 h；R 须边缘指标改善 ≥10% 且像素 MAE 不劣 5%、PSNR 不掉 0.3 dB 才成立；60K 升格以 E6-2 闸门 1 为前置 | [E6_4_DEPTH_TOKEN_MOMENT.md](E6_4_DEPTH_TOKEN_MOMENT.md) |
| **E6-5-1** | 双前向，交叉组合几何与颜色 | E8、A1、A2 同源回放，再做 A1/E8、A2/E8、E8/A1（几何/颜色）。只换 SH，逐高斯核验 | ✅ 已评（2026-12-28）：216 组 0 失败、几何/hook/ED 全 0、同源回放 108/108 逐位、历史 paired 840 项 abs_diff 0。A1/E8 留出 25.42 / 18.86（比 A1 −0.10 / −0.33 dB，3/24、2/12 胜），A2/E8 17.74 / 13.71（+1.73 / +0.50），E8/A1 25.76 / 18.88；B4_8K 参照 25.5248 / 19.2043 与历史一致。海思 34 例全量遗留 | [交叉评测 §3.3](E6_5_DUAL_FORWARD.md) |
| **E6-5-2** | 双前向，固定 A1 几何，训练颜色侧末层卷积 | A1 60K 起，共享至 refinenet1，颜色侧训练独立 output_conv1 和 192 行 SH。12K，对照 E6-2-B4 | ✅ 已评测（2026-12-28，134243963/134244095）：9,634,816 参数；几何/重载/冻结全 0；选中 8K，8K−B4_8K DL3DV +0.0030 / HS +0.0018 dB；未达 0.10 dB 门槛，不替换 E8。§4.5 诊断与海思 34 例（2026-12-29）已完成：60 任务冻结全 0，8K 卷积/SH 行消融、覆盖分区与 dev/train_fit 见文档；海思 self704 +0.0109（34/34）、heldout82 −0.0001（13/34），E8 仍高 1.26 / 0.34 dB | [结果与执行单 §4.3–4.5](E6_5_DUAL_FORWARD.md) |
| **E6-5-3** | 双前向，颜色侧重新学习高分辨率融合 | A1 60K 独立启动，C 训练 refinenet1 + 末卷积 + SH 行，48,437,248 参数（13 张量 / 3 组）。对 E6-5-2 检验纹理与留出增益 | ✅ 已完成（2026-12-30）：短测 134246029、正式 12K 134250668、评测 134254066、海思 34 例。选中 step 10000；相对 E6-5-2 8K：DL3DV 留出 +0.0153 [+0.0097,+0.0210] 22/24、HS −0.0090 [−0.0251,+0.0042] 6/12；海思 self704 +0.0189 32/34、heldout82 −0.0079。未达 0.10 dB，不替换 E8 | [结果 §7](E6_5_3_REFINENET1.md) |
| E6-5-4 | 颜色侧完整 DPT | A1 起，C 训练完整 DPT 和 SH 行，冻结 Transformer。与 E6-5-3 比较其余多尺度融合 | ⬜ 条件对照，未运行 | [路线 §6](E6_5_3_REFINENET1.md) |
| E6-5-5 | 颜色侧完整 DPT + S3 末两层 | A1 起，C 训练完整 DPT、SH 行和 stage3[6、7]。对 E6-5-4 检验末两层贡献 | 🟨 已实现，八卡 200 步短测待验收。正式 12K 未启动 | [执行记录](E6_5_5_DPT_S3.md) |
| E6-5-6 | 颜色侧完整 DPT + S3 全八层 | A1 起，C 训练完整 DPT、SH 行和 stage3[0–7]，冻结 S3 输入适配。对 E6-5-5 检验更早层 | ⬜ 条件预留，未运行 | [路线 §6](E6_5_3_REFINENET1.md) |
| E7 | 随机背景 + alpha_dense_loss | 训练期随机背景 + alpha 饱和先验，E3 C80K 续训 80K | ✅ σ < 0.1 的点在海思 v2 输入视角承担 72.99% 可见权重，不能按 0.1 判为闲置 | [方案](E7_ALPHA_BG.md) · [34 例复核](E7_ALPHA_BG.md#e7-visible) |
| **E7-1** | **表面贡献集中与主贡献高斯不透明度联合训练** | 从 A5 60K EMA 独立起步，六组消融共用 A8 七源配方。Hypersim 20%、DL3DV 30%、WildRGB-D 5% 覆盖全部 46 类，原 30 与新增 430 例分报 | 🟨 2027-01-01 配方已确认，待独立复验清单和标定，未实现、未训练 | [配方与标定](E7_1_SURFACE_OPACITY.md#e71-calibration) · [损失](E7_1_SURFACE_OPACITY.md#e71-loss) · [消融](E7_1_SURFACE_OPACITY.md#e71-ablation) · [验收](E7_1_SURFACE_OPACITY.md#e71-gates) |
| E8-1-A1 | 768² / p8 / gpp16（gpp16 子实验第一臂） | E3 C80K 续训（DL3DV-2K），黄区 B200；实际 bias −2.0 / scale_bias −6.9（§12）；存档 `…_E8-1-A1_6k` / `…_E8-1-A1_6k_20k` | ✅ 已跑 6K / 26K；五方 PPT（2026-12-21）；σ 分布见 §13 | [E8_1_768_P8_GPP16.md](E8_1_768_P8_GPP16.md) |
| E8-1-A2 | 同 E8-1-A1 结构（768² / p8 / gpp16），bias 回到设计值 | 相对 E8-1-A1 只改 `scale_bias −6.9→−5.5137`、`opacity_bias −2.0→+4.0`；蓝区 H100 单段 120K（`canada_h100/60–65`）；存档 `…_E8-1-A2_26k` / `…_E8-1-A2_40k` | ⏸ 2026-12-23 停于 50K 让卡给 E6，ckpt 完整可续（§14）。40K 已评：与 E8-1-A1 26K 同旧位姿 −0.048 dB（CI 跨零），像素 α 0.982 vs 0.999 | [E8_1_768_P8_GPP16.md](E8_1_768_P8_GPP16.md) §14 |
| E8-2 | 768² / p8 / gpp4（位置数同 E8-1，碎片减到 1/4） | 只变 gpp，bias / scale_bias / 步数沿用 E8-1 实际口径，26K 单段；验证每位置碎片数对活高斯比例的独立作用（原设想 gpp8 因完全平方数断言不可行） | 🟨 方案，待跑 | [E8_2_768_P8_GPP4.md](E8_2_768_P8_GPP4.md) |
| E8-3（预留） | 768² / p8 / gpp64 | 对 B003 隔离位置数、对 E8-1 隔离 gpp，一次补齐两条对照（E8-1 文档 §1.3 的 E8b） | ⬜ 预留，未立项 | — |
| E9-1 | 768² 输出 / 448² 几何分支（p8 / gpp64，E3 C80K 冻结）+ 768² 外观分支：特征注入路线（HD-VGGT 式） | 高分辨率卷积特征按高斯源像素采样，与 detach 的 token 拼接过零初始化残差头；渲染器不动。前置诊断（尺度头 768 校准，不编号）→ E9-1；解冻 / opacity 门控为 E9-1 的触发式变体；几何分支 gpp 待 E8-2 结论 | 🟪 方案完成（含 3090 profile：E8-1 一步 ≈1.87 s / 主干激活 13.2 GB，E9-1 推算 ≈1.32 s / 4.9 GB，+VGG 缓存 ≈1.10 s；含 WorkBuddy 评审处置），待黄区 profile 与前置诊断 | [E9_DUAL_BRANCH.md](E9_DUAL_BRANCH.md) |
| E9-2 | 768² 输出 / 逐高斯纹理图：纹理图路线（LGTM 式） | 投影纹理 + 定制 gsplat 纹理采样；在特征注入之上文献收益仅 ΔLPIPS −0.01 | ⬜ 预留；E9-1 显示纹理仍是瓶颈且目标走向 2K+ 时立项 | [E9_DUAL_BRANCH.md](E9_DUAL_BRANCH.md) §1.2 |
| E10 | HK896-Fast v1.4（华为港研，B001-448 主干）优化点拆解与消融 | 对方仓内无分模块消融，分三层由浅入深：E10-0 评测级（4 个里程碑权重分解 + 推理期逐个关闭模块，不训练）→ E10-1 微调级（Stage B 配方 3,600 步，单变量关损失 / 蒸馏 / SRA-2）→ E10-2 重训级（Stage A 配方 40K 步，单变量关结构，按前两层结果裁剪臂）。口径沿用对方 Val-60 + 场景级配对 bootstrap，并在产品人像域复评 | 🟨 方案，未跑（权重与数据在 ModelScope 私有仓 `hkrc-spatial`，需对方授权；本机只有代码） | [E10_HK896_FAST_V14.md](E10_HK896_FAST_V14.md) |

> 分轮（2026-12-23）：四源先行版 **r0** = E6-2-A1 / A2（Hypersim 35.7 / G-Objaverse 21.4 / BlendedMVS 14.3 / DL3DV 28.6，深度 71%，
> `E6_2_BASE=…/stage1_e6_2_r0`），用于验证管线、几何信号和 A1/A2 差异。第二阶段已启动四支，A1 → B1 / B4，A2 → B2 / B3。
> B1/B2 用 V1，B2 另加颜色行零初始化。B3/B4 锁定共享主干和所有非颜色参数。四支均用 DL3DV 与 Hypersim 两源清单。A3 六源联合训练几何与外观。A4 独立使用五源深度清单，DL3DV 只作开发与测试。A5 从 A2 60K EMA 暖启，在六源上联合恢复外观与覆盖，双向 Chamfer 只匹配可见表面；它属于数据驱动精修，不占用 B6。
> 编号变更（2026-12-25）：原 **E6-3（Chamfer 匹配）取消编号**，并入 E6-2-A3 备选。2026-12-28 确定 A3 首轮关闭 Chamfer，Chamfer 的新组合实验单列为 A5。
> 原 **E6-4（深度梯度正则）改号 E6-3**。
> 编号复用（2026-12-26）：**E6-4 重新启用为「token 级深度矩监督」**（领导建议的替换 / 补充两臂对照），与原深度梯度正则无关。

## 2027-01-02 · E6-2-A6 独立 60K 长训七档评测与最终复盘

**来源：H100 Slurm 134304641（a6_long_start，8×H100，h100a059，COMPLETED 0:0，13:53:27）；本机海思 v2 34 例 160/91/71 与七档 43/72 PLY 重建；H100 21/21 个开发评测任务（全部 COMPLETED、strict ok、0 失败；`$E6_2_BASE/a6_60k_from_a5_20270101`）。**

- **训练完整性**：32/32 个 4,982,785,033 B checkpoint 通过冻结校验；正式 480,000 槽（start ≤20K + requeue >20K，剔除首次运行 20001–21320 的 66 个重复日志块），无重复 step/缺失 rank/非有限指标；七源实际 72,000/96,000/48,000/24,000/24,000/48,000/168,000（15/20/10/5/5/10/35%）；20K 重排八卡均从 `ckpt_0000000000020000.pt` 恢复 optimizer/scheduler/EMA；1,126 个重试样本/2,041 次拒绝均为数据拒绝。
- **权重**：七档 EMA-only `A6_LONG_5K.pt` … `A6_LONG_60K.pt` 均为 1,533,038,700 B，77 号逐档 229 键回读 `torch.equal`；服务器与 `D:\dataset\模型结果\E6-2-A6-LONG_768_P8_GPP16\SHA256SUMS` 本地逐文件一致。原始训练 checkpoint 未删/未覆盖。
- **H100 开发集（严格 `--strict --split dev`，原始指标）**：墙/地 MAE 相对 A5 在 5K 为 +15.52%/+15.25%，20K +14.56%/+12.40%，60K +11.33%/+12.68%，**七档全部超过 +5% 门槛**；墙/地离面贡献全程高于 A5，墙大半径 20–60K 回升，UE 大半径 50K/60K 回升。HS 留出 PSNR 5K −0.0669（CI 跨 −0.10，证据不足），10–60K 在 −0.10 内且 LPIPS 改善；DL3DV 留出 PSNR 60K +0.378（22/24 胜），LPIPS 24/24 改善；ScanNet++ 正常 49 留出 PSNR 50K 峰值 +0.392（44/49 胜），深度 MAE 0.2546→0.1977 m，漂浮率 11.04%→6.78%；Wild 原 30 例 5K/10K 变差，60K 仅 +0.000018 m（CI 跨零）；UE 覆盖 100%/缺口 0，F 50K/60K 改善但大半径贡献回升。
- **海思 160/91/71**：34 例输入 PSNR 5K 21.7703 → 60K 22.0175（A5 21.2014，60K +0.816，34/34 胜）；输入/中点 α<0.99 面积 5K 24.00%/25.32% → 60K 26.08%/27.54%（A5 37.34%/38.93%），5K 后缓慢回退；8+2 真实留出 PSNR 20K 峰值 18.4981（+0.372，26/34 胜），60K 18.4825（+0.356），但一致性 AbsRel 全程高于 A5（60K 0.4353 vs 0.4293）、dist cv 更高；case25 手/表盘 30K 最好（20.276/19.304），镜框 10K 后下降（60K 17.334 vs A5 17.573），case11 双手低于 A5，case16 近手 10K 16.723 后回落；固定裁图/同轨迹视频仍见镜框双边、手指拖影、表盘虚边。
- **验收**：七档硬门槛失败 5–6 项（共同为墙/地 MAE、墙/地离面；20K 起加墙大半径；50/60K 加 UE 大半径；5K 另 HS 留出 PSNR CI 跨阈值；10K/20K 另 UE off-plane 点估计微升）。**无合格档，保留 A5 60K；不打开独立测试集。** 若仅作研究对照，60K 综合画质/跨域泛化最好，50K 在 ScanNet++/HS 留出略优，30K 在 case25 手/表盘与海思 LPIPS 最好。
- **证据与产物**：`D:\dataset\实验结果\E6-2-A6-LONG-60K-开发评测\评测报告.md`、`训练完整性核查.md`、`summary/acceptance_matrix.md`、`summary/metrics_all.csv`、`H100/`、`hisi_long/`、`trends/`、`videos/`、`blind_long/`；PLY 在 `D:\dataset\实验结果\E6-2-A6-LONG_768_P8_GPP16-{5,10,20,30,40,50,60}K-重建ply\`。**人工盲评仍待验收。**
## 2026-12-30 · E6-5-3 双前向颜色适配（refinenet1）完成：DL3DV 留出 +0.0153、HS −0.0090，海思 self704 +0.0189

**来源：H100 8 卡作业 134250668（formal 12K，COMPLETED，h100a013，03:25→11:08；被抢占重排队 3 次均从 resume.pt 续上）`stage1_e6_2_r0/e6_5_3_formal_20261230_025653/`；短测 134246029（h100a008，11 分 36 秒）；正式评测 134254066（h100a009，4 分 22 秒）`e6_5_3_eval_20261230_155315/`；海思 34 例本机 WSL 3090 `e6_5_3_hisi_34_v1`（430 s）。脚本 [153](153_train_e6_5_3.py) / [154](154_eval_e6_5_3_ckpt.py) / [155](155_eval_e6_5_3.py) / [156](156_e6_5_3_hisilicon.py)，入口 `dubai_h100/29_e6_5_3_short.sh`、`30_e6_5_3_eval.sh`、`hisilicon_bench/82_batch_e6_5_3_hisilicon.sh`。**

- **结构**：A1 60K EMA 独立起跑，G/共享前段全冻结；C 侧独立 `dpt_head.scratch.refinenet1`（38,802,432）+ `output_conv1`（9,438,208）+ 192 行 SH（196,608）= **48,437,248 参数 / 13 张量 / 3 组**；lr 2e-6 / 5e-6 / 1e-4，AdamW(0.9,0.95)，warmup 300 + cosine 12K，EMA 0.99。前段钩在 refinenet1 的 (X,Y) 输入并先克隆（原 ReLU inplace 会改写输入）。预检含冻结融合 vs 141 的退化对照（render/feature/loss 0，梯度 max 3.8e-6）。
- **短测 200 步**：preflight 全过；三组梯度/更新非零、几何 0/0/0/0；独立重载 max_metric_diff 0；200→201 恢复通过；1.64 s/step、峰值 38.79/70.06 GiB。
- **正式 12K 开发曲线**（固定 8 场景 means.heldout）：0 25.6731 → 2K 25.6850 → 4K 25.6983 → 6K 25.7000 → 8K 25.6988 → **10K 25.70185（选中 step 10000）** → 12K 25.70083；比 E6-5-2 最优 25.68707 高 +0.0148 dB。末段重载 pass（max_metric_diff 0），1.813 s/step。
- **正式评测（36 场景，整组 MSE→PSNR，冻结 36/36 全 0）**：选中 − E6-5-2 8K：DL3DV heldout **+0.0153 [+0.0097,+0.0210] 22/24**、self +0.0345 23/24；Hypersim heldout **−0.0090 [−0.0251,+0.0042] 6/12**、self +0.0247 11/12。12K−12K：DL3DV +0.0138 20/24、HS −0.0044。选中 − B4 8K：DL3DV +0.0184、HS −0.0072；选中 − E8：DL3DV −0.6629（0/24）、HS +0.2226（CI 跨 0，self −1.5808）。
- **§5.1**：同次重建 self−heldout 增益差 DL3DV +0.0191 [+0.0113,+0.0276]（正 20/24）、HS +0.0338 [+0.0198,+0.0482]（正 12/12）；分区 LOO DL3DV [+0.0141,+0.0164]、HS [−0.0115,−0.0025] 均不翻转；DL3DV 高 alpha 区贡献 −8.83e-6（改善 22/24，占剩余 MSE 93.4%），HS 高 alpha 区 +3.55e-5（6/12）；点名 `ai_015_010` heldout −0.0099、self +0.0586。
- **海思 34 例**：self704 A1 23.5679 / B4 23.5804 / E6-5-2 23.5913 / **E6-5-3 23.6102** / E8 24.8562 → 选中 − E6-5-2 **+0.0189 [+0.0084,+0.0291] 32/34**、− B4 +0.0299 32/34、− E8 −1.2459 0/34；heldout82 选中 − E6-5-2 **−0.0079 [−0.0162,−0.0012] 13/34**、self +0.0230 31/34；§5.1 差值 +0.0309 [+0.0232,+0.0391] 正 33/34。
- **判定**：DL3DV 留出下界 >0 且 12K−12K 同向 → 放开 refinenet1 在 DL3DV 确有增益（≈E6-5-2 对 B4 增益的 5 倍）；但 HS 留出与海思 heldout82 略负、收益主要在 self。对 B4 8K 的 0.10 dB 实用性门槛仍 fail（DL3DV +0.0184、海思 self704 +0.0299），不替换 E8。E6-5-4/5/6 未启动。详见 [E6_5_3_REFINENET1.md](E6_5_3_REFINENET1.md) §7。

## 2026-12-30 · E6-2-A7 首轮独立审查，暂不放行训练

- **已复现。** `d72001b6` 本地回归 10/10。真实 A2 UE 单窗清色后几何、α、ED 最大差 0。合成非零 DC 下，原生 SH0、零方向 SH1、解锁未更新和标准 Linear 重载的 RGB 最大差 0。没有训练后的 SH0 或 SH1 结果。
- **待修复。** [§8 清单](E6_2_A7_PROGRESSIVE_SH.md#a7-review1)覆盖 4 项 P0、7 项 P1。UE 有场景 134 帧仅 1 条深度路径，HS 墙地同有效 71/75，ScanNet++ 位姿待复核。旧 166 在墙面 MAE 0.070 → 0.100 m、覆盖 0.99 → 0.91 的模拟反例下仍放行。解锁未更新时保存报 `ValueError: switch`。
- **下一步。** [§9](E6_2_A7_PROGRESSIVE_SH.md#a7-sh0-gate)要求逐域检查两个 5K 间隔及 10K 累计变化，核对 A5 与历史安全 SH0。最早 15K，只有 `READY_FOR_SH1` 可人工解锁。[§10](E6_2_A7_PROGRESSIVE_SH.md#a7-sh1-gate)区分 T0–T2 无损切换与 T3 首步漂移，另验中断恢复。先完成[修复与复验](E6_2_A7_PROGRESSIVE_SH.md#a7-handoff)。

## 2026-12-30 · E6-2-A7 分阶段重学颜色与 B006 迁移诊断

- [163–167 和独立配置](E6_2_A7_PROGRESSIVE_SH.md#a7-run)已实现。A2 完整档与导出 EMA 的 229 键逐值相等。真实 UE 10+5 的同权重前向及清色后的几何、α、ED 最大差均为 0。合成非零 DC 解锁、部署重载也通过。保护期 1K 使用 CPU 小模型验证更新隔离，未运行生产训练。七源数据问题和 HS 墙地分母仍阻断完整验收。

- [A2-60K 零步实测](E6_2_A7_PROGRESSIVE_SH.md#a7-zero)在 case25 单改旋转残差加法时，平均累计 α 从 0.9502 降至 0.9405，单改 opacity 降至 0.2051，三项一起改降至 0.1928。34 例点云反算的单高斯平均不透明度由 0.07552 降至 0.01890。
- [A7 方案](E6_2_A7_PROGRESSIVE_SH.md#a7-plan)保留 A2 的旋转与 opacity。颜色清零时允许 RGB 改变。三例 SH0 切到高阶全零的 SH1，字段重渲染 RGB 最大差均为 0。正式训练和留出收益尚待验证。

## 2026-12-30 · E6-2-A6 修复四项启动问题，固定窗仍缺墙地 GT

- [启动问题修复](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-launch-fix)已处理 HS 空深度候选、语义转换与绑定、UE 可靠窗冻结、HS/ScanNet++ 逐视角指标维度。159 本地 35/35，159b 新增 7/7。未启动新 GPU 作业。
- H100 只读复核覆盖 HS 训练 59,337 帧和验证 7,328 帧。固定目标窗有墙 72/75、有地 71/75、两类都有 71/75，保留严格门禁。UE 9/9 候选窗通过 144 真实加载，ScanNet++ 100 窗的 2,000 个深度样本可读。仍须重跑七源审计和真实两档配对评测。

## 2026-12-30 · E6-2-A6 单卡探针通过，数据和评测阻断训练

- [H100 启动复核](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-h100-review)使用已推送的 `ca3fd0ba`。作业 134251576 中 gsplat、VGG 实际前反向通过，随后 A5 50K/60K 的 UE 开发集严格评测仅配对 1/9，退出 2。未选择 EMA。
- 157 在 HS 训练场景的一帧全 NaN 深度停止。75 例墙地掩码完整数均为 0，原始语义文件可定位。真实加载器加三维 α 替身复现 HS、ScanNet++ 四维布尔索引错误。先修复数据与评测，再对拍、标定和预检。

## 2026-12-30 · E6-2-A6 第四轮代码修复记录（本地 35 项通过）

- **范围与边界**　以第四轮审查 `2a88b133`、代码基线 `8555369a` 为输入，修复 P0-A～I 与 P1-A～K（P1-D 由 P0-H/I 联合验收）。保留七源配方 `15/20/10/5/5/10/35`、Wild 三类 911/30、ScanNet++ 856/50/50（test RGB-only 排除）、单组 A6、20K 周期、5K 决策点、网络结构和部署路径；未改共享 `2Xplat`、服务器、数据或 A4/A5 清单，未启动训练/作业、未 push，未预选 `A6_INIT`，未锁定四系数。
- **P0 结果**　`158` 先做跨 rank loss/梯度全局坏步归约，再更新 optimizer/scheduler/EMA/`cur_step`/日志；真实双进程 Gloo 正常步两 rank 日志 `[1,2]`、参数一致，NaN loss 与 inf 梯度坏步均同步退出且仅保留 step 1 checkpoint。`a6_runtime.effective_config` 改用完整有效配置摘要，`scale_max`/`align_to_pixel`/`shuffle_input_prob` 变化被拒绝，同内容换目录及 5K→20K 恢复通过。`159` 真实加载链绑定实际共享 `A4` 对象，统一 `[V,H,W]`/单 batch 维度并修正三处 `[10:15]` 切片（含独立参考 ED/alpha），CPU 替身主流程 `parity`/`all` 正例 rc=0、六类负例 rc=1 且钩子恢复。隔离 worker、gsplat 探针、双参数组标定和 VGG 资源回归保留通过。
- **P1 结果**　`161` 七源 RGB + 六源几何梯度门禁、覆盖三态（无适用像素/目标已达/断梯度）、170 个逐源-逐组-逐项零注入及 blocked JSON 通过；`13b` 重放真实 32 窗/重试链/帧号和行列元数据，独立重算门禁、建议、锁定依据并拒绝摘要重算后的错帧/缺项/错类/伪汇总。`160` 对 HS 75、Wild 30、DL dev/test 24、ScanNet++ 50×2、UE dev 9/3、UE test 34/5、Hisi 1–34 建全量门禁，子集显式 `scope=subset` 严格阻断；墙地掩码取消公共回退、要求完整显式绑定、拒绝墙地混用/尺寸不符/部分缺标，并新增 `--audit-region-masks` 逐场景缺失表。`eval_full_scope_round4`、`eval_main_gates_round2`、`eval_round3_plans`、`scannetpp_hisi_round2` 均通过。
- **本地证据**　`159 --suite local` 33 个测试函数 + `py_compile` + `bash_n` 共 **35/35** 项 `status=ok`、退出码 0：`C:\Users\wangyufeng\AppData\Local\Temp\a6_work\local_round4_final.json`。`161 --self-check`、`156` 163-key 同构、所有触及 Python 编译、`git diff --check`、`bash -n dubai_h100/30_e6_2_a6.sh` 退出码均为 0。
- **未验证（待 H100）**　真实七源 157 审计与 HS 75 例掩码缺失表、A5 EMA 选档、真实 gsplat CUDA RGB/α/梯度、真实 VGG GPU 前后向、真实 0 步对拍、32 窗真实标定锁值、3K 等效双向双组梯度、200 步预检、5K→20K 完整周期续训及全量专项评测。本机 WSL gsplat 报 `No CUDA toolkit found`，CPU 替身不等于 GPU 放行；真实 HS 墙地标注未确认前严格评测继续阻断。

## 2026-12-30 · E6-2-A6 第四轮独立审查，0 步对拍仍阻塞

- **[核验范围](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-review4)**　复核 `8555369a` 和 `e1ece960`。原 32 项、161 自检和 156 同构通过。H100 上游五文件、VGG 摘要及 A5 四档文件已只读核对，未做 GPU 实测。
- **[新增 P0-H、P0-I](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-parity-round4)**　原 P1-D 升级。CPU 替身走真实对拍流程，先漏掉 A5 的 15 视角调用。仅改捕获对象后，A6 的 5×16×16 与 A5 误切的 15×5×16 不匹配。两次均返回 1。修后须覆盖 parity 和 all 主流程。
- **[恢复与训练](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-p0-round4)**　P0-F 漏绑有效配置。P0-B 两进程 Gloo 注入单 rank 非有限 loss，均退出但 rank 0 已更新。须在全局判定成功后才更新。
- **[标定与评测](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-p1-round4)**　补 P1-A/C 七源 RGB 梯度与标定消费复验、P1-G/J 全集身份和 P1-H 掩码归属。模拟通过或小样本成功均不代表全量效果。
- **[下一会话](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-handoff)**　复验 P0-A～I、P1-A～K。修复复审通过后再验真实数据和起点、GPU 专项、32 窗标定和独立 200 步。5K 完整评测达标才续至同一 20K 周期终点。

## 2026-12-30 · E6-2-A6 第三轮独立审查，暂缓 GPU 预检及正式训练

- **[审查范围](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-review3)**　复核 `de05ed21` 与 `ceb53b86`。原 P0 4 项已修复、1 项部分修复、1 项仍阻塞。原 P1 1 项已修复、9 项部分修复。新增 P0-G 与 P1-K 单列。24 项本地回归通过，模拟 160,000 个采样位置、1,000 个周期配额和 5K 后下一周期重放均正确。保留单组七源配方。
- **[启动与恢复](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-p0-round3)**　CPU 投影显示 32×32 探针的高斯落在 (267.2, 275.2)，半径为零。隔离副本缺 511 MB VGG 资源。实际运行的上游代码仍需绑定恢复指纹。
- **[标定与评测](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-p1-round3)**　倒序列表改变 32/32 个固定窗仍接受旧标定。合成双视角墙面离面率 0% 被算成 50%。HS 75 例未找到可识别墙地掩码。ScanNet++ 仅 1 例仍可严格通过，海思缺 α 可漏过，DL3DV test 清单接口不一致。这些结果用于诊断实现，不能作为模型效果。
- **[第三轮历史指令](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-handoff-round3)**　按 7 项 P0、11 项 P1 做本地修复及验证。准备真实数据审计和 A5 选档证据。复审通过后另行安排 GPU 专项、独立 200 步和 5K，达标才续至同一 20K 周期终点。

## 2026-12-30 · E6-2-A6 第三轮代码修复记录（本地 32 项通过，复审见上方第四轮）

- **范围与边界**　以 `b23d3395` 审查和 `de05ed21` 代码为基线，修复 §9 的 7 项 P0（A–G）和 11 项 P1（A–K）。保留七源配方 `15/20/10/5/5/10/35`、Wild 三类 911/30、ScanNet++ 856/50/50（test RGB-only 排除）、单组 A6、20K 周期、5K 后续训、网络结构与部署路径；未改 A4/A5 历史清单、共享 `2Xplat`、服务器或数据，未启动训练/作业、未 push。
- **P0 结果**　`158/30` 隔离 worker 与 16 位 ckpt、H100 旧/新两版补丁、`159` 真实 gsplat 探针坐标 `(-0.01875,0.0125,2.0)` 的 CPU 投影 `(15.70,16.20)/[14,14]`（旧点画外）、`161` 双组共享图 832 项、双运行仓 `run_repo_hash`/VGG 指纹与实际 checkpoint 恢复、`158/13b/161/159` VGG 缺失/空/错哈希/symlink 阻断和真实 `PerceptualLoss` CPU forward/backward 均通过。
- **P1 结果**　逐源/逐组/目标覆盖率三态门禁、真实重试种子与 blocked JSON；`a6_runtime.log_batch` 复用模型统计并把 CPU mask 移到 alpha 设备；`13b` 有序训练清单/32 窗/梯度行/retry 绑定；实际 A5/A6 渲染与损失路径捕获及 DL 全关几何/停止梯度；分源容差；UE 共同掩码与计数时机；墙地逐视角 `all_weight=2/off_plane=0`（旧 `4/0.5`）；ScanNet++ 50×2 正例及 1/49/重复/泄漏/缺 long/相机不一致负例；海思 34 例/α/固定 ROI/双手/近手/盲评合并；DL3DV `excluded_scene_lists.dl3dv_test` 24 例正例及子集/重复/重叠负例全部符合门禁。
- **本地证据**　`159 --suite local` 30 个测试函数 + `py_compile` + `bash_n`，报告 32 项 `status=ok`、退出码 0：`C:\Users\wangyufeng\AppData\Local\Temp\a6_work\local_round3_final.json`（临时本地证据）。`161 --self-check`、`156` 163-key 自检、全部触及 Python 编译、`bash -n 30` 均退出码 0。
- **未验证（待 H100）**　真实七源 157 审计、A5 EMA 选档、真实 gsplat CUDA RGB/α/梯度、实际 GPU 0 步 A5/A6 对拍、32 窗真实标定与 3K 六源双向双组梯度、200 步显存/吞吐/保存恢复、5K 与 20K 完整周期、HS 真实墙地标注与全量专项评测。WSL gsplat 报 `No CUDA toolkit found`，不能以 CPU 模拟替代 GPU 放行。

## 2026-12-30 · E6-2-A6 第二轮本地修复与回归（历史记录）

- **范围**　基于 `4f37325f` 和第二轮审查 `6f065ee1`，当时报告修复 6 项 P0（worker 隔离标记、H100 `train.py` 分布式非有限保护兼容、gsplat 真实光栅化探测、共享计算图双参数组标定、16 位 checkpoint 文件名、跨目录内容指纹续训）和 10 项 P1（标定配方加权、区域统计形状、标定/起点校验、独立对拍与双向双组梯度、无序采样/分源容差、UE 配对、失败与缺失门禁、真实可见贡献、ScanNet++ 双跨度、海思专项）。
- **实现边界**　保持七源配方 Hypersim / UE / G-Objaverse / BlendedMVS / WildRGB-D / ScanNet++ / DL3DV = 15 / 20 / 10 / 5 / 5 / 10 / 35%，Wild 仅 cake/cellphone/razor 911/30，ScanNet++ 856/50 且排除 50 个无深度 test；不改网络结构、部署路径、A4/A5 历史清单或共享 2Xplat。新增 `patches/server_ref/2Xplat_e8/` 仅作只读上游兼容回归夹具。
- **本地结果（退出码 0）**　`159_check_a6.py --suite local` 24 个测试函数全部通过，另含快照 `py_compile` 和 `30_e6_2_a6.sh` 的 `bash -n`；`161_calibrate_a6.py --self-check` 通过（几何加权 1.153846、RGB 1.10、共享图 832 项）；`156_register_a6_model.py --repo /mnt/c/code/2Xplat --cfg ...` 通过（A5/A6 同构，163 keys）；全部 A6 触及 Python 文件 `py_compile` 通过。
- **关键证据**　真实 `bash 30_e6_2_a6.sh worker` 在无标记源仓上完成快照隔离并写出 `.a6-isolated`，源仓哈希不变；H100 `train.py` SHA256 `92373446…ccc87` 补丁幂等、可编译导入，单 rank NaN 注入不写 checkpoint/不推进 scheduler/EMA，有限步正常；两个独立输出目录同内容跨目录恢复成功，改配方/权重/清单/标定/代码均拒绝；20K×8 的 160,000 槽采样精确 24000/32000/16000/8000/8000/16000/56000；真实 DataLoader 批次区域统计 15 像素与断点后帧号/背景一致；UE/HS 全失败、部分失败、NaN、缺参考、同数不同场景均按 strict=2 / 非 strict=0 partial 阻断或降级；ScanNet++ 合成 `sf=0.5` 米制 MAE 0.2/0.4、海思 34 例与缺失 ROI 门禁通过。
- **未验证**　H100 真实七源数据审计、0 步 A5/A6 实际 GPU 对拍、32 窗标定数值、六个深度源 step=3000 双向双组梯度、200 步预检、5K 评测、20K 完整续训与显存/吞吐仍未运行。当前验收状态见[第三轮复核](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-review3)。

## 2026-12-30 · E6-2-A6 第二轮审查，暂缓提交

- **范围**　`b0c28363` 六源初版 → [首轮修复](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-fixlog) `4f37325f` → [第二轮审查](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-review2)。159 的 13 项本地回归和 161 统计自检通过，20K 模拟共 160,000 窗，1,000 个周期均符合配方。真实 157 全量审计、GPU 训练和效果仍未验证。
- **[6 项 P0](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-p0-round2)**　实际 worker 缺隔离标记、H100 训练循环补丁不匹配、gsplat 检测误判、两组梯度反传提前释放计算图、5K/20K 文件名位数错误、换快照目录恢复指纹冲突。当前连 200 步预检也先不提交。
- **[10 项 P1](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-p1-round2)**　修正标定加权、区域统计、起点与标定校验、对拍和双向梯度、无序采样及分源容差。评测须补 UE 配对、部分失败拦截、真实可见贡献、ScanNet++ 双跨度和海思专项。UE 汇总无 A5 参照、HS 两例中一例缺 MAE 均曾返回成功。
- **当时计划**　按 [第二轮清单](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-review2) 逐项回归并复审。保留单组七源配方。优先比较 A5-50K/60K，尚未锁定起点。后续通过独立预检才从选定 EMA 跑 5K，按评测决定是否续至 20K。

## 2026-12-30 · E6-2-A6 七源方案定稿与六源初版审查

- **本轮配方**按 Hypersim / UE / G-Objaverse / BlendedMVS / WildRGB-D / ScanNet++ / DL3DV = **15 / 20 / 10 / 5 / 5 / 10 / 35%**。保留六项联合改动，实验编号和网络不变。Wild 固定 cake、cellphone、razor 911/30。ScanNet++ 从 856 个训练场景采样，50 个 val 同窗评测，50 个 RGB-only test 不入训。
- **数据证据**见 [A6 §3](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-data)。ScanNet++ 16 个训练场景固定新视角，跨度 60→30 时至少一个输入深度一致率 59.37%→73.50%。先试 20–40 间隔。UE 只取严格划分的 373 个训练场景。A5 清单已含 9/9 个 UE dev 场景，限回归诊断，保留最终 34 例。
- **首轮记录**　`b0c28363` 的问题与原验收要求保留在 [§7](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-review)。当前实现状态与后续操作以 [§9–10](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#a6-review3) 为准。

## 2026-12-29 · E6-2-A5 实拍诊断与 E6-2-A6 立项

- 海思 34 例 A5 20K→40K，投影尺寸估计中位数 33/34 例增大，同时平均尺度增大且平均 opacity 降低仅 14/34。case25 40K 首帧镜框平均累计 α 0.99812，双层轮廓仍在。9 个无 GT 中点 α < 0.99 面积 27.93%，E8 为 1.79%。[原始口径与限制](E6_2_A5_DATA_DRIVEN_REFINEMENT.md#a5-case25)。
- A5 正式 RGB 目标排除所有输入帧。[A6](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md)用 A5 最佳合格档进行一次六项联合训练，优先检查人物、实拍全图、留出与墙地几何。不要求先跑 A5 +20K，旧版只换数据比例的草案已替代。

## 2026-12-29 · E6-2-A5 30K 配对复盘，50K / 60K 待验收

- 30K 快评 134244994。HS 有效 GT 区域内同时覆盖且深度误差未超阈值的比例，A2 / A1 / A5 5K / 30K 为 71.02% / 76.57% / 81.06% / **82.58%**。这是辅助统计，不能替代人像和墙地验收。
- 相对 5K，HS / DL 留出 PSNR 分别赢 74/75、24/24，Wild 输入距离 MAE 赢 30/30。DL 一致性均值改善但仅赢 9/24。相对 A1，HS / DL 全图 self 共 0/99 胜，留出仍差 0.44 / 2.08 dB。
- 先补正式 40K 趋势，再配对比较 50K 和 60K。A5 +20K 保留为条件备选。后续按上方 A6 单组方案执行，见 [A5 §9–12](E6_2_A5_DATA_DRIVEN_REFINEMENT.md#a5-30k)。

## 2026-12-29 · E6-5-3 直接推进，新增 E6-5-5 / 6 路线

- **决策更新**　E6-5-2 的组件回放无法检验重新训练融合模块的效果，取消先完成诊断再启动 E6-5-3 的顺序。只新增颜色侧 refinenet1，保留原网络、A1 几何、数据和损失。详见 [方案及下一会话指示](E6_5_3_REFINENET1.md)。
- **比较顺序**　E6-5-3 对 E6-5-2，按开发选中档和等步数 12K 分开比较。B4 8K 仍是实用性基线。若后续先测 E6-5-5，再用 E6-5-4 隔离 Transformer 末两层贡献。各组独立启动，尚无新增实测结果。

## 2026-12-29 · E6-5-2 复核与并行补测

- **结论**　8K 保留作对照。相对 B4 8K，DL3DV / Hypersim 留出场景中位增益 +0.00309 / +0.00116 dB。仅 3/36 场景增益达到 0.01 dB，360 个留出视角均未达到 0.05 dB 的绝对变化。A1 原色已比直接换用 E8 颜色高 0.1016 / 0.3335 dB，不能把这部分算作新增卷积的收益。
- **证据范围**　72 组同进程原始 A1 冻结检查全部通过。历史 B4 指标来自其他运行，逐场景几何统计有微差。正式 12K 梯度裁剪 0 次，两组权重均更新。现有结果不足以判定共享特征已到上限。
- **并行补测**　沿用 E6-5-2，在同一进程复评 B4 8K，分别回退 C 侧卷积或 SH 行，拆分覆盖区域误差，补海思 34 例。详见 [复盘和执行单 §4.4–4.5](E6_5_DUAL_FORWARD.md)。此项补测不需要训练。

## 2026-12-29 · E6-5-2 §4.5 诊断与海思 34 例：增益来自卷积与 SH 行配合，留出仍仅 +0.003 / +0.002 dB

**来源：H100 单卡作业 134245516（COMPLETED，60 任务 343.6 秒）`stage1_e6_2_r0/e6_5_2_diag_full_20261229_092054/`（smoke 134245451 先验通过；首次 full 134245460 因 `val.txt` 指到 `/dl3dv_960_fs/` 被域过滤、dev=0，修 `ebf0e6f0` 后重跑补上 dev 8）；本机交付 `D:\dataset\实验结果\E6-5-2-后续诊断\`；海思 34 例：本机 WSL 3090 `hisilicon_bench/81_batch_e6_5_2_hisilicon.sh` → `D:\output\results\hisilicon_bench\e6_5_2_hisi_34_v2\`（68 任务 440 s）。脚本 [151](151_e6_5_2_diagnostics.py) / [152](152_e6_5_2_hisilicon.py)，入口 `dubai_h100/26_e6_5_2_diagnostics.sh`、`hisilicon_bench/81_batch_e6_5_2_hisilicon.sh`。权重 A1 `258a7f87…`、B4 8K `d66f5230…`、E6-5-2 8K `3e390d7c…`、E8 `41b77f73…`。**

- **冻结/回放**：60 任务（test 36 + dev 8 + train_fit 16）geometry / hook / alpha / ED max_abs 全 **0**，replay feature / render 全 **0**；B4 8K 非颜色参数与 A1 逐位一致（颜色行最大差 0.0438）；A 复现 A1、B4_shared 复现 B4 8K；D 的 C feature 与独立完整 C 模型 feature 逐位 0，D 几何始终来自 G/A1。
- **同进程数值控制**：A1 / B4 8K 与旧存档逐场景 PSNR 差 mean ≤1.2e-4 dB（max 3.6e-4），D 为 0；D−B4 旧→新 DL3DV +0.0030→+0.0030、HS +0.0018→+0.0019，无翻转、不触发排查阈值。
- **交叉消融（test，heldout，2000 次 bootstrap / seed 777）**：D−B4 +0.0030 [+0.0016,+0.0047] 19/24 / +0.0019 [−0.0010,+0.0052] 7/12；D−B（8K 卷积替换差值，固定 8K SH 行）+0.0105 [+0.0065,+0.0150] / −0.0024 [−0.0089,+0.0048]；C−A（8K 卷积替换差值，固定 A1 SH 行）+0.0034 [−0.0002,+0.0075] / −0.0025 [−0.0094,+0.0048]；D−C（8K SH 行替换差值，固定 8K 卷积）+0.0044 [+0.0003,+0.0084] / +0.0107 [+0.0032,+0.0206]；B−A（8K SH 行替换差值，固定 A1 卷积）−0.0027 [−0.0072,+0.0018] / +0.0106 [+0.0030,+0.0201]；交互项 D−B−C+A **+0.0071 [+0.0055,+0.0091] / +0.0001 [−0.0007,+0.0009]**。DL3DV 的交互项 24/24 为正。Hypersim 的两种卷积替换区间均跨 0，SH 行替换均为正。回放只检验组件配合。
- **覆盖分区（test，固定 A1 heldout alpha；加权贡献精确还原全图 ΔMSE）**：DL3DV D−B4 的 ΔMSE −2.03e-6 中 88% 来自 alpha≥0.9（占 98.3% 像素，−1.79e-6）、11% 来自 0.1–0.9（1.7% 像素，−2.31e-7）、alpha<0.1（0.02% 像素）可忽略；Hypersim 91% 来自 0.1–0.9（5.7% 像素，−5.27e-6），≥0.9 占 9%。 其中 Hypersim 中等覆盖区仅 3/12 场景改善，`ai_015_010` 贡献该区净改善的 119.3%。全量口径不变，敏感性分析见 [总方案 §4.6](E6_5_DUAL_FORWARD.md)。
- **拟合诊断**：dev（`val.txt` 末尾 8 场景 = 训练 `validation.jsonl` 的 8 个场景）D−B4 DL3DV heldout +0.0041（6/8）、self +0.0065（7/8）；train_fit（各域 8）heldout DL3DV +0.0034（6/8）/ HS +0.0001（3/8）、self +0.0061 / +0.0176；抽查的训练场景没有明显更大的相对增益，不能排除过拟合。DL3DV、Hypersim、海思 heldout82 分别有 21/24、12/12、32/34 个场景的 self 增益超过同次重建的留出增益。
- **海思 34 例（v2，68 任务）**：self704（10 输入 768→704 逐帧均值）A1 23.5679 / B4 8K 23.5804 / D 23.5913 / E8 24.8562；**D−B4_8K +0.0109 [+0.0081,+0.0148] 34/34**，D−A1 +0.0234（32/34），D−E8 −1.2648（0/34）。heldout82：A1 18.7322 / B4 18.7349 / D 18.7348 / E8 19.0759；**D−B4_8K −0.0001 [−0.0020,+0.0020] 13/34**，heldout_viewavg +0.0010（15/34），self +0.0107（32/34）。冻结 0/0/0/0、G 68/68；峰值 7.56 / 8.73 GiB。与 H100 36 场景分开报。v1 目录因 `140.LOWER_BETTER` 曾误收 `self_mse` 使该列胜场倒置而作废（已撤回 `b1d0bc6e`）。
- **判定**：均未达 §6 的 0.10 dB 门槛；E8 仍高 D 1.26 dB（海思 self704）/ 0.34 dB（heldout82）/ 0.68 dB（DL3DV 留出）。E6-5-2 8K 保留作研究对照，不替换 E8，B4 8K 仍作低成本基线；E6-5-3 继续。详见 [E6_5_DUAL_FORWARD.md](E6_5_DUAL_FORWARD.md) §4.5。

## 2026-12-28 · E6-5-2 正式 36 场景选档评测：几何冻结成立，增益未达门槛

**来源：H100 单卡作业 134244095（COMPLETED，2 分 35 秒，h100a048），输出 stage1_e6_2_r0/e6_5_2_eval_20261228_172127/。** 143 自动选档，22 提交；固定 DL3DV 24 + Hypersim 12 场景、10 输入 / 10 留出、768²，A1 / E8_50K / A1_E8 / B4_8K / B4_12K 参照复用 E6-5-1 per_scene，672 项历史指标 abs_diff 全 0。Job 134244076 因跨节点存档哈希误拦而失败；d1dd155b 改为同进程原始 A1 前向基线后通过。

- **选档**：固定 8 开发场景 `validation.jsonl` 的 `means.heldout`（逐视角均值），选中 **step 8000（25.68707 dB）**，末档 step 12000（25.68629 dB）；step 9000 的 25.68868 更高但未导出 ckpt，不参与选档。
- **冻结验收**：72 组（36 场景 × 2 档）全部通过；合并场几何、渲染器 hook、alpha、ED/alpha max_abs 全 **0**；共享前段 G 与同进程原始 A1 `full_model_field` 逐字段哈希 **72/72** 一致；训练 validation 的 opacity_precompute/hook/ED 全 0。颜色侧确已生效：选中档 feature max_abs vs A1 8.00022，heldout/self 渲染 max_abs 0.05090 / 0.04965。
- **主结果（整组 MSE→PSNR，选中 8K − B4_8K；bootstrap 2000/seed777）**：DL3DV 留出 **+0.0030 dB [+0.0016,+0.0046]（19/24）**、self **+0.0098 [+0.0069,+0.0129]（22/24）**；Hypersim 留出 **+0.0018 [−0.0010,+0.0051]（7/12）**、self **+0.0162 [+0.0129,+0.0196]（12/12）**。逐视角均值口径 DL3DV +0.0040、HS +0.0027。
- **末档/基线对照**：12K − B4_12K 留出 DL3DV +0.0032 [+0.0015,+0.0050]、HS +0.0017 [−0.0011,+0.0048]；12K − 8K 在 DL3DV +0.0011（CI 跨 0）、HS −0.0034。8K − E8_50K：DL3DV 留出 −0.6782 [−0.7728,−0.5872]（0/24），HS 留出 +0.2311（CI 跨 0）但 self −1.6055；不替换 E8。8K − A1_E8：DL3DV +0.1094、HS +0.3417 dB，颜色适配优于直接换 E8 SH，但距 E8 仍远。
- **判定**：几何冻结和实现链路成立；**H100 36 场景筛选门槛 fail**（DL3DV 留出 +0.0030 < 0.10 dB，虽 CI 下界 >0；其他两项无 >0.10 dB 下降）。海思 34 例未纳入，最终产品判定仍需独立补测；当时建议先诊断。后续决定见上方 E6-5-3 条目。
- **代价**：单卡评测峰值 allocated/reserved 5.14 / 5.83 GiB；候选 feature decode 0.0106 s/场景、10 视角渲染约 0.087 s、共享前向 0.279 s/场景。

## 2026-12-28 · E6-5-2 双前向颜色适配 200 步 H100 短测

**来源：蓝区 H100 作业 134243934（COMPLETED，23 分 20 秒，h100a011），输出目录 stage1_e6_2_r0/e6_5_2_short_20261228_120136/。** 快照代码版本 ebffc4bd…-dirty（dirty 来自服务器既有未跟踪文件；141/142 snapshot sha256 分别为 1ad97ee7… / 3a7077ff…），A1 60K EMA sha256 258a7f87…，200 步 EMA checkpoint sha256 516b2b52…。

- **配方与参数**：G 全部冻结，共享到 dpt_head.scratch.refinenet1 输出；C 独立 output_conv1（9,438,208 参数，lr 5e-6）和 192 行 SH（196,608，lr 1e-4），合计 **9,634,816** 可训练参数；损失为合并渲染 MSE + 0.2×VGG，深度关闭；沿用 B4 10 输入/10 目标与清单。200 步短测使用 12K 调度（warmup 300 → cosine 12000），step 200 lr = 3.33e-6 / 6.67e-5。
- **preflight（8 卡）**：8 场景 step 0 的几何、渲染器实际输入、RGB alpha、期望深度/深度 alpha max_abs 全为 0；完整双模型 vs A1 的 geometry/feature/render 全 0；G/C refinenet1 共享输出 max_abs 0。B4 仅颜色行控制组 vs 双路径冻结卷积的 loss diff 0、rows grad norm diff 0、rows update l2 diff 6.07e-12（颜色行 grad tensor hash 不同，数值等价，记录为图布局/累加顺序差异）。开放卷积 preflight conv/rows grad norm = 0.018589 / 0.394931。preflight step1 与训练 step1/2/200 的 8 卡 post-sync grad hash、step 后 param hash 均唯一；clip_scale 全为 1.0（未触发裁剪）。
- **第 0 / 1 / 200 步画质（8 场景 EMA）**：self/heldout PSNR = 27.1272/25.6731 → 27.1272/25.6731 → 27.1292/25.6746；perceptual = 0.148619/0.175688 → 0.148619/0.175688 → 0.148614/0.175673；step 200 SH max_abs 0.114431、heldout RGB max_abs 0.006014、geometry max_abs **0**。
- **两组梯度与更新**：step1 conv/rows grad norm 0.005598/0.078866，update l2 4.6428e-5/1.4559e-4；step200 conv/rows grad norm 0.007538/0.138568，update l2 1.7490e-3/4.6615e-3；两组均非零。
- **保存、重载、恢复**：保存 ckpt_1、ckpt_200、resume.pt；新进程 8 卡重载 200 步 EMA，8 场景 metric abs diff 0、几何/hook/alpha/ED max_abs 0、每场景 8 个张量 hash 全一致；完整 C 模型 vs 共享路径 geometry/feature/render 全 0；resume 200→201 Adam step [200,200,200]→[201,201,201]，conv/rows grad norm 0.015177/0.283133，几何 0。
- **耗时/显存**：报告聚合步速 0.7916 s/step；按 timing.json 各 rank 剔除自身 step1 重算 0.7832 s/step（最慢 rank 0.7862），12K 预计约 **2.61 h**（最慢 2.62 h）；峰值 allocated/reserved 37.63 / 69.92 GiB。
- **状态**：短测仅用于验证实现，不作为与 B4 的画质结论；正式 12K 已于 2026-12-28 完成（作业 134243963，h100a011，COMPLETED，02:49:41，exit 0；输出 e6_5_2_formal_20261228_125854/），从 A1 60K EMA 重新开始。step 12000 固定 8 场景 self/heldout 27.1490/25.6863 dB，geometry/opacity_precompute/hook/alpha/ED max_abs 全 0；开发集按固定 8 场景 validation 选档选中 step 8000（25.68707），末档 12K 25.68629（step 9000 validation 更高但未导出 ckpt，不参与选档）。正式 36 场景选档/配对评测已完成（作业 134244095，详见上方条目）。

## 2026-12-28 · E6-2-A4 立项与 A3 分工

- **修订决定**。A4 与 A2 同起点、8 卡 × 1、1e-5 峰值、2K 预热、60K 步。冻结输入编码和 S1/S2，移除 DL3DV 训练与 E8 蒸馏。DPT 仍直接融合固定的 S1/S2 与可变的 S3。训练几何头 176 行与末层归一化，保护 192 行 SH。原始权重、EMA、独立重载都要核验。前段一致不代表画质保留，另对 E8 报告 DL3DV 几何、原生与交叉渲染。WildRGB-D 共享数据及 UE 掩码待验收。

- **复核已有权重**。本机海思 34 例 PLY 逐点比较，A2 60K 与 B3 12K、A1 60K 与 B4 12K 两组的位置、尺度、旋转、不透明度均逐位相等，每例 SH 均有变化。冻结会保留先前存在的离面点。A2 40K → 60K 的一致性 AbsRel 从 0.3868 到 0.3904，只有 10/34 例改善，尚不能断言完全收敛。
- **计划**。取消独立 A4-1 / 2，原 A4-3 / 4 合并为 A4，原 A4-5 并入 A3。A4 只评一条训练曲线，报告组合收益。A3 先用原距离 L1 验证联合训练配方，保留历史 Chamfer 设计。E6-5-2 仍从 A1 起。数据、方法与判据见 [A4 §1–6，十点复盘 §7](E6_2_A4_FACE_GEOMETRY.md)。

- **实现与门禁（2026-12-28）**。已加入 [143 核心](143_a4_geometry_core.py)、[144 训练/预检/重载](144_train_a4.py)、[145 评测](145_eval_a4.py)、[146 五源审计](146_prepare_a4_data.py) 与 H100 薄壳 `dubai_h100/22_e6_2_a4.sh` / `23_e6_2_a4_eval.sh`。CPU 自检确认 176 几何行 / 192 SH 行、E8 起点导出严格一致、S1/S2/SH/buffer 逐位冻结、F 的 ED=2m / F=0.4 小图对拍、五源采样比例与输入/目标损失反传；实际可训练参数量 224,880,128（S3 适配 530,432；stage3 100,680,704；DPT 123,487,744；decoder LN 1,024；几何 176 行 180,224）。torchrun 入口在短测前强制 preflight；200 步固定 60K 调度（stop=200，schedule=60000），正式 60K 需短测 acceptance 与锁定标定且从原 E8 启动；不自动启动颜色训练。

- **H100 只读审计结果（未提交训练）**。`ue_417_fs/lists/train.txt` 416 行、转换目录 80,421 个 npy / 419 个 json，但未发现实际 face mask 文件，UE 原始 cameras.json 无可用非空 `mask_path`；WildRGB-D 共享盘 `wildrgbd/data` 与节点本地 `wildrgbd_fs` 仅 `razor`，本地 `lists/train.txt` 3 行、缺 `val.txt`、无 `_PREP_DONE`、共享盘无 `wildrgbd_fs`；预期 DL3DV 清单 `/dl3dv/dl3dv_2k_fs_768/dl3dv_train.txt` 不存在。Hypersim train/val 605/75、G-Objaverse 10,323、BlendedMVS 194 行已确认。按 §9 缺源/缺掩码门禁不通过，因此**未提交 200 步短测或 60K，无作业号、训练日志或评测结果**；需先补 UE 脸区标注与 WildRGB-D 共享转换清单并锁定 DL3DV 开发清单。

<a id="ue-face-audit"></a>

- **数据阻塞处理（2026-12-28 晚，已解除）**。
  - **WildRGB-D 共享转换与准入**：H100 登录节点把已解压的 `cellphone/cake/carrot/apple` 按 23j 契约转换到共享 `datasets/wildrgbd_fs`；随后把 `cellphone/cake` 的原始 RGB 以 32 分片拷到共享 `datasets/wildrgbd/data/<cat>/scenes/`，并把 347 份 `opencv_cameras.json` 的 `file_path`/`source` 从节点本地 `/data/sata/...wildrgbd_staging_a4` 重写到共享路径（否则其它计算节点读不到）。A4 锁定准入三类：`razor`（既有共享 raw，584/10）、`cellphone`（75/10）、`cake`（252/10），合计 `lists/train.txt` 911 行、`lists/val.txt` 30 行，train/val 无重叠，`_PREP_DONE` 已写；`apple/carrot` 已转换但 raw RGB 未上共享，暂不列入准入清单（保留 `lists/train_5cat.txt`/`val_5cat.txt` 备查）。`23j` 与 `18` 号已同时支持新旧解压布局、`camera_eval_list.json` 与 `WR_CATS`。
  - **DL3DV 开发/测试隔离**：`datasets/dl3dv_a4_lists/dev24.txt` 与 `test24.txt` 各 24 个场景，原始 ID 无重叠（test24 即 E6-5-1 最终 24 场景的 2K 路径）；`e651_final_ids.json` 保留原始 ID。
  - **UE 身份与脸区标注**：`ue_417_fs` 416 个有效转换场景（417 个原始 case 中 `9C48B1DF...Amelia` 的 `cameras.json` 为旧的裸 list 格式，被 23i 排除；其中 275 个来自 `char_asset`、141 个来自 `character.char_path`）解析出 38 个角色；五最终身份 Wallace 7 / Fei 6 / Zhen 7 / Maria 6 / Rowan 8 共 34 场景，seed=777 抽 dev=emory（3）/natalia（5）/tori（1）共 9 场景，其余 373 场景训练。新增 [146b](146b_annotate_a4_ue_face.py)（YuNet + BiSeNet ONNX 19 类 + ONNX MediaPipe 478 关键点 + 时域一致性；20 分片全量完成）与 `dubai_h100/25_e6_2_a4_ue_face.sh`（默认 16 分片、自动控 OpenCV/ORT 线程）。全量 416 场景 **79,727 帧**均写出 768² mask + regions npz（416/416 complete）；接受 **27,814 帧（34.9%）**、394/416 场景有非空脸区；768² 脸高 `<64` 15,040 / `64–127` 12,685 / `≥128` 89 帧；眼镜 2,345 帧；子区来源 landmark 9,462 / parser 17,531 / mixed 821；QC 另有 `ue_face_frames.csv`、416 张 overlay 与 `manual_review_final_test.txt`（2,007 行，最终身份中未走 landmark 的已接受帧，待人工复核）。
  - **strict manifest 通过**：`146` 全量审计（`--require-regions --strict --audit-workers 16`，`complete_audit=true`）→ `status=ok`、`blockers=0`、`dl3dv_train_count=0`；manifest `stage1_e6_2_r0/a4_data/a4_manifest.json`，sha256 `bd84bfe1467a6ff0320edcea9dea90e8b10a69bcf2905e243cc87840ad70fc2f`。写入清单：UE 373/9/34、Hypersim 605 train+75 val、G-Objaverse 10,322（1 个缺 RGB 帧场景由 strict 剔除并记入 `dropped_failed_scenes`）、BlendedMVS 193（1 个缺深度帧场景剔除）、WildRGB-D 911 train+30 val、DL3DV dev/test 24/24。`146` 审计用目录级缓存 + 16 线程，`verify_manifest --strict` 6.6s 通过。
  - **仍待**：UE `≥128` 大脸只有 89 帧（`64–127` 有 12,685 帧）；按 §2.2 在结论中披露，不得把 `<64` 小脸结果外推五官细节；最终测试关键帧人工复核清单待走查。200 步短测首轮 134244465 因 E8 完整 state 尾键被拦（见下条），修复提交 `fa33dfca` 待 push 后重提。
- **A4 200 步短测首次作业 134244465（FAILED，01:19–01:20，h100a008）**：8 卡 preflight 在 `build_model_from_state` 以 `strict=True` 加载 E8-1-A1 50K EMA 时被拦：E8 EMA 217 键、当前 `KnownCameraTwoExpert` 模型 163 键，missing=0、unexpected=54（`attention2/3.coeffs_*` 16 个 + `loss_computer.perceptual_loss_module.vgg.*` 38 个）；A1/A2/A4 完整 state 同样保留 VGG 尾键（A1/A2 66 个）。官方 `load_ckpt` 本来用 `strict=False`，因此新增 [143](143_a4_geometry_core.py) `load_state_compatible`：missing 必须为 0，只允许上述已知非推理前缀，其余 extra 立即报错；[144](144_train_a4.py) 的 external/original 加载与 [145](145_eval_a4.py) 的 ckpt 加载同步改用它。CPU 对拍确认：E8 加载成功、`export_full_state` 的 sha256 与原 E8 state 相同、未知 extra 被拒；`test_143_a4_core.py` 增加回归。**待用户 push `fa33dfca` 后重新提交 200 步短测**（旧失败目录 `e6_2_a4_short_20261229_011614` 保留作证据）。
- **A4 200 步短测第二次作业 134244541（FAILED，02:03–02:05，h100a010）**：修复尾键后模型加载/初始冻结验收通过，随后在 `detect_frozen_perturbation` 的负例比对触发 `_max_abs` 跨设备错误（模型的 cuda tensor 与 CPU `base_state` 直接相减）。修复：`_max_abs` 统一先 `.cpu()`；同时把 `preflight_all` 的 CPU batch 在 `input_tensor_hash` 后搬到当前 rank 设备（此前只对后续 `fb_dev` 搬运）。`143/144` 已改（提交 `1ed67698`），待 push 后第三次提交短测。
- **A4 200 步短测第三次作业 134244658（FAILED，03:16 起，h100a010，耗时 00:13:26，输出 `stage1_e6_2_r0/e6_2_a4_short_20261229_031647/`）**：rank 0/5（都按 `SOURCES[rank%5]` 抽到 ue）的固定样本选中了脸区帧不足的 UE 场景，连续 24 次抽窗均报「UE 目标脸区无可靠 GT frame=57」后抛 RuntimeError；其余 6 个 rank 做完本地预检后在 NCCL barrier 等满 600 s 被 watchdog 终止（rank6 SIGABRT），GPU 0/5 空转、其余卡 100% 占用（73.7 GiB）。修复（提交 `ebfb3b13`）：UE 场景按 `face_annotation.json.n_accepted < 5`（抽窗需 ≥3 输入 + 2 目标互异脸区帧）保留在清单但排除抽样，排除数写入 preflight / run_config 的 `ue_excluded_scenes`；`load_descriptor` 在 24 次抽窗都失败后按 `base_seed + 7919*(k+1)` 确定性换场景重试至多 8 个场景；`fixed_sample_for_rank` 把实际 `scene_idx` 写回 descriptor，重载时按同一 seed 复算输入哈希保持一致。失败目录保留。待 push 后第四次提交短测。
- **A4 200 步短测第四次作业 134245158（FAILED，07:36:54 起，h100a003，耗时 00:12:59，输出 `stage1_e6_2_r0/e6_2_a4_short_20261229_070809/`）**：前几轮的门禁都过了——UE 抽窗排除 25 个 `n_accepted<5` 场景生效，8 卡写出 `reference_rank_0..4.pt` / `reference_common.pt`（07:37–07:38）。随后卡死在标定后的 `dist.all_gather_object(cal_row)`：watchdog 报 `ALLGATHER SeqNum=4 NumelIn=1 NumelOut=8 ran for 600066 ms`（07:38:44 入队，07:48:44 超时，rank 2/3/4 SIGABRT）；rank 5 在 `all_gather_object → input_tensor.resize_(max_object_size)` 抛 `CUDA out of memory. Tried to allocate more than 1EB memory.`。这是 pytorch#145965 的已知现象：size allgather 拿到损坏/错位值后被当成尺寸。修复（提交 `3914ac69`）：`_gather_obj` 不再调 `all_gather_object`，改为显式「size allgather → 校验 0<n≤16 MiB → uint8 数据 allgather」，首包打印 8 个 rank 的载荷字节数；标定只在 rank 0..4 做、5..7 直接跳过，标定后补一次 `dist.barrier()` 对齐。gloo 双进程 CPU 测试通过。待 push 后第五次提交短测。
- **A4 200 步短测第五次作业 134245548（FAILED，09:55:04 起，h100a003，耗时 00:13:20，输出 `stage1_e6_2_r0/e6_2_a4_short_20261229_092549/`）**：新 `_gather_obj` 与标定后 barrier 都已生效，reference 写出正常（09:56–09:57）。随后 rank 1–7 全部在 `dist.barrier()`（watchdog：`ALLREDUCE SeqNum=4 NumelIn=1 NumelOut=1 ran for 600 s`，10:07:16–20 超时）等待，rank 0 没有任何 watchdog 输出即没进 barrier → 卡在 `calibrate_loss_coefficients`。差别：rank 0 是 ue 源且只有它 `load_target_images=True`，所以只有它的固定样本带 target depth/face，4 次 backward（input/depth/coverage/face_front）全在 rank 0 上；其中 face_front 只有 ue 会走 `tile_visible_contributions`，该函数用 PyTorch 对整张 768² 全图 2304 个 tile 逐块重算 gsplat alpha 合成且带 autograd，而调用方只读 `Fm[face_mask]`。修复（提交 `ba86e10e`）：`tile_visible_contributions` / `visible_front_from_meta` 加 `pixel_mask`，只算被 mask 命中的 tile（tile 间互不影响，未算像素留 0，mask 内与全图逐位一致，CPU 合成对拍 max abs diff 0）；`calibrate_loss_coefficients` 加 fwd/terms/4 个 grad 的分段计时；144 的 `init_process_group` timeout 由默认 600 s 放宽到 1800 s。待 push 后第六次提交短测。
- **A4 200 步短测第六次作业 134246005（FAILED，12:12 起，h100a008，耗时 00:02:44，输出 `stage1_e6_2_r0/e6_2_a4_short_20261229_113642/`）**：face-tile 过滤生效——`tiles=14/2304 Kmax=14739 per_chunk=1`；五源标定全部通过并很快（fwd 1.5–1.6 s，g_in 0.7–0.8 s；hypersim/ue 的 g_depth/g_cov 各 0.7 s；仅 ue 有 g_front 0.7 s，`n_front_pix=1522`）；`_gather_obj` 首包 sizes=[304,307,306,306,304,4,4,4]，`calibration.json` 已写出。随后在 preflight 1-step 检查失败：`preflight 后段更新量异常`，`decoder_ln` l2=0.0（其余组 max_abs 7.45e-9，正好 fp32 1 ULP）。原因：诊断步用 `lr_factor(1)*1e-5 = 5e-9`，AdamW 首步更新≈lr，对 LayerNorm 权重 1.0（ULP 1.19e-7）不足 0.05 ULP 被舍入成 0。修复（提交 `1b6192b2`）：诊断 1-step 改用 peak lr=1e-5（不写 resume；方案 §3.3 要求的是 S3 适配/S3/DPT/几何行在有效学习率下实际改变），并打印 synced 梯度与 1-step 更新量。待 push 后第七次提交短测。
- **A4 200 步短测第七次作业 134250674（FAILED，03:35 首次起 / 05:38 第三次起跑，h100a011，耗时 00:35:05，输出 `stage1_e6_2_r0/e6_2_a4_short_20261230_030204/`）**：作业被 requeue 两次（日志 3 次 worker 启动 03:35 / 04:48 / 05:38）。第三次 **preflight 全过**（`✅ A4 preflight 全部通过`）：全权重梯度 s3_adapters=3.198 / stage3=34.33 / dpt=7.584 / decoder_ln=0.579 / geom_rows=8.123；peak-lr 1-step 更新 s3_adapters=7.26e-3 / stage3=9.89e-2 / dpt=6.29e-2 / decoder_ln=3.17e-4 / geom_rows=3.24e-3；`calibration.json` / `preflight.json`(88KB) / `run_config.json` 已写出。进 train 后 rank 0/5（ue）在「固定参考输入散列不一致」失败：ref hash `d697f4…` vs 重载 `f1e209…`——`fixed_sample_for_rank` 回写了重采样后的 `scene_idx`（318→102），而抽窗 rng 种子带 `scene_try`，重载从 scene_try=0 起就在同场景抽到另一个窗口。且失败 rank 的 `finally: dist.destroy_process_group()` 在 NCCL 有未完成 collective 时阻塞，torchrun 看不到退出，其余 6 rank 卡在 `_gather_obj` 的 size allgather，1800 s 后 watchdog SIGABRT。修复：`0e896747` 抽窗 rng 改为 `base_seed + 104729*scene_idx + attempt*1000003`（CPU 重放：原 desc→回写→重载 hash 一致 `1f15d6…`）；`9e595a29` 异常时 `os._exit(1)` 快退，不再走 `destroy_process_group`。待 push 后第八次提交短测。
- **A4 200 步短测第八次作业 134254099（FAILED，17:24:41 起，h100a010，耗时 00:05:19，输出 `stage1_e6_2_r0/e6_2_a4_short_20261230_155740/`）**：preflight 通过；step 0 写出 `ckpt_0000000000000000.pt`（3.0 GB）与 `resume.pt`、`frozen_checks.jsonl`、figures；`quality.jsonl` step0 self=30.806 / heldout=21.867（group 30.081 / 20.852）。随后第一个训练 batch 的 DataLoader worker 崩在 `load_window_sample` 的 `torch.inverse(avg)`：`LinAlgError` 奇异矩阵——`_build_avg_camera_frame` 的 Gram-Schmidt 退化（窗口 down 平均与 forward 平行 → down_avg≈0）。修复（提交 `26f6bf8e`）：先看平均相机帧旋转块 `det`（正常 |det|=1），`|det|<0.5` 或非有限 → `SampleRejected` 重采；再兜底 catch `torch.linalg.LinAlgError` 与非有限逆。待 push 后第九次提交短测。
- **A4 200 步短测第九次作业 134292592（FAILED，06:22:31 起，h100a008，耗时 00:11:01，输出 `stage1_e6_2_r0/e6_2_a4_short_20261231_062231/`）**：preflight 过；ckpt0 / resume / frozen_checks / figures 写出；quality step0 self=30.806 / heldout=21.867；训练进入步循环（`train_log.jsonl` 16 行，到 step=16，mean_step_s≈0.38–0.46 s）。随后某 rank 的 DataLoader worker 抽 ue 连续 8 场景 × 24 窗全失败：`UE 目标脸区无可靠 GT frame=44` → RuntimeError。根因：UE 的目标只按「窗口内近正面 / 斜侧」两个位姿帧挑，不要求有质检脸区（只有 34.9% 帧 accepted、31 个场景 accepted_frac<0.05），随机窗常整场景打空。修复（提交 `5e17bdf2`）：读 QC `ue_face_qc/frames_shard*of20.csv` 的 accepted 帧表（由 manifest ue train_list 反推 a4_data 目录）；UE 抽窗把 target 池限定在 accepted 帧，并重抽最多 64 次直到 ≥3 输入 + 2 目标均 accepted（对应 §“至少 3 个输入和 2 个目标有可靠脸区”）。CPU 验证：50/50 次抽窗达标，5/5 ue descriptor `load_descriptor` 首次 attempt 即成功。待 push 后第十次提交短测。

- **2026-12-31 · A4 第十次短测 `134294771`**。H100 版本 `b4d5e5f0` 含 `5e17bdf2`，`E6_2_A4_MODE=short bash dubai_h100/22_e6_2_a4.sh`。前三次 sbatch 因 MaxJobCount 未获作业号，第四次受理，sacct 显示 PENDING。目录、日志和抽窗回放见 [§8](E6_2_A4_FACE_GEOMETRY.md#8-回填表)。
- **复盘与共用修复**。前九次中，第 3、9 次为 UE 脸区抽窗，第 8 次为平均相机退化，其余涉及权重兼容、验收实现、通信、标定耗时与重放种子。A5 独立加载且已完成 60K。A6 [第 4104 步](E6_2_A6_CONTEXT_NOVEL_REFINEMENT.md#L1070) 遇过同类退化。后续代码 `d56401e2` 让 A4/A6/A7 在求逆前共用检查，A4 评测读取训练同源 QC。A7 最多同场换窗一次，未将 A4 的脸区条件套用到其他实验。WSL 通过 144/145 测试、159 全套、159d 历史恢复与 167 的 27 项测试。本轮未启动 A5/A6/A7 或颜色训练。

- **2026-12-31 · 134294771 完成训练，独立重载失败**。h100a013，7 分 20 秒，退出码 1:0。五源 1,600 个样本，训练期第 0/1/100/200 步 SH 和 token 零差。合并导出的 176 行几何更新被误判为 E8 固定底表变化，CPU 拆分重建核验 raw 和 EMA 通过。修复 `4f7b5851`，需干净重跑，200→201 待验。开发集四域合计 75 窗实际加载通过，单卡评测申请 240 GiB 超限，修复 `71c3da3c`，无基线作业号。[完整证据与单窗 PSNR](E6_2_A4_FACE_GEOMETRY.md#8-回填表)。

- **2026-12-31 · A4 第十一次短测及开发基线**。版本 `70a7f779`。八卡 `134296814` 200 步训练完成，五源与冻结、raw/EMA 重载通过，201 步与不中断路径的参数、EMA、优化器散列未对齐，退出 1:0。单卡 `134296815` 退出 0:0，E8 / A1 / A2 各 75 窗，UE 三身份等权共同 MAE 425 / 867 / 569 mm，DL3DV 留出 25.045 / 24.362 / 16.624 dB。阈值字段从逐视角记录重算，详见 [§8](E6_2_A4_FACE_GEOMETRY.md#8-回填表)。下一轮用 `38400fe2` 区分状态恢复、反向和更新差异，验收标准未放宽。

- **2026-12-31 · A4 第十二次短测**。版本 `52e633c9`，八卡 `134300334`，退出 `1:0`。第 201 步起点、输入和损失相同。独立重算的裁剪后梯度相对 L2 差 0.24562%，同进程无更新重复反向也有 0.24825%。固定原梯度后参数、EMA、AdamW 完整散列均复现。保留严格验收，下一步用 `8e65e1e6` 只读分段诊断，详见 [A4 §8](E6_2_A4_FACE_GEOMETRY.md#8-回填表)。

- **2027-01-01 · A4 第 201 步专项诊断**。八卡 `134304153` 完成，退出 `0:0`。原批次有渲染的 5 卡目标深度和覆盖率反向均有差异。固定高斯属性梯度后，8 卡 DPT 输出梯度一致，传到 S3 输出时均出现差异。本机 RTX 3090 用 10 视角合成输入，固定上游梯度。两处双线性上采样均替换反向后，DPT 传回 S3 的相对 L2 差从 0.234–0.238% 降至 0。另对 S3 启用确定性反向，八层注意力 Q 梯度差和第二层 QKV 权重梯度差均归零。详见 [A4 §8](E6_2_A4_FACE_GEOMETRY.md#8-回填表)，原批次复验见下条。

- **2027-01-01 · A4 原批次算子对照**。H100 八卡 `134304965` 退出 `0:0`。同时替换两处上采样反向，24/24 次 DPT 回传差异归零。固定 S3 输出梯度并启用确定性反向，64/64 次注意力 Q 梯度差和八卡第二层 QKV 权重梯度差归零。5 卡目标渲染仍有独立差异，未通过整步恢复验收，60K 未启动。见 [原始数据与分卡结果](E6_2_A4_FACE_GEOMETRY.md#8-回填表)。

## 2026-12-28 · E6-5-1 双前向几何/颜色交叉组合评测

**来源：蓝区 H100 作业 134243781（COMPLETED，7 分 37 秒），`stage1_e6_2_r0/e6_5_1_dual_forward_20261228_082827/`；本机交付 `D:\dataset\实验结果\E6-5-1-双前向几何颜色交叉组合评测\`（summary / acceptance / figures 144 张 / per_scene 288 份 / ply 12 份）。** 脚本 [140 号](140_eval_dual_forward.py)（运行快照 sha256 `ecb9f5e6…`，运行后仅修报告展示两行，当前仓库 `b0edcde4…`），提交入口 `dubai_h100/20_e6_5_1_eval.sh`，配置 sha256 `d9b297f0…`；代码版本 `c6a8126d…-dirty`（服务器工作区另有 18 号 / 91b 未提交改动）。口径：DL3DV 24 + Hypersim 12 场景，10 输入 / 10 留出同窗口，768 输入，整组 MSE→PSNR、场景等权；权重取 paired.json source（E8 `41b77f73…`、A1 `258a7f87…`、A2 `05e1152e…`），另从 paired-b4 自动加两个单模型参照 B4_8K（`d66f5230…`）/ B4_12K（`e8b4c27b…`），只做单模型前向不做组合验收。

**验收（216 组 = 36 场景 × 6 组合）0 失败**：合并场几何 5 字段 vs G 独立基准 max_abs 全局 0；feature vs C 0；渲染 hook 逐元素 0 且 bitwise；同源回放主目标 108/108、self 108/108 逐位相等；alpha 0、ED/alpha 216 组全 0；live 场 216/216 未变。历史 `paired.json` 对拍 dl3dv 480 项 + hypersim 360 项，**PSNR 与几何 abs_diff 全 0.0、越界 0**（含 B4_8K↔B4_val、B4_12K↔B4_last）。首次作业 134243765 因 Hypersim 空深度桶 `in_near_mae_m` 非有限被拦；修为「非有限列整列剔除并记录」（`metrics_dropped_nonfinite`：in_near_* / tgt_near_* / tgt_mid_* 共 9 个次级桶列，主指标全保留）后重提。

| 组合 (G/C) | DL3DV self | DL3DV 留出 | Hypersim self | Hypersim 留出 | HS 覆盖率 |
|---|---:|---:|---:|---:|---:|
| E8/E8 | 28.2506 | 26.2060 | 26.2014 | 18.9751 | 0.9443 |
| A1/A1 | 27.2970 | 25.5200 | 24.5665 | 19.1980 | 0.9471 |
| A2/A2 | 16.2877 | 16.0091 | 16.4092 | 13.2138 | 0.8085 |
| **A1/E8** | 27.0838 | 25.4184 | 24.2578 | 18.8645 | 0.9471 |
| A2/E8 | 18.2325 | 17.7425 | 17.7839 | 13.7116 | 0.8085 |
| E8/A1 | 27.5627 | 25.7637 | 25.0160 | 18.8751 | 0.9443 |
| ref:B4_8K | 27.3059 | 25.5248 | 24.5797 | 19.2043 | 0.9471 |
| ref:B4_12K | 27.3081 | 25.5257 | 24.5797 | 19.2011 | 0.9471 |

- **直接换色掉分**：A1/E8 − A1/A1 留出 DL3DV −0.1016 [−0.1411, −0.0639]（3/24 胜）、Hypersim −0.3335 [−0.6037, −0.1283]（2/12），self −0.2131 / −0.3087。同一换色操作在 E8 几何上的相对收益更高。逐场景比较这两种几何下的换色收益，DL3DV 平均相差 +0.5439 dB，Hypersim +0.4336 dB，36/36 个差值均为正。公式和区间见 [§3.4](E6_5_DUAL_FORWARD.md)。
- **B4 的极小增益仍优于直接换色**：B4_8K − A1/E8 留出 +0.1064 [+0.0683, +0.1466]（20/24）、+0.3398 [+0.1317, +0.6136]（10/12）；B4_8K − A1/A1 与历史一致（+0.0048 / +0.0063）。
- **反向对照**：E8/A1 − E8/E8 留出 −0.4423（0/24）/ −0.1000（跨 0，3/12），self −0.6879 / −1.1854；两方向掉分不对称，颜色优劣随几何变化。
- **A2 几何换 E8 颜色**：A2/E8 − A2/A2 留出 +1.7334（24/24）/ +0.4978（11/12），self +1.9448 / +1.3747；一致性 AbsRel 与覆盖率、漂浮点逐位不变（换色不动几何），仍比 E8/E8 低 8.46 / 5.26 dB。覆盖缺口仍在，几何与外观各自的误差贡献尚未拆分。
- **耗时显存（H100 PCIe）**：5 模型常驻；forward 中位 0.340 s（source）/ 0.348 s（ref），合并渲染 0.076 s 主目标、0.080 s self；分阶段峰值 8.15 / 9.13 / 6.98–7.20 GiB（最大值 9.13 GiB）。⚠️ 首版 `summary.md` 两处展示问题（历史对拍行误印「未提供」、全程峰值取到汇总时刻残值 7.30 GiB）已修代码并用同一份数据重生成交付目录的 summary/timing；原始 `script_sha256` 仍记 `ecb9f5e6…`，详见 §3.3。
- **遗留**：海思 34 例全量（`hisilicon_bench/80_batch_e6_5_1.sh` 本机 WSL，约定后跑；case1 冒烟通过）；覆盖分区误差贡献拆分（§3.2 提到的诊断，本轮未实现）；独立人像。E6-5-2 后续已完成后见 2026-12-28 短测/正式 12K 条目。详情见 [E6_5_DUAL_FORWARD.md](E6_5_DUAL_FORWARD.md) §3.3 / §4.3 / §7。

## 2026-12-28（补 3）· B4 12K 海思 34 例：冻结成立，颜色 +0.013 dB

**来源：本机 WSL `hisilicon_bench/79_batch_e6_2_b4_ply.sh` 批量 34 例（768 输入 → 704 渲染，10 输入 self），`gate1_v2/cons91_d.json`（8 输入 / 2 目标）、`gate1_v2/diag_B4_12000.json`（71 号前 6 场景）；权重本机 12K `ckpt_0000000000012000.pt`（sha256 `e8b4c27b…`）。** 产物归档 `D:\dataset\实验结果\E6-2-B4-ABLATION_768_P8_GPP16-12K-重建ply\`（34 case，各 PLY + 2×2 图 + log + metrics）。本机无 B4 8K 权重，海思只跑 12K。

| 海思 34 例 | self PSNR@704（dB） | 8 输入留出 PSNR（dB） | 91 AbsRel ↓ |
|---|---:|---:|---:|
| E8 50K | 24.8561 | 19.0759 | 0.5261 |
| A1 60K | 23.5679 | 18.7322 | 0.4534 |
| B3 12K | 18.8448 | 15.5872 | 0.3904 |
| **B4 12K** | **23.5812** | **18.7326** | **0.4534** |

- B4 12K − A1 = **+0.0133 dB**（CI [+0.0093, +0.0180]，32/34 胜，2 负，极差 −0.005~+0.072）；B4 − E8 = −1.2749（0/34）；B4 − B3 = +4.7364（34/34）。与服务器 DL3DV 留出 +0.0048 dB 同向，只训 192 行颜色补不回相对 E8 的差距。
- 冻结独立成立：B4 对 A1 的 91 号 AbsRel 逐 case 配对差 0.0000（34/34），p90 1.6603 / cv 0.8990 一致；71 号 6 场景 diag 去掉 ckpt 名后与 `diag_A1_60000.json` 完全相同（depth_z_median 4.5137、scale_exp_p90 0.072071、opacity_alpha_median 4e-6）；留出 PSNR +0.0004 dB 属颜色侧。详见 [B4 文档](E6_2_B4_COLOR_ONLY_FROM_A1.md) §海思 34 例补测。

## 2026-12-28 · B4 结果与二阶段对照

蓝区 H100 训练 134243555、评测 134243556 均完成。选中 8K 和末档 12K 相对 A1 都只变更 192 个颜色行。另在本机复核 A2 60K 与 B3 4K、12K 的 EMA，除高斯头外 228 个张量完全相等，高斯头仅每 23 行中的第 4 至 15 行变化。详见 [B4 数据来源、配对区间和代码复核](E6_2_B4_COLOR_ONLY_FROM_A1.md)。

- **留出画质**。同窗口 DL3DV 24 场景，B4 8K 为 25.5248 dB，比 A1 高 0.0048，比 E8 低 0.6812（0/24 胜）。Hypersim 12 场景为 19.2043，比 A1 高 0.0063，比 E8 高 0.2292（区间跨 0）。B4 与 B3 差异混合了几何、共享特征和初始颜色，不能归因于几何一项。
- **几何**。B4 继承 A1 的 Hypersim 留出 MAE 1.112 m、覆盖率 0.947、漂浮点 0.192，DL3DV 一致性 AbsRel 0.265。B3 同样继承了 A2 的覆盖缺口。按 [90 号](90_eval_depth_geometry.py)，覆盖率是 GT 有效且渲染 alpha > 0.5 的像素占全图的比例。MAE 在各自有效区域计算，需补共同掩码 MAE 和各自漏覆盖区域占比。
- **B1 进度**。19 号冒烟 134243604 通过，正式日志至 8,580 步（06:26 UTC），确认 A1 60K 起、V1 开、深度权重 1500。B1 允许几何变化，和 B4 的整套方案做对照，不视为单变量实验。

### 海思 34 例的输入视角和留出视角

本机复算已有 `hisilicon_bench` 各 case 的 `metrics_*.json` 及 `gate1_v2/cons91_{a,b,c,d}.json`。34 条独立路径各 10 帧，按场景等权。两行 PSNR 分辨率与输入数不同，分别横向比较。

| 口径 | E8 50K | A1 60K | A2 60K | B2 60K | B3 12K | B4 12K |
|---|---:|---:|---:|---:|---:|---:|
| 10 输入，704 全图 self PSNR（dB） | 24.86 | 23.57 | 16.56 | 14.50 | 18.84 | 23.58 |
| 8 输入，768 两帧留出 PSNR（dB） | 19.08 | 18.73 | 14.38 | 13.01 | 15.59 | 18.73 |
| 8 输入，91 号一致性 AbsRel ↓ | 0.5261 | 0.4534 | 0.3904 | 0.4436 | 0.3904 | 0.4534 |

A2 的一致性改善没有转化为留出画质提升。91 号比较同一模型在两组视角的渲染深度，没有真实深度参照。8 输入的留出结果不能代替 10 输入的独立人像插值验证。B4 海思 34 例的 B4 12K 已补测（见 [B4 文档](E6_2_B4_COLOR_ONLY_FROM_A1.md) §海思 34 例补测：self 23.5812、留出 18.7326、AbsRel 0.4534，B4 − A1 +0.0133 dB，32/34 胜）；8K 海思未单独跑，E6-5-1 报告另列 B4 8K/12K 的 DL3DV/Hypersim 单模型参照。

## 2026-12-28（补）· 海思 34 例 A2 PLY 几何统计 + 74 号 91 配对键修正

**来源：本机 `D:/output/results/hisilicon_bench` 的 `e8a1_50k_v2` / `e6_2_a1_60k` / `e6_2_a2_60k` 各 case `metrics_*.json`（ply_stats）与 `gate1_v2/cons91_{a,b}.json`。** 峰哥目检 A2 60K 的 PLY（海思 34 例，对照 E8-1-A1 50K）：墙面/地面/树丛的 float 明显变少。

- **ply_stats 同 case 配对（n=34，比值中位）**：A2 60K 相对 E8-1-A1 50K：`scale_mean` 0.307（34/34 更小）、`r_p90` 0.807（33/34 更小）、`r_p50` 0.985（22/34）、`alpha_mean` 0.795（28/34）、`frac_far_r2` 0.996（19/34，基本不变）；n_points 同为 1,474,560。A1 60K 对应 `scale_mean` 0.799、`alpha_mean` 0.638。[71 号](71_export_abc_ply.py) 的 `scale_mean` 是高斯平均尺度，A2 降至起点的约 31%。`r_p90` 是高斯中心到归一化原点距离的第 90 百分位，不能当作高斯尺度的长尾。目检漂浮点减少可能与尺度、透明度及中心分布共同有关。
- **91 号 v2 跨视角一致性（海思 34 例，8 输入 / 2 目标）**：均值 起点 0.5261 → A1 60K 0.4534 → A2 60K 0.3904。按位置配对：A2 60K − 起点 = −0.1357（31/34 例更好）；A1 60K − 起点 = −0.0726（30/34）；A1−A2 = +0.0630（A1 仅 6/34 更好）。海思域内 A2 的几何自洽性最强，A1 也显著优于起点。
- ⚠️ **`74_e6_2_gate_v2_report.py` 的 91 配对块原有 bug**：按 `row["scene"]` 配对，但该字段只是 basename（全是 `opencv_cameras.json`），34 行压成 1 行 → 旧输出（A2−起点 +0.3137、8/34 等）**作废**。已改为按行序配对（同一 `scenes_file`；`dist_p5/p50` 核对过为同一 case）。
- **海思 34 例 self PSNR@704（72 号）**：起点 24.86 → A1 60K 23.57（−1.29，0/34 胜）→ A2 60K 16.56（−8.30）。颜色仍崩：**几何观感好 ≠ 渲染可用**。
- A2 的域内自洽性更好，仍未通过 Hypersim 覆盖率判据。A1 在覆盖率未显著下降时也改善了一致性（30/34）。

## 2026-12-28（补 2）· B3 12K 海思 34 例入列：冻结在海思侧独立成立，颜色 +2.29 dB

**来源：本机 WSL，`43_batch_b003.sh` 批量推理（`e6_2_b3_12k`，768 输入 → 704 渲染，10 输入 self）、`gate1_v2/cons91_c.json`（91 号，8 输入 / 2 目标）、`gate1_v2/diag_B3_12000.json`（71 号前 6 场景）；权重 `B3_12000.pt` 全量 sha256 校验通过。** 口径与 A1 / A2 / B2 完全一致。

| 口径 | E8 50K | A1 60K | A2 60K | B2 60K | **B3 12K** |
|---|---:|---:|---:|---:|---:|
| self PSNR@704 均值（dB） | 24.856 | 23.568 | 16.556 | 14.501 | **18.845** |
| 8 输入留出 PSNR（dB） | 19.08 | 18.73 | 14.38 | 13.01 | **15.59** |
| 91 一致性 AbsRel ↓ | 0.5261 | 0.4534 | 0.3904 | 0.4436 | **0.3904** |
| 71 depth_z 中位 / p90 | 无档位 | 4.514 / 10.695 | 4.447 / 10.367 | 40.117 / 120.442 | **4.447 / 10.367** |
| 71 scale 中位 / p90 | 无档位 | 0.0069 / 0.0721 | 0.0051 / 0.0247 | 0.1546 / 0.3012 | **0.0051 / 0.0247** |

- **冻结在海思侧独立成立**：B3 12K 对 A2 60K 的 91 号 AbsRel 逐 case 配对差 = **+0.0000**（34/34 完全相同），71 号六项分布逐位相同，`ply_stats` 六项（n_points / alpha_mean / scale_mean / r_p50 / r_p90 / frac_far_r2）逐 case 最大绝对差 = 0。目标视角 PSNR 差 +1.21 dB 属颜色侧。
- **颜色恢复**：B3 − A2 self PSNR 配对差 **+2.289 dB**（33/34 例更高，最大 +5.16 / 最小 −0.07），与服务器 91b 的 DL3DV 留出 +2.76 dB 同向、量级相当。
- **仍未追上起点**：B3 − E8 = **−6.011 dB**（0/34 更高，区间 −3.01 至 −10.31）；B3 − A1 = −4.723 dB（0/34）。A2 几何缺陷会被保留，当前颜色头未能追回画质。几何与颜色各自的贡献尚未分离。
- **B2 相对 B3**：B3 − B2 = +4.344 dB（32/34）。B2 的 V1 未阻止几何漂移（depth_z / scale 放大一个量级），B3 的严格冻结避免了这一点，两臂差异同时含颜色初始化与冻结两项，不归因于单一变量。
- **颜色初始化口径**：13c 是 `base = A2 EMA` → `ema = rows.rgb.clone()`，无清零分支，B3 保留 A2 颜色行。`D:\dataset\模型结果\E6-2-B3-...\README.txt` 里「颜色行从零初始化」一句与代码及方案文档不符（清零只属 B2 的 `HISI_B200_COLOR_ZERO_INIT`），以方案文档与代码为准。

## 2026-12-28 · E6-2-B3 结果：冻结成立、颜色部分恢复；A1 几何收益成立，A2 覆盖率下降

**来源：蓝区 H100 91b 配对评测（作业 134243509），`stage1_e6_2_r0/formal_B3_color_20261227_175203/paired.json`。** 口径：DL3DV test 24 场景 + Hypersim test 12 场景，每场景 10 输入 / 10 留出同窗口，768 输入，整组帧 MSE → PSNR，场景等权；括号为相对 E8-1-A1 50K 的配对差与 bootstrap 95% 区间。训练 B3（134243219）：A2 60K EMA 起，只训 192 行颜色权重，12K 步，lr 1e-4，0.43 s/step，`validation.jsonl` 16 次几何最大差全为 0；选中档 10K。首次评测因 DL3DV test 3 个场景缺 6 帧失败（迁移坏文件，当时只清了训练 json），17 号剔除后重提。

| 模型 | DL3DV 留出 dB | HS 留出 dB | DL3DV 一致性 AbsRel ↓ | HS 留出 MAE (m) ↓ | HS 留出覆盖率 ↑ | HS 漂浮点 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| E8-1-A1 50K | 26.21 | 18.98 | 0.289 | 1.684 | 0.944 | 0.301 |
| A1 60K | 25.52（−0.69） | 19.20（+0.22，n.s.） | 0.265（−0.024） | 1.112（−0.57） | 0.947（n.s.） | 0.192（−0.11） |
| A2 60K | 16.01（−10.20） | 13.21（−5.76） | 0.212（−0.08） | 1.171（−0.51） | **0.808（−0.14）** | 0.115（−0.19） |
| B2 4K | 21.12（−5.09） | 17.16（−1.82） | 0.189 | 1.337（n.s.） | 0.915（−0.03） | 0.129 |
| B2 60K | 16.86（−9.35） | 18.40（−0.58） | 0.168（−0.12，区间贴 0） | 1.302（区间贴 0） | 0.942（n.s.） | 0.177 |
| B3 10K（= A2 几何） | 18.77（−7.44） | 14.04（−4.93） | 0.212 | 1.171 | 0.808 | 0.115 |

- **冻结成立**：B3 五项几何与 A2 逐位相同，选中档 / 末档非颜色权重逐项等于 A2，192/192 颜色行变化。
- **颜色只恢复一部分**：B3 − A2 配对差 DL3DV +2.76 dB（[+2.47, +3.06]，24/24）、Hypersim +0.83（[+0.62, +1.06]，12/12）；对 E8 仍 −7.44 / −4.93，区间下界远小于 0，不满足替换判据。
- **A2 未通过覆盖率判据**。输入 MAE 最低、漂浮点最少，但留出覆盖率 0.944 → 0.808（区间不含 0）。较低的留出 MAE 在更少像素上取得，尚不能确定覆盖变化贡献了多少。
- **A1 几何收益成立**：覆盖率不变下留出 MAE −0.57 m、漂浮点 −0.11、一致性 AbsRel −0.024，区间均不含 0；代价 DL3DV 留出 −0.69 dB。
- **B2 分域表现不同**。4K → 60K 的 DL3DV 留出下降 4.26 dB，Hypersim 留出上升 1.24 dB。
- [B3 详情](E6_2_B3_COLOR_ONLY.md) 和 [已完成的 A1 起点对照 B4](E6_2_B4_COLOR_ONLY_FROM_A1.md) 见各自文档。

## 2026-12-28 · E6-2 r0 训练复核与评测建议

> 以下保留早期诊断建议。当前顺序以 [路线图](E6_2_TWO_STAGE_TRAINING.md) 为准。下方拆分 B2 退化原因的单变量实验留作后续选项。

**优先评 A1 和 B2 早期档。** 三个作业均完成，尚无同口径留出评测证明重建质量超过起点。
来源为蓝区 H100 只读核对 `stage1_e6_2_r0` 下的正式状态、清单、配置、训练日志及采样器，另复算本机海思逐例 JSON。
三臂均为 768²/p8/gpp16、10 输入、8 卡各 1 个样本，60K 步、30 档权重，状态均为 `finished=1 rc=0 oom=0 nan=0`。

| 臂 | 正式日志 | 40K < step ≤ 60K 的 DL3DV 训练 PSNR 均值 | 同期有效深度样本的输入距离 L1 中位数 |
|---|---|---:|---:|
| A1 | `formal_A1_8gpu_b1/formal_20261226_185959.log` | 24.95 dB（285 条） | 0.028（713 条，三源） |
| A2 | `formal_A2_8gpu_b1/formal_20261224_050550.log` | 16.32 dB（285 条） | 0.026（713 条，三源） |
| B2 | `formal_B_A2_8gpu_b1/formal_20261226_184537.log` | 16.99 dB（936 条） | 0.03275（64 条，仅 Hypersim，不能跨行比较） |

- **统计口径**：取 rank 0 日志，按 `src/datasets/batched_sampler.py` 和当前清单重放各轮 `default_rng(777 + epoch)` 洗牌，每 8 行一批，首行为 rank 0，丢弃尾批。来源为重放推断。A1/A2 各 3,095 条日志的步号及 `depth_valid_frac` 完全对齐，B2 的 242 条有效深度记录均对应 Hypersim。训练 target 随机且允许与输入重合，B2 与 A 的样本、步数预算不同，表中数值不能用作测试集增益。
- **A1/A2**：同从 E8-1-A1 50K 起，A 清单 50,476 行，Hypersim / G-Objaverse / BlendedMVS / DL3DV 约 35.7% / 21.4% / 14.3% / 28.6%。输入距离 L1 取日志 `depth_loss × 500`，单位为归一化场景单位。末 20K 有效记录中 A2 有 600/713 条低于 A1。A2 的 DL3DV 样本无直接监督，但据重放仅 4/60,000 个全局批次全为 DL3DV。海思 34 例 A2 20/40/60K 全图 self PSNR@704 为 17.51 / 16.64 / 16.56 dB，10 个目标帧均与输入重合，只说明外观变化。
- **B2**：正式清单 10,340 行 DL3DV + 900 行 Hypersim，未含 §4 的 UE。带深度样本从计划 24.3% 降至 8.0%，重放有 30,746/60,000 批全为 DL3DV。相同权重下深度样本量约为计划的三分之一，实际梯度强度未测。DL3DV 训练 PSNR 在 (2K,4K]、(4K,6K]、(10K,20K] 分别为 20.51、18.50、16.44 dB。应排查外观恢复不足，现有日志无法区分清零、V1、A2 起点与数据配比的影响。
- **机制**：`12d_register_depth_supervision_model.py` 的 V1 只在送入渲染器时 detach xyz。颜色、尺度、旋转和不透明度仍更新共享特征，下一次预测的深度和偏移可能改变。归一化射线上的距离 L1 不直接约束射线方向，A2 和 B2 都缺少来自 RGB 的位置纠偏。检查固定输入的 xyz、偏移、覆盖率和渲染深度，不能只看距离直方图。

**建议评测顺序（未执行）**

1. 用同一套相机、输入、输出分辨率和 EMA，先比 E8-1-A1 50K、A1/A2 60K、B2 2/4/6/20/40/60K。海思 34 例全图 self 单列，另用有真值的独立人像插值帧及 DL3DV 留出帧评 PSNR、LPIPS 和重影。用验证集选档，固定后再报测试集逐场景配对差值与置信区间。
2. 90 号评 Hypersim 留出视角深度 MAE、漂浮点及覆盖率，91 号评 DL3DV 一致性和有效点数。两者都按预测 alpha 筛选，须复查共同覆盖区域与失效样本。DL3DV 路径统一以 `opencv_cameras.json` 结尾，91 号只记 basename，配对时须保留父目录场景 ID 与窗口，不能只按文件名合并。
3. B003 −0.3 dB 是历史容忍线。产品收益应相对同结构起点判定，明确希望改善的画质指标及允许退化的边界。若 A1 保住画质且留出几何改善，优先保留 A1。若需定位 B2 退化，先从同一 A2 起点、同一清单短程复跑，仅取消颜色清零，再单独检验 V1。加入 UE 前按人物隔离验证和测试，单列三源结果。

## 2026-12-23 · 同事「零保留」答复包：fa_v2 的 FA 来自内部 DDK510；他的 App 内路线是 NPU 主干 + GPU Vulkan FA2；perf hints 实测让我们慢 1.6×

答复包 `D:\dataset\测试数据\前馈重建训练结果\端侧部署\kirin9050_full_open_kit_20261223`（完整源码：Vulkan FA2 v2 shader + C++ runner、
自研 AscendC `Fa2Fp16CubeV2` DelegateOp、NNRt 串行运行时、18/25 段 896² 分段表、工具链 SHA-256）。

**一句话结论：同事明确——公开版 CANN 9.2.0 的 omg 100% 融不出 `LmFlashAttentionFp16`，他的 fa_v2.omc 是内部 DDK510
编的参考包；他在零售机上跑通 896² 靠的是「NPU 跑 QKV/投影/MLP/DPT + Maleoon 955 GPU Vulkan Compute FP16 FA2 跑注意力」
（18 段，冷启动 13.8–14.4 s），短序列另有自研 AscendC Cube FA2（`1×16×788×64` 35.6 ms，L≥3000 时 2.8 s 太慢）。
我们按他的建议关掉 NNRt performance/band hints，256² 的 NPU 计算从 5.2 s 降到 3.3–3.7 s，数值不变。**

- 768² 失败定位一致：公开版 omg 下长序列注意力工作区 1.2–3.8 GiB；我们 422 MB 段失败在 `Executor_Construct`
  （运行期 ION/工作区分配），他建议单段工作区控制在 ≤145 MiB。
- 他的工具链与我们的差别只有 CANN-Kit-tools 7.0.1.0 vs 7.0.1.1；编译走 `atc --framework=5`（内部 atc_ext.bin 出 air，
  再 omg `--framework=1 --use_origin_format=true`），FP16 I/O，无隐藏参数。
- 他的 5 条导出避坑：LayerNorm 用 opset-17 原生 `LayerNormalization`（碎算子版 FP16 掉 8.5 dB）；C≥512 的线性层用
  `[1,L_pad16,C]` BatchMatMul 不用 1×1 Conv；禁 `permute(0,2,1,3)`；上采样用 ConvTranspose2d 或 ResizeBilinearV2Inner
  （手写双线性被 CANN 误编译 cos=0.018）；DPT 可用 DOPT INT8-8。
- hints A/B（256²，5 轮）：关 NPU 计算 3.28 / 3.68 s，开 5.19 s；cos 不变。执行器改为默认关（`g_nnPerfHints`），
  `runB005Bench` 第 8 参 / 103 `-Perf` 可开。
- 下一步（768²）：按他的路线把注意力搬到 GPU Vulkan FA2——每块拆 NPU pre（ln+qkv+RoPE/PRoPE）/ GPU attention / NPU post，
  q/k/v 以 FP16 `[C,L]` 交接；stage1 L=9220、stage2 L=2308 必须走 GPU，stage3 L=580 可用 CubeV2 或同样走 GPU。

## 2026-12-22 · E6 海思深度图与逐例外推视角对比 PPT（34 例）

**交付：`D:\ppt\20261222-E6深度监督-海思深度图与外推视角渲染对比.pptx`（36 页：封面 + 读图说明 + 34 例）。**
每例一页：左侧四列、上下两行 B003 / E6，依次为输入视角 0 的预测深度、输入视角 0 渲染、外推左、外推右；
最右上为相机位姿分布俯视图，右下为输入视角 0 的 GT。深度差与 alpha 图已按评审意见删除，六张图等宽。

**外推相机口径（`hisilicon_bench/74_render_ply_virtual_views.py`）**：海思每例 10 帧全部用于重建，无留出 GT，
因此外推只比画面、不算 PSNR。逐例用 B003 视角 0 的预测深度估计场景中心；取 10 个输入相机相对中心的水平方位角，
去掉最大空隙得到输入覆盖范围；左右端点外各扩展输入跨度的 7.5%（总跨度 +15%），保持端点半径/高度并朝向中心。
接近整圈环绕的 case24（289.1°）/ case31（282.9°）按未覆盖空隙上限封顶，左右各外扩 17.7° / 19.3°。

**合成与出图**：`hisilicon_bench/75_compose_depth_virtual.py` 生成
`D:\output\results\hisilicon_bench\vis_virtual_range\page_caseN.jpg`；深度面板裁自 73b 的
`vis_depth_hisi/caseN_v0.png`；相机位姿小图的数据来自 74 号的 `cam_meta.json`（输入/外推方位、位姿归一化坐标）。
`finesplat/99_build_depth_extrap_ppt.py` 负责套六方 E6 模板生成 PPT。已用 PowerPoint COM 导出 36 页 PNG 自检
（`D:\ppt\_verify\e6_hisi_depth_extrap\`），34 张案例页主图尺寸一致（12.92 × 6.06 in）。

**限定**：海思深度无米制 GT，外推视角无留出 GT；本 PPT 只用于看两臂结构差异与外推失真形态，定量结论仍以
Hypersim / DL3DV 评测为准。

## 2026-12-22（夜）· 同事指导包核对：公开版 omg 不会生成 FlashAttention；App 内 768² 要走 GPU 注意力或主机侧分块

指导包：`D:\dataset\测试数据\前馈重建训练结果\TwinSplat768_FA_v2\kirin9050_ondevice_guidance_kit`（5 问答复 + 5 个参考文件）。

**一句话结论：同事确认公开版 CANN 9.2.0 的 omg（他和我用的是同一套）不会把注意力融成 `LmFlashAttentionFp16`，
他的 fa_v2.omc 用的是内部 DDK；他在 App 内跑 768²/896² 的做法是「拆 18–25 段（单段 ≤60 MB）+ 严格串行 +
长序列注意力放到 Maleoon GPU Vulkan Compute FlashAttention-2」。相机矩阵他同样放 CPU。我们的 256² 链路与他的做法一致，
768² 的差距只在注意力这一层。**

逐条核对：
- Q1 FA 融合：他们试了 16+ 种 ONNX 写法都不触发，日志有 `llmConfigNode not find` / `LmFlashAttentionFp16 ... not find`，
  公开版缺该算子的格式配置表 → 我前面 6 种写法不触发是工具链限制，不是导出问题。
- Q2 编译：同一套 toolkit 9.2.0 + CANN-Kit-tools 7.0.1.0；他建议 `--use_origin_format=true` + FP16 I/O。
  我实测 FP16 I/O 对内存估算无影响（384² p1b 仍 422 MB）。
- Q3 运行：`model_run_tool_internal` 是内部工具，零售机 hdc 直接跑会被拦（rc=126）→ 之前提议的工具进程实验不可行。
- Q4 App 内拆分：rc=1 多为鉴权/能力校验（553 MB 单模型即此类，与我们一致），rc=3 才是内存；建议单段 ≤60 MB、
  单 executor、GPU 注意力、小 batch。我实测：384² p1b（422 MB）在干净进程里单独加载仍在 Executor_Construct 失败，
  p1a（216 MB）可过 → 我们这台机器的 App 配额在 216–422 MB，与他「429 MB 可过」的说法不一致，以本机实测为准。
- Q5 相机矩阵：100% CPU FP64 算好打包喂入，与我们 `B005_CPU_PROJMATS` 完全一致。
- 其它可借鉴的避坑：避免 `permute(0,2,1,3)`、大通道 1×1 Conv、DepthToSpace、Erf GELU。

下一步二选一（可并行）：A. 主机侧按 Query 分块（每块单独调 NPU，无权重注意力模型 + pre/post 拆块），
  复用 NNRt，风险低，768² 预计 20–40 s；B. 按同事方案把注意力放到 GPU Vulkan Compute FA-2（他测 16 头 × 7880² 约 410 ms），
  速度快但要在 App 里新引入 Vulkan Compute。若能拿到内部 DDK，则 NPU 原生 FA + 细拆即可。

## 2026-12-22（夜）· 768² / 384² 导出：被 omg 的内存估算卡住，需要把注意力分块搬到 C++ 侧

**一句话结论：768² 与 384² 的 8 段都能导出、编译、PRoPE 五段 NPU-only，但真机加载失败——omg 对图内「按 Query 分块」
不做跨块复用，NPU 内存估算 = 所有分块之和：768² 的 p0/p1 为 2.7 GB / 3.6 GB；384² 拆到单块后 RoPE 块 216 MB、p0 185 MB
能加载，PRoPE 单块 422 MB 失败。第三方 App 的 NPU 内存在 216–422 MB 之间。256²（最大 87 MB）是目前无需改造的上限。**

| 分辨率 | p0 (stage1) | stage2 整段 | stage2 RoPE 块 | stage2 PRoPE 块 | stage3 每段(2 块) | 真机 |
|---|---|---|---|---|---|---|
| 256² | 42 MB | 87 MB | – | – | 30 MB | ✅ 7.6 s |
| 384² | 185 MB ✅ | 423 MB ❌ | 216 MB ✅ | 422 MB ❌ | 95 MB | ❌ p1b 加载失败 |
| 768² | 2684 MB ❌ | 3586 MB ❌ | – | – | 1140 MB ❌ | ❌ p0 加载失败 |

- 本轮改动：98 号 stage2 支持 ≥384² 拆成 p1a–p1d 四段（每段 1 块，与 C++ `MakeChain(R)` 一致）；`B005_QCHUNK` 环境变量；
  stage2/3 序列长 >1200 时按 Query 分块（图内分块对内存无帮助，仅保留）；`expand_to_tile` 补两类 Expand 的识别
  （`ConstantOfShape(Constant[n], value=1)` 的全 1 shape、`value_ints`），768² 下 p1–p3c 的 BroadcastTo CPU 子图清零。
  C++ 执行器按分辨率参数化（omc 文件名、raymap/相机矩阵归一化尺寸、测试向量目录），`runB005Bench` 增加可选
  `inDir, res`，ArkTS/103 增加 `B005_BENCH384 / B005_BENCH768`。
- 384² 测试：p0 加载 146 ms 成功；p1a（RoPE）成功；p1b（PRoPE）`OH_NNExecutor_Construct` 失败。
- 下一步（需要做）：把注意力分块搬到 C++ 侧——每个 Transformer 块拆成 pre（ln+qkv+PRoPE/RoPE）/ attn（无权重 SDPA，
  按 Query 分块多次调用）/ post（proj+MLP）三个模型，分块在主机循环里完成，每次调用的工作区可复用。stage1 8 块、
  stage2 4 块、stage3 6 块 → 18 组小模型常驻（各 ~8 MB），每块每视角 36 次分块调用；预计 768² 端到端 20–40 s。
  这是执行器层面的改造，做完后 384/512/768 都能跑。
- 未完成：上述改造；768² 的 p5 单视角 omc 121 MB 在配额内但尚未在真机验证。

## 2026-12-22 · 高斯级 σ 分布三方对比：死高斯由容量分配决定，E8-1 改结构活高斯 6%→25%

**一句话结论：像素级 α≈1 不代表碎片（高斯）用得好。E3 94% 的高斯 σ<0.1（关着），竞品只有 11%；
E7 用 loss 推了 80K 只到 90%，E8-1 改结构 6K 步就到 76%。opacity 的杠杆在结构（位置数 × 每位置碎片数），
不在像素级 loss。** 数据来自 34 例导出 PLY（σ = sigmoid(opacity logit)，全部高斯，34 例合并），
文件 `hisilicon_bench/opacity_hist_{b003_vs_e7_80k,hisi,e8_vs_others}.json`，详见
`E7_ALPHA_BG.md` §14、`E8_1_768_P8_GPP16.md` §13。

| | B003（E3） | E7 | E8-1 6K | E8-1 26K | 海思竞品 |
|---|---|---|---|---|---|
| σ<0.1（关着） | 93.8% | 90.0% | 76.1% | **74.6%** | **11.3%** |
| σ∈0.1–0.9 | 6.2% | 9.9% | 23.8% | 25.0% | 82.9% |
| σ≥0.9 | 0.00% | 0.07% | 0.12% | 0.33% | 5.8% |
| mean σ | 0.030 | 0.042 | 0.085 | 0.093 | 0.415 |
| 活高斯 / 例 | ~12 万 | ~19 万 | ~35 万 | ~37 万 | ~110 万 |
| 整体关着的位置 | 53% | 42% | — | 40% | 1.8% |
| 海思 self PSNR | 23.54 | 23.74 | 24.44 | 24.67 | 24.59 |

读法与修正：
1. 「半透明 = 偷懒解」不成立——竞品 83% 的高斯是半透明、可见高斯 σ 中位数 0.45，却是六方最强。
   E7 文档 §13.3「中间态 >20% → 推 σ→1」分支作废。
2. E7 的 +0.20 dB 与 alpha 改善无关（α 增益 >0.02 的 14 例 +0.19，其余 +0.21，r=+0.34），主体是续训收益；
   像素级 α 在训练分布上从第 0 步起≈1，`|1−α|` 与随机背景的梯度≈0，白底续训对照仍未跑。
3. E8-1 用 25% 活追平竞品 self PSNR：opacity 分布是容量使用的指纹，不直接决定 self PSNR。
   E8-1 6K→26K 活比例 24%→25% 不变，说明该配置下再训不会更活，要变只能改配置 → 立项 E8-2（gpp4）。
4. 竞品 PLY 结构：1,240,064 = 155,008 × 8、死高斯为 −10000 哨兵且按 8 成组 → 固定槽位前馈结构，
   位置密度约 0.31/像素（我们 p8 下 0.016），约 20×；mean logit −34 由哨兵主导，不可作指标。

口径：σ 直方图在海思 34 例（跨域、推理态）上算，不是 DL3DV 训练场景；E8-1 实际 bias −2.0 与设计 +4.0 不同，
E8-1 同时改了分辨率 / gpp / bias，增益不能单独归因；给领导看的 PPT 图用线性纵轴，技术版对数轴。
汇报：`D:\ppt\20261217-海思vsFineSplat六方对比E7.pptx` 第 41–45 页（原 40 页未改，备份在 `D:\ppt\_backup\`）。

## 2026-12-22（晚）· App 相机接入打通：采集 → B005 → 查看页，手机输出 vs FP32 cos ≥ 0.9998

**一句话结论：App 里新增 `runB005Recon`（采集产物 → 预处理 → 8 段链 → scene.ply），重建页可切换「B005」引擎。
用同事之前采集的桌面场景（10 视角，AR-SfM 位姿）实测：整次 7.7 s，163,840 个高斯；把手机实际喂给模型的输入
落盘拉回，在 PC 上用同一组输入跑 FP32，六个字段 cos 0.99983–0.99994，gsplat 渲染 PSNR 27–30 dB。**

预处理（与 100 号 `build_b005_device_inputs` 同口径）：`imgs_01.bin` 或原始帧 `raw/raw_XXXX.rgb`（1008² RGB，按前端
`srcIndices` 取视角）→ 面积滤波 256²；K504 × 256/504；位姿按 2Xplat `_normalize_poses_to_input_frame` 归一化。
输出映射：xyz 直通；scale → log_scale（截断 ±12/8）；rotation 直通（渲染时归一化）；opacity 直通；feature [N,4,3] →
+f_dc + f_rest（App 写入器按 INRIA 62 维布局：R 一阶项在 0–2、G 15–17、B 30–32）。

踩坑：① 第一版 C++ 的 `world_to_avg` 把平均相机旋转写成了 R 而不是 Rᵀ，手机 c2w 是参考的转置（xyz cos 掉到 0.954、
f_rest 0.31）；把手机实际输入落盘逐项对比后定位（内参/图片一致、c2w 最大差 0.32），修正后全部恢复。
② 核对脚本最初按 f_rest_0..8 读 PLY，实际写入器按 INRIA 布局分散存放，读到 0 导致误判。
③ finesplat env 的 gsplat JIT 不可用，渲染对照改在 vggt_human env 跑（108 号）。

画质：256² 模型重建画面模糊（能看出桌面/绿垫/白面的颜色分布，蓝色小物件糊成一片），FP32 渲染同样模糊，
属于模型在 256² 的表现，不是部署误差；要提升画质需要 768² 导出（分段大小与内存需重估）。
查看页默认从输入相机位姿取景，画面与 PC 渲染一致。

## 2026-12-22（晚）· npufix 排查 CPU 子图：PRoPE 五段全部 NPU-only，端到端 8.9 s → 7.6 s

**一句话结论：p1–p3c 五段落 CPU 的算子全是 `tiled_projmat` 的「双广播」Mul（[B,L,1,4] × [B,L,256,1]，ascendC 不支持
一次在两个维度上广播）。104 号已证明 `f @ mᵀ` 的 4D BatchMatMul 在真机正确，改回 MatMul 写法后五段全部
NPU:1/CPU:0；整链 cos 不变（0.99972–0.99998），端到端 7.53–7.72 s（原 8.9 s），NPU 计算 5.3 s（原 6.8 s）。**

排查方法（可复用）：调试级 omg 日志里 `Node[name=…,type=…] check support succ[0] in ascendc_lib` 列出每个未获支持的算子，
其前一行 `AscendCElewiseOpBuilder … not support double broadcast of more than two dims` 是原因；`partition type NPU:x, CPU:y`
给出分区数。

| 段 | 改前分区 | 改后分区 | 改前耗时 | 改后耗时 |
|---|---|---|---|---|
| p1 stage2 | NPU:5 / CPU:4 | NPU:1 / CPU:0 | 1.98 s | 1.17 s |
| p2–p3c stage3 | NPU:3 / CPU:2 | NPU:1 / CPU:0 | 0.40–0.52 s | 0.29–0.32 s |
| p5 DPT 解码 | NPU:2 / CPU:1 | 同左（见下） | 1.80 s | 1.72 s |

p5 剩下的 CPU 子图是 `rx[...,None] × R[:,:, :,0:1]` 两个同类 Mul。试过把 R 用 `expand` 展开到每个 token 再乘，
结果 expand 变成 BroadcastTo 本身落 CPU，且 p5 从 1.72 s 变慢到 2.06 s，已回退。要消掉它需要另一种写法
（例如把 R 列mul 改成 BatchMatMul，或让 97 号的 expand→Tile 转换覆盖这个节点）。
其余"int64/bool 折叠"类问题在本次日志里没有出现（未支持的算子只有 Mul/BroadcastTo）。

## 2026-12-22（晚）· 原生 FlashAttention 尝试：6 种图案 + 完整分段均未触发融合（待同事的导出片段）

**一句话结论：按同事的布局（(N,H)→(1,N·H) 折叠、无 Clip）和我们从融合库里读出的图案
（`SdAttentionBmmFusionPass`：bmm0 → Mul(1/√d) → Softmax → bmm1，约束 head_dim∈{32,64}、K%32==0、N≤3968），
在探针（q/k/v 直接作输入）和完整分段（Linear→Reshape→Transpose 链存在）里各试了多种写法，omg 都没有生成
`LmFlashAttentionFp16` / `SdAttentionOp1`，分区与产物不变。融合的触发条件还不清楚，需要同事的注意力导出片段
（算子序列 + 属性）对照。部署仍为已验证的手写 MatMul→Clip→Softmax→MatMul 版本（`B005_FA=0`，默认）。**

试过的写法（106 号，三处真实 q/k/v：stage1 [1,4,1028,64]、stage2 分组 PRoPE [5,8,520,64]、stage3 PRoPE [1,16,680,64]）：
manual（现有）、fa（折叠+q 预缩放）、fa2（折叠、缩放预折进输入）、fa3（折叠+k 预转置）、fa4（折叠+bmm 后 Mul(1/√d)）、
fa5（fa4 不折叠）；完整分段：折叠 / 不折叠 × {q 预缩放, bmm 后 Mul} × {FP32, 显式 FP16 Cast}。omc 里均只有
BatchMatMulV2 + SoftmaxV2。pass 日志只有 `DefinePatterns`，没有 `DoFusion*`。

线索：pass 源码路径 `ascendc_lib/graph_fusion/transformer/sd_attention_batchmatmul_fusion_pass.cpp`，图案输入名
`bmm0 / mul / mul_1 / add / bmm1`，报错串含「get permute order invalid」「mulWeight size should be 1」「batch must equal」。
下一步：① 要同事的注意力导出代码/ONNX 片段；② 按 npufix 思路排查 CPU 子图里的 int64/bool 算子（Split/Gather 索引）。

## 2026-12-22（下午）· 按同事提示修 omg 编译环境：ascendC 内核库的进程内 Python 已能初始化

**一句话结论：我们的 omg 一直在系统 glibc 2.39 loader 下跑，厂商工具链自带的 ascendC 内核库（TE 融合库
`libai_npucore_tefusion.so` 进程内 `Py_Initialize` 做算子代码生成）从未初始化成功。按同事的规则修好后
（CANN 2.35 loader + libpython + 依赖同源），TE 融合库正常工作（fusion pass 日志出现，p1 编译 1.5 s → 8.5 s），
但 p1 的分区仍是 NPU:5 / CPU:4、产物大小几乎不变——CPU 子图来自我们图里的算子形状限制（「双广播超两维」等），
不是环境问题；同事的 NPU-only + 原生 FlashAttention 来自他导出图的写法，需要另做。**

修了四件事（`105_setup_omg_env.sh` 可重复执行）：
1. 官方 `set_ascendc_env.sh` / `omg` 包装脚本在「系统 glibc ≥ 自带 2.35」时把 `/tmp/ld-linux-x86-64-2.35.so.2`
   指向系统 loader；给包装脚本打补丁 `OMG_FORCE_CANN_LOADER=1` 强制走 CANN loader。
2. `ascendc_config.json` 指的 `ops/impl/ascendc` 在本工具包里不存在（实际在 `opp/.../ops_legacy/ascendc`），补软链接。
3. libpython：工具包 Python 代码是 cpython-310，用 conda env `omg` 的 libpython3.10；它的 `libutil.so.1` 必须与
   glibc 2.35 兼容（系统 2.39 的需要 GLIBC_2.36），取 Ubuntu 22.04 的包。glibc 目录**不能**进 `LD_LIBRARY_PATH`
   （实测包装脚本的 `chmod`、`sh -c "python -V"` 子进程直接 stack smashing），只通过 RUNPATH 注入到 libpython 副本
   （放 `ddk/tbe/lib64`）和 `lib-dynload/*.so`（patchelf）。
4. 包装脚本固定 `LD_LIBRARY_PATH = master/lib64 : ddk/tbe/lib64 : ddk/ascendcpp/lib64`，TE 融合库要求
   `python3-config` 报告的 lib 目录在其中 → 补丁 `OMG_EXTRA_LD_PATH` 追加 conda env 的 lib（不追加系统目录）。

定位手段：`LD_DEBUG=libs` 看 dlopen libpython 时 `libpthread/libdl` 落到系统 2.39 → `GLIBC_2.36 not found`；
反汇编 `LaunchDynamicLib` 看 `Python install path … invalid` 的校验分支；调试级日志看 TE 的 Python traceback。
附带确认：这份 CANN Kit（CANN-Kit-tools 7.0.1.1）的 Python 字节码是 cpython-310，同事说的 libpython 3.8 对应他的 DDK510 版本。

## 2026-12-22（下午）· 对照同事的 TwinSplat768 fa_v2.omc（单 OMC、原生 FlashAttention）

同事用 DDK510 把同结构（p8 g16，输入 image[10,3,768,768]+fxfycxcy+c2w，输出 xyz/feature/scale/rotation/opacity）
的 768 模型编成**单个 553 MiB OMC**，`NPU:1, CPU:0`，精度 rel L2 0.1–0.5%，在他的手机上用系统工具进程
`model_run_tool_internal` 跑 5.7 s（768²）。对我们的意义：

1. **单 OMC 路线在第三方 App 里走不通**：把 fa_v2.omc 打进 HAP 上机，`Compilation_Build` 直接 rc=1（与此前
   200 MiB 失败一致，App 侧鉴权/配额上限 ≈192 MiB）。拆段仍必要。
2. **原生 FlashAttention 可用**：`strings` 看到 14 个 `LmFlashAttentionFp16`，他的做法是把注意力的 (N,H) 折成
   (1,N·H) 再送 FA 核，规避 qN>1 时跨批/头混叠。我们当初融合 SDPA 算错（stage1 cos 0.19）很可能就是同一个
   混叠问题——值得按他的布局重试，替换掉手写 MatMul→Softmax（p1/p7 的大头）。
3. **他的编译器认更多算子**：omc 里有 466 个 BatchMatMulV2、ResizeBilinearV2、Reciprocal、Tanh 均落 NPU，
   而我们的 omg（CANN Kit 9.2.0 + CANN-Kit-tools 7.0.1.1）需要改写这些算子，PRoPE 段还有 2–4 个子图落 CPU。
   下一步问清 DDK510 的 omg 版本/下载与编译参数，换编译器重编我们的 8 段。
4. 他的精度口径（rel L2 0.1–0.5%，cos 0.99999）与我们整链 cos 0.9997–0.99998 相当；他 768² 用时 5.7 s
   是系统工具进程口径，与我们的 App 内 256² 8.9 s 不能直接比，但说明还有明显提速空间。

## 2026-12-22（下午）· PRoPE 在 Kirin 9050 上跑通：元凶是相机矩阵，改 CPU 计算后整链 cos ≥ 0.9997

**一句话结论：PRoPE 并非"算子不支持"。逐算子探针（104 号）证明逐 token 投影的 4 种写法、RoPE、SDPA 在真机上
全部正确；算错的是由 fx/c2w 推相机投影矩阵 P / P_inv 的那几个小矩阵运算（cos 0.70 / 0.26）。把 P / P_inv 改到
CPU（C++，10 个相器的 4×4 运算）作为 p1–p3c 的输入后，带 PRoPE 的完整 B005 真机整链 cos 0.9997–0.99998，
端到端 8.9 s（纯 RoPE 对照 6.9 s）。**

口径：海思 case1，256²，10 视角；参考 = 100 号用同一 ckpt 的 PyTorch FP32（PRoPE 打开）；真机 8 段 omc
权重 FP16 / IO FP32；耗时为同一进程 warmup 1 + 5 轮墙钟。

| 探针（stage2 分组 PRoPE 层真实输入） | 真机 vs FP32 cos |
|---|---|
| 逐 token 投影：4D BatchMatMul / Mul+Add / 3D 合并 batch / 转置相乘 | 0.999996（四种全部正确） |
| PRoPE 变换后的 SDPA | 0.999997 |
| 相机矩阵 P、P_inv（fx、c2w → 小矩阵运算） | **0.696 / 0.260**（P_inv 出现 ±32768） |
| 整层 PRoPE 注意力（含 NPU 算矩阵） | 0.010（输出饱和 ±65504） |
| 整层 PRoPE 注意力（P / P_inv 由 PC 算好作输入） | **0.999996** |

| 最终输出 | cos vs PRoPE FP32 | MAE |
|---|---|---|
| xyz | 0.99967 | 0.019 |
| feature | 0.99998 | 0.040 |
| scale | 0.99997 | 0.027 |
| rotation | 0.99994 | 0.014 |
| opacity | 0.99985 | 0.082 |

耗时（ms，5 轮 8702–9101，均值 8934）：NPU/CPU 计算 6831（p0 758 / p1 1980 / p2–p5 各≈420–520 / p6 509 / p7 1804），
加载 1313，搬运 205。PRoPE 让 p1 从 0.75 s 涨到 1.98 s、p2–p5 从 0.2 涨到 0.4–0.5 s：这几段各有 2–4 个子图落在
CPU（omg 分区 NPU:5/CPU:4 等），是后续提速对象。

踩坑记录：① 之前把"投影算错"当成结论，是因为旧探针 t2_projmat 的矩阵铺法/输入与真实调用不一致；用真实前向
截获的输入重做后才定位到矩阵本身。② bundle 解包按文件大小判重，参考输出换内容不换大小时手机上仍是旧文件，
导致一轮 cos 只有 0.73–0.94 的误判；103 号现在启动前删参考文件强制重解。③ 101 号 manifest 过滤旧行的正则
曾漏掉段名，旧大小的重复行会让解包报 size mismatch，已修。

默认配置已切到 PRoPE 版（101 号 `B005_DISABLE_PROPE=0 B005_CPU_PROJMATS=1`）。逐段数值（102 号）：8 段 cos 全部 1.00000。

## 2026-12-22 · B005 部署 Kirin 9050：RoPE-only 8 段链路真机跑通（256² / 10 视角）

**一句话结论：自训 B005（6k_20 ckpt，239.6M 参数）拆成 8 段 .omc，在 Mate 90 Pro Max（Kirin 9050）上
端到端跑通；单次推理 6.7–7.1 s（NPU 计算 4.6 s + 模型加载 1.3 s + CPU 侧约 0.9 s），各轮恒定，5 个高斯输出与
RoPE-only FP32 参考 cos ≥ 0.999。PRoPE 跨视角相机投影在 NPU 上算错未解决，本轮用纯 RoPE 绕开，
因此这是「降级版精度对拍」，不代表完整模型精度。** 流程与命令见 [README_k9050_deploy.md](README_k9050_deploy.md)。

口径：海思 case1 真实场景 10 视角，256²，输入向量与参考由 100 号生成（`B005_DISABLE_PROPE=1`，
FP32 PyTorch）；真机 8 段 omc 权重 FP16 / IO FP32，逐段加载→执行→卸载，p0/p4/p5 按单视角循环。
耗时取自同一进程 warmup 1 + 5 轮，墙钟计时（`bench_latest.log`）。

| 输出 | cos vs 参考 | MAE | min / max |
|---|---|---|---|
| xyz | 0.99982 | 0.462 | −17.9 / 23.8 |
| feature | 0.99994 | 0.055 | −53.7 / 32.5 |
| scale | 0.99985 | 0.079 | −21.7 / −1.2 |
| rotation | 0.99966 | 0.027 | −5.1 / 4.7 |
| opacity | 0.99901 | 0.286 | −32.4 / 20.4 |

| 耗时（ms） | 5 轮墙钟 | 构成（最后一轮） |
|---|---|---|
| 整链 | 6862 / 6777 / 6885 / 6717 / 7096 | NPU 计算 4616（p0 774 / p1 750 / p2–p5 各≈198 / p6 490 / p7 1811）+ 模型加载 1339 + 段间搬运 201 + 其余 CPU 侧 ≈710（raymap、清零、统计） |

⚠️ 更正：早先版本记录的「7.3 s → 12.9 s 越跑越慢、加载 3.4→7.2 s」是计时 bug——`Load()` 与搬运计时用 `+=`
累加而每轮未清零，`runsMs` 把前面各轮的加载/搬运时间都算进来了。拆解加载（Build / 建 Executor / 分配张量）
后确认每段加载稳定在 84–245 ms，不随轮数变化。

分段数值（102 号方法，真机上游喂 FP32 下游）：p1–p7 cos = 1.00000；p0 修正后与 FP32 一致
（x1 min/max −10.08/12.51 vs −10.08/12.50）。p0 修正前整链 cos 仅 0.55–0.92。

关键踩坑（已固化为代码，换模型时对照 README 硬约束表）：
1. 单 omc 鉴权上限 ≈192 MiB → 拆 8 段；第三方 ION 配额 → 不能多段常驻。
2. 融合 SDPA 核真机算错（cos 0.19）→ 手写 MatMul/Clip/Softmax。
3. `priority=15` 编出坏核；RMSNorm/LayerNorm FP16 溢出 → 先除 max 再算。
4. 单视角形状下通道广播 Mul/Div、Concat 报 `executor_*` 错 → raymap 改 C++ CPU。
5. PRoPE `tiled_projmat`（批量 4×4 小矩阵乘）三种实现真机均错（stage2 ±46k）→ 未解决，绕开。

耗时大头是 NPU 计算（67%），其中 p7 DPT 解码 1.8 s、p1 stage2 与 p0 各 0.75 s。后续优化方向：
① NPU 侧：p7/p1 的算子分区与精度模式；② 加载 1.3 s 可通过常驻小段（p0–p5 合计 ~250 MB，仅换入 p6/p7）消除；
③ 关掉计时轮里的输出统计（Analyze）省 CPU；④ PRoPE 改写；⑤ 768² 需重估段大小与内存。
参照：同机 LoopGS 自带 171 MB 模型 632 ms。

## 2026-12-18 · E6 深度监督（纯 Hypersim 续训，D40K）几何改善成立、DL3DV 渲染 −2.6 dB（来源：黄区手动执行）

**一句话结论：GT 深度监督（距离 L1，w=1000，仅输入视角）让几何变好——Hypersim 未监督 target 视角的
渲染深度误差 −33%、DL3DV 跨视角深度一致性 −32%——但纯 Hypersim 续训 40K 步让 DL3DV PSNR 掉 2.6 dB，
Hypersim 自身 PSNR 持平（+0.09）。几何命题成立，渲染命题不成立；按方案转 DL3DV+Hypersim 混合臂。**

评测：23 号（90 号 Hypersim test 31 场景×2 窗口 + 91 号 DL3DV test 20 场景），B=E3 C80K，C=D40K。
AI 未复核机器状态；完整表见 `E6_1_DEPTH_SUPERVISION.md` §7。

| 指标 | B | D40K |
|---|---|---|
| Hypersim target 渲染深度 MAE | 1.53 m | 1.03 m |
| Hypersim target δ<1.25 | 0.766 | 0.847 |
| Hypersim target PSNR | 19.72 | 19.80 |
| DL3DV 跨视角一致性 AbsRel | 0.310 | 0.212 |
| DL3DV PSNR | 24.85 | 22.25 |

配方：E3 C80K 暖启，纯 Hypersim（254 train 场景 / 395 条相机轨迹），lr 1e-5 / warmup 2000 / cosine 120K，
batch 4×2，`depth_loss_weight=1000`（冒烟 ratio 1e-4～4e-4 定），`depth_mode=on`，opacity_bias +4 不动。

**后续：混合臂 E6-mix（2026-12-18 启动）**——DL3DV 7,880 行 + Hypersim 395 行×20 = 15,780 行，
Hypersim 占比 0.501；其余配方同上，OUT_DIR `4gpu_b2_e6mix`。通过条件：D40K 时 DL3DV PSNR 回到
E3 C80K ±0.3 dB，且几何改善保持。结果待回填。

**E6-mix2 回填（2026-12-22，来源：本机 hisilicon_bench 评测；ckpt 由峰哥从黄区取回）**：海思 34 例
704² 自一致 PSNR **22.54 vs B003 23.54（−1.01 dB，CI 显著，1/34 胜）**，对海思 −2.06 dB；31/34 例下降，
B003 高分案例掉最多。深度改善保持（黄区 23 号：target 深度 MAE −33%、DL3DV 一致性 −32%）。
归因：数据域偏移（剂量关系 2.6→1.0 dB）为主，自一致 PSNR 不奖励正确几何为次；17 号 self/heldout
拆分待补。结论：在「输入视角自一致 PSNR」KPI 下 E6 为净负；几何收益真实但需几何 KPI 才能兑现。
后续 E6-2：Hypersim 降至 25% + UE 人像 RGB 域（UE 仅有彩色化深度图，无米制 GT）。

**外推视角评测（2026-12-22，蓝区 H100，94 号 / 69 号作业）**：DL3DV 960P test 120 场景，输入 10 帧、
外推目标在输入包围圈 1.5× 半径之外（中位 2.25×）。**外推 PSNR：B 10.83 vs E6 10.84（+0.01，不可区分）**；
内插 25.90 vs 25.36（−0.54）。几何改善在自一致、内插、外推三种口径上均未转化为渲染收益。
深度监督的已证价值仅限几何指标本身（深度误差 −33%、一致性 −32%）；是否继续取决于几何是否为产品交付物。
汇报：`D:\ppt\20261222-E6深度监督-输入内插外推视角渲染收益.pptx`（44 页 = 正文 9 页 + 附页 35 页，配图 `finesplat/95` 号、
构建 `96` 号）。附页为海思 34 例三视角高斯中心点云（右斜侧 / 左斜侧 / 俯视 × B003 / E6，`hisilicon_bench/73d` 号画图，无 GT）。

**温和外推补评（2026-12-22 晚，蓝区 H100 GPU1，94 号加 `--extrap-max-ratio`）**：外推目标限制在到输入质心 1.0–1.3× 输入半径
（均值 1.14×），DL3DV 960P test 134 例全部可评。**外推 PSNR：B 15.61 vs E6 15.54（−0.07，中位 −0.125，118/134 例 |Δ|<0.5，
8 例 E6 高 >0.5、8 例低 >0.5）**，内插 −0.53 同前。另一组 ≥1.1×（均值 1.98×，132 例）：11.55 vs 11.54（−0.01）。
判读：指标脱离地板（10.8 → 15.6 dB，画面可辨认）后两臂仍不可区分，外推持平不能只归因于地板效应；「到质心距离 / 输入半径」
与视角难度的关系很弱（同为 1.1× 候选，有的 1.2× 帧 19.5 dB，有的 1.9× 帧一片灰），所以展示图用包围圈外最近的 10% 候选
（97 号 `--pick-mode nearest`，98 号拼图）。原始 JSON：`D:\output\results\finesplat_results\extrap_eval\extrap_{r11,band_10_13}.json`。
外推这条线收口；E6 渲染无收益的结论在温和外推上同样成立。汇报 PPT 已更新为 59 页（新增温和外推页 + 13 例外推渲染对比附页）。

## 2026-12-04 凌晨 · 干预实验否决「渲染参数是瓶颈」，模糊归因训练量

**一句话结论：opacity、scale、scale 上界这三个渲染自由度全部用因果干预排除——
改了只会更差或最多好 0.7 dB。瓶颈在 appearance backbone 产出的高斯内容本身，
不在渲染参数。当前 25K / 210K = 12%，应续训，**不要**动 `opacity_bias` /
`scale_bias` / `scale_max`。**

详见 `finesplat/VERIFY_OPACITY_COLLAPSE.md`（完整过程与每步数据）。

### 干预结果汇总（25K 权重，5 场景 × 6 视角，非训练模式）

| 干预 | 扫描范围 | 最佳增益 | 结论 |
|---|---|---:|---|
| opacity logit 加 delta | 0 ～ +60 | **−6.27 dB** | 抬不透明度只会把错误几何叠出来 |
| scale logit 加 delta | −2.0 ～ 0 | **+0.30 dB** | 已接近最优，曲线是尖峰 |
| scale 上界 cap | −1.2 ～ −3.0 | **+0.11 dB** | 极少数大高斯被截断，无整体影响 |

多 ckpt 复测 scale 最优增益：5K +0.697 → 12K +0.714 → 20K +0.429 → **25K +0.297**，
**单调递减**——训练正把尺度推向极点，这是训练有效的证据。

### 一处必须纠正的上一轮判断

上一轮（`54_gauss_stats.py`）看到 opacity 均值 −37（sigmoid≈1e−16）
就断言「所有高斯全透明 → 渲染无内容 → 致命病灶」，**这个推断是错的**。
V2 干预证明：抬高 opacity 会让 PSNR 从 17.474 掉到 11.2，说明当前状态是
**优化后的平衡态**而非意外塌陷。alpha 合成对 30 万个高斯是累加的，单点
1e−16 不代表渲染为空。

**教训**：参数分布（logit 值）不能单独作为病灶判据，必须做干预实验看输出响应。

### 排除的与保留的

| 假设 | 状态 | 依据 |
|---|---|---|
| opacity 塌陷 | 否决 | 抬升单调变差 |
| scale 截断 | 否决 | 最优增益 ≤0.71 且递减 |
| 位姿/相机错位 | 否决 | 24 号逐位对拍；跨视角平均仍达 22.7 dB |
| 跨视角几何不会 | 否决 | ctx ≈ tgt，6 个 ckpt 差 ≤0.374 dB |
| **训练量不足** | **保留（主要）** | 增益率未衰减、基线单调升 |
| 表达力上限（301,056 高斯固定） | 保留（未证实） | 需更长训练才能分离 |

### 两个 flat baseline 口径（易错，务必区分）

- **F-a**：同一场景 6 个 GT 视角逐像素平均 → **22.727 dB**。**泄露测试图**，
  只能用于「证明跨视角一致性高」，不能当「什么都不做」的基线。
- **F-b**：每个 GT 视角自身全局均值色 → **≈13.5 dB**。无泄露，才是真基线。
- 25K 的 17.474 对 F-b 是 **+3.97 dB**（学到东西），对 F-a 是 −4.96 dB（无意义比较）。

---

## 2026-12-03 夜 · 全 ckpt 逐点评测：模糊是「没训够」，不是链路坏

> ⚠️ 本条中「opacity −37 = 全透明 = 致命病灶」的推断已由 2026-12-04 的
> 干预实验**否决**（见上方条目）。PSNR 主表与「ctx≈tgt」结论仍有效。

**一句话结论：模型一直在稳定变好，没有任何「链路断了」的迹象。25K 时 ctx/tgt
同口径 17.6/17.8 dB，比 5K 涨了 3.7 dB，结构相关从 0.06 涨到 0.24，像素相关从
0.44 涨到 0.79。糊的直接原因是高频只剩 GT 的 9.2%、锐度只剩 0.55%，本质是训练步数
太少（25K / 官方 210K = 12%）。判断：应当续训，而不是回去改链路。**

### 口径

- 作业 `canada_h100/51_stage1_ctxfit_all_job.bash`（Slurm `201395017`），1 卡，
  6 ckpt × monitor31 全 31 场景 × 6 视角，每 ckpt 约 66～80 s。
- 评测器 `finesplat/50_eval_context_fit.py`（sha256 `97227cf0…`）、配置
  `app_backbone_pretrain.server.yaml`（sha256 `3ac3ca91…`），身份已落
  `ctx_fit_all/eval_identity.txt`。
- ctx = 模型输入视角（自一致性），tgt = held-out 视角；两者都用官方 `_save_metrics`。
- 训练侧 `curve.csv` 是**训练集** PSNR，与下面测试集不同口径，不可混比。

### 主结果（monitor31 / 6v，同一参数量协议）

| step | ctx PSNR | tgt PSNR | ctx−flat | tgt−flat | ctx−tgt | ge_ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 5,000 | 13.909 | 13.942 | +0.431 | +0.488 | −0.033 | 0.0416 |
| 10,000 | 14.508 | 14.558 | +1.031 | +1.105 | −0.050 | 0.0652 |
| 12,000 | 14.926 | 14.967 | +1.449 | +1.513 | −0.041 | 0.0760 |
| 15,000 | 14.399 | 14.025 | +0.921 | +0.571 | **+0.374** | 0.3071 |
| 20,000 | 15.961 | 16.080 | +2.484 | +2.626 | −0.119 | 0.1009 |
| 25,000 | **17.641** | **17.767** | **+4.163** | **+4.313** | −0.126 | 0.1716 |

- ctx 增益跨度 **+3.732 dB**（0.431 → 4.163），单调上行（15K 处的一次回落与训练
  曲线同步，是那个区间的学习率/opacity 抖动，不是评测异常）。
- **ctx 与 tgt 始终几乎重合（|差| ≤ 0.374 dB）**，这一条从头到尾没变 —— 说明
  瓶颈从头到尾都不在「跨视角几何/位姿/泛化」，这一点与 5K 单点结论一致，现被
  6 个点复核。
- 15K 的 ctx−tgt 一度 +0.374 dB，是全组唯一的正差，但同一步 PSNR 整体回落
  （14.399 < 12K 的 14.926），属于该区间训练本身不稳，不能当「跨视角开始起作用」。

### 图形质量诊断（`finesplat/52_diag_render_quality.py`）

| 指标 | 5K | 15K | 20K | 25K | GT |
|---|---:|---:|---:|---:|---:|
| 锐度比（laplacian render/gt） | 0.0007 | 0.0821 | 0.0020 | 0.0055 | 1.0 |
| 高频占比比（HF render/gt） | 0.0223 | 0.1718 | 0.0829 | **0.0917** | 1.0 |
| 像素标准差比（std render/gt） | 0.4237 | 0.6349 | 0.6315 | 0.7207 | 1.0 |
| 结构相关（sobel） | 0.0628 | 0.0564 | 0.1375 | **0.2402** | 1.0 |
| 像素相关 | 0.4364 | 0.5093 | 0.6898 | **0.7905** | 1.0 |
| 均值 RGB（render vs GT） | 0.474/0.482/0.412 vs 0.499/0.478/0.425 | | | 0.509/0.492/0.436 vs 同左 | |

- **颜色早就对了**（均值 RGB 与 GT 差 < 0.02），所以「发灰/偏色」不是问题。
- **结构在稳步恢复**（像素相关 0.44 → 0.79，sobel 0.06 → 0.24），说明几何在学。
- **高频始终严重缺失**（25K 仍只有 GT 的 9.2%），这正是肉眼「糊」的直接来源；
  锐度比 0.0055 是最刺眼的数字。
- 15K 的高频比 0.17 高于 20K/25K，与 PSNR 走势矛盾 → 该步的 HF 受个别场景
  噪声影响，单点不可靠；以 20K/25K 的连续趋势为准。

### 判读与下一步

- 「继续训到 120K 也不会变清楚」这个假设**被否决**：6 个点呈单调改善，且改善幅度
  在加速（5K→10K +0.6 dB，20K→25K +1.68 dB）。按此趋势，210K 有实质改善空间。
- 但也要说清边界：**25K 仍是官方 210K 的 12%**，此刻的绝对质量（17.6 dB）远不
  能当成品，`ge 0.17` 也只是 GT 的五分之一。任何「已经够用」的判断都不成立。
- 若还要进一步压缩时间，可考虑的不是「改链路」，而是「按官方 cosine 计划跑完 +
  中途每 5K 用本套脚本抽查一次」，用本表作为进度基线（`ctx_fit_all/curve.json`）。

### 口径

- 作业 `canada_h100/51_stage1_ctxfit_all_job.bash`（Slurm `201395017`），1 卡，
  6 ckpt × monitor31 全 31 场景 × 6 视角，每 ckpt 约 66～80 s。
- 评测器 `finesplat/50_eval_context_fit.py`，配置 `app_backbone_pretrain.server.yaml`，
  身份落 `ctx_fit_all/eval_identity.txt`。
- ctx = 模型输入视角（自一致性），tgt = held-out 视角；两者都用官方 `_save_metrics`。
- 训练侧 `curve.csv` 是**训练集** PSNR，与测试集不同口径，不可混比。


## 2026-12-03 · DL3DV 位姿约定核实与归因否决：转换正确，不影响训练、不重训

**一句话结论：传言「FineSplat 对 DL3DV 位姿做了 OpenGL→OpenCV 转换，直接用原生
DL3DV 重训会严重模糊重影」成立；但我们的转换产物和训练实际读取的清单都逐位正确，
位姿不是 12K 模糊的原因，不影响训练，不因位姿重训。**

### 机制分层（本次调查最重要的认识）

正确转换：`opencv_w2c = inv(A4 @ T @ C_FLIP)`。两层出错后果完全不同：

| 层 | 作用 | 漏掉的后果 | 实测 |
|---|---|---|---|
| A4（世界侧） | 坐标轴重排 | 被 per-scene 归一化**完全吸收**，不报错也不影响 | 旋转差 0.0000° |
| C_FLIP（相机侧） | OpenGL→OpenCV 翻面 | 每个相机再绕 x 轴 180°，归一化**吸收不掉** → 模糊重影 | 漏了则 180.0000°；45/45 前景点 z 变负（落到相机背后），按 \|z\| 兜底像素偏差中位 550px |

### 三条独立判据（24_audit_dl3dv_pose.py，commit a7c6286）

- **P1** 原始 zip `transforms.json`：朝向判据中位 **−0.874**（10/10 场景），确为 OpenGL
  c2w；10/10 顶层带 `applied_transform`。
- **P2** 现网 `opencv_cameras.json`：**10/10 逐位等于 `inv(A4@T@C_FLIP)`**（rot/trans
  误差 0.0e+00），0/10 等于漏 C 式（rot 差 2.0、trans 差 4～13）。
- **P3** 官方 `_normalize_poses_to_input_frame` 吸收性验证：漏 A4 → 旋转差 0.0000°；
  漏 C → 180.0000°。

### 归因否决（commit 271b5c0）

- 直接核对**训练实际读取的清单** `MVP/data/dl3dv_train.txt`（10,347 条，被
  `1a_r1_12000.yaml:46` 的 `data.data_path` 引用），seed=9381 抽 20 场景 6,624 帧：
  **20/20 逐位 = `inv(A4@T@C)`**，漏 C 式误差 6.0～17。
- Codex 独立复审同结论：服务器清单随机 30 场景 9,962 帧 + monitor31 全量 10,734 帧，
  原始 ZIP→落盘 JSON 与带 C 公式最大差均 0。
- **边界**：训练集是抽样核对（20+30 场景），不是 10,347 条逐帧认证；「位姿正确」
  排除的是位姿这一类原因，不等于 12K 模糊已归因（见上条 context 自拟合）。
- 判据教训：`dot(cam_+z, 相机→质心)` 在前进式拍摄趋近 0，判别力弱（200 场景批量
  57/200 落灰区），降级为「仅参考」；可靠做法是原始 poses 与产物**逐位对拍**。
- 文档落点：NOTES.md 坑 46、TRAINING_REVIEW §1.5、TRAINING_CODE_ANALYSIS ②段。

## 2026-12-03 · context 自拟合判别：模糊不是跨视角问题，是模型没重建出输入视角

**一句话结论：模型连「已经作为输入喂进去的 context 视角」都重建不出来
（PSNR 只比平坦基线高 0.43 dB），而 held-out target 反而一样好（−0.03 dB）。
所以 12K 的模糊不是跨视角几何/位姿/泛化问题，瓶颈在「模型→高斯→渲染」这一段。**

### 判别设计与口径

原评测器（`evaluate_stage1_native.py`）只评 held-out target，无法区分两种可能：

- **A** 模型连看过的 context 视角都重建不出 → 链路/学习问题
- **B** context 能重建清楚，只有 target 糊 → 跨视角几何/泛化问题

新增 `50_eval_context_fit.py`：**同一份权重、同一预处理、同一前向**，分别把
context 视角与 target 视角喂成待渲染相机，各算一遍官方指标。口径未改：
官方 `_load_frame_image_and_intrinsics`（lanczos + square_crop 224）、
逐行等价位姿归一化、raw 未 clamp 进 PSNR、EMA 权重。

环境：本机 WSL2 / RTX 3090，`mvp` env（torch 2.4.1+cu121，`mvp_cuda` + MVP 版 gsplat）。
协议：monitor31 全 31 场景、官方 `eval_ctx6_tgt8.json`、每场景 6 ctx + 8 tgt。

### 5K ckpt 实测（31/31 场景，0 skip）

| | PSNR | 相对平坦基线 | grad_energy_ratio |
|---|---:|---:|---:|
| **ctx**（模型输入视角） | **13.909** | **+0.431** | 0.0416 |
| **tgt**（held-out） | **13.942** | **+0.488** | 0.0402 |
| ctx − tgt | **−0.033** | | |

- `ctx` 只比「每视角填充自身通道均值」的平坦基线高 **0.431 dB**，与 ckpt 的
  target 增益（+0.488）同量级。
- `ctx` 与 `tgt` **差距 0.033 dB，在噪声内**。即模型对「见过的视角」与「没见过的
  视角」重建质量完全一样 —— 它并没有把输入图像"记住"并投影回这些视角。
- 逐场景 `ctx − tgt` 全部落在 **−0.29 ～ +0.39 dB**，无一例超过 1 dB。

### 为什么这个结果是决定性的

若瓶颈在跨视角几何（位姿错、基线不足、三角化失败），context 视角应当明显更好
——至少好几个 dB，因为这些相机就是输入本身。实测**一 dB 都没有**，说明高斯生成/
渲染这条通路本身没建立起「图像 → 可重投影表示」的能力，问题在更前面：
appearance backbone 的预测、高斯属性、或 5K 步的欠拟合。

### 边界（不许扩大）

- 这是 **5K ckpt**（本机当时只有 5K 的 EMA 导出；12K/15K/20K/25K 在服务器，
  本机 `.pieces_*` 目录是拉取中断残留）。**未测 12K**，不能把这组数当成 12K 的结论。
  趋势判断需要补 12K 同协议一轮。
- 本机 31 场景各只有 **14 帧**（为 6v 协议拉取），**24v/12v 协议跑不了**
  （分别需 150/99 帧）。所以只有 6v 一组数。
- context 视角的渲染**不是泛化能力**，不能与论文/官方表格比；唯一用途是定位瓶颈。
- 本结果**不推翻**「12K 相对 5K 有 +1.08 dB 改善」这个已记录事实，两者测的不是
  同一件事（此处只测 5K，且引入了 ctx 这条新对照）。

### 下一步（按优先级）

1. **补 12K 同协议 ctx/tgt**（服务器上已有 ckpt）——若 12K 的 ctx 增益仍 <1 dB，
   则「继续训练到 120K 会自然变清楚」这个假设基本不成立，应先查链路。
2. 若确认是链路问题，按「context 也糊」这条线索优先查：
   appearance backbone 输出高斯的实际分布（数量/尺度/不透明度直方图）、
   渲染是否几何落在相机背后、`scale_bias`/`opacity_bias` 是否与实际配置一致。


## 2026-12-03 · 全量31场景图复核：结构缺失普遍，优先检查几何与投影

来源：`D:/output/results/finesplat_results/figures_1a_12k/all_scenes/`，
`fig1_manifest.json`按12K场景平均PSNR从低到高排序。看完31场景总览，并逐视角放大
检查#01花坛、#17建筑、#19餐桌、#24拖拉机展品、#31车站各8个target。另用本地
`renders_1a/`三档全部31×8张原图做数值/身份核对，不把缩小的总览当原始分辨率。

- **全量总览没有显示出清晰重建的场景**。最差花坛13.001dB与最高分车站18.041dB
  都严重模糊；车站黄色垃圾桶和柱子、餐桌杯盘、拖拉机轮廓均未得到清楚重建。
  所以问题不仅是高频纹理/颜色，物体结构也没有充分恢复；最高分不等于可用结果。
- 建筑、餐桌等多视角出现条带、拉丝或大块混合，部分不对应GT边缘。应优先检验
  深度/尺度与屏幕投影半径、各向异性、透明度累积及多视图融合；这是由现象提出的
  **待验证假设**，不能仅看条纹断言某个CUDA算子或scale参数有bug。
- **本地传输/拼图身份核对通过**：31个唯一scene，三档共744张渲染；各档per_view
  真实帧号一致，跨checkpoint同scene/同slot的GT解码像素完全一致，每个scene每档
  8张渲染hash均不重复。没有发现用一张图冒充8视角或跨checkpoint错配GT。
- 原始224² PNG的空间差分能量比按scene统计如下（不是清晰度百分比）：

  | 权重 | 最小 | 中位 | 最大 | 比值<0.2的场景 |
  |---|---:|---:|---:|---:|
  | 5K | 0.0152 | 0.0396 | 0.0984 | 31/31 |
  | 10K | 0.0327 | 0.0622 | 0.1553 | 31/31 |
  | 12K | 0.0372 | 0.0713 | 0.1842 | 31/31 |

  定义为每scene八视角的`mean(abs(diff_x))+mean(abs(diff_y))`，render/GT相除。
  另外逐像素跨8视角方差比的scene中位数为0.0435/0.0829/0.1085；受模糊、色彩和
  相机运动共同影响，不可称“仅学到10.8%的视差”。支持输出并非完全静止/复制，
  不证明遮挡关系、深度或多视图几何正确。

**对下一步的更新**：保留上一节model/EMA、context/held-out、固定batch诊断，
优先在上述五个固定case补深度/alpha/投影半径及颜色属性；源视角回放也糊时先定位
优化/解码/渲染，源视角好而新视角差时重点查几何。暂停把“单纯继续到30K看PSNR”
作为唯一方案；本轮未停止或变更训练。仍缺官方同阶段早期checkpoint/曲线，故不能
断言这是正常早期表现，也不能据图判定训练代码已确定出错。

## 2026-12-03 · 1-a 12K 模糊/退色复核：PSNR改善与外观缺陷同时存在

用户指出汇报包 `D:/output/results/finesplat_results/figures_1a_12k/fig1_render_grid.png`
明显模糊、5K有颜色而10K/12K偏灰。直接看图确认严重细节缺失；随后只读分析服务器
原始PNG，不从拼图、缩略图或文字推测颜色。未修改或停止正在运行的训练。

**实测协议与来源**：monitor31 v1，6ctx/8target，224²；每份checkpoint读取全部
31×8=248张RGB PNG，按scene与target文件名对应，三份GT统计相同。产物根为
`/data/00950754/output/stage1_eval_native_v2/6v/`，三份报告目录依次为：

- `ckpt_0000000000005000/run_20261203_045056_846179_5da2756a/`
- `ckpt_0000000000010000/run_20261203_045129_846472_0196c8e3/`
- `ckpt_0000000000012000/run_20261203_045203_846782_ca37c659/`

PNG解码float/255；饱和度为逐像素HSV的S=`(max(RGB)-min(RGB))/max(RGB)`，黑像素取0，
对所有像素求均值。RGB通道差为`mean(max(RGB)-min(RGB))`。这是颜色描述量，不是质量
评分，不能把饱和度越高当越正确，也不能与感知清晰度百分比混用。

| 权重 | 平均饱和度S | 平均RGB通道差 | RGB MSE | RGB共同分量误差 | 去共同分量色差 |
|---|---:|---:|---:|---:|---:|
| 5K | 0.273276 | 0.142397 | 0.041811 | 0.037207 | 0.004603 |
| 10K | 0.105138 | 0.051729 | 0.036085 | 0.032032 | 0.004053 |
| 12K | 0.138974 | 0.062178 | 0.032863 | 0.028878 | 0.003985 |
| GT | 0.259303 | 0.123197 | — | — | — |

误差分解：令`e=render-GT`、`m=mean_RGB(e)`，共同分量为`mean(m²)`，色差为
`mean((e-m)²)`，二者之和等于RGB MSE；这是等权RGB正交分解，**不是标准Y亮度/色度
空间**。5K→12K MSE下降约93.1%来自共同明暗分量。本表基于8bit PNG，不能替代官方
raw浮点逐视角PSNR；只用于解释误差来源。

**可以确定的结论**：

- 退色存在于原始输出，不只是PPT显示问题；12K相对5K有30/31场景平均S下降。
  但10K→12K总体S已回升，因此不能描述为“随步数不断变黑白”。12K像素中
  RGB通道差<0.02的占5.87%，绝非整批RGB三通道完全相同的灰度转换。
- PSNR改善主要对应大面积明暗误差减少，并不保证红花、绿叶、边缘已经恢复。
  5K较鲜艳也不代表颜色正确：其RGB色差同样高于12K。当前更像以粗略低频内容拟合
  目标的表现；“平均化倾向”是现象解释，尚不能确诊具体训练/几何故障。
- 评测器3808185修复经本机49/49回归通过，重评三份报告均31场景成功；记录raw值
  范围分别[0.1171,0.9597]、[0.0808,0.9699]、[0.0662,0.9766]，全部越界比例0。
  因此上一轮clamp评分问题不是本轮退色原因。
- SH0也有独立RGB系数，限制的是视角相关外观，不意味着只能输出灰度；不要以此为由
  更改官方1-a SH阶数。实际配方为L2×1 + perceptual×0.2（LPIPS×0），不能说没有感知
  损失；12K日志L2=0.042014、perceptual=0.567170，加权感知项0.113434，非零。
  非零loss仍不证明梯度正确，梯度链路需另验。
- 还不能在“从零训练早期欠拟合”和“几何/高斯投影、数据或优化链路异常”中定案。
  不能以12K只是120K的10%保证后续自然变好，也不能凭低频图就判全部训练报废。

**交给WorkBuddy的优先诊断（尚未执行，不得标PASS）**：

1. 立即评已有15K，不等30K才看图；固定scene/frame并列GT、5K/10K/12K/15K、颜色S、
   RGB/共同分量/色差。保留原图，不增强饱和度来掩盖问题。查询时201394857已到16320，
   15K checkpoint存在；这是时间快照，不是持续监控结论。
2. 同一12K权重分别用model/EMA；对固定训练场景与固定验证场景，均输出context回放
   和held-out target两套结果。model清晰而EMA糊才优先查EMA；两者连训练context都糊，
   优先查优化/解码/渲染；context好而target差才重点查几何与泛化。context分数不可
   冒充新视角分数。用相同预处理核对train/eval数值与fp32/bf16，避免混入变量。
3. 小规模独立诊断中固定一个真实batch，检验能否学出颜色/边缘；记录L2与感知项对
   color/xyz/scale/opacity头的梯度及更新。输出高斯深度、有效投影、opacity、屏幕
   半径分布，检查是否靠大斑块混合拟合。不要先盲改scale_bias、loss权重或SH阶数，
   更不能用诊断训练覆盖正式checkpoint。固定batch成功也仅证明局部可学习，不证明
   完整官方复现。

**汇报材料待纠正**：同目录`20261203_stage1_1a_12k_report_for_ppt.md`仍写“锐度只有GT
的8%”“方向已确认无误”“corr饱和说明位置对上”等，和其边界章节自相矛盾；撤回这些
强结论。0.032dB不能未经重复测量就称“远小于噪声”，±0.05只是人为持平带。patch4
的224通道对应每token 4×4个像素各一高斯，不是“每像素16个高斯”；形态描述也应纠正。
“最好/中位/最差”展示必须给scene_id/target_idx与排序口径，本图单视角17.8/16.3/14.0
不等于31场景均值的max18.041/median15.128/min13.001。该汇报包本轮未直接改写。

## 2026-12-02 · 视角数消融：6 图 vs 10 图输入（34 例全量，同一批 6 个 GT 视角）

问题：官方训练是 6/12/24/32 分桶，我们推理一直用 10 图（海思样例原生视角数）。10 不在桶里
会不会吃亏、减到 6 图会不会反而更高？

**结论：6 图不劣于 10 图，但全量未达显著（p=0.060），不能宣称 6 图更好。**

| 指标 | 6 图 | 10 图 | 差 |
|---|---|---|---|
| PSNR | 25.2394 | 24.9696 | **+0.270 dB** |
| SSIM | 0.8820 | 0.8732 | +0.0088 |
| LPIPS | 0.1137 | 0.1167 | −0.0030 |

- 配对差 +0.270 dB（n=34，se=0.144，t=1.88，**p=0.060**，95%CI [−0.011, +0.551]），6 图胜 23/34。
- 剔除 case15 后 **+0.347 dB**（n=33，p=0.005，CI [+0.103, +0.591]）；再剔 case31 仍 +0.254（p=0.003）。
- case15 是**单视角崩溃**而非系统性差异：v6 第 4 视角 11.99 dB vs v10 21.70 dB（其余视角差 <1 dB）。
  case31 相反（v6 各视角普涨约 3 dB）。两个极端互相抵消，是 p 卡在 0.06 的主因。

### 公平性设计（改动此项前必读）

1. **分母固定 6 视角**。两臂都只渲这 6 个；不用「10 图渲 10 视角」的旧口径，否则分母不同不可比。
2. **6 视角均匀抽，不是「前 6 张」**。`ext_dataset._evenly_spaced(10,6)` → 下标 [0,2,4,5,7,9]
   （source 000/006/012/015/021/027），保住完整弧段。只取前 6 会把基线截到 59%，那是
   「更差的小子集」不是「6 图配置」。
3. **位姿固定竞品位姿**。DA3 自预测在不同视角数下会给出不同位姿，会把位姿质量混进变量。
4. 两臂同一批 GT、同一份相机 JSON 切片，唯一变量是 context 视角数。
5. 脚本自带 `cam10_ctx6_tgt.json`：context 10 / target 6 —— 这正是「10 图输入、6 视角评估」。

高斯数 6 图 PLY 7.8 MB / 10 图 13.0 MB，比例正好 6:10，与 `12544×V` 一致。

脚本：`19_ablation_viewcount.sh`（`CASES=... POSE=s1_p`）。
结果：`D:\output\results\hisilicon_bench\vcount_ablation\vcount_summary.md`。

> ⚠️ 单卡 3090、Stage-1 only、224²、self-consistent（输入即 target）。
> 未测 12/16/24 图；未测 held-out 新视角。上游「视角越多越好」的官方结论（6v→12v +1.76 dB）
> 与本实验不矛盾：官方是**自一致且分母随视角数变**，本实验固定分母。

### 同一实验的 704 口径抽样复测（2026-12-02 补，10 例）

上面那组是 **224²** 网络内推理得分，与主榜 `hisilicon_bench` 的 **704 原生 PLY 渲染**不是同一口径，
绝对数值不可比（例：case6 s1_p 224 下 27.9 dB、704 下 16.99 dB，差 11 dB —— 224 下细节被平滑掉、
alpha 更高）。所以另做一组：把两臂产出的 PLY 用主榜同一渲染器渲到 704，重算 PSNR。

脚本 `hisilicon_bench/20_render_ablation_704.py`（复用 `01_render_case.py` 的 PLY 解析与 PSNR，
避免两份实现漂移）。抽 10 例，覆盖典型 / 最大收益 / 唯一明显回落 / 单视角崩溃 / 最低分：

| case | 10 图 | 6 图 | Δ(6−10) | alpha 6/10 |
|---|---|---|---|---|
| case1 | 26.853 | 26.999 | +0.146 | 0.9783 / 0.9773 |
| case2 | 24.964 | 25.065 | +0.101 | 0.9622 / 0.9685 |
| case3 | 23.537 | 23.719 | +0.182 | 0.9948 / 0.9957 |
| case4 | 20.700 | 21.014 | +0.314 | 0.9847 / 0.9855 |
| case6 | 17.003 | 16.542 | −0.461 | 0.7644 / 0.7925 |
| case15 | 20.023 | 18.223 | −1.801 | 0.9935 / 0.9950 |
| case16 | 18.123 | 19.168 | +1.044 | 0.9841 / 0.9880 |
| case19 | 26.410 | 26.133 | −0.276 | 0.9970 / 0.9967 |
| case31 | 17.940 | 19.615 | +1.675 | 0.9519 / 0.9663 |
| case34 | 24.121 | 25.160 | +1.039 | 0.9954 / 0.9941 |

- 均值 6 图 **22.164** / 10 图 **21.968**，配对差 **+0.196 dB**（n=10，se=0.303，t=0.65，
  **p=0.518**，95%CI [−0.398, +0.791]），6 图胜 **7/10**。
- 剔除 case15 后 +0.418 dB（p=0.071，CI [−0.035, +0.871]）。
- 高斯 75,264 vs 125,440（−40%）；alpha 0.9606 vs 0.9660（仅差 0.005，故分数差不是覆盖率造成）。
- 方向与 224 全量一致（都是小幅正、case15/case6/case19 三例为负），**幅度更小**（+0.196 vs +0.270），
  但 n=10 太小，不能据此推翻 224 全量的 p=0.060。

交叉校验：本组 v10（10 图 context / 6 视角 target）与主榜 s1_p（10 图 / 10 视角）最大差 0.79 dB，
差异来自分母（6 vs 10 视角），口径可信。case6 的 704 值 16.99 与主榜 16.990 一致。

环境坑：`vggt_human` env 的 gsplat 1.5.3 `.so` 缓存仍在，但 `bash -lc` 不激活 conda 时
`CUDA_HOME`/`nvcc`/`gcc` 都不在 PATH，gsplat 报 `No CUDA toolkit found` 后 `_C=None`，最终
`AttributeError: 'NoneType' has no attribute 'CameraModelType'`。解法：
`export CUDA_HOME=$HOME/miniconda3/envs/vggt_human`、`CC/CXX` 指向该 env 的
`x86_64-conda-linux-gnu-gcc/g++`（系统无 gcc，sudo 要密码装不了）、PATH 去掉 Windows 段。

> 本页已进 PPT：`D:\ppt\20261202-海思vsFineSplat渲染质量对比.pptx` P45（46 页版）。

## 2026-12-02 · 34 例视角夹角普查：SfM 只缺 case5/case6 的几何原因

用竞品位姿 `*_stage1_cameras.json` 的 `position` / `rotation3x3` 量化每个 case 的
**光轴夹角**（c2w 第三列取负，两两 arccos）、**基线/相机分散半径**、**共面性**
（相机中心协方差最小/最大奇异值）。原脚本 `_probe_view_angles.py` 只查了 7 例，
结论回填于此，脚本已按 `_` 前缀约定清理。

| case | 夹角中位 | 夹角最小 | 基线比 | 共面性 |
|---|---|---|---|---|
| case6 | **0.49°** | 0.09° | 1.379 | 0.2214 |
| case5 | **0.68°** | 0.08° | 1.172 | 0.0532 |
| case34 | 4.90° | 1.43° | 1.527 | 0.2519 |
| case11 | 7.87° | 2.49° | 1.384 | 0.1908 |
| case18 | 8.31° | 0.55° | 1.371 | 0.3282 |
| case30 | 8.85° | 1.57° | 1.334 | 0.1690 |
| case29 | 9.08° | 1.70° | 1.237 | 0.1064 |
| case16 | 9.85° | 2.86° | 1.315 | 0.2684 |
| case8 | 10.16° | 0.28° | 1.510 | 0.0540 |
| case23 | 10.24° | 1.30° | 1.388 | 0.1311 |
| case10 | 10.64° | 2.23° | 1.365 | 0.1674 |
| case15 | 10.82° | 0.82° | 1.387 | 0.1962 |
| case26 | 11.49° | 0.89° | 1.531 | 0.3455 |
| case33 | 12.28° | 1.62° | 1.471 | 0.1360 |
| case17 | 14.83° | 2.46° | 1.391 | 0.2575 |
| case2 | 15.12° | 1.42° | 1.419 | 0.1358 |
| case27 | 15.46° | 3.13° | 1.391 | 0.2474 |
| case3 | 16.00° | 2.00° | 1.364 | 0.1900 |
| case4 | 17.93° | 3.06° | 1.383 | 0.3340 |
| case21 | 18.16° | 2.76° | 1.367 | 0.0977 |
| case25 | 18.28° | 0.82° | 1.432 | 0.2930 |
| case7 | 19.58° | 0.90° | 1.443 | 0.2538 |
| case13 | 20.39° | 1.86° | 1.393 | 0.3384 |
| case22 | 21.17° | 6.53° | 1.459 | 0.1733 |
| case28 | 21.73° | 1.74° | 1.368 | 0.0805 |
| case14 | 21.82° | 4.91° | 1.451 | 0.5471 |
| case1 | 24.44° | 3.24° | 1.456 | 0.2129 |
| case9 | 25.73° | 2.24° | 1.313 | 0.0501 |
| case19 | 26.05° | 4.07° | 1.595 | 0.2312 |
| case12 | 30.52° | 0.37° | 1.464 | 0.2095 |
| case32 | 31.40° | 5.58° | 1.399 | 0.0245 |
| case20 | 31.65° | 4.85° | 1.433 | 0.3048 |
| case24 | 74.80° | 6.85° | 1.353 | 0.0471 |
| case31 | 87.27° | 4.59° | **0.420** | 0.0047 |

- 全体 34 例中位夹角 0.49°～87.27°（集合中位 15.73°）。**中位 <2° 只有 case5 / case6**，
  这就是 COLMAP 在这两例只注册 2/10 与 9/10 帧的几何原因：SIFT 能匹配（画面几乎一样），
  但 `init_min_tri_angle=16` 对纯旋转拍摄过严，建不出三角化。据此在
  `infinisplat_v2/run_colmap_sfm.py` 加了 `TRI_ANGLE_FALLBACK`（16→8→4→2 逐个降档，
  取注册帧最多的模型，不降档时行为与旧版完全一致）。
- ⚠️ **case34 中位夹角 4.90° 却 SfM 注册成功**，说明「夹角小」是必要非充分条件；
  不能只凭夹角预测 SfM 会不会失败。case31 基线比 0.420（唯一 <1，相机几乎不动、
  只有旋转）同样注册成功。
- 判据说明：基线比 = 相机两两距离中位 / 相机中心到质心的平均距离，恒在 1.2～1.6 之间
  （除 case31）说明**拍摄方式就是绕物体小圈**，不是退化解。

### 附：SfM npz 与 images 目录的视角顺序核对（保住 s1_sfm 那列的前提）

`11a_convert_sfm_cameras.py` 按 `cameras.npz` 的 `names` 写位姿。若 npz 顺序与
`images/` 自然序不一致，s1_sfm 会把位姿套到错误的图上，整列数字作废。逐例核对（37 个目录）：

| 结果 | 数量 | 说明 |
|---|---|---|
| 无 `cameras.npz` | 3 | 不属于 34 例 benchmark 范围 |
| 顺序**完全一致** | 32 | `npz names == images 自然序` |
| 顺序不同 | 2 | **均为单调子集，只缺帧不乱序** |
| 名字不在 `images/` 里 | 0 | — |

两个「顺序不同」的 case 展开：case14 的 sfm→dir 位置 `[0,1,2,3,4,5,6,8,9]`（注册 9/10，
缺第 7 帧）、case6 为 `[0,4]`（注册 2/10）。两者都严格递增，与「只注册了部分帧」的
预期一致，**不是排列错乱**。这同时也独立复现了 s1_sfm 缺位两例的注册数（9/10、2/10）。

## 2026-11-30 · 环境、静态审计、数据适配

### 环境实况（WSL2 + RTX 3090 24 GB）

| 项 | 官方目标 | 本机实测 | 影响 |
|---|---|---|---|
| Python | 3.12 | 3.11（clone `zipsplat` env） | 无 API 差异 |
| torch | 2.10.0+cu130 | 2.8.0+cu128 | 未触发 `compile`/新 API |
| gsplat | QitaoZhao fork 源码 | 1.5.3（PyPI） | `render_mode`/`rasterize_mode`/`sh_degree=None` 均在，无需改装 |
| spconv | 官方 requirements **未写** | 2.3.8（`spconv-cu126`，无 cu128 轮子） | 仅 import 与关闭态；xCPE 默认关闭（`PTV3_SPCONV_ALGO=native`） |
| GPU | B200（训练） | 3090 24 GB，driver 595.95 / CUDA 13.2 | 只跑推理 |

> 版本差意味着本机 PSNR **不能**直接与论文表 1 对表；本目录用于验证链路与架构认知，
> 论文数字一律引用原文。

### 官方 requirements 漏项（实测撞到）

1. `spconv` —— `src/model/ptv3/ptv3.py:14` 是硬 `import spconv.pytorch`，缺了连
   `src.model.stage2` 都导入不了（`00a_setup_env.sh` 自检第一步就挂）。
2. `pyyaml` / `plyfile` —— 代码实际用到但不在 requirements 里。

两条已写进 `00a_setup_env.sh` / `00_setup_env.sh`。

### 静态审计（`04_audit_repro.py`，30 项全过）

把论文与调研笔记里的关键数字逐条对回官方 yaml / 源码，主要结论：

- patch 4 / 每 patch 4 高斯 → 每视角 `56×56×4 = 12,544`；6v/12v/24v = 75,264 / 150,528 / 301,056
  （与论文表 1 的 75K / 151K / 301K 一致）；剪枝预算 10,368/视角 → 62,208 ≈ 「62K」。
- `scale_bias = -5.5137 = -6.9 + ln 4`，`scale_max = -1.2`，`opacity_bias = 4.0`，`max_dist = 500`。
- Stage 2：窗口 `network.patch_size = 8`（但代码 `default_conf` 写 **1024**，读源码不读 yaml 必踩）；
  `attn_channels=256 / num_heads=16` → head dim **16**（不是论文 A.1 那句 64）；体素 384³；ε=0.15。
- 误差图渲染 `with_grad=False, render_mode="RGB+ED"`，同 step 另开一次可微渲染（双渲染）。
- 官方数据集按 `max|t|` 归一化位姿（`dataset_utils.py:188`）→ 位姿-free 的自有数据必须绕过，
  这正是 `ext_dataset.py` 存在的理由。

#### 一处数字纠错：每高斯 23 维，不是 27 维

调研笔记 §3.1 写「SH degree 1 → 16 维」「每高斯 27 维 = 1+2+16+3+4+1」。源码：
`color_dim = 3 * (sh_degree + 1) ** 2`（`stage1.py`），degree 1 → 每通道 4 系数 × 3 通道 = **12**，
每高斯 = 1(深度) + 2(偏移) + 12(颜色) + 3(尺度) + 4(四元数) + 1(不透明度) = **23**。
`05_inspect_ckpt.py` 的高斯头维度断言按 23 写，跑权重时会再复核一次。

### 数据适配自检（`06_selftest_dataset.py`，12 条全过）

用随机小图验证 `PoseFreeDataset` 的契约：先 context 后 target 的拼接顺序、占位单位位姿、
自然序（frame2 在 frame10 前）、视角数超限报错。改适配层后先跑它，不用上 GPU。

### 权重下载

- `huggingface.co` 本机直连 **000**（不通）；`hf-mirror.com` 通，但单连接 ~0.5 MB/s。
- `finesplat_224res.pt` = 5,634,106,639 B（5.63 GB，`full_state`，含 DA3-Giant + Stage 1 + Stage 2）。
- 改用 `01a_hf_chunk_download.py --workers 20 --chunk-mb 16`：起始 ~1.5 MB/s，末段 ~3.5 MB/s，
  5.63 GB 一次拉完，可断点续传。单连接 0.5 MB/s 要 3 小时，这么拉是十几到几十分钟量级。
- 镜像踩坑：`Content-Length` 在 307 那一跳是重定向桩的短长度（README.md 报 238 / 真值 1455），
  真值在 `X-Linked-Size`；`Range: bytes=0-0` 在小文件上会退回 200 整份返回。

### 单场景推理 / 剪枝 / 留出视角（实测）

数据同一段：`da3_portrait_batch_v2/3a8b3cc7…/images`（218 帧，224² 中心方裁 + Lanczos，
`scene_scale=1.0`）；权重 `finesplat_224res.pt`（EMA / `full_state`，step 10000）；
位姿全部来自 DA3-Giant（位姿-free，`camera_mode=pred_pose_pred_intr`）。
A 与 B 的 `context c2w` 在 `cameras.json` 里**逐位相同**，差别只在 target 与后处理。

口径：`summary.csv` / `metrics.json` 的列序是 **psnr, lpips, ssim**；日志那行 `Average: 26.787,…`
没有表头，按 `psnr,ssim,lpips` 读就会把 0.895 当成 LPIPS。下表统一 PSNR↑ / SSIM↑ / LPIPS↓。

| 组 | target | 高斯数 | PSNR↑ | SSIM↑ | LPIPS↓ | WALL | 峰值 RSS |
|---|---|---|---|---|---|---|---|
| A 自一致（6v） | = context 自身 6 视角 | 75,264 | **26.787** | 0.8952 | 0.0986 | 19.50 s | 6.24 GiB |
| A′ A + 贡献度剪枝 | 同上 | 62,208 | 26.722 | 0.8906 | 0.1230 | 17.47 s | 6.24 GiB |
| B 留出视角（6v→8v） | 8 张未进 context 的帧 | 75,264 | **21.998** | 0.7754 | 0.1992 | 19.00 s | 6.24 GiB |
| B′ B + 剪枝 | 同上 | 62,208 | 21.997 | 0.7752 | 0.2148 | 17.65 s | 6.24 GiB |
| B″ B + EPA（200 步） | 同上 | 75,264 | 23.825 | 0.8104 | 0.2012 | 24.27 s | 6.24 GiB |

- `WALL` 是 `/usr/bin/time` 的整进程时间，含 Python 启动 + 5.63 GB 权重加载；峰值 RSS 同理，
  大头是权重而不是高斯，**不能当显存/算力占用读**。单次测量，没做 warm-up 与多次取中位。
- 复现性：A / A′ / B 各重跑一次，指标**逐位相同**（`26.7871150970459` / `26.721797943115234` /
  `21.998279571533203`）——推理确定性（bf16、无 dropout、EPA 关）够了，可以直接当回归基线。
- PLY 7.5 MB（75,264 高斯，23 维/高斯）；`gs_count.json` =
  `{"num_gaussians": 62208, "num_gaussians_unpruned": 75264, "mode": "contribution", "level": 10368}`。
- Stage 2 只吃 context 的 token：`flat PTv3 (token): 18816 points/scene`（`6×3136`），
  `attention window 8, 4 step(s)`，另有 `tokens visible in 2.67 views on average` ——
  6 个视角的可见重叠本来就很稀，这是下面留出视角掉分的前提。

#### 这张表能得出的三件事

1. **剪枝几乎免费。** 自一致 PSNR −0.065（LPIPS +0.024），留出视角 −0.001 dB。62K 与 75K
   在同一水平线上，官方「62K 对齐 ZipSplat」的预算不是靠牺牲质量换的（至少在这个场景成立）。
2. **留出视角的主要误差是位姿，不是高斯预算。** EPA 只优化 target 位姿（200 步 Adam，lr 1e-4）
   就把 21.998 → 23.825（+1.83 dB，SSIM +0.035）；而同一步剪枝是 0 损失。两个方向正交，
   不能把 22 dB 记到「高斯不够」头上。
3. **22 vs 26.8 不是数据差异。** A 与 B 的 context 位姿逐位相同，只换了 target；
   这 4.8 dB 就是「同批图自一致」→「没进过网络的帧」的落差。报数必须成对给出。

#### 逐视角：一个孤立失败点

B 的 8 个 target。列标题是 `metrics.json` 里的 `view` 序号，括号内是该 target 在原序列的帧号：

| view（原帧） | 6 (1) | 7 (31) | 8 (61) | 9 (91) | 10 (123) | 11 (153) | 12 (183) | 13 (216) |
|---|---|---|---|---|---|---|---|---|
| PSNR | 26.68 | 20.94 | **13.20** | 22.10 | 24.92 | 21.20 | 22.64 | 24.31 |
| PSNR + EPA | 29.16 | 21.66 | **15.30** | 24.42 | 26.55 | 21.59 | 23.74 | 28.18 |
| LPIPS + EPA | 0.092 | 0.275 | 0.512 | 0.153 | 0.110 | 0.172 | 0.166 | 0.127 |

- 去掉 view 8：B 均值 23.26，B″ 均值 25.04 —— 8 个视角里 1 个坏点就吃掉 1.3 dB。
- view 8（frame 61）的现象：渲染相对 target 整体**偏小且上移**，左侧背景大面积黑色涂抹，
  头部几乎不可辨；该视角预测相机 `|C| = 1.163` 是 target 组第二远（组内 0.54–1.19），
  与前一 target 朝向差 59.5°。EPA 只把它抬到 15.30，且 LPIPS 反向变差（0.406 → 0.512，
  PSNR 变好但更「歪」）。**判为预测位姿/尺度误差为主，叠加背光与暗背景；没有 GT 相机，
  未定位到单一原因**，也不写成「覆盖不足」—— 那个方向上没有证据。
- 其余 7 个 target 上 EPA 增益 +0.4～+3.9 dB（中位 +1.6），说明「错位/重影」主要是位姿配准问题，与
  `NOTES.md` §5 的判据一致（错位 = 位姿；糊但不偏 = 尺度/数量）。

#### 视角数扩展（自一致，224²，同一 218 帧采集）

| V | 高斯数 | 剪枝后 | Stage 2 tokens | 点均可见视角 | PSNR↑ | SSIM↑ | LPIPS↓ | 剪枝后 PSNR | WALL |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 75,264 | 62,208 | 18,816 | 2.67 | 26.787 | 0.8952 | 0.0986 | 26.722 | 19.50 s |
| 12 | 150,528 | 124,416 | 37,632 | 4.79 | **28.547** | 0.9219 | 0.0879 | 28.502 | 20.93 s |
| 24 | 301,056 | 248,832 | 75,264 | 9.13 | 27.563 | 0.9084 | 0.0874 | 27.551 | 24.58 s |

- 三档的高斯数与剪枝后数目（62,208 / 124,416 / 248,832）与 `04_audit_repro.py` 由配置推导的
  75,264 / 150,528 / 301,056、`10368×V` **逐项吻合** —— 审计脚本的算术在真跑上闭环，
  论文表 1 的 75K/151K/301K 也落在同一量级（数字不可比：数据、分辨率、库版本都不同）。
- 6→12 有实质提升（+1.76 dB），12→24 回落 0.98 dB，LPIPS 却持平（0.0879→0.0874）。
  这是**自一致**指标，视角越密理论上只会更好；回落更像 DA3 的位姿一致性在 24 视角下变差
  （`tokens visible` 2.67→4.79→9.13，说明视角挤在一起、基线变小，三角化条件变差），
  不是模型容量问题。**没有 GT 位姿，此处不定论**，要判必须换 GT 位姿数据重跑。
- 耗时近似随视角线性（19.5 / 20.9 / 24.6 s），峰值 RSS 不变（6.24 GiB，权重主导）。

#### 相机轨迹内插重渲（`07_render_path.py`）

把 6 个 context 相机串成闭环（位置 Catmull-Rom + 朝向逐段 SLERP + smoothstep 缓动），
在段间插出 144 帧、按 448² 重渲，得到一段 6 秒环视视频。

| 项 | 值 |
|---|---|
| 输出 | `~/output/finesplat_results/portrait6v/orbit/orbit.mp4`（144 帧 / 24 fps / 448² / 6.0 MB）+ `frames/*.png` |
| 每段帧数 | 24（`--frames-per-seg`），段内第 0 帧正好落在 context 机位上 |
| 耗时 | 渲染 144 帧 + 编码，单卡 3090 约 1 分钟量级 |
| 复用 | 官方 `ply_io.gaussians_from_ply` + `GaussianRenderer.render`，**没有第二套光栅化** |

- 之所以不需要任何 Sim(3) 换算：`src/utils/ply_io.py` 头注释写明 PLY 与 `cameras.json`
  **同处归一化场景坐标系**，读回的 GaussianField 与 c2w 天然同帧。
- 踩到两处必须按官方写法走的地方（都写在脚本注释里）：
  1. `GaussianRenderer.render` 的 opacity 要 `(N, D, 1)`，且官方**先过一次 SH 求值**
     （`_spherical_harmonics(0, dir, opacity)`，把 PLY 里 `C0·coeff` 还原成 `C0·coeff` 再 sigmoid）
     才会 `squeeze(-1)` 成 `(N,)`；直接传 `(N,1,1)` 会撞 gsplat 的 `opacities.shape` 断言。
  2. `torch.tensor([np.float64, ...])` 会得到 **float64** 张量 → gsplat 报
     `expected scalar type Float but found Double`；内参必须先 `float()`。
- 口径：这是**已有高斯换机位重渲**，不是新视角生成；448² 只是更高采样（模型拟合在 224²），
  帧数多不代表信息多。抽查各段中点无破洞，侧后视角背景略有涂抹（与 224² 评测量级一致）。

#### 目检（224²）

- 近 context 的视角（如 view 6）：人体轮廓、衣物褶皱、书架/灯/地上线缆都重建出来了，
  位置关系正确，不是「糊成一团」。
- 但**五官明显发虚，眼睛与嘴不可分辨，头发成团块**；暖光/背光侧更明显。
- 这与论文设置不同：论文在 224² 上评 DL3DV / RE10K 这类大场景，人像的脸在 224² 里只占几十像素，
  再叠加 SH degree 1 与「无逐场景优化」，本来就没有高频。**不作为复现失败的证据**；
  要评人脸得换分辨率或接后处理，那是另一条线。

#### 本组实验的边界

- 单场景、单次采集、单卡 3090；未改 252²、未与论文表 1 对表
  （版本、数据、分辨率都不同，对表没有意义）。
- 12/24 视角只跑了**自一致**，没重切留出集；留出视角只有 6v→8v 一组。
- 没有 GT 位姿/GT 点云：位姿误差只能用 EPA 的增益**间接**推断，给不出绝对角误差或平移误差。
- 剪枝预算只跑了官方 10,368/视角，没扫 4K/8K/16K 的曲线。

## 2026-11-30 · 推理口径消融：Stage-2 步数 × 位姿来源 × EPA

先把「官方到底有几档」对清楚（`src/model/stage2.py:752`、`src/model/stage1.py:1040`、
`src/model/stage1.py:297-318`）：

| 口径 | 开关 | 性质 |
|---|---|---|
| Stage 1 纯前馈 | `STAGE1_ONLY=1`（空 Stage-2 头，零初始化） | 一次 forward，无迭代 |
| Stage 2 精修 4 步 | 官方默认（`stage2.num_steps=4`） | **网络内部展开 4 步**：渲 context → 误差图 → PTv3 → token 残差 → 重解码；推理期无梯度 |
| EPA 200 步 | `POSE_OPT=1` | **唯一的测试时梯度优化**，但只动 target 位姿，高斯全部 `detach()` |
| 位姿给定 | `CAMERA_MODE=gt_pose_gt_intr` + `POSES_JSON` | 完全跳过 DA3 与归一化 |

复现入口：`09_make_stage1_ckpt.py`（抽 Stage-1 权重）+ `10_ablation_matrix.sh`（一把跑完）。

### 主表（留出 8 视角 / 6 context / 224² / 权重 step 10000）

| 组 | 配置 | 高斯 | PSNR↑ | SSIM↑ | LPIPS↓ |
|---|---|---|---|---|---|
| A0 | Stage-1 only | 75,264 | 21.669 | 0.7654 | 0.2148 |
| A1 | Stage-2 ×1 | 75,264 | 21.903 | 0.7731 | 0.2041 |
| A2 | Stage-2 ×2 | 75,264 | 22.005 | 0.7758 | 0.2002 |
| A4 | Stage-2 ×4（官方） | 75,264 | 21.998 | 0.7754 | 0.1992 |
| B | A4 + EPA | 75,264 | **23.825** | **0.8104** | 0.2012 |
| C0 | 给定位姿（DA3 相机回灌） | 75,264 | 21.998 | 0.7754 | 0.1992 |
| C1 | C0 + EPA | 75,264 | 23.825 | 0.8104 | 0.2012 |
| D05 | C0 + context 位姿加 0.5° | 75,264 | 20.388 | 0.6902 | 0.2373 |
| D1 | C0 + 1° | 75,264 | 18.860 | 0.6017 | 0.2852 |
| D2 | C0 + 2° | 75,264 | 17.897 | 0.5379 | 0.3477 |
| D5 | C0 + 5° | 75,264 | 16.618 | 0.4575 | 0.4453 |

（`Average` 行顺序是 psnr,lpips,ssim，上表已按 psnr/ssim/lpips 重排，见 NOTES §6。）

### 五条结论

1. **Stage 2 只值 +0.33 dB**（21.669 → 21.998）。1 步就拿到 +0.23，2 步 22.005 与 4 步
   21.998 的差在噪声内；4 步的 LPIPS 反而最好（0.1992 vs 0.2002），即「更锐但 PSNR 不占优」。
   单场景、224²、6 视角下**收益很小**，不要指望它救几何。
2. **但 Stage 2 几乎不要钱**：端到端 wall 20.06 / 19.57 / 20.41 / 19.37 s（s1/×1/×2/×4，
   含权重加载），差异在测量噪声内 —— 每步只是 6 次 56×56 context 渲染 + 18.8K 点 PTv3。
   既然免费，默认留着。
3. **EPA 是唯一有量级收益的开关：+1.83 dB**（21.998 → 23.825，SSIM +0.035），代价 +5.7 s
   （25.05 s）。但它把 target 图当监督（`MSE(render, target)`），**没有 target 真图就没有这个开关**——
   自由视角渲染场景用不了，只能用于「有参考实拍」的对齐或评测。
4. **给定位姿 ≡ 预测位姿**：把同一次运行导出的 `cameras.json` 回灌成 GT，`cameras.json`
   的 context/target `c2w` 与位姿-free 运行**逐位相同**（最大差 0.0），指标也逐位相同
   （21.998 / 0.7754 / 0.1992）。说明位姿-free 推理链路本身不丢东西，posed 与 unposed 的
   差距**全部来自位姿精度**，不是来自「有没有走 DA3」。
5. **位姿精度极敏感**：只给 context 加旋转扰动（target 保持），0.5° → −1.61 dB、1° → −3.14、
   2° → −4.10、5° → −5.38，单调且陡。含义很直接：**外部位姿必须明显优于 DA3 才值得切 posed**，
   1° 量级的位姿误差已经比直接用预测位姿差 3 dB 以上。

### 3 视角（产品的真实场景）

官方 `group_size=2` 要求视角数为偶数，3 视角直接在 `stage1.py:454` 的 `rearrange` 里除不尽
（`(b g v) -> (b g)(v l)`，v=3 无法按 2 分组）。把 `model.group_size=1` 打开可以跑通，但已不是
训练口径，只作内部横比：

| 组 | 配置 | PSNR↑ | SSIM↑ | LPIPS↓ |
|---|---|---|---|---|
| 3v-A0 | Stage-1 only | 15.712 | 0.4548 | 0.4395 |
| 3v-A4 | Stage-2 ×4 | 16.006 | 0.4645 | 0.4238 |
| 3v-B | Stage-2 ×4 + EPA | 17.878 | 0.5521 | 0.4043 |

Stage-2 增益在 3 视角是 +0.29 dB、EPA +1.87 dB —— 与 6 视角几乎一致；**掉的最多的是视角数**
（6v 22.0 → 3v 16.0）。要提质量优先加视角，不是加精修步数。

### 本组实验的边界

- 单个采集、单场景；C/D 组的「真值」是 **DA3 自己的估计**（本地没有独立 GT 位姿），所以只能
  证明「位姿通道等价」，给不出「拿到真 GT 能到多少」。
- 扰动只加在 context、只有旋转、只有 4 个幅度；未扫平移扰动，也未做「target 与 context 同时偏」。
- posed 组会差到第 4 位小数（同配置重跑 21.9945 / 21.9983），EPA 组差到第 6 位（Adam 累加顺序），
  不影响结论；Stage-1/Stage-2 位姿-free 组则逐位可复现。
- 3 视角组改了 `group_size`，数字不可与 6 视角表并列。

## 2026-11-30 · 端侧样例 case1：10 图 / 704² / 四模式

换一份**外部真实样例**验证同一套 2×2，而不是只在自己人像采集上跑。

数据：`海思端侧重建拍摄数据v2/case1_nopose_recentered`，10 张 704×704 PNG（等间隔抽自 30 帧），
位姿来自端侧旧管线的 `case1_nopose_stage1_cameras.json`（**不是 GT**，是那套管线的估计值）。
全部走自一致评测（10 张既是 context 也是 target），224²。

| 模式 | 位姿来源 | PSNR↑ | SSIM↑ | LPIPS↓ | 耗时 |
|---|---|---|---|---|---|
| Stage-1 | DA3 自预测 | 26.373 | 0.9060 | 0.0957 | 18.3 s |
| Stage-1 | 端侧 JSON | 22.824 | 0.8241 | 0.2383 | 19.3 s |
| Stage-1+2 | DA3 自预测 | **27.818** | **0.9195** | **0.0708** | 19.3 s |
| Stage-1+2 | 端侧 JSON | 23.805 | 0.8289 | 0.2422 | 18.9 s |

（`Average` 行列序为 `psnr, lpips, ssim`，此处已按列名重排。）

### 关键读数

1. **Stage 2 增益 +1.45 / +0.98 dB** —— 比人像 6 视角的 +0.33 更大。推测与 token 数有关：
   10 视角 = 31,360 个 token，误差图能覆盖更多重叠区域；但这只是相关性，未做单变量拆分。
2. **位姿来源造成 4.01 dB 落差**，且**方向与直觉相反**：给外部位姿反而更差。三个独立证据锁定
   原因不是链路而是位姿精度——
   - 把 DA3 自己预测的位姿回灌成 `POSES_JSON`，指标**逐位复原** 27.818470001220703
     （连 LPIPS 0.07080078125 都一样），证明 posed 分支本身无损。
   - 两套相机的 **相对旋转** 平均差 0.38°、单帧最大 1.42°；与上一轮「1° 扰动掉 3.1 dB」的斜率高
     度一致，4 dB 的落差量级对得上。
   - 目检：给位姿的两格在轮廓处出现双影，且双影沿相机基线方向；无位姿两格干净。
3. **`tokens visible` 是位姿一致性的廉价体检**：位姿翻转错误时它从 5.7 掉到 1.7，而 PSNR 只掉
   11 dB——光看 PSNR 容易误判成"模型不行"。

> ⚠️ **后续修正（见 case2 一节）**：这里第 2 条的因果关系要改口径——**不要拿 PSNR 裁决位姿好坏**。
> 两份样例的两套位姿分歧几乎相同（逐帧 0.90° vs 0.95°），但 case2 里外部位姿是 **6/10 个机位更好、
> 4/10 更差**，聚合反而 +0.42 dB；而 LPIPS 在两份样例里一致差一倍。所以 case1 这 4 dB 的落差是
> **这份样例的机位组合**造成的，不能普适成「外部位姿更差」；判断得看 LPIPS + 逐视角目检。

### 踩到的坑：OpenGL → OpenCV

端侧 JSON 的 `rotation3x3` 是 **OpenGL 约定的 c2w**（相机 +z 朝后）。我第一版直接拿它当 OpenCV
用，渲染整体反 180°，得 15.48 dB。判据是 `dot(R[:,2], C/|C|)`：

| 来源 | 点积 | 含义 |
|---|---|---|
| 端侧 JSON 原样 | +0.96 ～ +1.00 | +z 背离物体 = OpenGL |
| FineSplat 官方 `cameras.json` | −0.71 ～ −0.96 | +z 指向物体 = OpenCV |

仓库里 `splatanything/36_extract_hisilicon.py:135-137` 早已把变量命名为 `c2w_gl` 并 `@ FLIP_CV`；
`da3_human/46_audit_stage1_cameras.py:70-71` 则直接用（它只画位置轨迹，不渲染）。转换脚本已内置
这个翻转和断言，点积为正会直接退出。

### 本组边界

- 「有 pose」用的是端侧旧管线估计，**不是真 GT**；所以这组能说明"这份位姿不够准"，不能说明
  "给真 GT 能到多少"。要裁决后者得换 DL3DV/RE10K 这类带真值相机的数据。
- 自一致口径，不给新视角泛化数字。
- 单场景、单次；未扫 `KEEP_PER_VIEW`、未跑 EPA（EPA 在自一致下等于直接拟合 target，会虚高）。

## 2026-11-30 · 端侧样例 case2：真人在格子间，四模式复测（结论部分反转）

同一套 2×2 换到 `case2_nopose_recentered`，用来回答「case1 的现象是不是特例」。答案是：
**Stage-2 的收益普适（4/4 为正）；「给外部位姿更差」不普适——它是分机位的，而 PSNR 恰好把
这件事平均掉了。** case2 给外部位姿聚合 +0.42 dB，但那是 6 个机位赢、4 个机位输的结果；
LPIPS 在两份样例里一致差一倍。所以这组真正的产出是**换裁判**：位姿好坏不能用 PSNR/SSIM 判，
要用 LPIPS + 逐视角目检 + 锐度。

数据：10 张 704² PNG（同一端侧管线，`sourceIndices 0,3,…,29`），位姿同样来自
`case2_nopose_stage1_cameras.json`（**不是 GT**）。自一致评测，224²。

一条命令跑完（转换 + 四跑 + 汇总都串好了，产物落在样例自己的目录里）：

```bash
CASE_DIR=/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case2_nopose_recentered \
  bash finesplat/13_case_quad.sh
# → <case>/finesplat/{s1_np,s2_np,s1_p,s2_p}/ + logs/ + quad_summary.{md,csv}
#   + quad_compare.png（5 行 × 4 视角）+ case2_quad.mp4（同轨迹 2×2）+ zoom_view{0,3,8}.png
```

| 模式 | 位姿来源 | PSNR↑ | SSIM↑ | LPIPS↓ | 耗时 |
|---|---|---|---|---|---|
| Stage-1 | DA3 自预测 | 23.404 | 0.7993 | 0.1260 | 25 s |
| Stage-1+2 | DA3 自预测 | 23.898 | 0.8101 | 0.1069 | 29 s |
| Stage-1 | 端侧 JSON | 23.231 | 0.8049 | 0.2324 | 20 s |
| Stage-1+2 | 端侧 JSON | **24.322** | **0.8207** | 0.2266 | 23 s |

### 与 case1 并排

| 量 | case1（毛绒玩具） | case2（真人在格子间） |
|---|---|---|
| Stage-1 无位姿 | 26.373 | 23.404 |
| Stage-1+2 无位姿 | 27.818 | 23.898 |
| Stage-1 给位姿 | 22.824 | 23.231 |
| Stage-1+2 给位姿 | 23.805 | 24.322 |
| Stage-2 增益（无位姿 / 给位姿） | +1.45 / +0.98 | +0.49 / +1.09 |
| 位姿来源差（S1+2，给位姿 − 无位姿） | **−4.01** | **+0.42** |
| 顶点可见数 tokens visible（无位姿 / 给位姿） | 5.71 / 5.58 | 5.75 / 5.58 |

### 关键读数

1. **Stage-2 在 4/4 个格子里都是正收益**（+0.49～+1.45 dB），两份样例、两种位姿来源都成立。
   这比「增益多大」更值得记——增益随场景浮动，符号不浮动。
2. **PSNR/SSIM 的符号在案例间翻转**：给外部位姿，case1 的 PSNR 掉 **4.01 dB**、case2 反而涨
   **0.42 dB**（SSIM 同向小幅变好）。逐视角拆开看，case2 是 **6 赢 4 输**：v0 +2.49、v1 +0.78、
   v2 −1.13、v3 −2.96、v4 −1.25、v5 −1.37、v6 +1.95、v7 +1.45、v8 +3.30、v9 +0.96（`c2_delta.png`）；
   case1 则是 10/10 全输。**同一个聚合数字下藏着两种相反的机位。**
3. **LPIPS 的符号不翻**：给外部位姿两份样例都稳定在 **0.23 附近**（case1 0.238/0.242，
   case2 0.232/0.227），无位姿是 **0.07～0.13**。差 2～3 倍。
4. **目检不支持「外部位姿整体更坏」这个说法，支持的是「分机位」**：

   | 视角 | 无位姿 → 给位姿 | 画面 |
   |---|---|---|
   | v8 | 23.07 → **26.37** | 给位姿确实更清楚：脸和衣服纹理都在，只有右侧黄色玩偶多出一个副本 |
   | v0 | 23.33 → **25.83** | 更「锐」但脸被拉歪、右侧背景糊成一片——细节搬了家，PSNR 反而涨 |
   | v3 | 25.11 → 21.53 | 明显碎裂：地面、百叶窗、侧脸被拉成条纹，眼镜几乎化开 |

   证据图：`finesplat/zoom_view{0,3,8}.png`（target / 无位姿 / 给位姿 三联放大）、
   `quad_compare.png`（5 行 × 4 视角）、`case2_quad.mp4`（同轨迹 2×2）。
   锐度比（拉普拉斯方差比，渲染/原图，全视角平均）同向下降：

     | 锐度比 | case1 | case2 |
     |---|---|---|
     | Stage-1 无位姿 | 0.574 | 0.580 |
     | Stage-1+2 无位姿 | 0.699 | 0.656 |
     | Stage-1 给位姿 | **0.343** | 0.489 |
     | Stage-1+2 给位姿 | 0.535 | 0.594 |

   坏掉的那几个机位，机理是能对上的：位姿不一致 → 同一表面在各视角投影错位 → 高斯被拉长去
   覆盖这份分歧 → 沿视线方向的细长高斯在别的视角成了条纹。这类误差把高频细节搬家而不是抹掉，
   MSE 上互相抵消（所以 PSNR 稳甚至涨），LPIPS 在 VGG 特征上直接罚它。
5. **两套位姿的分歧量级在两份样例里几乎相同**，所以「位姿差多少」不是解释 4 dB 的钥匙，
   「哪套自洽于图像」才是。方法：帧间相对旋转差（与全局坐标系无关）+ Umeyama Sim(3) 对齐后看残差。
   这些数都由 `14_audit_pose_choice.py` 现算，复现只需给两个 run 目录：

   ```bash
   python finesplat/14_audit_pose_choice.py \
       --run-a <无位姿 run 目录> --run-b <给位姿 run 目录>   # 差值按 b−a 报
   ```

   | 量 | case1 | case2 |
   |---|---|---|
   | 帧间相对旋转差 mean / max | 1.245° / 1.976° | 1.290° / 2.047° |
   | 对齐后逐帧朝向差 mean / max | 0.899° / 1.427° | 0.946° / 1.580° |
   | 相机中心残差（占平均基线） | 0.99% / 1.70% | 1.13% / 1.82% |
   | 归一化 fx/size：DA3 vs 端侧 | 0.97992 vs 0.97520（0.48%） | 0.96063 vs 0.97520（1.49%） |
   | 两套 world frame 的全局旋转 | 179.88° | 179.66° |

   注意最后一行：端侧管线的 world frame 与 DA3 差约 180°。**这对渲染无害**（高斯与相机在同一
   坐标系里），但**直接比相机中心差向量会得到 94° 这种无意义的数**——必须先对齐。
   case2 的内参差更大（1.49% vs 0.48%）却仍然不亏，进一步说明「姿态误差大小」不是胜负手。
6. **控制组照旧通过**：把 DA3 自己导出的 `cameras.json` 回灌 `POSES_JSON` 跑 posed 分支，   指标**逐位复原** 23.898466110229492 / LPIPS 0.10693359375 / SSIM 0.8101047873497009
   （`finesplat/ctl_selfpose/`）。posed 链路本身无损，差异只能来自位姿集合本身。
7. **绝对数字不可跨样例比**：case1 是哑光低频的毛绒玩具，case2 是真人 + 百叶窗/键盘/纸箱文字
   的高频细节、大景深、还有厚镜片反光，差 3～4 dB 属场景难度，不是模型退化。跨样例只比
   「同向还是反向」这类趋势。

### 本组边界

- 同样是**自一致**口径（10 图既 context 又 target），不给新视角泛化；同样没有真 GT 位姿。
- 想知道「给真 GT 位姿能到多少」，必须换 DL3DV/RE10K 这类带真值相机的数据——两份外部样例
  互相印证不了这件事。
- 单场景、单次；未扫 `KEEP_PER_VIEW`、未跑 EPA。
- 锐度比只是「糊不糊」的代理（对噪声/对比度也敏感），不能当几何精度的度量；要判几何得靠
  真值深度或独立网格，这两份样例都没有。
- **以后报位姿对比必须给逐视角**：case2 的 6 赢 4 输说明全视角均值会把两种相反效应平均成
  「差不多」，而 case1 的全输又会让单场景结论显得很硬。样例目录里留了
  `zoom_view{0,3,8}.png`（target / 无位姿 / 给位姿 三联）就是给逐视角复核用的。

## 2026-11-30 · 分辨率不是旋钮：224 已经是官方口径，抬高到 336/448/616 直接崩

起因是一个看起来很简单的问题：「端侧给的原图是 704²，要不要按官方训练分辨率 224 跑？」
先把事实摆清，再给实测。

### 事实一：704 是原图，模型从来没见过 704

`case2_nopose_recentered/images/*.png` 是 704×704，但送进网络前走
`ext_dataset.py` 的 **Lanczos + 中心方形裁剪到 224×224**（`data.resize_h/w=224`，
`resize_mode=lanczos`，`square_crop=true`）。判据三条，都能自查：

- `s2_np/run_config.yaml` 里 `resize_h: 224 / resize_w: 224`；
- 日志 `🔧 camera_mode=... resize=224`，权重名 `finesplat_224res.pt`；
- `s2_np/000001_case2/{rendering,target}/*.png` 实测尺寸就是 `(224, 224)`。

所以「改成 224」不是改进项，而是**现状**——这一步没有任何可换的余量。

### 事实二：那往上抬呢（同一份 224 权重，只改 `RESIZE`）

用 `STAGE1_ONLY=1 + STAGE2_STEPS=0` 走纯 Stage-1 出口（补丁见
`finesplat/patches/stage2_numsteps0.md`，4 步零初始化头的数字与之逐位相同，可互相校验）。
四个分辨率都取 14 与 4 的公倍数，保证 DA3（patch 14）与 stage1（patch 4）都能整除：

| resize | 每场景高斯 | PSNR | LPIPS | SSIM |
|---|---|---|---|---|
| **224（官方）** | 125,440 | **23.404** | **0.1260** | **0.7993** |
| 336 | 282,240 | 17.312 | 0.3887 | 0.5893 |
| 448 | 501,760 | 16.152 | 0.5156 | 0.5815 |
| 616 | 948,640 | 15.111 | 0.5977 | 0.6051 |

不是「略降」，是**崩盘**：336 就掉 6.1 dB，616 掉 8.3 dB，同时高斯数涨 7.6 倍。也就是说
「把图放大再跑」既更慢更占显存，画质还断崖式变差——这不是超分，是分布外推理。

### 为什么抬不动：三处硬绑定

1. **高斯尺度先验绑在像素尺度上**：`stage1.py` 的 `scale_bias=-5.5137` 与 `patch_size=4`
   是配套的——一个 4×4 像素块对应多大世界尺度，是 224 训练时学出来的。换分辨率后图像内容
   变了尺度，高斯还是按老先验铺，于是要么糊成一片、要么碎成点。
2. **DA3 骨干要求边长是 14 的倍数**：`704 = 14 × 50.28` 不是整数，直接 CUDA assert
   （`stage1.py:225` `pose_regressor` 内部）。所以 704 连位姿都出不来，这也是为什么表里
   只扫到 616（`14×44`，同时 `4×154`）。
3. **Stage-2 的网格在构造时和 `image_size` 绑死**：`self.side = image_size // patch`，
   `ErrorLifter` 的稀疏采样用 `self.image_size` 做边界。>224 时 `_sample_sparse` 索引越界
   （`stage2.py:296` 处报 device-side assert，真实越界在它上一行的 gather）。所以
   `RESIZE=336/448/616` 配 `num_steps>=1` 是**根本跑不起来**，必须先用 0 步绕开。

结论：**换分辨率等于重训**，不是推理期开关。真要 448，得在 448 上微调 Stage-1 的高斯头
（至少 `scale_bias` 与归一化统计要跟着数据走），而不是改一个 yaml 字段。

### 顺带查出来的事：自一致口径里 4 dB 是「两路相机不一致」造成的

做 0 步兜底渲染时发现一个反常：同一份高斯（PLY 的 md5 完全相同：
`a0891ddb6cebc445abf3a1ae10b76886`），渲出来的图却有 4 dB 差距。追下去是**相机分支**：
官方 `out["render"]` 用 target 分支的 `pred_t_c2w` + `pred_t_fxfycxcy` 渲 target 图；
而自一致评测里 target 图就是 context 图，context 分支也有一套自己的预测。两套不是同一组数：

| 外参 | 内参 | PSNR | 说明 |
|---|---|---|---|
| context | context | **27.468** | 用输入自己的相机渲输入图 |
| target | context | 26.702 | 只换外参 |
| context | target | 23.703 | 只换内参 |
| **target** | **target** | **23.404** | 官方口径 |

两路预测的实际差异（`cameras.json` 的 `context` / `target` 两块直接比）：

- `fx` 215.18 vs 217.68 → 差 **2.50 px（1.16%）**，`cx/cy` 都是 112.0，完全一致；
- 旋转平均差 **0.335°**（单帧最大 1.324°），平移差 0.52%（相对相机半径）。

所以这 4.06 dB 的拆分是：**内参 3.30 dB + 外参 0.77 dB**，成因是「同一批图，DA3 在两条
分支上给出的焦距差 1.16%」。这不是官方 bug——正常用法里 target 是留出视角，本来就该用
`pred_t`；但在**自一致评测**这个用法下，它意味着任何「模型侧改进」都在和一个 1.16% 的
焦距误差赛跑，量级恰好就是 3～4 dB。这与前面两节「位姿是瓶颈」的结论同向，只是把
「位姿」细化到了「内参焦距」。

### 机制落到「绕主点缩放」：0.988 就救回 3.06 dB

上面的拆分是靠「换外参 / 换内参」做的对照，只能说明差在相机，说不了差成什么样。再做一层：
把 TT 的渲染图**绕主点缩放 s 倍**再算 PSNR，扫 s。若最佳 s≠1 且曲线在 s 上成尖峰，那这个
差就是焦距（径向尺度）；若能靠平移救回来，就是位姿偏了。

`finesplat/15_probe_camera_scale.py`（边缘复制填充，全图口径，与官方 metrics 可比）：

| 组 | s=1.000 | 最佳 s | 最佳处 PSNR | 平移 2 px 对照 |
|---|---|---|---|---|
| II（context 内外参） | **27.464** | 1.000 | 27.464 | 19.895（−7.57） |
| TT（target 内外参） | 23.403 | **0.988** | **26.460（+3.06）** | 19.860（−3.54） |

- 最佳 s = **0.988**，而 `fx_ctx / fx_tgt = 215.18 / 217.68 = 0.9885` —— 两个独立来源对上了。
- 曲线是尖峰：0.984→25.98、0.988→26.46、0.992→25.83、1.000→23.40；平移一律更差。
  所以不是「平移错位」，是**渲染整体大了一号**（绕主点外扩 1.2%）。
- 于是 4.06 dB 拆成 **3.06（焦距）+ 1.00（外参 0.335° 与透视/重采样）**。

这件事对汇报口径的意义：**同一份高斯、换一套相机，PSNR 能差 4 dB，而全图几乎看不出**
（1.2% 的缩放，画面上人像只是「偏大一圈」）。所以「A 比 B 高 0.4 dB」这种量级的排序，
在相机口径没锁死之前没有意义——它比焦距误差小一个数量级。

### 本组边界

- 单场景（case2）、单次、Stage-1 出口、自一致口径、224 评测；没跑 Stage-2（>224 跑不起来）。
- 表里的 PSNR 是**各自分辨率上**算的，跨行不可严格比（GT 的高频含量不同）。但 6 dB 的落差
  远超口径差异，方向可信。
- 相机组合那组只在 224 上验过；换分辨率后 `pred_i` 与 `pred_t` 的差是否同量级，未测。
- 「内参 1.16% → 3.3 dB」是相关性，不是受控实验：真要定量，得固定其余变量只扰动 `fx`。

产物：`case2_nopose_recentered/finesplat/res_scan/`
（`r336_tt / r448_tt / r616_tt` 三档 + `mix_{ii,ti,it,tt}` 四种相机组合；每档含
`run_config.yaml`、`metrics.json`、`rendering/`、`target/`、`point_cloud.ply`）。
同目录下 `r{224,336,448,616}_s1raw` 是更早一版兜底渲染（`FS_RENDER_MIX=ii`）跑的，已被
`*_tt` 取代，只作对照留档，**引用数字一律用 `*_tt`**。


## 2026-11-30 · 更正：给定位姿掉的那 5～6 dB 是**代码 bug**，不是位姿差

**背景**：同事用 AI 复现同一条开源链路，得到「输入 pose 更好或持平」；我这边 case1 −4.0 dB、
case3 −6.5 dB。按「谁的结果更可能错」先查自己的代码，查出给定位姿分支漏了官方的一整段归一化。

### 病灶

`src/model/stage1.py:131-138`：`camera_mode=gt_pose_gt_intr` 直接早退，返回 GT 位姿，
**`_shared_scene_normalization` 一步都不执行**。而位姿-free 分支（`_forward_and_normalize`）
对 DA3 预测位姿做三步（`stage1.py:236-258`）：

1. 按 context 相机中心的**均值**平移；
2. 转到「平均 forward / 平均 down / cross」构成的**平均相机系**；
3. 再除以 `max|t|`（`scene_scale`）。

我在 `11_convert_hisilicon_cameras.py` 里只补了第 3 步的等价物（`max|C|` 归一），
前两步完全没做。端侧 JSON 的原点是**物体中心**（`recenterOffset` 已应用），DA3 的原点在
相机阵附近，两者世界朝向还差约 180°——于是模型收到一组训练分布外的绝对相机位置。

### 症状：不偏，只糊

- `15_probe_camera_scale.py` 扫缩放：最佳 s=**1.000**（21.65 一点没动），平移 3 px 更差（19.85）；
- 拉普拉斯方差 0.80×，LPIPS 0.085 → 0.289；
- 逐视角 PSNR 全体下降 4.6～10.3 dB（不是个别机位），均值 −6.47。

错位型失败会表现为「最佳 s≠1」或「平移能救」，这里都不是——是整体被过度平滑。

### 四组合交叉（case3，同一模型同一批图，只改相机）

| 位姿 | 内参 | PSNR |
|---|---|---|
| DA3 | DA3 | **28.12** |
| DA3 | JSON | 26.54 |
| JSON | DA3 | 21.41 |
| JSON | JSON | 21.65 |

→ **外参主导（−6.7 dB），内参只值 1.6 dB**。而两套外参经 Umeyama 对齐后：中心残差 0.9%
场景尺寸、逐对相对旋转差 1.03°（max 3.03°）、最优解是纯旋转无镜像——位姿本身没错。

### 修复与效果

`PosedDataset` 直接调用官方 `GeometryBackbone._shared_scene_normalization`（不重写）。

| 例 | s2_np（无位姿） | s2_p 修前 | s2_p 修后 | 修后−修前 | 修后−np |
|---|---|---|---|---|---|
| case1 | 27.82 | 23.81 | **30.62** | +6.81 | **+2.80** |
| case2 | 23.90 | 24.32 | **29.24** | +4.92 | **+5.34** |
| case3 | 28.12 | 21.65 | **27.00** | +5.35 | −1.12 |

34 例全量跑完（`16_batch_quad_cases.sh`，每例 136 段产物齐备）：

| 模式 | PSNR | SSIM | LPIPS |
|---|---|---|---|
| s1_np（Stage-1，DA3 自预测） | 22.74 | 0.7920 | 0.1357 |
| s2_np（Stage-2，DA3 自预测） | 23.52 | 0.8075 | 0.1164 |
| s1_p（Stage-1，端侧 JSON） | 24.94 | 0.8730 | 0.1168 |
| s2_p（Stage-2，端侧 JSON） | **26.60** | **0.8970** | **0.0941** |

- **给定位姿 vs 自预测**：34 例里 30 例给定位姿 PSNR 更高，均值高 3.09 dB（逐例 −15.56 ～ +1.12）；
  只有 case3/11/12/18 例外，其中 case11/18 基本打平（±0.1 dB）。
- **Stage-2 增益**：DA3 位姿 30/34 为正、均值 +0.78 dB；端侧位姿 **34/34 全为正**、均值 +1.67 dB；
  LPIPS 两档都同向下降（−0.0193 / −0.0228）。
- **SSIM/LPIPS 与 PSNR 同向**：s2_p 在三项上都最好，不是单指标的偶然。

结论改为：**在规范系一致的前提下，端侧 JSON 位姿稳定优于 DA3 自预测**，
与同事的观察一致。此前「输入位姿更差」的结论全部撤回。

### 顺带得到的灵敏度尺子（规范系下给 DA3 位姿加 iid 噪声）

| 噪声 | 0° | 0.5° | 1.0° | 2.0° |
|---|---|---|---|---|
| PSNR | 28.12 | 25.64 | 23.55 | 21.37 |

≈ **−4.6 dB/度**。以后哪一档结果比这条曲线预期的还差一大截，先查口径，再怀疑模型。

### 本组边界

- 自一致口径（target = 输入图），不能代表新视角；「给定位姿更好」仍需留出视角复核
  （每例切 2 个视角不进重建）。
- 灵敏度曲线是 iid 旋转噪声，与「系统性偏差」（整段基线/朝向偏移）不可直接换算。
- 四组合交叉只在 case3 做过；全量 34 例是修前/修后对照，不是四组合。
- 端侧位姿仍是旧管线估计值，非真 GT；这组能说明「这份位姿够用」，不能说明「真 GT 能到多少」。

## 2026-11-30 · 训练链路复现：四轮冒烟实测（Stage-2 / E2E / 感知分支 / unposed）

训练代码全部自建（18 下载、19 数据转换、build_train_config 配置生成、20 静态自检、
21 冒烟、22 正式入口），静态审计 14 条见 NOTES.md §7。本节只记**运行期实测**。

### 数据与自检

- 自有 DA3 场景 55 个全部通过 19 号转换（npz `extrinsics` 即 w2c 直接存、内参按
  1440/378=1920/504=3.8095 还原到原图分辨率、不做归一化——归一化是数据集/模型侧的活）。
- 32 帧场景在官方 `_FRAME_DIST_BY_NUM_INPUTS` 下只能进 [2,6,12,24] 桶（32 桶
  min_required=31+1>32 判不可用），配置生成器自动裁桶。
- 20 号七段自检全绿；其中 S2 用 06b 与官方 `_shared_scene_normalization` 做 200 组
  对拍，逐元素差 **0.000e+00**（针对上次 PosedDataset 漏归一化的点名错误）。
- 用官方 `DynamicInputDataset._get_views` 实读转换产物：max|t_ctx|=1、无 NaN、
  224 口径下主点=112、fx≈219。

### 四轮冒烟（单卡 3090，Stage-1 底座暂用 09 号剥离版）

| 轮次 | 配置 | 结果 |
|---|---|---|
| Stage-2-only | 20 步，纯 MSE | ✅ 13.22M trainable、0.65 s/step、ckpt 161MB / 150 tensor / stage2 13.01M（剔 `model.*` 属官方设计） |
| E2E | 5 步 + grad_ckpt | ✅ 1407.75M trainable（梯度穿透 Stage-1）、**显存顶满 24242/24576 MiB**、123–134 s/step、ckpt 22.5GB / 998 tensor（含 model.pose_regressor 1155.40M） |
| 感知分支 | `.mat` 534MB 就位 | ✅ loss 含 perc 0.32、~1–3.8 s/step、官方口径 perceptual_weight=0.2 |
| unposed_ratio=1.0 | 5 步，stage2 配置 | ✅ 每步走 DA3 `pred_pose_pred_intr` 联合 pass（train_finesplat.py:406-408 逐步切 camera_mode）、2.0–4.5 s/step、RC=0 |

### 冒烟里踩到的脚本坑（都已修）

- `${UNPOSED_RATIO:+UNPOSED_RATIO="..."}` 作为命令前缀展开后**不会被 bash 认作赋值**，
  被当成命令名报 `command not found` 且 python 没跑——上一轮"通过"是假的，改 `export`。
  修复后重跑，确认生成的配置里有 `unposed_ratio: 1.0`（此前配置文件里根本没这个键）。
- `.mat` 用 `wget -c` 断点续传时半截文件骗过 `[ -f ]`，改按大小 >500MB 判就绪。
- e2e 缺 `train/stage2_224res.pt` 时 `torch.load` 直接 FileNotFoundError，
  冒烟脚本改为整键置 null 冷启动。

### 待办（正式训练前）

- `train/stage1_224res.pt`（6.15GB）+ `train/stage2_224res.pt`（55.65MB）从 hf-mirror
  下载中（~4MB/s，约 30 分钟）；下完后跑 `20 --require-assets` 与 `22_train.sh DRY=1`
  做开跑前总关。
- E2E 在 3090 上显存顶满且 ~130 s/step，55 场景正式 e2e 建议只在 H100 跑或减 batch；
  Stage-2-only（0.65 s/step）在 3090 完全可行。
