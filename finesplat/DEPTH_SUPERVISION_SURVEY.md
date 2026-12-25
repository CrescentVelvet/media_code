# 深度监督 × 前馈重建：业界思路与消融调研

> 撰写 2026-12-22 · 面向 E6 系列（`media_code/finesplat`）的选型参考
> **所有数字标注出处，可回原文核对；不确定处标【待核实】。结论先行，推导在后。**

---

## 0. 结论先行

> ⚠️ **本节已按 §8.1 评审修正回填（2026-12-23）**：原判断 1 把 E6-pure 的 −2.60 dB 误归因为
> 「多视角下深度监督为负」，实际主因是**域偏移**（E6 §7 原因 A，证据最强）。措辞过强处（§8.4）
> 一并放宽。

**一句话**：深度监督在前馈重建里的价值**与视角数、监督源质量相关**；**现有消融数据主要来自
ParticleSplat 一篇**（单视图 vs 多视图），其余为推断 —— **「视角越少、深度监督越关键」保留为假设**，
不是已确立的规律。单视图 RGB-D 去掉深度监督等于几何完全欠定，与「视角数」是同一件事的两面。

三条可直接用于 E6 决策的判断：

1. **E6 的 10 输入视角下，深度监督的渲染收益未经证实，但掉点主因已定位为域偏移。**
   ParticleSplat 的消融是唯一直接对照：单视图去掉深度监督 PSNR 25.35 → **19.63（崩，−5.72 dB）**，
   多视图去掉后 28.38（**几乎不掉**）。
   ⚠️ **E6-pure 的 DL3DV −2.60 dB 不能作为「多视角下深度监督为负」的证据** —— E6 §7 原因 A 原文
   写「**数据域偏移（证据最强）**……纯 Hypersim 掉 2.6 dB，混合 50% 掉 1.0 dB，接近随占比线性」。
   E6-1 的 −1.01 dB 同样是域偏移，不是深度监督的罪。**E6-2 把合成占比降到 7.5% 正是针对这个主因。**
2. **不要照搬任何论文的权重**。业界的 λ_depth 跨 **5 个数量级**（0.005 ~ 1000），差异来源有四层：
   **分母归一化口径**、监督量（视差 / 距离 / 渲染深度）、loss 形式与平均方式、以及 E6 特有的
   sigmoid 参数化（E6-2 §1.7 表 A）。E6 的 `DEPTH_W=1000` 是「÷ max_dist 归一化 L1」口径下
   按梯度范数标定的，与 Gesplat 的 `λ_depth=0.1` 不可直接比较。
3. **E6 已经走在业界前面的一点**：多数方法的深度监督用的是**单目伪 GT**（Depth Anything / VGGT），
   E6 用的是 **Hypersim 合成米制 GT**（RAY_DISTANCE，零换算）。这让 E6 免于「伪深度误差污染几何」
   这个业界最普遍的问题（PM-Loss 附录 Figure A、AnySplat 的 30% 置信度筛选都是为此）。

> 🆕 **2026-12-25 深化结论（§9–§12）**：上面三条只回答了「深度监督怎么用」。
> 把视野扩到「业界所有几何约束机制」后，得到三句新判断：
> - **几何退化的靶子不止「深度值」一个**。2026 年一批工作（SurfSplat、2DGS、FMGS）在处理
>   表面不连续、高斯各向异性退化、半透明堆叠 —— 这些是深度 L1 管不到的（§9.1 靶子表）。
>   E6-1 的「深度 −33% 但 PSNR +0.09」正是「只打了靶子 ①」的证据。
> - **2Xplat 的结构决定了它只能打靶子 ①**：无 cost volume、无单目先验、渲染只拿 RGB（§10）。
>   想打靶子 ③④ 需要改光栅器或换 backbone，成本远高于深度监督本身。
> - **r0 有两个被忽略的量化变化**：高斯数降到 0.735×（有效深度像素 −27%，§11.1）、
>   sigmoid 工作点让 Hypersim 的有效梯度是 G-Objaverse 的 3.3 倍（§11.2）。
>   若 A 段收敛慢，**先怀疑这两条，别先调 w**。

> 🆕 **2026-12-25 二次增补（§13，对照外部调研表）**：把「监督源轴」之外的两条轴补齐 ——
> **跨视图对应轴**（B 类：3D Consistency Tokens / LocusGS / CoReSplat 的角度覆盖采样）与
> **表征轴**（C 类：VolSplat / GrapeSplat / OctreeSplat / ZipSplat 的 voxel/query 范式）。
> 三轴合并看：**E6-2 在监督源轴上强（米制 GT），在几何机制轴只打靶子 ①，在表征/对应轴完全没碰** ——
> 这是「深度监督能修多少几何」的天花板所在（§13.8）。

> 🆕 **2026-12-25 三次增补（§14，落位决策表）**：七个靶子与 §13 的业界方法逐条落到
> 「E6-2 已有 / 新开 E6-3 / 别的编号 / 否」。结论：**只有一个靶子值得新开臂 —— ② 深度梯度正则 → E6-3**；
> 「优化 E6-2」的窗口已关（r0 已开跑）。原 E6-3（Chamfer）已取消编号并入 E6-2-A3，原 E6-4 顺位改号 E6-3。

---

## 1. 业界方法的七条技术路线（监督源轴：怎么监督深度）

### 1.1 路线总览

| 路线 | 核心机制 | 代表 | 监督源 | 归一化口径 | λ |
|---|---|---|---|---|---|
| **A. 单目伪 GT + scale-invariant** | 减中位数 ÷ MAD，容忍单目深度的尺度/偏移未知 | Long-LRM、AsySplat、Lyra | Depth Anything / ViPE | scale-invariant | 0.01 / 0.05 |
| **B. 单目伪 GT + 置信度筛选** | 只用高置信像素，避开边界与不确定区域 | AnySplat | VGGT | 逐项 | — |
| **C. 分层 patch 归一化** | patch 内减均值 ÷ patch 标准差 + 全图标准差，双尺度 | DET-GS | Depth Anything V2 | 双尺度 | γ=0.1 |
| **D. 点图 / 3D 最近邻** | 3D 空间重新匹配，不绑逐像素对应 | PM-Loss | VGGT / Fast3R 点图 | 3D 平方距离 | 0.005 |
| **E. 渲染深度监督** | 监督光栅化出的深度（含 alpha 合成），而非网络直出 | Gesplat、Stipple、SHARP | 光流对极三角化 / 锚帧深度 | 直接 L1 或逆深度 | 0.1 / 1.0 |
| **F. 逐视角位置直接监督** | 直接罚高斯中心位置（L2） | EVA-Gaussian | GT 位置 | — | 1.0 |
| **G. 深度监督降频** | 每 5 iter 才调一次深度损失 | DET-GS | — | — | — |

> ⚠️ **Lyra 口径统一（§8.2 第 11 条）**：Lyra 归入 A 类（scale-invariant 路线），但其具体做法是
> **median 中心化**（是否除 MAD【待核实】）。Long-LRM 的完整做法是「减中位数 ÷ MAD」，
> Lyra 若只做 median 中心化则弱一档。§3 对照表与本表口径已统一，不再各写一套。

### 1.2 逐条路线详解

#### A. scale-invariant 单目伪 GT（最主流）

**Long-LRM**（arXiv 2410.12781v2，ICCV 2025，§3.4）是这条路线的源头，几乎所有后续工作都引它：

```
L_depth = (1/M) Σ Smooth-L1(D_ida, D_ipred)
归一化：减中位数 t(d_i) 再除以平均绝对偏差 (1/HW)Σ|d_i − t(d_i)|
λ_depth = 0.01, λ_opacity = 0.1, λ_perceptual = 0.5
```

论文给出的动机（§3.4，**中文为本库转译，非原文逐字**）值得记住，因为它解释了
**为什么深度监督在渲染指标之外还有价值**：

> *"训练不稳定是大规模训练的一个众所周知的难题。在我们的任务中，我们观察到不稳定性来自于
> 优化高斯位置时的困难。仅使用渲染损失时，模型会产生被称为'浮动体'的不适定高斯，它们并不位于
> 实际的 3D 表面上。"*

机制可概括为：**深度监督 = 把 floater 拉回真实表面 + 防梯度爆炸**。

**AsySplat**（arXiv 2607.10995）直接照搬，并只加了一处改动 —— 按 `p_c/p_f = 2` 下采样监督分辨率。
注意其笔记已核实：论文只写 "normalized" 未给公式，溯源才知是 Long-LRM 的 median/MAD。

**Lyra**（arXiv 2509.23541）用 `L_depth` 权重 **0.05**，GT 来自 **ViPE 估计的一致视频深度**，
median 中心化后 smooth-L1（`loss.py:39-42,55-67`）。

#### B. 置信度筛选（AnySplat 的做法）

AnySplat（arXiv 2505.23716）的深度监督有一个值得注意的设计：**几何一致性损失仅使用置信度最高
的 30% 深度像素**。理由是 VGGT 在物体边界等低置信区域误差大，全量监督会把噪声灌进几何。

这是对「伪 GT 质量不稳定」这个问题的**最直接工程解**。E6 用合成 GT，不存在这个问题，
但反过来也说明：**如果哪天 E6 要扩到真实数据（UE 人像 / DL3DV 无 GT），置信度筛选是必备组件**。

#### C. 分层 patch 归一化（DET-GS）

DET-GS（arXiv 2508.04099v1，**逐场景优化 30k iter，不是前馈**）提出双尺度归一化：

```
D_patch(x) = (D(x) − μ_P) / (σ_P + δ)      # patch 内均值/标准差（式 5）
D_image(x) = (D(x) − μ_P) / σ_I             # patch 均值 + 全图标准差（式 6）
L_depth = γ‖D_patch(D) − D_patch(D^e)‖² + η‖D_image(D) − D_image(D^e)‖²
γ=0.1, η=1, β=0.1, φ=0.8
```

> ⚠️ **式 7 的平方（§8.4 订正）**：原文漏了平方，DET-GS §IV-B 的 `L_depth` 是 **L2 两项**
> （`γ‖·‖² + η‖·‖²`），不是 L1。

**动机**：论文明确批评「non-local depth regularization」—— 全局逐像素匹配对深度估计噪声高度敏感，
会产出 bumpy 表面与错位边缘。patch 归一化让模型先学**局部相对几何**（椅子曲率、墙面纹理），
再用全图标准差维持场景整体一致性。

> ⚠️ **口径提醒**：E6 主文档 §11.3 把 DET-GS 归入 C 类「scale-invariant / 排序」，
> 但需补充两点：① DET-GS 是**逐场景优化**（官方 3DGS 框架，30k iter），不是前馈 —— 它的结论
> 不能直接迁移到前馈设定；② 它的 Canny 掩码 `m(x)=1 if E(x)=0`（式 9）只作用在 `L_edge` 平滑正则
> （式 11），**主深度监督 `L_depth`（式 7）是全图无掩码的** —— 即「边缘豁免平滑」而非「边缘剔除」。
> 这两点 E6 文档已记录第 ② 条，第 ① 条建议补上。
> ⚠️ **对本库结论的影响**：patch 双尺度**不保留米制尺度**（patch 项减均值后绝对深度消失，
> 全图项除以逐视角 σ_I 只剩「patch 相对全图」的相对尺度）—— 已按 §8.1 第 2 条在 §4.2 改为不采纳。

#### D. 3D 最近邻 / 点图（PM-Loss）

已在 E6-2 方案中详述（`ABLATION_448_P8_GPP64_DEPTH_SUPERVISION_2.md` **§1.6 并入条件 + 附录 A 实现要点**；
原 `…_DEPTH_SUPERVISION_3_CHAMFER.md` 已删除并整合）。核心数字：
3D NN 的 Overall Med. 0.106 vs 2D 逐像素 0.114（Table 3，DTU 2-view）。

> ⚠️ **引用已按 §8.2 第 6 条更新**：原文引用的 E6-3 文档已不存在（该编号 2026-12-25 已取消，
> Chamfer 并入 E6-2-A3；现 E6-3 = 深度梯度正则，见 `ABLATION_768_P8_GPP16_DEPTH_GRAD.md`）。

#### E. 渲染深度监督（与 E6 的 `dist` 监督是**两条不同路径**）

这条路线监督的是**光栅化输出的深度**，含 alpha 合成，不是网络直出的逐高斯深度：

- **Gesplat**（arXiv 2510.14136）：`L_depth = L1(D̂, D)`，D 来自**光流 + 对极三角化**（**是否米制【待核实】**），
  **2000 iter 后才启用**（λ 从 0 跳到 0.1）。⚠️ **逐场景优化，不是前馈** —— λ 不可迁移到 E6。
- **Stipple**（arXiv 2608.00931，实时 SLAM+3DGS）：`L_depth = ‖1/D − 1/E[D̂]‖_1`（**逆深度 L1**），
  **仅锚帧**（约 10% 关键帧）。
- **SHARP**（arXiv 2512.10685）：深度监督只作用于**第一层**（主可见表面）且**只在输入视角**；
  第二层（遮挡/视角相关效应）不直接监督，靠 TV 正则保持平滑。

> **对 E6 的意义**：E6 §3.1b 已经详细论证过为什么挂 `dist` 而非渲染深度（渲染深度 = alpha 加权
> 期望，三个问题：多视角 alpha 合成不一致、梯度被 alpha 稀释、floater 自我强化）。
> 业界的 E 类路线恰好说明这两条路径**并存且各有适用面**：Gesplat/Stipple 是逐场景优化或 SLAM，
> 高斯数少、alpha 合成相对干净；E6 是前馈 200 万高斯，合成更稠密，E6 的选择是对的。
> ⚠️ 「200 万高斯下更严重」是**推断**【未验证】（§8.4 措辞过强，已标注）。

#### F. 逐视角位置直接监督（EVA-Gaussian）

EVA-Gaussian（arXiv 2410.01425）用 `L_depth = ‖P_i − P_i^gt‖_2`，权重 **1.0** —— 直接罚高斯中心
位置的 L2 距离，不经过深度标量。这是「位置监督」而非「深度监督」，适合有 GT 位姿的场景。

#### G. 深度监督降频（DET-GS 的工程技巧）

DET-GS §IV-B 原文：*"The proposed Hierarchical Geometric Depth Supervision is **invoked every
5 iterations**"* —— 深度监督每 5 iter 才调一次。

**这是纯收益候选**：省时 + 减小白噪，且不改变 loss 口径。E6 的 loss 已按有深度像素归一化
（`valid.sum()` 归一），降频不改口径。⚠️ 但这是**新变量**，单变量纪律下应记入开放项而非主臂。

---

## 2. 消融实验：业界数据汇总

### 2.1 「去掉深度监督会掉多少」—— 核心消融表

| 方法 | 设定 | 完整模型 | 去掉深度监督 | Δ | 出处 |
|---|---|---|---|---|---|
| **ParticleSplat** | RLBench **单视图** 1×RGB-D | 25.35 | **19.63** | **−5.72 dB（崩）** | 表 8 |
| **ParticleSplat** | RLBench **多视图** | 28.77 | 28.38 | **−0.39（几乎不掉）** | 表 8 |
| **Lyra** | RE10K | 24.74 | 24.31 | −0.46 | 表（损失消融） |
| **AnySplat** | Hypersim，去**蒸馏损失**（含深度蒸馏） | 18.25 | **7.28** | **−10.97 dB（崩）** | 消融表 |
| **AnySplat** | Hypersim，去**几何一致性损失** | 18.25 | 18.20 | −0.05 | 消融表 |
| **SHARP** | ScanNet++ DISTS | 0.063 | 0.229 | **DISTS 崩 3.6×** | 表 8/9 |
| **SHARP** | Tanks DISTS | 0.126 | 0.301 | **DISTS 崩 2.4×** | 表 8/9 |
| **Long-LRM** | DL3DV | — | — | 深度监督**提高 PSNR 并稳定训练** | §5.2 |
| **FineSplat** | DL3DV **6v / 75K**（**全程无深度监督**） | 27.325 | — | 仅 RGB 即达 SOTA | Table 1 |
| **FineSplat** | DL3DV **24v / 301K**（同上） | 27.233 | — | 较 2Xplat 24v 的 24.354 **+2.88** | Table 1 |
| **ZipSplat** | 深度损失权重**默认 0**（可选 GT 深度 ℓ1 默认关闭） | — | — | 视为主流路线的对照组 | `gaussian_head.py:382-399` |

> ⚠️ **FineSplat 两个数字都是原文真值，对应不同视角数与高斯数**（Table 1 一行三档：
> `Ours 75K→27.325 / 151K→27.140 / 301K→27.233`）。原 §2.1 表标「24v」却填了 6v 的 27.325，
> 已按 §8.2 第 10 条拆成两行（codex 判断「内部不一致」成立，但归因需修正为「漏了视角列」）。

### 2.2 三条规律

> ⚠️ **规律一已按 §8.1 第 1 条修正**：原文把 E6-pure 的 −2.60 dB 当作「多视角下深度监督为负」的
> 证据，已删除。E6-pure 的掉点主因是**域偏移**（E6 §7 原因 A）。

**规律一（假设，非结论）：视角数可能是决定性变量。**
ParticleSplat 的单视图 −5.72 dB vs 多视图 −0.39 dB 是最干净的对照（同模型、同数据集、同 loss）。
**但这是现有唯一直接对照** —— 单视图 RGB-D 去掉深度监督等于几何完全欠定，与「视角数」是同一件事的
两面，不能分离出「视角数」这个独立变量。AnySplat 的「去蒸馏损失 → 7.28」看似更极端，但它去掉的是
**深度蒸馏 + 位姿正则两者的合体**，不能单独归因给深度。
**E6 的 10 视角是否落在收益衰减区，目前没有直接证据。**

**规律二：深度监督的收益常体现在几何与稳定性，而非 PSNR。**
- Lyra 的 −0.46 dB 是六项消融里中等偏小的（LPIPS −1.03、多视角融合 −7.04 更致命），
  但论文 Figure 11 显示无深度监督会出现**扁平几何**。
- Long-LRM 的表述最直接：深度监督「提高 PSNR **并稳定训练**」—— 稳定性收益不体现在单点 PSNR 上。
- **E6-pure 的实测完全符合这条**：Hypersim target 渲染深度 MAE −33%、DL3DV 跨视角一致性 −32%、
  floater 占比 33%→23%，但 Hypersim target PSNR 仅 +0.09（命题 B 不成立）。

**规律三：「无深度监督」在前馈路线里完全可以成立，且可能更强。**
FineSplat（arXiv 2610.25011）全程**零深度监督**，DL3DV 24 视角 27.233 dB（较 2Xplat 24.354
**+2.88**），且高斯数只有 301K vs 1.2M。ZipSplat 把深度损失权重**默认设为 0**。
这说明前馈路线的「深度监督」并非必需品 —— 取决于 backbone 是否已有几何基座。

### 2.3 深度权重消融（Gesplat 的完整扫描）

Gesplat 表 4（LLFF trex 场景，PSNR/SSIM/LPIPS）：

| λ_depth | PSNR | SSIM | LPIPS |
|---|---|---|---|
| **0.1**（选用） | **19.532** | **0.649** | **0.318** |
| 0.2 | 19.102 | 0.623 | 0.360 |
| 0.3 | 17.173 | 0.570 | 0.392 |

**单调恶化** —— 论文归因「过强深度正则过平滑纹理细节」。这是**逐场景优化**设定，
但「深度权重过大 → 纹理过平滑」这个风险在前馈设定下同样存在，
E6 的 `DEPTH_W=1000` 需要注意（E6 §3.3 是按梯度范数定的，机制不同）。

---

## 3. 归一化口径与权重对照表（**最容易踩的坑**）

业界的 λ 跨 5 个数量级。**差异来源有四层，分母口径只是其一**（E6-2 §1.7 表 A）：
① 分母归一化；② 监督量（视差 / 距离 / 渲染深度）；③ loss 形式与平均方式
（Smooth-L1 在二次区梯度更小；逐像素均值 vs 逐 patch）；④ E6 特有的 sigmoid 参数化
（`∂dist/∂logit = 500·σ′`，工作点在低斜率区时梯度再小 1–2 个数量级）。

| 方法 | loss 形式 | 归一化 | λ | 分母量级 |
|---|---|---|---|---|
| PM-Loss | 3D 平方距离 | 无（米²/归一化单位²） | 0.005 | 平方距离，量级大 |
| Long-LRM / AsySplat | Smooth-L1 | scale-invariant（减中位数 ÷ MAD） | 0.01 | 归一化后 ≈O(1) |
| Lyra | Smooth-L1 | **median 中心化**（是否除 MAD【待核实】） | 0.05 | ≈O(1) |
| DET-GS | L2 | patch 双尺度归一化 | γ=0.1, η=1 | ≈O(1) |
| Gesplat | L1（渲染深度） | 无；**深度是否米制【待核实】**（光流+对极三角化） | 0.1 | 未知 |
| EVA-Gaussian | 位置 L2 | 无 | 1.0 | 位置 L2 |
| SHARP | 多项 | — | 1.0 | — |
| **E6** | **L1（dist）** | **÷ max_dist（=500）** | **1000** | **归一化后 ∈(0,1)** |

> ⚠️ **E6 的 `DEPTH_W=1000` 不「异常」**：它是在「÷500 归一化 + sigmoid 低斜率区」双重压缩下
> 标定出来的（E6 §3.3：200 步冒烟实测 `‖∂depth/∂xyz‖/‖∂l2/∂xyz‖` = 1e-4～4e-4，
> 取 1000 后深度梯度为 RGB 的 0.1–0.4 倍）。**不能与 Gesplat 的 0.1 或 Long-LRM 的 0.01 直接比较。**
> 任何跨方法的权重引用都必须带归一化口径。
> ⚠️ **Gesplat 的 λ 尤其不可迁移**：它是**逐场景优化**（不是前馈），且深度是否米制未核实
> （§8.2 第 12 条）。

---

## 4. 对 E6 的可操作结论

### 4.1 E6 相对业界的位置

| 维度 | E6 | 业界主流 | 判断 |
|---|---|---|---|
| 监督源 | Hypersim **合成米制 GT**（RAY_DISTANCE 零换算） | 单目伪 GT（Depth Anything / VGGT / ViPE） | ✅ **E6 更强**，免于伪深度污染 |
| 监督对象 | `dist`（网络直出逐高斯深度） | `dist`（Long-LRM/AsySplat/Lyra）或渲染深度（Gesplat/Stipple/SHARP） | ✅ 与 A 类同路 |
| 归一化 | ÷ max_dist（绝对尺度） | scale-invariant（Long-LRM 系） | ✅ **E6 更严**，保留米制绝对尺度 |
| 权重标定 | 按梯度范数实测（1000） | 直接给常数（0.01~0.1） | ✅ E6 方法更严谨 |
| 视角数 | 10 输入 | 单视图（SHARP/ParticleSplat）到 32（Long-LRM） | ⚠️ **是否在收益衰减区无直接证据**（§2.2 规律一已降级为假设） |

### 4.2 值得从业界借鉴的三件事（**已按 §8.2 第 7/8 条与 §8.1 第 2 条修正**）

1. ~~**【高】深度监督降频**（DET-GS §IV-B，每 5 iter 一次）~~ → **❌ 不采纳**
   **E6-2 §1.7 表 B 已否决**：A 段深度曝光 36K 与 E6-pure 唯一已知收敛点 40K 相当，
   再降到 1/5 是**反向操作**。DET-GS 是逐场景 30K iter、伪深度一次推理几乎免费，条件完全不同。
   （原判断「纯收益」是错的 —— 未核对 E6-2 的曝光预算。）

2. **【中】置信度筛选**（AnySplat，仅用最高 30% 置信像素）。
   E6 用合成 GT 暂时不需要。⚠️ **原判断「一旦扩到 UE 人像 / DL3DV 无 GT 域就是必备组件」已修正**：
   UE 深度**已是 24-bit 米制**（E6-2 §2，2026-12-23 更正），不需要筛选；而**无 GT 域根本没有可筛的
   置信度** —— 该机制适用于**伪深度**（AnySplat 的 VGGT 伪标签场景），不是 E6 的场景。
   定位改为：仅当未来引入伪深度源（如 DA3/VGGT 伪标签）时才需要。

3. ~~**【中】patch 双尺度归一化**（DET-GS 式 5/6）~~ → **❌ 不采纳**
   **原判断「patch 归一化不丢全局尺度（用全图 σ_I 而非 patch σ_P 做第二项）」是错的**：
   patch 项减 patch 均值后**绝对深度已消失**，全图项除以逐视角 σ_I 只保留「patch 相对全图」的
   相对尺度 —— **米制信息已丢**。且与 §4.3 否决 scale-invariant 的理由自相矛盾。
   **E6-2 §1.7 已独立否决**（E6 两源都是米制 GT，没有「尺度未知」需要容忍）。

### 4.3 不建议借鉴的三件事

| 项 | 理由 |
|---|---|
| ❌ scale-invariant（减中位数 ÷ MAD） | E6 有米制 GT，scale-invariant 会**主动丢弃绝对尺度**。E6 §9 已定：仅当 dist 直方图「宽峰但整体偏移」时才数值可用，且仍不作首选 |
| ❌ DET-GS patch 双尺度归一化 | 见 §4.2 第 3 条：不保留米制尺度，解决的问题在 E6 不存在 |
| ❌ 照搬任何论文的 λ | 归一化口径 + 监督量 + loss 形式 + 参数化四层差异，跨 5 个数量级（§3） |
| ❌ 渲染深度监督 | E6 §3.1b 已论证三个问题（alpha 合成不一致、梯度被 alpha 稀释、floater 自我强化）；「200 万高斯下更严重」是**推断**【未验证】 |

### 4.4 E6-pure 掉点的归因（**已按 §8.1 第 1/3 条重写**）

> ⚠️ **原文的两个错误**：① 把 −2.60 dB 当作「多视角下深度监督为负」的证据；② 建议「按 Gesplat 的
> 权重扫描思路做 λ 三点扫描，因为 Gesplat 的 −2.36 dB 与 E6 的 −2.60 dB 同量级」。
> **两者都是误归因** —— E6-pure 掉点的主因是**域偏移**，不是深度监督强度。

**E6 §7 的归因（原文，按证据强弱）**：

| 原因 | 证据 | 强弱 |
|---|---|---|
| **A. 数据域偏移** | 「纯 Hypersim 掉 2.6 dB，混合 50% 掉 1.0 dB，接近随占比线性」；50% 样本是合成室内（无噪点、宽基线 9 m / 视角变化 150°），外观分支适应合成图统计 | **最强** |
| **B. 自一致 PSNR 不奖励正确几何** | 海思榜评输入视角自一致，RGB-only 可用「相机前的半透明高斯当滤镜」拿高分；深度监督堵住捷径，几何变对但捷径分丢失 | 中（解释「高分案例掉最多、难例不变」） |
| **C. 深度梯度挤占外观学习** | E6-pure 域内 PSNR 持平（+0.09），说明 RGB 学习未被明显干扰 | **弱** |

**为什么 Gesplat 的 λ 扫描不可类比（§8.1 第 3 条）**：
Gesplat 是**逐场景优化**下「渲染深度权重过大导致纹理过平滑」，E6 的 −2.60 dB 是**纯 Hypersim 续训的
域偏移** —— **机制无关**。E6-2 §1.8 表 B 已决定不跑 λ 对照。

**E6-2 的处置已对症**：B 段把合成占比降到 7.5%（按剂量关系外推域代价 ≈ −0.2 dB），
正是针对原因 A；E6-2 §1.8 表 B 已决定不跑「DEPTH_W 1000→300」对照（原因 C 证据弱）。

---

## 5. 库内笔记索引（可回原文核对）

| 笔记 | 深度监督相关要点 |
|---|---|
| `3D-20250605-PM-Loss.html` | 3D 最近邻 vs 逐像素对应（Table 3）；点图来源可替换（Table 4） |
| `3D-20250923-Lyra.html` | scale-invariant 深度损失 λ=0.05；消融 −0.46 dB；Figure 11 扁平几何 |
| `3D-20251011-Gesplat.html` | 渲染深度 L1，2000 iter 后启用；λ_depth 三点扫描单调恶化 |
| `3D-20251113-Depth-Anything-3.html` | 带置信度尺度不变 ℓ1；120k 步后切 teacher 标签；表 6 证明 depth+ray 优于 point map |
| `3D-20251211-SHARP.html` | 双层深度（第一层监督/第二层 TV）；深度调整模块吸收尺度歧义 |
| `3D-20260713-AsySplat.html` | 深度监督逐条溯源到 Long-LRM §3.4；只加了 p_c/p_f 下采样 |
| `3D-20260802-Stipple.html` | 逆深度 L1，仅锚帧 |
| `3D-20261018-FineSplat.html` | **零深度监督**路线；§9.4 论证为什么不需要深度损失 |
| `3D-20261014-InfiniSplat-v2.html` | 冻结几何分支 + opacity 几何一致性诊断（Hypersim GT 深度） |
| `3D-20261015-前馈式高斯重建2026下半年调研.html` | ParticleSplat 单/多视图深度监督消融（19.63 vs 28.38） |
| `3D-20260603-ZipSplat.html` | 深度损失权重默认 0 |
| `3D-20241002-EVA-Gaussian.html` | 位置 L2 直接监督，λ=1.0 |
| `3D-20250918-FMGS-Avatar.html` | **选择性梯度停止**（§7 详述）；多模态损失争抢同一高斯参数 |
| `3D-20260813-LocusGS.html` | query token 加显式 3D 锚点（μ+r）；DL3DV 4v +1.36 dB；token 散布 −26×（§13.3） |
| `3D-20260603-ZipSplat.html` | scene token 绑源 patch；cone loss（消融 +1.51 dB）+ GeoCE；DL3DV 64v +8.40 dB、高斯 1/24（§13.4） |
| `3D-20261105-QuerySplat.html` | 几何/外观双查询解耦 + VGM 先验；DL3DV pose-free +2.30 dB（§13.4） |
| `3D-20261006-DensiTok.html` | 几何 token 空间补全未观测视角；冻结 backbone，3 视角 beat 16 视角（§13.6） |

---

## 6. 对 E6-2 的算法改进建议（2026-12-23 核实版）

### 6.0 问题：E6-2 的算法改进只有 Chamfer 一项

E6-2 v3 的「一页看懂」表（**E6-2 §0**，2026-12-23 补，提交 `0f10589`）列出的改动是：
**怎么训**（分两段）、**用什么数据**（多源含产品域深度）、**在哪跑**（蓝区 H100）+ Chamfer 匹配可选。
**算法侧只有 Chamfer**。§0 的「模型 / loss」行已同步加入 V1 候选。

原因是 E6-1 的失败被归因为数据问题（§7 原因 A 域偏移 + 原因 B 自一致 PSNR 对深度失明），
所以改进都投在数据上。但 E6-2 §1.5 自己写下的一句话暴露了算法侧的真问题：

> 「深度不是独立分支，而是同一 token 过线性层展开的 64 个输出之一，**冻结解码器的 depth 列也挡不住**
> （backbone 一变 token 就变）」

这句话描述的正是**深度梯度与外观梯度在共享 backbone 上争抢**——业界对这个问题有一条成熟路线，
而 E6-2 初版**全文档未讨论**（`梯度路径` 0 处、`detach` 0 处、`梯度隔离` 0 处、`只更新` 0 处）。
**V1 已在 2026-12-23 写入 E6-2 §1.6 判据表（§8.2 第 9 条已作废，原文评审时 E6-2 尚无 §0）。**

### 6.1 业界机制：FMGS-Avatar 的 selective gradient stopping

**出处**：arXiv 2509.14739v1（2025-09-18，Journal: Pattern Recognition；杭州电子科技大学 / 深圳职业技术大学 /
武汉大学；Jinlong Fan 等 5 人）。**本节所有数字已回 arXiv HTML v1 全文核对。**

**机制原文（§4.5 Coordinated Training Strategy，逐字）**：

> "Multi-field distillation faces conflicting optimization requirements where **Depth estimation is primarily
> sensitive to Gaussian positions, surface normals depend critically on Gaussian orientations, and semantic
> information requires cluster consistency**. To resolve these competing objectives targeting the same Gaussian
> parameters, we implement **selective gradient stopping**: (1) **depth losses block gradients to Gaussian
> rotation parameters**, focusing optimization on positional updates; (2) **normal losses block gradients to
> Gaussian position parameters**, concentrating on orientation refinement; and (3) semantic losses block
> gradients to both position and rotation parameters."

**措辞订正**：论文正文的机制名是 **selective gradient stopping**（摘要与 §1 用 "selective gradient
isolation"，§4.5 与 §1 的第二处用 "gradient stopping"，§5.3 用 "selective gradient blocking"）。
三种说法指同一机制。库内笔记 `3D-20250918-FMGS-Avatar.html` 记的是「选择性梯度隔离」，
与摘要一致，但**实施层的准确说法是 gradient stopping**。

**⚠️ 关键发现：梯度隔离本身没有量化消融。**

论文 §5.3 的 Table 3 消融的是**四个损失项的有无**（Subject 377, ZJU-MoCap），不是梯度隔离的有无：

| ℒ_d | ℒ_sn | ℒ_n | ℒ_s | PSNR↑ | SSIM↑ | LPIPS↓ |
|---|---|---|---|---|---|---|
| · | · | · | · | 29.98 | 0.938 | 29.53 |
| ✓ | · | · | · | 30.31 | 0.958 | 28.23 |
| ✓ | ✓ | · | · | 30.73 | 0.963 | 28.01 |
| ✓ | ✓ | ✓ | · | 31.09 | 0.975 | 27.42 |
| ✓ | ✓ | ✓ | ✓ | **31.22** | **0.978** | **26.53** |

论文对各行的解读（§5.3 原文）：基线 29.98 dB；加深度监督 **+0.33 dB**；加自一致法线 **+0.42 dB**；
加法线监督 **+0.36 dB**；加语义监督达到 31.22 dB。

**梯度隔离的效果只在 Fig.5 定性展示**，论文原文（§5.3）：

> "Fig. 5 demonstrates the critical importance of our proposed Coordinated Training Strategy. **Without
> selective gradient blocking**, multi-modal losses compete for the same Gaussian parameters, leading to
> notable artifacts in both semantic and normal fields, evident as **black holes in semantic maps and
> incorrect normals at the head and legs**."

Fig.5 是单张对比图（`2509.14739v1/cts.png`），caption 仅 "Effectiveness of Coordinated Training Strategy"，
**无数字**。

> **结论**：FMGS-Avatar 提供了**机制与定性证据**，但**没有「开/关梯度隔离」的 PSNR 对比**。
> 因此「梯度隔离能带来多少 dB」这一问题**无原文答案**，不能拿它当立项的量化依据。
> Table 3 里深度监督的 +0.33 dB 是「有无深度损失」的增益，与 E6 的深度监督收益同类，不构成隔离机制的证据。

### 6.2 2Xplat 的架构事实（2026-12-23 源码核实，修正一处旧结论）

E6-2 §1.5 曾写「InfiniSplat v2 冻结几何分支 ❌ 结构上不可行，原因是 **2Xplat 没有独立的几何分支**」。
**源码核实：该理由不准确**——2Xplat 确实有两个专家类，但分工与 InfiniSplat 不同：

| | InfiniSplat v2 | 2Xplat（`C:/code/2Xplat/src/model/model.py`） |
|---|---|---|
| 几何分支 | 输出**深度 + 相机**，深度决定高斯位置 | `class GeometryExpert`（L104）——docstring 原文「**Predicts camera poses and intrinsics for all views using DA3**」，只管相机位姿与内参（`pose_regressor: DepthAnything3`，L111） |
| 外观分支 | 只学 opacity / scale / rotation / color | `class AppearanceExpert`（L319）——**独占 stage1/2/3 + `gaussian_decoder`，含 depth 列**（L363-375 持非拥有引用） |

**结论方向对、理由错**：2Xplat 有几何分支，但**几何分支不管深度**——深度在 AppearanceExpert 内，
与外观共享全部 backbone。**冻结 `GeometryExpert` 对深度零作用**。

**decoder 结构（`model.py:793-796`）**：

```python
self.gaussian_decoder = nn.Sequential(
    nn.LayerNorm(self.dim3, bias=False),
    nn.Linear(self.dim3, decoder_out_dim, bias=False),
)
```

**精确维度**（`exp448_p8_gpp64_2xplat.yaml`：`sh_degree=1` / `opacity_degree=0` / `gpp=64` / `dim3=1024`）：

```
color_dim   = 3 × (sh_degree + 1)²     = 3 × 4 = 12
opacity_dim = 1 × (opacity_degree + 1)² = 1
每高斯维度   = 1(depth) + 2(image_offset) + 12(feature) + 3(scale) + 4(rot) + 1(opacity) = 23
decoder_out_dim = 64 × 23 = 1472      → Linear(1024, 1472)，权重矩阵 1472 × 1024
```

`torch.split(gaussians, [1, 2, 12, 3, 4, 1], dim=-1)`（L518-520）后 depth 是每高斯的第 0 列
→ 1472 行权重中 **depth 相关只有 64 行**（每高斯 1 行），其余 1408 行服务 offset/feature/scale/rot/opacity。

**depth → 位置的链路**（L557 / L560）：

```python
dist = depth.sigmoid() * self.max_dist        # max_dist = 500.0
xyz  = dist * rayd_gs + rayo_gs                # rayd_gs 单位向量
```

所以深度 loss 的梯度**物理上只流向 depth logits → dist → xyz → 渲染**，不直接碰 scale/rotation/opacity。
E6 §3.1b 已论证这一层，但诚实补了一句：「但 dist 决定 xyz、xyz 决定渲染，深度 loss 仍与 RGB loss
**耦合**，不是「正交」」——**耦合发生在共享 backbone**：`LayerNorm(dim3)` 与 stage1/2/3 是共享的，
深度梯度改 token 就改了全部 1472 维输出。这就是 E6-2 §1.5 说的「backbone 一变 token 就变」。

### 6.3 「不改模型」是软约束：放宽后各方向的真实可行性

峰哥 2026-12-23 明确：**「不改模型其实是软约束：不轻易改模型。如果确认改动有效，也是可以改的，
主要看有哪些改动有效」**。E6-2 §1 标题的「不改模型与 loss」实际只出现 1 次，约束比执行松得多。

按此口径重新核实各方向（**注意：以下判断与「不改模型」无关，只看机制是否成立**）：

| 方向 | 机制是否成立 | 实现成本 | 结论 |
|---|---|---|---|
| **V1 · RGB 侧 detach 位置通路** | ✅ 成立 | **需改 12d**（见下） | **【最高】值得冒烟** |
| **V3 · B 段冻结 backbone 只训 decoder** | ✅ 成立 | `TwoExpertModel` 里对 stage1/2/3 + tokenizer 设 `requires_grad=False` | **【高】A/B 分段配合** |
| **V2 · 深度侧只更新 depth 列** | ⚠️ **只能部分隔离** | 需改架构 + 权重迁移 | 记为「需架构改动」，非永久否决 |
| 深度权重 warmup | ✅ 成立 | 12d 内 `depth_w * min(1, step/N)` | **【中】可选试探** |
| InfiniSplat 式冻结 GeometryExpert | ❌ **不成立** | — | 2Xplat 的 GeometryExpert 只管相机（§6.2） |

#### V1 · RGB 侧 detach 位置通路（最高优先级）

**机制**：渲染用的 xyz 由 `dist.detach()` 算，RGB loss 无法改 depth logits；深度 loss 走原路径仍监督 dist。
直接切断 E3 几何坍缩的机制路径——E6 §7 原因 B 描述的正是「RGB-only 可用相机前的半透明高斯当滤镜
复现视角相关效果拿高分」，而 `xyz = dist * rayd_gs + rayo_gs`（L560）是唯一的位置来源。

**⚠️ 关键实现约束（2026-12-23 核实，V1 落地的真正门槛）**：

E6 的 12d **不是从 depth logits 取 dist，而是从 `gaussians.xyz` 反推**：

```python
# 12d_register_depth_supervision_model.py:161
dist_map = recover_dist_map(gaussians.xyz, cameras.pred_i_c2w, h, w)
# L54-64：dist = ‖xyz − 光心‖，依据 xyz = ray_o + dist·ray_d
```

**因此 V1 若只把 `gaussians.xyz` 换成 detach 版，深度 loss 会失去梯度**（`recover_dist_map` 拿到的
xyz 已 detach，对 depth logits 无依赖）。**V1 必须同时改 12d**，让深度 loss 走**未 detach 的 dist**：

| 改动点 | 现状 | V1 需要 |
|---|---|---|
| 渲染用 xyz | `dist * rayd_gs + rayo_gs` | `dist.detach() * rayd_gs + rayo_gs` |
| 深度 loss 的 dist 来源 | `recover_dist_map(gaussians.xyz, ...)` | **需改为直接取未 detach 的 dist**（要 12d 从 `predict_gaussians` 拿到 dist，或在 loss 处重算 `‖xyz_nodetach − 光心‖`） |
| 梯度范数探针 | `torch.autograd.grad(loss, gaussians.xyz)`（L192） | 探针节点要跟着改成未 detach 的分支 |

> **这条约束是 V1 的真实成本**——不是「单点 detach 几行」，而是**渲染路径与监督路径要分成两条 xyz**。
> 12d 现有注释已记录过一次同类踩坑（L180-182：「原先对 dist_map 测 l2 梯度，但 dist_map 是 xyz 的
> 下游（反推量），渲染路径不经过它 → l2 对 dist_map 无依赖 → 恒为 0」），**V1 是同一类问题的另一面**。

**风险（必须写进冒烟判据）**：

1. **PSNR 可能掉得更狠**：E3 的 RGB 是在坍缩几何上训出来的，若 RGB 完全不能改位置，外观适应只能靠
   scale/rotation/opacity/color。
2. **⚠️ 更根本的一条（§8.1 第 5 条，2026-12-23 补）**：**RGB 侧对 xyz detach 后，无深度样本
   （DL3DV 在 E6-2 A 段 30% / B 段 60%）对几何的梯度归零** —— 多视角 RGB 一致性这个**免费几何教师**
   被整体关掉。E6 §7.1 ③ 原文：「**多视角 RGB 一致性本身就是几何教师**：视差大、纹理强处几何错了
   颜色就对不上，它就逼模型学对；白墙、低视差、半透明 floater 处几何错了颜色也能对，它就不管
   ——E3 在这些盲区留下 depth_collapse 与 floater」。
   **V1 关掉的正是「视差大、纹理强处」这个 RGB 几何教师**，DL3DV 场景的几何只能靠从深度源跨域迁移。

**因此 V1 的冒烟判据必须包含**：① 91 号 DL3DV 跨视角一致性不劣于 `pixel_l1`；
② 23 号 self PSNR 不劣于 `pixel_l1` 同期 0.3 dB 以上。**已写入 E6-2 §1.6 判据表（V1 专用行）。**

#### V3 · B 段冻结 backbone 只训 decoder（E6-2 §1.5 已有候选，理由需订正）

E6-2 §1.5 L202 已把它列为「⚠️ 结构上可行、未验证」，理由是「token 固定则深度不再被 RGB loss 牵动」。
核实后的实现：`AppearanceExpert` 的 13 个组件（image_tokenizer / stage1-3 / merge_block1-2 /
resize_block1-2 / attention2-3 / dpt_head / gaussian_decoder / register_token_init）全部由
`TwoExpertModel._build_appearance_modules` 构建并注册（L781-799），`AppearanceExpert` 只持非拥有引用
（L359-361 注释）。**冻结 = 对 stage1/2/3 + image_tokenizer 设 `requires_grad=False`，只留
`gaussian_decoder`（单层 Linear）可训。**

**⚠️ V1 与 V3 的关系（§8.1 第 4 条修正，原文「V1 是 V3 的超集」是错的）**：

- **V3 下深度仍可学**：`gaussian_decoder` 保留可训，**解码器的 64 个 depth 行仍受深度 loss 训练**
  （成为 token 的固定线性函数 —— token 固定，但 Linear 权重可训）。
- 所以 **V1 与 V3 的区别是「token 可不可训」，不是「深度可不可学」**。
- V1 = token 可训，但 RGB 不能改位置；V3 = token 冻结，depth 只能通过 Linear 的 64 行学。
- **B 段的 40% 深度样本在 V3 下仍有作用**（原判断「V3 = 深度也不能学」是错的）。

**所以两者不是分段配合，而是两条不同强度的路径**：V1 保留 token 可训（外观适应能力强），
V3 只训一个线性层（几何更稳但外观适应容量小）。E6-2 §1.6 L258 已按此改写：
「V1 与 V3 的区别是 token 可不可训，不是深度可不可学；若 V1 冒烟通过，B 段可考虑『V1 + 锚』或 V3」。

**风险**：E6-2 §1.5 L202 已提出——「外观适应只剩一个线性层的容量，能否吸收 Hypersim→DL3DV 的外观域差
未知」。⚠️ **【推测】** 这一点未验证。

#### V2 · 深度侧只更新 depth 列 —— 放宽后仍不成立

`gaussian_decoder` 是**单层** `Sequential(LayerNorm(dim3, bias=False), Linear(dim3, 1472, bias=False))`：

- 深度梯度回传**只经过 Linear 权重矩阵的 depth 对应 64 行**（每高斯 1 行）→ **不碰其余 1408 行**（这一层天然隔离）
- **但 `LayerNorm(dim3)` 与 stage1/2/3 是共享的** → 深度梯度仍会改 token，改 token 就改了全部 1472 维输出

**所以 V2 在当前架构下无法真正隔离。** 要真隔离需改架构（depth 用独立小 MLP，不共享 token），
且 `model.py:1168-1236` 已有 `gaussian_decoder.1.weight` 的迁移逻辑可参照——**不是几行能做完的**，
但也不是永久否决：若 V1 有效（说明梯度路径确实是瓶颈），V2 就值得立项。

### 6.4 为什么 V1 比 Chamfer 更值得优先

| 维度 | Chamfer（E6-2 现方案唯一算法改进） | V1（本文建议） |
|---|---|---|
| 解决什么 | 边缘语义错配 → 可去掉腐蚀 | **深度与外观在共享 backbone 上争抢** |
| 对应 E6 证据 | E6 §11.2 细长物体消失——但 E6-2 附录 A.2 第 3 条已承认「**收益有限**」（E6-mix2 单侧 1 px 后细长物体已保留） | E6-2 §1.5「backbone 一变 token 就变」+ §1.5「B 段会把几何训回去」 |
| 成本 | 邻域窗口 + 全局候选，实现复杂度中等 | 12d 内**两条 xyz 分离**（渲染 detach / 监督不 detach）+ 探针节点跟着改 |
| 与闸门 2 的关系 | 无关 | **直接相关**——闸门 2 监控的「B 段几何回塌」机制正是 RGB loss 拉回几何。V1 是**切断路径**，现方案是**强度对抗**（锚 40% × w=1000） |
| 业界证据强度 | PM-Loss Table 3（5/6 项改善，但 Acc Median 变差） | FMGS-Avatar **仅 Fig.5 定性**，无量化消融（§6.1） |
| **V1 的额外代价** | — | ⚠️ **关掉 RGB 几何教师**（§6.3 风险 2）：无深度样本的几何梯度归零 |

**核心判断**：E6-2 现在的做法是「**用深度锚拉住几何**」（持续消耗），V1 是「**让 RGB loss 不再推几何**」
（一次性切断）。§1.5 已承认前者的机制风险需要闸门 2 持续监控。**但 V1 的业界证据弱于 Chamfer**——
只有定性图，且 V1 自身有两条真实风险：**PSNR 可能掉更狠** + **关掉 RGB 几何教师**（后者更根本）。

### 6.5 深度权重 warmup（可选试探）

E6-2 §1.6 已有一个**局部的课程化**：「A 段前 2K 步用 pixel L1 把高斯拉到表面附近，再切 Chamfer」
（`depth_chamfer_switch_step: 2000`），理由是「邻域匹配隐含『暖启后高斯离正确位置只有几个像素』，
而 A 段起点 E3 C80K 是 depth_collapse 状态」。

**可推广到权重本身**：E3 C80K 是坍缩几何，此时深度梯度与 RGB 梯度方向冲突最大（RGB 想让高斯留在坍缩
位置，深度想把它拉到表面）。深度权重从 0 渐进升到 1000（如前 2K 步线性 warmup），让模型先接受
「几何要变」这件事。

- 这与 lr warmup（已用 2000 步）是**同构但不同对象**：lr warmup 缩放两侧，深度 warmup 只缩放深度侧
- **它是 §1.8 表 D「lr 不是相对旋钮」的正面利用**：深度权重才是相对旋钮，给它加 warmup 合理
- 成本：12d 内 `depth_w * min(1, step/2000)`，几行
- ⚠️ **【推测】** E6-pure 从 E3 C80K 暖启时没做深度 warmup 却仍达 −33%，说明 **warmup 不是必要条件**——
  它是「可能减少训练初期冲突」的便宜试探，不是缺口

### 6.6 建议（按优先级）

| 优先级 | 建议 | 成本 | 依据 |
|---|---|---|---|
| **【高】** | **在 E6-2 §1.5 的业界表补一行「FMGS-Avatar selective gradient stopping」**，明确标注「**仅有 Fig.5 定性证据，无量化消融**」；同时**订正该表 L201 的否决理由**（「2Xplat 无独立几何分支」→「GeometryExpert 只管相机位姿（model.py:104-106），深度在 AppearanceExpert 内共享 backbone，冻结 GeometryExpert 对深度零作用」） | 文档 1 行 | FMGS-Avatar §4.5 原文；2Xplat 源码核实 |
| **【高】** | **V1 进 §1.6 的 5K 冒烟**（与 Chamfer 并列，四项判据复用），**必须加两条判据**：① 91 号 DL3DV 跨视角一致性不劣于 `pixel_l1`（V1 关掉了无深度样本的几何梯度）；② 23 号 self PSNR 不劣于 `pixel_l1` 同期 0.3 dB。实现要点是**渲染与监督两条 xyz 分离**（§6.3） | 5K × 1 + 12d 改动 | §6.3 的实现约束 + 两条风险；E6 §7.1 ③ |
| **【中】** | **V3（B 段冻结 backbone）作为 V1 的备选路径**：区别是「**token 可不可训**」而非「深度可不可学」（V3 下 64 个 depth 行仍受深度 loss 训练）。V1 冒烟通过后，B 段在「V1 + 锚」与 V3 之间选 | 5K × 1 | E6-2 §1.5 L202 已列候选；§6.3（§8.1 第 4 条已修正超集说法） |
| **【中】** | 深度权重 warmup 作为**可选试探**，与 `depth_chamfer_switch_step` 同构 | 12d 几行 | §1.6 已有「前 2K 步用 pixel L1」的成功先例 |
| **【低】** | V2 记为「**单层 Linear 下只能隔离同层输出列（depth 的 64 行 vs 其余 1408 行），不能隔离共享 LayerNorm + stage1/2/3**；真隔离需独立 depth 头 + 权重迁移（可参照 `model.py:1168-1236`）」 | 文档 | model.py:793-796 + 配置核实 |

### 6.7 本节的不确定与待核实

- ⚠️ **【已核实为无量化数据】** FMGS-Avatar 的梯度隔离**没有开关对比的 PSNR**（Table 3 只消融损失项有无）。
  「梯度隔离能带来多少 dB」无原文答案——这是 V1 立项的最大不确定性。
- ⚠️ **【推测】** V1 会削弱 RGB 表达能力，PSNR 可能掉得比 E6-1 更狠（E3 的 RGB 是在坍缩几何上训出来的）。
  **必须冒烟验证，不能只看几何指标。**
- ⚠️ **【已核实为更根本的风险，§8.1 第 5 条】** V1 关掉 RGB 侧对 xyz 的梯度后，**无深度样本
  （DL3DV 在 A 段 30% / B 段 60%）对几何的梯度归零** —— E6 §7.1 ③ 称为「免费几何教师」的多视角 RGB
  一致性被整体关掉。**E6-2 §1.6 已加 91 号一致性判据。**
- ⚠️ **【已核实为部分隔离】** V2 在 2Xplat 单层 Linear 结构下只能隔离同层输出列
  （`LayerNorm(dim3)` + stage1/2/3 共享），无法真正隔离。
- ⚠️ **【已核实为实现门槛】** V1 不是「单点 detach」：12d 的 `recover_dist_map` 从 `gaussians.xyz`
  反推 dist（`12d_register_depth_supervision_model.py:161`），只 detach 渲染路径会让深度 loss 失去梯度。
  **必须让渲染与监督走两条 xyz。**
- ⚠️ **【已核实为超集说法错误，§8.1 第 4 条】** V3 下深度**仍可学**（`gaussian_decoder` 可训，
  64 个 depth 行仍受深度 loss 训练）；V1 与 V3 的区别是 token 可不可训。
- ⚠️ **【待核实】** FMGS-Avatar 是单目人体 avatar（Mesh-Guided 2DGS + SMPL + Sapiens），
  与 E6 的前馈多视角 3DGS 设定差异大；梯度停止机制虽与 backbone 无关，但**收益量级不可迁移**。
- ⚠️ **【推测】** V3（B 段冻结 backbone）后 `gaussian_decoder` 单层 Linear 能否吸收
  Hypersim→DL3DV 的外观域差**未知**（E6-2 §1.5 L202 已提出此疑问）。

---

## 7. 不确定与待核实

- ⚠️ **【待核实】** ParticleSplat 的「多视图去掉深度监督 28.38」—— 原文表述是「多视图下影响很小」，
  但 28.77→28.38 的基线是 2×RGB-D 设置，本笔记按库内调研记录引用，未回原文表 8 逐格核对。
- ⚠️ **【待核实】** AnySplat「去蒸馏损失 → 7.28」中深度蒸馏与位姿正则的**各自份额**未知，
  不能单独归因给深度监督。
- ⚠️ **【待核实】** DET-GS 的 γ/η/β/φ 四个超参在**前馈设定**下是否仍适用 —— DET-GS 是
  逐场景优化 30k iter，前馈训练的 loss 平衡条件不同。
- ⚠️ **【待核实】** E6 的步速未在文档中给出精确值，深度监督降频（每 5 iter）的实际收益
  需冒烟实测。

---

## 8. 评审修正（2026-12-23，codex 核对；原文未改，以本节为准）

核对依据：E6 主文档 §11.3（四篇已回原文核对）、E6-2 v3 后续决策、`C:/code/2Xplat/src/model/model.py` 与
`finesplat/12d_register_depth_supervision_model.py` 源码。源 HTML 不在本机的论文（ParticleSplat、AnySplat、Gesplat、
Stipple、SHARP、EVA-Gaussian、FMGS-Avatar）其具体数字**未核实、不判错**。

### 8.1 影响决策的错误

| # | 原文位置 | 原文说法 | 修正 |
|---|---|---|---|
| 1 | §0 判断 1、§2.2 | E6-pure 的 DL3DV −2.60 dB「印证了多视角下深度监督的渲染收益可能为负」 | **误归因**。−2.60 主要来自纯 Hypersim 续训的域偏移（E6-1 §7 原因 A，证据最强）；混合 50% 只掉 1.01 且随占比线性。E6-pure 不能作为「多视角下深度监督为负」的证据；§4.4 自己也把域偏移列为首因 |
| 2 | §4.2 第 3 条 | DET-GS patch 双尺度「不丢全局尺度，比 Long-LRM 的 MAD 更适合 E6」 | **错**。patch 项减 patch 均值、全图项除以逐视角 σ_I，只剩「patch 相对全图」的相对尺度，米制信息已丢；且与 §4.3 否决 scale-invariant 自相矛盾。E6-2 §1.7 已否决 |
| 3 | §4.4 | Gesplat λ 扫描掉 2.36 dB「与 E6 的 −2.60 同量级，值得追」，建议 1000/300/100 三点扫描 | **不成立**。前者是逐场景优化下渲染深度权重过大导致过平滑，后者是域偏移，机制无关。E6-2 §1.8 表 B 已决定不跑 |
| 4 | §6.3 V3 | 「V3 = 深度也不能学（backbone 冻住）」；「V1 是 V3 的超集」 | **自相矛盾**。V3 保留 `gaussian_decoder` 可训，解码器的 64 个 depth 行仍受深度 loss 训练（成为 token 的线性函数）；B 段 40% 深度样本在 V3 下仍有作用。V1 与 V3 的区别是 token 可不可训，不是深度可不可学 |
| 5 | §6.3 V1 | 风险只列「PSNR 可能掉更狠」 | **遗漏更根本的一条**：RGB 侧对 xyz detach 后，无深度样本（DL3DV 在 E6-2 A 段 30% / B 段 60%）对几何的梯度归零，多视角 RGB 一致性这个几何教师（E6 §7.1 ③）被整体关掉。冒烟判据须加「91 号 DL3DV 跨视角一致性不劣于 pixel L1」。已写入 E6-2 §1.6 |

### 8.2 过期或引用错误

| # | 位置 | 问题 | 修正 |
|---|---|---|---|
| 6 | §1.2 D | 引用 `ABLATION_448_P8_GPP64_DEPTH_SUPERVISION_3_CHAMFER.md` | 该文件已删除，内容并入 E6-2 §1.6 + 附录 A |
| 7 | §4.2 第 1 条 | 「深度监督降频 纯收益【高】」 | E6-2 §1.7 表 B 已否决：A 段深度曝光与 E6-pure 收敛点相当，再降频是反向操作 |
| 8 | §4.2 第 2 条 | 「扩到 UE 人像 / DL3DV 无 GT 域时置信度筛选是必备组件」 | UE 深度已是 24-bit 米制（E6-2 §2）；且无 GT 域没有可筛的置信度，该机制适用于伪深度 |
| 9 | §6.0 | 「E6-2 v3 的『一页看懂』表（§0）」 | 评审时 E6-2 尚无 §0；随后已补（提交 `0f10589`），本条作废。§0 的「模型 / loss」行已同步加入 V1 候选 |
| 10 | §2.1 vs §2.2 | FineSplat DL3DV 24v 写 27.325 与 27.233 | 内部不一致；+2.88 对应 27.233。以原文为准【待核实】 |
| 11 | §1.1 vs §1.2 / §3 | Lyra 一处归入 scale-invariant，一处写 median 中心化 | 内部不一致，【待核实】 |
| 12 | §3 | Gesplat 深度标「米制」 | 深度来自光流 + 对极三角化，是否米制【待核实】；且为逐场景优化，λ 不可迁移 |

### 8.3 采纳的订正（§6.2）

§6.2 对 2Xplat 的源码核实**正确**：`GeometryExpert`（model.py:104-111）只预测相机位姿与内参，深度在
`AppearanceExpert` 内与外观共享 backbone。E6-2 §1.5 原写「2Xplat 无独立几何分支」不准确，已改为
「几何分支不管深度」；V2「Linear 层 64 行天然隔离、LayerNorm 与 stage 共享无法隔离」的分析也采纳。
补充：KC 配置下位姿已知，`pose_regressor` 本就不用。

### 8.4 措辞过强（不改结论）

- §0「业界消融数据高度一致地指向同一规律」：主要靠 ParticleSplat 一篇加推断；单视图 RGB-D 去掉深度等于几何完全
  欠定，与「视角数」是同一件事的两面。保留为假设即可。
- §0「λ 差异的根源是分母口径而非方法本身」：还有监督量、loss 形式、参数化三层（E6-2 §1.7 表 A）。
- §1.2 C 的式 7 漏了平方；§1.2 A 的 Long-LRM「原文」是译文。
- §4.3「200 万高斯下更严重」是推断。

---

> 📌 **2026-12-25 增补**：§1–§8 只覆盖「怎么监督深度」这一支（路线 A–G）。
> 这一轮补了 **§9（路线 H–N：几何基座 / 深度梯度 / 法线与畸变 / 强制混合 / 置信度 / 参数化 / 迭代精炼）**、
> **§10（2Xplat 源码级现状：无 cost volume、渲染只拿 RGB、现有几何约束只有两项、70 vs 02 号门禁不一致）**、
> **§11（量化对照：r0 高斯数 0.735×、sigmoid 工作点导致源间梯度差 3.3×、腐蚀在 stride 2 下命中率约半）**、
> **§12（建议：erode 1→2、候选 A/B 二选一、六条明确否掉的方向）**。
> 读 §1–§8 时请注意：**§9.1 的「靶子表」是新的组织框架**，§1 的 A–G 只是其中「靶子 ①」的七种做法。

---

## 9. 路线全景补全（2026-12-25 深化）：从「深度监督」到「几何约束」

前八节把「深度监督」当成一个单独开关来讨论（路线 A–G）。这一轮把视野放宽到**业界所有给前馈
高斯重建注入几何信息的机制**，补 7 条原文里没有的路线（H–N），并把每条路线逐条拆到
「机制 → 公式 → 成立条件 → 2Xplat 能不能用 → 成本与风险」。

### 9.1 为什么要换这张图

E6-1 的实测结果本身就是一张「路线图缺失」的证据：

- 深度监督把几何指标改好了（Hypersim target 深度 MAE −33%、DL3DV 跨视角一致性 −32%、
  floater 33%→23%），但**渲染 PSNR 只 +0.09 dB**（§2.2 规律二）。
- 也就是说：**「深度对了」不等于「渲染对了」**。业界 2026 年的一批工作（SurfSplat、2DGS、
  FMGS-Avatar）恰好都在处理这个「对不上」：它们认为几何退化不只是深度值错，还有
  **表面不连续、高斯各向异性退化成球、半透明堆叠**——这些是深度 L1 管不到的维度。

所以问题不是「深度监督该不该用」，而是「**几何约束的靶子有几个**」。逐条列出来：

| 靶子 | 谁在管 | E6 有没有 |
|---|---|---|
| ① 逐高斯深度值（dist） | A/B/C/D/F 类、E6 的 `depth_supervision` | ✅ 有（w=1000） |
| ② 深度在图像上的连续性 / 梯度 | I 类（DepthSplat 的 ∂x,∂y 项） | ❌ 无 |
| ③ 表面法线自洽（深度法线 ↔ 高斯朝向） | J 类（2DGS、FMGS） | ❌ 无 |
| ④ 沿射线的高斯堆叠/畸变（floater、半透明滤镜） | J 类（2DGS distortion）、K 类（SurfSplat 强制混合） | ❌ 无（只有 0.001 的 opacity 正则） |
| ⑤ 跨视角一致性（几何教师） | E6 §7.1 ③ 称为「免费几何教师」 | ⚠️ 只在 RGB loss 里隐式存在；V1 会把它关掉 |
| ⑥ 深度的置信度 / 源间权重 | L 类（AnySplat 30%、DA3 confidence） | ❌ 无（全源同一个 w=1000） |
| ⑦ 参数化本身（logit / 逆深度 / 距离） | M 类 | ✅ 用 sigmoid·max_dist（见 §12） |

### 9.2 新增路线 H–N 一览

| 路线 | 核心机制 | 代表 | 监督源 | 对 2Xplat 可移植性 |
|---|---|---|---|---|
| **H. 几何基座 + 深度解码** | 单目先验特征 + 多视角 cost volume → 2D U-Net 回归深度 → 反投影成高斯中心 | DepthSplat、SurfSplat | 真值深度（有监督阶段）/ 纯渲染（无监督预训练） | ❌ **结构不可移植**（2Xplat 无 cost volume、无单目先验，§11） |
| **I. 深度梯度 / 边缘平滑** | 在逆深度上加 ‖∂x D‖+‖∂y D‖，抑制噪声但保边 | DepthSplat（α=β=20） | 深度图自身 | ✅ 纯 loss，可加在 dist_map 上 |
| **J. 法线 + 深度畸变正则** | 高斯朝向定义的法线 ↔ 深度反推法线一致；沿射线权重分布的二阶矩惩罚 | 2DGS、FMGS-Avatar | 渲染量（无需 GT 深度） | ⚠️ **半可移植**：2Xplat 的 gsplat 调用是 `render_mode="RGB"`，拿不到 normal/distortion 图（§10.3） |
| **K. 不透明度 / 覆盖约束** | 给 opacity 设上界 τ<1 强制所有高斯参与混合，渲染后按 alpha 归一化补偿 | SurfSplat（τ_opa=0.6） | 无 | ✅ 纯参数化改动（2Xplat 有 `opacity_bias`，但无上界） |
| **L. 置信度 / 不确定性加权** | 只取高置信像素（top 30%），或按预测方差降权 | AnySplat、DA3 | 伪深度的置信度 | ⚠️ 合成 GT 无置信度可筛；**但「源间权重」可借用**（§12） |
| **M. 参数化：逆深度 / 视差** | 监督 1/D 而非 D，误差在近处放大、远处压缩 | Stipple（逆深度 L1）、DepthSplat（逆深度） | — | ⚠️ 2Xplat 的 dist 是 sigmoid·500，换参数化要改 model.py |
| **N. 渲染误差迭代精炼** | 用渲染残差作反馈，无梯度循环更新高斯（GRU 式） | ReSplat、SplatFormer | 渲染误差 | ❌ 需新模块（循环网络 + 隐藏状态） |

> 标注规则：本节数字凡带出处者为检索到的原文/笔记数字；凡由本机源码或算术推出的标「本机核算」。


### 9.3 路线 H 详解：DepthSplat 的「双分支 + cost volume」

**机制**（DepthSplat，CVPR 2025，arXiv 2410.13862）：

1. 多视角分支：ResNet 提特征 → 跨视角 Swin 交叉注意力 → plane-sweep 构 cost volume；
   多视角时每个参考视角只与**最近的两个相机邻居**匹配（控制开销）。
2. 单目分支：Depth Anything V2 的 **ViT 特征**（不是深度预测值）双线性插值到同一分辨率。
3. 两分支特征**在通道维直接拼接** → 2D U-Net → softmax 加权深度候选 → 深度。
4. 深度反投影为高斯中心，另设一个轻量头预测其余高斯参数；渲染用 MSE + 0.05·LPIPS。

**原文数字**（来自论文与笔记，两处独立来源一致）：

| 配置 | TartanAir AbsRel↓ | RE10K PSNR↑ |
|---|---|---|
| 完整模型（ViT-S, 1-scale） | 8.46 | 26.84 |
| 去掉单目特征 | 12.25 | 26.04 |
| 去掉 cost volume | 11.34 | **23.24** |
| ViT-L, 2-scale | 5.57 | 27.47 |

**关键结论**：去掉单目特征深度掉得更多（+3.79 AbsRel），去掉 cost volume 渲染掉得更多（−3.60 dB）。
两者互补 —— 这是「几何基座 + 匹配」路线最核心的论据。

**深度监督的形态**：有真值深度时 `L_depth = α|D_pred − D_gt| + β(|∂x D| + |∂y D|)`，**α=β=20，在逆深度空间**。
无监督预训练阶段（只有光度监督）也能提升深度（KITTI AbsRel 11.56 → 10.68）—— 即「3DGS 渲染可以当
深度模型的无监督预训练目标」，但最终深度结果仍需真值微调。

**对 E6 的判断**：**结构不可移植**。本机核实 2Xplat 的 AppearanceExpert 输入是 12 通道 raymap
（`[ray_o, ray_d, ray_o×ray_d, image]`，`model.py:926-941`），用 `Linear(12·patch² → dim)` 的
patch tokenizer，**没有 cost volume、没有单目深度特征分支**（§10.1）。要加等于换 backbone，
与 E6 的「最小改动」冲突。**但它给的启示可借**：DepthSplat 的 `∂x,∂y` 项（路线 I）是纯 loss，
不需要改结构 —— 见 §9.4。

### 9.4 路线 I 详解：深度梯度正则（DepthSplat 的 β 项）

**公式**（逆深度空间）：`L = α|D_pred − D_gt| + β(|∂x D| + |∂y D|)`，原文 α=β=20。

注意两点：

1. **它作用在「预测深度」上**，不是 GT 上 —— 即惩罚预测深度图的局部起伏，而不是比较 GT 的梯度。
   这与 E6 的 `depth_supervision`（逐像素 L1）**不冲突，可叠加**。
2. 在**逆深度**空间算梯度：近处（1/D 变化快）权重自然大，远处被压缩 —— 这是深度误差的物理分布。

**对 E6 的可用性**：✅ 纯 loss，几行。`dist_map` 已有（`12d:206`），直接 `(dist[:,:,1:]-dist[:,:,:-1]).abs()`
即可。但：

- ⚠️ **E6 的 dist 已在 sigmoid·500 空间**，不是逆深度；梯度量级与 DepthSplat 的 20 不可比（§3 的四层差异）。
- ⚠️ 它与「深度监督本身」是同一族（都是把 dist 往某个方向拉），**单变量纪律下应记入开放项**，
  不能和 E6-2 的主臂混着跑。
- ⚠️ **风险**：E6 的目标是「把几何修对」，而梯度正则的作用是「让深度图更平滑」。E6 §7 记录的
  floater / depth_collapse 是**局部错误**，平滑项可能把错误区域一起抹平（对细长物体不利）。

### 9.5 路线 J 详解：法线一致性 + 深度畸变（2DGS / FMGS-Avatar）

这是 E6 完全没碰的一支，而且**不需要 GT 深度**（只需要渲染量）。

**2DGS（arXiv 2403.17888，SIGGRAPH 2024）** 的两个正则（原文 Eq.16）：

```
L = L_color + α·L_distortion + β·L_normal
L_normal      : 1 − cos(n_gaussian, N_depth)        # 高斯朝向法线 vs 深度图反推法线
L_distortion  : Σ ω_i·ω_j·(z_i − z_j)²              # 沿射线权重分布的二阶矩（抑制半透明堆叠）
权重（论文/代码）：α = 1000（bounded DTU）/ 100（unbounded），β = 0.05
⚠️ 官方代码 lambda_dist 默认 0.0（论文数值需手动开），lambda_normal=0.05 与论文一致
```

**消融（笔记 §7.2 记录，Fig.6）**：关 normal consistency → 法线方向错乱；关 depth distortion →
表面噪声；两者全开 → 锐利平坦。**注意：这是定性图，没有「开关」的 PSNR 数字**（与 FMGS 同一问题）。

**对 E6 的可用性**：⚠️ **半可移植，且当前被 2Xplat 的渲染调用卡住**。本机核实：

- `2Xplat/src/model/gaussians.py:74-86` 调 gsplat 的 `rasterization(..., render_mode="RGB")`，
  只拿回 RGB（`return rendering`，第 87 行），**没有 alpha、没有 depth、没有 normal、没有 distortion**。
- 2DGS 的两个正则需要 gsplat 的 `render_mode="RGB+D"/"ED"` + `rasterize_mode` 或 2DGS 光栅器
  （`distloss=True`）。**2Xplat 用的是 classic 3DGS 光栅器**（`rasterize_mode='classic'`），
  不是 2DGS 光栅器 —— 所以 `L_distortion` 需要 2DGS 光栅器，`L_normal` 只需渲染深度图反推法线。
- **法线一致性的最小可行版**：E6 已经有「逐高斯 dist」（`dist_map`，高斯网格）与「GT 深度」
  （像素网格）。用 `dist_map` 的有限差分算法线、用 GT 深度算法线，两者做 cos 一致 —— **不需要改光栅器**，
  但要先把 `dist_map` 的 2×2 cell 网格处理清楚（stride=2 下差分会跨 cell，见 §10.2）。

**判断**：法线一致性是 E6 之外**性价比最高的候选**（纯 loss、有 GT 深度时更准），但它和
「深度监督」的靶子不同（③ vs ①），属于**新变量**。在 E6-2 的 5K 冒烟里不值得挤进去（单变量纪律），
应记为「A 段跑通后的下一步」。

### 9.6 路线 K 详解：强制 alpha 混合（SurfSplat，ICLR 2026）

SurfSplat（arXiv 2602.02000）的机制很反直觉但值得记：

- **观察**：前馈 3DGS 的退化不只是深度错，而是「离散、带色偏的点云」—— 高斯退化成近球、彼此断裂。
- **表面连续性先验**：每个高斯的旋转与尺度**从邻域 3D 位置推导**（3×3 Sobel 得切向量 → 叉积得法线
  → Rodrigues 转成旋转矩阵），尺度锚定在图像空间邻域距离，网络只学 [1/3, 3] 的乘子。
- **强制混合**：把 opacity 裁到上界 τ_opa=0.6，让被遮挡的高斯也参与混合（梯度能传进去），
  渲染后按 alpha 归一化补偿亮度（α ≥ τ_α 时 C = C_render/α）。

**消融**（原文表，2DGS 基线）：去掉表面先验 → 表面不连续；去掉强制混合 → 颜色偏差。
**主结果（RE10K）**：标准 256² 下 27.537 vs DepthSplat 27.504（**基本持平**），
但 512² 26.331 vs 20.031、1024² 24.897 vs 16.385（**HRRC 高分辨率一致性大幅领先**）。

**对 E6 的可用性**：✅ 纯参数化改动（opacity 上界 + 渲染归一化），但：

- ⚠️ **SurfSplat 是 2DGS（surfel）**，E6 是 3DGS；「上界 τ」的动机（让深层高斯有梯度）在 3DGS 下
  部分成立，但 2DGS 的 surfel 更薄、更容易被遮挡，所以它的收益可能被放大。
- ⚠️ E6 的 `opacity_bias=-2.0` 是 **sigmoid 前**的偏置（本机核实 `model.py:544` 附近先加 bias 再
  `sigmoid`），上界要在 **sigmoid 后**裁，改一处即可，但会改变梯度分布 —— **必须冒烟**。
- ⚠️ **它与 E6-1 的原因 B（自一致 PSNR 用半透明滤镜刷分）直接冲突**：E6 的问题是「半透明高斯太多」，
  强制混合是「让所有高斯都参与」——方向相反。**不建议在 E6-2 引入。**

### 9.7 路线 L / M / N 简评

**L · 置信度加权**（AnySplat top-30%）：E6 的源都是米制 GT（Hypersim / UE / G-Objaverse / BlendedMVS），
**没有「置信度」这个量可筛**。但有一个可借的变体：**源间权重**。E6-2 现在对五个源用同一个
`depth_loss_weight=1000`，而各源的深度质量差异是明确的（G-Objaverse 的 256² 深度、BlendedMVS 的
PFM 精度、UE 的 24-bit 毫米）—— 这属于「按源加权」而不是「按像素置信度」，见 §12 建议 4。

**M · 逆深度参数化**（Stipple 逆深度 L1、DepthSplat 逆深度）：E6 的 dist 是 `sigmoid(logit)·500`。
**本机核算**（§11）：Hypersim 中位 dist≈1.5 时 `d(dist)/d(logit)≈1.5`，G-Objaverse 中位 0.45 时
≈0.45 —— **同一个 w=1000 在不同源上的有效梯度差 3.3 倍**。这是 sigmoid 参数化的直接后果，
也是 §12 建议 2 的量化依据。

**N · 渲染误差迭代精炼**（ReSplat、SplatFormer）：需要新模块（循环网络 + 每高斯隐藏状态），
与 E6-2 完全无关，记在这里只是为路线完整性。


---

## 10. 2Xplat / E6-2 的源码级现状（2026-12-25 本机核实）

> 全部基于本机 `C:/code/2Xplat/src/` 与 `finesplat/` 源码，行号为当前 HEAD。

### 10.1 结构：2Xplat 属于「无几何基座、无匹配」的一类

| 组件 | 2Xplat 现状 | 与 H 类（DepthSplat/SurfSplat）的差别 |
|---|---|---|
| 输入 | 12 通道 raymap：`[ray_o, ray_d, ray_o×ray_d, image]`（`model.py:938`） | DepthSplat 输入 RGB + 位姿，另走 DA2 特征分支 |
| tokenizer | `Linear(12·patch² → dim)`（`model.py:912`），**从零训** | DepthSplat 用预训练 DA2 ViT 特征 |
| 匹配 | **无 cost volume / 无 plane-sweep / 无跨视角相关**（`model.py` 搜 `cost_volume|stereo|correlation` 为空） | DepthSplat 的多视角分支核心就是这个 |
| 几何基座 | 无；`GeometryExpert` 只用 DA3 预测**相机**（`model.py:104-111`），KC 薄壳下连它都不用 | SurfSplat 用 DA2 单目先验 + 多视角 cost volume |
| 深度 | 每高斯 1 个 logit → `sigmoid·500`（`model.py:557`）→ `xyz = dist·rayd + rayo`（`:560`） | 同族（深度参数化），但无独立深度分支 |

**这条是 §9.1 靶子表的根**：2Xplat 的几何信息**只有一个来源** —— 每高斯的 depth logit 过渲染梯度
（+ E6 的深度 loss）。没有 cost volume 那种「多视角光度一致性」的硬约束，也没有单目先验兜底。
所以 E6 的深度监督对它是**唯一的几何锚**，这也解释了为什么它要么把几何拉对（E6-1 的 −33% MAE）、
要么在无深度样本上飘。

### 10.2 渲染输出：只拿 RGB，拿不到 alpha / depth / normal

`gaussians.py:74-87`：

```python
rendering, _, _ = rasterization(
    xyz, rotation, scale, opacity, feature, test_w2c, test_intr_i, W, H,
    sh_degree=sh_degree, near_plane=..., far_plane=...,
    packed=False, absgrad=False, sparse_grad=False,
    render_mode="RGB",                 # ← 只要 RGB
    backgrounds=torch.ones(1, 3).to(...),
    rasterize_mode='classic',          # ← classic 3DGS 光栅器，不是 2DGS
)
return rendering  # (1, H, W, 3)
```

含义（对 §9.5 路线的落地判定）：

- **法线一致性（2DGS `L_normal`）**：可以不用改光栅器 —— 用 `dist_map`（已有，高斯网格）或
  `recover_dist_map` 的有限差分算法线，与 GT 深度算法线做 cos。但 2Xplat 没有「高斯朝向」这个
  显式法线（旋转是四元数 → 三个轴，哪个是法线取决于解释），所以**只能做「预测深度法线 vs GT 深度法线」**，
  即「深度平滑项」的另一种写法，**不是** 2DGS 那种「高斯朝向 ↔ 深度法线」的自洽。
- **深度畸变（2DGS `L_distortion`）**：需要 2DGS 光栅器（`distloss=True`）或 gsplat 的
  `render_mode="ED"`+额外返回量。2Xplat 用 classic 3DGS 光栅器 → **不可直接移植**，要换光栅器。
- **alpha**：`rasterization` 第二个返回值就是 `render_alphas`，现在被 `_` 丢掉。若要做
  「alpha 归一化」「覆盖监督」只需改成接收它 —— 但 `GaussianRenderer.forward` 是自定义 autograd
  （`gaussians.py:90-146`），要一起改反向。

### 10.3 现有几何约束只有两项

本机 `2Xplat/src/model/loss.py` 全文只有：`rot_ang_loss`（相机旋转）、`compute_relative_camera_loss`、
`compute_intrinsics_loss`、`PerceptualLoss`、`LossComputer`（L2 + LPIPS + perceptual + 相机项）。
**没有 normal / distortion / smoothness / 深度梯度 任何一项**。

`model.py:968-975` 有一条 opacity 正则：随机方向 SH 采样后 `sigmoid().mean() * 0.001`，
即「鼓励 opacity 小」—— 它正是 §9.6 说的「强制混合」的反面（E6-1 原因 B 的「半透明滤镜」诱因之一）。

### 10.4 E6 深度 loss 的完整链路（核对后确认的 5 个事实）

1. **只监督输入视角**（`12d:142` 只取 `input_depth*` 三键；补丁 `_depth_extra` 也只写 input）。
   target 视角无深度监督 —— 这是设计（E6-2 §3.1），不是 bug。
2. **GT 与 dist 同尺度**：数据集按 `scale_f = 1/(scene_scale · max|t|)` 归一（`dynamic_dataset.py:304`），
   `input_depth = depth_m * scale_f`（补丁第 121 行）。`recover_dist_map` 用的是归一化后的
   `cameras.pred_i_c2w`（KC 薄壳注入 GT c2w）→ 两边同单位。✅
3. **腐蚀 1 px（单侧远侧）**在 768² 像素网格上做（补丁 `erosion2:40` 读 `depth_erode_px=1`），
   然后 `12d` 再按 stride 取 cell 中心（`o = s//2`）。
   ⚠️ **r0（stride=2）下腐蚀的有效性被削一半**：被标无效的远侧像素有一半本来就不会被选中
   （cell 中心取奇数索引），真正需要保护的是「被选中的那个像素是边缘混合像素」的情形。
   **建议**：要么把腐蚀放到降采样之后（在 cell 网格上腐蚀 1 cell），要么在 768 上腐蚀 2 px。
4. **loss 口径**：`mean(|dist−gt|) / max_dist`，按**全部有效像素**归一（不是按样本再平均）。
   多源混 batch 时，源之间按有效像素数加权 —— 有效像素多的源（Hypersim 全图有效）权重自然大。
5. **梯度探针在 xyz 上测**（`12d:236`），不是 dist_map —— 12-17 黄区踩过的坑，已修。

### 10.5 一个真实的门禁不一致（已核）

`canada_h100/70_e6_2_prepare.sh:117` 的契约抽查是

```python
assert a.shape == (fr["h"], fr["w"])
```

而 **三个源不满足**：

| 源 | json 的 w/h | 深度 npy 尺寸 | 是否通过旧断言 |
|---|---|---|---|
| Hypersim（81） | 源图 W0×H0 | 同（`81:234`） | ✅ |
| BlendedMVS（23g） | PFM 尺寸 | 同（`23g:134`） | ✅ |
| **G-Objaverse（23h）** | **512×512**（`23h:132`） | **256×256**（`--depth-size 256`，`23h:112`） | ❌ 失败 |
| **UE 417（23i）** | **2048×2048**（`23i:159`） | **1024×1024**（默认 `--depth-size 1024`） | ❌ 失败 |
| DL3DV（23c） | 无 depth_path（`grep -c depth_path` = 0） | — | ✅ 不触发 |

**已修**：`dubai_h100/02_e6_2_prepare.sh:117-119` 改成了「单通道 2D + 比例在 1/8~8 之间」，
并且补了「相对路径按 json 目录解析」（DL3DV 的 file_path 是相对路径）。**加载器本身没问题**
（补丁 `_load_depth_stack` 用 `arr.shape` 自己算 cover-resize，不读 json 的 w/h）。

⚠️ **结论**：**用 `canada_h100/70` 跑 r0 四源清单会 die**（G-Objaverse 的 256² vs 512 必中，
我本机复现了 `FAIL → npy (256, 256) != (512,512)`）；必须走 `dubai_h100/02`。
UE 417 是 A3 才进清单，但同样会被旧断言拦。这是路径迁移时容易踩的坑，写在这里备查。


---

## 11. 量化对照：E6-2 的几何约束 vs 业界（本机核算）

### 11.1 高斯数量与「监督密度」

| 配置 | 每视角高斯数 | 10 输入总高斯 | 与 448/gpp64 比 |
|---|---|---|---|
| 448² / gpp64（stride 1） | 448² = 200,704 | 2,007,040 | 1.00 |
| **768² / gpp16（stride 2）** | 384² = 147,456 | **1,474,560** | **0.735** |

→ **r0 的高斯数比旧配置少 26.5%**，但每个高斯管的面积是 4 倍（2×2 cell）。
这对几何监督有两面影响：

- 深度监督的**有效像素数**降为 1/4（`downsample_gt_to_cells` 取 cell 中心）→ 同样的 w=1000，
  梯度统计的方差变大（有效样本少）；
- 但每个高斯控制 4 像素，深度 L1 的**空间约束强度**并没有按 1/4 降 —— 一个高斯拉对了，4 像素都受益。

⚠️ **这一点在 E6-2 方案里没有讨论**（r0 从 448 换 768 时只讨论了分辨率与 gpp 的显存/质量权衡）。
若 A 段冒烟发现 `depth_mae_m` 收敛比 E6-1 慢，**先怀疑是 gpp16 下有效监督像素变 1/4**，而不是 w 不够。

### 11.2 sigmoid 工作点 → 有效深度梯度差 3.3 倍

`dist = 500·σ(z)`，导数 `d(dist)/dz = dist·(1 − dist/500)`（本机核算）：

| 源 | 中位 dist | logit z | d(dist)/dz |
|---|---|---|---|
| Hypersim | 1.50 | −5.81 | **1.50** |
| G-Objaverse | 0.45 | −7.01 | **0.45** |
| （logit −6.1 处） | 1.12 | −6.10 | 1.12 |

→ **同一个 `depth_loss_weight=1000`，在 G-Objaverse 上的有效梯度只有 Hypersim 的 30%**。
G-Objaverse 的 dist 小是因为它的尺度是「物体包围盒对角线 ≈1、相机距离 ≈1.7」（E6-2 §1.4 ⑧）。
这与 §9.7 的路线 M 是同一个问题的两面：**sigmoid 参数化让「同样的权重」在不同尺度上不等价**。

**可操作**：要么按源给 w（G-Objaverse 的 w 提到 ~3 倍），要么改用**相对误差**（|dist−gt|/gt）
或**逆深度**（1/dist）—— 两者对尺度不敏感。⚠️ 改 loss 形式是**新变量**，属 A 段跑通后的下一步。

### 11.3 腐蚀在 stride 2 下的有效性（本机核算）

`erosion2` 在 768² 像素网格上腐蚀远侧 1 px；`downsample_gt_to_cells(stride=2)` 取 `o=1`，
即每 2×2 cell 取 (1,1) 这个像素（只取奇数索引）。被腐蚀的像素集合是「边缘远侧的 1 px 带」，
边缘位置任意 → 其中约一半落在偶数索引上，这些像素**本来就不会被 cell 中心采样**，
腐蚀对它们无效。**【推测】** 腐蚀的实际命中率 ≈ 50%（按索引奇偶的期望推演，非实测）。

⚠️ 更值得注意：**cell 中心恰好落在边缘上的概率** = 边缘带宽度 / stride。
在 768² 下 1 px 的边缘带相对 2 px 的 cell 已经很窄，腐蚀 1 px 后 cell 中心仍有较大概率落在
「前景/背景混合」的像素上（NEAREST 取到的是其中之一）。

**建议**（不改口径、只调数）：r0 的 `depth_erode_px` 从 1 提到 **2**（= 1 cell），
与「在 cell 网格上腐蚀 1 cell」等价。属可调超参，不构成新变量。

### 11.4 有效监督像素 vs E6-1

| | E6-1（448/gpp64） | r0（768/gpp16） |
|---|---|---|
| 每视角有效深度像素 | ~448² × 0.76（Hypersim 有效占比） | ~384² × 0.76（降采样后） |
| 10 视角总有效 | ~1.53 M | ~1.12 M |
| 相对 | 1.00 | **0.73** |

→ r0 每个 batch 的有效深度监督像素少 27%。**若 71 号冒烟的 `depth_mae_m` 下降速度不如 E6-1，
先看这个，而不是先调 w。**


---

## 12. 对 E6-2 的建议（按性价比排序，2026-12-25）

> 原则沿用 E6-2 §1.6 的单变量纪律：**5K 冒烟里只放能独立判定的变量**，其余记「A 段之后」。
> 下面每条都标「是否新变量」「成本」「判据」。

### 12.1 立即可做（零新变量，只是把已有的做对）

**① 冒烟前先修 `depth_erode_px`：1 → 2**（§11.3）

- 理由：r0 是 stride 2，1 px 腐蚀约一半落在 cell 中心不采样的偶索引上。
- 成本：改 yaml 一个数（`exp768_p8_gpp16_e6_2_depth.yaml:108`）。
- 风险：腐蚀 2 px 会让 768² 下的细长物体（宽度 4–8 px）重新被排除 —— 这正是 E6 §11.2
  「细长物体消失」的机制，**而 r0 的 768² 比 E6-1 的 448² 细长物体宽一倍**，所以 2 px 腐蚀的
  相对损伤比 448² 下小。**建议先冒烟对比 1 vs 2 的 `depth_valid_frac`**（差多少可算）。

**② 源间权重不均衡是真实的（§11.2），但不要现在改**

- 证据：Hypersim 的 `d(dist)/dz` 是 G-Objaverse 的 3.3 倍（本机核算）。
- 但现在改 loss 形式 = 新变量。**记入 A 段之后的候选**（与 §9.7 路线 M 同批）。

**③ 确认走 `dubai_h100/02` 而不是 `canada_h100/70`**（§10.5）

- `canada_h100/70` 的 `a.shape == (h,w)` 断言在 G-Objaverse 上必 die（已复现）。

### 12.2 值得进 5K 冒烟的新候选（二选一，别都上）

**候选 A：深度梯度正则（路线 I，DepthSplat 的 β 项）**

```python
# 加在 12d 的 _add_depth_loss 里，纯 loss、不动模型
def depth_grad_loss(dist_map, valid, stride):
    # dist_map: (B,V,h,w) 高斯网格；valid 同形
    gx = (dist_map[..., :, 1:] - dist_map[..., :, :-1]).abs()
    gy = (dist_map[..., 1:, :] - dist_map[..., :-1, :]).abs()
    vx = valid[..., :, 1:] & valid[..., :, :-1]
    vy = valid[..., 1:, :] & valid[..., :-1, :]
    return ((gx * vx).sum() + (gy * vy).sum()) / (vx.sum() + vy.sum()).clamp(min=1)
```

- 权重：DepthSplat 在逆深度空间用 20，E6 的 dist 不是逆深度且已有 `÷max_dist` 归一
  → **按梯度范数重新标定**（与 `depth_loss_weight=1000` 同款做法）。
- 判据：`depth_mae_m` 不劣于 pixel L1，且 91 号跨视角一致性更好；**PSNR 不劣 0.3 dB**。
- 风险：平滑项会把 floater 与「错误但平滑」的区域一起抹掉 → 看 floater 占比有没有反弹。

**候选 B：预测深度法线 vs GT 深度法线的 cos（路线 J 的降级版）**

- 2Xplat 没有「高斯朝向法线」的显式定义（旋转是四元数），所以做不了 2DGS 的自洽项；
  能做的是「`dist_map` 的有限差分法线」↔「GT 深度的法线」。
- ⚠️ 这与候选 A 高度相关（都是深度梯度），**二选一**；且 stride 2 下差分跨 cell，要先把
  cell 网格与像素网格的偏移对齐（`o = s//2`）。

### 12.3 不建议做（明确否掉，避免以后重复讨论）

| 项 | 否掉理由 |
|---|---|
| 加 cost volume / 单目先验分支（路线 H） | 要换 backbone，与「最小改动」冲突；且 E6-2 的目标是「配方」不是「架构」（§9.3）。⚠️ 只否掉「换结构」，H 类的**纯 loss 思想**（深度梯度正则 §9.4）仍可用 |
| 强制 alpha 混合（路线 K） | 与 E6-1 原因 B 的「半透明滤镜刷分」方向相反（§9.6） |
| 2DGS 光栅器 + distortion（路线 J 完整版） | 要换光栅器（2Xplat 用 classic 3DGS），改动面比深度监督本身大 |
| 置信度筛选（路线 L 的像素级版） | 五个源都是米制 GT，没有置信度可筛（§9.7） |
| 渲染深度监督（路线 E，**输入视角**） | E6 §3.1b 已论证三个问题；SurfSplat 的 HRRC 又说明高分辨率下 3DGS 渲染深度本身不可靠。⚠️ **target 视角是例外**（§13.7 修正：E6 §3.1b 原本就把它列为后续选项，我此前写成无条件否掉，已校准） |
| 逆深度 / 视差参数化（路线 M） | 要改 `model.py` 的 `sigmoid·500` 与 `max_dist` 语义，牵动 checkpoint 兼容 |

### 12.4 一句话总结

E6-2 的深度监督方向是对的（米制 GT 是业界少有的强监督），但它**只覆盖了「靶子 ①」**；
2026 年业界把「几何退化」拆成了至少 7 个靶子（§9.1）。**这轮 r0 不要加新靶子**（单变量纪律），
但要知道：**如果 A 段的 `depth_mae_m` 修好了、渲染 PSNR 还是不动，那问题不在深度监督的强度，
而在靶子 ③④（表面连续性 / 半透明堆叠）—— 那时该看的是 SurfSplat 和 2DGS，不是 w。**


---

## 13. 按「表征 / 机制」重分路线（2026-12-25，对照外部调研表查漏补缺）

> 来源：峰哥给的一张外部调研表，按 **A–E 五类** 组织（深度/点图先验正则、跨视角对应与聚合、
> 全局体素/查询表征、跨视角光度与几何一致性、测试时反馈与稀疏补全）。
> **它和本文 §1 是两套正交的分类轴**：§1 按「**监督源**」分（伪 GT / 点图 / 渲染深度 / 位置），
> 外部表按「**表征与机制**」分。两轴交叉才能看到盲区 —— 这一节就是做这件事。
> ⚠️ 标注：外部表里约 30 个工作，我只有摘要/笔记级信息（未逐篇读全文），凡未核到原文数字的标「摘要级」；
> 完全检索不到、无法确认存在的标【待核实】。

### 13.1 两套分类轴的交叉表（核心结论）

| 外部表分类 | 本文 §1（监督源）对应 | 本文 §9（几何机制）对应 | 是否已覆盖 |
|---|---|---|---|
| **A. 深度/点图/表面先验正则** | §1 A–G 全部（Long-LRM / PM-Loss / AnySplat / DET-GS / Gesplat / Stipple / SHARP / EVA） | §9 I（深度梯度）、§9 J（法线） | ✅ 覆盖，但**缺「表面先验」这一支**（GAFFGSUS 的法线一致性、PaveSplat 的补洞） |
| **B. 显式跨视图对应与聚合** | ❌ **完全没有**（§1 只谈 loss，不谈「跨视图怎么建立对应」） | §9 H（cost volume）只提了 DepthSplat 一家 | ⚠️ **半缺**：锚点 / 3D Consistency Tokens / LocusGS / CoReSplat 全未覆盖 |
| **C. 全局体素/查询表征** | ❌ **完全没有** | ❌ 没有 | ❌ **最大盲区**：这是 2026 年最大的一个范式迁移（pixel-aligned → voxel/query），本文一字未提 |
| **D. 跨视角光度与几何一致性** | 部分（§1 E 渲染深度） | §9 J 部分 | ⚠️ 缺「外观解耦防污染几何」这条（WildAnySplat / MCSplat 的 canonical appearance） |
| **E. 测试时/迭代反馈与稀疏补全** | §9 N（ReSplat）只提了一句 | ❌ | ⚠️ 缺 GradSplat（前向传播内梯度步）、DensiTok（token 空间补视角）、MapSplat（2.6D 遮挡面） |

**一句话**：外部表补的**不是**「又一个深度 loss」，而是 **§1 完全没碰的「表征」与「跨视图对应」两条轴**。
这两条轴对 E6-2 的直接价值在于 —— **它们是「深度监督」这个杠杆之外，决定几何质量的上游变量**。

### 13.2 外部表 A 类：补「表面先验」这一支

A 类里除了本文 §1 已覆盖的 PM-Loss / DepthSplat，有两个真新增：

**GAFFGSUS**（arXiv 2611.35287，ECCV 2026 Workshop，Tübingen + ETH，**摘要级**）

- 机制：**edge-aware normal consistency loss** + **3D smoothing filter**。
- 它要解决的是「前馈模型把基元均匀撒满场景，法线图细节低」——即前馈 3DGS 的**法线**质量差。
- 3D smoothing filter 的动机：限制高斯的空间范围**不超过 Nyquist 频率**，解决训练数值不稳，
  并提升高分辨率渲染质量（与 SurfSplat 的 HRRC 是同一问题域的另一个解法）。
- 微调策略：先用 gsplat 解码器 + 光度训练 encoder，再用 3D smoothing filter 适配
  GOF / GGGS 新解码器 + 法线损失（**先光度后几何**的两段式）。
- **对 E6**：⚠️ 它的法线项需要「渲染法线图」，2Xplat 拿不到（§10.2）；
  但「**edge-aware** 法线一致性」（在深度不连续处降权）这个思想可以直接借 —— 见 §13.6 建议。

**PaveSplat**（2611.26045，**摘要级**；本仓 `ABLATION_768_DUAL_BRANCH.md:258` 已引）

- 指出「**低分辨率预测、高分辨率渲染会出洞**」——这正是 E9-1 双分支（448 几何 + 768 外观）的
  诊断依据 D-a 的来源。**与深度监督无关，但与 r0 的 768 分辨率直接相关**：E6-2 r0 从 448 升到 768，
  若 backbone 的几何是在低分辨率学的，「预测高分辨率」本身就可能出洞，不只是深度监督的问题。

### 13.3 外部表 B 类：跨视图对应（本文完全缺失的一轴）

这一类的共同主张：**几何差不是因为没有深度监督，而是因为「跨视图对应」没建好**。
代表机制三种：

**① 显式 3D 锚点（3D Consistency Tokens，2612.09874，延世大学，**摘要级**）**

- 机制：把点云编码成一组 **3D consistency tokens**（显式 3D 位置的锚点），图像 token 通过
  **双向 cross-attention** 与锚点交互 —— 看同一 3D 区域的图像 token 被路由到同一锚点，
  从而**隐式建立跨视图对应**（不需要直接 cross-view attention）。
- 关键设计：**高斯仍从图像 token 预测**，所以空间覆盖不受点云密度/完整性限制；锚点只做「路由」，
  自己不解码成高斯。因此**同一架构可吃 COLMAP 稀疏点云或 DA3 稠密点云**。
- 数字（其项目页表，**摘要级**）：DL3DV 6 视角，posed 25.50 vs YoNoSplat 24.72 / DepthSplat 23.42；
  pose-free 25.52 vs YoNoSplat 24.53 / AnySplat 19.03。128 视角 960p ~2.5 s。
- **对 E6**：❌ 结构不可移植（要加 token 分支）；✅ 但它的**消融结论**值得记：
  「**没有跨视图注意力**的变体，仅靠 consistency tokens 仍能产出视图一致的渲染」——
  说明**几何锚点本身可以替代一部分跨视图注意力**。

**② 显式锚点 state（LocusGS，2608.12825，国防科大，本地笔记 `3D-20260813-LocusGS.html`）**

- 给每个 query token 加 **anchor state = 3D 中心 μ + 支撑半径 r**，在 12 层 decoder 里传递；
  注意力改成「几何偏置」（anchor-guided cross-attention）。
- 数字（本地笔记）：DL3DV 4 视角 **+1.36 dB**（24.80 vs TokenGS 23.44，同 262K 高斯预算），
  token 级高斯散布**缩小 26×**；代价 +8.8% 参数 / +19.4% 延迟。
- **它解决的是 query-based 方法的通病**：「同一 token 解码出的高斯散布在相距很远的场景区域」。
- **对 E6**：❌ 不可移植（2Xplat 不是 query-based，是 pixel-aligned）。

**③ 覆盖感知脚手架（CoReSplat，2612.05662，浙大，**摘要级**）**

- **Angular Coverage Sampling (ACS)**：从深度预测选脚手架点，**按输入视角间的角度间隔**优先大间隙
  → 让 query 在图像空间覆盖更均匀；**Scene-Ray Geometric Attention**（Scene-Ray RoPE 编码全局位置 +
  相机局部方向）。DL3DV posed 2/4/12 视角 PSNR 比最强基线 +1.19～1.72 dB。
- **对 E6 的启示**（值得记）：E6-2 的 `input_frame_select_type: uniform` 是**按帧均匀取**，
  CoReSplat 的 ACS 是**按角度覆盖取** —— 两者都是「10 视角怎么选」。E6-2 §1.4 ⑧ 对 G-Objaverse
  「整段环绕 vs 1/4 弧线」的担心（d_n 翻 4 倍）**正是覆盖问题**，ACS 的思路可直接用于 82 号分析。

**④ 跨视图融合加速（CrossPressor，2611.06258，WACV 2027，**摘要级**）**

- 训练无关的 anchor 融合路由：256 视角时跨视图融合 **26.12× 加速**（125.28 ms → 4.80 ms），
  端到端 1.43×，PSNR 23.1203 vs 23.1204（几乎无损失）。
- **对 E6**：无关（2Xplat 没有 anchor 机制），但说明「**视角数增长时的瓶颈在融合不在表示**」。

**⑤ 检索不到 / 无法确认的三个**：`NoDrift3R`、`FlexSplat`、`PMVSplat` —— 我在公开检索中
未找到可核对的一手来源，**标【待核实】**（若峰哥有原文链接，可补）。

### 13.4 外部表 C 类：体素 / 查询表征（本文最大盲区）

这一类的核心主张：**高斯数量不该绑死在「像素 × 视角」上**（H×W×N），而应绑在
**场景内容**上（voxel / query / 八叉树）。这是 2026 年从「pixel-aligned」到
「voxel-aligned / query-based」的范式迁移。

**代表机制**：

| 工作 | 机制 | 关键数字（摘要级） |
|---|---|---|
| **VolSplat**（2509.19297，ECCV 2026） | **voxel-aligned**：2D 特征按深度反投到 3D 体素网格 → 稀疏 3D U-Net 残差精化 → 逐体素回归高斯 | RE10K 12v 29.40 vs DepthSplat 28.54（+0.86）；去精化 −1.93 dB；最优体素 0.1 |
| **VoxelTTO**（**摘要级**） | 同上 + 测试时 LoRA 微调 + **随机实心体渲染**替代光栅化 | 80 GPU 小时；Replica/TnT/DTU |
| **GrapeSplat**（2609.23182） | 无位姿 + **PEACH-Vox**（无界→有界网格，闭式逆映射）+ 稀疏解码 | NRGBD 64 图：LPIPS 0.271 vs AnySplat 0.432；显存 12.4 vs 25.5 GiB |
| **OctreeSplat**（2611.02658） | **八叉树**：预测「致密化分数」按局部复杂度分密度（两轮各拆 30%） | Replica 832K 高斯 32.10 dB vs Point 1.22M 30.89 dB；训练 35 GPU 小时、仅 76M 参数 |
| **VoLoDSplat**（2612.10951） | 体素 + **层级 LoD**，按局部特征方差门控致密化 | 面向城市级无界场景 |
| **ReMemSplat**（2612.17335） | **流式**：token 记忆检索，2803 视角不 OOM | TartanAir 2803v 24.37 dB / 2.87M 高斯；512v 高斯数是离线 ZipSplat 的 0.44× |
| **ZipSplat**（2606.05102，本地笔记） | scene token 绑源 patch（不是可学习 query）+ cone loss + GeoCE | DL3DV 64v **+8.40 dB**（vs 共享 DA3 骨干的 DA3），高斯数 **1/24** |
| **QuerySplat**（2608.01186，本地笔记） | 几何/外观**双查询解耦** + VGM 先验 | DL3DV pose-free +2.30 dB |
| 4K4World / PivotSplat / VS-Splat | 残差更新 / 粗到细 / 全局场景 token | 见 `ABLATION_768_DUAL_BRANCH.md:362-366` 表 |

**为什么这对 E6 重要（最该记住的一条）**：

2Xplat 是 **pixel-aligned + gpp16**（每高斯管 2×2 像素），属于 C 类批评的对象 ——
**高斯数 = H×W×N / 4，与场景复杂度无关**（墙面和发丝一样多）。E6-2 的 r0 把 gpp 从 64 降到 16，
恰好是「pixel-aligned 内部缓解高斯数」的做法（§11.1：2.01M → 1.47M，0.735×）。

**但 C 类指出的根本问题 E6-2 没有碰**：跨视角**同一表面被重复预测**（10 个视角各预测一遍），
「随位姿/深度误差错位」产生 floater。E6-2 用深度监督压 floater，是「从监督端修」；
C 类是从「表示端」修（合并重复）。

**对 E6-2 的判断**：❌ 不改（换表征等于换整个模型，E6-2 是「配方」不是「架构」）；
✅ 但**这是「深度监督修不好几何」时该转的方向**（比 §12.4 说的 SurfSplat/2DGS 更根本）。

### 13.5 外部表 D 类：跨视角光度与几何一致性（外观解耦防污染几何）

这一类的主张很具体：**跨视角外观不一致会被错误地吸收进几何** —— 即「外观差异污染几何」。

- **Wild3R**（2606.11894，东大，**摘要级**）：不约束外观一致性，模型会把光照差异**吃进几何**。
  做法：以第一帧为外观参考，监督 transient-free GT 深度；**不改造结构**，只微调已有前馈模型
  （其核心论点是「瓶颈在训练数据不在架构」，自建 WildCity 200 场景 / 170 光照 / 337,500 图）。
- **WildAnySplat**（2611.31023，SIGGRAPH Asia 2026，**摘要级**）：AnySplat 架构 + 三件套 ——
  逐帧 transient mask（重加权光度损失 + 体素融合时压低不可靠高斯）、**双边网格**建模每图颜色变换
  （规范外观 + 残差仿射）、**师生框架**（干净教师给相机与深度监督）。RealX3D 9 视角 PSNR 19.83。
- **MCSplat**（2610.25345，驾驶场景，**摘要级**）：**规范外观空间**（深度引导多相机对应）+
  多尺度双边网格 Transformer + **Fisher 信息不确定性**加权表面正则。
  Waymo：深度重投影误差 2.378 m → 0.910 m（−61.7%），PSNR 29.58 → 30.53。
- **AESplat**（2609.36693，**摘要级**）：SH 零阶（视角无关）直接从输入像素取（I2DC），
  高阶用浅层 MLP 预测（GVSRE + WCM 两个 3D 感知偏置）。RE10K 26.691 vs NAS3R 25.888（+0.803）。
- **MapSplat**（2612.25145，CMU，**摘要级**）：**其实不是 D 类**（外部表把它归 D 有偏差）——
  它做的是「**2.6D 几何**」：给冻结的几何骨干加轻量 Gaussian 头，用 **N 个输入视角 + K 个留出视角的
  深度渲染损失**监督，从而预测**被遮挡的面**。核心洞见是「**改监督信号，不改架构**」——
  这与 E6 的哲学完全一致（E6 也是改监督不改架构）。

**对 E6 的可用性**：
- ⚠️ D 类解决的是「输入图像本身外观不一致」（曝光/ISP/瞬态物体），E6 的数据是**合成或受控采集**，
  这个问题弱得多。**不要引入**。
- ✅ 但 **MCSplat 的「Fisher 信息不确定性加权」** 有可借之处：它用「光度损失对高斯位置移动的敏感度」
  当不确定性 —— 这正是 E6 需要的「**按像素可信度加权深度监督**」（§9.7 路线 L 说「合成 GT 无置信度
  可筛」，但**光度敏感度是模型自己给的**，不需要 GT 置信度）。记入 A 段之后候选。

### 13.6 外部表 E 类：测试时反馈与稀疏补全

- **GradSplat**（2610.38951，**摘要级**）：发现前馈 3DGS 的**摊销差距（amortization gap）主要出在
  「高斯形状」（尺度 + 旋转）**；做法是在**前向传播内**把高斯渲染回输入视角、算光度梯度、
  用**学习到的循环更新**走 3 步外观 + 5 步形状（**不更新中心**），推理时照跑。
  对照实验：RE10K 8 场景，前馈 27.278 → 逐场景优化 34.231 dB（摊销差距 7 dB）。
  **对 E6**：❌ 要新模块（循环更新网络）；✅ 但「**差距在形状不在中心**」这个诊断结论有价值 ——
  若 E6-2 的几何修好了 PSNR 仍不动，可能瓶颈在 scale/rot 而非 xyz。
- **DensiTok**（2610.07958，本地笔记）：在**几何 token 空间补全未观测视角**，冻结 backbone，
  3 视角 beat 自己 16 视角。**对 E6**：与本项目 `da3_human` 的「补全」目标同源，但不同项目。
- **ReconSplat / LoopT^3 / OF^3GS / PixGR**：**摘要级**，均为「测试时/生成式补全或精修」，
  与 E6-2 的「训练配方」正交。PixGR（2610.31908）用**像素空间生成式解码**，2 视角 RE10K 外推
  PSNR 26.03 vs ReconSplat 23.98。


### 13.7 查漏补缺后的修订：对 §12.3「否掉清单」的修正

外部表让我发现 §12.3 里有两条**否得过于绝对**，按原意修正（不推翻，是校准）：

| §12.3 原文 | 问题 | 修正 |
|---|---|---|
| 「渲染深度监督（路线 E）→ 否掉」 | **E6 §3.1b 的原意是「输入视角否决、target 视角保留为例外」**（§1 表也写了「⚠️ target 视角例外：target 没有 dist，渲染深度是其唯一深度通道」）。我在 §12.3 写成了无条件否掉 | 改为「**输入视角**不做渲染深度（三问题成立）；**target 视角**仍保留为候选（需先确认 target 有深度 GT 且不与 E6 §3.1b 的 alpha 稀释问题冲突）」 |
| 「加 cost volume / 单目先验（路线 H）→ 否掉」 | 只否了「换 backbone」，但**没否掉「借用其思想」** | 补一句：H 类里**纯 loss 的部分**（深度梯度正则，§9.4）仍可用；否掉的只是「换结构」 |

另外补两条**外部表指出、而 §12 完全没提**的候选（都不进本轮 5K，只登记）：

- **§13.3 ③ CoReSplat 的「角度覆盖采样」** → 对 E6-2 的 `input_frame_select_type: uniform` 是
  一个直接可比的替代：**按视角间角度间隔选 10 视角**而不是按帧均匀取。与 G-Objaverse 的
  「整段环绕 vs 1/4 弧线」问题（E6-2 §1.4 ⑧）同源。**低成本、可用 82 号离线验证**，不进训练。
- **§13.5 MCSplat 的「Fisher 信息不确定性」** → 不需要 GT 置信度就能得到「每像素可信度」，
  补上 §9.7 说的「合成 GT 无置信度可筛」的空缺。记为 A 段之后候选。

### 13.8 一句话收束（三条分类轴合并看）

到 §13 为止，本文档已有三条轴：

1. **§1 监督源轴**（A–G）：深度监督用什么 GT（伪 GT / 点图 / 渲染深度 / 位置）。
2. **§9 几何机制轴**（H–N）：几何退化有 7 个靶子，深度监督只打第 ① 个。
3. **§13 表征/对应轴**（外部表 A–E）：**高斯怎么组织**（pixel / voxel / query / anchor）与
   **跨视图怎么建对应**（cost volume / token 锚点 / 角度覆盖）。

**三轴合并后的结论**：
- E6-2 在**监督源轴**上是业界少有的强监督（米制 GT）；在**几何机制轴**上只打了靶子 ①；
  在**表征/对应轴**上**完全没碰**（2Xplat 是 pixel-aligned，无 cost volume，无锚点）。
- **所以「深度监督能修多少几何」有一个天花板**：它只在「监督源轴」上发力，
  而另两轴的误差（表征重复预测、跨视图无对应）它管不到。
- **这解释了 E6-1 的「深度 −33% 但 PSNR +0.09」**：不是深度监督没用，是它只覆盖了三轴之一。
- **对 E6-2 的落地结论不变**（§12.4）：本轮不加新变量；但若 A 段后 PSNR 仍不动，
  **优先怀疑「表征/对应轴」（C 类 voxel/query）而不是「再调深度权重」** —— 这比 §12.4 说的
  「看 SurfSplat / 2DGS」更进一步：C 类是从表示端修，比 SurfSplat 的表面先验更根本。


---

## 14. 落位：七靶子 + 业界方法 → E6-2 / E6-3 / 别的编号（2026-12-25 晚）

> 峰哥问：§9.1 的七个靶子与 §13 的业界方法，哪些能用在 E6-2 方案上，是优化 E6-2 还是新开臂。
> 本节是**决策表**，不改方案文档 `ABLATION_448_P8_GPP64_DEPTH_SUPERVISION_2.md`。

### 14.1 先纠两个编号/时点事实

| 事实 | 依据 |
|---|---|
| **「优化 E6-2」的窗口已关** | r0 已开跑：E6-2-A2（depth-only）60K 跑完（12-24 起、12-25 收尾），A1 冒烟 ok（0.86 s/step、36.6 GB）。模型 / loss / `DEPTH_W` / 腐蚀都不能再改。剩的可动项只有方案已写明的三件：**A3 六源配比**（等数据）、**§7.10 按源分桶 `depth_mae_m`**、**§1.6 冒烟池**（`pixel_l1` / `chamfer_3d` / `V1`）——都不是新工作 |
| **编号已定（2026-12-25 峰哥定）** | 原「3D 最近邻 Chamfer」的 E6-3 编号**取消**，并入 **E6-2-A3**（A3 原本只改数据集、改动量太小；r0 的 A1/A2 都是 pixel L1，Chamfer 没落进去）；原 **E6-4 顺位改号 E6-3**（文档 `ABLATION_768_P8_GPP16_DEPTH_GRAD.md`） |

### 14.2 七个靶子的落位（核心表）

| 靶子（§9.1） | 落位 | 依据 |
|---|---|---|
| ① 逐高斯深度值（`dist`） | **E6-2 已有**（`DEPTH_W=1000`） | 唯一未做项是 `depth_erode_px` 1→2（§11.3：stride 2 下腐蚀命中率约半），但 r0 已跑 → 只能进 A3 / 下一轮 |
| ② **深度梯度正则**（DepthSplat 的 β 项，§9.4） | **→ E6-3（唯一值得新开的臂）** | 纯 loss、几行、不动模型不动光栅器；在 12d `_add_depth_loss`（`12d:193-254`）里对降采样后的 `dist_map` 做有限差分，与 GT 同网格。启动条件 = E6-2 闸门 1 通过（先有正确深度，再谈平滑） |
| ③ 法线自洽（2DGS / GAFFGSUS） | **→ E6-3 变体（不单独开臂）** | 2Xplat 拿不到「高斯朝向法线」：旋转是四元数无显式法线、渲染只返回 RGB（§10.2）、classic 3DGS 光栅器。只能做降级版「预测深度法线 vs GT 深度法线 cos」，与 ② 同族（都是深度差分）→ 作 E6-3b |
| ④ 沿射线堆叠 / 畸变（2DGS distortion） | **不做** | 需换 2DGS 光栅器（成本大）；E7（alpha_dense_loss +0.20 dB）已覆盖同族；E8-1 证明杠杆在**结构**（活高斯 6%→25%）不在 loss → 指向 **E8-2（gpp4）** |
| ⑤ 跨视角一致性 | **只监控，不加** | 已在 RGB loss 隐式存在（E6 §7.1 ③「免费几何教师」）；V1 会关掉它 → 是「守」不是「加」，§1.6 判据已含 91 号一致性 |
| ⑥ 置信度 / 不确定性 | **降级为「源间权重」，等数据** | 五个源都是米制 GT，无置信度可筛；唯一可借是 MCSplat 的 Fisher 信息不确定性（§13.5，研究性）。§7.5 已定「§7.10 分桶 MAE 失衡才启用」 |
| ⑦ 参数化（逆深度 / 视差） | **否** | 改 `sigmoid·500` 会破 checkpoint 兼容（bias 谱系绑定），牵动 E8-1-A1 起点 |

### 14.3 其他业界方法落在哪个编号

| 方法 / 路线 | 落位 | 理由 |
|---|---|---|
| C 类 voxel / query 表征（VolSplat / ZipSplat / OctreeSplat / QuerySplat，§13.4） | **E8-2 / E9-1 / E10 的层** | 是换架构不是换配方；E6 系列全是「不改模型」的配方臂 |
| B 类 cost volume / 锚点 / 3D Consistency Tokens（§13.3） | **否** | 要换 backbone（§10.1 本机核实 2Xplat 无 cost volume、无单目先验、12 通道 raymap 从零训） |
| B 类角度覆盖采样（CoReSplat ACS，§13.3 ③） | **数据侧，不占训练臂** | 与 `input_frame_select_type: uniform` 直接可比；可用 82 号离线验 G-Objaverse「整段环绕 vs 1/4 弧线」问题（E6-2 §1.4 ⑧） |
| 渲染深度（路线 E） | **仅 target 视角留候选** | §1.7 表 B 已校准：输入视角否，target 视角是例外（target 无 dist，渲染深度是其唯一深度通道） |
| GradSplat / ReSplat / DensiTok / PixGR（§13.6） | **不做** | 需新模块，与「配方」正交；GradSplat 的「摊销差距在形状不在中心」记入诊断结论 |
| 路线 H 的纯 loss 部分（DepthSplat ∂x,∂y） | 同靶子 ② → E6-3 | 只否掉「换结构」，不否思想（§13.7 已校准） |

### 14.4 E6-3 的设计要点（建议）

- **启动条件**：E6-2 闸门 1 通过（`depth_mae_m` 趋势走平 / 达到预期）——否则是在错误深度上做平滑
- **规模**：5K 冒烟（基线 = A 段 ckpt 续 5K，`pixel_l1` 对照）→ 过则 60K（8 卡约 8 h）
- **权重标定**：β 按梯度范数定（与 `DEPTH_W` 同款，先 200 步探针），**不能照搬 DepthSplat 的 20**
  （它作用在逆深度空间，E6 的 `dist` 不是逆深度，量级不可比 —— §1.7 表 A 的四层差异）
- **判据**：`depth_mae_m` 不劣于 `pixel_l1`；91 号跨视角一致性更好；self PSNR 不劣 0.3 dB；
  floater 占比不反弹（平滑项会把 floater 与「错误但平滑」的区域一起抹掉）
- **风险**：平滑项对细长物体不利（E6 §11.2「细长物体消失」机制），需 24/93 号可视化确认

### 14.5 一句话收束

**七个靶子里只有一个值得新开臂（② → E6-3），其余六个要么已覆盖、要么结构不可移植、要么该转别的编号。**
**若 E6-2 重演 E6-1 的「几何 −33% 但 PSNR +0.09」，不要再开 E6-5 调深度权重** ——
那是三轴里只打了一个靶子的天花板（§13.8）。转表征轴（E8-2 gpp4 / E9-1），比继续在深度监督上加码更根本。
