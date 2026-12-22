# E6-chamfer：把 PM-Loss 的「3D 最近邻」机制落到 E6 深度监督的实验方案

> 用途：交给 codex 做实现与可行性分析。本文档所有数字均标注来源，可回原文核对；
> 不确定处标【待核实】。**结论先行，推导在后。**
>
> 撰写日期：2026-12-22
> 关联文档：`ABLATION_448_P8_GPP64_DEPTH_SUPERVISION.md`（E6，本文在其 §11.3 B 类基础上细化）
> 论文来源：arXiv 2506.05327v1（PM-Loss，3DV 2026），
> 笔记 `C:/code/media_paper/3D-20250605-PM-Loss.html`

---

## 0. 一句话结论

**不要搬 PM-Loss 的方法，搬它的「3D 最近邻重新匹配」机制。**

E6 已有 Hypersim 合成 GT 深度（比 PM-Loss 用的 VGGT 伪真值强得多），所以 PM-Loss 的两个核心组件
——点图伪真值、Umeyama 对齐——在 E6 上都是**降级或无用**。唯一有价值的是它的匹配方式：

> 论文 §3.2 原文：*"A key insight of our proposed PM-Loss is to re-compute the nearest neighbors
> in 3D space for supervision, rather than directly relying on the natural one-to-one pixel
> correspondence, which degenerates to a depth loss."*

E6 当前用的是**逐像素 L1**（`dist_err = |dist_map − gt_depth| / max_dist`），正是论文明确论证会
「退化成 2D 深度损失」的那种形式。本方案把它换成**「GT 深度反投影成全局点云 + 单向 Chamfer」**，
预期解决 E6 的三个已知问题：细长物体消失（§11.2）、target 视角无监督通道（§3.1b）、
dist 的 sigmoid 低斜率区（§3.3）。

---

## 1. 背景：E6 当前状态（截至 2026-12-22）

### 1.1 E6 是什么

在 2Xplat（448² / patch_size=8 / gaussians_per_patch=64）上，把 Hypersim 的 GT 深度作为**训练期
损失**监督 `dist`（沿输入视角射线的距离），**推理零改动**。

- 训练硬件：**黄区 B200，4 卡 × batch_size_per_gpu=2 = 有效 batch 8**（不是 3090；3090 只跑推理/评测）
- 起点：E3 C80K 暖启（只载 model）
- 配方：lr 1e-5 / warmup 2000 / cosine horizon=stop=120K / `DEPTH_W=1000` / opacity_bias +4
- 数据：纯 Hypersim（E6-pure）→ 已转混合臂 E6-mix（DL3DV 7,880 行 + Hypersim 395 行×20 = 15,780 行，
  Hypersim 占比 0.501）
- 深度语义：Hypersim `depth_meters.hdf5` = **RAY_DISTANCE（到光心欧氏距离，非 z-depth）**，
  2026-12-16 黄区实测确认（84 号 VERDICT WARN，6/7 PASS），与 `dist` **天然同构、零换算**
- 视角：10 输入 uniform + 10 target random
- 每视角高斯数：**200,704 = 56² token × 8² 像素/token**，即**每像素 1 个高斯**

### 1.2 E6 当前损失实现（逐字，来自 §3.2）

```python
# dist_map: (b, v, h, w)，实现上从 gaussians.xyz 反推 ‖xyz − 光心‖
# gt_depth: 同形状，米制 GT × 同一 scale_f（归一化场景单位）；valid: 同形状 0/1
# 归一化（决策 8）：两边同除 max_dist，dist_norm ∈ (0,1)
valid = depth_valid & (gt_depth > 0) & torch.isfinite(gt_depth)
# Hypersim 窗户/天空处 GT 为 NaN；NaN*0 仍是 NaN，必须先清零
gt_depth = torch.nan_to_num(gt_depth, nan=0.0, posinf=0.0, neginf=0.0)
dist_err = torch.abs(dist_map - gt_depth) / max_dist   # 归一化 L1
depth_loss = (dist_err * valid).sum() / valid.sum().clamp(min=1)
```

关键实现细节（§3.4）：**模型侧不改官方 model.py**，走 finesplat 子类
`12d_register_depth_supervision_model.py` 的 `DepthSupervisedTwoExpert(KnownCameraTwoExpert)`；
`dist` 不从 `predict_gaussians` 往外传，而是在 loss 处从 xyz 反推：
`xyz = ray_o + dist·ray_d`，`ray_d` 是单位向量（model.py:618-621），
所以 `dist = ‖xyz − 光心‖` **精确成立**，梯度链与直接取 dist 相同。

`max_dist = 500.0`（`exp448_p8_gpp64_2xplat.yaml:114`）。
`valid` 掩码含**深度不连续处单侧腐蚀 1 px**（2026-12-18 由双侧 2 px 改单侧，
`data.depth_erode_px` 默认 1）。

### 1.3 E6 已实测的结果（E6-pure D40K，2026-12-18 黄区，§7）

| 指标 | B（E3 C80K） | D40K | 判读 |
|---|---|---|---|
| Hypersim 输入视角深度 MAE | 1.38 m | 0.62 m（−55%） | 被监督视角学到了 |
| Hypersim **target 渲染深度 MAE** | 1.53 m | 1.03 m（**−33%**） | 未监督视角同步改善 → 命题 A 成立 |
| target 近/中/远三档 | — | −29% / −34% / −34% | 三档同步 → σ′ 不平衡未成瓶颈 |
| target floater 占比 | 33% | 23% | floater 减少 |
| δ<1.25 | 0.77 | 0.85 | — |
| Hypersim target PSNR | 19.72 | 19.80（+0.09） | **命题 B 不成立**：几何收益未转化为渲染 |
| DL3DV 跨视角一致性 AbsRel | 0.31 | 0.21（**−32%**） | 几何改善迁移到真实数据 |
| DL3DV PSNR | 24.85 | 22.25（**−2.60 dB**） | 外观遗忘 → 已转混合臂 |

**E6-pure 结论**：深度监督能修几何（含未见视角、跨域一致性），但纯 Hypersim 续训以 2.6 dB 的 DL3DV
渲染为代价，且 Hypersim 上几何收益也未转化成 PSNR。已保留 D40K/D80K ckpt 作记录，停掉该 run，
转混合臂 E6-mix。E6-mix2（120K，单侧腐蚀 1 px）海思 34 例结果 2026-12-22 已入档。

### 1.4 E6 的三个已知问题

1. **细长物体消失**（§11.2）：24/93 号可视化里，测试图的细长物体（灯管等）在预测深度图中完全消失。
   机制：原双侧腐蚀下，边缘对 2 px 再经 5×5 maxpool 膨胀，**单边实际无效带 6 px**（注释写的 2 px
   低估 3 倍）；源宽 ≤10 px 的细杆（输出 ≤5.8 px）**100% 删除**，20 px 杆删 54.5%；被剔除像素中
   **83% 的深度标签其实是正确的**。改成单侧后仍腐蚀背景侧 1 px。
2. **target 视角无深度监督通道**（§3.1b 开放项）：`dist` 是逐输入视角的本征几何量，
   target 视角没有 `dist` 定义，只能靠 RGB。
3. **dist 的 sigmoid 低斜率区**（§3.3）：`dist = 500·σ(logit)`，黄区实测典型窗口 **20% 像素 d_n < 1**，
   4 条轨迹（<1%）几乎全是；已决定保持 40–75 窗口不缩短。

---

## 2. PM-Loss 的三个技术内核，逐个对 E6 的适用性

| PM-Loss 内核 | E6 是否需要 | 判断与依据 |
|---|---|---|
| **VGGT / Fast3R / DA3 点图作伪真值** | ❌ 不需要 | E6 有 Hypersim V-Ray 合成 GT（`depth_meters` = RAY_DISTANCE，零换算）。用弱先验（点图）替换强 GT 是**降级**。且论文附录 Figure A 自己展示了点图错误会经 loss 传导进高斯 |
| **Umeyama 闭式对齐** | ❌ 不需要 | Umeyama 存在的唯一理由是「点图模型隐含粗位姿，与数据集位姿错位」（论文 §3.2）。E6 用同一套 GT 内外参反投影，**没有错位可对齐**。论文 Table 6：Umeyama 0.9 ms vs ICP 238.3 ms（快 265×）——但 E6 根本不需要这一步 |
| **3D 最近邻重新匹配** | ✅ **唯一有价值** | 论文 Table 3（DTU, 2-view）：3D "nearest-neighbors" chamfer 的 Overall Med. **0.106** vs 2D "one-to-one" depth loss **0.114**；Acc Mean 0.232 vs 0.254（−8.7%）。6 项指标中 5 项改善 |

**为什么 3D 最近邻能绕开 E6 的掩码困境**：

逐像素 L1 要求「这个像素的 dist 必须等于这个像素的 GT 深度」，所以边缘混合像素（RGB 被 LANCZOS
混色、深度被 NEAREST 取单一值）**必须靠腐蚀掩码剔除**，否则标签语义错配。这就是 §11.2 细杆消失的根源。

3D 最近邻只要求「这个高斯中心离 GT 表面点云最近」——一个边缘像素的高斯**匹配到隔壁像素的 GT 点
也完全合法**，因为它在 3D 里确实离那个表面最近。**语义错配问题从「要判断像素该不该掩」变成
「不需要判断」**。

---

## 3. E6-chamfer 方案设计

### 3.1 核心改动

**只改匹配方式，不引入点图模型、不改归一化、不改网络。**

```
当前（E6）：
  高斯中心 xyz ──→ 反推 dist = ‖xyz − 光心‖ ──→ 逐像素 L1 vs gt_depth[同像素] ──→ × valid 掩码

改成（E6-chamfer）：
  高斯中心 xyz ──────────────────────────────→ 单向 Chamfer vs GT 点云 ──→ 无需像素掩码
  gt_depth[输入视角] + GT 内外参 ──→ 反投影成世界系点云 ──┘
```

### 3.2 GT 点云怎么构造

对每个样本的每个**输入视角** $j$、每个有效像素 $(u,v)$：

$$\mathbf{p}_{j,u,v}^{\text{GT}} = \mathbf{o}_j + d_{j,u,v}^{\text{GT}}\cdot \mathbf{r}_{j,u,v}$$

其中：
- $d^{\text{GT}}_{j,u,v}$ = Hypersim `depth_meters`（RAY_DISTANCE）× `scale_f`（与 E6 现有一致，
  归一化场景单位）
- $\mathbf{o}_j$ = 该视角光心（世界系，2Xplat 归一化后的 `input_c2ws`）
- $\mathbf{r}_{j,u,v}$ = 单位射线方向，由该视角归一化后的内参 + `xy_ray` 网格算出
  （与模型 `model.py:618-621` 的 `rayd_gs` 同源，保证与 xyz 的构造口径一致）

有效点条件（沿用 E6 现有判据，去掉腐蚀）：
`depth_valid & (gt_depth > 0) & isfinite(gt_depth) & (gt_depth < 0.95·max_dist)`

> ⚠️ 保留 `gt_depth < 0.95·max_dist` 上限（E6 §3.3 已定：GT ≥ 0.95·max_dist 的像素判无效，
> 默认窗口最坏 493.5 也贴上限）。
> ⚠️ **去掉深度不连续处的腐蚀**（`depth_erode_px` 置 0）——这正是本方案要验证的核心。
> ⚠️ `torch.nan_to_num` 必须保留：Hypersim 窗户/天空处 GT 为 NaN，`NaN*0` 仍是 NaN。

### 3.3 损失定义

**单向 Chamfer（从预测高斯中心指向 GT 点云）**，平方 L2，与 PM-Loss 式 8 一致：

$$L_{\text{chamfer}} = \frac{1}{N}\sum_{\mu \in X_{\text{pred}}}\ \min_{p \in X_{\text{GT}}}\ \|\mu - p\|_2^2$$

- **单向**：只从预测指向参考（PM-Loss 原版设计，`single_directional=True`）。
  理由：双向会给「高斯缺失/多出」加约束，可能与 RGB loss 的 opacity 需求打架。
  **第一轮只做单向**，双向作为后续可选消融。
- **平方 L2**：与 PM-Loss 一致（`norm=2`）。
- **不引入 Umeyama**：GT 点云与预测高斯已在同一世界系（同一套归一化后的位姿）。

**归一化口径的关键决策（需要 codex 评估）**：

E6 现用 `dist_err / max_dist`（÷500），PM-Loss 用原始平方距离（米²/归一化单位²）。
两者量级差 2–3 个数量级。**建议沿用 E6 的 `/ max_dist` 归一化框架**，把 Chamfer 距离也除以
`max_dist`（一次，不是平方），理由：
1. 保持与 E6 现有 weight 体系可比（`DEPTH_W=1000` 的推导基于归一化 L1）
2. 避免重新标定 weight

> ⚠️ **但这会改变梯度量级**：L2 平方 vs L1 线性的梯度行为不同（离群点梯度线性增长 vs 常数）。
> **weight 必须重新按梯度范数标定**，不能直接沿用 `DEPTH_W=1000`。
> 冒烟时用 `HISI_B200_DEPTH_GRAD_LOG=N` 打印 l2/chamfer 对 xyz 的梯度范数，
> 取让 chamfer 梯度 ≈ RGB 梯度 0.1–0.4 倍的 weight（与 E6 §3.3 的标定方法一致）。

### 3.4 监督范围：这是本方案相对 E6 的最大增量

| | E6（逐像素 L1） | E6-chamfer |
|---|---|---|
| 输入视角高斯 | ✅ 监督 | ✅ 监督 |
| **target 视角高斯** | ❌ 无通道（`dist` 只对输入视角有定义） | ✅ **可监督**（GT 点云是全局的，不分输入/target） |
| 边缘混合像素 | ⚠️ 需腐蚀掩码剔除 | ✅ 无需掩码 |
| 细长物体 | ❌ 腐蚀后消失 | ✅ 预期保留 |

**target 视角可监督是重要增量**：E6 §7 的「命题 A」核心证据是 target 渲染深度 MAE（未监督视角的
真 3D 一致性），E6-pure D40K 实测 −33%。如果 target 高斯也能被 GT 点云约束，这条证据链会更直接。

> ⚠️ **【待核实】** target 视角高斯的 `xyz` 语义是否与输入视角一致。E6 走 offset 分支
> （`image_offset_layout = bool(gaussians_per_patch)`，model.py:772，gpp=64 → True），
> offset 分支的 `_compute_offset_rays`（model.py:580-621）含 **sub-cell 偏移**。
> 需确认 target 视角高斯的 xyz 是否也按 `ray_o + dist·ray_d` 构造、sub-cell 偏移是否影响
> 「高斯中心应落在 GT 表面上」这个假设。**这一条不核实清楚，target 监督不能开。**

### 3.5 改动清单（最小侵入）

| 层 | 文件 | 改动 |
|---|---|---|
| 数据 | 补丁 `patches/2xplat_exp448_depth_supervision.patch` | **无需改动**。GT 点云在 loss 处由 `input_depth` + 归一化后的 `input_c2ws`/内参现算 |
| 模型 | `finesplat/12d_register_depth_supervision_model.py` | 在 `DepthSupervisedTwoExpert` 里新增 `chamfer_depth_supervision()`；`recover_dist_map` 保留（评测仍需 dist MAE）；**保留逐像素 L1 的开关**，用于 A/B |
| 配置 | `configs/stage1/exp448_p8_gpp64_depth_supervision.yaml` | 新增 `data.depth_match_mode: pixel_l1 \| chamfer_3d`（默认 `pixel_l1` 保持现状）、`data.depth_erode_px: 0`（chamfer 模式下）、`training.depth_chamfer_weight` |
| 自检 | `01g_check_exp448_2xplat_config.py` | 新增两键成对断言（沿用 §3.4 的 12.6 节模式） |

> ⚠️ 遵循 E6 §3.4 的既有分工：**官方 2Xplat 仓只改数据路径，模型侧走 finesplat 子类**。
> 本方案**不需要新的数据补丁**（GT 点云由已有 `input_depth` 现算），这是它相对 E6 的一个工程优势。

---

## 4. 成本核算（全部可回原文核对）

### 4.1 点数

| 项 | 值 | 来源 |
|---|---|---|
| 每视角高斯 @448² | 200,704 = 56² × 64 | `ABLATION_448_P8_GPP64.md:1011` |
| 10 输入视角 | **2,007,040** 点 | 200,704 × 10 |
| 10 输入 + 10 target | **4,014,080** 点 | 200,704 × 20 |
| PM-Loss 论文基线 | 458,752 点（4 视角 × 256×448） | 论文 §4.2 |

### 4.2 耗时（线性外推，**需冒烟实测**）

PM-Loss Table 5：458,752 点下 Umeyama 0.9 ms + Chamfer 64.1 ms = **65.0 ms/step**
（Chamfer 占 98.6%）。

| 配置 | 点数 | 相对基线 | Chamfer 外推 | 对称 Chamfer |
|---|---|---|---|---|
| PM-Loss 论文 | 458,752 | 1.00× | 64.1 ms | — |
| E6-chamfer（仅输入视角） | 2,007,040 | 4.38× | **~280 ms** | ~560 ms |
| E6-chamfer（输入+target） | 4,014,080 | 8.75× | **~561 ms** | ~1122 ms |

> ⚠️ **【待核实】** E6/E3 的实际步速未在文档中给出精确值。`ABLATION_448_P8_GPP64.md` 里的
> 「123–134 s/step」是 **E2E 口径**（含 Stage-2），不是 E3/E6 的 Stage-1 步速。
> **280–561 ms/step 占单步多少比例必须冒烟实测**，不能凭外推判断可接受性。

### 4.3 显存

| 项 | 值 | 来源 |
|---|---|---|
| B200 显存 | 192 GB/卡 | `ABLATION_448_P8_GPP64.md:1011` |
| E3 batch 2 实测峰值 | **131.6 GiB**（dmon `fb` 列，卡 1） | 同上 |
| 余量 | ~60 GB | 192 − 131.6 |
| PM-Loss 离线点图档 | +0.96 GB @ ~4×10⁶ 点 | 论文 Table B |
| E6-chamfer 预期 | **< 0.96 GB**（2×10⁶ 点，且不引入 VGGT） | 外推 |

**结论：显存不是瓶颈。**

> ⚠️ **纠正 E6 文档 §11.3 的一处口径错误**：该处写「PM-Loss 显存 51.79→57.88 GB（+6.1），
> E6 推理 22 GB / 3090 是 24 GB → 直接 OOM」。这是**拿 PM-Loss 的训练显存（A100）与 E6 的推理显存
> （3090）相比**，两者口径不同。E6 训练在**黄区 B200（192 GB/卡）**，E3 实测峰值 131.6 GiB，
> 有约 60 GB 余量。且 PM-Loss 的 +6.09 GB 里**大头是 VGGT-1B 常驻**（离线点图档只 +0.96 GB），
> E6-chamfer 不引入点图模型，这部分根本不存在。
> **结论方向仍对**（E6 不该用在线点图），但「直接 OOM」的推论不成立。

### 4.4 其他需订正的数字

E6 文档 §11.3 写「Umeyama 0.9 ms 对比 ICP 250 ms，快 278×」。
论文 Table 6 实为 **ICP 238.3 ms → 265×**（238.3 / 0.9 = 264.8）。

---

## 5. 实验设计

### 5.1 臂设置（单变量纪律）

| 臂 | 起点 | 匹配方式 | 腐蚀 | 监督范围 | 用途 |
|---|---|---|---|---|---|
| **E6**（已有） | E3 C80K | 逐像素 L1 | 单侧 1 px | 仅输入视角 | 参照（E6-mix 120K 已有结果） |
| **E6-chamfer** | E3 C80K | 单向 Chamfer | **0 px** | 仅输入视角 | **主臂**：3D 匹配 vs 逐像素匹配（单变量） |
| E6-chamfer-tgt（可选） | E3 C80K | 单向 Chamfer | 0 px | 输入 **+ target** | 验证 §3.4 的 target 增量 |

**归因口径（诚实写明）**：
- E6-chamfer − E6 = **「3D 匹配 vs 逐像素匹配」单变量**（都不引入点图模型、不改归一化、不改网络）
- 这个归因比 E6-pure − E3 干净得多（后者混了「换数据」+「深度梯度挤占外观」）
- 但仍需注意：E6-chamfer 同时把腐蚀从 1 px 改成 0 px，**这是第二个变量**。
  若要严格单变量，需补一臂「逐像素 L1 + 腐蚀 0 px」——但该臂会因标签语义错配而**预期更差**，
  建议作为**诊断对照**而非主对照。

### 5.2 判据（沿用 E6 §7 的判读纪律）

E6 要证两个命题：**A「几何更接近真值」**、**B「几何更好 → 渲染更好」**。PSNR 只回答 B；A 由 90/91 号回答。

**主判据（命题 A，90 号 Hypersim test 31 场景 × 2 窗口，B vs D 并排）**：

| 指标 | E6-mix 基线 | E6-chamfer 目标 | 说明 |
|---|---|---|---|
| ① 输入视角 dist MAE | 需实测（E6-pure D40K 为 0.62 m） | 不劣于 E6 | 机制验证 |
| ② **target 渲染深度 MAE** | 需实测（E6-pure D40K 为 1.03 m，−33%） | **优于 E6** | 未监督视角 = 真 3D 一致性，**命题 A 核心证据** |
| ③ floater 占比 | 需实测（E6-pure D40K 为 23%） | 不劣于 E6 | 偏离 GT 表面 >max(0.5 m, 10%) |
| ④ dist 分布 | 71 号 hook | 与 E3 C80K 对照 | — |

**次判据（命题 B）**：DL3DV heldout PSNR（17 号 A/B/C 同款 20 场景，seed=777）D40K/D80K/D120K 三点曲线。

**关键的可证伪预测（本方案最重要的单点）**：

> **细长物体是否还消失。**
> E6 §11.2 记录：24/93 号可视化里测试图的灯管等细长物体在预测深度图中完全消失。
> 如果换成 3D 匹配 + 腐蚀 0 px 后**仍消失**，说明问题不在掩码而在别处
> （可能是 RGB 对细结构本来就模糊、或渲染端 alpha 加权混合），**本方案的核心假设被证伪**。
> 这一条应在冒烟后立即用 24/93 号可视化检查，不要等全量跑完。

### 5.3 冒烟计划

1. **本机自检**（无 GPU 也能做）：`12d` 的 CPU 自检扩展——构造 mock xyz / gt_depth / 位姿，
   验证 GT 点云反投影正确性（与 `recover_dist_map` 反推的 dist 一致性对拍）、Chamfer 形状、NaN 处理。
2. **黄区 200 步短冒烟**（与 E6 §3.3 同款）：
   - 打印 `‖∂chamfer/∂xyz‖` 与 `‖∂l2/∂xyz‖` 的梯度范数比（`HISI_B200_DEPTH_GRAD_LOG=N`）
   - **据此定 weight**（取 chamfer 梯度 ≈ RGB 梯度 0.1–0.4 倍）
   - 记录 **s/step 与峰值显存**（填补 §4.2 的【待核实】）
3. **24/93 号可视化检查细长物体**（§5.2 的可证伪预测）
4. 通过后跑 5K → 40K，与 E6-mix 同口径对比。

### 5.4 失败形态与退路

| 失败形态 | 诊断 | 退路 |
|---|---|---|
| 细长物体仍消失 | 掩码不是根因（RGB 模糊 / alpha 混合） | 本方案核心假设证伪；回到 §11.2 的 RGB 混合度掩码路线 |
| 输入 MAE 降但 target 不降 | 学成逐视角回归，未获得 3D 一致性 | 检查 GT 点云是否覆盖 target 可见区域；考虑双向 Chamfer |
| Chamfer 梯度量级失控 | weight 未标定 / 平方 L2 离群点梯度线性增长 | 改 Smooth-L1 形式的 Chamfer（对小误差线性衰减），或 `ignore_large_loss` 阈值 |
| s/step 增量不可接受 | 280–561 ms 占比过高 | ① 只监督输入视角（省一半）；② 邻域窗口搜索（限制在同视角 ±k 像素，利用 E6 的逐像素对应关系加速） |
| DL3DV PSNR 明显掉 | 与 E6-pure 同款遗忘风险 | 转混合臂（已有 E6-mix 配方可直接复用） |

---

## 6. 明确不做的事

| 项 | 理由 |
|---|---|
| ❌ 引入 VGGT / Fast3R / DA3 点图作伪真值 | E6 有 Hypersim 合成 GT，用弱先验替换强 GT 是降级 |
| ❌ 引入 Umeyama 对齐 | 没有位姿错位可对齐（GT 点云与预测高斯同一套归一化位姿） |
| ❌ 照搬 PM-Loss 的 λ_PM = 0.005 | 论文分母是 3D 平方距离，E6 分母是 max_dist=500，差 2–3 个数量级；weight 必须按梯度范数重新标定 |
| ❌ 双向 Chamfer（第一轮） | 可能与 RGB loss 的 opacity 需求打架；作为后续可选消融 |
| ❌ 改 `dist = depth.sigmoid() * max_dist` 公式 | E6 §3.1 已定：动了会破坏与迁移 ckpt 的兼容 |
| ❌ 改 `max_dist` / 归一化 / 数据窗口 | E6 §3.3 已定：保持 40–75，避免破坏暖启 |

---

## 7. 需要 codex 重点分析的问题

1. **【最高优先级】§3.4 的 target 视角 xyz 语义**：offset 分支 `_compute_offset_rays`
   （model.py:580-621）含 sub-cell 偏移，target 视角高斯的 xyz 是否也按 `ray_o + dist·ray_d` 构造？
   sub-cell 偏移是否影响「高斯中心应落在 GT 表面上」这个假设？**这一条决定 target 监督能否开。**
2. **§3.3 的归一化与 weight**：Chamfer 距离除以 `max_dist`（一次）后，梯度量级与逐像素 L1 的
   差异有多大？平方 L2 的离群点梯度线性增长是否需要 `ignore_large_loss` 之类的保护？
3. **§4.2 的耗时**：280 ms（仅输入）/ 561 ms（输入+target）在 2×10⁶ / 4×10⁶ 点规模下是否准确？
   PyTorch3D 的 `chamfer_distance` 在这个规模会不会比线性外推更差（分块/KD-tree 开销）？
   有没有更快的替代（体素哈希、均匀网格、或利用 E6 逐像素对应关系做邻域窗口搜索）？
4. **§3.2 的 GT 点云构造**：`xy_ray` 网格与归一化后内参的组合是否与模型 `rayd_gs`
   （model.py:618-621）严格同源？任何口径不一致都会引入系统性偏差。
5. **§5.1 的变量数**：腐蚀 1px→0px 是第二个变量，是否值得补「逐像素 L1 + 腐蚀 0 px」诊断臂？
   该臂预期更差（标签语义错配），是否仍有归因价值？
6. **显存**：Chamfer 在 4×10⁶ 点（输入+target）的中间张量峰值是多少？
   `batch_size_per_gpu=2` 下是否需要分块？

---

## 8. 附：PM-Loss 论文关键数字速查（全部可回原文核对）

| 项 | 值 | 出处 |
|---|---|---|
| 主表 DL3DV 外推 DepthSplat+PM | 20.77 PSNR（基线 18.46，+2.31） | Table 1 |
| 主表 RE10K 外推 DepthSplat+PM | 22.48 PSNR（基线 20.43，+2.05） | Table 1 |
| **内插设置增益（重要）** | DepthSplat +0.81 / MVSplat +0.22 dB | 附录 Table A |
| 3D NN vs 2D 逐像素（DTU 2-view） | Overall Med. 0.106 vs 0.114；Acc Mean 0.232 vs 0.254 | Table 3 |
| 耗时分解 @458,752 点 | Umeyama 0.9 ms + Chamfer 64.1 ms = 65.0 ms | Table 5 |
| 对齐方法对比 | Umeyama 0.9 ms vs ICP 238.3 ms（265×） | Table 6 |
| 显存（在线 VGGT） | 51.79 → 57.88 GB（+6.09） | Table 7 / Table B |
| 显存（离线 pointmap） | 51.79 → 52.75 GB（+0.96） | Table B |
| 点图来源 VGGT vs Fast3R | 差 0.05–0.26 dB（两者相对 baseline 都 +2 dB） | Table 4 |
| λ_PM | 0.005 | `config/loss/pcd.yaml:2` |
| 推理额外开销 | 0 | 论文 §4.2 |
| 失败案例 | 点图在天空区域出错 → 传导进高斯 | 附录 Figure A |

> ⚠️ **增益预期口径**：论文的 +2 dB 是 **view extrapolation**（外推）协议；附录 Table A 的
> **内插**设置只有 +0.81 / +0.22 dB。E6 是 10 输入 uniform + 10 target random（内插），
> **增益预期应按 0.2–0.8 dB 量级估，不是 2 dB**。

---

## 9. codex 评审（2026-12-22）：三处前提更正 + 编号决定

**编号决定（峰哥 2026-12-22 讨论后）**：配比调整 + UE 人像域保留为 **E6-2**（解决 PSNR 掉点，
只改清单）；本方案作为 **E6-3**，在 E6-2 之后、以 E6-2 的数据配方为底运行，与 E6-2 对比，
**唯一变量 = 匹配方式**（`depth_match_mode: pixel_l1 | chamfer_3d`）。不与配比调整合并（否则 PSNR 回升
与几何变化都无法归因），不占用 E9（顶层编号留给新方向，Chamfer 仍是 GT 深度监督的变体）。
是否启动取决于 E6-2 结果与几何是否进入产品 KPI——Chamfer 改善几何，不解决数据域偏移导致的 PSNR 掉点。

**对本文三处前提的更正**（源码核实）：

1. **不存在 target 视角高斯，§3.4 的「target 可监督」增量不成立。** 2Xplat 的 `predict_gaussians` 只在
   10 个输入视角上运行一次，每个输入像素一个高斯（10 × 200,704 = 2,007,040，即海思 PLY 的高斯数）；
   target 视角用同一批高斯渲染。Chamfer 真正的跨视角增量是：GT 点云由全部输入视角的 GT 深度反投影而成，
   视角 j 的高斯可匹配到视角 k 的 GT 点。点数按 2M（非 4M）估，§4.2 耗时减半。
2. **Chamfer 不解决 sigmoid 低斜率区（§1.4 问题 3）**：梯度仍经 `xyz = ray_o + dist·ray_d`，
   `∂dist/∂logit = 500·σ′` 原样存在；量级仍由 weight 处理，冒烟重标。
3. **细长物体收益比 §1.4/§5.2 写的小**：引用的是旧双侧腐蚀数字；E6-mix2 已是单侧 1 px，细长物体已保留。
   E6-3 相对现状的边际收益 = 去掉背景侧 1 px 与腐蚀超参、获得跨视角匹配。可证伪预测应改为
   「去掩码后背景侧边缘与跨视角一致性是否优于 E6-mix2」（90 号 target 深度 MAE + 73c 点云），
   不再以「灯管是否消失」为判据。

**实现上的三点修改建议**：① 用 **L1 形式 Chamfer**（最近邻距离均值，不平方）——平方 L2 梯度随距离线性
增长，离群高斯主导梯度，且与 E6 的 L1 weight 体系不一致；② 匹配用 **邻域窗口（本视角 ±4–8 px）+ 5k
全局下采样候选**，暖启后高斯离正确位置通常在几个像素内，代价从数百毫秒降到毫秒级，全局候选兜底
floater；③ 腐蚀置 0，weight 按冒烟梯度范数重标。
