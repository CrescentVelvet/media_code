# ABLATION_448_P8_GPP64_DEPTH_SUPERVISION_3_CHAMFER.md — E6-3：3D 最近邻（Chamfer）深度监督（方案，2026-12-22）

> 编号：E6-1 = 混合臂（DL3DV + Hypersim 各半）；E6-2 = 降合成占比 + UE 人像域
> （`ABLATION_448_P8_GPP64_DEPTH_SUPERVISION_2.md`）；**E6-3 = 本文**。
> 定位：E6 系列内的「匹配方式」变体——数据配方沿用 E6-2，唯一变量是把逐像素深度 L1 换成
> GT 点云上的 3D 最近邻（Chamfer）监督。启动条件：E6-2 完成，且几何进入产品 KPI。
> 来源：WorkBuddy 2026-12-22 对 PM-Loss（arXiv 2506.05327v1，3DV 2026）的调研 + codex 评审更正
> （已合并；原临时文档 `E6_CHAMFER_PM_LOSS_MECHANISM.md` 已删）。文献综述见 E6 主文档 §11.3。

## 1. 一句话

**不搬 PM-Loss 的方法，搬它的「3D 最近邻重新匹配」机制。** PM-Loss 的两个核心组件——点图伪真值、
Umeyama 对齐——在 E6 上都是降级或无用（E6 有 Hypersim 米制 GT，位姿同源无需对齐）；唯一有价值的
是它对「逐像素深度损失在边缘处退化」的解法：让每个高斯在 3D 里找最近的 GT 表面点，而不是被绑定
到同一像素的深度值。论文 §3.2：*"re-compute the nearest neighbors in 3D space for supervision, rather
than directly relying on the natural one-to-one pixel correspondence, which degenerates to a depth loss."*

## 2. 对调研的三处更正（源码核实，影响设计与预期）

1. **不存在 target 视角高斯。** 2Xplat 的 `predict_gaussians` 只在 10 个输入视角上运行一次，每个输入像素
   一个高斯（10 × 200,704 = 2,007,040，即海思 PLY 的高斯数）；target 视角用同一批高斯渲染。
   Chamfer 真正的跨视角增量是：GT 点云由**全部输入视角**的 GT 深度反投影而成，视角 j 的高斯可匹配到
   视角 k 的 GT 点——逐像素 L1 做不到。点数按 2M 估，不是 4M。
2. **Chamfer 不解决 sigmoid 低斜率区。** 梯度仍经 `xyz = ray_o + dist·ray_d`，`∂dist/∂logit = 500·σ′`
   原样存在（E6 §3.3）；量级仍由 weight 处理，冒烟重标。
3. **细长物体收益相对现状有限。** E6-mix2 已是单侧 1 px 腐蚀，细长物体已保留（E6 §11.2）。E6-3 的边际
   收益 = 去掉背景侧 1 px 与腐蚀超参、获得跨视角匹配。判据改为「背景侧边缘与跨视角一致性是否优于
   E6-2」，不再以「灯管是否消失」为判据。

## 3. 机制：为什么 3D 最近邻能绕开掩码

逐像素 L1 要求「像素 (u,v) 的 dist = 像素 (u,v) 的 GT 深度」。RGB 用 LANCZOS 缩放（混合多个源像素），
深度用 NEAREST（取单一源像素），边缘像素的 RGB 是混合色、深度标签只对应其中一种成分——语义错配，
只能靠腐蚀掩码剔除，这就是 E6 §11.2 细长物体问题的根源。

3D 最近邻只要求「高斯中心离 GT 表面点云最近」：边缘像素的高斯匹配到隔壁像素的 GT 点完全合法。
**语义错配问题从「判断像素该不该掩」变成「不需要判断」**，腐蚀可置 0。

## 4. 设计（相对 E6-2 只改 loss，不改数据、归一化、网络）

### 4.1 GT 点云

对每个样本的每个输入视角 j、每个有效像素 (u,v)：`p = o_j + d_j,u,v · r_j,u,v`，其中 d = GT 深度 ×
scale_f（归一化场景单位，与 E6 一致），o_j 为归一化后的光心，r 为单位射线——**必须与模型
`_compute_offset_rays`（model.py:580-621）同源**（同一内参缩放、同一 sub-cell 网格），任何口径不一致
都会引入系统偏差。有效点判据沿用 E6：`depth_valid & gt>0 & isfinite & gt<0.95·max_dist`；
`nan_to_num` 保留（Hypersim 窗户/天空 NaN）。**去掉腐蚀**（`data.depth_erode_px: 0`）。

### 4.2 损失

**L1 形式的单向 Chamfer**：`L = (1/N) Σ_μ min_p ‖μ − p‖ / max_dist`，μ 遍历预测高斯中心，p 遍历 GT
点云；除以 `max_dist` 一次，保持与 E6 的 weight 框架可比。

- **为什么用 L1 而不是 PM-Loss 的平方 L2**：平方 L2 的梯度随距离线性增长，离群高斯（floater、暖启初期
  的错位高斯）会主导梯度；E6 现有 weight 体系基于 L1。平方 L2 作为后续可选消融。
- **单向**（预测 → GT）：双向会给「GT 点附近没有高斯」加约束，可能与 RGB loss 的 opacity 需求打架；
  第一轮只做单向。
- **weight 不沿用 1000**：匹配方式变了，梯度量级不同，按冒烟梯度范数重标
  （`HISI_B200_DEPTH_GRAD_LOG=N`，取 Chamfer 梯度 ≈ RGB 的 0.1–0.4 倍）。

### 4.3 匹配的实现：邻域窗口 + 全局候选（成本控制的关键）

全量 Chamfer 2M × 2M 不可行；PM-Loss 的 458k 点单向 Chamfer 为 64.1 ms/step（Table 5），线性外推到
2M 约 280 ms【待实测】。利用暖启后的先验（高斯通常离正确位置在几个像素内）：

- 每个高斯只在**本视角 ±k 像素（k=4–8）邻域内的 GT 点**里找最近邻——细长物体的 GT 点就在邻域里；
- 再加 **5k 个全局下采样 GT 点**作候选，兜住远离表面的 floater（局部窗口找不到时仍能被拉回）；
- 代价从数百毫秒降到毫秒级；显存增量可忽略（不引入点图模型；PM-Loss 离线点图档 +0.96 GB 是 4M 点
  的开销，E6 训练峰值 131.6 GiB / 192 GB 有余量）。

### 4.4 改动清单（沿用 E6 分工：官方仓只改数据路径，模型侧走 finesplat 子类）

| 层 | 文件 | 改动 |
|---|---|---|
| 模型 | `finesplat/12d_register_depth_supervision_model.py` | 新增 `chamfer_depth_supervision()`；`recover_dist_map` 保留（评测仍需 dist MAE）；`depth_match_mode` 开关保留 pixel_l1 |
| 配置 | `configs/stage1/exp448_p8_gpp64_depth_supervision.yaml` | `data.depth_match_mode: pixel_l1 \| chamfer_3d`（默认 pixel_l1）；chamfer 模式下 `depth_erode_px: 0`；`training.depth_chamfer_weight` |
| 自检 | 12d 自检 | 新增：单高斯解析用例（已知偏移 → 最近邻距离精确）、GT 点云与 `recover_dist_map` 的口径对拍、NaN 处理 |
| 断言 | `01g_check_exp448_2xplat_config.py` | 两键成对断言（12.6 同款） |
| 数据补丁 | — | **无需改动**（GT 点云由已有 `input_depth` + 位姿现算） |

## 5. 实验设计

| 臂 | 数据 | 匹配 | 腐蚀 | 用途 |
|---|---|---|---|---|
| E6-2 | DL3DV 50 / Hypersim 25 / UE 25 | 逐像素 L1 | 单侧 1 px | 参照 |
| **E6-3** | 同 E6-2 | L1-Chamfer（邻域 + 全局候选） | 0 | **主臂**：匹配方式单变量 |
| E6-3-tgt（可选） | 同 | 双向 Chamfer | 0 | 检验 coverage 项是否有益 |

归因：E6-3 − E6-2 = 匹配方式（含腐蚀 0）。严格说腐蚀 1→0 是第二个变量，但 Chamfer 下腐蚀本就不需要，
把它视为匹配方式的一部分；「逐像素 L1 + 腐蚀 0」预期因标签错配更差，只作诊断对照。

### 5.1 判据（沿用 E6 §7：A 几何 / B 渲染分开）

| 指标 | 口径 | 目标 |
|---|---|---|
| **target 渲染深度 MAE**（90 号，Hypersim test 有 GT） | B / E6-2 / E6-3 并排 | E6-3 优于 E6-2（命题 A 核心证据） |
| 输入视角 dist MAE | 同上 | 不劣于 E6-2 |
| floater 占比 / 背景侧边缘误差 | 90 号 | 不劣于 E6-2 |
| DL3DV 跨视角一致性 | 91 号 | 优于 E6-2 |
| 73c 点云对比（34 例） | 定性 | 背景侧边缘更干净、细长物体结构保持 |
| DL3DV heldout / 海思 34 例 PSNR | 17 号 / 43–62b | 只报告；E6-3 不以 PSNR 为目标（E6 §7 原因 B） |

### 5.2 可证伪预测

E6-3 相对 E6-2 在 **target 深度 MAE 与背景侧边缘**上应有可测改善。若两者持平，说明跨视角匹配与去掩码
没有带来额外几何收益，Chamfer 路线对 E6 关闭，回到 §11.2 的 RGB 混合度掩码。

### 5.3 冒烟

1. 本机 CPU 自检（解析用例 + 口径对拍）。
2. 黄区 200 步短冒烟：`‖∂chamfer/∂xyz‖ / ‖∂l2/∂xyz‖` 定 weight；记录 s/step 与峰值显存（填补 §4.3【待实测】）。
3. 73c 可视化看背景侧边缘与细长物体。
4. 通过后 5K → 40K，与 E6-2 同口径对比。

### 5.4 失败形态与退路

| 失败形态 | 诊断 | 退路 |
|---|---|---|
| target 深度 MAE 与 E6-2 持平 | 跨视角匹配无额外收益 | Chamfer 路线关闭 |
| 输入 MAE 降、target 不降 | 仍学成逐视角回归 | 检查全局候选是否生效；试双向 Chamfer |
| 梯度失控 / NaN | 离群高斯、NaN 点 | 全局候选截断、`ignore_large_loss` |
| s/step 增量不可接受 | 邻域窗口过大 | 缩小 k；下采样预测点 |
| DL3DV PSNR 明显掉 | 遗忘 | 配方已含 DL3DV/UE，若仍掉则降 weight |

## 6. 明确不做

点图伪真值；Umeyama；照搬 λ_PM=0.005（分母量级差 2–3 个数量级）；第一轮双向 Chamfer；
改 `dist = sigmoid·max_dist`（破坏暖启）；改 max_dist / 归一化 / 数据窗口（E6 §3.3）。

## 7. 论文数字速查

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
