# ABLATION_448_P8_GPP64_DEPTH_SUPERVISION.md — GT 深度监督消融方案（E6）

> 立项 2026-12-14，**原编号 E5，2026-12-15 改名 E6**：`ABLATION_448_P8_GPP64_CASCADE.md`
> （级联架构，2026-12-15 立项）已占用 E5。承接 `ABLATION_448_P8_GPP64.md`（第一轮改线）、
> `ABLATION_448_P8_GPP64_NEXT_ROUND.md`（E3 已闭合）。与 `ABLATION_448_P8_GPP64_DEPTH3X.md`
> （E4，网络层数加深）是**并行方向**，测试有效果后合并。
> 结论先行，推导在后。所有数字可回原文核对；不确定处标【待核实】。
>
> ⚠️ **命名区分**：本文的「深度监督」= **GT depth supervision**（训练期 depth loss，推理零
> 改动）；`DEPTH3X` = **网络层数加深×3**（depth 指 transformer depth）。两者无关，文档与
> commit 里不得混用「深度」一词不加限定。2026-12-17 由「深度注入」更名：本仓「注入」指把
> 特征喂进网络（如 vggt_human 06e 近景注入），与本文机制不符，且掩盖了「推理零改动」的卖点。
>
> ⚠️ **臂命名**：原型方案的三臂叫 B1/B2/B3，先改 D 前缀（D=Depth arms）避免与
> 17 号评测 A/B/C 混淆；2026-12-14 晚峰哥决策**砍三臂只跑单臂 D2**；2026-12-17 定
> D1 / D3（像素置换）都不跑，参照 = E3 C80K（§5）。
>
> 机制原型：`mvp/DEPTH_EXPERIMENT.md`（v2，2026-12-08）——「深度不进输入、不进网络结构，
> 只在训练期作为一项损失作用在 `dist` 上；无深度样本用掩码跳过」。本文是该机制在
> 2Xplat（448²/p8/gpp64）上的平移，§3.1 的差异表已逐条核实源码。

---

## 1. 背景与动机

> 三代关系一页看懂（E6 → E6-1 → E6-2）见 `ABLATION_448_P8_GPP64_DEPTH_SUPERVISION_2.md` §0。

E3（lr 1e-5 + warmup 2000 + random target，85K 全程跑完）已闭合（来源：黄区手动执行
2026-12-14，AI 未复核机器状态）：**PSNR 不降、FLOPs = 基线 A（224²/p4/gpp4）的 21%**
【待核实：精确值从 17 号报告提取】。**C10K/C40K/C80K 三点对比 C80K 最佳**（峰哥确认
2026-12-14 晚），E6 起点据此固定。backbone（448²/p8/gpp64）定点。

峰哥定的并行路线：

| 方向 | 方案文档 | 改动 | FLOPs 影响 | 状态 |
|---|---|---|---|---|
| **E4** 层数加深 | `ABLATION_448_P8_GPP64_DEPTH3X.md` | 6/12/24 = 42 层，从头 120K | 涨 ≈63%【推导值】仍低于 A | 方案已定，未跑 |
| **E6** 深度监督（本文） | 本文 | 训练期 depth loss，推理零改动 | **保持 21% 不变** | 方案阶段 |

**合并卖点**：E4 涨 FLOPs 换几何上限，E6 零 FLOPs 成本加几何锚——两者互补，
合并后 FLOPs 介于 21%–63% 之间，由合并时的产品预算决定。

---

## 2. grill-me 焊死的决策（2026-12-14 会话）

| # | 分支 | 结论 | 理由 |
|---|---|---|---|
| 1 | **定位** | 并行改进臂：验证「GT 深度能否在 E3 backbone 上再提升几何」 | E3 已闭合但有提升空间；深度 GT 是比 random target 更强的几何锚 |
| 2 | **与 E3 关系** | 基于 **E3 C80K ckpt 暖启**（峰哥确认 C80K 为 C10K/C40K/C80K 三点最佳） | 不改结构 → 第 0 步与 E3 逐位等价（`depth_loss_weight=0` sanity check 可证） |
| 3 | **步数与 schedule**（2026-12-17 定稿：与 E5 同款） | **C80K 暖启 → 再训 120K 个新 step**：只载 model 权重（`reset_training_state: true` + `MIG_CKPT`，**不恢复 optimizer/EMA/step**）→ step 从 0 重新计 → warmup 2000 → cosine horizon 120K → lr 1e-5。lr 曲线与 E5（同为 C80K 暖启 120K）**完全相同**，E5/E6 可直接对比 | 与 E5 对齐是首要目的。与 E4（from scratch）相比差别有**两项**：初始化 + depth loss，不是单变量，不做 E4↔E6 的直接归因。具体 lr 曲线与验证点见 §6 |
| 4 | **数据集**（2026-12-16 定；12-17 路径改名） | **已定：Hypersim**（Apple, ICCV 2021，V-Ray 合成室内，74,619 帧 / 461 场景），黄区 `~/w00950754/dataset/Hypersim_incomplete`（314 残缺版先用；完整版下载中约一周，缺的 143 场景暂不补） | §4.1 官方说法【文档】已核实；84 号检验 + 21 号薄壳验收闭环（§4.0）；BEDLAM 留作备选 |
| 5 | **混合比例**（2026-12-17 定） | **不混合**：E6 单臂用纯 Hypersim 续训 | 暖启 ckpt 已带 DL3DV 先验；少一个变量。掉点明显再立混合臂（§4.2） |
| 6 | **成功阈值**（2026-12-17 改） | **不设数值门槛**：跑完看 DL3DV heldout PSNR 曲线（D40K/80K/120K）+ Hypersim test 重建效果 | 峰哥决策；depth MAE / δ<1.25 / LPIPS / SSIM 只报告（§7） |
| 7 | **消融结构**（2026-12-17 改） | **单臂 D2**（E3 C80K 暖启 → 纯 Hypersim + depth loss）。参照 = E3 C80K；D1（同数据无 depth loss）/ D3（像素置换）都不跑 | 峰哥只看效果、本阶段不归因；需要归因时再补（§5、§9） |
| 8 | **depth loss 归一化**（2026-12-14 晚定） | loss 在 **归一化深度**上计算（`dist/max_dist`，等价于 L1 ÷ max_dist），weight 与数据尺度解耦 | 峰哥采纳建议。不同数据集深度分布差异被 max_dist 吸收，weight 不用随数据换；初值 0.1–1.0 待尺度验收调（§3.2） |

---

## 3. 技术设计

### 3.1 挂点核实：2Xplat vs MVP 差异表（峰哥要求记录，已逐条回源码核对）

| 要素 | MVP（`C:/code/MVP`） | 2Xplat（`C:/code/2Xplat`） | 对方案的影响 |
|---|---|---|---|
| dist 变量 | `dist = xyz.mean(dim=-1, keepdim=True).sigmoid() * max_dist`（`model/mvp.py:469`），**从 xyz 派生** | offset 分支 `dist = depth.sigmoid() * self.max_dist`（`src/model/model.py:557`），**depth 是网络独立回归的逐高斯 logits** | 2Xplat 挂点**更干净**：监督信号直达回归通道，不经过 xyz 派生层。E3 走 offset 分支已确认（`image_offset_layout = bool(gaussians_per_patch)`，model.py:772，gpp=64 → True） |
| 逐像素排布 | `rearrange("b (v hh ww) (ph pw d) -> b (v hh ph ww pw) d")`（`mvp.py:447-453`） | **同款 rearrange**（`model.py:508-514`） | 「dist reshape 成 (b,v,h,w) 后与输入视角 GT 逐像素对齐」的论证**原样成立** |
| 逐像素射线 | `rayo_gs, rayd_gs`（`mvp.py:461-462`） | 同款（`model.py:618-619`），offset 分支 `_compute_offset_rays`（model.py:580-621）含 sub-cell 偏移 | dist 语义 = 沿输入视角射线的距离，与 GT 深度同构前提不变 |
| dist 是否入返回 | 否（DEPTH_EXPERIMENT §6.1 要补传） | 否（`GaussianField` 只返回 xyz/feature/scale/rotation/opacity/opacity_precompute，model.py:571-578） | **改法同款**：存 dist 或 loss 处传参 |
| 归一化路径 | `dataset.py:204-224`：input 均值平移 + Gram-Schmidt 旋转 + `scene_scale = 1/max|t|`（只用 input 算，target 同变换） | `dynamic_dataset.py:204-206` `_normalize_poses_to_input_frame(input_c2ws, target_c2ws, scene_scale_factor)` | 尺度对齐已按 2Xplat 路径重算（§3.3，2026-12-17 重写）；深度 GT 落盘存米制，训练时乘同一 scale_f |
| 数据管线 | `dataset.py`：process_frames + random_crop_ratio | `dynamic_dataset.py`：窗口 `_pick_frame_window`（10v → 补丁内插 (40,75)）+ uniform/random 采样 + `reverse_input_prob` | 深度加载要挂在 `process_frames`（dynamic_dataset.py:194-199）与返回 dict（line 212-222） |
| 损失组装 | `model/loss.py` `LossComputer.forward`（line 147-203） | `model.py:966` `loss_computer(renderings, target_images, cam_info)` + 975-976 `opacity_loss` 追加先例 | 深度损失挂 `_render_and_compute_loss` 内、`loss_computer` 调用后追加（opacity_loss 同款先例），`loss_metrics["loss"] += depth_loss` |
| 喂模型链路 | `train.py` 直接 | `train.py:63` `build_input_target_dicts`：dataset dict → inp/tgt dicts（input_image line 70） | dataset dict 增 `input_depth`/`input_depth_valid` → build_input_target_dicts 传入 inp dict |
| 评测 | 海思 34 例榜（MVP 25.394）+ BEDLAM held-out + DL3DV held-out | **无海思基线**；现成口径 17 号 A/B/C（DL3DV test 20 场景，self/heldout 分开，seed=777） | 三榜变两榜：DL3DV heldout（看遗忘）+ Hypersim test 重建（主观察，§7） |
| 分辨率/格式 | 960×544（16:9，resize_h=544 经 patch 取整） | **448² square** | 深度 GT 与 RGB 同 crop/resize，NEAREST 采样（DEPTH_EXPERIMENT §6.1 同款纪律） |
| 视角配方 | 训练 16 输入 + 6 target | 10 输入 uniform + 10 target random | 深度监督只作用在**输入视角**（输入一定有 GT）；target 无 GT 照常只算 RGB |
| max_dist | 500（`configs/train_stage3.yaml:30`） | **500.0**（`exp448_p8_gpp64_2xplat.yaml:114`） | 数值相同，尺度框架可平移 |
| scale_bias | −6.9 | **−6.9**（yaml:110） | ⚠️ **只加在高斯 scale 上**（`scale = (scale + scale_bias).clamp(...)`），**不是 depth logit 初值**——旧版「初始 logit −6.9」推导作废，见 §3.3 |

**结论**：机制层（训练期罚 dist + 半监督掩码 + 推理零改动）在 2Xplat 上有逐字同款的挂点，
且 offset 分支的 depth logits 比 MVP 的 xyz 派生更直接。**不需要重新设计机制**，
重做的是数据管线、评测口径、尺度核算三处血肉。

### 3.1b 设计依据：为什么挂 dist 不挂渲染深度（2026-12-15 同事提醒的核实与回应）

同事提醒「官方默认用渲染深度 depth_pred 做监督不严谨，最好用 MVP 直出深度监督」（同事
看的应该是 MVP 的 stage1.py 和 loss.py）。**核实结论：该前提在三个仓里都不成立**（2026-12-15
二轮核实，全部可回原文核对）：

| 仓 | stage1.py / loss.py 的 depth 用法 | render depth 参与 loss？ |
|---|---|---|
| **2Xplat**（`C:/code/2Xplat`） | model.py:518-557：`depth = torch.split(...)` 直出 logits → `dist = depth.sigmoid()*max_dist`；loss.py 无 depth loss；`depth_pred` 全仓零命中；`gs_renderer.py`（DepthAnything 模块，确有渲染 ED 代码）是**死代码**（`run_renderer` 无调用方，line 156） | ❌ `render_mode="RGB"` 写死（`gaussians.py:83`） |
| **FineSplat**（`C:/code/FineSplat`） | `src/model/stage1.py:616-638`：**同款直出**（`dist = depth.sigmoid()*max_dist`，2Xplat 的挂点即源于此，model.py:353 注释「(FineSplat stage1.py)」）；`src/model/loss.py` 无 depth loss（line 134 是网络层深度） | ❌ **stage2 用 render depth 做遮挡可见性测试**（depth test：`z_c <= d_render*(1+tol)`，`stage2.py:264-295`）——是**跨视角特征聚合的可见性筛选**，不是 depth 监督 loss |
| **MVP 官方**（`C:/code/MVP`） | **无 stage1.py**；`model/loss.py` 无 depth loss | ❌ render depth 只在 gsplat 库渲染器能力（`rendering_cuda/.../rendering.py:1857-1872` render_depth_expected/median）与 gsplat 官方示例（`examples/simple_trainer.py`），**不在 MVP 训练链路** |

**结论**：三个仓都没有 depth 监督 loss；同事看到的「渲染深度参与计算」最接近的真相是
**FineSplat stage2 的遮挡测试**（用 ED 判可见性，不是 loss）。同事建议的方向（直出深度监督）
**恰恰是 FineSplat/2Xplat 的官方现状**——E6 挂点与之完全一致。理论依据：

**渲染深度（ED，expected depth = alpha 加权深度期望 Σ wᵢ·dᵢ）监督的三个问题**：

1. **语义模糊**：半透明区域（边缘、薄结构、透明材质）的 ED 是多个 Gaussian 的加权平均，
   不对应任何真实表面——监督它让模型学「虚假表面深度」。
2. **梯度耦合**：ED 的梯度 ∝ alpha 合成权重 wᵢ——opacity 小的 Gaussian 几乎收不到深度
   梯度；且梯度同时流向 opacity，深度 loss 会推高/压低 opacity，与 RGB loss 的 opacity
   需求打架。
3. **收敛冲突**：ED ≈ 真实表面的条件是 alpha 集中（hard alpha），但 RGB loss 不要求
   hard alpha——两个 loss 在透明区域优化方向冲突。

**直出 dist 监督的三个优势**（E6 挂点，`model.py:557`）：

1. 每个输入像素一个明确的「沿射线距离」承诺，逐像素与 GT 对齐，语义干净；
2. 梯度直达 depth logits（sigmoid 前），不经过 alpha 合成权重（opacity 不调制深度梯度）。
   但 dist 决定 xyz、xyz 决定渲染，深度 loss 仍与 RGB loss **耦合**，不是「正交」；
3. dist 是逐输入视角的本征几何量，不存在多视角 alpha 合成不一致的问题。

**外部交叉验证（2026-12-16）**：同事独立指出 FineSplat `stage1.py:638` 的
`dist = depth.sigmoid() * self.max_dist`，建议「深度监督就改这里、用 GT 监督 dist」——
与 E6 挂点**第二次独立命中同一位置**（上次是方向建议「用直出深度」，这次具体到行号）。
两点语义澄清（防止理解偏差）：

- **「改这里」≠ 改 dist 的计算公式**——`dist = depth.sigmoid() * max_dist` 是模型前向，
  保持原样（动了会破坏与迁移 ckpt 的兼容）；改的是 **dist 的暴露**（目前只用于算 xyz、
  GaussianField 不带它）+ **在 loss 里用 GT 监督它**。
- **动刀文件是 2Xplat `model.py`**，不是 FineSplat `stage1.py`——两处是同款代码
  （挂点注释互指），但 E6 训练跑的是 2Xplat 仓。

**辩证补充（诚实口径）**：渲染深度监督并非绝对错误——**target 视角没有 dist**
（dist 只对输入视角有定义），若未来 UE 数据的 target 视角也有 GT 深度，rendered depth
是 target 视角唯一的监督通道，可作后续增强选项（E6 单变量原则下不做，记入 §9 开放问题）。
3DGS 领域用 rendered depth + DepthAnything 伪 GT 做 regularization 是主流但更不严谨的做法。

**外部依据（2026-12-17，Long-LRM arXiv 2410.12781v2 原文核对）**：Long-LRM §3.4 定义
`D_pred = "the disparity map obtained from the predicted position of the per-pixel Gaussians"`，
App B 写 `"We align the per-pixel Gaussians to the camera rays originated from the pixels"`——
per-pixel 高斯对齐的是**输入视角**像素射线，其深度/视差监督天然只作用在输入视角。E6 的挂点
与该做法同构，§3.1b 的论证由「三仓源码核实 + 推理」升级为「与前馈 GS 既有做法一致」。

### 3.2 损失函数与半监督掩码（沿用 DEPTH_EXPERIMENT §4.3 语义）

```python
# dist_map: (b, v, h, w)，实现上从 gaussians.xyz 反推 ‖xyz − 光心‖（§3.4；排布论证见 §3.1）
# gt_depth: 同形状，米制 GT × 同一 scale_f（归一化场景单位）；valid: 同形状 0/1
# scale_f: (b,)，每样本 = 1/(scene_scale × max|t_input|)，只用于把报告指标换回米制
# 归一化（决策 8）：两边同除 max_dist，dist_norm ∈ (0,1)，weight 与数据尺度解耦
valid = depth_valid & (gt_depth > 0) & torch.isfinite(gt_depth)
# Hypersim 窗户/天空处 GT 为 NaN；NaN*0 仍是 NaN，乘 valid 掩码挡不住，必须先清零
gt_depth = torch.nan_to_num(gt_depth, nan=0.0, posinf=0.0, neginf=0.0)
dist_err = torch.abs(dist_map - gt_depth) / max_dist   # 归一化 L1
depth_loss = (dist_err * valid).sum() / valid.sum().clamp(min=1)
loss_metrics["depth_loss"] = depth_loss                # 归一化值，训练用
abs_err = (torch.abs(dist_map - gt_depth) * valid).sum() / valid.sum().clamp(min=1)   # 归一化场景单位
loss_metrics["depth_mae_m"] = abs_err / scale_f.mean()  # 换回米制：除以本 batch 平均 scale_f
ratio = dist_map.clamp(min=1e-6) / gt_depth.clamp(min=1e-6)
loss_metrics["depth_delta1"] = ((torch.maximum(ratio, 1 / ratio) < 1.25) & valid).sum() / valid.sum().clamp(min=1)
loss_metrics["loss"] = loss_metrics["loss"] + depth_loss_weight * depth_loss
```

四条写死（沿用）：

1. **归一化到「有深度样本的平均」**——否则混合采样时等效 λ 被稀释；
2. **无深度样本 valid 全 0**，depth_loss 贡献 0（`clamp(min=1)` 防除零），不影响 RGB 主损失；
3. **不做 ROI 加权**（与 RGB loss 一致，少一个变量）；报告时单独量化 ROI depth MAE（测量不是训练改动）。
4. **valid mask 在深度不连续处单侧腐蚀 1 px**（2026-12-17 加双侧 2 px；**2026-12-18 改单侧、默认 1 px**，补丁
   `[exp448-depth-erosion2]`）：深度从 1024×768 NEAREST 缩到 448² 时，边缘像素会随机落到前景或
   背景。按 `|∇depth|` 找不连续处，**只把远侧（背景侧）的像素及向背景方向的 n px 置 0**（近侧
   （物体侧）一律保留。标签噪声主要来自背景侧的混合像素（NEAREST 可能取到前景深度）；物体侧
   像素 RGB 以前景为主、标签基本一致。原双侧腐蚀会把 448² 下宽度 ≤4 px 的细长物体整条排除出监督，
   导致预测深度里灯管等物体直接消失（黄区可视化实测，分析见 §11.2）。RGB 与深度必须用**同一采样格**。
   ⚠️ `n = 0` 仍会剔掉边缘远侧那一格（循环 `_s=0` 照跑），只是不向背景扩；真正零掩码需补丁加 `-1` 分支
   （E6-2 附录 A.1 注，2026-12-23）。
   `n = data.depth_erode_px`，默认 1（单侧后噪声只在背景侧，1 px 已覆盖 NEAREST 抖动；多出的一排
   边缘背景像素对 floater/鬼影更重要）。若差异图在背景边缘出现高频误差，改 2 重跑，不改补丁。

`depth_loss_weight` **不设先验值**。量级估算必须把整条归一化链代完（2026-12-17 第三轮审查
修正）：gt 已乘 scale_f，所以 **1 m 误差 = `scale_f / 500`**，其中 `scale_f = 1/max|t_input|`
随窗口基线变化——基线 1 m 时 0.002，基线 5 m 时 0.0004，基线 10 m 时 0.0002。旧版「初始归一化
误差 0.03–0.1」因此高估了约 10–100 倍（取决于基线）。两个连带结论：

1. 文献里的 λ_d=0.01（Long-LRM / AsySplat）**不可搬**：它们的分母是 median/MAD 归一化后的视差
   （量级 ~1），我们的分母是 500，等效强度差 2–3 个数量级。weight 只能按梯度范数定。
2. **loss 以「误差 / 基线」为单位**：同一米制误差在大基线窗口里占比更小。这不是缺陷——模型
   几何本身就在归一化场景单位里，视差 ∝ 基线/深度，相对误差才是渲染一致性关心的量；但解读
   `depth_mae_m` 与梯度范数时要记得这一层隐式缩放（§11）。

冒烟时按 §8 步骤 3：同一 batch、
`depth_loss_weight=1`，打印 `l2_loss`、`depth_loss` 以及两者对 depth logits 的梯度范数，
取让 depth 梯度与 RGB 梯度同量级（或为其 0.1–1 倍）的 weight，记入 EXPERIMENTS.md。

**黄区短冒烟实测（2026-12-17，200 步，探针在 xyz 节点）**：`‖∂depth/∂xyz‖`（w=1）稳定 ≈1.5e-6，
`‖∂l2/∂xyz‖` 在 3.7e-3～1.5e-2 间随 batch 波动，**ratio = 1e-4～4e-4**（几何均值 ≈2.3e-4）。
权重取 **DEPTH_W = 1000**：深度梯度 ≈ RGB 的 0.1–0.4 倍——足够强，又不在 grad clip=1.0 下挤占 RGB。
机制说明：总梯度 = RGB + w×深度；sigmoid 平缓区让「单位 dist 变化需要大 logit 位移」，而 logit 梯度
∝ σ′·w/(500N)，w=1000 整体放大 1000 倍，正好抵消 σ′ 比中段小两个数量级——**全局收敛速度由 w 解决**。
w 解决不了的是像素间 σ′ 的相对差异（d_n 0.2→2 相差 10 倍，最近处学得慢），这是视差加权唯一能改善的
点，但它会把不平衡反向放大 25–400 倍并放弃远处锚定；是否需要由 90 号**近/中/远三档 MAE** 决定（§11）。
⚠️ 首次冒烟的 `‖∂l2/∂dist‖=0 / ratio=1.6e6` 是探针接错节点（dist_map 是 xyz 下游，l2 不依赖它），作废。

**报告口径用米制**：`gt_depth` 已乘 scale_f（归一化场景单位，不是米），所以 `depth_mae_m`
要除回 scale_f；δ<1.25 是比值，不受尺度影响。scale_f 随每个窗口的输入基线变化
（§3.3），训练日志按 batch 平均 scale_f 近似换算；正式评测按样本换回米制后再聚合。

### 3.3 尺度对齐（2026-12-17 重写：更正 scale_bias 误读，按加载器真实公式重算）

**更正**：旧版把 `scale_bias: -6.9`（yaml:110）当作 depth logit 初值，推出「初始 dist≈0.5」。
核实源码：`gaussian_decoder = nn.Linear(dim3, out, bias=False)`（model.py:793-796），depth
通道**没有偏置初始化**；`-6.9` 只加在高斯 scale 上（`scale = (scale + scale_bias).clamp(...)`）。
E3 C80K 暖启时 depth logits 的分布是训练结果，只能用 71 号 hook 实测，不能从 −6.9 推导。
同一误读见 `mvp/DEPTH_EXPERIMENT.md` §4.2，以本节为准。外部旁证：Long-LRM App B 原文
`"We apply a bias −6.9 and a maximum cap −1.2 to the Gaussian scales before sending them to
the exponential function"`——−6.9 在该谱系里就是高斯 **scale** 偏置。

**归一化的真实公式**（`src/utils/dataset_utils.py:134-142`，`_normalize_poses_to_input_frame`）：

1. 以**输入相机平均位姿**为中心（`_build_avg_camera_frame`），input / target 同一变换；
2. `scale_f = 1 / (scene_scale × max|t_input|)`，其中 `scene_scale = 1.0`（yaml:141）。

所以归一化深度 `d_n = 深度(米) / max|t_input|(米)`，即**深度与输入基线之比**，与世界坐标的
绝对位置无关。加载器已经自带「以输入相机为中心」，81 号的 S1 预平移只是报告口径，对训练
没有影响，也不再是「解法」。旧版「scale_f 由相机绝对位置量级决定、与视差无关」的说法不成立
——中心化之后 scale_f 恰恰由输入相机散布（视差）决定。

**sigmoid 工作区**：`dist = 500 · σ(logit)`，反解 `logit ≈ ln(d_n / (500 − d_n))`：

| d_n | 0.2 | 0.5 | 1 | 2 | 5 | 20 |
|---|---|---|---|---|---|---|
| logit | −7.8 | −6.9 | −6.2 | −5.5 | −4.6 | −3.2 |
| σ′(logit) | 0.0004 | 0.001 | 0.002 | 0.004 | 0.010 | 0.039 |

风险点：**d_n ≲ 1 时 sigmoid 斜率只有中段的 1/100 量级**，depth loss 对 logit 的梯度小、
学得慢；窗口越长（基线越大）d_n 越小，越吃亏。不是旧版写的「d_n << 0.5 贴 0 饱和」。

**验收（82 号）**：旧判据 p5 > 0.2 / p95 < 100 按上表对室内数据几乎必过，区分不了真实风险。
改为报告三项：

1. 每轨迹 d_n 的 p5 / p50 / p95（82 号已有，逐窗口最坏值）；
2. **valid 像素中 d_n < 1 的占比**（82 号已实现，**主判据**：≥0.9 FAIL、≥0.5 WARN；旧 p5/p95 降为参考）；
3. **与 E3 C80K 在 DL3DV 上的 dist 分布对照**（71 号 hook）——两域分布是否重叠。不重叠时
   深度监督会把 dist 推到 DL3DV 从未用过的区间，这是 §4.2 遗忘风险的几何来源。

退路（d_n < 1 占比高时）：数据侧**缩短窗口**——yaml 加 `data.window_min_dist / window_max_dist`
（补丁 `[exp448-window]`，缺键 = 原表 40/75，E3/E5/E7 不受影响），再用
`82 --window-min/--window-max`（或 22 号的 `HISI_B200_WINDOW_MIN/MAX`）复验。不动 max_dist、
不碰归一化与模型，避免破坏暖启。⚠️ 改窗口 = 改变输入视角分布，报告必须写明。

**黄区首次实测（2026-12-17，22 号）**：位置极差 med **8.93 m** / max 21.73 m，视角极差 med **152.9°**；
worst norm_p5 = 0.046，66/476 轨迹 p5 < 0.2。解读：Hypersim 相机约 0.15 m/帧，40–75 帧窗口的
输入基线 ≈ 9 m，比方案假设的室内基线（~1 m）大一个数量级 → d_n = 深度/基线 整体压到
0.05–1 的 sigmoid 低斜率区（σ′ 为中段的 1/50–1/1000）。这与 DL3DV（慢速运动，d_n ~1–10）
的 dist 分布**不重叠**，是 §3.3 第 3 条风险的实际命中。处置见 §9。

**82 号两种窗口实测（2026-12-17）与决定：保持 40–75**

| 窗口帧距 | d_n 中位 | d_n<1 占比 med / max | FAIL（≥0.9） | WARN | p95 最大 |
|---|---|---|---|---|---|
| 40–75（E3 配方） | 1.53 | 0.20 / 1.00 | 4 | 81 | 493.5 |
| 10–30（缩短） | 2.10 | 0.09 / 1.00 | 4 | 33 | **1279.7** |

解读与修正：① 上一段「整体压到 0.05–1」是把 p5 当成了整体——实测典型窗口只有 20% 像素在低斜率区，
主体 d_n≈1.5 可训，低斜率区是尾部（4 条轨迹几乎全是，<1%）；② 缩短窗口只把 d_n 中位抬高 37%，
两者都还在平缓段（logit −5.8 vs −5.5），FAIL 轨迹换了一批并没减少；③ 缩短窗口引入新问题：近静止
段基线极小，p95 冲到 1280 > max_dist=500，GT 落在 dist 无法表示的区间。**决定：E6 保持 40–75**
（不偏离 E3 输入分布），4 条 FAIL 轨迹不特殊处理；梯度量级由冒烟按梯度范数定 weight 补偿。
连带修正：GT ≥ 0.95·max_dist 的像素在 loss 中判无效（12d `depth_supervision`，默认窗口最坏 493.5
也贴上限，两种窗口都需要）。

### 3.4 改动清单

**2026-12-17 落地后的实际分工**：官方 2Xplat 仓只改**数据路径**（一个补丁
`patches/2xplat_exp448_depth_supervision.patch`，11 号打，标记 `[exp448-depth]`，以
`data.depth_mode=on` 为开关，off 时与原版逐键相同）；**模型侧不改官方 model.py**，走 finesplat
子类 `12d_register_depth_supervision_model.py`（与 E7 的 12c 同款机制）。dist 不从
`predict_gaussians` 往外传，而是在 loss 处从 xyz 反推：`xyz = ray_o + dist·ray_d`，`ray_d` 是
单位向量（model.py:618-621），所以 `dist = ‖xyz − 光心‖` 精确成立，梯度链与直接取 dist 相同。

| 文件 | 位置 | 改动 |
|---|---|---|
| 补丁 → `src/datasets/dynamic_dataset.py` | 新增 `_load_depth_stack` + `__getitem__` 深度分支 | 深度 NEAREST 加载、复刻官方 cover-resize + 中心方形裁切（同一采样格）；NaN/≤0 无效；深度不连续处 valid 腐蚀 2 px（§3.2 第 4 条）；`scale_f` 在 `_normalize_poses_to_input_frame` 之前按同口径算；返回 `input_depth`（米×scale_f）/`input_depth_valid`/`input_depth_scale_f` |
| 补丁 → `src/commands/train.py` | `build_input_target_dicts` | 三键透传为 `depth`/`depth_valid`/`depth_scale_f`（无深度键时行为不变） |
| `finesplat/12d_register_depth_supervision_model.py` | 子类 `DepthSupervisedTwoExpert(KnownCameraTwoExpert)` | `forward` 暂存深度三键；覆盖 `_render_and_compute_loss`（官方同款 + 追加 depth loss）；`recover_dist_map` 从 xyz 反推 dist；`depth_supervision` 实现 §3.2（nan_to_num、归一化 L1、米制 MAE、δ<1.25）；冒烟 `HISI_B200_DEPTH_GRAD_LOG=N` 每 N 步打印 l2/depth 对 dist 的梯度范数（weight=1 口径）；自带 CPU 自检 |
| `finesplat/configs/stage1/exp448_p8_gpp64_depth_supervision.yaml` | 由基线 yaml 派生 | `data.depth_mode: on`、`training.depth_loss_weight`（冒烟起点 1.0，正式值由 `HISI_B200_DEPTH_W` 定）；lr 1e-5 / warmup 2000 / horizon=stop=120K / ckpt 2000 |
| `finesplat/01g_check_exp448_2xplat_config.py` | 12.6 节 | 两键成对断言 + 清单首行 json 的 `depth_path` 可读、npy 为 2D |
| `yellow_hisi_b200/` 11 / 13 / 14 / 15 号 | — | 11 号打补丁；13 号 `HISI_B200_ENTRY=depth` 选 12d 注册器；14/15 号 `ENTRY=depth` → class_name `DepthSupervisedTwoExpert` + 补丁标记复核 + `HISI_B200_DEPTH_W` override；15 号开训前跑 12d 自检 |

编排层（`C:/code/media_code/finesplat/`，编号顺延）：

| 脚本 | 作用 |
|---|---|
| `81_convert_depth_data.py` | 数据 → 2Xplat `opencv_cameras.json` + 深度 npy；打印 max(abs(t))/scale_f/深度分位（S1 预平移仅报告口径，加载器已自带中心化，§3.3）。**过滤硬约束**（§4.0）：只取 `included_in_public_release==True` 帧（逐帧粒度）；跳过 released <41 帧的短轨迹；train/val/test 用官方场景粒度划分 |
| `82_check_scale_alignment.py` | §3.3 验收：逐窗口 d_n 分位（p5/p50/p95）+ 视差审计；**待加** valid 像素 d_n<1 占比（§3.3 主指标）。旧判据 p5>0.2 / p95<100 只作参考 |
| `83_probe_depth_semantics.py` | 深度语义判别（平面性检验 `1/z` vs `1/d` R² 对比），判径向距离还是 Z 深度 |

**绝对不能动**（沿用 DEPTH_EXPERIMENT §6.3 精神）：image_tokenizer、渲染调用
（render_mode 保持 RGB）、`image_offset_layout` 排布、`_normalize_poses_to_input_frame`
的既有调用点（深度用同一 scale_f，不得重复归一化）、冻结边界（本实验全模型续训，
无 freeze_prev 概念——E3 配方不改）。

---

## 4. 数据集（已定：Hypersim，2026-12-16 下载至黄区）

**状态**：峰哥已下载开源数据集 **Hypersim**（Apple, ICCV 2021，V-Ray 合成室内场景，
74,619 帧 / 461 场景）到黄区 `~/w00950754/dataset/Hypersim_incomplete`
（314 场景残缺版先用，完整版下载中约一周，缺的 143 场景暂不补，2026-12-17 峰哥定）。
BEDLAM 留作备选。
检验脚本 `finesplat/84_inspect_hypersim.py` + 薄壳 `yellow_hisi_b200/21_inspect_hypersim.sh`
已备好（本机 mock 端到端验证通过），黄区跑完贴回 VERDICT 后本节「官方说法」全部落为实测。
**首轮 FAIL=84 号 KV 误读 bug（已修复 `be73dda`），重跑回执见 §4.0——验收闭环，解锁 81 转换。**

### 4.0 首轮验收回执（2026-12-16，来源：黄区手动执行）

- **首轮 FAIL 是脚本 bug 非数据问题**：84 号按列名读 `meters_per_asset_unit`，而官方
  `metadata_scene.csv` 是 KV 两列（`parameter_name,parameter_value`）→ mpa 恒 None、
  几何采样提前返回 → 三项连锁 FAIL。已修复（本机 commit `be73dda`），FAIL 文案
  同步带出首要原因；重跑后新增第 7 项 coverage 自动产出覆盖度。
- **覆盖度实测**（黄区 AI 对照官方 split CSV 手动分析）：官方公开 **457** 场景 vs
  本地 **314**（缺 143：train −111 / val −17 / test −15）；已下载 314 场景帧完整
  **46870/46870**，无缺轨迹、无多轨迹；本地 split：train 254 / val 29 / test 31；
  **7/483 轨迹 <41 帧（min 6）是官方短轨迹**（占 1.5%，训练跳过即可）；官方标记
  `CONTENT FLAGGED FOR REMOVAL` 的相机轨迹本地未下载（0 帧）不构成污染，但有
  **76 场景含部分 flagged 相机** → 转换必须按 `included_in_public_release` 过滤。
- **本机对官方 CSV 独立核实**（AI 从 apple/ml-hypersim 拉原始 CSV 逐行统计）：
  457 = train 365 / val 46 / test 46 ✓（与黄区推断吻合）；released = 74,619 帧 ✓；
  **flagged 行 split 为空 → 按 flag 过滤后 split 自动干净**；场景粒度一致率 100%
  （官方文档说的场景划分，无泄露风险）；含任意 flagged 帧的公开场景 = **132**
  （黄区报的 76 疑为本地 314 子集口径【待核实】，不影响过滤必要性）；官方短轨迹
  11 条（min 6），本地 7 条，差的 4 条在缺下场景区——口径自洽。
- **缺 143 场景是下载覆盖缺口不是数据缺陷**：254 train 场景（~37K 帧 released）
  对 D2 单变量结论足够；是否补齐下载待定（峰哥决策）。
- **深度语义实测闭环（2026-12-16，黄区重跑 21 号）**：`VERDICT: WARN (6/7 PASS +1WARN)
  | depth=RAY_DISTANCE | scenes=314 tracks=483 frames≥41=99%`——官方文档说法与实测一致，
  dist 语义天然对齐，**81 转换零换算**；唯一 WARN 是 coverage（下载缺口，已复核定性
  非数据缺陷）。结构/帧数/语义/尺度/异常值/split 六项 PASS。对拍残差与 p50/p95 细值
  在 JSON 报告【未贴回】。
  附：官方文档明确 `depth_meters` = **到光心欧氏距离**
  （"a better name would be distance_from_camera_meters"，非 planar z-depth）。

### 4.1 规格验收清单（官方说法【文档】已核实，84 号实测验证方式在右列）

| 项 | Hypersim 官方说法【文档，需实测验证】 | 84 号怎么验 | 影响 |
|---|---|---|---|
| 结构 | `ai_VVV_NNN/images/scene_cam_XX_final_hdf5/`（color.hdf5）+ `scene_cam_XX_geometry_hdf5/`（depth_meters.hdf5、position.hdf5、normal_world.hdf5）；HDF5 key=`dataset` | 目录扫描识别 OFFICIAL / 第三方 tar / 未知 | 转换脚本的数据源路径 |
| 帧数分布 | 多轨迹（cam_00/01...，random walk 无碰撞路径），帧数分布【待实测】 | 逐轨迹统计 min/p25/med/p75/max，≥41（窗口 (40,75) 下限）占比 | 可用轨迹比例与混合池大小 |
| 相机视差 | random walk 路径（官方），视差大概率充足【待实测】 | ⚠️ 当前 84 号未含视差项——结构/帧数达标后由转换前的 `82_check_scale_alignment` 补 yaw/位置极差（DEPTH_EXPERIMENT §3.2 同款方法） | 判 RGB 稀释程度 |
| **深度语义** | **`depth_meters.hdf5` = 射线距离（非 z-depth）**✅【2026-12-16 实测确认】——与 dist（沿射线距离）**天然一致**，理论上零换算 | position.hdf5 + 外参反推相机系，对比 depth 与 z_cam / r_cam 中位比值：ray≈1 → RAY_DISTANCE；z≈1 → Z_DEPTH（第三方已余弦校正）。对拍残差联合验证内/外参/尺度 | **决定要不要 z→径向换算**；ray 则零换算 → **实测 ray ✅，零换算** |
| 异常值 | NaN（窗户/天空）【文档】 | 采样统计 NaN/inf/≤0 占比，valid 中位数 | valid 掩码质量 |
| 内参 | 不逐场景存，固定 1024×768 / FoV 60° / 方形像素【文档】 | fx=512/tan(30°)≈886.81 推导值代入对拍（方向依赖内参） | 448² resize 时的内参缩放 |
| 外参 | `camera_keyframe_positions/orientations.hdf5`，OpenGL cam→world【文档】 | **OpenGL→OpenCV 右乘 diag(1,-1,-1)**（FLIP_GL2CV）后对拍 | ⚠️ **清单反转**：原 UE 假设「不套 FLIP_GL2CV」不适用于 Hypersim——它**反而需要** |
| 尺度 | asset units（通常 inches），`metadata_scene.csv` 的 `meters_per_asset_unit`≈0.0254【文档】 | position 换算到米后对拍；深度直方图 p5/p50/p95（室内 ≤10m 为主，sigmoid 可用区间友好） | §3.3 尺度验收前奏 |
| split | 官方 `metadata_images_split_scene_v1.csv`；schema 已实测核实（`scene_name/camera_name/frame_id/included_in_public_release/exclude_reason/split_partition_name` 六列，flagged 行 split 为空，released=74,619 帧 / 公开场景=457） | 存在性 + **第 7 项 coverage**：缺场景按 split 分列、缺轨迹、flagged 污染、官方短轨迹清单 | 防泄露 + **flagged 过滤是转换硬约束** |
| 分辨率 | 1024×768【文档】 | 实测 depth shape | 448² 的 crop/resize 路径与深度 NEAREST 采样对齐 |
| 覆盖域 | 全室内合成场景【文档】 | 结构探测场景名汇总 | 混合比例与域偏移风险 |

**2026-12-16 黄区重跑实测**（来源：黄区手动执行）：结构/帧数（99% ≥41）/深度语义
（RAY_DISTANCE）/深度尺度/异常值/split 六项 PASS，覆盖度 WARN（§4.0 已复核定性
为下载缺口，可训）。

⚠️ **84 号验收判定逻辑**（本机 mock 已验证）：ray 与 z 混合 → **FAIL（MIXED）**；
纯 ray + 对拍残差<5% → PASS；纯 z → WARN（数据没错但转换脚本需乘 1/cos(θ) 还原）；
语义一致但对拍残差大 → WARN（内/外参/尺度可疑，人工复核）。

### 4.2 数据配方：E6 单臂用纯 Hypersim（2026-12-17 定）

**E6 = E3 C80K 暖启 → 纯 `Hypersim_incomplete`（train 254 场景）+ depth loss，不混 DL3DV。**
理由：暖启 ckpt 已带 DL3DV 先验；不引入「混合比例」这个额外变量；Hypersim 是随机游走轨迹，
视差充足（82 号实测位置极差 / forward 夹角极差），不存在「近静止数据把 RGB 退化成单视角复制」
的问题（DEPTH_EXPERIMENT §5.1 第 2 条）。

DEPTH_EXPERIMENT §5.1 第 1 条（灾难性遗忘）保留为**观察项**：纯 Hypersim 续训可能让 17 号
DL3DV heldout 掉点——看 D40K / D80K / D120K 的 PSNR 曲线（§7）。掉点明显再立「DL3DV +
Hypersim 混合」后续臂，E6 本身不混。

**混合臂 E6-mix（2026-12-18 立，E6-pure 全量结果后的处置，README E6 ⑩）**

E6-pure 实测 DL3DV PSNR −2.6 dB（§7），遗忘坐实 → 转混合。配方与 E6-pure **只差清单**：
`92_build_mix_list.py` 合并 DL3DV train + Hypersim train，Hypersim 占比 0.5（样本占比 = 清单行数比，
较小一方重复采样），固定种子 777 打乱。DL3DV 样本无 `depth_path` → valid 全 0 → 深度 loss 只作用在
Hypersim 样本（§3.2「无深度样本跳过」），RGB loss 两边都算。

| 项 | 值 |
|---|---|
| DL3DV train | 7,880 行（场景） |
| Hypersim train | 395 行（轨迹，81 号 lists/train.txt） |
| 重复采样 | Hypersim ×20 → 7,900 行 |
| 混合清单 | 15,780 行，Hypersim 实际占比 **0.501** |
| 清单路径 | `~/w00950754/dataset/Hypersim_e6_converted/lists/train_mix.txt` |
| OUT_DIR | `~/w00950754/model/exp448/4gpu_b2_e6mix` |
| 其余 | E3 C80K 暖启、lr 1e-5 / warmup 2000 / cosine 120K、batch 4×2、`DEPTH_W=1000`、opacity_bias +4 |

⚠️ 口径说明：20× 重复是**采样加权**（每条 Hypersim 轨迹被抽中的概率 ×20），不是复制数据；Hypersim
只有 395 条轨迹，每条一个 epoch 内平均被抽 ~20 次，对训练场景的拟合风险比纯臂更集中（§7 已记
0.62 m vs 0.1 m 的差距），混合臂继续观察。占比是混合臂唯一的旋钮：DL3DV 仍掉点 → 降到 0.3；
几何收益消失 → 升到 0.7。
通过条件（D40K 用 17 号 + 23 号评）：DL3DV PSNR 回到 B 点 ±0.3 dB，且 Hypersim target 深度 MAE、
DL3DV 一致性保持相对 B 点的改善。

---

## 5. 单臂 D2 + 参照（2026-12-17 重写：纯 Hypersim，去掉 D1ext）

| 组 | 起点 | 训练数据 | 深度 loss | 角色 |
|---|---|---|---|---|
| **D2**（本实验唯一训练臂） | E3 C80K（只载 model） | 纯 Hypersim_incomplete train 254 场景 | ✅（`depth_mode=on`） | 深度监督效果 |
| E3 C80K | — | DL3DV | ❌ | **参照**：DL3DV heldout 同口径 PSNR 的起点值（17 号已评） |
| D1（可选，不跑） | E3 C80K | 纯 Hypersim，同 schedule | ❌ | 仅当需要把增益归因到 depth loss 时补跑 |

**归因口径（诚实写明）**：

- D2 − E3 C80K 的差异 = depth loss + 多训 120K 步（Hypersim 域）两项之和。E6 阶段**只看
  效果、不归因**（峰哥看 PSNR 曲线与测试集重建，决策 6），所以不跑 D1。
- 旧版「D1ext = 同配方混合 / 纯 UE 数据训练」两处写法互相矛盾，已作废。峰哥其他实验的
  「纯 UE 数据训练」**不能**直接当 E6 对照：除非它恰好是「E3 C80K 暖启 + 纯 Hypersim +
  warmup 2000 / cosine 120K / lr 1e-5 / batch 8 + 无 depth loss」，否则只是参考值。
- 日后要论文级归因（「深度语义有用」而非「depth loss 有用」），再补 D1 + 像素置换臂 D3
  （各一个 120K 臂）。
- **2026-12-18 峰哥决定：不跑 D1，B vs D 作为「配方整体有效」的证据。** 已知风险写明：Hypersim 基线比
  DL3DV 宽约 10 倍，RGB 多视角一致性本身对几何约束更强，D − B 的几何收益中有一部分可能来自「在宽基线
  数据上多训」而非深度 loss；本实验不对二者分开归因，结论措辞限定为「含深度监督的配方有效」。
- **文献口径（2026-12-17，Long-LRM 原文核对；AsySplat 据 WorkBuddy 核对）**：E6 **不是**「无
  opacity 正则」——2Xplat 官方 `model.py:975-976` 自带 `opacity_loss = 0.001 × mean σ(SH(random
  dir))`，E3/E6 都带着它。三方对照：Long-LRM = `|o|` L1（λ 0.1）+ depth（λ 0.01，表 6 中
  depth 在 opacity 之上 +0.29 dB）；AsySplat = 无 opacity 正则 + depth（**但无 loss 消融**）；
  E6 = 官方弱 opacity 正则 + depth。所以 E6 最近 AsySplat 的「depth 为唯一新增正则」形态，
  但「单独 depth loss 有效」在文献里仍无直接消融证据——不加 Long-LRM 的 `|o|` L1（保持单变量）。
- **D3 砍掉后的措辞纪律**：D2 有效时结论只写「**深度监督有用**」，不写「深度语义有用」
  （未排除「任意数值正则」假说）。便宜的补强：用 Hypersim test 上的 depth MAE（§7）作为
  「学到的是深度」的证据，参照 = E3 C80K 在同一 test 上的 MAE（71 号 hook 取 dist）。

- **sanity check（必做）**：同一 batch 同一 seed，`depth_loss_weight=0` 时 D2 与 E3 同款代码
  路径的 loss、以及 depth logits 以外参数的梯度**逐位相同**；再跑 2 步 optimizer 后参数
  **逐位相同**；C80K ckpt 在 `DepthSupervisedTwoExpert` 下正常加载（与 KC 同构、无新参数，12d 自检已验构造）。
  **自动化现状**：12d 自检含「静态等价」——官方 `_render_and_compute_loss` 函数体逐行是覆盖版的
  子序列（weight=0 时的逐位等价前提），每次 14/15 号开训前自动跑；loss/梯度/2 步参数的 GPU 逐位
  对比仍需在冒烟时手动做一次（需 gsplat），未写成脚本。

---

## 6. 训练配方与 ckpt 计划

| 键 | 值 | 来源 |
|---|---|---|
| 起点 | E3 C80K ckpt **当迁移产物用**（只载 model 权重，**不恢复 optimizer/EMA/step**） | 决策 3：与 E4「from scratch 完整 120K」结构对称；15 号 `HISI_B200_RESUME=0` + `MIG_CKPT` 指向 C80K |
| 数据 | **纯 Hypersim_incomplete**（train 254 场景，81 号 lists），不混 DL3DV | 决策 5 / §4.2 |
| stop_steps | **120000 个新 step**（step 从 0 重新计） | 决策 3：与 E4 同款「跑满 cosine horizon 120K」 |
| lr | **1e-5 + warmup 2000 + cosine horizon 120K**（完整新周期，非尾段衔接），与 E5 相同 | 决策 3；曲线见下 |
| target 采样 | random（沿用 E3，13 号门 4 已参数化） | `HISI_B200_TARGET_SELECT=random` |
| batch | 4 卡 × batch_size_per_gpu=2 = 8（与 E3 一致） | 冒烟实测定 |
| checkpoint_every | 2000（沿用） | 新增 60 个 ckpt（0→120K） |
| OUT_DIR | **新目录** `~/w00950754/model/exp448/4gpu_b2_e6/` | 防覆盖 E3 产物；15 号 override 通道同款 |
| 配方 yaml | 基于 `exp448_p8_gpp64_2xplat.yaml` 增 `depth_mode` / `depth_loss_weight` 两键 | 01g 断言同步放宽 |

**lr 曲线（2026-12-17 核实实现）**：调度器是 HF `get_cosine_schedule_with_warmup(optimizer,
warmup=2000, total=120000)`（`src/utils/training_utils.py:133`），无 `eta_min`，horizon 处 lr 精确到 0：
step 0 → 0（线性 warmup）→ 2K → **1e-5**（峰值）→ 之后余弦衰减 → 40K ≈ 0.77e-5 → 80K ≈ 0.26e-5
→ 120K → 0。`reset_training_state: true` + 只载 model，scheduler 从 step 0 重走，所以 warmup 段真实存在。
**验证点（冒烟必查）**：日志里 step 1 的 lr ≈ 0（warmup 起点），step 2000 ≈ 1e-5；若 step 1 就是
1e-5 或某个余弦中段值，说明 optimizer/scheduler 状态被意外恢复，训练口径与 E5 不一致，需停下排查。
`stop_steps` 必须等于 120000（或不写），不能小于 horizon 提前停、也不能大于 horizon。

评测档位（17 号）：主点 **D120K**（`ABC_MAIN_STEP=120000`，跑满 horizon 的上限点）+
额外 **D40K / D80K**（`ABC_EXTRA_STEPS=40000,80000`，看收敛形态与 E3/E4 对照链对齐）；
参照 = **E3 C80K**（已评，17 号报告在黄区）；不设 D1ext（§5）。
⚠️ E6 的 ckpt 是新步数口径（0→120K），与 E3 的 80K→85K 不同——档位命名用 D 前缀防混淆。

---

## 7. 评测口径（2026-12-17 改：不设数值门槛，看曲线与重建）

| 榜 | 数据 | 报什么 | 用途 |
|---|---|---|---|
| **DL3DV heldout**（17 号 A/B/C 同款 20 场景，seed=777） | 现成 | PSNR self/heldout，D40K / D80K / D120K 三点连成曲线 | heldout 看遗忘：相对 E3 C80K 掉多少、随步数怎么变；**self 看输入视角几何被约束的代价**（dist 直接监督输入视角，§3.1b） |
| **Hypersim test 重建**（官方 split 31 场景，81 号 lists） | 新 | self / heldout PSNR + 渲染图 | **主观察**：测试集重建效果，峰哥看图定 |
| 深度 held-out（Hypersim test） | 同上 | depth MAE（米）+ δ<1.25 | 几何代理 + 「学到的是深度」的证据（§5）；参照 = E3 C80K 在同一 test 上的 MAE。米制口径见 §3.2 |
| **Hypersim 几何评测**（90 号，B vs D 并排） | 官方 test 31 场景，每场景 2 窗口 | ① 输入视角 dist MAE/AbsRel/δ<1.25（被监督视角，机制验证）② **target 视角渲染深度 MAE/AbsRel/δ<1.25**（未被监督视角 = 真 3D 一致性，**命题 A 的核心证据**）③ floater 占比（偏离 GT 表面 >max(0.5 m, 10%)）④ dist p5/p50/p95 与变异系数 cv（小 = 坍缩） | 几何是否真变好。深度渲染版本无关（距离当颜色 + alpha 归一化，不依赖 gsplat `render_mode=ED`） |
| **DL3DV 跨视角一致性**（91 号，B vs D） | 17 号同款 test 20 场景 | 输入视角反投影 → target 投影，与 target 渲染 z 深度比：AbsRel 均值 / p90；dist cv | 几何改善能否**迁移到无 GT 的真实数据**（71 号 hook 的定量版） |
| dist 分布 | 71 号同款 hook | D0 / D40K / D80K / D120K 的 dist 直方图 | 与 E3 C80K 在 DL3DV 上的分布对照（§3.3） |
| LPIPS / SSIM | 17 号报告 | 数值 | 只报告 |

判读方式：跑完看 DL3DV heldout 曲线 + Hypersim test 重建图，由峰哥决定 E6 是否进入合并（§10）。
DL3DV heldout 掉点说明遗忘明显，后续立混合臂（§4.2）；不掉点且 Hypersim 重建改善，则 E6 成立。
**对 DL3DV 几何的预期（2026-12-17 推断，非结论）**：深度监督只作用在 Hypersim 输入视角，DL3DV 没有
深度 GT，17 号只能看 PSNR。E3 已命中 depth_collapse（71 号诊断），E6 若在 Hypersim 上把 dist 拉回
合理区间，同一 depth 头在 DL3DV 上的 dist 分布**有可能**跟着回正（单目深度线索跨域相对可迁移），
用 71 号 hook 在 DL3DV test 上对照 E3 C80K 即可验证；但 heldout PSNR **不保证**提升——E3 的 RGB
是在 collapsed 几何上训出来的，几何一变外观需要重新适应，且纯 Hypersim 续训有遗忘风险。
机制依据：Long-LRM §5.2 原文 `"Depth supervision ... helps prevent gradient explosions by guiding
'floater' Gaussians toward the true surface"`——depth_collapse 与 floater 是同一几何问题的两面，
71 号 hook 的 dist 直方图对照就是这个机制的直接验证（从「推断」升级为「有机制依据、待数据」）。
更稳妥的预期是：DL3DV 几何代理改善（dist 分布）≥ DL3DV heldout 持平 ≥ heldout 提升。
**判读纪律（第一性原理，2026-12-17 定）**：E6 要证的是两个命题——A「几何更接近真值」、B「几何更好 →
渲染更好」。PSNR 只回答 B；A 由 90/91 号回答。即使 PSNR 持平，只要 ① 输入 dist 误差相对 B 点大幅下降
且集中在开训前几 K 步、② target 渲染深度同步改善、③ DL3DV 一致性误差下降，三条成立，结论即可写
「深度监督在零推理成本下把几何从坍缩修正到接近 GT，但窗口内插值口径下渲染对几何不敏感」。
归因：RGB-only 训练拿不到 GT 深度，E3 自训 80K 仍坍缩，所以深度误差下降可归因到 depth loss，不需 D1 臂。
失败形态：输入误差不降（机制未生效，查 §3.3 d_n）；输入降而 target 不降（学成逐视角回归）；几何好但
DL3DV PSNR 明显掉（遗忘，转混合臂）。
【待确认】17 号评测入口能否直接指向 Hypersim test 列表；不能则补一个评测薄壳。

**黄区全量实测（2026-12-18，来源：黄区手动执行；23 号 = 90 号 Hypersim test 31 场景×2 窗口 +
91 号 DL3DV test 20 场景；B = E3 C80K，D40K = 纯 Hypersim 续训 40K）**

| 指标 | B | D40K | 判读 |
|---|---|---|---|
| Hypersim 输入视角深度 MAE | 1.38 m | 0.62 m（−55%） | 被监督视角学到了 |
| Hypersim **target 渲染深度 MAE** | 1.53 m | 1.03 m（**−33%**） | 未监督视角同步改善 → 真 3D 一致，**命题 A 成立** |
| target 近 / 中 / 远 | — | −29% / −34% / −34% | 三档同步 → σ′ 不平衡未成瓶颈，**视差版本不需要**（§11.1） |
| target floater 占比 | 33% | 23% | floater 减少 |
| Hypersim target PSNR | 19.72 | 19.80（+0.09） | **命题 B 不成立**：几何收益未转化为渲染 |
| DL3DV 跨视角一致性 AbsRel | 0.31 | 0.21（**−32%**） | 几何改善**迁移到真实数据** |
| DL3DV PSNR | 24.85 | 22.25（**−2.60 dB**） | 外观遗忘（§4.2 风险命中，幅度大于预期） |

**E6-pure 结论**：深度监督能修几何（含未见视角、含跨域一致性），但纯 Hypersim 续训以 2.6 dB 的 DL3DV
渲染为代价，且在 Hypersim 上几何收益也未转化成 PSNR。落在 §7 预设的失败形态「几何好但 DL3DV 掉点 →
转混合臂」。处置：保留 E6-pure 的 D40K/D80K ckpt 作记录，停掉该 run，按 README E6 ⑩ 启动混合臂
E6-mix（DL3DV+Hypersim 各半，深度 loss 只作用于 Hypersim 样本）。归因 caveat 不变：−2.6 dB 中「换数据」
与「深度梯度挤占外观」的份额需 D1 臂才能分开，但对配方决策不关键。
⚠️ 训练日志 depth_mae_m≈0.1 m 而测试输入 MAE 0.62 m：口径不同（腐蚀后 batch 均值 vs 含宽基线/近静止
轨迹的测试集），也提示对训练场景有拟合，混合臂继续观察。

**E6-mix2（混合臂 120K，单侧腐蚀 1 px）海思 34 例结果（2026-12-22，本机 hisilicon_bench 43/44/62b 号，
E6 = `E6-ABLATION_448_P8_GPP64_DEPTH_SUPERVISION/ckpt_0000000000120000.pt`，704² · 10 输入视角自一致）**

| 臂 | 34 例均值 PSNR@704 |
|---|---|
| 海思竞品 | 24.59 |
| 896 增训 B002 | 24.21 |
| E7 alpha loss | 23.75 |
| **B003（E3 80K，E6 起点）** | **23.54** |
| 448 增训 B001 | 23.78 |
| **E6-mix2** | **22.54** |

E6 − B003 = **−1.01 dB**（配对 t CI [−1.24, −0.78]，1/34 例胜）；对海思 −2.06 dB。分布：31/34 例下降，
中位 −0.95，仅 3 例在 ±0.3 内；**B003 分数越高的案例掉得越多**（corr −0.28；case1 28.5→−2.08、
case6 24.4→−2.54），B003 本来 19–21 dB 的难例几乎不变。

**原因分析（三条，按证据强弱）**：
A. **数据域偏移**（证据最强）：50% 样本是合成室内（无噪点、宽基线 9 m / 视角变化 150°），外观分支
   适应合成图统计；剂量关系支持——纯 Hypersim 掉 2.6 dB，混合 50% 掉 1.0 dB，接近随占比线性。
B. **自一致 PSNR 不奖励正确几何**：海思榜评的是输入视角自一致，RGB-only 可用「相机前的半透明高斯
   当滤镜」复现视角相关效果拿高分（floater / lens filter，71 号 depth_collapse 即此）；深度监督堵住捷径，
   几何变对但捷径分丢失。解释了「B003 高分案例掉最多、难例不变」，也解释了 Hypersim 域内 target PSNR
   仅 +0.09 而深度误差 −33%。
C. **深度梯度挤占外观学习**（证据弱）：E6-pure 域内 PSNR 持平，说明 RGB 学习未被明显干扰。
待补：17 号 self/heldout 两栏（heldout 掉得少 → B 占比大；两者同掉 → A 为主）。本机无 DL3DV 测试集，
需在黄区跑 17 号（`ABC_CKPT_DIR=…/4gpu_b2_e6mix2/ckpt_formal`）或在蓝区 H100 评。
处置：转 E6-2（降 Hypersim 占比 + 加 UE 人像 RGB 域），方案见 `ABLATION_448_P8_GPP64_DEPTH_SUPERVISION_2.md`。

**外推视角评测（2026-12-22，蓝区 H100 GPU1，`finesplat/94_eval_extrapolation.py` + `canada_h100/69_extrap_eval_job.bash`；
DL3DV 960P test 134 场景，120 可评；输入 = 轨迹前 60 帧均匀 10 帧，外推目标 = 到输入质心距离 > 1.5× 输入半径
的帧，中位 2.25×；内插目标 = 窗口内非输入帧；448² 渲染；B = E3 C80K，E6 = e6mix2 120K）**

| 指标（119 场景均值） | B | E6 | Δ |
|---|---|---|---|
| 内插 PSNR | 25.90 | 25.36 | **−0.54**（0 胜 / 56 负，±0.5 内 63） |
| **外推 PSNR** | 10.83 | 10.84 | **+0.01**（14 胜 / 11 负，±0.5 内 94） |
| 外推 × [1.5, 2.0) | 10.39 | 10.46 | +0.06（n=50） |
| 外推 × [2.0, 3.0) | 11.23 | 11.19 | −0.03（n=54） |
| 外推 × [3, 5) | 10.87 | 10.86 | −0.01（n=15） |

**判读**：在几何最应该起作用的外推视角上，E6 与 B **不可区分**（中位差 −0.001 dB，分布几乎重合；
仅 1 例 +6.1 dB 的离群）。两模型外推都塌到 ~10.8 dB（内插 25.9），说明 10 视角对 2× 半径外的外推
本身极难；但在同一难度下几何改善没有带来任何可测的渲染收益。至此 E6 的几何收益（深度指标 −33%、
一致性 −32%）在**所有渲染口径**（自一致 / 内插 / 外推）上都未兑现为 PSNR。
归因限定：① 外推指标接近地板（两者都塌），不排除更温和的外推（1.1–1.4×）能分出差异——可用
`--extrap-ratio 1.1` 复跑（约 25 分钟）；② 本评测只比较 B 与 e6mix2（含数据域代价），内插 −0.54
与之相符，外推持平说明域代价与几何收益在外推上互相抵消或都不显著。
**结论**：深度监督的渲染价值目前**无证据**；其已证实的价值只在几何本身（深度误差、跨视角一致性）。
E6-2（含可选的 Chamfer 匹配）是否继续，取决于产品是否为「几何作为交付物」（3D 资产 / 网格 / 编辑）付费；若 KPI 仍是
渲染 PSNR（任何视角），应停止投入。

**温和外推补评（2026-12-22 晚）**：外推目标限制在 1.0–1.3× 输入半径（均值 1.14×），134 例全部可评，
B 15.61 vs E6 15.54（−0.07，中位 −0.125，118/134 例 |Δ|<0.5）。指标脱离地板后两臂仍不可区分，
上述限定 ① 已排除，外推这条线收口；数字与 JSON 见 `EXPERIMENTS.md` 同日条目。

### 7.1 结果解读：几何收敛为何没有兑现为渲染收益（2026-12-22，峰哥追问后入档）

**一句话**：渲染只在高视差、高纹理的地方需要厘米级几何；RGB loss 在这些地方早已把几何学到位，
深度监督改的主要是渲染本来就不敏感的地方，且改完仍在米级——与 B 同处一个精度区间。外推没收益是
同一原因的加强版：外推对精度要求更高，E6 没有跨过门槛。以下四层均可用 §7 已入档的数字核对。

**① 自一致 PSNR 对深度几乎失明。** 海思 34 例评的是把 10 个输入视角渲染回去与原图比。输入视角 v 的
高斯沿 v 的像素射线放置，在 v 自己的视角里**无论深度多少都投影到同一像素**，深度只通过其他高斯的
遮挡/混色间接起作用。71 号诊断出 E3 的 dist 已坍缩，照样拿 24.85 dB，就是这个失明的直接证据。
深度监督在这个榜上只可能付出域代价（E6-mix2 −1.0 dB，随 Hypersim 占比线性），不可能拿到收益。

**② 几何变好了，但没好到渲染能感觉到的程度。** 渲染对深度的精度要求由目标视角下的像素足迹决定。
横向基线 b、焦距 f、深度 d 时，深度误差 Δd 在目标视角造成的重投影偏移约为
`Δx ≈ f·b·Δd/d²`，要求 `Δx < 1 px` 即 **`Δd < d²/(f·b)`**。取 448² 下 f≈400 px【估算值】：

| 场景深度 | 内插，离最近输入 0.5 m | 内插，1 m | 外推，≈4 m（2× 半径） |
|---|---|---|---|
| 2 m | 2 cm | 1 cm | 0.25 cm |
| 4 m | 8 cm | 4 cm | 1 cm |

E6 做到的是：输入视角 MAE **0.62 m**（B 1.38 m），target 渲染深度 MAE 1.03 m，DL3DV 一致性
AbsRel 0.21——相对 2–4 m 的室内深度仍是 15–30% 的相对误差，离渲染所需的 1–8 cm 差 1–2 个数量级。
**E6 把几何从「很错」推到「还是错」，没有进入「渲染可用」区间**，所以域内 target 深度 −33% 而 PSNR
仅 +0.09。口径提醒：target 渲染深度是 alpha 加权期望深度，−33% 中一部分来自 floater 清除后 alpha
分布变化，不全是表面位置变准；输入视角 dist MAE −55% 说明位置确实动了，但幅度仍是米级。

**③ RGB loss 与深度监督管的区域几乎互斥。** 多视角 RGB 一致性本身就是几何教师：视差大、纹理强处
几何错了颜色就对不上，它就逼模型学对；白墙、低视差、半透明 floater 处几何错了颜色也能对，它就不管
——E3 在这些盲区留下 depth_collapse 与 floater，分数不受影响。深度监督补的恰是这些盲区，而盲区的
定义就是「渲染不依赖几何的地方」：floater 33%→23% 而 PSNR 不动，正是因为 RGB loss 当初容忍它们的
原因就是它们几乎不影响像素。结构性原因：输入视角高斯的位置只有深度一个自由度（像素决定射线），
深度监督理论上已是完整的几何约束；但 RGB loss 可以用颜色与 opacity 把「几何错但一致」的状态学成可
渲染的分层 impostor，内插视角照样画得像，只有遮挡关系改变时（外推、遮挡边界）才暴露。

**④ 外推为何也没收益。** 2× 半径口径两臂都塌到 10.8 dB（94/119 例 |Δ|<0.5），但**地板不是解释**——
温和外推（1.14×，134 例）脱离地板后仍为 15.61 vs 15.54（−0.07，118/134 例 |Δ|<0.5，提交 `7fd44de`）。
剩下的解释是三条叠加：外推的 b 更大、精度门槛更严（上表最右列），E6 的 0.62 m 远不够；外推目标穿过
的区域（物体背面、输入射线未覆盖处）没有任何输入视角深度约束，深度监督在那里本来就是零信息；
DL3DV 上还有域代价（内插 −0.54）。外推持平不说明几何无用，只说明 E6 的几何改善幅度与覆盖范围都
不足以改变外推渲染。

**由此得到的两个零训练成本检验（建议补跑）**：

| 检验 | 做法 | 预期 / 判读 |
|---|---|---|
| 几何是否够渲染用 | 用 90 号输出算「目标视角重投影偏移 <1 px 的像素占比」，B vs E6 | 预期两者都接近 0 → 直接证实 ② |
| 少视角下几何是否有用 | 输入视角降到 2–3 个重评 B vs E6（DL3DV 同口径） | E6 赢 → 几何收益存在、被 10 视角掩盖；仍不赢 → 在该精度下几何对渲染无用 |

外部旁证：ParticleSplat 消融（见 `DEPTH_SUPERVISION_SURVEY.md` §0，WorkBuddy 梳理）——单视角去深度
监督 −5.72 dB，多视角几乎不掉，与 ③ 的机制一致。

**对后续路线的含义**：若 KPI 是 10 视角内插/自一致 PSNR，深度监督的边际价值接近零，E6 的产出定位为
「几何作为交付物」（点云、网格、编辑）；若要让几何兑现成渲染，需要厘米级几何——target 视角也要有约束
（E6-2 附录 A 的全 GT 点云 Chamfer 或 target 渲染深度）、更高权重、更长训练让外观重新适应，且需先把域代价压下去。
配方侧的处置（多数据集、分两段训练）见 E6-2 v3：`ABLATION_448_P8_GPP64_DEPTH_SUPERVISION_2.md` §1。

---

## 8. 执行顺序

0. **数据验收（已备好，2026-12-16）**：`bash yellow_hisi_b200/21_inspect_hypersim.sh`
   → 贴回 VERDICT → §4.1「官方说法」落为实测。FAIL 时先修复再往下走。
   （`83_probe` 的深度语义判别已由 84 号的 position+外参对拍覆盖，方法更严谨——
   平面性检验依赖场景有平面，对拍不依赖场景假设。）
   ⚠️ 首轮 FAIL 是 84 号读 KV 格式 CSV 的 bug（已修复 `be73dda`），非数据问题；
   重跑版新增第 7 项 coverage，自动核对缺场景/缺轨迹/flagged 污染/官方短轨迹
   （§4.0 回执）。
   ✅ **已闭环（2026-12-16）**：VERDICT WARN（6/7 PASS +1WARN），depth=RAY_DISTANCE；
   唯一 WARN=coverage 下载缺口，已复核定性非数据缺陷（§4.0）→ **步骤 1 解锁**。
1. ✅ **已写（2026-12-17）**：`81_convert_depth_data.py`（S1 预平移 + 三条过滤硬约束 +
   深度分位蓄水池 → `split_report.csv`）→ `82_check_scale_alignment.py`（窗口模拟尺度验收
   §3.3 + 视差审计），薄壳 `yellow_hisi_b200/22_convert_hypersim.sh`（含长跑快照机制）。
   本机 mock 全链路验证通过（json/npy/lists/report/位姿 det=1/NaN 保留/VERDICT PASS）。
   ⚠️ 视差口径：Hypersim 世界系各场景任意朝向、全局 yaw 无定义——改**位置极差**
   （max 两两距离）+ **forward 视角极差**（max 两两夹角，OpenCV z 轴=forward），
   DEPTH_EXPERIMENT §3.2 解包裹极差同款思路。待黄区跑 22 号贴回 VERDICT。
2. ✅ **已写（2026-12-17）**：数据侧补丁 + 12d 注册器 + E6 yaml + 01g 12.6 + 11/13/14/15 号接线
   （`HISI_B200_ENTRY=depth`），README E6 ③–⑧ 命令就位（含 TensorBoard）。本机验证：12d 自检三项
   全过（dist 反推误差 5e-7、NaN/掩码/米制口径、梯度回传到 xyz）；补丁 `git apply --check` 干净；
   合成数据跑 `DynamicInputDataset`：off 无深度键、on 深度 (10,1,448,448)、米制换回 3.0000、
   边缘列腐蚀生效。黄区按 README E6 ③（11 号）→ ④（13 号门）→ ⑤（冒烟）执行。
3. 冒烟：单臂 D2 先 5K 步（20–30 场景）。**先定权重**（§3.2）：同一 batch、
   `depth_loss_weight=1`，打印 `l2_loss`、`depth_loss`、`‖∂l2_loss/∂depth_logits‖`、
   `‖∂depth_loss/∂depth_logits‖`（各卡取平均后记日志），取让两者同量级（或 depth 梯度为
   RGB 的 0.1–1 倍）的 weight，记入 EXPERIMENTS.md；**不预设 0.1–1.0**。冒烟判据：loss 下降、
   depth MAE（米）收敛、无 NaN、RGB loss 不显著劣化、sanity check 通过。
4. 全程：D2 暖启跑满 120K 新步（step 0→120K），新 OUT_DIR `4gpu_b2_e6`。
5. 17 号评测（`ABC_CKPT_DIR=~/w00950754/model/exp448/4gpu_b2_e6/ckpt_formal`，
   主点 D120K + 额外 D40K/D80K），按 §7 报告（曲线 + 重建图）。
   ✅ **几何评测已备好（2026-12-17）**：`yellow_hisi_b200/23_eval_e6_geometry.sh` → 90 号（Hypersim 有 GT：
   输入 dist / target 渲染深度 / floater / cv）+ 91 号（DL3DV 跨视角一致性）。B=E3 C80K 与 D 并排。
   本机验证：深度渲染在 gsplat 1.5.3 上单测通过（射线 ED=2.5 精确、z=2.5·cosθ、alpha 加权正确），
   一致性函数三组对照通过；完整链路需黄区 GPU（本机 finesplat env 的 gsplat 无 CUDA 后端）。
   **可视化已备好（2026-12-18）**：`24_vis_depth.sh` → 93 号，每个 test 窗口一张图（行 = B 与 E6 各档位，
   列 = GT 图/渲染图/GT 深度/预测深度/|预测−GT|，输入视角与 target 视角各一行），图在
   `$OUT_DIR/vis_depth/`。本机用随机权重在 GPU 上跑通完整路径（mvp env + addict 桩），版式已核。
6. 结果回填 `finesplat/EXPERIMENTS.md`（标「来源：黄区手动执行」，与本机数据分行，不混算）。

---

## 9. 风险与开放问题

| 风险 | 触发条件 | 退路 |
|---|---|---|
| 深度落在 sigmoid 低斜率区（§3.3）—— 黄区实测：典型窗口 20% 像素 d_n<1，4 条轨迹（<1%）几乎全是 | 82 号 d_n<1 占比 ≥0.9 FAIL / ≥0.5 WARN；Hypersim 与 DL3DV 的 dist 分布部分不重叠 | **已决定保持 40–75**（缩短窗口收益小且引入 p95>max_dist 问题，§3.3）。按现窗口冒烟 5K：看 depth_mae_m 是否在前几 K 步明显下降；4 条 FAIL 轨迹不处理。不动 max_dist / 归一化 / 模型 |
| 视差加权（§11 可选变体） | 上述 d_n<1 占比高、且想先试一行改动再动数据 | 冒烟级对照：`(1/dist − 1/gt)` 的 L1，`dist.clamp(min=d_floor)`，`d_floor` 取 82 号 d_n 的 p1。代价：逐像素权重 ∝ 1/d_n²，远处表面监督变弱；不进主方案 |
| scale-invariant 归一化（§11） | 想试 Long-LRM 式 median/MAD | **先看 71 号 dist 直方图**：单峰窄峰（整图近常数）→ MAD→0，数值退化，排除；宽峰但整体偏移 → 数值上可用，但会丢弃米制绝对尺度，仍不作首选 |
| 域偏移伤害 DL3DV（纯 Hypersim 续训） | DL3DV heldout 曲线相对 E3 C80K 明显掉点 | 后续立 DL3DV+Hypersim 混合臂（§4.2）/ 降 depth_loss_weight |
| 数据质量不确定 | 峰哥找的数据未实测 | 按 §4.1 清单逐项验收；不可用回退 BEDLAM（已实测规格） |
| RGB 稀释（近静止数据） | 视差验收近静止 | 接受稀释（少一个变量）起步；后续优化项：BEDLAM 的 orbit/tracking 目录（视差 2.4–4.2m【待核实】） |
| 深度增益本来就小 | Hypersim 重建与 E3 C80K 比无明显改善 | 合理结论，转看 E4 |
| 混合比例（仅后续混合臂） | E6 掉点后立混合臂时 | 届时再定，先 1:1 冒烟 |
| **D3 砍掉的遗留风险**（2026-12-14 晚） | D2 阳性 | 归因停留在「depth loss 有用」，**不证明「深度语义有用」**（未排除任意数值正则假说）；需论文级归因时补跑像素置换臂（成本一个臂 120K 步） |
| **归因不成立**（2026-12-17 改） | 需要把增益归因到 depth loss 而非多训 120K 步 | 补跑 D1（同数据、同 schedule、无 depth loss）；D3 像素置换另计 |
| **target 视角无监督通道**（2026-12-15 加，开放项） | UE 数据 target 视角也有 GT 深度时 | dist 只对输入视角有定义；target 唯一通道是 rendered depth（ED，语义弱）——列为后续增强选项，E6 单变量原则下不做（§3.1b） |
| **边缘掩码的判据来源**（2026-12-18 加，开放项） | 单侧腐蚀后背景边缘仍过杀 / 欠杀 | ① RGB 混合度判据（§11.2 下一步候选）；② 换监督信号绕开像素级掩码：PM-Loss（arXiv 2506.05327）用点图 + Umeyama 对齐后的单向 Chamfer，以 3D 点连续性约束边缘，不需判断像素该不该掩——属换监督信号，超出 E6 范围 |

---

## 10. 与 E4 的合并路径

- **E4 成功判据**（DEPTH3X §2 决策 2）：heldout PSNR ≥ E3 C80K + 0.3 dB。
- **E6 是否成立**（本文 §7）：看 DL3DV heldout 曲线 + Hypersim test 重建效果，峰哥定；不设数值门槛。
- **两者都成功**：合并 = 42 层 + depth loss。起点候选：E4 最佳 ckpt 续训加 depth loss
  （结构已变，不能从 E6 的 D120K 转）——合并实验另立方案，步数口径 120K 已对齐
  （E6 决策 3 与 E4 同款完整周期）。
- **只有 E6 成功**：depth loss 成为 E3 backbone 的长期正则，推理 FLOPs 保持 21%。
- **只有 E4 成功**：深度监督归档，结论「该上限本就低」写入 EXPERIMENTS.md。

---

## 11. 外部依据与可选变体（2026-12-17 第三轮审查，防止日后重复讨论）

> 来源：Long-LRM（arXiv 2410.12781v2）由本机拉原文核对；AsySplat 的「无 opacity 正则」为
> WorkBuddy 全文 grep 的结论，本机未复核。

### 11.1 决策记录：E6 选距离 L1 而非视差监督（2026-12-17，峰哥 + 同事提议后定）

**问题**：同事提议「深度截断到 [1e-4, 500] 后取倒数做视差监督，更凸显近景」；峰哥问是否应把视差版
作为 E6 主臂、距离版作后续对照。使用场景偏室内与人像。

**视差监督的真实含义**：对 `1/dist` 做 L1 ≡ 对 `dist` 做 L1 再给每像素乘 `1/d_n²` 权重；对 logit 的
梯度比距离 L1 大 `500/d_n²` 倍。它**不是更正确**，是一种逐像素重加权：近处↑、远处↓。

**判断依据（三条）**：

1. **量级问题已由 weight 解决，且机制清楚。** 200 步短冒烟实测 ratio（xyz 节点）= 1e-4～4e-4，
   取 `DEPTH_W=1000` 后深度梯度为 RGB 的 0.1–0.4 倍。sigmoid 平缓区让单位 dist 位移需要大 logit 位移，
   logit 梯度 ∝ σ′·w/(500N)，w=1000 整体放大 1000 倍正好抵消 σ′ 比中段小两个数量级——全局收敛
   速度由 w 解决，不需要换目标函数。
2. **视差唯一多出的效果是反向放大不平衡。** w 解决不了的是像素间 σ′ 的相对差异（d_n 0.2→2 相差
   10 倍，最近处学得慢）。视差用 1/d_n² 把这 10 倍放大成 25–400 倍：近处学得飞快，远处几乎不学。
   室内场景里 3–5 m 的墙面与背景 d_n 0.3–1.5，同样在平缓区，恰是 floater 高发区；放弃它们的锚定与
   E6「把 floater 拉回表面」的目标相悖。
3. **保持假设干净。** E6 的假设是「米制深度监督能否修正几何」。换成视差，E6 变成「近景优先的视差
   监督」——对室内/人像可能是合理的产品取舍（主体 0.5–2 m 更准），但那是产品配方层面的决定，
   不该与几何修正的假设检验混在一个臂里。

**何时改判（数据驱动）**：90 号按 GT 深度分近（<2 m）/ 中（2–5 m）/ 远（>5 m）三档报告 target 渲染
深度 MAE。E6 跑完若**三档同步下降** → weight 足够，视差无必要；若**近档明显落后于远档** → σ′ 不平衡
是真实瓶颈，立 E6b 视差版本（冒烟级对照即可见差异），并接受远处锚定减弱的代价。折中选项备查：
`|log dist − log gt|` 的 L1（权重 ∝ 1/d_n，动态范围 20 倍而非 1600 倍）。

**同事建议的合理部分**：视差确实凸显近景深度变化（透视几何），且在平缓区放大深度信号——这两点
 都对；问题是它放大的方式不均匀，且量级那部分 w 已经做了。视差版本留作 §9/§11 的条件化退路。

**验证（2026-12-18，E6-pure 全量 D40K，来源：黄区手动执行，详见 §7）**：按上面的改判条件检查 90 号三档
结果——target 渲染深度 MAE 近/中/远分别 **−29% / −34% / −34%**，整体 −33%，三档同步下降；δ<1.25 从 0.77
升到 0.85，floater 占比从 33% 降到 23%。σ′ 不平衡没有成为瓶颈，**距离 L1 + w=1000 已经足够，视差版本
无需再立**。这证实了本节的选择：量级问题由 weight 解决，不需要换目标函数。归因口径沿用 §5 的限定
（D − B 为配方整体效果，未与无深度 loss 的 D1 分开）；对「距离 vs 视差」这个具体的取舍而言，证据是
距离版本在三档上都取得了改善，而非仅远档。

### 11.2 决策记录：深度边缘腐蚀从双侧改为单侧（2026-12-18，黄区可视化发现细长物体消失）

**现象**：24/93 号可视化里，测试图的细长物体（灯管等）在预测深度图中完全消失。

**机制**：腐蚀补丁不直接改预测，它决定「哪些像素参与深度 loss」。原实现是双侧腐蚀：WorkBuddy 对旧
补丁的实测（2026-12-18）——边缘对 2 px 再经 5×5 maxpool 膨胀，**单边实际无效带 6 px**（注释写的 2 px
低估 3 倍）；源宽 ≤10 px 的细杆（输出 ≤5.8 px）**100% 删除**，20 px 杆删 54.5%；被剔除像素中 83% 的
深度标签其实是正确的。RGB 对细结构的深度本来就模糊（被背景颜色混合），没有深度信号时模型把它放到
背景深度——预测深度里就「消失」。渲染端 expected depth 是 alpha 加权，细物体高斯 alpha 低，会进一步与
背景混合，两个因素叠加。

**利（为什么要有腐蚀）**：RGB 用 LANCZOS 缩放（输出像素是多个源像素的混合，95% 能量在 ±2 px），深度
用 NEAREST（只取一个源像素）。**噪声性质的更正（WorkBuddy 实测）**：NEAREST 取到的深度标签永远是该源
像素的真实深度，**不存在随机错标**；问题是「RGB 被混色的像素 ↔ 一个确定的、只对应混合色中某一成分
的深度」这种**语义错配**，比「标签噪声」轻一档，但在混合带内仍应剔除。腐蚀把这类像素剔掉，训练更稳。

**弊（双侧腐蚀的代价）**：细长物体被整条删除；边缘正是 floater/鬼影的高发区，却完全没有深度监督；
形成「内部学得好、边缘学得差」的系统性偏置。对室内/人像产品，细结构不是边角料。

**决定：单侧腐蚀，默认 1 px**（补丁 `2xplat_exp448_depth_erosion2.patch`，11 号自动打；`data.depth_erode_px`
可配）。只腐蚀边缘的**远侧**并向背景方向扩 n px；近侧（物体侧）保留。依据：标签噪声主要来自背景侧
混合像素，物体侧像素的标签基本一致；细长物体按定义是近侧，于是整体保留监督。单侧之后被腐蚀的只剩
背景侧，「带一点前景颜色的像素」标成背景深度的危害小（渲染器在该像素本就产出混合），而省下的边缘
背景像素正是 floater/鬼影高发区——所以峰哥定 1 px（2026-12-18）。本机单测：n=1/2 下 4 px 宽细物体
均整条 valid，背景侧分别腐蚀 2/3 px（含边缘像素本身），远处背景正常。

**否决的替代**：A 缩小腐蚀到 1 px/0——实现最简单但边缘标签噪声全回来；B 边缘带软权重 0.3——可行，
但要把 valid 从 0/1 改成权重并改 loss 归一化，留作单侧腐蚀仍不够时的下一步。

**下一步候选（WorkBuddy 建议 ②，2026-12-18 记录，暂不实施）**：用 **RGB 混合度**做判据——只在
「RGB 局部梯度高（确实被混色）且深度跳变」的像素腐蚀，精准率可接近 100%，背景侧过杀从固定 2 px 降到
实际混合带。暂不放进 e6mix2 的理由：单侧 n=1 后剩余过杀只有背景侧 1 px，收益有限；引入未标定的 RGB
梯度阈值；需把 RGB 张量传入 `_load_depth_stack`。触发条件：e6mix2 可视化里背景边缘出现空洞，或差异图
在背景侧边缘持续常亮。

**对运行中实验的影响**：双侧腐蚀下训出的 E6-pure（D40K）与 e6mix 首次启动的 ckpt 都带此偏置，
结论里要注明「细结构未受监督」。e6mix 按峰哥决定**停掉重跑**（新 OUT_DIR），重跑前必须先 11 号重打补丁。
旧双侧补丁的实测口径（6 px 带、≤10 px 源宽 100% 删）来自 WorkBuddy 2026-12-18 的复现，本文引用。

### 11.3 文献四类边缘/尺度处理方案与 E6 的取舍（2026-12-18，WorkBuddy 文献梳理后讨论）

> **2026-12-18 更新：四篇已逐篇回原文核对**（arXiv HTML v1 全文 + 官方 PDF 摘要页），下表「原文出处」列给到
> 章节/公式/表号级。核对中发现**两处此前归类错误**，已在「核对更正」小节记录。
> 检索源：Zhang & Gong 2025（J. Phys. Conf. Ser. 3135 / IOP 全文）；DET-GS arXiv 2508.04099v1；
> PM-Loss arXiv 2506.05327v1；JBU Kopf et al. 2007 + NCJBU（Multimedia Tools Appl. 77(12)）。

| 类别 | 代表（原文出处） | 核心机制（原文级） | 与 E6 的关系 | 结论 |
|---|---|---|---|---|
| **A 边缘掩码** | Zhang & Gong 2025, *Robust 3DGS via Depth Reliability Masking and Edge-Aware Optimization*, J. Phys. Conf. Ser. **3135** 012005（IOP 全文 §3.1–3.2） | 三重掩码 `M_edge`+`M_reliability`+`M_valid`。**边缘判据**：`D_norm=(D−min)/(max−min)` 后，多尺度 3×3 滑动窗取局部最大值加权融合 `d*_max=Σᵢωᵢd^(nᵢ)_max`，与 `D_norm` 之差超 `T_diff` 得 `M_diff`（式 1–3）；再配 **Sobel** 梯度 `M_grad`（式 4）。原文动机句：「Depth jumps frequently occur at object edges in depth maps **due to sensor noise**」 | **同族但 noise model 不同**：文献对付**传感器噪声**（TUM-RGBD 实采），E6 对付**重采样管线不一致**（Hypersim 合成，无传感器噪声）。判据不能照搬 | **保持**（单侧 n=1）。文献消融（表 2，9 个 TUM-RGBD 序列）结论「**Background Edge Mask 贡献最大**、Depth Reliability Mask 次之、isotropic loss 最小」与 E6「只腐蚀背景侧」互证 |
| **B 点图 / Chamfer** | PM-Loss, arXiv **2506.05327v1**（Monash + MBZUAI + 浙大 + GigaAI）。损失式 (8)、超参式 (9)、消融表 3/5/7 | `L_PM(X_3DGS, X'_PM) = (1/N) Σ_{μ∈X_3DGS} min_{p'∈X'_PM} ‖μ−p'‖²₂`（**单向** Chamfer，式 8）。VGGT-1B 出 pointmap 作伪 GT，**Umeyama 对齐**（表 5：0.9 ms，对比 ICP 250 ms，快 278×）。关键设计原文：「re-compute the nearest neighbors in 3D space, **rather than directly relying on the natural one-to-one pixel correspondence, which degenerates to a depth loss**」。`λ_PM=0.005`，`L_total=L_render+λ_PM·L_PM`（式 9） | E6 有**精确 GT**，无需 teacher 点图与 Umeyama：GT 深度按内参/位姿反投影成点云，与输入视角高斯中心做对称+截断 Chamfer。约 100 行 | **最值得试**。表 3 实证 3D 最近邻（Overall 0.106）优于 2D 逐像素 depth loss（0.114）。**⚠️ 硬件硬约束**：表 7 显存 51.79→**57.88 GB(+6.1)**，E6 推理已 22 GB / 3090 是 24 GB → **直接 OOM，须降采样点云或换卡** |
| **C scale-invariant / 排序** | Long-LRM arXiv 2410.12781v2 §3.4；DepthSplat CVPR 2025；DET-GS arXiv **2508.04099v1** §III-B | Long-LRM：`(d−median)/MAD`。DET-GS **patch 归一化** `D_patch(x)=(D(x)−μ_P)/(σ_P+δ)`（式 5）+ 全局 `D_image=(D(x)−μ_P)/σ_I`（式 6），`L_depth=γ‖D_patch−D̃_patch‖²+η‖D_image−D̃_image‖²`（式 7），**γ=0.1 / η=1 / β=0.1 / ϕ=0.8** | 与 E6 多视角设置冲突。E6「绝对尺度」实为**基线相对尺度** `d_n=深度/max|t_input|`，与加载器归一化同口径 | **不采纳**。① SI 逐视角归一化允许各输入视角各自满足尺度，3D 里却要求同一尺度；Long-LRM 靠多视角 RGB 兜底尺度，而 RGB 兜底正是 E6 认为不够的地方。② 有 GT 却扔尺度信息。③ 偏离 E3 暖启尺度约定。排序损失更弱，同理 |
| **D 联合双边上采样** | JBU, Kopf et al. 2007, *Joint bilateral upsampling*, ACM TOG 26；NCJBU, Lu et al. 2018, *Multimedia Tools and Applications* **77**(12):15521-15544 | RGB 引导深度上采样，深度边随颜色边。NCJBU 摘要原句：「Blurring depth edges and texture copy artifacts ... are caused by the **inconsistency between depth edges and corresponding color edges**」 | 治本，但 E6 深度与 RGB **同分辨率**，只是采样方式不一致（LANCZOS vs NEAREST）；单侧 1 px 后剩余收益仅背景侧 1–2 px 标签质量。代价：实现引导滤波 + 空间/颜色双 sigma 超参 + **GT 深度图被改写（评测口径随之变）**；低对比度边界会「渗」深度 | **低优先级**：RGB 混合度掩码（§11.2 下一步）不够时再考虑 |

#### 核对更正（2026-12-18，回原文后修正两处归类）

| # | 此前说法 | 原文核实结果 | 影响 |
|---|---|---|---|
| 1 | 「DET-GS 用 Canny 掩码**排除**边缘像素的深度 loss」 | **错**。Canny 掩码 `m(x)=1 if E(x)=0`（式 9）只作用在 **$\mathcal{L}_{edge}$ 平滑正则**（式 11：`L_edge=(1/P)Σ m(xᵢ)·|D(xᵢ)−D̄(xᵢ)|²`），即**边缘处不加平滑**以保护锐边；**主深度监督 `L_depth`（式 7）是全图无掩码的** | DET-GS 不能归入 A 类「掩码剔除」，它是「边缘豁免平滑」。**分层归一化（式 5/6）才是它对边缘的实际处理** —— patch 内减均值除标准差，属**被动稀释**而非主动剔除 |
| 2 | 「PM-Loss 提升 ≥2 dB PSNR」 | **口径漏标**。表 1 是 **view extrapolation** 设定（2 context views，target 选在覆盖区**外**），原文：「This setup often results in target views near scene or object boundaries」 | E6 是 10 输入 + 10 target random（非外推），增益会**显著小于** 2 dB。引用必须带口径 |

**新核实的可操作细节**（原文级，可直接用于实现；前三条 2026-12-18，第四条 2026-12-22 评审补）：

| # | 出处 | 内容 | 对 E6 的用法 |
|---|---|---|---|
| 1 | DET-GS §IV-B | 「The proposed Hierarchical Geometric Depth Supervision is **invoked every 5 iterations**」——深度监督**降频** | 纯收益候选：省时 + 减小白噪；E6 的 loss 已按有深度像素归一化，降频不改口径。⚠️ 但这是**新变量**，单变量纪律下应记入 §9 而非主臂 |
| 2 | DET-GS §IV-E | patch size **随机采样**自 [5, 20]，原文：「varying the patch size yields comparable results ... the model is not highly sensitive to this parameter」 | 若日后采纳 C 类，patch size 不必扫参，直接随机化 |
| 3 | PM-Loss 表 5 / 表 7 | 45.9 万点下 Chamfer **64.1 ms** + Umeyama **0.9 ms** = 65.0 ms/iter；显存 +6.1 GB | B 类成本核算基线。E6 若走对称 Chamfer（双向 min），耗时约翻倍 → ~130 ms/iter |
| 4 | DET-GS §IV-B 同段的 error tolerance mechanism | 深度损失加**误差容忍带**，小误差不产生梯度（WorkBuddy 2026-12-22 调研中作为「降频」的替代建议） | **不采纳**。它解决的是「模型误差已降到标签噪声量级、噪声主导的像素输出随机方向梯度」；E6 训练误差 0.1 m、测试 0.62 m，容忍带设 2 cm 几乎无像素落入，设 0.1 m 等于砍掉大半损失。属于厘米级阶段（§7.1 精度上限解决之后）的工具。降频（上表第 1 条）在 E6-2 上同样不适用：深度曝光已不足 |

**B 类（点图 / Chamfer）已并入 E6-2**（2026-12-22 深夜；原独立方案 E6-3 文档已删除；
2026-12-25 峰哥定：该编号取消，Chamfer 并入 **E6-2-A3**，原 E6-4 改号 E6-3）：
只搬 PM-Loss 的「3D 最近邻重新匹配」，不引入点图伪真值与 Umeyama。**不单独做 120K 消融臂**——由 5K 冒烟
（pixel L1 vs Chamfer，四项判据）决定是否直接启用，判据见 `ABLATION_448_P8_GPP64_DEPTH_SUPERVISION_2.md`
§1.6，实现要点见其附录 A。三处源码更正（无 target 视角高斯；不解决 sigmoid 低斜率区；细长物体收益相对
单侧 1 px 现状有限）见附录 A.2。

**四篇文献共同的盲区（E6 的原创点）**：四篇的 noise model 都是「**深度本身不可信**」（传感器噪声 / 单目估计误差 / 深度图固有跳变）。E6 的成因是「**RGB 与深度两条重采样管线不一致导致的语义错配**」——Hypersim 合成 + 精确 GT + LANCZOS/NEAREST 管线不一致，**这个 noise model 在四篇中均无先例**。A 类判据可借、D 类治本但无人做过消融。建议 §9 加一条开放项：E6 若报出细杆消失，是该 noise model 下的首个实测证据。
**E 类 · 不重采样（原分辨率训练）**（2026-12-18 峰哥提出，本节新增）：

| 项 | 内容 |
|---|---|
| 思路 | RGB 与深度**都不重采样**，两条管线天然对齐，错位问题从根源消失，腐蚀补丁整个不需要 |
| 可行性（已核实源码） | ✅ **架构支持**：DINOv2 backbone 有 `interpolate_pos_encoding(x, w, h)`（`src/model/depth_anything/da_model/dinov2/vision_transformer.py:220,269`），位置编码可插值到任意分辨率；`dpt_head.py:359` 的 `forward` 收 `image_sizes` 参数。⚠️ **但 patch_size=8 / gpp=64 的高斯数随分辨率平方涨**（见下表） |
| 代价（手算，patch 8 / gpp 64 / 10 视角） | 448² 当前：56×56 token = 200,704 高斯/视角 → 200.7 万；**768² 原生：96×96 = 589,824 → 589.8 万（2.94×）**；**1024×768 原生：96×128 = 786,432 → 786.4 万（3.92×）**；512² 折中：64×64 = 262,144 → 262.1 万（1.31×） |
| 硬约束 | E6 推理 22 GB @448²、3090 是 24 GB。**768² 的 2.94× 高斯数必然 OOM**；且 `exp448_p8_gpp64_depth_supervision.yaml:170` 的 `image_size: [448, 448]` 是 E3 配方的一部分，改它 = 改 backbone 定点，**不是单变量** |
| 结论 | **不进 E6 主臂**。理由三条：① 显存硬约束（2.94×–3.92× 必 OOM）；② 改分辨率 = 改 E3 定点，破坏「C80K 暖启第 0 步与 E3 等价」；③ 修的是「管线错位」，而 E6 的核心命题是「深度监督能否提升几何」，分辨率是另一个变量。<br>**但可作为独立方向 E6-res**：若要验证「不重采样彻底消除错位」，最小可行版本是 **512²（1.31× 高斯，显存压力可控）** + `depth_erode_px=0`（关掉腐蚀），与 E6 主臂对照「错位是否真的是细杆消失的主因」。⚠️ 512² 仍是 1.31× 缩放（1024→512 是 2×，768→512 是 1.5×），**不是零重采样**；真正零重采样需 768×1024 原生（3.92×，单卡不可行） |

**顺带否定的简化方案**：把深度也用 LANCZOS（NaN 加权）缩放，让混合像素得到「混合深度」。这会让 3 px 灯管
在深度图里变成约 4 m 的模糊条——对细物体是毁灭性的，比掩码更差。混合像素没有「正确深度」，要么剔除、
要么用 3D 点集监督绕开，不能插值。

| 方法 | 监督量 | 归一化 | loss 形式 | opacity 正则 | λ_depth |
|---|---|---|---|---|---|
| Long-LRM | 视差（DepthAnything 伪 GT） | 减中位数 ÷ MAD（scale-invariant） | Smooth-L1 | `\|o\|` L1，λ 0.1 | 0.01 |
| AsySplat | 视差 | scale-invariant | Smooth-L1 | 无 | 0.01 |
| **E6** | 射线距离 `dist`（Hypersim 米制 GT） | ÷ max_dist（**绝对尺度**） | L1 | 官方随机方向 SH 均值，0.001 | 按梯度范数定 |

| 选项 | 结论 | 理由 |
|---|---|---|
| SmoothL1 替 L1 | **不采用** | 相对 L1，SmoothL1 只给 `\|e\|<β` 的小误差加线性衰减，离群点梯度不变（离群点相对权重反而上升）；β=0.01（归一化）= `5/scale_f` 米，基线 1–5 m 时为 5–25 m，室内像素几乎全在二次区，梯度再降一个数量级 |
| scale-invariant 归一化 | **不作首选**；数值上能否用看 71 号直方图 | 整图近常数时 MAD→0、归一化退化；丢弃米制绝对尺度（我们的结构性优势）；其「更大梯度」等价于 λ×500，已被按梯度范数定 weight 覆盖 |
| 视差（1/dist）加权 | **§9 退路；是否立 E6b 由 90 号三档 MAE 决定（2026-12-17 峰哥讨论）** | 对 logit 的梯度比距离 L1 大 `500/d_n²` 倍——逐像素重加权（近处↑、远处↓），不是均匀增益；量级问题已由 w=1000 解决，它唯一能多改善的是 σ′ 的 10 倍相对不平衡，代价是远处（3–5 m 墙/背景，floater 高发区）锚定被压 25–400 倍。室内/人像场景若 90 号显示近档（<2 m）MAE 明显落后于远档，再立 E6b；三档同步下降则不需要。需 `dist.clamp(min=d_floor)` |
| λ_depth=0.01 | **不搬** | 两篇的分母是量级 ~1 的归一化视差，我们分母是 500，差 2–3 个数量级 |
| Long-LRM 的 `\|o\|` L1 | **不加** | 单变量纪律；E6 已带官方弱 opacity 正则 |
| loss 隐式按基线加权 | **保留，非缺陷** | loss 单位 = 误差/基线，与模型几何口径一致（视差 ∝ 基线/深度）；解读 `depth_mae_m` 与梯度范数时记得这一层 |

### 11.4 决策记录：海思竞品「patch 均值/方差」深度监督的对照（2026-12-22，峰哥提议讨论后入档）

**问题**：海思竞品的深度监督按 patch 做而不按像素做——gpp=64 时把同一个 patch 的 64 个高斯的深度
放在一起，只监督其均值与方差。E6-1 逐像素监督实测无渲染收益（§7，提交 `fa7528c`），换成这种粗化
监督会不会「更好训」？

**结论：不会。** E6-1 的深度项本身训得很好，没收益的根因在数据域与评测口径，不在监督粒度；
粗化在平坦区域零收益、在边缘负收益。唯一值得借鉴的是**方差项**，但它管的是边缘/细结构的几何质量，
不是训练难度，且只在几何成为交付物时才值得做。

**事实对齐：两种监督作用在同一批高斯上。** 2Xplat p8/gpp64 时 `gaussian_side = √64 = 8`、
`gaussian_stride = 8/8 = 1`（`model.py:721-731`），每个 8×8 patch 的 64 个高斯恰好落在 64 个像素的
子格中心（±0.5 px 可学习偏移）。所以海思方案是 E6 逐像素监督的**粗化**：同一批 64 个高斯，
E6 给 64 个约束，海思给 2 个。E6 收敛则均值/方差自动满足，反之不成立。

| | 海思 patch 矩监督 | E6-1 逐像素监督 |
|---|---|---|
| 每 patch 约束数 | 2（均值、方差） | 64 |
| 边缘像素 | 聚合进统计量，不需掩码 | 单侧腐蚀 1 px 后剔除（§11.2） |
| 归一化 | 未知【待核实】 | `dist/max_dist`，绝对尺度 |
| 独有信息 | **方差**（patch 内深度离散度） | 每个高斯各自的深度 |

海思为什么这么做，三条推测：① 架构限制——若其 patch 不是 8×8（64 个高斯不是像素对齐），逐像素
监督做不了，矩监督是被逼的；② 免掩码，对 RGB/深度重采样错配不敏感；③ 对实采深度的传感器噪声鲁棒。
E6 用 Hypersim 精确 GT，只有 ② 有实际意义。三条均【待向海思核实】。

**E6-1 的深度项没有「难训」的证据：**

| 证据 | 数值 | 含义 |
|---|---|---|
| 训练日志 `depth_mae_m` | ≈0.1 m | 训练集上深度拟合得很透 |
| Hypersim test 输入视角 MAE（B → D40K） | 1.38 → 0.62 m（−55%） | 被监督的量确实学会了 |
| target 近/中/远三档 MAE | −29% / −34% / −34% | sigmoid 低斜率区（§3.3）未成为瓶颈 |
| floater / DL3DV 一致性 | 33% → 23% / −32% | 几何整体向 GT 靠拢 |
| 训练稳定性 | 无 NaN、无梯度爆炸记录 | 无稳定性问题 |

深度项若难训，应表现为 MAE 下降慢、三档不均衡或 loss 震荡；实际都没有。无收益的结论来自
「几何变好 → 渲染不变好」（海思 34 例 −1.01 dB、外推 ±0、域内 PSNR +0.09），属命题 B，
与深度项的优化难度无关。

**梯度层面：粗化改变的是方向信息，不是量级。** 记 patch 内第 i 个高斯的深度为 dᵢ、误差 eᵢ、像素总数 N：

- 逐像素 L1：`∂L/∂dᵢ = sign(eᵢ)/N`，每个高斯按自己的误差方向走；
- patch 均值 L1：`∂L/∂dᵢ = sign(ē_p)/N`，64 个高斯拿到同一个方向（patch 平均误差的方向）。

两者量级相同（均为 1/N）。平坦区域（室内图像主体）patch 内误差同号，两种监督梯度方向一致，收敛
速度无差别；边缘区域粗化后信息变少，且允许「近处像素放远高斯、远处放近高斯」这种均值正确、几何
错误的解。sigmoid 低斜率区的 σ′ 原样存在，粗化不碰这一环。

**「更弱」何时会显得「更好」**：E6-1 掉点中「深度梯度挤占外观」（§7 原因 C）的份额未测（D1 未跑、
17 号 self/heldout 两栏待补）。若该份额很大，深度项变弱确实少掉一些 PSNR，但几何收益同步缩水，
结果落在 B003 与 E6-1 之间，等于「少做一点 E6」。若要验证这一点，最便宜的做法是在 E6-2 配方上把 `DEPTH_W`
从 1000 降到 ≈300 做对照（比改 patch 矩干净）。**但 2026-12-22 评审后不建议专门跑**：E6-pure 域内 PSNR 持平
（+0.09）已把原因 C 的份额压得很小，剂量关系又随合成占比线性，对照无论正负都不改变主因归因、不产生新决策，
E6-2 的排期留给两道闸门。若日后要测「深度强度曲线」，在 E6-2 B 段做 1000 / 3000 / 100 三点（B 段的深度占比
已与合成占比解耦），见 E6-2 §1.8 表 B。

**容量考虑亦被数据否掉**：p8 tokenizer 每 patch 只出一个 token，64 个高斯由同一 token 过线性层展开；
直觉上「要 64 个独立精确深度比要 2 个统计量更难」。但输入视角 MAE 已降到 0.62 m（训练集 0.1 m），
说明单 token 展开足以表达逐像素深度，容量不是瓶颈。

**唯一值得借鉴的：方差项。** E6 边缘问题的链条是：RGB 用 LANCZOS 混色、深度用 NEAREST 单点 →
边缘像素语义错配 → 只能腐蚀 → 细长物体失去监督后塌到背景深度（§11.2 灯管消失）。均值项抓不住
这个问题（灯管只占 patch 的几个像素）；方差项能：若 64 个高斯全塌到背景深度，预测标准差 → 0 而 GT
标准差 > 0，直接被罚。它编码「patch 内有深度跳变」这一事实，正是腐蚀扔掉的信息；90 号评测里的
变异系数 cv（§7）是它的诊断版本，方差监督即该诊断量的训练期版本。

定位：**pixel L1 的边缘补充项，不是替换**；与 E6-2 的 Chamfer（§11.3 B 类，附录 A）构成两条候选路——
矩损失便宜但弱，Chamfer 贵但能跨视角匹配。若要做，先在 E6-2 上加矩项冒烟，不够再启用 Chamfer。示意：

```python
# 只对「含被腐蚀像素」的 patch 生效；GT 用未腐蚀版本算，否则 GT 方差也被抹掉
P = (dist_map / max_dist).reshape(b, v, H // 8, 8, W // 8, 8)
G = (gt_n       / max_dist).reshape(b, v, H // 8, 8, W // 8, 8)   # NaN 像素从统计中排除
edge_patch = valid_eroded.sum((-1, -3)) < valid_raw.sum((-1, -3))  # (b, v, H/8, W/8)
L_moment = (torch.abs(P.mean((-1, -3)) - G.mean((-1, -3))
            + 0.5 * torch.abs(P.std((-1, -3)) - G.std((-1, -3))))[edge_patch].mean()
```

纪律：归一化沿用 E6 绝对尺度（避开 §11.3 C 类否决 DET-GS 的两条理由）；std 用 L1 而非 var 的 L2、
权重低于均值项，防止模型在 patch 里放一两个很远/很近的高斯「凑方差」；矩项对 dist 的梯度约为
pixel L1 的 1/64 量级（被 64 个高斯分摊），weight 须按梯度范数重标，不沿用 1000。
**不立臂的条件**：E6-2 之后若产品 KPI 仍是渲染 PSNR，方差项不做（它改善的是几何质量，
而几何收益迄今未转化为渲染）。

**决策**：不为「好训」立 patch 矩监督臂；E6-1 无收益的处置沿用 E6-2（数据域）；怀疑深度项过强时
用 `DEPTH_W` 对照；方差项留作启用 Chamfer 之前的廉价边缘试探，启动条件 = 几何进入产品 KPI 且细结构/边缘
在 E6-2 后仍有问题。

**待向海思核实**：① patch 边长、gpp=64 是否像素对齐（若否则矩监督是架构限制）；② 均值/方差是米制
绝对量还是 patch 内归一化量（后者有 §11.3 C 类的尺度问题）；③ 方差作用在深度、视差还是 log 深度上；
④ 有无「加均值/方差项」的消融数据。竞品 24.59 dB 不能反推「弱监督更好」——架构、数据、训练配方
都不同。

---

## 12. opacity_bias 调研：−2.0 还是 +4.0（2026-12-17，峰哥要求讨论后入档）

**结论：E6 保持 +4.0 不动；从头训练的配方倾向 −2.0，但须作为独立消融验证，不与 E6 混。**

### 12.1 机制

`opacity_bias` 加在 opacity 的 SH **DC 系数**上（2Xplat `model.py:553` `opacity[..., 0] += bias`，
MVP 同款），再过 SH、sigmoid。真实链路要乘 DC 基 **C0 = 0.28209**：

```
α = sigmoid(0.282 × (dc_pred + bias))
```

| bias | DC=0 时初始 α | 含义 |
|---|---|---|
| −2.0 | **0.363** | 偏透明起步 |
| +4.0 | **0.756** | 偏不透明起步 |

⚠️ 旧文档 `ABLATION_GPP16_SH1.md` 写「sigmoid(+4)≈0.98 近不透明」**漏乘了 C0**，实际是 0.756 vs 0.363。
bias 不只是初值：它是永久偏置，网络要让某高斯透明，DC 须学出 `−logit/C0 − bias`——+4 让「透明」
在参数空间更贵，模型整体偏向不透明。

### 12.2 两个值的出处与阶段语义

| 阶段 | 值 | 出处 | 为什么 |
|---|---|---|---|
| **1-a 预训练（从头）** | −2.0 | FineSplat `app_backbone_pretrain.yaml`、MVP `train_stage1.yaml:26`、2Xplat `train_update_dynamic.yaml:25`、Long-LRM App B | 高斯未成形；逐像素密集布局下沿射线多层叠加，起步太不透明会让最前层挡住后面所有层的梯度（alpha 合成权重），几何学得慢；0.36 让梯度流到深层 |
| **1-b 微调（从 1-a 权重继续）** | +4.0 | FineSplat `app_backbone_finetune.yaml` | 高斯已成形、几何已对；不透明初值让模型专注外观，不重新学透明度 |

E3 本身是从 224 迁移 ckpt 续训（性质 = 微调），所以 E3/E6 用 1-b 的 +4 **与谱系一致**，不是混搭错误
（yaml 头注释 2026-12-14 已核实）。E7 文档记录 E3 C80K 的 α 起点已饱和 ≈1——这是训练结果，不能
归因到 bias 本身。

### 12.3 对 E6 的决定：+4.0 不动

决定性理由是**暖启兼容**：E3 C80K 的 DC 在 +4 下学出，有效 logit = 0.282×(dc_pred+4)。换 −2 等于给
所有已学好的 opacity 一个全局 **−1.69 logit** 平移（α 0.95→0.79，0.82→0.45）：step 0 渲染凭空多出
半透明，RGB loss 得先修复——这是单变量实验里凭空加的第二个变量，且破坏「第 0 步与 E3 等价」。

配套检查（冒烟必看）：开训第一步打一次 α 直方图（71 号 / E7 的 `alpha_mean / alpha_sat` 同款），
应与 E3 C80K 一致——一致即暖启未受扰动。

### 12.4 从头训练配方：−2.0 值得作为独立消融

若日后从头训 448 配方（E4 类 from-scratch 或产品配方），−2.0 是谱系默认、机制上更适合密集逐像素
初始化；但不要靠推理定，做显式消融：同起点同步数只换 bias，看三样——step 0 α 直方图、训练中 α
饱和度与可见高斯比例、最终 PSNR。两头隐性代价：+4 → 可见高斯比例高（Long-LRM 无 \|o\| 正则时
99% 可见，加了才到 44%），对推理剪枝不利；−2 → 早期可能出现半透明「雾状」floater。

---

## 13. 修订记录（按日期倒序；出 bug 时先查这里）

### 2026-12-22（§11.4 海思 patch 均值/方差监督对照）

| # | 改动 | 原因 / 排查提示 |
|---|---|---|
| 1 | 新增 §11.4：对照海思竞品「patch 内 64 个高斯只监督均值与方差」的方案，结论「不会更好训，不为好训立臂；方差项可作边缘补充，条件化保留」 | 峰哥问 E6-1 逐像素监督无收益后，粗化监督是否更好训。依据：E6-1 深度项已收敛（训练 MAE 0.1 m、三档同步下降）；粗化不改变梯度量级与 σ′；无收益根因在数据域与命题 B。替代验证 = `DEPTH_W` 对照 |
| 2 | 新增 §7.1 结果解读：几何收敛为何未兑现为渲染收益（含精度门槛表 `Δd < d²/(f·b)`、两个零成本检验）；据 `7fd44de` 温和外推结果修正「外推无收益 = 地板」的说法 | 峰哥追问「能收敛为何无收益、外推也无收益」。四层：自一致指标对深度失明；E6 几何仍在米级、未达渲染所需厘米级；RGB 与深度监督按区域互斥；外推门槛更高、背面无约束、叠加域代价。E6-2 配方 v2 同日更新 |
| 3 | E6-3 的 5 处引用改向：Chamfer 匹配并入 E6-2（§1.6 判据 / 附录 A 实现），不单独做 120K 消融臂；原 `…_3_CHAMFER.md` 删除 | 峰哥决定：若 5K 冒烟确认有利就直接并入 E6-2。E6-2 已不做归因，单独消融只换来匹配方式单项归因 |
| 4 | §11.3 可操作细节加第 4 条：DET-GS 误差容忍带**不采纳**（理由见该行） | WorkBuddy 2026-12-22 评审建议用它替代「降频」；E6 误差量级（0.1 m）远大于容忍带可起作用的尺度，记录以免重复讨论 |
| 5 | §11.4「DEPTH_W 1000→300 对照」降级为不建议专门跑；三点扫描移到 E6-2 §1.8 表 B 作可选项 | WorkBuddy 评审：原因 C 份额已被域内持平与剂量关系压小，对照不改变归因、不产生新决策；E6-2 排期留给两道闸门 |

### 2026-12-18（§11.3 文献逐篇回原文核对 + 新增 E 类）

| # | 改动 | 原因 / 排查提示 |
|---|---|---|
| 1 | §11.3 表头由「未逐篇核原文」改为**已核对**，A–D 四类补「原文出处」列到章节/公式/表号级 | 峰哥要求注明详细来源以便后续参考。已核：Zhang & Gong 2025（IOP 全文 §3.1–3.2、式 1–4、表 2）；DET-GS arXiv 2508.04099v1（式 5/6/7/9/11、§III-B/III-C/III-E/IV-B/IV-E、表 IV）；PM-Loss arXiv 2506.05327v1（式 8/9、表 1/3/5/7）；NCJBU 摘要 |
| 2 | **更正归类错误**：DET-GS 的 Canny 掩码只作用在 `L_edge` 平滑正则（式 11），主深度监督 `L_depth`（式 7）全图无掩码 | 此前误归入 A 类「掩码剔除」。实际它是「边缘豁免平滑」+ 分层归一化被动稀释 |
| 3 | **补 PM-Loss 口径**：表 1 的 +2 dB 是 **view extrapolation**（2 context views，target 在覆盖区外），非常规插值 | E6 是 10 输入 + 10 target random，增益会显著小于 2 dB。引用必须带口径 |
| 4 | 新增「三条可操作细节」表：DET-GS 深度监督**每 5 iter 调一次**（§IV-B）、patch size 随机采样 [5,20]（§IV-E）、PM-Loss 65.0 ms/iter + 显存 +6.1 GB（表 5/7） | 均为原文级、可直接用于实现 |
| 5 | 新增 **E 类「不重采样（原分辨率训练）」** | 峰哥提出。已核实 DINOv2 `interpolate_pos_encoding`（`vision_transformer.py:220,269`）支持变分辨率；但 patch8/gpp64 下高斯数随分辨率平方涨：768²=2.94×、1024×768=3.92× → 22 GB @448² 的 3090 **必 OOM**。结论不进主臂（显存 + 破坏 E3 定点 + 非单变量），最小可行版本是 512²+`depth_erode_px=0` 作独立方向 E6-res |
| 6 | 记录「四篇共同盲区」：四篇 noise model 均为「深度本身不可信」，E6 的「RGB/深度重采样管线不一致」无先例 | E6 若报出细杆消失，是该 noise model 下首个实测证据，建议 §9 补开放项 |

### 2026-12-18（深度腐蚀改单侧，e6mix 重跑）

| # | 改动 | 原因 / 排查提示 |
|---|---|---|
| 1 | 新补丁 `2xplat_exp448_depth_erosion2.patch`（单侧腐蚀），11/14/15 号接线；§3.2 第 4 条与 §11.2 入档 | 黄区可视化发现细长物体在预测深度里消失：双侧腐蚀把 ≤4 px 物体整条排除出监督。单侧保留物体侧、只腐蚀背景侧 |
| 2 | e6mix 重跑（新 OUT_DIR `4gpu_b2_e6mix2`） | 首次 e6mix 用的是双侧腐蚀；15 号会从旧 OUT_DIR 自动续跑，**不能复用旧目录** |

### 2026-12-18（E6-pure 全量结果入档，转混合臂）

| # | 改动 | 原因 / 排查提示 |
|---|---|---|
| 1 | §7 入档黄区全量结果表 + E6-pure 结论；EXPERIMENTS.md 加条目 | 几何 −33%/一致性 −32% 成立；DL3DV PSNR −2.6 dB → 转 §4.2 混合臂 |
| 2 | 新增 `92_build_mix_list.py`（清单合并，相对路径转绝对，按占比重复采样）；01g 12.6 兼容混合清单（找第一个带深度的 json） | 混合臂清单里 DL3DV 行无 depth_path，原「首行必须有深度」会误拦 |
| 3 | README E6 ⑩ 混合臂命令 | 新 OUT_DIR `4gpu_b2_e6mix`，配方同 ⑥，DEPTH_W=1000 |
| 4 | 90/91 号修两处运行时 bug（build_model 返回元组；float&bool） | 本机无 KC ckpt 与 gsplat CUDA，只能在黄区暴露；已记入 §8 验证边界 |

### 2026-12-17（第四轮，开跑前整体代码审查）

| # | 改动 | 原因 / 排查提示 |
|---|---|---|
| 1 | 12d 开关改读 **`data.depth_mode`**（原误读 `training.depth_mode`）；自检新增「开关一致」断言 | **P0**：E6 yaml 下误读会静默回退 off → 深度 loss 永不生效、训练看似正常。自检原先手动设 `_depth_mode` 把它盖住了 |
| 2 | 12d `depth_scale_f` 兼容 collate 后的 (B,V)（取每样本第一个） | **P0**：数据集按视角返回 scale_f，collate 后是 (B,V)，原按 (B,) 用会在 batch 维度广播出错；自检传 (1,) 把它盖住了 |
| 3 | 新增「数据集 → train.py 透传 → 12d」联测（本机） | 两处 P0 都是分段自检通过、接缝处失败；以后新增键一律做接缝测试 |
| 4 | 新增 §12 opacity_bias 调研（−2 vs +4） | 峰哥要求；结论 E6 保持 +4（暖启兼容），从头配方 −2 作独立消融；修正旧文档「sigmoid(+4)≈0.98」漏乘 C0 |
| 5 | 新增 §11.1 决策记录：距离 L1 vs 视差监督；`DEPTH_W=1000` 入档 | 峰哥要求。依据三条：w 已解决量级、视差反向放大 σ′ 不平衡并放弃远处锚定、保持假设干净；改判条件 = 90 号三档 MAE |

### 2026-12-17（第三轮，WorkBuddy 论文对照 + 本机原文核对）

| # | 改动 | 原因 / 排查提示 |
|---|---|---|
| 1 | §3.2 量级估算改为 **`scale_f/500`**（1 m 误差 = 0.0002–0.002，随基线变） | 旧句「1 m 误差只有 0.002」隐含 scale_f=1；旧版 0.1–1.0 的估算高估 10–100 倍。做量级估算必须把归一化链代完 |
| 2 | §3.1b / §3.3 / §5 / §7 补 Long-LRM 原文依据 | 输入视角监督同构；−6.9 是高斯 scale 偏置的旁证；**E6 带官方 opacity 正则（model.py:975）**，旧「无 opacity」说法作废；depth_collapse ↔ floater 机制 |
| 3 | 新增 §11 | 记录考虑过的 loss 变体与不采纳理由 |
| 4 | §9 增视差加权 / scale-invariant 两行条件化退路 | 先看 82 号 d_n 占比与 71 号直方图，再决定是否试，不预先砍掉选项 |

### 2026-12-17（第二轮，峰哥逐条确认）

| # | 改动 | 原因 / 排查提示 |
|---|---|---|
| 1 | §2 决策 3 定稿：schedule 与 **E5 同款**（C80K 暖启 → 120K 新 step，warmup 2000 → cosine 到 0，lr 1e-5）；§6 新增 lr 曲线与验证点 | 旧文写「与 E4 对称、唯一变量是初始化 + depth loss」——与 E4 相比实际是两项差别，措辞已改。调度器为 HF cosine+warmup（`training_utils.py:133`），horizon 处 lr=0。**若日志 step 1 的 lr 不是 ≈0，说明 optimizer/scheduler 被意外恢复**（`reset_training_state` 未生效），口径与 E5 不一致 |
| 2 | §3.2 NaN 处理：GT 先 `nan_to_num` 再算误差 | Hypersim 窗户/天空深度为 NaN，`NaN×0=NaN`，valid 掩码挡不住；**不处理则 depth_loss 全 batch 变 NaN**。必须保留 |
| 3 | §3.2 第 4 条 + §3.4：深度不连续处 valid 腐蚀 1–2 px；RGB 与深度同一采样格 | 1024×768 → 448² NEAREST 缩放时边缘像素随机落到前景/背景，监督混合像素会污染 depth logits |
| 4 | §3.1b：「与 RGB loss 正交」改为「不经过 alpha 合成权重，但仍耦合」 | dist 决定 xyz、xyz 决定渲染，两者必然耦合；旧措辞过强。配套看 17 号 self-reconstruction PSNR（§7） |
| 5 | §5 sanity check 扩展：loss/梯度逐位相同 + **跑 2 步后参数逐位相同** + ckpt 加载 | 「loss 相同」不能覆盖 optimizer/EMA/调度器状态与新字段的副作用 |
| 6 | §5 D3 措辞纪律：结论只写「深度监督有用」；用 Hypersim test depth MAE 作语义证据 | D3 像素置换臂已砍，不能声称「深度语义有用」；MAE 对照（E3 C80K vs D2）是便宜的替代证据 |

### 2026-12-17（第一轮）

| # | 改动 | 原因 / 排查提示 |
|---|---|---|
| 1 | 更名「深度注入」→「深度监督」，文件名同步 | 「注入」在本仓指把特征喂进网络，与训练期 loss 机制不符 |
| 2 | §3.3 重写：更正 `scale_bias −6.9` 误读；按加载器真实公式（输入相机中心化 + `1/max|t_input|`）重算；新增 sigmoid 工作区表与 d_n<1 验收项 | depth 通道 `bias=False`，没有 −6.9 初值；归一化深度 = 深度/输入基线。**深度学得慢时先查 d_n<1 占比** |
| 3 | §3.2 `depth_mae_m` 改米制（除回 scale_f），dataset 增 `input_depth_scale_f` | gt 已乘 scale_f，旧 `depth_mae` 不是米，不能与米制口径对比 |
| 4 | §2/§7/§9/§10 删除 +0.1/+0.3/−0.5 dB 门槛，改为看曲线与重建 | 峰哥决策 |
| 5 | §3.2/§8：`depth_loss_weight` 不设先验，冒烟按梯度范数定 | 旧 0.1–1.0 的估算把归一化误差高估约 10 倍 |
| 6 | §4.2/§5：数据改为**纯 Hypersim**（train 254），删 D1ext，参照 = E3 C80K | 旧 D1ext 定义自相矛盾（同配方混合 vs 纯 UE）；E6 本阶段只看效果不归因，D2−E3 C80K 含「多训 120K 步」 |
