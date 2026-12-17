# ABLATION_448_P8_GPP64_DEPTH_INJECT.md — GT 深度注入消融方案（E6）

> 立项 2026-12-14，**原编号 E5，2026-12-15 改名 E6**：`ABLATION_448_P8_GPP64_CASCADE.md`
> （级联架构，2026-12-15 立项）已占用 E5。承接 `ABLATION_448_P8_GPP64.md`（第一轮改线）、
> `ABLATION_448_P8_GPP64_NEXT_ROUND.md`（E3 已闭合）。与 `ABLATION_448_P8_GPP64_DEPTH3X.md`
> （E4，网络层数加深）是**并行方向**，测试有效果后合并。
> 结论先行，推导在后。所有数字可回原文核对；不确定处标【待核实】。
>
> ⚠️ **命名区分（易混淆）**：本文的「深度注入」= **GT depth supervision**（训练期深度损失，
> 推理零改动）；`DEPTH3X` = **网络层数加深×3**（depth 指 transformer depth）。两者无关，
> 文档与 commit 里不得混用「深度」一词不加限定。
>
> ⚠️ **臂命名**：原型方案的三臂叫 B1/B2/B3，先改 D 前缀（D=Depth arms）避免与
> 17 号评测 A/B/C 混淆；2026-12-14 晚峰哥决策**砍三臂只跑单臂 D2**，D1 改为外部对照
> **D1ext**（峰哥其他实验的纯 UE 数据训练，条件见 §5），D3（像素置换）砍掉留注记。
>
> 机制原型：`mvp/DEPTH_EXPERIMENT.md`（v2，2026-12-08）——「深度不进输入、不进网络结构，
> 只在训练期作为一项损失作用在 `dist` 上；无深度样本用掩码跳过」。本文是该机制在
> 2Xplat（448²/p8/gpp64）上的平移，§3.1 的差异表已逐条核实源码。

---

## 1. 背景与动机

E3（lr 1e-5 + warmup 2000 + random target，85K 全程跑完）已闭合（来源：黄区手动执行
2026-12-14，AI 未复核机器状态）：**PSNR 不降、FLOPs = 基线 A（224²/p4/gpp4）的 21%**
【待核实：精确值从 17 号报告提取】。**C10K/C40K/C80K 三点对比 C80K 最佳**（峰哥确认
2026-12-14 晚），E6 起点据此固定。backbone（448²/p8/gpp64）定点。

峰哥定的并行路线：

| 方向 | 方案文档 | 改动 | FLOPs 影响 | 状态 |
|---|---|---|---|---|
| **E4** 层数加深 | `ABLATION_448_P8_GPP64_DEPTH3X.md` | 6/12/24 = 42 层，从头 120K | 涨 ≈63%【推导值】仍低于 A | 方案已定，未跑 |
| **E6** 深度注入（本文） | 本文 | 训练期 depth loss，推理零改动 | **保持 21% 不变** | 方案阶段 |

**合并卖点**：E4 涨 FLOPs 换几何上限，E6 零 FLOPs 成本加几何锚——两者互补，
合并后 FLOPs 介于 21%–63% 之间，由合并时的产品预算决定。

---

## 2. grill-me 焊死的决策（2026-12-14 会话）

| # | 分支 | 结论 | 理由 |
|---|---|---|---|
| 1 | **定位** | 并行改进臂：验证「GT 深度能否在 E3 backbone 上再提升几何」 | E3 已闭合但有提升空间；深度 GT 是比 random target 更强的几何锚 |
| 2 | **与 E3 关系** | 基于 **E3 C80K ckpt 暖启**（峰哥确认 C80K 为 C10K/C40K/C80K 三点最佳） | 不改结构 → 第 0 步与 E3 逐位等价（`depth_loss_weight=0` sanity check 可证） |
| 3 | **步数与 schedule**（2026-12-14 晚改） | **再训 120K 个新 step，与 E4（DEPTH3X）同款设置**：C80K 暖启（只载 model 权重，**不恢复 optimizer/EMA/step**）→ step 从 0 重新计 → warmup 2000 → cosine horizon 120K → lr 1e-5 跑满 | E4 文档已否决「stop 超 horizon」（CosineAnnealing 超 T_max 行为未验证）；「horizon 改 200K」则 80K 处 lr 与 E3 不一致且偏离 E4 设置。**E6 = C80K 暖启的完整 120K 周期**，与 E4 = from scratch 的完整 120K 周期结构对称，唯一变量是初始化 + depth loss |
| 4 | **数据集**（2026-12-16 定；12-17 路径改名） | **已定：Hypersim**（Apple, ICCV 2021，V-Ray 合成室内，74,619 帧 / 461 场景），黄区 `~/w00950754/dataset/Hypersim_incomplete`（314 残缺版先用；完整版下载中约一周，缺的 143 场景暂不补） | §4.1 官方说法【文档】已核实；84 号检验 + 21 号薄壳验收闭环（§4.0）；BEDLAM 留作备选 |
| 5 | **混合比例 / RGB 稀释** | 悬置，依赖数据规格 | 数据视差分布决定 RGB 是否稀释；见 §9 开放问题 |
| 6 | **成功阈值** | **a 判定 + b 报告** | 主判定 heldout PSNR（DL3DV）：D2 − 外部对照 ≥ **+0.1 dB** 有效、≥ **+0.3 dB** 值得合并（与 E4 决策 2 同门槛）；depth MAE / δ<1.25 只报告不判定，防「指标打架」重蹈 110K 教训 |
| 7 | **消融结构**（2026-12-14 晚改） | **单臂 D2，不做三臂消融**。D1（纯 UE 数据无 depth loss）由峰哥其他实验覆盖，作**外部对照**；D3（像素置换）砍掉 | 峰哥决策：结构整洁优先。外部对照的条件一致性验收要求见 §5；遗留风险（无法排除「任意数值正则」假说）记入 §9 |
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
| 归一化路径 | `dataset.py:204-224`：input 均值平移 + Gram-Schmidt 旋转 + `scene_scale = 1/max|t|`（只用 input 算，target 同变换） | `dynamic_dataset.py:204-206` `_normalize_poses_to_input_frame(input_c2ws, target_c2ws, scene_scale_factor)` | **尺度对齐推导要按 2Xplat 路径重算**（§3.3）；深度 GT 落盘存米制、乘同一 scale_f |
| 数据管线 | `dataset.py`：process_frames + random_crop_ratio | `dynamic_dataset.py`：窗口 `_pick_frame_window`（10v → 补丁内插 (40,75)）+ uniform/random 采样 + `reverse_input_prob` | 深度加载要挂在 `process_frames`（dynamic_dataset.py:194-199）与返回 dict（line 212-222） |
| 损失组装 | `model/loss.py` `LossComputer.forward`（line 147-203） | `model.py:966` `loss_computer(renderings, target_images, cam_info)` + 975-976 `opacity_loss` 追加先例 | 深度损失挂 `_render_and_compute_loss` 内、`loss_computer` 调用后追加（opacity_loss 同款先例），`loss_metrics["loss"] += depth_loss` |
| 喂模型链路 | `train.py` 直接 | `train.py:63` `build_input_target_dicts`：dataset dict → inp/tgt dicts（input_image line 70） | dataset dict 增 `input_depth`/`input_depth_valid` → build_input_target_dicts 传入 inp dict |
| 评测 | 海思 34 例榜（MVP 25.394）+ BEDLAM held-out + DL3DV held-out | **无海思基线**；现成口径 17 号 A/B/C（DL3DV test 20 场景，self/heldout 分开，seed=777） | 三榜变两榜：DL3DV heldout（主判定）+ 深度 held-out（辅助报告，随数据定） |
| 分辨率/格式 | 960×544（16:9，resize_h=544 经 patch 取整） | **448² square** | 深度 GT 与 RGB 同 crop/resize，NEAREST 采样（DEPTH_EXPERIMENT §6.1 同款纪律） |
| 视角配方 | 训练 16 输入 + 6 target | 10 输入 uniform + 10 target random | 深度监督只作用在**输入视角**（输入一定有 GT）；target 无 GT 照常只算 RGB |
| max_dist | 500（`configs/train_stage3.yaml:30`） | **500.0**（`exp448_p8_gpp64_2xplat.yaml:114`） | 数值相同，尺度框架可平移 |
| scale_bias | −6.9 | **−6.9**（yaml:110） | DEPTH_EXPERIMENT §4.2「初始 logit −6.9 → sigmoid=0.001 → dist≈0.5」推导同款，尺度风险点同构 |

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
2. 梯度直达 depth logits（sigmoid 前），不被 opacity 调制，与 RGB loss 正交；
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

### 3.2 损失函数与半监督掩码（沿用 DEPTH_EXPERIMENT §4.3 语义）

```python
# dist_map: (b, v, h, w)，由 predict_gaussians 的 dist reshape（排布论证见 §3.1）
# gt_depth: 同形状，已乘同一 scale_f；valid: 同形状 0/1
# 归一化（决策 8）：两边同除 max_dist，dist_norm ∈ (0,1)，weight 与数据尺度解耦
valid = depth_valid & (gt_depth > 0) & torch.isfinite(gt_depth)
dist_err = torch.abs(dist_map - gt_depth) / max_dist   # 归一化 L1
depth_loss = (dist_err * valid).sum() / valid.sum().clamp(min=1)
loss_metrics["depth_loss"] = depth_loss                # 归一化值，训练用
loss_metrics["depth_mae"] = (torch.abs(dist_map - gt_depth) * valid).sum() / valid.sum().clamp(min=1)  # 原始尺度，报告用
loss_metrics["loss"] = loss_metrics["loss"] + depth_loss_weight * depth_loss
```

三条写死（沿用）：

1. **归一化到「有深度样本的平均」**——否则混合采样时等效 λ 被稀释；
2. **无深度样本 valid 全 0**，depth_loss 贡献 0（`clamp(min=1)` 防除零），不影响 RGB 主损失；
3. **不做 ROI 加权**（与 RGB loss 一致，少一个变量）；报告时单独量化 ROI depth MAE（测量不是训练改动）。

`depth_loss_weight` 初值 **0.1–1.0**（决策 8 归一化后的量级估算：归一化深度误差初值约
0.03–0.1（GT 落 dist 可用区间时），与 l2_loss ~0.03 同量级——weight 取 1.0 即平衡，
0.1 是保守起点），待 §3.3 尺度验收后按实际深度分布调；第一轮冒烟先固定一个值跑通。
**报depth MAE 仍用原始尺度**（`depth_mae` 指标不除 max_dist，便于与 BEDLAM 历史口径对比）。

### 3.3 尺度对齐（执行前待办，最大技术风险点，与 DEPTH_EXPERIMENT §4.2 同构）

- `dist = depth.sigmoid() * max_dist`，输出域 (0, 500)；GT 深度归一化后 = `d_m × scale_f`。
- `scale_f` 由相机绝对位置量级决定（2Xplat `_normalize_poses_to_input_frame`，
  dynamic_dataset.py:204-206），与视差大小无关。
- scale_bias −6.9 暗示初始 logit −6.9 附近（sigmoid(−6.9)=0.001 → dist≈0.5）。
  **若归一化深度落点 << 0.5，需 logit 推到 −9 以下贴 sigmoid 饱和区，没有余量。**
- 解法沿用 **S1：转换阶段预平移**（以输入相机质心为原点），让 max|t| 由相机间距决定，
  深度落到 dist 可用区间。只改数据，不碰模型/权重/max_dist。
- **验收（转换脚本必打）**：每序列 `max(abs(t))`、`scale_f`、归一化深度 p5/p50/p95 →
  `split_report.csv`，确认 **p95 < 100 且 p5 > 0.2**。
- 与 2Xplat 归一化的同位点：预平移必须在 `_normalize_poses_to_input_frame` 求 scale_f
  **之前**完成（数据侧 baked-in），否则二次缩放。

### 3.4 改动清单

官方 2Xplat 仓（黄区 `$HISI_B200_CODE_ROOT/2Xplat`），patch 走 11 号同款机制：

| 文件 | 位置 | 改动 |
|---|---|---|
| `src/datasets/dynamic_dataset.py` | `process_frames`（194-199） | 增深度分支：深度 NEAREST 加载、与 RGB 同 resize/crop；无深度场景返回 zeros |
| `src/datasets/dynamic_dataset.py` | 返回 dict（212-222） | 增 `input_depth`（(N,1,h,w)）+ `input_depth_valid`（标量或逐像素） |
| `src/commands/train.py` | `build_input_target_dicts`（63-81） | inp dict 增 `depth` / `depth_valid` 透传 |
| `src/model/model.py` | `predict_gaussians` 返回（571-578） | dist 存 `GaussianField`（增字段，向后兼容）或经旁路返回 |
| `src/model/model.py` | `_render_and_compute_loss`（966-977） | `loss_computer` 调用后追加 depth_loss（opacity_loss 同款先例 975-976），`loss_metrics` 增 `depth_loss`/`depth_mae`/`depth_delta1`，`loss` 加 `depth_loss_weight * depth_loss` |
| `src/commands/train.py` | 日志段（182-188） | loss_dict 已自动含新指标（`loss_metrics.items()` 遍历），确认 console 打印不溢出即可 |

编排层（`C:/code/media_code/finesplat/`，编号顺延）：

| 脚本 | 作用 |
|---|---|
| `81_convert_depth_data.py` | 数据 → 2Xplat `opencv_cameras.json` + 深度 npy（含 S1 预平移）；打印 max(abs(t))/scale_f/深度分位。**过滤硬约束**（§4.0）：只取 `included_in_public_release==True` 帧（逐帧粒度）；跳过 released <41 帧的短轨迹；train/val/test 用官方场景粒度划分 |
| `82_check_scale_alignment.py` | §3.3 验收（p5>0.2 / p95<100） |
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

### 4.2 混合采样原则（沿用 DEPTH_EXPERIMENT §5.1 的两条理由，数据定后量化）

1. **灾难性遗忘**：只用深度域数据续训会覆盖 DL3DV 先验，17 号 DL3DV heldout 掉点；
2. **零视差归因失真**：若深度域数据近静止，只用它训 RGB 会退化成单视角复制，
   D2 增益会变成「防过拟合」而非「提升几何」。

混合比例初值候选 **1:1 冒烟**（沿用 MVP 对齐）→ 看 17 号 DL3DV heldout 掉点，
超 **0.5 dB** 阈值降比例（沿用 DEPTH_EXPERIMENT §5.5 门槛纪律）。

---

## 5. 单臂 D2 + 外部对照（2026-12-14 晚峰哥决策：砍三臂，结构整洁优先）

| 组 | 训练数据 | 深度 loss | 目的 |
|---|---|---|---|
| **D2**（本实验唯一训练臂） | DL3DV + 深度数据混合 | ✅（`depth_mode=on`） | 深度注入效果 |
| **D1ext**（外部对照，**不在本实验跑**） | 同配方混合 | ❌ | 峰哥其他实验的「纯 UE 数据训练（无 depth loss）」复用为对照基线 |

**外部对照的归因有效性条件（峰哥跑外部实验时必须满足，否则 D2 的成功无法归因）**：

1. **同一起点**：E3 C80K ckpt 暖启；
2. **同一混合清单**：DL3DV + 深度数据的比例、清单文件完全一致；
3. **同一 schedule**：warmup 2000 + cosine horizon 120K + lr 1e-5 + batch 8 + random target；
4. **同一评测口径**：17 号 DL3DV test 20 场景、seed=777、主点档位一致。

四项全满足时，「D2 − D1ext = depth 监督净增益」成立；缺项时判读降级为「参考对照」，
在 EXPERIMENTS.md 标注口径差异。

- **sanity check（必做）**：同一 batch 同一 seed，`depth_loss_weight=0` 时 D2 的 loss 与
  E3 同款代码路径**完全相同**（验证新代码路径无副作用）。
- **D3（像素置换）砍掉注记**：D3 原是防自欺设计——排除「提升来自任意数值的梯度正则
  而非深度语义」的假说。峰哥决策砍掉（结构整洁优先），遗留风险记入 §9：
  **若 D2 阳性，归因停留在「depth loss 有用」，不证明「深度语义有用」**；
  日后如需论文级归因再补跑（成本 = 一个臂的 120K 步）。

---

## 6. 训练配方与 ckpt 计划

| 键 | 值 | 来源 |
|---|---|---|
| 起点 | E3 C80K ckpt **当迁移产物用**（只载 model 权重，**不恢复 optimizer/EMA/step**） | 决策 3：与 E4「from scratch 完整 120K」结构对称；15 号 `HISI_B200_RESUME=0` + `MIG_CKPT` 指向 C80K |
| stop_steps | **120000 个新 step**（step 从 0 重新计） | 决策 3：与 E4 同款「跑满 cosine horizon 120K」 |
| lr | **1e-5 + warmup 2000 + cosine horizon 120K**（完整新周期，非尾段衔接） | 决策 3：E4 同款设置 |
| target 采样 | random（沿用 E3，13 号门 4 已参数化） | `HISI_B200_TARGET_SELECT=random` |
| batch | 4 卡 × batch_size_per_gpu=2 = 8（与 E3 一致） | 冒烟实测定 |
| checkpoint_every | 2000（沿用） | 新增 60 个 ckpt（0→120K） |
| OUT_DIR | **新目录** `~/w00950754/model/exp448/4gpu_b2_e6/` | 防覆盖 E3 产物；15 号 override 通道同款 |
| 配方 yaml | 基于 `exp448_p8_gpp64_2xplat.yaml` 增 `depth_mode` / `depth_loss_weight` 两键 | 01g 断言同步放宽 |

评测档位（17 号）：主点 **D120K**（`ABC_MAIN_STEP=120000`，跑满 horizon 的上限点）+
额外 **D40K / D80K**（`ABC_EXTRA_STEPS=40000,80000`，看收敛形态与 E3/E4 对照链对齐）；
基线对照 = **E3 C80K**（已评，17 号报告在黄区）+ 外部对照 D1ext（条件见 §5）。
⚠️ E6 的 ckpt 是新步数口径（0→120K），与 E3 的 80K→85K 不同——档位命名用 D 前缀防混淆。

---

## 7. 评测口径与成功阈值（决策 6，已焊死）

| 榜 | 数据 | 报什么 | 角色 |
|---|---|---|---|
| **DL3DV heldout**（17 号 A/B/C 同款 20 场景，seed=777） | 现成 | PSNR self/heldout 分开 | **主判定**：D2 − D1ext ≥ **+0.1 dB** 有效；≥ **+0.3 dB** 值得与 E4 合并；同时 D2 ≥ E3 C80K 才不算开倒车 |
| **深度 held-out** | 随数据定（预留 20% 序列） | PSNR + depth MAE + δ<1.25 | **只报告不判定**（几何代理） |
| dist 分布 | 71 号同款 hook | 分布回正情况 | 报告（几何代理，与 E4 决策 2 同款纪律） |
| LPIPS/SSIM | 17 号报告 | 数值 | 只报告不判定（防指标打架） |

失败判定：DL3DV heldout 掉点 > 0.5 dB → 判域偏移过重，回头降混合比例；
D2 − D1ext < +0.1 dB → 「深度只作正则、不改前向信息量，上限本就低」是**合理结论**
（沿用 DEPTH_EXPERIMENT §9 风险表的诚实口径），此时不再追加投入，合并决策只看 E4。
⚠️ D1ext 条件不齐时（§5 四项验收），判读降级为「D2 vs E3 C80K」，结论保守化。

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
2. 打 patch（§3.4 六处）→ 01g 断言同步 → 13 号门 4 复核。
3. 冒烟：单臂 D2 先 5K 步（20–30 场景），判据：loss 下降、depth MAE 收敛、无 NaN、
   RGB loss 不显著劣化、sanity check 通过。
4. 全程：D2 暖启跑满 120K 新步（step 0→120K），新 OUT_DIR `4gpu_b2_e6`。
5. 17 号评测（`ABC_CKPT_DIR=~/w00950754/model/exp448/4gpu_b2_e6/ckpt_formal`，
   主点 D120K + 额外 D40K/D80K），按 §7 判定。
6. 结果回填 `finesplat/EXPERIMENTS.md`（标「来源：黄区手动执行」，与本机数据分行，不混算）。

---

## 9. 风险与开放问题

| 风险 | 触发条件 | 退路 |
|---|---|---|
| 尺度不匹配（§3.3） | p95 > 100 或 p5 < 0.2 | 调 S1 预平移基准；最后手段改 max_dist（破坏暖启，不采用） |
| 域偏移伤害 DL3DV | heldout 掉 > 0.5 dB | 降深度数据比例 / 降 depth_loss_weight |
| 数据质量不确定 | 峰哥找的数据未实测 | 按 §4.1 清单逐项验收；不可用回退 BEDLAM（已实测规格） |
| RGB 稀释（近静止数据） | 视差验收近静止 | 接受稀释（少一个变量）起步；后续优化项：BEDLAM 的 orbit/tracking 目录（视差 2.4–4.2m【待核实】） |
| 深度增益本来就小 | D2−D1ext < +0.1 dB | 合理结论（§7 失败判定），转看 E4 |
| 混合比例未定 | 依赖数据规格 | 数据定后先 1:1 冒烟，超 0.5 dB 阈值降 |
| **D3 砍掉的遗留风险**（2026-12-14 晚） | D2 阳性 | 归因停留在「depth loss 有用」，**不证明「深度语义有用」**（未排除任意数值正则假说）；需论文级归因时补跑像素置换臂（成本一个臂 120K 步） |
| **外部对照失效**（2026-12-14 晚加） | D1ext 四项条件不齐（§5） | 判读降级为「D2 vs E3 C80K」，结论保守化；必要时本实验补跑 D1 臂 |
| **target 视角无监督通道**（2026-12-15 加，开放项） | UE 数据 target 视角也有 GT 深度时 | dist 只对输入视角有定义；target 唯一通道是 rendered depth（ED，语义弱）——列为后续增强选项，E6 单变量原则下不做（§3.1b） |

---

## 10. 与 E4 的合并路径

- **E4 成功判据**（DEPTH3X §2 决策 2）：heldout PSNR ≥ E3 C80K + 0.3 dB。
- **E6 成功判据**（本文 §7）：D2 − D1ext ≥ +0.1 dB（值得合并门槛 +0.3 dB）。
- **两者都成功**：合并 = 42 层 + depth loss。起点候选：E4 最佳 ckpt 续训加 depth loss
  （结构已变，不能从 E6 的 D120K 转）——合并实验另立方案，步数口径 120K 已对齐
  （E6 决策 3 与 E4 同款完整周期）。
- **只有 E6 成功**：depth loss 成为 E3 backbone 的长期正则，推理 FLOPs 保持 21%。
- **只有 E4 成功**：深度注入归档，结论「该上限本就低」写入 EXPERIMENTS.md。
