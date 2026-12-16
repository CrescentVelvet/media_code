# ABLATION_448_P8_GPP64_ALPHA_BG.md — E7：随机背景 + alpha_dense_loss（同事提案）

> 独立消融实验文档（2026-12-16 立项）。编号占用：E6 = DEPTH_INJECT（深度注入，
> 见 `ABLATION_448_P8_GPP64_DEPTH_INJECT.md`）；**E7 = 本文档**；E5 cascade 见
> `ABLATION_448_P8_GPP64_CASCADE.md`，P4 等后续候选编号顺延。

## 0. 状态速查

| 项 | 状态 |
|---|---|
| 设计 | ✅ 已与真实代码核对（2026-12-16），差异清单见 §2 |
| 焊死决策 | ✅ 峰哥 2026-12-16 拍板，见 §4 |
| 代码落地 | ❌ 未实施（改动清单见 §5） |
| 训练 | ❌ 未开始 |
| 待确认 | ✅ 全部闭合（2026-12-16 21:2x 峰哥拍板，见 §4/§7）——仅权重具体值留冒烟时定 |

## 1. 提案原文转述（同事 2026-12-16）

1. `gaussians.py` `GaussianRenderer.forward` 加随机背景分支：`background` 为
   `"random"/"rand"` 时逐 (b,v) 采样 `torch.rand(B, V, 3)` 作为纯色背景，否则走原
   固定背景；背景存到 `ctx` 上，逐视角调 `render` 时传入 `bg_colors[ib, iv]`，
   并返回 alpha。
2. `loss.py` 加 `alpha_dense_loss = |1 − alphas|.mean()`，权重大于 0 时启用。
3. 动机：白背景训练下 alpha 缺乏监督——半透明高斯 + 白背景可以拟合任意颜色，
   opacity 不饱和（雾化/半透明偷懒）。随机背景让 alpha<1 的区域被随机色污染、
   被 photometric loss 罚；alpha loss 是显式正则加速。

## 2. 与真实代码的差异核对（核对 `C:\code\FineSplat`，2026-12-16）

| # | 同事伪代码 | 真实代码 | 差异等级 |
|---|---|---|---|
| 1 | `render(..., return_alpha=True)` 返回 alpha | gsplat `rasterization` **没有** `return_alpha` 参数；恒定返回 `(render_colors, render_alphas, info)`（`gaussians.py:4,78`），现在 alphas 被丢弃成 `_` | 🟡 无坑——落地直接取第二返回值 |
| 2 | `resolve_background(background, device)` | **不存在**。现状 `gaussians.py:88` 写死 `backgrounds=torch.ones(1, 3)`（白） | 🟡 需新增辅助函数 |
| 3 | `ctx.bg_colors = bg_colors` 存背景 | autograd `ctx` 本来就允许挂任意属性（`ctx.W`/`ctx.H` 已这么用，`gaussians.py:134-138`） | ✅ 同事直觉正确，且**这是硬性要求**（见 §3 头号坑） |
| 4 | `loss.py` 里 `self._weight("alpha_dense_loss")` | `_weight()` **不存在**；现有模式是 `self.config.training.xxx_weight > 0.0` 六连实例（`loss.py:243-276`） | 🟡 按 config 模式落地：yaml 加 `alpha_dense_loss_weight`，默认 0 不启用 |
| 5 | `alphas is not None` 判空 | `LossComputer.forward` 签名只有 `(rendering, target, cam_info)`（`loss.py:216-221`）——**alphas 不在输入里**，调用点 `stage1.py:937` 要加传 | 🔴 接口要改 |
| 6 | 伪代码只写了 forward | **backward 重放（`gaussians.py:183-192`）必须用同一份随机 bg**，否则 opacity 梯度对应另一个函数 = 系统性错误 | 🔴 **静默错误，无报错，只能靠 PSNR 异常察觉**——头号坑 |

**好消息**：E7 不改模型结构（只改渲染背景与 loss），ckpt 的 state_dict 与 E3 完全
同构 → **70 号评测零改动直接评**；也不需要 `HISI_B200_ENTRY` 新值（无新模型类
注册），训练/评测均走官方 KC 类。

## 3. 机制推导（为什么这个设计成立 + 边界）

**合成公式**：C = Σ wᵢ·cᵢ + (1−α)·bg。bg 恒白时，α<1 的像素可以用「半透明 +
白底」拟合任意颜色——opacity 无监督、随便偷懒。bg 随机时：

- α<1 的像素混入随机色，photometric 误差方差随 (1−α) 放大；**期望最小化下只有
  α→1 才能消掉这个方差** → 随机背景本身就是自监督的 alpha 饱和推力（杠杆）。
- `|1−α|.mean()` 是无 GT 的**结构先验**（opacity 二值化假设），加速随机背景的
  推力、防止偷懒策略。注意它不是「监督信号」——没有真实 alpha 可学。
- ⚠️ **两变量耦合**：理论上纯随机背景已有饱和推力（补偿策略被方差罚），alpha
  loss 有冗余成分。E7 单实验两变量同开，内部无法分离贡献；若要归因干净需拆
  E7a（仅随机背景）/E7b（随机+alpha loss）。接受耦合、归因拆分留 backlog（§8）。
- **死区像素**：没有高斯覆盖的像素 α=0 且无梯度通路（compositing 里只贡献 bg
  项），|1−0|=1 是**死常数**不进梯度，只抬高 loss 显示值。解读曲线时 baseline
  ≠ 0（≈空洞像素占比）。【推论核验】随机背景下空洞像素颜色=rand 与 GT 差大，
  l2 loss 会推「长新高斯填补空洞」——**但本架构是前馈 per-patch 预测**
  （opacity 是网络输出 `(B,V,N,D,1)`，无 3DGS 式 densify/prune 循环），长新
  高斯不会发生，densify 推论在本架构**不成立**；空洞只能由既有 patch 高斯位移
  /放大去填，容量受限。
- **train/eval gap 分析**：训练 bg 随机、评测 bg 白。α 饱和后 bg 项≈0，评测无
  gap ✅；训练早期 α 未饱和时监督噪声大，PSNR 爬升稍慢是**预期现象不是 bug**。
- **DDP**：各 rank 的 `torch.rand` 随机数不同步 → 各 rank 背景不同。本来每步
  每视角就是独立随机，无坑。
- 🔴 **头号坑（复述）**：`GaussianRenderer` 是自定义 `autograd.Function`，
  backward 逐视角**重放** render 拿梯度（`gaussians.py:183-192`）。opacity 梯度
  含 bg 项；forward 用随机 bg、backward 用白（或另一个随机值）重放 = 梯度对应
  另一个函数，**全程无报错、loss 照常下降（只是错）**，最难查。落地后第一件事
  做单步梯度自检（同一 batch 固定 seed 两次 forward，opacity.grad 方向须与
  白背景解析解一致）。

## 4. 焊死决策（峰哥 2026-12-16 21:1x 拍板）

| # | 决策点 | 结论 |
|---|---|---|
| 1 | **基座** | **E3 配方**（官方 14 层 KC），与 E5（cascade）平行，不是 E5 叠加 |
| 2 | **权重** | `alpha_dense_loss_weight` **0.01–0.1 起步**（具体值开冒烟前定，见 §7.4） |
| 3 | **warmup** | **前 5K 步不开 alpha loss**（节奏方案 Y，见 §7.2），避免早期几何学习被二值先验压歪 |
| 4 | **主判定** | **不是 PSNR 提升**：DL3DV heldout ≥ E3 C80K −0.1dB（不劣化）+ alpha 分布向 0/1 集中（histogram）+ ED 多视角自洽性改善（**已降级**：DL3DV/海思两边都无 dense GT depth，见 §7.3） |
| 5 | **训练方式** | **从零按 E3 配方训 120K**（不归因续训步数；与 E3/E4/E5 C 档曲线同起点直接可比，见 §7.1） |
| 6 | **文档归属** | 独立成文（本文档），不写进 CASCADE.md——是新的消融实验，不是 cascade 内部分支 |
| 7 | **评测链路** | 70 号零改动直接评（state_dict 与 E3 同构）；海思 v2 34 例 self 口径沿用 E5 防作弊口径 |

## 5. 落地改动清单（未实施）

波及 5 个调用点中的 2 个，其余保持默认行为（签名兼容）：

| 位置 | 改动 |
|---|---|
| `gaussians.py:36` `render` | 加可选参 `background=None`（None→白，`unsqueeze(0)` 成 (1,3)）与 `return_alpha=False`；`backgrounds=` 用传入值；`return_alpha=True` 时返回 `(rendering, alpha)`（alpha 取 `rasterization` 第二返回值，形状 (1,H,W,1)） |
| `gaussians.py:94` `forward` | 加参 `background: str = "white"`；random 时采样 bg_colors 存 `ctx.bg_colors`，逐视角传 `render`；**恒定**收集 alphas 成 `(B,V,H,W,1)`、`requires_grad_()` 后作为第二输出返回——类型稳定，与 background 无关恒返回两路（白背景时 alphas 免费，rasterization 本就返回） |
| `gaussians.py:183-192` `backward` | 读 `ctx.bg_colors`（无则白）逐视角重放；`grad_alphas is None`（alphas 未被使用时，如 E3 权重 0）只 backward rendering 单路，否则 `torch.autograd.backward([rendering, alpha], [grad_rgb, grad_alpha])` 两路 |
| `stage1.py:923`（训练 apply） | ① 解包两路输出（renderings, alphas）② 调用加 `background` 参数，由 config 开关驱动——**无需 self.training 门控**：`_render_and_compute_loss` 是训练独占路径（仅 `stage1.py:980` `_training_forward` 调用），eval 走 `_render_target_views`(1012)/EPA(1078) 不经过这里，天然隔离 |
| `stage1.py:937`（LossComputer 调用） | 加传 `alphas`（apply 的第二输出） |
| `stage1.py:963/1078`、`stage2.py:691` | **不动**（默认白背景 + 不取 alpha，行为与现状一致；963/1078 均为 eval 路径：`_render_target_views` 与 EPA pose refine） |
| `stage2.py:674` | **必须改**（二轮审查抓到的上轮遗漏）：`out = apply(...)` → `out, _ = apply(...)` 解包两路。Stage-2 不投产但代码不能炸 |
| `loss.py:216-289` | `forward` 加可选参 `alphas=None`；按 config 模式加 `alpha_dense_loss_weight`，计入总 loss 与 edict 输出（含 `norm_alpha_dense_loss` 监控项） |
| yaml（E7 新 config） | `alpha_dense_loss_weight` + 背景开关（从 E3 原 yaml 复制加两项，E3 yaml 落点【落地时核实】） |
| 新增：alpha histogram 监控 | 训练侧 edict 加 alpha 统计（alpha_mean / 饱和率 = |α−0.5| 相关）；评测侧在 `stage1.py:963` 变体（`return_alpha=True`）取 alphas 出 histogram——新小工具脚本，判据「alpha 向 0/1 集中」靠它落地 |
| 新增：两段训练入口 | §7.2 节奏的实现（见 §7.2）：第一段复用 E3 已存档 C5K ckpt【待核实 ckpt 在黄区可见且 resume 语义通】；第二段从 C5K 恢复、换 E7 yaml（bg=random + alpha loss 权重）继续到 120K。**零侵入**，不改官方 `train.py` |

## 6. 风险

- **量级警告**：|1−α|.mean() 初始 ~0.3–0.5（含死区常数），l2_loss 初始
  ~0.05–0.1。权重 1.0 会主导梯度 → 已焊死 0.01–0.1 起步（§4.2）。
- **PSNR 可能掉**：α→1 强正则可能牺牲 photometric 拟合（容量被拿去解释透明
  度）。已焊死「主判定不是 PSNR 提升」（§4.4）——判负口径是 heldout 劣化超
  0.1dB，不是「没涨」。
- **lazy-solution 吸引子**：已由「从零训 120K」规避（§7.1 闭合）——风险解除。
- **死区常数干扰曲线解读**：alpha loss 显示值 baseline ≠ 0，勿误读为不收敛。

## 7. 待确认点（前三项 2026-12-16 21:2x 峰哥拍板闭合，仅 7.4 留冒烟时定）

### 7.1 训练方式 ✅ 已闭合：方案 A，从零训 120K

- **方案 A：从零按 E3 配方训（120K 全程）**。归因干净，与 E3/E4/E5 的 C 档曲线
  同起点直接可比；资源 ≈ E3/E5 同级。**峰哥拍板采用**。
- 方案 B：拿 E3 C80K ckpt 续训（微调范式）。省资源，但 lazy-solution 已学成
  可能是吸引子，且与 E3 C80K 的比较混入「续训步数」变量。**否决**。

### 7.2 开关节奏（warmup 与 bg 何时 random）✅ 已闭合：方案 Y，K=5K；实现 = 两段训练

- **方案 Y：前 5K 步完全复刻 E3（白背景、无 alpha loss），第 5K 步同时开
  random bg + alpha loss**。前 5K 段曲线与 E3 完全重合可直接对比，归因最干净；
  5K 时 lazy 解形成尚浅（PSNR 才 ~14），切换成本低。**峰哥拍板采用**。
- 方案 X：bg 从第 0 步就 random，alpha loss 第 5K 步开。杠杆全程在，但前 5K
  与 E3 不可比。**否决**。
- **实现方式（二轮审查定稿）**：「到步自动开」做不到零侵入——训练循环在官方
  `src.commands.train.main()`（13 号转调，不能改），model 无 step 感知；计数器
  hack 在 ckpt 恢复时会清零重数（真坑）。**改为两段训练**：
  - **第一段**：直接复用 E3 已存档的 **C5K ckpt** 起步（前 5K 与 E3 逐位一致，
    连重跑都不用；若 C5K ckpt 不在黄区，则从 E3 yaml 原样训 5K——等价复刻）。
    【待核实：C5K ckpt 在黄区可见；官方 resume 是否恢复 dataloader shuffle 状态
    ——若不恢复，E7 第 5K+ 步数据顺序与 E3 不同，同分布但 shuffle 不同，可比性
    轻微受损，可接受】
  - **第二段**：从 C5K 恢复，换 **E7 yaml**（bg=random + alpha loss 权重）继续到
    120K。切换点精确、恢复语义干净（官方 resume 机制现成）、天然自检（第一段与
    E3 前 5K 数字逐位一致）。

### 7.3 ED 精度判据的数据源 ✅ 已闭合：两边都无 dense GT depth，判据降级

- DL3DV heldout 与海思 v2 34 例**均无 dense GT depth**（峰哥确认）。
- 「ED 精度改善」判据**降级**：主判定两条 = ① DL3DV heldout ≥ E3 C80K −0.1dB
  （不劣化）② alpha 分布向 0/1 集中（histogram）；ED 改看**无 GT 的多视角自洽
  性**（同一场景不同 target 视角的 ED 一致性，作为辅助观察指标，不做判据）。

### 7.4 权重具体值 ⏳ 冒烟时定（唯一未闭合项）

0.01–0.1 区间内定一个（建议冒烟时试 0.03 / 0.1 两档看 alpha 直方图响应速度，
再定正式值）。

## 8. backlog（E7 相关）

- E7a/E7b 归因拆分（仅随机背景 vs 随机+alpha loss）。
- E5+E7 叠加（cascade 基座上开随机背景 + alpha loss）。
- alpha loss 的调度曲线（常数 vs ramp）。
- alpha loss 的 mask 变体（只统计 α>0 像素，剔除死区常数；同事原文是全图 mean，
  变量最小原则下先用全图版）。
- 中间监督（E5 follow-up）与 alpha loss 的相互作用。

## 9. 第二轮审查记录（2026-12-16 21:3x，对照真实代码复核全链路）

| # | 发现 | 等级 | 处置 |
|---|---|---|---|
| 1 | **`stage2.py:674` 是 `out = GaussianRenderer.apply(...)`**——forward 返回两路后这里必然被波及。上轮文档写「674 不动」是**错误** | 🔴 错误 | §5 已修正为解包两路（`out, _ = apply(...)`） |
| 2 | **`self.training` 门控不需要**——`_render_and_compute_loss`（923 apply 所在）仅被 `_training_forward`（`stage1.py:980`）调用；eval 走 `_render_target_views`(1012)/EPA(1078)，**训练路径独占、eval 天然隔离** | ✅ 简化 | §5 已删门控，bg 开关由 config 直接驱动 |
| 3 | **warmup「到步自动开」做不到零侵入**——训练循环在官方 `train.main()`（13 号转调，不能改），model 无 step 感知；计数器 hack 在 ckpt 恢复时清零重数（真坑） | 🔴 新发现 | §7.2 改为**两段训练**（复用 E3 C5K ckpt 起步 + 换 E7 yaml 恢复） |
| 4 | **梯度自检方法改进**：比「固定 seed 两次 forward」更干净的自检 = random 分支里把 `rand` 强制换成 `ones`，结果须与白背景分支**逐位一致**——直接验证 bg 传递链路（含 backward 复用 ctx） | ✅ 新增 | 落地自检清单首项 |
| 5 | **bg_colors 形状细节**：`bg_colors[ib,iv]` 是 (3,)，`backgrounds=` 需要 (1,3)——`unsqueeze(0)` | 🟡 细节 | §5 已写 |
| 6 | **`grad_alphas` 可能为 None**（alphas 未被使用，如 E3 权重 0 时）——backward 必须处理 None 单路/两路分派 | 🟡 细节 | §5 已写 |
| 7 | **ED 通道不受 random bg 影响**：`render_mode="RGB+ED"` 时 backgrounds 只作用 RGB 三通道，ED 通道 alpha 积分 gsplat 自动处理（`gaussians.py:77` 注释） | ✅ 无坑 | 无需处置 |
| 8 | **DDP 各 rank rand 序列**：独立随机或巧合相同，均无害（各 rank 数据本就不同） | ✅ 无坑 | 无需处置 |
| 9 | **E3 的 yaml 落点**未核实（E7 yaml 从它复制加两项）；**E3 C5K ckpt 在黄区是否可见**未核实（§7.2 第一段依赖）；**官方 resume 是否恢复 dataloader shuffle 状态**未核实 | 🟡 待核实 | 落地时核实，不阻塞设计 |

**本轮结论**：设计无结构性错误，1 处文档错误已修；「两段训练」替代「step 钩子」
后零侵入纪律完整；待核实 3 项均不阻塞设计、落地时现场核实。**唯一待峰哥决策项：
排期**——E5 正训往 120K（已到 80K），E7 从零/C5K 起步 120K ≈ 同级资源，黄区
单机卡分配怎么排（等 E5 完再上 E7，还是分卡并行）。
