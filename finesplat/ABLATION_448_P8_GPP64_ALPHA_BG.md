# ABLATION_448_P8_GPP64_ALPHA_BG.md — E7：随机背景 + alpha_dense_loss（同事提案）

> 独立消融实验文档（2026-12-16 立项）。编号占用：E6 = DEPTH_SUPERVISION（深度监督，
> 见 `ABLATION_448_P8_GPP64_DEPTH_SUPERVISION.md`，2026-12-17 由「深度注入」更名）；**E7 = 本文档**；E5 cascade 见
> `ABLATION_448_P8_GPP64_CASCADE.md`，P4 等后续候选编号顺延。

## 0. 状态速查

| 项 | 状态 |
|---|---|
| 设计 | ✅ 已与真实代码核对（2026-12-16），差异清单见 §2 |
| 焊死决策 | ✅ 峰哥 2026-12-16 拍板，见 §4（**21:57 训练方式变更**：从零训 → C80K 微调，见 §12） |
| 代码落地 | ✅ 已实施（12c/yaml/01g/13/14b/15b，见 §5） |
| 训练 | 🔄 进行中（60K/120K）：alpha 三指标全程水平（起点即饱和，机制解释与病灶定位见 §13） |
| 待确认 | ✅ 全部闭合（§7.4 权重已推导焊死 0.1 主档，冒烟仅 sanity check） |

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
| 1 | **基座** | **E3 C80K ckpt weights-only init**（与 E5 同款策略：E5 的 81 号 --m1-src 同款存档 `ckpt_0000000000080000.pt`），与 E5（cascade）平行，不是 E5 叠加 |
| 2 | **权重** | `alpha_dense_loss_weight` **0.01–0.1 起步**（具体值开冒烟前定，见 §7.4） |
| 3 | **warmup** | **取消**（变更记录见 §7.2/§12）：C80K 起点几何已成熟（PSNR ≈19.9），「保护早期几何学习」的必要性消失；**全程同开** random bg + alpha loss（step 0 起） |
| 4 | **主判定** | **不是 PSNR 提升**：DL3DV heldout ≥ E3 C80K **起点** −0.1dB（不劣化）+ alpha 分布向 0/1 集中（histogram）+ ED 多视角自洽性改善（**已降级**：DL3DV/海思两边都无 dense GT depth，见 §7.3）。⚠️ 微调范式归因 caveat 见 §12.3 |
| 5 | **训练方式** | **E3 C80K ckpt 续训微调，跑 120K 全程**（峰哥 2026-12-16 **21:57 拍板**，与 E5 相同策略；取代原「从零训 120K」案，见 §7.1 变更记录） |
| 6 | **文档归属** | 独立成文（本文档），不写进 CASCADE.md——是新的消融实验，不是 cascade 内部分支 |
| 7 | **评测链路** | 70 号零改动直接评（state_dict 与 E3 同构）；海思 v2 34 例 self 口径沿用 E5 防作弊口径 |
| 8 | **batch** | **4卡×2=8 焊死**（峰哥 22:1x 拍板）：B200 192GB 显存富裕不构成改 batch 的理由——变量最小原则，拉 batch 改变梯度噪声尺度、破坏与 E3 C80K 起点曲线的可比性（判据锚点作废）；E3 配方逐字继承 |

## 5. 落地改动清单（✅ 已实施，2026-12-16；行号按 **2Xplat 仓**修正，见 §10）

⚠️ **行号修正（三轮审查发现）**：本文档 §2/§3 引用的 `stage1.py`/`stage2.py` 是
**FineSplat 仓**（同事路径 `C:\code\FineSplat`）的文件；E3/E5 训练主仓是
**2Xplat**（`C:\code\2Xplat`），它**没有** stage1.py/stage2.py——`TwoExpertModel`
全部实现都在 `model.py` 单文件里。映射：`stage1.py:914`→`model.py:943`
（`_render_and_compute_loss`）、`923`→`952`（apply）、`937`→`966`（loss_computer）、
`980`→`1022`（`_training_forward` 调用点）、`963`→`1001`（`_render_target_views`）、
`1078`→`1148`（EPA）。**`stage2.py:674` 波及项消失**（2Xplat 无 stage2.py）。

落地形态：**零侵入注册薄壳**（与 E5 的 12b 同款纪律），官方仓一行不改：

| 产物 | 内容 |
|---|---|
| `finesplat/12c_register_alpha_bg_model.py` | ① 独立 `GaussianRendererAlphaBg(torch.autograd.Function)`——render/forward/backward 的 E7 版，**不 patch 官方类**（无 monkey-patch 副作用）；官方 `GaussianRenderer` 在同进程继续原行为（eval 路径 `model.py:1001/1148` 不受影响）② `AlphaBgTwoExpert(KC)` 薄壳——只 override `_render_and_compute_loss`（训练独占路径，model.py:1022），解包两路 + background 参数 + alpha_dense_loss 自算 + **保留官方 opacity_loss 正则（model.py:968-976，三轮审查补的遗漏）** ③ register()——与 KC 共存同一 ENTRY_MODULE（复用 KC 类对象，`issubclass=True` 实测）④ `_selfcheck`——构造冒烟（state_dict 与 KC 同构/config 两键读取）+ rand→ones 等价自检 + 形状/梯度通路冒烟 |
| `finesplat/configs/stage1/exp448_p8_gpp64_alpha_bg.yaml` | 从基线 2xplat.yaml 复制，仅 3 处差异：wandb_exp_name + `train_background: "white"`（占位）+ `alpha_dense_loss_weight: 0.0`（占位）；01g 63/63 项全过（含新增 §12.5 E7 两键段） |
| `finesplat/01g_check_exp448_2xplat_config.py` | `_CN_OK` 加 `AlphaBgTwoExpert`（第三合法值）+ §12.5 E7 两键可选断言（成对出现/取值合法/机制变量开关合理性警告） |
| `finesplat/13_exp448_train.py` | `_REG_MAP` 三选：cascade→12b、**alpha_bg→12c**、无 env→12 |
| `yellow_hisi_b200/14b_smoke_alpha_bg.sh` | E7 冒烟：强制 ENTRY=alpha_bg；torchrun 前**先跑 12c 自检硬门**（rand→ones 等价）；`HISI_B200_ALPHA_W` 两档对比（§7.4）；bash -n 语法过 |
| `yellow_hisi_b200/15b_formal_alpha_bg.sh` | **单段微调范式**（§12 变更后的实现，21:57 拍板）：`mvp_weights_path` 指向 E3 C80K 存档（weights-only init，step 0 起），0→120K 全程 E7 语义（bg=random w>0）；事故续跑按本目录 ckpt 自动走 resume_ckpt（与 15 号同款语义）。E3_C80K 默认 E5 的 81 号 --m1-src 同款路径，存在性+大小（>100MB）检查；P1~P3 精简硬门；bash -n 语法过、旧两段变量零残留 |
| 新增：alpha histogram 监控 | 训练侧 `loss_metrics.alpha_mean/alpha_sat` 已挂 edict（**log_to_console 是否带出【待核实】**，14b 冒烟 §5④ 会确认）；评测侧 histogram 工具脚本——未写，判据落地前补 |

**自检结果（2026-12-16，本机 WSL + 2Xplat）**：构造冒烟全过（state_dict 与 KC
同构 163 键 = 229−VGG66、config 两键读取、register 链路 `issubclass=True`、
importlib 取类路径）；**渲染自检降级跳过**——本机 env 无 CUDA toolkit（gsplat
disabled，`_C=None`），rand→ones 等价/形状/梯度通路**在黄区 14b 冒烟跑全量**
（同款自检，黄区 gsplat 1.4 fork 扩展已编好）。

## 6. 风险

- **量级警告**：|1−α|.mean() 初始 ~0.3–0.5（含死区常数），l2_loss 初始
  ~0.05–0.1。权重 1.0 会主导梯度 → 已焊死 0.01–0.1 起步（§4.2）。
- **PSNR 可能掉**：α→1 强正则可能牺牲 photometric 拟合（容量被拿去解释透明
  度）。已焊死「主判定不是 PSNR 提升」（§4.4）——判负口径是 heldout 劣化超
  0.1dB，不是「没涨」。
- **lazy-solution 吸引子（主路径风险回归）**：21:57 拍板改微调范式后，此风险
  从「被规避」变为**主路径风险**——C80K 时半透明偷懒解已学成 80K 步，可能
  是吸引子，alpha_dense 掰不掰得动是 E7 核心未知数。**早期信号清单见 §12.2**：
  前几百步 photometric loss 跳高回落速度 + alpha_mean/alpha_sat 响应；若数 K
  步内 alpha 分布纹丝不动 = 吸引子掰不动的证据，触发权重上调/ramp（§8 backlog）。
- **死区常数干扰曲线解读**：alpha loss 显示值 baseline ≠ 0，勿误读为不收敛。

## 7. 待确认点（前三项 2026-12-16 21:2x 峰哥拍板闭合，仅 7.4 留冒烟时定）

### 7.1 训练方式 ✅ 已闭合（**21:57 变更**）：方案 B——E3 C80K 续训微调 120K

- **方案 B：拿 E3 C80K ckpt 续训微调，跑 120K 全程（与 E5 相同策略）**。
  **峰哥 2026-12-16 21:57 拍板采用**，取代 21:2x 的方案 A。实现 =
  `mvp_weights_path` 指向 E3 C80K 存档 weights-only init（train.py:39 的
  `load_ckpt` 读 ema 键），step 0 起、optimizer/EMA/lr cosine horizon=120000
  全新——**不是断点 resume**。
- ~~方案 A：从零按 E3 配方训（120K 全程）~~。**否决（21:57）**。原理由
  （归因干净、C 档曲线同起点可比）随之失效；省资源 + 与 E5 策略一致的考量
  胜出。
- **lazy-solution 吸引子风险随之成为主路径风险**（原方案 B 的否决理由转化
  为监控项）：C80K 时半透明偷懒解已学成 80K 步，可能掰不动。**早期信号清单
  与判读见 §12.2**。
- **正面论点（补充记录）**：微调范式其实更贴近同事提案的应用场景——同事要
  解决的就是「已训好 E3 模型的 opacity 不饱和」，续训范式直接回答「alpha_dense
  能否整改成熟模型」，这是从零训（预防范式）回答不了的问题。
- **代价（归因 caveat）**：微调范式下 heldout 提升无法区分「alpha 机制收益」
  与「多训 120K 的通用收益」；严格归因需「E3 白背景续训 120K」对照组
  （§8 backlog）。主判定锚定在 **C80K 起点**（不劣化 + alpha 改善），不为
  PSNR 提升背书。

### 7.2 开关节奏（warmup 与 bg 何时 random）✅ 已闭合（**21:57 变更**）：取消 warmup，全程同开

- **原案（方案 Y，K=5K，两段训练实现）已废止**——它依附于从零训范式；21:57
  改微调范式后，「前 5K 步与 E3 曲线重合可对比」的前提不存在了。
- **新结论：取消 warmup，step 0 起全程同开 random bg + alpha loss**。理由：
  warmup 的原始动机是「避免早期几何学习被二值先验压歪」；C80K 起点几何已
  成熟（PSNR ≈19.9），不存在「早期几何学习」阶段，warmup 必要性消失。
  「同步开」的精神保留（bg 与 alpha loss 不分离引入顺序），只是起点从
  「从零训的第 5K 步」变为「续训的第 0 步」。
- 原「到步自动开做不到零侵入」的二轮审查结论、以及 15b 曾按两段实现的历史，
  记录于 §12 变更节，不再作为现行设计。

### 7.3 ED 精度判据的数据源 ✅ 已闭合：两边都无 dense GT depth，判据降级

- DL3DV heldout 与海思 v2 34 例**均无 dense GT depth**（峰哥确认）。
- 「ED 精度改善」判据**降级**：主判定两条 = ① DL3DV heldout ≥ E3 C80K −0.1dB
  （不劣化）② alpha 分布向 0/1 集中（histogram）；ED 改看**无 GT 的多视角自洽
  性**（同一场景不同 target 视角的 ED 一致性，作为辅助观察指标，不做判据）。

### 7.4 权重具体值 ✅ 已闭合（2026-12-16 22:1x 推导焊死）：**0.1 主档**

峰哥提问「期望是把不透明度拉高，建议定多少」——推导如下（微调范式 C80K
起点的前提）：

- **建议 0.1 起步**，五条依据：
  ① 几何已成熟，不存在「早期学习被二值先验压歪」的顾虑（warmup 取消同理）；
  ② lazy 吸引子是主路径风险——存量偷懒解需要够大的推力掰动；§12.2 原处置
     阶梯的终点本来就是 0.1，直接 0.1 省一轮；
  ③ `|1−α|` 的梯度是 sign 恒定的**常数硬推**（不随 α 减小衰减）——在中间态
     像素上硬推必胜 L2 柔推，正是掰 lazy 解需要的；
  ④ σ 已近饱和（bias=4.0 出生 0.98 + 80K 演化），alpha_dense 的实际梯度集中
     在中间态/空洞像素（饱和区推力≈0）——0.1 打在「该推的地方」，对已饱和区
     几乎无干扰；
  ⑤ **量级核算（上限论证）**：C80K 时 photometric l2 ≈ 0.01（PSNR≈19.9）；
     alpha_dense 初值 ≈ 空洞+存量中间态占比 ≈ 0.05–0.15（微调起点远低于从零
     训的 0.3–0.5）→ **0.1 档梯度贡献 ≈ 0.005–0.015，与 photometric 同量级**——
     这是「强推力」的上限，再大就反客为主主导总 loss。0.03 档贡献 ≈
     0.0015–0.0045（photometric 的 1/7–1/3），推力偏弱。
     ⚠️ **实测修正（2026-12-17，§13.2a）**：0.05–0.15 的前提是把「从头训练早期」
     的占比错套到 C80K 成熟解起点——实测初值恒 0.0（空洞+中间态≈0）。上限论证
     仍成立（**若**有中间态时 0.1 是强推力上限），但实际梯度贡献=0。
- **冒烟角色修正**：0.1 = 主档（链路验证 + photometric 跳高回落 sanity check）；
  0.03 = 下限对照（仅当主档回落异常——不回落或持续恶化——才降档）。
  ⚠️ 冒烟 200 步内 alpha_sat 变化有限，**不指望冒烟出 alpha 响应结论**；真正
  的响应判读窗口是开训后前 1–2K 步（§12.2）。
- 15b 默认值已同步改为 0.1。

## 8. backlog（E7 相关）

- E7a/E7b 归因拆分（仅随机背景 vs 随机+alpha loss）。
- E5+E7 叠加（cascade 基座上开随机背景 + alpha loss）。
- alpha loss 的调度曲线（常数 vs ramp）。
- alpha loss 的 mask 变体（只统计 α>0 像素，剔除死区常数；同事原文是全图 mean，
  变量最小原则下先用全图版）。
- **E7b 对照（张力归因，§11.5）**：若 opacity_loss 曲线 vs E3 同阶段异常升高 /
  σ 直方图不两极分化 / heldout 露馅劣化——做对照：移除 opacity_loss 或提权到
  0.01，验证 floater 对冲是否真因。
- **对照组：E3 白背景续训 120K（微调归因，§7.1/§12.3）**：微调范式下 heldout
  提升无法区分 alpha 机制收益与多训通用收益；E7 主判定通过后若要给机制收益
  定量，补跑「E3 C80K init + 白背景 + 无 alpha loss 续训 120K」，两者 heldout
  差值才是 alpha 机制的净收益。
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

## 10. 第三轮审查 / 落地记录（2026-12-16 21:5x，代码实施期）

> 排期已闭合：峰哥停 E5，E7 独占卡。本节记录代码实施期的 5 个新发现与自检结果。

| # | 发现 | 等级 | 处置 |
|---|---|---|---|
| 1 | **两仓差异**：`C:\code\FineSplat`（同事路径）有 stage1/stage2.py **无 model.py**；`C:\code\2Xplat`（E3/E5 训练主仓）有 model.py **无 stage1/stage2.py**——`TwoExpertModel` 全在 model.py 单文件。本文档此前的 stage1.py 行号引用实为 FineSplat 仓，2Xplat 映射见 §5 头部 | 🔴 重要修正 | §5 行号全部映射到 model.py；**`stage2.py:674` 波及项消失**（2Xplat 无 stage2.py） |
| 2 | 🔴 **opacity_loss 遗漏**：2Xplat `model.py:968-976` 有随机方向 opacity 正则（`_spherical_harmonics` + sigmoid mean × 0.001，加进 loss）——FineSplat 的 stage1.py **没有**此项，首轮 override 漏了。E3 配方含此项，缺了变量不干净。~~张力注意：方向相反~~ → **经 §11 专项分析：主体协同、局部对冲（floater），保留 0.001 不动 + 3 项监控** | 🔴 配方遗漏 | 12c 已补同款段；张力分析见 §11（同事汇报口径 §11.6） |
| 3 | **gsplat 版本兼容**：本机 gsplat **1.5.3** 断言 `opacities==(N,)`（rendering.py:285），官方 render 传 `(N,1)` 在本机**同样炸**（实测验证）——非 12c 的 bug；黄区 1.4 fork 接受 `(N,1)`（E3 实证）。12c render 做 D=1 squeeze 到 `(N,)` 的恒等变形（两版本兼容）【理论等价，黄区对拍待核实】 | 🟡 兼容性 | 12c render 已加兼容分支（注释标注） |
| 4 | **自检判据修正**：「229 键」是含 VGG 66 键的绝对口径；自检绕开 perceptual_loss 时期望 = KC 参考实例键集（163）——硬判据改为「与 KC 同构」，229 降为注释 | ✅ 修正 | 12c 自检已改 |
| 5 | **register 类对象复用**：初版 `mod12.register()` 与 `kc._make_class()` 各生成一次动态类 → `issubclass(AlphaBg, KC)=False`（两个独立类对象，无害但不干净）；改为复用 ENTRY_MODULE 里已注册的 KC 类对象 → `True` | ✅ 修正 | 12c register 已改 |
| 6 | **自检结果**：本机 WSL（finesplat env，torch 2.8.0+cu128）构造冒烟全过；渲染自检降级跳过（本机无 CUDA toolkit，`_C=None`）——rand→ones 等价/形状/梯度通路**在黄区 14b 冒烟跑全量**（同款自检硬门） | ✅ 状态 | 见 §5「自检结果」段 |
| 7 | 🔴 **自检判据假失败（黄区实测，22:2x）**：14b 自检**全过**（逐位一致），15b 同一自检**偶发失败**（opacity.grad max\|Δ\|=**5.82e-11**）。根因 = backward atomicAdd 累加顺序非确定，float32 梯度固有噪声 eps·\|grad\|≈1e-11——`torch.equal` 逐位判定必然偶发假失败（同一脚本两次运行结果不同 = 非确定性的直接证据）。真分支差异（头号坑）的 Δ=O(0.1)（bg 项完全不同），与噪声差 **9 个数量级**；且 renderings/alphas 一致已证 bg 传递自洽。盲区来源：本机渲染自检降级跳过，`torch.equal` 从未在真 GPU 上验证过 | 🔴 判据 bug | 12c 判据改 **max\|Δ\| ≤ 1e-6 容差**（比噪声大 1000 倍稳定放行、比真分歧小 5 个数量级可靠拦截）；顺手修 447 行 alphas.detach() UserWarning（黄区实测无害警告） |

**落地状态（2026-12-16 收尾）**：代码全部就绪（12c/yaml/01g/13/14b/15b），
py_compile + bash -n + 01g 63/63 全过，本机构造冒烟全过。**未闭合项**：
① 渲染自检全量（rand→ones 等价）在黄区 14b 跑——这是开训前的头号硬门；
② `alpha_mean/alpha_sat` 监控是否被官方 log_to_console 带出【待核实】（14b §5④
确认）；③ alpha histogram 评测工具脚本未写（判据「向 0/1 集中」落地前补）；
④ `HISI_B200_E3_C5K` 指向 E3 存档 C5K ckpt 的实际路径待峰哥确认（不给则第一段
从零跑 5K，等价复刻）；⑤ E3 C80K 的 DL3DV heldout 精确数字（判据锚点）引用待回填。

## 11. opacity_loss 与 alpha_dense_loss 的张力分析（峰哥提问专项，2026-12-16 21:5x）

> 问题：§10 #2 发现 2Xplat `model.py:968-976` 的随机方向 opacity 正则（压 opacity）
> 与同事的 alpha_dense_loss（推 α→1）方向相反——会带来什么影响，如何处理？
> 本节给出结论：**主体是协同不是对冲，真冲突收敛在 floater 小区间且量级悬殊；
> 保留 0.001 不动，加 3 项监控，backlog 留对照实验。**

### 11.1 三项事实核查（全部源码/yaml 核实，分析前提）

| # | 事实 | 来源 | 含义 |
|---|---|---|---|
| 1 | **正则形式**：`rand_dirs` 随机方向做 SH eval → `sigmoid().mean()` × 0.001 加进总 loss | `model.py:968-976` | 语义 = 推所有高斯的 opacity logit → 0（清空/稀疏化先验）；`mean()` 按高斯总数 N（数十万级）分摊 |
| 2 | **`opacity_degree: 0`**（E3/E4/E5/E7 全部 yaml 一致，注释明写 "view-independent opacity"） | `exp448_p8_gpp64_alpha_bg.yaml:63` 等 | SH 只有 DC 项（(0+1)²=1 个系数）→ **`rand_dirs` 采样在数学上退化为方向无关的普通 opacity 正则**——「SH 方向分化作弊通道」（训练方向高 σ、其它方向低 σ 的双面幽灵解）**不存在**，无需担忧 |
| 3 | **`opacity_bias: 4.0`** → 初始 σ ≈ sigmoid(4) ≈ 0.982 | `exp448_p8_gpp64_2xplat.yaml:112` | 高斯**出生即近饱和**；sigmoid 在 0.98 处梯度 ≈ 0.018，opacity_loss 对已饱和高斯的回压 ≈ 0 |

### 11.2 作用对象辨析：两个 loss 不在同一层

- **opacity_loss** 作用在**高斯级属性** σᵢ（单个 logit），推 → 0；N 个高斯 mean。
- **alpha_dense_loss** 作用在**像素级 compositing 覆盖** α = Σᵢwᵢ（一条光线上
  所有高斯的累积不透明度），推 → 1。
- 关键洞察：α → 1 **不需要**路径上所有 σ 都大——少数 σ → 1 即可饱和。所以
  「方向相反」是表象：**两个 loss 可以同时被满足**（少数大 σ 的饱和高斯 +
  大量 σ → 0 的清空高斯），而且这个联合解正是双方都偏好的健康状态——
  **稀疏的不透明表面**。

### 11.3 三区分析：协同区、加速区、对冲区

**a) 表面区（协同，不是对冲）**：alpha_dense 保住（甚至推大）路径上的少数 σ；
opacity_loss 把其余高斯清向 0。单个高斯 σ → 1 对 opacity_loss 均值的增量
≈ 1/N ≈ 0——**opacity_loss 根本不阻止个别高斯饱和**。合力指向清晰稀疏的表面。

**b) 中间态 σ ∈ (0.1, 0.9) 区（张力反向，但变成加速器）**：此时 sigmoid 梯度
不小，opacity_loss 的下压真实存在（每步每 logit ≈ 0.001×sigmoid′≈2.5e-4
下移，120K 步累积可观）；alpha_dense 经 compositing 链 wᵢ = αᵢΠ(1−αⱼ) 上推。
预测净效果：**σ 分布加速两极分化**——中间态被两股力分别拉向 0 和 1，半透明天国
被双向掏空。这恰好是判据「alpha 分布向 0/1 集中」想要的形态——**此处的张力
不是损害，是加速**。

**c) floater/雾区（真对冲，量级悬殊）**：白背景 E3 里 floater 以半透明拟合
背景色，opacity_loss 是唯一的主动清雾力量。E7 随机背景下 floater 像素的
photometric 最优解变成「σ → 1 且不透明伪装成背景色」——与 opacity_loss 的
清除方向纯相反，且 photometric 压力量级碾压 0.001。后果：floater 从「半透明雾」
变成「不透明伪装色块」，**opacity_loss 的清雾能力被削弱**；几何上 floater 仍在
原位，只是换了存在形式。heldout 风险有限：feature 的 SH degree=1 方向分化弱，
伪装色块在新视角下颜色大体一致，不至于瞬间露馅，但仍是劣化来源。

### 11.4 量级估算（数值不悬殊，梯度通路有差异）

| 项 | loss 初值量级 | 梯度通路 |
|---|---|---|
| opacity_loss | ≈ 0.001 × 0.98 ≈ 1e-3（bias=4.0 下） | **直接** δσᵢ，1:1 不稀释 |
| alpha_dense_loss | ≈ 0.03 × (空洞率+中间态占比) ≈ 0.01–0.02 ⚠️ 实测修正：C80K 起点空洞+中间态≈0，实际值恒 0.0（§13.2a） | 经 compositing 链稀释到路径上所有高斯 |

loss 值差 10–20 倍，但 **opacity_loss 的 1:1 直接梯度其实不弱**——对冲时它对小
σ 高斯的下压有真实存在感（见 b 区）。所以不能说「alpha_dense 碾压所以
opacity_loss 可以删」——它是清空侧唯一力量（alpha_dense 对死区像素无梯度通路，
见 §2）。

### 11.5 处理决策：保留 0.001 不动 + 3 项监控 + backlog 对照

**保留不动（方案 1）**，理由三条：
① E3 配方一致性是 E7 归因的生命线，删了变量不干净；
② degree=0 + bias=4.0 下，实际冲突收敛在 floater 小区间，主体是协同非对冲；
③ opacity_loss 是「清空」方向唯一的力量（alpha_dense 只有推饱和的力），删了
全局雾失去制衡。

**落地后 3 项监控**（判断是否失衡）：
① **opacity_loss 曲线 vs E3 同阶段**：若 E7 显著高于 E3，说明 alpha_dense 把
全局 σ 抬上去了（张力失衡信号）；
② **σ 直方图两极分化**：随训练中间态减少 = 协同成立的直接证据（与 alpha
histogram 判据互补，一像素一高斯两个层面）；
③ **heldout − self PSNR 差值 vs E3**：伪装 floater 若在 heldout 露馅会在此
现形。

**backlog 新增 E7b 对照**：若监控显示失衡，做对照实验——移除 opacity_loss 或
提权到 0.01，验证张力来源归因。

### 11.6 给同事的汇报口径（一段话版）

「你提的 alpha_dense_loss 和官方已有的 opacity_loss（随机方向 SH 采样 ×0.001，
压 opacity）方向上确实相反，但核对源码后没有那么可怕：第一，opacity_degree=0，
opacity 是方向无关的，不存在『训练视角不透明、其它视角透明』的双面幽灵通道；
第二，两个 loss 作用层不同——一个压单个高斯的 σ，一个推像素覆盖 α，而 α 饱和
只需要少数 σ 饱和，两者可以同时满足，联合解就是稀疏不透明表面这个健康状态；
第三，真正的对冲只在 floater 上——随机背景下 floater 会伪装成不透明背景色块
而不是被清掉，opacity_loss 的清雾力被削弱，但量级悬殊、影响有限。所以我们保留
0.001 不动，跑起来后用三条监控判断是否失衡（opacity_loss 曲线异常升高 /
σ 直方图 / heldout 露馅），失衡再做对照。」

### 11.7 与既有文档的关联修正

- §10 #2 的「方向相反」简述以本节为准（主体协同、局部对冲）。
- backlog §8 补 E7b 细化条目（见下）。
- §2 死区常数分析与本节互补：bias=4.0 下 σ 出生 0.98，alpha_dense 初值主要
  = 空洞像素占比——监控读数时记得这个非零 baseline。

### 11.8 微调范式下的适用性注记（21:57 变更后补充）

本节推导的起点条件是「随机初始化（σ 出生 0.98 但几何未成形）」；21:57 改
**E3 C80K 续训**后起点变为「成熟解」——核心结论不变，但有两点状态差异：
① b 区（中间态加速分化）的前提「σ 分布已有 80K 步演化」——C80K 时分布已部分
两极分化，alpha_dense 面对的是**存量中间态**而非增量形成，分化加速的结论仍
成立但观察窗口更短（看前几千步的变化率即可判读）；② c 区 floater 对冲更显著
——C80K 的 floater 已存在且已学成半透明形态，「伪装成不透明色块」的整改
压力从训练第 0 步就满负荷，与 opacity_loss 的对冲全程在线。§12.2 的早期信号
清单即按此起点条件设计。

## 12. 范式变更记录（峰哥 2026-12-16 21:57 拍板：从零训 → C80K 微调）

### 12.1 变更对照表

| 项 | 原案（21:2x 拍板） | 新案（21:57 拍板，现行） |
|---|---|---|
| 训练方式 | 从零按 E3 配方训 120K（方案 A） | **E3 C80K ckpt 续训微调 120K**（方案 B，与 E5 同款策略：81 号 --m1-src 同款存档） |
| 实现入口 | —（官方从零启动） | `mvp_weights_path` 指向 E3 C80K weights-only init（train.py:39 `load_ckpt` 读 ema；step 0 起、optimizer/EMA/cosine horizon=120000 全新，**非断点 resume**） |
| warmup/节奏 | 方案 Y：前 5K 复刻 E3，第 5K 同开（两段训练实现） | **取消 warmup，step 0 全程同开**（几何已成熟，保护早期学习的动机消失；同步开精神保留） |
| lazy 吸引子 | 被从零训规避 | **主路径风险**，配早期信号监控（§12.2）与处置阶梯 |
| 主判定锚点 | E3 C80K −0.1dB（C 档曲线同起点对比） | E3 C80K **起点** −0.1dB（不劣化）+ alpha 集中；归因 caveat 见 §12.3 |
| 15b 脚本 | 两段（phaseA=white 5K / phaseB=random 120K） | **单段**（mvp_weights_path=E3 C80K；事故续跑按本目录 ckpt 自动 resume） |
| 随之失效项 | — | E3 C5K 复用路径、reset dataloader shuffle 待核实项、PHASE1_STEPS/HISI_B200_E3_C5K 变量（已删） |

### 12.2 lazy 吸引子的早期信号清单（启动后前几百步～2K 步人工看）

C80K 时半透明偷懒解已学成 80K 步，alpha_dense 掰不掰得动是 E7 核心未知数。
启动后按本清单判读（判读周期：前几百步看回落、前 1–2K 步看 alpha 响应）：

- **photometric loss 跳高回落**：random bg 切换瞬间 photometric loss 跳高
  （半透明像素混入随机色，**预期现象**）；**回落速度 = lazy 解松动速度**——
  几百步内回落大半 = 良性；上千步不回落 = 警报。
- **alpha_mean/alpha_sat 响应**：前 1–2K 步 alpha_sat 应有可见上升（向饱和走）；
  纹丝不动 = 吸引子掰不动的证据。
  ⚠️ **作废（实测 2026-12-17）**：alpha_sat 从起点就是理论上限 0.5，没有上升
  空间——本信号项无效，判读只看 photometric 回落与 §13.3 的 σ 分布。
- **alpha_dense_loss 显示值**：初值 ≈ 空洞占比 + 存量中间态占比（§11.7/§11.8）；
  持续不降或反升 = 异常。
  ⚠️ **实测修正**：C80K 起点空洞+中间态≈0，实测恒 0.0 且 60K 不变——这是
  稳态（§13.2a），不是「不响应」；lazy 判读已移到高斯级 σ（§13.3）。
- **处置阶梯**（§7.4 已焊死 0.1 起步，原「0.03→0.1 上调档」失效）：① ramp
  调度（权重随步数爬升，§8 backlog）② 仍不动则记录「吸引子证伪」归档——
  机制在成熟解上掰不动本身是**有信息量的负结果**，E7 按此判负，不虚报。

### 12.3 归因 caveat（汇报必带）

- 微调范式下 heldout 提升**无法区分**「alpha 机制收益」与「多训 120K 通用
  收益」——这是微调范式换到的资源效率与场景贴合度所付出的归因代价。
- 因此主判定**锚定 C80K 起点**：heldout 不劣化 + alpha 分布改善 = 机制成功；
  **不为 PSNR 提升背书**。
- 严格归因的对照组 =「E3 C80K init + 白背景 + 无 alpha loss 续训 120K」
  （§8 backlog）——E7 主判定通过后若要给机制收益定量，补跑此对照，两者
  heldout 差值才是 alpha 机制净收益。

## 13. 实测发现（2026-12-17，60K 训练中途）：alpha 三指标全程水平

### 13.1 观测（峰哥用 PLOT_ALPHA=1 绘制）

训练至 60K step，`alpha_dense_loss` / `alpha_mean` / `alpha_sat` 三条曲线
**全程几乎水平**：分别稳定在 ≈0.0 / ≈1.0 / ≈0.5。

⚠️ **图读数精度局限（2026-12-17 11:3x 修正）**：16 号原版把三键画在**同一栏**
共享 y 轴，autoscale 被 alpha_mean(≈1) 撑到 [0,1.05]——dense_loss 的 0.001
量级波动被压成贴线。所以图上"恒 0.0/1.0"**不排除实际是 0.001–0.0025 与
0.9975–0.999**（坐标分辨率不够）。同事同配方复现 2K 步实测 dense_loss 在
0.001–0.0025 波动——证实这个量级真实存在。16 号已拆两栏修复（dense_loss
独立 autoscale，本机冒烟验证波动可见）。真实值以**文本日志 6 位小数**为准。

### 13.2 机制解释：数值自洽，起点即饱和（不是 log bug）

三值的数学关系（12c 定义，alphas = 渲染图 alpha 通道 = **像素级 compositing
累积覆盖率** Σwᵢ，非单个高斯 σ）：

| 指标 | 观测值 | 含义 |
|---|---|---|
| alpha_mean | ≈1.0 | 所有像素被覆盖且累积不透明 |
| alpha_sat = \|α−0.5\|.mean() | ≈0.5 | **理论上限就是 0.5**（α∈{0,1}）——所有 α 都在两端；结合 mean=1，几乎全 α≈1 |
| alpha_dense_loss = \|1−α\|.mean() | ≈0.0 | 同上互证 |

三者精确互证 ⇒ **像素级 α 从 C80K init 第 0 步起就是饱和的**，60K 步无可变
空间。这正是 §11.7 推导过的起点状态（opacity_bias=4.0 出生 σ≈0.98 + per-patch
密集覆盖），实测把推导里「空洞占比」高估的那点修正为 ≈0（C80K 成熟解无空洞）。

**两个机制因此都打空**：
- `\|1−α\|` 在 α≈1 处梯度 ≈0（abs 在 0 处 subgradient 为 0）→ alpha_dense_loss
  无推力；
- random bg 杠杆 = (1−α)·bg_rand 混入项，α≈1 时混入≈0 → photometric 方差
  放大也无对象。
- **交叉验证**（可自查）：train photometric loss 曲线在切 random bg 后应与
  E3 白背景同段**几乎重合**（混入项≈0 的直接证据）。

### 13.2a 「起点不应该是 ~0.1 吗」——起点即近饱和，此前估算是适用条件错误

峰哥实测疑问（2026-12-17）：§7.4 估算 alpha_dense 初值 ≈ 0.05–0.15，图上却恒
0.0。**0.0（实为 ≤0.0025 量级）才是对的，估算的适用条件错了**：

1. **数值自洽（修正后表述）**：若文本日志打印 alpha_mean=1.000000，则 α∈[0,1]
   均值取到上界必然全像素 α=1、|1−α|≡0 严格成立。**但图读数无法分辨
   1.000000 与 0.998**（§13.1 共享轴压扁）；同事复现证明同一配置下实际存在
   0.001–0.0025 量级残差——即 alpha_mean≈0.9975–0.999（≈0.1–0.25% 像素未饱和
   或全体 α≈0.999）。**修正：「全 α=1 的严格推断」降级为「≥99.7% 覆盖的
   近饱和」**；核心结论不受影响（|1−α| 在 α≈1 处梯度≈0，0.1×0.002=2e-4 的
   梯度贡献对 photometric≈0.01 仅 2%，机制基本打空的判断不变）。
2. **估算前提的适用条件错误**：§7.4/§11.4 的「空洞+存量中间态占比 ≈ 0.05–0.15」
   前提适用于**从头训练的早期**（覆盖不全、σ 未分化，E3 前 5K 量级）；
   **不适用 C80K 成熟解 init**——80K 步里：① photometric 早已把空洞填平
   （空洞像素颜色=背景，与 GT 差异大、L2 梯度大，推高斯覆盖是最高优先级的
   梯度信号）；② opacity_loss × 0.001 已把 σ 两极分化（表面→1、废高斯→0）。
   所以 C80K 的「空洞+中间态」占比实测 ≈0——**预估偏高不是数值错误，是把
   从头训练的占比前提错套到了微调范式起点上**。
3. **稳态解释（60K 基本水平的原因）**：opacity_loss 稀疏化压出的个别新空洞
   会被 random bg 下 photometric 梯度立即填回（空洞色与 GT 差异最大），系统
   稳态钉在 α≈1；|1−α| 在 α≈1 处梯度≈0，alpha_dense 自身无实质推力。图上
   「连抖动都没有」实为共享轴压扁（§13.1）——残差波动（0.001↔0.0025，2.5×
   范围）是 batch 采样方差（随机场景/target/bg）的正常表现，同事的复现图
   （独立坐标）证明这个波动真实存在。
4. **推论修正**：§7.4 的「0.1 与 photometric 同量级」论证仍成立（那是对
   **若**有中间态时推力的上限论证），但实际梯度贡献 ≈0.1×0.002=2e-4
   （photometric 的 ~2%），≈无作用对象。§13.3 的判定树不变：lazy 病灶
   只可能藏在高斯级 σ。
5. **同事复现值解读（2026-12-17 11:3x）**：同事同配方（w=0.1）2K 步实测
   dense_loss 0.001–0.0025 波动——**合理**，对应 alpha_mean≈0.9975–0.999，
   成熟解稳态附近的正常量级；2K 步即在此值域 = 起点即稳态，与我们的
   「起点即近饱和」定性一致。波动是 batch 方差不是收敛问题。两边的差异
   若存在（我们图读 0.0 vs 同事 0.001–0.0025）来源候选：数据清单/场景
   覆盖差异、实现差异（同事自行改官方代码 vs 12c 注册器）——**待我们的
   文本日志 6 位小数值核实后归因**（若我们文本值也是 0.001–0.0025 则完全
   一致，此前「严格 0」纯为绘图误读）。
6. **16 号绘图二次修订（2026-12-17 11:4x，峰哥实测反馈）**：
   - **mean/sat 默认不画**（`--alpha-stat` 可加回）：稳态无波动且**信息冗余**
     ——α∈[0,1] 时 `alpha_mean = 1 − alpha_dense_loss` **逐 batch 严格成立**
     （|1−α|≡1−α），mean 的波动就是 dense_loss 波动的镜像；sat 在 α∈{0,1}
     两端分布下恒定 0.5（|α−0.5|=0.5 恒成立），只有中间态像素出现才 <0.5。
     三键里 dense_loss 信息最全，mean/sat 改控制台摘要（mean/min/max——
     尖峰在 mean 的 min 值上留痕，信息不丢）。
   - **dense_loss 改 log y 轴**：真实日志偶发 **0.05 尖峰**（≈5% 像素空洞的
     场景 batch），线性轴 autoscale 被撑大 20 倍后基线波动（0.001–0.0025）
     又被压扁、平滑红线被尖峰主导看不出斜率。log 轴下基线波动与尖峰同图
     可见（值全为正，无 log(0) 问题）。
   - **尖峰机制解读与机制修正**：0.05 尖峰 = 该 batch ≈5% 像素空洞（α<1），
     来源是**空洞像素占比高的场景**（稀疏视角/大面积背景）被随机采样命中，
     与 psnr 的 batch 场景方差（±10dB）同款机制——单点尖峰随即回落是正常
     采样方差，不是训练事件。**重要修正：「机制全程打空」的表述不准确**——
     尖峰批次里 alpha_dense 梯度贡献 = 0.1×0.05 = 0.005，与 photometric
     同量级，**机制在空洞场景 batch 上是激活的**，只是在密集覆盖场景
     （绝大多数 batch）上打空。随机背景的杠杆同理。这给「α→1 推力」一个
     真实的作用域：稀疏覆盖场景。汇报口径应改为「机制作用域 ≈ 偶发空洞
     场景 batch，大部分 batch 无对象」。
   - 教训补记：**多键共栏时量纲差 >10× 必须拆栏或双轴**；**单栏内有 >10×
     尖峰时用 log 轴**；图读数一律以文本日志复核。

### 13.3 问题定位偏移：lazy 解若存在，在高斯级 σ（像素级监控不可见）

像素级饱和**不等于** lazy solution 不存在：α_pixel = Σwᵢ 是累积量，多个
半透明 σ 堆叠（σ=0.5 × 5 个）同样出 α≈0.97。同事的「雾化/不透明偷懒」
病灶如果存在，**藏在高斯级 σ**（单个 opacity logit）——当前三指标是像素级
监控，完全看不见。60K 只证明了「像素级无病灶」。

**验证手段已落地**：70 号加开关 `ABC_OPACITY_HIST=1`（默认关，E3/E4/E5 评测
不受影响）——hook `_render_target_views` 捕获 `GaussianField.opacity`
（原始 logits，含 bias，inference 下也保留，model.py:571-578），eval 尾部
输出 σ=sigmoid(opacity) 的 10 桶直方图与三档占比，并自动判读：

| σ 中间态占比（0.1~0.9） | 判定 | E7 去向 |
|---|---|---|
| <5% | σ 已两极分化，C80K 解本就是稀疏不透明表面 | **无病灶**，E7 归档「机制无可整改对象」的负结果（有信息量） |
| >20% | lazy 解在高斯级坐实（半透明 σ 堆叠出饱和 α） | alpha_dense_loss 打在错误层面——**E7 变体**：loss 直接推高斯 σ（\|1−σ\| 或 bimodal 正则），与同事对齐 |
| 5–20% | 边界区 | 结合训练曲线与 E3 C80K 对比判读 |

跑两边对比（E7 60K ckpt + E3 C80K ckpt 各一次）：病灶是「起点存量」还是
「E7 训出来的」即可归因。命令见黄区 README E7 段④。

### 13.4 当前训练的价值与决策（不改判据框架）

- photometric 微调收益仍在（§12.3 归因 caveat 不变）；60K ckpt 可评测
  heldout 看微调形态。
- alpha 判据「向 0/1 集中」**在像素级被天然满足**——这本身是一个结果：
  C80K 的像素级 α 无问题，写入结论时按此表述。
- 训练不必提前停（无 alpha 增量但 photometric 收益在跑），也不必为 alpha
  指标等待——主判定仍锚定 C80K 起点 −0.1dB（§4.4）。

### 13.5 与既有文档的关联修正

- §7.4 权重推导（0.1 硬推中间态）依然成立，但**作用对象从「像素级 α 的中间态」
  修正为「高斯级 σ 的中间态」**——像素级无中间态可推（§13.2），这正是三指标
  水平的根因；若 §13.3 判定 σ 有大量中间态，则 0.1 的硬推从未到达病灶层面，
  E7 变体的权重推导要重做（直接推高斯 σ 时 loss 量级基线完全不同）。
- §12.2 lazy 吸引子早期信号清单中「alpha_sat 应有可见上升」的预期**证伪**：
  alpha_sat 从起点就是理论上限 0.5，没有上升空间——该信号项作废，判读只看
  photometric 回落与 §13.3 的 σ 分布。
- 监控落点补充（2026-12-17）：除 16 号 PLOT_ALPHA 外，13 号新增 tensorboard
  桥（monkey-patch train 模块的 log_to_console/log_to_wandb，官方仓零改动），
  train/ 下含 alpha 三键、opacity_loss、lr、grad_norm——event 写
  checkpoint_dir 同级 tb/，本机冒烟四项验证通过（patch 命名空间/原函数存活/
  console+wandb 节流常数区分/键齐全）。黄区 wandb offline 上行阻断，tb 是
  本地可视化补位；tensorboard 须装到训练 env（装 base env 时 13 号降级跳过）。
