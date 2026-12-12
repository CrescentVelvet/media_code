# ABLATION_448_P8_GPP64_NEXT_ROUND.md — 下一轮对照实验方案（448/p8/gpp64/10v，2Xplat 入口）

> 立项 2026-12-12。本文件是 `finesplat/ABLATION_448_P8_GPP64.md`（v4 改线后）的**下一轮对照实验方案**，
> 承接其 448²/patch=8/gpp=64/10v 路线与 A/B/C 评测口径；主入口文档 `finesplat/STAGE1_EXECUTION_PLAN.md`。
> 结论先行，推导在后。所有数字可回原文核对；不确定处标【待核实】。

---

## 0. 结论速览（先看这个）

| 问题 | 结论 | 出处 |
|---|---|---|
| lr 要不要改 | **要**，`2e-5 → 1e-5`（线性缩放），推导见 §2 | stage1.yaml:72 / §2 |
| warmup 要不要加 | **要**，`0 → 2000`。2Xplat **原生支持，不需补丁** | training_utils.py:110-138 |
| checkpoint 频率 | `5000 → 2000` + best ckpt + 轮转，推导见 §3 | 现有曲线峰值 6700 被 5000 档漏掉 |
| 下一轮跑哪个 | **由阶段 0 诊断决定，不要盲跑**。诊断不花训练钱 | §5 |
| target 采样改不改 | 仅当诊断判定为「几何退化（R2）」才改 random；改法与代价见 §6/§7 | §6 |

---

## 1. 现状与崩溃时间线（事实，不含推测）

| 指标 | 值 | 来源 |
|---|---|---|
| 训练日志条数 | 2409（step 1 → 46280） | 用户贴出日志 |
| train PSNR 峰值 | **40.1364 @ step 6700** | 16_plot_train_curve.py 诊断 |
| train PSNR 谷值 | 4.5919 @ 17460 | 同上 |
| train PSNR 末值 | 15.2687 @ 46280 | 同上 |
| 低于均值基线 13.45 的点 | 79 / 2409 | 同上 |
| `NaN` / `exp448-nan` 计数 | 0 / 0 | 日志 grep |
| 梯度守卫补丁 | 存在（grep=1），训练全程未触发非有限 | `finesplat/patches/2xplat_exp448_nan_guard.patch` |
| 有效 batch | **4 卡 × batch_size_per_gpu=2 = 8**（grad_accum=1，forward=update） | 15_formal 运行配置 |
| 采样 | input=target=10，uniform+uniform，**100% 自重建** | §4-H2 |
| 崩溃表现 | A 正常 / B 颗粒感 / C 后期接近全灰（70_eval_abc_dl3dv.py 输出） | 用户目检 |

> 关键事实锚点：**loss 在 ~8K 达最小值后一路上升到崩盘**。8K 时 cosine lr 几乎未衰减（见 §2 推导），发散发生在「满 lr 区间」。

---

## 2. lr 推导（要不要改、改成多少）

### 2.1 参考 batch 怎么取

官方 `stage1.yaml:59-61`：

```
num_views: [6, 12, 24, 32]
target_views: [6, 6, 6, 1]
batch_size_per_gpu: [4, 2, 1, 1]   # 8 卡
```

各桶有效 batch（8 卡 × per_gpu）：**32 / 16 / 8 / 8**。官方是动态桶混合采样。

与当前 10v 单档最接近的官方档是 **12v**（8×2=16）。若按桶均匀采样取均值，(32+16+8+8)/4 = **16**。两个口径的参考 batch 都是 **16**。

当前有效 batch = 4 卡 × 2 = **8**（`15_formal` 实际 override；yaml 基线 `[1]` 注释「由 05 冒烟实测决定能否 2」）。

### 2.2 缩放

| 规则 | 公式 | 结果 |
|---|---|---|
| 线性（batch 8 vs 16） | `2e-5 × 8/16` | **`1e-5`** |
| 平方根 | `2e-5 × √(8/16)` | `1.4142e-5` |

**建议取 `1e-5`**（线性、更保守）。理由：Adam + cosine 下两种规则都在常用范围，选更保守的线性值，留出「仍不稳再降到 5e-6」的余地。

> ⚠️ 纠偏：此前按 batch=1 给出的 `5e-6` 已确认**算错**（实际 batch=8）。`1e-5` 才是与 batch=8 匹配的线性缩放值。

### 2.3 「8K 达最小后上升」与 lr 的关系

cosine horizon 120K，step 8000 处：

```
lr(8000) ≈ 2e-5 × cos(π/2 × 8000/120000) ≈ 2e-5 × 0.9956 ≈ 1.99e-5
```

即发散开始时 lr **几乎还是满值**。配合 `warmup: 0`（Adam 早期二阶矩估计不准），「lr 对 batch=8 偏大 + 无 warmup」是当前失稳的合理主嫌疑之一（假设 H1，§4）。

### 2.4 warmup 实现（不需补丁）

- `training_utils.py:110-138`：`create_lr_scheduler(optimizer, param_update_steps, config.training.warmup, scheduler_type='cosine')`，内部调 transformers 的 `get_cosine_schedule_with_warmup`。
- `train.py:247` 直接读 `config.training.warmup`。
- 因此 yaml `warmup: 0 → 2000` 即可生效，**不打补丁**。2000/120000 = 1.7% horizon，在常规区间（1%–5%）。

---

## 3. checkpoint 频率推导

| 项 | 当前 | 建议 |
|---|---|---|
| `checkpoint_every` | 5000 | **2000** |
| 85K 全程 ckpt 数 | 17 | 42 |
| best ckpt | 无 | **新增**：train loss 滑动平均创新低时额外存 `ckpt_best` |
| 轮转 | 无 | 保留最近 N 个 + best；N 由实测单 ckpt 大小决定【待核实：黄区实测 `du`】 |

理由：现有峰值在 **6700**，5000 档（5000/10000/15000…）**恰好漏掉最优点**。2000 档可覆盖 6000/8000/10000，抓住峰值邻域。

配套改动：

1. 新增轮转清理脚本 `yellow_hisi_b200/20_ckpt_prune.sh`（17/18 已被 `17_eval_abc.sh`/`18_export_ply.sh` 占用，顺延到 19；黄区目录、遵守黄区约束：无 ssh/蓝区路径/分区名）。
2. best ckpt 的判定口径：**在 uniform（自重建）实验下用 train loss 即可；在 random target 实验下 train loss 变为「部分 held-out」混合口径，best 判定需改用 eval 指标**——见 §6 的口径警告。

> ✅ **落地方式（2026-12-12 已实现）**：不改基线 yaml，走 override 通道。
> 14/15 号已支持 `HISI_B200_LR` / `HISI_B200_WARMUP` / `HISI_B200_TARGET_SELECT`
> （新增）与 `HISI_B200_CKPT_EVERY`（原有），空 = 基线值、第一轮语义不变。
> 用法与 E1 命令见 `yellow_hisi_b200/README.md`「第二轮对照实验常用命令」。

---

## 4. 假设清单与归因原则

| # | 假设 | 可检验预测 | 对应实验 |
|---|---|---|---|
| **H1** | lr 相对 batch=8 偏大 + warmup=0 → **优化失稳** | grad norm 有尖峰（>10× 中位数）或参数发散；train loss 上升但高斯几何指标正常 | E1 |
| **H2** | uniform+uniform 严格自重建，无新视角监督 → **作弊几何退化**（高斯贴相机/错误深度/scale 坍缩） | depth 中位数向 near_plane 集中、scale 分布坍缩、alpha 覆盖率下降；grad norm 无异常尖峰 | E2 |
| **H3** | H1+H2 叠加 | 两类信号同时出现 | E3 |

**归因原则：一次只改一个机制性变量**（target 采样 / lr / warmup 三选一）。checkpoint 频率与 best ckpt 是观测改进，不算机制变量，可随任何实验一起改。

---

## 5. 阶段 0：不花训练钱的诊断（决定性，先于一切训练）

用现有 ckpt 时间轴（5K/10K/15K/…/46K【实际档位以黄区 ckpt 目录为准】）做高斯健康检查，**先判定退化机制再决定下一轮跑什么**。

### 5.1 诊断指标

| 指标 | R1（优化失稳）信号 | R2（几何退化）信号 |
|---|---|---|
| grad norm 时间序列 | >10× 中位数的尖峰 | 无异常尖峰 |
| loss 有限性 | 曾出现非有限（当前为 0，但若梯度守卫曾跳过 step 则计入） | 始终有限 |
| depth 分布（渲染深度中位数） | 稳定 | 持续向 near_plane(0.01) 集中 |
| scale 分布 | 稳定 | 坍缩（→0）或异常膨胀 |
| opacity 分布 | 稳定 | 大量 →0（透明消失）或 →1 |
| alpha 覆盖率 | 稳定 | 持续下降 |
| self / heldout PSNR（70_eval_abc_dl3dv.py） | self 下降、heldout 同步下降 | self 高位而 heldout 崩（但自重建口径下无真正 heldout，此条仅辅助） |

### 5.2 判定规则

- **只有 grad norm/loss 异常** → **R1**（优化失稳）→ 跑 E1。
- **只有几何指标退化（depth/scale/alpha）** → **R2**（作弊几何）→ 跑 E2。
- **两类都有** → **R3** → 跑 E3。
- **都正常** → 说明退化是数据/口径问题，回到采样与评估协议本身重新排查（不急着跑训练）。

> 诊断脚本：新增 `finesplat/71_diag_gaussian_health.py`（编号顺延 70 评测），读 ckpt 直接统计上述指标并出报告。脚本只读 ckpt、不做训练。

### 5.3 黄区诊断结果与人工决策（2026-12-12，第一轮 46K）

19 号薄壳实跑结果（来源：黄区手动执行，峰哥转述）：

- **R1 命中 2 项**：`collapse`（psnr 低于均值填充基线占比 >5%）+ `loss_rise`（loss 从最小值上升 >50%）
- **R2 命中 1 项**：`depth_collapse`（末档/首档 depth 中位数比值 < 0.7，高斯向 near_plane 集中）
- 按 §5.2 规则输出 R1 → 建议 E1；**峰哥人工决策改走 E3**，理由：
  1. `depth_collapse` 是 R2 四项里最直接的几何证据，命中说明作弊几何已实际发生（阈值 0.7 是保守推导值），不是噪声；
  2. E1 只改 lr/warmup，自重建作弊自由度原样保留——优化稳定后模型仍可走「高斯贴输入相机」捷径，几何偏置继续累积；
  3. 黄区每轮训练很贵，E3 一次消除两个已观察机制，期望成功率最高；归因模糊可后置补（E3 成功后拿稳定 ckpt 做短程单变量对照，比从头跑 E1/E2 便宜）。
- 代价已确认接受：归因模糊（E3 成功无法区分 lr/warmup vs random target 主作用）+ train 曲线口径变化（~82% held-out 混合，不能与第一轮自重建曲线逐点比较）+ best ckpt 判定须切 eval 指标（§8 风险清单已有）。

---

## 6. 阶段 1：对照实验（决策树）

每轮实验跑满 85K，**必须使用新的 `HISI_B200_OUT_DIR`**，不从已退化 ckpt 续训（避免污染对照结论）。checkpoint 频率与 best ckpt 改进随所有实验一起生效。

| 实验 | target 采样 | lr | warmup | 验证假设 | 何时启动 |
|---|---|---|---|---|---|
| **E1** | uniform（不变） | **1e-5** | 2000 | H1：lr 是主因 | 诊断判定 R1 |
| **E2** | **random** | 2e-5 | 2000 | H2：自重建作弊 | 诊断判定 R2（warmup 先修掉优化变量，才轮到采样变量归因干净） |
| **E3** | random | **1e-5** | 2000 | H3：叠加 | 诊断判定 R3，或 E1/E2 各自失败后的兜底 |

### 6.1 E1 成功/失败

- **成功**（85K 全程 train loss 不再持续上升，峰值 PSNR ≥ 40 且末值不崩）：H1 成立，lr+warmup 是主修复手段。后续若要进一步提升，再单独测 E2 变体（random target）看是否有增益。
- **失败**（仍崩）：lr 不是主因 → 转 E2。

### 6.2 E2 成功/失败

- **成功**（几何指标稳定、heldout PSNR 健康）：H2 成立，自重建作弊是主因。
- **失败**：采样不是主因 → 转 E3 组合，若 E3 也失败则回到 §5.2「都正常」分支重新排查数据链路。

### 6.3 口径警告（重要）

- E2/E3 改用 random target 后，train loss/PSNR 变为「**部分 held-out**」混合口径，**与此前 46K 的自重建曲线不可直接逐点比较**。
- 这正是当初 yaml 注释（`exp448_p8_gpp64_2xplat.yaml:99-100`）与 `01g` docstring（line 32）选择 uniform 的理由——「PSNR 口径不可解释」是**有意的历史设计**，改 random 是推翻该决策，定性要写明。
- E2 不是「恢复官方」：官方 target 数是 `[6,6,6,1]` ≠ input 数，10v 无官方档。E2 实际是「官方思路(random) + 本地 10v/10tgt 档」的**混合**，文档与汇报都要这样表述，不得写成「恢复官方策略」。

---

## 7. gate 检查同步修改清单（E2/E3 前置）

| 位置 | 现状 | 改法 | 状态 |
|---|---|---|---|
| `finesplat/01g_check_exp448_2xplat_config.py`「10. 采样语义」段（原 line 407-408） | `c.eq(tst, "uniform")` 强制双 uniform | 放宽为「input 恒 uniform；target ∈ {uniform(E1), random(E2/E3)}，random 打警告」，两分支各 3 条计数不变 | ✅ 2026-12-12 完成（本机三场景验证：uniform 60/60、random 过带警告、非法值拦） |
| `yellow_hisi_b200/13_gate_checks.sh` 门 4（line 307 起） | 断言 `sorted(input_indices)==sorted(target_indices)` | 按 `HISI_B200_TARGET_SELECT` 参数化：uniform 模式保持索引等价；random 模式 **override cfg 后构造 DataLoader**（否则验证的还是 uniform 采样），断言「target ⊆ input 窗口（min/max 包含）+ 交集 <10（不全重合）+ 交集帧内容一致（无交集 12.7% 概率正常跳过）」 | ✅ 2026-12-12 完成（断言分支本机单测全对；真 batch 端到端待黄区跑 13 号验证） |

> 这两个 gate 是**当初为锁死自重建口径而写的**，不是 bug。改动属「推翻设计决策」，commit 信息要写明。

> ⚠️ E3 的 13 号命令必须带 `HISI_B200_TARGET_SELECT=random`（不带时门 4 默认 uniform 模式，验证不了 random 语义）——README E3 命令段已含。

---

## 8. 评估口径与判定阈值

| 项 | 口径 |
|---|---|
| 训练曲线 | `finesplat/16_plot_train_curve.py --diag --table --baseline 13.45` |
| 评测 | `finesplat/70_eval_abc_dl3dv.py`（20 个官方 test 场景，self/heldout 分开，heldout 留 4 帧，seed=777） |
| 成功阈值 | ① train loss 从最小值到 85K 的回升 ≤ 20%【待核实：按 E1 首轮实测标定】；② 峰值 PSNR ≥ 40；③ heldout PSNR ≥ 13.45（均值基线）且 A/B/C 无 C 式全灰退化 |
| 失败判定 | 任一阈值不满足 → 按 §6 决策树转下一个实验 |

---

## 9. 风险与开放问题

1. **lr 减半收敛变慢**：85K 可能不够看到峰值【开放】。若 E1 全程平稳但峰值明显低于 40，说明 lr 降过头或训练量不足，再议是否延长或回升到 1.4e-5（平方根档）。
2. **best ckpt 口径**：uniform 实验用 train loss 可行；random 实验 train loss 已非纯自重建，best 判定若仍用 train loss 会选到「held-out 碰巧简单」的 ckpt。E2/E3 需把 best 判定切到 eval heldout PSNR。
3. **轮转存储**：42 个 ckpt × 单 ckpt 大小【待核实：黄区实测】。若单 ckpt 过大，N 取小或 checkpoint_every 回升到 2500。
4. **E2/E3 的 context/target 重叠率**（2026-12-12 蒙特卡洛验证，1 万次，seed=777，total=400 帧）：random target 从候选窗口（补丁内插 `(40,75)`，窗口长 N∈[41,76] 均匀）里无放回抽 10 个，与 uniform input 的重叠期望 = 100/N ≈ **1.77/10 帧（17.7%）**，即 **~82.3% 的 target 是未输入的新视角**。分布：0 帧重叠 12.7%、1 帧 31.0%、2 帧 31.1%、3 帧 18.1%、4 帧 5.7%。理论值与蒙特卡洛一致（1.767 vs 1.772）。⚠️ 窗口 `(40,75)` 是补丁内插设定**不是官方实测值**（补丁注释自标），重叠率依赖该设定。这是预期行为，不是采样 bug。
5. **诊断 ckpt 档位**：46K 之前的实际 ckpt 档位以黄区 `ckpt_formal` 目录为准【待核实】，诊断脚本按实际存在的档位跑。

---

## 10. 执行顺序（一页速查）

1. **阶段 0**：写 `71_diag_gaussian_health.py`，跑现有 ckpt，出报告 → 判定 R1/R2/R3。
2. 按判定选 E1/E2/E3，用 override 通道传参（`HISI_B200_LR` / `HISI_B200_WARMUP` / `HISI_B200_CKPT_EVERY` / `HISI_B200_TARGET_SELECT`，14/15 号同通道，**不改基线 yaml**），E2/E3 先改 §7 两个 gate。命令与重跑判定见 `yellow_hisi_b200/README.md`「第二轮对照实验常用命令」。
3. 写 `yellow_hisi_b200/20_ckpt_prune.sh` 轮转脚本，确认 best ckpt 口径。
4. 新 `HISI_B200_OUT_DIR` 起训（同卡数同 batch 时默认目录与第一轮相同，必须显式给新值），每 5K 评测，按 §8 阈值判定。
5. 结果回填 `finesplat/EXPERIMENTS.md`（标「来源：黄区手动执行」，与本机数据分行，不混算）。
