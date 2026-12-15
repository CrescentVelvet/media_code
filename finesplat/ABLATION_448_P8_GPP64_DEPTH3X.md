# ABLATION_448_P8_GPP64_DEPTH3X.md — MVP 加深×3（6/12/24 = 42 层）架构消融方案

> 立项 2026-12-14。承接 `ABLATION_448_P8_GPP64.md`（第一轮改线）与
> `ABLATION_448_P8_GPP64_NEXT_ROUND.md`（E3 已闭合）。本文件是**第三轮消融（E4）**的方案。
> 结论先行，推导在后。所有数字可回原文核对；不确定处标【待核实】。

═══════════════════════════════════════════════════════════════════

## 1. 背景与动机

E3（lr 1e-5 + warmup 2000 + random target，85K 全程跑完）结果（来源：黄区手动执行 2026-12-14，日志与 17 号报告在黄区，AI 未复核机器状态）：

| 结论 | 数值 | 口径 |
|---|---|---|
| C80K（B003）PSNR 不降 | 【待核实】精确值从 17 号报告提取 | self/heldout 分开报 |
| FLOPs = 基线 A 的 **21%** | 【待核实】相对官方 A（224²/p4/gpp4）的整体口径 | 17 号同款实测 |

**降计算量目标达成**，backbone（448²/p8/gpp64）定点。峰哥下一步方向：**网络加深（MVP×3），验证几何是否更好**。MVP = AppearanceExpert 三段 transformer（`2Xplat/src/model/model.py:319-321`），当前 `stage1/2/3_nlayer = 2/4/8`（`exp448_p8_gpp64_2xplat.yaml:61-63`）。

## 2. grill-me 焊死的五个决策（2026-12-14 会话）

| # | 分支 | 结论 | 理由 |
|---|---|---|---|
| 1 | **加深范围** | 三段全×3：**6/12/24 = 42 层**，hidden dim 不变 | 「直接乘三」字面含义；结构规则；前 14 层与旧 ckpt 逐层兼容（可部分载） |
| 2 | **成功口径** | 主判定 **heldout PSNR ≥ E3 C80K + 0.3dB**；depth 分布回正作几何代理；LPIPS/SSIM **只报告不判定** | heldout 是唯一真泛化口径；无可评测 GT depth 时只能由其代理；防「指标打架」重蹈 110K 教训 |
| 3 | **FLOPs 预算** | 不设硬上限，报告为主 | ×3 只涨 backbone transformer（渲染 FLOPs 与层数无关）；最坏 ≈63%【推导值】仍低于 A；产品侧若有端侧预算再压下一轮 |
| 4 | **初始化+预算** | **迁移产物部分载**（前 14 层逐层映射 + 新增 28 层随机）+ **从头 120K**（原定 85K，2026-12-14 晚峰哥决定跑满 horizon，见下变更记录） | 变量只有「层数」一个；from scratch 断 A/B/C 对照链；C80K 续训归因混淆；重复堆叠有训不动风险 |
| 5 | **工程细节** | batch 冒烟实测定（OOM 则降 1 + lr 线性缩 5e-6）；对照档位 C10K/C40K/C80K + C120K；01g gate 同步 | 沿用 E3 惯例与已参数化的 17 号 |

> ⏱️ **步数变更记录（2026-12-14 晚，峰哥决定）**：「层数×3 是否加步数」的讨论结论——
> **不加到 200K，跑满 cosine horizon = 120K**。
> ① 200K 否决理由：`stop=200K` 超出 `train_steps=120000`（horizon），lr 行为未验证
> （CosineAnnealingLR 类实现超 T_max 可能回升）【待核实】；horizon 同步改 200K 则 C80K 的
> lr 与 E3 不同 → 归因混淆。② **120K 对照链不丢**：`train_steps` 不动 → 前 80K 的 lr 曲线
> 与 E3 完全一致，C80K ckpt 仍落（120000 是 2000 整数倍），§5 主判定不受影响。
> ③ 新增 **C120K** 观察点：看加深充分收敛的上限（C120K 明显高于 C80K = 加深收敛变慢
> 而非失败，见 §5 分级归因）。④ 成本：墙钟 ≈ 85K 计划的 ×1.41（再乘加深 s/step 系数，
> 待冒烟实测），ckpt 约 60 个。⑤ **01g 断言同步**：原硬门 `stop_steps != train_steps`
> 与「跑满 horizon」冲突 → 降级为打印 ⚠️ 提示后放行（`ss <= ts` 硬门保留），已本机
> 三场景验证（相等放行 / 小于放行 / 大于拦截），与本变更一并提交。

## 3. 技术设计

### 3.1 配置改动（3 个键）

新 yaml `finesplat/configs/stage1/exp448_p8_gpp64_depth3x.yaml`，基于 `exp448_p8_gpp64_2xplat.yaml` 只改：

```yaml
stage1_nlayer: 6      # 原 2
stage2_nlayer: 12     # 原 4
stage3_nlayer: 24     # 原 8
```

其余全部一致（448²、p8、gpp64、10v/10tgt、random target、lr 1e-5、warmup 2000、cosine 120K horizon、stop 120K 跑满 horizon、checkpoint_every 2000——其中 lr/warmup/target/ckpt_every/stop_steps 继续走 14/15 号 override 通道，不写死进 yaml）。

### 3.2 初始化（关键路径）：`finesplat/80_depth3x_init_ckpt.py`

层数 2/4/8 → 6/12/24 后旧 ckpt 形状不兼容，**不能整载**。转换脚本读迁移产物 `stage1_448_p8_gpp64.pt`，产出 42 层初始 ckpt：

| 模块 | 加载规则 |
|---|---|
| stage1（新 6 层） | 新层 [0,1] ← 旧层 [0,1]；新层 [2..5] 随机 |
| stage2（新 12 层） | 新层 [0..3] ← 旧层 [0..3]；新层 [4..11] 随机 |
| stage3（新 24 层） | 新层 [0..7] ← 旧层 [0..7]；新层 [8..23] 随机 |
| 非层模块 | **全载**：image_tokenizer、merge_block1/2、resize_block1/2、attention2/3、dpt_head、gaussian_decoder、register_token_init |
| 新增随机层 | 用模型默认 init（与 from scratch 同分布） |

自检（必须全过才落盘）：

1. 42 层构造后 load **missing = 0**（旧 14 层 + 新 28 层全覆盖）
2. 前 14 层数值与迁移产物**逐位一致**（`torch.equal`）
3. 新增 28 层非全零、非复制（各层范数不相等）

⚠️ 新增层随机插入会破坏原有特征流（新旧层间分布不匹配），**起步可能短期退化**——这是预期行为，观察 C10K 是否低于 E3 同档位即可区分「初始化扰动」与「架构失败」。

### 3.3 训练配方（与 E3 完全一致，变量只有层数）

| 键 | 值 | 来源 |
|---|---|---|
| lr | 1e-5 | E3 同款（override） |
| warmup | 2000 | E3 同款（override） |
| target | random | E3 同款（override） |
| batch | 4 卡 × 2 = 8 | **冒烟实测定**：42 层 activation 显存 ≈ transformer 部分 ×3，OOM 则降 batch 1（有效 4）+ lr 线性缩 5e-6 |
| stop_steps | 120000（= cosine horizon 满；train_steps 不动） | 2026-12-14 晚改（原 85K）；前 80K lr 曲线与 E3 完全一致，C80K 对照不受影响 |
| checkpoint_every | 2000 | 与 E3 同 |
| OUT_DIR | `~/w00950754/model/exp448/4gpu_b2_e4` | 新目录，防撞 |

### 3.4 FLOPs

17 号同款口径实测报告，不设上限。×3 后粗估区间 38%～63%（相对 A）【推导值，实测为准】。

## 4. 对照设计

| 点 | 定义 | 意义 |
|---|---|---|
| A | 官方 stage1_224res.pt（224²/p4/gpp4） | 原模型基线（与 E3 同一点，报告数字应一致） |
| B | **加深架构迁移未训练**（80 号产物，未训） | 验证「部分载初始化」本身不引入退化：B 应 ≈ E3 的 B 点水平，前 14 层一致、28 层随机的影响可见 |
| C | 加深训练后 | **C10K / C40K / C80K / C120K**（17 号同款；主点 C80K `ABC_MAIN_STEP=80000` 不动，额外点显式 `ABC_EXTRA_STEPS=10000,40000,120000`） |

递进曲线 C10K→C40K→C80K→C120K 的单调性用于判断加深收敛形态（是否比 E3 更稳——E3 的 random target 已消除作弊自由度，加深若进一步压低振荡是收益证据）。C120K 是跑满 horizon 后的上限观察点：**C120K 明显高于 C80K = 加深收敛变慢而非架构失败**，走 §5 分级归因。

## 5. 判定口径（焊死，不回头改）

| 判定 | 阈值 | 结论 |
|---|---|---|
| **主判定** | heldout PSNR ≥ E3 C80K heldout + 0.3dB | 加深成功 → backbone 定 42 层，进入下一轮 |
| 未达标 | heldout < E3 + 0.3dB | **阴性结论「加深不值」，回退 E3 配置**——同样是有效结论，记录后归档 |
| **分级归因**（2026-12-14 晚加） | C80K 未达但 **C120K 达标** | 加深有效但**收敛变慢**——记「成功但训练成本更高」；是否接受步数成本由产品决定，不算纯阴性 |
| 几何代理 | 71 号诊断 depth/scale/alpha：depth_collapse 回正 | E3 已命中 depth_collapse；回正 = 几何改善直接证据，与 heldout 互证 |
| 防作弊 | self PSNR 不劣于 E3 同档 | 自重建口径只防退化不作收益 |
| 防打架 | LPIPS/SSIM 只报告 | 不参与判定 |

⚠️ E3 C80K 的 heldout 精确值【待核实】——从 17 号报告提取后回填本节基线数字，判定才可执行。

### 5.1 判定结果回填（2026-12-15）

**🔴 E4 判负归档**：B004（E4 **40K**）vs B003（E3 80K）**−0.1909dB**
（704² self 34 例口径：B003 23.5427 / B004 23.3518，t=−7.82，2/34 胜，CI 不含零→显著），
未达 +0.3dB 阈值 → 按本节判定表「未达标」行执行：**阴性结论「加深不值」，回退 E3 配置**。

- 来源：hisilicon_bench 六方对比实测（日志 2026-12-15 §B004）。
- ⚠️ **归因 caveat**：B004=40K vs B003=80K，**步数变量混淆**——严格讲「深度无效」归因
  不干净（自训曲线 100K 峰值后单调退化，40K 远未到峰值段；要干净归因需同步数对比）。
  峰哥知悉该 caveat 后仍判负：**代价确定且高**（参数量 240.70M→470.39M **1.95×**、
  FLOPs 5189.68→7290.30 G **1.40×**，50 号实测）——即使同步数追平也是算力换不到质量。
- 口径注记：本节主判定写的是 heldout，实测是 **704² self 34 例** 口径；heldout（17 号）
  未评。判定结论按已评口径记录。
- 分级归因（C120K）未走到：E4 在 40K 时点已判负，C120K 未评测。
- 后续：按峰哥决策（2026-12-15）进入 E5 cascade 路线（`ABLATION_448_P8_GPP64_CASCADE.md`）。
  同事「反复堆叠」假设中的 duplicate stacking 分支未被 E4 检验（E4 是随机初始化新增层），
  留作 backlog 支线。

## 6. 执行清单（改动文件）

| # | 文件 | 改动 | 说明 |
|---|---|---|---|
| 1 | `finesplat/configs/stage1/exp448_p8_gpp64_depth3x.yaml` | 新建（3 键） | 只改 nlayer，其余与 E3 基线一致 |
| 2 | `finesplat/80_depth3x_init_ckpt.py` | 新建 | 部分载转换 + 三项自检（§3.2） |
| 3 | `finesplat/01g_check_exp448_2xplat_config.py` | gate 同步 | 新增/参数化 depth3x 断言（nlayer 6/12/24；random target 分支已支持）+ **stop==train 放宽**（2026-12-14 晚，见 §2 变更记录⑤） |
| 4 | `yellow_hisi_b200/15_formal_85k.sh` | 不改 | 现有 override 通道（LR/WARMUP/TARGET_SELECT/STOP_STEPS/CKPT_EVERY/OUT_DIR）够用，yaml 换 depth3x 版即可 |
| 5 | `yellow_hisi_b200/17_eval_abc.sh` | 不改 | `ABC_CKPT_DIR` 指 E4 目录 + `ABC_EXTRA_STEPS=10000,40000,120000`（多一个 C120K 档位） |
| 6 | `yellow_hisi_b200/README.md` | 新增第三轮（E4）命令段 | 与 E3 同结构：13 门 → 14 冒烟 → 15 正式 → 16/17；2026-12-14 晚更新 stop=120K |
| 7 | 回填 `finesplat/EXPERIMENTS.md` | 结果落档 | 标「来源：黄区手动执行」，与本机数据分行不混算 |

## 7. 风险清单

| 风险 | 表现 | 对策 |
|---|---|---|
| R1 新旧层分布不匹配 | C10K 低于 E3 同档位（短期退化） | 预期行为；看 C40K 是否爬回。若 C80K 仍低于 E3 同档 → 按 §5 判负 |
| R2 显存 OOM | 42 层 activation ≈ ×3，batch 2 可能炸 | 冒烟实测；降 batch 1 + lr 5e-6（线性缩），并在文档标注口径变化 |
| R3 E3 heldout 基线缺失 | §5 判定不可执行 | 从 17 号报告提取后回填【待核实】 |
| R4 部分载实现错误 | 新旧层索引错位、missing ≠ 0 | 80 号三项自检硬门，不过不落盘 |
| R5 深度增加训练不稳 | 42 层梯度路径更长，NaN 风险 | nan_guard 已在（补丁复核 8 标记含）；warmup 2000 沿用；冒烟 200 步验证 |
| R6 墙钟与磁盘（2026-12-14 晚加） | 120K = 85K 计划的 ×1.41 墙钟，再乘加深 s/step 系数【待冒烟实测】；约 60 个 ckpt（42 层单个比 E3 的 5.0 GB 更大） | 跑前 `df -h` 确认输出盘（README E4 ④ 已写警告）；15 号磁盘估算按 STOP_STEPS 自动算 |

## 8. 一页速查（执行顺序）

```
本机：写 yaml（3键）→ 写 80 号（部分载+自检）→ 01g gate 同步 → push
黄区：pull → bash 13_gate_checks.sh（TARGET_SELECT=random）
     → bash 14_smoke_200.sh（LR=1e-5 WARMUP=2000 TARGET_SELECT=random OUT_DIR=exp448_smoke_e4；复测显存）
     → bash 15_formal_85k.sh（同上 + STOP_STEPS=120000 CKPT_EVERY=2000
                              OUT_DIR=~/w00950754/model/exp448/4gpu_b2_e4）
     → bash 16_plot_curve.sh
     → ABC_CKPT_DIR=~/w00950754/model/exp448/4gpu_b2_e4/ckpt_formal \
       ABC_EXTRA_STEPS=10000,40000,120000 bash 17_eval_abc.sh
判定：按 §5，heldout ≥ E3 C80K + 0.3dB？（主点 C80K；C120K 走分级归因）
```

> ⚠️ 13 号门 4 的 random 分支、14/15 号 override 通道、17 号 ABC_MAIN_STEP/EXTRA_STEPS
> 默认都已经是 E3 形态，E4 复用即可，**不需要再改训练链路代码**（只动 §6 的 1/2/3/6）。
