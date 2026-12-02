# FineSplat Stage-1：从零训练与阶段验收执行计划

更新：2026-12-02。本文件是 **1-a → 1-b → 1-c 的执行总入口**；
[源码审计](STAGE1_REPRO_AUDIT.md)保留官方依据与预算，
[对齐记录](STAGE1_ALIGNMENT.md)保留问题、修复和复验的证据。
这里规定要完成的工作和交付物，未勾选项均不是已实现功能。

> 最新脚本/执行再审见 [对齐记录顶部](STAGE1_ALIGNMENT.md)：EMA 恢复仍被覆盖，
> 评测存在空指标假通过，24/26/27 作业失败传播不足；对应验收已重新打开。

## 目标与边界

- 打通可复用的 Stage-1 从零训练链，为以后换 backbone 和增训准备；不训练 Stage-2/e2e。
- 用官方 DL3DV 范围、配置及可核验实现。允许因 OOM 去掉 24v/32v，记录实际桶分布；
  不自行降低其它 batch、步数、分辨率、学习率或数据规模。
- “从零”指完整执行三段，1-c 仍使用官方指定的 DA3 预训练初始化。
- 对标 `train/stage1_224res.pt`。从最终 `finesplat_224res.pt` 抽取的 Stage-1 已经历 e2e，
  不能作为本次三段训练的唯一官方基线，更不能用完整 Stage-1+2 的论文数值代替 Stage-1 指标。
- 去掉视角桶也是配方偏差：可以验证训练能力与效果接近程度，但不能称为严格完整配方复现。
- WorkBuddy 负责当前代码修复；本轮只制定执行与验收文档。修复完成后逐项复验，不能按“已改代码”打勾。

## 当前状态及入口

| 项目 | 状态 / 入口 | 使用限制 |
|---|---|---|
| 三段单卡冒烟 | 已有日志，见对齐记录 | 证明运行链，不代表正式初始化、batch、8 卡或效果通过 |
| 长训对齐问题 | WorkBuddy 修复中 | 本文不覆盖或提前关闭对齐记录中的问题 |
| 通用 a/b 启动 | `stage1ab_launch.sh` + `configs/stage1/` | 初始化、恢复、停止步数等能力须以修复后实测为准 |
| c 适配 | `stage1c_setup.py` + `patches/2xplat_stage1c_offset.patch` | 依赖、完整权重加载与梯度仍须复验 |
| H100 测速 | `../canada_h100/18_stage1_speedtest_job.bash` | 当前随机初始化/单卡结果不能直接作为正式预算 |
| 每个 checkpoint 自动评测 | **待实现并验收** | 有保存功能不等于有评测队列 |
| 历史 17/22 训练入口 | `../canada_h100/17_finesplat_train.sh`、`22_train.sh` | 只支持 Stage-2/e2e，不用于本计划 |

机器运维和提交参数见 [H100 README](../canada_h100/README.md)。通用训练/评测逻辑放
`finesplat/`，H100 目录仅放提交薄壳。改动在本机提交，用户 push、服务器 pull 后运行。

## 三段配置、停止点与衔接

| 阶段 | 初始化 / 训练内容 | 官方调度长度 | 衔接 / 必留成果 | checkpoint 与评测频率 |
|---|---|---|---|---|
| 1-a | 随机外观网络；pixel-aligned、SH0 | 120000 | 120000 步供 1-b 初始化 | 每 5000 步 + 最终步 |
| 1-b | 1-a 120K 权重；转换为 gpp4、depth+offset、SH1 | 120000 | 官方配置注释以 **85000** 步供 1-c 初始化 | 每 5000 步；85000 必须单独保留 |
| 1-c | 1-b 85K 外观 + DA3 预训练；联合训练 | 5000 | 5000 步完整 Stage-1 | 保留官方 **每 1000 步**，每份评测 |

**不要把 1-b 的 `train_steps` 改成 85000 来提前退出。** 当前 cosine 调度以 120000
为 horizon，改总步数会改变 85K 之前的学习率。若仅运行到发布衔接点，需独立的停止上限，
保持调度 horizon=120000；这是待实现/核验能力，不是现成命令参数。
也可跑满 120K，但正式主链仍使用固定的 85K，不根据测试集表现改选。
首次进入下一阶段重置优化器/步数与同一阶段 resume 恢复全部状态必须明确分开。

每一段同时记录 forward step、optimizer update step 和跳过的更新数。官方当前累积为 1，
正常情况下两者相等；发生 NaN 跳步不能用日志中的 forward step 冒充成功更新数。
阶段间权重选择也要冻结：当前 MVP 初始化入口取 `model`，2Xplat 外观初始化优先取 `ema`；
逐项核对修复后实际代码和官方依据，记录来源，不能为“统一”而擅自互换。

## 正式长训前的放行检查

每项保存命令、源码版本、配置、结果路径和退出码；失败则保留失败记录，不能只留“通过”。

- [ ] **代码/配置冻结**：三份上游 commit、media_code commit、适配补丁 SHA256、实际生效
  YAML、启动参数、依赖/编译版本留档；本机与服务器内容核对。所有训练语义差异逐项解释。
  （2026-12-02 进行中：见 `finesplat/preflight/code_freeze_manifest.json`）
- [ ] **数据完整**：10350 个官方 train ID 的缺少/额外/重复清单、与 test 零交集；图片与
  JSON 可读；短场景/坏数据不得静默换场景或缩训练集。无法补齐的差异作为阻塞报告。
  （2026-12-02 闭环：官方 train 10350 → 转换 10347 = 10350 - 3 上游残缺 zip
  （5dcbbc14…/dbe5cf54…/df6d30b8… png missing，上游即缺，无法补齐）；2 个 EIO 坏 zip
  （405f0e20…/0880f252…，sata 读错误，已用 HF 重下替换 .bad_eio 备份+重转修复）；
  train_scenes.txt 与 MVP/2Xplat dl3dv_train.txt 均 10347 行、缺 json 0、train∩test 0、
  无重复；38 个 test 混入旧目录已排除出清单并披露（train_scenes.diff.json）；
  4 个 <30 帧短场景仅披露不加排除；盘点+核验脚本 `audit_dl3dv_coverage.py`，
  证据 `/data/00950754/output/stage1_speedtest/verify/dl3dv_coverage_audit.json`。
  ⚠️ 磁盘曾报 Errno 5 EIO（2 个文件尾部坏区，已绕开），如再出现需报管理员。）
- [x] **同帧数据对拍**：固定 scene/frame，比较解码图片、resize/crop、K、坐标系、尺度、
  context/target 采样与归一化；核对去畸变口径，不能只比较 JSON 字段。
  （2026-12-02：`test_stage1ab_preprocess.py` 3 真实 DL3DV 场景+合成场景，根 dataset.py
  vs 补丁后 data/dataset.py 两条管线图像/内参/c2w 逐元素零差异；去畸变口径=官方未去畸变
  images_8，已由 23_prepare_dl3dv.py fixture 对拍钉死）
- [x] **初始化与模型**：1-a 随机初始化；1-a→b 转换；1-b→c 直通；DA3 非空权重。
  验证 key、shape、marker、参数加载覆盖率；阶段间允许缺项须按名称列白名单。
  缺文件/意外 missing/unexpected keys 必须失败，不允许随机兜底。
  （2026-12-02 作业 201393234 全 PASS，`verify/init_verify_report.json`：
  官方 stage1_224res.pt = {ema: 914 键, step: 5000}（只存 EMA），
  vs TwoExpertModel.state_dict() **914/914 键 100% 覆盖、missing 0、unexpected 0、
  shape mismatch 0**；1-b→c 直通 load_ckpt 成功；DA3 backbone 675/675 与
  da3_giant.safetensors 对应、零范数 0；ckpt_1a 结构完整（model 228 键 + ema +
  optimizer + lr_scheduler + 双步数）。1-a→b 转换对拍（test_stage1c_conversion）
  与 1-b 冒烟日志 All keys matched 双重证据。无缺项白名单——全覆盖。）
- [ ] **训练数学**：固定输入/RNG，对比前向、各 loss 分项与权重、总 loss、反向梯度、
  AdamW 参数组、LR 序列、EMA 和一次参数更新。BF16 采用预先写明的误差容限，
  不要求不合理的跨硬件逐 bit 相等。缺少官方私有实现的部分明确记录为重建及证据不足。
- [x] **关键梯度**：单独检查 photometric loss 到 target 内参的梯度及有限差分；
  DA3、外观、offset 分支均有预期梯度，冻结/训练状态正确，loss 下降不能替代梯度检查。
  （2026-12-02 V1 作业：`test_stage1c_intrinsic_grad.py`，twoxplat env 真实渲染路径，
  K 四分量梯度存在/有限/非零 + 算子级 FD rel_err ≤ 3e-4，全 PASS）
- [ ] **8 卡与各桶**：正式初始化、保留桶官方 batch、相同 world size；检查各 rank
  桶一致性、参数同步、有限梯度、峰值显存；不以单卡冒烟替代。只按授权处理 24v/32v OOM。
  （2026-12-02 作业 201393235（24 号薄壳，三段各 200 步）全过：8 rank 全部起步到 200，
  1-a/1-b 各 rank 桶 print 一致（views {6,12,24,32} × 8、batch {6,6,8,4} × 8），
  1-c 按授权桶 [6,12]/bs[4,2] + grad_checkpoint_every=1 + 真实 DA3 + 1-b 衔接 ckpt；
  loss 全有限（1-a 735 / 1-b 735 / 1-c 1050 项非零有限）、零 OOM、零 nan；
  三段 ckpt_200 均落盘（1-b 4.98GB、1-c 23.5GB）；dmon 峰值 1-a/1-b 58.1GiB、
  1-c 46.5GiB（80G 内余量充足）。稳态中位步速 1-a 2.39s、1-b 2.33s、1-c 5.23s
  （较单卡 +23%，DDP allreduce 开销）。**边界：衔接源 ckpt 为测速/冒烟短程产物
  （180 步 / 3 步），非训成的 120K/85K 权重；链路机制与数值健康已验，正式长训
  仍须按 23 号初始化关的官方对拍口径启动。DDP Grad strides 性能 warning 已记录，非错误**）
- [ ] **可靠恢复**：同一初始状态做连续 N 步 vs K 步保存→新进程恢复到 N 步；
  核对 model/EMA/optimizer/scheduler/步数及每 rank RNG、sampler epoch/位置。
  DataLoader prefetch 的消费位置须考虑；无法精确复原时记录边界，不能宣称完全等价续训。
  （2026-12-02 V2 作业 10/10 PASS：ckpt_20 model 3.1e-6/ema 6.0e-8/optimizer 2.2e-5，
  LR/步数恢复一致；**边界：DynamicBatched sampler 按 epoch 重置 rng，采样进度不恢复
  属上游行为，断点续训数据序列与连续训练不同，已记录为非判定项**）
- [ ] **可靠退出**：达到停止步数 torchrun 返回 0、进程退出、最终文件完成；
  checkpoint 加载失败返回非零。验证阶段串联不会错误重启或越过失败。
  （历史单卡有 TORCHRUN_EXIT=0 记录；最新 24 号三段终步由 watchdog 杀进程，
  尚不足以证明完整链自然退出。**不得为避免重启问题清空阶段成果**；用新 run 目录做
  fresh 测试，已完成阶段应拒绝重启或明确跳过。恢复/数据/八卡项重新打开原因见最新再审。）
- [ ] **评测闭环**：step0 和短跑 checkpoint 真正完成一次保存→读取→评测→报告，
  校验权重与场景身份；证明评测失败能被报告，不会伪装为成功或污染训练状态。
- [ ] **预算**：正式权重/正式 batch、8 卡真实墙钟，包含数据等待、保存、评测、重启；
  分开报告 210K 发布衔接路径和 245K 满额路径。短跑停止上限不得改变 LR horizon。
  （2026-12-02 **已按 8 卡正式口径复测**（作业 201393235，三段各 200 步，
  稳态中位 s/step；此前 18 号单卡随机初始化口径作废为参考值）。
  **注意：210K/245K 是全链三段加总口径（120+85+5 / 120+120+5），不是 1-c 的步数；
  1-c 官方只有 5K 步。前版误以 1-c 步速乘全链步数导致墙钟虚高约 3 倍，已更正：**
  | 段 | 步数 | 8卡 s/step | 墙钟 | 备注 |
  |---|---|---|---|---|
  | 1-a | 120K | 2.39 | ~79.7h (~3.3d) | 单卡中位 2.0s，DDP 开销 ~20% |
  | 1-b | 85K（发布衔接）| 2.33 | ~55h (~2.3d) | 保持 120K cosine horizon |
  | 1-b | +35K（满额至 120K）| 2.33 | ~22.7h | 不在最终权重路径 |
  | 1-c | 5K（官方全部）| 5.23 | ~7.3h (~0.3d) | 单卡 4.24s |
  | **全链·发布衔接 210K** | | | **~142h (~5.9d)** | 纯训练墙钟 |
  | **全链·满额 245K** | | | **~165h (~6.9d)** | 纯训练墙钟 |
  保存/评测/重启开销：1-a/1-b 每 5K 存一次（41 次 × ~1-2min 可忽略）；1-c 每 1K
  存一次共 5 次 × 23.5GB ≈ 10~20min。评测闭环未打通前按 5~10% 计：
  **210K 全链 ≈ 150~157h (~6.2~6.5 节点日)**。数据等待已在扩转完成后消除；
  短跑停止上限仅改 max_steps 不改 LR horizon（yaml 生成器保持 120K cosine）。
  历史单卡记录（18 号/21 号作业）：1-c full=[4,2] 4.24s、b6 5.06s、b12 4.13s、
  峰值 42.1GiB 零 OOM——与本轮 8 卡 1-c 峰值 46.5GiB 相互印证。)

## 每个阶段怎样评测

### 固定数据与指标

开训前冻结 `protocol.json`：scene IDs、逐 scene context/target frame IDs、相机模式、
输入/指标分辨率、裁剪/插值、归一化、AMP、EPA、剪枝、高斯预算、指标实现与版本、
权重 model/EMA、聚合方式及容差。数据与协议均存 SHA256。
用官方 `eval_ctx6_tgt8.json` / 对应视角 fixture，不随机重新抽帧；context 与 target
实际分离，不能拿输入图重渲染当新视角分数。

- **日常监测集**：从官方 test manifest 按 scene ID 稳定排序取前 32 个合格场景，
  固定后不随结果挑选；首跑前验证各场景都满足所需 fixture。6v 每次必测，12v 同协议跟踪。
  若数据不足则报告缺失，不能静默补入其它 scene。保存全部指标，固定 8 个场景出图。
- **全量评测**：各段结束/交接点，以及最终 1-c 5K，跑完整官方 DL3DV test。
  6v/12v 分列；24v 在资源允许时作为额外泛化检查，训练弃桶与测试视角数量分开记录。
- 每场景及每 target 输出 PSNR↑、SSIM↑、LPIPS↓，用固定官方实现汇总 scene mean；
  同时报告场景覆盖率、失败列表、逐场景差值和低分案例。不能只报成功场景均值。
- train loss 分项、LR、梯度范数、更新数、各桶频次、显存、墙钟与评测曲线一起保存。
  loss 受桶/阶段影响，分别画曲线，不能拼接为一个同分布收敛曲线。
- 上述监测使用公开 test，**只用于固定配方诊断，不用于调参或选择主结果 checkpoint**。
  最终全量 test 含已监测场景，不称“完全未看过的盲测”。若需要调参，另立实验并明确验证集；
  不偷偷从官方 train 中扣除场景来声称训练清单未变。

### 1-a / 1-b：外观网络的阶段成果

以各阶段原生模型、GT context/target 相机做留出视角渲染。每 5K 评测 EMA，必要时
并列 model 排查 EMA 恢复问题；保持权重口径一致。1-a 原生 SH0/pixel-aligned 与
1-b offset/SH1 分开标识，转换为另一架构后的结果不能冒充原生阶段成绩。

**不能把 a/b checkpoint 直接送入默认 unposed FineSplat 评测。** 它们没有训练好的
完整几何分支；缺 DA3 时随机初始化会使指标失去意义。若额外组合固定 DA3 做系统观察，
必须标为“组合诊断”，固定 DA3 hash，不能算已完成 Stage-1 复现。
目前原生 a/b 固定 fixture 评测适配仍待实现/验收。没有官方同阶段逐步 checkpoint 时，
只报告自训趋势与转换连续性，不虚构“官方 5K/10K 的合格 loss”。

### 1-c：完整 Stage-1 与官方对照

开训前先把官方 `train/stage1_224res.pt` 跑完同一协议作为基线。每 1K 重测自训 EMA：

| 协议 | 相机 / EPA / 剪枝 | 用途 |
|---|---|---|
| 主监测 | pred_pose_pred_intr、EPA 关闭、未剪枝 | 观察 Stage-1 本身的几何+外观能力 |
| 定位对照 | gt_pose_gt_intr、EPA 关闭、未剪枝 | 分辨相机误差与外观表示误差 |
| 官方评测口径 | 官方 unposed 的 EPA=200、贡献剪枝 10368/视角；posed 另列 | 交接/最终完整报告，与同配置官方权重比较 |

EPA 使用 target 图优化位姿，其改善不能算成纯前馈能力；原始、EPA 后、剪枝后分栏。
主监测协议并非直接等同论文默认 unposed 协议，因此每栏都要重跑相同口径的官方权重。

评测入口核对要点（源码基线见对齐记录）：

1. `inference.ckpt_path` 显式指定具体 Stage-1 文件，禁止给目录让代码自动选最后一份。
2. **`inference.checkpoint.ckpt_path=null`**，否则默认完整 FineSplat 权重可覆盖 Stage-1。
   主监测应提供直接 Stage1 前向/解码入口，并与官方零初始化 Stage-2 头的控制路径对拍。
   **当前不能直接设 `stage2.num_steps=0`**：`stage2.py` 循环后访问 `n_vis.mean()` 和
   `renders[-1]`，零步路径未实现；需要专用入口或经验证的旁路。“零头走 4 次”的
   旧控制路径可用于数值对照，不能作为端侧纯前馈耗时。验收后才能固定运行模板。
3. 当前 Stage1 `load_ckpt()` 固定读 `ema`、`strict=False`，读取失败会返回 None；
   包装层必须检查失败和完整 key 覆盖，而不是只接受推理退出码 0。
4. 官方 dataset 读取失败可能随机替换场景；输出 scene/frame ID 必须与 fixture 逐一核对，
   缺失/重复即评测失败，不能仅按输出文件个数验收。
5. 每次独立输出到 stage/step/weights_kind/protocol/hash 对应目录；旧 metrics 不得复用。
   `eval_prune` 是额外步骤，配置里写 `prune_mode` 不代表主推理已完成剪枝。

正式评测命令模板须在上述加载/身份检查实现后进入 README；当前不提供会绕过检查的
批量长训命令。阶段权重转换只读源文件，导出评测副本并附源 checkpoint hash。

## 保存、评测队列与成果保留

- **完整恢复 checkpoint**：model、EMA、optimizer、scheduler、计数器、各 rank RNG、
  sampler/数据进度、有效配置与源码/数据身份。只有 EMA 的评测权重不具备续训能力。
- 先写同目录临时文件，完成写入后原子改名；完成校验后生成含大小/hash/阶段/步数的
  ready manifest。仅 rank0 写公共权重，但需收集每 rank 恢复状态；其它 rank 正确同步。
- 评测器只消费 ready checkpoint，独立进程，不改变训练模型的 train/eval 状态或 RNG。
  若训练占满 8 卡则申请独立评测资源，或明确安排同步评测窗口，不能在同卡暗抢显存。
- 每份任务状态记录 pending/running/succeeded/failed；失败保留日志和待重试记录，
  不误杀已经完成的训练，也不允许静默跳过。checkpoint/protocol hash 相同才可复用结果。
- 首个周期评测必须在下一周期前完成；若整个周期无成功报告或队列持续积压，
  在安全 checkpoint 边界暂停继续长训并排障，避免盲跑几天。评测吞吐纳入预算。
- **默认保留所有 5K 恢复 checkpoint 和 1-c 全部 1K checkpoint**，以及各阶段 step0
  评测基准、交接点、最终权重、协议、逐样例指标、固定渲染拼图和失败日志。
  不自动以“只留 best”删除历史。空间不足先评估归档，不自动删除用户阶段成果。
- 210K 路径周期文件数为 24+17+5=46；跑满为 24+24+5=53，另计初始化/恢复验证副本。
  用各段真实完整 checkpoint 字节数计算空间，加临时写文件、评测输出和备份余量。
  不能用 6GB 发布权重大小推断含 Adam 状态的恢复 checkpoint 大小。
- 每阶段完成后将交接/最终恢复权重及证据复制到另一故障域并校验 hash；
  同一块盘的第二目录不算故障备份。备份位置在开训 manifest 明确，不能仅依赖临时目录。

建议产物布局（位于仓外、由环境变量覆盖；此处为交付约定，不代表已生成）：

```text
stage1_runs/<run_id>/
  manifest.json                 # 代码/依赖/数据/配置/授权差异/主链停止点
  configs/                      # official + effective + semantic_diff
  protocols/                    # fixture、subset、hash、指标与容差
  preflight/                    # 对拍、梯度、8卡、恢复、退出验收证据
  official_baseline/             # 每个协议独立报告
  1a|1b|1c/
    checkpoints/                # ckpt_<16位step>.pt + ready manifest
    logs/                       # trainer、资源、每桶性能
    eval/<step>/<ema|model>/<protocol>/
      manifest.json            # 输入权重与协议身份、状态、退出码
      summary.csv              # 汇总与逐场景差值
      scenes/                  # 逐target指标、固定样例图、失败记录
  reports/                     # 曲线、交接验收、最终官方对照、耗时/空间
```

## 执行顺序与停止条件

1. 完成并复验对齐修复，冻结预处理和训练配方；准备完整训练与评测数据。
2. 打通评测器及可靠保存/恢复；官方基线、step0、正式条件 8 卡短跑先完成闭环。
3. 测量保存与评测开销、磁盘预算，冻结协议与数值容差，再启动 1-a。
4. 1-a 第一个 5K 检查真实更新、桶覆盖、指标/渲染及恢复文件；每 5K 持续记录。
   120K 全量评测和交接验收完成后进入 1-b。
5. 1-b 在转换后的 step0 先测，再每 5K 测；85K 必留并全量验收，按固定主链进入 1-c。
6. 1-c 从正式 DA3+85K 开始，step0、1K、2K、3K、4K、5K 均出报告；5K 跑全量协议。
7. 归档脚本、版本、权重、完整恢复点、阶段曲线、最终官方对照、耗时和全部偏差。

NaN/Inf、错误加载、数据/协议身份变化、DDP 不一致、不可恢复 checkpoint 属硬失败，
保存诊断后停止推进。PSNR 单次下降不是代码错误的充分证据；连续两次周期评测退化或
黑图/塌缩时检查同样例、分桶 loss、梯度和相机，先排实现问题，不直接改超参补分。
没有官方中间曲线时不设虚假的绝对 loss 阈值。

最终报告分开判断：①工程链可重复与可恢复；②配方一致性及剩余不确定项；
③与官方同协议的效果差距。数值容差在看自训结果前，由官方基线重复运行误差和
业务接受标准确定并写入协议；不能训练后为了过关修改。去桶影响和未知私有实现须保留披露。
任何一项未满足均记录未完成，不能仅因 loss 下降或得到一个 `.pt` 就宣布复现成功。

## 待落地任务（与 WorkBuddy 对照）

- [ ] 对齐记录中的修复 + 回归证据。（2026-12-02 再审重新打开：
  V2 未检测恢复后 EMA 被覆盖；评测及作业退出判定存在假通过，见对齐记录顶部。）
- [ ] 正式配置冻结/预检与首次初始化、resume、独立停止上限。
  （首次初始化与 resume 已分离并经 V2 验收；**独立停止上限——不改动 LR horizon 的
  210K 衔接停止——待实现**：当前 cosine 以 120000 为 horizon，改 train_steps 会改 LR）
- [ ] a/b 原生 GT 相机评测器，固定官方 fixture。
- [ ] c 完整 Stage-1 加载验证、官方基线与分协议评测器。
- [ ] 原子 checkpoint、ready manifest、恢复状态、评测队列和报告汇总。
  （原子写 checkpoint 已有：23_prepare_dl3dv.py 同款 tmp+os.replace 模式在训练 ckpt
  尚待确认——MVP save 语义未改，属上游行为，长训包装层待实现 ready manifest）
- [ ] H100 提交薄壳：训练、评测资源、失败传播、日志及退出。
  （训练薄壳已有：18 测速 / 19 验收 / 20 扩转；**评测资源薄壳待实现**）
- [ ] 短跑演练后更新 README 的可执行命令，再进行正式长训。
