# FineSplat Stage-1：从零训练与阶段验收执行计划

更新：2026-12-03。本文件是 **1-a → 1-b → 1-c 的执行总入口**；
[源码审计](STAGE1_REPRO_AUDIT.md)保留官方依据与预算，
[对齐记录](STAGE1_ALIGNMENT.md)保留问题、修复和复验的证据。
这里规定要完成的工作和交付物，未勾选项均不是已实现功能。

> **2026-12-03 位姿转换复审**：实际训练清单抽查 30 场景、固定评测全集 31 场景，
> 共核查 20,696 帧，均已包含 OpenGL→OpenCV 转换；另与既有官方相机 fixture
> 384 帧逐项吻合。a7c6286 / f220a99 没有改变数据转换行为，不能将当前模糊归因于
> “漏 C 已修复”。不要重复转换现有 JSON，也不要据此推倒 12K。24 号审计脚本尚有
> 0/0 误报 PASS、退化相机试验和 scan-only 崩溃三项待修；详见
> [最新独立复审与后续判据](STAGE1_ALIGNMENT.md)。继续固定集阶段评测与学习/渲染
> 诊断；“不是漏 C”不等于已证明 12K 未收敛就是全部原因。

## 2026-12-03 最新审查结论：12K 产物保留，先修评测再重评

> **后续模糊/退色复核更新**：3808185已修评测并重评，本机49/49通过。但原始248张
> PNG平均饱和度5K/10K/12K为0.273/0.105/0.139，GT0.259，存在普遍退色与严重细节
> 缺失；约93%的RGB MSE改善来自共同明暗分量。不能用PSNR升幅宣布效果路线已验收。
> 优先评已有15K，再做model/EMA、context/target与固定batch诊断；证据与详细步骤见
> [实验记录顶部](EXPERIMENTS.md)。本轮未干预已启动的30K续训。

1-a 原生评测已交付并完成三份权重各31场景；下文旧“尚未补评测器”是历史快照。
本轮独立审查确认固定留出 PSNR 13.978→14.628→15.055，支持5K至12K总体改善，
不代表官方效果已复现。训练实际达到12000更新并保存，rc=0，无需推倒重训。

WorkBuddy 下一步先完成[对齐记录顶部](STAGE1_ALIGNMENT.md)四项：

- [x] raw渲染进入官方LPIPS/SSIM，PNG显示单独clamp；增加越界输出回归。
- [x] `--strict --limit 2` 不得把2/31写成完整成功；增加真实main/退出码回归。
- [x] flat baseline改逐视角PSNR均值；用不同方差、render=flat的样例验证增益为0。
- [x] 修正官方权重来源、梯度能量与低PSNR的解释；更新报告scope_note。
- [x] 保留旧报告，重评现有5K/10K/12K，输出固定GT/三checkpoint同帧对照图。

以上是评测修复，不改训练配方。重评后再依据固定集和样例续训；原定每5K保存/评测、
周期队列/ready manifest仍需实现验收。27/27测试通过不等于评分数据路径已经对齐。

### 四项修复与重评实测（2026-12-03，作业 201394831）

四项已全部修完并用现有三份权重重评（旧产物 `stage1_eval_native/` 保留，
新产物 `stage1_eval_native_v2/`）。**未重训，三份 ckpt 未动。**
回归由 27 项扩到 **49 项**，并做变异体反向验证（见下）。

1. **raw 进评分**：`_save_metrics(g_raw, raw, ...)`，PNG 用独立 clamp 副本。
   **实测本轮 raw 值域 [0.066, 0.977]、越界 0.0000%（0/7,225,344 像素）**
   —— 故该项对本轮 PSNR/LPIPS/SSIM **数值无影响**，属口径正确性修复而非数值修正。
   诊断新增 `raw_render_min/max/out_of_range_frac` 三项留痕，越界回归用
   fake 模型强制输出 [-0.2,1.2] 验证（R1/R1b/R1c/R2）。
2. **完整性以原始请求集合判定**：`--limit` 后强制 `complete_protocol=False`
   并要求 `incomplete_note`；`--strict` 与 `--limit` 冲突即失败；拒绝负 limit。
   真实 main/退出码回归 M1–M4 覆盖。审查报的 `--strict --limit 2 → succeeded`
   已复现并封堵。
3. **flat 改逐视角均值**：实测 pooled 13.429825 vs per_view 13.453801，
   **差 +0.023976 dB**，与审查给的 13.453801 逐位一致。改用 per_view 后：
   基线 **13.454**、收益 **+0.524 / +1.174 / +1.601 dB**（原报 +0.548/+1.198/+1.625）；
   `<=flat+0.2` 告警 **7/7/1**、严格 `<=flat` 为 **5/4/1**，与审查预测完全吻合。
   pooled 值另存 `flat_baseline_psnr_pooled` 仅留痕，禁止引用。
4. **措辞纠正**：`scope_note` 明确参照物是 `train/stage1_224res.pt`（官方 README
   第54行：Stage 1，供 Stage-2 使用），**不是**端到端微调的
   `finesplat_224res.pt`；grad_energy_ratio 注明"相邻像素差分能量比，
   不是锐度百分比、不是几何精度"；近平坦告警补"低 PSNR 也可能来自错位/曝光，
   不能仅凭阈值断定单色塌缩"。删除"训练 1K 最好已被证伪"——本轮无 1K ckpt
   （`checkpoint_every: 5000`），该结论无固定集证据，不成立。

**重评数字**（monitor31 v1、6v、224、31/31 全跑通，三份 `EVAL_EXIT=0`）：

| ckpt | PSNR mean/med | LPIPS | SSIM | corr | ge | 高于 flat |
|---|---|---|---|---|---|---|
| 5K | 13.978 / 13.764 | 0.8427 | 0.3450 | 0.443 | 0.0426 | +0.524 |
| 10K | 14.628 / 14.817 | 0.8197 | 0.3525 | 0.578 | 0.0684 | +1.174 |
| 12K | 15.055 / 15.128 | 0.8193 | 0.3556 | 0.578 | 0.0797 | +1.601 |

逐场景 12K vs 5K：严格符号 **升 30 / 降 1**（`286239bd…` **−0.031908 dB**）；
若把 ±0.05 dB 称持平，须显式写阈值，则为 **30 升 / 1 持平 / 0 退化**。
corr 到 10K 即饱和于 0.578、ge 仅 0.08（GT 的 8%）——**位置大致对上、锐度严重不足**，
这是续训前必须承认的事实，不能因 PSNR 单调上升就说"效果好"。

**变异体反向验证**（证明测试真能检出错误版本，非仅"全绿"）：
- 变异A 评分改回传 clamp 后张量 → D3c/R1/R1b 三项 FAIL；
- 变异B 去掉 `complete_protocol=False` → M1b/M2b/M2c 三项 FAIL；
- 变异C flat 退回 pooled 口径 → D2f FAIL（flat 30.43 vs pv_mean 73.71）。
三者均被准确抓到；若测试只做静态 grep，C 会漏（初版即漏，故补
`_check_flat_behavior` 真跑 `eval_one_scene` 的行为验证）。

**仍待办**：`--strict --limit` 之外的周期队列/ready manifest 未实现；
1-b 真实 ckpt 未验证（不能把 1-a 成功扩为 a/b 全部验收）；
预处理数值对拍（固定 case）与 target RGB 置换后 render 不变测试未补。


## 2026-12-03 当前1-a观察轮：继续条件与中间效果检查

本轮只读核对代码、实际YAML与服务器日志，未停止或修改训练。作业201394189查询时
仍运行，约9340步，已有5K checkpoint文件（约4.7GB）；未在日志发现OOM/非有限loss。
实际配置为120K horizon、3K warmup、lr=2e-4、四桶[6,12,24,32]、batch[32,16,8,8]、
每5K保存，本轮stop_steps=12000。服务器副本与本地官方pretrain YAML语义比较只见
路径及wandb标识差异；停止上限额外控制本轮进度，不代表已完成官方120K阶段。

> 上面的 9340 步是撰写时的快照，不是终态。**终态见下方「1-a 首轮 12K 观察轮终态」**：
> 作业已自然结束（rc=0、12000 步、3 份 ckpt、零 OOM/NaN）。本段保留为过程中的中间核对记录。

3K～4K打印样本均值loss约0.1712、训练PSNR约13.05dB；最近约1K步约0.1581、13.85dB。
这些是变化batch上的训练指标，仅支持“在学习”，不是固定验证集结论。当前可继续已
启动的受控12K观察轮；**不据此批准无人验收续跑到120K**。本轮自然结束后先评估
5K/10K/12K产物，再决定继续；未完成的a/b评测及周期保存评测不能因训练已启动而销项。

**补充实测（2026-12-03 09:20 CST 快照，step 9580；仍是训练batch指标）**：

- 采样口径必须先归一化再比较：前约130步逐步打印、之后每20步一条，直接按日志行
  平均会让头段权重虚高（头500步原始行psnr 12.50 vs 20步栅格重采样 12.99）。
  统一到20步栅格后：前500步 loss 0.1765 / psnr 12.99 → 末500步 0.1560 / 13.95，
  即 loss −11.5%、psnr +0.96。不要引用未归一化的 −17.3%/+1.49。
  （**终态值不同**：末500步为 0.1626 / 13.65，即到 12K 时 psnr 比 9.5K 略有回落；
  终态数字以上方终态表为准。）
- **曲线整体不单调，且全段未回到早期峰值**：300–1200步500步窗口峰值 psnr 15.75
  （step≈1020）→ 5000–5500 低谷 12.40 → 9.5K 回升到 13.95。末2000步 psnr 标准差
  0.69，远大于末段斜率（从5K起约 +0.32dB/1k），故任何“还在降/已平台”的判断都不
  显著。这正是下方第5条“不要求单调下降”的实证，也是不能拿训练曲线替代固定验证的原因。
- 每步耗时 median 2.41s（Iter Time，n=552，剔除首步冷启动），但有效墙钟 2.82s/step
  （含启动、每5K存盘、dataloader抖动）。120K预算应按 **94h 有效口径** 估，不是80h；
  预算需据此修正（见 W6）。
- 非有限loss的检查比“日志里grep不到nan/inf”更强一档：`train_stage3.py` 有内部跳步分支
  （打印 `NaN or Inf loss detected` 并把 loss 置0后跳过更新），若被触发过，日志里的
  loss 会变成0而外部grep仍可能看不出。实测该分支触发 **0 次**、日志无 loss=0 行、
  psnr<5 行 0 条，可排除“NaN 被静默置零后假正常”这条路。这是本轮“数值健康”的
  实际证据，而不是仅“没搜到关键字”。
- **LR horizon 未压缩有硬证据，不是靠读YAML断言**：step 8000 实测 `LR: 0.000199`。
  按 `train_steps=120000` 的 cosine（warmup 3000、base 2e-4）预测该步为 1.99e-4；
  若 horizon 被压成 12000，该步应已降到约 **0.83e-4**。实测值与120K口径吻合、
  与12K口径差 2.4 倍。故 `stop_steps=12000` 只截断步数进度，未改调度长度——
  这正是“墙钟截断≠配方缩水”的可核验判据，后续复审可直接复跑此检查。

### 2026-12-03 1-a 首轮 12K 观察轮终态（作业 201394189 已结束）

| 项 | 结果 |
|---|---|
| 结局 | **自然结束**：`stop_steps=12000` 触发、`rc=0`、墙钟 9h05m（< 14h 上限） |
| ckpt | 3 份（5000/10000/12000），各 4.98GB，可加载，含 optimizer/lr_scheduler |
| OOM / NaN | **0 / 0**（含 trainer 内部跳步分支触发 0 次） |
| EMA | 正常更新（model 与 ema 仅 3/228 张量逐位相同） |
| LR 终态 | step 12000 实测 1.97e-4，与 120K horizon 预测吻合、与 12K horizon（应为 0）差 2×10⁵ |

**训练健康已确认，但效果未确认。** 20 步栅格口径：前 500 步 loss 0.1765 / psnr 12.99
→ 末 500 步 0.1626 / 13.65（loss −7.9%、psnr +0.66）。**峰值在 step 1020–1520
（psnr 15.747），此后直到 12K 全程未再超过**；最低在 5000–5480（12.408）；末段 13.724。
从 8000 步起的斜率 dPSNR/1k = −0.04～−0.13，而末 2000 步 sem = 0.067，**斜率不显著**，
即 8K 之后基本平坦。故：训练曲线只能支持"在学、无发散"，**不能支持"12K 已收敛/已训好"**；
早于 1K 的峰值更可能是随机 batch 偏易抽样（当时 lr 尚在爬升），不可当质量依据。

**下一优先项仍是补 1-a 原生评测器**（三份 ckpt 已齐，是判断趋势的最佳时机）；未评测前
不据训练曲线批准续跑 120K。完整报告见
`D:\output\results\finesplat_results\20261203_stage1_1a_12k_final.md`。

### 新增：海思端侧拍摄v2业务回归验证集（2026-12-03）

用户指定数据根：`D:\dataset\测试数据\海思端侧重建拍摄数据v2`
（WSL：`/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2`）。**可以用于官方权重与
自训权重的业务效果对比，作为DL3DV评测之外的第二套固定验证集，不替代官方协议。**
该批数据已用于历史算法对比，应称“业务回归验证”，不能再声称是从未看过的盲测集；
若据其调参或选模型，最终泛化结论还需另行封存未使用的拍摄数据。

本机只读盘点：34个`case*_nopose_recentered`，每例10张PNG，共340张704×704图像，
均可读图像头；每例`*_stage1_cameras.json`有10组内外参。SfM的`cameras.npz`中
32例为10相机，case14为9，case6为2。本轮未运行推理/指标，也未逐一验明相机精度、
图像完整解码或场景静态性；这些属于下面的数据预检。

| 固定协议 | 输入与评分目标 | 定位 |
|---|---|---|
| `hisi_v2_ctx6_tgt4_v1`（新增主协议） | 每例6张context、另外4张target，互不重合 | 检查未输入视角的重建，官方/自训必须同一manifest |
| `hisi_v2_ctx10_self_v1`（辅助） | 10张全输入、渲染相同10视角 | 输入视角重建诊断，不能称新视角泛化 |

默认固定切分按文件名`view_XX`的零基序号：context=`[0,2,4,5,7,9]`，
target=`[1,3,6,8]`；不按模型得分挑帧，不随机重抽。10张数据不能虚构12视角输入。
WorkBuddy须先导出manifest并预检，再运行：每例记录完整文件名、sourceIndex映射、
图像SHA256、相机来源/hash、context/target、预处理与相机变换、协议版本；核对重复图
和训练集重叠。保持原始目录只读，协议及结果写到独立输出目录，不覆盖历史PLY/报告。

**相机与防止泄漏：**

- 第一版主评测固定使用34例都有的`*_stage1_cameras.json`，标签写“外部给定位姿”，
  不称测量GT。按文件名中的source编号逐一匹配JSON的sourceIndex，核对轴向、K、
  分辨率、畸变处理和归一化。现有转换器可参考
  [`11_convert_hisilicon_cameras.py`](11_convert_hisilicon_cameras.py)，但它目前
  target=context，**不能原样作为6+4评测入口**；须拆分并验证目标相机随同一变换处理。
- SfM作为单独相机对照，使用[`11a_convert_sfm_cameras.py`](11a_convert_sfm_cameras.py)
  的OpenCV约定，不再翻轴。固定完整32例列表；case6/14列为相机覆盖不足，主34例榜
  不因此删样本。官方/自训各自失败也要报告，不能删掉失败样本后提高均值。
- 所有模型的预测几何/外观仅由context生成，target RGB只供最终评分，不能进入网络、
  相机预测或EPA优化。外部相机若由包含target的全序列SfM/端侧流程估计，披露为离线
  相机标定条件，不宣称全流程无目标图辅助。不得使用现成竞品PLY/其它模型点云作几何真值。
- 后续1-c可另开“模型预测相机”对照；两模型用相同外部target参考相机，预测坐标系到
  参考系的对齐只依据context相机，不能分别用target图像拟合以消除误差。先验证此路径，
  不把未对齐坐标的黑图误判成网络训练失败。

**权重、指标与交付：**

1. 官方基线必须重新使用`train/stage1_224res.pt`跑同一6+4协议。历史海思benchmark
   使用`stage1_from_finesplat_224res.pt`（e2e成品中抽取）、10输入自重建，原分数/PLY
   **不能作为本次从零Stage-1复现的官方基线**，也不能通过重命名报告复用。
2. 1-a/1-b每5K、1-c每1K评自训EMA，阶段结束追加正式报告。a/b用各自原生模型和固定
   外部相机，仅看阶段趋势；没有官方同阶段权重时不把完整官方Stage-1当a/b合格线。
   c才与完整官方Stage-1作同结构同协议的直接比较；不混入Stage-2、EPA或剪枝结果。
3. 主榜两侧都按官方224预处理推理并在相同224目标网格评分，图像裁剪/缩放和K同步。
   704业务渲染可另列：相同704 target相机与背景原生渲染，不把224结果放大冒充704。
   224与704分数不得混表。优先模型原生解码/渲染，PLY转换须另做数值一致性验收；
   不把历史渲染器对某批PLY的SH/opacity约定套到所有阶段。
4. 固定背景、有效区域和颜色范围，不按各模型alpha分别改变评分像素；每target计算
   PSNR/SSIM/LPIPS，先场景内平均再场景等权平均，同时交付逐场景配对差、覆盖与失败。
   拼图固定为GT/官方/自训各步/误差图，完整报告保留全部34例；视频只作定性观察。
5. 先选少量固定case验证相机与原生渲染路径，再跑全部34例，记录checkpoint/脚本/
   有效配置/manifest身份。与DL3DV monitor31结果分表：前者判断业务域表现，后者
   判断公开训练域上的复现效果。**本节为执行约定，适配器/manifest/基线尚待生成验收。**

### 两套验证集共同的检查与交付要求

| 检查层 | 看什么 | 能说明什么 |
|---|---|---|
| 训练健康 | 按视角桶记录loss分项、LR、梯度/更新是否有限、跳步数、双步数、吞吐 | 发现发散、错误调度、某桶异常；下降不证明官方等价 |
| 固定验证集 | 同一scene/context/target、预处理/分辨率/相机，逐场景PSNR/SSIM/LPIPS及覆盖 | 判断未见场景上的质量趋势；主要效果依据 |
| 固定可视化 | 每阶段相同样例：GT、各checkpoint渲染、误差图，必要时深度/alpha | 定位黑图、漂浮点、重影、模糊、空洞、相机偏差；不能只挑好看的样例 |
| 实现对齐 | 配方/数据与固定batch前向、loss、梯度、一次更新/恢复检查 | 排除“写错代码也能收敛”；与效果检查互补 |

### WorkBuddy下一次应交付的中间结果

1. ~~**先补1-a原生GT相机评测**~~ **（2026-12-03 已交付：`finesplat/evaluate_stage1_native.py`
   + `canada_h100/37_stage1_native_eval_job.bash` + `finesplat/test_eval_native.py`）**：
   使用原生SH0/pixel-aligned模型与EMA权重，锁定
   monitor31 v1中的scene/context/target；target不与context重合，场景不在训练清单。
   首先评已经保存的5K，随后相同协议评10K和12K。未实现前，不把c段评测器强行套到a/b。
   若协议需为a/b适配，显式版本化，不能沿用名字却改变帧身份。

   **实现要点（三条都是本轮实测的硬约束，改动前必须读）**：
   - **必须走训练分支，不能走推理分支**。`mvp.py:254` 的 `inference_mode` 分支把
     Prope 网格硬编码成 60x34（对应 960x544）；1-a 是 224²/patch4，需要 stage2
     28x28、stage3 14x14。`prope_custom.py:223` 有
     `assert seqlen == cameras*patches_x*patches_y`，走推理分支在 224 下直接 assert
     失败。所以构建模型时**不给 config 加 `inference` 段**。评测器对此有静态守卫
     （配置含 inference 段直接拒绝），并有负例 S1 守住。
   - **ckpt 门改成"自一致"而不是"等于官方"**。官方 914 键那道门对 1-a 必然失败；
     新门要求 `ckpt.ema` 的**键集与形状**都等于本模型 `state_dict()`。只比键集会漏
     "键在但形状被改"的破损文件，故形状必须比（负例 N5 守这条）。
   - **`imagenet-vgg-verydeep-19.mat` 的相对路径依赖**。`model/loss.py:37` 用
     `Path("./imagenet-vgg-verydeep-19.mat")`，文件缺失时会 `os.system(wget ...)`
     联网下载。评测器强制 cwd 留在 MVP 仓，且缺文件直接失败——不允许评测期间静默
     下载权重。

   机制性依据（2026-12-03 实测，非配置疏漏）：1-a ckpt 顶层 `model`/`ema` 各 **228** 键
   （无 `pose_regressor` 分支，`gaussian_decoder.1.weight` 输出 224 通道），官方
   `train/stage1_224res.pt` 的 `ema` 为 **914** 键（含 `pose_regressor` 686 项、该层
   92 通道）。`finesplat/evaluate_stage1.py:342-349` 有
   `if ks != kr: return fail("ema keys != official reference")` 硬门（该门用于替官方
   `strict=False` 把关，不应为 1-a 放宽）。故把 26 号 `MINE` 改指 1-a 只会得到
   `EVAL_FAILED` 加 `EVAL_DONE_WITH_FAILURES`，不产生任何指标数值。可对照的阳性样本：
   同一门对 1-c 的 `ckpt_1c/ckpt_…200.pt` 为 914/914 键全匹配、四轮 `EVAL_EXIT=0`。
   结论：a/b 必须走独立实现的原生 SH0/pixel-aligned + EMA 渲染评测，不能靠改路径复用 c 段评测器。
2. 每份交付checkpoint身份及加载覆盖、实际步数、完整恢复状态、有效配置与协议hash、
   逐场景指标、汇总均值/中位数/较差样例、固定拼图、失败/缺样例清单。比较同样例差值，
   不把不同覆盖集的均值直接相减。独立进程读取完成写入并可加载的文件，避免占用训练8卡。
3. a/b按每5K、c按每1K保留和评测。没有官方同阶段中间权重/曲线时，不设“官方5K
   loss应为多少”的虚假门槛；a/b先判断自身验证趋势和交接连续性。官方完整Stage-1
   只能作完整系统参照，不能要求早期1-a达到其分数。
4. c段才以同协议官方 `train/stage1_224res.pt` 为直接基线。新26号作业201394172
   已真实完成monitor31+strict、31/31：official main=23.340/0.1703/0.7317，
   GT=26.144/0.1404/0.8429（PSNR/LPIPS/SSIM）。这两个数不属于当前1-a的合格线，
   也不是论文全量测试指标。主监测与GT相机对照、EPA/剪枝结果分别报告。
5. 训练loss不要求单调下降；不同视角桶/场景难度会波动。不能因为12K附近平台就减少
   官方120K步骤。硬异常（NaN/Inf、加载错误、损坏checkpoint、身份漂移）及时排查；
   连续两次固定验证退化时结合逐场景差值与渲染定位，不为提分擅改配方。

### 2026-12-03 1-a 原生评测首轮结果（monitor31 v1，6v，224）

作业 201394816，评测器自检 27/27 通过后跑满 31/31 场景 × 三份 ckpt。

**12K后审查修订**：下表LPIPS/SSIM为原评测器预先clamp后的历史值，待raw口径重评；
PSNR可保留。平坦基线/收益已按现有逐视角diagnostics重算，不需要重新推理来修这两列。

| ckpt | PSNR mean/med | LPIPS | SSIM | 平坦基线 | 超出基线 |
|---|---|---|---|---|---|
| 5K  | 13.978 / 13.764 | 0.8427 | 0.3450 | 13.454 | **+0.524** |
| 10K | 14.628 / 14.817 | 0.8197 | 0.3525 | 13.454 | **+1.174** |
| 12K | 15.055 / 15.128 | 0.8193 | 0.3556 | 13.454 | **+1.601** |

**逐场景 12K vs 5K：30 个上升、1 个下降0.031908dB**（若采用±0.05dB持平带，
才可称30改善、1持平）。固定验证集均值连续改善，比变化batch训练曲线更能反映趋势。
没有评测1K固定集成绩，因此既不能断言1K最好，也不能说这一假设已被本轮证伪。

**但必须同时说清三条**：

1. **辅助诊断不能充当几何或锐度评分**。`render_vs_gt_corr` 0.44→0.58，
   `grad_energy_ratio` 0.043→0.080，只表示相关系数和差分能量的变化；不能表述为
   “锐度只有GT的8%”。修正聚合后`<=flat+0.2`告警数为7/7/1，实际`<=flat`为5/4/1。
   低分可能来自模糊、错位或颜色等误差，须结合固定渲染图检查，不能直接判整幅单色。
2. **不能直接拿15.055与23.340判官方差距**。后者是完整Stage-1的主评测口径，
   权重为`train/stage1_224res.pt`（e2e前，不是e2e抽取），与本轮GT相机评测及模型形态
   不同（92 通道 gpp4/SH1 vs 本轮 224 通道 16高斯/SH0）。15.055 只用于**本轮内趋势**。
3. **评测器本身不给"合格线"**。执行计划不设"官方 5K loss 应为多少"的虚假门槛；
   本轮结论只到“5K至12K固定留出PSNR总体改善”，不要求每场景、每项指标单调。

**报告位置**：`/data/00950754/output/stage1_eval_native/6v/<ckpt>/run_*/`，
含 `report.json`（含逐场景 + 诊断）、`per_scene.csv`、每场景 `rendering/`+`target/`
逐视角 PNG、`diagnostics.json`（平坦基线/corr/梯度能量/逐视角 psnr）。

### 当前报告脚本还需纠正的判读问题

- ~~`stage1_curve.py --window 500` 实际切500条日志记录，不是500训练步~~ **（2026-12-04 已修）**：
  新增 `--step-window N` 按真实步数分箱（`floor(step/N)*N`），`--window` 保留旧语义并在
  输出里明确提示"记录数≠步数"。36 号改用 `--step-window 5000`。同时新增
  `finesplat/stage1_eval_summary.py` 汇总 `ctx_fit_all/curve.json`，把「ctx 增益停滞」
  「ctx-tgt 脱钩」「末点相对峰值」三条判据做成自动判定，不再靠肉眼读训练曲线。
  36 号另修：日志按 mtime/`RUN_TAG` 自动选段（原硬编码 `1a_formal.log`，R2 跑着时报 R1
  的 25,660 步）、NaN 正则防 `info/inference` 误命中、`curve.csv` 按轮次命名防互相覆盖、
  判读文案改为从 yaml 读 `stop_steps` 而非写死 12000、补 210K 全链边界声明。

- **仍未关闭**：训练 batch 的 `psnr` 是当批拟合分，**不能**用于判断官方效果复现；
  官方效果必须走同协议固定 fixture 评测（`ctx_fit_all` 那一路）。36 号现在只展示训练
  曲线的 trend，不再写"loss 单调下降即复现"的结论。
- 35号 `grep -c ... || echo 0` 在无匹配时生成两个0；本机隔离复现值为`0\n0`，
  与字符串0比较失败，会把健康训练判FAILED。另末尾没将trainer非零rc作为失败，
  有旧checkpoint时可能把异常中断写为ROUND_DONE。保留真实退出码并区分完成/中断；
  这些是收尾判定缺陷，不是本轮已发现训练数值损坏。不要为修报告重新启动当前训练。
  **（2026-12-03 已实况触发并修复，commit `a2364ac`）**：1-a 首轮 12K（作业
  201394189）rc=0、12000步、3个ckpt、零OOM/NaN，却仍打印 `FORMAL_1A_FAILED`；
  实测变量内容为 `OOM=[0\n0]`。修法：去掉 `|| echo 0` 外壳（`grep -c` 无匹配时
  本身输出 0），再 `X=${X:-0}` 兜底；并把 `$RC != 0` 纳入失败判定。已加对照测试：
  旧写法零匹配误报 FAILED、新写法放行、有匹配时新写法仍正确检出。

以下历史状态保留；涉及最新monitor31基线/本轮训练进度以上述实证为准。

> 最新修复后复审见 [对齐记录顶部](STAGE1_ALIGNMENT.md)：EMA 覆盖实现已修、恢复判据
> 改为「恢复瞬间逐张量对拍」并经 29 号作业 16 项验证、评测身份与聚合判据已修（19/19
> 负例）、统一部署入口与冻结清单已落地、独立停止上限已实现并实证、
> **8 卡三段串联自然退出与阶段衔接已通过（24 号作业 201393957）**、
> **评测协议版本化为 monitor31（31 场景注册子集，不再阻塞）**、
> **干净副本重建冻结清单已实测通过（32 号脚本，15/15 部署产物逐字节 SHA256 一致）**、
> **2Xplat 8 卡长程恢复已通过（33/34 号作业，21 项判据全 PASS + 11/11 负例检出）**。
> 上一轮复审指出的三处仍已修并实证：dmon 列错位（曾算出"82 张卡"）、
> NaN 漏检（只查 "NaN or Inf loss"，漏掉 `loss: nan`）、`--check` 会写文件
> （只传给 setup，两个补丁脚本仍真改盘 → 现各有 `--check`，mtime 对拍未变）。
> **第三轮复核 P2 剩余两项已补**：26 号评测入口改为仓内受版本管理的
> `finesplat/evaluate_stage1.py` + `--scene-set monitor31 --strict`（旧
> `output/eval_prototype/` 副本 md5 `d2c57607` 无 monitor31 分支，已加前置门拦）；
> 冻结清单新增 `run_configs` 段，把 24/33 号**运行时生成的实际启动 YAML**
> （`1a/1b/1c/A/B1/B2`，含 stop_steps 等覆盖）连同相对源模板的覆盖差异一并冻结，
> 32 号对拍 RC=0、6 份全 SAME。脚本内 `protocol_note` 的「缺 transforms.json」
> 错误归因也已按「空图包」实测纠正。
> **仍开**：**尚未补跑 monitor31+strict 的真实基线报告**（现有 `run_*/report.json`
> 仍是旧副本产物，`protocol_family=None`，不能当 31 协议基线引用）；自训 step0
> 评测、a/b 原生 GT 相机评测、周期保存/评测队列与 ready manifest、含评测开销的预算。

## WorkBuddy 执行交接：难点判断与工作方法纠正（2026-12-02）

用户要求：记录本轮判断，由 WorkBuddy 按此执行。**保留三段路线和已有有效成果，
先修复实现及验收漏洞，再推进长训；不推倒重来，也不因测试显示 PASS 就跳过证据核对。**
问题定位以 [对齐记录顶部](STAGE1_ALIGNMENT.md) 的源码及实证为准；下面是执行要求，
不是本轮新增的修复或通过记录。已在其它会话修复的项，先检查当前代码和对应证据再销项。

### 困难来自哪里

| 类别 | 已有证据 | 应对方式 |
|---|---|---|
| 公开实现不完整或接口不一致 | FineSplat 指定的 MVP offset 模型缺失；指定入口不接受列表 batch；2Xplat 默认 gpp16 而目标 gpp4 | 固定已审查上游版本，逐项补最小适配；记录可直接核对的官方出处与未知部分 |
| 跨仓运行环境与数据契约 | 渲染器 Python/CUDA API、编译缓存、图像预处理、相机和权重接口需要对齐 | 冻结完整依赖及部署清单，用真实输入/前后向验证，不只看安装版本号或 import |
| 自有工程与验收错误 | EMA 恢复后被覆盖、空指标假通过、重复/旧结果验收失效、kill 后返回成功 | 修实现同时修测试；加入能让错误版本失败的负例，避免继续制造虚假通过 |

开源不等于拥有作者发布模型时的完整训练快照；公开代码缺口是客观难点，但不能用于
解释所有后续错误。困难中有相当一部分来自我们自己的修改和验证方式，是可以避免的。

### WorkBuddy 当前主要问题与纠正要求

1. **把局部成功扩大为整体通过。** “有恢复日志”“保存了 checkpoint”“进程跑过”
   分别只证明对应事件发生。必须核验恢复后状态、文件可读、真实退出码和非空有效指标。
2. **测试没有覆盖声称验证的行为。** 恢复前 A20/B20 相同不能证明恢复后等价；
   对字典 key 查重不能发现已被覆盖的重复项。先列出错误如何被测试检出，再执行测试。
3. **过度依赖配置和日志。** YAML 相同不保证实际入口使用它；日志打印成功不保证最终
   状态正确。检查实际调用路径、生效配置、权重来源、样例身份和参数更新。
4. **环境排障缺少版本配套依据。** 先确认 Python 包、CUDA 扩展、fork commit、缓存
   来源与真实 API；不要仅凭符号报错就换包、拷其它环境的 `.so` 或反复重编。
5. **验收边界与状态表述过强。** 数值健康、梯度存在、恢复机制、数学等价、最终效果
   分别验收。“原子 checkpoint 已有但待确认”等矛盾状态必须改为可核验的完成/未完成。
   旧审查也有覆盖边界，后续补丁和测试同样需要复审，不能继承一次审查的结论。

### 按依赖顺序执行

| 顺序 | WorkBuddy 要做的工作 | 关闭条件 / 必交证据 |
|---|---|---|
| W0 冻结 | 盘点当前三仓、适配补丁、训练/评测入口、依赖与部署副本；保留已有数据和 checkpoint | commit/hash/有效配置清单；每个补丁列问题、官方依据、行为变化、验证方法；临时修复并回规范部署入口，新环境能重建同一结果 |
| W1 修恢复 | 首次初始化与 resume 分开；只在首次初始化同步 model→EMA，恢复时保留 EMA；补恢复后测试 | 有意设置 model≠EMA 的 checkpoint，恢复后第一个更新前逐项核对；固定后续 batch/RNG 对拍一次及多次更新、EMA、optimizer/scheduler；同阶段采样恢复边界明确，无“打印恢复即 PASS” |
| W2 修评测判定 | 正确读 summary/per_view；查非空/有限指标、scene/frame 身份、重复、陈旧结果；提前创建失败报告路径 | 缺 ema、缺文件、缺/NaN 指标、重复/缺帧、旧输出、推理非零退出等负例均失败并写原因；合法官方 schema 正例出真实三个指标；锁定 checkpoint/fixture/有效配置 hash |
| W3 修作业判定 | 24/26/27 等入口保留真实子进程状态；版本正确的 gsplat API 探针；正常结束不靠 kill | 任一关键步骤失败，job 汇总非零；超时 kill 判失败；自然 wait=0 且 checkpoint 可读；配套环境完成实际 render/backward，不只检查某个符号 |
| W4 验真实评测 | 先评官方 Stage-1，再评自训短跑 checkpoint；实现 a/b 原生 GT 相机评测 | 固定 scene/frame 集上生成非空 PSNR/SSIM/LPIPS、样例图和覆盖清单；官方/自训同协议，Stage-2 权重不能覆盖 Stage-1；缺场景不能静默改变正式协议 |
| W5 验三段链 | 增加不改变 LR horizon 的独立停止上限；同一轮 a短跑→b短跑→c短跑，并做中断恢复 | 每个子阶段记录输入 checkpoint hash/实际步数；不再用另一轮 a180/b3 冒充本轮串联；单步数学与正式 batch 的 8 卡检查通过、各段自然退出 |
| W6 验周期与预算 | 原子保存、ready manifest、周期评测、失败重试/报告、保留与备份；重新计墙钟/空间 | 演练一次保存→读取→评测→报告→新进程恢复；a/b 每5K、c每1K的触发逻辑可测；每次有身份与状态；包含评测保存开销的预算和待解决偏差清单 |

W1/W2 可分别准备修复，但 W4 依赖可靠判定与环境；不得用正式长训代替上述小规模验收。
测试必须有明确 oracle：能对拍的用固定官方实现；缺失私有训练实现时写清采用的公开
依据与无法证明的部分，不得把与自己另一份拷贝一致当成全部官方训练等价。

### 完成口径与下一次交付

- **源码逐字一致：当前不是。** 已有必要适配与补丁，逐项登记差异。
- **训练语义等价：当前部分有证据，整体尚未证明。** 配方、模型、前向、梯度、
  参数更新、调度及恢复需各有对应证据。缺失的 MVP offset 训练实现属于公开材料重建。
- **最终效果复现：尚未完成。** 必须以同协议官方 Stage-1 基线与自训最终结果比较；
  checkpoint、loss 下降或 smoke 通过不能替代效果验收。
- 下次交付按 W0～W6 列：修改文件/commit、执行命令、部署 hash、作业与报告路径、
  实际退出码、预期/实测结果、剩余限制。成功和失败都保留，不以“全部 PASS”一句话代替。
- 只有相应关卡证据齐备才更新打勾；10347/10350 数据偏差、授权弃桶及未知私有实现
  保留披露。遇到超出既有授权的配方变化，先报告，不自行通过缩数据/改超参消除问题。
- 继续遵守本机改代码并提交、用户 push/服务器 pull 的协作约定；审查发现的本机临时
  修复脚本要纳入可重复部署流程，不能只在服务器副本中修好。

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
| 通用 a/b 启动 | 1-a：`../canada_h100/35`(首轮)/`37`(续训)；1-b：**`../canada_h100/38`** | 1-b 脚本 2026-12-07 就位，前置断言已干测通过；尚未正式长训 |
| 阶段进度报告 | 1-a：`../canada_h100/36`；1-b：**`../canada_h100/39`** | 只读，不占 GPU |
| c 适配 | `stage1c_setup.py` + `patches/2xplat_stage1c_offset.patch` | 依赖、完整权重加载与梯度仍须复验 |
| H100 测速 | `../canada_h100/18_stage1_speedtest_job.bash` | 当前随机初始化/单卡结果不能直接作为正式预算 |
| 每个 checkpoint 自动评测 | 51 号（`--views`/`CKPT_DIR`/`OUT` 参数化，`SKIP_DONE` 增量）+ 52 号诊断 | 已接入 37/38 号 watchdog（每 10 分钟扫卡 0，余量 <18GiB 跳过） |
| 历史 17/22 训练入口 | `../canada_h100/17_finesplat_train_job.bash`、`22_train.sh` | 只支持 Stage-2/e2e，不用于本计划 |

### 1-a / 1-b 脚本状态（2026-12-07）

| 阶段 | 训练入口 | 报告 | 状态 |
|---|---|---|---|
| 1-a | 35（R1 首轮）/ 37（续训，`RESUME_FROM` 可配） | 36 | **已完成 120K**（job 201397428，rc=0、120000 步、OOM=0、NaN=0、25 ckpt） |
| 1-b | **38**（`stop_steps=85000`，官方语义 12 项断言） | **39** | 脚本就位、前置干测通过；**未启动** |
| 1-c | 待写 | 待写 | 依赖 1-b 85K ckpt |

1-b 与 1-a 的实质差异（38 号已逐项断言）：`class_name=model.mvp_offset.MVPModel`、
`gaussians_per_patch=4`、`sh_degree=1`、`scale_bias=-5.5137`、`opacity_bias=4.0`、
`resume_ckpt` → 1-a 120K ckpt、`reset_training_state=true`（只取权重、不继承优化器）。

**头转换不需要预转换文件**：`mvp_offset.MVPModel.load_state_dict` 会在加载时调
`_expand_gaussian_head`（移植自 FineSplat `src/model/stage1.py:1094-1162`），
把 224 行（16 高斯/patch×14，SH0）改成 92 行（4 高斯/patch×23，SH1），
并写入 `_image_offset_version` 标记。已转换 ckpt 再次加载会直通。
2026-12-07 干测实测：`missing=0 unexpected=0 marker=1`、转换后权重全有限。

| 项目 | 状态 / 入口 | 使用限制 |
|---|---|---|
| 三段单卡冒烟 | 已有日志，见对齐记录 | 证明运行链，不代表正式初始化、batch、8 卡或效果通过 |

机器运维和提交参数见 [H100 README](../canada_h100/README.md)。通用训练/评测逻辑放
`finesplat/`，H100 目录仅放提交薄壳。改动在本机提交，用户 push、服务器 pull 后运行。

## 三段配置、停止点与衔接

| 阶段 | 初始化 / 训练内容 | 官方调度长度 | 衔接 / 必留成果 | checkpoint 与评测频率 |
|---|---|---|---|---|
| 1-a | 随机外观网络；pixel-aligned、SH0 | 120000 | 120000 步供 1-b 初始化 | 每 5000 步 + 最终步 |
| 1-b | 1-a 120K 权重；转换为 gpp4、depth+offset、SH1 | 120000 | 官方配置注释以 **85000** 步供 1-c 初始化 | 每 5000 步；85000 必须单独保留 |
| 1-c | 1-b 85K 外观 + DA3 预训练；联合训练 | 5000 | 5000 步完整 Stage-1 | 保留官方 **每 1000 步**，每份评测 |

**不要把 1-b 的 `train_steps` 改成 85000 来提前退出。** 当前 cosine 调度以 120000
为 horizon，改总步数会改变 85K 之前的学习率。仅运行到发布衔接点时用独立停止上限：
`training.stop_steps: 85000`（`patch_stop_cap.py` 已部署，2026-12-02 作业 201393786
验证 MVP 单卡末 LR 与原 horizon 相符、按 stop 自然退出；作业201393957另已验证三段8卡停止，
wrapper 完成判定同读 stop_steps）。
也可跑满 120K，但正式主链仍使用固定的 85K，不根据测试集表现改选。
首次进入下一阶段重置优化器/步数与同一阶段 resume 恢复全部状态必须明确分开。

#### 为什么必须是 stop_steps 而不是改 train_steps（2026-12-03 代码级确认）

**根本原因是 cosine 调度的 horizon 直接取自 `train_steps`，改它就是改整条 LR 曲线**，
不是只改"什么时候停"。代码链路（`train_stage3.py`）：

```
:78   total_train_steps  = config.training.train_steps
:80   total_param_update_steps = total_train_steps
:104  lr_scheduler = create_lr_scheduler(       # :104-109
:106        optimizer, total_param_update_steps, config.training.warmup, ...
```

`create_lr_scheduler`（`training_utils.py:72-81`）把它作为 `get_cosine_schedule_with_warmup`
的 `num_training_steps`。该函数按 `(t - warmup) / (T - warmup)` 计算相位角，
**T 一变，3000 步之后每一步的 lr 都变**（warmup 段因分母只含 warmup，故 0–3000 不受影响）。

实测差异（base 2e-4 / warmup 3000，按该函数公式）：

| step | lr @120K horizon | lr @85K horizon | 比值 |
|---|---|---|---|
| 3000 | 2.000e-4 | 2.000e-4 | 1.000 |
| 20000 | 1.898e-4 | 1.795e-4 | 0.946 |
| 40000 | 1.546e-4 | 1.153e-4 | 0.746 |
| 60000 | 1.040e-4 | 0.425e-4 | 0.408 |
| 80000 | 0.523e-4 | 0.018e-4 | 0.035 |
| 85000 | 0.410e-4 | **0** | 0.000 |

3000–84999 累计 lr 少约 **27%**；85K 处两者根本不重合（120K horizon 仍剩 20.5% 峰值，
85K horizon 已衰减到 0）。因此改 `train_steps` 得到的 85K 权重**在任何一步都不等于**
120K-horizon 轨迹上 85K 的权重，与官方取用点不可比。

范围界定（避免把理由说大）：`train_steps` 在本 trainer 里的引用只有
`:78/:80/:81/:83/:139`。其中真正影响训练结果的是 `:80` 经 `:106` 传入 LR 调度；
`:83` 只决定从零起跑时的 `total_forward_limit` 上限，`:139 remain_steps` 仅赋值、
全仓无读取点（死变量）。**所以"改 horizon 才是根本问题"是准确的，但严格说
`train_steps` 的作用不止 LR 一项**——只是其余项不改变轨迹。

`stop_steps` 之所以安全：`:82-83` 独立计算 `total_forward_limit = stop_steps * grad_accum`，
不参与 LR 构造，故 horizon 保持 120K、只在 85K 处自然退出并落末步 ckpt。

**官方做法对照（补一条常被误解的事实）**：官方
`src/configs/DL3DV/train/stage1/app_backbone_finetune.yaml` **没有 `stop_steps`**，
`train_steps: 120000`、`warmup: 3000`；其第 5 行注释只写
`The released Stage 1 was initialised from the 85k-step checkpoint of this run.`
即官方是**跑满 120K，事后取用 85K 那份 ckpt**，并非"在 85K 停"。故本仓
`stop_steps: 85000` 是**等价省算力**的做法（只截掉官方自己也没用于 1-c 的 85K–120K 段），
不是配方变更；代价是 85K 之后那段轨迹不存在，需在报告中记录这一点。

**决策（2026-12-03，用户确认）**：采用方案 B —— 保持 `train_steps: 120000`
（horizon 不变）+ `stop_steps: 85000` 停机。不采用方案 A（跑满 120K）以省约 23h，
也不改 `train_steps`。

**1-b 启动前须复核的一点**：`stop_steps` 是**全局步数**而非相对偏移。`reset_training_state`
为 true 时 `cur_train_step` 从 0 起算（`training_utils.py:148-155` 仅在
`not reset_training_state` 时恢复步数），两者才一致；1-b 官方配置正是
`reset_training_state: true`。因此 1-b **首次**启动可用；若 1-b 中途断点 resume，
`cur_train_step` 会被恢复成实际步数，此时仍写 `stop_steps: 85000` 才正确
（`:153` 是 `==` 比较，写成相对偏移会直接跨过停止点）。与 `create_lr_scheduler`
同理，`stop_steps` 一旦设定不要跨阶段复用。

每一段同时记录 forward step、optimizer update step 和跳过的更新数。官方当前累积为 1，
正常情况下两者相等；发生 NaN 跳步不能用日志中的 forward step 冒充成功更新数。
阶段间权重选择也要冻结：当前 MVP 初始化入口取 `model`，2Xplat 外观初始化优先取 `ema`；
逐项核对修复后实际代码和官方依据，记录来源，不能为“统一”而擅自互换。

## 正式长训前的放行检查

每项保存命令、源码版本、配置、结果路径和退出码；失败则保留失败记录，不能只留“通过”。

- [ ] **代码/配置冻结**：三份上游 commit、media_code commit、适配补丁 SHA256、实际生效
  YAML、启动参数、依赖/编译版本留档；本机与服务器内容核对。所有训练语义差异逐项解释。
  （2026-12-02 **源码/数据部署产物可重建已证；完整配置冻结未关闭**。
  最新复核发现live/fresh的三个配置hash读取同一物理源模板，未独立核验有效YAML；
  反向检查仅比较trainer标记，不是完整fresh脏文件差集；统一部署--check还会写文件。
  修复及验证要求见对齐记录顶部。已有清单 `finesplat/preflight/code_freeze_manifest.json`
  （label=live，57 项全有 SHA、无 missing）：三仓 commit + 23 条补丁/判定/部署文件 +
  4 个生效 trainer（SHA256 + 补丁标记计数 + `ema_conditional`）+ 3 份生效 YAML +
  2 份数据清单（10347 行/SHA）+ FineSplat 10 个关键源文件（非 git 部署靠 SHA 冻结）+
  3 套 env 版本 + 2 个大权重（全文件 SHA256）。
  **干净副本重建已实测通过**（`canada_h100/32_freeze_rebuild.sh`，
  报告 `/data/00950754/output/freeze_rebuild/freeze_rebuild_report.json`，
  `FREEZE_REBUILD: PASS`）：按冻结 commit 从 GitHub 干净 clone
  （MVP `a2030d43cd40`、2Xplat `40e7a224`、FineSplat `886513cc`）→ 统一部署链
  `stage1_deploy.py --stage both --require-data-rebuild` → **15 个部署产物（含 5 个源码
  修改、2 份清单、4 个 `.bak_stage1` 备份、`mvp_offset.py`）与现网逐字节 SHA256 全同**，
  未复现 0 个；反向检查重建副本不多出任何脏文件；重建副本独立过 `--check`（9 项标记 +
  AST）与 EMA 恢复探针（MVP/2Xplat 各 4/4 PASS，`--simulate-bug` 均被检出）。
  11 个手工残留（`_probe_scene/`、`*_smoke.txt`、`*.bak_ckpt`）如实列出——说明现网
  不是纯部署产物，但它们不参与训练语义。
  ⚠️ 本轮同时发现：上游自带数据清单是 **MVP 9995 行去畸变子集 / 2Xplat 10350 行占位
  前缀**，与正式 10347 行不同口径 → 部署链已强制 `--require-data-rebuild` 从
  `train_scenes.txt` 确定性重建，否则干净副本会训错数据（NOTES 8g-27）。
  判据自检 `--selftest` 6 类（含 CRLF 差异必判 DIFF）本机与服务器均 PASS（8g-30）。）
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
  （2026-12-02 再审 W1 修复：旧判据 `lag(EMA,model)>1e-6` **无判别力**——恢复时
  即便 EMA 被 `decay=0` 覆盖，继续训练几步后仍会落后（审查 CPU 反例 20 步后
  滞后度 0.0618 远过阈）。改为 `verify_ema_restore_instant.py` 直接调用训练仓
  真实 `auto_resume_job`，用 model=3.0/EMA=1.0 的人造 ckpt 在**首次参数更新前**
  逐张量比对；`compare_resume_ckpts.py` V4 引用 restore_probe.json，滞后度降为
  INFO。服务器实测两仓：EMA vs ckpt max|diff|=0.000e+00、EMA vs model=2.0 → 4/4 PASS；
  `--simulate-bug` 重现无条件 decay=0 → 被检出（EMA vs model 塌为 0.0），证明判据
  有判别力。
  完整对拍已跑通（29 号作业 **201393896**，`stage1b_resume_equiv.sh` + 单卡 1-b
  配置 train_steps=40/每 10 步保存）：**16 项判定全 PASS、RESUME_EQUIV_RC=0**——
  ckpt_20 model max|diff|=2.824e-06 / ema 3.353e-08 / optimizer 2.043e-05（同种子
  断点前零发散）、步号 20、B2 日志含 optimizer/scheduler 与 EMA 恢复且打印
  "keep EMA restored"、首打印步 21、step21 LR A=B=1e-06、B2.exit=0、训练到 step40、
  恢复瞬间 EMA==ckpt（diff 0.0）且 !=model（2.0）、错误版本被检出。
  **边界仍同前**：DynamicBatched sampler 按 epoch 重置 rng，采样进度不恢复属上游
  行为，不等价于完全续训；本次为 1-b 单卡 40 步，未覆盖 8 卡 DDP 与长程。）
- [x] **可靠退出**：达到停止步数 torchrun 返回 0、进程退出、最终文件完成；
  checkpoint 加载失败返回非零。验证阶段串联不会错误重启或越过失败。
  （2026-12-02 再审 P1-4 修复后：24 号薄壳去除"见终步 kill+return 0"改自然退出传播
  真实 rc；28 号作业 201393786 实证 MVP 单卡自然 TORCHRUN_RC=0、终步=30（stop_steps）、
  ckpt_10/20/30 落盘、wrapper REFUSE rc=2 不错误重启。
  **8 卡三段串联已实测通过（作业 201393957，`ALL_DONE`）**：三段全部
  `rc=0 / steps=200 / want=200 / step_ok=1 / ck_read=0`，均为 torchrun **自然退出**
  （无 watchdog kill，日志 `watchdog: 进程自然退出 rc=0`）：
  1-a 398,247,528 参数（fresh_ok=1 随机初始化）、1-b 398,112,361、1-c 1,553,509,746；
  三个 ckpt 均 `有ema=True 有opt=True`，步号全为 200。
  **串联衔接逐层核实**：1-b `resume_ckpt` → `ckpt_1a/ckpt_…0200.pt`（日志第 64 行
  `Loaded model from` 证实）+ `reset_training_state: true` 只取权重清状态；
  1-c `mvp_weights_path` → `ckpt_1b/ckpt_…0200.pt`（4.98 GB，14:20:16 生成，文件存在），
  走官方 2Xplat 初始化路径故不打印 MVP 那条日志；ckpt 时间戳严格递增
  14:10:19 → 14:20:16 → 14:39:30；yaml 中 `train_steps` 保持官方 120000/120000/5000、
  仅 `stop_steps=200` 早停，`checkpoint_every` 保持 5000/5000/1000（ckpt_200 只能由
  stop_cap 末步保存产生，反向印证 stop_steps 在 8 卡生效）。
  历史 24 号 watchdog 记录作废。）
- [ ] **评测闭环**：step0 和短跑 checkpoint 真正完成一次保存→读取→评测→报告，
  校验权重与场景身份；证明评测失败能被报告，不会伪装为成功或污染训练状态。
  （2026-12-02 再审修复后作业 201393619 打通：fork gsplat GPU render+backward 冒烟
  通过；官方 stage1_224res 与自训 1-c ckpt_200 各 main/gt 两协议四项 EVAL_OK——
  official main 23.34dB/gt 26.14dB、ours 12.04/11.89dB（200步短跑，不能单凭低分判代码错误）；
  report.json 含 ckpt 首尾局部 sha256（非全文件）、fixture hash、逐场景指标、dup/unexpected 与
  INCOMPLETE 标记（monitor 集 31/32，一份场景 JSON 缺失，待补）。
  **协议已版本化（2026-12-02 用户决策：方案3）**：`--scene-set monitor31` 读入仓固定
  清单 `finesplat/monitor31_scenes.txt`（31 行、sha256 `78349eaf…`）——官方 monitor32
  里 `1de58be5…` 属上游 zip 缺 transforms.json（HF 重下不可补），31 是**注册子集**，
  自身完整即 `complete_protocol=true`。实测 want=31 usable=31 rejected=0；负例
  （30 项清单喂 monitor31）被拒 RC=2，判据有判别力。引用纪律：31 的结果必须写明
  31，不可当 32 引用；补齐上游后再出 32 对照版。详见 `finesplat/protocols/monitor31.md`。
  W2 负例复跑完成：`test_eval_negatives.py` **19/19 PASS**（假 ckpt/目录 ckpt/缺 ema/
  键集不符/推理 rc=1/无 summary/NaN/视图不符/重复目录/缺场景/全无产物/集外场景/
  陈旧隔离 + **新增 N13 per_view 帧副本、N14 summary.scene_name 缺失、
  N15 summary≠逐帧均值** + 合法正例）。
  2026-12-02 再审 W2 修复：原版 `per_view` 直接转 set 比较，条目级重复帧被折叠；
  `if sname and ...` 接受缺失 scene_name——两例曾 rc=0 错误成功。现改为**先检
  长度与唯一性再比 target 集合**，scene_name 必须存在非空，且 summary 须等于
  per_view 逐帧均值（对齐 metric_utils.py:203-205 官方聚合口径），三例均已判失败。
  ⚠️ **容差踩坑（已修）**：初版用固定 1e-4，把 4 组真实评测全判死（25/21/28/29
  场景伪失败）。根因是 lpips 逐帧值均为 1/8192 整数倍（该指标在低精度下量化），
  summary 是低精度均值再量化，固有差 2.4e-4~1.95e-3（相对 0.27%）。改为
  **绝对+相对双判据**（lpips 2e-3 且 5e-3；psnr/ssim 1e-4）：四组真实产物
  31 场景全过（`recheck_existing_eval.py` 对已有产物复判，不重跑推理），
  N15 注入 +1.0 仍被检出。19/19 负例全过。
  **剩余待验**：自训 step0 评测、a/b 原生 GT 相机评测、周期评测链；官方权重评测
  不等于自训 step0，故整项仍不关闭。32 场景改为 monitor31 后不再是阻塞项。）
- [ ] **预算**：正式权重/正式 batch、8 卡真实墙钟，包含数据等待、保存、评测、重启；
  分开报告 210K 发布衔接路径和 245K 满额路径。短跑停止上限不得改变 LR horizon。
  （2026-12-02 **已有8卡短跑步速，正式预算待验收**（作业201393235，三段各200步，
  稳态中位s/step；旧衔接源和缩短horizon的限制见对齐记录，不代表正式成熟负载；
  此前18号单卡随机初始化结果仅作参考）。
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

- **日常监测集 = monitor31（2026-12-02 冻结）**：官方 test manifest 按 scene ID 稳定
  排序取前 32 个，去掉上游不可用的 `1de58be5…`（缺 transforms.json，HF 重下不可补），
  余 31 个钉死为 `finesplat/monitor31_scenes.txt`（sha256 `78349eaf…`）。
  **不在运行时从 test_scenes.txt 推导**（否则上游一变协议就静默改名）；固定后不随结果
  挑选，首跑前验证各场景都满足所需 fixture。31 个自身完整即 `complete_protocol=true`，
  但引用时**必须写明 31 场景**，不可当官方 32 引用。6v 每次必测，12v 同协议跟踪。
  若数据不足则报告缺失并**整体失败**（`--strict`），不能静默补入其它 scene。
  保存全部指标，固定 8 个场景出图。上游补齐后再出 32 场景对照版
  （见 `finesplat/protocols/monitor31.md` 的升级条件）。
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

- [ ] 对齐记录中的修复 + 回归证据。（2026-12-02 最新复审：EMA覆盖、重复帧/缺scene
  身份已修；新33号判定的GPU列/NaN检查、部署只读检查等仍待修，见对齐记录顶部。）
- [ ] 正式配置冻结/预检与首次初始化、resume、独立停止上限。
  （首次初始化与 resume 源码已分离，恢复后数值验收未完成；**独立停止上限已实现，MVP单卡已验证**：
  `patch_stop_cap.py` 在 MVP/2Xplat 新增可选 `training.stop_steps`（param-update 口径），
  停止/末步保存判据用其、LR 调度 horizon 保持原 train_steps 不动；服务器已部署
  （AST OK），28 号作业 201393786 实证 train_steps=40+stop_steps=30：自然 rc=0、
  终步=30、LR 末值 3.800e-05≈理论 horizon=40 值 3.765e-05（horizon 未被改）、
  wrapper REFUSE rc=2。210K 主链 1-b 即用 train_steps=120000+stop_steps=85000。
  未配置 stop_steps 时意图保持原停止语义，尚未做完整数值回归，不称逐字节等价。
  **同轮三段8卡串联已通过201393957；2Xplat恢复仍待验**。32号脚本实测15份部署
  产物逐字节一致，整体冻结仍须补有效YAML与只读核验，见上方代码/配置冻结项。）
- [ ] a/b 原生 GT 相机评测器，固定官方 fixture。
- [ ] c 完整 Stage-1 加载验证、官方基线与分协议评测器。
- [ ] 原子 checkpoint、ready manifest、恢复状态、评测队列和报告汇总。
  （训练 checkpoint 原子完成与 ready manifest 未验收；数据转换脚本使用
  tmp+os.replace 不能作为训练 checkpoint 已原子保存的证据。）
- [ ] H100 提交薄壳：训练、评测资源、失败传播、日志及退出。
  （已有18测速/19验收/20扩转/24八卡短跑/26评测/28停止上限；26已实测，
  24修复后完整退出/同轮串联已实测；monitor31正式评测入口及周期资源调度仍待验收。）
- [ ] 短跑演练后更新 README 的可执行命令，再进行正式长训。
