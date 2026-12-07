# FineSplat Stage-1 重训：官方一致性对齐记录

## 2026-12-07 1-a→1-b 衔接点冒烟：起点 PSNR 6.81 dB 属官方设计，非链路缺陷

**结论：50 号能在 `mvp_offset` 上跑通（exit=0、出图、出 PSNR），但 1-a 120K 权重
经官方 `_expand_gaussian_head` 转成 1-b 布局后，ctx 只有 6.81 dB、比 flat 基线低
6.72 dB，渲染近乎纯白（mean=0.956）。根因是 `scale_bias`/`opacity_bias` 在两阶段
配置里本就不一致，官方转换器也不修正，靠 1-b 训练拉回。不是转换 bug。**

### 冒烟实测（job 201397626，h100a011，1 卡，34 秒）

合成 ckpt = 1-a 120K 的 `ema` 经 `_expand_gaussian_head` 转成 1-b 布局（229 键、
头 (92,1024)、`_image_offset_version=1`、offset 两行全零、SH 高阶零填），
50 号 `--views 6 --limit 2`：

| 场景 | 1-a 120K | 1-b 合成(step 1) | 差 |
|---|---:|---:|---:|
| 032dee9fb0a8 | 19.036 dB | 8.380 dB | −10.66 |
| 0569e83fdc24 | 19.576 dB | 5.245 dB | −14.33 |
| 汇总 ctx | 21.018（31 场景） | 6.812（2 场景） | −14.21 |

渲染诊断（同一 `render_split`，可直接对拍）：

| 指标 | 1-a 032dee/0569e8 | 1-b 032dee/0569e8 | 判读 |
|---|---|---|---|
| `render_std` | 0.113 / 0.250 | **0.029 / 0.067** | 渲染几乎无变化 |
| `render_vs_gt_corr` | 0.749 / 0.925 | **0.392 / 0.392** | 相关性塌到 0.39 |
| `raw_max` | 0.923 / 1.113 | **1.004 / 1.000** | 顶到 1.0 饱和 |
| 落盘 PNG mean | — | **0.956**（GT 0.579） | 画面近纯白 |

### 根因：两阶段 bias 不匹配，官方转换器不修正

| 参数 | 1-a `app_backbone_pretrain` | 1-b `app_backbone_finetune` | 同一份 raw 权重的后果 |
|---|---|---|---|
| `opacity_bias` | **−2.0** | **+4.0** | sigmoid 输入多 **+6.0**：raw=0 时 0.119 → **0.982** |
| `scale_bias` | **−6.9** | **−5.5137** | `exp(0.9137)=` **2.494×** 尺度放大 |

已核对 `/data/00950754/repos/FineSplat/src/configs/DL3DV/train/stage1/` 的官方两份
yaml，数值与我们 `configs/stage1/*.server.yaml` 逐字一致；官方
`stage1.py:1094-1162` 的 `_expand_gaussian_head` 只做「2×2 均值池化 + xyz→depth +
offset 置零 + SH0→SH1 零填」，**不改 opacity/scale 行**。故这是官方设计：
1-b 从 1-a 权重起步时本就过曝，靠 1-b 训练把 bias 学回来。

### 已排除的可能（逐项实测，权重层面全部正确）

- 头转换数学：手工复现 `rearrange`+`mean` → 23 通道、`1+2+12+3+4+1` 对齐、
  offset 两行 `absmax=0.000000`。
- SH 通道排布：`(c=3,d=4)` 拆解后 R0/G0/B0 分别 0.0165/0.0145/0.0160，
  高阶 9 项全 0；1-a 本身 RGB 三通道 std 就不等（0.0275/0.0241/0.0229），非错位。
- depth 分布：1-a `mean(xyz)` 与 1-b `depth` 过 sigmoid 后都是 **250m ± 1m**
  （`max_dist=500`），两者一致，不是 depth 均值导致塌陷。
- 高斯数量：1-a 301056（stride=1）/ 1-b 75264（stride=2），4:1 是配置使然。
- 渲染路径：两边 `GaussianRenderer.apply` 参数逐项相同，仅 `sh_degree`/`feature`
  通道数不同。

### 待验证（GPU 排上后第一件事）

1-b 训练前 5K 步内 ctx PSNR 是否从 6.8 快速回升。若 5K 处仍 <12 dB，说明
`opacity_bias` 差 6.0 太大、仅靠训练收敛过慢，需考虑改 `reset` 时对 opacity/scale
行做偏置补偿（属**偏离官方**，须先确认官方曲线再决定）。

### ✅ 已验证（同日晚，job 201397618 启动后 120 步）

**训练确实在快速拉回，无需任何偏离官方的补偿。** 训练集 PSNR 逐步：

| step | 34 | 35 | 60 | 80 | 100 | 120 |
|---|---:|---:|---:|---:|---:|---:|
| psnr | 9.44 | 10.39 | 13.6~14.0 | 13.7~14.7 | 13.2~13.5 | **16.54** |

120 步即从 9.44 升到 16.54 dB，**已超过 flat 基线 13.53**。起点 6.81 dB（50 号
6v ctx）与训练日志的 9.44 dB 不矛盾：前者是 EMA 权重在 31 场景子集上的 ctx 口径，
后者是训练 batch 单步 l2 口径，两者不可直接比。结论：**bias 失配由训练吸收，
保持官方配方不动。**

### 附：本次一并修掉的两个报告缺陷（commit 0d7f597）

- `36/39` 号 `to_sec()` 把 `squeue %M` 的 `5:35`（5 分 35 秒）当 5 小时 35 分，
  ETA 从真实 **4.1 天**膨胀成 **280 天**。改为按冒号字段数判断（1/2/3 段）。
  1-a 时期的耗时报告因此全部偏大约 60 倍，历史 ETA 数字不可引用。
- `39` 号 `grep -c` 在 8 卡 DDP 下每 rank 一行、返回多行，`[ "$X" -eq 0 ]` 报
  `integer expression expected` 并把「无 optimizer 恢复」误判成告警。已取首行。


## 2026-12-03 DL3DV 坐标约定：独立复审 a7c6286 / f220a99

**结论：当前证据不支持把 12K 的严重模糊归因于漏做 OpenGL→OpenCV 转换。**
本轮只审查、补文档，未修改转换器/训练器，未干预服务器作业。审查进行期间新增的
`bdedb30`、`ac279cf` 是本机评测工作，不属于本节两次提交的审查范围。

### 实际训练数据与调用链

`a7c6286` 对 `23_prepare_dl3dv.py` 只加说明文字，另加 24 号审计脚本和文档；
`f220a99` 只写 memory。两次提交之前就有 `W = inv(A4 @ T @ C_FLIP)`，
它们不是一次补上漏转换的训练修复。

原始 `T` 是 OpenGL c2w；`C=diag(1,-1,-1,1)` 在右侧改变相机 Y/Z 轴，
`A4` 在左侧统一改变世界坐标轴。实际链路是：

```text
原始 OpenGL c2w T
 → A4 @ T @ C：OpenCV c2w
 → 取逆写入 opencv_cameras.json 的 w2c：OpenCV w2c
 → MVP dataset.py 取逆：OpenCV c2w
 → context 平均相机坐标系归一化及尺度归一化
 → MVP 渲染时 test_c2w.inverse()：OpenCV w2c
```

原生评测器也经官方 `_w2c_stack_to_c2w` 取逆一次再归一化，没有再次乘 C。
“FineSplat 全链路要 OpenCV w2c”不准确：**相机轴约定和矩阵映射方向是两件事**。
官方相机轴定义见 [Nerfstudio 数据约定](https://docs.nerf.studio/quickstart/data_conventions.html)。

本轮通过只读 SSH，从实际训练清单 `/data/00950754/repos/MVP/data/dl3dv_train.txt`
（10,347 条）选样，直接对原始 ZIP 与落盘 JSON 做独立比较，而非只接受 24 号的 PASS：

| 检查范围 | 场景 | 帧 | 相对 inv(A4 @ T @ C) 最大绝对误差 |
|---|---:|---:|---:|
| 训练清单随机抽样，seed=9381 | 30 | 9,962 | 0.0 |
| 固定 monitor31 全集 | 31 | 10,734 | 0.0 |
| 已存官方 fixture e883bd3e | 1 | 384 | 0.0 |

前两组共检查 20,696 帧（按两组计数），逐场景帧数、帧文件名顺序均吻合；
fx/fy/cx/cy 与原始数值除以 8 的误差均为 0；原始 `applied_transform` 均匹配 A4。
所有检查场景均不匹配漏 C 的候选式。官方 fixture 来自仓内既有
`fixtures/opencv_cameras_e883bd3e_official.json`，本轮不是重新下载官方数据。
这是“抽样训练集 + 全量固定评测集”的证据，不能表述为 10,347 场景全部验收。

### 新审计脚本仍须修复的问题（交给 WorkBuddy）

1. **[P2] P2 丢弃读取失败，0/0 也能 PASS。**
   `24_audit_dl3dv_pose.py:264-275` 过滤所有 `err`，之后仅比较命中数和剩余数量。
   本轮 CPU 真实 CLI 负例：原始 ZIP 可读、产物场景目录存在，但没有相机 JSON；
   使用 n=1、workers=1、不传 finesplat-repo，打印匹配 0/0，最终 AUDIT PASS、退出 0。
   **修法**：先固定 requested 场景身份集合，报告 success/failed/skipped，失败不得
   静默换样或缩小分母；零成功和不完整覆盖必须失败。P3 跳过时不能输出已验证 P3。
2. **[P2] P3 的六相机完整圆环退化，180° 结论不成立。**
   `24_audit_dl3dv_pose.py:164-184` 的六个朝向相加近零：float64 平均 forward
   范数 7.63e-17；送入官方 float32 平均坐标系函数，所得旋转块 det≈4.17e-10，
   正交误差最大 1.0。它不是合法旋转矩阵，不能再套 trace/arccos 算旋转角。
   独立反例：六台平行相机 R=I、中心沿 x 轴排列，右乘 C 后经官方归一化，
   归一化相机旋转最大差为 0。因此“漏 C 后归一化必差 180°”不是普遍定理。
   **修法**：改用非退化真实 context 或有限角度弧线，先验证均值轴范数、正交性、
   det 和可逆性；再验证一致变换后的射线/重投影。不要把旋转差必须 >1° 作为验收。
   这不意味着可以删 C：相机换基通常会改变图像射线与相对几何，仍须遵守官方格式。
3. **[P2] scan-only 入口不能运行。**
   `24_audit_dl3dv_pose.py:217-229` 将 main 内局部函数交给 ProcessPoolExecutor。
   本轮真实 CLI、workers=1 即复现 `Can't pickle local object 'main.<locals>._scan'`，
   退出 1。**修法**：worker 放模块顶层，显式传路径，增加该入口实际执行验证及
   空样本/全部读取失败验证。

### 三条审计缺陷已修复并复验（WorkBuddy，2026-12-03 晚，commit 见下）

三项**全部复现、全部成立**，已重写 `24_audit_dl3dv_pose.py`（307 → 约 440 行）。

| # | 审查项 | 复现 | 修复 | 复验证据 |
|---|---|---|---|---|
| 1 | P2 丢弃读取失败，0/0 也 PASS | ✅ 真跑：`--fs-root` 指向「有场景目录、无 json」的临时树，n=1，旧版打印 `0/0` 后 AUDIT PASS | 新增 `Report` 记账类：固定 requested 身份集合，verifed/failed 分开计；`coverage_ok()` 要求 **验证数>0 且 failed==0 且 验证+失败==请求数**，否则 FAIL；P3 未执行直接记 FAIL | 同一负例现在输出 `P2: requested=1 verified=0 failed=1` → AUDIT FAIL；**外层退出码 1**（不是打印 PASS 而 rc=0） |
| 2 | P3 六相机圆环退化，180° 结论不成立 | ✅ 实测 avg_frame 旋转块 **det=4.166e-10、正交误差 1.000e+00**（我原来的造数同款） | ① 删除合成圆环，改用**真实 DL3DV 场景的 6 帧等间距 context**；② 先算 avg_frame 的 det/正交，不合法则**拒绝下结论并记 FAIL**；③ **不再用「归一化后旋转差」当判据**，改用同一像素的世界射线夹角（与平均相机系无关） | 修后：真实场景 avg_frame det=1.000000、正交 1.19e-07（合法）；`A4` 消去实测 平移差 **5.96e-08~1.79e-07**；`C` 的射线夹角 **中心像素恒 180.00°**、四角 143.44°。退化造数现在被判 `legal=False` 并拒绝出结论 |
| 3 | scan-only 入口不能运行 | ✅ `Can't pickle local object 'main.<locals>._scan'`（workers=1 即复现） | worker 全部移到模块顶层（`scan_one`/`p1_one`/`p2_one`），参数显式传路径 | `--scan-only --n 3 --workers 2` 实跑通过，`scan: requested=3 verified=3 failed=0`，rc=0 |

**额外发现（我第一版写错、本轮自我更正）**：我原先断言「漏 C 后相对位姿逐位不变、
所以相对位姿指标发现不了」。**这是错的**。`c2w_bad = c2w @ C` ⇒
`inv(c2w_bad[0]) c2w_bad[1] = C·R_rel·C`（C 自逆），相对旋转**会变**。
真实场景实测相对旋转差 **2.75～20.3**，与该式残差 **0.00e+00**。
正确表述是：**相机中心逐位不变、相对旋转被 C 共轭、射线方向整体反**。
三份文档（NOTES 46 / TRAINING_CODE_ANALYSIS / TRAINING_REVIEW）已按此更正。

**判据口径也随之更换**：`dot(cam_+z, 相机→质心)` 降级为「仅参考、不作验收」——
纯前进式拍摄会趋近 0，且相机中心均值 ≠ 场景中心（审查已指出这一点）。
P1 只报原始 `applied_transform` 是否存在及其取值种类；**结论完全由 P2 逐位对拍承担**。

### 12K 模糊是否由位姿引起：不是

这是本轮最需要明确的判断，**结论是否定的，不需要因位姿重训**。

直接核对「正式训练实际读的那份清单」而不是只看转换器产物：
`/data/00950754/repos/MVP/data/dl3dv_train.txt` 的 10,347 条为逐行绝对路径，指向
`dl3dv_480_fs/train/<id>/opencv_cameras.json`，并被 `yaml/1a_r1_12000.yaml:46`
的 `data.data_path` 直接引用（即训练读的就是这些 json，不是另一份副本）。
按审查给的 seed=9381 另抽 20 个场景，与原始 zip 逐位对拍：

| 抽样 | 匹配 `inv(A4@T@C)` | 匹配 `inv(A4@T)` | `withC` 误差 | 漏 C 式误差 |
|---|---:|---:|---|---|
| 训练清单 20 场景（6,624 帧） | **20/20** | 0/20 | 0.0e+00 | 6.0e+00 ～ 1.7e+01 |
| 24 号 P2（12 场景） | 12/12 | 0/12 | 0.0e+00 | 4.1e+00 ～ 1.3e+01 |

即**训练用的位姿是正确的 OpenCV w2c**，`C_FLIP` 已经在这条链里生效。
所以「位姿换基漏了 → 重影」这个机制在**本次 1-a 12K 里不成立**：
它描述的是一个**假设性的**错误配置，不是已经发生的事实。

**那么 12K 模糊的原因仍未定位**。已排除的与仍未排除的：

- 已排除：位姿坐标系约定（本节）；评测器四项（前一轮已修，见下）；数据残缺（清单 10,347 条全部有 json 与图）。
- 仍未排除（按 `STAGE1_ALIGNMENT` 原有诊断顺序）：噪声/纹理信息瓶颈（`ge` 仅 0.08 = GT 的 8%）、
  步数不足（12K vs 官方 120K，cosine horizon 仍是 120K）、MVP 重建分支随机初始化 +
  单阶段 12K 不够、context 自身能否过拟合尚未验证。
- **尚未做的关键判别**（建议下一步，成本低）：固定 batch 让 context 视角自身过拟合。
  若 context 自己也糊 → 问题在学习/渲染链路，与跨视角几何无关；若 context 清楚而
  held-out 糊 → 才轮到跨视角几何/位姿类问题。这一步不做，任何"位姿导致模糊"的说法
  都无法证实或证伪。

### 需要纠正的解释与下一步判据

- 本节收紧 NOTES 第 46 条、TRAINING_CODE_ANALYSIS、TRAINING_REVIEW 和同日 memory
  中的因果断言。相机朝向与“相机中心质心”的点积只是轨迹相关启发式，质心不等于
  场景中心，不能单独证明坐标约定；提交中没有可复核的 45 个前景点定义/投影测试，
  不能用“45/45 z 为负”证明当前训练模糊的原因，更不能断言网络只能学均值。
- 统一世界刚体换基在非退化的平均相机归一化下可被消去，但不能泛化成“任意 A4
  错误都无害”；逐帧不一致、反射、尺度或其他几何量未同步变换不在这个结论内。
- 不要给现有 JSON 再补一次 C，不要只凭坐标转换传闻废弃 12K 或重新开始训练。
  本轮也没有证明其他训练环节完全正确，更没有证明“12K 模糊就是正常未收敛”。
- 保留每 5K checkpoint 与固定 31 场景的同帧图/指标；继续已有 model/EMA、
  context/held-out 分开渲染、固定 batch 过拟合和梯度/高斯统计诊断。若 context
  自身也不能拟合，应先定位学习或渲染链路；context 好而 held-out 差再查跨视角几何。
  loss 下降或单独一张模糊图均不足以定因，也不要以官方最终 1-c 权重直接定义 1-a
  12K 应达到的门槛。官方 EPA 是评测时位姿优化，与离线坐标格式转换须分别讨论。

### “从头训练”的实际起点

已读服务器 `stage1_formal/logs/1a_formal_12000.log`：记录 No checkpoint found，
首个参数更新为 1；归档 `yaml/1a_r1_12000.yaml` 没有指定重建预训练权重。
因此本次 1-a 的 MVP 重建网络是随机初始化，不是拿 FineSplat 最终权重增训。
但感知损失使用预训练、冻结的 VGG19。1-b 接续 1-a；后续 1-c 配方还使用预训练
DA3 Giant 几何分支。因此“从零”不能解释为整个 Stage-1 所有网络均随机初始化。

## 2026-12-03 12K 完成后：1-a 原生评测器审查

> **状态更新（同日）：四项已全部修复并重评，见下方「修复与复验结果」。
> 原始审查内容保留，供对照检查是否真的修到位。**

审查基线 `9423ffd`（实现 `eec713b`）。本轮只改审查文档，不改实现、不提交或干预
服务器作业。结论：**12K 成果保留，固定留出 PSNR 改善可信；评测器尚不能签为完全
对齐官方。先修下列评测问题，用现有三份权重重评，不需要为这些问题重训。**

### 发现与交给 WorkBuddy 的修复要求

1. **[P2] 指标输入提前 clamp，LPIPS/SSIM 偏离官方口径。**
   `evaluate_stage1_native.py:520-538` 把 `render[0]` 截断后传给 `_save_metrics`。
   服务器 FineSplat `src/utils/metric_utils.py:239` 明确保留原始渲染值：只有 PSNR
   内部 clamp，LPIPS/SSIM 不 clamp。本机调用真实 `eval_one_scene`、替换模型及
   指标接收端的 CPU 探针：原始输出 [-0.2,1.2]，接收端实际只见 [0,1]。
   **修法**：原始 float 渲染进入官方评分，保存 PNG/显示使用独立 clamp 副本；
   报告记录 raw min/max/越界比例。增加越界输出负例，修后重评 5K/10K/12K。
   当前 PSNR 不受这次额外 clamp 影响；LPIPS/SSIM 的实际差值未量测，不引用官方
   注释里的微小差值作为本轮误差上限，也不能从量化 PNG 恢复 raw 指标。
2. **[P2] `--limit` 可以绕过完整协议判定。**
   `evaluate_stage1_native.py:708-720,778` 在截断场景前设置 complete_protocol，
   最终只对截断后的 good 验收。CPU 隔离探针调用真实 CLI/main（仅替换 GPU 模型/
   渲染）：`--strict --limit 2` 得到 `status=succeeded, complete_protocol=true,
   scenes_wanted=31, n_scenes=2, incomplete_note=""`，退出 0。
   **修法**：以原始 requested scene 身份集合验收完整性，调试子集显式标 incomplete，
   strict 下不得成功；拒绝负 limit。测试必须走 main 和报告/退出码，不能只测 judge。
   本次实际三轮均 31/31、没有 limit，已有成绩不受该漏洞影响。
3. **[P2] 平坦基线与模型 PSNR 混用两种聚合。**
   `evaluate_stage1_native.py:541-568` 的 flat 用所有 target 的 pooled MSE 再取 log，
   模型 summary 却是逐视角 PSNR 均值。log 非线性使 flat 偏低，夸大超出基线的收益。
   真实函数 CPU 探针算出 30.967915 vs 同输入逐视角均值 31.185942。
   **修法**：同一逐视角 PSNR 实现后求均值；加各 target 方差不同且 render=flat 的
   负例，必须得到增益 0。用本次已存 `per_view_flat_psnr` 重算，flat 应为
   **13.453801**，5K/10K/12K 收益 **+0.523946/+1.174116/+1.600716 dB**；
   `<= flat+0.2` 告警数应 **7/7/1**，真正 `<= flat` 为 **5/4/1**，二者不能混称。
4. **[P2] 报告与执行文档扩大解释、混淆官方权重来源。**
   `evaluate_stage1_native.py:807,841-850` 的“完整 Stage-1 + e2e 抽取”、
   “1=同等锐度”“不高于平坦基线说明整幅单色”不成立。
   **修法**：主基线仍为 `train/stage1_224res.pt`（e2e 前），不是从最终 FineSplat
   抽取。gradient energy ratio 仅是相邻像素差分能量比，不是锐度百分比或几何精度；
   低 PSNR 也可能来自错位/曝光/颜色误差，单凭阈值不能断定单色塌缩。
   去掉“训练 1K 最好已被证伪”：本轮没有固定集 1K checkpoint 评测。

### 修复与复验结果（WorkBuddy，2026-12-03，重评作业 201394831）

四项逐条关闭，**未重训、未动三份 ckpt**，旧产物 `stage1_eval_native/` 保留，
新产物在 `stage1_eval_native_v2/`。回归 **27 → 49 项**。

| # | 修复 | 复验证据 |
|---|---|---|
| 1 | raw 进 `_save_metrics`，PNG 用独立 clamp 副本 | 本轮 raw 值域 **[0.066,0.977]、越界 0.0000%（0/7,225,344 px）**，故三指标**数值不变**；越界回归 R1/R1b/R1c/R2 用 fake 模型强制 [-0.2,1.2] 验证 |
| 2 | 完整性按原始请求集合；`--limit` 强制 incomplete；strict+limit 冲突即失败；拒负 limit | 审查报的 `--strict --limit 2 → succeeded` 已复现并封堵；真实 main/退出码回归 M1–M4 |
| 3 | flat 改逐视角均值 | pooled **13.429825** vs per_view **13.453801**（差 **+0.023976**，与审查给的 13.453801 逐位一致）；基线 **13.454**，收益 **+0.524/+1.174/+1.601**；`<=flat+0.2` 告警 **7/7/1**，严格 `<=flat` **5/4/1** —— 与审查预测完全吻合 |
| 4 | scope_note / 措辞纠正 | 参照物改为 `train/stage1_224res.pt`（README 第54行，Stage-1 供 Stage-2 用），非 `finesplat_224res.pt`；ge 注明非锐度百分比；近平坦告警补"低 PSNR 也可能来自错位/曝光"；**删除"训练 1K 最好已被证伪"**（本轮无 1K ckpt，`checkpoint_every: 5000`，无固定集证据） |

**变异体验证（测试确能检出错误版本）**：
- A 评分改回 clamp 后张量 → D3c/R1/R1b FAIL
- B 去掉 `complete_protocol=False` → M1b/M2b/M2c FAIL
- C flat 退回 pooled → D2f FAIL（flat 30.43 vs pv_mean 73.71）

**C 曾漏检**：初版 D2 只做静态 grep 与自造样例对比，变异体 C 全绿通过。
已补 `_check_flat_behavior()` 真跑 `eval_one_scene`（render 取 flat），
要求 `flat_baseline == mean(per_view_psnr)` 且该样例能区分两种口径。
这是"测试必须检出错误版本"在本轮的第二次实况踩坑。

**仍未关闭（不得随本次修复销项）**：周期队列/ready manifest；
1-b 真实 ckpt 验证；固定 case 预处理数值对拍；target RGB 置换后 render 不变测试。
corr 至 10K 饱和 0.578、ge 仅 0.08（GT 的 8%），**锐度严重不足是续训前必须写明的事实**。

---

### 已确认的执行与边界（原始审查，保留）

- 只读复核 `201394189`：实际日志 fwdbwd/param_update 都到12000，末步保存成功；
  run_status rc=0；OOM、trainer非有限跳步、Traceback均0。状态文件旧 `0\n0`
  问题是已记录的报告误报，不据此推翻实际训练完成。
- 只读复核 `201394816`：三轮 `EVAL_EXIT=0`、`evaluated=3 failed=0`；逐轮重新读
  原始 metrics.json 经场景/target/聚合判定均31通过、0错误，非空成功标记。
  统一 monitor31 清单 SHA256 `78349eaf…`、6ctx8target fixture `ecb007c4…`；
  EMA228键，SH0、train_stage1，224，ProPE28×28/14×14；本地/服务器评测器
  SHA256同为 `ad6e6852…`。
- 原生 MVP 前向的高斯仅依赖 context RGB/相机；target RGB 用于视角数量和渲染后的
  loss，未发现 GT 图像进入高斯预测。姿态中心与尺度只由 context 决定，目标相机
  同变换；本次采用 FineSplat 固定验证预处理，不宣称等同 MVP 随机训练采样。
- 主 PSNR均值 **13.977747 → 14.627917 → 15.054516**，5K→12K **+1.076770dB**。
  严格符号统计是30升、1降（`286239bd…` **−0.031908dB**）；若把±0.05dB称持平，
  须显式写阈值，才可写30升、1持平。12K不是官方1-a 120K终点，也不是完整Stage-1。
- 本机现有测试 **27/27** 通过，但主要覆盖判定层/静态守卫；上面三项真实函数/
  main 探针证明它们尚未覆盖评分数据路径与完整性状态。补回归后再关闭审查项。
  后续补固定 case 的预处理数值对拍、target RGB 置换后 render 不变测试；1-b真实
  checkpoint尚未在本轮验证，不能把1-a成功扩为a/b全部验收。
- 继续顺序：修评测及新增负例 → 三份已有权重同协议重评并保留旧报告版本 →
  固定样例目检 → 再按执行计划续训并每5K保存/评测。周期队列/ready manifest
  不因37号批量补评成功而自动销项；不重置120K LR horizon。

## 2026-12-02 第三轮复核：旧漏洞已修，新恢复验收脚本仍有错误

审查基线 `94af600`，另只读审查尚未提交的 `33_2xplat_8card_resume_job.bash` 与
`compare_2xplat_8card_resume.py`。本轮只改审查记录，不改 WorkBuddy 实现，不修改、
提交或终止服务器作业。**认可已完成的修复，但“仅剩2Xplat恢复”不符合执行计划现状。**

### 本轮确认的进展

- 本机 WSL/CPU 复跑评测测试 **19/19 通过**。上一轮的重复 target 帧、缺 scene_name
  漏洞已关闭，新增 summary 聚合一致性检查也有负例；不再重复要求修这两项。
- 服务器 `201393896` 的16项判定通过、B2真实退出0；两仓 EMA 恢复瞬间探针验证了
  `auto_resume_job` 能加载 EMA，模拟覆盖能被检出。当前 trainer 文件 hash 与重建报告
  一致，保留 EMA 的条件分支已在位。边界：探针在独立小模型上直接调用加载函数，
  未走完整 trainer 初始化后第一步；后续固定batch/RNG更新状态对拍仍未实现。
- `201393957` 三段8卡同轮 a200→b200→c200 真实完成：run_status 三段均
  `rc=0 steps=200 want=200 step_ok=1 ck_read=0`，a还验证fresh初始化；sbatch最终
  ALL_DONE，保持原120K/120K/5K horizon。旧“未同轮串联/未自然退出”结论已过时。
- 重建报告确实记录15份部署产物复现、0项失败，当前两个 trainer hash 仍匹配。
  这支持源码/数据清单可重建；配置和反向差集的验证范围见下文，不能扩大为全部配置
  与运行状态已独立重建。
- 按 WorkBuddy 记录的用户决策接受 **monitor31 v1**；不再把补齐原32场景作为阻塞。
  正式比较须明确31场景、同一清单/fixture，并在该协议缺样例时失败。

### P1：33号恢复验收把GPU利用率当成GPU编号

`compare_2xplat_8card_resume.py:90` 使用 `gpu=parts[1], fb=parts[8]`；33号实际
`nvidia-smi dmon -s um` 无时间戳，表头为 `gpu sm mem enc dec jpg ofa fb bar1 ccpm`，
正确位置是 `parts[0]` 和 `parts[7]`。现实现把SM百分比当GPU编号、BAR1当显存。

本机8卡合成记录全部SM=100，函数返回 **1卡 / {100:47649}**。只读实测正在运行的
`201394002` 的 `work/dmon/A.csv`，现逻辑统计 **39卡**，按表头正确读取为 **8卡、ID0～7**。
因末尾要求hot==8，健康训练也会被判失败（其它数据也可能偶然凑成8而假通过）。
此外合并A/B1/B2所有日志只能证明某组用过8卡，不能单独证明B2恢复组参与度。

要求按表头解析，逐组验证0～7身份；加入带/不带时间戳、8卡全满载与缺1卡负例。
**保留当前训练与日志，修判定后复判；无需仅为解析错误重跑训练。** 此次查询作业仍在
运行，不能提前写恢复通过；本轮没有操作该作业。

### P1：恢复比较遇到NaN会报告零差异

`compare_2xplat_8card_resume.py:48-50,63-65` 先计算差再用 `if d > worst` 更新最大值；
NaN比较为False，worst保持0。本机直接调用 `sd_worst({'w':tensor([nan])},
{'w':tensor([0.])})` 返回 **(0.0, '', '')**，会通过2e-4阈值。optimizer相同写法也受影响。
只搜日志中的 `NaN or Inf loss` 无法代替checkpoint张量有限性验证。

要求先对model/EMA/optimizer所有相关张量检查isfinite，再比差；核验恢复终点的
forward及param_update双步数、optimizer/scheduler状态，加入NaN、Inf、缺键、错shape
负例。本发现是判定器反例，**不代表当前训练产物实际含NaN**。

### P2：统一部署的 --check 会实际打补丁

`stage1_deploy.py:219-230` 在 `--check` 下仍执行 `fix_ema_resume.py` 和
`patch_stop_cap.py`，没有只读分支。用本机临时最小副本真实调用
`--check --skip-setup --skip-ema-probe`，虽然最终rc=1，trainer已被写入EMA补丁。
因此“检查失败但文件未变”也不成立，不能把此入口用于无副作用审计。

要求check只读验证、缺补丁即失败；真正部署才写文件。分别测试正确副本、缺补丁副本、
失败中途三种情况下check前后全文件hash不变。另修 `--stage ab` 仍强制调用两仓补丁
的问题，并在依赖步骤失败时停止，避免继续修改后续仓库。

### P2：monitor31尚未接入实际26号入口；冻结报告范围写大了

- 26号仍执行 `output/eval_prototype/evaluate_stage1.py --scene-set monitor32`，不传strict。
  实际临时副本hash=`203d6f73…`且没有monitor31分支；仓内/本机是`d96456ca…`且有该分支。
  最新真实评测 `201393928` 仍是旧32协议下31/32诊断。统一正式执行路径，改用
  monitor31+strict后补一轮正确标识的基线/自训报告；脚本生成的protocol_note仍误写
  “缺transforms.json”，应同步已纠正的“有元数据但没有图像”归因。
- `freeze_rebuild_verify.py:287-292` 给live/fresh传入相同media_code_finesplat，收集器
  `collect_freeze_manifest.py:148-152` 从该路径取配置。服务器两份manifest的三个
  config.path **逐项为同一个物理文件**，哈希相等只证明重复读取，没验证独立生成或
  实际启动YAML。应分别冻结源模板、生成后的有效YAML及允许覆盖差异。
- 所谓“反向git status差集为空”并非当前程序检查：代码只遍历live脏文件，并在反向
  段比较trainer标记计数，没有枚举fresh完整脏文件集合。补集合检查或收窄完成表述。

### 放行范围与后续交付

修复上述判定/部署问题后复用已有产物复判。当前仍需完成：2Xplat8卡恢复的真实结果与
状态验证、自训step0和a/b原生GT评测、周期checkpoint原子完成/ready标识/评测队列、
失败处理与恢复演练、含这些开销的预算。训练数学对拍和10347/10350偏差也保留原边界。
源码可重建、冒烟串联通过和完整官方效果复现是不同结论；不得用“只剩一个关卡”覆盖
执行计划里仍未实现的每5K保存评测要求。

---

## 2026-12-02 第三轮复核 P1/P2 修复与复验（应 GPT 审查）

针对上方「第三轮复核」，四项全部修掉并用**反例**证明能被检出。**未重跑训练**，
复用 33 号已有产物复判（复核明确许可）。

| 复核项 | 修法 | 复验证据 |
|---|---|---|
| P1 dmon 把 SM% 当 GPU 号 | 按**表头**取 `index("gpu")`/`index("fb")`（兼容 `-t` 时间戳）；改**逐组**判 0~7 | 33 号产物复判：A/B1/B2 各自 `[0..7]` 全 PASS；`test_2xplat_judge_p1.py` N17（带时间戳）/N18（B2 缺 1 卡）均检出 |
| P1 NaN 比较静默通过 | 比差前 `torch.isfinite` 校验 model/ema/optimizer 全部张量；ckpt 终点另查双步数 + 含 opt/sched + 有限性 | N12 model NaN / N13 ema Inf / N14 `exp_avg` NaN 全部 `worst=inf` 判失败；正例仍为 0 差、1e-3 微差可测 |
| P2 `--check` 会实际打补丁 | 两子脚本各加 `--check`（只核标记+AST），主入口透传；`--stage ab/c/both` 按 stage 只给对应仓；前序失败即停（`_chain`） | 重建副本三 stage `--check` 全 rc=0 且 **mtime 未变**；缺补丁副本三 stage 全 rc=1 且 **md5 未变**；`--stage ab` 完全不含 2Xplat 步骤 |
| P2 冻结对拍 live/fresh 共用配置路径 | fresh 侧独立 `finesplat_copy/`（configs+patches+protocols+收集器本体）；「反向差集为空」改为**程序断言** | 32 号重跑 RC=0、15/15 复现；反向断言逐仓 PASS（MVP live=10/fresh=10、2Xplat 5/5） |

**仍未处理（保持原边界，不扩大表述）**：
- 自训 step0 评测、a/b 原生 GT 相机评测、周期 checkpoint 原子完成/ready 标识/
  评测队列/失败恢复演练、含这些开销的预算；训练数学对拍；10347/10350 数据偏差。
- 探针在独立小模型上直接调加载函数，未走完整 trainer 初始化后第一步；
  固定 batch/RNG 的更新状态对拍仍未实现。

> 上表第 4 行的「反向差集程序断言」与「fresh 独立配置」已在同一轮补齐；
> 但当时**仍有两项没做**（26 号入口未统一、启动 YAML 未冻结），见下一节
> 「第三轮复核 P2 剩余两项」——那份表只覆盖了当轮宣称修掉的部分。

---

## 2026-12-02 第三轮复核 P2 剩余两项（上一节遗漏补完）

上一节的复验只覆盖了四项中的判定器/部署部分。逐条回读复核原文后发现
**还有两项当时确实没做**，本轮补齐：

| 复核项 | 当时的实际状态 | 本轮修法 | 复验证据 |
|---|---|---|---|
| P2 monitor31 未接入 26 号入口 | 26 号仍跑 `output/eval_prototype/evaluate_stage1.py --scene-set monitor32`，**不传 strict**；该副本 md5 `d2c57607`、`grep monitor31`=**0 次**，与仓内 `7b993bac`（含 12 处 monitor31）不是同一份代码 | 26 号改指**仓内受 git 管理的** `finesplat/evaluate_stage1.py`；协议固定 `--scene-set monitor31 --strict`；加前置门「EV 不含 monitor31 分支即 `exit 8`」，并落 `eval_script_md5.txt` + git commit 便于溯源 | 副本 md5 实测 `d2c57607`、`grep -c monitor31`=0；仓内 `7b993bac`、12 处 → 前置门能拦住旧副本 |
| P2 冻结报告把「配置已冻结」写大 | 清单 `configs` 段只有 3 份**源模板**；24/33 号实际喂给 trainer 的是运行时生成的 `1a/1b/1c.yaml`、`A/B1/B2.yaml`（含 stop_steps 等覆盖），**完全没有入清单**。故「配置哈希一致」只证明源模板相同，不能证明那次训练用的哪份配置 | 收集器新增 `run_configs` 段（`--run-yaml-dir` 可重复）：记每份启动 YAML 的 SHA 与 `override_vs_template`（changed/added/removed 标量键 + 源模板路径）；对拍脚本把 `run_configs` 纳入逐项比对；32 号入口传两个实际 YAML 目录 | 32 号重跑 **RC=0 / verdict=PASS**，`run_configs` 6 份全 **SAME**；覆盖差异如实记录：`1a` changed=1+`stop_steps`、`1b`=2+`stop_steps`、`1c`=5+`stop_steps`、`A/B1/B2` 各 6 + `reset_training_state`/`stop_steps` |
| （附）脚本内 protocol_note 归因仍写错 | `evaluate_stage1.py` 三处（docstring、monitor31 分支注释、`protocol_note` 文本）仍写「上游 zip **缺 transforms.json**」，与已实测纠正的「元数据完好、图像全空」矛盾 | 三处统一改为「空图包：transforms.json 完好 283KB/319 帧/内参齐全，但 `images_8/` 为空、图像数 0；HF 同文件 size 也是 45002，重下不可补」 | `grep -n transforms.json` 三处文本均为新表述；`test_eval_negatives.py` 19/19 仍全过 |

**这一项仍没做（明确记录，避免再被当成已完成）**：
- **未补跑新一轮 monitor31+strict 的真实基线报告**。当前 `stage1_eval/main/6v/*/run_*/report.json`
  最新几份仍是旧副本产物（`scene_set=None`、`protocol_family=None`、
  `complete_protocol=False`、usable=31/rejected=1），无法作为「31 协议正式基线」引用。
  需要提交一次 26 号作业产出带 `protocol_family=monitor31`、`complete_protocol=True`
  的新报告后，才能销这一项。

---

## 2026-12-02 关「2Xplat 8 卡长程恢复」

**结论：通过。** 33 号作业 201394002（8 卡、三段 A/B1/B2）+ 34 号作业 201394058
（确定性对照），复核后复判 **22 项 PASS / 0 FAIL，RC=0**；负例 11/11 被检出。

| 项 | 实测证据 |
|---|---|
| 8 卡真参与 | dmon **逐组**验证 A/B1/B2 各自升载 GPU 均为 `[0..7]`，峰值 47.2~47.7 GiB |
| 长程跨边界 | stop_steps=240，跨两次 checkpoint_every=120，ckpt_120/240 均落盘 |
| 真中断→重启 | B2 经 wrapper `RESUME from step 120`，首步=121（非从 0 重跑） |
| 状态恢复 | 日志含 optimizer/scheduler 恢复 + EMA 恢复 + `resumed: keep EMA restored` |
| horizon 未压缩 | `train_steps` 保持官方 5000，只加 `stop_steps`；LR 三段恒 2e-5 |
| 恢复连续性 | 恢复点跳变 3.19e-02 ≪ 常规步中位 1.55e-01（无突跳） |
| 自然退出 | B2 子进程真实 rc=0（`B2.exit`）；ckpt_240 双步数=240、含 opt/sched、张量全有限 |
| 恢复瞬间 EMA | 2xplat flavor 探针 4/4 PASS，`--simulate-bug` 被检出 |

**本轮最贵的教训（34 号专门验证）**：8 卡 DDP **不可逐位复现**——同配置连跑两次
仅 20 步，ckpt 就差 model 2.689e-04 / ema 3.338e-06（NCCL 归约顺序 + bf16
autocast）。所以「A 与 B1 的 ckpt 必须逐张量相等」这条单卡判据在 8 卡下必然
误杀，已改判「同分布容差 1e-2 + 恢复点连续性 + 跳变分布同阶」。

---

## 2026-12-02 关「干净副本重建冻结清单」（W0 最后一项）

**结论：通过。** 从 GitHub 按冻结 commit 干净 clone 三仓 → 统一部署链重建 →
与现网工作副本逐文件 SHA256 对拍，**15 个部署产物全部一致、未复现 0 个**。

| 项 | 证据 |
|---|---|
| clone commit | MVP `a2030d43cd40`、2Xplat `40e7a224`、FineSplat `886513cc` |
| 部署入口 | `stage1_deploy.py --stage both --require-data-rebuild`（9 项标记 + AST 全绿） |
| 逐字节一致 | 5 个源码修改 + 2 份数据清单 + 4 个 `.bak_stage1` + `mvp_offset.py` + 3 份 YAML |
| 反向检查 | 重建副本 `git status -uall` 差集为空（不多打任何东西） |
| 独立语义核验 | 重建副本 `--check` 9/9；EMA 恢复探针 MVP/2Xplat 各 4/4 PASS，`--simulate-bug` 均检出 |
| 判据自检 | `--selftest` 6 类全 PASS（含 CRLF 差异必判 DIFF），本机与服务器各跑一次 |

报告：`/data/00950754/output/freeze_rebuild/freeze_rebuild_report.json`（`PASS`）。
入口：`canada_h100/32_freeze_rebuild.sh`；判据：`finesplat/freeze_rebuild_verify.py`。

**本轮新发现的实质缺陷（已修）**：上游自带数据清单不是正式清单——MVP 是
**9995 行、前缀 `dl3dv_undistort_hr/`（去畸变）**，2Xplat 是 **10350 行带 `path/to/`
占位前缀**；按旧 setup 从干净上游部署会让 1-a/1-b 吃到去畸变子集，而哈希对拍
（两边同错）照不出来。部署链现已强制 `--require-data-rebuild`，从 `train_scenes.txt`
确定性生成 10347 行清单，重建副本 sha256 与现网完全一致。

11 个手工残留（`_probe_scene/`、`*_smoke.txt`、`*.bak_ckpt`）如实列出并说明现网
不是纯部署产物，但不参与训练语义。冻结清单已按新结构重生成：
`finesplat/preflight/code_freeze_manifest.json`（23 条 patches 无 missing，
新增 `data_lists` / `finesplat_sources` 段，补入此前漏掉的
`2xplat_da3_grad_ckpt.patch`）。

剩余未闭环项：**2Xplat 8 卡长程恢复**（仅单卡 40 步实证）。

---

## 2026-12-02 WorkBuddy 修复后复审：真实评测已通，长训验收尚未闭环

本机审查基线 `731cd56`；只读核对服务器 trainer、日志和报告，并在本机 WSL/CPU
复跑评测测试。**本轮认可实际修复和成功执行，但暂不放行数天正式训练。** 未改训练或
评测实现，未安装环境、提交或停止服务器作业。下面是最新状态，下方旧审查保留为历史。

### 已确认通过的部分

- EMA 覆盖实现已修复：服务器 MVP `train_stage3.py:132`、2Xplat
  `src/commands/train.py:270` 以恢复步数判断，resume 不再执行 `decay=0` 同步；
  这关闭了旧实现缺陷，不能代替恢复后状态测试。
- 真实评测作业 `201393619` 已成功完成 gsplat render/backward 和四次推理。
  日志 `/data/00950754/logs/stage1_eval_201393619.out`，报告在
  `/data/00950754/output/stage1_eval/{main,gt}/6v/{official_stage1_224res,ours_1c_step200}/`。
  四份均为 **31/32 场景、complete_protocol=false**，缺同一场景转换 JSON：

  | 权重 | main PSNR | GT 相机 PSNR |
  |---|---:|---:|
  | 官方 `train/stage1_224res.pt` | 23.340 | 26.144 |
  | 自训 1-c step200 | 12.036 | 11.893 |

  LPIPS/SSIM 也有有限非空数值。200 步产物仅证明评测可运行；低分不能单独证明训练有
  bug，也不能认为其已接近官方效果。它仍来自旧短跑配置/衔接，不是正式三段训练结果。
- 本机复跑 `test_eval_negatives.py` **16/16 通过**。旧空指标、重复场景目录、陈旧输出、
  缺文件/EMA 等问题在这些测试覆盖范围内已修复。它使用合成数据和假推理，是判定器测试，
  与上述真实 GPU 评测分开记录。
- 26 号聚合推理失败码、27 号 pipefail/API 探针修正，GPU 实际前后向已成功。
  24 号源码改成自然 wait/超时失败；尚未找到修复后完整三段 8 卡自然退出的运行证据。
- 28 号作业 `201393786`：`TORCHRUN_RC=0`、终步30、ckpt10/20/30、wrapper拒绝重跑rc2。
  末 LR=3.800e-5，与 horizon40/warmup5 理论约3.765e-5相符，支持“停止点未压缩调度”。
  **仅 MVP 单卡实测**；检查程序实际只约束末 LR 在峰值的3%～60%，不是注释所称逐步对拍。
- 审查期间服务器仓由 `e249f0a` 更新到 `731cd56`，末次复核与本机 HEAD 相同。
  本机、服务器仓内、`output/eval_prototype/` 三份评测脚本 SHA256 均为
  `d6b3416b6c5ba891d095da005e4031d0fbf6ea538f2ccdee678570a1d9ab0827`。
  不能继续把“服务器未拉取”当当前问题；但运行副本、补丁部署与新冻结清单仍需闭环。

### P1 / W1：新恢复判据仍不能检出恢复时 EMA 被覆盖

`compare_resume_ckpts.py:139-143` 只要求 B40 的 `lag(EMA,model)>1e-6`，并没有把 A40
作为比较基准。若恢复时 EMA 被覆盖，之后模型继续更新，EMA 自然会再次落后模型。
本机标量反例：从错误覆盖后的 model=EMA=3 开始，每步 model+=0.01，EMA decay=0.999，
20 步后相对滞后 **0.0618479**，仍通过当前阈值。日志字符串也不是恢复值的数值证据。

当前已核对的旧恢复目录 `stage1_speedtest/verify/resume_equiv/` 中 B2.log 早于本轮修复，
且无 B2.exit；本轮未找到新版恢复对拍成功报告。不能沿用旧 V2 PASS 关闭 W1。
要求：构造 model≠EMA 的 checkpoint，在恢复后首个更新前逐项比较；随后固定 batch/RNG
比较一步及多步 model/EMA/optimizer/scheduler，并让“故意重新加入覆盖调用”的错误版本
必然失败。完整数据采样恢复的限制另行披露。

### P2 / W2：重复 target 帧和缺失 scene 身份仍可通过

`evaluate_stage1.py:402` 先转 set，重复帧消失；`:192` 的 `if sname and ...` 接受缺失
或空 scene_name。本机复用测试的四场景合成树，对假推理分别注入：

1. 每个 metrics 的 `per_view` 追加第一帧的副本；
2. 删除 `summary.scene_name`。

两例实际均 **rc=0、status=succeeded、mean={psnr:20,lpips:0.2,ssim:0.8}**。
这是判定器漏洞实证，不是声称服务器真实结果已含重复帧。要求先检长度/唯一性再比较
target 身份，summary.scene_name 必须存在且匹配；加入这两项负例，并核对 summary
是否与合法逐帧指标的官方聚合方式一致。

评测报告还只记录大小+首尾16MiB的局部 checkpoint hash（字段名已说明局部），不能写成
完整权重 SHA256；中间权重变化可不被发现。W2 要求的有效配置/执行版本身份也未齐备。
建议保存时计算全文件 hash 并写 ready manifest，评测引用同一身份，避免每次重复扫描大文件。

### W0 / W4～W6：保留局部通过，补齐可重复执行的证据

- **部署**：`stage1ab_setup.py` / `stage1c_setup.py` 尚未接入独立 EMA/stop-cap 补丁，
  按现有 setup 从干净上游部署不能自动得到本次已验证状态。纳入统一部署与检查入口，
  做干净副本重建；更新 `preflight/code_freeze_manifest.json`（仍为旧版本快照）。
  `fix_ema_resume.py` 的 `ast_check()` 未被 main 调用且缺 `import re`，文档不能称该
  入口已执行 AST 语义校验。补齐调用/依赖，并验证错误分支也能检出。
- **完整评测**：26 号不传 `--strict`，31/32 仍 EVAL_OK/ALL_EVAL_DONE；当前可作为已披露
  的诊断结果，正式验收必须补齐32场景并严格检查，或先另行确定明确版本化的协议。
  官方权重是基线，不是自训 step0；a/b 原生 GT 评测、自训 step0 与周期链尚未完成。
- **退出和串联**：24 号虽保存 steps，但汇总只判 rc 和任一最新 checkpoint 可读，
  没有把期望终步及本轮 checkpoint 身份作为断言。需拒绝错误终步/陈旧 checkpoint。
  它还沿用旧 a180→b、旧 b3→c，且改短 train_steps；下轮改为独立 stop_steps、保留
  正式 LR horizon，用本轮 a→b→c，并补 2Xplat/8卡自然退出、输入 checkpoint hash。
- **周期保存与评测**：a/b每5K、c每1K的原子完成标识、队列、失败重试/报告、可读性与
  新进程恢复演练仍未完成。不能从数据转换脚本的 tmp+replace 推断训练保存已原子化。
  约142h仍是短程步速外推，保存/评测/恢复开销和长期负载未实测，不能当确定工期。

下一次交付先关 W1/W2 判定漏洞与 W0 可重复部署，再以固定正式配置完成 W4/W5/W6。
不需要重复推翻已验证的渲染环境或重建全部训练代码；每项交付以数值/文件身份/真实退出码
为证据，避免再把“添加了检查”写成“该行为已被证明”。

---

## 2026-12-02 脚本与执行再审：恢复及评测验收重新打开

审查本机基线 `c80c551`，包含未跟踪的 `canada_h100/24_stage1_8card_smoke_job.bash`；
只读 SSH 检查服务器源码、作业日志、配置及报告。**已有实质进展，但“5 项全部修复并验收”
结论过强，暂不放行正式长训。** 本轮不修改训练/评测实现、不安装环境、不提交或停止作业。

### 已确认的执行进展与当前状态

- 服务器 MVP、2Xplat 训练清单均为 **10347**，已不再是 2915；缺少官方 10350 中的
  3 个场景仍属数据偏差，原因见已有转换记录，不能把“清点完成”等同完整官方数据已对齐。
- 8 卡作业 `201393235` 三段日志到 step200、文件存在：1-a 4978056414 字节、
  1-b 4975894326 字节、1-c 23463439242 字节。1-c 日志确有有限 loss 和保存记录。
  这证明有训练与产物，不证明下述退出/恢复/评测验收通过。
- 实际 1-b 仍接测速的 1-a step180，1-c 接早期 1-b step3；不是本次 a200→b200→c200
  的串联验收。1-c 真实 DA3、[6,12] / batch[4,2]，配置仍把 train_steps 从 5000 改为 200。
  因而 1-c cosine 被压缩，step200 的 LR 已为 0；a/b warmup=3000，全程处于 warmup。
  可作数值/显存短跑，不能称为正式 LR 轨迹或成熟权重的效果验收。
- 查询时 `squeue -a -u 00950754` 为空。最近评测 `201393242` 的官方/自训 × main/gt
  四份 report 均 `failed`、infer_rc=1、evaluated=0；want=32、usable=31（缺一份 JSON）。
  原 traceback 是 Python 包调用扩展中不存在的 `projection_ewa_3dgs_fused_fwd`。
  最新构建 `201393482` 已安装 gsplat 1.4.0，但 `SYMBOL_EXIT=1`，尚无后续成功评测证据。
- 服务器 media_code HEAD=`e2f903b`，本机为 `c80c551`；评测实际执行
  `output/eval_prototype/evaluate_stage1.py`，其归一化换行 SHA256 与本机一致：
  `6ecbd545afeec09957423a7bdd9333a3030e81c647bab339aa29131295f788ed`。
  服务器仓内对应评测脚本不存在。文件副本可核验，但不是整仓已同步的证据。

### P1：恢复后的 EMA 仍被立即覆盖，现有恢复测试没有覆盖这个时刻

本机 `stage1ab_setup.py` 与 `patches/2xplat_stage1_resume.patch` 给 auto_resume 加了 EMA
加载，但没有删除或条件化后续 `update_ema(ema, model.module, decay=0)`。
服务器实证：MVP `train_stage3.py:127`、2Xplat `src/commands/train.py:259` 仍无条件执行。
因此“Resumed EMA”日志是真的，随后恢复值被覆盖也是真的。CPU 提取真实 update_ema
函数验证：checkpoint EMA=7、model=3，恢复后的初始化调用把 EMA 变成 3。

`compare_resume_ckpts.py:36` 只把 **恢复前** A20/B20 的权重纳入判定；恢复后的 A40/B40
只 INFO 展示，不作判定。步号、LR 和恢复日志无法检出 EMA 覆盖。其第 98 行又把
ckpt40 存在视为正常退出，仍不等价于子进程返回 0。采样/RNG 未恢复也不能归入完全等价。

修复要求：首次初始化才同步 model→EMA，resume 保留已加载 EMA；在恢复后第一个更新
之前验证全部状态，再用固定后续 batch/RNG 比较一次更新及最终 EMA。修复测试后重跑，
不能只重跑当前“10/10 PASS”的判定程序。

### P1：评测可能没有分数却返回 EVAL_OK

`evaluate_stage1.py:120-145` 读取顶层 psnr/ssim/lpips，官方
`src/utils/metric_utils.py:265-279` 写入的是 `summary` 和 `per_view`。
CPU 构造官方格式 metrics、模拟成功推理，实际包装器返回 **rc=0、status=succeeded、
mean={}、per_scene={sceneA:{}}**。这是真实判定逻辑的隔离复现，不是 GPU 评测结果。

修复要求：按真实 schema 读取；每 scene/target 的三个指标齐全且有限、target frame ID
与 fixture 一致才成功。scene_name 也应从 summary 读取并与目录/清单交叉检查，
不能默默跳过缺指标再用剩余样例平均。

### P1：重复与陈旧产物可以通过身份验收

`collect_metrics` 先 `res[scene]=vals` 覆盖重复项，后面第 256-257 行再对字典 key 查重，
逻辑上不可能发现重复。输出路径只有 protocol/views/label，没有 checkpoint/protocol hash，
已有目录不拒绝、不隔离，报告也未记录有效 YAML/fixture hash 或逐帧身份。
CPU 复现：保留两个同 scene 目录，让本轮推理不写新 metrics 但返回 0，仍报告 succeeded、
duplicate_scenes=[]。这证明验收会接受陈旧/重复输出，不代表服务器已有这类假成功产物。

修复要求：先保留原始逐目录记录并验证唯一性，再汇总；每轮使用唯一输出目录，锁定
权重及协议 hash，逐 scene/frame 验证覆盖，不以旧目录内容作为本轮结果。
默认剔除坏场景且 26 号未传 --strict 会使 monitor32 变成 31，需要补数据或显式标为
不完整诊断结果，不能自动通过正式固定协议。

### P1：作业包装层掩盖失败，8 卡退出证据不足

- `26_stage1_eval_job.bash:32-39` 仅 echo 子进程退出码，末尾 `ALL_EVAL_DONE` 返回成功；
  服务器实证四次 EVAL_EXIT=2 后仍打印 ALL_EVAL_DONE。
- `27_gsplat_fork_build_job.bash:66-77` 未开 pipefail，pip|tail 的 `$?` 是 tail 状态；
  符号探针失败后又 echo，脚本最终状态也可为 0。
- `24_stage1_8card_smoke_job.bash:63-70` 看见终步日志就 TERM/KILL，并 return 0；
  实际作业三个阶段都打印“已终止”。只表明 watchdog 执行了该分支，无法证明被杀时
  子进程尚存或自然退出成功。run_mvp/run_2xp 也未向上保留失败码，check_log 仅打印计数。

修复要求：完整传播进程退出码，保存步骤和真实 wait 返回值；正常完成必须自然退出且
checkpoint 可读；超时 kill 应失败而非通过。循环执行多项可汇总失败，但整个 job 必须非零。

### P2：27 号符号探针要求的是另一版本 API，不能据此继续盲目重编

构建日志记录 fork commit `daad91d9e667cf49bab815d872aa65a5cda0a77e`、
branch `v1.4.0-working`。现安装 `_wrapper.py:784` 调用 `fully_fused_projection_fwd`，
同安装包及构建源码 `cuda/csrc/ext.cpp` 也导出该名字；27 号却检查
`projection_ewa_3dgs_fused_fwd`。因此最新 SYMBOL_EXIT=1 **不单独证明新构建损坏**。
旧评测发生在此构建之前，旧的 API 混装 traceback 也不能直接代表构建后的行为。
应核对 Python/扩展来源和同版本符号，再在 GPU 上做实际 render/backward；修正 NOTES
中“fork 一定有 projection_ewa...、PyPI 没有”的笼统版本归因。

### P2：前置失败分支本身报错

`evaluate_stage1.py:180-200` 的 fail() 使用尚未赋值的 out_base_run（赋值在第 231 行）。
缺 ema/key 不匹配/零可用场景等早期失败会抛 NameError，无法按承诺写失败报告；
checkpoint hash 又先于存在性检查，缺文件也会直接异常。CPU 用缺 ema 的小 checkpoint
确认了 NameError。应在任何检查前建立运行身份与报告目录，并测试这些负例。

### 本轮复核边界与下一步

85K 文件名已修正；预处理/梯度检查点等改动有源码与既有验收记录支持，本轮未重跑 GPU。
未重新判定所有 GPU 数学对拍。当前还没有 a/b 原生周期评测、ready manifest 队列、
完整恢复状态、独立停止上限或正式串联的验收证据，不能把“各段能跑”记成完整长训脚本完工。
优先修复上述判定漏洞和 EMA，再在配套环境完成真实评测及恢复/自然退出复验。
预算更正为约 142h 的算术是正确的，但仍是短程初始化/变更 horizon 下的步速外推，
不是含保存、周期评测、成熟高斯渲染负载的最终工期保证。

---

## 2026-12-02 上轮修复记录（验收结论由上方再审覆盖）

上轮记录认为 5 项均已通过；本轮发现 EMA 恢复与测试判定仍有缺陷，见上方再审。
下面保留原问题及修复历史，旧打勾不能作为当前长训放行依据。
本节覆盖下文旧的“只消除接口阻塞”“100% 训练语义不变”等结论。打勾项=修复已落地
并经对应验收。

### 审查范围与证据

- 本机 media_code 基线 `1b3aea0`；三份上游基线见下文。只读 SSH 核验了实际部署的
  MVP trainer/training_utils/dataset/mvp_offset、2Xplat trainer/training_utils/model/dataset，
  文件内容（归一化换行后的 SHA256）与本机审查对象一致。
- YAML 解析后逐叶比较三份官方配置：差异限于路径与 wandb 标识；但路径是否正确、
  入口是否执行了配置、运行时依赖是否等价，不能由 YAML diff 保证。
- 重新运行 `test_mvp_offset_conversion.py`、`test_stage1c_conversion.py`：均通过。
  这只覆盖头部转换、marker 分支与 offset 光线；没有覆盖完整模型输出、损失、梯度或一次参数更新。
- CPU 提取真实源码函数验证了缺失 checkpoint 的行为、初始化重置、数据预处理差异；
  提取真实循环控制结构做有限 epoch 重放，验证训练达到步数后仍进入后续 epoch。
- 没有新提交 GPU 训练。已有单卡冒烟不能替代正式初始化、原 batch 的 8 卡 DDP 验收。

### P1：1-c 实际 gsplat 缺少渲染对内参的梯度

2Xplat `README.md:42-43` 明确要求安装 QitaoZhao 的 intrinsic-gradient gsplat。
实际 1-c 使用 `/data/00950754/envs/finesplat`，其
`lib/python3.11/site-packages/gsplat/cuda/_wrapper.py` 中，
`_FullyFusedProjection.backward` 第 6 个返回值（对应输入 `Ks`）在 **1149 行为 None**；
packed 分支对应 **1785 行也为 None**。这是实际安装代码的 AST 核验，不是仅凭版本号判断。

2Xplat `src/model/gaussians.py:74-86` 使用默认 classic、`packed=False` 路径；
`src/model/model.py` 的 `_render_and_compute_loss` 把预测 target 内参传入 renderer。
因此当前渲染损失到 target 内参的直接梯度路径缺失；相机监督损失和 input 相机相关路径
仍可能给几何网络梯度，不能误写为“DA3 完全没有梯度”。loss 能出数不能识别此问题。

处理要求：给 1-c 独立锁定官方要求的依赖，保留其它 FineSplat 推理环境；增加只使用
photometric loss 的小型非对称场景梯度检查，证明 target `fx/fy/cx/cy` 梯度存在、有限，
并以有限差分核对。不能只检查 import 或函数签名。

> ✅ **修复状态（2026-12-02）**：已克隆 `twoxplat` env（不动 finesplat 推理 env），
> 按 2Xplat README 安装 QitaoZhao/gsplat intrinsic-gradient fork
> （构建需 `TORCH_CUDA_ARCH_LIST=9.0`，登录节点无 GPU 时 arch 探测为空列表会 IndexError）。
> 验收脚本 `finesplat/test_stage1c_intrinsic_grad.py`：走 2Xplat 实际渲染路径
> `GaussianRenderer.apply`（packed=False / classic），仅 photometric loss + 非对称
> 合成场景，检查 K 四分量梯度存在/有限/非零 + 中心差分核对。
> **验收通过（V1 作业）**：渲染器级 5 个随机场景 K 四分量梯度全部存在/有限/非零；
> 算子级 `fully_fused_projection` 有限差分 fx/fy/cx/cy rel_err =
> 0.0000 / 0.0003 / 0.0000 / 0.0000（≤3e-4）。

### P1：替换 MVP 入口改变了图像预处理

官方 YAML 指定 `dataset.Dataset` 且 `square_crop: true`。原 `train.py` 使用
`MVP/dataset.py:59-76`，224 高下先缩放到约 400×224，再居中裁 224×224。
当前 `train_stage3.py` 使用 `MVP/data/dataset.py:18-40,67-76`，直接 resize 到桶尺寸
224×224，未执行 square crop，且不使用配置中的 `dataset_name`。

CPU 同输入探针：480×270 图片，原始 K=(400,400,240,135)。原路径输出
K=(333.3333,331.8519,112,112)，水平保留原图约 x=105.7..373.3；动态桶路径输出
K=(186.6667,331.8519,112,112)，水平范围约 x=0.57..478.43。两者图像和视场明显不同。
2Xplat `src/utils/dataset_utils.py:18-74` 同样采用保持纵横比缩放+中心裁剪。

公开的 FineSplat 专用 MVP 实现缺失，不能据此推断作者私有代码究竟用哪一种；
但已足够否定 A1 中“只替换入口而保持语义”的结论。正式训练前需明确目标预处理，
对同 scene/frame 验证图像、K、相机归一化与采样结果，记录任何尚未能确认的差异。

> ✅ **修复状态（2026-12-02）**：选择 crop 口径（与官方 train.py 入口 dataset.py 及
> 2Xplat dataset_utils 一致），`stage1ab_setup.py` 补丁使 `data/dataset.py` 在
> `square_crop=true` 时按 resize_h/540×960 保纵横比缩放到 patch 倍数再中心裁 224²、
> 平移主点。验收：`finesplat/test_stage1ab_preprocess.py` 对同 scene/帧走根
> dataset.py 与补丁后 data/dataset.py 两条管线，3 个真实 DL3DV 场景 + 合成场景
> **图像/内参/c2w 全部逐元素零差异**。模型输入仍为 224²，注意力表与测速口径不变。

### P1：1-b 初始化、恢复和失败处理没有分开

`app_backbone_finetune.server.yaml` 固定 `resume_ckpt=1-a/120000` 且
`reset_training_state=true`（这两个值本身来自官方，适用于首次进入 1-b）。
但 `MVP/train_stage3.py:110-121` 每次启动都优先取该显式路径，因此中断后原命令重启
仍加载 1-a、清零步数/优化器，忽略已经产出的 1-b checkpoint。

更危险的是 `MVP/training_utils.py:124-134` 在必要初始化文件不存在/读取失败时
只输出 traceback 和提示，随后返回 step=0 继续训练。CPU 探针确认缺失的指定 `.pt`
不会抛出终止异常，模型保持随机初始化；加载初始权重并 reset 后步数也确实返回 (0,0)。

此外 MVP trainer:126、2Xplat trainer:258 在恢复后均用当前 model 重建 EMA，
没有恢复 checkpoint 内保存的 EMA；中断恢复不等价于连续训练。此处是上游既有问题，
仍需要长训包装层处理，不能用“沿用官方”作为可靠恢复的依据。

处理要求：显式区分首次初始化与 resume；必需文件加载失败即终止；恢复 model、EMA、
optimizer、scheduler、步数，并核对随机状态/采样进度。用短连续运行与断点恢复对照验证。

> ✅ **修复状态（2026-12-02，代码落地 + 对照验收通过）**：
> - `stage1ab_setup.py` / `2xplat_stage1_resume.patch`：`auto_resume_job` 显式文件
>   缺失/损坏 raise 终止（目录为空仍是合法 scratch）；resume 时 optimizer/scheduler/
>   步数/EMA 直接加载、失败即抛（不再静默继续）；`ema=None` 可选参数，两 trainer
>   恢复时传 `ema=ema`，EMA 不再用当前 model 重建。
> - `finesplat/stage1_resume_wrapper.sh`：按 checkpoint_dir 状态区分首次初始化
>   （原配置：1-b 走 1-a/120000 + reset_training_state=true）与断点恢复（临时 yaml
>   指回 checkpoint_dir 最新 ckpt + reset_training_state=false）；最新步数 ≥
>   train_steps 拒绝启动。
> - **验收通过（V2 作业，`stage1b_resume_equiv.sh` + `compare_resume_ckpts.py`）**：
>   A 连续 40 步 vs B1 中断 20 步 + B2 经 wrapper 恢复，ckpt_20 的 model max|diff|=
>   3.1e-6 / ema 6.0e-8 / optimizer（递归 flat 487 项）2.2e-5，全部 ≤2e-4；B2 日志含
>   optimizer/scheduler 与 EMA 恢复行，首个打印步号 21，step21 LR 与 A 一致（1e-6），
>   正常训至 step40 收尾。ckpt_40 model max|diff|=3.5e-5 属采样进度不恢复的上游
>   行为，记录为非判定项。

### P1：MVP 达到 train_steps 后不会正常结束

`MVP/train_stage3.py:132-144` 外层 `range(1000000)`、内层 DataLoader；
达到 `total_train_steps` 只 break 内层。外层仍继续 set_epoch 并开始下一轮读取。
有限控制流重放：总步数 2、外层限定 5 epoch，实际达到 step=2 后仍启动全部 5 epoch，
共消费 7 个 batch。真实实现可能一直运行到作业超时，影响串行测速和阶段衔接。

只读检查测速日志时，1-a 已保存 step180，但尚无 `TORCHRUN_EXIT`。
这与上述缺陷一致；不能继续将历史“保存后挂住”解释成普通 prefetch 清理慢。
应修复终止条件，并实际验收 torchrun 返回 0、进程退出及后续阶段启动。

> ✅ **修复状态（2026-12-02）**：`stage1ab_setup.py` 补丁给外层循环加
> `training_done` 标志，达到 train_steps 保存最终 ckpt 后同步 break 外层，正常走
> `dist.barrier()/destroy_process_group()` 退出。顺带发现的历史坑：测速/重启前必须
> 清理旧 checkpoint_dir——否则从终步 ckpt 恢复后内层首轮即 break，外层空转假死
> （表现为 worker 持续预取、主进程 futex 等待、0 iter）。18 号测速已带清理重跑，
> torchrun 正常退出与后续阶段启动由驱动日志见证。

### P2：1-c 的 85K 衔接路径实际写成了 8500

`configs/stage1/stage1.server.yaml:50` 注释为 85K，实际文件名为
`ckpt_0000000000008500.pt`。85K 的 16 位文件名应是 `ckpt_0000000000085000.pt`。
1-b 每 5000 步保存，正常不会生成 step8500 文件，按当前配置会在进入 1-c 时失败。
文件存在、metadata 步数、前段身份与头部布局都应在提交前检查。

> ✅ **已修复（2026-12-02）**：本地与服务器副本均已改为 `ckpt_0000000000085000.pt`。

### P1（复审后新发现）：2Xplat 静默丢弃官方 DA3 梯度检查点机制，1-c 官方 batch 单卡必 OOM

官方配置 `training.grad_checkpoint_every: 1` 一直都在我们的 yaml 里，但 2Xplat 实现
从未消费它：dinov2 `vision_transformer.py` 里官方机制被注释成死代码
（`# x = torch.utils.checkpoint.checkpoint(...)`），`model.py` 也没有
FineSplat `stage1.py:719/867` 的接线。后果：DA3-giant 以 **fp32、全参数可训**
（trainable 1.16B，autocast 对 DA3 显式关闭）跑官方 batch，bs=4×12v 前反峰值
**68.4GB**（探针 `finesplat/probe_da3_memory.py`，作业 201392831 实测）——
加上 EMA（全模型 deepcopy）+ grads + Adam 静态约 29GB，80GB 卡必爆；
`expandable_segments` 只省碎片（实测 reserved-unallocated 仅 0.1-4.9GB），无解。

处理：按 FineSplat 官方文件逐行补齐（`patches/2xplat_da3_grad_ckpt.patch`：
vt 部分与 FineSplat 逐字节对齐 + model.py `[stage1c]` 接线），数学无损
（梯度检查点只做反向重算，不改数值语义/超参），eval/推理路径不受影响。
该键本就在官方 yaml 中，此项是把实现补回官方语义，不是新增配方偏差。

> ✅ **修复状态（2026-12-02）**：补丁已应用服务器 2Xplat（.bak_ckpt 备份 + 语法校验），
> 重测作业 201392840/201392842（后者修掉测速 yaml 生成器 res_dict 只写一条的
> 自有工具 bug——两桶时 sampler 抽 12v 桶 KeyError:1 被重试吞掉，已修）。
> **验收通过（作业 201392842，twoxplat env + 真实 DA3 + 授权去 24v/32v）**：
> full=[4,2] 与 b6/b12 均零 OOM 跑满 120/30/30 步；显存峰值 dmon fb ≈ **42.1GiB/79.2GiB**
> （grad-ckpt=1 把 DA3 激活从 68.4G 压到可忽略）；稳态步速 **full 4.24s / b6 5.06s /
> b12 4.13s**（单卡=8卡DDP每步墙钟口径）。18 号随机 DA3 的 1-c OOM 记录作废。

### 剩余关卡（复审修复全部完成后）

- [x] 复审 5 项修复 + 验收（本文顶部，2026-12-02 全部 ✅）
- [ ] 数据关：服务器 MVP/2Xplat 实际训练清单均为 **2915** 行；官方 FineSplat 清单 **10350**。
  仍须按 scene ID 做集合对齐并扩转，不能用“都是 DL3DV”或仅计数替代。
- [ ] 权重关：官方 Stage-1 checkpoint 已在服务器
  `FineSplat/pretrained_weights/train/stage1_224res.pt`（6153204103 字节），
  待做全模型 strict 加载与前后向对拍；DA3 Giant 权重已下载
  `/data/00950754/weights/da3_giant.safetensors`（5,422,814,644 字节），
  **1-c 冒烟曾用随机初始化且官方 batch [4,2,1,1] 单卡 OOM（77.6/79.2GB）——
  真实初始化 + 授权去 24v/32v 桶后的显存/速度必须重测，随机口径不作数**。
- [ ] 8 卡短跑：保留桶官方 batch，检查各 rank 更新、有限梯度、checkpoint 保存/恢复/正常退出。
- [ ] 预算报告：按正式初始化及真实墙钟测速，分别报告发布衔接路径 210K 和 YAML 跑满 245K。
  当前测速（随机 DA3、单卡、warmup 口径）：1-a full ~1.9-2.1 s/step，
  桶 6/12/24/32 ≈ 2.05/1.90/1.86/2.32 s/step；1-b full ~1.77 s/step；1-c 全桶 OOM 待重测。
  “单卡约等于 8 卡”仅适用数据并行的每步墙钟估算，高斯投影分布/DDP/数据等待未计入。

### 重新放行所需的最小证据

1. [x] 修复梯度依赖、数据预处理、初始化/恢复、退出与衔接路径，并锁定部署源码/依赖版本。
2. [ ] 官方完整清单及 DA3 初始化就绪；完整 1-b/1-c 模型的权重 key/shape 检查、固定输入
   前向/损失/梯度对拍。私有实现缺失的部分明确列为重建，不能宣称已逐行复现。
3. [ ] 保留桶使用官方 batch 的 8 卡短跑，检查各 rank 更新、有限梯度、checkpoint 保存/恢复/
   正常退出；只按用户授权处理 24v/32v OOM。
4. [ ] 按正式初始化及真实墙钟测速，再分别报告发布衔接路径 210K 和 YAML 跑满 245K 的预算。

---

以下为 2026-12-01 适配记录，冲突处以上方复审为准。

> 配套：`STAGE1_REPRO_AUDIT.md`（阻塞审计）→ 本文（适配与对齐记录）。
> 原则：适配只消除接口阻塞，训练语义与官方逐项对齐；每项适配给出官方出处或明确标注为
> 「官方私有版必然存在、公开版缺失」的最小重建，不留暗改。

## 源码基线

| 仓库 | commit | 用途 |
|---|---|---|
| FineSplat | `886513cce8c0260ba46f01cfaa7830961fc70f9b` | 1-c 配置、stage1.py（转换/解码口径出处） |
| MVP | `a2030d43cd40d11fd3c244c272bf3300cc1ddecd` | 1-a/1-b 运行仓（入口/模型/数据/损失） |
| 2Xplat | `40e7a224271d7df4eca6c2629acb7635bcf81d9b` | 1-c 运行仓（train loop） |

## 适配清单（源码关）

### A1. 1-a/1-b 入口：train.py → train_stage3.py（阻塞#1 的消除）

- **官方事实**：FineSplat 两份 1-a/1-b yaml 注释写 `torchrun ... train.py --config`；
  但公开 MVP `train.py:75-80` 把 `batch_size_per_gpu`（列表 `[32,16,8,8]`）直接传给
  `DataLoader(batch_size=...)`，CPU 复现即 `TypeError`。同仓 `train_stage3.py` 是
  官方桶化训练入口（`data.get_train_data_loader` → `dataset.make_sampler` 动态桶）。
- **适配**：入口改为同仓 `train_stage3.py`（训练循环语义一字不改，含 EMA 0.999、
  cosine+warmup、NaN 跳步、周期 ckpt）；`stage1ab_launch.sh` 只做 cwd/env/wandb 离线。
- **采样口径核验**：`DynamicBatchedMultiFeatureRandomSampler`（batched_sampler.py:131）
  每桶等概率 `rng.integers(pool_size)`、seed=epoch+777，与 2Xplat/FineSplat 侧
  `batched_sampler.py:114` 机制一致。

### A2. 1-b 模型 model.mvp_offset.MVPModel 重建（阻塞#2 的消除）

- 官方事实：1-b yaml 指定 `model.mvp_offset.MVPModel`，公开 MVP 无此文件；
  yaml 注释 "The pretrained head is converted to the patch layout on load"。
- 重建（`finesplat/mvp_offset.py`，部署为 MVP 仓 `model/mvp_offset.py` 新增文件）：
  | 件 | 出处 |
  |---|---|
  | 头部行布局 `[depth 1 \| offset 2 \| color C \| scale 3 \| rot 4 \| opacity O]`、`gpp=4`（4×4 patch 的 2×2 子网格、stride 2px） | FineSplat `stage1.py:798-815` + `stage1.yaml:21-23` 注释 |
  | offset→光线（tanh 压 ±0.5 cell、子格中心投影、单位化、depth sigmoid×max_dist） | FineSplat `stage1.py:505-545`（`_compute_offset_rays`）、`604-656`（`gaussians_from_raw`）逐行移植 |
  | 1-a→1-b 权重转换（2×2 子块 mean-pool、xyz→depth 均值+offset 零行、SH0→SH1 零填充、`_image_offset_version` 标记） | FineSplat `stage1.py:1094-1162`（`_expand_gaussian_head`）逐行移植 |
  | 主干/stage1-3/DPT head/gsplat 渲染/损失/opacity 正则 | 全部继承公开 `model.mvp.MVPModel`，不重写 |
- **行为差异点（全部来自官方公开代码，逐项可指）**：
  1. 解码段 rearrange 用 `ph=pw=gaussian_side=2`（父类 4）；
  2. `xyz=dist*rayd+rayo` 的 dist 从「xyz 三通道均值 sigmoid」改为「depth 单通道 sigmoid」
     （FineSplat `gaussians_from_raw` 口径）；
  3. opacity bias 改 out-of-place（FineSplat 注释：split 视图上 in-place 在 requires-grad
     下会炸；行为与父类一致）。
- **验收（待执行）**：同输入下本转换与 FineSplat `Stage1Model._expand_gaussian_head`
  输出逐元素一致（CPU 单测）；1-b ckpt 能被 1-c 侧 FineSplat Stage1Model 直接加载。

### A3. model/mvp.py stage-1 注意力硬编码参数化（审计未覆盖的第 4 个接口阻塞）

- **官方事实**：公开 MVP `model/mvp.py:216-229` 对 `train_stage==1` 把 Prope 注意力
  RoPE 表硬编码为 `patches_x=30, patches_y=16, image 480×256`（对应 patch8 的
  480×256 配置）；官方 1-a/1-b 配置是 `resize 224, patch 4`，stage2 网格 28×28、
  stage3 14×14，表长不匹配，前向必挂。FineSplat `stage1.py` 的同名构造按
  `patches_x=width//(patch_size*2)` 参数化——官方私有 MVP 必然如此。
- **适配**：`stage1ab_setup.py` 精确字符串替换为参数化版本（公式与 FineSplat 一致），
  一次性备份 `model/mvp.py.bak_stage1`，幂等标记 `[stage1-repro]`，锚文本缺失即拒改。

### A4. 1-c（2Xplat 侧）——已完成（2026-12-01 冒烟通过）

公开 2Xplat `model.py` 高斯头为 16 高斯/补丁 `[368,1024]`，官方
`stage1_224res.pt` 为 `[92,1024]`（`gpp=4`）；且无 `_image_offset_version` 识别。

- **适配**：`patches/2xplat_stage1c_offset.patch`（201 行增、14 行改，仅 `src/model/model.py`）：
  ① `TwoExpertModel` 读 `config.model.gaussians_per_patch`，派生 `gaussian_side/stride`，
  注册 `_image_offset_version` buffer；② decoder 输出维按布局分支（offset = gpp×23=92）；
  ③ `AppearanceExpert._decode_gaussians` 分支：offset 布局走 depth+image_offset 解码
  （`_compute_offset_rays` 逐行移植 FineSplat stage1.py:505-544；opacity bias 用 out-of-place，
  与官方 TTO 口径一致）；④ `_expand_gaussian_head` 逐行移植（与 mvp_offset 同一逻辑），
  MVP ckpt 加载时 1-a 转换 / 1-b 直通。**公开布局路径（无 gpp 配置）逐字不变**。
- **对拍**：`test_stage1c_conversion.py`（WSL 实测通过）——两方法与 FineSplat 官方实现
  逐元素一致（rays 4 组随机相机 + 转换 3 正例 1 反例）。
- **冒烟**（1×H100，配置只改运行字段；bs [4,2,1,1]→[2,1]、裁 6v/12v 桶、DA3 权重置空）：
  3 步全链出数（l2/psnr/trans/rot/intrinsics/opacity 全 loss 项）、ckpt step 2/3 保存、
  落盘头布局 (92,1024)+marker=1；1-b 冒烟 ckpt 直通加载（无 Converted、无 missing keys）。
  ⚠️ DA3-Giant 随机初始化显存 77GB/80GB（optimizer 状态占大头），单卡 80GB 冒烟需 bs 减半；
  intrinsics_loss 1e11 为随机权重预期垃圾值。2Xplat 的 VGG19 .mat 需放
  `pretrained_weights/`（已复用 MVP 下载，md5 校验一致）。
- **遗留验收**：官方 `stage1_224res.pt` + `da3_giant.safetensors` 下载后做 strict 加载验证
  （1-b 直通已验证同一格式，属补强）。正式 1-c 训练 8 卡 bs [4,2,1,1] 显存口径待测速确认。

## 配置保真（数据关前置）

- 服务器副本 `finesplat/configs/stage1/*.server.yaml` = 官方 yaml 逐字副本，
  **仅**改环境类行：`data_path` / `checkpoint_dir` / `api_key_path` /
  `resume_ckpt`(1-b) / wandb 标识。自动 diff 校验：两份均 80/85 行，非白名单差异 0
  （校验脚本逻辑见 git 历史，白名单 = 含 `stage1-repro` 注释的行）。
- 数据契约：MVP `data/dataset.py` 逐 scene JSON 字段（`scene_name/frames[].file_path/
  fx/fy/cx/cy/h/w/w2c`）与 `23_prepare_dl3dv.py` 产物 `opencv_cameras.json` 完全同构；
  相机归一化（Gram-Schmidt + position_max 缩放，dataset.py:181-201）为 MVP 原版逻辑，
  未改动。MVP data_path 清单（逐行 json 路径）由 `stage1ab_setup.py --data-txt` 生成。
- **数据范围**：当前转换 2915/10350（28.2%），仅链路验证/测速用；正式训练前须按
  `STAGE1_REPRO_AUDIT.md` §数据 扩到官方清单（任务 #14）。

## 环境要求（服务器）

- mvp env：官方 requirements 钉 `torch==2.4.1`（与 finesplat env 的 2.8.0 不同，
  单独建 env，命名 `mvp`）；`gsplat` 需支持 `sh_degree_opacity` 的 fork
  （`model/mvp.py GaussianRenderer.render` 实参，标准 gsplat 无此参数——部署时核验
  finesplat env 的 gsplat 是否兼容，不兼容则按 16 号脚本同款 fork 处理）；
  `sh_cuda`（`pip install . --no-build-isolation`，sm_90 编译）；flash-attn-4 可选。
- wandb：`configs/api_keys.yaml` 占位 key + `WANDB_MODE=offline`（服务器无外网 key，
  这是环境处理不是语义改动）。

## 执行关核验清单（跑之前逐项打勾）

- [ ] A2 转换单测：与 FineSplat `_expand_gaussian_head` 输出逐元素一致
- [ ] mvp env 就绪：sh_cuda 可 import、`gsplat.rasterization` 接受 `sh_degree_opacity`
- [ ] 1-a 冒烟：随机权重 CPU/单卡 GPU 前向+反向+ckpt 保存+恢复（微型步数）
- [ ] 1-b 冒烟：1-a 微型 ckpt 经转换加载（打出 Converted 日志）+ 前向反向
- [ ] 注意力表长：224² 下 stage2 28×28 / stage3 14×14 无 RoPE 报错
- [ ] 桶采样：4 桶均被抽中且 bs 符合 [32,16,8,8]
- [ ] A4：官方 stage1_224res.pt strict 加载 1-c 适配模型（1-c 执行时）
