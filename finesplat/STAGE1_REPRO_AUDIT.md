# FineSplat Stage-1 重训：公开源码审计与执行边界

> 执行总入口：[STAGE1_EXECUTION_PLAN.md](STAGE1_EXECUTION_PLAN.md)。
> 本文保留 2026-12-01 的源码审计与预算依据；三段冒烟后的问题及复验状态见
> [STAGE1_ALIGNMENT.md](STAGE1_ALIGNMENT.md)，不得把历史状态当作当前放行结论。

## 目标与当前结论（2026-12-01）

用户最终明确目标：**打通几何重建 Stage-1 从零到一的完整训练链，拥有从零开始训练
的能力，为日后替换 backbone 和增训准备**。希望最好几天完成；训练后在统一评测
协议下与官方 `train/stage1_224res.pt` 对拍，验证训练代码与结果。
**Stage-2 无法落端侧，因此只使用 Stage-1**，Stage-2/e2e 不投入。

执行范围：用 DL3DV，编写并打通 1-a→1-b→1-c 三段训练脚本；数据清单、预处理、
模型结构、初始化、损失、优化器、学习率/调度、batch、步数、阶段间权重衔接与官方
逐项核对。**唯一已授权的训练配方例外：因OOM可放弃24v和/或32v桶**；记录实际保留
桶，其余配置仍与官方一致。不能以赶工为由自行缩数据、减步数、改学习率或提前换backbone。
从零训练遵循官方各段初始化，包括官方要求的预训练基础模型；不将完成的Stage-1成品
作为起点来替代三段重训，也不擅自扩展为重训DA3全部预训练过程。

顺序固定为：**数据对齐 → 编写脚本并核对官方一致性 → 冒烟/测速、估算总耗时 →
正式训练 → 对比官方效果**。几天是期望，不是当前已有依据的工期承诺。

**当前不可直接提交官方三段 YAML 开始完整重训**：公开源码有三个已实证的接口阻塞。
本轮只跑 CPU 接口探针，没有执行 GPU 前向/反向、H100 作业或收敛对拍。
历史 `17_finesplat_train.sh`/`22_train.sh` 只支持 stage2/e2e，不能当 Stage-1 入口。

## 已拉取并固定的源码

官方仓独立放在本机 `C:/code/`，不复制到 media_code，也未改官方代码。

| 仓库 | 核验 commit | 本机落点 |
|---|---|---|
| FineSplat | `886513cce8c0260ba46f01cfaa7830961fc70f9b` | `C:/code/FineSplat` |
| MVP | `a2030d43cd40d11fd3c244c272bf3300cc1ddecd` | `C:/code/MVP` |
| 2Xplat | `40e7a224271d7df4eca6c2629acb7635bcf81d9b` | `C:/code/2Xplat` |

MVP/2Xplat 远端当前仅发现 main 与 page 分支；未核验完整历史中是否有兼容版本。
MVP 的 rendering_cuda/glm 子模块尚未初始化、未编译；下面三个源码问题并非缺 CUDA
子模块导致，安装依赖本身不能消除。FineSplat 新拉取版本与此前记录的 `886513c` 一致。

## 三个阻塞及证据

| 阶段 | 核验结果 | 影响 |
|---|---|---|
| 1-a/1-b 入口 | FineSplat 指定 MVP `train.py`，但其直接将 `[32,16,8,8]` 传给 DataLoader.batch_size。用同版本 torch 在 CPU 上复现 `batch_size should be a positive integer` | 不能直接运行指定命令；MVP 的 `train_stage3.py` 有动态 sampler，但更换入口后仍须完整验证，不能直接宣布兼容 |
| 1-b 模型 | 配置指定 `model.mvp_offset.MVPModel`，公开 MVP main 中没有 `model/mvp_offset.py` | 缺少 FineSplat 专用的外观微调模型实现；不能用普通 MVPModel 替名冒充 |
| 1-c 高斯头 | 同一 Stage-1 配置下，提取并执行源码的 decoder 构造语句：2Xplat 输出权重 `[368,1024]`，FineSplat 为 `[92,1024]` | 2Xplat 用 patch_size²=16 个高斯，FineSplat 用 gaussians_per_patch=4；不能原样接 1-b 的头 |

CPU 额外探针确认：`load_state_dict(strict=False)` 对同名参数尺寸不同仍报错。
2Xplat 当前构造路径直接加载外观权重，没有 FineSplat 的 `_expand_gaussian_head` 转换。
这证明**所检查的配置与公开版本不能直接衔接**，不代表算法无法复现。

源码定位：

- [FineSplat 三段训练入口](https://github.com/hyebinny/FineSplat/blob/886513cce8c0260ba46f01cfaa7830961fc70f9b/README.md#training)。
- [MVP train.py](https://github.com/Gynjn/MVP/blob/a2030d43cd40d11fd3c244c272bf3300cc1ddecd/train.py)：batch_size 赋值/构造 DataLoader；model.class_name 动态导入。
- [2Xplat model.py](https://github.com/HwasikJeong/2Xplat/blob/40e7a224271d7df4eca6c2629acb7635bcf81d9b/src/model/model.py)：`_build_appearance_modules` 的 decoder 与权重加载。
- [FineSplat stage1.py](https://github.com/hyebinny/FineSplat/blob/886513cce8c0260ba46f01cfaa7830961fc70f9b/src/model/stage1.py)：gaussians_per_patch、decoder、`_expand_gaussian_head`。

复查命令（仅 CPU，不需要模型权重/输入图像）：

```bash
cd /mnt/c/code/media_code
~/miniconda3/envs/finesplat/bin/python finesplat/audit_stage1_sources.py \
  --finesplat ../FineSplat \
  --mvp ../MVP \
  --twoxplat ../2Xplat \
  --output ~/output/finesplat_results/stage1_source_audit.json
```

发现接口阻塞时脚本退出 2 并写 JSON；检查范围仅是源码接口和隔离的 CPU 探针。
报告含三仓 commit、配置 SHA256、具体 shape、异常、清单集合比较。
不能把该脚本零阻塞当成完整训练验收。

## 为什么只转了 2915 场景，与官方统一吗

**来源已定位到代码默认值**：`23_prepare_dl3dv.py --volumes` 默认是 `1K,4K,8K`。
这是初期只准备好这三卷时留下的转换范围，并非论文规定的场景筛选。日志后来记录
11 卷全部下载完成，但转换范围没有随下载范围扩展。默认值保留以免旧命令意外启动
大任务，已加显式范围提示及无官方过滤清单警告。

历史数字链：3037 zip − 83 上游残缺 = 2954 成功；再剔除 38 个官方 test 与
1 个 19 帧短场景，得到 2915。原日志中“全量转换完成”只对三卷子集成立。

本次直接按去重 scene_id 比较三仓公开清单：

| 清单 | 场景数 | 与 FineSplat train 交集 | 缺少 / 额外 |
|---|---:|---:|---:|
| FineSplat train_scenes.txt | 10350 | 10350 | 0 / 0 |
| 2Xplat dl3dv_train.txt | 10350 | 10350 | 0 / 0 |
| MVP dl3dv_train.txt | 9995 | 9994 | 356 / 1 |
| 我方现有转换清单（服务器日志） | 2915 | 2915 | 7435 / 0 |

2915/10350 ≈ 28.2%。**格式对拍通过 ≠ 数据范围与官方统一**。MVP 自带清单也不能
不加核对就作为 FineSplat 全链的唯一清单。README 还存在预处理差异：MVP 原版介绍
去畸变数据，FineSplat fixture 对拍是未去畸变的原始 images_8；必须核对 FineSplat
实际三段训练的数据口径，不能因 JSON 同构就宣称预处理完全等价。

可复用：原始 PNG + opencv_cameras.json。MVP/2Xplat 的 data_path 是逐行 JSON 路径，
FineSplat 的 scene_list 是逐行 scene_id，列表必须适配；相机归一化、裁剪、采样另验。
本轮 SSH 别名不可用，未复查服务器盘面；10581 zip 与2915转换的服务器状态仍引用日志。

扩数据前先只读盘点：audit 脚本可加 `--raw-root` 与 `--converted-list`，输出每卷
与官方清单交集、缺少场景、test 混入情况。**未核验存储余量前不启动全量解压**。
全量命令必须显式列 11 卷并过滤官方 train；以下命令默认只 dry-run：

```bash
cd /data/00950754/code/media_code
/data/00950754/envs/finesplat/bin/python finesplat/23_prepare_dl3dv.py \
  --src /data/sata/00950754/dl3dv/DL3DV-ALL-480P \
  --out /data/sata/00950754/dl3dv/dl3dv_480_fs \
  --volumes 1K,2K,3K,4K,5K,6K,7K,8K,9K,10K,11K \
  --scenes-file /data/00950754/repos/FineSplat/src/data/DL3DV/train_scenes.txt \
  --workers 8 --dry
```

正式转换会重写输出 train_scenes.txt，原有短场景过滤必须重新执行并留清单差异；
不能把自动转换清单直接交给训练。现有2915可用于链路验证和测速，但不据此承诺官方指标。

## 集群问题：需要改，已本机修复

`17_finesplat_job.bash` 原先把 `set` 放在 `#SBATCH` 前。Slurm 在首条非注释命令处
停止读取指令，所以分区/CPU/内存/日志参数没生效。这是脚本顺序问题，非已证实的
集群特例。见 [Slurm 官方规则](https://slurm.schedmd.com/sbatch.html#SECTION_DESCRIPTION)。

已将指令移到 shell 命令前，遵循仓规使用 pipefail 和显式失败退出；入口的分区、CPU、
内存、日志参数继续显式传递。保留 tee 日志副本；不能再从旧 -o 路径无文件推断日志被删。
`10_sa_train_job.bash` 指令在文件开头，不受本错误影响，未改 SA。
gsplat 预热增加 `_C is None` 失败检查，尚未通过 H100 重跑验证。修改仅在本机，
待用户 push → 服务器 pull 生效；本轮无服务器代码修改/任务提交。

核验期间日志新入库 `480349f`：另一次服务器排障已记录干净单进程重编 gsplat 后
Stage-2 的6v/12v两桶120步跑通，稳态约1.09s/step。应更新环境进展为“已有训练运行
证据”，但这既不是本轮脚本修复部署验证，也不是Stage-1测速。该日志的24v/32v OOM
定位在PTv3（Stage-2），不能据此判定Stage-1同视角必然OOM；最新授权为因OOM可放弃24v/32v。

## 几天内完成的预算与执行顺序

- 以公开配置的发布衔接点计：1-a 120K + 1-b 85K + 1-c 5K = **210K**。
- 全跑满 YAML 上限：120K +120K +5K = **245K**；若仍选85K进入1-c，多出来35K不在最终权重路径上。
- 论文80K、配置发布注释85K、配置上限120K不能混写；发布路径85K以配置注释为依据，历史真实run未获得。
- 墙钟分别测三个阶段，公式为 `120000*t_a + 85000*t_b + 5000*t_c + 评测/保存开销`。
  t 是固定卡数下每次参数更新秒数；含梯度累积时要计完整更新。卡数乘墙钟得到 GPU-hours，
  不能再乘卡数算墙钟。原 Stage-2 10h 预估不适用。
- 若预算为3～5天，210K路径平均更新需约1.23～2.06秒以内（尚未扣评测/保存开销）。
  这是反推的预算门槛，**不是 H100 测速结果**；允许剔24v/32v桶，保留桶batch仍须对齐官方。

按以下顺序推进，不沿用旧 Stage-2 七关：

1. **源码关（当前阻塞）**：确认兼容源码版本，或明确记录并实现本地 Stage-1 适配；
   编写可复用训练脚本，模型结构、decoder、初始化、损失、优化器、调度、batch、步数、
   权重衔接逐项对拍。排除允许裁去的24v/32v桶及机器路径差异后，确认与官方一致再开跑。
   不能仅替换类名或忽略 missing keys。
2. **数据关**：官方清单覆盖/test隔离/短场景过滤；跨仓采样与归一化校验。
3. **执行关**：1-a/1-b/1-c 各完成最小前向、反向、保存和恢复；随机微型权重只验接口。
4. **预算关**：H100 各段、各保留桶实测显存与稳态更新步速，含梯度累积/DDP；
   报210K发布路径及245K满额预算，决定“几天内”是否可达。
5. **正式训练**：完成上述核验与估时后，用已核定的DL3DV与配置运行1-a→1-b→1-c，
   保存配置、数据清单、日志、各段checkpoint及恢复信息；不以官方成品上的短续训代替。
6. **结果关**：同一留出清单、输入视角、分辨率、相机模式、EPA和Stage-1-only设置，
   官方权重与自训权重并列报 PSNR/SSIM/LPIPS、样例、失败场景；先定义容差再判一致。
   尚无官方逐步训练曲线，不能要求落入一条尚不存在的“官方2K步loss容差带”。

最终交付必须包括可复用的从零训练脚本、官方一致性检查记录、预计与实测耗时、
自训Stage-1权重及同协议效果对比。公开源码接口阻塞仍待解决，本次目标记录不代表训练已开始。
