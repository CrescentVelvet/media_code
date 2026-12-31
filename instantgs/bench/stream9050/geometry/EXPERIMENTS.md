# 快速档背景与后半程留出测试

[应用文档 §40](../../../APP_CHANGES_k9050.md#k9050-40) 给出取景实测和采用结论。以下编号只用于定位试验。每种配置独立训练 004、034、037 各一次，同一组内的 5 张留出图没有参与训练。

| 记录 | 内容 |
|---|---|
| [runs.csv](runs.csv) | 首帧。firstMs 为计划末帧到首次显示，byStop 是末帧前完成的步数，beforeFinal 是完整位姿生效前完成的步数。stepsAtUpdates 与 injected 按更新顺序记录累计步数与替换点数 |
| [views.csv](views.csv) | 每个留出视角的全图、人脸、背景 PSNR 和几何诊断。extra=0 是首帧，其余为同一模型续训快照 |
| [levels.csv](levels.csv) | 每个快照的分数、等待、GPU 时间和相机角度变化 |
| [motion.csv](motion.csv) | 模拟转动的交换频率、长帧与续训提交数。inFlight 为转动开始时已经提交的在途步数 |

## 配方与消融

末帧固定为第 40 帧。首版 240 步，分辨率 84²、168²、336² 各占 120、72、48 步。这里的首批上限只约束在线训练能提前算到哪一步。到达时序、位姿估计和后台构建时间会影响每批实际生效步数。

| 组 | 配置 |
|---|---|
| O | 停拍才开始 240 步，关闭真实预览 |
| A / B | 原 10→24→32 与推迟至 24→32 |
| C / D / G | 24→32→36、24→36、10→24→32→36 |
| E / F | 基于 C，把补点配额系数从 44000 调至 60000 / 30000，替换上限仍为当前点数的 1/3 |
| H / I / J | 基于 C，依次为优先补覆盖不足区、优先补点并增大半径与不透明度、仅增大半径与不透明度 |
| K / L / M | G / B / A 分别启用覆盖不足区优先 |
| N / R | 首批 16 / 20 帧，先练至多 90 步，直接更新至 32、36 帧，启用覆盖不足区优先 |
| S / T | N 改为首批至多 60 / 80 步 |
| P / Q | A / T 启用真实预览、模拟两次转动和温和续训。每组人像各做一次新旧对照 |
| U | 用合入后的帧调度、原生补点和步数上限复测 T，不开启取景或续训 |

## 复核

按[隔离回放工程](../EXPERIMENTS.md)准备 40+5 的人像数据与个人签名版。沿用[上轮目录约定](../quick/EXPERIMENTS.md)，本次结果根目录为 Stream91。对主工程先运行构建以生成 runtime，再在隔离副本依次执行 instrument_replay.py、instrument_stop.py、instrument_refine.py，最后运行 `python instantgs/bench/stream9050/instrument_geometry.py "$scratch"`。U 单独从干净的副本重复上述流程，最后一步附加 `--selected-only`。此时不修改正式版的训练参数与控制器。不要在正式应用或用户图库里跑测试。

每次启动复用 collect_geometry.spec(tag, case) 对应的 im 参数，场景号按字符串读取。P、Q 会打开真实取景，须事先取得授权，其他组均可关闭相机测试。现场预览只取计数和时间，所有模型都来自隔离目录回放的人像数据。测试页的自动运行入口、模拟转动、导出数据等功能均不随正式包发布。

```bash
cd /mnt/c/code/media_code
root='/mnt/d/dataset/测试数据/训练结果/端侧部署/InstantGS_复核_20270101/Stream91'
python instantgs/bench/stream9050/score_geometry.py "$root" --cached-gsplat
python instantgs/bench/stream9050/collect_geometry.py "$root"
```

在带 CUDA 和 gsplat 的环境执行，未预装独立 gsplat_cuda 扩展时去掉 `--cached-gsplat`。更改评测输入、配准或人脸框后应在新目录重算，避免复用旧评分。只将数值和内容摘要入库。

背景框见 [background_boxes.json](../background_boxes.json)，每帧取多个左闭右开矩形的并集，和人脸框无交集。lowAlpha 表示背景内累计不透明度不足 0.9 的像素百分比。其余背景像素用深度一阶、二阶矩求标准差与均值之比，spread 是比值大于 0.2 的比例，medianCV 是比值中位数。late 开头的字段只统计按源帧号排序的最后两张留出图。所有均值先按帧、再按场景等权。每档独立运行，只有同一模型的续训前后严格配对。
