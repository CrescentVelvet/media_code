# 快速档前后景分层复核

[应用文档 §42](../../../APP_CHANGES_k9050.md#k9050-42) 汇总是否采用与真机结果。沿用[上轮](../retention/EXPERIMENTS.md)的 004、034、037 三组测试。每组 40 张参与训练，另 5 张用于评分。手机负责 Vulkan 训练和查看，PC 用 gsplat 对导出的 PLY 渲染留出图。选择方案时用过这 15 张图，结果只能代表这批开发样例。

## 怎么读结果

| 文件 | 口径 |
|---|---|
| [runs.csv](runs.csv) | 每次训练的首版等待、姿态更新、全图、人脸、背景和固定远景评分 |
| [views.csv](views.csv) | 逐张留出图，extra 为查看时累计追加的步数，0 表示首版 |
| [motion.csv](motion.csv) | 拖动期间的交换帧率、长帧和训练提交情况 |
| [levels.csv](levels.csv) | 同一个首版继续优化，追加 20、40、80 步时分别记录一个版本 |

- firstMs 从素材计划末帧到模型首次显示，包含停拍整理、最终位姿、剩余训练、写盘和加载。beforeFinal 为最终位姿生效前完成的步数。rebaseMs 是三次在线位姿切换时主训练线程的累计耗时，含替换、评分和数据搬运。lastRebaseMs 是最后一次，retainMs 和 finalRetainMs 只算其中的保留评分。它们不能和 firstMs 直接相加。
- frontObs、backObs、hiddenObs 分别统计分层后前景、可见后景、估计被遮挡后景的投影次数。三个数按第 32、36、40 帧的更新顺序排列。同一高斯投到不同相机可多次计入。未分层的投影不计在内。
- [原诊断](../score_geometry.py)的 spread 分母为各自模型不透明度 ≥ 0.9 的背景像素。为了区分远景混杂减少和远景消失，[新诊断](../score_layers.py)固定上轮 Stream96 的 X 模型作为参照。每张留出图取背景框内参照不透明度 ≥ 0.9 且深度不小于其中位数的像素。不同方法共享一份掩码，记录参照 PLY 和掩码的 SHA256。掩码只用于评分。
- 在这批固定像素上，farLow 为不透明度低于 0.9 的占比。其余像素中，深度变异系数超过 0.2 的计入 farMixed，未超过的计入 farClear。三项分母相同且相加为 100%。farPSNR 覆盖全部固定像素。farError 统计混杂或低覆盖并且 RGB 均方根误差大于 0.08 的比例。每张图独立计算，再等权平均。深度由合成贡献的一、二阶矩计算，参照深度也来自模型，不能验证真实距离。

## 实验开关

`_LAYER01` 至 `_LAYER17` 仅用于消融。本轮代码按 `_LAYERS` 选择同一条评分路径。保留评分关闭分层时 layerMode 为 0，选中方案为 17。pbank 只记录是否开启并行搬运。下表区分试验与正式复测。

| 组别 | 策略 |
|---|---|
| A | 上轮已启用的投影大小、总覆盖和近景颜色失配排序 |
| B | 前后层分别计覆盖，独立计算偏近程度 |
| C | B 加遮挡判定，后层被挡时不从该视角取得覆盖或颜色票 |
| D | C 再对反复被挡或颜色不符的后层减分，最多 0.08，次佳颜色匹配越强，扣分越少 |
| E / F | 分别在 D / C 上为可见多次、有颜色支持而投影贡献小的点最多加 0.10 |
| G / H / I | C 的立体匹配代价额外加 λ × max(0, 0.25 − 归一化逆深度)，λ 取 0.6、1.8、4。首批和增量补点同时生效 |
| L | 软分层。原整格覆盖权重占 65%，分层占 35%，遮挡时仍屏蔽颜色投票，异常惩罚取整格和分层中较小者 |
| J / K | L 加 λ=0.6 的远点惩罚，K 再加 F 的细节分 |
| M / N / O | λ=1.8，分别配 A、L、L 加细节分。M 计算了额外分层统计但未用于排序 |
| R / S | 新编译包复跑 L，分别关闭、开启每 1024 行一组的并行搬运 |
| T / U / V | S 保持原匹配代价，验证颜色后再软约束极远种子的深度。起点至少为本帧稀疏地标深度中位数的 4、8、16 倍 |
| W / X | S 对可信、有两台额外相机支持的近景种子按边缘强度提高优先级，权重 0.12、0.30 |
| Y | 前层有可靠遮挡才单独保护，后层按自身颜色一致程度获得额外覆盖分。被挡时忽略颜色票，仍保留整格覆盖 |
| Z / AA | Y 中后层有颜色证据、前层无可靠遮挡且自身颜色不符时，额外降低近处点的保留分，最多 0.14 / 0.32 |
| AB / AC | Y / Z 加 U 的极远点软约束 |
| AF / AG | AA 加 U 的软约束 / AC 加 W 的近景细节优先级 |
| AD / AE | 相同的最终原生实现，分别回放上轮旧策略和本轮候选。后者采用 AA 的评分，关闭并行搬运。两组均不开真实预览 |
| P / Q | 分别使用 AD / AE 配方，加真实取景计数、两段转动和温和续训 |

T、U、V、AB 和 AC 在每张种子来源图中计算阈值 h，取表中倍数乘以可见稀疏地标深度中位数，与半焦距乘以第二近邻基线长度的较大者。对 z > h 的点，用 h × (2 − h/z) 代替深度，沿同一条射线放置并同比例缩放半径。替换在颜色验证之后，排序和训练之前。原始方向和投影半径保持不变，其他视角仍可能发生位移。估算视差只用一个基线，不等于真实三角化误差。

## 复算

先按[隔离流程](../geometry/EXPERIMENTS.md)生成回放工程。A～O、R～AC、AF 和 AG 使用 `667ba1c1` 源码，依次运行 instrument_replay.py、instrument_stop.py、instrument_refine.py 和 `instrument_geometry.py "$scratch" --selected-only`。确认 StudioStore 已改为 studio_stream60。仅在该独立副本的 `entry/src/main/cpp/runtime` 目录执行下列命令，四份补丁逐次叠加，分别构建。已逐阶段校验可恢复试验源码，最后一组和实际构建副本四个原生文件一致。

```bash
bench=/mnt/c/code/media_code/instantgs/bench/stream9050
cd "$scratch/entry/src/main/cpp/runtime"
git apply --no-index "$bench/layers/01_layers.patch"  # A～F
git apply --no-index "$bench/layers/02_cost.patch"    # G～O
git apply --no-index "$bench/layers/03_parallel.patch" # R～X
git apply --no-index "$bench/layers/04_support.patch"  # Y～AC、AF、AG
```

AD、AE、P、Q 使用本轮最终源码生成隔离工程，不加以上补丁。仅 P 和 Q 涉及真实取景，每个场景各一次，重跑需另行授权。预览只记计数与时间，测试程序核对相机未录制、未入队且未保存现场画面。用 [collect_layers.spec](../collect_layers.py) 生成 im 参数，场景号为三位字符串。实际手机顺序如下。

| 阶段 | 004 | 034 | 037 |
|---|---|---|---|
| 第一批 | D C F A B E | A B C D E F | F E D C B A |
| 第二批 | H J M I G O L N K | M G H I L J N K O | O K N J L I H G M |
| 第三批 | U W R S V X T | R S T U V W X | S R X W V U T |
| 第四批 | AA AC Y Z AB | Y Z AA AB AC | AC AB AA Z Y |
| 组合 | AF AG | AF AG | AG AF |
| 复测 | AE AD | AD AE | AE AD |
| 开取景 | Q P | P Q | P Q |

前四批与组合各按 034、037、004 执行。复测按 034、037、004 执行。取景对照按 037、004、034 执行。训练顺序和设备温度会影响到达时已完成的步数，单次差异不能直接解释为稳定加速。

```bash
cd /mnt/c/code/media_code
bench=instantgs/bench/stream9050
root='/mnt/d/dataset/测试数据/训练结果/端侧部署/InstantGS_复核_20270101'
python "$bench/score_geometry.py" "$root/Stream102" --cached-gsplat
python "$bench/score_layers.py" "$root/Stream102" "$root/Stream96" --cached-gsplat
python "$bench/collect_layers.py" "$root/Stream102"
python "$bench/102_check_banks.py"
g++ -std=c++17 -Wall -Wextra -Werror -O2 -fsanitize=undefined -o /tmp/igs_retention_test "$bench/96_check_retention.cpp"
/tmp/igs_retention_test
```

渲染采用 CUDA 和 gsplat 环境。无独立 gsplat_cuda 扩展时去掉 `--cached-gsplat`。未改变原始背景框、五张留出图与注册参数。三组旧 X 模型重算 geometry.json 与既有结果逐字节相同。更换参考图时使用新目录。
