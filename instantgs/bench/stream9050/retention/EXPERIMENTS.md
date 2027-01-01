# 快速档背景保留复核

[应用文档 §41](../../../APP_CHANGES_k9050.md#k9050-41) 给出方案取舍和开取景实测。沿用[上轮](../geometry/EXPERIMENTS.md)的 40+5 人像划分、相机配准、固定人脸框和背景矩形。输入、PLY、签名和原始日志只存本机 Stream96。

| 文件 | 用途 |
|---|---|
| [runs.csv](runs.csv) | 每次训练的首版等待、评分和三个更新点的记录。guard 为 1 表示保留评分实际执行。retainMs 是三次评分耗时总和，finalRetainMs 是最后一次，单位毫秒 |
| [views.csv](views.csv) | 逐张留出图评分。extra 为 0 表示首版，20、40、80 表示查看期间的更新 |
| [motion.csv](motion.csv) | 每次模拟拖动的交换频率、长帧数和训练提交情况 |
| [levels.csv](levels.csv) | 同一个首版继续优化后每次更新的时间、角度和分数 |

matched 是次佳颜色得分大于 0.25 的点数，seen 是至少有一次有效训练投影的点数。三次数据按时间顺序用空格分开。recovered 只用于补偿试验，表示每次更新中得到补偿的点数。

## 对照配方

| 阶段 | 记录 | 策略 |
|---|---|---|
| votes | A / B～F | A 为原版。首次 B～F 误用单数字开关，原生只认两位数，所有更新均无 retainMs。保留为原版重复，不用于声称任何策略有效 |
| votes | J / K / L | 分别只用可见次数、次佳颜色匹配、稀疏程度修正原始不透明度排序 |
| votes | M / N | 三项直接相加 / 用可见次数和颜色共同调节保护强度 |
| depth | R / S | 由多视角证据调节空间保护 / 空间保护加上较小的颜色和可见分 |
| depth | T / V | R / S 各自增加局部深度异常降权 |
| radius | W / X | 引入投影半径与同格覆盖，分别关闭 / 开启深度异常降权 |
| radius | U / Y / Z | T / X / 原版分别把第 16 帧的首批上限从 80 改为 86，仍为 240 步 |
| recovery | AA / AB / AC / AD | 在 T / X 上估算删除槽位造成的局部覆盖损失。前两组按 0.75 系数、后两组按 1.5 系数部分补偿保留点不透明度和滑动均值 |
| 正式代码 | P / Q | 原版 / 选中的 X，均开启真实取景计数和温和查看续训。按 037 新旧、004 旧新、034 新旧执行 |

A～F 的 18 次用于估计基线波动。其余每组每场景各一次。字段 firstMs 从计划末帧到模型第一次显示，包含停拍整理、剩余位姿、训练、导出和首次加载。byStop 与 beforeFinal 分别为末帧和最终位姿生效前完成的步数。

## 复算

重跑本节历史消融时，请使用 `667ba1c1` 的源文件和测试脚本。后续前后景分层调整了保留评分接口。

先按[上轮流程](../geometry/EXPERIMENTS.md)在隔离副本依次运行 instrument_replay.py、instrument_stop.py、instrument_refine.py 和 `instrument_geometry.py "$scratch" --selected-only`。确认 runtime 中的 igs_online.inl、igs_retention.inl、instantgs_mobile.cpp 和控制器来自同一版本。每个阶段使用新副本，P / Q 到此即可编译，其余阶段编译前还需运行下列命令，stage 分别取表中四个英文名称。

```bash
cd /mnt/c/code/media_code
python instantgs/bench/stream9050/instrument_retention.py "$scratch" "$stage"
```

[消融脚本](../instrument_retention.py)保留各组等价评分公式，依赖正式代码里的投影和重排。原始测试分批构建，编译优化与温度可能影响耗时。每次启动用 [collect_retention.spec](../collect_retention.py) 生成 im 参数，场景号为三位字符串。复测单项必须使用两位数，并核对每次更新都记下了 retainMs、match2 和 seen。P / Q 需要单独的真实取景授权。其余组都不打开相机。

```bash
cd /mnt/c/code/media_code
root='/mnt/d/dataset/测试数据/训练结果/端侧部署/InstantGS_复核_20270101/Stream96'
python instantgs/bench/stream9050/score_geometry.py "$root" --cached-gsplat
python instantgs/bench/stream9050/collect_retention.py "$root"
g++ -std=c++17 -Wall -Wextra -Werror -O2 -fsanitize=undefined -o /tmp/igs_retention_test instantgs/bench/stream9050/96_check_retention.cpp
/tmp/igs_retention_test
```

在 CUDA 和 gsplat 环境运行。无独立 gsplat_cuda 扩展时去掉 `--cached-gsplat`。版本 2 几何评分复用已校验哈希的 PLY 和误差图，新增 low70、mixedError、nearError。更换参考图、相机或人脸框后应在新目录重算。所有比例以百分数记录，深度来自手机模型的合成，未用真值深度。
