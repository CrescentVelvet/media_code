# InstantGS 手机端改动记录（Kirin 9050）

> **2027-01-01 最新实测见 §35 和 [高清训练与末段画质](bench/stream9050/hd600/EXPERIMENTS.md)**。边拍边算 600 步保留原始光栅阈值。三组手机无取景回放各两轮，平均等待 8.719 → 8.460 秒，037 后段人脸提升 0.307 dB。真实取景测试用的是已弃用的提速候选，装机配方仍需验证取景长帧。

> **2026-12-31 上轮实测见 §34 和 [停拍并行实验](bench/stream9050/stop/EXPERIMENTS.md)**。边拍边算 600 步，三组回放叠加取景的平均等待从 9.386 降至 8.817 秒，预览 29.78 FPS，全图 / 人脸 PSNR 下降 0.091 / 0.173 dB。最终配方增加并行清理，无取景两轮平均 8.708 秒。仍未稳定达到 8 秒。

> **2026-12-31 早期实测见 §33 和 [600 步视角分配](bench/stream9050/visits/EXPERIMENTS.md)**。边拍边算试验在 84²、168² 动态分配 25% 的视角位置。取景对照中，后段全图 / 人脸 PSNR +0.297 / +0.365 dB，等待平均 9.283 秒，最慢 10.018 秒。普通均衡仍为 900 步。

> **2026-12-31 早期实测见 §32 和 [边拍边算与位姿修正](bench/stream9050/EXPERIMENTS.md)**。拍摄页新增「边拍边算 · 均衡试验」，默认关闭。三组真机素材回放叠加真实取景，600 步拍后平均等待 9.250 秒，比同预算拍后训练节省 4.768 秒，全图 / 人脸下降 0.710 / 0.328 dB。尚未验证现场录制全链路，普通均衡保持 900 步。

> **2026-12-31 上轮实测见 §31 和 [2° 选帧、减步与 Depth Pro 2 初始化](bench/depth9050/EXPERIMENTS.md)**。均衡新增「按视角减步 · 试验」，保留 40 帧训练，三组人像平均 15.75 秒，默认 900 步 18.87 秒。PC 混合初始化的 500 步人脸仍低 0.36 dB，未加入正式档位。

> **2026-12-31 上轮实测见 §30 和 [归约、Adam、SH、480² 与初始化方案](bench/adam9050/EXPERIMENTS.md)**。均衡两档启用 GPU-45 + GPU-47，320 / 900 步平均首帧 7.786 / 18.795 秒。快速、均衡都保留 SH3。精细档可选 480² 和 19.2 万点，配合人像优化约 69 秒。

> **2026-12-31 上轮实测见 §29 和 [三阶段算子累计与精细档 432²](bench/raster9050/EXPERIMENTS.md)**。均衡两档启用 GPU-41、GPU-42，配对均值 7.920 / 19.290 秒。精细档可打开「高清训练 · 432²」，拍人像建议同时开启人像优化，三组平均 58.943 秒。

> **2026-12-31 上轮实测见 §28 和 [84² 反向回放与训练对照](bench/low84/EXPERIMENTS.md)**。均衡两档启用 GPU-38。320 / 900 步三场景各三轮平均首帧为 8.139 / 19.898 秒，人脸 PSNR 变化为 −0.013 / −0.014 dB。

> **2026-12-31 上轮实测见 §27 和 [168² 反向回放与训练对照](bench/mid168/EXPERIMENTS.md)**。均衡档在 168² 启用 GPU-34。320 / 900 步同包重复测试平均首帧 8.377 / 20.461 秒，最终配置单轮复测 8.350 / 20.476 秒。

> **2026-12-31 上轮实测见 §26 和 [336² 反向算子回放与优化](bench/replay9050/EXPERIMENTS.md)**。均衡档已启用 GPU-30。固定输入双视角反向耗时降低 26.04%，320 / 900 步三组平均首帧 8.706 / 21.338 秒。

> **2026-12-31 上轮实测见 §25 和 [反向光栅实验](bench/backward9050/EXPERIMENTS.md)**。均衡速度优先 / 默认档首帧为 9.076 / 22.311 秒。新增诊断和可选内核，保留双像素四槽。新增候选在三组人像上未带来稳定提速。

> **2026-12-31 上一轮结果见 §24 和 [336² 高清阶段实测](bench/hdstage/EXPERIMENTS.md)**。均衡 320 / 900 步的高清阶段耗时分别下降 6.56% / 5.83%，三组新拍流程回放点击至首帧平均 9.06 / 22.29 秒。启用分组排序和 SH3 更新，保留原双像素反向。

> 前一轮见 §23 和 [均衡档并行优化与三档时间提示](bench/balanced9050/EXPERIMENTS.md)。均衡默认 900 步约 23 秒。开启速度优先后 320 步，新拍回放点击至首帧平均 9.36 秒，已有视频 9.72 秒。三张选档卡片已显示预计首帧时间，随开关更新。

> 前一轮见 §22 和 [人脸、漂浮点与 PC 基准](bench/face9050/EXPERIMENTS.md)。三组人像在速度优先下快速平均 6.36 秒、均衡 10.01 秒。精细开启人像优化后平均 53.76 秒，留出全图 / 人脸为 24.57 / 24.69 dB。三个新开关均默认关闭。

> 前一轮见 §21 和 [自适应精细档与人像实验](bench/adaptive/EXPERIMENTS.md)。精细改为 1600 步、上限 16 万点，支持自适应开关。三组人像相对原精细的留出 PSNR 平均提高 0.223 dB，重建至首帧平均 51.18 秒。

> 前一轮见 §20 和 [336² 阶段与训练步数实验](bench/hi336/EXPERIMENTS.md)。个人签名正式包均衡 900 步 22.663 / 22.722 s，精细 1000 步首次 26.001 s、再次 24.891 s。

> 上一轮 [GPU-01 至 GPU-05 实验记录](bench/gpu9050/EXPERIMENTS.md)见 §19。快速档沿用 §18 的 IM-01 + IM-02 配方。

> 2026-12-30 换签与 [IM-01 至 IM-04 实验记录](bench/im9050/EXPERIMENTS.md)见 §18。快速首次 9.671 s、再次 9.594 s，优化前精细 27.818 s。

> **当前开发基线为 [InstantGS Studio](InstantGS-Studio/README.md)**。仓内完整工程见 §17 和 [逐项提交索引](InstantGS-Studio/MIGRATION.md)。旧版 Lite 与 SH1 代码保留用于回归。

> 2026-12-30 更正见 §16 和 [InstantGS Studio 实测与实现](bench/k9050_1230/STUDIO.md)。手机实际入口点击到首帧，快速 9.57 / 9.64 s，精细 28.44 / 28.32 s。§15 的 165 s 来自另一个全程 336² 的严格训练基准，不代表精细档。

> 2026-12-29。设备：Kirin 9050（Maleoon 955，HMS 包名 `com.loopgs.b005bench`，序列号 `9BH0226B24000407`）。本文件记录 InstantGS Lite 复用现有 HarmonyOS 应用后的端侧实现、排障和验证。FineSplat B005 的记录仍在 [finesplat/APP_CHANGES_k9050.md](../finesplat/APP_CHANGES_k9050.md)。

> 2026-12-29 后续更新：§2–§8 记录最初的 Lite 基线。当前默认已切到质量优先档，配置为 336²、SH1、每步 2 视角、3×3 DSSIM、周期密度控制、1000 步 pair，实现与实测见 §9，位姿与硬件分工说明见 §10。

## 1. 本轮目标

1. 把 InstantGS 单场景优化接进现有手机应用，作为独立实验入口，保留 B005 原链路。
2. 解决查看模型时出现大量散点、画面不清晰的问题。
3. 给查看器增加拍摄视角范围约束，避免转到没有拍到的区域。
4. 在 30 视图输入下验证重建耗时和查看流畅度，确保端侧优化方向正确。

## 2. 旧 Lite 基线：散点原因判断

散点由两部分叠加造成，不能只归因于渲染或只归因于点数。

| 来源 | 现象 | 证据 |
|---|---|---|
| 查看器拖动时缩小高斯 | 稀疏模型在拖动时空洞和边缘闪烁被放大 | 旧逻辑在拖动时把高斯半径乘 `0.7`，覆盖面积只剩 49%，且 InstantGS 是统一尺度、SH0 的稀疏模型，缺少更高阶颜色和密集覆盖。拖动时还叠加了降分辨率。 |
| 重建点数偏少 | 恢复稳定覆盖后，边缘仍有零碎散点 | 旧版 30 视图只有 **47,909** 个高斯，B005 通常是百万级。旧 PLY 在相同查看器、相同视角下罐体边缘和桌面仍有明显黑色/白色碎点。 |

### 2.1 查看器修复

修改 `entry/src/main/cpp/gs_renderer.cpp`：

- 从同目录 `meta.json` 识别 `preset="instantgs_lite_cpu"`，缓存命中 `.lgsc` 时也读取该预设。
- InstantGS 场景在拖动和惯性运动期间不再执行 `σ×0.7` 和降分辨率，改为稳定放大 `σ×1.10`，避免小点数模型的覆盖面积突然缩小。
- 保留 SH0、统一尺度的原始几何，只在查看器覆盖上做保守补偿。

### 2.2 重建核心修复

修改 `instantgs/app_src/instantgs_mobile.cpp`，并同步到手机工程：

- `Seed` 的深度假设除左右两个匹配视角外，再扫描其他视角，要求至少两个额外视角颜色一致才保留该高斯，过滤由遮挡边界或错误匹配产生的漂浮点。代价高的候选要求更严格的支持数。
- 初始锚点数由 6 增到 8，提高有效覆盖，抵消过滤后的空洞。
- 初始高斯参数从 `sigma=1.85, alpha=0.38/0.18` 调整为 `sigma=1.75, alpha=0.36/0.16`，降低单点覆盖和过绘。
- 前端输出 `cameras.json` 时按源帧序号 `kfSrcIdx` 稳定排序，便于场景复现和诊断。该排序不再用于轨迹锁死。

## 3. 视角约束：角范围约束

用户提供的历史思路是：所有拍摄相机用最小二乘法求汇聚中心，再计算每个相机的偏转角和俯仰角范围，向内裁剪一定比例作为观看约束。这一轮先误做成“沿拍摄轨迹插值”，随后按澄清修正为角范围约束。

### 3.1 采用的实现

实际使用 `entry/src/main/cpp/gs_view_constraint.h` 中已有的角包络逻辑，并只对 InstantGS 强制启用：

1. 对全部相机光轴做 6 轮 Huber 加权最小二乘求交，得到抗异常值的汇聚中心。异常检查失败时退回场景前向中值深度点。
2. 采样每个相机的光轴方向以及相机指向汇聚中心的方向。
3. 以平均观察方向建立局部正交坐标，把方向投影成切线平面的偏转角/俯仰角坐标，构造凸包作为角度范围。
4. 隐去角度范围边缘：U 方向向内裁剪到 `0.88`，V 方向向内裁剪到 `0.80`。这对应偏转/俯仰约 12% / 20% 的内缩。
5. 宽弧或 360° 场景自动切换到 `ArcWide` 或 `Orbit360`，使用方位角半幅 `0.88` 和俯仰角 `0.82` 的内缩。
6. 观看时允许在角度包络内自由转向。拖动改变 yaw/pitch，超出包络才夹紧。InstantGS 强制保持该约束，即使查看器设置里传入自由模式。双指缩放只改变观察距离并受允许距离范围夹紧，双指平移被关闭。

### 3.2 为什么用凸包而不是独立矩形

单看 yaw 最小/最大值和 pitch 最小/最大值会得到一个矩形，矩形四角可能没有被任何实拍视角覆盖。凸包同样表达 yaw/pitch 角度范围，但会裁掉角落，减少“在范围里但没拍到”的情况。如果后续产品明确要严格矩形约束，只需改 `BuildViewEnvelope` 的 Regime 1 为坐标轴 AABB 夹紧。

### 3.3 额外修正

- `gs_view_constraint.h` 计算参考视场角时优先使用 `CameraPose.width/height`，InstantGS 的 336² 相机不再按旧代码的 504 或 1008 估算，避免回退路径视场角偏大。
- `gs_renderer.cpp` 的相机信息输出增加 `instantLite`、`viewRangeForced`、`viewPivot`。旧结果页的“内插约束/自由视角”“旋转模式”对 InstantGS 隐藏，改为提示“可在已拍角度内自由转向”。

## 4. 旧 Lite 基线实测结果

### 4.1 重建耗时与点数

同一台手机，Kirin 9050，InstantGS Lite CPU 核心，336²，SH0，4 个 epoch。时间只覆盖核心优化和写 PLY，回放墙钟包含一次 AR-SfM 前端。

| 采集 | 视角数 | 输出高斯 | 优化链 ms | 总耗时 ms | 回放墙钟 ms |
|---|---:|---:|---:|---:|---:|
| `onestop_1798423478795` 旧版 | 30 | 47,909 | 5,181 | 5,268 | — |
| `onestop_1798423478795` 新版 | 30 | **62,392** | 5,555 | 5,660 | 6,054 |
| `onestop_1798429267173` 新版 | 30 | 59,301 | 5,116 | 5,199 | 5,562 |
| `onestop_1798514800249` 新版 | 20 | 63,160 | 2,812 | 2,885 | 3,106 |

- 30 视图有效点数从 47,909 增到 62,392，增加约 30.2%。
- 同采集的最新训练 full-MSE 从第 1 轮的 0.00461 降到第 4 轮 0.00251。这是训练视图上的诊断值，不能替代留出帧 PSNR。
- 以上是 336² SH0 轻量模型，输出仍比 B005 稀疏和模糊。当前证据说明散点和空洞明显收敛，不能据此宣称画质达到 B005。

### 4.2 查看器流畅度

- 62,392 点，1320×2545 屏幕，内部渲染上限 1008。
- 120 帧模拟拖动重复测试：**108–115 FPS**，每帧间隔 P95 为 12–13 ms，渲染 P95 为 11.1–12.5 ms，glError=0。
- 冷启动短暂前 10 帧会低一些，约 71 FPS，连续拖动后回到 100 FPS 以上。
- 同视角对比旧 PLY 47,909 和新 PLY 62,392：旧图在罐体左边、桌面左下角和线缆附近有明显碎点，新图同位置更连续，边缘空洞减少。

### 4.3 视角约束验证

测试场景 30 视图，汇聚点约 `[0.3423, -0.1657, -0.0710]`，包络模式 `hull_2d`，裁剪后跨度 **yaw 20.50° / pitch 10.23°**。

| 操作 | yaw | pitch | camClamped | 说明 |
|---|---:|---:|---|---|
| 初始视角 | 87.43° | -38.72° | false | 位于包络内 |
| 小幅拖动 | 84.53° | -39.82° | false | 可在角度窗口内自由转动 |
| 向一侧大幅拖动 | 87.05° | -35.80° | true | 到达包络边界 |
| 向另一侧大幅拖动 | 81.45° | -43.71° | true | 到达包络边界 |
| 向上大幅拖动 | 72.68° | -45.03° | true | 到达包络边界 |

大幅拖动均被夹紧，无法转到没有拍摄的背面或侧后方。

## 5. 修改文件

手机工程 `C:\code\LoopGS-BA-ondevice-harmonyos`：

- `entry/src/main/cpp/gs_renderer.cpp`
- `entry/src/main/cpp/gs_view_constraint.h`
- `entry/src/main/cpp/gs_frontend.cpp`
- `entry/src/main/cpp/instantgs_mobile.cpp`
- `entry/src/main/cpp/instantgs_mobile.h`
- `entry/src/main/ets/components/OneStopTab.ets`
- `entry/src/main/ets/pages/Index.ets`
- `entry/src/main/ets/entryability/EntryAbility.ets`

本仓：

- `instantgs/app_src/instantgs_mobile.cpp`
- `instantgs/app_src/instantgs_mobile.h`
- `instantgs/app_src/harmony_entry.patch`
- `instantgs/18_replay_mobile.ps1`
- `instantgs/18b_convert_mobile_input.py`
- `instantgs/18c_eval_mobile_input.py`

## 6. 复现命令

### 6.1 构建与安装

```powershell
$dev='D:\Program Files\Huawei\DevEco Studio'
$env:DEVECO_SDK_HOME="$dev\sdk"
$env:JAVA_HOME="$dev\jbr"
$env:Path="$dev\jbr\bin;$dev\tools\node;$env:Path"
Set-Location C:\code\LoopGS-BA-ondevice-harmonyos
& "$dev\tools\node\node.exe" "$dev\tools\hvigor\bin\hvigorw.js" assembleHap --mode module -p product=default --no-daemon
& "$dev\sdk\default\openharmony\toolchains\hdc.exe" -t 9BH0226B24000407 install -r entry\build\default\outputs\default\entry-default-signed.hap
```

### 6.2 重建回放

```powershell
& C:\code\media_code\instantgs\18_replay_mobile.ps1 `
  -Capture onestop_1798423478795 `
  -OutDir "$env:TEMP\opencode\igs9050\replay" `
  -Serial 9BH0226B24000407 `
  -TimeoutSec 300 `
  -Pairs 1000
```

不传 `-Pairs` 时默认 1000；测快速档可改 `-Pairs 250` 或 `500`。`-DumpInput` 会额外导出手机端实际送入优化的输入。

### 6.3 查看器角范围验证入口

当前验证入口已改为角范围测试，日志前缀为 `[IGS_RANGE_*]`：

```powershell
$dev='D:\Program Files\Huawei\DevEco Studio'
$hdc="$dev\sdk\default\openharmony\toolchains\hdc.exe"
$scene='/data/storage/el2/base/haps/entry/files/scenes/igs_1798516400876'
& $hdc -t 9BH0226B24000407 shell "aa force-stop com.loopgs.b005bench"
& $hdc -t 9BH0226B24000407 shell "aa start -a EntryAbility -b com.loopgs.b005bench --ps autoModel BATCH2_VIEWER_SNAP --ps inputs $scene --pi cam_preset 0 --ps test_touch true --pi times 120 --pi pause_snap_ms 8000"
```

查看 `[IGS_RANGE_HOME]` 里的 `spanYawDeg`、`spanPitchDeg`、`viewPivot`、`camClamped` 即可判断约束是否生效。

## 7. 已知限制与下一步

- 10 秒目标只在暖回放、前端和优化同机缓存命中条件下达到 3.1–6.1 s 级别。冷启动应用解包、冷采集到首帧可交互尚未作为同一口径测量。
- 本轮只有 3 段采集的统计，且未做留出帧 PSNR。多视角一致性过滤对极稀疏或低纹理场景可能删点过多，需要更多样本验证，参数集中在 `instantgs_mobile.cpp` 的 `Seed`。
- 336²、SH0、4 epoch 是当前速度优先配置，足以验证链路和视角约束，清晰度仍低于 B005。下一步若要提升清晰度，应优先测试输入分辨率与 SH1，而不是先增加 epoch，并同时记录查看器帧率。
- 角范围约束按 `hull_2d` 凸包裁剪，非独立 yaw/pitch 矩形。宽弧场景会切换到 `ArcWide` 或 `Orbit360`，相关逻辑在 `gs_view_constraint.h`。
- `SpatialRecon` 引擎未验证 InstantGS 场景。当前结论仅针对 Native GLES3 查看器。

## 8. 手机端 Lite 与 PC 官方 InstantGS 算法差异

### 8.1 结论：模糊和漂浮点是不是端侧代码问题

结论分两部分：

- **模糊主要不是端侧实现写错。** 把手机端实际送入优化的同一批 30 张 336² 图像、30 个位姿和 900 个稀疏点 dump 出来，交给 PC 官方 InstantGS。PC 官方在 250 步单视角、SH0、336² 下得到 **26.15 dB**（λDSSIM=0.65），手机 Lite 同一输入得到 **26.01 dB**。两者误差只有约 0.14 dB，说明手机端的投影、梯度符号、优化循环和 Adam 更新没有明显的数值或坐标错误。当前手机算力和 10 秒预算下采用的 Lite 配置与 PC 完整配置相差很大，画质差距主要来自被裁掉的算法项和预算。
- **漂浮点有一部分来自重建预算和缺失的清理机制。** 手机端 Seed 采用 8 个锚点视角、4 像素步长和两个邻视角的单像素颜色搜索，深度基础较弱。训练只有 4 个 epoch 和一次随机 clone refine，没有 PC 的周期性 opacity reset、结构张量/长短轴密度控制、探测式和迭代 prune。导出只过滤 α<0.04，错误深度点和半透明 halo 会保留。当前新版 62,392 个导出高斯中，约 **16.8%** 的 α<0.2，其中 4.7% 的 α 在 0.04–0.1。它们多数仍在相机视锥内（只有约 0.3% 只被 5 个以下视角覆盖），因此不是简单的“视锥外垃圾点”，而是低置信度或未收敛的表面点。

查看器当前使用 336² 统一尺度 SH0 模型，放大到手机 1008 渲染分辨率后必然偏软。把问题全部归到查看器或把所有模糊归到端侧代码都不准确。

### 8.2 同一输入的手机端与 PC 官方对照

对照输入来自 `onestop_1798423478795`：手机端 AR-SfM 输出 30 个位姿、900 个稀疏点，前端下采样为 336²，经 `18_replay_mobile.ps1 -DumpInput` 导出 `igs_mobile_input.bin`，再由 `18b_convert_mobile_input.py` 转为 COLMAP 场景，交给 `18c_eval_mobile_input.py` 跑 30 帧训练并重放全部 30 帧。PC 官方不保存任意主点，转换时将 `cx=168.032 / cy=166.204` 近似为 `168 / 168`，垂直方向约 1.8 px 差异。其他图像、位姿和 900 个点均来自同一次手机输入。PC 稀疏点颜色由多视角投影采样补齐。

| 配置（同一 30 帧输入） | 分辨率 | 更新 | SH | 高斯数 | 重放 PSNR | 设备训练耗时 |
|---|---:|---|---:|---:|---:|---:|
| 手机端 InstantGS Lite | 336² | 120 次单视角 | SH0 | 62,392 | **26.01 dB**（由 MSE 0.00250767 折算） | 5.50 s（Kirin 9050 CPU 6 线程） |
| PC 官方 single 100，λDSSIM=0.2 | 336² | 99 次单视角 | SH0 | 35,962 | 20.38 dB | 0.029 s（RTX 3090） |
| PC 官方 single 250，λDSSIM=0.2 | 336² | 249 次单视角 | SH0 | 37,565 | 25.62 dB | 0.045 s |
| PC 官方 single 250，λDSSIM=0.65 | 336² | 249 次单视角 | SH0 | 68,335 | **26.15 dB** | 0.049 s |
| PC 官方 pair 250，λDSSIM=0.2 | 336² | 498 次双视角 | SH1 | 42,517 | 28.03 dB | 0.058 s |
| PC 官方 pair 250，λDSSIM=0.65 | 336² | 498 次双视角 | SH1 | 75,601 | **28.12 dB** | 0.072 s |
| PC 官方 pair 250，λDSSIM=0 | 336² | 498 次双视角 | SH1 | 26,818 | 26.86 dB | 0.058 s |
| PC 官方 pair 500，λDSSIM=0.65 | 336² | 998 次双视角 | SH1 | 70,573 | 30.42 dB | 0.119 s |
| PC 官方 pair 1000，λDSSIM=0.65 | 336² | 1998 次双视角 | SH1 | 68,306 | **31.55 dB** | 0.193 s |

两点很重要：

1. 在接近的手机计算预算下（PC single 250 与手机 120 次更新，约 118.7 对 97.5 full-view 等效），PC 官方和手机 Lite 都是约 26 dB。手机 Lite 的优化器实现本身接近官方在同样简化配置下的结果。
2. 把 PC 的 SSIM 权重从 0 加到 0.65，同一 336²/250 pair 配置从 26.86 dB 升到 28.12 dB，高斯数从 26,818 增到 75,601。再增加训练步数到 500/1000 步可到 30.42 / 31.55 dB。另有一组同源采集的 PC 496²/30 视角/250 pair/SH1 结果（不同 PnP 位姿）为训练帧 30.10 dB、留出九帧 30.00 dB、其他 25 帧 29.93 dB，高斯数 113,019。这些结果说明差异主要来自分辨率、SH、SSIM 和训练预算。

### 8.3 手机端与 PC 端逐项差异

| 维度 | PC 官方 InstantGS | 手机端 InstantGS Lite | 对画质/速度的影响 |
|---|---|---|---|
| 实现来源 | 官方 C++/CUDA，fused 光栅化与反向 | 独立 C++ 优化器，CPU 6 线程，Vulkan 只做能力探测 | 手机不是官方代码的直接移植 |
| 高斯表示 | 三轴 scale + 四元数旋转，各向异性 | 单一 `sigma`，各向同性，旋转固定 | 细边缘、反光和高频细节表达能力弱 |
| 球谐 SH | SH1 可启用，1000 步日程可用 SH2/SH3 | 固定 SH0，只有 DC 颜色 | 视角变化和高光更平，颜色更软 |
| 输入分辨率 | 手机归档约 496²，PC 默认按图像尺寸或 `-r` | 固定 336²，由 1008² 3×3 盒降采样 | 线性分辨率差约 1.48 倍，面积差约 2.18 倍 |
| 多尺度日程 | 默认 1/4 → 1/2 → 全分辨率，可按步数缩放 | 第 1 个 epoch 168²，后 3 个 epoch 336² | 粗到细策略较简单 |
| 更新预算 | 250 pair 约 237.4 full-view 等效，1000 步约 949.9 | 4 epochs × 30 帧约 97.5 full-view 等效 | 当前手机约只有 PC 250 pair 的 41% 等效工作量 |
| 初始点 | 由稀疏点云建高斯，按 kNN 平均距离初始化尺度，附加 6×16×16 bbox 面高斯（α=0.05） | 8 个锚点视角，4 px 网格，最近稀疏点深度 + 两视角颜色搜索 + 多视角一致性过滤 | 手机采用密集图像采样，覆盖更多但错误深度风险更高，且没有 bbox 背景支撑 |
| 损失函数 | 3×3 高斯加权 DSSIM + L1 + L2，默认 λDSSIM=0.2，压缩日程常用 0.65 | 只使用 Charbonnier/L2 混合梯度，无 SSIM、无显式 L2 组合 | 缺少结构相似性约束是画面偏软的重要原因 |
| 优化器 | Adam β1=0.6、β2=0.9985，偏置修正，指数 LR 衰减，末尾 EMA 0.98 | 手写 Adam β1=0.8、β2=0.98，无偏置修正，固定步长 + 线性 `decay 1→0.2`，无 EMA | 收敛速度和透明度/尺度稳定性较弱 |
| 密度控制 | structure tensor 探测、long-axis split、opacity reset、500/750 次 prune、optimizer prune | 第 2 个 epoch 后只做一次按梯度 score 取前 20% 的随机 clone refine | 手机缺少持续增密与清理，易留下错误稀疏点 |
| 光栅器 | CUDA tile/bin、fused forward/backward、半精度优化内核 | CPU band-owned 像素分区，前向/反向各遍历一次，无原子 | 手机端实现可验证，但吞吐远低于 GPU |
| 批量视图 | 每步 2/4 张，随机抽样并预取 | 每个 epoch 固定随机排列，每次 1 张 | 手机每次更新的梯度样本少 |
| 最终清理 | 多次 prune，最终 alpha/scale/EMA 处理 | 只按 α<0.04 导出过滤，无未观测/低贡献统计 | 漂浮点和半透明 halo 更容易残留 |

### 8.4 PC 功能逐项迁移评估

| PC 功能 | 能否挪到手机 | 预期收益 | 工作量/耗时 | 风险与前置依赖 | 建议优先级 |
|---|---|---|---|---|---|
| 3×3 高斯加权 DSSIM + L1/L2 | **可直接移植** | 高，同输入 250 pair 从 26.86 升到 28.12 dB | 在现有逐像素梯度缓冲上增加 3×3 窗口统计与反向，预计增加 5–10% 单步耗时 | 需要重调各损失权重，参考 PC 的 C1=0.0001、C2=0.0009 | **P0** |
| 周期性 prune / opacity reset / 可见性统计 | **可直接移植** | 高，直接针对漂浮点和半透明 halo | 每个事件 O(N)，相对训练耗时几乎可忽略 | 需要给高斯增加可见次数/贡献统计，设置保守阈值避免误删背景 | **P0** |
| Adam 偏置修正、EMA、LR 衰减 | **可直接移植** | 中高，改善收敛稳定性和细节 | 纯数值修改，耗时 <1% | 需要重新标定手机端 position/color/sigma/alpha 学习率 | **P1** |
| 提高输入/训练分辨率到 384² 或 400² | **可直接移植，但受 10 秒预算约束** | 高，直接改善模糊 | 改 `Side`、前端下采样比和 K，384² 约为 1.31× 像素，400² 约 1.42× | 496² 约 2.18×，当前 CPU 估算会超过 10 s，需要同步降步数或优化内核 | **P1** |
| SH1（DC + 9 个一阶系数） | **可移植，需改高斯数据结构** | 中高，改善视角相关颜色和高光 | 参数和 Adam 状态增加约 6–7 MB（62K 高斯），每步约 +10–25% | 需要实现 SH basis 与系数反向梯度，查看器已有 SH1 字段 | **P1/P2** |
| 各向异性 scale×3 + rotation 四元数 | **可移植，需重写投影与反向** | 高，细边缘和镜面更清晰 | 参数、协方差求逆和反向链式法则工作量较大，每步约 +20–40% | 当前手机光栅器按标量 sigma 写死，需要结构体和 kernel 同步改动 | **P2** |
| structure tensor + probe + long-axis 密度控制 | **可移植但工作量大** | 中高，自动补细节并清理欠发达区域 | 需要各向异性高斯、结构统计、额外探测光栅化和 CPU/GPU 并行设计 | 建议先做简化梯度 split/prune 验证收益，再决定是否完整移植 | **P2/P3** |
| kNN 初始尺度 + bbox 面高斯 | **可直接移植** | 中，改善背景覆盖和初始体积 | 900 点用空间哈希求 kNN 成本很小，bbox 仅 1,536 个面高斯 | 框过大会引入背景雾气，需要按采集范围调参 | **P2** |
| 每步 2 视图批处理 / 相机调度 | **可移植** | 低中，减少同步开销、让每步梯度更稳定 | C++ 调度改动小，总像素工作量不会凭空减少 | CPU 线程利用率已经较高，收益需实测 | **P2** |
| CUDA graphs / sparse Adam / int8 SH / warp 指令 | **不能直接复用代码** | 高，仅对 GPU 后端有意义 | 需要重写，无法在 CPU 直接收益 | CUDA 专有，手机没有同等 graph/warp 机制 | **P3** |
| 完整 Vulkan/GLES 可微光栅器与反向传播 | **需独立实现** | 最高，可能把 496²/250 pair 压进 10 秒 | 投影、排序、tile binning、前向、反向、Adam、密度控制都要重写 | Maleoon 955 探测支持 `VK_EXT_shader_buffer_float32_atomic_add`，但驱动和数值稳定性风险最高 | **P3（长期）** |

### 8.5 建议的迁移顺序

1. **先做 P0：DSSIM + prune/opacity reset。** 保持 336²、约 5.5 s 重建预算，先在相同 30 帧输入上验证相对手机 Lite 的增益，再决定是否增加 epoch。DSSIM 是 PC 端最直接对应“清晰度”的缺口，prune 最直接对应“漂浮点”。
2. **再做 P1：400² 以内提分辨率 + Adam/EMA 修正 + SH1。** 384² 约 1.31× 像素、400² 约 1.42×，当前 CPU 估算约 7.2–7.9 s，仍在 10 s 目标附近。若加上 SH1/SSIM 后超时，应减少更新步数而不是减视角。
3. **中期 P2：各向异性高斯 + kNN 初始尺度 + 简化密度控制。** 这是从“能用”走向接近 PC 细节的关键，但需要重写投影和反向。
4. **长期 P3：GPU 可微光栅器。** 若必须达到 PC 496²/250 pair/SH1 的画质且守住 10 秒，CPU 路线的余量不够，需要把训练光栅器迁到 GPU。现有 Maleoon 955 支持 float32 atomic add，但仍是独立的较大工程。

## 9. 当前默认：质量优先档实现与实测

根据“先看效果，再优化速度”的要求，§9 的配置已成为当前 InstantGS 默认档。界面名称为“InstantGS 质量档”，旧 Lite 仍可在代码常量中回退。

### 9.1 实现项

| 项目 | 实现 |
|---|---|
| SH1 颜色 | 每个高斯从 3 个 DC 颜色扩展为 DC + 每通道 3 个 SH1 系数，共 12 个颜色参数。训练与查看器统一使用 `b1=(-dir.y, dir.z, -dir.x)`、`SH_C1=0.4886025`，导出到 PLY 的 R/G/B `f_rest[0..8]`。已修复一次通道与系数下标混用的错误。 |
| pair 双视角 | 每步取样 2 个相机，分别完成前向与反向，把两视角参数梯度累加后做一次 Adam 更新。1000 pair 步等于 2000 次视角前反向。 |
| 损失函数 | 在 336² 图像上使用 3×3 高斯加权 DSSIM、L1 和 L2 组合。窗口权重为 `0.384397 / 0.307801 / 0.384397`，`C1=0.0001`、`C2=0.0009`，默认 λDSSIM=0.65。 |
| Adam | 改为 β1=0.6、β2=0.9985，并使用逐高斯偏置修正累积量，替代旧版 β1=0.8/β2=0.98 且无偏置修正的更新。 |
| 密度控制 | 采用适合各向同性模型的周期 clone/split、prune 和 opacity reset。每 1/25 总步长做一次增密，取区间平均屏幕梯度前 6%，屏幕尺寸较小时 clone，较大时沿累计梯度方向 split 并缩小 σ/α。周期按 0.01→0.03→0.045 的透明度阈值剪枝，结构事件后做 0.90 倍 opacity reset，并删除从未被看到的点。上限 120,000 高斯。 |
| 训练步数 | 默认 1000 pair 步。可通过 `--pi igs_pairs 250` 或 `500` 临时测速度档，对应名称后缀 `QP250`、`QP500`。 |
| 分辨率 | 本轮保持 336²，优先补齐 SH1、pair、DSSIM 和密度控制。384²/400² 作为下一阶段提升项，当前没有修改输入下采样。 |

说明：手机端密度控制目前是各向同性模型上的简化完整生命周期，包含 clone、split、opacity reset、低透明度剪枝和未观测删除。PC 官方的 structure tensor、probe 与基于三轴长短轴的 long-axis split 仍依赖各向异性高斯，还没有原样搬入。

### 9.2 实测结果

测试条件：Kirin 9050、30 帧、336²、900 个稀疏点，输入为 `onestop_1798423478795`，重放评估全部 30 帧。时间包含训练链与最终 30 帧重放评估，不包含界面启动。

| 配置 | pair 步 | 视角前反向 | 输出高斯 | 评测 MSE | 评测 PSNR | 训练链耗时 | 回放墙钟 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 旧 Lite 基线 | — | 120 次单视角 | 62,392 | 0.00250767 | 26.01 dB | 5.56 s | 6.05 s |
| 质量档 QP250 | 250 | 500 | 106,603 | 0.00118810 | 29.25 dB | 39.69 s | 41.28 s |
| 质量档 QP500 | 500 | 1000 | 105,146 | 0.00093005 | 30.31 dB | 78.19 s | 79.81 s |
| 质量档 QP1000（默认） | 1000 | 2000 | 105,253 | 0.00074974 | **31.25 dB** | 165.47 s | 167.17 s |

和 PC 官方同输入对照（§8.2）相比，PC 官方 pair 1000 为 31.55 dB，手机质量档为 31.25 dB，相差约 0.30 dB。相较旧 Lite，手机端质量档提升 **5.24 dB**。QP1000 相对 QP500 再提升约 0.94 dB，相对 QP250 提升约 2.00 dB，视觉上罐体标签、罐盖纹理、透明罐壁和线缆都更清晰，漂浮点显著减少。

查看器侧 105K 高斯、1320×2545 屏幕、内部 1008 渲染，固定视角检查约 87–108 FPS，`renderP95≈9–12 ms`，加载约 5–24 ms，`glError=0`。早先 105K 场景 120 帧模拟拖动约 81 FPS，间隔 P95 约 17–18 ms。质量档明显增加了重建时间，但不需要牺牲查看流畅度。

### 9.3 当前取舍

- 为了效果保留 SH1、pair、DSSIM、密度控制和 1000 步，默认重建时间约 2.8 分钟，暂时不追求 10 秒。后续可做快速档、默认档、质量档三档。
- 下一步若继续提升清晰度，优先测试 384² 或 400² 输入分辨率，并评估增加 GPU 反向计算。
- 单纯继续加步数收益开始递减。QP500→QP1000 约增加 87 s 只换来约 0.94 dB，后续更值得投入分辨率和各向异性/结构张量。

## 10. 位姿计算与硬件执行位置（便于后续查阅）

### 10.1 手机位姿怎么来

手机端没有运行 PC 上的 COLMAP。InstantGS 实验入口走的是现有 HarmonyOS 端侧 AR-SfM 前端，主要路径如下：

1. AR Engine 采集阶段保存每帧 1008×1008 RGB、时间戳、AR Engine 跟踪位姿和相机内参到 `work_tmp/<capture>/raw` 与 `ar_frames_meta.bin`。
2. `gs_frontend.cpp` 对带 AR 位姿的帧做模糊感知的时间动态规划，选出最多 30 个关键字帧。
3. 在关键帧上提取 Harris 特征点和描述子，建立候选匹配对。
4. 使用 `ar_prior_schur` 解算：AR 位姿作为先验，视觉重投影误差提供约束，执行增量 SfM 和 LM-Schur BA，同时检查基线、退化、重投影误差，并可按配置精修焦距。
5. BA 输出 30 个相机位姿、更新内参和约 900 个三维稀疏点。可选 LK 光流对观测做进一步细化。
6. 送入 InstantGS 前，1008² 图像按 3×3 盒降采样到 336²，内参 K 同步除以 3。

因此，手机端和 PC 端即使使用同一段原始采集，位姿前端也可能是不同的。手机使用 AR Engine + AR-SfM/BA，PC 对照使用从手机 10 视角标定后扩展 PnP 的 COLMAP 场景，这属于输入差异。

### 10.2 高斯训练跑在哪里

- **高斯重建训练：CPU。** 当前 `instantgs_mobile.cpp` 的投影、排序、前向 α 合成、反向传播、DSSIM、Adam 和密度控制全部在手机 CPU 上执行，默认使用 6 个工作线程。
- **没有使用 NPU 做训练。** 高斯数量、拓扑和优化器状态每一步都变化，现有 NNRt 静态图接口不适合这种场景。
- **没有使用 Vulkan 做训练。** 代码里的 `GpuInfo()` 只调用 Vulkan 枚举设备并检查 `VK_EXT_shader_buffer_float32_atomic_add`，用来确认硬件能力，不参与重建计算。所以日志里的 `gpu=Maleoon 955 atomicAddF32=yes` 不代表训练跑在 GPU 上。
- **模型查看：GPU。** 重建完成后由 Native GLES3（OpenGL ES 3.0）查看器在 Maleoon GPU 上渲染，支持 SH1、角范围视角约束和动态缩放。

如果后续要把训练步骤压缩到 10 秒以内，CPU 路线余量已经很小，需要把前向/反向光栅化迁到 Vulkan compute 或重新设计更高效的移动并行内核。

## 11. 训练后端与优化路线：PC CUDA、手机 CPU、B005 NPU（2026-12-29）

### 11.1 PC 端高斯训练是什么，是否只是 GPU 加速

不是把同一套 CPU 算法简单换成 GPU 跑，而是一套以 CUDA 为执行后端的完整训练实现。`train.py` 只用 Python/CPU 做场景加载、训练日程、相机采样、保存与评测。真正的高斯训练核心都在 C++/CUDA 内核里：

- `instantgs/rasterizer/forward.cu`、`backward.cu`、`backward_step.cu`、`binning.cu`：高斯投影、tile 分配与排序、前向 α 合成、反向梯度传播，使用 warp shuffle、`atomicAdd`、`half2` FP16 等 CUDA 特性。
- `instantgs/training/loss.cu`：融合的 3×3 SSIM 与 L1/L2 梯度，直接产出像素梯度。
- `instantgs/training/optimizer_kernels.cu`、`storage/storage_kernels.cu`：Adam、EMA、动量/状态压缩与 gather/scatter。
- `instantgs/training/densification/densification_kernels.cu`、`knn.cu`：kNN、结构张量、长轴分裂、clone/split/prune、opacity reset 等密度控制。
- `instantgs/training/train_step.cpp`：把上述步骤组织成单步训练，并使用 CUDA graph 与异步执行降低 kernel 启动开销。

因此 PC 与手机的差距有两层，一层是硬件算力，另一层是算法项和内核融合程度。手机端当前是把训练循环用 C++ 重写在 CPU 上，不能直接编译或复用官方 CUDA 代码，也不是加一个 GPU 开关就能切换。作为量级参考，同一 336² 输入、pair 1000 步，PC 官方在 RTX 3090 上设备训练耗时约 0.19 s，手机当前 QP1000 为 167.17 s，差距既包含 GPU 与 CPU 的算力差，也包含官方 kernel 的融合与并行化程度。

### 11.2 手机端 InstantGS 当前用的是 CPU

- `instantgs_mobile.cpp` 中 `constexpr int ... Threads = 6`，投影、排序、逐像素前向合成、反向传播、3×3 DSSIM、Adam 和密度控制全部在手机 CPU 的 C++ 代码里执行。
- 当前内层循环没有使用 NEON intrinsics，也还没有针对移动缓存层级、SIMD 宽度和线程负载均衡做专门优化，属于“正确性优先”的实现。
- `GpuInfo()` 只枚举 Vulkan 物理设备并检查 `VK_EXT_shader_buffer_float32_atomic_add`，源码注释明确写着 `Diagnostics only. The optimizer runs independently of the Vulkan driver.`。日志里的 `gpu=Maleoon 955 atomicAddF32=yes` 只说明硬件具备做 compute 的潜力，不表示训练已跑在 GPU 上。
- 当前没有使用 NPU/NNRt 做高斯训练，也没有使用 Vulkan compute 做训练。重建后的查看器走 Native GLES3，在 Maleoon GPU 上做渲染，这一部分是 GPU 加速的。

### 11.3 手机端有哪些优化空间

可以优化，但需要区分“低风险 CPU 内核优化”和“换后端重写”。当前质量档是 1000 pair 步，等于 2000 次视角前反向，167 s 到 10 s 需要约 16.7 倍加速，单靠编译选项或线程调参达不到，必须同时压内核开销或迁移计算后端。

| 方向 | 具体做法 | 预期收益与代价 | 建议优先级 |
|---|---|---|---|
| CPU 内核与内存优化 | 用 NEON 向量化逐像素合成与梯度更新；用查表或快速近似替代内层 `std::exp`；减少重复分配和整图遍历；融合 DSSIM、反向与 Adam；按缓存大小调整 band 划分与线程亲和性 | 常见移动端 C++ 内核约 1.5–3 倍空间，需逐项实测；不改算法和画质，风险最低 | **P0，先做** |
| Vulkan compute 训练后端 | 把投影、tile binning/排序、前向 α 合成、反向梯度迁移到 compute shader，DSSIM/Adam 视情况保留或迁移；CPU 负责调度 | 收益最高，是把 1000 pair 步压向 10 s 的主要路线，但需要重写整套可微光栅器，并处理 float 原子加、数值一致性、功耗和驱动稳定性 | **P1，长期主路线** |
| 算法与档位 | 已有的 QP250/QP500/QP1000 分档、收敛早停、渐进分辨率、按场景难度调步数 | 见效快，但会降质量或改预算；用户已明确当前先保效果，暂不默认启用 | P2，质量定型后再选 |
| NPU / NNRt 做训练 | 尝试把固定形状的子步骤编译成 OMC | 不适合主训练循环。高斯数量、拓扑、优化器状态每步变化，还包含排序、原子累加和周期性密度控制，和 NNRt 静态图模型不匹配 | 不建议 |

结论，手机端当前 CPU 训练有明确的低层优化空间，但若要在保持 SH1、pair、密度控制和 1000 步的前提下达到 10 秒以内，最终需要 Vulkan compute 训练后端，CPU 仅做编排和回退。NPU 更适合 B005 这类固定计算图的前馈推理。

2026-12-29 已完成首轮 CPU 低层优化，实测见 §12：1000 步从 142.05 s 降到 61.29 s（2.32×），PSNR 31.2509 → 31.2412 dB。距 10 s 仍有约 6 倍差距，前向/反向光栅占 68%，下一阶段需要 Vulkan compute。

### 11.4 B005 端侧部署是否用了 NPU

是的，B005 的主要计算在 NPU 上，并且是 NPU + Vulkan GPU + CPU 的异构分工，不是单一 NPU：

| 设备 | 在 B005 中承担的工作 |
|---|---|
| NPU（NNRt） | 执行编译成 OMC 的前馈模型主体，包括 DPT 以及 Stage-1/2/3 的大部分主干分段。当前 17 个 `g_*` OMC 分段逐段编译检查均为 `NPU:1, CPU:0`。 |
| Vulkan GPU（Maleoon 955） | 独立工作线程执行 GPU FP16 FlashAttention-2。Stage-2/3 的 NPU 段与 GPU 注意力按视角、按组流水重叠，减少串行等待。 |
| CPU | 编排推理链、调用 NNRt 与 Vulkan、准备 PRoPE 的 P/P_inv 矩阵、部分高斯解码、内存拷贝和 FP32/FP16 数据整理。 |
| GLES3 GPU | 重建完成后由 Native GLES3 查看器渲染高斯模型。 |

实测口径（Kirin 9050，同一段 10 视角采集）：

- 高清 768² / 10 视角：最终包 1 次预热 + 3 次计时为 27.40 / 27.23 / 27.35 s。一次完整拆解为 NPU 各段约 17.4 s、GPU 注意力约 13.1 s（其中约 5.6 s 与 NPU 重叠）、模型加载约 2.3 s、输入输出搬运约 1.8 s。
- 快速 640² / 10 视角：一站式回放 17.73 / 17.82 s。

B005 是前馈网络，每步计算图固定，权重和算子都可提前编译到 NPU 或 GPU，因此适合 NNRt 和 Vulkan。InstantGS 是每个场景从相机和稀疏点出发做逐场景优化，训练状态每步变化，不能照搬 B005 的 NPU 方案。详细数据见 `finesplat/APP_CHANGES_k9050.md` §9–§16。

## 12. CPU 低层优化：1000 步 142.05 s 降到 61.29 s（2026-12-29）

### 12.1 实测结果

同一采集 `onestop_1798423478795`，30 帧 / 336² / 900 稀疏点，SH1、双视角联合更新、3×3 DSSIM+L1/L2、周期 clone/split/prune、opacity reset，1000 pair 步（2000 次视角前反向），Kirin 9050，8 线程 CPU：

| 指标 | 优化前 | 优化后（降温后首次） | 连续复测（热机） |
|---|---:|---:|---:|
| `chainMs` 训练链 | 142,048 ms | **61,292 ms** | 66,620 ms |
| `totalMs` | 143,263 ms | **61,831 ms** | 67,197 ms |
| 回放墙钟 | 143,643 ms | **62,165 ms** | 67,551 ms |
| 输入视角重放 PSNR | 31.2509 dB | **31.2412 dB** | 31.2381 dB |
| 输出高斯数 | 105,253 | 105,290 | 105,194 |
| `evalMs` | 1,077 ms | 433 ms | 473 ms |

- 降温后首次 1000 步训练链 61.29 s，相对基线 142.05 s 提速 **2.32×**，减少 80.76 s。热机连续跑第二次为 66.62 s（约 8.7% 热降频影响），相对基线仍约 2.13×。
- 本轮基线在同一台手机上重测为 `chainMs=142.05 s`；§9 早先记录的 167.17 s 是热状态更高时的测量。优化后以降温后首次为主口径，同时保留连续第二次作为热机参考。
- 精度：分辨率、视角数、SH1、pair、密度控制、1000 步全部保留，训练仍为 FP32。PSNR 差 **0.0097 dB**（约 0.031%），主要来自快速 `exp` 多项式（最大相对误差约 2.5e-7，约 2 ULP float）和 NEON 融合乘加/Adam 的浮点舍入差异。重放入口每次会重跑位姿前端，本身也会带来约 ±0.003 dB 与 ±100 高斯的波动。
- 7 阶 `exp` 对比：1000 步 63.31 s，PSNR 31.2439 dB，比 6 阶约多 0.003 dB 却慢约 2.0 s，默认保留 6 阶。

优化后一次 1000 步分段（61.29 s）：

| 阶段 | 耗时 | 占比 |
|---|---:|---:|
| 投影（并行投影 3.20 + 深度排序 0.92 + band 构建 1.62） | 6.36 s | 10.4% |
| 前向光栅 | 15.40 s | 25.1% |
| 拷贝 + MSE + L1/L2 基础梯度 | 0.72 s | 1.2% |
| 3×3 DSSIM 梯度 | 5.23 s | 8.5% |
| 反向光栅 | 26.28 s | 42.9% |
| 梯度归并与参数投影 | 3.79 s | 6.2% |
| Adam 更新 | 2.98 s | 4.9% |
| 密度控制 | 0.34 s | 0.6% |

前向与反向光栅合计 41.68 s，占 68.0%，是下一阶段的主要瓶颈。

### 12.2 本轮实现的低层优化

| 改动 | 位置 | 说明 |
|---|---|---|
| 4 像素 NEON 光栅 | `Raster<false/true>` | `Pixel` 16 字节对齐，`vld4q/vst4q` 一次读写 4 个像素的 RGB+trans，前向与反向共用同一模板；反向用 `vld3q` 读 `finalRgb` 与 `lossGrad`，逐项梯度在寄存器中 4 路累加，item 结束做一次横向归约。保留标量尾处理与非 ARM 回退。 |
| 快速 `exp(-d2/2)` | `FastExpNegHalfScalar/Vec` | 范围归约到 `[-ln2/2, ln2/2]` 后 6 阶 Horner 多项式，指数位直接构造 `2^n`；向量版全程 FMA，最大相对误差约 2.5e-7。 |
| alpha 感知包围盒 | `RadiusFactorForAlpha`、`project` | 原 bbox 固定按 3.17σ 展开，但像素只有在 `alpha*exp(-0.5*d2) >= 0.003` 时才生效。用 4096 档、向上取整的 alpha 查表得到 `d2` 上限对应的半径，低 alpha 高斯显著缩小 bbox，不排除任何原本有效的像素。 |
| DSSIM/L1-L2 融合 | `renderForward`、`computeLossGrad` | L1/L2 基础梯度并入前向拷贝与 MSE 的并行遍历，省去一次整图扫描；3×3 DSSIM 改为 RGB 三通道一起处理，使用 `FinishSsim` 和预计算 corner/edge/center 权重，减少分支与重复地址计算。 |
| 投影与 band 并行化 | `project` | 高斯投影按 8 个连续区间并行，线程只写各自的 `proj[i]` 与局部 id 列表，最后按线程顺序合并，保持原 id 顺序；深度计数排序保持串行；band 构建改为按深度序 `order` 切 8 段，两遍并行（计数 + 写回），块间用前缀偏移保证全局深度顺序不变。 |
| 扁平 band 存储与并行归并 | `bands`、`bandGrads`、`BandSlot` | 每个 band 只存 4 字节高斯 id；反向梯度写入按 band 分段的扁平 `Grad[]`（`new Grad[]` 不初始化），`BandSlot` 记录每个高斯所属首 band 与各 band slot。归并改为按高斯并行读取各 band 梯度并直接累加到 `PParam`，删除原来的 `grads` 整块清零和串行跨 band 求和。 |
| NEON Adam | `applyParams` | 17 个参数（xyz、color、σ、α、9 个 SH1）的 `m/v` 4 路向量更新与 `vsqrtq/vdivq`；`1/corr1`、`1/corr2` 每个高斯只算一次。 |
| 线程数与缓存 | `Threads = 8` | 从 6 线程提高到 8 线程，24 个 band 每线程正好 3 个。实测 12 线程 250 步 26.26 s，明显慢于 8 线程 17.25 s，说明该机 8 线程为甜点，继续加线程会争用。 |
| 分段计时 | `IGS_RESULT` 增加 `prof*Ms`、`hwThreads` | 每步只在阶段边界取时钟，记录投影/前向/DSSIM/反向/归并/Adam/密度控制耗时，便于后续定位。 |

### 12.3 250 步阶段性对比

同一采集、250 pair 步（500 次视角前反向），不同构建的实测（250 步短跑存在约 ±0.3 s 频率/热波动）：

| 版本 | 训练链耗时 | PSNR | 相对基线 |
|---|---:|---:|---:|
| 优化前（6 线程 CPU） | 40.93 s | 29.254 dB | 1.00× |
| NEON 光栅 + 快速 exp + alpha bbox | 24.89 s | 29.251 dB | 1.64× |
| + 投影缓冲局部清零与 band-slot 归并 | 23.54 s | 29.250 dB | 1.74× |
| + 8 线程、并行投影、NEON Adam、L1/L2 融合 | 17.25 s | 29.248 dB | 2.37× |
| + 扁平 band 梯度存储、并行 band 构建 | 16.37 s | 29.248 dB | 2.50× |

其他已验证并放弃的方向：Band=8 对 6 线程 250 步为 23.44 s（相对 Band=14 的 23.54 s 无实质收益，且改变梯度跨 band 累加顺序）；12 线程 250 步 26.26 s，调度争用导致明显回退；倒数 Newton 迭代替换 `vdivq` 使反向从 6.93 s 增至 7.48 s，硬件向量除法更快，已回退。

### 12.4 结论与下一步

- CPU 低层优化在不削减任何算法项的前提下把 1000 步从 142.05 s 压到 61.29 s（2.32×），但距 10 s 仍有约 6.1 倍差距；当前前向/反向光栅仍占 68%，继续做 CPU 微优化收益会明显递减。
- 如果必须守住当前 SH1 + pair + 完整密度控制 + 1000 步并把时间压到 10 s 量级，需要把 `Raster<false>` / `Raster<true>` 对应的投影、tile 排序、前向 α 合成与反向梯度迁到 Vulkan compute，CPU 保留调度与回退。这是下一阶段的主要路线。
- P1 首轮 GPU 前向探针与性能结论见 §13：当前 tile rasterizer 在 Maleoon 955 上约 21 ms/视图，仍慢于 8 线程 CPU 的约 8.2 ms/视图，不能直接照搬预期提速，需要先优化 kernel 再决定完整反向/整链。

### 12.5 复现

```powershell
# 构建并安装当前 8 线程 CPU 优化版（见 §6.1 的 hvigor + hdc 命令）
# 同一采集 1000 步回放：
& C:\code\media_code\instantgs\18_replay_mobile.ps1 `
  -Capture onestop_1798423478795 `
  -OutDir "$env:TEMP\opencode\igs_cpuopt\final_deg6_cool" `
  -Serial 9BH0226B24000407 `
  -TimeoutSec 300 -Pairs 1000
```
`[IGS_RESULT]` 中的 `chainMs`、`evalPsnr`、`numSplats` 与 `prof*Ms` 字段即为本表口径。

## 13. P1 Vulkan compute 首轮探索：GPU 前向探针与性能结论（2026-12-29）

### 13.1 本轮做了什么

新增第一个可运行的 Vulkan compute 训练组件原型，范围是先验证最重的光栅前向与 Maleoon 955 的 compute 行为，不接训练循环：

- `instantgs/vk_igs/igs_raster_forward.comp`：8×8 tile 的 compute 前向光栅器，local_size 8×8=64。
  - 每个 workgroup 对应图像的一个 8×8 像素块，用 64 个线程各处理 1 个像素；高斯按 tile 列表深度顺序前向 α 合成，检查 bbox、`d2<=10`、`alpha>=0.003`，`trans<0.002` 提前终止。
  - tile 的高斯 id 列表按 128 条分块搬入 shared memory；`sUVIA`（u/v/invVar/alpha）、`sRGB`、`sBBox` 三组 shared 数组由所有线程广播读取，避免每个像素重复读 global memory。
  - 着色器用 GLSL 内建 `exp(-0.5*d2)`；与 CPU 的 6 阶快速 `exp` 多项式对比，最终输出差异在 float 舍入量级。
- `vk_igs/igs_vk_forward.h`：Vulkan 1.1 compute runner（instance/physical device/compute queue/storage buffer/descriptor set/compute pipeline/push constant/fence，支持同一 command buffer 连续 dispatch 并插入 compute barrier）。
- `vk_igs/spirv_igs_forward.h` 与 `instantgs/vk_igs/build_shaders.ps1`：用 glslang 16.7.0（`-V --target-env vulkan1.1`）离线编译生成 SPIR-V 头；手机工程 CMake 不改，header-only 包含进 `instantgs_mobile.cpp`。
- 探针自动在每次 InstantGS 训练完成后对 `views[n/2]` 执行一次 CPU `renderForward` 与 GPU 前向对比，并做同 command buffer 16 次 dispatch 的批量稳态计时；结果写入 `IGS_RESULT` 的 `vkProbe*` 字段，不计入 `chainMs`/`totalMs`（`totalMs` 改为沿用探针前记录的 `meta.totalMs`）。

### 13.2 设备能力与精度

- 设备：Maleoon 955；`vkProbeAtomicF32=true`（`VK_EXT_shader_atomic_float` 的 `shaderBufferFloat32AtomicAdd` 可用，后续反向浮点原子加有硬件基础）。
- 限制：`maxComputeWorkGroupInvocations=1024`，`maxComputeSharedMemorySize=32768`，`subgroupSize=32`。
- 探针视图（`onestop_1798423478795` 训练 250 步后的 `views[n/2]`）：可见高斯 91,279，8×8 tile 1,764 个，tile entry 419,960 条，最大单 tile 855 条，平均约 238 条/tile。
- 逐像素对拍（与当前 8 线程 CPU NEON 光栅）：最大误差 **6.56e-7**，平均误差 **6.82e-8**，RGB 差异 >0.01 的像素 0 个；CPU NEON 与 CPU 标量光栅最大差 4.5e-7。GPU 前向的数值精度与 CPU 基本相同。
- 调试中发现过一个 40 像素、最大 0.087 的偏差：根因是 CPU 对大高斯把 bbox 截断到 ±16 px，而初版 shader 只判 `d2<=10`、没判 bbox，导致瓦片内 bbox 外的像素多算了高斯。shader 补上 bbox 检查后偏差全部消失；同时确认了 CPU NEON 与标量 Raster 一致，不是 CPU 优化回归。

### 13.3 性能：当前 tile GPU 前向仍慢于 CPU

Kirin 9050，同一训练后视图：

| 路径 | 耗时/视图 | 说明 |
|---|---:|---|
| CPU forward（训练中 8 线程） | **约 8.2 ms** | `profForwardMs` 4,096 ms / 500 views（250 步）；不含投影、排序与归并 |
| CPU 单次探针完整 `renderForward` | 28–50 ms | 冷缓存/线程池唤醒影响大，不作为稳态口径 |
| GPU 单次提交 kernel | 24.0–27.8 ms | `vkProbeGpuMs`（含 submit/fence） |
| GPU 批量稳态 kernel | **21.1–21.3 ms** | 同一 command buffer 16 次 dispatch 平均（`vkProbeWarmGpuMs`） |
| GPU 上传 / 回读 | 2.0–3.2 ms / 0.9–2.4 ms | `ProjGpu` 64B×91,279 + ids/meta / RGBA float 输出 |
| CPU 构造 8×8 tile 列表 | 5.8–8.7 ms | 单次探针内的 CPU 切瓦片开销（未优化） |

对比实验：

- 16×16 tile 是 56M 次 pixel-Gaussian 检查；8×8 降到 27M 次（约 1.9× 减少），但 GPU 稳态仍约 21 ms/视图，说明检查数不是唯一瓶颈，小工作组、分支发散、shared 分块/barrier 与 scalar loop 吞吐也占大头。
- 把 6 阶多项式 `exp` 换成 GLSL 内建 `exp` 只把稳态从约 23 ms 降到 21 ms（约 8%），`exp` 不是主要瓶颈。
- 一次连续多轮压测后的批量 128 测试中，CPU 训练链被热降频到 132 s（各 CPU 段约慢 8×），同次 GPU batch=128 仍约 21.1 ms/次；未出现驱动崩溃。CPU 与 GPU 的热状态需要在后续基准中分别记录。

**结论：当前 tile rasterizer 的 GPU 前向约 21 ms/视图，是 8 线程 CPU forward（约 8.2 ms）的约 2.5 倍，直接照搬到 Vulkan 不能达成 10 秒目标。**（这是首轮 shared+branchy 版本的结果；第二轮优化已将稳态降到 4.9–5.6 ms/视图，见 §13.6。） 1000 pair = 2000 views，若要在 10 s 内完成，包含投影、排序、前向、损失、反向、Adam 在内的总 GPU 时间必须压到约 5 ms/视图；目前单前向就超过 20 ms，差距明显。

### 13.4 下一步验证门

1. **先优化单前向 kernel 到 <3–4 ms/视图**：候选做法包括每线程处理 2×2 或 1×4 像素块复用 shared 参数、4×4 子瓦片/warp 协作、去掉冗余 bbox 分支、把 `ProjGpu` 压到 32B 紧凑布局、GPU 内完成 binning/sort 并减少 shared barrier。
   - 2026-12-29 第二轮已完成 branchless、无 shared 缓存、紧凑热字段、仅大高斯 bbox 检查与 exp2（见 §13.6），单前向约 4.9–5.6 ms；下一步优先把 binning/sort 前移 GPU 并做反向后端。
2. **独立 GPU backward 微基准**：沿用 tile 列表，反向按 tile-entry 写 per-entry 梯度缓冲，再用每个高斯记录的 slot 列表做无原子归并（确定性好，避免 float 原子加竞争）；若改用 `atomicAdd`，先实测 Maleoon 955 上 float atomicAdd 吞吐与确定性，再决定是否采用。
3. **整链融合与决策门**：同一 view 的 project→bin→sort→forward→loss→DSSIM→backward 放进一个 command buffer，Adam 与密度控制按步/事件提交。如果优化后的 GPU 前向+反向合计不能稳定低于约 4–5 ms/视图，则单靠“CPU 迁 GPU”无法同时守住 1000 步、完整密度控制和 10 秒，需要同步重新评估高斯规模/步数/近似策略。

### 13.5 复现

```powershell
# 重新生成 SPIR-V 头（需要 glslang；路径可按需指定）
pwsh C:\code\media_code\instantgs\vk_igs\build_shaders.ps1 `
  -Glslang "$env:TEMP\opencode\glslang\bin\glslang.exe"

# 构建安装手机工程（见 §6.1），再跑同一采集 250 步；探针在训练后自动执行：
& C:\code\media_code\instantgs\18_replay_mobile.ps1 `
  -Capture onestop_1798423478795 `
  -OutDir "$env:TEMP\opencode\igs_cpuopt\vkclean_250" `
  -Serial 9BH0226B24000407 -TimeoutSec 300 -Pairs 250
```

`[IGS_RESULT]` 中查看 `vkProbeOk`、`vkProbeMaxDiff`、`vkProbeGpuMs`、`vkProbeWarmGpuMs`、`vkProbeUploadMs`、`vkProbeReadbackMs`、`vkProbeBuildMs`、`vkProbeTiles`、`vkProbeEntries`、`vkProbeMaxTileCount`。
### 13.6 第二轮 GPU 前向优化：21.3 → 4.9–5.6 ms/视图

第一轮后继续做 A/B，同一 250 步训练后视图、同一 Maleoon 955：

| 版本 | 线程 / 瓦片 | 稳态 GPU 时间 | 与 CPU maxDiff | 备注 |
|---|---:|---:|---:|---|
| 初版 8×8 + shared + branchy | 64 线程 / 8×8 | 21.1–21.3 ms | 6.6e-7 | 首轮基线 |
| 16×16 + 2×2/线程 + shared | 64 线程 / 16×16 | 26.5 ms | 6.6e-7 | 2×2 减少线程数，GPU 更慢 |
| 8×4 + shared + branchy | 32 线程 / 8×4 | 34.0 ms | 6.6e-7 | 单 warp 小 block 明显退化 |
| 8×8 + split-K4 + shared | 256 线程 / 8×8 | 17.0–17.7 ms | 3.4e-3 | 线程数增加有效，但提前终止粒度变粗，精度变差 |
| 8×8 + branchless + shared | 64 线程 / 8×8 | 15.9 ms | 6.6e-7 | 去分支发散，提速约 25% |
| 8×8 + branchless + 无 shared | 64 线程 / 8×8 | 7.22 ms | 1e-4 | 去掉 shared/barrier，全局缓存广播直接读 |
| + 紧凑 32B 热字段 + 仅大高斯 bbox + exp2 | 64 线程 / 8×8 | **4.92 / 4.95 / 5.59 ms** | **6.6e-7** | 最终保留版本 |
| split-K2 + branchless + 无 shared | 128 线程 / 8×8 | 6.99 ms | 3.4e-3 | 更慢且精度变差，放弃 |

最终版本实现（`instantgs/vk_igs/igs_raster_forward.comp`）：

- 8×8 瓦片、64 线程、每线程 1 像素，完全 branchless：用 `valid` mask 控制 `a`，避免 warp 内 `continue/break` 分支发散。
- 不做 shared memory 分块与 barrier：所有线程在同一高斯循环位置读取相同 `tileIds`/`proj[k]` 地址，走 global/L1 广播，比 shared+barrier 版本快约 2.2×。
- `IgsProjGpu` 重新布局：前 32B 为热字段 `u/v/invVar/alpha`、`r/g/b/wide`，bbox 放在后 16B；只有 `wide=1`（投影半径超过 16 px、被 CPU bbox 截断）的大高斯才读取 bbox 并做矩形判断，其余只依赖 `d2<=10 && alpha>=0.003`。
- `exp(-0.5*d2)` 改用 `exp2(-0.7213475204444817*d2)`。
- 探针批量 64 次同输入 dispatch 去掉重复 barrier（仅测独立 kernel 吞吐；真实训练中相互依赖的 kernel 仍要 barrier）：4.92 / 4.95 / 5.59 ms/视图，复测 maxDiff 6.56e-7、meanDiff 6.82e-8。

**边界与结论**：GPU 前向 kernel 已从约 21 ms 降到约 **4.9–5.6 ms/视图**，比 8 线程 CPU forward（约 8.2 ms）快约 **1.5–1.7×**，精度保持在同一 float 舍入量级。探针单次完整路径仍是 kernel 6.95 ms + 上传 2.1 ms + 回读 0.3 ms + CPU 切瓦片 7.8 ms；要拿到全部收益必须把 projection/tile binning/sort 和数据驻留迁到 GPU。即使如此，前向单视图约 5 ms 已占满 1000 pair（2000 views）的 10 秒预算，后续仍需继续压前向/反向，或引入 FP16/预算调整；完整反向与整链尚未实现。

## 14. Vulkan 完整训练后端初稿与交接（2026-12-29）

### 14.1 已实现

- 在 `instantgs/vk_igs/igs_train.comp` 增加 14 个 compute kernel，把投影、8×8 tile 计数/填充/深度排序、前向、L1/L2+DSSIM 损失、反向、按高斯梯度归并和 FP32 Adam 放到 GPU。
- `igs_vk_trainer.h` 用 11 个 storage buffer 完成整链；每对视角结束后 Adam，密度控制仍按事件在段边界回读 `GaussGpu[]` 到 CPU 执行 `densifyAndPrune()` 再上传，保持 SH1、pair、完整 clone/split/prune/opacity reset 与 1000 步语义。
- 同一 GLSL 源按宏编译为 14 个 SPIR-V 模块；独立前向探针保留作回归保护。
- 训练后自动做同状态单步 CPU/GPU 对照（MSE、final、lossGrad、PParam、m/v），并支持 Vulkan timestamp 分内核 profiling。诊断字段写入 `[IGS_RESULT]` 的 `vkStep*`、`vkProf*`、`vkTrain*`。

### 14.2 当前实测与状态（初稿，不是最终交付）

- 已修复 `reduce_mse` 误写 `work[9+index]` 覆盖前向第 9/10 像素的问题，改为 `work[9*kMaxN+index]` 后单步 MSE 对齐：CPU `0.00294385` vs GPU `0.00294382`。
- QP100（临时段长 2 步、52 段）GPU 路径完成、无 overflow 和回退：`chainMs 14.5–14.9 s`，`vkTrainSegGpuMs 11.6–11.9 s`，`evalPsnr 25.65 dB`。还没有同版本 CPU QP100 对照，不能把这版作为质量结论。
- 最近一次分内核耗时（同一 pair 的两视角合计，Adam 为一次）：project 9.40、bin_count 0.98、prefix 1.59、bin_fill 1.49、sort 9.76、forward 7.30、loss_base 0.58、ssim1 1.17、ssim2 3.11、reduce_mse 0.95、backward 52.56、reduce_params 9.30、adam 11.24 ms；合计约 108 ms/步，离 10 秒仍有数量级差距。
- 尚未通过精度门：单步 MSE 已对齐，但 PParam/m/v 仍出现局部大偏差（`vkStepMaxMomentDiff ≈ 2.6e5`），且完整前端相对 CPU 的 `vkFwdMaxDiff ≈ 0.002`（独立前向探针仍为 6.6e-7）。当前源码已加入 CPU 同口径 4096 项半径查表，并在校验日志中拆分 `vkStepFwdMaxDiff`、`vkStepLossMaxDiff`、`vkStepPPDpMax/Dcolor/Dsh/Misc`，需先上机确认能定位到哪一段。
- 曾将 100 步（2700 次 dispatch）放在单个 command buffer，约 7 秒后触发 Maleoon 955 看门狗并返回 `VK_ERROR_DEVICE_LOST (-4)`；当前临时按 2 步分段，后续需在速度优化后调大段长但保持单段安全。

### 14.3 交接材料

- 完整交接文档：[HANDOFF_INSTANTGS_K9050_GPU.md](HANDOFF_INSTANTGS_K9050_GPU.md)，包含软件版本、构建安装回放命令、数据结构、当前 bug 定位顺序、性能优化优先级、精度门和逐步 commit/证据保存规范。
- 代码基线提交：`b13fd6c7 instantgs: Vulkan compute 训练后端初稿与诊断`。

## 15. 同事实验复核与固定输入真机回放（2026-12-30）

最早收到的 MyApplication 是 Native C++ 签名模板。补发的 Studio 工程见 §16。手机保留的历史结果与 PDF 附件 all_p1000 的 158 个共有字段相同。两边输入文件 SHA-256 相同。本节在本仓交接基线的 LoopGS 独立副本中验证，未覆盖同事的应用，默认源码未切换。具体改动、命令、失败样本和性能拆解见[严格基准复核](bench/k9050_1230/README.md)和[逐轮 CSV](bench/k9050_1230/metrics.csv)。

| 1000 步来源 | 训练链 s | 训练图 PSNR dB | 导出高斯数 |
|---|---:|---:|---:|
| 同事 CPU / Vulkan | 60.381 / 165.310 | 31.1429 / 31.1368 | 105907 / 105970 |
| 本机 CPU | 60.484 | 31.1429 | 105907 |
| 本机 Vulkan 第二版两次 | 165.118 / 166.896 | 31.1364 / 31.1413 | 106036 / 105939 |

- 固定 30 张输入、900 个稀疏点，全程 336²，球形 SH1、FP32、双视角、完整密控，GPU 每段最多两步。原调度前 10% 步为 168²，不能直接混比。这里的训练链不含位姿前端、评估或查看器。
- 修正尺度梯度误用位置梯度、诊断读旧 token。第一版 GPU 1000 步出现 1103 个非有限 SH 值，99 dB 是无效评估。第二版展开 Adam 通道、减少投影写回、保留段内溢出并增加有限值检查，两次 PLY 全量扫描通过。多项同时改动，NaN 根因待隔离。
- GPU 第二版两次均完成 2000 次视角计算，无回退和上报溢出。末态反向约 64 ms/pair，已经超过 10 s 目标对应的每步总预算 10 ms。先用固定快照对齐深度桶和连续投影，再优化反向和归并。训练图均值接近，仍需单步、密控映射和留出视角验收。

## 16. 同事的 InstantGS Studio 快速与精细两档（2026-12-30）

**测试入口更正。** 之前打开了 LoopGS 固定回放。实际使用的应用是 `com.example.myapplication`，源码在补发的 `instantgs/InstantGS-Studio`。同包旧探针留下的 `igs_result.json` 仍是 165 s 那次记录。应从应用「测试素材」点击「开始重建」，读取 `igs_studio/m*/record.json` 和同目录 `training.json`。

同一段 95 帧素材，均选出 40 个训练相机、598 个稀疏点。按快速、精细、精细、快速顺序实测，计时从点击到首次成功交换场景画面，包含位姿、训练、写盘和查看器首帧。

| 档位 | 点击到首帧 | 实际双视角步数 | 84² / 168² / 336² 步数 | 峰值 / 导出点数 |
|---|---|---|---|---|
| 快速 | 9.569 / 9.640 s | 437 / 443，最多 480 | 240 / 144 / 53 或 59 | 64,000 / 62,770 或 62,701 |
| 精细 | 28.436 / 28.318 s | 两轮均为 1000 | 500 / 300 / 200 | 120,000 / 114,646 或 114,554 |

1. **保留视角。** 用 Harris 和 AR 先验 BA 估计位姿，比较两条轨迹的重投影误差。全部训练相机参与多基线深度初始化，空间分组筛出 44,000 个种子。快速档主要通过软时限和高斯容量控时。
2. **逐步增加计算量。** 三级分辨率，旋转椭球、长轴分裂，SH1 逐渐升到 SH3。精细档的像素总处理量约为 1000 步全程 336² 的 30.6%。高斯投影和排序成本另计。
3. **减少来回搬运。** Vulkan 负责密控，模型和 Adam 状态跨段驻留。每段最多 8 步，四轮模型状态均只上传和下载各一次。短列表就地排序，低分辨率用子组并行合成，反向复用遮挡终点和掩码，以 FP32 原子加累积梯度，第二个视角归并时合并 Adam 更新。
4. **缩短首帧等待。** 提前创建 GL 表面，跳过训练后诊断，使用支持 SH3 的查看器。四轮 GPU 无回退、无上报溢出，导出点的 62 个字段全部有限。Studio 未测 PSNR，§15 的训练图分数不能沿用。

快速档历史匹配记录中 22/23 低于 10 s，最慢 10.221 s。当前可把 Studio 作为交互速度基线，严格基准单独保留做数值验证。详见[源码开关、复现及迁移顺序](bench/k9050_1230/STUDIO.md)、[本轮数据](bench/k9050_1230/studio.csv)和[历史样本](bench/k9050_1230/studio_history.csv)。

## 17. InstantGS Studio 成为手机端开发基线（2026-12-30）

同事提供的是最终源码快照。本仓按功能和依赖拆为 91 个工程与算法提交，从 `2b9677e2` 到 `9739f9ea`。另有 [Windows 构建入口](19_build_studio.ps1) 和 [基线核验工具](bench/k9050_1230/verify_studio.py)。各项哈希、默认开关、依赖和对照项见 [MIGRATION.md](InstantGS-Studio/MIGRATION.md)。这些提交用于审查和后续消融，尚未测量单项收益。

- 新改动落在 `instantgs/InstantGS-Studio/` 内。档位改 `entry/src/main/ets/services/StudioEngine.ets`，训练改本目录的 `app_src/` 和 `vk_igs/`，查看器改 `viewer.patch`。保留同事的相机数、双视角、SH3、三级训练、密控、软截止和首帧计时。
- 构建仍需要交付版未集成的 LoopGS 原生工程与 arm64 Ceres。用 [构建手册](InstantGS-Studio/README.md) 生成 runtime，避免改动生成副本。签名、依赖树、HAP、场景数据均未提交。
- 本机 SDK 26.0.0 编译通过。生成 runtime 的 658 个文件与交付版完全一致。在相同绝对路径下用 Git 导出的源码重建，和同事源码本机构建的两个 HAP 解包后 12 个文件均完全相同。未覆盖或重测原装应用，§16 的时间仍属原装包。
- 以后比较速度时区分首帧、训练链与单段 GPU 用时。快速档须记录实际步数和最后一级步数。严格 SH1 真机回归继续使用 §15 的独立入口，训练图 PSNR 与未参与训练视角的质量分开评价。

## 18. Studio 个人签名和 InstantMAP 思路验证（2026-12-30）

原应用同包跨签名安装报 9568332。经用户授权备份、换签和恢复，原 976 个文件的 SHA-256 全部相符，49 个模型、10 份素材恢复。已打开旧模型并新增 3 个实测模型。B005 已恢复原安装包。[本机签名构建方式](InstantGS-Studio/README.md) 对应 `f30610ca`，配置和密钥不入仓。

| 优化点 | 思路 | 真机结论 |
|---|---|---|
| IM-01 · `2ccee806` | 复用最后一次全分辨率训练绘制，记录每相机 PSNR、SSIM 和 12×16 MSE 网格 | 40 个相机均有记录。训练时诊断与最终模型分开计分。默认开启。 |
| IM-02 · `fe08f36e` | 用原目标图缓冲按分辨率常驻 40 视角，SH 相机索引扩为 6 位 | 精细档目标图上传 134 → 3 次。与 IM-01 合用，热启动两组首帧均值 28.422 → 27.770 s。默认开启。 |
| IM-03 · `65fd776a` | 从 BA 内点生成相机深度网格，多个视角一致判定前方存在矛盾时降低不透明度 | CQ2 累计触发 9736 次。留出视角未见稳定改善，默认关闭。 |
| IM-04 · `b010239f` | 用画面内第三近视角的深度与焦距约束轴尺度，同时限制滑动平均 | 测试 12 / 16 / 20 px，20 px 最接近基线。未证实有画质收益，默认关闭。 |

`0b45a948` 将默认配方应用于两档。新签名包从手机实际入口重建同一 95 帧盆栽素材，40 视角、SH3、每步两个视角、Vulkan 和原密度控制均保留。快速首次 423 步（336² 有 39 步）9.671 s，第二次 445 步（61 步）9.594 s。精细 1000 步（200 步）27.818 s。导出 PLY 的全图输入视角 PSNR 依次为 26.974、27.312、28.991 dB。

独立的 35 张训练、5 张留出实验中，基线与新默认两轮平均为 27.115 / 27.123 dB，SSIM 为 0.87454 / 0.87476。共用 40 视角位姿和稀疏几何。这段素材上未观察到明确的画质改善，不能推断其他场景的漂浮点已经解决。详见[实验方法、消融和局限](bench/im9050/EXPERIMENTS.md)与[31 轮结果](bench/im9050/results.csv)。

## 19. Studio 精细档 Vulkan 训练优化（2026-12-30）

同一台 Kirin 9050、同一段 95 帧红叶盆栽。39 轮均用 40 个训练视角、SH3、每步双视角、完整密控和 1000 步，84² / 168² / 336² 分别为 500 / 300 / 200 步。每轮 GPU 密控 26 次，峰值 12 万高斯，无训练回退和上报溢出。

| 改动 | 核心思路 | 真机观察 |
|---|---|---|
| GPU-01 · `e69123dd` | 为三档分辨率分开采样算子耗时，统计图块列表和梯度写入 | 原配方反向约 8.64 s，梯度归约与更新约 6.16 s。采样只用于诊断。 |
| GPU-02 · `591500fa` | 双视角独立暂存，每阶段共享一次屏障，每步只更新一次参数 | 980 步使用新调度，质量统计所需的 20 步仍串行处理两个视角。单开首帧均值 27.601 s。 |
| GPU-03 · `5867a39a` | 336² 的长图块列表按 64 项拆分，短列表不写中间检查点 | 阈值 128 单开为 27.882 s。组合中加入该项平均再省 0.223 s，需更多素材验证。 |
| GPU-04 · `cd97208b` | 覆盖 1–4 个图块的高斯各用独占梯度槽，余下走 FP32 原子加 | 采样中 75.2% 的图块贡献走独占槽。单开 26.919 s，单项收益最大。 |
| GPU-05 · `2ed6118e` | 只传递重建首视角梯度需要的 FP32 数据，保留 SH3 | 每高斯 128 → 80 B，单开 27.280 s。 |

`27202687` 在精细档开启 GPU-02 至 GPU-05，关闭 GPU-01 采样。个人签名包覆盖安装，从实际入口点击重建至首帧，首次 **26.097 s**、再次 **25.189 s**。两次 Vulkan 初始化分别为 0.962 / 0.074 s。快速档未改配方，本轮没有复测快速档。

同包关闭和开启组合各两轮，首帧平均 **27.916 → 25.261 s（−9.5%）**，GPU 训练段 **26.301 → 23.659 s（−10.0%）**，Vulkan 训练缓冲增加 68.9 MiB。40 张输入 PSNR 29.000 → 29.003 dB。另取未训练的 5 张插值帧，共用固定配准，统一在电脑端渲染手机导出的 SH3 PLY。插值 PSNR 27.816 → 27.806 dB，SSIM 0.88596 → 0.88599。该素材整体画质接近，未验证外插和其他场景。精细档尚未达到 10 s。

详见[实验方法、消融与复测命令](bench/gpu9050/EXPERIMENTS.md)、[39 轮真机结果](bench/gpu9050/results.csv)和[分阶段算子耗时](bench/gpu9050/trace.csv)。

## 20. Studio 336² 训练优化与步数消融（2026-12-30）

个人签名包已安装。快速档配方未改，保留精细 1000 步并新增均衡 900 步。两档均用 40 个训练视角、SH3、每步双视角、完整 GPU 密度控制和 12 万高斯上限。53 轮在同一份 95 帧红叶盆栽素材上完成，每轮 26 次 GPU 密控，无回退和上报溢出。

| 同一实验包，两轮均值 | 首帧 | 336² 阶段 | 输入 PSNR | 5 张插值 PSNR | 插值 SSIM |
|---|---:|---:|---:|---:|---:|
| 原配方 1000 步 | 25.503 s | 9.821 s | 29.014 | 27.804 | 0.88639 |
| 优化后 1000 步 | 24.947 s | 9.323 s | 28.999 | 27.827 | 0.88612 |
| 优化后 900 步 | 22.773 s | 8.440 s | 29.007 | 27.951 | 0.88734 |

- `33ca1a39` 补齐双视角时间戳和图块统计。GPU-06 / 06b / 06c（`b92d2e06`、`96ef651c`、`81a64493`）拆分反向写回、归约和颜色梯度实验，选用双像素向量化路径。GPU-07（`cd5013f6`）为 129–256 项图块采用双页共享内存排序。相同步数下 336² 耗时降 5.1%，首帧降 2.2%。
- GPU-08（`862956db`）比较 2、4、6、8 个独占梯度槽，GPU-09（`cf44676c`）特化 SH3 全激活时的梯度归约。端到端收益不足，保留原四槽方案。`3031943d` 启用 GPU-06c 和 GPU-07，正式包关闭诊断采样。
- `55c0711b` 新增均衡档。相同算子下减少 100 步再省约 2.175 s。插值 PSNR 平均增加 0.124 dB，但有两帧各下降约 0.3 dB，输入 SSIM 略降。原配方 320 步单次 9.272 s，插值 PSNR 降到 26.606 dB，未作为默认档位。
- 正式入口精细首次 **26.001 s**，再次 **24.891 s**。均衡两次 **22.663 / 22.722 s**。仅测试一段素材的输入与插值视角，未测外插及其他场景。

详见[实现、逐步消融、按帧画质与复测方法](bench/hi336/EXPERIMENTS.md)、[53 轮真机结果](bench/hi336/results.csv)及[双视角算子计时](bench/hi336/trace.csv)。

## 21. 2026-12-31 · 自适应精细档与三组人像评测

**正式包已安装，快速与均衡保留原配方。** 点「精细」后可切换「自适应训练」，默认开启。两种精细设置都是 1600 步、上限 16 万点。原手机素材的正式入口快速 9.619 秒、均衡 23.686 秒、精细关闭 45.301 秒、开启 51.946 / 50.039 秒。实测均使用 40 视角、SH3、双视角和完整密控，五次首帧均读回 SH3。

| 三组人像均值 | 首帧 s | 输入 PSNR | 留出 PSNR | 留出 SSIM |
|---|---:|---:|---:|---:|
| 均衡 900 步 | 23.53 | 24.832 | 24.223 | 0.82645 |
| 原精细 1000 步 | 25.95 | 24.685 | 24.166 | 0.82381 |
| 精细 1600 步，固定 | 46.62 | 25.297 | **24.420** | 0.83503 |
| 精细 1600 步，自适应 | 51.18 | 25.282 | 24.389 | **0.83663** |

- AD-01（`c83af80e`）用 GPU 返回的每张图误差、近期改善幅度和增加的训练次数分配双视角，保留轮训覆盖。AD-02（`ea383c60`）按 168² 进展决定高清起点。绝对阈值在原素材切换过晚，AD-04（`b062db77`）以初期进展的一半为参照，把 336² 保留在总步数的 20%–38%。
- AD-03（`bbdcaf43`）将 Vulkan 高斯池扩至 16 万，保持 12 位深度，扩展高斯 ID、密控扫描范围和查看器 SH3 加载范围。AD-05（`c119b9d7`）落地选档与开关。原素材上 2000 步自适应比 1600 步多花约 13 秒，插值 PSNR 低 0.082 dB，未选用。
- 评测工具（`0efe3dde`）从人像 004、034、037 各取 40 张训练图和 5 张留出图。手机重建，电脑从完整 PLY 渲染 336² 全图评分。主收益来自增加步数与点数。只比较同容量的开关，自适应在 15 张中有 11 张 PSNR 提高，平均却低 0.031 dB，004 第 279 帧下降 1.265 dB。重视平均 PSNR 和速度时建议关闭。尚未验证外插以及脸部单独区域。

详见[实现思路、评分口径、复测命令与本地对照页位置](bench/adaptive/EXPERIMENTS.md)、[原素材 29 轮](bench/adaptive/results.csv)、[人像 12 轮](bench/adaptive/portraits.csv)和[人像逐帧结果](bench/adaptive/views.csv)。

## 22. 2026-12-31 三档人像复测、004 归因与 PC 对照

个人签名的 InstantGS Studio 已安装。沿用 004、034、037 每组 40 帧训练、5 帧独立插值。手机维持 SH3、双视角与完整密控。统一用 gsplat 将导出的 SH3 PLY 渲染到 336²。新增的人工人脸框只用于评分，手机检测只看训练图。

- **快速**的「速度优先」采用 SP-01（`0847e77c`），最多 240 步、6.4 万点，启用 GPU02–07 和长轴限制。点击到首帧平均从 9.498 降至 6.363 秒。相对限时原档的全图 / 人脸 +0.142 / +0.381 dB，部分帧仍退化。采集与训练还未同步。
- **均衡**的「速度优先」采用 SP-02（`19060b0c`），900 步改为 320 步，仍保留 12 万点上限。平均从 23.533 降至 10.011 秒，三次有两次超过 10 秒。全图 / 人脸 −0.696 / −0.706 dB。看质量时保留默认 900 步。
- **精细**可在自适应开关下方开启「人像优化」（`1ec509f1`）。FO-01（`71d3ee95`）在 168² 和 336² 给人脸局部梯度加权，FO-03（`6c982c36`）按最近相机距离限制高斯长轴。FO-02（`1e933a04`）深度投票误删真实表面，正式选项未启用。两个开关都打开时平均 53.755 秒，较上轮 A1 全图 / 人脸 +0.178 / +0.422 dB。扣除 037 第 195 帧，人脸仅 +0.104 dB。
- 004 第 279 帧原先约 96% 的新增误差集中在画面顶部。旧模型一个高斯中心在画外、尾部遮挡帘幕。离线仅屏蔽这一点从 28.357 回到 29.674 dB。查看器有额外裁剪，此结论针对统一评分渲染。相同权重处理前后配对，限轴全图平均 +0.071 dB，不能据此认定所有漂浮点已去除。
- PC-01（`29183d8b`）固定同一组多视角相机和稀疏点跑原版。RTX 3090 的 336² 质量档达到 25.620 / 26.283 dB，领先手机精细人像 1.054 / 1.593 dB。PC 平均 48.2 万点、前期批量 8，手机平均 15.8 万点、批量 2，仍有训练预算差异。

见[实验记录与对照页路径](bench/face9050/EXPERIMENTS.md)、[逐组结果](bench/face9050/summary.csv)、[逐帧全图与人脸结果](bench/face9050/per_view.csv)。评测工具为 EV-01（`eb9b6e85`）和 EV-02（`e13780c1`）。

## 23. 2026-12-31 均衡档并行优化和预计首帧时间

**手机上怎么选**　素材预览页的卡片先显示预计秒数，再显示步数和高斯上限。快速约 10 秒，开启速度优先约 6 秒。均衡约 23 秒，开启速度优先约 10 秒。精细默认约 51 秒，加人像优化约 54 秒。快速受时间预算限制，所以保留「最多」。均衡默认仍为 900 步，10 秒对应 320 步。UI 改动 `af7f17dd`，已用个人签名包在手机上切换验证。

**哪里省了时间**　录制开始或选中均衡时后台准备 Vulkan 管线（`c4404fe3`）。完整素材就绪后，一路整理 MP4 预览，另一路估姿并准备训练输入（`12dd2ce1`），同一素材只复用一次。串行与并行对照从 10.168 降至 9.728 秒，含预览整理。训练延后扩点（`0156f4a5`），导出限制近相机高斯长轴（`3818ca6c`），320 步中将高清阶段从 64 增至 71 步（`2a50c89e`）。双路同步回读质量网格（`03a3b37e`）收益不稳定，正式配方关闭。

| 三组均值 | 点击到首帧 s | 原始帧就绪到首帧 s | 留出全图 / 人脸 PSNR dB |
|---|---:|---:|---:|
| 320 步已有视频，原版 → 新版 | 10.019 → 9.721 | — | 23.515 / 23.971 → 23.586 / 24.160 |
| 320 步新拍回放，新版两轮 | 9.357 | 9.782 | 23.588 / 24.063 |
| 900 步已有视频，原版 → 新版 | 23.787 → 23.033 | — | 24.261 / 24.502 → 24.278 / 24.606 |
| 900 步新拍回放，新版 | 22.788 | 23.194 | 24.288 / 24.612 |

40 视角、SH3、每步双视角、完整密控、12 万点上限不变。新拍回放调用手机预览整理和训练，未计实时录制、停录排空及选档等待。320 步两轮点击后 6/6 次在 10 秒内，含整理 4/6 次，037 均值 10.220 秒。已有视频 037 点击后 10.114 秒。现场采集帧率和温升尚待实拍验证。

真机共跑 84 次，PC 统一渲染手机 PLY，在每组 5 张独立留出帧上计算全图及人脸框 PSNR。见[完整实验、计时定义与本地对照页](bench/balanced9050/EXPERIMENTS.md)、[逐次计时与配方](bench/balanced9050/balanced.csv)、[逐帧画质](bench/balanced9050/views.csv)。复核与对照工具为 `1b42ea85`。

## 24. 2026-12-31 均衡档 336² 阶段的反向、排序和归约

继续用 004、034、037，每组固定 40 个训练视角和 5 个独立留出帧。保持 SH3、每步双视角、完整 GPU 密控、12 万点上限和原有分辨率步数。K9050 上共 82 次训练，其中 16 次采 GPU 时间戳。PC 统一渲染手机导出的模型，计算全图和人脸框 PSNR。下面取关闭诊断的本轮基线和最终版复测。

| 均衡 | 336² 秒 | 点击至首帧秒 | 全图 PSNR dB | 人脸 PSNR dB |
|---|---:|---:|---:|---:|
| 速度优先 320 步 | 3.524 → 3.293 | 9.345 → 9.060 | 23.593 → 23.590 | 24.052 → 24.077 |
| 默认 900 步 | 8.458 → 7.965 | 22.823 → 22.288 | 24.277 → 24.308 | 24.501 → 24.505 |

- **启用** GPU-10（`23969475`、`7697ce42`）及 GPU-14（`b5216dfd`）。把 129–256 项的图块分到只需两页排序键的管线，在第二视角归约中展开 SH3 的 9 组向量更新。正式配方与预热一起更新（`21a30a1e`）。320 步的诊断中，独立排序平均 4.437 → 2.505 ms / 步，归约与更新 11.710 → 10.303 ms / 步。
- **保持关闭** GPU-11 投影或索引预取（`05be5b24`）、GPU-12 四槽归约展开（`6807db79`）、GPU-13 单像素反向分支（`f73d5d91`）。前后两种反向尝试耗时增加，四槽归约的局部收益没有稳定传递至首帧。反向仍约 15 ms / 步，是下一轮重点。
- **限制**　测试回放了新拍后的整理和重建。含整理的 320 步平均 9.468 秒，最慢 037 为 9.841 秒，不含真实相机停录排空及手动选档。900 步 004 第 279 帧人脸下降 0.256 dB，整体均值接近不能代表每帧都不变。

见[实验设计、各项消融和本机对照页](bench/hdstage/EXPERIMENTS.md)、[82 次手机记录](bench/hdstage/hdstage.csv)及 [410 条逐帧评分](bench/hdstage/views.csv)。校验与对照工具为 `901954e1`。手机已安装个人签名正式包。

## 25. 2026-12-31 反向光栅冲突与并行策略复测

[实验思路和按场景对照](bench/backward9050/EXPERIMENTS.md) · [逐次训练](bench/backward9050/backward.csv) · [逐帧人脸与全图](bench/backward9050/views.csv) · [命中和冲突](bench/backward9050/samples.csv)

- 在 Kirin 9050 / Maleoon 955 上完成 83 次训练，57 次关闭诊断计时。沿用 004、034、037 各 40 张输入和 5 张固定留出图，SH3、每步双视角、完整密控 26 次、12 万点上限不变。手机训练，PC 统一渲染并按固定框打分。
- GPU-15（`2c291825`）读取 45 份眼快照。约 901 万个有效条目平均命中 17.36 个像素、12.68 条通道。约 40% 的图块写回走原子加，按每 32 个派发任务分组，42.12% 的共享写回与同组已有写回同址。未直接测到硬件等待周期。三倍梯度交换、三倍同址原子加令每步反向由 15.108 ms 分别升至 15.573、20.496 ms。
- GPU-16 至 21 分别测试交错派发、九路并行写回、混合槽、单项索引预读、原生求和和四子组。037 同窗口重复率从 40.46% 降至 2.41% 后反向反而更慢。GPU-22 五槽首测快，复测 320 步高清慢 19 ms，人脸低 0.122 dB。900 步高清只快 5 ms，含整理慢 11 ms。037 第 195 帧加入人脸回归检查。
- 正式包保留 GPU-06 双像素四槽、GPU-10 排序和 GPU-14 更新，未调整其他档位。原 93 个训练着色器字节码一致。以下为无诊断、最终配置的三组均值。采用新拍流程真机回放，含整理时间未计相机停录排空，首帧不含提前 2.2 秒的预热。签名包已安装，原 66 个模型和 10 份素材保持不变。

| 均衡档 | 高清阶段秒 | 点击至首帧秒 | 含整理秒 | 留出全图 dB | 留出人脸 dB |
|---|---:|---:|---:|---:|---:|
| 速度优先 320 步 | 3.282 | 9.076 | 9.508 | 23.592 | 24.118 |
| 默认 900 步 | 7.953 | 22.311 | 22.712 | 24.303 | 24.509 |

## 26. 2026-12-31 固定 336² 反向输入，优化子组归约

[设计、逐项消融及逐场景结果](bench/replay9050/EXPERIMENTS.md) · [按快照计时](bench/replay9050/profiles.csv) · [梯度校验](bench/replay9050/gradients.csv) · [60 次训练](bench/replay9050/runs.csv) · [300 条逐帧评分](bench/replay9050/views.csv)

- GPU-23（`c48af0ef`）在两眼投影、排序、命中掩码、检查点和梯度输入保持不变时，轮换回放反向内核。36 份快照、去预热后 3,870 次计时。最终一批 9 份快照中，原版双视角反向 15.151 ms。读取与遍历、梯度计算、子组归约和写回分别估计为 5.293、1.095、6.916、1.758 ms。这些是相邻探针的边际差值，不能解释为硬件等待周期。
- GPU-24 至 29 比较旋转编号、显式索引、布尔选择、位反转、四通道交换和连续读取。GPU-27（`3d840179`）把交换分量最多的两级移到相邻通道，降至 12.106 ms。GPU-30（`34b6e197`）再用重复的部分和合并第九路梯度的最后一次交换和写回，降至 11.206 ms。所有完整内核累计 216 次梯度检查均无槽标志不符，GPU-30 最大相对 L2 为 4.850×10⁻⁸。
- 均衡两档启用 GPU-30 并同步预热（`99e7ff02`）。40 视角、SH3、每步双视角、四槽 FP32 梯度、26 次完整密控、12 万点上限和训练步数不变。未改快速和精细档。三组 004、034、037 各留出 5 帧，手机训练，PC 统一渲染并按固定人脸框打分。下表为关闭诊断的基线 → 最终配置复测，以三组均值计算。

| 均衡档 | 高清阶段秒 | 点击至首帧秒 | 含整理秒 | 全图 PSNR dB | 人脸 PSNR dB |
|---|---:|---:|---:|---:|---:|
| 速度优先 320 步 | 3.326 → 2.929 | 9.143 → 8.706 | 9.574 → 9.115 | 23.581 → 23.592 | 24.030 → 24.027 |
| 默认 900 步 | 7.955 → 7.042 | 22.239 → 21.338 | 22.660 → 21.761 | 24.297 → 24.292 | 24.556 → 24.646 |

首帧分别省 0.437 / 0.900 秒。同包试验和最终复测都提速，900 步人脸平均差值为 −0.018 / +0.089 dB，方向有波动。320 步最终复测中，034 第 86 帧人脸下降 0.236 dB。320 步含整理最慢 9.658 秒，未计提前 2.2 秒预热、真实相机停录排空和人工操作。已安装个人签名正式包，原图库 66 个模型和 10 份素材 ID 均匹配。

## 27. 2026-12-31 将位反转和末级合并扩展到 168²

[原理、测量方法、逐场景复测](bench/mid168/EXPERIMENTS.md) · [回放分解](bench/mid168/profiles.csv) · [54 次训练](bench/mid168/runs.csv) · [配对变化](bench/mid168/deltas.csv) · [270 条逐帧评分](bench/mid168/views.csv)

- GPU-31（`632e349d`）为原有逐像素内核增加 168² 回放。固定每段末步的两眼投影、命中掩码、排序、检查点和梯度，共 36 份快照、2,826 次有效计时。320 / 900 步原版的归约开销估计为 3.450 / 3.624 ms，约占双视角反向的 45%。读取与遍历约占 32%。这两项为探针差值，包含控制流和依赖。
- GPU-32（`9f2eea47`）反转通道编号，GPU-33（`dacb6527`）合并第九路梯度的末级交换和写回。GPU-34（`141597d7`）再复用双像素向量计算，保留 168² 原有图块和检查点参数。同输入下，320 / 900 步双视角反向从 7.748 / 8.100 降至 5.635 / 5.897 ms，减少 27.28% / 27.20%。162 次梯度校验均无槽标志差异，最大相对 L2 小于 10⁻⁶。
- 均衡两档已启用 GPU-34（`c079027f`）。40 视角、SH3、每步双视角、完整密控 26 次、FP32 梯度、12 万点上限与步数不变。快速和精细档未改。手机训练，PC 统一渲染 PLY 后按相同的全图和固定人脸框计算 PSNR。004、034、037 每组 5 帧留出，320 步每场景配对 3 轮，900 步配对 2 轮。以下为各轮等权平均。

| 均衡档 | 168² 阶段秒 | 点击至首帧秒 | 含整理秒 | 全图 PSNR dB | 人脸 PSNR dB |
|---|---:|---:|---:|---:|---:|
| 速度优先 320 步 | 2.973 → 2.592 | 8.773 → 8.377 | 9.202 → 8.808 | 23.582 → 23.587 | 24.047 → 24.089 |
| 默认 900 步 | 7.304 → 6.380 | 21.446 → 20.461 | 21.880 → 20.885 | 24.298 → 24.287 | 24.592 → 24.582 |

15 组配对的 168² 阶段和首帧都缩短，首帧平均省 0.396 / 0.986 秒。900 步 034 第 246 帧人脸连续两轮低 0.300 / 0.245 dB，继续跟踪。037 第 252 帧两轮分别 −0.532 和 +0.359 dB，波动较大。测试未计提前 2.2 秒预热、真实相机停录排空和手动操作。复核程序及数据见 `4818ad6b`。个人签名正式包已安装，原 66 个模型与 10 份素材 ID 均匹配。

## 28. 2026-12-31 将线程映射、梯度归约和双像素向量化扩展到 84²

[测量方法、逐项对照和逐帧分析](bench/low84/EXPERIMENTS.md) · [回放分解](bench/low84/profiles.csv) · [57 次运行](bench/low84/runs.csv) · [配对变化](bench/low84/deltas.csv) · [285 条逐帧评分](bench/low84/views.csv)

- GPU-35（`43184305`）冻结两个视角的投影、命中掩码、排序、检查点和梯度，在 84² 前中后各采一份快照。按 11×11 图块覆盖完整 84×84 图像，额外核对 21 个边缘图块。两档三场景共 18 份快照、2,178 次有效计时。探针估计梯度归约占双视角反向的 44%–45%，读取和遍历约占 32%。
- GPU-36（`4188c328`）反转通道编号的低五位，GPU-37（`34b6694b`）合并第九路梯度的末级交换和写回，GPU-38（`f1cbdfc6`）再向量化每条通道负责的两个像素。320 / 900 步固定输入的双视角反向从 4.174 / 3.986 降至 3.063 / 2.928 ms，约省 26.6%。126 次梯度检查均无槽标志差异，最大相对 L2 小于 5.3×10⁻⁷。
- 均衡两档启用 GPU-38 并同步预热（`e07c3465`）。保留 40 视角、SH3、双视角、完整密控 26 次、FP32 梯度和 12 万点上限。168² 保持 GPU-34，336² 保持 GPU-30。快速和精细档未改。手机估姿、训练和首帧计时，PC 用 gsplat 统一渲染手机 PLY。004、034、037 各 5 帧留出，每个步数每个场景配对三轮，取等权平均。

| 均衡档 | 84² 阶段秒 | 点击至首帧秒 | 含整理秒 | 全图 PSNR dB | 人脸 PSNR dB |
|---|---:|---:|---:|---:|---:|
| 速度优先 320 步 | 1.715 → 1.555 | 8.332 → 8.139 | 8.757 → 8.564 | 23.589 → 23.578 | 24.058 → 24.046 |
| 默认 900 步 | 5.795 → 5.210 | 20.471 → 19.898 | 20.896 → 20.324 | 24.300 → 24.300 | 24.581 → 24.567 |

18 组配对的 84² 阶段和首帧均缩短，首帧分别省 193 / 573 ms。320 步 034 第 246 帧人脸连续三轮下降，均值 −0.167 dB。900 步 037 第 252 帧人脸分别为 −0.182、−0.886、+0.354 dB。两轮同时测 GPU-37 和 GPU-38 的对照中，退回 GPU-37 未表现出稳定的平均画质收益。测试未计提前 2.2 秒预热、真实相机停录排空和手动操作。复核程序及数据见 `057855b9`。已安装个人签名正式包，原图库 66 个模型和 10 份素材 ID 均匹配。

## 29. 2026-12-31 前向光栅、排序与精细档 432²

[逐算子和逐场景实测](bench/raster9050/EXPERIMENTS.md) · [555 行算子累计](bench/raster9050/operators.csv) · [75 次运行](bench/raster9050/runs.csv) · [逐帧 336²](bench/raster9050/views.csv) · [逐帧 432²](bench/raster9050/detail432.csv)

### 均衡两档

GPU-39（`bd0f9e98`）按步记录 84²、168²、336² 每个算子的 Vulkan 时间戳，诊断之外关闭。以 900 步为例，三个阶段前向累计分别为 942 / 962 / 1746 ms，独立排序为 757 / 1133 / 398 ms。反向光栅仍是总耗时最大的单类算子，合计 4.75 秒。前向和排序先处理各自最耗时的阶段。

- GPU-40（`3be99d68`）把 168² 短列表放进前向排序，独立排序虽省 283 ms，前向却多用 248 ms。真机首帧只省 100 ms，人脸平均低 0.119 dB，未启用。
- GPU-41（`4255d831`）用现有命中掩码的最高有效位求末次命中，按 32 项检查循环退出，逐像素停止条件不变。336² 前向 1745.58 → 1513.54 ms。
- GPU-42（`a4c16a9e`）把 168² 非空且至多 256 项的列表交给独立归并内核，按已排序前缀提前结束，保留原长列表路径。168² 排序 1132.57 → 865.66 ms，前向持平。
- 正式配置（`e1c453c7`）同步两档和预热。下表是同包两轮换序，每档 6 对，时间从点击至首帧。另用相同正式预热选择的隔离包各跑三组，均值 8.124 / 19.205 秒，界面预估改为 8 / 20 秒。

| 均衡档 | 点击至首帧秒 | 含整理秒 | 全图 PSNR dB | 人脸 PSNR dB |
|---|---:|---:|---:|---:|
| 速度优先 320 步 | 8.205 → 7.920 | 8.634 → 8.349 | 23.579 → 23.572 | 24.083 → 24.065 |
| 默认 900 步 | 19.864 → 19.290 | 20.282 → 19.708 | 24.299 → 24.301 | 24.541 → 24.559 |

40 视角、SH3、双视角、完整 26 次密控及步数均不变。12 对首帧全部缩短。037 第 195 帧人脸四次对照均下降，最差 −0.888 dB。均衡提前 2.2 秒预热，不计入表中时间。训练和首帧由手机完成，PC 统一渲染手机 PLY，使用 004、034、037 各 5 张留出图和固定人脸框评分。

### 精细档

GPU-43（`31fee296`）把末段扩展到 432²，直接从 1008² 原图采样，调整相机尺度、图块调度、缓冲和质量网格。前两段仍为 84² 和 168²，保持 1600 步自适应训练与 16 万点上限。像素增加 65.3%，训练 Vulkan 缓冲多用约 68.1 MiB。下表在相同 432² 参考图上评分。

| 开关 | 首帧秒 | 全图 dB | 人脸 dB |
|---|---:|---:|---:|
| 默认 336² | 50.670 | 24.097 | 24.343 |
| 仅提高分辨率的实验版 | 55.958 | 24.005 | 23.911 |
| 高清训练 432²，导出限轴 | 56.059 | 24.217 | 24.314 |
| 336² 人像优化 | 53.954 | 24.169 | 24.314 |
| 432² 高清训练与人像优化 | 58.943 | 24.241 | 24.331 |

单独提高分辨率会放大局部问题。正式版（`f74706f6`）保留 336² 默认值，提供「高清训练 · 432²」开关，开启时限制近景大高斯轴长。人像优化仍需单独开启。两档都开人像优化时，提高分辨率平均多用 4.989 秒，432² 留出全图和人脸分别增加 0.072 / 0.017 dB，034 人脸仍下降 0.063 dB。精细每项每场景仅一次，高清步数随收敛情况变化。原图不完整时回落到 336²。

汇总与两种尺寸的本地对照页见 `3f4fe5f6`。已安装个人签名正式包，在手机上核对开关时间提示并复位。原图库 67 个模型和 10 份素材 ID 全部一致。

## 30. 2026-12-31 固定输入回放归约与 Adam，精细档增加 480² 和 19.2 万点

[完整实验和判断](bench/adam9050/EXPERIMENTS.md) · [111 次手机训练](bench/adam9050/runs.csv) · [逐图结果](bench/adam9050/views.csv) · [角度抽样](bench/adam9050/coverage.csv)

三组人像 004、034、037，每组固定 40 个输入视角，另留 5 个视角。手机 Vulkan 训练和首帧计时，PC 在相同留出相机渲染手机 PLY。首帧不含录制、预览素材准备和冷启动等待。以下 PSNR 用 336² 画布，每组等权。

| 档位 | 首帧 s | 全图 dB | 人脸 dB |
|---|---:|---:|---:|
| 均衡速度优先 320 步，旧 → 新 | 7.859 → 7.786 | 23.5817 → 23.5934 | 24.0088 → 24.0392 |
| 均衡 900 步，旧 → 新 | 19.233 → 18.795 | 24.3056 → 24.3057 | 24.6558 → 24.6377 |
| 精细人像 1,600 步，432² / 16 万 → 480² / 19.2 万 | 59.352 → 68.640 | 24.5166 → 24.5415 | 24.5042 → 24.5411 |

### 默认启用与保留对照

- **GPU-44 / 45 / 47**（`b496eaac`、`bbbda94f`、`dfb67608`、`4c059d11`）。固定双视角投影、梯度、参数和一二阶矩后，336² 的归约探针约 1.08 ms，带完整更新约 3.92 ms。按生效阶数专用化第二眼内核，SH3 在分支合流后共用 Adam。实测组合内核在 84² / 168² / 336² 的采样步分别省 12.0%～17.6% / 13.1%～13.9% / 6.9%。候选有少数位差，完整恢复检查均通过。均衡两档启用并同步预热（`db14940f`）。900 步三个场景都变快，034 第 86 帧脸部仍降 0.379 dB。320 步收益较小，004 慢 16 ms。
- **GPU-46**（`d37ea7c5`）。固定 GPU-45 测最高阶。900 步从 SH3 降到 SH2 / SH1 省 0.410 / 1.423 秒，人脸下降 0.239 / 0.442 dB。快速预览 SH1 换序两轮平均只省 40 ms，人脸降 0.332 dB。正式版均保留 SH3。
- **GPU-48 / 49**（`366a0a40`、`9dd9edd0`、`bab5215e`、`f5712211`）。精细档选「高清训练」后可打开「增强细节 · 480²」，建议同时开人像优化。直接从 1008² 原图面积采样，查看器同步放宽 SH3 限制。若原图不全，训练分辨率回落 336²。另在 480² 同尺度评测，单独增点人脸下降 0.097 dB，联合方案全图和人脸增加 0.055 / 0.036 dB，037 人脸仍降 0.024 dB。原 336² 默认值与 432² 选项保留。
- **半透明与漂浮**。同为 320 步，最后 32 步低学习率细化和颜色调整使全图 / 人脸下降 0.082 / 0.084 dB。训练中稀疏深度约束降低部分背景深度混杂，却增加低覆盖。均不默认启用。优先在种子和增密时检查多视角支持，保留低覆盖区域的补点机会，再试带几何约束的局部细化。尚未测额外独立后处理。

### 选帧与在线初始化

录制上限 120 帧，按有效位姿、时间和清晰度选至多 40 帧。对已注册的 40 帧拟合轨迹中心，按 2° 间隔模拟后保留 32 / 33 / 33 帧（`459cb0b8`），没有增大三组留出最近角的各组最大值。没有改默认选帧，也没有把该模拟当作手机降帧提速。固定步数的双视角渲染次数不变，需配合收敛省步验证。

当前包的位姿后端是 `ar_sfm + ar_prior_schur`，借鉴 InstantMAP 的 IM-01 / 02 做质量统计和目标图常驻。Y 组原生前端均值约 235 ms，和素材编码并行。已有立体匹配将稀疏地标扩成 4.4 万初始高斯。推荐先在 PC 研究中验证用可靠深度替换部分种子能否减少到达同等画质所需步数。Depth Pro 2 H+ 受端侧推理、跨帧尺度与科研许可限制。若后续做在线版，缓存相机局部深度，按三角化锚点做尺度校正，最终位姿确定后再融合，低置信度回退原方法。

结果与校验脚本见 `d45c8dd7`。个人签名正式包已装回，验证了时间和点数开关并复位。测试目录已清理，原 67 个模型和 10 份素材的 ID 不变。

## 31. 2026-12-31 角度预算与 PC 稠密点云初始化（GPU-50 至 GPU-59）

**选择均衡档后可开启「按视角减步 · 试验」。** 默认关闭，与「速度优先」互斥。用 40 个位姿最小二乘拟合拍摄中心，按 2° 间距估算有效视角数。将 900 × 有效视角数 / 40 四舍五入到 20 的倍数，最低 720 步。全部 40 张图都提供训练梯度。相机数不足 40 或轨迹退化回退到 900。无需 PC 或深度模型。

三组人像各做 22 次手机重建。始终保留 40 帧估姿、SH3、双视角、完整密控和 4.4 万初始点。下表为手机预热后点击至首帧，PC 以导出 PLY 渲染 15 个留出视角，分数单位为 dB。基准与普通 500 步合并两轮换序复测。深度方案的手机时间另需加 PC 估深、融合和传输。

| 配方 | 首帧 s | 全图 | 人脸 |
|---|---:|---:|---:|
| 900 步默认 | 18.866 | 24.297 | 24.609 |
| 900 步，硬筛帧 | 19.010 | 23.740 | 24.498 |
| 根据 2° 选帧并减步 | 15.872 | 23.668 | 24.368 |
| 按视角减步，保留全部训练图 | 15.747 | 24.203 | 24.617 |
| 500 步，原初始化 | 11.156 | 23.949 | 24.099 |
| 500 步，纯 PC 深度 | 11.308 | 22.627 | 24.160 |
| 500 步，混合初始化，高清 180 步 | 12.299 | 24.197 | 24.245 |

- GPU-50、51、55、56、59 依次验证角度抽帧、预算和收敛、分阶段恢复、全视角对照。004、034、037 的角度计数为 32、33、33，得到 720、740、740 步。固定步数时抽帧不减少双视角渲染次数，037 第 32 帧人脸相比两轮基准均值损失 4.57 dB。保留全视角后该图仍低 0.90 dB，004 人脸场景均值低 0.28 dB。未将新方案设为默认，收敛检查也未触发额外减步。
- GPU-52 至 54 在 PC 用 40 张训练图联合估深，以手机 SfM 稀疏地标和窗口重叠校正尺度，生成 19.4 万至 25.0 万个候选点，验证纯深度与一半立体一半深度两种初始化。RTX 3090 每组另需约 18.9 秒估深和融合。H+ 权重限非商业科研。GPU-57、58 将高清步数从 100 调为 180 并测试人脸加权。混合方案全图接近 900 步，人脸仍有差距，未达到 10 秒目标。
- [完整实验、各提交与复核命令](bench/depth9050/EXPERIMENTS.md) · [66 次真机记录](bench/depth9050/runs.csv) · [330 条逐图分数](bench/depth9050/views.csv)。已装回个人签名版，验证三个均衡状态的时间提示，复位到 900 步。原 67 个模型和 10 份素材的 ID 未变。

## 32. 2026-12-31 均衡档提前训练 84²、168²，按最终位姿修正高斯

**体验入口**　在拍摄页打开「边拍边算 · 均衡试验」，约 10 秒匀速环绕。采满 40 帧且位姿、运动和存储条件满足时自动重建。连续两个至少 800 ms 窗口低于 25 FPS 会停掉提前训练。默认关闭，仅对该次拍摄生效，原有素材和默认档位保留。

**方案**　GPU-60 在采集到 12、24、32 帧时增量更新训练输入。GPU-61 用重叠相机估计相似变换，修正高斯中心、方向和尺度。GPU-62 从新增视角生成立体匹配点，替换低透明度槽位。GPU-63 接入拍摄页和预览保护，GPU-64 隔离回放与取景计数。每次保留最终 40 视角、SH3、双视角、完整密控和 12 万点上限。600 步分为 84² × 300、168² × 180、336² × 120。末帧前已完成 300 + 42 至 71 步，高清全部等最终位姿。

| 600 步，同开取景 | 拍后训练秒 | 提前训练秒 | 拍后全图 / 人脸 dB | 提前全图 / 人脸 dB | 提前训练取景 FPS |
|---|---:|---:|---:|---:|---:|
| 004 | 14.261 | 9.356 | 25.384 / 24.232 | 24.611 / 23.778 | 29.87 |
| 034 | 13.249 | 8.495 | 21.925 / 23.287 | 21.113 / 22.970 | 29.76 |
| 037 | 14.543 | 9.899 | 24.825 / 25.491 | 24.279 / 25.278 | 29.85 |
| 均值 | 14.018 | 9.250 | 24.045 / 24.337 | 23.334 / 24.009 | 29.83 |

- 同步数平均节省 34.0%。720 步提前训练加修正及补点平均 11.592 秒，尚未达到 10 秒。仅修正位姿对晚到表面帮助有限，720 步补点使全图再提高 1.628 dB。普通 900 步本轮平均 19.480 秒、24.289 / 24.531 dB。720、900 步对照没有开现场取景。
- 004 第 279 帧相比同为 600 步的拍后训练低 2.997 / 2.318 dB。建议下一轮优先给晚到且访问不足的相机分配训练次数。当前不替换默认均衡。
- 时间从原素材计划末帧到模型首帧，包含关闭取景、视频整理、最终估姿、训练收尾和打开模型。每组 40 张训练图、5 张独立留出图，手机训练，PC 用 gsplat 统一渲染 336²。现场仅短时取景计数，未录制或保存现场画面。没有测到现场录制排空和持续热负载，037 距 10 秒仅 101 ms。
- [改动、提交、计时口径与复核](bench/stream9050/EXPERIMENTS.md) · [27 次真机训练](bench/stream9050/runs.csv) · [135 条留出评分](bench/stream9050/views.csv) · [54 次前端更新](bench/stream9050/updates.csv)。已装回个人签名版，清理手机测试目录，原图库 77 项 ID 一致。

## 33. 2026-12-31 边拍边算按视角累计访问次数调度（GPU-65 至 GPU-69）

拍摄页的「边拍边算 · 均衡试验」仍默认关闭。启用时维持 40 视角、600 步、SH3、双视角、完整密控和 12 万点上限。84² 和 168² 共 480 步，每两步有四个训练视角，其中一个优先分给当前累计训练次数最少的相机。336² 的 120 步保留六轮完整遍历。相机标识按原始帧文件名映射，当前批次始终只用已到达的图。

下表基准为本轮复测的原边拍边算 600 步。每组人像有 5 个独立留出视角，后段指其中最后两个。三组原素材按时间戳在手机回放，现场只开取景计数，未录制或保存现场画面。手机训练并导出 PLY，PC 用固定相机和人脸框渲染 336² 评分。

| 场景 | 原调度 → 新调度秒 | 新全图 dB | 新人脸 dB | 后段全图变化 dB | 后段人脸变化 dB | 新取景 FPS |
|---|---:|---:|---:|---:|---:|---:|
| 004 | 9.434 → 9.298 | 24.930 | 23.909 | +0.777 | +0.266 | 29.86 |
| 034 | 8.382 → 8.533 | 20.957 | 23.047 | −0.060 | +0.348 | 29.86 |
| 037 | 9.949 → 10.018 | 24.268 | 25.347 | +0.175 | +0.481 | 29.85 |
| 均值 | 9.255 → 9.283 | 23.385 | 24.101 | +0.297 | +0.365 | 29.86 |

- 末 8 张训练图的平均访问次数从 10.58 增至 15.33。全部留出图的全图 / 人脸 PSNR +0.052 / +0.111 dB，最前两张平均 −0.137 / −0.026 dB。004 第 279 帧全图 +1.292 dB，034 第 191 帧人脸 +0.356 dB、全图 −0.289 dB。更激进的重排能提高后段均值，但整体画质下降。
- 等待从回放末帧到模型首帧，平均多 28 ms。037 超过目标 18 ms。两种调度各三段取景，超过 50 / 67 / 100 ms 的次数都为 3 / 1 / 0。仍保留低帧率保护，尚未验证现场录制全链路。
- GPU-65 低中分辨率动态分配，GPU-66 高清访问下限，GPU-67 中段让出后保留下一次训练，GPU-68 共享线程池同步修复，GPU-69 接入选定配方。034 一次无取景回放超时，重跑通过，根因未确认。详见[逐项改动与复核](bench/stream9050/visits/EXPERIMENTS.md)、[33 次有效结果](bench/stream9050/visits/quality.csv)、[逐视角计数](bench/stream9050/visits/visits.csv)和[165 条评分](bench/stream9050/visits/views.csv)。

## 34. 2026-12-31 停拍并行与三组人像复测（GPU-70 至 GPU-77）

正式录制原本就允许相机后台释放资源，同时整理视频和估计最终位姿。旧测试等待完整关闭取景，平均 578 ms。改成正式停拍路径后，空保存队列约 5 ms 返回。此时 GPU 还在用已有视角训练，首帧只快了约 0.1 秒。这部分用于校正测试口径。

本轮同时停止相机和临时估姿，让 GPU 继续训练时由 CPU 准备下一批相机图像及补点。第 10 帧尝试开训，失败回到第 12 帧。全部视角到齐后，低中分辨率剩余训练的动态分配比例由 25% 调至 40%。保持 40 视角、600 步、SH3、双视角、完整密控和高清六轮。普通均衡 900 步不变，「边拍边算 · 均衡试验」仍默认关闭。

同一拍摄控制器和真实取景下的 P → Q，时间从原素材计划末帧到模型首帧。手机负责重建，PC 用统一相机与固定人脸框对每组 5 张未参与训练的视角计算 PSNR。

| 场景 | 等待（秒） | 全图（dB） | 人脸（dB） | 后段人脸（dB） | 取景 FPS |
|---|---:|---:|---:|---:|---:|
| 004 | 9.393 → 8.702 | 25.087 → 24.942 | 23.892 → 23.844 | 25.445 → 25.372 | 29.86 → 29.86 |
| 034 | 8.685 → 8.153 | 21.083 → 21.121 | 23.123 → 22.823 | 24.940 → 24.854 | 29.74 → 29.74 |
| 037 | 10.081 → 9.596 | 24.319 → 24.152 | 25.385 → 25.215 | 26.296 → 25.550 | 29.83 → 29.74 |
| 平均 | 9.386 → 8.817 | 23.496 → 23.405 | 24.133 → 23.961 | 25.560 → 25.259 | 29.81 → 29.78 |

- 等待平均减少 569 ms，超过 50 / 67 / 100 ms 的预览间隔次数合计从 4 / 3 / 0 变为 3 / 2 / 0。后段人脸平均下降 0.301 dB，037 第 195 帧下降 0.938 dB。12 次短时取景只统计计数和耗时，未录制或训练现场画面。现场写盘和真实排队耗时仍需验证。
- 装机配方在 Q 上再加临时文件清理并行。无取景两轮复测，最终估姿启动从末帧后 86.3 提前到 15.8 ms。首帧平均少 40.5 ms，换序后收益不稳定。004、034、037 的最终配方平均分别为 8.694、8.003、9.427 秒，三组全图 / 人脸 23.357 / 23.981 dB。
- 详见[逐项提交、复核方法与选择理由](bench/stream9050/stop/EXPERIMENTS.md)、[48 次时间线](bench/stream9050/stop/timeline.csv)、[144 次相机更新](bench/stream9050/stop/batches.csv)和[240 条评分](bench/stream9050/stop/views.csv)。已装回个人签名版，原图库 77 项 ID 匹配。

## 35. 2027-01-01 336² 归约提速与末段访问缺口补偿

保持 40 视角、600 步、SH3、双视角和完整密控。GPU-80 合并反向光栅第九路梯度的一次子组交换，三组反向平均省 79 ms。GPU-82、83 在相机到齐时先预测剩余配对，再补偿末 8 张与末 16 张中访问不足的相机。GPU-85 接入边拍边算试验，目标分别为累计 14 和 17 次，最后两轮不调换。普通均衡 900 步、快速和精细保持不变。

以下是装机配方与基线各两轮的均值，手机按素材时间戳回放，未开相机。每组 5 张独立留出图，后段取最后 2 张，PC 统一渲染手机 PLY 评分。

| 场景 | 等待（秒） | 全图（dB） | 人脸（dB） | 后段人脸（dB） |
|---|---:|---:|---:|---:|
| 004 | 8.601 → 8.441 | 24.816 → 24.758 | 23.785 → 23.799 | 25.213 → 25.449 |
| 034 | 8.058 → 7.729 | 20.966 → 21.024 | 22.757 → 22.721 | 24.598 → 24.765 |
| 037 | 9.498 → 9.209 | 24.103 → 24.192 | 25.187 → 25.349 | 25.710 → 26.016 |
| 平均 | 8.719 → 8.460 | 23.295 → 23.325 | 23.909 → 23.956 | 25.174 → 25.410 |

- 037 的第 195、252 帧人脸分别提高 0.367、0.246 dB。相对只合并交换，补偿带来的 037 后段增幅仅 0.045 dB，未能分离训练波动。只有 034 两次都在 8 秒以内。
- GPU-81、84 放宽可见性判定只保留实验开关。六次真实取景对照测的是基线和候选 A，等待 8.947 → 8.441 秒，预览 29.81 → 29.85 FPS，但超过 67 ms 的间隔从 0 增至 2 次，037 后段人脸下降 0.627 dB。弃用 A 后追加两轮回放，未再取景。现场画面未录制、保存或回传。
- [完整实验、取景数据与复核方法](bench/stream9050/hd600/EXPERIMENTS.md) · [81 次训练](bench/stream9050/hd600/quality.csv) · [逐帧评分](bench/stream9050/hd600/views.csv) · [逐视角调度](bench/stream9050/hd600/visits.csv)。已装回个人签名版，原图库 77 项 ID 匹配。
