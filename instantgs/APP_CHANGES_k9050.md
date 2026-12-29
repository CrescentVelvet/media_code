# InstantGS 手机端改动记录（Kirin 9050）

> 2026-12-29。设备：Kirin 9050（Maleoon 955，HMS 包名 `com.loopgs.b005bench`，序列号 `9BH0226B24000407`）。本文件记录 InstantGS Lite 复用现有 HarmonyOS 应用后的端侧实现、排障和验证。FineSplat B005 的记录仍在 [finesplat/APP_CHANGES_k9050.md](../finesplat/APP_CHANGES_k9050.md)。

## 1. 本轮目标

1. 把 InstantGS 单场景优化接进现有手机应用，作为独立实验入口，保留 B005 原链路。
2. 解决查看模型时出现大量散点、画面不清晰的问题。
3. 给查看器增加拍摄视角范围约束，避免转到没有拍到的区域。
4. 在 30 视图输入下验证重建耗时和查看流畅度，确保端侧优化方向正确。

## 2. 散点原因判断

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

## 4. 实测结果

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

本仓：

- `instantgs/app_src/instantgs_mobile.cpp`
- `instantgs/app_src/instantgs_mobile.h`
- `instantgs/app_src/harmony_entry.patch`
- `instantgs/18_replay_mobile.ps1`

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
  -TimeoutSec 100
```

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
