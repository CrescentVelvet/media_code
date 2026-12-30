# InstantGS 手机端 Vulkan 训练后端交接文档（Kirin 9050）

> 2026-12-30 起手机端开发使用 [InstantGS Studio](InstantGS-Studio/README.md)。本文保留 Lite / 严格 SH1 的历史交接流程。不要把本文的补丁、构建脚本或安装命令用于 Studio。

> 交接基线：`b13fd6c7 instantgs: Vulkan compute 训练后端初稿与诊断`  
> 设备：Kirin 9050（Maleoon 955 GPU，HMS 包名 `com.loopgs.b005bench`，测试序列号 `9BH0226B24000407`）  
> 目标：把 InstantGS 端侧训练的投影、8×8 tile 分配、深度排序、前向、损失、反向和 Adam 迁到 Vulkan compute；保留 **336²、SH1、pair 视角、完整密度控制、1000 步、FP32**，以完整 1000 步进入 10 秒内并保持画质为主要探索目标。若改用 768²/10 视角，像素量、视角数和预算都要重新计算。

## 1. 现在做到哪里了

### 1.1 已提交且已验证的基础

- `b02e62fb` / `64fb073c`：CPU 低层优化。1000 pair 步从 142.05 s 降到 **61.29 s（降温首测）/ 66.62 s（热机复测）**，`evalPsnr 31.2412 dB`（优化前 31.2509 dB），保留 SH1/pair/密度控制/1000 步/FP32。
- `ad9b1055` / `cf350087`：独立 Vulkan 前向光栅探针。8×8 tile、64 线程/1 像素每线程、branchless、无 shared 分块、紧凑 `IgsProjGpu`、仅大高斯检查 bbox、`exp2` 替代 `exp`。稳态 **4.92 / 4.95 / 5.59 ms/视图**，相对 CPU 前向 `maxDiff 6.56e-7`、`meanDiff 6.82e-8`。这是目前精度和性能都可信的前向实现。

### 1.2 交接的 WIP commit（`b13fd6c7`）

当前 GPU 完整训练链路已写成初稿，但**还不是可交付性能/精度版本**：

- `instantgs/vk_igs/igs_train.comp`：14 个 compute 入口（由同一源通过宏编译为各 SPIR-V）：
  `clear_counts`、`project`、`bin_count`、`prefix`、`bin_fill`、`sort_tiles`、`raster_forward`、`loss_base`、`loss_ssim1`、`loss_ssim2`、`reduce_mse`、`backward`、`reduce_params`、`adam`。
- `instantgs/app_src/vk_igs/igs_vk_trainer.h`：完整 host 端 Vulkan runner，11 个 storage binding、命令缓冲分段、边界读回、单步校验和 timestamp profiling。
- `instantgs/app_src/instantgs_mobile.cpp`：接入 GPU 训练路径，保留 CPU 回退；每条日志输出 `vkTrain*`、`vkStep*`、`vkProf*` 字段。
- `instantgs/vk_igs/build_shaders.ps1`：编译前向探针和 14 个训练 kernel，生成 `spirv_igs_forward.h` 与 `spirv_igs_train.h`，同时写到 media_code 手机 app_src 和手机工程。
- `instantgs/app_src/harmony_entry.patch`：已更新为包含当前 `instantgs_mobile.cpp` 和四个 `vk_igs` 新文件，可 `git apply` 到干净的手机工程基线后构建。

### 1.3 最近一次手机实测（100 步快速验证，提交前版本）

`-Pairs 100`，GPU 路径，当前临时把每段限制为 2 步，共 52 段：

- `chainMs = 14.5–14.9 s`，`vkTrainSegGpuMs = 11.6–11.9 s`，`evalPsnr = 25.65 dB`。
- `vkTrainComplete = true`、`vkTrainOverflow = 0`；`numSplats ≈ 80,360`。
- 单独 GPU 前向探针仍正常：`vkProbeWarmGpuMs ≈ 4.1 ms`，`vkProbeMaxDiff ≈ 6.6e-7`。
- 单步 CPU/GPU 对照：`vkStepMseCpu = 0.00294385`，`vkStepMseGpu = 0.00294382`（修复 MSE 写入偏移后一致）。

**注意**：手机上最后一次安装的 HAP 还不是当前工作树的最新源码。当前源码在提交前又加入了：

1. `kWorkViewMse = 9u * kMaxN` 修复（已包含在设备实测版本中）；
2. 11 号 binding `radiusTable[4096]`，用 CPU 同口径半径表替代 GPU `log()`（已在源码编译，但尚未安装到手机复测）；
3. 更细的 CPU/GPU 单步对照字段（`vkStepFwdMaxDiff`、`vkStepLossMaxDiff`、`vkStepPPDpMax/Dcolor/Dsh/Misc` 等，已编译，未上机复测）。

接手后第一步：同步手机工程、构建安装当前源码，先跑 `QP100`，用新增字段定位剩余误差。

## 2. 当前已知问题（按优先级）

### P0：单步反向/Adam 仍存在数值偏差

最近一次设备实测（`vkStepCheckOk=true`）中：

- `vkStepMseCpu/Gpu` 已接近（`0.00294385` vs `0.00294382`）。
- 但 `vkStepMaxParamDiff ≈ 0.0032`，`vkStepMaxMomentDiff ≈ 2.6e5`，`vkStepMeanAbsDiff ≈ 5.4`。说明反向梯度或 `reduce_params`/Adam 仍有少量高斯出现巨大偏差；这个状态不能作为质量结果。
- 完整前端（GPU project+bin+sort+forward）相对 CPU 的 `vkFwdMaxDiff ≈ 0.0022`、`vkFwdMeanDiff ≈ 6.6e-7`，而独立前向探针（CPU 已投影+分箱） `maxDiff ≈ 6.6e-7`。差异集中在少数像素，典型原因是投影半径/bbox 边界或 FMA 舍入导致一个高斯边界进出；SSIM 的 `1/D²` 会放大这种差异。目录里的 `radiusTable[4096]` 就是针对这一点的候选修复，需上机确认。
- 下一步先用新字段判断问题在哪一层：

| 现象 | 优先检查 |
|---|---|
| `vkStepFwdMaxDiff` 仍大（>1e-4） | `project()` 的半径表、bbox、`u/v/z` 浮点顺序，或排序 key 并列顺序 |
| `vkStepFwdMaxDiff` 小、`vkStepLossMaxDiff` 大 | `loss_base` / 3×3 SSIM 两遍的权重、边界、梯度公式 |
| loss 也一致、`vkStepPP*` 大 | `backward` tile-entry 梯度、warp shuffle 归约、`reduce_params` 累加或 token 合并 |
| PParam 一致、但 `vkStepMaxMomentDiff` 大 | `adam` 的梯度数组、moment 更新、`invViews`、`v` 初始值或 `flags` 读取 |

注意现有详细校验里 CPU 侧 `cpuCheck.stepPair()` 和 GPU 侧 `RunSegment()` 必须使用同一 `model.gs` 快照、同一对视角；`RunSegment` 结束后 Work 里保留的是第二个视角的 `finalRgb/lossGrad`，CPU 侧 `stepPair` 结束后也保留第二个视角，二者可直接对照。

### P1：性能离 10 秒目标仍远

最近一次 timestamp profile（一次高分辨率 pair 的两视角合计，Adam 为一次；单位 ms）：

| kernel | 耗时 |
|---|---:|
| clear | 0.037 |
| project | 9.40 |
| bin_count | 0.98 |
| prefix | 1.59 |
| bin_fill | 1.49 |
| sort | 9.76 |
| forward | 7.30 |
| loss_base | 0.58 |
| ssim1 | 1.17 |
| ssim2 | 3.11 |
| reduce_mse | 0.95 |
| backward | **52.56** |
| reduce_params | 9.30 |
| adam | **11.24** |

合计约 **108.5 ms/步**（1000 步 >100 s，还未计段上传/回读）。可见：

1. **backward 是绝对瓶颈**（约占一半），先做 backward A/B。
2. `adam`、`project`、`sort`、`reduce_params` 是第二梯队。
3. 当前段上限 2 步导致 QP100 的 52 段产生约 `0.97 s` 上传+回读开销；性能提升后应把段长调到“单段不超过约 2–3 秒”的安全范围，避免 Maleoon 看门狗。

### P1：手机 GPU 看门狗/设备丢失

曾把 100 步（2700 次 dispatch）放进一个 command buffer，设备运行约 7 秒后返回 `VK_ERROR_DEVICE_LOST (-4)`，随后自动回退 CPU。手机驱动会因过长 submission 重置 GPU。当前代码在 `instantgs_mobile.cpp` 的 `while (step<pairSteps)` 分段循环中临时写了：

```cpp
if (segEnd-step+1>=2 || densifyAt(sn) || structureAt(sn) || pruneAt(sn) || resetAt(sn) || segEnd+1==pairSteps) break;
```

先用 `2` 步保守调试；优化后再按实测把上限调到 8/16/32 步，并始终检查 `vkTrainErr`、`vkTrainFallback`、`vkTrainSegGpuMs`。

### P2：缺失 CPU QP100 对照基线

GPU QP100 `evalPsnr=25.65 dB`，但当前没有同一版本的 CPU QP100 数值记录，不能据此判断质量掉了多少。需要跑 CPU 对照时，把 `instantgs_mobile.cpp` 中

```cpp
const bool forceCpu=j.name.find("CPU_FORCE")!=std::string::npos;
```

临时改成 `true` 跑一次，跑完务必改回；或者在 ETS 构造 `igsName` 时加入 `CPU_FORCE` 标签。最终 QP250/QP1000 必须同时记录 CPU/GPU 的 `chainMs`、`evalMse`、`evalPsnr`、`numSplats`。

## 3. 代码结构与数据布局

### 3.1 目录和权威文件

- `instantgs/vk_igs/igs_train.comp`：GPU 训练 kernel 的唯一源码。改 kernel 只改这里，然后运行 `build_shaders.ps1` 重新生成 SPIR-V 头。
- `instantgs/vk_igs/igs_raster_forward.comp`：保留的独立前向探针源码。
- `instantgs/vk_igs/build_shaders.ps1`：生成 `spirv_igs_forward.h`、`spirv_igs_train.h`。
- `instantgs/app_src/vk_igs/igs_vk_trainer.h`：host runner，负责 Vulkan 初始化、buffer、descriptor、pipeline、segments、profiling、校验读取。
- `instantgs/app_src/instantgs_mobile.cpp`：端侧训练主体，GPU/CPU 训练循环与日志。
- `instantgs/app_src/harmony_entry.patch`：手机工程集成补丁（C++ 入口、前端、查看器、ETS 页面等；包含当前 GPU 文件）。
- `instantgs/app_src` 是 media_code 里的权威副本；`C:\code\LoopGS-BA-ondevice-harmonyos` 是实际构建目录，二者改完后要同步。
- `instantgs/APP_CHANGES_k9050.md`：所有端侧改动与实测的正式记录，每步都要追加。
- 手机工程 `C:\code\LoopGS-BA-ondevice-harmonyos` 没有 `.git`，且其 `build-profile.json5` 含本地签名材料，**不要把整份手机工程提交到公共仓库**。

### 3.2 11 个 storage buffer binding

| binding | 名称 | 内容 |
|---:|---|---|
| 0 | `GaussBuf` | 120000 上限；当前 288 B/高斯：位置/σ、颜色/α、SH1、统计、intervalGrad、flags、m/v、Adam corr |
| 1 | `ProjBuf` | 当前 80 B/高斯：`u,v,invVar,alpha`、`rgb,wide`、bbox、`z,scaleFrac,visible`、SH basis |
| 2 | `ViewBuf` | 视角矩阵与内参（right/down/zdir/eye/intr），最多 32 视角 |
| 3 | `TargetBuf` | 所有视角高/低清目标图（vec4 RGB），按 `view*kMaxN` / low 区连续存放 |
| 4 | `WorkBuf` | final、lossGrad、SSIM 五组统计、msePixel、每段 viewMse |
| 5 | `TileMetaBuf` | 1764 tile 的 counts/offsets/cursor + total/overflow |
| 6 | `TileEntryBuf` | 最多 1,000,000 条 packed entry：`(depthKey << 17) | gaussId` |
| 7 | `SlotBuf` | 每高斯最多 25 个全局 tile-entry 索引（bbox ≤33px，最多 5×5 tile） |
| 8 | `TileGradBuf` | 每条 tile-entry 7 个 float：`rgb3,u,v,s,a` |
| 9 | `PParamBuf` | 每高斯 128 B 的视图梯度累积 + stamp token |
| 10 | `LookupBuf` | 4096 项 `RadiusFactorForAlpha` 查表（当前源码新增，待上机复测） |

### 3.3 每视角 kernel 顺序

`clear_counts → project → bin_count → prefix → bin_fill → sort → forward → loss_base → loss_ssim1 → loss_ssim2 → reduce_mse → backward → reduce_params`；一对视角结束后再执行一次 `adam`。

- tile 固定 8×8，W=336 时 42×42=1764 tile；W=168 时 21×21=441 tile。
- 排序键是 12-bit 深度 key + 17-bit gaussId，排序结果与 CPU “深度 key 升序、同 key 按 id 升序”一致。
- 反向目前是 32 线程/workgroup，每线程负责 2 个像素；每个 tile-entry 用 `subgroupShuffleXor` 做 7 个梯度的 warp 归约；`reduce_params` 通过每个高斯的 25 槽列表无浮点原子加归并，最后 `adam` 做 FP32 更新。
- 密度控制仍在 CPU：每段训练结束读回 `GaussGpu[]`，转成 `Gaussian` 后调用现有 `model.densifyAndPrune()`，再上传 GPU；这样保证 clone/split/prune/opacity reset 行为与 CPU 版本一致。

### 3.4 精度/语义注意点

- 必须保留：SH1、pair 视角、3×3 SSIM（与 L1/L2 系数 0.35/12/1.3）、Adam `.6/.4/.9985/.0015`、步长 `0.00043*depthUnit / 0.010 / 0.003 / sigma exp(-0.017), alpha-0.016`、密度控制事件节奏、1000 pair 步、FP32。
- `IgsGaussGpu=288B`、`Proj=80B`、`View=80B`、`PParam=128B` 已有 static_assert，并与 glslang `-q` reflection 一致。
- `radiusTable` 必须用 CPU 同公式生成；不要直接换回 GPU `log()`，否则 bbox 边界可能多/少 1 像素，SSIM 反向会放大影响。
- `vkProbeMaxDiff` 正常是 ~6.6e-7；若该值突然到 1e-3，先查前向契约是否被改坏。
- `PParam.flags.y` 用 step token 区分步骤；密度控制重排/增删高斯后，旧 token 不会误命中。

## 4. 软件与硬件准备

### 4.1 本机已验证版本

- Windows + PowerShell 7（`pwsh`）
- DevEco Studio **26.0.0.851**（HarmonyOS SDK 26.0.0，内置 Node 24.14.1 / JBR 25.0.2 / hvigor / hdc 3.2.0f）
- Khronos glslang **16.7.0**（`glslang.exe`；官方 releases：https://github.com/KhronosGroup/glslang/releases ，本项目实测路径 `$env:TEMP\opencode\glslang\bin\glslang.exe`）
- 手机：Kirin 9050，Maleoon 955，确认 `atomicAddF32=yes`、`maxComputeWorkGroupInvocations=1024`、`maxComputeSharedMemorySize=32768`、`subgroupSize=32`、支持 subgroup shuffle。
- 可选 PC 对照：Python 3.10+、numpy、opencv-python、PC 官方 InstantGS 仓库（仅 `18b_convert_mobile_input.py` / `18c_eval_mobile_input.py` 需要，手机训练本身不需要 Python）。

### 4.2 手机工程和签名

1. 手机工程需另外从现有 `LoopGS-BA-ondevice-harmonyos` 获取（本 media_code 仓库只有补丁和 media_code 源码，不包含 2.8 GB HAP、B005 模型和本地签名）。
2. 干净的手机工程基线可应用 `instantgs/app_src/harmony_entry.patch`；如果只是继续优化当前已集成工程，直接把 `instantgs/app_src/instantgs_mobile.cpp`、`instantgs_mobile.h` 和 `vk_igs/*` 同步到对应的 `entry/src/main/cpp/` 即可。
3. **不要复制或提交** `build-profile.json5` 中的 `certpath/keyPassword/storePassword` 等本地签名配置；用自己 DevEco 生成的调试签名。
4. USB 调试打开，确认 `hdc list targets` 能看到设备。

## 5. 标准操作流程（PowerShell）

### 5.1 编译 shader

```powershell
pwsh C:\code\media_code\instantgs\vk_igs\build_shaders.ps1 `
  -Glslang "$env:TEMP\opencode\glslang\bin\glslang.exe"
```

如果手机工程不在默认路径，补 `-AppCppDir "...\entry\src\main\cpp\vk_igs"`。脚本会同时更新 media_code 的 `instantgs/app_src/vk_igs` 和手机工程的 `entry/src/main/cpp/vk_igs`。

### 5.2 同步源码到手机工程

```powershell
$phone = 'C:\code\LoopGS-BA-ondevice-harmonyos'
Copy-Item C:\code\media_code\instantgs\app_src\instantgs_mobile.cpp "$phone\entry\src\main\cpp\" -Force
Copy-Item C:\code\media_code\instantgs\app_src\instantgs_mobile.h "$phone\entry\src\main\cpp\" -Force
Copy-Item C:\code\media_code\instantgs\app_src\vk_igs\* "$phone\entry\src\main\cpp\vk_igs" -Force
```

若从干净基线开始，改为在手机工程根目录 `git apply C:\code\media_code\instantgs\app_src\harmony_entry.patch`。

### 5.3 构建 HAP

```powershell
$dev = 'D:\Program Files\Huawei\DevEco Studio'
$env:DEVECO_SDK_HOME = "$dev\sdk"
$env:JAVA_HOME = "$dev\jbr"
$env:Path = "$dev\jbr\bin;$dev\tools\node;$env:Path"
Set-Location C:\code\LoopGS-BA-ondevice-harmonyos
& "$dev\tools\node\node.exe" "$dev\tools\hvigor\bin\hvigorw.js" `
  assembleHap --mode module -p product=default --no-daemon
```

HAP 输出：`entry\build\default\outputs\default\entry-default-signed.hap`。由于包含 B005 资源，HAP 约 2.8 GB，安装通常要 90–120 秒，不要中途打断。

### 5.4 安装并回放同一采集

```powershell
$hdc = "$dev\sdk\default\openharmony\toolchains\hdc.exe"
& $hdc -t 9BH0226B24000407 install -r `
  C:\code\LoopGS-BA-ondevice-harmonyos\entry\build\default\outputs\default\entry-default-signed.hap

& C:\code\media_code\instantgs\18_replay_mobile.ps1 `
  -Capture onestop_1798423478795 `
  -OutDir "$env:TEMP\opencode\igs_gpu\my_run" `
  -Serial 9BH0226B24000407 -TimeoutSec 300 -Pairs 100
```

- 机器上的测试采集是 `onestop_1798423478795`（在手机应用的 `files/work_tmp/onestop_1798423478795/`）；换手机时需把采集目录一起搬迁，或用当前 app 重新采集同协议数据。
- `18_replay_mobile.ps1` 的 `-Pairs` 会对应到 HAP 的 `QPxxx`；`ParsePairSteps` 只接受 **100..2000**，`-Pairs 25` 会被当成默认 1000，快速验证必须至少 `-Pairs 100`。
- 当前最终验收跑 `-Pairs 250`、`-Pairs 1000`；记录输出的 `[IGS_WALL]` 和 `[IGS_RESULT]`。

### 5.5 读日志的关键字段

| 字段 | 含义 |
|---|---|
| `engine` / `vkTrainComplete` / `vkTrainFallback` / `vkTrainErr` | 是否真正走通 GPU 全链、是否触发 CPU 回退 |
| `chainMs` / `evalMs` / `totalMs` | 训练主体、输入视角重放评估、总墙钟 |
| `evalMse` / `evalPsnr` / `numSplats` | 质量与密度结果，必须和 CPU 对照同口径 |
| `vkTrainInitMs` / `vkTrainSegUploadMs` / `vkTrainSegRecordMs` / `vkTrainSegGpuMs` / `vkTrainSegReadbackMs` | GPU 初始化、分段同步与 GPU 执行时间 |
| `vkTrainOverflow` | tile count>2048 / entries>1M / 槽>25 等溢出位，必须为 0 |
| `vkStepCheckOk` / `vkStepMseCpu` / `vkStepMseGpu` | 训练后同一状态做单 pair CPU/GPU 一步对照 |
| `vkStepFwdMaxDiff` / `vkStepLossMaxDiff` | 单步 CPU/GPU 前向与 lossGrad 最大差 |
| `vkStepPPDpMax` / `vkStepPPDcolorMax` / `vkStepPPDshMax` / `vkStepPPMiscMax` | 单步 PParam 各字段最大差，用于区分 backward 和 Adam |
| `vkStepMaxParamDiff` / `vkStepMaxMomentDiff` / `vkStepMeanAbsDiff` | 参数与 m/v 的结果差；当前仍是主未解决问题 |
| `vkProf*Ms` | timestamp 分段内核耗时（当前校验段为两视角合计，Adam 为一步） |
| `vkProbeWarmGpuMs` / `vkProbeMaxDiff` | 独立前向探针，回归保护 |

另外，`vkDbgFinalX/TargetX/MsePixel/LossX/ViewMse/TileGrad0` 是临时诊断字段，问题收敛后可以精简。

## 6. 建议的下一步优化顺序

1. **先上机跑当前源码的 QP100**，确认 `radiusTable` 是否把 `vkStepFwdMaxDiff` 从 ~0.002 拉回 `1e-6`；再看 `vkStepLossMaxDiff` 和 `vkStepPP*`，按 §2 的决策表修掉剩余梯度偏差。
2. **精度门**：单步 `vkStepCheckOk=true`，MSE/PSNR 与 CPU 一致，单步 PParam/moment 不应出现巨大异常值；随后跑 CPU/GPU 同 `QP100`、`QP250`、`QP1000`，记录 `evalPsnr` 差和输出高斯数。
3. **性能门（backward 第一优先）**：
   - A/B：32 线程/2 像素每线程 vs 64 线程/1 像素每线程（两 warp）比较 backward 时间和寄存器占用；
   - 检查是否需要在 tile 内做更高效的 warp 归约，或改为 tileGrads 的紧凑布局/去掉无效 lane 的 shuffles；
   - 评估把 `reduce_params` 融合/分块，避免每次遍历 25 槽造成重复全局读；
   - `adam` 11 ms 很异常，先核对 host-visible 内存类型（`output_mode` 选择的 cached/non-cached 类型）、kernel 寄存器占用和每步高斯数量，再尝试 128/256 线程或缓存 m/v 在连续布局。
4. **第二梯队**：
   - `project` 用 `radiusTable` 后复测（9.4 → ?）；若仍慢，检查 `sqrt/log2`、布局和 gather；
   - `sort`：当前每 tile 256 线程 bitonic（最坏 2048），先看 `vkFwdMaxTileCount` 实际约 800；评估按实际 kpow 的 warp/子块排序、radix sort 或减少 barrier；
   - `prefix` 当前是单线程扫 1764 tile，可做 block scan 并行化；
   - `ssim1/ssim2` 可评估融合 `loss_base + ssim1` 或减少重复内存读写；
   - `forward` 已约 4–5 ms/视图的独立水平，不要退化到 shared+barrier 版本。
5. **段长与内存**：
   - 在稳定后设置段上限（建议先 8 步再测，单段观察 `vkTrainSegGpuMs` 不要接近 5 秒；若设备重置就降低），减少 52 段带来的同步/读回；
   - 评估 device-local + staging、cached vs non-cached memory type；注意当前 11 个 buffer 约 192 MB host-visible，手机内存带宽是潜在瓶颈。
6. **最终验收**：完整 `QP1000` GPU 不回退、不溢出；报告 `chainMs`（冷/热）、`vkTrainSegGpuMs`、`evalPsnr`、`numSplats`，保留 SH1、pair、完整密度控制、1000 步和 FP32。不要为了 10 秒目标偷偷减少视角、删 SH1、去掉密度控制或改成 FP16，除非用户明确批准。

## 7. 提交与交接纪律（很重要）

用户计划等同事优化完再把代码拿回来逐步整理 commit。请每个逻辑步骤都留下可重放的证据：

1. 开始前建分支（若在自己的 media_code clone 中）：
   ```powershell
   git checkout -b instantgs-k9050-gpu
   ```
   本交接基线已包含 `b13fd6c7`。
2. 每个可验证逻辑改动只提交一次，先确认编译/测试通过，再只 `git add` 自己改的具体文件（**禁止 `git add -A`**，仓库里常有其他会话的未提交改动）。
   ```powershell
   git add instantgs/vk_igs/igs_train.comp instantgs/app_src/vk_igs/igs_vk_trainer.h `
     instantgs/app_src/instantgs_mobile.cpp instantgs/app_src/harmony_entry.patch `
     instantgs/app_src/vk_igs/spirv_igs_train.h instantgs/APP_CHANGES_k9050.md
   git diff --staged --check
   git commit -m "instantgs: <中文简述>"
   ```
3. 主改动 commit 后，追加 `.workbuddy/memory/YYYY-MM-DD.md`（写 hash、命令、前后数字、已验证边界和未解决点），再单独提交：
   ```powershell
   git add .workbuddy/memory/YYYY-MM-DD.md
   git commit -m "memory: 记录 <hash> <简述>"
   ```
4. 同时更新 `instantgs/APP_CHANGES_k9050.md`（可按日期新增编号 §14、§15…），每步至少写：改了什么、为什么、设备/采集/步数、`chainMs`、`evalPsnr`、溢出/回退状态、是否需回滚。
5. 如果某一步只做 A/B 试验没有保留，保留其日志路径和结论，不要把它混进正式 commit。需要给用户二次整理 commit 时，可额外导出：
   ```powershell
   git format-patch -1 --stdout > step.patch
   ```
6. 修改 `igs_train.comp` 后必须重新运行 `build_shaders.ps1`，把生成的 `spirv_igs_train.h` 一起提交；不要手改 SPIR-V 数组。
7. 修改 `app_src/instantgs_mobile.cpp` 后记得同步手机工程并重新生成/更新 `harmony_entry.patch`（或至少在交接进度文档写明手机工程对应文件版本），否则别人拿 media_code 无法复现构建。

## 8. 当前值与结论一览

- CPU 1000 步：`61.29 s`（降温）/`66.62 s`（热机），`evalPsnr 31.2412 dB`。
- GPU 独立前向探针：`4.9–5.6 ms/视图`，`maxDiff 6.56e-7`。
- GPU 完整训练初稿（QP100，段长 2）：`chainMs 14.5–14.9 s`，`vkTrainSegGpuMs 11.6–11.9 s`，无 overflow；**尚未达到质量/速度验收**。
- 内核瓶颈排序：`backward` (52.6 ms/pair) > `adam` (11.2) > `project` (9.4) ≈ `sort` (9.8) ≈ `reduce_params` (9.3) > `forward` (7.3)。
- 当前第一优先级：让单步 CPU/GPU PParam/moment 对齐，并确认 `radiusTable` 后完整前端 `maxDiff` 回到 1e-6 级；再冲 1000 步 <10 s。
