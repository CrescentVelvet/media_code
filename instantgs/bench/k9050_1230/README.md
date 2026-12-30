# InstantGS 麒麟 9050 回传实验复核与独立复跑

> **适用范围更正**　本页仅记录严格 SH1 训练基准。手机快速和精细模式见 [InstantGS Studio 实测与实现](STUDIO.md)。同一份 95 帧素材，点击至首帧分别约 9.6 s 和 28.4 s。

2026-12-30 · CMM-AL10P 7.0.0.130(SP10C00E130R6P5) · Maleoon 955 · FP32

**结论**　同一份 30 帧输入、全程 336²、1000 次双视角更新，手机 CPU 用时 **60.484 s**，本仓实验版 GPU 两次为 **165.118 / 166.896 s**。两次训练图 PSNR 分别比 CPU 低 0.0065 / 0.0016 dB，均成功加载场景。GPU 训练耗时是 CPU 的 2.73–2.76 倍，最快一次仍需约 16.5 倍加速才能达到 10 s。建议继续用 CPU 作质量参考，暂不把这套 GPU 路径定为交付方案。

这次验证了同事报告中速度和训练图质量的量级。**严格基准的单步数值验收没有通过。** 测量对象是已经给定位姿、稀疏点的端侧优化器。没有覆盖实拍到首帧、独立留出视角、运动帧率或 PC CUDA 复评。

## 1. 到手的材料和能核实的范围

- 原始交接版本为 `b13fd6c7`。本仓核实 `ec6e25c6` 是它的直接子提交，只改了三份 Markdown。原交接说明 SHA-256 与同事清单相同。训练 shader 摘要不同，回传报告记录的扩展版高斯结构为 352 B，本仓为 288 B。切勿混用生成头、读回结构与测量记录。
- 原始材料位于本机 `D:\dataset\测试数据\前馈重建训练结果\端侧部署`。其中 `MyApplication` 包名为 `com.example.myapplication`，首页是 Hello World，CMake 只编译 `napi_init.cpp`，仅导出 add。该目录是签名模板。直接覆盖安装会替换手机上同名的同事实验程序。本次未安装这个模板。
- 同事 PDF 共 19 页，SHA-256 为 `6a4d45c0795500e66a325d09897e393dc2345b6c1d9b40e19c2e78704fba85bb`。提取到 Markdown、`runs.csv`、`stages.csv` 和 `evidence.json`。核对了 24 行整链记录的步数、视角次数、耗时、PSNR、点数及分层表中 PParam、m、v、参数的最大差。附件另有 6 个尺度正例和 2 个首视角溢出负例的通过记录，本机未重跑这 8 例。
- 手机同事包的 `igs_result.json` 与附件 `all_p1000` 有 158 个共有字段，逐个相同，包括请求 ID、实际规格和分层记录。其余是设备路径或归档补充字段。原场景 PLY 为 105,970 点，62 个 float 属性全为有限值。该记录属于同事原跑，不能算第二次独立复测。
- 后续已收到 `instantgs/`。20 个探针源文件及重新生成后的 20 个摘要均与附件一致。另一个 files 清单中 17/18 相同，缺失项为零字节的历史 metrics.json。用附件在隔离目录运行 audit.py --strict 返回 2，记录完整性通过，数值超差仍在。未安装覆盖同包 Studio 的 CHECK 或 PDIAG 构建。

## 2. 统一输入和计时边界

同事包 `igs_train.bin`、LoopGS 采集 `onestop_1798423478795/igs_mobile_input.bin` 和原本地备份均为 10,174,700 字节，SHA-256 均为 `0c1ee2813ed424666bcb5205bd53cbc097a7da9cb2cd3b6bbb5ab0f673d47c44`。输入格式 IGSINP01，含 30 张 336² RGB、相机内外参和 900 个三角点。原场景与本机 CPU、GPU 第二版首轮 1000 步导出的 cameras.json 摘要也一致。

| 口径 | 分辨率与控制变量 | 适用范围 |
|---|---|---|
| H 原调度 | 前 10% 步 168²，此后 336² | 旧交接记录、同事历史 v2_1000。原版 `18_replay_mobile.ps1` 还会重新做前端 |
| S 严格 | 全程 336²，球形高斯，SH1，FP32，每步两视角累积后一次 Adam，完整增密、分裂、剪枝与透明度重置，GPU 每段最多两步 | 同事 FULLRES 与本仓固定输入对照。1000 步共 2000 次视角计算，保留 17 次增密、4 次剪枝 |
| 探索分支 | 限时、简化密控、椭球、SH3、金字塔等 | 不混入 S。报告中的候选收益不作实测 |

`chainMs` 从种子初始化完成计到训练结束，含 Vulkan 初始化、上传、提交等待、读回、CPU 密控和本版的段检查。`totalMs` 还含输入准备、种子、训练图评估及写 PLY。固定回放的 `wallMs` 取 ArkTS 日志 `[IGS_WALL] total`，直到查看器返回加载结果，含额外诊断。均不含拍摄和位姿前端。用户看到首帧的时刻没有测量。PSNR 来自训练器用训练相机回放计算的平均 MSE，导出时另有透明度筛选。不能据此认定外插视角无漂浮点或查看器同等清晰。

## 3. 同事原始记录与本机复跑

每格均按 CPU / GPU 顺序列出。两组 GPU 源码、布局、诊断范围和温度条件有差异。CPU 参考由本机第一版强制 NEON 得到，第二版沿用该参考。除 GPU 1000 步复跑外每格各一次，未固定温度、频率或冷热顺序。

| 来源 | 步数 | 训练链秒 | 训练图 PSNR dB | 导出高斯数 |
|---|---:|---:|---:|---:|
| 同事 S | 100 | 6.559 / 15.846 | 26.4900 / 26.4901 | 81,472 / 81,456 |
| 同事 S | 250 | 16.771 / 44.362 | 29.0261 / 29.0234 | 107,552 / 107,541 |
| 同事 S | 1000 | 60.381 / 165.310 | 31.1429 / 31.1368 | 105,907 / 105,970 |
| 本机 S，GPU 第二版 | 100 | 7.251 / 15.378 | 26.4900 / 26.4895 | 81,472 / 81,463 |
| 本机 S，GPU 第二版 | 250 | 17.355 / 42.701 | 29.0261 / 29.0208 | 107,552 / 107,608 |
| 本机 S，GPU 第二版 | 1000 | 60.484 / 165.118 | 31.1429 / 31.1364 | 105,907 / 106,036 |
| 本机 S，GPU 第二版复跑 | 1000 | — / 166.896 | — / 31.1413 | — / 105,939 |

本机 GPU 第二版两次 1000 步均实际执行 1000 步、500 段，无 CPU 回退、无上报溢出，最慢段 313.625 / 316.461 ms。含诊断到查看器加载返回为 166.622 / 168.314 s，其中查看器加载 56.0 / 58.9 ms。CPU 对应为 61.473 s 和 51.3 ms。两次 GPU 点数差 97，未证明确定性。

**第一版保留为失败案例。** 100 和 250 步分别用时 17.125 / 47.581 s，26.4944 / 29.0326 dB。1000 步日志报完成，174.923 s，105,583 点，但 `evalMse=nan`。旧代码的 `evalMse>1e-12` 比较失败后落入 99 dB 分支，裸 nan 又令 JSON 解析失败，未进入查看器。逐字段扫描发现 1,103 个非有限值，全部在 `f_rest_32`，对应 SH1 蓝色第三项。该轮 PSNR 作废，手机场景名已标注无效。其余 9 份本次导出及同事原始 PLY 的 62 个字段均无非有限值。

## 4. 如何理解诊断

同事把训练终态固定后，额外跑最后一对相机 28、8，交换 AB / BA 以便读取两个视角。两种顺序的累积梯度一致。用 GPU 的某一层输出替换 CPU 重放的同层结果，观察后续差异。下列数字来自附件 `all_p1000`，不是本机单步探针。

| CPU 重放时共用的数据 | 17 个梯度通道的最大绝对差 | 参数更新最大绝对差 |
|---|---:|---:|
| 无替换 | 1027.92 | 8.30e-4 |
| GPU 深度桶 | 65.85 | 2.62e-5 |
| 再统一可见矩形 | 65.85 | 2.62e-5 |
| 全部投影 | 0.677 | 1.29e-5 |
| 再共用 RGB | 0.482 | 0.02091 |
| 再共用损失梯度 | 0.0566 | 0.02091 |
| 直接共用 PParam | 已注入 | 5.96e-8 |

两视角仅 4 / 6 个深度键不同，就有 24 / 17 个 tile 的叠加顺序变化。半透明高斯按深度合成，少数顺序变化能改变颜色、L1 梯度符号和后续更新。统一完整投影后两视角 RGB 最大差都低于 1e-6，B 仍有一个 L1 符号翻转。给定相同 PParam 后 Adam 参数接近，优先核查深度桶与连续投影。共用损失梯度后透明度仍能相差 0.02091，需跟踪点 40632 的小梯度、矩和分母，不能直接放宽阈值。

| 单步诊断 | 同事 S1000 | 本机第二版 | 本机复跑 | 报告建议上限 |
|---|---:|---:|---:|---:|
| B 视角 RGB 最大差 | 0.01952 | 0.06754 | 0.01788 | 0.0001 |
| B 视角损失梯度最大差 | 5.820 | 7.488 | 5.736 | 0.05 |
| 更新参数最大差 | 0.000830 | 0.001410 | 0.000472 | 0.0001 |

本机只保留额外 pair 的 B 图像及双视角累积梯度，未实现同事完整替换探针。各次训练终态不同，表格不能用于归因。两次整体 PSNR 差都在 0.02 dB 内，高斯数差都在 0.5% 内，但单步图像和参数均超限。`vkStepCheckOk=true` 仅表示成功执行检查。逐事件父子映射、m/v 分量、训练中途快照尚未全验。

## 5. 瓶颈和下一次实验

| 末态额外一对视角，ms | 反向 | 梯度归并 | 排序 | 投影 | 前向 | Adam | 全部内核 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 同事 S1000 | 71.31 | 21.57 | 15.19 | 6.76 | 12.07 | 9.89 | 149.72 |
| 本机第二版 | 64.14 | 16.90 | 12.02 | 5.71 | 8.83 | 9.23 | 128.18 |
| 本机复跑 | 64.31 | 6.77 | 11.58 | 3.08 | 8.92 | 6.38 | 111.10 |

这是一对视角的 GPU 时间戳抽样，不能乘以 1000 代替整链，也不能和提交等待相加。本机首轮第二版累计等待 131.129 s，上传及回读合计 13.453 s，即使假设后者全部免费也还剩约 151.7 s。10 s 只允许平均 10 ms/pair。末态反向单项约 64 ms，单独调整段长达不到目标。

1. **精度优先。** 固定同一快照，核对相机深度 z、12 位深度桶、17 位 ID 并列顺序、可见矩形、逐 tile ID。再分开对齐 L1/L2/DSSIM、逐点梯度、Adam 和密控。保留首个坏点。先复现同事 CHECK 的溢出负例。
2. **性能。** 先独立比较反向 32×2 与 64×1，再看遮挡终点和有效槽稀疏写回、第二视角归并与 Adam 融合、分层排序和跨段常驻。报告中共享归约 H100 用 19.141 s，默认同段长用 15.697 / 15.829 s；另一个流水线历史版本用 21.980 s，默认 13.842 s。这两项没有提供加速证据。每次只变一个因素，冷热分开、交替测试。
3. **稳定性。** 保持 SEG2，记录每段时长。第一版 shader 在每视角清空溢出，零值无法排除较早视角失效。第二版由 host 在段首清零。2 s 后停止后续提交的保护不能中断在途指令。两次有限值通过还不能确定 NaN 根因，需再做单变量回退及多场景压力测试。

## 6. 复跑与归档

实验补丁只用于独立副本，不改变本仓默认训练器。顺序为 [01 尺度与 token](01_scale_token.patch)、[02 固定回放](02_fixed_replay.patch)、[03 有限值检查与 GPU 改写](03_finite_guard.patch)。前两份组成第一版，第三份叠加后为第二版。

- 01 将 `reduce_params` 的 `misc.x` 从水平梯度 gu 修正为尺度梯度 gs，对齐 CPU 的 `pp.ds` 和 Adam 第 6 槽。诊断只读本步 token 命中的 PParam。MSE 偏移和半径表已在交接基线中。
- 02 从现有采集目录读固定输入，CPU/GPU 都禁用低分辨率训练，记录真实 GPU 步数和最慢段。普通入口仍按 H 调度。
- 03 将 Adam 的 17 个 FP32 通道显式展开，投影只清槽计数，保留段内溢出标志，固定输入回读时检查 SH、m/v，拒绝非有限评估值。几项一起改动，不能把稳定性归功于单项。

在仓根运行以下 PowerShell 7 示例。源工程须已集成 `b13fd6c7` 的 HarmonyOS 补丁、配置本机签名和模型资源。首次集成见 [原交接手册](../../HANDOFF_INSTANTGS_K9050_GPU.md)。安装会更新本机 LoopGS 调试包，打包前保留原 HAP。只在指定的单台设备连接时操作。

```powershell
$ErrorActionPreference = 'Stop'
$repo = (Get-Location).Path
$src = 'C:\code\LoopGS-BA-ondevice-harmonyos'
$dst = Join-Path $env:TEMP ('igs-review-' + [guid]::NewGuid().ToString('N'))
$dev = 'D:\Program Files\Huawei\DevEco Studio'
$hdc = "$dev\sdk\default\openharmony\toolchains\hdc.exe"
$env:JAVA_HOME = "$dev\jbr"
$env:DEVECO_SDK_HOME = "$dev\sdk"
$env:Path = "$dev\jbr\bin;$dev\tools\node;$env:Path"
robocopy $src $dst /E /XD build .cxx .hvigor .idea docs tools /XF *.dmp /R:1 /W:1 /NFL /NDL
if ($LASTEXITCODE -ge 8) { throw 'copy failed' }
Copy-Item "$repo\instantgs\vk_igs" "$dst\vk_igs" -Recurse
foreach ($file in '01_scale_token.patch','02_fixed_replay.patch','03_finite_guard.patch') {
    git -c core.autocrlf=false -C $dst apply "$repo\instantgs\bench\k9050_1230\$file"
    if ($LASTEXITCODE) { throw $file }
}
& "$dst\vk_igs\build_shaders.ps1" -Glslang "$env:TEMP\opencode\glslang\bin\glslang.exe" -AppCppDir "$dst\entry\src\main\cpp\vk_igs" -AppSrcDir "$dst\generated"
Push-Location $dst
try {
    & "$dev\tools\node\node.exe" "$dev\tools\hvigor\bin\hvigorw.js" assembleHap --mode module -p product=default --no-daemon
    if ($LASTEXITCODE) { throw 'build failed' }
} finally { Pop-Location }
& $hdc list targets
& $hdc install -r "$dst\entry\build\default\outputs\default\entry-default-signed.hap"
```

确认安装成功后单次执行。先 CPU 再 GPU，每档先检查输出，再从 100 改到 250 和 1000。固定回放只接受指定格式和这三档步数。每轮会在场景库新增一项。

```powershell
$cap = 'onestop_1798423478795'
$bundle = 'com.loopgs.b005bench'
$files = "/data/app/el2/100/base/$bundle/haps/entry/files"
$mode = 'IGS_FIXED_CPU'   # GPU 用 IGS_FIXED_GPU
$n = 100
$hash = & $hdc shell "sha256sum $files/work_tmp/$cap/igs_mobile_input.bin"
if ($hash -notmatch '^0c1ee2813ed424666bcb5205bd53cbc097a7da9cb2cd3b6bbb5ab0f673d47c44 ') { throw 'input mismatch' }
& $hdc shell "aa force-stop $bundle"
$old = & $hdc shell "stat -c %y $files/bench_latest.log"
& $hdc shell "aa start -a EntryAbility -b $bundle --ps autoModel $mode --ps inputs $cap --pi igs_pairs $n"
$timer = [Diagnostics.Stopwatch]::StartNew()
$log = Join-Path $dst ("{0}_{1}_{2}.log" -f $mode,$n,(Get-Date -Format yyyyMMdd_HHmmss))
while ($true) {
    if ($timer.Elapsed.TotalSeconds -gt 340) { throw 'timeout' }
    Start-Sleep -Seconds 3
    $stamp = & $hdc shell "stat -c %y $files/bench_latest.log"
    if (!$stamp -or $stamp -eq $old) { continue }
    & $hdc file recv "$files/bench_latest.log" $log | Out-Null
    if ($LASTEXITCODE) { continue }
    $lines = Get-Content -Encoding utf8 $log
    if ($lines -match '^\[ERROR\]') { throw "检查 $log" }
    if ($lines -match '^\[AUTO_DONE\]') { break }
}
$lines | Select-String '^\[IGS_(RESULT|WALL)\]'
```

核对每轮实际引擎、步数、训练视角次数、溢出、回退、有限值、查看器和上述单步阈值。`meta.json` 的旧 preset 名称会误标 CPU，应读 `[IGS_RESULT]` 中的 engine 和 vkSteps。第二版训练 shader SHA-256 为 `a7de1d2bfd8a0c11f2decf1f2d73305fa46e01c48245253a6dd5a6a09ea7983d`，生成头为 `99c5fc3cf2ec448b4c39a3c0f4839f2a382bbc57c2c5ec011d05d687d98a2cd3`。

[逐轮数据](metrics.csv) 中 `all_*` 为同事 S 记录，CPU 和 GPU 无后缀为本机第一版，`_v2`、`_repeat` 为本机第二版。`numeric_fail` 表示能运行但单步超差，`invalid_nan` 作废。空列表示不适用或无记录。本机原始日志、PDF 附件、同事原场景和各轮 PLY 在原始材料目录下的 `InstantGS_复核_20261230\`，其中 `GPU1000\` 是失败样本。原图、场景、HAP 和签名均不入库。
