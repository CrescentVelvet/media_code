# InstantGS Studio · Kirin 9050

这是本仓 InstantGS 手机端的默认工程。后续修改从本目录开始。原来的 `instantgs/app_src`、`instantgs/vk_igs`、`18_replay_mobile.ps1` 只用于旧 SH1 对照。两套工程中的同名文件相互独立。

[逐项提交与验证记录](MIGRATION.md) · [手机端改动日志](../APP_CHANGES_k9050.md) · [精细档与人像评测](../bench/adaptive/EXPERIMENTS.md) · [初版四轮真机数据与原理](../bench/k9050_1230/STUDIO.md)

## 从仓库根目录构建

本机使用 PowerShell 7、Python 3.10 或更高版本、Git、glslang 16.7.0、DevEco Studio 自带的 Node、ohpm、JBR 和 HarmonyOS SDK 26.0.0。已安装 `spirv-val` 时还会逐模块验证 SPIR-V。训练直接使用拍摄图像和相机数据，无需下载网络权重。

唯一项目外源码依赖是同事交付的**未集成版** `LoopGS-BA-ondevice`，须有 `entry/src/main/cpp/third_party/ceres_ohos_arm64/lib/libceres.a`。保持原目录及其换行，不能指向已经接入 Lite 的旧工程。密钥、模型、拍摄数据、Ceres 及生成目录均不入库。

```powershell
$delivery = 'D:\dataset\测试数据\前馈重建训练结果\端侧部署\instantgs'
$devEco = 'D:\Program Files\Huawei\DevEco Studio'
$python = "$HOME\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
$glslang = "$env:TEMP\opencode\glslang\bin\glslang.exe"
pwsh -NoProfile -File .\instantgs\19_build_studio.ps1 -Reference "$delivery\LoopGS-BA-ondevice" -DevEco $devEco -Python $python -Glslang $glslang
```

其他机器可通过 `IGS_LOOPGS_DIR` 和 `DEVECO_HOME` 设置前两个目录，或在参数中明确指定。若 Python 和 glslang 已在 PATH，可省略对应参数。脚本从外部参考工程生成 runtime，执行 ohpm install 和 assembleHap，核对应用包名、原生库及 ArkTS 字节码。产物为 未签名包 `entry/build/default/outputs/default/entry-default-unsigned.hap`，脚本不会安装应用。

### 使用自己的本机调试签名

准备一个与 Studio 包名相同的 DevEco 工程，默认产品已配置本机签名，证书、密钥库和 profile 均使用本机绝对路径。构建脚本读取这个工程的 default 配置，在临时目录中签名，退出时清理临时工程。仓库中的 build-profile.json5 始终无签名。沿用上面的构建环境。

```powershell
$personal = 'D:\ProgramData\DevEcoStudioProjects\MyApplication'
pwsh -NoProfile -File .\instantgs\19_build_studio.ps1 -Reference "$delivery\LoopGS-BA-ondevice" -DevEco $devEco -Python $python -Glslang $glslang -SigningProject $personal
```

产物在 `entry/build/default/outputs/default/entry-default-signed.hap`。脚本核对实际 HAP 的包名和内容，不操作手机。同包名跨签名覆盖可能报 9568332。卸载会清除应用沙箱，换签名前先备份并核验所有素材和模型。

若在 DevEco 中开发，先执行一次上述脚本，再打开本目录。修改训练 C++、GLSL 或补丁后要重新生成 runtime。可以在仓库根目录单独执行下列命令。

```powershell
$env:PATH = "$(Split-Path -Parent $glslang);$env:PATH"
& $python .\instantgs\InstantGS-Studio\prepare.py --reference "$delivery\LoopGS-BA-ondevice"
```

## 改动位置

| 任务 | 直接修改的文件 |
|---|---|
| 快速、均衡、精细档、帧数、位姿前端、完成判定 | [StudioEngine.ets](entry/src/main/ets/services/StudioEngine.ets) |
| 采集、预热、首帧计时与交互 | [Index.ets](entry/src/main/ets/pages/Index.ets)、[StudioStore.ets](entry/src/main/ets/services/StudioStore.ets) |
| 种子、训练计划、密控时点、导出 | [instantgs_mobile.cpp](app_src/instantgs_mobile.cpp) |
| GPU 调度、内存、按段上传与回读 | [igs_vk_trainer.h](app_src/vk_igs/igs_vk_trainer.h) |
| 投影、分箱、排序、前反向、Adam | [igs_train.comp](vk_igs/igs_train.comp)、同级 GLSL、[内核列表](vk_igs/build_shaders.py) |
| 相机轨迹、运动统计、媒体处理 | [原生源码](entry/src/main/cpp/)、[trajectory.patch](trajectory.patch)、[capture.patch](capture.patch) |
| 参考工程桥接、PLY 与 GLES 查看器 | [native.patch](native.patch)、[viewer.patch](viewer.patch)、[prepare.py](prepare.py) |

`entry/src/main/cpp/runtime` 是生成目录。避免在其中维护改动，也不要运行旧工程的着色器脚本来更新 Studio。

## 真机口径

应用标识为 `com.example.myapplication`，与空白模板同名。安装前要确认签名和本地素材备份。查看首页「InstantGS · 本机重建」，从测试素材选择同一条记录。三档最多选 40 个相机。快速档以时间预算控制步数，均衡档 900 步，精细档 1600 步且最多 16 万点。选中精细后可关闭「自适应训练」，改为均匀轮训与固定 320 步高清。拍摄页另有可选的「边拍边算 · 试验」，拍满 40 帧且位姿可用时自动完成快速 240 步或均衡 600 步。录制前还可打开「边看边优化 · 80 步」。快速在第 20 / 40 / 80 步更新，均衡在第 80 步更新。转动暂停新提交，离开查看页停止续训。原始模型保留，重开显示最后保存的版本。见[速度与画质实测](../APP_CHANGES_k9050.md#k9050-38)。

看 `record.json` 的 `firstFrameMs`、`recipe` 和 `training.json` 的首版实际步数。续训另看 `record.json` 的 `refined` 与 `refinedSplats`。要求 `vkTrainComplete=true`、`vkSteps=steps`、`vkTrainFallback=false`、`vkTrainOverflow=0`。比较单个优化时固定步数、素材、相机与渲染条件。
