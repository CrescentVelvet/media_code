# InstantGS Studio 逐项合入记录

2026-12-30 · [构建与开发入口](README.md) · [原包实测与技术说明](../bench/k9050_1230/STUDIO.md)

## 迁移范围

同事提供了最终源码快照，缺少 Git 历史。本表按源码依赖重新拆分，序号表示本仓合入顺序。**91 次源码提交**覆盖工程、算法、默认档位和可选对照，另有构建及核验脚本。单项没有独立耗时或画质结论。参考工程、交付目录、原装应用和此前的 SH1 轨道均保留。

- 完整工程从 `9739f9ea` 开始可构建。Windows 一键入口见 `f1a0f2a3`，对照脚本见 `4f721372`。前面的提交便于审查某个算法和配置的变化，存在共享数据结构和跨提交依赖，不保证每个中间点都能打包运行。
- 训练入口统一为 [StudioEngine.recipe](entry/src/main/ets/services/StudioEngine.ets)。两档共享 45 个字段。快速为 QP480、LIMIT 和动态 BUDGET，精细为 QP1000 和 GROW。训练器也包含未启用的对照内核。LIVE 影响 CPU 的活跃索引遍历，不单独计入 GPU 提速。FUSE 同时控制投影计数与损失融合，本表分开记录两处实现。
- `MASK` 需要 OCC 和 SPARSE，`ATOM` 需要 MASK 和 WARP，`BANK` 需要 MERGE。WAVE2 需要 DUO 与 TUNE 或 BLOCK。当前 SH3 路径要求 VKELL、GPUD、BANK 和 PREVIEW。GROUP 按通道组织高阶系数。停用一个开关时先检查 [Execute](app_src/instantgs_mobile.cpp) 和 [RunSegment](app_src/vk_igs/igs_vk_trainer.h) 的组合约束。做独立消融应在完整工程上控制变量。
- 执行 `git show 6bb08316 -- instantgs/InstantGS-Studio` 可查看 BANK 的主机转置、GPU 访问和档位变更。其他项替换哈希即可。部分对照项共享着色器主体，各自提交注册入口和管线选择。

## 两次干净构建的核验结果

| 核验 | 结果 |
|---|---|
| 源码 | 49 个工程文件中，43 个与交付源码逐字节相同。调整了忽略规则、目标 SDK、prepare.py 和着色器生成器。新增补丁属性及从原大补丁中抽出的 8 个原生文件改动 |
| 运行时 | 外部 LoopGS 原生目录 649 个文件。生成后与交付版 runtime 的 658 个文件逐一比对，全部相同。4 个 ArkTS 文件、10 个 GLSL / comp 文件、6 个训练 C++ / 头文件均相同 |
| 着色器 | glslang 16.7.0 编译 Vulkan 1.1 的 74 个训练入口和 1 个独立 probe。两个生成头完全一致。本机缺少 spirv-val，未做该工具的独立检查 |
| 工作区构建 | SDK 26.0.0.105，compatibleSdkVersion 保留 6.1.1(24)。未签名 HAP 13,381,495 字节。与同事源码的本机构建相比，12 个成员中 11 个相同。原生库短 256 字节，能看到 10 处 Ceres / Eigen 编译路径差异 |
| 同路径复建 | 对 `9739f9ea:instantgs/InstantGS-Studio` 执行 git archive，在先前构建同事工程的绝对路径重新生成并构建，34 个任务全新执行。两个 HAP 解包后 12/12 个成员逐字节一致，含 libentry.so 和 modules.abc。压缩包本身的 SHA-256 不同 |
| 设备 | 没有安装或重新计时。手机原装包为 SDK 26.0.1.130。历史耗时来自该原包。同路径验证对象为两次使用同一台机器和 SDK 的本机构建 |

同路径原生库 SHA-256 为 `4e17537bf343cb932a52ab344d5a8be878ca4350ea86f9e12e083b1a6d4c871c`。ArkTS 字节码 SHA-256 为 `f022b4ffb7e5ac5d6780211273b086e5cc374fe66ab87e5460ed52ce4b3daf6b`。生成训练头 SHA-256 为 `aaf38028d4f9e5ac24e69a4be4a0ed9933118c000af5a7af86675c3118622be9`。

在 [README](README.md) 的 PowerShell 环境下检查本次导入。此命令面向原始基线，后续主动修改算法时预期会报告差异。

```powershell
& $python .\instantgs\bench\k9050_1230\verify_studio.py --delivery $delivery
```

要对比 HAP 全部成员，可加 `--studio` 指向重新构建的目录，配合 `--same-path-hap` 指向相同 SDK、相同绝对路径下先前产出的参考包。不要用不同路径的库摘要判定训练结果。

**快速预算的计时起点**　在 [Index.run](entry/src/main/ets/pages/Index.ets) 点击时记录 tapped。[reconstruct](entry/src/main/ets/services/StudioEngine.ets) 计算预算用 `posed - tapped`，记录的 frontMs 仅含 `posed - start`。例如首轮只用 frontMs=478 ms 回代得到 BUDGET89，实测保存的是 BUDGET88。复现应读完整 recipe，不能只靠 frontMs 推断。四轮除动态预算外的字段全部吻合。预算上下限为 10 和 91 个 100 ms 单位。

## 应用与原生基础

| 序号 | 提交 | 入口或开关 | 变化 | 主要文件 |
|---:|---|---|---|---|
| 1 | `2b9677e2` | 项目 | 建立独立 Studio 工程与 HarmonyOS 26.0.0 构建配置 | 工程与资源 |
| 2 | `c5b0453c` | 桥接 | 以精简原生补丁交接标定位姿、RGB 和稀疏点 | `native.patch` |
| 3 | `10610188` | 采集 | 在 AR 采集中按运动与跟踪状态筛选帧 | `capture.patch`、`studio_motion.h` |
| 4 | `e0c8cfda` | 回看 | 封装端侧视频编码和素材回看 | `studio_media.cpp`、`studio_media.h` |
| 5 | `1cb8afc7` | 轨迹 | 按重投影误差与覆盖率在 AR 先验和 Schur BA 间选轨迹 | `studio_trajectory.h`、`trajectory.patch` |
| 6 | `9c1c8aaf` | 显示 | 为 PLY 和 GLES 查看器接入按视线求色的 SH3 纹理 | `viewer.patch` |
| 7 | `ce2a85a6` | 素材 | 隔离素材、模型与可重复重建的记录 | `StudioStore.ets` |
| 8 | `a5b816c4` | 前向探针 | 保留 Vulkan 独立前向探针和逐像素校验接口 | `igs_vk_forward.h`、`igs_raster_forward.comp` |
| 9 | `1b8626e0` | 矩阵实验（对照） | 隔离可选的 NNRt 矩阵与矩归约实验头 | `igs_nnrt_matrix.h`、`igs_nnrt_moments.h` |
| 10 | `cf26172b` | 基础内核 | 接入共享投影缓冲和 SH1 可微光栅基础内核 | `igs_bank.glsl`、`igs_train.comp` |
| 11 | `4b95847d` | 调度 | 建立 Vulkan 设备、管线调度和段内溢出检查 | `igs_vk_trainer.h` |
| 12 | `143533b9` | 训练入口 | 接入双视角步号、训练状态和场景导出 | `instantgs_mobile.cpp`、`instantgs_mobile.h` |

## 训练正确性和相机输入

| 序号 | 提交 | 入口或开关 | 变化 | 主要文件 |
|---:|---|---|---|---|
| 13 | `f8d7f658` | 尺度梯度 | 在参数归并时用尺度导数 gs 替代水平导数 gu | `igs_train.comp` |
| 14 | `39cc0fdc` | 步号校验 | 单步回归时隔离未命中本轮的历史梯度 | `instantgs_mobile.cpp` |
| 15 | `d89297cd` | 溢出标志 | 跨视角保留本次提交中先前发生的分箱溢出 | `igs_train.comp` |
| 16 | `1dde313e` | 有限值校验 | 拒绝非有限梯度和无效的单步数值检查 | `instantgs_mobile.cpp`、`igs_train.comp` |
| 17 | `e62738ef` | 相机 | 接入最多 40 个关键帧的位姿前端与 Vulkan 完成检查 | `StudioEngine.ets` |
| 18 | `2275b67d` | 线程池 | 固定八个参与线程以避免低分辨率任务跨代等待 | `instantgs_mobile.cpp` |

## 初始化、椭球和训练计划

| 序号 | 提交 | 入口或开关 | 变化 | 主要文件 |
|---:|---|---|---|---|
| 19 | `e83714ef` | WIDE | 以全部训练相机为锚点并按空间邻近选择支持视角 | `instantgs_mobile.cpp` |
| 20 | `0b5c915e` | BOOST | 提高基础学习率并按双视角进度衰减 | `instantgs_mobile.cpp` |
| 21 | `43dd6392` | ANISO | 将三轴尺度接入椭球投影和独立 Adam 矩 | `instantgs_mobile.cpp`、`igs_train.comp` |
| 22 | `2c4cd36b` | AXIS | 沿最长主轴分裂并重置子点的优化状态 | `instantgs_mobile.cpp` |
| 23 | `37e3d39a` | SLIM | 限制快速档初始采样和活跃高斯容量 | `instantgs_mobile.cpp` |
| 24 | `cce0985e` | PYR | 增加四分之一分辨率训练层和三级调度 | `instantgs_mobile.cpp` |
| 25 | `84cb3f6b` | LIVE | 让 CPU 路径按活跃索引并行处理高斯 | `instantgs_mobile.cpp` |
| 26 | `6f1367e9` | ROT | 在投影和反向中训练归一化旋转四元数 | `instantgs_mobile.cpp`、`igs_train.comp` |
| 27 | `b8b0c8d9` | LATE | 延长低分辨率阶段至总步数的五成和八成 | `instantgs_mobile.cpp` |
| 28 | `fbee817b` | CUT | 把训练包围范围因子限制为 2.25 | `instantgs_mobile.cpp`、`igs_train.comp` |
| 29 | `1fe3b7b2` | MIP | 对椭球滤波面积进行透明度补偿并反传行列式梯度 | `instantgs_mobile.cpp`、`igs_train.comp` |
| 30 | `7220f045` | PREVIEW | 按需创建管线并跳过出模前的训练图回放 | `instantgs_mobile.cpp` |
| 31 | `058424a6` | VKELL | 将椭球几何参数绑定至 Vulkan 训练管线 | `instantgs_mobile.cpp` |

## GPU 数据流、光栅、损失与更新

| 序号 | 提交 | 入口或开关 | 变化 | 主要文件 |
|---:|---|---|---|---|
| 32 | `5f37ed56` | 分段上传 | 按双视角计划分段传图并重映射局部视角编号 | `instantgs_mobile.cpp` |
| 33 | `8a839014` | FASTVK | 以椭圆和 tile 最小距离剔除无贡献分箱 | `instantgs_mobile.cpp`、`igs_train.comp` |
| 34 | `852a63dc` | REFILL | 按可见次数抑制单次尖峰并回收弱点槽位 | `instantgs_mobile.cpp` |
| 35 | `44376128` | OCC | 记录最后有效命中并提前结束遮挡区域的反向扫描 | `igs_vk_trainer.h`、`igs_train.comp` |
| 36 | `cb85f6e7` | SPARSE | 用子组投票跳过无贡献的反向项 | `igs_vk_trainer.h`、`igs_train.comp` |
| 37 | `962fbc6a` | 常驻 | 跨 Vulkan 提交段保留高斯和优化器状态 | `instantgs_mobile.cpp`、`igs_vk_trainer.h` |
| 38 | `445f440f` | GPUD | 在 GPU 完成密控分类、阈值选择、前缀扫描和重排 | `instantgs_mobile.cpp`、`igs_vk_trainer.h`、`igs_density.glsl` |
| 39 | `323c7a7c` | WARP | 用 32 路子组交换加速短 tile 的深度排序 | `igs_vk_trainer.h`、`igs_train.comp` |
| 40 | `5306513d` | FUSE | 将投影与 tile 计数合为单次调度 | `igs_vk_trainer.h`、`igs_train.comp` |
| 41 | `d3774b30` | 损失融合 | 合并基础损失、SSIM 尾部导数和误差归约 | `igs_vk_trainer.h`、`igs_train.comp` |
| 42 | `629c8eec` | TUNE | 按金字塔层级选择分块反向和共享缓存 | `instantgs_mobile.cpp`、`igs_vk_trainer.h`、`igs_train.comp` |
| 43 | `faebe642` | MERGE | 在第二个视角归并参数时合并 Adam 更新 | `igs_vk_trainer.h`、`igs_train.comp` |
| 44 | `161fb11f` | MASK | 按像素保存命中位掩码供反向重用 | `igs_vk_trainer.h`、`igs_train.comp` |
| 45 | `4a6d914d` | PICK | 按 tile 长度自适应切换秩排序和比较网络 | `instantgs_mobile.cpp`、`igs_vk_trainer.h`、`igs_train.comp` |
| 46 | `572970f3` | LOCAL | 优先选择设备本地的 Vulkan 内存类型 | `instantgs_mobile.cpp`、`igs_vk_trainer.h` |
| 47 | `38639ab5` | ATOM | 用 GPU FP32 原子加汇聚跨 tile 的参数梯度 | `instantgs_mobile.cpp`、`igs_vk_trainer.h`、`igs_train.comp` |
| 48 | `6bb08316` | BANK | 按相邻 32 个高斯转置字段以合并内存访问 | `instantgs_mobile.cpp`、`igs_vk_trainer.h`、`igs_bank.glsl` |
| 49 | `839147ac` | DUO | 让单通道并行处理同列两个像素 | `igs_vk_trainer.h`、`igs_train.comp` |

## 外观、排序、密控与分层调度

| 序号 | 提交 | 入口或开关 | 变化 | 主要文件 |
|---:|---|---|---|---|
| 50 | `355fea33` | CHROMA | 降低 RGB 与球谐颜色的相对更新步长 | `igs_train.comp` |
| 51 | `ca987085` | STEREO | 用多基线逆深度粗搜和局部细化初始化种子 | `instantgs_mobile.cpp` |
| 52 | `a0bf5247` | TRACKS（对照） | 保留以稀疏轨迹和边界补种的初始化对照 | `instantgs_mobile.cpp` |
| 53 | `8a607e90` | STRETCH | 提高主轴尺度学习率以调整椭球覆盖 | `igs_train.comp` |
| 54 | `a99a8600` | MORTON | 按三维 Morton 编码对种子做稳定空间排序 | `instantgs_mobile.cpp` |
| 55 | `64ccbaa2` | SIBLING | 在 CPU 和 GPU 压紧时将同源子点相邻写回 | `instantgs_mobile.cpp`、`igs_density.glsl` |
| 56 | `11728075` | WAVE2 | 在 84 和 168 层并行合成四段有序高斯列表 | `instantgs_mobile.cpp`、`igs_vk_trainer.h`、`igs_wave.glsl` |
| 57 | `6b664950` | LIGHT | 在高分辨率前向中就地排序不超过 128 项的短列表 | `instantgs_mobile.cpp`、`igs_vk_trainer.h`、`igs_train.comp` |
| 58 | `49f34ca1` | SH3 | 按训练进度启用二阶和三阶球谐并导出方向外观 | `instantgs_mobile.cpp`、`igs_vk_trainer.h`、`igs_higher.glsl`、`igs_train.comp` |
| 59 | `711a65da` | GROUP | 按颜色通道分组访问和更新高阶球谐系数 | `igs_vk_trainer.h`、`igs_train.comp` |
| 60 | `cf5a86c4` | AFFINE | 将 SSIM 邻域导数整理为仿射式以减少缓存读写 | `igs_vk_trainer.h`、`igs_train.comp` |
| 61 | `a69c3e98` | EMA95 | 以 0.95 指数均值平滑末轮三轴尺度和透明度 | `instantgs_mobile.cpp`、`igs_density.glsl`、`igs_train.comp` |
| 62 | `d1d7c178` | GRID84 | 为多相机种子网格设置 84000 采样预算 | `instantgs_mobile.cpp` |
| 63 | `a09f3eef` | KEEP44 | 按置信度、边缘和支持视角保留 44000 个种子 | `instantgs_mobile.cpp` |
| 64 | `37de672b` | CELL | 对同一空间网格内的重复候选递减加权 | `instantgs_mobile.cpp` |
| 65 | `877af5fd` | FLAT42 | 沿种子相机方向将初始厚度设为切向尺度的 42% | `instantgs_mobile.cpp` |
| 66 | `d4d8f40c` | RAMP | 由剩余增密次数和实时点数反推增长率 | `instantgs_mobile.cpp` |
| 67 | `2beb9fbb` | CL06 | 在末轮按最近训练相机距离限制过大高斯 | `instantgs_mobile.cpp`、`igs_density.glsl` |

## 附带的对照路径，默认均关闭

| 序号 | 提交 | 入口或开关 | 变化 | 主要文件 |
|---:|---|---|---|---|
| 68 | `097e2389` | PATCH（对照） | 保留块内局部损失对照内核 | `igs_vk_trainer.h`、`igs_loss.glsl` |
| 69 | `76f00368` | POOL（对照） | 保留降采样池化损失对照内核 | `igs_vk_trainer.h`、`igs_pool.glsl` |
| 70 | `8cb5d691` | BAND（对照） | 保留条带式可分离损失对照内核 | `igs_vk_trainer.h`、`igs_band.glsl` |
| 71 | `2561252b` | TWIN（对照） | 保留跨像素子组反向对照内核 | `igs_vk_trainer.h`、`igs_twin.glsl` |
| 72 | `ad17fb93` | SPAN（对照） | 保留跨像素区间归约对照 | `igs_vk_trainer.h` |
| 73 | `29041ab1` | REG（对照） | 保留寄存器排序对照路径 | `igs_vk_trainer.h`、`igs_train.comp` |
| 74 | `a670d11e` | COOP（对照） | 保留协作排序对照路径 | `igs_vk_trainer.h` |
| 75 | `358a937a` | 梯度对照（对照） | 接入绝对梯度排名的反向对照 | `igs_vk_trainer.h` |
| 76 | `59b50b06` | 矩归约对照（对照） | 接入投影矩打包、还原与梯度对照 | `igs_vk_trainer.h` |
| 77 | `2cbafc7f` | DOT（对照） | 保留子组点积反向对照 | `igs_vk_trainer.h` |
| 78 | `6033e6ea` | MATPAIR（对照） | 保留成对矩阵收缩对照 | `igs_vk_trainer.h` |
| 79 | `450d153f` | FETCH（对照） | 保留按需取数的反向对照 | `igs_vk_trainer.h` |
| 80 | `7c182f32` | 双目对照（对照） | 接入分视角暂存参数的对照路径 | `igs_vk_trainer.h` |
| 81 | `4ee1716e` | STRIP（对照） | 保留条带粒度反向对照 | `igs_vk_trainer.h` |
| 82 | `4e296136` | PIXEL（对照） | 保留像素粒度反向对照 | `igs_vk_trainer.h` |
| 83 | `dacc5a03` | LANE（对照） | 保留通道归约的反向对照 | `igs_vk_trainer.h` |
| 84 | `01f7f0e7` | LANEADD（对照） | 保留通道内加法的反向对照 | `igs_vk_trainer.h` |
| 85 | `a7ff61a9` | ROW（对照） | 保留按行归约的反向对照 | `igs_vk_trainer.h` |
| 86 | `91edfca4` | 联合对照（对照） | 接入短列表排序与低分辨率联合前向对照 | `igs_vk_trainer.h` |

## 产品档位、预热和完整工程

| 序号 | 提交 | 入口或开关 | 变化 | 主要文件 |
|---:|---|---|---|---|
| 87 | `c6f98248` | GROW | 精细档采用 1000 步并放宽增长上限至 12 万点 | `instantgs_mobile.cpp` |
| 88 | `0be641d1` | LIMIT | 快速档从首帧目标扣除前端时间并动态截断 480 步 | `instantgs_mobile.cpp` |
| 89 | `65c7a0fe` | 页面 | 接入 Studio 采集、重建、查看和首帧计时页面 | `Index.ets` |
| 90 | `104d30f7` | 预热 | 训练时预建暂停的 GL 表面并复用查看组件 | `Index.ets` |
| 91 | `9739f9ea` | 构建 | 从外部 LoopGS 和仓内着色器生成隔离的 Studio 运行时 | `CMakeLists.txt`、`prepare.py` |

## 构建和回归检查

| 序号 | 提交 | 入口或开关 | 变化 | 主要文件 |
|---:|---|---|---|---|
| 92 | `f1a0f2a3` | Windows | 提供 Studio 未签名构建和包内容检查入口 | `19_build_studio.ps1` |
| 93 | `4f721372` | 复核 | 校验 Studio 交付源码、运行时和同路径 HAP 内容 | `verify_studio.py` |
