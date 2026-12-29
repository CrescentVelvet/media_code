# InstantGS 落端侧（Kirin 9050 / HarmonyOS）可行性评估

> 2026-12-29。对象是官方仓 `~/repos/InstantGS` @ `e2a14b9`，本机复现见 [README_wsl.md](README_wsl.md)，原理与对比见 [NOTES.md](NOTES.md)。
> 参照物是 2026-12-22 到 12-28 把 FineSplat B005 落到 Mate 90 Pro Max（Kirin 9050）的那套工程，改动清单在 `finesplat/APP_CHANGES_k9050.md`。

## 0. 结论

1. **走不了 FineSplat 的 NPU 路线。** FineSplat 端侧是「一次前向、固定形状、分段喂给 NNRt」；InstantGS 是一次 500–1600 步的逐场景优化循环，每一步有可微光栅化前向与反向、梯度原子累加、Adam（官方还带 MXINT8/MXFP8 量化状态）、结构张量与 kNN 统计、分裂剪枝决策和 radix sort。NNRt 只能执行静态形状、无原子读写的单图推理，装不下这种迭代控制流，这部分没有可以映射的段。
2. **可以在手机 GPU 上重写，但不是移植，是重写。** 官方训练栈约 15,500 行 C++/CUDA，其中 CUDA 9,800 行、31 个文件用到 atomicAdd / warp shuffle / `__half2` / CUDA Graph 一类 `sm_80+` 特性。手机侧现有的可复用资产只有 GLES 前向渲染器（无梯度）、`vk_fa2` 的 Vulkan 前向注意力内核（B005 用）、以及 App 原本的 Appearance Refit（单步颜色残差烘焙，不是梯度优化，默认关闭）。没有可微光栅器、训练用 Adam、密度控制或 GPU 排序基建。
3. **性能量级估算：10 视角 704²、1000 步，手机 GPU 上大约 15–60 秒。** 依据见 §2。达不到论文的亚秒，也达不到 B005 快速档的 17.8 秒以下，只能算「手机本地几十秒出一版高保真重放」。
4. **更关键的是产品价值：对现在的 10 视角稀疏采集，InstantGS 明显弱于 B005。** 同一批 26 例配对：留出视角 B005 20.70 dB、InstantGS 15.77 dB（输入视角反过来 25.42 对 39.79，见 NOTES §6）。即使零成本搬到手机，它也替代不了 B005。它真正有价值的是稠密采集（40–60 帧），手机上 60 帧环拍正好是这一类。

## 1. 两条路线对比

| | FineSplat B005 落端侧（已做） | InstantGS 落端侧 |
|---|---|---|
| 计算形态 | 一次前向，34 项固定链 | 逐场景迭代优化 500–1600 步 |
| 权重 | 239.6M，训练好直接部署 | 无预训练权重 |
| 输入 | 10 视角 + 采集位姿 | 位姿 + 初始化（COLMAP 稀疏点，或 B005 高斯） |
| 手机上的执行单元 | NPU 19 段 OMC + Vulkan FA2 + CPU 解码 | 只能是 GPU 计算着色器（Vulkan compute 或 GLES 3.1 compute） |
| 现有代码可复用 | CANN/omg 工具链、NNRt 封装、Vulkan 内核、GLES 查看器 | 只有 Vulkan/GLES 的 GPU 编程经验与查看器 |
| 我们实测的耗时 | 高清 768²/10 视角链 27.4 s；快速 640²/10 视角一站式 17.8 s | 无端侧实现；估算见 §2 |
| 产物质量（10 视角） | 留出 20.70 dB | 留出 15.77 dB |

## 2. 端侧耗时的量级估算

**已知锚点**

| 量 | 数值 | 来源 |
|---|---|---|
| InstantGS 1000 步，10 视角 704²，16.8 万高斯 | 0.64 s（3090） | `~/output/instantgs_results/hisi/case10_nopose_recentered/results.json` |
| 同上，其余海思 case（10–78 万高斯） | 0.8–0.86 s | README_wsl.md |
| InstantGS 1000 步，40 帧 1439×1919 | 2.97 s（3090） | README_wsl.md（Remy） |
| 峰值显存，16.8 万高斯 | 1.67 GB（3090） | 同上 results.json |
| 单视角光栅化前向，102.4 万高斯，704²，SH1 | 5.5 ms（3090，gsplat，含排序） | 本次实测 |
| 单视角查看器渲染前向，95.4 万高斯，605² / 403²，SH1 | 14–31 ms（Kirin 9050，GLES，含排序与呈现） | APP_CHANGES §14、§16，查看器 metrics |
| 单视角 Vulkan FA2 注意力有效吞吐 | 约 0.13 TFLOP/s（Kirin 9050，Stage-1 全注意力） | APP_CHANGES §13 拆解反推 |

**推算**

- 光栅化前向一项，手机 / 3090 ≈ 4–6 倍。反向有梯度原子累加，对带宽更敏感（手机内存带宽比 3090 低一个量级以上），按 2–4 倍于前向、且相对更慢计，整条训练回路按 10–30 倍计。
- 3090 上 1000 步 0.64 s，乘 10–30 → **10 视角 704² 约 6–20 秒**；再算上每步的 kernel 启动与同步开销（1000 步 × 每步约 10 个 kernel，手机驱动每次提交数十 µs 量级）、没有 CUDA Graph、没有持久线程，保守取 **15–60 秒**。稠密 40 帧 1439×1919（3090 2.97 s）对应 **1–3 分钟**。
- 这是「写得好」的 Vulkan 实现的下限估计。若只做最简版（低分辨率、SH0/1、关闭 kNN 与部分密度控制、少步数），可以更快，但就不是 InstantGS 的完整算法，质量要重新评估。

**内存**

- 1M 高斯：参数约 118 MB（FP16，SH1 约 27 个系数），梯度同量级，Adam 两个状态再翻倍，加排序键与 tile 缓冲，合计约 0.5–0.8 GB；16.8 万高斯约 0.1–0.2 GB。
- Kirin 9050 第三方 App 的图形内存（ION）在 B005 上已经实测吃紧：亮屏采集后进程仍占约 1 GB，链路再加约 0.66 GB 就出现分配失败（`README_k9050_deploy.md` 约束 30）。因此端侧版必须把高斯数压到 30 万以内、并把优化器状态量化（官方本身就是 MXINT8/MXFP8）才有共存空间；1M 高斯档在手机上内存风险很高。

## 3. 要重写什么（如果要做）

按官方 `instantgs/` 目录逐个对照：

| 模块 | 官方文件 | 端侧难点 |
|---|---|---|
| 投影与 binning | `rasterizer/projection.cuh`、`binning.cu`、`tile_schedule.cuh` | 排序开源可白嫖（我们已有 Vulkan 排序经验），tile 调度可按 tile 分派到 compute workgroup |
| 前向与反向光栅化 | `rasterizer/forward.cu`、`backward.cu`、`backward_step.cu`、`tile_walk.cuh` | 反向要对 xyz/scale/rot/opacity/SH 做原子累加。Vulkan 浮点原子加依赖扩展（`VK_KHR_shader_atomic_float`/`SPV_EXT_shader_atomic_float_add`），Maleoon 是否支持需实测；不支持就要退回定标整数原子或用两遍规约，代价明显 |
| 优化器与量化 | `training/adam.cuh`、`optimizer_kernels.cu`、`common/quantization.cuh` | MXINT8/MXFP8 自实现量化（位操作 packExponent）可以照搬逻辑，但要注意 GPU 整数性能与对齐 |
| 密度控制 | `densification/*.cu`（结构张量、统计窗口、探针、剪枝选择）、`training/knn.cu` | kNN 和分段规约/排序是手机最不友好的部分；官方还有 3×3×3 探针统计，需要额外显存与多次 pass |
| 其他 | `common/radix_sort.cu`、`tile_walk`、`launch_graph` | 排序需要重写；CUDA Graph 对应物在手机是手动预录 command buffer |

工作量的参照：B005 的 Vulkan FlashAttention（一个内核，无反向）就占了端侧工作中数天；一个可微 3DGS 训练器是十倍以上的代码面，且每类 kernel 都要重新调内存布局与 workgroup 划分。**量级是数周到数月，并且需要先做一个最小原型验证 GPU 原子与带宽是否够用。**

## 4. 手机上已有的相关能力

- 查看器是 GLES 3.1 前向渲染器（`gs_renderer.cpp`），只能渲染，不能回传梯度。
- `vk_fa2` 是 B005 用的 Vulkan 前向注意力，无反向。
- 原 LoopGS 工程自带 **Appearance Refit**（`gs_refit.cpp`/`refit_fit.cpp`）：一次渲染后按输入视角的残差给每个高斯的颜色做单步修正（DC + 斜率项，`steps=1`，6 线程 CPU 烘焙），**默认关闭**（第二个 EGL 上下文与 6 核 CPU 争抢），且只改颜色、不改几何、不是梯度优化。它是端侧目前唯一接近「逐场景优化」的东西，可以看作 InstantGS 的极小特例，不能当 InstantGS 的底座。
- 采集端已有 AR 位姿与深度（Depth-Anything-V2），不需要 COLMAP 就能给 InstantGS 用：混合实验证实「采集位姿 + B005 高斯初始化」可以不依赖 SfM 运行，纯 InstantGS 才需要 COLMAP 的位姿与稀疏点。

## 5. 按目标选方案

| 目标 | 建议 | 代价 |
|---|---|---|
| 端侧一站式重建质量（10 视角） | **不做 InstantGS 端侧**，继续 B005 前馈；快速档 640²/10 视角约 17.8 s | 已达成 |
| 手机上对 B005 结果是「再清晰一点」 | 最轻的是把 App 现有 Appearance Refit 打开/把 B005 输出用 InstantGS 式思路做颜色精修；或 PC/云端跑 InstantGS 精修后回传（已有 100 步 19.47 dB、1000 步 19.54 dB 留出，输入视角 37.67 dB） | 精修会掉留出质量（比纯 B005 低 1 dB 多），需要锚定正则 |
| 端侧做稠密采集（60 帧环拍）的高保真重放 | 这是 InstantGS 唯一能赢 B005 的场景（输入视角 40 dB 级）。先做「最小可微光栅器」原型：1 帧、约 10 万高斯、SH0、无密度控制，测手机 GPU 单步前向+反向耗时，校准 §2 的估算 | 原型数天；完整版数周到数月 |
| 云端/PC 出结果 | 现有链路已通：InstantGS 在 3090 上 0.86–2.97 s，手机只负责采集与查看 | 需网络与服务端 |

## 6. 建议先做的两件事（如果要继续）

1. 在 PC 上用手机 60 帧采集（同一段带 AR 位姿的数据）把 InstantGS 跑起来，量化它相对 B005 的收益：预期输入视角保真度大幅提高，但留出视角仍低于 B005。先看收益是否值得端侧重写。
2. 写一个最小 Vulkan compute 原型，只包含「投影 + 排序 + 前向 + 反向 + 一次 Adam」，在 10 万高斯、704² 上测单步耗时与显存，验证浮点原子是否可用。用实测值替换 §2 的估算后再决定投入。