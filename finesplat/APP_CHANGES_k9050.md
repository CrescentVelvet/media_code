# App 侧改动清单（LoopGS-BA-ondevice-harmonyos → B005 自训模型）

App 工程不在 git 里（工作副本 `C:\code\LoopGS-BA-ondevice-harmonyos`，备份副本
`D:\dataset\测试数据\前馈重建训练结果\端侧部署\LoopGS-BA-ondevice-harmonyos`，两边应保持一致）。
本文件记录为了跑通 B005 对 App 做的全部改动：改了哪里、为什么、怎么验证的。重建 App 工作副本时按此清单逐条核对。

- 我们自己新增的源文件整份保存在 [`app_src/napi_b005_bench.cpp`](app_src/napi_b005_bench.cpp)（每次改动后同步覆盖）。
- 其余改动是对原作者文件的局部修改，下面给出文件、函数和代码片段。
- 行号会漂移，一律按「函数名 / 锚点字符串」查找。

<a id="summary"></a>

## 0. 改进总览（2026-12-22 → 2026-12-28）

目标是手机端一站式重建少于 10 s，查看器拖动流畅、静止清晰。下表按时间顺序列出全部改动和真机效果，耗时均为 Kirin 9050 真机实测，细节见对应章节。§1–§8 是把模型接进 App 并跑通，§9–§13 是在不改模型、不降画质的前提下压缩 768² 高清链的耗时，§14 用更少的输入视角和更低的分辨率另开一档快速模式，并提高查看器的交互帧率。

| 日期 | 改动 | 章节 | 效果 |
|---|---|---|---|
| 12-24 | 修正高斯颜色系数的排列；`cameras.json` 增加 `width/height`，查看器取景与原图对齐 | §2 §3 | 查看器截图与 PC 渲染 24.3 → 29.65 dB，PLY 颜色恢复标准 |
| 12-24 | 一站式结果页显式加载场景；重建期间显示进度 | §5 | 重建完成后可以拖动查看，不再是占位图 |
| 12-24 | 拍摄结束后释放模型缓存；重建期间隐藏取景组件 | §4 | 释放约 22 MB；配合 Stage-2/3 逐视角段（README 约束 36），亮屏一站式重建不再出现张量分配失败 |
| 12-27 | Stage-2/3 改为批量 NPU 段（每批 2 / 5 视角） | §9 | 768² 链 40.36 s，与逐视角基线 40.14 s 持平，减少加载与调用次数 |
| 12-27 | 独立 Vulkan 线程做 GPU 注意力，与 NPU 段逐视角、逐组流水重叠 | §10 | 40.36 → 32.12 s（约 −20%） |
| 12-27 | 合并相邻的 post/pre 段，链 45 → 34 项，NPU OMC 30 → 19 段 | §11 | 32.28 → 30.66 s |
| 12-27 | Stage-1 GPU 输出直接写成 token-major，缓冲按写入范围 flush | §12 | 30.73 → 30.62 s（噪声内）；GPU job 14.08 → 13.12 s |
| 12-27 | GPU 链 q/k/v/ctx 全程 token-major，去掉首尾转置 | §13 | 30.46 → 29.43 s；`B005_RECON` 回归 30.04 s |
| 12-28 | 新增快速档 640² / 4 视角：单独导出 19 段模型，去掉固定等待，异步预加载下一段 | §14 | 一站式含场景加载 7.84 s（7.68–7.97 s），高清档保持约 30 s |
| 12-28 | 高清档从 Stage 2 起同样预加载下一段 | §16 | 高清链 29.07 → 27.35 s，输出 cos 不变 |
| 12-28 | 快速档改为 640² / 10 视角（4 视角让未输入的中间视角掉约 4 dB） | §15 §16 | 一站式 17.73 / 17.82 s；同一批帧 PSNR 24.81 dB，4 视角为 22.28 dB，高清 28.70 dB |
| 12-28 | 查看器：640² 场景超过 60 万高斯时拖动沿用高清档参数 | §16 | 95 万高斯拖动 31.7 → 71.2 FPS，P95 38 → 21 ms |
| 12-28 | 查看器只在拖动和松手过渡期降低绘制分辨率、收缩高斯，静止恢复 1008² | §14 | 同一高清场景 403² 渲染 19.4 → 42.6 FPS；最终包快速档 43.6 FPS、高清档 45.8 FPS |

两档现状：**快速 640² / 10 视角约 17.8 s，高清 768² / 10 视角约 27.4 s**。同一段采集上快速档 PSNR 比高清低 1.1 到 4.1 dB（随场景变化，见 §15），4 视角的旧快速档约 7.8 s 但中间视角明显重影，已停用。§9–§13 的每一步都核对了输出 cos（xyz ≥ 0.996，其余 ≥ 0.9987），高清链的画质没有因提速改变。快速档画质下降的来源见 [§15](#fast_quality)。
## 1. B005 推理与相机接入（新增）

| 文件 | 改动 |
|---|---|
| `entry/src/main/cpp/napi_b005_bench.cpp` | 新增。`MakeChainGpu`（768² GPU 注意力链，stage1 单视角 4 段 + stage2/3 逐视角 post/pre 段 + GPU 注意力步 + DPT 两段）、`MakeChain`（256 整段 NPU 链）、`runB005Bench`、`runB005Recon`（采集产物 → scene.ply + cameras.json）、dump/探针支持。整份源码见 `app_src/` |
| `entry/src/main/cpp/CMakeLists.txt` | 源文件列表加 `napi_b005_bench.cpp` |
| `entry/src/main/cpp/napi_bench.cpp` | 顶部声明 `napi_value RunB005Recon(...)`；napi 属性表注册 `runB005Recon`（`runB005Bench` 在本文件内注册） |
| `entry/src/main/cpp/types/libentry/Index.d.ts` | 声明 `runB005Bench(...)`、`runB005Recon(...)` |
| `entry/src/main/ets/pages/Index.ets` | 自动化目标 `B005_BENCH / B005_BENCH_GPU / B005_BENCH768 / B005_BENCH_GPU768 / B005_DUMP / B005_DUMP_GPU / B005_RECON / PROBE` |
| `entry/src/main/resources/rawfile/bundle/` | 模型与测试向量（`manifest.tsv`，由 101 号生成） |

## 2. 高斯颜色系数的排列（已修，否则查看器颜色错、PLY 非标准）

`napi_b005_bench.cpp` 的 `WriteB005Scene`：模型输出 `feature[N,4,3]` 是 `[系数, 通道]`，App 的 `f_rest[9]`
是通道优先 `[R1..R3, G1..G3, B1..B3]`：

```cpp
g.f_rest[0 * 3 + k] = feat[i * 12 + 3 + k * 3 + 0];   // R 的 3 个高阶项
g.f_rest[1 * 3 + k] = feat[i * 12 + 3 + k * 3 + 1];   // G
g.f_rest[2 * 3 + k] = feat[i * 12 + 3 + k * 3 + 2];   // B
```

## 3. 查看器取景与原图对齐（cameras.json 增加 width/height）

| 文件 | 函数 / 锚点 | 改动 |
|---|---|---|
| `gs_ply.h` | `struct CameraPose` | 增加 `float width = 0.0f; float height = 0.0f;` |
| `gs_ply.cpp` | `WriteSceneJson` | 每个相机在 `K` 之后写 `"width"`、`"height"`（仅当 >0） |
| `gs_ply.cpp` | `LoadCamerasJson` | 解析标量 `width` / `height`（用 `strtof`；`ParseJsonFloatArray` 只认 `[..]`） |
| `gs_renderer.cpp` | `ApplyCameraFromPose` | `p.width/p.height > 1` 时 `kRefW/kRefH` 直接取它们；否则退回 `2*max(cx,cy)` 估算 |
| `napi_b005_bench.cpp` | `WriteB005Scene` | `cams[v].width = cams[v].height = ctx->res` |

原因：查看器用 `2×max(cx,cy)` 反推边长，case1 得 763.2（真实 768），焦距偏大 0.6%，截图与 PC 渲染只有 24.3 dB；修后 29.65 dB。

## 4. 拍摄阶段内存释放

| 文件 | 函数 / 锚点 | 改动 |
|---|---|---|
| `gs_pipeline.cpp` | 文件末尾、`namespace loopgs` 内 | 新增 `void PipelineEvictAllCachedModels() { GetPipelineModelCache().EvictAllIdle(); }` |
| `gs_pipeline.h` | `namespace loopgs` 末尾 | 声明 `PipelineEvictAllCachedModels()` |
| `gs_ar_capture.cpp` | `ArOverlapDrainAndReleaseAllModels()` | 停 worker 之后追加 `PipelineEvictAllCachedModels(); GetCaptureOverlapCache().Clear();`（需 `#include "gs_pipeline.h"`） |

效果有限：实测只释放约 22 MB。一站式里进程仍有约 0.9 GB 图形内存来源未定位（README 约束 30）。保留改动，无害。

## 5. 一站式流程（`ets/components/OneStopTab.ets`）

| 锚点 | 改动 | 原因 |
|---|---|---|
| `runZeroTouchPipeline`，`this.pipeProgress = 100; this.phase = 'result';` 之前 | B005 成功后显式 `await benchNapi.viewerLoadScene(res.plyPath, `${res.sceneDir}/cameras.json`, this.displayMaxSplats)`，并把加载耗时写进 `resultToast` | 原流程假定场景已经 T0/T1/T2 热替换进查看器，B005 没有这一步，结果页停在占位图、拖动无响应 |
| `syncReconProgressFromNative` 开头 | `if (this.b005Engine)` 分支：`eventReadyMs` 借用作百分比（0-100），更新 `pipeProgress/pipeLabel/pipeDetail` 后 `return` | B005 的进度来自 native 逐段回调，`getReconstructProgress()` 是 LoopGS 的 |
| `buildMinimalResultView()` 的 `else` 分支里 `if (this.viewerTierReady < 2) { Button('✕') ... }` 之后 | `if (this.b005Engine)` 时在画面中央显示 `` `${pipeProgress}%` ``（44 号字）、`pipeLabel`、已用秒数与「约 40 秒」说明 | **这才是重建期间实际渲染的分支**（2026-12-24 用 `uitest dumpLayout` 确认：界面树只有 XComponent + ✕）。原流程在前端完成后就 `phase = 'result'`，靠 T0 预览盖住查看器；B005 没有预览，查看器全黑。前面几轮把进度加在 `processing` 视图里全都不生效。另外在 `buildMinimalProcessingView`（转圈）里也加了百分比文本，处理中分支同样可见 |
| B005 加载场景之前 | `pipeProgress = 97; pipeLabel = '③ 加载场景到查看器...'` | 加载阶段的提示 |
| B005 显式加载场景的前后 | 加载前 `viewerGetCameraPose()` 记下 `eye`；加载后读 cameras.json，选 `c2w` 平移离 `eye` 最近的输入视角，`viewerCamPresetIdx = idx` 并 `viewerSetCameraPreset(idx)` | 新场景加载后查看器会把相机重置为默认视角（`SetDefaultCameraFromScene`），与加载前光幕预览所在视角不同，重建完成瞬间画面会跳一下（2026-12-26） |
| `@State b005DetachSurface` 与四处 XComponent 条件 | 保留但**不再置 true** | 曾想在重建期间摘掉取景 XComponent 省内存，实测没用且造成全黑 |
| `runB005Recon` 调用之前 | `arPreviewStopAsync()` + `viewerSetPaused(!isTabActive \|\| isDisposed)`（**不再无条件暂停**）+ 等 1.2 s | 停 AR 预览。查看器必须继续渲染：拍摄结束时推进去的那道「光幕」预览（`rgb_shimmer`）靠查看器逐帧渲染才会流动，之前这里 `viewerSetPaused(true)` 让光效卡在一帧（同事流程的查看器在重建期间一直运行） |

native 侧进度回调（`napi_b005_bench.cpp` 的 `runPart`，GPU 步与 NPU 段各一处）：

```cpp
ViewerNotifyTierReady(1, static_cast<double>(k + 1) * 100.0 / static_cast<double>(chain.size()),
                      (std::string("第 ") + std::to_string(k + 1) + "/" + std::to_string(chain.size()) + " 段").c_str());
```

## 6. 调试开关

- `files/b005/dump_on` 存在时，`runB005Recon` 也逐段落盘 `files/b005/dump_<段号>_<名>.f32`（与 `B005_DUMP_GPU` 相同）。
  注意 shell 用户无法在 App 沙盒里 `touch`，这个开关实际只在 App 自己创建时生效；需要落盘时用 `B005_DUMP_GPU` 目标。
- `B005_RECON` 目标用的是 `work_tmp` 下**最新一个带 `frontend_poses.bin` 的采集目录**，不是固定的数据集目录。

## 7. 取文件的办法

`hdc file recv` 读 App 沙盒会被拒，用 shell 先拷出来：

```bash
hdc shell "mkdir -p /data/local/tmp/x && cp /data/app/el2/100/base/com.loopgs.b005bench/haps/entry/files/scenes/<id>/scene.ply /data/local/tmp/x/ && chmod 644 /data/local/tmp/x/*"
hdc file recv /data/local/tmp/x/scene.ply <本地路径>
```

## 8. 同步与验证

- 改完 App 后把改动的文件同步到备份副本，并覆盖 `app_src/napi_b005_bench.cpp`。
- 回归：`pwsh finesplat/103_deploy_b005_hap.ps1 -Target B005_BENCH_GPU768`（xyz cos 应 ≥ 0.9996）、
  `-Target B005_RECON`（case1 手机 PLY 用 110 号渲染应 ≈ 29.2 dB）。
- 一站式流程（拍摄 → 重建 → 查看）只能手持手机验证。

| B005 显式加载场景成功后 | `viewerSetRenderOptions(viewerRenderMode, viewerSplatScale, 0.1, 1, 0.5, 3, false)` | 拖动时渲染分辨率降到 40%（`dragScale` 第 5 个参数），松手恢复全分辨率（README 约束 45/46） |
| `gs_renderer.cpp`：`g_viewer.dragSplatScale`（默认 0.7）；渲染线程在 `isDragActive` 时 `locSplatScale *= dragSplatScale`；`ViewerSetRenderOptions` 增加 argv[8]，`argc/argv` 8→9；stats JSON 加 `dragSplatScale` | 拖动/惯性期间收缩高斯 σ（面积×0.49）降低填充率；传 9 个参数而 argc 仍为 8 会 SIGSEGV（README 约束 46） |
| `Index.ets`（BATCH2_VIEWER_SNAP）+ `EntryAbility.ets`：新增 `--ps drag_splat_scale`（`autoDragSplatScale`），传给 `viewerSetRenderOptions` 第 9 参 | 量化不同 σ 缩放的拖动帧率 |
| `OneStopTab.ets`：删除「加载后切到离加载前相机最近的输入视角」的 `eyeBefore` 块 | 该切换会被随后的默认视角覆盖，表现为重建完成时视角「变过去又变回来」 |

## 9. Stage-2/3 批量 NPU 段（2026-12-27）

| 文件 / 锚点 | 改动 | 原因 |
|---|---|---|
| `napi_b005_bench.cpp`：`PartSpec`、`MakeChainGpu` | 新增 `batchViews`、`gpuPack`；Stage-2 改用 `g_s2b_*`（每批 2 视角、5 批），Stage-3 改用 `g_s3b_*`（每批 5 视角、2 批） | 减少 NPU 调用次数与模型加载次数，同时保留原跨视角 GPU 注意力分组 |
| `napi_b005_bench.cpp`：`srcBytes`、NPU 执行循环 | 输入按 `batchViews` 连续切片，P/P_inv 同批切片；每批输出按 `runner.outBytes * reps` 拼入 store | 批量 OMC 的 batch 维在 App 侧一次喂入多个视角 |
| `napi_b005_bench.cpp`：GPU 注意力步 | `gpuPack` 记录 store 每块已拼好的视角数；Stage-2 PRoPE（pack=2）直接复用，Stage-3 PRoPE（pack=5）按通道拼成 10 视角长序列；`ctx` 按 `[Vw, L, C]` 存回供下一批 post 切片 | 与 `137_export_b005_batch.py` 的批量输出布局一致 |

验证：768² 24 个批量段全部编译为纯 NPU，PC 逐段/整链 cos≈1；真机 `B005_BENCH_GPU768` 输出无 NaN，
cos 为 xyz 0.9961 / feature 0.99976 / scale 0.99991 / rotation 0.99875 / opacity 0.99960。
1 次预热 + 2 次计时均值 40.36 s（Stage-2 NPU 7.14 s、Stage-3 NPU 7.30 s），与逐视角基线 40.14 s 基本持平。

## 10. NPU/GPU 逐视角逐组流水重叠（2026-12-27）

| 文件 / 锚点 | 改动 | 原因 |
|---|---|---|
| `napi_b005_bench.cpp`：`AsyncGpuAttentionWorker` | 独立 Vulkan 工作线程独占 `VulkanFlashAttnRunner`；主线程提交 job、等依赖，不直接调用 Vulkan；job 内完成 `RunAttentionGroupFp16` 并把 `[C,L]` 转置写入 `[L,C]` 的 `ctx` 切片 | 让 GPU 注意力与下一段 NPU 计算并行；NNRt 仍由主线程串行调用 |
| `napi_b005_bench.cpp`：`runNpuPart` | 从 `runPart` 抽出 NPU 段执行，支持 `beforeUnit` / `afterUnit` 钩子与 `reuseQkv`（阶段内复用预分配 q/k/v，不再 `assign()` 清零/重分配） | 逐视角/逐组提交和等待 GPU；避免异步 GPU 读取的 q/k/v 被覆盖 |
| `napi_b005_bench.cpp`：`runGpuPipeline` | Stage-1 逐视角 10 条；Stage-2 每 2 视角一组（RoPE 每组 2 条独立序列，PRoPE 每组 1 条 2 视角长序列）；Stage-3 每 5 视角一组（RoPE 每组 5 条，PRoPE 等两组完成拼 1 条 10 视角长序列）；阶段边界先等 GPU 完成再重建缓冲；`gpuPipelineSupported` 守卫固定段号 | 流水重叠，同时保持跨视角注意力语义（`views>1` 是长序列拼接，不是 batch） |
| `napi_b005_bench.cpp`：指标 | 新增 `lastGpuWaitMs` / `lastGpuJobMs` / `lastOverlapMs` 并写入结果 JSON | 量化显式等待与重叠收益 |

验证（Kirin 9050，768²，1 次预热 + 2 次计时）：

- 优化前基线均值 40.36 s（40.51 / 40.22）。
- 优化后首轮 32.12 s（32.12 / 32.11），复测 32.28 s（32.25 / 32.30），省 8.1–8.25 s（约 20%）。
- 复测拆解：墙钟 32.28 s、NPU 18.56 s、GPU job 14.00 s、加载 3.24 s、搬运 2.17 s、显式等 GPU 6.42 s、估算重叠 5.67 s。
- 输出无 NaN，cos 与优化前一致：xyz 0.996113 / feature 0.999761 / scale 0.999912 / rotation 0.998751 / opacity 0.999595。
- `B005_RECON` 回归成功：32.76 s，1,474,560 高斯，PLY 365,692,412 B；日志 `D:\dataset\测试数据\前馈重建训练结果\端侧部署\k9050_deploy_r256\bench_pipeline_768.log`。

## 11. 合并 post/pre 段（2026-12-27）

| 文件 / 锚点 | 改动 | 原因 |
|---|---|---|
| `98_export_b005_k9050.py`：`g_s1_tok_pre0`、`g_s2b_mid`、`g_s3b_mid` | 新增合并段：`tok+pre0`、`post(i-1)+pre(i)`，输出 `q,k,v,x`；`g_s1_mid` 输出改走 `_tap2(x)` | 相邻 NPU 段合并后链从 45 项降到 34 项，NPU OMC 30 → 19 段；LN 消费者与输出 x 用独立旁路避免原地写回污染 |
| `137_export_b005_batch.py` | 导出 17 个新段（Stage-1 3、Stage-2 5、Stage-3 9），逐段与整链对拍改为调用 `mid` 段 | 去掉 post→pre 中转与 `xa/xb` 交替；768² 逐段 PyTorch/ORT cos≈1.000000，整链 x2/s2/s3 cos=1.0000000 |
| `101_compile_b005_omc.sh` | `G_PARTS` 更新为 17 段；`g_s1_tok_pre0` 的 raymap 保持 FP32；bundle 自动清理不在 `G_PARTS` 中的旧 `g_*` omc | 避免旧 `g_s1_tok`/`g_s1_pre0`/`g_s2b_post*`/`g_s2b_pre1..3` 等残留；17 段 OMC 全部 `NPU:1, CPU:0` |
| `napi_b005_bench.cpp`：`MakeChainGpu` | 链定义改为 Stage-1 5 项（0..4）、Stage-2 9 项（5..13）、Stage-3 17 项（14..30）、DPT 31+；`mid` 段输入 `ctx,x,P,Pinv`，输出 `q,k,v,x` | 与 137 号新段名/IO 对齐 |
| `napi_b005_bench.cpp`：`prepareStage`、`runNpuPart` | 阶段开始时预分配 `store["x"]`（`q/k/v/ctx/x` 同尺寸）；`reuseQkv` 时把 `x` 一并纳入复用，不再 `assign` 清零 | 每个 batch 先拷 x 切片到 NPU 再写回同一片，省掉 `xa/xb` 交替与整块清零；失败重试若已写过 `x` 则拒绝重跑，避免 post 重复作用 |
| `napi_b005_bench.cpp`：`gpuPipelineSupported`、`runGpuPipeline` | 守卫和调度改为新段号；Stage-2/3 的 mid 段直接接 GPU 步（每单元先等上一 GPU 步对应单元，再跑 mid 并提交下一 GPU 步）；DPT 从 31 开始 | 保持逐视角/逐组流水重叠，同时让每个 mid 单元的计算与上一 GPU 步重叠 |

验证（Kirin 9050，768²，1 次预热 + 2 次计时）：

- 真机 30.66 s（30.81 / 30.51），较上一版 32.28 s 省 1.62 s。
- 拆解：NPU 18.46 s、GPU job 13.93 s、加载 2.56 s、搬运 1.97 s、显式等 GPU 5.84 s、估算重叠 6.42 s。
- 输出无 NaN，cos：xyz 0.996984 / feature 0.999764 / scale 0.999913 / rotation 0.998758 / opacity 0.999595。
- `B005_RECON` 回归成功：31.35 s，1,474,560 高斯，PLY 365,692,412 B；日志 `bench_pipeline_merged_768.log`。

## 12. Stage-1 token-major 输出与按范围 flush（2026-12-27）

| 文件 / 锚点 | 改动 | 原因 |
|---|---|---|
| `vk_fa2/flash_attn_transpose_out_token.comp`（新增） | 把 FA2 输出 `[H, L_pad, 64]` 一次写成 token-major `[L, H*64]`；每 lane 用 `uint` 搬两个 FP16，32 lane 覆盖 64 维 | 去掉 worker 里 `tmp_[C,L]→ctx[L,C]` 的 CPU 双层转置；shader 的 dispatch 必须是 `(1, ceil(L/8), H)` |
| `vk_fa2/vk_flash_attn.h/.cpp` | 新增 `pipe_tout_token_` / descriptor set；`RunAttentionGroupFp16` 增加 `token_major_out` 参数，`RunBatchedAttentionFp16` 直接写 token-major；`FlushRange` / `InvalidateRange` 按实际写入字节数做 `vkFlushMappedMemoryRanges` / `vkInvalidateMappedMemoryRanges`，不再每次刷新 `VK_WHOLE_SIZE` 的 47 MB 输入缓冲；host-visible buffer 按 `nonCoherentAtomSize` 对齐 | 减少 CPU 转置与不必要的映射刷新；`nonCoherentAtomSize` 从 `VkPhysicalDeviceProperties2::limits` 读取，不能从 `VkPhysicalDeviceMemoryProperties` 读取 |
| `napi_b005_bench.cpp`：`AsyncGpuAttentionWorker`、`runGpuPipeline` | 删除 `tmp_` 和 CPU 转置；单视角调用传 `token_major_out=true`，Stage-1 每 2 视角合批调用 `RunBatchedAttentionFp16`；恢复 `kStage1GpuBatch=2` | 2 视角一批既提高 occupancy 又保留与下一段 NPU 的重叠；`batch=10` 会让流水退化（32.89 s） |

验证（Kirin 9050，768²，1 次预热 + 2 次计时）：

- 基线 30.729 s → token-major 30.644 s → 按范围 flush 30.617 s（30.523 / 30.711，差异在噪声内）。
- GPU job 含 CPU 转置从 14.078 s 降到 13.124 s；显式等 GPU 5.61 s、估算重叠 5.81 s。
- 输出无 NaN，cos 与基线一致：xyz 0.996984 / feature 0.999764 / scale 0.999913 / rotation 0.998758 / opacity 0.999595。
- 日志：`bench_stage1_batch2_tokenmajor_20261227.log`、`bench_stage1_batch2_rangeflush_20261227.log`。
- 同事资料核对：其运行时实际仍创建/使用 `kSpv_flash_attn_d64_fp16` / `_v1_rect`（与我们 SPIR-V 哈希一致），v2 的 `BK=32` 在该 GPU 上出现过 occupancy cliff（10.38→19.39 s）；同事 896² Stage-1 是 SRA2 矩形注意力（Q 12548 / KV 3140），B005 是每视角 9220² 完整注意力（单头 pair 数约 2.16×），不能直接拿 415 ms / 6.8 s 作同算力基准。

## 13. GPU 链全程 token-major 布局（2026-12-27）

| 文件 / 锚点 | 改动 | 原因 |
|---|---|---|
| `98_export_b005_k9050.py`：`GPU_TOKEN_MAJOR`、`tiled_projmat_tok`、`_rope_apply_tok`、`K9050Prope.*_tok`、`K9050Appearance._attn_pre/_attn_post` | 新增 `B005_GPU_TOKEN_MAJOR`（默认 1）：Stage-1/2/3 的 q/k/v 在 NPU 段内全程保持 `[B,L,H·64]` token-major，PRoPE/RoPE 直接做 4D BatchMatMul，输出 `ctx` 也保持 `[B,L,C]`；`_attn_pre` 用 `torch.split(...).reshape(...)` 取 q/k/v | 省掉 head-major ↔ token-major 的首尾 `Transpose` 与 PRoPE 里的大张量重排；`view(B,L,3,nh,hd)+unbind(2)` 会留下 OMG 不接受的 rank-5 `Split`，必须用 split+reshape |
| `98_export_b005_k9050.py`：`K9050Prope.__init__` | 预注册 `[1,Lc,1,F]` 的 token-major RoPE cos/sin buffer（`tok_coeffs_*`） | 导出图里直接吃常量，避免先 `Tile` 再 `Transpose` |
| `137_export_b005_batch.py`：`s3_odd_qkv`、Stage-3 PRoPE 拼接 | token-major 时按序列维 `dim=1` 拼接两个 5 视角块为 `[1,10L,C]`，逐段/整链对拍改走 `mid` 段 | 与 App 侧 Stage-3 PRoPE 的 10 视角长序列布局一致 |
| `vk_fa2/flash_attn_transpose_in_token.comp`（新增） | `[L,H·64]` FP16 → `[H,L_pad,64]` FP16（零填充 `L..L_pad-1`）；32 lane 各搬一个 `uint32`（2 个 FP16）覆盖 64 维，dispatch 必须是 `(1, ceil(L_pad/8), H)` | token-major 输入的 64 维在行内连续，等价于合并行拷贝，无需 shared-memory 转置；dispatch 与旧 `(L_pad/16,4,H)` 不同，传错只覆盖部分行 |
| `vk_fa2/vk_flash_attn.h/.cpp` | 新增 `pipe_tin_token_`、`ds_tin_token_[3]`、`ds_tin_token_batch_[3][kMaxBatchViews]`，descriptor pool 扩到 256/128；`RunAttentionGroupFp16(..., token_major_out, token_major_in)`、`RunBatchedAttentionFp16(..., token_major_in)` 支持 token-major 输入（`token_major_in` 要求 `views==1`、非 head_major） | GPU 注意力直接消费 NPU token-major 输出，不再在 worker 里把 `[L,C]` 转成 `[C,L]` |
| `napi_b005_bench.cpp`：`AsyncGpuAttentionWorker`、`runGpuPipeline`、非流水 `runPart` | 所有 GPU 路径传 `token_major_in=true`；Stage-3 PRoPE 两个 5 视角块按连续 token 行 `memcpy` 成 10 视角序列；`ctx` 由 shader 直写 token-major，worker 不再 `assign` 清零也不做 CPU 转置；fallback 路径同样 token-major 直写 `ctx` | 删除 worker 中每视角的 `[L,C]→[C,L]` 输入重排与 `[C,L]→[L,C]` 输出转置；Stage-3 拼接从按通道逐段拷贝简化为整块连续拷贝 |

验证（Kirin 9050，768²，1 次预热 + 2 次计时）：

- PC 对拍：17 个 `g_*` 段全部 `max_rank=4`，PyTorch/ORT 逐段 cos ≥ 1.000000；整链 x2 cos 1.0000000（max|Δ| 2.44e-4）、s2 cos 1.0000000（7.63e-5）、s3 cos 1.0000000（1.34e-4）；批量 PRoPE `mid` 段的 `Transpose` 从 10–16 个降到 1 个（仅剩相机 4×4 小矩阵）。
- 17 个 `g_*` OMC 全部 `NPU:1, CPU:0`，最大 26 MiB；DPT INT8 p4/p5 保持原文件（p4 77,415,979 B、p5 75,609,572 B）；bundle manifest 更新为 `b005_k9050_v10_r768_prope_gpu_12271437`。
- 真机均值 **29.425 s**（29.162 / 29.688），较基线 30.455 s（30.330 / 30.580）省 **1.03 s（约 3.4%）**；拆解：NPU 18.968 → 17.615 s、GPU job 13.194 → 13.091 s、加载 2.509 → 2.444 s、CPU 搬运 1.926 → 2.009 s、显式等 GPU 5.550 → 5.965 s。
- NPU 段收益示例：`g_s1_tok_pre0` 774.6 → 624.2 ms、`g_s1_mid1` 937.2 → 856.9 ms、`g_s2b_mid1` 2055.2 → 1920.5 ms、`g_s2b_mid2` 1649.3 → 1474.9 ms、`g_s2b_mid3` 2061.4 → 1862.3 ms、`g_s3b_mid1/3/5/7` 各降约 30–90 ms、`g_s3b_end` 386.4 → 337.0 ms。
- 输出无 NaN，五项 cos 与基线逐位一致：xyz 0.996984 / feature 0.999764 / scale 0.999913 / rotation 0.998758 / opacity 0.999595。
- `B005_RECON` 回归成功：30.0416 s，1,474,560 高斯，PLY 365,692,412 B。
- 日志：`D:\dataset\测试数据\前馈重建训练结果\端侧部署\k9050_deploy_r256\bench_tokenmajor_20261227.log`、`bench_tokenmajor_recon_20261227.log`。
- 当前剩余瓶颈：GPU job 约 13.1 s（Stage-1 `p1/p3` 各约 3.5 s）、显式等 GPU 约 6.0 s、Stage-2/3 NPU `mid` 仍约 0.75–1.92 s。

<a id="fast640"></a>

## 14. 快速档与交互渲染（2026-12-28）

> 2026-12-28 下午起快速档改为 **640² / 10 视角**，见 §16。本节保留 4 视角版本的实现和测量，作为视角数影响的对照。

**（已停用）一站式默认快速档 640² / 4 视角**。在首页顶部点击档位可切回 768² / 10 视角，已在手机上验证两个方向的切换。继续用同一个 768 B005 checkpoint，无需重新训练。这一版以减少输入视角和分辨率换取耗时，中间视角重影明显，原因见 §15。

### 真机结果及计时范围

Mate 90 Pro Max，Kirin 9050，使用手机已有的橙子桌面采集。将 60 帧 raw 和 ar_frames_meta.bin 复制到独立目录，逐次重启 App，用 APP_ONESTOP_DEMO 回放。位姿前端使用已有 AR 先验，30 个注册帧，输出 10 个候选视角。下表为从一站式流程开始到 viewerLoadScene 返回的墙钟时间，涵盖前端、缩略图、重建、写盘和场景加载。不计拍摄、App 启动、首次安装解包和显示器实际呈现首帧。未测现场重新拍摄、多场景分布或持续发热。

| 回放 | 前端 ms | 重建 ms | 加载 ms | 总时间 s |
|---|---:|---:|---:|---:|
| 1 | 402.6 | 6577.5 | 65.8 | 7.965 |
| 2 | 406.6 | 6328.7 | 82.3 | 7.676 |
| 3 | 452.8 | 6502.7 | 71.9 | 7.867 |

- 三次均成功加载，glError=0，平均 **7.836 s**。前三列为局部耗时，总时间还包括其余流程开销。每次 409,600 高斯，PLY 101,582,331 B，三次 PLY 与独立重建的文件哈希一致。保留一份手机样例 Auto_1228_093119。
- 独立 B005_RECON_FAST 读取已有位姿，最终包单次链 6.936 s，原生重建 7.163 s，ArkTS 调用至返回 7.254 s。B005_RECON 仍为高清。高清 B005_BENCH_GPU768 单次链 30.091 / 30.299 s，五项 cos 与 §13 一致，无 NaN。
- PC 用 110 号和 gsplat 读手机 PLY，以 504² 输入图整图逐帧算 PSNR 再平均。快速档实际输入 0/3/6/9 共四帧 **23.53 dB**，其余六帧 **18.81 dB**，十帧合计 **20.70 dB**。高清档同一组十帧全部参与推理，均值 **23.56 dB**。快速档中间视角橙子边缘和线缆存在重影。六帧参与了前端选帧与坐标归一化，不能作为独立测试集。此处衡量重建质量，手机交互画质另看实机截图。两组数字的差距来自输入视角数和分辨率，归因见 [§15](#fast_quality)。

### 查看器

- gs_renderer.cpp 通过相机尺寸、相机数和原始高斯数识别两档，包括 .lgsc 缓存命中。仅交互和松手过渡期限制绘制分辨率，切换图元、提高透明度剔除阈值并补偿覆盖率，避免复用旧视角缓存。静止恢复原有画质。没有裁剪导出的 PLY。
- 同一个旧高清场景，固定相机开启触摸标记和 GPU profiling，10 帧去掉前两帧，403² 平均渲染耗时 **51.45 → 23.50 ms**，折合 **19.4 → 42.6 FPS**。这是同口径优化前后对比。
- 最终包 BATCH2_VIEWER_SNAP 开启 test_touch，times=144，逐帧改变 yaw/pitch，GPU profiling 关闭。丢弃前两帧，按应用观察到的帧间隔计算。快速 **605² / 43.6 FPS / P95 28 ms**，高清 **403² / 45.8 FPS / P95 29 ms**，glError 均为 0。由程序驱动相机，未测真实手势输入延迟。运动时细节会变软。静止恢复 **1008²**，快速档强制反复重绘约 100 ms/帧，静止指标不代表交互帧率。

### 代码、复现和证据

1. 以 §13 已集成的工程为基线，覆盖 app_src/napi_b005_bench.cpp 到 entry/src/main/cpp。其余四个文件的增量见 [b005_fast_viewer.patch](app_src/b005_fast_viewer.patch)。从外部工程根目录对 LF 源码先做 `git apply --check --unidiff-zero ../media_code/finesplat/app_src/b005_fast_viewer.patch`，检查通过后去掉 --check 应用。已对改动前副本应用并逐文件比对。本机工作工程和 D 盘备份已同步，无需再次应用。
2. [编译和安装](README_k9050_deploy.md) 使用 138、103。137 号 Stage 2 每批 2 视角，Stage 3 每批 V/2，保留跨视角注意力。133–136 号按实际维度校准、截取 raw、量化 DPT，并修复 opacity 对拍广播。101 号防止编译异常后的残留文件入包。四视角对拍也先生成十个相机再取 0/3/6/9，规避四台对称环绕时平均朝向退化。修正后 x2/s2/s3 最大绝对误差为 1.221e-4 / 3.815e-5 / 6.580e-5，19 个 ONNX 与原导出逐字节一致。安装的 bundle 版本 b005_v4_r640_gpu_int8_1228，快速档 19 个模型，共 405,887,811 B。装机模型由各步骤分步生成。另在独立目录验证 138，omg 一段返回 139 后增量重编成功，101 后续增加单次重试并实测增量编译。
3. 原生保留十个相机预设，按相同索引抽取图像、内参和位姿。快速档复用 Vulkan 缓冲，去掉固定等待 1200 ms。从 Stage 2 开始异步加载下一段，RunSync 保持串行，加载失败回退单段。第一次回放在 Stage 1 双段共存耗尽 ION，加载等待达 2334 ms，总计 10.119 s 另加 78 ms 加载。调整后模型等待 376–525 ms。
4. 回放只向临时工作副本写入。使用 hdc 将 raw 和 ar_frames_meta.bin 放在应用沙箱独立目录，然后 aa start 传 `--ps autoModel APP_ONESTOP_DEMO --ps inputs /data/storage/el2/base/haps/entry/files/opt_replay2 --ps viewer_engine native_gles`。检查 bench_latest.log 的 APP_ONESTOP_DEMO_DONE、viewerLoaded、glError 和 totalMs。测运动时换用 `--ps autoModel BATCH2_VIEWER_SNAP --ps inputs /data/storage/el2/base/haps/entry/files/scenes/os_1798421479072 --ps outputDir /data/storage/el2/base/haps/entry/files/opt_motion --pi cam_preset 0 --pi prim_mode 3 --ps drag_scale 1 --ps drag_splat_scale 0.7 --pb test_touch true --pb profile_gpu false --pi times 144 --pi pause_snap_ms 500`。读取输出目录的 viewer_snap_report.json。
5. 本机归档 `D:\dataset\测试数据\前馈重建训练结果\端侧部署\k9050_deploy_r256\fast640_20261228`。finalreplay1–3.log 为一站式，v5_bench_latest.log 为快速独立重建，regress 和 regress2 为高清回归。orig.json、hdprofile.json 为固定相机前后对比，finalmove.json、finalhd.json 为运动测试，finalstatic.jpeg 是静止截图。quality_final640 和 quality_orig 各有 compare_sheet.jpg、psnr.json。用 110 号传 `--scene final640 --imgs-bin inputs.bin --res 504 --views 10 --rest-layout inria --out quality_final640` 可从归档重算快速档。归档内 entry-default-signed.hap 为最终包，original.hap 为改动前备份。模型、HAP 和采集数据均留本地。

<a id="fast_quality"></a>

## 15. 快速档画质下降的来源（2026-12-28）

快速档里非输入视角发糊、橙子边缘和线缆有重影，这是预期的代价，不是实现问题。模型按 768² / 10 视角训练（`configs/stage1/exp768_p8_gpp16_b005_eval.yaml`），快速档改为 640² / 4 视角，分辨率和视角数都偏离了训练时的设置。

用 139 号在 PC 上以 FP32 跑同一份输入（§14 归档的 504² `inputs.bin` 和十个归一化相机，预处理与 App `LoadSceneInputs` 相同），每次只改视角数或分辨率，再用 110 号在同一批十帧上算 504² 整图 PSNR：

| 配置 | 输入 4 帧（0/3/6/9） | 其余 6 帧 | 十帧均值 |
|---|---:|---:|---:|
| 768² / 10 视角（高清档） | 24.52 | 23.11 | **23.67** |
| 768² / 4 视角 | 26.17 | 18.63 | 21.64 |
| 640² / 10 视角 | 22.53 | 22.59 | 22.57 |
| 640² / 4 视角（快速档） | 23.58 | 18.84 | **20.74** |

- 与真机一致：PC FP32 快速档 20.74 dB，手机 INT8/FP16 链 20.70 dB；高清档 23.67 对 23.56 dB。端侧量化只损失 0.04–0.11 dB，快速档与高清档的差距全部来自输入。
- 视角数是主因。同为 768²，10 → 4 视角下降 2.03 dB；同为 640²，下降 1.83 dB。
- 分辨率次之。同为 10 视角，768 → 640 下降 1.10 dB。两档的输入都是 504² 放大得到的，这一项反映 token 密度，不是真实细节的差别。
- 损失集中在非输入视角。4 视角时四个输入帧本身反而略高，模型只需要拟合这四帧；其余六帧下降 3.7–4.5 dB。快速档把相邻输入视角的间距从 1 拉到 3，中间六帧没有任何输入覆盖。
- 六个非输入帧参与过前端选帧和坐标归一化，不是独立测试集。这张表只用来看两档之间的相对差别，不代表对新场景的泛化质量。

复现：

```bash
B005_CKPT=<权重> IMGS_BIN=<inputs.bin> CAMERAS=<cameras.json> OUT_DIR=<输出目录> \
  bash finesplat/139_run_views_res_ablation.sh
```

归档在 `D:\dataset\测试数据\前馈重建训练结果\端侧部署\k9050_deploy_r256\fast640_20261228\ablation_views_res`，含 run.log、四组 npz、渲染图和 psnr.json。RTX 3090 上四组推理合计约 3 s。

补充的中间配置（同一段采集，PC FP32）：768² / 8 视角 23.29 dB，768² / 6 视角 22.68 dB，640² / 8 视角 22.06 dB，640² / 6 视角 21.20 dB。Stage-2 按两视角分组，视角数只能是偶数。

**分辨率的影响随场景变化**。上午的橙子采集上 768 → 640 只掉 1.10 dB；下午用户手持拍摄的桌面罐子（60 帧，同一流程）上，同输入的 PC FP32 结果是 768² / 10 视角 28.70 dB、640² / 10 视角 24.56 dB、640² / 4 视角 22.28 dB，分辨率一项就掉 4.14 dB，视角数一项掉 2.28 dB。橙子那段有运动模糊，限制了 768² 能达到的上限；罐子那段文字和标签更多，640² 的模糊直接计入误差。两次结果都说明视角数不能减；分辨率能降多少要看场景。

据此快速档改为 640² / 10 视角，实现与实测见 §16。下面两条是更长远的方向，均未实施：

1. 训练时混入 640² 输入，让快速档进入训练分布。需要重新训练，收益要靠实验确认。
2. 高清档继续压缩耗时，瓶颈分析见 §16。

<a id="fast640v10"></a>

## 16. 高清档计时、预加载与 640² / 10 视角快速档（2026-12-28）

### 高清档 768² / 10 视角

最终包上重新测了基线：1 次预热 + 3 次计时 **29.61 / 29.18 / 29.07 s**。最后一次的拆解：NPU 各段计算 17.4 s，GPU 注意力 13.1 s（其中 5.6 s 已与 NPU 重叠），模型加载 2.3 s，输入输出搬运 1.8 s。按阶段看，Stage-1 的两次全注意力各 3.55 s，是 GPU 侧最大的两项；Stage-2 和 Stage-3 的 NPU 段各约 6.5 s。

| 改动 | 文件 / 锚点 | 说明 |
|---|---|---|
| 高清档启用预加载 | `napi_b005_bench.cpp`：`bool prefetch = ctx->gpuAttn;`（原为 `&& ctx->res == kFastSide`） | 从 Stage 2 起（`k >= 5`）在工作线程加载下一段，与当前段的 NPU 计算重叠；Stage 1 两段同时驻留会耗尽 ION，所以不在 Stage 1 预加载；加载失败自动回退单段 |

同一手机、同一包、1 次预热 + 3 次计时：**27.40 / 27.23 / 27.35 s**，比基线少 1.7 s。加载等待从 2325 ms 降到 415 ms，日志没有出现 `prefetch fallback`，五项输出 cos 与基线逐位一致。归档 `k9050_deploy_r256\hd768_preload_20261228`（base、preload 两个目录各有 bench_latest.log）。

剩余空间：NPU 计算与 GPU 注意力合计约 30.5 s，即使完全重叠，下限也是较长的 NPU 一侧，约 17.5 s。再往下的两条路都需要改计算量：Stage-2/3 的 14 个 NPU 段从 FP16 量化到 INT8（DPT 已经这样做了），以及 Stage-1 的 GPU 全注意力内核提速。两者都还没有尝试，收益和对画质的影响要另行验证。搬运 1.8 s 中有约 0.9 s 在 DPT 两段，其余分散在各段输入，也可以用双缓冲与计算重叠。

### 快速档改为 640² / 10 视角

视角数对非输入视角的影响远大于分辨率（§15），快速档不再减少视角，只把分辨率降到 640²。

| 位置 | 改动 |
|---|---|
| `138_compile_b005_fast.sh` | 新增 `B005_FAST_VIEWS`（默认 10，设为 4 可导出旧版）；输出目录默认 `~/b005_fast640_v${VIEWS}`；`B005_FAST_REUSE_INT8=<目录>` 时复用已有的 640² INT8 DPT（DPT 逐视角运行，与视角数无关），跳过校准和量化 |
| `101_compile_b005_omc.sh` | 640² 允许 4 或 10 视角 |
| `napi_b005_bench.cpp` | `kFastViews = 10`，`SourceView` 按 `kViews / kFastViews` 取视角；模型名为 `b005_k9050_v10_r640_*`，共 19 段，408,378,487 B |
| `OneStopTab.ets` | 档位按钮与进度文字改为「快速 640² · 10 帧」「10 视角」 |
| `gs_renderer.cpp` | 档位识别改为按十视角计算高斯数（两档都是十视角）；`dragSideEff`：640² 场景超过 60 万高斯时，拖动沿用 768² 的参数（绘制分辨率 0.40、α 剔除 0.065），否则沿用原 640² 参数 |
| bundle | 移除 4 视角的 `b005_k9050_v4_r640_*` 19 个模型（405 MB），版本 `b005_k9050_v10_r640_prope_gpu_12281126` |

实测（Kirin 9050，用户上午手持拍摄的桌面罐子，60 帧）：

| 项目 | 结果 |
|---|---|
| 独立 `B005_RECON_FAST`，三次 | 链 17.40 / 16.98 / 17.89 s，含预处理 17.91 / 17.42 / 18.42 s（最后一次在刚安装、解包之后） |
| 一站式回放 `APP_ONESTOP_DEMO`，两次 | **17.73 / 17.82 s**：前端 526 / 498 ms，重建 15.98 / 16.15 s，加载 158 / 176 ms；viewerLoaded=true，glError=0 |
| 重建质量（110 号，同输入十帧，504²） | 手机 **24.81 dB**，PC FP32 24.56 dB；同输入 768² / 10 视角 28.70 dB，640² / 4 视角 22.28 dB |
| 查看器拖动（`BATCH2_VIEWER_SNAP`，144 帧，程序驱动） | 原 640² 参数：605²，31.7 FPS，P95 38 ms，排序 15.8 ms；改用高清参数后：403²，**71.2 FPS，P95 21 ms**，排序 10.0 ms，绘制 12.2 ms，glError=0 |
| 高斯数 | 1,024,000 个，PLY 253,953,532 B；查看器加载后 954,305 个 |

与旧的 4 视角快速档相比，耗时从 7.8 s 增加到 17.8 s，同一段采集的 PSNR 从 22.28 dB 提高到 24.81 dB，中间视角不再缺少输入覆盖；与高清档相比少 9.6 s，PSNR 低 3.9 dB。这一档达不到 10 s 以内。

### 复现与证据

1. 导出编译（WSL，约 8 分钟）：按 [README_k9050_deploy.md](README_k9050_deploy.md) 的 138 命令，设置 `B005_FAST_REUSE_INT8=~/b005_138_check/int8`。17 段 OMC 全部 `NPU:1, CPU:0`，137 号逐段与整链 cos ≥ 1.000000。装机用 103 `-Target B005_RECON_FAST`。
2. 质量对拍：手机 PLY 用 §7 的办法拉回，110 号传 `--imgs-bin <该次采集的 imgs_01.bin>`。注意基准目标用的是手机上最新一次带位姿的采集，参考图必须取同一次采集的 `work_tmp/<id>/imgs_01.bin`，用归档里的另一段会得到 7 dB 左右的无效结果。
3. 查看器测试的场景目录：shell 用户无法在 App 沙盒里新建目录（`files/` 为 770，`work_tmp/` 的 mkdir 被 SELinux 拒绝），App 进程也读不到 `/data/local/tmp`。做法是把 `scene.ply` 和 `cameras.json` 放进 `rawfile/bundle/v10scene/`，在 manifest.tsv 末尾加两行（目标 `work_tmp/v10scene/...`），装机启动后由 App 解包，`--ps inputs` 使用 `/data/storage/el2/base/haps/entry/files/work_tmp/v10scene` 这个路径形式。测完已从 bundle 移除。
4. 归档 `D:\dataset\测试数据\前馈重建训练结果\端侧部署\k9050_deploy_r256\fast640v10_20261228`：export.log、recon1–3 与 final 的 bench_latest.log、scene_v10（手机 PLY）、inputs.bin（该次采集）、quality_v10、fp32（四组 PC 对照及渲染图）、entry-default-signed.hap。本机工作工程与 D 盘备份已同步，`app_src/napi_b005_bench.cpp` 与 `app_src/b005_fast_viewer.patch` 已更新（补丁相对 §14 之前的副本生成，反向应用到当前工程检查通过）。