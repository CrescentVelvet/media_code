# App 侧改动清单（LoopGS-BA-ondevice-harmonyos → B005 自训模型）

App 工程不在 git 里（工作副本 `C:\code\LoopGS-BA-ondevice-harmonyos`，备份副本
`D:\dataset\测试数据\前馈重建训练结果\端侧部署\LoopGS-BA-ondevice-harmonyos`，两边应保持一致）。
本文件记录为了跑通 B005 对 App 做的全部改动：改了哪里、为什么、怎么验证的。重建 App 工作副本时按此清单逐条核对。

- 我们自己新增的源文件整份保存在 [`app_src/napi_b005_bench.cpp`](app_src/napi_b005_bench.cpp)（每次改动后同步覆盖）。
- 其余改动是对原作者文件的局部修改，下面给出文件、函数和代码片段。
- 行号会漂移，一律按「函数名 / 锚点字符串」查找。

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
