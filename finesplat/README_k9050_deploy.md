# B005 → Kirin 9050 端侧部署（HarmonyOS / NNRt / .omc）

把自训 FineSplat 外观分支（B005，2Xplat 结构，239.6M 参数）部署到 **HUAWEI Mate 90 Pro Max（Kirin 9050）**
NPU 上运行，拿端到端耗时并与 PyTorch FP32 对拍。App 壳子复用 LoopGS-BA-ondevice-harmonyos 的
NNRt 执行器（逐段加载 → 执行 → CPU 中转 → 卸载），模型拆分、导出、编译在本目录 96～103 号脚本。

> 早期基线（2026-12-22）：**256² / 10 视角 / 8 段、带 PRoPE 的完整模型真机跑通**，5 个输出与 FP32 参考
> cos 0.9997–0.99998，端到端 7.6 s（PRoPE 五段 NPU-only）。PRoPE 的相机投影矩阵 P / P_inv 在 NPU 上会算错，已改为 C++ 在 CPU 上
> 计算后作为分段输入（`B005_CPU_PROJMATS=1`，默认）。纯 RoPE 对照版 6.9 s。详见 [EXPERIMENTS.md](EXPERIMENTS.md)。

## 一站式快速重建（2026-12-28）

首页顶部点 **快速 640² · 10 帧** 可切到 **高清 768² · 10 帧**。两档都用十个输入视角，只差分辨率。在一段已有 60 帧采集上回放，快速档一站式 17.73 / 17.82 s，高清档推理链约 27.4 s。切换仅当前页面有效。同一段采集的十帧 PSNR：快速 24.81 dB，高清 28.70 dB；分辨率的影响随场景在 1.1 到 4.1 dB 之间，视角数不能减，归因见 [App 改动清单 §15](APP_CHANGES_k9050.md#fast_quality)；快速档与高清档预加载的实现和实测见 [§16](APP_CHANGES_k9050.md#fast640v10)，旧的 4 视角快速档见 [§14](APP_CHANGES_k9050.md#fast640)。全部改动的时间线见 [§0 改进总览](APP_CHANGES_k9050.md#summary)。

已有本机 App 工程和 bundle 可直接运行下面的 PowerShell 命令。103 会覆盖安装、使用手机最近一次已有位姿的采集数据并新建场景。此入口跳过前端，测完整一站式用时请按 §14 做回放。

```powershell
pwsh -File finesplat/103_deploy_b005_hap.ps1 -AppDir ..\LoopGS-BA-ondevice-harmonyos -Target B005_RECON_FAST -OutDir ..\finesplat_results\fast640
```

只在需要重编快速档模型时先运行下列 WSL 命令。依赖本机 finesplat、mvp 两个环境及已配置的 CANN / omg。请使用绝对路径，脚本会切换到输出目录，生成 19 段 640² / 10 视角模型并写入 App bundle（`B005_FAST_VIEWS=4` 可导出旧的 4 视角版）。保留原 768² 模型以支持切档。DPT 段逐视角运行，`B005_FAST_REUSE_INT8` 指向已有的 640² INT8 目录时可跳过校准与量化。

```bash
cd /mnt/c/code/media_code
B005_CKPT=/mnt/d/dataset/测试数据/前馈重建训练结果/E8-1-A1-ABLATION_768_P8_GPP16/stage1_768b_p8g16_step_0020000_6k_20.pt \
B005_CALIB_CASE=/mnt/d/dataset/测试数据/海思端侧重建拍摄数据v2/case1_nopose_recentered \
B005_APP_DIR=/mnt/c/code/LoopGS-BA-ondevice-harmonyos \
B005_FAST_DIR="$HOME/b005_fast640_v10" \
B005_FAST_REUSE_INT8="$HOME/b005_138_check/int8" \
bash finesplat/138_compile_b005_fast.sh
```

## 流程

```
B005 ckpt ──98(WSL, 2Xplat)──▶ 8 段 ONNX(≤4 维) ──omg(CANN Kit)──▶ 8 段 .omc(各 ≤140 MiB)
                                                                        │
海思 case ──100(WSL)──▶ 测试向量 b005/*.f32 + FP32 参考输出 ──────────────┤ bundle/manifest.tsv
                                                                        ▼
                       103(Windows) hvigor 打 HAP → hdc 装机 → aa start 自动跑 → bench_latest.log
                                                                        │
                     数值不对时：103 -Target B005_DUMP -FetchDump → 102(WSL) 逐段定位
```

| 脚本 | 平台 | 作用 |
|---|---|---|
| [96_export_b005_onnx.py](96_export_b005_onnx.py) | WSL | 通用 ONNX 导出 + 与 PyTorch 对拍（omg 上 0 子图落 NPU，仅作对照） |
| [97_legalize_b005_onnx.py](97_legalize_b005_onnx.py) | WSL | 通用图的 Einsum 等改写 |
| [98_export_b005_k9050.py](98_export_b005_k9050.py) | WSL | **主导出**：重写前向使张量 ≤4 维，拆 8 段，FP16 安全 Norm/注意力，与 PyTorch 对拍 |
| [137_export_b005_batch.py](137_export_b005_batch.py) | WSL | GPU 链批量导出：Stage-2 每批 2 视角（5 批）、Stage-3 每批 5 视角（2 批），逐段与整链对拍 |
| [99_probe_b005_npu.py](99_probe_b005_npu.py) | WSL | 从 98 切最小子图做算子探针（定位 NPU 坏核） |
| [100_build_b005_device_inputs.py](100_build_b005_device_inputs.py) | WSL | 真实场景 → `bundle/b005/` 测试向量 + 参考输出 |
| [104_probe_projmat.py](104_probe_projmat.py) | WSL | PRoPE 逐算子探针：整层注意力 / 相机矩阵 / SDPA 拆开上机对拍 |
| [105_setup_omg_env.sh](105_setup_omg_env.sh) | WSL | 修 omg 编译环境（CANN 2.35 loader、ascendC 内核库的 Python 运行时），重装 CANN 后重跑 |
| [106_probe_fa.py](106_probe_fa.py) | WSL | 原生 FlashAttention 探针：三处注意力的真实 q/k/v，多种图案上机对拍（目前均未触发融合） |
| [107_check_camera_recon.py](107_check_camera_recon.py) | WSL | 相机接入核对：用手机采集目录在 PC 复现预处理并跑 FP32，与手机 scene.ply 逐字段比 cos |
| [108_render_camera_recon.py](108_render_camera_recon.py) | WSL（gsplat 可用的 env） | 把 107 的 FP32 输出与手机 PLY 渲染成「输入 / FP32 / 手机」对照图 |
| [101_compile_b005_omc.sh](101_compile_b005_omc.sh) | WSL | 98/137 导出 → omg 编译 → 拷进 bundle + 写 manifest.tsv（GPU+768 默认沿用已有 INT8 DPT） |
| [102_localize_b005_device.py](102_localize_b005_device.py) | WSL | 用真机各段 dump 逐段定位算错的段 |
| [103_deploy_b005_hap.ps1](103_deploy_b005_hap.ps1) | Windows | 打 HAP → 装机 → 自动跑基准 → 取日志 / dump |

8 段划分（256²，10 视角）：p0 单视角 tokenizer+stage1（循环 10 次）→ p1 stage2 → p2/p3/p3b/p3c stage3 四层
→ p4 DPT 编码（单视角）→ p5 DPT 解码出高斯参数（单视角，循环 10 次）。raymap 与 PRoPE 的相机矩阵
P / P_inv 在 C++ 侧 CPU 构建（NPU 上算 P 会出错，见约束 10）。

## 首次准备

1. **WSL（Ubuntu2404）**：conda env `finesplat`（torch 2.8 / onnx / onnxruntime，见 `00a_setup_env.sh`）；
   2Xplat 仓在 `/mnt/c/code/2Xplat`（`TWOXPLAT_REPO` 可覆盖）。
2. **CANN Kit**（含 omg 编译器）：WSL 内 `~/Ascend/cann-9.2.0`（`Ascend-cann-toolkit_9.2.0` + `CANN-Kit-tools-7.0.1.1` +
   `kirin9050.run`），conda env `omg`（python 3.10，`pip install patchelf`）。然后跑一次 `bash finesplat/105_setup_omg_env.sh`
   修编译环境（厂商工具链在 glibc ≥ 2.35 的系统上会用系统 loader，导致 ascendC 内核库的进程内 Python 起不来；
   105 号打包装脚本补丁、接 ascendC 算子目录、配 libpython，可重复执行）。编译时 source
   `LoopGS-BA-ondevice-harmonyos/tools/omc_toolchain/omg_env.sh`（机器相关，不入库，101 号会自动 source）。
3. **App 工程**（ASCII 路径，hvigor 不接受中文）：`C:\code\LoopGS-BA-ondevice-harmonyos`，
   原始副本在 `D:\dataset\测试数据\前馈重建训练结果\LoopGS-BA-ondevice-harmonyos`。
   包名 `com.loopgs.b005bench`，签名在 DevEco 里用开发者账号自动生成（`build-profile.json5`，勿提交）。
   DevEco Studio 26.0.0 在 `D:\Program Files\Huawei\DevEco Studio`（hdc 在 `sdk\default\openharmony\toolchains\`）。
4. 手机打开开发者模式 + USB 调试，`hdc list targets` 能看到序列号。

## 常用命令

```bash
# ── WSL：导出 + 编译 + 入 bundle（约 3 分钟；改了 98 或换了 ckpt 后必跑）──
#    输入：$B005_CKPT（默认 B005 6k_20）；输出：~/b005_onnx/*.onnx、~/b005_omc_parts/*.omc、bundle/models + manifest.tsv
cd /mnt/c/code/media_code
bash finesplat/101_compile_b005_omc.sh
#    只重编已有 ONNX：SKIP_EXPORT=1 bash finesplat/101_compile_b005_omc.sh
#    换 checkpoint：B005_CKPT=/mnt/d/.../xxx.pt bash finesplat/101_compile_b005_omc.sh
```

```powershell
# ── Windows：打 HAP → 装机 → 跑基准 → 取日志 ──
#    输出：k9050_deploy_r256\bench_latest.log（JSON：runsMs / lastPartMs / lastLoadMs / outStats cos）
cd C:\code\media_code
pwsh finesplat/103_deploy_b005_hap.ps1
#    bundle 没变只重跑：加 -SkipBuild；不重装：加 -SkipInstall；-Times 3 改轮数

# ── 可选：数值不对时，各段输出落盘并取回，再在 WSL 逐段定位 ──
# pwsh finesplat/103_deploy_b005_hap.ps1 -Target B005_DUMP -FetchDump -Times 1
```

```bash
# WSL 逐段定位（cos 掉的那一段就是在 NPU 上算错的段）
python finesplat/102_localize_b005_device.py \
  --dump-dir "/mnt/d/dataset/测试数据/前馈重建训练结果/端侧部署/k9050_deploy_r256/device_dump" \
  --bundle-b005 /mnt/c/code/LoopGS-BA-ondevice-harmonyos/entry/src/main/resources/rawfile/bundle/b005 \
  --ckpt "$B005_CKPT"
```

真机现场日志：`hdc -t <serial> shell hilog -x | Select-String B005Bench`。
App 里「B005 基准」按钮等同于 `B005_BENCH`；`PROBE` 目标按 `bundle/b005/probe_list.txt` 跑 `b005probe_*` 探针。

## Kirin 9050 / omg 硬约束（踩坑汇总，换模型时先对照）

| # | 约束 | 对策（已在 98 / App 侧实现） |
|---|---|---|
| 1 | 单 `.omc` 鉴权上限 ≈192 MiB（200 MiB 真机加载失败） | 按层拆段，各 ≤140 MiB |
| 2 | 张量 ≤4 维；Einsum 不支持 | 视角折进 batch；Einsum 改 MatMul（97 号） |
| 3 | `Tanh` / `Reciprocal` / `ReduceL2` / `Resize` 双线性 / `Expand` / `BroadcastTo` 不支持或走 CPU | `2σ(2x)−1`、`Div(1,x)`、`x·rsqrt(Σx²)`、常量插值矩阵 MatMul、Tile |
| 4 | omg IO 默认编成 FP16，尺寸对不上 | `--input_type/--output_type=<name>:FP32` 显式指定 |
| 5 | `priority=15` 会把 RoPE 注意力层编出坏核（`NoQuantMatmulAct` 0x56060020） | 保持 priority=5 |
| 6 | RMSNorm / LayerNorm 在 FP16 下溢出 | 先除每 token max\|x\| 再算均方根（`patch_*_fp16_safe`） |
| 7 | 融合 SDPA 核真机算错（cos 0.19） | 手写 `MatMul→Clip→Softmax→MatMul`（`manual_sdpa`） |
| 8 | 第三方应用 ION 内存配额有限，多段不能同时常驻 | 逐段加载/执行/卸载；stage1 `[10,4,1028,1028]` 超配额 → 单视角循环 |
| 9 | 单视角形状下按通道广播的 Mul/Div、`Concat` 走 `executor_*` 核报错 | raymap 改 C++ CPU 构建；用 R 列 Mul+Add 构造射线 |
| 10 | PRoPE 的相机矩阵 P / P_inv（10 相机的 3×3 求逆、SE(3) 求逆、4×4 乘）在 NPU 上算错（cos 0.70 / 0.26）；逐 token 投影本身 4 种写法都对 | `B005_CPU_PROJMATS=1`（默认）：P / P_inv 由 C++ 在 CPU 上算，作为 p1–p3c 的输入 |
| 11 | bundle 解包按「文件大小相同即跳过」，换内容不换大小的文件（如参考输出）不会更新 | 103 号启动前删除参考文件强制重解 |
| 12 | omg 必须用 CANN 自带 glibc 2.35 loader 启动；glibc 目录不能进 `LD_LIBRARY_PATH`（包装脚本的子进程会崩），只能通过 RUNPATH 注入；ascendC 内核库需要 cpython-310 的 libpython，其 libutil 要与 glibc 2.35 兼容 | 105 号一键修复，详见脚本头注释 |
| 13 | ascendC 不支持一次在两个维度上广播的 Mul（`[B,L,1,4] × [B,L,256,1]`），会整段落 CPU；`expand` 出来的 BroadcastTo 也不支持 | 改成 MatMul / 显式 Tile；排查方法：调试级 omg 日志里搜 `check support succ[0]` |
| 14 | **不要开 NNRt `SetPerformanceMode` / `SetBandMode` hints**：同事实测开 hints 慢约 1.8×；我们 256² 实测 NPU 计算 5.2 s → 3.3 s（关），数值不变。执行器默认关（`g_nnPerfHints`），`103 -Perf extreme` 可开 | 已默认关闭 |
| 15 | **公开版 CANN 9.2.0 的 omg 100% 融不出 `LmFlashAttentionFp16`**（同事拆 `libai_npucore_ascendc.so` 确认无融合表；他的 fa_v2.omc 是内部 DDK510 编的）。别再试 ONNX 写法 | 长序列注意力走 GPU Vulkan FA2（同事路线）或自研 AscendC CubeV2（L≤1024） |
| 16 | **App 内单段 NPU 工作区控制在 ≤145 MiB**：实测 216 MB 可加载，422 MB 在 `Executor_Construct` 返回空（运行期 ION/工作区分配失败）；`Compilation_Build rc=1` 则是体积鉴权（553 MB 单模型即此类），两道门不同 | 384²/768² 必须把注意力搬出 NPU 并细拆 |
| 17 | 图内按 Query 分块对 omg 内存估算**无帮助**（分块间不复用，估算 = 所有分块之和） | 不要用图内分块解决内存 |
| 18 | 导出避坑（同事）：LayerNorm 用 opset-17 原生 `LayerNormalization(axis=-1)`（碎算子版 FP16 掉 8.5 dB）；C≥512 的线性层用 `[1,L_pad16,C]` BatchMatMul 不用 1×1 Conv；禁 `permute(0,2,1,3)`；上采样用 ConvTranspose2d(k=2,s=2) 或 ResizeBilinearV2Inner（手写双线性被 CANN 误编译 cos=0.018）；Erf GELU 改 tanh 近似 | 编译走 `atc --framework=5 --use_origin_format=true` + FP16 I/O |
| 19 | `model_run_tool_internal` 是内部工具，零售机 hdc 直接跑被拦（rc=126）；不要指望用它在手机上做对照 | 对照一律用签名测试 HAP |
| 20 | **GPU 注意力链（`B005_GPU_ATTN=1`）**：每个 Transformer 块拆成 NPU pre（ln1→to_qkv→q/k norm→RoPE/PRoPE，输出 q,k,v `[B,C,L]`，C=H·64）→ Maleoon Vulkan FA2 → NPU post；相邻 post_{i-1}+pre_i 合成一段 `g_*_mid`，同时输出残差流 x。256² 共 20 段，最大工作区 26 MiB，真机端到端 8.5 s，cos 0.9997–0.99997；**768² 真机跑通 44 s，cos 0.9996–0.99999**（GPU 注意力合计约 6.4 s，与同事 896² 的 6.8 s 同量级；NPU 侧约 36 s 是差距，见 27） | `wsl_gpu_export.sh`/`101 B005_GPU_ATTN=1`/`103 -Target B005_BENCH_GPU`；各段 omc 名含 `g_` |
| 21 | **`RunAttentionGroupFp16(C, L, views)` 的 views 是「拼成一条长序列做跨视角注意力」，不是 batch**（内部 `L_total = L·views`）。RoPE 块 10 个视角必须逐视角调用（views=1），否则互相 attend（ctx cos 掉到 0.73）；只有 stage3 PRoPE 整批 `[1,10L,C]` 才传 views=1 + 长 L；stage2 PRoPE 分组 `[5,2L,C]` 是 5 次独立调用 | App `runPart` 的 GPU 分支已按序列逐条调用 |
| 22 | **App 的 store 按名字存中间张量：段的输入与输出同名时（GPU 链 `g_*_mid` 的残差流 x 吃 x 吐 x），运行前 `store[输出].assign(…,0)` 会把还没喂进去的输入清零**（真机 p10 in[1] 全 0 → PRoPE post 算「错」，x cos 0.40；mid1 吃 x0 所以对，极具迷惑性） | `runPart` 里输出缓冲改到第 0 次输入拷之后再分配 |
| 23 | **段输出与被同段后续算子消费的张量不能是同一个节点**：探针实测 post 后接 ln1(x) 时 x 输出 cos 0.89（单独 post 正确），输出改成独立节点 `x + 0·sum(x)`（不可折叠、数值不变）后 1.000000；x 若是分组张量 reshape 的别名视图，消费者和输出要各读一个 `_tap` | 98 号 `_tap()`；同事的 `[B,C,1,L]` FP16 输出布局是另一种绕法 |
| 24 | **拆分 pre/post 的两个等价性陷阱**（段内 ORT 自洽、链路全错）：① `[B,nh,L,dh]`→`[B,C,L]` 必须先 `permute(0,1,3,2)` 再合并 (nh,dh)，直接 `reshape` 按内存硬重排；② PRoPE 的 v 也要过 `tkv` 变换（与 `forward_with_P` 的 `block_diag(v, tkv)` 一致） | 98 号末尾「链路对拍」：GPU 模拟链 vs 整网前向 x2/s2/s3 cos 必须 ≥0.9999 |
| 25 | 分段 ORT 对拍只证明 ONNX≡torch 函数，证明不了链路拼接；真机定位用 `103 -Target B005_DUMP_GPU -FetchDump` + `102 --gpu`（按段号落盘 q/k/v/ctx/x，用手机上一级输出喂 PC 下一级逐级比） | 102/107 号 |
| 26 | bundle 的 `manifest.tsv` 第三列字节数过期 → 真机解压报 `Rawfile size mismatch`，整条基准跑不起来（任何脚本改了 bundle 里的非模型文件都会触发）。101 号已改为按实际文件重算；新增 bundle 文件的脚本要照做 | `101`/`107_compile_probe.sh` |
| 27 | **768² GPU 链的 I/O 必须 FP16**：g_* 段 FP32 I/O 下 `g_s2_mid1` 真机 `Output tensor alloc failed`（q/k/v/x 各 47 MB + 输入近 300 MB ION，再加 200 MB 工作区）；101 号把 g_* 段中间 I/O 编成 FP16（P/P_inv、raymap、p4/p5 保持 FP32），App 的 store 按实际 dtype 存取、GPU 步直接吃 FP16。**性能待办**：NPU 侧 36 s，段内仍有 `executor_permute_0213_single_col_loop_twobyte`、four2five/five2four 格式转换，编译路径已对齐同事的 atc 入口（`B005_COMPILE_ATC=1`，101 号）：20 段图审计与 omg 直编一致，真机 43.3 s vs 44.2 s，**编译路径不是瓶颈**；对齐 atc 后每轮 stage1 4.2 s / stage2 10.4 s / stage3 10.7 s / DPT 18 s；DPT 按清单优化后见 28 | 101 号 IO 规则；App `storeF16`/`srcBytes` dtype 转换 |
| 28 | **DPT 头按同事清单逐条对（768²，p4+p5 18 s → 8.9 s，整链 43.3 → 36.9 s）**：① norm1/2/3 与 gaussian_decoder 开头的 LayerNorm 改 opset-17 原生 `LayerNormalization`——碎算子版真机 454 ms vs 原生 57 ms（108 号探针），98 号 `NATIVE_DPT_LN`；② 射线/xyz 改行主序写法 `[V,3,N]` + 归一化前置（`RAY_ROWMAJOR`），p5 9.2 → 7.7 s；③ 卷积本身不是瓶颈：1024→1024 3×3 @96² 单层 61 ms（约 25 TFLOPS）；④ 像素重排里的 `permute_0213`（5 MB 量级）与 INT8 量化（同事用内部 DOPT 工具，我们的 CANN 没带）未做。剩余 p5 ≈ 0.77 s/视角，主要是射线段（Concat 无 NPU 转换落 CPU；Tile 写法真机 RunSync rc=1） | 108 号探针脚本；`B005_DPT_NATIVE_LN=0`/`B005_RAY_ROWMAJOR=0` 可回退 |
| 29 | **数据集相机的约定**：`*_stage1_cameras.json` 的 `rotation3x3`+`position` 是 OpenGL 约定，评测用的是转换后的 `cameras_mvp.json`（OpenCV w2c）。直接拿 stage1 相机当 OpenCV c2w 喂模型，重建是一团巨大高斯（case1 PC 渲染 10 dB）；改用 cameras_mvp 后 PC 上 FP32 结果与官方评测一致（72 号 29.27 dB）。109 号负责把 case 打包成手机的采集目录（走 bundle manifest 进 `work_tmp/ds_<name>`，hdc 不能直接写 App 沙盒） | 109 / 110 / 111 号 |
| 30 | **亮屏时一站式重建失败（g_s2_mid2 Output tensor alloc failed）**：相机只要被打开过一次，CameraDaemon 就为预览流常驻 **1.36 GB** ION（AR 引擎和相机 Kit 两条路一样；App 进程退出才还）。一站式拍摄后进入 B005 时本进程还握着约 0.98 GB，整批链峰值再加约 0.66 GB 就超预算。**2026-12-24 已按同事经验把 stage2/3 的 NPU 段改成逐视角**（见约束 36），段加载前 ION 峰值 656 → **446 MB**；重建期间摘掉取景 XComponent 的改动也保留。**一站式实测（2026-12-24 用户手持拍摄）：重建成功**，开始前进程 ION 1.08 GB、全程无分配失败；但随后**查看器加载场景失败**（进程仍占 ION ~0.95 GB、另有 ~0.87 MB 堆被换出，日志出现 ailed to map header），页面停在占位图、拖动无响应，彻底退出 App 后从相册可正常查看。**真正原因（2026-12-24 第二次手持复测后定位）**：一站式结果页的流程假定场景已在重建期间经 T0/T1/T2「热替换」进入查看器，重建完成直接切到结果页；B005 只写出 scene.ply，**没有任何代码把场景加载进查看器**，页面停在占位图（拍摄的最后一帧），所以拖动无响应。内存释放的改动（`ArOverlapDrainAndReleaseAllModels()` 里增加模型缓存与逐帧特征缓存清理）保留，但实测只释放约 22 MB，并非本问题的原因；进程里另有约 0.9 GB 图形内存的来源尚未定位（查看器单独运行只占 65 MB，重建单独运行结束后为 0）。**已修（待复测）**：`runZeroTouchPipeline` 在 B005 成功后显式调用 `viewerLoadScene(ply, cameras.json, displayMaxSplats)` 再进入结果页。 | 103 / 118 号 |
| 31 | **🔴 重建糊的真正原因：opacity 漏乘 0 阶球谐常数 C0**。官方渲染链路是 `opacity → _spherical_harmonics(degree=0) → sigmoid`，0 阶基函数自带 C0 = 1/(2√π) ≈ 0.28209（sh_eval.py:33）；我们之前直接 `sigmoid(opacity + bias)`，logit 被放大 3.5 倍，alpha 从 ~2% 掉到 ~1e-5，只剩少数大高斯可见。98 号已把 C0 折进导出的 logit（`(opacity + bias) × C0`），case1 PC 渲染 14.56 → **29.21 dB**。之前怀疑的 TF32 / 注意力 FP16 / 层输出 FP16 / 残差 FP16 都已用 111–114 号逐一排除（均无影响） | 113/114 号 |
| 32 | **手机 vs PC 的差距（case1 20.4 vs 29.2 dB）是 PC 参考渲染器 110 号读 PLY 的错，不是手机重建的错**。手机 scene.ply 用 PC gsplat 按正确布局渲染 = **29.20 dB**，与 PC FP32（29.21 dB）一致，逐系数 cos 1.0、幅值比 1.00。之前把差距归因于「段内 FP16 累积误差」是错的：117 号用手机预处理输入在 PC 上跑 FP32，高斯逐点抖动同样大但 PSNR 仍 29.2，说明逐点误差不影响画质。116 号的逐段误差数据本身有效，只是不能用来解释画质 | 110 / 117 / 121 号 |
| 33 | **🔴 App 把颜色的高阶球谐系数转置了（已修，2026-12-24）**：模型输出 `feature[N,4,3]` 是 `[系数, 通道]`（与 gsplat 的 shs 同布局），App 的 `f_rest[9]` 是通道优先 `[R1..R3, G1..G3, B1..B3]`。此前 `napi_b005_bench.cpp` 写成 `f_rest[c*3+k] = feat[3 + c*3 + k]`，把系数当成了通道。后果：① 查看器颜色错（PC 上模拟这种读法只有 13.98 dB，正确 29.28 dB）；② 写出的 PLY 不是 INRIA 布局（`f_rest_i` 下标 0-2/15-17/30-32 实际是「系数 1/2/3 的 RGB」）。修正为 `f_rest[c*3+k] = feat[3 + k*3 + c]` 后重装重跑：PLY 变成标准 INRIA 布局并与 PC 逐系数一致，查看器截图（相机预设 0）与输入图 24.2 dB、颜色正常（截图含 JPEG 压缩与查看器 8 bit SH 量化，且取景比原图略放大）。**排查口径**：对比手机/PC 画质前先确认 PLY 来自哪一版 App——110 号默认按 INRIA 读，旧 App 的 PLY 要加 `--rest-layout app` | 110 / 124–127（临时探针） |
| 34 | **查看器取景偏大 0.6%（已修，2026-12-24）**：`cameras.json` 原来只有 c2w 和 K，查看器用 `refSide = 2×max(cx,cy)` 反推图像边长，case1 得 763.2（真实 768），焦距随之偏大，相机预设截图与 PC 渲染只有 24.3 dB。现在 `cameras.json` 每个相机多写 `width`/`height`（B005 写 res），`CameraPose` 增加这两个字段，`ApplyCameraFromPose` 优先使用；旧场景没有该字段时仍按原办法估算。修后同一取景下手机截图 vs PC gsplat 渲染 **29.65 dB**，vs 输入图 24.1 → **28.27 dB**（PC 渲染 vs 输入图 31.16）。剩余差距主要是查看器把高阶 SH 压成 8 bit（尺度取全场景最大值 58，步长 0.46；PC 上模拟这一步损失约 0.9 dB）和截图 JPEG | 130–132（临时探针） |
| 35 | **768² GPU 链耗时拆解（2026-12-24，亮屏，3 轮均值 36.1 s；此前 110 号把 4 轮 partMs 累加当成单轮，已修）**：NPU 计算 **29.7 s** + 模型加载 2.0 s + CPU 搬运 1.9 s + 其余约 2.5 s。分段：stage1 5.4 s（GPU 注意力 3.2 s）、stage2 8.7 s（NPU 7.3 s）、stage3 7.7 s（NPU 7.4 s）、DPT-a 1.1 s、**DPT-b+高斯头 5.8 s（10 视角，最大单项）**。同事同机 896² 约 14 s（NPU 9.9 s 与 FA2 6.8 s 异步重叠）。试过：`OH_NN_PERFORMANCE_NONE` 代替 EXTREME 无差别（36.1 vs 36.0 s），按同事建议保留 NONE。下一步：① stage2/3 NPU 段逐视角导出（同时解决约束 30 的内存问题）；② 大张量 4 线程 memcpy（同事实测整链 I/O 400–480 ms）；③ p5 拆分/算子层优化 | 103 / B005_BENCH_GPU768 |
| 36 | **stage2/3 的 NPU 段已改为逐视角（g_s2v_*/g_s3v_*，2026-12-24）**：98 号在 GPU 链导出后，用 views=1 的 wrapper 再导 14+12 个单视角段（`g_s2v_pre0 / post{i} / pre{i} / end`，stage3 同），每段与整批段对应视角切片逐项 cos≥1.0（torch 与 ORT 双重对拍）；PRoPE 块的投影/输出变换是逐 token 运算，按视角切数学等价，GPU 注意力步仍按整批/分组做。101 号 `B005_COMPILE_ONLY` 支持增量编译；相机矩阵输入改按「[.,4,4] 形状」判 FP32（post 段的 Pinv 会被裁掉，按「最后两个输入」会把 x 误判成 FP32）。App 链：每个 Transformer 块 = post 段 → pre 段 → GPU 注意力；store 里的 q/k/v/x/ctx 按 10 视角连续存放，GPU 步输入按序列分组重排、输出 ctx 再按视角拆回。**验证**：基准向量 xyz cos 0.9996（与整批链相同）；case1 手机 PLY 在 PC 渲染 **29.21 dB**（整批链 29.20，PC FP32 29.21）；耗时 37.5 s（整批 36.1 s，+4%）。**踩过的坑**：① 逐视角循环里段的输出若与输入同名（都是 `x`），第 0 个视角会先把输出缓冲重新分配清零，第 1 个视角起读到的是这块被清零的缓冲——相邻 post 段的输出键按奇偶交替用 `xa`/`xb`；② 合并 post+pre 的 mid 段在真机上 x cos 只有 0.35（输出与 LayerNorm 输入共用缓冲），拆成两个 omc 解决；③ RoPE 块落盘的 q/k/v 行序与 PC 不同但注意力结果一致，对拍只看 x/ctx/段末输出 | 98 / 101 / 118 号；App 改动见 `finesplat/APP_CHANGES_k9050.md`（`app_src/napi_b005_bench.cpp` 为整份源码） |
| 37 | **耗时对比与优化清单（2026-12-24，逐视角链 37.5 s vs 同事 896² 整链 13.8–14.4 s）**。我们的 NPU 计算约 24 s、GPU 注意力约 5.5 s、加载 2.0 s、CPU 搬运 2.6 s；同事 NPU 9.9 s + FA2 6.8 s 异步重叠。分段对比（同事 `super18_v14_segments_clean.json`，896² 比我们还大）：stage1 2.1 vs 1.8 s；stage2 7.4 vs 2.0 s；stage3 7.0 vs 3.1 s；DPT 6.8 vs 3.0 s（同事 DPT 已 INT8 量化）。**可做的优化（按性价比）**：① GPU 注意力换 v2 核——App 的 `spirv_flash_attn.h` 里已有 v2/v2_rect，但 `vk_flash_attn.cpp` 建的是 v1/v1_rect 管线；stage1 两次注意力各 1.5 s，同事同量级约 0.4 s；② 大张量 4 线程 memcpy（同事 `nnrt_segment.cpp` 的 `MemcpyPool`，≥2 MiB 并行），搬运 2.6 s → 约 0.5 s；③ 每块 post/pre 合回一个 omc 并 2 视角一批（同事切法），NPU 调用数减半以上——需先解决合并段 x 被原地改写的问题；④ DPT 用 CANN 自带 DOPT `Quant_INT8-8` 量化，p4+p5 6.8 s → 约 2.5 s；⑤ 模型常驻/缓存（逐视角 omc 总量约 150 MB）省加载 2 s，受进程 NPU 权重预算限制；⑥ NPU 与 FA2 异步重叠（同事做法），在①之后再做意义最大 | 103 / B005_BENCH_GPU768；同事 `05_896_segment_tables_and_receipts` |
| 38 | **优化①②的实测结果（2026-12-24 下午）：两项都没有带来收益，已全部退回**。① FA2 v2 核（App 自带、与同事发布的 SPIR-V 哈希一致，push constant 与绑定布局同 v1）：直接替换管线后 GPU 注意力反而变慢——stage3 `16×5800` 230 ms → 1115 ms、`16×580×10` 107 ms → 212 ms。同事的 v2 应是配合其运行时的 `head_major` 布局（跳过 transpose shader）等条件使用，不能只换管线。② 4 线程 memcpy（≥2 MiB）：ION 张量拷入拷出 2.6 s → 4.4 s，更慢，已退回单线程（`MemcpyPool` 代码保留未启用）。**另发现测量不稳定**：下午连续基准后，同样的 v1 代码 stage1 注意力从上午的 1.5 s 变成 3.6 s（整链 37.5 → 45.5 s），熄屏/亮屏、闲置 200 s 后都一样，原因未定位（系统内存 8.9/11.5 GB、swap 2.4 GB 在用；GPU 侧无法读取温度/频率）。**做耗时对比前必须先跑一次基准确认 stage1 注意力回到 ~1.5 s，否则数据不可比。** | 103 / B005_BENCH_GPU768 |
| 39 | **DPT INT8 量化：工具缺失，暂不能做（2026-12-24）**。同事文档写「用 CANN 9.2.0 自带 DOPT `Quant_INT8-8`」，但我们装的三件套（`Ascend-cann-toolkit_9.2.0` + `CANN-Kit-tools-7.0.1.1` + `kirin9050.run`，均在 `~/Ascend/cann-9.2.0`）里**没有 DOPT**：全目录搜 `dopt`/`amct`/`Quant_INT8` 只命中编译器内部的量化算子调度代码，没有可执行的量化工具；同事资料里也没有量化命令或标定脚本，只有结果（`dpt_super_ab_b2.omc` INT8-8，157 MiB，2.5 s）。自写 QDQ 量化再靠 omg 融合成 `executor_conv_s8` 理论可行但工作量和不确定性都大。**需要向同事确认 DOPT 的包名/版本/安装路径和标定命令。** 用户已同意「试一试，判断画质损失与速度提升」，验收标准：case1 PC 渲染画质下降 ≤ 0.2 dB | 101 号环境 |
| 40 | **剩余可做的优化（2026-12-24，基于上午 37.5 s 基线的逐段数据；INT8 量化因缺工具搁置）**。耗时构成：NPU 23.6 s（stage1 2.1 / stage2 7.2 / stage3 7.6 / DPT+p5 6.8）、GPU 注意力 6.2 s（stage1 3.2、stage2 1.5、stage3 1.5）、模型加载 2.0 s（44 次）、CPU 搬运 2.6 s、其他约 3 s。**最贵的 NPU 段是 PRoPE 块的 pre**：stage2 每个 1.82 s、stage3 每个 0.90 s，合计约 7.2 s（占 NPU 31%），而 RoPE 块的 pre 只有其一半（0.94 / 0.40 s）——PRoPE 的 `qkv_transform` 里 `tiled_projmat`（4D BatchMatMul）×3 加多组 rope 系数变换，图里小算子多，疑似有低效 permute 核（约束 27 提到过 `executor_permute_0213_single_col_loop_twobyte`）。按性价比的候选：① **用 `tools/msopt/bin/msopprof` 给 PRoPE pre 段做算子级耗时剖析**，再针对性改图（预计 7.2 → 4 s 左右）；② **逐视角模型常驻**（stage2/3 的 32 个小 omc 共约 150 MB，受进程 NPU 权重预算限制需实测），省加载约 1.5 s；③ **p5 输出改 FP16**：p5 每视角输出 34M 个 float（约 136 MB），10 视角拷出 572 ms，FP16 可减半并省一半 store 内存；④ **合并 post/pre 为一个 omc**：省 22 次加载与中转（约 2 s），前提是解决合并段 x 被原地改写的问题；⑤ **NPU/GPU 逐视角流水**：GPU 注意力 6.2 s 藏到 NPU 计算后面（同事做法），逐视角结构天然适合「NPU 算第 v+1 个视角时 GPU 算第 v 个」，收益最大（最多 5–6 s），改动也最大。stage1 的 GPU 注意力 1.5 s/块 与同事 v2 核的参考速度（同算力量级约 1.4 s）相当，不是瓶颈 | 103 / B005_BENCH_GPU768 |
| 41 | **RoPE 系数应用改为整块写法（2026-12-24，待真机测速）**。静态分析（`strings` 数 omc 里的算子名）：PRoPE pre 段有 156 Slice / 89 Transpose / 74 Mul，RoPE pre 段 104 / 32 / 56——官方 `_rope_apply_coeffs` 按维度对切片再拼接，小算子多，NPU 时间主要在核启动。98 号 `K9050Prope._rope_fns` 改为等价的 `t*cos2 + swap(t)*sin2`（`B005_ROPE_ORIG=1` 退回官方写法），导出链路与整网前向对拍通过、12 个 pre 段已重编（bundle 已更新）。改后 PRoPE pre：120 Slice / 89 Transpose / 64 Mul / 60 Concat——**Transpose 一个没少**，说明转置主要来自 `tiled_projmat` 的 permute 和 qkv 的 `[B,nh,L,dh]→[B,C,L]` 重排，下一步要改这两处。真机测速需手机重新连接；`msopprof` 只支持模拟器，真机算子级耗时暂无工具 | 98 / 101 号 |
| 42 | **约束 41 的真机结论：RoPE 整块写法在 NPU 上更慢，已退回**。实测 PRoPE pre 1.82 → 2.32 s、RoPE pre 0.94 → 1.27 s（慢 25–40%）：算子数少了但新增的 Concat 在 NPU 上代价高。默认已改回官方写法并重编 12 个 pre 段（`B005_ROPE_FUSED=1` 可再启用）。**教训：NPU 上算子少不等于快，Concat/Tile 这类重排很贵；下一步应针对 `tiled_projmat` 和 qkv `[B,nh,L,dh]→[B,C,L]` 重排里的 Transpose（每段 89 个）想办法，而不是减少切片数量**。GPU 注意力 3.6 s 的异常在重插手机后仍在，待查 | 103 / B005_BENCH_GPU768 |
| 43 | **GPU 注意力 3.6 s 的分段计时（2026-12-26，运行器自带 SubTimings，日志 `B005 gpu attn sub`）**：stage1 `H=4 L=9220 views=10` 总 3592 ms = 拷入 69 + **GPU 计算 3440** + 拷出 57。时间几乎全在 GPU 核内，改数据布局（只能省重排与拷贝）解决不了。注意力缓冲已是 `DEVICE_LOCAL`，不是系统内存问题。按同事参考（`16×7880²` 约 415 ms）折算，我们这一步的算力量级应约 140 ms，实际 3440 ms，差 20 倍以上；且上午同一代码测到过 1.5 s。**手机不允许读取 GPU 频率/温度（`/sys/class/devfreq`、thermal 均拒绝），无法确认是否降频**。同事文档提到「无锁频 + 无性能 hints」是特定测试条件，暗示其生产环境另有频率设置，需向同事确认 FA2 计时条件（是否锁频、App 是否前台、perf 模式）。日志里还有 `HW_GPU_CPL: sched_setscheduler set FIFO failed`（App 给 GPU 线程设实时优先级被系统拒绝） | 103 / B005_BENCH_GPU768 |
| 44 | **查看器转动卡顿的原因（2026-12-26）**：是「视角移动触发的逐帧 CPU 排序/整理」，不是 GPU 渲染功耗。依据：同一个 B005 场景 147 万高斯，相机静止时查看器表头显示约 400 FPS（静止不排序）；`[VIEWER_CAP_SWITCH]` 在 30 万高斯下 `sort_ms=8.68 render_ms=3.63`——绘制本身很便宜，排序是渲染的 2.4 倍；相机一动查看器就把全部可见高斯按深度重排（6 线程基数排序，`kSortWorkers=6`），134 万可见高斯约为 30 万的 4.5 倍 → 每帧排序 35–40 ms，再加整理，转动时只有 20–25 FPS。**缓解**：① 查看页「工具 → 切换显示密度」降到 30–50 万立刻见效；② App 侧给 B005 场景默认设显示密度上限（如 60 万）或加载时按不透明度剔除——但本场景 alpha>0.05 的高斯仍占 72.8%，剔除收益有限，显示密度上限更有效；③ 排序隔帧/增量排序可再做，收益中等 | APP_VIEWER_SMOKE 日志 |
| 45 | **约束 44 的更正：卡顿不在 CPU 排序，在拖动时每帧的 GPU 渲染（2026-12-26，`BATCH2_VIEWER_SNAP` + `test_touch` 实测）**。134 万高斯拖动时：`sortMeanMs=9.9 compMeanMs=0.25 drawMeanMs=1.6 renderMeanMs=115.9 → 8.6 FPS`。同事查看器的排序本身已是「异步排序线程 + 拖动不等待 + 转动 >2.5° 才重排」，9 ms 不是瓶颈。GPU 每帧时间随渲染分辨率变化（1008²→116 ms、706²→66 ms、504²→43 ms），**与高斯数量关系不大**（限到 70 万/50 万仍 101/92 ms），`eps2d` 调大也不减少绘制数——说明主要是每像素的固定开销（全屏后处理/合成通道），不是高斯覆盖。**已做**：B005 场景加载后 `viewerSetRenderOptions(mode, scale, 0.1, 1, dragScale=0.5, 3, false)`，拖动时 50% 分辨率（≈23 FPS），松手恢复全分辨率；待用户手持确认。**待查**：`gpuProjMs/gpuCompactMs/gpuDrawMs/gpuPresentMs` 统计均为 0（未启用 GPU 计时），需打开后才能确定是哪一段通道耗时 | APP_VIEWER_SMOKE / BATCH2_VIEWER_SNAP |
| 46 | **约束 45 的更正：打开 `profile_gpu` 后，GPU 耗时几乎全在绘制高斯的 draw pass（填充率），不是全屏后处理（2026-12-26，`--pb profile_gpu true`）**。134 万高斯拖动 100% 分辨率：`gpuProj 6.6 / compact 5.6 / draw 102.3 / present 4.5 ms`。按 PLY 估算该视角平均每像素被 **~130 层**高斯叠画（quad 总面积 1.35 亿像素），片元着色器每层都做高斯衰减+混合，所以时间随分辨率线性变、不随高斯数量变。**已做（原生层 `gs_renderer.cpp`）**：`isDragActive`（拖动+惯性）期间把 σ×`dragSplatScale`（默认 0.7，面积×0.49，仍按 3σ 截断所以边缘平滑），松手恢复；新增 `viewerSetRenderOptions` 第 9 个参数（napi `argc/argv` 必须同步改成 9，否则 ArkTS 传 9 个参数会直接 SIGSEGV——本次踩坑）。实测整帧：100% 116 ms → 50% 47 ms → 50%+σ0.7 35 ms → **40%+σ0.7 29 ms（35 FPS）**，App 一站式已用 0.4/0.7。再往下收益递减，剩余是排序 ~15 ms 与 134 万实例的顶点固定开销。**沙盒路径**：`aa start --ps inputs` 要用 `/data/storage/el2/base/haps/entry/files/...`（App 内看不到 `/data/app/el2/...`），报告用宿主路径 `cat /data/app/el2/100/base/com.loopgs.b005bench/haps/entry/files/<outDir>/viewer_snap_report.json` 读 | BATCH2_VIEWER_SNAP |
| 47 | **Stage-2 每批 2 视角、Stage-3 每批 5 视角批量导出（2026-12-27）**：137 号导出 24 个批量段（`g_s2b_*` / `g_s3b_*`），768² OMC 全部 `NPU:1, CPU:0`、最大 19 MiB；PC 逐段与整链对拍 cos≈1，真机输出无 NaN（xyz 0.9961、feature 0.99976、scale 0.99991、rotation 0.99875、opacity 0.99960）。真机 1 次预热 + 2 次计时：**40.36 s**（40.51 / 40.22），Stage-2 NPU 7.14 s（原 7.52）、Stage-3 NPU 7.30 s（原 7.62）、加载 3.04 s、搬运 1.88 s；整链与逐视角基线 40.14 s 基本持平，说明减少 NPU 调用次数只省下约 0.8 s 计算，未改变总耗时，瓶颈仍在 NPU 算子吞吐、GPU 注意力与 CPU 重排。101 号 GPU+768 默认 `B005_SKIP_DPT=1`，沿用已有 INT8 p4/p5；旧 `g_s2v_*` / `g_s3v_*` 会自动从 bundle 清理 | 137 / 101 / App `napi_b005_bench.cpp` |
| 48 | **NPU/GPU 逐视角（逐组）流水重叠（2026-12-27）**：独立 Vulkan 线程 `AsyncGpuAttentionWorker` 独占 `VulkanFlashAttnRunner`，主线程只提交 job / 等依赖，NNRt 仍严格主线程串行（**不要改成多线程并发调 `OH_NNExecutor_RunSync`**）。Stage-1 逐视角提交 10 条；Stage-2 按 2 视角一组，RoPE 每组 2 条独立序列、PRoPE 每组 1 条 2 视角长序列；Stage-3 按 5 视角一组，RoPE 每组 5 条、PRoPE 等两组跑完拼 1 条 10 视角长序列。阶段内 `reuseQkv=true` 复用 q/k/v，避免异步 GPU 还在读时被 `assign()` 清零；换阶段先等上一阶段 GPU 完成再重建大缓冲。JSON 新增 `lastGpuWaitMs` / `lastGpuJobMs` / `lastOverlapMs`。768² 真机 1 预热 + 2 计时：**32.12 s**（32.12 / 32.11，复测 32.28 s），较 40.36 s 基线省 8.1–8.25 s（约 20%）；复测拆解：NPU 18.56 s、GPU job 14.00 s、加载 3.24 s、搬运 2.17 s、显式等 GPU 6.42 s、估算重叠 5.67 s；cos 与优化前完全一致。`runGpuPipeline` 依赖当前 `MakeChainGpu` 段号（Stage-1 0..5、Stage-2 6..17、Stage-3 18..41、DPT 42+），改段顺序须同步改调度；4 线程 ION memcpy 仍关闭（实测更慢） | App `napi_b005_bench.cpp` |
| 49 | **合并 post/pre 段，减加载、搬运与重排（2026-12-27）**：把相邻 `post(i-1)+pre(i)` 合并为 `mid` 段（输入 ctx,x,P,Pinv，输出 q,k,v,x），Stage-1 的 `tok+pre0` 合并为 `g_s1_tok_pre0`。链从 45 项降到 **34 项**，NPU OMC 从 30 段降到 **19 段**（Stage-1 3、Stage-2 5、Stage-3 9、DPT 2），GPU 注意力 14 步、CPU 解码 1 步不变；`MakeChainGpu`/`gpuPipelineSupported`/`runGpuPipeline` 段号改为 Stage-1 0..4、Stage-2 5..13、Stage-3 14..30、DPT 31+。合并段不再走 post→store→pre 的中转，也不再用 `xa/xb` 交替：`prepareStage` 预分配整块 `store["x"]`，`runNpuPart` 把 `x` 纳入阶段内复用，每个 batch 先把 x 切片拷入 NPU 张量、RunOnce 后再写回同一片，顺序安全；`g_s1_mid`/`g_s2b_mid`/`g_s3b_mid` 的 LayerNorm 消费者走 `_tap(x)`、输出走 `_tap2(x)` 两个独立旁路，避免真机原地写回污染输出（旧写法真机 x cos 0.35）。101 号按 `G_PARTS` 自动清理 bundle 里旧的 `g_*` omc（`g_s1_tok`/`g_s1_pre0`/`g_s2b_post*`/`g_s2b_pre1..3` 等）。**验证**：137 号 768² 17 段 PyTorch/ORT cos≈1.000000，整链 x2/s2/s3 cos=1.0000000；OMC 全部 `NPU:1, CPU:0`；真机 1 预热 + 2 计时 **30.66 s**（30.81 / 30.51），较 32.28 s 省 1.62 s；拆解 NPU 18.46 s、GPU job 13.93 s、加载 2.56 s、搬运 1.97 s、显式等 GPU 5.84 s、估算重叠 6.42 s；输出无 NaN，cos xyz 0.996984 / feature 0.999764 / scale 0.999913 / rotation 0.998758 / opacity 0.999595；`B005_RECON` 回归 31.35 s、1,474,560 高斯、PLY 365,692,412 B。日志 `bench_pipeline_merged_768.log` | 98 / 137 / 101 / App `napi_b005_bench.cpp` |
| 50 | **Stage-1 GPU 输出直接 token-major + 按范围 flush（2026-12-27）**：新增 `flash_attn_transpose_out_token.comp`，把 FA2 的 `[H,L_pad,64]` 输出一次写成 `[L,H·64]`，worker 不再在 CPU 上做 `tmp_[C,L]→ctx[L,C]` 双层转置；dispatch 必须是 `(1, ceil(L/8), H)`（沿用旧 `(L/16,4,H)` 只会写前 32 行，cos 会掉到 0.73）。`RunAttentionGroupFp16(..., token_major_out=true)` / `RunBatchedAttentionFp16` 直接输出 token-major；同时把 `VK_WHOLE_SIZE` 的整块 47 MB flush/invalidate 改为按实际写入字节的范围操作，并按 `nonCoherentAtomSize` 对齐 host-visible buffer。恢复 `kStage1GpuBatch=2`（10 视角分 5 个 GPU job；`batch=10` 会让流水重叠消失、整链退化到 32.89 s）。真机 1 预热 + 2 计时：**30.617 s**（30.523 / 30.711），基线 30.729 s；GPU job 含 CPU 转置从 14.078 s 降到 13.124 s，显式等 GPU 5.61 s，估算重叠 5.81 s；输出 cos 与基线一致（xyz 0.996984 / feature 0.999764 / scale 0.999913 / rotation 0.998758 / opacity 0.999595），无 NaN。范围 flush 本身相对上一版 30.644 s 基本持平（噪声内），保留是为了避免重复刷新整块缓冲。**同事口径核对**：其生产运行时实际仍创建/使用 `kSpv_flash_attn_d64_fp16` / `_v1_rect`（与我们 App 中 SPIR-V 哈希一致），v2 的 `BK=32` 在该 GPU 上曾出现 occupancy cliff（10.38→19.39 s）；同事 896² Stage-1 是 SRA2 矩形注意力（Q 12548 / KV 3140），B005 768² 是每视角 9220² 完整注意力（单头 pair 数约 2.16×），不能直接拿 415 ms / 6.8 s 当同算力基准 | App `vk_flash_attn.cpp` / `napi_b005_bench.cpp`；日志 `bench_stage1_batch2_rangeflush_20261227.log` |
| 51 | **GPU 链全程 token-major 布局（2026-12-27）**：`98` 的 `B005_GPU_TOKEN_MAJOR=1` 让 Stage-1/2/3 的 q/k/v 在 NPU 段内全程保持 `[B,L,H·64]`，PRoPE 直接做 4D BatchMatMul，输出 `ctx` 也保持 `[B,L,C]`；`_attn_pre` 必须用 `torch.split(...).reshape` 而不是 `view(B,L,3,nh,hd)+unbind(2)`，否则会留下 OMG 不接受的 rank-5 `Split`。RoPE 系数在 `K9050Prope.__init__` 预转置成 `[1,Lc,1,F]` buffer，避免导出图里先 `Tile` 再 `Transpose`。Vulkan 新增 `flash_attn_transpose_in_token.comp`（`[L,H·64]→[H,L_pad,64]`，dispatch `(1,ceil(L_pad/8),H)`）及 `pipe_tin_token_` / descriptor；`RunAttentionGroupFp16(...,token_major_in=true)`、`RunBatchedAttentionFp16(...,token_major_in=true)` 直接吃 token-major 输入。`napi_b005_bench.cpp` 的 GPU worker 全部传 `token_major_in=true`；Stage-3 PRoPE 两个 5 视角块沿 token 行连续 `memcpy` 成 10 视角序列，fallback 路径也改为 token-major 直写 `ctx`。**验证**：768² 17 段 `max_rank=4`，批量 PRoPE `mid` 段的 `Transpose` 从 10–16 个降到 1 个（仅相机 4×4 小矩阵），PC 整链 x2/s2/s3 cos=1.0000000；真机 1 预热 + 2 计时 **29.425 s**（29.162 / 29.688），较 30.455 s 基线省 1.03 s；NPU 18.97→17.61 s、GPU job 13.19→13.09 s；输出无 NaN，cos 与基线逐项一致；`B005_RECON` 回归成功（30.04 s，1,474,560 高斯，PLY 365,692,412 B） | 98 / 137 / App `vk_flash_attn.cpp` / `napi_b005_bench.cpp`；日志 `bench_tokenmajor_20261227.log`、`bench_tokenmajor_recon_20261227.log` |


## 相机接入（拍一段 → B005 重建 → 查看页）

**以下为 2026-12-23 的 768² 高清档流程**（`runB005Recon` 默认 `res=768, gpuAttn=true`；传 `256, false` 可退回 NPU 整段链）。
手机一站式/采集页拍摄 → 「开始端侧GS重建」→ 19 段 NPU + Vulkan FA2 → `scenes/<id>/scene.ply` → 查看页。
当时实测（一站式采集 case）：1,474,560 个高斯，PLY 366 MB，重建 40 s；与 PC 上 FP32 模型对同一组输入的输出比
cos：xyz 0.9987、颜色 0.9997、尺度 0.9997、旋转 0.9997、opacity 0.998。

- 预处理：采集帧（504² 或 1008² raw）重采样到 768²，内参按比例缩放，位姿按 2Xplat `_normalize_poses_to_input_frame` 归一。
  注意 504² 的 `imgs_01.bin` 路径是双线性上采样到 768²（没有更多细节，但与模型训练尺度一致）。
- 查看页 FOV 由内参主点推算参考边长（`gs_renderer.cpp`），原写死 504/1008 两档，768 会被当成 504 算窄，已改为 `2·max(cx,cy)`。
- 拉回场景做 PC 对照：`hdc file recv .../scenes/<id>` + `.../work_tmp/<id>`，然后 `107_check_camera_recon.py --case <目录> --res 768`。
## 产物归档

`D:\dataset\测试数据\前馈重建训练结果\E8-1-A1-ABLATION_768_P8_GPP16_6k_20k\k9050_deploy_r256\`：
`omc_parts_prope/`（带 PRoPE 的 8 段 + 编译日志）、`bench_latest_prope8.log`（最终基准）、`omc_parts_rope/` +
`bench_latest_rope8_p0rm.log`（纯 RoPE 对照版）、`device_dump/`（各段真机输出）、`probe_out_pm*/`（PRoPE 探针输出）、
`b005_k9050_v10_r256.onnx`（529 MB 整图，超鉴权上限，仅作对照）。
