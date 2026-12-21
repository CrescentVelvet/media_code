# B005 → Kirin 9050 端侧部署（HarmonyOS / NNRt / .omc）

把自训 FineSplat 外观分支（B005，2Xplat 结构，239.6M 参数）部署到 **HUAWEI Mate 90 Pro Max（Kirin 9050）**
NPU 上运行，拿端到端耗时并与 PyTorch FP32 对拍。App 壳子复用 LoopGS-BA-ondevice-harmonyos 的
NNRt 执行器（逐段加载 → 执行 → CPU 中转 → 卸载），模型拆分、导出、编译在本目录 96～103 号脚本。

> 当前状态（2026-12-22）：**256² / 10 视角 / 8 段 RoPE-only 链路真机跑通**，5 个输出与 RoPE-only 参考
> cos ≥ 0.999；PRoPE（跨视角相机投影注意力）在 NPU 上算错，用 `B005_DISABLE_PROPE=1` 绕开，详见
> [EXPERIMENTS.md](EXPERIMENTS.md) 2026-12-22 条目。

## 流程

```
B005 ckpt ──98(WSL, 2Xplat)──▶ 8 段 ONNX(≤4 维) ──omg(CANN Kit)──▶ 8 段 .omc(各 ≤140 MiB)
                                                                        │
海思 case ──100(WSL)──▶ 测试向量 b005/*.f32 + RoPE-only 参考 ───────────────┤ bundle/manifest.tsv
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
| [99_probe_b005_npu.py](99_probe_b005_npu.py) | WSL | 从 98 切最小子图做算子探针（定位 NPU 坏核） |
| [100_build_b005_device_inputs.py](100_build_b005_device_inputs.py) | WSL | 真实场景 → `bundle/b005/` 测试向量 + 参考输出 |
| [101_compile_b005_omc.sh](101_compile_b005_omc.sh) | WSL | 98 导出 → omg 编译 8 段 → 拷进 bundle + 写 manifest.tsv |
| [102_localize_b005_device.py](102_localize_b005_device.py) | WSL | 用真机各段 dump 逐段定位算错的段 |
| [103_deploy_b005_hap.ps1](103_deploy_b005_hap.ps1) | Windows | 打 HAP → 装机 → 自动跑基准 → 取日志 / dump |

8 段划分（256²，10 视角）：p0 单视角 tokenizer+stage1（循环 10 次）→ p1 stage2 → p2/p3/p3b/p3c stage3 四层
→ p4 DPT 编码（单视角）→ p5 DPT 解码出高斯参数（单视角，循环 10 次）。raymap 在 C++ 侧 CPU 构建。

## 首次准备

1. **WSL（Ubuntu2404）**：conda env `finesplat`（torch 2.8 / onnx / onnxruntime，见 `00a_setup_env.sh`）；
   2Xplat 仓在 `/mnt/c/code/2Xplat`（`TWOXPLAT_REPO` 可覆盖）。
2. **CANN Kit**（含 omg 编译器）：WSL 内 `~/Ascend/cann-9.2.0`，环境脚本
   `LoopGS-BA-ondevice-harmonyos/tools/omc_toolchain/omg_env.sh`（机器相关，不入库；它设置 `OMG_BIN`，
   并把 `ascendc_config.json` 的 priority 设为 5）。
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
  --dump-dir "/mnt/d/dataset/测试数据/前馈重建训练结果/B005-ABLATION_768_P8_GPP16_6k_20k/k9050_deploy_r256/device_dump" \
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
| 10 | PRoPE 的 `tiled_projmat`（批量 4×4 小矩阵乘）真机结果错误，**未解决** | `B005_DISABLE_PROPE=1` 退化为纯 RoPE |

## 产物归档

`D:\dataset\测试数据\前馈重建训练结果\B005-ABLATION_768_P8_GPP16_6k_20k\k9050_deploy_r256\`：
`omc_parts_rope/`（最终 8 段 + 编译日志）、`bench_latest_rope8_p0rm.log`（最终基准）、`device_dump/`（各段真机输出）、
`b005_k9050_v10_r256.onnx`（529 MB 整图，超鉴权上限，仅作对照）。
