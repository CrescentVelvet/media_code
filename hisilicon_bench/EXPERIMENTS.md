# EXPERIMENTS.md — hisilicon_bench 实验归档（按日期倒序）

> ⚠️ **新会话先看 `BENCHMARK_PLAYBOOK.md`**（操作手册：三条铁律 + 接新算法检查清单）。
> 本文件按日期倒序，越早的记录越沉底 —— 但早期记录里的结论**往往仍然有效**，别只看最近的。
>
> **高频复踩清单（2026-12-10 补，都是"已记录过又被重犯"的）**
>
> | 坑 | 正解在哪 | 症状 |
> |---|---|---|
> | 自己重推海思相机变换 | `README.md` 相机那行 / 本文件 2026-12-01 节：`w2c=[D·Rᵀ·D \| −D·Rᵀ·t]`，**平移右边不乘 D** | 画面只有背景墙，主体消失 |
> | 非 224 分辨率直接跑推理 | `20_render_ablation_704.py:5` 头注释 | `stage2.py:296` CUDA device-side assert |
> | 以为 PPT 不能嵌视频 | 2026-12-10 节 / `depth_pro_2/build_video_results_ppt.py` | 白做一堆关键帧拼图 |
> | gsplat 报 `NoneType has no attribute CameraModelType` | `README.md` 环境段落：显式给 `CUDA_HOME` | JIT 编译失败被静默吞掉 |
> | 跨渲染分辨率比 PSNR | 2026-12-10 节：同 PLY 224²→23.98 / 704²→16.99 | 结论方向可能相反 |
> | **视频链路两个 env 都设成 `finesplat`** | `BENCHMARK_PLAYBOOK.md` §5.1/§5.2 | gsplat JIT 缺 `cuda_runtime_api.h`，报错却伪装成 `ImportError: cannot import name 'csrc'` |
> | **`import figkit.figlib.font` 在 WSL 里用** | `PLAYBOOK.md` §5.5：自带 `/mnt/c/Windows/Fonts` 候选链 | `OSError: cannot open resource` |
> | **slidep 用 `upsert-dsl`** | `PLAYBOOK.md` §4.2：6.x 已移除，改 `page append` | `Unknown command: upsert-dsl` |
> | **72 号 `--tgt-res` 忘改** | `PLAYBOOK.md` §2.7：默认 448，主榜要 704 | PSNR 分母不同，数字不可比 |
> | **72 号 `--scenes-glob` 少写一级 `*`** | `PLAYBOOK.md` §2.10：中文路径要跨两层 | 报「glob 没匹配到场景」，但 `ls` 同一 glob 能匹配 |
> | **把 b003 的相机借 fs448** | `PLAYBOOK.md` §1.1 / 44 号头注释：b003 在 2Xplat 归一化系 | 画面整体错位，只剩背景 |
> | **用 `re.match(r"(case\d+)_")` 扫 72 号产物** | 72 号 label 在前（`b003_case1_...`），要用 `re.search` | 扫出 0 例，静默不报错 |
> | **`.to(dev).eval()` 链式调用** | `PLAYBOOK.md` §2.12：分开写、eval 后重取 model | `model.parameters()` 报 NoneType，离真因很远 |
> | **DSL 里写上标字符** | `PLAYBOOK.md` §2.14b：微软雅黑缺 `⁰`，写 `2^10` | `Font Microsoft YaHei lacks characters: ⁰` |
> | **FLOPs 表留空/瞎填海思** | `PLAYBOOK.md` §2.14a：标「不可测」并写脚注 | 数字不可核实 |
> | **给 depth3x ckpt 配基线 yaml** | `PLAYBOOK.md` §2.15：CONFIG 传 depth3x yaml | 70 号硬门拦（这正是防护，别用 ABC_ALLOW_UNEXPECTED=1 绕过） |
> | **E5 cascade 推理忘设 `HISI_B200_ENTRY=cascade`** | `PLAYBOOK.md` §2.15a：70 号按它选注册器 | 用 KC 构造，602 个 `m1./m2./m3.` 键全 unexpected 被硬门拦 |
> | **cascade 层数直接读 yaml** | `PLAYBOOK.md` §2.15a：按 `reg_kind` 输出「2/4/8 ×3段」 | 写成「2/4/8」与 E3 无法区分（yaml 里 nlayer 是每段的） |
> | **六方视频整目录 `mv b003 b004`** | `PLAYBOOK.md` §2.15 / 52 号：渲到临时目录再搬 | b003 的复用帧被一起带走，b003 变空 |
> | **对比表按数值（FLOPs/PSNR）排序** | `PLAYBOOK.md` §4.6b：按演进时间顺序，与视频页 arm 顺序一致 | 演进链断了（B001 排在自己后代后面、海思垫底），跨页对照要重新找位置 |
> | **图内/DSL 文字用 Markdown 或 emoji** | `PLAYBOOK.md` §2.14b：星号不解析会原样显示；`⁰`/`⚠️` 微软雅黑缺字 | 页面出现 `**xxx**` 原文，或 slidep 报 `Font Microsoft YaHei lacks characters` |
> | **用「跑完 N 例总墙钟 ÷ N」当时延** | `PLAYBOOK.md` §2.14c：看 50 号的 `fwd_sec`（纯前向） | 43 号每例起独立进程，48 s 加载把 0.2 s 差异完全摊平 → B003 与 E5 看起来一样快 |

## 2026-12-31 前馈式测试物体+人像：B000 / B003 / B006 三方评测（本机，AI 执行）

数据为 `D:\dataset\测试数据\前馈式测试物体用例数据`（14 例）和
`D:\dataset\测试数据\前馈式测试人像用例数据`（38 例），共 52 例、520 视角；每例取
`stage1_views.json` 指定的 10 张图，cover-resize 后中心裁 704×704。口径为 input self：
704² 整图 RGB PSNR、无 mask、白底 alpha 合成。

**本批数据的两处导出异常（已用单例 PSNR 实证并修正）**

- `K704[3]` 在全部 520 视角中为 0；平方裁图应为 `cy=cx`（351.511）。
- 原始 `w2c` 与 `c2w` 不互逆（520 视角中 519 个不一致）；统一以 `c2w` 为准，写
  `w2c=inv(c2w)`。黄色恐龙单例 B006：原 `w2c` + `cy=cx` 为 21.815 dB；`inv(c2w)` +
  `cy=0` 只有 14.840 dB；旧 `w2c` + `cy=0` 为 17.185 dB。修正后图像与主体清晰对齐。
- 不能把 `dot(R[:,2], C/|C|)` 当硬校验：人像小弧段/长焦采集的平均相机位置不在物体中心，
  多例 `c2w` 的 +z 可以背离原点而仍正确指向主体（如 portrait case009 重建 30.882 dB）。

**三方统一推理与结果**（B000 portable Stage1 `dynamic/fp16_fast`，704 输入；B003 448 输入；
B006 768 输入并使用 151 独立补丁副本；B000 用 common-gsplat 白底，B003/B006 用 43/72 原生口径）：

| 数据 | 模型 | n | self PSNR@704 均值 | std | median | min | max |
|---|---|---:|---:|---:|---:|---:|---:|
| 物体 | B000 海思竞品 | 14 | **25.3525** | 2.8669 | 25.5445 | 21.2577 | 30.8466 |
| 物体 | B003 | 14 | 24.0199 | 2.6269 | 24.2015 | 19.7130 | 28.7010 |
| 物体 | B006 | 14 | 25.0991 | 2.9326 | 24.9640 | 20.4130 | 30.9240 |
| 人像 | B000 海思竞品 | 38 | **25.3380** | 2.1860 | 25.4820 | 20.7644 | 30.6611 |
| 人像 | B003 | 38 | 23.6377 | 2.0736 | 23.0690 | 19.8540 | 28.5910 |
| 人像 | B006 | 38 | 25.0091 | 2.2424 | 24.8430 | 20.7180 | 30.8820 |
| 合计 | B000 海思竞品 | 52 | **25.3419** | 2.3885 | 25.4820 | 20.7644 | 30.8466 |
| 合计 | B003 | 52 | 23.7406 | 2.2425 | 23.4270 | 19.7130 | 28.7010 |
| 合计 | B006 | 52 | 25.0333 | 2.4478 | 24.8430 | 20.4130 | 30.9240 |

- 配对比较：B006 相对 B003 **+1.2927 dB，52/52 胜**；B000 相对 B003 **+1.6013 dB，52/52 胜**；
  B000 相对 B006 **+0.3086 dB，42/52 胜**。B006 在物体集与 B000 只差 0.25 dB，在人像集差 0.33 dB。
- 三模型每例高斯数固定复查通过：B000 1,240,064；B003 2,007,040；B006 1,474,560。
- B000 本轮没有真机导出的 PLY，使用同事交付的可移植 Stage1 推理；其 README 明示
  `native_parity=false / quality_accepted=false`，绝对值不能等同于真机 NPU 产物，但三模型使用同 10 视角/同相机/同 704 评分口径。

产物：

- 汇总：`D:\dataset\实验结果\前馈式测试用例-B000-B003-B006-三方评测\summary\`
  （`summary_all.csv/json`、`summary_by_model_split.csv/json`、`README.md`）。
- 按 D 盘既有命名建立的独立重建目录（PLY 为同盘硬链接，各 52 份）：
  `D:\dataset\实验结果\B000-海思竞品-前馈式测试-重建ply\`、
  `D:\dataset\实验结果\E3-ABLATION_448_P8_GPP64-80K-前馈式测试-重建ply\`、
  `D:\dataset\实验结果\TwinSplat-B006-ABLATION_768_P8_GPP16-28K-前馈式测试-重建ply\`。
- 复现脚本：`hisilicon_bench/83_eval_feedforward_threeway.sh`（串联 83_prepare / 83_batch_b000 /
  83_run_2xplat / 83_summarize / 83_archive；B003/B006 继续复用 43/72 与 151）。

### 2026-12-31 追加：1080×1080 渲染口径的 PSNR（88 号）

用户要求同批 PLY 不重渲视频，只在 1080² 下重算 10 视角 PSNR，与 704 并排。脚本 `88_eval_1080_psnr.py`
（`--res 1080`，先以 `--res 704` 在 case001 复核：29.1282 / 27.4286 / 28.7119，与原 704 逐位一致）。
口径同 704：原始 SH、普通 opacity logit、白底 alpha 合成、整图 PSNR；内参 K × 1080/704；GT 从源图重新裁 1080²
（不是 704 上采样）。结果 `PSNR_PER_CASE_704_1080.csv` / `PSNR_SUMMARY_704_1080.csv`。

| 集合 | B000 704→1080 | B003 704→1080 | B006 704→1080 |
|---|---|---|---|
| 物体 14 | 25.3525 → **25.0388**（−0.31） | 24.0199 → **23.6443**（−0.38） | 25.0991 → **24.7180**（−0.38） |
| 人像 38 | 25.3380 → **24.6624**（−0.68） | 23.6377 → **23.0460**（−0.59） | 25.0091 → **24.2915**（−0.72） |
| 全部 52 | 25.3419 → **24.7638**（−0.58） | 23.7406 → **23.2071**（−0.53） | 25.0333 → **24.4063**（−0.63） |

排序不变（B000 > B006 > B003）；1080 下 B006−B000 = −0.36 dB（704 时 −0.31），B006−B003 = +1.20 dB（704 时 +1.29）。

## 2026-12-29 E6-5-2 §4.5 海思 34 例补测：A1 / B4 8K / E6-5-2 8K D / E8

本机 WSL 3090，`hisilicon_bench/81_batch_e6_5_2_hisilicon.sh` → `finesplat/152_e6_5_2_hisilicon.py`；输出 `D:\output\results\hisilicon_bench\e6_5_2_hisi_34_v2\`（68 任务 440.4 s，峰值 7.56 / 8.73 GiB）。D 用 141 `ColorBranch` 增量加载 8K EMA（`e6_5_2_8k_c.pt`，sha256 `3e390d7c…`）；B4 用 8K 完整权重（`d66f5230…`，不用 12K）；A1 60K 本地 wrapper `0b06d52c…`（与服务器 `258a7f87…` 文件哈希不同，ema state 同哈希 `e2c70f28…`）、E8 50K `41b77f73…`。B4 非颜色参数与 A1 逐位一致；D 相对 A1 的 geometry / hook / alpha / ED 全 **0**，G 与同进程原始 A1 68/68 逐位。

### self704（10 输入 768 → 704 全图，逐帧 PSNR 均值；括号为 self_mse 整组 MSE→PSNR）

| 模型 | self704 |
|---|---:|
| A1 60K | 23.5679 (23.2674) |
| B4 8K | 23.5804 (23.2761) |
| E6-5-2 8K D | 23.5913 (23.2852) |
| E8 50K | 24.8562 (24.5384) |

| 对比 | self704 差（2000 次 bootstrap，seed 777） | 胜场 |
|---|---:|---:|
| D − B4_8K | +0.0109 [+0.0081, +0.0148] | 34/34 |
| D − A1 | +0.0234 [+0.0154, +0.0338] | 32/34 |
| D − E8_50K | −1.2648 [−1.4509, −1.0921] | 0/34 |
| B4_8K − A1 | +0.0125 [+0.0068, +0.0191] | 32/34 |
| E8_50K − B4_8K | +1.2758 [+1.1027, +1.4605] | 34/34 |

### heldout82（8 输入 / 2 留出，768）

| 模型 | heldout | heldout_viewavg | self | self_viewavg |
|---|---:|---:|---:|---:|
| A1 60K | 18.7322 | 19.0630 | 23.5220 | 23.8363 |
| B4 8K | 18.7349 | 19.0666 | 23.5359 | 23.8533 |
| E6-5-2 8K D | 18.7348 | 19.0677 | 23.5466 | 23.8648 |
| E8 50K | 19.0759 | 19.4740 | 24.9340 | 25.2606 |

D − B4_8K：heldout **−0.0001 [−0.0020, +0.0020] 13/34**、heldout_viewavg +0.0010 [−0.0012, +0.0034] 15/34、self +0.0107 [+0.0083, +0.0132] 32/34、self_viewavg +0.0115 [+0.0093, +0.0137] 33/34；D − E8_50K heldout −0.3411 [−0.5673, −0.1327] 11/34。

- 与 H100 36 场景（DL3DV + Hypersim）分开报，不混合。E6-5-2 未达 0.10 dB 门槛，不替换 E8。
- ⚠️ v1（`e6_5_2_hisi_34_v1`）因 `140.LOWER_BETTER` 曾误把 `self_mse` 当 lower-better 使该列胜场倒置，已撤回（`b1d0bc6e`）并重跑 v2；v1 保留但作废。另修 `152` 初版漏定义 `log` 与 self alpha 错拿 heldout `al_a1` 比对。

## 2026-12-30 TwinSplat B006 28K 归档权重海思 v2 评测（本机，AI 执行）

归档 `D:\dataset\模型结果\正式版本归档\twinsplatB006_768b_p8g16_28k.pt`（`ema` 178 键，与 E8-1-A1 的 2Xplat EMA 删 `loss_computer.*` + `_image_offset_version` 后**逐键同名同形**）+ `98a60ca2…patch`（TwinSplat gitcode B006 分支）。
代码对照（以本机下载的 `D:\dataset\模型结果\正式版本归档\TwinSplat-B006` 为准）：`src/model/stage1.py` 的 `_stage1/_stage2/_stage3/_compute_offset_rays` 与 `C:\code\2Xplat\src\model\model.py::AppearanceExpert` 逐句一致（AST 对比，差异仅 docstring 与 HR 分支）；`transformer.py / dpt_head.py / prope_custom.py / sh_eval.py` 完全相同；`gaussians.py` 仅多 background/alpha 可选参数；`B005_768b_p8g16_eval.yaml` 与 `exp768_p8_gpp16_e6_2_depth.yaml` 的 gaussians 段一致（scale_bias −6.9 / scale_max −1.2 / max_dist 500 / sh1 / opacity0）。B006 主干权重与 B005 的 cos ≥ 0.995 → B005 暖启 + 28K 微调。

**关键修正（同事 2026-12-30 确认）**：patch 文本写的是 `rotation = rotation.new_tensor([1.0, 0.0, 0.0, 0.0])`（按 `=` 是常数替换，且形状 (4,) 进 gsplat 会 `AssertionError`），
**实际训练代码是 `rotation += rotation.new_tensor([1.0, 0.0, 0.0, 0.0])`**（在预测四元数上加 (1,0,0,0)，wxyz，gsplat 内部归一化）。
按 `+=` 评测 case1 = 29.336 dB（按 `=` 只有 23.42；未打补丁 14.31）。`+=` 下复扫 scale_bias：−6.9 29.336 ／ −6.7 28.266 ／ −6.5 25.365 ／ −7.1 28.524 ／ −7.3 26.127 → **−6.9 最优，配置无需改**。

评测实现（不改 2Xplat）：`finesplat/151_prepare_twinsplat_b006_repo.py` 复制独立副本 `_twinsplat_b006/repo_2x`，只在副本 `src/model/model.py` 打三处补丁（B006 forward：`rotation += [1,0,0,0]`、`opacity = opacity / 0.28209479177387814`、`feature = torch.tanh(feature) * 2`；`_expand_gaussian_head` 形状匹配 early-return；`load_state_dict` 缺 `_image_offset_version` 时补回 marker，避免 70 号 missing=1 触发 72 号 `len(int)` 旧 bug）。
`hisilicon_bench/82_eval_twinsplat_b006.sh`：43/72 34 例重建 → 91 一致性(8+2) → 71 分布。原 `C:/code/2Xplat/src/model/model.py` sha256 未变。

| 项 | 数值 |
|---|---|
| self PSNR@704（34 例） | **24.6309**（min 17.13 ／ max 29.67） |
| 91 一致性（8 输入 / 2 目标） | AbsRel 0.5503 ／ p90 1.8678 ／ dist cv 1.0225 ／ 目标视角 PSNR 18.86 |
| 71 分布（前 6 场景） | depth_z 中位 4.294（p10 1.420 ／ p90 11.795）；scale 中位 0.0066（p90 0.0518） |
| 相对 E8-1-A1 50K（= B005） | **−0.225 dB**（6/34 胜；min −1.16 ／ max +0.20） |
| 相对 A1 60K | +1.063（34/34 胜） |
| 相对 B4 8K | +1.050（34/34 胜） |
| 相对 A5 60K | +3.428（34/34 胜） |
| 其它参照 | A1 60K 23.5679 ／ B4 8K 23.5804 ／ A5 60K 21.2024 ／ B3 10K 18.8421 ／ A2 60K 16.5555 |

解读：B006 28K 在海思 v2 self PSNR 上与 B005 50K 基本同水平（略低 0.23 dB），显著高于 A1 60K / B4 8K / A5 60K；**未测到比 B005 更好**。
91 一致性 AbsRel 0.5503 略差于 B005（0.5261）与 A1（0.4534）；dist cv 1.0225 与 B005 1.0296 相近；71 分布正常（无膨胀/坍缩）。
若同事所指「更好」是别的指标（DL3DV / VerticalCircle / 端侧指标）或指「28K 少步数达到 B005 50K 水平」，需另测；本表只反映海思 v2 34 例 self PSNR 与 91/71。

产物：`D:\output\results\hisilicon_bench\twinsplat_b006_28k\` → 归档 `D:\dataset\实验结果\TwinSplat-B006-ABLATION_768_P8_GPP16-28K-重建ply\`；`gate1_v2/cons91_f.json`、`gate1_v2/diag_B006_28000.json`；已登记 75 / EVAL_SUMMARY。

## 2026-12-29 E6-2 分支在海思 v2 的重建 + 闸门评测（本机，AI 执行）

权重来自 `D:\dataset\模型结果\`（77 号导出的 EMA-only pt）。口径与 E8-1-A1 完全相同：
43 号 → 72 号，`cameras_mvp.json`，输入 768 → 渲染 704，10 输入视角自一致；70 号硬门 missing=0。
E6-2 家族用 `exp768_p8_gpp16_e6_2_depth.yaml`（bias −6.9 / −2.0），E8-1-A2 用训练 yaml
`exp768_p8_gpp16_2xplat.yaml`（设计值 −5.5137 / +4.0，见 E8 文档 §1.1）。

### 重建（34 例 self PSNR@704，72 号原生口径）

| ckpt | yaml | 均值 | min | max | 产物 |
|---|---|---|---|---|---|
| E8-1-A1 50K（起点） | 2xplat | 24.8561 | 17.81 | 29.88 | `e8a1_50k_v2/` |
| E8-1-A2 40K | 2xplat | 24.6178 | 17.67 | 29.38 | `e8_1_a2_40k/` → 实验结果 `E8-1-A2-…-40K-重建ply` |
| E6-2-A1 60K | e6_2_depth | 23.5679 | 15.67 | 27.96 | `e6_2_a1_60k/` |
| E6-2-A2 60K | e6_2_depth | 16.5555 | 11.25 | 18.77 | `e6_2_a2_60k/`（depth-only，RGB 未训） |
| E6-2-B1 4K | e6_2_depth | 22.7143 | 15.87 | 28.00 | `e6_2_b1_4k/` → 实验结果 `E6-2-B1-…-4K-重建ply` |
| E6-2-B2 60K | e6_2_depth | 14.5011 | 10.93 | 21.16 | `e6_2_b2_60k/` |
| E6-2-B3 10K（选档） | e6_2_depth | 18.8421 | 11.17 | 23.93 | `e6_2_b3_10k/` → 实验结果 `E6-2-B3-…-10K-重建ply` |
| E6-2-B3 12K | e6_2_depth | 18.8448 | 11.18 | 23.93 | `e6_2_b3_12k/` |
| E6-2-B4 8K（选档） | e6_2_depth | 23.5804 | 15.69 | 27.99 | `e6_2_b4_8k/` → 实验结果 `E6-2-B4-…-8K-重建ply` |
| E6-2-B4 12K | e6_2_depth | 23.5812 | 15.68 | 27.99 | `e6_2_b4_12k/` |
| E6-2-A5 20K | e6_2_depth | 20.9587 | 12.81 | 25.32 | `e6_2_a5_20k/` → 实验结果 `E6-2-A5-…-20K-重建ply` |
| E6-2-A5 30K | e6_2_depth | 21.1227 | 12.90 | 25.48 | `e6_2_a5_30k/` → 实验结果 `E6-2-A5-…-30K-重建ply` |
| E6-2-A5 40K | e6_2_depth | 21.1641 | 12.76 | 25.62 | `e6_2_a5_40k/` → 实验结果 `E6-2-A5-…-40K-重建ply` |
| E6-2-A5 60K | e6_2_depth | 21.2024 | 12.78 | 25.69 | `e6_2_a5_60k/` → 实验结果 `E6-2-A5-…-60K-重建ply` |

A5 20K / 30K 于 2026-12-29 补跑（同口径 43 → 72，`exp768_p8_gpp16_e6_2_depth.yaml`；A5 从 A2 60K 暖启，六源联合精修 + 双向 Chamfer，全参数可训）：20K → 30K → 40K → 60K 为 20.96 → 21.12 → 21.16 → 21.20 dB（30K→40K +0.04、27/34 胜；40K→60K +0.04、25/34 胜，已基本走平）；较起点 A2 60K（16.56）高 4.65 dB（34/34 胜）；仍低于 A1 60K（23.57，−2.37，0/34 胜）与 E8-1-A1 50K（24.86，−3.65）。self PSNR 只说明「颜色恢复到什么程度」，不作跨臂优劣判据（A5 数据配比、步数、损失都与 A 段 / B 段不同）。

### 闸门评测（本机用海思 v2；90 号需 Hypersim GT 深度，本机跑不了）

- **91 号跨视角一致性**：v2 每 case 10 帧，默认 10+10 需 ≥12 帧会全跳过，改 **8 输入 / 2 目标**。
  一致性 AbsRel（34 例均值）：起点 0.5261 / A1 20·40·60K 0.4505·0.4499·0.4534 /
  A2 20·40·60K 0.4138·0.3868·0.3904 / B2 60K 0.4436 / B3 12K 0.3904。
  **A5 20·30·40·60K 0.4301·0.4313·0.4323·0.4293**（dist cv 0.725~0.731，目标视角 PSNR 18.10~18.13；B4 12K 0.4534 与 A1 相同）。
  A2 60K vs 起点配对差 −0.136（31/34 例更好）；A1 60K vs A2 60K +0.063（仅 6/34 例 A1 更好）；
  B2 60K vs A2 60K +0.053（19/34）；B3 12K 与 A2 60K 几何逐位相同（差 0）。
- **71 号分布**（前 6 场景）：depth_z 中位 起点谱系/A1 ≈ 4.51、A2 ≈ 4.45、**B2 60K = 40.12**；
  scale 中位 A1 0.0069 / A2 0.0051 / **B2 0.1546**。→ B 段 V1（xyz detach）**没有**阻止几何回到大尺度分布。
  **A5 20·30·40·60K**：depth_z 中位 4.544~4.578、scale 中位 0.0061（p90 0.045~0.047），介于 A2 与 A1 之间，无 B2 式膨胀。
- 汇总脚本 `74_e6_2_gate_v2_report.py`；数据 `gate1_v2/cons91_{a..e}.json`（e = A5 四档）、`diag_*.json`（含 `diag_A5_*.json`）。
- v2 → DL3DV 清单格式镜像：`v2_as_dl3dv/<case>/opencv_cameras.json`（= cameras_mvp.json）+ images 硬链接。

⚠️ A1 与 B 段数据配比不同、步数也不同，self PSNR 只作「没坏 / 颜色恢复到什么程度」的参考，不作跨臂优劣判据。
## 2026-12-24 E6-2-A2 20K（depth-only 对照臂）海思 34 例：只看点云

权重 `D:\dataset\测试数据\前馈重建训练结果\E6-2-A2-ABLATION_768_P8_GPP16\ckpt_0000000000020000.pt`
（77 号导出的 EMA-only pt，sha256 与 `.sha256` 一致；768²/p8/gpp16，起点谱系 bias −6.9 / −2.0；
训练只开 depth loss，RGB 头未训）。链路与 E8-1-A1 完全相同（43 号 → 72 号，`cameras_mvp.json`，
输入 768 → 渲染 704，10 输入视角自一致），CONFIG 用训练同款 `exp768_p8_gpp16_e6_2_depth.yaml`。
70 号硬门 missing=0 / unexpected=66（全是 `loss_computer`，白名单内）。

```bash
CKPT=<pt> CONFIG=$MC/finesplat/configs/stage1/exp768_p8_gpp16_e6_2_depth.yaml \
IN_RES=768 OUT_ROOT=/mnt/d/output/results/hisilicon_bench/e6_2_a2_20k \
LABEL=e6_2_a2_20k bash 43_batch_b003.sh
# 点云三视角对照（上 = 起点谱系 E8-1-A1 26K，下 = A2 20K）
B003_ROOT=.../e8_768_26k B003_ARM=e8_768_26k B003_LABEL="E8-1-A1 26K (RGB only, no depth loss)" \
E6_ROOT=.../e6_2_a2_20k E6_ARM=e6_2_a2_20k E6_LABEL="E6-2-A2 20K (depth-only)" \
CONFIG=<同上 yaml> OUT_DIR=.../vis_cloud3_hisi_e6_2_a2_20k python 73d_vis_cloud3_hisi.py
```

| 项 | E8-1-A1 26K（起点谱系，RGB 训练、无深度 loss） | **E6-2-A2 20K（depth-only）** |
|---|---|---|
| 自一致 PSNR@704（34 例均值） | 24.665 | **17.514**（11.56–20.19；RGB 未训，仅作「没坏」参考） |
| 高斯数 / 例 | 1,474,560 | 1,474,560 |
| 高斯 opacity 均值 / ≥0.1 占比 | 0.093 / 25.3% | 0.075 / 23.2% |
| 可见高斯到中位点 r90（均值，场景单位） | 33.9 | 22.6（更紧凑；起点臂的 r90 含大量远端 floater） |
| 点云中位点相对起点臂的位移（均值） | — | 2.12（case2 1.3 / case6 10.6 / case26 1.3 / case33 1.0，其余多 <0.7） |
| 视角 0 到可见高斯的中位距离，A2 ÷ 起点 | 1 | 中位 **0.92**，但跨度 0.20（case1）～5.4（case31）；<0.7 的 6 例、>1.1 的 4 例 |

判读（无深度 GT，只能看结构）：depth-only 让点云整体更紧凑（远端 floater 少），但**预测距离的尺度在案例间
不稳定**——case1 / 17 / 33 / 12 / 22 / 14 的中位距离只有起点臂的 0.2～0.67 倍，case31 / 32 为 5.4 / 1.7 倍，
这与 PSNR 掉幅（case1 29.3→17.5、case31 18.7→11.6）一致。海思 10 帧无 GT 深度，**不能据此判哪一臂的几何更对**；
几何对错以 Hypersim / DL3DV 深度评测（23 / 90 / 91 号）为准，这里只回答「点云长什么样、在哪」。
起点臂用的是 E8-1-A1 26K（本机没有 50K 的 34 例 PLY，仅 2 个临时场景），谱系相同但步数不同。

产物：`e6_2_a2_20k/caseN/e6_2_a2_20k_caseN_nopose_rec.ply`（点云）、`..._2x2.png`（GT/self/official 拼图）、
`metrics_e6_2_a2_20k.json`；汇总 `e6_2_a2_20k/summary_e6_2_a2_20k.json`、逐例 `pointcloud_stats.csv`；
三视角对照图 `vis_cloud3_hisi_e6_2_a2_20k/caseN_cloud3.png`（73d 号新增 `B003_ARM / B003_LABEL / E6_LABEL`）。
耗时：43 号约 15 s/例（34 例 8.5 分钟）；未跑 44 号重渲与轨迹视频。

## 2026-12-21 五方对比 E8 版（E8 768²/p8/gpp16 的 6K 与 6K+4K 两个 ckpt）

用户诉求：评测两个新权重，复制 `D:\ppt\20261217-海思vsFineSplat六方对比E7.pptx`，
删掉 FineSplat 原版 224、896 增训 B002、E7 三臂，加入这两个，做五方 PPT。

- `B005-ABLATION_768_P8_GPP16_E8-1-A1_6k\ckpt_0000000000006000.pt`（step 6000）
- `B005-ABLATION_768_P8_GPP16_E8-1-A1_6k_4k\stage1_768b_p8g16_step_0004000_6k_4k.pt`（step 4000，从 6k 续训 → 累计 10K）

实验设计见 `finesplat/E8_1_768_P8_GPP16.md`（E8：E3 C80K 权重在 DL3DV-2K 上按
768²/p8/gpp16 续训；gpp 64→16 走官方均值池化转换；每视角高斯 147,456 = (768/8)²×16）。

### 权重身份与两处「文档设计值 ≠ 实际起训值」（必须记录）

- 两个都是 4.4 GB 完整训练 ckpt（顶层 `ema/raw/step/epoch/optimizer`），高斯头 **368 行**
  （gpp16），tokenizer (256, 768)，结构 = 2Xplat KC 2/4/8 层，**不需要 `HISI_B200_ENTRY`**。
- 70 号硬门首轮被拦：`unexpected=16`，全是 `attention2/attention3.coeffs_*`（PRoPE 预计算
  系数）。`prope_custom.py:369-376` 把它们注册为 `persistent=False` 并注明「按 patch 网格
  现算、不得从 ckpt 加载」，黄区训练侧却写进了 ckpt。已在 70 号加**精确键名**白名单
  （正则 `^(m\d+\.)?attention[23]\.coeffs_(x|y)(_single)?_[01]$`），不是全局放行。
- 🔴 **评测 yaml 不能用训练设计值。** 用 `exp768_p8_gpp16_2xplat.yaml`（scale_bias -5.5137 /
  opacity_bias +4.0）评 case1 只有 **12.44 dB**（构图对但极糊）。四组合探针：

  | scale_bias | opacity_bias | case1 self PSNR@704 |
  |---|---|---|
  | -5.5137 | -2.0 | 12.44 |
  | -5.5137 | +4.0 | 11.75 |
  | -6.9 | +4.0 | 22.45 |
  | **-6.9** | **-2.0** | **28.66** |

  → 这批 ckpt 实际按 **E3 的 scale_bias -6.9** 和 **opacity_bias -2.0**（文档 §12 记录的偏离）
  起训。评测专用 yaml：`finesplat/configs/stage1/exp768_p8_gpp16_b005_eval.yaml`
  （其余键与训练 yaml 逐字相同）。6K+4K 用同一 yaml 在 case1 得 28.88，口径一致。

### 链路（新脚本 67–70，从 E7 版 62–65 改写）

| 步骤 | 命令 / 脚本 | 产物 |
|---|---|---|
| 推理 34 例 ×2 | `CKPT=<pt> CONFIG=<b005_eval.yaml> IN_RES=768 OUT_ROOT=.../e8_768_{6k,6k_4k} LABEL=e8_768_{6k,6k_4k} bash 43_batch_b003.sh` | `e8_768_6k/`、`e8_768_6k_4k/`（每例 1,474,560 高斯） |
| 渲 704 | `B003_ROOT=<dir> ARM=<label> CONFIG=<b005_eval.yaml> SAVE_RENDER=1 python 44_render_b003_704.py` | `summary_e8_768_{6k,6k_4k}_704.json` |
| 统计 / 出图 | `67_fiveway_e8_stats.py` / `68_make_fiveway_e8_figures.py` | `fiveway_e8.csv`、`fiveway_e8_stats.json`、`figures_fiveway_e8/` |
| 视频 | `69_batch_fiveway_e8_videos.sh`（hisi/fs448/b003 复用 fiveway_video，E8 两臂新渲） | `fiveway_e8_video/<case>/<arm>/` |
| PPT | `70_patch_e7_to_e8_ppt.py --no-videos`（复制 E7 pptx，六列→五列，python-pptx） | `D:\ppt\20261221-海思vsFineSplat五方对比E8.pptx`（40 页完整版：6 静态页 + 34 个五列视频页，796 MB；`--no-videos` 可出 6 页静态版） |

### 结果（34 例 · 704² · 输入 10 视角自一致）

| arm | 输入 | 均值 dB | alpha 均值 |
|---|---|---|---|
| 海思竞品 | 704 | 24.5923 | — |
| **E8 10K（6K+4K）** | **768** | **24.5418** | 0.9990 |
| **E8 6K** | **768** | **24.4402** | 0.9988 |
| 448 增训 B001 | 448 | 23.7765 | — |
| B003（E3 80K） | 448 | 23.5427 | — |

- E8 10K vs 海思：**−0.05 dB，CI [−0.22, +0.12] 跨零，14/34 胜 → 统计上持平**。
- E8 10K vs E8 6K：**+0.10 dB**，CI [+0.05, +0.16]，28/34 胜 → 显著（同配方多训 4K）。
- E8 10K vs B003：**+1.00 dB**，CI [+0.72, +1.28]，32/34 胜；E8 6K vs B003：+0.90。
- E8 10K vs 448 增训：+0.77 dB（33/34 胜）。

⚠️ **归因 caveat（汇报必带）**：E8 = E3 C80K 权重 + 768 数据 + 再训，与 B003 **非同步数**，
+1.0 dB 不能单独归因于「分辨率」（文档 §7.3）；E8 两臂之间（6K vs 10K）才是同步数对照。
另外 E8 输入 768²、渲染 704² 是下采样渲染，B003 的 448→704 是上采样渲染，像素统计不完全对称。
E8 的起训口径（scale_bias -6.9 / opacity_bias -2.0）与设计文档不同，已在 PPT 口径页注明。

### PPT 改造要点（70 号）

- 六列 → 五列：删 fs224 / b002 / E7 三列的文本框、视频形状及 `p:timing` 对应 `p:video` 节点；
  hisi / fs448 / b003 三列按五列坐标（W=179.2，XS=[14, 201.2, 388.4, 575.6, 762.8]）重排放大；
  E8 两列的文本框深拷贝 B003 列（换 shape id / 文字 / 颜色），视频用 `add_movie` 新挂。
- 规格表删 224 / 896 两行，E7 行改为 E8 行（两个 ckpt 同结构合一行）；FLOPs 由 50 号新增的
  `p8g16_768` 配置实测。
- 50 号新增 `p8g16_768` 配置实测：239.57 M / 16,997.2 GFLOPs / 0.988 s / 4.10 GiB（token 9,216，
  高斯 1,474,560；相对 B001 69.4%）。⚠️ 该轮重跑时 GPU 被其它进程占用（nvidia-smi 24% / 2 GB），
  896 配置时延异常到 119.7 s，所以 json 里旧 7 组的时延/显存沿用 2026-12-17 实测值，
  每行带 `timing_source` 字段。
- 🔴 规格表删行要按行首文字匹配，不能按索引（首版按索引删错了，把 B001 行删掉了）。
- 🔴 两个会让 PowerPoint **拒绝打开整份文件**的坑（python-pptx 都能正常读写，只有 PowerPoint 报错）：
  ① `add_movie` 自己分配 shape id，深拷贝文本框若沿用旧的最大 id 计数器会撞 id（实测 id=895 重复）→
  每列深拷贝前重新取 spTree 最大 id；② 删多余 `a:t` 时只删节点会留下 `<a:r><a:rPr/></a:r>`（run 没有
  文本，非法）→ 要连 `a:r` 一起删。定位方法：按步骤逐步保存 + PowerPoint COM 逐个打开二分。

### 2026-12-21（续）第六臂换成 E8 26K（6K 再续 20K）

用户拿到 `B005-ABLATION_768_P8_GPP16_E8-1-A1_6k_20k\stage1_768b_p8g16_step_0020000_6k_20.pt`
（step 20000，从 6k 续训 → 累计 26K），要求把 PPT 里的 6K+4K 臂换成它。67–70 号已把该臂
改名为 `e8_768_26k`（视频脚本 `NEW_ARMS=e8_768_26k` 只渲新臂，6K 帧复用）。

| arm | 均值 dB | 备注 |
|---|---|---|
| **E8 26K（6K+20K）** | **24.6653** | alpha 0.9991；输入 768² |
| 海思竞品 | 24.5923 | |
| E8 6K | 24.4402 | |

- E8 26K vs 海思：**+0.07 dB，CI [−0.15, +0.29] 跨零，22/34 胜 → 统计上持平**。
- E8 26K vs E8 6K：+0.23 dB，CI [+0.13, +0.32]，32/34 胜 → 显著（同配方多训 20K）。
- E8 26K vs B003：+1.12 dB（32/34 胜）；vs 448 增训：+0.89 dB（33/34 胜）。
- 耗时：43 号批量推理每例约 **22 s**（含进程启动 + 1.5 GB 级权重加载，34 例 12 分钟；
  由产物时间戳算），6K 组为 22.7 s；纯前向时延按 50 号 768 配置为 0.988 s（结构相同）。
  44 号渲 704 约 1 分钟/例；26 号轨迹视频约 70 s/例。
- 旧臂 `e8_768_6k_4k` 的产物（PLY / 渲染 / 视频）仍留在磁盘，PPT 与 csv 不再引用。

### 2026-12-21（续二）新位姿：E8 26K 用同事重估的位姿再评一次（五方 = 海思 / 448 / B003 / E8 26K 旧位姿 / E8 26K 新位姿）

同事指出 v2 评测集的位姿不准，重跑了一份：`D:\dataset\测试数据\前馈重建训练结果\scenes\<case>\*_stage1_cameras.json`。
峰哥决定：**只有 E8 26K 用新位姿重推理**，其余臂复用旧数据与视频，PPT 里并列「旧位姿 / 新位姿」两臂。

#### 新旧位姿差多少（34 例 × 10 视角逐一对拍）

- 格式完全相同（同 10 视角、同内参、同 recenterOffset），`mvp/10_convert_hisilicon_cameras.py`
  对旧位姿能逐位复现现有 `cameras_mvp.json`，所以链路不变。
- **只有 6/34 例有实质变化**：case3（7 视角，1.8°）、case12（10 视角，4.8°）、case14（5 视角，0.6°）、
  case15（1 视角）、case24（6 视角，1.8°）、case31（8 视角，2.1°，平移相对差 100%）；其余 28 例
  旋转差 <0.4°、平移差 <1%。case12 / case31 正是 PLAYBOOK 里记录的问题 case。
- 🔴 **海思 PLY 不能换新位姿**：它是用旧位姿重建的，换新位姿直接渲会掉——case12 23.2→13.7、
  case31 20.2→15.0、case1 29.5→28.1（`_probe_accpose_out/`）。所以海思臂继续用 v2 位姿是**正确**的，
  不是偷懒。

#### 做法

- `71_build_accpose_dataset.sh`：整目录硬链接复制成 `海思端侧重建拍摄数据v3_accpose`（不占空间），
  只替换 34 个 `*_stage1_cameras.json` 并重新生成 `cameras_mvp.json`。v2 原样保留。
- E8 26K 新位姿臂：`DATA_ROOT=<v3_accpose> CKPT=<6k_20k pt> ... OUT_ROOT=.../e8_768_26k_accpose
  LABEL=e8_768_26k_accpose IN_RES=768 bash 43_batch_b003.sh`；44 / 26 号同样传 `DATA_ROOT=<v3>`。
- 67/68/69/70 号的第六臂改为 `e8_768_26k_accpose`（旧位姿臂保留为第五臂）；视频只渲新臂
  （`NEW_ARMS=e8_768_26k_accpose`），其余复用。

#### 结果（34 例 · 704² · 输入 10 视角自一致）

| arm | 均值 dB | 备注 |
|---|---|---|
| **E8 26K 新位姿** | **24.9120** | 位姿 v3_accpose；alpha 0.9991 |
| E8 26K 旧位姿 | 24.6653 | 位姿 v2 |
| 海思竞品 | 24.5923 | 旧位姿（PLY 自洽口径） |
| 448 增训 B001 | 23.7765 | |
| B003 | 23.5427 | |

- 新位姿 vs 旧位姿：**+0.25 dB**，t-CI [+0.02, +0.48]，boot-CI [+0.06, +0.49]，**13/34 胜**——
  增益集中在 6 个被修正的 case（如 case12 23.34→24.88），其余 28 例在噪声内略降，所以胜负数不过半
  而均值差显著。引用时两句都要说。
- E8 26K 新位姿 vs 海思：**+0.32 dB**，CI [+0.05, +0.59]，25/34 胜 → 显著高于竞品（旧位姿时 +0.07，CI 跨零）。
- E8 26K 新位姿 vs B003：+1.37 dB（34/34 胜）；vs 448 增训：+1.14 dB（34/34 胜）。
- 耗时：新位姿臂推理约 22 s/例、渲 704 约 1 min/例、轨迹视频约 70 s/例；建 v3 副本（硬链接）约 3 分钟。

⚠️ 口径提醒：新位姿臂是「模型拿更准的位姿做自一致重建」，与其它臂（位姿 = 旧值）不是同一位姿输入，
两臂并列只回答「位姿修正对 E8 的增益」，不能反过来推断其它臂换新位姿也会涨（它们没有用新位姿重跑）。

### 2026-12-23 E8 40K（按设计值独立起训）替换 26K，五方 = 海思 / 448 / B003 / E8 40K 旧位姿 / E8 40K 新位姿

- 权重：`B005-ABLATION_768_P8_GPP16_E8-1-A2_40k\ckpt_0000000000040000_ema.pt`（1.5 GB，`{ema, fwdbwd_pass_step}`，
  229 键）。**与 26K 不是同一次训练**：40K 按文档设计值 scale_bias **-5.5137** / opacity_bias **+4.0**
  从 E3 C80K 起训；26K 谱系是 -6.9 / -2.0。
- 🔴 评测 yaml 必须用**训练 yaml** `exp768_p8_gpp16_2xplat.yaml`。用 26K 谱系的 `b005_eval.yaml` 评 40K
  的 case1 只有 7.17 dB（输出垃圾）；四组合探针：-5.5137/+4.0 → **29.38**，-5.5137/-2.0 → 14.4，
  -6.9/+4.0 → 10.8，-6.9/-2.0 → 7.2。
- 结果（34 例 · 704² · 自一致）：E8 40K 旧位姿 **24.6178**（alpha 0.9823）；新位姿见下方回填。
  26K 旧位姿为 24.6653 → 40K 与 26K 均值持平，但两者训练谱系不同，不是同步数对照。
- PPT：`D:\ppt\20261223-海思vsFineSplat五方对比E8-40K新旧位姿.pptx`（40 页；复制 `…E8-新旧位姿.pptx`，最后两列换成 40K 旧/新位姿）；
  封面加一行注明 `scale_bias −5.5137 / opacity_bias +4.0`（峰哥 2026-12-23 要求）。

### 2026-12-23 新拍临时数据 + E8-1-A1 50K：只出 PLY

- 数据 `临时端侧重建拍摄数据v1/<时间戳>/`（App 直出：`images/*.jpg` 720×960 + `stage1_views.json`，
  c2w/w2c 已是 OpenCV 约定、K704 对应 cover 缩放 + 中心裁 704²）。新增 `72_convert_tmp_capture.py`
  转成评测集格式（`tmp_v1_eval/<ts>_nopose_recentered/{images,cameras_mvp.json}`，原始数据只读）。
- 🔴 E8-1-A1 50K 谱系探针（场景 14_26_15）：−6.9/−2.0 → **23.82**；−6.9/+4.0 → 19.0；
  −5.5137/+4.0 → 11.6；−5.5137/−2.0 → 12.2。即与 26K 同谱系（**scale_bias −6.9 / opacity_bias −2.0**），
  评测用 `exp768_p8_gpp16_b005_eval.yaml`。两个场景 self PSNR@704：23.82 / 30.90。
- ⚠️ 72 号把带下划线的时间戳 case 名截断了（PLY 名 `e8a1_50k_2026-12-23_14_26.ply`），
  以后要用 44/26 号渲这批数据时先处理 case 名解析。

## 2026-12-17 六方对比 E7 版（第六臂 E5 cascade → E7 opacity loss）

用户诉求：拿到 E7 权重
`D:\dataset\测试数据\前馈重建训练结果\B004-ABLATION_448_P8_GPP64_ALPHA_BG\ckpt_0000000000080000.pt`
（见 `finesplat/E7_ALPHA_BG.md`），复制
`D:\ppt\20261216-海思vsFineSplat六方对比E5.pptx`，删掉 E5 cascade、换成 E7，
其余规格不变；加一页口径页。

### 权重身份与接入

- 1.54 GB 训练 ckpt，**推理结构与 B003 逐键相同**（E7 只改训练侧：随机背景 +
  alpha_dense_loss w=0.1，由 B003/E3 C80K 权重续训 80K）。所以走 B003 同一条链路：
  `43_batch_b003.sh`（override CKPT/CONFIG/OUT_ROOT/LABEL）→ `44_render_b003_704.py`，
  **不需要 `HISI_B200_ENTRY`**（无新模型类）。
- CONFIG 传 `exp448_p8_gpp64_alpha_bg.yaml`：与基线 2xplat yaml 的结构键（层数 /
  scene_scale 等）完全一致，只多两个训练键，推理等价。
- 70 号硬门：`missing=0 unexpected=66`（白名单内的 `loss_computer`，与 B003 相同）。

### 链路（新脚本 62–65，全部从 E5 版 57–61 复制改写）

| 步骤 | 命令 / 脚本 | 产物 |
|---|---|---|
| 推理 34 例 | `CKPT=<E7 pt> CONFIG=<alpha_bg.yaml> OUT_ROOT=.../e7_alpha_bg_80k LABEL=e7_alpha_bg_80k bash 43_batch_b003.sh` | `e7_alpha_bg_80k/<case>/*.ply`（2,007,040 高斯/例） |
| 渲 704 | `B003_ROOT=.../e7_alpha_bg_80k ARM=e7_alpha_bg_80k CONFIG=<alpha_bg.yaml> SAVE_RENDER=1 python 44_render_b003_704.py` | `summary_e7_alpha_bg_80k_704.json` |
| 统计 | `62_sixway_e7_stats.py` | `sixway_e7.csv` / `sixway_e7_stats.json` |
| 出图 | `63_make_sixway_e7_figures.py`（胜负数/显著性从 stats 现算，脚注支持两行） | `figures_sixway_e7/sixway_e7_{avg,curve}.png` |
| 视频 | `64_batch_sixway_e7_videos.sh`（五臂复用 fiveway_video，只新渲 E7 臂） | `sixway_e7_video/<case>/b004/` |
| PPT | `65_patch_e5_to_e7_ppt.py`（Windows 侧，python-pptx） | `D:\ppt\20261217-海思vsFineSplat六方对比E7.pptx` |

### 结果（34 例 · 704² · 输入 10 视角自一致）

| arm | 均值 dB | 备注 |
|---|---|---|
| 海思竞品 | 24.5923 | 基准 |
| FineSplat 原版 224 | 22.0583 | |
| 448 增训 B001 | 23.7765 | |
| 896 增训 B002 | 24.2129 | |
| B003（E3 80K） | 23.5427 | E7 的基座 |
| **E7 opacity loss** | **23.7448** | alpha 均值 0.9979 |

- **E7 vs B003：+0.2020 dB**，配对 t=+4.41，t-CI [+0.109, +0.295]，boot-CI [+0.114, +0.291]，**29/34 胜** → 显著。
- E7 vs 448 增训 B001：−0.0317（CI 跨零，13/34 胜）→ 统计上持平。
- E7 vs 896 B002：−0.4681（CI 不含零，7/34 胜）；E7 vs 海思：−0.8476（5/34 胜）。
- E7 vs 原版 224：+1.6864（33/34 胜）。

⚠️ **归因 caveat（汇报必带）**：E7 由 B003 权重续训 80K 得到，与 B003 **不是同步数**，
+0.20 dB 同时包含「随机背景 + alpha loss 机制」与「多训 80K」两部分，不能单独归因；
严格归因需补「E3 C80K + 白背景续训 80K」对照组（ABLATION 文档 §12.3）。
E7 的训练目标是 opacity 饱和，本榜只评 RGB 自一致 PSNR，不直接评 alpha 分布。

### 规格表的 E7 行怎么填

E7 推理结构与 B003 相同，FLOPs / 参数量 / 时延 / 显存 **逐项等于 B003 行**
（240.70 M / 5,189.7 G / 0.276 s / 2.04 GiB），50 号未单独重测；表里直接写 B003
实测值并在表下注明「继承 B003 实测」，不另造数字。

### PPT 构建方式变更：slidep 在 WorkBuddy 会话外不可用

- 60 号的 `slidep page append` 依赖 WorkBuddy 本地文档服务（127.0.0.1:39099），
  凭证 `CODEBUDDY_DOCUMENT_TOKEN` 只注入 WorkBuddy 会话内的子进程；会话外调用
  报 `HTTP 401 Unauthorized`（旧会话记录里的 pipe 名对应上一次启动，已失效）。
- 改为**复制 E5 pptx 后用 python-pptx 原地改**（65 号）：文字改 run、整页插图换
  图片部件字节、34 个 case 页最右一列换 mp4 + 封面帧的媒体部件字节
  （`a:videoFile r:link` 与 `p14:media r:embed` 指向同一媒体部件，两处都要换），
  `p:timing` 的形状 id 不变，播放行为与 E5 版一致；口径页用 python-pptx 的
  roundRect + 文本框按 DSL 坐标 ×0.75 复刻。
- 踩坑：E5 文本框是 `wrap="none"` 的固定宽度，换文案超长会被右侧卡片盖住
  （结论页卡片①、规格页卡片①标题、结论第 3 条都缩过一次）；python-pptx
  `prs.slides[4:38]` 切片返回 sldId 列表，要 `list(prs.slides)[4:38]`。
- 校验用 PowerPoint COM `Slide.Export` 导 PNG（slidep screenshot 不画视频形状）。

## 2026-12-14 五方对比（加入 B003 448²/p8/gpp64 消融 E3 80K）

用户诉求：加入新权重
`D:\dataset\测试数据\前馈重建训练结果\B200消融-ABLATION_448_P8_GPP64_e3\ckpt_0000000000080000.pt`，
做五方对比 PPT。命名 **B003**（B001=448 增训、B002=896 增训），第四臂保留 B002。

### 权重身份（先判类型再动手）

- 是 **5.0 GB 原始训练 ckpt**（顶层 `model/ema/optimizer/lr_scheduler`，`fwdbwd_pass_step=80000`），
  **不是 77 号导出的瘦身版，也不是 PLY**。
- 与 448 B001 **键集完全相同**（229 键、0 差异），但 **2 个张量形状不同**：

  | 张量 | B001（FineSplat） | B003（2Xplat p8/gpp64） |
  |---|---|---|
  | `gaussian_decoder.1.weight` | 92 | **1472**（= 64×23，gpp64） |
  | `image_tokenizer.1.weight` | 192 | **768**（= 8×96，patch 8） |

  → **架构是 2Xplat，不能用 `71_batch_s1_448.sh`**（FineSplat 推理入口必然形状不匹配）。
  唯一可用链路是 `72_rebuild_views.py`（需 2Xplat 仓，本机在 `C:\code\2Xplat`，已打 loadckpt + numviews10 补丁）。

### 口径与两条链路的等价性验证

- 输入 448（= 训练分辨率，不外推）、渲染 **704**（`--tgt-res 704`，72 号默认 448 必须改）、
  10 输入视角自一致（self）、位姿 `cameras_mvp.json`（海思端侧）。
- **72 号 native forward 与 gsplat 渲 PLY 已实测等价**（34 例全量交叉验证）：

  | 链路 | case1 | 34 例均值差 | 最大单例差 |
  |---|---|---|---|
  | 72 号 native | 28.5242 | — | — |
  | gsplat 渲 PLY（44 号） | 28.5241 | **−0.0001** | **0.0005** |

  → B003 用 PLY 走与四方榜完全相同的口径，不存在「两条链路不同口径」问题。

### 全量结果（34 例，统一 704² 渲染 + 10 输入视角自一致）

| 模型 | 输入 | 配方 | PSNR@704 | 高斯数 | alpha |
|---|---|---|---|---|---|
| 海思竞品 | 704 | 竞品 stage1 | **24.5923** | 1,240,064 | 0.9998 |
| FineSplat 原版 | 224 | p4/gpp4 | **22.0583** | 125,440 | 0.9539 |
| 448 增训 B001 | 448 | p4/gpp4 | **23.7765** | 501,760 | 0.9813 |
| 896 增训 B002 | 896 | p4/gpp4 | **24.2129** | 2,007,040 | 0.9827 |
| **B003 消融** | **448** | **p8/gpp64** | **23.5427** | 2,007,040 | 0.9727 |

配对检验（`46_fiveway_stats.py`，bootstrap 95%CI + 配对 t）：

- **B003 − 448：−0.2338，t=−1.95，t-CI [−0.477, +0.009]，boot-CI [−0.450, +0.014]，12/34 胜**
  → **95% CI 跨零，统计上不能判定两者有差异**。对外只能说「与 448 增训统计上不可区分」，
  **不能说「B003 更差」**（这是本轮最容易犯的解读错误）。
- B003 − 896：**−0.6701**，t=−3.23，CI [−1.092, −0.248]，仅 3/34 胜 → 显著落后
- B003 − 原版：**+1.4844**，t=+7.39，33/34 胜 → 显著优于官方原版
- B003 − 海思：**−1.0496**，t=−5.80，3/34 胜 → 五方中与竞品差距最大
- 剔除 case31（n=33）：hisi 24.7260 / 224 22.1809 / 448 23.9793 / 896 24.4757 / B003 23.6631

### 🔴 两个「同名不同义」陷阱（必须随数字一起说明）

1. **B003 与 B002 高斯数同为 2,007,040 —— 巧合，不是同一配置**

   | arm | 配方 | patch 网格 | 每视角 | ×10 视角 |
   |---|---|---|---|---|
   | B002 | 896²/p4/gpp4 | (896/4)² = 50,176 | ×4 = **200,704** | 2,007,040 |
   | B003 | 448²/p8/gpp64 | (448/8)² = 3,136 | ×64 = **200,704** | 2,007,040 |

   分辨率减半被 gpp 放大 16 倍恰好抵消。**否则会被读成「B003 也是靠分辨率刷高斯」或「两个配置一样」。**

2. **B003 与 448 B001 输入分辨率都是 448 —— 但配方不同**

   B001 是 p4/gpp4，B003 是 p8/gpp64。所以「B003 vs 448」是**同分辨率不同配方**对照，
   **不是**分辨率对照；B003 vs B002 才是跨分辨率。

### ⚠️ 海思 10 帧的限制：strict 真留出不可用

海思每 case 仅 **10 帧**，72 号取帧要求：

- 窗口 `(40, 75)` 需 ≥41 帧 → **窗口被压缩**（`window_compressed: true`）
- strict 真留出需 ≥19 帧 → **不可用**（`strict_unavailable: true`）

后果：`official` 的 target **必然 ⊆ input**（实测 `target∩input = 10/10`），
**`self` 与 `official` 的 PSNR 逐位相同**（都是 28.524，不是巧合）。
→ 海思 34 例上**只能验证「模型没坏」，不能判断几何作弊**；要判作弊必须在帧数 ≥41 的场景上跑。

### 新增脚本

`43_batch_b003.sh`（全量推理导 PLY）、`44_render_b003_704.py`（PLY 走四方榜同款口径）、
`45_batch_fiveway_videos.sh`（五方视频，前四臂硬链接复用）、`46_fiveway_stats.py`、
`47_make_fiveway_figures.py`（第五臂用紫色 + 点线 + 十字，三维度区分）、`48/49` 五方 PPT。

## 2026-12-12 四方对比（加入 896 增训 B002）+ 四方 PPT

用户诉求：训练出新模型，PLY 在 `D:\dataset\测试数据\前馈重建训练结果\ply_448_896_B001_46k`
（`case<N>_nopose_recentered_hr896.ply`），要渲 704 算 PSNR + 渲视频，
与既有三方合成四方对比；PPT 复制 20261210 三方版另存为 20261212 四方版。

命名：`ply_448_896_...` 里的 **B002 = 896 输入增训**（B001 是 448，见上一节）。

### B002 PLY 身份（先验后跑）

- 纯 PLY，**无 cameras.json 无任何推理产物**，34 个文件。
- 每个 **2,007,040 高斯** = 125,440 × 4² = 125,440 × (896/224)²，即 896² 输入的 patch 网格，**不是加密**。
- 点云中心/半径分位数与 `fs448` 几乎重合 → **同处 FineSplat 归一化系**，
  可复用该系的 c2w（复用 `fs448/case<N>/000001_<case>/cameras.json`，内参按 `S/base` 缩放），
  **绝不可复用海思端侧相机**（那是另一个系）。

### 全量结果（34 例，统一 704² 渲染 + 10 输入视角自一致）

| 模型 | 输入 | PSNR@704 | 高斯数 | alpha |
|---|---|---|---|---|
| 海思竞品 | 704 | **24.5923** | 1,240,064 | 0.9998 |
| FineSplat 原版 | 224 | **22.0583** | 125,440 | 0.9539 |
| FineSplat-448 增训（B001） | 448 | **23.7765** | 501,760 | 0.9813 |
| FineSplat-896 增训（B002） | 896 | **24.2129** | 2,007,040 | 0.9827 |

配对检验（`38_fourway_stats.py`，bootstrap 95%CI + 配对 t）：

- 896 − 448：**+0.4364**，**32/34** 胜，t=3.75
- 896 − 原版：**+2.1546**，**32/34** 胜
- 896 − 海思：**−0.3795**，**9/34** 胜 —— 差距从 448 的 −0.816 **收窄一半**，但仍显著为负
- 剔除 case31 后（n=33）：hisi 24.7260 / 224 22.1809 / 448 23.9793 / 896 24.4757，
  896−448 仍 **+0.4964**，896−海思 **−0.2503** —— **结论方向不依赖单例**

**方向性结论：896 是 448 的稳定改进（不是噪声），但与海思的差距只是缩小、没有反超。**

### case31：896 特有的条带重影退例（必须单列，不能藏进均值）

| 模型 | PSNR@704 | alpha |
|---|---|---|
| 海思 | 25.4540 | — |
| 原版 224 | 18.0067 | — |
| 448 | 17.0888 | — |
| **896** | **15.5395** | 0.9746 |

- 相对 448 **−1.55**、相对 224 **−2.47**，是四方内最差，也是 896 唯一大幅退化的例子。
- **alpha 0.9746 正常**，所以**不是覆盖塌陷**（对比 case6 那类 0.792 的塌陷）。
- 静态帧 `view_00` 上可见**沿画面方向拉伸的条纹拖影**（人物左侧与地面最明显，
  `figures_fourway/strips/strip_case31.png` 第 5 格），448 只是模糊、无此伪影 → **896 特有的伪影模式**。
- **已排除的三条**（都有实测）：
  1. **不是 PLY 与 case 错配**：896 与 448 的点云中心 `(+1.279,-0.359,+0.272)` vs `(+1.211,-0.373,+0.304)`，
     `r50` 1.511 vs 1.452、`r95` 15.426 vs 14.815 —— 同一物体、同一尺度，同处归一化系。
  2. **不是覆盖塌陷**：alpha 0.9746（896）/ 0.9827 均值，均在正常区间。
  3. **不是相机错位**：同一 case 的 10 个视角同幅退化，若是相机问题不会 10 视角一致。
- ⚠️ **尺度诊断暂不可信，不要据此下结论**：`load_ply` 已对 `scale_*` 取 exp，但得到的高斯
  各向异性中位数达 6.4×10³（op>0.5 子集 746.7），正常 3DGS 应在个位到几十。
  可能原因：① 这批 PLY 的 scale 并非 log 编码；② 训练把极小尺度高斯压到退化区
  （`exp p50=0.0003`，`smax<1e-4` 占 0.53%）。**机制未查清**，需要先确认 scale/rot 字段语义
  （对照官方 224 ckpt 导出的 PLY 同字段分布）再判断。
- 另注：**case30 的绝对尺度异常大**（`r50` 36.6、`r95` 149.4，是 case31 的 24 倍），
  但它是 896/448 同幅一致，不影响配对比较，仅提示这批数据的尺度分布跨度很大。

### 渲染与视频实现要点

- `36_render_b002_704.py`：只换 PLY，相机复用 fs448 的 `cameras.json`；`SAVE_RENDER=1` 存 704 渲染图。
- `26_render_threeway_video.py` 扩展：`ARMS` 由写死改为 `resolve_arms()` + `--fs448-root/--b002-ply-root`；
  旧三臂加了 `skip-if-complete`（帧齐 109 张就跳过光栅化），**复用已实测逐字节一致**（109/109 帧 sha256 相同）。
- **视频链路环境（本次踩坑，已写入 PLAYBOOK §5.1/§5.2）**：
  `PY=finesplat/bin/python`（要 imageio）+ `CUDA_HOME=vggt_human`（要 `include/cuda_runtime_api.h` + 编译缓存）。
  两个 env 都不设则 gsplat JIT 失败，报错伪装成 `ImportError: cannot import name 'csrc'`。
- case 页新增**底部静态对比带**（`41_make_fourway_case_strip.py`，GT + 四臂 view_00，1856×400）：
  视频是运动画面，糊边/重影/条带在动态里看不出来，静态帧才能判读。
- PPT 体积 437 MB（136 个 mp4，CRF 20）。`slidep 6.17` 已移除 `upsert-dsl`，改用 `page append`。

### 复踩记录（本轮又犯了的老坑）

1. **改错 `CUDA_HOME`**：PLAYBOOK §5.1 写的是 `vggt_human`，我自己改成 `finesplat` 而崩。
   根因是 §5.3 那张表写「视频编码 `finesplat` 已够」但没说要借 vggt_human 的头文件 → 已重写 §5.1/§5.2/§5.3。
2. **`${VAR:-default}` 藏错默认值**：12-10 靠 wrapper 显式 export 侥幸跑通，默认值错了也没暴露 → PLAYBOOK §5.3。
3. **`import figkit.figlib.font`** 在 WSL 崩（硬编码 `C:/Windows/Fonts`）→ PLAYBOOK §5.5。
4. **`upsert-dsl` 已废弃** → PLAYBOOK §4.2。

> 共同根因仍是同一个：**动手前没读 PLAYBOOK**。四份文档现已互链，`EXPERIMENTS.md` 顶部清单也加了这三条。

## 2026-12-10 三方对比（海思 / FineSplat-224 / FineSplat-448 增训）+ 独立 PPT

用户诉求：加入同事基于官方 FineSplat 用高分辨率数据增训的 `fineSplat448_B001.pt`，做三方对比。客观指标 = 统一 704 渲染 + 10 图自一致 PSNR（输入分辨率各模型原生）；主观指标 = 10 图内插视角轨迹视频（须标注相机轨迹与 FPS）。

### 448 权重身份与跑通条件

- 权重移到 `D:\wheel\finesplat\finesplat_448res_hr_stage1_B001.pt`（4,975,894,479 字节），sha256 `60737843...7433`，与 Downloads 原文件逐字节一致，校验和落 `.sha256` 旁文件。
- **结构确认**：229 张量、无 `pose_regressor`（DA3 从 safetensors 单独加载，本来就不在 ckpt 里）、多出 66 个 `loss_computer`；与 `stage1_from_finesplat_224res.pt` 的 **163 个共有键形状全同**。即官方 `Stage1Model` 用 448² 数据增训，不是另一套结构。
- **`RESIZE=448` 不能直接跑**：触发 `stage2.py:296` `vis.nonzero()` 的 CUDA device-side assert —— 见下方"复踩"条目。
- **解法 `STAGE2_STEPS=0`**：走 `stage2.py:822` 的 `if not renders:` 纯 Stage-1 出口，绕过 lifter。
- **等价性已实测**：224 下官方权重跑 `num_steps=4` 与 `0`，PSNR 28.094852447509766 / LPIPS 0.08984375 / SSIM 0.9337952733039856 **逐位相同**（零初始化 head 时那 4 步 refiner 是恒等映射）。所以 448 走 0 不是偷工减料。

### 全量结果（34 例，统一 704² 渲染 + 10 输入视角自一致）

| 模型 | 输入分辨率 | PSNR@704 | 高斯数 | alpha 均值 |
|---|---|---|---|---|
| 海思竞品 | 704 | **24.592** | 1,240,064 | 0.9998 |
| FineSplat 原版 s1_p | 224 | **22.058** | 125,440 | 0.9539 |
| FineSplat-448 增训 | 448 | **23.776** | 501,760 | **0.9813** |

- 448 − 原版 **+1.718 dB**（**32/34** 胜，95%CI [+1.26,+2.28]，配对 t=6.48）
- 448 − 海思 **−0.816 dB**（**2/34** 胜，CI [−1.14,−0.56]，t=−5.38）
- 唯一两例退化：case16 −0.47、case31 −0.93
- **501,760 = 125,440 × 4**，正好是 `(448/224)²` 的 patch 倍数，**不是额外加密**，对外必须写明
- 448 的 alpha 0.9813 **高于**原版 0.9539，说明增益不只有"分辨率高细节多"，还包含"高斯更少落空"

### case6：覆盖塌陷的修复，不是细节增益

海思 30.477 / 原版 **16.990**（alpha **0.7920**）/ 448 **25.873**（alpha **0.9361**）。448 的 +8.88 dB 是**覆盖率从崩溃恢复到正常**，属修复效应。这个 alpha 0.7920 在 2026-12-02 就已记录并推测过原因，本轮得到验证。

### 渲染分辨率敏感性（本轮补测，纠正旧记录）

同一份 case6 的 `s1_p` PLY、同一套相机，**只改渲染边长**（内参按 `S/base` 同步缩放）：

| 渲染分辨率 | PSNR | alpha |
|---|---|---|
| 224² | **23.98** | 0.9554 |
| 448² | 19.24 | 0.8404 |
| 704² | **16.99** | 0.7920 |

⚠️ **更正**：此前 `25_render_448_704.py` 头注释写"224 下 27.9 dB、差 11 dB"是**错的**，实际 23.98、掉 **6.99 dB**。704 值 16.9897 与主榜 CSV 逐位吻合，证明实测口径正确。方向（跨分辨率不可比）没变，幅度错了 4 dB。

### 主观指标：三臂同轨迹轨迹视频

- 口径沿用 `finesplat/67` 的开链轨迹：10 机位 Catmull-Rom 位置 + SLERP 朝向、端点复制切线不闭环、24 fps、每段 12 帧 → 109 帧，正放倒放拼 **217 帧**、渲染 704²。
- **每个 arm 必须用自己坐标系下的 c2w**：海思 PLY 在端侧系、FineSplat PLY 在归一化系，混用会整体错位（见下方"复踩"）。
- 全量 34 case × 3 arm 共 102 个视频。

### PPT（独立新建，不覆盖 20261202 那份）

`D:\ppt\20261210-海思vsFineSplat448三方对比.pptx`，**38 页 / 291 MB / 102 个内嵌视频**。结构：P1 封面 → P2 平均 PSNR 卡片 → P3 逐例折线图 → P4–P37 逐 case 三视频对比 → P38 结论。

### 本轮四个真正的新坑（旧文档无记录）

| 现象 | 真因 | 处理 |
|---|---|---|
| 误判"PPT 放不了视频" | `slidep` CLI 不做，但 `python-pptx` 的 `add_movie()` 能做。`20261127-...v2.pptx`（750MB）里就有上百个 `ppt/media/media*.mp4` | 用 `add_movie(mp4, ..., poster_frame_image=png, mime_type="video/mp4")`，参照 `depth_pro_2/build_video_results_ppt.py` |
| 视频全跑到末尾空白页 | 先 `add_slide()` 新建页再重排 → "文字页"和"视频页"拆成两批 | **必须挂在 slidep 已生成的 case 页上**，不新建页 |
| PPT 972 MB | `write_video` 用恒定 `bitrate="8M"`，102 视频共 918 MB。3DGS 渲染帧间连贯，8M 有 ~9 倍冗余（实测 CRF20 体积 1/12 而 video-PSNR 39.9 dB） | 改 CRF 20。新增 `30_reencode_videos.py` 就地吃 PNG 帧重编码，**不重跑 3D 渲染**，8 分钟搞定。972→291 MB |
| 第三列视频超画布右缘 22pt | `XS=[12,338,664]` + W=318 → 右缘 982 > 960。算力矩时漏了边距 | 按 `3W+2gap+2margin=960` 反解：W=302.67、XS=[16, 328.67, 641.33]、右缘 944、左右各 16 对称。**加 assert 防回归**；体检用遍历 shape 判 `left+width > slide_width` |
| `slidep` 在 Python subprocess 里跑不了 | `which slidep` 是 bash shim，`CreateProcess` 报 WinError 2 | 真入口 `<node目录>/node.exe node_modules/@tencent/slidep/dist/index.js` |
| `slidep screenshot` 看不到视频 | 渲染器不画 video 形状 | 验证必须用 PowerPoint COM 导出，否则误判"视频丢了" |

### ⚠️ 仓内风险：`~/repos/FineSplat` 不是 git 仓库

- 该目录**没有 `.git`**（直接下载的代码包），`src/model/stage2.py` mtime=11-30 晚于代码包下载日 11-02。
- 内含非官方调试代码（`stage2.py:822-828`）：`FS_RENDER_MIX` 环境变量 + `[diag] render mix=` 打印。
- **无法与官方版 diff**，换机器重下载的代码没有这段，行为可能漂移。**尚未处理**，建议 clone 干净版并把补丁整理成 `.patch` 入库。

### 新增脚本

`finesplat/71_batch_s1_448.sh`（448 全量推理）、`hisilicon_bench/{25_render_448_704, 26_render_threeway_video, 27_make_threeway_pages, 28_make_threeway_figures, 29_build_threeway_ppt, 30_reencode_videos}.py`。

### 复踩记录（教训，不是成果）

本轮至少四次走进已有记录的老坑：①自己重推海思相机变换（README 已给公式）；②`RESIZE≠224` 崩 stage-2（`20_render_ablation_704.py` 头注释已警告）；③case6 alpha 0.7920（EXPERIMENTS 已记）；④非 git 仓这件事直到本轮才查。

**根因是动手前没读 `README.md` 的口径表和本文件早期节。** 已新增 `BENCHMARK_PLAYBOOK.md` 把这些前置成检查清单，本文件顶部也加了高频复踩表。


## 2026-12-02（四续）PPT 增补「全部原始数值」总表页（P08）

用户诉求：「第7页之后再加一页 PPT，把所有数值都列上去」——把 P07 折线图还原成可逐格复核的数字台账。

### 做法

1. `slides/12.slide`：左右两张 570px 宽表格（case1–17 / case18–34，各 1 表头 + 17 数据行），列 `case | 海思 | s1_p | s1_sfm | s1_np | Δ`，34 行全覆盖。
2. 数值按模型色（`#D9534F` / `#1E4FA8` / `#7A4AA8` / `#1E965A`），Δ 列 `|Δ|<0.1` 灰、正黑负绿；奇数行斑马底 `#F7F9FC`。
3. `hisilicon_bench/09_gen_allnum_slide.py`：从 `summary_*.csv` 直接生成 DSL，避免手抄；重跑与手写版逐字节一致（除下述极差口径）。
4. 页序：成品原为 45 页，新页置 page-index 7（P08），原 P07 渲染对比顺延 P09，34 个样例页 P09-P42 → **P10-P43**，末三页 → **P44-P46**，总数 **46**。`sldIdLst` 需按页面文本重建，`slideN.xml` 文件名会被 keyframe 重排、不可作页序依据。

### 校验（不靠肉眼）

- 解压成品 XML，用 `a:tr / a:tc / a:t` 还原表格，与 CSV 逐格比对：**34 行 × 5 列 = 170 格，误差 0**（容差 0.0011）；case6/case14 的 s1_sfm 均为 `—`。
- Δ 复核按「海思 − 该 case 最佳 FS 变体」：`|Δ|<0.1` 的 case3(+0.071)/12(+0.221)/18(+0.695)/31(+0.471) 全对；唯一负值 case16 `−0.018`。
- 版式：1920×1080 截图做行带剖面，左右各 19 条带（表头 + 18 行），末行带结束 y≈929，底条 y 951–1051，**不重叠、不溢出**；画布底部非白像素 0。
- 页序：逐页取前 44 字，34 个 case 页连续占 P10–P43。

### 踩过的坑

| 现象 | 真因 | 处理 |
|---|---|---|
| lint `child-containment` bottom+11px | 18 行 × 12px 行高超出 `height:486` | 表格改 `top:130 / height:498`（先试 fontSize 11 通过但密表偏小，已弃） |
| `defaultCellStyle.padding:1` 压行高无效 | 行高由 fontSize 决定 | 回退，不靠 padding |
| 底条「极差」写 `17.594–30.477` | 那是**海思列**极差；全表最低是 s1_np case6 的 13.825 | 底条明确标「海思极差」，避免被读成全表 |
| 硬塞「海思 / 全表」两个极差 | 文字变长导致底条换行，高度 101→129px 且贴住画布底边 | 回退为单值 + 限定词，底条恢复 101px（y 951–1051） |
| `upsert-dsl` 首次 `ok:false`（`presentation is not open`） | editor 会话未就绪 | 包 1–4 次重试（`sleep 2`），第 2 次即成功；本轮共触发 3 次，均重试通过 |

### 结论

数值台账与分布图、KPI 页、结论页口径完全一致（均值 24.592 / 22.058 / 21.679 / 20.794），无需重跑渲染。

## 2026-12-02（三续）FineSplat 补齐第三档位姿：四模型 34 case 定稿

用户要求把 FineSplat stage-1 的输入位姿扩成三种来源做横向对比，**唯一变量是相机**（backbone / 权重 / 224 输入 / 评测口径全部不动）：

- `s1_p`：竞品位姿（`stage1_cameras.json` → `[D·Rᵀ·D | −D·Rᵀ·t]`）
- `s1_sfm`：**COLMAP SfM 位姿（本轮新增）**
- `s1_np`：DA3 自预测位姿

### 本轮改动

1. `finesplat/17_batch_s1_sfm.sh`：跑 `CAMERA_MODE=gt_pose_gt_intr` + `POSES_JSON=<cameras.npz 转换结果>`，`ONLY=5,6,14` 重跑 + 全量补齐，`RESIZE=224` 同口径。实跑 10m11s，成功 30、跳过 4、失败 0。
2. `finesplat/18_export_s1_sfm_ply.sh`：只把 `s1_sfm/000001_$SHORT/point_cloud.ply` 复制成 `ply/<case>_s1_sfm.ply`（每例 13M / 125,440 高斯），避免 `16_batch_quad_cases.sh` 连带重跑四模式推理。
3. `hisilicon_bench/01_render_case.py` 补 `MODEL_PLY["fs_s1_sfm"]`，`02_run_batch.sh` 无需改动即支持 `MODEL=fs_s1_sfm`。
4. `03_make_figures.py`：`MODELS` 加 `fs_s1_sfm`、单 case 图升 5 列、曲线升四线；新增 `BASE_MODELS` 机制让「共同 case」仍按三模型交集取 34，s1_sfm 缺位不悄悄收窄前三方口径。

### 全量结果（同口径，s1_sfm 为 32 例）

| 模型 | n | 高斯数 | mean | median | min | max | alpha 均值 |
|---|---|---|---|---|---|---|---|
| 海思竞品 stage1 | 34 | 1,240,064 | **24.592** | 24.895 | 17.594 | 30.477 | 0.9998 |
| s1_p（竞品位姿） | 34 | 125,440 | **22.058** | 22.481 | 16.990 | 26.809 | 0.9539 |
| s1_sfm（COLMAP SfM） | **32** | 125,440 | **21.679** | **22.592** | 16.411 | 26.461 | 0.9567 |
| s1_np（DA3 位姿） | 34 | 125,440 | **20.794** | 20.981 | 13.825 | 25.273 | 0.9541 |

### 成对比较（全量各自可用样本）

| 对比 | n | mean Δ | 胜率 | 区间 |
|---|---|---|---|---|
| 海思 − s1_p | 34 | **+2.534** | 33/34 | [−0.02, +13.49] |
| 海思 − s1_sfm | 32 | **+2.691** | **32/32** | [+0.14, +5.44] |
| 海思 − s1_np | 34 | **+3.799** | 34/34 | [+0.07, +16.65] |
| s1_p − s1_np | 34 | **+1.265** | 27/34 | [−1.11, +7.18] |
| s1_sfm − s1_np | 32 | **+0.613** | 23/32 | [−4.60, +5.10] |
| s1_p − s1_sfm | 32 | **+0.471** | 25/32 | [−1.70, +3.87] |

同集合 32 例口径（去掉 s1_sfm 缺位的 case6/case14 后重算）：海思 24.370 / s1_p 22.149 / s1_sfm 21.679 / s1_np 21.066；净贡献变为竞品位姿−DA3 **+1.083**（25/32）、SfM−DA3 **+0.613**（23/32）、竞品位姿−SfM **+0.471**（25/32）。

### 三点关键发现（本轮新得）

1. **SfM 出现 median 倒挂**：s1_sfm 中位 22.592 **高于** s1_p 的 22.481，均值却低 0.471。`mean − median`：s1_p −0.332、s1_sfm −0.914。典型样本上 SfM 位姿不输竞品位姿，差值全由少数退化样本贡献——剔除最差 1/2/3 例后 s1_sfm 均值 21.848 / 22.006 / 22.167。最差 5 例（sfm − np）：case12 **−4.60**、case18 −1.96、case29 −1.00、case19 −0.97、case11 −0.30；最好 5 例：case8 +5.10、case31 +3.76、case24 +3.32、case2 +2.15、case33 +2.13。
2. **单视角崩溃不是 SfM 独有**：定义 `gap = 次差视角 PSNR − 最差视角 PSNR`，`gap > 3 dB` 记为崩溃。s1_p 4 例（case23/16/13/3）、s1_sfm 5 例（case19/23/16/13/24）、s1_np 4 例（case23/16/13/15）。干净 25 例上 s1_p 22.274 / s1_sfm 21.962 / s1_np 21.337；有崩溃 7 例上 21.702 / 20.667 / 20.098。SfM 的唯一特殊性是**幅度**——case19 gap 12.94 dB、单视角低到 10.33 dB（alpha 仍 0.96~0.996，排除覆盖率不足，是位姿/几何层面的单视角塌陷）。
3. **剔除每 case 最差视角后 SfM 反超竞品位姿**：s1_sfm 22.387 vs s1_p 21.953（s1_np 21.288）。该口径下 SfM 位姿优于端侧竞品位姿，属口径敏感性注记，**不替代主口径**——主口径必须报「全 10 视角均值」。

三档位姿中排第一的次数（32 例）：s1_p 21 例（66%）、s1_sfm 5 例（16%）、s1_np 6 例（19%）。即竞品位姿仍是最好的一档，但并非每例都最好。

### 覆盖率说明

s1_sfm 只缺 2 例：case6（近纯旋转，SfM 仅注册 2/10 帧）、case14（9/10 帧）。`PosedDataset._check` 要求 poses_json 的 context/target 相机数**严格等于**图片数，注册不全无法喂入，故记 `partial_sfm` 跳过。其余 32 例全 `status=ok`，对海思 32/32 全胜、区间 [+0.14, +5.44]，无翻车样本。

### 新增脚本

- `hisilicon_bench/05_four_way_stats.py`：只读 `summary_<tag>.csv` 做四模型总表 + 6 组成对 + 3 组净贡献 + 缺位清单。
- `hisilicon_bench/06_sfm_outliers.py`：逐 case 四方表（按海思降序）+ sfm 相对 DA3/竞品位姿差值排序 + 「剔除最差 k 例后均值」。
- `hisilicon_bench/07_make_case_pages.py`：逐 case 出定性对比图 `pcase_<case>.jpg`（2400×1200，3 视角 × 5 列 + 右侧 PSNR 面板）。
- `hisilicon_bench/08_gen_case_slides.py`：按 case 编号生成 34 个 slide DSL（`p01..p34.slide`），只摆图 + 标 PSNR。

### 曲线图 x 轴口径（2026-12-02 改）

`04_psnr_curve.py` 原先按海思 PSNR **降序**排 x 轴，视觉上成了一条平滑下坡，看不出「哪些样例难、哪几例位姿收益大」。
现改为 **case 编号自然序 1..34**，纵轴固定 2 dB 刻度（不再自适应），并给海思与 s1_p 各画一条均值虚线。
换来两个直接读得出来的事实：① 难度尖峰成簇（case16/18/23/28/31 四条线同时掉坑）；② 位姿收益只在 case24/8/14 等少数点爆发，其余几乎贴合。
副作用：原来「曲线平行」的说法改成逐 case 相关系数（0.532~0.906），比目测更硬。

### 曲线配色可分辨性（2026-12-03 改）

原曲线里 s1_np 用中蓝 `#3D7BD9`，与 s1_p 深蓝 `#1E4FA8` 的 CIELAB 色差只有 **17.8**、与 s1_sfm 紫 `#7A4AA8` 只有 31.5；三条线在 case 靠近时分不清谁是谁。更重要的是 `03_make_figures.py` / `07_make_case_pages.py` 和 34 张逐样例图里 s1_np 一直是**绿色**，只有曲线图和 PPT 第 6/9 页的卡片用了中蓝，本身就是不一致。

处理：s1_np 统一为绿 `#1E965A`（色差 vs 红 98.7、vs 深蓝 100.5、vs 紫 108.5），并在颜色之外加**线型 + 标记形状**双通道——海思实线圆点、s1_p 实线方点、s1_np 长虚线三角、s1_sfm 点线菱形。蓝/紫之间仍只有 24 色差，光靠颜色无法可靠区分，线型是必要的兜底。第 6/9 页卡片底色同步改为 `#EFF8F2` / `#C9E6D4`。

### 产物（本轮更新）

- CSV：`summary_{hisi,fs_s1_p,fs_s1_np,fs_s1_sfm}.csv`、`_batch_s1_sfm_summary.csv`
- 图：`figures/cmp_<case>.png`（**5 列** 34 张）、`grid_*.png`（4 张）、`psnr_curves.png`（**四线**）、`pcase_<case>.jpg`（**逐样例页** 34 张）
- PPT：`D:\ppt\20261202-海思vsFineSplat渲染质量对比.pptx`（**45 页** = 定量 7 页 + 逐样例 34 页 + 汇总 4 页），源码 `D:\ppt\_src\20261202-海思vsFineSplat渲染质量对比\`

### 逐样例定性页（本会话新增）

用户要求「每个样例挑选三张图，对比输入 GT 图、海思竞品、FineSplat 三种模式，每个样例一页，只摆图 + 写 PSNR」。

- 版式：1280×720，标题 `case N　海思 XX.XX dB` + 右上三档 PSNR，主体 1120×560 图（`objectFit: contain`），底部单行口径说明。
- 图内：5 列 = GT | 海思 | s1_p | s1_sfm | s1_np，3 行 = view 00 / 04 / 08（**都是输入视角，非新视角合成**）。
- 页序：01-07 原样 → p01-p34（case 1..34，按编号而非海思排名）→ 08-11 顺延为 P42-P45。
- 抽样标注：海思排名第 1 的 case6 写「海思 34 例中最高」，第 34 的 case16 写「最低」（该例 FineSplat 最佳变体 17.61 **反超**海思 17.59 达 +0.02 dB，是唯一一例）。
- ⚠️ 踩坑：`07_make_case_pages.py` 面板底部原先重复 `d.text` 两行（y=1136 / 1138），渲染成糊字，已合并为一行。

---

## 2026-12-02（续）三模型 34 case 全量完成

### 全量结果（704² + alpha 合成白底 + 原始 SH 系数 + 整图 PSNR）

| 模型 | 高斯数 | SH | mean | median | min | max | std | alpha 均值 |
|---|---|---|---|---|---|---|---|---|
| 海思竞品 stage1 | 1,240,064 | 3 | **24.592** | 24.896 | 17.594 | 30.477 | 3.214 | 0.9998 |
| FineSplat s1_p（有位姿） | 125,440 | 1 | **22.058** | 22.481 | 16.990 | 26.809 | 2.869 | 0.9539 |
| FineSplat s1_np（无位姿） | 125,440 | 1 | **20.794** | 20.981 | 13.825 | 25.273 | 3.035 | 0.9541 |

34 case 完整交集，1020 次渲染全 `status=ok`。

### 成对差值与胜率

| 对比 | mean Δ | 胜率 | 最大 | 最小 |
|---|---|---|---|---|
| 海思 − s1_p | **+2.534** | **33/34** | +13.487（case6） | −0.0185（case16） |
| 海思 − s1_np | **+3.799** | **34/34** | +16.652（case6） | +0.071（case3） |
| s1_p − s1_np | **+1.265** | **27/34** | +7.184（case24） | −1.112（case31） |

要点：

- **海思领先稳健**：对无位姿版 34/34 全胜，对有位姿版仅 case16 落后 0.0185 dB（噪声级）。delta 均值 +2.53，不是个别样本拉起来的。
- **位姿净贡献 1.26 dB，但收益极不均匀**：case24 +7.18 dB，case14 +5.17，case8 +5.72；而 case3（+0.03）、case12（+0.11）、case18（+0.06）几乎为 0——这些样本 COLMAP 位姿本就够准，或者 FineSplat 的位姿估计已收敛到与真值同水平。
- **三线同形**：四条曲线逐 case 相关密切（海思 vs s1_p 0.758、vs s1_np 0.532、vs s1_sfm 0.906），说明主导 PSNR 的是场景难度（纹理/遮挡/尺度），不是某个模型偏科。数据集自身难度跨度 12.9 dB（case16 17.59 → case6 30.48），低分扎堆在 case16/18/23/28/31。
- **case6 是极端异常**：海思 30.477 vs s1_p 16.990 vs s1_np 13.825。海思高出 13.5～16.7 dB，建议单独复盘该样本（疑为海思重建了完整背景而 FineSplat 主体覆盖率极低——该 case s1_p alpha 仅 0.7920）。
- **alpha 分布几乎相同**：s1_p 0.9539 vs s1_np 0.9541，p25~p75 均落在 0.950~0.987。位姿不影响覆盖率，只影响覆盖区域内的重建精度。

### 待办（二期）

1. **mask 内 PSNR**：用 GT 前景 mask 或 alpha 交集裁掉背景，得纯主体精度。当前整图 PSNR 混入了 4.6% 的白底惩罚，结论只能到「海思整体更优」，不能到「海思主体几何更准」。
2. **接入 splatanything / zipsplat / depthanything3**，按同一口径（704²、10 输入视角、白底、raw SH 需各自核对存储约定）补齐。
3. **定性轨迹视频**：固定内插轨迹渲染连续帧，补 PSNR 覆盖不到的时序稳定性。
4. **case6 / case24 单例复盘**：两个极端样本各代表一类失败模式。

### 产物

- CSV：`D:\output\results\hisilicon_bench\summary_{hisi,fs_s1_p,fs_s1_np}.csv`
- 图：`figures/cmp_<case>.png`（4 列 34 张）、`grid_*.png`（3 张总览）、`psnr_curves.png`（三线）
- PPT：`D:\ppt\20261202-海思vsFineSplat渲染质量对比.pptx`（10 页），源码 `D:\ppt\_src\20261202-海思vsFineSplat渲染质量对比\`
- 脚本：`04_psnr_curve.py`（三模型曲线，缺模型自动降级）

---

## 2026-12-02 ⚠️ 重大更正：SH 读取约定错误，此前 10.9 dB 结论作废

### 核对基准（可复现）

FineSplat 官方自评口径被**精确复现**，证明管线正确：

| 模型 | 官方 `summary.csv` | 本次复现（224² + 白底 + raw SH） | 复现（704² + 白底） |
|---|---|---|---|
| FineSplat s1_p（有输入位姿） | 28.094852447509766 | **28.095** ✓ | 26.809 |
| FineSplat s1_np（无输入位姿） | 26.373 | **26.373** ✓ | 25.273 |

官方口径确认（读 `finesplat/quad_summary.md` + `cameras.json`）：
- **224² 推理**，不是 704²。704 是原图/输入图分辨率。
- **白底合成**（alpha 合成 1.0），不是黑底。
- **自一致评测**：`quad_summary.md` 原文「同一批图既是 context 也是 target」——即输入视角口径，不是 held-out 新视角。
- PLY 的 `f_dc/f_rest` 存**原始 SH 系数**，不做 3DGS 的 `0.5 + C0·x` 变换；`opacity` 是普通 logit。

### 更正内容

| 项 | 旧（2026-12-01，错） | 新（2026-12-02，已核对） |
|---|---|---|
| SH 读取 | `colors = 0.5 + C0*f_dc`（标准 3DGS） | `colors = f_dc`（原始系数） |
| 背景 | 黑底（`backgrounds=None`） | alpha 合成白底（`bg=1.0`） |
| 海思 case1 PSNR | 13.5 dB | **29.53 dB** |
| 海思 34 case 均值 | 10.90 dB | **24.592 dB** |
| 「远处背景壳是污染」 | 判定为缺陷 | **错。远处高斯是有效背景**：海思 alpha 覆盖率 0.9998，仅近处高斯渲染 alpha 只有 0.75 且 PSNR 9.68 |

**为什么旧口径错了**：`f_dc` 原始系数范围实测 `-73.7..14.5`，套 `0.5+C0*x` 后严重溢出；`0.5+C0*x` 会得到 `-20..4.6`，超出 [0,1] 有效区间导致整体压暗+偏灰。说明这批 PLY 用的不是标准 3DGS 存储约定。

### 三模型统一口径（704²，alpha 合成白底，整图 PSNR）

| 模型 | 高斯数 | SH | alpha 均值 | case1 PSNR | 特征 |
|---|---|---|---|---|---|
| 海思 stage1 | 1,240,064 | 3 | 0.9998 | **29.53** | 完整重建背景，固定 124 万点预算 |
| FineSplat s1_p（有位姿） | 125,440 | 1 | 0.9808 | **26.81** | 仅重建主体，背景留白 |
| FineSplat s1_np（无位姿） | 125,440 | 1 | 0.9819 | **25.27** | 同上 |

（上表为 case1 单例；34 case 全量口径的 alpha 均值为 0.9998 / 0.9539 / 0.9541，见本文件顶部。）

⚠️ **公平性提醒**：alpha 覆盖率差异（0.9998 vs 0.954）会显著影响整图 PSNR。海思重建了背景所以占优；FineSplat 只重建主体，未覆盖区域靠白底填充。**这是模型能力差异，不是口径不公**，但对外表述时必须说明。若要纯粹的"主体质量"对比，需另算 mask 内 PSNR（二期）。

### 已排除的假设（本轮重新确认，旧记录仍有效）

| 假设 | 结果 |
|---|---|
| 分辨率是差距主因 | ❌ 224/448/704 都是 14.5 dB（旧口径下），排除 |
| 白平衡/伽马/3×3 颜色矩阵 | ❌ 仅 +3 dB |
| opacity logit 偏置 | ❌ bias≥2 崩 |
| 像素平移错位 | ❌ ±15px 搜索零改善 |
| SH 阶数 | ❌ 已正确解析 |

### 环境

- `vggt_human` env（gsplat 1.5.3 + torch 2.5.1+cu121），csrc 已缓存。**勿换成 splatanything/zipsplat 等 env**，其 gsplat JIT 编译失败。
- gsplat `backgrounds` 参数在 `packed=True/False` 下 shape 语义不一致（`True` 要 `[3]`，`False` 要 `[C,3]`），且 `packed=False` 时白底实测不生效。**统一改用 alpha 合成**：`rgb + (1-alpha)*bg`。

---

## 2026-12-01 基准管线打通 + 竞品 stage1 PLY 全量评估（⚠️ 结论已作废）

### 结论（SH 读取约定错误，数值作废，排查过程保留）

- ✅ benchmark 管线可用：`hisilicon_bench/01_render_case.py` + gsplat 1.5.3（`vggt_human` env）+ 端侧 stage1 相机，34 case 全量跑通。
- ⚠️ ~~竞品（海思）stage1 PLY 输入视角整图 PSNR ≈ 13.5 dB（case1，704²）~~ → 实为 **29.53 dB**，见 2026-12-02。

### 关键定位过程（按排查顺序）

| 假设 | 结果 |
|---|---|
| `prior_camera.json` 的 w2c 直接渲染 | ❌ 渲染为空（其 `[R·D\|t]` 约定与 PLY 不兼容，点大量投影出画） |
| 正确相机约定 | ✅ `w2c = [D·Rᵀ·D \| −D·Rᵀ·t]`（D=diag(1,-1,-1)，由 `*_stage1_cameras.json` 的 rotation3x3/position 构造）。近处点 10 视角 Z>0≈100%、图像内 80~97%；渲染与 GT 像素级对齐（搜索 ±15px 平移无改善） |
| 白平衡/伽马/3×3 颜色矩阵 | ❌ 全局 3×3+偏置只 +3 dB |
| opacity logit 偏置 | ❌ bias 1 仅 +0.3 dB，bias≥2 崩；标准 sigmoid 正确 |
| 分辨率/模糊 | ❌ 704→112 都 ~13.5 dB（旧口径），误差是低频场 |
| 近/远高斯拆分 | ⚠️ 旧结论「远处壳是污染」**已被推翻**：远处高斯是有效背景，海思 alpha 0.9998 |

### 环境坑

- `splatanything`/`zipsplat`/`querysplat`/`structsplat` env 的 gsplat 无法 JIT 编译（`_jit_compile` 签名与 torch 2.7/2.8 不兼容，或缺 `cuda_runtime_api.h`/`glm` 头）。`vggt_human`（gsplat 1.5.3 + torch 2.5.1+cu121）可用，csrc 已缓存于 `~/.cache/torch_extensions`。
