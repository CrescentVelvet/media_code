# media_code 项目长期约定

> 明细见 `.workbuddy/memory/YYYY-MM-DD.md`；实验推导见各项目 `EXPERIMENTS.md` / `NOTES.md`。
> 本文件只留**跨会话仍需遵守、不记就容易重犯**的结论。后续复审覆盖旧推断。

## 工程纪律（最常用）

- 中文 commit：`<项目名>: <简短描述>`，标题一行 + 正文 ≤3 行。**改完必须同一轮内收尾（AGENTS §8.0 四步）：验 → commit 主改动（只 add 自己的文件、核对 staged diff）→ 按 §13.1 模板写当日日志并用 `memory: …` 单独 commit → 回复里报 hash。不问「要不要 commit」。** AI 不 push、不改远端。
- **代码只在本机 `C:\code\media_code` 改、只在本机 commit**；用户手动 push → 服务器手动 pull 后只运行。
- 脚本落点：通用训练脚本进各自 `<algo>/`；只在蓝区 H100 跑的（sbatch/squeue/保活/8 卡 DDP/集群路径）进 `canada_h100/`（薄壳，不复制训练代码）。例外 `canada_h100/12_sa_train.py` 不迁移。黄区脚本进 `yellow_hisi_b200/`（黄区+海思+B200，**一台机器一个目录**），**不得含 ssh/scp 主机名、分区名、蓝区路径**；单向网络（能 pull 不能 push）；**B200 是 sm_100，别拿 H100 sm_90 经验平移**（CUDA≥12.4/驱动≥550，扩展可能需现场编译）。
- 删除先判 `is_symlink()`；`bash` 里 `rm -rf` 可能被沙箱拦（退出码仍 0），要确认结果。产物与一次性脚本不入库。JSON 显式 UTF-8/LF。
- D 盘前读 `D:\ppt\README.md` + AGENTS.md §15。成品 `D:\ppt\YYYYMMDD-标题.pptx`，源码 `_src\同名前缀\`，配图 `figures\<项目>\`，产物 `D:\output\results\<algo>_results\`。
- **PPT 配色先读 `figkit/SPEC.md` 附录 B**（pptx 原生页，2026-12-24 定，与 §1–§11 配图 PNG 色板不同源）。核心：**饱和度×面积反相关** —— 高饱和色只给小字/细线/徽章，大面积填充一律极浅，**一页语义色 ≤3 种**；每页标题下要有 0.75pt `#D6DCE5` 分隔线。基准样板 `D:\ppt\20261208-DL3DV数据集与FineSplat训练处理`。
- ⚠️ **DSL 画布 1280×720 → 成品 960×540pt：坐标 = DSL×0.75 成立，字号不成立**（`fontSize:29` 实回读 19.5–20.25pt，autofit 缩放）。字号写 DSL 原值、验收看回读区间；按 720 算版面会贴死页脚（页脚顶 516.8pt，内容底 ≤510pt）。


## Kirin 9050 端侧部署（B005，2026-12-21 起）

- **硬约束唯一来源：`finesplat/README_k9050_deploy.md` 的约束表（19 条）**，动手前先读；流程/脚本：98 导出、101 编译、103 装机、105 omg 环境、107/108 相机接入核对。
- 已跑通：256² PRoPE 8 段（整链 cos 0.9997+，NPU 3.3 s / 端到端约 5.5 s，perf hints 关）；相机拍摄→重建→查看。
- 未解决：768²/384² 在 App 内加载失败（注意力工作区 GB 级，App 配额 216–422 MB）。**定案走同事路线：NPU 主干 + Maleoon 955 GPU Vulkan FA2**，公开版 omg 融不出 `LmFlashAttentionFp16`（别再试）。
- 数据集目录已重组：`D:\dataset\测试数据\前馈重建训练结果\端侧部署\` 下放 App 工程、归档 `k9050_deploy_r256`、同事两个答复包（`kirin9050_full_open_kit_20261223` 含全部源码）。
- 工具坑：PowerShell 内联 bash 吞 `$var`（涉及 rm 必须写脚本文件）；bundle 解包按大小判重；App 源码改动要同步到数据集副本。
## InstantGS 手机端（2026-12-30 起）

- 峰哥指定 `instantgs/InstantGS-Studio/` 为后续唯一默认开发基线。先读该目录 README.md、MIGRATION.md 与 `instantgs/APP_CHANGES_k9050.md` §17。新优化逐项独立提交。旧 `instantgs/app_src`、`instantgs/vk_igs` 和 18 号脚本留给严格 SH1 回归。
- 在 Studio 内改 app_src、vk_igs、ArkTS 和补丁。用 `instantgs/19_build_studio.ps1` 从未集成的 LoopGS 依赖重新生成 runtime，不直接改副本。应用标识 `com.example.myapplication` 与空白模板重名。分别报告点击到首帧、实际步数和训练耗时。

## U-MVP（2026-12-04）

- 入口 `umvp/README.md`（环境/硬约束）+ `EXPERIMENTS.md`（实测）。官方仓 `~/repos/UMVP`，env **`umvp`**（py3.11+torch2.9.1+cu130+gcc12）。**不能 clone mvp env**（torch 2.4.1 vs 2.9.1，CUDA 扩展按 ABI 编）。权重 `D:\wheel\umvp\umvp_960x540.pt`。
- 硬约束：v 必须 `group_size*4=16` 倍数；分辨率必须 16 倍数（yaml 540 → 544，dataset.py:110-112）；相机必须翻 OpenCV 手性（比 OpenGL 高 5.4dB）。
- `frames[*]["w2c"]` 名骗人，内容 c2w（dataset.py:120-121 读入即求逆）。
- letterbox 比官方 `cv2.resize` 高 3.1dB（已排除 padding 刷分）；centercrop 更低 → 关键是别压扁宽高比。
- **海思每 case 仅 10 帧 < 模型下界 16，且 10 无 4 的倍数，无整数 group_size 可救**，只能 `all_dup` 补帧；对外报数必须写 n_pad。
- 搭建四坑：WSL 无系统工具链（走 conda）；`cusparse.h` 在 pip 的 `nvidia/cu13/include`（`04_link_cuda_headers.sh`）；numpy 会被 torch 拉到 2.x 需降回 1.26；`datasets` 冲突但官方代码不 import。

### MVP 三方对比口径（`mvp/README.md`）

- 主榜（34 例、704²、10 输入视角**自身** PSNR）：MVP 25.394 / 海思 24.592 / s1_p 22.058。MVP−海思 +0.802（胜 23/34）；剔除 case6（0.5° 近零基线）+1.198。
- **PSNR 必须说清 input 还是 target**。官方 `metric_utils.py` 评 target（留出视角）；主榜评输入视角自身。两者对 group_size 结论**方向相反**：input 下 gs1>gs2>gs4>gs8 严格单调（gs2→4 ≈ −1.19dB）；held-out target 下 gs4 vs gs2 仅 +0.06。原因是 stage-2/3 PROPE 按位姿跨视角聚合，gs 越大单视角独有高频被平均。**不是 bug**（权重 0 missing、gs=4 等价自检 mean 0.0015）。
- 主榜保 gs=2（10 视角不被 4 整除所迫），对外必须标注「已观测视角口径最优档，换官方 gs=4 掉约 1.2dB」。
- 11_ 只能评输入视角（逐视角 patch 生成高斯）；留出视角用 `11c_infer_heldout.py`。
- 重采样保 LANCZOS（25.394）而非 cv2（25.090）；`RESAMPLE=cv2` 复现官方口径。
- **gs 掉分机制已定论**：按 GT 局部梯度分桶才看得出（Q1 3.17→Q4 6.66，边缘/平坦 2.28×）；**按亮度分桶会误判成均匀，别用**。平滑程度与 ΔPSNR 相关 **r=+0.806**。已排除错位/偏移/空洞。case33 是唯一反向例 → gs 变大是「细节保留 ↔ 噪声抑制」换挡。
- PPT `D:\ppt\20261204-海思vsFineSplatvsMVP对比.pptx` 54 页，源码 `_src\20261204-...`，铁律见其 DESIGN.md。gs 页在 index 45–50。
- **PPT 插图铁律**：`<Image style={{width:N}} />` 的 width **不约束高度**，必须显式写 height；DSL 画布 1280×720 但**成品实测 960×540 pt**（0.75 倍），按 720 算会贴死页脚。写回前遍历 `<p:pic>` 校验 h/w、bottom≤720、right≤1280。连续页共用同一套锚点且配图比例一致；判版式读 COM 的 Shape.Left/Top/Width/Height，别用像素统计。**slidep 按路径缓存，改页序后再 upsert 会写空壳页**。

## FineSplat Stage-1（主入口 `finesplat/STAGE1_EXECUTION_PLAN.md`）

- 用户目标：打通 Stage-1 从零到一的训练链（换 backbone/增训能力），**不能拿官方成品权重短续训冒充**。Stage-2 无法落端侧 → 产品只用 Stage-1，Stage-2/e2e 不投。唯一配方例外：OOM 可弃 24v/32v 桶。
- 三段：1-a（224 res，120K）→ 1-b（92 行头，85K 衔接，cosine horizon 仍 120K）→ 1-c（部署 gsplat）。a/b 每 5K 存完整恢复 ckpt 并评测；c 保留官方每 1K。
- 审计文档：`STAGE1_REPRO_AUDIT.md`（依据）、`STAGE1_ALIGNMENT.md`（复审，顶部最新）、`LOCAL_EVAL.md`（自训曲线）。
- 已确认的源码/语义坑（复查前不要重复踩）：1-c 部署 gsplat 缺 target 内参渲染梯度；1-b 初始化/恢复混用且缺文件会继续随机训练；EMA 恢复后被 decay=0 覆盖；`evaluate_stage1` 读错 summary 层可空指标假通过；MVP 到步数只退内层；1-c 85K 路径曾误写 8500。头部/offset 光线对拍通过只覆盖局部 ≠ 全模型梯度一致。gsplat 1.4 fork 实际用 `fully_fused_projection_fwd`。
- 2915 是旧转换默认 `1K,4K,8K` 子集，官方清单 10350；**格式正确 ≠ 数据覆盖一致**。发布衔接点 210K，跑满 yaml 245K，分开计预算。
- `#SBATCH` 必须先于任何 shell 命令（17 号 job 原指令在 set 之后导致资源/日志参数被忽略）。本机改完仍须用户 push → 服务器 pull 后验证。

### 自训曲线结论（2026-12-07 已闭合）

- **100K 峰值 19.951 dB**：5K 13.98 → +5.97dB，31/31 场景提升，超均值填充基线 13.45 共 6.50dB。之后单调退化：105K 19.942 → 110K 19.926 → 115K 19.919（谷）→ 120K 19.922。**交付取 100K**，不是训练终点（差 0.029）。100K→110K 逐场景胜率掉到 12/31，是**过拟合下降段而非平台期**。
- **指标会打架**：110K 的 LPIPS/SSIM/锐度更好但 PSNR/corr 退化。说"某步更好"必须标明按哪个指标。
- **ctx2 从 65K 起单调退化**（12.95→110K 12.23，距基线 −1.23）；90K 后 ctx6 增益也见顶。模型能力整体见顶，**不再是"多视角强/单视角弱"权衡**；单目产品不可用总 PSNR。
- ⚠️ `sha256_partial` 只算大小+首尾 16MB，**查不出中间块损坏**（115K 因此把 corrupted 当合格，torch.load 报 `PytorchStreamReader failed reading data/15`）。交付前必须全量 `sha256sum` 比对。
- ⚠️ `| tail` 吞退出码 + "文件存在即已完成"：`55_eval_local_31.sh` 曾只 echo 不 exit，`rc=$?` 恒 0；失败时写 1301 字节 `report.json`（`status=failed`）被当完成跳过。已改 `exit ${PIPESTATUS[0]}`，判报告查 `大小>10000` 且无 `"status": "failed"`。
- 链路：单份 64 并发 320–812KB/s，**4 份并行反退化到 220KB/s，必须串行**。WSL `nohup`/后台进程随会话被杀，只能用工具托管后台任务。
- 空缺：仍未同协议评官方 `stage1_224res.pt`。
- **36/39 号报告共用 `finesplat/stage1_quick_status.py`**。trend 箭头已改为「末档 + 整段」双箭头，容差按指标分（loss 相对 1%、psnr 绝对 0.05dB）；旧版单箭头只比末两档且共用相对 1%，会把整段 −54% 的 loss 渲染成红 ↑。emoji 是指标身份不是方向。

## da3_human / splatanything（入口 `da3_human/EXPERIMENT_PLAN.md` 顶部）

- 当前允许 SA 人物域增训小试，不承诺消除重影；严格 3 source + ≥2 target，保持原表示/推理。数据按身份：5～10 只冒烟，30～50 训练 + 5 验证 + 10 测试，正向后再扩 200～500。产品仍为三图，五图仅离线诊断。
- **N0 测量 + 本轮 N1 已完成，N2 冻结**（`five_view_rigid_v28/geometry_audit_v2.json`）：GSN pose-align 0.9428013563、spacing 1.4887673855、总教师倍率 1.4036118984。测量通过 ≠ 几何/属性分支裁决。
- GT 对齐：id20→000021、id24→000025、id30→000031、id34→000035、id38→000039。旧 F3 错帧结论停用。
- **Blender Depth pass 是轴向 Z**（斜视/主点偏移探针验证），不做射线距离除法。ED 是 alpha 归一化轴向 Z 期望，须配 alpha 与局部 p90。
- 官方 `forward()` 浅拷贝 geometry：PLY/点云/导出相机用 GSN 后量，`depth/*.npy` 是 GSN **前**教师深度，不能共用尺度。voxel merge 后 PLY 不能按固定点序切片。
- 相机：`X_model=sRX+T`；`R_model=RR_pkg`、`C_model=sRC_pkg+T`；回米制 `X_pkg=R.T@(X_model-T)/s`、深度 `/s`。`[sR|T]` 不是合法刚体相机。行向量 model→pkg 必须 `(points-T)@R/s`（旧 `@R.T` 导致表面样本为 0）。
- 五视角诊断数字：原始紧脸 ED MAE target24/34 = 6.62/8.07mm；source38 鼻尖融合前/后 9.96/30.41mm、p90 13.52/66.45mm。**旧鼻翼 218.72mm 是 ROI 污染，不引用**。source-only 教师尺度 0.9338547。无 FBX 时表面最近距离不是独立网格真值。
- **P0～P3/F1 已结束**：source 增益不迁移到独立 target；静态真人 target 仍碎裂，**撤回"静态无害/微动主因"**。F1-B 触顶只证明约束活跃。FLAME 拟合不过门，不绑定高斯。不用 P3 作伪 GT，不拼两模型 PLY。
- Zip FF 是真人 RGB-only 覆盖基线；Rosemary v27 主口径 SA pose 紧脸 ED 更低。下一步：固定 target 用真实三图/五图对照查鼻部，再决定 DensiTok 式补全。
- 人脸 ROI **必须逐视角目检**（008 后脑勺、009 玩偶误检）。human_fbx_gt 正确转换 `R'=C R C`、t 不变（旧生成器乘反，历史包须验证）。
- 文档分工：`splatanything/{NOTES,EXPERIMENTS,README_wsl,FIGURES}.md`；DA3 必读 `da3_human/ERRATA.md`。

## 其它项目已定论

- **structsplat**：GT 手性破缺是 90° 残差真因，允许反射 10.65→16.47dB；官方 2 图最佳。target 先报 alpha>0.5 覆盖率；瓶颈是覆盖、低 alpha 晕圈、外推与分辨率上限。排查顺序见 `structsplat/EXPERIMENTS.md`。
- **da3_human**：正式口径 3DGS EWA + 官方完整导出；2DGS 终止（法向 oracle 更差）。前馈高斯宜作 init + densify，不宜整套灌入。
- **som_human 手部**：重建过平滑与两态几何冲突分开；SOM 与可微位姿精炼已证伪；按姿态分段并换运动信息来源。HiMoR 未实测，不能外推"学习方法都无效"。
- `deformable_human/BACKLOG.md` 管 A～J；`vggt_human` 三文档 + `DESIGN_face_pipeline.md` 先读；`figkit/SPEC.md` 管 PPT 规格；`tools_99/` 路径按 media_code cwd 解析，主体居中先跑 99k。
- Remy 标准包 = `transforms.json + image/*.heic + pcd.ply`，`w2c=inv(M@diag(1,-1,-1,1))`，入口 `som_human/01_convert_capture.sh`。

## 环境与服务

- WSL2：RTX 3090 24GB，54GiB RAM / 128GiB swap；conda 独立 env。网络会漂移，先 curl 复测；国内源优先、no_proxy 排除。
- colmap env 须 `openimageio=3.1`，4.x mapper 输出目录先建；直调二进制需 env lib 的 LD_LIBRARY_PATH。
- H100 `ping` 通而 22 timeout → 先查出口 IP 白名单与 WiFi 认证（2026-11-21 日志）。服务器 `h100:00950754@69.48.159.15:/data/00950754/code/media_code`；两边 `core.fileMode=false`。
