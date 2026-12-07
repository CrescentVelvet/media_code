# media_code 项目长期约定

> 日期明细见 `.workbuddy/memory/YYYY-MM-DD.md`。本文件只留跨会话仍需遵守的结论，后续复审覆盖旧推断。

## U-MVP（2026-12-04）

- `umvp/` 是唯一入口，README 有环境/硬约束/脚本表，EXPERIMENTS.md 有实测数字。官方仓 `~/repos/UMVP`，env **`umvp`**（py3.11+torch2.9.1+cu130+conda CUDA13+gcc12）。**不能 clone mvp env**（torch 2.4.1 vs 2.9.1，CUDA 扩展按 ABI 编；两份 rendering_cuda 有 1660 处差异）。权重 `D:\wheel\umvp\umvp_960x540.pt`。
- 三个硬约束：v 必须是 `group_size*4=16` 倍数；分辨率必须 16 倍数（yaml 的 540 靠 dataset.py:110-112 修正成 544）；相机必须翻 OpenCV 手性（比 OpenGL 高 5.4dB）。
- `frames[*]["w2c"]` 字段名骗人，内容是 c2w（dataset.py:120-121 读进来就求逆）。
- letterbox（保持宽高比）比官方 `cv2.resize` 各向异性拉伸高 3.1dB（严格口径，已排除 padding 刷分）；centercrop 反而更低，说明关键是宽高比不压扁。
- **海思每 case 仅 10 帧，低于模型下界 16，且 10 的因数里没有 4 的倍数，无整数 group_size 可救**，只能按官方 `all_dup` 补帧；对外报数必须写 n_pad，留出评测不代表 16 视角性能。
- 搭建四个坑：WSL 无系统工具链（全走 conda）；`cusparse.h` 在 pip 的 `nvidia/cu13/include` 而 nvcc 只搜 `<env>/include`（`04_link_cuda_headers.sh`）；`datasets` 与 numpy1.26 冲突但官方代码不 import 它；torch 会把 numpy 拉到 2.x 需手动降回。

## MVP 三方对比评测口径（2026-12-04，入口 `mvp/README.md`）

- 主榜：MVP 25.394 / 海思 24.592 / s1_p 22.058（34 例，704² 渲染，10 输入视角自身 PSNR）。MVP−海思 +0.802（胜 23/34），剔除 case6（0.5° 近零基线）后 +1.198。
- **PSNR 口径必须说清是 input 还是 target**。官方 `metric_utils.py` 评 **target（留出视角）**；本主榜评的是**输入视角自身重建**。两者对 group_size 的结论**方向相反**：input 下 gs1>gs2>gs4>gs8 严格单调（gs2→4 ≈ −1.19 dB，8v/10v 两种视角数一致），held-out target 下 gs4 vs gs2 仅 +0.06。
- 原因是 stage-2/3 PROPE attention 按位姿跨视角聚合：gs 越大单视角独有高频被平均掉，未观测视角反而略受益。**不要把这个现象当成 bug**，权重与 group_size 无关（0 missing）、gs=4 等价性自检 mean 0.0015。
- 主榜保留 gs=2（10 视角不被 4 整除所迫），但对外必须标注「这是已观测视角口径的最优档，换官方 gs=4 掉约 1.2 dB」。
- 11_ 路径只能评输入视角（逐视角 patch 生成高斯，没喂的视角没有高斯）；留出视角评测用 `11c_infer_heldout.py` 单独实现。
- 重采样核保留 LANCZOS（25.394）而非官方 cv2（25.090），作为提升点记录，`RESAMPLE=cv2` 可复现官方口径。
- **gs 掉分的机制已定论（主观图 + 量化，2026-12-04 第三轮）**：按 GT 局部梯度分桶才看得出差异集中（Q1 3.17→Q4 6.66，边缘/平坦 2.28×）；**按亮度分桶会误判成均匀，别用**。平滑程度与 ΔPSNR 相关 **r=+0.806**（最糊 4 例 −2.49 vs 最锐档 −0.79）。已排除错位（平移 gain 全 0）、偏移（signed Δ −0.12/255）、空洞（gs4 暗像素 8.3% 反低于 gs2 11.2%）。case33 是唯一平滑反向例（梯度比 1.108×，+0.81 dB），说明 gs 变大是「细节保留 ↔ 噪声抑制」换挡。
- PPT `D:\ppt\20261204-海思vsFineSplatvsMVP对比.pptx` 54 页，源码 `_src\20261204-...`，页序映射与改页铁律见其 DESIGN.md（**slidep 按路径缓存，改页序后再 upsert 会写出空壳页**）。gs 相关页在 index 45–50。
- **PPT 插图铁律**：`<Image style={{width: N}} />` 的 width **不约束高度**，会沿用原图像素高度而被纵向拉伸——必须显式写 `height`（`N*h/w`）。且 DSL 画布 1280×720 但**成品页面实测 960×540 pt**（差 0.75 倍），按 720 算得「刚好」实际已贴死页脚。写回前必须遍历 `<p:pic>` 校验 `h/w` 与原图比例一致、`bottom ≤ 720`、`right ≤ 1280`。单张高 ≤0.5 比例的图不能上下叠两张。**连续页必须共用同一套锚点且配图比例一致**，否则翻页跳；判版式一律读 COM 的 Shape.Left/Top/Width/Height，别用像素统计（会被图片内部内容干扰）。

## FineSplat Stage-1 训练目标（2026-12-01）

- 2026-12-03 用户指定 `D:\dataset\测试数据\海思端侧重建拍摄数据v2` 补充官方/自训效果测试。已纳入 `finesplat/STAGE1_EXECUTION_PLAN.md`：作为34场景业务回归验证集，不替代DL3DV；新增固定6输入+4留出主协议，10输入自重建仅作辅助。相机为外部估计不称GT；重跑官方`train/stage1_224res.pt`，不复用历史e2e抽取权重和输入视角分数。协议适配、manifest和新基线待执行验收，原始目录保持只读。
- 用户最终明确：打通几何重建 Stage-1 从零到一的完整训练链，拥有从零开始训练的能力，为日后更换 backbone 和增训准备。Stage-2 无法落端侧，因此产品只用 Stage-1，Stage-2/e2e 不投入。目标最好几天完成，但不能用官方成品权重短续训替代从零重训。
- 执行顺序：DL3DV 与官方训练数据范围/预处理对齐 → 编写 Stage-1 三段训练脚本 → 与官方配置和实现逐项核对 → 冒烟及H100分段测速、估算总耗时 → 正式训练 → 同协议对比官方效果。唯一已授权的训练配方例外是因OOM可放弃24v和/或32v桶，保留桶及其它超参仍按官方；不自行缩数据、减步数、改backbone或学习率。
- 执行依据 `finesplat/STAGE1_REPRO_AUDIT.md`。公开 MVP/2Xplat 与 FineSplat 三份配置尚不直接兼容；先消除源码/权重接口阻塞，再做分段训练与H100测速。几天是目标，不是已有实测承诺。
- 2026-12-02 三段冒烟后复审见 `finesplat/STAGE1_ALIGNMENT.md` 顶部：仍未通过长训验收。已确认 1-c 部署 gsplat 缺 target 内参渲染梯度、MVP 动态入口预处理不同、1-b 初始化/恢复混用且缺文件会继续随机训练、MVP 到步数只退出内层、1-c 85K 路径误写 8500。头部转换/offset 光线对拍通过只覆盖局部，不等于全模型梯度或训练一致；修复和正式条件 8 卡短跑后再放行。
- 同日 c80c551 后再审覆盖中间“5项全部通过”结论：EMA 恢复后仍被 decay=0 覆盖；evaluate_stage1 读错 summary 层可空指标假通过，重复/旧结果验收失效；24/26/27 作业隐藏失败。三段8卡已有200步产物，清单10347，最近四份评测全失败；仍不放行长训。gsplat 1.4 fork 实际用 fully_fused_projection_fwd，27号检查了另一版本符号，不能据失败断言盲目重编。
- 用户要求把难点与 WorkBuddy 工作方法问题记录并交其执行：`finesplat/STAGE1_EXECUTION_PLAN.md` 新增 W0～W6 交接（冻结→恢复→评测判定→作业判定→真实评测→同轮三段链→周期保存与预算）。保留三段路线；修复与测试一起审查，测试须能检出错误版本。公开代码缺口、跨仓环境问题、自有实现/验收错误分开；源码一致、训练语义等价、最终效果三层分别给证据，不能扩大局部 PASS。
- 2915是旧转换默认 `1K,4K,8K` 三卷子集，官方FineSplat/2Xplat清单10350；格式正确不等于数据覆盖一致。发布衔接点路径210K，跑满yaml245K，必须分开计预算。
- Stage-1 执行总入口 `finesplat/STAGE1_EXECUTION_PLAN.md`（2026-12-02）：1-a/b 每 5K 保存完整恢复 checkpoint 并评测，1-c 保留官方每 1K；默认保留周期及交接成果，不自动删为 best-only。a/b 原生 GT 相机评测，c 对比官方 `train/stage1_224res.pt`，固定协议/fixture；自动评测闭环尚待落地验收。1-b 85K 交接须保持 120K cosine horizon，不能靠改 train_steps 提前停止。e2e 抽取 Stage-1 不作本次主基线。
- Slurm `#SBATCH` 必须先于任何shell命令。17号job原指令位于set后造成资源/日志参数被忽略；不要再记成“集群忽略文件指令”。本机修复后仍须用户push、服务器pull再验证。

### Stage-1 自训曲线结论（2026-12-06，入口 `finesplat/LOCAL_EVAL.md`）

- **PSNR 峰值在 100K（19.951 dB）**：5K 13.98 → 100K +5.97 dB，31/31 场景提升，超均值填充基线（13.45）6.50 dB。100K→105K −0.009、105K→110K −0.016，逐场景胜率掉到 12/31，是**过拟合下降段而非平台期**。
- **指标会打架，选权重必须说明用哪个**：110K 的 LPIPS/SSIM/锐度都比 100K 好，但 PSNR 与 corr 退化。对外说"110K 更好"是错的，说"100K 更好"也需标明按 PSNR。
- **ctx2 从 65K 起单调退化**（12.95→110K 的 12.23，距 13.45 基线 −1.23）；90K 之后连 ctx6 增益也见顶（+6.50→+6.47）。**模型能力整体见顶，不再是"多视角变强、单视角变弱"的权衡**。单目产品不可用总 PSNR。
- `60_make_showcase.py` 的收敛文案判据：末三段 <0.2 dB 要分两路——全正增量才叫"平台期"；有 ≥2 个负值且跌幅扩大要报"触顶回落 + 峰值权重"，并显式区分峰值与末点。只看"<0.2"会把下降写成"平台、边际收益低"，掩盖变差。
- 链路：单份 64 并发约 320–812KB/s，**4 份并行反而退化到 220KB/s，必须串行**；WSL `nohup`/后台进程随会话结束被杀，只能用工具托管的后台任务。
- **曲线已闭合（2026-12-07，训练跑满 120K 结束）**：100K 19.951（峰）→ 105K 19.942 → 110K 19.926 → 115K 19.919（谷）→ 120K 19.922。**交付取 100K**，不是训练终点（差 0.029）。
- ⚠️ **`sha256_partial` 查不出中间块损坏**（只算大小+首尾各 16MB）。115K 曾因此把 corrupted 文件当合格，`torch.load` 报 `PytorchStreamReader failed reading data/15`。**交付前必须跑全量 `sha256sum` 与服务器记录比对**。
- ⚠️ **`| tail` 吞退出码 + "文件存在即已完成"**：`55_eval_local_31.sh` 原来只 echo `EVAL_EXIT` 不 exit，`64` 里 `rc=$?` 永远 0；失败时评测器会写 1301 字节的 `report.json`（`status=failed`），被当成已完成跳过、页面沿用旧阶段、自检还报通过。已修：`exit ${PIPESTATUS[0]}`；判报告改为查 `大小>10000` 且无 `"status": "failed"`。
- **60 号收敛文案判据的最终形态**：不能只看末段符号，要算「当前相对峰值的落差」`drop >= 0.02` → 报触顶回落，并按「跌幅扩大/跌到底转走平」分措辞。此前已两次误报平台期（−0.01/−0.02 那次、+0.003 那次）。
- 58 号 ctx 扫描走的是 `context=N + 完整 target`（官方 held-out），**不受 50 号 tgt 分支"target 当输入"缺陷影响**。
- 空缺：仍未同协议评官方 `stage1_224res.pt`；训练是否在 100K 停需用户定（续跑 EMA 只会继续退化）。

## da3_human / splatanything 当前路线（2026-11-25）

- 唯一入口 `da3_human/EXPERIMENT_PLAN.md` 顶部。当前评审允许原版 SA 人物域增训小试，不承诺消除重影；先严格 3 source + ≥2 target、保持原表示/推理，学生属性与几何教师适配置于独立臂。数据按身份/sequence：5～10 身份只冒烟，30～50 训练 + 5 验证 + 10 测试身份判别，正向后才扩 200～500。通用 H/G 同预算，从官方权重独立开始。
- 历史 N0～N2：修复几何测量 → SA 原生 P0 / ZipSplat FF 同协议头部对照 → 人物域适配小试。三图指不同机位三张人像；DA3 是历史基线。
- **N0 测量契约与本轮 N1 已完成，N2 冻结**。正式 `five_view_rigid_v28/geometry_audit_v2.json`：官方 GSN pose-align=0.9428013563、spacing=1.4887673855、总教师倍率=1.4036118984；五视角 hash、Depth 类型、K、刚体相机与坐标往返通过。测量通过≠几何/属性分支裁决。
- GT 按 manifest 文件路径/hash 对齐：id20→000021，id24→000025，id30→000031，id34→000035，id38→000039。旧 F3 错帧与强结论停用。
- **Blender Depth pass 是轴向 Z**，已用斜视/主点偏移探针验证，不做射线距离除法。ED 是 alpha 归一化的轴向 Z 期望，须配 alpha 与局部 p90。
- 官方 `forward()` 浅拷贝 geometry：PLY、未融合点云、导出相机使用 GSN 后量；`depth/*.npy` 是 GSN 前教师深度，不能共用尺度。过滤/voxel merge 后 PLY 不能按 3×756² 固定点序切片。
- source-only 相机对定义 `X_model=s R X_pkg+T`；正确相机 `R_model=R R_pkg`、`C_model=s R C_pkg+T`；PLY/ED 回米制为 `X_pkg=R.T@(X_model-T)/s`、深度 `/s`。融合前 lifting 的米制深度=`raw_teacher*total_depth_factor/spacing_factor`。`[sR|T]` 不是合法刚体相机。
- 导出相机与刚体 Sim(3) 最大差约 1.02e-7；源视角 RGB 对拍 21.3～24.4dB。五帧 look-at 目标在 prior=C@R_manifest@C 下距主点≤0.0004055px，raw manifest 不通过；官方 K=fx/fy 1050、cx/cy 377.5。target34 左 eye/brow 排除；source38 鼻翼/眼眉按遮挡/误检 QA 排除。
- 五视角诊断：原始紧脸 ED MAE target24/34=6.62/8.07mm；source38 鼻尖融合前/后 MAE=9.96/30.41mm、p90=13.52/66.45mm，平滑子集融合后=16.99/26.35mm。旧鼻翼 218.72mm 为 ROI 污染，不引用。source-only 教师尺度=0.9338547（可见性筛选紧脸）。行向量 model→pkg 必须 `(points-T)@R/s`；旧 `@R.T` 导致表面样本为 0，修复后恢复约 1.0～1.4 万点/视角。无 FBX 时表面最近距离不是独立网格或可见性真值。
- N0 要分 raw/source-only 单一尺度/每视角 oracle，报鼻尖、鼻翼、眼周 p90 和 alpha/轮廓；target 不拟合、不选参。无原始 FBX 时，深度反投影只能称“深度图派生表面”。
- **P0～P3/F1 已结束**：source 增益不迁移到独立 target；静态真人 target 仍碎裂，撤回“静态无害/微动主因”。F1-B 触顶只证明约束活跃。FLAME 本轮拟合不过门，不绑定高斯；不追加 P3/F1/SHARP，不用 P3 作伪 GT，不拼两模型 PLY。
- Zip FF 是真人 RGB-only 覆盖基线（v18 两身份四 target）；Rosemary v27 主口径 SA pose 紧脸 ED 更低，真实身份均无独立深度。TokenBA 单列测试时优化。下一轮按总计划用固定 target 做真实三图/五图对照，检验额外视角能否改善鼻部，再决定 DensiTok 式补全投入。五图仅供离线诊断，产品仍为三图。
- 四包三图机位与鼻形对照已完成（`pose_nose_20261123`）：Pi3X 保留为独立机位检查，DP2 保留为深度诊断；合成 source 真值校准与原尺度分栏，真人仅报外观/覆盖。SA 教师继续使用，优先按来源追踪双影。29/30 号脚本与 SA EXPERIMENTS 记录输入、指标和口径。
- 人脸 ROI 必须逐视角目检（008 后脑勺、009 玩偶误检）；FaceMesh 原生窄带，必要时多尺度。human_fbx_gt 正确转换 `R'=C R C`、t 不变；旧生成器乘反，历史包须验证，不能凭当前生成器代码定版本。
- 原理/排错 `splatanything/NOTES.md`；结论 `EXPERIMENTS.md`；命令 `README_wsl.md`；图 `FIGURES.md`。DA3 必读 `da3_human/ERRATA.md`。

## 工程纪律与 D 盘落点

- 中文 `<项目名>: <简短描述>`，默认一行，完成即提交；只 add 具体文件并核对 staged diff。AI 不 push、不改远端；动手前读 AGENTS.md，WSL 训练前读 README_wsl.md。
- **代码只在本机 `C:\code\media_code` 改、只在本机 commit**（2026-11-28 定，取消「允许 AI 在服务器落点 commit」）。峰哥手动 push → 服务器手动 `git pull` 后只运行，不在服务器改代码。
- **脚本落点判定**：通用训练脚本放各自 `<algo>/`；只在蓝区 H100 跑的（sbatch/queue/保活/8 卡 DDP/集群路径）放 `canada_h100/`。两边都要时训练主体留算法目录，`canada_h100/` 只放提交入口薄壳，不复制训练代码。例外：`canada_h100/12_sa_train.py` 是早期 H100 专用训练本体，**不迁移**；此后新训练脚本一律进算法目录。
- 主落点 `C:\code\media_code`；服务器 `h100:00950754@69.48.159.15:/data/00950754/code/media_code`。memory 只在本机写；两边 `core.fileMode=false`。
- 删除先判 `is_symlink()`，临时文件备份搬移。只入可复用脚本/规格文档，产物与一次性脚本不入库；JSON 显式 UTF-8/LF。
- 海思 DA3 默认直接写样例目录：原版 `depthanything3.ply`、采集位姿 `depthanything3_cameras.ply`，配套相机/摘要在同名子目录；不再默认生成实验副本后再复制。诊断归档须显式保存，回放不混用原生/输入世界坐标。
- 动 D 盘前读 `D:\ppt\README.md` 和 AGENTS.md §15。成品 `D:\ppt\YYYYMMDD-标题.pptx`，源码 `_src\同名前缀\`，配图 `figures\<项目>\`，实验产物 `D:\output\results\<algo>_results\`；slide 只用相对 `assets/`。

## 其它项目已定论

- **structsplat**：GT 手性破缺是 90° 残差真因，允许反射 10.65→16.47dB；官方 2 图最佳。target 先报 alpha>0.5 覆盖率；瓶颈为覆盖、低 alpha 晕圈、几何外推与分辨率上限，核心 alpha>0.95 下曝光正常。排查顺序见 `structsplat/EXPERIMENTS.md`。
- **da3_human**：正式口径 3DGS EWA + 官方完整导出；2DGS 终止，法向 oracle 更差。前馈高斯宜作稀疏点云 init + densify，不宜整套灌入。
- **som_human 手部**：重建过平滑与两态几何冲突分开；SOM 和可微位姿精炼已证伪；按姿态分段并换运动信息来源（MANO/MHR/关键点/光流）。HiMoR 未实测，不能外推“学习方法都无效”。
- `deformable_human/BACKLOG.md` 管 A～J；`vggt_human` 三文档及 `DESIGN_face_pipeline.md` 先读；`figkit/SPEC.md` 管 PPT 规格；`tools_99/` 路径按 media_code cwd 解析，主体居中先跑 99k。
- Remy 标准包=`transforms.json + image/*.heic + pcd.ply`，`w2c=inv(M@diag(1,-1,-1,1))`，入口 `som_human/01_convert_capture.sh`。

## 环境与服务

- WSL2：RTX 3090 24GB，54GiB RAM/128GiB swap；conda 独立 env。网络会漂移先 curl 复测；国内源优先，境外必要时经 10808，国内源 no_proxy。
- colmap env 须 `openimageio=3.1`，4.x mapper 输出目录先建；直调二进制需 env lib 的 LD_LIBRARY_PATH。
- H100 ping 通而 22 timeout 优先查出口 IP 白名单及 WiFi 认证，详见 2026-11-21 日志。
