# media_code
Code used for work in the blue zone.
- ♠️♥️♣️♦️
- 🌈🔥💧☄️❄️⚡🫧💦⛈️
- 👑🏆🥇🥈🥉🎯🔮♨️🎡🚨⚜️
- ✨🌟🎃👓🚀🧨🎈⛩️🧣🎗️🎀👠
- 💎📀🪙💵💡🍉🔍💥🧪
- ❓❗⁉️⭕❌✅♻️
- ⛔⚠️☢️😍🥰😭

## 跨项目台账
- [`figkit/SPEC.md`](figkit/SPEC.md) — **PPT 配图规格 + 排版库**（v1，2026-11-13）：1920×1080 满版画布、固定栅格与字号阶梯、方法身份色、双栏对照页组件、口径纪律与 PIL 排版坑。**画汇报图前先读**，`import figlib` 直接用，别再各写一套。
- [`HAND_MOTION_LEDGER.md`](HAND_MOTION_LEDGER.md) — **抬手/微动导致重建模糊：跨项目路线台账**。把"糊"拆成 L0~L5 五层，逐条记录 deformable_human / som_human / flame_human / vggt_human / 4danyone / flux_human / pdfgs_human 的假设、实测、死点与**重试条件**，附已证伪清单（10 条）与评估口径纪律。**开新运动/细节路线前必看**，避免换名重试同一假设。

## 集群运维
- [`canada_h100/`](canada_h100/) — **H100 集群（ca-uae 迪拜，`ssh 加研H100服务器`）专用脚本**：建个人 conda 环境、环境体检、8 卡保活占卡 + 链式续期、显卡实时监控、存储三层策略。只放「这台机器本身」的知识（分区/隐藏队列/登录节点无 GPU），**具体算法复现脚本放各自算法目录**。See its [README](canada_h100/README.md).
- [`dubai_h100/`](dubai_h100/) — **蓝区 H100（迪拜）经温哥华 VPS 跳板的连接与使用**（`ssh hq_h100`，账号 `hq_gsced_sc_qm54ret4`，2026-12-24 起）：跳板机与密钥配置、Slurm 分区与机器信息、排错表；**这台机器的新脚本放这里**。See its [README](dubai_h100/README.md).

## Algorithms
- [`instantgs/`](instantgs/) — InstantGS 手机端以 [InstantGS Studio](instantgs/InstantGS-Studio/README.md) 为开发入口，支持 Kirin 9050 上的 Vulkan 训练与 SH3 查看。另见 [PC 端复现](instantgs/README_wsl.md)。
- [`depth_pro_2/`](depth_pro_2/) — Apple Depth Pro 2 H+ 三帧联合深度、已知相机 PCD/splat/PCD depth 视频、SfM 单位标定及未截断跨帧一致性评估。⚠️ 权重限非商业科研。See its [README](depth_pro_2/README.md).
- [`zipsplat/`](zipsplat/) — ZipSplat 无位姿多图前馈 3DGS + TokenBA：504px 真实图像权重、PLY/预测相机导出、佳佳抱枕输入与独立留出评测。⚠️ 权重 CC BY-NC 4.0 非商用。See its [README](zipsplat/README.md).
- [`finesplat/`](finesplat/) — FineSplat (arXiv 2610.25011) 4×4 细 patch + 双分组局部性前馈 3DGS：官方 EMA 权重的位姿-free 推理（PLY/相机/渲染/指标）、留出视角评测、贡献度剪枝、**论文数字 ↔ 代码配置逐条静态审计**（30 项，含「每高斯 23 维而非笔记写的 27 维」这处纠错）、**推理口径消融**（Stage-1 纯前馈 / Stage-2 4 步精修 / EPA 位姿对齐 / 位姿给定与扰动）。本机实测 224²/6v：自一致 26.79 dB、剪枝后 26.72、未参与训练的 8 视角 22.00、再开 EPA 23.83；精修 4 步只值 +0.33 dB 且几乎不增耗时，EPA +1.83 dB 但要用 target 图。代码 MIT。See its [README](finesplat/README.md)、[NOTES](finesplat/NOTES.md)。
- [`triposplat/`](triposplat/) — one-click TripoSplat image→3D-Gaussian inference. See its [README](triposplat/README.md).
- [`trellis-2/`](trellis-2/) — one-click TRELLIS.2 image→3D (4B) inference: GLB + PBR turntable video. See its [README](trellis-2/README.md).
- [`hunyuan3d_2_1/`](hunyuan3d_2_1/) — one-click Hunyuan3D-2.1 图生 3D：单图（shape-v2-1 3.3B）或**多视图**（2mv，front/back/left/right 任意子集）→ PBR 纹理 GLB。shape/paint 两段顺序加载，峰值 ~21 GB，单卡 24 GB 可跑。⚠️ 腾讯混元**非商用**协议。See its [README](hunyuan3d_2_1/README.md).
- [`vggt-omega/`](vggt-omega/) — one-click VGGT-Omega feed-forward scene reconstruction (cameras + depth → point cloud). See its [README](vggt-omega/README.md).
- [`vggt_human/`](vggt_human/) — VGGT-Omega feed-forward recon (poses+depth→point cloud) → COLMAP → original 3DGS training: combines fast feed-forward init with optimization-based quality. See its [README](vggt_human/README.md).
- [`hunyuanvideo-1.5/`](hunyuanvideo-1.5/) — one-click HunyuanVideo-1.5 video generation: T2V/I2V inference **and** fine-tuning on your own dataset. See its [README](hunyuanvideo-1.5/README.md).
- [`hypir/`](hypir/) — one-click HYPIR image restoration/super-resolution: inference, dataset construction, **and** LoRA training on your own images. See its [README](hypir/README.md).
- [`osediff/`](osediff/) — one-click OSEDiff (NeurIPS 2024) one-step diffusion real-world image super-resolution: x4 SR + face restoration inference **and** LoRA fine-tuning (VSD+LPIPS). Single-card 24 GB trainable. See its [README](osediff/README.md).
- [`qwen3vl/`](qwen3vl/) — one-click Qwen3-VL image-to-text (图生文) batch inference: VLM captioning / VQA over a folder of images → per-image `.txt`. See its [README](qwen3vl/README.md).
- [`vlm_bridge/`](vlm_bridge/) — VLM API bridge for the vision-less coding model (GLM-5.3): `ask_vlm.py` sends an image (≤4) to Qwen3.8-Max (OpenAI-compatible, stdlib-only) and returns the answer as text. See its [README](vlm_bridge/README.md).
- [`flux1/`](flux1/) — one-click FLUX.1 text-to-image (文生图) batch inference: prompts (single or per-line file) → PNGs via diffusers `FluxPipeline` (schnell default; dev gated). See its [README](flux1/README.md).
- [`flux2/`](flux2/) — one-click FLUX.2 text-to-image **and** image editing/multi-reference: prompts (+optional ref images) → PNGs via diffusers `Flux2Pipeline`/`Flux2KleinPipeline` (klein-9B default, 4-step distilled; dev 32B/Mistral3 for max quality). See its [README](flux2/README.md).
- [`face_crop/`](face_crop/) — one-click batch face detection & cropping (MediaPipe BlazeFace): multi-face per image → `<stem>_faceN.jpg` sorted left-to-right, resumable CSV log. See its [README](face_crop/README.md).
- [`retouchformer/`](retouchformer/) — one-click RetouchFormer (AAAI 2024) face retouching batch inference: folder of face images → retouched 512×512 PNGs (GPEN + VRT selective self-attention, single forward; Baidu-only weights). See its [README](retouchformer/README.md).
- [`wan22/`](wan22/) — one-click Wan2.2-TI2V-5B (DiffSynth-Studio) text/image-to-video generation: T2V/I2V inference **and** LoRA fine-tuning on your own video dataset. See its [README](wan22/README.md).
- [`wan22_rotate/`](wan22_rotate/) — orbit images → 360° rotation video: SAM 3D Body picks the front-facing image & segments the person (white bg) → Wan2.2 I2V + LoRA generates a 360° rotation video. See its [README](wan22_rotate/README.md).
- [`pdfgs_human/`](pdfgs_human/) — real orbit photos → robust human 3D-Gaussian recon: SAM2 segments all views (white bg) → Pi3 pose + COLMAP → PDF-GS (CVPR 2026 Findings) progressive distractor filtering solves body micro-motion (breathing/hair/clothing). See its [README](pdfgs_human/README.md).
- [`wan_animate_2/`](wan_animate_2/) — one-click Wan-Animate-2 end-to-end character animation: reference image + driving video + prompt → animated video (Base 40-step & Distillation 10-step; multi-GPU sp/sharding auto-patched). See its [README](wan_animate_2/README.md).
- [`pi3_3dgs/`](pi3_3dgs/) — video → 3D reconstruction: Pi3 (π³, ICLR 2026) feed-forward pose+point estimation → COLMAP export → 2D Gaussian Splatting (SIGGRAPH 2024) training + mesh. See its [README](pi3_3dgs/README.md).
- [`minimax_h3/`](minimax_h3/) — one-click MiniMax-H3 (H3-Base 768p) omni-modal video+audio reproduction via SGLang Diffusion: serve T2VA/FL2VA/Ref2VA + reproduce the three official 768p cases. See its [README](minimax_h3/README.md).
- [`eva_gaussian/`](eva_gaussian/) — one-click EVA-Gaussian human novel view synthesis: stereo depth estimation → 3D Gaussian prediction → feature splatting + refinement, two-stage training (depthnet pretrain → full EVA-Gaussian) on THuman2.0/THumansit. See its [README](eva_gaussian/README.md).
- [`world_r1/`](world_r1/) — World-R1 (ICML 2026): Flow-GRPO RL post-training of Wan2.1-T2V with 3D constraints (Depth Anything 3 reconstruction + camera trajectory alignment + Qwen3-VL meta-view) + HPSv2 aesthetic reward. Camera-aware noise wrap + periodic dynamic training. See its [README](world_r1/README.md).
- [`flux_human/`](flux_human/) — 图像生成解决人体微动三维重建模糊：SAM 3D Body 抽 SMPL + 骨骼深度图 → Flux1-dev ControlNet(depth) 生成多视角静止图像 → 无模糊重建（3DGS/NeuS 重建 + 评估为待办；视频生成扩展预留）。See its [README](flux_human/README.md).
- [`artifixer/`](artifixer/) — one-click ArtiFixer (SIGGRAPH 2026) 3D reconstruction enhancement: COLMAP/DL3DV → 3DGRUT sparse recon → ArtiFixer diffusion correction → ArtiFixer3D distillation → ArtiFixer3D+ re-correction. 1.3B variant (fits on single 80 GB A100). See its [README](artifixer/README.md).
- [`4danyone/`](4danyone/) — one-click 4DAnyone (ant-research) monocular video → synchronized multi-view target videos (for 4DGS recon): GVHMR motion recovery → Wan2.2 generator renders N target views. ⚠️ needs ~43 GiB VRAM (server-only, ≥48 GB GPU). See its [README](4danyone/README.md).
- [`sharp/`](sharp/) — one-click Apple SHARP (ICLR 2026) single-image → 3D Gaussian splats (feed-forward, metric scale) + orbit-trajectory video. WSL guide with Xunlei download links in [README_wsl.md](sharp/README_wsl.md). ⚠️ inference only (no training code); model license is research-only.
- [`deformable_human/`](deformable_human/) — 单目视频人体重建去模糊/重影：canonical 高斯 + 形变 MLP（Deformable-3D-Gaussians，vanilla baseline 先行）→ Phase 2 MHR 3DMM 锚定。WSL 主线，env clone 自 vggt_human，Stage A 复用 vggt_human/deformable_gaussians 脚本（文件做接口）。See its [README](deformable_human/README.md).
- [`gavs/`](gavs/) — GaVS (SIGGRAPH 2025) 3D grounded 视频稳像：GLOMAP 位姿 + 逐帧前馈局部 3DGS（Flash3D/UniDepth）+ 平滑位姿渲染，测试时 3 epoch 微调免裁剪。WSL 指南含迅雷下载链接 [README_wsl.md](gavs/README_wsl.md)。
- [`tools_99/`](tools_99/) — 重建产物工具集（2026-10-15 从 `vggt_human/` 迁出，`git mv` 保留历史）：PLY↔MP4 双向封装收尾（99a~99f）、Remy 采集包轨迹图体检（99g）、全仓 Python 3.10 语法自查（99h）、采集包主体居中 → 相机参数（99k）。See its [README](tools_99/README.md).
- [`flashworld/`](flashworld/) — FlashWorld (ICLR 2026 Oral) 单图/文本 → 3DGS：3D-oriented 多视图扩散，4 步去噪直接回归高斯（Wan2.2-TI2V-5B 基座）。本仓补了官方缺的「Python 版相机轨迹 + 输入 json 生成」。⚠️ 官方只支持单图（不支持多图）；代码 CC BY-NC-SA 4.0 仅学术用途。See its [README](flashworld/README.md)、WSL 指南 [README_wsl.md](flashworld/README_wsl.md)。
- [`gen3r/`](gen3r/) — Gen3R (arXiv 2601.04090, 浙大+字节) 单图/双图 → 3D 场景：VGGT 几何 latent 与 Wan2.1-Fun 外观 latent 联合去噪，一次前向出 49 帧视频 + 相机位姿 + 深度 + 全局点云（**不产 Gaussian**）。本仓补了「点云+相机+视频 → COLMAP 场景 → 3DGS 训练」的桥（`03_to_colmap.sh`）。See its [README](gen3r/README.md)、WSL 指南 [README_wsl.md](gen3r/README_wsl.md)、原理与接法 [NOTES](gen3r/NOTES.md)。
- [`flash_human/`](flash_human/) — 前馈人像重建(FlashWorld 配方×本地资产):高精度 FBX 人物模型 → Blender GT 数据工厂(球形 Fibonacci 多视角渲染 RGB+深度+法线+相机,`01_render_gt.py`,Blender 5.2 EEVEE)→ 绕开 per-scene 光度优化 L5 平滑天花板的前馈监督训练路线。See its [EXPERIMENT_PLAN](flash_human/EXPERIMENT_PLAN.md)、[EXPERIMENTS](flash_human/EXPERIMENTS.md)。
- [`qwen_image_2_1/`](qwen_image_2_1/) — Qwen-Image-2.1（7B DiT + Qwen3-VL 8B + RGBA VAE）统一文生图/图像编辑：t2i / 多参考图编辑（≤10 张）/ 原生 RGBA 透明图。纯 diffusers 推理（git 版 `QwenImage21Pipeline`），3090 24G 靠 cpu_offload 跑。⚠️ Qwen Research License 非商用。See its [README](qwen_image_2_1/README.md)、WSL 指南 [README_wsl.md](qwen_image_2_1/README_wsl.md)。
- [`idol/`](idol/) — Idol（speridlabs, Apache-2.0）单图 → 3DGS 物体模型：BiRefNet 抠图 + DINOv3 ViT-H+/16 与 FLUX.2 VAE 双路条件 → 370M DiT 流匹配 → 八叉树锚点 + 高斯解码，一次前向出标准 `.ply`（32k~1M 高斯）。3090 实测 40 s/张、峰值 9.46 GB。权重与 wheel 全部落 `D:\wheel`，可完全离线复用。See its [README](idol/README.md)、实验记录 [EXPERIMENTS](idol/EXPERIMENTS.md)。
