# Depth Pro 2 出图台账

记录 `D:/ppt/figures/depth_pro_2/` 中汇报素材的来源与再生成方式。实验结果以 `D:/output/results/depth_pro_2_results/` 为准；本目录仅改变展示，不改变深度、相机或 PLY。本页另含无需 PPT 的几何诊断图。

## 2026-11-28 — 多图融合复盘 deck（`20261128-DepthPro2多图融合复盘.pptx`，15 页）

- 新配图工程 `D:/ppt/figures/depth_pro_2_posefusion/`，出图脚本 `_build/make_figs.py`（图表，matplotlib + msyh）、`_build/make_tsdf_zoom.py`（2×2 放大裁剪）、`_build/make_selfview_matrix.py`（四臂 × 自视角/跨视角 2×4 矩阵）、`_build/make_novel_view.py`（十帧之外的新机位）、`_build/make_colour_source_test.py`（原色 vs 统一取色）。成品 15 张，全部由 `case1_nopose_recentered/depth_pro_2/` 的导出深度、manifest 位姿与 `depth_pro_2_pointcloud/` 的 PLY 渲染，无调色/修补。
- **自视角陷阱三图（本轮新增，应「第 9 页看着 A 最好」复核）**：`f13_self_vs_cross.png` 2×4 矩阵，同格给渲染深度中位与高频斑驳；`f15_novel_view.png` 用 frame05 位姿绕世界竖直轴 +25° 合成十帧都不覆盖的新机位，A 覆盖 34% 且裂成多个副本、B 69% 仍是同一玩偶；`f14_colour_source_test.png` 把颜色统一从 frame00 取样后 A/B 斑驳 14.7/22.5 → 3.2/3.3，证明斑来自十层曝光差而非几何。数值落在 `numbers_selfview.json` / `numbers_colour_test.json`。
- 关键图口径：`f10_cover.png` 同一份 frame 00 深度投回自己（覆盖 100%）与投到 frame 05（21%）；`f2_crossview.png` 加逐帧尺度列（68%）；`f5/f6/f11` 为 `scales.json`、`consistency.json`（90 有序对）与新增 `scales_t1.json` 的读数；`f3_arms.png` 四臂同 frame 00 视角；`f4/f12` 为 TSDF 与滤波在腹部、桌边的同区域放大。
- 页序（15 页）：封面、自视角判据、实验设置、两个根因、联合 vs 独立反证、逐帧 λ 修复、prior vs SfM、四臂、**自视角陷阱（新机位证伪）**、TSDF 机理、五轮调试、远景幻觉、交付口径、结论。deck 的 `DESIGN.md` 与 `slides/` 在 `D:/ppt/_src/20261128-DepthPro2多图融合复盘/`。
- 新增数据：`depth_t1/`（10 次 T=1 独立前向）与 `inference_t1.json`、`scales_t1.json`（T=1 λ 离散 28.8%，T=10 9.9%）。提交 `902ad2c`；15 页改版见 `bdbd4d4` 之后的自视角陷阱提交。

## 2026-11-28 — 路线判断 / 竞品动态两页与 54 页 PPT

- **P47 路线对照图**：`assets/sequence_routes_ab.png`（1740×700，PIL 自绘，deck 暗色板，msyh 字体；✓/✗ 在 msyh 中缺字形，用 √/×）。路线 A 不推荐 / 路线 B 推荐的四步流程。
- **P48 共视透明度机制图**：`assets/sequence_covis_opacity.png`（1740×640，同法自绘）。左：10 相机共视示意（静止人物全共视、运动人物两个虚影位姿）；右：透明度累积条（α≈1 不透明 / α≈0.1 虚影）。注意 PIL 文字均为绝对坐标排版，改文案后需重新目检是否重叠/出画布（本轮修过一次标签碰撞与条末端数值被裁）。
- 页序：P45 CloudCompare 复核，P46 判断，P47 路线，P48 竞品动态，P49 猴子、P50 鸵鸟，P51–54 SA；共 **54 页**。构建/验收命令不变（见下），脚本页数与新页断言已同步。PowerPoint 只读导出 `_build/final_render_sequence_54/`。
- 下述 11-28（CloudCompare 复核）与 11-25 各条目中的页数与页序均被本页取代，其余内容不变。

## 2026-11-28 — CloudCompare 复核页与 52 页 PPT

- **P45 新增**：峰哥实测截图 `assets/cloudcompare_all82_fused.jpg`（1920×852，来自 `human_sequence_82/pcd/` 82 份全点 PLY 直接叠加），等比按高度适配居中。结论：静态场景同样错层，错误来源 = 人物微动 + 逐帧外参/深度系统性不一致。
- 页序：P41 CloudCompare，P42–44 不变，P45 新增，P46 判断，P47 猴子、P48 鸵鸟，P49–52 SA；共 **52 页**，页脚 `NN / 52`。构建/验收命令与 11-25 相同（见下），脚本已同步页数与新页断言。PowerPoint 只读导出 `_build/final_render_sequence_52/`。
- 下述 11-25 各条目中的「51 页」「P45 判断」「P46–47 猴鸵」「P48–51 SA」均被本页页序取代，其余内容（视频、对照、验收口径）不变。

## 2026-11-25 — 连续机位四页与 51 页 PPT

- **P42 RGB／全场景深度、P43 局部邻域 PCD Splat／PCD Depth**：视频来自 `human_sequence_82/`，各 82 帧、12fps、2304×1574；海报是真实中间帧。每页说明模型不接收外参、点圆盘不是训练 3DGS、预览抽样与全点 PLY 的区别。无采集时间戳，12fps 只作浏览。
- **P44 同深度三帧／全 82 帧对照**：固定目标相机 41，图片为 `three_vs_82/{three,dense}_{splat,pcd_depth}.png`；全弧直接叠加的重影更明显，不隐藏失败。**P45 实测判断**使用 `previews/000010_*`、`000070_*`，区分短基线观测连接与未解决的动态／遮挡错层。相邻 Z 指标无可见性筛选，不能作几何精度或融合成功证据。
- 页序为 P41 CloudCompare，P42–45 本轮四页，P46 猴子、P47 鸵鸟，P48–51 SA。P41 真实截图是 `assets/cloudcompare_original.jpg`，尺寸 **2560×1372**；旧录屏缺失，不拿新视频替代。原损坏 47 页备份保留，但构建输入只用可打开的恢复包 `D:/output/_backup/depth_pro_2_before_continuous_sequence_recovered_47_20261125.pptx`。
- `build_sequence_results_ppt.py` 固定从上述 47 页输入构建，先修正 P41 原比例和越界说明，再插入四页，统一页脚，并恢复四段旧 MP4。最终共 **51 页 / 6 段 MP4**，内嵌字节与源文件一致；不要在 51 页结果上重复运行插入。
- `verify_sequence_results_ppt.py` 核对 82 帧推理、82 份 PLY 顶点数、融合 PLY 哈希与 145,096,704 点、两段视频完整解码、全部 XML、页脚／页序、六段视频字节和 P41 静态图片比例。仅支持 `FFMPEG_PATH` 时用完整 null-sink 解码，不要求额外下载 ffprobe。PowerPoint COM 实际打开并导出 `_build/final_render_sequence_51/Slide1.PNG～Slide51.PNG`，目检 P41–47。报告为 `human_sequence_82/ppt_validation.json`；唯一 warning 是旧 CloudCompare 录屏未恢复。

Windows 重建（需有 `python-pptx`、Pillow 的解释器；海报默认复用，`GENERATE_POSTERS=1` 时才需 FFmpeg）：

```powershell
$env:RESULTS_DIR = "D:\output\results\depth_pro_2_results"
$env:ASSET_DIR = "D:\ppt\_src\20261123-DepthPro2算法实验与SA管线分析\assets"
$env:PPTX_INPUT = "D:\output\_backup\depth_pro_2_before_continuous_sequence_recovered_47_20261125.pptx"
$env:PPTX_PATH = "D:\ppt\20261123-DepthPro2算法实验与SA管线分析.pptx"
python C:\code\media_code\depth_pro_2\build_sequence_results_ppt.py
```

WSL 文件级验收（临时 PPT 依赖可用 `pip --target /home/velvet/.cache/dp2_ppt_validate python-pptx lxml` 安装，不改推理环境）：

```bash
cd /mnt/c/code/media_code
export RESULTS_DIR=/mnt/d/output/results/depth_pro_2_results
export ASSET_DIR="/mnt/d/ppt/_src/20261123-DepthPro2算法实验与SA管线分析/assets"
export PPTX_PATH="/mnt/d/ppt/20261123-DepthPro2算法实验与SA管线分析.pptx"
export EXPECT_MEDIA_REPAIRED=1
export FFMPEG_PATH=/home/velvet/miniconda3/envs/sharp/lib/python3.13/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
PYTHONPATH=/home/velvet/.cache/dp2_ppt_validate \
  ~/miniconda3/envs/sharp/bin/python -B depth_pro_2/verify_sequence_results_ppt.py
```

## 2026-11-25 — 三帧外参接口与同深度后处理复核

- `depth_pro_2/audit_pose_conditioning.py` / `03b_audit_pose.sh`：读取用户指定三图包的 `transforms.json` 和 RGB，验证与旧 manifest 一致、原全点 PLY 可复现。官方 H+ 无外参输入；本实验仅在深度输出后应用 c2w。
- `D:/output/results/depth_pro_2_results/human/pose_conditioned/side_by_side/target_{00,01,02}.jpg`：目标 RGB / 故意忽略外参 / 正确外参。`fused_pose_comparison.jpg` 为同深度的中间机位对照；不是新模型推理结果，不放入既有 46 页 PPT（用户本轮未要求改版）。
- 数字与契约见 `pose_audit.json`、`supplied_poses_world_metrics.json` 和 `identity_extrinsics_counterfactual_metrics.json`；无 ICP、逐帧尺度或新几何监督。预览 PLY 为每 8 像素取 1 点，完整点云仍为原 `pcd/`、`fused_no_registration.ply`。

## 2026-11-24 — 整段视频两页与 46 页 PPT

- **P41 猴子、P42 鸵鸟**：分别嵌入 `video_7ef19637/rgb_depth_comparison.mp4` 与 `video_a964d156/rgb_depth_comparison.mp4`，均为原 RGB／全场景深度两栏；封面 `assets/{scene}_rgb_depth_poster.png` 来自各自首帧，不使用点云或近景第三栏。
- `build_video_results_ppt.py` 必须从已验收 44 页备份构建；两页先临时追加，再统一移除追加块、按顺序插入 SA 前，避免连续同锚点倒序或重复 slide 关系。保存后检查 ZIP 唯一条目与 46 个唯一页面关系。
- `verify_video_results_ppt.py` 在临时包还原旧页序、页脚并剔除新增页关系及媒体，复用 42/44 页验收；再检查新视频字节、封面、播放 timing 和页脚。最终 **46 页 / 90 图片源 / 4 视频 / 8 PLY / 零警告**。
- PowerPoint 只读导出 `_build/final_render_video_results/`；新增两页说明区在视频下方，不能越出画布。SA 顺延 P43–46。原始视频 SHA-256 猴子 `e2e217fb...08477`、鸵鸟 `ef1a89ca...e082`，PPT 内嵌字节一致。

## 2026-11-24 — 独立单帧 PCD 对照与 44 页 PPT

- 两组 `single_frame/own_camera_splat_depth/` 各有三帧 splat/PCD depth、相机 JSON 与全点审计；正式素材为 `assets/{scene}_single_{00..02}_{splat,pcd_depth}.png`，与实际渲染 SHA-256 一致。单帧推理与相机口径见 `README_wsl.md`、`EXPERIMENTS.md`。
- `build_single_frame_splat_depth_ppt.py` 必须从已验收 42 页备份生成，不能在 44 页上重复插入。新页为 **P14 佳佳抱枕、P31 路由器**，各位于该组三视角 10 万点投影之后；每页六张原比例图与可编辑说明，保留全部既有媒体/链接。
- `verify_single_frame_splat_depth_ppt.py` 还原临时 42 页顺序并复用原 42 页验收，再核对新增 12 图、独立 T=1 审计、源深度与页脚。最终 **44 页 / 88 图片源 / 2 视频 / 8 PLY / 零警告**。它复用 `verify_full_view_splat_depth_ppt.py` 的 SciPy 相机检查，在 Windows 下把 `PYTHONPATH` 指向同时含 PPT 依赖与 SciPy 的环境运行，不改变 PPT 内 `D:/` PLY 链接。
- 只读 PowerPoint 导出 `_build/final_render_single_frame/Slide1.PNG～Slide44.PNG`；P14/P31 实际目检通过，P9/P24 视频未重嵌或重编码。完成编辑与保存后不再由旧预览实例回写。

- `render_full_view_splat_depth.py`：两组各九视角、每视角 splat/depth，全部有效点不抽样；输出在两组 `view_splat_depth_full_9views/`。PPT 素材为 `assets/{scene}_full_{view}_{kind}.png`，共 36 张，与实际渲染 SHA-256 一致。
- `build_full_view_splat_depth_ppt.py`：从 24 页输入生成 42 页，每组九页分别插到该组 10 万点页面后。每添加一页立即移动 XML 页序元素；不重命名 slide part、不做末次文件名重排。`verify_full_view_splat_depth_ppt.py` 验证 76 个图片源、2 视频、8 PLY、相机、点数与源哈希。
- 完整构建顺序：先从 18 页备份运行 `build_view_splat_depth_ppt.py` 得 24 页，再以该文件作为 `PPTX_INPUT` 运行全点构建；不要在 42 页结果上重复插入。P9/P24 视频和 P10/P25 PLY 在最终页序确定后重嵌。`_build/render_delivery.py` 只读导出 42 页，不再经编辑器保存。
- 最终新增 P15–23 佳佳、P30–38 路由器；P39–42 保留 SA 与结论。覆盖率、抽样与虚拟相机均逐页标注，外插不作为采集真值。

WSL 渲染：

```bash
cd /mnt/c/code/media_code
for SCENE in human router; do
  env SCENE_DIR=/mnt/d/output/results/depth_pro_2_results/$SCENE \
    ~/miniconda3/envs/sharp/bin/python depth_pro_2/render_full_view_splat_depth.py
done
```



- 两组 `view_splat_depth_100k/` 各有固定 10 万点的输入/内插/外插 splat 与 PCD depth 原图、NPY、相机 JSON、抽样 PLY 与审计。三视角共用同一随机子集；内插 `t=0.5`、外插 `t=-0.5`，旋转为 SLERP 等价 rotvec，中心线性变化。PPT 原图副本 `_src/20261123-DepthPro2算法实验与SA管线分析/assets/{scene}_{view}_{kind}.png`，共 12 张。
- `depth_pro_2/render_view_splat_depth.py` 生成图像与相机；`build_view_splat_depth_ppt.py` 在 18 页输入上插入 P12–14、P18–20，统一页脚并在最后重嵌 P9/P15 视频及 P10/P16 PLY 链接。每次运行必须从已验收的 18 页备份开始，不能在 24 页结果上重复插入。
- `verify_view_splat_depth_ppt.py` 按 `presentation.xml` 的显示页序读取 slide part 与各自 rels，防止插页后把显示页号误当 `slideN.xml` 编号。最终 24 页、40 个图片源哈希、2 段视频、8 个 PLY、全部页脚、相机和抽样检查通过。
- `_build/render_delivery.py` 只读 PowerPoint 导出 24 页；P9/P15 均检测到一个媒体元素。新增六页和 P21 SA 三图已目检；覆盖不是精度，外插不对应采集图像。

WSL 中复现两组渲染（`sharp` 环境）：

```bash
cd /mnt/c/code/media_code
for SCENE in human router; do
  env SCENE_DIR=/mnt/d/output/results/depth_pro_2_results/$SCENE \
    VIEW_POINT_COUNT=100000 VIEW_SEED=20261123 VIEW_EXTRAPOLATION=-0.5 \
    ~/miniconda3/envs/sharp/bin/python depth_pro_2/render_view_splat_depth.py
done
```

Windows 下将 12 张实际 PNG 复制到上述 `assets/`（与输出逐文件 SHA-256 一致），然后：

```powershell
$env:PPTX_PATH = "D:\ppt\20261123-DepthPro2算法实验与SA管线分析.pptx"
$env:ASSET_DIR = "D:\ppt\_src\20261123-DepthPro2算法实验与SA管线分析\assets"
$env:RESULTS_DIR = "D:\output\results\depth_pro_2_results"
$env:PPTX_BACKUP = "D:\output\_backup\depth_pro_2_before_view_pages_20261123.pptx"
python C:\code\media_code\depth_pro_2\build_view_splat_depth_ppt.py
python C:\code\media_code\depth_pro_2\verify_view_splat_depth_ppt.py
python D:\ppt\_src\20261123-DepthPro2算法实验与SA管线分析\_build\render_delivery.py
```

## 2026-11-23 — 点云近景与圆盘诊断

- `_build/refine_pcd_and_splat_assets.py`：从真实 PLY 生成 P10 人物中心近景；相机投影小角度视差、有限点绘制，只改变预览，不裁切 PLY。`_build/make_delivery_assets.py` 后续全房间预览改名为 `{scene}_pcd_world_full_views.png`，不覆盖人物近景 `human_pcd_world_views.png`。
- `figures/splat_projection_audit.json`：记录三帧圆盘半径、覆盖、PCD depth/原始深度着色相同像素比例。P11 `human_splat_disc_diagnostic.png` 使用每 8 像素 1 点的诊断，不是新实验输出。
- `_build/refine_pcd_and_splat_slides.py`：一次绑定近景与诊断、恢复正确图片源、8 个 PLY 链接和两个 MP4，固定 P10/P11 不重叠布局；去重后 P11 恰为六个原始图+一个诊断图。
- 原 Z 排序 bug 归因已撤回；原始 splat/PCD depth 与备份逐字节一致，统计逐字段一致。只加 `(N,3)` 输入断言，不改变实验几何。

## 2026-11-23 — PPT 视频封面、点云预览与三帧总览

- 一次性生成脚本：`_build/make_delivery_assets.py`，不入 git。
- 运行环境：WSL2 `Ubuntu2404`，`~/miniconda3/envs/da3_human/bin/python`；依赖 NumPy、Matplotlib、Pillow、plyfile、OpenCV。
- 输入：`human/`、`router/` 的 `pcd/00.ply～02.ply`、`fused_no_registration.ply`、`manifest.json`、`video_frames/*.jpg`、`splat/*.png`、`pcd_depth/*.png` 及两个 MP4。
- 点云：每文件最多约 85,000 点，按采集相机水平/上/前方向显示；正交 `elev=12, azim=-90`；颜色仅加亮，预览不做配准、滤波或几何修正。
- 视频：OpenCV 完整解码并取中间帧作为 poster；四个视频均 9 帧 / 1 fps / 9 秒。主视频原尺寸人像 4608×1598、路由器 3456×1598。
- 素材：`{scene}_pcd_world_views.png`、`{scene}_{video_frames,splat,pcd_depth}_triptych.jpg`、四个视频 poster。`{scene}` 为 `human` 或 `router`。
- 最终 P11/P14 直接嵌入原始 splat / PCD depth PNG，不使用 triptych 作为正式逐帧展示，避免文件名和图像过小。

再生成：

```bash
wsl -d Ubuntu2404 -- bash -lc '~/miniconda3/envs/da3_human/bin/python "/mnt/d/ppt/figures/depth_pro_2/_build/make_delivery_assets.py"'
```

## 2026-11-23 — 图片映射修正

- 旧“图片数量齐全”不足以保证内容正确。源哈希实测发现 P1 错用 SA 图、P3/P6 架构与 RGB 对调、P15 第三张错用 target；现已按 PPT 页源码恢复六处映射，P15 恢复为 target/SA/Zip。
- `_build/repair_images_links_and_media.py`：关闭旧预览写实例后，一次写入正确图片关系、清除无效 `0000df`～`0000e2` PLY 关系、绑定 8 个实际路径，并嵌入两个视频。之后不得再让旧编辑器保存。
- `_build/verify_delivery.py`：新增 **27 个图片源 SHA-256** 检查（P1/3/5–10/12/13/15 源素材，P11/14 的 12 张逐帧原图），同时验证两个 MP4、8 个 PLY 链接、页码和 timing。
- 只读渲染复核 P1/P3/P6/P15：封面恢复真实 RGB/深度，P3 为官方架构，P6 为路由器 RGB/深度，P15 三图不再重复 target。

## 2026-11-23 — 最终 PPT 页面验收

- `_build/render_delivery.py` 位于 `D:/ppt/_src/20261123-DepthPro2算法实验与SA管线分析/_build/`。
- 本机 PowerPoint COM 只读打开，不保存 PPTX；导出 18 张 1280×720 PNG 至 `_build/final_render/Slide1.PNG～Slide18.PNG`。
- 重点目检 P9–15：两段视频封面画幅正常；两组点云预览非空；六张 splat / PCD depth 逐帧图和文件名完整；P15 的 target/SA/Zip 三图仍存在。
- 文件级报告：`D:/output/results/depth_pro_2_results/ppt_delivery_validation.json`。两段内嵌 MP4 与源视频 SHA-256 一致，8 个 PLY 链接目标存在，页码与播放 timing 通过。
- 生成截图前必须最后一次嵌入视频；生成后不得再用 WorkBuddy 编辑器保存 PPTX。

```powershell
python "D:\ppt\_src\20261123-DepthPro2算法实验与SA管线分析\_build\render_delivery.py"
```
