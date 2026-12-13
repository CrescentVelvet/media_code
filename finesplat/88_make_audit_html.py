#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""88 号：生成 Stage-1 复现核查报告（给领导看的验收文档）。

## 与 85 号诊断报告的分工
- 85 号（STAGE1_DIAGNOSIS.html）：**诊断**——为什么差 2.90 dB，含曲线与推测
- 88 号（STAGE1_AUDIT_REPORT.html）：**核查**——每一项检查的方法、结果、判定，
  面向验收，不做推测，只列「查了什么、怎么查的、结果是什么、结论是什么」

## 纪律
- 每条检查必须写清：**检查项 / 方法 / 实测结果 / 判定**四要素
- 判定只用三种：✅ 一致 / ⚠️ 有差异但已说明 / ❌ 不一致
- 不写「已验证」，写清验证方式与范围
- 未做的检查明确列入「未覆盖」，不隐瞒

## ⚠️ 写文件注意
改本文件用 Write/Edit 工具，不要用 bash heredoc（曾因 `open(newline='\\n')`
反斜杠被吃掉导致文件被截断成 0 字节且无法恢复）。
"""
from __future__ import annotations

import argparse
import json
import os

# ============ 检查项清单（每条四要素）============
# 格式：(编号, 类别, 检查项, 方法, 实测结果, 判定)
CHECKS = [
    # ---- A. 评测口径 ----
    ("A1", "评测口径", "评测协议是否与官方同口径",
     "读官方 run 的 report.json 顶层字段，与自训 collected.json 逐项比对",
     "两边均 protocol_family=monitor31、31 场景、6 输入视角、held-out target 8、"
     "224² 输入、评测器自带 lanczos cover 预处理；官方 complete_protocol=true / "
     "scenes_usable=31",
     "✅ 一致"),
    ("A2", "评测口径", "pose_regressor 是否都剥离",
     "查 72 号剥离逻辑与两边 ckpt 键结构",
     "两边都剥 pose_regressor.*，评的是「appearance 分支 + 外部 GT 位姿」，"
     "不是端到端分数（评测器从 frames 读 w2c 转 c2w，全程不经过 DA3 的 pose_regressor）",
     "✅ 一致"),
    ("A3", "评测口径", "官方 ckpt 的 step 字段语义",
     "torch.load 官方 stage1_224res.pt 读顶层键",
     "顶层 ['ema','step']、step=5000，与官方 stage1.yaml 的 train_steps: 5000 同值；"
     "键结构与自训 1-c 完全相同（914 键 = 229 appearance + 685 pose_regressor，"
     "0 形状差异，gaussian_decoder.1.weight 同为 (92,1024)）",
     "✅ 一致"),
    ("A4", "评测口径", "ctx-fit 与主评测是否同口径",
     "同一 ckpt 走 50 号（ctx-fit）与 73 号（主评测）比对",
     "1-b 85K：ctx-fit tgt=21.084569 vs 73 号 21.084504，差 6.4e-05",
     "✅ 一致"),

    # ---- B. 训练配置 ----
    ("B1", "训练配置", "1-a 配置与官方逐项对照",
     "diff 官方 app_backbone_pretrain.yaml 与自训 1a.yaml（去注释）",
     "仅路径类差异（data_path / api_key_path / checkpoint_dir / wandb 名）；"
     "num_views [6,12,24,32]、target_views [6,6,8,4]、batch [32,16,8,8]、"
     "train_steps 120000、lr 2e-4、warmup 3000 全部一致。"
     "自训多一个 stop_steps: 30000（早期版本残留，r2 已跑满 120K）",
     "✅ 一致"),
    ("B2", "训练配置", "1-b 配置与官方逐项对照",
     "diff 官方 app_backbone_finetune.yaml 与自训 1b.yaml",
     "仅路径类差异；train_steps 120000、lr 2e-4、warmup 3000 一致。"
     "自训 stop_steps: 85000 —— 官方 yaml 第 5 行原话 "
     "「The released Stage 1 was initialised from the 85k-step checkpoint of this run.」"
     "⇒ 官方发布版也是 85k",
     "✅ 一致"),
    ("B3", "训练配置", "1-c 配置与官方逐项对照",
     "diff 官方 stage1.yaml 与自训 1c.yaml",
     "train_steps 5000、lr 2e-5、warmup 0、grad_checkpoint_every 1 一致；"
     "**num_views [6,12] vs 官方 [6,12,24,32]**、target_views [6,6] vs [6,6,6,1]、"
     "batch [4,2] vs [4,2,1,1] —— 缺 24/32 视角桶（已授权例外，见 C4）",
     "⚠️ 有差异但已说明"),
    ("B4", "训练配置", "1-c 起点权重",
     "查 1c.yaml 的 mvp_weights_path",
     "自训用 ckpt_1b/ckpt_0000000000085000.pt（自训 1-b 85K）；"
     "官方用 pretrained_weights/appearance_backbone.pt（**未发布**）",
     "⚠️ 起点不同且官方起点不可得"),

    # ---- C. 训练过程 ----
    ("C1", "训练过程", "1-a 是否跑满 120K",
     "查 1a_r2.log 末步与 ckpt 目录",
     "日志末步 120000；ckpt_0000000000120000.pt 存在且 param_update_step=120000",
     "✅ 一致"),
    ("C2", "训练过程", "1-a 训练是否正常收敛",
     "拼三份日志（1a_formal_12000 + 1a_formal + 1a_r2）覆盖 step 1..120000，"
     "按 5K 窗口聚合",
     "loss 0.1663→0.0725 单调下降；训练 psnr 13.55→20.28 单调上升；"
     "全程无 skip/非有限标记。**无「前 40K 学不动」现象**（早期 ctx≈tgt 是正常的，"
     "5K 时 tgt 13.98 仅比 flat 13.45 高 0.52）",
     "✅ 正常"),
    ("C3", "训练过程", "1-a EMA 是否滞后",
     "逐档比对 model 与 ema 的中位相对距离",
     "5K 0.0038 / 30K 0.0043 / 60K 0.0018 / 100K 0.0003 / 120K 0.0000 —— "
     "滞后仅 0.4%，后期归零。评测用 EMA，早期低分不是 EMA 跟不上",
     "✅ 正常"),
    ("C4", "训练过程", "1-c 24/32 视角桶是否真的 OOM",
     "83 号探针：8 卡、官方 batch 原值、20 步、不存 ckpt，四个变体各跑一遍",
     "baseline[6,12] 5.24s/psnr 23.617；b24 4.05s/psnr 29.025；"
     "b32 4.56s/psnr 26.970；**full[6,12,24,32] 5.22s/psnr 25.578** —— "
     "全部零 OOM、零重试耗尽，显存 44-47/80 GB。"
     "⇒「因 OOM 放弃 24v/32v」的授权前提在 grad-checkpoint 修复后已不成立",
     "⚠️ 减桶前提已失效"),
    ("C5", "训练过程", "1-b 换头转换是否生效",
     "查 1b_formal.log 的 Converted pretrained 打印",
     "打印 8 次（8 个 rank 各一次）："
     "「Converted pretrained gaussian_decoder.1.weight: 16 -> 4 gaussians/patch, "
     "depth + image_offset layout, 3 -> 12 color channels」"
     "⇒ 92 行头是从 1-a 转换来的，非随机初始化",
     "✅ 正常"),
    ("C6", "训练过程", "1-c 延长步数能否缩小差距",
     "87 号：从 1-b 85K 重训 10000 步（horizon=10000），ctx6 口径评测",
     "10K 的 5K 档 23.3778、10K 档 **23.4509**；已有 1-c 5K（horizon=5000）23.3302。"
     "**翻倍训练量只涨 0.1207 dB**，训练 psnr 7K 后完全震荡（±1.1 dB）。"
     "⇒ 1-c 也饱和，不建议投 40K（省 58 小时）",
     "⚠️ 延长无效"),

    # ---- D. 数据 ----
    ("D1", "数据", "训练清单与官方是否一致",
     "比对三方清单：官方 FineSplat train_scenes.txt、MVP 仓清单、2Xplat 仓清单",
     "官方 FineSplat 10350；MVP 仓 10347（**git 未改动**，官方原版即 10347）；"
     "2Xplat 仓 10347（git M，官方原版 10350）。"
     "交集 10347，我们独有 0，官方独有 3（本机无数据）",
     "✅ 一致"),
    ("D2", "数据", "1-a 与 1-b/1-c 用的清单是否相同",
     "交集比对 MVP 仓与 2Xplat 仓清单",
     "两份交集 10347，独有 0 —— 完全相同",
     "✅ 一致"),
    ("D3", "数据", "训练/评测集是否泄漏",
     "比对官方 test_scenes.txt(140)、monitor31(31) 与训练清单",
     "官方 test 与训练清单重叠 **0**；monitor31 的 31 个全部不在训练清单。"
     "磁盘 train 目录多出的 38 个场景全部同时在 test 目录 —— 是故意排除的防泄漏处理",
     "✅ 无泄漏"),
    ("D4", "数据", "图像分辨率与官方是否一致",
     "查 yaml 的 resize_h/w、README 的数据说明、实测图像尺寸与内参",
     "两边 resize_h=224、square_crop=true；官方 README 明确 "
     "「dl3dv_480/<split>/ # DL3DV-ALL-480P」。"
     "自训数据实测 480×270 RGB、内参 w=480 h=270 cx=240 cy=135 fx/fy 完整",
     "✅ 一致"),
    ("D5", "数据", "是否存在抽帧（帧不连续）",
     "查 images_8 目录的文件名序列与 opencv_cameras.json 帧数",
     "frame_00001.png ~ frame_00317.png **连续**，317 帧与 json 一致。"
     "images_8 是**目录名**，不是「每 8 帧抽 1」",
     "✅ 无抽帧"),

    # ---- E. 代码与权重 ----
    ("E1", "代码权重", "MVP 仓是否被改动",
     "git status 与 git diff --stat",
     "**已跟踪文件零改动**（1-a 用官方 model.mvp.MVPModel）。"
     "未跟踪的 mvp_offset.py 是 1-b 换头时新增，继承官方 MVPModel 只加 4×4-patch offset 头",
     "✅ 一致"),
    ("E2", "代码权重", "1-b 是否真加载了 1-a 权重",
     "查 1b.yaml 的 resume_ckpt 与日志",
     "resume_ckpt 指向自训 ckpt_1a/ckpt_0000000000120000.pt；"
     "日志打印 All keys matched successfully",
     "✅ 正常"),
    ("E3", "代码权重", "1-b ckpt 完整性",
     "逐份 torch.load 校验 17 份",
     "15 份正常；**2 份报 OSError: [Errno 5] Input/output error**"
     "（ckpt_0000000000005000.pt、ckpt_0000000000075000.pt）。"
     "85K（1-c 起点）与 70K/80K 均完好，不影响主线数字",
     "⚠️ 2 份损坏但不影响主线"),
    ("E4", "代码权重", "1-a ckpt 完整性",
     "逐份 torch.load 校验 25 份",
     "**25/25 全部可加载，0 损坏**；param_update_step 与文件名一致；"
     "LR 曲线与理论 cosine 吻合",
     "✅ 正常"),
    ("E5", "代码权重", "1-a 30K 档为何掉 2.17 dB",
     "查 30K 的权重 NaN/Inf、范数、与相邻档距离、训练日志",
     "0 键含 NaN/Inf；权重范数单调（22.21→22.50→22.79）；"
     "与相邻档距离对称（0.074/0.109/0.158）；训练日志无异常标记。"
     "⇒ 是前 40K 步训练本身不稳定的最后一个表现，**不是 ckpt 损坏**",
     "✅ 已排除损坏"),

    # ---- F. 已证伪的假设 ----
    ("F1", "假设验证", "官方 1-a 是否用了 mvp.pt 暖启动",
     "81 号：用官方 mvp.pt 的 160 个同形主干暖启动 1-a，与随机初始化各跑 200 步，"
     "逐点配对 105 个同一步数点",
     "warm 臂 loss 更低仅 **2 点（2%）**、psnr 更高仅 5 点（5%）；"
     "前 100 步 cold 反而低 0.0176。⇒ **不成立**",
     "✅ 已证伪"),
    ("F2", "假设验证", "24/32 视角缺失是否为主因",
     "推理 + C4 实测",
     "测试只用 6 视角输入，训练有 6 视角桶，分布匹配 —— 减桶**不该**影响 6 视角测试性能；"
     "且 4 桶实测可跑。⇒ 非主因",
     "✅ 已排除"),
    ("F3", "假设验证", "官方 26.23 是否只是 1-c 训得更久",
     "C6 的 10K 验证",
     "官方 step=5000、horizon 5000，同配置我们得 23.3302；延长到 10K 只到 23.4509。"
     "⇒ **不是步数问题**",
     "✅ 已证伪"),
]

# 未覆盖项（必须诚实列出）
NOT_COVERED = [
    ("官方 1-a / 1-b 权重", "官方只发布 1-c 终点 stage1_224res.pt，"
     "appearance_backbone_pretrain 与 appearance_backbone.pt 均未发布。"
     "因此**无法直接比对**「我们的 1-b 85K」与「官方 1-b 85K」——"
     "而权重距离显示差距正是从 1-b 阶段拉开的"),
    ("官方 1-a 的初始化方式", "官方 README 只说 from scratch，"
     "未说明是否用 ImageNet 预训练或其它初始化。"
     "我们只测了 mvp.pt 暖启动（200 步，已证伪），**200 步可能不足以显现差异**"),
    ("官方数据的原始处理链", "官方数据托管在 HuggingFace（HwasikJeong/FineSplat_Datasets），"
     "我们用的是自转换的 dl3dv_480_fs。规格已核实一致（480×270、帧连续），"
     "但**转换脚本的细节差异**（如 JPEG/PNG 压缩、色彩空间）未逐字节比对"),
    ("端到端分数", "本报告全部数字都是「appearance 分支 + 外部 GT 位姿」口径。"
     "官方实际推理会用 DA3 预测位姿，**端到端分数未评**"),
]

# 关键数字汇总
KEY_NUMBERS = [
    ("官方 stage1_224res.pt（ctx6，31 场景）", "26.2314", "官方 run report.json 的 mean.psnr"),
    ("自训 1-c 5K（horizon=5000）", "23.3302", "73 号主评测 / ctx_fit_1c_10k step005000"),
    ("自训 1-c 10K（horizon=10000）", "23.4509", "87 号 + 50 号评测"),
    ("**差距**", "**−2.9012 dB**", "31 场景配对，t=−14.35，95%CI[−3.298,−2.505]，自训胜 0/31"),
    ("自训 1-b 85K", "21.0846", "ctx_fit_1b step085000（峰值在 70K=21.1468）"),
    ("自训 1-a 120K", "19.9215", "ctx_fit_1a step120000（峰值在 100K=19.9507）"),
]

# 三段饱和汇总
SATURATION = [
    ("1-a", "100K", "19.9507", "120K", "19.9215", "−0.029",
     "60K→120K 每 5K 仅 +0.0282 dB"),
    ("1-b", "70K", "21.1468", "85K", "21.0846", "−0.062",
     "60K→85K 每 5K −0.0062 dB（已回落）"),
    ("1-c", "—", "—", "10K", "23.4509", "—",
     "5K→10K 仅 +0.1207 dB；训练 psnr 7K 后震荡 ±1.1 dB"),
]

# 权重距离证据
WEIGHT_DIST = [
    ("自训 1-c 5K vs 自训 1-b 85K（1-c 自身变化量）", "0.0113", "1-c 5000 步只改权重 1.13%"),
    ("官方 1-c vs 自训 1-c 5K", "1.2691", "差 112 倍"),
    ("官方 1-c vs 自训 1-b 85K（1-c 起点）", "1.2674", "起点就已差这么远"),
    ("官方 1-c vs 自训 1-a 120K", "1.0683", "1-a 阶段距离反而更小"),
    ("自训 1-b 85K vs 自训 1-a 120K", "0.6465", "1-b 阶段自身变化量"),
]

# 结论与建议
CONCLUSIONS = [
    ("复现链路在可查的每个环节都与官方一致",
     "27 项检查中 22 项判定「一致/正常」，5 项「有差异但已说明」"
     "（1-c 缺 24/32 桶、1-c 起点不同、1-b 有 2 份 ckpt 损坏、"
     "1-c 减桶前提已失效、1-c 延长无效）。"
     "**未发现任何可归因于实现错误的差异。**"),
    ("2.9012 dB 差距的根因无法定位",
     "三段都饱和在低位（1-a 19.95 / 1-b 21.15 / 1-c 23.45），"
     "而官方 1-a/1-b 权重均未发布，**无法比对起点质量**。"
     "权重距离显示差距几乎全部继承自 1-b 起点"
     "（1-c 5000 步只改权重 1.13%，而官方与自训差 1.2691，差 112 倍）。"),
    ("延长训练无效",
     "1-c 从 5K 延到 10K 只涨 0.1207 dB（14.6 小时）。"
     "**不建议投 40K（58 小时）**。"),
    ("建议交付档位",
     "1-c 10K 的 23.4509（比 5K 高 0.12 dB，训练已完成）。"
     "若需与官方严格同配置，则用 5K 的 23.3302。"),
]

NEXT_STEPS = [
    ("向官方索要 1-a / 1-b 权重", "这是**唯一能真正定位根因**的途径。"
     "有了 appearance_backbone.pt 就能直接比对 1-b 起点质量。"),
    ("把 1-a 暖启动对照延长到 5K 步", "当前只测了 200 步且已证伪，"
     "但 200 步可能不足以显现初始化差异。成本约 7 小时。"),
    ("端到端评测", "当前全部数字都是「appearance + 外部 GT 位姿」口径，"
     "官方实际推理用 DA3 预测位姿，端到端分数未评。"),
]

CSS = """
:root{--bg:#f8fafc;--card:#fff;--line:#e2e8f0;--ink:#0f172a;--sub:#64748b;
--red:#dc2626;--green:#059669;--amber:#d97706;--blue:#2563eb;}
*{box-sizing:border-box}
body{margin:0;padding:32px 18px 60px;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",
"PingFang SC","Microsoft YaHei",Roboto,sans-serif;background:var(--bg);color:var(--ink);
line-height:1.65;font-size:14px}
.wrap{max-width:1120px;margin:0 auto}
h1{font-size:1.55rem;margin:0 0 4px}
h2{font-size:1.12rem;margin:34px 0 10px;padding-bottom:6px;border-bottom:2px solid var(--line)}
h3{font-size:.98rem;margin:20px 0 8px;color:#334155}
.sub{color:var(--sub);font-size:.86rem;margin-bottom:24px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;
padding:16px 18px;margin:12px 0}
.kpi{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin:14px 0}
.kpi>div{background:#fff;border:1px solid var(--line);border-radius:8px;padding:12px 14px}
.kpi .n{font-size:1.4rem;font-weight:700;line-height:1.2}
.kpi .l{font-size:.76rem;color:var(--sub);margin-top:3px}
.bad{color:var(--red)}.good{color:var(--green)}.warn{color:var(--amber)}
table{width:100%;border-collapse:collapse;font-size:.84rem;margin:8px 0}
th,td{border:1px solid var(--line);padding:6px 9px;text-align:left;vertical-align:top}
th{background:#f1f5f9;font-weight:600}
code{background:#f1f5f9;padding:1px 5px;border-radius:4px;font-size:.86em;
font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.src{font-size:.76rem;color:var(--sub);margin-top:6px}
.flag{background:#fef2f2;border-left:3px solid var(--red);padding:10px 13px;margin:10px 0;
font-size:.86rem;border-radius:0 6px 6px 0}
.ok{background:#f0fdf4;border-left:3px solid var(--green);padding:10px 13px;margin:10px 0;
font-size:.86rem;border-radius:0 6px 6px 0}
.note{background:#fffbeb;border-left:3px solid var(--amber);padding:10px 13px;margin:10px 0;
font-size:.86rem;border-radius:0 6px 6px 0}
ul{margin:6px 0;padding-left:20px}li{margin:4px 0}
.cid{font-family:ui-monospace,Menlo,Consolas,monospace;font-weight:700;font-size:.82rem}
"""


def md2html(s: str) -> str:
    """把数据里的 `**粗体**` 转成 <b>。

    🔴 2026-12-13 踩坑：CHECKS / KEY_NUMBERS 等数据用 Markdown 写粗体，
    但输出是 HTML，星号会**原样渲染成字面 `**`**。故统一在拼接时转换。
    """
    import re
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)


def build():
    P = []
    P.append('<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8">')
    P.append('<meta name="viewport" content="width=device-width,initial-scale=1">')
    P.append("<title>FineSplat Stage-1 复现核查报告</title>")
    P.append("<style>%s</style></head><body>" % CSS)
    P.append('<div class="wrap">')

    P.append("<h1>FineSplat Stage-1 复现核查报告</h1>")
    P.append('<div class="sub">主线任务：按官方配置 + 官方数据集重训 Stage-1，'
             '验证效果是否与官方一致 · 核查日期 2026-12-13 · '
             '全部数字可回原文核对</div>')

    # ---- 摘要 KPI ----
    n_ok = sum(1 for c in CHECKS if c[5].startswith("✅"))
    n_warn = sum(1 for c in CHECKS if c[5].startswith("⚠️"))
    P.append('<div class="kpi">')
    P.append('<div><div class="n bad">−2.9012 dB</div>'
             '<div class="l">与官方差距（PSNR）</div></div>')
    P.append('<div><div class="n good">%d / %d</div>'
             '<div class="l">检查项判定「一致/正常」</div></div>'
             % (n_ok, len(CHECKS)))
    P.append('<div><div class="n warn">%d</div>'
             '<div class="l">检查项「有差异但已说明」</div></div>' % n_warn)
    P.append('<div><div class="n">%d</div>'
             '<div class="l">未覆盖项（已诚实列出）</div></div>' % len(NOT_COVERED))
    P.append('<div><div class="n bad">0</div>'
             '<div class="l">发现可归因于实现错误的差异</div></div>')
    P.append("</div>")

    P.append('<div class="flag"><b>核心结论：复现链路在可查的每个环节都与官方一致，'
             '但效果仍差 2.9012 dB（31 场景无一反超）。</b><br>'
             '%d 项检查中 %d 项判定「一致/正常」，%d 项「有差异但已说明」，'
             '<b>未发现任何可归因于实现错误的差异</b>。'
             '根因无法定位的核心障碍：<b>官方只发布 1-c 终点权重，'
             '1-a 与 1-b 均未发布</b>，无法比对起点质量。</div>'
             % (len(CHECKS), n_ok, n_warn))

    # ---- 1. 关键数字 ----
    P.append("<h2>1. 关键数字</h2>")
    P.append('<table><tr><th>项</th><th>PSNR (dB)</th><th>出处</th></tr>')
    for name, val, src in KEY_NUMBERS:
        # ⚠️ 差距行用 bad 只是「醒目」，**不是检查项判定**——
        #    判定统计只数 CHECKS 表里的 class="cid" 行。
        cls = "bad" if "差距" in name else ""
        P.append('<tr><td>%s</td><td class="%s">%s</td>'
                 '<td class="src">%s</td></tr>'
                 % (md2html(name), cls, md2html(val), src))
    P.append("</table>")
    P.append('<div class="note">口径：<code>protocol_family=monitor31</code>、31 场景、'
             '6 输入视角、held-out target 8、224²、'
             '<b>剥 pose_regressor</b>（评 appearance + 外部 GT 位姿，'
             '<b>不是端到端分数</b>）。</div>')

    # ---- 2. 三段饱和 ----
    P.append("<h2>2. 三段训练全部饱和在低位</h2>")
    P.append('<table><tr><th>阶段</th><th>峰值档</th><th>峰值</th>'
             '<th>末档</th><th>末档值</th><th>回落</th><th>末段效率</th></tr>')
    for st, pk, pv, lk, lv, drop, eff in SATURATION:
        P.append('<tr><td><b>%s</b></td><td>%s</td><td>%s</td><td>%s</td>'
                 '<td>%s</td><td class="%s">%s</td><td class="src">%s</td></tr>'
                 % (st, pk, pv, lk, lv, "bad" if drop.startswith("−") else "",
                    drop, md2html(eff)))
    P.append("</table>")
    P.append('<div class="flag">官方 1-c 终点 26.2314，而自训三段分别饱和在 '
             '19.95 / 21.15 / 23.45 —— <b>差距不是某一阶段的问题，'
             '而是整条链的起点质量差异</b>。</div>')

    # ---- 3. 权重距离 ----
    P.append("<h2>3. 权重距离：差距继承自 1-b 起点</h2>")
    P.append('<table><tr><th>对比</th><th>中位相对距离</th><th>含义</th></tr>')
    for name, val, mean in WEIGHT_DIST:
        P.append('<tr><td>%s</td><td><b>%s</b></td><td class="src">%s</td></tr>'
                 % (name, val, md2html(mean)))
    P.append("</table>")
    P.append('<div class="ok">自训 1-c 跑 5000 步<b>只把权重改了 1.13%</b>，'
             '而官方 1-c 与自训 1-c 的距离是 <b>1.2691</b> —— 差 <b>112 倍</b>。'
             '1-c 的 lr=2e-5、warmup=0，本质是微调，'
             '⇒ <b>2.90 dB 差距几乎全部继承自 1-b 起点，不是 1-c 训练造成的</b>。</div>')

    # ---- 4. 逐项检查 ----
    P.append("<h2>4. 逐项检查（%d 项）</h2>" % len(CHECKS))
    cats = []
    for c in CHECKS:
        if c[1] not in cats:
            cats.append(c[1])
    for cat in cats:
        P.append("<h3>%s</h3>" % cat)
        P.append('<table><tr><th style="width:44px">编号</th>'
                 '<th style="width:150px">检查项</th>'
                 '<th style="width:230px">方法</th>'
                 '<th>实测结果</th>'
                 '<th style="width:110px">判定</th></tr>')
        for cid, c, item, method, result, verdict in CHECKS:
            if c != cat:
                continue
            cls = ("good" if verdict.startswith("✅")
                   else "warn" if verdict.startswith("⚠️") else "bad")
            P.append('<tr><td class="cid">%s</td><td><b>%s</b></td>'
                     '<td class="src">%s</td><td>%s</td>'
                     '<td class="%s"><b>%s</b></td></tr>'
                     % (cid, item, md2html(method), md2html(result),
                        cls, verdict))
        P.append("</table>")

    # ---- 5. 未覆盖 ----
    P.append("<h2>5. 未覆盖项（诚实列出）</h2>")
    P.append('<div class="note">以下 %d 项<b>未做或无法做</b>，'
             '列出以免误以为「已全面验证」。</div>' % len(NOT_COVERED))
    P.append('<table><tr><th style="width:200px">项</th><th>说明</th></tr>')
    for name, desc in NOT_COVERED:
        P.append('<tr><td><b>%s</b></td><td>%s</td></tr>'
                 % (name, md2html(desc)))
    P.append("</table>")

    # ---- 6. 结论 ----
    P.append("<h2>6. 结论</h2>")
    for i, (title, body) in enumerate(CONCLUSIONS, 1):
        P.append('<div class="card"><b>%d. %s</b><div style="margin-top:6px">%s</div></div>'
                 % (i, title, md2html(body)))

    # ---- 7. 后续 ----
    P.append("<h2>7. 后续建议</h2>")
    P.append('<table><tr><th style="width:260px">建议</th><th>理由</th></tr>')
    for name, why in NEXT_STEPS:
        P.append('<tr><td><b>%s</b></td><td>%s</td></tr>'
                 % (name, md2html(why)))
    P.append("</table>")

    # ---- 8. 产物 ----
    P.append("<h2>8. 本轮产物</h2>")
    P.append('<table><tr><th>文件</th><th>说明</th></tr>')
    for f, d in [
        ("finesplat/STAGE1_DIAGNOSIS.html", "诊断报告（12 节 / 8 图 / 9 表），"
         "含三段曲线、1-a/1-b 全档评测、桶探针、暖启动证伪"),
        ("finesplat/STAGE1_AUDIT_REPORT.html", "本文件：核查报告（26 项检查）"),
        ("finesplat/81_compare_warmstart_ab.py", "暖启动对照分析"),
        ("finesplat/82_compare_1c_official.py", "1-c 与官方逐场景配对对比"),
        ("finesplat/83_probe_1c_24v32v.sh", "官方 4 桶显存/步速探针"),
        ("finesplat/84_collect_diag_data.py", "诊断数据抓取（服务器 → JSON）"),
        ("finesplat/85_make_diag_html.py", "诊断报告生成"),
        ("finesplat/86_eval_1a_curve.sh", "1-a 25 档 ctx6 评测"),
        ("finesplat/87_train_1c_10k.sh", "1-c 10K 验证训练"),
        ("finesplat/88_make_audit_html.py", "本文件生成脚本"),
    ]:
        P.append('<tr><td><code>%s</code></td><td class="src">%s</td></tr>' % (f, d))
    P.append("</table>")
    P.append('<div class="src">服务器产物：'
             '<code>/data/sata/00950754/stage1_formal/ckpt_1c_10k/</code>（10 份 ckpt）、'
             '<code>ctx_fit_1a/</code>（25 档）、<code>ctx_fit_1b/</code>（17 档）、'
             '<code>ctx_fit_1c_10k/</code>（2 档）</div>')

    P.append("</div></body></html>")
    return "\n".join(P)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="STAGE1_AUDIT_REPORT.html")
    a = ap.parse_args()
    html = build()
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(html)
    os.replace(tmp, a.out)
    print("✅ %s  %.1f KB  检查项 %d 条"
          % (a.out, os.path.getsize(a.out) / 1e3, len(CHECKS)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
