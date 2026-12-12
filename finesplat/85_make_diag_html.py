#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""85 号：把 Stage-1 诊断结果生成自包含 HTML（无外链、无 CDN、可离线打开）。

## 内容（全部来自 84 号 JSON + 本轮实测结论）
1. 主线结论：自训 1-c 5K vs 官方 26.2314，差 2.9012 dB
2. 三段训练曲线（1-a / 1-b / 1-c），**标注日志缺口**
3. 1-b 17 档评测曲线（峰值 70K，85K 已回落）
4. 1-b ckpt 完整性（2 份损坏）
5. 官方 4 桶探针（24v/32v 可跑，减桶前提失效）
6. 暖启动假设证伪
7. 配置逐项对照
8. 已排除项清单 + 未定位的根因
9. 探针脚本踩的 6 个 bug（教训）

## 纪律
- 每个数字都标出处（file:line 或日志路径）
- 推断与实测分开标注：【实测】/【推断】/【未核实】
- 不写「已验证」，写清验证方式与范围

## ⚠️ 写文件注意
本脚本**不要**用 bash heredoc 改写。2026-12-12 踩坑：heredoc 里写
`open(p, "w", newline="\\n")` 时反斜杠被吃掉成字面两字符，`open()` 先截断文件
再抛 `ValueError: illegal newline value`，**文件直接变 0 字节且无法恢复**。
改文件一律用 Write/Edit 工具。
"""
from __future__ import annotations

import argparse
import json
import os

# ============ 结论与推断（人工写入，每条标出处） ============
CONCLUSIONS = [
    {"tag": "实测", "t": "自训 1-c 5K 距官方 2.9012 dB",
     "d": "31 场景逐场景配对：自训 23.330247 vs 官方 26.231428，"
          "t=−14.35，95%CI[−3.298,−2.505]，自训胜 <b>0/31</b>。"
          "逐场景差 min −5.952 / median −2.857 / max −1.202，分布窄、无一反超。",
     "src": "82_compare_1c_official.py；官方 report.json 的 per_scene（31 条）"},
    {"tag": "实测", "t": "口径可比，无错位",
     "d": "两边都 <code>protocol_family=monitor31</code>、31 场景、6 输入视角、"
          "held-out target 8、224²、都剥 <code>pose_regressor.*</code>。"
          "官方 ckpt 顶层 <code>['ema','step']</code>、<code>step=5000</code>，"
          "与官方 <code>stage1.yaml</code> 的 <code>train_steps: 5000</code> 同值。"
          "键结构与自训 1-c 完全相同（914 键 = 229 appearance + 685 pose_regressor，0 形状差异）。",
     "src": "官方 stage1_224res.pt 顶层键；自训 ckpt_1c/ckpt_0000000000005000.pt"},
    {"tag": "实测", "t": "差距几乎全部继承自 1-b 起点，不是 1-c 训练造成的",
     "d": "自训 1-c 跑 5000 步只把权重改了 <b>1.13%</b>（1-b85K→1-c5K 中位相对距离 0.0113），"
          "而官方 1-c 与自训 1-c 的距离是 <b>1.2691</b> —— 差 <b>112 倍</b>。"
          "1-c 的 lr=2e-5、warmup=0，本质是微调，起点质量被大量继承。",
     "src": "_probe_off3.py：三方权重距离（appearance 主干 163 键）"},
    {"tag": "实测", "t": "1-b 阶段让情况变差，gaussian_decoder 偏离最远",
     "d": "与官方 1-c 的中位距离：1-a120K <b>1.0683</b> → 1-b85K <b>1.1951</b>（+0.127）。"
          "按模块：<code>gaussian_decoder</code> 0.4073→0.7849（<b>+0.378</b>）、"
          "<code>dpt_head</code> 1.1365→1.3509（+0.214）、<code>resize_block</code> +0.094；"
          "仅 <code>merge_block</code> 改善（−0.230）。",
     "src": "_probe_chain2.py：按模块分组的中位相对距离"},
    {"tag": "实测", "t": "官方 1-b 也是 85K，不是 120K",
     "d": "官方 <code>app_backbone_finetune.yaml</code> 第 5 行原话："
          "<code># The released Stage 1 was initialised from the 85k-step checkpoint of this run.</code>"
          "官方 <code>train_steps: 120000</code> 是配置上限，发布版 Stage 1 用的是 85k 档。"
          "自训的 <code>stop_steps: 85000</code> <b>与官方一致</b>。",
     "src": "FineSplat/src/configs/DL3DV/train/stage1/app_backbone_finetune.yaml:5"},
    {"tag": "实测", "t": "官方 4 桶 1-c 完全能跑，减桶前提失效",
     "d": "8 卡、官方 batch 原值、20 步、不存 ckpt：<b>full（[6,12,24,32]）跑满 20 步，"
          "零 OOM、零重试耗尽、5.22s/步、psnr 25.578</b>。"
          "单桶 b24 4.05s/psnr 29.025、b32 4.56s/psnr 26.970，均零 OOM，显存 44-47/80 GB。"
          "⇒「因 OOM 放弃 24v/32v 桶」的授权前提在 grad-checkpoint 修复后<b>已不成立</b>。",
     "src": "83_probe_1c_24v32v.sh；/data/sata/00950754/probe_1c_buckets/full2_20.log"},
    {"tag": "实测", "t": "暖启动假设证伪",
     "d": "用官方 <code>mvp.pt</code> 的 160 个同形主干暖启动 1-a，与随机初始化各跑 200 步。"
          "逐点配对 105 个同一步数点：warm 臂 loss 更低仅 <b>2 点（2%）</b>、psnr 更高仅 5 点（5%）。"
          "分段：前 100 步 cold 反而低 0.0176；后 100 步基本持平。"
          "⇒「官方 1-a 用了 mvp.pt 暖启动」<b>不成立</b>。",
     "src": "81_compare_warmstart_ab.py；warmstart_ab/{warm,cold}_200.log"},
    {"tag": "实测", "t": "1-a 与 1-b 都在 60K 后饱和——是「中途停」不是「一直慢」",
     "d": "1-a 25 档（ctx6 口径）：峰值 <b>100K = 19.9507</b>，120K 回落 −0.029。"
          "1-b 17 档：峰值 <b>70K = 21.1468</b>，85K 回落 −0.062。"
          "分段效率（每 5K）：1-a 60K→120K <b>+0.0282</b>、1-b 60K→85K <b>−0.0062</b>；"
          "而 1-c 换训练方式后 5000 步涨 <b>+2.2456 dB</b>（是 1-b 末段的 362 倍）。"
          "⇒ 两段都收敛到了平台，1-a 的饱和值 19.95 是整条链的天花板起点。",
     "src": "86_eval_1a_curve.sh；ctx_fit_1a（25 档）+ ctx_fit_1b（17 档）"},
    {"tag": "实测", "t": "1-a 前 40K 步几乎没学到东西",
     "d": "<code>ctx−tgt ≤ 0.02</code> 的档位只有 4 个（5000/10000/12000/<b>30000</b>），"
          "<b>全部在 40K 之前</b>；40K 后 <code>ctx−tgt</code> 单调升到 1.10、"
          "<code>ge_ratio</code> 从 0.04 升到 0.58。"
          "<code>ctx ≈ tgt</code> 说明模型此时连输入视角都重建不好"
          "（50 号判读：偏 A）。30K 掉 2.17 dB 已排查<b>不是 ckpt 损坏</b>"
          "（25/25 可加载、0 NaN、范数单调、与相邻档距离对称）。",
     "src": "ctx_fit_1a/step*/summary.json；1-a ckpt 逐份 torch.load 校验"},
]

EXCLUDED = [
    ("口径错位", "✅ 排除", "同为 monitor31 / 31 场景 / 6 视角 / 剥 pose；官方 step=5000 语义一致"),
    ("键结构不同", "✅ 排除", "914 键、0 形状差异、gaussian_decoder.1.weight 同为 (92,1024)"),
    ("1-a 步数不足", "✅ 排除", "自训 1-a 跑满 120000（1a_r2.log 末步 120000，ckpt 齐全）"),
    ("1-a 没收敛", "✅ 排除", "loss 0.1403→0.0732 单调下降，psnr 15.07→20.21，120K 仍在降"),
    ("1-b 步数不足", "✅ 排除", "官方发布版也是 85k（yaml:5 原话）；自训 85K 内部 param_update_step=85000"),
    ("1-b 换头失败", "✅ 排除", "日志打印 8 次 Converted pretrained（16→4 gaussians/patch），非随机初始化"),
    ("数据清单不同", "✅ 排除", "官方 10350 / 自训 10347，差的 3 个场景本机无数据，剔除合理"),
    ("24/32 视角缺失", "⚠️ 非主因", "测试只用 6 视角，训练有 6 桶，分布匹配；且 4 桶实测可跑"),
    ("官方 1-a 暖启动", "✅ 证伪", "暖启动对照 200 步，warm 臂仅 2/105 点更优"),
]

BUGS = [
    ("正则未行首锚定", "re.sub(r'checkpoint_every: \\d+') 匹配到 grad_checkpoint_every: 1 的<b>后缀</b>，"
     "把它改成 20 → 梯度检查点关闭 → 四个变体全部 OOM。症状迷惑：1-c 正式训练同配置跑满 5000 步零 OOM，"
     "而只改了 train_steps/checkpoint_every 的变体却 OOM。",
     "加 <code>^(\\s*)</code> 行首锚定 + 生成后硬门断言 grad_checkpoint_every == 1"),
    ("heredoc 吃掉反斜杠", "正则里写 <code>/n</code> 而非 <code>\\n</code> → res_dict 替换<b>从未生效</b>，"
     "full 是 4 桶配 2 条 → sampler 抽第 3/4 桶索引越界 → 重试 10 次耗尽。"
     "这是 full 之前失败的<b>唯一</b>原因，修正后一次跑通。",
     "改用逐行重建（不依赖转义）+ 硬校验 res_dict 条数 == 桶数"),
    ("pgrep 自匹配", "<code>pgrep -cf \"1c_$TAG.yaml\"</code> 匹配到脚本自己的命令行，永不为 0 → "
     "误判「残留」而中止。baseline 明明 rc=0/OOM=0/20 步跑完却被判中止。",
     "改用 <code>ps | grep \"python .*src\\.commands\\.train\"</code> 精确匹配 rank"),
    ("存 ckpt 触发 sata QoS 限流", "baseline 跑满 20 步后保存 23.46 GB ckpt，进程 <code>wchan=rq_qos_wait</code>、"
     "<code>Ds</code> 不可中断、<code>kill -9</code> 无效，还占着 GPU0 47 GB 污染后续变体的 OOM 判定。",
     "探针 <code>checkpoint_every: 999999999</code> 不存 ckpt + 残留 rank 门"),
    ("glob 层级少一层", "目录是 <code>6v/&lt;run_label&gt;/&lt;run_ts&gt;/&lt;scene&gt;/metrics.json</code>（四层），"
     "写成三层 → 命中 0 份；兜底 recursive 又把<b>两个 run</b> 混在一起，"
     "导致逐场景配对算出 −5.15 而汇总差是 −2.90，两个数字自相矛盾。",
     "按 run_label 精确定位 + 断言 run_ts 唯一 + 自洽门（逐场景均值必须 == 汇总）"),
    ("open() 截断后抛异常", "heredoc 里写 <code>open(p, \"w\", newline=\"\\\\n\")</code>，反斜杠被吃掉成字面两字符，"
     "<code>open()</code> <b>先截断文件</b>再抛 <code>ValueError: illegal newline value</code> → "
     "脚本变 0 字节且无法恢复（未提交过 git）。",
     "改文件一律用 Write/Edit 工具；必须用 Python 时先写临时文件再 <code>os.replace</code>"),
    ("ckpt 文件名位数写错", "86 号用 <code>printf \"%012d\"</code> 拼路径，但实际文件名是 <b>16 位</b>"
     "零填充（<code>ckpt_0000000000120000.pt</code>）→ 拼出 <code>ckpt_000000120000.pt</code>，"
     "所有档位都报「无 ckpt，跳过」却 <b>rc=0</b>，看起来像跑通了其实一档没跑。",
     "改 16 位 + 加两道硬门：① 每档必须能在磁盘找到 ckpt ② 零结果必须 <code>exit 1</code>"),
    ("summary.json 路径假设错", "按 <code>ctx_fit_1b</code> 的结构找 <code>step*/ctxfit/summary.json</code>，"
     "但 86 号的输出是 <code>step*/summary.json</code>（<code>ctxfit/</code> 是 1-b 那次的额外包装层）"
     "→ 明明 31 场景全跑完、tgt=19.922，却判「产物缺失」。",
     "50 号把 <code>--out</code> 当最终目录；路径以实际产物为准，不照抄另一批的结构"),
]

# 官方 vs 自训配置对照
CONFIG_DIFF = [
    ("1-a num_views", "[6, 12, 24, 32]", "[6, 12, 24, 32]", "一致"),
    ("1-a target_views", "[6, 6, 8, 4]", "[6, 6, 8, 4]", "一致"),
    ("1-a batch_size_per_gpu", "[32, 16, 8, 8]", "[32, 16, 8, 8]", "一致"),
    ("1-a train_steps", "120000", "120000", "一致（自训跑满）"),
    ("1-b train_steps", "120000（发布版用 85k）", "120000 + stop_steps 85000", "一致"),
    ("1-b resume_ckpt", "1-a 120000", "自训 1-a 120000", "一致"),
    ("1-c num_views", "[6, 12, 24, 32]", "**[6, 12]**", "🔴 缺 24/32 桶"),
    ("1-c target_views", "[6, 6, 6, 1]", "**[6, 6]**", "🔴 缺 2 桶"),
    ("1-c batch_size_per_gpu", "[4, 2, 1, 1]", "**[4, 2]**", "🔴 缺 2 桶"),
    ("1-c train_steps", "5000", "5000", "一致"),
    ("1-c lr / warmup", "2e-5 / 0", "2e-5 / 0", "一致"),
    ("1-c grad_checkpoint_every", "1", "1", "一致（补丁已应用）"),
    ("训练清单行数", "10350", "10347", "差 3 个（本机无数据）"),
]


def svg_line(rows, key, w=560, h=180, color="#2563eb", title=""):
    """手绘 SVG 折线（无第三方库）。rows: [{step, <key>}]"""
    if not rows:
        return '<div class="empty">无数据</div>'
    xs = [r["step"] for r in rows]
    ys = [r[key] for r in rows]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    if x1 == x0:
        x1 = x0 + 1
    if y1 == y0:
        y1 = y0 + 1e-9
    pad = 34
    pw, ph = w - 2 * pad, h - 2 * pad

    def px(x):
        return pad + (x - x0) / (x1 - x0) * pw

    def py(y):
        return pad + ph - (y - y0) / (y1 - y0) * ph

    pts = " ".join("%.1f,%.1f" % (px(x), py(y)) for x, y in zip(xs, ys))
    out = ['<svg viewBox="0 0 %d %d" class="chart" role="img" aria-label="%s">' % (w, h, title)]
    out.append('<rect x="0" y="0" width="%d" height="%d" fill="#fff" rx="6"/>' % (w, h))
    for i in range(5):
        yy = pad + ph * i / 4
        out.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" stroke="#e2e8f0" stroke-width="1"/>'
                   % (pad, yy, pad + pw, yy))
    out.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="2" '
               'stroke-linejoin="round"/>' % (pts, color))
    out.append('<text x="%d" y="%d" font-size="11" fill="#64748b">%s</text>' % (pad, pad - 8, title))
    out.append('<text x="%d" y="%d" font-size="10" fill="#64748b">%s</text>' % (pad, h - 8, x0))
    out.append('<text x="%d" y="%d" font-size="10" fill="#64748b" text-anchor="end">%s</text>'
               % (pad + pw, h - 8, x1))
    out.append('<text x="4" y="%d" font-size="10" fill="#64748b">%.4g</text>' % (pad + 4, y1))
    out.append('<text x="4" y="%d" font-size="10" fill="#64748b">%.4g</text>' % (pad + ph, y0))
    out.append("</svg>")
    return "".join(out)


def agg(rows, width):
    """按步数窗口聚合（均值），用于画曲线。"""
    import statistics
    if not rows:
        return []
    top = rows[-1]["step"]
    out, lo = [], 0
    while lo < top:
        seg = [r for r in rows if lo < r["step"] <= lo + width]
        if seg:
            out.append({"step": lo + width,
                        "loss": statistics.mean(r["loss"] for r in seg),
                        "psnr": statistics.mean(r["psnr"] for r in seg),
                        "l2": statistics.mean(r["l2"] for r in seg),
                        "lr": statistics.mean(r["lr"] for r in seg)})
        lo += width
    return out


CSS = """
:root{--bg:#f8fafc;--card:#fff;--line:#e2e8f0;--ink:#0f172a;--sub:#64748b;
--red:#dc2626;--green:#059669;--amber:#d97706;--blue:#2563eb;}
*{box-sizing:border-box}
body{margin:0;padding:32px 18px 60px;font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",
"PingFang SC","Microsoft YaHei",Roboto,sans-serif;background:var(--bg);color:var(--ink);
line-height:1.6;font-size:14px}
.wrap{max-width:1060px;margin:0 auto}
h1{font-size:1.5rem;margin:0 0 4px}
h2{font-size:1.12rem;margin:34px 0 10px;padding-bottom:6px;border-bottom:2px solid var(--line)}
h3{font-size:.98rem;margin:20px 0 8px;color:#334155}
.sub{color:var(--sub);font-size:.86rem;margin-bottom:22px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin:12px 0}
.kpi{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:14px 0}
.kpi>div{background:#fff;border:1px solid var(--line);border-radius:8px;padding:11px 13px}
.kpi .n{font-size:1.35rem;font-weight:700;line-height:1.2}
.kpi .l{font-size:.76rem;color:var(--sub);margin-top:2px}
.bad{color:var(--red)}.good{color:var(--green)}.warn{color:var(--amber)}
.tag{display:inline-block;font-size:.7rem;font-weight:700;padding:1px 7px;border-radius:9px;
color:#fff;margin-right:6px;vertical-align:1px}
.t-实测{background:var(--blue)}.t-推断{background:var(--amber)}.t-未核实{background:#64748b}
table{width:100%;border-collapse:collapse;font-size:.84rem;margin:8px 0}
th,td{border:1px solid var(--line);padding:5px 8px;text-align:left;vertical-align:top}
th{background:#f1f5f9;font-weight:600}
code{background:#f1f5f9;padding:1px 5px;border-radius:4px;font-size:.86em;
font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.chart{width:100%;height:auto;display:block}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}
@media(max-width:760px){.grid2{grid-template-columns:1fr}}
.empty{color:var(--sub);font-size:.84rem;padding:10px}
.src{font-size:.76rem;color:var(--sub);margin-top:6px}
.flag{background:#fef2f2;border-left:3px solid var(--red);padding:9px 12px;margin:10px 0;
font-size:.86rem;border-radius:0 6px 6px 0}
.ok{background:#f0fdf4;border-left:3px solid var(--green);padding:9px 12px;margin:10px 0;
font-size:.86rem;border-radius:0 6px 6px 0}
ul{margin:6px 0;padding-left:20px}li{margin:3px 0}
"""


def build(d):
    """组装 HTML 片段列表。"""
    a1 = agg(d["1a_curve"], 10000)
    b1 = agg(d["1b_curve"], 10000)
    c1 = agg(d["1c_curve"], 500)
    ev = d["1b_eval"]
    aev = d.get("1a_eval", [])
    ack = d.get("1a_ckpt", [])
    bk = d["buckets"]
    ws = d["warmstart"]

    P = []
    P.append('<!DOCTYPE html><html lang="zh-CN"><head><meta charset="UTF-8">')
    P.append('<meta name="viewport" content="width=device-width,initial-scale=1">')
    P.append("<title>FineSplat Stage-1 诊断报告</title>")
    P.append("<style>%s</style></head><body>" % CSS)
    P.append('<div class="wrap">')

    P.append("<h1>FineSplat Stage-1 诊断报告</h1>")
    P.append('<div class="sub">主线：按官方配置 + 官方数据集重训，效果是否与官方一致 · '
             '数据采集 2026-12-12 · 全部数字可回原文核对</div>')

    # ---- KPI ----
    P.append('<div class="kpi">')
    P.append('<div><div class="n bad">−2.9012 dB</div>'
             '<div class="l">自训 1-c 5K vs 官方（PSNR）</div></div>')
    P.append('<div><div class="n bad">0 / 31</div><div class="l">自训逐场景胜出</div></div>')
    P.append('<div><div class="n">112×</div>'
             '<div class="l">权重距离 / 1-c 自身变化量</div></div>')
    P.append('<div><div class="n good">4 / 4</div><div class="l">官方 4 桶探针跑通</div></div>')
    P.append('<div><div class="n bad">2 / 17</div><div class="l">1-b ckpt 损坏</div></div>')
    P.append("</div>")

    P.append('<div class="flag"><b>主线结论：目前还不能说「与官方一致」。</b>'
             '自训 1-c 5K 为 23.3302，官方 <code>stage1_224res.pt</code> 为 26.2314，'
             '同口径差 2.9012 dB，31 个场景无一反超。'
             '差距几乎全部继承自 1-b 起点（1-c 5000 步只改权重 1.13%），'
             '但<b>根因仍未定位</b>——官方 1-a/1-b 权重均未发布，无法直接比对。</div>')

    # ---- 1. 结论 ----
    P.append("<h2>1. 核心结论（每条标出处）</h2>")
    for c in CONCLUSIONS:
        P.append('<div class="card">'
                 '<div><span class="tag t-%s">%s</span><b>%s</b></div>'
                 '<div style="margin-top:6px">%s</div>'
                 '<div class="src">出处：%s</div></div>'
                 % (c["tag"], c["tag"], c["t"], c["d"], c["src"]))

    # ---- 2. 三段曲线 ----
    P.append("<h2>2. 三段训练曲线</h2>")
    P.append('<div class="flag"><b>⚠️ 日志缺口（必须知道）：</b>'
             '<ul><li><b>1-a</b>：<code>1a_r2.log</code> 只从 step <b>25001</b> 起'
             '（前 25K 步日志不在），到 120000 完整。</li>'
             '<li><b>1-b</b>：<code>1b_formal.log</code> 末步 <b>57800</b>'
             '（mtime 12-08 22:03），而 85K ckpt 是 12-09 18:10 落盘 ⇒ '
             '<b>57800→85000 那 27200 步的日志不存在</b>。'
             '85K 段只能用 <code>ctx_fit_1b</code> 评测与 ckpt 内部 '
             '<code>param_update_step</code> 佐证。</li></ul></div>')
    P.append('<div class="grid2">')
    P.append('<div class="card"><h3>1-a（120K，8 卡）</h3>%s%s</div>'
             % (svg_line(a1, "psnr", title="训练 psnr（每 10K 均值）"),
                svg_line(a1, "loss", title="训练 loss（每 10K 均值）", color="#dc2626")))
    P.append('<div class="card"><h3>1-b（85K，8 卡）</h3>%s%s</div>'
             % (svg_line(b1, "psnr", title="训练 psnr（每 10K 均值，止于 57800）",
                         color="#7c3aed"),
                svg_line(b1, "loss", title="训练 loss（每 10K 均值，止于 57800）",
                         color="#dc2626")))
    P.append("</div>")
    P.append('<div class="card"><h3>1-c（5000 步，8 卡，lr 2e-5 / warmup 0）</h3>'
             '<div class="grid2">%s%s</div></div>'
             % (svg_line(c1, "psnr", title="训练 psnr（每 500 步均值）", color="#059669"),
                svg_line(c1, "loss", title="训练 loss（每 500 步均值）", color="#dc2626")))

    # ---- 2b. 1-a 全档评测 ----
    if aev:
        P.append("<h2>2b. 1-a 25 档评测（ctx6 口径，31 场景）</h2>")
        P.append('<div class="card">%s' % svg_line(
            [{"step": r["step"], "psnr": r["tgt_psnr"]} for r in aev], "psnr",
            w=980, h=220,
            title="tgt_psnr 随步数（峰值 100K = 19.9507，120K 回落到 19.9215）"))
        P.append('<table><tr><th>step</th><th>tgt_psnr</th><th>ctx_psnr</th>'
                 '<th>ctx−tgt</th><th>ge_ratio</th></tr>')
        abest = max(aev, key=lambda r: r["tgt_psnr"])
        for r in aev:
            mark = ' <b class="good">← 峰值</b>' if r is abest else ""
            gap = r.get("ctx_minus_tgt") or 0
            ge = r.get("tgt_ge_ratio") or 0
            warn = ' <b class="bad">⚠️ ctx≈tgt</b>' if gap <= 0.02 else ""
            P.append('<tr><td>%d%s</td><td>%.4f</td><td>%.4f</td>'
                     '<td class="%s">%.4f</td><td>%.4f%s</td></tr>'
                     % (r["step"], mark, r["tgt_psnr"], r["ctx_psnr"],
                        "bad" if gap <= 0.02 else "", gap, ge, warn))
        P.append("</table>")
        P.append('<div class="ok"><b>1-a 峰值 100K = 19.9507，120K = 19.9215（回落 −0.029）</b>'
                 '——与历史记录「交付取 100K 而非训练终点」完全吻合。</div>')
        P.append('<div class="flag"><b>🔴 前 40K 步几乎没学到东西</b>：'
                 '<code>ctx−tgt ≤ 0.02</code> 的档位只有 4 个（5000 / 10000 / 12000 / '
                 '<b>30000</b>），<b>全部在 40K 之前</b>。'
                 '40K 后 <code>ctx−tgt</code> 单调升到 1.10、'
                 '<code>ge_ratio</code> 从 0.04 升到 0.58。'
                 '<code>ctx ≈ tgt</code> 说明模型此时<b>连输入视角都重建不好</b>'
                 '（50 号判读：偏 A，瓶颈不在跨视角）。</div>')
        P.append('<div class="flag"><b>30K 掉 2.17 dB 已排查，不是 ckpt 损坏</b>：'
                 '25/25 份 ckpt 全部可加载、0 个键含 NaN/Inf、'
                 '权重范数单调增长（22.21→22.50→22.79）、与相邻档距离对称、'
                 '训练日志无 skip/非有限标记。'
                 '⇒ 是<b>前 40K 步训练本身不稳定</b>的最后一个表现，不影响主线结论。</div>')
        P.append('<div class="src">数据源：'
                 '<code>/data/sata/00950754/ctx_fit_1a/step*/summary.json</code>'
                 '（25 档，86 号产出）；ckpt 校验 '
                 '<code>stage1_formal/ckpt_1a/*.pt</code>（25 份，0 损坏）</div></div>')

    # ---- 3. 1-b 全档评测 ----
    P.append("<h2>3. 1-b 17 档评测（服务器 50 号 ctx-fit 口径，31 场景）</h2>")
    P.append('<div class="card">%s' % svg_line(
        [{"step": r["step"], "psnr": r["tgt_psnr"]} for r in ev], "psnr",
        w=980, h=220,
        title="tgt_psnr 随步数（峰值 70K = 21.1468，85K 回落到 21.0846）"))
    P.append('<table><tr><th>step</th><th>tgt_psnr</th><th>ctx_psnr</th>'
             '<th>ctx−tgt</th><th>tgt 相对 flat 增益</th></tr>')
    best = max(ev, key=lambda r: r["tgt_psnr"])
    for r in ev:
        mark = ' <b class="good">← 峰值</b>' if r is best else ""
        P.append('<tr><td>%d%s</td><td>%.4f</td><td>%.4f</td><td>%.4f</td>'
                 '<td>%.4f</td></tr>'
                 % (r["step"], mark, r["tgt_psnr"], r["ctx_psnr"],
                    r["ctx_minus_tgt"], r["tgt_gain"]))
    P.append("</table>")
    P.append('<div class="ok"><b>1-b 在 70K 达峰值 21.1468，85K 是 21.0846（距峰 −0.062）</b>'
             '——85K 已在过拟合下降段。官方选 85K 而非 70K 的理由未说明。</div>')
    P.append('<div class="src">数据源：'
             '<code>/data/sata/00950754/ctx_fit_1b/step*/ctxfit/summary.json</code>'
             '（17 档，由 84 号抓取）</div></div>')

    # ---- 4. 1-b ckpt 完整性 ----
    P.append("<h2>4. 1-b ckpt 完整性（2 份损坏）</h2>")
    P.append('<div class="flag">逐份 <code>torch.load</code> 校验 17 份，'
             '<b>2 份报 <code>OSError: [Errno 5] Input/output error</code></b>'
             '（磁盘 IO 错误，与历史记录的 115K corrupted 同类）。'
             '⚠️ <code>sha256_partial</code> 只算大小 + 首尾 16MB，'
             '<b>查不出中间块损坏</b>，交付前必须全量 <code>sha256sum</code>。</div>')
    P.append('<table><tr><th>ckpt</th><th>大小</th><th>状态</th><th>step</th><th>LR</th></tr>')
    for x in d["1b_ckpt"]:
        if x["ok"]:
            lr = "%.3e" % x["last_lr"] if x.get("last_lr") else "-"
            P.append('<tr><td><code>%s</code></td><td>%.2f GB</td>'
                     '<td class="good">✅</td><td>%s</td><td>%s</td></tr>'
                     % (x["name"], x["size_gb"], x.get("step"), lr))
        else:
            P.append('<tr><td><code>%s</code></td><td>%.2f GB</td>'
                     '<td class="bad">❌ %s</td><td colspan="2">—</td></tr>'
                     % (x["name"], x["size_gb"], x["err"][:70]))
    P.append("</table>")
    P.append('<div class="src">85K（1-c 的起点）与 70K/80K 均完好，损坏不影响主线数字。</div>')

    # ---- 5. 桶探针 ----
    P.append("<h2>5. 官方 4 桶探针：24v/32v 完全能跑</h2>")
    P.append('<div class="card"><table><tr><th>变体</th><th>桶</th><th>batch</th>'
             '<th>步速</th><th>末步 psnr</th><th>OOM</th></tr>')
    bmeta = {"baseline": ("[6, 12]", "[4, 2]"), "b24": ("[24]", "[1]"),
             "b32": ("[32]", "[1]"), "full": ("[6, 12, 24, 32]", "[4, 2, 1, 1]")}
    for k in ("baseline", "b24", "b32", "full"):
        if k not in bk:
            continue
        v = bk[k]
        nv, bs = bmeta[k]
        P.append('<tr><td><code>%s</code></td><td><code>%s</code></td><td><code>%s</code></td>'
                 '<td>%.2fs</td><td>%.3f</td><td class="%s">%d</td></tr>'
                 % (k, nv, bs, v["iter_last"], v["psnr_last"],
                    "good" if v["oom"] == 0 else "bad", v["oom"]))
    P.append("</table>")
    P.append('<div class="ok"><b>结论：官方 4 桶 1-c 完全能跑</b>'
             '（8 卡、官方 batch 原值、20 步，显存 44-47/80 GB，零 OOM）。'
             '⇒「因 OOM 放弃 24v/32v 桶」的授权前提在 grad-checkpoint 修复后'
             '<b>已不成立</b>。</div>')
    P.append('<div class="flag"><b>但这不解释 2.90 dB 差距</b>：测试只用 6 视角输入，'
             '训练有 6 视角桶，分布匹配——减桶<b>不该</b>影响 6 视角测试性能。'
             '补齐 4 桶对 6 视角测试的增益应为 0 或极小。</div>')
    P.append('<div class="src">数据源：'
             '<code>/data/sata/00950754/probe_1c_buckets/{baseline,b24,b32}_20.log</code>'
             '、<code>full2_20.log</code>（修正 res_dict 后重跑）</div></div>')

    # ---- 6. 暖启动 ----
    P.append("<h2>6. 暖启动假设：证伪</h2>")
    P.append('<div class="card">')
    if ws:
        P.append('<table><tr><th>臂</th><th>前 20 步 loss</th><th>末 20 步 loss</th>'
                 '<th>前 20 步 psnr</th><th>末 20 步 psnr</th></tr>')
        for k in ("warm", "cold"):
            if k not in ws:
                continue
            v = ws[k]
            P.append('<tr><td><code>%s</code></td><td>%.4f</td><td>%.4f</td>'
                     '<td>%.3f</td><td>%.3f</td></tr>'
                     % (k, v["loss_first20"], v["loss_last20"],
                        v["psnr_first20"], v["psnr_last20"]))
        P.append("</table>")
    P.append('<div class="flag">逐点配对 105 个同一步数点：warm 臂 loss 更低仅 '
             '<b>2 点（2%）</b>、psnr 更高仅 5 点（5%）。'
             '分段看前 100 步 <b>cold 反而低 0.0176</b>。'
             '⇒「官方 1-a 用了 <code>mvp.pt</code> 暖启动」<b>不成立</b>。</div>')
    P.append('<div class="src">81_compare_warmstart_ab.py；'
             '<code>warmstart_ab/{warm,cold}_200.log</code>'
             '（各 200 步，8 卡，官方 batch 原值）</div></div>')

    # ---- 7. 配置对照 ----
    P.append("<h2>7. 官方 vs 自训 配置逐项对照</h2>")
    P.append('<table><tr><th>项</th><th>官方</th><th>自训</th><th>判定</th></tr>')
    for name, off, mine, verdict in CONFIG_DIFF:
        cls = "bad" if "🔴" in verdict else "good"
        P.append('<tr><td>%s</td><td><code>%s</code></td><td><code>%s</code></td>'
                 '<td class="%s">%s</td></tr>' % (name, off, mine, cls, verdict))
    P.append("</table>")
    P.append('<div class="src">官方：'
             '<code>FineSplat/src/configs/DL3DV/train/stage1/*.yaml</code>；'
             '自训：<code>/data/sata/00950754/stage1_formal/yaml/{1a,1b,1c}.yaml</code>'
             '</div>')

    # ---- 8. 已排除 ----
    P.append("<h2>8. 已排除项</h2>")
    P.append('<table><tr><th>假设</th><th>判定</th><th>依据</th></tr>')
    for hyp, verdict, basis in EXCLUDED:
        cls = "good" if "✅" in verdict else "warn"
        P.append('<tr><td>%s</td><td class="%s">%s</td><td>%s</td></tr>'
                 % (hyp, cls, verdict, basis))
    P.append("</table>")

    # ---- 9. 未定位 ----
    P.append("<h2>9. 仍未定位的根因</h2>")
    P.append('<div class="card">')
    P.append("<p>已排除 9 项后，<b>2.9012 dB 的来源仍未确定</b>。核心障碍：</p>")
    P.append('<div class="flag"><b>官方只发布了 1-c 终点 <code>stage1_224res.pt</code>，'
             '1-a（<code>appearance_backbone_pretrain</code>）与 1-b'
             '（<code>appearance_backbone.pt</code>）均未发布。</b>'
             '因此无法直接比对「我们的 1-b 85K」与「官方 1-b 85K」——'
             '而权重距离显示差距正是从 1-b 阶段拉开的。</div>')
    P.append("<h3>已知的反常现象</h3><ul>")
    P.append("<li><b>1-a 与 1-b 都在 60K 后饱和</b>：1-a 峰值 100K=19.9507、"
             "1-b 峰值 70K=21.1468，之后都单调回落。"
             "而 1-c 换训练方式（联合训练 + DA3 + lr 降到 2e-5）后 5000 步涨 2.2457 dB，"
             "是 1-b 末段效率的 <b>362 倍</b>。"
             "⇒ <b>不是「训得慢」，是收敛到了错误的平台。</b></li>")
    P.append("<li><b>1-a 前 40K 步几乎没学到东西</b>：<code>ctx−tgt ≤ 0.02</code> 的 4 个档位"
             "全在 40K 前，<code>ge_ratio</code> 只有 0.04~0.20；"
             "真正的学习发生在 40K~100K（占 120K 的 1/2）。</li>")
    P.append("<li><b>1-b 涨得慢</b>：从 1-a 120K（19.9215）到 1-b 85K（21.0845），"
             "85000 步只涨 <b>1.16 dB</b>；而 1-c 从 21.0845 到 23.3302，"
             "<b>只 5000 步就涨 2.2457 dB</b>（约 2 倍）。</li>")
    P.append("<li><b>1-b 阶段把 <code>gaussian_decoder</code> 推离官方最远</b>"
             "（0.4073→0.7849，+0.378）——而 1-b 正是换头的阶段"
             "（224 行 gpp16/SH0 → 92 行 gpp4/SH1）。</li>")
    P.append("<li><b>1-b 85K 不是峰值</b>：峰值在 70K（21.1468），85K 已回落 0.062。</li>")
    P.append("</ul>")
    P.append("<h3>无法从权重距离区分的两种解释</h3><ul>")
    P.append("<li>① 1-b 训练方向与官方不同（真的训歪了）</li>")
    P.append("<li>② 1-b 换头时我们的头从<b>自训</b> 1-a 转换、"
             "官方从<b>官方</b> 1-a 转换，起点不同自然距离大</li>")
    P.append("</ul>")
    P.append('<div class="src">⚠️ 这两条<b>无法用现有数据区分</b>，'
             '需要官方 1-a 或 1-b 权重才能判定。</div>')
    P.append("</div>")

    # ---- 10. bug ----
    P.append("<h2>10. 本轮探针踩的 8 个 bug（教训）</h2>")
    P.append('<div class="card"><table><tr><th>bug</th><th>现象</th><th>修法</th></tr>')
    for name, phen, fix in BUGS:
        P.append('<tr><td><b>%s</b></td><td>%s</td><td>%s</td></tr>'
                 % (name, phen, fix))
    P.append("</table>")
    P.append('<div class="flag"><b>共同点：全部无声失败。</b>'
             '<code>re.sub</code> 改 yaml 的两个陷阱——未加行首锚定（后缀误匹配）、'
             'heredoc 吃掉反斜杠（整段替换失效）——都不报错，只是结果错。'
             '<b>必须：行首锚定 + 生成后硬校验关键键/条数。</b></div></div>')

    # ---- 11. 数据源 ----
    P.append("<h2>11. 数据源清单</h2>")
    P.append('<table><tr><th>用途</th><th>路径</th><th>范围</th></tr>')
    for key, label in (("1a_curve", "1-a 训练曲线"), ("1b_curve", "1-b 训练曲线"),
                       ("1c_curve", "1-c 训练曲线")):
        n = d["notes"][key]
        P.append('<tr><td>%s</td><td><code>%s</code></td>'
                 '<td>%d 条，step %s..%s</td></tr>'
                 % (label, n["path"], n["n_rows"], n["step_min"], n["step_max"]))
    P.append('<tr><td>1-a 25 档评测</td>'
             '<td><code>/data/sata/00950754/ctx_fit_1a/step*/summary.json</code></td>'
             '<td>25 档（86 号产出）</td></tr>')
    P.append('<tr><td>1-a ckpt</td>'
             '<td><code>/data/sata/00950754/stage1_formal/ckpt_1a/*.pt</code></td>'
             '<td>25 份，<b>0 损坏</b></td></tr>')
    P.append('<tr><td>1-b 17 档评测</td>'
             '<td><code>/data/sata/00950754/ctx_fit_1b/step*/ctxfit/summary.json</code></td>'
             '<td>17 档</td></tr>')
    P.append('<tr><td>1-b ckpt</td>'
             '<td><code>/data/sata/00950754/stage1_formal/ckpt_1b/*.pt</code></td>'
             '<td>17 份，2 损坏</td></tr>')
    P.append('<tr><td>桶探针</td>'
             '<td><code>/data/sata/00950754/probe_1c_buckets/*.log</code></td>'
             '<td>4 变体</td></tr>')
    P.append('<tr><td>暖启动对照</td>'
             '<td><code>/data/sata/00950754/warmstart_ab/{warm,cold}_200.log</code></td>'
             '<td>各 200 步</td></tr>')
    P.append('<tr><td>官方 1-c</td>'
             '<td><code>/data/00950754/repos/FineSplat/pretrained_weights/train/'
             'stage1_224res.pt</code></td><td>step=5000，914 键</td></tr>')
    P.append("</table>")
    P.append('<div class="src">抓取脚本：<code>finesplat/84_collect_diag_data.py</code>；'
             '1-a 评测：<code>finesplat/86_eval_1a_curve.sh</code>；'
             '本文件：<code>finesplat/85_make_diag_html.py</code></div>')

    P.append("</div></body></html>")
    return "\n".join(P)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="_stage1_diag.json")
    ap.add_argument("--out", default="STAGE1_DIAGNOSIS.html")
    a = ap.parse_args()

    d = json.load(open(a.data, encoding="utf-8"))
    html = build(d)

    # 先写临时文件再原子替换：避免 open() 参数出错时把目标文件截断成 0 字节
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(html)
    os.replace(tmp, a.out)
    print("✅ %s  %.1f KB" % (a.out, os.path.getsize(a.out) / 1e3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
