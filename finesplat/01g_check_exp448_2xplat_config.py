#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""01g_check_exp448_2xplat_config.py — exp448_p8_gpp64_2xplat.yaml 的语义断言。

## 为什么不能复用 01f

`01f_check_exp448_config.py` 的默认目标是 `exp448_p8_10v.server.yaml`（**MVP 路线**）：
`class_name: model.mvp.MVPModel`、`train_stage3.py` 动态桶、起点是 `mvp.pt` 转换产物。
本文件查的是 **FineSplat/2Xplat 路线**：`src.model.model.TwoExpertModel`、
`-m src.commands.train`、起点是 `stage1_224res.pt` 的 10 号迁移产物。
两条路线的 patch/gpp/高斯参数化完全不同（per-pixel xyz vs depth+image_offset），
断言项也大部分不同 —— 套用会得到「假通过」。

## 本脚本查什么（都是「写错不报错、只会静默走偏」的点）

| # | 断言 | 写错的后果 |
|---|---|---|
| 1 | `class_name` 必须是 `src.model.model.TwoExpertModel` | 换成 mvp 类 → 走错路线 |
| 2 | `gaussians_per_patch` 是完全平方数 | 官方补丁 `int(gpp**0.5)` 断言失败 |
| 3 | `side * stride == patch_size` | 官方补丁断言失败 |
| 4 | head 行数 = gpp × 23 = 1472 | 与 10 号迁移产物形状不符 → load 报 size mismatch |
| 5 | tokenizer 输入 = in_channels × patch² = 768 | 同上 |
| 6 | `grad_clip_norm` **必须存在** | `train.py::clip_and_step` 无条件读 → AttributeError |
| 7 | 三项相机损失权重必须为 0 | 注入 GT 后恒 0，但仍白跑 invert_SE3 + V×V 矩阵乘 |
| 8 | `num_views`/`target_views`/`res_dict`/`batch_size_per_gpu` 必须是**列表**且长度一致 | `BaseDataset` 只读列表，标量 → TypeError；长度不一致 → 桶错位 |
| 9 | `num_views[0] == 10` 且 `target_views[0] == 10` | 自重建语义靠两者相等 |
| 10 | `res_dict[0] == [448, 448]` 与 `data.resize_h/w` 一致 | 实际分辨率走 `res_dict`，不看 `resize_h`（后者只影响模型 width/height） |
| 11 | `group_size` 整除 `num_views[0]` | `_run_stage2_blocks` 的 rearrange 崩 |
| 12 | `stop_steps <= train_steps` | 补丁会 raise |
| 13 | `resume_ckpt` 必须为空字符串 | 指向迁移产物 → `auto_resume_job` 读 `checkpoint['model']` → KeyError（不在 try 里） |
| 14 | `reset_training_state` 为 true（首次启动） | 首次启动若 false，optimizer 用空状态 |
| 15 | `input == uniform`；`target ∈ {uniform(E1 自重建), random(E2/E3)}` | random 时 train 口径变为 ~82% held-out 混合（2026-12-12 放宽，见 docstring 下方说明） |
| 16 | `target_has_input == true` | false 时 target 帧会被从候选池剔除，自重建不成立 |
| 17 | `square_crop == true` | false 则 960×540 直接拉伸到 448²，宽高比压扁 |
| 18 | `da_model_weights_path` 为空 | 非空会尝试读 5.1G 权重（薄壳已覆盖该分支，但留着是隐患） |
| 19 | `mvp_weights_path` 为空（由调用方 override） | 本文件查的是仓库里的基线，值应为空 |
| 20 | 无重复键、无错段落（缩进层级） | yaml 后者覆盖前者，静默丢配置 |

## 断言 15 的历史与放宽（2026-12-12）

原设计（exp448 yaml:99-100 注释）：`uniform+uniform` 让 input/target 索引数学等价，
PSNR 口径可解释 —— 是**有意的历史设计**。2026-12-12 黄区诊断判定作弊几何已实际
发生（depth_collapse 命中），峰哥决策走 E3（lr 1e-5 + warmup 2000 + random target），
按 checklist 放宽断言 15 为「input 恒 uniform、target ∈ {uniform, random}」。
放宽后：uniform（E1）仍断言索引等价；random（E2/E3）打警告并断言组合合法；
其它值（kmeans/json_target 等）判失败。详见
`finesplat/E1_E2_E3_TRAINING_CONTROLS.md` §5.3/§7。

## 断言 12 的放宽（2026-12-14 晚）

原设计 `stop_steps != train_steps` 为硬门，防「把停机点当 horizon 用导致 lr 曲线变形」。
E4（MVP 加深×3）决定 stop=120000=train_steps=120000「跑满 horizon」：horizon 本身
没动，lr 曲线形状不变（前 80K 与 E3 完全一致），属**有意设计** → 该硬门降级为打印
⚠️ 提示后放行。`stop_steps <= train_steps` 硬门保留（补丁会 raise）。
详见 `finesplat/E4_DEPTH3X.md` §2 步数变更记录。

## 用法

    python 01g_check_exp448_2xplat_config.py
    python 01g_check_exp448_2xplat_config.py --config <path>

本机无 pyyaml 时自动降级为纯文本解析（与 01f 同款），有则额外 safe_load 交叉验证。
"""
from __future__ import annotations

import argparse
import os
import re
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(SCRIPT_DIR, "configs", "stage1", "exp448_p8_gpp64_2xplat.yaml")

# 与 10 号迁移脚本、官方 model.py 三方对齐的常量
SRC_TOK = (256, 192)          # 官方 stage1_224res.pt 的 image_tokenizer.1.weight
SRC_HEAD = (92, 1024)         # 官方 stage1_224res.pt 的 gaussian_decoder.1.weight
DST_TOK_IN = 768              # 12 × 8²
# 期望分辨率 / gpp 由 --expect-res / --expect-gpp 给出（默认 = E3 的 448 / 64，E3–E7 行为不变）。
# E8（768² / gpp16）用 `--expect-res 768 --expect-gpp 16`（方案 E8_1_768_P8_GPP16.md §2.4 #1）。
EXPECT_RES = 448
EXPECT_GPP = 64
EXPECT_APP_KEYS = 229         # 11 号薄壳自检的期望值


class Checker:
    def __init__(self, verbose: bool = True):
        self.n = 0
        self.fails: list[str] = []
        self.verbose = verbose

    def ok(self, cond: bool, msg: str, detail: str = "") -> bool:
        self.n += 1
        if cond:
            if self.verbose:
                print(f"  ✅ {msg}")
        else:
            print(f"  ❌ {msg}" + (f"  —— {detail}" if detail else ""))
            self.fails.append(msg)
        return bool(cond)

    def eq(self, got, want, msg: str) -> bool:
        return self.ok(got == want, msg, f"实得 {got!r}，期望 {want!r}")


# --------------------------------------------------------------------------- #
# 纯文本解析（无 pyyaml 时的降级路径）
# --------------------------------------------------------------------------- #

def parse_text(path: str) -> tuple[dict, list[str], dict]:
    """返回 (扁平键值 {dotted_key: 原始值字符串}, 重复键列表, 段落映射 {key: 段落})。

    只支持本配置用到的语法：缩进层级 + `key: value` + `- [a, b]` / `- a` 列表项。
    不处理锚点、多文档 —— 本配置不用。
    """
    flat: dict[str, str] = {}
    dups: list[str] = []
    section_of: dict[str, str] = {}
    stack: list[tuple[int, str]] = []      # (缩进, 键名)
    cur_list_key: str | None = None

    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            indent = len(line) - len(line.lstrip())
            body = line.strip()

            # 列表项
            if body.startswith("- "):
                if cur_list_key:
                    flat.setdefault(cur_list_key + "[]", "")
                    vals = flat[cur_list_key + "[]"]
                    flat[cur_list_key + "[]"] = (vals + "|" if vals else "") + body[2:].strip()
                continue

            m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.*)$", body)
            if not m:
                continue
            key, val = m.group(1), m.group(2).strip()

            # 弹栈到当前缩进
            while stack and stack[-1][0] >= indent:
                stack.pop()
            prefix = ".".join(k for _, k in stack)
            dotted = f"{prefix}.{key}" if prefix else key

            if val == "":
                # 可能是容器（列表或嵌套字典）。容器键也要记段落，否则
                # 「res_dict 写在 data 段」这类错检不出来。
                section_of[dotted] = prefix.split(".")[0] if prefix else "(root)"
                stack.append((indent, key))
                cur_list_key = dotted
                continue
            cur_list_key = None

            # 去掉行内注释（仅当 # 前有空格时，避免吃掉字符串里的 #）
            val = re.sub(r"\s+#.*$", "", val).strip()
            if dotted in flat:
                dups.append(dotted)
            flat[dotted] = val
            section_of[dotted] = prefix.split(".")[0] if prefix else "(root)"
    return flat, dups, section_of


def _unquote(v: str) -> str:
    v = v.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
        return v[1:-1]
    return v


def _as_bool(v: str):
    s = _unquote(v).lower()
    if s in ("true", "yes", "on"):
        return True
    if s in ("false", "no", "off"):
        return False
    return None


def _as_num(v: str):
    s = _unquote(v)
    try:
        return int(s)
    except ValueError:
        pass
    try:
        return float(s)
    except ValueError:
        return None


def _as_int_list(v: str) -> list[int] | None:
    """`[10]` / `[6, 12, 24, 32]` → 整数列表。"""
    s = _unquote(v)
    if not (s.startswith("[") and s.endswith("]")):
        return None
    inner = s[1:-1].strip()
    if not inner:
        return []
    try:
        return [int(x.strip()) for x in inner.split(",")]
    except ValueError:
        return None


def _as_pair_list(v: str) -> list[list[int]] | None:
    """`[448, 448]` → [[448,448]]；多项用 `|` 分隔（文本解析的产物）。"""
    out = []
    for chunk in _unquote(v).split("|"):
        chunk = chunk.strip()
        if not chunk:
            continue
        if not (chunk.startswith("[") and chunk.endswith("]")):
            return None
        inner = chunk[1:-1].strip()
        try:
            out.append([int(x.strip()) for x in inner.split(",")])
        except ValueError:
            return None
    return out or None


# --------------------------------------------------------------------------- #
# 主检查
# --------------------------------------------------------------------------- #

def main() -> int:
    global EXPECT_RES, EXPECT_GPP  # 由 --expect-res / --expect-gpp 覆写（必须在首次使用前声明）
    ap = argparse.ArgumentParser(description="exp448 2Xplat 配置语义断言")
    ap.add_argument("--config", default=DEFAULT)
    ap.add_argument("--quiet", action="store_true", help="只打印失败项")
    ap.add_argument("--expect-res", type=int, default=EXPECT_RES,
                    help="期望训练分辨率（res_dict[0] 与 resize_h/w），默认 448")
    ap.add_argument("--expect-gpp", type=int, default=EXPECT_GPP,
                    help="期望 gaussians_per_patch，默认 64；高斯头行数 = gpp × 23")
    args = ap.parse_args()
    EXPECT_RES, EXPECT_GPP = args.expect_res, args.expect_gpp
    dst_head_rows = EXPECT_GPP * 23

    if not os.path.isfile(args.config):
        print(f"❌ 配置不存在: {args.config}")
        return 2

    print(f"🔍 检查 {args.config}")
    c = Checker(verbose=not args.quiet)
    flat, dups, section_of = parse_text(args.config)

    def g(key: str, default: str | None = None) -> str | None:
        return flat.get(key, default)

    # ── 0. 解析方式 ──
    print("\n## 0. 解析")
    try:
        import yaml  # noqa: F401
        has_yaml = True
    except ImportError:
        has_yaml = False
    c.ok(True, f"文本解析完成（{len(flat)} 个叶子键）"
               + ("；pyyaml 可用，稍后交叉验证" if has_yaml else "；本机无 pyyaml，仅文本解析"))
    c.ok(not dups, "无重复键", f"重复: {sorted(set(dups))}")

    # ── 1. 路线身份 ──
    print("\n## 1. 路线身份（错这个后面全白搭）")
    # class_name 有两个合法值，取决于 yaml 是「仓库基线」还是「运行时生成」：
    #   基线（configs/stage1/exp448_p8_gpp64_2xplat.yaml）
    #     → src.model.model.TwoExpertModel        （官方原版）
    #   运行时（14/15 号用 setk 改写后）
    #     → src.commands.exp448_entry.KnownCameraTwoExpert
    #       这是 finesplat/12_register_known_camera_model.py 注册的**薄壳**：
    #       11 号的类由 _make_class() 动态生成，不在任何模块 __dict__ 里，
    #       所以必须注册成模块属性才能被官方 `importlib.import_module` 取到。
    #   ⚠️ 绝不能是 `model.mvp.MVPModel` / `model.mvp_offset.MVPModel`（MVP 路线）。
    _cn = _unquote(g("model.class_name", ""))
    _CN_OK = {
        "src.model.model.TwoExpertModel": "官方原版（仓库基线）",
        "src.commands.exp448_entry.KnownCameraTwoExpert": "已知相机薄壳（运行时）",
        # E5 级联（2026-12-15）：12b 注册的 CascadeTwoExpert，与 KC 共存同一
        # ENTRY_MODULE；yaml 仓库基线保留官方类名占位，运行时由 15 号改写
        "src.commands.exp448_entry.CascadeTwoExpert": "级联三段（E5 运行时）",
        # E7 随机背景+alpha loss（2026-12-16）：12c 注册的 AlphaBgTwoExpert，
        # 与 KC 共存同一 ENTRY_MODULE；运行时由 14b/15b 改写
        "src.commands.exp448_entry.AlphaBgTwoExpert": "随机背景+alpha loss（E7 运行时）",
        # E6 GT 深度监督（2026-12-17）：12d 注册的 DepthSupervisedTwoExpert，
        # 与 KC 共存同一 ENTRY_MODULE；运行时由 14/15 号（ENTRY=depth）改写
        "src.commands.exp448_entry.DepthSupervisedTwoExpert": "GT 深度监督（E6 运行时）",
        "src.commands.exp448_entry.A5TwoExpert": "A5 六源 RGB+深度+覆盖+Chamfer（运行时）",
    }
    c.ok(_cn in _CN_OK,
         f"class_name 是 2Xplat 路线的合法值（{_CN_OK.get(_cn, '未知')}）",
         f"实得 {_cn!r}；合法值：{sorted(_CN_OK)}；"
         f"**绝不能是 model.mvp.MVPModel / model.mvp_offset.MVPModel（那是 MVP 路线）**")
    c.ok("model.gaussians_per_patch" in flat,
         "model 段有 gaussians_per_patch（官方 model.py 原生没有，靠 offset 补丁）")

    # ── 2. 几何算术 ──
    print("\n## 2. 几何算术（必须与 10 号迁移产物对齐）")
    patch = _as_num(g("model.patch_size", ""))
    gpp = _as_num(g("model.gaussians_per_patch", ""))
    inch = _as_num(g("model.in_channels", ""))
    sh = _as_num(g("model.gaussians.sh_degree", ""))
    opd = _as_num(g("model.gaussians.opacity_degree", ""))

    if not c.ok(all(v is not None for v in (patch, gpp, inch, sh, opd)),
                "patch_size / gpp / in_channels / sh_degree / opacity_degree 都可解析",
                f"实得 {patch} {gpp} {inch} {sh} {opd}"):
        print("\n❌ 关键数值缺失，后续断言无法进行")
        return 1

    side_f = float(gpp) ** 0.5
    side = int(side_f)
    c.ok(abs(side_f - side) < 1e-9, f"gaussians_per_patch={gpp} 是完全平方数",
         f"sqrt={side_f}")
    stride = int(patch) // side if side else 0
    c.ok(side * stride == int(patch),
         f"side({side}) × stride({stride}) == patch_size({int(patch)})",
         "官方 offset 补丁里有这条 assert")

    color_dim = 3 * (int(sh) + 1) ** 2
    opacity_dim = 1 * (int(opd) + 1) ** 2
    per_gaussian = 1 + 2 + color_dim + 3 + 4 + opacity_dim
    c.eq(per_gaussian, 23, "per_gaussian = 1+2+color+3+4+opacity = 23")
    head_rows = int(gpp) * per_gaussian
    c.eq(head_rows, dst_head_rows,
         f"head 行数 = {int(gpp)}×{per_gaussian} = {dst_head_rows}（--expect-gpp {EXPECT_GPP}）")
    tok_in = int(inch) * int(patch) ** 2
    c.eq(tok_in, DST_TOK_IN,
         f"tokenizer 输入 = {int(inch)}×{int(patch)}² = {DST_TOK_IN}（与 10 号产物一致）")
    c.eq((int(patch), int(gpp)), (8, EXPECT_GPP),
         f"本实验自变量 patch=8 / gpp={EXPECT_GPP}")

    # ── 3. 训练入口硬依赖 ──
    print("\n## 3. 训练入口硬依赖（缺了会 AttributeError）")
    c.ok("training.grad_clip_norm" in flat,
         "training.grad_clip_norm 存在",
         "src/commands/train.py::clip_and_step 无条件读它")
    gc = _as_num(g("training.grad_clip_norm", ""))
    c.ok(gc is not None and gc > 0, f"grad_clip_norm 是正数（{gc}）")

    # ── 4. 相机损失必须置 0 ──
    print("\n## 4. 相机损失（注入 GT 后必须显式 0，否则白耗算力）")
    for k in ("trans_loss_weight", "rot_loss_weight", "intrinsics_loss_weight"):
        v = _as_num(g(f"training.{k}", ""))
        c.ok(v is not None and abs(v) < 1e-12, f"training.{k} == 0（实得 {v}）",
             "非 0 时 compute_relative_camera_loss 仍会跑 invert_SE3 + V×V 矩阵乘")

    # ── 5. 动态桶（必须是等长列表） ──
    print("\n## 5. 动态桶（BaseDataset 只读列表，标量会 TypeError）")
    nv = _as_int_list(g("training.num_views", ""))
    tv = _as_int_list(g("training.target_views", ""))
    bs = _as_int_list(g("training.batch_size_per_gpu", ""))
    rd = _as_pair_list(g("training.res_dict[]", ""))
    if not c.ok(nv is not None and tv is not None and bs is not None and rd is not None,
                "四个桶键都是列表", f"num_views={nv} target_views={tv} bs={bs} res_dict={rd}"):
        print("\n❌ 桶配置不可解析")
        return 1
    c.eq(len(nv), len(tv), "num_views 与 target_views 长度一致")
    c.eq(len(nv), len(bs), "num_views 与 batch_size_per_gpu 长度一致")
    c.eq(len(nv), len(rd), "num_views 与 res_dict 长度一致")
    c.eq(nv[0], 10, "num_views[0] == 10（本实验视角数）")
    c.eq(tv[0], 10, "target_views[0] == 10（自重建：target 与 input 同数）")
    c.eq(rd[0], [EXPECT_RES, EXPECT_RES], f"res_dict[0] == [{EXPECT_RES}, {EXPECT_RES}]")

    # ── 6. 分辨率一致性 ──
    print("\n## 6. 分辨率（实际走 res_dict；resize_h/w 只影响模型 width/height）")
    rh = _as_num(g("data.resize_h", ""))
    rw = _as_num(g("data.resize_w", ""))
    c.ok(rh is not None and rw is not None and [int(rw), int(rh)] == rd[0],
         f"data.resize_w/h ({rw},{rh}) 与 res_dict[0] {rd[0]} 一致",
         "不一致时模型 self.width/height 与实际输入尺寸不符 → PRoPE 网格错")
    c.ok(int(rh) % int(patch) == 0 and int(rw) % int(patch) == 0,
         f"分辨率可被 patch_size={int(patch)} 整除",
         f"{rw}×{rh} / {int(patch)}")

    # ── 7. group_size 整除 ──
    print("\n## 7. group_size（_run_stage2_blocks 的 rearrange 要求整除）")
    gs = _as_num(g("model.group_size", ""))
    c.ok(gs is not None and int(gs) > 0 and nv[0] % int(gs) == 0,
         f"num_views[0]={nv[0]} 可被 group_size={gs} 整除",
         f"{nv[0]} % {gs} = {nv[0] % int(gs) if gs else '?'}")

    # ── 8. 步数语义 ──
    print("\n## 8. 步数（cosine horizon 与停机点必须分离）")
    ts = _as_num(g("training.train_steps", ""))
    ss = _as_num(g("training.stop_steps", ""))
    c.ok(ts is not None and ss is not None, "train_steps 与 stop_steps 都存在",
         "官方无 stop_steps，靠 patches/2xplat_exp448_stop_v10.patch")
    if ts is not None and ss is not None:
        c.ok(int(ss) <= int(ts), f"stop_steps({int(ss)}) <= train_steps({int(ts)})",
             "补丁会 raise")
        # 🔴 2026-12-14 晚放宽：E4 决定 stop=120000=train_steps（跑满 horizon）。
        #    「必须分离」的原意是防「把停机点当 horizon 用而改 lr 曲线形状」——
        #    相等时 horizon 本身没动，曲线形状不变，是有意设计 → 硬门降级为提示。
        if int(ss) == int(ts):
            print(f"  ⚠️ stop_steps == train_steps = {int(ts)}：跑满 horizon 的有意设计"
                  f"（2026-12-14 E4 120K，lr 走完整 cosine，形状不变）")
            c.ok(True, "stop == train（E4 有意跑满 horizon，放行）")
        else:
            c.ok(True, f"stop_steps({int(ss)}) < train_steps({int(ts)})（horizon 中途停机）")

    # ── 9. 启动语义（两种合法组合，混用会静默出错）──
    print("\n## 9. 启动语义（首次启动 / 断点恢复必须配套）")
    # 官方 auto_resume_job 的语义：
    #   ckpt_load_path = resume_ckpt or checkpoint_dir
    #   reset_training_state=True  → 只取 model 权重，optimizer/scheduler/EMA/步数全清
    #   reset_training_state=False → 还要读 checkpoint["optimizer"]/["lr_scheduler"]/
    #                                ["fwdbwd_pass_step"]/["param_update_step"]（缺键即 KeyError）
    #
    #   首次启动：resume_ckpt=""（走空 checkpoint_dir → "No checkpoint found" → 步数从 0）
    #             + reset=True
    #   断点恢复：resume_ckpt=<checkpoint_dir>（或某个 ckpt）+ reset=False
    #
    # 🔴 三个必须拒绝的组合：
    #   a) resume_ckpt 指向**迁移产物**（10 号只产 {"ema","step","_migration"}）
    #      → auto_resume_job 读 checkpoint['model'] → KeyError，且那行不在 try 里。
    #      判据：resume_ckpt 非空时**不能**与 mvp_weights_path 同值。
    #   b) reset=False 且 resume_ckpt="" → 走空目录，reset 不生效但语义含混
    #      （官方会打 "No checkpoint found" 然后按 reset=False 继续，此时 optimizer 是空的）
    #   c) reset=True 且 resume_ckpt 非空 → 断点恢复时步数归零 + cosine horizon 重算
    #      = **偷偷延长训练**，且 EMA 被 update_ema(decay=0) 覆盖
    rc = _unquote(g("training.resume_ckpt", ""))
    rst = _as_bool(g("training.reset_training_state", ""))
    mvp_w = _unquote(g("model.mvp_weights_path", ""))
    ckdir = _unquote(g("training.checkpoint_dir", ""))

    c.ok(rst is not None, f"reset_training_state 可解析（{rst}）")
    if rc == "":
        c.ok(rst is True,
             "首次启动：resume_ckpt='' 且 reset_training_state=true",
             f"实得 reset={rst}。reset=False + 空 resume_ckpt 会让 optimizer 用空状态，"
             f"官方只打一行 'No checkpoint found' 就继续")
    else:
        c.ok(rst is False,
             f"断点恢复：resume_ckpt 非空（{os.path.basename(rc)}）且 reset_training_state=false",
             f"实得 reset={rst}。reset=True 会让**步数归零 + cosine horizon 重算 = 偷偷延长训练**，"
             f"且 EMA 被 update_ema(decay=0) 覆盖")
        c.ok(rc != mvp_w,
             "resume_ckpt 不是迁移产物（≠ mvp_weights_path）",
             f"两者同为 {rc!r}：auto_resume_job 读 checkpoint['model']，"
             f"而 10 号迁移产物只有 {{'ema','step','_migration'}} → KeyError 且不在 try 里")
        if ckdir:
            c.ok(rc == ckdir or rc.endswith(".pt"),
                 f"resume_ckpt 指向 checkpoint_dir 或某个 .pt（{rc}）",
                 "指向别处会让恢复读到与本次训练无关的 ckpt")
    c.ok(not (rc == "" and rst is False),
         "resume_ckpt='' 与 reset=false 没有同时出现（语义含混）")

    # ── 10. 采样语义（断言 15，2026-12-12 按 E2/E3 checklist 放宽）──
    print("\n## 10. 采样语义（input 恒 uniform；target ∈ {uniform(E1), random(E2/E3)}）")
    ist = _unquote(g("data.input_frame_select_type", ""))
    tst = _unquote(g("data.target_frame_select_type", ""))
    c.eq(ist, "uniform", "input_frame_select_type == uniform")
    if tst == "uniform":
        c.ok(True, "target_frame_select_type == uniform（E1：自重建，索引与 input 等价）")
        c.ok(ist == tst, "input 与 target 抽样方式相同（索引数学等价）")
    elif tst == "random":
        print("  ⚠️  target_frame_select_type == random（E2/E3：train 口径变为 "
              "~82% held-out 混合，与 uniform 曲线不可逐点比）")
        c.ok(True, "target_frame_select_type ∈ {uniform, random}（random 合法，见上警告）")
        c.ok(True, "input uniform + target random 是 E2/E3 预期组合（索引不等价属预期）")
    else:
        c.ok(False, f"target_frame_select_type ∈ {{uniform, random}}",
             f"实得 {tst!r}（只允许 uniform 或 random）")
    _expect_tgt_has_input = _cn != "src.commands.exp448_entry.A5TwoExpert"
    c.eq(_as_bool(g("data.target_has_input", "")), _expect_tgt_has_input,
         "target_has_input 与路线匹配（A1/A2/A3 为 true；A5 的 RGB/几何目标均为非输入视角）")
    sc = _as_bool(g("data.square_crop", ""))
    c.eq(sc, True, "square_crop == true（否则 960×540 直接拉伸、宽高比压扁）")

    # ── 11. 权重路径 ──
    print("\n## 11. 权重路径（仓库基线应为空，由调用方 override）")
    da = _unquote(g("model.da_model_weights_path", ""))
    c.eq(da, "", "da_model_weights_path 为空（11 号薄壳把 pose_regressor 置 None，不读 DA3）",
         )
    mvp = _unquote(g("model.mvp_weights_path", ""))
    # 基线为空；运行时（14/15 号 setk 改写）指向 10 号迁移产物。
    # ⚠️ 空字符串是**危险**的：官方 `_build_appearance_modules` 的
    #    `if self.mvp_weights_path != ""` 会跳过加载，随后 `load_ckpt("")`
    #    拿不到 checkpoint → 模型随机初始化且**不报错**。
    #    所以本脚本只允许「空（基线）」或「以 .pt 结尾（运行时）」两种。
    if mvp == "":
        c.ok(True, "mvp_weights_path 为空（仓库基线；运行时必须 override 成迁移产物）")
    else:
        c.ok(mvp.endswith(".pt"),
             f"mvp_weights_path 指向 .pt（运行时：{os.path.basename(mvp)}）",
             f"实得 {mvp!r} —— 非 .pt 会让 load_ckpt 拿不到 checkpoint，"
             f"模型随机初始化且不报错")
    c.ok("model.da_model_name" in flat, "da_model_name 保留（薄壳不读，但构造期会取该属性）")

    # ── 12. 段落在正确位置 ──
    print("\n## 12. 键在正确段落（写错段落 = 静默不生效）")
    for key, want_sec in (("training.num_views", "training"),
                          ("training.target_views", "training"),
                          ("training.res_dict", "training"),
                          ("training.batch_size_per_gpu", "training"),
                          ("data.resize_h", "data"),
                          ("data.square_crop", "data"),
                          ("model.patch_size", "model")):
        # 列表容器的叶子在 flat 里带 `[]` 后缀，但 section_of 记的是裸 dotted 键
        got_sec = section_of.get(key, section_of.get(key + "[]"))
        c.ok(got_sec == want_sec, f"{key} 在 {want_sec} 段",
             f"实得 {got_sec!r}")

    # 反向：这三个键**只能**在 training 段。写在别处不报错也不生效
    # （BaseDataset 只读 config.training.*），但会让人误以为配了。
    for key in ("num_views", "target_views", "res_dict", "batch_size_per_gpu"):
        strays = []
        for sec in ("data", "model"):
            if section_of.get(f"{sec}.{key}", section_of.get(f"{sec}.{key}[]")) is not None:
                strays.append(sec)
        c.ok(not strays,
             f"num_views 类键没有出现在 {'/'.join(strays) or 'data/model'} 段（写在别处不生效）"
             if strays else f"{key} 只出现在 training 段（写在 data/model 段是死配置）",
             f"发现于 {strays} 段：BaseDataset 只读 config.training.*")

    # ── 12.5. E7 两键（可选；存在才查，兼容基线/E5 yaml）──
    # 12c 薄壳（AlphaBgTwoExpert）读 training.train_background 与
    # training.alpha_dense_loss_weight，缺键回退 white/0.0（= KC 行为）。
    # 基线/E5 yaml 无此两键 → 跳过；E7 yaml（及其 override 产物）有 → 校验。
    print("\n## 12.5. E7 两键（可选；存在才查）")
    _tb = g("training.train_background")
    _adw = g("training.alpha_dense_loss_weight")
    if _tb is None and _adw is None:
        c.ok(True, "无 E7 两键（基线/E5 yaml，跳过——12c 薄壳走缺键回退）")
    else:
        c.ok(_tb is not None and _adw is not None,
             "E7 两键成对出现（train_background 与 alpha_dense_loss_weight）",
             f"train_background={_tb!r} alpha_dense_loss_weight={_adw!r}——"
             f"只出现一个会让 12c 薄壳走缺键回退，机制变量不完整")
        _tbv = _unquote(_tb).lower() if _tb is not None else "white"
        _w = _as_num(_adw) if _adw is not None else 0.0
        if _tb is not None:
            c.ok(_tbv in ("white", "random", "rand"),
                 f"train_background ∈ {{white, random, rand}}（实得 {_tb!r}）")
        if _adw is not None:
            c.ok(_w is not None and _w >= 0.0,
                 f"alpha_dense_loss_weight ≥ 0（实得 {_adw!r}）")
        # 机制变量成对开关的合理性提示（不硬拦，只警告）
        if _tbv in ("random", "rand") and _w == 0.0:
            print("  ⚠️ random 背景但 alpha_dense_loss_weight=0——只开杠杆不开先验，"
                  "确认是有意的 E7a 变体")
        if _tbv == "white" and isinstance(_w, (int, float)) and _w > 0.0:
            print("  ⚠️ 白背景但 alpha_dense_loss_weight>0——先验没有杠杆配合，"
                  "确认是有意的变体")

    # ── 12.6. E6 深度监督两键（可选；存在才查，兼容基线/E5/E7 yaml）──
    # 数据侧 data.depth_mode（补丁 [exp448-depth] 的 dataset 读）与模型侧
    # training.depth_loss_weight（12d 薄壳读）必须成对：只开一侧 = 机制不完整。
    print("\n## 12.6. E6 深度监督两键（可选；存在才查）")
    _dm = g("data.depth_mode")
    _dw = g("training.depth_loss_weight")
    _dmv = _unquote(_dm).lower() if _dm is not None else "off"
    _dwv = _as_num(_dw) if _dw is not None else 0.0
    if _dmv == "off" and not _dwv:
        c.ok(True, "无 E6 深度监督键（基线/E5/E7 yaml，跳过）")
    else:
        c.ok(_dmv == "on" and _dwv is not None and _dwv > 0.0,
             "E6 两键成对开启（data.depth_mode=on 且 training.depth_loss_weight>0）",
             f"data.depth_mode={_dm!r} training.depth_loss_weight={_dw!r}——"
             f"只开一侧：数据加载了深度但不算 loss，或算了 loss 但没有 GT（有效像素 0）")
        if _dmv == "on":
            # 清单首行 json 必须带 depth_path 且文件存在（只抽查第一个，避免全量 IO）
            # ⚠️ 2026-12-17 审查修复：仓库基线 yaml 的 data_path 恒为空（override 通道给，
            # 与 mvp_weights_path 先例一致），open("") 必抛 FileNotFoundError → 门 2 误拦。
            # 空时跳过文件检查；运行时 YAML_OUT（14/15 号内嵌 01g）data_path 非空，抽查照常。
            _lp = _unquote(g("data.data_path") or "")
            _first = None
            if not _lp:
                c.ok(True, "data_path 为空（仓库基线，override 通道给值；"
                           "depth_path 抽查在 14/15 号内嵌 01g 对运行时 yaml 做）")
            else:
                # ⚠️ 清单行可能是相对路径（81 号写 ../jsons/x.json），基准 = 清单所在目录，
                #    与 2Xplat `_load_scene_paths` / 13 号门 3 同款；直接 open 会按 cwd 找而失败
                #    （2026-12-17 黄区冒烟踩到）。
                import os as _os0
                _lp_dir = _os0.path.dirname(_os0.path.abspath(_lp))
                try:
                    with open(_lp, encoding="utf-8") as _f:
                        for _line in _f:
                            _line = _line.strip()
                            if _line and not _line.startswith("#"):
                                _first = _line if _os0.path.isabs(_line) \
                                    else _os0.path.normpath(_os0.path.join(_lp_dir, _line))
                                break
                except Exception as _e:
                    c.ok(False, f"读数据清单失败：{_lp!r}（{_e}）")
            # 混合清单（E6 混合臂，2026-12-18）：DL3DV 行没有 depth_path，Hypersim 行才有。
            # 在前 200 行里找第一个「带 depth_path 的 json」做抽查；一个都没有 → 配置与清单不配。
            _first = None
            if _lp:
                try:
                    import json as _json
                    import os as _os
                    _cands = []
                    with open(_lp, encoding="utf-8") as _f:
                        for _line in _f:
                            _line = _line.strip()
                            if _line and not _line.startswith("#"):
                                _cands.append(_line if _os.path.isabs(_line)
                                              else _os.path.normpath(_os.path.join(_lp_dir, _line)))
                            if len(_cands) >= 200:
                                break
                    for _c in _cands:
                        try:
                            with open(_c, encoding="utf-8") as _f:
                                _fr0 = _json.load(_f)["frames"]
                        except Exception:
                            continue
                        if any(fr.get("depth_path") for fr in _fr0):
                            _first = _c
                            break
                    if _first is None:
                        c.ok(False, f"清单前 {len(_cands)} 行没有任何带 depth_path 的 json"
                             f"（data.depth_mode=on 却给了纯 DL3DV 清单？）")
                except Exception as _e:
                    c.ok(False, f"读清单失败：{_lp!r}（{_e}）")
            if _first:
                try:
                    import json as _json
                    import os as _os
                    with open(_first, encoding="utf-8") as _f:
                        _fr = _json.load(_f)["frames"]
                    _base = _os.path.dirname(_first)
                    _dp = [fr.get("depth_path", "") for fr in _fr]
                    _dpa = [p if (not p or _os.path.isabs(p)) else _os.path.normpath(_os.path.join(_base, p))
                            for p in _dp]
                    _have = sum(1 for p in _dpa if p and _os.path.isfile(p))
                    c.ok(_have == len(_fr) and _have > 0,
                         f"首个带深度的 json：frames 均带可读 depth_path（{_have}/{len(_fr)}）",
                         f"缺深度文件的帧在训练中 valid=0（不算 loss）；json={_first}")
                    if _have:
                        try:
                            import numpy as _np
                            _arr = _np.load(_dpa[0])
                            c.ok(_arr.ndim == 2 and _arr.shape[0] > 0 and _arr.shape[1] > 0,
                                 f"深度 npy 为单通道 2D（shape={_arr.shape}，米制）",
                                 "3D/空数组说明 81 号产物不对")
                        except Exception as _e:
                            c.ok(False, f"读深度 npy 失败：{_dp[0]!r}（{_e}）")
                except Exception as _e:
                    c.ok(False, f"读 json 失败：{_first!r}（{_e}）")

    # ── 13. pyyaml 交叉验证（有则做） ──
    if has_yaml:
        print("\n## 13. pyyaml 交叉验证")
        import yaml
        with open(args.config, encoding="utf-8") as f:
            d = yaml.safe_load(f)
        c.ok(isinstance(d, dict) and "model" in d and "training" in d and "data" in d,
             "safe_load 得到 model/training/data 三段")
        try:
            y_nv = d["training"]["num_views"]
            y_tv = d["training"]["target_views"]
            y_rd = d["training"]["res_dict"]
            y_bs = d["training"]["batch_size_per_gpu"]
            c.ok(isinstance(y_nv, list) and isinstance(y_tv, list)
                 and isinstance(y_rd, list) and isinstance(y_bs, list),
                 "四个桶键在 yaml 里确实是 list（不是标量）")
            c.eq(y_nv, [10], "yaml num_views == [10]")
            c.eq(y_tv, [10], "yaml target_views == [10]")
            c.eq(y_rd, [[EXPECT_RES, EXPECT_RES]], f"yaml res_dict == [[{EXPECT_RES},{EXPECT_RES}]]")
            c.eq(len(y_nv), len(y_rd), "yaml 桶长度一致")
            y_head = d["model"]["gaussians_per_patch"] * (
                1 + 2 + 3 * (d["model"]["gaussians"]["sh_degree"] + 1) ** 2
                + 3 + 4 + 1 * (d["model"]["gaussians"]["opacity_degree"] + 1) ** 2)
            c.eq(y_head, dst_head_rows, f"yaml 复算 head 行数 == {dst_head_rows}")
            # resume_ckpt 必须**存在且是字符串**（不是 None）。
            # yaml 里 `resume_ckpt:` 后无值会被 safe_load 成 None，
            # 而官方 `config.training.get("resume_ckpt", "") or checkpoint_dir`
            # 对 None 走 `or` 分支 → 变成 checkpoint_dir，首次启动语义被悄悄改掉。
            y_rc = d["training"].get("resume_ckpt", "__MISSING__")
            c.ok(isinstance(y_rc, str),
                 f"yaml resume_ckpt 是字符串（{y_rc!r}）",
                 f"实得 {type(y_rc).__name__}：None 会让官方 `or checkpoint_dir` 走错分支")
            y_rst = d["training"].get("reset_training_state")
            c.ok(isinstance(y_rst, bool),
                 f"yaml reset_training_state 是 bool（{y_rst}）",
                 f"实得 {type(y_rst).__name__}")
        except KeyError as e:
            c.ok(False, f"yaml 缺键 {e}")

    # ── 汇总 ──
    print("\n" + "─" * 60)
    if c.fails:
        print(f"❌ {len(c.fails)}/{c.n} 项失败：")
        for f in c.fails:
            print(f"   · {f}")
        return 1
    print(f"🎉 {c.n}/{c.n} 项全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
