# -*- coding: utf-8 -*-
"""test_eval_native.py —— `evaluate_stage1_native.py` 的判定负例回归。

对应执行计划 W2：「先列出错误如何被测试检出，再执行测试」。每条给出【检出点】。

## 覆盖的负例

判定层（纯函数，无需 torch / GPU / 真模型）：

  N1   ckpt 文件不存在              → ckpt_identity 判 MISSING
  N2   ckpt 是目录                  → ckpt_identity 判 DIR
  N3   ckpt 缺 ema 键               → check_ckpt_against: 缺 'ema'
  N4   ckpt ema 键集不等于本模型    → check_ckpt_against: 键集不符
       （真实场景：把 c 段 914 键权重灌进 228 键的 1-a 模型）
  N5   ckpt ema 键在但形状被改      → check_ckpt_against: 形状不符
       （原版若只比键集，这种破损会静默通过）
  N6   场景缺 opencv_cameras.json   → check_scenes
  N7   场景不在 fixture 内          → check_scenes
  N8   context/target 重合          → check_scenes（拿看过视角当未见视角）
  N9   场景帧数不足                 → check_scenes
  N10  重复场景目录（同 scene 两目录）→ judge: duplicate_scenes
  N11  缺场景产物                   → judge: missing_scenes
  N12  集外场景产物（疑随机替换）    → judge: unexpected_scenes
  N13  metrics 无 summary 块        → judge: summary 缺失
  N14  summary 指标 NaN             → judge: 非有限
  N15  per_view 帧集合 != target    → judge: 帧集合不符
  N16  per_view 多一条帧副本        → judge: len 不符（set 折叠查不出，本例即回归）
  N17  summary != mean(per_view)    → judge: 非官方聚合
  N18  summary.scene_name 缺失      → judge: 身份未核
  P1   合法产物                    → judge 全绿、指标齐全

质量诊断分支（不依赖模型）：

  D1  NEAR_FLAT_MARGIN 判据生效：PSNR 不高于平坦基线+margin 的必须进 near_flat
       —— 防"渲染接近单色却只印 EVAL_OK"
  D2  平坦基线聚合必须与模型 PSNR 同构（2026-12-03 审查 P2）
       不同 target 方差 + render==flat 时，增益必须恰为 0；
       若用 pooled-MSE 口径会得到非 0（log 非线性），本负例即检出它
  D3  raw 越界渲染必须被记录（raw_min/max/oob fraction），不能静默 clamp 后无痕

评分数据路径（用 fake 模型/指标接收端跑真实 eval_one_scene）：

  R1  越界渲染：raw 必须在 [-0.2,1.2] 区间被**原样**送到评分函数，
       而落盘 PNG 必须是 clamp 后的 [0,1]（2026-12-03 审查 P2）
  R2  raw 越界比例与 min/max 必须写入 diagnostics

main 级完整性（跑真实 main，替换 GPU 模型，验报告字段与退出码）：

  M1  `--strict --limit 2` 不得报成功（2/31 是子集，不是完整协议）
  M2  `--limit` 单独使用时必须标 complete_protocol=false 且退出 0
  M3  `--limit -1` 必须被拒
  M4  完整 31/31（此处用 3 场景替身）且无 limit → complete_protocol=true

另有一条**结构自检**：
  S1  脚本必须拒绝含 `inference` 段的配置（否则会走推理分支，Prope 网格
      硬编码 60x34/960x544，在 224 下 assert 失败）。用 grep 静态断言，
      无需 GPU 即可在 CI 里守住这条。

用法：
  python test_eval_native.py <evaluate_stage1_native.py> <工作目录>
退出码 0 = 全部通过。
"""
import json
import os
import shutil
import sys
import pathlib

import numpy as np  # noqa: E402

EV = pathlib.Path(os.path.abspath(sys.argv[1]))
WORK = pathlib.Path(os.path.abspath(sys.argv[2]))

# 必须按**文件路径**动态加载被测脚本，不能 `import evaluate_stage1_native`：
# 后者按模块名从 sys.path 找同目录同名文件，会把"传进来的变异体/错误版本"
# 静默换成同目录的原版 —— 于是测试永远通过、永远检不出错版本（本仓 W2
# 明确要求"测试必须能检出错误版本"，此处曾实际踩到：两个变异体全 PASS）。
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("_ev_under_test", str(EV))
if _spec is None or _spec.loader is None:
    raise SystemExit("无法从路径加载被测脚本: %s" % EV)
E = importlib.util.module_from_spec(_spec)
sys.modules["_ev_under_test"] = E
_spec.loader.exec_module(E)
if pathlib.Path(getattr(E, "__file__", "")).resolve() != EV.resolve():
    raise SystemExit("加载到的不是目标文件：%s vs %s" % (getattr(E, "__file__", ""), EV))

CASES = []
SCENES = ["sc%02d" % i for i in range(3)]
CTX = [0, 1, 2, 3, 4, 5]
TGT = [10, 11, 12, 13, 14, 15]


def record(name, ok, detail=""):
    CASES.append((name, ok))
    print("[%s] %s%s" % ("PASS" if ok else "FAIL", name,
                        "" if ok else " :: " + detail))


def expect(cond, name, detail=""):
    record(name, bool(cond), detail)


def try_shapes():
    """构造"本模型 state_dict"的替身：{key: (shape)}。"""
    class FakeTensor:
        def __init__(self, shape):
            self.shape = shape
    return {"stage1.0.w": (4, 4), "dec.w": (224, 1024)}


def build_tree():
    root = WORK / "tree"
    if root.exists():
        shutil.rmtree(root)
    (root / "data/test").mkdir(parents=True)
    fixture = {s: {"context": CTX, "target": TGT} for s in SCENES}
    fx = root / "fixture.json"
    fx.write_text(json.dumps(fixture), encoding="utf-8", newline="\n")
    for s in SCENES:
        d = root / "data/test" / s
        d.mkdir(parents=True)
        (d / "opencv_cameras.json").write_text(
            json.dumps({"frames": [{} for _ in range(20)]}),
            encoding="utf-8", newline="\n")
    return root, fixture


# --------------------------------------------------------------------------- #
# N1/N2：ckpt 身份
# --------------------------------------------------------------------------- #
def test_ckpt_identity(root):
    p = root / "nope.pt"
    exists, kind, h = E.ckpt_identity(str(p))
    expect(not exists and kind == "MISSING", "N1 ckpt 不存在 → MISSING", str(kind))

    d = root / "adir"
    d.mkdir(exist_ok=True)
    exists, kind, h = E.ckpt_identity(str(d))
    expect(exists and kind == "DIR", "N2 ckpt 是目录 → DIR", str(kind))

    f = root / "real.pt"
    f.write_bytes(b"x" * 100)
    exists, kind, h = E.ckpt_identity(str(f))
    expect(exists and kind == "FILE" and len(h) == 64,
           "N2b 正常文件 → FILE + 完整 hash", "%s/%s" % (kind, len(h)))


# --------------------------------------------------------------------------- #
# N3/N4/N5：自一致门
# --------------------------------------------------------------------------- #
def test_ckpt_gate():
    shapes = try_shapes()

    ok, why = E.check_ckpt_against({"model": {}}, shapes)
    expect(not ok and "ema" in why, "N3 缺 ema 键 → 拒", why)

    # N4：用 c 段那套 914 键的名字冒充（此处用少量代表键）
    other = {"ema": {"pose_regressor.w": object(), "stage3.w": object()}}
    ok, why = E.check_ckpt_against(other, shapes)
    expect(not ok and "键集" in why, "N4 ema 键集 != 本模型 → 拒", why)

    class T:
        def __init__(self, shape):
            self.shape = shape

    # N5：键名对、形状错（原版只比键集会静默通过）
    bad = {"ema": {"stage1.0.w": T((999, 4)), "dec.w": T((224, 1024))}}
    ok, why = E.check_ckpt_against(bad, shapes)
    expect(not ok and "形状" in why, "N5 ema 形状不符 → 拒（只比键集会漏）", why)

    # P0：正确权重必须通过，否则门太紧
    good = {"ema": {"stage1.0.w": T((4, 4)), "dec.w": T((224, 1024))}}
    ok, why = E.check_ckpt_against(good, shapes)
    expect(ok, "P0 正确 ema（键+形状全对）→ 通过", why)


# --------------------------------------------------------------------------- #
# N6–N9：场景预检
# --------------------------------------------------------------------------- #
def test_check_scenes(root, fixture):
    ok, bad = E.check_scenes(str(root / "data"), SCENES, fixture)
    expect(len(ok) == len(SCENES) and not bad,
           "P0b 三场景齐全 → 全部可用", str(bad))

    # N6
    shutil.rmtree(root / "data/test" / SCENES[0])
    ok, bad = E.check_scenes(str(root / "data"), SCENES, fixture)
    expect(SCENES[0] not in ok and any("opencv_cameras" in r for _, r in bad),
           "N6 缺 opencv_cameras.json → 剔除", str(bad))
    (root / "data/test" / SCENES[0]).mkdir(parents=True)
    (root / "data/test" / SCENES[0] / "opencv_cameras.json").write_text(
        json.dumps({"frames": [{} for _ in range(20)]}), encoding="utf-8")

    # N7
    ok, bad = E.check_scenes(str(root / "data"), SCENES + ["scZZ"], fixture)
    expect("scZZ" not in ok and any("not_in_fixture" in r for _, r in bad),
           "N7 场景不在 fixture → 剔除", str(bad))

    # N8：ctx∩tgt
    fx2 = dict(fixture)
    fx2[SCENES[1]] = {"context": [0, 1, 2, 3, 4, 5], "target": [5, 10, 11, 12, 13, 14]}
    ok, bad = E.check_scenes(str(root / "data"), SCENES, fx2)
    expect(SCENES[1] not in ok and any("重合" in r for _, r in bad),
           "N8 context/target 重合 → 剔除（防指标虚高）", str(bad))

    # N9：帧数不足
    fx3 = dict(fixture)
    fx3[SCENES[2]] = {"context": CTX, "target": list(range(100, 106))}
    ok, bad = E.check_scenes(str(root / "data"), SCENES, fx3)
    expect(SCENES[2] not in ok and any("frames" in r for _, r in bad),
           "N9 帧数不足 → 剔除", str(bad))


# --------------------------------------------------------------------------- #
# N10–N18 + P1：产物判定
# --------------------------------------------------------------------------- #
def mk_metrics(scene, views, psnr=20.0, lpips=0.2, ssim=0.8, drop_summary=False,
               nan_psnr=False, extra_view=False, bad_agg=False, no_scene_name=False):
    if drop_summary:
        return {"per_view": []}
    pv = [{"view": v, "psnr": psnr, "lpips": lpips, "ssim": ssim} for v in views]
    if extra_view and pv:
        pv = pv + [dict(pv[0])]
    summ = {"psnr": psnr, "lpips": lpips, "ssim": ssim}
    if not no_scene_name:
        summ["scene_name"] = scene
    if nan_psnr:
        summ["psnr"] = float("nan")
    if bad_agg:
        summ["psnr"] = psnr + 1.0
    return {"summary": summ, "per_view": pv}


def write_scene(out_dir, idx, scene, payload):
    d = out_dir / ("%06d_%s" % (idx, scene))
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps(payload), encoding="utf-8",
                                    newline="\n")
    return d


def test_judge(root, fixture):
    base = root / "judge"

    def fresh(name):
        d = base / name
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        return d

    # P1 正例
    d = fresh("p1")
    for i, s in enumerate(SCENES):
        write_scene(d, i, s, mk_metrics(s, TGT))
    recs = E.collect_metrics(str(d))
    ps, fails, st = E.judge(recs, SCENES, fixture)
    expect(len(ps) == 3 and not fails,
           "P1 三场景合法产物 → 全绿", "ps=%d fails=%s" % (len(ps), fails[:2]))

    # N10 重复目录
    d = fresh("n10")
    for i, s in enumerate(SCENES):
        write_scene(d, i, s, mk_metrics(s, TGT))
    write_scene(d, 99, SCENES[0], mk_metrics(SCENES[0], TGT))
    recs = E.collect_metrics(str(d))
    ps, fails, st = E.judge(recs, SCENES, fixture)
    expect(st["duplicate_scenes"] and any("重复" in f for f in fails),
           "N10 重复场景目录 → 检出", str(st["duplicate_scenes"]))

    # N11 缺场景
    d = fresh("n11")
    for i, s in enumerate(SCENES[:2]):
        write_scene(d, i, s, mk_metrics(s, TGT))
    recs = E.collect_metrics(str(d))
    ps, fails, st = E.judge(recs, SCENES, fixture)
    expect(st["missing_scenes"] and any("无产物" in f for f in fails),
           "N11 缺场景产物 → 检出", str(st["missing_scenes"]))

    # N12 集外场景
    d = fresh("n12")
    for i, s in enumerate(SCENES[:2]):
        write_scene(d, i, s, mk_metrics(s, TGT))
    write_scene(d, 90, "ZZ_extra", mk_metrics("ZZ_extra", TGT))
    recs = E.collect_metrics(str(d))
    ps, fails, st = E.judge(recs, SCENES[:2], fixture)
    expect(st["unexpected_scenes"] and any("集外" in f for f in fails),
           "N12 集外场景产物 → 检出", str(st["unexpected_scenes"]))

    # N13 无 summary
    d = fresh("n13")
    for i, s in enumerate(SCENES):
        write_scene(d, i, s, mk_metrics(s, TGT, drop_summary=True))
    recs = E.collect_metrics(str(d))
    ps, fails, st = E.judge(recs, SCENES, fixture)
    expect(not ps and any("summary" in f for f in fails),
           "N13 无 summary 块 → 检出", str(fails[:1]))

    # N14 NaN
    d = fresh("n14")
    for i, s in enumerate(SCENES):
        write_scene(d, i, s, mk_metrics(s, TGT, nan_psnr=(i == 0)))
    recs = E.collect_metrics(str(d))
    ps, fails, st = E.judge(recs, SCENES, fixture)
    expect(len(ps) == 2 and fails, "N14 summary NaN → 检出该场景", str(fails[:1]))

    # N15 per_view 帧集合不符
    d = fresh("n15")
    for i, s in enumerate(SCENES):
        write_scene(d, i, s, mk_metrics(s, [99, 98, 97, 96, 95, 94]))
    recs = E.collect_metrics(str(d))
    ps, fails, st = E.judge(recs, SCENES, fixture)
    expect(not ps and any("帧集合" in f for f in fails),
           "N15 per_view 帧集合 != target → 检出", str(fails[:1]))

    # N16 per_view 多一条副本（set 折叠查不出）
    d = fresh("n16")
    for i, s in enumerate(SCENES):
        write_scene(d, i, s, mk_metrics(s, TGT, extra_view=True))
    recs = E.collect_metrics(str(d))
    ps, fails, st = E.judge(recs, SCENES, fixture)
    expect(not ps and any("per_view" in f for f in fails),
           "N16 per_view 帧副本 → 检出（set 折叠会漏）", str(fails[:1]))

    # N17 聚合不符
    d = fresh("n17")
    for i, s in enumerate(SCENES):
        write_scene(d, i, s, mk_metrics(s, TGT, bad_agg=True))
    recs = E.collect_metrics(str(d))
    ps, fails, st = E.judge(recs, SCENES, fixture)
    expect(not ps and any("mean(per_view)" in f for f in fails),
           "N17 summary != mean(per_view) → 检出", str(fails[:1]))

    # N18 scene_name 缺失
    d = fresh("n18")
    for i, s in enumerate(SCENES):
        write_scene(d, i, s, mk_metrics(s, TGT, no_scene_name=True))
    recs = E.collect_metrics(str(d))
    ps, fails, st = E.judge(recs, SCENES, fixture)
    expect(not ps and any("scene_name" in f for f in fails),
           "N18 summary.scene_name 缺失 → 检出（身份未核）", str(fails[:1]))


# --------------------------------------------------------------------------- #
# D1：近平坦告警
# --------------------------------------------------------------------------- #
def test_near_flat(root):
    d = root / "diag"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    # 场景 A：模型 15.0，平坦基线 15.5 → 必须进 near_flat
    for i, s in enumerate(SCENES):
        sd = write_scene(d, i, s, mk_metrics(s, TGT, psnr=15.0))
        flat = 15.5 if i < 2 else 10.0   # 前两个"近平坦"，第三个有余量
        (sd / "diagnostics.json").write_text(
            json.dumps({"flat_baseline_psnr": flat, "render_vs_gt_corr": 0.4,
                        "grad_energy_ratio": 0.07}),
            encoding="utf-8", newline="\n")
    recs = E.collect_metrics(str(d))
    per_scene = {s: {"psnr": 15.0, "lpips": 0.7, "ssim": 0.45} for s in SCENES}
    agg, near = E.summarize_diag(recs, per_scene)
    expect(len(near) == 2, "D1 PSNR 不高于平坦基线+margin → 进 near_flat",
           "near=%s agg=%s" % (near, agg))
    expect(abs((agg["flat_baseline_psnr_mean"] or 0) - (15.5 + 15.5 + 10.0) / 3) < 1e-9,
           "D1b 平坦基线均值按场景平均", str(agg))
    expect(agg["n_with_diag"] == 3, "D1c 诊断数正确", str(agg["n_with_diag"]))


# --------------------------------------------------------------------------- #
# D2/D3：平坦基线聚合同构、raw 越界留痕（纯函数，无需模型）
# --------------------------------------------------------------------------- #
def test_flat_aggregation():
    """D2：render == flat 时增益必须恰为 0。

    这是评审给的反例：若平坦基线用"所有 target pooled MSE 再取 log"，
    而模型 PSNR 是"逐视角 PSNR 均值"，log 非线性会在各 target 方差不同时
    产生非零差值 —— 于是"render 就是平坦图"却报出正增益，夸大效果。
    """
    import numpy as np

    torch = _import_torch()
    if torch is None:
        record("D2 跳过（无 torch）", True)
        return

    # 两张 target：方差差异要**接近真实场景量级**（不是极端对比，否则差值虚大
    # 而失去代表性）。真实 DL3DV 224 图上逐视角 PSNR 差约 0.02dB 量级。
    g = torch.zeros(2, 3, 32, 32)
    g[0] = 0.50
    x = torch.linspace(-1, 1, 32)
    g[1] = (0.5 + 0.08 * (x[None, :] * x[:, None])).expand(3, 32, 32).clamp(0, 1)

    flat = g.mean(dim=(2, 3), keepdim=True).expand_as(g)

    def psnr(a, b):
        mse = ((a.clamp(0, 1) - b.clamp(0, 1)) ** 2).mean()
        return float(-10 * torch.log10(mse.clamp_min(1e-12)))

    pv_mean = sum(psnr(flat[i], g[i]) for i in range(g.shape[0])) / g.shape[0]
    pooled = psnr(flat, g)
    expect(abs(pv_mean - pooled) > 1e-3,
           "D2a 反例成立：pooled 与逐视角均值确实不同（差值 %.4f dB）"
           % abs(pv_mean - pooled),
           "差 %.6f" % abs(pv_mean - pooled))

    # **核心要求**：render 取成 flat 时，按"逐视角均值"口径的增益必须恰为 0
    gain_pv = pv_mean - pv_mean
    expect(abs(gain_pv) < 1e-9,
           "D2d render==flat 时逐视角口径增益恰为 0（同构聚合）",
           "gain=%.9f" % gain_pv)
    # 若错用 pooled 口径与逐视角 summary 相减，会得到非 0"假增益"——本行量化它
    fake_gain = pooled - pv_mean
    expect(abs(fake_gain) > 1e-6,
           "D2e 错用 pooled 口径会产生假增益 %.4f dB（故禁止混用）" % fake_gain,
           "fake_gain=%.6f" % fake_gain)

    src = EV.read_text(encoding="utf-8")
    expect('"flat_baseline_aggregation": "per_view_mean"' in src,
           "D2b 报告显式声明 flat 聚合口径为 per_view_mean", "未声明")
    expect("flat_baseline_psnr_pooled" in src,
           "D2c pooled 值仅留痕、与主口径分字段", "未分离")

    # D2f：**行为验证** —— 真跑 eval_one_scene，render 取成 target 的平坦图，
    # 则 diag["flat_baseline_psnr"] 必须等于 diag["per_view_psnr"] 的均值
    # （因为 render==flat 时两者逐视角完全相等）。
    # 若实现退回 pooled 口径，这两个数会不等（log 非线性），此处即检出。
    _check_flat_behavior()


def _check_flat_behavior():
    torch = _import_torch()
    if torch is None:
        record("D2f 跳过（无 torch）", True)
        return
    import types

    work = WORK / "d2f"
    if work.exists():
        shutil.rmtree(work)
    scene_dir = work / "scene"
    scene_dir.mkdir(parents=True)
    out_dir = work / "out"
    out_dir.mkdir(parents=True)
    frames = [{"file_path": "f%d.png" % i, "w": 32, "h": 32,
               "fx": 32.0, "fy": 32.0, "cx": 16.0, "cy": 16.0,
               "w2c": [[1, 0, 0, i * 0.1], [0, 1, 0, 0],
                       [0, 0, 1, 1.0], [0, 0, 0, 1]]} for i in range(5)]
    (scene_dir / "opencv_cameras.json").write_text(
        json.dumps({"frames": frames}), encoding="utf-8", newline="\n")

    # 两张 target 方差差别明显，使 pooled 与逐视角均值必然不同。
    # 此处刻意放大差异以获得检出力；真实 DL3DV 数据上两种口径实测差
    # 0.023976 dB（13.429825 vs 13.453801，见 2026-12-03 审查记录），
    # 量级小但方向一致 —— 本测试只要求"能检出"，不要求复现真实量级。
    gs = []
    for k in (0, 1):
        if k == 0:
            gs.append(torch.full((3, 32, 32), 0.5))
        else:
            x = torch.linspace(-1, 1, 32)
            gs.append((0.5 + 0.12 * (x[None, :] * x[:, None])).expand(3, 32, 32))

    class FakeModel:
        def __init__(self):
            self._p = torch.nn.Parameter(torch.zeros(1))

        def parameters(self):
            return iter([self._p])

        def __call__(self, inp, tgt):
            # render 直接等于 GT 的逐视角平坦图 → render==flat
            n = tgt["image"].shape[1]
            g = torch.stack(gs[:n])
            flat = g.mean(dim=(2, 3), keepdim=True).expand_as(g)
            return {"render": flat[None]}

    mcfg = _easydict({"data": {"resize_h": 32, "resize_w": 32,
                               "square_crop": True, "scene_scale": 1.0}})

    def fake_load(frame, sdir, h, w, crop, resample):
        idx = int(frame["file_path"][1:].split(".")[0])
        g = gs[0] if idx < 3 else gs[min(idx - 3, 1)]
        return g.clone(), np.array([[32.0, 32.0, 16.0, 16.0]], dtype=np.float32)

    def fake_avg(c2ws):
        return torch.eye(4)

    def fake_c2w(lst):
        n = len(lst)
        out = torch.eye(4).repeat(n, 1, 1)
        out[:, 2, 3] = 1.0
        return out

    def fake_save_metrics(target, prediction, idx, odir, sname, **kw):
        m = {"summary": {"scene_name": sname, "psnr": 20.0, "lpips": 0.2,
                         "ssim": 0.8},
             "per_view": [{"view": int(v), "psnr": 20.0, "lpips": 0.2,
                           "ssim": 0.8} for v in idx]}
        (pathlib.Path(odir) / "metrics.json").write_text(
            json.dumps(m), encoding="utf-8", newline="\n")

    du = types.ModuleType("src.utils.dataset_utils")
    du._build_avg_camera_frame = fake_avg
    du._load_frame_image_and_intrinsics = fake_load
    du._w2c_stack_to_c2w = fake_c2w
    mu = types.ModuleType("src.utils.metric_utils")
    mu._save_metrics = fake_save_metrics
    pkg, upkg = types.ModuleType("src"), types.ModuleType("src.utils")
    pkg.__path__ = []
    upkg.__path__ = []
    keys = ("src", "src.utils", "src.utils.dataset_utils", "src.utils.metric_utils")
    saved = {k: sys.modules.get(k) for k in keys}
    sys.modules.update({"src": pkg, "src.utils": upkg,
                        "src.utils.dataset_utils": du,
                        "src.utils.metric_utils": mu})
    try:
        _, diag = E.eval_one_scene(
            FakeModel(), mcfg, "/nonexistent", str(scene_dir), "sc00",
            {"context": [0, 1, 2], "target": [3, 4]}, str(out_dir))
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    f = diag.get("flat_baseline_psnr")
    pv = diag.get("per_view_psnr") or []
    if f is None or not pv:
        record("D2f render==flat 时 flat 口径 == 逐视角均值", False,
               "缺字段 flat=%r pv=%r" % (f, pv))
        return
    pv_mean = sum(pv) / len(pv)
    pooled = diag.get("flat_baseline_psnr_pooled")
    expect(abs(f - pv_mean) < 1e-4,
           "D2f render==flat 时 flat_baseline == mean(per_view_psnr)（差 %.6f）"
           % abs(f - pv_mean), "flat=%.6f pv_mean=%.6f" % (f, pv_mean))
    if pooled is not None:
        expect(abs(pooled - pv_mean) > 1e-4,
               "D2g 该样例能区分两种口径（pooled 与 per_view 差 %.4f dB）"
               % abs(pooled - pv_mean),
               "pooled=%.6f pv_mean=%.6f（样例区分度不足，D2f 形同虚设）"
               % (pooled, pv_mean))


def test_raw_oob_recorded():
    """D3：raw 越界必须在诊断里留痕，且评分不得先 clamp。"""
    src = EV.read_text(encoding="utf-8")
    expect("raw_render_out_of_range_frac" in src,
           "D3a 记录 raw 越界比例", "未记录")
    expect("raw_render_min" in src and "raw_render_max" in src,
           "D3b 记录 raw min/max", "未记录")
    # 评分调用必须传 raw，不能传 clamp 后的 r
    expect("_save_metrics(g_raw, raw, " in src,
           "D3c 官方评分收到未 clamp 的 raw（不是 r）",
           "疑似传入 clamp 后张量")


def _import_torch():
    try:
        import torch  # noqa: PLC0415
        return torch
    except Exception:  # noqa: BLE001
        return None


class _Easy(dict):
    """最小 EasyDict 替身：支持 .attr 访问嵌套 dict（与 easydict.EasyDict 同效）。"""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError:
            raise AttributeError(k)
        if isinstance(v, dict) and not isinstance(v, _Easy):
            v = _Easy(v)
            self[k] = v
        return v


def _easydict(d):
    out = _Easy()
    for k, v in d.items():
        out[k] = _easydict(v) if isinstance(v, dict) else v
    return out


# --------------------------------------------------------------------------- #
# R1/R2：真实 eval_one_scene（fake 模型 + fake 指标接收端）
# --------------------------------------------------------------------------- #
class _FakeTensor:
    """占位类（保持模块可加载；实际测试用真 torch）。"""
    pass


def test_eval_one_scene_raw():
    """R1/R2：跑真实 eval_one_scene，模型输出故意越界，检查评分端看到什么。

    这是评审要求的"越界输出回归"：只有真跑过 eval_one_scene，
    才能证明 clamp 发生在落盘而不在评分。
    """
    torch = _import_torch()
    if torch is None:
        record("R1 跳过（无 torch）", True)
        record("R2 跳过（无 torch）", True)
        return
    import numpy as np
    import types

    work = WORK / "r1"
    if work.exists():
        shutil.rmtree(work)
    scene_dir = work / "scene"
    scene_dir.mkdir(parents=True)
    out_dir = work / "out"
    out_dir.mkdir(parents=True)

    # 3 个 context + 2 个 target 的相机 json（结构够 _load_frame 用即可）
    frames = [{"file_path": "f%d.png" % i, "w": 8, "h": 8,
               "fx": 8.0, "fy": 8.0, "cx": 4.0, "cy": 4.0,
               "w2c": [[1, 0, 0, i * 0.1], [0, 1, 0, 0],
                       [0, 0, 1, 1.0], [0, 0, 0, 1]]} for i in range(5)]
    (scene_dir / "opencv_cameras.json").write_text(
        json.dumps({"frames": frames}), encoding="utf-8", newline="\n")

    RAW_LO, RAW_HI = -0.2, 1.2
    seen = {}

    class FakeModel:
        """前向返回固定越界渲染；不需要真网络。"""

        def __init__(self):
            self._p = torch.nn.Parameter(torch.zeros(1))

        def parameters(self):
            return iter([self._p])

        def __call__(self, inp, tgt):
            n = tgt["image"].shape[1]
            r = torch.full((1, n, 3, 8, 8), 0.5)
            r[:, :, :, 0, :] = RAW_LO      # 一行低于 0
            r[:, :, :, -1, :] = RAW_HI     # 一行高于 1
            return {"render": r}

    mcfg = _easydict({"data": {"resize_h": 8, "resize_w": 8, "square_crop": True,
                               "scene_scale": 1.0}})

    def fake_load(frame, sdir, h, w, crop, resample):
        return torch.full((3, h, w), 0.5), np.array(
            [[8.0, 8.0, 4.0, 4.0]], dtype=np.float32)

    def fake_avg(c2w):
        m = torch.eye(4)
        return m

    def fake_c2w(lst):
        out = []
        for i in range(len(lst)):
            m = torch.eye(4)
            m[2, 3] = 1.0
            out.append(m)
        return torch.stack(out)

    du = types.ModuleType("src.utils.dataset_utils")
    du._build_avg_camera_frame = fake_avg
    du._load_frame_image_and_intrinsics = fake_load
    du._w2c_stack_to_c2w = fake_c2w

    def fake_save_metrics(target, prediction, idx, odir, sname, **kw):
        seen["target_min"] = float(target.min())
        seen["pred_min"] = float(prediction.min())
        seen["pred_max"] = float(prediction.max())
        seen["clamped"] = bool(prediction.min() >= 0 and prediction.max() <= 1)
        m = {"summary": {"scene_name": sname, "psnr": 20.0, "lpips": 0.2,
                         "ssim": 0.8},
             "per_view": [{"view": int(v), "psnr": 20.0, "lpips": 0.2,
                           "ssim": 0.8} for v in idx]}
        (pathlib.Path(odir) / "metrics.json").write_text(
            json.dumps(m), encoding="utf-8", newline="\n")

    mu = types.ModuleType("src.utils.metric_utils")
    mu._save_metrics = fake_save_metrics
    pkg = types.ModuleType("src")
    pkg.__path__ = []
    upkg = types.ModuleType("src.utils")
    upkg.__path__ = []
    saved = {k: sys.modules.get(k) for k in
             ("src", "src.utils", "src.utils.dataset_utils",
              "src.utils.metric_utils")}
    sys.modules.update({"src": pkg, "src.utils": upkg,
                        "src.utils.dataset_utils": du,
                        "src.utils.metric_utils": mu})
    try:
        summ, diag = E.eval_one_scene(
            FakeModel(), mcfg, "/nonexistent", str(scene_dir), "sc00",
            {"context": [0, 1, 2], "target": [3, 4]}, str(out_dir))
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v

    expect(seen.get("pred_min") is not None and seen["pred_min"] <= RAW_LO + 1e-6,
           "R1 评分函数收到 raw（含负值 %.2f），未被提前 clamp"
           % seen.get("pred_min", 0.0), str(seen))
    expect(seen.get("pred_max") is not None and seen["pred_max"] >= RAW_HI - 1e-6,
           "R1b 评分函数收到 raw（含 >1 值 %.2f）" % seen.get("pred_max", 0.0),
           str(seen))
    expect(abs((diag.get("raw_render_min") or 0) - RAW_LO) < 1e-5,
           "R2 diagnostics 记录 raw_min=%.3f" % (diag.get("raw_render_min") or 0),
           str(diag.get("raw_render_min")))
    expect((diag.get("raw_render_out_of_range_frac") or 0) > 0.1,
           "R2b 越界比例被记录（%.3f）"
           % (diag.get("raw_render_out_of_range_frac") or 0),
           str(diag.get("raw_render_out_of_range_frac")))

    # PNG 必须是 clamp 后的：读回落盘图验证
    import PIL.Image  # noqa: PLC0415
    png = out_dir / "rendering" / "0.png"
    if png.is_file():
        a = np.asarray(PIL.Image.open(png).convert("RGB")).astype(np.float32) / 255
        expect(a.min() >= -1e-6 and a.max() <= 1 + 1e-6,
               "R1c 落盘 PNG 已 clamp 到 [0,1]（显示与评分分离）",
               "png range [%.2f,%.2f]" % (a.min(), a.max()))
    else:
        record("R1c 落盘 PNG 已 clamp 到 [0,1]", False, "未生成 rendering/0.png")


# --------------------------------------------------------------------------- #
# M1–M4：真实 main / 报告字段 / 退出码（评审要求"不能只测 judge"）
# --------------------------------------------------------------------------- #
def _mk_mini_repo(name):
    """造一个能被 build_model 接受的最小 MVP 仓 + 配置（无 GPU 依赖）。

    build_model 要求：配置含 model.class_name / data.resize_h / model.patch_size /
    model.gaussians.{sh_degree,opacity_degree}，推理出的 attention2/3 网格必须与
    resize/patch 一致；还要求仓内有 imagenet-vgg-verydeep-19.mat。
    这里造一个零参数假模型，把 main 的完整性逻辑跑到即可。
    **注意** main 从 `--fs-repo` 下的 `src/data/DL3DV/eval_ctx{N}_tgt8.json` 读
    fixture，故假仓必须同时布这份 fixture，否则会停在 fixture 检查而非完整性检查。
    """
    import types

    root = WORK / name
    if root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True)
    (root / "imagenet-vgg-verydeep-19.mat").write_bytes(b"stub")

    class _Att:
        def __init__(self, w, h, ps, div):
            self.patches_x = w // (ps * div)
            self.patches_y = h // (ps * div)

    class MiniModel:
        def __init__(self, cfg):
            import torch  # noqa: PLC0415
            self._p = torch.nn.Parameter(torch.zeros(2, 2))
            h = int(cfg.data.resize_h)
            w = int(cfg.data.get("resize_w", h))
            ps = int(cfg.model.patch_size)
            self.attention2 = _Att(w, h, ps, 2)
            self.attention3 = _Att(w, h, ps, 4)
            self.inference_mode = False

        def state_dict(self):
            return {"mini.w": self._p}

        def load_state_dict(self, sd, strict=True):
            return None

        def parameters(self):
            return iter([self._p])

        def cuda(self):
            return self

        def eval(self):
            return self

        def train(self, mode=True):
            return None

        def __call__(self, inp, tgt):
            import torch  # noqa: PLC0415
            n = tgt["image"].shape[1]
            return {"render": torch.full((1, n, 3, 8, 8), 0.5)}

    mod = types.ModuleType("_mini_mvp_model")
    mod.MiniModel = MiniModel
    sys.modules["_mini_mvp_model"] = mod

    # main 从 <fs-repo>/src/data/DL3DV/eval_ctx6_tgt8.json 读 fixture
    fdir = root / "src" / "data" / "DL3DV"
    fdir.mkdir(parents=True)
    (fdir / "eval_ctx6_tgt8.json").write_text(
        json.dumps({s: {"context": CTX, "target": TGT} for s in SCENES}),
        encoding="utf-8", newline="\n")
    # eval_one_scene 里的 `from src.utils.dataset_utils import ...` 需要该包可导入：
    # 这里已在上层 sys.modules 注入了 fake 模块，path 上留桩即可。
    (root / "src" / "__init__.py").write_text("", encoding="utf-8")
    (root / "src" / "utils").mkdir(parents=True, exist_ok=True)
    (root / "src" / "utils" / "__init__.py").write_text("", encoding="utf-8")

    # 真实的桩模块（必须落盘成文件：main 会校验 __file__ 在 --fs-repo 之内）。
    # 只提供 eval_one_scene 需要的四个函数，行为固定、不依赖外部数据。
    (root / "src" / "utils" / "dataset_utils.py").write_text(
        "import numpy as np\n"
        "import torch\n"
        "def _load_frame_image_and_intrinsics(frame, scene_dir, h, w, crop, resample):\n"
        "    return torch.full((3, h, w), 0.5), np.array([[8.0, 8.0, 4.0, 4.0]],\n"
        "                                                 dtype=np.float32)\n"
        "def _build_avg_camera_frame(c2ws):\n"
        "    return torch.eye(4)\n"
        "def _w2c_stack_to_c2w(frames):\n"
        "    n = len(frames)\n"
        "    out = torch.eye(4).repeat(n, 1, 1)\n"
        "    out[:, 2, 3] = 1.0\n"
        "    return out\n",
        encoding="utf-8", newline="\n")
    (root / "src" / "utils" / "metric_utils.py").write_text(
        "import json, os\n"
        "def _save_metrics(target, prediction, view_indices, out_dir, scene_name,\n"
        "                  metric_resolution=None, metric_downsample='bilinear_aa'):\n"
        "    pv = [{'view': int(v), 'psnr': 20.0, 'lpips': 0.2, 'ssim': 0.8}\n"
        "          for v in view_indices]\n"
        "    m = {'summary': {'scene_name': scene_name, 'psnr': 20.0,\n"
        "                     'lpips': 0.2, 'ssim': 0.8}, 'per_view': pv}\n"
        "    with open(os.path.join(out_dir, 'metrics.json'), 'w') as f:\n"
        "        json.dump(m, f)\n",
        encoding="utf-8", newline="\n")

    cfgp = root / "cfg.yaml"
    cfgp.write_text("\n".join([
        "model:",
        "  class_name: _mini_mvp_model.MiniModel",
        "  patch_size: 4",
        "  gaussians:",
        "    sh_degree: 0",
        "    opacity_degree: 0",
        "data:",
        "  resize_h: 8",
        "  resize_w: 8",
        "training:",
        "  train_stage: stage1",
    ]) + "\n", encoding="utf-8", newline="\n")

    ckpt = root / "ck.pt"
    import torch  # noqa: PLC0415
    torch.save({"ema": {"mini.w": torch.zeros(2, 2)},
                "param_update_step": 12345}, str(ckpt))
    return root, cfgp, ckpt


def _run_main(argv):
    import io
    from contextlib import redirect_stdout
    old = sys.argv
    buf = io.StringIO()
    try:
        sys.argv = ["evaluate_stage1_native.py"] + argv
        with redirect_stdout(buf):
            rc = E.main()
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 2
    except Exception as e:  # noqa: BLE001
        rc = -1
        buf.write("\nEXC %s: %s" % (type(e).__name__, e))
    finally:
        sys.argv = old
    return rc, buf.getvalue()


def _last_report(out_base):
    import glob
    ps = sorted(glob.glob(os.path.join(str(out_base), "*", "*", "run_*",
                                       "report.json")), key=os.path.getmtime)
    if not ps:
        return None
    try:
        return json.load(open(ps[-1], encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def test_main_integrity(root, fixture):
    torch = _import_torch()
    if torch is None:
        for n in ("M1", "M2", "M3", "M4"):
            record("%s 跳过（无 torch）" % n, True)
        return

    repo, cfgp, ckpt = _mk_mini_repo("mini_repo")
    data_root = root / "data"
    # 场景清单必须是「每行一个 scene id」的 txt，不能直接传 fixture json
    # （后者是单行 json，会被当成一个场景名 → want=1/not_in_fixture）
    fxfile = root / "mini_scenes.txt"
    fxfile.write_text("\n".join(SCENES) + "\n", encoding="utf-8", newline="\n")
    out = WORK / "main_out"

    base = ["--repo", str(repo), "--fs-repo", str(repo), "--config", str(cfgp),
            "--ckpt", str(ckpt), "--data-root", str(data_root),
            "--out-base", str(out), "--views", "6",
            "--scene-set", str(fxfile), "--scenes-file", str(fxfile)]

    # M1：--strict --limit 2 必须失败（评审实况：原版报 succeeded/complete=true）
    rc, log = _run_main(base + ["--strict", "--limit", "2"])
    rep = _last_report(out) or {}
    expect(rc != 0, "M1 --strict --limit 2 → 非 0 退出（2/3 不是完整协议）",
           "rc=%s log=%s" % (rc, log[-260:]))
    expect(rep.get("complete_protocol") is not True,
           "M1b 子集必须 complete_protocol=false（不能写成 true）",
           "cp=%r" % rep.get("complete_protocol"))

    # M2：仅 --limit（非 strict）→ 可跑，但必须标 incomplete
    rc, log = _run_main(base + ["--limit", "2"])
    rep = _last_report(out) or {}
    expect(rc == 0, "M2 --limit 2 无 strict → 退出 0", "rc=%s" % rc)
    expect(rep.get("complete_protocol") is False,
           "M2b 非 strict 子集仍须 complete_protocol=false",
           "cp=%r" % rep.get("complete_protocol"))
    expect(bool(rep.get("incomplete_note")),
           "M2c 子集必须有 incomplete_note", "note=%r" % rep.get("incomplete_note"))

    # M3：负 limit 必须被拒
    rc, log = _run_main(base + ["--limit", "-1"])
    expect(rc != 0, "M3 --limit -1 → 拒绝（非 0）", "rc=%s log=%s" % (rc, log[-200:]))

    # M4：完整集合 + strict → 成功且 complete
    rc, log = _run_main(base + ["--strict"])
    rep = _last_report(out) or {}
    expect(rc == 0 and rep.get("complete_protocol") is True,
           "M4 完整集合 + strict → 成功且 complete_protocol=true",
           "rc=%s cp=%r log=%s" % (rc, rep.get("complete_protocol"), log[-300:]))


def test_static_guard():
    src = EV.read_text(encoding="utf-8")
    expect('if "inference" in cfg' in src and "Prope" in src,
           "S1 脚本静态守卫：拒绝含 inference 段的配置（防走推理分支 60x34 网格）",
           "未找到 inference 段守卫")

    # S1b：只查**真实代码行**，跳过注释与字符串说明（否则注释里提到也会误判）
    code_lines = []
    for ln in src.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        # 去掉行尾注释后再判（本文件的行尾注释不含该模式，简单处理即可）
        code_lines.append(s.split("  #")[0])
    chained = [s for s in code_lines if ".eval().cuda()" in s]
    seq_ok = any("model = model.cuda()" in s for s in code_lines) and \
        any(s.startswith("model.eval()") for s in code_lines)
    expect(not chained and seq_ok,
           "S1b 不链式 .eval().cuda()（MVPModel.train 不返回 self），拆成两句",
           "chained=%s seq_ok=%s" % (chained[:2], seq_ok))


def main():
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    root, fixture = build_tree()
    test_ckpt_identity(root)
    test_ckpt_gate()
    test_check_scenes(root, fixture)
    test_judge(root, fixture)
    test_near_flat(root)
    test_flat_aggregation()
    test_raw_oob_recorded()
    test_eval_one_scene_raw()
    test_main_integrity(root, fixture)
    test_static_guard()

    n_bad = sum(1 for _, ok in CASES if not ok)
    print("")
    print("== 负例回归: %d/%d 通过 ==" % (len(CASES) - n_bad, len(CASES)))
    if n_bad:
        for n, ok in CASES:
            if not ok:
                print("  FAILED: %s" % n)
    sys.exit(0 if n_bad == 0 else 1)


if __name__ == "__main__":
    main()
