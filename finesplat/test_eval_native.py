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
# S1：结构自检——必须拒绝含 inference 段的配置
# --------------------------------------------------------------------------- #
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
