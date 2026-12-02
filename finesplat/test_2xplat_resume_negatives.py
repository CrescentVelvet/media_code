"""35 号：判据判别力自检（负例注入）。

把 33 号作业的真实产物复制到临时目录，逐项注入「该被检出」的错误，
要求 compare_2xplat_8card_resume.py 每一项都判 FAIL。只跑正例的判据不可信。

负例：
  N1 删掉 B2.exit            → 「自然退出」必须失败（ckpt 存在不能替代退出码）
  N2 B2.exit 写 1            → 同上
  N3 抹掉 B2 日志的 Resumed EMA → EMA 恢复证据必须失败
  N4 抹掉 resumed: keep EMA restored → 覆盖检测必须失败
  N5 删 restore_probe.json   → 恢复瞬间探针缺失必须失败
  N6 把 restore_probe_bug.json 的 bug_detected 改 false → 「错误版本被检出」必须失败
  N7 把 B2 日志步号全改成从 1 起（伪重跑） → 「首个步号>120」必须失败
  N8 删 ckpt_240             → ckpt 可读必须失败
  N9 dmon 只留 4 张卡        → 8 卡参与度必须失败
  N10 注入一句 "CUDA out of memory" → 数值健康必须失败
"""
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

SRC = pathlib.Path("/data/00950754/output/stage1_2xp_resume/work")
JUDGE = "/data/00950754/code/media_code/finesplat/compare_2xplat_8card_resume.py"
PY = sys.executable
STOP = 240


def run(work):
    p = subprocess.run([PY, JUDGE, str(work), str(STOP)],
                       capture_output=True, text=True)
    return p.returncode, p.stdout


def prep(td):
    """复制最小产物集。

    ckpt 用**合成小张量**而不是软链真实 23GB 文件：判据只读 model/ema/
    fwdbwd_pass_step/param_update_step/optimizer 五个键，合成件足够验证判据
    逻辑；软链 23GB 会让每轮 torch.load 读满 23GB、10 个用例直接超时（实测）。
    """
    import torch

    w = td / "work"
    w.mkdir(parents=True)
    for tag in ("A", "B1", "B2"):
        shutil.copyfile(SRC / f"{tag}.log", w / f"{tag}.log")
    shutil.copyfile(SRC / "B2.exit", w / "B2.exit")
    for fn in ("restore_probe.json", "restore_probe_bug.json"):
        shutil.copyfile(SRC / fn, w / fn)
    (w / "dmon").mkdir()
    for p in (SRC / "dmon").glob("*.csv"):
        shutil.copyfile(p, w / "dmon" / p.name)

    def tiny(step, offset=0.0):
        sd = {"model": {"w": torch.full((4, 4), 1.0 + offset)},
              "ema": {"w": torch.full((4, 4), 0.9 + offset)},
              "optimizer": {"state": {}, "param_groups": []},
              "fwdbwd_pass_step": step, "param_update_step": step}
        return sd

    for d in ("ckpt_A", "ckpt_B"):
        (w / d).mkdir()
        for step in (120, 240):
            # A 与 B 同一 step 给同样的值：基线下 model/ema 差必须为 0 才不误判
            torch.save(tiny(step), w / d / f"ckpt_{step:016d}.pt")
    return w


def main():
    ok = True
    cases = []

    # 基线：未注入必须通过（证明注入前的产物本身是 PASS 状态）
    with tempfile.TemporaryDirectory() as td:
        w = prep(pathlib.Path(td))
        rc, out = run(w)
        good = rc == 0
        print(f"{'PASS' if good else 'FAIL'} 基线（未注入）rc={rc} 期望=0", flush=True)
        ok &= good
        if not good:
            print(out[-2000:])

    def case(name, mutate, expect_hint):
        nonlocal ok
        with tempfile.TemporaryDirectory() as td:
            w = prep(pathlib.Path(td))
            mutate(w)
            rc, out = run(w)
            good = rc != 0
            hit = expect_hint in out
            print(f"{'PASS' if good and hit else 'FAIL'} {name}: rc={rc}（期望≠0），"
                  f"命中关键词={hit}", flush=True)
            if not good:
                print("   ❌ 错误版本没被检出（判据无判别力）")
            elif not hit:
                print(f"   ⚠️ 非零退出但原因不是预期（找 {expect_hint!r}）")
            ok &= good and hit

    def n1(w):
        (w / "B2.exit").unlink()

    case("N1 删 B2.exit", n1, "B2.exit 缺失")

    def n2(w):
        (w / "B2.exit").write_text("1\n")

    case("N2 B2.exit=1", n2, "真实退出码=1")

    def n3(w):
        p = w / "B2.log"
        p.write_text(p.read_text(encoding="utf-8").replace("Resumed EMA", "Resumed XXX"))

    case("N3 抹掉 Resumed EMA", n3, "EMA 恢复")

    def n4(w):
        p = w / "B2.log"
        p.write_text(p.read_text(encoding="utf-8")
                     .replace("resumed: keep EMA restored", "resumed: XXX"))

    case("N4 抹掉 keep EMA restored", n4, "保留 EMA")

    def n5(w):
        (w / "restore_probe.json").unlink()

    case("N5 删 restore_probe.json", n5, "restore_probe.json 缺失")

    def n6(w):
        p = w / "restore_probe_bug.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["bug_detected"] = False
        p.write_text(json.dumps(d), encoding="utf-8")

    case("N6 bug_detected=false", n6, "错误版本被检出")

    def n7(w):
        import re
        p = w / "B2.log"
        t = p.read_text(encoding="utf-8")
        t = re.sub(r"Forward step:\s+12[1-9]", "Forward step:      1", t)
        p.write_text(t, encoding="utf-8")

    case("N7 B2 步号伪重跑", n7, "首个打印步号")

    def n8(w):
        (w / "ckpt_B" / f"ckpt_{240:016d}.pt").unlink()

    case("N8 删 ckpt_240", n8, "ckpt_240 缺失")

    def n9(w):
        for p in sorted((w / "dmon").glob("*.csv")):
            lines = [ln for ln in p.read_text().splitlines()
                     if ln.lstrip().startswith("#") or ln.split()[0] in ("0", "1", "2", "3")]
            p.write_text("\n".join(lines) + "\n")

    case("N9 dmon 只剩 4 卡", n9, "升载 GPU 数")

    def n10(w):
        p = w / "A.log"
        p.write_text(p.read_text(encoding="utf-8") + "\nCUDA out of memory\n")

    case("N10 注入 OOM", n10, "OOM=1")

    def n11(w):
        # GPT 复审指出的漏检面：指标自己写成 nan（不是显式 "NaN or Inf loss" 跳步）
        p = w / "B2.log"
        p.write_text(p.read_text(encoding="utf-8")
                     + "\nloss: nan | l2_loss: 0.1\n", encoding="utf-8")

    case("N11 loss 写成 nan", n11, "数值nan/inf=1")

    print("\n== 判别力自检: 通过（11/11 错误版本均被检出）==" if ok
          else "\n== 判别力自检: 失败 ==")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
