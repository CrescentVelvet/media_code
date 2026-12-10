#!/usr/bin/env python3
"""test_02b_make_ctx10_fixture.py — ctx10 自一致 fixture 派生的自测。

  T1 抽取规则：从 12 个位置取 10 个，去两端、去 index 3/8、互不相同、升序
  T2 target ≡ context **逐位相同**（不是"集合相同"）
  T3 帧数不足的场景当 `--require-all-scenes` 时必须让它失败
  T4 回读校验：写出的 json 里 target 真的等于 context
  T5 `_manifest_self.json` 含 fixture 自身 sha256（这是 50 号 summary 缺的字段）
  T6 `--scenes-file` 过滤生效

用法：python3 finesplat/test_02b_make_ctx10_fixture.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(SCRIPT_DIR, "02b_make_ctx10_fixture.py")


class Checker:
    def __init__(self):
        self.n = 0
        self.bad = []

    def ok(self, cond, msg):
        if cond:
            self.n += 1
        else:
            self.bad.append(msg)

    def report(self):
        print()
        if self.bad:
            print(f"❌ 失败 {len(self.bad)} / 通过 {self.n}")
            for m in self.bad:
                print("   -", m)
            return 1
        print(f"✅ 全部通过（{self.n} 项）")
        return 0


def main() -> int:
    c = Checker()
    tmp = tempfile.mkdtemp(prefix="t02b_")

    # 构造源 fixture：3 个正常场景 + 1 个帧数不足的场景
    src = os.path.join(tmp, "eval_ctx12_tgt8.json")
    fake = {
        "s_good1": {"context": list(range(0, 120, 10)), "target": [3, 14, 17]},
        "s_good2": {"context": [0, 13, 21, 32, 39, 46, 58, 69, 82, 90, 95, 99],
                    "target": [3, 14, 17]},
        "s_good3": {"context": [5, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115],
                    "target": [1, 2]},
        # 帧数只有 50，而抽取的最大索引会到 115 → 必须被剔除
        "s_short": {"context": [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 48, 49],
                    "target": [1]},
    }
    with open(src, "w", encoding="utf-8") as f:
        json.dump(fake, f)

    # 造数据根。s_short 的 ctx 最大索引 49（抽取后仍含 49），故需要 50 帧；
    # 磁盘只给 40 帧 → 必须被剔除（这是 T3 要验的「差一/不足」判据）
    droot = os.path.join(tmp, "data")
    for sid, nfr in (("s_good1", 120), ("s_good2", 120), ("s_good3", 120),
                     ("s_short", 40)):
        d = os.path.join(droot, "test", sid)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "opencv_cameras.json"), "w",
                  encoding="utf-8") as f:
            json.dump({"scene_name": sid,
                       "frames": [{"file_path": f"images_4/f{i:05d}.png"}
                                  for i in range(nfr)]}, f)

    out = os.path.join(tmp, "fx")

    # ---- T1/T2/T4/T5：不核对数据，全量派生
    r = subprocess.run([sys.executable, SCRIPT, "--src-fixture", src,
                        "--out-dir", out], capture_output=True, text=True)
    c.ok(r.returncode == 0, f"全量派生应成功，实际 {r.returncode}\n{r.stderr[-400:]}")
    fp = os.path.join(out, "eval_ctx10_self.json")
    c.ok(os.path.isfile(fp), "fixture 未写出")
    if os.path.isfile(fp):
        got = json.load(open(fp, encoding="utf-8"))
        c.ok(len(got) == 4, f"应派生 4 个场景（不核对数据时不过滤），实际 {len(got)}")
        for sid, v in got.items():
            ctx, tgt = list(v["context"]), list(v["target"])
            c.ok(len(ctx) == 10, f"{sid} context 应为 10 个，实际 {len(ctx)}")
            c.ok(len(set(ctx)) == 10, f"{sid} context 有重复: {ctx}")
            c.ok(ctx == sorted(ctx), f"{sid} context 非升序: {ctx}")
            c.ok(ctx == tgt, f"{sid} target≠context（逐位）: {ctx} vs {tgt}")
        # T1 具体规则：s_good2 的 ctx12 抽掉 index 3(=32) 和 8(=82)
        if "s_good2" in got:
            c.ok(got["s_good2"]["context"] == [0, 13, 21, 39, 46, 58, 69, 90, 95, 99],
                 f"T1 抽取规则错: {got['s_good2']['context']}")

    man = os.path.join(out, "_manifest_self.json")
    c.ok(os.path.isfile(man), "manifest 未写出")
    if os.path.isfile(man):
        m = json.load(open(man, encoding="utf-8"))
        c.ok("fixture_sha256" in m and len(m["fixture_sha256"]) == 64,
             "T5 manifest 缺 fixture_sha256")
        c.ok(m.get("mode") == "self_consistency", "T5 mode 字段错")
        c.ok(m.get("views") == 10, "T5 views 字段错")

    # ---- T3：给 data-root 且 s_short 帧数不足 → 剔除；require-all 时失败
    out2 = os.path.join(tmp, "fx2")
    r = subprocess.run([sys.executable, SCRIPT, "--src-fixture", src,
                        "--out-dir", out2, "--data-root", droot,
                        "--require-all-scenes"],
                       capture_output=True, text=True)
    c.ok(r.returncode != 0,
         f"T3 有场景帧数不足 + require-all 应失败，实际 {r.returncode}")
    c.ok("s_short" in r.stdout, f"T3 应提到 s_short，stdout:\n{r.stdout[-500:]}")
    fp2 = os.path.join(out2, "eval_ctx10_self.json")
    if os.path.isfile(fp2):
        got2 = json.load(open(fp2, encoding="utf-8"))
        c.ok("s_short" not in got2, "T3 s_short 不该留在 fixture 里")
        c.ok(len(got2) == 3, f"T3 应剩 3 个场景，实际 {len(got2)}")

    # ---- T6：scenes-file 过滤
    sf = os.path.join(tmp, "scenes.txt")
    open(sf, "w", encoding="utf-8").write("s_good1\ns_good3\n")
    out3 = os.path.join(tmp, "fx3")
    r = subprocess.run([sys.executable, SCRIPT, "--src-fixture", src,
                        "--out-dir", out3, "--scenes-file", sf],
                       capture_output=True, text=True)
    c.ok(r.returncode == 0, f"T6 应成功，实际 {r.returncode}\n{r.stderr[-300:]}")
    fp3 = os.path.join(out3, "eval_ctx10_self.json")
    if os.path.isfile(fp3):
        got3 = json.load(open(fp3, encoding="utf-8"))
        c.ok(set(got3) == {"s_good1", "s_good3"},
             f"T6 过滤结果错: {sorted(got3)}")

    return c.report()


if __name__ == "__main__":
    sys.exit(main())
