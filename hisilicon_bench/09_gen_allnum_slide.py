#!/usr/bin/env python3
"""生成「全部原始数值」总表的 slide DSL（34 case × 四模型逐例 PSNR）。

版式：1280x720。顶部深蓝条 + 标题 + 口径副标题 + 1px 分隔线；
主体左右两张 570px 宽表格（各 1 表头 + 17 数据行），底部深蓝结论条。
数值按模型色着色（红/蓝/紫/绿），Δ = 海思 − 该 case 最佳 FineSplat 变体。

字号取 12：11 也能过 lint 但 34 行密表偏小；12 需把表格 top 压到 130、
height 放到 498 才满足 child-containment（18 行 × 12px 行高）。

Env:
  OUT_ROOT     结果目录（默认 /mnt/d/output/results/hisilicon_bench）
  SLIDES_DIR   slide 输出目录
"""
import csv
import io
import os

OUT_ROOT = os.environ.get("OUT_ROOT", "/mnt/d/output/results/hisilicon_bench")
SLIDES_DIR = os.environ.get(
    "SLIDES_DIR", "/mnt/d/ppt/_src/20261202-海思vsFineSplat渲染质量对比/slides"
)
OUT_NAME = os.environ.get("OUT_NAME", "12.slide")

MODELS = ["hisi", "fs_s1_p", "fs_s1_sfm", "fs_s1_np"]
COLOR = {"hisi": "#D9534F", "fs_s1_p": "#1E4FA8", "fs_s1_sfm": "#7A4AA8", "fs_s1_np": "#1E965A"}
HEAD = ["case", "海思", "s1_p", "s1_sfm", "s1_np", "Δ"]
FS = ["fs_s1_p", "fs_s1_sfm", "fs_s1_np"]
ZEBRA = "#F7F9FC"
HEADER_BG = "#1E4FA8"


def load(tag):
    p = os.path.join(OUT_ROOT, f"summary_{tag}.csv")
    with open(p, encoding="utf-8") as f:
        return {r["case"]: r for r in csv.DictReader(f) if r["status"] == "ok"}


def cnum(case):
    return int(case.replace("case", "").split("_")[0])


def tc(text, color, zebra=False, bold=False):
    """生成一个表格单元格。"""
    style = "{ fontSize: 12, color: '%s'%s }" % (color, ", bold: true" if bold else "")
    cell = "{ text: '%s', textStyle: %s%s }" % (
        text,
        style,
        ", cellStyle: { background: { color: '%s' } }" % ZEBRA if zebra else "",
    )
    return cell


def data_row(case_no, h, p, s, npv, zebra):
    best = max(x for x in (p, s, npv) if x is not None)
    delta = h - best
    if abs(delta) < 0.1:
        dcolor = "#8B97A8"
    elif delta > 0:
        dcolor = "#1A2230"
    else:
        dcolor = "#1E965A"
    vals = [
        ("case %d" % case_no, "#1A2230", True),
        ("%.3f" % h, COLOR["hisi"], True),
        ("%.3f" % p, COLOR["fs_s1_p"], False),
        ("—" if s is None else "%.3f" % s, COLOR["fs_s1_sfm"], False),
        ("%.3f" % npv, COLOR["fs_s1_np"], False),
        ("%+.3f" % delta, dcolor, False),
    ]
    cells = [tc(t, c, zebra, b) for (t, c, b) in vals]
    return "                [\n" + ",\n".join("                    " + c for c in cells) + "\n                ]"


def header_row():
    cells = [
        "{ text: '%s', textStyle: { bold: true, color: '#FFFFFF', fontSize: 12 },"
        " cellStyle: { background: { color: '%s' } } }" % (t, HEADER_BG)
        for t in HEAD
    ]
    return "                [\n" + ",\n".join("                    " + c for c in cells) + "\n                ]"


def table(rows, left):
    body = [header_row()] + rows
    return """    <Box style={{ position: 'absolute', top: 130, left: %d, width: 570 }}>
        <Table
            style={{ width: 570, height: 498 }}
            defaultTextStyle={{ fontSize: 12, textAlign: 'center', color: '#1A2230' }}
            defaultCellStyle={{
                border: {
                    left: { width: 1, color: '#E2E8F0' },
                    right: { width: 1, color: '#E2E8F0' },
                    top: { width: 1, color: '#E2E8F0' },
                    bottom: { width: 1, color: '#E2E8F0' },
                },
            }}
            cells={[
%s
            ]}
        />
    </Box>
""" % (left, ",\n".join(body))


def fmt_stats(title, values):
    return "　".join("%s %s" % (t, v) for t, v in zip(title, values))


def main():
    d = {m: load(m) for m in MODELS}
    base = set(d["hisi"]) & set(d["fs_s1_p"]) & set(d["fs_s1_np"])
    rows = sorted(base, key=cnum)
    n = len(rows)
    assert n == 34, "期望 34 个 case，实际 %d" % n

    num = {}
    for c in rows:
        num[c] = (cnum(c), float(d["hisi"][c]["psnr_mean"]),
                  float(d["fs_s1_p"][c]["psnr_mean"]),
                  float(d["fs_s1_sfm"][c]["psnr_mean"]) if c in d["fs_s1_sfm"] else None,
                  float(d["fs_s1_np"][c]["psnr_mean"]))

    left_rows = [data_row(*num[c], zebra=(i % 2 == 1)) for i, c in enumerate(rows[:17])]
    right_rows = [data_row(*num[c], zebra=(i % 2 == 1)) for i, c in enumerate(rows[17:])]

    # 统计（只算有值的）
    def col(m):
        return [num[c][1 + MODELS.index(m)] for c in rows if num[c][1 + MODELS.index(m)] is not None]

    means = [sum(col(m)) / len(col(m)) for m in MODELS]
    meds = []
    for m in MODELS:
        v = sorted(col(m))
        k = len(v)
        meds.append(v[k // 2] if k % 2 else (v[k // 2 - 1] + v[k // 2]) / 2)
    allv = [x for m in MODELS for x in col(m)]
    hmin, hmax = min(col("hisi")), max(col("hisi"))
    print("   海思极差 %.3f–%.3f　全表 %.3f–%.3f" % (hmin, hmax, min(allv), max(allv)))

    dsl = """<Slide style={{ width: 1280, height: 720, background: '#FFFFFF', padding: 0, position: 'relative' }}>
    <Box style={{ position: 'absolute', top: 0, left: 0, width: 1280, height: 8, background: '#1E4FA8' }} />

    <Box style={{ position: 'absolute', top: 46, left: 60, width: 1160 }}>
        <Text style={{ fontSize: 31, fontWeight: 'bold', color: '#0E3F8C', lineHeight: 1.22 }}>
            全部原始数值：34 个 case × 四模型逐例 PSNR
        </Text>
        <Text style={{ fontSize: 13, color: '#8B97A8', marginTop: 6, lineHeight: 1.4 }}>
            单位 dB　·　704×704 白底整图　·　每格为该 case 10 个输入视角均值　·　Δ = 海思 − 该 case 最佳 FineSplat 变体
        </Text>
        <Box style={{ width: 1160, height: 1, background: '#D6DCE5', marginTop: 8 }} />
    </Box>

%s
%s
    <Box style={{ position: 'absolute', top: 634, left: 60, width: 1160, background: '#0E3F8C', borderRadius: 4, padding: '10px 20px' }}>
        <Text style={{ fontSize: 14, color: '#FFFFFF', lineHeight: 1.45 }}>
            均值　海思 <span style={{ fontWeight: 'bold' }}>%.3f</span>　s1_p %.3f　s1_sfm %.3f（n=%d）　s1_np %.3f　｜　中位 %.3f / %.3f / %.3f / %.3f　｜　海思极差 %.3f–%.3f
        </Text>
        <Text style={{ fontSize: 13, color: '#B9CCEB', lineHeight: 1.4 }}>
            case6、case14 的 SfM 不可用（近纯旋转仅注册 2/10 与 9/10 帧），记「—」且不参与该列均值；其余 32 例海思全部胜出。
        </Text>
    </Box>
</Slide>
""" % (
        table(left_rows, 60),
        table(right_rows, 650),
        means[0], means[1], means[2], len(col("fs_s1_sfm")), means[3],
        meds[0], meds[1], meds[2], meds[3],
        hmin, hmax,
    )

    out = os.path.join(SLIDES_DIR, OUT_NAME)
    with io.open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(dsl)
    print("✅ 写出 %s（%d case，左 %d 行 / 右 %d 行）" % (out, n, len(left_rows), len(right_rows)))
    print("   均值 %.3f / %.3f / %.3f / %.3f" % tuple(means))


if __name__ == "__main__":
    main()
