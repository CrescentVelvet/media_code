import re
import sys
import zipfile

path = sys.argv[1] if len(sys.argv) > 1 else r"D:\ppt\20261204-海思vsFineSplatvsMVP对比.pptx"
z = zipfile.ZipFile(path)
pres = z.read("ppt/presentation.xml").decode()
rels = z.read("ppt/_rels/presentation.xml.rels").decode()
r2t = dict(re.findall(r'Id="(rId\d+)"[^>]*Target="([^"]+)"', rels))
order = re.findall(r'<p:sldId [^>]*r:id="(rId\d+)"', pres)
print(f"total={len(order)}")
for i, rid in enumerate(order):
    t = r2t[rid].split("/")[-1]
    try:
        x = z.read("ppt/slides/" + t).decode("utf-8", "ignore")
    except KeyError:
        print(i, "MISSING", t)
        continue
    txt = [s for s in re.findall(r"<a:t>([^<]*)</a:t>", x) if s.strip()]
    head = " / ".join(txt[:2])[:52]
    full = " ".join(txt)
    mark = ""
    if "插值核" in full:
        mark = "  <<< KERNEL"
    elif "输入分辨率完全不同" in full:
        mark = "  <<< RESOLUTION"
    elif "全部原始数值" in full:
        mark = "  <<< ALLNUM"
    elif "比海思高 0.80" in full:
        mark = "  <<< KPI"
    elif "怎么跑" in full:
        mark = "  <<< DEVIATION"
    elif "失效边界" in full:
        mark = "  <<< BOUNDARY"
    elif "公平性" in full:
        mark = "  <<< FAIR"
    elif "结论" in full and "均值" in full:
        mark = "  <<< CONCL"
    elif re.match(r"^case \d", head):
        mark = "  .case"
    print(f"{i:3d} {t:14s} {head}{mark}")
