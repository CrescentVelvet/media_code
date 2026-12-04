import zipfile, re, sys

path = sys.argv[1] if len(sys.argv) > 1 else r"D:\ppt\20261204-海思vsFineSplatvsMVP对比.pptx"
z = zipfile.ZipFile(path)
pres = z.read("ppt/presentation.xml").decode()
rels = z.read("ppt/_rels/presentation.xml.rels").decode()
r2t = dict(re.findall(r'Id="(rId\d+)"[^>]*Target="([^"]+)"', rels))
order = re.findall(r'<p:sldId [^>]*r:id="(rId\d+)"', pres)
print("总页数", len(order))
for i, rid in enumerate(order):
    t = r2t[rid].split("/")[-1]
    try:
        x = z.read("ppt/slides/" + t).decode("utf-8", "ignore")
    except KeyError:
        print(i, "MISSING", t); continue
    txt = [s for s in re.findall(r"<a:t>([^<]*)</a:t>", x) if s.strip()]
    head = " / ".join(txt[:2])[:60]
    if i < 12 or i >= 42:
        print(f"{i:2d}  {t:14s} {head}")
