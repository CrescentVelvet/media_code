"""删除 pptx 中指定索引的页（清理 sldIdLst + rels + 孤立 slide 文件）。

用法: python _drop_page.py <pptx> <index> [index...]
"""
import re
import shutil
import sys
import zipfile

path = sys.argv[1]
drops = sorted({int(x) for x in sys.argv[2:]}, reverse=True)
shutil.copy(path, path + ".bak_drop")

zin = zipfile.ZipFile(path)
items = {n: zin.read(n) for n in zin.namelist()}
zin.close()

pres = items["ppt/presentation.xml"].decode()
rels = items["ppt/_rels/presentation.xml.rels"].decode()
r2t = dict(re.findall(r'Id="(rId\d+)"[^>]*Target="([^"]+)"', rels))

m = re.search(r"<p:sldIdLst>(.*?)</p:sldIdLst>", pres, re.S)
entries = re.findall(r"<p:sldId [^/]*/>", m.group(1))
ids = [re.search(r'r:id="(rId\d+)"', e).group(1) for e in entries]
print(f"before={len(entries)} drop={drops}")

for idx in drops:
    rid = ids.pop(idx)
    entries.pop(idx)
    tgt = r2t[rid].split("/")[-1]
    slide_key = "ppt/slides/" + tgt
    rels_key = "ppt/slides/_rels/" + tgt + ".rels"
    items.pop(slide_key, None)
    items.pop(rels_key, None)
    # 从 rels 里删掉这条关系
    rels = re.sub(r'<Relationship [^>]*Id="%s"[^>]*/>' % rid, "", rels)
    print(f"  dropped idx={idx} {tgt}")

pres = pres[:m.start(1)] + "".join(entries) + pres[m.end(1):]
items["ppt/presentation.xml"] = pres.encode()
items["ppt/_rels/presentation.xml.rels"] = rels.encode()

with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
    for n, d in items.items():
        z.writestr(n, d)
print(f"after={len(entries)}")
