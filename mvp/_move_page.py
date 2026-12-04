"""把 pptx 中某个 slide 从当前位置移动到指定索引（只改 presentation.xml 的 sldIdLst 顺序）。

用法: python _move_page.py <pptx> <from_index> <to_index>
"""
import re
import shutil
import sys
import zipfile

path, frm, to = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
shutil.copy(path, path + ".bak_move")

zin = zipfile.ZipFile(path)
items = {n: zin.read(n) for n in zin.namelist()}
zin.close()

pres = items["ppt/presentation.xml"].decode()
m = re.search(r"<p:sldIdLst>(.*?)</p:sldIdLst>", pres, re.S)
body = m.group(1)
entries = re.findall(r"<p:sldId [^/]*/>", body)
print(f"before: {len(entries)} pages, move {frm} -> {to}")
assert 0 <= frm < len(entries) and 0 <= to < len(entries)

e = entries.pop(frm)
entries.insert(to, e)
new_body = "".join(entries)
pres2 = pres[:m.start(1)] + new_body + pres[m.end(1):]
items["ppt/presentation.xml"] = pres2.encode()

with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
    for n, d in items.items():
        z.writestr(n, d)
print("done")
