"""按「源索引列表」一次性重排 pptx 页序。

用法: python _reorder.py <pptx> <逗号分隔的新顺序的源索引>

只改 presentation.xml 的 sldIdLst 顺序，不动 slide 内容。
比连续调用 _move_page 可靠：不会因中间态索引漂移而错位。
"""
import re
import shutil
import sys
import zipfile

path = sys.argv[1]
want = [int(x) for x in sys.argv[2].split(",")]
shutil.copy(path, path + ".bak_reorder")

zin = zipfile.ZipFile(path)
items = {n: zin.read(n) for n in zin.namelist()}
zin.close()

pres = items["ppt/presentation.xml"].decode()
m = re.search(r"<p:sldIdLst>(.*?)</p:sldIdLst>", pres, re.S)
entries = re.findall(r"<p:sldId [^/]*/>", m.group(1))
assert len(want) == len(entries), f"页数不符：给 {len(want)}，实际 {len(entries)}"
assert sorted(want) == list(range(len(entries))), "源索引必须是 0..n-1 的排列"

new = "".join(entries[i] for i in want)
items["ppt/presentation.xml"] = (pres[:m.start(1)] + new + pres[m.end(1):]).encode()

with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
    for n, d in items.items():
        z.writestr(n, d)
print(f"done: {len(entries)} pages reordered")
