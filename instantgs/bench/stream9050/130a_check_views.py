"""Check Stage1 metadata and write corrected copies for verified clips outside the source."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def write_views(path, out):
    with (out/'calibration.csv').open(encoding='utf8') as f:
        rows = {r['mode']:r for r in csv.DictReader(f)}
    best = rows['stageFixCy']
    if (best['case']!=out.name or int(best['matches'])<100 or float(best['good'])<60 or
            float(best['good'])<max(float(rows[k]['good']) for k in ('stageAsIs','stageW2C','stageBoth'))+10):
        raise ValueError(f'No clear winner for {out.name}')
    source = path.read_bytes()
    if best['sourceSHA']!=hashlib.sha256(source).hexdigest():
        raise ValueError('Camera metadata changed since calibration')
    data = json.loads(source)
    for item in data['views']:
        c = np.reshape(item['c2w'],(4,4))
        for name in ('K448','K704'):
            K = item[name]
            if K[3]==0:
                K[3] = K[2]
        np.testing.assert_allclose(np.array(item['K448'])*704/448,item['K704'],rtol=.00001)
        item['w2c'] = np.linalg.inv(c).ravel().tolist()
        np.testing.assert_allclose(c@np.reshape(item['w2c'],(4,4)),np.eye(4),atol=1.e-10)
    target = out/'stage1_views.checked.json'
    if target.resolve()==path.resolve():
        raise ValueError('Refusing to overwrite source')
    target.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
    return hashlib.sha256(target.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('root',type=Path)
    args = parser.parse_args()
    selected = {'物体-黄色恐龙':'101','物体-路由器书本':'102','物体-黑色凳子':'103'}
    rows = []
    for key,kind in (('portrait','人像'),('object','物体')):
        base = args.source/f'前馈式测试{kind}用例数据'
        if base.resolve() in args.root.resolve().parents or base.resolve()==args.root.resolve():
            raise ValueError('Use a separate output directory')
        for path in sorted(base.glob('*/stage1_views.json')):
            name = path.parent.name
            case = (name[:3] if name[:3] in ('006','020','039') else
                    next((k for p,k in selected.items() if name.startswith(p+'-')),''))
            raw = path.read_bytes()
            views = json.loads(raw)['views']
            cw,wc = [np.array([v[x] for v in views]).reshape(-1,4,4) for x in ('c2w','w2c')]
            dw = wc-np.linalg.inv(cw)
            err = np.abs(dw).max((1,2))
            row = dict(kind=key,case=case,sourceSHA=hashlib.sha256(raw).hexdigest(),
                       cameras=len(views),badInverse=int((err>1.e-4).sum()),
                       cy448zero=sum(v['K448'][3]==0 for v in views),
                       cy704zero=sum(v['K704'][3]==0 for v in views),
                       maxRotationMismatch=round(abs(cw[:,:3,:3].transpose(0,2,1)-wc[:,:3,:3]).max(),8),
                       translationMaxAbs=round(abs(dw[:,:3,3]).max(),8),
                       checkedSHA=write_views(path,args.root/case) if case else '')
            assert raw==path.read_bytes()
            rows.append(row)
    if sum(bool(r['checkedSHA']) for r in rows)!=6:
        raise ValueError('Expected six checked scenes')
    with (args.root/'inventory.csv').open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), {k:sum(r[k] for r in rows)
                      for k in ('cameras','badInverse','cy448zero','cy704zero')})


if __name__=='__main__':
    main()
