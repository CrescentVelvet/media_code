"""Build a self-contained local review page from the same mobile PLYs used for scoring."""
import argparse
import base64
import csv
from io import BytesIO
import json
from pathlib import Path
import runpy
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
score = runpy.run_path(str(HERE/'130b_score_captures.py'))
studio = score['studio']
NAMES = {'006':'室内侧光', '020':'坐姿微动', '039':'室外坐姿',
         '101':'黄色恐龙', '102':'路由器书本', '103':'黑色凳子'}


def encode(x):
    buf = BytesIO()
    Image.fromarray(x).save(buf,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode('ascii')


def table(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def build(root):
    scores = table(root/'views.csv')
    per_case = []
    for r in table(root/'runs.csv'):
        c = r['case']
        folder = root/c
        with np.load(folder/'extra.npz') as data:
            cams,k,gt = data['c2w'],data['K'],data['rgb']
        frames = json.loads((folder/'split.json').read_bytes())['hold']
        views = [dict(frame=f['index'],gt=dict(src=encode(im))) for f,im in zip(frames,gt,strict=True)]
        for label in score['EXPORTS']:
            path = folder/'S'/(label+'.ply')
            points = np.frombuffer(path.read_bytes().split(b'end_header\n',1)[1],'<f4').reshape(-1,62)
            rgb = score['render'](studio.tensor(points),cams,k,336)
            for view,im,target in zip(views,rgb,gt,strict=True):
                row, = [v for v in scores if v['case']==c and v['export']==label and
                        int(v['frame'])==view['frame']]
                assert abs(float(row['full336'])-score['db']((im-target/255.)**2))<.0001
                view[label] = dict(src=encode(np.rint(im*255).astype('u1')),
                                   metrics=[float(row[x]) for x in ('full336','subject336','background336')])
        per_case.append(dict(name=c+' · '+NAMES[c],kind='人脸' if c[0]=='0' else '物体',
                             seconds=int(r['firstMs'])/1000,frames=views))
    assert len(per_case)==6
    html = (HERE/'generalization/review.html').read_text(encoding='utf8')
    dest = root/'index.html'
    dest.write_text(html.replace('/*DATA*/[]',json.dumps(per_case,ensure_ascii=False,allow_nan=False)),
                    encoding='utf8')
    print(dest.name, dest.stat().st_size)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--cached-gsplat',action='store_true')
    args = parser.parse_args()
    if args.cached_gsplat:
        import gsplat_cuda
        sys.modules['gsplat.csrc'] = gsplat_cuda
    build(args.root)
