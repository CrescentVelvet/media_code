"""Prepare six out-of-sample clips and compare camera conventions on matched features."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'adaptive'))
from prepare_portraits import prepare_scene, register

CASES = {'006':'006', '020':'020', '039':'039',
         '101':'物体-黄色恐龙', '102':'物体-路由器书本', '103':'物体-黑色凳子'}


def intrinsic(v):
    x,y,a,b = v
    return np.array([[x,0,a],[0,y,b],[0,0,1.]],float)


def tracks(images):
    sift = cv2.SIFT_create(nfeatures=1700)
    desc = []
    for path in images:
        img = cv2.imread(str(path),cv2.IMREAD_GRAYSCALE | cv2.IMREAD_IGNORE_ORIENTATION)
        h,w = img.shape
        y = (h-w)//2
        k,d = sift.detectAndCompute(cv2.resize(img[y:y+w],(448,448),interpolation=cv2.INTER_AREA),None)
        desc.append((np.array([p.pt for p in k])+0.5,d))
    matcher = cv2.BFMatcher()
    for i, ((a,x),(b,y)) in enumerate(zip(desc,desc[1:])):
        if x is None or y is None:
            continue
        def nearest(d1,d2):
            return {(u.queryIdx,u.trainIdx) for u,v in matcher.knnMatch(d1,d2,k=2)
                    if u.distance<.78*v.distance}
        pairs = sorted(nearest(x,y) & {(b,a) for a,b in nearest(y,x)})
        if len(pairs)>=12:
            p,q = np.array(pairs).T
            yield i,a[p],b[q]


def errors(pairs, projections):
    errors, positive = [], []
    for i, a,b in pairs:
        left,right = projections[i:i+2]
        X = cv2.triangulatePoints(left,right,a.T,b.T).T
        X = X/np.where(np.abs(X[:,3:])>1e-10,X[:,3:],np.nan)
        ok = np.isfinite(X).all(axis=1)
        err = np.zeros(len(a))
        for P,uv in ((left,a),(right,b)):
            z = X@P.T
            ok &= z[:,2]>0
            r = np.linalg.norm(z[:,:2]/z[:,2:]-uv,axis=1)
            err = np.maximum(err,np.nan_to_num(r,nan=1e6,posinf=1e6))
        errors.extend(err)
        positive.extend(ok)
    err = np.asarray(errors)
    pos = np.asarray(positive)
    if len(err)<40:
        raise ValueError(f'Cannot verify cameras with {len(err)} matches')
    return dict(pairs=len(pairs),matches=len(err),positive=round(pos.mean()*100,3),
                good=round((pos & (err<2)).mean()*100,3),medianPx=round(float(np.median(err)),4))


def audit(scene, case, out):
    metadata = (scene/'stage1_views.json').read_bytes()
    views = json.loads(metadata)['views']
    cw,wc = [np.array([v[key] for v in views]).reshape(-1,4,4) for key in ('c2w','w2c')]
    stat = dict(case=case,stageViews=len(views),sourceSHA=hashlib.sha256(metadata).hexdigest(),
                c2wMaxAbs=round(float(np.abs(np.linalg.inv(wc)-cw).max()),6),
                missingCy=sum(v['K448'][3]==0 for v in views))
    pairs = list(tracks([scene/'images'/v['img'] for v in views]))
    k = np.array([intrinsic(v['K448']) for v in views])
    fixed = k.copy()
    fixed[:,1,2] = fixed[:,0,2]
    for label,extr,cam in [('stageAsIs',np.linalg.inv(cw),k),('stageFixCy',np.linalg.inv(cw),fixed),
                           ('stageW2C',wc,k),('stageBoth',wc,fixed)]:
        yield dict(**stat,mode=label,**errors(pairs,cam@extr[:,:3]))
    split = json.loads((out/'split.json').read_bytes())
    folder = out/split['clip']
    meta = (folder/'ar_frames_meta.bin').read_bytes()
    assert len(meta)==16+184*40
    m = np.stack([np.frombuffer(meta,'<f4',25,offset=16+184*i+24) for i in range(40)]).astype(float)
    poses = m[:,:16].reshape(-1,4,4)
    np.testing.assert_allclose(np.linalg.det(poses[:,:3,:3]),1,atol=2e-6)
    K = m[:,16:].reshape(-1,3,3)*np.array([448/1008,448/1008,1])[None,:,None]
    assert np.isfinite(m).all() and np.all(abs(K[:,:2,2]-224)<12)
    eq = K.copy()
    eq[:,1,2] = eq[:,0,2]
    pairs = list(tracks([scene/'src_data/images'/f"{r['stamp']}.jpg" for r in split['train']]))
    for label,extr,cam in [('rawNoInverse',poses,K),('rawEqual',np.linalg.inv(poses),eq),
                           ('rawCalibrated',np.linalg.inv(poses),K)]:
        r = errors(pairs,cam@extr[:,:3])
        yield dict(**stat,mode=label,**r)
        if label=='rawCalibrated' and (r['positive']<55 or r['good']<35):
            raise ValueError(f'Inspect calibration for {case} before replay: {r}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('root',type=Path)
    parser.add_argument('--cases',nargs='+',choices=CASES,default=list(CASES))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--register',action='store_true')
    mode.add_argument('--audit-only',action='store_true')
    args = parser.parse_args()
    cv2.setNumThreads(3)
    for case in args.cases:
        out = args.root/case
        if args.register:
            register(out,reference='S',dense_frames={'102':(121,)}.get(case,()))
            continue
        kind = '人像' if case.startswith('0') else '物体'
        scene, = (args.source/f'前馈式测试{kind}用例数据').glob(CASES[case]+'-*')
        if not args.audit_only:
            if (out/'S').exists():
                raise ValueError('Refusing to overwrite inputs of an existing run')
            prepare_scene(scene,out,case)
        rows = list(audit(scene,case,out))
        with (out/'calibration.csv').open('w',encoding='utf8',newline='') as f:
            w = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
        print(case,[(r['mode'],r['good'],r['medianPx']) for r in rows],flush=True)


if __name__=='__main__':
    main()
