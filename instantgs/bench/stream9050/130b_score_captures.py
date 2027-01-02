"""Score real device exports and their same-state control with 5 independent views per clip."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

from collect_stream import read, save
from score_geometry import HERE, depth_maps, studio

sys.path.insert(0,str(HERE.parent/'raster9050'))
from score_detail import area

REGIONS = HERE/'generalization/regions.json'
EXPORTS = ('scene','refine80','refine160','raw','refine240')


def masks(boxes, side):
    focus = np.zeros((5,side,side),bool)
    bg = np.zeros_like(focus)
    for j,rects in enumerate(boxes):
        for i,(l,t,r,b) in enumerate(np.rint(np.array(rects)*side/336).astype(int)):
            assert 0<=l<r<=side and 0<=t<b<=side
            (bg if i else focus)[j,t:b,l:r] = True
        assert focus[j].any() and bg[j].mean()>.12 and not (focus[j]&bg[j]).any()
    return focus,bg


def db(mse):
    return round(-10*np.log10(max(1.e-12,float(mse.mean()))),6)


def render(g,cams,k,side):
    sh = torch.cat([g[:,6:9,None],g[:,9:54].reshape(-1,3,15)],2).transpose(1,2).contiguous()
    out,_,_ = studio.rasterization(
        g[:,:3].contiguous(),g[:,58:].contiguous(),g[:,55:58].exp(),g[:,54].sigmoid(),
        sh,studio.tensor(np.linalg.inv(cams)),studio.tensor(k),side,side,
        sh_degree=3,rasterize_mode='antialiased',eps2d=.1,packed=False)
    assert torch.isfinite(out).all()
    return out.clamp(0,1).cpu().numpy()


@torch.no_grad()
def score(root,case):
    folder = root/case
    run = folder/'S'
    assert (run/'ok').is_file()
    boxes = read(REGIONS)[case]
    split = read(folder/'split.json')
    frames = [r['index'] for r in split['hold']]
    assert len(set(frames+[r['index'] for r in split['train']]))==45
    assert [r['frame'] for r in read(folder/'registration.json')]==frames
    pose,k,_ = studio.read_input(run/'input.bin')
    actual = read(run/'cameras.json')['cameras']
    assert len(actual)==len(pose)==40
    for p,h,c in zip(pose,k,actual,strict=True):
        np.testing.assert_allclose(p.ravel(),c['c2w'],atol=1.e-5)
        np.testing.assert_allclose(h.ravel(),c['K'],atol=.001)
    with np.load(folder/'extra.npz') as data:
        cams,K,rgb = data['c2w'],data['K'],data['rgb']
    fine = []
    for i,f in enumerate(frames):
        image = np.fromfile(folder/'registration_raw'/f'raw_{f:04d}.rgb',np.uint8,offset=16).reshape(1008,1008,3)
        np.testing.assert_array_equal(rgb[i], (image.reshape(336,3,336,3,3).sum((1,3))+4)//9)
        fine.append(area(image,480))
    results, geometry = [], {}
    for name in EXPORTS:
        path = run/(name+'.ply')
        binary = path.read_bytes()
        stamp = hashlib.sha256(binary).hexdigest()
        g = studio.tensor(np.frombuffer(binary.split(b'end_header\n',1)[1],'<f4').reshape(-1,62))
        assert torch.isfinite(g).all()
        rows = [dict(case=case,export=name,frame=f,points=len(g),sha256=stamp) for f in frames]
        for side,gt in [(336,rgb),(480,np.stack(fine))]:
            h = K.copy()
            h[:,:2]*=side/336
            pred = render(g,cams,h,side)
            err = np.mean((pred-gt/255.)**2,axis=-1)
            focus,bg = masks(boxes,side)
            for i,r in enumerate(rows):
                for key,x in [('full',err[i]),('subject',err[i][focus[i]]),('background',err[i][bg[i]])]:
                    r[key+str(side)] = db(x)
            if side==336:
                _,alpha,cv = depth_maps(path,(cams,K))
                geometry[name] = (alpha.cpu().numpy(),cv.cpu().numpy(),err)
        results.extend(rows)
    _,bg = masks(boxes,336)
    # Paired depth evidence always has the same denominator for both exports.
    common = bg & (geometry['raw'][0]>=.90) & (geometry['refine240'][0]>=.90)
    for i,r in enumerate(results):
        j = i%5
        a,cv,mse = (x[j] for x in geometry[r['export']])
        mixed = cv>.20
        ref = common[j]
        assert ref.sum()>100 and np.isfinite(cv[ref]).all()
        paired = r['export'] in ('raw','refine240')
        r.update(lowAlpha=round(100*(a[bg[j]]<.90).mean(),6),
                 commonPixels=ref.sum() if paired else '',
                 mixed=round(100*mixed[ref].mean(),6) if paired else '',
                 mixedWrong=round(100*(mixed & (mse>.08**2))[ref].mean(),6) if paired else '')
    save(folder/'new_views.csv',results)
    for name in EXPORTS:
        print(case,name,*(round(np.mean([r[key] for r in results if r['export']==name]),4)
                          for key in ('full336','subject336','background336','lowAlpha')), flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--cases',nargs='+',choices=read(REGIONS),default=list(read(REGIONS)))
    parser.add_argument('--cached-gsplat',action='store_true')
    args = parser.parse_args()
    if args.cached_gsplat:
        import gsplat_cuda
        sys.modules['gsplat.csrc'] = gsplat_cuda
    for key in args.cases:
        score(args.root,key)
