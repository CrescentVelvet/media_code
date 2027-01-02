"""Score matched exports from one phone training state at first display or +240."""
import argparse
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np
import torch

from collect_stream import read, save
from score_geometry import HERE, analyze, audit, background, depth_maps, studio


@torch.no_grad()
def score(root, tag, cases, *, opacity=False, hold=False, surface=False, sheet=False):
    rows = []
    for case in cases:
        folder = root/case
        base = folder/tag
        assert (base/'ok').is_file()
        recipe = read(base/'record.json')['recipe']
        if surface:
            assert '_FIX' in recipe and '_SOFTFRONT' in recipe
        elif hold:
            assert tag in ('M','Y') and '_FIX' in recipe and '_COMPARE' in recipe
        else:
            assert '_FIX02' in recipe
        faces = read(HERE.parent/'face9050/face_boxes.json')[case]
        mask = background(read(HERE/'background_boxes.json')[case], faces)
        c2w, k, rgb = studio.read_input(folder/'input.bin')
        with np.load(folder/'extra.npz') as e:
            source = (np.concatenate([c2w, e['c2w']]), np.concatenate([k, e['K']]),
                      torch.cat([rgb, studio.tensor(e['rgb']) / 255.]))
        reg = read(folder/'registration.json')
        assert [x['frame'] for x in reg] == [x['index'] for x in read(folder/'split.json')['hold']]
        common = mask.copy()
        models = {}
        variants = ('raw','scene','plain','refine240') if opacity else ('raw','wide','local','refine240')
        if surface:
            variants = ('raw','wide','scene') if sheet else ('raw','scene')
        if tag=='T':
            assert '_PAIRAX' in recipe and not hold
            variants = ('raw','wide','refine240')
        for variant in variants:
            ply = base/(variant+'.ply')
            dest = base/'controls'/variant
            dest.mkdir(parents=True,exist_ok=True)
            with tempfile.TemporaryDirectory() as tmp:
                # The renderer expects scene.ply next to the training cameras.
                shutil.copyfile(ply,Path(tmp)/'scene.ply')
                shutil.copyfile(base/'cameras.json',Path(tmp)/'cameras.json')
                analyze(Path(tmp),source,dest,faces,reg)
            meta = read(dest/'scores.json')
            facescores = read(dest/'regions.json')
            geo = audit(ply,source,mask,dest)
            _, alpha, cv = depth_maps(ply,source)
            common &= alpha.cpu().numpy() >= .9
            mse = np.stack([np.load(dest/f'mse_{i+40}.npy') for i in range(5)])
            models[variant] = meta,facescores,geo,cv.cpu().numpy(),mse
        if tag=='T':
            assert all(m[0]['points']>0 for m in models.values())
        elif surface:
            assert len({models[k][0]['points'] for k in variants})==1
        elif hold:
            # Different positions can also change the existing depth vote.
            assert all(value[0]['points'] > 0 for value in models.values())
        elif opacity:
            for a,b in (('raw','scene'),('plain','refine240')):
                assert models[a][0]['points']==models[b][0]['points']
        else:
            assert len({models[k][0]['points'] for k in ('raw','wide','local')}) == 1
            assert models['local'][0]['points']-models['refine240'][0]['points'] == read(base/'refine.json')[1][-1][-2]
        for variant,(meta,roi,geo,cv,mse) in models.items():
            for j,box in enumerate(common):
                mixed = cv[j][box] > .2
                assert box.any()
                rows.append(dict(case=case,run=tag,variant=variant,frame=roi[j]['frame'],
                                 points=meta['points'],sha256=meta['sha256'],
                                 full=roi[j]['full'],face=roi[j]['face'],**geo[j],common=int(box.sum()),
                                 mixed=100*mixed.mean(),mixedWrong=100*(mixed & (mse[j][box]>.08**2)).mean()))
            print(case,variant,meta['points'],*(round(np.mean([r[key] for r in rows[-5:]]),4)
                  for key in ('full','face','background','lowAlpha','spread','mixed','mixedWrong','nearError')),
                  round(roi[1]['face'],4),flush=True)
    suffix = '' if len(cases)==3 else '_'+'_'.join(cases)
    save(root/f'paired_{tag}{suffix}.csv',rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--tag',choices=['C','D','L','M','Y','Z','W','X','G','H','J','T'],default='D')
    parser.add_argument('--sheet',action='store_true',help='Compare baseline, expansion and brightness-gated expansion')
    parser.add_argument('--hold',action='store_true',help='Score matched convergence controls')
    parser.add_argument('--cases',nargs='+',choices=['004','034','037'],default=['004','034','037'])
    parser.add_argument('--cached-gsplat',action='store_true')
    args = parser.parse_args()
    if len(set(args.cases))!=len(args.cases):
        parser.error('Duplicate cases')
    if args.cached_gsplat:
        import gsplat_cuda
        sys.modules['gsplat.csrc'] = gsplat_cuda
    if args.sheet and args.tag not in ('W','X','Y','Z'):
        parser.error('Expected sheet test W, X, Y or Z')
    if args.tag in ('M','Y') and not (args.hold or args.sheet):
        parser.error('M and Y require --hold')
    score(args.root,args.tag,args.cases,opacity=args.tag=='L' and not args.hold,
          hold=args.hold,surface=args.sheet or args.tag in ('W','X','G','H','J','T'),sheet=args.sheet)
