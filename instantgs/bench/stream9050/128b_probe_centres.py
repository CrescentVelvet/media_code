"""Probe matched centres at +80 and +240. Diagnostics only, never fed to training."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch

from collect_stream import read, save
from score_geometry import HERE, studio


def export(base, step):
    data = (base/f'refine{step}.ply').read_bytes()
    folder = base/f'step{step}'
    assert hashlib.sha256(data).hexdigest() == read(folder/'scores.json')['sha256']
    cloud = np.frombuffer(data.split(b'end_header\n',1)[1],'<f4').reshape(-1,62)
    return cloud, read(folder/'regions.json')


def unique_centres(g):
    # Discard exact duplicates at either end. No approximate spatial matching.
    keys = np.ascontiguousarray(g[:,:3]).view('V12').ravel()
    xyz, first, n = np.unique(keys, return_index=True, return_counts=True)
    return xyz[n==1], first[n==1]


@torch.no_grad()
def probe(root):
    folder = root/'037'
    bounds = read(HERE.parent/'face9050/face_boxes.json')['037']
    t = studio.tensor
    with np.load(folder/'extra.npz') as e:
        w2c, K = t(np.linalg.inv(e['c2w'])), t(e['K'])
        gt = t(e['rgb']) / 255.
    def render(cloud):
        g = t(cloud)
        sh = torch.cat([g[:,6:9,None],g[:,9:54].reshape(-1,3,15)],2).transpose(1,2).contiguous()
        frames = []
        for i in range(0,len(gt),4):
            out = studio.rasterization(
                g[:,:3].contiguous(),g[:,58:].contiguous(),g[:,55:58].exp(),g[:,54].sigmoid(),
                sh,w2c[i:i+4],K[i:i+4],336,336,
                sh_degree=3,rasterize_mode='antialiased',eps2d=.1,packed=False)[0]
            frames.append(out.clamp(0,1))
        mse = (torch.cat(frames).double()-gt).square().mean(-1).cpu().numpy()
        assert np.isfinite(mse).all()
        return np.array([-10*np.log10(x[top:b,left:r].mean()) for x,(left,top,r,b)
                         in zip(mse,bounds,strict=True)])
    rows = []
    for group in ('AFH','BDI','CEG'):
        for tag in group:
            a, early = export(folder/tag,80)
            b, late = export(folder/tag,240)
            x, ix = unique_centres(a)
            y, iy = unique_centres(b)
            _, u, v = np.intersect1d(x,y,assume_unique=True,return_indices=True)
            ia, ib = ix[u], iy[v]
            assert len(ia)>0 and np.array_equal(a[ia,:3],b[ib,:3])
            # Compare to the real mobile exports before evaluating any hybrids.
            assert [r['frame'] for r in early] == [r['frame'] for r in late]
            for cloud, ref in [(a,early),(b,late)]:
                np.testing.assert_allclose(render(cloud),[r['face'] for r in ref],rtol=0,atol=.0001)
            for name,fields in [('dc',slice(6,9)),('direction',slice(9,54)),('opacity',slice(54,55)),
                                ('shape',slice(55,62)),('all',slice(6,62)),
                                ('rotation',slice(58,62)),('scale',slice(55,58)),
                                ('half',slice(55,58)),('grow',slice(55,58)),('shrink',slice(55,58)),
                                ('floor',slice(55,58)),('mass',slice(55,58)),('light',slice(55,58))]:
                test = b.copy()
                test[ib,fields] = a[ia,fields]
                if name=='half':
                    test[ib,fields] = (test[ib,fields]+b[ib,fields])*.5
                elif name=='grow':  # cancel growth only
                    test[ib,fields] = np.minimum(test[ib,fields],b[ib,fields])
                elif name=='shrink':
                    test[ib,fields] = np.maximum(test[ib,fields],b[ib,fields])
                elif name in ('floor','mass','light'):
                    delta = np.maximum(0,(test[ib,fields]-b[ib,fields])*.5)
                    test[ib,fields] = b[ib,fields]+delta
                    scale = np.exp(-2./3*delta.sum(axis=1))
                    if name=='mass':
                        alpha = scale/(1+np.exp(-b[ib,54]))
                        test[ib,54] = np.log(alpha/(1-alpha))
                    elif name=='light':
                        test[ib,6:9] = (b[ib,6:9]+1.772454)*scale[:,None]-1.772454
                for r,old,value in zip(late,early,render(test),strict=True):
                    rows.append(dict(case='037',group=group,run=tag,frame=r['frame'],reset=name,
                                     matched=len(ia),total=len(b),face80=old['face'],face240=r['face'],
                                     hybrid=round(value,6),delta=round(value-r['face'],6)))
    assert len(rows)==585
    save(root/'components.csv',rows)
    print(len(rows),'matched-centre probes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--cached-gsplat',action='store_true')
    args = parser.parse_args()
    if args.cached_gsplat:
        import sys
        import gsplat_cuda
        sys.modules['gsplat.csrc'] = gsplat_cuda
    probe(args.root)
