"""Calibrate Depth Pro 2 to the Studio pose frame, fuse and export verified seeds."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct
import time

import numpy as np

from infer_depth import training


def project(P, pose, K):
    camera = (P-pose[:3, 3]) @ pose[:3, :3]
    z = camera[:, 2]
    uv = camera[:, :2]/np.maximum(.001, z[:, None])*K.diagonal()[:2]+K[:2, 2]
    good = (z > .01) & (uv.min(1) >= 0) & (uv.max(1) < 336)
    return good, uv[good].astype(int).T, z[good]


def calibrate(clips, starts, poses, K, P):
    # Fit log(metric / network) on visible sparse landmarks. Keep a
    # disjoint 20% by landmark id for scale checks, never for fitting.
    obs, valid, edges, metadata = [], [], [], []
    for j, clip in enumerate(clips):
        for k, depth in enumerate(clip):
            i = starts[j]+k
            mask, (x, y), z = project(P, poses[i], K[i])
            ids = np.flatnonzero(mask)
            group = (ids % 5 == 0).astype(int)
            near = np.full((2,336,336), np.inf)
            np.minimum.at(near, (group,y,x), z)
            good = (z == near[group,y,x]) & (depth[y,x] > 0)
            a = np.log(z[good]/depth[y[good], x[good]])
            if not np.any(group[good]):
                raise ValueError(f'No independent anchors in frame {i}')
            fit = ids[good] % 5 != 0
            train = a[fit]
            if len(train) < 24:
                raise ValueError(f'Insufficient scale support in frame {i}')
            mu = np.median(train)
            for _ in range(6):
                weight = np.maximum(0, 1-((train-mu)/.18)**2)**2
                if weight.sum() < 12:
                    raise ValueError(f'Unstable scale in frame {i}')
                mu = np.average(train, weights=weight)
            inlier = np.abs(train-mu)<.09
            cells = (y[good][fit]//42)*8+x[good][fit]//42
            occupied = len(np.unique(cells[inlier]))
            if inlier.mean()<.25 or occupied<4:
                raise ValueError(f'Insufficient distributed anchors for frame {i}')
            obs.append(mu)
            valid.append(a[~fit])
            metadata.append(dict(view=i, window=j, anchors=len(train), support=int(inlier.sum()),
                                 cells=occupied, independentScale=np.exp(mu)))
            if k:
                edges.append((10*j+k-1,10*j+k,0.,.20))
            if j and i < starts[j-1]+10:
                prev = clips[j-1,i-starts[j-1]]
                w = (prev>0)&(depth>0)
                offset = np.median(np.log(prev[w]/depth[w]))
                edges.append((10*(j-1)+i-starts[j-1],10*j+k,offset,3.))
    # Overlapping windows must agree on each shared frame. Adjacent scales
    # have a weaker smoothness prior, not a single hard scene multiplier.
    M = np.eye(len(obs))
    rhs = np.array(obs)
    for a,b,delta,weight in edges:
        v = np.zeros(len(obs))
        v[a],v[b] = -1,1
        M += weight*np.outer(v,v)
        rhs += weight*delta*v
    scales = np.linalg.solve(M,rhs)
    metric = np.zeros((40,336,336))
    mass = np.zeros_like(metric)
    for r, a, scale, d in zip(metadata,valid,scales,clips.reshape(-1,336,336),strict=True):
        i = r['view']
        w = min(3, 5.5-abs(i-starts[r['window']]-4.5))
        metric[i] += w*np.exp(scale)*d
        mass[i] += w*(d>0)
        r.update(scale=np.exp(scale), checks=len(a),
                 rawZPct=100*np.median(abs(np.exp(-a)-1)),
                 globalZPct=100*np.median(abs(np.exp(np.median(obs)-a)-1)),
                 fusedZPct=100*np.median(abs(np.exp(scale-a)-1)))
    return metric/np.maximum(mass,1), metadata


def cloud(poses, K, rgb, depth, stride):
    # Stratify over pixels and test distinct, displaced cameras in both
    # temporal directions. Reject occlusions and large depth/color residuals.
    colors = rgb.astype('f4')/255
    for i, pose in enumerate(poses):
        y,x = np.mgrid[1+(5*i)%stride:335:stride,1+(3*i)%stride:335:stride].reshape(2,-1)
        z = depth[i,y,x]
        rays = np.column_stack((x+.5,y+.5,np.ones(len(x)))) @ np.linalg.inv(K[i]).T
        P = pose[:3,3] + (z[:,None]*rays) @ pose[:3,:3].T
        ref = colors[i,y,x]
        hits = np.zeros(len(x), int)
        residual = np.zeros(len(x))
        dz = np.zeros(len(x))
        for gap in (1,2,3,5,7):
            for j in (i-gap,i+gap):
                if not 0 <= j < 40:
                    continue
                mask, (u,v), target = project(P,poses[j],K[j])
                ids = np.flatnonzero(mask)
                base = np.linalg.norm(poses[j,:3,3]-pose[:3,3])
                rel = depth[j,v,u]/target-1
                error = np.abs(colors[j,v,u]-ref[ids]).mean(1)
                ok = (base>.012*z[ids]) & (abs(rel)<.075) & (error<.115)
                hits[ids[ok]] += 1
                residual[ids[ok]] += error[ok]+abs(rel[ok])
                dz[ids[ok]] += rel[ok]
        ok = (hits>=2)&(z>.01)
        quality = np.clip(.55+.045*hits-2.7*residual/np.maximum(hits,1),.2,1)
        edge = (abs(colors[i,y,x-1]-colors[i,y,x+1])+abs(colors[i,y-1,x]-colors[i,y+1,x])).sum(1)
        # A small symmetric depth consensus update in the reference ray.
        corrected = z*(1+.35*dz/np.maximum(hits,1))
        points = pose[:3,3]+(corrected[:,None]*rays) @ pose[:3,:3].T
        samples = np.stack((np.full(len(x),i),x,y,quality,np.minimum(edge,1)),axis=1)
        yield np.column_stack((points,samples))[ok].astype('<f4')

def export(p, poses, K, rgb, a, name='dp2'):
    ids = a[:,3:6].astype(int).T
    i,x,y = ids
    assert len(a)>=44000 and np.isfinite(a).all() and len(set(i))==40
    with (p/f'{name}.ply').open('wb') as f:
        f.write(('ply\nformat binary_little_endian 1.0\nelement vertex %d\n'%len(a)+
                 'property float x\nproperty float y\nproperty float z\n'+
                 'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode())
        points = np.empty(len(a), dtype=[('xyz','<f4',3),('rgb','u1',3)])
        points['xyz'],points['rgb'] = a[:,:3],rgb[i,y,x]
        points.tofile(f)
    # A randomized rank within a voxel avoids preferentially keeping the
    # earliest camera, while preserving sharp observations at equal support.
    xyz = a[:,:3]
    pitch = np.median(np.linalg.norm(xyz-poses[i,:3,3],axis=1))/100
    voxel = np.floor(xyz/pitch).astype('i8')
    _,cell = np.unique(voxel,axis=0,return_inverse=True)
    quality = a[:,6]+.35*a[:,7]+np.random.default_rng(9050).random(len(a))*.5
    order = np.lexsort((-quality,cell.ravel()))
    changes = np.r_[True,np.diff(cell.ravel()[order])!=0]
    rank = np.arange(len(a))-np.maximum.accumulate(np.where(changes,np.arange(len(a)),0))
    pick = order[np.argsort(-(quality[order]+.65/(rank+1)),kind='stable')[:44000]]
    # Alternate entries form the 50% mixture. Randomize before subsetting.
    np.random.default_rng(50).shuffle(pick)
    with (p/f'{name}.bin').open('wb') as f:
        f.write(struct.pack('<8sII',b'IGSDP201',40,len(pick)))
        np.hstack((poses.reshape(40,16),K.reshape(40,9))).astype('<f4').tofile(f)
        rgb.reshape(40,-1)[:,::211].copy().tofile(f)
        a[pick].astype('<f4').tofile(f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args = parser.parse_args()
    for case in ('004','034','037'):
        p = args.root/case
        stats = json.loads((p/'depth.json').read_bytes())
        assert stats['inputSHA256']==hashlib.sha256((p/'input.bin').read_bytes()).hexdigest()
        poses,K,rgb,P = training(p)
        start = time.perf_counter()
        z,rows = calibrate(np.load(p/'clips.npy'),stats['windows'],poses,K,P)
        a = np.concatenate(list(cloud(poses,K,rgb,z,4)))
        export(p,poses,K,rgb,a)
        np.save(p/'aligned_z.npy', z.astype('f4'))
        stats.update(fusionSec=time.perf_counter()-start, points=len(a),
                     seedSHA256=hashlib.sha256((p/'dp2.bin').read_bytes()).hexdigest())
        (p/'fusion.json').write_text(json.dumps(stats,indent=2))
        with (p/'scales.csv').open('w',encoding='utf8',newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
        print(case,len(a),stats['fusionSec'], {k:np.median([r[k] for r in rows]).item()
              for k in ('rawZPct','globalZPct','fusedZPct','scale')},flush=True)


if __name__ == '__main__':
    main()
