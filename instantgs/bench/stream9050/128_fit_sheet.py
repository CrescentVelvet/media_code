"""Fit one DC compensation slope on 40 training views per footprint, no held-out labels."""
from pathlib import Path
import sys
import numpy as np
import torch
import gsplat_cuda
sys.modules['gsplat.csrc'] = gsplat_cuda
from score_geometry import studio

@torch.no_grad()
def tune(root,case,tag):
    folder = root/case/tag
    pose,K,rgb = studio.read_input(root/case/'input.bin')
    t = studio.tensor
    def load(name):
        return t(np.frombuffer((folder/name).read_bytes().split(b'end_header\n',1)[1],'<f4').reshape(-1,62))
    a=load('raw.ply')
    def render(b):
        sh=torch.cat([b[:,6:9,None], b[:,9:54].reshape(-1,3,15)],2).transpose(1,2).contiguous()
        return torch.cat([studio.rasterization(
            b[:,:3].contiguous(),b[:,58:].contiguous(),b[:,55:58].exp(),b[:,54].sigmoid(),
            sh,t(np.linalg.inv(pose[i:i+4])),t(K[i:i+4]),336,336,
            sh_degree=3,rasterize_mode='antialiased',eps2d=.1,packed=False)[0] for i in range(0,40,4)]).clamp(0,1)
    raw=render(a)
    for name in ('wide.ply','scene.ply'):
        b=load(name)
        pred=render(b)
        gain=(b[:,55:58]-a[:,55:58]).amax(1).expm1()
        b[:,6:9]-=(b[:,6:9]+1.772454)*gain[:,None]
        delta=render(b)-pred
        loss=(rgb-pred)
        ratio=(loss*delta).sum()/delta.square().sum().clamp_min(1.e-10)
        values=[float(-10*torch.log10(d.square().mean())) for d in (rgb-raw,loss,loss-ratio*delta)]
        print(case,tag,name,round(float(ratio),4),*(round(z,5) for z in values))

if __name__=='__main__':
    root=Path(sys.argv[1])
    for case,tag in [('034','W'),('034','X'),('037','W'),('004','W')]:
        if (root/case/tag/'ok').is_file():
            tune(root,case,tag)
