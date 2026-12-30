"""Validate a Studio replay archive and print a shareable CSV without images or device paths."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


def read(p):
    return json.loads(p.read_bytes())


def validate(folder, frames):
    a = read(folder/'record.json')
    t = read(folder/'training.json')
    s = read(folder/'scores.json')
    assert read(folder/'front.json')['igsFrames'] == frames
    assert a['sh'] == t['shDegree'] == 3 and t['pairViews']
    assert a['cameras'] == 40-len(s['hold']) and a['points'] == 598
    assert a['splats'] == s['points'] == t['numSplats']
    assert t['vkTrainComplete'] and not t['vkTrainFallback'] and not t['vkTrainOverflow']
    assert t['steps'] == t['vkSteps'] == a['steps']
    assert (t['quarterSteps'], t['lowSteps']) == ((500, 800) if a['mode'] else (240, 384))
    assert s['sha256'] == hashlib.sha256((folder/'scene.ply').read_bytes()).hexdigest()
    if a['mode'] == 1:
        assert t['steps'] == 1000
    elif folder.name.startswith('APP'):
        assert '_LIMIT_BUDGET' in a['recipe']
    else:
        assert '_BUDGET88' in a['recipe']
    if '_IM01' in a['recipe']:
        report = read(folder/'im_quality.json')
        assert (report['rows'], report['cols']) == (12, 16)
        assert len(report['views']) == t['imScored'] == a['cameras']
        for i, v in enumerate(report['views']):
            assert v['view'] == i and 0 < v['step'] <= t['steps']
            grid = v['mseGrid']
            assert len(grid) == 192 and min(grid) >= 0
            assert abs(-10*math.log10(sum(grid)/192)-v['psnr']) < .001
            assert -1 <= v['ssim'] <= 1
    if '_IM02' in a['recipe']:
        assert t['imPacked'] and t['imTargetUploads'] == 3
        assert t['imTargetBytes'] == 16*a['cameras']*(84**2+168**2+336**2)
    if '_IM03' in a['recipe']:
        assert t['imDepthViews'] == a['cameras'] and t['imAttenuated'] > 0
    if '_IM04' in a['recipe']:
        assert t['imAxesClamped'] > 0
    suffix = a['recipe'].partition('_LIMIT_BUDGET')[2].split('_')[0]
    return dict(run=folder.name, views=a['cameras'], budget100ms=suffix, steps=t['steps'], firstMs=a['firstFrameMs'],
                fullSteps=t['steps']-t['lowSteps'], trainMs=a['trainMs'],
                initMs=t['vkTrainInitMs'], uploadMs=t['vkTrainSegUploadMs'],
                gpuMs=t['vkTrainSegGpuMs'], points=s['points'],
                **{k:t.get(k) for k in ('imTargetUploads','imTargetBytes','imScored','imGuardPasses',
                                        'imAttenuated','imAxisPixels','imAxesClamped')},
                **{k:round(s[k], 5) if k in s else '' for k in ('trainPsnr','trainSsim','trainErrorPct',
                                                                'heldPsnr','heldSsim','heldErrorPct')})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('runs', nargs='+')
    args = p.parse_args()
    if not __debug__:
        sys.exit('Validation needs Python assertions')
    baseline = args.root/args.runs[0]
    frames = read(baseline/'front.json')['igsFrames']
    source = read(baseline/'record.json')['source']
    assert len(frames) == len(set(frames)) == 40
    rows = []
    for name in args.runs:
        folder = args.root/name
        assert read(folder/'record.json')['source'] == source
        rows.append(validate(folder, frames))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


if __name__ == '__main__':
    main()
