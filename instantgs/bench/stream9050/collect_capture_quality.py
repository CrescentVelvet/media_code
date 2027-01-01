"""Audit on-device balanced quality variants, held-out detail and idle refinement."""
import argparse
import hashlib
from pathlib import Path
from statistics import mean

from collect_geometry import read_geometry, save_geometry
from collect_hd600 import check_schedule
from collect_hd_locked import NEW, TRIALS as LOCKED, CUTS
from collect_stream import read
from plan_trials import CASES, OPTIONS

IDLE = '_VIEWMORE_IDLE240_MOTION'
HD = '_BIG16_HD432'
BASE = LOCKED['B16']
TRIALS = {k: BASE + flags for k, flags in {
    'A':'', 'B':'_BIG16', 'C':'_HD432', 'D':HD, 'E':'_HD480', 'F':'_BIG16_HD480',
    'R':'_MOTION_VIEWMORE', 'S':IDLE, 'T':HD+IDLE}.items()}
TRIALS.update(U=NEW+IDLE, V=NEW+HD+IDLE)


def spec(tag, case):
    curve = '_CV47' if '_FIX02' in TRIALS[tag] else '_CV26'
    return 'Q600' + OPTIONS.replace('_CV22', curve) + TRIALS[tag] + '_DUMP_INPUT_CASE' + case


def collect(root, tags, only336=False, *, trials=TRIALS, recipe=spec, defects=False):
    groups = {k:trials[k] for k in tags}
    data = read_geometry(root, groups, recipe, steps=600, defects=defects)
    runs, views, motion, levels = data
    assert len(runs) == len(groups)*len(CASES)
    assert len(levels) == 3*len(CASES)*sum('_VIEWMORE' in v for v in groups.values())
    assert len(views) == 5*(len(runs)+len(levels))
    assert len(motion) == 2*len(CASES)*sum('_MOTION' in v for v in groups.values())
    fixed = set()
    for case in CASES:
        ref = read(root/case/'A'/'training.json')
        original = ref['visitPairs'][:2*ref['beforeFinal']]+ref['forecast']
        assert len({r['rgbSha256'] for r in runs if r['case']==case}) == 1
        for row in (r for r in runs if r['case']==case):
            k = row['run']
            flags = groups[k]
            train = read(root/case/k/'training.json')
            planned = 480 if '_HD480' in flags else 432 if '_HD432' in flags else 336
            assert train['highSide'] == planned
            assert train['vkCurve'] == (47 if '_FIX02' in flags else 26)
            assert ('growthCurve' in train) == ('_PACED' in flags)
            assert train['vkGrowth'][-4]['after'] == train['liveLimit']
            assert train['vkGrowth'][-4]['step'] == 444
            assert train['imTargetBytes'] > 40 * 16 * planned**2
            check_schedule(train, original, flags)
            pairs = bytes(train['visitPairs'])
            if '_FIX02' in flags:
                fixed.add(pairs)
                assert tuple(a['at'] for a in train['stream']) == CUTS[2]
                assert len(fixed) == 1 and len(pairs) == 1200
            row.update(side=planned, capacity=train['liveLimit'], initMs=train['vkTrainInitMs'],
                       highMs=train['vkPhases'][-1]['gpuMs'], curve=train.get('growthCurve',47),
                       visitHash=hashlib.sha256(pairs).hexdigest())
    if not only336:
        for row in runs+levels:
            folder = root/row['case']/row['run']
            step = row.get('extra',0)
            if step:
                folder = folder/f'step{step}'
            detail = read(folder/'detail480.json')
            assert detail['sha256'] == row['sha256']
            items = [v for v in views if (v['case'],v['run'],v['extra'])==(row['case'],row['run'],step)]
            for v, m in zip(items,detail['frames'],strict=True):
                assert m['frame'] == v['frame']
                for field in ('full','face','background'):
                    assert 0 < m[field] < 100
                    v[field+'480'] = m[field]
            for field in ('full480','face480','background480'):
                row[field] = round(mean(x[field] for x in items),6)
    save_geometry(root, *data)
    print(f'{len(runs)} first frames, {len(levels)} updates, {len(views)} holdouts, {len(motion)} drags')
    return data


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--tags',default=''.join(TRIALS))
    parser.add_argument('--only336',action='store_true')
    args = parser.parse_args()
    collect(args.root,args.tags,args.only336)
