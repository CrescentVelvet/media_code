"""Check shared far pixels, depth-layer decisions and quick replay results."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

from collect_geometry import LIVE, read_geometry, save_geometry
from collect_retention import TRIALS as PREVIOUS
from collect_stream import read
from plan_trials import CASES, OPTIONS

BASE = PREVIOUS['Q'].removesuffix(LIVE)
MODES = {k:i for i,k in enumerate('ABCDEFGHIJKLMNO')}
TRIALS = {k: BASE + (f'_LAYER{mode:02d}' if mode else '') for k,mode in MODES.items()}
TRIALS['R'] = TRIALS['L']
TRIALS['S'] = TRIALS['R'] + '_PBANK'
EXTRA = {'T':'_FARB04', 'U':'_FARB08', 'V':'_FARB16', 'W':'_EDGE12', 'X':'_EDGE30'}
TRIALS.update({k: TRIALS['S'] + v for k,v in EXTRA.items()})
MODES.update({k:11 for k in ('R','S',*EXTRA)})
REVIEW = {'Y':(15,''), 'Z':(16,''), 'AA':(17,''), 'AB':(15,'_FARB08'), 'AC':(16,'_FARB08'),
          'AF':(17,'_FARB08'), 'AG':(16,'_FARB08_EDGE12')}
for tag,(mode,extras) in REVIEW.items():
    MODES[tag] = mode
    TRIALS[tag] = BASE + f'_LAYER{mode:02d}_PBANK' + extras
TRIALS['AD'] = BASE
TRIALS['AE'] = BASE.replace('_RETAIN', '_RETAIN_LAYERS')
TRIALS['P'] = TRIALS['AD'] + LIVE
TRIALS['Q'] = TRIALS['AE'] + LIVE
MODES.update(AD=0, AE=17, P=0, Q=17)


def spec(tag, case):
    if case not in CASES:
        raise ValueError(case)
    return 'Q240' + OPTIONS + TRIALS[tag] + '_DUMP_INPUT_CASE' + case


def collect(root):
    runs, views, motion, levels = read_geometry(root, TRIALS, spec, defects=True)
    by_case = {}
    for row in runs + levels:
        folder = root / row['case'] / row['run']
        step = row.get('extra', 0)
        far = read((folder / f'step{step}' if step else folder)/'far.json')
        ply, anchor, mask = far['key'].split(':')
        assert ply == row['sha256']
        assert by_case.setdefault(row['case'], (anchor,mask)) == (anchor,mask)
        row.update(anchor=anchor, farMask=mask)
        items = [v for v in views if v['case'] == row['case'] and v['run'] == row['run'] and v['extra'] == step]
        assert len(items) == 5
        for v,f in zip(items, far['frames'], strict=True):
            assert f['farPixels'] > 1000 and f['farPSNR'] > 0
            assert abs(f['farClear']+f['farLow']+f['farMixed']-100) < 1.e-6
            v.update({k:round(x,6) for k,x in f.items()})
        for key in ('farClear','farLow','farMixed','farPSNR','farError'):
            row[key] = round(mean(v[key] for v in items), 6)
        if step:
            continue
        updates = read(folder/'training.json')['stream']
        assert [(u['from'], u['to']) for u in updates] == [(16,32), (32,36), (36,40)]
        assert updates[0]['at'] == 80
        assert updates[1]['at'] <= 150 and updates[2]['at'] <= 172
        assert [u['injected'] for u in updates] == [15501,4888,4400]
        mode = MODES[row['run']]
        for u in updates:
            assert u['retainMs'] > 0 and 0 < u['seen'] <= u['corrected']
            assert 0 < u['match2'] <= u['corrected']
            assert u['layerMode'] == mode
            split = mode not in (0,12)
            assert (u['frontObs'] > 0) == split and (u['backObs'] > 0) == split
            assert (u['hiddenObs'] > 0) == (split and mode>=2)
            assert u['frontObs']+u['backObs']+u['hiddenObs'] <= 6*u['corrected']
        parallel = int('_PBANK' in TRIALS[row['run']])
        assert all(u.get('pbank',0) == parallel for u in updates)
        row.update(pbank=parallel, rebaseMs=sum(u['ms'] for u in updates), lastRebaseMs=updates[-1]['ms'])
        row.update(layerMode=mode, retainMs=sum(u['retainMs'] for u in updates),
                   finalRetainMs=updates[-1]['retainMs'])
        for key in ('match2','seen','frontObs','backObs','hiddenObs'):
            row[key] = ' '.join(str(u[key]) for u in updates)
    save_geometry(root, runs, views, motion, levels)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    collect(parser.parse_args().root)
