"""Audit balanced prefix arrival, split timing, replacement and matched opacity exports."""
import argparse
import csv
import hashlib
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

import collect_idle as idle
from collect_local import TRIALS as PREVIOUS
from collect_geometry import read_geometry, save_geometry
from collect_hd600 import check_schedule
from collect_stream import read, save
from collect_visits import GROWTH_STEPS
from plan_trials import CASES, OPTIONS

B = idle.E.split('_FIX02')[0] + '_FIX02_GATE09_TRCUT02_FACETRACE'
C = B.replace('_FIX02', '_FIX03')
D = B + '_SPLITGAP'
F = B + '_LATESPLIT'
P = PREVIOUS['Q']
Q = P.replace('_VIEWMORE', '_LATESPLIT_OPAQUE18_VIEWMORE')
TRIALS = dict(A=B.replace('_FIX02', '_FIX01'), B=B, C=C, D=D, E=B+'_TESTCV47', F=F,
              G=B+'_KEEPVIEW', H=D+'_KEEPVIEW', I=C+'_SPLITGAP', K=F+'_KEEPVIEW',
              L=F+'_OPAQUE18_VIEWMORE'+P.split('_VIEWMORE')[1].replace('_SIGHT', ''),
              M=C+'_LATESPLIT', N=F, O=B, P=P, Q=Q, R=Q.replace('_OPAQUE18', '').replace('_SIGHT', ''),
              S=B, T=F, U=F, V=B, W=B, X=F)


def recipe(tag, case):
    return 'Q600'+OPTIONS.replace('_CV22', '_CV26')+TRIALS[tag]+'_DUMP_INPUT_CASE'+case


def schedule(flags, at):
    steps = list(GROWTH_STEPS)
    # The replay captures the original all-window candidate. The final
    # Studio policy keeps only the 324 -> 332 shift (see 124_check_arrival).
    # 444 + 8 is beyond the end of densification. The final pose is never held.
    if '_LATESPLIT' in flags:
        for i in (324, 348, 372, 396, 420):
            if 0 < i-at <= 8:
                steps[steps.index(i)] = i+8
                return steps, i
    return steps, 0


def add_detail(folder, items, sha):
    detail = read(folder/'detail480.json')
    assert detail['sha256'] == sha and len(items) == 5
    for v, m in zip(items, detail['frames'], strict=True):
        assert m['frame'] == int(v['frame'])
        for field in ('full', 'face', 'background'):
            assert 0 < m[field] < 100
            v[field+'480'] = m[field]


def paired(root):
    with (root/'paired_L.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 60
    for case in CASES:
        folder = root/case/'L'
        for a,b in [('raw','scene'), ('plain','refine240')]:
            data = []
            for name in (a,b):
                path = folder/'controls'/name
                src = (folder/(name+'.ply')).read_bytes()
                sha = hashlib.sha256(src).hexdigest()
                subset = [r for r in rows if r['case']==case and r['variant']==name]
                assert sha == read(path/'scores.json')['sha256']
                assert all(r['run']=='L' and r['sha256']==sha for r in subset)
                add_detail(path, subset, sha)
                data.append(np.frombuffer(src.split(b'end_header\n',1)[1], '<f4').reshape(-1,62))
            old,new = data
            # Only DC and opacity may change. Geometry, SH1-3 and row order must match.
            for lo,hi in [(0,6),(9,54),(55,62)]:
                np.testing.assert_array_equal(old[:,lo:hi], new[:,lo:hi])
            assert np.all(new[:,54] >= old[:,54])
            changed = int((new[:,54] > old[:,54]).sum())
            assert changed > 0
            if a=='raw':
                assert changed == read(folder/'training.json')['primaryFilled']
            for row in rows:
                if row['case']==case and row['variant'] in (a,b):
                    row['changed'] = changed
    save(root/'paired.csv', rows)


def stability(root, runs, views, handoffs, density):
    # Reuse the two schedules that exposed the regression in §50.
    with (Path(__file__).with_name('local_depth')/'runs.csv').open(encoding='utf-8') as f:
        reference = {r['run']:r['visitHash'] for r in csv.DictReader(f) if r['case']=='037'}
    assert next(r['visitHash'] for r in runs if r['case']=='037' and r['run']=='A')==reference['P']
    rows = []
    for group in ('BOSVW', 'FNTUX'):
        def select(table):
            return [r for r in table if r['case']=='037' and r['run'] in group]

        subset = select(runs)
        assert len(subset)==5 and all(r['stepsAtUpdates']=='224 323 404' for r in subset)
        assert all(r['visitHash']==reference['Q'] for r in subset)
        samples = [v for v in select(views) if v['frame']==88 and v['extra']==0]
        switch = [r for r in select(handoffs) if r['to']==32]
        events = select(density)
        split = [r for r in events if r['step'] in (324,332)]
        assert len(samples)==len(switch)==len(split)==5
        row = dict(group=group, repeats=5, step=split[0]['step'])
        for key in ('face','face480'):
            scores = [v[key] for v in samples]
            for label, fn in [('Mean',mean),('SD',pstdev),('Min',min),('Max',max)]:
                row['target'+key.capitalize()+label] = round(fn(scores),6)
        for key in ('full','face','background','firstMs','full480','face480','background480'):
            row[key] = round(mean(r[key] for r in subset),6)
        for key in ('facePrior','faceEvict','faceNew','retained'):
            row[key] = mean(h[key] for h in switch)
        for key in ('removed','added','prior','cut','divided'):
            row['split'+key.capitalize()] = mean(d[key] for d in split)
        for key in ('cut','recycled','divided'):
            row['roi'+key.capitalize()] = sum(d[key] for d in events)/len(subset)
        rows.append(row)
    save(root/'stability.csv', rows)


def collect(root):
    runs, views, motion, levels = read_geometry(root, TRIALS, recipe, defects=True, partial=True, steps=600)
    expected = {(c,k) for c in CASES for k in 'ABDFGLPQR'}
    expected.update(('037', k) for k in 'CEHIMNOSTUVWX')
    expected.add(('034', 'K'))
    assert {(r['case'],r['run']) for r in runs} == expected
    assert (len(runs),len(views),len(motion),len(levels)) == (41,385,24,36)
    handoffs, density, actions = [], [], []
    sequences, orders = {}, set()
    for c in CASES:
        ref = read(root/c/'A'/'training.json')
        original = ref['visitPairs'][:2*ref['beforeFinal']]+ref['forecast']
        assert len({r['rgbSha256'] for r in runs if r['case']==c}) == 1
        for row in (r for r in runs if r['case']==c):
            k = row['run']
            flags = TRIALS[k]
            key = dict(case=c, run=k)
            folder = root/c/k
            t = read(folder/'training.json')
            assert t['highSide']==336 and t['vkCurve']==26
            assert ('growthCurve' in t) == ('_PACED' in flags)
            assert t['vkGrowth'][-4]['after'] == t['liveLimit']
            assert t['imTargetBytes'] > 40 * 16 * 336**2
            at = tuple(o['at'] for o in t['stream'])
            steps, moved = schedule(flags, at[1])
            check_schedule(t, original, flags, growth_steps=steps)
            pairs = bytes(t['visitPairs'])
            if '_FIX' in flags:
                first = 220 if '_FIX01' in flags or '_FIX03' in flags else 224
                second = 325 if '_FIX01' in flags else 324 if '_SPLITGAP' in flags else 323
                assert at==(first,second,404) and sequences.setdefault(at,pairs)==pairs
                for event in t['stream']:
                    h = {f:event[f] for f in ('from','to','at','corrected','injected','facePrior','faceEvict','faceNew')}
                    assert 0<=h['faceEvict']<=h['facePrior'] and 0<=h['faceNew']<=h['injected']
                    handoffs.append(dict(**key, **h, retained=h['facePrior']-h['faceEvict']))
                for g,face in zip(t['vkGrowth'], t['faceHistory'], strict=True):
                    sn,n,prior,cut,recycled,divided = face
                    assert sn==g['step'] and g['after']<=g['limit']
                    density.append(dict(**key, step=sn, cameras=n, before=g['before'], after=g['after'],
                                        limit=g['limit'], removed=g['pruned'], replaced=g['replaced'], added=g['added'],
                                        prior=prior, cut=cut, recycled=recycled, divided=divided))
            if '_VIEWMORE' in flags:
                orders.add(idle.check_trace(folder, flags, key, actions))
            assert t.get('primaryViews',0) == (8 if '_OPAQUE18' in flags else 0)
            row.update(shifted=moved, capacity=t['liveLimit'], initMs=t['vkTrainInitMs'],
                       highMs=t['vkPhases'][-1]['gpuMs'], curve=t.get('growthCurve',47 if k=='E' else 60),
                       visitHash=hashlib.sha256(pairs).hexdigest(), filled=t.get('primaryFilled',0),
                       exportMs=t.get('primaryMs',''))
    assert len(sequences)==5 and len(orders)==1
    assert (len(handoffs),len(density),len(actions))==(96,832,144)
    for row in runs+levels:
        case,run,step = row['case'],row['run'],row.get('extra',0)
        folder = root/case/run
        items = [v for v in views if (v['case'],v['run'],v['extra'])==(case,run,step)]
        add_detail(folder/f'step{step}' if step else folder,items,row['sha256'])
        for field in ('full480','face480','background480'):
            row[field] = round(mean(x[field] for x in items),6)
    stability(root, runs, views, handoffs, density)
    paired(root)
    save_geometry(root, runs, views, motion, levels)
    for name,rows in [('handoffs',handoffs),('density',density),('actions',actions)]:
        save(root/(name+'.csv'), rows)
    print(f'{len(runs)} first frames, {len(levels)} updates, {len(views)} holdouts, {len(motion)} drags')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    collect(parser.parse_args().root)
