"""Audit device handoffs, locked pairs, fixed far masks and viewer timing."""
import argparse
import csv
import hashlib
from pathlib import Path
from statistics import mean

from collect_face_schedule import TRIALS as PREVIOUS
from collect_geometry import LIVE, read_geometry, save_geometry
from collect_stream import read, save
from plan_trials import CASES, OPTIONS

BASE = PREVIOUS['T']
PACK = BASE + '_XFER02'
FAST = PACK + '_FASTKEEP'
TRIALS = {k: BASE for k in 'ABC'}
TRIALS.update({k: BASE + '_XFER01' for k in 'DEF'})
TRIALS.update({k: PACK for k in 'GHI'})
TRIALS.update({k: FAST for k in 'JKL'})
for tags, name, values in [('MNO', 'ENDHD', (1, 2, 4)), ('RST', 'FARSHIFT', (1, 3, 6)),
                           ('UVW', 'BACKGAIN', (12, 30, 50))]:
    for k, v in zip(tags, values, strict=True):
        TRIALS[k] = FAST + f'_{name}{v:02d}'
TRIALS.update(X=TRIALS['M'], Y=TRIALS['M'])
ONLY_037 = {'X', 'Y'}
for tag, amount in [('AA', 15), ('AB', 35), ('AC', 60)]:
    TRIALS[tag] = TRIALS['M'] + f'_SEPARATE{amount:02d}'
TRIALS.update(AD=TRIALS['AA'], AE=TRIALS['AA'], AF=TRIALS['N']+'_SEPARATE15')
TRIALS['AG'] = TRIALS['AF']
TRIALS.update(P=BASE+LIVE, Q=TRIALS['AF']+LIVE)
TRIALS.update(Q2=TRIALS['Q'], Q3=TRIALS['Q'])
ONLY_037.update(('Q2','Q3'))
TIMINGS = ('readMs', 'transformMs', 'selectMs', 'retainMs', 'protectMs', 'replaceMs', 'writeMs')


def spec(tag, case):
    assert case in CASES
    return 'Q240' + OPTIONS + TRIALS[tag] + '_DUMP_INPUT_CASE' + case


def verify_pairs(t, flags, reference):
    assert t['poseLocked'] and [u['at'] for u in t['stream']] == [80, 120, 168]
    assert [u['injected'] for u in t['stream']] == [15501, 4888, 4400]
    assert all(u['shieldBoxes'] >= 3 and u['shielded'] > 0 and u['layerMode'] == 17 for u in t['stream'])
    flat = bytes(t['visitPairs'])
    quota = int(flags.split('_ENDHD')[1][:2]) if '_ENDHD' in flags else 0
    changes = [i for i in range(len(flat)) if flat[i] != reference[i]]
    assert len(changes) == quota == t.get('tailEdits', 0)
    for i in changes:
        assert 192 <= i//2 < 200 and 38 <= flat[i] < 40 and reference[i] < 32
    for i in range(40):
        assert flat[384:].count(i) >= 2
    for j in range(240):
        a, b = flat[j*2:j*2+2]
        assert a != b and max(a, b) < (16 if j<80 else 32 if j<120 else 36 if j<168 else 40)
    return quota, flat


def collect(root, tags=TRIALS):
    trials = {tag: TRIALS[tag] for tag in tags}
    collect_handoffs(root, trials, spec, ONLY_037)


def collect_handoffs(root, trials, recipe_for, only_037=(), annotate=None, camera_check=None):
    runs, views, motion, levels = read_geometry(root, trials, recipe_for, defects=True, partial=True,
                                                camera_check=camera_check)
    expected = {(c,k) for k in trials for c in CASES if c == '037' or k not in only_037}
    assert {(r['case'], r['run']) for r in runs} == expected
    sequence = Path(__file__).with_name('face_schedule')/'sequence.csv'
    with sequence.open(encoding='utf8') as f:
        reference = bytes(int(row[k]) for row in csv.DictReader(f) for k in ('left','right'))
    assert len(reference) == 480
    by_case, pairs, switches = {}, {}, []
    for row in runs + levels:
        case, tag = row['case'], row['run']
        flags = trials[tag]
        folder = root/case/tag
        step = row.get('extra', 0)
        far = read((folder / f'step{step}' if step else folder)/'far.json')
        ply, anchor, mask = far['key'].split(':')
        assert ply == row['sha256']
        assert by_case.setdefault(case, (anchor,mask)) == (anchor,mask)
        row.update(anchor=anchor, farMask=mask)
        items = [v for v in views if v['case']==case and v['run']==tag and v['extra']==step]
        assert len(items) == 5
        for v, f in zip(items, far['frames'], strict=True):
            assert f['farPixels']>1000 and f['farPSNR']>0
            assert abs(f['farClear']+f['farLow']+f['farMixed']-100)<1.e-6
            v.update({k:round(x,6) for k,x in f.items()})
        for key in ('farClear','farLow','farMixed','farPSNR','farError'):
            row[key] = round(mean(v[key] for v in items), 6)
        row.update(lastFace=items[-1]['face'], lastFrame=items[-1]['frame'])
        if step:
            continue
        record = read(folder/'record.json')
        # Pose precomputation overlaps review. Do not add it to the critical path twice.
        row.update(reviewMs=record['reviewMs'], preparedPoseMs=record.get('preparedPoseMs', 0),
                   frontMs=record['frontMs'], trainWaitMs=record['trainMs'], loadMs=record['loadMs'],
                   remainingMs=record['firstFrameMs']-record['frontMs']-record['trainMs'])
        assert record['firstFrameMs'] > 0 and row['remainingMs'] >= 0
        t = read(folder/'training.json')
        quota, flat = verify_pairs(t, flags, reference)
        assert pairs.setdefault(quota, flat) == flat
        row.update(tailEdits=quota, pairHash=hashlib.sha256(flat).hexdigest())
        stop = read(folder/'capture.json')['stop']
        row.update(lastTickMs=t['earlyTicks'][-1]-stop, rebaseMs=sum(u['ms'] for u in t['stream']))
        for u in t['stream']:
            assert u.get('compact',0) == int('_XFER02' in flags)
            assert all(u[k]>=0 for k in TIMINGS)
            assert sum(u[k] for k in TIMINGS)<=u['ms']+.1
            switches.append(dict(case=case,run=tag,frames=u['to'],at=u['at'],built=u['built'],
                                 corrected=u['corrected'],injected=u['injected'],buildMs=u['buildMs'],
                                 totalMs=u['ms'],**{k:u[k] for k in TIMINGS}))
        end = t['stream'][-1]
        row.update(lastRebaseMs=end['ms'], **{k:end[k] for k in TIMINGS})
        row.update({k:end.get(k,0) for k in ('tailMedian','tailFraction','tailSpan','tailMoved','tailBoost','tailFaint')})
        if any(name in flags for name in ('_FARSHIFT', '_BACKGAIN', '_SEPARATE')):
            active = row['tailFraction']>=.1
            assert row['tailMedian']>0 and row['tailSpan']>0
            assert (row['tailMoved']>0) == (active and '_FARSHIFT' in flags)
            assert (row['tailBoost']>0) == (active and ('_BACKGAIN' in flags or '_SEPARATE' in flags))
            assert (row['tailFaint']>0) == (active and '_SEPARATE' in flags)
    if annotate:
        for row in runs:
            annotate(row, root / row['case'] / row['run'], trials[row['run']])
    save_geometry(root, runs, views, motion, levels)
    save(root/'switches.csv', switches)
    save(root/'edits.csv', [dict(quota=q,step=i//2+1,side=i%2,old=reference[i],new=k)
                            for q,plan in sorted(pairs.items()) for i,k in enumerate(plan) if k!=reference[i]])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    collect(parser.parse_args().root)
