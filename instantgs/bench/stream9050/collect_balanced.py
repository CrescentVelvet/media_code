"""Audit balanced 600-step capture, exposure of all cameras and held-out scores."""
import argparse
import hashlib
from pathlib import Path
import struct

from collect_geometry import read_geometry, save_geometry
from collect_hd600 import check_schedule
from collect_quick import LIVE
from collect_stream import read, save
from plan_trials import CASES, OPTIONS

BASE = LIVE + '_DEBT14_COVER17_FASTSTOP'
MEMO = BASE + '_POSEMEM_METAMEM'
PAIRS = MEMO + '_BATCH02'
BANK = PAIRS + '_XFER02'
TRIALS = dict(A=BASE, B=MEMO, C=PAIRS, D=BANK,
              E=BANK+'_Q60', F=BANK+'_Q66', G=BANK+'_Q70',
              H=BANK, I=BANK, J=BANK+'_Q60', K=BANK, L=BANK, M=BANK, N=BANK,
              O=BANK+'_PACED', T=BANK+'_PACED', U=BANK+'_PACED_CADENCE')
CURVE = dict(H=32, I=40, J=32, K=50, L=60, M=26, N=28, O=26, T=26, U=26)
SELECTED = TRIALS['U']
CURVE.update(Q=26, R=26, S=26)
MOTION = '_SIGHT_MOTION'
TRIALS.update(P=BASE+MOTION, Q=SELECTED+MOTION, R=SELECTED+MOTION, S=SELECTED+MOTION)


def spec(tag, case):
    if case not in CASES:
        raise ValueError(case)
    options = OPTIONS.replace('_CV22', f'_CV{CURVE.get(tag, 22)}')
    return 'Q600' + options + TRIALS[tag] + '_DUMP_INPUT_CASE' + case


def collect(root, tags, *, trials=TRIALS, recipe_for=spec, curves=CURVE, annotate=None,
            reference='A', subset=None, schedule_check=check_schedule):
    groups = {tag: trials[tag] for tag in tags}
    data = read_geometry(root, groups, recipe_for, steps=600, partial=subset is not None)
    runs, views, motion, levels = data
    expected = subset if subset is not None else {(c, k) for c in CASES for k in groups}
    assert {(r['case'], r['run']) for r in runs} == expected and len(runs) == len(expected)
    assert len(views) == 5 * len(runs) and not levels
    live = {k for k, flags in groups.items() if '_SIGHT' in flags}
    assert len(motion) == 2*len(live)*len(CASES)
    assert all(m['inputs'] > 0 and m['run'] in live for m in motion)
    switches, visits = [], []
    for case in CASES:
        assert len({r['rgbSha256'] for r in runs if r['case'] == case}) == 1
        # The forecast is the plan before tail transfers. The full two
        # final sweeps must match even when the pose transition moves.
        ref = read(root/case/reference/'training.json')
        original = ref['visitPairs'][:2*ref['beforeFinal']] + ref['forecast']
        for row in (r for r in runs if r['case'] == case):
            tag = row['run']
            path = root/case/tag
            flags = groups[tag]
            t, front, rec, cap = [read(path/(name+'.json')) for name in ('training','front','record','capture')]
            assert front['featureMode'] == 'harris' and not front['usedXfeatNpu']
            assert front['streamedXfeatHits'] == (32 if '_POSEMEM' in flags else 0)
            assert (front['streamedPairHits'] > 0) == ('_POSEMEM' in flags)
            assert front['streamedPairHits'] <= front['totalCandPairs']
            assert not t['vkBurst'] and rec['steps'] == 600
            assert t['vkCurve'] == curves.get(tag, 22)
            assert t['vkSplitStart'] == 10 and t['vkSplitEnd'] == 75
            splits = [event for event in t['vkGrowth'] if event['added'] > 0]
            assert len(splits) == 17 and splits[-1]['step'] == 444
            assert splits[-1]['after'] == 120000
            ticks = t['earlyTicks']
            assert ticks == sorted(ticks) and t['beforeFinal'] <= 480 and t['lowSteps'] == 480
            assert bool(t['previewGrouped']) == ('_BATCH02' in flags)
            assert t['postGrouped'] == 0 or '_BATCH02' in flags
            quarter = t['quarterSteps']
            assert quarter == t['vkPhases'][0]['steps']
            paced = '_PACED' in flags
            assert ('paceMs' in t) == paced
            if paced:
                assert ticks[155] > ticks[59] and t['paceMs'] > 0
                expected = 60 if t['paceMs'] > 14.5 else 26
                if '_CADENCE' in flags:
                    src = read(root/case/'split.json')['train']
                    ms = (src[9]['stamp']-src[0]['stamp']) / 9e6
                    assert abs(ms-t['captureIntervalMs']) < .001
                    pressure = (t['paceMs']-max(0.,ms-10000/39)*30/600-14)/.5
                    expected = 26+int(.5+34*min(1.,max(0.,pressure)))
                assert t['growthCurve'] == expected
                # Reconstruct the switch from the observed population. A
                # delayed split still allows at least 128 additional points.
                for k, event in enumerate(splits, 1):
                    power = 2.6 if k < 5 else t['growthCurve']/10
                    limit = round(44000 + 76000*(k/17)**power)
                    if k >= 5 and power > 2.6:
                        limit = min(120000, max(limit, event['before']+128))
                    assert abs(event['limit']-limit) <= 1
            hist, forecast, total = schedule_check(t, original, flags, quarter=quarter)
            for i in range(40):
                visits.append(dict(case=case, run=tag, camera=i, v84=hist[0][i], v168=hist[1][i],
                                   v336=hist[2][i], projected=forecast[i], actual=total[i]))
            updates = t['stream']
            for ev in updates:
                assert ev['compact'] == int('_XFER02' in flags)
                assert ev['built'] <= ev['at'] and ev['final'] == int(ev['to']==40)
                switches.append(dict(case=case, run=tag, **ev))
            times = cap['timeline']
            stop = cap['stop']
            assert times[0] >= stop and times[1] >= times[0]
            assert 0 < times[3]-times[2] <= rec['preparedPoseMs']
            assert 0 < row['firstMs'] - rec['reviewMs'] == rec['firstFrameMs']
            row.update(poseStartMs=times[2]-stop, poseEndMs=times[3]-stop,
                       preparedPoseMs=rec['preparedPoseMs'], encodeMs=times[5]-times[4],
                       poseSolveMs=front['totalMs'], featureHits=front['streamedXfeatHits'],
                       pairHits=front['streamedPairHits'], candidates=front['totalCandPairs'],
                       reviewMs=rec['reviewMs'], trainWaitMs=rec['trainMs'], loadMs=rec['loadMs'],
                       previewGroups=t['previewGrouped'], postGroups=t['postGrouped'],
                       previewPeakMs=t['previewPeakMs'], lastTickMs=ticks[-1]-stop,
                       switchMs=round(sum(x['ms'] for x in updates),4), lastSwitchMs=updates[-1]['ms'],
                       curve=t['vkCurve'], quarter=quarter, paceMs=t.get('paceMs',''),
                       captureIntervalMs=t.get('captureIntervalMs',''),
                       effectiveCurve=t.get('growthCurve',t['vkCurve']), midTransfers=t['midTransfers'], highTransfers=t['highTransfers'],
                       pairHash=hashlib.sha256(struct.pack('<1200B',*t['visitPairs'])).hexdigest())
            for stage in t['vkPhases']:
                row[f"gpu{stage['side']}Ms"] = stage['gpuMs']
                row[f"mean{stage['side']}Points"] = stage['meanLive']
            if annotate:
                annotate(row, t, path, flags)
    save_geometry(root, *data)
    save(root/'switches.csv', switches)
    save(root/'visits.csv', visits)
    print(f'{len(runs)} reconstructions, {len(switches)} handoffs, {len(views)} views, {len(motion)} drags')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--screen', action='store_true', help='Only include runs without preview')
    args = parser.parse_args()
    collect(args.root, [tag for tag, flags in TRIALS.items() if not args.screen or '_SIGHT' not in flags])
