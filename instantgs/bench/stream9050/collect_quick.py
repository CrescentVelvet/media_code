"""Validate quick capture and idle refinement recordings. No device side effects."""
import argparse
from collections import Counter
import hashlib
import re
from pathlib import Path
from statistics import mean

from collect_stream import check_dump, read, save
from plan_trials import CASES, OPTIONS

LIVE = '_ONLINE_REBASE_INJECT_VISIT25_MARK_ASYNCSEED_HEAD10_LAST40_SESSION_CLEANBG_GPU80'
QUICK = LIVE + '_QUICKLIVE_RESV20'
MID = LIVE + '_DEBT14_COVER17_FASTSTOP_MOTION'
OFF = '_MARK_QUICKLIVE_CLEANBG_FASTSTOP'
TRIALS = {
    'A': QUICK[:-2] + '01',
    'B': QUICK[:-2] + '12',
    'C': QUICK[:-2] + '24',
    'E': QUICK,
    'F': QUICK.replace('VISIT25', 'VISIT40').replace('LAST40', 'LAST50'),
    'G': QUICK.replace('VISIT25', 'VISIT12').replace('LAST40', 'LAST50'),
    'O': OFF,
    'P': OFF + '_SIGHT_MOTION',
    'Q': QUICK + '_FASTSTOP_SIGHT_MOTION_VIEWMORE',
    'U': QUICK + '_FASTSTOP_MOTION',
    'T': QUICK + '_FASTSTOP_MOTION_VIEWMORE',
    'V': MID + '_VIEWMORE',
    'W': MID,
}
# X is only the manually unblocked diagnostic from 004.
TRIALS['X'] = TRIALS['T']
TRIALS['N'] = TRIALS['T'] + '_SOFT'
TRIALS['J'] = TRIALS['V'] + '_SOFT'
TRIALS['Y'] = TRIALS['J'] + '_ONLY80'


def spec(tag, case):
    steps = 600 if tag in ('V', 'W', 'J', 'Y') else 240
    return f'Q{steps}{OPTIONS}{TRIALS[tag]}_DUMP_INPUT_CASE{case}'


def quality(folder, ply, frames, points, tag, views):
    scores = read(folder / 'scores.json')
    rows = read(folder / 'regions.json')
    assert [r['frame'] for r in rows] == frames and scores['hold'] == list(range(40, 45))
    assert hashlib.sha256(ply.read_bytes()).hexdigest() == scores['sha256']
    assert scores['points'] == points and points > 0
    agg = {key: round(mean(row[key] for row in rows), 6) for key in ('full', 'face')}
    assert abs(agg['full'] - scores['heldPsnr']) < 1e-5
    for r in rows:
        views.append(dict(**tag, frame=r['frame'], full=round(r['full'], 6), face=round(r['face'], 6)))
    return dict(**agg, lastTwo=round(mean(r['face'] for r in rows[-2:]), 6),
                points=points, sha256=scores['sha256'])


def read_trials(root, trials, recipe_for, partial=False, camera_check=None):
    if not __debug__:
        raise RuntimeError("Run without -O to validate results")
    runs, views, drags, levels, ids = [], [], [], [], set()
    for case in CASES:
        ref = (root / case / 'input.bin').read_bytes()
        split = read(root / case / 'split.json')
        frames = [h['index'] for h in split['hold']]
        assert len(frames) == 5 and len(split['train']) == 40
        assert len(set(frames + [s['index'] for s in split['train']])) == 45
        for tag, flags in trials.items():
            f = root / case / tag
            if (trials is TRIALS and tag == 'X' and case != '004') or (partial and not (f / 'scores.json').exists()):
                continue
            print(case, tag, flush=True)
            a, t, front, c = [read(f / (name + '.json')) for name in ('record', 'training', 'front', 'capture')]
            drift = check_dump(str(f), ref, (f / 'input.bin').read_bytes())
            assert a['id'] == (f / 'ok').read_text().strip() and a['id'] not in ids
            ids.add(a['id'])
            recipe = recipe_for(tag, case)
            n = t['steps']
            assert a['recipe'].startswith(f'QP{n}_') and a['recipe'].endswith(recipe[4:])
            assert ('_GROW' in a['recipe']) == (n == 600) and '_LIMIT' not in a['recipe']
            assert a['source'] == split['clip'] and a['cameras'] == front['numStreamFrames'] == 40
            assert front['igsFrames'] == t['trainIds'] == list(range(40)) and t['imScored'] == 40
            assert not t['earlyStop'] and t['vkTrainComplete'] and not t['vkTrainFallback'] and not t['vkTrainOverflow']
            assert t['pairViews'] and t['viewPasses'] == 2*n and t['shDegree'] == a['sh'] == 3
            assert t['vkSteps'] == t['plannedSteps'] == t['requestedSteps'] == n == int(recipe[1:4])
            assert t['densityControl'] and t['gpuDensity'] and t['initialGaussians'] == 44000
            assert t['liveLimit'] == (64000 if n == 240 else 160000 if '_BIG16' in flags else 120000)
            assert t['densifyEvents'] == (18 if n == 240 else 17) and t['pruneEvents'] == 4
            assert t['gpuEvents'] == len(t['vkGrowth']) == 26 and t['vkGrowth'][-1]['step'] == n
            split_flag = re.search(r'_Q(60|66|70)(?:_|$)', flags) if n == 600 else None
            first = 6 * int(split_flag[1]) if split_flag else n//2
            high = 480 if '_HD480' in flags else 432 if '_HD432' in flags else 336
            assert [(p['side'], p['steps']) for p in t['vkPhases']] == [
                (84,first),(168,4*n//5-first),(high,n//5)]
            assert len(c['writes']) == len(c['arrivals']) == 40
            early = t.get('earlyTicks') or []
            if '_ONLINE' in flags:
                assert len(early) == t['beforeFinal'] == t['stream'][-1]['at'] <= t['lowSteps']
                head = int(flags.split('_HEAD')[1][:2])
                stages = [10, 24] if head == 10 else [head]
                if '_SKIP32' not in flags:
                    stages.append(32)
                if '_PLUS36' in flags or '_SKIP32' in flags:
                    stages.append(36)
                stages.append(40)
                assert [(e['from'], e['to']) for e in t['stream']] == list(zip(stages, stages[1:]))
                assert all(e['common'] == e['from'] and e['corrected'] and e['injected'] for e in t['stream'])
                assert len(t['visitPairs']) == 2*n and min(t['visitCounts']) > 0
                assert Counter(t['visitPairs']) == Counter(dict(enumerate(t['visitCounts'])))
            assert len(c['after']) == len(c['before']) == (4 if '_SIGHT' in flags else 0)
            counters = [b-a for a,b in zip(c['before'],c['after'])]
            fps = round(counters[0]*1000/(c['finish']-c['start']), 3) if counters else ''
            key = dict(case=case, run=tag)
            base = quality(f, f/'scene.ply', frames, t['numSplats'], dict(**key, extra=0), views)
            compute = '_COMPUTE' in flags
            first_ms = '' if compute else a['firstFrameMs']+a['reviewMs']
            runs.append(dict(**key, steps=n, captureMs=c['stop']-c['start'], firstMs=first_ms,
                             beforeFinal=len(early), byStop=sum(x <= c['stop'] for x in early), fps=fps,
                             **dict(zip(('rendered','over50','over67','over100'), counters or ['']*4)),
                             gpuMs=t['vkTrainSegGpuMs'], **base, **drift))
            if compute:
                assert not counters and '_MOTION' not in flags and '_FIX' in flags
                ready, jobs, counts = read(f/'compute.json')
                assert ready > c['stop'] and not a.get('firstFrameMs')
                if '_VIEWMORE' in flags:
                    assert [j[2] for j in jobs] == list(range(1,241))
                    assert all(x[1] <= y[0] for x,y in zip(jobs,jobs[1:]))
                    for i in range(0,240,20):
                        assert sorted(v for j in jobs[i:i+20] for v in j[3:5]) == list(range(40))
                    for k,count in zip((80,160,240),counts,strict=True):
                        cur = quality(f/f'step{k}', f/f'refine{k}.ply', frames, count, dict(**key,extra=k), views)
                        levels.append(dict(**key, extra=k, afterFirstMs='', afterStartMs=jobs[k-1][1]-ready,
                                           workMs=sum(j[1]-j[0] for j in jobs[:k]), gpuMs=jobs[k-1][5],
                                           loadMs='', degree=3, yawChange='', pitchChange='',
                                           deltaFull=round(cur['full']-base['full'],6),
                                           deltaFace=round(cur['face']-base['face'],6), **cur))
                else:
                    assert not jobs and not counts
                continue
            if '_MOTION' not in flags:
                continue
            jobs = []
            if '_VIEWMORE' in flags:
                start, jobs, marks = read(f/'refine.json')
                expected = [80] if '_ONLY80' in flags else [20,40,80]
                if '_IDLE240' in flags:
                    assert n == 600
                    expected = [80,160,240]
                assert [v[2] for v in jobs] == list(range(1,expected[-1]+1))
                assert [m[0] for m in marks] == expected
                assert all(x[1] <= y[0] for x,y in zip(jobs, jobs[1:]))
                for i in range(0,expected[-1],20):
                    assert sorted(v for j in jobs[i:i+20] for v in j[3:5]) == list(range(40))
                for k, count, gpu, swap, degree, yaw, pitch, y, p, load, generation in marks:
                    assert degree == 3 and jobs[k-1][1] <= swap and generation > 1
                    if camera_check is None:
                        assert (yaw, pitch) == (y, p), (key, k, 'camera changed')
                    else:
                        camera_check(f, swap, y-yaw, p-pitch)
                    cur = quality(f/f'step{k}', f/f'refine{k}.ply', frames, count, dict(**key, extra=k), views)
                    levels.append(dict(**key, extra=k, afterFirstMs=swap-c['stop']-runs[-1]['firstMs'],
                                       afterStartMs=swap-start, workMs=sum(j[1]-j[0] for j in jobs[:k]),
                                       gpuMs=gpu, loadMs=load, degree=degree, yawChange=y-yaw, pitchChange=p-pitch,
                                       deltaFull=round(cur['full']-base['full'],6),
                                       deltaFace=round(cur['face']-base['face'],6), **cur))
                updated = read(f/'updated.json')
                assert updated['refined'] == expected[-1] and updated['refinedSplats'] == marks[-1][1]
            motion = read(f/'motion.json')
            assert len(motion) == 2
            for i,(start,end,inputs,swaps,s50,s67,s100,sh) in enumerate(motion):
                assert swaps and sh == 3 and end > start and s50 >= s67 >= s100
                assert not any(start < j[0] < end for j in jobs), (key, i, 'submitted during motion')
                drags.append(dict(**key, drag=i+1, ms=end-start, inputs=inputs, swaps=swaps,
                                  fps=round(1000*swaps/(end-start),3), over50=s50, over67=s67, over100=s100,
                                  submitted=sum(start < j[0] < end for j in jobs),
                                  inFlight=sum(j[0] <= start < j[1] for j in jobs)))
    return runs, views, drags, levels


def collect(root, partial=False):
    runs, views, drags, levels = read_trials(root, TRIALS, spec, partial)
    for name, rows in (('runs',runs),('views',views),('motion',drags),('levels',levels)):
        if rows:
            save(root / (name + '.csv'), rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--partial', action='store_true')
    args = parser.parse_args()
    collect(args.root, args.partial)
