"""Validate quick-pose replay, preserve every two-view pair and audit ROI decisions."""
import argparse
import hashlib
from pathlib import Path

from collect_geometry import LIVE, read_geometry, save_geometry
from collect_layers import TRIALS as PREVIOUS
from collect_stream import read, save
from plan_trials import CASES, OPTIONS

BASE = PREVIOUS['AE']
FIXED = BASE + '_SYNCPOSE'
TRACE = '_FACETRACE'
TRIALS = {k: BASE for k in 'AGR'}
TRIALS.update({k: FIXED for k in 'BFH'})
TRIALS.update({k: FIXED + TRACE for k in 'CEI'})
TRIALS['D'] = FIXED.replace('_LAYERS', '') + TRACE
# J..O are negative controls. The original harness never polled at frame 25.
for weight, tags in zip((8, 18, 32), ('JOSV', 'KMTW', 'LNUX'), strict=True):
    for i, tag in enumerate(tags):
        TRIALS[tag] = FIXED + f'_SHIELD{weight:02d}' + (TRACE if i % 2 else '')
# Two reversed sets of new trials for 037 only. No detector/trace on Y/Z or AA/AB.
EXTRA = {'Y':'A','Z':'B','AA':'A','AB':'B','AC':'T','AD':'T','AE':'T','AF':'T'}
TRIALS.update({tag: TRIALS[base] for tag, base in EXTRA.items()})
TRIALS.update(P=BASE + LIVE, Q=TRIALS['T'] + LIVE)


def spec(tag, case):
    assert case in CASES
    return 'Q240' + OPTIONS + TRIALS[tag] + '_DUMP_INPUT_CASE' + case


def collect(root, tags=TRIALS):
    trials = {tag: TRIALS[tag] for tag in tags}
    runs, views, motion, levels = read_geometry(root, trials, spec, defects=True, partial=True)
    expected = {(c, k) for k in trials for c in CASES if c == "037" or k not in EXTRA}
    assert {(r["case"], r["run"]) for r in runs} == expected
    boxes = read(Path(__file__).with_name('face_schedule')/'train_boxes.json')
    for case in CASES:
        start = 20 + 40*108
        rgb = (root/case/'input.bin').read_bytes()[start:start+40*336*336*3]
        assert hashlib.sha256(rgb).hexdigest() == boxes[case]['rgb']
    reference = None
    events, sequence = [], []
    for row in runs:
        case, tag = row['case'], row['run']
        flags = trials[tag]
        key = dict(case=case, run=tag)
        t = read(root/case/tag/'training.json')
        updates = t['stream']
        locked = '_SYNCPOSE' in flags
        assert t.get('poseLocked', 0) == int(locked)
        assert [x['to'] for x in updates] == [32, 36, 40]
        assert [x['injected'] for x in updates] == [15501, 4888, 4400]
        assert all(x['layerMode'] == (0 if tag == 'D' else 17) for x in updates)
        pairs = bytes(t['visitPairs'])
        steps = [x['at'] for x in updates]
        if locked:
            assert steps == [80, 120, 168]
            if reference is None:
                reference = pairs
                sequence = [dict(step=k+1, views=16 if k<80 else 32 if k<120 else 36 if k<168 else 40,
                                 left=pairs[2*k], right=pairs[2*k+1]) for k in range(240)]
            assert pairs == reference
        for k, (a, b) in enumerate(zip(pairs[::2], pairs[1::2], strict=True)):
            n = [16, 32, 36, 40][sum(k >= end for end in steps)]
            assert a != b and max(a, b) < n
        trace = TRACE in flags
        row.update(locked=int(locked), trace=int(trace), pairHash=hashlib.sha256(pairs).hexdigest(),
                   rebaseMs=sum(u['ms'] for u in updates), lastRebaseMs=updates[-1]['ms'])
        for field in ('shieldBoxes', 'shieldMs', 'shielded'):
            row[field] = ' '.join(str(u.get(field, 0)) for u in updates)
        if tag in 'JKLMNO':
            assert all(u['shielded'] == u['shieldMs'] == 0 for u in updates)
        if EXTRA.get(tag, tag) in 'STUVWXQ':
            assert all(u['shieldBoxes'] >= 3 and u['shielded'] > 0 for u in updates)
        assert trace == ('faceHistory' in t)
        if not trace:
            continue
        timeline = []
        for u in updates:
            prior, out, new = (u[k] for k in ('facePrior', 'faceEvict', 'faceNew'))
            assert 0 <= out <= prior <= u['corrected'] and 0 <= new <= u['injected']
            timeline.append(dict(**key, step=u['at'], frames=u['to'], event='pose', before=prior,
                                 kept=prior-out, evicted=out, seeded=new, split='', pruned='', recycled=''))
        for data, global_event in zip(t['faceHistory'], t['vkGrowth'], strict=True):
            step, n, before, cut, recycled, split = data
            assert step == global_event['step'] and n == [16, 32, 36, 40][sum(step > end for end in steps)]
            assert 0 <= cut <= global_event['pruned'] and 0 <= recycled <= global_event['replaced']
            assert 0 <= split <= global_event['added'] + global_event['replaced']
            assert split + cut + recycled <= before <= global_event['before']
            timeline.append(dict(**key, step=step, frames=n, event='density', before=before,
                                 kept=before-cut-recycled, evicted='', seeded='', split=split,
                                 pruned=cut, recycled=recycled))
        assert len(timeline) == 29
        events.extend(sorted(timeline, key=lambda x: (x['step'], x['event'])))
    save_geometry(root, runs, views, motion, levels)
    if sequence:
        save(root/'sequence.csv', sequence)
    if events:
        save(root/'events.csv', events)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    collect(parser.parse_args().root)
