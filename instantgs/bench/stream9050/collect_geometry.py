"""Audit quick-capture experiments and pair each PSNR with background diagnostics."""
import argparse
import hashlib
from pathlib import Path
from statistics import mean

import collect_quick as quick
from collect_stream import read, save
from plan_trials import OPTIONS, CASES

A = quick.QUICK + '_FASTSTOP'
B = A.replace('_HEAD10', '_HEAD24')
C = B + '_PLUS36'
G = A + '_PLUS36'
I = C + '_NOVEL_FOOT'
TRIALS = {
    'O': quick.OFF, 'A': A, 'B': B, 'C': C, 'D': B + '_SKIP32',
    'E': C + '_FILL60', 'F': C + '_FILL30', 'G': G, 'H': C + '_NOVEL',
    'I': I, 'J': C + '_FOOT', 'K': G + '_NOVEL', 'L': B + '_NOVEL', 'M': A + '_NOVEL',
    'N': C.replace('_HEAD24', '_HEAD16') + '_NOVEL',
    'R': C.replace('_HEAD24', '_HEAD20') + '_NOVEL',
    'S': C.replace('_HEAD24', '_HEAD16') + '_NOVEL_EARLY60',
    'T': C.replace('_HEAD24', '_HEAD16') + '_NOVEL_EARLY80',
}
LIVE = '_SIGHT_MOTION_VIEWMORE_SOFT'
TRIALS.update(P=A + LIVE, Q=TRIALS['T'] + LIVE)
TRIALS['U'] = A.replace('_HEAD10', '_HEAD16').replace('_QUICKLIVE', '_PLUS36_NOVEL_QUICKLIVE')


def spec(tag, case):
    if case not in CASES:
        raise ValueError(case)
    return 'Q240' + OPTIONS + TRIALS[tag] + '_DUMP_INPUT_CASE' + case


def read_geometry(root, trials, recipe_for, *, defects=False, partial=False, camera_check=None, steps=240):
    runs, views, motion, levels = quick.read_trials(root, trials, recipe_for, partial=partial,
                                                  camera_check=camera_check)
    fields = ('background', 'pixels', 'lowAlpha', 'spread', 'medianCV')
    if defects:
        fields += ('low70', 'nearError', 'mixedError')
    mask = hashlib.sha256(Path(__file__).with_name('background_boxes.json').read_bytes()).hexdigest()
    for row in runs + levels:
        folder = root / row['case'] / row['run']
        step = row.get('extra', 0)
        if not step:
            train = read(folder/'training.json')
            updates = train.get('stream') or []
            row.update(stepsAtUpdates=' '.join(str(u['at']) for u in updates),
                       injected=' '.join(str(u['injected']) for u in updates),
                       last8Visits=mean(train['visitCounts'][-8:]) if updates else '')
            assert train['steps'] == steps and steps in (240, 600)
            if updates:
                start = int(trials[row['run']].split('_HEAD')[1][:2])
                assert updates[0]['from'] == start and updates[-1]['to'] == 40
                assert updates[-1]['at'] <= (172 if steps == 240 else 480)
                assert all(x['to'] > x['from'] for x in updates)
            row['maxRms'] = max((x['rms'] for x in updates), default='')
        metrics = read((folder / f'step{step}' if step else folder) / 'geometry.json')
        assert metrics['key'] == row['sha256'] + ':' + mask
        if defects:
            assert metrics.get('version') == 2
        items = [v for v in views if v['case'] == row['case'] and v['run'] == row['run'] and v['extra'] == step]
        assert len(items) == len(metrics["frames"]) == 5 and [x['frame'] for x in items] == sorted(x['frame'] for x in items)
        for v, extra in zip(items, metrics['frames'], strict=True):
            v.update({key: round(extra[key], 6) for key in fields})
            assert v["pixels"] > 0 and v["background"] > 0 and 0 <= v["lowAlpha"] <= 100
        for key in ('full', 'face') + fields:
            if key == 'pixels':
                continue
            if key not in row:
                row[key] = round(mean(v[key] for v in items), 6)
            row['late' + key[0].upper() + key[1:]] = round(mean(v[key] for v in items[-2:]), 6)
    return runs, views, motion, levels


def save_geometry(root, runs, views, motion, levels):
    for name, rows in (('runs', runs), ('views', views), ('levels', levels), ('motion', motion)):
        if rows:
            save(root / (name + '.csv'), rows)


def collect(root):
    save_geometry(root, *read_geometry(root, TRIALS, spec))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    collect(parser.parse_args().root)
