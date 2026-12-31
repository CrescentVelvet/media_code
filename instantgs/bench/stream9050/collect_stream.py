"""Validate on-device runs and held-out renders before publishing metrics."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

from plan_trials import CASES, TRIALS, spec

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'gpu9050'))
from collect_results import check_dump


def read(path):
    return json.loads(path.read_bytes())


def save(path, rows):
    with path.open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def collect(root, trials=TRIALS, make_recipe=spec):
    if not __debug__:
        raise RuntimeError('Run without -O so validation is enabled')
    runs, views, updates = [], [], []
    ids = set()
    for case in CASES:
        split = read(root / case / 'split.json')
        train, hold = split['train'], split['hold']
        assert len(train) == 40 and len(hold) == 5
        assert len({x['index'] for x in train + hold}) == 45
        duration = round((train[-1]['stamp'] - train[0]['stamp']) / 1e6)
        ref = (root / case / 'input.bin').read_bytes()
        for tag, (steps, extra) in trials.items():
            folder = root / case / tag
            a, t, f, c, scores, metrics = [read(folder / (k + '.json')) for k in
                ('record', 'training', 'front', 'capture', 'scores', 'regions')]
            drift = check_dump(str(folder), ref, (folder / 'input.bin').read_bytes())
            recipe = make_recipe(tag, case)
            assert a['recipe'].startswith(f'QP{steps}_') and a['recipe'].endswith(recipe[recipe.index('_'):]), folder
            assert a['id'] == (folder / 'ok').read_text().strip() and a['id'] not in ids
            ids.add(a['id'])
            assert a['source'] == 't1798649000' + case and a['cameras'] == f['numStreamFrames'] == 40
            assert t['trainIds'] == f['igsFrames'] == list(range(40)) and t['imScored'] == 40
            assert t['vkTrainComplete'] and not t['vkTrainOverflow'] and not t['vkTrainFallback']
            assert a['sh'] == t['shDegree'] == 3 and t['pairViews'] and t['viewPasses'] == 2 * steps
            assert all(t[x] == steps for x in ('steps', 'requestedSteps', 'plannedSteps', 'vkSteps'))
            assert t['initialGaussians'] == 44000 and t['liveLimit'] == 120000
            assert t['densityControl'] and t['gpuDensity']
            assert [t[k] for k in ('densifyEvents', 'pruneEvents', 'gpuEvents')] == [17, 4, 26]
            assert t['quarterSteps'] == steps // 2 and t['lowSteps'] == steps * 4 // 5
            assert [(p['side'], p['steps']) for p in t['vkPhases']] == [
                (84, steps//2), (168, 3*steps//10), (336, steps//5)]
            assert len(t['vkGrowth']) == 26 and t['vkGrowth'][-1]['step'] == steps
            assert scores['hold'] == list(range(40, 45)) and scores['points'] == t['numSplats']
            assert hashlib.sha256((folder / 'scene.ply').read_bytes()).hexdigest() == scores['sha256']
            assert [m['frame'] for m in metrics] == [h['index'] for h in hold]
            avg = {k: round(mean(row[k] for row in metrics), 6) for k in ('full', 'face')}
            assert abs(avg['full'] - scores['heldPsnr']) < 1e-5
            for i, m in enumerate(metrics):
                views.append(dict(case=case, run=tag, frame=m['frame'], render=i+40,
                                  full=round(m['full'], 6), face=round(m['face'], 6)))
            assert c['stop'] - c['start'] == duration and len(c['writes']) == len(c['arrivals']) == 40
            before, after = c.get('before', []), c.get('after', [])
            assert len(before) == len(after) == (4 if '_SIGHT' in extra else 0)
            counters = [y-x for x, y in zip(before, after)]
            fps = round(counters[0]*1000/(c['finish']-c['start']), 3) if counters else ''
            online = '_ONLINE' in extra
            ticks = t.get('earlyTicks') or []
            events = t.get('stream') or []
            if online:
                assert len(ticks) == t['beforeFinal'] == events[-1]['at'] <= t['lowSteps']
                assert ticks == sorted(ticks) and ticks[0] >= c['start']
                first = 10 if '_HEAD10' in extra else 12
                assert [(e['from'], e['to'], e['final']) for e in events] == [(first,24,0), (24,32,0), (32,40,1)]
            else:
                assert not events and not ticks
            for e in events:
                if '_REBASE' in extra:
                    assert e['corrected'] > 0 and e['common'] == e['from']
                assert bool(e.get('injected', 0)) == ('_INJECT' in extra)
                updates.append(dict(case=case, run=tag, **{k:e.get(k,'') for k in
                    ('at','from','to','final','common','angle','rms','scale','translation','corrected','injected','ms')}))
            early = sum(ms <= c['stop'] for ms in ticks)
            wait = a['firstFrameMs'] + a['reviewMs']
            runs.append(dict(case=case, run=tag, steps=steps, captureMs=duration, reviewMs=a['reviewMs'],
                             firstMs=wait, fromRawMs=wait+duration, **avg, points=t['numSplats'],
                             early84=min(early, t['quarterSteps']), early168=max(0, early-t['quarterSteps']),
                             beforeFinal=len(ticks), high=steps-t['lowSteps'], tailMs=c['finish']-c['stop'],
                             arrivalMaxMs=max(c['arrivals']), fps=fps,
                             **dict(zip(('rendered','over50','over67','over100'), counters or ['']*4)),
                             peakChunkMs=t.get('peakChunkMs', ''), **drift, sha256=scores['sha256']))
    for name, rows in [('runs', runs), ('views', views), ('updates', updates)]:
        save(root / (name+'.csv'), rows)
        print(name, len(rows))
    for tag in trials:
        rows = [r for r in runs if r['run'] == tag]
        print(tag, *(round(mean(r[k] for r in rows), 4) for k in ('firstMs','full','face','early84','early168')))

    return runs, views


def compare(root):
    names = dict(GT='留出原图', B='900 串行', A='720 串行', O='720 提前', X='720 位姿修正',
                 F='720 修正并补点', J='600 修正并补点', P='600 串行 + 取景',
                 Q='600 提前 + 取景', R='600 拍摄控制器回放')
    groups = {'600 步与原均衡档': ['B','P','J','Q'], '720 步逐项对照': ['A','O','X','F'],
              '控制器复测': ['B','F','J','R']}
    render_comparison(root, groups, names, '边拍边算 · 三组人像留出对照')


def render_comparison(root, groups, names, title):
    bench = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(bench/'balanced9050'))
    from compare_balanced import render
    render(root, groups, names, read(bench/'face9050/face_boxes.json'), 'runs.csv', title)
    p = root/'compare.html'
    html = p.read_text(encoding='utf8').replace('点击至首帧', '回放末帧至首帧').replace('原始帧就绪至首帧','含回放总计')
    start = html.index('原始帧就绪后的耗时')
    html = html[:start] + '仅标有“取景”的组同时开相机预览。全部使用原素材定时回放，未实拍录制。' + html[html.index('</p>',start):]
    p.write_text(html, encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--compare', action='store_true')
    args = parser.parse_args()
    collect(args.root)
    if args.compare:
        compare(args.root)
