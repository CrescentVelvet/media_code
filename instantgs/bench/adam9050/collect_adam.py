"""Validate on-device Adam/SH experiments and join them to registered holdouts."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import sys

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH/'balanced9050'))
from compare_balanced import render, render_page

CASES = ('004', '034', '037')
GROUPS = {
    '均衡 · 原版与组合': ['Old', 'New', 'Before', 'After'],
    '900 步 · 两次独立对照': ['B', 'A', 'X', 'Y'],
    '900 步 · 球谐阶数': ['N3', 'N2', 'N1'],
    '320 步 · 球谐阶数': ['L0', 'L3', 'L2', 'L1'],
    '快速预览 · 240 步': ['Q3', 'Q2', 'Q1'],
    '快速预览 · 换序复测': ['R3', 'R2', 'R1'],
    '快速 · 限时训练': ['T3', 'T2', 'T1'],
    '限时训练 · 加入双眼并行': ['F3', 'F2', 'F1'],
    '训练中几何约束与末段细化': ['Z', 'M', 'P'],
    '精细 · 增点和提高分辨率': ['G', 'H', 'U'],
}
NAMES = dict(GT='留出参考', Old='320 原版', New='320 组合', Before='900 原版', After='900 组合',
             B='原版', A='GPU-45', X='GPU-45 复测', Y='GPU-45 + 47', L0='原版 SH3',
             Z='均衡对照', M='深度约束', P='末段细化', G='432² · 16 万', H='432² · 19.2 万', U='480² · 19.2 万')
for prefix in 'NLQRTF':
    for i in range(1, 4):
        NAMES[prefix+str(i)] = f'SH{i}'
REPLAY = {'D': 5, 'E': 6, 'K': 7, 'V': 7}
EXPECTED = (set(NAMES)-{'GT'}) | set(REPLAY)


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))


def write(path, data):
    with path.open('w', encoding='utf8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys(), lineterminator='\n')
        w.writeheader()
        w.writerows(data)


def replay(t, case, run):
    samples = t['adamReplay']
    steps = sorted({x['step'] for x in samples})
    n = REPLAY[run]
    names = ['eyeA', 'reduceB', 'baseB', 'genericB', 'fullB', 'bandB', 'oneB']
    if (t['adamVerified'] != 5 or len(samples) != 5*n*(n+1)
            or len(steps) != 5 or set(r['kernel'] for r in samples) != set(names[:n])):
        raise ValueError(f'Incomplete replay {case}/{run}')
    for step, side, terms in zip(steps, (84, 84, 168, 168, 336), (0, 5, 5, 12, 12), strict=True):
        group = [s for s in samples if s['step'] == step]
        if (len({(r['a'], r['b'], r['live']) for r in group}) != 1
                or any(r['side'] != side or r['terms'] != terms or not 0 < r['ms'] < 100 for r in group)):
            raise ValueError(f'Changed inputs {case}/{run}/{step}')
        for name in names[:n]:
            v = [r for r in group if r['kernel'] == name]
            if sorted(r['round'] for r in v) != list(range(n+1)):
                raise ValueError(f'Bad replay rotations {case}/{run}/{step}')
            yield dict(case=case, run=run, step=step, side=side, terms=terms,
                       live=v[0]['live'], a=v[0]['a'], b=v[0]['b'], kernel=name,
                       medianMs=median(r['ms'] for r in v if r['round']), repeats=n)


def collect(folder, score):
    c, k = folder.parent.name, folder.name
    t, r = (read(folder/f'{x}.json') for x in ('training', 'record'))
    flags = set(r['recipe'].split('_'))
    fine = k in ('G', 'H', 'U')
    timed = k[0] in 'FT'
    fast = timed or k[0] in 'QR'
    short = k in ('Z', 'M', 'P', 'New', 'Old') or k.startswith('L')
    requested = 1600 if fine else 480 if timed else 240 if fast else 320 if short else 900
    degree = int(k[1]) if len(k) == 2 and k[1] in '123' else 3
    cap = (160000 if k == 'G' else 192000) if fine else 64000 if fast else 120000
    side = (480 if k == 'U' else 432) if fine else 336
    band = k in ('A', 'X', 'Y', 'Z', 'M', 'P', 'After', 'New') or k[:1] in ('N','L') and k != 'L0'
    one = k in ('Y', 'New', 'After')
    phases = t['vkPhases']
    actual = t['steps']
    checks = {'GPU45': band, 'GPU47': one, 'IM03': k == 'M', 'POLISH': k == 'P',
              'ADPLAY': k in REPLAY, 'BIG19': k in ('H', 'U'), 'ROI20': fine,
              'GPU02': not k.startswith('T'), 'GPU42': not fine and not fast,
              'GPU41': not fine and not fast, 'ANG04': not timed,
              'HD480': side == 480, 'HD432': side == 432}
    if (not {'ENC', 'DUMP', 'IM01', 'IM02', 'GROUP', 'SH'+str(degree)} <= flags
            or any((a in flags) != b for a, b in checks.items())
            or 'TRACE' in flags or 'OPTIMES' in flags
            or r['id'] != (folder/'ok').read_text().strip() or r['sh'] != degree or t['shDegree'] != degree
            or r['cameras'] != 40 or r['source'] != 't1798649000'+c or not t['pairViews']
            or t['viewPasses'] != 2*actual or t['requestedSteps'] != requested
            or not t['densityControl'] or not t['gpuDensity'] or not t['vkTrainComplete']
            or t['vkTrainFallback'] or t['vkTrainOverflow'] or t['vkSteps'] != actual
            or t['gpuEvents'] != len(t['vkGrowth']) or t['gpuEvents'] != 26+int(t['earlyStop'])
            or (not timed and (t['imScored'] != 40 or t['earlyStop'] or actual != requested))
            or (timed and (actual > 480 or t['stopMs'] != 8800))
            or t.get('bandAdam', False) != band or t.get('oneAdam', False) != one
            or t['liveLimit'] != cap or r['peak'] > cap or r['splats'] != t['numSplats']
            or r['steps'] != actual or not r['firstFrameMs'] >= r['totalMs']
            or [x['side'] for x in phases] != [84, 168, side]
            or [x['steps'] for x in phases] != [t['quarterSteps'], t['lowSteps']-t['quarterSteps'], actual-t['lowSteps']]
            or not math.isclose(sum(x['gpuMs'] for x in phases), t['vkTrainSegGpuMs'], abs_tol=.2)
            or t['highSide'] != side or t['imTargetBytes'] != 640*(84**2+168**2+side**2)
            or int(score['points']) != r['splats'] or int(score['firstMs']) != r['firstFrameMs']
            or read(folder/'scores.json')['sha256'] != hashlib.sha256((folder/'scene.ply').read_bytes()).hexdigest()):
        raise ValueError(f'Invalid experiment {folder}')
    row = dict(case=c, run=k, requested=requested, steps=actual, degree=degree, highSide=side,
               cap=cap, peak=r['peak'], points=r['splats'], high=actual-t['lowSteps'],
               ms84=phases[0]['gpuMs'], ms168=phases[1]['gpuMs'], msHigh=phases[2]['gpuMs'],
               gpuMs=t['vkTrainSegGpuMs'], densityMs=t['gpuDensityMs'], bufferBytes=t['vkAllocatedBytes'],
               firstMs=r['firstFrameMs'], fromRawMs=r['firstFrameMs']+r['reviewMs'],
               full=score['full'], face=score['face'], faceBad=score['faceBad'], diagnostic=int(k in REPLAY),
               warm=int(t.get('pipelineReused', False)), events=t['gpuEvents'], poseMs=r.get('preparedPoseMs'),
               guardPasses=t['imGuardPasses'], attenuated=t['imAttenuated'], depthViews=t['imDepthViews'],
               tint=int(t['vkTint']), tailStep=t['vkTailStep'], bandDiff=t.get('bandDiff',''),
               oneDiff=t.get('oneDiff',''), recipe=r['recipe'].split('_DUMP_INPUT')[0])
    return row, t

def detail_page(root, runs, boxes):
    high = rows(root/'detail480.csv')
    data = {}
    if len(high) != 45:
        raise ValueError('Expected 45 high-resolution scores')
    for c in CASES:
        frames = []
        for m, box in zip(read(root/c/'registration.json'), boxes[c], strict=True):
            i = m['frame']
            frames.append(dict(id=i, side=480, reference=f'ref480_{i}.png',
                               image=f'out480_{i}.png', box=[round(v*480/336) for v in box]))
        models = {}
        for k in ('G', 'H', 'U'):
            row, = [v for v in runs if v['case'] == c and v['run'] == k]
            models[k] = {q: row[q] for q in ['firstMs', 'fromRawMs', 'points']}
            for frame in frames:
                score, = [s for s in high if s['case'] == c and s['run'] == k and int(s['frame']) == frame['id']]
                if (int(score['trainSide']) != row['highSide'] or not (root/c/frame['reference']).is_file()
                        or not (root/c/k/frame['image']).is_file()):
                    raise ValueError(f'Bad high-resolution render {c}/{k}')
                frame[k] = [float(score[q]) for q in ('full', 'face')]
            for j, metric in enumerate(('full', 'face')):
                models[k][metric] = mean(f[k][j] for f in frames)
        data[c] = dict(frames=frames, runs=models)
    render_page(root/'compare480.html', {'精细档': ['G','H','U']}, NAMES, data, '精细档 · 480² 留出图对照')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--compare', action='store_true')
    parser.add_argument('--summary', action='store_true', help='Read published CSVs only')
    args = parser.parse_args()
    root = args.root
    if args.summary:
        results = rows(root/'runs.csv')
    else:
        results, frames, probes, raw, deltas = [], [], [], [], []
        summary = {(r['case'], r['run']): r for r in rows(root/'summary.csv')}
        values = rows(root/'per_view.csv')
        for c in CASES:
            ids = [r['frame'] for r in read(root/c/'registration.json')]
            for k in sorted(EXPECTED):
                row, t = collect(root/c/k, summary[c,k])
                v = [x for x in values if x['case'] == c and x['run'] == k]
                if ([int(x['frame']) for x in v] != ids or len(ids) != 5
                        or any(abs(mean(float(x[m]) for x in v)-float(row[m])) > .0001 for m in ['full','face'])):
                    raise ValueError(f'Invalid scores {c}/{k}')
                results.append(row)
                frames.extend(v)
                if k in REPLAY:
                    probes.extend(replay(t,c,k))
                    raw.extend(dict(case=c, run=k, **x) for x in t['adamReplay'])
                if k == 'V':
                    d = t['adamDeltas']
                    if len(d) != 10 or any(sum(x['words'] > 0 for x in d if x['kernel']==name+'B')
                                            != t[name+'Diff'] for name in ['band','one']):
                        raise ValueError(f'Invalid replay deltas {c}')
                    deltas.extend(dict(case=c, **x) for x in d)
        write(root/'runs.csv', results)
        write(root/'views.csv', frames)
        write(root/'replay.csv', probes)
        write(root/'raw_replay.csv', raw)
        write(root/'state_deltas.csv', deltas)
        if args.compare:
            boxes = read(BENCH/'face9050/face_boxes.json')
            render(root, GROUPS, NAMES, boxes, 'runs.csv', '归约、球谐与精细档 · 336² 留出图')
            detail_page(root, results, boxes)
    if len(results) != 3*len(EXPECTED):
        raise ValueError('Missing phone runs')
    print('run steps gpuMs firstMs fromRawMs full face')
    for key in sorted(EXPECTED):
        g = [r for r in results if r['run'] == key]
        if sorted(r['case'] for r in g) != list(CASES):
            raise ValueError(f'Missing scene {key}')
        print(key, *(round(mean(float(r[q]) for r in g),4)
                     for q in ['steps','gpuMs','firstMs','fromRawMs','full','face']))


if __name__ == '__main__':
    main()
