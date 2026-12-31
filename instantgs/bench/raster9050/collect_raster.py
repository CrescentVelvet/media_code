"""Join Vulkan full-segment counters, paired timings and fixed holdout scores."""
import argparse
import math
from pathlib import Path
from statistics import mean
import sys

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH/'hdstage'))
from collect_hdstage import collect, read, read_runs, write
from compare_balanced import render

CASES = ('004', '034', '037')
TRACE = {'P', 'P9', 'S', 'F', 'T'}
PAIRS = [('B', 'J'), ('B', 'A'), ('R', 'U'), ('Ref', 'Last'), ('B9', 'Last9'),
         ('Ref2', 'V2'), ('B92', 'V92'), ('Lo', 'Hi'), ('L0', 'H0'), ('L0', 'Guard')]
TIMES = ['ms84', 'ms168', 'msHigh', 'gpuMs', 'firstMs', 'fromRawMs']
GROUPS = {
    '均衡 · 两档对照': ['Ref', 'Last', 'B9', 'Last9'],
    '均衡 · 换序复测': ['Ref2', 'V2', 'B92', 'V92'],
    '逐项 · 短列表与前向': ['B', 'J', 'A'],
    '逐项 · 独立归并': ['R', 'U'],
    '精细 · 默认和人像优化': ['L0', 'H0', 'Lo', 'Hi'],
    '精细 · 仅限制大高斯': ['L0', 'H0', 'Guard'],
    '均衡 · 正式预热': ['Ship', 'Ship9'],
}
LABELS = dict(GT='留出参考图', Ref='320 原版', Last='320 组合', B9='900 原版', Last9='900 组合',
              Ref2='320 原版复测', V2='320 组合复测', B92='900 原版复测', V92='900 组合复测',
              B='同包原版', J='GPU-40', A='GPU-41', R='同包原版', U='GPU-42',
              Lo='人像 336²', Hi='人像 432²', L0='精细 336²', H0='精细 432²',
              Guard='432² + 限轴', Ship='320 正式预热', Ship9='900 正式预热')


def verify(root, score):
    row = collect(root, score)
    case, key, steps = row['case'], row['run'], row['steps']
    t = read(root/case/key/'training.json')
    flags = set(row['recipe'].split('_'))
    fine = key in ('L0', 'H0', 'Lo', 'Hi', 'Guard')
    detail = key in ('Hi', 'H0', 'Guard')
    combo = key in ('Last', 'Last9', 'V2', 'V92', 'Ship', 'Ship9')
    short = key in ('Ref', 'Last', 'Ref2', 'V2', 'P', 'Ship')
    side = 432 if detail else 336
    phases = t['vkPhases']
    expected = [800, t['lowSteps']-800, 1600-t['lowSteps']] if fine else (
        [134, 115, 71] if short else [450, 270, 180])
    options = {'GPU40': key in ('S', 'J'), 'GPU41': combo or key in ('F', 'A'),
               'GPU42': combo or key in ('T', 'U'), 'HD432': detail, 'OPTIMES': key in TRACE,
               'ROI20': key in ('Hi', 'Lo'), 'BIG16': fine, 'RAMP': fine, 'AVIEW': fine,
               'ASCALE': fine, 'AREL': fine, 'PRIME': not fine, 'LEAD': not fine,
               'ANG04': key not in ('L0', 'H0')}
    if (any((k in flags) != v for k, v in options.items()) or 'TRACE' in flags or
            not {'ENC', 'IM01', 'IM02', 'GPU02', 'GPU04', 'GPU05', 'VEC2', 'GPU07'} <= flags
            or steps != sum(expected) or t['gpuHighBackward'] != (5 if fine else 24)
            or t['gpuHighSort'] != (1 if fine else 3) or t['vkJoint'] != (168 if options['GPU40'] else 0)
            or bool(t.get('gpuMaskLast')) != options['GPU41'] or bool(t.get('gpuMidAll')) != options['GPU42']
            or bool(t.get('scaleLimited')) != options['ANG04'] or bool(t.get('faceViews')) != options['ROI20']
            or t.get('highSide', 336) != side or t['imTargetBytes'] != 40*16*(84**2+168**2+side**2)
            or not t['pairViews'] or not t['densityControl'] or not t['imPacked']
            or row['cap'] != (160000 if fine else 120000) or not row['prepPoseMs']
            or (not fine and (not row['pipelineHit'] or t['gpuLowBackward'] != 3 or t['gpuMidBackward'] != 3))
            or [p['side'] for p in phases] != [84, 168, side] or [p['steps'] for p in phases] != expected
            or not math.isclose(sum(p['gpuMs'] for p in phases), row['gpuMs'], abs_tol=.2)
            or any(('operators' in p) != (key in TRACE) or p['samples'] for p in phases)):
        raise ValueError(f'Invalid measurement {case} {key}')
    row.update(highSide=side, bufferBytes=t['vkAllocatedBytes'], diagnostic=int(key in TRACE),
               ms84=phases[0]['gpuMs'], ms168=phases[1]['gpuMs'], msHigh=phases[2]['gpuMs'],
               traceSamples=0, densityMs=t['gpuDensityMs'], limited=t.get('scaleLimited', 0),
               detections=t.get('faceViews', 0))
    # The shared 336px audit prints these fields. Keep 432px out of its 336px column.
    ops = phases[2].get('operators', {})
    row.update(ms336='' if detail else row['msHigh'], sortMs=ops.get('sort_rank', {}).get('ms', ''),
               backwardMs=ops.get('backward_fold', {}).get('ms', ''),
               reduceAndUpdateMs=ops['compact_a']['ms']+ops['planes_b']['ms'] if ops else '')
    return row


def operators(root, row):
    case, key = row['case'], row['run']
    for p in read(root/case/key/'training.json')['vkPhases']:
        side, steps, ops = p['side'], p['steps'], p['operators']
        high = side == 336
        update = 'planes_b' if high else 'compact_b'
        forward = ('mask_last' if key == 'F' else 'forward_light') if high else (
            'forward_joint' if side == 168 and key == 'S' else 'forward_wave')
        expected = {'clear_counts', 'group_project', 'prefix', 'bin_fill', 'sort_rank', forward,
                    'affine_ssim', 'affine_loss', 'reduce_mse', 'backward_fold', 'compact_a', update}
        if high:
            expected.add('quality')
        if set(ops) != expected:
            raise ValueError(f'Unexpected kernels {case} {key} {side}')
        total = 0
        for name, v in ops.items():
            # Dual dispatches share one interval. Last 20 steps score two eyes serially.
            calls = steps if not high or name in ('compact_a', update) else 40 if name == 'quality' else steps+20
            if v['calls'] != calls or not 0 < v['ms'] < p['gpuMs']:
                raise ValueError(f'Invalid interval count/time {case} {key} {name}')
            total += v['ms']
            yield dict(case=case, run=key, side=side, steps=steps, kernel=name, **v)
        if total > p['gpuMs']+.1:
            raise ValueError(f'Invalid accumulated time {case} {key} {side}')


def paired(rows, views):
    index = {(r['case'], r['run']): r for r in rows}
    changes = []
    for a, b in PAIRS:
        for c in CASES:
            left, right = index[c, a], index[c, b]
            base = right['recipe']
            for opt in ('_GPU40', '_GPU41', '_GPU42', '_HD432'):
                base = base.replace(opt, '')
            if b == 'Guard':
                base = base.replace('_ANG04', '')
            if left['recipe'] != base or int(left['diagnostic']) or int(right['diagnostic']):
                raise ValueError(f'Unmatched recipes {c} {a}/{b}')
            d = dict(case=c, baseline=a, candidate=b, steps=left['steps'])
            for k in TIMES:
                d[k+'Saved'] = round(float(left[k])-float(right[k]), 4)
            for k in ('full', 'face'):
                def frame_scores(run):
                    return {int(v['frame']): float(v[k]) for v in views if v['case'] == c and v['run'] == run}
                x, y = frame_scores(a), frame_scores(b)
                if len(x) != 5 or x.keys() != y.keys():
                    raise ValueError(f'Unmatched holdouts {c} {a}/{b}')
                delta = {f: y[f]-x[f] for f in x}
                d[k+'Delta'] = round(mean(delta.values()), 7)
                d[k+'WorstFrame'] = min(delta, key=delta.get)
                d[k+'WorstDelta'] = round(min(delta.values()), 7)
            changes.append(d)
    return changes


def compare_detail(root, rows, boxes):
    import csv
    from compare_balanced import render_page
    with (root/'detail432.csv').open(encoding='utf8') as f:
        scores = list(csv.DictReader(f))
    if len(scores) != 75:
        raise ValueError('Expected 75 detail renders')
    groups = {'人像优化与普通精细': ['L0', 'Guard', 'Lo', 'Hi'],
              '单独提高分辨率与限轴': ['L0', 'H0', 'Guard']}
    names = {k: LABELS[k] for k in ('GT', 'L0', 'Guard', 'Lo', 'Hi', 'H0')}
    data = {}
    for c in CASES:
        frames = []
        for reg, rect in zip(read(root/c/'registration.json'), boxes[c], strict=True):
            i = reg['frame']
            frames.append(dict(id=i, box=[round(x*432/336) for x in rect], side=432,
                               reference=f'ref432_{i}.png', image=f'out432_{i}.png'))
        runs = {}
        for k in list(names)[1:]:
            row, = [x for x in rows if x['run'] == k and x['case'] == c]
            runs[k] = {s: row[s] for s in ['firstMs', 'fromRawMs', 'points']}
            for frame in frames:
                score, = [x for x in scores if x['run'] == k and x['case'] == c and int(x['frame']) == frame['id']]
                if (int(score['trainSide']) != row['highSide'] or not (root/c/frame['reference']).is_file()
                        or not (root/c/k/frame['image']).is_file()):
                    raise ValueError(f'Invalid 432px model {c}/{k}')
                frame[k] = [float(score[a]) for a in ('full', 'face')]
            for j, metric in enumerate(('full', 'face')):
                runs[k][metric] = mean(f[k][j] for f in frames)
        data[c] = dict(frames=frames, runs=runs)
    render_page(root/'compare432.html', groups, names, data, '精细档 · 432² 留出图对照')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--compare', action='store_true')
    args = p.parse_args()
    root = args.root
    rows, views = read_runs(root, verify)
    expected = TRACE | {'Ship', 'Ship9'} | {key for pair in PAIRS for key in pair}
    if {r['run'] for r in rows} != expected or len(rows) != 3*len(expected):
        raise ValueError('Incomplete experiment')
    for c in CASES:
        order = sorted((r['run'] for r in rows if r['case'] == c),
                       key=lambda k: (root/c/k/'ok').read_text().strip())
        for first, second in [(('Ref', 'Last'), ('Ref2', 'V2')), (('B9', 'Last9'), ('B92', 'V92'))]:
            def before(a, b):
                return order.index(a) < order.index(b)
            if before(*first) == before(*second):
                raise ValueError(f'Missing order reversal for {c} {first}')
    ops = [v for r in rows if r['diagnostic'] for v in operators(root, r)]
    changes = paired(rows, views)
    write(root/'operators.csv', ops)
    for r in rows:
        for k in ('ms336', 'sortMs', 'backwardMs', 'reduceAndUpdateMs', 'traceSamples'):
            del r[k]
    write(root/'runs.csv', rows)
    write(root/'views.csv', views)
    write(root/'deltas.csv', changes)
    if args.compare:
        boxes = read(BENCH/'face9050/face_boxes.json')
        render(root, GROUPS, LABELS, boxes, 'runs.csv', '均衡与精细 · 336² 留出图对照')
        compare_detail(root, rows, boxes)


if __name__ == '__main__':
    main()
