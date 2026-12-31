"""Join the phone's 336px backward probes to the fixed portrait hold-outs."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'hdstage'))
from collect_hdstage import audit, read, read_runs, write


def weighted(hist):
    return sum(i * n for i, n in enumerate(hist))


def quantile(hist, ratio):
    target = sum(hist) * ratio
    for i, n in enumerate(hist):
        target -= n
        if target <= 0:
            return i
    raise ValueError('Invalid histogram')


def snapshot(tag, data):
    px, lanes, depth, writers = (data[k] for k in ['pixels', 'lanes', 'depth', 'writers'])
    eyes, private = data['eyes'], data['privatePairs']
    pairs = sum(px[1:])
    atomic, targets = weighted(writers), sum(writers[1:])
    hits, lane_hits = weighted(px), weighted(lanes)
    if not (list(map(len, [px, lanes, depth, writers])) == [65, 33, 257, 26]
            and sum(depth) == 336**2 * eyes and eyes > 0
            and pairs == sum(lanes[1:]) == private + atomic
            and px[0] == lanes[0] and hits >= weighted(depth)
            and (depth[-1] or hits == weighted(depth))
            and 0 < data['pairedHits'] <= hits - lane_hits <= 32 * data['pairedHits']
            and 0 <= data['repeats8'] <= data['repeats32'] <= atomic - targets):
        raise ValueError(f'Inconsistent mask/slot snapshot {tag}')
    return dict(**tag, eyes=eyes, entries=sum(px), pairs=pairs, hits=hits, laneHits=lane_hits,
                paired=data['pairedHits'], private=private, atomic=atomic, targets=targets,
                excess=atomic-targets, repeats8=data['repeats8'], repeats32=data['repeats32'],
                medianDepth=quantile(depth, .5), p95Depth=quantile(depth, .95),
                medianWriters=quantile([0]+writers[1:], .5), p95Writers=quantile([0]+writers[1:], .95),
                **{f'le{i}': sum(px[1:1+i]) for i in [1, 2, 4, 8, 16, 32]})


def collect(root, score):
    t = read(root/score['case']/score['run']/'training.json')
    flags = set(read(root/score['case']/score['run']/'record.json')['recipe'].split('_'))
    modes = ['BPX3', 'BPAT', 'GPU16', 'GPU17', 'GPU18', 'GPU19', 'GPU20', 'GPU21']
    selected = [i for i, name in enumerate(modes, 10) if name in flags]
    back = selected[0] if selected else 5
    row = audit(root, score, back=back)
    high = t['vkPhases'][2]
    slots = next((n for n in (2, 5, 6, 8) if f'SLOT{n}' in flags), 4)
    if not ({'GPU06', 'VEC2', 'GPU10', 'GPU14'} <= flags and len(selected) <= 1
            and t['gpuHighSlots'] == (0 if slots == 4 else slots)
            and ('BPSTAT' in flags) == ('backwardStats' in t)):
        raise ValueError(f"Unexpected kernel for {score['case']}/{score['run']}")
    trace = high['samples'] > 0
    shared = high['writes'] - high.get('privateWrites', 0)
    if trace and not (0 < shared < high['writes'] <= high['backwards'] <= high['entries']):
        raise ValueError('Invalid trace counters')
    row.update(kernel=back, slots=slots, entries=high['entries'] if trace else '',
               writes=high['writes'] if trace else '', private=high.get('privateWrites', ''),
               shared=shared if trace else '',
               atomicAdds=9 * shared * (3 if back == 11 else 1) if trace else '')
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--compare', action='store_true')
    args = parser.parse_args()
    root = args.root
    rows, views = read_runs(root, collect)
    snapshots, bins = [], []
    for row in rows:
        tag = dict(case=row['case'], run=row['run'])
        data = read(root/tag['case']/tag['run']/'training.json').get('backwardStats')
        if data:
            snapshots.append(snapshot(tag, data))
            for key in ['pixels', 'lanes', 'depth', 'writers']:
                bins.extend(dict(**tag, metric=key, bin=i, count=n) for i, n in enumerate(data[key]))
    if not snapshots:
        raise ValueError('No diagnostic snapshot')
    for name, results in [('backward', rows), ('views', views), ('samples', snapshots), ('histograms', bins)]:
        write(root/(name+'.csv'), results)
    if args.compare:
        comparison(root)


def comparison(root):
    from compare_balanced import render
    boxes = read(Path(__file__).resolve().parents[1]/'face9050/face_boxes.json')
    groups = {
        '320 步 · 四槽与五槽': ['Last', 'V2', 'R', 'V'],
        '900 步 · 四槽与五槽': ['Last9', 'G9', 'B9', 'Last'],
        '梯度槽数量': ['R', 'V', 'W', 'E'],
        '写回并行': ['Base', 'S', 'C', 'M'],
        '任务与归约': ['Base2', 'L', 'Y', 'Q'],
        '九路并行与六槽': ['R', 'P', 'W', 'J6'],
        '压力测试 · 含采样开销': ['T0', 'X', 'A', 'T1'],
    }
    names = dict(GT='参考图', Base='基线', S='交错派发', C='九路并行', M='混合槽',
                 Base2='基线', L='索引预读', Y='原生归约', Q='四子组', T0='基线一',
                 X='三倍交换', A='三倍原子加', T1='基线二', R='四槽初测', P='九路并行复测',
                 V='五槽初测', W='六槽', E='八槽', J6='九路并行 + 六槽',
                 Last='四槽 · 320 步', V2='五槽 · 320 步', B9='四槽初测 · 900 步',
                 Last9='四槽 · 900 步', G9='五槽 · 900 步')
    render(root, groups, names, boxes, 'backward.csv')


if __name__ == '__main__':
    main()
