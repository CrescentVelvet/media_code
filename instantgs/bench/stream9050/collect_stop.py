"""Audit 600-step stop latency and preview counters. Only --plan prints launch recipes."""
import argparse
from pathlib import Path
from statistics import mean

from collect_stream import collect, read, render_comparison, save
from collect_visits import audit_pairs
from plan_trials import CASES, OPTIONS

FLAGS = {
    'A': '_MARK_SIGHT',
    'B': '_MARK_FASTSTOP_SIGHT',
    'N': '_MARK',
    'J': '_MARK_HEAD10',
    'K': '_MARK_ASYNCSEED',
    'L': '_MARK_ASYNCSEED_HEAD10',
    'V': '_MARK_ASYNCSEED_HEAD10_LAST40',
    'W': '_MARK_ASYNCSEED_HEAD10_LAST50',
    'P': '_MARK_FASTSTOP_SESSION_SIGHT',
    'Q': '_MARK_FASTSTOP_ASYNCSEED_HEAD10_LAST40_SESSION_SIGHT',
    'R': '_MARK_ASYNCSEED_HEAD10_LAST40_SEEDRANK',
    'D': '_MARK_ASYNCSEED_SEEDRANK',
    'Y': '_MARK_ASYNCSEED_HEAD10_LAST40_SESSION',
    'Z': '_MARK_ASYNCSEED_HEAD10_LAST40_SESSION_CLEANBG',
    'Y2': '_MARK_ASYNCSEED_HEAD10_LAST40_SESSION',
    'Z2': '_MARK_ASYNCSEED_HEAD10_LAST40_SESSION_CLEANBG',
}
TRIALS = {k: (600, '_ONLINE_REBASE_INJECT_VISIT25' + v) for k, v in FLAGS.items()}


def recipe(tag, case):
    return f'Q600{OPTIONS}{TRIALS[tag][1]}_DUMP_INPUT_CASE{case}'


def audit(root, tags, html):
    runs, views = collect(root, {k: TRIALS[k] for k in tags}, recipe)
    timeline, counts, batches = [], [], []
    for r in runs:
        case, tag = r['case'], r['run']
        folder = root/case/tag
        t = read(folder/'training.json')
        c = read(folder/'capture.json')
        ref = read(root/case/'B'/'training.json')['visitPairs']
        extra = FLAGS[tag]
        rate = int(extra.split('_LAST')[1][:2]) if '_LAST' in extra else 0
        hist, total = audit_pairs(t, 'L', ref, rate)
        for i in range(40):
            counts.append(dict(case=case, run=tag, camera=i, v84=hist[0][i], v168=hist[1][i],
                               v336=hist[2][i], total=total[i]))
        events = t['stream']
        for e in events:
            start = e.get('built', e['at'])
            assert start <= e['at']
            if '_ASYNCSEED' not in extra:
                assert start == e['at']
            batches.append(dict(case=case, run=tag, views=e['to'], startStep=start,
                                applyStep=e['at'], overlapSteps=e['at']-start, cpuMs=e.get('buildMs',''),
                                blockingMs=e['ms'], injected=e['injected']))
        begin, end, ps, pe, vs, ve, done, *seal = c['timeline']
        ready = seal[0] if seal else end
        stop = c['stop']
        assert c['finish'] <= begin <= end <= ready <= min(ps, vs)
        assert ps <= pe and vs <= ve and max(pe, ve) <= done <= stop+r['firstMs']
        assert not ('_SESSION' in extra and not seal)
        if tag in ('Y','Z','Y2','Z2'):
            assert len(seal)==2 and ready<=seal[1]<=done
        group = [v for v in views if v['case']==case and v['run']==tag]
        assert [x['render'] for x in group] == [40,41,42,43,44]
        assert all(t['vkPhases'][i]['gpuMs'] > 0 for i in range(3))
        timeline.append(dict(case=case, run=tag, firstMs=r['firstMs'], rawTailMs=begin-stop,
                             closeMs=end-begin, sealTailMs=ready-end,
                             linksDoneMs=seal[1]-stop if len(seal)==2 else '', poseStartMs=ps-stop,
                             encodeStartMs=vs-stop, poseMs=pe-ps, encodeMs=ve-vs,
                             overlapMs=max(0, min(pe,ve)-max(ps,vs)), bothMs=max(pe,ve)-stop,
                             afterBothMs=done-max(pe,ve), viewerMs=stop+r['firstMs']-done,
                             gpuTotalMs=t['vkTrainSegGpuMs'], initMs=t['vkTrainInitMs'],
                             gpuHighMs=t['vkPhases'][-1]['gpuMs'],
                             blockingMs=round(sum(e['ms'] for e in events), 3),
                             overlapSteps=sum(e['at']-e.get('built', e['at']) for e in events),
                             early=r['early84']+r['early168'], beforeFinal=r['beforeFinal'],
                             last8=mean(total[32:]), full=r['full'], face=r['face'],
                             lateFull=round(mean(v['full'] for v in group[3:]), 6),
                             lateFace=round(mean(v['face'] for v in group[3:]), 6), fps=r['fps']))
    for name, rows in [('timeline',timeline), ('visits',counts), ('batches',batches)]:
        save(root/(name+'.csv'), rows)
    if html:
        names = dict(GT='留出原图', A='完整关闭 + 取景', B='快速停拍 + 取景',
                     N='12 帧同步', K='12 帧异步', J='10 帧同步', L='10 帧异步',
                     V='到齐后 40%', W='到齐后 50%', P='控制器基准 + 取景', Q='控制器优化 + 取景',
                     D='12 帧异步预排序', R='10 帧补偿预排序',
                     Y='等待清理', Z='并行清理', Y2='等待清理复测', Z2='并行清理复测')
        groups = {'停拍与控制器': ['A','B','P','Q'], '开训与并行': ['N','K','J','L'],
                  '末段补偿': ['N','L','V','W'], '补点预排序': ['K','D','V','R'],
                  '临时文件与估姿': ['P','Q','Y','Z'], '交换顺序复测': ['Y','Z','Y2','Z2']}
        render_comparison(root, groups, names, '停拍并行 · 600 步三组人像')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, nargs='?')
    p.add_argument('--compare', action='store_true')
    p.add_argument('--plan', action='store_true', help='Print only. A/B/P/Q use live preview.')
    p.add_argument('--tags', nargs='+', choices=TRIALS)
    args = p.parse_args()
    tags = args.tags or list(TRIALS)
    if args.plan:
        for case in CASES:
            print(case, *(k+':'+recipe(k, case) for k in tags))
    elif not args.root or (args.compare and set(tags) != set(TRIALS)):
        p.error('Specify the run root. Comparison requires the full trial set.')
    else:
        audit(args.root, tags, args.compare)
