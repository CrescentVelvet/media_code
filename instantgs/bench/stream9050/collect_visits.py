"""Audit actual pair selections and compare visits to the original 600-step schedule."""
import argparse
from pathlib import Path
from statistics import mean

from collect_stream import collect, read, render_comparison, save
from plan_trials import CASES, OPTIONS

# Label -> fraction in the first two stages, high-res fraction, protected mid-stage.
MODES = {
    'B': (0, 0, False),
    'L': (25, 0, False),
    'M': (50, 0, False),
    'H': (50, 25, False),
    'T': (0, 50, False),
    'E': (25, 12, False),
    'C': (0, 0, True),
    'D': (0, 25, True),
    'P': (0, 0, False),
    'Q': (25, 0, False),
    'R': (25, 0, False),
}


def flags(tag):
    low, high, mid = MODES[tag]
    return ('_ONLINE_REBASE_INJECT' + ('_CATCHUP' if mid else '')
            + (f'_VISIT{low}' if low else '') + (f'_HVIS{high}' if high else '')
            + ('_SIGHT' if tag in ('P', 'Q') else '') + ('_SESSION' if tag=='R' else ''))


def recipe(tag, case):
    return f'Q600{OPTIONS}{flags(tag)}_DUMP_INPUT_CASE{case}'


GROWTH_STEPS = (60,84,108,120,132,150,156,180,204,228,240,252,270,276,300,324,348,
                360,372,390,396,420,444,450,510,600)


def audit_pairs(t, tag, reference, final_rate=0, *, growth_steps=GROWTH_STEPS):
    low, high, mid = MODES[tag]
    assert (t['visitRate'], t.get('highVisitRate', 0), bool(t.get('catchUp'))) == (low, high, mid)
    assert [g['step'] for g in t['vkGrowth']] == list(growth_steps)
    pairs = t['visitPairs']
    assert len(pairs) == 1200
    # The last two sweeps are protected even when the earlier high-res
    # observations are changed. This preserves the quality readback schedule.
    cut = 1120 if high else 960
    assert pairs[cut:] == reference[cut:]
    hist = [[0]*40 for _ in range(3)]
    total = [0]*40
    stream = t['stream']
    assert t.get('finalRate', 0) == final_rate
    credit = 0
    for k in range(600):
        n = next((e['from'] for e in stream if k < e['at']), 40)
        a, b = pairs[2*k:2*k+2]
        assert a != b and 0 <= a < n and 0 <= b < n
        if k < 480:
            credit += 2*(final_rate if n == 40 and final_rate else low)
        if credit >= 100:
            credit -= 100
            assert total[b] == min(total[i] for i in range(n) if i != a)
        for i in (a, b):
            hist[0 if k < 300 else 1 if k < 480 else 2][i] += 1
            total[i] += 1
    assert total == t['visitCounts'] and sum(total) == 1200
    assert min(hist[2]) >= 4
    for start in range(cut, 1200, 40):
        assert sorted(pairs[start:start+40]) == list(range(40))
    return hist, total


def audit(root, tags, html):
    trials = {tag: (600, flags(tag)) for tag in tags}
    runs, views = collect(root, trials, recipe)
    counts, results = [], []
    for r in runs:
        c, tag = r['case'], r['run']
        t = read(root/c/tag/'training.json')
        ref = read(root/c/'B'/'training.json')['visitPairs']
        hist, total = audit_pairs(t, tag, ref)
        for i in range(40):
            counts.append(dict(case=c, run=tag, camera=i, v84=hist[0][i], v168=hist[1][i],
                               v336=hist[2][i], total=total[i]))
        v = [x for x in views if x['case']==c and x['run']==tag]
        assert [x['render'] for x in v] == [40,41,42,43,44]
        for row, region in zip(v, read(root/c/tag/'regions.json'), strict=True):
            assert row['frame'] == region['frame']
            row.update(other=round(region['other'],6), faceArea=round(region['faceArea'],8))
        # Fixed before benchmarking. Frame IDs differ between the three clips.
        metrics = {name+key.title(): round(mean(x[key] for x in rows), 6)
                   for name, rows in [('first',v[:2]),('late',v[3:])] for key in ('full','face')}
        results.append(dict(case=c, run=tag, seconds=r['firstMs']/1000, full=r['full'], face=r['face'],
                            **metrics, first12=round(mean(total[:12]),4), last8=mean(total[32:]),
                            minHigh=min(hist[2]), maxHigh=max(hist[2]), fps=r['fps']))
    save(root/'views.csv', views)
    save(root/'visits.csv', counts)
    save(root/'quality.csv', results)
    if html:
        names = dict(GT='留出原图', B='原调度', L='低中 25%', M='低中 50%', H='50% + 高清 25%',
                     E='25% + 高清 12%', T='仅高清 50%', C='仅中段保护', D='中段保护 + 高清 25%',
                     P='原调度 + 取景', Q='低中 25% + 取景', R='控制器 25%')
        groups = {'取景与回放': ['B','L','P','Q'], '动态比例': ['B','L','M','H'],
                  '中段与高清': ['B','C','D','T'], '高清补偿': ['B','L','E','H'],
                  '拍摄控制器复测': ['B','L','Q','R']}
        render_comparison(root, groups, names, '边拍边算 · 600 步视角分配')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, nargs='?')
    p.add_argument('--compare', action='store_true')
    p.add_argument('--plan', action='store_true', help='Print recipes only. P/Q use a live camera preview.')
    p.add_argument('--tags', nargs='+', choices=MODES)
    args = p.parse_args()
    tags = args.tags or list(MODES)
    if args.plan:
        for tag in tags:
            for case in CASES:
                print(tag, case, recipe(tag, case))
    elif not args.root or (args.compare and args.tags):
        p.error('Specify the results root. HTML requires the full trial set.')
    else:
        audit(args.root, tags, args.compare)
