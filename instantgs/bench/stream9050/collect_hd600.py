"""Audit 600-step paired mobile training, adaptive tail budgets and HD operator times."""
import argparse
from collections import Counter
from pathlib import Path
import re
from statistics import mean

from collect_stream import collect, read, render_comparison, save
from collect_visits import GROWTH_STEPS, audit_pairs
from plan_trials import CASES, OPTIONS

BASE = '_ONLINE_REBASE_INJECT_VISIT25_MARK_ASYNCSEED_HEAD10_LAST40_SESSION_CLEANBG'
FLAGS = {
    'B': '',
    'T': '_OPTIMES',
    'F': '_GPU80',
    'TF': '_GPU80_OPTIMES',
    'L': '_GPU80_GATE12',
    'M': '_GPU80_GATE24',
    'H': '_GPU80_GATE40',
    'G': '_GPU80_GATE08',
    'D': '_GPU80_GATE08_DEBT20',
    'E': '_GPU80_GATE08_DEBT24',
    'C': '_GPU80_GATE08_DEBT20_COVER22',
    'R': '_GPU80_DEBT20_COVER22',
    'S': '_GPU80_GATE06_DEBT20_COVER22',
    'U': '_GPU80_GATE06_TRCUT24_DEBT20_COVER22',
    'I': '_GPU80_GATE12_DEBT20_COVER22',
    'X': '_GPU80_GATE12_TRCUT03_DEBT20_COVER22',
    'Y': '_GPU80_GATE20_TRCUT03_DEBT20_COVER22',
    'A': '_GPU80_GATE12_TRCUT03_DEBT12_COVER20',
    'C2': '_GPU80_GATE08_DEBT20_COVER22',
    'P': '_FASTSTOP_SIGHT',
    'Q': '_GPU80_GATE12_TRCUT03_DEBT12_COVER20_FASTSTOP_SIGHT',
    'N': '_GPU80_DEBT12_COVER18',
    'J': '_GPU80_DEBT14_COVER17',
    'F2': '_GPU80',
    'B2': '',
    'N2': '_GPU80_DEBT12_COVER18',
    'J2': '_GPU80_DEBT14_COVER17',
}


def recipe(tag, case):
    return f'Q600{OPTIONS}{BASE}{FLAGS[tag]}_DUMP_INPUT_CASE{case}'


def check_schedule(t, ref, flags, *, quarter=300, growth_steps=GROWTH_STEPS):
    for field, key in [('visibilityGate','GATE'), ('transGate','TRCUT'),
                       ('debtGoal','DEBT'), ('coverGoal','COVER')]:
        found = re.search('_'+key+r'(\d\d)', flags)
        assert t.get(field,0) == (int(found[1]) if found else 0)
    assert bool(t.get('gpuWeave')) == ('_GPU80' in flags)
    pairs, start = t['visitPairs'], t['beforeFinal']
    assert len(pairs) == 1200 and start <= 480
    # Reconstruct the unmodified VISIT25 / LAST40 forecast. Audit the
    # least-visited selections before checking the actual transfers.
    baseline = pairs[:2*start]+t['forecast'] if t.get('debtGoal') else pairs
    counts = [baseline.count(i) for i in range(40)]
    audit_pairs(dict(t,visitPairs=baseline,visitCounts=counts), 'L', ref, 40, growth_steps=growth_steps)
    assert pairs[1120:] == ref[1120:]
    hist = [[0]*40 for _ in range(3)]
    edits = Counter()
    for k in range(600):
        a,b = pairs[2*k:2*k+2]
        n = next((e['from'] for e in t['stream'] if k<e['at']),40)
        assert 0<=a<n and 0<=b<n and a!=b
        stage = 0 if k<quarter else 1 if k<480 else 2
        for i in (a,b):
            hist[stage][i] += 1
        changed = [(x,y) for x,y in zip(baseline[2*k:2*k+2],(a,b)) if x!=y]
        if changed:
            assert max(start,quarter)<=k<560 and len(changed)==1
            donor, receiver = changed[0]
            cut = 32 if stage==1 else 24
            assert donor < cut <= receiver
            if k>start:
                assert receiver not in pairs[2*k-2:2*k]
            assert receiver not in pairs[2*k+2:2*k+4]
            edits[stage] += 1
    # Recompute the deficits at each resolution boundary. A transfer
    # should never raise a receiver past its target or exhaust the donor.
    for begin, end, cut, reserve, target in [
            (max(start,quarter),480,32,1,t.get('debtGoal',0)), (480,560,24,2,t.get('coverGoal',0))]:
        original = Counter(baseline[2*begin:2*end])
        assigned = Counter(pairs[2*begin:2*end])
        for i in range(40):
            delta = assigned[i]-original[i]
            if i<cut:
                assert min(original[i],reserve) <= assigned[i] <= original[i]
            else:
                projected = pairs[:2*begin].count(i)+baseline[2*begin:].count(i)
                assert 0<=delta<=max(0,target-projected)
    assert (edits[1],edits[2]) == (t.get('midTransfers',0),t.get('highTransfers',0))
    assert min(hist[2])>=4 and max(hist[2])<=8
    if not t.get('coverGoal'):
        assert hist[2]==[6]*40
    total = [sum(x) for x in zip(*hist)]
    assert total == t['visitCounts'] and sum(total)==1200
    return hist, counts, total


def audit(root, tags, html):
    runs, views = collect(root, {k: (600, BASE+FLAGS[k]) for k in tags}, recipe)
    counts, results, ops = [], [], []
    for case in CASES:
        assert len({r['rgbSha256'] for r in runs if r['case']==case}) == 1
    for r in runs:
        c, tag = r['case'], r['run']
        folder = root/c/tag
        t = read(folder/'training.json')
        ref = read(root/c/'B'/'training.json')['visitPairs']
        hist, expected, actual = check_schedule(t, ref, FLAGS[tag])
        for i in range(40):
            counts.append(dict(case=c, run=tag, camera=i, v84=hist[0][i], v168=hist[1][i],
                               v336=hist[2][i], projected=expected[i], total=actual[i]))
        group = [v for v in views if v['case']==c and v['run']==tag]
        assert [x['render'] for x in group] == [40,41,42,43,44]
        phases = t['vkPhases']
        assert t['highSide']==336 and all(x['gpuMs']>0 for x in phases)
        for phase in phases:
            timers = phase.get('operators',{})
            assert bool(timers) == ('_OPTIMES' in FLAGS[tag])
            if timers and phase['side']==336:
                assert timers['backward_weave' if t.get('gpuWeave') else 'backward_fold']['calls']==140
                assert timers['one_b']['calls']==120 and timers['quality']['calls']==40
            for name, op in timers.items():
                ops.append(dict(case=c, run=tag, side=phase['side'], op=name, **op))
        results.append(dict(case=c, run=tag, seconds=r['firstMs']/1000, full=r['full'], face=r['face'],
                            lateFull=round(mean(v['full'] for v in group[-2:]),6),
                            lateFace=round(mean(v['face'] for v in group[-2:]),6),
                            face4=group[3]['face'], face5=group[4]['face'],
                            gpu84=phases[0]['gpuMs'], gpu168=phases[1]['gpuMs'], gpu336=phases[2]['gpuMs'],
                            initMs=t['vkTrainInitMs'], beforeFinal=r['beforeFinal'], remaining=480-r['beforeFinal'],
                            midEdits=t.get('midTransfers',0), highEdits=t.get('highTransfers',0),
                            last16=mean(actual[24:]), last8=mean(actual[32:]), fps=r['fps']))
    for name, data in [('quality',results), ('visits',counts), ('operators',ops)]:
        if data:
            save(root/(name+'.csv'), data)
    if html:
        names = dict(GT='留出原图', B='本轮基线', T='基线计时', F='归约合并', TF='归约计时',
                     G='阈值 0.008', L='阈值 0.012', M='阈值 0.024', H='阈值 0.040',
                     D='补至 20 次', E='补至 24 次', C='高清补偿 0.008', I='高清补偿 0.012',
                     S='高清补偿 0.006', R='高清补偿原阈值', U='透射率 0.024',
                     X='0.012 和 0.003', Y='0.020 和 0.003', A='补偿 12 / 20', C2='高清补偿复测',
                     P='基线 + 取景', Q='A + 取景', N='补偿 12 / 18', J='补偿 14 / 17',
                     F2='归约复测',
                     B2='基线复测', J2='14 / 17 复测', N2='12 / 18 复测')
        groups = {'原阈值补偿': ['B','F2','N','J'], '换序复测': ['B2','F','N2','J2'],
                  '同包取景': ['B','F','P','Q'], '可见性': ['F','G','L','M'],
                  '末 8 张与末 16 张': ['G','D','E','C'], '高清补偿': ['R','S','C','I'],
                  '透射率与激进阈值': ['S','U','M','H'], '热启动与透射率': ['C','C2','X','Y'],
                  '补偿强度': ['F','I','X','A'], '算子计时': ['B','T','F','TF']}
        render_comparison(root, groups, names, '高清训练和末段访问缺口 · 600 步三组人像')
        # Open on the requested late portrait and show late face quality.
        page = root/'compare.html'
        text = page.read_text(encoding='utf8')
        edits = [
            ('let frame=4;', "cases.value='037';let frame=3;"),
            ('以及同一区域放大图。', '以及同一区域放大图。默认显示 037 第 195 帧，下一帧为 252。'),
            ('<th>高斯数</th>', '<th>后两帧人脸 dB</th><th>高斯数</th>'),
            ('s.face.toFixed(3),s.points', 's.face.toFixed(3),((d.frames[3][k][1]+d.frames[4][k][1])/2).toFixed(3),s.points'),
        ]
        for old, new in edits:
            if text.count(old)!=1:
                raise ValueError(f'Unexpected viewer template: {old}')
            text=text.replace(old,new)
        page.write_text(text, encoding='utf8', newline='\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path, nargs='?')
    p.add_argument('--compare', action='store_true')
    p.add_argument('--plan', action='store_true', help='Print only. P/Q use live preview.')
    p.add_argument('--tags', nargs='+', choices=FLAGS)
    args = p.parse_args()
    tags = args.tags or list(FLAGS)
    if args.plan:
        for case in CASES:
            print(case, *(k+':'+recipe(k, case) for k in tags))
    elif not args.root or (args.compare and set(tags)!=set(FLAGS)):
        p.error('Specify the run root. Comparison requires the full trial set.')
    else:
        audit(args.root, tags, args.compare)
