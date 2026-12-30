"""Generate a local side-by-side portrait report from the saved 336px renders."""
import argparse
import csv
import json
from pathlib import Path

TEMPLATE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>InstantGS · 人像插值复核</title>
<style>
body{margin:2.5vw auto;width:95%;max-width:1800px;color:#e2ebef;background:#10191e;font:16px/1.6 system-ui,sans-serif}
h1{font-size:26px;margin:0}p,small{color:#a6b9c3}button,select{padding:8px 13px;background:#20323a;color:inherit;border:1px solid #405860;border-radius:6px;font:inherit;cursor:pointer}
button.on{background:#8ae0c6;color:#0d3030}#tools{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:18px 0}
#grid{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;overflow:auto}figure{margin:0;min-width:178px}img{width:100%;display:block;cursor:zoom-in}b{display:block;padding:5px 0}
figcaption{font-variant-numeric:tabular-nums;color:#a6b9c3;font-size:14px}strong{color:#92e2c9}
dialog{background:#10191e;color:inherit;border:1px solid #405860;padding:10px;max-width:94vw}
dialog div{display:flex;gap:8px}dialog img{width:min(44vw,75vh,672px);cursor:zoom-out}
</style>
<h1>InstantGS Studio　人像插值复核</h1>
<p>麒麟 9050 · 每组 40 张训练图，5 张独立插值图 · 336 × 336 全图，SH3。点图放大，与原图并排查看。点击大图关闭。</p>
<div id="tools"><select id="cases"></select><span>留出视角</span></div>
<div id="grid"></div>
<p>每列第一行是当前帧的 PSNR 与 SSIM，第二行是同组 5 帧均值。时间从开始重建计至手机首帧，包含测试输入导出。帧序号按去重后时间戳从 0 开始。微动会影响图像一致性。</p>
<dialog id="zoom"><b></b><div><img alt="原图"><img alt="重建"></div></dialog>
<script>
const data=DATA, names=['原图','均衡 900','原精细 1000','固定 1600','自适应 1600'];
const sel=document.getElementById('cases'), grid=document.getElementById('grid'), box=document.getElementById('zoom');
let index=0;
for(const [k,r] of Object.entries(data))sel.add(new Option(k+' · '+r.name,k));
const buttons=Array.from({length:5},(_,i)=>{
  let b=document.createElement('button'); b.onclick=()=>{index=i;show()};document.getElementById('tools').append(b);return b;
});
function show(){
 const k=sel.value, r=data[k], gt=k+'/gt_'+(40+index)+'.png';
 buttons.forEach((b,i)=>{b.textContent=r.frames[i];b.className=i===index?'on':''});
 grid.replaceChildren();
 [null,...r.runs].forEach((v,j)=>{
  const fig=document.createElement('figure'), pic=document.createElement('img'), cap=document.createElement('figcaption');
  const path=j?k+'/'+v.run+'/view_'+(40+index)+'.png':gt;
  pic.src=path;pic.alt=names[j];fig.innerHTML='<b>'+names[j]+'</b>';
  pic.onclick=()=>{box.querySelector('b').textContent=k+' / '+r.frames[index]+'　原图　·　'+names[j];
    box.querySelectorAll('img').forEach((img,i)=>img.src=i?path:gt);box.showModal()};
  cap.innerHTML=j?'<strong>'+v.values[index]+'</strong><br>均值 '+v.mean+'<br>'+v.t+' 秒 · '+v.points+' 点<br>高清 '+v.high+' 步':'独立视角 '+r.frames[index]+'<br>未参与训练';
  fig.append(pic,cap);grid.append(fig);
 });
}
box.onclick=()=>box.close();sel.onchange=show;show();
</script></html>
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    data = {}
    records, individual = [], []
    for case, name in [('004', '室内静坐'), ('034', '室外逆光'), ('037', '窗边微动')]:
        folder = root/case
        meta = json.loads((folder/'registration.json').read_bytes())
        frames = [v['frame'] for v in meta]
        with (folder/'results.csv').open(encoding='utf8') as f:
            rows = {r['run']: r for r in csv.DictReader(f)}
        runs = []
        order = ['M1', 'B1', 'D1', 'A1']
        for run in sorted(order):
            row = rows[run]
            records.append(dict(case=case, **row))
            s = json.loads((folder/run/'scores.json').read_bytes())
            values = []
            for j, i in enumerate(s['hold']):
                individual.append(dict(case=case, run=run, frame=frames[j], inliers=meta[j]['inliers'],
                                       medianPx=round(meta[j]['medianPx'], 6),
                                       psnr=round(s['perViewPsnr'][i], 6), ssim=round(s['perViewSsim'][i], 6)))
                if not (folder/f'gt_{i}.png').is_file() or not (folder/run/f'view_{i}.png').is_file():
                    raise FileNotFoundError('Use score_studio.py --extra --previews')
                values.append(f"{s['perViewPsnr'][i]:.3f} dB / {s['perViewSsim'][i]:.4f}")
            runs.append(dict(run=run, t=f"{int(row['firstMs'])/1000:.2f}", points=int(row['points']),
                             high=int(row['steps336']), values=values,
                             mean=f"{s['heldPsnr']:.3f} dB / {s['heldSsim']:.4f}"))
        runs.sort(key=lambda v: order.index(v['run']))
        data[case] = dict(name=name, frames=frames, runs=runs)
    for filename, table in [('portraits.csv', records), ('views.csv', individual)]:
        with (root/filename).open('w', encoding='utf8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(table)
    (root/'compare.html').write_text(TEMPLATE.replace('DATA', json.dumps(data, ensure_ascii=False)),
                                     encoding='utf8')


if __name__ == '__main__':
    main()
