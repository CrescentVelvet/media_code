"""Create a self-contained local timing and crop index next to the device renders."""
import csv
import json
from pathlib import Path
import argparse

PAGE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>InstantGS Studio · 均衡档对照</title>
<style>
body{background:#10181c;color:#ecf3f4;font:15px/1.6 system-ui;width:95%;max-width:1680px;margin:32px auto}
h1{font-weight:600;letter-spacing:.02em;margin:4px 0}small{color:#8fe8ce;letter-spacing:2px}
p,figcaption,td{color:#b9cbd1}select,button{font:inherit;background:#1a2931;border:1px solid #465b65;border-radius:7px;color:#fff;padding:6px 12px}
button[aria-pressed=true]{color:#102923;background:#8fe8ce}nav{display:flex;gap:8px;flex-wrap:wrap}
main{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:12px}
figure{margin:16px 0}strong{font-size:17px;color:white}strong,span{display:block}figure:nth-child(odd) strong{color:#8fe8ce}
img{display:block;width:100%;margin-top:10px}.face{position:relative;overflow:hidden;margin-top:12px}.face img{position:absolute;margin:0}
table{border-collapse:collapse;width:100%;text-align:right;font-variant-numeric:tabular-nums}td,th{padding:7px;border-bottom:1px solid #36454e}
td:first-child,th:first-child{text-align:left}.table{overflow:auto;white-space:nowrap}
@media(max-width:900px){main{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style>
<small>INSTANTGS STUDIO · KIRIN 9050</small><h1>均衡档 · 速度与人脸细节</h1>
<p>40 张训练图，5 张独立留出图。每列显示点击至首帧时间，当前帧全图 / 人脸 PSNR（dB），以及同一区域放大图。</p>
<nav><select id="cases" aria-label="场景"></select><select id="mode" aria-label="对照组"></select></nav>
<main></main>
<p>下表按当前场景的 5 帧取平均。原始帧就绪后的耗时包含预览整理与重建，不含相机停录排空、手动选档或测试启动延时。未跑视频整理的列留空。</p>
<div class="table"><table><thead><tr><th>配方</th><th>点击至首帧</th><th>原始帧就绪至首帧</th><th>全图 dB</th><th>人脸 dB</th><th>高斯数</th></tr></thead><tbody></tbody></table></div>
<script>
const data=DATA,groups=GROUPS,names=NAMES;
const cases=document.querySelector('#cases'),mode=document.querySelector('#mode');
const node=tag=>document.createElement(tag);
for(const c in data)cases.add(new Option('场景 '+c,c));
for(const g in groups)mode.add(new Option(g,g));
const seconds=ms=>ms?(ms/1000).toFixed(2)+' 秒':'—';
let frame=4;
function display(){
 const c=cases.value, group=groups[mode.value], d=data[c], cur=d.frames[frame];
 const main=document.querySelector('main'), body=document.querySelector('tbody');
 main.replaceChildren();body.replaceChildren();
 document.querySelectorAll('nav button').forEach((b,i)=>{b.textContent='帧 '+d.frames[i].id;b.setAttribute('aria-pressed',i===frame)});
 const [x,y,r,b]=cur.box,w=r-x,h=b-y;
 for(const k of ['GT',...group]){
   const fig=node('figure'),name=node('strong'),cap=node('figcaption'),img=new Image();
   name.textContent=names[k];fig.append(name);
   if(k==='GT')cap.textContent='参考图 · '+w+' × '+h+' px';
   else{
     const s=d.runs[k],tr=node('tr');
     cap.textContent=seconds(s.firstMs)+'　'+cur[k].map(v=>v.toFixed(2)).join(' / ');
     for(const v of [names[k],seconds(s.firstMs),seconds(s.fromRawMs),s.full.toFixed(3),s.face.toFixed(3),s.points]){
       const td=node('td');td.textContent=v;tr.append(td);
     }
     body.append(tr);
   }
   img.src=c+'/'+(k==='GT'?(cur.reference||'gt_'+(40+frame)+'.png'):k+'/'+(cur.image||'view_'+(40+frame)+'.png'));
   img.alt=names[k];
   const face=node('div'),zoom=img.cloneNode();face.className='face';face.style.aspectRatio=w+'/'+h;
   Object.assign(zoom.style,{width:100*(cur.side||336)/w+'%',left:-100*x/w+'%',top:-100*y/h+'%'});
   face.append(zoom);fig.append(cap,img,face);main.append(fig);
 }
}
for(let j=0;j<5;j++){const b=node('button');b.onclick=()=>{frame=j;display()};document.querySelector('nav').append(b)}
cases.onchange=mode.onchange=display;display();
</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    groups = {'新旧均衡': ['B320', 'N320', 'B900', 'Y900'],
              '速度优先消融': ['E320', 'A320', 'D320', 'Y320'],
              '高清步数': ['Y320', 'N320', 'G320', 'K360'],
              '重复与已存素材': ['B320', 'N320', 'N2', 'IN320']}
    names = dict(GT='参考图', B320='原版 · 320 步', N320='新版 · 320 步',
                 B900='原版 · 900 步', Y900='新版 · 900 步', E320='串行整理',
                 A320='并行估姿', D320='延后增点', N2='新版 · 复跑', IN320='已有视频',
                 Y320='限轴 · 高清 64 步', G320='高清 77 步', K360='360 步 · 高清 87 步')
    boxes = json.loads((Path(__file__).resolve().parents[1]/'face9050/face_boxes.json').read_bytes())
    render(root, groups, names, boxes, 'balanced.csv')


def render(root, groups, names, boxes, summary, title=None):
    with (root/summary).open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    data = {}
    for c, rects in boxes.items():
        frames = [dict(box=x) for x in rects]
        runs = {}
        for k in names:
            if k == 'GT':
                continue
            row, = [r for r in rows if r['run'] == k and r['case'] == c]
            runs[k] = {s: float(row[s] or 0) for s in ['firstMs', 'fromRawMs', 'full', 'face', 'points']}
            metrics = json.loads((root/c/k/'regions.json').read_bytes())
            for j, (frame, m) in enumerate(zip(frames, metrics, strict=True), 40):
                assert frame.setdefault('id', m['frame']) == m['frame']
                assert (root/c/k/f'view_{j}.png').exists() and (root/c/f'gt_{j}.png').exists()
                frame[k] = [m['full'], m['face']]
        data[c] = dict(frames=frames, runs=runs)
    render_page(root/'compare.html', groups, names, data, title)


def render_page(path, groups, names, data, title=None):
    html = PAGE
    if title:
        html = html.replace('均衡档对照', title).replace('均衡档 · 速度与人脸细节', title)
    html = html.replace('DATA', json.dumps(data)).replace('GROUPS', json.dumps(groups))
    path.write_text(html.replace('NAMES', json.dumps(names)), encoding='utf8')


if __name__ == '__main__':
    main()
