"""Generate a local comparison of held-out views. No photos enter the repo."""
import argparse
import json
from pathlib import Path

HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>InstantGS · 人像留出对照</title>
<style>
*{box-sizing:border-box}body{margin:3vw auto;width:94%;max-width:1700px;background:#10171c;color:#f2f5f7;font:15px/1.65 system-ui}
h1{font-size:clamp(24px,2.8vw,42px);margin:8px 0}small{color:#89dac5;letter-spacing:2px}
p,figcaption{color:#b4c4cf}button,select{font:inherit;background:#1b2932;color:white;border:1px solid #49606b;border-radius:7px;padding:6px 10px}
button[aria-pressed=true]{background:#89dac5;color:#0c1b21}nav{display:flex;flex-wrap:wrap;gap:8px;margin:16px 0}
main{display:grid;gap:14px;grid-template-columns:repeat(5,1fr)}
figure{margin:0;min-width:0}figcaption{font-variant-numeric:tabular-nums;font-size:13px;margin-bottom:10px}
strong{display:block;color:white;font-size:16px}figure:nth-child(3) strong{color:#89dac5}
img{display:block;width:100%}.crop{overflow:hidden;position:relative;margin-top:10px}.crop img{position:absolute;max-width:none}
@media(max-width:950px){main{grid-template-columns:repeat(2,1fr)}}
</style>
<small>INSTANTGS STUDIO　 /　 KIRIN 9050　 /　 RTX 3090</small>
<h1>人像细节与漂浮点</h1>
<p>每组 40 帧训练，5 帧独立留出。上图为 336² 全图，下图放大同一人脸框。数字按全图 / 人脸 PSNR 排列，单位 dB。</p>
<nav><select id="scene" aria-label="场景"></select><select id="group" aria-label="对照">
<option>精细与 PC</option><option>快速与均衡</option><option>同一模型处理前后</option><option>原版 PC 对照</option>
</select><span id="frames"></span></nav>
<main></main><p id="note"></p>
<script>
const data=DATA,labels=LABELS,groups=GROUPS;
const el=id=>document.getElementById(id), scene=el('scene'), group=el('group');
let frame=4;
for(const n in data)scene.add(new Option('场景 '+n,n));
function draw(){
 const c=scene.value,rows=data[c],item=rows[frame],g=group.selectedIndex;
 el('frames').replaceChildren(...rows.map((v,j)=>{
   const b=document.createElement('button'); b.textContent='帧 '+v.frame;
   b.setAttribute('aria-pressed',String(frame===j)); b.onclick=()=>{frame=j;draw()};return b;
 }));
 const [x,y,r,b]=item.box,w=r-x,h=b-y;
 const main=document.querySelector('main');main.replaceChildren();
 for(const id of ['GT',...groups[g]]){
  const url=c+'/'+(id==='GT'?'gt_':id+'/view_')+(40+frame)+'.png';
  const fig=document.createElement('figure'),cap=document.createElement('figcaption');
  const name=document.createElement('strong');name.textContent=labels[id];
  cap.append(name,id==='GT'?'原图 · '+w+' × '+h+' px':item[id].map(z=>z.toFixed(2)).join(' / '));
  const img=new Image();img.alt=labels[id];img.src=url;
  const crop=document.createElement('div'); crop.className='crop';crop.style.aspectRatio=w+'/'+h;
  const zoom=img.cloneNode();Object.assign(zoom.style,{width:33600/w+'%',left:-100*x/w+'%',top:-100*y/h+'%'});
  crop.append(zoom);fig.append(cap,img,crop);main.append(fig);
 }
 el('note').textContent=g===2?'前两列模型只改变高斯长轴。后两列模型只做深度删点，已弃用。两对来自不同训练。':
  c==='004'&&frame===4?'注意画面上方的黑色帘幕。旧精细模型有画外高斯的亮色尾部。':
  '统一用 gsplat 重渲染。留出帧没有进入训练。人脸框可能包含头发和遮挡物。';
}
scene.onchange=group.onchange=draw;draw();
</script></html>"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    root = p.parse_args().root
    labels = dict(GT='参考图', A1='原自适应精细', J='精细 · 人像', PC1600='PC · 1600 步',
                  PC1008='PC · 1008²', Q480='原快速', T240='快速 · 速度优先',
                  M1='原均衡', T320='均衡 · 速度优先', HRaw='限轴前', H='限轴后',
                  GRaw='删点前', G='删点后', PC1000='PC · 1000 步')
    groups = [['A1', 'J', 'PC1600', 'PC1008'], ['Q480', 'T240', 'M1', 'T320'],
              ['HRaw', 'H', 'GRaw', 'G'], ['J', 'PC1000', 'PC1600', 'PC1008']]
    data = {}
    boxes = json.loads(Path(__file__).with_name('face_boxes.json').read_bytes())
    for c, rects in boxes.items():
        rows = [dict(box=rect) for rect in rects]
        for run in labels:
            folder = root/c
            if run != 'GT':
                regions = json.loads((folder/run/'regions.json').read_bytes())
                for row, m in zip(rows, regions, strict=True):
                    assert row.setdefault('frame', m['frame']) == m['frame']
                    row[run] = [m['full'], m['face']]
            for j in range(40, 45):
                path = folder/f'gt_{j}.png' if run == 'GT' else folder/run/f'view_{j}.png'
                if not path.exists():
                    raise FileNotFoundError(path)
        data[c] = rows
    page = HTML.replace('DATA', json.dumps(data)).replace('LABELS', json.dumps(labels))
    (root/'compare.html').write_text(page.replace('GROUPS', json.dumps(groups)), encoding='utf8')


if __name__ == '__main__':
    main()
