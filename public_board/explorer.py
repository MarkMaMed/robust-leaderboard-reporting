"""Build a standalone rank-completion explorer from verified ordinal arrays."""
from pathlib import Path
import json
here=Path(__file__).resolve().parent
items=[json.loads((here/f'{key}.json').read_text()) for key in ('completion_table','proxy_hybrid_zero')]
source=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>榜单复核 · 四次比较</title>
<style>
:root{font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif;color:#192f37;background:#f5f5f1;line-height:1.65;--blue:#155865;--green:#06614e;--stroke:#ccd7d4;--warm:#9d431b}*{box-sizing:border-box}body{margin:0}main{max-width:1140px;padding:26px 34px 60px;margin:auto}button,select{font:inherit;color:inherit;border-radius:6px;border:1px solid #b8cbc9;background:#fff;padding:7px 13px;cursor:pointer}button:hover,select:hover{background:#e6f1ed}button[aria-pressed=true]{color:white;background:var(--blue);border-color:var(--blue)}button:focus-visible,select:focus-visible,input:focus-visible,summary:focus-visible{outline:3px solid #d47536;outline-offset:3px}
header{display:flex;align-items:center;justify-content:space-between;padding-bottom:17px;border-bottom:1px solid #92a5a3;gap:14px;flex-wrap:wrap;font-weight:600} header span{font:700 12px/1.3 Consolas,monospace;letter-spacing:.13em;color:var(--blue)}h1{font:650 clamp(27px,4vw,43px)/1.3 "Microsoft YaHei",system-ui;margin:30px 0 10px;letter-spacing:-.03em}p{max-width:880px;margin:9px 0 16px}h2{font-size:18px;margin:0 0 7px}.small,small{font-size:13px;color:#50656a}.grid{display:grid;grid-template-columns:1.02fr 1fr;gap:16px;margin:20px 0}.box{border:1px solid var(--stroke);padding:22px;border-radius:12px;background:white}b{font-weight:650}#gap{font:600 36px/1.2 'Segoe UI',system-ui;font-variant-numeric:tabular-nums;margin:12px 0}.labels{display:flex;justify-content:space-between;align-items:center;gap:7px;flex-wrap:wrap}.tick{display:flex;align-items:center;gap:11px;border-top:1px solid #ebeeec;padding:9px 0;cursor:pointer}.tick input{width:19px;height:19px;accent-color:var(--blue)}.tick strong{font-weight:600;font-size:14px}.tick small{margin-left:auto} .chart{margin:18px 0 10px}.bar{display:flex;gap:10px;align-items:center;line-height:1.3;font-size:14px;margin:13px 0}.bar .name{width:112px;overflow-wrap:anywhere}.track{height:13px;background:#eff3f2;position:relative;flex:1;border-radius:2px}.ink{height:100%;background:var(--blue);border-radius:2px}.bar strong{width:34px;font-variant-numeric:tabular-nums}.ribbon{background:#e9f2ef;padding:11px 14px;border-left:3px solid var(--green);font-size:14px;margin-top:14px;color:var(--green)}.tablewrap{overflow-x:auto}table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font-size:14px;font-variant-numeric:tabular-nums}td,th{padding:9px 11px;border-bottom:1px solid #e0e6e4}th:first-child,td:first-child{text-align:left}th{font-weight:500;color:#455c61}td:first-child{font-weight:600}td.chg{color:#963806;background:#fff1e7;font-weight:700}.sub{color:#53676b}summary{cursor:pointer;font-weight:600;padding:14px 0}a{color:#005b6b}footer{margin-top:20px;border-top:1px solid #92a5a3;padding-top:15px;font-size:14px}footer a{margin-right:18px;display:inline-block}details{margin-top:10px}#actions{display:flex;gap:8px}#status{margin-bottom:0}select{max-width:100%;font-size:14px} @media(max-width:780px){main{padding:17px}.grid{grid-template-columns:1fr}.box{padding:15px}.tick small{font-size:12px}.bar .name{width:94px}header{gap:8px}h1{margin-top:21px}}@media print{main{padding:0}.box{break-inside:avoid}}
</style>
<main>
<header><span>VIRTUAL CELL &nbsp; / &nbsp; 2025 GENERALIST</span><select id="mode" aria-label="选择已知排名"><option value="0">表 B1 的公开精度</option><option value="1">固定主榜三项代理分数</option></select></header>
<h1>四次比较，能改变谁排第一吗？</h1>
<p>2025 年 Generalist 奖评了 50 支队伍，公开了前 25 支。后续论文将 Lingshu-Cell 加入这 25 支，在 26 行表中排名第一。这里固定原 50 支队伍的七项相对顺序，只改变新队伍与未公开队伍之间的四次比较。</p>
<p class="small" id="explain"></p>
<div class="grid">
<section class="box"><div class="labels"><h2>补全未公开的相对顺序</h2><div id="actions"><button id="x">情形 X</button><button id="y">情形 Y</button></div></div>
<p class="small">每勾选一项，一支未公开队伍在该指标上越过新队伍。点击 X 或 Y 可恢复两端的证据。</p><div id="checks"></div>
<div id="valid" class="ribbon"></div></section>
<section class="box" aria-live="polite"><h2>51 行补全后的排名</h2>
<div id="gap"></div><div id="desc" class="small"></div>
<div id="chart" class="chart"></div><p class="small" id="status"></p></section></div>
<section class="box"><h2>逐项核对七个名次</h2>
<p class="small">名次等于 1 加上严格领先的队伍数。并列时共享名次。七项等权，名次之和越小越好。浅橙格表示相对情形 X 有变化。</p>
<div class="tablewrap"><table id="compare"></table></div>
<details><summary>检查补全的全部 51 行</summary><div class="tablewrap"><table id="all"></table></div></details>
</section>
<footer><b>证据边界</b><p>两组补全都是符合所列约束的数学例子。隐藏队伍的七项名次仅用于检验可识别性。现实中的指标可能互相制约，固定名单增加一行也未重做官方选拔。这个结果不改变原奖项，不能用来判断新队伍在真实完整榜单上的成绩。</p>
<a href="https://arcinstitute.org/news/virtual-cell-challenge-2025-wrap-up">Arc 官方说明</a><a href="https://virtualcellchallenge.org/2025#generalist">公开榜单</a><a href="https://arxiv.org/html/2603.25240v1#A2.T1">Zhang 等，表 B1</a></footer>
</main>
<script>
const W=__WORLD__, ids=Array.from({length:51},(_,i)=>i), fields=['DES','PDS','MAE','Spearman #DEG','Spearman LFC','AUPRC','Pearson Δ'], name=['Lingshu-Cell',...W[0].names,...Array.from({length:25},(_,i)=>'隐藏行 '+(i+1))],$=id=>document.getElementById(id),sum=v=>v.reduce((a,b)=>a+b,0),rank=(rows,R)=>rows.map(i=>R[i].map((x,j)=>1+rows.filter(k=>R[k][j]<x).length)),eq=(x,y)=>JSON.stringify(x)===JSON.stringify(y)
let w,changed,mask=0
function start(){w=W[+$('mode').value];changed=fields.map((f,j)=>w.x[0][j]!=w.y[0][j]?j:-1).filter(j=>j>=0);$('explain').textContent=w.version?'这组例子对公开的 25 支使用 Generalist 分数并将六个空值记零，对其余 25 支固定主榜前三项分数。两张榜单对应的提交不同，前三项用作代理。':'此处采用论文表 B1 的显示精度和并列规则。四次比较均涉及同一支隐藏队伍。';$('checks').innerHTML=changed.map((j,l)=>'<label class="tick"><input type="checkbox" id="c'+l+'"><strong>'+fields[j]+'</strong><small>'+name[w.x.findIndex((r,i)=>i>=26&&r[j]!=w.y[i][j])]+' 领先</small></label>').join(''); changed.forEach((_,l)=>$('c'+l).onchange=()=>draw(mask^(1<<l)));draw(0)}
function draw(k){
mask=k;const R=w.x.map(r=>r.slice());changed.forEach((j,l)=>{$('c'+l).checked=!!(k&(1<<l));if(k&(1<<l))ids.forEach(i=>R[i][j]=w.y[i][j])})
const old=rank(ids.slice(1),R), vis=rank(ids.slice(0,26),R), totals=R.map(sum), lead=totals[1]-totals[0],order=ids.slice().sort((a,b)=>totals[a]-totals[b]),place=1+totals.filter(t=>t<totals[0]).length
const ok=eq(old,rank(ids.slice(1),w.x))&&eq(vis,rank(ids.slice(0,26),w.x))&&eq(R,rank(ids,R))&&old.slice(0,25).every((row,i)=>!i||sum(old[i-1])<sum(row))&&old.slice(25).every(r=>sum(r)>sum(old[24]))
if(!ok)throw Error('rank constraint')
$('x').setAttribute('aria-pressed',k===0);$('y').setAttribute('aria-pressed',k===15)
$('valid').textContent='✓ 原 50 行与公开 26 行的各自顺序均未变'
$('gap').textContent=lead===0?'并列第一':(lead>0?'领先 ':'落后 ')+Math.abs(lead)+'/7 名'
$('gap').style.color=lead>0?'var(--green)':lead<0?'var(--warm)':'#474f56'
$('desc').textContent='Lingshu-Cell 相对 cleopatra 的平均名次差。新队伍排名第 '+place+'。'
$('chart').innerHTML=order.slice(0,3).map(i=>'<div class="bar"><div class="name">'+name[i]+'</div><div class="track"><div class="ink" style="background:'+(i===0?'#ba5429':'#16646f')+';width:'+totals[i]/1.25+'%"></div></div><strong>'+totals[i]+'</strong></div>').join('')
$('status').textContent='条长代表名次之和。公开 26 行中双方始终是 '+sum(vis[0])+' 和 '+sum(vis[1])+'。'
function table(rows){return '<thead><tr><th>队伍与范围</th>'+fields.map(f=>'<th>'+f+'</th>').join('')+'<th>总和</th></tr></thead><tbody>'+rows.map(([n,v,d])=>'<tr><td>'+n+'</td>'+v.map((x,j)=>'<td class="'+(d&&d[j]!==x?'chg':'')+'">'+x+'</td>').join('')+'<td><b>'+sum(v)+'</b></td></tr>').join('')+'</tbody>'}
$('compare').innerHTML=table([0,1].map(i=>[name[i]+' · 公开',vis[i]]).concat([0,1].map(i=>[name[i]+' · 补全',R[i],w.x[i]])))
$('all').innerHTML=table(order.map(i=>[name[i],R[i],w.x[i]]))
}
$('mode').onchange=start;$('x').onclick=()=>draw(0);$('y').onclick=()=>draw(15);start()
</script></html>'''
(here/'explorer_zh.html').write_text(source.replace('__WORLD__',json.dumps(items,ensure_ascii=False).replace('<','\\u003c')),encoding='utf8')
