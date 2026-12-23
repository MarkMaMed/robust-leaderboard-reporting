"""Standalone reader interface for original and retained rank gaps."""
from pathlib import Path
import json,numpy as np
root=Path(__file__).resolve().parents[1]
def get(name):return json.loads((root/'results'/name).read_text())
A=get('applicable.json'); B=get('one_correction.json');ev=get('joint.json')
live={(q['tag'],q['space']):q['policies'] for q in json.loads((root/'live/solutions.json').read_text())}
out={}
for a,b in zip(A,B):
    t=a['tag'];s=a['space'];h=get(t+'.json')
    assert t==b['tag'] and s==b['space']
    keys={k:[] for k in ['available','safe','selected','readers','volume','fixed']}
    for i,j,q in a['probabilities']:
        for k,yes in dict(available=True,safe=[i,j] not in b['directions'],selected=[i,j] not in b['exclude'],
                          readers=[i,j] not in b['exclude_all_readers'],volume=[i,j] in a['claims']['applicability'],
                          fixed=[i,j] in a['claims']['equal']).items():
            if yes:keys[k].append([h['names'].index(i),h['names'].index(j)])
    adverse={}
    for k,mode in [('robust','robust_exact'),('matched','size_matched_exact')]:
        row=live[t,s][mode]
        keys[k]=[[h['names'].index(i),h['names'].index(j)] for i,j in row['selected']]
        assert set(map(tuple,keys[k]))<=set(map(tuple,keys['available']))
        adverse[k]=dict(drop=[h['names'].index(x) for x in row['worst_drop']],minimum=row['worst_valid'])
    E=[e for e in ev if e['tag']==t and e['space']==s]
    e=max(E,key=lambda e:(e['joint'],int(any(p not in b['exclude'] for p in e['broken']))))
    if t=='genetic_single_5000' and s=='simplex':
        e=next(x for x in E if x['weights']==[0,10,0,329] and x['joint']==9 and any(p not in b['exclude'] for p in x['broken']))
    out.setdefault(t,dict(names=h['names'],fields=[n[5:] for n in h['criteria']],n=h['summary']['n'],
        C=np.load(root/'results'/(t+'.npz'))['C'].tolist()))[s]=dict(lists=keys,adverse=adverse,changes=[h['names'].index(x) for x in e['drop'].split('|')],
        w=[str(i) for i in e['weights']],loss=e['joint'])
T=r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Review a roster change</title>
<style>
*{box-sizing:border-box}body{background:#f5f6f1;color:#203138;font:15px/1.48 system-ui,sans-serif;margin:auto;max-width:1280px;padding:26px}h1{font-size:clamp(27px,4vw,40px);letter-spacing:-.04em;line-height:1.2;margin:12px 0}p{max-width:850px;margin:10px 0 16px}button,select,input{font:inherit;padding:8px;background:white;color:#18353b;border:1px solid #b1bfc3;border-radius:5px;max-width:100%;min-width:0}input,select{width:100%}button,select{cursor:pointer}button:hover{background:#e4f2ef}button:focus-visible,input:focus-visible,select:focus-visible{outline:3px solid #d2672e}button.main{background:#125963;color:white;border-color:#125963}.top{display:flex;justify-content:space-between;align-items:center;border-bottom:1px solid #9fb1b0;padding-bottom:14px;gap:14px}.top span{font:700 12px Consolas,monospace;letter-spacing:.12em;color:#195860}.layout{display:grid;grid-template-columns:315px 1fr;gap:22px;align-items:start}section,aside{background:white;border:1px solid #d4deda;border-radius:12px;padding:19px;min-width:0}label{display:block;font-size:13px;color:#374d51;font-weight:620;padding:0 0 11px}label input,label select{margin-top:4px;font-weight:400;font-size:14px}.weights,.exit{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:0 10px}small,.hint,footer{font-size:13px;color:#566b70}.hint{margin:4px 0 10px}.counts{display:grid;grid-template-columns:repeat(4,1fr);gap:6px}.counts div{padding:10px;background:#edf4f1;border-radius:5px;font-size:13px}.counts b{display:block;font:600 29px system-ui;color:#174951;font-variant-numeric:tabular-nums}.counts div:last-child{background:#fff0e3}.counts div:last-child b,.loss{color:#963e16}.loss{background:#fff5ee;font-weight:650}.fade{color:#748489}.wrap{overflow-x:auto}table{border-collapse:collapse;text-align:left;font-size:14px;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums}td,th{padding:10px;border-bottom:1px solid #e1e7e4}td:nth-child(3),td:nth-child(4),th:nth-child(3),th:nth-child(4){text-align:right}.tools{display:flex;gap:10px;margin:16px 0 8px}.tools select{max-width:230px}.tools button{margin-left:auto}#result{padding:12px 0;border-bottom:1px solid #d4deda}footer{margin-top:21px;border-top:1px solid #b6c3c2;padding:16px 0}a{color:#125963}summary{cursor:pointer}.btns{display:flex;gap:8px}#error{color:#a02014;background:#fff1de;padding:9px;margin-bottom:12px}#error:empty{display:none}h2{font-size:19px;margin:0 0 3px} @media(max-width:870px){.layout{grid-template-columns:1fr}body{padding:14px}.counts{grid-template-columns:repeat(2,1fr)}section,aside{padding:13px}.top{flex-wrap:wrap}.tools{flex-wrap:wrap}}
</style>
<div class="top"><span>VIRTUAL CELL &nbsp; / &nbsp; RANK AUDIT</span><div class="btns"><button id="reset">Equal weights</button><button id="eg" class="main">Load most losses</button></div></div>
<h1>Which comparisons need review?</h1>
<p>Set a view, choose a list and withdraw up to two entries. A claim applies when its original lead reaches ¼ rank at the selected weights and both endpoints remain. Every score below uses the same weights before and after.</p>
<div class="layout"><aside>
<label>Benchmark view<select id="view"></select></label>
<label>Admissible weights<select id="space"><option value="simplex">All mixtures</option><option value="near">Near equal</option></select></label>
<label>Reporting policy<select id="policy"><option value="selected">One loss per weighting</option><option value="robust">Maximize worst valid count</option><option value="matched">Best coverage at max length</option><option value="readers">One loss across readers</option><option value="safe">No loss allowed</option><option value="available">All eligible directions</option><option value="volume">Maximize mean applicability</option><option value="fixed">Prioritize equal weights</option></select></label>
<div id="protect" hidden><p id="minlabel" class="hint"></p><button id="worst" type="button" style="margin-bottom:14px">Show these withdrawals</button></div><div class="exit"><label>First exit<select id="d1"></select></label><label>Second exit<select id="d2"></select></label></div>
<h2>Metric weights</h2><p class="hint">Nonnegative whole numbers set the ratio. At least one must be positive.</p><div class="weights" id="weights"></div><div id="error" role="alert"></div><div class="hint" id="legend"></div>
<details><summary>How to read this audit</summary><p class="hint">Load most losses maximizes failures across all eligible directions. The coverage policies instead maximize the number that still apply and retain their lead at equal weights under adverse withdrawals. Both enforce the one-loss limit at every allowed weighting. Best coverage at max length keeps the maximum possible list size. A claim missing an endpoint is inapplicable. A tied surviving comparison counts as a loss. Scores are computed from the archived competition orders. A fixed list can include opposite directions because their qualifying weights are disjoint.</p></details>
</aside><section>
<div class="counts" aria-live="polite"><div>Listed<b id="listed">–</b></div><div>Qualify<b id="qualified">–</b></div><div>Both present<b id="present">–</b></div><div>Lost<b id="lost">–</b></div></div>
<div id="result"></div><div class="tools"><select aria-label="Rows to show" id="filter"><option value="live">Qualifying, both present</option><option value="loss">Lost only</option><option value="all">All listed</option><option value="absent">Missing endpoint</option></select><button id="csv">Export CSV</button></div>
<div class="wrap"><table><thead><tr><th>Leader</th><th>Rival</th><th>Before</th><th>After</th><th>Review</th></tr></thead><tbody id="rows"></tbody></table></div><p class="hint">Gaps are in mean ranks. Exact integer comparisons determine the status. The CSV includes exact numerators and denominators for every listed direction.</p>
</section></div>
<footer>Fixed public scPerturBench orders. Genetic CPA rows are excluded. This is an audit of scoring rules and does not establish predictive accuracy. The weight distribution for mean applicability is uniform over the selected simplex. Near equal requires at least three quarters of an equal share per metric.</footer>
<script>
const B=__DATA__,$=x=>document.getElementById(x),opt=(x,t)=>new Option(t,x),sum=v=>v.reduce((a,b)=>a+b,0n)
let T,S,W,report=[],den;
for(const key of Object.keys(B))$('view').add(opt(key,key.replaceAll('_',' ')))
$('view').value='genetic_single_5000'
const labels={deg:'DEG',pcc:'PCC',was:'Wasserstein',edistance:'Energy',mse:'MSE',sym:'Divergence'}
function init(useCase=true){
 T=B[$('view').value];S=T[$('space').value]
 for(const d of ['d1','d2']){$(d).replaceChildren(opt('-1','None'));T.names.forEach((n,i)=>$(d).add(opt(i,n)))}
 $('weights').replaceChildren()
 W=T.fields.map((n,i)=>{let a=document.createElement('input'),z=document.createElement('label');z.textContent=labels[n]||n;a.type='text';a.inputMode='numeric';a.maxLength=42;a.id='w'+i;a.oninput=render;z.append(a);$('weights').append(z);return a})
 if(useCase){$('d1').value=S.changes[0];$('d2').value=S.changes[1]??-1}
 W.forEach((x,i)=>x.value=useCase?S.w[i]:'1')
 render()
}
function render(){
 let proof=S.adverse[$('policy').value]
 $('protect').hidden=!proof
 if(proof)$('minlabel').textContent='At equal weights at least '+proof.minimum+' comparisons remain valid after any two exits. Inspect a minimizing withdrawal set.'
 let w=W.map(i=>i.value),D=[$('d1').value,$('d2').value].map(Number).filter(i=>i>=0)
 let err=w.some(v=>!/^[0-9]{1,42}$/.test(v))?'Enter whole numbers only.':new Set(D).size!==D.length?'Choose two distinct entries.':''
 if(!err){w=w.map(BigInt);if(!sum(w))err='At least one metric needs positive weight.';else if($('space').value==='near'&&w.some(x=>4n*x*BigInt(w.length)<3n*sum(w)))err='Near equal requires at least 3/(4g) per metric.'}
 $('error').textContent=err;$('csv').disabled=!!err
 if(err){$('rows').replaceChildren();for(const k of ['listed','qualified','present','lost'])$(k).textContent='–';$('legend').textContent='';$('result').textContent='Adjust the settings to recompute the audit.';return}
 const policy=$('policy').value;den=BigInt(T.n)*sum(w)
 const scores=after=>T.names.map((_,i)=>sum(w.map((a,j)=>a*BigInt(T.C[j][i].reduce((s,b,k)=>s+(after&&D.includes(k)?0:b),0)))))
 const F=scores(false),H=scores(true)
 function calc([i,j]){let b=F[j]-F[i],a=H[j]-H[i],qual=4n*b>=den,live=!D.includes(i)&&!D.includes(j),loss=qual&&live&&a<=0n
 return {i,j,b,a,qual,live,loss,state:!qual?'Below margin':!live?'Endpoint out':a<0n?'Reversed':a==0n?'Tied':'Preserved'}}
 report=S.lists[policy].map(calc)
 let eligible=report.filter(x=>x.qual),live=eligible.filter(x=>x.live),lost=live.filter(x=>x.loss)
 let all=S.lists.available.map(calc).filter(x=>x.loss)
 if((policy!=='available'&&lost.length>1)||(policy==='safe'&&lost.length))throw Error('Policy violation')
 for(let [k,n] of Object.entries({listed:report.length,qualified:eligible.length,present:live.length,lost:lost.length}))$(k).textContent=n
 $('legend').textContent=T.n.toLocaleString()+' fixed cases · '+T.names.length+' models · '+D.length+' withdrawn'
 $('result').textContent='Across all directions, '+all.length+' would need review. This list flags '+lost.length+'. '+(eligible.length-live.length)+' qualifying comparisons lost an endpoint.'
 let chosen={all:report,live,loss:lost,absent:eligible.filter(x=>!x.live)}[$('filter').value].slice().sort((x,y)=>Number(y.loss)-Number(x.loss)||Number(y.qual)-Number(x.qual)||Number(x.a-y.a))
 let fmt=x=>(Number(x)/Number(den)).toFixed(4)
 $('rows').replaceChildren()
 for(let x of chosen){let tr=$('rows').insertRow();tr.className=x.loss?'loss':!x.qual||!x.live?'fade':'';[T.names[x.i],T.names[x.j],fmt(x.b),x.live?fmt(x.a):'—',x.state].forEach(v=>tr.insertCell().textContent=v)}
 if(!chosen.length){let c=$('rows').insertRow().insertCell();c.colSpan=5;c.textContent='No rows meet this filter.'}
}
$('worst').onclick=()=>{
  const drop=S.adverse[$('policy').value].drop
  init(false);$('d1').value=drop[0]??-1;$('d2').value=drop[1]??-1;render()
}
$('eg').onclick=()=>init(true);$('reset').onclick=()=>init(false)
for(const k of ['view','space'])$(k).onchange=()=>init(true)
for(const k of ['policy','filter','d1','d2'])$(k).onchange=render
$('csv').onclick=()=>{let r=[['view','family','policy','weights','exit1','exit2','a','b','before_num','after_num','denominator','status'],...report.map(x=>[$('view').value,$('space').value,$('policy').value,W.map(i=>i.value).join('|'),T.names[+$('d1').value]||'',T.names[+$('d2').value]||'',T.names[x.i],T.names[x.j],x.b,x.live?x.a:'',den,x.state])],h=document.createElement('a');h.href=URL.createObjectURL(new Blob([r.map(row=>row.map(x=>'"'+String(x).replaceAll('"','""')+'"').join(',')).join('\r\n')],{type:'text/csv'}));h.download='review-'+$('view').value+'.csv';h.click();setTimeout(()=>URL.revokeObjectURL(h.href),1000)}
init(true)
</script></html>'''
(root/'explore'/'release.html').write_text(T.replace('__DATA__',json.dumps(out,separators=(',',':')).replace('<','\\u003c')))
