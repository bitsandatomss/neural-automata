"""Standalone interactive report. No network or local server required."""

import json


def write_report(data, out):
    payload = json.dumps(data, allow_nan=False).replace("<", r"\u003c")
    (out / "index.html").write_text(PAGE.replace("__DATA__", payload), encoding="utf-8")


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Neural Automata · Evidence study</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:36px 4vw;max-width:1220px;background:#f5f5ef;color:#142c30;font:16px/1.5 system-ui}
header,section{margin:0 0 24px;padding:24px;border:1px solid #d4dcd7;border-radius:12px;background:white}
header{background:#123639;color:#fff}header small{color:#98e4c5}small,th,label{font:bold 12px monospace;letter-spacing:.06em;text-transform:uppercase}
h1{font-size:clamp(30px,5vw,54px);letter-spacing:-.05em;margin:10px 0}h2{letter-spacing:-.035em;margin:0}
p{max-width:88ch}select,input{padding:8px;font:16px system-ui;color:inherit;border:1px solid #becbc5;border-radius:5px;background:white}
label{margin-right:14px;display:inline-block;color:#224e50}table{width:100%;border-collapse:collapse;text-align:right;white-space:nowrap;font:14px monospace}
td,th{padding:10px;border-bottom:1px solid #e1e9e5}td:first-child,th:first-child{text-align:left}
tr:hover{background:#f2faf6}td:nth-child(2){background:linear-gradient(90deg,#aff0d4 var(--pct),transparent var(--pct))}
.scroll{overflow:auto}canvas{width:100%;image-rendering:pixelated;background:#edf2ee}b{color:#116e64}
#grid{display:grid;grid-template-columns:repeat(16,1fr);gap:3px}button{background:#e8edea;border:0;padding:6px 0;cursor:pointer;font:12px monospace;color:#213f42}
button[data-kind="1"]{background:#b4dacb}button[data-kind="2"]{background:#17655b;color:white}
button[aria-pressed=true]{outline:2px solid #e75b32}a{color:#17655b}summary{cursor:pointer}
@media(max-width:650px){section,header{padding:14px}#grid{grid-template-columns:repeat(8,1fr)}}
</style>
<header><small>Neural Automata &nbsp; / &nbsp; Predictability atlas</small>
<h1>When is a forecast exact?</h1><div id="meta"></div></header>
<section><h2>01 &nbsp; Oracle budget</h2>
<p>Every method starts with the same observations. A complete rollout gets every cell right at every forecast step. Green bars show completion with 95% bootstrap intervals across rules.</p>
<label>Condition <select id="scenario"><option value="natural">Unchanged</option><option value="flip">One cell flipped</option></select></label>
<p class="scroll"><table><thead><tr><th>Policy</th><th>Complete</th><th>95% interval</th><th>Certified</th><th>Cell acc.</th><th>Density MAE</th><th>Calls / trial</th><th>CNN / trial</th></tr></thead><tbody id="results"></tbody></table></p>
<p>Lookup defaults to zero on unseen inputs. Constrained uses the CNN for those inputs. Active buys a transition when evidence runs out. Random spends its allowance at uniformly sampled steps. The number after a policy is its per-trial limit.</p>
<p>A certificate requires an unbroken chain of observed or queried transitions under a fixed deterministic rule. Correct guesses can raise completion above certification.</p>
<details><summary>Compute ledger · both conditions</summary><p id="ledger"></p><pre id="timing"></pre></details></section>
<section id="examples"><h2>02 &nbsp; Trajectory inspector</h2>
<p>Trial 1 of each rule. Time runs downward from the last observed state. Orange marks errors. Blue ticks mark queries on the current estimate.</p>
<label>Test rule <select id="rule"></select></label><label>Policy <select id="policy"></select></label>
<p id="description"></p><small>Exact reference</small><canvas id="truth"></canvas>
<small>Prediction and errors</small><canvas id="forecast"></canvas></section>
<section id="laws"><h2>03 &nbsp; Coarse-grained laws</h2>
<p>Each tile represents a microscopic ECA rule. Dark green indicates an exact nonconstant coarse rule. Pale green indicates only constant outputs. Grey indicates no exact projection at widths 2 or 3.</p>
<div id="grid"></div><p id="law"></p><label>Projection <select id="map"></select></label><p id="mapping"></p>
<p>Read the projection bits from the all-zero block to the all-one block in binary order. One coarse step spans one block width in microscopic steps. A mismatch counts a three-block input where the two paths disagree.</p></section>
<a href="trials.csv">Trial data (CSV)</a> · <a href="study.json">Full study (JSON)</a>
<script>
const d=__DATA__, el=id=>document.getElementById(id), pct=x=>(100*x).toFixed(1)+'%',
options=(id,list)=>el(id).replaceChildren(...list.map(v=>new Option(v,v)));
el('meta').textContent=d.rules+' held-out rules  /  '+d.repeats+' starts per rule  /  '+d.config.context+' observed frames  /  '+d.steps+' forecast steps  /  seed '+d.seed;
el('ledger').textContent=d.context_calls+' shared context transitions and '+d.scoring_calls+' separate exact scoring transitions. Exact completion is 100% at '+d.steps+' transitions per forecast. Elapsed seconds on '+d.device+' include scheduling and batch overhead. Checkpoint training, scoring metrics and report generation are excluded.';
el('timing').textContent=Object.entries(d.seconds).map(([k,v])=>k.padEnd(18)+v.toFixed(4)+' s').join(String.fromCharCode(10));
const rules=[...new Set(d.rows.map(r=>r.rule))];
options('rule',rules); options('policy',d.summary.filter(s=>s.scenario==='natural').map(s=>s.policy));
function paint(id,hex,ref,ticks){
 const c=el(id),w=d.config.length,h=d.steps+1,stride=Math.ceil(w/8);
 c.width=w+3;c.height=h;
 const ctx=c.getContext('2d');
 for(let y=0;y<h;y++){
  if(ticks[y-1]){ctx.fillStyle='#228de3';ctx.fillRect(0,y,2,1)}
  for(let x=0;x<w;x++){
   const pos=2*(y*stride+(x>>3)),bit=s=>(parseInt(s.slice(pos,pos+2),16)>>(7-x%8))&1;
   ctx.fillStyle=bit(hex)!==bit(ref)?'#f36a38':bit(hex)?'#153c40':'#edf2ee';
   ctx.fillRect(x+3,y,1,1)
  }
 }
}
function render(){
 const scenario=el('scenario').value;
 el('results').innerHTML=d.summary.filter(s=>s.scenario===scenario).map(s=>
 '<tr style="--pct:'+pct(s.complete)+'">'+[s.policy,pct(s.complete),pct(s.low)+' – '+pct(s.high),pct(s.certified),pct(s.cell),s.density_mae.toFixed(4),s.queries.toFixed(2),s.inferences.toFixed(2)].map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('');
 if(!d.coarse.length)return;
 const rule=el('rule').value,policy=el('policy').value,t=d.traces[rule+'/'+scenario],ref=t.start+t.exact;
 const r=d.rows.find(r=>r.trial===0&&r.scenario===scenario&&r.rule===rule&&r.policy===policy);
 el('description').textContent=r.known+'/8 transitions observed · '+r.prefix+' correct steps before first error or end · '+r.queries+' queries'+(r.flip>=0?' · flipped cell '+r.flip:'');
 paint('truth',ref,ref,[]);paint('forecast',t.start+t[policy][0],ref,t[policy][1])
}
for(const id of ['scenario','rule','policy'])el(id).onchange=render;
if(!d.coarse.length)el('laws').hidden=el('examples').hidden=true;
function selectLaw(r){
 for(const b of el('grid').children)b.setAttribute('aria-pressed',b.textContent===String(r.rule));
 const maps=r.exact.length?r.exact:[r.best];
 el('law').textContent='Rule '+r.rule+' · '+r.exact.length+' exact projections'+(r.exact.length?'':' · showing a minimum-error nonconstant fit when available');
 options('map',maps.map(m=>m.projection+' → '+m.macro));
 el('map').onchange=()=>{const m=maps[el('map').selectedIndex];el('mapping').textContent='Block width '+m.width+' · coarse rule '+m.macro+' · '+m.mismatches+' mismatches in '+m.cases+' inputs'};
 el('map').onchange()
}
for(const r of d.coarse){
 const b=document.createElement('button');b.textContent=r.rule;b.dataset.kind=r.exact.some(m=>m.macro!==0&&m.macro!==255)?2:r.exact.length?1:0;
 b.onclick=()=>selectLaw(r);el('grid').append(b)
}
if(d.coarse.length){selectLaw(d.coarse[90]);if(rules.includes('rule 110'))el('rule').value='rule 110'}
render();
</script></html>"""
