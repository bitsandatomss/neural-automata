"""Offline experiment browser with an independent JavaScript replay."""

import json


def write_report(data, audits, out):
    passages = []
    for path in sorted(out.glob("passage-*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        _, name, idx, *_ = path.stem.split("-")
        passages.append(dict(population=name, id=int(idx), file=path.name,
                             **{k:v for k,v in run.items() if k!="individuals"}))
    payload = json.dumps([data, audits, passages], allow_nan=False).replace("<", r"\u003c")
    (out / "index.html").write_text(PAGE.replace("__DATA__", payload), encoding="utf-8")


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>Replication lab · Neural Automata</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1180px;padding:30px 4vw;background:#101b20;color:#e6f2ed;font:16px/1.5 system-ui}
h1{font-size:clamp(34px,5vw,60px);line-height:1.1;letter-spacing:-.05em;margin:12px 0}
h2{letter-spacing:-.03em;margin:0 0 10px}small,label,th{font:bold 12px monospace;letter-spacing:.08em;text-transform:uppercase;color:#93e7cc}
section{border:1px solid #34474c;background:#16262d;padding:22px;margin:22px 0;border-radius:15px}
p{color:#bdd0d2;max-width:85ch}select,button{background:#233b43;border:1px solid #466069;color:white;border-radius:6px;font:15px system-ui;max-width:100%;padding:8px;cursor:pointer}
button:hover,button:focus{border-color:#94eed1}button:disabled{opacity:.45}
.dual{display:grid;grid-template-columns:1.25fr 1fr;gap:22px}
canvas{width:100%;background:#0c151b;border-radius:8px;display:block}
input{width:100%;accent-color:#77ebc8}table{width:100%;white-space:nowrap;text-align:right;border-collapse:collapse}
th,td{padding:10px;border-bottom:1px solid #34474c}td:first-child,th:first-child{text-align:left}
.scroll{overflow:auto}a,strong{color:#88efcc}output{color:#f0ce88}svg{width:100%;height:160px}
#trail button{font:13px monospace;margin:2px}#specimen{max-width:100%}#status{font:14px monospace;color:#93e7cc}
@media(max-width:760px){.dual{grid-template-columns:1fr}section{padding:12px}}
</style>
<small>Neural automata &nbsp; / &nbsp; Artificial life</small>
<h1>Replication lab</h1>
<p id="settings"></p>
<section><h2>Search history</h2>
<div class="scroll"><table><thead><tr><th>Selection</th><th>Evaluations</th><th>Two waves</th><th>Additive match</th><th>HighLife match</th><th>Other</th><th>Viable edits</th><th>CA steps</th></tr></thead><tbody id="counts"></tbody></table></div>
<p>Counts exclude the five founders. A viable edit links two replicating seeds one cell apart under the same rule. Matches describe observed transitions. Several candidates can share one copying mechanism.</p>
<small>Occupied niches by generation</small>
<svg viewBox="0 0 780 150" preserveAspectRatio="none" id="chart"></svg>
<div id="legend"></div><p>Niches include failed candidates. Growth in coverage measures exploration within the chosen descriptors. It cannot establish indefinitely increasing complexity.</p></section>
<section><h2>Specimen viewer</h2>
<p><label>Population <select id="run"><option value="guided">Guided</option><option value="uniform">Uniform</option></select></label>
<label>Filter <select id="filter"><option value="pass">Two waves</option><option value="edit">Viable edits</option><option value="elite">Archive</option><option value="all">All trials</option></select></label></p>
<p><select id="specimen" aria-label="Specimen"></select></p>
<div class="dual"><div><canvas width="640" height="640" id="world"></canvas>
<input type="range" min="0" id="time" aria-label="Simulation step">
<button id="play">Play</button> <button id="first">Wave 1</button> <button id="second">Wave 2</button> <output id="step"></output></div>
<div><small>Exact replay</small><h2 id="title"></h2><p id="status"></p><p id="details"></p>
<small>Search ancestry · select to inspect</small><p id="trail"></p>
<p>Mint cells are alive. Gold cells mark exact translated copies at the verified steps. The seed starts alone on an empty plane.</p>
<details><summary>Seed and displacement vectors</summary><pre id="vectors"></pre></details></div></div></section>
<section><h2>Intervention checks</h2><p>Selected specimens undergo all connected one-cell edits that leave at least three cells. Each edit is simulated under the original rule. A separate test removes each first-wave copy and checks the expected second-wave sites.</p>
<div class="scroll"><table><thead><tr><th>Specimen</th><th>Viable edits</th><th>Removals losing a target</th><th>Clean copies at 4T</th></tr></thead><tbody id="checks"></tbody></table></div></section>
<section id="transfer"><h2>Serial passage</h2><p>Each verified daughter can enter one isolated chamber. Transfers sample daughters without replacement and apply a single connected edit with the indicated probability. Mutations and chamber selection are external. Select a run to download its complete ancestry.</p>
<div class="scroll"><table><thead><tr><th>Founder</th><th>Mutation</th><th>Cycles</th><th>Reproductive</th><th>Current shapes</th><th>Viable shapes ever</th><th>Edit depth</th></tr></thead><tbody id="passages"></tbody></table></div></section>
<a href="evolution.json">Full archive and trial history</a> · <a href="edits.json">Intervention data</a>
<script>
const [runs,audits,passages]=__DATA__, $=id=>document.getElementById(id), cfg=runs.guided.settings,
n=runs.guided.history.length, ymax=Math.max(...Object.values(runs).map(s=>s.history.at(-1).niches));
$('settings').textContent=n+' generations · '+cfg.batch+' trials per generation · period limit '+cfg.horizon+' · seed '+cfg.seed;
for(const [name,s] of Object.entries(runs)){
 const rows=s.rows.filter(r=>r.generation),passed=rows.filter(r=>r.period),color=name==='guided'?'#88efcc':'#f0ce88';
 $('counts').insertAdjacentHTML('beforeend','<tr>'+[name,rows.length,passed.length,...['additive','HighLife','other'].map(f=>passed.filter(r=>r.family===f).length),rows.filter(r=>r.inherited).length,rows.reduce((a,r)=>a+r.steps,0)].map(x=>'<td>'+x+'</td>').join('')+'</tr>');
 const pts=s.history.map((r,i)=>(5+770*i/Math.max(1,n-1))+','+(144-136*r.niches/ymax)).join(' ');
 $('chart').insertAdjacentHTML('beforeend','<polyline fill="none" stroke="'+color+'" stroke-width="3" points="'+pts+'"/>');
 $('legend').insertAdjacentHTML('beforeend','<span style="color:'+color+'">'+name+' · '+s.history.at(-1).niches+' niches &nbsp; </span>')
}
let frames=[],timer,row;
function stop(){clearInterval(timer);timer=null;$('play').textContent='Play'}
function draw(){
 const t=+$('time').value,a=frames[t],c=$('world').getContext('2d'),scale=640/a.length;
 c.clearRect(0,0,640,640);c.fillStyle=row.period&&(t===row.period||t===2*row.period)?'#f0ce88':'#88efcc';
 for(let i=0;i<a.length;i++)for(let j=0;j<a.length;j++)if(a[i][j])c.fillRect(j*scale,i*scale,scale*.93,scale*.93);
 $('step').textContent=' t = '+t+' · '+row.populations[t]+' cells'
}
function load(){
 stop();row=runs[$('run').value].rows[+$('specimen').value];
 const seed=row.pattern.split('/'), [b,s]=row.rule.split('/'),m=Math.max(seed.length,seed[0].length)+2*row.steps+4;
 const blank=()=>Array.from({length:m},()=>new Uint8Array(m));let a=blank();
 seed.forEach((r,i)=>[...r].forEach((v,j)=>a[i+row.steps+2][j+row.steps+2]=+(v==='#')));
 frames=[a];
 for(let t=1;t<=row.steps;t++){
  const next=blank();let count=0;
  for(let i=1;i<m-1;i++)for(let j=1;j<m-1;j++){
   let k=-a[i][j];for(let y=i-1;y<=i+1;y++)for(let x=j-1;x<=j+1;x++)k+=a[y][x];
   count+=next[i][j]=+(a[i][j]?s:b).includes(String(k))
  }
  if(count!==row.populations[t])throw Error('Replay mismatch at '+t);
  frames.push(next);a=next
 }
 $('time').max=row.steps;$('time').value=row.period||0;$('title').textContent='#'+row.id+' · '+row.rule;
 $('status').textContent=row.period?'T = '+row.period+' · '+row.first.length+' then '+row.second.length+' copies':'No two-wave witness';
 $('details').textContent='Generation '+row.generation+' · '+row.populations[0]+' seed cells · peak '+row.peak+'. Compatible controls: '+(row.compatible.join(', ')||'none')+'.';
 $('vectors').textContent=seed.join(String.fromCharCode(10))+String.fromCharCode(10)+JSON.stringify([row.first,row.second],null,1);
 $('first').disabled=$('second').disabled=!row.period;
 $('trail').replaceChildren();let p=row;
 while(p){const id=p.id,btn=document.createElement('button');btn.textContent='#'+id;btn.onclick=()=>choose(id);$('trail').prepend(btn);p=runs[$('run').value].rows[p.parent]}
 draw()
}
function choose(id){$('filter').value='all';list(id)}
function list(id){
 const s=runs[$('run').value],filter=$('filter').value,ids=new Set(Object.values(s.archive));
 let items=s.rows.filter(r=>filter==='all'||(filter==='pass'&&r.period)||(filter==='edit'&&r.inherited)||(filter==='elite'&&ids.has(r.id)));
 if(!items.length){$('filter').value='all';items=s.rows}
 $('specimen').replaceChildren(...items.map(r=>new Option('#'+r.id+' · '+r.rule+' · '+r.populations[0]+' cells · '+(r.period?'T='+r.period:'unverified'),r.id)));
 if(id!==undefined)$('specimen').value=id;load()
}
$('run').onchange=$('filter').onchange=()=>list();$('specimen').onchange=load;
$('time').oninput=()=>{stop();draw()};
$('first').onclick=()=>{stop();$('time').value=row.period;draw()};
$('second').onclick=()=>{stop();$('time').value=2*row.period;draw()};
$('play').onclick=()=>{if(timer)return stop();$('play').textContent='Pause';timer=setInterval(()=>{$('time').value=(+$('time').value+1)%frames.length;draw()},190)};
for(const a of audits){
 const tr=$('checks').insertRow(),btn=document.createElement('button');btn.textContent=a.population+' #'+a.id+' · '+a.rule;
 btn.onclick=()=>{$('run').value=a.population;choose(a.id);$('specimen').scrollIntoView()};tr.insertCell().append(btn);
 tr.insertCell().textContent=a.viable+' / '+a.edits.length;tr.insertCell().textContent=a.ablations.filter(b=>b.lost.length).length+' / '+a.ablations.length;
 tr.insertCell().textContent=a.later.length
}
$('transfer').hidden=!passages.length;
for(const p of passages){
 const tr=$('passages').insertRow(),link=document.createElement('a'),last=p.history.at(-1);
 link.href='./'+encodeURIComponent(p.file);link.textContent=p.population+' #'+p.id+' · seed '+p.seed;tr.insertCell().append(link);
 for(const value of [Math.round(100*p.mutation)+'%',last.cycle+'/'+p.cycles,last.reproductive+'/'+last.size,last.diversity,last.cumulative,last.depth])tr.insertCell().textContent=value
}
list()
</script></html>"""
