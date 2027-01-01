"""Offline replay of recorded digital habitats."""

import json
from statistics import mean


def report(data, out):
    trials = data["trials"]
    totals = []
    for name in trials[0]["arms"]:
        arms = [t["arms"][name] for t in trials]
        totals.append(
            [
                name,
                sum(a["hits"] for a in arms),
                sum(a["confirmed"] for a in arms),
                round(mean(a["effect_mae"] for a in arms), 3)
                if "effect_mae" in arms[0]
                else "—",
            ]
        )
    payload = json.dumps(
        [data, totals, round(mean(t["zero_effect_mae"] for t in trials), 3)]
    ).replace("<", r"\u003c")
    (out / "index.html").write_text(PAGE.replace("__DATA__", payload), encoding="utf-8")


PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Shared habitat · Neural Automata</title>
<style>
*{box-sizing:border-box}body{background:#101a20;color:#e9f2eb;font:16px/1.55 system-ui;max-width:1150px;margin:auto;padding:32px 4vw}
h1{font-size:clamp(36px,5vw,60px);letter-spacing:-.055em;margin:0}h2{letter-spacing:-.03em;margin:0}
small,label,th{font:600 12px monospace;text-transform:uppercase;color:#8ce4c5;letter-spacing:.07em}
section{padding:22px;border-radius:16px;background:#172931;margin:22px 0;border:1px solid #32464d}
.grid{display:grid;grid-template-columns:1.25fr 1fr;gap:24px}
canvas{display:block;width:100%;cursor:crosshair}p{color:#b4cbd1;max-width:90ch}
select,button{background:#1c343e;color:white;border:1px solid #526d75;padding:9px;border-radius:6px;font:15px system-ui;cursor:pointer}
input{width:100%;accent-color:#8ce4c5}strong,a{color:#8ce4c5}pre{white-space:pre-wrap;overflow-wrap:anywhere;color:#f3d28d}
table{width:100%;text-align:right;border-collapse:collapse}td,th{padding:8px;border-bottom:1px solid #364b53}td:first-child,th:first-child{text-align:left}
.scroll{overflow:auto}#summary{font:16px monospace;line-height:1.8}svg{width:100%;height:110px}
@media(max-width:740px){.grid{grid-template-columns:1fr}section{padding:12px}}
</style>
<small>Neural automata &nbsp; / &nbsp; Digital ecology</small><h1>Life on a shared grid</h1>
<p>Four founders compete for the same 144 sites. A program must reserve a neighboring site, write each instruction and release a complete offspring. Every frame comes from the exact simulation.</p>
<section><div class="grid"><div>
<canvas width="600" height="600" id="grid" aria-label="Recorded habitat"></canvas>
<input id="tick" type="range" min="0" aria-label="Frame"><button id="play">Play</button> <output id="time"></output>
</div><div>
<label>Seed <select id="seed"></select></label> <label>Condition <select id="mode"></select></label>
<p id="summary"></p>
<small>Population over time · 0 to 144</small><svg id="line" viewBox="0 0 360 110" preserveAspectRatio="none"></svg>
<p>Color tracks founding lineage. White centers flag changed tapes. Gold bars show construction. Brighter ground holds more food.</p>
<small>Inspect a site</small><pre id="detail"></pre>
<p>H harvests, A reserves, T turns, R reads, W writes, J loops, F releases and X waits. An individual executes one instruction per tick.</p>
</div></div></section>
<section><h2>Population controls</h2><p>Final counts for the selected seed. Inherited variants count distinct changed programs that subsequently made a faithful copy during the run.</p>
<div class="scroll"><table><thead><tr><th>Condition</th><th>Living</th><th>Births</th><th>Depth</th><th>Inherited variants</th></tr></thead><tbody id="controls"></tbody></table></div></section>
<section><h2>Which programs persist under shortage?</h2>
<p id="intro"></p><div class="scroll"><table><thead><tr><th>Policy</th><th>Hits</th><th>Confirmed</th><th>Effect MAE</th></tr></thead><tbody id="results"></tbody></table></div>
<p id="score"></p><p>Confirmation requires passing four of six fresh tests across three environments and both starting orientations. Counts include shared initial trials and may include the founder program. Policies replay the same exact archive.</p>
<small>Retested programs · selected seed</small><pre id="winners"></pre>
<label>Model <select id="model"><option>fixed</option><option>adaptive</option><option>active</option></select></label>
<label>Held-out program <select id="test"></select></label>
<p>Candidate lineage size with and without shortage. Solid lines show exact counts, dashed lines show forecasts. Mint indicates normal conditions and amber indicates shortage. Vertical scale runs from 0 to 64.</p>
<svg id="forecast" viewBox="0 0 360 110" preserveAspectRatio="none"></svg><pre id="errors"></pre></section>
<section><h2>Did inherited changes help?</h2>
<p>These variants arose during baseline runs and made at least one faithful copy. Each competed against its immediate parent program with further mutation disabled. The margin counts extra sites held by the variant at tick 320, averaged across swapped positions. Select a column by reading across the four independent worlds.</p>
<div class="scroll"><table><thead><tr><th>Parent → variant</th><th>World 1</th><th>World 2</th><th>World 3</th><th>World 4</th><th>Mean</th></tr></thead><tbody id="variants"></tbody></table></div></section>
<a href="ecology.json">Download trajectories, interventions and ancestry</a>
<script>
const [data,totals,zero]=__DATA__, $=id=>document.getElementById(id), colors=['#82ebc5','#95b6ff','#efa887','#d5a1ff'];
let tr,world,site,timer;
function options(id,list){$(id).replaceChildren(...list.map((s,i)=>new Option(s,i)))}
function row(id,items){const r=$(id).insertRow();for(const v of items)r.insertCell().textContent=v}
function line(id,values,max,color,dash=false){
 const pts=values.map((v,i)=>[i*360/(values.length-1),105-Math.min(max,v)*100/max].join(',')).join(' ');
 $(id).insertAdjacentHTML('beforeend','<polyline points="'+pts+'" fill="none" stroke="'+color+'" stroke-width="2.5" stroke-dasharray="'+(dash?'5 4':'none')+'"/>')
}
function draw(){
 const frame=world.frames[+$('tick').value],ctx=$('grid').getContext('2d');
 $('time').textContent='Tick '+frame.t+' / '+data.steps;
 $('summary').textContent=frame.live+' alive · '+frame.types+' tapes · '+frame.births+' births · depth '+frame.depth+' · '+frame.transmitting+' inherited variants';
 ctx.fillStyle='#0e1b22';ctx.fillRect(0,0,600,600);
 const x=i=>50*(i%12),y=i=>50*Math.floor(i/12);
 [...frame.food].forEach((v,i)=>{ctx.fillStyle='rgb(25,'+(42+5*v)+','+(48+5*v)+')';ctx.fillRect(x(i)+1,y(i)+1,48,48)});
 if(site==null&&frame.agents.length)site=world.records[frame.agents[0][0]].site;
 $('detail').textContent='Empty site';
 for(const [id,target,n,energy,pc] of frame.agents){
  let r=world.records[id],s=r.site;
  ctx.fillStyle=colors[r.founder];ctx.beginPath();ctx.arc(x(s)+25,y(s)+25,7+energy/4,0,7);ctx.fill();
  if(r.changed){ctx.fillStyle='white';ctx.fillRect(x(s)+22,y(s)+22,6,6)}
  if(target!==null){ctx.fillStyle='#f3ce85';ctx.fillRect(x(target)+6,y(target)+23,3+35*n/r.tape.length,5)}
  if(s===site){
   let ancestry=[];for(let p=r;p;p=world.records[p.parent])ancestry.unshift(p.id);
   $('detail').textContent='#'+id+'   '+r.tape+'   next '+r.tape[pc]+'\nEnergy '+energy+'   written '+n+'/'+r.tape.length+'\n'+ancestry.join(' → ')
  }
 }
 ctx.strokeStyle='white';ctx.lineWidth=2;if(site!=null)ctx.strokeRect(x(site)+2,y(site)+2,46,46);
 $('line').replaceChildren();line('line',world.frames.map(f=>f.live),144,colors[0]);
 const u=360*frame.t/data.steps;$('line').insertAdjacentHTML('beforeend','<path stroke="white" d="M'+u+' 0v110"/>')
}
function compare(){
 const i=+$('test').value,m=tr.arms[$('model').value],a=tr.archive[40+i],p=m.predictions[i];
 $('forecast').replaceChildren();
 for(let j=0;j<2;j++){line('forecast',a[j].slice(1).map(r=>r.candidate),64,colors[2*j]);line('forecast',p[j].map(v=>v[0]),64,colors[2*j],true)}
 $('errors').textContent='Seed-level MAE across all eight test tapes\n'+data.fields.map((f,k)=>f+' '+m.mae[k].toFixed(2)).join(' · ')
}
function stop(){clearInterval(timer);timer=null;$('play').textContent='Play'}
function load(){
 stop();tr=data.trials[+$('seed').value];world=Object.values(tr.controls)[+$('mode').value];
 $('tick').max=world.frames.length-1;$('tick').value=Math.min(75,world.frames.length-1);site=null;
 $('controls').replaceChildren();for(const [k,w] of Object.entries(tr.controls)){const f=w.frames.at(-1);row('controls',[k,f.live,f.births,f.depth,f.transmitting])}
 $('winners').textContent=Object.entries(tr.validation).map(([i,r])=>tr.tapes[i]+'   '+r.passes+'/6').join('\n')||'No qualifying programs';
 options('test',tr.tapes.slice(40));compare();draw()
}
options('seed',data.trials.map(t=>t.seed));options('mode',Object.keys(data.trials[0].controls));
$('intro').textContent='Each policy selects 16 of 40 programs per seed across '+data.trials.length+' seeds. A hit retains at least 16 of 64 sites at tick 320 in both conditions.';
$('score').textContent='Effect MAE measures error in the predicted change in lineage size on held-out tapes. Always predicting no change scores '+zero+'. Lower is better.';
for(const values of totals)row('results',values);
for(const r of [...data.variants].sort((a,b)=>b.mean_margin-a.mean_margin))row('variants',[r.parent+' → '+r.variant,...r.margins,r.mean_margin.toFixed(2)]);
$('seed').onchange=$('mode').onchange=load;$('test').onchange=$('model').onchange=compare;
$('tick').oninput=()=>{stop();draw()};$('grid').onclick=e=>{stop();const r=e.target.getBoundingClientRect();site=Math.floor(12*(e.clientY-r.top)/r.height)*12+Math.floor(12*(e.clientX-r.left)/r.width);draw()};
$('play').onclick=()=>{if(timer)return stop();$('play').textContent='Pause';timer=setInterval(()=>{$('tick').value=(+$('tick').value+1)%world.frames.length;draw()},90)};
load()
</script></html>"""
