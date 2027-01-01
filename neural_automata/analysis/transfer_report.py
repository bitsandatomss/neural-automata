"""Portable paired intervention evidence."""

import hashlib
import json


def render(data, out):
    payload = json.dumps(data["rows"]).replace("<", r"\u003c")
    (out / "index.html").write_text(PAGE.replace("__ROWS__", payload), encoding="utf-8")
    files = ["forecasts.json", "trials.json", "REPORT.md", "index.html"]
    manifest = dict(
        schema=data["schema"],
        source_sha256=data["source_sha256"],
        command="python -m neural_automata.cli transfer --worlds "
        + str(data["exact_worlds"] // 28),
        sha256={k: hashlib.sha256((out / k).read_bytes()).hexdigest() for k in files},
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Does the edit help? · Neural Automata</title>
<style>
body{max-width:970px;background:#f6f5ee;color:#182f33;font:17px/1.55 system-ui;margin:4vh auto;padding:0 4vw}
h1{font-size:clamp(34px,5vw,60px);letter-spacing:-.05em;line-height:1.05;margin:16px 0}
small,label{font:bold 13px monospace;text-transform:uppercase;letter-spacing:.07em}
section{background:white;padding:22px;border:1px solid #d3dfd7;border-radius:14px;margin:20px 0}
select{padding:8px;background:white;border:1px solid #99ada9;border-radius:5px;font:16px monospace}
label{display:inline-block;margin:4px 12px 4px 0}svg{width:100%;font:15px monospace}p{max-width:80ch}
a{color:#067169}strong{font:600 22px monospace}#legend{display:flex;flex-wrap:wrap;gap:16px;font-weight:600}
</style>
<small>Bits &amp; Atoms / Neural Automata</small>
<h1>Does the edit help?</h1>
<p>Two changes spread in a shared digital habitat. Each improved on its immediate parent. Can either program compete with the original founder?</p>
<label>Variant <select id="variant"><option>HAFRWTF</option><option>HAHRWTF</option></select></label>
<label>Resources <select id="rain"><option value="1">Normal</option><option value=".25">Shortage</option></select></label>
<label>World <select id="seed"><option value="all">Mean</option></select></label>
<section><small>Extra occupied sites at tick 320</small><p id="verdict"></p>
<div id="legend"></div><svg viewBox="0 0 800 380" id="plot" role="img" aria-label="Population margin by tick"></svg>
<p>Above zero, the edited lineage holds more sites. The dashed line predicts its margin against the founder. Each point averages swapped starting positions. The shortage runs from tick 100 through 199.</p></section>
<section><small>Change one instruction</small><p id="edit"></p>
<p>Position 3 originally turns the program toward another site. The parent already gained a turn at position 6. In the founder, replacing position 3 removes its only turn. These tests measure the combined effect of both instructions.</p></section>
<p>Both variants came from the same parent and were selected after an earlier competition. New worlds test those two examples. The interpreter supplies execution and mutation is disabled during the duels.</p>
<a href="REPORT.md">Results and intervals</a> · <a href="trials.json">Exact trials</a> · <a href="manifest.json">Manifest</a>
<script>
const rows=__ROWS__, $=s=>document.getElementById(s);
for(const s of new Set(rows.map(r=>r.seed)))$('seed').add(new Option(s,s));
function render(){
 const group=rows.filter(r=>r.variant===$('variant').value&&r.rain===+$('rain').value&&($('seed').value==='all'||r.seed===+$('seed').value));
 const avg=(k,i=7)=>group.reduce((a,r)=>a+r[k][i],0)/group.length;
 const fmt=k=>(avg(k)>0?'+':'')+avg(k).toFixed(2);
 $('verdict').innerHTML='<strong>'+fmt('direct')+'</strong> vs parent &nbsp; <strong>'+fmt('actual')+'</strong> vs founder';
 $('edit').textContent='Parent HATRWTF → '+group[0].variant+'. The same edit on founder HATRWJF gives '+group[0].single+', with a margin of '+fmt('isolated')+' against the founder.';
 let svg='',legend='';
 for(let j=-60;j<=60;j+=20){const y=175-j*2.5;svg+='<path d="M60 '+y+'h715" stroke="'+(j?'#dce5e2':'#192b2f')+'"/><text x="15" y="'+(y+5)+'">'+j+'</text>'}
 for(let i=0;i<8;i++)svg+='<text x="'+(60+i*100)+'" y="362">'+(i+1)*40+'</text>';
 for(const [key,label,c] of [['direct','vs parent','#08776b'],['actual','vs founder','#2445ab'],['learned','forecast','#aa5018'],['isolated','single edit vs founder','#86457e']]){
 const pts=Array.from({length:8},(_,i)=>[70+i*100,175-avg(key,i)*2.5].join(',')).join(' ');
 svg+='<polyline fill="none" stroke-width="4" stroke="'+c+'" points="'+pts+'" stroke-dasharray="'+(key==='learned'?'7 5':'none')+'"/>';
 legend+='<span style="color:'+c+'">'+label+'</span>'
 }
 $('plot').innerHTML=svg;$('legend').innerHTML=legend
}
for(const k of ['seed','variant','rain'])$(k).onchange=render;render()
</script></html>"""
