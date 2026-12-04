"""Build dashboard.html from runs/ and versions/ (AGENT-BRIEF.md section 7).

One static file, no external scripts. run.py calls this after every run.
Row-level details are shown for train runs only: test errors must not guide the tuning.
"""
import csv
import json
from pathlib import Path

import clients
import score

ROOT = Path(__file__).resolve().parent
BUCKETS = [("below 0.5", 0, .5), ("0.5–0.7", .5, .7), ("0.7–0.8", .7, .8), ("0.8–0.9", .8, .9),
           ("0.9–0.95", .9, .95), ("0.95–0.99", .95, .99), ("0.99 and up", .99, 9)]
FULL = 200  # rows in a complete run
MIN_NOISE = 0.01


def load(folder, pattern):
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / folder).glob(pattern))]


def calibration(predictions):
    out = []
    for name, low, high in BUCKETS:
        rows = [p for p in predictions if low <= p["confidence"] < high]
        out.append({"name": name, "n": len(rows), "share": len(rows) / len(predictions),
                    "accuracy": score.accuracy(rows) if rows else None})
    return out


def mean(values):
    return sum(values) / len(values)


def build():
    versions = {v["id"]: v for v in load("versions", "v*.json")}
    runs = load("runs", "r[0-9]*.json")
    with open(ROOT / "data" / "train.csv", encoding="utf-8", newline="") as f:
        texts = {r["id"]: r["text"] for r in csv.DictReader(f)}

    items = []
    for r in runs:
        v = versions.get(r["version"], {})
        item = {k: r.get(k) for k in ("id", "version", "split", "comment", "n", "failed", "accuracy",
                                      "macro_f1", "cost_usd", "cost_per_1000", "cost_is_estimate")}
        item.update(engine=v.get("engine", "?"), model=v.get("model") or v.get("agent_model") or "?",
                    change=v.get("comment", ""), aborted=bool(r.get("aborted")),
                    full=r["n"] >= FULL and not r.get("aborted"))
        if r["split"] == "train":
            p = r["predictions"]
            item["detail"] = {
                "confusion": r["confusion"],
                "pairs": score.top_pairs(p, 5),
                "worst": [{"id": w["id"], "text": texts[w["id"]], "label": w["label"],
                           "pred": w["pred"] or score.FAILED, "confidence": w["confidence"]}
                          for w in score.worst(p, 15)],
                "calibration": calibration(p) if all(x["confidence"] is not None for x in p) else None}
        items.append(item)

    train = [r for r in items if r["split"] == "train" and r["full"]]
    test = [r for r in items if r["split"] == "test" and r["full"]]
    best = max(train, key=lambda r: r["accuracy"], default=None)
    best_test = max(test, key=lambda r: r["accuracy"], default=None)
    first = [r["accuracy"] for r in train if r["version"] == "v001"][:2]
    noise = max(MIN_NOISE, abs(first[0] - first[1]) if len(first) == 2 else 0)

    # The summary follows the version marked final, if any: the highest single run can be luck.
    final = next((v["id"] for v in versions.values() if v.get("final") and v["engine"] == "jev"), None)
    chosen = final if any(r["version"] == final for r in train) else best and best["version"]
    if not best:
        sentence = "No complete run yet."
    elif chosen == "v001":
        sentence = (f"The plain starting descriptions (v001) are still the best: right on "
                    f"{round(best['accuracy'] * best['n'])} of {best['n']} training messages in the best run."
                    + (" No improvement has been tried yet." if len({r['version'] for r in train}) == 1 else ""))
    else:
        now = mean([r["accuracy"] for r in train if r["version"] == chosen])
        sentence = f"{'Chosen version' if chosen == final else 'What worked best'}: {chosen} ({versions[chosen]['comment'].rstrip('.')}). "
        if first:
            gain = now - mean(first)
            sentence += (f"It is right {now:.1%} of the time on the training messages, against "
                         f"{mean(first):.1%} for the starting version. That gain of {gain * 100:.1f} points is "
                         + ("bigger than" if gain > noise else "within") + " the range that luck alone explains.")
        checks = [r["accuracy"] for r in test if r["version"] == chosen]
        sentence += f" On the test messages it scored {mean(checks):.1%}" if checks else " It is not checked on test yet."
        start = [r["accuracy"] for r in test if r["version"] == "v001"]
        if checks:
            sentence += f", against {mean(start):.1%} for the starting version." if start else "."

    data = {"runs": items, "best": best and best["id"], "bestTest": best_test and best_test["id"],
            "latest": items[-1]["id"] if items else None, "noise": noise, "sentence": sentence,
            "labels": list(clients.load_intents()),  # file order keeps lookalike intents side by side
            "spend": sum(r["cost_usd"] for r in items if not r["cost_is_estimate"])}
    cascade = ROOT / "cascade.json"
    data["cascade"] = json.loads(cascade.read_text(encoding="utf-8")) if cascade.exists() else None
    cascade2 = ROOT / "cascade_models.json"
    data["cascade2"] = json.loads(cascade2.read_text(encoding="utf-8")) if cascade2.exists() else None
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    (ROOT / "dashboard.html").write_text(PAGE.replace("__DATA__", payload), encoding="utf-8")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Experiment dashboard</title>
<style>
:root{color-scheme:light;--page:#f6f6f5;--surface:#fff;--ink:#191919;--ink2:#666;--line:#e4e4e2;
--train:#257de0;--test:#f47230;--agent:#00b894;--band:rgba(37,125,224,.12)}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){color-scheme:dark;--page:#111;--surface:#191919;
--ink:#efefef;--ink2:#9c9c9c;--line:#333;--train:#338ced;--test:#e76624;--agent:#00a888;--band:rgba(51,140,237,.18)}}
:root[data-theme=dark]{color-scheme:dark;--page:#111;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--line:#333;
--train:#338ced;--test:#e76624;--agent:#00a888;--band:rgba(51,140,237,.18)}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1080px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:24px;margin:0 0 16px}h2{font-size:18px;margin:0 0 4px}h3{font-size:16px;margin:28px 0 4px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:20px;margin-top:16px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:16px}
.tiles .card{margin:0}.tile-label{color:var(--ink2);font-size:14px}
.tile-value{font-size:32px;font-weight:600;line-height:1.25}.hero .tile-value{font-size:48px;line-height:1.1}
.tile-note,.how{color:var(--ink2);font-size:14px}.how{margin:4px 0 12px}
.say{font-size:18px;margin:16px 0 0}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px}
th{text-align:left;font-weight:600;color:var(--ink2);vertical-align:bottom}
th,td{padding:8px 10px;border-bottom:1px solid var(--line)}td{vertical-align:top}
.num{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
#runs td{color:var(--ink2)}#runs tr.on td{color:var(--ink)}#runs tr.best td{background:var(--band);font-weight:600}
#c2table tr.best td{background:var(--band);font-weight:600}
#runs .what{min-width:200px}#runs th.num{white-space:normal;min-width:76px}#runs th,#runs td{padding:8px 6px}
.badge{display:inline-block;border:1px solid currentColor;border-radius:99px;padding:0 8px;font-size:12px;font-weight:600;white-space:nowrap;margin:2px 4px 0 0}
.legend{display:flex;flex-wrap:wrap;gap:16px;font-size:14px;color:var(--ink2);margin:8px 0}
.legend span{display:inline-flex;align-items:center;gap:6px}
.key{width:18px;height:2px;display:inline-block}.key.box{height:12px;border-radius:2px}.key.dot{width:10px;height:10px;border-radius:50%}
svg{display:block;width:100%}svg text{fill:var(--ink2);font-size:12px}svg text.end{fill:var(--ink);font-weight:600}
svg g.pt{cursor:default;outline:none}svg g.pt:focus-visible .ring{stroke:var(--ink)}
#tip{position:fixed;pointer-events:none;display:none;background:var(--surface);border:1px solid var(--line);border-radius:8px;
padding:8px 12px;font-size:13px;box-shadow:0 4px 16px rgba(0,0,0,.18);max-width:280px;z-index:9}
#tip strong{display:block;font-size:16px}
details>summary{cursor:pointer;font-size:18px;font-weight:600}
select{font:inherit;padding:6px 8px;border-radius:8px;border:1px solid var(--line);background:var(--surface);color:var(--ink);max-width:100%}
#matrix th,#matrix td{padding:4px;font-size:12px}#matrix td{text-align:center;border:2px solid var(--surface);min-width:36px;font-variant-numeric:tabular-nums}
#matrix thead th{writing-mode:vertical-rl;transform:rotate(180deg);text-align:left;white-space:nowrap;border:0}
#matrix tbody th{white-space:nowrap;border:0;text-align:right}#matrix{width:auto}
#matrix .ok{background:var(--line);color:var(--ink2)}
.bar{height:10px;background:var(--train);border-radius:0 4px 4px 0;min-width:1px}.barcell{width:40%;min-width:120px;vertical-align:middle}
</style></head><body><main>
<h1>How well does the sorter work?</h1>
<div class="tiles" id="tiles"></div>
<p class="say" id="say"></p>

<section class="card"><h2>How often it's right, run by run</h2>
<div class="legend" id="legend"></div><div id="chart"></div>
<p class="how" id="charthow"></p></section>

<section class="card"><h2>Every run</h2>
<p class="how">Newest first. The shaded row is the best run on the training messages.</p>
<div class="scroll"><table id="runs"></table></div></section>

<details class="card"><summary>Details: where it goes wrong, and can we trust its confidence?</summary>
<p><label>Run to look at: <select id="pick"></select></label></p>
<p class="how">Only training runs are listed. The test set is a check, so its mistakes stay hidden.</p>
<h3>Most common mix-ups</h3><p class="how">How to read: the correct intent, what it answered instead, and how many times.</p>
<div class="scroll"><table id="pairs"></table></div>
<h3>Which intents get mixed up (confusion matrix)</h3>
<p class="how">How to read: each row is the correct intent, each column is the answer given. Grey squares are right answers. Blue squares are mistakes: the stronger the blue, the more mistakes.</p>
<div class="scroll"><table id="matrix"></table></div>
<h3>Does higher confidence mean more often right? (calibration)</h3>
<p class="how">How to read: if the confidence can be trusted, the bars get longer from top to bottom. Rows with few messages are mostly luck.</p>
<div class="scroll"><table id="calib"></table></div>
<h3>Most confident mistakes</h3><p class="how">How to read: wrong answers, the ones it was surest about first. Some may be odd labels rather than real mistakes.</p>
<div class="scroll"><table id="worst"></table></div>
</details>
<details class="card" id="cascade" hidden><summary>Cascade: is it worth asking the coding agent about the unsure messages?</summary>
<p id="cascadesay"></p><div class="legend" id="clegend"></div><div id="cchart"></div>
<p class="how">How to read: each blue dot is one threshold T on the training messages. Messages where the decision model's confidence is below T go to the coding agent. Further up is more often right, further right is more expensive. The cost includes an estimate for the agent part.</p>
<div class="scroll"><table id="ctable"></table></div></details>
<details class="card" id="cascade2" hidden><summary>Cascade 2: can a cheap decision model handle the easy messages?</summary>
<p id="c2say"></p><div class="legend" id="c2legend"></div><div id="c2chart"></div>
<p class="how" id="c2how"></p>
<div class="scroll"><table id="c2table"></table></div></details>
</main><div id="tip" role="status"></div>
<script id="data" type="application/json">__DATA__</script>
<script>
const D=JSON.parse(document.getElementById('data').textContent),$=id=>document.getElementById(id);
const pct=x=>x==null?'–':(x*100).toFixed(1)+'%',usd=x=>'$'+x.toFixed(4),byId=id=>D.runs.find(r=>r.id===id);
const est=r=>r.cost_is_estimate?' (estimate)':'';
function el(tag,text,cls,parent){const e=document.createElement(tag);if(text!=null)e.textContent=text;if(cls)e.className=cls;if(parent)parent.append(e);return e}
function table(id,heads,rows){const t=$(id);t.replaceChildren();const h=el('tr',null,null,el('thead',null,null,t));
 heads.forEach(([x,c])=>el('th',x,c,h));const b=el('tbody',null,null,t);
 rows.forEach(cells=>{const tr=el('tr',null,null,b);cells.forEach((x,i)=>{const td=el('td',null,heads[i][1],tr);x instanceof Node?td.append(x):td.textContent=x})});return b}
const engine=r=>r.engine==='jev'?'Decision model':r.engine==='agent'?'Coding agent (blind)':r.engine;

// Summary
const best=byId(D.best),bt=byId(D.bestTest);
function tile(label,value,note,hero){const c=el('div',null,'card'+(hero?' hero':''),$('tiles'));el('div',label,'tile-label',c);el('div',value,'tile-value',c);el('div',note,'tile-note',c)}
if(bt)tile('Best test accuracy',pct(bt.accuracy),`right on messages not used for tuning (${bt.version})`,true);
else tile('Best train accuracy',pct(best&&best.accuracy),best?`right on the training messages (${best.version})`:'no run yet',true);
const c=bt||best;
tile('Its cost per 1,000 messages',c?usd(c.cost_per_1000):'–','limit for Best value: $0.08'+(c?est(c):''));
if(bt)tile('Best train accuracy',pct(best&&best.accuracy),best?best.version:'');else tile('Test accuracy','–','not checked yet');
tile('Runs so far',D.runs.length,`$${D.spend.toFixed(3)} spent on them in total`);
$('say').textContent=D.sentence;

// Runs table
const body=table('runs',[['Run'],['Version'],['Engine and model'],['Messages'],['What changed','what'],["How often it's right (accuracy)",'num'],['Balanced score (macro-F1)','num'],['Cost per 1,000','num'],['Failed rows','num']],
 [...D.runs].reverse().map(r=>{const id=el('div',r.id);if(r.id===D.best)el('span','Best on train','badge',id);if(r.id===D.latest)el('span','Latest','badge',id);
 const w=el('div',r.change);if(r.comment&&r.comment!==r.change)el('div','Run note: '+r.comment,'tile-note',w);
 return[id,r.version,engine(r)+', '+r.model,r.split+(r.full?'':` (${r.n} rows${r.aborted?', stopped early':''})`),w,pct(r.accuracy),r.macro_f1.toFixed(3),usd(r.cost_per_1000)+est(r),r.failed]}));
[...D.runs].reverse().forEach((r,i)=>{const k=body.rows[i].classList;if(r.id===D.best)k.add('on','best');if(r.id===D.latest)k.add('on')});

// Line chart
const series=[{name:'Train',color:'var(--train)',f:r=>r.engine!=='agent'&&r.split==='train',line:1},
 {name:'Test',color:'var(--test)',f:r=>r.engine!=='agent'&&r.split==='test',line:1},
 {name:'Coding agent (blind)',color:'var(--agent)',f:r=>r.engine==='agent',line:0}]
 .map(s=>({...s,pts:D.runs.map((r,i)=>({r,i})).filter(p=>s.f(p.r)&&p.r.full)})).filter(s=>s.pts.length);
series.forEach(s=>{const x=el('span',null,null,$('legend'));el('i',null,'key'+(s.line?'':' dot'),x).style.background=s.color;x.append(s.name)});
if(best){const x=el('span',null,null,$('legend'));el('i',null,'key box',x).style.background='var(--band)';x.append(`Luck zone: best train run ± ${(D.noise*100).toFixed(1)} points`)}
const NS='http://www.w3.org/2000/svg';
function s(tag,a,parent,text){const e=document.createElementNS(NS,tag);for(const k in a)e.setAttribute(k,a[k]);if(text!=null)e.textContent=text;parent.append(e);return e}
function tip(r,x,y){const t=$('tip');t.replaceChildren();el('strong',pct(r.accuracy),null,t);el('div',`${r.id} · ${r.version} · ${r.split}${r.full?'':` (${r.n} rows)`}`,null,t);el('div',r.change,'tile-note',t);
 t.style.display='block';t.style.left=Math.max(8,Math.min(x+14,innerWidth-t.offsetWidth-8))+'px';t.style.top=Math.max(8,y-t.offsetHeight-12)+'px'}
const hide=()=>$('tip').style.display='none';
function draw(){const box=$('chart');box.replaceChildren();if(!series.length)return;
 const W=Math.max(box.clientWidth,280),H=280,L=44,R=56,T=16,B=30,vals=series.flatMap(x=>x.pts.map(p=>p.r.accuracy));
 if(best)vals.push(best.accuracy-D.noise,best.accuracy+D.noise);
 let lo=Math.max(0,Math.floor((Math.min(...vals)-.01)*20)/20),hi=Math.min(1,Math.ceil((Math.max(...vals)+.01)*20)/20);
 const n=D.runs.length,X=i=>n===1?(L+W-R)/2:L+16+i*(W-L-R-32)/(n-1),Y=v=>T+(hi-v)/(hi-lo)*(H-T-B);
 const g=s('svg',{viewBox:`0 0 ${W} ${H}`,height:H,role:'group','aria-label':'Accuracy of each run'},box);
 const step=hi-lo>.3?.1:hi-lo>.12?.05:.02;
 for(let v=Math.ceil(lo/step-1e-9)*step;v<=hi+1e-9;v+=step){s('line',{x1:L,x2:W-R,y1:Y(v),y2:Y(v),stroke:'var(--line)'},g);s('text',{x:L-8,y:Y(v)+4,'text-anchor':'end'},g,Math.round(v*100)+'%')}
 if(best){const a=Math.min(hi,best.accuracy+D.noise),b=Math.max(lo,best.accuracy-D.noise);s('rect',{x:L,width:W-R-L,y:Y(a),height:Y(b)-Y(a),fill:'var(--band)'},g)}
 const every=Math.ceil(n/Math.max(1,Math.floor((W-L-R)/52)));
 D.runs.forEach((r,i)=>{if(i%every===0)s('text',{x:X(i),y:H-8,'text-anchor':'middle'},g,r.id)});
 const cross=s('line',{y1:T,y2:H-B,stroke:'var(--ink2)',visibility:'hidden'},g);
 const ends=[];
 series.forEach(q=>{if(q.line)s('polyline',{points:q.pts.map(p=>X(p.i)+','+Y(p.r.accuracy)).join(' '),fill:'none',stroke:q.color,'stroke-width':2,'stroke-linejoin':'round'},g);
  q.pts.forEach(p=>{const big=p.r.id===D.best||p.r.id===D.latest,k=s('g',{class:'pt',tabindex:0,role:'img','aria-label':`${p.r.id}, ${p.r.version}, ${p.r.split}: ${pct(p.r.accuracy)}`},g);
   s('circle',{class:'ring',cx:X(p.i),cy:Y(p.r.accuracy),r:big?7:5,fill:q.color,stroke:'var(--surface)','stroke-width':2},k);
   k.addEventListener('focus',()=>{const b=k.getBoundingClientRect();tip(p.r,b.right,b.top)});k.addEventListener('blur',hide)});
  const e=q.pts[q.pts.length-1];ends.push({x:X(e.i)+11,y:Y(e.r.accuracy)+4,t:pct(e.r.accuracy)})});
 ends.forEach((e,i)=>{if(!ends.slice(0,i).some(o=>Math.abs(o.x-e.x)<48&&Math.abs(o.y-e.y)<14))s('text',{x:e.x,y:e.y,class:'end'},g,e.t)});
 g.addEventListener('pointermove',ev=>{const b=g.getBoundingClientRect(),mx=(ev.clientX-b.left)*W/b.width;let m=null;
  series.forEach(q=>q.pts.forEach(p=>{if(!m||Math.abs(X(p.i)-mx)<Math.abs(X(m.i)-mx))m=p}));
  cross.setAttribute('x1',X(m.i));cross.setAttribute('x2',X(m.i));cross.setAttribute('visibility','visible');tip(m.r,ev.clientX,ev.clientY)});
 g.addEventListener('pointerleave',()=>{cross.setAttribute('visibility','hidden');hide()});
 $('charthow').textContent=`How to read: higher is better, and each dot is one run. A run inside the shaded luck zone is not clearly different from the best one. The scale starts at ${Math.round(lo*100)}%, not 0.`}
draw();addEventListener('resize',draw);

// Details of one train run
const pick=$('pick');D.runs.filter(r=>r.detail).reverse().forEach(r=>{const o=el('option',`${r.id} · ${r.version} · ${pct(r.accuracy)}${r.id===D.best?' · best on train':''}${r.id===D.latest?' · latest':''}`,null,pick);o.value=r.id});
function show(){const r=byId(pick.value);if(!r)return;const d=r.detail;
 table('pairs',[['Correct intent'],['It answered'],['Times','num']],d.pairs);
 const m=$('matrix');m.replaceChildren();const cols=[...D.labels];if(Object.values(d.confusion).some(x=>x['(failed)']))cols.push('(failed)');
 const h=el('tr',null,null,el('thead',null,null,m));el('td','',null,h);cols.forEach(x=>el('th',x,null,h));
 let max=1;D.labels.forEach(t=>cols.forEach(p=>{if(t!==p)max=Math.max(max,(d.confusion[t]||{})[p]||0)}));
 const b=el('tbody',null,null,m);D.labels.forEach(t=>{const tr=el('tr',null,null,b);el('th',t,null,tr);cols.forEach(p=>{const k=(d.confusion[t]||{})[p]||0,td=el('td',k||'',t===p?'ok':'',tr);
  td.title=`Correct: ${t}. Answered: ${p}. ${k} times`;if(k&&t!==p)td.style.background=`color-mix(in srgb, var(--train) ${15+50*k/max}%, var(--surface))`})});
 if(d.calibration)table('calib',[['Confidence'],['Messages','num'],['Share of messages','num'],["How often it's right",'num'],['','barcell']],d.calibration.map(x=>{const q=el('div',null,x.n?'bar':'');q.style.width=(x.accuracy||0)*100+'%';return[x.name,x.n,pct(x.share),pct(x.accuracy),q]}));
 else table('calib',[['']],[['This run has no confidence: only the decision model gives one.']]);
 table('worst',[['Row'],['Message'],['Correct intent'],['It answered'],['Confidence','num']],d.worst.map(w=>[w.id,w.text,w.label,w.pred,w.confidence==null?'–':w.confidence.toFixed(2)]))}
if(D.best)pick.value=D.best;pick.addEventListener('change',show);show();

// Accuracy against cost. pts: {n, a, c, col, big, lab, pos: right|left|above|below|belowright}
function scatter(box,pts,xlabel,cap){box.replaceChildren();if(!box.clientWidth)return;const W=Math.max(box.clientWidth,280),H=300,L=44,R=20,T=26,B=46;
 const as=pts.map(p=>p.a),cs=pts.map(p=>p.c),lo=Math.floor((Math.min(...as)-.011)*100)/100,hi=Math.min(1,Math.ceil((Math.max(...as)+.011)*100)/100);
 const top=Math.max(cap||0,...cs),step=top>.06?.05:.01,mx=Math.max(cap?.1:step,Math.ceil(top/step-1e-9)*step);
 const X=v=>L+v/mx*(W-L-R),Y=v=>T+(hi-v)/(hi-lo)*(H-T-B),g=s('svg',{viewBox:`0 0 ${W} ${H}`,height:H,role:'group','aria-label':'Accuracy against cost per 1,000 messages'},box);
 for(let v=lo;v<=hi+1e-9;v+=.01){s('line',{x1:L,x2:W-R,y1:Y(v),y2:Y(v),stroke:'var(--line)'},g);s('text',{x:L-8,y:Y(v)+4,'text-anchor':'end'},g,Math.round(v*100)+'%')}
 for(let v=0;v<=mx+1e-9;v+=step)s('text',{x:X(v),y:H-B+18,'text-anchor':'middle'},g,'$'+v.toFixed(2));
 s('text',{x:(L+W-R)/2,y:H-6,'text-anchor':'middle'},g,xlabel);
 if(cap){s('line',{x1:X(cap),x2:X(cap),y1:T,y2:H-B,stroke:'var(--ink2)'},g);s('text',{x:X(cap)+6,y:T-8},g,'Best value limit $'+cap.toFixed(2))}
 const at={right:[10,4,'start'],left:[-12,4,'end'],above:[0,-12,'middle'],below:[0,22,'middle'],belowleft:[6,22,'end'],belowright:[4,24,'start']};
 pts.forEach(p=>{const k=s('g',{class:'pt',tabindex:0,role:'img','aria-label':`${p.n}: ${pct(p.a)}, ${usd(p.c)} per 1,000`},g);
  s('circle',{cx:X(p.c),cy:Y(p.a),r:14,fill:'transparent'},k);s('circle',{class:'ring',cx:X(p.c),cy:Y(p.a),r:p.big?8:5,fill:p.col,stroke:'var(--surface)','stroke-width':2},k);
  const on=(x,y)=>{const t=$('tip');t.replaceChildren();el('strong',pct(p.a),null,t);el('div',`${p.n} · ${usd(p.c)} per 1,000`,null,t);t.style.display='block';t.style.left=Math.max(8,Math.min(x+14,innerWidth-t.offsetWidth-8))+'px';t.style.top=Math.max(8,y-t.offsetHeight-12)+'px'};
  k.addEventListener('pointermove',e=>on(e.clientX,e.clientY));k.addEventListener('pointerleave',hide);k.addEventListener('focus',()=>{const b=k.getBoundingClientRect();on(b.right,b.top)});k.addEventListener('blur',hide);
  if(p.lab){const [dx,dy,anchor]=at[p.pos||'right'];s('text',{x:X(p.c)+dx,y:Y(p.a)+dy,'text-anchor':anchor,class:'end'},g,p.lab)}})}

// Cascade: accuracy against cost
const C=D.cascade;
if(C){$('cascade').hidden=false;
 const ch=C.points.find(p=>p.T===C.T),key=(c,n)=>{const x=el('span',null,null,$('clegend'));el('i',null,'key dot',x).style.background=c;x.append(n)};
 $('cascadesay').textContent=`Chosen threshold: T = ${C.T}. On train it is right ${pct(ch.accuracy)} of the time, against ${pct(C.jev_only.accuracy)} for the decision model only.`+
  (C.test?` On test: ${pct(C.test.accuracy)} against ${pct(C.test.jev_only.accuracy)}, sending ${C.test.deferred} messages to the agent.`:' Not checked on test yet.');
 key('var(--train)','Cascade, one dot per T');key('var(--test)','Decision model only');key('var(--agent)','Coding agent only');
 table('ctable',[['Pipeline (train)'],['Sent to the agent','num'],["How often it's right",'num'],['Balanced score (macro-F1)','num'],['Cost per 1,000 (includes an estimate)','num']],
  [['Decision model only','0.0%',pct(C.jev_only.accuracy),C.jev_only.macro_f1.toFixed(3),usd(C.jev_only.cost_per_1000)+' (measured)'],
   ...C.points.map(p=>['T = '+p.T.toFixed(2)+(p.T===C.T?' (chosen)':''),pct(p.share),pct(p.accuracy),p.macro_f1.toFixed(3),usd(p.cost_per_1000)]),
   ['Coding agent only','100.0%',pct(C.agent_only.accuracy),C.agent_only.macro_f1.toFixed(3),usd(C.agent_only.cost_per_1000)]]);
 const pts=[...C.points.map(p=>({n:'T = '+p.T.toFixed(2),a:p.accuracy,c:p.cost_per_1000,col:'var(--train)',big:p.T===C.T,lab:p.T===C.T?'T = '+p.T.toFixed(2)+' (chosen)':'',pos:'belowright'})),
  {n:'Decision model only',a:C.jev_only.accuracy,c:C.jev_only.cost_per_1000,col:'var(--test)',lab:'Decision model only',pos:'above'},{n:'Coding agent only',a:C.agent_only.accuracy,c:C.agent_only.cost_per_1000,col:'var(--agent)',lab:'Coding agent only',pos:'left'}];
 const drawC=()=>scatter($('cchart'),pts,'Cost per 1,000 messages (includes an estimate)',.08);
 $('cascade').addEventListener('toggle',drawC);addEventListener('resize',drawC);drawC()}

// Cascade 2: a cheap decision model first, the strong one for unsure messages. All costs measured.
const C2=D.cascade2;
if(C2){$('cascade2').hidden=false;
 const ch=C2.points.find(p=>p.T===C2.T),cheap=C2.cheap_only,strong=C2.strong_only,tt=C2.test;
 const model=x=>(byId(x.run)||{}).model||x.version,f1=x=>{const r=byId(x.run);return r?r.macro_f1.toFixed(3):'–'},cn=`${cheap.version} (${model(cheap)})`,sn=`${strong.version} (${model(strong)})`;
 const key=(c,n)=>{const x=el('span',null,null,$('c2legend'));el('i',null,'key dot',x).style.background=c;x.append(n)};
 $('c2say').textContent=`Every message goes to the cheap model, ${cn}. When its confidence is below T, the strong model, ${sn}, answers instead. `+
  `Chosen T = ${C2.T}: on train it is right ${pct(ch.accuracy)} of the time at ${usd(ch.cost_per_1000)} per 1,000, against ${pct(strong.accuracy)} at ${usd(strong.cost_per_1000)} for the strong model alone.`+
  (tt?` On test: ${pct(tt.accuracy)} at ${usd(tt.cost_per_1000)}, against ${pct(tt.strong_only.accuracy)} at ${usd(tt.strong_only.cost_per_1000)} for the strong model alone.`:' Not checked on test yet.');
 key('var(--train)','Cascade on train, one dot per T');key('var(--test)','Chosen T on test');key('var(--ink2)','One model alone (train)');
 $('c2how').textContent='How to read: further up is more often right, further right is more expensive. Every cost here is measured. The chosen T is the cheapest one within 1 point of the best train accuracy, a rule fixed before looking.';
 const rows=[['Cheap model only, '+cn,'0.0%',pct(cheap.accuracy),f1(cheap),usd(cheap.cost_per_1000)],
  ...C2.points.filter(p=>p.T<=1).map(p=>['T = '+p.T.toFixed(2)+(p.T===C2.T?' (chosen)':''),pct(p.share),pct(p.accuracy),p.macro_f1.toFixed(3),usd(p.cost_per_1000)]),
  ['Strong model only, '+sn,'100.0%',pct(strong.accuracy),f1(strong),usd(strong.cost_per_1000)]];
 if(tt)rows.push(['On test: T = '+C2.T.toFixed(2),pct(tt.share),pct(tt.accuracy),tt.macro_f1.toFixed(3),usd(tt.cost_per_1000)],['On test: strong model only','100.0%',pct(tt.strong_only.accuracy),f1(tt.strong_only),usd(tt.strong_only.cost_per_1000)]);
 const b2=table('c2table',[['Pipeline (train unless marked)'],['Sent to the strong model','num'],["How often it's right",'num'],['Balanced score (macro-F1)','num'],['Cost per 1,000 (measured)','num']],rows);
 [...b2.rows].forEach(r=>{if(r.cells[0].textContent.includes('(chosen)'))r.classList.add('on','best')});
 const pts=[...C2.points.filter(p=>p.T<=1).map(p=>({n:'Cascade on train, T = '+p.T.toFixed(2),a:p.accuracy,c:p.cost_per_1000,col:'var(--train)',big:p.T===C2.T,lab:p.T===C2.T?'T = '+p.T.toFixed(2)+' (chosen)':'',pos:'belowright'})),
  {n:cn+' alone (train)',a:cheap.accuracy,c:cheap.cost_per_1000,col:'var(--ink2)',lab:model(cheap)+' alone',pos:'right'},
  {n:sn+' alone (train)',a:strong.accuracy,c:strong.cost_per_1000,col:'var(--ink2)',lab:model(strong)+' alone',pos:'belowleft'}];
 if(tt)pts.push({n:'Chosen T on test',a:tt.accuracy,c:tt.cost_per_1000,col:'var(--test)',big:1,lab:'On test',pos:'above'});
 const drawC2=()=>scatter($('c2chart'),pts,'Cost per 1,000 messages (measured)');
 $('cascade2').addEventListener('toggle',drawC2);addEventListener('resize',drawC2);drawC2()}
</script></body></html>
"""

if __name__ == "__main__":
    build()
    print(f"Dashboard: {ROOT / 'dashboard.html'}")
