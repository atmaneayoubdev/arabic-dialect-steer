"""Build a static Hugging Face Space (sdk: static) that browses the precomputed evaluation generations in the browser:
model (4B/9B) × prompt × layer × α, baseline | steered | prompted side by side, with per-setting aggregate stats.
Output: space_static/ (index.html, data.json, figures/, README.md)."""
from __future__ import annotations

import json
import shutil

from common import ART, ROOT, read_jsonl

OUT = ROOT / "space_static"
GH = "atmaneayoubdev/arabic-dialect-steer"
HF = "atmaneayoub/qwen3.5-emirati-steering"
SPACE = "atmaneayoub/emirati-dialect-steering"


def rows_for(tag):
    out = []
    for run, cond in [(f"main_{tag}_emi", None), (f"prompted_emirati_{tag}", "prompted")]:
        for r in read_jsonl(ART / "scored" / tag / f"{run}.jsonl"):
            c = cond or ("baseline" if r["layers"] == "none" else "steered")
            out.append([r["prompt_id"], c, r["layers"], r["alpha"], r["output"], r["clf_label"],
                        r.get("judge_fluency"), r.get("judge_relevance")])
    return out


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)
    data = {"models": {}}
    prompts = {}
    for tag, name in [("4b", "Qwen3.5-4B"), ("9b", "Qwen3.5-9B")]:
        rows = rows_for(tag)
        for r in read_jsonl(ART / "scored" / tag / f"main_{tag}_emi.jsonl"):
            prompts[r["prompt_id"]] = r["prompt"]
        sweet = json.load(open(ART / f"sweet_spot_{tag}.json"))["sweet_spot"]
        data["models"][tag] = {"name": name, "rows": rows, "sweet": sweet,
                               "layers": sorted({r[2] for r in rows if r[1] == "steered"}, key=int),
                               "alphas": sorted({r[3] for r in rows if r[1] == "steered"})}
    data["prompts"] = prompts
    json.dump(data, open(OUT / "data.json", "w"), ensure_ascii=False, separators=(",", ":"))
    for f in ["composition_4b_main.png", "composition_9b_main.png", "heatmap_scan_4b_emi.png"]:
        shutil.copy(ART / "figures" / f, OUT / "figures" / f)
    (OUT / "index.html").write_text(HTML, encoding="utf-8")
    vis = f"https://api.visitorbadge.io/api/visitors?path=huggingface.co%2Fspaces%2F{SPACE.replace('/', '%2F')}&label=visitors&countColor=%232A78D6"
    (OUT / "README.md").write_text(
        "---\ntitle: Emirati Dialect Steering\nemoji: 🧭\ncolorFrom: indigo\ncolorTo: yellow\nsdk: static\n"
        "app_file: index.html\npinned: false\nlicense: apache-2.0\n"
        "short_description: Activation steering of Qwen3.5 toward Emirati Arabic\n---\n\n"
        f"[![GitHub](https://img.shields.io/badge/GitHub-arabic--dialect--steer-181717?logo=github)](https://github.com/{GH}) "
        f"[![Vectors](https://img.shields.io/badge/%F0%9F%A4%97%20Vectors-qwen3.5--emirati--steering-FFD21E)](https://huggingface.co/{HF}) "
        f"![Visitors]({vis})\n\n"
        "Browse every generation from the Qwen3.5-4B and 9B evaluation sweeps: baseline vs Emirati-steered vs "
        f"prompted, across layers and steering strengths. Method and code: https://github.com/{GH}\n",
        encoding="utf-8")
    print("static space ready:", OUT, sum(len(m["rows"]) for m in data["models"].values()), "generations")


HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Emirati Dialect Steering</title>
<style>
:root{--bg:#fafaf9;--fg:#1c1917;--muted:#78716c;--card:#ffffff;--line:#e7e5e4;--accent:#2a78d6;--emi:#2b8a3e;--oth:#e8590c;--msa:#868e96;--bad:#212529}
@media (prefers-color-scheme:dark){:root{--bg:#141414;--fg:#ececec;--muted:#a3a3a3;--card:#1e1e1e;--line:#333;--accent:#5aa2ff;--msa:#adb5bd;--bad:#e5e5e5}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
.wrap{max-width:1200px;margin:0 auto;padding:20px 16px 48px}
h1{font-size:24px;margin:0 0 6px}p.lead{color:var(--muted);margin:0 0 14px;max-width:900px}
.finding{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--oth);border-radius:8px;padding:10px 14px;margin:0 0 16px}
.controls{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;margin-bottom:12px}
label{font-size:12px;color:var(--muted);display:block;margin-bottom:4px;text-transform:uppercase;letter-spacing:.04em}
select,input[type=range]{width:100%}select{padding:6px;border-radius:6px;border:1px solid var(--line);background:var(--bg);color:var(--fg);font-size:14px}
.alphaval{font-weight:600}
.stats{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 12px}
.chip{background:var(--card);border:1px solid var(--line);border-radius:999px;padding:4px 12px;font-size:13px}
.chip b{font-variant-numeric:tabular-nums}
.prompt{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;margin-bottom:12px;direction:rtl;text-align:right;font-size:16px}
.cols{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
@media (max-width:860px){.cols{grid-template-columns:1fr}}
.col{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px;min-width:0}
.col h3{margin:0 0 6px;font-size:14px}.tag{font-size:12px;color:var(--muted);margin-bottom:8px}
.lab{display:inline-block;padding:1px 8px;border-radius:999px;color:#fff;font-size:12px;font-weight:600}
.out{direction:rtl;text-align:right;white-space:pre-wrap;word-wrap:break-word;font-size:15px;line-height:1.7;max-height:440px;overflow:auto}
.figs{display:grid;grid-template-columns:1fr;gap:12px;margin-top:22px}.figs img{width:100%;border-radius:8px;border:1px solid var(--line);background:#fff}
a{color:var(--accent)}footer{color:var(--muted);font-size:13px;margin-top:24px}
</style>
</head>
<body><div class="wrap">
<h1>Emirati dialect steering for Qwen3.5</h1>
<p class="lead">One vector, <b>unit(mean(Emirati) − mean(MSA))</b>, computed from 460 paired sentences, is added to the residual stream at a single decoder layer during generation. No fine-tuning. α is in units of 1/16 of a typical token's residual norm at that layer. Every output below is a real, precomputed generation from the evaluation (50 neutral prompts, greedy decoding, 128 tokens).</p>
<div class="finding"><b>Finding:</b> the direction mostly encodes <i>colloquial Arabic in general</i>. Steering moves the model out of MSA, but mostly into Egyptian, Levantine or Moroccan forms. At the best setting that keeps coherence within 1 point of baseline, only <b>8%</b> of outputs are classified Emirati, for both 4B and 9B. Labels come from a 6-class dialect classifier (95% held-out accuracy); fluency and relevance come from a local LLM judge (Qwen3.5-35B-A3B).</div>
<div class="controls">
 <div><label for="model">Model</label><select id="model"></select></div>
 <div><label for="prompt">Prompt</label><select id="prompt"></select></div>
 <div><label for="layer">Layer</label><select id="layer"></select></div>
 <div><label for="alpha">Steering strength α = <span class="alphaval" id="aval"></span></label><input type="range" id="alpha" min="0" step="1"></div>
</div>
<div class="stats" id="stats"></div>
<div class="prompt" id="ptext"></div>
<div class="cols">
 <div class="col"><h3>Baseline (no steering)</h3><div class="tag" id="btag"></div><div class="out" id="bout"></div></div>
 <div class="col"><h3 id="shead">Steered</h3><div class="tag" id="stag"></div><div class="out" id="sout"></div></div>
 <div class="col"><h3>Prompted: "answer in Emirati"</h3><div class="tag" id="ptag"></div><div class="out" id="pout"></div></div>
</div>
<div class="figs">
 <img src="figures/composition_4b_main.png" alt="Stacked shares of dialect labels vs steering strength for Qwen3.5-4B at layers 8, 14, 16, with judge coherence">
 <img src="figures/composition_9b_main.png" alt="Same chart for Qwen3.5-9B at layers 8 and 20">
 <img src="figures/heatmap_scan_4b_emi.png" alt="Layer by alpha heatmaps of Emirati, other-dialect and MSA shares for Qwen3.5-4B">
</div>
<footer>Code, data, method and full results: <a href="https://github.com/atmaneayoubdev/arabic-dialect-steer">GitHub</a> · steering vectors: <a href="https://huggingface.co/atmaneayoub/qwen3.5-emirati-steering">atmaneayoub/qwen3.5-emirati-steering</a> · a Gradio version with live steering is in the repo (<code>space/app.py</code>). Research demo, not a production dialect model.</footer>
</div>
<script>
const COL={emirati:'var(--emi)',msa:'var(--msa)',egyptian:'var(--oth)',levantine:'var(--oth)',moroccan:'var(--oth)',saudi:'var(--oth)',non_arabic:'var(--bad)'};
let D,M;const $=id=>document.getElementById(id);
function key(p,c,l,a){return p+'|'+c+'|'+l+'|'+a}
function idx(m){const I={};for(const r of m.rows){I[key(r[0],r[1],r[2],r[3])]=r}m.I=I}
function lab(r){if(!r)return'';let s=`<span class="lab" style="background:${COL[r[5]]||'#555'}">${r[5]}</span>`;if(r[6]!=null)s+=` · fluency ${r[6]}/5 · relevance ${r[7]}/5`;return s}
function fill(sel,vals,fmt,val){sel.innerHTML=vals.map(v=>`<option value="${v}">${fmt(v)}</option>`).join('');if(val!=null)sel.value=val}
function stats(rows){const n=rows.length;if(!n)return'';const c=k=>rows.filter(r=>k.includes(r[5])).length/n;
 const coh=rows.filter(r=>r[6]!=null).map(r=>(r[6]+r[7])/2);const mc=coh.length?(coh.reduce((a,b)=>a+b,0)/coh.length).toFixed(2):'–';
 const pct=x=>Math.round(100*x)+'%';
 return `<span class="chip">this setting, all ${n} prompts:</span><span class="chip">Emirati <b>${pct(c(['emirati']))}</b></span><span class="chip">other dialects <b>${pct(c(['egyptian','levantine','moroccan','saudi']))}</b></span><span class="chip">MSA <b>${pct(c(['msa']))}</b></span><span class="chip">judge coherence <b>${mc}</b>/5</span>`}
function alphas(){return [0,...M.alphas]}
function render(){const p=$('prompt').value,l=$('layer').value,ai=+$('alpha').value,a=alphas()[ai];$('aval').textContent=a;
 $('ptext').textContent=D.prompts[p];const b=M.I[key(p,'baseline','none',0)],pr=M.I[key(p,'prompted','none',0)];
 const s=a===0?b:M.I[key(p,'steered',l,a)];$('shead').textContent=a===0?'Steered (α = 0, same as baseline)':`Steered: layer ${l}, α = ${a}`;
 $('bout').textContent=b?b[4]:'';$('btag').innerHTML=lab(b);$('sout').textContent=s?s[4]:'(not in sweep)';$('stag').innerHTML=lab(s);
 $('pout').textContent=pr?pr[4]:'';$('ptag').innerHTML=lab(pr);
 const rows=a===0?M.rows.filter(r=>r[1]==='baseline'):M.rows.filter(r=>r[1]==='steered'&&r[2]===l&&r[3]===a);$('stats').innerHTML=stats(rows)}
function setModel(t){M=D.models[t];if(!M.I)idx(M);fill($('layer'),M.layers,v=>'layer '+v,M.sweet.layers);
 $('alpha').max=alphas().length-1;$('alpha').value=alphas().indexOf(M.sweet.alpha);render()}
fetch('data.json').then(r=>r.json()).then(d=>{D=d;fill($('model'),Object.keys(d.models),t=>d.models[t].name,'4b');
 fill($('prompt'),Object.keys(d.prompts),k=>k+' · '+d.prompts[k].slice(0,60),'p08');
 $('model').onchange=e=>setModel(e.target.value);['prompt','layer','alpha'].forEach(id=>$(id).oninput=render);setModel('4b')});
</script>
</body></html>
"""

if __name__ == "__main__":
    main()
