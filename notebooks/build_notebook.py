"""Builds and executes notebooks/results.ipynb from results.csv and artifacts/ (run from the repo root:
python notebooks/build_notebook.py)."""
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
md = lambda s: nb.cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: nb.cells.append(nbf.v4.new_code_cell(s))

md("""# Emirati dialect steering for Qwen3.5: results

Every number here is read from `results.csv` and `artifacts/`. Re-run with `python notebooks/build_notebook.py`.""")
code("""import json, sys, pandas as pd
from pathlib import Path
from IPython.display import Image, display, Markdown
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
pd.set_option("display.max_columns", 40); pd.set_option("display.width", 200)
R = pd.read_csv(ROOT / "results.csv")
A = ROOT / "artifacts"
print(len(R), "rows in results.csv;", R.experiment.value_counts().to_dict())""")

md("## 1. Data and classifier")
code("""pairs = [json.loads(l) for l in open(ROOT/'data/pairs.jsonl')]
print(len(pairs), 'pairs', pd.Series([p['source'] for p in pairs]).value_counts().to_dict(),
      pd.Series([p['split'] for p in pairs]).value_counts().to_dict(), 'reviewed:', sum(p['reviewed'] for p in pairs))
v = json.load(open(A/'dialect_clf_validation.json'))['tfidf_lr']
pd.DataFrame({k: v[k] for k in ['msa','emirati','egyptian','levantine','moroccan'] if k in v}).T.round(3)""")
code("""cal = json.load(open(A/'judge_dialect_calibration.json'))
pd.crosstab(pd.Series([c['gold'] for c in cal], name='gold'), pd.Series([c['judge'] for c in cal], name='LLM judge label'))""")

md("## 2. Probes: dialect is linearly decodable at every layer")
code("""for f in ['probe_4b_assistant.png', 'probe_0.8b_assistant.png']:
    if (A/'figures'/f).exists(): display(Image(A/'figures'/f))""")

md("## 3. Is the direction Emirati-specific? Contrast with Egyptian, Levantine and Moroccan")
code("""st = pd.DataFrame(json.load(open(A/'directions/4b/assistant_mean_contrast_stats.json')))
st[['layer','cos_emi_dia','cos_emi_spec','norm_spec_over_emi','other_dialects_share_of_emi_shift']].round(3).iloc[::2]""")
code("""ll = json.load(open(A/'logit_lens_4b.json'))
pd.DataFrame({k: v[:12] for k, v in ll.items() if k.endswith(('L16','L24','L31'))}).T""")

md("## 4. Layer × α scan (12 prompts, 64 tokens)")
code("""for f in ['heatmap_scan_4b_emi.png']:
    if (A/'figures'/f).exists(): display(Image(A/'figures'/f))""")

md("## 5. Main sweep (50 prompts, 128 tokens): dialect against coherence")
code("""cols = ['experiment','variant','layers','alpha','n','emirati_share_clf','emirati_fluent_share','otherdia_share_clf','msa_share_clf',
        'marker_rate','ppl','distinct2','judge_fluency','judge_relevance','judge_coherence']
M = R[R.experiment.isin(['steer','steer_prompted','baseline'])].drop_duplicates(['experiment','variant','layers','alpha','notes'], keep='last')
M[cols].sort_values(['variant','layers','alpha']).round(3)""")
code("""for f in sorted((A/'figures').glob('frontier_4b*.png')) + sorted((A/'figures').glob('alpha_4b*.png')):
    display(Markdown(f'**{f.name}**')); display(Image(f))""")

code("""for f in ['composition_4b_main.png']:
    if (A/'figures'/f).exists(): display(Image(A/'figures'/f))""")

md("## 6. Headline comparison")
code("""p = A/'headline_4b.csv'
pd.read_csv(p).round(3) if p.exists() else 'run src/summarize.py first'""")

md("## 7. Scale check: Qwen3.5-9B")
code("""S = R[R.notes.fillna('').str.contains('9b')].drop_duplicates(['experiment','layers','alpha','notes'], keep='last')
S[['experiment','layers','alpha','n','emirati_share_clf','emirati_fluent_share','otherdia_share_clf','msa_share_clf','judge_fluency','judge_relevance','judge_coherence']].round(3)""")
code("""for f in ['composition_9b_main.png', 'heatmap_scan_9b_emi.png']:
    if (A/'figures'/f).exists(): display(Image(A/'figures'/f))
ll9 = A/'logit_lens_9b.json'
if ll9.exists():
    display(pd.DataFrame({k: v[:12] for k, v in json.load(open(ll9)).items() if k.endswith(('L20','L24','L31'))}).T)""")

md("## 8. Examples")
code("""ex = A/'examples_4b.md'
display(Markdown(open(ex).read())) if ex.exists() else None""")

out = ROOT / "notebooks" / "results.ipynb"
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(ROOT / "notebooks")}})
nbf.write(nb, out)
print("wrote", out)
