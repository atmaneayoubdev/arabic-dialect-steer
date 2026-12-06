"""Calibrate the LLM judge's dialect label on held-out gold sentences (30 per variety). Run from repo root: python src/judge_calibration.py"""
# Calibrate the judge's dialect label on held-out gold sentences (30 per variety).
import json, random, collections, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from judge import Judge
from common import read_jsonl, DATA, ART, log_progress
pairs = [p for p in read_jsonl(DATA / "pairs.jsonl") if p["split"] == "test"]
dia = {r["id"]: r for r in read_jsonl(DATA / "dialects.jsonl")}
random.seed(0)
sample = random.sample(pairs, 30)
items = []
for p in sample:
    items += [("msa", p["msa"]), ("emirati", p["emirati"])]
    items += [(d, dia[p["id"]][d]) for d in ("egyptian", "levantine", "moroccan")]
j = Judge()
conf = collections.defaultdict(collections.Counter)
out = []
for gold, text in items:
    res, raw = j("(no prompt — classify this text)", text)
    lab = res["dialect"] if res else None
    conf[gold][lab] += 1
    out.append(dict(gold=gold, text=text, judge=lab, strength=res and res["emirati_strength"]))
json.dump(out, open(ART / "judge_dialect_calibration.json", "w"), ensure_ascii=False, indent=1)
for g, c in conf.items():
    print(g, dict(c))
acc_emi = conf["emirati"]["emirati"] / 30
fp = {g: conf[g]["emirati"] / 30 for g in ("msa", "egyptian", "levantine", "moroccan")}
log_progress(f"judge dialect calibration (30/variety, held-out gold): emirati recall={acc_emi:.2f}; "
             f"false 'emirati' rate: {json.dumps(fp)}; full confusion in artifacts/judge_dialect_calibration.json")
