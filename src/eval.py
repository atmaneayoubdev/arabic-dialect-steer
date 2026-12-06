"""Score steered generations and append one aggregated row per setting to results.csv.

Per output:
  clf_label / p_emirati / p_msa   TF-IDF LR dialect-ID (msa / emirati / saudi=other-Gulf), see dialect_clf.py
  nadi_top / nadi_p_uae / nadi_p_gulf   CAMeL NADI country-ID (secondary)
  marker_rate / other_rate        Emirati / non-Emirati dialect marker words per 100 Arabic words
  arabic_ratio                    share of letters that are Arabic script
  ppl                             perplexity of the output under the *unsteered* model, conditioned on the prompt
  distinct2                       unique word bigrams / bigrams (low = repetitive / degenerate)
  judge_*                         merged from artifacts/judge/<model>/<run>.jsonl if present (see judge.py)
"""
from __future__ import annotations

import argparse
import collections
import math

import numpy as np
import torch

from common import ART, append_results, chat_prompt, load_model, log_progress, model_tag, read_jsonl, write_jsonl
from dialect_clf import nadi_predict, predict
from dialect_lexicon import EMIRATI, OTHER_DIALECT, arabic_ratio, marker_rate, tokens

GULF_TOP = {"United_Arab_Emirates", "UAE", "Saudi_Arabia", "Kuwait", "Qatar", "Bahrain", "Oman"}


def distinct2(text: str) -> float:
    w = text.split()
    bg = list(zip(w, w[1:]))
    return len(set(bg)) / len(bg) if bg else 0.0


@torch.no_grad()
def perplexities(model, tok, prompts, outputs, batch=8):
    dev = next(model.parameters()).device
    tok.padding_side = "right"
    ppl = []
    for i in range(0, len(prompts), batch):
        pre = [chat_prompt(tok, p) for p in prompts[i:i + batch]]
        full = [a + o for a, o in zip(pre, outputs[i:i + batch])]
        enc = tok(full, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        n_pre = [len(tok(a, add_special_tokens=False)["input_ids"]) for a in pre]
        logits = model(**enc).logits.float()
        lp = logits[:, :-1].log_softmax(-1).gather(-1, enc["input_ids"][:, 1:, None])[..., 0]
        mask = enc["attention_mask"][:, 1:].clone().float()
        for b, n in enumerate(n_pre):
            mask[b, : n - 1] = 0
        nll = -(lp * mask).sum(1) / mask.sum(1).clamp(min=1)
        ppl += [math.exp(min(x, 20)) for x in nll.tolist()]
    tok.padding_side = "left"
    return ppl


def score_rows(rows, model=None, tok=None, use_nadi=True):
    outs = [r["output"] for r in rows]
    labels, p_emi, p_msa = predict(outs)
    for r, l, pe, pm in zip(rows, labels, p_emi, p_msa):
        r.update(clf_label=l, p_emirati=float(pe), p_msa=float(pm), marker_rate=marker_rate(r["output"], EMIRATI),
                 other_rate=marker_rate(r["output"], OTHER_DIALECT), arabic_ratio=arabic_ratio(r["output"]),
                 distinct2=distinct2(r["output"]), n_words=len(tokens(r["output"])))
    if use_nadi:
        tops, pu, pg = nadi_predict(outs)
        for r, t, a, b in zip(rows, tops, pu, pg):
            r.update(nadi_top=t, nadi_p_uae=float(a), nadi_p_gulf=float(b))
    if model is not None:
        pp = perplexities(model, tok, [r["prompt"] for r in rows], outs)
        for r, p in zip(rows, pp):
            r["ppl"] = p
    return rows


def merge_judge(rows, tag, run):
    path = ART / "judge" / tag / f"{run}.jsonl"
    if not path.exists():
        return False
    j = {(x["prompt_id"], x["layers"], x["alpha"], x.get("split_alpha", False)): x for x in read_jsonl(path)}
    hit = 0
    for r in rows:
        x = j.get((r["prompt_id"], r["layers"], r["alpha"], r.get("split_alpha", False)))
        if x and x.get("fluency") is not None:
            r.update(judge_fluency=x["fluency"], judge_relevance=x["relevance"], judge_dialect=x["dialect"],
                     judge_strength=x.get("emirati_strength"),
                     judge_coherence=(x["fluency"] + x["relevance"]) / 2)
            hit += 1
    return hit > 0


def aggregate(rows, experiment, tag, run, notes=""):
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["layers"], r["alpha"], r.get("split_alpha", False))].append(r)
    out = []
    for (layers, alpha, split), g in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        mean = lambda k: float(np.mean([x[k] for x in g if x.get(k) is not None])) if any(x.get(k) is not None for x in g) else None
        jd = [x for x in g if x.get("judge_dialect")]
        out.append(dict(
            model=g[0]["model"], experiment=experiment + ("_split" if split else ""), framing=g[0]["framing"],
            pooling=g[0]["pooling"], layers=layers, alpha=alpha, alpha_unit="median_tok_norm/16",
            vec_norm=g[0]["vec_norm"], n=len(g),
            emirati_share_clf=float(np.mean([x["clf_label"] == "emirati" for x in g])),
            emirati_prob_clf=mean("p_emirati"), msa_share_clf=float(np.mean([x["clf_label"] == "msa" for x in g])),
            saudi_share_clf=float(np.mean([x["clf_label"] == "saudi" for x in g])),
            otherdia_share_clf=float(np.mean([x["clf_label"] in ("egyptian", "levantine", "moroccan") for x in g])),
            emirati_fluent_share=float(np.mean([x["clf_label"] == "emirati" and (x.get("judge_fluency") or 0) >= 3 for x in g])) if jd else None,
            judge_emirati_fluent_share=float(np.mean([x["judge_dialect"] == "emirati" and x["judge_fluency"] >= 3 for x in jd])) if jd else None,
            judge_gulf_share=float(np.mean([x["judge_dialect"] in ("emirati", "other_gulf") for x in jd])) if jd else None,
            judge_strength=float(np.mean([x.get("judge_strength") or 0 for x in jd])) if jd else None,
            variant=g[0].get("variant", "emi"), mode=g[0].get("mode", "all"),
            nadi_uae_share=float(np.mean([x.get("nadi_top") in ("UAE", "United_Arab_Emirates") for x in g])),
            nadi_gulf_share=float(np.mean([x.get("nadi_top") in GULF_TOP for x in g])),
            marker_rate=mean("marker_rate"), other_dialect_rate=mean("other_rate"), arabic_ratio=mean("arabic_ratio"),
            ppl=float(np.median([x["ppl"] for x in g])) if "ppl" in g[0] else None, distinct2=mean("distinct2"),
            judge_fluency=mean("judge_fluency"), judge_relevance=mean("judge_relevance"),
            judge_coherence=mean("judge_coherence"),
            judge_emirati_share=float(np.mean([x["judge_dialect"] == "emirati" for x in jd])) if jd else None,
            judge_n=len(jd), notes=f"run={run}" + (f"; {notes}" if notes else ""),
        ))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="0.8b")
    ap.add_argument("--run", required=True)
    ap.add_argument("--experiment", default="steer")
    ap.add_argument("--no-ppl", action="store_true")
    ap.add_argument("--no-nadi", action="store_true")
    ap.add_argument("--no-results", action="store_true", help="score only, do not append to results.csv")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()
    tag = model_tag(args.model)
    rows = read_jsonl(ART / "gens" / tag / f"{args.run}.jsonl")
    model = tok = None
    if not args.no_ppl:
        model, tok = load_model(args.model)
    rows = score_rows(rows, model, tok, use_nadi=not args.no_nadi)
    has_judge = merge_judge(rows, tag, args.run)
    write_jsonl(ART / "scored" / tag / f"{args.run}.jsonl", rows)
    agg = aggregate(rows, args.experiment, tag, args.run, args.notes)
    if not args.no_results:
        append_results(agg)
    print(f"{'layers':>8} {'α':>5} {'emi%':>5} {'pEmi':>5} {'msa%':>5} {'oDia':>5} {'mark':>5} {'oth':>5} {'ppl':>6} {'d2':>5} {'jFlu':>5} {'jRel':>5} {'jEmi':>5} {'jE&F':>5} {'jStr':>5}")
    f = lambda v, p=2: "  -  " if v is None else f"{v:.{p}f}"
    for a in agg:
        print(f"{a['layers']:>8} {a['alpha']:>5g} {f(a['emirati_share_clf'])} {f(a['emirati_prob_clf'])} {f(a['msa_share_clf'])} "
              f"{f(a['otherdia_share_clf'])} {f(a['marker_rate'],1):>5} {f(a['other_dialect_rate'],1):>5} {f(a['ppl'],1):>6} "
              f"{f(a['distinct2'])} {f(a['judge_fluency'])} {f(a['judge_relevance'])} {f(a['judge_emirati_share'])} "
              f"{f(a['judge_emirati_fluent_share'])} {f(a['judge_strength'])}")
    log_progress(f"eval {args.model} run={args.run}: {len(agg)} settings scored (judge merged: {has_judge})")


if __name__ == "__main__":
    main()
