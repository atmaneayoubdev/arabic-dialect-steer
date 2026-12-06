"""Final scoring and summary for the 4B main sweep.

1. Scores each main run (classifier + NADI + perplexity + judge merge) and appends rows to results.csv.
2. Picks the sweet spot with a fixed rule: among steered settings whose judge coherence is within 1 point of
   baseline, take the highest classifier Emirati share (ties broken by coherence).
3. Writes artifacts/headline_4b.csv (baseline / prompted / best steered / combo / prompted+spec) and
   artifacts/examples_4b.md, and draws the frontier and α figures for the top-3 layers.
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from common import ART, RESULTS_CSV, load_model, log_progress, read_jsonl, write_jsonl
from eval import aggregate, merge_judge, score_rows

def runs_for(tag):  # run -> experiment label
    return {f"main_{tag}_emi": "steer", f"main_{tag}_combo": "steer", f"prompted_emirati_{tag}": "steer_prompted",
            f"main_{tag}_prompt_spec": "steer_prompted"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="4b")
    ap.add_argument("--layers", default="8,14,16")
    ap.add_argument("--skip-score", action="store_true")
    args = ap.parse_args()
    tag = args.model
    if not args.skip_score:
        model, tok = load_model(tag)
        for run, exp in runs_for(tag).items():
            p = ART / "gens" / tag / f"{run}.jsonl"
            if not p.exists():
                print("missing", run)
                continue
            rows = score_rows(read_jsonl(p), model, tok, use_nadi=True)
            merge_judge(rows, tag, run)
            write_jsonl(ART / "scored" / tag / f"{run}.jsonl", rows)
            agg = aggregate(rows, exp, tag, run, notes=f"main 50 prompts {tag}")
            from common import append_results
            append_results(agg)
            print("scored", run, len(rows))
    R = pd.read_csv(RESULTS_CSV)
    R = R[(R.model == tag) & R.notes.fillna("").str.contains("main 50 prompts")]  # (4b rows predate the tag suffix)
    R = R.drop_duplicates(subset=["notes", "layers", "alpha", "variant"], keep="last")
    emi = R[R.notes.str.contains(f"run=main_{tag}_emi")]
    base = emi[emi.layers.astype(str) == "none"].iloc[0]
    steered = R[(R.experiment == "steer") & (R.layers.astype(str) != "none")]
    ok = steered[steered.judge_coherence >= base.judge_coherence - 1.0]
    best = ok.sort_values(["emirati_share_clf", "judge_coherence"], ascending=False).iloc[0]
    best_raw = steered.sort_values(["emirati_share_clf", "judge_coherence"], ascending=False).iloc[0]
    prompted = R[R.notes.str.contains(f"run=prompted_emirati_{tag}")].iloc[0]
    ps = R[R.notes.str.contains(f"run=main_{tag}_prompt_spec")]
    combo = steered[steered.variant == "combo"]
    combo_ok = combo[combo.judge_coherence >= base.judge_coherence - 1.0]
    rows = [("baseline (no steering)", base), ("prompted: 'answer in Emirati'", prompted),
            (f"steered d_emi, sweet spot (L{best.layers}, α={best.alpha:g})", best),
            (f"steered d_emi, max Emirati (L{best_raw.layers}, α={best_raw.alpha:g})", best_raw)]
    if len(combo_ok):
        c = combo_ok.sort_values(["emirati_share_clf", "judge_coherence"], ascending=False).iloc[0]
        rows.append((f"steered combo, sweet spot (L{c.layers}, α={c.alpha:g})", c))
    if len(ps):
        ps_ok = ps[ps.judge_coherence >= base.judge_coherence - 1.0]
        c = (ps_ok if len(ps_ok) else ps).sort_values(["emirati_share_clf", "judge_coherence"], ascending=False).iloc[0]
        rows.append((f"prompted + Emirati-vs-other-dialects vector (L{c.layers}, α={c.alpha:g})", c))
    cols = ["emirati_share_clf", "emirati_fluent_share", "otherdia_share_clf", "msa_share_clf", "nadi_gulf_share",
            "marker_rate", "judge_fluency", "judge_relevance", "judge_coherence", "ppl", "distinct2"]
    H = pd.DataFrame([{"condition": n, **{c: r[c] for c in cols}} for n, r in rows])
    H.to_csv(ART / f"headline_{tag}.csv", index=False)
    print(H.round(3).to_string())

    # examples
    def load(run):
        p = ART / "scored" / tag / f"{run}.jsonl"
        return read_jsonl(p) if p.exists() else []
    main_rows = load(f"main_{tag}_emi")
    by = lambda rs, L, a: {r["prompt_id"]: r for r in rs if r["layers"] == L and r["alpha"] == a}
    b = by(main_rows, "none", 0.0)
    s = by(main_rows, str(best.layers), float(best.alpha))
    pr = {r["prompt_id"]: r for r in load(f"prompted_emirati_{tag}")}
    lines = [f"Steered = d_emi at layer {best.layers}, α={best.alpha:g} (sweet spot). Labels: 6-class classifier / judge fluency.\n"]
    for pid in ["p00", "p08", "p10", "p14", "p26", "p31", "p42"]:
        if pid not in b or pid not in s:
            continue
        lines.append(f"### {pid}: {b[pid]['prompt']}\n")
        for name, d in [("baseline", b), ("prompted", pr), ("steered", s)]:
            if pid in d:
                r = d[pid]
                lines.append(f"- **{name}** [{r['clf_label']}, flu={r.get('judge_fluency')}]: {r['output'][:400].strip()}\n")
        lines.append("")
    (ART / f"examples_{tag}.md").write_text("\n".join(lines), encoding="utf-8")
    json.dump({"one_liner": (f"At the best coherent setting (layer {best.layers}, α={best.alpha:g}) {100*best.emirati_share_clf:.0f}% of "
                             f"outputs are classified Emirati and {100*best.otherdia_share_clf:.0f}% other dialects."),
               "headline": H.to_dict(orient="records")}, open(ART / f"headline_{tag}_summary.json", "w"), indent=1, ensure_ascii=False)
    json.dump({"sweet_spot": {"layers": str(best.layers), "alpha": float(best.alpha)},
               "max_emirati": {"layers": str(best_raw.layers), "alpha": float(best_raw.alpha)}},
              open(ART / f"sweet_spot_{tag}.json", "w"), indent=1)
    log_progress(f"summary {tag}: baseline coherence {base.judge_coherence:.2f}; sweet spot L{best.layers} α={best.alpha:g}: "
                 f"Emirati {best.emirati_share_clf:.2f}, other-dialect {best.otherdia_share_clf:.2f}, coherence "
                 f"{best.judge_coherence:.2f}; max-Emirati L{best_raw.layers} α={best_raw.alpha:g}: {best_raw.emirati_share_clf:.2f} "
                 f"(coherence {best_raw.judge_coherence:.2f}); prompted: Emirati {prompted.emirati_share_clf:.2f}")


if __name__ == "__main__":
    main()
