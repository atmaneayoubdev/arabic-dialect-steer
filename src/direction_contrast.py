"""Emirati-specific directions using parallel versions of the same sentences in other dialects.

For each layer, on the train split (means over sentences):
  d_emi   = μ(Emirati) − μ(MSA)                       the PRD direction
  d_dia   = μ(Other)   − μ(MSA)                       generic "MSA → dialect", Other = mean of Egyptian/Levantine/Moroccan
  d_spec  = μ(Emirati) − μ(Other)                     what separates Emirati from other dialects
  d_orth  = d_emi with its component along d_dia removed
  d_combo = d_emi + d_spec  (= 2μ(Emi) − μ(MSA) − μ(Other))

Each variant is saved unit-normalised in the same format as direction.py
(artifacts/directions/<model>/<framing>_mean_<variant>.safetensors + .json). Cosines between them are logged.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from safetensors.torch import save_file

from common import ART, DATA, append_results, load_model, log_progress, model_tag, read_jsonl
from extract import extract_texts

DIALECTS = ["egyptian", "levantine", "moroccan"]


def load_parallel():
    pairs = read_jsonl(DATA / "pairs.jsonl")
    par = {p["id"]: dict(p) for p in pairs}
    for d in DIALECTS:
        for r in read_jsonl(DATA / "dialects.jsonl"):
            if r["id"] in par and d in r:
                par[r["id"]][d] = r[d]
    return [par[p["id"]] for p in pairs]


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="4b")
    ap.add_argument("--framing", default="assistant")
    ap.add_argument("--pooling", default="mean")
    args = ap.parse_args()
    tag = model_tag(args.model)
    rows = load_parallel()
    cache = ART / "acts" / tag / f"{args.framing}_dialects.pt"
    if cache.exists():
        D = torch.load(cache)
    else:
        model, tok = load_model(args.model)
        D = {}
        for d in DIALECTS:
            last, mean = extract_texts(model, tok, [r[d] for r in rows], args.framing)
            D[f"{d}_last"], D[f"{d}_mean"] = last, mean
            print("extracted", d, tuple(mean.shape))
        D["ids"] = [r["id"] for r in rows]
        torch.save(D, cache)
    base = torch.load(ART / "acts" / tag / f"{args.framing}.pt")
    assert base["ids"] == D["ids"]
    base_meta = json.load(open(ART / "directions" / tag / f"{args.framing}_{args.pooling}.json"))
    tr = np.array([r["split"] == "train" for r in rows])
    te = ~tr
    P = args.pooling
    msa, emi = base[f"msa_{P}"].numpy(), base[f"emi_{P}"].numpy()
    oth = np.stack([D[f"{d}_{P}"].numpy() for d in DIALECTS]).mean(0)  # per-sentence mean over the 3 dialects
    each = {d: D[f"{d}_{P}"].numpy() for d in DIALECTS}
    nL = msa.shape[1]
    variants = {k: {} for k in ["spec", "orth", "combo", "dia"]}
    stats = []
    for L in range(nL):
        m_msa, m_emi, m_oth = msa[tr, L].mean(0), emi[tr, L].mean(0), oth[tr, L].mean(0)
        d_emi, d_dia, d_spec = m_emi - m_msa, m_oth - m_msa, m_emi - m_oth
        d_orth = d_emi - (d_emi @ unit(d_dia)) * unit(d_dia)
        d_combo = d_emi + d_spec
        for k, v in [("spec", d_spec), ("orth", d_orth), ("combo", d_combo), ("dia", d_dia)]:
            variants[k][f"layer.{L}"] = torch.tensor(unit(v), dtype=torch.float32)
        # held-out separability of Emirati vs each other dialect along d_spec
        u = unit(d_spec)
        pe = emi[te, L] @ u
        sep = {d: float((pe > each[d][te, L] @ u).mean()) for d in DIALECTS}
        # how Emirati-specific is the PRD direction? projection of other dialects relative to Emirati along d_emi
        ue = unit(d_emi)
        frac_dia = float(((oth[te, L] - msa[te, L]) @ ue).mean() / ((emi[te, L] - msa[te, L]) @ ue).mean())
        stats.append(dict(layer=L, cos_emi_dia=float(unit(d_emi) @ unit(d_dia)), cos_emi_spec=float(unit(d_emi) @ u),
                          norm_spec_over_emi=float(np.linalg.norm(d_spec) / np.linalg.norm(d_emi)),
                          other_dialects_share_of_emi_shift=frac_dia, paired_sep_spec=sep))
    out_dir = ART / "directions" / tag
    for k, vecs in variants.items():
        meta = dict(base_meta)
        meta.update(variant=k, layers=[{**m} for m in base_meta["layers"]])
        save_file(vecs, out_dir / f"{args.framing}_{P}_{k}.safetensors",
                  metadata={"model": args.model, "framing": args.framing, "pooling": P, "variant": k})
        json.dump(meta, open(out_dir / f"{args.framing}_{P}_{k}.json", "w"), indent=1)
    json.dump(stats, open(out_dir / f"{args.framing}_{P}_contrast_stats.json", "w"), indent=1)
    for s in stats:
        print(f"L{s['layer']:2d} cos(emi,dia)={s['cos_emi_dia']:.3f} cos(emi,spec)={s['cos_emi_spec']:.3f} "
              f"|spec|/|emi|={s['norm_spec_over_emi']:.2f} other-dialects reach {100*s['other_dialects_share_of_emi_shift']:.0f}% "
              f"of the Emirati shift; spec sep " + " ".join(f"{d[:3]}={v:.2f}" for d, v in s['paired_sep_spec'].items()))
    append_results([dict(model=args.model, experiment="contrast_stats", framing=args.framing, pooling=P,
                         layers=str(s["layer"]), cos_reviewed_only=None,
                         notes=f"cos(emi,dia)={s['cos_emi_dia']:.3f}; other-dialects reach "
                               f"{100*s['other_dialects_share_of_emi_shift']:.0f}% of Emirati shift; "
                               f"spec paired sep={json.dumps(s['paired_sep_spec'])}") for s in stats])
    mid = [s for s in stats if nL * 0.25 <= s["layer"] <= nL * 0.75]
    log_progress(f"direction_contrast {args.model}: mid-layer mean cos(d_emi, d_dialect)={np.mean([s['cos_emi_dia'] for s in mid]):.2f}; "
                 f"other dialects reach {100*np.mean([s['other_dialects_share_of_emi_shift'] for s in mid]):.0f}% of the "
                 f"Emirati shift along d_emi -> saved variants spec/orth/combo/dia")


if __name__ == "__main__":
    main()
