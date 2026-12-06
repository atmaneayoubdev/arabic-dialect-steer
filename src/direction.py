"""Compute per-layer difference-of-means directions (Emirati − MSA) on the train split, probe every layer on the
held-out split, and shortlist steering layers.

Outputs
  artifacts/directions/<model>/<framing>_<pooling>.safetensors   unit vectors, key "layer.<L>"
  artifacts/directions/<model>/<framing>_<pooling>.json          raw norms, token norms, probe metrics, shortlist
  artifacts/figures/probe_<model>_<framing>.png
  results.csv rows with experiment=probe
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from safetensors.torch import save_file
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import ART, DATA, append_results, log_progress, model_tag, read_jsonl


def cohens_d(a, b):
    s = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return float((a.mean() - b.mean()) / (s + 1e-9))


def analyse(acts, pairs, pooling, model, framing, band=(0.25, 0.75)):
    split = np.array([p["split"] for p in pairs])
    rev = np.array([p["reviewed"] for p in pairs])
    tr, te = split == "train", split == "test"
    Xm = acts[f"msa_{pooling}"].numpy()
    Xe = acts[f"emi_{pooling}"].numpy()
    nL = Xm.shape[1]
    tokn = acts["tok_norm_median"].numpy()
    vecs, rows, meta = {}, [], {"layers": []}
    for L in range(nL):
        m_tr, e_tr, m_te, e_te = Xm[tr, L], Xe[tr, L], Xm[te, L], Xe[te, L]
        d = e_tr.mean(0) - m_tr.mean(0)
        raw = float(np.linalg.norm(d))
        u = d / (raw + 1e-12)
        vecs[f"layer.{L}"] = torch.tensor(u, dtype=torch.float32)
        # reviewed-only direction (train ∩ reviewed)
        rr = tr & rev
        d_rev = Xe[rr, L].mean(0) - Xm[rr, L].mean(0)
        cos_rev = float(d_rev @ u / (np.linalg.norm(d_rev) + 1e-12))
        # logistic-regression probe: train -> held-out
        X_tr = np.concatenate([m_tr, e_tr]); y_tr = np.r_[np.zeros(len(m_tr)), np.ones(len(e_tr))]
        X_te = np.concatenate([m_te, e_te]); y_te = np.r_[np.zeros(len(m_te)), np.ones(len(e_te))]
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000))
        clf.fit(X_tr, y_tr)
        probe_acc = float(clf.score(X_te, y_te))
        # 1-D projection onto the direction
        pm_tr, pe_tr = m_tr @ u, e_tr @ u
        thr = (pm_tr.mean() + pe_tr.mean()) / 2
        pm, pe = m_te @ u, e_te @ u
        proj_acc = float(((pe > thr).sum() + (pm <= thr).sum()) / (len(pe) + len(pm)))
        paired = float((pe > pm).mean())
        cd = cohens_d(pe, pm)
        info = dict(layer=L, raw_norm=raw, tok_norm_median=float(tokn[L]), raw_over_tok=raw / float(tokn[L]),
                    probe_acc=probe_acc, proj_acc=proj_acc, paired_acc=paired, cohens_d=cd, cos_reviewed_only=cos_rev)
        meta["layers"].append(info)
        rows.append(dict(model=model, experiment="probe", framing=framing, pooling=pooling, layers=str(L),
                         n=int(te.sum()), probe_acc=probe_acc, proj_acc=proj_acc, paired_acc=paired, cohens_d=cd,
                         cos_reviewed_only=cos_rev, vec_norm=raw, vec_norm_ratio=raw / float(tokn[L])))
    lo, hi = int(round(band[0] * nL)), int(round(band[1] * nL))
    cand = [m for m in meta["layers"] if lo <= m["layer"] <= hi]
    cand.sort(key=lambda m: (round(m["proj_acc"], 2), m["cohens_d"]), reverse=True)
    meta["shortlist"] = [m["layer"] for m in cand[:3]]
    meta["band"] = [lo, hi]
    meta["n_layers"] = nL
    return vecs, meta, rows


def plot(metas, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for (pooling, meta), ls in zip(metas.items(), ["-", "--"]):
        L = [m["layer"] for m in meta["layers"]]
        axes[0].plot(L, [m["probe_acc"] for m in meta["layers"]], ls, marker="o", ms=3, label=f"LR probe ({pooling})")
        axes[0].plot(L, [m["proj_acc"] for m in meta["layers"]], ls, marker="s", ms=3, label=f"1-D projection ({pooling})")
        axes[1].plot(L, [m["cohens_d"] for m in meta["layers"]], ls, marker="o", ms=3, label=pooling)
        axes[2].plot(L, [m["raw_over_tok"] for m in meta["layers"]], ls, marker="o", ms=3, label=pooling)
    axes[0].set_title("held-out accuracy (MSA vs Emirati)"); axes[0].set_ylim(0.45, 1.02); axes[0].legend(fontsize=7)
    axes[1].set_title("Cohen's d along direction (held-out)"); axes[1].legend(fontsize=7)
    axes[2].set_title("‖mean diff‖ / median token norm"); axes[2].legend(fontsize=7)
    for a in axes:
        a.set_xlabel("layer"); a.grid(alpha=.3)
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="0.8b")
    ap.add_argument("--framing", default="assistant")
    args = ap.parse_args()
    tag = model_tag(args.model)
    acts = torch.load(ART / "acts" / tag / f"{args.framing}.pt")
    pairs = {p["id"]: p for p in read_jsonl(DATA / "pairs.jsonl")}
    pairs = [pairs[i] for i in acts["ids"]]
    out_dir = ART / "directions" / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    metas, all_rows = {}, []
    for pooling in ("mean", "last"):
        vecs, meta, rows = analyse(acts, pairs, pooling, args.model, args.framing)
        meta.update(model=args.model, framing=args.framing, pooling=pooling,
                    n_train=sum(p["split"] == "train" for p in pairs), n_test=sum(p["split"] == "test" for p in pairs))
        save_file(vecs, out_dir / f"{args.framing}_{pooling}.safetensors",
                  metadata={"model": args.model, "framing": args.framing, "pooling": pooling,
                            "method": "unit(mean(emirati)-mean(msa)) on train split"})
        json.dump(meta, open(out_dir / f"{args.framing}_{pooling}.json", "w"), indent=1)
        metas[pooling] = meta
        all_rows += rows
        print(f"\n== {args.model} {args.framing} {pooling}: shortlist {meta['shortlist']} (band {meta['band']})")
        for m in meta["layers"]:
            print(f"L{m['layer']:2d} probe={m['probe_acc']:.3f} proj={m['proj_acc']:.3f} paired={m['paired_acc']:.3f} "
                  f"d={m['cohens_d']:.2f} raw/tok={m['raw_over_tok']:.3f} cos_rev={m['cos_reviewed_only']:.3f}")
    append_results(all_rows)
    plot(metas, ART / "figures" / f"probe_{tag}_{args.framing}.png", f"Qwen3.5-{args.model.upper()} — {args.framing} framing")
    log_progress(f"direction {args.model} {args.framing}: shortlist mean={metas['mean']['shortlist']} "
                 f"last={metas['last']['shortlist']}")


if __name__ == "__main__":
    main()
