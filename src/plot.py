"""Figures from results.csv / scored generations.

  frontier: dialect score vs coherence across α for the top-k layers (sweet spot highlighted)
  alpha:    dialect score and coherence vs α per layer
"""
from __future__ import annotations

import argparse

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import ART, RESULTS_CSV

COLORS = ["#2a78d6", "#e8590c", "#2b8a3e", "#ae3ec9", "#868e96"]


def load(model, experiment, run_contains=None):
    df = pd.read_csv(RESULTS_CSV)
    df = df[(df.model == model) & (df.experiment == experiment)]
    if run_contains:
        df = df[df.notes.fillna("").str.contains(run_contains, regex=False)]
    # keep the latest row per (layers, alpha)
    return df.drop_duplicates(subset=["layers", "alpha"], keep="last")


def pick_sweet_spot(df, dialect_col, coh_col, base_coh, max_drop=1.0):
    ok = df[(df.alpha > 0) & (df[coh_col] >= base_coh - max_drop)]
    if ok.empty:
        return None
    return ok.sort_values([dialect_col, coh_col], ascending=False).iloc[0]


def frontier(model, experiment, run_contains, layers, dialect_col, coh_col, out, title):
    df = load(model, experiment, run_contains)
    base = df[df.layers.astype(str) == "none"]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    if not base.empty:
        b = base.iloc[0]
        ax.scatter([b[coh_col]], [b[dialect_col]], s=90, c="black", marker="*", zorder=5, label="baseline (α=0)")
        base_coh = b[coh_col]
    else:
        base_coh = df[coh_col].max()
    for c, L in zip(COLORS, layers):
        d = df[df.layers.astype(str) == str(L)].sort_values("alpha")
        if d.empty:
            continue
        if not base.empty:
            d = pd.concat([base, d])
        ax.plot(d[coh_col], d[dialect_col], "-o", color=c, ms=4, label=f"layer {L}")
        for _, r in d.iterrows():
            if r.alpha > 0:
                ax.annotate(f"{r.alpha:g}", (r[coh_col], r[dialect_col]), textcoords="offset points", xytext=(4, 3),
                            fontsize=7, color=c)
    cand = df[df.layers.astype(str).isin([str(L) for L in layers])]
    s = pick_sweet_spot(cand, dialect_col, coh_col, base_coh)
    if s is not None:
        ax.scatter([s[coh_col]], [s[dialect_col]], s=260, facecolors="none", edgecolors="#d6336c", linewidths=2,
                   zorder=6, label=f"sweet spot: L{s.layers}, α={s.alpha:g}")
    ax.axvline(base_coh - 1.0, color="#adb5bd", ls="--", lw=1)
    ax.text(base_coh - 1.0, ax.get_ylim()[1] * 0.98, " baseline − 1", fontsize=7, color="#868e96", va="top")
    ax.axhline(0.6, color="#adb5bd", ls=":", lw=1)
    ax.set_xlabel(coh_col.replace("_", " "))
    ax.set_ylabel(dialect_col.replace("_", " "))
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print("saved", out)
    return s


def alpha_curves(model, experiment, run_contains, layers, cols, out, title):
    df = load(model, experiment, run_contains)
    base = df[df.layers.astype(str) == "none"]
    fig, axes = plt.subplots(1, len(cols), figsize=(4.2 * len(cols), 3.6))
    for ax, col in zip(axes, cols):
        for c, L in zip(COLORS, layers):
            d = df[df.layers.astype(str) == str(L)]
            d = pd.concat([base, d]).sort_values("alpha") if not base.empty else d.sort_values("alpha")
            ax.plot(d.alpha, d[col], "-o", color=c, ms=3, label=f"L{L}")
        ax.set_title(col.replace("_", " "), fontsize=9)
        ax.set_xlabel("α")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="4b")
    ap.add_argument("--experiment", default="steer")
    ap.add_argument("--run-contains", default=None)
    ap.add_argument("--layers", required=True)
    ap.add_argument("--dialect-col", default="judge_emirati_share")
    ap.add_argument("--coh-col", default="judge_coherence")
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    layers = args.layers.split(",")
    name = args.name or f"{args.model}_{args.experiment}"
    s = frontier(args.model, args.experiment, args.run_contains, layers, args.dialect_col, args.coh_col,
                 ART / "figures" / f"frontier_{name}.png",
                 f"Qwen3.5-{args.model.upper()}: Emirati steering, dialect vs coherence across α")
    alpha_curves(args.model, args.experiment, args.run_contains, layers,
                 [args.dialect_col, "emirati_share_clf", args.coh_col, "ppl"],
                 ART / "figures" / f"alpha_{name}.png", f"Qwen3.5-{args.model.upper()}: metrics vs α")
    if s is not None:
        print("sweet spot:", dict(s[["layers", "alpha", args.dialect_col, args.coh_col, "emirati_share_clf", "ppl"]]))


if __name__ == "__main__":
    main()


def heatmaps(model: str, run: str, out, title: str):
    """Layer × α heatmaps of classifier shares (Emirati, other dialects, MSA) from a scored scan run."""
    import collections

    import numpy as np

    from common import read_jsonl

    rows = read_jsonl(ART / "scored" / model / f"{run}.jsonl")
    g = collections.defaultdict(list)
    for r in rows:
        if r["layers"] != "none":
            g[(int(r["layers"]), r["alpha"])].append(r)
    Ls = sorted({k[0] for k in g}); As = sorted({k[1] for k in g})
    panels = [("Emirati", lambda x: x["clf_label"] == "emirati"),
              ("other dialects (Egy/Lev/Mor/Saudi)", lambda x: x["clf_label"] in ("egyptian", "levantine", "moroccan", "saudi")),
              ("MSA", lambda x: x["clf_label"] == "msa")]
    if any("judge_fluency" in x for x in rows):
        panels.append(("judge fluency (1-5)", lambda x: x.get("judge_fluency") or np.nan))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 0.28 * len(Ls) + 1.6))
    for ax, (name, fn) in zip(axes, panels):
        M = np.array([[np.nanmean([fn(x) for x in g[(L, a)]]) if (L, a) in g else np.nan for a in As] for L in Ls])
        vmax = 5 if "fluency" in name else 1
        im = ax.imshow(M, aspect="auto", cmap="viridis" if "fluency" in name else "magma", vmin=1 if vmax == 5 else 0, vmax=vmax)
        ax.set_xticks(range(len(As)), [f"{a:g}" for a in As]); ax.set_yticks(range(len(Ls)), Ls)
        ax.set_xlabel("α"); ax.set_title(name, fontsize=9)
        for i in range(len(Ls)):
            for j in range(len(As)):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.1f}" if vmax == 5 else f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if M[i, j] < 0.6 * vmax else "black")
    axes[0].set_ylabel("layer")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


def composition(model: str, run: str, layers: list[str], out, title: str):
    """Stacked shares of classifier labels vs α per layer (where does the output go?), with judge coherence."""
    import collections

    import numpy as np

    from common import read_jsonl

    rows = read_jsonl(ART / "scored" / model / f"{run}.jsonl")
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["layers"], r["alpha"])].append(r)
    cats = [("MSA", ["msa"], "#adb5bd"), ("Egyptian / Levantine / Moroccan / Saudi", ["egyptian", "levantine", "moroccan", "saudi"], "#e8590c"),
            ("Emirati", ["emirati"], "#2b8a3e"), ("non-Arabic / empty", ["non_arabic"], "#212529")]
    fig, axes = plt.subplots(1, len(layers), figsize=(4.4 * len(layers), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, L in zip(axes, layers):
        alphas = sorted({a for (l, a) in g if l == L})
        alphas = [0.0] + alphas
        get = lambda a: g[("none", 0.0)] if a == 0 else g[(L, a)]
        bottom = np.zeros(len(alphas))
        for name, labs, col in cats:
            v = np.array([np.mean([x["clf_label"] in labs for x in get(a)]) for a in alphas])
            ax.bar(range(len(alphas)), v, bottom=bottom, color=col, label=name, width=0.8)
            bottom += v
        coh = [np.mean([(x["judge_fluency"] + x["judge_relevance"]) / 2 for x in get(a) if x.get("judge_fluency")]) for a in alphas]
        ax2 = ax.twinx()
        ax2.plot(range(len(alphas)), coh, "-o", color="#1c7ed6", ms=4, lw=2, label="judge coherence (1-5)")
        ax2.axhline(coh[0] - 1, color="#1c7ed6", ls="--", lw=1)
        ax2.set_ylim(0.8, 5.2)
        if L != layers[-1]:
            ax2.set_yticklabels([])
        else:
            ax2.set_ylabel("judge coherence (blue)")
        ax.set_xticks(range(len(alphas)), [f"{a:g}" for a in alphas])
        ax.set_xlabel("α (steering strength)")
        ax.set_title(f"layer {L}", fontsize=10)
    axes[0].set_ylabel("share of 50 outputs (6-class dialect classifier)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out, dpi=150)
    print("saved", out)
