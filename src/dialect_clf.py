"""Dialect-ID classifiers used for the dialect score.

1. Primary: char+word TF-IDF logistic regression over {msa, emirati, saudi}, trained on the Jev-AR bench
   (gov_test slices: Emirati/UAE, Saudi, MSA; the 130 Jev-AR utterances reused in pairs.jsonl are excluded)
   plus the *train* split of pairs.jsonl. "saudi" acts as the other-Gulf class, so generic Gulf output is not
   automatically counted as Emirati. Validated on the held-out pairs.
2. Secondary: CAMeL-Lab/bert-base-arabic-camelbert-mix-did-nadi (21 countries, NADI 2021), off the shelf.

Usage: python dialect_clf.py  (trains, validates, saves artifacts/dialect_clf.joblib)
"""
from __future__ import annotations

import collections
import json
import re

import joblib
import numpy as np

from common import ART, DATA, log_progress, read_jsonl
from dialect_lexicon import normalize  # must live in an importable module for joblib pickling

CLF_PATH = ART / "dialect_clf.joblib"
OTHER_CLASSES = ["egyptian", "levantine", "moroccan"]
ALL_CLASSES = ["msa", "emirati", "saudi"] + OTHER_CLASSES
NADI_REPO = "CAMeL-Lab/bert-base-arabic-camelbert-mix-did-nadi"
GULF = {"UAE", "Saudi_Arabia", "Kuwait", "Qatar", "Bahrain", "Oman", "United_Arab_Emirates"}

def build_training():
    pairs = read_jsonl(DATA / "pairs.jsonl")
    used = {p["jev_id"] for p in pairs if "jev_id" in p}
    X, y = [], []
    jev = read_jsonl(DATA / "external" / "jev_ar_bench_gov_test.jsonl")
    for r in jev:
        if r["id"] in used:
            continue
        lab = {"emirati": "emirati", "saudi": "saudi", "msa": "msa"}.get(r["slice"])
        if lab == "emirati" and r["country"] != "uae":
            continue
        if lab:
            X.append(r["text"]); y.append(lab)
    for p in pairs:
        if p["split"] == "train":
            X += [p["msa"], p["emirati"]]; y += ["msa", "emirati"]
    test = [p for p in pairs if p["split"] == "test"]
    Xt = [p["msa"] for p in test] + [p["emirati"] for p in test]
    yt = ["msa"] * len(test) + ["emirati"] * len(test)
    # other dialects (parallel versions of the same sentences) as negative classes
    dpath = DATA / "dialects.jsonl"
    if dpath.exists():
        split = {p["id"]: p["split"] for p in pairs}
        for r in read_jsonl(dpath):
            for d in OTHER_CLASSES:
                if d in r:
                    if split.get(r["id"]) == "train":
                        X.append(r[d]); y.append(d)
                    else:
                        Xt.append(r[d]); yt.append(d)
    return X, y, Xt, yt


def train():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import classification_report
    from sklearn.pipeline import make_pipeline, make_union

    X, y, Xt, yt = build_training()
    print("train", collections.Counter(y), "test", collections.Counter(yt))
    feats = make_union(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2, preprocessor=normalize),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=1, preprocessor=normalize),
    )
    clf = make_pipeline(feats, LogisticRegression(C=10, max_iter=5000, class_weight="balanced"))
    clf.fit(X, y)
    pred = clf.predict(Xt)
    rep = classification_report(yt, pred, labels=ALL_CLASSES, zero_division=0, output_dict=True)
    print(classification_report(yt, pred, labels=ALL_CLASSES, zero_division=0))
    joblib.dump(clf, CLF_PATH)
    return clf, rep


_clf = None


def predict(texts: list[str]):
    """Returns (labels, P(emirati), P(msa))."""
    global _clf
    if _clf is None:
        _clf = joblib.load(CLF_PATH)
    proba = _clf.predict_proba([t if t.strip() else "." for t in texts])
    cls = list(_clf.classes_)
    labels = [cls[i] for i in proba.argmax(1)]
    p_emi, p_msa = proba[:, cls.index("emirati")].copy(), proba[:, cls.index("msa")].copy()
    # outputs with fewer than 3 Arabic words are not Arabic text at all -> never count them as a dialect
    for i, t in enumerate(texts):
        if len(normalize(t).split()) < 3:
            labels[i], p_emi[i], p_msa[i] = "non_arabic", 0.0, 0.0
    return labels, p_emi, p_msa


_nadi = None


def nadi_predict(texts: list[str], batch: int = 32, device: str = "cpu"):
    """Returns (top_label, P(UAE), P(any Gulf country)). Runs on CPU (BERT-base, fast enough)."""
    global _nadi
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if _nadi is None:
        tok = AutoTokenizer.from_pretrained(NADI_REPO)
        mdl = AutoModelForSequenceClassification.from_pretrained(NADI_REPO).to(device).eval()
        _nadi = (tok, mdl)
    tok, mdl = _nadi
    id2l = mdl.config.id2label
    uae = [i for i, l in id2l.items() if l in ("UAE", "United_Arab_Emirates")]
    gulf = [i for i, l in id2l.items() if l in GULF]
    tops, p_uae, p_gulf = [], [], []
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            enc = tok([normalize(t) or "." for t in texts[i:i + batch]], return_tensors="pt", padding=True,
                      truncation=True, max_length=128).to(device)
            p = mdl(**enc).logits.softmax(-1).cpu().numpy()
            tops += [id2l[j] for j in p.argmax(1)]
            p_uae += list(p[:, uae].sum(1))
            p_gulf += list(p[:, gulf].sum(1))
    return tops, np.array(p_uae), np.array(p_gulf)


def main():
    clf, rep = train()
    _, _, Xt, yt = build_training()
    tops, pu, pg = nadi_predict(Xt)
    yt = np.array(yt)
    tops = np.array(tops)
    nadi = {}
    for lab in ("msa", "emirati"):
        m = yt == lab
        nadi[lab] = dict(top=collections.Counter(tops[m]).most_common(5), uae_top=float(np.isin(tops[m], ["UAE", "United_Arab_Emirates"]).mean()),
                         p_uae=float(pu[m].mean()), gulf_top=float(np.isin(tops[m], list(GULF)).mean()))
    print("NADI on held-out pairs:", json.dumps(nadi, ensure_ascii=False, indent=1))
    json.dump({"tfidf_lr": rep, "nadi": nadi}, open(ART / "dialect_clf_validation.json", "w"), indent=1, ensure_ascii=False)
    log_progress(f"dialect_clf: held-out pairs acc={rep['accuracy']:.3f}, emirati recall={rep['emirati']['recall']:.3f}, "
                 f"msa recall={rep['msa']['recall']:.3f}; NADI top=UAE on held-out Emirati {nadi['emirati']['uae_top']:.2f}, "
                 f"Gulf {nadi['emirati']['gulf_top']:.2f}; on MSA top-UAE {nadi['msa']['uae_top']:.2f}")


if __name__ == "__main__":
    main()
