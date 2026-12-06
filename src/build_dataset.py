"""Merge raw pair files into data/pairs.jsonl: validate, de-duplicate, QA-flag, assign ids, and do an 80/20 split
stratified by topic. Also writes data/review_sample.csv (50 random pairs for native review)."""
from __future__ import annotations

import argparse
import collections
import csv
import random
import re

from common import DATA, log_progress, read_jsonl, write_jsonl
from dialect_lexicon import EMIRATI, OTHER_DIALECT, count_markers, tokens

RAW = DATA / "raw"
FILES = ["greetings.jsonl", "everyday_requests.jsonl", "customer_service.jsonl", "questions.jsonl", "jevar_pairs.jsonl"]
TOPICS = {"greetings", "everyday_requests", "customer_service", "questions"}


def clean(s: str) -> str:
    s = re.sub(r"[ً-ْـ]", lambda m: m.group(0) if m.group(0) in "ًٌٍ" else "", s)  # strip harakat except tanween, strip tatweel
    return re.sub(r"\s+", " ", s).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-frac", type=float, default=0.2)
    ap.add_argument("--dialects-only", action="store_true")
    args = ap.parse_args()
    if args.dialects_only:
        merge_dialects()
        return

    rows, seen = [], set()
    stats = collections.Counter()
    for fn in FILES:
        p = RAW / fn
        if not p.exists():
            print("missing", p)
            continue
        for r in read_jsonl(p):
            if r.get("drop"):
                stats["dropped_flag"] += 1
                continue
            msa, emi = clean(r["msa"]), clean(r["emirati"])
            key = (msa, emi)
            if key in seen or msa == emi:
                stats["dup"] += 1
                continue
            seen.add(key)
            topic = r["topic"] if r["topic"] in TOPICS else "questions"
            row = {
                "msa": msa,
                "emirati": emi,
                "topic": topic,
                "source": r.get("source", "synthetic"),
                "reviewed": False,
            }
            if "jev_id" in r:
                row["jev_id"] = r["jev_id"]
            # QA flags
            lm, le = len(tokens(msa)), len(tokens(emi))
            row["len_ratio"] = round(le / max(lm, 1), 2)
            row["msa_dialect_markers"] = count_markers(msa, EMIRATI | OTHER_DIALECT)
            row["emi_markers"] = count_markers(emi, EMIRATI)
            row["emi_other_dialect"] = count_markers(emi, OTHER_DIALECT)
            rows.append(row)

    rng = random.Random(args.seed)
    rng.shuffle(rows)
    by_topic = collections.defaultdict(list)
    for r in rows:
        by_topic[r["topic"]].append(r)
    for t, rs in by_topic.items():
        n_test = round(len(rs) * args.test_frac)
        for i, r in enumerate(rs):
            r["split"] = "test" if i < n_test else "train"
    rows.sort(key=lambda r: (r["topic"], r["source"], r["msa"]))
    for i, r in enumerate(rows):
        r_id = f"pair_{i:04d}"
        rows[i] = {"id": r_id, **r}

    # native review (checkpoint 1): ids approved by the reviewer -> reviewed=True
    rev_path = DATA / "reviewed.json"
    if rev_path.exists():
        import json
        approved = set(json.load(open(rev_path, encoding="utf-8"))["approved_ids"])
        for r in rows:
            r["reviewed"] = r["id"] in approved
    write_jsonl(DATA / "pairs.jsonl", rows)
    flags = {
        "len_ratio<0.6 or >1.6": sum(1 for r in rows if not 0.6 <= r["len_ratio"] <= 1.6),
        "msa side has dialect markers": sum(1 for r in rows if r["msa_dialect_markers"] > 0),
        "emirati side has no Emirati marker": sum(1 for r in rows if r["emi_markers"] == 0),
        "emirati side has other-dialect marker": sum(1 for r in rows if r["emi_other_dialect"] > 0),
    }
    print("rows", len(rows), dict(stats))
    print("by topic", collections.Counter(r["topic"] for r in rows))
    print("by source", collections.Counter(r["source"] for r in rows))
    print("by split", collections.Counter(r["split"] for r in rows))
    print("QA flags", flags)
    for r in rows:
        if r["msa_dialect_markers"] > 0 or r["emi_other_dialect"] > 0 or not 0.6 <= r["len_ratio"] <= 1.6:
            print("  FLAG", r["id"], r["len_ratio"], "|", r["msa"], "||", r["emirati"])

    print("reviewed", sum(r["reviewed"] for r in rows))
    # 50 random pairs for review (same seed -> same sample as checkpoint 1)
    sample = random.Random(7).sample(rows, 50)
    with open(DATA / "review_sample.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "topic", "source", "msa", "emirati", "ok(y/n)", "fix_or_comment"])
        for r in sample:
            w.writerow([r["id"], r["topic"], r["source"], r["msa"], r["emirati"], "", ""])
    log_progress(f"build_dataset: {len(rows)} pairs ({dict(collections.Counter(r['source'] for r in rows))}), "
                 f"split {dict(collections.Counter(r['split'] for r in rows))}, QA flags {flags}")


def merge_dialects():
    """data/raw/dialects/<dialect>_part{A,B}.jsonl -> data/dialects.jsonl {id, egyptian, levantine, moroccan}."""
    d_dir = RAW / "dialects"
    out = collections.defaultdict(dict)
    for d in ("egyptian", "levantine", "moroccan"):
        for part in ("A", "B"):
            p = d_dir / f"{d}_part{part}.jsonl"
            if p.exists():
                for r in read_jsonl(p):
                    out[r["id"]][d] = clean(r["text"])
    ids = [r["id"] for r in read_jsonl(DATA / "pairs.jsonl")]
    rows = [{"id": i, **out[i]} for i in ids if i in out]
    write_jsonl(DATA / "dialects.jsonl", rows)
    full = sum(1 for r in rows if len(r) == 4)
    print(f"dialects.jsonl: {len(rows)} ids, {full} with all 3 dialects")
    return rows


if __name__ == "__main__":
    main()
