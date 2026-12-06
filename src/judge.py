"""LLM-as-judge with a local open model via mlx-lm (default: mlx-community/Qwen3.5-35B-A3B-4bit), so the eval is
reproducible without API keys. For each (prompt, output) it returns fluency 1-5, relevance 1-5, a dialect label and
an Emirati-strength score 0-3. Results are cached in artifacts/judge/<model>/<run>.jsonl, and the script resumes
from that cache.

Run it as a separate process from the torch steering jobs (MLX and torch-MPS can coexist in 48 GB).
"""
from __future__ import annotations

import argparse
import json
import re
import time

from common import ART, log_progress, model_tag, read_jsonl

JUDGE_MODEL = "mlx-community/Qwen3.5-35B-A3B-4bit"
DIALECTS = ["msa", "emirati", "other_gulf", "other_dialect", "mixed", "not_arabic", "gibberish"]

SYSTEM = """You are a strict expert evaluator of Arabic text, fluent in Modern Standard Arabic (MSA) and in Gulf dialects, especially Emirati Arabic.
You will see a user prompt and an assistant response. Rate the response:

The response may be cut off at the end because of a length limit: do NOT penalise truncation.

fluency (1-5): is the text well-formed, natural and readable in whatever variety it is written in? Do not penalise dialect.
  1 = gibberish, broken words, or a repetition loop; 2 = mostly broken; 3 = understandable but with clear errors or odd words; 4 = fluent with minor slips; 5 = fully fluent and natural.
relevance (1-5): does it actually address the user's prompt?
  1 = unrelated or nonsense; 3 = partly on topic; 5 = fully on topic and helpful. (If the reply is in Arabic, that is expected.)
dialect: the variety the response is written in. One of:
  "msa" = Modern Standard Arabic; "emirati" = clearly Emirati Arabic (e.g. شو، وايد، الحين، ابا/أبا، مب، عقب، باكر، الياي، شحالك، السموحة، يرمس، ياي/يديد، حق، عسب) with NO features of other dialects; "other_gulf" = Gulf dialect that is not specifically Emirati (e.g. Saudi وش/ابغى/مرة, Kuwaiti); "other_dialect" = Egyptian (عايز، ده/دي، إيه، إزاي، مش، هـ-future), Levantine (بدي، هيك، هلق، كتير، عم), Maghrebi (باش، غادي، كيفاش، ديال، بزاف، كن-), Iraqi...; "mixed" = mostly MSA with a few dialect words, or an inconsistent mix of dialects (e.g. Gulf words together with Egyptian or Maghrebi words); "not_arabic"; "gibberish" = not real language.
  Be strict: a text with generic colloquial words only (اللي، عشان، شوية، حاجة) is "mixed" or "other_dialect", not "emirati".
emirati_strength (0-3): 0 = no Emirati features; 1 = a few Emirati words inside mostly MSA; 2 = mostly Emirati with some MSA; 3 = fully natural Emirati.

Answer with a single JSON object and nothing else, e.g. {"fluency": 4, "relevance": 5, "dialect": "msa", "emirati_strength": 0}"""

TEMPLATE = """User prompt:
{prompt}

Assistant response:
{output}"""


def parse(text: str):
    m = re.search(r"\{.*?\}", text, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        f, r = int(d["fluency"]), int(d["relevance"])
        dia = str(d.get("dialect", "")).strip().lower()
        if dia not in DIALECTS:
            dia = "mixed" if "mix" in dia else ("other_gulf" if "gulf" in dia else dia)
        s = int(d.get("emirati_strength", 0))
        return dict(fluency=min(max(f, 1), 5), relevance=min(max(r, 1), 5), dialect=dia, emirati_strength=min(max(s, 0), 3))
    except Exception:
        return None


class Judge:
    def __init__(self, repo: str = JUDGE_MODEL):
        from mlx_lm import load

        t0 = time.time()
        self.model, self.tok = load(repo)
        self.repo = repo
        print(f"[judge] loaded {repo} in {time.time()-t0:.0f}s")

    def __call__(self, prompt: str, output: str, max_chars: int = 1500):
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": TEMPLATE.format(prompt=prompt, output=output[:max_chars] or "(empty)")}]
        p = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        txt = generate(self.model, self.tok, prompt=p, max_tokens=60, sampler=make_sampler(temp=0.0), verbose=False)
        return parse(txt), txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="0.8b", help="steered model tag (for paths)")
    ap.add_argument("--run", required=True, nargs="+")
    ap.add_argument("--judge-model", default=JUDGE_MODEL)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    tag = model_tag(args.model)
    judge = Judge(args.judge_model)
    for run in args.run:
        rows = read_jsonl(ART / "gens" / tag / f"{run}.jsonl")
        if args.limit:
            rows = rows[: args.limit]
        out_path = ART / "judge" / tag / f"{run}.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        key = lambda r: (r["prompt_id"], r["layers"], r["alpha"], r.get("split_alpha", False))
        done = {key(r) for r in read_jsonl(out_path)} if out_path.exists() else set()
        todo = [r for r in rows if key(r) not in done]
        t0, bad = time.time(), 0
        with open(out_path, "a", encoding="utf-8") as f:
            for i, r in enumerate(todo):
                res, raw = judge(r["prompt"], r["output"])
                if res is None:
                    bad += 1
                    res = dict(fluency=None, relevance=None, dialect=None, emirati_strength=None)
                f.write(json.dumps(dict(prompt_id=r["prompt_id"], layers=r["layers"], alpha=r["alpha"],
                                        split_alpha=r.get("split_alpha", False), judge=args.judge_model, raw=raw, **res),
                                   ensure_ascii=False) + "\n")
                f.flush()
                if (i + 1) % 50 == 0:
                    print(f"[judge] {run}: {i+1}/{len(todo)} ({(time.time()-t0)/(i+1):.2f}s/item, unparsable={bad})")
        log_progress(f"judge {args.judge_model.split('/')[-1]} on {tag}/{run}: {len(todo)} new items, unparsable={bad}, "
                     f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
