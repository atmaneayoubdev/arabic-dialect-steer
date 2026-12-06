"""Shared helpers: repo paths, model loading with MPS fallbacks, layer access, steering hooks."""
from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ART = ROOT / "artifacts"
RESULTS_CSV = ROOT / "results.csv"
PROGRESS_MD = ROOT / "PROGRESS.md"

MODELS = {
    "0.8b": "Qwen/Qwen3.5-0.8B",
    "4b": "Qwen/Qwen3.5-4B",
    "9b": "Qwen/Qwen3.5-9B",
}

# Prompt used when a dataset sentence is placed in the assistant turn for extraction.
EXTRACT_USER_PROMPT = "اكتب جملة."  # "Write a sentence." — dialect-neutral


def model_tag(name: str) -> str:
    return name if name in MODELS else name.split("/")[-1].lower()


def pick_device(pref: str | None = None) -> str:
    if pref:
        return pref
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def load_model(name: str = "0.8b", device: str | None = None, dtype: str = "bf16"):
    """Load the text-only causal LM (vision tower skipped) and tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo = MODELS.get(name, name)
    device = pick_device(device)
    tok = AutoTokenizer.from_pretrained(repo)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(repo, dtype=DTYPES[dtype])
    model.to(device).eval()
    print(f"[load] {repo} -> {type(model).__name__} on {device}/{dtype} in {time.time()-t0:.1f}s")
    return model, tok


def get_layers(model) -> torch.nn.ModuleList:
    """Return the list of decoder layers for Qwen3.5 (text-only or multimodal wrapper)."""
    m = model
    for path in ("model.language_model.layers", "model.layers", "language_model.layers"):
        cur = m
        ok = True
        for p in path.split("."):
            if not hasattr(cur, p):
                ok = False
                break
            cur = getattr(cur, p)
        if ok:
            return cur
    raise AttributeError("could not find decoder layers")


def chat_prompt(tok, user_text: str, system: str | None = None) -> str:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user_text})
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def framed_text(tok, text: str, framing: str) -> tuple[str, str]:
    """Return (prefix, full) strings so the dataset sentence's token span can be located.

    framing="assistant": sentence is the assistant's reply to a neutral instruction.
    framing="user": sentence is the user's message (ends right before <|im_end|>).
    """
    if framing == "assistant":
        prefix = chat_prompt(tok, EXTRACT_USER_PROMPT)
        return prefix, prefix + text
    if framing == "user":
        prefix = "<|im_start|>user\n"
        return prefix, prefix + text
    if framing == "raw":
        return "", text
    raise ValueError(framing)


# ---------------------------------------------------------------- steering hooks
class Steerer:
    """Adds a vector to the residual stream (decoder-layer output) of chosen layers at every position."""

    def __init__(self, model):
        self.model = model
        self.layers = get_layers(model)
        self.handles = []

    @contextlib.contextmanager
    def steer(self, vecs: dict[int, torch.Tensor], mode: str = "all"):
        """vecs: {layer_idx: vector (d_model,)} already scaled. Empty dict -> no-op.
        mode="all": add at every position (prompt + generated tokens).
        mode="gen": leave the prompt untouched; during prefill add only at the last position (the one that predicts
        the first new token), then at every generated token."""
        try:
            for L, v in vecs.items():
                p = next(self.layers[L].parameters())
                v = v.to(device=p.device, dtype=p.dtype)

                def hook(_mod, _inp, out, v=v):
                    h = out[0] if isinstance(out, tuple) else out
                    if mode == "gen" and h.shape[1] > 1:
                        h = h.clone()
                        h[:, -1] += v
                    else:
                        h = h + v
                    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

                self.handles.append(self.layers[L].register_forward_hook(hook))
            yield
        finally:
            for h in self.handles:
                h.remove()
            self.handles = []


class Recorder:
    """Records every decoder layer's output (residual stream after the block)."""

    def __init__(self, model):
        self.layers = get_layers(model)
        self.acts: dict[int, torch.Tensor] = {}
        self.handles = []

    def __enter__(self):
        for i, layer in enumerate(self.layers):
            def hook(_m, _i, out, i=i):
                h = out[0] if isinstance(out, tuple) else out
                self.acts[i] = h.detach()
            self.handles.append(layer.register_forward_hook(hook))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()
        self.handles = []


# ---------------------------------------------------------------- io helpers
def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def log_progress(msg: str):
    ts = time.strftime("%Y-%m-%d %H:%M")
    with open(PROGRESS_MD, "a", encoding="utf-8") as f:
        f.write(f"- `{ts}` {msg}\n")
    print(f"[progress] {msg}")


def seed_all(seed: int = 0):
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


# ---------------------------------------------------------------- results.csv
RESULT_COLS = [
    "timestamp", "model", "experiment", "framing", "pooling", "layers", "alpha", "alpha_unit", "vec_norm",
    "vec_norm_ratio", "n", "probe_acc", "proj_acc", "paired_acc", "cohens_d", "cos_reviewed_only",
    "emirati_share_clf", "emirati_prob_clf", "msa_share_clf", "saudi_share_clf", "otherdia_share_clf",
    "nadi_uae_share", "nadi_gulf_share", "marker_rate", "other_dialect_rate", "arabic_ratio", "ppl", "distinct2",
    "judge_fluency", "judge_relevance", "judge_coherence", "judge_emirati_share", "judge_gulf_share",
    "judge_strength", "emirati_fluent_share", "judge_emirati_fluent_share", "judge_n", "variant", "mode", "notes",
]


def append_results(rows: list[dict]):
    import csv

    new = not RESULTS_CSV.exists()
    if not new:  # migrate the header if columns were added since the file was created
        with open(RESULTS_CSV, newline="", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            if rd.fieldnames != RESULT_COLS:
                old_rows = list(rd)
                with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as g:
                    w = csv.DictWriter(g, fieldnames=RESULT_COLS, extrasaction="ignore")
                    w.writeheader()
                    w.writerows(old_rows)
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        for r in rows:
            r = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
            w.writerow({"timestamp": ts, **r})
