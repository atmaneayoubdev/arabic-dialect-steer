"""Which output tokens does each steering direction promote? Project unit directions through the final norm weight and
the unembedding (logit lens on the direction itself) and list the top tokens per layer/variant."""
from __future__ import annotations

import argparse
import json

import torch

from common import ART, MODELS, log_progress, model_tag
from steer import load_direction


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="4b")
    ap.add_argument("--layers", default="12,16,20,24")
    ap.add_argument("--variants", default="emi,spec,dia")
    ap.add_argument("--k", type=int, default=25)
    args = ap.parse_args()
    from safetensors import safe_open
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoTokenizer

    repo = MODELS[args.model]
    tok = AutoTokenizer.from_pretrained(repo)
    # load only the (tied) embedding matrix and final norm weight
    idx = json.load(open(hf_hub_download(repo, "model.safetensors.index.json")))["weight_map"]
    def get(name):
        with safe_open(hf_hub_download(repo, idx[name]), "pt") as f:
            return f.get_tensor(name).float()
    # untied models (e.g. Qwen3.5-9B) have a separate lm_head; tied ones (0.8B/4B) reuse the embedding matrix
    W = get("lm_head.weight") if "lm_head.weight" in idx else get(next(k for k in idx if k.endswith("embed_tokens.weight")))
    norm_w = get(next(k for k in idx if k.endswith("language_model.norm.weight")))
    out = {}
    for var in args.variants.split(","):
        units, _, _ = load_direction(model_tag(args.model), variant="" if var == "emi" else var)
        for L in map(int, args.layers.split(",")):
            logits = W @ (units[L] * (1 + norm_w))  # Qwen3.5 RMSNorm uses (1 + weight)
            top = logits.topk(args.k).indices.tolist()
            toks = [tok.decode([t]).strip() for t in top]
            out[f"{var}_L{L}"] = toks
            print(f"{var:5s} L{L:2d}: " + " | ".join(toks))
    json.dump(out, open(ART / f"logit_lens_{model_tag(args.model)}.json", "w"), ensure_ascii=False, indent=1)
    log_progress(f"logit_lens {args.model}: top promoted tokens per direction saved to artifacts/logit_lens_{model_tag(args.model)}.json")


if __name__ == "__main__":
    main()
