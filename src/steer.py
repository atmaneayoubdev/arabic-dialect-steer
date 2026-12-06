"""Activation steering: add α·s_L·d̂_L to the residual stream (output of decoder layer L) at every token position
during generation, and sweep layers × α over the neutral eval prompts.

Scale: s_L = median per-token residual norm at layer L (over the dataset sentences) / ALPHA_DIV.
With ALPHA_DIV = 16, α = 16 adds a vector as large as a typical token's whole residual vector,
α = 4 adds 25% of it. This keeps α comparable across layers whose norms differ by ~10x.

Outputs: artifacts/gens/<model>/<run>.jsonl  (one row per prompt × layer-set × α)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from common import ART, DATA, Steerer, chat_prompt, load_model, log_progress, model_tag, read_jsonl, write_jsonl

ALPHA_DIV = 16.0
GEN_KW = dict(do_sample=False, repetition_penalty=1.1)


def load_direction(tag: str, framing: str = "assistant", pooling: str = "mean", root: Path = ART / "directions",
                   variant: str = ""):
    name = f"{framing}_{pooling}" + (f"_{variant}" if variant else "")
    vecs = load_file(str(root / tag / f"{name}.safetensors"))
    meta = json.load(open(root / tag / f"{name}.json"))
    units = {int(k.split(".")[1]): v for k, v in vecs.items()}
    scales = {m["layer"]: m["tok_norm_median"] / ALPHA_DIV for m in meta["layers"]}
    return units, scales, meta


def make_vecs(layers: list[int], alpha: float, units, scales, split_alpha: bool = False) -> dict[int, torch.Tensor]:
    """Single layer: α·s_L·d̂_L. Multi-layer with split_alpha: each layer gets (α/k)·s_L·d̂_L."""
    if alpha == 0:
        return {}
    a = alpha / len(layers) if split_alpha else alpha
    return {L: a * scales[L] * units[L] for L in layers}


@torch.no_grad()
def generate(model, tok, prompts: list[str], vecs: dict, max_new_tokens=128, batch=25, system=None, mode="all"):
    steerer = Steerer(model)
    dev = next(model.parameters()).device
    outs = []
    for i in range(0, len(prompts), batch):
        texts = [chat_prompt(tok, p, system) for p in prompts[i:i + batch]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with steerer.steer(vecs, mode):
            g = model.generate(**enc, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, **GEN_KW)
        new = g[:, enc["input_ids"].shape[1]:]
        outs += [tok.decode(x, skip_special_tokens=True).strip() for x in new]
    return outs


def parse_layer_sets(spec: str, meta) -> list[list[int]]:
    """'12,14' -> [[12],[14]]; '12+13+14' -> one multi-layer set; 'auto' -> shortlist; 'all' / 'every2'."""
    n = meta["n_layers"]
    if spec == "auto":
        return [[L] for L in meta["shortlist"]]
    if spec == "all":
        return [[L] for L in range(n)]
    if spec.startswith("every"):
        k = int(spec[5:])
        return [[L] for L in range(0, n, k)]
    sets = []
    for part in spec.split(","):
        sets.append([int(x) for x in part.split("+")])
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="0.8b")
    ap.add_argument("--framing", default="assistant")
    ap.add_argument("--pooling", default="mean")
    ap.add_argument("--layers", default="auto")
    ap.add_argument("--alphas", default="0,2,4,8,12,16")
    ap.add_argument("--split-alpha", action="store_true", help="multi-layer: divide α across layers")
    ap.add_argument("--prompts", default=str(DATA / "eval_prompts.jsonl"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--batch", type=int, default=25)
    ap.add_argument("--run", default=None)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--skip-baseline", action="store_true")
    ap.add_argument("--system", default=None, help="optional system prompt (e.g. for the prompting baseline)")
    ap.add_argument("--variant", default="", help="direction variant: '' (PRD d_emi), spec, orth, combo, dia")
    ap.add_argument("--mode", default="all", choices=["all", "gen"], help="steer all positions or generated tokens only")
    args = ap.parse_args()

    tag = model_tag(args.model)
    units, scales, meta = load_direction(tag, args.framing, args.pooling, variant=args.variant)
    prompts = read_jsonl(args.prompts)
    if args.limit:
        prompts = prompts[: args.limit]
    layer_sets = parse_layer_sets(args.layers, meta)
    alphas = [float(a) for a in args.alphas.split(",")]
    run = args.run or f"{args.framing}_{args.pooling}_{args.layers.replace(',', '-')}_{int(time.time())}"
    out_path = ART / "gens" / tag / f"{run}.jsonl"

    model, tok = load_model(args.model, dtype=args.dtype)
    rows = []
    t0 = time.time()
    plan = []
    if 0.0 in alphas and not args.skip_baseline:
        plan.append(([], 0.0))
    plan += [(ls, a) for ls in layer_sets for a in alphas if a != 0]
    for ls, a in plan:
        vecs = make_vecs(ls, a, units, scales, args.split_alpha) if ls else {}
        t1 = time.time()
        outs = generate(model, tok, [p["prompt"] for p in prompts], vecs, args.max_new_tokens, args.batch,
                        system=args.system, mode=args.mode)
        vnorm = sum(float(v.norm()) for v in vecs.values()) if vecs else 0.0
        for p, o in zip(prompts, outs):
            rows.append(dict(model=args.model, framing=args.framing, pooling=args.pooling, variant=args.variant or "emi", system=args.system,
                             layers="+".join(map(str, ls)) if ls else "none", alpha=a, split_alpha=args.split_alpha, mode=args.mode,
                             vec_norm=vnorm, prompt_id=p["id"], prompt=p["prompt"], lang=p["lang"], output=o))
        print(f"[steer] layers={ls or 'none'} α={a:g} |v|={vnorm:.2f} ({time.time()-t1:.0f}s)  ex: {outs[0][:110]!r}")
        write_jsonl(out_path, rows)  # checkpoint after every setting
    log_progress(f"steer {args.model} run={run}: {len(plan)} settings x {len(prompts)} prompts in "
                 f"{time.time()-t0:.0f}s -> {out_path.relative_to(ART.parent)}")
    print("saved", out_path)


if __name__ == "__main__":
    main()
