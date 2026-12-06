"""Run every MSA/Emirati sentence through the model (chat template, no generation) and cache residual-stream
activations for every decoder layer: last token of the sentence and mean over the sentence tokens.

Output: artifacts/acts/<model>/<framing>.pt with
  ids, msa_last, emi_last, msa_mean, emi_mean  (float32, [N, n_layers, d])
  tok_norm_median [n_layers]  median per-token residual norm over all sentence tokens (both dialects)
  n_tok_msa, n_tok_emi
"""
from __future__ import annotations

import argparse
import time

import torch

from common import ART, DATA, Recorder, framed_text, get_layers, load_model, log_progress, model_tag, read_jsonl


@torch.no_grad()
def encode_batch(model, tok, texts, framing, device):
    prefixes, fulls = zip(*[framed_text(tok, t, framing) for t in texts])
    enc = tok(list(fulls), return_tensors="pt", padding=True, return_offsets_mapping=True, add_special_tokens=False)
    offsets = enc.pop("offset_mapping")
    span = torch.zeros_like(enc["input_ids"], dtype=torch.bool)
    for b, pre in enumerate(prefixes):
        starts = offsets[b, :, 0]
        ends = offsets[b, :, 1]
        valid = enc["attention_mask"][b].bool() & (ends > starts)
        span[b] = valid & (starts >= len(pre))
    enc = {k: v.to(device) for k, v in enc.items()}
    with Recorder(model) as rec:
        model(**enc)
    nL = len(rec.acts)
    hs = torch.stack([rec.acts[i].float() for i in range(nL)], dim=1).cpu()  # [B, L, T, d]
    m = span[:, None, :, None].float()
    mean = (hs * m).sum(2) / m.sum(2).clamp(min=1)
    last_idx = (span.long() * torch.arange(span.shape[1])).argmax(1)  # last span token
    last = hs[torch.arange(hs.shape[0]), :, last_idx]  # [B, L, d]
    tok_norms = hs.norm(dim=-1)  # [B, L, T]
    span_norms = [tok_norms[b][:, span[b]] for b in range(hs.shape[0])]  # list of [L, t_b]
    return last, mean, span_norms, span.sum(1)


@torch.no_grad()
def extract_texts(model, tok, texts, framing="assistant", batch=8):
    """Generic: returns (last [N,L,d], mean [N,L,d]) for an arbitrary list of sentences."""
    device = next(model.parameters()).device
    lasts, means = [], []
    for i in range(0, len(texts), batch):
        last, mean, _, _ = encode_batch(model, tok, texts[i:i + batch], framing, device)
        lasts.append(last); means.append(mean)
    return torch.cat(lasts), torch.cat(means)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="0.8b")
    ap.add_argument("--framing", default="assistant", choices=["assistant", "user", "raw"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--device", default=None)
    ap.add_argument("--pairs", default=str(DATA / "pairs.jsonl"))
    args = ap.parse_args()

    pairs = read_jsonl(args.pairs)
    model, tok = load_model(args.model, args.device, args.dtype)
    device = next(model.parameters()).device
    nL = len(get_layers(model))
    out = {}
    all_norms = []
    t0 = time.time()
    for side in ("msa", "emirati"):
        lasts, means, ntoks = [], [], []
        texts = [p[side] for p in pairs]
        for i in range(0, len(texts), args.batch):
            try:
                last, mean, span_norms, nt = encode_batch(model, tok, texts[i:i + args.batch], args.framing, device)
            except RuntimeError as e:  # MPS op gap -> fp32 CPU fallback for this batch
                print("[warn] batch failed on", device, e, "-> retry on CPU fp32")
                model.to("cpu", dtype=torch.float32)
                last, mean, span_norms, nt = encode_batch(model, tok, texts[i:i + args.batch], args.framing, "cpu")
                model.to(device, dtype=torch.bfloat16 if args.dtype == "bf16" else torch.float32)
            lasts.append(last)
            means.append(mean)
            ntoks.append(nt)
            all_norms.extend(span_norms)
        key = "msa" if side == "msa" else "emi"
        out[f"{key}_last"] = torch.cat(lasts)
        out[f"{key}_mean"] = torch.cat(means)
        out[f"n_tok_{key}"] = torch.cat(ntoks)
        print(f"[extract] {side}: {len(texts)} texts, {time.time()-t0:.1f}s")
    cat = torch.cat(all_norms, dim=1)  # [L, total_tokens]
    out["tok_norm_median"] = cat.median(dim=1).values
    out["tok_norm_mean"] = cat.mean(dim=1)
    out["ids"] = [p["id"] for p in pairs]
    out["model"] = args.model
    out["framing"] = args.framing
    path = ART / "acts" / model_tag(args.model) / f"{args.framing}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    print("saved", path, {k: tuple(v.shape) for k, v in out.items() if torch.is_tensor(v)})
    print("median token norm per layer:", [round(x, 2) for x in out["tok_norm_median"].tolist()])
    log_progress(f"extract {args.model} framing={args.framing}: {len(pairs)} pairs x {nL} layers in "
                 f"{time.time()-t0:.0f}s -> {path.relative_to(ART.parent)}")


if __name__ == "__main__":
    main()
