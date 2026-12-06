"""Day-1 sanity check: model loads on MPS, hooks see every layer, zero-add is a no-op, nonzero add changes logits,
and bf16-on-MPS logits agree with fp32-on-CPU. Also prints a baseline generation and per-layer residual norms."""
from __future__ import annotations

import argparse
import time

import torch

from common import Recorder, Steerer, chat_prompt, get_layers, load_model, log_progress


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="0.8b")
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    model, tok = load_model(args.model, args.device, args.dtype)
    layers = get_layers(model)
    nL = len(layers)
    print("layers:", nL, "hidden:", model.config.hidden_size if hasattr(model.config, "hidden_size") else "?")
    dev = next(model.parameters()).device

    texts = ["مرحباً، كيف حالك اليوم؟", "شحالك؟ من زمان ما شفتك."]
    enc = tok([chat_prompt(tok, t) for t in texts], return_tensors="pt", padding=True).to(dev)

    with torch.no_grad():
        with Recorder(model) as rec:
            out0 = model(**enc).logits.float()
        assert len(rec.acts) == nL, f"recorded {len(rec.acts)} of {nL} layers"
        norms = [rec.acts[i][:, -1].float().norm(dim=-1).mean().item() for i in range(nL)]
        print("last-token residual norm per layer:", [round(n, 1) for n in norms])

        st = Steerer(model)
        d = model.config.hidden_size if hasattr(model.config, "hidden_size") else rec.acts[0].shape[-1]
        with st.steer({nL // 2: torch.zeros(d)}):
            out_zero = model(**enc).logits.float()
        diff0 = (out_zero - out0).abs().max().item()
        v = torch.randn(d)
        v = v / v.norm() * norms[nL // 2]
        with st.steer({nL // 2: v}):
            out_big = model(**enc).logits.float()
        diff1 = (out_big - out0).abs().max().item()
        out_after = model(**enc).logits.float()
        diff_after = (out_after - out0).abs().max().item()
    print(f"zero-add max|Δlogit|={diff0:.4g} (expect 0), big-add={diff1:.4g} (expect >0), after-removal={diff_after:.4g} (expect 0)")
    assert diff0 == 0.0 and diff1 > 1.0 and diff_after == 0.0

    # generation smoke test
    prompt = chat_prompt(tok, "ما هي أفضل طريقة لتعلم لغة جديدة؟ أجب باختصار.")
    e = tok(prompt, return_tensors="pt").to(dev)
    t0 = time.time()
    with torch.no_grad():
        g = model.generate(**e, max_new_tokens=60, do_sample=False, repetition_penalty=1.1)
    dt = time.time() - t0
    new = g[0, e["input_ids"].shape[1]:]
    print(f"gen {len(new)} tok in {dt:.1f}s ({len(new)/dt:.1f} tok/s):", tok.decode(new, skip_special_tokens=True))

    # numeric check vs fp32 CPU (small model only)
    if args.model == "0.8b" and str(dev) != "cpu":
        m32, _ = load_model(args.model, "cpu", "fp32")
        with torch.no_grad():
            ref = m32(**enc.to("cpu")).logits.float()
        mask = enc["attention_mask"].bool().cpu()
        a = out0.cpu()[mask].log_softmax(-1)
        b = ref[mask].log_softmax(-1)
        top_agree = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
        kl = torch.nn.functional.kl_div(a, b, log_target=True, reduction="batchmean").item()
        print(f"bf16-MPS vs fp32-CPU: top1 agreement={top_agree:.3f}, KL={kl:.4f}")
    log_progress(f"sanity_hooks ok on {args.model} ({args.dtype}, {dev}): {nL} layers hooked, zero-add no-op, "
                 f"steer changes logits (max Δ={diff1:.1f}), gen {len(new)/dt:.1f} tok/s")


if __name__ == "__main__":
    main()
