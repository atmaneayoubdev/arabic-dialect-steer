"""Gradio demo: Emirati dialect steering for Qwen3.5 (activation addition, no fine-tuning).

Tab 1, "4B results explorer": every generation from the Qwen3.5-4B evaluation sweep (50 prompts × layers × α),
  baseline next to steered, with the dialect-classifier label and judge scores. Instant, no GPU needed.
Tab 2, "Live steering (0.8B, CPU)": a free CPU Space can't run the 4B interactively, so this tab steers
  Qwen3.5-0.8B live with the same method. Expect the small model to break into pseudo-dialect quickly.
"""
from __future__ import annotations

import contextlib
import json
import threading
from pathlib import Path

import gradio as gr
import torch
from safetensors.torch import load_file

HERE = Path(__file__).parent
CFG = json.load(open(HERE / "config.json"))
ALPHA_DIV = 16.0

# ------------------------------------------------------------------ tab 1: precomputed 4B sweep
GENS = [json.loads(l) for l in open(HERE / "data" / "gens_4b.jsonl", encoding="utf-8")]
PROMPTS = {}
for r in GENS:
    PROMPTS.setdefault(r["prompt_id"], r["prompt"])
BY = {(r["prompt_id"], r["condition"], r["layers"], r["alpha"]): r for r in GENS}
LAYERS = sorted({r["layers"] for r in GENS if r["condition"] == "steered"}, key=int)
ALPHAS = sorted({r["alpha"] for r in GENS if r["condition"] == "steered"})
PROMPT_CHOICES = [f"{k} · {v[:70]}" for k, v in PROMPTS.items()]


def fmt(r):
    if r is None:
        return "(not in sweep)", ""
    tag = f"classifier: **{r['clf_label']}**"
    if r.get("judge_fluency") is not None:
        tag += f" · judge fluency {r['judge_fluency']}/5 · relevance {r['judge_relevance']}/5"
    return r["output"], tag


def explore(prompt_choice, layer, alpha):
    pid = prompt_choice.split(" · ")[0]
    b_out, b_tag = fmt(BY.get((pid, "baseline", "none", 0.0)))
    s_out, s_tag = fmt(BY.get((pid, "steered", str(layer), float(alpha))))
    p_out, p_tag = fmt(BY.get((pid, "prompted", "none", 0.0)))
    return PROMPTS[pid], b_out, b_tag, s_out, s_tag, p_out, p_tag


# ------------------------------------------------------------------ tab 2: live 0.8B
LIVE = CFG["live"]
_model = _tok = None
LOCK = threading.Lock()


def _load():
    global _model, _tok, units, scales
    if _model is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        _tok = AutoTokenizer.from_pretrained(LIVE["repo"])
        _model = AutoModelForCausalLM.from_pretrained(LIVE["repo"], dtype=torch.float32).eval()
        units = {int(k.split(".")[1]): v for k, v in load_file(str(HERE / LIVE["vectors"])).items()}
        meta = json.load(open(HERE / LIVE["meta"]))
        scales = {m["layer"]: m["tok_norm_median"] / ALPHA_DIV for m in meta["layers"]}
    return _model, _tok


@contextlib.contextmanager
def steer(model, layer: int, alpha: float):
    if alpha == 0:
        yield
        return
    v = alpha * scales[layer] * units[layer]
    h = model.model.layers[layer].register_forward_hook(
        lambda m, i, o: o + v if not isinstance(o, tuple) else (o[0] + v,) + o[1:])
    try:
        yield
    finally:
        h.remove()


@torch.no_grad()
def _gen(model, tok, prompt, max_new_tokens):
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    enc = tok(text, return_tensors="pt", add_special_tokens=False)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.1,
                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def live(prompt, layer, alpha, max_new_tokens):
    model, tok = _load()
    with LOCK:
        base = _gen(model, tok, prompt, int(max_new_tokens))
        with steer(model, int(layer), float(alpha)):
            steered = _gen(model, tok, prompt, int(max_new_tokens))
    return base, steered


# ------------------------------------------------------------------ UI
with gr.Blocks(title="Emirati dialect steering") as demo:
    gr.Markdown(CFG["header"])
    with gr.Tab("4B results explorer"):
        with gr.Row():
            p_dd = gr.Dropdown(PROMPT_CHOICES, value=PROMPT_CHOICES[0], label="Prompt (from the 50-prompt eval set)")
        with gr.Row():
            l_dd = gr.Dropdown(LAYERS, value=CFG["best"]["layer"], label="Layer")
            a_dd = gr.Dropdown(ALPHAS, value=CFG["best"]["alpha"], label="α (steering strength)")
        prompt_box = gr.Textbox(label="Prompt", rtl=True, interactive=False)
        with gr.Row():
            with gr.Column():
                b_box = gr.Textbox(label="Baseline (no steering)", lines=9, rtl=True)
                b_tag = gr.Markdown()
            with gr.Column():
                s_box = gr.Textbox(label="Steered", lines=9, rtl=True)
                s_tag = gr.Markdown()
            with gr.Column():
                pr_box = gr.Textbox(label="Prompted: 'answer in Emirati' (no steering)", lines=9, rtl=True)
                pr_tag = gr.Markdown()
        outs = [prompt_box, b_box, b_tag, s_box, s_tag, pr_box, pr_tag]
        for c in (p_dd, l_dd, a_dd):
            c.change(explore, [p_dd, l_dd, a_dd], outs)
        demo.load(explore, [p_dd, l_dd, a_dd], outs)
    with gr.Tab("Live steering (0.8B, CPU)"):
        gr.Markdown(LIVE["note"])
        lp = gr.Textbox(label="Prompt (MSA or English)", value=LIVE["example"], lines=2, rtl=True)
        with gr.Row():
            ll = gr.Dropdown([str(L) for L in LIVE["layers"]], value=str(LIVE["best_layer"]), label="Layer")
            la = gr.Slider(0, 16, value=LIVE["best_alpha"], step=0.5, label="α")
            lm = gr.Slider(16, 160, value=64, step=16, label="max new tokens")
        btn = gr.Button("Generate", variant="primary")
        with gr.Row():
            lb = gr.Textbox(label="Baseline", lines=8, rtl=True)
            ls = gr.Textbox(label="Steered", lines=8, rtl=True)
        btn.click(live, [lp, ll, la, lm], [lb, ls])
    gr.Markdown(CFG["footer"])

if __name__ == "__main__":
    demo.queue(max_size=8).launch()
