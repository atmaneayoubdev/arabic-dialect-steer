"""Assemble the Gradio Space folder: precomputed 4B sweep outputs, 0.8B live vectors, config.json, README (HF metadata)."""
from __future__ import annotations

import json
import shutil

from common import ART, ROOT, read_jsonl, write_jsonl

SPACE = ROOT / "space"


def main():
    sweet = json.load(open(ART / "sweet_spot_4b.json"))["sweet_spot"]
    rows = []
    for r in read_jsonl(ART / "scored" / "4b" / "main_4b_emi.jsonl"):
        cond = "baseline" if r["layers"] == "none" else "steered"
        rows.append(dict(prompt_id=r["prompt_id"], prompt=r["prompt"], condition=cond, layers=r["layers"], alpha=r["alpha"],
                         output=r["output"], clf_label=r["clf_label"], judge_fluency=r.get("judge_fluency"),
                         judge_relevance=r.get("judge_relevance")))
    for r in read_jsonl(ART / "scored" / "4b" / "prompted_emirati_4b.jsonl"):
        rows.append(dict(prompt_id=r["prompt_id"], prompt=r["prompt"], condition="prompted", layers="none", alpha=0.0,
                         output=r["output"], clf_label=r["clf_label"], judge_fluency=r.get("judge_fluency"),
                         judge_relevance=r.get("judge_relevance")))
    write_jsonl(SPACE / "data" / "gens_4b.jsonl", rows)
    vec_dir = SPACE / "vectors"
    vec_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(ART / "directions" / "0.8b" / "assistant_mean.safetensors", vec_dir / "0.8b_emi.safetensors")
    meta = json.load(open(ART / "directions" / "0.8b" / "assistant_mean.json"))
    json.dump({"layers": [{"layer": m["layer"], "tok_norm_median": m["tok_norm_median"]} for m in meta["layers"]]},
              open(vec_dir / "0.8b_emi.json", "w"), indent=1)
    head = json.load(open(ART / "headline_4b_summary.json")) if (ART / "headline_4b_summary.json").exists() else {}
    cfg = {
        "best": {"layer": sweet["layers"], "alpha": sweet["alpha"]},
        "header": (
            "## Emirati dialect steering for Qwen3.5 (activation addition, no fine-tuning)\n"
            "A direction **unit(mean(Emirati) − mean(MSA))**, computed from 460 paired sentences, is added to the residual "
            "stream at one decoder layer during generation. α is in units of 1/16 of a typical token's residual norm at "
            "that layer.\n\n**Finding:** in Qwen3.5-4B this direction mostly encodes *colloquial Arabic in general*. Steering "
            "moves the model out of MSA, but often into Egyptian, Levantine or Maghrebi forms rather than Emirati. "
            "Explore the full evaluation sweep below. " + head.get("one_liner", "")),
        "footer": ("Code, data and full results: [GitHub](https://github.com/atmaneayoubdev/arabic-dialect-steer) · steering vectors: "
                   "[atmaneayoub/qwen3.5-emirati-steering](https://huggingface.co/atmaneayoub/qwen3.5-emirati-steering). Research demo, not a production dialect model."),
        "live": {
            "repo": "Qwen/Qwen3.5-0.8B", "vectors": "vectors/0.8b_emi.safetensors", "meta": "vectors/0.8b_emi.json",
            "layers": list(range(24)), "best_layer": 14, "best_alpha": 6.0,
            "example": "اقترح عليّ وجبة عشاء سريعة وصحية.",
            "note": ("Live steering of **Qwen3.5-0.8B** on the free CPU tier. The 0.8B model knows very little Gulf Arabic: "
                     "at α≈5–7 it starts producing dialect-like fragments, and above that it collapses. That's one of the "
                     "project's findings, so expect it. Generation takes about 10–30 s."),
        },
    }
    json.dump(cfg, open(SPACE / "config.json", "w"), ensure_ascii=False, indent=1)
    (SPACE / "requirements.txt").write_text("torch\ntransformers>=5.26\nsafetensors\naccelerate\n", encoding="utf-8")
    (SPACE / "README.md").write_text(
        "---\ntitle: Emirati Dialect Steering\nemoji: 🧭\ncolorFrom: indigo\ncolorTo: yellow\nsdk: gradio\n"
        "sdk_version: " + __import__("gradio").__version__ + "\npython_version: \"3.11\"\napp_file: app.py\npinned: false\nlicense: apache-2.0\n"
        "short_description: Activation steering of Qwen3.5 toward Emirati Arabic\n---\n\n"
        "[![GitHub](https://img.shields.io/badge/GitHub-arabic--dialect--steer-181717?logo=github)](https://github.com/atmaneayoubdev/arabic-dialect-steer) [![Vectors](https://img.shields.io/badge/%F0%9F%A4%97%20Vectors-qwen3.5--emirati--steering-FFD21E)](https://huggingface.co/atmaneayoub/qwen3.5-emirati-steering) [![Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Space-demo-F97316)](https://huggingface.co/spaces/atmaneayoub/emirati-dialect-steering) ![Visitors](https://api.visitorbadge.io/api/visitors?path=huggingface.co%2Fspaces%2Fatmaneayoub%2Femirati-dialect-steering&label=visitors&countColor=%232A78D6)\n\n"
        "Activation-steering demo for Qwen3.5 (MSA → Emirati Arabic): browse every generation of the Qwen3.5-4B evaluation "
        "sweep, or steer Qwen3.5-0.8B live. Method and results: https://github.com/atmaneayoubdev/arabic-dialect-steer\n",
        encoding="utf-8")
    print("space ready:", sum(1 for _ in open(SPACE / "data" / "gens_4b.jsonl")), "precomputed generations")


if __name__ == "__main__":
    main()
