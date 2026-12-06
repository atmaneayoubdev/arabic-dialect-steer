"""Export steering vectors for the Hugging Face model repo and the Space.

hf_export/<model>/<variant>/layer_XX.safetensors   one file per layer: tensor "direction" (unit, fp32) + metadata
hf_export/<model>/<variant>/all_layers.safetensors keys "layer.<L>"
hf_export/<model>/<variant>/meta.json              per-layer norms, probe metrics, recommended α
space/vectors/<model>_<variant>.safetensors (+ .json) for the Gradio app
"""
from __future__ import annotations

import argparse
import json
import shutil

from safetensors.torch import load_file, save_file

from common import ART, MODELS, ROOT, model_tag
from steer import ALPHA_DIV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="4b")
    ap.add_argument("--variants", default="emi,combo")
    ap.add_argument("--framing", default="assistant")
    ap.add_argument("--best-layer", type=int, required=True)
    ap.add_argument("--best-alpha", type=float, required=True)
    args = ap.parse_args()
    tag = model_tag(args.model)
    for var in args.variants.split(","):
        name = f"{args.framing}_mean" + ("" if var == "emi" else f"_{var}")
        vecs = load_file(str(ART / "directions" / tag / f"{name}.safetensors"))
        meta = json.load(open(ART / "directions" / tag / f"{name}.json"))
        out = ROOT / "hf_export" / f"qwen3.5-{tag}" / var
        out.mkdir(parents=True, exist_ok=True)
        for m in meta["layers"]:
            L = m["layer"]
            save_file({"direction": vecs[f"layer.{L}"].contiguous()}, out / f"layer_{L:02d}.safetensors", metadata={
                "model": meta["model"], "layer": str(L), "variant": var, "framing": args.framing, "pooling": "mean",
                "tok_norm_median": f"{m['tok_norm_median']:.6f}", "alpha_div": str(ALPHA_DIV),
                "usage": "h_L += alpha * (tok_norm_median / alpha_div) * direction  (output of decoder layer L, all positions)"})
        shutil.copy(ART / "directions" / tag / f"{name}.safetensors", out / "all_layers.safetensors")
        info = {"model_repo": MODELS[tag], "variant": var,
                "framing": args.framing, "pooling": "mean", "alpha_div": ALPHA_DIV,
                "recommended": {"layer": args.best_layer, "alpha": args.best_alpha},
                "layers": [{k: m[k] for k in ("layer", "raw_norm", "tok_norm_median", "probe_acc", "proj_acc", "cohens_d")}
                           for m in meta["layers"]]}
        json.dump(info, open(out / "meta.json", "w"), indent=1)
        sp = ROOT / "space" / "vectors"
        sp.mkdir(parents=True, exist_ok=True)
        shutil.copy(ART / "directions" / tag / f"{name}.safetensors", sp / f"{tag}_{var}.safetensors")
        json.dump({"layers": [{"layer": m["layer"], "tok_norm_median": m["tok_norm_median"]} for m in meta["layers"]]},
                  open(sp / f"{tag}_{var}.json", "w"), indent=1)
        print("exported", out)


if __name__ == "__main__":
    main()
