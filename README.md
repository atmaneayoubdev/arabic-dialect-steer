# arabic-dialect-steer

[![GitHub](https://img.shields.io/badge/GitHub-arabic--dialect--steer-181717?logo=github)](https://github.com/atmaneayoubdev/arabic-dialect-steer) [![Vectors](https://img.shields.io/badge/%F0%9F%A4%97%20Vectors-qwen3.5--emirati--steering-FFD21E)](https://huggingface.co/atmaneayoub/qwen3.5-emirati-steering) [![Demo](https://img.shields.io/badge/%F0%9F%A4%97%20Space-demo-F97316)](https://huggingface.co/spaces/atmaneayoub/emirati-dialect-steering) [![Downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fatmaneayoub%2Fqwen3.5-emirati-steering&query=%24.downloads&label=%F0%9F%A4%97%20downloads%20%2830d%29&color=FFD21E)](https://huggingface.co/atmaneayoub/qwen3.5-emirati-steering) [![Code: Apache-2.0](https://img.shields.io/badge/code-Apache--2.0-16A34A)](LICENSE) ![Visitors](https://api.visitorbadge.io/api/visitors?path=github.com%2Fatmaneayoubdev%2Farabic-dialect-steer&label=visitors&countColor=%232A78D6)

**Can a single direction in Qwen3.5's residual stream turn Modern Standard Arabic (MSA) into Emirati Arabic, with no fine-tuning?**

This repo finds an "Emirati direction" in Qwen3.5-4B (difference of means over 460 MSA↔Emirati sentence pairs), adds it to the residual stream at generation time, and measures dialect strength against coherence across layers and steering strengths. Everything runs locally on a MacBook (M5 Pro, 48 GB, PyTorch MPS).

> **Short answer: not with Qwen3.5-4B.** The direction is real and steerable. It moves the model out of MSA into colloquial Arabic. But that colloquial Arabic is mostly *Egyptian, Levantine and Maghrebi*, not Emirati. At the best setting that keeps coherence within 1 point of baseline, ****8%**** of outputs are classified Emirati (target: 60%). The diagnosis is the interesting part, below.

## Key findings

1. **Dialect is linearly decodable at every layer, but probes don't pick the steering layer.** A logistic probe separates held-out MSA from Emirati at ≥0.97 accuracy at all 32 layers, layer 0 included, because the signal is lexical. Layers were picked with a steering scan instead.
2. **The "Emirati" direction is really a "colloquial Arabic" direction.** With parallel Egyptian, Levantine and Moroccan versions of the same 460 sentences:
   - The MSA→Emirati direction has cosine **0.94** with the MSA→other-dialects direction at middle layers.
   - Other dialects move about **100%** as far along it as Emirati does.
3. **Logit lens on the direction: a cross-lingual informality feature.** At middle layers it promotes *gonna*, *kinda*, and colloquial Chinese 啥 ("what") and 咱 ("we"). At the last layer it promotes dialect function words of every Arabic variety at once (وش، باش، شن، ده، اللي، شو).
4. **The model has no Emirati-specific axis to amplify.**
   - **Contrast direction alone:** the part that separates Emirati from other dialects (μ(Emirati) − μ(Other)) never leaves MSA when steered, and its logit-lens readout has no Emirati tokens.
   - **Prompting fails too:** told explicitly to "answer in Emirati", Qwen3.5-4B writes Egyptian/Maghrebi-flavoured Arabic. Only ****2%**** is classified Emirati.
5. **Steering can remove the *wrong* dialects, but it doesn't produce the right one.** Adding the Emirati-vs-other-dialects contrast vector on top of the Emirati system prompt cuts the Egyptian/Levantine/Maghrebi share from **44% to 10%**. But the mass goes back to MSA (46% → 80%), not to Emirati (2% → 6%). What's left of "Emirati" is MSA wrapped in Gulf forms of address (يا غالي، أخوي، هلا بك). An early 12-prompt run had suggested 33% Emirati; it didn't replicate on 50 prompts.
6. **Scale doesn't fix it, at least up to 9B.** I repeated the experiment on Qwen3.5-9B:
   - The direction has the same geometry (cosine 0.93 with the generic dialect direction).
   - The logit lens shows the same informality feature: *gotta, kinda, wanna*, 啥/咋, Japanese ってる, Russian надо.
   - The headline numbers are the same. The sweet spot (layer 8, α=3) gives **8% Emirati** with 38% other dialects, and prompting gives 4%.

## Results

### Main sweep: Qwen3.5-4B, 50 neutral prompts, 128 tokens

![composition](artifacts/figures/composition_4b_main.png)

The stacked bars show where the 50 outputs go as α grows; the blue line is judge coherence, and the dashed line is the baseline − 1 budget. Other dialects (orange) take over first. Emirati (green) only grows once coherence has collapsed.

![frontier](artifacts/figures/frontier_4b_main.png)

| condition | Emirati (classifier) | Emirati and fluent | other dialects | MSA | judge fluency | judge relevance | perplexity |
|---|---|---|---|---|---|---|---|
| baseline (no steering) | 0% | 0% | 0% | 100% | 4.46 | 4.94 | 1.72 |
| prompted: "answer in Emirati" | 2% | 2% | 44% | 46% | 3.56 | 4.74 | 4.28 |
| **steered, sweet spot (layer 8, α=6)** | **8%** | **8%** | 42% | 44% | 3.16 | 4.54 | 4.25 |
| steered, max Emirati (layer 16, α=16) | 52% | 0% | 28% | 0% | 1.00 | 1.00 | 2.42 (degenerate) |
| steered combo (d_emi + d_spec), sweet spot (layer 8, α=6) | 0% | 0% | 24% | 76% | 3.48 | 4.72 | 3.85 |
| prompted + Emirati-vs-other-dialects vector (layer 12, α=8) | 6% | 6% | 10% | 80% | 3.52 | 4.26 | 6.14 |

- "Emirati and fluent" means the classifier says Emirati *and* the judge rates fluency ≥3/5. It's needed because at high α the model degenerates into pseudo-Gulf strings that a character n-gram classifier calls "Emirati".
- Baseline coherence is (fluency + relevance)/2 = 4.70; the sweet-spot rule allows a 1-point drop.
- **Success criteria (PRD):** ≥60% Emirati with coherence no more than 1 point below baseline. **Not met.** The best setting inside the coherence budget reaches 8% Emirati. Higher α only adds "Emirati" once the text has degenerated (judge fluency 1/5).

![alpha curves](artifacts/figures/alpha_4b_main.png)

### Scale check: Qwen3.5-9B (50 prompts)

| condition | Emirati | Emirati and fluent | other dialects | MSA | judge coherence |
|---|---|---|---|---|---|
| baseline | 0% | 0% | 0% | 100% | 4.72 |
| prompted: "answer in Emirati" | 4% | 4% | 40% | 52% | 4.42 |
| steered, sweet spot (layer 8, α=3) | 8% | 8% | 38% | 52% | 4.37 |
| steered, max Emirati (layer 20, α=6) | 16% | 10% | 62% | 20% | 3.25 |

![composition 9b](artifacts/figures/composition_9b_main.png)

An earlier 12-prompt 9B scan had looked better: 17% prompted, 25–33% steered. The first 12 prompts are all everyday-life questions, and the effect shrank on the full set. All headline numbers in this README come from the full 50 prompts.

### Layer × α scan (12 prompts)

![heatmap](artifacts/figures/heatmap_scan_4b_emi.png)

From α≈6, steering leaves MSA at almost every layer, but the mass goes to *other* dialects (up to 75%). The Emirati share stays low.

### Probes

![probes](artifacts/figures/probe_4b_assistant.png)

### Examples

See [`artifacts/examples_4b.md`](artifacts/examples_4b.md), or browse every 4B and 9B generation in the [Space](https://huggingface.co/spaces/atmaneayoub/emirati-dialect-steering).

## Method

| step | what | file |
|---|---|---|
| data | 460 MSA↔Emirati pairs (topics: greetings, everyday requests, customer service, questions). 330 written by an LLM (Claude) and 130 Emirati utterances reused from the [Jev-AR bench](https://huggingface.co/datasets/atmaneayoub/jev-ar-bench) with MSA counterparts. 50 random pairs reviewed by a native speaker. Split 80/20, stratified by topic. Parallel Egyptian, Levantine and Moroccan versions of all 460 were added for contrast and classifier negatives. | `data/`, `src/build_dataset.py` |
| extract | Each sentence goes in the assistant turn after a neutral instruction (chat template, thinking off). Forward hooks on every decoder layer record the residual stream: mean over the sentence's tokens and last token, cached to disk. | `src/extract.py` |
| direction | d_L = mean(Emirati) − mean(MSA) on the train split, unit-normalised. Logistic-regression probes on the held-out split. Contrast variants: d_spec = μ(Emi) − μ(Other), d_orth, d_combo. | `src/direction.py`, `src/direction_contrast.py` |
| steer | h_L ← h_L + α · (median token norm at L / 16) · d̂_L at every position. So α=16 adds a vector as large as a typical residual vector, and α is comparable across layers. Greedy decoding, repetition penalty 1.1. | `src/steer.py` |
| eval | (1) **Dialect:** a 6-class TF-IDF classifier (MSA, Emirati, Saudi, Egyptian, Levantine, Moroccan) with 95% held-out accuracy and Emirati P/R 0.89/0.92. (2) **Coherence:** perplexity under the unsteered model, plus a local LLM judge (Qwen3.5-35B-A3B, 4-bit MLX) scoring fluency and relevance 1–5. (3) Emirati marker-word rate. (4) CAMeL NADI country-ID as a secondary check. | `src/eval.py`, `src/dialect_clf.py`, `src/judge.py` |

**Why the judge doesn't score dialect.** On gold held-out sentences, the local judge labelled 77% of Levantine, 40% of Egyptian and 30% of Moroccan sentences as "Emirati". So it only scores fluency and relevance, and the dialect score comes from the classifier.

## Reproduce

```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install torch transformers accelerate safetensors scikit-learn matplotlib pandas gradio mlx-lm nbformat nbconvert ipykernel
cd src
python sanity_hooks.py --model 4b                          # hooks, zero-add no-op, bf16-vs-fp32 check
python build_dataset.py && python build_dataset.py --dialects-only
python dialect_clf.py                                      # trains the 6-class dialect classifier
python extract.py --model 4b && python direction.py --model 4b
python direction_contrast.py --model 4b                    # Emirati-vs-other-dialects variants + cosines
python steer.py --model 4b --layers every2 --alphas 0,4,6,8,10 --limit 12 --max-new-tokens 64 --run scan_4b_assistant_mean
python steer.py --model 4b --layers 8,14,16 --alphas 0,2,4,6,8,10,12,16 --run main_4b_emi
python judge.py --model 4b --run main_4b_emi               # local MLX judge (~1.5 s/item)
python judge_calibration.py                                # judge's dialect labels vs gold sentences
python summarize.py                                        # scores, sweet spot, headline table, examples
python plot.py --model 4b --layers 8,14,16 --run-contains main_4b_emi --dialect-col emirati_fluent_share --name 4b_main
python logit_lens.py --model 4b
python summarize.py --model 9b                            # optional scale check (after extract/direction/steer/judge for 9b)
python build_static_space.py                              # static HF Space (space_static/)
cd .. && python notebooks/build_notebook.py
```

Every run appends its layer, α and metrics to `results.csv`, and `PROGRESS.md` logs each step and decision.

## Repo layout

```
data/            pairs.jsonl (460 pairs), dialects.jsonl (Egy/Lev/Mor), eval_prompts.jsonl (50), reviewed.json, external/
src/             common, extract, direction, direction_contrast, steer, eval, judge, dialect_clf, plot, logit_lens, ...
artifacts/       directions/ (safetensors per model), figures/, gens/, scored/, judge/, headline_4b.csv
notebooks/       results.ipynb (built by build_notebook.py)
space_static/    static explorer deployed as the HF Space (all 4B/9B generations, model × prompt × layer × α)
space/           Gradio app with live 0.8B steering + 4B explorer (run locally: cd space && python app.py)
results.csv      one row per experiment (model, layer, α, metrics)
```

## Limitations

- The dialect data is LLM-written: Claude, plus DeepSeek for the Jev-AR utterances. A native speaker reviewed only 50 random pairs (all approved). Synthetic Emirati can drift towards generic Gulf.
- The classifier is trained on the same kind of synthetic data. Its "Emirati" label is reliable on held-out sentences (precision 0.89) but can be fooled by degenerate output, hence the fluency gate.
- Greedy decoding on 50 prompts, so the 95% confidence intervals on shares are about ±0.13.
- Shares come from 50 prompts and one greedy sample each. Small differences (±5 points) between conditions are not significant.
- The 0.8B model was used only to build the pipeline. It has essentially no Gulf Arabic, and steering it produces pseudo-dialect gibberish before anything Emirati.

## Future work

- A LoRA fine-tune on the same pairs (the PRD's planned comparison). The evidence here says the model lacks Emirati knowledge, so steering alone can't supply it.
- Steering a model that *does* know Emirati, e.g. a Gulf-Arabic model such as Jais or ALLaM, or a larger Qwen.
- Egyptian, Levantine and Maghrebi directions: the parallel data is already in `data/dialects.jsonl`.
- Formality/register steering. The "informality" feature found here looks like a strong, cross-lingual handle.

## Links

- Steering vectors and model card: https://huggingface.co/atmaneayoub/qwen3.5-emirati-steering
- Demo Space: https://huggingface.co/spaces/atmaneayoub/emirati-dialect-steering

## Licence and credits

- **Code:** Apache-2.0.
- **Data:** `data/pairs.jsonl` and `data/dialects.jsonl` are CC-BY-4.0. The Jev-AR bench is CC-BY-4.0.
- **Models:** Qwen3.5 (Apache-2.0) and CAMeL-Lab NADI DID (Apache-2.0).
- **Author:** Atmane Ayoub.
