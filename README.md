# Zero-Shot Text Restoration via Masked Diffusion Models

An ablation study comparing an **autoregressive** language model and a **masked diffusion language model (MDLM)** on the task of zero-shot text restoration: filling in masked/corrupted spans of a document without any task-specific fine-tuning.

**Main result:** averaged over 2,400 restorations, the masked diffusion model scores higher than the autoregressive baseline on ROUGE-L (0.752 vs. 0.445) and BERTScore (0.938 vs. 0.863), and is more than 18x faster per document. The baseline has lower (better) perplexity.

Full write-up: [report (PDF)](Zero-shot_Text_Restoration_via_Diffusion_Models.pdf)

## Motivation

Autoregressive (AR) language models generate text left-to-right, which makes controlled infilling awkward: they rely on Fill-in-the-Middle (FIM) prompting tricks to condition on both a prefix and a suffix. Masked diffusion language models instead generate all tokens jointly through iterative denoising, making bidirectional infilling a native operation rather than a prompting workaround.

This project asks: **does that structural advantage translate into better zero-shot restoration quality**, and how do the two paradigms trade off against corruption type, corruption severity, and inference cost?

## Method

Text is corrupted with two strategies, then restored by each model and scored against the original:

- **Corruption strategies** ([src/data.py](src/data.py))
  - `RandomTokenMasking` — independently masks a random subset of individual words.
  - `SpanMasking` — masks a single contiguous run of words (a structured gap).
- **Restoration models** ([src/models.py](src/models.py))
  - `QwenFIMRestorer` — [Qwen2.5-Coder](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B) via Fill-in-the-Middle prompting (AR baseline).
  - `MDLMRestorer` — [kuleshov-group/mdlm-owt](https://huggingface.co/kuleshov-group/mdlm-owt), a masked diffusion LM restored via iterative denoising ([src/mdlm_utils.py](src/mdlm_utils.py)), with the number of denoising steps as an ablation axis.
- **Evaluation** ([src/eval.py](src/eval.py)) — ROUGE-L F1, BERTScore (precision/recall/F1), and perplexity (GPT-2), plus wall-clock latency.

The full ablation grid varies masking ratio (0.1 / 0.3 / 0.5), corruption type (span / random token), and — for MDLM — the number of denoising timesteps, over a sample of [WikiText-103](https://huggingface.co/datasets/Salesforce/wikitext).

## Repository structure

```
src/
  data.py             # dataset loading + corruption strategies
  models.py           # Restorer wrappers (Qwen FIM, MDLM)
  mdlm_utils.py        # MDLM denoising loop, mask-token/token-alignment helpers
  flash_attn_shim.py  # pure-PyTorch stand-in for flash-attn (T4-compatible)
  eval.py             # ROUGE-L / BERTScore / perplexity computation
tests/                # unit tests, run entirely against mock/toy data
run_experiment.ipynb  # Colab entrypoint: runs the full ablation study with real models
data/
  ablation_study_results/      # results (CSV, JSON) and plots of the main ablation
  appendix_A_timesteps_MDLM/   # extra run: MDLM from 1 to 128 denoising steps
```

## Getting started

```bash
pip install -r requirements.txt
pytest
```

The test suite and all local development run exclusively against dummy/mock inference and a small in-memory toy dataset — no model weights or datasets are downloaded. Real inference (Qwen2.5-Coder, MDLM, real WikiText-103, real BERTScore/perplexity) only happens inside [run_experiment.ipynb](run_experiment.ipynb), intended to run on Colab with a GPU (`use_mock=False`).

## Results

100 WikiText-103 documents, two corruption types and three masking ratios, for one Qwen configuration and three MDLM timestep settings: 2,400 restorations on a single Colab T4 GPU.

| Model | ROUGE-L F1 | BERTScore F1 | Perplexity (geometric mean) | Latency (s) |
|---|---:|---:|---:|---:|
| Qwen2.5-Coder-0.5B (FIM) | 0.445 | 0.863 | **16.2** | 5.74 |
| MDLM | **0.752** | **0.938** | 143.3 | **0.31** |

- **Scattered gaps are where the baseline breaks.** Going from one contiguous gap to random missing words, Qwen's ROUGE-L falls from 0.672 to 0.219, while MDLM goes from 0.740 to 0.765.
- **Few denoising steps are enough.** With 4 steps instead of 16, MDLM's average BERTScore drops by about 0.002 and latency falls from 0.52 s to 0.14 s.

![BERTScore by masking ratio](data/ablation_study_results/bertscore_f1_vs_ratio.png)

![MDLM quality and latency by number of denoising steps](data/ablation_study_results/mdlm_timesteps_tradeoff.png)

**Limitations.** The comparison is not perfectly matched: Qwen2.5-Coder is about 4x larger and trained mainly on code, while MDLM is trained on web text. For scattered gaps Qwen needs one prompt per missing word, which also affects its latency. Perplexity is measured with GPT-2, itself autoregressive, and may favor Qwen.

All per-restoration scores and the other plots are in [data/ablation_study_results/](data/ablation_study_results/).

## License

Released under the [MIT License](LICENSE).
