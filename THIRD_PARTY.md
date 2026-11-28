# Third-party code, data and models

No third-party source code is copied into this repository as files, apart from the prompt template noted in the first row.
Models, SAE weights and text corpora are downloaded at run time and are not redistributed here.

| What | Source | Licence | How it is used here |
|---|---|---|---|
| Prompt template `"It's {time} on {day}"` and the list of 8 times of day | goodfire-ai/sae-manifold, `data.py` (days builder), https://github.com/goodfire-ai/sae-manifold | MIT | Copied into `src/data.py` (`TIMES`, first entry of `TIME_TEMPLATES`). The other templates are our own. |
| Two greedy feature-selection procedures ("statistical" from SAE codes, "geometric" from decoder directions) | goodfire-ai/sae-manifold, `subspace_capture.py` | MIT | Re-implemented in `src/sae_eval.py` from the description of that file, with an explicit target so the same code scores the 2D circle plane. Not compared line by line with the original. |
| Setups of "Not All Language Model Features Are One-Dimensionally Linear" (Engels et al., 2024, arXiv 2405.14860): arithmetic day/month prompts, circular probe, intervention family | Paper and its public code | see the paper's repository | Re-implemented from the paper's description in `scripts/engels_reconcile.py` to reconcile with our result. No code copied. |
| Gemma Scope SAE weights (`params.npz`), JumpReLU encode/decode formulas | `google/gemma-scope-2b-pt-res`, `google/gemma-scope-9b-pt-res` on Hugging Face (Lieberum et al., 2024) | CC-BY-4.0 (as stated on the model cards) | Loaded by `src/sae.py`. Not redistributed. |
| Llama Scope SAE loader (format only; no Llama SAE results are reported) | OpenMOSS Llama Scope format | check source | `src/sae.py` loader, unit-tested on a fake checkpoint only. |
| Gemma-2-2B, Gemma-2-9B | `google/gemma-2-2b`, `google/gemma-2-9b` | Gemma Terms of Use (gated: accept on Hugging Face) | Activations are read from them. Not redistributed. |
| Llama-3.1-8B | `meta-llama/Llama-3.1-8B` | Llama 3.1 Community License (gated) | Activations are read from it. Not redistributed. |
| WikiText-103 test split | Merity et al. 2016 | CC BY-SA 3.0 | Passages used to measure general language-modelling damage. Not redistributed. |
| distilgpt2 | Hugging Face `distilgpt2` | Apache-2.0 | CPU smoke tests only. |

Libraries: PyTorch, Hugging Face `transformers`, `huggingface_hub` and `safetensors`, NumPy, SciPy, pandas, Matplotlib.

The MIT copyright notice of goodfire-ai/sae-manifold is kept next to the copied template in `src/data.py`.
