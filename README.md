# Location Beats Shape: A Token Hand-off Decides Where Concept Manifolds Can Be Steered

Report: [`report/Group6_2026AIY7509_report.pdf`](report/Group6_2026AIY7509_report.pdf).

Course project (Trustworthy LLMs, project 04: "Beyond Linear Directions: Discovering and Steering Concept Manifolds in LLMs").
Code, saved result summaries and notebooks that reproduce the report's figures and tables.

## Summary of findings

1. Days and months form circles in the residual stream of Gemma-2-2B, Gemma-2-9B and Llama-3.1-8B, and Gemma Scope SAEs split the day circle into many one-day features (Gemma-2-2B block 12: 6 features rebuild 80% of the circle plane; block 20 never reaches 80%).
2. At matched steering success, moving along the circle does not cause less damage than adding a mean difference. A flat 2-D circle reaches only 23-43% success on days; adding the off-plane class offset makes it tie mean-difference.
3. For days, SAE-feature steering needs larger pushes and ends up farther from the target day's activations (Mahalanobis distance to the target 15-27 vs 6-7) than mean-difference steering; for months it matched mean-difference. This holds for the Gemma Scope 16k SAEs we used.
4. Where the vector is added mattered more than its shape: within a few layers the concept moves from the concept word to the answer (readout) token. After this hand-off, steering the concept word fails, while the answer token can be steered after it and also some blocks before it. We find the hand-off for 18 concepts in Gemma-2-2B and Llama-3.1-8B and 10 in Gemma-2-9B, at a similar relative depth within Gemma and earlier in Llama; it moved by at most one block in 5 of 6 settings when the concept-to-answer gap grew from 5 to 72 tokens. All claims are for single-position residual steering.
5. A pre-registered rule for choosing the steering site (patch-scan finder, no layer sweep) passed its kill test only weakly (GO on both models, but one criterion held by design and a stricter addendum failed), and its confirmatory test on 8 new concepts did not confirm (wins 5/5/7 of 8, bar 6 in two models).

## Folder structure

| Path | Contents |
|---|---|
| `src/` | Library: prompts (`data.py`, `concepts.py`), activations, circle metrics (`manifold.py`), SAE loader and evaluation (`sae.py`, `sae_eval.py`), steering methods (`steering.py`), matched-success and distance metrics (`phase2_metrics.py`), plots |
| `scripts/` | Experiment runners and analysis (GPU runners, CPU analysers); PBS job templates (`pbs_template.pbs`, `confirm_*.pbs/.sh`) |
| `notebooks/` | Four notebooks that rebuild the report's key figures and tables from the saved results, on CPU |
| `results/` | Small result summaries (JSON, CSV, MD, TXT, PNG). `results/pragya/` holds the cluster runs (named after the IIT Delhi PRAGYA cluster); `results/phase1/` holds the first Phase-1 runs |
| `figures/` | Report key figures (PDF + PNG) written by `scripts/make_key_figures.py` |
| `THIRD_PARTY.md` | Credits and licences |
| `REPO_CHECK.md` | What was included and excluded, size, secret/path check |

Not in this repository: large raw arrays (`.npz`, 395 MB across 230 files: Engels reconciliation arrays, SAE-steering and head-patching arrays, Phase-1 activations). They are **kept on the cluster, regenerate with the scripts** below. Internal planning notes, the report sources and cluster access notes are not included either.

## Setup

- Python 3.10 or newer. Notebooks, analysers and `make_key_figures.py` need only `numpy`, `scipy`, `matplotlib`, `pandas` (see `requirements.txt`); no GPU and no model download.
- GPU runs (Phase 1, Phase 2, kill test, patching, head patching) need `torch`, `transformers`, `huggingface_hub`, `safetensors`, and one GPU. Everything in the report was run on one NVIDIA A100-80GB.
- Models (download beforehand; the cluster jobs run offline with `HF_HUB_OFFLINE=1`):
  - `google/gemma-2-2b` and `google/gemma-2-9b` (gated: accept the Gemma licence on Hugging Face)
  - `meta-llama/Llama-3.1-8B` (gated: request access on Hugging Face)
  - Gemma Scope residual SAEs, width 16k: `google/gemma-scope-2b-pt-res`, `google/gemma-scope-9b-pt-res`
  - Log in once with `huggingface-cli login` (token stays in your own HF cache; never commit it).
- Scripts take `--model <folder or HF id>` and read `$P4_HOME` (default `$HOME/p4`) for the models folder and the WikiText-103 test file (`$P4_HOME/data/wikitext103_test.txt`, used for the general-damage passages).

## Reproduce the figures and tables (CPU, from saved results)

    pip install -r requirements.txt
    jupyter notebook notebooks/            # run any notebook from the repo root or from notebooks/
    python scripts/make_key_figures.py     # rebuilds figures/ from results/pragya (run from the repo root)

## How to run each experiment

All commands are run from the repo root. `$M` = the folder with the downloaded models.

**Tests and CPU smoke runs**

    python scripts/test_phase2.py                                   # known-answer tests, about 75 s
    python scripts/run_phase1.py --model distilgpt2 --random-sae --sae-layers 3 --out <temp folder>
    python scripts/run_phase2.py --model distilgpt2 --random-sae --layer 3 --seeds 0 --n-test 4 --out <temp>

**Phase 1: circle and SAE capture** (Fig. manifold)

    python scripts/run_phase1.py --model $M/gemma-2-2b --sae-repo $M/gemma-scope-2b-pt-res --sae-layers 12,20 --out results/phase1/<run>
    python scripts/run_phase1.py --acts results/phase1/<run>/acts.npz --out ...   # re-analyse saved activations on CPU

**Phase 2: calibrated steering comparison** (steering table). One result file per layer, method, seed; resumable.

    python scripts/run_phase2.py --model $M/gemma-2-2b --sae-repo $M/gemma-scope-2b-pt-res --layer 12 --methods circle --max-minutes 24 --out results/phase2/2b
    python scripts/analyze_phase2.py --results results/phase2/2b                    # matched-success table + plots
    python scripts/h2_maha.py --results results/phase2/2b                          # check C: Mahalanobis vs damage
    python scripts/h2_maha_global.py --results results/phase2b/2b results/phase2b/9b   # check D: pooled-distribution distance
    python scripts/diag_layer.py --model $M/gemma-2-2b --probe-dir results/phase2/2b ...  # checks A/B: hand-off diagnostic (patching)

**Hand-off scan and where-to-steer kill test** (hand-off figure, scan grid, kill-test table)

    python scripts/killtest.py --model $M/gemma-2-2b --concept colours --out results/killtest/2b/colours --layers all --tf32 --max-minutes 16
    python scripts/analyze_killtest.py --root results/killtest --out results/pragya/killtest

**Template-distance control**

    python scripts/template_distance.py run --model $M/gemma-2-2b --concept days --out results/td/2b_days.json
    python scripts/template_distance.py analyze results/td/*.json

**Confirmatory test (8 new concepts, 3 models)**

    python scripts/confirm_tokcheck.py                 # tokenizer check, inside a job
    bash scripts/confirm_gen.sh <name> <2b|llama|9b> <concept> <layers> <queue> <walltime> <max-minutes>   # writes + submits one PBS job
    python scripts/analyze_confirm.py --root results/confirm --out results/pragya/confirm_kl

**Engels et al. reconciliation**

    python scripts/engels_reconcile.py --model $M/llama-3.1-8b --tag llama --theirs days:0-31 months:0-31:2 --ours days:4,8,12,16,20 --ours-probe-dir days=results/llama --seeds 0,1,2 --out results/engels --tf32
    python scripts/engels_analyze.py results/pragya/engels ; python scripts/engels_plot.py results/pragya/engels

**Supporting gates (appendix)**

    python scripts/n1_g1.py --model $M/gemma-2-2b --tag gemma2b --stages g1a_days,g1a_months,arith --out results/n1_g1   # answer-token circle
    python scripts/n1_g1_analyze.py --root results/n1_g1 --out results/n1_g1/analysis.json
    python scripts/n2_g1.py ... ; python scripts/n2_g1_analyze.py ...      # head patching at the answer token
    python scripts/n2_g2.py --model $M/gemma-2-2b --model-key 2b --concepts months,numbers,... --out results/n2_g2 --tag gemma2b ; python scripts/n2_g2_analyze.py ...
    python scripts/n3_g1.py ... ; python scripts/n3_g1_analyze.py ...      # SAE site x feature type (SAE steering figure)
    python scripts/n5_g1.py                                                 # hand-off depth across models (CPU, from result files)

Each script's docstring lists its full arguments. `--selftest` on the n1/n2 scripts runs CPU checks without a model. The docstrings mention "internal design notes"; those notes (pre-registered rules) are not part of this repository, but every rule that matters is restated in the analyser it belongs to.

## Report figure/table to notebook, script and result file

| Report item | Notebook | Script(s) | Result file(s) |
|---|---|---|---|
| Fig. manifold (circle + SAE capture) | `01_manifold_and_sae_capture` | `run_phase1.py` | `results/pragya/phase1/pragya-2b-full/metrics.json`, `pca_days_by_layer.png`, `sae_block*_capture.png` |
| Table: steering the day (A shape vs linear, B SAE vs mean-difference) | `02_steering_comparison` | `run_phase2.py`, `analyze_phase2.py`, `h2_maha.py`, `h2_maha_global.py` | `results/pragya/phase2b/{2b,9b}/analysis/`, `results/pragya/phase2/{2b,9b}/analysis/` |
| Table: months (Gemma) and days (Llama) | `02_steering_comparison` | same | `results/pragya/months/{2b,9b}/analysis/`, `results/pragya/llama/analysis/` |
| Fig. hand-off (a-d) | `03_handoff` | `diag_layer.py`, `killtest.py`, `analyze_killtest.py`, `n5_g1.py` | `results/pragya/killtest/results.json`, `killtest/<model>/<concept>/finder.json`, `results/pragya/phase2b/diag/`, `results/pragya/n5_g1/` |
| Appendix scan grid (`fig1_scan_grid_depth`) | `03_handoff` | `make_key_figures.py` | `results/pragya/killtest/`, `results/pragya/template_distance/`; `figures/fig1_scan_grid_*` |
| Template-distance control (`fig3_template_distance`) | `03_handoff` | `template_distance.py`, `make_key_figures.py` | `results/pragya/template_distance/*.json`, `analysis.md`; `figures/fig3_*` |
| Table: where to steer (kill test) | `04_where_to_steer` | `killtest.py`, `analyze_killtest.py` | `results/pragya/killtest/results.json`, `summary.md` |
| Table: where to steer (confirmatory) and `confirm_kl_diff` | `04_where_to_steer` | `killtest.py`, `confirm_gen.sh`, `analyze_confirm.py` | `results/pragya/confirm_kl/results.json`, `summary.md`, `kl_diff.png` |
| Fig. SAE steering (site x feature type, `n3_success_curves`) | none (PNG saved) | `n3_g1.py`, `n3_g1_analyze.py` | `results/pragya/n3_g1/analysis/` |
| Appendix: supporting gates (answer-token circle, heads) | none | `n1_g1*.py`, `n2_g*.py` | `results/pragya/n1_g1/`, `n2_g1/`, `n2_g2/` |
| Appendix: Engels reconciliation | none | `engels_*.py` | `results/pragya/engels/analysis/` |

The report's two composite figures (`fig_manifold`, `fig_handoff`) were drawn from the same result files; the notebooks redraw their panels. `figures/` holds the stand-alone key figures.

## Compute notes

- One NVIDIA A100-80GB per job on the IIT Delhi PRAGYA cluster, PBS scheduler. `scripts/pbs_template.pbs` is a generic job; `scripts/confirm_gen.sh`, `confirm_sub.sh` and `confirm_test.pbs` generate and queue the confirmatory jobs. Replace `<PBS_PROJECT>` with your PBS project name and set `P4_HOME`; jobs run offline (`HF_HUB_OFFLINE=1`).
- Typical cost: a kill-test concept (all layers, TF32) fits in a 16-18 minute job on the 2B model; Phase-2 runs write one resumable file per layer/method/seed (`--max-minutes` stops cleanly).
- Notebooks, `analyze_*.py`, `engels_analyze.py`, `n*_analyze.py`, `n5_g1.py` and `make_key_figures.py` run on a laptop CPU in seconds to minutes.
- Notebook status: all four executed end to end on CPU with saved outputs (see `REPO_CHECK.md`).

## Third-party code and models

See `THIRD_PARTY.md`: goodfire-ai/sae-manifold (MIT; day-prompt template, feature-selection idea), Gemma Scope (CC-BY-4.0), Gemma-2 (Gemma terms), Llama-3.1 (Llama licence), Engels et al. 2024 (setups re-implemented), WikiText-103.
