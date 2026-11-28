"""Phase 1: the days-of-the-week circle in the residual stream, and a first look at a Gemma Scope SAE.

    # Kaggle GPU (gemma-2-2b attached as a Kaggle model):
    python scripts/run_phase1.py --model kaggle:gemma-2-2b --sae-layers 12,20 --out results/phase1/<run>
    # CPU, re-using activations cached by an earlier run (no language model needed):
    python scripts/run_phase1.py --acts results/phase1/<run>/acts.npz --sae-layers 9 --out results/phase1/<run2>
    # CPU smoke test of the whole pipeline on a small ungated model with an untrained random SAE:
    python scripts/run_phase1.py --model distilgpt2 --random-sae --sae-layers 3 --out results/phase1/<run>
    # --sae-repo can also be a local folder laid out like the Hugging Face repo (layer_L/width_W/average_l0_N/)

Writes metrics.json, acts.npz and PNG plots into --out. Token position: the last token of each prompt, which
is the day name. Layer naming: "block L" = residual stream after transformer block L (hidden_states[L + 1]),
the site the Gemma Scope "layer_L" residual SAEs were trained on.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data, manifold, plots, sae_eval  # noqa: E402
from src import sae as sae_mod  # noqa: E402


def recon_error(sae, X):
    Xh = sae.decode(sae.encode(X))
    err = ((X - Xh) ** 2).sum()
    return dict(rel_sq_err=float(err / (X ** 2).sum()), fvu_within_dataset=float(err / ((X - X.mean(0)) ** 2).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="kaggle:gemma-2-2b", help="HF id, local folder, or kaggle:<folder name>")
    ap.add_argument("--acts", help="acts.npz from an earlier run; skips the language model")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default="", choices=[""] + list(data.DATASETS),
                    help="prompt set (default: the concept's full set, ext420 for days)")
    ap.add_argument("--concept", default="days", choices=list(data.CONCEPTS))
    ap.add_argument("--sae-layers", default="12", help="comma-separated blocks; the first is the primary one")
    ap.add_argument("--sae-width", default="16k")
    ap.add_argument("--target-l0", type=int, default=100, help="use the released SAE with average L0 closest to this")
    ap.add_argument("--sae-repo", default=sae_mod.GEMMA_SCOPE_REPO, help="HF repo id, or a local folder with the same layout")
    ap.add_argument("--random-sae", action="store_true", help="untrained random SAE (smoke test only)")
    ap.add_argument("--max-k", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--dtype", default="float32")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    con = data.CONCEPTS[a.concept]
    names, NC = con["names"], len(con["names"])
    a.dataset = a.dataset or con["dataset"]
    prompts, labels = data.DATASETS[a.dataset]()
    day = np.array([l["day_idx"] for l in labels])
    ctx = np.array([l["context_idx"] for l in labels])
    info = dict(args=vars(a), n_prompts=len(prompts), device=device, torch=torch.__version__,
                token_position="last token of the prompt (the day name)", example_prompts=prompts[:3])

    # 1. activations at the last token, every layer
    if a.acts:
        cached = np.load(a.acts)
        assert list(cached["prompts"]) == prompts, "cached activations were made from a different prompt set"
        acts = cached["acts"].astype(np.float32)
        info.update(model=str(cached["model"]), acts_from=a.acts)
    else:
        import transformers
        from src.activations import last_token_hidden_states, load_model
        model, tok, path = load_model(a.model, a.dtype, device)
        acts_t, last_ids = last_token_hidden_states(model, tok, prompts, a.batch_size)
        acts = acts_t.numpy()
        last_tok = [tok.decode([i]).strip() for i in last_ids.tolist()]
        info.update(
            model=a.model, model_path=path, transformers=transformers.__version__,
            n_tokens_per_day_name={d: len(tok(" " + d, add_special_tokens=False)["input_ids"]) for d in names},
            last_token_is_whole_day_name=all(t == l["day"] for t, l in zip(last_tok, labels)),
            n_nonfinite_activations=int((~np.isfinite(acts)).sum()))
        del model
        torch.cuda.empty_cache()
        np.savez(os.path.join(a.out, "acts.npz"), acts=acts, day_idx=day, context_idx=ctx,
                 prompts=np.array(prompts), model=a.model)
    n_blocks = acts.shape[1] - 1
    print(f"activations {acts.shape} from {info['model']} in {time.time() - t0:.0f}s", flush=True)

    # 2. circle metrics at every layer
    rows, proj = [], {}
    for h in range(acts.shape[1]):
        m, plane, P, C2 = manifold.circle_metrics(acts[:, h], day, ctx, NC)
        rows.append(dict(block=h - 1, **m))
        proj[h - 1] = (plane, P, C2)
    print("block circleFit p_order top2EVR adj/7 heldAcc heldCyclic betweenShare")
    for r in rows:
        print(f"{r['block']:5d} {r['first_harmonic_share']:.3f}     {r['first_harmonic_p_vs_all_orders']:.4f}  "
              f"{r['centroid_evr_top2']:.3f}   {r['n_adjacent_correct']}     {r['heldout_nearest_centroid_acc']:.3f}   "
              f"{int(r['heldout_cyclic_order_correct'])}          {r['between_class_share_of_total_var']:.3f}")

    sae_layers = [int(s) for s in a.sae_layers.split(",") if s.strip() != ""]
    assert all(0 <= L < n_blocks for L in sae_layers), f"--sae-layers must be in 0..{n_blocks - 1}"
    show = sorted(set(np.linspace(0, n_blocks - 1, min(8, n_blocks)).round().astype(int).tolist()) | set(sae_layers))
    panels = []
    for b in show:
        r = rows[b + 1]
        panels.append(dict(P=proj[b][1], C2=proj[b][2],
                           title=f"block {b}: circle fit {r['first_harmonic_share']:.2f}, "
                                 f"order {r['n_adjacent_correct']}/{NC}"))
    tag = f"{info['model']}, {len(prompts)} prompts, last (day) token"
    plots.plot_day_circles(panels, day, os.path.join(a.out, "pca_days_by_layer.png"),
                           f"{a.concept} activations on PC1-PC2 of the {NC} class centroids ({tag})", names=names)
    plots.plot_layer_sweep(rows, os.path.join(a.out, "circularity_by_layer.png"),
                           f"How circular are the {a.concept} at each layer? ({tag})", n_classes=NC)

    # 3. SAE at the chosen layers
    sae_out = {}
    for L in sae_layers:
        X = torch.tensor(acts[:, L + 1], device=device)
        if a.random_sae:
            sae, sinfo = sae_mod.random_sae(X.shape[1], device=device)
        else:
            sae, sinfo = sae_mod.load_sae(L, a.sae_width, a.target_l0, device, a.sae_repo)
        Z = sae.encode(X)
        # the SAE should reconstruct its own site (after block L) better than the neighbouring ones
        sinfo["recon_error_by_site"] = {f"after_block_{b}": recon_error(sae, torch.tensor(acts[:, b + 1], device=device))
                                        for b in (L - 1, L, L + 1) if 0 <= b < n_blocks}
        summary, top_feats = sae_eval.firing_stats(Z.cpu().numpy(), day, NC)
        basis = torch.tensor(proj[L][0][1], dtype=torch.float32, device=device)
        cap = sae_eval.capture_curves(X, Z, sae.W_dec, basis, a.max_k)
        feats = cap["circle_plane"]["statistical"]["features"][:20]
        Zf = Z[:, feats].cpu().numpy()
        tuning = np.stack([Zf[day == c].mean(0) for c in range(NC)], 1)
        name = "random SAE (smoke test)" if a.random_sae else f"{sinfo['repo']} {sinfo['file'].rsplit('/', 1)[0]}"
        plots.plot_capture(cap, os.path.join(a.out, f"sae_block{L}_capture.png"),
                           f"How many SAE features does the day circle need? Block {L}\n{name}")
        if feats:
            plots.plot_tuning(tuning, feats, os.path.join(a.out, f"sae_block{L}_tuning.png"),
                              f"Class tuning of the first {len(feats)} features\nchosen for the circle plane (block {L})",
                              names=names)
        sae_out[str(L)] = dict(sae=sinfo, firing=summary, top_day_tuned_features=top_feats, capture=cap)
        cp = cap["circle_plane"]
        at = lambda c, k: round(c[min(k, len(c)) - 1], 3) if c else None  # noqa: E731
        print(f"SAE block {L}: {name}; site errors {sinfo['recon_error_by_site']}")
        print(f"  firing: {summary}")
        print(f"  circle-plane R2 statistical k=1,2,4,7,16,32,64: "
              f"{[at(cp['statistical']['r2'], k) for k in (1, 2, 4, 7, 16, 32, 64)]}; "
              f"all active: {cp['r2_all_active_features']:.3f}")
        print(f"  circle-plane R2 geometric   k=1,2,4,7,16,32,64: "
              f"{[at(cp['geometric']['r2'], k) for k in (1, 2, 4, 7, 16, 32, 64)]}", flush=True)
        del sae, Z

    info["minutes"] = round((time.time() - t0) / 60, 2)
    with open(os.path.join(a.out, "metrics.json"), "w") as f:
        json.dump(dict(info=info, layers=rows, sae=sae_out), f, indent=1)
    print(f"done in {info['minutes']} min; outputs in {a.out}")


if __name__ == "__main__":
    main()
