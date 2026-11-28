"""SAE evaluation on a concept manifold: which features fire, and subspace capture as a function of k.

The two greedy selections follow goodfire-ai/sae-manifold, subspace_capture.py (MIT, see THIRD_PARTY.md):
find_support_greedy_codes ("statistical": uses the SAE codes) and find_support_greedy ("geometric": uses
only the decoder directions). Here they take an explicit target, so the same code scores either the full
centered activations or only their component in the 2D circle plane ("restricted R^2").
"""
import numpy as np
import torch

from .manifold import pca_evr


def day_selectivity(Z, labels, n_classes=7):
    """Per-feature day tuning of SAE codes Z [n, m] (numpy), for the features that fire at least once.

    Returns dict(cand, day_mean [n_cand, n_classes], day_rate, between, eta2, width, selective, peak), where a
    feature is day-selective when the day explains at least half of its activation variance (eta^2 >= 0.5) and
    it fires on >= 50% of the prompts of at least one day but not of all days; width = number of such days.
    """
    active = Z > 0
    cand = np.where(active.any(0))[0]
    zc = Z[:, cand]
    day_mean = np.stack([zc[labels == c].mean(0) for c in range(n_classes)], 1)  # [n_cand, n_classes]
    day_rate = np.stack([active[labels == c][:, cand].mean(0) for c in range(n_classes)], 1)
    counts = np.bincount(labels, minlength=n_classes)
    between = (counts * (day_mean - zc.mean(0)[:, None]) ** 2).sum(1)
    eta2 = between / np.maximum(((zc - zc.mean(0)) ** 2).sum(0), 1e-12)
    width = (day_rate >= 0.5).sum(1)
    selective = (eta2 >= 0.5) & (width >= 1) & (width < n_classes)
    return dict(cand=cand, day_mean=day_mean, day_rate=day_rate, between=between, eta2=eta2, width=width,
                selective=selective, peak=day_mean.argmax(1))


def firing_stats(Z, labels, n_classes=7, top=20):
    """Z [n, m] SAE codes on the day tokens (numpy). Returns (summary dict, list of the top day-tuned features).

    Day-selective features and their width are defined in day_selectivity.
    """
    active = Z > 0
    freq = active.mean(0)
    ds = day_selectivity(Z, labels, n_classes)
    cand, day_mean, day_rate, between, eta2, width, selective, peak = (
        ds[k] for k in ("cand", "day_mean", "day_rate", "between", "eta2", "width", "selective", "peak"))
    summary = dict(
        mean_l0=float(active.sum(1).mean()),
        n_features_fire_on_any_prompt=int(len(cand)),
        n_features_fire_on_10pct_of_prompts=int((freq >= 0.1).sum()),
        n_features_fire_on_50pct_of_prompts=int((freq >= 0.5).sum()),
        n_features_fire_on_every_prompt=int((freq == 1).sum()),
        n_day_selective_features=int(selective.sum()),
        day_selective_by_width={str(w): int((selective & (width == w)).sum()) for w in range(1, n_classes)},
        day_selective_by_peak_day=[int((selective & (peak == c)).sum()) for c in range(n_classes)],
    )
    top_feats = [dict(feature=int(cand[i]), eta2=round(float(eta2[i]), 3), width=int(width[i]),
                      peak_day=int(peak[i]), day_mean=[round(float(v), 2) for v in day_mean[i]],
                      day_fire_rate=[round(float(v), 2) for v in day_rate[i]])
                 for i in np.argsort(-between)[:top]]
    return summary, top_feats


@torch.no_grad()
def greedy_statistical(T, Zc, D, max_k):
    """T [n, p] centered target, Zc [n, m] centered codes, D [m, p] decoder rows in the target's space.

    Adds, one at a time, the feature whose contribution Zc[:, i] D[i] most reduces the residual.
    Returns (selected column indices, R^2 after each step).
    """
    total = (T ** 2).sum()
    contrib = (Zc ** 2).sum(0) * (D ** 2).sum(1)
    resid, alive, sel, curve = T.clone(), torch.ones(D.shape[0], dtype=torch.bool, device=D.device), [], []
    for _ in range(min(max_k, D.shape[0])):
        scores = 2 * ((resid @ D.T) * Zc).sum(0) - contrib
        scores[~alive] = -torch.inf
        best = int(scores.argmax())
        if scores[best] <= 0:
            break
        sel.append(best)
        alive[best] = False
        resid = T - Zc[:, sel] @ D[sel]
        curve.append(float(1 - (resid ** 2).sum() / total))
    return sel, curve


def _span_r2(T, D_sel, total):
    Q = torch.linalg.qr(D_sel.T).Q
    resid = T - (T @ Q) @ Q.T
    return resid, float(1 - (resid ** 2).sum() / total)


@torch.no_grad()
def greedy_geometric(T, D, max_k):
    """Greedy subspace pursuit over decoder directions D [m, d] for a centered target T [n, d].

    Adds the direction that captures most of the residual, then projects T on the span of all selected
    directions. Returns (selected row indices, R^2 after each step).
    """
    total = (T ** 2).sum()
    norms = (D ** 2).sum(1).clamp_min(1e-10)
    resid, alive, sel, curve = T.clone(), torch.ones(D.shape[0], dtype=torch.bool, device=D.device), [], []
    for _ in range(min(max_k, D.shape[0])):
        scores = ((resid @ D.T) ** 2).sum(0) / norms
        scores[~alive] = -torch.inf
        best = int(scores.argmax())
        if scores[best] <= 1e-9 * total:
            break
        sel.append(best)
        alive[best] = False
        resid, r2 = _span_r2(T, D[sel], total)
        curve.append(r2)
    return sel, curve


@torch.no_grad()
def random_baseline(T, D, ks, Zc=None, n_draws=20, seed=0):
    """Mean R^2 of k randomly chosen features: with their codes if Zc is given, else the span of their rows."""
    g = torch.Generator().manual_seed(seed)
    total = (T ** 2).sum()
    out = {}
    for k in ks:
        if k > D.shape[0]:
            continue
        vals = []
        for _ in range(n_draws):
            idx = torch.randperm(D.shape[0], generator=g)[:k].to(D.device)
            if Zc is None:
                vals.append(_span_r2(T, D[idx], total)[1])
            else:
                vals.append(float(1 - ((T - Zc[:, idx] @ D[idx]) ** 2).sum() / total))
        out[k] = float(np.mean(vals))
    return out


def _first_k(curve, thr):
    return next((i + 1 for i, v in enumerate(curve) if v >= thr), None)


@torch.no_grad()
def capture_curves(X, Z, W_dec, basis, max_k=64, ks_random=(1, 2, 4, 7, 16, 32, 64)):
    """R^2 of the manifold as a function of the number of SAE features k.

    X [n, d] activations, Z [n, m] codes, W_dec [m, d], basis [2, d] orthonormal basis of the circle plane
    (all torch tensors on one device). Two targets: 'circle_plane' (the component of the centered activations
    in the plane) and 'full' (all centered activations). Statistical curves choose among the features that
    fire on at least one prompt; geometric curves choose among all decoder directions.
    """
    Xc = X - X.mean(0)
    cand = torch.where((Z > 0).any(0))[0]
    Zc = Z[:, cand] - Z[:, cand].mean(0)
    D = W_dec[cand]
    X2 = Xc @ basis.T
    targets = dict(circle_plane=(X2, D @ basis.T, X2 @ basis), full=(Xc, D, Xc))
    out = {}
    for name, (T, Dt, T_geo) in targets.items():
        sel, curve = greedy_statistical(T, Zc, Dt, max_k)
        gsel, gcurve = greedy_geometric(T_geo, W_dec, max_k)
        out[name] = dict(
            statistical=dict(features=[int(cand[i]) for i in sel], r2=curve),
            geometric=dict(features=gsel, r2=gcurve),
            random_statistical_r2=random_baseline(T, Dt, ks_random, Zc),
            random_geometric_r2=random_baseline(T_geo, W_dec, ks_random, n_draws=5),
            r2_all_active_features=float(1 - ((T - Zc @ Dt) ** 2).sum() / (T ** 2).sum()),
            k_to_reach={m: {str(t): _first_k(c, t) for t in (0.5, 0.8, 0.9, 0.95)}
                        for m, c in (("statistical", curve), ("geometric", gcurve))},
        )
    out["full"]["pca_r2"] = np.cumsum(pca_evr(Xc.double().cpu().numpy()))[:max_k].tolist()
    out["n_candidate_features"] = int(len(cand))
    return out
