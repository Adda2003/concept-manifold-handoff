"""Phase 2 measures: readout success and collateral KL, off-manifold distance, Mahalanobis distance, and the
matched-success / correlation helpers used by scripts/analyze_phase2.py."""
import numpy as np
import torch


# ----------------------------------------------------------------------------------------------- readout
def kl(lp_p, lp_q):
    """KL(p || q) per row from log-probabilities [B, V]."""
    return (lp_p.exp() * (lp_p - lp_q)).sum(-1).clamp_min(0)


def drop_renorm(lp, keep):
    """Log-probabilities restricted to the vocabulary entries in `keep` (bool [V]) and renormalised."""
    lp = lp[:, keep]
    return lp - torch.logsumexp(lp, -1, keepdim=True)


def readout_stats(lp_s, lp_clean, lp_cf, day_ids, tgt, nonday):
    """lp_* [B, V] full-vocabulary log-probs at the readout position (steered, clean source prompt, counterfactual
    prompt with the target day written). day_ids [7]; tgt [B]; nonday bool [V] (False on the 7 day tokens)."""
    tgt = torch.as_tensor(tgt, device=lp_s.device)
    rows = torch.arange(lp_s.shape[0], device=lp_s.device)
    day_lp = lp_s[:, day_ids]
    pred = day_lp.argmax(1)
    return dict(
        success=(pred == tgt).float(), pred=pred.float(),
        p_target=torch.softmax(day_lp, 1)[rows, tgt],
        kl_cf=kl(lp_cf, lp_s),
        kl_cf_nonday=kl(drop_renorm(lp_cf, nonday), drop_renorm(lp_s, nonday)),
        kl_clean=kl(lp_clean, lp_s))


# ----------------------------------------------------------------------------------------------- distances
def ledoit_wolf(Z):
    """Ledoit-Wolf shrinkage covariance of the rows of Z [n, p] (shrinkage toward a scaled identity)."""
    n, p = Z.shape
    X = Z - Z.mean(0)
    S = X.T @ X / n
    mu = np.trace(S) / p
    d2 = ((S - mu * np.eye(p)) ** 2).sum()
    sq = (X ** 2).sum(1)
    b2 = ((sq ** 2).sum() - 2 * np.einsum("ij,jk,ik->", X, S, X) + n * (S ** 2).sum()) / n ** 2
    shrink = 0.0 if d2 <= 0 else min(b2, d2) / d2
    return shrink * mu * np.eye(p) + (1 - shrink) * S, float(shrink)


class Distances:
    """Off-manifold distance (to the nearest point of the closed centroid path, in units of the median within-day
    radius) and Mahalanobis distance to the target day's train cloud in the top-k PCA space of the train set."""

    def __init__(self, geom, X, y, k=50, device="cpu", n_grid=4096):
        X = np.asarray(X, dtype=np.float64)
        self.device = device
        self.c0 = torch.as_tensor(geom.center, dtype=torch.float64, device=device)  # centred, float64: no cancellation
        G = np.vstack([geom.path_grid(n_grid), geom.path(geom.knots)]) - geom.center  # grid + the 7 means
        self.G = torch.as_tensor(G, dtype=torch.float64, device=device)
        self.G2 = (self.G ** 2).sum(1)
        self.r_med = geom.r_med
        self.mean = X.mean(0)
        k = min(k, X.shape[0] - 1, X.shape[1])
        V = np.linalg.svd(X - self.mean, full_matrices=False)[2][:k]
        Zp = (X - self.mean) @ V.T
        self.V = torch.as_tensor(V, dtype=torch.float32, device=device)
        self.mean_t = torch.as_tensor(self.mean, dtype=torch.float32, device=device)
        mus, icovs, self.shrink = [], [], []
        for c in range(geom.n):
            cov, s = ledoit_wolf(Zp[y == c])
            mus.append(Zp[y == c].mean(0))
            icovs.append(np.linalg.inv(cov))
            self.shrink.append(s)
        self.day_mu = torch.as_tensor(np.stack(mus), dtype=torch.float32, device=device)
        self.day_icov = torch.as_tensor(np.stack(icovs), dtype=torch.float32, device=device)
        self.k = k

    @torch.no_grad()
    def __call__(self, Hs, tgt):
        """Hs [N, d] steered activations; tgt [N] target days. Returns (offdist [N], maha [N]) as numpy."""
        Hc = Hs.to(self.device, torch.float64) - self.c0
        d2 = (Hc ** 2).sum(1, keepdim=True) - 2 * Hc @ self.G.T + self.G2
        off = (d2.min(1).values.clamp_min(0).sqrt() / self.r_med).float()
        Hs = Hs.to(self.device, torch.float32)
        tgt = torch.as_tensor(tgt, device=self.device)
        z = (Hs - self.mean_t) @ self.V.T - self.day_mu[tgt]
        maha = torch.einsum("ni,nij,nj->n", z, self.day_icov[tgt], z).clamp_min(0).sqrt()
        return off.cpu().numpy(), maha.cpu().numpy()


class GlobalMaha:
    """Mahalanobis distance to the POOLED clean distribution at the layer (all 7 days of the train prompts plus the
    clean day-token activations of the damage passages), Ledoit-Wolf shrinkage covariance in the top-k PCA space of
    that pool. Unlike Distances' maha (distance to the target day's own cloud), it does not reward landing on the
    target day; it measures how unusual the steered state is for the layer as a whole."""

    def __init__(self, X, k=50, device="cpu"):
        X = np.asarray(X, dtype=np.float64)
        self.device = device
        mean = X.mean(0)
        k = min(k, X.shape[0] - 1, X.shape[1])
        V = np.linalg.svd(X - mean, full_matrices=False)[2][:k]
        cov, self.shrink = ledoit_wolf((X - mean) @ V.T)
        self.V = torch.as_tensor(V, dtype=torch.float32, device=device)
        self.mean = torch.as_tensor(mean, dtype=torch.float32, device=device)
        self.icov = torch.as_tensor(np.linalg.inv(cov), dtype=torch.float32, device=device)
        self.k, self.n = k, X.shape[0]

    @torch.no_grad()
    def __call__(self, Hs):
        """Hs [N, d] -> distances [N] (numpy)."""
        z = (Hs.to(self.device, torch.float32) - self.mean) @ self.V.T
        return torch.einsum("ni,ij,nj->n", z, self.icov, z).clamp_min(0).sqrt().cpu().numpy()


# ----------------------------------------------------------------------------------------------- analysis
def interp_at_level(succ, values, level):
    """Linear interpolation of `values` at the first alpha where the success curve reaches `level`.

    succ, values [..., A]: curves over the alpha grid (alpha[0] = 0). Returns [...] (NaN where never reached).
    """
    succ, values = np.asarray(succ, float), np.asarray(values, float)
    S, V = succ.reshape(-1, succ.shape[-1]), values.reshape(-1, succ.shape[-1])
    out = np.full(len(S), np.nan)
    for r in range(len(S)):
        hit = np.nonzero(S[r] >= level)[0]
        if not len(hit):
            continue
        j = hit[0]
        if j == 0:
            out[r] = V[r, 0]
            continue
        t = (level - S[r, j - 1]) / (S[r, j] - S[r, j - 1])
        out[r] = V[r, j - 1] + t * (V[r, j] - V[r, j - 1])
    return out.reshape(succ.shape[:-1])


def rankdata(x):
    """Ranks starting at 1, ties get their average rank."""
    _, inv, cnt = np.unique(np.asarray(x, float), return_inverse=True, return_counts=True)
    return (np.cumsum(cnt) - (cnt - 1) / 2)[inv]


def spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return np.nan
    rx, ry = rankdata(x[ok]), rankdata(y[ok])
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def bootstrap_weights(n, n_boot, rng):
    """[n_boot, n] resampling counts (prompts drawn with replacement), normalised to mean weights."""
    return rng.multinomial(n, np.full(n, 1 / n), size=n_boot) / n
