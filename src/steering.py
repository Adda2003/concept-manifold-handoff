"""Phase 2: steering the "current day" at the day-name token (see (internal design notes, not in this repo).

Every method maps (activations H [N, d], source days, target days, strength alpha) to a delta [N, d] that is added to
the residual stream after one block, at the day-name token only. alpha = 0 gives a zero delta for every method.
"""
import numpy as np
import torch

from . import manifold
from .data import TIME_TEMPLATES, TIMES

N_DAYS = 7
TWO_PI = 2 * np.pi
BASE_METHODS = ("circle", "path", "meandiff", "sae", "random")  # phase 2 (the run_phase2 default)
# phase 2b circle variants (internal design notes, not in this repo): rotation in the top-2 plane as "circle", plus the off-plane part of
# the centroid span: moved linearly to the target's offset in the top-k centroid PCs (circle4, circle6), or along the
# closed spline of the centroids' off-plane coordinates (circlecurve)
CIRCLE_VARIANTS = ("circle4", "circle6", "circlecurve", "circlespan")
# circlespan (2026-11-14, for months): circle6 with ALL centroid PCs (n_classes - 1); for 7 days it equals circle6
METHODS = BASE_METHODS + CIRCLE_VARIANTS


# ----------------------------------------------------------------------------------------------- hooks
def get_blocks(model):
    """The list of transformer blocks: Gemma-2 / Llama (model.model.layers), GPT-2 (transformer.h), GPT-NeoX."""
    for path in ("model.layers", "transformer.h", "gpt_neox.layers", "model.decoder.layers"):
        obj = model
        try:
            for name in path.split("."):
                obj = getattr(obj, name)
        except AttributeError:
            continue
        return obj
    raise AttributeError(f"cannot find the transformer blocks of {type(model).__name__}")


class ResidualHook:
    """Forward hook on block L: the residual stream after block L (= output of the block) at one position per row.

    Set `pos` [B] (long) before each forward; optionally `delta` [B, d] to add there and `capture=True` to record
    the value before the delta in `captured` [B, d]. Works whether the block returns a tensor or a tuple.
    """

    def __init__(self, model, layer):
        self.block = get_blocks(model)[layer]
        self.pos, self.delta, self.capture, self.captured = None, None, False, None
        self.handle = None

    def __enter__(self):
        self.handle = self.block.register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc):
        self.handle.remove()

    def set(self, pos, delta=None, capture=False):
        self.pos, self.delta, self.capture = pos, delta, capture

    def _hook(self, module, inputs, out):
        h = out[0] if isinstance(out, tuple) else out
        rows = torch.arange(h.shape[0], device=h.device)
        pos = self.pos.to(h.device)
        if self.capture:
            self.captured = h[rows, pos].detach().float().clone()
        if self.delta is None:
            return None
        h = h.clone()
        h[rows, pos] += self.delta.to(device=h.device, dtype=h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


# ----------------------------------------------------------------------------------------------- data split
def template_ids(labels, n_time_templates=len(TIME_TEMPLATES), n_times=len(TIMES)):
    """Template index of every ext420 (or months720) prompt: 0..5 = the time templates, 6..17 = the plain templates."""
    nt, ntt = n_times, n_time_templates
    return np.array([l["context_idx"] // nt if l["context_idx"] < ntt * nt
                     else ntt + l["context_idx"] - ntt * nt for l in labels])


def split_by_template(tmpl, seed, n_time_templates=len(TIME_TEMPLATES)):
    """Train mask: half of the time templates and half of the plain templates, chosen by seed; test = the rest."""
    rng = np.random.default_rng(seed)
    n_time = n_time_templates
    n_plain = int(tmpl.max()) + 1 - n_time
    tr = set(rng.choice(n_time, n_time // 2, replace=False).tolist())
    tr |= set((n_time + rng.choice(n_plain, n_plain // 2, replace=False)).tolist())
    return np.isin(tmpl, sorted(tr))


# ----------------------------------------------------------------------------------------------- geometry
def wrap(a):
    """Angle(s) to (-pi, pi]."""
    return np.pi - np.mod(np.pi - a, TWO_PI)


def periodic_cubic_spline(knots, Y):
    """Closed (periodic) cubic spline through Y [n, d] at increasing knots [n] with period 2 pi.

    Returns a function u [m] -> [m, d] (numpy float64)."""
    t = np.append(knots, knots[0] + TWO_PI)
    Yc = np.vstack([Y, Y[:1]])
    n = len(knots)
    h = np.diff(t)
    A = np.zeros((n, n))
    rhs = np.zeros((n, Y.shape[1]))
    for i in range(n):
        hp, hi = h[i - 1], h[i]
        A[i, (i - 1) % n] += hp
        A[i, i] += 2 * (hp + hi)
        A[i, (i + 1) % n] += hi
        rhs[i] = 6 * ((Yc[i + 1] - Yc[i]) / hi - (Yc[i] - Yc[i - 1 if i > 0 else n - 1]) / hp)
    M = np.linalg.solve(A, rhs)
    M = np.vstack([M, M[:1]])

    def f(u):
        u = knots[0] + np.mod(np.asarray(u, dtype=np.float64) - knots[0], TWO_PI)
        i = np.clip(np.searchsorted(t, u, side="right") - 1, 0, n - 1)
        a, b, hi = t[i + 1] - u, u - t[i], h[i]
        return ((M[i] * (a ** 3)[:, None] + M[i + 1] * (b ** 3)[:, None]) / (6 * hi[:, None])
                + (Yc[i] / hi[:, None] - M[i] * hi[:, None] / 6) * a[:, None]
                + (Yc[i + 1] / hi[:, None] - M[i + 1] * hi[:, None] / 6) * b[:, None])
    return f


class DayGeometry:
    """Everything fitted on the train activations X [n, d] with day labels y: day means, the circle plane of the
    7 means, the day angles in that plane, the closed centroid path, and the median within-day radius.

    "Forward" angle u = orient * (plane angle), so that u increases from Monday to Tuesday and so on."""

    def __init__(self, X, y, n_classes=None):
        X = np.asarray(X, dtype=np.float64)
        self.n = int(n_classes or int(np.max(y)) + 1)  # 7 days, 12 months, ...
        N = self.n
        self.mu = manifold.centroids(X, y, N)
        self.center, self.basis, _ = manifold.fit_plane(X, y, N)
        C2 = (self.mu - self.center) @ self.basis.T
        self.theta = np.arctan2(C2[:, 1], C2[:, 0])
        self.R = np.linalg.norm(C2, axis=1)
        self.orient = 1.0 if wrap(np.roll(self.theta, -1) - self.theta).sum() >= 0 else -1.0
        u = self.orient * self.theta
        steps = np.mod(np.roll(u, -1) - u, TWO_PI)  # forward step d -> d+1
        # knots at the actual forward angles if the 7 means go round the loop once in day order, else uniform
        self.uniform_knots = bool(abs(steps.sum() - TWO_PI) > 1e-6 or (steps <= 1e-6).any())
        self.knots = (u[0] + TWO_PI * np.arange(N) / N) if self.uniform_knots \
            else u[0] + np.concatenate([[0], np.cumsum(steps[:-1])])
        self.path = periodic_cubic_spline(self.knots, self.mu)
        self.r_med = float(np.median(np.linalg.norm(X - self.mu[y], axis=1)))
        # all centroid PCs (rows 0, 1 = the circle plane, same SVD as manifold.fit_plane) and the closed spline of
        # the off-plane centroid coordinates (PCs 3..6) over the same knots, for the circle variants
        _, sv, Vt = np.linalg.svd(self.mu - self.center, full_matrices=False)
        rank = int((sv > 1e-9 * sv[0]).sum())
        self.cbasis = Vt[:rank]
        self.cevr = (sv ** 2 / (sv ** 2).sum())[:rank]
        self.rest_path = periodic_cubic_spline(self.knots, (self.mu - self.center) @ self.cbasis[2:].T)

    def forward_angle(self, src, tgt):
        """Angle to travel forward (Monday -> Tuesday direction) from the source to the target knot, in [0, 2 pi)."""
        return np.mod(self.knots[tgt] - self.knots[src], TWO_PI)

    def path_grid(self, n=720):
        return self.path(self.knots[0] + TWO_PI * np.arange(n) / n)

    def info(self):
        return dict(theta_deg=np.round(self.theta * 180 / np.pi, 1).tolist(), orient=self.orient,
                    radius=np.round(self.R, 3).tolist(), uniform_knots=self.uniform_knots, r_med=self.r_med,
                    centroid_evr=np.round(self.cevr, 4).tolist(),
                    mean_diff_norm_adjacent=float(np.linalg.norm(np.roll(self.mu, -1, 0) - self.mu, axis=1).mean()))


# ----------------------------------------------------------------------------------------------- methods
class Steerer:
    """delta(H, src, tgt, alpha, key) for one method. H is a torch tensor [N, d]; src, tgt int arrays [N].

    circle:   rotate the in-plane part of h by alpha * (forward angle source -> target); the in-plane radius is
              scaled by (R_target / R_source) ** alpha so that a source mean lands exactly on the target mean's
              plane coordinates at alpha = 1; the out-of-plane part is kept.
    path:     move along the closed centroid path from h's own plane angle by alpha * (forward angle);
              delta = path(u_h + alpha * du) - path(u_h).
    meandiff: alpha * (mu_target - mu_source).
    sae:      SAE codes of h; source-only selective features scaled by (1 - alpha), target-only selective features
              moved toward their train mean on target prompts by fraction alpha; delta = (change in codes) @ W_dec.
    circle4 / circle6: circle in the plane, plus the off-plane part of the top-k centroid PCs (k = 4 / 6; 6 = the
              whole centroid span for 7 days) moved by alpha * (target mean - source mean) there; the rest of h is
              kept. From a source mean at alpha = 1, circle6 lands exactly on the target mean (7 classes only).
    circlespan: the same with all centroid PCs (n_classes - 1): lands on the target mean for any number of
              classes (= circle6 for days).
    circlecurve: circle in the plane, plus the off-plane centroid-span coordinates (PCs 3..6) moved along their
              closed spline over the knots: rest(u_h + alpha * du) - rest(u_h), u_h = h's forward plane angle.
    random:   a random unit direction per row (fixed by seed and key, the same at every alpha) with the norm of
              the meandiff delta.
    """

    def __init__(self, method, geom, device="cpu", sae=None, sae_train_X=None, train_y=None, seed=0):
        assert method in METHODS, method
        self.method, self.g, self.device, self.seed = method, geom, device, seed
        f32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)  # noqa: E731
        self.mu, self.center, self.basis = f32(geom.mu), f32(geom.center), f32(geom.basis)
        if method in ("circle4", "circle6"):
            self.offbasis = f32(geom.cbasis[2:int(method[-1])])  # PCs 3..k of the centroids
        if method in ("circlecurve", "circlespan"):
            self.offbasis = f32(geom.cbasis[2:])
        self.info = {}
        if method == "sae":
            self._init_sae(sae, sae_train_X, train_y)

    def _init_sae(self, sae, X, y):
        from .sae_eval import day_selectivity
        self.sae = sae
        Z = sae.encode(torch.as_tensor(X, dtype=torch.float32, device=self.device)).cpu().numpy()
        N = self.g.n
        ds = day_selectivity(Z, y, N)
        m = Z.shape[1]
        sel = np.zeros((N, m), dtype=bool)
        fallback = []
        for c in range(N):
            f = ds["cand"][ds["selective"] & (ds["day_rate"][:, c] >= 0.5)]
            if len(f) == 0:  # no selective feature for this day (e.g. a random SAE): take the 3 most day-tuned ones
                score = np.where(ds["peak"] == c, ds["eta2"], -1)
                f = ds["cand"][np.argsort(-score)[:3]]
                fallback.append(c)
            sel[c, f] = True
        self.target_mean = torch.as_tensor(np.stack([Z[y == c].mean(0) for c in range(N)]),
                                           dtype=torch.float32, device=self.device)
        self.sel = torch.as_tensor(sel, device=self.device)
        self.info = dict(n_selective_per_day=sel.sum(1).tolist(), fallback_days=fallback,
                         n_selective_total=int(ds["selective"].sum()))

    def __call__(self, H, src, tgt, alpha, key=0):
        H = H.to(self.device, torch.float32)
        src_t, tgt_t = torch.as_tensor(src, device=self.device), torch.as_tensor(tgt, device=self.device)
        if alpha == 0:
            return torch.zeros_like(H)
        if self.method == "meandiff":
            return alpha * (self.mu[tgt_t] - self.mu[src_t])
        if self.method == "random":
            g = torch.Generator().manual_seed(int(self.seed) * 7919 + int(key))
            U = torch.nn.functional.normalize(torch.randn(H.shape, generator=g), dim=1).to(self.device)
            return U * (alpha * (self.mu[tgt_t] - self.mu[src_t])).norm(dim=1, keepdim=True)
        if self.method == "sae":
            z = self.sae.encode(H)
            rem = (self.sel[src_t] & ~self.sel[tgt_t]).float()
            rai = (self.sel[tgt_t] & ~self.sel[src_t]).float()
            dz = alpha * (-rem * z + rai * (self.target_mean[tgt_t] - z))
            return dz @ self.sae.W_dec
        du = torch.as_tensor(self.g.forward_angle(np.asarray(src), np.asarray(tgt)), dtype=torch.float32,
                             device=self.device)
        P = (H - self.center) @ self.basis.T  # in-plane coordinates [N, 2]
        phi = torch.atan2(P[:, 1], P[:, 0])
        if self.method.startswith("circle"):
            R = torch.as_tensor(self.g.R, dtype=torch.float32, device=self.device)
            r = P.norm(dim=1) * (R[tgt_t] / R[src_t]) ** alpha
            ang = phi + self.g.orient * alpha * du
            Pn = torch.stack([r * torch.cos(ang), r * torch.sin(ang)], 1)
            D = (Pn - P) @ self.basis
            if self.method == "circle" or self.offbasis.shape[0] == 0:
                return D
            if self.method == "circlecurve":
                u = (self.g.orient * phi).double().cpu().numpy()
                dun = du.double().cpu().numpy()
                off = self.g.rest_path(u + alpha * dun) - self.g.rest_path(u)
                return D + torch.as_tensor(off, dtype=torch.float32, device=self.device) @ self.offbasis
            off = alpha * (self.mu[tgt_t] - self.mu[src_t]) @ self.offbasis.T
            return D + off @ self.offbasis
        # path
        u = (self.g.orient * phi).double().cpu().numpy()
        dun = du.double().cpu().numpy()
        D = self.g.path(u + alpha * dun) - self.g.path(u)
        return torch.as_tensor(D, dtype=torch.float32, device=self.device)


# Candidate strengths searched by the calibration (alpha* = first one reaching the success threshold).
CAL_GRID = dict(circle=[0.125, 0.25, 0.5, 0.75, 1, 1.5, 2, 3], path=[0.125, 0.25, 0.5, 0.75, 1, 1.5, 2, 3],
                meandiff=[0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8], sae=[0.25, 0.5, 1, 2, 4, 8, 16, 32])
CAL_GRID["random"] = CAL_GRID["meandiff"]
for _m in CIRCLE_VARIANTS:
    CAL_GRID[_m] = CAL_GRID["circle"]  # random is calibrated with meandiff, so its norms match meandiff's
