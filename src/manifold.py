"""PCA and circle metrics for a cyclic concept (days of the week)."""
from itertools import permutations

import numpy as np


def pca_evr(X):
    """Explained-variance ratio of every principal component of X [n, d]."""
    s = np.linalg.svd(X - X.mean(0), compute_uv=False)
    return s ** 2 / (s ** 2).sum()


def centroids(X, labels, n_classes):
    return np.stack([X[labels == c].mean(0) for c in range(n_classes)])


def fit_plane(X, labels, n_classes):
    """2D plane spanned by the top-2 PCs of the class centroids.

    Returns (center [d], basis [2, d], evr of the centroid PCs).
    """
    C = centroids(X, labels, n_classes)
    center = C.mean(0)
    _, s, Vt = np.linalg.svd(C - center, full_matrices=False)
    return center, Vt[:2], s ** 2 / (s ** 2).sum()


def cyclic_order(angles):
    """Classes sorted by angle, and how many classes are followed by their true successor.

    Returns (order, n_adjacent_correct, is_true_cycle); either direction round the circle counts.
    """
    n = len(angles)
    order = np.argsort(angles)
    succ = {int(order[i]): int(order[(i + 1) % n]) for i in range(n)}
    fwd = sum(succ[c] == (c + 1) % n for c in range(n))
    bwd = sum(succ[c] == (c - 1) % n for c in range(n))
    return order.tolist(), int(max(fwd, bwd)), bool(max(fwd, bwd) == n)


def first_harmonic_share(C):
    """Circle-fit score of the class centroids C [n, d], taken in their true cyclic order.

    Share of the between-class variance carried by the first cyclic harmonic, i.e. R^2 of the best fit
    C_k = c + a cos(2 pi k / n) + b sin(2 pi k / n): an evenly spaced circle (or ellipse) in the right order.
    1 = perfect; the mean over all orderings of the classes is exactly 2 / (n - 1), i.e. 1/3 for 7 days.
    Returns (share, p) where p is the exact fraction of orderings that fit at least as well as the true one
    (smallest possible p = 2 / (n - 1)! = 1/360 for 7 days, because the mirror-image order fits equally well).
    """
    n = len(C)
    Cc = C - C.mean(0)
    G = Cc @ Cc.T
    t = 2 * np.pi * np.arange(n) / n
    M = np.cos(t[:, None] - t[None]) * 2 / n  # projector on the first harmonic

    def share(idx):
        return (M * G[np.ix_(idx, idx)]).sum() / np.trace(G)

    obs = share(np.arange(n))
    if n <= 8:  # exact: all (n - 1)! orderings with class 0 first
        null = np.array([share(np.array((0,) + q)) for q in permutations(range(1, n))])
    else:  # 11! = 4e7 orderings for 12 months: Monte Carlo over 20000 random orderings (fixed seed)
        rng = np.random.default_rng(0)
        null = np.array([share(np.concatenate([[0], 1 + rng.permutation(n - 1)])) for _ in range(20000)])
    return float(obs), float((null >= obs - 1e-12).mean())


def plane_metrics(X, labels, n_classes, plane, ref_centroids2d=None):
    """Circle metrics of X in a given plane (center, basis).

    ref_centroids2d: 2D centroids used for nearest-centroid accuracy (default: X's own, i.e. in-sample).
    """
    center, basis = plane[0], plane[1]
    P = (X - center) @ basis.T
    C2 = centroids(P, labels, n_classes)
    ang = np.arctan2(C2[:, 1], C2[:, 0])
    radius = np.linalg.norm(C2, axis=1)
    order, n_adj, ok = cyclic_order(ang)
    gaps = np.diff(np.sort(ang), append=np.sort(ang)[0] + 2 * np.pi) * 180 / np.pi
    ref = C2 if ref_centroids2d is None else ref_centroids2d
    pred = ((P[:, None, :] - ref[None]) ** 2).sum(-1).argmin(1)
    return dict(
        order_by_angle=order, n_adjacent_correct=n_adj, cyclic_order_correct=ok,
        angle_deg=[round(float(a), 1) for a in ang * 180 / np.pi],
        gap_deg_max_dev_from_uniform=float(np.abs(gaps - 360 / n_classes).max()),
        radius_cv=float(radius.std() / radius.mean()),
        nearest_centroid_acc=float((pred == labels).mean()),
    ), P, C2


def circle_metrics(X, labels, groups, n_classes=7):
    """All circle numbers for one layer. X [n, d]; labels = class index; groups = context index."""
    X = np.asarray(X, dtype=np.float64)
    plane = fit_plane(X, labels, n_classes)
    m, P, C2 = plane_metrics(X, labels, n_classes, plane)
    Xc = X - X.mean(0)
    total = (Xc ** 2).sum()
    C = centroids(X, labels, n_classes)
    counts = np.bincount(labels, minlength=n_classes)
    evr_all = pca_evr(X)
    m.update(
        centroid_evr_pc1=float(plane[2][0]), centroid_evr_pc2=float(plane[2][1]),
        centroid_evr_top2=float(plane[2][:2].sum()),
        between_class_share_of_total_var=float((counts[:, None] * (C - X.mean(0)) ** 2).sum() / total),
        circle_plane_share_of_total_var=float(((Xc @ plane[1].T) ** 2).sum() / total),
        raw_pca_evr_top2=float(evr_all[:2].sum()),
    )
    # Held-out contexts: fit plane and centroids on half of the contexts, test on the other half (2 folds).
    accs, oks = [], []
    for fold in (0, 1):
        tr, te = groups % 2 == fold, groups % 2 != fold
        pl = fit_plane(X[tr], labels[tr], n_classes)
        _, _, C2_tr = plane_metrics(X[tr], labels[tr], n_classes, pl)
        mt, _, _ = plane_metrics(X[te], labels[te], n_classes, pl, ref_centroids2d=C2_tr)
        accs.append(mt["nearest_centroid_acc"])
        oks.append(mt["cyclic_order_correct"])
    m.update(heldout_nearest_centroid_acc=float(np.mean(accs)), heldout_cyclic_order_correct=bool(all(oks)))
    share, p = first_harmonic_share(C)
    m.update(first_harmonic_share=share, first_harmonic_p_vs_all_orders=p)
    return m, plane, P, C2
