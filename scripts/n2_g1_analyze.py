"""N2 gate G1 analysis (laptop, numpy/matplotlib, no model). Applies the PRE-REGISTERED rules of (internal design notes, not in this repo):

  G1a (days): PASS if joint effect of the top-5 heads >= 0.60 x joint effect of ALL heads in the window.
  G1b: PASS if >= 4 of the top-10 days heads are also in the top-10 for countries AND for colours.
  (G1a fail = N2 dead; G1a pass + G1b fail = per-concept circuits, N2 dropped; both pass = G2.)

Operationalisation (fixed before data): effect = (mean LD_patched - mean LD_clean)/(mean LD_cf - mean LD_clean) over the
items; "top" = largest signed single-head effect (head id = (layer, head) with absolute layer, query head index); top-5
selected on all items and evaluated on the same items (as the rule reads); split-half versions (rank on half A,
evaluate on half B and vice versa) are reported as robustness, not as the gate.  Diagnostics (not gates): |effect|
ranking overlap, chance overlap, per-layer joint effect, successor-head scores of the top heads.

  python scripts/n2_g1_analyze.py --root results/n2_g1/gemma2b --out results/n2_g1/gemma2b/analysis.json
  python scripts/n2_g1_analyze.py --selftest
"""
import argparse
import json
import os
import sys

import numpy as np

CONCEPTS = ["days", "countries", "colours"]


def norm_effect(ld_p, ld_clean, ld_cf):
    return float((np.mean(ld_p) - np.mean(ld_clean)) / (np.mean(ld_cf) - np.mean(ld_clean)))


def head_table(z):
    """Single-head effects [W, H] and the ranked list [(layer, head, eff)]."""
    layers, nH = [int(x) for x in z["layers"]], int(z["n_heads"])
    eff = (z["single"].mean(0) - z["ld_clean"].mean()) / (z["ld_cf"].mean() - z["ld_clean"].mean())
    order = np.argsort(-eff.ravel(), kind="stable")
    ranked = [(layers[k // nH], int(k % nH), float(eff.ravel()[k])) for k in order]
    return eff, ranked


def rank_abs(eff, layers, nH):
    order = np.argsort(-np.abs(eff.ravel()), kind="stable")
    return [(layers[k // nH], int(k % nH)) for k in order]


def analyse_concept(z):
    layers, nH = [int(x) for x in z["layers"]], int(z["n_heads"])
    ldc, ldf = z["ld_clean"], z["ld_cf"]
    eff, ranked = head_table(z)
    out = dict(
        n_items=int(len(ldc)), layers=layers, ld_clean=float(ldc.mean()), ld_cf=float(ldf.mean()),
        joint_all=norm_effect(z["joint_all"], ldc, ldf), joint_top5=norm_effect(z["joint_top5"], ldc, ldf),
        joint_top10=norm_effect(z["joint_top10"], ldc, ldf), top10=[(L, h, e) for L, h, e in ranked[:10]],
        sum_top5_single=float(sum(e for _, _, e in ranked[:5])),
        per_layer_joint={str(L): norm_effect(z["per_layer"][:, i], ldc, ldf) for i, L in enumerate(layers)},
        top_abs10=[(L, h) for L, h in rank_abs(eff, layers, nH)[:10]])
    idx = np.arange(len(ldc))
    for nm, sel in (("A", idx % 2 == 0), ("B", idx % 2 == 1)):
        other = ~sel  # the half-X heads were ranked on half X and evaluated on the other half
        out[f"half{nm}_heads"] = [tuple(int(v) for v in r) for r in z[f"half{nm}_heads"]]
        out[f"half{nm}_joint_on_other"] = norm_effect(z[f"half{nm}_joint"][other], ldc[other], ldf[other])
        out[f"half{nm}_all_on_other"] = norm_effect(z["joint_all"][other], ldc[other], ldf[other])
    out["split_half_ratio"] = float(np.mean([out["halfA_joint_on_other"] / out["halfA_all_on_other"],
                                             out["halfB_joint_on_other"] / out["halfB_all_on_other"]]))
    return out


def overlap(a, b, k=10):
    sa, sb = {(L, h) for L, h, *_ in a[:k]}, {(L, h) for L, h, *_ in b[:k]}
    return sorted(sa & sb)


def chance_overlap(win_a, win_b, nH, k=10):
    """Expected overlap of two random top-k sets drawn from the two windows' heads: k * k * |common| / (|A||B|)."""
    common = len(set(win_a) & set(win_b)) * nH
    return k * k * common / (len(win_a) * nH * len(win_b) * nH)


def apply_rules(res):
    d = res["days"]
    g1a_ratio = d["joint_top5"] / d["joint_all"]
    g1a = bool(g1a_ratio >= 0.60)
    ov = {c: overlap(d["top10"], res[c]["top10"]) for c in ("countries", "colours")}
    g1b = bool(all(len(v) >= 4 for v in ov.values()))
    return dict(G1a="PASS" if g1a else "FAIL", g1a_ratio=g1a_ratio, G1b="PASS" if g1b else "FAIL",
                overlap_days_countries=ov["countries"], overlap_days_colours=ov["colours"],
                n_overlap=dict(countries=len(ov["countries"]), colours=len(ov["colours"])),
                overlap_countries_colours=overlap(res["countries"]["top10"], res["colours"]["top10"]),
                chance=dict(countries=chance_overlap(d["layers"], res["countries"]["layers"], 8),
                            colours=chance_overlap(d["layers"], res["colours"]["layers"], 8)))


def successor_diag(root, res):
    fn = os.path.join(root, "successor.npz")
    if not os.path.exists(fn):
        return None
    s = np.load(fn)
    out = {}
    for nm in s.files:
        arr = s[nm]                      # [nL, nH, 3] = z successor, z predecessor, top-1 rate
        z = arr[..., 0]
        allz = z.ravel()
        pct = lambda v: float((allz < v).mean() * 100)
        shared = set()
        if "countries" in res and "colours" in res:
            shared = set(overlap(res["days"]["top10"], res["countries"]["top10"])) | \
                set(overlap(res["days"]["top10"], res["colours"]["top10"]))
        rows = {}
        for c in res:
            rows[c] = [dict(layer=L, head=h, z_succ=float(arr[L, h, 0]), z_pred=float(arr[L, h, 1]),
                            top1=float(arr[L, h, 2]), pct_all_heads=pct(arr[L, h, 0])) for L, h, _ in res[c]["top10"]]
        out[nm] = dict(
            top_successor_heads_overall=[(int(k // arr.shape[1]), int(k % arr.shape[1]), float(allz[k]))
                                         for k in np.argsort(-allz)[:10]],
            heads=rows, shared=[dict(layer=L, head=h, z_succ=float(arr[L, h, 0]), top1=float(arr[L, h, 2]),
                                     pct_all_heads=pct(arr[L, h, 0])) for L, h in sorted(shared)],
            mean_pct_top10={c: float(np.mean([r["pct_all_heads"] for r in rows[c]])) for c in rows})
    return out


def make_plots(root, res, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(res), figsize=(4.2 * len(res), 3.6))
    ax = np.atleast_1d(ax)
    for a, (c, r) in zip(ax, res.items()):
        z = np.load(os.path.join(root, f"{c}.npz"))
        eff, _ = head_table(z)
        im = a.imshow(eff, aspect="auto", cmap="RdBu_r", vmin=-0.3, vmax=0.3)
        a.set_xticks(range(eff.shape[1]))
        a.set_yticks(range(len(r["layers"])))
        a.set_yticklabels(r["layers"])
        a.set_xlabel("query head")
        a.set_ylabel("layer")
        a.set_title(f"{c}: single-head effect")
        plt.colorbar(im, ax=a)
    fig.tight_layout()
    fig.savefig(out_png, dpi=130)


def analyse(root, out):
    res = {}
    for c in CONCEPTS:
        fn = os.path.join(root, f"{c}.npz")
        if os.path.exists(fn):
            res[c] = analyse_concept(np.load(fn))
    verdict = apply_rules(res) if all(c in res for c in CONCEPTS) else None
    full = dict(concepts=res, verdict=verdict, successor=successor_diag(root, res) if res else None)
    with open(out, "w") as fh:
        json.dump(full, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return full


# ------------------------------------------------------------------------------------------------ selftest
def _synth(path, concept, layers, top_heads, nH=8, n=40, seed=0, additive=True):
    """Synthetic concept file: top_heads carry effect 0.2 each (additive) on LD going from -3 (clean) to +3 (cf)."""
    rng = np.random.default_rng(seed)
    ld_clean = -3 + 0.1 * rng.standard_normal(n)
    ld_cf = 3 + 0.1 * rng.standard_normal(n)
    gap = ld_cf - ld_clean
    W = len(layers)
    single = np.repeat(ld_clean[:, None, None], W, 1).repeat(nH, 2).astype(np.float32)
    for (L, h) in top_heads:
        single[:, layers.index(L), h] += 0.2 * gap
    small = 0.01 * gap[:, None, None] * rng.random((1, W, nH))
    single += small.astype(np.float32)
    eff = (single.mean(0) - ld_clean.mean()) / gap.mean()
    flat = [(layers[k // nH], int(k % nH)) for k in np.argsort(-eff.ravel())]
    all_eff = 0.2 * len(top_heads) + 0.01 * W * nH / 2 if additive else 0.3
    joint_all = ld_clean + all_eff * gap
    top5 = ld_clean + sum(eff.ravel()[np.argsort(-eff.ravel())[:5]]) * gap
    top10 = ld_clean + sum(eff.ravel()[np.argsort(-eff.ravel())[:10]]) * gap
    np.savez(path, items=np.zeros((n, 3), int), layers=np.array(layers), ld_clean=ld_clean, ld_cf=ld_cf, single=single,
             joint_all=joint_all, per_layer=np.repeat(ld_clean[:, None], W, 1), joint_top5=top5, joint_top10=top10,
             top_heads=np.array(flat[:20]), halfA_heads=np.array(flat[:5]), halfA_joint=top5,
             halfB_heads=np.array(flat[:5]), halfB_joint=top5, n_heads=nH, head_dim=256)


def selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        shared = [(16, 1), (17, 3), (18, 5), (19, 2), (20, 4)]
        lay = {"days": list(range(14, 22)), "countries": list(range(13, 21)), "colours": list(range(14, 22))}
        # sparse + shared: PASS / PASS
        for i, c in enumerate(CONCEPTS):
            _synth(os.path.join(d, f"{c}.npz"), c, lay[c], shared + [(15, 0), (14, 6), (15, 7), (14, 1), (14, 2)][: i], seed=i)
        v = analyse(d, os.path.join(d, "a.json"))["verdict"]
        assert v["G1a"] == "PASS" and v["G1b"] == "PASS", v
        # sparse but concept-specific: G1a PASS, G1b FAIL
        spec = {"days": [(16, 1), (17, 3), (18, 5), (19, 2), (20, 4)], "countries": [(14, 0), (15, 1), (16, 2), (13, 3), (18, 7)],
                "colours": [(15, 4), (17, 6), (21, 0), (19, 7), (14, 5)]}
        for i, c in enumerate(CONCEPTS):
            _synth(os.path.join(d, f"{c}.npz"), c, lay[c], spec[c], seed=i)
        v = analyse(d, os.path.join(d, "a.json"))["verdict"]
        assert v["G1a"] == "PASS" and v["G1b"] == "FAIL" and v["n_overlap"]["countries"] < 4, v
        # diffuse: 30 heads with equal tiny effects -> top-5 < 0.6 of all
        diffuse = [(L, h) for L in lay["days"] for h in range(0, 8, 2)][:30]
        _synth(os.path.join(d, "days.npz"), "days", lay["days"], diffuse, seed=5)
        r = analyse(d, os.path.join(d, "a.json"))
        assert r["verdict"]["G1a"] == "FAIL", r["verdict"]
        assert abs(r["concepts"]["days"]["joint_all"] - (0.2 * 30 + 0.01 * 64 / 2)) < 0.3
    assert abs(chance_overlap(list(range(14, 22)), list(range(13, 21)), 8) - 100 * 56 / 64 / 64) < 1e-9
    print("n2_g1_analyze selftest OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/n2_g1/gemma2b")
    ap.add_argument("--out")
    ap.add_argument("--plot")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    full = analyse(a.root, a.out or os.path.join(a.root, "analysis.json"))
    print(json.dumps(full["verdict"], indent=1, default=str))
    if a.plot:
        make_plots(a.root, full["concepts"], a.plot)


if __name__ == "__main__":
    main()
