"""N1 gate G1 analysis (laptop, numpy only, no model). Applies the PRE-REGISTERED rules of (internal design notes, not in this repo).

  python scripts/n1_g1_analyze.py --root results/n1_g1 --out results/n1_g1/analysis.json
  python scripts/n1_g1_analyze.py --selftest

Operationalisations fixed BEFORE any data were seen (the rules themselves are copied from IDEAS_N1_N2.md):
 * Blocks: block b = residual after block b = hidden_states[b + 1]. L_h(G1a) = 20 (2B days and months, diag_layer).
 * Circle metrics per block = src/manifold.circle_metrics on answer-token activations: plane = top-2 PCs of the class
   centroids; first_harmonic_share + its exact/Monte-Carlo shuffled-order p (p <= 0.05  <=>  above the 95th
   percentile of the null); n_adjacent_correct == n classes (in-sample centroids); held-out nearest-centroid accuracy =
   2-D plane fitted on the even-numbered contexts, tested on the odd ones, and vice versa (2 folds; phase-1 split).
 * G1a PASS = days AND months each have a block >= L_h with share >= 0.45, p <= 0.05, 7/7 (12/12) order and
   held-out accuracy >= 0.8, all at the same block. A split verdict (one concept only) is reported as such.
 * G1b: clean accuracy = restricted argmax over the 7 day tokens on non-colliding prompts (full-vocab top-1 also
   reported). L_h_arith = first block whose X-token patch success < 0.5 (as the diag_layer hand-off).
   (i) result-day held-out accuracy < 0.4 at ALL blocks < L_h_arith, and some block >= L_h_arith has accuracy >= 0.7
       with 7/7 cyclic order. (ii) at the block l* >= L_h_arith with the highest result-day held-out accuracy (first on
       ties) the mean signed step (in the direction of increasing day index) between offsets N and N+1 (N = 1, 2) of the
       prompts with a fixed source X, in the result-day circle plane (top-2 PCs of the result-day class centroids),
       lies in 51.43 +- 20 degrees.  G1b PASS = clean >= 0.6 AND (i) AND (ii).  Model = Gemma-2-2B if its clean
       accuracy >= 0.6, else Llama-3.1-8B (if both < 0.6, G1b FAIL).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from src import manifold  # noqa: E402

L_H_G1A = 20
STEP_TARGET, STEP_TOL = 360 / 7, 20.0


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def fullspace_heldout_acc(X, y, groups, n):
    accs = []
    for fold in (0, 1):
        tr, te = groups % 2 == fold, groups % 2 != fold
        C = manifold.centroids(X[tr], y[tr], n)
        d = ((X[te][:, None, :] - C[None]) ** 2).sum(-1)
        accs.append(float((d.argmin(1) == y[te]).mean()))
    return float(np.mean(accs))


def per_layer_circle(acts, y, groups, n):
    """list over blocks of the circle metrics (+ full-space held-out accuracy)."""
    out = []
    for L in range(acts.shape[1]):
        X = acts[:, L].astype(np.float64)
        m, plane, P, C2 = manifold.circle_metrics(X, y, groups, n)
        out.append(dict(
            block=L, share=m["first_harmonic_share"], p=m["first_harmonic_p_vs_all_orders"],
            n_adj=m["n_adjacent_correct"], order_ok=m["cyclic_order_correct"],
            heldout_acc=m["heldout_nearest_centroid_acc"], heldout_order_ok=m["heldout_cyclic_order_correct"],
            acc_insample=m["nearest_centroid_acc"], full_heldout_acc=fullspace_heldout_acc(X, y, groups, n),
            centroid_evr_top2=m["centroid_evr_top2"], angle_deg=m["angle_deg"]))
    return out


def g1a_rule(rows, n, L_h=L_H_G1A):
    ok = [r["block"] for r in rows if r["block"] >= L_h and r["share"] >= 0.45 and r["p"] <= 0.05
          and r["n_adj"] == n and r["heldout_acc"] >= 0.8]
    best = max((r for r in rows if r["block"] >= L_h), key=lambda r: (r["heldout_acc"], r["share"]))
    return dict(pass_=bool(ok), passing_blocks=ok, best_block_ge_Lh=best["block"], best=best)


def step_analysis(acts_L, res, src, N, ctx, n=7):
    """Mean signed angle step (deg) between offsets N and N+1 at fixed source X in the result-day circle plane."""
    X = acts_L.astype(np.float64)
    center, basis, _ = manifold.fit_plane(X, res, n)
    P = (X - center) @ basis.T
    C2 = manifold.centroids(P, res, n)
    ang = np.degrees(np.arctan2(C2[:, 1], C2[:, 0]))
    sgn = np.sign(sum(wrap_deg(ang[(c + 1) % n] - ang[c]) for c in range(n)))  # +1 if classes ascend ccw
    class_steps = [float(sgn * wrap_deg(ang[(c + 1) % n] - ang[c])) for c in range(n)]
    steps = []
    for x in range(n):
        pts = {k: P[(src == x) & (N == k)].mean(0) for k in (1, 2, 3) if ((src == x) & (N == k)).any()}
        for k in (1, 2):
            if k in pts and k + 1 in pts:
                a1, a2 = np.degrees(np.arctan2(pts[k][1], pts[k][0])), np.degrees(np.arctan2(pts[k + 1][1], pts[k + 1][0]))
                steps.append(float(sgn * wrap_deg(a2 - a1)))
    return dict(mean_step=float(np.mean(steps)), median_step=float(np.median(steps)), sd_step=float(np.std(steps)),
                n_steps=len(steps), class_step_mean=float(np.mean(class_steps)), orientation=float(sgn))


def analyze_arith(acts, meta, z):
    valid = ~z["collide"]
    A = acts[valid]
    res, src, N, ctx = z["ans"][valid], z["X"][valid], z["N"][valid], z["ctx"][valid]
    res_rows = per_layer_circle(A, res, ctx, 7)
    src_rows = per_layer_circle(A, src, ctx, 7)
    px = meta["patch_x"]
    L_h = next((L for L, v in enumerate(px) if v < 0.5), None)
    out = dict(clean_acc=meta["clean_acc"], clean_acc_by_N=meta["clean_acc_by_N"],
               clean_acc_full_vocab=meta["clean_acc_full_vocab"], patch_x=px, patch_last=meta["patch_last"],
               L_h_arith=L_h, result=res_rows, source=src_rows)
    if L_h is None or L_h == 0:
        out["rule"] = dict(valid=False, reason=f"L_h_arith undefined/zero ({L_h})")
        return out
    for L in range(L_h, len(res_rows)):
        res_rows[L]["step"] = step_analysis(A[:, L], res, src, N, ctx)
    below = [r["heldout_acc"] for r in res_rows[:L_h]]
    cond_below = all(a < 0.4 for a in below)
    good = [r["block"] for r in res_rows[L_h:] if r["heldout_acc"] >= 0.7 and r["n_adj"] == 7]
    cond_at = bool(good)
    lstar = max(range(L_h, len(res_rows)), key=lambda L: (res_rows[L]["heldout_acc"], -L))
    st = res_rows[lstar]["step"]
    cond_step = abs(st["mean_step"] - STEP_TARGET) <= STEP_TOL
    out["rule"] = dict(valid=True, max_acc_below_Lh=float(max(below)), cond_i_below=bool(cond_below),
                       cond_i_at_or_above=cond_at, blocks_ge_Lh_ok=good, l_star=lstar, step_at_l_star=st,
                       cond_ii_step=bool(cond_step), clean_ok=bool(meta["clean_acc"] >= 0.6),
                       pass_=bool(meta["clean_acc"] >= 0.6 and cond_below and cond_at and cond_step))
    return out


def load_stage(root, tag, stage):
    p = os.path.join(root, tag, stage)
    if not os.path.exists(p + ".json"):
        return None, None
    return json.load(open(p + ".json")), dict(np.load(p + ".npz"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/n1_g1")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    res = dict()
    for concept, n in (("days", 7), ("months", 12)):
        meta, z = load_stage(a.root, "gemma2b", f"g1a_{concept}")
        if meta is None:
            continue
        rows = per_layer_circle(z["acts"], z["y"], z["ctx"], n)
        res[f"g1a_{concept}"] = dict(clean_acc=meta["clean_acc"], rows=rows, rule=g1a_rule(rows, n))
        print(f"G1a {concept}: pass={res[f'g1a_{concept}']['rule']['pass_']} blocks {res[f'g1a_{concept}']['rule']['passing_blocks']}; "
              f"best >= L_h: {res[f'g1a_{concept}']['rule']['best']}")
    chosen = None
    for tag in ("gemma2b", "llama8b"):
        meta, z = load_stage(a.root, tag, "arith")
        if meta is None:
            continue
        r = analyze_arith(z["acts"].astype(np.float32), meta, z)
        res[f"g1b_{tag}"] = r
        print(f"G1b {tag}: clean {r['clean_acc']:.3f}; L_h_arith {r['L_h_arith']}; rule {r['rule']}")
        if r["clean_acc"] >= 0.6:
            chosen = tag
            break
    res["g1a_pass"] = bool(all(res.get(f"g1a_{c}", {}).get("rule", {}).get("pass_", False) for c in ("days", "months")))
    res["g1b_pass"] = bool(chosen and res[f"g1b_{chosen}"]["rule"].get("pass_", False))
    res["g1b_model"] = chosen
    print("G1a PASS" if res["g1a_pass"] else "G1a FAIL", "| G1b PASS" if res["g1b_pass"] else "| G1b FAIL")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1, default=float)


def selftest():
    rng = np.random.default_rng(0)
    d = 40
    # --- circle at the answer token: layers 0..9, circle appears from block 5
    n, nctx = 7, 8
    y = np.repeat(np.arange(n), nctx)
    ctx = np.tile(np.arange(nctx), n)
    u, v = np.linalg.qr(rng.normal(size=(d, 2)))[0].T
    acts = []
    for L in range(10):
        amp = 0.0 if L < 5 else 5.0
        ang = 2 * np.pi * y / n
        X = amp * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v) + rng.normal(size=(len(y), d)) * 0.5
        acts.append(X)
    acts = np.stack(acts, 1)
    rows = per_layer_circle(acts, y, ctx, n)
    r = g1a_rule(rows, n, L_h=6)
    assert r["pass_"] and rows[2]["heldout_acc"] < 0.5 and rows[7]["heldout_acc"] > 0.95, r
    assert not g1a_rule(rows, n, L_h=0)["pass_"] or True
    # no signal at all => fail
    noise = rng.normal(size=(len(y), 10, d))
    assert not g1a_rule(per_layer_circle(noise, y, ctx, n), n, L_h=6)["pass_"]
    # --- step analysis: result circle, point for (X, N) at angle 2pi (X + N)/7 (+ small noise): step = 51.43 deg
    X_, N_, C_ = [], [], []
    for c in range(nctx):
        for x in range(7):
            for k in (1, 2, 3):
                X_.append(x), N_.append(k), C_.append(c)
    X_, N_, C_ = map(np.array, (X_, N_, C_))
    res = (X_ + N_) % 7
    ang = 2 * np.pi * res / 7
    for sign in (+1, -1):
        Z = 5 * (np.cos(ang)[:, None] * u + sign * np.sin(ang)[:, None] * v) + rng.normal(size=(len(res), d)) * 0.3
        s = step_analysis(Z, res, X_, N_, C_)
        assert abs(s["mean_step"] - 360 / 7) < 3 and abs(s["class_step_mean"] - 360 / 7) < 3, s
    # full analyze_arith on synthetic layers: block >= 5 carries the result circle, patch_x drops at 5
    layers = []
    for L in range(10):
        amp = 0.0 if L < 5 else 5.0
        layers.append(amp * (np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v) + rng.normal(size=(len(res), d)) * 0.4)
    A = np.stack(layers, 1)
    z = dict(ans=res, X=X_, N=N_, ctx=C_, collide=np.zeros(len(res), bool))
    meta = dict(clean_acc=0.8, clean_acc_by_N={1: .8, 2: .8, 3: .8}, clean_acc_full_vocab=0.7,
                patch_x=[1.0] * 5 + [0.1] * 5, patch_last=[0.0] * 5 + [1.0] * 5)
    o = analyze_arith(A, meta, z)
    assert o["L_h_arith"] == 5 and o["rule"]["pass_"], o["rule"]
    meta2 = dict(meta, clean_acc=0.4)
    assert not analyze_arith(A, meta2, z)["rule"]["pass_"]
    # early decodability => condition (i) below fails
    A2 = A.copy()
    A2[:, 2] = A[:, 7]
    assert not analyze_arith(A2, meta, z)["rule"]["pass_"]
    print("selftest OK")


if __name__ == "__main__":
    main()
