"""Known-answer tests for phase 2 (CPU, about 2 minutes). Synthetic geometry checks plus distilgpt2 checks.

    python scripts/test_phase2.py [--skip-model]
"""
import argparse
import os
import sys
import tempfile
import types

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import phase2_metrics as pm, steering as st  # noqa: E402
from src.sae import JumpReLUSAE  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def synthetic(d=16, n_per=30, radii=None, seed=0, noise=0.05):
    """7 day clouds whose means lie on an ellipse-like loop (unequal radii) in a random plane of R^d."""
    rng = np.random.default_rng(seed)
    Q = np.linalg.qr(rng.normal(size=(d, d)))[0]
    radii = np.ones(7) if radii is None else np.asarray(radii)
    ang = 2 * np.pi * np.arange(7) / 7 + 0.3
    mu = 5.0 + (radii[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1)) @ Q[:2] + 0.4 * Q[2] * np.sin(2 * ang)[:, None]
    y = np.repeat(np.arange(7), n_per)
    X = mu[y] + noise * rng.normal(size=(len(y), d))
    X += mu[y] - np.stack([X[y == c].mean(0) for c in range(7)])[y]  # exact class means
    return X, y, mu


def geometry_tests():
    X, y, mu = synthetic(radii=[1, 1.3, 0.8, 1.1, 0.9, 1.2, 1.0])
    g = st.DayGeometry(X, y)
    check("geometry: means recovered", np.allclose(g.mu, mu, atol=1e-9))
    check("geometry: days go round the loop once (actual-angle knots)", not g.uniform_knots)
    H = torch.tensor(mu, dtype=torch.float32)
    src = np.arange(7)
    zero = all(float(st.Steerer(m, g)(H, src, (src + k) % 7, 0.0).abs().max()) == 0
               for k in (1, 2, 3) for m in ("circle", "path", "meandiff", "random"))
    check("alpha 0 gives a zero delta (circle, path, meandiff, random)", zero)
    for k in (1, 2, 3):
        tgt = (src + k) % 7
        Pc = st.Steerer("circle", g)
        Hn = (H + Pc(H, src, tgt, 1.0)).double().numpy()
        plane = lambda Z: (Z - g.center) @ g.basis.T  # noqa: E731
        e_c = np.abs(plane(Hn) - plane(mu[tgt])).max()
        e_out = np.abs((Hn - mu[src]) - ((Hn - mu[src]) @ g.basis.T) @ g.basis).max()
        check(f"circle alpha 1: source mean -> target mean's plane coordinates (k={k})", e_c < 1e-4, f"err {e_c:.1e}")
        check(f"circle keeps the out-of-plane part (k={k})", e_out < 1e-4, f"err {e_out:.1e}")
        Hm = (H + st.Steerer("meandiff", g)(H, src, tgt, 1.0)).double().numpy()
        check(f"meandiff alpha 1: source mean -> target mean (k={k})", np.abs(Hm - mu[tgt]).max() < 1e-4)
        Hp = (H + st.Steerer("path", g)(H, src, tgt, 1.0)).double().numpy()
        check(f"path alpha 1: source mean -> target mean (k={k})", np.abs(Hp - mu[tgt]).max() < 1e-3,
              f"err {np.abs(Hp - mu[tgt]).max():.1e}")
        R = st.Steerer("random", g, seed=3)
        D1, D2 = R(H, src, tgt, 1.0), R(H, src, tgt, 2.0)
        Dm = st.Steerer("meandiff", g)(H, src, tgt, 1.0)
        check(f"random: norm of the meandiff delta, same direction at every alpha (k={k})",
              torch.allclose(D1.norm(dim=1), Dm.norm(dim=1), rtol=1e-4) and torch.allclose(2 * D1, D2, atol=1e-4))
    # circle variants (phase 2b)
    zero = all(float(st.Steerer(m, g)(H, src, (src + k) % 7, 0.0).abs().max()) == 0
               for k in (1, 2, 3) for m in st.CIRCLE_VARIANTS)
    check("alpha 0 gives a zero delta (circle4, circle6, circlecurve)", zero)
    Hoff = H + torch.tensor(0.3 * np.random.default_rng(5).normal(size=H.shape), dtype=torch.float32)
    for k in (1, 2, 3):
        tgt = (src + k) % 7
        for m in ("circle6", "circlecurve"):
            Hn = (H + st.Steerer(m, g)(H, src, tgt, 1.0)).double().numpy()
            check(f"{m} alpha 1: source mean -> target mean (k={k})", np.abs(Hn - mu[tgt]).max() < 1e-3,
                  f"err {np.abs(Hn - mu[tgt]).max():.1e}")
        D4 = st.Steerer("circle4", g)(Hoff, src, tgt, 1.0).double().numpy()
        B4 = g.cbasis[:4]
        resid = D4 - (D4 @ B4.T) @ B4
        Dc = st.Steerer("circle", g)(Hoff, src, tgt, 0.7).double().numpy()
        Dc6 = st.Steerer("circle6", g)(Hoff, src, tgt, 0.7).double().numpy()
        same_plane = np.abs(Dc6 @ g.basis.T - Dc @ g.basis.T).max()
        check(f"circle4 changes only the top-4 centroid PCs; circle6 = circle in the plane (k={k})",
              np.abs(resid).max() < 1e-4 and same_plane < 1e-4, f"{np.abs(resid).max():.1e} {same_plane:.1e}")
    check("geometry: centroid PCs 1-2 = the circle plane", np.allclose(np.abs(g.cbasis[:2] @ g.basis.T), np.eye(2),
                                                                       atol=1e-9))
    check("path passes through the 7 means", np.abs(g.path(g.knots) - mu).max() < 1e-9)
    check("path is closed and smooth at the seam",
          np.abs(g.path(np.array([g.knots[0] + 2 * np.pi - 1e-7])) - mu[0]).max() < 1e-5)
    # circle at alpha 1 from a perfect uniform circle, shift k: equal to a rotation by k * 360/7 degrees
    Xu, yu, muu = synthetic(seed=1)
    gu = st.DayGeometry(Xu, yu)
    du = gu.forward_angle(np.array([0]), np.array([3]))[0]
    check("forward angle of a uniform loop, shift 3 = 3 x 360/7 degrees", abs(du - 3 * 2 * np.pi / 7) < 1e-6)
    # distances
    dist = pm.Distances(g, X, y, k=10)
    off, maha = dist(torch.tensor(mu, dtype=torch.float32), np.arange(7))
    check("off-manifold distance of a day mean is 0", off.max() < 1e-2, f"max {off.max():.1e}")
    check("Mahalanobis distance of the target mean to its own cloud is 0", maha.max() < 1e-2)
    far, _ = dist(torch.tensor(mu + 10 * g.r_med * np.eye(16)[None, 15], dtype=torch.float32), np.arange(7))
    check("off-manifold distance grows away from the loop", far.min() > 5)
    gm = pm.GlobalMaha(X, k=10)
    g0 = gm(torch.tensor(X.mean(0, keepdims=True), dtype=torch.float32))
    gmu = gm(torch.tensor(mu, dtype=torch.float32))
    gfar = gm(torch.tensor(mu + 10 * g.r_med * np.eye(16)[None, 2], dtype=torch.float32))
    check("global Mahalanobis: 0 at the pooled mean, > 0 at the day means, grows far away",
          g0.max() < 1e-3 and gmu.min() > 0.5 and gfar.min() > gmu.max(),
          f"{g0.max():.1e} {gmu.min():.2f} {gfar.min():.1f}")
    C, s = pm.ledoit_wolf(np.random.default_rng(0).normal(size=(10, 30)))
    check("Ledoit-Wolf covariance is positive definite for n < p", np.linalg.eigvalsh(C).min() > 0 and 0 < s <= 1)


def sae_tests():
    """One feature per day (features = the 7 day directions): alpha 1 swaps the source feature for the target's."""
    d = 7
    E = np.eye(d)
    y = np.repeat(np.arange(7), 20)
    rng = np.random.default_rng(0)
    amp = 2 + rng.random(len(y))
    X = amp[:, None] * E[y]
    sae = JumpReLUSAE(dict(W_enc=E, b_enc=np.zeros(d), W_dec=E, b_dec=np.zeros(d), threshold=np.zeros(d)))
    g = st.DayGeometry(X + 1e-3 * rng.normal(size=X.shape), y)
    S = st.Steerer("sae", g, sae=sae, sae_train_X=X, train_y=y)
    check("sae: one selective feature per day, no fallback", S.info["n_selective_per_day"] == [1] * 7
          and not S.info["fallback_days"], str(S.info))
    H = torch.tensor(3 * E, dtype=torch.float32)
    src = np.arange(7)
    tgt = (src + 2) % 7
    Hn = (H + S(H, src, tgt, 1.0)).numpy()
    want = np.array([amp[y == t].mean() for t in tgt])[:, None] * E[tgt]
    check("sae alpha 1: source feature to 0, target feature to its train mean", np.abs(Hn - want).max() < 1e-5)
    check("sae alpha 0: zero delta", float(S(H, src, tgt, 0.0).abs().max()) == 0)


def analysis_tests():
    check("interp at level", np.allclose(pm.interp_at_level([0, .4, .6, 1], [0, 1, 2, 3], .5), 1.5)
          and np.isnan(pm.interp_at_level([0, .2, .3], [0, 1, 2], .5)))
    check("spearman", abs(pm.spearman([1, 2, 3, 4], [10, 20, 25, 100]) - 1) < 1e-12
          and abs(pm.spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1) < 1e-12)
    lp = torch.log_softmax(torch.randn(3, 50), -1)
    keep = torch.ones(50, dtype=torch.bool)
    keep[:7] = False
    m = pm.readout_stats(lp, lp, lp, torch.arange(7), [0, 1, 2], keep)
    check("readout KL of a distribution with itself is 0",
          max(float(m[k].abs().max()) for k in ("kl_cf", "kl_cf_nonday", "kl_clean")) < 1e-6)


def block_tests():
    blk = torch.nn.Linear(4, 4)
    fake = types.SimpleNamespace(model=types.SimpleNamespace(layers=[blk]))  # Gemma-2 / Llama layout
    check("get_blocks finds model.model.layers", st.get_blocks(fake)[0] is blk)

    class TupleBlock(torch.nn.Module):
        def forward(self, x):
            return (x * 1.0, "extra")
    net = TupleBlock()
    hook = st.ResidualHook(types.SimpleNamespace(transformer=types.SimpleNamespace(h=[net])), 0)
    with hook:
        x = torch.zeros(2, 3, 4)
        hook.set(torch.tensor([1, 2]), torch.ones(2, 4), capture=True)
        out = net(x)
    ok = out[1] == "extra" and out[0][0, 1].sum() == 4 and out[0][1, 2].sum() == 4 and out[0].sum() == 8
    check("hook adds the delta at one position per row (tuple output)", ok and hook.captured.abs().sum() == 0)


def model_tests():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("distilgpt2")
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained("distilgpt2").eval()
    enc = tok(["Today is Monday. So today is", "See you next Friday"], return_tensors="pt", padding=True)
    with torch.no_grad():
        ref = model(**enc, output_hidden_states=True)
        with st.ResidualHook(model, 3) as hook:
            hook.set(torch.tensor([3, 3]), torch.zeros(2, 768), capture=True)
            out = model(**enc)
    check("distilgpt2: zero delta leaves the logits unchanged", torch.equal(ref.logits, out.logits))
    check("distilgpt2: hook site = hidden_states[L + 1]",
          torch.allclose(hook.captured, ref.hidden_states[4][:, 3], atol=1e-5))

    # pipeline: alpha 0 rows equal the clean model; the random control stays far from high success
    import importlib.util
    spec = importlib.util.spec_from_file_location("run_phase2", os.path.join(os.path.dirname(__file__), "run_phase2.py"))
    rp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rp)
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, "probe.json"), "w") as f:
            f.write('{"model": "distilgpt2", "probe": ". So today is", "accuracy": 0.28}')
        a = types.SimpleNamespace(model="distilgpt2", dtype="float32", out=tmp, batch_size=32, pass_batch_size=8,
                                  max_minutes=0, grace_minutes=2, random_sae=True, shifts=[1, 2, 3], n_test=3,
                                  n_cal=2, n_passages=7, n_alphas=6, damage_text="", alphas=[0, 1, 2, 4, 8, 16])
        run = rp.Runner(a)
        res = {}
        for m in ("meandiff", "random"):
            meta, r = run.run_one(0, m, 0, os.path.join(tmp, f"L0_{m}_s0.npz"))
            res[m] = r
        with np.load(os.path.join(tmp, "L0_random_s0.npz")) as f:
            z = {k: f[k] for k in ("src", "damage", "maha_global", "damage_maha_global", "maha", "alphas")}
        r = res["random"]
        check("pipeline alpha 0: KL to the clean model is 0", r["kl_clean"][:, 0].max() < 1e-6,
              f"max {r['kl_clean'][:, 0].max():.1e}")
        check("pipeline alpha 0: predictions unchanged (= source day)", np.array_equal(r["pred"][:, 0], z["src"]))
        check("pipeline alpha 0: NLL damage on passages is 0", np.abs(z["damage"][..., 0]).max() < 1e-5)
        ok = (z["maha_global"].shape == (len(z["src"]), len(z["alphas"])) and z["damage_maha_global"].shape ==
              z["damage"].shape and np.isfinite(z["maha_global"]).all() and np.isfinite(z["damage_maha_global"]).all())
        check("pipeline saves maha_global per item x alpha and on the passages (shape of damage)", ok)
        gm0, gm1 = z["maha_global"][:, 0].mean(), z["maha_global"][:, -1].mean()
        check("pipeline maha_global grows with the random push", gm1 > gm0, f"{gm0:.2f} -> {gm1:.2f}")
        sm, sr = res["meandiff"]["success"].mean(0), r["success"].mean(0)
        check("random control does not reach high success", sr.max() < 0.3 and sr.max() < sm.max(),
              f"random max {sr.max():.2f}, meandiff max {sm.max():.2f}")


def llama_scope_tests():
    """The Llama Scope loader folds the input/output normalisation and the decoder-norm threshold correctly."""
    import json
    from safetensors.numpy import save_file
    from src import sae as sae_mod
    rng = np.random.default_rng(0)
    d, m = 8, 32
    We, be = rng.normal(size=(m, d)).astype(np.float32), rng.normal(size=m).astype(np.float32) * 0.1
    Wd, bd = rng.normal(size=(d, m)).astype(np.float32), rng.normal(size=d).astype(np.float32)
    hp = dict(d_model=d, d_sae=m, act_fn="jumprelu", jump_relu_threshold=0.7, norm_activation="dataset-wise",
              dataset_average_activation_norm={"in": 5.0, "out": 3.0}, sparsity_include_decoder_norm=True)
    with tempfile.TemporaryDirectory() as tmp:
        sub = os.path.join(tmp, "Llama3_1-8B-Base-L15R-8x", "checkpoints")
        os.makedirs(sub)
        with open(os.path.join(tmp, "Llama3_1-8B-Base-L15R-8x", "hyperparams.json"), "w") as f:
            json.dump(hp, f)
        save_file({"encoder.weight": We, "encoder.bias": be, "decoder.weight": Wd, "decoder.bias": bd},
                  os.path.join(sub, "final.safetensors"))
        os.makedirs(os.path.join(tmp, "Llama3_1-8B-Base-L1R-8x"))  # must not match layer 15 or 1 wrongly
        sae, info = sae_mod.load_sae(15, repo=tmp)
    x = rng.normal(size=(5, d)).astype(np.float32) * 4
    xn = x * np.sqrt(d) / 5.0
    pre = xn @ We.T + be
    z = np.maximum(pre, 0) * (pre * np.linalg.norm(Wd, axis=0) > 0.7)
    xh = (z @ Wd.T + bd) * 3.0 / np.sqrt(d)
    zt = sae.encode(torch.tensor(x)).numpy()
    xht = sae.decode(sae.encode(torch.tensor(x))).numpy()
    check("llama scope loader: codes and reconstruction match the reference formula",
          np.allclose(zt, z, atol=1e-4) and np.allclose(xht, xh, atol=1e-4) and info["d_sae"] == m,
          f"{np.abs(zt - z).max():.1e} {np.abs(xht - xh).max():.1e}")


def months_tests():
    """12-class (months) version of the data, geometry and steering checks (2026-11-14)."""
    from src import data, manifold
    pr, lab = data.CONCEPTS["months"]["build"]()
    tm = st.template_ids(lab, data.CONCEPTS["months"]["n_time_templates"], data.CONCEPTS["months"]["n_times"])
    tr = st.split_by_template(tm, 0, data.CONCEPTS["months"]["n_time_templates"])
    check("months: 720 prompts ending in the month name, 18 templates, half of them in train",
          len(pr) == 720 and all(p.endswith(l["day"]) for p, l in zip(pr, lab)) and tm.max() == 17
          and tm.min() == 0 and abs(tr.mean() - 0.5) < 1e-9)
    pd, ld = data.DATASETS["ext420"]()
    check("days: template ids unchanged by the generalisation",
          np.array_equal(st.template_ids(ld), st.template_ids(ld, 6, 8)))
    rng = np.random.default_rng(2)
    n, d = 12, 20
    Q = np.linalg.qr(rng.normal(size=(d, d)))[0]
    ang = 2 * np.pi * np.arange(n) / n + 0.2
    rad = 1 + 0.2 * rng.random(n)
    mu = 3.0 + (rad[:, None] * np.stack([np.cos(ang), np.sin(ang)], 1)) @ Q[:2] \
        + 0.3 * Q[2] * np.sin(2 * ang)[:, None] + 0.2 * Q[3] * np.cos(3 * ang)[:, None] \
        + 0.15 * Q[4] * np.sin(5 * ang)[:, None] + 0.1 * rng.normal(size=(n, 7)) @ Q[5:12]
    y = np.repeat(np.arange(n), 25)
    X = mu[y] + 0.05 * rng.normal(size=(len(y), d))
    X += mu[y] - np.stack([X[y == c].mean(0) for c in range(n)])[y]
    g = st.DayGeometry(X, y)
    check("months geometry: 12 means, 11 centroid PCs, actual-angle knots",
          g.n == 12 and np.allclose(g.mu, mu, atol=1e-9) and g.cbasis.shape[0] == 11 and not g.uniform_knots)
    H = torch.tensor(mu, dtype=torch.float32)
    src = np.arange(n)
    ok = True
    for k in (1, 3, 6):
        tgt = (src + k) % n
        for m in ("meandiff", "path", "circlespan", "circlecurve"):
            Hn = (H + st.Steerer(m, g)(H, src, tgt, 1.0)).double().numpy()
            ok &= np.abs(Hn - mu[tgt]).max() < 1e-3
        ok &= all(float(st.Steerer(m, g)(H, src, tgt, 0.0).abs().max()) == 0 for m in st.METHODS if m != "sae")
    check("months: alpha 1 lands on the target mean (meandiff, path, circlespan, circlecurve), alpha 0 = 0", ok)
    e6 = np.abs((H + st.Steerer("circle6", g)(H, src, (src + 3) % n, 1.0)).double().numpy() - mu[(src + 3) % n]).max()
    check("months: circle6 (top-6 PCs only) does not land exactly, circlespan does", e6 > 1e-3, f"circle6 err {e6:.2e}")
    dist = pm.Distances(g, X, y, k=10)
    off, maha = dist(H, src)
    check("months: off-manifold and Mahalanobis distance of the means are 0", off.max() < 1e-2 and maha.max() < 1e-2)
    share, pval = manifold.first_harmonic_share(mu)
    check("months: circle fit of a 12-point loop is high and significant (Monte Carlo null)",
          share > 0.5 and pval < 0.01, f"share {share:.2f} p {pval:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-model", action="store_true")
    a = ap.parse_args()
    geometry_tests()
    sae_tests()
    analysis_tests()
    months_tests()
    llama_scope_tests()
    block_tests()
    if not a.skip_model:
        model_tests()
    n_fail = sum(not ok for _, ok in RESULTS)
    print(f"{len(RESULTS) - n_fail} of {len(RESULTS)} passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
