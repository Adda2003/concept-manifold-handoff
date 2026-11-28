"""Reconcile our flat-circle steering result with Engels et al. 2024 (arXiv 2405.14860); (internal design notes, not in this repo).

Two setups, the same family of interventions at the concept-name token, one block at a time:

  theirs: Engels' arithmetic prompts ("Let's do some days of the week math. Two days from Monday is", 49 prompts;
          months 144), all (prompt, a') pairs, geometry fitted on ALL prompts at that layer (as in their code),
          metric = logit difference original answer - new answer at the last token (space and no-space answer
          tokens), plus top-1 over the class tokens.
  ours:   our 420 / 720 name prompts + readout probe (src/data.py, scripts/run_phase2.Runner), held-out templates
          (seeds), geometry fitted on the train split, metric = top-1 success, KL(cf || steered), and their LD.

Block convention: "block b" = residual after block b = HF hidden_states[b + 1] = Engels' "layer b + 1".
Interventions are applied as an additive delta x* - x at the name token (st.ResidualHook), so "replace" arms set
the residual there exactly to x*.

    python scripts/engels_reconcile.py --model $M/llama-3.1-8b --tag llama --theirs days:0-31 months:0-31:2 \
        --ours days:4,8,12,16,20 --ours-probe-dir days=results/llama --seeds 0,1,2 --out results/engels --tf32
    python scripts/engels_reconcile.py --selftest          # CPU checks of the intervention formulas, no model

One npz per (setup, concept, block[, seed]); existing files are skipped, so a job stopped by --max-minutes is
resumed by running the same command again.
"""
import argparse
import json
import os
import shutil
import sys
import time
import types
import importlib.util

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from src import data, steering as st  # noqa: E402

TWO_PI = 2 * np.pi
DAY_INTERVALS = ["Zero days", "One day", "Two days", "Three days", "Four days", "Five days", "Six days",
                 "Seven days"]
NUMBERS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve"]


class TimeUp(Exception):
    pass


# ----------------------------------------------------------------------------------------------- their task
def engels_task(concept):
    """Prompts exactly as in their code (days_of_week_task.py / months_of_year_task.py, non-Mistral branch).

    Returns names, prompts, a (start class), b (duration), c (answer class), prefixes (prompt up to the name)."""
    if concept == "days":
        names = data.DAYS
        rng, fmt = range(1, 8), "Let's do some days of the week math. {dur} from {name} is"
        dur = lambda b: DAY_INTERVALS[b]  # noqa: E731
    else:
        names = data.MONTHS
        rng, fmt = range(1, 13), "Let's do some calendar math. {dur} months from {name} is"
        dur = lambda b: NUMBERS[b]  # noqa: E731
    p = len(names)
    prompts, A, B, C, pre = [], [], [], [], []
    for a in range(p):
        for b in rng:
            s = fmt.format(dur=dur(b), name=names[a])
            prompts.append(s)
            pre.append(s[:s.index(" " + names[a]) + len(names[a]) + 1])
            A.append(a), B.append(b), C.append((a + b) % p)
    return names, prompts, np.array(A), np.array(B), np.array(C), pre


# ----------------------------------------------------------------------------------------------- geometry
def circle_targets(labels, p):
    lab = np.asarray(labels, dtype=np.float64)
    return np.stack([np.cos(TWO_PI * lab / p), np.sin(TWO_PI * lab / p)], 1)


def engels_probe(X, y, p, k):
    """Engels' circular probe: top-k PCA of X (centred), least squares to the unit circle, QR.

    Returns dict: xbar [d], C [k, d] (PCA rows), U [d, 2] (orthonormal plane = C^T Q), tq [p, 2] (class targets in
    plane coordinates, centred), r2 (mean per-dim R2 of the probe), evr (top-k explained variance ratio), off
    (= U^T xbar, the offset by which their code differs from their Eq. 6)."""
    X = np.asarray(X, dtype=np.float64)
    xbar = X.mean(0)
    Xc = X - xbar
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(k, Vt.shape[0])
    C = Vt[:k]
    Z = Xc @ C.T
    T = circle_targets(y, p)
    Bm = np.linalg.lstsq(Z, T, rcond=None)[0]  # [k, 2]
    Q, R = np.linalg.qr(Bm)
    U = C.T @ Q
    tq = circle_targets(np.arange(p), p) @ np.linalg.inv(R)
    pred = Z @ Bm
    r2 = float(np.mean([1 - ((T[:, i] - pred[:, i]) ** 2).mean() / ((T[:, i] - T[:, i].mean()) ** 2).mean()
                        for i in range(2)]))
    return dict(xbar=xbar, C=C, U=U, tq=tq, r2=r2, evr=float((S[:k] ** 2).sum() / (S ** 2).sum()),
                off=U.T @ xbar, tq_norm=float(np.linalg.norm(tq, axis=1).mean()),
                coord_norm=float(np.linalg.norm(Xc @ U, axis=1).mean()))


class Geo:
    """All geometry for one (layer, fit set): Engels probes (k = 5, 20), top-5 PCA, our DayGeometry + steerers."""

    def __init__(self, X, y, p, device):
        self.p, self.device = p, device
        self.e5 = engels_probe(X, y, p, 5)
        self.e20 = engels_probe(X, y, p, 20)
        self.g = st.DayGeometry(np.asarray(X, dtype=np.float64), np.asarray(y), p)
        span = "circle6" if p == 7 else "circlespan"
        self.steer = {m: st.Steerer(m, self.g, device=device) for m in ("circle", span, "meandiff")}
        self.span = span
        f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=device)  # noqa: E731
        self.t = {}
        for key, e in (("e5", self.e5), ("e20", self.e20)):
            self.t[key] = dict(xbar=f(e["xbar"]), U=f(e["U"]), tq=f(e["tq"]), C=f(e["C"]))
        self.cbasis, self.ccenter, self.cmu = f(self.g.basis), f(self.g.center), f(self.g.mu)

    def info(self):
        e5, e20 = self.e5, self.e20
        return dict(probe5_r2=e5["r2"], probe5_evr=e5["evr"], probe20_r2=e20["r2"], probe20_evr=e20["evr"],
                    code_offset_norm=float(np.linalg.norm(e5["off"])), tq_norm=e5["tq_norm"],
                    coord_norm=e5["coord_norm"], plane_overlap=float(np.linalg.norm(self.g.basis @ e5["U"]) ** 2 / 2),
                    centroid=self.g.info())

    def delta(self, spec, Xs, src, tgt, Xcf):
        """Delta [n, d] for one arm. spec = (kind, param). Xs, Xcf torch [n, d]; src, tgt int numpy [n]."""
        kind, par = spec
        src, tgt = np.asarray(src, dtype=np.int64), np.asarray(tgt, dtype=np.int64)
        tg = torch.as_tensor(tgt, device=self.device)
        sr = torch.as_tensor(src, device=self.device)
        e = self.t["e20" if kind.endswith("k20") else "e5"]
        if kind == "none":
            return torch.zeros_like(Xs)
        if kind == "patch_all":
            return Xcf - Xs
        if kind == "pca5_replace":
            C = e["C"]
            return ((Xcf - Xs) @ C.T) @ C
        if kind == "mean_ablate":
            return e["xbar"][None] - Xs
        if kind in ("engels", "engels_k20"):  # Eq. 6: mean + target point in the probe plane
            return e["xbar"][None] + par * e["tq"][tg] @ e["U"].T - Xs
        if kind == "engels_code":  # their code: uncentred plane coordinate set to the target
            U = e["U"]
            return e["xbar"][None] - (e["xbar"] @ U) @ U.T + e["tq"][tg] @ U.T - Xs
        if kind == "circle_keep":  # plane coordinate set to the target, everything else of h kept
            U = e["U"]
            return (par * e["tq"][tg] - (Xs - e["xbar"][None]) @ U) @ U.T
        if kind == "probe_add":  # additive move in the probe plane, from the source class point to the target's
            return par * (e["tq"][tg] - e["tq"][sr]) @ e["U"].T
        if kind == "cplane_replace":  # mean + the target centroid's coordinate in OUR centroid plane
            c = (self.cmu[tg] - self.ccenter[None]) @ self.cbasis.T
            return e["xbar"][None] + par * c @ self.cbasis - Xs
        if kind in ("circle", "span", "meandiff"):
            m = self.span if kind == "span" else kind
            return self.steer[m](Xs, src, tgt, float(par))
        raise ValueError(kind)


THEIR_ARMS = [("before", ("none", 0)), ("patch_all", ("patch_all", 0)), ("pca5_replace", ("pca5_replace", 0)),
              ("mean_ablate", ("mean_ablate", 0)), ("engels", ("engels", 1.0)), ("engels_code", ("engels_code", 1.0)),
              ("engels_r0.5", ("engels", 0.5)), ("engels_r1.5", ("engels", 1.5)), ("engels_r2", ("engels", 2.0)),
              ("engels_k20", ("engels_k20", 1.0)), ("circle_keep", ("circle_keep", 1.0)),
              ("circle_keep_r2", ("circle_keep", 2.0)), ("probe_add", ("probe_add", 1.0)),
              ("probe_add_a2", ("probe_add", 2.0)), ("cplane_replace", ("cplane_replace", 1.0)),
              ("ours_circle", ("circle", 1.0)), ("ours_circle_a2", ("circle", 2.0)), ("ours_span", ("span", 1.0)),
              ("meandiff", ("meandiff", 1.0))]
GRID = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]
OUR_ARMS = ([("patch_all", ("patch_all", 0)), ("pca5_replace", ("pca5_replace", 0)),
             ("mean_ablate", ("mean_ablate", 0)), ("engels_code", ("engels_code", 1.0))]
            + [(f"engels@{r:g}", ("engels", r)) for r in GRID]
            + [(f"engels_k20@{r:g}", ("engels_k20", r)) for r in (1.0, 2.0)]
            + [(f"circle_keep@{r:g}", ("circle_keep", r)) for r in (1.0, 1.5, 2.0, 3.0)]
            + [(f"probe_add@{r:g}", ("probe_add", r)) for r in (1.0, 2.0, 3.0)]
            + [(f"cplane_replace@{r:g}", ("cplane_replace", r)) for r in (1.0, 1.5, 2.0)]
            + [(f"ours_circle@{r:g}", ("circle", r)) for r in GRID]
            + [(f"ours_span@{r:g}", ("span", r)) for r in GRID]
            + [(f"meandiff@{r:g}", ("meandiff", r)) for r in GRID])


# ----------------------------------------------------------------------------------------------- model helpers
def get_runner_module():
    spec = importlib.util.spec_from_file_location("run_phase2", os.path.join(HERE, "run_phase2.py"))
    rp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rp)
    return rp


def first_token(tok, s):
    ids = tok(s, add_special_tokens=False)["input_ids"]
    return ids[0], len(ids) == 1


class Ctx:
    def __init__(self, a):
        self.a, self.t0 = a, time.time()

    def check(self):
        if self.a.max_minutes and (time.time() - self.t0) / 60 > self.a.max_minutes:
            raise TimeUp


def save_npz(path, **kw):
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **kw)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------- their setup
def run_theirs(model, tok, concept, blocks, out_dir, a, ctx, dev):
    names, prompts, A, B, C, pre = engels_task(concept)
    p = len(names)
    ids = [tok(s)["input_ids"] for s in prompts]
    pos = []
    for s, q, i in zip(prompts, pre, ids):
        qi = tok(q)["input_ids"]
        assert i[:len(qi)] == qi, f"prefix tokenisation differs: {s!r}"
        pos.append(len(qi) - 1)
    pos = np.array(pos)
    last = np.array([len(i) - 1 for i in ids])
    sp = [first_token(tok, " " + n) for n in names]
    ns = [first_token(tok, n) for n in names]
    sp_ids = torch.tensor([t for t, _ in sp], device=dev)
    ns_ids = torch.tensor([t for t, _ in ns], device=dev)
    assert len(set(sp_ids.tolist())) == p
    pad = tok.pad_token_id

    def batch(rows):
        Lm = max(len(ids[r]) for r in rows)
        t = torch.full((len(rows), Lm), pad, dtype=torch.long)
        m = torch.zeros((len(rows), Lm), dtype=torch.long)
        for k, r in enumerate(rows):
            t[k, :len(ids[r])] = torch.tensor(ids[r])
            m[k, :len(ids[r])] = 1
        return t.to(dev), m.to(dev)

    # alpha-token activations at every hidden state, clean logits
    N = len(prompts)
    with torch.no_grad():
        HS, clean_logits = [], []
        for s in range(0, N, a.batch_size):
            rows = list(range(s, min(s + a.batch_size, N)))
            t, m = batch(rows)
            o = model(input_ids=t, attention_mask=m, output_hidden_states=True)
            rr = torch.arange(len(rows), device=dev)
            HS.append(torch.stack([h[rr, torch.as_tensor(pos[rows], device=dev)] for h in o.hidden_states], 1)
                      .float().cpu())
            clean_logits.append(o.logits[rr, torch.as_tensor(last[rows], device=dev)].float())
        HS = torch.cat(HS)  # [N, n_blocks + 1, d]
        cl = torch.cat(clean_logits)
    full_top1 = cl.argmax(1)
    acc = dict(full_vocab_space=float((full_top1 == sp_ids[torch.as_tensor(C, device=dev)]).float().mean()),
               classes_space=float((cl[:, sp_ids].argmax(1).cpu().numpy() == C).mean()),
               classes_nospace=float((cl[:, ns_ids].argmax(1).cpu().numpy() == C).mean()))
    clean_ok = cl[:, sp_ids].argmax(1).cpu().numpy() == C
    print(f"[theirs {concept}] {N} prompts, alpha pos {sorted(set(pos.tolist()))}, accuracy {acc}, "
          f"space single-token {all(s for _, s in sp)}, no-space single-token {all(s for _, s in ns)}", flush=True)
    # pairs: every prompt x every a' != a
    J = np.repeat(np.arange(N), p)
    AP = np.tile(np.arange(p), N)
    keep = AP != A[J]
    J, AP = J[keep], AP[keep]
    CF = np.array([np.where((A == ap) & (B == B[j]))[0][0] for j, ap in zip(J, AP)])
    NEWC = (AP + B[J]) % p
    OLDC = C[J]
    names_arms = [n for n, _ in THEIR_ARMS]
    for b in blocks:
        f = os.path.join(out_dir, f"{concept}_B{b:02d}.npz")
        if os.path.exists(f):
            print(f"skip {f}", flush=True)
            continue
        ctx.check()
        X = HS[:, b + 1]
        G = Geo(X.numpy(), A, p, dev)
        Xd = X.to(dev)
        n_items = len(J)
        R = {k: np.zeros((len(THEIR_ARMS), n_items), np.float32) for k in ("ld_sp", "ld_ns", "top1", "top1_orig")}
        with torch.no_grad(), st.ResidualHook(model, b) as hook:
            # check: the hook site is the hidden state used for the geometry
            t, m = batch(list(range(4)))
            hook.set(torch.as_tensor(pos[:4]), None, capture=True)
            model(input_ids=t, attention_mask=m)
            err = float((hook.captured.cpu() - X[:4]).abs().max() / X[:4].abs().max())
            # TF32 batch-size numerics give ~1e-3 (batch 4 vs 64); a wrong site gives O(1)
            assert err < 1e-2, f"hook site differs from hidden_states[b+1] (rel err {err})"
            for ai, (nm, spec) in enumerate(THEIR_ARMS):
                D = G.delta(spec, Xd[J], A[J], AP, Xd[CF])
                for s in range(0, n_items, a.batch_size):
                    r = slice(s, s + a.batch_size)
                    rows = J[r].tolist()
                    t, m = batch(rows)
                    hook.set(torch.as_tensor(pos[rows]), D[r])
                    lg = model(input_ids=t, attention_mask=m).logits
                    lg = lg[torch.arange(len(rows), device=dev), torch.as_tensor(last[rows], device=dev)].float()
                    o, n_ = torch.as_tensor(OLDC[r], device=dev), torch.as_tensor(NEWC[r], device=dev)
                    rr = torch.arange(len(rows), device=dev)
                    lsp, lns = lg[:, sp_ids], lg[:, ns_ids]
                    R["ld_sp"][ai, r] = (lsp[rr, o] - lsp[rr, n_]).cpu().numpy()
                    R["ld_ns"][ai, r] = (lns[rr, o] - lns[rr, n_]).cpu().numpy()
                    R["top1"][ai, r] = (lsp.argmax(1) == n_).float().cpu().numpy()
                    R["top1_orig"][ai, r] = (lsp.argmax(1) == o).float().cpu().numpy()
        meta = dict(setup="theirs", concept=concept, block=b, engels_layer=b + 1, n_blocks=HS.shape[1] - 1,
                    model=a.model, accuracy=acc, arms=names_arms, geometry=G.info(), n_items=int(n_items))
        save_npz(f, arms=np.array(names_arms), J=J, AP=AP, A=A[J], B=B[J], clean_ok=clean_ok[J],
                 cf_ok=clean_ok[CF], meta=json.dumps(meta), **R)
        lds = R["ld_sp"].mean(1)
        ef = lambda i: (lds[0] - lds[i]) / (lds[0] - lds[1] + 1e-9)  # noqa: E731
        print(f"[theirs {concept}] B{b} ({time.time() - ctx.t0:.0f}s) LD before {lds[0]:.2f} patch_all {lds[1]:.2f}; "
              + ", ".join(f"{n} EF {ef(i):.2f}/top1 {R['top1'][i].mean():.2f}" for i, n in enumerate(names_arms)
                          if n in ("pca5_replace", "mean_ablate", "engels", "engels_code", "circle_keep",
                                   "ours_circle", "ours_span", "meandiff"))
              + f"; probe5 R2 {G.e5['r2']:.2f}", flush=True)


# ----------------------------------------------------------------------------------------------- our setup
def run_ours(rp, model_cache, concept, blocks, seeds, probe_dir, out_dir, a, ctx):
    import src.activations as act
    orig = act.load_model
    act.load_model = lambda spec, dtype="float32", device=None: model_cache  # reuse the loaded model
    try:
        ra = types.SimpleNamespace(model=a.model, dtype="float32", out=probe_dir, batch_size=a.batch_size,
                                   max_minutes=0, grace_minutes=2, concept=concept, tf32=a.tf32)
        run = rp.Runner(ra)
    finally:
        act.load_model = orig
    dev = run.device
    shifts = [1, 2, 3] if concept == "days" else [1, 3, 6]
    print(f"[ours {concept}] probe {run.probe!r} (acc {run.probe_acc:.3f}), shifts {shifts}", flush=True)
    names_arms = ["before"] + [n for n, _ in OUR_ARMS]
    for b in blocks:
        S = None
        for seed in seeds:
            f = os.path.join(out_dir, f"{concept}_L{b:02d}_s{seed}.npz")
            if os.path.exists(f):
                print(f"skip {f}", flush=True)
                continue
            ctx.check()
            if S is None:
                S = run.layer_state(b)
            X, lp_clean, ok = S["X"], S["lp"], S["clean_ok"]
            train = st.split_by_template(run.tmpl, seed, run.n_time_templates)
            G = Geo(X[torch.as_tensor(train, device=dev)].cpu().numpy(), run.day[train], run.NC, dev)
            test = np.where(~train & ok)[0]
            if a.n_test:  # at most n_test test prompts per class (months: 18, as in the phase-2 runs)
                rng = np.random.default_rng(seed)
                test = np.sort(np.concatenate([rng.permutation(test[run.day[test] == c])[:a.n_test]
                                               for c in range(run.NC)]))
            P, K, src, tgt, cf = run.items(test, shifts)
            kp = ok[cf]
            P, K, src, tgt, cf = P[kp], K[kp], src[kp], tgt[kp], cf[kp]
            n = len(P)
            R = {k: np.zeros((len(names_arms), n), np.float32) for k in ("success", "ld", "kl_cf", "p_target")}
            rows_t = torch.as_tensor(P, device=dev)
            Xs, Xcf = X[rows_t], X[torch.as_tensor(cf, device=dev)]
            didx = run.day_ids
            with st.ResidualHook(run.model, b) as hook:
                for ai, nm in enumerate(names_arms):
                    spec = ("none", 0) if nm == "before" else dict(OUR_ARMS)[nm]
                    D = G.delta(spec, Xs, src, tgt, Xcf)
                    for s in range(0, n, a.batch_size):
                        r = slice(s, s + a.batch_size)
                        lp = run.readout_lp([run.readout_seq(i) for i in P[r]], run.day_pos[P[r]], D[r], hook)
                        lcf = lp_clean[torch.as_tensor(cf[r], device=dev)]
                        rr = torch.arange(lp.shape[0], device=dev)
                        dl = lp[:, didx]
                        sr, tg = torch.as_tensor(src[r], device=dev), torch.as_tensor(tgt[r], device=dev)
                        R["success"][ai, r] = (dl.argmax(1) == tg).float().cpu().numpy()
                        R["ld"][ai, r] = (dl[rr, sr] - dl[rr, tg]).cpu().numpy()
                        R["p_target"][ai, r] = torch.softmax(dl, 1)[rr, tg].cpu().numpy()
                        R["kl_cf"][ai, r] = (lcf.exp() * (lcf - lp)).sum(1).cpu().numpy()
            meta = dict(setup="ours", concept=concept, block=b, seed=seed, model=a.model, probe=run.probe,
                        probe_acc=run.probe_acc, arms=names_arms, geometry=G.info(), n_items=int(n), shifts=shifts)
            save_npz(f, arms=np.array(names_arms), P=P, K=K, src=src, tgt=tgt, cf=cf, meta=json.dumps(meta), **R)
            sc = R["success"].mean(1)
            best = lambda pre: max((sc[i], n_) for i, n_ in enumerate(names_arms) if n_.startswith(pre))  # noqa
            print(f"[ours {concept}] L{b} s{seed} ({time.time() - ctx.t0:.0f}s) n={n} patch_all "
                  f"{sc[1]:.2f}, mean_ablate {sc[3]:.2f}, engels@1 {sc[names_arms.index('engels@1')]:.2f}, best: "
                  + ", ".join(f"{pre} {best(pre)[0]:.2f}" for pre in ("engels@", "circle_keep", "cplane", "ours_circle",
                                                                     "ours_span", "meandiff"))
                  + f"; probe5 R2 {G.e5['r2']:.2f}", flush=True)


# ----------------------------------------------------------------------------------------------- self test
def selftest():
    rng = np.random.default_rng(0)
    p, d, n = 7, 40, 210
    y = np.repeat(np.arange(p), n // p)
    # synthetic: circle in dims 0-1 (radius 3), a class offset in dims 2-4, noise, a big mean
    X = np.zeros((n, d))
    X[:, 0], X[:, 1] = 3 * np.cos(TWO_PI * y / p), 3 * np.sin(TWO_PI * y / p)
    X[:, 2:5] = rng.normal(size=(p, 3))[y] * 2
    X += rng.normal(size=(n, d)) * 0.3 + 5.0
    G = Geo(X, y, p, "cpu")
    Xt = torch.as_tensor(X, dtype=torch.float32)
    src = y[:30]
    tgt = (src + 2) % p
    cf = np.array([np.where(y == t)[0][0] for t in tgt])
    Xs, Xcf = Xt[:30], Xt[torch.as_tensor(cf)]
    e = G.t["e5"]
    U, xbar, tq = e["U"], e["xbar"], e["tq"]
    tg = torch.as_tensor(tgt.astype(np.int64))
    ok = []
    chk = lambda name, c: ok.append((name, bool(c)))  # noqa: E731
    xs = Xs + G.delta(("engels", 1.0), Xs, src, tgt, Xcf)
    chk("engels: centred plane coord = target", torch.allclose((xs - xbar) @ U, tq[tg], atol=1e-4))
    chk("engels: off-plane = mean", torch.allclose((xs - xbar) - ((xs - xbar) @ U) @ U.T, torch.zeros_like(xs),
                                                   atol=1e-3))
    xs = Xs + G.delta(("engels_code", 1.0), Xs, src, tgt, Xcf)
    chk("engels_code: uncentred plane coord = target", torch.allclose(xs @ U, tq[tg], atol=1e-3))
    xs = Xs + G.delta(("circle_keep", 1.0), Xs, src, tgt, Xcf)
    chk("circle_keep: plane coord = target", torch.allclose((xs - xbar) @ U, tq[tg], atol=1e-4))
    Po = lambda Z: Z - (Z @ U) @ U.T  # noqa: E731
    chk("circle_keep: off-plane kept", torch.allclose(Po(xs), Po(Xs), atol=1e-3))
    chk("probe_add zero at src = tgt", float(G.delta(("probe_add", 1.0), Xs, src, src, Xcf).abs().max()) < 1e-6)
    chk("patch_all = cf", torch.allclose(Xs + G.delta(("patch_all", 0), Xs, src, tgt, Xcf), Xcf, atol=1e-5))
    xs = Xs + G.delta(("pca5_replace", 0), Xs, src, tgt, Xcf)
    C = e["C"]
    chk("pca5_replace: top-5 coords = cf", torch.allclose(xs @ C.T, Xcf @ C.T, atol=1e-3))
    chk("pca5_replace: rest kept", torch.allclose(xs - (xs @ C.T) @ C, Xs - (Xs @ C.T) @ C, atol=1e-3))
    xs = Xs + G.delta(("cplane_replace", 1.0), Xs, src, tgt, Xcf)
    cb, cc, cm = G.cbasis, G.ccenter, G.cmu
    chk("cplane_replace: plane coord = target centroid", torch.allclose((xs - xbar) @ cb.T, (cm[tg] - cc) @ cb.T,
                                                                         atol=1e-3))
    xs = Xs + G.delta(("meandiff", 1.0), Xs, src, tgt, Xcf)
    chk("meandiff", torch.allclose(xs - Xs, cm[tg] - cm[torch.as_tensor(src.astype(np.int64))], atol=1e-4))
    chk("probe R2 high on synthetic circle", G.e5["r2"] > 0.9)
    chk("probe plane = true circle plane", float((U[:2] ** 2).sum()) / 2 > 0.95)
    names, prompts, A, B, Cc, pre = engels_task("days")
    chk("days task: 49 prompts", len(prompts) == 49 and prompts[1] == "Let's do some days of the week math. Two days "
        "from Monday is" and Cc[1] == 2)
    names, prompts, A, B, Cc, pre = engels_task("months")
    chk("months task: 144 prompts", len(prompts) == 144 and pre[3].endswith("from January")
        and prompts[3] == "Let's do some calendar math. Four months from January is" and Cc[3] == 4)
    for nm, c in ok:
        print(("PASS " if c else "FAIL ") + nm)
    nf = sum(not c for _, c in ok)
    print(f"{len(ok) - nf}/{len(ok)} passed")
    return nf == 0


def model_test(model, tok, dev):
    """Real-model check: a delta from G.delta at block b makes hidden_states[b+1] at the name token equal x*."""
    names, prompts, A, B, C, pre = engels_task("days")
    rows = list(range(8))
    enc = tok([prompts[i] for i in rows], return_tensors="pt", padding=True).to(dev)
    pos = torch.tensor([len(tok(pre[i])["input_ids"]) - 1 for i in rows], device=dev)
    b = 3
    with torch.no_grad():
        hs = model(**enc, output_hidden_states=True).hidden_states[b + 1]
        x = hs[torch.arange(8, device=dev), pos].float()
        target = x.mean(0, keepdim=True).repeat(8, 1) + 1.0
        # transformers 5 records hidden_states before forward hooks edit the block output, so read the edited
        # residual where the model consumes it: the input of block b + 1
        got = {}

        def pre(module, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            got["h"] = h.detach().float().clone()
        nh = st.get_blocks(model)[b + 1].register_forward_pre_hook(pre, with_kwargs=True)
        try:
            with st.ResidualHook(model, b) as hook:
                hook.set(pos, target - x)
                model(**enc)
        finally:
            nh.remove()
        x2 = got["h"][torch.arange(8, device=dev), pos]
    err = float((x2 - target).abs().max() / target.abs().max())
    print(f"model test: replaced hidden state rel err {err:.2e}", flush=True)
    return err < 1e-3


# ----------------------------------------------------------------------------------------------- main
def parse_spec(s, n_blocks):
    """'days:0-31' / 'months:0-31:2' / 'days:4,8,12' -> (concept, [blocks])."""
    parts = s.split(":")
    con, rng = parts[0], parts[1]
    step = int(parts[2]) if len(parts) > 2 else 1
    if "-" in rng:
        lo, hi = (int(v) for v in rng.split("-"))
        bl = list(range(lo, min(hi, n_blocks - 2) + 1, step))  # last hidden state is post-norm
    else:
        bl = [int(v) for v in rng.split(",")]
    return con, bl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model-test", action="store_true", help="also run the real-model hook test (with --model)")
    ap.add_argument("--model")
    ap.add_argument("--tag", default="model")
    ap.add_argument("--theirs", nargs="*", default=[], help="concept:blocks specs for their setup")
    ap.add_argument("--ours", nargs="*", default=[], help="concept:blocks specs for our setup")
    ap.add_argument("--ours-probe-dir", nargs="*", default=[], help="concept=dir with the phase-2 probe.json")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n-test", type=int, default=0, help="max test prompts per class in our setup (0 = all)")
    ap.add_argument("--n-test-months", type=int, default=18)
    ap.add_argument("--out", default="results/engels")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--tf32", action="store_true")
    a = ap.parse_args()
    ok = selftest()
    if a.selftest and not a.model:
        sys.exit(0 if ok else 1)
    assert ok, "self test failed"
    ctx = Ctx(a)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    from src.activations import load_model
    a.model = os.path.expanduser(a.model)
    model, tok, path = load_model(a.model, "float32", dev)
    n_blocks = len(st.get_blocks(model))
    print(f"loaded {a.model} ({n_blocks} blocks) in {time.time() - ctx.t0:.0f}s on {dev}", flush=True)
    if a.model_test:
        assert model_test(model, tok, dev), "model hook test failed"
    probe_dirs = dict(s.split("=", 1) for s in a.ours_probe_dir)
    try:
        for spec in a.theirs:
            con, bl = parse_spec(spec, n_blocks)
            od = os.path.join(a.out, "theirs", a.tag)
            os.makedirs(od, exist_ok=True)
            run_theirs(model, tok, con, bl, od, a, ctx, dev)
        if a.ours:
            rp = get_runner_module()
            for spec in a.ours:
                con, bl = parse_spec(spec, n_blocks)
                od = os.path.join(a.out, "ours", a.tag)
                os.makedirs(od, exist_ok=True)
                aa = types.SimpleNamespace(**vars(a))
                aa.n_test = a.n_test_months if con == "months" else a.n_test
                # private copy of the phase-2 probe.json, so the Runner can never rewrite the original
                pd_ = os.path.join(a.out, "probes", f"{a.tag}_{con}")
                os.makedirs(pd_, exist_ok=True)
                if not os.path.exists(os.path.join(pd_, "probe.json")):
                    shutil.copy(os.path.join(os.path.expanduser(probe_dirs[con]), "probe.json"), pd_)
                with open(os.path.join(pd_, "probe.json")) as fh:
                    assert json.load(fh)["model"] == a.model, "probe.json is for another model path"
                run_ours(rp, (model, tok, path), con, bl, [int(s) for s in a.seeds.split(",")], pd_, od, aa, ctx)
    except TimeUp:
        print(f"stopped at --max-minutes {a.max_minutes} ({time.time() - ctx.t0:.0f}s); rerun to resume", flush=True)
    print(f"done in {time.time() - ctx.t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
