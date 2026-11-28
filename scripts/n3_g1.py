"""N3' gate G1 (internal design notes, not in this repo) "G1 rule FINAL"): SITE x FEATURE-TYPE interaction for SAE steering.

Gemma-2-2B, concepts days and months, prompts / template split / shifts / test items as in phase 2
(src/data.py ext420 + months720, steering.split_by_template, shifts 1,2,3, copy probe chosen by clean accuracy).
Sites (residual stream after block L, one position):
    A = concept token, block 12   B = readout token, block 20   C = concept token, block 20 (control)
Methods per site (all use the same fine alpha grid, in units of m = the mean norm of the train mean-differences
||mu_{i+k} - mu_i|| over source classes i and shifts k):
    IN   top-3 SAE features of the target class by ACTIVATION difference at the site (mean code on train prompts of the
         class minus mean code on the other train prompts); direction u_c = normalised sum of the 3 unit decoder rows;
         delta = alpha * m * u_tgt
    OUT  top-3 features of the target class by MEASURED OUTPUT EFFECT: adding the feature's unit decoder row * m at the
         site on TRAIN prompts (clean-correct, source class != c, n-sel random ones), effect = mean over prompts of the
         increase in [logit(c) - mean logit(other class tokens)]. Only a candidate set is scored (cost): the union of the
         top-cand features by activation difference and the top-cand by alignment of the unit decoder row with
         W_U[c] - mean W_U[other classes] (default 100 + 100). Same u_c / delta form as IN.
    MD   mean difference: delta = alpha * (mu_tgt - mu_src), train means at the site.
Measures per test item and alpha: success (argmax over the class tokens == target), p(target), KL(cf || steered) over the
full vocabulary at the readout position, as in phase 2. Matched 80% success (interpolated alpha) is done in
scripts/n3_g1_analyze.py with the pre-registered rule.

Output: <out>/<concept>_s<seed>_<site>.npz (+ .json with the selection) per chunk, skipped if present (resumable).

  python scripts/n3_g1.py --model $M/gemma-2-2b --sae-repo $M/gemma-scope-2b-pt-res --concepts days,months \
        --seeds 0,1,2,3,4 --sites A,B,C --out results/n3_g1 --max-minutes 26 --tf32
  python scripts/n3_g1.py --selftest      # laptop, no model
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data, steering as st  # noqa: E402
from src import sae as sae_mod  # noqa: E402

SITES = dict(A=(12, "c"), B=(20, "r"), C=(20, "c"))
METHODS = ("IN", "OUT", "MD")
ALPHAS = [0.0] + [round(0.1 * i, 2) for i in range(1, 16)] + [1.75, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0]
SHIFTS = (1, 2, 3)


# ----------------------------------------------------------------------------------------------- pure helpers
def shift_norm(mu, shifts=SHIFTS):
    """Mean norm of mu_{(i+k) % n} - mu_i over classes i and shifts k (the mean-difference norm of the test pairs)."""
    n = len(mu)
    return float(np.mean([np.linalg.norm(mu[(i + k) % n] - mu[i]) for i in range(n) for k in shifts]))


def input_diff(Z, y, c):
    """Mean SAE code on class-c prompts minus mean code on the other prompts. Z [n, m] torch, y [n] numpy."""
    yt = torch.as_tensor(y, device=Z.device)
    return Z[yt == c].mean(0) - Z[yt != c].mean(0)


def candidate_set(diff, align, n_each):
    """Union of the n_each largest entries of diff and of align (feature indices, sorted). Also the two sets."""
    a = torch.topk(diff, n_each).indices.cpu().numpy()
    b = torch.topk(align, n_each).indices.cpu().numpy()
    return np.unique(np.concatenate([a, b])), a, b


def class_dir(Wn, feats):
    v = Wn[torch.as_tensor(np.asarray(feats, dtype=np.int64), device=Wn.device)].sum(0)
    return v / v.norm().clamp_min(1e-12)


def class_score(lp, cls_ids, c):
    """log p(c) - mean log p(other classes) over the class tokens = logit(c) - mean logit(others) (same normaliser)."""
    keep = torch.ones(len(cls_ids), dtype=torch.bool, device=lp.device)
    keep[c] = False
    sel = lp[:, cls_ids]
    return sel[:, c] - sel[:, keep].mean(1)


# ----------------------------------------------------------------------------------------------- per-site run
def run_site(ctx, site, seed, a, log=print):
    """Selection (IN, OUT) + steering evaluation (IN, OUT, MD) at one site for one seed. ctx: see Real / Toy."""
    t0 = time.time()
    L, kind = SITES[site]
    dev = ctx.dev
    X = ctx.X[site]
    NC, y = ctx.NC, ctx.cls
    train = st.split_by_template(ctx.tmpl, seed, ctx.ntt)
    tr = np.where(train)[0]
    rng = np.random.default_rng(1000 + seed)
    Xtr = X[torch.as_tensor(tr, device=dev)]
    mu = torch.stack([Xtr[torch.as_tensor(y[tr] == c, device=dev)].mean(0) for c in range(NC)])
    m = shift_norm(mu.cpu().numpy(), a.shifts)
    sae = ctx.sae(L)
    Wn = torch.nn.functional.normalize(sae.W_dec.to(dev), dim=1)
    Z = sae.encode(Xtr)
    U = ctx.unembed  # [NC, d]
    base_score = {}
    sel = dict(IN={}, OUT={})
    info = dict(cand_size={}, in_feats={}, out_feats={}, out_effect={}, in_effect={}, in_diff={}, overlap={})
    ok_train = train & ctx.ok
    for c in range(NC):
        diff = input_diff(Z, y[tr], c)
        align = Wn @ (U[c] - U[[k for k in range(NC) if k != c]].mean(0))
        cand, _, _ = candidate_set(diff, align, a.cand)
        pool = np.where(ok_train & (y != c))[0]
        rows = np.sort(rng.choice(pool, min(a.n_sel, len(pool)), replace=False))
        base = class_score(ctx.lp[torch.as_tensor(rows.astype(np.int64), device=dev)], ctx.class_ids, c)
        eff = torch.zeros(len(cand), device=dev)
        pairs = [(r, j) for j in range(len(cand)) for r in rows]
        for s in range(0, len(pairs), a.sel_batch):
            ch = pairs[s:s + a.sel_batch]
            rr = np.array([p[0] for p in ch], dtype=np.int64)
            jj = np.array([p[1] for p in ch], dtype=np.int64)
            feat = torch.as_tensor(cand[jj], device=dev)
            lp = ctx.lp_rows(site, rr, m * Wn[feat])
            sc = class_score(lp, ctx.class_ids, c)
            bs = base[torch.as_tensor(np.searchsorted(rows, rr).astype(np.int64), device=dev)]
            eff.index_add_(0, torch.as_tensor(jj, device=dev), sc - bs)
        eff = eff / len(rows)
        cand_t = torch.as_tensor(cand, device=dev)
        in_f = torch.topk(diff, 3).indices.cpu().numpy()
        out_f = cand[torch.topk(eff, 3).indices.cpu().numpy()]
        pos_in = {int(f): j for j, f in enumerate(cand)}
        sel["IN"][c] = class_dir(Wn, in_f)
        sel["OUT"][c] = class_dir(Wn, out_f)
        info["cand_size"][c] = int(len(cand))
        info["in_feats"][c] = in_f.tolist()
        info["out_feats"][c] = out_f.tolist()
        info["out_effect"][c] = [round(float(eff[pos_in[int(f)]]), 4) for f in out_f]
        info["in_effect"][c] = [round(float(eff[pos_in[int(f)]]), 4) if int(f) in pos_in else None for f in in_f]
        info["in_diff"][c] = [round(float(diff[int(f)]), 4) for f in in_f]
        info["overlap"][c] = len(set(in_f.tolist()) & set(out_f.tolist()))
        del cand_t
    log(f"  [{site} s{seed}] selection done {time.time() - t0:.0f}s; overlap IN/OUT per class "
        f"{list(info['overlap'].values())}", flush=True)
    # ---- steering evaluation
    shifts = np.array(a.shifts)
    test_ok = ~train & ctx.ok
    test_idx = []
    rng_t = np.random.default_rng(5000 + seed)  # separate stream: the same test prompts at every site and method
    for c in range(NC):
        cand = np.where(test_ok & (y == c))[0]
        test_idx += (sorted(rng_t.choice(cand, a.n_test, replace=False).tolist())
                     if a.n_test and len(cand) > a.n_test else cand.tolist())
    P, K, src, tgt, cf = ctx.items(np.array(test_idx, dtype=np.int64), shifts)
    alphas = np.array(a.alphas, float)
    pushes = dict(IN=m * torch.stack([sel["IN"][c] for c in range(NC)]),
                  OUT=m * torch.stack([sel["OUT"][c] for c in range(NC)]))
    lp_cf_all = ctx.lp
    out = {}
    src_t, tgt_t = torch.as_tensor(src, device=dev), torch.as_tensor(tgt, device=dev)
    for meth in METHODS:
        succ = np.zeros((len(P), len(alphas)), np.float32)
        ptg, klv = np.zeros_like(succ), np.zeros_like(succ)
        for ai, al in enumerate(alphas):
            for s in range(0, len(P), a.batch_size):
                r = slice(s, s + a.batch_size)
                if meth == "MD":
                    D = al * (mu[tgt_t[r]] - mu[src_t[r]])
                else:
                    D = al * pushes[meth][tgt_t[r]]
                lp = ctx.lp_rows(site, P[r], D)
                sel_lp = lp[:, ctx.class_ids]
                tt = tgt_t[r]
                succ[r, ai] = (sel_lp.argmax(1) == tt).float().cpu().numpy()
                ptg[r, ai] = torch.softmax(sel_lp, 1)[torch.arange(len(tt), device=dev), tt].cpu().numpy()
                c_lp = lp_cf_all[torch.as_tensor(cf[r], device=dev)]
                klv[r, ai] = (c_lp.exp() * (c_lp - lp)).sum(1).clamp_min(0).cpu().numpy()
        out[meth] = dict(success=succ, p_target=ptg, kl_cf=klv)
        log(f"  [{site} s{seed}] {meth}: best success {succ.mean(0).max():.3f} at alpha "
            f"{alphas[succ.mean(0).argmax()]:.2f}; success@1 {succ.mean(0)[list(alphas).index(1.0)]:.3f}", flush=True)
    meta = dict(concept=ctx.concept, site=site, layer=L, kind=kind, seed=seed, m=m, probe=ctx.probe,
                probe_acc=ctx.probe_acc, n_items=int(len(P)), n_test_prompts=int(len(test_idx)), alphas=alphas.tolist(),
                cand=a.cand, n_sel=a.n_sel, selection=info, sae_file=ctx.sae_info(L), seconds=round(time.time() - t0, 1),
                train_templates=sorted(set(ctx.tmpl[train].tolist())))
    arrs = {f"{mt}__{k}": v for mt, d in out.items() for k, v in d.items()}
    return meta, dict(prompt=P, shift=K, src=src, tgt=tgt, alphas=alphas, **arrs)


# ----------------------------------------------------------------------------------------------- real model
class Real:
    def __init__(self, a):
        from src.activations import load_model
        self.a = a
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        if a.tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.model, self.tok, _ = load_model(a.model, a.dtype, self.dev)
        self.base = self.model.get_decoder() if hasattr(self.model, "get_decoder") else self.model.model
        self.head = self.model.get_output_embeddings()
        self.softcap = getattr(self.model.config, "final_logit_softcapping", None)
        self.pad = self.tok.pad_token_id
        self.saes = {}

    def sae(self, L):
        if L not in self.saes:
            self.saes[L] = sae_mod.load_sae(L, self.a.sae_width, self.a.target_l0, self.dev,
                                            os.path.expanduser(self.a.sae_repo))
        return self.saes[L][0]

    def sae_info(self, L):
        self.sae(L)
        i = self.saes[L][1]
        return dict(file=i.get("file"), d_sae=i.get("d_sae"))

    def set_concept(self, concept):
        self.concept = concept
        con = data.CONCEPTS[concept]
        self.names, self.NC = con["names"], len(con["names"])
        self.ntt = con["n_time_templates"]
        prompts, labels = data.DATASETS[con["dataset"]]()
        self.cls = np.array([l["day_idx"] for l in labels])
        self.ctxi = np.array([l["context_idx"] for l in labels])
        self.tmpl = st.template_ids(labels, con["n_time_templates"], con["n_times"])
        self.idx = {(int(d), int(c)): i for i, (d, c) in enumerate(zip(self.cls, self.ctxi))}
        ids = [self.tok(" " + d, add_special_tokens=False)["input_ids"] for d in self.names]
        assert all(len(t) == 1 for t in ids), "class names must be single tokens"
        self.class_ids = torch.tensor([t[0] for t in ids], device=self.dev)
        self.unembed = self.head.weight[self.class_ids].detach().float()
        self.prompt_ids = [self.tok(p)["input_ids"] for p in prompts]
        self.cpos = np.array([len(t) - 1 for t in self.prompt_ids])
        self.probes = con["probes"]
        self._probe(con)
        self.seqs = [t + self.probe_ids for t in self.prompt_ids]
        self.rpos = np.array([len(s) - 1 for s in self.seqs])
        self._capture()

    def _batch(self, seqs):
        T = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), T), self.pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), T), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            mask[i, :len(s)] = 1
        return ids.to(self.dev), mask.to(self.dev)

    def _logits(self, hid, pos):
        h = hid[torch.arange(hid.shape[0], device=hid.device), pos]
        lg = self.head(h).float()
        if self.softcap:
            lg = torch.tanh(lg / self.softcap) * self.softcap
        return lg

    @torch.no_grad()
    def _lp(self, seqs, hook=None, pos=None, delta=None, hidden=False):
        ids, mask = self._batch(seqs)
        last = torch.tensor([len(s) - 1 for s in seqs], device=self.dev)
        if hook is not None:
            hook.set(torch.as_tensor(pos), delta, False)
        o = self.base(input_ids=ids, attention_mask=mask, output_hidden_states=hidden)
        lp = torch.log_softmax(self._logits(o.last_hidden_state, last), -1)
        return (lp, o.hidden_states) if hidden else lp

    def _probe(self, con):
        f = os.path.join(self.a.out, f"probe_{self.concept}.json")
        if os.path.exists(f):
            with open(f) as fh:
                rec = json.load(fh)
            self.probe, self.probe_acc = rec["probe"], rec["accuracy"]
        else:
            accs = {}
            for p in self.probes:
                pid = self.tok(p, add_special_tokens=False)["input_ids"]
                pred = []
                for s in range(0, len(self.prompt_ids), self.a.batch_size):
                    sq = [t + pid for t in self.prompt_ids[s:s + self.a.batch_size]]
                    pred.append(self._lp(sq)[:, self.class_ids].argmax(1).cpu().numpy())
                accs[p] = float((np.concatenate(pred) == self.cls).mean())
            self.probe = max(self.probes, key=lambda p: accs[p])
            self.probe_acc = accs[self.probe]
            with open(f, "w") as fh:
                json.dump(dict(probe=self.probe, accuracy=self.probe_acc, all=accs), fh, indent=1)
            print(f"{self.concept}: probe accuracies {accs}; chosen {self.probe!r}", flush=True)
        self.probe_ids = self.tok(self.probe, add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def _capture(self):
        N, bs = len(self.seqs), self.a.batch_size
        d = self.model.config.hidden_size
        X = {k: torch.zeros(N, d, device=self.dev) for k in SITES}
        lps = []
        for s in range(0, N, bs):
            rows = np.arange(s, min(s + bs, N))
            lp, hs = self._lp([self.seqs[i] for i in rows], hidden=True)
            lps.append(lp)
            ar = torch.arange(len(rows), device=self.dev)
            for k, (L, kind) in SITES.items():
                pos = torch.as_tensor((self.cpos if kind == "c" else self.rpos)[rows], device=self.dev)
                X[k][s:s + len(rows)] = hs[L + 1][ar, pos].float()
        self.X, self.lp = X, torch.cat(lps)
        self.ok = (self.lp[:, self.class_ids].argmax(1).cpu().numpy() == self.cls)
        # hook-site check: the hook on block L reproduces hidden_states[L + 1] at the site position
        for k, (L, kind) in SITES.items():
            rows = np.arange(8)
            pos = (self.cpos if kind == "c" else self.rpos)[rows]
            with st.ResidualHook(self.model, L) as hk:
                hk.set(torch.as_tensor(pos), None, True)
                ids, mask = self._batch([self.seqs[i] for i in rows])
                self.base(input_ids=ids, attention_mask=mask)
                err = float((hk.captured - X[k][:8]).abs().max() / X[k][:8].abs().max())
            assert err < 1e-3, f"hook site {k} differs from hidden_states[L+1] (rel err {err})"
        print(f"{self.concept}: captured {N} prompts, clean acc {self.ok.mean():.3f}, probe acc {self.probe_acc:.3f}",
              flush=True)

    def items(self, prompt_idx, shifts):
        P = np.repeat(prompt_idx, len(shifts))
        K = np.tile(shifts, len(prompt_idx))
        src = self.cls[P]
        tgt = (src + K) % self.NC
        cf = np.array([self.idx[(int(t), int(c))] for t, c in zip(tgt, self.ctxi[P])], dtype=np.int64)
        return P, K, src, tgt, cf

    def lp_rows(self, site, rows, delta):
        """Log-probs at the readout token of prompts `rows` with `delta` [B, d] added at the site's position."""
        L, kind = SITES[site]
        pos = (self.cpos if kind == "c" else self.rpos)[rows]
        with st.ResidualHook(self.model, L) as hk:
            return self._lp([self.seqs[i] for i in rows], hk, pos, delta)


# ----------------------------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--sae-repo", default=sae_mod.GEMMA_SCOPE_REPO)
    ap.add_argument("--sae-width", default="16k")
    ap.add_argument("--target-l0", type=int, default=100)
    ap.add_argument("--concepts", default="days,months")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--sites", default="A,B,C")
    ap.add_argument("--out", default="results/n3_g1")
    ap.add_argument("--n-test", type=int, default=20, help="test prompts per class (0 = all)")
    ap.add_argument("--cand", type=int, default=100, help="candidates per criterion for the output score")
    ap.add_argument("--n-sel", type=int, default=24, help="train prompts per target class for the output score")
    ap.add_argument("--sel-batch", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    a.model = os.path.expanduser(a.model)
    a.shifts, a.alphas = list(SHIFTS), ALPHAS
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    todo = [(c, int(s), k) for c in a.concepts.split(",") for s in a.seeds.split(",") for k in a.sites.split(",")]
    fn = lambda c, s, k: os.path.join(a.out, f"{c}_s{s}_{k}.npz")  # noqa: E731
    left = [t for t in todo if not os.path.exists(fn(*t))]
    print(f"{len(todo) - len(left)} of {len(todo)} chunks exist; {len(left)} to do", flush=True)
    if not left:
        return
    rt = Real(a)
    print(f"model loaded {time.time() - t0:.0f}s", flush=True)
    longest, cur = 0.0, None
    for c, s, k in left:
        if a.max_minutes and (time.time() - t0) / 60 + longest > a.max_minutes:
            print(f"STOP at {(time.time() - t0) / 60:.1f} min; rerun to resume", flush=True)
            break
        if cur != c:
            rt.set_concept(c)
            cur = c
        t1 = time.time()
        meta, arrs = run_site(rt, k, s, a)
        tmp = fn(c, s, k)[:-4] + f".{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp, meta=json.dumps(meta), **arrs)
        os.replace(tmp, fn(c, s, k))
        with open(fn(c, s, k)[:-4] + ".json", "w") as fh:
            json.dump(meta, fh, indent=1)
        longest = max(longest, (time.time() - t1) / 60)
        print(f"{c} s{s} {k}: done in {(time.time() - t1):.0f}s (total {(time.time() - t0) / 60:.1f} min)", flush=True)
    done = sum(os.path.exists(fn(*t)) for t in todo)
    print(f"done: {done} of {len(todo)} chunks in {a.out}", flush=True)


# ----------------------------------------------------------------------------------------------- selftest
class Toy:
    """Model-free stand-in with the interface run_site needs. Class c lives in a 2-direction subspace of d=24:
    x = base_c + noise at the concept site; the 'model' reads logits = x @ R (a fixed readout). SAE: 64 features, unit
    decoder rows; feature c (c < NC) = the class-c mean direction (INPUT-selectable); feature 20+c = the readout
    direction of class c (OUTPUT-selectable) and fires on nothing."""

    def __init__(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.dev, self.NC, self.ntt, self.concept = "cpu", 5, 6, "toy"
        d, V = 24, 40
        n_per = 36
        self.cls = np.repeat(np.arange(self.NC, dtype=np.int64), n_per)
        self.ctxi = np.tile(np.arange(n_per, dtype=np.int64), self.NC)
        self.tmpl = np.tile(np.arange(n_per) // 2, self.NC)  # 18 templates; template_ids semantic: 0..5 time, 6.. plain
        self.idx = {(int(c), int(k)): i for i, (c, k) in enumerate(zip(self.cls, self.ctxi))}
        self.class_ids = torch.arange(5)
        self.R = torch.randn(d, V, generator=g) * 0.0
        Q = torch.linalg.qr(torch.randn(d, 2 * self.NC, generator=g)).Q.T  # orthonormal rows
        W, mean_dirs = Q[:self.NC], Q[self.NC:]  # class readout dirs, class mean dirs (orthogonal to the readout)
        self.R[:, :self.NC] = (W * 3).T
        self.unembed = self.R[:, :self.NC].T.clone()
        # the concept-site mean points along mean_dirs, NOT the readout direction (input != output features)
        self.mean_dirs, self.read_dirs = mean_dirs, W
        N = len(self.cls)
        self.noise = 0.3 * torch.randn(N, d, generator=g)
        self.Xc = 4 * mean_dirs[torch.as_tensor(self.cls)] + self.noise
        # site B (readout): the model moved a weak class signal onto the readout dirs (below the SAE threshold, so the
        # readout features never fire) while the old mean-dir signal is still large
        self.Xr = 1.5 * W[torch.as_tensor(self.cls)] + 8 * mean_dirs[torch.as_tensor(self.cls)] + self.noise
        self.X = dict(A=self.Xc, B=self.Xr, C=self.Xc)
        Wd = torch.nn.functional.normalize(torch.randn(64, d, generator=g), dim=1)
        Wd[:self.NC] = mean_dirs
        Wd[20:20 + self.NC] = W
        self.W_dec = Wd
        self.lp = torch.log_softmax(self._logits("B", torch.arange(N), None), -1)
        self.ok = np.ones(N, bool)
        self.probe, self.probe_acc = "toy", 1.0

    def _logits(self, site, rows, delta):
        x = self.X[site][rows].clone()
        if delta is not None:
            x = x + delta
        if site in ("A", "C"):
            # the concept-site readout is read through a mixing that ignores added readout directions: only the
            # mean-direction subspace changes the logits (= the hand-off picture for site A)
            logits = (x @ self.mean_dirs.T) @ self.read_dirs @ self.R[:, :self.NC] + 0 * x.sum(1, keepdim=True)
            return torch.cat([logits, torch.zeros(len(rows), 35)], 1)
        return x @ self.R

    def sae(self, L):
        W = self.W_dec

        class S:
            W_dec = W

            @staticmethod
            def encode(x):
                pre = x @ W.T
                return torch.relu(pre) * (pre > 2.0)
        return S

    def sae_info(self, L):
        return dict(file="toy")

    def items(self, prompt_idx, shifts):
        P = np.repeat(prompt_idx, len(shifts))
        K = np.tile(shifts, len(prompt_idx))
        src = self.cls[P]
        tgt = (src + K) % self.NC
        cf = np.array([self.idx[(int(t), int(c))] for t, c in zip(tgt, self.ctxi[P])], dtype=np.int64)
        return P, K, src, tgt, cf

    def lp_rows(self, site, rows, delta):
        return torch.log_softmax(self._logits(site, torch.as_tensor(rows), delta), -1)


def selftest():
    # helpers
    mu = np.eye(4) * 3.0
    assert abs(shift_norm(mu, (1,)) - 3 * 2 ** 0.5) < 1e-9
    Z = torch.zeros(10, 6)
    Z[:5, 2] = 1.0
    Z[5:, 4] = 1.0
    y = np.array([0] * 5 + [1] * 5)
    assert int(torch.topk(input_diff(Z, y, 0), 1).indices) == 2 and int(torch.topk(input_diff(Z, y, 1), 1).indices) == 4
    cand, a_, b_ = candidate_set(torch.arange(6.0), torch.arange(6.0).flip(0), 2)
    assert sorted(cand.tolist()) == [0, 1, 4, 5]
    Wn = torch.eye(4)
    v = class_dir(Wn, [0, 1])
    assert abs(float(v.norm()) - 1) < 1e-6 and abs(float(v[0]) - float(v[1])) < 1e-7
    lp = torch.log_softmax(torch.tensor([[2.0, 0.0, 0.0, 5.0]]), -1)
    assert abs(float(class_score(lp, torch.tensor([0, 1, 2]), 0)) - 2.0) < 1e-5
    from src import phase2_metrics as pm
    s = np.array([[0, 0.5, 0.9, 1.0]])
    assert abs(pm.interp_at_level(s, np.array([[0.0, 1.0, 2.0, 3.0]]), 0.8)[0] - 1.75) < 1e-9
    # end to end on the toy world
    class A:  # noqa: E301
        shifts, alphas = list(SHIFTS), ALPHAS
        n_test, cand, n_sel, sel_batch, batch_size = 0, 15, 8, 64, 32
    toy = Toy()
    toy.split_check = st.split_by_template(toy.tmpl, 0, 6)
    res = {}
    for site in ("A", "B"):
        meta, arr = run_site(toy, site, 0, A, log=lambda *x, **k: None)
        res[site] = {mt: arr[f"{mt}__success"].mean(0) for mt in METHODS}
        assert arr["IN__success"].shape == arr["OUT__kl_cf"].shape == (len(arr["prompt"]), len(ALPHAS))
        assert np.allclose(arr["MD__success"][:, 0], 0)  # alpha 0: clean prediction is never the target
        assert meta["selection"]["overlap"][0] is not None
    # toy truth: at A the logits read mean_dirs, so IN (decoder rows = mean dirs) works, OUT picks features that move
    # the logits there: also the mean-dir features -> same; at B the readout dirs are the features OUT finds, while
    # IN picks the top-activation-difference features (mean-dir features 0..4 fire on x=4*W only if aligned: not)
    assert res["A"]["MD"].max() >= 0.9, res["A"]["MD"].max()
    assert res["B"]["MD"].max() >= 0.9, res["B"]["MD"].max()
    assert res["B"]["OUT"].max() >= 0.9, res["B"]["OUT"].max()
    assert res["B"]["OUT"].max() > res["B"]["IN"].max() + 0.15, (res["B"]["OUT"].max(), res["B"]["IN"].max())
    assert res["A"]["IN"].max() >= res["A"]["OUT"].max() - 1e-9 or res["A"]["IN"].max() >= 0.9
    print({s: {m: round(float(v.max()), 2) for m, v in d.items()} for s, d in res.items()})
    print("n3_g1 selftest OK")


if __name__ == "__main__":
    main()
