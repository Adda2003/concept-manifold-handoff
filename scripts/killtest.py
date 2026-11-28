"""Kill test of the "where to steer" bet (internal design notes, not in this repo).

For one model and one concept (src/concepts.py):
  1. probe choice by clean accuracy; clean pass caching the residual after every block at the concept token and the
     readout (last) token (block forward hooks, so the last block is the true block output, not the final norm);
  2. hand-off finder: activation patching of the counterfactual residual into the clean run at (a) the concept token
     and (b) the readout token, every layer, on --n-finder train items -> finder.json (cached);
  3. steering at each requested layer (one file <out>/L<layer>.npz each, skipped if present, so a job stopped by
     --max-minutes resumes): B1c / B1r = mean difference (concept-token / readout-token means) added at every
     position except BOS (including the damage passage), B1cp / B1rp = the same on prompt positions only (damage
     only; success equals B1c / B1r), B2 = concept-token vector at the concept token, B3 = readout-token vector at the
     readout token, OURSP (OURS+, only at the hand-off layer) = B2 + B3 together. OURS = B3 at the hand-off layer.
     Metrics per item and alpha: success, p_target, KL(cf || steered) on the full vocabulary, push norm; per damage
     passage and alpha: NLL increase on 48 WikiText-103 tokens after the prompt.

    python scripts/killtest.py --model <PROJECT_DIR>/models/gemma-2-2b --concept colours --out results/killtest/2b/colours \
        --layers all --handoff --max-minutes 24 --tf32
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import concepts as cc  # noqa: E402
from src.steering import get_blocks  # noqa: E402

ALPHAS = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.75, 2.0,
          2.5, 3.0, 4.0, 5.0, 6.0, 8.0]
N_PASS_TOK = 48


class EditHook:
    """Forward hook on block L. edits: list of (mask [B, T] bool, vec [B, d], mode) with mode 'add' (h += vec at the
    masked positions) or 'set' (h = vec there). capture: list of position tensors [B]; the block outputs at those
    positions are stored in self.got (list of [B, d] float32)."""

    def __init__(self, block):
        self.block, self.edits, self.capture, self.got = block, [], None, []

    def __enter__(self):
        self.h = self.block.register_forward_hook(self._hook)
        return self

    def __exit__(self, *e):
        self.h.remove()

    def _hook(self, module, inputs, out):
        h = out[0] if isinstance(out, tuple) else out
        rows = torch.arange(h.shape[0], device=h.device)
        if self.capture is not None:
            self.got = [h[rows, p.to(h.device)].detach().float() for p in self.capture]
        if not self.edits:
            return None
        h = h.clone()
        T = h.shape[1]
        for mask, vec, mode in self.edits:
            m = mask[:, :T].to(h.device)[..., None]
            v = vec.to(h.device, h.dtype)[:, None, :]
            h = torch.where(m, v, h) if mode == "set" else h + m.to(h.dtype) * v
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


class KT:
    def __init__(self, a):
        from src.activations import load_model
        self.a, self.t0 = a, time.time()
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        if a.tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.model, self.tok, _ = load_model(a.model, a.dtype, self.dev)
        self.blocks = get_blocks(self.model)
        self.nL = len(self.blocks)
        self.base = self.model.get_decoder() if hasattr(self.model, "get_decoder") else self.model.model
        self.head = self.model.get_output_embeddings()
        self.softcap = getattr(self.model.config, "final_logit_softcapping", None)
        self.pad = self.tok.pad_token_id
        print(f"model loaded in {time.time() - self.t0:.0f}s, {self.nL} blocks", flush=True)
        self.build()

    # ------------------------------------------------------------------------------------------------ data
    def ids1(self, w):
        return self.tok(" " + w, add_special_tokens=False)["input_ids"]

    def build(self):
        c = cc.get(self.a.concept)
        self.kind = c["kind"]
        dropped = []
        if self.kind == "categorical":
            keep = [i for i, w in enumerate(c["labels"]) if len(self.ids1(w)) == 1]
            dropped = [w for i, w in enumerate(c["labels"]) if i not in keep]
            labels = [c["labels"][i] for i in keep]
            words = [[w] for w in labels]
        else:
            J = len(c["words"][0])
            keep = [j for j in range(J) if all(len(self.ids1(c["words"][k][j])) == 1 for k in range(2))]
            dropped = [f"{c['words'][0][j]}/{c['words'][1][j]}" for j in range(J) if j not in keep]
            labels = c["labels"]
            words = [[c["words"][k][j] for j in keep] for k in range(2)]
        self.labels, self.words, self.dropped = labels, words, dropped
        self.NC = len(labels)
        self.label_ids = torch.tensor([self.ids1(w)[0] for w in labels], device=self.dev)
        assert len(set(self.label_ids.tolist())) == self.NC, "label first tokens must differ"
        self.templates, self.probes, self.prefix = c["templates"], c["probes"], c["prefix"]
        recs = []
        for k in range(self.NC):
            for j, w in enumerate(words[k]):
                for t, tpl in enumerate(self.templates):
                    pre, post = tpl.split("{x}")
                    pre_ids = self.tok((self.prefix + pre).rstrip(" "))["input_ids"]
                    post_ids = self.tok(post, add_special_tokens=False)["input_ids"] if post else []
                    recs.append(dict(cls=k, j=j, t=t, ids=pre_ids + self.ids1(w) + post_ids, cpos=len(pre_ids)))
        self.recs = recs
        self.cls = np.array([r["cls"] for r in recs])
        self.tpl = np.array([r["t"] for r in recs])
        self.jj = np.array([r["j"] for r in recs])
        self.cpos = np.array([r["cpos"] for r in recs])
        self.index = {(r["cls"], r["j"], r["t"]): i for i, r in enumerate(recs)}
        self.train = self.tpl < cc.N_TRAIN_TEMPLATES
        print(f"{self.a.concept}: {self.NC} classes {labels}; {len(recs)} prompts; dropped (multi-token): {dropped}",
              flush=True)

    def cf_of(self, i, tgt):
        r = self.recs[i]
        j = 0 if self.kind == "categorical" else r["j"]
        return self.index[(int(tgt), j, r["t"])]

    def seq(self, i):
        return self.recs[i]["ids"] + self.probe_ids

    def batch(self, seqs):
        T = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), T), self.pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), T), dtype=torch.long)
        for b, s in enumerate(seqs):
            ids[b, :len(s)] = torch.tensor(s)
            mask[b, :len(s)] = 1
        return ids.to(self.dev), mask.to(self.dev)

    def logits_at(self, hid, pos):
        """Logits [B, V] (or [B, k, V] for pos [B, k]) from the final hidden states."""
        rows = torch.arange(hid.shape[0], device=hid.device)
        h = hid[rows, pos] if pos.dim() == 1 else hid[rows[:, None], pos]
        lg = self.head(h).float()
        if self.softcap:
            lg = torch.tanh(lg / self.softcap) * self.softcap
        return lg

    @torch.no_grad()
    def readout(self, rows, hooks=(), edits=None):
        """Full-vocab log-probs at the readout token of prompts `rows`; edits: dict hook -> list of edits."""
        seqs = [self.seq(i) for i in rows]
        ids, mask = self.batch(seqs)
        last = torch.tensor([len(s) - 1 for s in seqs], device=self.dev)
        for h in hooks:
            h.edits = (edits or {}).get(h, [])
        hid = self.base(input_ids=ids, attention_mask=mask).last_hidden_state
        for h in hooks:
            h.edits = []
        return torch.log_softmax(self.logits_at(hid, last), -1)

    def masks(self, rows, kind, T, seq_lens=None):
        """[B, T] bool: 'c' concept token, 'r' readout token, 'all' every real position but BOS, 'prompt' 1..readout."""
        m = torch.zeros(len(rows), T, dtype=torch.bool)
        for b, i in enumerate(rows):
            rp = len(self.seq(i)) - 1
            if kind == "c":
                m[b, self.cpos[i]] = True
            elif kind == "r":
                m[b, rp] = True
            elif kind == "prompt":
                m[b, 1:rp + 1] = True
            else:
                m[b, 1:(seq_lens[b] if seq_lens is not None else rp + 1)] = True
        return m

    # ------------------------------------------------------------------------------------------------ clean
    @torch.no_grad()
    def choose_probe(self):
        accs = {}
        for p in self.probes:
            self.probe_ids = self.tok(p, add_special_tokens=False)["input_ids"]
            pred = []
            for s in range(0, len(self.recs), self.a.batch_size):
                rows = list(range(s, min(s + self.a.batch_size, len(self.recs))))
                pred.append(self.readout(rows)[:, self.label_ids].argmax(1).cpu().numpy())
            accs[p] = float((np.concatenate(pred) == self.cls).mean())
        self.probe = max(self.probes, key=lambda p: accs[p])
        self.probe_ids = self.tok(self.probe, add_special_tokens=False)["input_ids"]
        self.probe_accs = accs
        self.clean_acc = accs[self.probe]
        print(f"probe accuracies {accs}; chosen {self.probe!r}", flush=True)

    @torch.no_grad()
    def clean_pass(self):
        """Residual after every block at the concept and readout tokens [N, nL, d] (CPU), clean log-probs [N, V]."""
        N, d = len(self.recs), self.model.config.hidden_size
        self.Hc = torch.zeros(N, self.nL, d)
        self.Hr = torch.zeros(N, self.nL, d)
        lps = []
        hooks = [EditHook(b) for b in self.blocks]
        for h in hooks:
            h.__enter__()
        try:
            for s in range(0, N, self.a.batch_size):
                rows = list(range(s, min(s + self.a.batch_size, N)))
                cp = torch.as_tensor(self.cpos[rows])
                rp = torch.tensor([len(self.seq(i)) - 1 for i in rows])
                for h in hooks:
                    h.capture = [cp, rp]
                lps.append(self.readout(rows).cpu())
                for L, h in enumerate(hooks):
                    self.Hc[rows, L] = h.got[0].cpu()
                    self.Hr[rows, L] = h.got[1].cpu()
        finally:
            for h in hooks:
                h.capture = None
                h.__exit__()
        self.clean_lp = torch.cat(lps)
        self.pred = self.clean_lp[:, self.label_ids.cpu()].argmax(1).numpy()
        self.ok = self.pred == self.cls
        # hook site check: the capture at block L equals output_hidden_states[L + 1] (L < last block)
        L = self.nL // 2
        ids, mask = self.batch([self.seq(i) for i in range(4)])
        hs = self.base(input_ids=ids, attention_mask=mask, output_hidden_states=True).hidden_states[L + 1]
        x = hs[torch.arange(4, device=self.dev), torch.as_tensor(self.cpos[:4], device=self.dev)].float().cpu()
        err = float((x - self.Hc[:4, L]).abs().max() / x.abs().max())
        assert err < 1e-3, f"hook capture differs from hidden_states[L+1] (rel err {err})"
        print(f"clean pass done ({time.time() - self.t0:.0f}s): acc {self.ok.mean():.3f}, hook check err {err:.1e}",
              flush=True)

    def make_items(self, split_mask, n, rng, n_tgt=2):
        """(prompt, target, counterfactual) with source and counterfactual both clean-correct."""
        out = []
        for i in np.where(split_mask & self.ok)[0]:
            others = [k for k in range(self.NC) if k != self.cls[i]]
            rng.shuffle(others)
            got = 0
            for k in others:
                cf = self.cf_of(i, k)
                if self.ok[cf]:
                    out.append((i, k, cf))
                    got += 1
                    if got == n_tgt:
                        break
        out = np.array(out, dtype=int).reshape(-1, 3)
        if len(out) > n:
            out = out[np.sort(rng.choice(len(out), n, replace=False))]
        return out

    # ------------------------------------------------------------------------------------------------ finder
    @torch.no_grad()
    def finder(self, items):
        P, tgt, cf = items[:, 0], items[:, 1], items[:, 2]
        res = dict(a=[], b=[], pa=[], pb=[])
        for L in range(self.nL):
            with EditHook(self.blocks[L]) as hk:
                for key, H, kind in (("a", self.Hc, "c"), ("b", self.Hr, "r")):
                    succ, pt = [], []
                    for s in range(0, len(P), self.a.batch_size):
                        rows = P[s:s + self.a.batch_size].tolist()
                        T = max(len(self.seq(i)) for i in rows)
                        m = self.masks(rows, kind, T)
                        lp = self.readout(rows, [hk], {hk: [(m, H[cf[s:s + self.a.batch_size], L], "set")]})
                        pr = torch.softmax(lp[:, self.label_ids], 1).cpu().numpy()
                        t = tgt[s:s + self.a.batch_size]
                        succ.append(pr.argmax(1) == t)
                        pt.append(pr[np.arange(len(t)), t])
                    res[key].append(float(np.concatenate(succ).mean()))
                    res["p" + key].append(float(np.concatenate(pt).mean()))
        a, b = np.array(res["a"]), np.array(res["b"])
        over = np.nonzero(b > a)[0]
        Lh = int(over[0]) if len(over) else None
        detected = bool(Lh is not None and Lh < self.nL - 1 and (a[:Lh] >= 0.5).any())
        n = len(P)
        res.update(L_h=Lh, detected=detected, n_items=int(n),
                   cost_forward_passes=int(2 * n + 2 * n * self.nL),
                   cost_note="2n caching runs (clean + counterfactual) + 2 patched runs per item per layer")
        print(f"finder: a {np.round(a, 2).tolist()}\n        b {np.round(b, 2).tolist()}\n"
              f"        L_h {Lh}, detected {detected}, cost {res['cost_forward_passes']} forward passes", flush=True)
        return res

    # ------------------------------------------------------------------------------------------------ steering
    def means(self, L):
        tr = self.train & self.ok
        mc = torch.stack([self.Hc[tr & (self.cls == k), L].mean(0) for k in range(self.NC)])
        mr = torch.stack([self.Hr[tr & (self.cls == k), L].mean(0) for k in range(self.NC)])
        return mc, mr

    def load_passages(self):
        path = os.path.expanduser(self.a.wikitext)
        with open(path, encoding="utf-8") as fh:
            lines = [l.strip() for l in fh if len(l.strip()) > 400 and not l.strip().startswith("=")]
        rng = np.random.default_rng(0)
        pick = rng.choice(len(lines), self.a.n_pass * 3, replace=False)
        out = []
        for p in pick:
            ids = self.tok(" " + lines[p], add_special_tokens=False)["input_ids"]
            if len(ids) >= N_PASS_TOK:
                out.append(ids[:N_PASS_TOK])
            if len(out) == self.a.n_pass:
                break
        self.passages = out
        self.nl_ids = self.tok("\n\n", add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def eval_layer(self, L, items, ditems, with_plus):
        mc, mr = self.means(L)
        mc, mr = mc.to(self.dev), mr.to(self.dev)
        P, tgt_np, cf = items[:, 0], items[:, 1], items[:, 2]
        tgt = torch.as_tensor(tgt_np, device=self.dev)
        src = torch.as_tensor(self.cls[P], device=self.dev)
        methods = dict(B1c=[("all", "c")], B1r=[("all", "r")], B2=[("c", "c")], B3=[("r", "r")])
        if with_plus:
            methods["OURSP"] = [("c", "c"), ("r", "r")]
        A = len(ALPHAS)
        out = {}
        lp_cf = self.clean_lp[torch.as_tensor(cf)].to(self.dev)
        with EditHook(self.blocks[L]) as hk:
            for name, spec in methods.items():
                succ = np.zeros((len(P), A), np.float32)
                ptg, kl = np.zeros_like(succ), np.zeros_like(succ)
                vec = {s: (mc if s == "c" else mr) for _, s in spec}
                for ai, al in enumerate(ALPHAS):
                    for s0 in range(0, len(P), self.a.batch_size):
                        r = slice(s0, s0 + self.a.batch_size)
                        rows = P[r].tolist()
                        T = max(len(self.seq(i)) for i in rows)
                        ed = [(self.masks(rows, kind, T), al * (vec[s][tgt[r]] - vec[s][src[r]]), "add")
                              for kind, s in spec]
                        lp = self.readout(rows, [hk], {hk: ed})
                        pr = torch.softmax(lp[:, self.label_ids], 1)
                        t = tgt[r]
                        succ[r, ai] = (pr.argmax(1) == t).float().cpu().numpy()
                        ptg[r, ai] = pr[torch.arange(len(rows), device=self.dev), t].cpu().numpy()
                        c = lp_cf[r]
                        kl[r, ai] = (c.exp() * (c - lp)).sum(1).cpu().numpy()
                norm = sum((vec[s][tgt] - vec[s][src]).norm(dim=1) ** 2 for _, s in spec) ** 0.5
                npos = np.array([len(self.seq(i)) - 1 if spec[0][0] == "all" else len(spec) for i in P])
                out[name] = dict(success=succ, p_target=ptg, kl_cf=kl, vnorm=norm.cpu().numpy(), npos=npos)
            # damage
            dmeth = dict(B1c=[("all", "c")], B1r=[("all", "r")], B1cp=[("prompt", "c")], B1rp=[("prompt", "r")],
                         B2=[("c", "c")], B3=[("r", "r")])
            if with_plus:
                dmeth["OURSP"] = [("c", "c"), ("r", "r")]
            DP, Dt_np = ditems[:, 0], ditems[:, 1]
            Dt = torch.as_tensor(Dt_np, device=self.dev)
            Ds = torch.as_tensor(self.cls[DP], device=self.dev)
            seqs = [self.seq(i) + [int(self.label_ids[t])] + self.nl_ids + pas
                    for i, t, pas in zip(DP, Dt_np, self.passages)]
            lens = [len(s) for s in seqs]
            start = torch.tensor([l - N_PASS_TOK for l in lens], device=self.dev)
            ids, mask = self.batch(seqs)
            T = ids.shape[1]
            pos = start[:, None] - 1 + torch.arange(N_PASS_TOK, device=self.dev)[None]
            tgt_tok = ids[torch.arange(len(seqs), device=self.dev)[:, None], pos + 1]

            def nll(ed):
                hk.edits = ed
                hid = self.base(input_ids=ids, attention_mask=mask).last_hidden_state
                hk.edits = []
                lp = torch.log_softmax(self.logits_at(hid, pos), -1)
                return -lp.gather(2, tgt_tok[..., None])[..., 0].mean(1).cpu().numpy()

            clean = nll([])
            rows = DP.tolist()
            for name, spec in dmeth.items():
                dm = np.zeros((len(seqs), A), np.float32)
                ms = {kind: self.masks(rows, kind, T, lens) for kind, _ in spec}
                for ai, al in enumerate(ALPHAS):
                    ed = [(ms[kind], al * ((mc if s == "c" else mr)[Dt] - (mc if s == "c" else mr)[Ds]), "add")
                          for kind, s in spec]
                    dm[:, ai] = nll(ed) - clean
                out.setdefault(name, {})["damage"] = dm
            out["_clean_nll"] = clean
        return out

    def run(self):
        a = self.a
        os.makedirs(a.out, exist_ok=True)
        self.choose_probe()
        self.clean_pass()
        rng = np.random.default_rng(0)
        items = self.make_items(~self.train, a.n_items, rng)
        fitems = self.make_items(self.train, a.n_finder, rng, n_tgt=1)
        ditems = items[rng.choice(len(items), a.n_pass, replace=len(items) < a.n_pass)] if len(items) else items
        meta = dict(model=a.model, concept=a.concept, kind=self.kind, labels=self.labels, words=self.words,
                    dropped=self.dropped, n_prompts=len(self.recs), probe=self.probe, probe_accs=self.probe_accs,
                    clean_acc=self.clean_acc, clean_acc_train=float(self.ok[self.train].mean()),
                    clean_acc_test=float(self.ok[~self.train].mean()), n_layers=self.nL,
                    n_items=int(len(items)), n_finder=int(len(fitems)), alphas=ALPHAS)
        with open(os.path.join(a.out, "meta.json"), "w") as fh:
            json.dump(meta, fh, indent=1)
        if self.clean_acc < 0.7 or len(items) < 10 or len(fitems) < 10:
            print(f"DROP concept: clean acc {self.clean_acc:.3f}, {len(items)} items, {len(fitems)} finder items",
                  flush=True)
            return
        ff = os.path.join(a.out, "finder.json")
        if os.path.exists(ff):
            with open(ff) as fh:
                fres = json.load(fh)
        else:
            t1 = time.time()
            fres = self.finder(fitems)
            fres["seconds"] = round(time.time() - t1, 1)
            with open(ff, "w") as fh:
                json.dump(fres, fh, indent=1)
        Lh = fres["L_h"]
        if a.layers == "all":
            layers = list(range(self.nL))
        elif a.layers.startswith("step"):  # stepK or stepK:lo:hi (layers lo..hi-1 of the every-K grid)
            k, *rng_ = [int(x) for x in a.layers[4:].split(":")]
            layers = list(range(0, self.nL, k))
            if rng_:
                layers = [L for L in layers if rng_[0] <= L < rng_[1]]
        else:
            layers = [int(x) for x in a.layers.split(",") if x != ""]
        if a.handoff and Lh is not None:
            layers = sorted(set(layers) | {Lh})
        self.load_passages()
        longest = 0.0
        for L in layers:
            fn = os.path.join(a.out, f"L{L}.npz")
            if os.path.exists(fn):
                continue
            if a.max_minutes and (time.time() - self.t0) / 60 + longest > a.max_minutes:
                print(f"STOP at {(time.time() - self.t0) / 60:.1f} min before L{L}; rerun to resume", flush=True)
                break
            t1 = time.time()
            res = self.eval_layer(L, items, ditems, with_plus=(L == Lh))
            flat = {"items": items, "ditems": ditems, "alphas": np.array(ALPHAS), "clean_nll": res.pop("_clean_nll")}
            for m, d in res.items():
                for k, v in d.items():
                    flat[f"{m}__{k}"] = v
            tmp = fn[:-4] + f".{os.getpid()}.tmp.npz"
            np.savez_compressed(tmp, **flat)
            os.replace(tmp, fn)
            longest = max(longest, (time.time() - t1) / 60)
            best = {m: float(d["success"].mean(0).max()) for m, d in res.items() if "success" in d}
            print(f"L{L}: best success {best} ({(time.time() - t1):.0f}s, total {(time.time() - self.t0) / 60:.1f}"
                  f" min)", flush=True)
        done = sum(os.path.exists(os.path.join(a.out, f"L{L}.npz")) for L in layers)
        print(f"done {done}/{len(layers)} layers in {a.out}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--concept", required=True, choices=cc.ALL_NAMES)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="all", help="all | stepK | comma list")
    ap.add_argument("--handoff", action="store_true", help="also evaluate the finder's hand-off layer")
    ap.add_argument("--n-items", type=int, default=64)
    ap.add_argument("--n-finder", type=int, default=30)
    ap.add_argument("--n-pass", type=int, default=20)
    ap.add_argument("--wikitext", default=os.path.join(os.environ.get("P4_HOME", os.path.expanduser("~/p4")), "data", "wikitext103_test.txt"))
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-minutes", type=float, default=0)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--tf32", action="store_true")
    a = ap.parse_args()
    a.model = os.path.expanduser(a.model)
    KT(a).run()


if __name__ == "__main__":
    main()
