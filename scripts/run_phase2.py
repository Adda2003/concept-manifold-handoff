"""Phase 2: calibrated steering comparison (spec: (internal design notes, not in this repo).

Steer the day-name token (residual stream after block L) from day d to d+k with several methods and strengths, read
the next-token distribution after a copy probe, and record success, collateral KL against the counterfactual prompt,
general damage on longer passages, and the distances of the steered activation from the day manifold.

    # GPU (local model + SAE folders, e.g. on PRAGYA):
    python scripts/run_phase2.py --model <PROJECT_DIR>/models/gemma-2-2b --sae-repo <PROJECT_DIR>/models/gemma-scope-2b-pt-res \
        --layer 12 --methods circle --out results/phase2/2b --max-minutes 24
    # CPU smoke test (untrained random SAE):
    python scripts/run_phase2.py --model distilgpt2 --random-sae --layer 3 --seeds 0 --n-test 4 --out <temp>

One file per (layer, method, seed): <out>/L<layer>_<method>_s<seed>.npz, skipped if it exists, so a run stopped by
--max-minutes is resumed by starting the same command again. The chosen probe is cached in <out>/probe.json.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data, phase2_metrics as pm, steering as st  # noqa: E402
from src import sae as sae_mod  # noqa: E402

PROBES = [". So today is",  # the days probes (data.CONCEPTS[concept]["probes"] is used) ". The day mentioned is", ". In other words, the day is", ". That day was a",
          ". The day of the week in that sentence is"]
CONTINUATIONS = [
    ". After that, we walked back home and made a simple dinner with rice and vegetables.",
    ". The weather was mild, and most of the shops in the old town stayed open late.",
    ". I remember it clearly because the train was delayed by almost an hour.",
    ". Everyone in the office was tired, but the project finally started to move forward.",
    ". The children played in the park while their parents talked quietly about the news.",
    ". Later that evening, the rain stopped and the sky turned a deep shade of orange.",
    ". It was one of those quiet days when nothing seems to happen at all.",
    ". My brother called to say that he had found a new apartment near the river.",
]
# months: a month name counts for the damage passages only next to a number or after a time word ("In May 1995",
# "3 May"), which drops "May" the verb and names such as "Theresa May"
MONTH_CONTEXT_WORDS = {"in", "of", "early", "late", "mid", "until", "since", "by", "from", "during", "last", "next",
                       "through", "throughout", "before", "after", "that", "each", "every"}
CAL_THRESHOLD = 0.95  # alpha* = first calibration strength whose success on train prompts reaches this


class TimeUp(Exception):
    pass


class Runner:
    def __init__(self, a):
        from src.activations import load_model
        self.a, self.t0 = a, time.time()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if getattr(a, "tf32", False):  # TF32 matmuls (faster fp32 on A100; off by default, as in phase 2)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        self.model, self.tok, self.path = load_model(a.model, a.dtype, self.device)
        self.concept = getattr(a, "concept", "days")
        con = data.CONCEPTS[self.concept]
        self.names, self.NC, self.probes = con["names"], len(con["names"]), con["probes"]
        self.n_time_templates = con["n_time_templates"]
        self.prompts, self.labels = data.DATASETS[con["dataset"]]()
        self.day = np.array([l["day_idx"] for l in self.labels])
        self.ctx = np.array([l["context_idx"] for l in self.labels])
        self.tmpl = st.template_ids(self.labels, con["n_time_templates"], con["n_times"])
        self.idx = {(int(d), int(c)): i for i, (d, c) in enumerate(zip(self.day, self.ctx))}
        day_tok = [self.tok(" " + d, add_special_tokens=False)["input_ids"] for d in self.names]
        self.day_ids = torch.tensor([t[0] for t in day_tok], device=self.device)
        assert len(set(self.day_ids.tolist())) == self.NC, "the class names must start with different tokens"
        self.day_single_token = all(len(t) == 1 for t in day_tok)
        V = self.model.get_output_embeddings().weight.shape[0]
        self.nonday = torch.ones(V, dtype=torch.bool, device=self.device)
        self.nonday[self.day_ids] = False
        self.prompt_ids = [self.tok(p)["input_ids"] for p in self.prompts]
        self.day_pos = np.array([len(t) - 1 for t in self.prompt_ids])
        self.pad = self.tok.pad_token_id
        self.cache = {}
        self._choose_probe()

    # ------------------------------------------------------------------------------------- model calls
    def elapsed_min(self):
        return (time.time() - self.t0) / 60

    def check_time(self):
        if self.a.max_minutes and self.elapsed_min() > self.a.max_minutes + self.a.grace_minutes:
            raise TimeUp

    def _batch(self, seqs, fill=None):
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), self.pad if fill is None else fill, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            mask[i, :len(s)] = 1
        return ids.to(self.device), mask.to(self.device)

    @torch.no_grad()
    def readout_lp(self, seqs, pos, delta, hook, capture=False):
        """Full-vocab log-probs at the last token of every sequence; delta [B, d] added at pos [B] (or None)."""
        ids, mask = self._batch(seqs)
        last = torch.tensor([len(s) - 1 for s in seqs], device=self.device)
        uniq, where = torch.unique(last, return_inverse=True)
        hook.set(torch.as_tensor(pos), delta, capture)
        try:
            logits = self.model(input_ids=ids, attention_mask=mask, logits_to_keep=uniq).logits
            logits = logits[torch.arange(len(seqs), device=self.device), where]
        except TypeError:  # model without logits_to_keep
            logits = self.model(input_ids=ids, attention_mask=mask).logits
            logits = logits[torch.arange(len(seqs), device=self.device), last]
        return torch.log_softmax(logits.float(), -1)

    def readout_seq(self, i):
        return self.prompt_ids[i] + self.probe_ids

    @torch.no_grad()
    def clean_lp_all(self, hook):
        """Clean log-probs at the readout of all 420 prompts (they are also the counterfactual distributions)."""
        out = []
        bs = self.a.batch_size
        for s in range(0, len(self.prompts), bs):
            rows = range(s, min(s + bs, len(self.prompts)))
            out.append(self.readout_lp([self.readout_seq(i) for i in rows], self.day_pos[list(rows)], None, hook))
        return torch.cat(out)

    def _choose_probe(self):
        f = os.path.join(self.a.out, "probe.json")
        if os.path.exists(f):
            with open(f) as fh:
                rec = json.load(fh)
            if rec["model"] == self.a.model and rec.get("concept", "days") == self.concept:
                self.probe, self.probe_acc = rec["probe"], rec["accuracy"]
                self.probe_ids = self.tok(self.probe, add_special_tokens=False)["input_ids"]
                return
        accs = {}
        with st.ResidualHook(self.model, 0) as hook:
            for p in self.probes:
                self.probe_ids = self.tok(p, add_special_tokens=False)["input_ids"]
                lp = self.clean_lp_all(hook)
                accs[p] = float((lp[:, self.day_ids].argmax(1).cpu().numpy() == self.day).mean())
        self.probe = max(self.probes, key=lambda p: accs[p])  # ties: first in list
        self.probe_acc = accs[self.probe]
        self.probe_ids = self.tok(self.probe, add_special_tokens=False)["input_ids"]
        print(f"probe accuracies {accs}; chosen {self.probe!r}" +
              ("" if self.probe_acc >= 0.9 else "  WARNING: below the 90% target"), flush=True)
        tmp = f + f".{os.getpid()}.tmp"
        with open(tmp, "w") as fh:
            json.dump(dict(model=self.a.model, concept=self.concept, probe=self.probe, accuracy=self.probe_acc, all=accs), fh, indent=1)
        os.replace(tmp, f)

    def layer_state(self, L):
        """Activations at the day token after block L and the clean readout log-probs (cached per layer)."""
        if L in self.cache:
            return self.cache[L]
        from src.activations import last_token_hidden_states
        if "acts" not in self.cache:  # [420, n_blocks + 1, d], index L + 1 = after block L
            self.cache["acts"] = last_token_hidden_states(self.model, self.tok, self.prompts, self.a.batch_size)[0]
        X = self.cache["acts"][:, L + 1].to(self.device)
        with st.ResidualHook(self.model, L) as hook:
            lp = self.clean_lp_all(hook)
            # the hook site must be the hidden state used for the activations
            self.readout_lp([self.readout_seq(i) for i in range(8)], self.day_pos[:8], None, hook, capture=True)
            err = float((hook.captured - X[:8]).abs().max() / X[:8].abs().max())
        assert err < 1e-3, f"hook site differs from hidden_states[L+1] (rel err {err})"
        clean_pred = lp[:, self.day_ids].argmax(1).cpu().numpy()
        self.cache[L] = dict(X=X, lp=lp, clean_ok=clean_pred == self.day)
        return self.cache[L]

    def sae_for(self, L, d_model):
        key = ("sae", L)
        if key not in self.cache:
            if self.a.random_sae:
                self.cache[key] = sae_mod.random_sae(d_model, seed=L, device=self.device)
            else:
                self.cache[key] = sae_mod.load_sae(L, self.a.sae_width, self.a.target_l0, self.device,
                                                           os.path.expanduser(self.a.sae_repo))
        return self.cache[key]

    # ------------------------------------------------------------------------------------- one result file
    def items(self, prompt_idx, shifts):
        P = np.repeat(prompt_idx, len(shifts))
        K = np.tile(shifts, len(prompt_idx))
        src = self.day[P]
        tgt = (src + K) % self.NC
        cf = np.array([self.idx[(int(t), int(c))] for t, c in zip(tgt, self.ctx[P])])
        return P, K, src, tgt, cf

    def eval_items(self, hook, steer, alphas, P, src, tgt, cf, S, dist=None, key=0, gdist=None):
        """Readout measures for every item and alpha. Returns dict name -> [N, A] numpy."""
        names = ["success", "p_target", "pred", "kl_cf", "kl_cf_nonday", "kl_clean", "delta_norm"]
        if dist is not None:
            names += ["offdist", "maha"]
        if gdist is not None:
            names += ["maha_global"]
        res = {k: np.zeros((len(P), len(alphas)), np.float32) for k in names}
        bs = self.a.batch_size
        H = S["X"][torch.as_tensor(P, device=self.device)]
        for ai, alpha in enumerate(alphas):
            D = steer(H, src, tgt, float(alpha), key=key)
            res["delta_norm"][:, ai] = D.norm(dim=1).cpu().numpy()
            if dist is not None:
                res["offdist"][:, ai], res["maha"][:, ai] = dist(H + D, tgt)
            if gdist is not None:
                res["maha_global"][:, ai] = gdist(H + D)
            for s in range(0, len(P), bs):
                self.check_time()
                r = slice(s, s + bs)
                lp = self.readout_lp([self.readout_seq(i) for i in P[r]], self.day_pos[P[r]], D[r], hook)
                pr, cr = (torch.as_tensor(v[r], device=self.device) for v in (P, cf))
                m = pm.readout_stats(lp, S["lp"][pr], S["lp"][cr], self.day_ids, tgt[r], self.nonday)
                for k, v in m.items():
                    res[k][r, ai] = v.cpu().numpy()
        return res

    def text_passages(self):
        """Passages with a day name from --damage-text (parquet with a "text" column, or .txt with one passage per
        line; for a parquet path a .txt with the same stem is tried too). Chosen once and cached in
        <out>/damage_passages.json, so every result file uses the same set. Returns list of dict(prefix, cont, day),
        or None for the template passages."""
        f = os.path.join(self.a.out, "damage_passages.json")
        if os.path.exists(f):
            with open(f) as fh:
                rec = json.load(fh)
            return rec["passages"] or None
        texts, src = None, "templates"
        path = os.path.expanduser(self.a.damage_text or "")
        for cand in ([path, os.path.splitext(path)[0] + ".txt"] if path else []):
            if not os.path.exists(cand):
                continue
            try:
                if cand.endswith(".parquet"):
                    import pandas as pd
                    texts = pd.read_parquet(cand)["text"].tolist()
                else:
                    with open(cand, encoding="utf-8") as fh:
                        texts = fh.read().splitlines()
                src = cand
                break
            except Exception as e:  # e.g. no parquet engine installed
                print(f"cannot read {cand}: {e!r}", flush=True)
        passages = []
        if texts:
            import re
            pat = re.compile(r" (" + "|".join(self.names) + r")\b")
            num = re.compile(r",? \d")
            cands = []
            for t in texts:
                if not t or t.lstrip().startswith("="):  # empty lines and WikiText headings
                    continue
                for m in pat.finditer(t):
                    if self.concept == "months":
                        before = t[:m.start()].split()
                        prev = before[-1].lower() if before else ""
                        if not (num.match(t, m.end()) or prev[-1:].isdigit() or prev in MONTH_CONTEXT_WORDS):
                            continue
                    pre, cont = t[max(0, m.start() - 400):m.end()], t[m.end():m.end() + 400]
                    if m.start() > 400:
                        pre = pre[pre.find(" "):]  # drop the cut first word
                    if len(pre) >= 80 and len(cont) >= 150:
                        cands.append(dict(prefix=pre.strip(), cont=cont, day=self.names.index(m[1])))
            rng = np.random.default_rng(0)
            rng.shuffle(cands)
            by_day = [[c for c in cands if c["day"] == d] for d in range(self.NC)]
            while len(passages) < self.a.n_passages and any(by_day):  # round robin over the days
                for d in range(self.NC):
                    if by_day[d] and len(passages) < self.a.n_passages:
                        passages.append(by_day[d].pop())
            src = src if passages else "templates"
        print(f"damage passages: {len(passages) or 'template'} from {src}", flush=True)
        tmp = f + f".{os.getpid()}.tmp"
        with open(tmp, "w") as fh:
            json.dump(dict(source=src, passages=passages), fh, indent=1)
        os.replace(tmp, f)
        return passages or None

    def passage_seqs(self, passages):
        """(prefix ids ending in the day token, at most 64 tokens after BOS; continuation ids, at most 48; day)."""
        bos = self.tok("")["input_ids"]
        out = []
        for p in passages:
            pre = self.tok(" " + p["prefix"], add_special_tokens=False)["input_ids"][-64:]
            if pre[-1] == int(self.day_ids[p["day"]]):  # skip passages where the day name is not a whole token
                out.append((bos + pre, self.tok(p["cont"], add_special_tokens=False)["input_ids"][:48], p["day"]))
        return out

    @torch.no_grad()
    def passage_damage(self, hook, steer, alphas, passages, shifts, gdist=None, clean_only=False):
        """Mean NLL increase on the continuation tokens (day-name tokens excluded) of passages (prefix ending in a
        day name + continuation), steering the day token. passages: list of (prefix ids, continuation ids, day).
        Returns ([n_pass, n_shift, A], clean NLL [n_pass], global Mahalanobis distance of the steered day-token
        state [n_pass, n_shift, A] or None). clean_only=True: returns (clean NLL, clean day-token activations)."""
        day_set = set(self.day_ids.tolist())
        seqs = [p + c for p, c, _ in passages]
        cont_mask = [[0] * len(p) + [int(t not in day_set) for t in c] for p, c, _ in passages]
        pos = np.array([len(p) - 1 for p, _, _ in passages])
        src = np.array([d for _, _, d in passages])
        bs = self.a.pass_batch_size
        caps = []

        def nll(rows, delta, capture=False):
            ids, mask = self._batch([seqs[r] for r in rows])
            cm, _ = self._batch([cont_mask[r] for r in rows], fill=0)
            hook.set(torch.as_tensor(pos[rows]), delta, capture)
            lp = torch.log_softmax(self.model(input_ids=ids, attention_mask=mask).logits[:, :-1].float(), -1)
            if capture:
                caps.append(hook.captured)
            tok_nll = -lp.gather(2, ids[:, 1:, None])[..., 0]
            w = cm[:, 1:].float()
            return ((tok_nll * w).sum(1) / w.sum(1).clamp_min(1)).cpu().numpy()

        rows_all = np.arange(len(seqs))
        clean = np.concatenate([nll(rows_all[s:s + bs], None, True) for s in range(0, len(seqs), bs)])
        H = torch.cat(caps)  # activation at the day token of every passage
        if clean_only:
            return clean, H
        out = np.zeros((len(seqs), len(shifts), len(alphas)), np.float32)
        gm = None if gdist is None else np.zeros_like(out)
        for ki, k in enumerate(shifts):
            tgt = (src + k) % self.NC
            for ai, alpha in enumerate(alphas):
                D = steer(H, src, tgt, float(alpha), key=1000 + k)
                if gm is not None:
                    gm[:, ki, ai] = gdist(H + D)
                for s in range(0, len(seqs), bs):
                    self.check_time()
                    r = rows_all[s:s + bs]
                    out[r, ki, ai] = nll(r, D[r]) - clean[r]
        return out, clean, gm

    def calibrate(self, hook, steer, method, train_ok, shifts, S, rng):
        """alpha* on train prompts: first CAL_GRID strength whose success reaches CAL_THRESHOLD."""
        pick = []
        for d in range(self.NC):
            cand = np.where(train_ok & (self.day == d))[0]
            pick += rng.choice(cand, min(self.a.n_cal, len(cand)), replace=False).tolist()
        P, K, src, tgt, cf = self.items(np.array(sorted(pick)), shifts)
        grid = st.CAL_GRID[method]
        res = self.eval_items(hook, steer, grid, P, src, tgt, cf, S, key=7)
        succ = res["success"].mean(0)
        hit = np.nonzero(succ >= CAL_THRESHOLD)[0]
        a_star = grid[hit[0]] if len(hit) else grid[-1]
        return float(a_star), dict(grid=grid, success=succ.round(3).tolist(), n_items=len(P), reached=bool(len(hit)))

    def run_one(self, L, method, seed, fname):
        t1 = time.time()
        a = self.a
        S = self.layer_state(L)
        X = S["X"]
        rng = np.random.default_rng(1000 + seed)
        train = st.split_by_template(self.tmpl, seed, self.n_time_templates)
        tr = np.where(train)[0]
        Xtr = X[tr].cpu().numpy().astype(np.float64)
        geom = st.DayGeometry(Xtr, self.day[tr], self.NC)
        sae_info = {}
        sae = None
        if method == "sae":
            sae, sae_info = self.sae_for(L, X.shape[1])
        steer = st.Steerer(method, geom, self.device, sae=sae, sae_train_X=Xtr, train_y=self.day[tr], seed=seed)
        dist = pm.Distances(geom, Xtr, self.day[tr], k=50, device=self.device)
        shifts = np.array(a.shifts)
        test_ok = ~train & S["clean_ok"]
        test_idx = []
        for d in range(self.NC):
            cand = np.where(test_ok & (self.day == d))[0]
            test_idx += (sorted(rng.choice(cand, a.n_test, replace=False).tolist())
                         if a.n_test and len(cand) > a.n_test else cand.tolist())
        test_idx = np.array(test_idx)
        with st.ResidualHook(self.model, L) as hook:
            if a.alphas:
                alphas, cal = np.array(a.alphas, float), dict(given=True)
            else:
                cal_steer = steer if method != "random" else st.Steerer("meandiff", geom, self.device)
                a_star, cal = self.calibrate(hook, cal_steer, "meandiff" if method == "random" else method,
                                             train & S["clean_ok"], shifts, S, rng)
                cal["alpha_star"] = a_star
                alphas = np.linspace(0, 2 * a_star, a.n_alphas)
            if getattr(a, "add_alphas", None):  # extra strengths (e.g. a fine grid round 1), merged and sorted
                alphas = np.unique(np.round(np.concatenate([alphas, a.add_alphas]), 6))
            # passages: from --damage-text if available, else test-split prompts + a neutral continuation
            tp = self.text_passages()
            if tp:
                pas, dsrc = self.passage_seqs(tp), "text"
                pidx = np.full(len(pas), -1)
            else:
                per_day = -(-a.n_passages // self.NC)
                pidx = np.concatenate([rng.choice(np.where(~train & (self.day == d))[0], per_day, replace=False)
                                       for d in range(self.NC)])
                pidx = np.sort(rng.choice(pidx, a.n_passages, replace=False))
                pas = [(self.prompt_ids[i], self.tok(CONTINUATIONS[j % len(CONTINUATIONS)],
                                                     add_special_tokens=False)["input_ids"], int(self.day[i]))
                       for j, i in enumerate(pidx)]
                dsrc = "templates"
            # global Mahalanobis: pooled clean states = train prompts (all days) + clean passage day tokens
            _, Hpass = self.passage_damage(hook, steer, alphas, pas, shifts, clean_only=True)
            gdist = pm.GlobalMaha(np.vstack([Xtr, Hpass.cpu().numpy().astype(np.float64)]), k=50,
                                  device=self.device)
            P, K, src, tgt, cf = self.items(test_idx, shifts)
            res = self.eval_items(hook, steer, alphas, P, src, tgt, cf, S, dist, gdist=gdist)
            dmg, clean_nll, dmg_gm = self.passage_damage(hook, steer, alphas, pas, shifts, gdist=gdist)
        meta = dict(model=a.model, concept=self.concept, layer=L, method=method, seed=seed, probe=self.probe, probe_acc=self.probe_acc,
                    day_single_token=self.day_single_token, alphas=alphas.tolist(), calibration=cal,
                    n_train=int(train.sum()), n_test_prompts=int(len(test_idx)),
                    n_test_clean_wrong=int((~train & ~S["clean_ok"]).sum()),
                    train_templates=sorted(set(self.tmpl[train].tolist())), geometry=geom.info(),
                    steer=steer.info, sae=sae_info, maha_k=dist.k,
                    lw_shrink=np.round(dist.shrink, 3).tolist(), maha_global_k=gdist.k,
                    maha_global_n_pool=gdist.n, maha_global_shrink=round(gdist.shrink, 3),
                    n_passages=int(len(pas)), damage_source=dsrc, seconds=round(time.time() - t1, 1), device=self.device,
                    random_sae=bool(a.random_sae), tf32=bool(getattr(a, "tf32", False)),
                    add_alphas=list(getattr(a, "add_alphas", None) or []))
        tmp = fname[:-4] + f".{os.getpid()}.tmp.npz"
        np.savez_compressed(tmp, alphas=alphas, prompt=P, shift=K, src=src, tgt=tgt, damage=dmg,
                            damage_prompt=pidx, damage_clean_nll=clean_nll, shifts=shifts,
                            damage_maha_global=dmg_gm,
                            meta=json.dumps(meta), **res)
        os.replace(tmp, fname)
        return meta, res


def parse_alpha_list(spec):
    """'0.1,0.6:1.4:0.05' -> sorted unique floats (ranges include their stop; rounded to 6 decimals)."""
    out = []
    for part in filter(None, (p.strip() for p in spec.split(","))):
        if ":" in part:
            lo, hi, step = (float(x) for x in part.split(":"))
            out += np.arange(lo, hi + step / 2, step).tolist()
        else:
            out.append(float(part))
    return sorted(set(np.round(out, 6).tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF id or local folder (kaggle:<name> also works)")
    ap.add_argument("--concept", default="days", choices=list(data.CONCEPTS))
    ap.add_argument("--sae-repo", default=sae_mod.GEMMA_SCOPE_REPO, help="HF repo id or local folder")
    ap.add_argument("--sae-width", default="16k")
    ap.add_argument("--target-l0", type=int, default=100)
    ap.add_argument("--random-sae", action="store_true", help="untrained random SAE (smoke test only)")
    ap.add_argument("--layer", default="12", help="block(s), comma-separated")
    ap.add_argument("--methods", default=",".join(st.BASE_METHODS), help=f"any of {','.join(st.METHODS)}")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--shifts", default="1,2,3", help="class shifts k (target = source + k mod n_classes)")
    ap.add_argument("--alphas", default="", help="comma-separated strengths for every method (default: calibrate)")
    ap.add_argument("--n-alphas", type=int, default=12)
    ap.add_argument("--add-alphas", default="", help="extra strengths merged into the grid: comma-separated values "
                    "and/or start:stop:step ranges (stop included), e.g. 0.6:1.4:0.05")
    ap.add_argument("--tf32", action="store_true", help="allow TF32 matmuls on the GPU (faster, ~1e-3 rel. error)")
    ap.add_argument("--n-test", type=int, default=0, help="max test prompts per day (0 = all)")
    ap.add_argument("--n-cal", type=int, default=3, help="train prompts per day for the calibration")
    ap.add_argument("--n-passages", type=int, default=50)
    ap.add_argument("--damage-text", default="", help="parquet ('text' column) or .txt with natural text for the "
                    "damage passages; unreadable or no day names: template passages")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-minutes", type=float, default=0, help="stop before this budget (0 = none)")
    ap.add_argument("--grace-minutes", type=float, default=2, help="hard stop this long after the budget")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--pass-batch-size", type=int, default=16)
    ap.add_argument("--dtype", default="float32")
    a = ap.parse_args()
    a.model = os.path.expanduser(a.model)
    a.shifts = [int(s) for s in a.shifts.split(",")]
    a.alphas = [float(s) for s in a.alphas.split(",")] if a.alphas else []
    a.add_alphas = parse_alpha_list(a.add_alphas)
    os.makedirs(a.out, exist_ok=True)
    todo = [(int(L), m, int(s)) for L in a.layer.split(",") for m in a.methods.split(",") for s in a.seeds.split(",")]
    todo = [(L, m, s, os.path.join(a.out, f"L{L}_{m}_s{s}.npz")) for L, m, s in todo]
    left = [t for t in todo if not os.path.exists(t[3])]
    print(f"{len(todo) - len(left)} of {len(todo)} result files exist; {len(left)} to do", flush=True)
    if not left:
        return
    t0 = time.time()
    run = Runner(a)
    run.t0 = t0
    print(f"model loaded, probe {run.probe!r} (clean acc {run.probe_acc:.3f}) at {run.elapsed_min():.1f} min",
          flush=True)
    longest = 0.0
    for L, m, s, fname in left:
        if os.path.exists(fname):  # another job finished it meanwhile
            continue
        if a.max_minutes and run.elapsed_min() + longest > a.max_minutes:
            print(f"STOP: {run.elapsed_min():.1f} min used, next file needs about {longest:.1f}; rerun to resume",
                  flush=True)
            break
        t1 = time.time()
        try:
            meta, res = run.run_one(L, m, s, fname)
        except TimeUp:
            print(f"STOP: time budget hit inside L{L} {m} s{s} (not written); rerun to resume", flush=True)
            break
        longest = max(longest, (time.time() - t1) / 60)
        sm = res["success"].mean(0)
        print(f"L{L} {m} s{s}: {meta['n_test_prompts']} test prompts, alpha* "
              f"{meta['calibration'].get('alpha_star')}, success by alpha {np.round(sm.astype(float), 2).tolist()}, "
              f"{(time.time() - t1) / 60:.2f} min (total {run.elapsed_min():.1f})", flush=True)
    done = sum(os.path.exists(t[3]) for t in todo)
    print(f"done: {done} of {len(todo)} result files in {a.out}", flush=True)


if __name__ == "__main__":
    main()
