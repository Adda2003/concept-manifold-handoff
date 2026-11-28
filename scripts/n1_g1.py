"""N1 gate G1 (internal design notes, not in this repo): does the cyclic geometry live at the ANSWER token, and does the
model compute on it there?  GPU part: collects answer-token activations at every block and the arithmetic patching.
All metrics and the pre-registered PASS/FAIL rules are in scripts/n1_g1_analyze.py (laptop, no model).

  python scripts/n1_g1.py --model $M/gemma-2-2b --tag gemma2b --stages g1a_days,g1a_months,arith --out results/n1_g1
  python scripts/n1_g1.py --selftest        # laptop: prompt layout checks only, no model

Stages (each writes <out>/<tag>/<stage>.npz + .json; an existing .json means the stage is skipped):
  g1a_days / g1a_months : our mention-readout prompts (prompt + probe), activations at the LAST token (the probe's
                          final word = the answer token) at every block 0..n-1 (block b = hidden_states[b+1]).
  arith                 : few-shot "N days after X is" prompts (N = 1, 2, 3; all 7 X; 16 contexts), the same
                          activations, clean accuracy, and activation patching (block L, one position): the X-token
                          residual vs the answer-token residual of a counterfactual prompt (same context and N,
                          other X) copied into the clean run; success = prediction flips to the counterfactual answer.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from src import data  # noqa: E402

PROBES = dict(days=". The day mentioned is", months=". The month mentioned is")
N_CTX = 16
SHIFTS = (1, 2, 3)
HEADERS = ["Let's do some days of the week math.", "Let's do some calendar math.",
           "Here are some weekday puzzles.", "Day of the week arithmetic."]


# ------------------------------------------------------------------------------------------------ arithmetic prompts
def dur_word(n):
    """'One day', 'Two days', ... (the interval strings of scripts/engels_reconcile.py)."""
    try:
        sys.path.insert(0, HERE)
        from engels_reconcile import DAY_INTERVALS  # their prompt builder constants; file is not modified
        return DAY_INTERVALS[n]
    except Exception:  # torch/transformers missing: identical strings
        return ["Zero days", "One day", "Two days", "Three days", "Four days", "Five days", "Six days"][n]


def build_arith(n_ctx=N_CTX, n_demo=4, seed=0):
    """Few-shot prompts "<header>\\n<demo>.\\n ... \\n<Dur> after <X> is".  Context = header + demos (fixed per context).

    Returns dict of arrays/lists: prompts, pre (prompt text up to and including the X name), ctx, X, N, ans,
    collide (the query (X, N) is one of the context's demos, so the answer could be copied; excluded downstream).
    """
    days = data.DAYS
    rng = np.random.default_rng(seed)
    ctxs = []
    for c in range(n_ctx):
        pairs = []
        while len(pairs) < n_demo:
            p = (int(rng.integers(7)), int(rng.integers(1, 7)))
            if p not in pairs:
                pairs.append(p)
        lines = [f"{dur_word(n)} after {days[x]} is {days[(x + n) % 7]}." for x, n in pairs]
        ctxs.append((HEADERS[c % len(HEADERS)] + "\n" + "\n".join(lines) + "\n", set(pairs)))
    out = dict(prompts=[], pre=[], ctx=[], X=[], N=[], ans=[], collide=[])
    for c, (head, pairs) in enumerate(ctxs):
        for x in range(7):
            for n in SHIFTS:
                pre = head + f"{dur_word(n)} after {days[x]}"
                out["prompts"].append(pre + " is")
                out["pre"].append(pre)
                out["ctx"].append(c), out["X"].append(x), out["N"].append(n), out["ans"].append((x + n) % 7)
                out["collide"].append((x, n) in pairs)
    for k in ("ctx", "X", "N", "ans", "collide"):
        out[k] = np.array(out[k])
    return out


# ------------------------------------------------------------------------------------------------ model helpers
def get_blocks(model):
    for path in ("model.layers", "transformer.h"):
        obj = model
        try:
            for name in path.split("."):
                obj = getattr(obj, name)
        except AttributeError:
            continue
        return obj
    raise AttributeError("cannot find the transformer blocks")


class Batcher:
    def __init__(self, model, tok, class_names, device):
        import torch
        self.torch, self.model, self.tok, self.dev = torch, model, tok, device
        ids = [tok(" " + d, add_special_tokens=False)["input_ids"] for d in class_names]
        self.single = all(len(t) == 1 for t in ids)
        self.cls = torch.tensor([t[0] for t in ids], device=device)
        assert len(set(self.cls.tolist())) == len(class_names), "class names must start with different tokens"
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def pad_batch(self, seqs):
        torch = self.torch
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), self.pad, dtype=torch.long)
        mask = torch.zeros((len(seqs), L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            mask[i, :len(s)] = 1
        return ids.to(self.dev), mask.to(self.dev)

    def last_logits(self, out_or_ids, mask=None, lens=None):
        torch = self.torch
        ids = out_or_ids
        last = torch.as_tensor(lens, device=self.dev) - 1
        uniq, where = torch.unique(last, return_inverse=True)
        try:
            lg = self.model(input_ids=ids, attention_mask=mask, logits_to_keep=uniq).logits
            return lg[torch.arange(len(lens), device=self.dev), where].float()
        except TypeError:
            lg = self.model(input_ids=ids, attention_mask=mask).logits
            return lg[torch.arange(len(lens), device=self.dev), last].float()

    def preds(self, logits):
        """(argmax over the class tokens, full-vocabulary argmax is a class token and equals it)."""
        sub = logits[:, self.cls].argmax(1)
        full = logits.argmax(1)
        return sub.cpu().numpy(), (full == self.cls[sub]).cpu().numpy()

    def collect(self, seqs, bs=32):
        """Last-token residual at every block [n, n_blocks, d] float32, restricted pred, full-vocab-match flag."""
        torch = self.torch
        acts, pred, full = [], [], []
        with torch.no_grad():
            for s in range(0, len(seqs), bs):
                b = seqs[s:s + bs]
                ids, mask = self.pad_batch(b)
                lens = [len(x) for x in b]
                out = self.model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
                rows = torch.arange(len(b), device=self.dev)
                last = torch.as_tensor(lens, device=self.dev) - 1
                acts.append(torch.stack([h[rows, last] for h in out.hidden_states[1:]], 1).float().cpu())
                lg = out.logits[rows, last].float()
                p, f = self.preds(lg)
                pred.append(p), full.append(f)
        return torch.cat(acts).numpy(), np.concatenate(pred), np.concatenate(full)


class PosPatch:
    """Forward hook on block L: replace the residual at position pos[b] of row b by vec[b]."""

    def __init__(self, model, layer):
        self.block = get_blocks(model)[layer]
        self.pos = self.vec = None

    def __enter__(self):
        self.h = self.block.register_forward_hook(self._hook)
        return self

    def __exit__(self, *e):
        self.h.remove()

    def _hook(self, module, inputs, out):
        import torch
        h = out[0] if isinstance(out, tuple) else out
        h = h.clone()
        rows = torch.arange(h.shape[0], device=h.device)
        h[rows, self.pos.to(h.device)] = self.vec.to(h.device, h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


def save_stage(outdir, stage, arrays, meta):
    os.makedirs(outdir, exist_ok=True)
    tmp = os.path.join(outdir, stage + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, os.path.join(outdir, stage + ".npz"))
    with open(os.path.join(outdir, stage + ".json"), "w") as f:
        json.dump(meta, f, indent=1)


def to_f16(a):
    b = a.astype(np.float16)
    assert np.isfinite(b).all(), "float16 overflow in activations"
    return b


# ------------------------------------------------------------------------------------------------ stages
def stage_g1a(B, tok, concept, tag_dir, probe, t0):
    con = data.CONCEPTS[concept]
    prompts, labels = con["build"]()
    y = np.array([l["day_idx"] for l in labels])
    ctx = np.array([l["context_idx"] for l in labels])
    probe_ids = tok(probe, add_special_tokens=False)["input_ids"]
    seqs = [tok(p)["input_ids"] + probe_ids for p in prompts]
    acts, pred, full = B.collect(seqs)
    acc = float((pred == y).mean())
    print(f"[{concept}] n={len(seqs)} probe {probe!r} clean acc {acc:.3f} (full-vocab match {full[pred == y].mean():.3f}) "
          f"{time.time() - t0:.0f}s", flush=True)
    save_stage(tag_dir, f"g1a_{concept}", dict(acts=to_f16(acts), y=y, ctx=ctx),
               dict(concept=concept, probe=probe, n=len(seqs), clean_acc=acc, n_blocks=acts.shape[1],
                    names_single_token=bool(B.single), example=prompts[0] + probe, token="last token of prompt+probe"))


def stage_arith(B, tok, tag_dir, model, t0, bs=32, seed=0):
    import torch
    A = build_arith()
    n = len(A["prompts"])
    pre_len = np.array([len(tok(p)["input_ids"]) for p in A["pre"]])
    xpos = pre_len - 1  # the X name is the last token of `pre`  # the X name is the last token of `pre`
    seqs = [tok(p)["input_ids"] for p in A["prompts"]]
    lens = np.array([len(s) for s in seqs])
    assert (lens == pre_len + 1).all(), "' is' must be exactly one token after the X name"
    xtok_ok = all(len(tok(" " + d, add_special_tokens=False)["input_ids"]) == 1 for d in data.DAYS)
    acts, pred, full = B.collect(seqs)
    ok_all = pred == A["ans"]
    valid = ~A["collide"]
    acc = float(ok_all[valid].mean())
    by_n = {int(k): float(ok_all[valid & (A["N"] == k)].mean()) for k in SHIFTS}
    print(f"[arith] n={n} valid {valid.sum()} clean acc {acc:.3f} by N {by_n}; full-vocab top-1 "
          f"{float((ok_all & full)[valid].mean()):.3f}; example: {A['prompts'][0]!r}  {time.time() - t0:.0f}s", flush=True)
    # counterfactual pairs: same context and N, other X, both valid and read correctly
    rng = np.random.default_rng(seed)
    key = {(int(c), int(x), int(k)): i for i, (c, x, k) in enumerate(zip(A["ctx"], A["X"], A["N"]))}
    P, CF = [], []
    for i in np.where(valid & ok_all)[0]:
        cands = [key[(int(A["ctx"][i]), x, int(A["N"][i]))] for x in range(7) if x != A["X"][i]]
        cands = [j for j in cands if valid[j] and ok_all[j]]
        if cands:
            P.append(i), CF.append(int(rng.choice(cands)))
    P, CF = np.array(P), np.array(CF)
    assert (lens[P] == lens[CF]).all() and (xpos[P] == xpos[CF]).all()
    n_blocks = acts.shape[1]
    layers = list(range(n_blocks))
    succ = {m: np.zeros((len(layers), len(P))) for m in ("x", "last")}
    with torch.no_grad():
        for s in range(0, len(P), bs):
            r = slice(s, s + bs)
            ids_s, mk_s = B.pad_batch([seqs[i] for i in P[r]])
            ids_c, mk_c = B.pad_batch([seqs[i] for i in CF[r]])
            ln = lens[P[r]]
            hs = model(input_ids=ids_c, attention_mask=mk_c, output_hidden_states=True).hidden_states
            rows = torch.arange(len(ln), device=B.dev)
            for li, L in enumerate(layers):
                for mode, pos in (("x", xpos[P[r]]), ("last", ln - 1)):
                    pos_t = torch.as_tensor(pos, device=B.dev)
                    with PosPatch(model, L) as hk:
                        hk.pos, hk.vec = pos_t, hs[L + 1][rows, pos_t]
                        p, _ = B.preds(B.last_logits(ids_s, mk_s, ln))
                    succ[mode][li, s:s + len(ln)] = p == A["ans"][CF[r]]
            if s == 0:
                print(f"[arith] first patch batch done {time.time() - t0:.0f}s", flush=True)
    curve = {m: [float(v) for v in succ[m].mean(1)] for m in succ}
    # also: fraction that still answers the SOURCE answer (patch had no effect)
    print("[arith] patch success by block (x-token / answer-token):", flush=True)
    for L in layers:
        print(f"  b{L}: {curve['x'][L]:.2f} / {curve['last'][L]:.2f}", flush=True)
    save_stage(tag_dir, "arith", dict(acts=to_f16(acts), ctx=A["ctx"], X=A["X"], N=A["N"], ans=A["ans"],
                                      collide=A["collide"], pred=pred, full_ok=full, P=P, CF=CF),
               dict(n=n, n_valid=int(valid.sum()), clean_acc=acc, clean_acc_by_N=by_n,
                    clean_acc_full_vocab=float((ok_all & full)[valid].mean()), n_blocks=n_blocks,
                    n_pairs=int(len(P)), patch_x=curve["x"], patch_last=curve["last"],
                    names_single_token=bool(xtok_ok), example=A["prompts"][0], n_ctx=N_CTX))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--tag", default="gemma2b")
    ap.add_argument("--stages", default="g1a_days,g1a_months,arith")
    ap.add_argument("--out", default="results/n1_g1")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--probe-days", default=PROBES["days"])
    ap.add_argument("--probe-months", default=PROBES["months"])
    ap.add_argument("--min-arith-acc", type=float, default=None,
                    help="skip everything if <out>/gemma2b/arith.json reports clean_acc >= this (Llama fallback job)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.min_arith_acc is not None:
        p = os.path.join(a.out, "gemma2b", "arith.json")
        if os.path.exists(p) and json.load(open(p))["clean_acc"] >= a.min_arith_acc:
            print("Gemma arithmetic accuracy is sufficient; Llama run not needed.")
            return
    import torch
    sys.path.insert(0, HERE)
    from src.activations import load_model
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    model, tok, path = load_model(a.model, a.dtype, dev)
    B = Batcher(model, tok, data.DAYS, dev)
    tag_dir = os.path.join(a.out, a.tag)
    print(f"loaded {path} in {time.time() - t0:.0f}s; {len(get_blocks(model))} blocks", flush=True)
    for st_ in a.stages.split(","):
        if os.path.exists(os.path.join(tag_dir, st_ + ".json")):
            print(f"skip {st_} (done)")
            continue
        if st_ == "arith":
            stage_arith(B, tok, tag_dir, model, t0, a.batch_size)
        else:
            concept = st_.split("_", 1)[1]
            B2 = Batcher(model, tok, data.CONCEPTS[concept]["names"], dev)
            stage_g1a(B2, tok, concept, tag_dir, a.probe_days if concept == "days" else a.probe_months, t0)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


def selftest():
    A = build_arith()
    n = 16 * 7 * 3
    assert len(A["prompts"]) == n and A["ctx"].max() == 15
    assert ((A["X"] + A["N"]) % 7 == A["ans"]).all()
    assert all(p.endswith(" is") and p.startswith(q) for p, q in zip(A["prompts"], A["pre"]))
    assert all(q.endswith(data.DAYS[x]) for q, x in zip(A["pre"], A["X"]))
    frac = A["collide"].mean()
    assert 0.05 < frac < 0.4, frac
    # every (ctx, N) has all 7 X, so a counterfactual pair exists unless collisions remove it
    assert A["ctx"].tolist().count(0) == 21
    print("example:\n" + A["prompts"][5])
    print(f"collision fraction {frac:.3f}; selftest OK")


if __name__ == "__main__":
    main()
