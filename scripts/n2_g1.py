"""N2 gate G1 (internal design notes, not in this repo): per-head activation patching at the answer (last) token.

For concepts days / countries / colours (Gemma-2-2B): clean prompt i (class a), counterfactual prompt cf (same template,
other class b; same length).  Hook = forward PRE-hook on layer.self_attn.o_proj (input [B, T, n_heads*head_dim]); one
QUERY head's [head_dim] slice at the last position is replaced by its value from the cf run.  LD = logit(cf answer) -
logit(clean answer) at the last token.  Normalised effect = (mean LD_patched - mean LD_clean) / (mean LD_cf - mean LD_clean)
(ratio of means over the items; per-item LDs are saved).  Window = layers L_h-6 .. L_h+1.
Runs: every single head in the window; all heads in the window jointly; top-5 / top-10 heads jointly (ranked by single
effect on all items) plus split-half versions (rank on one half, evaluate on the other); all heads of each layer.
Also: successor-head scores (Gould et al. 2023 style OV test) for every head of every layer.

  python scripts/n2_g1.py --model $M/gemma-2-2b --concepts days,countries,colours --out results/n2_g1 [--n-items 40]
  python scripts/n2_g1.py --selftest      # laptop, no model
Analysis + pre-registered rules: scripts/n2_g1_analyze.py
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

LH = dict(days=20, countries=19, colours=20)  # kill-test hand-off layers, Gemma-2-2B (results/pragya/killtest/2b/*/finder.json)
BELOW, ABOVE = 6, 1


def window(concept, nL):
    return [L for L in range(LH[concept] - BELOW, LH[concept] + ABOVE + 1) if 0 <= L < nL]


# ------------------------------------------------------------------------------------------------ patching core
class HeadPatcher:
    """Pre-hooks on o_proj of the given layers. mode 'capture': store x[row, last] ([B, H, hd]) per layer.
    mode 'patch': for head in heads[layer], x[row, last, head] = src[layer][:, head]."""

    def __init__(self, o_projs, n_heads, last):
        self.o, self.H, self.last = o_projs, n_heads, last
        self.cap, self.src, self.heads, self.mode, self.hs = {}, {}, {}, None, []

    def __enter__(self):
        for L, m in self.o.items():
            self.hs.append(m.register_forward_pre_hook(self._mk(L)))
        return self

    def __exit__(self, *e):
        for h in self.hs:
            h.remove()

    def _mk(self, L):
        def hook(module, args):
            x = args[0]
            B, T, D = x.shape
            rows = torch.arange(B, device=x.device)
            last = self.last.to(x.device)
            if self.mode == "capture":
                self.cap[L] = x[rows, last].reshape(B, self.H, D // self.H).detach().clone()
                return None
            hs = self.heads.get(L)
            if self.mode != "patch" or not hs:
                return None
            x = x.clone()
            xv = x.view(B, T, self.H, D // self.H)
            for h in hs:
                xv[rows, last, h] = self.src[L][:, h].to(x.dtype)
            return (x,) + tuple(args[1:])
        return hook


# ------------------------------------------------------------------------------------------------ successor scores
def successor_scores(Wv_g, Wo_h, Xn, Eset, succ, pred):
    """Gould-style OV test. Xn [n, d] normalised input embeddings of the n set tokens; Wv_g [hd, d]; Wo_h [d, hd];
    Eset [n, d] unembedding rows of the same tokens. Logits of the OV output over the set, M[i, j]; per row i with a
    successor: z-score of M[i, succ(i)] among j != i.  Returns (mean z of successor, mean z of predecessor,
    top-1 rate of successor among j != i)."""
    out = (Xn @ Wv_g.T) @ Wo_h.T          # [n, d]
    M = out @ Eset.T                       # [n, n]
    n = M.shape[0]
    zs, zp, top, cnt = [], [], 0, 0
    for i in range(n):
        idx = [j for j in range(n) if j != i]
        v = M[i, idx]
        mu, sd = v.mean(), v.std() + 1e-9
        if succ[i] is not None:
            zs.append(float((M[i, succ[i]] - mu) / sd))
            top += int(idx[int(torch.argmax(v))] == succ[i])
            cnt += 1
        if pred[i] is not None:
            zp.append(float((M[i, pred[i]] - mu) / sd))
    return float(np.mean(zs)), float(np.mean(zp)), top / max(cnt, 1)


def ordinal_sets(tok):
    from src.data import DAYS, MONTHS
    nums = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
    out = {}
    for name, words, cyc in (("days", DAYS, True), ("months", MONTHS, True), ("numbers", nums, False)):
        ids = [tok(" " + w, add_special_tokens=False)["input_ids"] for w in words]
        if any(len(i) != 1 for i in ids):
            continue
        n = len(words)
        succ = [((i + 1) % n if cyc else (i + 1 if i + 1 < n else None)) for i in range(n)]
        pred = [((i - 1) % n if cyc else (i - 1 if i > 0 else None)) for i in range(n)]
        out[name] = ([i[0] for i in ids], succ, pred)
    return out


@torch.no_grad()
def all_head_successor(model, tok, blocks, nH, nKV, hd, gemma_norm=True):
    """Per set: array [nL, nH, 3] = (successor z, predecessor z, successor top-1 rate). Input = RMS-normalised token
    embedding * (1 + input_layernorm weight) of that layer; output through the (tied) unembedding, no final norm."""
    emb = model.get_input_embeddings().weight.float()
    head = model.get_output_embeddings().weight.float()
    sets = ordinal_sets(tok)
    nL = len(blocks)
    res = {nm: np.zeros((nL, nH, 3), np.float32) for nm in sets}
    for L, b in enumerate(blocks):
        w = (1.0 + b.input_layernorm.weight.float()) if gemma_norm else b.input_layernorm.weight.float()
        Wv = b.self_attn.v_proj.weight.float().cpu()
        Wo = b.self_attn.o_proj.weight.float().cpu()
        for nm, (ids, succ, pred) in sets.items():
            x = emb[ids]
            x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
            x, E = x.cpu(), head[ids].cpu()
            for h in range(nH):
                g = h // (nH // nKV)
                res[nm][L, h] = successor_scores(Wv[g * hd:(g + 1) * hd], Wo[:, h * hd:(h + 1) * hd], x, E, succ, pred)
    return res


# ------------------------------------------------------------------------------------------------ GPU driver
def run_concept(kt, concept, a, out_dir):
    fn = os.path.join(out_dir, f"{concept}.npz")
    if os.path.exists(fn):
        print(f"{concept}: done already", flush=True)
        return
    kt.a.concept = concept
    kt.build()
    kt.choose_probe()
    kt.clean_pass()
    rng = np.random.default_rng(1)
    items = kt.make_items(np.ones(len(kt.recs), bool), a.n_items, rng, n_tgt=1)
    n = len(items)
    P, tgt, cf = items[:, 0], items[:, 1], items[:, 2]
    seqs_c = [kt.seq(i) for i in P]
    seqs_f = [kt.seq(i) for i in cf]
    assert all(len(x) == len(y) for x, y in zip(seqs_c, seqs_f)), "clean and cf prompts differ in length"
    ids_c, mask_c = kt.batch(seqs_c)
    ids_f, mask_f = kt.batch(seqs_f)
    last = torch.tensor([len(s) - 1 for s in seqs_c], device=kt.dev)
    lab = kt.label_ids
    a_tok = lab[torch.as_tensor(kt.cls[P], device=kt.dev)]  # clean answer token
    b_tok = lab[torch.as_tensor(tgt, device=kt.dev)]        # cf answer token
    layers = window(concept, kt.nL)
    cfg = kt.model.config
    nH, hd = cfg.num_attention_heads, getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    o = {L: kt.blocks[L].self_attn.o_proj for L in layers}

    def ld_of(ids, mask):
        hid = kt.base(input_ids=ids, attention_mask=mask).last_hidden_state
        lg = kt.logits_at(hid, last)
        rows = torch.arange(n, device=kt.dev)
        return (lg[rows, b_tok] - lg[rows, a_tok]).float().cpu().numpy()

    with torch.no_grad(), HeadPatcher(o, nH, last) as hp:
        hp.mode = "capture"
        ld_cf = ld_of(ids_f, mask_f)
        src = {L: hp.cap[L].clone() for L in layers}
        hp.mode = None
        ld_clean = ld_of(ids_c, mask_c)
        hp.src, hp.mode, hp.heads = src, "patch", {}
        assert np.allclose(ld_of(ids_c, mask_c), ld_clean, atol=1e-3), "empty patch changed LD"

        def patched(hlist):
            hp.heads = {}
            for (L, h) in hlist:
                hp.heads.setdefault(L, []).append(h)
            return ld_of(ids_c, mask_c)

        t0 = time.time()
        W = len(layers)
        single = np.zeros((n, W, nH), np.float32)
        for wi, L in enumerate(layers):
            for h in range(nH):
                single[:, wi, h] = patched([(L, h)])
        print(f"{concept}: singles done {time.time() - t0:.0f}s", flush=True)
        joint_all = patched([(L, h) for L in layers for h in range(nH)])
        per_layer = np.stack([patched([(L, h) for h in range(nH)]) for L in layers], 1)  # [n, W]
        den = ld_cf.mean() - ld_clean.mean()
        eff = (single.mean(0) - ld_clean.mean()) / den  # [W, nH]
        flat = [(layers[k // nH], int(k % nH)) for k in np.argsort(-eff.ravel())]
        joint = {"top5": patched(flat[:5]), "top10": patched(flat[:10])}
        halves = {}  # rank on one half of the items (even / odd), evaluate the joint patch on the other half
        for name, sel in (("A", np.arange(n) % 2 == 0), ("B", np.arange(n) % 2 == 1)):
            d2 = ld_cf[sel].mean() - ld_clean[sel].mean()
            e2 = (single[sel].mean(0) - ld_clean[sel].mean()) / d2
            fl2 = [(layers[k // nH], int(k % nH)) for k in np.argsort(-e2.ravel())]
            halves[name] = (fl2[:5], patched(fl2[:5]))
    np.savez_compressed(fn, items=items, layers=np.array(layers), ld_clean=ld_clean, ld_cf=ld_cf, single=single,
                        joint_all=joint_all, per_layer=per_layer, joint_top5=joint["top5"], joint_top10=joint["top10"],
                        top_heads=np.array(flat[:20]), halfA_heads=np.array(halves["A"][0]),
                        halfA_joint=halves["A"][1], halfB_heads=np.array(halves["B"][0]), halfB_joint=halves["B"][1],
                        n_heads=nH, head_dim=hd)
    meta = dict(concept=concept, probe=kt.probe, clean_acc=kt.clean_acc, n_items=int(n), layers=layers, L_h=LH[concept],
                n_heads=nH, head_dim=hd, mean_ld_clean=float(ld_clean.mean()), mean_ld_cf=float(ld_cf.mean()),
                joint_all=float((joint_all.mean() - ld_clean.mean()) / den),
                joint_top5=float((joint["top5"].mean() - ld_clean.mean()) / den),
                top10=[[int(L), int(h), float(eff[layers.index(L), h])] for L, h in flat[:10]])
    with open(os.path.join(out_dir, f"{concept}.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"{concept}: {json.dumps(meta)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--concepts", default="days,countries,colours")
    ap.add_argument("--out", default="results/n2_g1")
    ap.add_argument("--tag", default="gemma2b")
    ap.add_argument("--n-items", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--no-successor", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    from scripts.killtest import KT
    a.model = os.path.expanduser(a.model)
    out_dir = os.path.join(a.out, a.tag)
    os.makedirs(out_dir, exist_ok=True)
    a.concept = a.concepts.split(",")[0]
    kt = KT(a)
    cfg = kt.model.config
    if not a.no_successor and not os.path.exists(os.path.join(out_dir, "successor.npz")):
        hd = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
        res = all_head_successor(kt.model, kt.tok, kt.blocks, cfg.num_attention_heads, cfg.num_key_value_heads, hd)
        np.savez_compressed(os.path.join(out_dir, "successor.npz"), **res)
        print("successor scores done", list(res), flush=True)
    for c in a.concepts.split(","):
        run_concept(kt, c, a, out_dir)


# ------------------------------------------------------------------------------------------------ selftest
def selftest():
    torch.manual_seed(0)
    B, T, H, hd = 3, 5, 4, 6

    class Att(torch.nn.Module):
        def __init__(s):
            super().__init__()
            s.o_proj = torch.nn.Linear(H * hd, 8, bias=False)

    layers = {0: Att(), 1: Att()}
    last = torch.tensor([4, 3, 2])
    x = torch.randn(B, T, H * hd)
    with HeadPatcher({L: m.o_proj for L, m in layers.items()}, H, last) as hp:
        hp.mode = "capture"
        for L, m in layers.items():
            m.o_proj(x + L)
        assert hp.cap[0].shape == (B, H, hd)
        assert torch.allclose(hp.cap[1][1, 2], (x + 1)[1, 3].view(H, hd)[2])
        src = {L: torch.randn(B, H, hd) for L in layers}
        hp.src, hp.mode, hp.heads = src, "patch", {0: [2]}
        y = layers[0].o_proj(x)
        xp = x.clone()
        xp.view(B, T, H, hd)[torch.arange(B), last, 2] = src[0][:, 2]
        assert torch.allclose(y, layers[0].o_proj(xp), atol=1e-6)
        assert not torch.allclose(y, x @ layers[0].o_proj.weight.T)
        assert torch.allclose(layers[1].o_proj(x), x @ layers[1].o_proj.weight.T)  # layer 1 unpatched
        hp.heads = {}
        assert torch.allclose(layers[0].o_proj(x), x @ layers[0].o_proj.weight.T)
    # successor scores: an OV map taking token i to token i+1 scores high; the identity map does not
    n, d = 7, 16
    E = torch.randn(n, d)
    X = E.clone()
    succ = [(i + 1) % n for i in range(n)]
    pred = [(i - 1) % n for i in range(n)]
    Wfull = torch.linalg.lstsq(X, E[succ]).solution.T  # X Wfull^T ~ E[succ]
    z_s, z_p, top = successor_scores(torch.eye(d), Wfull, X, E, succ, pred)
    assert z_s > 1.5 and top > 0.8 and z_s > z_p, (z_s, z_p, top)
    z_s2, _, _ = successor_scores(torch.eye(d), torch.eye(d), X, E, succ, pred)
    assert z_s2 < z_s
    assert window("days", 26) == list(range(14, 22)) and window("countries", 26) == list(range(13, 21))
    print("n2_g1 selftest OK")


if __name__ == "__main__":
    main()
