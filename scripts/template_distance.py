"""Template-distance control for the hand-off layer (internal design notes, not in this repo).

Is the hand-off layer (the block after which the readout no longer reads the concept token, see diag_layer.py) a
property of the model or of how far the concept token sits from the readout token? Same carrier sentence, but a
neutral filler clause (no day / month / number words) is inserted between the concept word and the readout probe:
    "<carrier ending in the concept word><filler>. The day mentioned is"
Bins are named by the target filler length in tokens (0 = the usual template; realised lengths and distances are
recorded per model). For every bin and EVERY block L: activation patching (counterfactual -> clean, same context,
other concept word) at the concept token / the last (readout) token / all tokens after the concept token.
Hand-off layer = first L where last-token patching beats concept-token patching; drop layer = first L where
concept-token patching < 0.5. In the first and the last bin also mean-difference steering (alpha 2) at the concept
token and at the last token, in blocks hand-off-3 .. hand-off+3.

    python scripts/template_distance.py run --model <PROJECT_DIR>/models/gemma-2-2b --concept days --out results/td/2b_days.json
    python scripts/template_distance.py analyze results/td/*.json        (CPU, laptop)
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

FILLER = [", and the old harbor was quiet", " while the boats rocked gently on the water",
          ", and nobody in the crowd said very much", " as the cold wind blew across the empty field",
          ", and the dog slept under the wooden table", " while the children drew pictures of green hills",
          ", and a small bird sat on the roof of the barn", " as the river kept flowing past the stone bridge",
          ", and the baker carried warm bread to the corner shop", " while an old man read a book by the window",
          ", and the tall trees along the road moved slowly in the breeze",
          " as a quiet train passed through the valley below the hills"]
BINS = [0, 4, 12, 28, 60]
EVAL_CTX = [0, 17, 30, 44, 52, 59]  # contexts of the 60 (48 time-slot ones + 12 plain)
FIT_CTX = [5, 22, 35, 47, 55, 57]   # disjoint contexts used only to fit the class means for steering
SHIFTS = dict(days=[1, 2, 3], months=[1, 3, 6])


def main_run(a):
    import importlib.util
    import torch
    from src import data, steering as st
    from src.activations import load_model
    spec = importlib.util.spec_from_file_location("diag_layer", os.path.join(HERE, "diag_layer.py"))
    dl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dl)
    t0 = time.time()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok, _ = load_model(os.path.expanduser(a.model), a.dtype, dev)
    con = data.CONCEPTS[a.concept]
    names, NC = con["names"], len(con["names"])
    prompts, labels = con["build"]()
    day = np.array([l["day_idx"] for l in labels])
    ctx = np.array([l["context_idx"] for l in labels])
    idx = {(int(d), int(c)): i for i, (d, c) in enumerate(zip(day, ctx))}
    class_ids = torch.tensor([tok(" " + n, add_special_tokens=False)["input_ids"][0] for n in names], device=dev)
    assert len(set(class_ids.tolist())) == NC
    carrier = [tok(p)["input_ids"] for p in prompts]  # with BOS; ends with the concept word
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    nb = len(st.get_blocks(model))
    layers = list(range(nb - 1))  # the last block's output is post-final-norm in hidden_states: skip it
    shifts = SHIFTS[a.concept]
    probes = con["probes"][:2] if a.concept == "months" else [". The day mentioned is", con["probes"][-1]]
    print(f"loaded {a.model} in {time.time() - t0:.0f}s, {nb} blocks, concept {a.concept}", flush=True)

    def batch(seqs):
        T = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), T), pad, dtype=torch.long)
        m = torch.zeros((len(seqs), T), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            m[i, :len(s)] = 1
        return ids.to(dev), m.to(dev)

    @torch.no_grad()
    def probs(seqs):
        ids, m = batch(seqs)
        last = torch.tensor([len(s) - 1 for s in seqs], device=dev)
        lg = model(input_ids=ids, attention_mask=m).logits[torch.arange(len(seqs), device=dev), last]
        return torch.softmax(lg[:, class_ids].float(), 1).cpu().numpy()

    def make_filler(n):
        s, k = "", 0
        while n > 0 and len(tok(s, add_special_tokens=False)["input_ids"]) < n:
            s += FILLER[k % len(FILLER)]
            k += 1
        return s

    def build(n, probe):
        fl = tok(make_filler(n), add_special_tokens=False)["input_ids"] if n > 0 else []
        pr = tok(probe, add_special_tokens=False)["input_ids"]
        seqs = [c + fl + pr for c in carrier]
        cpos = np.array([len(c) - 1 for c in carrier])
        return seqs, cpos, len(fl), len(pr)

    def clean_acc(seqs, rows, bs):
        pred = np.concatenate([probs([seqs[i] for i in rows[s:s + bs]]).argmax(1) for s in range(0, len(rows), bs)])
        return pred

    bs = a.batch_size
    ev = np.array([idx[(d, c)] for c in EVAL_CTX for d in range(NC)])
    fit = np.array([idx[(d, c)] for c in FIT_CTX for d in range(NC)])
    # probe: the better of the candidates on bin 0 (eval prompts)
    best = None
    for p in probes:
        seqs, _, _, _ = build(0, p)
        acc = float((clean_acc(seqs, ev, bs) == day[ev]).mean())
        print(f"probe {p!r}: clean acc {acc:.3f}", flush=True)
        if best is None or acc > best[1]:
            best = (p, acc)
    probe = best[0]
    res = dict(model=a.model, concept=a.concept, dtype=a.dtype, probe=probe, n_blocks=nb, layers=layers,
               shifts=shifts, bins={})
    out_bins = BINS if not a.bins else [int(x) for x in a.bins.split(",")]
    for nb_ in out_bins:
        seqs, cpos, nfill, nprobe = build(nb_, probe)
        lens = np.array([len(s) for s in seqs])
        pred = clean_acc(seqs, ev, bs)
        ok_ev = np.zeros(len(prompts), bool)
        ok_ev[ev] = pred == day[ev]
        acc = float(ok_ev[ev].mean())
        dist = int(lens[ev[0]] - 1 - cpos[ev[0]])
        print(f"== bin {nb_}: filler {nfill} tokens, probe {nprobe}, distance concept->readout {dist}, "
              f"clean acc {acc:.3f}  ({time.time() - t0:.0f}s)", flush=True)
        # items
        P = np.repeat(np.where(ok_ev)[0], len(shifts))
        K = np.tile(shifts, ok_ev.sum())
        tgt = (day[P] + K) % NC
        cf = np.array([idx[(int(t), int(c))] for t, c in zip(tgt, ctx[P])])
        keep = ok_ev[cf] & (lens[P] == lens[cf]) & (cpos[P] == cpos[cf])
        P, K, tgt, cf = P[keep], K[keep], tgt[keep], cf[keep]
        rec = dict(filler_tokens=nfill, probe_tokens=nprobe, distance=dist, clean_acc=acc, n_items=int(len(P)),
                   patch={m: [] for m in ("concept", "last", "after")}, meandiff={})
        # hidden states of the eval prompts after every block, CPU fp32 [n_prompts, Tmax, d]
        Tm = int(lens[ev].max())
        d_model = model.config.hidden_size
        HS = {L: torch.zeros(len(prompts), Tm, d_model) for L in layers}
        with torch.no_grad():
            for s in range(0, len(ev), bs):
                r = ev[s:s + bs]
                ids, m = batch([seqs[i] for i in r])
                hs = model(input_ids=ids, attention_mask=m, output_hidden_states=True).hidden_states
                for L in layers:
                    HS[L][r, :ids.shape[1]] = hs[L + 1].float().cpu()
        T = torch.arange(Tm)
        with torch.no_grad():
            for L in layers:
                row = {}
                for mode in ("concept", "last", "after"):
                    succ = []
                    with dl.PatchHook(model, L) as hk:
                        for s in range(0, len(P), bs):
                            r = slice(s, s + bs)
                            c0 = torch.as_tensor(cpos[P[r]])[:, None]
                            Ln = torch.as_tensor(lens[P[r]])[:, None]
                            mk = {"concept": T[None] == c0, "last": T[None] == Ln - 1,
                                  "after": (T[None] > c0) & (T[None] < Ln)}[mode]
                            hk.mask, hk.src = mk, HS[L][cf[r]]
                            succ.append(probs([seqs[i] for i in P[r]]).argmax(1) == tgt[r])
                    rec["patch"][mode].append(float(np.concatenate(succ).mean()))
                if L % 4 == 0:
                    print(f"  L{L}: concept {rec['patch']['concept'][-1]:.2f} last {rec['patch']['last'][-1]:.2f} "
                          f"after {rec['patch']['after'][-1]:.2f}", flush=True)
        c, l_ = np.array(rec["patch"]["concept"]), np.array(rec["patch"]["last"])
        hand = next((L for L in layers if l_[L] > c[L]), None)
        drop = next((L for L in layers if c[L] < 0.5), None)
        rec.update(handoff=hand, drop=drop)
        print(f"  bin {nb_}: hand-off {hand}, concept<0.5 at {drop}  ({time.time() - t0:.0f}s)", flush=True)
        # steering in the first and last bin
        if nb_ in (out_bins[0], out_bins[-1]) and hand is not None and not a.no_md:
            Hf = {}
            with torch.no_grad():
                for s in range(0, len(fit), bs):
                    r = fit[s:s + bs]
                    ids, m = batch([seqs[i] for i in r])
                    hs = model(input_ids=ids, attention_mask=m, output_hidden_states=True).hidden_states
                    ar = torch.arange(len(r))
                    for L in range(max(0, hand - 3), min(len(layers), hand + 4)):
                        for site, pos in (("concept", cpos[r]), ("last", lens[r] - 1)):
                            Hf.setdefault((L, site), []).append(hs[L + 1][ar.to(dev), torch.as_tensor(pos).to(dev)].float().cpu())
            alpha = a.alpha
            with torch.no_grad():
                for L in range(max(0, hand - 3), min(len(layers), hand + 4)):
                    out = {}
                    for site in ("concept", "last"):
                        H = torch.cat(Hf[(L, site)])
                        cl = day[fit]
                        mu = torch.stack([H[torch.as_tensor(cl == k)].mean(0) for k in range(NC)]).to(dev)
                        succ = []
                        with st.ResidualHook(model, L) as hook:
                            for s in range(0, len(P), bs):
                                rows = P[s:s + bs]
                                pos = cpos[rows] if site == "concept" else lens[rows] - 1
                                D = alpha * (mu[tgt[s:s + bs]] - mu[day[rows]])
                                hook.set(torch.as_tensor(pos), D)
                                succ.append(probs([seqs[i] for i in rows]).argmax(1) == tgt[s:s + bs])
                        out[site] = float(np.concatenate(succ).mean())
                    rec["meandiff"][str(L)] = out
                    print(f"  meandiff a={alpha} L{L}: concept {out['concept']:.2f} last {out['last']:.2f}", flush=True)
        res["bins"][str(nb_)] = rec
        del HS
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    print(f"wrote {a.out} in {time.time() - t0:.0f}s", flush=True)


def analyze(files):
    rows = []
    print("| model | concept | filler | distance | clean acc | n items | hand-off L | concept<0.5 at L | n blocks |")
    print("|---|---|---|---|---|---|---|---|---|")
    summ = {}
    for f in sorted(files):
        r = json.load(open(f))
        name = os.path.basename(r["model"].rstrip("/"))
        hs = []
        for b, rec in r["bins"].items():
            print(f"| {name} | {r['concept']} | {rec['filler_tokens']} | {rec['distance']} | {rec['clean_acc']:.2f} | "
                  f"{rec['n_items']} | {rec['handoff']} | {rec['drop']} | {r['n_blocks']} |")
            hs.append((rec["distance"], rec["handoff"], rec["drop"], rec["clean_acc"]))
        summ[(name, r["concept"])] = hs
    print("\nVerdict per model x concept (shift of the hand-off layer across bins; pre-registered rule in notes):")
    for k, hs in summ.items():
        hh = [h[1] for h in hs if h[1] is not None and h[3] >= 0.7]
        dd = [h[2] for h in hs if h[2] is not None and h[3] >= 0.7]
        if len(hh) < 2:
            print(k, "too few valid bins")
            continue
        dist = [h[0] for h in hs if h[1] is not None and h[3] >= 0.7]
        rng = max(hh) - min(hh)
        mono = all(b >= a_ for a_, b in zip(hh, hh[1:])) or all(b <= a_ for a_, b in zip(hh, hh[1:]))
        v = "model property" if rng <= 2 else ("template artifact" if (mono and rng > 4) else "partly")
        print(k, "hand-off", hh, "drop", dd, "distances", dist, f"range {rng}", "monotone" if mono else "non-monotone", "->", v)
    for f in sorted(files):
        r = json.load(open(f))
        for b, rec in r["bins"].items():
            if rec["meandiff"]:
                print(f"\nmeandiff alpha 2, {os.path.basename(f)} bin {b} (distance {rec['distance']}): L: concept / last")
                print("  " + "; ".join(f"{L}: {v['concept']:.2f} / {v['last']:.2f}" for L, v in rec["meandiff"].items()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--concept", default="days")
    r.add_argument("--out", required=True)
    r.add_argument("--dtype", default="float32")
    r.add_argument("--batch-size", type=int, default=32)
    r.add_argument("--bins", default="", help="comma list of filler-token bins (default 0,4,12,28,60)")
    r.add_argument("--alpha", type=float, default=2.0)
    r.add_argument("--no-md", action="store_true")
    an = sub.add_parser("analyze")
    an.add_argument("files", nargs="+")
    a = ap.parse_args()
    if a.cmd == "run":
        main_run(a)
    else:
        analyze([x for p in a.files for x in glob.glob(p)])
