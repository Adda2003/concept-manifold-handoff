"""Task A diagnostic: does the readout still depend on the day-name token at a given block?

For every layer L and position set, patch the clean prompt's residual stream after block L with the counterfactual
prompt's (same template, target day written) and record how often the day prediction flips to the target:
    day    = the day-name token only (the phase-2 steering site)
    probe  = the probe tokens after the day name only
    both   = day token + probe tokens
If patching the whole day-token residual at L does not flip the prediction, no additive steering there can.
Also: mean-difference steering at the day token (phase-2 method) and at the last (readout) token, means fitted on
the train split of seed 0 and evaluated on its test split; and the mean residual norm at the day token per layer.

    python scripts/diag_layer.py --model <PROJECT_DIR>/models/gemma-2-2b --probe-dir results/phase2/2b \
        --layers 4,8,12,14,16,18,19,20,21,22,24 --out results/diag/2b.json
"""
import argparse
import json
import os
import sys
import time
import types
import importlib.util

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from src import steering as st  # noqa: E402

spec = importlib.util.spec_from_file_location("run_phase2", os.path.join(HERE, "run_phase2.py"))
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)


class PatchHook:
    """Forward hook on block L that replaces h[b, t] by src[b, t] where mask[b, t]."""

    def __init__(self, model, layer):
        self.block = st.get_blocks(model)[layer]
        self.mask = self.src = None

    def __enter__(self):
        self.h = self.block.register_forward_hook(self._hook)
        return self

    def __exit__(self, *e):
        self.h.remove()

    def _hook(self, module, inputs, out):
        h = out[0] if isinstance(out, tuple) else out
        T = h.shape[1]
        m = self.mask[:, :T].to(h.device)
        h = torch.where(m[..., None], self.src[:, :T].to(h.device, h.dtype), h)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--probe-dir", required=True, help="folder with the phase-2 probe.json (same probe)")
    ap.add_argument("--layers", required=True)
    ap.add_argument("--md-layers", default="", help="layers for the mean-difference check (default: --layers)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--concept", default="days", help="days | months (src/data.py CONCEPTS)")
    ap.add_argument("--shifts", default="1,2,3")
    a = ap.parse_args()
    shifts = [int(x) for x in a.shifts.split(",")]
    t0 = time.time()
    ra = types.SimpleNamespace(model=os.path.expanduser(a.model), dtype="float32",
                               out=os.path.expanduser(a.probe_dir), batch_size=a.batch_size, max_minutes=0,
                               grace_minutes=2, concept=a.concept)
    run = rp.Runner(ra)
    dev = run.device
    layers = [int(x) for x in a.layers.split(",")]
    md_layers = [int(x) for x in (a.md_layers or a.layers).split(",")]
    n_blocks = len(st.get_blocks(run.model))
    print(f"loaded in {time.time() - t0:.0f}s; {n_blocks} blocks; probe {run.probe!r}", flush=True)
    seqs = [run.readout_seq(i) for i in range(len(run.prompts))]
    lens = np.array([len(s) for s in seqs])
    dpos = run.day_pos
    # hidden states of every readout sequence after each needed block, [420, Tmax, d] on CPU
    need = sorted(set(layers) | set(md_layers))
    Tm = int(lens.max())
    HS = {L: torch.zeros(len(seqs), Tm, run.model.config.hidden_size) for L in need}
    clean_pred = np.zeros(len(seqs), int)
    with torch.no_grad():
        for s in range(0, len(seqs), a.batch_size):
            r = list(range(s, min(s + a.batch_size, len(seqs))))
            ids, mask = run._batch([seqs[i] for i in r])
            out = run.model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
            for L in need:
                HS[L][r, :ids.shape[1]] = out.hidden_states[L + 1].float().cpu()
            last = torch.tensor(lens[r] - 1, device=dev)
            lg = out.logits[torch.arange(len(r), device=dev), last][:, run.day_ids]
            clean_pred[r] = lg.argmax(1).cpu().numpy()
    ok = clean_pred == run.day
    print(f"clean accuracy {ok.mean():.3f}", flush=True)
    # items: clean-correct source prompts, shifts 1..3, counterfactual of the same context
    NC = run.NC
    P = np.repeat(np.where(ok)[0], len(shifts))
    K = np.tile(shifts, ok.sum())
    tgt = (run.day[P] + K) % NC
    cf = np.array([run.idx[(int(t), int(c))] for t, c in zip(tgt, run.ctx[P])])
    keep = ok[cf]  # the counterfactual prompt must be read correctly too, so full patching can reach 100%
    P, K, tgt, cf = P[keep], K[keep], tgt[keep], cf[keep]
    assert (lens[P] == lens[cf]).all(), "source and counterfactual readout sequences differ in length"
    res = dict(model=a.model, concept=a.concept, shifts=shifts, probe=run.probe, n_blocks=n_blocks, clean_acc=float(ok.mean()), n_items=int(len(P)),
               patch={}, meandiff={}, resid_norm_day={}, resid_norm_last={})
    T = torch.arange(Tm)

    def predict(rows, hook_ctx):
        ids, mask = run._batch([seqs[i] for i in rows])
        last = torch.tensor(lens[rows] - 1, device=dev)
        lg = run.model(input_ids=ids, attention_mask=mask).logits[torch.arange(len(rows), device=dev), last]
        return torch.softmax(lg[:, run.day_ids].float(), 1).cpu().numpy()

    with torch.no_grad():
        for L in layers:
            res["resid_norm_day"][L] = float(HS[L][np.arange(len(seqs)), dpos].norm(dim=1).mean())
            res["resid_norm_last"][L] = float(HS[L][np.arange(len(seqs)), lens - 1].norm(dim=1).mean())
            out = {}
            for mode in ("day", "probe", "both"):
                succ, ptg = [], []
                with PatchHook(run.model, L) as hk:
                    for s in range(0, len(P), a.batch_size):
                        r = slice(s, s + a.batch_size)
                        d = torch.as_tensor(dpos[P[r]])[:, None]
                        Ln = torch.as_tensor(lens[P[r]])[:, None]
                        m = {"day": T[None] == d, "probe": (T[None] > d) & (T[None] < Ln),
                             "both": (T[None] >= d) & (T[None] < Ln)}[mode]
                        hk.mask, hk.src = m, HS[L][cf[r]]
                        pr = predict(P[r], hk)
                        succ.append(pr.argmax(1) == tgt[r])
                        ptg.append(pr[np.arange(len(pr)), tgt[r]])
                out[mode] = dict(success=float(np.concatenate(succ).mean()),
                                 p_target=float(np.concatenate(ptg).mean()))
            res["patch"][L] = out
            print(f"L{L}: |h_day| {res['resid_norm_day'][L]:.0f}, patch success " +
                  ", ".join(f"{k} {v['success']:.3f}" for k, v in out.items()) +
                  f"  ({time.time() - t0:.0f}s)", flush=True)
        # mean difference at the day token vs at the last token (seed-0 split)
        train = st.split_by_template(run.tmpl, 0, run.n_time_templates)
        te = ~train[P]
        Pt, tt = P[te], tgt[te]
        alphas = [0.5, 1, 2, 4, 8]
        for L in md_layers:
            out = {}
            for site in ("day", "last"):
                pos_all = dpos if site == "day" else lens - 1
                Hs = HS[L][np.arange(len(seqs)), pos_all]
                mu = torch.stack([Hs[train & (run.day == d)].mean(0) for d in range(NC)]).to(dev)
                curve = []
                with st.ResidualHook(run.model, L) as hook:
                    for al in alphas:
                        sc = []
                        for s in range(0, len(Pt), a.batch_size):
                            rows = Pt[s:s + a.batch_size]
                            D = al * (mu[tt[s:s + a.batch_size]] - mu[run.day[rows]])
                            hook.set(torch.as_tensor(pos_all[rows]), D)
                            pr = predict(rows, hook)
                            sc.append(pr.argmax(1) == tt[s:s + a.batch_size])
                        curve.append(float(np.concatenate(sc).mean()))
                out[site] = dict(alphas=alphas, success=curve)
            res["meandiff"][L] = out
            print(f"L{L} meandiff success by alpha {alphas}: day {out['day']['success']}, "
                  f"last {out['last']['success']}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {a.out} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
