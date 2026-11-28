"""N2 gate G2 (internal design notes, not in this repo); pre-registration at the end of (internal design notes, not in this repo): the G1 head patching (scripts/n2_g1.py,
unchanged logic) on more concepts / another model, with the kill-test hand-off layers.

  python scripts/n2_g2.py --model $M/gemma-2-2b --model-key 2b --concepts months,numbers,... --out results/n2_g2 --tag gemma2b
  python scripts/n2_g2.py --model $M/llama-3.1-8b --model-key llama --concepts days,... --out results/n2_g2 --tag llama
  python scripts/n2_g2.py --selftest
Window = L_h-6 .. L_h+1; L_h from results/pragya/killtest/<model>/<concept>/finder.json (hard-coded below, checked by selftest).
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import n2_g1 as g1  # noqa: E402

LH_ALL = {
    "2b": dict(days=20, months=20, countries=19, colours=20, numbers=23, animals=20, professions=20, sentiment=14,
               tense=16, plurality=16),
    "llama": dict(days=27, months=22, countries=21, colours=21, numbers=23, animals=25, professions=21, sentiment=13,
                  tense=14, plurality=14),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--model-key", choices=list(LH_ALL))
    ap.add_argument("--concepts")
    ap.add_argument("--out", default="results/n2_g2")
    ap.add_argument("--tag")
    ap.add_argument("--n-items", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--tf32", action="store_true")
    ap.add_argument("--no-successor", action="store_true")
    ap.add_argument("--window-hi", type=int, default=None, help="SENSITIVITY: window = L_h-6 .. this block (default L_h+1)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    from scripts.killtest import KT
    g1.LH.clear()
    g1.LH.update(LH_ALL[a.model_key])
    if a.window_hi is not None:
        g1.window = lambda c, nL: [L for L in range(g1.LH[c] - g1.BELOW, a.window_hi + 1) if 0 <= L < nL]
    a.model = os.path.expanduser(a.model)
    out_dir = os.path.join(a.out, a.tag)
    os.makedirs(out_dir, exist_ok=True)
    concepts = a.concepts.split(",")
    a.concept = concepts[0]
    kt = KT(a)
    cfg = kt.model.config
    hd = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    print(f"{a.model_key}: {kt.nL} layers, {cfg.num_attention_heads} query heads, {cfg.num_key_value_heads} kv, hd {hd}",
          flush=True)
    if not a.no_successor and not os.path.exists(os.path.join(out_dir, "successor.npz")):
        res = g1.all_head_successor(kt.model, kt.tok, kt.blocks, cfg.num_attention_heads, cfg.num_key_value_heads, hd,
                                    gemma_norm=(cfg.model_type.startswith("gemma")))
        np.savez_compressed(os.path.join(out_dir, "successor.npz"), **res)
        print("successor scores done", list(res), flush=True)
    for c in concepts:
        g1.run_concept(kt, c, a, out_dir)


def selftest():
    for k, d in LH_ALL.items():
        assert len(d) == 10
        for c, L in d.items():
            w = list(range(L - 6, L + 2))
            assert len(w) == 8 and min(w) >= 0
    g1.LH.clear()
    g1.LH.update(LH_ALL["llama"])
    assert g1.window("plurality", 32) == list(range(8, 16)) and g1.window("days", 32) == list(range(21, 29))
    g1.LH.update(LH_ALL["2b"])
    assert g1.window("numbers", 26) == list(range(17, 25))
    w = lambda c, hi: list(range(g1.LH[c] - g1.BELOW, hi + 1))
    assert w("tense", 21) == list(range(10, 22)) and w("sentiment", 21)[0] == 8
    g1.selftest()
    print("n2_g2 selftest OK")


if __name__ == "__main__":
    main()
