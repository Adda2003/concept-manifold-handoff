"""N2 gate G2 analysis (laptop, numpy only). Applies the PRE-REGISTERED rule (internal design notes, not in this repo), "G2 operationalised
BEFORE running"):
  per model, S = heads in the top-10 of >= 2 of {days, countries, colours} (Gemma-2B S fixed from G1 as written there:
  16.4 16.5 18.5 18.6 20.3 20.7 19.1 21.1; Llama S derived by the rule from its own run).  Test concepts: months, numbers,
  animals, professions, sentiment, tense, plurality.  A test concept SHARES if >= 4 of its top-10 heads are in S.
  PASS if >= 5/7 share on BOTH models; SHRINK if the 4 word concepts (months, numbers, animals, professions) share on
  both models but the attribute ones (sentiment, tense, plurality) do not; FAIL otherwise.
Top-10 = largest signed single-head effect (as G1); head id = (absolute layer, query head).
Also reported (not part of the rule): S derived literally by the rule for Gemma (adds 14.4), per-concept overlap, chance
overlap (windows differ per concept, so a concept whose window misses S layers cannot share), split-half joint ratio,
successor scores of S.

  python scripts/n2_g2_analyze.py --g1 results/pragya/n2_g1/gemma2b --g2-gemma results/pragya/n2_g2/gemma2b \
      --g2-llama results/pragya/n2_g2/llama --out results/pragya/n2_g2/analysis.json
  python scripts/n2_g2_analyze.py --selftest
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import n2_g1_analyze as a1  # noqa: E402

DEF = ["days", "countries", "colours"]
TEST = ["months", "numbers", "animals", "professions", "sentiment", "tense", "plurality"]
WORD = ["months", "numbers", "animals", "professions"]
GEMMA_S = [(16, 4), (16, 5), (18, 5), (18, 6), (20, 3), (20, 7), (19, 1), (21, 1)]


def derive_S(res):
    cnt = {}
    for c in DEF:
        for L, h, _ in res[c]["top10"]:
            cnt[(L, h)] = cnt.get((L, h), 0) + 1
    return sorted(k for k, v in cnt.items() if v >= 2)


def test_model(res, S):
    out = {}
    for c in TEST:
        if c not in res:
            out[c] = None
            continue
        top = [(L, h) for L, h, _ in res[c]["top10"]]
        ov = [x for x in top if x in set(S)]
        out[c] = dict(n_in_S=len(ov), heads_in_S=ov, share=len(ov) >= 4, top10=res[c]["top10"], layers=res[c]["layers"],
                      joint_all=res[c]["joint_all"], joint_top5=res[c]["joint_top5"],
                      split_half_ratio=res[c]["split_half_ratio"],
                      window_contains_S_layers=sorted({L for L, _ in S} & set(res[c]["layers"])))
    return out


def verdict(tests):
    n = {m: sum(1 for c in TEST if t[c] and t[c]["share"]) for m, t in tests.items()}
    word = {m: all(t[c] and t[c]["share"] for c in WORD) for m, t in tests.items()}
    attr_any = {m: any(t[c] and t[c]["share"] for c in ["sentiment", "tense", "plurality"]) for m, t in tests.items()}
    if all(v >= 5 for v in n.values()):
        v = "PASS"
    elif all(word.values()) and not any(attr_any.values()):
        v = "SHRINK"
    else:
        v = "FAIL"
    return v, n


def load_all(dirs):
    res = {}
    for d in dirs:
        for c in DEF + TEST:
            fn = os.path.join(d, f"{c}.npz")
            if os.path.exists(fn) and c not in res:
                res[c] = a1.analyse_concept(np.load(fn))
    return res


def main_analysis(g1_dir, g2_gemma, g2_llama, out):
    rg = load_all([g1_dir, g2_gemma])
    rl = load_all([g2_llama])
    S = {"2b": GEMMA_S, "llama": derive_S(rl) if all(c in rl for c in DEF) else None}
    tests = {"2b": test_model(rg, S["2b"]), "llama": test_model(rl, S["llama"]) if S["llama"] else None}
    full = dict(S={k: v for k, v in S.items()}, S_gemma_literal_rule=derive_S(rg) if all(c in rg for c in DEF) else None,
                tests=tests)
    if tests["llama"]:
        full["verdict"], full["n_share"] = verdict(tests)
    with open(out, "w") as fh:
        json.dump(full, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    return full


def selftest():
    import tempfile
    import n2_g1_analyze as m
    with tempfile.TemporaryDirectory() as d:
        lay = {c: list(range(14, 22)) for c in DEF + TEST}
        coreS = [(16, 1), (17, 3), (18, 5), (19, 2), (20, 4)]
        for sub, share in (("a", True), ("b", False)):
            os.makedirs(os.path.join(d, sub))
            for i, c in enumerate(DEF + TEST):
                heads = coreS if (c in DEF or share) else [(14, 0), (15, 1), (14, 2), (15, 3), (14, 4)]
                m._synth(os.path.join(d, sub, f"{c}.npz"), c, lay[c], heads + [(21, 7)][: i % 2], seed=i)
        rl = load_all([os.path.join(d, "a")])
        S = derive_S(rl)
        assert set(coreS) <= set(S), S
        t = test_model(rl, S)
        assert all(t[c]["share"] for c in TEST)
        v, n = verdict({"2b": t, "llama": t})
        assert v == "PASS" and n["2b"] == 7
        rl2 = load_all([os.path.join(d, "b")])
        t2 = test_model(rl2, derive_S(rl2))
        assert not any(t2[c]["share"] for c in TEST)
        assert verdict({"2b": t2, "llama": t2})[0] == "FAIL"
        # SHRINK: word concepts share, attribute ones do not
        t3 = {c: dict(t2[c], share=(c in WORD)) for c in TEST}
        assert verdict({"2b": t3, "llama": t3})[0] == "SHRINK"
        t4 = dict(t3, months=dict(t3["months"], share=False))
        assert verdict({"2b": t4, "llama": t3})[0] == "FAIL"
    print("n2_g2_analyze selftest OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--g1")
    ap.add_argument("--g2-gemma")
    ap.add_argument("--g2-llama")
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    else:
        f = main_analysis(a.g1, a.g2_gemma, a.g2_llama, a.out)
        print(json.dumps({k: f.get(k) for k in ("S", "S_gemma_literal_rule", "verdict", "n_share")}, indent=1, default=str))
