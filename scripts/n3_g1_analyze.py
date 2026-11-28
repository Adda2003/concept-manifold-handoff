"""N3' G1 analysis (laptop): applies the PRE-REGISTERED "G1 rule FINAL" of (internal design notes, not in this repo) mechanically.

Input: <dir>/<concept>_s<seed>_<site>.npz from scripts/n3_g1.py (sites A, B, C; methods IN, OUT, MD).
Definitions (fixed before the jobs ran, see (internal design notes, not in this repo):
  success of a (concept, site, method) = mean over seeds of [max over the alpha grid of the test-item mean success];
  KL at matched 80% success = per seed, the item-mean KL(cf||steer) curve interpolated at the first alpha where the
      item-mean success curve reaches 0.8 (src/phase2_metrics.interp_at_level), averaged over the seeds that reach it;
      "not reached" when fewer than half of the seeds reach 0.8;
  CIs: 1000 bootstrap resamples of the TEST PROMPTS within each seed (all items of a prompt move together; the same
      resample for every site and method, so differences are paired); 95% percentile intervals.
Rule (days = d, months = m):
  (1) success(OUT, B) >= 0.9 for d and m  AND  KL80(OUT, B, d) <= 1.25 * KL80(MD, B, d)
  (2) days: success(OUT, B) - success(IN, B) >= +0.15  AND  success(IN, A) - success(OUT, A) >= 0
  PASS = (1) and (2);  SHRINK = (2) only;  DROP = (2) fails.
Control site C and every other number are reported, not used.

  python scripts/n3_g1_analyze.py --dir results/pragya/n3_g1 --out results/pragya/n3_g1/analysis
  python scripts/n3_g1_analyze.py --selftest
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import phase2_metrics as pm  # noqa: E402

METHODS = ("IN", "OUT", "MD")
SITES = ("A", "B", "C")
SITE_NAME = dict(A="A: concept token, block 12", B="B: readout token, block 20", C="C: concept token, block 20 (control)")
LEVEL = 0.8


def load(d, concept):
    """dict seed -> site -> dict(alphas, prompt, per method success/kl [N, A]) ."""
    out = {}
    for f in sorted(glob.glob(os.path.join(d, f"{concept}_s*_*.npz"))):
        base = os.path.basename(f)[:-4]
        if base.count(".") or not base.startswith(concept + "_s"):
            continue
        seed, site = base[len(concept) + 2:].split("_")
        z = np.load(f, allow_pickle=False)
        rec = dict(alphas=z["alphas"], prompt=z["prompt"], meta=json.loads(str(z["meta"])))
        for m in METHODS:
            rec[m] = dict(success=z[f"{m}__success"], kl=z[f"{m}__kl_cf"], p=z[f"{m}__p_target"])
        out.setdefault(int(seed), {})[site] = rec
    return out


def prompt_groups(prompt):
    u, inv = np.unique(prompt, return_inverse=True)
    return len(u), inv


def stats_for(rec, w=None):
    """Per method: success curve, KL curve (item means, optionally weighted per item by w), best, KL80, alpha80."""
    out = {}
    for m in METHODS:
        s, k = rec[m]["success"], rec[m]["kl"]
        ww = np.ones(len(s)) if w is None else w
        sc = (s * ww[:, None]).sum(0) / ww.sum()
        kc = (k * ww[:, None]).sum(0) / ww.sum()
        kl80 = float(pm.interp_at_level(sc[None], kc[None], LEVEL)[0])
        al80 = float(pm.interp_at_level(sc[None], rec["alphas"][None], LEVEL)[0])
        out[m] = dict(succ=sc, kl=kc, best=float(sc.max()), kl80=kl80, alpha80=al80)
    return out


def aggregate(per_seed):
    """per_seed: list of stats_for outputs (one per seed) -> dict method -> aggregated numbers."""
    agg = {}
    for m in METHODS:
        best = np.mean([p[m]["best"] for p in per_seed])
        kls = np.array([p[m]["kl80"] for p in per_seed])
        reached = np.isfinite(kls)
        kl80 = float(kls[reached].mean()) if reached.sum() * 2 >= len(kls) else float("nan")
        a80 = np.array([p[m]["alpha80"] for p in per_seed])
        agg[m] = dict(best=float(best), kl80=kl80, n_reach=int(reached.sum()), n_seeds=len(kls),
                      alpha80=float(np.nanmean(a80)) if np.isfinite(a80).any() else float("nan"),
                      succ=np.mean([p[m]["succ"] for p in per_seed], 0), kl=np.mean([p[m]["kl"] for p in per_seed], 0))
    return agg


def bootstrap(data, n_boot, seed=0):
    """data[seed][site] = rec. Returns agg samples: list over boots of {site: agg}."""
    rng = np.random.default_rng(seed)
    seeds = sorted(data)
    groups = {s: prompt_groups(next(iter(data[s].values()))["prompt"]) for s in seeds}
    boots = []
    for _ in range(n_boot):
        W = {}
        for s in seeds:
            n, inv = groups[s]
            cnt = rng.multinomial(n, np.full(n, 1 / n))
            W[s] = cnt[inv].astype(float)
        boots.append({site: aggregate([stats_for(data[s][site], W[s]) for s in seeds if site in data[s]])
                      for site in SITES if all(site in data[s] for s in seeds)})
    return boots


def ci(vals):
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [float("nan")] * 2


def analyse(d, concepts, n_boot):
    res = {}
    for c in concepts:
        data = load(d, c)
        if not data:
            continue
        seeds = sorted(data)
        sites = [s for s in SITES if all(s in data[sd] for sd in seeds)]
        res[c] = dict(seeds=seeds, sites=sites, n_items={sd: {s: int(len(data[sd][s]["prompt"])) for s in data[sd]}
                                                        for sd in seeds}, data=data)
        res[c]["agg"] = {s: aggregate([stats_for(data[sd][s]) for sd in seeds]) for s in sites}
        boots = bootstrap(data, n_boot)
        res[c]["boots"] = boots
        res[c]["ci"] = {s: {m: dict(best=ci([b[s][m]["best"] for b in boots]), kl80=ci([b[s][m]["kl80"] for b in boots]))
                            for m in METHODS} for s in sites}
    return res


def rule(res):
    """The pre-registered rule, point estimates, with bootstrap CIs of the compared quantities."""
    g = lambda c, s, m, k: res[c]["agg"][s][m][k]  # noqa: E731
    out = {}
    need = [("days", "B"), ("days", "A"), ("months", "B")]
    if any(c not in res or s not in res[c]["agg"] for c, s in need):
        return dict(verdict="INCOMPLETE", reason="missing days A/B or months B")
    d_out_b, m_out_b = g("days", "B", "OUT", "best"), g("months", "B", "OUT", "best")
    kl_out, kl_md = g("days", "B", "OUT", "kl80"), g("days", "B", "MD", "kl80")
    ratio = kl_out / kl_md if np.isfinite(kl_out) and np.isfinite(kl_md) and kl_md > 0 else float("nan")
    c1a = bool(d_out_b >= 0.9 and m_out_b >= 0.9)
    c1b = bool(np.isfinite(ratio) and ratio <= 1.25)
    diff_b = d_out_b - g("days", "B", "IN", "best")
    diff_a = g("days", "A", "IN", "best") - g("days", "A", "OUT", "best")
    c2a, c2b = bool(diff_b >= 0.15), bool(diff_a >= 0)
    one, two = c1a and c1b, c2a and c2b
    boots = res["days"]["boots"]
    ci_b = ci([b["B"]["OUT"]["best"] - b["B"]["IN"]["best"] for b in boots])
    ci_a = ci([b["A"]["IN"]["best"] - b["A"]["OUT"]["best"] for b in boots])
    ci_r = ci([b["B"]["OUT"]["kl80"] / b["B"]["MD"]["kl80"] for b in boots])
    mb = res["months"]["boots"]
    ci_m = ci([b["B"]["OUT"]["best"] for b in mb])
    verdict = "PASS" if (one and two) else ("SHRINK" if two else "DROP")
    return dict(verdict=verdict, c1a_success_ge_0p9_both=c1a, c1b_kl_ratio_le_1p25=c1b, c2a_B_out_minus_in_ge_0p15=c2a,
                c2b_A_in_minus_out_ge_0=c2b, rule1=one, rule2=two,
                days_B_OUT_best=d_out_b, months_B_OUT_best=m_out_b, months_B_OUT_best_ci=ci_m,
                days_B_KL80_OUT=kl_out, days_B_KL80_MD=kl_md, kl_ratio=ratio, kl_ratio_ci=ci_r,
                diff_B_out_minus_in=diff_b, diff_B_ci=ci_b, diff_A_in_minus_out=diff_a, diff_A_ci=ci_a)


def table(res):
    lines = []
    for c in res:
        lines += [f"### {c} (seeds {res[c]['seeds']}; items per seed/site "
                  f"{sorted(set(v for sd in res[c]['n_items'].values() for v in sd.values()))})", "",
                  "| site | method | best success [95% CI] | alpha@80% | KL(cf\\|\\|steer) @80% [95% CI] | seeds reaching 80% |",
                  "|---|---|---|---|---|---|"]
        for s in res[c]["sites"]:
            for m in METHODS:
                a, k = res[c]["agg"][s][m], res[c]["ci"][s][m]
                f = lambda v: "n/r" if not np.isfinite(v) else f"{v:.3f}"  # noqa: E731
                lines.append(f"| {s} | {m} | {a['best']:.3f} [{k['best'][0]:.3f}, {k['best'][1]:.3f}] | {f(a['alpha80'])} | "
                             f"{f(a['kl80'])} [{f(k['kl80'][0])}, {f(k['kl80'][1])}] | {a['n_reach']}/{a['n_seeds']} |")
        lines.append("")
    return "\n".join(lines)


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = dict(IN="#1f77b4", OUT="#d62728", MD="#2ca02c")
    cs = list(res)
    fig, ax = plt.subplots(len(cs), 3, figsize=(13, 3.6 * len(cs)), squeeze=False)
    for i, c in enumerate(cs):
        data = res[c]["data"]
        al = next(iter(next(iter(data.values())).values()))["alphas"]
        for j, s in enumerate(SITES):
            a = ax[i, j]
            if s not in res[c]["agg"]:
                a.axis("off")
                continue
            for m in METHODS:
                a.plot(al, res[c]["agg"][s][m]["succ"], "-o", ms=3, color=col[m], label=m)
            a.axhline(0.8, color="grey", ls=":")
            a.set_title(f"{c}, site {SITE_NAME[s]}", fontsize=9)
            a.set_xlabel("alpha (units of mean-difference norm)")
            a.set_ylabel("success")
            a.set_ylim(-0.02, 1.02)
            a.set_xscale("symlog", linthresh=1)
            if i == 0 and j == 0:
                a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/pragya/n3_g1")
    ap.add_argument("--out", default="")
    ap.add_argument("--concepts", default="days,months")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    out = a.out or os.path.join(a.dir, "analysis")
    os.makedirs(out, exist_ok=True)
    res = analyse(a.dir, a.concepts.split(","), a.n_boot)
    r = rule(res)
    md = [f"# N3' G1 analysis", "", f"**Verdict (pre-registered rule, applied mechanically): {r['verdict']}**", "",
          "```", json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, indent=1), "```", "",
          table(res)]
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(md))
    ser = {c: dict(seeds=v["seeds"], sites=v["sites"], agg={s: {m: {k: (x.tolist() if isinstance(x, np.ndarray) else x)
                                                                      for k, x in d.items()} for m, d in dd.items()}
                                                              for s, dd in v["agg"].items()}, ci=v["ci"])
           for c, v in res.items()}
    with open(os.path.join(out, "summary.json"), "w") as fh:
        json.dump(dict(rule=r, concepts=ser), fh, indent=1)
    if res:
        plot(res, os.path.join(out, "success_curves.png"))
    print("\n".join(md))


def selftest():
    import tempfile
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import n3_g1 as g
    tmp = tempfile.mkdtemp()

    class A:
        shifts, alphas = list(g.SHIFTS), g.ALPHAS
        n_test, cand, n_sel, sel_batch, batch_size = 0, 15, 8, 64, 32
    for seed in (0, 1):
        for site in ("A", "B", "C"):
            meta, arr = g.run_site(g.Toy(seed=0), site, seed, A, log=lambda *x, **k: None)
            for c in ("days", "months"):
                np.savez_compressed(os.path.join(tmp, f"{c}_s{seed}_{site}.npz"), meta=json.dumps(meta), **arr)
    # a stray temp file must be ignored
    np.savez_compressed(os.path.join(tmp, "days_s0_A.123.tmp.npz"), x=np.zeros(1))
    res = analyse(tmp, ["days", "months"], 50)
    r = rule(res)
    print(r)
    assert r["verdict"] == "PASS", r  # toy: OUT works at B and A, IN fails at B, IN = OUT at A
    # weights of ones equal the plain item means; interpolation is the phase-2 helper
    rec = res["days"]["data"][0]["B"]
    s0 = stats_for(rec)
    s1 = stats_for(rec, np.ones(len(rec["prompt"])))
    assert np.allclose(s0["OUT"]["succ"], s1["OUT"]["succ"])
    # a rule check with forged numbers: SHRINK when only (2) holds, DROP when (2) fails
    import copy
    r2 = copy.deepcopy(res)
    for sd in r2["days"]["data"]:
        pass
    forged = copy.deepcopy(res)
    forged["months"]["agg"]["B"]["OUT"]["best"] = 0.8
    assert rule(forged)["verdict"] == "SHRINK"
    forged["days"]["agg"]["B"]["IN"]["best"] = 0.99
    assert rule(forged)["verdict"] == "DROP"
    table(res)
    plot(res, os.path.join(tmp, "p.png"))
    print("n3_g1_analyze selftest OK")


if __name__ == "__main__":
    main()
