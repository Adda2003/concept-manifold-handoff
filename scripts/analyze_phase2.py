"""Phase 2 analysis: matched-success table, off-manifold hypothesis test, three plots.

    python scripts/analyze_phase2.py --results results/phase2/2b [--out results/phase2/2b/analysis]

Reads every L<layer>_<method>_s<seed>.npz written by run_phase2.py. For each (layer, method, seed) the curves over
alpha (means over test prompts) are interpolated at the first alpha where success reaches 50 / 80 / 95 %; the value
for a (layer, method) is the mean over the seeds that reach the level, with a 95% bootstrap CI (prompts resampled
within each seed; the same resampling for every method of a seed). Hypothesis: across all matched points
(method x seed x level) of a layer, Spearman correlation of off-manifold distance with collateral KL.
Writes matched_success.csv, analysis.json, summary.txt and three PNGs.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import phase2_metrics as pm  # noqa: E402
from src import plots  # noqa: E402,F401  (sets the project's matplotlib style)
from src.steering import METHODS  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

LEVELS = (0.5, 0.8, 0.95)
warnings.filterwarnings("ignore", "Mean of empty slice")
warnings.filterwarnings("ignore", "All-NaN slice")
ITEM_METRICS = ("success", "p_target", "kl_cf", "kl_cf_nonday", "kl_clean", "offdist", "maha", "delta_norm",
                "maha_global")  # maha_global: phase 2b files only (NaN for older files)
COLORS = dict(circle=plots.DAY_COLORS[0], path=plots.DAY_COLORS[2], meandiff=plots.DAY_COLORS[1],
              sae=plots.DAY_COLORS[6], random=plots.MUTED, circle4=plots.DAY_COLORS[3],
              circle6=plots.DAY_COLORS[4], circlecurve=plots.DAY_COLORS[5],
              circlespan=plots.INK2)


def load(results):
    runs = []
    for f in sorted(glob.glob(os.path.join(results, "L*_*_s*.npz"))):
        m = re.match(r"L(\d+)_(\w+)_s(\d+)\.npz$", os.path.basename(f))
        if not m:
            continue
        with np.load(f) as fh:
            z = {k: fh[k] for k in fh.files}
        prompts = np.unique(z["prompt"])
        inv = np.searchsorted(prompts, z["prompt"])
        cnt = np.bincount(inv, minlength=len(prompts))[:, None]
        for k in ITEM_METRICS:
            if k not in z:  # e.g. maha_global in phase-2 files
                z[k] = np.full(z["success"].shape, np.nan, np.float32)
        per_prompt = {k: np.stack([np.bincount(inv, weights=z[k][:, a], minlength=len(prompts))
                                   for a in range(z[k].shape[1])], 1) / cnt for k in ITEM_METRICS}
        runs.append(dict(layer=int(m[1]), method=m[2], seed=int(m[3]), alphas=z["alphas"], prompts=prompts,
                         pp=per_prompt, damage=z["damage"].mean(1), meta=json.loads(str(z["meta"]))))
    return runs


def matched(run, w=None, wd=None):
    """Matched values {level: {metric: [B]}} for one run; w [B, P] / wd [B, n_pass] bootstrap weights
    (None = the plain means, B = 1)."""
    pp = run["pp"]
    W = np.full((1, len(run["prompts"])), 1 / len(run["prompts"])) if w is None else w
    Wd = np.full((1, run["damage"].shape[0]), 1 / run["damage"].shape[0]) if wd is None else wd
    succ = W @ pp["success"]
    curves = {k: W @ pp[k] for k in ITEM_METRICS if k != "success"}
    curves["alpha"] = np.broadcast_to(run["alphas"], succ.shape)
    curves["damage"] = Wd @ run["damage"]
    return {lv: {k: pm.interp_at_level(succ, v, lv) for k, v in curves.items()} for lv in LEVELS}


# ------------------------------------------------------------------ H2: off-manifold distance vs push size
def _prep_rank(x):
    order = np.argsort(x, kind="stable")
    xs = x[order]
    gid = np.cumsum(np.r_[True, xs[1:] != xs[:-1]]) - 1
    return order, gid


def _wrank(prep, w):
    """Average ranks of the sample in which row i is repeated w[i] times (= ranks of a bootstrap resample)."""
    order, gid = prep
    gtot = np.bincount(gid, weights=w[order])
    gstart = np.cumsum(gtot) - gtot
    out = np.empty(len(w))
    out[order] = gstart[gid] + (gtot[gid] + 1) / 2
    return out


def _wmean(x, w):
    return (w * x).sum() / w.sum()


def _wcorr(x, y, w):
    mx, my = _wmean(x, w), _wmean(y, w)
    vx, vy = _wmean((x - mx) ** 2, w), _wmean((y - my) ** 2, w)
    if vx <= 1e-300 or vy <= 1e-300:
        return np.nan
    return float(_wmean((x - mx) * (y - my), w) / np.sqrt(vx * vy))


def _wresid(a, b, w):
    mb, ma = _wmean(b, w), _wmean(a, w)
    vb = _wmean((b - mb) ** 2, w)
    if vb <= 1e-300:
        return a - ma
    return a - ma - _wmean((a - ma) * (b - mb), w) / vb * (b - mb)


def _wstd(x, w):
    s = np.sqrt(_wmean((x - _wmean(x, w)) ** 2, w))
    return (x - _wmean(x, w)) / s if s > 1e-300 else np.full(len(x), np.nan)


def _h2_stats(d, preps, w):
    """All H2 statistics for rows d (dict of arrays) under row weights w (integer counts or 1)."""
    rk = {k: _wrank(preps[k], w) for k in ("dmg", "norm", "exc", "maha")}
    out = {}
    for k in ("norm", "exc", "maha"):
        out["rho_" + k] = _wcorr(rk["dmg"], rk[k], w)
    out["partial_exc|norm"] = _wcorr(_wresid(rk["dmg"], rk["norm"], w), _wresid(rk["exc"], rk["norm"], w), w)
    out["partial_norm|exc"] = _wcorr(_wresid(rk["dmg"], rk["exc"], w), _wresid(rk["norm"], rk["exc"], w), w)
    y = _wstd(d["ly"], w)
    X = {"norm": _wstd(d["lnorm"], w), "exc": _wstd(d["lexc"], w)}
    sw = np.sqrt(w)

    def ols(cols):
        A = np.column_stack([np.ones(len(y))] + [X[c] for c in cols])
        if not np.isfinite(A).all() or not np.isfinite(y).all():
            return np.nan, [np.nan] * len(cols)
        beta = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
        res = y - A @ beta
        return float(1 - (w * res ** 2).sum() / (w * y ** 2).sum()), [float(b) for b in beta[1:]]
    out["r2_norm"], _ = ols(["norm"])
    out["r2_exc"], _ = ols(["exc"])
    out["r2_both"], (out["beta_norm"], out["beta_exc"]) = ols(["norm", "exc"])
    return out


def _h2_group(d, n_boot, rng):
    """Point estimates + bootstrap CIs (resampling item ids) for one set of rows."""
    ok = np.ones(len(d["dmg"]), bool)
    for k in ("dmg", "norm", "exc", "maha", "ly", "lnorm", "lexc"):
        ok &= np.isfinite(d[k])
    d = {k: v[ok] for k, v in d.items()}
    n = len(d["dmg"])
    if n < 10 or len(np.unique(d["item"])) < 5:
        return dict(n_points=int(n), n_items=int(len(np.unique(d["item"]))), stats={})
    ids, inv = np.unique(d["item"], return_inverse=True)
    preps = {k: _prep_rank(d[k]) for k in ("dmg", "norm", "exc", "maha")}
    point = _h2_stats(d, preps, np.ones(n))
    boots = []
    for _ in range(n_boot):
        cnt = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)).astype(float)
        boots.append(_h2_stats(d, preps, cnt[inv]))
    stats = {}
    for k, v in point.items():
        b = np.array([x[k] for x in boots])
        lo, hi = np.nanpercentile(b, [2.5, 97.5]) if np.isfinite(b).any() else (np.nan, np.nan)
        stats[k] = dict(est=v, lo=float(lo), hi=float(hi))
    return dict(n_points=int(n), n_items=int(len(ids)), stats=stats)


def _h2_columns(dmg, norm, exc, maha, item):
    dmg, norm, exc, maha = (np.asarray(v, float) for v in (dmg, norm, exc, maha))
    ex = exc - np.nanmin(exc) if np.isfinite(exc).any() else exc
    rng_ = np.nanmax(ex) if np.isfinite(ex).any() else 1.0
    return dict(dmg=dmg, norm=norm, exc=exc, maha=maha, item=np.asarray(item),
                ly=np.log(np.maximum(dmg, 0) + 1e-6), lnorm=np.log(np.maximum(norm, 0) + 1e-6),
                lexc=np.log(ex + 1e-3 * max(rng_, 1e-12)))


def h2_analysis(results, out, n_boot=1000):
    """H2: across methods and strengths, does off-manifold distance predict damage better than the push size?
    Item level (rows = test item x alpha > 0): damage = kl_cf, kl_cf_nonday. Cell level (rows = run x shift x alpha > 0,
    item-metrics averaged over the test items of that shift): damage = general passage NLL increase 'damage',
    which is measured on other passages, so it has no per-item offdist; bootstrap there resamples cells.
    Groups: pooled = circle + path + meandiff + sae, then every method alone (random included)."""
    rng = np.random.default_rng(0)
    rows = {}  # layer -> list of per-run records
    notes = set()
    nid = {}
    for f in sorted(glob.glob(os.path.join(results, "L*_*_s*.npz"))):
        m = re.match(r"L(\d+)_(\w+)_s(\d+)\.npz$", os.path.basename(f))
        if not m:
            continue
        L, meth, seed = int(m[1]), m[2], int(m[3])
        with np.load(f) as fh:
            z = {k: fh[k] for k in fh.files}
        al = z["alphas"]
        if "offdist" not in z:
            continue
        if al[0] == 0:
            base = z["offdist"][:, [0]]
        else:
            base = np.zeros((len(z["prompt"]), 1))
            notes.add("alpha = 0 not in the grid: excess offdist = plain offdist (no clean baseline saved)")
        pos = al > 0
        exc = z["offdist"][:, pos] - base
        item = np.array([nid.setdefault((L, seed, int(p), int(s)), len(nid)) for p, s in zip(z["prompt"], z["shift"])])
        A = int(pos.sum())
        rec = dict(method=meth, seed=seed, item=np.repeat(item, A), norm=z["delta_norm"][:, pos].ravel(),
                   exc=exc.ravel(), maha=z["maha"][:, pos].ravel(), kl_cf=z["kl_cf"][:, pos].ravel(),
                   kl_cf_nonday=z["kl_cf_nonday"][:, pos].ravel())
        cells = {k: [] for k in ("norm", "exc", "maha", "gen")}
        cid = []
        for ki, s in enumerate(z["shifts"]):
            sel = z["shift"] == s
            if not sel.any():
                continue
            for a_i in np.where(pos)[0]:
                cells["norm"].append(z["delta_norm"][sel, a_i].mean())
                cells["exc"].append((z["offdist"][sel, a_i] - base[sel, 0]).mean())
                cells["maha"].append(z["maha"][sel, a_i].mean())
                cells["gen"].append(z["damage"][:, ki, a_i].mean())
                cid.append(nid.setdefault((L, "cell", meth, seed, int(s), int(a_i)), len(nid)))
        rec["cells"] = {k: np.array(v) for k, v in cells.items()}
        rec["cell_id"] = np.array(cid)
        rows.setdefault(L, []).append(rec)
    if not rows:
        print("H2: no result files with offdist")
        return
    res = {}
    for L in sorted(rows):
        rs = rows[L]
        groups = {"pooled": [r for r in rs if r["method"] in ("circle", "path", "meandiff", "sae")],
                  **{m: [r for r in rs if r["method"] == m] for m in METHODS if any(r["method"] == m for r in rs)}}
        res[L] = {}
        for g, gr in groups.items():
            if not gr:
                continue
            res[L][g] = {}
            cat = lambda k: np.concatenate([r[k] for r in gr])  # noqa: E731
            for tname in ("kl_cf", "kl_cf_nonday"):
                res[L][g][tname] = _h2_group(_h2_columns(cat(tname), cat("norm"), cat("exc"), cat("maha"),
                                                         cat("item")), n_boot, rng)
            cc = lambda k: np.concatenate([r["cells"][k] for r in gr])  # noqa: E731
            res[L][g]["general_damage_cells"] = _h2_group(
                _h2_columns(cc("gen"), cc("norm"), cc("exc"), cc("maha"), cat("cell_id")), n_boot, rng)

    def verdict(L):
        s = res[L].get("pooled", {}).get("kl_cf", {}).get("stats")
        if not s:
            return "no verdict (too few points)"
        p, q = s["partial_exc|norm"], s["partial_norm|exc"]
        if not np.isfinite(p["lo"]):
            return "no verdict (undefined)"
        if p["lo"] > 0 and p["est"] > q["est"]:
            return "H2 supported"
        if p["lo"] <= 0 <= p["hi"]:
            return "not supported"
        return "mixed"
    verd = {L: verdict(L) for L in res}

    def c(s, k, p=2):
        return "n/a" if not s or k not in s or not np.isfinite(s[k]["est"]) else \
            f"{s[k]['est']:.{p}f} [{s[k]['lo']:.{p}f}, {s[k]['hi']:.{p}f}]"
    md = ["# H2: does off-manifold distance predict damage better than push size?", "",
          "Rows: test item x alpha > 0 (item level) or run x shift x alpha > 0 (cell level, general damage). "
          "excess offdist = offdist(steered) - offdist(alpha = 0, same item). Spearman rho and partial Spearman "
          "(rank, residualise); OLS on log(damage + 1e-6) with standardised log(norm) and log(excess offdist, shifted "
          f"to > 0); 95% bootstrap CIs ({n_boot} draws, items resampled; cells for general damage). "
          "pooled = circle + path + meandiff + sae.", ""]
    if notes:
        md += [f"NOTE: {x}" for x in sorted(notes)] + [""]
    for L in sorted(res):
        md += [f"## Block {L}: {verd[L]}", "",
               "Verdict rule (pooled, kl_cf): supported if partial rho(offdist | norm) CI > 0 and it exceeds "
               "partial rho(norm | offdist); not supported if its CI includes 0; else mixed.", ""]
        for tname, title in (("kl_cf", "damage = KL(cf || steer)"), ("kl_cf_nonday", "damage = KL non-day"),
                             ("general_damage_cells", "damage = general passage NLL increase (cell level)")):
            md += [f"### {title}", "",
                   "| group | n pts / items | rho norm | rho excess offdist | rho maha | partial offdist given norm | "
                   "partial norm given offdist | R2 norm | R2 offdist | R2 both | beta norm | beta offdist |",
                   "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for g, v in res[L].items():
                s = v[tname]["stats"]
                md.append(f"| {g} | {v[tname]['n_points']} / {v[tname]['n_items']} | {c(s, 'rho_norm')} | "
                          f"{c(s, 'rho_exc')} | {c(s, 'rho_maha')} | {c(s, 'partial_exc|norm')} | "
                          f"{c(s, 'partial_norm|exc')} | {c(s, 'r2_norm')} | {c(s, 'r2_exc')} | {c(s, 'r2_both')} | "
                          f"{c(s, 'beta_norm')} | {c(s, 'beta_exc')} |")
            md.append("")
    with open(os.path.join(out, "h2_table.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out, "h2.json"), "w") as f:
        json.dump(dict(verdict=verd, notes=sorted(notes), n_boot=n_boot, results=res), f, indent=1, default=float)

    layers = sorted(res)
    fig, axs = plt.subplots(1, len(layers), figsize=(4.6 * len(layers), 3.4), squeeze=False)
    for i, L in enumerate(layers):
        ax = axs[0, i]
        gs = [g for g in res[L] if res[L][g]["kl_cf"]["stats"]]
        for j, (k, lab, col) in enumerate((("partial_exc|norm", "excess offdist | norm", plots.DAY_COLORS[0]),
                                           ("partial_norm|exc", "norm | excess offdist", plots.MUTED))):
            e = np.array([res[L][g]["kl_cf"]["stats"][k]["est"] for g in gs])
            lo = np.array([res[L][g]["kl_cf"]["stats"][k]["lo"] for g in gs])
            hi = np.array([res[L][g]["kl_cf"]["stats"][k]["hi"] for g in gs])
            ax.bar(np.arange(len(gs)) + (j - 0.5) * 0.38, e, 0.36, color=col, label=lab,
                   yerr=[np.maximum(e - lo, 0), np.maximum(hi - e, 0)], capsize=2, error_kw=dict(lw=0.8))
        ax.axhline(0, color=plots.INK, lw=0.6)
        ax.set_xticks(np.arange(len(gs)))
        ax.set_xticklabels(gs, rotation=30)
        ax.set_ylabel("partial Spearman with KL(cf || steer)")
        ax.set_title(f"block {L}: {verd[L]}")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "h2_partial.png"))
    plt.close(fig)
    for L in layers:
        print(f"H2 block {L}: {verd[L]}")
    print(f"wrote H2 results to {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", help="default: <results>/analysis")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    out = a.out or os.path.join(a.results, "analysis")
    os.makedirs(out, exist_ok=True)
    runs = load(a.results)
    if not runs:
        sys.exit(f"no result files in {a.results}")
    rng = np.random.default_rng(0)
    layers = sorted({r["layer"] for r in runs})
    methods = [m for m in METHODS if any(r["method"] == m for r in runs)]
    # bootstrap weights shared by all methods of a (layer, seed) when they have the same test prompts
    W = {}
    for r in runs:
        key = (r["layer"], r["seed"])
        if key not in W:
            W[key] = (r["prompts"], pm.bootstrap_weights(len(r["prompts"]), a.n_boot, rng),
                      pm.bootstrap_weights(r["damage"].shape[0], a.n_boot, rng))
        prompts, w, wd = W[key]
        if not np.array_equal(prompts, r["prompts"]) or wd.shape[1] != r["damage"].shape[0]:
            w = pm.bootstrap_weights(len(r["prompts"]), a.n_boot, rng)  # different test prompts: own weights
            wd = pm.bootstrap_weights(r["damage"].shape[0], a.n_boot, rng)
        r["point"], r["boot"] = matched(r), matched(r, w, wd)

    cols = ["alpha", "kl_cf", "kl_cf_nonday", "kl_clean", "damage", "offdist", "maha", "p_target", "delta_norm",
            "maha_global"]
    table, lines = [], []
    for L in layers:
        for m in methods:
            rs = [r for r in runs if r["layer"] == L and r["method"] == m]
            for lv in LEVELS:
                row = dict(layer=L, method=m, level=lv, n_seeds=len(rs),
                           n_seeds_reached=int(sum(np.isfinite(r["point"][lv]["kl_cf"][0]) for r in rs)))
                for c in cols:
                    pt = np.nanmean([r["point"][lv][c][0] for r in rs]) if row["n_seeds_reached"] else np.nan
                    bs = np.nanmean(np.stack([r["boot"][lv][c] for r in rs]), 0) if row["n_seeds_reached"] \
                        else np.full(a.n_boot, np.nan)
                    lo, hi = (np.nanpercentile(bs, [2.5, 97.5]) if np.isfinite(bs).any() else (np.nan, np.nan))
                    row.update({c: float(pt), c + "_lo": float(lo), c + "_hi": float(hi)})
                table.append(row)
    with open(os.path.join(out, "matched_success.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(table[0]))
        wr.writeheader()
        wr.writerows(table)

    def fmt(r, c, p=3):
        return "n/r" if not np.isfinite(r[c]) else f"{r[c]:.{p}f} [{r[c + '_lo']:.{p}f}, {r[c + '_hi']:.{p}f}]"
    lines.append("MATCHED SUCCESS (mean over seeds that reach the level; 95% bootstrap CI over prompts)")
    lines.append(f"{'L':>3} {'method':9} {'lvl':>4} {'seeds':>5} {'alpha':>7}  {'KL(cf||steer)':28} "
                 f"{'KL non-day':28} {'NLL damage':28} {'offdist':>7} {'maha':>7}")
    for r in table:
        lines.append(f"{r['layer']:>3} {r['method']:9} {r['level']:>4} {r['n_seeds_reached']}/{r['n_seeds']:<3} "
                     f"{r['alpha']:7.3f}  {fmt(r, 'kl_cf'):28} {fmt(r, 'kl_cf_nonday'):28} {fmt(r, 'damage'):28} "
                     f"{r['offdist']:7.2f} {r['maha']:7.2f}")

    # hypothesis: off-manifold distance vs collateral KL across matched points
    hyp = {}
    for L in layers + ["all"]:
        rs = [r for r in runs if (L == "all" or r["layer"] == L) and r["method"] in methods]
        for dname in ("offdist", "maha"):
            def pts(src, b=None):
                x, y = [], []
                for r in rs:
                    for lv in LEVELS:
                        v = r[src][lv]
                        x.append(v[dname][0 if b is None else b])
                        y.append(v["kl_cf"][0 if b is None else b])
                return np.array(x), np.array(y)
            x, y = pts("point")
            rho = pm.spearman(x, y)
            boots = np.array([pm.spearman(*pts("boot", b)) for b in range(a.n_boot)])
            ci = np.nanpercentile(boots, [2.5, 97.5]) if np.isfinite(boots).any() else [np.nan, np.nan]
            hyp[f"{L}_{dname}"] = dict(layer=L, distance=dname, spearman=rho, ci_lo=float(ci[0]), ci_hi=float(ci[1]),
                                       n_points=int(np.isfinite(x).sum()))
    lines.append("")
    lines.append("HYPOTHESIS: Spearman(distance, KL(cf||steer)) over matched points (method x seed x level)")
    for h in hyp.values():
        lines.append(f"  layer {h['layer']:>3} {h['distance']:8} rho = {h['spearman']:.3f} "
                     f"[{h['ci_lo']:.3f}, {h['ci_hi']:.3f}]  n = {h['n_points']}")
    meta0 = runs[0]["meta"]
    lines.append("")
    lines.append(f"model {meta0['model']}; probe {meta0['probe']!r} (clean acc {meta0['probe_acc']:.3f}); "
                 f"{len(runs)} result files; random SAE: {meta0.get('random_sae')}")
    with open(os.path.join(out, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(out, "analysis.json"), "w") as f:
        json.dump(dict(matched=table, hypothesis=hyp, runs=[{k: r[k] for k in ("layer", "method", "seed")}
                                                            for r in runs]), f, indent=1, default=float)
    print("\n".join(lines))

    # ---------------------------------------------------------------- plots
    nl = len(layers)
    fig, axs = plt.subplots(nl, len(methods), figsize=(2.6 * len(methods), 2.3 * nl), squeeze=False, sharey=True)
    for i, L in enumerate(layers):
        for j, m in enumerate(methods):
            ax = axs[i, j]
            for r in (r for r in runs if r["layer"] == L and r["method"] == m):
                ax.plot(r["alphas"], r["pp"]["success"].mean(0), color=COLORS[m], lw=1.4)
                ax.plot(r["alphas"], r["pp"]["p_target"].mean(0), color=COLORS[m], lw=0.9, ls=":")
            for lv in LEVELS:
                ax.axhline(lv, color=plots.GRID, lw=0.8, zorder=0)
            ax.set_title(f"block {L}: {m}")
            ax.set_xlabel("alpha")
            if j == 0:
                ax.set_ylabel("success (solid), p(target) (dotted)")
    fig.suptitle("Steering success vs strength (one line per split seed)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "success_vs_alpha.png"))
    plt.close(fig)

    fig, axs = plt.subplots(1, nl, figsize=(4.2 * nl, 3.3), squeeze=False)
    for i, L in enumerate(layers):
        ax = axs[0, i]
        for m in methods:
            for k, r in enumerate(r for r in runs if r["layer"] == L and r["method"] == m):
                ax.plot(r["pp"]["success"].mean(0), r["pp"]["kl_cf"].mean(0), color=COLORS[m], lw=1.2, marker=".",
                        label=m if k == 0 else None)
        for lv in LEVELS:
            ax.axvline(lv, color=plots.GRID, lw=0.8, zorder=0)
        ax.set_yscale("log")
        ax.set_xlabel("success (target day predicted)")
        ax.set_ylabel("KL(counterfactual || steered)")
        ax.set_title(f"block {L}: collateral change vs success")
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "kl_vs_success.png"))
    plt.close(fig)

    fig, axs = plt.subplots(1, nl, figsize=(4.2 * nl, 3.3), squeeze=False)
    for i, L in enumerate(layers):
        ax = axs[0, i]
        for m in methods:
            rs = [r for r in runs if r["layer"] == L and r["method"] == m]
            for k, r in enumerate(rs):
                ax.scatter(r["pp"]["offdist"].mean(0), r["pp"]["kl_cf"].mean(0), s=10, color=COLORS[m], alpha=0.5,
                           label=m if k == 0 else None, lw=0)
                for lv in LEVELS:
                    v = r["point"][lv]
                    ax.scatter(v["offdist"], v["kl_cf"], s=30, facecolor=COLORS[m], edgecolor=plots.INK, lw=0.8)
        h = hyp[f"{L}_offdist"]
        ax.set_yscale("log")
        ax.set_xlabel("off-manifold distance (median within-day radii)")
        ax.set_ylabel("KL(counterfactual || steered)")
        ax.set_title(f"block {L}: matched points (outlined) rho = {h['spearman']:.2f} "
                     f"[{h['ci_lo']:.2f}, {h['ci_hi']:.2f}]")
        ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "kl_vs_offdist.png"))
    plt.close(fig)
    print(f"wrote {out}")
    h2_analysis(a.results, out, a.n_boot)


if __name__ == "__main__":
    main()
