"""Check C: does Mahalanobis distance of the steered activation predict damage beyond push size (delta_norm)?

    python scripts/h2_maha.py --results results/phase2/2b [--out results/phase2/2b/analysis] [--n-boot 1000] [--procs 4]

Writes h2_maha.md, h2_maha.json, h2_maha.png into the output dir. Reuses the rank / weighted-bootstrap helpers of
analyze_phase2.py. The stored 'maha' already uses a Ledoit-Wolf shrinkage covariance (src/phase2_metrics.py); steered
activations were not saved, so no other covariance can be recomputed (reported in the md).
Excess maha = maha(steered) - maha(alpha = 0, same item). Pooled = circle + path + meandiff + sae; random separate.
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import re
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import analyze_phase2 as ap  # noqa: E402
from analyze_phase2 import _prep_rank, _wrank, _wcorr, _wmean, _wstd  # noqa: E402
from src import phase2_metrics as pm  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
METHODS = ("circle", "path", "meandiff", "sae", "random")
POOL = ("circle", "path", "meandiff", "sae")
ROWS = {}  # layer -> list of run records (module global so forked workers share it)
VALID = {("2b", 12), ("9b", 20), ("9b", 31)}


def _resid(a, Bs, w):
    """Weighted-LS residual of a on the columns Bs (list of arrays) plus intercept."""
    A = np.column_stack([np.ones(len(a))] + list(Bs))
    sw = np.sqrt(w)
    beta = np.linalg.lstsq(A * sw[:, None], a * sw, rcond=None)[0]
    return a - A @ beta


def _shift_log(x):
    x = np.asarray(x, float)
    ex = x - np.nanmin(x)
    return np.log(ex + 1e-3 * max(np.nanmax(ex), 1e-12))


def columns(dmg, norm, exc, maha, mexc, item):
    dmg, norm, exc, maha, mexc = (np.asarray(v, float) for v in (dmg, norm, exc, maha, mexc))
    ok = np.isfinite(dmg) & np.isfinite(norm) & np.isfinite(exc) & np.isfinite(maha) & np.isfinite(mexc)
    dmg, norm, exc, maha, mexc, item = dmg[ok], norm[ok], exc[ok], maha[ok], mexc[ok], np.asarray(item)[ok]
    return dict(dmg=dmg, norm=norm, exc=exc, maha=maha, mexc=mexc, item=item,
                ly=np.log(np.maximum(dmg, 0) + 1e-6), lnorm=np.log(np.maximum(norm, 0) + 1e-6),
                lmaha=np.log(np.maximum(maha, 0) + 1e-6), lexc=_shift_log(exc), lmexc=_shift_log(mexc))


def stats(d, preps, w):
    rk = {k: _wrank(preps[k], w) for k in ("dmg", "norm", "exc", "maha", "mexc")}
    out = {}
    for k in ("norm", "exc", "maha", "mexc"):
        out["rho_" + k] = _wcorr(rk["dmg"], rk[k], w)
    out["collin_rho(norm,maha)"] = _wcorr(rk["norm"], rk["maha"], w)
    out["collin_rho(norm,mexc)"] = _wcorr(rk["norm"], rk["mexc"], w)

    def part(a, b, ctl):
        C = [rk[c] for c in ctl]
        return _wcorr(_resid(rk[a], C, w), _resid(rk[b], C, w), w)
    for m, tag in (("maha", "maha"), ("mexc", "mexc")):
        out[f"partial_{tag}|norm"] = part("dmg", m, ["norm"])
        out[f"partial_norm|{tag}"] = part("dmg", "norm", [m])
        out[f"partial_{tag}|norm+exc"] = part("dmg", m, ["norm", "exc"])
    y = _wstd(d["ly"], w)
    X = {c: _wstd(d["l" + c], w) for c in ("norm", "exc", "maha", "mexc")}
    sw = np.sqrt(w)

    def ols(cols):
        A = np.column_stack([np.ones(len(y))] + [X[c] for c in cols])
        if not np.isfinite(A).all() or not np.isfinite(y).all():
            return np.nan, [np.nan] * len(cols)
        beta = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
        res = y - A @ beta
        return float(1 - (w * res ** 2).sum() / (w * y ** 2).sum()), [float(b) for b in beta[1:]]
    out["r2_norm"], _ = ols(["norm"])
    out["r2_maha"], _ = ols(["maha"])
    out["r2_mexc"], _ = ols(["mexc"])
    out["r2_norm+maha"], (out["beta_norm(n+m)"], out["beta_maha(n+m)"]) = ols(["norm", "maha"])
    out["r2_norm+mexc"], _ = ols(["norm", "mexc"])
    out["r2_norm+exc"], _ = ols(["norm", "exc"])
    out["r2_norm+exc+maha"], _ = ols(["norm", "exc", "maha"])
    out["r2_norm+exc+mexc"], _ = ols(["norm", "exc", "mexc"])
    return out


def group(args):
    L, g, tname, n_boot, seed = args
    rs = [r for r in ROWS[L] if (g == "pooled" and r["method"] in POOL) or r["method"] == g]
    rng = np.random.default_rng(seed)
    if tname == "general_damage_cells":
        cc = lambda k: np.concatenate([r["cells"][k] for r in rs])  # noqa: E731
        d = columns(cc("gen"), cc("norm"), cc("exc"), cc("maha"), cc("mexc"), np.concatenate([r["cell_id"] for r in rs]))
    else:
        cc = lambda k: np.concatenate([r[k] for r in rs])  # noqa: E731
        d = columns(cc(tname), cc("norm"), cc("exc"), cc("maha"), cc("mexc"), cc("item"))
    n = len(d["dmg"])
    ids, inv = np.unique(d["item"], return_inverse=True)
    if n < 10 or len(ids) < 5:
        return (L, g, tname, dict(n_points=int(n), n_items=int(len(ids)), stats={}))
    preps = {k: _prep_rank(d[k]) for k in ("dmg", "norm", "exc", "maha", "mexc")}
    point = stats(d, preps, np.ones(n))
    boots = []
    for _ in range(n_boot):
        cnt = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)).astype(float)
        boots.append(stats(d, preps, cnt[inv]))
    st = {}
    for k, v in point.items():
        b = np.array([x[k] for x in boots])
        lo, hi = np.nanpercentile(b, [2.5, 97.5]) if np.isfinite(b).any() else (np.nan, np.nan)
        st[k] = dict(est=float(v), lo=float(lo), hi=float(hi))
    return (L, g, tname, dict(n_points=int(n), n_items=int(len(ids)), stats=st))


def load_rows(results, notes):
    rows = {}
    nid = {}
    for f in sorted(glob.glob(os.path.join(results, "L*_*_s*.npz"))):
        m = re.match(r"L(\d+)_(\w+)_s(\d+)\.npz$", os.path.basename(f))
        if not m:
            continue
        L, meth, seed = int(m[1]), m[2], int(m[3])
        with np.load(f) as fh:
            z = {k: fh[k] for k in fh.files}
        al = z["alphas"]
        if al[0] == 0:
            b_off, b_mah = z["offdist"][:, [0]], z["maha"][:, [0]]
        else:
            b_off = b_mah = np.zeros((len(z["prompt"]), 1))
            notes.add("alpha = 0 not in the grid for some file: excess = plain value")
        pos = al > 0
        A = int(pos.sum())
        item = np.array([nid.setdefault((L, seed, int(p), int(s)), len(nid)) for p, s in zip(z["prompt"], z["shift"])])
        rec = dict(method=meth, seed=seed, item=np.repeat(item, A), norm=z["delta_norm"][:, pos].ravel(),
                   exc=(z["offdist"][:, pos] - b_off).ravel(), maha=z["maha"][:, pos].ravel(),
                   mexc=(z["maha"][:, pos] - b_mah).ravel(), kl_cf=z["kl_cf"][:, pos].ravel(),
                   kl_cf_nonday=z["kl_cf_nonday"][:, pos].ravel())
        cells = {k: [] for k in ("norm", "exc", "maha", "mexc", "gen")}
        cid = []
        for ki, s in enumerate(z["shifts"]):
            sel = z["shift"] == s
            if not sel.any():
                continue
            for a_i in np.where(pos)[0]:
                cells["norm"].append(z["delta_norm"][sel, a_i].mean())
                cells["exc"].append((z["offdist"][sel, a_i] - b_off[sel, 0]).mean())
                cells["maha"].append(z["maha"][sel, a_i].mean())
                cells["mexc"].append((z["maha"][sel, a_i] - b_mah[sel, 0]).mean())
                cells["gen"].append(z["damage"][:, ki, a_i].mean())
                cid.append(nid.setdefault((L, "cell", meth, seed, int(s), int(a_i)), len(nid)))
        rec["cells"] = {k: np.array(v) for k, v in cells.items()}
        rec["cell_id"] = np.array(cid)
        rows.setdefault(L, []).append(rec)
    return rows


# ---------------------------------------------------------------- matched success
def matched_section(results, n_boot, rng):
    runs = ap.load(results)
    out = {}
    W = {}
    for r in runs:
        r["pp"]["mexc"] = r["pp"]["maha"] - r["pp"]["maha"][:, [0]]
        key = (r["layer"], r["seed"], len(r["prompts"]))
        if key not in W:
            W[key] = (pm.bootstrap_weights(len(r["prompts"]), n_boot, rng),
                      pm.bootstrap_weights(r["damage"].shape[0], n_boot, rng))
    keys = ("maha", "mexc", "kl_cf", "kl_cf_nonday", "offdist", "delta_norm", "damage")

    def at(run, w, wd):
        pp = run["pp"]
        if w is None:
            w = np.full((1, len(run["prompts"])), 1 / len(run["prompts"]))
            wd = np.full((1, run["damage"].shape[0]), 1 / run["damage"].shape[0])
        succ = w @ pp["success"]
        cur = {k: w @ pp[k] for k in keys if k != "damage"}
        cur["damage"] = wd @ run["damage"]
        return {lv: {k: pm.interp_at_level(succ, cur[k], lv) for k in keys} for lv in ap.LEVELS}
    per = {}  # (layer, method, seed) -> (point, boot)
    for r in runs:
        w, wd = W[(r["layer"], r["seed"], len(r["prompts"]))]
        per[(r["layer"], r["method"], r["seed"])] = (at(r, None, None), at(r, w, wd))
    for L in sorted({k[0] for k in per}):
        out[L] = {"table": {}, "points": [], "perseed_spearman": {}}
        for meth in METHODS:
            seeds = [k[2] for k in per if k[0] == L and k[1] == meth]
            if not seeds:
                continue
            for lv in ap.LEVELS:
                e = {}
                for k in keys:
                    pt = np.nanmean([per[(L, meth, s)][0][lv][k][0] for s in seeds])
                    bt = np.nanmean(np.stack([per[(L, meth, s)][1][lv][k] for s in seeds]), 0)
                    e[k] = dict(est=float(pt), lo=float(np.nanpercentile(bt, 2.5)), hi=float(np.nanpercentile(bt, 97.5)))
                e["n_seeds_reaching"] = int(sum(np.isfinite(per[(L, meth, s)][0][lv]["kl_cf"][0]) for s in seeds))
                out[L]["table"][f"{meth}@{int(lv * 100)}"] = e
        # matched points: (method, seed, level), pooled over POOL methods
        pts = [(m, s, lv) for (l, m, s) in per if l == L and m in POOL for lv in ap.LEVELS]
        P = {k: np.array([per[(L, m, s)][0][lv][k][0] for m, s, lv in pts]) for k in keys}
        PB = {k: np.stack([per[(L, m, s)][1][lv][k] for m, s, lv in pts]) for k in keys}  # [pts, B]

        def rk(x):
            return np.argsort(np.argsort(x)).astype(float)

        def sp(x, y, z=None, nmin=8):
            ok = np.isfinite(x) & np.isfinite(y) & (np.isfinite(z) if z is not None else True)
            if ok.sum() < nmin:
                return np.nan
            a, b = rk(x[ok]), rk(y[ok])
            if z is not None:
                c = rk(z[ok])
                A = np.column_stack([np.ones(ok.sum()), c])
                a = a - A @ np.linalg.lstsq(A, a, rcond=None)[0]
                b = b - A @ np.linalg.lstsq(A, b, rcond=None)[0]
            return float(np.corrcoef(a, b)[0, 1])
        res = {}
        for name, x, y, z in (("rho(maha, kl_cf)", "maha", "kl_cf", None), ("rho(norm, kl_cf)", "delta_norm", "kl_cf", None),
                              ("rho(offdist, kl_cf)", "offdist", "kl_cf", None),
                              ("partial rho(maha, kl_cf | norm)", "maha", "kl_cf", "delta_norm"),
                              ("partial rho(norm, kl_cf | maha)", "delta_norm", "kl_cf", "maha"),
                              ("rho(maha, general damage)", "maha", "damage", None),
                              ("partial rho(maha, general damage | norm)", "maha", "damage", "delta_norm")):
            est = sp(P[x], P[y], P[z] if z else None)
            bs = np.array([sp(PB[x][:, b], PB[y][:, b], PB[z][:, b] if z else None) for b in range(n_boot)])
            res[name] = dict(est=est, lo=float(np.nanpercentile(bs, 2.5)), hi=float(np.nanpercentile(bs, 97.5)),
                             n=int(np.isfinite(P[x]).sum()))
        out[L]["points"] = res
        # at equal success and seed: do methods with lower maha have lower damage?
        ps = {}
        for lv in ap.LEVELS:
            rhos, hit = [], []
            for s in sorted({k[2] for k in per if k[0] == L}):
                ms = [m for m in POOL if (L, m, s) in per and np.isfinite(per[(L, m, s)][0][lv]["maha"][0])
                      and np.isfinite(per[(L, m, s)][0][lv]["kl_cf"][0])]
                if len(ms) < 3:
                    continue
                xm = np.array([per[(L, m, s)][0][lv]["maha"][0] for m in ms])
                yk = np.array([per[(L, m, s)][0][lv]["kl_cf"][0] for m in ms])
                rhos.append(sp(xm, yk, nmin=3))
                hit.append(ms[int(np.argmin(xm))] == ms[int(np.argmin(yk))])
            ps[f"{int(lv * 100)}"] = dict(mean_rho_across_methods=float(np.nanmean(rhos)) if rhos else None,
                                          n_seeds=len(rhos), frac_min_maha_is_min_damage=float(np.mean(hit)) if hit else None)
        out[L]["perseed_spearman"] = ps
    return out


def fmt(s, k, p=2):
    if not s or k not in s or not np.isfinite(s[k]["est"]):
        return "n/a"
    return f"{s[k]['est']:.{p}f} [{s[k]['lo']:.{p}f}, {s[k]['hi']:.{p}f}]"


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--results", required=True)
    ap_.add_argument("--out")
    ap_.add_argument("--model", help="2b or 9b (default: results dir basename)")
    ap_.add_argument("--n-boot", type=int, default=1000)
    ap_.add_argument("--procs", type=int, default=4)
    ap_.add_argument("--reuse", action="store_true", help="reuse the item-level results in an existing h2_maha.json")
    a = ap_.parse_args()
    out = a.out or os.path.join(a.results, "analysis")
    os.makedirs(out, exist_ok=True)
    model = a.model or os.path.basename(os.path.normpath(a.results))
    notes = set()
    ROWS.update(load_rows(a.results, notes))
    tasks = []
    for L in sorted(ROWS):
        gs = ["pooled"] + [m for m in METHODS if any(r["method"] == m for r in ROWS[L])]
        for g in gs:
            for t in ("kl_cf", "kl_cf_nonday", "general_damage_cells"):
                tasks.append((L, g, t, a.n_boot, 1000 * L + len(tasks)))
    print(f"{len(tasks)} tasks, procs={a.procs}", flush=True)
    res = {}
    jp = os.path.join(out, "h2_maha.json")
    if a.reuse and os.path.exists(jp):
        res = {int(L): v for L, v in json.load(open(jp))["results"].items()}
    else:
        with mp.get_context("fork").Pool(a.procs) as pool:
            for L, g, t, v in pool.imap_unordered(group, tasks):
                res.setdefault(L, {}).setdefault(g, {})[t] = v
                print("done", L, g, t, flush=True)
    matched = matched_section(a.results, min(a.n_boot, 300), np.random.default_rng(1))
    print("matched done", flush=True)

    # verdicts
    verd = {}
    for L in res:
        s = res[L]["pooled"]["kl_cf"]["stats"]
        row = {}
        for tag in ("maha", "mexc"):
            p, q = s[f"partial_{tag}|norm"], s[f"partial_norm|{tag}"]
            row[tag] = bool(p["lo"] > 0 and p["est"] > q["est"])
        row["valid"] = (model, L) in VALID
        verd[L] = row
    valid = [L for L in verd if verd[L]["valid"]]
    n_ok = {tag: sum(verd[L][tag] for L in valid) for tag in ("maha", "mexc")}
    overall = {tag: ("supported" if n_ok[tag] >= 2 else "not supported") + f" ({n_ok[tag]}/{len(valid)} valid blocks)"
               for tag in n_ok}

    md = [f"# Check C ({model}): Mahalanobis distance vs damage, controlling for push size", "",
          "Rows: test item x alpha > 0 (item level; damage = kl_cf or kl_cf_nonday) or run x shift x alpha > 0 (cell level, "
          "general passage NLL increase). maha = stored Mahalanobis distance of the steered activation to the target day's "
          "train cloud (top-50 PCA, Ledoit-Wolf covariance). excess maha = maha(steered) - maha(alpha = 0, same item). "
          f"Partial Spearman = rank, residualise; OLS on log(damage + 1e-6), standardised log predictors; 95% bootstrap CIs "
          f"({a.n_boot} draws resampling items; cells for general damage). pooled = circle + path + meandiff + sae; random is "
          "reported separately and is not in the pooled verdict.", "",
          f"Verdict rule (pooled, kl_cf, raw maha): supported if partial rho(maha | norm) CI > 0 and it exceeds partial "
          f"rho(norm | maha) in >= 2 of the 3 valid blocks (2b L12, 9b L20, 9b L31). This model's valid blocks: {valid}. "
          f"Within this model: raw maha criterion met in {n_ok['maha']}/{len(valid)} valid blocks; excess maha in "
          f"{n_ok['mexc']}/{len(valid)}. The overall verdict (>= 2 of 3) combines the 2b and 9b files.", "",
          "Robustness (item 6): the stored maha already uses a Ledoit-Wolf shrinkage covariance; the steered activations "
          "were not saved, so recomputation with a different covariance is not possible and was skipped.", ""]
    if notes:
        md += [f"NOTE: {x}" for x in sorted(notes)] + [""]
    for L in sorted(res):
        tag = "" if verd[L]["valid"] else " (INVALID: nothing steers at this block; reported, no conclusions)"
        md += [f"## Block {model} L{L}{tag}: raw maha {'SUPPORTED' if verd[L]['maha'] else 'not supported'}; "
               f"excess maha {'SUPPORTED' if verd[L]['mexc'] else 'not supported'}", ""]
        for tname, title in (("kl_cf", "damage = KL(cf || steer)"), ("kl_cf_nonday", "damage = KL non-day"),
                             ("general_damage_cells", "damage = general passage NLL increase (cell level)")):
            md += [f"### {title}", "",
                   "| group | n pts / items | rho norm | rho maha | rho excess maha | rho norm,maha (collinearity) | "
                   "partial maha given norm | partial norm given maha | partial maha given norm+exc offdist | "
                   "partial excess maha given norm | partial norm given excess maha | partial excess maha given norm+exc offdist |",
                   "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for g, v in res[L].items():
                s = v[tname]["stats"]
                md.append(f"| {g} | {v[tname]['n_points']} / {v[tname]['n_items']} | {fmt(s, 'rho_norm')} | "
                          f"{fmt(s, 'rho_maha')} | {fmt(s, 'rho_mexc')} | {fmt(s, 'collin_rho(norm,maha)')} | "
                          f"{fmt(s, 'partial_maha|norm')} | {fmt(s, 'partial_norm|maha')} | "
                          f"{fmt(s, 'partial_maha|norm+exc')} | {fmt(s, 'partial_mexc|norm')} | "
                          f"{fmt(s, 'partial_norm|mexc')} | {fmt(s, 'partial_mexc|norm+exc')} |")
            md += ["", "R2 of OLS on log(damage + 1e-6):", "",
                   "| group | norm | maha | excess maha | norm+maha | norm+excess maha | norm+exc offdist | "
                   "norm+exc offdist+maha | norm+exc offdist+excess maha | beta norm (n+m) | beta maha (n+m) |",
                   "|---|---|---|---|---|---|---|---|---|---|---|"]
            for g, v in res[L].items():
                s = v[tname]["stats"]
                md.append(f"| {g} | " + " | ".join(fmt(s, k) for k in (
                    "r2_norm", "r2_maha", "r2_mexc", "r2_norm+maha", "r2_norm+mexc", "r2_norm+exc", "r2_norm+exc+maha",
                    "r2_norm+exc+mexc", "beta_norm(n+m)", "beta_maha(n+m)")) + " |")
            md.append("")
        if L in matched:
            mt = matched[L]
            md += ["### Matched success (means over seeds reaching the level; CI over prompts, 300 draws)", "",
                   "| method@level | seeds | maha | excess maha | delta norm | offdist | kl_cf | kl_cf non-day | general damage |",
                   "|---|---|---|---|---|---|---|---|---|"]
            for k, e in mt["table"].items():
                md.append(f"| {k} | {e['n_seeds_reaching']} | " + " | ".join(
                    fmt(e, m, 3) for m in ("maha", "mexc", "delta_norm", "offdist", "kl_cf", "kl_cf_nonday", "damage")) + " |")
            md += ["", "Across matched points (method x seed x level, pooled methods):", "",
                   "| statistic | estimate [95% CI] | n |", "|---|---|---|"]
            for k, e in mt["points"].items():
                md.append(f"| {k} | {e['est']:.2f} [{e['lo']:.2f}, {e['hi']:.2f}] | {e['n']} |")
            md += ["", "At equal success, within a seed, across the 4 pooled methods (does lower maha = lower kl_cf?):", "",
                   "| level % | mean Spearman(maha, kl_cf) across methods | seeds | frac. seeds where min-maha method = min-damage method |",
                   "|---|---|---|---|"]
            for lv, e in mt["perseed_spearman"].items():
                md.append(f"| {lv} | {e['mean_rho_across_methods']} | {e['n_seeds']} | {e['frac_min_maha_is_min_damage']} |")
            md.append("")
    with open(os.path.join(out, "h2_maha.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out, "h2_maha.json"), "w") as f:
        json.dump(dict(model=model, verdict=verd, overall=overall, notes=sorted(notes), n_boot=a.n_boot, results=res,
                       matched=matched), f, indent=1, default=float)

    # figure: damage (kl_cf) vs excess maha, coloured by method
    layers = sorted(ROWS)
    fig, axs = plt.subplots(1, len(layers), figsize=(4.6 * len(layers), 3.6), squeeze=False)
    prng = np.random.default_rng(0)
    for i, L in enumerate(layers):
        ax = axs[0, i]
        for m in METHODS:
            rs = [r for r in ROWS[L] if r["method"] == m]
            if not rs:
                continue
            x = np.concatenate([r["mexc"] for r in rs])
            y = np.concatenate([r["kl_cf"] for r in rs])
            ok = np.isfinite(x) & np.isfinite(y)
            x, y = x[ok], y[ok]
            sel = prng.choice(len(x), min(1500, len(x)), replace=False)
            ax.scatter(x[sel], np.maximum(y[sel], 1e-4), s=3, alpha=0.25, color=ap.COLORS[m], label=m, rasterized=True)
        ax.set_yscale("log")
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlabel("excess Mahalanobis distance")
        ax.set_ylabel("KL(cf || steer)")
        s = res[L]["pooled"]["kl_cf"]["stats"]
        ax.set_title(f"{model} L{L}{'' if verd[L]['valid'] else ' (invalid)'}\npartial rho(maha|norm) = "
                     f"{s['partial_maha|norm']['est']:.2f}", fontsize=9)
        if i == 0:
            ax.legend(fontsize=7, markerscale=3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "h2_maha.png"), dpi=130)
    print("wrote", out, overall)


if __name__ == "__main__":
    main()
