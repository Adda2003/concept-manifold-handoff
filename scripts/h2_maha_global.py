"""Check D: does leaving the model's normal activation distribution (maha_global) predict damage beyond push size?

    python scripts/h2_maha_global.py --results results/phase2b/2b results/phase2b/9b [--n-boot 1000] [--procs 8]

maha_global = Mahalanobis distance of the steered state to the POOLED clean distribution at the layer (Ledoit-Wolf,
top-50 PCA), stored per item x alpha ('maha_global') and per passage x shift x alpha ('damage_maha_global').
Targets: kl_cf, kl_cf_nonday (item x alpha rows, bootstrap over items) and general passage NLL damage (cell = run x
shift x alpha rows, bootstrap over cells; sensitivity: bootstrap over (seed, shift) trajectories). Primary maha_global for
general damage = the passage-state value (mean over the passages of that cell); sensitivity = item-state value.
Writes <results>/analysis/h2_maha_global.{md,json,png} for each results dir; the verdict combines all dirs.
Self-contained (no import of other project scripts).
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import re
import warnings

import numpy as np
from scipy.stats import rankdata
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
POOL = ("circle", "circle4", "circle6", "circlecurve", "path", "meandiff")  # all non-random methods in phase 2b
COLORS = dict(circle="#999999", circle4="#e69f00", circle6="#d55e00", circlecurve="#cc79a7", path="#009e73",
              meandiff="#0072b2", random="#000000")
VALID = {("2b", 12), ("9b", 20), ("9b", 31)}
ROWS = {}
TARGETS = ("kl_cf", "kl_cf_nonday", "gen_pass", "gen_item", "gen_pass_clus")
TITLES = dict(kl_cf="damage = KL(cf || steer) (item x alpha rows; bootstrap over items)",
              kl_cf_nonday="damage = KL non-day (item x alpha rows; bootstrap over items)",
              gen_pass="damage = general passage NLL increase, cell level, maha_global of the PASSAGE states (PRIMARY; "
                       "bootstrap over cells)",
              gen_item="damage = general passage NLL increase, cell level, maha_global of the test-ITEM states "
                       "(sensitivity; bootstrap over cells)",
              gen_pass_clus="as the primary, but bootstrap over (seed, shift) trajectories (sensitivity)")


# ------------------------------------------------------------------ weighted rank helpers
def _prep_rank(x):
    order = np.argsort(x, kind="stable")
    xs = x[order]
    gid = np.cumsum(np.r_[True, xs[1:] != xs[:-1]]) - 1
    return order, gid


def _wrank(prep, w):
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


def _wstd(x, w):
    s = np.sqrt(_wmean((x - _wmean(x, w)) ** 2, w))
    return (x - _wmean(x, w)) / s if s > 1e-300 else np.full(len(x), np.nan)


def _resid(a, Bs, w):
    A = np.column_stack([np.ones(len(a))] + list(Bs))
    sw = np.sqrt(w)
    beta = np.linalg.lstsq(A * sw[:, None], a * sw, rcond=None)[0]
    return a - A @ beta


def _shift_log(x):
    ex = np.asarray(x, float) - np.nanmin(x)
    return np.log(ex + 1e-3 * max(np.nanmax(ex), 1e-12))


def columns(dmg, norm, mg, mgx, cl):
    dmg, norm, mg, mgx, cl = (np.asarray(v, float) for v in (dmg, norm, mg, mgx, cl))
    ok = np.isfinite(dmg) & np.isfinite(norm) & np.isfinite(mg) & np.isfinite(mgx)
    dmg, norm, mg, mgx, cl = dmg[ok], norm[ok], mg[ok], mgx[ok], cl[ok]
    return dict(dmg=dmg, norm=norm, mg=mg, mgx=mgx, cl=cl, ly=np.log(np.maximum(dmg, 0) + 1e-6),
                lnorm=np.log(np.maximum(norm, 0) + 1e-6), lmg=np.log(np.maximum(mg, 0) + 1e-6), lmgx=_shift_log(mgx))


def stats(d, preps, w):
    rk = {k: _wrank(preps[k], w) for k in ("dmg", "norm", "mg", "mgx")}
    out = {}
    for k in ("norm", "mg", "mgx"):
        out["rho_" + k] = _wcorr(rk["dmg"], rk[k], w)
    out["collin_rho(norm,mg)"] = _wcorr(rk["norm"], rk["mg"], w)
    out["collin_rho(norm,mgx)"] = _wcorr(rk["norm"], rk["mgx"], w)

    def part(a, b, c):
        return _wcorr(_resid(rk[a], [rk[c]], w), _resid(rk[b], [rk[c]], w), w)
    for m in ("mg", "mgx"):
        out[f"partial_{m}|norm"] = part("dmg", m, "norm")
        out[f"partial_norm|{m}"] = part("dmg", "norm", m)
    sw = np.sqrt(w)
    for tag, y, X in (("", _wstd(d["ly"], w), {c: _wstd(d["l" + c], w) for c in ("norm", "mg", "mgx")}),
                      ("rank_", _wstd(rk["dmg"], w), {c: _wstd(rk[c], w) for c in ("norm", "mg", "mgx")})):
        def ols(cols):
            A = np.column_stack([np.ones(len(y))] + [X[c] for c in cols])
            if not np.isfinite(A).all() or not np.isfinite(y).all():
                return np.nan
            beta = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)[0]
            res = y - A @ beta
            return float(1 - (w * res ** 2).sum() / (w * y ** 2).sum())
        out[f"{tag}r2_norm"] = ols(["norm"])
        out[f"{tag}r2_mg"] = ols(["mg"])
        out[f"{tag}r2_norm+mg"] = ols(["norm", "mg"])
        out[f"{tag}r2_norm+mgx"] = ols(["norm", "mgx"])
        out[f"{tag}r2_gain(mg)"] = out[f"{tag}r2_norm+mg"] - out[f"{tag}r2_norm"]
        out[f"{tag}r2_gain(mgx)"] = out[f"{tag}r2_norm+mgx"] - out[f"{tag}r2_norm"]
    return out


def get(rs, t):
    cc = lambda k: np.concatenate([r[k] for r in rs])  # noqa: E731
    if t in ("kl_cf", "kl_cf_nonday"):
        return columns(cc(t), cc("norm"), cc("mg"), cc("mgx"), cc("item"))
    c = {k: np.concatenate([r["cells"][k] for r in rs]) for k in ("gen", "norm", "mg_pass", "mgx_pass", "mg_item", "mgx_item")}
    ids = np.concatenate([r["cell_id"] for r in rs])
    if t == "gen_item":
        return columns(c["gen"], c["norm"], c["mg_item"], c["mgx_item"], ids)
    cl = np.concatenate([r["traj_id"] for r in rs]) if t == "gen_pass_clus" else ids
    return columns(c["gen"], c["norm"], c["mg_pass"], c["mgx_pass"], cl)


def group(args):
    L, g, t, n_boot, seed = args
    rs = [r for r in ROWS[L] if (g == "pooled" and r["method"] in POOL) or r["method"] == g]
    rng = np.random.default_rng(seed)
    d = get(rs, t)
    n = len(d["dmg"])
    ids, inv = np.unique(d["cl"], return_inverse=True)
    if n < 10 or len(ids) < 5:
        return (L, g, t, dict(n_points=int(n), n_clusters=int(len(ids)), stats={}))
    preps = {k: _prep_rank(d[k]) for k in ("dmg", "norm", "mg", "mgx")}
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
    return (L, g, t, dict(n_points=int(n), n_clusters=int(len(ids)), stats=st))


# ------------------------------------------------------------------ matched norm (general damage, cell level)
def _strat_rho(dmg, mg, bins, nb):
    a, b = np.zeros(len(dmg)), np.zeros(len(dmg))
    for k in range(nb):
        s = bins == k
        if s.sum() < 3:
            a[s] = b[s] = np.nan
            continue
        a[s] = (rankdata(dmg[s]) - 0.5) / s.sum() - 0.5
        b[s] = (rankdata(mg[s]) - 0.5) / s.sum() - 0.5
    ok = np.isfinite(a)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 5 else np.nan


def _adj(x, bins, meth, nb, methods):
    """Per method: mean over its cells of (x - mean of x over all cells in the same norm bin)."""
    bm = np.array([x[bins == k].mean() if (bins == k).any() else np.nan for k in range(nb)])
    r = x - bm[bins]
    return np.array([r[meth == m].mean() if (meth == m).any() else np.nan for m in methods])


def matched_norm(rs, n_boot, rng, nb=10):
    c = {k: np.concatenate([r["cells"][k] for r in rs]) for k in ("gen", "norm", "mg_pass")}
    meth = np.concatenate([[r["method"]] * len(r["cells"]["gen"]) for r in rs])
    ok = np.isfinite(c["gen"]) & np.isfinite(c["norm"]) & np.isfinite(c["mg_pass"])
    dmg, norm, mg, meth = c["gen"][ok], np.log(c["norm"][ok] + 1e-6), c["mg_pass"][ok], meth[ok]
    lmg = np.log(mg + 1e-6)
    edges = np.quantile(norm, np.linspace(0, 1, nb + 1)[1:-1])
    bins = np.searchsorted(edges, norm)
    methods = [m for m in POOL if (meth == m).any()]

    def one(idx):
        b = bins[idx]
        am, ad = _adj(lmg[idx], b, meth[idx], nb, methods), _adj(dmg[idx], b, meth[idx], nb, methods)
        okm = np.isfinite(am) & np.isfinite(ad)
        rho_m = float(np.corrcoef(rankdata(am[okm]), rankdata(ad[okm]))[0, 1]) if okm.sum() >= 4 else np.nan
        return _strat_rho(dmg[idx], lmg[idx], b, nb), am, ad, rho_m
    p = one(np.arange(len(dmg)))
    B = [one(rng.integers(0, len(dmg), len(dmg))) for _ in range(n_boot)]

    def ci(i, j=None):
        v = np.array([(x[i] if j is None else x[i][j]) for x in B])
        return float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))
    res = dict(n=int(len(dmg)), n_bins=nb, bin_edges_lognorm=[float(e) for e in edges],
               stratified_rho_mg_dmg=dict(est=p[0], lo=ci(0)[0], hi=ci(0)[1]),
               method_level_spearman_adj_mg_vs_adj_dmg=dict(est=p[3], lo=ci(3)[0], hi=ci(3)[1], n_methods=len(methods)),
               methods={})
    for j, m in enumerate(methods):
        res["methods"][m] = dict(n_cells=int((meth == m).sum()), adj_log_mg=dict(est=float(p[1][j]), lo=ci(1, j)[0], hi=ci(1, j)[1]),
                                 adj_damage=dict(est=float(p[2][j]), lo=ci(2, j)[0], hi=ci(2, j)[1]))
    return res


# ------------------------------------------------------------------ loading
def load_rows(results):
    rows, nid = {}, {}
    for f in sorted(glob.glob(os.path.join(results, "L*_*_s*.npz"))):
        m = re.match(r"L(\d+)_(\w+)_s(\d+)\.npz$", os.path.basename(f))
        if not m:
            continue
        L, meth, seed = int(m[1]), m[2], int(m[3])
        with np.load(f) as fh:
            z = {k: fh[k] for k in fh.files}
        al = z["alphas"]
        assert al[0] == 0
        pos = al > 0
        A = int(pos.sum())
        item = np.array([nid.setdefault((L, seed, int(p), int(s)), len(nid)) for p, s in zip(z["prompt"], z["shift"])])
        mg0 = z["maha_global"][:, [0]]
        rec = dict(method=meth, seed=seed, item=np.repeat(item, A), norm=z["delta_norm"][:, pos].ravel(),
                   mg=z["maha_global"][:, pos].ravel(), mgx=(z["maha_global"][:, pos] - mg0).ravel(),
                   kl_cf=z["kl_cf"][:, pos].ravel(), kl_cf_nonday=z["kl_cf_nonday"][:, pos].ravel())
        cells = {k: [] for k in ("norm", "gen", "mg_pass", "mgx_pass", "mg_item", "mgx_item")}
        cid, tid = [], []
        for ki, s in enumerate(z["shifts"]):
            sel = z["shift"] == s
            if not sel.any():
                continue
            for a_i in np.where(pos)[0]:
                cells["norm"].append(z["delta_norm"][sel, a_i].mean())
                cells["gen"].append(z["damage"][:, ki, a_i].mean())
                cells["mg_pass"].append(z["damage_maha_global"][:, ki, a_i].mean())
                cells["mgx_pass"].append((z["damage_maha_global"][:, ki, a_i] - z["damage_maha_global"][:, ki, 0]).mean())
                cells["mg_item"].append(z["maha_global"][sel, a_i].mean())
                cells["mgx_item"].append((z["maha_global"][sel, a_i] - mg0[sel, 0]).mean())
                cid.append(nid.setdefault((L, "cell", meth, seed, int(s), int(a_i)), len(nid)))
                tid.append(nid.setdefault((L, "traj", seed, int(s)), len(nid)))
        rec["cells"] = {k: np.array(v) for k, v in cells.items()}
        rec["cell_id"], rec["traj_id"] = np.array(cid), np.array(tid)
        rows.setdefault(L, []).append(rec)
    return rows


def fmt(s, k, p=2):
    if not s or k not in s or not np.isfinite(s[k]["est"]):
        return "n/a"
    return f"{s[k]['est']:.{p}f} [{s[k]['lo']:.{p}f}, {s[k]['hi']:.{p}f}]"


def verdict(allres):
    """allres[(model, L)] = res[L]. Fixed rule (see CHECK_D_MAHAGLOBAL.md)."""
    blocks, ci_pos, ci_zero, gain_ok = {}, 0, 0, 0
    for (model, L), r in sorted(allres.items()):
        if (model, L) not in VALID:
            continue
        s = r["pooled"]["gen_pass"]["stats"]
        p, gn = s["partial_mg|norm"], s["r2_gain(mg)"]
        pos, zero, g_ok = p["lo"] > 0, (p["lo"] <= 0 <= p["hi"]), gn["est"] >= 0.05
        ci_pos += pos
        ci_zero += zero
        gain_ok += g_ok
        blocks[f"{model} L{L}"] = dict(partial_mg_given_norm=p, r2_gain=gn, ci_above_0=bool(pos), ci_includes_0=bool(zero),
                                       gain_ge_0p05=bool(g_ok))
    if ci_pos >= 2 and gain_ok >= 2:
        v = "off-distribution SUPPORTED"
    elif ci_zero >= 2:
        v = "off-distribution NOT SUPPORTED"
    else:
        v = "MIXED"
    return dict(verdict=v, n_blocks_ci_above_0=int(ci_pos), n_blocks_gain_ge_0p05=int(gain_ok), n_blocks_ci_includes_0=int(ci_zero),
                blocks=blocks)


def write_model(model, out, res, matched, n_boot, ver, rows):
    md = [f"# Check D ({model}): maha_global vs damage, controlling for push size (delta_norm)", "",
          "maha_global = Mahalanobis distance of the steered state to the pooled clean distribution at the layer (Ledoit-Wolf, "
          "top-50 PCA). excess = maha_global - value at alpha = 0 (same item, or same run x shift for the passage states). "
          "Rows: item x alpha > 0 (kl targets) or run x shift x alpha > 0 cells (general passage NLL increase; norm = mean "
          "delta_norm of that shift's test items; passage maha_global = mean over the passages). Partial rho = Spearman after "
          "residualising the ranks on the control. R2 = OLS on log(damage + 1e-6) with standardised log predictors (rank R2 = "
          f"the same on ranks). 95% bootstrap CIs, {n_boot} draws. pooled = circle, circle4, circle6, circlecurve, path, meandiff "
          "(phase 2b has no random or sae runs). 2b L20 not in phase 2b.", "",
          f"## Verdict (all blocks): {ver['verdict']}", "",
          f"Rule fixed beforehand: supported if pooled partial rho(maha_global | norm) for general damage has CI > 0 in >= 2 of 3 "
          f"blocks AND R2(norm+maha_global) - R2(norm) >= 0.05 in >= 2 blocks; not supported if the CI includes 0 in >= 2 blocks; "
          f"else mixed. Result: CI > 0 in {ver['n_blocks_ci_above_0']}/3, CI includes 0 in {ver['n_blocks_ci_includes_0']}/3, "
          f"R2 gain >= 0.05 in {ver['n_blocks_gain_ge_0p05']}/3 (blocks 2b L12, 9b L20, 9b L31, primary target gen_pass).", ""]
    for L in sorted(res):
        tag = "" if (model, L) in VALID else " (not a valid block)"
        md += [f"## Block {model} L{L}{tag}", ""]
        for t in TARGETS:
            md += [f"### {TITLES[t]}", "",
                   "| group | n pts / clusters | rho norm | rho maha_global | rho excess mg | rho(norm, mg) | partial mg given norm | "
                   "partial norm given mg | partial excess mg given norm | partial norm given excess mg |",
                   "|---|---|---|---|---|---|---|---|---|---|"]
            for g, v in res[L].items():
                if t not in v:
                    continue
                s = v[t]["stats"]
                md.append(f"| {g} | {v[t]['n_points']} / {v[t]['n_clusters']} | {fmt(s, 'rho_norm')} | {fmt(s, 'rho_mg')} | "
                          f"{fmt(s, 'rho_mgx')} | {fmt(s, 'collin_rho(norm,mg)')} | {fmt(s, 'partial_mg|norm')} | "
                          f"{fmt(s, 'partial_norm|mg')} | {fmt(s, 'partial_mgx|norm')} | {fmt(s, 'partial_norm|mgx')} |")
            md += ["", "R2 (log-OLS) and rank R2:", "",
                   "| group | R2 norm | R2 mg | R2 norm+mg | gain (mg) | R2 norm+excess mg | gain (excess mg) | rank R2 norm | "
                   "rank R2 norm+mg | rank gain (mg) |", "|---|---|---|---|---|---|---|---|---|---|"]
            for g, v in res[L].items():
                if t not in v:
                    continue
                s = v[t]["stats"]
                md.append(f"| {g} | " + " | ".join(fmt(s, k) for k in (
                    "r2_norm", "r2_mg", "r2_norm+mg", "r2_gain(mg)", "r2_norm+mgx", "r2_gain(mgx)", "rank_r2_norm",
                    "rank_r2_norm+mg", "rank_r2_gain(mg)")) + " |")
            md.append("")
        if L in matched:
            mt = matched[L]
            md += ["### Matched push size (general damage, cell level, primary maha_global)", "",
                   f"Cells pooled over methods are cut into {mt['n_bins']} equal-count bins of log delta_norm (n = {mt['n']}). "
                   f"Stratified rho (rank damage vs rank maha_global within bins, pooled): "
                   f"{mt['stratified_rho_mg_dmg']['est']:.2f} [{mt['stratified_rho_mg_dmg']['lo']:.2f}, "
                   f"{mt['stratified_rho_mg_dmg']['hi']:.2f}]. Method-level Spearman between the methods' norm-adjusted "
                   f"log maha_global and norm-adjusted damage (n = {mt['method_level_spearman_adj_mg_vs_adj_dmg']['n_methods']} "
                   f"methods): {mt['method_level_spearman_adj_mg_vs_adj_dmg']['est']:.2f} "
                   f"[{mt['method_level_spearman_adj_mg_vs_adj_dmg']['lo']:.2f}, {mt['method_level_spearman_adj_mg_vs_adj_dmg']['hi']:.2f}]. "
                   "Adjusted = mean over the method's cells of (value - mean over all cells in the same norm bin); positive = "
                   "above the other methods at equal push size.", "",
                   "| method | n cells | norm-adjusted log maha_global | norm-adjusted general damage (NLL) |", "|---|---|---|---|"]
            for m, e in mt["methods"].items():
                md.append(f"| {m} | {e['n_cells']} | {fmt(e, 'adj_log_mg', 3)} | {fmt(e, 'adj_damage', 4)} |")
            md.append("")
    with open(os.path.join(out, "h2_maha_global.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(out, "h2_maha_global.json"), "w") as f:
        json.dump(dict(model=model, verdict=ver, n_boot=n_boot, results=res, matched_norm=matched), f, indent=1, default=float)
    layers = sorted(rows)
    fig, axs = plt.subplots(2, len(layers), figsize=(4.8 * len(layers), 7), squeeze=False)
    for i, L in enumerate(layers):
        rs = [r for r in rows[L] if r["method"] in POOL]
        for m in POOL:
            rr = [r for r in rs if r["method"] == m]
            if not rr:
                continue
            c = {k: np.concatenate([r["cells"][k] for r in rr]) for k in ("gen", "norm", "mg_pass")}
            axs[0, i].scatter(c["norm"], np.maximum(c["gen"], 1e-4), s=4, alpha=0.4, color=COLORS[m], label=m, rasterized=True)
        axs[0, i].set_xscale("log")
        axs[0, i].set_yscale("log")
        axs[0, i].set_xlabel("delta norm")
        axs[0, i].set_ylabel("general damage (NLL increase)")
        s = res[L]["pooled"]["gen_pass"]["stats"]
        axs[0, i].set_title(f"{model} L{L}: partial rho(mg|norm) = {s['partial_mg|norm']['est']:.2f}", fontsize=9)
        if i == 0:
            axs[0, i].legend(fontsize=7, markerscale=3)
        d = get(rs, "gen_pass")
        rk = {k: rankdata(d[k]) / len(d[k]) for k in ("dmg", "norm", "mg")}
        w = np.ones(len(d["dmg"]))
        ry, rm = _resid(rk["dmg"], [rk["norm"]], w), _resid(rk["mg"], [rk["norm"]], w)
        mm = np.concatenate([[r["method"]] * len(r["cells"]["gen"]) for r in rs])
        okk = np.isfinite(np.concatenate([r["cells"]["gen"] for r in rs])) & np.isfinite(
            np.concatenate([r["cells"]["norm"] for r in rs])) & np.isfinite(np.concatenate([r["cells"]["mg_pass"] for r in rs])) & \
            np.isfinite(np.concatenate([r["cells"]["mgx_pass"] for r in rs]))
        mm = mm[okk]
        for m in POOL:
            sel = mm == m
            axs[1, i].scatter(rm[sel], ry[sel], s=4, alpha=0.4, color=COLORS[m], rasterized=True)
        axs[1, i].set_xlabel("rank maha_global | norm (residual)")
        axs[1, i].set_ylabel("rank general damage | norm (residual)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "h2_maha_global.png"), dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--targets", nargs="*", default=list(TARGETS))
    ap.add_argument("--layers", nargs="*", type=int, default=None)
    ap.add_argument("--tag", default=None, help="compute only (targets, layers) and save analysis/part_<tag>.json")
    ap.add_argument("--merge", action="store_true", help="assemble part_*.json files, verdict, md/json/png")
    a = ap.parse_args()
    allres, per_model = {}, {}
    for rdir in a.results:
        model = os.path.basename(os.path.normpath(rdir))
        out = os.path.join(rdir, "analysis")
        os.makedirs(out, exist_ok=True)
        ROWS.clear()
        ROWS.update(load_rows(rdir))
        res, matched = {}, {}
        if a.merge:
            for f in sorted(glob.glob(os.path.join(out, "part_*.json"))):
                pj = json.load(open(f))
                for L, gd in pj["res"].items():
                    for g, td in gd.items():
                        res.setdefault(int(L), {}).setdefault(g, {}).update(td)
                for L, v in pj["matched"].items():
                    matched[int(L)] = v
        else:
            layers = [L for L in sorted(ROWS) if a.layers is None or L in a.layers]
            tasks = []
            for L in layers:
                gs = ["pooled"] + [m for m in POOL if any(r["method"] == m for r in ROWS[L])]
                for g in gs:
                    for t in a.targets:
                        tasks.append((L, g, t, a.n_boot, 1000 * L + len(tasks)))
            tasks.sort(key=lambda x: (x[1] != "pooled", x[2] not in ("kl_cf", "kl_cf_nonday")))  # heavy pooled item tasks first
            print(model, len(tasks), "tasks", flush=True)
            with mp.get_context("fork").Pool(a.procs) as pool:
                for L, g, t, v in pool.imap_unordered(group, tasks):
                    res.setdefault(L, {}).setdefault(g, {})[t] = v
                    print("done", model, L, g, t, flush=True)
            if "gen_pass" in a.targets:
                matched = {L: matched_norm([r for r in ROWS[L] if r["method"] in POOL], a.n_boot, np.random.default_rng(L))
                           for L in layers}
                print("matched done", model, flush=True)
            if a.tag:
                json.dump(dict(res=res, matched=matched), open(os.path.join(out, f"part_{a.tag}.json"), "w"), default=float)
                print("saved part", a.tag, flush=True)
        for L in res:
            allres[(model, L)] = res[L]
        per_model[model] = (rdir, res, matched, dict(ROWS))
    if a.tag and not a.merge:
        return
    ver = verdict(allres)
    print("VERDICT", json.dumps(ver, default=float), flush=True)
    for model, (rdir, res, matched, rows) in per_model.items():
        out = os.path.join(rdir, "analysis")
        write_model(model, out, res, matched, a.n_boot, ver, rows)
        print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
