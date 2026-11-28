"""Analysis of the kill test (scripts/killtest.py outputs) and the pre-registered go / kill rule.

Runs on CPU (laptop) on copied result folders:
    python scripts/analyze_killtest.py --root <dir with 2b/ and llama/ subfolders> --out results/pragya/killtest
Definitions: (internal design notes, not in this repo) section 1.
"""
import argparse
import glob
import json
import os

import numpy as np

CONCEPTS = ["days", "months", "countries", "colours", "numbers", "animals", "professions", "sentiment", "tense",
            "plurality"]
LEVELS = (0.5, 0.8, 0.95)
NB = int(os.environ.get("KT_NB", 1000))


def alpha_at(curve, alphas, s):
    """First alpha where the curve reaches s, linear interpolation on the rising side; nan if never."""
    hit = np.nonzero(curve >= s)[0]
    if not len(hit):
        return np.nan
    i = hit[0]
    if i == 0:
        return float(alphas[0])
    c0, c1 = curve[i - 1], curve[i]
    return float(alphas[i - 1] + (s - c0) / (c1 - c0) * (alphas[i] - alphas[i - 1]))


def interp(curve, alphas, a):
    return np.nan if np.isnan(a) else float(np.interp(a, alphas, curve))


class Run:
    """One (method, layer) result: per-item success/kl, per-passage damage, vector norm."""

    def __init__(self, z, m, alphas, dmg_key=None):
        self.succ = z[f"{m}__success"].astype(float)
        self.kl = z[f"{m}__kl_cf"].astype(float)
        self.vn = z[f"{m}__vnorm"].astype(float)
        self.dmg = z[f"{(dmg_key or m)}__damage"].astype(float)
        self.alphas = alphas

    def at(self, s, ii=None, pp=None):
        """dict(alpha, damage, kl, norm) at matched success s (resampled items ii / passages pp)."""
        su = self.succ if ii is None else self.succ[ii]
        dm = self.dmg if pp is None else self.dmg[pp]
        kl = self.kl if ii is None else self.kl[ii]
        vn = self.vn if ii is None else self.vn[ii]
        a = alpha_at(su.mean(0), self.alphas, s)
        return dict(alpha=a, damage=interp(dm.mean(0), self.alphas, a), kl=interp(kl.mean(0), self.alphas, a),
                    norm=a * vn.mean() if not np.isnan(a) else np.nan)

    def best(self, ii=None):
        su = self.succ if ii is None else self.succ[ii]
        return float(su.mean(0).max())


def load(root, model, concept):
    d = os.path.join(root, model, concept)
    if not os.path.exists(os.path.join(d, "meta.json")):
        return None
    meta = json.load(open(os.path.join(d, "meta.json")))
    fin = json.load(open(os.path.join(d, "finder.json"))) if os.path.exists(os.path.join(d, "finder.json")) else None
    Z = {}
    for f in glob.glob(os.path.join(d, "L*.npz")):
        Z[int(os.path.basename(f)[1:-4])] = dict(np.load(f))
    return dict(meta=meta, finder=fin, Z=dict(sorted(Z.items())))


def sweep_pick(runs):
    """runs: dict key -> Run. Among keys with best >= 0.8 the lowest damage at 80%, else the highest best."""
    ok = {k: r.at(0.8)["damage"] for k, r in runs.items() if r.best() >= 0.8}
    ok = {k: v for k, v in ok.items() if not np.isnan(v)}
    if ok:
        return min(ok, key=ok.get)
    return max(runs, key=lambda k: runs[k].best())


def b2_stop(b2best, layers):
    """First swept layer from which B2's best success stays < 0.5, if B2 reached >= 0.8 before."""
    b = np.array([b2best[L] for L in layers])
    for i, L in enumerate(layers):
        if (b[i:] < 0.5).all():
            return L if (b[:i] >= 0.8).any() else None
    return None


def boot_diff(r1, r2, s, rng, n_items, n_pass, what="damage"):
    """Paired bootstrap of r1 - r2 (damage at matched s, or best success). Returns (point, lo, hi, n_valid)."""
    if what == "best":
        pt = r1.best() - r2.best()
    else:
        pt = r1.at(s)[what] - r2.at(s)[what]
    ds = []
    for _ in range(NB):
        ii = rng.integers(0, n_items, n_items)
        pp = rng.integers(0, n_pass, n_pass)
        if what == "best":
            ds.append(r1.best(ii) - r2.best(ii))
        else:
            ds.append(r1.at(s, ii, pp)[what] - r2.at(s, ii, pp)[what])
    ds = np.array(ds)
    ds = ds[~np.isnan(ds)]
    if len(ds) < NB / 2:
        return pt, np.nan, np.nan, len(ds)
    return pt, float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5)), len(ds)


def boot_ci(r, s, key, rng, n_items, n_pass):
    v = [r.at(s, rng.integers(0, n_items, n_items), rng.integers(0, n_pass, n_pass))[key] for _ in range(NB)]
    v = np.array(v)
    v = v[~np.isnan(v)]
    return (np.nan, np.nan) if len(v) < NB / 2 else (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))


def analyse(R, rng):
    meta, fin, Z = R["meta"], R["finder"], R["Z"]
    out = dict(clean_acc=meta["clean_acc"], dropped_words=meta["dropped"], probe=meta["probe"],
               n_items=meta["n_items"], n_layers=meta["n_layers"])
    if meta["clean_acc"] < 0.7 or fin is None or not Z:
        out["status"] = "dropped" if meta["clean_acc"] < 0.7 else "missing"
        return out
    Lh = fin["L_h"]
    out.update(L_h=Lh, detected=fin["detected"], finder_cost=fin["cost_forward_passes"], finder_a=fin["a"],
               finder_b=fin["b"])
    any_z = next(iter(Z.values()))
    alphas = any_z["alphas"]
    n_items, n_pass = any_z["items"].shape[0], any_z["ditems"].shape[0]
    layers = sorted(Z)
    sweep = [L for L in layers]
    out["layers_done"] = layers
    runs = {}
    for L in layers:
        z = Z[L]
        for m in ("B1c", "B1r", "B2", "B3"):
            runs[(m, L)] = Run(z, m, alphas)
        runs[("B1cp", L)] = Run(z, "B1c", alphas, "B1cp")
        runs[("B1rp", L)] = Run(z, "B1r", alphas, "B1rp")
        if "OURSP__success" in z:
            runs[("OURSP", L)] = Run(z, "OURSP", alphas)
    out["best_by_layer"] = {m: {L: runs[(m, L)].best() for L in layers} for m in ("B1c", "B1r", "B2", "B3")}
    pick = {}
    pick["B1"] = sweep_pick({(m, L): runs[(m, L)] for m in ("B1c", "B1r") for L in sweep})
    pick["B2"] = sweep_pick({("B2", L): runs[("B2", L)] for L in sweep})
    pick["B3"] = sweep_pick({("B3", L): runs[("B3", L)] for L in sweep})
    sel = {k: runs[v] for k, v in pick.items()}
    sel["B1p"] = runs[(pick["B1"][0] + "p", pick["B1"][1])]
    if Lh is not None and ("B3", Lh) in runs:
        sel["OURS"] = runs[("B3", Lh)]
        if ("OURSP", Lh) in runs:
            sel["OURS+"] = runs[("OURSP", Lh)]
    out["pick"] = {k: f"{v[0]}@L{v[1]}" for k, v in pick.items()}
    out["b2_stop"] = b2_stop(out["best_by_layer"]["B2"], sweep)
    tab = {}
    for k, r in sel.items():
        row = dict(best=r.best())
        for s in LEVELS:
            at = r.at(s)
            row[s] = at
            if s == 0.8 and not np.isnan(at["alpha"]):
                row["dmg80_ci"] = boot_ci(r, s, "damage", rng, n_items, n_pass)
                row["kl80_ci"] = boot_ci(r, s, "kl", rng, n_items, n_pass)
        tab[k] = row
    out["table"] = tab
    # rule pieces
    out["crit1_detect"] = bool(fin["detected"])
    out["crit1_stop"] = bool(fin["detected"] and out["b2_stop"] is not None and abs(out["b2_stop"] - Lh) <= 2)
    if "OURS" in sel:
        o = sel["OURS"]
        out["ours_80"] = not np.isnan(o.at(0.8)["alpha"])
        b1 = sel["B1"]
        if not out["ours_80"]:
            out["dmg_vs_b1"] = dict(pass_lenient=False, pass_strict=False, note="OURS < 80%")
        elif np.isnan(b1.at(0.8)["alpha"]):
            out["dmg_vs_b1"] = dict(pass_lenient=True, pass_strict=True, note="B1 < 80%")
        else:
            pt, lo, hi, nv = boot_diff(o, b1, 0.8, rng, n_items, n_pass)
            out["dmg_vs_b1"] = dict(diff=pt, lo=lo, hi=hi, pass_lenient=bool(lo <= 0) if not np.isnan(lo) else pt <= 0,
                                    pass_strict=bool(hi < 0) if not np.isnan(hi) else False)
        # OURS vs B3 (bet addendum)
        b3 = sel["B3"]
        pt, lo, hi, _ = boot_diff(o, b3, None, rng, n_items, n_pass, what="best")
        sv = dict(diff=pt, lo=lo, hi=hi)
        if out["ours_80"] and not np.isnan(b3.at(0.8)["alpha"]):
            dpt, dlo, dhi, _ = boot_diff(o, b3, 0.8, rng, n_items, n_pass)
            dv = dict(diff=dpt, lo=dlo, hi=dhi)
        else:
            dv = dict(diff=np.nan, lo=np.nan, hi=np.nan, note="OURS or B3 < 80%")
        better = (not np.isnan(sv["lo"]) and sv["lo"] > 0) or (not np.isnan(dv["hi"]) and dv["hi"] < 0) or \
                 (out["ours_80"] and np.isnan(b3.at(0.8)["alpha"]))
        worse = (not np.isnan(sv["hi"]) and sv["hi"] < 0) or (not np.isnan(dv["lo"]) and dv["lo"] > 0)
        out["vs_b3"] = dict(success=sv, damage=dv, better=bool(better), worse=bool(worse))
    else:
        out["ours_80"] = False
        out["dmg_vs_b1"] = dict(pass_lenient=False, pass_strict=False, note="no OURS layer")
    out["status"] = "ok"
    return out


def f(x, nd=3):
    return "n/r" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="2b,llama")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    allres, lines = {}, []
    verdict = {}
    for model in a.models.split(","):
        res = {}
        for c in CONCEPTS:
            R = load(a.root, model, c)
            res[c] = analyse(R, rng) if R else dict(status="missing")
        allres[model] = res
        ok = [c for c in CONCEPTS if res[c].get("status") == "ok"]
        n_det = sum(res[c].get("crit1_detect", False) for c in CONCEPTS)
        n_stop = sum(res[c].get("crit1_stop", False) for c in CONCEPTS)
        n_80 = sum(res[c].get("ours_80", False) for c in CONCEPTS)
        n_dmg = sum(res[c].get("dmg_vs_b1", {}).get("pass_lenient", False) for c in CONCEPTS)
        n_dmg_s = sum(res[c].get("dmg_vs_b1", {}).get("pass_strict", False) for c in CONCEPTS)
        n_b3b = sum(res[c].get("vs_b3", {}).get("better", False) for c in CONCEPTS)
        n_b3w = sum(res[c].get("vs_b3", {}).get("worse", False) for c in CONCEPTS)
        go = n_det >= 7 and n_stop >= 7 and n_80 >= 7 and n_dmg >= 6
        verdict[model] = dict(n_ok=len(ok), detected=n_det, b2_stop_within2=n_stop, ours_80=n_80,
                              dmg_le_b1=n_dmg, dmg_lt_b1_strict=n_dmg_s, ours_better_b3=n_b3b,
                              ours_worse_b3=n_b3w, go=go)
        lines.append(f"\n## {model}\n")
        lines.append("| concept | clean acc | L_h (det.) | B2 stop | B1 pick | B2 pick | B3 pick | OURS best | "
                     "dmg@80 OURS | dmg@80 B1 | dmg@80 B1p | dmg@80 B2 | dmg@80 B3 | OURS-B1 dmg [CI] | "
                     "KL@80 OURS / B1 / B3 | norm@80 OURS / B1 / B3 | vs B3 |")
        lines.append("|" + "---|" * 17)
        for c in CONCEPTS:
            r = res[c]
            if r.get("status") != "ok":
                lines.append(f"| {c} | {f(r.get('clean_acc'))} | {r.get('status')} |" + " |" * 15)
                continue
            t = r["table"]

            def g(k, key="damage", s=0.8):
                return f(t[k][s][key], 4) if k in t else "-"
            d = r["dmg_vs_b1"]
            dd = f"{f(d.get('diff'), 4)} [{f(d.get('lo'), 4)},{f(d.get('hi'), 4)}]" if "diff" in d else d.get("note")
            vb = r.get("vs_b3", {})
            vbs = "better" if vb.get("better") else ("worse" if vb.get("worse") else "tie")
            lines.append(
                f"| {c} | {f(r['clean_acc'])} | {r['L_h']} ({'y' if r['detected'] else 'n'}) | {r['b2_stop']} | "
                f"{r['pick']['B1']} | {r['pick']['B2']} | {r['pick']['B3']} | {f(t['OURS']['best']) if 'OURS' in t else '-'} | "
                f"{g('OURS')} | {g('B1')} | {g('B1p')} | {g('B2')} | {g('B3')} | {dd} | "
                f"{g('OURS', 'kl')} / {g('B1', 'kl')} / {g('B3', 'kl')} | "
                f"{g('OURS', 'norm', 0.8)[:6]} / {g('B1', 'norm')[:6]} / {g('B3', 'norm')[:6]} | {vbs} |")
        v = verdict[model]
        lines.append(f"\nRule counts ({model}): hand-off detected {v['detected']}/10 (need 7); B2 stop within +-2 "
                     f"{v['b2_stop_within2']}/10 (need 7); OURS reaches 80% {v['ours_80']}/10 (need 7); OURS damage "
                     f"<= B1 (CI) {v['dmg_le_b1']}/10 (need 6; strict {v['dmg_lt_b1_strict']}); OURS better than B3 "
                     f"{v['ours_better_b3']}/10, worse {v['ours_worse_b3']}/10. -> {'pass' if v['go'] else 'FAIL'}")
    final = "GO" if all(v["go"] for v in verdict.values()) else "KILL"
    lines.insert(0, f"# Kill test results\n\nVerdict (pre-registered rule, both models): **{final}**\n")
    with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, np.bool_):
            return bool(o)
        return o
    with open(os.path.join(a.out, "results.json"), "w") as fh:
        json.dump(clean(dict(verdict=verdict, final=final, per_concept=allres)), fh, indent=1)
    plot(allres, a.out)
    print("\n".join(lines))


def plot(allres, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    for model, res in allres.items():
        fig, axs = plt.subplots(2, 5, figsize=(20, 7), sharey=True)
        for ax, c in zip(axs.flat, CONCEPTS):
            r = res[c]
            ax.set_title(c)
            if r.get("status") != "ok":
                ax.text(0.5, 0.5, r.get("status", "missing"), ha="center")
                continue
            ax.plot(r["finder_a"], label="patch concept tok", color="#1f77b4")
            ax.plot(r["finder_b"], label="patch readout tok", color="#d62728")
            for m, col, ls in (("B2", "#1f77b4", "--"), ("B3", "#d62728", "--"), ("B1c", "#555555", ":")):
                bl = r["best_by_layer"][m]
                ax.plot([int(k) for k in bl], list(bl.values()), ls, color=col, label=f"{m} best")
            if r["L_h"] is not None:
                ax.axvline(r["L_h"], color="k", lw=0.8)
            ax.set_xlabel("layer")
        axs.flat[0].legend(fontsize=7)
        fig.suptitle(f"{model}: patching (solid) and best steering success (dashed) per layer; line = L_h")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"layers_{model}.png"), dpi=110)
        plt.close(fig)


if __name__ == "__main__":
    main()
