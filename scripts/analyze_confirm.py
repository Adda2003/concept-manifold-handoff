"""Confirmatory analysis (internal design notes, not in this repo): KL(cf||steer) at matched 80% success, OURS minus B3, paired bootstrap.
    python scripts/analyze_confirm.py --root <dir with 2b/ llama/ 9b/> --out results/pragya/confirm_kl
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_killtest as ak
NEW = ["planets", "elements", "fruits", "vehicles", "instruments", "bodyparts", "gender", "temperature"]
MODELS = ["2b", "llama", "9b"]


def cell(R, rng, nL):
    meta, fin, Z = R["meta"], R["finder"], R["Z"]
    o = dict(clean_acc=meta["clean_acc"], dropped_words=meta["dropped"], layers=len(Z), n_layers=nL)
    if meta["clean_acc"] < 0.7:
        o["status"] = "dropped"; return o
    if fin is None or len(Z) < nL:
        o["status"] = "INCOMPLETE"; return o
    Lh = fin["L_h"]; z0 = next(iter(Z.values())); al = z0["alphas"]
    ni, npp = z0["items"].shape[0], z0["ditems"].shape[0]
    runs = {(m, L): ak.Run(Z[L], m, al) for L in Z for m in ("B1c", "B1r", "B2", "B3")}
    for L in Z:
        runs[("B1cp", L)] = ak.Run(Z[L], "B1c", al, "B1cp"); runs[("B1rp", L)] = ak.Run(Z[L], "B1r", al, "B1rp")
    b1 = ak.sweep_pick({k: runs[k] for k in runs if k[0] in ("B1c", "B1r")})
    p3 = ak.sweep_pick({("B3", L): runs[("B3", L)] for L in Z})
    p2 = ak.sweep_pick({("B2", L): runs[("B2", L)] for L in Z})
    ours = runs[("B3", Lh)] if Lh is not None else None
    sel = dict(OURS=ours, B3=runs[p3], B2=runs[p2], B1=runs[b1])
    o.update(status="ok", L_h=Lh, detected=fin["detected"], B3_layer=p3[1], B1_pick=f"{b1[0]}@L{b1[1]}", B2_layer=p2[1],
             finder_passes=fin["cost_forward_passes"], n_items=ni)
    o["best"] = {k: (r.best() if r is not None else None) for k, r in sel.items()}
    if ours is None:
        o["verdict"] = "none"; return o
    for s in (0.5, 0.8, 0.95):
        ro, r3 = ours.at(s), sel["B3"].at(s)
        d = dict(kl_ours=ro["kl"], kl_b3=r3["kl"], dmg_ours=ro["damage"], dmg_b3=r3["damage"])
        ro_ok, r3_ok = not np.isnan(ro["alpha"]), not np.isnan(r3["alpha"])
        if ro_ok and r3_ok:
            pt, lo, hi, _ = ak.boot_diff(ours, sel["B3"], s, rng, ni, npp, what="kl")
            d.update(diff=pt, lo=lo, hi=hi, verdict="win" if hi < 0 else "loss" if lo > 0 else "tie")
            d["dmg_diff"] = ro["damage"] - r3["damage"]
        else:
            d["verdict"] = "win" if ro_ok else "loss" if r3_ok else "none"
        o[f"s{s}"] = d
    o["verdict"] = o["s0.8"]["verdict"]
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root"); ap.add_argument("--out"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(0); res = {}
    for m in MODELS:
        res[m] = {}
        for c in NEW:
            R = ak.load(a.root, m, c)
            res[m][c] = cell(R, rng, R["meta"]["n_layers"]) if R else dict(status="missing")
    lines = ["| model | concept | clean | L_h | B3 layer | KL OURS | KL B3 | diff [95% CI] | verdict@80 | v@50 | v@95 | dmg OURS-B3 |", "|" + "---|" * 12]
    cnt = {}
    for m in MODELS:
        w = l = t = n = 0
        for c in NEW:
            r = res[m][c]; v = r.get("verdict", "none") if r["status"] == "ok" else "none"
            w += v == "win"; l += v == "loss"; t += v == "tie"
            if r["status"] != "ok":
                lines.append(f"| {m} | {c} | {r.get('clean_acc', float('nan')):.2f} | | | | | | {r['status']} | | | |"); continue
            d = r["s0.8"]
            ci = f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]" if "diff" in d else "n/a"
            f = lambda s: r[f"s{s}"]["verdict"]
            dm = f"{d['dmg_diff']:+.5f}" if "dmg_diff" in d else ""
            lines.append(f"| {m} | {c} | {r['clean_acc']:.2f} | {r['L_h']} | {r['B3_layer']} | {d['kl_ours']:.3f} | {d['kl_b3']:.3f} | {ci} | {v} | {f(0.5)} | {f(0.95)} | {dm} |")
        sl = sum(1 for c in NEW if res[m][c].get("verdict") == "loss" and res[m][c]["status"] == "ok")
        cnt[m] = dict(wins=int(w), losses=int(sl), ties=int(t))
    models_ok = sum(cnt[m]["wins"] >= 6 for m in MODELS)
    confirmed = models_ok >= 2 and all(cnt[m]["losses"] <= 2 for m in MODELS)
    # effect sizes: median relative KL reduction at 80%
    eff = {}
    for m in MODELS:
        rr = [1 - res[m][c]["s0.8"]["kl_ours"] / res[m][c]["s0.8"]["kl_b3"] for c in NEW if res[m][c]["status"] == "ok" and "diff" in res[m][c]["s0.8"]]
        eff[m] = dict(median_rel_reduction=float(np.median(rr)), mean_rel_reduction=float(np.mean(rr)), n=len(rr))
    out = dict(counts=cnt, models_with_6plus_wins=int(models_ok), CONFIRMED=bool(confirmed), effect=eff, cells=res)
    json.dump(out, open(os.path.join(a.out, "results.json"), "w"), indent=1, default=lambda x: None if x != x else float(x))
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(lines) + f"\n\ncounts {cnt}\nmodels with >=6 wins: {models_ok}\nCONFIRMED: {confirmed}\neffect {eff}\n")
    print("\n".join(lines)); print(cnt, models_ok, confirmed); print(eff)


if __name__ == "__main__":
    main()
