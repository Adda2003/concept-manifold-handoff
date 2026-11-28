"""Laptop analysis of scripts/engels_reconcile.py outputs (numpy only); (internal design notes, not in this repo).

    python scripts/engels_analyze.py results/pragya/engels        # folder with theirs/<tag>/*.npz, ours/<tag>/*.npz

Writes <root>/analysis/{theirs_layers.csv, theirs_summary.md, ours_summary.md, ours_arms.csv}.
"""
import glob
import json
import os
import sys

import numpy as np

Z96 = 2.054


def ci(x):
    x = np.asarray(x, dtype=np.float64)
    return x.mean(), Z96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def load(f):
    z = np.load(f, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"]))
    d["arms"] = [str(a) for a in d["arms"]]
    return d


# ----------------------------------------------------------------------------------------------- their setup
def theirs(root, out):
    rows, summ = [], []
    for td in sorted(glob.glob(os.path.join(root, "theirs", "*"))):
        tag = os.path.basename(td)
        for con in ("days", "months"):
            fs = sorted(glob.glob(os.path.join(td, f"{con}_B*.npz")))
            if not fs:
                continue
            per = []
            for f in fs:
                d = load(f)
                arms, b, nb = d["arms"], d["meta"]["block"], d["meta"]["n_blocks"]
                rec = dict(tag=tag, concept=con, block=b, depth=(b + 1) / nb, engels_layer=b + 1,
                           acc=d["meta"]["accuracy"]["classes_space"], **{
                               k: d["meta"]["geometry"][k] for k in ("probe5_r2", "probe5_evr", "code_offset_norm",
                                                                     "tq_norm", "plane_overlap")})
                for sub, mask in (("all", np.ones(len(d["J"]), bool)), ("ok", d["clean_ok"] & d["cf_ok"])):
                    for key in ("ld_sp", "ld_ns"):
                        L = d[key][:, mask]
                        m = L.mean(1)
                        den = m[0] - m[arms.index("patch_all")]
                        for i, a in enumerate(arms):
                            rec[f"{sub}_{key}_{a}"] = m[i]
                            rec[f"{sub}_{key}_ci_{a}"] = ci(L[i])[1]
                            rec[f"{sub}_EF{key[2:]}_{a}"] = (m[0] - m[i]) / den if abs(den) > 1e-6 else np.nan
                    for i, a in enumerate(arms):
                        rec[f"{sub}_top1_{a}"] = d["top1"][i, mask].mean()
                per.append(rec)
            rows += per
            arms = load(fs[0])["arms"]
            pa = np.array([r["all_top1_patch_all"] for r in per])
            pre = [r for r, v in zip(per, pa) if v >= 0.8 * pa.max()]
            s = dict(tag=tag, concept=con, n_blocks_run=len(per), pre_blocks=[r["block"] for r in pre],
                     acc=per[0]["acc"])
            for a in arms:
                s[f"EF_{a}"] = float(np.nanmean([r[f"all_EF_sp_{a}"] for r in pre]))
                s[f"EFns_{a}"] = float(np.nanmean([r[f"all_EF_ns_{a}"] for r in pre]))
                s[f"top1_{a}"] = float(np.mean([r[f"all_top1_{a}"] for r in pre]))
                s[f"EFok_{a}"] = float(np.nanmean([r[f"ok_EF_sp_{a}"] for r in pre]))
            s["frac_pre_blocks_engels_EF>=0.5"] = float(np.mean([r["all_EF_sp_engels"] >= 0.5 for r in pre]))
            drop = [r["block"] for r in per if r["all_EF_sp_engels"] < 0.5 and r["block"] > min(s["pre_blocks"])]
            s["first_block_engels_EF<0.5"] = drop[0] if drop else None
            s["probe5_r2"] = float(np.mean([r["probe5_r2"] for r in pre]))
            s["code_offset/tq"] = float(np.mean([r["code_offset_norm"] / r["tq_norm"] for r in pre]))
            summ.append(s)
    if not rows:
        return []
    keys = list(rows[0].keys())
    with open(os.path.join(out, "theirs_layers.csv"), "w") as fh:
        fh.write(",".join(keys) + "\n")
        for r in rows:
            fh.write(",".join(f"{r.get(k, '')}" if not isinstance(r.get(k), float) else f"{r[k]:.4f}"
                              for k in keys) + "\n")
    show = ["pca5_replace", "mean_ablate", "engels", "engels_code", "engels_r2", "engels_k20", "circle_keep",
            "probe_add", "cplane_replace", "ours_circle", "ours_circle_a2", "ours_span", "meandiff"]
    with open(os.path.join(out, "theirs_summary.md"), "w") as fh:
        fh.write("Their setup, means over pre-hand-off blocks (patch_all top-1 >= 0.8 x max). EF = effect fraction "
                 "of the space-token logit difference relative to whole-residual patching; EFns = no-space tokens "
                 "(their code); EFok = clean-correct pairs only; top1 = argmax over class tokens = new answer.\n\n")
        fh.write("| model | concept | acc | pre blocks | metric | " + " | ".join(show) + " |\n")
        fh.write("|---|---|---|---|---|" + "---|" * len(show) + "\n")
        for s in summ:
            pb = s["pre_blocks"]
            for met in ("EF", "EFns", "EFok", "top1"):
                fh.write(f"| {s['tag']} | {s['concept']} | {s['acc']:.2f} | {pb[0]}-{pb[-1]} ({len(pb)}) | {met} | "
                         + " | ".join(f"{s[f'{met}_{a}']:.2f}" for a in show) + " |\n")
        fh.write("\n")
        for s in summ:
            fh.write(f"- {s['tag']} {s['concept']}: engels EF >= 0.5 on {s['frac_pre_blocks_engels_EF>=0.5']:.2f} of "
                     f"pre blocks; first later block with engels EF < 0.5: {s['first_block_engels_EF<0.5']}; probe5 R2 "
                     f"{s['probe5_r2']:.2f}; |code offset| / |t| {s['code_offset/tq']:.2f}\n")
    return summ


# ----------------------------------------------------------------------------------------------- our setup
def interp_kl(sc_curve, kl_curve, s):
    """KL of an alpha curve at success s, linear interpolation on the rising side (NaN if not reached)."""
    for i in range(len(sc_curve)):
        if sc_curve[i] >= s:
            if i == 0:
                return kl_curve[0]
            f = (s - sc_curve[i - 1]) / max(sc_curve[i] - sc_curve[i - 1], 1e-9)
            return kl_curve[i - 1] + f * (kl_curve[i] - kl_curve[i - 1])
    return np.nan


def ours(root, out):
    lines, csv = [], []
    for od in sorted(glob.glob(os.path.join(root, "ours", "*"))):
        tag = os.path.basename(od)
        fs = sorted(glob.glob(os.path.join(od, "*_L*_s*.npz")))
        groups = {}
        for f in fs:
            con, L = os.path.basename(f).split("_")[:2]
            groups.setdefault((con, int(L[1:])), []).append(load(f))
        for (con, L), ds in sorted(groups.items()):
            arms = ds[0]["arms"]
            per_seed = []
            for d in ds:
                m = {k: d[k].mean(1) for k in ("success", "ld", "kl_cf", "p_target")}
                den = m["ld"][0] - m["ld"][arms.index("patch_all")]
                m["EF"] = (m["ld"][0] - m["ld"]) / den
                # matched success vs meandiff: KL(cf||steer) of meandiff interpolated at the arm's success
                md = [i for i, a in enumerate(arms) if a.startswith("meandiff@")]
                m["kl_md_at"] = np.array([interp_kl(m["success"][md], m["kl_cf"][md], s) for s in m["success"]])
                per_seed.append(m)
            M = {k: np.mean([p[k] for p in per_seed], 0) for k in per_seed[0]}
            geo = ds[0]["meta"]["geometry"]
            for i, a in enumerate(arms):
                csv.append([tag, con, L, len(ds), a] + [M[k][i] for k in ("success", "EF", "kl_cf", "kl_md_at",
                                                                         "p_target")])

            def best(prefix):
                exact = "@" in prefix and prefix[-1].isdigit()  # "engels@1" = that grid point only
                idx = [i for i, a in enumerate(arms) if (a == prefix if exact else a.startswith(prefix))]
                bs = [max(p["success"][i] for i in idx) for p in per_seed]  # per-seed max, mean over seeds
                j = idx[int(np.argmax(M["success"][idx]))]
                return np.mean(bs), arms[j], M["EF"][j], M["kl_cf"][j], M["kl_md_at"][j]
            lines.append((tag, con, L, len(ds), geo, {p: best(p) for p in (
                "patch_all", "pca5_replace", "mean_ablate", "engels_code", "engels@1", "engels@", "engels_k20",
                "circle_keep", "probe_add", "cplane_replace@1", "cplane_replace", "ours_circle@1", "ours_circle", "ours_span", "meandiff@1", "meandiff")}))
    if not lines:
        return
    with open(os.path.join(out, "ours_arms.csv"), "w") as fh:
        fh.write("tag,concept,block,n_seeds,arm,success,EF,kl_cf,kl_meandiff_at_same_success,p_target\n")
        for r in csv:
            fh.write(",".join(str(v) if not isinstance(v, float) else f"{v:.4f}" for v in r) + "\n")
    with open(os.path.join(out, "ours_summary.md"), "w") as fh:
        fh.write("Our setup: best success = mean over seeds of each seed's max over the arm's grid (r or alpha); "
                 "at the best grid point: EF (their LD metric, relative to patch_all), KL(cf||steer), and "
                 "meandiff's KL at the same success (matched success).\n\n")
        for tag, con, L, ns, geo, B in lines:
            fh.write(f"\n### {tag} {con} block {L} ({ns} seeds; probe5 R2 {geo['probe5_r2']:.2f}, top-5 EVR "
                     f"{geo['probe5_evr']:.2f}, probe20 R2 {geo['probe20_r2']:.2f}, overlap probe plane / centroid "
                     f"plane {geo['plane_overlap']:.2f})\n\n| arm | best success | at | EF | KL | meandiff KL @ same "
                     f"success |\n|---|---|---|---|---|---|\n")
            for p, (bs, a, ef, kl, klm) in B.items():
                fh.write(f"| {p} | {bs:.2f} | {a} | {ef:.2f} | {kl:.3f} | {klm:.3f} |\n")


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results/pragya/engels"
    out = os.path.join(root, "analysis")
    os.makedirs(out, exist_ok=True)
    theirs(root, out)
    ours(root, out)
    for f in ("theirs_summary.md", "ours_summary.md"):
        p = os.path.join(out, f)
        if os.path.exists(p):
            print(open(p).read())


if __name__ == "__main__":
    main()
