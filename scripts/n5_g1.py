"""N5 G1: hand-off depth across models. Laptop only. Rule pre-registered in (internal design notes, not in this repo) (## N5)."""
import json, os, itertools
import numpy as np
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "pragya")
OUT = os.path.join(R, "n5_g1"); os.makedirs(OUT, exist_ok=True)
NB = {"2b": 26, "llama": 32, "9b": 42}
NAME = {"2b": "Gemma-2-2B", "llama": "Llama-3.1-8B", "9b": "Gemma-2-9B"}
ATTR = {"sentiment", "tense", "plurality", "gender", "temperature"}
CONFIRM = ["planets", "elements", "fruits", "vehicles", "instruments", "bodyparts", "gender", "temperature"]
rng = np.random.default_rng(0); NPERM = 10000; NBOOT = 2000

L = {}  # (concept, model) -> L_h
kt = json.load(open(os.path.join(R, "killtest", "results.json")))["per_concept"]
for m in ("2b", "llama"):
    for c, v in kt[m].items():
        if v.get("detected"): L[(c, m)] = v["L_h"]
cf = json.load(open(os.path.join(R, "confirm_kl", "results.json")))["cells"]
for m in ("2b", "llama", "9b"):
    for c, v in cf[m].items():
        if v.get("status") == "ok" and v.get("detected"): L[(c, m)] = v["L_h"]
concepts = sorted({c for c, _ in L}, key=lambda c: (c in CONFIRM, c))
# table
rows = []
for c in concepts:
    for m in NB:
        if (c, m) in L:
            l = L[(c, m)]
            rows.append(dict(concept=c, type="attribute" if c in ATTR else "word", set="confirm" if c in CONFIRM else "killtest",
                             model=NAME[m], n_blocks=NB[m], L_h=l, rel_depth=l / NB[m], dist_from_last=NB[m] - l))
with open(os.path.join(OUT, "n5_g1_table.csv"), "w") as f:
    f.write(",".join(rows[0]) + "\n")
    for r in rows: f.write(",".join(f"{r[k]:.4f}" if isinstance(r[k], float) else str(r[k]) for k in r) + "\n")

def pair(a, b, cs=None):
    cs = [c for c in concepts if (c, a) in L and (c, b) in L and (cs is None or c in cs)]
    x = np.array([L[(c, a)] for c in cs], float); y = np.array([L[(c, b)] for c in cs], float)
    rho = spearmanr(x, y)[0]
    perm = np.array([spearmanr(x, rng.permutation(y))[0] for _ in range(NPERM)])
    p = (np.sum(perm >= rho) + 1) / (NPERM + 1)  # one-sided (positive)
    bs = []
    for _ in range(NBOOT):
        i = rng.integers(0, len(cs), len(cs))
        if len(set(x[i])) < 2 or len(set(y[i])) < 2: continue
        bs.append(spearmanr(x[i], y[i])[0])
    return dict(n=len(cs), rho=rho, p=p, ci=(np.percentile(bs, 2.5), np.percentile(bs, 97.5)))
pairs = [("2b", "llama"), ("2b", "9b"), ("llama", "9b")]
A = {f"{NAME[a]} vs {NAME[b]}": pair(a, b) for a, b in pairs}
a_pass = sum(v["rho"] >= 0.6 for v in A.values()) >= 2
# (b)
d = [(c, L[(c, "2b")], L[(c, "9b")]) for c in CONFIRM]
rel = np.array([abs(l2 / 26 - l9 / 42) for _, l2, l9 in d]); dist = np.array([abs((26 - l2) - (42 - l9)) for _, l2, l9 in d])
med_rel, med_dist = float(np.median(rel)), float(np.median(dist))
b_pass = med_rel <= 0.05 or med_dist <= 1.5
verdict = "PASS" if (a_pass and b_pass) else "SHRINK" if a_pass else "FAIL"
# exploratory: word vs attribute
expl = {}
for m in NB:
    for t, S in (("word", [c for c in concepts if c not in ATTR]), ("attribute", [c for c in concepts if c in ATTR])):
        v = [L[(c, m)] / NB[m] for c in S if (c, m) in L]
        expl[(m, t)] = (len(v), float(np.mean(v)))
# exploratory laws: per concept spread across the 3 models (8 confirm concepts), and 2B-vs-Llama on all 18
def sd(v): return float(np.std(v, ddof=1))
sp_rel = [sd([L[(c, m)] / NB[m] for m in NB]) for c in CONFIRM]
sp_dist = [sd([NB[m] - L[(c, m)] for m in NB]) for c in CONFIRM]
# put on common scale: spread of relative depth in blocks-equivalent is not comparable, so compare coefficient of variation
cv_rel = [sd([L[(c, m)] / NB[m] for m in NB]) / np.mean([L[(c, m)] / NB[m] for m in NB]) for c in CONFIRM]
cv_dist = [sd([NB[m] - L[(c, m)] for m in NB]) / np.mean([NB[m] - L[(c, m)] for m in NB]) for c in CONFIRM]
# fit of each law as concept-effect + model-constant: residual of per-model offset removal
def resid(fn):
    X = np.array([[fn(c, m) for m in NB] for c in CONFIRM]); X = X - X.mean(1, keepdims=True)  # remove concept mean
    X = X - X.mean(0, keepdims=True)  # remove model offset
    return X
# normalise each law by its total SD across all cells so residuals are comparable
def nres(fn):
    X = np.array([[fn(c, m) for m in NB] for c in CONFIRM]); return float(np.sqrt((resid(fn) ** 2).sum() / ((X - X.mean()) ** 2).sum()))
f_rel = nres(lambda c, m: L[(c, m)] / NB[m]); f_dist = nres(lambda c, m: NB[m] - L[(c, m)])
# plot
fig, ax = plt.subplots(1, 2, figsize=(12, 5.5), sharey=False)
col = {"2b": "#1f77b4", "llama": "#d95f02", "9b": "#2ca02c"}; mk = {"2b": "o", "llama": "s", "9b": "^"}
for k, (fn, yl) in enumerate([(lambda c, m: L[(c, m)] / NB[m], "hand-off depth L_h / n_blocks"), (lambda c, m: NB[m] - L[(c, m)], "blocks from the last block (n - L_h)")]):
    for m in NB:
        xs = [i for i, c in enumerate(concepts) if (c, m) in L]
        ax[k].plot(xs, [fn(concepts[i], m) for i in xs], mk[m], color=col[m], label=NAME[m], ms=7)
    ax[k].set_xticks(range(len(concepts))); ax[k].set_xticklabels(concepts, rotation=75, ha="right", fontsize=8)
    ax[k].set_ylabel(yl); ax[k].grid(alpha=.3); ax[k].axvline(9.5, color="gray", ls=":")
ax[0].legend(); ax[0].set_title("Relative depth (dotted line: kill-test concepts | confirmatory)")
ax[1].set_title("Distance from the output")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "n5_g1_handoff_depth.png"), dpi=150)
# print + save
res = dict(verdict=verdict, a_pass=bool(a_pass), b_pass=bool(b_pass), A={k: dict(n=v["n"], rho=v["rho"], p=v["p"], ci=list(v["ci"])) for k, v in A.items()},
           med_abs_diff_rel=med_rel, med_abs_diff_dist=med_dist, per_concept_2b_9b=[(c, l2, l9, float(r), int(q)) for (c, l2, l9), r, q in zip(d, rel, dist)],
           expl_mean_rel={f"{NAME[m]}/{t}": v for (m, t), v in expl.items()}, law_resid_rel=f_rel, law_resid_dist=f_dist,
           median_cv_rel=float(np.median(cv_rel)), median_cv_dist=float(np.median(cv_dist)))
json.dump(res, open(os.path.join(OUT, "n5_g1_results.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
