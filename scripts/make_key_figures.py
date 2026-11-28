"""Key paper figures from local result files only.  Run from project04/:  python scripts/make_key_figures.py
Fig 1: per-layer scan grid. Patching flip rate at concept / readout token = killtest finder.json a / b.
       Steering = best_by_layer B2 (mean-diff at concept token) / B3 (mean-diff at readout token), BEST SUCCESS OVER THE
       ALPHA GRID (per-alpha arrays are .npz files on PRAGYA only). Gemma-2-9B row: template_distance bin 0 (patching all
       layers; mean-diff alpha = 2 only at blocks L_h-3..L_h+3).
Fig 2: hand-off depth dot plot.  Fig 3: hand-off layer vs concept->readout distance (template_distance)."""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

R = "results/pragya"
OUT = "figures"
os.makedirs(OUT, exist_ok=True)
CON = ["days", "months", "countries", "colours", "numbers", "animals", "professions", "sentiment", "tense", "plurality"]
C_CON, C_RD, C_HO = "#0072B2", "#D55E00", "#444444"  # Okabe-Ito blue / vermillion (colour-blind safe)
plt.rcParams.update({"font.size": 6.5, "axes.labelsize": 7, "axes.titlesize": 7, "legend.fontsize": 6.5,
                     "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.linewidth": 0.5})

kt = json.load(open(f"{R}/killtest/results.json"))["per_concept"]
td = {}
for tag, m in [("2b", "2b"), ("ll", "llama"), ("9b", "9b")]:
    for c in ["days", "months"]:
        td[(m, c)] = json.load(open(f"{R}/template_distance/{tag}_{c}.json"))


def kt_data(m, c):
    d = kt[m][c]
    f = json.load(open(f"{R}/killtest/{m}/{c}/finder.json"))
    bl, n = d["best_by_layer"], d["n_layers"]
    return dict(n=n, Lh=d["L_h"], pc=f["a"], pr=f["b"], b2=[bl["B2"][str(i)] for i in range(n)],
                b3=[bl["B3"][str(i)] for i in range(n)])


def td9_data(c):
    t = td[("9b", c)]
    b = t["bins"]["0"]
    md = b["meandiff"]
    ls = sorted(int(k) for k in md)
    return dict(n=t["n_blocks"], Lh=b["handoff"], pc=b["patch"]["concept"], pr=b["patch"]["last"], sl=ls,
                b2=[md[str(l)]["concept"] for l in ls], b3=[md[str(l)]["last"] for l in ls])


def panel(ax, d, depth, title, nine=False):
    def x(L):
        L = np.asarray(L, float)
        return L / d["n"] if depth else L
    L = np.arange(len(d["pc"]))
    ax.plot(x(L), d["pc"], "--", c=C_CON, lw=0.9)
    ax.plot(x(L), d["pr"], "--", c=C_RD, lw=0.9)
    if nine:
        ax.plot(x(d["sl"]), d["b2"], "-o", c=C_CON, lw=1.1, ms=2.2)
        ax.plot(x(d["sl"]), d["b3"], "-o", c=C_RD, lw=1.1, ms=2.2)
    else:
        L2 = np.arange(len(d["b2"]))
        ax.plot(x(L2), d["b2"], "-", c=C_CON, lw=1.1)
        ax.plot(x(L2), d["b3"], "-", c=C_RD, lw=1.1)
    ax.axvline(x([d["Lh"]])[0], c=C_HO, ls=":", lw=0.9)
    ax.set_ylim(-0.04, 1.06)
    ax.set_xlim((0, 1) if depth else (0, d["n"] - 1))
    ax.set_title(title, pad=2, fontsize=6.5)
    ax.tick_params(length=2, pad=1)
    ax.set_xticks([0, 0.5, 1] if depth else [t for t in (0, 10, 20, 30, 40) if t <= d["n"] - 1])
    ax.set_yticks([0, 0.5, 1])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def fig1(depth):
    fig = plt.figure(figsize=(6.3, 8.0))
    gs = fig.add_gridspec(5, 5, hspace=0.62, wspace=0.14, left=0.08, right=0.995, top=0.945, bottom=0.05)
    xl = "depth" if depth else "block"
    for m, r0 in [("2b", 0), ("llama", 2)]:
        for i, c in enumerate(CON):
            ax = fig.add_subplot(gs[r0 + i // 5, i % 5])
            panel(ax, kt_data(m, c), depth, c)
            if i % 5:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel("rate")
            if i // 5 == 1:
                ax.set_xlabel(xl)
    for i, c in enumerate(["days", "months"]):
        ax = fig.add_subplot(gs[4, i])
        panel(ax, td9_data(c), depth, c, nine=True)
        ax.set_xlabel(xl)
        if i:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("rate")
    for t, k in [("Gemma-2-2B (26 blocks); steering = best success over the alpha grid", 0),
                 ("Llama-3.1-8B (32 blocks); steering = best success over the alpha grid", 10),
                 ("Gemma-2-9B (42 blocks); steering = alpha 2, blocks $L_h$-3..$L_h$+3 only", 20)]:
        ax0 = fig.axes[k]
        fig.text(0.08, ax0.get_position().y1 + 0.022, t, fontsize=7.5, weight="bold")
    h = [Line2D([], [], c=C_CON, ls="-", lw=1.2), Line2D([], [], c=C_RD, ls="-", lw=1.2),
         Line2D([], [], c=C_CON, ls="--", lw=1.0), Line2D([], [], c=C_RD, ls="--", lw=1.0),
         Line2D([], [], c=C_HO, ls=":", lw=1.0)]
    lab = ["steering success, concept token (B2)", "steering success, readout token (B3)",
           "patching flip rate, concept token", "patching flip rate, readout token", "detected hand-off $L_h$"]
    fig.legend(h, lab, loc="center", bbox_to_anchor=(0.72, 0.145), frameon=False, handlelength=2.4, fontsize=7)
    sfx = "depth" if depth else "layer"
    for ext, kw in [("pdf", {}), ("png", {"dpi": 300})]:
        fig.savefig(f"{OUT}/fig1_scan_grid_{sfx}.{ext}", **kw)
    plt.close(fig)


def fig2():
    fig, ax = plt.subplots(figsize=(3.1, 3.3))
    st = {"Gemma-2-2B": ("o", "#0072B2", -0.17), "Llama-3.1-8B": ("s", "#D55E00", 0.17)}
    for name, m in [("Gemma-2-2B", "2b"), ("Llama-3.1-8B", "llama")]:
        mk, col, off = st[name]
        ax.scatter([kt[m][c]["L_h"] / kt[m][c]["n_layers"] for c in CON], [i + off for i in range(len(CON))],
                   marker=mk, c=col, s=14, label=name, lw=0)
    for j, c in enumerate(["days", "months"]):
        t = td[("9b", c)]
        ax.scatter([t["bins"]["0"]["handoff"] / t["n_blocks"]], [CON.index(c)], marker="^", c="#009E73", s=18,
                   label="Gemma-2-9B" if j == 0 else None, lw=0)
    ax.set_yticks(range(len(CON)))
    ax.set_yticklabels(CON)
    ax.invert_yaxis()
    ax.set_xlabel("hand-off depth $L_h$ / n_blocks")
    ax.set_xlim(0.3, 1.0)
    ax.grid(axis="x", lw=0.3, alpha=0.5)
    ax.legend(frameon=False, loc="lower left", fontsize=6.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    for ext, kw in [("pdf", {}), ("png", {"dpi": 300})]:
        fig.savefig(f"{OUT}/fig2_handoff_depth.{ext}", **kw)
    plt.close(fig)


def fig3():
    fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.0), sharex=True)
    col = {"days": "#0072B2", "months": "#D55E00"}
    mkr = {"days": "o", "months": "s"}
    for ax, (m, name) in zip(axs, [("2b", "Gemma-2-2B"), ("llama", "Llama-3.1-8B"), ("9b", "Gemma-2-9B")]):
        allho = []
        for c in ["days", "months"]:
            t = td[(m, c)]
            bins = sorted(t["bins"], key=int)
            dist = [t["bins"][b]["distance"] for b in bins]
            ho = [t["bins"][b]["handoff"] for b in bins]
            allho += ho
            ax.plot(dist, ho, "-" + mkr[c], c=col[c], ms=3, lw=1, label=c)
        ax.set_title(name, pad=2)
        ax.set_xlabel("concept-readout distance (tokens)")
        ax.set_ylim(min(allho) - 4, min(allho) + 6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[0].set_ylabel("hand-off layer")
    axs[0].legend(frameon=False, loc="upper right")
    fig.tight_layout(w_pad=0.8)
    for ext, kw in [("pdf", {}), ("png", {"dpi": 300})]:
        fig.savefig(f"{OUT}/fig3_template_distance.{ext}", **kw)
    plt.close(fig)


if __name__ == "__main__":
    fig1(False)
    fig1(True)
    fig2()
    fig3()
    print("ok")
