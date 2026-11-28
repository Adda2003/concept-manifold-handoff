"""Figures for (internal design notes, not in this repo) from the scripts/engels_analyze.py CSVs (laptop, matplotlib).

    python scripts/engels_plot.py results/pragya/engels

Writes <root>/analysis/engels_theirs_layers.png (their setup: effect fraction by depth, 3 models x 2 tasks) and
engels_ours_ladder.png (our setup: top-1 success at unit strength, the arm ladder at the main layers).
Palette: validated categorical slots (dataviz reference palette); every series also has a distinct marker and a
legend, and the numbers are in the notes' tables (contrast relief).
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
ARMS = [  # (arm key, label, colour, marker) - fixed order, shared by both figures
    ("engels", "Engels Eq. 6 (circle set, rest mean-ablated)", "#2a78d6", "o"),
    ("circle_keep", "circle set to target, rest kept", "#eb6834", "s"),
    ("ours_circle", "our flat circle (additive, rest kept)", "#1baf7a", "^"),
    ("pca5_replace", "top-5 PCA patched", "#eda100", "D"),
    ("meandiff", "mean difference", "#e87ba4", "v"),
    ("cplane_replace", "centroid plane set, rest mean-ablated", "#008300", "P"),
    ("ours_span", "our circle6 / circlespan", "#6250d6", "X"),
]
STYLE = {k: (lab, c, m) for k, lab, c, m in ARMS}
NB = dict(llama=32, **{"2b": 26, "9b": 42})
NAME = dict(llama="Llama-3.1-8B", **{"2b": "Gemma-2-2B", "9b": "Gemma-2-9B"})


def style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def theirs(root, out):
    rows = list(csv.DictReader(open(os.path.join(root, "analysis", "theirs_layers.csv"))))
    fig, axs = plt.subplots(2, 3, figsize=(11, 6), sharey=True, facecolor=SURF)
    for j, tag in enumerate(("llama", "2b", "9b")):
        for i, con in enumerate(("days", "months")):
            ax = axs[i, j]
            style(ax)
            rr = sorted((r for r in rows if r["tag"] == tag and r["concept"] == con), key=lambda r: int(r["block"]))
            if not rr:
                ax.set_visible(False)
                continue
            x = [(int(r["block"]) + 1) / NB[tag] for r in rr]
            pa = [float(r["all_top1_patch_all"]) for r in rr]
            post = [xi for xi, p in zip(x, pa) if p < 0.8 * max(pa)]
            if post:  # after the hand-off: patching the name token no longer moves the answer, EF is unstable
                ax.axvspan(min(post), 1.0, color=GRID, alpha=0.6, lw=0)
                ax.text(min(post) + 0.01, 1.17, "after hand-off", fontsize=7, color=INK2, va="top")
            for k in ("engels", "circle_keep", "ours_circle", "pca5_replace", "meandiff"):
                lab, c, m = STYLE[k]
                y = [min(max(float(r[f"all_EF_sp_{k}"]), -0.2), 1.2) for r in rr]
                ax.plot(x, y, color=c, lw=2, marker=m, ms=4, label=lab)
            ax.set_ylim(-0.2, 1.2)
            ax.set_xlim(0, 1)
            ax.set_title(f"{NAME[tag]}, {con} (acc {float(rr[0]['acc']):.2f})", fontsize=9, color=INK, loc="left")
            if i == 1:
                ax.set_xlabel("relative depth (block + 1) / n_blocks", fontsize=8, color=INK2)
            if j == 0:
                ax.set_ylabel("effect fraction of whole-token patch", fontsize=8, color=INK2)
    h, l_ = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l_, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=3, fontsize=8, frameon=False,
               labelcolor=INK)
    fig.suptitle("Their setup (arithmetic prompts, logit-difference metric)", y=0.995, fontsize=10, color=INK, x=0.01,
                 ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    fig.savefig(os.path.join(out, "engels_theirs_layers.png"), dpi=150, facecolor=SURF)
    plt.close(fig)


def ours(root, out):
    rows = list(csv.DictReader(open(os.path.join(root, "analysis", "ours_arms.csv"))))
    sets = [("llama", "days", "12"), ("2b", "days", "12"), ("9b", "days", "20"), ("2b", "months", "12")]
    ladder = ["ours_circle", "circle_keep", "engels", "cplane_replace", "ours_span", "meandiff"]
    fig, ax = plt.subplots(figsize=(10, 3.8), facecolor=SURF)
    style(ax)
    w = 0.13
    for gi, key in enumerate(sets):
        rr = {r["arm"]: r for r in rows if (r["tag"], r["concept"], r["block"]) == key}
        for ai, k in enumerate(ladder):
            lab, c, m = STYLE[k]
            v = float(rr[f"{k}@1"]["success"])
            xpos = gi + (ai - (len(ladder) - 1) / 2) * w
            ax.bar(xpos, v, width=w - 0.02, color=c, label=lab if gi == 0 else None, edgecolor=SURF, lw=1)
            ax.text(xpos, v + 0.015, f"{v:.2f}", ha="center", fontsize=6.5, color=INK2)
    ax.set_xticks(range(len(sets)))
    ax.set_xticklabels([f"{NAME[t]} {c} block {b}" for t, c, b in sets], fontsize=8, color=INK)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("top-1 swap success (strength 1)", fontsize=8, color=INK2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.25), ncol=3, fontsize=7.5, frameon=False, labelcolor=INK)
    ax.set_title("Our setup (name prompts + readout probe, held-out templates, 3 seeds)", fontsize=10, color=INK,
                 loc="left", pad=48)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "engels_ours_ladder.png"), dpi=150, facecolor=SURF)
    plt.close(fig)


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "results/pragya/engels"
    out = os.path.join(root, "analysis")
    theirs(root, out)
    ours(root, out)
    print("wrote", out)
