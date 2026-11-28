"""Figures for phase 1 (matplotlib, static PNG)."""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

DAY_SHORT = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
# One fixed hue per day (identity), in a colour-blind-checked order; days are also labelled on the plot.
DAY_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
BLUE, ORANGE, AQUA = DAY_COLORS[:3]
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e4e3df"
SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", [SURFACE, "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "savefig.dpi": 160,
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK2, "axes.titlesize": 9.5, "axes.titlecolor": INK,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "lines.linewidth": 2, "legend.frameon": False, "legend.fontsize": 8,
})


def class_style(names=None):
    """(short labels, colours) for the classes: the day palette for 7 days, a cyclic colour map otherwise."""
    if names is None or len(names) == len(DAY_SHORT):
        return DAY_SHORT, DAY_COLORS
    cmap = plt.get_cmap("twilight_shifted")
    return [n[:3] for n in names], [cmap((i + 0.5) / len(names)) for i in range(len(names))]


def plot_day_circles(panels, labels, path, title, names=None):
    """panels: list of dict(title, P [n, 2] projected prompts, C2 [7, 2] projected day centroids)."""
    SHORT, COLS = class_style(names)
    n, ncols = len(panels), min(4, len(panels))
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.3 * ncols, 3.4 * nrows + 0.9), squeeze=False)
    for ax, p in zip(axes.flat, panels):
        P, C2 = p["P"], p["C2"]
        ax.scatter(P[:, 0], P[:, 1], c=[COLS[i] for i in labels], s=9, alpha=0.35, linewidths=0)
        loop = np.vstack([C2, C2[:1]])
        ax.plot(loop[:, 0], loop[:, 1], color=MUTED, lw=1, zorder=2)
        ax.scatter(C2[:, 0], C2[:, 1], c=COLS, s=70, edgecolors=SURFACE, linewidths=2, zorder=3)
        ctr = C2.mean(0)
        for d, xy in enumerate(C2):
            v = (xy - ctr) / (np.linalg.norm(xy - ctr) + 1e-9)
            ax.annotate(SHORT[d], xy, xytext=(v[0] * 12, v[1] * 12), textcoords="offset points",
                        ha="center", va="center", fontsize=7.5, color=INK, zorder=4)
        ax.set_title(p["title"], fontsize=8.5, color=INK2)
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.12)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(GRID)
    for ax in axes.flat[n:]:
        ax.axis("off")
    handles = [Line2D([], [], marker="o", ls="", color=c, label=d) for c, d in zip(COLS, SHORT)]
    fig.legend(handles=handles, loc="lower center", ncol=len(SHORT), columnspacing=1.2, handletextpad=0.2)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    fig.savefig(path)
    plt.close(fig)


def plot_layer_sweep(rows, path, title, n_classes=7):
    """rows: per-layer metric dicts (see manifold.circle_metrics) with 'block' (-1 = embeddings)."""
    x = np.array([r["block"] for r in rows])
    series = [("first_harmonic_share", "circle fit: share of between-day variance\non an evenly spaced circle", BLUE, "-"),
              ("centroid_evr_top2", "top-2 PC share of between-day variance", ORANGE, "-"),
              ("heldout_nearest_centroid_acc", "held-out day accuracy in the 2D plane", AQUA, "-"),
              ("between_class_share_of_total_var", "between-day share of total variance", DAY_COLORS[3], "-")]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.2, 5.6), sharex=True, height_ratios=[3, 1.1])
    for key, label, color, ls in series:
        if key in rows[0]:
            y = [r[key] for r in rows]
            a1.plot(x, y, ls, color=color, lw=2 if ls == "-" else 1.4, label=label)
    a1.axhline(2 / (n_classes - 1), ls="--", color=MUTED, lw=1.4, label=f"circle fit for a random order (2/{n_classes - 1})")
    a1.set_ylim(0, 1.03)
    a1.set_ylabel("fraction")
    a1.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    a1.set_title(title, loc="left")
    adj = [r["n_adjacent_correct"] for r in rows]
    a2.bar(x, adj, width=0.55, color=BLUE)
    a2.set_ylim(0, n_classes + 0.6)
    a2.set_yticks([0, n_classes])
    a2.set_ylabel("days followed by\ntheir true neighbour")
    a2.set_xlabel("residual stream after block (-1 = embeddings)")
    a2.set_xticks(x[::2] if len(x) > 14 else x)
    a2.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_capture(cap, path, title):
    """cap: output of sae_eval.capture_curves."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    names = [("circle_plane", "target: 2D day-circle plane"), ("full", "target: all centered activations")]
    for ax, (name, sub) in zip(axes, names):
        c = cap[name]
        lines = [("SAE codes, greedy (statistical)", c["statistical"]["r2"], BLUE, "-"),
                 ("decoder span, greedy (geometric)", c["geometric"]["r2"], ORANGE, "-")]
        if "pca_r2" in c:
            lines.append(("PCA (best linear)", c["pca_r2"], AQUA, "-"))
        for label, y, color, ls in lines:
            ax.plot(np.arange(1, len(y) + 1), y, ls, color=color, label=label, marker="o", ms=3)
        rnd = c["random_statistical_r2"]
        ax.plot(list(rnd), np.clip(list(rnd.values()), -0.2, 1), "--", color=MUTED, lw=1.4,
                label="random active features (codes)")
        ax.axhline(c["r2_all_active_features"], color=INK2, lw=0.8, ls=":")
        ax.annotate(f"all active features: {c['r2_all_active_features']:.2f}", (1, c["r2_all_active_features"]),
                    xytext=(2, 3), textcoords="offset points", fontsize=7.5, color=INK2)
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32, 64], labels=["1", "2", "4", "8", "16", "32", "64"])
        ax.set_ylim(-0.22, 1.05)
        ax.set_xlabel("number of SAE features k")
        ax.set_title(sub, loc="left", fontsize=9)
    axes[0].set_ylabel("R² (variance of the target explained)")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=4)
    fig.suptitle(title, fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def plot_tuning(tuning, feature_ids, path, title, names=None):
    """tuning [k, 7]: mean activation of each feature on each day; rows are scaled by their own maximum."""
    t = tuning / np.maximum(tuning.max(1, keepdims=True), 1e-9)
    fig, ax = plt.subplots(figsize=(4.6, 0.27 * len(feature_ids) + 1.5))
    mesh = ax.pcolormesh(t, cmap=SEQ_BLUE, vmin=0, vmax=1, edgecolors=SURFACE, linewidth=1.5)
    ax.invert_yaxis()
    SHORT = class_style(names)[0]
    ax.set_xticks(np.arange(len(SHORT)) + 0.5, labels=SHORT)
    ax.set_yticks(np.arange(len(feature_ids)) + 0.5, labels=[f"{i + 1}. f{f}" for i, f in enumerate(feature_ids)],
                  fontsize=7.5)
    ax.tick_params(length=0)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_ylabel("SAE feature, in greedy selection order")
    ax.set_title(title, loc="left", fontsize=9)
    cb = fig.colorbar(mesh, ax=ax, fraction=0.05, pad=0.03)
    cb.set_label("mean activation / feature's max day", fontsize=8)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
