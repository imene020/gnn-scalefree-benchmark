"""Two figures: how much accuracy survives summarisation, and whether the guarantee predicts it."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
INK = "#1f2328"
COL = {"random_edge": "#3b6ea5", "heavy_edge": "#2f8f5b", "algebraic": "#8054a8",
       "random_node": "#b4495a"}
RATIOS = (0.7, 0.5, 0.3, 0.15)
ORDER = ["cora", "citeseer", "polblogs", "sbm", "pa_linear"]
NICE = {"cora": "Cora (real)", "citeseer": "CiteSeer (real)", "polblogs": "PolBlogs (real)",
        "sbm": "SBM (synthetic)", "pa_linear": "preferential attachment (synthetic)"}


def fig_retained(d):
    graphs = [g for g in ORDER if g in d["by"]]
    fig, ax = plt.subplots(1, len(graphs), figsize=(3.0 * len(graphs), 3.6), sharey=True)
    for a, g in zip(np.atleast_1d(ax), graphs):
        for m, c in COL.items():
            xs, ys = [], []
            for r in RATIOS:
                k = f"{m}@{r}"
                if k in d["by"][g]:
                    xs.append(d["by"][g][k]["realised_ratio"])
                    ys.append(d["by"][g][k]["retained"])
            a.plot(xs, ys, "o-", ms=4, lw=1.4, color=c, label=m.replace("_", " "))
        a.axhline(1.0, color="#999", lw=1, ls=":")
        a.set_xscale("log"); a.minorticks_off(); a.set_xticks([0.15, 0.3, 0.5, 0.7])
        a.set_xticklabels(["15%", "30%", "50%", "70%"], fontsize=8)
        a.set_title(NICE[g], fontsize=9.5, color=INK)
        a.set_xlabel("nodes kept", fontsize=9)
        a.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(ax)[0].set_ylabel("accuracy retained\n(summary / full graph)")
    np.atleast_1d(ax)[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Train the GNN on the summary, deploy it on the original graph",
                 fontsize=11, color=INK)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "coarsen_retained.png"), dpi=130)
    plt.close(fig)


def fig_guarantee(d, rows):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for g in ORDER:
        sel = [r for r in rows if r["graph"] == g and r["method"] != "full"]
        if not sel:
            continue
        ax[0].scatter([r["spectral_error"] for r in sel],
                      [r["accuracy"] / r["full_accuracy"] for r in sel], s=16, label=NICE[g])
    ax[0].set_xscale("log")
    ax[0].set_xlabel("eigenvalue error of the coarse Laplacian (the guarantee)")
    ax[0].set_ylabel("accuracy retained")
    ax[0].set_title("Across graphs the guarantee does not transfer\n"
                    f"pooled Spearman {d['predicts_downstream']['pooled']['spectral']:+.2f}",
                    fontsize=10, color=INK)
    ax[0].legend(frameon=False, fontsize=8)

    wg = d["predicts_downstream"]["within_graph"]
    graphs = [g for g in ORDER if g in wg]
    keys = ("spectral", "signal", "purity")
    w = 0.26
    for i, k in enumerate(keys):
        ax[1].bar(np.arange(len(graphs)) + (i - 1) * w, [abs(wg[g][k]) for g in graphs], w,
                  label=k, color=["#8054a8", "#3b6ea5", "#2f8f5b"][i])
    ax[1].set_xticks(range(len(graphs)))
    ax[1].set_xticklabels([NICE[g].split(" (")[0] for g in graphs], fontsize=9, rotation=15)
    ax[1].set_ylabel("|Spearman| with accuracy retained")
    ax[1].set_ylim(0, 1.05)
    ax[1].set_title("Within one graph all three track it;\nlabel purity tracks it best",
                    fontsize=10, color=INK)
    ax[1].legend(frameon=False, fontsize=9)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "coarsen_guarantee.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    d = json.load(open(os.path.join(RES, "coarsen.json")))
    rows = []
    for g in ORDER:
        p = os.path.join(RES, "coarsen", f"{g}.json")
        if os.path.exists(p):
            rows += json.load(open(p))
    fig_retained(d)
    fig_guarantee(d, rows)
    print("wrote coarsen_retained.png and coarsen_guarantee.png")
