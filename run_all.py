"""Run all experiments and write results/ (metrics.json, REPORT.md, figures).

    python run_all.py           # full run (~5 minutes on a laptop CPU)
    python run_all.py --quick   # small run for CI
"""
import argparse, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from gnnsf.graphs import GENERATORS, degrees, homophily, tail_exponent, contextual_features
from gnnsf.models import train_eval

warnings.filterwarnings("ignore")
OUT = Path("results")
N, K, AVG_DEG, DIM, SNR = 2000, 4, 10, 16, 0.35


def instance(graph, h, seed, n=N):
    rng = np.random.default_rng(seed)
    e, y = GENERATORS[graph](n, K, AVG_DEG, h, rng)
    x = contextual_features(y, K, DIM, SNR, rng)
    perm = rng.permutation(n)
    split = (perm[: n // 5], perm[n // 5: 2 * n // 5], perm[2 * n // 5:])
    return e, y, x, split


def acc(pred, y, idx):
    return float((pred[idx] == y[idx]).mean())


def main(quick):
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    seeds = range(2 if quick else 5)
    epochs = 60 if quick else 200
    graphs = list(GENERATORS)
    models = ["mlp", "gcn", "sage", "gin"]
    res = {"setup": dict(n=N, classes=K, avg_degree=AVG_DEG, feature_dim=DIM, snr=SNR,
                         seeds=len(seeds), epochs=epochs, split="20/20/60")}

    # E0: what the graphs look like
    stats, degs = {}, {}
    for g in graphs:
        e, y, *_ = instance(g, 4.0, 0)
        d = degrees(e, N)
        degs[g] = d
        stats[g] = {"max_degree": int(d.max()), "edge_homophily": homophily(e, y),
                    "tail_exponent": tail_exponent(d), "share_degree_le_5": float((d <= 5).mean())}
    res["graph_stats"] = stats

    # E1 + E2: accuracy by graph family and by degree stratum
    rows = []
    for g in graphs:
        for s in seeds:
            e, y, x, split = instance(g, 4.0, s)
            d = degrees(e, N)
            te = split[2]
            q = np.quantile(d[te], [1 / 3, 2 / 3])
            strata = {"low": te[d[te] <= q[0]], "mid": te[(d[te] > q[0]) & (d[te] <= q[1])], "high": te[d[te] > q[1]]}
            for m in models:
                p = train_eval(m, x, y, e, split, epochs=epochs, seed=s)
                row = {"graph": g, "model": m, "seed": s, "acc": acc(p, y, te)}
                row.update({f"acc_{k}": acc(p, y, v) for k, v in strata.items()})
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "accuracy_runs.csv", index=False)
    e1 = df.groupby(["graph", "model"])["acc"].agg(["mean", "std"]).round(4)
    res["accuracy"] = {f"{g}|{m}": v for (g, m), v in e1.to_dict(orient="index").items()}
    e2 = df[df.model != "mlp"].groupby(["graph", "model"])[["acc_low", "acc_mid", "acc_high"]].mean().round(4)
    res["accuracy_by_degree"] = {f"{g}|{m}": v for (g, m), v in e2.to_dict(orient="index").items()}

    # E3: depth (over-smoothing) on graphon vs scale-free
    rows = []
    for g in ["sbm", "pa_linear", "pa_superlinear"]:
        for L in [2, 4, 8]:
            for s in list(seeds)[:3]:
                e, y, x, split = instance(g, 4.0, s)
                for m in ["gcn", "sage"]:
                    p = train_eval(m, x, y, e, split, layers=L, epochs=epochs, seed=s)
                    rows.append({"graph": g, "model": m, "layers": L, "acc": acc(p, y, split[2])})
    d3 = pd.DataFrame(rows).groupby(["graph", "model", "layers"])["acc"].mean().round(4)
    res["depth"] = {f"{g}|{m}|{L}": v for (g, m, L), v in d3.items()}

    # E4: homophily sweep, where does the graph start to help?
    rows = []
    for g in ["sbm", "pa_linear"]:
        for h in [1.0, 2.0, 4.0, 8.0]:
            for s in list(seeds)[:3]:
                e, y, x, split = instance(g, h, s)
                for m in ["mlp", "gcn", "sage"]:
                    p = train_eval(m, x, y, e, split, epochs=epochs, seed=s)
                    rows.append({"graph": g, "h": h, "edge_homophily": homophily(e, y), "model": m, "acc": acc(p, y, split[2])})
    d4 = pd.DataFrame(rows).groupby(["graph", "h", "model"]).agg(acc=("acc", "mean"), hom=("edge_homophily", "mean")).round(4)
    res["homophily_sweep"] = {f"{g}|{h:g}|{m}": v for (g, h, m), v in d4.to_dict(orient="index").items()}

    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))

    # Figures
    plt.figure(figsize=(6, 3.8))
    for g in graphs:
        d = degs[g]; vals, cnt = np.unique(d[d > 0], return_counts=True)
        ccdf = 1 - np.cumsum(cnt) / cnt.sum() + cnt / cnt.sum()
        plt.loglog(vals, ccdf, ".", ms=4, label=g)
    plt.xlabel("degree"); plt.ylabel("P(D ≥ d)"); plt.legend(); plt.title("Degree distributions (CCDF)")
    plt.tight_layout(); plt.savefig(OUT / "degree_ccdf.png", dpi=130); plt.close()

    fig, ax = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for a, m in zip(ax, ["gcn", "sage", "gin"]):
        for g in graphs:
            r = e2.loc[(g, m)]
            a.plot(["low", "mid", "high"], [r.acc_low, r.acc_mid, r.acc_high], "o-", label=g)
        a.set_title(m.upper()); a.set_xlabel("degree tercile")
    ax[0].set_ylabel("test accuracy"); ax[-1].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(OUT / "accuracy_by_degree.png", dpi=130); plt.close()

    plt.figure(figsize=(5.6, 3.6))
    for (g, m), grp in pd.DataFrame(rows and [{"graph": k.split('|')[0], "model": k.split('|')[1], "layers": int(k.split('|')[2]), "acc": v} for k, v in res["depth"].items()]).groupby(["graph", "model"]):
        plt.plot(grp.layers, grp.acc, "o-" if m == "gcn" else "s--", label=f"{g} / {m}")
    plt.xscale("log", base=2); plt.xlabel("layers"); plt.ylabel("test accuracy"); plt.legend(fontsize=7)
    plt.title("Depth: over-smoothing"); plt.tight_layout(); plt.savefig(OUT / "depth.png", dpi=130); plt.close()

    # Report
    L = ["# Results", "", f"n = {N} nodes, {K} classes, average degree {AVG_DEG}, features: {DIM}-d Gaussian class means at SNR {SNR}, split 20/20/60, {len(seeds)} seeds.", "",
         "## Graph families", "", "| Graph | Max degree | Edge homophily | Tail exponent (MLE) | Nodes with degree ≤ 5 |", "|---|---|---|---|---|"]
    for g, s in stats.items():
        L.append(f"| {g} | {s['max_degree']} | {s['edge_homophily']:.3f} | {s['tail_exponent']:.2f} | {s['share_degree_le_5']:.2f} |")
    L += ["", "## Test accuracy (mean ± sd)", "", "| Graph | " + " | ".join(models) + " |", "|---" * (len(models) + 1) + "|"]
    for g in graphs:
        L.append(f"| {g} | " + " | ".join(f"{e1.loc[(g, m), 'mean']:.3f} ± {e1.loc[(g, m), 'std']:.3f}" for m in models) + " |")
    L += ["", "## Accuracy by degree tercile (low / mid / high)", "", "| Graph | GCN | SAGE | GIN |", "|---|---|---|---|"]
    for g in graphs:
        L.append(f"| {g} | " + " | ".join(f"{e2.loc[(g, m), 'acc_low']:.2f} / {e2.loc[(g, m), 'acc_mid']:.2f} / {e2.loc[(g, m), 'acc_high']:.2f}" for m in ["gcn", "sage", "gin"]) + " |")
    L += ["", "## Depth (test accuracy at 2 / 4 / 8 layers)", "", "| Graph | GCN | SAGE |", "|---|---|---|"]
    for g in ["sbm", "pa_linear", "pa_superlinear"]:
        L.append(f"| {g} | " + " | ".join(" / ".join(f"{d3.loc[(g, m, l)]:.2f}" for l in [2, 4, 8]) for m in ["gcn", "sage"]) + " |")
    L += ["", "## Homophily sweep (accuracy MLP / GCN / SAGE)", "", "| Graph | h | Edge homophily | MLP | GCN | SAGE |", "|---|---|---|---|---|---|"]
    for g in ["sbm", "pa_linear"]:
        for h in [1.0, 2.0, 4.0, 8.0]:
            L.append(f"| {g} | {h:g} | {d4.loc[(g, h, 'gcn'), 'hom']:.2f} | " + " | ".join(f"{d4.loc[(g, h, m), 'acc']:.3f}" for m in ["mlp", "gcn", "sage"]) + " |")
    (OUT / "REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
