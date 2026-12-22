"""Does a summarised graph still train the GNN? Spectral guarantees vs measured accuracy.

For each graph, each coarsening method and each compression ratio:

  1. coarsen the graph with no access to labels,
  2. measure what the theory tracks - eigenvalue error on the normalised Laplacian, and the
     project-then-lift error on smooth graph signals,
  3. train a GCN on the *summary* using only training-node labels, lift its predictions back to
     the original nodes, and measure accuracy on the original test nodes,
  4. compare against the same GCN trained on the full graph.

Usage: python run_coarsen.py <graph> [seeds]   then   python run_coarsen.py collect
"""
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch

from gnnsf.coarsen import (adjacency, coarse_graph, coarse_labels, coarsening_matrix, lift,
                           project, signal_error, spectral_error)
from gnnsf.models import GNN, sparse_adj
from gnnsf.realgraphs import largest_component, load

torch.set_num_threads(2)
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results", "coarsen")
GRAPHS = ("cora", "citeseer", "polblogs", "sbm", "pa_linear")
METHODS = ("random_edge", "heavy_edge", "algebraic", "random_node")
RATIOS = (0.7, 0.5, 0.3, 0.15)
SEEDS = (0, 1, 2)


def synthetic(name, rng, n=2000, k=4, avg_deg=8, h=3.0, dim=16, snr=0.35):
    """The two matched synthetic families from the original benchmark, for contrast."""
    from gnnsf.graphs import GENERATORS, contextual_features
    edges, y = GENERATORS[name](n, k, avg_deg, h, rng)
    return edges, y, contextual_features(y, k, dim, snr, rng)


def split(n, y, rng, train=0.2, val=0.2):
    idx = rng.permutation(n)
    a, b = int(train * n), int((train + val) * n)
    return idx[:a], idx[a:b], idx[b:]


def train_gcn(edges, X, y, n, n_classes, tr, va, te, seed, epochs=200, hid=64):
    """Train a 2-layer GCN; return per-node predictions and the accuracy on te."""
    torch.manual_seed(seed)
    adj = sparse_adj(edges, n, "gcn")
    m = GNN("gcn", X.shape[1], hid, n_classes)
    opt = torch.optim.Adam(m.parameters(), lr=0.01, weight_decay=5e-4)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.long)
    best, best_pred, patience = -1.0, None, 0
    for _ in range(epochs):
        m.train(); opt.zero_grad()
        out = m(Xt, adj)
        loss = torch.nn.functional.cross_entropy(out[tr], yt[tr])
        loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            out = m(Xt, adj)
            acc = float((out[va].argmax(1) == yt[va]).float().mean()) if len(va) else 0.0
            if acc >= best:
                best, best_pred, patience = acc, out.argmax(1).numpy(), 0
            else:
                patience += 1
                if patience > 50:
                    break
    acc_te = float((best_pred[te] == y[te]).mean()) if len(te) else float("nan")
    return best_pred, acc_te


def run_graph(name, seeds=SEEDS):
    t0 = time.time()
    os.makedirs(RES, exist_ok=True)
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        if name in ("sbm", "pa_linear"):
            edges, y, X = synthetic(name, rng)
        else:
            edges, y, X = largest_component(*load(name, rng))
        n = len(y); K = int(y.max() + 1)
        A = adjacency(edges, n)
        tr, va, te = split(n, y, rng)
        _, full_acc = train_gcn(edges, X, y, n, K, tr, va, te, seed)
        rows.append(dict(graph=name, seed=seed, method="full", ratio=1.0, m=n,
                         accuracy=full_acc, full_accuracy=full_acc, purity=1.0,
                         spectral_error=0.0, signal_error=0.0))
        print(f"  [{name} seed {seed}] full graph {full_acc:.3f}", flush=True)
        for method in METHODS:
            for ratio in RATIOS:
                r = np.random.default_rng(1000 * seed + hash(method) % 997)
                P = coarsening_matrix(A, method, ratio, r)
                m = P.shape[1]
                Ac = coarse_graph(P, A)
                ec = np.argwhere(sp.triu(Ac).toarray() > 0) if m < 4000 else None
                Xc = project(P, X).astype(np.float32)
                yc, purity = coarse_labels(P, y, K)
                # Coarse training labels come from TRAIN nodes only. P[mask] keeps rows in
                # ascending node order, so the labels must be taken in that order too.
                tr_s, va_s = np.sort(tr), np.sort(va)
                mask = np.zeros(n, dtype=bool); mask[tr_s] = True
                yc_tr, _ = coarse_labels(P[mask], y[tr_s], K)
                has_tr = np.asarray(P[mask].sum(0)).ravel() > 0
                mask_v = np.zeros(n, dtype=bool); mask_v[va_s] = True
                yc_va, _ = coarse_labels(P[mask_v], y[va_s], K)
                has_va = np.asarray(P[mask_v].sum(0)).ravel() > 0
                yc_train = np.where(has_tr, yc_tr, 0)
                yc_train = np.where(has_va & ~has_tr, yc_va, yc_train)
                pred_c, _ = train_gcn(ec, Xc, yc_train, m, K,
                                      np.flatnonzero(has_tr), np.flatnonzero(has_va & ~has_tr),
                                      np.array([], dtype=int), seed)
                pred = lift(P, pred_c[:, None]).ravel()
                acc = float((pred[te] == y[te]).mean())
                rows.append(dict(graph=name, seed=seed, method=method, ratio=ratio, m=int(m),
                                 realised_ratio=round(m / n, 4), accuracy=acc,
                                 full_accuracy=full_acc, purity=purity,
                                 spectral_error=spectral_error(A, P),
                                 signal_error=signal_error(A, P, r)))
                print(f"  [{name} s{seed}] {method:12s} r={ratio:.2f} m={m:5d} "
                      f"acc={acc:.3f} (full {full_acc:.3f}) purity={purity:.3f} "
                      f"spec={rows[-1]['spectral_error']:.3f}", flush=True)
    json.dump(rows, open(os.path.join(RES, f"{name}.json"), "w"), indent=1)
    print(f"{name}: {len(rows)} rows in {time.time() - t0:.0f}s", flush=True)


def collect():
    rows = []
    for g in GRAPHS:
        p = os.path.join(RES, f"{g}.json")
        if os.path.exists(p):
            rows += json.load(open(p))
    out = {"n_rows": len(rows), "graphs": sorted({r["graph"] for r in rows}), "by": {}}
    for g in out["graphs"]:
        out["by"][g] = {}
        for method in ("full",) + METHODS:
            for ratio in (1.0,) + RATIOS:
                sel = [r for r in rows if r["graph"] == g and r["method"] == method
                       and r["ratio"] == ratio]
                if not sel:
                    continue
                key = "full" if method == "full" else f"{method}@{ratio}"
                out["by"][g][key] = {
                    "accuracy": round(float(np.mean([r["accuracy"] for r in sel])), 4),
                    "accuracy_sd": round(float(np.std([r["accuracy"] for r in sel])), 4),
                    "retained": round(float(np.mean([r["accuracy"] / r["full_accuracy"]
                                                     for r in sel])), 4),
                    "purity": round(float(np.mean([r["purity"] for r in sel])), 4),
                    "spectral_error": round(float(np.mean([r["spectral_error"] for r in sel])), 4),
                    "signal_error": round(float(np.mean([r["signal_error"] for r in sel])), 4),
                    "realised_ratio": round(float(np.mean([r.get("realised_ratio", 1.0)
                                                           for r in sel])), 4),
                }
    # does the spectral guarantee predict the downstream loss?
    xs = [r["spectral_error"] for r in rows if r["method"] != "full"]
    ys = [r["accuracy"] / r["full_accuracy"] for r in rows if r["method"] != "full"]
    sg = [r["signal_error"] for r in rows if r["method"] != "full"]
    pu = [r["purity"] for r in rows if r["method"] != "full"]
    out["predicts_downstream"] = {
        "pooled": {"spectral": round(_spearman(xs, ys), 3),
                   "signal": round(_spearman(sg, ys), 3),
                   "purity": round(_spearman(pu, ys), 3), "n": len(xs)},
        "within_graph": {},
    }
    # Pooling across graphs mixes very different error scales, so the honest comparison is
    # within one graph, where all three diagnostics see the same structure.
    for g in out["graphs"]:
        sel = [r for r in rows if r["graph"] == g and r["method"] != "full"]
        rr = [r["accuracy"] / r["full_accuracy"] for r in sel]
        out["predicts_downstream"]["within_graph"][g] = {
            "spectral": round(_spearman([r["spectral_error"] for r in sel], rr), 3),
            "signal": round(_spearman([r["signal_error"] for r in sel], rr), 3),
            "purity": round(_spearman([r["purity"] for r in sel], rr), 3),
            "n": len(sel),
        }
    mean = lambda k: round(float(np.mean(                                      # noqa: E731
        [v[k] for v in out["predicts_downstream"]["within_graph"].values()])), 3)
    out["predicts_downstream"]["mean_within_graph"] = {k: mean(k) for k in
                                                       ("spectral", "signal", "purity")}
    json.dump(out, open(os.path.join(HERE, "results", "coarsen.json"), "w"), indent=1)
    print(json.dumps(out["predicts_downstream"], indent=1), flush=True)
    for g in out["graphs"]:
        print(g, json.dumps(out["by"][g]), flush=True)


def _spearman(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 3:
        return float("nan")
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


if __name__ == "__main__":
    if sys.argv[1] == "collect":
        collect()
    else:
        run_graph(sys.argv[1])
