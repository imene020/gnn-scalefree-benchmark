"""Real-data comparison: Cora vs synthetic twins that keep Cora's nodes,
features and labels but replace the edges by an SBM (graphon) or a
homophilous preferential-attachment (scale-free) graph with matched average
degree and homophily. Which family reproduces what GNNs do on the real graph?

    python get_cora.py && python run_real.py
"""
import json, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from gnnsf.real import load_cora
from gnnsf.graphs import sbm, pref_attachment, degrees, homophily, tail_exponent
from gnnsf.models import train_eval

warnings.filterwarnings("ignore")
torch.set_num_threads(2)
OUT = Path("results")
args = [a for a in sys.argv[1:] if not a.startswith("--")]
data = args[0] if args else "data/cora"
quick = "--quick" in sys.argv

e_real, y, x = load_cora(data)
n, k = len(y), int(y.max()) + 1
rng = np.random.default_rng(0)
structures = {
    "cora_real": e_real,
    "twin_sbm": sbm(n, k, 3.4, 20, rng, y=y)[0],
    "twin_pref_attachment": pref_attachment(n, k, 3.9, 25, rng, y=y)[0],
}
stats = {}
for name, e in structures.items():
    d = degrees(e, n)
    stats[name] = {"edges": int(len(e)), "avg_degree": float(d.mean()), "max_degree": int(d.max()),
                   "edge_homophily": homophily(e, y), "tail_exponent": tail_exponent(d),
                   "share_degree_le_2": float((d <= 2).mean())}

rows = []
for s in range(2 if quick else 5):
    perm = np.random.default_rng(s).permutation(n)
    split = (perm[: n // 5], perm[n // 5: 2 * n // 5], perm[2 * n // 5:])
    te = split[2]
    for name, e in structures.items():
        d = degrees(e, n)
        low, high = te[d[te] <= 2], te[d[te] >= 6]
        for m in ["mlp", "gcn", "sage", "gin"]:
            p = train_eval(m, x, y, e, split, epochs=60 if quick else 200, seed=s, d_hid=64)
            rows.append({"structure": name, "model": m, "seed": s,
                         "acc": float((p[te] == y[te]).mean()),
                         "acc_deg_le_2": float((p[low] == y[low]).mean()),
                         "acc_deg_ge_6": float((p[high] == y[high]).mean())})
df = pd.DataFrame(rows)
summ = df.groupby(["structure", "model"])[["acc", "acc_deg_le_2", "acc_deg_ge_6"]].mean().round(4)
res = {"stats": stats, "accuracy": {f"{a}|{b}": v for (a, b), v in summ.to_dict(orient="index").items()}}
OUT.mkdir(exist_ok=True)
(OUT / "real_vs_twins.json").write_text(json.dumps(res, indent=2))

L = ["# Cora vs synthetic twins", "", "| Structure | Edges | Avg degree | Max degree | Edge homophily | Tail exponent | Degree ≤ 2 |", "|---|---|---|---|---|---|---|"]
for nme, s in stats.items():
    L.append(f"| {nme} | {s['edges']} | {s['avg_degree']:.2f} | {s['max_degree']} | {s['edge_homophily']:.3f} | {s['tail_exponent']:.2f} | {s['share_degree_le_2']:.2f} |")
L += ["", "| Structure | Model | Accuracy | Acc. degree ≤ 2 | Acc. degree ≥ 6 |", "|---|---|---|---|---|"]
for (a, b), r in summ.iterrows():
    L.append(f"| {a} | {b} | {r.acc:.3f} | {r.acc_deg_le_2:.3f} | {r.acc_deg_ge_6:.3f} |")
(OUT / "REAL_REPORT.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
