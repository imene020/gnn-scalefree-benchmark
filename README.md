# GNNs beyond graphons: benchmarking graph neural networks on scale-free random graphs

Most theory and synthetic benchmarks for graph neural networks use **latent-position (graphon-type)** random graphs such as the stochastic block model, where every node has roughly the same degree. Many real graphs are **scale-free**: a few hubs and a long tail of low-degree nodes, as produced by **preferential attachment**. Do GNN conclusions drawn on graphons transfer?

This repository compares four GNN aggregation rules on four random-graph families **at matched average degree and matched homophily**, then checks the findings against a real graph (Cora) using synthetic "twins".

## What is compared

**Graph families** (`gnnsf/graphs.py`), all with planted class labels and the same knobs (average degree, homophily odds ratio *h*):

| Family | Type | Degree tail |
|---|---|---|
| `sbm` | stochastic block model (graphon) | light (Poisson) |
| `geometric` | random geometric graph on the torus, class-clustered positions (graphon) | light |
| `pa_linear` | preferential attachment with homophily, kernel deg¹ (Barabási–Albert type) | power law, exponent ≈ 3 |
| `pa_superlinear` | preferential attachment, kernel deg^1.3 | extreme hubs |

**Models** (`gnnsf/models.py`), written directly in PyTorch with sparse matrix products so that each aggregation rule is explicit: **GCN** (symmetric degree normalisation), **GraphSAGE** (mean aggregation, self kept separate), **GIN** (sum aggregation), and an **MLP** that ignores the graph.

**Task:** node classification with contextual-SBM-style features (class mean + Gaussian noise, low signal-to-noise), so the graph has to help. n = 2,000 nodes, 4 classes, average degree 10, 5 seeds.

## Main results (`python run_all.py`)

**1. At equal degree and homophily, scale-free graphs are harder, and sum aggregation breaks.**

| Graph (edge homophily ≈ 0.55) | MLP | GCN | SAGE | GIN |
|---|---|---|---|---|
| sbm | 0.629 | **0.861** | 0.838 | 0.839 |
| geometric | 0.643 | 0.684 | **0.778** | 0.627 |
| pa_linear | 0.643 | **0.828** | 0.802 | 0.670 ± 0.13 |
| pa_superlinear | 0.634 | **0.816** | 0.790 | 0.491 ± 0.22 |

GIN performs like GCN on the SBM but collapses on preferential-attachment graphs, with very high variance across seeds: an unnormalised sum over a hub's hundreds of neighbours produces activations orders of magnitude larger than for a degree-2 node. Normalised aggregations (GCN, SAGE) stay robust, but still lose 3–5 points against the graphon case.

**2. Low-degree nodes pay the price.** On preferential-attachment graphs, 30–39% of nodes have degree ≤ 5 (6% in the SBM), and accuracy rises with degree. GCN on `pa_linear`: 0.79 / 0.83 / 0.89 from the lowest to the highest degree tercile.

**3. Depth hurts faster on scale-free graphs.** GCN at 2 → 4 layers loses 4 points on the SBM but 10 on `pa_linear` (hubs mix the whole graph in fewer hops). At 8 layers every model falls to chance; without residual connections this mixes over-smoothing with optimisation difficulty, so that point needs a follow-up with residual/normalised deep architectures.

**4. Heterophily.** With no homophily (h = 1), GCN falls below the MLP (0.46 vs 0.65) on both families, while SAGE, which keeps each node's own features separate, stays at MLP level.

**5. Geometric graphs are a special case:** GCN is weak and *worse* on high-degree nodes, which sit in dense regions where classes overlap; SAGE handles this much better.

## Real graph vs synthetic twins (`python get_cora.py && python run_real.py`)

The twins keep Cora's 2,708 nodes, features and 7 labels, and replace only the edges by an SBM or a homophilous preferential-attachment graph with the same average degree (≈ 3.9) and edge homophily (≈ 0.81).

| Structure | Max degree | Tail exponent | GCN | SAGE | GIN | MLP |
|---|---|---|---|---|---|---|
| Cora (real) | 168 | 2.64 | 0.852 | 0.845 | 0.790 | 0.687 |
| SBM twin | 17 | 3.16 | 0.883 | 0.877 | 0.779 | 0.687 |
| preferential-attachment twin | 110 | 2.59 | 0.905 | 0.914 | 0.838 | 0.687 |

The preferential-attachment twin reproduces Cora's degree distribution (tail exponent 2.59 vs 2.64) and its GCN–GIN gap better than the SBM, which has no hubs at all. But **both twins overestimate GNN accuracy** by 3–7 points and both show a much stronger low-degree penalty than the real graph. Matching degree and homophily is therefore not enough: in Cora, homophily is not spread uniformly across nodes, which neither model captures. That is a concrete target for the next generation of synthetic benchmarks (e.g. degree-dependent homophily).

![Degree distributions](results/degree_ccdf.png)
![Accuracy by degree](results/accuracy_by_degree.png)
![Depth](results/depth.png)

## Limitations and next steps

- Small graphs (2,000–2,708 nodes), one real dataset, no hyperparameter search (same settings for all models).
- Deep models without residual connections or normalisation; add those before drawing conclusions on depth.
- Next: degree-normalised GIN variants, degree-dependent homophily in the generators, more real graphs (citation, social, biological), and connecting the observations to theory for sparse, heavy-tailed random graphs.

## Run it

```bash
pip install -r requirements.txt   # CPU PyTorch is enough
pytest -q                         # 7 tests: generators, normalisation, learning sanity, safe loading
python run_all.py                 # synthetic benchmark (~5 min on 2 CPU cores)
python get_cora.py && python run_real.py   # real-data comparison (~6 min)
```

The Planetoid files are Python pickles; `gnnsf/real.py` loads them with a restricted unpickler that only allows the numpy/scipy classes they contain (a test checks that arbitrary code is blocked).

## Author

Imene Guizani — github.com/imene020
