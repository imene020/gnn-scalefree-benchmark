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

## Main results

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

## Real graph vs synthetic twins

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

## Author

Imene Guizani — github.com/imene020

---

# Part 2 — Graph summarisation: does the guarantee predict what the GNN loses?

**A summarised graph is supposed to keep what matters. The quantity the theory bounds is
spectral. On five graphs, three real and two synthetic, that spectral quantity does not transfer
between graphs at all — and the cheapest diagnostic of the three predicts the damage best.**

Coarsening (summarisation) maps the *n* nodes onto *m < n* supernodes through a matrix **P**, so
that `A_c = PᵀAP` and the signal becomes each supernode's mean. Signal-aware summarisation is
normally justified by a spectral bound: the coarse Laplacian should act on smooth signals like
the original. `run_coarsen.py` asks whether that bound says anything about the thing a
practitioner cares about — the accuracy of a GNN trained on the summary and deployed on the
original graph.

## Data

| Graph | Nodes | Edges | Features | Classes | Source |
|---|---|---|---|---|---|
| Cora | 2,485 | 5,069 | 1,433 bag-of-words | 7 | Planetoid (`get_cora.py`) |
| CiteSeer | 2,120 | 3,679 | 3,703 bag-of-words | 6 | Planetoid |
| PolBlogs | 1,222 | 16,714 | 12 structural | 2 | Hugging Face `manify/polblogs` |
| SBM | 2,000 | ≈8,000 | 16-d, SNR 0.35 | 4 | `gnnsf/graphs.py` |
| preferential attachment | 2,000 | ≈8,000 | 16-d, SNR 0.35 | 4 | `gnnsf/graphs.py` |

All graphs are reduced to their largest connected component so that a compression ratio means
what it says. PolBlogs ships without node features, so its nodes are described by structure
alone — degree, clustering, neighbour degrees and algebraic-distance coordinates — never by
anything derived from the labels.

## Method

Four coarsening methods, all label-blind: **random_edge** (contract a random matching),
**heavy_edge** (prefer low-degree endpoints), **algebraic** (match neighbours that stay close
under Jacobi smoothing — the cheap stand-in for spectral similarity), and **random_node** (keep a
random subset and attach the rest), at four ratios and three seeds.

For each summary we measure the two things theory tracks — the relative error on the first 30
eigenvalues of the normalised Laplacian, and the project-then-lift error on smooth graph signals
— plus label purity, and then the thing that matters: train a 2-layer GCN on the summary using
only training-node labels, lift its predictions back to the original nodes, and score on the
original test nodes.

![Accuracy retained against compression](results/coarsen_retained.png)

## Results

**1. Real citation graphs are far more compressible than the synthetic graphs used to study
this.** CiteSeer keeps 90–96% of its accuracy at 15% of the nodes; Cora keeps 85–90%. The SBM
and the preferential-attachment graph keep **38–46%** at the same ratio. The reason is visible
in the setup rather than the method: where the node features carry the class signal, the summary
can throw away most of the graph and the GNN barely notices; where the *graph* carries the
signal, as in the contextual-SBM design, summarising destroys the thing being learned from. A
coarsening method validated on synthetic benchmarks is being judged in the hardest regime.

**2. The spectral guarantee does not transfer between graphs.** Pooled across all 240 runs, the
Spearman correlation between eigenvalue error and accuracy retained is **+0.27** — the wrong
sign. An eigenvalue error of 0.5 means near-total collapse on a preferential-attachment graph
and no measurable loss on CiteSeer. The clouds in the figure below do not overlap.

![The guarantee against the measured loss](results/coarsen_guarantee.png)

**3. Within a single graph all three diagnostics do track the loss, and the cheapest one wins.**
Mean |Spearman| across the five graphs: eigenvalue error **0.83**, signal error **0.85**, label
purity **0.90**. Purity costs one sparse matrix product; the eigenvalue error costs a partial
eigendecomposition and is the weakest of the three on four graphs out of five.

**4. Method ranking is graph-dependent, so there is no safe default.** On PolBlogs the algebraic
matching keeps 97% of accuracy at 15% of nodes while random_edge keeps 86%. On the two synthetic
families the three matchings are indistinguishable and only the naive baseline separates. And
`random_node` cannot compress a sparse graph at all: asked for 15% it returns 20–38%, because
dropped nodes with no surviving neighbour become singletons — a failure the test suite pins down
rather than hides.

| retained at 15% of nodes | random_edge | heavy_edge | algebraic | random_node |
|---|---|---|---|---|
| Cora | 0.78 | 0.87 | 0.85 | 0.90\* |
| CiteSeer | 0.90 | 0.93 | 0.94 | 0.96\* |
| PolBlogs | 0.86 | 0.95 | **0.97** | 0.78\* |
| SBM | 0.40 | 0.39 | 0.38 | 0.44\* |
| preferential attachment | 0.40 | 0.37 | 0.44 | 0.46\* |

\* `random_node` never reached 15%; its realised ratios are 0.20–0.38, so its column is not
comparable with the others. It is reported because leaving it out would hide why it fails.

## What this does not show

Five graphs, one GNN architecture, three seeds, and one summarisation family (node contraction;
no edge sparsification, no spectral sparsifiers with proven bounds). The spectral diagnostic
here is an eigenvalue error, not the restricted spectral approximation constant that the
sharpest bounds use, so point 2 is a statement about a practical proxy, not a disproof of any
particular theorem. The acceptance of the synthetic graphs is also by construction: their
features are deliberately weak, which is what makes the graph matter.

## Run it

```bash
python get_cora.py cora citeseer          # Planetoid files
python run_coarsen.py cora                # ~3 min on 2 CPU cores
python run_coarsen.py collect
python figures_coarsen.py
pytest -q                                 # 17 tests
```

`tests/test_coarsen.py` checks the claims the results depend on: that every coarsening is a true
partition, that the matchings hit the requested size, that project-then-lift is exactly the
supernode mean and leaves a constant signal untouched, that the coarse graph contains exactly
the mapped edges and no self-loops, that the identity coarsening gives zero error on every
diagnostic, and that both error measures grow as the summary shrinks.
>>>>>>> 191005a (Graph summarisation on real and synthetic graphs: the spectral guarantee does not transfer between graphs (pooled Spearman +0.27), label purity predicts the downstream loss best, and real citation graphs keep 90% of accuracy at 15% of their nodes while synthetic benchmarks keep 40%)
