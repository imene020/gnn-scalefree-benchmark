"""Real labelled graphs, and structural features for the ones that ship without node features.

cora      Planetoid files (get_cora.py): 2,708 papers, 1,433 bag-of-words features, 7 classes.
citeseer  Planetoid files: 3,327 papers, 3,703 bag-of-words features, 6 classes.
polblogs  Hugging Face `manify/polblogs`: 1,222 political blogs, 2 classes, adjacency only.

For the two without features, nodes are described by structure alone: degree, clustering
coefficient, mean and max neighbour degree, and a few algebraic-distance coordinates. That is
the honest option - inventing features would make the summarisation results meaningless.
"""
import os

import numpy as np
import scipy.sparse as sp

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "data", "graphs")


def load_parquet_graph(name, folder=DATA):
    """Adjacency and labels from a manify/* parquet file."""
    import pyarrow.parquet as pq
    row = pq.read_table(os.path.join(folder, name + ".parquet")).to_pylist()[0]
    A = np.asarray(row["adjacency"], dtype=np.float32)
    A = ((A + A.T) > 0).astype(np.float32)
    np.fill_diagonal(A, 0)
    y = np.asarray(row["classification_labels"], dtype=np.int64)
    edges = np.argwhere(np.triu(A) > 0)
    return edges, y


def structural_features(A, rng, n_alg=8):
    """Describe each node by its neighbourhood, with no access to labels."""
    from .coarsen import _algebraic_distance
    n = A.shape[0]
    deg = np.asarray(A.sum(1)).ravel()
    A2 = (A @ A).tocsr()
    tri = np.asarray(A.multiply(A2).sum(1)).ravel()
    poss = np.maximum(deg * (deg - 1), 1.0)
    clustering = tri / poss
    nb_deg_sum = np.asarray(A @ deg[:, None]).ravel()
    mean_nb = nb_deg_sum / np.maximum(deg, 1)
    A_lil = A.tocsr()
    max_nb = np.zeros(n)
    for i in range(n):
        nb = A_lil.indices[A_lil.indptr[i]:A_lil.indptr[i + 1]]
        max_nb[i] = deg[nb].max() if len(nb) else 0.0
    alg = _algebraic_distance(A, rng, k=n_alg)
    X = np.column_stack([np.log1p(deg), clustering, np.log1p(mean_nb), np.log1p(max_nb), alg])
    X = (X - X.mean(0)) / np.maximum(X.std(0), 1e-6)
    return X.astype(np.float32)


def load(name, rng):
    """Return (edges, labels, features) for one of the three real graphs."""
    from .coarsen import adjacency
    if name in ("cora", "citeseer"):
        from .real import load_planetoid
        return load_planetoid(os.path.join(HERE, "data", name), name)
    if name.endswith("_nofeat"):
        base = name[: -len("_nofeat")]
        edges, y = load_parquet_graph(base)
        A = adjacency(edges, len(y))
        return edges, y, structural_features(A, rng)
    edges, y = load_parquet_graph(name)
    A = adjacency(edges, len(y))
    return edges, y, structural_features(A, rng)


def largest_component(edges, y, X):
    """Restrict to the largest connected component, so coarsening ratios mean what they say."""
    from scipy.sparse.csgraph import connected_components

    from .coarsen import adjacency
    n = len(y)
    A = adjacency(edges, n)
    ncomp, lab = connected_components(A, directed=False)
    if ncomp == 1:
        return edges, y, X
    keep = np.flatnonzero(lab == np.bincount(lab).argmax())
    remap = -np.ones(n, dtype=int)
    remap[keep] = np.arange(len(keep))
    e = np.asarray(edges)
    m = (remap[e[:, 0]] >= 0) & (remap[e[:, 1]] >= 0)
    return remap[e[m]], y[keep], X[keep]
