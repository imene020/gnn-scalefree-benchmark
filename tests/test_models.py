import numpy as np
import torch
from gnnsf.models import sparse_adj, train_eval
from gnnsf.graphs import sbm, contextual_features


def test_gcn_normalisation_rows():
    e = np.array([[0, 1], [1, 2]])
    a = sparse_adj(e, 3, "gcn").to_dense()
    assert torch.allclose(a, a.t())                 # symmetric
    m = sparse_adj(e, 3, "mean").to_dense()
    assert torch.allclose(m.sum(1), torch.ones(3))   # mean aggregation rows sum to 1


def test_graph_helps_on_homophilous_graph():
    rng = np.random.default_rng(0)
    e, y = sbm(600, 3, 10, 8.0, rng)
    x = contextual_features(y, 3, 8, 0.3, rng)
    perm = rng.permutation(600); split = (perm[:120], perm[120:240], perm[240:])
    acc = {m: (train_eval(m, x, y, e, split, epochs=80)[split[2]] == y[split[2]]).mean() for m in ["mlp", "gcn"]}
    assert acc["gcn"] > acc["mlp"] + 0.1
