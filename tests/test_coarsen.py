import numpy as np
import pytest
import scipy.sparse as sp

from gnnsf.coarsen import (adjacency, coarse_graph, coarse_labels, coarsening_matrix, laplacian,
                           lift, project, signal_error, spectral_error)
from gnnsf.graphs import GENERATORS

METHODS = ("random_edge", "heavy_edge", "algebraic", "random_node")


@pytest.fixture(scope="module")
def graph():
    rng = np.random.default_rng(0)
    edges, y = GENERATORS["sbm"](400, 4, 8, 3.0, rng)
    return edges, y, adjacency(edges, 400)


def test_coarsening_matrix_is_a_partition(graph):
    """Every original node belongs to exactly one supernode, and no supernode is empty."""
    _, _, A = graph
    for m in METHODS:
        P = coarsening_matrix(A, m, 0.5, np.random.default_rng(0))
        assert P.shape[0] == A.shape[0]
        rows = np.asarray(P.sum(1)).ravel()
        cols = np.asarray(P.sum(0)).ravel()
        assert np.all(rows == 1), f"{m}: a node is in {rows.min()}..{rows.max()} supernodes"
        assert np.all(cols >= 1), f"{m}: empty supernode"
        assert set(np.unique(P.data)) == {1.0}


def test_matchings_hit_the_requested_size(graph):
    """The three matching methods must land on the requested number of supernodes."""
    _, _, A = graph
    n = A.shape[0]
    for m in ("random_edge", "heavy_edge", "algebraic"):
        for ratio in (0.7, 0.5, 0.3):
            P = coarsening_matrix(A, m, ratio, np.random.default_rng(0))
            assert abs(P.shape[1] - round(ratio * n)) <= 1, (m, ratio, P.shape[1])


def test_random_node_cannot_compress_a_sparse_graph(graph):
    """The naive baseline is kept because it fails in an informative way: dropped nodes with no
    kept neighbour become singletons, so the realised size is far above the requested one."""
    _, _, A = graph
    P = coarsening_matrix(A, "random_node", 0.15, np.random.default_rng(0))
    assert P.shape[1] > 0.15 * A.shape[0] * 1.2


def test_project_then_lift_is_the_supernode_mean(graph):
    _, _, A = graph
    rng = np.random.default_rng(1)
    P = coarsening_matrix(A, "random_edge", 0.5, rng)
    X = rng.normal(size=(A.shape[0], 5))
    Xc = project(P, X)
    assert Xc.shape == (P.shape[1], 5)
    members = np.asarray(P.argmax(1)).ravel()
    for c in range(min(20, P.shape[1])):
        assert np.allclose(Xc[c], X[members == c].mean(0))
    back = lift(P, Xc)
    assert np.allclose(back, Xc[members])


def test_a_constant_signal_survives_exactly(graph):
    """Averaging then copying back cannot change a constant: the error must be zero."""
    _, _, A = graph
    P = coarsening_matrix(A, "heavy_edge", 0.4, np.random.default_rng(0))
    X = np.full((A.shape[0], 3), 2.5)
    assert np.allclose(lift(P, project(P, X)), X)


def test_coarse_graph_has_no_self_loops_and_only_real_edges(graph):
    edges, _, A = graph
    P = coarsening_matrix(A, "random_edge", 0.5, np.random.default_rng(0))
    Ac = coarse_graph(P, A)
    assert Ac.diagonal().sum() == 0
    assert (Ac != Ac.T).nnz == 0
    members = np.asarray(P.argmax(1)).ravel()
    e = np.asarray(edges)
    mapped = {(min(a, b), max(a, b)) for a, b in zip(members[e[:, 0]], members[e[:, 1]]) if a != b}
    coo = sp.triu(Ac).tocoo()
    assert {(i, j) for i, j in zip(coo.row, coo.col)} == mapped


def test_identity_coarsening_preserves_everything(graph):
    """With P = I the summary is the graph itself, so every error must be zero."""
    _, y, A = graph
    P = sp.identity(A.shape[0], format="csr")
    assert spectral_error(A, P, k=10) == pytest.approx(0.0, abs=5e-2)
    assert signal_error(A, P, np.random.default_rng(0)) == pytest.approx(0.0, abs=1e-6)
    yc, purity = coarse_labels(P, y, int(y.max() + 1))
    assert purity == 1.0 and np.array_equal(yc, y)


def test_errors_grow_as_the_summary_shrinks(graph):
    """More compression must not look better by either diagnostic."""
    _, _, A = graph
    rng = np.random.default_rng(0)
    spec, sig = [], []
    for ratio in (0.8, 0.5, 0.25):
        P = coarsening_matrix(A, "heavy_edge", ratio, np.random.default_rng(0))
        spec.append(spectral_error(A, P, k=10))
        sig.append(signal_error(A, P, rng))
    assert spec[0] < spec[-1] and sig[0] < sig[1] < sig[2]


def test_label_purity_falls_with_compression(graph):
    _, y, A = graph
    K = int(y.max() + 1)
    p = [coarse_labels(coarsening_matrix(A, "random_edge", r, np.random.default_rng(0)), y, K)[1]
         for r in (0.8, 0.4)]
    assert 0.0 <= p[1] <= p[0] <= 1.0


def test_normalised_laplacian_is_psd_with_a_zero_eigenvalue(graph):
    _, _, A = graph
    L = laplacian(A).toarray()
    w = np.linalg.eigvalsh(L)
    assert w.min() == pytest.approx(0.0, abs=1e-8)
    assert w.max() <= 2.0 + 1e-8
