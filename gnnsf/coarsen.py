"""Graph coarsening (summarisation), and the two things people claim it preserves.

A coarsening is a surjective map of the n original nodes onto m < n supernodes, written as a
matrix P (n x m) with one 1 per row. From it:

    A_c = P^T A P          coarse adjacency (self-loops from contracted edges removed)
    X_c = (P^T P)^-1 P^T X  coarse signal: the mean of each supernode's members

Theory for signal-aware summarisation usually bounds a *spectral* quantity: the coarse Laplacian
should act on smooth signals like the original one. The question this module exists to ask is
whether that spectral quantity predicts what actually happens to a GNN trained on the summary.

Methods implemented, all O(E) or better:

random_edge   contract a random maximal matching. The standard baseline.
heavy_edge    contract the matching that prefers edges whose endpoints have low degree and many
              common neighbours - the usual "heavy edge" heuristic of multilevel partitioners.
algebraic     contract pairs that are close in an algebraic-distance sense: a few Jacobi
              smoothing sweeps on random vectors, then match neighbours whose smoothed values
              agree. This is the cheap stand-in for spectral similarity.
random_node   keep a random subset of nodes and attach every dropped node to a kept neighbour.
              Deliberately naive; included because it is what "just subsample it" means.
"""
import numpy as np
import scipy.sparse as sp


def adjacency(edges, n):
    e = np.asarray(edges)
    A = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    A = (A + A.T).tocsr()
    A.data[:] = 1.0
    A.setdiag(0)
    A.eliminate_zeros()
    return A


def laplacian(A, normalised=True):
    d = np.asarray(A.sum(1)).ravel()
    if not normalised:
        return sp.diags(d) - A
    dinv = 1.0 / np.sqrt(np.maximum(d, 1e-12))
    return sp.eye(A.shape[0]) - sp.diags(dinv) @ A @ sp.diags(dinv)


# ---------------------------------------------------------------- matchings

def _pairs_to_P(n, partner):
    """Turn a partner array (-1 = unmatched) into the coarsening matrix P."""
    label = -np.ones(n, dtype=int)
    k = 0
    for i in range(n):
        if label[i] >= 0:
            continue
        j = partner[i]
        label[i] = k
        if j >= 0 and label[j] < 0:
            label[j] = k
        k += 1
    return sp.csr_matrix((np.ones(n), (np.arange(n), label)), shape=(n, k))


def _match(A, score, rng, max_contractions=None):
    """Greedy maximal matching, visiting nodes in random order and taking the best free partner.

    max_contractions caps how many pairs are merged, so the last level can stop exactly on the
    requested size instead of overshooting it.
    """
    n = A.shape[0]
    partner = -np.ones(n, dtype=int)
    done = 0
    indptr, indices = A.indptr, A.indices
    for i in rng.permutation(n):
        if max_contractions is not None and done >= max_contractions:
            break
        if partner[i] >= 0:
            continue
        nb = indices[indptr[i]:indptr[i + 1]]
        free = nb[partner[nb] < 0]
        free = free[free != i]
        if len(free) == 0:
            continue
        j = free[int(np.argmax(score(i, free)))]
        partner[i], partner[j] = j, i
        done += 1
    return _pairs_to_P(n, partner)


def coarsening_matrix(A, method, ratio, rng, max_levels=12):
    """Coarsen repeatedly until m <= ratio * n. Returns P (n x m)."""
    n = A.shape[0]
    target = max(2, int(round(ratio * n)))
    P = sp.identity(n, format="csr")
    Ac = A
    deg = np.asarray(A.sum(1)).ravel()
    if method == "algebraic":
        v = _algebraic_distance(A, rng)
    for _ in range(max_levels):
        if Ac.shape[0] <= target:
            break
        if method == "random_edge":
            score = lambda i, nb: rng.random(len(nb))                       # noqa: E731
        elif method == "heavy_edge":
            d = np.asarray(Ac.sum(1)).ravel()
            score = lambda i, nb: 1.0 / (d[nb] + 1.0)                       # noqa: E731
        elif method == "algebraic":
            score = lambda i, nb: -np.abs(v[nb] - v[i]).sum(1)              # noqa: E731
        elif method == "random_node":
            return _random_node(A, ratio, rng)
        else:
            raise ValueError(method)
        cap = Ac.shape[0] - target if Ac.shape[0] // 2 < target else None
        Pl = _match(Ac, score, rng, max_contractions=cap)
        if Pl.shape[1] == Ac.shape[0]:
            break
        P = P @ Pl
        Ac = (Pl.T @ Ac @ Pl).tocsr()
        Ac.setdiag(0); Ac.eliminate_zeros()
        if method == "algebraic":
            cnt = np.asarray(Pl.sum(0)).ravel()
            v = (Pl.T @ v) / cnt[:, None]
    del deg
    return P.tocsr()


def _algebraic_distance(A, rng, k=4, sweeps=12, omega=0.5):
    """A few Jacobi relaxation sweeps on random vectors: neighbours that stay close are similar."""
    n = A.shape[0]
    d = np.maximum(np.asarray(A.sum(1)).ravel(), 1e-12)
    v = rng.random((n, k)) - 0.5
    Dinv = sp.diags(1.0 / d)
    for _ in range(sweeps):
        v = (1 - omega) * v + omega * (Dinv @ (A @ v))
        v /= np.maximum(np.abs(v).max(0, keepdims=True), 1e-12)
    return v


def _random_node(A, ratio, rng):
    """Keep a random subset; attach every dropped node to one kept neighbour (or its own cluster)."""
    n = A.shape[0]
    keep = rng.permutation(n)[:max(2, int(round(ratio * n)))]
    label = -np.ones(n, dtype=int)
    label[keep] = np.arange(len(keep))
    order = rng.permutation(n)
    indptr, indices = A.indptr, A.indices
    for i in order:
        if label[i] >= 0:
            continue
        nb = indices[indptr[i]:indptr[i + 1]]
        kept = nb[label[nb] >= 0]
        label[i] = label[kept[0]] if len(kept) else len(keep) + i
    _, label = np.unique(label, return_inverse=True)
    return sp.csr_matrix((np.ones(n), (np.arange(n), label)), shape=(n, label.max() + 1))


# ---------------------------------------------------------------- what is preserved

def project(P, X):
    """Signal on the coarse graph: the mean over each supernode."""
    cnt = np.asarray(P.sum(0)).ravel()
    return np.asarray(P.T @ X) / cnt[:, None]


def lift(P, Xc):
    """Back to the original nodes: every member takes its supernode's value."""
    return np.asarray(P @ Xc)


def coarse_graph(P, A):
    Ac = (P.T @ A @ P).tocsr()
    Ac.setdiag(0)
    Ac.eliminate_zeros()
    Ac.data[:] = 1.0
    return Ac


def coarse_labels(P, y, n_classes):
    """Majority label of each supernode, and the share of nodes that keep their own label."""
    onehot = sp.csr_matrix((np.ones(len(y)), (np.arange(len(y)), y)), shape=(len(y), n_classes))
    counts = np.asarray((P.T @ onehot).todense())
    yc = counts.argmax(1)
    purity = float((lift(P, yc[:, None]).ravel() == y).mean())
    return yc, purity


def spectral_error(A, P, k=30):
    """Relative error on the first k eigenvalues of the normalised Laplacian - the 'guarantee'."""
    from scipy.sparse.linalg import eigsh
    k = int(min(k, A.shape[0] - 2, P.shape[1] - 2))
    if k < 2:
        return float("nan")
    L = laplacian(A)
    cnt = np.asarray(P.sum(0)).ravel()
    Pi = P @ sp.diags(1.0 / cnt)                     # lift, then average back
    Lc = (Pi.T @ L @ Pi).tocsr()
    S = (Pi.T @ Pi).tocsr()
    w = np.sort(eigsh(L, k=k, which="SM", return_eigenvectors=False, tol=1e-3))[1:]
    wc = np.sort(eigsh(Lc, M=S, k=k, which="SM", return_eigenvectors=False, tol=1e-3))[1:]
    # eigenvalue 1 of a connected normalised Laplacian is exactly 0, so it is dropped:
    # a relative error against 0 is meaningless. The rest are normalised by the true value.
    denom = np.maximum(w, 1e-3)
    return float(np.mean(np.abs(wc - w) / denom))


def signal_error(A, P, rng, n_signals=20, smoothness=10):
    """Project-then-lift error on smooth graph signals, relative to the signal's own norm."""
    from scipy.sparse.linalg import eigsh
    n = A.shape[0]
    L = laplacian(A)
    k = int(min(smoothness, n - 2))
    _, U = eigsh(L, k=k, which="SM", tol=1e-3)
    c = rng.normal(size=(k, n_signals))
    X = U @ c
    X /= np.linalg.norm(X, axis=0, keepdims=True)
    Xh = lift(P, project(P, X))
    return float(np.mean(np.linalg.norm(X - Xh, axis=0)))
