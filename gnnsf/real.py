<<<<<<< HEAD
"""Load the Cora citation graph from the original Planetoid files
(github.com/kimiyoung/planetoid) and build matched synthetic twins.

The Planetoid files are Python pickles. Unpickling untrusted data can run
code, so we use a restricted unpickler that only allows the numpy / scipy /
collections classes these files actually contain.
"""
import io, pickle
from pathlib import Path
=======
"""Load Planetoid citation graphs (Cora, CiteSeer) and build matched synthetic twins.

The Planetoid files are Python pickles. Unpickling untrusted data can run code, so we use a
restricted unpickler that only allows the numpy / scipy / collections classes these files
actually contain.
"""
import io
import pickle
from pathlib import Path

>>>>>>> 191005a (Graph summarisation on real and synthetic graphs: the spectral guarantee does not transfer between graphs (pooled Spearman +0.27), label purity predicts the downstream loss best, and real citation graphs keep 90% of accuracy at 15% of their nodes while synthetic benchmarks keep 40%)
import numpy as np

ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("scipy.sparse.csr", "csr_matrix"), ("scipy.sparse._csr", "csr_matrix"),
    ("collections", "defaultdict"), ("builtins", "list"), ("builtins", "set"),
    ("__builtin__", "list"), ("__builtin__", "set"), ("__builtin__", "object"),
    ("copy_reg", "_reconstructor"), ("copyreg", "_reconstructor"), ("builtins", "object"),
}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            module = {"__builtin__": "builtins", "copy_reg": "copyreg"}.get(module, module)
            if module == "scipy.sparse.csr":
                module = "scipy.sparse"
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked {module}.{name}")


def _load(path):
    with open(path, "rb") as f:
        return SafeUnpickler(io.BytesIO(f.read()), encoding="latin1").load()


<<<<<<< HEAD
def load_cora(folder):
    folder = Path(folder)
    x, y, tx, ty, allx, ally, graph = (_load(folder / f"ind.cora.{n}") for n in
                                        ["x", "y", "tx", "ty", "allx", "ally", "graph"])
    test_idx = np.loadtxt(folder / "ind.cora.test.index", dtype=int)
    feats = np.vstack([allx.toarray(), tx.toarray()])
    labels = np.vstack([ally, ty]).argmax(1)
    order = np.sort(test_idx)
    feats[test_idx] = feats[order]; labels[test_idx] = labels[order]
    n = feats.shape[0]
    edges = np.array([(i, j) for i, nbrs in graph.items() for j in nbrs if i != j and i < n and j < n])
    edges = np.unique(np.sort(edges, 1), axis=0)
    feats = feats / np.maximum(feats.sum(1, keepdims=True), 1)
    return edges, labels, feats.astype(np.float32)
=======
def load_planetoid(folder, name="cora"):
    """Return (edges, labels, features) for a Planetoid citation graph.

    The test rows (`tx`, `ty`) are stored in the order of `test.index`, not in node order, so
    they are written back at their own absolute node indices. CiteSeer additionally has isolated
    test nodes that appear in the graph but have no row in the files; those keep zero features
    and class 0, which is what every standard loader does.
    """
    folder = Path(folder)
    x, y, tx, ty, allx, ally, graph = (_load(folder / f"ind.{name}.{n}") for n in
                                       ["x", "y", "tx", "ty", "allx", "ally", "graph"])
    test_idx = np.asarray(np.loadtxt(folder / f"ind.{name}.test.index", dtype=int))
    tx_d, ty_d = tx.toarray(), np.asarray(ty)
    allx_d, ally_d = allx.toarray(), np.asarray(ally)

    n = int(max(test_idx.max() + 1, allx_d.shape[0] + tx_d.shape[0]))
    feats = np.zeros((n, allx_d.shape[1]), dtype=np.float32)
    onehot = np.zeros((n, ally_d.shape[1]), dtype=np.float32)
    feats[: allx_d.shape[0]] = allx_d
    onehot[: ally_d.shape[0]] = ally_d
    feats[test_idx] = tx_d
    onehot[test_idx] = ty_d
    isolated = np.flatnonzero(onehot.sum(1) == 0)
    onehot[isolated, 0] = 1.0
    labels = onehot.argmax(1)

    edges = np.array([(i, j) for i, nbrs in graph.items() for j in nbrs
                      if i != j and i < n and j < n])
    edges = np.unique(np.sort(edges, 1), axis=0)
    feats = feats / np.maximum(feats.sum(1, keepdims=True), 1)
    return edges, labels, feats.astype(np.float32)


def load_cora(folder):
    """Backwards-compatible alias used by run_real.py."""
    return load_planetoid(folder, "cora")
>>>>>>> 191005a (Graph summarisation on real and synthetic graphs: the spectral guarantee does not transfer between graphs (pooled Spearman +0.27), label purity predicts the downstream loss best, and real citation graphs keep 90% of accuracy at 15% of their nodes while synthetic benchmarks keep 40%)
