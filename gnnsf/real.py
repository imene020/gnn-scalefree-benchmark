"""Load the Cora citation graph from the original Planetoid files
(github.com/kimiyoung/planetoid) and build matched synthetic twins.

The Planetoid files are Python pickles. Unpickling untrusted data can run
code, so we use a restricted unpickler that only allows the numpy / scipy /
collections classes these files actually contain.
"""
import io, pickle
from pathlib import Path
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
