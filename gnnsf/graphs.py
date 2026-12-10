"""Random graph models with planted node labels.

All generators return (edges, labels): an undirected edge list as an (E, 2)
int array without self-loops or duplicates, and a label per node. Every model
has the same two knobs, so graph *families* can be compared at equal average
degree and equal homophily:

- avg_deg: target average degree;
- h: homophily strength, the odds ratio of linking inside vs across classes.

Graphon-type (latent position) models: stochastic block model (SBM) and a
random geometric graph whose positions are correlated with the labels.
Scale-free models: preferential attachment with homophily (Barabási–Albert
type, degree exponent near 3) and super-/sub-linear preferential attachment,
where the attachment kernel is deg**alpha.
"""
import numpy as np


def _clean(edges, n):
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    e = e[e[:, 0] != e[:, 1]]
    e = np.sort(e, axis=1)
    e = np.unique(e, axis=0)
    return e


def labels_balanced(n, k, rng):
    y = np.arange(n) % k
    rng.shuffle(y)
    return y


def sbm(n, k, avg_deg, h, rng, y=None):
    """Planted partition: p_in / p_out = h, calibrated to avg_deg."""
    y = labels_balanced(n, k, rng) if y is None else np.asarray(y)
    # expected degree = p_out * (n/k*h + n - n/k)  (approximately)
    p_out = avg_deg / (n / k * h + n - n / k)
    p_in = h * p_out
    iu = np.triu_indices(n, 1)
    same = y[iu[0]] == y[iu[1]]
    p = np.where(same, p_in, p_out)
    keep = rng.random(p.shape) < p
    return _clean(np.stack([iu[0][keep], iu[1][keep]], 1), n), y


def geometric(n, k, avg_deg, h, rng, dim=2):
    """Latent positions on the torus, class-dependent means; link if close.
    A graphon model whose kernel is a distance threshold. Homophily comes from
    class-clustered positions (spread controlled by h)."""
    y = labels_balanced(n, k, rng)
    centers = rng.random((k, dim))
    spread = 0.3 / np.sqrt(h)
    x = (centers[y] + rng.normal(0, spread, (n, dim))) % 1.0
    d = np.abs(x[:, None, :] - x[None, :, :])
    d = np.minimum(d, 1 - d)
    dist = np.sqrt((d ** 2).sum(-1))
    iu = np.triu_indices(n, 1)
    r = np.quantile(dist[iu], avg_deg / (n - 1))
    keep = dist[iu] <= r
    return _clean(np.stack([iu[0][keep], iu[1][keep]], 1), n), y


def pref_attachment(n, k, avg_deg, h, rng, alpha=1.0, y=None):
    """Growth model: each new node attaches m = avg_deg/2 edges to existing
    nodes chosen with probability proportional to deg**alpha, multiplied by h
    when the target has the same label. alpha=1 gives a scale-free degree
    distribution (power-law tail, exponent ~3); alpha>1 concentrates edges
    on a few hubs; alpha<1 gives stretched-exponential tails."""
    y = labels_balanced(n, k, rng) if y is None else np.asarray(y)
    m = max(1, int(round(avg_deg / 2)))
    m0 = m + 1
    edges = [(i, j) for i in range(m0) for j in range(i + 1, m0)]
    deg = np.zeros(n)
    for i, j in edges:
        deg[i] += 1; deg[j] += 1
    for v in range(m0, n):
        w = deg[:v] ** alpha * np.where(y[:v] == y[v], h, 1.0)
        w = w / w.sum()
        targets = rng.choice(v, size=min(m, v), replace=False, p=w)
        for t in targets:
            edges.append((v, t)); deg[v] += 1; deg[t] += 1
    return _clean(edges, n), y


GENERATORS = {
    "sbm": lambda n, k, d, h, rng: sbm(n, k, d, h, rng),
    "geometric": lambda n, k, d, h, rng: geometric(n, k, d, h, rng),
    "pa_linear": lambda n, k, d, h, rng: pref_attachment(n, k, d, h, rng, alpha=1.0),
    "pa_superlinear": lambda n, k, d, h, rng: pref_attachment(n, k, d, h, rng, alpha=1.3),
}


def degrees(edges, n):
    return np.bincount(edges.ravel(), minlength=n)


def homophily(edges, y):
    """Edge homophily: share of edges joining two nodes of the same class."""
    return float((y[edges[:, 0]] == y[edges[:, 1]]).mean())


def tail_exponent(deg, dmin=None):
    """Discrete power-law exponent, maximum-likelihood (Clauset et al. 2009
    approximation) over degrees >= dmin."""
    deg = deg[deg > 0]
    dmin = dmin or max(int(np.quantile(deg, 0.5)), 1)
    x = deg[deg >= dmin]
    return float(1 + len(x) / np.sum(np.log(x / (dmin - 0.5))))


def contextual_features(y, k, dim, snr, rng):
    """Contextual-SBM-style features: class mean + Gaussian noise. Low snr
    means features alone are weak and the graph has to help."""
    means = rng.normal(0, 1, (k, dim))
    means /= np.linalg.norm(means, axis=1, keepdims=True)
    return (snr * means[y] + rng.normal(0, 1, (len(y), dim)) / np.sqrt(dim)).astype(np.float32)
