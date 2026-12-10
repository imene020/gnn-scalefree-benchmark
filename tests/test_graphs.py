import numpy as np
from gnnsf.graphs import GENERATORS, degrees, homophily, tail_exponent, pref_attachment, sbm


def test_generators_valid_and_matched_degree():
    for name, g in GENERATORS.items():
        e, y = g(600, 3, 8, 4.0, np.random.default_rng(0))
        assert (e[:, 0] < e[:, 1]).all()                      # no self loops, sorted
        assert len(np.unique(e, axis=0)) == len(e)            # no duplicates
        assert abs(degrees(e, 600).mean() - 8) < 1.5, name    # matched average degree


def test_homophily_increases_with_h():
    rng = np.random.default_rng(1)
    lo = homophily(*sbm(600, 3, 8, 1.0, rng))
    hi = homophily(*sbm(600, 3, 8, 8.0, rng))
    assert hi > lo + 0.2


def test_preferential_attachment_is_heavy_tailed():
    e_pa, _ = pref_attachment(2000, 2, 8, 1.0, np.random.default_rng(2))
    e_sbm, _ = sbm(2000, 2, 8, 1.0, np.random.default_rng(2))
    d_pa, d_sbm = degrees(e_pa, 2000), degrees(e_sbm, 2000)
    assert d_pa.max() > 4 * d_sbm.max()
    assert tail_exponent(d_pa) < tail_exponent(d_sbm)


def test_fixed_labels_are_kept():
    y = np.repeat([0, 1, 2], 100)
    _, y2 = pref_attachment(300, 3, 6, 4.0, np.random.default_rng(3), y=y)
    assert (y2 == y).all()
