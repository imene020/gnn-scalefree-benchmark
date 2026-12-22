<<<<<<< HEAD
"""Download the Planetoid Cora files into data/cora/ (about 0.6 MB)."""
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/kimiyoung/planetoid/master/data/ind.cora."
out = Path("data/cora"); out.mkdir(parents=True, exist_ok=True)
for name in ["x", "y", "tx", "ty", "allx", "ally", "graph", "test.index"]:
    urllib.request.urlretrieve(BASE + name, out / f"ind.cora.{name}")
print("saved to", out)
=======
"""Download Planetoid files (Cora and CiteSeer) into data/<name>/ (about 1.5 MB)."""
import sys
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/kimiyoung/planetoid/master/data/ind."
for name in (sys.argv[1:] or ["cora", "citeseer"]):
    out = Path("data") / name
    out.mkdir(parents=True, exist_ok=True)
    for part in ["x", "y", "tx", "ty", "allx", "ally", "graph", "test.index"]:
        urllib.request.urlretrieve(f"{BASE}{name}.{part}", out / f"ind.{name}.{part}")
    print("saved", out)
>>>>>>> 191005a (Graph summarisation on real and synthetic graphs: the spectral guarantee does not transfer between graphs (pooled Spearman +0.27), label purity predicts the downstream loss best, and real citation graphs keep 90% of accuracy at 15% of their nodes while synthetic benchmarks keep 40%)
