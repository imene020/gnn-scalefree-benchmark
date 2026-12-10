"""Download the Planetoid Cora files into data/cora/ (about 0.6 MB)."""
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/kimiyoung/planetoid/master/data/ind.cora."
out = Path("data/cora"); out.mkdir(parents=True, exist_ok=True)
for name in ["x", "y", "tx", "ty", "allx", "ally", "graph", "test.index"]:
    urllib.request.urlretrieve(BASE + name, out / f"ind.cora.{name}")
print("saved to", out)
