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
