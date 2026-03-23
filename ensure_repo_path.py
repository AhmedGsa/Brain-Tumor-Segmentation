"""Put repo root on sys.path for notebooks (see exec in notebooks/*.ipynb)."""
import sys
from pathlib import Path

for _repo in (Path.cwd().resolve(), Path.cwd().resolve().parent):
    if (_repo / "universeg" / "__init__.py").is_file():
        _s = str(_repo)
        if _s not in sys.path:
            sys.path.insert(0, _s)
        break
