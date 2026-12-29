import os
import sys
from pathlib import Path

# With conda's MKL numpy, the tests' child processes (scripts/train.py imports torch before numpy) fail
# when this process picked MKL's INTEL threading layer; GNU works with torch's libgomp in both.
os.environ.setdefault("MKL_THREADING_LAYER", "GNU")

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
