"""Make ``src/`` importable without installing the package.

Keeps ``pytest`` working in a bare venv (no ``pip install -e .``). The
installed path (CI, Kaggle) ignores this file harmlessly.
"""

import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parent / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)
