"""Ensure the repo root is on sys.path so ``import limits`` resolves to the
top-level package rather than the test package."""
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
