"""Make `l1env` importable when pytest is launched from the repo root."""

from __future__ import annotations

import sys
from pathlib import Path

_LAYER_ROOT = str(Path(__file__).resolve().parents[1])
if _LAYER_ROOT not in sys.path:
    sys.path.insert(0, _LAYER_ROOT)
