"""Import this layer's `src`, not another simulator layer's package.

pytest uses the repo `pyproject.toml` and puts the repo root on `sys.path`.
This layer's package is also named `src`, so tests insert the layer ahead of
that root before collection imports the modules.
"""

from __future__ import annotations

import sys
from pathlib import Path

LAYER_ROOT = str(Path(__file__).resolve().parents[1])
if LAYER_ROOT in sys.path:
    sys.path.remove(LAYER_ROOT)
sys.path.insert(0, LAYER_ROOT)
