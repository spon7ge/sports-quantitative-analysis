"""Put the Stage 0 package directory on sys.path.

The folder name ``00_game_state`` is not a legal Python identifier, so tests
import sibling modules (``devig``, ``snapshots``, ...) after this path insert.
``python -m refit_sds`` is run with this directory as the working directory.
"""

from __future__ import annotations

import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))
