"""Put the Stage 4 directory on sys.path.

The folder name ``04_props`` is not a legal Python identifier, so tests import
sibling modules (``props``, ``config``) after this path insert. This directory
is not the attempt-budget layer in ``04_player_opportunities``.
"""

from __future__ import annotations

import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))
