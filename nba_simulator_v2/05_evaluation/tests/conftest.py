"""Put the Stage 5 directory on sys.path.

The folder name ``05_evaluation`` is not a legal Python identifier, so tests
import sibling modules after this path insert.
"""

from __future__ import annotations

import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))
