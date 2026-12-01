"""Declared Stage 4 defaults.

These values are configuration. They are not estimated from a sample.
``k`` and ``edge_threshold`` are not fitted. ``draws_live`` and
``draws_backtest`` are sample sizes for callers that simulate; tests in this
folder do not draw those sizes, and nothing here places a bet.
"""

from __future__ import annotations

draws_live: int = 10_000
draws_backtest: int = 2_000
k: int = 2
edge_threshold: float = 0.02
devig_method: str = "proportional"
