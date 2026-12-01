"""Stage 2 defaults.

Blowout thresholds match the declared garbage constants in
``minutes_gbm.config``. They were not refit on box scores or play-by-play.
``minutes_gbm.blowout`` can still build historical features; the in-game rules
do not call that fitter.
"""

from __future__ import annotations

from minutes_gbm.config import GARBAGE_LATE_MARGIN, GARBAGE_LATE_SECONDS, GARBAGE_MARGIN
from minutes_gbm.ingame_subs import InGameSubConfig

BLOWOUT_THRESHOLDS_REFIT = False
BLOWOUT_THRESHOLD_NOTE = (
    "Blowout thresholds match minutes_gbm.config GARBAGE_MARGIN, "
    "GARBAGE_LATE_MARGIN, and GARBAGE_LATE_SECONDS. They were declared, not refit."
)

DEFAULT_SUB_CONFIG = InGameSubConfig(
    blowout_margin=float(GARBAGE_MARGIN),
    blowout_late_margin=float(GARBAGE_LATE_MARGIN),
    blowout_late_seconds=float(GARBAGE_LATE_SECONDS),
)

if DEFAULT_SUB_CONFIG != InGameSubConfig():
    raise RuntimeError("InGameSubConfig defaults drifted from the declared garbage constants")

# Off unless a caller passes p_dnp_floor into minute_target_distribution.
# An available player with a positive q10 keeps p_dnp at 0.
P_DNP_FLOOR: float | None = None

OPEN_DECISION_DEFAULT = (
    "Minute targets come from the market line (spread and total). "
    "Realized minutes come from in-game rules, which Stage 3 will apply on the simulated path. "
    "This stage does not scale the template after the fact for blowouts."
)

LINE_SOURCES = frozenset({"pinnacle", "rotowire", "proxy_line"})
AVAILABILITY_SOURCES = frozenset({"oracle_availability", "report"})
