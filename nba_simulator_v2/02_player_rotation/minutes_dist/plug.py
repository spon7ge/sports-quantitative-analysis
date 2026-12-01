"""Guard for plugging the cleaned minutes model into layer 3.

`starting` is the confirmed five. A bundle that still expects
who-played-tonight columns is refused. `minutes_dist.saved_minutes`
scores the completed bundle after this check passes.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

EXCLUDED_SAME_GAME = (
    "starter_min_missing_teammates",
    "total_stars_active",
    "main_starters_out",
)


def assert_pluggable(feature_names: Sequence[str] | Mapping[str, object]) -> list[str]:
    """Return the feature names, or raise if the list is not layer-3 safe."""
    raw: object = feature_names
    if isinstance(feature_names, Mapping):
        raw = feature_names.get("feature_names")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ValueError("minutes bundle has no feature_names list")
    names = [str(name) for name in raw]
    banned = [name for name in names if name in EXCLUDED_SAME_GAME]
    if banned:
        raise ValueError(
            "layer 3 will not score a minutes bundle that uses who played tonight: "
            + ", ".join(banned)
            + ". Retrain without those columns. `starting` is the confirmed five."
        )
    if "starting" not in names:
        raise ValueError("minutes bundle has no confirmed-starter column (`starting`)")
    return names
