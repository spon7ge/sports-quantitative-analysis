"""Split a roster into available and out before template selection.

``oracle_availability`` means the available set is the players who appear in
the realized box score. That is the offline label, because this repo has no
inactive list. ``report`` means the caller passed an explicit pregame list.
One call carries one source. Out players get a minute target of 0 and
``p_dnp`` of 1, and they are removed from ``available_player_ids``.

``simulate_rotation`` already drops anyone outside that list. The helpers here
build that call. They do not sample a template.
"""

from __future__ import annotations

import numpy as np

_SOURCES = frozenset({"oracle_availability", "report"})


def gate_available(roster_ids, available_ids, source: str) -> dict:
    """Out ids are roster minus available. Each out id has minutes 0 and p_dnp 1."""
    label = _source(source)
    roster = set(_id_list(roster_ids, "roster_ids"))
    available = set(_id_list(available_ids, "available_ids"))
    extra = sorted(available - roster)
    if extra:
        raise ValueError(f"available ids not on the roster: {extra}")
    out_ids = sorted(roster - available)
    kept = sorted(roster & available)
    return {
        "availability_source": label,
        "roster_ids": sorted(roster),
        "available_player_ids": kept,
        "out_player_ids": out_ids,
        "minutes": {player_id: 0.0 for player_id in out_ids},
        "p_dnp": {player_id: 1.0 for player_id in out_ids},
    }


def rotation_call_from_availability(roster_ids, available_ids, source: str, **simulate_kwargs) -> dict:
    """Keyword arguments for ``simulate_rotation`` after the availability gate.

    Out players are omitted from ``available_player_ids``. A starter who is out
    raises before any template is drawn. This function does not sample.
    """
    gated = gate_available(roster_ids, available_ids, source)
    starters = _id_list(simulate_kwargs.get("starting_five") or [], "starting_five")
    scratched = sorted(set(starters) & set(gated["out_player_ids"]))
    if scratched:
        raise ValueError(f"starting_five includes players who are out: {scratched}")
    provenance = dict(simulate_kwargs.get("input_provenance") or {})
    existing = provenance.get("availability_source")
    if existing is not None and existing != gated["availability_source"]:
        raise ValueError(
            f"availability sources must not be mixed: {existing!r} and {gated['availability_source']!r}"
        )
    provenance["availability_source"] = gated["availability_source"]
    kwargs = dict(simulate_kwargs)
    kwargs["available_player_ids"] = list(gated["available_player_ids"])
    kwargs["input_provenance"] = provenance
    return {
        "availability_source": gated["availability_source"],
        "out_player_ids": list(gated["out_player_ids"]),
        "minutes": dict(gated["minutes"]),
        "p_dnp": dict(gated["p_dnp"]),
        "simulate_rotation_kwargs": kwargs,
    }


def simulate_gated_rotation(roster_ids, available_ids, source: str, *, runner=None, **simulate_kwargs) -> dict:
    """Call ``simulate_rotation`` with out players already removed.

    ``runner`` defaults to ``simulate_rotation``. Tests pass a fake runner so
    template sampling stays out of this check. The returned dict carries
    ``availability_source`` and zero minute targets for the out ids.
    """
    built = rotation_call_from_availability(roster_ids, available_ids, source, **simulate_kwargs)
    if runner is None:
        from src.simulate import simulate_rotation

        runner = simulate_rotation
    raw = runner(**built["simulate_rotation_kwargs"])
    if not isinstance(raw, dict):
        raise TypeError("rotation runner must return a dict")
    result = dict(raw)
    provenance = dict(result.get("input_provenance") or built["simulate_rotation_kwargs"]["input_provenance"])
    existing = provenance.get("availability_source")
    if existing is not None and existing != source:
        raise ValueError(f"availability sources must not be mixed: {existing!r} and {source!r}")
    provenance["availability_source"] = source
    result["availability_source"] = source
    result["input_provenance"] = provenance
    result["out_player_ids"] = list(built["out_player_ids"])
    result["out_minutes"] = dict(built["minutes"])
    result["out_p_dnp"] = dict(built["p_dnp"])
    return result


def _source(source: str) -> str:
    if source not in _SOURCES:
        raise ValueError("availability_source must be 'oracle_availability' or 'report', got " + repr(source))
    return source


def _id_list(values, name: str) -> list[int]:
    return [_require_int(value, name) for value in values]


def _require_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be integers, got {value!r}")
    return int(value)
