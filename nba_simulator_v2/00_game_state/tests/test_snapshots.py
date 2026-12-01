"""Pinnacle snapshot selection and the margin/total shift."""

from __future__ import annotations

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
from config import GameStateConfig, load_config
from devig import devig_two_way
from scipy.stats import norm
from snapshots import market_targets

from models import MarketTargets, MissingPriceError, NoSnapshotError

DECISION = datetime(2026, 1, 15, 18, 0, tzinfo=UTC)
TARGET_FIELDS = {
    "game_id",
    "decision_ts",
    "snapshot_ts",
    "line_source",
    "spread_home",
    "total_line",
    "mean_margin_home",
    "mean_total",
    "p_home_cover",
    "p_away_cover",
    "p_over",
    "p_under",
    "devig_method",
    "margin_sd",
    "total_sd",
    "margin_shifted",
    "total_shifted",
}


def _frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def _row(**overrides: object) -> dict:
    base: dict[str, object] = {
        "game_id": "G1",
        "snapshot_ts": datetime(2026, 1, 15, 17, 0, tzinfo=UTC),
        "book": "pinnacle",
        "spread_home": -3.5,
        "spread_home_american": -110,
        "spread_away_american": -110,
        "total": 220.5,
        "over_american": -110,
        "under_american": -110,
    }
    base.update(overrides)
    return base


def test_config_defaults_match_the_locked_priors() -> None:
    cfg = load_config()
    assert cfg.devig_method == "proportional"
    assert cfg.snapshot_rule == "latest_at_or_before_decision"
    assert cfg.margin_sd == 12.5
    assert cfg.total_sd == 18
    assert cfg.tempo_scale == 1.0
    assert cfg.home_shock_scale == 1.0
    assert cfg.away_shock_scale == 1.0
    assert cfg.two_way_no_push is True
    assert cfg.team_line_log.endswith(".sqlite")
    # Stage 5 has not created this file. The path is only a pointer.
    assert "05_" in cfg.team_line_log


def test_market_targets_field_contract() -> None:
    assert set(MarketTargets.__dataclass_fields__) == TARGET_FIELDS


def test_even_prices_leave_the_margin_and_total_unshifted(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = load_config()
    out = market_targets(_frame([_row()]), DECISION, cfg)
    captured = capsys.readouterr().out
    assert "margin_sd=12.5" in captured
    assert "total_sd=18" in captured
    assert out.line_source == "pinnacle"
    assert out.devig_method == "proportional"
    assert out.game_id == "G1"
    assert out.spread_home == -3.5
    assert out.total_line == 220.5
    assert out.p_home_cover == 0.5
    assert out.p_away_cover == 0.5
    assert out.p_over == 0.5
    assert out.p_under == 0.5
    # p_home_cover == 0.5 => mean_margin_home = -spread_home
    assert out.mean_margin_home == -out.spread_home
    assert out.mean_margin_home == 3.5
    assert out.mean_total == out.total_line
    assert out.margin_shifted is False
    assert out.total_shifted is False
    assert out.margin_sd == 12.5
    assert out.total_sd == 18
    assert out.decision_ts == DECISION
    assert out.snapshot_ts == datetime(2026, 1, 15, 17, 0, tzinfo=UTC)
    assert out.decision_ts.tzinfo is not None
    assert out.snapshot_ts.tzinfo is not None


def test_shift_uses_inverse_normal_of_the_devigged_probability() -> None:
    cfg = load_config()
    out = market_targets(
        _frame(
            [
                _row(
                    spread_home=-3.5,
                    spread_home_american=-150,
                    spread_away_american=130,
                    total=215.0,
                    over_american=-150,
                    under_american=130,
                )
            ]
        ),
        DECISION,
        cfg,
    )
    p_home, p_away = devig_two_way(-150, 130, "proportional")
    p_over, p_under = devig_two_way(-150, 130, "proportional")
    assert out.p_home_cover == pytest.approx(p_home)
    assert out.p_away_cover == pytest.approx(p_away)
    assert out.p_over == pytest.approx(p_over)
    assert out.p_under == pytest.approx(p_under)
    assert out.p_home_cover + out.p_away_cover == pytest.approx(1.0)
    assert out.p_over + out.p_under == pytest.approx(1.0)
    expected_margin = -out.spread_home + cfg.margin_sd * float(norm.ppf(p_home))
    expected_total = out.total_line + cfg.total_sd * float(norm.ppf(p_over))
    assert out.mean_margin_home == pytest.approx(expected_margin)
    assert out.mean_total == pytest.approx(expected_total)
    assert out.margin_shifted is True
    assert out.total_shifted is True
    # Home is the priced favorite, so the mean margin sits above -spread.
    assert out.mean_margin_home > -out.spread_home
    assert out.mean_total > out.total_line


def test_shin_config_changes_the_cover_probability() -> None:
    cfg = GameStateConfig(devig_method="shin")
    out = market_targets(
        _frame([_row(spread_home_american=-150, spread_away_american=100)]),
        DECISION,
        cfg,
    )
    assert out.devig_method == "shin"
    assert out.p_home_cover == pytest.approx(0.55, abs=1e-12)
    assert out.p_away_cover == pytest.approx(0.45, abs=1e-12)
    assert out.mean_margin_home == pytest.approx(
        3.5 + 12.5 * float(norm.ppf(out.p_home_cover))
    )
    # Total prices are still -110/-110, so the total is not shifted.
    assert out.p_over == 0.5
    assert out.total_shifted is False
    assert out.mean_total == 220.5


def test_integer_spread_still_uses_two_way_prices_without_push_mass() -> None:
    # Spread -3 can push at the book. two_way_no_push does not put mass on a
    # push: the two American prices are de-vigged into a pair that sums to 1.
    cfg = load_config()
    out = market_targets(_frame([_row(spread_home=-3.0)]), DECISION, cfg)
    assert out.spread_home == -3.0
    assert out.p_home_cover + out.p_away_cover == 1.0
    assert out.mean_margin_home == 3.0
    assert "p_push" not in MarketTargets.__dataclass_fields__


def test_latest_pinnacle_at_or_before_decision_is_selected() -> None:
    cfg = load_config()
    rows = [
        _row(
            snapshot_ts=datetime(2026, 1, 15, 16, 0, tzinfo=UTC),
            spread_home=-1.5,
        ),
        _row(
            snapshot_ts=datetime(2026, 1, 15, 17, 30, tzinfo=UTC),
            spread_home=-3.5,
        ),
        _row(
            snapshot_ts=datetime(2026, 1, 15, 18, 30, tzinfo=UTC),
            spread_home=-9.5,
            book="pinnacle",
        ),
        _row(
            snapshot_ts=datetime(2026, 1, 15, 17, 45, tzinfo=UTC),
            spread_home=-8.0,
            book="draftkings",
        ),
    ]
    out = market_targets(_frame(rows), DECISION, cfg)
    assert out.spread_home == -3.5
    assert out.snapshot_ts == datetime(2026, 1, 15, 17, 30, tzinfo=UTC)
    assert out.line_source == "pinnacle"


def test_snapshot_exactly_at_decision_ts_is_eligible() -> None:
    cfg = load_config()
    out = market_targets(
        _frame([_row(snapshot_ts=DECISION, spread_home=-4.5)]),
        DECISION,
        cfg,
    )
    assert out.spread_home == -4.5
    assert out.snapshot_ts == DECISION


def test_snapshot_after_decision_is_never_chosen() -> None:
    cfg = load_config()
    later = datetime(2026, 1, 15, 18, 0, 1, tzinfo=UTC)
    with pytest.raises(NoSnapshotError):
        market_targets(_frame([_row(snapshot_ts=later)]), DECISION, cfg)


def test_comparison_converts_to_utc() -> None:
    cfg = load_config()
    # 10:00 America/Los_Angeles on 2026-01-15 is 18:00 UTC (PST, UTC-8).
    decision = datetime(2026, 1, 15, 10, 0, tzinfo=ZoneInfo("America/Los_Angeles"))
    rows = [
        _row(
            snapshot_ts=datetime(2026, 1, 15, 17, 30, tzinfo=UTC),
            spread_home=-2.5,
        ),
        _row(
            snapshot_ts=datetime(
                2026, 1, 15, 10, 30, tzinfo=ZoneInfo("America/Los_Angeles")
            ),
            spread_home=-9.0,
        ),
    ]
    out = market_targets(_frame(rows), decision, cfg)
    assert out.spread_home == -2.5
    assert out.decision_ts == datetime(2026, 1, 15, 18, 0, tzinfo=UTC)
    assert out.snapshot_ts == datetime(2026, 1, 15, 17, 30, tzinfo=UTC)


def test_naive_decision_and_snapshot_timestamps_are_rejected() -> None:
    cfg = load_config()
    with pytest.raises(ValueError):
        market_targets(_frame([_row()]), datetime(2026, 1, 15, 18, 0), cfg)
    naive_row = _row(snapshot_ts=datetime(2026, 1, 15, 17, 0))
    with pytest.raises(ValueError):
        market_targets(_frame([naive_row]), DECISION, cfg)
    naive_series = _frame([_row()])
    naive_series["snapshot_ts"] = pd.to_datetime(
        naive_series["snapshot_ts"]
    ).dt.tz_localize(None)
    with pytest.raises(ValueError):
        market_targets(naive_series, DECISION, cfg)


def test_rotowire_rows_are_not_relabeled_pinnacle() -> None:
    cfg = load_config()
    out = market_targets(
        _frame([_row(book="rotowire", spread_home=-6.5, total=228.0)]),
        DECISION,
        cfg,
    )
    assert out.line_source == "rotowire"
    assert out.line_source != "pinnacle"
    assert out.spread_home == -6.5
    assert out.total_line == 228.0


def test_pinnacle_wins_over_a_later_rotowire_snapshot() -> None:
    cfg = load_config()
    rows = [
        _row(
            snapshot_ts=datetime(2026, 1, 15, 17, 0, tzinfo=UTC),
            spread_home=-3.5,
            book="pinnacle",
        ),
        _row(
            snapshot_ts=datetime(2026, 1, 15, 17, 40, tzinfo=UTC),
            spread_home=-8.0,
            book="rotowire",
        ),
    ]
    out = market_targets(_frame(rows), DECISION, cfg)
    assert out.line_source == "pinnacle"
    assert out.spread_home == -3.5


def test_rotowire_is_used_when_pinnacle_is_only_after_the_decision() -> None:
    cfg = load_config()
    rows = [
        _row(
            snapshot_ts=datetime(2026, 1, 15, 18, 30, tzinfo=UTC),
            spread_home=-9.0,
            book="pinnacle",
        ),
        _row(
            snapshot_ts=datetime(2026, 1, 15, 16, 0, tzinfo=UTC),
            spread_home=-2.5,
            total=210.0,
            book="rotowire",
            spread_home_american=None,
            spread_away_american=None,
            over_american=None,
            under_american=None,
        ),
    ]
    out = market_targets(_frame(rows), DECISION, cfg)
    assert out.line_source == "rotowire"
    assert out.spread_home == -2.5
    assert out.total_line == 210.0
    assert out.mean_margin_home == 2.5
    assert out.mean_total == 210.0
    assert out.margin_shifted is False
    assert out.p_home_cover == 0.5
    assert out.snapshot_ts == datetime(2026, 1, 15, 16, 0, tzinfo=UTC)


def test_rotowire_after_the_decision_is_not_used() -> None:
    cfg = load_config()
    later = datetime(2026, 1, 15, 18, 30, tzinfo=UTC)
    with pytest.raises(NoSnapshotError):
        market_targets(_frame([_row(book="rotowire", snapshot_ts=later)]), DECISION, cfg)


def test_other_books_do_not_fill_the_rotowire_fallback() -> None:
    cfg = load_config()
    with pytest.raises(NoSnapshotError):
        market_targets(_frame([_row(book="draftkings")]), DECISION, cfg)


def test_fallback_can_be_turned_off() -> None:
    cfg = GameStateConfig(fallback_book="none")
    with pytest.raises(NoSnapshotError):
        market_targets(_frame([_row(book="rotowire")]), DECISION, cfg)


def test_no_eligible_snapshot_prints_priors_then_raises(
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg = load_config()
    with pytest.raises(NoSnapshotError):
        market_targets(_frame([]), DECISION, cfg)
    captured = capsys.readouterr().out
    assert "margin_sd=12.5" in captured
    assert "total_sd=18" in captured


def test_missing_price_raises() -> None:
    cfg = load_config()
    with pytest.raises(MissingPriceError):
        market_targets(_frame([_row(spread_away_american=None)]), DECISION, cfg)
    with pytest.raises(MissingPriceError):
        market_targets(_frame([_row(under_american=float("nan"))]), DECISION, cfg)


def test_ambiguous_timestamp_raises() -> None:
    cfg = load_config()
    ts = datetime(2026, 1, 15, 17, 0, tzinfo=UTC)
    rows = [
        _row(snapshot_ts=ts, spread_home=-3.5),
        _row(snapshot_ts=ts, spread_home=-5.5),
    ]
    with pytest.raises(ValueError):
        market_targets(_frame(rows), DECISION, cfg)


def test_multiple_games_raise() -> None:
    cfg = load_config()
    rows = [_row(game_id="G1"), _row(game_id="G2")]
    with pytest.raises(ValueError):
        market_targets(_frame(rows), DECISION, cfg)


def test_missing_column_raises() -> None:
    cfg = load_config()
    frame = _frame([_row()]).drop(columns=["total"])
    with pytest.raises(ValueError):
        market_targets(frame, DECISION, cfg)


def test_two_way_flag_must_stay_on() -> None:
    with pytest.raises(ValueError):
        GameStateConfig(two_way_no_push=False)


def test_custom_sd_is_the_sd_in_the_shift() -> None:
    cfg = GameStateConfig(margin_sd=10.0, total_sd=20.0)
    out = market_targets(
        _frame(
            [
                _row(
                    spread_home_american=-150,
                    spread_away_american=130,
                    over_american=-150,
                    under_american=130,
                )
            ]
        ),
        DECISION,
        cfg,
    )
    assert out.margin_sd == 10.0
    assert out.total_sd == 20.0
    assert out.mean_margin_home == pytest.approx(
        3.5 + 10.0 * float(norm.ppf(out.p_home_cover))
    )
    assert out.mean_total == pytest.approx(220.5 + 20.0 * float(norm.ppf(out.p_over)))


def test_public_exports() -> None:
    import importlib.util
    from pathlib import Path

    pkg = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("game_state_api", pkg / "__init__.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    exported = (
        "market_targets",
        "sample_latent",
        "build_proxy_line",
        "MarketTargets",
    )
    for name in exported:
        assert hasattr(module, name)
