"""A layer refits only when its source stamp differs from the artifact."""

import pandas as pd
import pytest
from refresh import coverage_is_stale, needs_refit, pace_is_stale, pace_train_end


def test_a_matching_stamp_is_left_alone_and_a_new_stamp_refits():
    assert needs_refit("abc", "abc") is False
    assert needs_refit("abc", "def") is True
    assert needs_refit(None, "def") is True


def test_an_empty_current_stamp_is_rejected():
    with pytest.raises(ValueError, match="current data stamp"):
        needs_refit("abc", "")


def test_a_recorded_training_end_beats_the_old_feature_table():
    dates = pd.to_datetime(["2026-11-14", "2026-11-01"])
    end = pace_train_end({"train_end": "2026-11-20", "n_games": 1}, dates)
    assert end == pd.Timestamp("2026-11-20")


def test_without_a_training_end_the_feature_table_date_is_used_when_counts_match():
    dates = pd.to_datetime(["2026-11-01", "2026-11-14"])
    end = pace_train_end({"n_games": 2}, dates)
    assert end == pd.Timestamp("2026-11-14")


def test_a_posterior_that_does_not_match_the_feature_table_is_not_guessed():
    dates = pd.to_datetime(["2026-11-14"])
    with pytest.raises(ValueError, match="6338"):
        pace_train_end({"n_games": 6338}, dates)


def test_pace_refits_when_the_available_targets_end_on_a_different_day():
    trained = pd.Timestamp("2026-11-14")
    assert pace_is_stale(trained, pd.Timestamp("2026-11-25")) is True
    assert pace_is_stale(trained, trained) is False
    with pytest.raises(ValueError, match="available"):
        pace_is_stale(trained, pd.NaT)


def test_usage_refits_when_the_play_by_play_game_list_changes():
    assert coverage_is_stale({"a", "b"}, {"a", "b"}) is False
    assert coverage_is_stale({"a"}, {"a", "b"}) is True
    assert coverage_is_stale({"a", "b"}, {"a"}) is True
    with pytest.raises(ValueError, match="source game list"):
        coverage_is_stale({"a"}, set())
