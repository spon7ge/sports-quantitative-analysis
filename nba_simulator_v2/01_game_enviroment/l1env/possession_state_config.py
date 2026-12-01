"""Defaults for possessions conditional on a latent game state.

These knobs belong to this stage. They do not change ``PaceModelConfig``:
``use_market_total`` stays false, and the saved PyMC pace model is not refit.
``sigma_game`` and ``sigma_eps`` are unfitted priors. This pass does not
estimate them from data.
"""

from __future__ import annotations

from dataclasses import dataclass

LINE_SOURCES: tuple[str, ...] = ("pinnacle", "rotowire", "proxy_line")

# Printed when the possession sampler runs. Not estimated in this pass.
SIGMA_GAME_DEFAULT = 0.025
SIGMA_EPS_DEFAULT = 0.02


@dataclass(frozen=True)
class PossessionStateConfig:
    """Covariates and the unfitted count/duration sampler.

    ``use_market_lines`` turns on ``devig_total`` and ``abs_spread`` in
    ``game_feature_frame``. It does not turn on ``PaceModelConfig.use_market_total``.

    ``x_abs_spread`` divides ``abs_spread`` by 10. That divisor is a unit
    choice, not a fitted coefficient. ``total_ref`` is the same kind of scale
    for ``x_total = log(devig_total / total_ref)``; 225 matches the pace
    design's fallback when a game has no posted total.

    Regulation possession counts are clipped to ``[min_possessions,
    max_possessions]`` per team after rounding.
    """

    use_market_lines: bool = True
    sigma_game: float = SIGMA_GAME_DEFAULT
    sigma_eps: float = SIGMA_EPS_DEFAULT
    # Same numeric default as sigma_game, different job: it shortens raw
    # durations when tempo is high. Reconciliation then refills the clock.
    duration_tempo_scale: float = SIGMA_GAME_DEFAULT
    duration_sigma: float = SIGMA_EPS_DEFAULT
    min_possessions: int = 70
    max_possessions: int = 130
    # Same cutoff as DurationModelConfig: a possession that starts with
    # strictly less than this many seconds left is an end-of-period possession.
    end_period_cutoff_s: float = 36.0
    total_ref: float = 225.0
    shrink_k: float = 10.0
    league_ppg_fallback: float = 112.0
