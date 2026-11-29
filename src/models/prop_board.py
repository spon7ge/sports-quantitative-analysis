"""Compare a player's counting-stat history with a two-way prop price.

``over_prob`` and ``nb_over_prob`` keep the definitions already used in the
learning notebook. Half-lines cannot push. An integer line pushes on the
number and the stake is returned, so the no-vig price is the over rate among
decisive outcomes, while expected value uses the unconditional win and loss
chances.
"""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from src.models.odds import (
    american_to_implied_probability,
    expected_value,
    remove_vig,
)

# Opponent defensive rating is points allowed per 100 possessions, so it
# moves a scoring prop more than a steal or assist prop. The weight damps
# that ratio for the other counting stats instead of pretending it is a
# separate matchup model.
DEFENSE_WEIGHT = {
    "pts": 1.0,
    "reb": 0.35,
    "ast": 0.25,
    "stl": 0.15,
    "blk": 0.40,
    "pa": 0.70,
    "pra": 0.75,
    "ra": 0.30,
}
_STAT_PARTS = {
    "pts": ("pts",),
    "reb": ("reb",),
    "ast": ("ast",),
    "stl": ("stl",),
    "blk": ("blk",),
    "pa": ("pts", "ast"),
    "pra": ("pts", "reb", "ast"),
    "ra": ("reb", "ast"),
}
_LINEUP = tuple(f"player_{slot}" for slot in range(1, 6))
_OPP_LINEUP = tuple(f"opp_player_{slot}" for slot in range(1, 6))
_USAGE_FTA = 0.44
_PRIOR_WINDOW = 10
_PRIOR_MIN_GAMES = 5


@dataclass(frozen=True)
class SideProbabilities:
    """Win, loss, and push chances for one line.

    ``p_decided`` is the over rate after removing pushes. That is the number
    ``over_prob`` returns, and it is the probability a no-vig two-way price
    is quoting when both sides void on a push.
    """

    p_over: float
    p_under: float
    p_push: float
    p_decided: float
    n_eff: float


@dataclass(frozen=True)
class QuoteProbabilities:
    """Raw (vigged) and proportional no-vig prices for one two-way line."""

    raw_over: float
    raw_under: float | None
    fair_over: float | None
    fair_under: float | None
    vig: float | None


@dataclass(frozen=True)
class ContextProjection:
    """Recency-weighted mean after minutes, pace, defense, and usage."""

    mean: float
    per_minute: float
    expected_minutes: float
    pace_factor: float
    defense_factor: float
    usage_factor: float
    games: int


def stat_key(stat: str) -> str:
    """Box-score key for a notebook column or a prop market code."""
    key = str(stat).strip().lower()
    if key not in _STAT_PARTS:
        known = ", ".join(_STAT_PARTS)
        raise ValueError(f"stat {stat!r} is not one of {known}")
    return key


def line_kind(line: float) -> str:
    """Return ``integer`` or ``half``. Quarter-lines are not priced here."""
    value = float(line)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"line {line} is not a half or integer")
    doubled = value * 2.0
    if abs(doubled - round(doubled)) > 1e-6:
        raise ValueError(f"line {line} is not a half or integer")
    if abs(value - round(value)) <= 1e-6:
        return "integer"
    return "half"


def recency_weights(n: int, half_life: float | None) -> np.ndarray:
    """Weights from oldest to newest. ``None`` and ``0`` weight every game equally."""
    count = int(n)
    if count < 0:
        raise ValueError("n must be non-negative")
    if not half_life:
        return np.ones(count, dtype=float)
    if half_life <= 0:
        raise ValueError("half_life must be positive")
    age = np.arange(count, dtype=float)[::-1]
    return np.power(0.5, age / float(half_life))


def empirical_sides(
    vals,
    line: float,
    half_life: float | None = None,
) -> SideProbabilities:
    """Weighted over, under, and push frequencies. Oldest observation first."""
    values = _finite_values(vals)
    if values.size == 0:
        raise ValueError("no games")
    kind = line_kind(line)
    weights = recency_weights(values.size, half_life)
    over = values > line
    under = values < line
    push = values == line
    if kind == "half":
        push = np.zeros(values.size, dtype=bool)
        under = ~over
    total = float(weights.sum())
    p_over = float((weights * over).sum() / total)
    p_under = float((weights * under).sum() / total)
    p_push = float((weights * push).sum() / total)
    decided = float((weights * ~push).sum())
    if decided <= 0:
        raise ValueError("no decisive games")
    n_eff = float(total**2 / np.square(weights).sum())
    return SideProbabilities(
        p_over=p_over,
        p_under=p_under,
        p_push=p_push,
        p_decided=float((weights * over).sum() / decided),
        n_eff=n_eff,
    )


def over_prob(vals, line, half_life=None):
    """Decided over rate and Kish effective sample size.

    Pushes are left out of the rate. On a half-line that changes nothing,
    because an integer stat cannot land on x.5.
    """
    sides = empirical_sides(vals, line, half_life=half_life)
    return sides.p_decided, sides.n_eff


def nb_over_prob(vals, line):
    """P(stat > line) from a Poisson or negative-binomial moment match.

    The sample mean and variance pick the distribution. Variance at or below
    the mean uses Poisson. The survival point is ``floor(line)``, so 15.5 and
    the integer 15 both ask for the probability of 16 or more when the mean
    is unadjusted. An integer push is still inside this probability: it is
    not removed. Use ``nb_sides`` when the push has to be split out.
    """
    return nb_sides(vals, line).p_over


def nb_sides(vals, line: float, mean: float | None = None) -> SideProbabilities:
    """Negative-binomial or Poisson win, loss, and push chances.

    Passing ``mean`` keeps the sample's variance-to-mean ratio and moves the
    mean. That is how a minutes or matchup adjustment changes the probability
    without refitting a different distribution.
    """
    kind, used, size, probability = _count_parameters(vals, mean)
    threshold = int(np.floor(line))
    if kind == "poisson":
        distribution = stats.poisson(used)
    else:
        distribution = stats.nbinom(size, probability)
    p_over = float(distribution.sf(threshold))
    if line_kind(line) == "half":
        p_under = float(distribution.cdf(threshold))
        p_push = 0.0
    else:
        landed = int(round(float(line)))
        p_push = float(distribution.pmf(landed))
        p_under = float(distribution.cdf(landed - 1))
    decided = p_over + p_under
    if decided <= 0:
        raise ValueError("no decisive probability")
    return SideProbabilities(
        p_over=p_over,
        p_under=p_under,
        p_push=p_push,
        p_decided=p_over / decided,
        n_eff=float(np.asarray(vals).size),
    )


def quote_probabilities(over_american: float, under_american: float | None):
    """Raw over price, and the no-vig pair when the under is posted."""
    if _missing(over_american):
        raise ValueError("over odds are missing")
    raw_over = float(american_to_implied_probability(float(over_american)))
    if _missing(under_american):
        return QuoteProbabilities(raw_over, None, None, None, None)
    raw_under = float(american_to_implied_probability(float(under_american)))
    fair_over, fair_under = remove_vig(float(over_american), float(under_american))
    return QuoteProbabilities(
        raw_over=raw_over,
        raw_under=raw_under,
        fair_over=float(fair_over),
        fair_under=float(fair_under),
        vig=raw_over + raw_under - 1.0,
    )


def side_ev(p_over: float, p_under: float, american_odds: float) -> float:
    """Expected profit per $1 staked. A push is the leftover probability."""
    win = float(p_over)
    loss = float(p_under)
    if win < 0 or loss < 0 or win + loss > 1 + 1e-9:
        raise ValueError("probabilities must be non-negative and sum to at most 1")
    return float(expected_value(win, loss, float(american_odds)))


def filtered_over_prob(all_vals, filt_vals, line, prior_strength=50):
    """Slice hit rate shrunk toward the player's own over rate.

    The returned interval is an 80% beta interval. Pushes count as not-overs,
    matching a raw ``stat > line`` hit rate rather than the decided rate.
    """
    overall = _finite_values(all_vals)
    if overall.size == 0:
        raise ValueError("no games")
    strength = float(prior_strength)
    if strength <= 0:
        raise ValueError("prior strength must be positive")
    chosen = np.asarray(filt_vals, dtype=float)
    base = float((overall > line).mean())
    hits = float((chosen > line).sum()) if chosen.size else 0.0
    trials = int(chosen.size)
    posterior = stats.beta(
        base * strength + hits,
        (1.0 - base) * strength + (trials - hits),
    )
    low, high = posterior.interval(0.8)
    return float(posterior.mean()), (float(low), float(high))


def context_projection(
    stat,
    minutes,
    pace=None,
    defense=None,
    usage=None,
    *,
    half_life: float | None = None,
    expected_minutes: float | None = None,
    expected_pace: float | None = None,
    expected_defense: float | None = None,
    expected_usage: float | None = None,
    defense_weight: float = 1.0,
) -> ContextProjection:
    """Project a counting stat from per-minute production and tonight's environment.

    With no expected pace, defense, usage, or minutes, the result is the
    recency-weighted mean of ``stat``. A missing historical baseline leaves
    that factor at 1 so an early-season opponent does not wipe out the row.
    """
    production = _finite_values(stat)
    played = np.asarray(minutes, dtype=float)
    if production.size == 0:
        raise ValueError("no games")
    if played.shape != production.shape:
        raise ValueError("stat and minutes differ in length")
    if np.any(played <= 0) or not np.isfinite(played).all():
        raise ValueError("minutes must be positive and finite")
    weight = float(defense_weight)
    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("defense weight must be between 0 and 1")
    weights = recency_weights(production.size, half_life)
    per_minute = float(np.sum(weights * production) / np.sum(weights * played))
    minutes_tonight = _expected_minutes(played, weights, expected_minutes)
    pace_history = _aligned(pace, production.size, "pace")
    defense_history = _aligned(defense, production.size, "defense")
    usage_history = _aligned(usage, production.size, "usage")
    pace_factor = _environment_factor(pace_history, weights, expected_pace, 1.0)
    defense_factor = _environment_factor(
        defense_history, weights, expected_defense, weight
    )
    usage_factor = _environment_factor(usage_history, weights, expected_usage, 1.0)
    return ContextProjection(
        mean=per_minute * minutes_tonight * pace_factor * defense_factor * usage_factor,
        per_minute=per_minute,
        expected_minutes=minutes_tonight,
        pace_factor=pace_factor,
        defense_factor=defense_factor,
        usage_factor=usage_factor,
        games=int(production.size),
    )


def player_stat_games(box: pd.DataFrame, player_name: str, stat: str) -> pd.DataFrame:
    """Played games, oldest first, with pace and defense entering each game.

    Pace is the average of the player's team and the opponent, using the prior
    10 games and at least 5. The current game is not in that average. Defensive
    rating is the opponent's, on the same prior window. Higher is a weaker
    defense.
    """
    key = stat_key(stat)
    parts = _STAT_PARTS[key]
    required = [
        "player_name",
        "min",
        "game_id",
        "game_date",
        "season_year",
        "team_abbreviation",
        "matchup",
        "usg_pct",
        "team_pace",
        "team_def_rating",
        *parts,
    ]
    missing = [column for column in required if column not in box.columns]
    if missing:
        raise ValueError(f"box is missing {missing}")
    played = box.loc[
        box["player_name"].eq(player_name) & box["min"].gt(0),
        required,
    ].copy()
    if played.empty:
        raise ValueError(f"{player_name} has no played games")
    played["stat"] = 0.0
    for part in parts:
        played["stat"] = played["stat"] + played[part].astype(float)
    played["minutes"] = played["min"].astype(float)
    played["box_usage"] = played["usg_pct"].astype(float)
    played["opponent"] = played["matchup"].map(_opponent_abbreviation)
    played["game_date"] = pd.to_datetime(played["game_date"])
    played = played.drop_duplicates("game_id").sort_values(["game_date", "game_id"])
    form = _team_form(box)
    own = form.rename(
        columns={"pace_prior": "own_pace_prior", "def_prior": "own_def_prior"}
    )
    opponent = form.rename(
        columns={
            "team_abbreviation": "opponent",
            "pace_prior": "opp_pace_prior",
            "def_prior": "opp_def_prior",
        }
    )
    played = played.merge(
        own,
        on=["season_year", "team_abbreviation", "game_id"],
        how="left",
    )
    played = played.merge(
        opponent,
        on=["season_year", "opponent", "game_id"],
        how="left",
    )
    played["pace_prior"] = (played["own_pace_prior"] + played["opp_pace_prior"]) / 2
    columns = [
        "game_id",
        "game_date",
        "season_year",
        "team_abbreviation",
        "opponent",
        "minutes",
        "stat",
        "box_usage",
        "own_pace_prior",
        "opp_pace_prior",
        "opp_def_prior",
        "pace_prior",
    ]
    if "player_id" in box.columns:
        ids = box.loc[
            box["player_name"].eq(player_name),
            ["game_id", "player_id"],
        ].drop_duplicates("game_id")
        played = played.merge(ids, on="game_id", how="left")
        columns.append("player_id")
    return played.loc[:, columns].reset_index(drop=True)


def entering_team_form(
    box: pd.DataFrame,
    team: str,
    season: str,
    window: int = _PRIOR_WINDOW,
    min_periods: int = _PRIOR_MIN_GAMES,
) -> tuple[float, float]:
    """Mean pace and defensive rating over the team's last completed games.

    Tonight is not in the box, so this window already excludes it. The last
    completed game stays in, unlike ``player_stat_games`` priors.
    """
    games = (
        box.loc[
            box["team_abbreviation"].eq(team) & box["season_year"].eq(season),
            ["game_id", "game_date", "team_pace", "team_def_rating"],
        ]
        .drop_duplicates("game_id")
        .sort_values("game_date")
    )
    if len(games) < min_periods:
        raise ValueError(
            f"{team} has {len(games)} games in {season}; need {min_periods}"
        )
    tail = games.tail(int(window))
    return float(tail["team_pace"].mean()), float(tail["team_def_rating"].mean())


def usage_share(
    events: pd.DataFrame,
    player_name: str,
    player_id: int,
    team: str,
) -> float:
    """On-court usage: (FGA + 0.44 FTA + TOV) divided by the team's.

    Opponent events can still carry this team's lineup in the ``opp_player``
    slots. They do not add to the team's field goals, free throws, or turnovers.
    """
    on_court = _on_court(events, player_name, team)
    chosen = events.loc[on_court]
    if chosen.empty:
        raise ValueError(f"no on-court events for {player_name}")
    own_team = chosen["teamTricode"].eq(team)
    person = pd.to_numeric(chosen["personId"], errors="coerce")
    is_player = person.eq(int(player_id))
    action = chosen["actionType"].astype(str)
    fga = own_team & action.isin(["Made Shot", "Missed Shot"])
    free_throw = own_team & action.eq("Free Throw")
    turnover = own_team & action.eq("Turnover")
    player_usage = (
        float((fga & is_player).sum())
        + _USAGE_FTA * float((free_throw & is_player).sum())
        + float((turnover & is_player).sum())
    )
    team_usage = (
        float(fga.sum()) + _USAGE_FTA * float(free_throw.sum()) + float(turnover.sum())
    )
    if team_usage <= 0:
        raise ValueError(f"no on-court usage events for {player_name}")
    return player_usage / team_usage


def usage_by_game(
    events: pd.DataFrame,
    player_name: str,
    player_id: int,
    team_by_game: Mapping[str, str],
) -> pd.DataFrame:
    """One usage share per game that has on-court events. Others are omitted."""
    if "gameId" not in events.columns:
        raise ValueError("play-by-play needs gameId")
    wanted = {str(game_id) for game_id in team_by_game}
    feed = events.loc[events["gameId"].astype(str).isin(wanted)]
    rows: list[dict[str, object]] = []
    for game_id, game in feed.groupby("gameId", sort=False):
        team = team_by_game.get(str(game_id))
        if team is None:
            continue
        try:
            share = usage_share(game, player_name, int(player_id), team)
        except ValueError:
            continue
        rows.append({"game_id": str(game_id), "pbp_usage": share})
    return pd.DataFrame(rows, columns=["game_id", "pbp_usage"])


def opponent_from_lineup(card: dict, player_name: str, team: str) -> str | None:
    """Opponent abbreviation from a Rotowire card, or None when he is absent.

    Matching drops accents so a lineup spelling and a box-score spelling agree.
    """
    target = _ascii(player_name)
    club = str(team).strip().upper()
    for game in card.get("games") or []:
        for side, other in (("home", "away"), ("away", "home")):
            group = game.get(side) or {}
            if str(group.get("team", "")).strip().upper() != club:
                continue
            names = []
            for bucket in ("lineup", "may_not_play"):
                for player in group.get(bucket) or []:
                    names.append(player.get("name", ""))
            if any(_ascii(name) == target for name in names):
                opponent = (game.get(other) or {}).get("team")
                if opponent is None:
                    return None
                return str(opponent).strip().upper()
    return None


def market_model_row(
    *,
    player: str,
    book: str,
    stat: str,
    line: float,
    over_american: float,
    under_american: float | None,
    values,
    minutes=None,
    pace=None,
    defense=None,
    usage=None,
    half_life: float | None = 15,
    recent: int = 60,
    expected_minutes: float | None = None,
    expected_pace: float | None = None,
    expected_defense: float | None = None,
    expected_usage: float | None = None,
) -> dict[str, object]:
    """One player, one book, one line, compared with the historical models."""
    key = stat_key(stat)
    history = _finite_values(values)
    if history.size < 2:
        raise ValueError(f"{player} needs at least two played games")
    if recent < 2:
        raise ValueError("recent window must cover at least two games")
    window = history[-int(recent) :]
    quote = quote_probabilities(over_american, under_american)
    recent_sides = empirical_sides(window, line)
    career_sides = empirical_sides(history, line)
    weighted = empirical_sides(history, line, half_life=half_life)
    counted = nb_sides(window, line)
    projection = _projection_or_empty(
        history,
        minutes,
        pace,
        defense,
        usage,
        half_life=half_life,
        expected_minutes=expected_minutes,
        expected_pace=expected_pace,
        expected_defense=expected_defense,
        expected_usage=expected_usage,
        defense_weight=DEFENSE_WEIGHT[key],
    )
    context_sides = None
    if projection is not None:
        context_sides = nb_sides(history, line, mean=projection.mean)
    fair = quote.fair_over
    return {
        "player": player,
        "book": book,
        "stat": key,
        "line": float(line),
        "line_kind": line_kind(line),
        "over_american": None if _missing(over_american) else int(over_american),
        "under_american": None if _missing(under_american) else int(under_american),
        "symmetric_price": _same_price(over_american, under_american),
        "raw_implied": quote.raw_over,
        "fair_implied": fair,
        "vig": quote.vig,
        "empirical_recent": recent_sides.p_decided,
        "empirical_all": career_sides.p_decided,
        "half_life_decided": weighted.p_decided,
        "nb_over": counted.p_over,
        "nb_under": counted.p_under,
        "nb_push": counted.p_push,
        "nb_decided": counted.p_decided,
        "context_mean": None if projection is None else projection.mean,
        "context_over": None if context_sides is None else context_sides.p_over,
        "context_under": None if context_sides is None else context_sides.p_under,
        "context_decided": None if context_sides is None else context_sides.p_decided,
        "edge_empirical": _gap(recent_sides.p_decided, fair),
        "edge_half_life": _gap(weighted.p_decided, fair),
        "edge_nb": _gap(counted.p_decided, fair),
        "edge_context": None
        if context_sides is None
        else _gap(context_sides.p_decided, fair),
        "ev_empirical": side_ev(
            recent_sides.p_over, recent_sides.p_under, over_american
        ),
        "ev_half_life": side_ev(weighted.p_over, weighted.p_under, over_american),
        "ev_nb": side_ev(counted.p_over, counted.p_under, over_american),
        "ev_context": None
        if context_sides is None
        else side_ev(context_sides.p_over, context_sides.p_under, over_american),
        "empirical_over": recent_sides.p_over,
        "empirical_under": recent_sides.p_under,
        "empirical_push": recent_sides.p_push,
        "n_recent": int(window.size),
        "n_all": int(history.size),
        "n_eff_recent": recent_sides.n_eff,
        "n_eff_half_life": weighted.n_eff,
        "pace_factor": None if projection is None else projection.pace_factor,
        "defense_factor": None if projection is None else projection.defense_factor,
        "usage_factor": None if projection is None else projection.usage_factor,
        "expected_minutes": None if projection is None else projection.expected_minutes,
    }


def _projection_or_empty(
    history,
    minutes,
    pace,
    defense,
    usage,
    **kwargs,
) -> ContextProjection | None:
    if minutes is None:
        return None
    return context_projection(
        history,
        minutes,
        pace,
        defense,
        usage,
        **kwargs,
    )


def _count_parameters(vals, mean: float | None):
    sample = _finite_values(vals)
    if sample.size < 2:
        raise ValueError("negative binomial needs at least two games")
    sample_mean = float(np.mean(sample))
    sample_var = float(np.var(sample, ddof=1))
    if not math.isfinite(sample_var):
        raise ValueError("variance is not finite")
    used = sample_mean if mean is None else float(mean)
    if not math.isfinite(used) or used < 0:
        raise ValueError("mean must be finite and non-negative")
    if sample_mean <= 0 or sample_var <= sample_mean or used == 0:
        return "poisson", used, None, None
    variance = sample_var / sample_mean * used
    if variance <= used:
        return "poisson", used, None, None
    probability = used / variance
    size = used * probability / (1.0 - probability)
    return "nbinom", used, size, probability


def _finite_values(vals) -> np.ndarray:
    values = np.asarray(vals, dtype=float)
    if values.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if values.size and not np.isfinite(values).all():
        raise ValueError("values must be finite")
    return values


def _aligned(values, n: int, name: str) -> np.ndarray:
    if values is None:
        return np.full(n, np.nan)
    array = np.asarray(values, dtype=float)
    if array.shape != (n,):
        raise ValueError(f"{name} must have one value per game")
    return array


def _weighted_average(values: np.ndarray, weights: np.ndarray) -> float:
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(mask):
        raise ValueError("no finite observations")
    return float(np.average(values[mask], weights=weights[mask]))


def _expected_minutes(minutes, weights, expected: float | None) -> float:
    if expected is None or (isinstance(expected, float) and math.isnan(expected)):
        return _weighted_average(minutes, weights)
    tonight = float(expected)
    if not math.isfinite(tonight) or tonight <= 0:
        raise ValueError("expected minutes must be positive")
    return tonight


def _environment_factor(history, weights, expected, sensitivity: float) -> float:
    if expected is None or not math.isfinite(float(expected)):
        return 1.0
    try:
        baseline = _weighted_average(history, weights)
    except ValueError:
        return 1.0
    if baseline == 0:
        raise ValueError("baseline environment is zero")
    return 1.0 + sensitivity * (float(expected) / baseline - 1.0)


def _team_form(box: pd.DataFrame) -> pd.DataFrame:
    games = (
        box.groupby(
            ["season_year", "team_abbreviation", "game_id"],
            as_index=False,
        )
        .agg(
            game_date=("game_date", "first"),
            team_pace=("team_pace", "first"),
            team_def=("team_def_rating", "first"),
        )
        .sort_values(["season_year", "team_abbreviation", "game_date", "game_id"])
    )
    games["game_date"] = pd.to_datetime(games["game_date"])
    grouped = games.groupby(["season_year", "team_abbreviation"], group_keys=False)
    games["pace_prior"] = grouped["team_pace"].transform(_prior_mean)
    games["def_prior"] = grouped["team_def"].transform(_prior_mean)
    return games.loc[
        :,
        [
            "season_year",
            "team_abbreviation",
            "game_id",
            "pace_prior",
            "def_prior",
        ],
    ]


def _prior_mean(series: pd.Series) -> pd.Series:
    # Shift first so the game being projected is not inside its own baseline.
    return series.shift(1).rolling(_PRIOR_WINDOW, min_periods=_PRIOR_MIN_GAMES).mean()


def _opponent_abbreviation(matchup: object) -> str:
    text = str(matchup).strip()
    if len(text) < 3:
        raise ValueError(f"matchup {matchup!r} has no opponent")
    return text[-3:]


def _on_court(events: pd.DataFrame, player_name: str, team: str) -> pd.Series:
    own = events["teamTricode"].eq(team)
    other = (
        events["teamTricode"].notna()
        & events["teamTricode"].astype(str).str.len().gt(0)
        & ~own
    )
    on = pd.Series(False, index=events.index)
    for slot in _LINEUP:
        on = on | (own & events[slot].eq(player_name))
    for slot in _OPP_LINEUP:
        on = on | (other & events[slot].eq(player_name))
    return on


def _ascii(value: object) -> str:
    return (
        unicodedata.normalize("NFKD", str(value))
        .encode("ascii", "ignore")
        .decode()
        .casefold()
        .strip()
    )


def _missing(value: object) -> bool:
    if value is None:
        return True
    missing = pd.isna(value)
    if isinstance(missing, bool):
        return missing
    return False


def _same_price(over_american: float, under_american: float | None) -> bool:
    if _missing(over_american) or _missing(under_american):
        return False
    return int(over_american) == int(under_american)


def _gap(probability: float, fair: float | None) -> float | None:
    if fair is None:
        return None
    return float(probability) - float(fair)
