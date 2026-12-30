import math
import warnings
from typing import NamedTuple

import numpy as np
import pandas as pd
from game_simulation_engine.data.loaders import load_playerlogs
from game_simulation_engine.data.loaders_helpers import built_season_file

ZONES = {
    "Restricted Area": "rim",
    "Paint(Non-RA)": "paint",
    "mid-range center": "mid",
    "mid-range left": "mid",
    "mid-range right": "mid",
    "left wing mid-range": "mid",
    "right wing mid-range": "mid",
    "left corner 3": "corner3",
    "right corner 3": "corner3",
    "left wing 3": "above_break3",
    "right wing 3": "above_break3",
    "center 3": "above_break3",
}
ZONE_SHOTS = ["rim", "paint", "mid", "corner3", "above_break3"]
BOX_SHOTS = ["fg2", "fg3"]
POINTS = {"fg2": 2, "fg3": 3, "rim": 2, "paint": 2, "mid": 2, "corner3": 3, "above_break3": 3}
FTA_PER_TRIP = 1 / 0.44  # box-score mode: 2 FTs per trip; the extra 0.27 stands in for and-ones and 3-shot fouls
# Shots allowed of league average blended into each defense's make rate by zone.
# Rim and paint: fit_defense_priors on 2020-21 through 2024-25 events, one team_id
# per team-season. Scored on 2025-26 (first half of each team's games predicting
# the second), they beat the league rate by 22.5 and 4.4 log-likelihood. Rim
# defense is the steadiest zone (split-half r 0.57) and its spread is about
# 1.8 points of make rate, or 1 point a game per SD. Fitted priors for mid
# (2100), corner3 (2600) and above_break3 (3200) did slightly worse than the
# league rate out of sample, so those zones take no adjustment.
DEFENSE_PRIORS = {
    "rim": 650,
    "paint": 950,
    "mid": np.inf,
    "corner3": np.inf,
    "above_break3": np.inf,
}
# Opponent plays of league average blended into each defense's forced-turnover
# and shooting-foul rates. Fit on 2020-21 through 2024-25; both beat the league
# rate on 2025-26 (first half of each team's games predicting the second).
EVENT_DEFENSE_PRIORS = {
    "tov": 1200.0,
    "ft_trip": 1820.0,
}
PRIORS = {
    "play_mix": 50,
    "fg2_pct": 50,
    "fg3_pct": 100,
    "rim_pct": 50,
    "paint_pct": 50,
    "mid_pct": 50,
    "corner3_pct": 100,
    "above_break3_pct": 100,
    "ft_pct": 50,
    "trip3_rate": 20,
    "and1_rate": 50,
    **{f"{zone}_def": prior for zone, prior in DEFENSE_PRIORS.items()},
    "tov_def": EVENT_DEFENSE_PRIORS["tov"],
    "ft_trip_def": EVENT_DEFENSE_PRIORS["ft_trip"],
}
# Logit-scale SD of one field-goal shock shared by a team in a simulated game.
# 0.08 is about two percentage points on a 45% shooter, since the logit slope
# there is p(1-p) ≈ 0.25. Zero turns it off: replayed 2026-27 games were already
# more spread out than real ones, and the shock widened them further.
TEAM_SHOOTING_SHOCK_SD = 0.0

_BOX_COLUMNS = ["game_id", "game_date", "player_id", "min", "fgm", "fga", "fg3_m", "fg3_a", "ftm", "fta", "tov"]
_TEAM_COLUMNS = ["team_id", "home_team_id", "away_team_id"]
_EVENT_COLUMNS = [
    "gameId",
    "player_id",
    "actionType",
    "subType",
    "shotArea",
    "period",
    "clock",
    *_TEAM_COLUMNS,
]
_SPECIAL_FT = "Technical|Flagrant|Clear Path"
_DEFENSE_COLUMNS = [c for z in ZONE_SHOTS for c in (z, f"{z}_m")]
_EVENT_DEFENSE_COLUMNS = ["tov", "ft_trip", "plays"]
_COUNT_COLUMNS = ["tov", "ft_trip", "trip3", "and1", "fgm", *[c for z in ZONE_SHOTS for c in (z, f"{z}_m")]]


def built_events_path(season):
    """data/PlayByPlay/built/s27/events.parquet for season '2026-27'."""
    return built_season_file(season, "events.parquet")


def load_built_events(season):
    """Cleaned play-by-play for one season, or None when that build does not exist."""
    path = built_events_path(season)
    if not path.is_file():
        return None
    frame = pd.read_parquet(path, columns=_EVENT_COLUMNS)
    missing = [column for column in _EVENT_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} is missing {', '.join(missing)}")
    return frame


def _actor_column(pbp):
    """events.parquet stores the actor in player_id. Older feeds only have personId."""
    if "player_id" in pbp.columns:
        return "player_id"
    if "personId" in pbp.columns:
        return "personId"
    raise ValueError("play-by-play needs player_id or personId")


def pbp_scoring_counts(pbp):
    """Per (game_id, player_id): turnovers, FT trips, 3-shot trips, and-ones, and attempts/makes by zone."""
    missing = [column for column in ("gameId", "actionType", "subType", "shotArea") if column not in pbp.columns]
    if missing:
        raise ValueError("play-by-play is missing " + ", ".join(missing))
    actor = _actor_column(pbp)
    played = pd.to_numeric(pbp[actor], errors="coerce")
    rows = pbp.loc[played.gt(0)].copy()
    if rows.empty:
        return pd.DataFrame(columns=["game_id", "player_id", *_COUNT_COLUMNS])
    rows["_player_id"] = played.loc[rows.index].astype(int)

    sub = rows["subType"].fillna("")
    ft = (rows["actionType"] == "Free Throw") & ~sub.str.contains(_SPECIAL_FT, case=False)
    zone = rows["shotArea"].map(ZONES)
    shot = rows["actionType"].isin(["Made Shot", "Missed Shot"])
    unknown = shot & zone.isna()
    if unknown.any():
        warnings.warn(f"{unknown.sum()} shots with unmapped shotArea dropped, e.g. {list(rows.loc[unknown, 'shotArea'].unique()[:5])}")
    made = shot & zone.notna() & (rows["actionType"] == "Made Shot")
    and1 = ft & sub.str.contains("1 of 1")
    if and1.any():
        and1 = and1 & _and_one_mask(rows)

    flags = pd.DataFrame({
        "tov": rows["actionType"] == "Turnover",
        "ft_trip": ft & sub.str.contains(r"1 of [23]"),
        "trip3": ft & sub.str.contains("1 of 3"),
        "and1": and1,
        "fgm": made,
    })
    for z in ZONE_SHOTS:
        flags[z] = shot & (zone == z)
        flags[f"{z}_m"] = made & (zone == z)
    counts = flags.astype(int).groupby([rows["gameId"].astype(str), rows["_player_id"]]).sum()
    return counts.rename_axis(["game_id", "player_id"]).reset_index()


def pbp_defense_counts(pbp):
    """Per (game_id, team_id): attempts and makes the team allowed by zone.

    team_id is the defense. A feed without team_id, home_team_id and
    away_team_id comes back empty, and scoring then skips the defense.
    """
    if any(column not in pbp.columns for column in _TEAM_COLUMNS):
        return pd.DataFrame(columns=["game_id", "team_id", *_DEFENSE_COLUMNS])
    zone = pbp["shotArea"].map(ZONES)
    shot = pbp["actionType"].isin(["Made Shot", "Missed Shot"]) & zone.notna()
    rows = pbp.loc[shot]
    zone = zone[shot]
    made = rows["actionType"] == "Made Shot"
    defense = np.where(
        rows["team_id"] == rows["home_team_id"], rows["away_team_id"], rows["home_team_id"]
    )
    flags = pd.DataFrame(index=rows.index)
    for z in ZONE_SHOTS:
        flags[z] = zone == z
        flags[f"{z}_m"] = made & (zone == z)
    keys = [rows["gameId"].astype(str), pd.Series(defense, index=rows.index).astype(int)]
    counts = flags.astype(int).groupby(keys).sum()
    return counts.rename_axis(["game_id", "team_id"]).reset_index()


def pbp_defense_event_counts(pbp):
    """Per (game_id, team_id): opponent turnovers, shooting-foul trips and plays.

    team_id is the defense. A play is a shot, a turnover, or the first free
    throw of a 2- or 3-shot trip. Feeds without team ids come back empty.
    """
    if any(column not in pbp.columns for column in _TEAM_COLUMNS):
        return pd.DataFrame(columns=["game_id", "team_id", *_EVENT_DEFENSE_COLUMNS])
    sub = pbp["subType"].fillna("")
    action = pbp["actionType"]
    shot = action.isin(["Made Shot", "Missed Shot"])
    tov = action.eq("Turnover")
    ft = (action == "Free Throw") & ~sub.str.contains(_SPECIAL_FT, case=False)
    trip = ft & sub.str.contains(r"1 of [23]")
    rows = pbp.loc[shot | tov | trip]
    if rows.empty:
        return pd.DataFrame(columns=["game_id", "team_id", *_EVENT_DEFENSE_COLUMNS])
    defense = np.where(
        rows["team_id"] == rows["home_team_id"], rows["away_team_id"], rows["home_team_id"]
    )
    flags = pd.DataFrame(
        {
            "tov": tov.loc[rows.index].astype(int),
            "ft_trip": trip.loc[rows.index].astype(int),
            "plays": 1,
        },
        index=rows.index,
    )
    keys = [rows["gameId"].astype(str), pd.Series(defense, index=rows.index).astype(int)]
    counts = flags.groupby(keys).sum()
    return counts.rename_axis(["game_id", "team_id"]).reset_index()


def fit_defense_event_priors(counts):
    """Prior plays for shrinking a defense's forced turnover and foul rates.

    Same method of moments as fit_defense_priors: leftover spread after
    binomial noise is the true team spread, and the prior is p(1-p) over that
    variance. A rate with no spread beyond noise gets infinity.
    """
    totals = counts.groupby("team_id")[_EVENT_DEFENSE_COLUMNS].sum()
    priors = {}
    attempts = totals["plays"]
    for name in ("tov", "ft_trip"):
        used = attempts[attempts > 0]
        if used.empty:
            priors[name] = np.inf
            continue
        made = totals.loc[used.index, name]
        league = made.sum() / used.sum()
        noise = (league * (1 - league) / used).mean()
        spread = (made / used).var() - noise
        priors[name] = league * (1 - league) / spread if spread > 0 else np.inf
    return pd.Series(priors)


def fit_defense_priors(counts):
    """Prior shots per zone for shrinking defenses, from pbp_defense_counts rows.

    Method of moments: the spread of team make rates allowed, less the
    binomial noise their attempts carry, is the true spread. The prior is
    p(1-p) over that variance, so a defense needs that many shots allowed to
    be trusted halfway. A zone with no spread beyond noise gets infinity.
    For several seasons, give each team-season its own team_id.
    """
    totals = counts.groupby("team_id")[_DEFENSE_COLUMNS].sum()
    priors = {}
    for z in ZONE_SHOTS:
        attempts = totals[z]
        attempts = attempts[attempts > 0]
        if attempts.empty:
            priors[z] = np.inf
            continue
        made = totals.loc[attempts.index, f"{z}_m"]
        league = made.sum() / attempts.sum()
        noise = (league * (1 - league) / attempts).mean()
        spread = (made / attempts).var() - noise
        priors[z] = league * (1 - league) / spread if spread > 0 else np.inf
    return pd.Series(priors)


def _and_one_mask(rows):
    """True on a 1-of-1 row when that player made a shot at the same clock."""
    if "period" not in rows.columns or "clock" not in rows.columns:
        warnings.warn(
            "play-by-play has no period/clock; 1 of 1 free throws are not counted as and-ones"
        )
        return pd.Series(False, index=rows.index)
    makes = rows["actionType"].eq("Made Shot")
    make_keys = set(
        zip(
            rows.loc[makes, "gameId"].astype(str),
            rows.loc[makes, "_player_id"],
            rows.loc[makes, "period"],
            rows.loc[makes, "clock"],
        )
    )
    keys = zip(
        rows["gameId"].astype(str),
        rows["_player_id"],
        rows["period"],
        rows["clock"],
    )
    return pd.Series([key in make_keys for key in keys], index=rows.index)


def previous_season(season):
    """'2025-26' for season '2026-27'."""
    start = int(season[:4]) - 1
    return f"{start}-{str(start + 1)[-2:]}"


def _rates(counts, mix, ratios):
    """Play mix shares plus made/attempt ratios from count totals, one row per group."""
    rates = counts[mix].div(counts[mix].sum(axis=1), axis=0)
    for name, (made, att) in ratios.items():
        rates[name] = counts[made] / counts[att]
    return rates


def _shock_sd(value):
    try:
        shock = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("team_shock_sd must be a non-negative finite number") from exc
    if not np.isfinite(shock) or shock < 0:
        raise ValueError("team_shock_sd must be a non-negative finite number")
    return shock


def _logit(p):
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p) - np.log1p(-p)


def _expit(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _shifted_make(p, shift):
    """One make rate moved on the logit scale. _expit(_logit(p) + shift) on floats."""
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    x = math.log(p) - math.log1p(-p) + shift
    return 1.0 / (1.0 + math.exp(-min(max(x, -60.0), 60.0)))


def _dirichlet_rows(rng, alpha):
    """One Dirichlet draw per row. Zero concentrations stay zero."""
    active = alpha > 0
    safe = np.where(active, alpha, 1.0)
    drawn = rng.gamma(safe, 1.0)
    drawn = np.where(active, drawn, 0.0)
    total = drawn.sum(axis=1, keepdims=True)
    if np.any(total <= 0):
        raise ValueError("play mix sample size is zero; cannot draw a Dirichlet mix")
    return drawn / total


def _beta_rows(rng, mean, n):
    """Beta(mean * n, (1 - mean) * n). Non-finite or 0/1 means stay put."""
    mean = np.asarray(mean, dtype=float)
    n = np.asarray(n, dtype=float)
    valid = np.isfinite(mean) & np.isfinite(n) & (n > 0) & (mean > 0) & (mean < 1)
    if not valid.any():
        return mean.copy()
    a = np.where(valid, mean * n, 1.0)
    b = np.where(valid, (1.0 - mean) * n, 1.0)
    drawn = rng.beta(a, b)
    return np.where(valid, drawn, mean)


class _DrawPlan(NamedTuple):
    """The parts of a posterior that are the same in every game."""

    alpha: np.ndarray
    make_mean: np.ndarray
    valid: np.ndarray
    a: np.ndarray
    b: np.ndarray
    shots: tuple
    held: tuple


class RatePosterior(NamedTuple):
    """Shrunk rates and sample sizes for one team, computed once and drawn per game."""

    player_ids: tuple
    rates: pd.DataFrame
    mix_n: np.ndarray
    make_n: np.ndarray
    make_names: tuple
    plan: _DrawPlan | None = None


class Scoring:
    """What a player does with a play he uses (turnover, FT trip or a shot) and how often it scores."""

    def __init__(
        self,
        box,
        pbp=None,
        half_life=20,
        priors=None,
        team_shock_sd=TEAM_SHOOTING_SHOCK_SD,
        defense_events=False,
        prior_box=None,
        prior_pbp=None,
    ):
        """
        box: one row per player per game from load_playerlogs, with
             game_id, game_date, player_id, min, fgm, fga, fg3_m, fg3_a, ftm, fta, tov.
        pbp: optional play-by-play, such as data/PlayByPlay/built/s27/events.parquet. When given,
             shots are split by zone (rim, paint, mid, corner3, above_break3) and FT trips and
             and-ones are counted instead of estimated. The actor is player_id (personId on older feeds).
        half_life: games until a game's weight halves (longer than usage: shooting is noisier than role)
        priors: overrides for PRIORS, the plays/attempts of league average blended into each player's rates
        team_shock_sd: logit-scale SD of the field-goal shock shared inside one draw_rates call.
             Pass 0 to draw every player's make rates independently.
        defense_events: pull opponent turnover and shooting-foul shares toward
             this defense. False leaves the play mix on the offense alone.
             Live default is off: the Dec 4–22 replay did not improve.
        prior_box, prior_pbp: last season, used only when the current season
             has no games before the date being scored.
        """
        self.half_life = half_life
        self.priors = {**PRIORS, **(priors or {})}
        self.team_shock_sd = _shock_sd(team_shock_sd)
        self.defense_events = bool(defense_events)
        self.prior = None

        box = box[box["min"] > 0].copy()
        box["game_date"] = pd.to_datetime(box["game_date"])
        self.defense_box = None
        if pbp is None:
            self.shots = BOX_SHOTS
            self.constants = {"trip3_rate": FTA_PER_TRIP - 2, "and1_rate": 0.0}
            box["ft_trip"] = 0.44 * box["fta"]
            box["fg2"] = box["fga"] - box["fg3_a"]
            box["fg2_m"] = box["fgm"] - box["fg3_m"]
            box["fg3"] = box["fg3_a"]
        else:
            self.shots = ZONE_SHOTS
            self.constants = {}
            box = box[["game_id", "game_date", "player_id", "min", "ftm", "fta"]].copy()
            box["game_id"] = box["game_id"].astype(str)
            box["player_id"] = pd.to_numeric(box["player_id"]).astype(int)
            counts = pbp_scoring_counts(pbp)
            missing_games = sorted(set(box["game_id"]) - set(counts["game_id"]))
            if missing_games:
                warnings.warn(
                    f"{len(missing_games)} box games have no play-by-play, e.g. {missing_games[:5]}"
                )
            dates = box.drop_duplicates("game_id").set_index("game_id")["game_date"]
            box = box.merge(counts, on=["game_id", "player_id"])
            if box.empty:
                raise ValueError("no play-by-play gameId/player_id matches box game_id/player_id; check id formats")
            defense = pbp_defense_counts(pbp)
            events = pbp_defense_event_counts(pbp)
            if not events.empty:
                defense = defense.merge(events, on=["game_id", "team_id"], how="left")
                for column in _EVENT_DEFENSE_COLUMNS:
                    defense[column] = defense[column].fillna(0)
            defense["game_date"] = defense["game_id"].map(dates)
            defense = defense.dropna(subset=["game_date"])
            if not defense.empty:
                self.defense_box = defense.sort_values("game_date")

        self.mix = ["tov", "ft_trip", *self.shots]
        self.ratios = {f"{s}_pct": (f"{s}_m", s) for s in self.shots} | {"ft_pct": ("ftm", "fta")}
        if pbp is not None:
            self.ratios |= {"trip3_rate": ("trip3", "ft_trip"), "and1_rate": ("and1", "fgm")}
        self.counts = list(dict.fromkeys(self.mix + [c for pair in self.ratios.values() for c in pair]))
        self.box = box.sort_values("game_date")
        if prior_box is not None:
            self.prior = Scoring(
                prior_box,
                prior_pbp,
                half_life=self.half_life,
                priors=priors,
                team_shock_sd=self.team_shock_sd,
                defense_events=self.defense_events,
            )

    @classmethod
    def from_logs(cls, season=None, **kwargs):
        """Build from load_playerlogs.

        Pass season='2026-27' to keep one season. A season with
        data/PlayByPlay/built/sXX/events.parquet uses those shot zones.
        Pass pbp=None to stay on the box score, or pbp=frame to supply another feed.
        """
        logs = load_playerlogs()
        if season is not None:
            logs = logs[logs["season_year"].eq(season)]
            if logs.empty:
                raise ValueError(f"no player gamelogs for {season}")
            if "pbp" not in kwargs:
                events = load_built_events(season)
                if events is not None:
                    kwargs["pbp"] = events
            if "prior_box" not in kwargs:
                prior = previous_season(season)
                prior_logs = load_playerlogs()
                prior_logs = prior_logs[prior_logs["season_year"].eq(prior)]
                if not prior_logs.empty:
                    kwargs["prior_box"] = prior_logs.loc[:, _BOX_COLUMNS]
                    if "prior_pbp" not in kwargs and kwargs.get("pbp") is not None:
                        kwargs["prior_pbp"] = load_built_events(prior)
        return cls(logs.loc[:, _BOX_COLUMNS], **kwargs)

    def _season_started(self, before):
        return before is None or not self._current_games(before).empty

    def _current_games(self, before):
        return self.box if before is None else self.box[self.box["game_date"] < pd.Timestamp(before)]

    def _games(self, before):
        current = self._current_games(before)
        if current.empty and self.prior is not None:
            return self.prior.box
        return current

    def league_rates(self, before=None):
        totals = self._games(before)[self.counts].sum().to_frame().T
        return _rates(totals, self.mix, self.ratios).assign(**self.constants).iloc[0]

    def _rate_fit(self, before=None):
        """Shrunk rates, plus sample sizes for the per-game Beta and Dirichlet draws.

        The point estimate is unchanged: decay-weighted rates, shrunk with raw
        attempt totals. The draw's sample size is the prior plus decay-weighted
        attempts. Older games still pull the mean, but they must not make the
        Beta or Dirichlet look more certain than the recent sample is.
        """
        box = self._games(before)
        age = box.groupby("player_id").cumcount(ascending=False)  # 0 = player's most recent game
        w = 0.5 ** (age / self.half_life)
        weighted = box[self.counts].mul(w, axis=0).groupby(box["player_id"]).sum()

        rates = _rates(weighted, self.mix, self.ratios)
        raw = box.groupby("player_id")[self.counts].sum()
        league = self.league_rates(before)[rates.columns]

        plays = raw[self.mix].sum(axis=1)
        volume = pd.DataFrame({t: plays for t in self.mix} | {name: raw[att] for name, (_, att) in self.ratios.items()})
        prior = pd.Series({t: self.priors["play_mix"] for t in self.mix} | {name: self.priors[name] for name in self.ratios})
        rates = ((rates * volume + league * prior) / (volume + prior)).fillna(league)
        rates = rates.assign(**self.constants)

        mix_n = weighted[self.mix].sum(axis=1) + self.priors["play_mix"]
        make_n = pd.DataFrame(
            {
                name: weighted[att] + self.priors[name]
                for name, (_, att) in self.ratios.items()
                if name.endswith("_pct")
            }
        )
        return rates, mix_n, make_n

    def defense(self, team_id, before=None):
        """Logit shift each zone's make rate gets against this defense, as {zone_pct: shift}.

        Shots allowed are decay-weighted by the team's games, like player
        rates, then shrunk to the league rate with DEFENSE_PRIORS shots. Empty
        when there is no zone feed with teams or no game for this team yet.
        """
        if team_id is None:
            return {}
        if not self._season_started(before) and self.prior is not None:
            return self.prior.defense(team_id, before=None)
        if self.defense_box is None:
            return {}
        games = self.defense_box
        if before is not None:
            games = games[games["game_date"] < pd.Timestamp(before)]
        team = games[games["team_id"] == team_id]
        if team.empty:
            return {}
        age = np.arange(len(team))[::-1]
        weighted = team[_DEFENSE_COLUMNS].mul(0.5 ** (age / self.half_life), axis=0).sum()
        league = games[_DEFENSE_COLUMNS].sum()
        shifts = {}
        for z in ZONE_SHOTS:
            if league[z] == 0:
                continue
            rate = league[f"{z}_m"] / league[z]
            prior = self.priors[f"{z}_def"]
            if not np.isfinite(prior):
                shifts[f"{z}_pct"] = 0.0
                continue
            allowed = (weighted[f"{z}_m"] + prior * rate) / (weighted[z] + prior)
            shifts[f"{z}_pct"] = float(_logit(allowed) - _logit(rate))
        if (
            self.defense_events
            and "plays" in team.columns
            and float(team["plays"].sum()) > 0
        ):
            league_events = games[_EVENT_DEFENSE_COLUMNS].sum()
            league_plays = float(league_events["plays"])
            weighted_events = team[_EVENT_DEFENSE_COLUMNS].mul(
                0.5 ** (age / self.half_life), axis=0
            ).sum()
            if league_plays > 0:
                for name in ("tov", "ft_trip"):
                    rate = float(league_events[name] / league_plays)
                    prior = self.priors[f"{name}_def"]
                    if rate <= 0 or not np.isfinite(prior):
                        shifts[name] = 1.0
                        continue
                    allowed = (weighted_events[name] + prior * rate) / (
                        weighted_events["plays"] + prior
                    )
                    shifts[name] = float(allowed / rate)
        return shifts

    def player_rates(self, before=None):
        """Play mix (tov, ft_trip and one column per shot type; sums to 1) and shooting rates per player_id."""
        rates, _, _ = self._rate_fit(before)
        return rates

    def for_rotation(self, player_ids, before=None):
        """Rates for one game's players as {player_id: {rate: value}}; players with no history get league rates."""
        rates = self.player_rates(before).reindex(player_ids).fillna(self.league_rates(before))
        return rates.to_dict("index")

    def rate_posterior(self, player_ids, before=None):
        """Point estimates and sample sizes for one team, in player_ids order.

        Players with no games before this date keep the league rates, and their
        sample size is the prior alone.
        """
        rates, mix_n, make_n = self._rate_fit(before)
        ids = tuple(player_ids)
        league = self.league_rates(before)
        aligned = rates.reindex(list(ids)).fillna(league)
        mix = (
            mix_n.reindex(list(ids))
            .fillna(self.priors["play_mix"])
            .to_numpy(dtype=float)
        )
        attempts = make_n.reindex(list(ids))
        for name in attempts.columns:
            attempts[name] = attempts[name].fillna(self.priors[name])
        posterior = RatePosterior(
            ids,
            aligned,
            mix,
            attempts.to_numpy(dtype=float),
            tuple(attempts.columns),
        )
        return posterior._replace(plan=self._draw_plan(posterior)) if ids else posterior

    def _draw_plan(self, posterior):
        """Unpack one posterior so each game draws from arrays."""
        means = posterior.rates
        mix_mean = np.clip(means[list(self.mix)].to_numpy(dtype=float), 0.0, None)
        if not np.isfinite(mix_mean).all() or np.any(mix_mean.sum(axis=1) <= 0):
            raise ValueError("play mix is undefined; cannot draw a Dirichlet mix")
        names = posterior.make_names
        mean = means[list(names)].to_numpy(dtype=float)
        n = np.asarray(posterior.make_n, dtype=float)
        valid = np.isfinite(mean) & np.isfinite(n) & (n > 0) & (mean > 0) & (mean < 1)
        held_names = [c for c in means.columns if c not in self.mix and c not in names]
        held = means[held_names].to_numpy(dtype=float).tolist()
        return _DrawPlan(
            alpha=mix_mean * posterior.mix_n[:, None],
            make_mean=mean,
            valid=valid,
            a=np.where(valid, mean * n, 1.0),
            b=np.where(valid, (1.0 - mean) * n, 1.0),
            shots=tuple(
                (names.index(f"{shot}_pct"), f"{shot}_pct")
                for shot in self.shots
                if f"{shot}_pct" in names
            ),
            held=tuple(dict(zip(held_names, row)) for row in held),
        )

    def draw_rates(self, posterior, rng, team_shock_sd=None, defense=None):
        """One team's rates for one simulated game.

        Make rates (shot and free-throw percentages) are Beta around the shrunk
        estimate. The play mix is Dirichlet. Both use the prior plus decayed
        attempts as the sample size — decayed plays, for the mix. One logit
        shock then moves every field-goal make rate together. Free-throw
        percentage is not shocked, and trip / and-one rates stay at the point
        estimate. Pass the players of a single team: the shock is shared by
        everyone in this call.

        defense: the opponent's {zone_pct: logit shift} from Scoring.defense,
        added to the shock.
        """
        defense = defense or {}
        if team_shock_sd is None:
            shock_sd = self.team_shock_sd
        else:
            shock_sd = _shock_sd(team_shock_sd)
        ids = posterior.player_ids
        if not ids:
            return {}

        plan = posterior.plan or self._draw_plan(posterior)
        mix = _dirichlet_rows(rng, plan.alpha)
        tov_scale = float(defense.get("tov", 1.0))
        trip_scale = float(defense.get("ft_trip", 1.0))
        if tov_scale != 1.0 or trip_scale != 1.0:
            mix = mix.copy()
            mix[:, 0] *= tov_scale
            mix[:, 1] *= trip_scale
            total = mix.sum(axis=1, keepdims=True)
            if np.any(total <= 0):
                raise ValueError("play mix sample size is zero; cannot draw a Dirichlet mix")
            mix = mix / total
        drawn_make = plan.make_mean.copy()
        if plan.valid.any():
            drawn_make = np.where(plan.valid, rng.beta(plan.a, plan.b), drawn_make)
        shock = float(rng.normal(0.0, shock_sd)) if shock_sd > 0 else 0.0
        if shock or defense:
            for column, name in plan.shots:
                values = drawn_make[:, column]
                mask = np.isfinite(values) & (values > 0) & (values < 1)
                if not mask.any():
                    continue
                shifted = _expit(_logit(values) + shock + defense.get(name, 0.0))
                drawn_make[:, column] = np.where(mask, shifted, values)

        out = {}
        for pid, mix_row, make_row, held in zip(
            ids, mix.tolist(), drawn_make.tolist(), plan.held
        ):
            row = dict(zip(self.mix, mix_row))
            row.update(zip(posterior.make_names, make_row))
            row.update(held)
            out[pid] = row
        return out

    def shifted_rates(self, r, shift2=0.0, shift3=0.0):
        """A copy of rates r with two- and three-point make rates moved on the logit scale."""
        shifted = dict(r)
        for shot in self.shots:
            shift = shift3 if POINTS[shot] == 3 else shift2
            shifted[f"{shot}_pct"] = _shifted_make(r[f"{shot}_pct"], shift)
        return shifted

    def simulate_free_throws(self, r, rng, n=2):
        """A trip of `n` free throws off a foul away from a shot, as simulate_play returns it."""
        made = rng.random(n) < r["ft_pct"]
        ftm = int(made.sum())
        return ("ft_made" if made[-1] else "ft_missed"), None, {"pts": ftm, "fta": n, "ftm": ftm}

    def simulate_play(self, r, rng, three=False, shift=None):
        """
        One play by a player with rates r, from for_rotation or from draw_rates.
        Returns (outcome, shot, stats). outcome is "turnover", "made", "missed", "ft_made" or "ft_missed"
        (by the last free throw); "missed" and "ft_missed" lead to a rebound. shot is the shot type
        for field goals, else None. stats are box score counts.
        three: the play is a three-point attempt, split across three-point shot
        types by the player's own mix, as a team down late must shoot.
        shift: optional (two-point, three-point) logit shift on the shot taken.
        Same result as passing shifted_rates, without copying every rate.
        """
        if three:
            threes = [shot for shot in self.shots if POINTS[shot] == 3]
            weights = np.array([max(r[shot], 0.0) for shot in threes])
            if weights.sum() <= 0:
                weights = np.ones(len(threes))
            shot = threes[int(rng.choice(len(threes), p=weights / weights.sum()))]
            return self._shoot(r, shot, rng, shift)
        u = rng.random()
        if u < r["tov"]:
            return "turnover", None, {"tov": 1}
        u -= r["tov"]
        if u < r["ft_trip"]:
            made = rng.random(2 + int(rng.random() < r["trip3_rate"])) < r["ft_pct"]
            ftm = int(made.sum())
            return ("ft_made" if made[-1] else "ft_missed"), None, {"pts": ftm, "fta": len(made), "ftm": ftm}
        u -= r["ft_trip"]

        for shot in self.shots:
            u -= r[shot]
            if u < 0:
                break
        return self._shoot(r, shot, rng, shift)

    def _shoot(self, r, shot, rng, shift=None):
        three = POINTS[shot] == 3
        pct = r[f"{shot}_pct"]
        if shift is not None:
            pct = _shifted_make(pct, shift[1] if three else shift[0])
        made = bool(rng.random() < pct)
        stats = {"pts": POINTS[shot] * made, "fga": 1, "fgm": int(made), "fg3a": int(three), "fg3m": int(three and made)}
        if made and rng.random() < r["and1_rate"]:
            ft = int(rng.random() < r["ft_pct"])
            stats |= {"pts": stats["pts"] + ft, "fta": 1, "ftm": ft}
        return ("made" if made else "missed"), shot, stats

