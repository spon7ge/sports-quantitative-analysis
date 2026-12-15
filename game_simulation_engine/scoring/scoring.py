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
}
# Logit-scale SD of one field-goal shock shared by a team in a simulated game.
# 0.08 is about two percentage points on a 45% shooter, since the logit slope
# there is p(1-p) ≈ 0.25. It is a scale choice, not a backtest fit: large
# enough that teammates' make rates move together, small next to shot noise.
TEAM_SHOOTING_SHOCK_SD = 0.08

_BOX_COLUMNS = ["game_id", "game_date", "player_id", "min", "fgm", "fga", "fg3_m", "fg3_a", "ftm", "fta", "tov"]
_TEAM_COLUMNS = ["team_id", "home_team_id", "away_team_id"]
_EVENT_COLUMNS = ["gameId", "player_id", "actionType", "subType", "shotArea", *_TEAM_COLUMNS]
_DEFENSE_COLUMNS = [c for z in ZONE_SHOTS for c in (z, f"{z}_m")]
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
    ft = (rows["actionType"] == "Free Throw") & ~sub.str.contains("Technical|Flagrant|Clear Path", case=False)
    zone = rows["shotArea"].map(ZONES)
    shot = rows["actionType"].isin(["Made Shot", "Missed Shot"])
    unknown = shot & zone.isna()
    if unknown.any():
        warnings.warn(f"{unknown.sum()} shots with unmapped shotArea dropped, e.g. {list(rows.loc[unknown, 'shotArea'].unique()[:5])}")
    made = shot & zone.notna() & (rows["actionType"] == "Made Shot")

    flags = pd.DataFrame({
        "tov": rows["actionType"] == "Turnover",
        "ft_trip": ft & sub.str.contains(r"1 of [23]"),
        "trip3": ft & sub.str.contains("1 of 3"),
        "and1": ft & sub.str.contains("1 of 1"),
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


class RatePosterior(NamedTuple):
    """Shrunk rates and sample sizes for one team, computed once and drawn per game."""

    player_ids: tuple
    rates: pd.DataFrame
    mix_n: np.ndarray
    make_n: np.ndarray
    make_names: tuple


class Scoring:
    """What a player does with a play he uses (turnover, FT trip or a shot) and how often it scores."""

    def __init__(
        self,
        box,
        pbp=None,
        half_life=20,
        priors=None,
        team_shock_sd=TEAM_SHOOTING_SHOCK_SD,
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
        """
        self.half_life = half_life
        self.priors = {**PRIORS, **(priors or {})}
        self.team_shock_sd = _shock_sd(team_shock_sd)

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
        return cls(logs.loc[:, _BOX_COLUMNS], **kwargs)

    def _games(self, before):
        return self.box if before is None else self.box[self.box["game_date"] < pd.Timestamp(before)]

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
        if self.defense_box is None or team_id is None:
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
        return RatePosterior(
            ids,
            aligned,
            mix,
            attempts.to_numpy(dtype=float),
            tuple(attempts.columns),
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

        means = posterior.rates
        mix_mean = means[list(self.mix)].to_numpy(dtype=float)
        mix_mean = np.clip(mix_mean, 0.0, None)
        if not np.isfinite(mix_mean).all() or np.any(mix_mean.sum(axis=1) <= 0):
            raise ValueError("play mix is undefined; cannot draw a Dirichlet mix")
        mix = _dirichlet_rows(rng, mix_mean * posterior.mix_n[:, None])

        make_names = posterior.make_names
        make_mean = means[list(make_names)].to_numpy(dtype=float)
        drawn_make = _beta_rows(rng, make_mean, posterior.make_n)
        shock = float(rng.normal(0.0, shock_sd)) if shock_sd > 0 else 0.0
        if shock or defense:
            for name in (f"{shot}_pct" for shot in self.shots):
                if name not in make_names:
                    continue
                column = make_names.index(name)
                values = drawn_make[:, column]
                mask = np.isfinite(values) & (values > 0) & (values < 1)
                if not mask.any():
                    continue
                shifted = _expit(_logit(values) + shock + defense.get(name, 0.0))
                drawn_make[:, column] = np.where(mask, shifted, values)

        held_names = [
            column
            for column in means.columns
            if column not in self.mix and column not in make_names
        ]
        held = means[held_names].to_numpy(dtype=float) if held_names else None
        out = {}
        for i, pid in enumerate(ids):
            row = {column: float(mix[i, j]) for j, column in enumerate(self.mix)}
            row.update(
                {name: float(drawn_make[i, j]) for j, name in enumerate(make_names)}
            )
            if held is not None:
                row.update(
                    {
                        column: float(held[i, j])
                        for j, column in enumerate(held_names)
                    }
                )
            out[pid] = row
        return out

    def shifted_rates(self, r, shift2=0.0, shift3=0.0):
        """A copy of rates r with two- and three-point make rates moved on the logit scale."""
        shifted = dict(r)
        for shot in self.shots:
            shift = shift3 if POINTS[shot] == 3 else shift2
            shifted[f"{shot}_pct"] = float(_expit(_logit(r[f"{shot}_pct"]) + shift))
        return shifted

    def simulate_free_throws(self, r, rng, n=2):
        """A trip of `n` free throws off a foul away from a shot, as simulate_play returns it."""
        made = rng.random(n) < r["ft_pct"]
        ftm = int(made.sum())
        return ("ft_made" if made[-1] else "ft_missed"), None, {"pts": ftm, "fta": n, "ftm": ftm}

    def simulate_play(self, r, rng, three=False):
        """
        One play by a player with rates r, from for_rotation or from draw_rates.
        Returns (outcome, shot, stats). outcome is "turnover", "made", "missed", "ft_made" or "ft_missed"
        (by the last free throw); "missed" and "ft_missed" lead to a rebound. shot is the shot type
        for field goals, else None. stats are box score counts.
        three: the play is a three-point attempt, split across three-point shot
        types by the player's own mix, as a team down late must shoot.
        """
        if three:
            threes = [shot for shot in self.shots if POINTS[shot] == 3]
            weights = np.array([max(r[shot], 0.0) for shot in threes])
            if weights.sum() <= 0:
                weights = np.ones(len(threes))
            shot = threes[int(rng.choice(len(threes), p=weights / weights.sum()))]
            return self._shoot(r, shot, rng)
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
        return self._shoot(r, shot, rng)

    def _shoot(self, r, shot, rng):
        three = POINTS[shot] == 3
        made = bool(rng.random() < r[f"{shot}_pct"])
        stats = {"pts": POINTS[shot] * made, "fga": 1, "fgm": int(made), "fg3a": int(three), "fg3m": int(three and made)}
        if made and rng.random() < r["and1_rate"]:
            ft = int(rng.random() < r["ft_pct"])
            stats |= {"pts": stats["pts"] + ft, "fta": 1, "ftm": ft}
        return ("made" if made else "missed"), shot, stats

