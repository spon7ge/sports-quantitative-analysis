import warnings
import pandas as pd
from game_simulation_engine.data.loaders import load_playerlogs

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
}

_BOX_COLUMNS = ["game_id", "game_date", "player_id", "min", "fgm", "fga", "fg3_m", "fg3_a", "ftm", "fta", "tov"]


def pbp_scoring_counts(pbp):
    """Per (game_id, player_id): turnovers, FT trips, 3-shot trips, and-ones, and attempts/makes by zone."""
    sub = pbp["subType"].fillna("")
    ft = (pbp["actionType"] == "Free Throw") & ~sub.str.contains("Technical|Flagrant|Clear Path", case=False)
    zone = pbp["shotArea"].map(ZONES)
    shot = pbp["actionType"].isin(["Made Shot", "Missed Shot"])
    unknown = shot & zone.isna()
    if unknown.any():
        warnings.warn(f"{unknown.sum()} shots with unmapped shotArea dropped, e.g. {list(pbp.loc[unknown, 'shotArea'].unique()[:5])}")
    made = shot & zone.notna() & (pbp["actionType"] == "Made Shot")

    flags = pd.DataFrame({
        "tov": pbp["actionType"] == "Turnover",
        "ft_trip": ft & sub.str.contains(r"1 of [23]"),
        "trip3": ft & sub.str.contains("1 of 3"),
        "and1": ft & sub.str.contains("1 of 1"),
        "fgm": made,
    })
    for z in ZONE_SHOTS:
        flags[z] = shot & (zone == z)
        flags[f"{z}_m"] = made & (zone == z)
    counts = flags.astype(int).groupby([pbp["gameId"], pbp["personId"]]).sum()
    return counts.rename_axis(["game_id", "player_id"]).reset_index()


def _rates(counts, mix, ratios):
    """Play mix shares plus made/attempt ratios from count totals, one row per group."""
    rates = counts[mix].div(counts[mix].sum(axis=1), axis=0)
    for name, (made, att) in ratios.items():
        rates[name] = counts[made] / counts[att]
    return rates


class Scoring:
    """What a player does with a play he uses (turnover, FT trip or a shot) and how often it scores."""

    def __init__(self, box, pbp=None, half_life=20, priors=None):
        """
        box: one row per player per game from load_playerlogs, with
             game_id, game_date, player_id, min, fgm, fga, fg3_m, fg3_a, ftm, fta, tov.
        pbp: optional play-by-play; when given, shots are split by zone (rim, paint, mid, corner3,
             above_break3) and FT trips and and-ones are counted instead of estimated
        half_life: games until a game's weight halves (longer than usage: shooting is noisier than role)
        priors: overrides for PRIORS, the plays/attempts of league average blended into each player's rates
        """
        self.half_life = half_life
        self.priors = {**PRIORS, **(priors or {})}

        box = box[box["min"] > 0].copy()
        box["game_date"] = pd.to_datetime(box["game_date"])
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
            box = box[["game_id", "game_date", "player_id", "min", "ftm", "fta"]]
            box = box.merge(pbp_scoring_counts(pbp), on=["game_id", "player_id"])
            if box.empty:
                raise ValueError("no play-by-play gameId/personId matches box game_id/player_id; check id formats")

        self.mix = ["tov", "ft_trip", *self.shots]
        self.ratios = {f"{s}_pct": (f"{s}_m", s) for s in self.shots} | {"ft_pct": ("ftm", "fta")}
        if pbp is not None:
            self.ratios |= {"trip3_rate": ("trip3", "ft_trip"), "and1_rate": ("and1", "fgm")}
        self.counts = list(dict.fromkeys(self.mix + [c for pair in self.ratios.values() for c in pair]))
        self.box = box.sort_values("game_date")

    @classmethod
    def from_logs(cls, season=None, **kwargs):
        """Build from load_playerlogs. Pass season='2026-27' to keep one season, pbp=... to use shot zones."""
        logs = load_playerlogs()
        if season is not None:
            logs = logs[logs["season_year"].eq(season)]
            if logs.empty:
                raise ValueError(f"no player gamelogs for {season}")
        return cls(logs.loc[:, _BOX_COLUMNS], **kwargs)

    def _games(self, before):
        return self.box if before is None else self.box[self.box["game_date"] < pd.Timestamp(before)]

    def league_rates(self, before=None):
        totals = self._games(before)[self.counts].sum().to_frame().T
        return _rates(totals, self.mix, self.ratios).assign(**self.constants).iloc[0]

    def player_rates(self, before=None):
        """Play mix (tov, ft_trip and one column per shot type; sums to 1) and shooting rates per player_id."""
        box = self._games(before)
        age = box.groupby("player_id").cumcount(ascending=False)  # 0 = player's most recent game
        w = 0.5 ** (age / self.half_life)

        rates = _rates(box[self.counts].mul(w, axis=0).groupby(box["player_id"]).sum(), self.mix, self.ratios)
        raw = box.groupby("player_id")[self.counts].sum()
        league = self.league_rates(before)[rates.columns]

        plays = raw[self.mix].sum(axis=1)
        volume = pd.DataFrame({t: plays for t in self.mix} | {name: raw[att] for name, (_, att) in self.ratios.items()})
        prior = pd.Series({t: self.priors["play_mix"] for t in self.mix} | {name: self.priors[name] for name in self.ratios})
        rates = ((rates * volume + league * prior) / (volume + prior)).fillna(league)
        return rates.assign(**self.constants)

    def for_rotation(self, player_ids, before=None):
        """Rates for one game's players as {player_id: {rate: value}}; players with no history get league rates."""
        rates = self.player_rates(before).reindex(player_ids).fillna(self.league_rates(before))
        return rates.to_dict("index")

    def simulate_play(self, r, rng):
        """
        One play by a player with rates r (a value from for_rotation).
        Returns (outcome, shot, stats). outcome is "turnover", "made", "missed", "ft_made" or "ft_missed"
        (by the last free throw); "missed" and "ft_missed" lead to a rebound. shot is the shot type
        for field goals, else None. stats are box score counts.
        """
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
        three = POINTS[shot] == 3
        made = bool(rng.random() < r[f"{shot}_pct"])
        stats = {"pts": POINTS[shot] * made, "fga": 1, "fgm": int(made), "fg3a": int(three), "fg3m": int(three and made)}
        if made and rng.random() < r["and1_rate"]:
            ft = int(rng.random() < r["ft_pct"])
            stats |= {"pts": stats["pts"] + ft, "fta": 1, "ftm": ft}
        return ("made" if made else "missed"), shot, stats

