import bisect

import numpy as np
import pandas as pd
from game_simulation_engine.data.loaders import load_playerlogs
from game_simulation_engine.scoring.scoring import BOX_SHOTS, POINTS, ZONE_SHOTS, ZONES

MISSES = ZONE_SHOTS + BOX_SHOTS + ["ft"]

_BOX_COLUMNS = [
    "game_id",
    "game_date",
    "team_id",
    "player_id",
    "min",
    "oreb",
    "dreb",
    "fga",
    "fgm",
    "fta",
    "ftm",
]


def pbp_rebound_counts(pbp, player_ids):
    """Count rebounds and offensive rebounds by game and preceding miss."""
    pbp = pbp.sort_values(["gameId", "actionNumber"])
    action = pbp["actionType"]
    shot_event = action.isin(["Missed Shot", "Made Shot", "Free Throw", "Heave"])
    miss = (
        pbp["shotArea"]
        .map(ZONES)
        .where(action == "Missed Shot")
        .mask(action == "Free Throw", "ft")
        .fillna("none")
    )
    last = (
        pd.DataFrame({"miss": miss, "team": pbp["teamId"]})
        .where(shot_event)
        .groupby(pbp["gameId"])
        .ffill()
    )

    reb = (
        (action == "Rebound")
        & pbp["personId"].isin(player_ids)
        & last["miss"].notna()
        & (last["miss"] != "none")
    )
    rebs = pd.DataFrame(
        {
            "game_id": pbp.loc[reb, "gameId"],
            "miss": last.loc[reb, "miss"],
            "off": pbp.loc[reb, "teamId"] == last.loc[reb, "team"],
        }
    )
    fg = rebs[rebs["miss"] != "ft"]
    rebs = pd.concat([rebs, fg.assign(miss="fg" + fg["miss"].map(POINTS).astype(str))])

    counts = (
        rebs.groupby(["game_id", "miss"])["off"]
        .agg(n="size", off="sum")
        .unstack(fill_value=0)
    )
    counts.columns = [f"{miss}_{stat}" for stat, miss in counts.columns]
    return counts.reindex(
        columns=[f"{m}_{s}" for m in MISSES for s in ("n", "off")], fill_value=0
    ).reset_index()


class Rebounds:
    """Choose the rebounding side and player after a miss."""

    def __init__(self, box, pbp=None, half_life=20, prior_minutes=50):
        """
        box: one row per player per game from load_playerlogs, with
             game and player IDs, date, minutes, rebounds, shots, and free throws
        pbp: optional play-by-play; when given, offensive rebound chance also
             depends on the type of miss
        half_life: games until a game's weight halves
        prior_minutes: league-average minutes blended into player rates
        """
        self.half_life = half_life
        self.prior_minutes = prior_minutes

        box = box[box["min"] > 0].copy()
        box["game_date"] = pd.to_datetime(box["game_date"])
        team = box.groupby(["game_id", "team_id"])[["oreb", "dreb", "min"]].transform(
            "sum"
        )
        game = box.groupby("game_id")[["oreb", "dreb"]].transform("sum")
        on_floor = box["min"] / (team["min"] / 5)
        box["oreb_chances"] = (team["oreb"] + game["dreb"] - team["dreb"]) * on_floor
        box["dreb_chances"] = (team["dreb"] + game["oreb"] - team["oreb"]) * on_floor
        self.box = box.sort_values("game_date")

        self.misses = None
        if pbp is not None:
            counts = pbp_rebound_counts(pbp, box["player_id"].unique())
            self.misses = counts.merge(
                box[["game_id", "game_date"]].drop_duplicates("game_id"), on="game_id"
            )
            if self.misses.empty:
                raise ValueError(
                    "no play-by-play gameId matches box game_id; check id formats"
                )

    @classmethod
    def from_logs(cls, season=None, **kwargs):
        """Build from logs, optionally filtered by season."""
        logs = load_playerlogs()
        if season is not None:
            logs = logs[logs["season_year"].eq(season)]
            if logs.empty:
                raise ValueError(f"no player gamelogs for {season}")
        return cls(logs.loc[:, _BOX_COLUMNS], **kwargs)

    def _games(self, before):
        box = (
            self.box
            if before is None
            else self.box[self.box["game_date"] < pd.Timestamp(before)]
        )
        age = box.groupby("player_id").cumcount(
            ascending=False
        )  # 0 = player's most recent game
        return box, 0.5 ** (age / self.half_life)

    def league_rates(self, before=None):
        """
        Return league rebounding rates.

        Includes player rates, the credited share, and offensive rebound
        factors by miss type. Factors are 1 without play-by-play.
        """
        box, _ = self._games(before)
        live_misses = (box["fga"] - box["fgm"]).sum() + 0.44 * (
            box["fta"] - box["ftm"]
        ).sum()
        league = {
            "oreb_pct": box["oreb"].sum() / box["oreb_chances"].sum(),
            "dreb_pct": box["dreb"].sum() / box["dreb_chances"].sum(),
            "credited": min(1.0, (box["oreb"].sum() + box["dreb"].sum()) / live_misses),
        }
        factors = dict.fromkeys(MISSES, 1.0)
        if self.misses is not None:
            m = (
                self.misses
                if before is None
                else self.misses[self.misses["game_date"] < pd.Timestamp(before)]
            )
            base = ZONE_SHOTS + ["ft"]
            overall = (
                m[[f"{s}_off" for s in base]].to_numpy().sum()
                / m[[f"{s}_n" for s in base]].to_numpy().sum()
            )
            factors = {
                s: m[f"{s}_off"].sum() / m[f"{s}_n"].sum() / overall for s in MISSES
            }
        return pd.Series(
            league | {f"{s}_factor": f for s, f in factors.items()}
        ).fillna(1.0)

    def player_rates(self, before=None):
        """Return each player's share of available rebounds while on court."""
        box, w = self._games(before)
        weighted = (
            box[["oreb", "oreb_chances", "dreb", "dreb_chances"]]
            .mul(w, axis=0)
            .groupby(box["player_id"])
            .sum()
        )
        minutes = box.groupby("player_id")["min"].sum()
        rates = pd.DataFrame(
            {
                "oreb_pct": weighted["oreb"] / weighted["oreb_chances"],
                "dreb_pct": weighted["dreb"] / weighted["dreb_chances"],
            }
        )
        league = self.league_rates(before)[["oreb_pct", "dreb_pct"]]
        k = self.prior_minutes
        return (
            (rates.mul(minutes, axis=0) + league * k)
            .div(minutes + k, axis=0)
            .fillna(league)
        )

    def rotation_rates(self, player_ids, before=None):
        """oreb_pct and dreb_pct arrays for player_ids, in order."""
        league = self.league_rates(before)
        rates = self.player_rates(before).reindex(player_ids)
        rates = rates.fillna(league[["oreb_pct", "dreb_pct"]])
        return {col: rates[col].to_numpy() for col in ("oreb_pct", "dreb_pct")}

    @staticmethod
    def weight(rates, minutes):
        """Rebounders for rotation_rates and minutes in the same order.

        ``off`` and ``def`` are the summed rebound percentages of the average
        five on the floor. ``off_cum`` and ``def_cum`` pick the rebounder.
        """
        team = {}
        for side, col in (("off", "oreb_pct"), ("def", "dreb_pct")):
            cum = np.cumsum(rates[col] * minutes / 48)
            team[side] = float(cum[-1])
            team[f"{side}_cum"] = (cum / cum[-1]).tolist()
        return team

    def for_rotation(self, minutes, before=None):
        """weight(rotation_rates(...)) for projected minutes by player_id."""
        ids = list(minutes.index)
        return self.weight(self.rotation_rates(ids, before), minutes.to_numpy())

    def league_constants(self, before=None):
        """League offensive rebound rate, credited share, and miss-type factors."""
        league = self.league_rates(before)
        return {
            "league_oreb": 5 * league["oreb_pct"],
            "credited": league["credited"],
            "factors": {s: league[f"{s}_factor"] for s in MISSES},
        }

    @staticmethod
    def combine(offense, defense, constants):
        """Rebounding when offense misses against defense.

        Both sides come from weight or for_rotation. Returns the offensive
        rebound chance by miss type, the credited share, and each side's picks.
        """
        base = offense["off"] * (1 - defense["def"]) / constants["league_oreb"]
        oreb = {
            s: min(1.0, max(0.0, base * factor))
            for s, factor in constants["factors"].items()
        }
        return {
            "oreb": oreb,
            "credited": constants["credited"],
            "off_cum": offense["off_cum"],
            "def_cum": defense["def_cum"],
        }

    def matchup(self, offense, defense, before=None):
        """combine with this model's league constants."""
        return self.combine(offense, defense, self.league_constants(before))

    @staticmethod
    def simulate_rebound(m, miss, rng):
        """
        Simulate the rebound after a shot or free-throw miss.

        Returns whether it was offensive and the rebounder's rotation index,
        or None for a team rebound.
        """
        offensive = rng.random() < m["oreb"][miss]
        if rng.random() >= m["credited"]:
            return offensive, None
        return offensive, bisect.bisect(
            m["off_cum"] if offensive else m["def_cum"], rng.random()
        )
