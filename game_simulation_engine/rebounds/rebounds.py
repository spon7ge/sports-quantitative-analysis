import bisect
import warnings

import numpy as np
import pandas as pd

from game_simulation_engine.data.loaders import load_playerlogs
from game_simulation_engine.scoring.scoring import (
    BOX_SHOTS,
    POINTS,
    ZONE_SHOTS,
    ZONES,
    built_events_path,
)

MISSES = ZONE_SHOTS + BOX_SHOTS + ["ft"]
# Share of the team's matchup edge (own rebounding times the other side's weakness) that is kept.
# Backtest: the full edge spreads the offensive rebound chance from 0.18 to 0.35 across quintiles of
# edge, but the actual rate only moves from 0.26 to 0.32. A quarter of it fit best.
MATCHUP_WEIGHT = 0.25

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
# Rebound factors need the shooting team and whether the free throw was made.
# Scoring loads a different slice of the same file.
_EVENT_COLUMNS = [
    "gameId",
    "actionId",
    "actionType",
    "shotArea",
    "player_id",
    "team_id",
    "teamId",
    "ft_made",
    "reb_type",
]


def load_rebound_events(season):
    """Rebound columns from built events, or None when that build does not exist.

    from_logs does not call this. Miss-type factors stay at 1 for now.
    """
    path = built_events_path(season)
    if not path.is_file():
        return None
    frame = pd.read_parquet(path, columns=_EVENT_COLUMNS)
    missing = [column for column in _EVENT_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"{path.name} is missing {', '.join(missing)}")
    return frame


def _event_order(pbp):
    """Play order. Built events follow actionId; older feeds only have actionNumber."""
    if "actionId" in pbp.columns:
        # actionNumber skips rows and is not monotonic on the cleaned build,
        # so sorting on it would attach a rebound to the wrong shot.
        return "actionId"
    if "actionNumber" in pbp.columns:
        return "actionNumber"
    raise ValueError("play-by-play needs actionId or actionNumber")


def _player_rebound(pbp, player_ids):
    """True when the row's actor is a player. Team rows are not rebounders."""
    if "player_id" in pbp.columns:
        return pd.to_numeric(pbp["player_id"], errors="coerce").gt(0)
    if "personId" not in pbp.columns:
        raise ValueError("play-by-play needs player_id or personId")
    return pbp["personId"].isin(player_ids)


def _team_column(pbp):
    """Acting team. Team rebound rows have teamId 0 on the feed; the cleaned build fills team_id."""
    if "team_id" in pbp.columns:
        return "team_id"
    if "teamId" in pbp.columns:
        return "teamId"
    raise ValueError("play-by-play needs team_id or teamId")


def _running_miss(pbp):
    """Miss type carried into the next rebound, cleared on a make or an unmapped miss."""
    if "actionType" not in pbp.columns or "shotArea" not in pbp.columns:
        raise ValueError("play-by-play needs actionType and shotArea")
    action = pbp["actionType"]
    zone = pbp["shotArea"].map(ZONES)
    missed_shot = action.eq("Missed Shot")
    mapped = missed_shot & zone.notna()
    unmapped = missed_shot & ~mapped
    if unmapped.any():
        sample = list(pbp.loc[unmapped, "shotArea"].drop_duplicates().head(5))
        warnings.warn(
            f"{int(unmapped.sum())} missed shots with unmapped shotArea dropped, "
            f"e.g. {sample}"
        )
    if "ft_made" in pbp.columns:
        made = pbp["ft_made"].fillna(False).astype(bool)
        missed_ft = action.eq("Free Throw") & ~made
    else:
        missed_ft = action.eq("Free Throw")

    label = pd.Series(pd.NA, index=pbp.index, dtype="object")
    label.loc[mapped] = zone.loc[mapped].to_numpy()
    label.loc[missed_ft] = "ft"
    clear = action.eq("Made Shot") | unmapped
    label.loc[clear] = "none"
    team = pbp[_team_column(pbp)]
    return (
        pd.DataFrame({"miss": label, "team": team})
        .where(label.notna())
        .groupby(pbp["gameId"], sort=False)
        .ffill()
    )


def pbp_rebound_counts(pbp, player_ids):
    """Count rebounds and offensive rebounds by game and preceding miss."""
    pbp = pbp.sort_values(["gameId", _event_order(pbp)], kind="mergesort")
    last = _running_miss(pbp)
    players = _player_rebound(pbp, player_ids)
    action = pbp["actionType"]
    live_miss = last["miss"].fillna("none").ne("none")
    live = action.eq("Rebound") & live_miss  # player and team rebounds: the side split needs both
    if "reb_type" in pbp.columns:
        live &= pbp["reb_type"].isin(["off", "def"])  # "dead" is a team rebound after a dead ball: no live ball to win
    off = pbp[_team_column(pbp)].eq(last["team"])
    rebs = pd.DataFrame(
        {
            "game_id": pbp.loc[live, "gameId"].astype(str),
            "miss": last.loc[live, "miss"],
            "off": off.loc[live].to_numpy(),
            "player": players.loc[live].to_numpy(),
        }
    )
    credit = (
        rebs.assign(side=np.where(rebs["off"], "off", "def"))
        .groupby(["game_id", "side"])["player"]
        .agg(n="size", player="sum")
        .unstack(fill_value=0)
    )
    credit.columns = [f"{side}_{stat}" for stat, side in credit.columns]
    credit = credit.rename(
        columns={
            "off_n": "credit_off_n",
            "off_player": "credit_off",
            "def_n": "credit_def_n",
            "def_player": "credit_def",
        }
    ).reindex(
        columns=["credit_off_n", "credit_off", "credit_def_n", "credit_def"],
        fill_value=0,
    )
    rebs = rebs.drop(columns="player")
    fg = rebs[rebs["miss"] != "ft"]
    rebs = pd.concat([rebs, fg.assign(miss="fg" + fg["miss"].map(POINTS).astype(str))])

    counts = (
        rebs.groupby(["game_id", "miss"])["off"]
        .agg(n="size", off="sum")
        .unstack(fill_value=0)
    )
    counts.columns = [f"{miss}_{stat}" for stat, miss in counts.columns]
    counts = counts.reindex(
        columns=[f"{m}_{s}" for m in MISSES for s in ("n", "off")], fill_value=0
    )
    return counts.join(credit, how="left").fillna(0).reset_index()


class Rebounds:
    """Choose the rebounding side and player after a miss."""

    def __init__(self, box, pbp=None, half_life=20, prior_minutes=50):
        """
        box: one row per player per game from load_playerlogs, with
             game and player IDs, date, minutes, rebounds, shots, and free throws
        pbp: optional play-by-play; when given, offensive rebound chance also
             depends on the type of miss. The rebounder is player_id, or
             personId on older feeds. The side is whether teamId matches the
             missed shot.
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
            games = box[["game_id", "game_date"]].copy()
            games["game_id"] = games["game_id"].astype(str)
            games = games.drop_duplicates("game_id")
            missing_games = sorted(set(games["game_id"]) - set(counts["game_id"]))
            if missing_games:
                warnings.warn(
                    f"{len(missing_games)} box games have no play-by-play, "
                    f"e.g. {missing_games[:5]}"
                )
            self.misses = counts.merge(games, on="game_id")
            if self.misses.empty:
                raise ValueError(
                    "no play-by-play gameId matches box game_id; check id formats"
                )

    @classmethod
    def from_logs(cls, season=None, **kwargs):
        """Build from load_playerlogs.

        Pass season='2026-27' to keep one season. Miss-type factors stay at 1
        for now, so every miss uses the box-score offensive rebound rate.
        """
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
        credited = min(1.0, (box["oreb"].sum() + box["dreb"].sum()) / live_misses)
        league = {
            "oreb_pct": box["oreb"].sum() / box["oreb_chances"].sum(),
            "dreb_pct": box["dreb"].sum() / box["dreb_chances"].sum(),
            "credited": credited,
            "credited_off": credited,
            "credited_def": credited,
            "oreb_rate": box["oreb"].sum() / (box["oreb"].sum() + box["dreb"].sum()),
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
            # Offensive share of all rebounds, team rebounds included, and the share of each
            # side's rebounds a player gets (offensive: ~0.76, defensive: ~0.92).
            league["oreb_rate"] = overall
            league["credited_off"] = m["credit_off"].sum() / m["credit_off_n"].sum()
            league["credited_def"] = m["credit_def"].sum() / m["credit_def_n"].sum()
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
        """League offensive rebound rate, credited shares by side, and miss-type factors."""
        league = self.league_rates(before)
        return {
            "league_oreb": 5 * league["oreb_pct"],
            "league_edge": 5 * league["oreb_pct"] * (1 - 5 * league["dreb_pct"]),
            "oreb_rate": league["oreb_rate"],
            "credited_off": league["credited_off"],
            "credited_def": league["credited_def"],
            "factors": {s: league[f"{s}_factor"] for s in MISSES},
        }

    @staticmethod
    def combine(offense, defense, constants):
        """Rebounding when offense misses against defense.

        Both sides come from weight or for_rotation. Returns the offensive
        rebound chance by miss type, the credited share of each side, and each side's picks.
        The matchup edge is pulled MATCHUP_WEIGHT of the way from 1.
        """
        edge = offense["off"] * (1 - defense["def"]) / constants["league_edge"]  # 1 for two league-average teams
        base = constants["oreb_rate"] * (1 + MATCHUP_WEIGHT * (edge - 1))
        oreb = {
            s: min(1.0, max(0.0, base * factor))
            for s, factor in constants["factors"].items()
        }
        return {
            "oreb": oreb,
            "credited_off": constants["credited_off"],
            "credited_def": constants["credited_def"],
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
        if rng.random() >= m["credited_off" if offensive else "credited_def"]:
            return offensive, None
        return offensive, bisect.bisect(
            m["off_cum"] if offensive else m["def_cum"], rng.random())