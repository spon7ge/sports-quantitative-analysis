import bisect

import numpy as np
import pandas as pd
from game_simulation_engine.data.loaders import load_playerlogs
from game_simulation_engine.scoring.scoring import BOX_SHOTS, POINTS, ZONE_SHOTS, ZONES

SHOTS = ZONE_SHOTS + BOX_SHOTS
PRIORS = {"minutes": 50, "makes": 30}

_BOX_COLUMNS = ["game_id", "game_date", "team_id", "player_id", "min", "fgm", "ast"]


def pbp_assisted_counts(pbp):
    """Made and assisted field goals by game, player, and shot type."""
    zone = pbp["shotArea"].map(ZONES)
    fg_type = zone.map({z: f"fg{POINTS[z]}" for z in ZONE_SHOTS})
    made = (pbp["actionType"] == "Made Shot") & zone.notna()
    assisted = made & pbp["description"].str.contains(r"\d+ AST\)", na=False)
    if not assisted.any():
        raise ValueError(
            "no made shot description contains an assist like "
            "'(Holiday 1 AST)'; check the description format"
        )

    flags = {}
    for s in SHOTS:
        is_type = (zone == s) | (fg_type == s)
        flags[s] = made & is_type
        flags[f"{s}_ast"] = assisted & is_type
    counts = (
        pd.DataFrame(flags)
        .astype(int)
        .groupby([pbp["gameId"], pbp["personId"]])
        .sum()
    )
    return counts.rename_axis(["game_id", "player_id"]).reset_index()


class Assists:
    """Whether a made field goal is assisted and which teammate gets the assist."""

    def __init__(self, box, pbp=None, half_life=10, priors=None):
        """
        box: one row per player per game from load_playerlogs, with
             game_id, game_date, team_id, player_id, min, fgm, ast.
        pbp: optional play-by-play; when given, assisted chance depends on
             the shooter and shot type, read from the made shot's description
        half_life: games until a game's weight halves
        priors: overrides for PRIORS: minutes of league-average assist rate
                and made shots of league-average assisted rate
        """
        self.half_life = half_life
        self.priors = {**PRIORS, **(priors or {})}
        self.pbp = pbp is not None

        box = box[box["min"] > 0].copy()
        box["game_date"] = pd.to_datetime(box["game_date"])
        team_fgm = box.groupby(["game_id", "team_id"])["fgm"].transform("sum")
        box["chances"] = (team_fgm - box["fgm"]) * box["min"] / 48
        if self.pbp:
            counts = pbp_assisted_counts(pbp)
            box = box.merge(
                counts,
                on=["game_id", "player_id"],
                how="left",
                indicator=True,
            )
            if not (box.pop("_merge") == "both").any():
                raise ValueError(
                    "no play-by-play gameId/personId matches box "
                    "game_id/player_id; check id formats"
                )
            cols = list(counts.columns[2:])
            box[cols] = box[cols].fillna(0)
        self.box = box.sort_values("game_date")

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
        if before is None:
            box = self.box
        else:
            box = self.box[self.box["game_date"] < pd.Timestamp(before)]
        # Zero is the player's most recent game.
        age = box.groupby("player_id").cumcount(ascending=False)
        return box, 0.5 ** (age / self.half_life)

    def league_rates(self, before=None):
        box, _ = self._games(before)
        league = {"ast_rate": box["ast"].sum() / box["chances"].sum()}
        if self.pbp:
            league |= {s: box[f"{s}_ast"].sum() / box[s].sum() for s in SHOTS}
        return pd.Series(league)

    def ast_rate(self, before=None):
        """Share of teammate makes assisted per 48 minutes, by player."""
        box, w = self._games(before)
        totals = box.assign(
            a=box["ast"] * w,
            c=box["chances"] * w,
        ).groupby("player_id")
        totals = totals.agg(a=("a", "sum"), c=("c", "sum"), minutes=("min", "sum"))
        league = self.league_rates(before)["ast_rate"]
        k = self.priors["minutes"]
        player = (totals["a"] / totals["c"]).fillna(league)
        return (player * totals["minutes"] + league * k) / (
            totals["minutes"] + k
        )

    def assisted_rates(self, before=None):
        """Share of player makes assisted by shot type (play-by-play only)."""
        box, w = self._games(before)
        made = box[SHOTS]
        assisted = box[[f"{s}_ast" for s in SHOTS]].set_axis(SHOTS, axis=1)
        assisted_total = assisted.mul(w, axis=0).groupby(
            box["player_id"]
        ).sum()
        made_total = made.mul(w, axis=0).groupby(box["player_id"]).sum()
        rate = assisted_total / made_total
        n = made.groupby(box["player_id"]).sum()
        league = self.league_rates(before)[SHOTS]
        k = self.priors["makes"]
        return ((rate * n + league * k) / (n + k)).fillna(league)

    def rotation_rates(self, player_ids, before=None):
        """Assist rates for player_ids, in order. These do not depend on minutes.

        ``ast_rate`` is an array. With play-by-play, ``assisted`` is one
        ``{shot type: chance}`` dict per player.
        """
        league = self.league_rates(before)
        rates = {
            "ast_rate": self.ast_rate(before)
            .reindex(player_ids)
            .fillna(league["ast_rate"])
            .to_numpy()
        }
        if self.pbp:
            assisted = self.assisted_rates(before).reindex(player_ids)
            rates["assisted"] = assisted.fillna(league[SHOTS]).to_dict("records")
        return rates

    @staticmethod
    def weight(rates, minutes):
        """Weight rotation_rates by minutes in the same player order.

        Each item has ``assisted`` (chance a make is assisted, by shot type)
        and ``cum`` (chance each teammate is the passer; the shooter's share is 0).
        """
        share = rates["ast_rate"] * minutes / 48
        weights = np.tile(share, (len(share), 1))
        np.fill_diagonal(weights, 0)
        cum = np.cumsum(weights, axis=1)
        totals = cum[:, -1]
        if "assisted" in rates:
            assisted = rates["assisted"]
        else:
            assisted = [dict.fromkeys(SHOTS, min(1.0, t)) for t in totals.tolist()]
        scaled = (cum / totals[:, None]).tolist()
        return [{"assisted": p, "cum": c} for p, c in zip(assisted, scaled)]

    def for_rotation(self, minutes, before=None):
        """weight(rotation_rates(...)) for projected minutes by player_id."""
        ids = list(minutes.index)
        return self.weight(self.rotation_rates(ids, before), minutes.to_numpy())

    @staticmethod
    def simulate_assist(r, shot, rng):
        """Return the passer's rotation index, or None when unassisted."""
        if rng.random() >= r["assisted"][shot]:
            return None
        return bisect.bisect(r["cum"], rng.random())

