"""Count possessions from built/sXX/events.parquet.

usage: python possession_counter.py events.parquet out_dir
writes: possessions.parquet       one row per possession
        event_possessions.parquet gameId, actionId -> possession_id, offense
It never changes events.parquet.

A possession ends on:
  make        made shot, unless the same shooter's team has a free throw 1 of 1 coming (and-one)
  ft          made last free throw of a normal trip
  tov         turnover
  dreb        rebound by the other team after a miss (field goal, heave or last free throw)
  period_end  the clock runs out on a team that has the ball
Technical, flagrant, clear-path and other keep-the-ball free throws do not end one.
A possession that starts with SHORT seconds or less and does not score has counts=False.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SHORT = 2.0          # seconds
AND_ONE_WINDOW = 5.0  # the foul or free throw can be stamped a few seconds after the make
QUIET = {"Substitution", "Timeout", "Instant Replay", "Jump Ball", "Block", "Ejection", "Steal"}
LIVE = {"Made Shot", "Missed Shot", "Heave", "Turnover", "Rebound", "period"}
KEEPS_BALL = ("Technical", "Flagrant", "Clear Path")
OTHER = {"h": "v", "v": "h"}
NICKNAME = {
    1610612737: "HAWKS", 1610612738: "CELTICS", 1610612739: "CAVALIERS", 1610612740: "PELICANS",
    1610612741: "BULLS", 1610612742: "MAVERICKS", 1610612743: "NUGGETS", 1610612744: "WARRIORS",
    1610612745: "ROCKETS", 1610612746: "CLIPPERS", 1610612747: "LAKERS", 1610612748: "HEAT",
    1610612749: "BUCKS", 1610612750: "TIMBERWOLVES", 1610612751: "NETS", 1610612752: "KNICKS",
    1610612753: "MAGIC", 1610612754: "PACERS", 1610612755: "76ERS", 1610612756: "SUNS",
    1610612757: "TRAIL BLAZERS", 1610612758: "KINGS", 1610612759: "SPURS", 1610612760: "THUNDER",
    1610612761: "RAPTORS", 1610612762: "JAZZ", 1610612763: "GRIZZLIES", 1610612764: "WIZARDS",
    1610612765: "PISTONS", 1610612766: "HORNETS",
}


def play_order(game):
    """Clock order. actionNumber and actionId alone are not always play order."""
    horn = (game.actionType.eq("period") & game.subType.eq("end")).to_numpy()
    keys = (game.actionId, game.actionNumber, horn, -game.sec_left, game.period)
    return game.iloc[np.lexsort(keys)].reset_index(drop=True)


def fill_side(game):
    """Heave rows (and some team rows) have no team id, only 'SPURS Heave' in the text."""
    home = NICKNAME[game.home_team_id.iloc[0]]
    away = NICKNAME[game.away_team_id.iloc[0]]
    text = game.description.fillna("").str.upper()
    side = game.side.astype(object).to_numpy().copy()
    blank = side == ""
    side[blank & text.str.startswith(home).to_numpy()] = "h"
    side[blank & text.str.startswith(away).to_numpy()] = "v"
    return side.tolist()


def label_game(game):
    """Return (possessions, events) for one game."""
    game = play_order(game)
    side = fill_side(game)
    action, sub = game.actionType.tolist(), game.subType.fillna("").tolist()
    period, sec = game.period.tolist(), game.sec_left.tolist()
    made, reb_type, n = game.ft_made.tolist(), game.reb_type.tolist(), len(game)
    rows, and_ones = [], set()
    offense = shooter = started = None  # started: seconds left when this possession began
    live, first = False, 0

    def close(i, team, how):
        nonlocal offense, shooter, started, live, first
        short = started is not None and started <= SHORT and how not in ("make", "ft")
        rows.append((period[i], team, how, first, i, started, sec[i], not short))
        offense, shooter, started, live, first = OTHER[team], None, sec[i], False, i + 1

    def and_one_ahead(i):
        for j in range(i + 1, n):
            if period[j] != period[i] or sec[i] - sec[j] > AND_ONE_WINDOW or action[j] in LIVE:
                return None
            if action[j] == "Free Throw" and side[j] == side[i] and sub[j] == "Free Throw 1 of 1":
                return j
        return None

    for i in range(n):
        a, team = action[i], side[i]
        if a == "period":
            if sub[i] == "end":
                if offense and (live or (started is not None and started > SHORT)):
                    close(i, offense, "period_end")
                offense = shooter = started = None
                live = False
        elif a in QUIET or not team:
            continue
        elif a == "Made Shot":
            offense, live = team, True
            free_throw = and_one_ahead(i)
            if free_throw is None:
                close(i, team, "make")
            else:
                and_ones.add(free_throw)
        elif a in ("Missed Shot", "Heave"):
            offense, live, shooter = team, True, team
        elif a == "Turnover":
            close(i, team, "tov")
        elif a == "Free Throw":
            number = sub[i].removeprefix("Free Throw ").split(" of ")
            if any(k in sub[i] for k in KEEPS_BALL) or len(number) != 2:
                continue
            offense, live = team, True
            if number[0] != number[1] or (sub[i] == "Free Throw 1 of 1" and i not in and_ones):
                continue
            if made[i]:
                close(i, team, "ft")
            else:
                shooter = team
        elif a == "Rebound" and shooter and reb_type[i] != "dead":
            if team != shooter:
                close(i, shooter, "dreb")
            else:
                offense, live, shooter = team, True, None

    out = pd.DataFrame(rows, columns=["period", "offense", "end", "first", "last",
                                      "start_sec", "end_sec", "counts"])
    out.insert(0, "gameId", game.gameId.iloc[0])
    out.insert(1, "possession_id", range(1, len(out) + 1))
    first_of_period = out.period.ne(out.period.shift())
    out.loc[first_of_period, "start_sec"] = np.where(out.period[first_of_period] <= 4, 720.0, 300.0)
    ids = np.searchsorted(out["last"], np.arange(n)).clip(max=len(out) - 1)  # trailing horn rows
    events = pd.DataFrame({"gameId": game.gameId, "actionId": game.actionId,
                           "possession_id": out.possession_id.to_numpy()[ids],
                           "offense": out.offense.to_numpy()[ids]})
    points = game.pts.groupby(ids).sum()
    out["points"] = points.reindex(range(len(out)), fill_value=0).to_numpy()
    return out.drop(columns=["first", "last"]), events


def main(source, out_dir):
    d = pd.read_parquet(source)
    parts = [label_game(game) for _, game in d.groupby("gameId", sort=True)]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    possessions = pd.concat([p for p, _ in parts], ignore_index=True)
    events = pd.concat([e for _, e in parts], ignore_index=True)
    possessions.to_parquet(out_dir / "possessions.parquet", index=False)
    events.to_parquet(out_dir / "event_possessions.parquet", index=False)
    per_team = possessions[possessions.counts].groupby(["gameId", "offense"]).size()
    print(f"{possessions.gameId.nunique()} games, {per_team.mean():.2f} possessions per team")


if __name__ == "__main__":
    main(*sys.argv[1:3])
