"""Rotation layer: turns raw minute predictions into a 240-minute team rotation."""

import warnings

import pandas as pd
from game_simulation_engine.data.loaders_helpers import current_nba_season
from game_simulation_engine.minutes import rotations_helper as h


class Rotations:
    def __init__(
        self,
        team_abbr,
        predictions,
        logs,
        stints,
        as_of=None,
        n_games=15,
        season=None,
        cap_window=20,
        cap_percentile=95,
        cap_cushion_at_min_games=5.0,
        cap_cushion_at_window=1.0,
        cap_min_games=5,
    ):
        """predictions: {player_id: minutes}. logs: load_playerlogs().
        stints: h.load_built_stints() or h.build_stints().
        as_of: game date; only games before it are used.
        cap_* settings bound each player's minutes by his recent distribution."""
        logs = logs.copy()
        # load_playerlogs leaves game_date as text.
        logs["game_date"] = pd.to_datetime(logs["game_date"])
        if as_of is not None:
            logs = logs[logs["game_date"] < pd.Timestamp(as_of)]
        team = logs[logs["team_abbreviation"] == team_abbr]
        if team.empty:
            raise ValueError(f"No games for {team_abbr}")
        self.team_abbr, self.team_id = team_abbr, int(team["team_id"].iloc[0])
        self.predictions, self.as_of = predictions, as_of
        self.n_games = n_games
        self.season = current_nba_season() if season is None else season
        self.cap_window = cap_window
        self.cap_percentile = cap_percentile
        self.cap_cushion_at_min_games = cap_cushion_at_min_games
        self.cap_cushion_at_window = cap_cushion_at_window
        self.cap_min_games = cap_min_games
        self.logs, self.team_logs = logs, team
        dates = team.drop_duplicates("game_id").sort_values(
            "game_date", ascending=False
        )
        self.game_ids = list(dates["game_id"])
        self.stints = stints[
            (stints["team_id"] == self.team_id) & stints["game_id"].isin(self.game_ids)
        ]

    def load_players(self, news, roster=None):
        """news: h.load_rotowire(). roster defaults to the live nba_api roster.

        load_teams_active_roster rows (player_name, team_id for the whole league)
        are filtered to this team. A one-team roster may use name and omit team_id.
        """
        if roster is None:
            roster = h.fetch_roster(self.team_id, self.season)
        players = roster.copy()
        if "name" not in players.columns:
            if "player_name" not in players.columns:
                raise ValueError("roster needs a name or player_name column")
            players = players.rename(columns={"player_name": "name"})
        if "player_id" not in players.columns:
            raise ValueError("roster needs a player_id column")
        if "team_id" in players.columns:
            players = players[
                pd.to_numeric(players["team_id"], errors="coerce") == self.team_id
            ]
        if players.empty:
            raise ValueError(f"No roster rows for {self.team_abbr}")
        key = players["name"].map(h.norm_name)
        for col, group in [
            ("starter", "starters"),
            ("out", "out"),
            ("questionable", "questionable"),
        ]:
            players[col] = key.isin(news[group])
        missing = news["starters"] - set(key)
        if missing:
            raise ValueError(f"Starters not found on roster: {sorted(missing)}")
        missing_out = news["out"] - set(key)
        if missing_out:
            raise ValueError(f"Out players not found on roster: {sorted(missing_out)}")
        unmatched = news["questionable"] - set(key)
        if unmatched:
            warnings.warn(f"Names not matched to roster: {sorted(unmatched)}")
        return players.set_index("player_id")

    def project(self, news, roster=None, use_lineups=False, redistribute=True):
        """redistribute: hand out players' minutes to teammates by position.

        Pass False when the predictions were made without the out players. The
        model then already ranks teammates as if they were gone, and adding
        their old minutes on top counts the absence twice.
        """
        players = self.load_players(news, roster)
        size, profile = h.rotation_profile(self.team_logs, self.n_games)

        df = players.join(profile)
        df["rot_rate"] = df["rot_rate"].fillna(0.0)
        model = pd.Series(self.predictions, dtype=float).reindex(df.index)
        df["model_min"] = model.fillna(df["recent_min"]).fillna(0.0)
        df["min_cap"] = h.player_minutes_caps(
            self.team_logs,
            window=self.cap_window,
            percentile=self.cap_percentile,
            cushion_at_min_games=self.cap_cushion_at_min_games,
            cushion_at_window=self.cap_cushion_at_window,
            min_games=self.cap_min_games,
        ).reindex(df.index)
        if redistribute:
            # Out minutes move to the same position before anyone is dropped.
            df["model_min"] = h.redistribute_vacated(
                df["model_min"],
                self._position_groups(df.index),
                df["out"],
                caps=df["min_cap"],
            )
        df = df.loc[~df["out"]].copy()

        recent = self.stints[self.stints["game_id"].isin(self.game_ids[: self.n_games])]
        nudges = h.lineup_nudges(recent) if use_lineups else {}
        df["nudge"] = pd.Series(nudges, dtype=float).reindex(df.index).fillna(0.0)

        rotation = self._pick_rotation(df, size)
        base = (df.loc[rotation, "model_min"] + df.loc[rotation, "nudge"]).clip(lower=1)
        caps = df.loc[rotation, "min_cap"]
        base = base.where(caps.isna(), base.clip(upper=caps))
        df["proj_min"] = 0.0
        df.loc[rotation, "proj_min"] = h.scale_to_total(base, caps=caps)
        df["lineup_status"] = "confirmed" if news.get("confirmed") else "projected"
        df["news_time"] = news.get("fetched_at")
        return df.sort_values(["proj_min", "model_min"], ascending=False)

    def _position_groups(self, player_ids):
        """Latest listed position for each player, from games already played."""
        if "pos" not in self.team_logs.columns:
            return pd.Series(pd.NA, index=player_ids, dtype="object")
        latest = (
            self.team_logs.sort_values("game_date")
            .groupby("player_id", sort=False)
            .tail(1)
        )
        pos = latest.set_index("player_id")["pos"].reindex(player_ids)
        return h.position_group(pos)

    def _pick_rotation(self, df, size):
        """Starters first, then regulars or model-favored players; fill to `size`."""
        eligible = df[df["starter"] | (df["rot_rate"] >= 0.3) | (df["model_min"] >= 15)]
        chosen = list(
            eligible.sort_values(["starter", "model_min"], ascending=False).index[:size]
        )
        if len(chosen) < size:  # regulars are out: promote the next men up
            rest = df.drop(chosen).sort_values(
                ["model_min", "rot_rate"], ascending=False
            )
            for pid in rest.index[: size - len(chosen)]:
                chosen.append(pid)
                if df.at[pid, "model_min"] < 1:
                    df.at[pid, "model_min"] = 8.0
        return chosen
