import numpy as np
import pandas as pd


class Possessions:
    def __init__(
        self,
        season,
        season_type="Regular Season",
        half_life=10,
        sd=4.0,
        prior_games=5,
        prior_minutes=100,
        seed=None,
    ):
        """prior_games: league-pace pseudo-games blended into each team's pace.

        The value had the lowest walk-forward MAE in 2024-25 and 2025-26.
        prior_minutes: pseudo-minutes at a zero pace delta blended into each
        player's on-court pace minus team pace. 100 is the shrinkage used by
        the roster term in expected().
        sd is the pace noise until backtest() replaces it. 4 is about the
        2026-27 residual, 3.78 possessions on 353 games through 2026-12-14.
        Pace is possessions per 48 minutes, so a regulation game is one pace and
        overtime is added separately (see sample).
        """
        if not np.isfinite(prior_games) or prior_games < 0:
            raise ValueError("prior_games must be a finite nonnegative number")
        if not np.isfinite(prior_minutes) or prior_minutes < 0:
            raise ValueError("prior_minutes must be a finite nonnegative number")
        self.half_life = half_life
        self.prior_games = prior_games
        self.prior_minutes = prior_minutes
        self.sd = sd
        self.rng = np.random.default_rng(seed)
        players = self._fetch_players(season, season_type)
        self.players = players
        self.logs = self._team_games(players)

    @staticmethod
    def _fetch_players(season, season_type):
        """One row per player-game: id, team, date, minutes, and on-court pace."""
        from game_simulation_engine.data.loaders import load_playerlogs

        logs = load_playerlogs()
        logs = logs[logs["season_year"].eq(season)]
        if season_type and "season_type" in logs.columns:
            matched = logs[logs["season_type"].astype(str).str.casefold().eq(season_type.casefold())]
            if not matched.empty:
                logs = matched
        return pd.DataFrame(
            {
                "player_id": logs["player_id"],
                "game_id": logs["game_id"],
                "TEAM_ABBREVIATION": logs["team_abbreviation"],
                "GAME_DATE": pd.to_datetime(logs["game_date"]),
                "MIN": pd.to_numeric(logs["min"], errors="raise").clip(lower=0),
                "PACE": pd.to_numeric(logs["pace"], errors="raise"),
            }
        )

    @staticmethod
    def _team_games(players):
        """One row per team-game: abbreviation, date, and pace.

        Team pace is the minutes-weighted mean of player pace, because a player
        with seconds on the floor can report a pace in the hundreds or thousands.
        """
        games = (
            players.assign(PACE_MIN=players["PACE"] * players["MIN"])
            .groupby(["game_id", "TEAM_ABBREVIATION"], as_index=False)
            .agg(GAME_DATE=("GAME_DATE", "min"), MIN=("MIN", "sum"), PACE_MIN=("PACE_MIN", "sum"))
        )
        if not games["MIN"].gt(0).all():
            raise ValueError("every team-game needs positive minutes to weight pace")
        games["PACE"] = games["PACE_MIN"] / games["MIN"]
        return games.drop(columns=["MIN", "PACE_MIN"]).sort_values("GAME_DATE")

    def _games(self, before):
        """Games played before a given date, so past games can be simulated without leakage."""
        if before is None:
            return self.logs
        return self.logs[self.logs["GAME_DATE"] < before]

    def league_pace(self, before=None):
        """Average pace of all games played before a given date."""
        return self._games(before)["PACE"].mean()

    def team_pace(self, team, before=None):
        """Recent pace for one team before a given date. Later games count more.

        With n games played, the team's pace gets weight n / (n + prior_games)
        and league pace gets the rest, so early-season paces lean on the league.
        """
        games = self._games(before)
        pace = games.loc[games["TEAM_ABBREVIATION"].eq(team)].sort_values("GAME_DATE")["PACE"]
        if pace.empty:
            raise ValueError(f"No games found for team {team}")
        recent = float(pace.ewm(halflife=self.half_life).mean().iloc[-1])
        weight = len(pace) / (len(pace) + self.prior_games)
        return weight * recent + (1 - weight) * float(games["PACE"].mean())

    def player_deltas(self, before=None):
        """On-court pace minus that game's team pace, weighted by minutes played.

        Season-to-date, not the team-pace half-life. prior_minutes pseudo-minutes
        at a zero delta pull low-minute players toward no roster effect.
        """
        players = self.players if before is None else self.players[self.players["GAME_DATE"] < before]
        players = players.loc[
            players["MIN"].gt(0),
            ["player_id", "game_id", "TEAM_ABBREVIATION", "MIN", "PACE"],
        ]
        if players.empty:
            return pd.Series(dtype=float)
        team_pace = self.logs[["game_id", "TEAM_ABBREVIATION", "PACE"]].rename(
            columns={"PACE": "TEAM_PACE"}
        )
        played = players.merge(team_pace, on=["game_id", "TEAM_ABBREVIATION"], how="inner")
        if played.empty:
            return pd.Series(dtype=float)
        weighted = played["MIN"] * (played["PACE"] - played["TEAM_PACE"])
        totals = (
            played.assign(_weighted=weighted)
            .groupby("player_id", sort=False)
            .agg(minutes=("MIN", "sum"), weighted=("_weighted", "sum"))
        )
        return totals["weighted"] / (totals["minutes"] + self.prior_minutes)

    def roster_adjustment(self, minutes, before=None):
        """Pace added to one team: projected minutes times each player's pace delta.

        A player with no history counts as a zero delta, so they dilute the
        players who do. Unknown teammates therefore pull the adjustment toward 0.
        """
        minutes = pd.Series(minutes, dtype=float)
        values = minutes.to_numpy()
        if (
            minutes.empty
            or not np.isfinite(values).all()
            or (values < 0).any()
            or float(minutes.sum()) <= 0
        ):
            raise ValueError(
                "minutes must be finite, nonnegative, and sum to a positive number"
            )
        minutes = self._index_by_player_id(minutes)
        deltas = self._index_by_player_id(self.player_deltas(before))
        deltas = deltas.reindex(minutes.index).fillna(0.0)
        return float((deltas * minutes).sum() / minutes.sum())

    @staticmethod
    def _index_by_player_id(series):
        """Match roster ids to gamelog ids when one side is int and the other int64."""
        index = pd.to_numeric(series.index, errors="coerce")
        if len(series) and index.notna().all():
            series = series.copy()
            series.index = index.astype("int64")
        return series

    def expected(self, team_a, team_b, before=None, minutes_a=None, minutes_b=None):
        """Expected pace for a game: the two team paces scaled by the league pace.

        minutes_a and minutes_b are minutes indexed by player_id. Each team's
        pace shifts by its roster adjustment. Leave them out for team history alone.
        """
        pace_a = self.team_pace(team_a, before)
        pace_b = self.team_pace(team_b, before)
        if minutes_a is not None:
            pace_a += self.roster_adjustment(minutes_a, before)
        if minutes_b is not None:
            pace_b += self.roster_adjustment(minutes_b, before)
        return pace_a * pace_b / self.league_pace(before)

    def sample(self, team_a, team_b, before=None):
        """Random possession count for one simulated 48-minute game, shared by both teams."""
        pace = self.expected(team_a, team_b, before)
        return int(round(self.rng.normal(pace, self.sd)))

    def _minutes_in_game(self, game_id, team):
        """Minutes by player_id for one team-game, or None when that game has no player rows."""
        side = self.players[
            self.players["game_id"].eq(game_id) & self.players["TEAM_ABBREVIATION"].eq(team)
        ]
        if side.empty:
            return None
        return side.groupby("player_id")["MIN"].sum()

    def backtest(self, roster=False):
        """Score each game with only earlier games, then set sd from those errors.

        Actual pace is the mean of the two teams' gamelog pace. Predicted pace is
        ``expected`` using games strictly before that date. The first games of a
        team are skipped. ``sd`` becomes the sample standard deviation of
        actual minus predicted, which is the noise ``sample`` uses.

        roster=True scores each game with the minutes those players actually
        played. A game with no player rows stays on team pace. That path
        reports the error and leaves ``sd`` alone, so a roster check does not
        replace the noise ``sample`` uses.
        """
        required = {"game_id", "TEAM_ABBREVIATION", "GAME_DATE", "PACE"}
        missing = required - set(self.logs.columns)
        if missing:
            raise ValueError(f"logs missing columns: {sorted(missing)}")

        residuals = []
        for game_id, game in self.logs.groupby("game_id", sort=False):
            if len(game) != 2 or game["GAME_DATE"].nunique() != 1:
                raise ValueError(f"{game_id} must be two team rows on one date")
            date = game["GAME_DATE"].iloc[0]
            teams = game["TEAM_ABBREVIATION"].tolist()
            if not set(teams).issubset(set(self._games(date)["TEAM_ABBREVIATION"])):
                continue
            minutes = {}
            if roster:
                for name, team in (("minutes_a", teams[0]), ("minutes_b", teams[1])):
                    played = self._minutes_in_game(game_id, team)
                    if played is not None:
                        minutes[name] = played
            predicted = self.expected(teams[0], teams[1], date, **minutes)
            if not np.isfinite(predicted):
                continue
            residuals.append(float(game["PACE"].mean()) - float(predicted))

        if len(residuals) < 2:
            raise ValueError("need at least two scored games to estimate pace noise")
        errors = np.asarray(residuals, dtype=float)
        residual_sd = float(np.std(errors, ddof=1))
        if not np.isfinite(residual_sd):
            raise ValueError("residual standard deviation is not finite")
        if not roster:
            self.sd = residual_sd
        return {"n_games": len(errors), "mae": float(np.mean(np.abs(errors))), "residual_sd": residual_sd}