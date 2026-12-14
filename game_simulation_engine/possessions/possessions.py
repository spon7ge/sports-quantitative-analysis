import numpy as np
import pandas as pd

class Possessions:
    def __init__(self, season, season_type="Regular Season", half_life=10, sd=4.5, seed=None):
        self.half_life = half_life
        self.sd = sd
        self.rng = np.random.default_rng(seed)
        self.logs = self._fetch_logs(season, season_type)

    @staticmethod
    def _fetch_logs(season, season_type):
        """One row per team-game: abbreviation, date, and pace. Pace comes from the gamelogs."""
        from game_simulation_engine.data.loaders import load_playerlogs

        logs = load_playerlogs()
        logs = logs[logs["season_year"].eq(season)]
        if season_type and "season_type" in logs.columns:
            matched = logs[logs["season_type"].astype(str).str.casefold().eq(season_type.casefold())]
            if not matched.empty:
                logs = matched
        games = (
            logs.assign(GAME_DATE=pd.to_datetime(logs["game_date"]))
            .groupby(["game_id", "team_abbreviation"], as_index=False)
            .agg(GAME_DATE=("GAME_DATE", "min"), PACE=("pace", "mean"))
            .rename(columns={"team_abbreviation": "TEAM_ABBREVIATION"})
        )
        return games.sort_values("GAME_DATE")
    
    def _games(self, before):
        """GAmes playeed before a given date, so past games can be simulated without leakage."""
        if before is None:
            return self.logs
        return self.logs[self.logs["GAME_DATE"] < before]
    
    def league_pace(self, before=None):
        """Average pace of all games played before a given date."""
        games = self._games(before)
        return games["PACE"].mean()
    
    def team_pace(self, team, before=None):
        """Recent pace for one team before a given date. Later games count more."""
        games = self._games(before)
        pace = games.loc[games["TEAM_ABBREVIATION"].eq(team)].sort_values("GAME_DATE")["PACE"]
        if pace.empty:
            raise ValueError(f"No games found for team {team}")
        return float(pace.ewm(halflife=self.half_life).mean().iloc[-1])
    
    def expected(self, team_a, team_b, before=None):
        """Expected pace for a game: the two team paces scaled by the league pace."""
        pace_a = self.team_pace(team_a, before)
        pace_b = self.team_pace(team_b, before)
        return (pace_a * pace_b) / self.league_pace(before)
    
    def sample(self, team_a, team_b, before=None):
        """Random possession count for one simulated game. """
        return int(round(self.rng.normal(self.expected(team_a, team_b, before), self.sd)))
