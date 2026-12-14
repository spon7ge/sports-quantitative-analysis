import unicodedata

import numpy as np
import pandas as pd
from game_simulation_engine.data.loaders import load_rotowire_starters
from game_simulation_engine.minutes.rotations_helper import position_group

_TEAM_ALIASES = {
    "PHO": "PHX",
    "GS": "GSW",
    "SA": "SAS",
    "NO": "NOP",
    "NY": "NYK",
    "UTAH": "UTA",
    "WSH": "WAS",
    "CHA": "CHO",
}
_START_SLOT = {
    "PG": "G",
    "SG": "G",
    "G": "G",
    "SF": "F",
    "PF": "F",
    "F": "F",
    "C": "C",
}
_NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


class MinuteFeaturesBuilder:
    def __init__(self, playerlogs: pd.DataFrame):
        self.spans = [5, 10, 20]
        self.playerlogs = playerlogs

    def starting(self):
        """1 if this game's start_position is G, F, or C. Empty is 0."""
        position = self.playerlogs["start_position"].str.strip()
        return position.isin(["G", "F", "C"]).astype(int)

    def start_rate_last_10(self):
        """Share of each player's previous 10 games that they started."""
        ordered = self.playerlogs.sort_values(["player_id", "game_date"])
        ordered["starting"] = self.starting()
        return ordered.groupby("player_id")["starting"].transform(
            lambda started: started.shift(1).rolling(10, min_periods=1).mean()
        )

    def ewm_rolling_mean(self, span):
        """One player at a time, in game order."""
        ordered = self.playerlogs.sort_values(["player_id", "game_date"])
        return ordered.groupby("player_id")["min"].transform(
            lambda min: min.shift(1).ewm(span=span).mean()
        )

    def last_5_average(self):
        """Average each player's minutes over their previous five games."""
        ordered = self.playerlogs.sort_values(["player_id", "game_date"])
        return ordered.groupby("player_id")["min"].transform(
            lambda min: min.shift(1).rolling(5, min_periods=1).mean()
        )

    def season_average(self):
        """One player at a time, games so far this season. Current game is left out."""
        ordered = self.playerlogs.sort_values(["player_id", "game_date"])
        return ordered.groupby(["player_id", "season_year"])["min"].transform(
            lambda min: min.shift(1).expanding().mean()
        )

    def standard_deviation_season_average(self):
        """Player minute deviation this season, excluding the current game."""
        ordered = self.playerlogs.sort_values(["player_id", "game_date"])
        return ordered.groupby(["player_id", "season_year"])["min"].transform(
            lambda min: min.shift(1).expanding().std()
        )

    def share_of_team_minutes_last_10(self):
        """Player share of team minutes over the previous 10 games."""
        ordered = self.playerlogs.sort_values(["player_id", "game_date"])
        # Sum of every teammate's minutes. Regulation is 240. Overtime is more.
        ordered["team_minutes"] = ordered.groupby(["game_id", "team_id"])[
            "min"
        ].transform("sum")
        ordered["share"] = ordered["min"] / ordered["team_minutes"]
        return ordered.groupby("player_id")["share"].transform(
            lambda share: share.shift(1).rolling(10, min_periods=1).mean()
        )

    def minutes_rank_by_team_last_10(self):
        """Rank teammates by minutes over their previous 10 games."""
        ordered = self.playerlogs.sort_values(["player_id", "game_date"])
        ordered["min_last_10"] = ordered.groupby("player_id")["min"].transform(
            lambda minutes: minutes.shift(1).rolling(10, min_periods=1).mean()
        )
        return ordered.groupby(["team_id", "game_id"])["min_last_10"].rank(
            ascending=False, method="min"
        )

    def game_environment(self):
        """Back-to-back games, days since last game, and home/away."""
        ordered = self.playerlogs.sort_values(["player_id", "game_date"])
        game_date = pd.to_datetime(ordered["game_date"])
        days = (
            game_date.groupby([ordered["player_id"], ordered["season_year"]])
            .diff()
            .dt.days
        )
        # "vs." is home. "@" is away.
        is_home = ordered["matchup"].str.contains("vs.", regex=False).astype(int)
        return pd.DataFrame(
            {
                "is_back_to_back": days.eq(1).astype(int),
                "days_since_last_game": days,
                "is_home": is_home,
            }
        )

    def coach_rotation_last_10(self):
        """Average rotation size over the team's previous 10 games."""
        ordered = self.playerlogs.sort_values(["team_id", "game_date", "game_id"])
        ordered["played"] = ordered["min"].gt(0).astype(int)
        ordered["rotation"] = ordered.groupby(["team_id", "game_id"])[
            "played"
        ].transform("sum")

        # One row per team-game, so the average is over games and not player rows.
        games = ordered.drop_duplicates(["team_id", "game_id"])
        games["rotation_last_10"] = games.groupby(["team_id", "season_year"])[
            "rotation"
        ].transform(lambda size: size.shift(1).rolling(10, min_periods=1).mean())
        lookup = games.set_index(["team_id", "game_id"])["rotation_last_10"]
        return pd.Series(
            ordered.set_index(["team_id", "game_id"]).index.map(lookup),
            index=ordered.index,
        )

    def depth_rank_by_position(self):
        """Rank prior minutes within each team's broad position group."""
        ordered = self.playerlogs.sort_values(["player_id", "game_date"])
        ordered["min_last_10"] = ordered.groupby("player_id")["min"].transform(
            lambda minutes: minutes.shift(1).rolling(10, min_periods=1).mean()
        )
        ordered["position_group"] = position_group(ordered["pos"])
        return ordered.groupby(["team_id", "game_id", "position_group"])[
            "min_last_10"
        ].rank(ascending=False, method="min")

    def teammate_availability(self):
        """Minutes and count of same-position teammates missing from this game.

        A teammate counts when he played for this team in the previous 10 games
        this season and has no row tonight. His minutes are his average through
        the last game he played. Tonight's minutes are not included.
        """
        frame = self.playerlogs
        vacated_min = pd.Series(0.0, index=frame.index)
        vacated_n = pd.Series(0.0, index=frame.index)
        played = frame.loc[pd.to_numeric(frame["min"], errors="coerce").notna()].copy()
        if played.empty:
            return vacated_min, vacated_n

        played = played.sort_values(["player_id", "game_date", "game_id"])
        played["form"] = played.groupby("player_id", sort=False)["min"].transform(
            lambda minutes: minutes.rolling(10, min_periods=1).mean()
        )
        played["position_group"] = position_group(played["pos"])
        groups = position_group(frame["pos"])

        grouped = frame.groupby(["team_id", "season_year"], sort=False)
        for (team_id, season), team in grouped:
            order = (
                team.sort_values(["game_date", "game_id"])
                .drop_duplicates("game_id")["game_id"]
                .tolist()
            )
            history = played[
                played["team_id"].eq(team_id) & played["season_year"].eq(season)
            ].sort_values(["game_date", "game_id"])
            by_game = {}
            for row in history.itertuples(index=False):
                by_game.setdefault(row.game_id, {})[row.player_id] = (
                    row.form,
                    row.position_group,
                )
            present = {
                game_id: set(players["player_id"])
                for game_id, players in team.groupby("game_id", sort=False)
            }
            for i, game_id in enumerate(order):
                latest = {}
                for past_id in order[max(0, i - 10) : i]:
                    latest.update(by_game.get(past_id, {}))
                here = present[game_id]
                missing_min = {}
                missing_n = {}
                for player_id, (form, group) in latest.items():
                    if player_id in here or pd.isna(group) or pd.isna(form):
                        continue
                    missing_min[group] = missing_min.get(group, 0.0) + float(form)
                    missing_n[group] = missing_n.get(group, 0) + 1
                if not missing_min:
                    continue
                idx = team.index[team["game_id"].eq(game_id)]
                vacated_min.loc[idx] = groups.loc[idx].map(missing_min).fillna(0.0)
                vacated_n.loc[idx] = groups.loc[idx].map(missing_n).fillna(0.0)
        return vacated_min, vacated_n

    def build(self):
        """Build all features at once."""
        features = self.playerlogs.copy()
        features["starting"] = self.starting()
        features["start_rate_last_10"] = self.start_rate_last_10()
        for span in self.spans:
            features[f"min_ewm_{span}"] = self.ewm_rolling_mean(span)
        features["min_last_5"] = self.last_5_average()
        features["season_average"] = self.season_average()
        features["standard_deviation_season_average"] = (
            self.standard_deviation_season_average()
        )
        features["share_of_team_minutes_last_10"] = self.share_of_team_minutes_last_10()
        features["minutes_rank_by_team_last_10"] = self.minutes_rank_by_team_last_10()
        environment = self.game_environment()
        features[environment.columns] = environment
        features["coach_rotation_last_10"] = self.coach_rotation_last_10()
        features["depth_rank_by_position"] = self.depth_rank_by_position()
        vacated_min, vacated_n = self.teammate_availability()
        features["vacated_min_same_position"] = vacated_min
        features["n_out_same_position"] = vacated_n
        return features


#########################################################################################################################################


def _name_key(name):
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(
        character for character in text if not unicodedata.combining(character)
    )
    tokens = text.lower().replace(".", "").replace("'", "").split()
    while len(tokens) > 1 and tokens[-1] in _NAME_SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


def _normalize_team(value):
    if value is None or pd.isna(value):
        return None
    text = str(value).strip().upper()
    if text == "":
        return None
    return _TEAM_ALIASES.get(text, text)


def _start_slot(position):
    """Map a Rotowire position to its box-score letter."""
    if position is None or pd.isna(position):
        return "G"
    return _START_SLOT.get(str(position).strip().upper(), "G")


def _latest_names(history):
    ordered = history.assign(_date=pd.to_datetime(history["game_date"])).sort_values(
        "_date"
    )
    latest = ordered.groupby("player_id", sort=False).tail(1)
    return dict(zip(latest["player_id"].astype(int), latest["player_name"]))


def _team_abbreviations(history):
    ordered = history.assign(_date=pd.to_datetime(history["game_date"])).sort_values(
        "_date"
    )
    latest = ordered.groupby("team_id", sort=False).tail(1)
    return dict(zip(latest["team_id"].astype(int), latest["team_abbreviation"]))


def _starter_slots(starters):
    slots: dict[str, dict[str, str]] = {}
    for team, name, position in zip(
        starters["team"], starters["player_name"], starters["position"]
    ):
        key = _normalize_team(team)
        if key is None:
            continue
        slots.setdefault(key, {})[_name_key(name)] = _start_slot(position)
    return slots


def _blank(series):
    text = series.astype("string").str.strip()
    return series.isna() | text.isna() | text.eq("")


def _label_start_positions(history, tonight, starters):
    """Label players on their team's Rotowire five as G, F, or C."""
    labeled = tonight.copy()
    names = labeled["player_id"].astype(int).map(_latest_names(history))
    if "player_name" in labeled.columns:
        names = labeled["player_name"].where(~_blank(labeled["player_name"]), names)
    missing = labeled.loc[_blank(names), "player_id"]
    if len(missing):
        ids = ", ".join(str(player_id) for player_id in missing.tolist())
        raise ValueError(f"no player name in history for player_id {ids}")

    if "team_abbreviation" in labeled.columns:
        teams = labeled["team_abbreviation"].where(
            ~_blank(labeled["team_abbreviation"])
        )
    else:
        teams = pd.Series(pd.NA, index=labeled.index, dtype="string")
    teams = teams.fillna(
        labeled["team_id"].astype(int).map(_team_abbreviations(history))
    )
    teams = teams.map(_normalize_team)
    posted = _starter_slots(starters)
    unposted = sorted(
        {
            team if team is not None else "unknown"
            for team in teams
            if team not in posted
        }
    )
    if unposted:
        raise ValueError(f"no Rotowire starting five for {', '.join(unposted)}")

    labeled["start_position"] = [
        posted[team].get(_name_key(name), "") for team, name in zip(teams, names)
    ]
    return labeled


def build_live_features(history, tonight, starters=None):
    """Label starts from Rotowire, then build tonight's features.

    `tonight` is one row per player expected to play. A name on that team's five
    becomes G, F, or C. Anyone else on a posted team is blank, so `starting()` is 0.
    Omit `starters` to read the latest lineup snapshot."""
    if starters is None:
        starters = load_rotowire_starters()
    labeled = _label_start_positions(history, tonight, starters)
    combined = pd.concat([history, labeled.assign(min=np.nan)], ignore_index=True)
    features = MinuteFeaturesBuilder(combined).build()
    return features.iloc[len(history) :]
