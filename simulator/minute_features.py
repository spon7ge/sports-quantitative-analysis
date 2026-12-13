import unicodedata

import numpy as np
import pandas as pd

from simulator.data.loaders import load_rotowire_starters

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
        """One player at a time, the share of their previous 10 games that they started."""
        ordered = self.playerlogs.sort_values(["player_id", "game_date"])
        ordered["starting"] = self.starting()
        return ordered.groupby("player_id")["starting"].transform(
            lambda started: started.shift(1).rolling(10, min_periods=1).mean())

    def ewm_rolling_mean(self, span):
        """One player at a time, in game order."""
        ordered = self.playerlogs.sort_values(["player_id", "game_date"])
        return ordered.groupby("player_id")["min"].transform(
            lambda min: min.shift(1).ewm(span=span).mean())
    
    def last_5_average(self):
        """One player at a time, the plain average of their previous 5 games. The baseline the model must beat."""
        ordered = self.playerlogs.sort_values(["player_id", "game_date"])
        return ordered.groupby("player_id")["min"].transform(
            lambda min: min.shift(1).rolling(5, min_periods=1).mean())

    def season_average(self):
        """One player at a time, games so far this season. Current game is left out."""
        ordered = self.playerlogs.sort_values(["player_id", "game_date"])
        return ordered.groupby(["player_id", "season_year"])["min"].transform(
            lambda min: min.shift(1).expanding().mean())
    
    def standard_deviation_season_average(self):
        """One player at a time, the standard deviation of their minutes over the season so far. Current game is left out."""
        ordered = self.playerlogs.sort_values(["player_id", "game_date"])
        return ordered.groupby(["player_id", "season_year"])["min"].transform(
            lambda min: min.shift(1).expanding().std())
    
    def share_of_team_minutes_last_10(self):
        """One player at a time, their share of the team's minutes over the previous 10 games."""
        ordered = self.playerlogs.sort_values(["player_id", "game_date"])
        # Sum of every teammate's minutes. Regulation is 240. Overtime is more.
        ordered["team_minutes"] = ordered.groupby(["game_id", "team_id"])["min"].transform("sum")
        ordered["share"] = ordered["min"] / ordered["team_minutes"]
        return ordered.groupby("player_id")["share"].transform(
            lambda share: share.shift(1).rolling(10, min_periods=1).mean())
    
    def minutes_rank_by_team_last_10(self):
        """One player at a time, their rank by minutes among their teammates over the previous 10 games. 1 is the most minutes."""
        ordered = self.playerlogs.sort_values(["player_id", "game_date"])
        ordered["min_last_10"] = ordered.groupby("player_id")["min"].transform(
            lambda minutes: minutes.shift(1).rolling(10, min_periods=1).mean()
        )
        return ordered.groupby(["team_id", "game_id"])["min_last_10"].rank(
            ascending=False, method="min")
    
    def game_environment(self):
        """Back-to-back games, days since last game, and home/away."""
        ordered = self.playerlogs.sort_values(["player_id", "game_date"])
        game_date = pd.to_datetime(ordered["game_date"])
        days = game_date.groupby(
            [ordered["player_id"], ordered["season_year"]]
        ).diff().dt.days
        # "vs." is home. "@" is away.
        is_home = ordered["matchup"].str.contains("vs.", regex=False).astype(int)
        return pd.DataFrame({
            "is_back_to_back": days.eq(1).astype(int),
            "days_since_last_game": days,
            "is_home": is_home})
    
    def coach_rotation_last_10(self):
        """Average number of players who got minutes over the team's previous 10 games."""
        ordered = self.playerlogs.sort_values(["team_id", "game_date", "game_id"])
        ordered["played"] = ordered["min"].gt(0).astype(int)
        ordered["rotation"] = ordered.groupby(["team_id", "game_id"])["played"].transform("sum")

        # One row per team-game, so the average is over games and not player rows.
        games = ordered.drop_duplicates(["team_id", "game_id"])
        games["rotation_last_10"] = games.groupby(["team_id", "season_year"])["rotation"].transform(
            lambda size: size.shift(1).rolling(10, min_periods=1).mean()
        )
        lookup = games.set_index(["team_id", "game_id"])["rotation_last_10"]
        return pd.Series(
            ordered.set_index(["team_id", "game_id"]).index.map(lookup),
            index=ordered.index)

    def depth_rank_by_position(self):
        """Rank by prior minutes among teammates in the same group. Guards are PG and SG, forwards are SF and PF, centers are C. 1 is the most minutes."""
        ordered = self.playerlogs.sort_values(["player_id", "game_date"])
        ordered["min_last_10"] = ordered.groupby("player_id")["min"].transform(
            lambda minutes: minutes.shift(1).rolling(10, min_periods=1).mean()
        )
        ordered["position_group"] = ordered["pos"].map({
            "PG": "guard",
            "SG": "guard",
            "SF": "forward",
            "PF": "forward",
            "C": "center",
        })
        return ordered.groupby(["team_id", "game_id", "position_group"])["min_last_10"].rank(
            ascending=False, method="min")

    def build(self):
        """Build all features at once."""
        features = self.playerlogs.copy()
        features["starting"] = self.starting()
        features["start_rate_last_10"] = self.start_rate_last_10()
        for span in self.spans:
            features[f"min_ewm_{span}"] = self.ewm_rolling_mean(span)
        features["min_last_5"] = self.last_5_average()
        features["season_average"] = self.season_average()
        features["standard_deviation_season_average"] = self.standard_deviation_season_average()
        features["share_of_team_minutes_last_10"] = self.share_of_team_minutes_last_10()
        features["minutes_rank_by_team_last_10"] = self.minutes_rank_by_team_last_10()
        environment = self.game_environment()
        features[environment.columns] = environment
        features["coach_rotation_last_10"] = self.coach_rotation_last_10()
        features["depth_rank_by_position"] = self.depth_rank_by_position()
        return features

#########################################################################################################################################

def _name_key(name):
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(character for character in text if not unicodedata.combining(character))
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
    """Box-score letter. Rotowire posts PG, SG, SF, PF, and C. A named starter with no letter still counts."""
    if position is None or pd.isna(position):
        return "G"
    return _START_SLOT.get(str(position).strip().upper(), "G")


def _latest_names(history):
    ordered = history.assign(_date=pd.to_datetime(history["game_date"])).sort_values("_date")
    latest = ordered.groupby("player_id", sort=False).tail(1)
    return dict(zip(latest["player_id"].astype(int), latest["player_name"]))


def _team_abbreviations(history):
    ordered = history.assign(_date=pd.to_datetime(history["game_date"])).sort_values("_date")
    latest = ordered.groupby("team_id", sort=False).tail(1)
    return dict(zip(latest["team_id"].astype(int), latest["team_abbreviation"]))


def _starter_slots(starters):
    slots = {}
    for team, name, position in zip(starters["team"], starters["player_name"], starters["position"]):
        key = _normalize_team(team)
        if key is None:
            continue
        slots.setdefault(key, {})[_name_key(name)] = _start_slot(position)
    return slots


def _blank(series):
    text = series.astype("string").str.strip()
    return series.isna() | text.isna() | text.eq("")


def _label_start_positions(history, tonight, starters):
    """G, F, or C when the player's name is on that team's Rotowire five. Blank otherwise."""
    labeled = tonight.copy()
    names = labeled["player_id"].astype(int).map(_latest_names(history))
    if "player_name" in labeled.columns:
        names = labeled["player_name"].where(~_blank(labeled["player_name"]), names)
    missing = labeled.loc[_blank(names), "player_id"]
    if len(missing):
        ids = ", ".join(str(player_id) for player_id in missing.tolist())
        raise ValueError(f"no player name in history for player_id {ids}")

    if "team_abbreviation" in labeled.columns:
        teams = labeled["team_abbreviation"].where(~_blank(labeled["team_abbreviation"]))
    else:
        teams = pd.Series(pd.NA, index=labeled.index, dtype="string")
    teams = teams.fillna(labeled["team_id"].astype(int).map(_team_abbreviations(history)))
    teams = teams.map(_normalize_team)
    posted = _starter_slots(starters)
    unposted = sorted({team if team is not None else "unknown" for team in teams if team not in posted})
    if unposted:
        raise ValueError(f"no Rotowire starting five for {', '.join(unposted)}")

    labeled["start_position"] = [
        posted[team].get(_name_key(name), "")
        for team, name in zip(teams, names)
    ]
    return labeled


def build_live_features(history, tonight, starters=None):
    """Label tonight's `start_position` from the Rotowire starting five, then build features.

    `tonight` is one row per player expected to play. A name on that team's five
    becomes G, F, or C. Anyone else on a posted team is blank, so `starting()` is 0.
    Omit `starters` to read the latest lineup snapshot."""
    if starters is None:
        starters = load_rotowire_starters()
    labeled = _label_start_positions(history, tonight, starters)
    combined = pd.concat([history, labeled.assign(min=np.nan)], ignore_index=True)
    features = MinuteFeaturesBuilder(combined).build()
    return features.iloc[len(history):]