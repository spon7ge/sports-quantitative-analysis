"""Price full-game NBA contracts from one matchup's Monte Carlo draws."""

from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from src.models.odds import american_to_implied_probability
from src.scrapers.arbitrage import (
    canonical_stat,
    canonical_team,
    parse_american,
    parse_line,
    player_key,
    quotes_from_payload,
)
from src.scrapers.snapshot_io import read_snapshot, snapshot_paths

_BOARD_FILES = {
    "pinnacle": ("_props", "_team"),
    "novig": ("_props", "_team"),
    "prophetx": ("_props", "_team"),
    "underdog": ("",),
    "prizepicks": ("",),
    "fanduel": ("",),
    "draftkings": ("",),
}
_ARCHIVE_TZ = ZoneInfo("America/Los_Angeles")  # Timezone of scraper filenames.
_PICKEM = {"prizepicks", "underdog"}
_STAT_COLUMNS = {
    "points": ("pts",),
    "rebounds": ("reb",),
    "assists": ("ast",),
    "three_pointers": ("fg3m",),
    "turnovers": ("tov",),
    "points_rebounds_assists": ("pts", "reb", "ast"),
    "points_rebounds": ("pts", "reb"),
    "points_assists": ("pts", "ast"),
    "rebounds_assists": ("reb", "ast"),
    "offensive_rebounds": ("oreb",),
    "defensive_rebounds": ("dreb",),
    "fg_attempted": ("fga",),
    "fg_made": ("fgm",),
    "3_pt_attempted": ("fg3a",),
    "free_throws_attempted": ("fta",),
    "free_throws_made": ("ftm",),
    "two_pointers_attempted": ("fga", "fg3a"),
    "two_pointers_made": ("fgm", "fg3m"),
}
_RESULT_COLUMNS = (
    "n_simulations",
    "p_win",
    "p_loss",
    "p_push",
    "p_void",
    "fair_probability",
    "fair_decimal",
    "fair_american",
)


class UnpriceableContract(ValueError):
    """The simulation or contract terms cannot support a price."""


class ContractPricingEngine:
    """Reuse the (players, games) outputs of one SimulateGame.run call."""

    def __init__(
        self,
        players: pd.DataFrame,
        games: pd.DataFrame,
        *,
        home: str,
        away: str,
        player_names: dict[int, str] | None = None,
    ):
        self._teams = {
            "home": canonical_team(home, "nba"),
            "away": canonical_team(away, "nba"),
        }
        if None in self._teams.values() or self._teams["home"] == self._teams["away"]:
            raise ValueError("home and away must be distinct NBA teams")
        if not {"sim", "home_pts", "away_pts"} <= set(games.columns) or games.empty:
            raise ValueError("games must have sim, home_pts and away_pts draws")
        self._scores = games.set_index("sim")[["home_pts", "away_pts"]].astype(float)
        if not self._scores.index.is_unique or self._scores.index.hasnans:
            raise ValueError("games must have one row per simulation")
        if (
            not np.isfinite(self._scores).to_numpy().all()
            or (self._scores["home_pts"] == self._scores["away_pts"]).any()
        ):
            raise ValueError(
                "games must have finite, untied final scores (including OT)"
            )
        if not players.empty and not {"sim", "player_id", "min"} <= set(
            players.columns
        ):
            raise ValueError("players must have sim, player_id and min columns")
        self._players = (
            {pid: group.set_index("sim") for pid, group in players.groupby("player_id")}
            if not players.empty
            else {}
        )
        self._name_ids: dict[str, set[int]] = {}
        for pid, name in (player_names or {}).items():
            if key := player_key(name):
                self._name_ids.setdefault(key, set()).add(pid)

    def price(
        self,
        market: str,
        side: str,
        line: float | None = None,
        *,
        team: str | None = None,
        player_id: int | None = None,
        stat: str | None = None,
    ) -> dict[str, int | float | None]:
        """Price one selection, including OT; sign spreads for the selected team.

        Equal lines push. Zero-minute player draws void. Fair odds use only
        win/loss draws, consistent with a stake refund on a push or void.
        """
        draws = self.settlement_draws(
            market, side, line, team=team, player_id=player_id, stat=stat
        )
        wins = int((draws == 1).sum())
        losses = int((draws == -1).sum())
        n = len(draws)
        decisions = wins + losses
        # Refunded draws don't contribute to the break-even payout.
        return {
            "n_simulations": n,
            "p_win": wins / n,
            "p_loss": losses / n,
            "p_push": int((draws == 0).sum()) / n,
            "p_void": int(np.isnan(draws).sum()) / n,
            "fair_probability": wins / decisions if decisions else None,
            "fair_decimal": decisions / wins if wins else (np.inf if losses else None),
            "fair_american": (
                round(100 * losses / wins if wins <= losses else -100 * wins / losses)
                if wins and losses
                else None
            ),
        }

    def settlement_draws(
        self,
        market: str,
        side: str,
        line: float | None = None,
        *,
        team: str | None = None,
        player_id: int | None = None,
        stat: str | None = None,
    ) -> np.ndarray:
        """Return win (+1), loss (-1), push (0), or void (NaN) in game-draw order."""
        if market not in {"moneyline", "spread", "total", "team_total", "player_prop"}:
            raise UnpriceableContract(f"unsupported market: {market}")
        if market == "moneyline":
            if line is not None:
                raise UnpriceableContract("moneyline does not take a line")
        else:
            line = parse_line(line)
            if line is None or not np.isfinite(line) or (line * 2) % 1:
                raise UnpriceableContract("line must be a finite whole or half-point")

        active = np.ones(len(self._scores), dtype=bool)
        if market in {"moneyline", "spread"}:
            selected = self.team_side(side)
            margin = self._scores["home_pts"] - self._scores["away_pts"]
            values = (margin if selected == "home" else -margin) + (line or 0)
        else:
            if side not in {"over", "under"}:
                raise UnpriceableContract("side must be over or under")
            if market == "total":
                values = self._scores["home_pts"] + self._scores["away_pts"]
            elif market == "team_total":
                values = self._scores[f"{self.team_side(team)}_pts"]
            else:
                values, active = self._prop_draws(player_id, stat)
            values = values - line
            if side == "under":
                values = -values

        return np.where(active, np.sign(values.to_numpy()), np.nan)

    def team_side(self, team: str | None) -> str:
        """Normalize a team label to this matchup's home or away side."""
        key = canonical_team(team, "nba")
        for side, nba_team in self._teams.items():
            if team == side or key == nba_team:
                return side
        raise UnpriceableContract(f"team must be home, away or a matchup team: {team}")

    def _prop_draws(self, player_id: int | None, stat: str | None):
        prop = canonical_stat(stat or "") or ""
        columns = _STAT_COLUMNS.get(prop)
        if columns is None:
            raise UnpriceableContract(f"unsupported player stat: {stat}")
        player = self._players.get(player_id)
        if player is None:
            raise UnpriceableContract(f"player not simulated: {player_id}")
        if (
            not player.index.is_unique
            or len(player) != len(self._scores)
            or not (self._scores.index.isin(player.index).all())
        ):
            raise UnpriceableContract("player must have one row per simulation")
        if not set(columns) <= set(player.columns):
            raise UnpriceableContract(f"unsupported player stat: {stat}")
        draws = player.loc[self._scores.index, ["min", *columns]].astype(float)
        if not np.isfinite(draws).to_numpy().all() or draws["min"].lt(0).any():
            raise UnpriceableContract(f"invalid player draws: {player_id}")
        if prop.startswith("two_pointers_"):
            values = draws[columns[0]] - draws[columns[1]]
        else:
            values = draws[list(columns)].sum(axis=1)
        return values, draws["min"].gt(0).to_numpy()

    def price_scraped_odds(
        self,
        props_root: str | Path,
        *,
        slate_date: str,
        as_of: str | None = None,
    ) -> pd.DataFrame:
        """Price the latest local board per feed at or before the cutoff.

        Supply a pre-tip cutoff. With ``as_of=None`` the cutoff is now and the
        newest saved snapshot per feed is used, including one archived after
        the slate date. An explicit cutoff stays on that timestamp's archive
        date. The cutoff used is stored in ``attrs["as_of"]``. Props without
        event metadata (including pick'em) are matched by roster name only.
        Pick'em prices are model estimates for single selections, not quotes
        for multi-pick entries.
        """
        slate = date.fromisoformat(slate_date).isoformat()
        if as_of is None:
            cutoff = datetime.now(_ARCHIVE_TZ).replace(microsecond=0)
            archive_day = None
        else:
            cutoff = datetime.fromisoformat(as_of)
            if cutoff.utcoffset() is None:
                raise ValueError("as_of must include a timezone offset")
            archive_day = cutoff.astimezone(_ARCHIVE_TZ).date()
        rows, missing_books = [], []
        cache = {}
        root = Path(props_root)
        for book, suffixes in _BOARD_FILES.items():
            found = False
            for suffix in suffixes:
                snapshot = _latest_snapshot(root, book, suffix, archive_day, cutoff)
                if snapshot is None:
                    continue
                found = True
                path, fetched, payload = snapshot
                for row in self._offers(book, slate, payload):
                    ids = self._name_ids.get(row["player_key"], set())
                    pid = next(iter(ids)) if len(ids) == 1 else None
                    key = (row["market"], row["side"], row["line"], pid, row["stat"])
                    result: dict[str, int | float | None]
                    if len(ids) > 1:
                        result, status = {}, "ambiguous player name"
                    elif row["side"] is None:
                        result, status = {}, "selection side not in scrape"
                    else:
                        if key not in cache:
                            try:
                                cache[key] = (
                                    self.price(
                                        *key[:3], player_id=pid, stat=row["stat"]
                                    ),
                                    "priced",
                                )
                            except UnpriceableContract as exc:
                                cache[key] = ({}, str(exc))
                        result, status = cache[key]
                    american = row["market_american"]
                    implied = (
                        american_to_implied_probability(american)
                        if book not in _PICKEM and american is not None
                        else None
                    )
                    rows.append(
                        {
                            "book": book,
                            **row,
                            "player_id": pid,
                            "status": status,
                            "market_implied_probability": implied,
                            "snapshot": path.name,
                            "fetched_at": fetched,
                            **result,
                        }
                    )
            if not found:
                missing_books.append(book)
        board = pd.DataFrame(
            rows,
            columns=[
                "book",
                "market",
                "side",
                "line",
                "player",
                "player_id",
                "stat",
                "odds_type",
                "market_american",
                "is_main",
                "payout_multiplier",
                "market_implied_probability",
                "status",
                "snapshot",
                "fetched_at",
                *_RESULT_COLUMNS,
            ],
        ).drop_duplicates()
        board.attrs["missing_books"] = missing_books
        board.attrs["as_of"] = cutoff.isoformat()
        return board

    def _offers(self, book: str, slate: str, payload: dict):
        if book in _PICKEM:
            stated = str(payload.get("league") or "nba").strip().lower()
            if stated == "nba":
                for row in _pickem_offers(book, payload):
                    if row["player_key"] in self._name_ids:
                        yield row
            return
        matchup = frozenset(self._teams.values())
        for quote in quotes_from_payload(book, "nba", payload):
            if quote.slate and quote.slate != slate:
                continue
            if quote.kind == "prop" and quote.player_key not in self._name_ids:
                continue
            if quote.teams and quote.teams != matchup:
                continue
            yield {
                "market": "player_prop" if quote.kind == "prop" else quote.kind,
                "side": quote.side,
                "line": quote.line,
                "stat": quote.stat,
                "player": quote.player_label or None,
                "player_key": quote.player_key,
                "market_american": quote.american,
                "is_main": quote.is_main,
            }


def _pickem_offers(book: str, payload: dict):
    prizepicks = book == "prizepicks"
    for row in payload.get("projections" if prizepicks else "picks") or []:
        player = str(row.get("player" if prizepicks else "full_name") or "")
        odds_type = row.get("odds_type")
        if prizepicks:
            # The export doesn't include offered sides for non-standard projections.
            sides = ("over", "under") if odds_type == "standard" else (None,)
        else:
            choice = row.get("choice")
            sides = (choice,) if choice in {"over", "under"} else (None,)
        for side in sides:
            yield {
                "market": "player_prop",
                "side": side,
                "player": player,
                "line": parse_line(
                    row.get("line_score" if prizepicks else "stat_value")
                ),
                "stat": canonical_stat(
                    str(row.get("stat_type" if prizepicks else "stat_name") or "")
                ),
                "player_key": player_key(player),
                "odds_type": odds_type,
                "payout_multiplier": parse_line(row.get("payout_multiplier")),
                "market_american": parse_american(row.get("american_price")),
                "is_main": True,
            }


def _latest_snapshot(
    root: Path, book: str, suffix: str, day: date | None, cutoff: datetime
):
    directory = root / ("underdogs" if book == "underdog" else book) / "nba"
    # None searches every archive date so a post-midnight scrape still counts.
    day_token = "????-??-??" if day is None else day.isoformat()
    pattern = f"{book}_nba_{day_token}_??????{suffix}"
    for path in reversed(snapshot_paths(directory, pattern)):
        stamp = path.stem.split("_")[2:4]
        named_at = datetime.fromisoformat(f"{stamp[0]}T{stamp[1]}").replace(
            tzinfo=_ARCHIVE_TZ
        )
        if named_at > cutoff:
            continue
        payload = read_snapshot(path)
        raw = payload.get("fetched_at")
        fetched = datetime.fromisoformat(raw) if raw else named_at
        if fetched.utcoffset() is None:
            raise ValueError(f"{path.name}: fetched_at must include a timezone offset")
        if fetched <= cutoff:
            return path, fetched, payload
    return None
