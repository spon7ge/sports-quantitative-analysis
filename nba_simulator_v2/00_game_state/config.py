"""Stage 0 defaults. The margin and total sds are priors, not fitted values."""

from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

_CONFIG_PATH = Path(__file__).with_name("config.yaml")
# Repo root is two levels above this file: nba_simulator_v2/00_game_state/.
_REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class GameStateConfig:
    devig_method: str = "proportional"
    snapshot_rule: str = "latest_at_or_before_decision"
    margin_sd: float = 12.5
    total_sd: float = 18.0
    tempo_scale: float = 1.0
    home_shock_scale: float = 1.0
    away_shock_scale: float = 1.0
    two_way_no_push: bool = True
    fallback_book: str = "rotowire"
    team_line_log: str = "nba_simulator_v2/05_team_line_log/team_closing_lines.sqlite"

    def __post_init__(self) -> None:
        if self.devig_method not in {"proportional", "shin"}:
            raise ValueError("devig_method must be 'proportional' or 'shin'")
        if self.snapshot_rule != "latest_at_or_before_decision":
            raise ValueError(
                "snapshot_rule must be 'latest_at_or_before_decision'"
            )
        if float(self.margin_sd) <= 0 or float(self.total_sd) <= 0:
            raise ValueError("margin_sd and total_sd must be positive")
        for name in ("tempo_scale", "home_shock_scale", "away_shock_scale"):
            if float(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        # This stage cannot represent the push on an integer spread.
        if self.two_way_no_push is not True:
            raise ValueError(
                "two_way_no_push must stay true; integer-spread pushes are not modeled"
            )
        if self.fallback_book not in {"rotowire", "none"}:
            raise ValueError("fallback_book must be 'rotowire' or 'none'")
        if not isinstance(self.team_line_log, str) or not self.team_line_log.strip():
            raise ValueError("team_line_log must be a path string")


def load_config(path: Path | None = None) -> GameStateConfig:
    config_path = _CONFIG_PATH if path is None else Path(path)
    payload = yaml.safe_load(config_path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"{config_path} must contain a mapping")
    known = {item.name for item in fields(GameStateConfig)}
    unknown = sorted(set(payload) - known)
    if unknown:
        raise ValueError(f"unknown config keys: {unknown}")
    return GameStateConfig(**payload)


def print_priors(config: GameStateConfig | None = None) -> None:
    """Write the sds actually in use. Called on every market_targets and refit run."""
    active = load_config() if config is None else config
    if not isinstance(active, GameStateConfig):
        raise TypeError("config must be GameStateConfig")
    print(f"margin_sd={float(active.margin_sd):g}")
    print(f"total_sd={float(active.total_sd):g}")


def resolve_log_path(config: GameStateConfig, explicit: str | None) -> Path:
    """CLI paths stay cwd-relative. The config path is repo-relative."""
    if explicit is not None:
        return Path(explicit)
    raw = Path(config.team_line_log)
    if raw.is_absolute():
        return raw
    return _REPO_ROOT / raw
