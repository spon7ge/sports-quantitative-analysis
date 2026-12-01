# Stage 4 — prop probabilities

Turn joint simulated player-stat draws into prop probabilities, push-adjusted
break-evens, and paper lean flags. This folder does not place a bet, does not
call a sportsbook, and does not invent a missing price.

This folder is not `04_player_opportunities`. That directory is the
attempt-budget layer. Stage 4 only reads a draw table that some earlier stage
already produced. It does not import Stage 3.

Run the tests from the repo root. The folder name is not a Python identifier,
so pytest puts this directory on `sys.path` and imports `props` and `config`
by filename:

```bash
.venv/bin/python -m pytest nba_simulator_v2/04_props/tests -q
```

Tests use a few dozen to a few hundred draws. They do not run `draws_live`.

## Public API

With this directory on `PYTHONPATH`:

```python
from props import (
    prop_probabilities,
    break_even_over,
    price_prop,
    evaluate_props,
    joint_correlation,
    mc_se_ratio,
)
```

- `prop_probabilities(draws, player_id, stat, line, *, seed=None) -> dict`
- `break_even_over(p_over, p_push) -> float`
- `price_prop(p_model_over, p_model_push, *, mc_se, over_american=None, under_american=None, edge_threshold=0.02, k=2) -> dict`
- `evaluate_props(draws, quotes, *, seed, edge_threshold=0.02, k=2) -> DataFrame`
- `joint_correlation(draws, left, right) -> float` where each side is `(player_id, stat)`
- `mc_se_ratio(p, n, n_big) -> float` is `SE(p, n) / SE(p, n_big)`

`seed` is stored, not used to redraw. A direct `prop_probabilities` call leaves
it `None` unless the caller passes it through. `evaluate_props` is that wrapper.

## Draw contract

One row per draw per player. The same `draw_id` inside a `game_id` is one
joint game. Combo stats are sums of that row, never a new sample:

- `PRA = PTS + REB + AST`
- `P+R = PTS + REB`
- `P+A = PTS + AST`
- `R+A = REB + AST`

`joint_correlation` aligns the two series on `(game_id, draw_id)` before the
Pearson correlation, including combo names. Same-game questions (assists versus
a teammate's points) use that pairing.

## Push rule

`P(over) = mean(stat > line)`, `P(push) = mean(stat == line)`, and
`P(under) = mean(stat < line)`. The three rates sum to 1 (within `1e-12`).

Push mass is nonzero only when `line` is a whole number, including `10.0`.
A half-point line such as `10.5` has `p_push == 0` always. Counting stats
cannot land on `10.5`. If a draw does land exactly on a half-point line, the
call raises: forcing `p_push` to 0 would leave the three rates short of 1.

`n < 2` raises.

## Monte Carlo SE

The SE is the binomial SE of the over rate:

```text
mc_se = sqrt(p_over * (1 - p_over) / n)
```

`1 - p_over` pools pushes with unders. This SE ignores the multinomial
covariance among over, push, and under. That binomial SE is the declared
default, not an estimate of a richer covariance.

`mc_se_ratio` uses the same formula. SE at `4n` is half the SE at `n`.

## Prices

American odds below 0 convert as `1 + 100/abs(odds)`. American odds above 0
convert as `1 + odds/100`. Raw implied probability is `1/decimal`. Odds inside
`(-100, 100)` are rejected.

Both sides quoted: proportional de-vig, the default method.

```text
p_i = raw_i / (raw_over + raw_under)
```

`-110/-110` is exactly `0.5` and `0.5`.

One-sided rule: if only one American price is present, return that side's raw
implied probability, set `one_sided=True`, and do not de-vig. The other price
is not invented. A lone `-110` stays `11/21`, not `0.5`.

Neither side quoted: both implied probabilities are `None`, and both leans are
false.

## Break-even and lean

```text
break_even_over = P(over) / (1 - P(push))
```

If `p_push == 1`, that ratio raises. The under uses the same ratio with
`P(under)`.

Over edge is `break_even_over - p_implied_over` when the over is the side being
judged. Under edge is the same comparison against `p_implied_under`. A missing
implied probability leaves that edge missing.

Lean rule: `lean_over` is true only when

```text
edge_over > max(edge_threshold, k * mc_se)
```

and the same strict inequality flags `lean_under`. `k=2` and
`edge_threshold=0.02` are declared, not estimated. Equality does not lean.

A lean is a paper flag. It does not place a bet.

## Defaults

| Name | Value | Role |
|---|---|---|
| `devig_method` | `proportional` | Only de-vig used when both sides are quoted |
| `k` | `2` | Monte Carlo gate multiplier |
| `edge_threshold` | `0.02` | Declared minimum edge, not fitted |
| `draws_live` | `10000` | Caller sample size, not drawn here |
| `draws_backtest` | `2000` | Caller sample size, not drawn here |

Half-point lines cannot push.
