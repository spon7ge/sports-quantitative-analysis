# Risk Management

`risk_management` monitors an open book of bets and decides whether a hedge is
worth placing. It measures exposure, compares expected with realized profit,
tracks closing-line value (CLV) and drawdowns, and sizes hedges. It does not
fetch prices, settle bets, or place orders.

## Monitoring

```python
import pandas as pd

from risk_management import (
    RiskLimits,
    limit_breaches,
    measure_drawdown,
    measure_exposure,
    measure_performance,
)

# Toy book; these are illustrative inputs, not market data.
positions = pd.DataFrame(
    {
        "stake": [50.0, 30.0, 20.0],
        "player": ["p1", None, "p2"],          # None for team markets
        "team": ["LAL", "LAL", "BOS"],
        "game": ["g1", "g1", "g2"],
        "decimal_odds": [2.0, 1.9, 2.5],        # price taken
        "closing_probability": [0.55, 0.5, 0.4],  # de-vigged close
        "expected_return": [0.08, 0.02, 0.05],  # net per unit at entry
        "realized_return": [1.0, -1.0, None],   # net per unit; None while open
    },
    index=pd.Index(["a", "b", "c"], name="position_id"),
)
factors = pd.DataFrame({"pace": [1.0, 0.0, -1.0]}, index=positions.index)

exposure = measure_exposure(positions, bankroll=1_000, factor_exposures=factors)
performance = measure_performance(positions)
drawdown = measure_drawdown(pd.Series([1_000.0, 1_080.0, 1_020.0]))

limits = RiskLimits(
    max_total=0.15,
    max_player=0.05,
    max_team=0.08,
    max_game=0.08,
    factor_limits={"pace": (-0.03, 0.03)},
    max_drawdown=0.20,
)
print(limit_breaches(exposure, limits, drawdown=drawdown.current))
```

Total, player, team, game, and factor exposure are open stake as a fraction of
the **full bankroll**, using the same convention as
`portfolio_optimization_engine`. Factor loadings are signed values per unit
staked, so a book can net out on a factor such as pace. `limit_breaches`
returns one row per breached limit, with `scope`, `name`, `value`, `lower`, and
`upper` columns. It returns an empty frame when every limit holds.

`measure_performance` reports:

- `expected_profit` for the whole book.
- `settled_expected_profit` next to `realized_profit` for settled positions
  only, so open bets do not distort the comparison.
- `mean_clv`, the stake-weighted CLV.

CLV is `decimal_odds * closing_probability - 1`. That is the expected return if
the closing price were fair. It needs the **de-vigged** closing probability;
the raw implied probability makes every bet look worse by the closing margin.
CLV is a less noisy check than realized profit on whether the model has edge.

`measure_drawdown` takes a time-ordered bankroll series and returns the
drawdown at each point, the current drawdown, and the maximum drawdown. Each one
is a positive fraction below the running peak.

## Hedging

```python
from risk_management import evaluate_hedge

decision = evaluate_hedge(
    portfolio_returns,   # open book's remaining net return per scenario, bankroll fraction
    hedge_returns,       # candidate's net payout per unit at its current price
    risk_aversion=3.0,
    max_fraction=0.05,
)
```

Both inputs are Series indexed by the same equally likely simulation scenarios.
`evaluate_hedge` chooses the stake that maximizes
`mean - risk_aversion / 2 * variance` for the combined book. That is the same
objective the optimizer uses. It returns a hedge only when the utility gain
exceeds `min_utility_gain`.

Profit or loss already booked is **not an input**. A losing position is never
hedged just because it is losing. A hedge is placed only when it pays for its
vig through variance reduction, or when it has positive expected value on its
own. With `risk_aversion=0`, only a positive-EV hedge is sized.

Invalid inputs raise `ValueError`.

Run the unit tests from the project root:
`python -m pytest tests/test_risk_management.py`.
