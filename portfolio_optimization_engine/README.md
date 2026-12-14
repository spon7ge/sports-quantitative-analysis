# Portfolio Optimization Engine

`PortfolioOptimizationEngine` sizes long-only, unleveraged positions. It balances
expected profit against variance using
`expected_returns @ weights - risk_aversion / 2 * (weights @ covariance @ weights)`.
Unallocated bankroll stays in cash. `risk_aversion=0` maximizes expected profit
subject to the same constraints.

## Example

```python
import pandas as pd

from portfolio_optimization_engine import PortfolioOptimizationEngine

# Toy net returns per unit staked, with one column per candidate and one row
# per joint scenario. These are illustrative inputs, not market estimates.
returns = pd.DataFrame({
    "bet_a": [0.9, 0.9, -1.0, 0.0],
    "bet_b": [1.0, -1.0, 1.0, 1.0],
    "bet_c": [-1.0, 0.95, 0.95, -1.0],
})
factors = pd.DataFrame(
    {"game_1": [1, 1, 0]},
    index=returns.columns,
)

result = PortfolioOptimizationEngine().optimize(
    expected_returns=returns.mean(),
    covariance=returns.cov(),
    bankroll=1_000,
    risk_aversion=3.0,
    max_total_fraction=0.15,
    max_position_fraction=0.08,
    factor_exposures=factors,
    factor_limits={"game_1": (None, 0.10)},
)

print(result.positions)  # Stake in bankroll currency, indexed by candidate
print(result.cash)       # Remaining cash in the same currency
print(result.factor_exposures)
```

In this example, no position can use more than 8% of bankroll, all positions
together can use at most 15%, and the two positions in `game_1` can use at most
10% combined. Pass a labeled Series to set different position caps. A factor
limit is a `(lower, upper)` pair; use `None` for an unbounded side. Signed
loadings can also constrain net exposures. All exposures are computed against
the **full bankroll**, not just the amount deployed.

The optimizer may size a negative-EV candidate if it reduces portfolio variance
enough to improve the objective. Filter those candidates out first if your policy
requires every position to have positive standalone EV.

Use the same position IDs on the expected-return Series, both covariance axes,
and factor rows. Keep returns and the covariance on the same horizon. For
sportsbook simulations, use **net** payout per unit staked: `decimal_odds - 1`
on wins, `-1` on losses, and `0` on refunded pushes or voids. Build covariance
from net payouts on shared scenario rows; win indicators alone do not account
for differences in payouts or refunds.

The result includes bankroll weights, cash, expected return as a fraction of
bankroll, variance, volatility, and weighted factor exposures. Allocations are
continuous and checked to solver tolerance; stake increments and minimum order
sizes are not modeled. Incompatible limits raise `InfeasiblePortfolioError`.
The engine does not fetch prices, estimate inputs, or place bets.

Run the unit tests from the project root:
`python -m pytest tests/test_portfolio_optimization.py`.
