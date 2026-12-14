# Market Discrepancy Engine

`MarketDiscrpancyEngine` analyzes sportsbook prices for one full-game NBA matchup. It uses the same Monte Carlo draws and settlement rules as `ContractPricingEngine`, including overtime, pushes, and player DNP voids.

```python
from market_discrepancy_engine import MarketDiscrpancyEngine

# pricing is the ContractPricingEngine used to build contract_board.
engine = MarketDiscrpancyEngine(pricing)
report = engine.analyze(contract_board, as_of=ODDS_AS_OF)

report.individual_mispricing
report.cross_market_inconsistencies
report.correlated_opportunities
report.sportsbook_differences
report.price_movements
report.skipped_quotes
```

- **Individual mispricing:** Model break-even probability is `p_win / (p_win + p_loss)`. The book's raw implied probability is `1 / decimal_odds`; it includes the book's margin. Expected profit per unit staked is `p_win * (decimal_odds - 1) - p_loss`, so pushes and voids return zero. `underpriced` means positive model EV at the offered payout.
- **Cross-market inconsistencies:** Finds same-book payout dominance among moneyline/spread selections, alternate lines, and linked game/team totals. A dominating quote pays at least as much in every settlement state. Team totals appear only if the caller supplies them; the current scraper board doesn't export them.
- **Correlated opportunities:** Screens distinct market families where both standalone legs have positive EV. It reports the joint win probability versus independence and the phi correlation, all computed on draws where both legs are decisive. An `unquoted_pair` has no parlay price or EV. A `quoted_parlay` uses actual supplied odds and the joint simulation payout, including non-decisive draws.
- **Sportsbook differences:** Shows the best and worst payouts for the exact same selection, with both quote times. These are informational spreads; the board does not establish available limits, fees, or executable arbitrage.
- **Possible moves:** Flags deviations from the leave-one-book-out median implied probability. `shorten` means higher implied probability (lower decimal payout). The peer gap is a convergence signal, not a calibrated forecast. To also measure **observed** moves, pass older versions of the same board as `history=` (concatenate multiple snapshots if needed). The engine compares only the same book, side, and line, using its latest eligible quote strictly before the current quote. A changed handicap is a different contract.

Use the same matchup, model, settlement terms, and pre-tip cutoff throughout; the input board does not carry a reliable event ID. The engine accepts the pricing board directly, or a normalized DataFrame with `book`, `market`, `side`, `line` (`None` for moneyline), `market_american`, and `fetched_at`. Include `team` for team totals and `player_id` and `stat` for props. Times must include a timezone offset; results use UTC. Check `report.as_of`, `report.missing_books`, and `report.skipped_quotes` for the data window and exclusions. Stale or future current quotes, invalid prices, conflicting latest quotes, unpriceable selections, and pick'em entries are excluded.

Defaults are configurable: `min_ev=0.01` per unit staked, `max_quote_age=timedelta(minutes=30)`, `min_peer_books=2`, `min_move=0.02` (2 percentage points), `min_correlation=0.15` in absolute value, and `min_joint_decisions=100`. Historical input is bounded by the current quote time, not the current board's freshness window. The engine does not fetch live odds or place bets.

To supply a real two-leg parlay, use `parlays=[ParlayQuote(book, (first, second), decimal_odds, fetched_at, settlement="refund_unless_loss")]`, where each leg is a `Selection` (for example `Selection("total", "over", line=220.5)`). Use that settlement policy only for a quote that loses when any leg loses and otherwise refunds the entire stake on a push or void. Quotes whose pushed legs are removed and repriced are not supported.

Run the feature and integration tests with `python -m pytest tests/test_market_discrepancy.py tests/test_contract_pricing.py`.
