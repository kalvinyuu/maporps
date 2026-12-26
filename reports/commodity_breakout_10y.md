# Commodity breakout 10-year research SQLite

Database: `reports/commodity_breakout_10y.sqlite` (generated 2026-12-24T20:35:03+00:00).

Model: 24m long/flat breakout, inverse-vol / risk-parity, 20% vol target, max gross 2.0, monthly, 25 bps/side.

## Panels
- `futures`: 20 continuous CME futures, 20Y Yahoo daily resampled monthly, next-open fills. Trailing 10Y active window `2016-11..2026-10` has no warmup drag. Roll gaps and no contract-multiplier/commission/margin modeling.
- `etf`: 17 commodity ETFs, 10Y StockAnalysis adjusted monthly OHLC, next-open fills. 10Y dataset `2016-12..2026-12`; 36m covariance warmup means book is cash through 2019; active from `2020-01`.
- `fred_spot`: 17 FRED/IMF series, monthly close-to-close research proxy, 1997-2026. Trailing 10Y `2016-12..2026-11`.

## Research tables
- `monthly_portfolio`: realized gross/net return, cost, turnover, equity, peak, drawdown, exposure, positions.
- `monthly_asset_weights`: per-asset signal, weight, realized asset return, contribution, prices.
- `trades`: target weight changes with prev/target/delta and estimated cost.
- `performance`: CAGR/Sharpe/Sortino/DD/Calmar/win/profit factor/CVaR/turnover/cost per panel & window.
- `yearly_returns`: annual net/gross returns, within-year DD, exposure.
- `drawdown_episodes`: peak/trough/recovery dates and depths.
- `asset_summary`: contribution and weight stats per commodity.
- `cost_sensitivity`: 0/10/25/50/100/150 bps on trailing 10Y.
- `variant_results`: lower-turnover/hysteresis/weight variants from `research_breakout_upgrade.py`.
- `panels`, `assets`, `parameters`, `meta`: provenance and definitions.

## Example queries
```sql
-- 10Y headline metrics
SELECT panel_id, window, start_date, end_date, months,
       ROUND(cagr*100,2) AS cagr_pct, ROUND(vol*100,2) AS vol_pct,
       ROUND(sharpe,2) AS sharpe, ROUND(max_drawdown*100,1) AS maxdd_pct,
       ROUND(turnover_per_year,1) AS turnover_per_year
FROM performance WHERE window IN ('trailing_10y','active_all')
ORDER BY panel_id, window;

-- Annual returns for the futures 10Y window
SELECT year, ROUND(net_return*100,2) AS net_pct, ROUND(gross_return*100,2) AS gross_pct,
       ROUND(max_drawdown_in_year*100,1) AS dd_pct
FROM yearly_returns WHERE panel_id = 'futures' AND year >= 2016 ORDER BY year;

-- Top commodity contributors in futures
SELECT asset, active_months, ROUND(avg_weight_when_active,3) AS avg_weight,
       ROUND(total_contribution,4) AS contribution,
       ROUND(contribution_share*100,1) AS share_pct
FROM asset_summary WHERE panel_id = 'futures'
ORDER BY total_contribution DESC;

-- 10 largest drawdowns (futures)
SELECT peak_date, trough_date, recovery_date, ROUND(max_drawdown*100,1) AS dd_pct,
       months_to_trough, months_to_recovery
FROM drawdown_episodes WHERE panel_id = 'futures'
ORDER BY max_drawdown LIMIT 10;

-- Cost sensitivity
SELECT panel_id, cost_bps, ROUND(cagr*100,2) AS cagr_pct, ROUND(sharpe,2) AS sharpe
FROM cost_sensitivity WHERE period = 'trailing_10y'
ORDER BY panel_id, cost_bps;

-- Trades for one month
SELECT decision_date, asset, prev_weight, target_weight, ROUND(delta,3) AS delta
FROM trades WHERE panel_id = 'futures' AND decision_date = '2024-01-01'
ORDER BY ABS(delta) DESC;
```

> Research and paper only. Continuous futures have roll gaps; ETF basket is current names only; figures are not investment advice.
