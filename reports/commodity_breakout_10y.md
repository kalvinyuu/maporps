# Commodity breakout 10-year results

Generated 2026-12-28T15:27:09.582906+00:00. Research and paper only: continuous futures have roll gaps, the ETF basket is current names only, and figures are not investment advice.

Model: 24m long/flat breakout, inverse-vol risk parity, 20% vol target, max gross 2.0, monthly rebalance, next-open fills, 25 bps/side.

Panels: `futures` (20 continuous CME contracts), `etf` (17 commodity ETFs; cash until 2019 during covariance warmup), `fred_spot` (17 FRED/IMF monthly series).

## Headline performance
| Panel | Window | Start | End | Months | CAGR | Vol | Sharpe | Max DD | Turnover |
|---|---|---|---|---|---|---|---|---|---|
| etf | active_all | 2020-01-01 | 2026-10-01 | 82 | 29.4% | 23.57% | 1.22 | -22.6% | 13.0 |
| etf | trailing_10y | 2016-12-01 | 2026-10-01 | 119 | 19.44% | 19.9% | 0.99 | -22.6% | 9.0 |
| fred_spot | active_all | 2000-03-01 | 2026-11-01 | 320 | 24.07% | 24.51% | 1.0 | -38.1% | 10.1 |
| fred_spot | trailing_10y | 2016-12-01 | 2026-11-01 | 120 | 24.17% | 26.96% | 0.94 | -38.1% | 11.1 |
| futures | active_all | 2011-07-01 | 2026-10-01 | 184 | 11.19% | 21.18% | 0.6 | -34.2% | 10.8 |
| futures | trailing_10y | 2016-11-01 | 2026-10-01 | 120 | 20.15% | 23.57% | 0.9 | -22.9% | 12.6 |

## Futures yearly returns
| Year | Net | Gross | Worst DD | Avg exposure |
|---|---|---|---|---|
| 2016 | -15.71% | -13.9% | -25.6% | 51.0% |
| 2017 | 12.33% | 14.27% | -4.3% | 70.0% |
| 2018 | -12.68% | -9.9% | -20.0% | 76.0% |
| 2019 | 17.8% | 21.28% | -9.7% | 101.0% |
| 2020 | 74.13% | 80.81% | -13.9% | 152.0% |
| 2021 | 43.46% | 46.82% | -3.9% | 96.0% |
| 2022 | 1.23% | 3.91% | -19.7% | 90.0% |
| 2023 | 5.79% | 9.44% | -9.2% | 110.0% |
| 2024 | 26.95% | 31.95% | -5.3% | 127.0% |
| 2025 | 112.94% | 121.52% | -4.4% | 151.0% |
| 2026 | -13.86% | -11.28% | -22.9% | 92.0% |

## Top futures contributors
| Asset | Active months | Avg weight | Contribution | Share |
|---|---|---|---|---|
| GC | 37 | 0.859 | 0.9354 | 39.4% |
| LE | 41 | 0.906 | 0.4455 | 18.7% |
| SI | 20 | 0.316 | 0.3472 | 14.6% |
| PL | 13 | 0.212 | 0.3073 | 12.9% |
| PA | 37 | 0.42 | 0.2832 | 11.9% |
| SB | 16 | 0.439 | 0.1746 | 7.3% |
| ZM | 14 | 0.341 | 0.1517 | 6.4% |
| ZS | 18 | 0.303 | 0.092 | 3.9% |

## Largest futures drawdowns
| Peak | Trough | Recovered | Drawdown | Months to trough | Months to recover |
|---|---|---|---|---|---|
| 2011-07-01 | 2018-11-01 | 2020-06-01 | -34.2% | 88 | 19 |
| 2026-01-01 | 2026-10-01 | — | -22.9% | 9 | None |
| 2022-04-01 | 2022-08-01 | 2023-03-01 | -19.7% | 4 | 7 |
| 2023-03-01 | 2024-03-01 | 2024-08-01 | -12.9% | 12 | 5 |
| 2024-09-01 | 2024-10-01 | 2024-12-01 | -5.3% | 0 | 3 |

## Cost sensitivity (trailing 10Y)
| Panel | Cost (bps) | CAGR | Sharpe |
|---|---|---|---|
| etf | 0.0 | 22.1% | 1.1 |
| etf | 10.0 | 21.03% | 1.06 |
| etf | 25.0 | 19.44% | 0.99 |
| etf | 50.0 | 16.82% | 0.88 |
| etf | 100.0 | 11.73% | 0.65 |
| etf | 150.0 | 6.82% | 0.43 |
| fred_spot | 0.0 | 27.61% | 1.04 |
| fred_spot | 10.0 | 26.22% | 1.0 |
| fred_spot | 25.0 | 24.17% | 0.94 |
| fred_spot | 50.0 | 20.82% | 0.83 |
| fred_spot | 100.0 | 14.34% | 0.63 |
| fred_spot | 150.0 | 8.17% | 0.42 |
| futures | 0.0 | 23.94% | 1.03 |
| futures | 10.0 | 22.41% | 0.98 |
| futures | 25.0 | 20.15% | 0.9 |
| futures | 50.0 | 16.47% | 0.76 |
| futures | 100.0 | 9.4% | 0.49 |
| futures | 150.0 | 2.7% | 0.23 |

Full monthly returns, weights, trades, and per-asset tables live in `reports/commodity_breakout_10y.sqlite`.
