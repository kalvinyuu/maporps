"""Evaluate momentum/EW strategies across other free asset panels:
broad/sector/commodity ETFs, volatility ETPs, and major crypto.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from backtest_market import summarize
from market_data import load_ohlc_csv
from systematic_strategy import portfolio_backtest_next_open

ROOT = Path(__file__).resolve().parents[1]
PANELS = {
    "broad_etfs": [
        "SPY", "QQQ", "DIA", "IWM", "GLD", "SLV", "USO", "BNO", "UNG",
        "DBC", "GSG", "DBA", "CORN", "WEAT", "CANE", "PPLT", "PALL",
        "GDX", "GDXJ", "XME", "XLE", "XOP", "XLB", "IGE", "IXC", "LIT",
        "MOO", "PICK", "REMX", "SIL", "SILJ", "SLX", "URA", "WOOD",
    ],
    "vol_etps": ["SVXY", "VIXY", "VIXM", "UVXY"],
}
CRYPTO = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "LTCUSDT"]


def load_etf_panel(symbols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = {}
    for symbol in symbols:
        path = ROOT / "data/market/etf" / f"{symbol}_monthly.csv"
        if not path.exists():
            continue
        df = load_ohlc_csv(path).set_index("date")
        df.index = df.index.to_period("M").to_timestamp()
        frames[symbol] = df[~df.index.duplicated(keep="last")]
    common = sorted(set.intersection(*(set(f.index) for f in frames.values())))
    adj = pd.DataFrame({s: f.loc[common, "adj_close"] for s, f in frames.items()}).dropna()
    adj_open = pd.DataFrame(
        {s: f.loc[common, "open"] * f.loc[common, "adj_close"] / f.loc[common, "close"]
         for s, f in frames.items()}
    ).dropna()
    return adj, adj_open


def load_crypto_panel() -> tuple[pd.DataFrame, pd.DataFrame]:
    closes = {}
    opens = {}
    for symbol in CRYPTO:
        path = ROOT / "data/market" / f"{symbol}_1d.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
        close = df["close"].resample("MS").last()
        open_ = df["open"].resample("MS").first()
        closes[symbol] = close
        opens[symbol] = open_
    close_df = pd.DataFrame(closes).dropna()
    open_df = pd.DataFrame(opens).loc[close_df.index]
    return close_df, open_df


def ew(adj: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(1.0 / adj.shape[1], index=adj.index, columns=adj.columns)


def momentum(adj: pd.DataFrame, n: int, lookback: int = 12) -> pd.DataFrame:
    ret = adj / adj.shift(lookback) - 1.0
    weights = pd.DataFrame(0.0, index=adj.index, columns=adj.columns)
    for date in adj.index:
        top = ret.loc[date].dropna().sort_values(ascending=False).head(n)
        if len(top):
            weights.loc[date, top.index] = 1.0 / len(top)
    return weights


def ev(adj, adjusted_open, weights, start, end, label):
    net, held, turnover = portfolio_backtest_next_open(adjusted_open, weights, 25.0)
    mask = (net.index >= pd.Timestamp(start)) & (net.index <= pd.Timestamp(end)) & net.notna()
    summary = summarize(
        net.loc[mask],
        held.loc[net.index[mask]].abs().sum(axis=1),
        turnover.loc[net.index[mask]],
        periods_per_year=12.0,
    )
    print(
        f"{label:30s} CAGR={summary['cagr'] * 100:6.2f}% "
        f"vol={summary['vol'] * 100:5.2f}% Sharpe={summary['sharpe']:5.2f} "
        f"maxDD={summary['max_drawdown'] * 100:6.1f}%"
    )


def main() -> None:
    for name, symbols in PANELS.items():
        adj, adjusted_open = load_etf_panel(symbols)
        print(f"\n{name}: {adj.shape[1]} symbols, {adj.index.min().date()}..{adj.index.max().date()}")
        start = "2018-08-01"
        end = adj.index.max()
        ev(adj, adjusted_open, ew(adj), start, end, "EW buyhold")
        for n in (2, 3, 5, 8):
            if n < adj.shape[1]:
                ev(adj, adjusted_open, momentum(adj, n), start, end, f"top{n} 12m momentum")
        recent = "2024-01-01"
        ev(adj, adjusted_open, ew(adj), recent, end, "recent EW buyhold")
        ev(adj, adjusted_open, momentum(adj, min(5, adj.shape[1] - 1)), recent, end, f"recent top{min(5, adj.shape[1] - 1)} momentum")

    adj, adjusted_open = load_crypto_panel()
    print(f"\ncrypto monthly: {adj.shape[1]} symbols, {adj.index.min().date()}..{adj.index.max().date()}")
    start = "2020-01-01"
    end = adj.index.max()
    ev(adj, adjusted_open, ew(adj), start, end, "EW buyhold")
    for n in (2, 3):
        ev(adj, adjusted_open, momentum(adj, n), start, end, f"top{n} 12m momentum")
    recent = "2024-01-01"
    ev(adj, adjusted_open, ew(adj), recent, end, "recent EW buyhold")
    ev(adj, adjusted_open, momentum(adj, 2), recent, end, "recent top2 momentum")


if __name__ == "__main__":
    main()
