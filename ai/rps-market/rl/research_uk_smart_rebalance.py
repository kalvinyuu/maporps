"""Smart rebalancing for a UK multi-sleeve portfolio:
core value/growth + selective small caps + cyclicals + UK gilts + UK corp
bonds + a 10-20% cash buffer.

Compares monthly / quarterly / annual / drift-band rebalancing over the
longest common history using individual UK stocks and UK-listed bond ETFs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TMP = Path("/private/var/folders/_k/6zcmgtcd54s_4yzhv5156grc0000gn/T/opencode")
COST = 25.0


def load_chart_monthly(path: Path) -> pd.Series:
    j = json.loads(path.read_text())
    r = j["chart"]["result"][0]
    ts = pd.to_datetime(r["timestamp"], unit="s")
    q = r["indicators"]["quote"][0]
    ac = (r["indicators"].get("adjclose") or [{}])[0].get("adjclose")
    vals = ac if ac is not None and sum(v is not None for v in ac) > len(ac) * 0.5 else q.get("close")
    s = pd.Series(vals, index=ts).dropna()
    s.index = s.index.to_period("M")
    return s.groupby(level=0).last()


def clean_returns(P: pd.DataFrame, threshold=0.75, max_bad=2) -> pd.DataFrame:
    r = P.pct_change(fill_method=None)
    bad = r.abs() > threshold
    keep = bad.sum()[lambda s: s <= max_bad].index
    return r[keep].where(~bad[keep])


def basket_return(P: pd.DataFrame, names: list[str], min_frac=0.5, cost_bps=COST) -> pd.Series:
    names = [n for n in names if n in P.columns]
    r = P[names]
    av = r.notna()
    c = av.sum(axis=1)
    ok = c >= max(1, int(len(names) * min_frac))
    w = av.div(c.replace(0, np.nan), axis=0).fillna(0.0).where(ok, 0.0)
    gross = (w * r.fillna(0.0)).sum(axis=1)
    turn = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    return (gross - turn * cost_bps / 1e4).where(ok)


def stats(x: pd.Series) -> dict:
    x = x.dropna()
    if len(x) < 12:
        return {}
    cum = (1 + x).cumprod()
    yrs = len(x) / 12
    return dict(
        n=len(x),
        start=str(x.index.min()),
        end=str(x.index.max()),
        cagr=round((cum.iloc[-1] ** (1 / yrs) - 1) * 100, 2),
        vol=round(x.std() * np.sqrt(12) * 100, 2),
        sharpe=round(x.mean() * 12 / (x.std() * np.sqrt(12)), 2),
        maxDD=round((cum / cum.cummax() - 1).min() * 100, 1),
        cvar5=round(x.quantile(0.05) * 100, 2),
        winMonths=round((x > 0).mean() * 100, 1),
    )


def simulate(rets: pd.DataFrame, target: pd.Series, rule: str, band=0.05, cost_bps=COST) -> tuple[pd.Series, float]:
    """Monthly simulation with weight drift; trades at sleeve level."""
    cols = list(rets.columns)
    tgt = target.reindex(cols).fillna(0.0).to_numpy(float)
    w = tgt.copy()
    out = []
    total_turn = 0.0
    for i, date in enumerate(rets.index):
        r = rets.loc[date].fillna(0.0).to_numpy(float)
        if i == 0:
            # initial funding cost ignored (entry)
            pass
        else:
            w = w * (1 + r)
            port_r = w.sum() - 1.0
            out.append((date, port_r))
            if w.sum() > 0:
                w = w / w.sum()
        # decide rebalance at this date after earning return
        do_full = False
        if rule == "monthly":
            do_full = True
        elif rule == "quarterly":
            do_full = date.month in (1, 4, 7, 10)
        elif rule == "annual":
            do_full = date.month == 1
        elif rule == "band_full":
            do_full = np.max(np.abs(w - tgt)) >= band
        if do_full:
            turn = np.abs(tgt - w).sum()
            total_turn += turn
            # cost applied next month's return? deduct from this month's end value
            if out:
                out[-1] = (out[-1][0], out[-1][1] - turn * cost_bps / 1e4)
            w = tgt.copy()
    return pd.Series(dict(out)).sort_index(), total_turn


def main():
    L = pd.read_csv(ROOT / "data/market/panel/uk_large_monthly.csv", index_col=0, parse_dates=True)
    S = pd.read_csv(ROOT / "data/market/panel/uk_small_monthly.csv", index_col=0, parse_dates=True)
    L.index = pd.PeriodIndex(L.index, freq="M")
    S.index = pd.PeriodIndex(S.index, freq="M")
    P = pd.concat([L, S], axis=1)
    P = P.loc[:, ~P.columns.duplicated()]
    R = clean_returns(P)

    elig = pd.read_csv(TMP / "uk_elig.csv", index_col=0)
    lv = elig[elig.group == "large"].sort_values("value_score", ascending=False).head(10).index.tolist()
    lg = elig[elig.group == "large"].sort_values("growth_score", ascending=False).head(10).index.tolist()
    sv = elig[elig.group == "small"].sort_values("value_score", ascending=False).head(8).index.tolist()
    sg = elig[elig.group == "small"].sort_values("growth_score", ascending=False).head(8).index.tolist()
    cyc_sectors = {"Energy", "Basic Materials", "Industrials", "Consumer Cyclical"}
    cyc = elig[elig.sector.isin(cyc_sectors)].sort_values("growth_score", ascending=False).head(10).index.tolist()
    print("cyclicals", len(cyc), cyc)

    core = (basket_return(R, lv) + basket_return(R, lg)) / 2.0
    small = (basket_return(R, sv) + basket_return(R, sg)) / 2.0
    cyclical = basket_return(R, cyc)

    # UK bond ETFs from Yahoo monthly charts.
    gov = load_chart_monthly(TMP / "ukbond_IGLT.L.json").pct_change(fill_method=None)
    corp = load_chart_monthly(TMP / "ukbond_SLXX.L.json").pct_change(fill_method=None)
    gov.name = "gov"
    corp.name = "corp"
    sleeves = pd.DataFrame({"core": core, "small": small, "cyclical": cyclical, "gov": gov, "corp": corp})
    common = sleeves.dropna().index
    sleeves = sleeves.loc[common]
    # cap any bond data glitches
    for c in ("gov", "corp"):
        sleeves.loc[sleeves[c].abs() > 0.2, c] = np.nan
    sleeves = sleeves.interpolate(limit=1).fillna(0.0)
    print(f"sleeve common {common.min()}..{common.max()} ({len(common)} months)")
    for c in sleeves.columns:
        print(c, stats(sleeves[c]))

    # Target weights: cash buffers 10/15/20%, risk allocation fixed above.
    # risk mix: core 55%, small 12%, cyclical 18%, gov 8%, corp 7% of invested.
    risk = {"core": 0.55, "small": 0.12, "cyclical": 0.18, "gov": 0.08, "corp": 0.07}
    results = {}
    for cash in (0.10, 0.15, 0.20):
        data = sleeves.copy()
        data["cash"] = 0.0
        target = pd.Series({**{k: v * (1 - cash) for k, v in risk.items()}, "cash": cash})
        print(f"\n=== cash {int(cash * 100)}% target={target.round(3).to_dict()} ===")
        for rule, band in [
            ("monthly", 0), ("quarterly", 0), ("annual", 0),
            ("band_full", 0.05), ("band_full", 0.10), ("band_full", 0.15),
        ]:
            net, turn = simulate(data, target, rule, band=band)
            s = stats(net)
            label = f"{rule}{'' if rule != 'band_full' else f' {int(band*100)}%'}"
            results[f"cash{int(cash*100)}_{label}"] = {**s, "avg_turnover_y": round(turn / (len(data) / 12), 2)}
            print(f"{label:16s} CAGR={s['cagr']:6.2f}% vol={s['vol']:5.2f}% Sharpe={s['sharpe']:5.2f} DD={s['maxDD']:6.1f}% CVaR={s['cvar5']:5.2f}% turn/y={turn/(len(data)/12):4.2f}")

    out = ROOT / "data/market/panel/uk_smart_rebalance.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
