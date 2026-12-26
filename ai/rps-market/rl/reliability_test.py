"""Reliability tests: Deflated Sharpe, CSCV probability of backtest overfitting
and block-bootstrap confidence intervals for the frozen US/UK selectors.
"""
from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pandas as pd
from scipy.stats import norm, skew, kurtosis

from market_data import load_ohlc_csv
from research_multi_market_opt import TMP
from research_single_path_test import uk_series
from train_stock_momentum import ROOT

EULER = 0.5772156649015329


def sharpe_monthly(x):
    sd = np.std(x, ddof=1)
    return float(np.mean(x) / sd) if sd > 0 else 0.0


def dsr(returns: pd.Series, trial_matrix: pd.DataFrame, n_trials: int):
    r = returns.dropna().to_numpy(float)
    T = len(r)
    sr = sharpe_monthly(r)
    trial_srs = np.array([sharpe_monthly(trial_matrix[c].dropna().to_numpy(float)) for c in trial_matrix.columns])
    var_sr = float(np.var(trial_srs, ddof=1))
    sr0 = math.sqrt(var_sr) * (
        (1 - EULER) * norm.ppf(1 - 1 / n_trials) + EULER * norm.ppf(1 - 1 / (n_trials * math.e))
    )
    sk = float(skew(r))
    ku = float(kurtosis(r, fisher=False))
    denom = math.sqrt(max(1e-12, 1 - sk * sr + (ku - 1) / 4 * sr * sr))
    z = (sr - sr0) * math.sqrt(T - 1) / denom
    return dict(months=T, monthly_sr=round(sr, 4), annual_sr=round(sr * math.sqrt(12), 2),
                n_trials=n_trials, sr0_monthly=round(sr0, 4), skew=round(sk, 2),
                kurtosis=round(ku, 2), dsr_prob=round(float(norm.cdf(z)), 4))


def pbo_cscv(returns_matrix: pd.DataFrame, blocks: int = 10):
    df = returns_matrix.dropna(how="all").fillna(0.0)
    T, N = df.shape
    idx_blocks = [df.iloc[i] for i in np.array_split(np.arange(T), blocks)]
    half = blocks // 2
    combos = list(itertools.combinations(range(blocks), half))
    pbo_hits = 0
    ranks = []
    for combo in combos:
        is_mask = np.zeros(blocks, dtype=bool)
        is_mask[list(combo)] = True
        is_df = pd.concat([idx_blocks[i] for i in range(blocks) if is_mask[i]])
        oos_df = pd.concat([idx_blocks[i] for i in range(blocks) if not is_mask[i]])
        is_sh = is_df.mean() / (is_df.std(ddof=1) + 1e-12)
        oos_sh = oos_df.mean() / (oos_df.std(ddof=1) + 1e-12)
        best = is_sh.idxmax()
        # percentile rank of the IS-best strategy in OOS (1=best)
        rank = float((oos_sh < oos_sh[best]).mean())
        ranks.append(rank)
        if rank <= 0.5:
            pbo_hits += 1
    ranks = np.array(ranks)
    pbo = pbo_hits / len(combos)
    return dict(blocks=blocks, splits=len(combos), n_strategies=N, pbo=round(pbo, 3),
                median_oos_rank=round(float(np.median(ranks)), 3),
                frac_oos_rank_gt_median=round(float((ranks > 0.5).mean()), 3))


def block_bootstrap(returns: pd.Series, block: int = 6, sims: int = 2000, seed: int = 7):
    r = returns.dropna().to_numpy(float)
    T = len(r)
    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(T / block)
    cagrs, sharps, dds = [], [], []
    for _ in range(sims):
        starts = rng.integers(0, T, size=n_blocks)
        seq = np.concatenate([np.take(r, np.arange(s, s + block) % T) for s in starts])[:T]
        cum = np.cumprod(1 + seq)
        cagrs.append((cum[-1] ** (12 / T) - 1) * 100)
        sharps.append(sharpe_monthly(seq) * math.sqrt(12))
        peak = np.maximum.accumulate(cum)
        dds.append(float(np.min(cum / peak - 1) * 100))
    def q(a, p):
        return round(float(np.percentile(a, p)), 2)
    return dict(
        cagr_p5=q(cagrs, 5), cagr_med=q(cagrs, 50), cagr_p95=q(cagrs, 95),
        sharpe_p5=q(sharps, 5), sharpe_med=q(sharps, 50), sharpe_p95=q(sharps, 95),
        maxDD_p5=q(dds, 5), maxDD_med=q(dds, 50), maxDD_p95=q(dds, 95),
    )


def uk_frozen_returns():
    L = pd.read_csv(ROOT / "data/market/panel/uk_large_monthly.csv", index_col=0, parse_dates=True)
    S = pd.read_csv(ROOT / "data/market/panel/uk_small_monthly.csv", index_col=0, parse_dates=True)
    L.index = pd.PeriodIndex(L.index, freq="M")
    S.index = pd.PeriodIndex(S.index, freq="M")
    P = pd.concat([L, S], axis=1); P = P.loc[:, ~P.columns.duplicated()]
    raw = P.pct_change(fill_method=None); bad = raw.abs() > 0.75
    keep = bad.sum()[lambda s: s <= 2].index
    R = raw[keep].where(~bad[keep])
    elig = pd.read_csv(ROOT / "data/market/panel/uk_elig.csv", index_col=0)
    elig["trend"] = elig.px > elig.ma200
    elig["score"] = 0.25 * elig.value_score + 0.5 * elig.growth_score + 0.25 * elig.quality_score
    d = elig[elig.trend].sort_values("score", ascending=False)
    picks, cnt = [], {}
    for t, row in d.iterrows():
        sec = row.sector or "U"
        if cnt.get(sec, 0) >= 3:
            continue
        picks.append(t); cnt[sec] = cnt.get(sec, 0) + 1
        if len(picks) >= 20:
            break
    names = [n for n in picks if n in R.columns]
    r = R[names]; av = r.notna(); c = av.sum(axis=1)
    ok = c >= max(1, int(len(names) * 0.5))
    w = av.div(c.replace(0, np.nan), axis=0).fillna(0).where(ok, 0)
    gross = (w * r.fillna(0)).sum(axis=1)
    turn = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    eq = (gross - turn * 25 / 1e4).where(ok)
    idx = pd.read_csv(ROOT / "data/market/panel/uk_indices_monthly.csv", index_col=0, parse_dates=True)
    idx.index = pd.PeriodIndex(idx.index, freq="M")
    isf = idx["ISF.L"].dropna(); isf_ma = isf.rolling(12).mean()
    iglt = load_ohlc_csv(ROOT / "data/market/etf/IGLT.L_monthly.csv").set_index("date")
    iglt.index = pd.PeriodIndex(iglt.index, freq="M")
    bond = iglt["adj_close"].groupby(level=0).last().pct_change(fill_method=None)
    df = pd.DataFrame({"eq": eq, "bond": bond}).dropna().loc["2009-01":]
    reg = np.where(isf.reindex(df.index) > isf_ma.reindex(df.index), df["eq"], df["bond"])
    return pd.Series(reg, index=df.index).dropna() * 0.9


def main():
    us_matrix = pd.read_csv(ROOT / "data/market/panel/beat_benchmark_returns_us.csv", index_col=0, parse_dates=True)
    us_idx = pd.to_datetime(us_matrix.index)
    us_matrix.index = us_idx
    us_full = us_matrix.loc["2018-08-01":"2026-12-31"].copy()
    us_frozen = us_full["quality_25_25_50|top12|cap2|vol15"].dropna() * 0.9
    out = {"us": {}, "uk": {}}
    print("=== US reliability ===")
    for n in (len(us_full.columns), 50, 144):
        d = dsr(us_frozen, us_full, n)
        print(f"DSR N={n}: prob={d['dsr_prob']} monthlySR={d['monthly_sr']} annSR={d['annual_sr']} skew={d['skew']} kurt={d['kurtosis']} T={d['months']}")
    out["us"]["dsr"] = dsr(us_frozen, us_full, len(us_full.columns))
    p = pbo_cscv(us_full, blocks=8)
    print("PBO/CSCV:", p)
    out["us"]["pbo"] = p
    bs = block_bootstrap(us_frozen)
    print("Block bootstrap (6m, 2000):", bs)
    out["us"]["bootstrap"] = bs

    print("\n=== UK reliability ===")
    uk_mat = pd.DataFrame(uk_series()).loc["2009-01":].fillna(0.0)
    uk_frozen = uk_frozen_returns()
    for n in (len(uk_mat.columns), 45, 120):
        d = dsr(uk_frozen, uk_mat, n)
        print(f"DSR N={n}: prob={d['dsr_prob']} monthlySR={d['monthly_sr']} annSR={d['annual_sr']} skew={d['skew']} kurt={d['kurtosis']} T={d['months']}")
    out["uk"]["dsr"] = dsr(uk_frozen, uk_mat, len(uk_mat.columns))
    p2 = pbo_cscv(uk_mat, blocks=10)
    print("PBO/CSCV:", p2)
    out["uk"]["pbo"] = p2
    bs2 = block_bootstrap(uk_frozen)
    print("Block bootstrap (6m, 2000):", bs2)
    out["uk"]["bootstrap"] = bs2

    (ROOT / "data/market/panel/reliability_test.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote {ROOT / 'data/market/panel/reliability_test.json'}")


if __name__ == "__main__":
    main()
