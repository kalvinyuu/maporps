"""Convert OHLCV bars into synthetic execution windows (modelled spread).

Use for scale testing/ablation only; not observed bid/ask depth.
"""
from __future__ import annotations
import csv
from pathlib import Path
from execution_baselines import BookSnapshot

def load_bars(path):
    rows=[]
    with open(path) as f:
        for r in csv.DictReader(f):
            try:
                rows.append({'date':r['date'],'open':float(r['open']),'high':float(r['high']),'low':float(r['low']),'close':float(r['close'])})
            except Exception:
                continue
    return rows

def bars_to_snapshots(rows, assumed_spread_bps=5.0, size=10000.0):
    snaps=[]
    for i,r in enumerate(rows):
        mid=r['close']
        half=mid*assumed_spread_bps/10000/2
        snaps.append(BookSnapshot(ts_ms=i, bid=mid-half, ask=mid+half, bid_size=size, ask_size=size, last_trade=mid))
    return snaps

def windows_from_csv(path, window=30, step=10, assumed_spread_bps=5.0, size=10000.0):
    bars=load_bars(path)
    snaps=bars_to_snapshots(bars, assumed_spread_bps=assumed_spread_bps, size=size)
    out=[]
    for start in range(0, max(0,len(snaps)-window+1), step):
        out.append(snaps[start:start+window])
    return out
