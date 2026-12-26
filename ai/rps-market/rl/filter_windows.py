"""Filter near-duplicate execution windows by simple signature."""
from __future__ import annotations
import numpy as np

def window_signature(snaps):
    mids=np.array([s.mid for s in snaps], dtype=float)
    rets=np.diff(mids)/np.maximum(mids[:-1],1e-9)
    spread_bps=np.mean([(s.ask-s.bid)/max(s.mid,1e-9)*10000 for s in snaps])
    vol=float(np.std(rets)*10000) if len(rets) else 0.0
    trend=float((mids[-1]-mids[0])/max(mids[0],1e-9)*10000) if len(mids)>1 else 0.0
    depth=float(np.mean([s.bid_size+s.ask_size for s in snaps]))
    return np.array([spread_bps, vol, trend, np.log1p(depth)], dtype=float)

def filter_similar(windows, round_decimals=1, max_per_bucket=50):
    buckets={}
    kept=[]
    for w in windows:
        sig=window_signature(w)
        key=tuple(np.round(sig, round_decimals).tolist())
        buckets.setdefault(key,0)
        if buckets[key] < max_per_bucket:
            kept.append(w); buckets[key]+=1
    return kept, {'input':len(windows),'kept':len(kept),'buckets':len(buckets)}
