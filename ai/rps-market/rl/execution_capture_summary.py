"""Summarize a captured book JSONL for execution research."""
from __future__ import annotations
import argparse, json
from statistics import mean
from execution_capture import load_jsonl_snapshots

def summarize_capture(path: str) -> dict:
    snaps = load_jsonl_snapshots(path)
    if not snaps:
        return {'snapshots': 0}
    spreads = [s.spread for s in snaps]
    mids = [s.mid for s in snaps]
    bid_sizes = [s.bid_size for s in snaps]
    ask_sizes = [s.ask_size for s in snaps]
    lats = [s.latency_ms for s in snaps if s.latency_ms is not None]
    return {
        'snapshots': len(snaps),
        'start_ts_ms': snaps[0].ts_ms,
        'end_ts_ms': snaps[-1].ts_ms,
        'duration_s': (snaps[-1].ts_ms - snaps[0].ts_ms) / 1000.0,
        'mid_first': mids[0], 'mid_last': mids[-1],
        'spread_mean': mean(spreads), 'spread_min': min(spreads), 'spread_max': max(spreads),
        'bid_size_mean': mean(bid_sizes), 'ask_size_mean': mean(ask_sizes),
        'latency_ms_mean': mean(lats) if lats else None,
    }

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    out = json.dumps(summarize_capture(args.capture), indent=2)
    if args.out:
        with open(args.out,'w') as f: f.write(out)
    print(out)

if __name__ == '__main__':
    main()
