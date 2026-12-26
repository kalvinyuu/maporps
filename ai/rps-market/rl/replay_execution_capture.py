"""Replay execution baselines over a captured JSONL book file."""
from __future__ import annotations
import argparse, json
from execution_capture import load_jsonl_snapshots, replay_baselines

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--side', default='buy')
    ap.add_argument('--quantity', type=float, default=1000.0)
    ap.add_argument('--fee-bps', type=float, default=None)
    ap.add_argument('--limit-offset-bps', type=float, default=0.0)
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    snaps = load_jsonl_snapshots(args.capture)
    report = replay_baselines(snaps, side=args.side, quantity=args.quantity, fee_bps=args.fee_bps, limit_offset_bps=args.limit_offset_bps)
    text = json.dumps(report, indent=2)
    if args.out:
        with open(args.out, 'w') as f: f.write(text)
    print(text)

if __name__ == '__main__':
    main()
