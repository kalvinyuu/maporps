"""Batch-capture Polymarket book snapshots from a manifest (public, no orders)."""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
from capture_polymarket_book import fetch_book, row_from_book
from execution_capture import SCHEMA_VERSION

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--iterations', type=int, default=30, help='snapshots per market per round')
    ap.add_argument('--interval', type=float, default=5.0)
    ap.add_argument('--rounds', type=int, default=1)
    ap.add_argument('--max-markets', type=int, default=0)
    args=ap.parse_args()
    manifest=json.loads(Path(args.manifest).read_text())
    markets=manifest.get('markets',[])
    if args.max_markets>0: markets=markets[:args.max_markets]
    out=Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    for r in range(args.rounds):
        for m in markets:
            token=m['token_id']; name=m.get('name','')
            out_path=out / f"{token[:12]}_round{r}.jsonl"
            meta={'schema':SCHEMA_VERSION,'source':'polymarket-clob','token_id':token,'market':name,'fee_bps':m.get('fee_bps_assumption'),'note':'public book capture; no orders'}
            if not out_path.exists(): out_path.write_text(json.dumps(meta, sort_keys=True)+'\n')
            for i in range(args.iterations):
                t0=time.time(); book=fetch_book(token, timeout=10.0); latency_ms=(time.time()-t0)*1000
                row=row_from_book(book, token, latency_ms, fee_bps=m.get('fee_bps_assumption'), market_name=name)
                with out_path.open('a') as f: f.write(json.dumps(row, sort_keys=True)+'\n')
                print(f'round={r} market={name[:40]} {i+1}/{args.iterations} bid={row["bid"]} ask={row["ask"]}', flush=True)
                if i < args.iterations-1: time.sleep(max(0.0,args.interval))
if __name__=='__main__': main()
