"""Capture equity/ETF quote snapshots to execution-capture JSONL (no orders).

Uses API key from environment/.env; never prints keys.
"""
from __future__ import annotations
import argparse, json, os, subprocess, time
from pathlib import Path
from execution_capture import SCHEMA_VERSION

def load_env():
    p=Path('.env')
    if not p.exists(): return
    for line in p.read_text().splitlines():
        line=line.strip()
        if not line or line.startswith('#') or '=' not in line: continue
        k,v=line.split('=',1); os.environ.setdefault(k,v)

def fetch_tiingo(symbol, token, timeout=10):
    url=f'https://api.tiingo.com/iex/?tickers={symbol}&token={token}'
    r=subprocess.run(['curl','-sS','-L','--max-time',str(int(timeout)),url],capture_output=True,text=True,check=True)
    data=json.loads(r.stdout)
    return data[0] if isinstance(data,list) and data else {}



def fetch_twelvedata(symbol, token, timeout=10):
    url=f'https://api.twelvedata.com/quote?symbol={symbol}&apikey={token}'
    r=subprocess.run(['curl','-sS','-L','--max-time',str(int(timeout)),url],capture_output=True,text=True,check=True)
    d=json.loads(r.stdout)
    return {'bid': d.get('bid'), 'ask': d.get('ask'), 'last': d.get('close') or d.get('price')}

def fetch_eodhd(symbol, token, timeout=10):
    sym=symbol if '.' in symbol else f'{symbol}.US'
    url=f'https://eodhd.com/api/real-time/{sym}?api_token={token}&fmt=json'
    r=subprocess.run(['curl','-sS','-L','--max-time',str(int(timeout)),url],capture_output=True,text=True,check=True)
    d=json.loads(r.stdout)
    return {'bid': d.get('bid') or d.get('close'), 'ask': d.get('ask') or d.get('close'), 'last': d.get('close')}

def fetch_yfinance(symbol, timeout=10):
    try:
        import yfinance as yf
        t=yf.Ticker(symbol)
        info=getattr(t,'fast_info',None)
        if info:
            return {'bid': getattr(info,'bid',None), 'ask': getattr(info,'ask',None), 'last': getattr(info,'last_price',None) or getattr(info,'lastPrice',None)}
    except Exception:
        pass
    # fallback: yahoo chart endpoint via curl
    url=f'https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1m&range=1d'
    r=subprocess.run(['curl','-sS','-L','--max-time',str(int(timeout)),url],capture_output=True,text=True,check=False)
    if r.returncode!=0: return {}
    try:
        d=json.loads(r.stdout)
        meta=d['chart']['result'][0]['meta']
        return {'bid': meta.get('bid'), 'ask': meta.get('ask'), 'last': meta.get('regularMarketPrice')}
    except Exception:
        return {}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--symbol', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--provider', default='tiingo', choices=['tiingo','yfinance','twelvedata','eodhd','auto'])
    ap.add_argument('--iterations', type=int, default=30)
    ap.add_argument('--interval', type=float, default=5.0)
    ap.add_argument('--timeout', type=float, default=10.0)
    ap.add_argument('--assumed-spread-bps', type=float, default=None, help='Modelled spread when quote bid/ask unavailable')
    args=ap.parse_args()
    load_env()
    out=Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    meta={'schema':SCHEMA_VERSION,'source':args.provider,'symbol':args.symbol,'note':'quote capture; no orders; bid/ask may be absent or stale'}
    if not out.exists(): out.write_text(json.dumps(meta, sort_keys=True)+'\n')
    for i in range(args.iterations):
        t0=time.time()
        provider=args.provider
        if provider=='auto':
            if os.environ.get('TWELVEDATA_API_KEY'): provider='twelvedata'
            elif os.environ.get('EODHD_API_KEY'): provider='eodhd'
            elif os.environ.get('TIINGO_API_KEY'): provider='tiingo'
            else: provider='yfinance'
        bsize=0.0; asize=0.0
        if provider=='tiingo':
            token=os.environ.get('TIINGO_API_KEY','')
            if not token: raise SystemExit('TIINGO_API_KEY not set')
            q=fetch_tiingo(args.symbol, token, timeout=args.timeout)
            bid=q.get('bidPrice'); ask=q.get('askPrice'); last=q.get('last') or q.get('tngoLast')
            bsize=q.get('bidSize') or 0.0; asize=q.get('askSize') or 0.0
        elif provider=='twelvedata':
            token=os.environ.get('TWELVEDATA_API_KEY','')
            if not token: raise SystemExit('TWELVEDATA_API_KEY not set')
            q=fetch_twelvedata(args.symbol, token, timeout=args.timeout)
            bid=q.get('bid'); ask=q.get('ask'); last=q.get('last')
        elif provider=='eodhd':
            token=os.environ.get('EODHD_API_KEY','')
            if not token: raise SystemExit('EODHD_API_KEY not set')
            q=fetch_eodhd(args.symbol, token, timeout=args.timeout)
            bid=q.get('bid'); ask=q.get('ask'); last=q.get('last')
        else:
            q=fetch_yfinance(args.symbol, timeout=args.timeout)
            bid=q.get('bid'); ask=q.get('ask'); last=q.get('last')
        latency_ms=(time.time()-t0)*1000
        bid=float(bid) if bid is not None else None
        ask=float(ask) if ask is not None else None
        last=float(last) if last is not None else None
        assumed=None
        if bid is None or ask is None or ask <= bid:
            mid=last or (bid if bid is not None else 0.0) or (ask if ask is not None else 0.0)
            if args.assumed_spread_bps is not None and mid > 0:
                half = mid * args.assumed_spread_bps / 10000 / 2
                bid = mid - half; ask = mid + half; assumed=args.assumed_spread_bps
            else:
                bid=mid; ask=mid
        row={'schema_row':'book_snapshot','ts_ms':int(time.time()*1000),'symbol':args.symbol,'bid':bid,'ask':ask,
             'bid_size':float(bsize),'ask_size':float(asize),'last_trade':last,'latency_ms':latency_ms,'fee_bps':None,
             'spread_model':'assumed_bps' if assumed is not None else ('quote' if bsize or asize else 'none'),
             'assumed_spread_bps':assumed}
        with out.open('a') as f: f.write(json.dumps(row, sort_keys=True)+'\n')
        print(f'[{i+1}/{args.iterations}] {args.symbol} bid={bid} ask={ask} last={last} latency_ms={latency_ms:.0f}', flush=True)
        if i < args.iterations-1: time.sleep(max(0.0,args.interval))
if __name__=='__main__': main()
