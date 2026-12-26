"""Evaluate execution policies on captured snapshots."""
from __future__ import annotations
import argparse, json, random
import numpy as np
from execution_capture import load_jsonl_snapshots
from execution_env import ExecutionEnv, ExecEnvConfig, ACTIONS

def run_policy(snaps, policy_fn, cfg: ExecEnvConfig):
    env=ExecutionEnv(snaps,cfg)
    obs=env.reset(); done=False; total=0.0
    while not done:
        a=policy_fn(obs, env)
        obs,r,done,info=env.step(a); total+=r
    rep=env.report()
    return {
        'reward': total,
        'filled_qty': rep.filled_qty,
        'completion_rate': rep.completion_rate,
        'shortfall_bps': rep.shortfall_bps,
        'n_fills': len(rep.fills),
        'avg_fill_price': rep.avg_fill_price,
    }

def policy_immediate(obs, env): return 1
def policy_twap(obs, env): return 1 if env.i % 1 == 0 else 0
def policy_wait_then_market(obs, env):
    t_left = obs[6]; return 0 if t_left > 0.2 else 1

def make_random(seed=0):
    rng=random.Random(seed)
    def p(obs, env): return rng.randrange(len(ACTIONS))
    return p

def evaluate_capture(path, side='buy', quantity=1000.0, fee_bps=0.0):
    snaps=load_jsonl_snapshots(path)
    cfg=ExecEnvConfig(side=side, quantity=quantity, fee_bps=fee_bps)
    policies={'immediate_market':policy_immediate,'twap_market':policy_twap,'wait_then_market':policy_wait_then_market,'random':make_random(0)}
    return {name: run_policy(snaps, fn, cfg) for name,fn in policies.items()}

def evaluate_captures(paths, side='buy', quantity=1000.0, fee_bps=0.0):
    per={}
    for path in paths:
        per[path]=evaluate_capture(path,side,quantity,fee_bps)
    # aggregate means per policy
    names=next(iter(per.values())).keys() if per else []
    agg={}
    for name in names:
        rows=[per[p][name] for p in per]
        agg[name]={k:(sum(r[k] for r in rows if r[k] is not None)/len(rows)) for k in rows[0].keys()}
        agg[name]['n_captures']=len(rows)
    return {'captures':per,'aggregate':agg}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--capture', action='append', required=True)
    ap.add_argument('--side', default='buy')
    ap.add_argument('--quantity', type=float, default=1000.0)
    ap.add_argument('--fee-bps', type=float, default=0.0)
    ap.add_argument('--out', default='')
    args=ap.parse_args()
    result=evaluate_captures(args.capture,args.side,args.quantity,args.fee_bps) if len(args.capture)>1 else evaluate_capture(args.capture[0],args.side,args.quantity,args.fee_bps)
    out=json.dumps(result, indent=2)
    if args.out: open(args.out,'w').write(out)
    print(out)
if __name__=='__main__': main()
