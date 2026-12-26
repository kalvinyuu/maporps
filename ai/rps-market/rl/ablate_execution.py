"""Ablation harness: random-init vs optional pretrained-init execution BC.

NOT a claim of real-world improvement. Requires enough captured windows.
"""
from __future__ import annotations
import argparse, json, os
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from execution_capture import load_jsonl_snapshots
from execution_env import ExecutionEnv, ExecEnvConfig, ACTIONS
from evaluate_execution import evaluate_capture
from train_execution_bc import BCPolicy, collect, evaluate, teacher_action

def train_bc(snaps, cfg, epochs=100, init_payload=None, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    X,y=collect(snaps,cfg,episodes=100)
    model=BCPolicy(X.shape[1], len(ACTIONS))
    if init_payload:
        sd={k:torch.tensor(v) for k,v in init_payload['state_dict'].items()}
        model.load_state_dict(sd, strict=False)
    opt=optim.Adam(model.parameters(), lr=1e-3)
    loss_fn=nn.CrossEntropyLoss()
    X_t=torch.tensor(X); y_t=torch.tensor(y)
    for _ in range(epochs):
        logits=model(X_t); loss=loss_fn(logits,y_t)
        opt.zero_grad(); loss.backward(); opt.step()
    return model, float(loss.item()), len(y)

def eval_model(model,snaps,cfg):
    return evaluate(model,snaps,cfg)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--train-capture', action='append', required=True)
    ap.add_argument('--test-capture', action='append', required=True)
    ap.add_argument('--init', default='', help='optional pretrained weights payload JSON')
    ap.add_argument('--out', default='')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--side', default='buy')
    ap.add_argument('--quantity', type=float, default=1000.0)
    ap.add_argument('--fee-bps', type=float, default=0.0)
    args=ap.parse_args()
    cfg=ExecEnvConfig(side=args.side, quantity=args.quantity, fee_bps=args.fee_bps)
    train_snaps=[]
    for p in args.train_capture: train_snaps.extend(load_jsonl_snapshots(p))
    init_payload=json.load(open(args.init)) if args.init else None
    rand_model, rand_loss, n = train_bc(train_snaps,cfg,epochs=args.epochs,init_payload=None,seed=0)
    res={'n_train_samples':n,'train_captures':args.train_capture,'test_captures':args.test_capture,'baselines':{},'random_init_bc':{},'pretrained_init_bc':None}
    if init_payload:
        pre_model, pre_loss, _ = train_bc(train_snaps,cfg,epochs=args.epochs,init_payload=init_payload,seed=0)
        res['pretrained_init_bc']={'train_loss':pre_loss}
    res['random_init_bc']['train_loss']=rand_loss
    # evaluate per test capture
    for p in args.test_capture:
        snaps=load_jsonl_snapshots(p)
        res['baselines'][p]=evaluate_capture(p,args.side,args.quantity,args.fee_bps)
        res['random_init_bc'][p]=eval_model(rand_model,snaps,cfg)
        if init_payload:
            res['pretrained_init_bc'][p]=eval_model(pre_model,snaps,cfg)
    out=json.dumps(res, indent=2)
    if args.out: open(args.out,'w').write(out)
    print(out)
if __name__=='__main__': main()
