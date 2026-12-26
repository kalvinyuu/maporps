"""Tiny BC baseline for execution env (teacher=TWAP market-slice)."""
from __future__ import annotations
import argparse, json, os
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from execution_capture import load_jsonl_snapshots
from execution_env import ExecutionEnv, ExecEnvConfig, ACTIONS

class BCPolicy(nn.Module):
    def __init__(self, obs_dim, n_actions):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(obs_dim,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,n_actions))
    def forward(self,x): return self.net(x)

def teacher_action(obs): return 1 # TWAP market-slice


def collect(snaps,cfg,episodes=50):
    obs=[]; acts=[]
    for _ in range(episodes):
        env=ExecutionEnv(snaps,cfg); o=env.reset(); done=False
        while not done:
            a=teacher_action(o); obs.append(o); acts.append(a)
            o,r,done,info=env.step(a)
    return np.array(obs), np.array(acts)


def evaluate(model,snaps,cfg):
    env=ExecutionEnv(snaps,cfg); o=env.reset(); done=False; total=0.0
    with torch.no_grad():
        while not done:
            logits=model(torch.tensor(o).unsqueeze(0))
            a=int(torch.argmax(logits,dim=-1).item())
            o,r,done,info=env.step(a); total+=r
    rep=env.report()
    return {'reward':total,'shortfall_bps':rep.shortfall_bps,'completion_rate':rep.completion_rate,'n_fills':len(rep.fills)}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--capture', required=True)
    ap.add_argument('--out', default='rps-market/weights/execution_bc.json')
    ap.add_argument('--epochs', type=int, default=100)
    ap.add_argument('--side', default='buy')
    ap.add_argument('--quantity', type=float, default=1000.0)
    ap.add_argument('--fee-bps', type=float, default=0.0)
    args=ap.parse_args()
    snaps=load_jsonl_snapshots(args.capture)
    cfg=ExecEnvConfig(side=args.side, quantity=args.quantity, fee_bps=args.fee_bps)
    X,y=collect(snaps,cfg,episodes=100)
    model=BCPolicy(X.shape[1], len(ACTIONS))
    opt=optim.Adam(model.parameters(), lr=1e-3)
    loss_fn=nn.CrossEntropyLoss()
    X_t=torch.tensor(X); y_t=torch.tensor(y)
    for ep in range(args.epochs):
        logits=model(X_t); loss=loss_fn(logits,y_t)
        opt.zero_grad(); loss.backward(); opt.step()
    metrics=evaluate(model,snaps,cfg)
    payload={'obs_dim':int(X.shape[1]),'n_actions':len(ACTIONS),'state_dict':{k:v.tolist() for k,v in model.state_dict().items()},'metrics':metrics,'n_samples':int(len(y))}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out,'w') as f: json.dump(payload,f)
    print(json.dumps({'loss':float(loss.item()), 'metrics':metrics, 'n_samples':int(len(y))}, indent=2))

if __name__=='__main__': main()
