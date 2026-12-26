"""Toy execution RL environment over captured book snapshots.

Purpose: controlled ablation scaffold for execution policies.
NOT a live trading environment. Uses conservative top-of-book fills.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from execution_baselines import BookSnapshot, _market_fill, _limit_cross_fill, summarize_execution, ParentOrder, Fill

ACTIONS = ["wait","market","limit_passive","limit_mid"]  # 0..3

@dataclass
class ExecEnvConfig:
    side: str = "buy"
    quantity: float = 1000.0
    fee_bps: float = 0.0
    max_steps: int | None = None
    spread_bps: float | None = None  # override snapshot spread (modelled sensitivity)
    randomize_spread_bps: tuple[float,float] | None = None
    randomize_fee_bps: tuple[float,float] | None = None
    seed: int = 0

class ExecutionEnv:
    def __init__(self, snapshots: list[BookSnapshot], config: ExecEnvConfig | None = None):
        if len(snapshots) < 2: raise ValueError("need >=2 snapshots")
        self.snapshots = snapshots
        self.cfg = config or ExecEnvConfig()
        self.n = len(snapshots)
        self.reset()

    def reset(self):
        self.i = 0
        self.remaining = float(self.cfg.quantity)
        self.fills: list[Fill] = []
        self.done = False
        self.rng = np.random.default_rng(getattr(self.cfg,'seed',0))
        self.ep_spread_bps = self.cfg.spread_bps
        if self.cfg.randomize_spread_bps:
            lo,hi = self.cfg.randomize_spread_bps
            self.ep_spread_bps = float(self.rng.uniform(lo,hi))
        self.ep_fee_bps = self.cfg.fee_bps
        if self.cfg.randomize_fee_bps:
            lo,hi = self.cfg.randomize_fee_bps
            self.ep_fee_bps = float(self.rng.uniform(lo,hi))
        return self._obs()

    def _snap(self, idx=None):
        s = self.snapshots[self.i if idx is None else idx]
        if self.ep_spread_bps is None: return s
        mid=s.mid; half=mid*self.ep_spread_bps/10000/2
        return BookSnapshot(s.ts_ms, mid-half, mid+half, s.bid_size, s.ask_size, s.last_trade)

    def _obs(self):
        s = self._snap()
        arrival = self._snap(0).mid
        t_left = (self.n - 1 - self.i) / max(1, self.n - 1)
        inv = self.remaining / max(1e-9, self.cfg.quantity)
        spread_bps = (s.spread / s.mid * 10000) if s.mid > 0 else 0.0
        # normalized features
        return np.array([
            s.bid / arrival, s.ask / arrival, s.mid / arrival,
            spread_bps / 100.0,
            min(s.bid_size / max(1.0,self.cfg.quantity), 10.0),
            min(s.ask_size / max(1.0,self.cfg.quantity), 10.0),
            t_left, inv,
            1.0 if self.cfg.side == 'buy' else 0.0,
        ], dtype=np.float32)

    def step(self, action: int):
        if self.done: raise RuntimeError("episode done")
        s = self._snap()
        qty = min(self.remaining, self.cfg.quantity / max(1, self.n - 1))  # slice cap
        fill = None
        fee_bps = self.ep_fee_bps
        if action == 1: # market slice
            fill = _market_fill(s, self.i, self.cfg.side, qty, fee_bps)
        elif action == 2: # passive limit (better price, only fills on favorable move)
            # passive: bid for buy / ask for sell; fills if next snapshot crosses it
            limit = s.bid if self.cfg.side=='buy' else s.ask
            # look ahead one snapshot for crossing (deterministic, uses env data)
            j = min(self.i+1, self.n-1)
            s_next = self._snap(j)
            fill = _limit_cross_fill(s_next, j, self.cfg.side, qty, limit, fee_bps)
            if fill: fill = Fill(fill.ts_ms, self.i, fill.side, fill.quantity, limit, fill.fee, 'limit_passive')
        elif action == 3: # aggressive limit at midpoint (may fill immediately at touch/mid cross)
            limit = s.mid
            fill = _limit_cross_fill(s, self.i, self.cfg.side, qty, limit, fee_bps)
            if fill is None:
                j = min(self.i+1, self.n-1)
                s_next = self._snap(j)
                fill = _limit_cross_fill(s_next, j, self.cfg.side, qty, limit, fee_bps)
                if fill: fill = Fill(fill.ts_ms, self.i, fill.side, fill.quantity, limit, fill.fee, 'limit_mid')
        # action 0 wait
        if fill:
            self.fills.append(fill)
            self.remaining -= fill.quantity
        self.i += 1
        terminal = self.i >= self.n - 1 or self.remaining <= 1e-9
        reward = 0.0
        if fill:
            arrival = self._snap(0).mid
            # reward negative shortfall contribution per fill
            if self.cfg.side == 'buy':
                reward -= ((fill.price - arrival) / arrival) * 10000 * (fill.quantity/self.cfg.quantity)
            else:
                reward -= ((arrival - fill.price) / arrival) * 10000 * (fill.quantity/self.cfg.quantity)
            reward -= (fill.fee / max(1e-9, arrival*self.cfg.quantity)) * 10000
        if terminal:
            self.done = True
            # penalty for unfilled
            reward -= 50.0 * (self.remaining / max(1e-9,self.cfg.quantity))
            # end-of-window mop up attempt for leftover (market) to measure completion realistically
            if self.remaining > 1e-9:
                s2 = self._snap()
                m = _market_fill(s2, self.i, self.cfg.side, self.remaining, fee_bps)
                if m:
                    self.fills.append(m); self.remaining -= m.quantity
                    arrival = self._snap(0).mid
                    if self.cfg.side == 'buy':
                        reward -= ((m.price - arrival) / arrival) * 10000 * (m.quantity/self.cfg.quantity)
                    else:
                        reward -= ((arrival - m.price) / arrival) * 10000 * (m.quantity/self.cfg.quantity)
                    reward -= (m.fee / max(1e-9, arrival*self.cfg.quantity)) * 10000
        return self._obs(), float(reward), self.done, {'remaining': self.remaining, 'n_fills': len(self.fills)}

    def _adjusted_snapshots(self):
        if self.ep_spread_bps is None: return self.snapshots
        return [self._snap(i) for i in range(len(self.snapshots))]

    def report(self):
        return summarize_execution(ParentOrder(side=self.cfg.side, quantity=self.cfg.quantity), self._adjusted_snapshots(), self.fills)
