"""Inference wrapper for the unified market model artifact."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from systematic_strategy import breakout_signal, risk_parity_positions_from_signal

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_PATH = ROOT / "weights/unified_market_model.json"


class UnifiedMarketModel:
    def __init__(self, artifact: dict):
        self.artifact = artifact
        self.signal_component = artifact["components"]["commodity_breakout_24m"]

    @classmethod
    def load(cls, path: str | Path = ARTIFACT_PATH) -> "UnifiedMarketModel":
        return cls(json.loads(Path(path).read_text()))

    def target_weights(self, close: pd.DataFrame) -> pd.DataFrame:
        params = self.signal_component["params"]
        signal = breakout_signal(
            close, (int(params["lookback_months"]),)
        )
        positions = risk_parity_positions_from_signal(
            close,
            signal,
            target_vol=float(params["target_vol"]),
            vol_window=int(params.get("vol_window", 12)),
            cov_window=int(params.get("cov_window", 36)),
            max_gross=float(params["max_gross"]),
            periods_per_year=float(params.get("periods_per_year", 12.0)),
        )
        gate_config = self.artifact.get("inference", {}).get("gate")
        if gate_config:
            raise RuntimeError(
                f"gate {gate_config!r} is configured but no active gate weights are loaded"
            )
        return positions.clip(lower=0.0)
