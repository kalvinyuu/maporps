"""Expanded research panel constants.

Adds 50 liquid US stocks across financials, health, tech, industrials,
utilities, REITs, energy and materials to the 50-stock smart-rebalance
universe. Monthly bars cover 10 years; daily bars cover the free 5-year cap.
"""

from __future__ import annotations

from research_smart_rebalance import EXPANDED_UNIVERSE

EXTRA_STOCKS = [
    "WFC", "GS", "BLK", "AXP", "SCHW", "C", "USB", "PNC",
    "PEP", "UNH", "ABT", "TMO", "MRK", "GILD", "AMGN", "BMY",
    "TSLA", "AVGO", "AMD", "QCOM", "TXN", "ORCL", "CRM", "ADBE", "NFLX", "PYPL", "TMUS",
    "UNP", "HON", "UPS", "RTX", "GE", "MMM", "NOC",
    "SO", "AEP", "D", "EXC", "XEL",
    "O", "PLD", "AMT", "SPG", "PSA",
    "EOG", "OXY", "VLO", "MPC", "PSX",
    "ECL",
]
WIDER_STOCKS = EXPANDED_UNIVERSE + EXTRA_STOCKS
