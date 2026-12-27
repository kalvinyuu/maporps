"""Named core agents for the Math / Stats branch.

Five arbitrary modern names, deterministically sampled for maporps on
2026-12-27. Each binds to a research role (docs/ROLES.md), an RPS persona
temperament (docs/AGENTS.md), and a concrete stats_methods.py evaluation tool.
No LLM calls, no learned weights: these are callable role dispatchers.
"""
from __future__ import annotations

from typing import Callable

from stats_methods import (
    bootstrap_ci,
    calibration,
    monte_carlo,
    seed_gate,
    survivorship_gap,
    tail_risk,
)


def _auditor(experiment: dict) -> dict:
    gap = survivorship_gap(experiment["biased"], experiment["pit"])
    tail = tail_risk(experiment["values"], q=0.05)
    return {"survivorship": gap, "tail": tail, "reject": gap["bias_detected"]}


def _verifier(experiment: dict) -> dict:
    return seed_gate(
        experiment["baseline"],
        experiment["candidates"],
        min_frac=experiment.get("min_frac", 0.5),
    )


def _teacher(experiment: dict) -> dict:
    return {
        "ci": bootstrap_ci(experiment["values"], seed=experiment.get("seed", 0)),
        "monte_carlo": monte_carlo(experiment["values"], seed=experiment.get("seed", 0)),
    }


def _researcher(experiment: dict) -> dict:
    return {
        "summary": experiment.get("summary"),
        "calibration": calibration(experiment["probs"], experiment["outcomes"]),
    }


def _publisher(experiment: dict) -> dict:
    return {
        "verdict": experiment.get("verdict"),
        "evidence": experiment.get("evidence"),
        "limitations": experiment.get("limitations"),
    }


AGENTS: dict[str, dict] = {
    "Ezra": {
        "role": "Auditor",
        "persona": "Nash (equilibrium, variance penalty)",
        "tool": _auditor,
        "branch": "Math / Stats",
    },
    "Maya": {
        "role": "Verifier",
        "persona": "Bayes (posterior, confidence sharpening)",
        "tool": _verifier,
        "branch": "Math / Stats",
    },
    "Milo": {
        "role": "Teacher",
        "persona": "Kelly (bankroll, log growth)",
        "tool": _teacher,
        "branch": "Math / Stats",
    },
    "Amina": {
        "role": "Researcher",
        "persona": "Vega (volatility, variance seeking)",
        "tool": _researcher,
        "branch": "Math / Stats",
    },
    "Zara": {
        "role": "Publisher",
        "persona": "Ada (algorithm, expected value)",
        "tool": _publisher,
        "branch": "Math / Stats",
    },
}


def run(name: str, experiment: dict) -> dict:
    """Dispatch an experiment through one named agent's role tool."""
    if name not in AGENTS:
        raise KeyError(f"unknown agent {name!r}; expected one of {list(AGENTS)}")
    tool: Callable[[dict], dict] = AGENTS[name]["tool"]
    return tool(experiment)
