"""Deterministic analyst agent: daily brief, position-change reasons, anomalies.

No network / no LLM calls: it only narrates cached model state and flags
anomalies from structured checks. That makes it reproducible and avoids letting
a language layer pick trades.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_HISTORY = ROOT / "data/market/panel/mappo_allocator_weights.csv"
SLEEVES = ["commodity", "stocks", "crypto"]


def _format_weights(weights: dict) -> str:
    return " / ".join(f"{k} {float(v) * 100:.0f}%" for k, v in weights.items())


def _change_reason(sleeve: str, delta: float, info: dict, regime: str) -> str:
    ret12 = info.get("ret_12")
    vol12 = info.get("vol_12")
    dd12 = info.get("drawdown_12")
    parts = []
    if delta > 0.005:
        action = "added"
        if ret12 is not None:
            parts.append(f"12m trend {ret12 * 100:+.0f}%")
        if vol12 is not None:
            parts.append(f"vol {vol12 * 100:.0f}%")
    elif delta < -0.005:
        action = "trimmed"
        if ret12 is not None and ret12 < 0:
            parts.append(f"12m trend {ret12 * 100:+.0f}% weak")
        elif ret12 is not None:
            parts.append(f"12m trend still {ret12 * 100:+.0f}%")
        if vol12 is not None:
            parts.append(f"vol {vol12 * 100:.0f}%")
        if dd12 is not None and dd12 < -0.15:
            parts.append(f"drawdown {dd12 * 100:.0f}%")
    else:
        action = "held"
        if ret12 is not None:
            parts.append(f"12m trend {ret12 * 100:+.0f}%")
        if vol12 is not None:
            parts.append(f"vol {vol12 * 100:.0f}%")
    if regime:
        parts.append(f"{regime} regime")
    return f"{sleeve} {action} {delta:+.0%}: " + ", ".join(parts)


def analyze_payload(payload: dict) -> dict:
    latest = payload.get("latest", {})
    weights = {k: float(v) for k, v in latest.get("weights", {}).items()}
    cash = float(latest.get("cash", 1.0 - sum(weights.values())))
    regime = latest.get("regime", {})
    sleeve_info = latest.get("sleeves", {})
    changes: list[str] = []
    previous: dict | None = None
    if WEIGHTS_HISTORY.exists():
        try:
            hist = pd.read_csv(WEIGHTS_HISTORY)
            if len(hist) >= 2:
                row = hist.iloc[-2]
                previous = {s: float(row[s]) for s in SLEEVES if s in row}
        except Exception:
            previous = None
    if previous:
        for sleeve in SLEEVES:
            delta = weights.get(sleeve, 0.0) - previous.get(sleeve, 0.0)
            if abs(delta) > 0.005:
                changes.append(
                    _change_reason(
                        sleeve,
                        delta,
                        sleeve_info.get(sleeve, {}),
                        str(regime.get("regime", "")),
                    )
                )
    if not changes:
        changes.append("No sleeve weight changed this month.")

    anomalies: list[dict] = []
    crypto = weights.get("crypto", 0.0)
    if crypto >= 0.0999:
        anomalies.append(
            {
                "severity": "info",
                "code": "crypto_cap_binding",
                "text": "Crypto is at the 10% guardrail cap; further crypto signal is blocked/redistributed.",
            }
        )
    if cash > 0.5:
        anomalies.append(
            {
                "severity": "warn",
                "code": "high_cash",
                "text": f"Cash is {cash * 100:.0f}% — the model is defensive; check whether that matches the regime.",
            }
        )
    confidence = float(regime.get("confidence", 0.0) or 0.0)
    if confidence < 0.6:
        anomalies.append(
            {
                "severity": "info",
                "code": "low_regime_confidence",
                "text": f"Regime confidence is low ({confidence:.2f}); allocations are mixed/defensive.",
            }
        )
    # Data staleness check against the latest completed month.
    as_of = str(latest.get("as_of", ""))
    if as_of:
        try:
            as_of_period = pd.Period(as_of, freq="M")
            now_period = pd.Period(datetime.now(timezone.utc).strftime("%Y-%m"), freq="M")
            lag = (now_period - as_of_period).n
            if lag > 1:
                anomalies.append(
                    {
                        "severity": "warn",
                        "code": "stale_signal",
                        "text": f"Latest evaluated weight row is {as_of} ({lag} months behind current month); refresh caches/monthly run.",
                    }
                )
        except Exception:
            pass
    risk = payload.get("risk_overlay", {})
    if not risk.get("ok", True):
        anomalies.append(
            {
                "severity": "critical",
                "code": "risk_overlay_breach",
                "text": "Risk overlay has failing checks: "
                + ", ".join(c["name"] for c in risk.get("alerts", [])),
            }
        )
    for row in payload.get("paper_ledgers", []):
        if not row.get("reconciliation_ok", True):
            anomalies.append(
                {
                    "severity": "critical",
                    "code": "paper_reconciliation",
                    "text": f"Paper ledger {row['ledger']} failed reconciliation.",
                }
            )
        nav = row.get("nav")
        if isinstance(nav, (int, float)) and nav < 0.90:
            anomalies.append(
                {
                    "severity": "warn",
                    "code": "paper_drawdown",
                    "text": f"Paper ledger {row['ledger']} nav {nav:.3f} is below 0.90.",
                }
            )
    metrics = payload.get("headline_metrics", {})
    m_test = metrics.get("mappo_test", {})
    t_test = metrics.get("teacher_test", {})
    if (
        m_test.get("cagr") is not None
        and t_test.get("cagr") is not None
        and float(m_test["cagr"]) < float(t_test["cagr"]) * 0.8
    ):
        anomalies.append(
            {
                "severity": "info",
                "code": "model_lags_teacher",
                "text": (
                    f"MAPPO test CAGR {float(m_test['cagr']) * 100:.1f}% trails "
                    f"capped teacher {float(t_test['cagr']) * 100:.1f}%; keep research-only."
                ),
            }
        )
    audit = payload.get("audit", {})
    if audit.get("survivorship_bias_detected"):
        anomalies.append(
            {
                "severity": "info",
                "code": "survivorship_bias_detected",
                "text": audit.get("headline", "Survivorship bias detected in current-constituent panel."),
            }
        )

    risk_engine = payload.get("risk_engine", {})
    guardrail_counts = {}
    if risk_engine:
        guardrail_counts = risk_engine.get("intervention_counts", {})
    changes_text = "; ".join(changes)
    tldr = [
        f"{regime.get('regime', 'unknown')} regime at {confidence:.2f} confidence; "
        f"book {_format_weights(weights)} / cash {cash * 100:.0f}%.",
        changes[0],
        f"Risk overlay {'OK' if risk.get('ok', True) else 'ALERT'}; "
        f"guardrail interventions {guardrail_counts or 'none'}.",
    ]
    if audit.get("survivorship_bias_detected"):
        tldr.append(
            f"Self-audit caught survivorship bias: {audit.get('headline', '')}"
        )
    return {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tldr": tldr,
        "regime": regime,
        "weights": weights,
        "cash": cash,
        "position_changes": changes,
        "position_changes_text": changes_text,
        "recent_trade_reasons": payload.get("risk_engine", {})
        .get("results", {})
        .get("mappo_recent_reasons", []),
        "anomalies": anomalies,
        "guardrail_interventions": guardrail_counts,
        "risk_ok": risk.get("ok", True),
        "audit": audit,
    }


def render_brief(report: dict, payload: dict) -> str:
    lines = [
        f"# RPS Market Lab — Analyst Brief ({datetime.now(timezone.utc).date()})",
        "",
        "> Research and paper only. No live capital. Advisory narrative only.",
        "",
        "## TL;DR",
    ]
    for item in report["tldr"]:
        lines.append(f"- {item}")
    lines += ["", "## Regime & model book"]
    regime = report["regime"]
    latest = payload.get("latest", {})
    lines += [
        f"- Regime: **{regime.get('regime', 'unknown')}** "
        f"(confidence {regime.get('confidence', '—')}, breadth "
        f"{regime.get('breadth_12m', '—')}, avg corr {regime.get('avg_corr_12m', '—')})",
        f"- Book: {_format_weights(report['weights'])} / cash {report['cash'] * 100:.0f}%",
        f"- Reason: {latest.get('reason', '—')}",
        "",
        "## Position changes & plain-English reasons",
    ]
    for change in report["position_changes"]:
        lines.append(f"- {change}")
    if report.get("recent_trade_reasons"):
        lines += ["", "Recent guardrail-managed trades:"]
        for item in report["recent_trade_reasons"]:
            for reason in item.get("reasons", []):
                lines.append(f"- {item.get('date', '—')} · {reason}")
    lines += ["", "## Risk guardrails"]
    risk = payload.get("risk_overlay", {})
    lines.append(f"- Overlay status: **{'OK' if risk.get('ok') else 'ALERT'}**")
    for check in risk.get("checks", []):
        lines.append(
            f"- {check['status'].upper()} · {check['name']}: {check['value']} "
            f"(limit {check['limit']})"
        )
    re = payload.get("risk_engine", {})
    if re:
        lines.append(
            f"- Guardrail intervention counts: {json.dumps(report.get('guardrail_interventions', {}))}"
        )
        for period_key in ("mappo_full", "mappo_test"):
            block = re.get("results", {}).get(period_key)
            if block:
                raw = block.get("raw", {})
                man = block.get("managed", {})
                lines.append(
                    f"- {period_key}: raw CAGR {raw.get('cagr', 0) * 100:.1f}% / "
                    f"Sharpe {raw.get('sharpe', 0):.2f} / DD {raw.get('max_drawdown', 0) * 100:.1f}% → "
                    f"risk-managed {man.get('cagr', 0) * 100:.1f}% / "
                    f"{man.get('sharpe', 0):.2f} / {man.get('max_drawdown', 0) * 100:.1f}%"
                )
        latest_decision = re.get("latest", {})
        for reason in latest_decision.get("reasons", []):
            lines.append(f"- {reason}")
    lines += ["", "## Anomalies & attention"]
    if report["anomalies"]:
        for anomaly in report["anomalies"]:
            lines.append(f"- [{anomaly['severity'].upper()}] {anomaly['text']}")
    else:
        lines.append("- None flagged.")
    audit = report.get("audit", {})
    if audit:
        lines += [
            "",
            "## Self-audit core",
            f"- Survivorship bias detected: **{audit.get('survivorship_bias_detected')}** "
            f"(gap {audit.get('bias_gap_cagr', 0) * 100:.1f} pp CAGR)",
            f"- Member-month coverage: {audit.get('member_month_coverage_pct', '—')}%",
            f"- Rejected/graveyard strategies: {audit.get('rejected_count', '—')}",
            f"- {audit.get('headline', '')}",
        ]
        for gate in audit.get("gates", []):
            lines.append(
                f"- Gate {gate['gate']}: **{gate['result']}** — {gate['detail']}"
            )
    lines += ["", "## Paper ledgers"]
    for row in payload.get("paper_ledgers", []):
        nav = row.get("nav")
        nav_text = f"{nav:.4f}" if isinstance(nav, (int, float)) else "—"
        lines.append(
            f"- `{row['ledger']}`: nav {nav_text}, positions {row['positions']}, "
            f"recon {'OK' if row['reconciliation_ok'] else 'FAIL'}"
        )
    lines += ["", "## Strategy graveyard / audit"]
    for item in payload.get("strategies", []):
        lines.append(
            f"- **{item['name']}** [{item['status']}] — {item['metrics']}. {item['note']}"
        )
    return "\n".join(lines) + "\n"
