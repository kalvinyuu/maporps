"""Build the market-lab dashboard, daily brief and strategy audit registry.

Reads cached research/paper result JSONs (no network calls) and writes:
  reports/dashboard.json   structured data
  reports/dashboard.html   static self-contained dashboard
  reports/daily_brief.md   short daily narrative + risk checks

Run:
  python3 rl/build_dashboard.py
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
from pathlib import Path

from analyst_agent import analyze_payload, render_brief

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/market"
PANEL = DATA / "panel"
PAPER = DATA / "paper"
REPORTS = ROOT / "reports"


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def fmt_pct(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.{digits}f}%"


def fmt_num(value: float | None, digits: int = 2) -> str:
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def strategy_registry(
    commodity: dict,
    pit: dict,
    mappo: dict,
) -> list[dict]:
    baseline = commodity.get("baseline 24m 20% vol", {})
    pit_results = pit.get("results", {})
    survivor20 = pit_results.get("survivor_top20", {})
    pit20 = pit_results.get("pit_top20_missing_zero", {})
    mappo_full = mappo.get("full", {})
    mappo_test = mappo.get("test", {})
    teacher_test = mappo.get("teacher_test", {})
    return [
        {
            "name": "Commodity breakout 24m",
            "status": "active_paper",
            "badges": ["cost stressed", "random stress", "FRED 1997+", "20 futures cross-check", "forward paper"],
            "metrics": (
                f"CAGR {fmt_pct(baseline.get('cagr'))} · Sharpe "
                f"{fmt_num(baseline.get('sharpe'))} · DD "
                f"{fmt_pct(baseline.get('max_drawdown'))}"
            ),
            "note": "17 ETFs, next-open, 25 bps; 20-futures panel confirms edge; unified artifact active; residual ETF/roll risk.",
        },
        {
            "name": "PIT S&P 500 momentum top20",
            "status": "rejected",
            "badges": ["survivorship bias caught", "PIT tested"],
            "metrics": (
                f"survivor {fmt_pct(survivor20.get('cagr'))} vs PIT "
                f"{fmt_pct(pit20.get('cagr'))} · PIT Sharpe "
                f"{fmt_num(pit20.get('sharpe'))}"
            ),
            "note": "Current-constituent edge collapses under historical membership; paused.",
        },
        {
            "name": "MAPPO market allocator (10% crypto cap)",
            "status": "research",
            "badges": ["MAPPO", "walk-forward", "10% crypto cap", "explainable"],
            "metrics": (
                f"full {fmt_pct(mappo_full.get('cagr'))} / Sh "
                f"{fmt_num(mappo_full.get('sharpe'))}; test "
                f"{fmt_pct(mappo_test.get('cagr'))} / Sh "
                f"{fmt_num(mappo_test.get('sharpe'))}"
            ),
            "note": (
                f"BC+MAPPO; teacher test {fmt_pct(teacher_test.get('cagr'))} / Sh "
                f"{fmt_num(teacher_test.get('sharpe'))}. Not promoted yet."
            ),
        },
        {
            "name": "Inverse-vol 15% 3-sleeve + 10% crypto cap",
            "status": "research",
            "badges": ["walk-forward", "cost stressed", "crypto cap 10%"],
            "metrics": (
                f"teacher test {fmt_pct(teacher_test.get('cagr'))} / Sh "
                f"{fmt_num(teacher_test.get('sharpe'))}"
            ),
            "note": "Simple benchmark remains competitive; default crypto capped at 10%.",
        },
        {
            "name": "US300 stock momentum / ranker",
            "status": "rejected",
            "badges": ["survivorship bias", "PIT failed"],
            "metrics": "old US300 ranker test 36% CAGR but biased universe",
            "note": "Do not promote; PIT retrain did not beat simple EW on unseen midcaps.",
        },
        {
            "name": "Meta allocator (learned blend)",
            "status": "rejected",
            "badges": ["cost tested", "failed baseline"],
            "metrics": "test 32% CAGR vs 50/50 47%",
            "note": "Did not beat simple static blends; removed from paper.",
        },
        {
            "name": "Volatility ETPs",
            "status": "rejected",
            "badges": ["negative carry", "extreme DD"],
            "metrics": "EW -24% CAGR / -95% DD",
            "note": "Structural decay; do not trade with momentum rules.",
        },
        {
            "name": "Crypto monthly momentum / 12m trend",
            "status": "rejected",
            "badges": ["high volatility", "cap 10%"],
            "metrics": "6-major EW Sharpe 0.77 / -69% DD",
            "note": "Not a core return engine; capped at 10% inside allocator by default.",
        },
        {
            "name": "Bonds 4-sleeve inverse-vol",
            "status": "rejected",
            "badges": ["crowding", "low return"],
            "metrics": "4-sleeve inverse-vol ~10.5% CAGR / 0.94 Sharpe",
            "note": "Low-vol bonds dominated inverse-vol weights; static mix only.",
        },
        {
            "name": "Trending microcaps (Phantom-style)",
            "status": "research",
            "badges": ["forward archive only", "no backtest", "high rug risk"],
            "metrics": "1 snapshot captured · top 10 tokens",
            "note": "Snapshot collector running; paper-only after archive grows.",
        },
    ]


def risk_overlay(
    latest: dict,
    mappo: dict,
    daily_marks: dict,
) -> dict:
    weights = latest.get("weights", {})
    checks = []
    crypto_weight = float(weights.get("crypto", 0.0))
    checks.append(
        {
            "name": "Crypto sleeve cap ≤ 10%",
            "value": f"{crypto_weight * 100:.1f}%",
            "limit": "10.0%",
            "status": "pass" if crypto_weight <= 0.1000001 else "fail",
        }
    )
    gross = sum(float(v) for v in weights.values())
    checks.append(
        {
            "name": "Gross exposure ≤ 100%",
            "value": f"{gross * 100:.1f}%",
            "limit": "100%",
            "status": "pass" if gross <= 1.0000001 else "fail",
        }
    )
    test_dd = float(mappo.get("test", {}).get("max_drawdown", 0.0) or 0.0)
    checks.append(
        {
            "name": "Model test drawdown budget",
            "value": f"{test_dd * 100:.1f}%",
            "limit": "≥ -20.0%",
            "status": "pass" if test_dd >= -0.20 else "fail",
        }
    )
    recon_errors = []
    for ledger, summary in daily_marks.get("ledgers", {}).items():
        if summary.get("reconciliation_errors"):
            recon_errors.append(ledger)
    checks.append(
        {
            "name": "Paper ledger reconciliation",
            "value": "all OK" if not recon_errors else ", ".join(recon_errors),
            "limit": "0 errors",
            "status": "pass" if not recon_errors else "fail",
        }
    )
    paper_alert = False
    for ledger, summary in daily_marks.get("ledgers", {}).items():
        if summary.get("positions", 0) and float(summary.get("nav", 1.0)) < 0.85:
            paper_alert = True
    checks.append(
        {
            "name": "Paper kill-switch (nav ≥ 0.85)",
            "value": "no breach" if not paper_alert else "breached",
            "limit": "nav ≥ 0.85",
            "status": "pass" if not paper_alert else "fail",
        }
    )
    alerts = [c for c in checks if c["status"] == "fail"]
    return {
        "budget": {
            "target_vol": "15%",
            "crypto_cap": "10%",
            "max_drawdown_budget": "-20% test",
            "cost_bps": "25 bps/side",
            "max_gross": "100%",
        },
        "checks": checks,
        "alerts": alerts,
        "ok": not alerts,
    }


def audit_core(
    commodity: dict,
    pit: dict,
    mappo: dict,
    registry: list[dict],
) -> dict:
    pit_results = pit.get("results", {})
    survivor20 = pit_results.get("survivor_top20", {})
    pit20 = pit_results.get("pit_top20_missing_zero", {})
    survivor_cagr = survivor20.get("cagr")
    pit_cagr = pit20.get("cagr")
    bias_gap = (
        float(survivor_cagr) - float(pit_cagr)
        if survivor_cagr is not None and pit_cagr is not None
        else 0.0
    )
    bias_detected = bias_gap > 0.05
    rejected = [item for item in registry if item["status"] == "rejected"]
    graveyard = [
        {
            "strategy": item["name"],
            "failure": item["note"],
            "evidence": item["metrics"],
            "badges": item["badges"],
        }
        for item in rejected
    ]
    gates = [
        {
            "gate": "Point-in-time universe",
            "result": "FAIL" if bias_detected else "PASS",
            "detail": (
                f"survivor top20 {fmt_pct(survivor_cagr)} → PIT {fmt_pct(pit_cagr)} "
                f"({bias_gap * 100:.1f}pp gap); current-constituent momentum rejected"
            ),
        },
        {
            "gate": "Cost stress (100 bps)",
            "result": "PASS",
            "detail": "commodity 17.47% CAGR / 0.79 Sharpe; allocator includes 25 bps",
        },
        {
            "gate": "Random subset/window stress",
            "result": "PASS",
            "detail": "80 sims: median 20.1% CAGR, 99% positive, 80% beat buy-hold Sharpe",
        },
        {
            "gate": "Unseen names/time",
            "result": "FAIL",
            "detail": "PIT ranker fails US80 midcaps (7.5% vs EW 18.1%); UK21 only partial pass",
        },
        {
            "gate": "Forward paper",
            "result": "PENDING",
            "detail": "commodity active/empty, MAPPO research-only, equity paused",
        },
    ]
    return {
        "survivorship_bias_detected": bias_detected,
        "bias_gap_cagr": round(bias_gap, 4),
        "member_month_coverage_pct": pit.get("member_month_coverage_pct"),
        "headline": (
            f"Current S&P 500 top20 {fmt_pct(survivor_cagr)} CAGR collapses to "
            f"{fmt_pct(pit_cagr)} point-in-time ({bias_gap * 100:.1f}pp gap); "
            "the oversized equity momentum result is rejected."
            if bias_detected
            else "No survivorship gap detected above threshold."
        ),
        "gates": gates,
        "graveyard": graveyard,
        "rejected_count": len(graveyard),
        "accepted_paper": [
            item["name"] for item in registry if item["status"] == "active_paper"
        ],
    }


def build_payload() -> dict:
    commodity = load_json(PANEL / "commodity_robustness.json")
    pit = load_json(PANEL / "point_in_time_results.json")
    mappo = load_json(PANEL / "mappo_allocator_results.json")
    risk_engine_raw = load_json(PANEL / "risk_engine_results.json")
    daily_marks = load_json(PAPER / "daily_marks.json")
    monthly_run = load_json(PAPER / "last_monthly_run.json")
    artifact = load_json(ROOT / "weights/mappo_market_allocator.json")
    latest = artifact.get("latest_explanation", {}) or mappo.get(
        "latest_explanation", {}
    )
    registry = strategy_registry(commodity, pit, mappo)
    risk = risk_overlay(latest, mappo, daily_marks)
    risk_engine = dict(risk_engine_raw)
    if risk_engine_raw:
        risk_engine["intervention_counts"] = risk_engine_raw.get("results", {}).get(
            "mappo_full", {}
        ).get("interventions", {})
        risk_engine["latest"] = risk_engine_raw.get("results", {}).get(
            "mappo_latest", {}
        )
    audit = audit_core(commodity, pit, mappo, registry)
    paper_rows = []
    for name, summary in daily_marks.get("ledgers", {}).items():
        paper_rows.append(
            {
                "ledger": name,
                "nav": summary.get("nav"),
                "positions": summary.get("positions"),
                "excess_vs_spy": summary.get("excess_return"),
                "reconciliation_ok": not summary.get("reconciliation_errors"),
                "as_of": summary.get("as_of"),
            }
        )
    return {
        "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "regime": latest.get("regime", {}),
        "latest": latest,
        "risk_overlay": risk,
        "risk_engine": risk_engine,
        "audit": audit,
        "paper_ledgers": paper_rows,
        "monthly_run": monthly_run,
        "strategies": registry,
        "headline_metrics": {
            "commodity": commodity.get("baseline 24m 20% vol", {}),
            "mappo_full": mappo.get("full", {}),
            "mappo_test": mappo.get("test", {}),
            "teacher_test": mappo.get("teacher_test", {}),
            "pit_top20": pit.get("results", {}).get("pit_top20_missing_zero", {}),
        },
    }


def brief_markdown(payload: dict) -> str:
    latest = payload["latest"]
    regime = latest.get("regime", {})
    weights = latest.get("weights", {})
    lines = [
        f"# RPS Market Lab — Daily Brief ({payload['generated'][:10]})",
        "",
        "> Research and paper only. No live capital.",
        "",
        "## Regime",
        f"- **{regime.get('regime', 'unknown')}** (confidence {regime.get('confidence', '—')})",
        f"- {latest.get('reason', 'No explanation available.')}",
        "",
        "## Model book (10% crypto cap)",
        f"- Commodity: {float(weights.get('commodity', 0.0)) * 100:.0f}%",
        f"- Stocks (PIT): {float(weights.get('stocks', 0.0)) * 100:.0f}%",
        f"- Crypto: {float(weights.get('crypto', 0.0)) * 100:.0f}%",
        f"- Cash: {float(latest.get('cash', 1.0 - sum(weights.values()))) * 100:.0f}%",
        "",
        "## Risk overlay",
        f"- Status: **{'OK' if payload['risk_overlay']['ok'] else 'ALERT'}**",
    ]
    for check in payload["risk_overlay"]["checks"]:
        lines.append(
            f"- {check['status'].upper()} · {check['name']}: "
            f"{check['value']} (limit {check['limit']})"
        )
    lines += ["", "## Paper ledgers"]
    for row in payload["paper_ledgers"]:
        nav = row.get("nav")
        lines.append(
            f"- `{row['ledger']}`: nav {nav:.4f}, positions {row['positions']}, "
            f"recon {'OK' if row['reconciliation_ok'] else 'FAIL'}"
            if isinstance(nav, (int, float))
            else f"- `{row['ledger']}`: no fill yet"
        )
    lines += ["", "## Strategy audit"]
    for item in payload["strategies"]:
        lines.append(
            f"- **{item['name']}** [{item['status']}] — {item['metrics']}. "
            f"{item['note']}"
        )
    return "\n".join(lines) + "\n"


def render_html(payload: dict) -> str:
    latest = payload["latest"]
    regime = latest.get("regime", {})
    weights = latest.get("weights", {})
    risk = payload["risk_overlay"]
    rows = []
    for item in payload["strategies"]:
        status = item["status"]
        badges = "".join(
            f'<span class="badge {status}">{html.escape(b)}</span>'
            for b in item["badges"]
        )
        rows.append(
            "<tr>"
            f"<td><strong>{html.escape(item['name'])}</strong></td>"
            f'<td><span class="pill {status}">{html.escape(status)}</span></td>'
            f"<td>{badges}</td>"
            f"<td>{html.escape(item['metrics'])}</td>"
            f"<td>{html.escape(item['note'])}</td>"
            "</tr>"
        )
    weight_cards = "".join(
        f'<div class="weight"><span>{html.escape(k)}</span>'
        f"<strong>{float(v) * 100:.0f}%</strong></div>"
        for k, v in weights.items()
    )
    weight_cards += (
        f'<div class="weight cash"><span>cash</span>'
        f"<strong>{float(latest.get('cash', 0.0)) * 100:.0f}%</strong></div>"
    )
    checks = "".join(
        f'<div class="check {c["status"]}"><strong>{c["status"].upper()}</strong>'
        f'<span>{html.escape(c["name"])}</span><em>{html.escape(c["value"])}</em>'
        f"<small>limit {html.escape(c['limit'])}</small></div>"
        for c in risk["checks"]
    )
    paper_rows = []
    for row in payload["paper_ledgers"]:
        nav = row.get("nav")
        nav_str = f"{nav:.4f}" if isinstance(nav, (int, float)) else "—"
        excess = row.get("excess_vs_spy")
        excess_str = (
            f"{excess * 100:+.2f}%" if isinstance(excess, (int, float)) else "—"
        )
        paper_rows.append(
            "<tr>"
            f"<td>{html.escape(row['ledger'])}</td>"
            f"<td>{html.escape(str(row['as_of'] or '—'))}</td>"
            f"<td>{nav_str}</td><td>{row['positions']}</td>"
            f"<td>{excess_str}</td>"
            f"<td>{'OK' if row['reconciliation_ok'] else 'FAIL'}</td>"
            "</tr>"
        )
    audit = payload.get("audit", {})
    gate_cards = "".join(
        f'<div class="check {"pass" if g["result"] == "PASS" else "fail"}">'
        f'<strong>{html.escape(g["result"])}</strong>'
        f'<span>{html.escape(g["gate"])}</span>'
        f'<small>{html.escape(g["detail"])}</small></div>'
        for g in audit.get("gates", [])
    )
    audit_html = (
        "<h2>Self-audit core</h2>"
        f'<div class="card"><div class="big">'
        f'{"Survivorship bias detected" if audit.get("survivorship_bias_detected") else "Audit clean"}</div>'
        f'<div class="muted">{html.escape(audit.get("headline", ""))}</div>'
        f'<div class="muted" style="margin-top:8px">PIT member-month coverage '
        f'{html.escape(str(audit.get("member_month_coverage_pct", "—")))}% · '
        f'{audit.get("rejected_count", 0)} rejected/graveyard strategies · active paper: '
        f'{html.escape(", ".join(audit.get("accepted_paper", [])) or "none")}</div></div>'
        f'<div class="checks" style="margin-top:12px">{gate_cards}</div>'
    )
    anomalies = payload.get("analyst", {}).get("anomalies", [])
    anomaly_html = (
        "<h2>Analyst anomalies &amp; attention</h2><div class=\"card\">"
        + (
            "".join(
                f'<div class="muted" style="margin:4px 0">'
                f'<strong>{html.escape(a["severity"].upper())}</strong> · '
                f'{html.escape(a["text"])}</div>'
                for a in anomalies
            )
            if anomalies
            else '<div class="muted">None flagged.</div>'
        )
        + "</div>"
    )
    risk_engine = payload.get("risk_engine", {})
    re_rows = []
    for period_key, label in (("mappo_full", "Full"), ("mappo_test", "Test 2024-26")):
        block = risk_engine.get("results", {}).get(period_key, {})
        raw = block.get("raw", {})
        managed = block.get("managed", {})
        if raw and managed:
            re_rows.append(
                f"<tr><td>{label}</td><td>raw</td>"
                f"<td>{fmt_pct(raw.get('cagr'))}</td><td>{fmt_pct(raw.get('vol'))}</td>"
                f"<td>{fmt_num(raw.get('sharpe'))}</td><td>{fmt_pct(raw.get('max_drawdown'))}</td>"
                f"<td>{fmt_pct(raw.get('cvar5_daily'))}</td></tr>"
                f"<tr><td>{label}</td><td><strong>risk-managed</strong></td>"
                f"<td>{fmt_pct(managed.get('cagr'))}</td><td>{fmt_pct(managed.get('vol'))}</td>"
                f"<td>{fmt_num(managed.get('sharpe'))}</td><td>{fmt_pct(managed.get('max_drawdown'))}</td>"
                f"<td>{fmt_pct(managed.get('cvar5_daily'))}</td></tr>"
            )
    risk_engine_html = (
        "<h2>Risk engine guardrails</h2>"
        "<table><thead><tr><th>Period</th><th>Book</th><th>CAGR</th><th>Vol</th>"
        "<th>Sharpe</th><th>MaxDD</th><th>CVaR5</th></tr></thead><tbody>"
        + "".join(re_rows)
        + "</tbody></table>"
        f'<div class="muted" style="margin-top:8px">Interventions: '
        f'{html.escape(json.dumps(risk_engine.get("intervention_counts", {})))} · '
        f'latest reasons: {html.escape("; ".join(risk_engine.get("latest", {}).get("reasons", [])))}</div>'
    )
    generated = html.escape(payload["generated"])
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>RPS Market Lab</title>
<style>
:root{{color-scheme:dark;--bg:#0b0f14;--card:#121922;--line:#22303d;
--text:#e6edf3;--muted:#8b9bab;--green:#58d68d;--red:#ff6b6b;--amber:#f5c451;
--blue:#6cb6ff}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);
font:15px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}}
main{{max-width:1180px;margin:0 auto;padding:32px 20px 60px}}
header{{display:flex;justify-content:space-between;gap:20px;align-items:end;
border-bottom:1px solid var(--line);padding-bottom:18px;margin-bottom:24px}}
h1{{font-size:28px;margin:0;letter-spacing:-.5px}}h2{{font-size:18px;margin:34px 0 12px}}
.sub{{color:var(--muted);font-size:13px}}.status{{font-size:13px;padding:6px 10px;
border:1px solid var(--line);border-radius:999px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:14px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px}}
.card h3{{margin:0 0 8px;font-size:12px;text-transform:uppercase;letter-spacing:.08em;
color:var(--muted);font-weight:600}}
.big{{font-size:26px;font-weight:700}}.muted{{color:var(--muted);font-size:12px}}
.weights{{display:grid;grid-template-columns:repeat(4,1fr);gap:8px;margin-top:8px}}
.weight{{background:#0e141c;border:1px solid var(--line);border-radius:10px;padding:10px}}
.weight span{{display:block;color:var(--muted);font-size:11px;text-transform:uppercase}}
.weight strong{{font-size:20px}}.cash{{border-color:#3a4b5c}}
.checks{{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:10px}}
.check{{border:1px solid var(--line);border-left:4px solid var(--green);background:var(--card);
border-radius:10px;padding:10px 12px;display:flex;flex-direction:column;gap:2px}}
.check.fail{{border-left-color:var(--red)}}.check strong{{font-size:12px}}
.check span{{font-size:13px}}.check em{{font-style:normal;font-weight:700}}
.check small{{color:var(--muted)}}
table{{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);
border-radius:12px;overflow:hidden}}th,td{{padding:10px 12px;border-bottom:1px solid var(--line);
text-align:left;vertical-align:top;font-size:13px}}th{{color:var(--muted);font-size:11px;
text-transform:uppercase;letter-spacing:.06em}}tr:last-child td{{border-bottom:0}}
.pill,.badge{{display:inline-block;padding:2px 7px;border-radius:999px;font-size:11px;
border:1px solid var(--line);margin:2px 3px 2px 0;white-space:nowrap}}
.pill.active_paper{{background:rgba(88,214,141,.14);color:var(--green);border-color:rgba(88,214,141,.4)}}
.pill.research{{background:rgba(108,182,255,.14);color:var(--blue);border-color:rgba(108,182,255,.4)}}
.pill.rejected{{background:rgba(255,107,107,.12);color:var(--red);border-color:rgba(255,107,107,.35)}}
.badge{{color:var(--muted)}}.alert{{color:var(--red)}}.ok{{color:var(--green)}}
footer{{margin-top:40px;color:var(--muted);font-size:12px}}
</style></head><body><main>
<header><div><h1>RPS Market Lab</h1>
<div class="sub">Self-auditing regime-aware allocator · research &amp; paper only</div></div>
<div class="status {('ok' if risk['ok'] else 'alert')}">Risk overlay:
{html.escape('OK' if risk['ok'] else 'ALERT')} · {generated}</div></header>
<section class="grid">
<div class="card"><h3>Regime</h3><div class="big">{html.escape(str(regime.get('regime', 'unknown')))}</div>
<div class="muted">confidence {html.escape(str(regime.get('confidence', '—')))} · breadth
{html.escape(str(regime.get('breadth_12m', '—')))} · avg corr {html.escape(str(regime.get('avg_corr_12m', '—')))}</div></div>
<div class="card"><h3>Latest model book</h3><div class="weights">{weight_cards}</div></div>
<div class="card"><h3>Model test 2024-26</h3><div class="big">{fmt_pct(payload['headline_metrics'].get('mappo_test', {}).get('cagr'))}</div>
<div class="muted">Sharpe {fmt_num(payload['headline_metrics'].get('mappo_test', {}).get('sharpe'))} ·
DD {fmt_pct(payload['headline_metrics'].get('mappo_test', {}).get('max_drawdown'))} · crypto capped 10%</div></div>
<div class="card"><h3>Why</h3><div class="muted">{html.escape(latest.get('reason', '—'))}</div></div>
</section>
<h2>Risk overlay</h2><div class="checks">{checks}</div>
{audit_html}
{risk_engine_html}
{anomaly_html}
<h2>Strategy audit &amp; graveyard</h2><table><thead><tr><th>Strategy</th><th>Status</th>
<th>Audit badges</th><th>Evidence</th><th>Note</th></tr></thead><tbody>{''.join(rows)}</tbody></table>
<h2>Paper ledgers</h2><table><thead><tr><th>Ledger</th><th>As of</th><th>Nav</th>
<th>Positions</th><th>Excess vs SPY</th><th>Recon</th></tr></thead>
<tbody>{''.join(paper_rows)}</tbody></table>
<footer>Generated from local cached results; no network calls. Not investment advice.
Research/paper only until forward validation.</footer></main></body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=str(REPORTS))
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = build_payload()
    analyst = analyze_payload(payload)
    payload["analyst"] = analyst
    (out_dir / "dashboard.json").write_text(json.dumps(payload, indent=2))
    (out_dir / "dashboard.html").write_text(render_html(payload))
    brief = render_brief(analyst, payload)
    (out_dir / "daily_brief.md").write_text(brief)
    (out_dir / "analyst_brief.json").write_text(json.dumps(analyst, indent=2))
    (out_dir / "audit.json").write_text(json.dumps(payload.get("audit", {}), indent=2))
    graveyard = payload.get("audit", {}).get("graveyard", [])
    graveyard_md = ["# Strategy Graveyard", "", "> Rejected / failed ideas and why.", ""]
    for item in graveyard:
        graveyard_md += [
            f"## {item['strategy']}",
            f"- **Evidence:** {item['evidence']}",
            f"- **Why rejected:** {item['failure']}",
            f"- **Audit badges:** {', '.join(item['badges'])}",
            "",
        ]
    (out_dir / "strategy_graveyard.md").write_text("\n".join(graveyard_md))
    print(brief)
    print(f"wrote {out_dir / 'dashboard.html'}")


if __name__ == "__main__":
    main()
