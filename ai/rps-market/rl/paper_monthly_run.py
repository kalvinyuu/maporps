"""Monthly Stage 1 paper routine: commodity + PIT blends + daily marks check.

Writes the latest run log to data/market/paper/last_monthly_run.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "data/market/paper"
COMMANDS = [
    ("commodity_rebalance", ["rl/paper_rebalance.py", "--refresh"]),
    (
        "pit_static50_rebalance",
        [
            "rl/paper_pit_blend.py",
            "--mode",
            "static50",
            "--ledger",
            "data/market/paper/pit_static50_ledger.json",
            "--refresh",
        ],
    ),
    (
        "pit_inverse_vol_rebalance",
        [
            "rl/paper_pit_blend.py",
            "--mode",
            "inverse_vol",
            "--ledger",
            "data/market/paper/pit_inverse_vol_ledger.json",
            "--refresh",
        ],
    ),
    ("daily_marks", ["rl/paper_daily_marks.py"]),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-of", default=None)
    args = parser.parse_args()
    results = []
    for name, script in COMMANDS:
        cmd = [sys.executable, str(ROOT / script[0]), *script[1:]]
        if args.as_of:
            cmd += ["--as-of", args.as_of]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        print(f"=== {name} rc={proc.returncode} ===")
        print(proc.stdout.strip())
        if proc.stderr.strip():
            print(proc.stderr.strip())
        results.append(
            {
                "name": name,
                "returncode": proc.returncode,
                "stdout": proc.stdout.strip(),
                "stderr": proc.stderr.strip(),
            }
        )
        if proc.returncode != 0:
            break
    record = {"as_of": args.as_of, "commands": results}
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    (PAPER_DIR / "last_monthly_run.json").write_text(json.dumps(record, indent=2))
    if any(item["returncode"] != 0 for item in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
