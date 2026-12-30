"""CLI entry point for `las-harness`."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .client import LasClient, LasError


def _print(value: Any) -> None:
    if isinstance(value, str):
        print(value, end="" if value.endswith("\n") else "\n")
    else:
        print(json.dumps(value, indent=2, sort_keys=True))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="las-harness",
        description="Talk to a running LAS harness (default http://127.0.0.1:8787).",
    )
    parser.add_argument("--url", default=None, help="harness base URL (or LAS_URL)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("executors", help="list registered tasks")

    create = sub.add_parser("create", help="create a work order")
    create.add_argument("outcome")
    create.add_argument("--task", default="code.fill")
    create.add_argument("--params", default="{}", help="JSON object of task params")

    for name, help_text in [
        ("list", "list work orders"),
        ("get", "show a work order"),
        ("log", "show the work log"),
        ("run", "re-run a work order"),
        ("apply", "apply a verified work order"),
    ]:
        command = sub.add_parser(name, help=help_text)
        if name != "list":
            command.add_argument("id")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    client = LasClient(args.url)
    try:
        if args.command == "executors":
            result = client.executors()
        elif args.command == "list":
            result = client.list_work()
        elif args.command == "create":
            try:
                params = json.loads(args.params)
            except json.JSONDecodeError as error:
                print(f"invalid --params JSON: {error}", file=sys.stderr)
                return 2
            if not isinstance(params, dict):
                print("--params must be a JSON object", file=sys.stderr)
                return 2
            result = client.create_work(args.outcome, args.task, params)
        elif args.command == "get":
            result = client.get_work(args.id)
        elif args.command == "log":
            result = client.log(args.id)
        elif args.command == "run":
            result = client.run_work(args.id)
        elif args.command == "apply":
            result = client.apply_work(args.id)
        else:  # pragma: no cover - argparse enforces choices
            return 2
    except LasError as error:
        print(str(error), file=sys.stderr)
        return 1
    _print(result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
