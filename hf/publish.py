#!/usr/bin/env python3
"""Publish LAS to Hugging Face: model repo (weights + MIT model card) and
static dashboard Space. MIT licensed, same as the harness and weights.

Usage:
  python3 las/hf/publish.py --dry-run
  python3 las/hf/publish.py --namespace shopg41

Auth: `hf auth login` or HF_TOKEN in the environment (needs write access).
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAS_DIR = HERE.parent
WEB_DIR = LAS_DIR / "horo"
WEIGHTS_DIR = LAS_DIR / "weights"
DIST_DIR = WEB_DIR / "dist"
PUBLIC_DIR = WEB_DIR / "public"

SPACE_ASSETS = [
    "app-data.json",
    "playground-data.json",
]


def stage_model(out: Path) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(HERE / "model" / "README.md", out / "README.md")
    shutil.copy2(HERE / "model" / "LICENSE", out / "LICENSE")
    weights = sorted(p for p in WEIGHTS_DIR.glob("*.json"))
    if not weights:
        raise SystemExit(f"no weights found in {WEIGHTS_DIR}")
    for src in weights:
        shutil.copy2(src, out / src.name)
    return sorted(p.name for p in out.iterdir())


def stage_space(out: Path) -> list[str]:
    if not (DIST_DIR / "index.html").exists():
        raise SystemExit(
            f"missing {DIST_DIR / 'index.html'} — run `cd LAS_STACK/horo && bun run build` first"
        )
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(HERE / "space" / "README.md", out / "README.md")
    shutil.copy2(DIST_DIR / "index.html", out / "index.html")
    shutil.copytree(DIST_DIR / "assets", out / "assets")
    for name in SPACE_ASSETS:
        src = DIST_DIR / name
        if not src.exists():
            src = PUBLIC_DIR / name
        if not src.exists():
            raise SystemExit(f"missing data snapshot {name} in dist/ or public/")
        shutil.copy2(src, out / name)
    return sorted(p.name for p in out.iterdir())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Publish LAS model + Space to Hugging Face")
    parser.add_argument("--namespace", default=None, help="HF user or org (default: token owner)")
    parser.add_argument("--model-repo", default="las", help="model repo name (default: las)")
    parser.add_argument("--space-repo", default="las-dashboard", help="Space repo name")
    parser.add_argument("--dry-run", action="store_true", help="stage and list files, upload nothing")
    args = parser.parse_args(argv)

    with tempfile.TemporaryDirectory(prefix="las-hf-") as tmp:
        model_dir = Path(tmp) / "model"
        space_dir = Path(tmp) / "space"
        model_files = stage_model(model_dir)
        space_files = stage_space(space_dir)
        print(f"model repo: {len(model_files)} files ({', '.join(model_files[:6])}…)")
        print(f"space repo: {len(space_files)} files ({', '.join(space_files)})")
        if args.dry_run:
            return 0

        try:
            from huggingface_hub import HfApi
        except ImportError:
            raise SystemExit("pip install huggingface_hub (or run inside LAS's venv)")

        api = HfApi()
        try:
            who = api.whoami()
        except Exception as error:  # noqa: BLE001
            raise SystemExit(f"not logged in to Hugging Face: {error}. Run `hf auth login`.")
        namespace = args.namespace or who.get("name")
        if not namespace:
            raise SystemExit("could not resolve HF namespace; pass --namespace")

        model_id = f"{namespace}/{args.model_repo}"
        space_id = f"{namespace}/{args.space_repo}"
        api.create_repo(model_id, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(model_dir), repo_id=model_id, repo_type="model")
        print(f"uploaded model: https://huggingface.co/{model_id}")

        api.create_repo(space_id, repo_type="space", space_sdk="static", exist_ok=True)
        api.upload_folder(folder_path=str(space_dir), repo_id=space_id, repo_type="space")
        print(f"uploaded space: https://huggingface.co/spaces/{space_id}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
