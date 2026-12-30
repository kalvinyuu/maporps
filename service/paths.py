"""Shared directory map for the Python LAS service (weights, inference, playground)."""
from __future__ import annotations

import os
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parent  # ai/las/service
LAS_DIR = SERVICE_DIR.parent  # ai/las
AI_DIR = LAS_DIR.parent  # ai
WEIGHTS_DIR = LAS_DIR / "weights"
DATA_DIR = Path(os.environ.get("LAS_DATA_DIR", str(LAS_DIR / "data")))
HOMEO_DATA_DIR = Path(os.environ.get("HOMEO_DATA_DIR", str(AI_DIR / "data" / "homeoSociety")))
HOMEO_POLICIES_DIR = HOMEO_DATA_DIR / "policies"
PLAYGROUND_DIR = Path(os.environ.get("LAS_PLAYGROUND_DIR", str(DATA_DIR / "playground")))
PROMOTE_TARGET_ROOT = Path(os.environ.get("LAS_PLAYGROUND_TARGET_ROOT", str(AI_DIR)))
CASA_DIR = AI_DIR / "LAS_STACK" / "casa"
CONTRACTS_DIR = LAS_DIR / "contracts"
PORT = int(os.environ.get("LAS_SERVICE_PORT", "8796"))
