"""Minimal LLM client for the Python LAS service (Ollama / OpenAI-compatible).

Reads the same `ai/las/data/llm-settings.json` Carbon's settings store writes;
falls back to the local Ollama default. Failures return "" so offline gates and
chambers behave like a missing model, never a crash.
"""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Any

from . import paths

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_OPENAI_URL = "https://api.openai.com/v1"
DEFAULT_MODEL = "phi4-mini:latest"


def _settings() -> dict[str, Any]:
    file = paths.DATA_DIR / "llm-settings.json"
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {}


def _model_spec() -> dict[str, Any]:
    data = _settings()
    models = data.get("models")
    chat_id = data.get("chatModelId")
    if isinstance(models, list) and models:
        chosen = next((m for m in models if isinstance(m, dict) and m.get("id") == chat_id), None)
        if chosen is None:
            chosen = next((m for m in models if isinstance(m, dict)), None)
        if chosen:
            return chosen
    return {
        "backend": "ollama",
        "model": os.environ.get("HOMEO_LLM_MODEL", DEFAULT_MODEL),
        "baseUrl": os.environ.get("OLLAMA_URL", DEFAULT_OLLAMA_URL),
    }


def generate_text(
    prompt: str,
    system: str = "",
    max_tokens: int = 800,
    timeout: float = 15.0,
    temperature: float = 0.3,
) -> str:
    spec = _model_spec()
    backend = spec.get("backend", "ollama")
    model = str(spec.get("model") or DEFAULT_MODEL)
    try:
        if backend == "openai":
            base = str(spec.get("baseUrl") or os.environ.get("OPENAI_BASE_URL") or DEFAULT_OPENAI_URL)
            base = base.rstrip("/")
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            payload = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            headers = {"content-type": "application/json"}
            api_key = spec.get("apiKey") or os.environ.get("OPENAI_API_KEY")
            if api_key:
                headers["authorization"] = f"Bearer {api_key}"
            url = f"{base}/chat/completions"
        else:
            base = str(spec.get("baseUrl") or os.environ.get("OLLAMA_URL") or DEFAULT_OLLAMA_URL)
            base = base.rstrip("/")
            payload = {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens},
            }
            if system:
                payload["system"] = system
            headers = {"content-type": "application/json"}
            url = f"{base}/api/generate"
        request = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = json.loads(response.read().decode("utf-8"))
        if backend == "openai":
            choices = body.get("choices") or []
            if choices and isinstance(choices[0], dict):
                message = choices[0].get("message") or {}
                return str(message.get("content") or "").strip()
            return ""
        return str(body.get("response") or "").strip()
    except Exception:
        return ""
