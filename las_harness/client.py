"""Stdlib-only client for the LAS harness work-loop API."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

DEFAULT_BASE_URL = "http://127.0.0.1:8787"


class LasError(RuntimeError):
    """HTTP or transport failure from the LAS harness."""

    def __init__(self, message: str, status: int | None = None, body: str = "") -> None:
        super().__init__(message)
        self.status = status
        self.body = body


class LasClient:
    """Thin client for /api/work and related harness routes."""

    def __init__(self, base_url: str | None = None, timeout: float = 60.0) -> None:
        self.base_url = (base_url or os.environ.get("LAS_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> Any:
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            method=method,
            headers={"accept": "application/json", "content-type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode()
                if not raw:
                    return None
                try:
                    return json.loads(raw)
                except json.JSONDecodeError:
                    return raw
        except urllib.error.HTTPError as error:
            detail = error.read().decode(errors="replace")
            raise LasError(
                f"{method} {path} failed ({error.code}): {detail[:300]}",
                status=error.code,
                body=detail,
            ) from None
        except urllib.error.URLError as error:
            raise LasError(f"cannot reach LAS at {self.base_url}: {error.reason}") from None

    def executors(self) -> Any:
        return self._request("GET", "/api/work/executors")

    def list_work(self) -> Any:
        return self._request("GET", "/api/work")

    def create_work(self, outcome: str, task: str, params: dict[str, Any] | None = None) -> Any:
        return self._request(
            "POST", "/api/work", {"outcome": outcome, "task": task, "params": params or {}}
        )

    def get_work(self, work_id: str) -> Any:
        return self._request("GET", f"/api/work/{work_id}")

    def log(self, work_id: str) -> Any:
        return self._request("GET", f"/api/work/{work_id}/log")

    def run_work(self, work_id: str) -> Any:
        return self._request("POST", f"/api/work/{work_id}/run")

    def apply_work(self, work_id: str) -> Any:
        return self._request("POST", f"/api/work/{work_id}/apply")
