"""Python LAS service: weights, inference, playground and simulations over localhost HTTP.

    cd ai && .venv/bin/python -m las.service.server

Port: LAS_SERVICE_PORT (default 8796). Bind: 127.0.0.1 only. CORS is open for
localhost Horo dev/prod origins; set LAS_TOKEN to require `x-las-token`.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import unquote, urlparse

from . import paths


def _load_dispatch():
    """Import dispatchers lazily so missing optional pieces fail per request."""
    handlers = []
    for name in ("playground", "simulations", "weights_store", "models"):
        try:
            module = __import__(f"las.service.{name}", fromlist=["dispatch"])
        except Exception as error:  # pragma: no cover - surfaced per request
            print(f"[las.service] {name} unavailable: {error}", flush=True)
            continue
        dispatch = getattr(module, "dispatch", None)
        if callable(dispatch):
            handlers.append(dispatch)
    return handlers


_HANDLERS: list[Any] | None = None


def dispatch(method: str, path: str, body: dict[str, Any]) -> tuple[int, Any]:
    global _HANDLERS
    if _HANDLERS is None:
        _HANDLERS = _load_dispatch()
    parsed = urlparse(path)
    clean = unquote(parsed.path)
    for handler in _HANDLERS:
        result = handler(method, clean + (f"?{parsed.query}" if parsed.query else ""), body)
        if result is not None:
            return result
    return 404, {"error": "not found"}


def serve(port: int) -> None:
    token = os.environ.get("LAS_TOKEN", "")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _cors(self) -> None:
            self.send_header("access-control-allow-origin", "*")
            self.send_header("access-control-allow-methods", "GET,POST,DELETE,OPTIONS")
            self.send_header("access-control-allow-headers", "content-type,x-las-token")

        def _send(self, status: int, payload: Any) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self._cors()
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _authorized(self) -> bool:
            if not token:
                return True
            if self.path in ("/health", "/api/health"):
                return True
            return self.headers.get("x-las-token") == token

        def _body(self) -> dict[str, Any]:
            length = int(self.headers.get("content-length", "0") or "0")
            if not length:
                return {}
            try:
                parsed = json.loads(self.rfile.read(length).decode("utf-8"))
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._cors()
            self.send_header("content-length", "0")
            self.end_headers()

        def _handle(self, method: str) -> None:
            if not self._authorized():
                self._send(401, {"error": "unauthorized"})
                return
            path = self.path
            if path in ("/health", "/api/health"):
                self._send(200, {"ok": True, "service": "las"})
                return
            try:
                status, payload = dispatch(method, path, self._body() if method in ("POST", "PUT", "DELETE") else {})
            except Exception as error:  # pragma: no cover - request isolation
                self._send(500, {"error": str(error)})
                return
            self._send(status, payload)

        def do_GET(self) -> None:
            self._handle("GET")

        def do_POST(self) -> None:
            self._handle("POST")

        def do_DELETE(self) -> None:
            self._handle("DELETE")

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"las service on http://127.0.0.1:{port}", flush=True)
    server.serve_forever()


def main() -> int:
    port = int(os.environ.get("LAS_SERVICE_PORT", str(paths.PORT)))
    if os.environ.get("LAS_SERVICE_STDIN_WATCH") == "1":
        def watch() -> None:
            try:
                sys.stdin.buffer.read()
            finally:
                os._exit(0)

        threading.Thread(target=watch, daemon=True).start()
    serve(port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
