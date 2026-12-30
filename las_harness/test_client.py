"""Self-check for the LAS Python client against a local stub server."""
import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

from las_harness import LasClient, LasError

CALLS = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _reply(self, code, payload):
        raw = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        CALLS.append(("GET", self.path, None))
        if self.path == "/api/work/executors":
            self._reply(200, {"executors": ["code.fill", "code.assess"]})
        elif self.path == "/api/work/w1/log":
            self._reply(200, "log text")
        else:
            self._reply(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("content-length", 0))
        body = json.loads(self.rfile.read(length)) if length else None
        CALLS.append(("POST", self.path, body))
        if self.path == "/api/work":
            self._reply(201, {"id": "w1", "outcome": body["outcome"], "task": body["task"]})
        elif self.path == "/api/work/w1/apply":
            self._reply(409, {"error": "work order is not verified"})
        else:
            self._reply(404, {"error": "not found"})


class ClientTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.client = LasClient(f"http://127.0.0.1:{cls.server.server_port}", timeout=5)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        CALLS.clear()

    def test_executors_and_create_payload(self):
        self.assertEqual(self.client.executors()["executors"][0], "code.fill")
        work = self.client.create_work("add a test", "code.fill", {"file": "a.ts", "symbol": "f"})
        self.assertEqual(work["id"], "w1")
        self.assertEqual(
            CALLS[-1],
            ("POST", "/api/work", {
                "outcome": "add a test",
                "task": "code.fill",
                "params": {"file": "a.ts", "symbol": "f"},
            }),
        )

    def test_http_error_raises_las_error(self):
        with self.assertRaises(LasError) as ctx:
            self.client.apply_work("w1")
        self.assertEqual(ctx.exception.status, 409)
        self.assertIn("not verified", ctx.exception.body)

    def test_log_returns_text(self):
        self.assertEqual(self.client.log("w1"), "log text")


if __name__ == "__main__":
    unittest.main()
