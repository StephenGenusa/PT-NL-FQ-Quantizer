"""The logging proxy forwards only chat completions and model listing, and only logs well-formed session ids."""
import importlib
import json
import os
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Upstream(BaseHTTPRequestHandler):
    hits = []

    def log_message(self, *a):
        pass

    def _ok(self):
        Upstream.hits.append((self.command, self.path))
        body = json.dumps({"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._ok()

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self._ok()


class TestProxy(unittest.TestCase):
    def setUp(self):
        self.up = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
        threading.Thread(target=self.up.serve_forever, daemon=True).start()
        self.logs = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.logs, "sessions"))
        os.environ["UPSTREAM"] = f"http://127.0.0.1:{self.up.server_address[1]}"
        os.environ["LOG_DIR"] = self.logs
        from nariq.encode.calibgen import proxy
        self.proxy = importlib.reload(proxy)
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), self.proxy.Handler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.srv.server_address[1]}"
        Upstream.hits = []

    def tearDown(self):
        self.srv.shutdown()
        self.up.shutdown()

    def req(self, method, path, key="0123456789abcdef", body=b"{}"):
        r = urllib.request.Request(self.base + path, data=body if method == "POST" else None, method=method,
                                   headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            return urllib.request.urlopen(r, timeout=10).status
        except urllib.error.HTTPError as e:
            return e.code

    def test_allowed_paths_are_forwarded_and_logged(self):
        self.assertEqual(self.req("POST", "/v1/chat/completions", body=b'{"messages": []}'), 200)
        self.assertEqual(self.req("GET", "/v1/models"), 200)
        self.assertEqual(os.listdir(os.path.join(self.logs, "sessions")), ["0123456789abcdef.jsonl"])

    def test_other_paths_are_refused(self):
        for method, path in (("POST", "/slots/0?action=erase"), ("POST", "/props"), ("GET", "/metrics"),
                             ("POST", "/v1/chat/completions/../../slots/0"), ("GET", "/v1/chat/completions")):
            self.assertEqual(self.req(method, path), 403, path)
        self.assertEqual(Upstream.hits, [])

    def test_bad_session_is_not_logged(self):
        for key in ("done", "../x", "0123456789ABCDEF", "abc"):
            self.assertEqual(self.req("POST", "/v1/chat/completions", key=key), 403, key)
        self.assertEqual(os.listdir(os.path.join(self.logs, "sessions")), [])


if __name__ == "__main__":
    unittest.main()
