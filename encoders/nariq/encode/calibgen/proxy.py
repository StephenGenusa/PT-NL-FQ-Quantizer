"""Logging proxy for OpenAI-compatible chat completions (stdlib only; runs inside a container with python3).

The agent containers run model-chosen commands, so the proxy forwards only POST /v1/chat/completions and GET /v1/models
(403 for anything else, e.g. llama-server's slot and props endpoints) and accepts only session ids of the form the
runner issues (16 lowercase hex digits, the bearer token). Each completed call appends one JSON line to
<log_dir>/<session>.jsonl: {"request": <body>, "response": {"content", "tool_calls", "finish_reason"}}. Streamed (SSE)
responses are passed through as they arrive and assembled for the log.
"""
from __future__ import annotations

import http.client
import json
import os
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

UPSTREAM = urlparse(os.environ.get("UPSTREAM", "http://host.docker.internal:8080"))
LOG_DIR = os.environ.get("LOG_DIR", "/logs")
LOCK = threading.Lock()


SESSION = re.compile(r"[0-9a-f]{16}")
ALLOWED = {("POST", "/v1/chat/completions"), ("GET", "/v1/models")}
MAX_BODY = 64 << 20


def session_of(headers) -> str | None:
    auth = headers.get("Authorization", "")
    s = auth[len("Bearer "):] if auth.startswith("Bearer ") else ""
    return s if SESSION.fullmatch(s) else None


def assemble(chunks: list[dict]) -> dict:
    content, calls, finish = [], {}, None
    for c in chunks:
        for ch in c.get("choices", []):
            d = ch.get("delta") or {}
            if d.get("content"):
                content.append(d["content"])
            for tc in d.get("tool_calls") or []:
                slot = calls.setdefault(tc.get("index", 0), {"id": None, "type": "function",
                                                             "function": {"name": "", "arguments": ""}})
                slot["id"] = tc.get("id") or slot["id"]
                f = tc.get("function") or {}
                slot["function"]["name"] += f.get("name") or ""
                slot["function"]["arguments"] += f.get("arguments") or ""
            finish = ch.get("finish_reason") or finish
    return {"content": "".join(content), "tool_calls": [calls[i] for i in sorted(calls)], "finish_reason": finish}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _refuse(self, code: int = 403):
        self.send_response(code)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _allowed(self) -> bool:
        return (self.command, self.path) in ALLOWED and session_of(self.headers) is not None

    def _forward(self, body: bytes | None):
        conn = http.client.HTTPConnection(UPSTREAM.hostname, UPSTREAM.port or 80, timeout=3600)
        hop = ("host", "content-length", "connection", "transfer-encoding", "te", "keep-alive", "upgrade",
               "proxy-authorization", "proxy-connection", "trailer")
        headers = {k: v for k, v in self.headers.items() if k.lower() not in hop}
        if body is not None:
            headers["Content-Length"] = str(len(body))
        conn.request(self.command, self.path, body=body, headers=headers)
        return conn, conn.getresponse()

    def do_GET(self):
        if not self._allowed():
            return self._refuse()
        conn, r = self._forward(None)
        data = r.read()
        self.send_response(r.status)
        self.send_header("Content-Type", r.getheader("Content-Type", "application/json"))
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
        conn.close()

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            n = -1
        if not self._allowed() or n < 0 or n > MAX_BODY or "Transfer-Encoding" in self.headers:
            return self._refuse(403 if n >= 0 else 411)
        body = self.rfile.read(n)
        conn, r = self._forward(body)
        ctype = r.getheader("Content-Type", "")
        self.send_response(r.status)
        self.send_header("Content-Type", ctype)
        record = None
        if "text/event-stream" in ctype:
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            chunks, buf = [], b""
            while True:
                piece = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
                if not piece:
                    break
                self.wfile.write(f"{len(piece):X}\r\n".encode() + piece + b"\r\n")
                self.wfile.flush()
                buf += piece
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line = line.strip()
                    if line.startswith(b"data:") and line[5:].strip() not in (b"[DONE]", b""):
                        try:
                            chunks.append(json.loads(line[5:]))
                        except ValueError:
                            pass
            self.wfile.write(b"0\r\n\r\n")
            record = assemble(chunks)
        else:
            data = r.read()
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            try:
                msg = json.loads(data)["choices"][0]
                m = msg.get("message") or {}
                record = {"content": m.get("content") or "", "tool_calls": m.get("tool_calls") or [],
                          "finish_reason": msg.get("finish_reason")}
            except (ValueError, KeyError, IndexError):
                record = None
        conn.close()
        if record is not None and self.path == "/v1/chat/completions" and r.status == 200:
            try:
                req = json.loads(body)
            except ValueError:
                return
            line = json.dumps({"request": req, "response": record})
            with LOCK, open(os.path.join(LOG_DIR, "sessions", session_of(self.headers) + ".jsonl"), "a") as f:
                f.write(line + "\n")


if __name__ == "__main__":
    os.makedirs(os.path.join(LOG_DIR, "sessions"), exist_ok=True)
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
