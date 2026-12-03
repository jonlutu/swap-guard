"""Test helpers: a fake llama-swap upstream and a guard server, both on 127.0.0.1 ephemeral ports."""
import http.client
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import swap_guard  # noqa: E402

TIMINGS = {"prompt_n": 12, "cache_n": 30, "predicted_n": 5, "prompt_per_second": 100.0,
           "predicted_per_second": 20.0}


class FakeLlamaSwap:
    """Speaks just enough of llama-swap: /v1/models (with llamaswap meta), /running,
    /upstream/<m>/slots, /api/models/unload/<m>, and chat completions (JSON or SSE)."""

    def __init__(self, models=("big-a", "big-b", "small"), running=("big-a",), aliases=None):
        self.models = list(models)
        self.aliases = dict(aliases or {})        # alias -> model id
        self.running = list(running)
        self.processing = set()                  # models whose slots report is_processing
        self.requests = []                       # (path, parsed body)
        self.unloaded = []
        self.stream_chunks = 3
        self.stream_delay = 0.0
        self.reply_text = "Hello there"
        self.disconnected = threading.Event()
        self.started = threading.Event()
        fake = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _json(self, code, obj):
                b = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                p = self.path.split("?")[0]
                if p == "/v1/models":
                    data = []
                    for m in fake.models:
                        own = [a for a, t in fake.aliases.items() if t == m]
                        data.append({"id": m, "object": "model", "meta": {"llamaswap": {"aliases": own}}})
                    return self._json(200, {"object": "list", "data": data})
                if p == "/running":
                    return self._json(200, {"running": [{"model": m, "state": "ready"} for m in fake.running]})
                if p.startswith("/upstream/") and p.endswith("/slots"):
                    m = p.split("/")[2]
                    return self._json(200, [{"id": 0, "is_processing": m in fake.processing}])
                return self._json(404, {"error": "nope"})

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n else b""
                p = self.path.split("?")[0]
                if p.startswith("/api/models/unload/"):
                    m = p.rsplit("/", 1)[1]
                    fake.unloaded.append(m)
                    if m in fake.running:
                        fake.running.remove(m)
                    return self._json(200, {"ok": True})
                body = json.loads(raw) if raw[:1] == b"{" else {}
                fake.requests.append((p, body))
                model = fake.aliases.get(body.get("model"), body.get("model"))
                if model not in fake.running:
                    fake.running = [model]               # a swap
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    fake.started.set()
                    try:
                        for i in range(fake.stream_chunks):
                            ev = {"choices": [{"delta": {"content": "w%d " % i}}]}
                            self._chunk(b"data: " + json.dumps(ev).encode() + b"\n\n")
                            time.sleep(fake.stream_delay)
                        last = {"choices": [{"delta": {}, "finish_reason": "stop"}], "timings": TIMINGS}
                        self._chunk(b"data: " + json.dumps(last).encode() + b"\n\ndata: [DONE]\n\n")
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    except OSError:
                        fake.disconnected.set()
                    return
                return self._json(200, {"choices": [{"message": {"role": "assistant", "content": fake.reply_text}}],
                                        "timings": TIMINGS})

            def _chunk(self, b):
                self.wfile.write(b"%x\r\n%s\r\n" % (len(b), b))
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class GuardServer:
    def __init__(self, guard):
        self.guard = guard
        self.server = swap_guard.Server(("127.0.0.1", 0), guard)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()

    def request(self, method, path, body=None, headers=None, timeout=10):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        h = dict(headers or {})
        data = None
        if body is not None:
            data = json.dumps(body).encode() if not isinstance(body, bytes) else body
            h.setdefault("Content-Type", "application/json")
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        raw = r.read()
        c.close()
        return r.status, raw, r

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def chat(model, text="hi", stream=False, **extra):
    d = {"model": model, "messages": [{"role": "user", "content": text}], "stream": stream}
    d.update(extra)
    return d
