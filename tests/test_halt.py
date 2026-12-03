"""Halt switch: state file, 423 refusals, cutting live answers, notifications, admin token."""
import json
import os
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from fakes import GuardServer, chat, swap_guard
from test_proxy import ProxyBase

P = "/v1/chat/completions"


class TestHalt(ProxyBase):
    def halt(self, action, target="all", **kw):
        st, raw, _ = self.srv.request("POST", "/swapguard/halt", dict(action=action, target=target, **kw),
                                      {"X-Client": "operator"})
        return st, json.loads(raw)

    def test_halt_one_client(self):
        st, d = self.halt("halt", "rogue", reason="testing")
        self.assertEqual(st, 200)
        with open(self.g.halt_file) as f:
            self.assertEqual(json.load(f)["clients"]["rogue"]["reason"], "testing")
        st, raw, _ = self.srv.request("POST", P, chat("big-a"), {"X-Client": "rogue"})
        self.assertEqual(st, 423)
        err = json.loads(raw)["error"]
        self.assertEqual(err["code"], "halted")
        self.assertIn("testing", err["message"])
        st, _, _ = self.srv.request("POST", P, chat("big-a"), {"X-Client": "polite"})
        self.assertEqual(st, 200)
        self.assertEqual(len(self.fake.requests), 1)              # the halted call never reached upstream
        st, _, _ = self.srv.request("GET", "/v1/models", headers={"X-Client": "rogue"})
        self.assertEqual(st, 200)                                 # reads still work
        self.halt("resume", "rogue")
        st, _, _ = self.srv.request("POST", P, chat("big-a"), {"X-Client": "rogue"})
        self.assertEqual(st, 200)

    def test_halt_all_and_resume_everything(self):
        self.halt("halt", "one")
        self.halt("halt", "all")
        st, _, _ = self.srv.request("POST", P, chat("big-a"), {"X-Client": "anyone"})
        self.assertEqual(st, 423)
        st, raw, _ = self.srv.request("GET", "/swapguard/halt")
        self.assertTrue(json.loads(raw)["all"])
        self.halt("resume", "all")
        self.assertEqual(self.srv.request("POST", P, chat("big-a"), {"X-Client": "anyone"})[0], 200)
        self.assertEqual(self.srv.request("POST", P, chat("big-a"), {"X-Client": "one"})[0], 423)
        self.halt("resume", "all", everything=True)
        self.assertEqual(self.srv.request("POST", P, chat("big-a"), {"X-Client": "one"})[0], 200)

    def test_halt_survives_new_guard(self):
        self.halt("halt", "all")
        g2 = swap_guard.Guard(config={}, upstream=("127.0.0.1", self.fake.port), state_dir=self.tmp.name)
        self.assertTrue(g2.halted("whoever"))

    def test_bad_action(self):
        st, d = self.halt("explode")
        self.assertEqual(st, 400)

    def test_halt_cuts_answer_in_progress(self):
        self.fake.stream_chunks = 50
        self.fake.stream_delay = 0.1                              # a 5 s answer
        out = {}

        def client():
            t = time.time()
            st, raw, _ = self.srv.request("POST", P, chat("big-a", stream=True), {"X-Client": "rogue"}, timeout=20)
            out.update(st=st, raw=raw, took=time.time() - t)
        th = threading.Thread(target=client)
        th.start()
        self.assertTrue(self.fake.started.wait(5))
        time.sleep(0.3)
        st, d = self.halt("halt", "rogue", reason="stop")
        self.assertEqual(d["cut"], 1)
        th.join(10)
        self.assertFalse(th.is_alive())
        self.assertLess(out["took"], 4)
        self.assertEqual(out["st"], 200)
        self.assertNotIn(b"[DONE]", out["raw"])
        self.assertIn(b'"code": "halted"', out["raw"])           # SSE clients are told why
        self.assertTrue(self.fake.disconnected.wait(5))           # upstream saw the hang-up
        self.assertEqual(self.g.active, {})

    def test_halt_other_client_does_not_cut(self):
        self.fake.stream_chunks = 5
        self.fake.stream_delay = 0.1
        out = {}

        def client():
            st, raw, _ = self.srv.request("POST", P, chat("big-a", stream=True), {"X-Client": "good"}, timeout=20)
            out.update(raw=raw)
        th = threading.Thread(target=client)
        th.start()
        self.assertTrue(self.fake.started.wait(5))
        st, d = self.halt("halt", "rogue")
        self.assertEqual(d["cut"], 0)
        th.join(10)
        self.assertIn(b"[DONE]", out["raw"])

    def test_admin_token(self):
        os.environ["SWAP_GUARD_TEST_TOKEN"] = "s3cret-value"
        self.g._static["admin_token_env"] = "SWAP_GUARD_TEST_TOKEN"
        try:
            st, _ = self.halt("halt", "all")
            self.assertEqual(st, 403)
            self.assertFalse(self.g.halted("x"))
            st, raw, _ = self.srv.request("POST", "/swapguard/halt", {"action": "halt"},
                                          {"X-Swap-Guard-Token": "s3cret-value"})
            self.assertEqual(st, 200)
            self.assertTrue(self.g.halted("x"))
        finally:
            del os.environ["SWAP_GUARD_TEST_TOKEN"]

    def test_events_logged(self):
        self.halt("halt", "rogue", reason="r")
        self.srv.request("POST", P, chat("big-a"), {"X-Client": "rogue"})
        kinds = [e["event"] for e in self.events()]
        self.assertEqual(kinds[-2:], ["halt", "halt_refused"])


class TestNotify(unittest.TestCase):
    def test_webhook_off_by_default_and_on_when_configured(self):
        got = []
        done = threading.Event()

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(204)
                self.end_headers()
                done.set()
        hook = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=hook.serve_forever, daemon=True).start()
        url = "http://127.0.0.1:%d/hook" % hook.server_address[1]
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            g = swap_guard.Guard(config={"notify": {"webhook_url": url}}, upstream=("127.0.0.1", 1), state_dir=d)
            g._notify("hello", {"event": "halt"})               # on: false (default) -> nothing
            self.assertEqual(got, [])
            g._static["notify"]["on"] = True
            g.set_halt("halt", "all", "why", "tester")
            self.assertTrue(done.wait(5))
        hook.shutdown()
        hook.server_close()
        self.assertEqual(got[0]["event"], "halt")
        self.assertIn("HALTED for ALL apps - why", got[0]["text"])


if __name__ == "__main__":
    unittest.main()
