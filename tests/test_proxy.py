"""End-to-end through the HTTP proxy against a fake llama-swap on localhost."""
import json
import tempfile
import time
import unittest

from fakes import FakeLlamaSwap, GuardServer, chat, swap_guard

P = "/v1/chat/completions"


class ProxyBase(unittest.TestCase):
    config = {}

    def setUp(self):
        self.fake = FakeLlamaSwap()
        self.tmp = tempfile.TemporaryDirectory()
        self.g = swap_guard.Guard(config=json.loads(json.dumps(self.config)), upstream=("127.0.0.1", self.fake.port),
                                  state_dir=self.tmp.name, notify_fn=lambda *a: None)
        self.srv = GuardServer(self.g)

    def tearDown(self):
        self.srv.close()
        self.fake.close()
        self.tmp.cleanup()

    def events(self):
        try:
            with open(self.g.events_file) as f:
                return [json.loads(x) for x in f]
        except OSError:
            return []


class TestProxy(ProxyBase):
    config = {"client_rules": [{"contains": "notebook", "name": "Notebook"}],
              "thinking": {"on": True, "models": ["big-a"], "levels": {"light": 64},
                           "apps": [["Notebook", "light"]], "aliases": {"big-a-think": "light"}}}

    def test_json_chat_forwarded_and_usage_recorded(self):
        st, raw, _ = self.srv.request("POST", P, chat("big-a"), {"User-Agent": "my-notebook/1"})
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw)["choices"][0]["message"]["content"], "Hello there")
        path, sent = self.fake.requests[-1]
        self.assertEqual(sent["thinking_budget_tokens"], 64)      # rewritten on the way
        st, raw, _ = self.srv.request("GET", "/swapguard/usage")
        u = json.loads(raw)["usage"][-1]
        self.assertEqual((u["client"], u["model"], u["ctx"], u["think"]), ("Notebook", "big-a", 47, 64))

    def test_streaming_chat_passes_through(self):
        st, raw, r = self.srv.request("POST", P, chat("big-a", stream=True), {"X-Client": "cli"})
        self.assertEqual(st, 200)
        self.assertIn("text/event-stream", r.getheader("Content-Type"))
        self.assertEqual(swap_guard.parse_reply(raw)[0], "w0 w1 w2 ")
        self.assertIn(b"[DONE]", raw)

    def test_thinking_alias_is_served_by_target(self):
        st, _, _ = self.srv.request("POST", P, chat("big-a-think"), {"X-Client": "x"})
        self.assertEqual(st, 200)
        self.assertEqual(self.fake.requests[-1][1]["model"], "big-a")
        st, raw, _ = self.srv.request("GET", "/v1/models")
        self.assertIn("big-a-think", [m["id"] for m in json.loads(raw)["data"]])

    def test_swap_blocked_with_409(self):
        self.fake.processing.add("big-a")
        st, raw, r = self.srv.request("POST", P, chat("big-b"), {"X-Client": "intruder"})
        self.assertEqual(st, 409)
        self.assertEqual(r.getheader("X-Swap-Guard"), "blocked")
        err = json.loads(raw)["error"]
        self.assertEqual(err["code"], "model_swap_blocked")
        self.assertIn("big-a", err["message"])
        self.assertEqual(self.fake.running, ["big-a"])            # nothing was evicted
        ev = self.events()[-1]
        self.assertEqual((ev["event"], ev["client"]), ("blocked", "intruder"))

    def test_override_header_swaps(self):
        self.fake.processing.add("big-a")
        st, _, _ = self.srv.request("POST", P, chat("big-b"), {"X-Swap-Override": "yes"})
        self.assertEqual(st, 200)
        self.assertEqual(self.fake.running, ["big-b"])
        self.assertEqual(self.events()[-1]["decision"], "allowed (override)")

    def test_recent_use_through_guard_blocks_swap(self):
        self.srv.request("POST", P, chat("big-a"))
        st, _, _ = self.srv.request("POST", P, chat("big-b"))
        self.assertEqual(st, 409)

    def test_status_endpoint(self):
        self.srv.request("POST", P, chat("big-a"), {"X-Client": "cli"})
        st, raw, _ = self.srv.request("GET", "/swapguard/status")
        d = json.loads(raw)
        self.assertEqual(st, 200)
        self.assertEqual(d["running"], ["big-a"])
        self.assertEqual(d["clients"]["cli"]["n"], 1)
        self.assertEqual(d["busy_model"], "big-a")
        self.assertIn("halt", d)

    def test_status_polls_do_not_count_as_use(self):
        self.srv.request("GET", "/upstream/big-a/slots")
        self.assertNotIn("big-a", self.g.lastuse)

    def test_upstream_down_gives_502_or_fail_safe(self):
        self.g.refresh(force=True)
        self.fake.close()
        st, raw, _ = self.srv.request("POST", P, chat("big-a"))   # running per cache: forwarded, then 502
        self.assertEqual(st, 502)


if __name__ == "__main__":
    unittest.main()
