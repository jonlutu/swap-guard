import socket
import tempfile
import time
import unittest

from fakes import FakeLlamaSwap, swap_guard


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class DecideBase(unittest.TestCase):
    config = {}
    fake_kw = {}

    def setUp(self):
        self.fake = FakeLlamaSwap(**self.fake_kw)
        self.tmp = tempfile.TemporaryDirectory()
        self.g = swap_guard.Guard(config=dict(self.config), upstream=("127.0.0.1", self.fake.port),
                                  state_dir=self.tmp.name, notify_fn=lambda *a: None)

    def tearDown(self):
        self.fake.close()
        self.tmp.cleanup()

    def decide(self, model, override=False, client="tester"):
        self.g.refresh(force=True)
        return self.g.decide(model, client, override)


class TestDecide(DecideBase):
    fake_kw = {"aliases": {"a-alias": "big-a"}}

    def test_use_running_model(self):
        ok, info = self.decide("big-a")
        self.assertTrue(ok)
        self.assertEqual(info["kind"], "use")

    def test_alias_resolves_to_running_model(self):
        ok, info = self.decide("a-alias")
        self.assertTrue(ok)
        self.assertEqual((info["kind"], info["model"]), ("use", "big-a"))

    def test_load_when_nothing_resident(self):
        self.fake.running = []
        ok, info = self.decide("big-b")
        self.assertTrue(ok)
        self.assertEqual(info["kind"], "load")

    def test_swap_allowed_when_quiet(self):
        self.g.busy.update(at=time.time() - 3600, model="big-a")
        ok, info = self.decide("big-b")
        self.assertTrue(ok)
        self.assertEqual((info["kind"], info["decision"]), ("swap", "allowed (quiet)"))

    def test_swap_allowed_with_no_history(self):
        ok, info = self.decide("big-b")
        self.assertTrue(ok)
        self.assertEqual(info["decision"], "allowed (quiet)")

    def test_blocked_while_resident_busy(self):
        self.fake.processing.add("big-a")
        ok, info = self.decide("big-b")
        self.assertFalse(ok)
        self.assertEqual(info["decision"], "blocked (resident model busy)")
        self.assertIsNone(info["quiet_left_s"])
        self.assertIn("big-a", self.g.block_message(info))

    def test_blocked_while_inflight_through_guard(self):
        self.g.inflight["big-a"] = 1
        ok, info = self.decide("big-b")
        self.assertFalse(ok)

    def test_blocked_when_recently_used(self):
        self.g.busy.update(at=time.time() - 90, model="big-a")
        ok, info = self.decide("big-b")
        self.assertFalse(ok)
        self.assertEqual(info["decision"], "blocked (resident model used 1 min ago)")
        self.assertGreater(info["quiet_left_s"], 400)
        self.assertIn("in about", self.g.block_message(info))

    def test_override_header_allows(self):
        self.fake.processing.add("big-a")
        ok, info = self.decide("big-b", override=True)
        self.assertTrue(ok)
        self.assertEqual(info["decision"], "allowed (override)")

    def test_unknown_model_is_treated_as_swap(self):
        self.fake.processing.add("big-a")
        ok, info = self.decide("not-in-list")
        self.assertFalse(ok)
        self.assertEqual(info["kind"], "swap")

    def test_restart_keeps_ownership(self):
        # nothing loaded (e.g. llama-swap restarted) but big-a was busy a minute ago
        self.fake.running = []
        self.g.busy.update(at=time.time() - 60, model="big-a")
        ok, info = self.decide("big-b")
        self.assertFalse(ok)
        self.assertEqual(info["resident"], ["big-a"])
        ok, info = self.decide("big-a")
        self.assertTrue(ok)
        self.assertEqual(info["kind"], "load")

    def test_persist_and_restore(self):
        self.g.busy.update(at=123.0, model="big-a")
        self.g.clients["x"] = {"n": 2, "last": 1.0}
        self.g.persist()
        g2 = swap_guard.Guard(config={}, upstream=("127.0.0.1", self.fake.port), state_dir=self.tmp.name)
        g2.restore()
        self.assertEqual(g2.busy, {"at": 123.0, "model": "big-a"})
        self.assertEqual(g2.clients["x"]["n"], 2)


class TestModes(DecideBase):
    def test_mode_off(self):
        self.g._static["mode"] = "off"
        self.fake.processing.add("big-a")
        ok, info = self.decide("big-b")
        self.assertTrue(ok)
        self.assertEqual(info["decision"], "allowed (guard off)")

    def test_mode_pin_blocks_even_when_quiet(self):
        self.g._static["mode"] = "pin"
        ok, info = self.decide("big-b")
        self.assertFalse(ok)
        self.assertEqual(info["decision"], "blocked (pinned)")
        self.assertIn("pinned", self.g.block_message(info))

    def test_pin_still_allows_use(self):
        self.g._static["mode"] = "pin"
        self.assertTrue(self.decide("big-a")[0])


class TestFailSafe(unittest.TestCase):
    def test_unreachable_upstream_blocks(self):
        with tempfile.TemporaryDirectory() as d:
            g = swap_guard.Guard(config={}, upstream=("127.0.0.1", free_port()), state_dir=d)
            ok, info = g.decide("anything", "tester")
            self.assertFalse(ok)
            self.assertIn("could not verify", info["decision"])
            self.assertIn("cannot see", g.block_message(info))

    def test_stale_running_list_only_allows_running(self):
        fake = FakeLlamaSwap()
        try:
            with tempfile.TemporaryDirectory() as d:
                g = swap_guard.Guard(config={}, upstream=("127.0.0.1", fake.port), state_dir=d)
                g.refresh(force=True)
                fake.close()                          # upstream gone; cached state goes stale
                g.cache["rt"] = time.time() - 100
                ok, info = g.decide("big-a", "t")
                self.assertTrue(ok)
                self.assertEqual(info["kind"], "use")
                ok, info = g.decide("big-b", "t")
                self.assertFalse(ok)
        finally:
            try:
                fake.server.server_close()
            except Exception:
                pass


class TestGroups(DecideBase):
    fake_kw = {"models": ("big-a", "side-1", "side-2", "embed"), "running": ("big-a", "side-1", "embed")}
    config = {"groups": {
        "main": {"swap": True, "exclusive": False, "members": ["big-a"]},
        "side": {"swap": True, "exclusive": False, "members": ["side-1", "side-2"]},
        "always": {"persistent": True, "swap": False, "members": ["embed"]},
    }, "group_quiet_minutes": {}}

    def test_sidecar_is_always_safe(self):
        self.fake.processing.add("big-a")
        self.fake.running = ["big-a"]
        ok, info = self.decide("embed")
        self.assertTrue(ok)
        self.assertEqual(info["kind"], "load")

    def test_other_group_busy_does_not_block(self):
        self.fake.processing.add("big-a")
        self.g.busy.update(at=time.time(), model="big-a")
        ok, info = self.decide("side-2")
        self.assertTrue(ok, info)
        self.assertEqual(info["resident"], ["side-1"])

    def test_same_group_busy_blocks(self):
        self.fake.processing.add("side-1")
        ok, info = self.decide("side-2")
        self.assertFalse(ok)
        self.assertEqual(info["resident"], ["side-1"])

    def test_group_clock_used(self):
        self.g.gbusy["side"] = {"at": time.time() - 30, "model": "side-1"}
        ok, info = self.decide("side-2")
        self.assertFalse(ok)
        self.assertIn("used 0 min ago", info["decision"])

    def test_group_quiet_zero_blocks_only_while_answering(self):
        self.g._static["group_quiet_minutes"] = {"side": 0}
        self.g.gbusy["side"] = {"at": time.time() - 1, "model": "side-1"}
        self.assertTrue(self.decide("side-2")[0])
        self.fake.processing.add("side-1")
        ok, info = self.decide("side-2")
        self.assertFalse(ok)
        self.assertIn("shares its swap group", self.g.block_message(info))

    def test_group_owner_after_restart(self):
        self.fake.running = ["big-a"]
        self.g.gbusy["side"] = {"at": time.time() - 30, "model": "side-1"}
        ok, info = self.decide("side-2")
        self.assertFalse(ok)
        self.assertEqual(info["resident"], ["side-1"])

    def test_mark_busy_updates_group_clock(self):
        self.g.refresh(force=True)
        self.g.mark_busy("side-1")
        self.assertIn("side", self.g.gbusy)
        self.g.mark_busy("embed")                    # sidecars never own the slot
        self.assertEqual(self.g.busy["model"], "side-1")


class TestLlamaSwapConfigFile(unittest.TestCase):
    def test_groups_from_json_llama_swap_config(self):
        import json
        import os
        fake = FakeLlamaSwap(models=("big-a", "embed"), running=("big-a",))
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "llama-swap.json")
            with open(p, "w") as f:
                json.dump({"groups": {"always": {"persistent": True, "members": ["embed"]}}}, f)
            g = swap_guard.Guard(config={"llama_swap_config": p}, upstream=("127.0.0.1", fake.port), state_dir=d)
            fake.processing.add("big-a")
            g.refresh(force=True)
            self.assertEqual(g.cache["sidecar"], {"embed"})
            self.assertTrue(g.decide("embed", "t")[0])
        fake.close()


if __name__ == "__main__":
    unittest.main()
