"""Request rewriting: thinking caps and aliases, model caps, date note, priority."""
import json
import tempfile
import threading
import time
import unittest

from fakes import FakeLlamaSwap, swap_guard

P = "/v1/chat/completions"

THINKING = {
    "on": True, "models": ["big-a"], "alias_target": "big-a",
    "levels": {"off": 0, "light": 512, "medium": 1500, "deep": 4000},
    "default": "off",
    "apps": [["Notebook", "off"], ["Agent", "medium"], {"match": "Chat UI", "level": "light"}, ["Script", 900]],
    "aliases": {"big-a-think": "medium", "big-a-deep": "deep"},
    "effort_apps": ["Chat UI"],
    "reasoning_object_apps": ["Agent"],
    "effort_map": {"none": "off", "low": "light", "medium": "medium", "high": "deep"},
    "step_aware": {"on": True, "apps": ["Agent"], "continuation": "light"},
}


def body(model="big-a", **kw):
    d = {"model": model, "messages": [{"role": "user", "content": "hi"}]}
    d.update(kw)
    return json.dumps(d).encode()


class RewriteBase(unittest.TestCase):
    config = {}

    def setUp(self):
        self.fake = FakeLlamaSwap(aliases={"A": "big-a"})
        self.tmp = tempfile.TemporaryDirectory()
        self.g = swap_guard.Guard(config=json.loads(json.dumps(self.config)), upstream=("127.0.0.1", self.fake.port),
                                  state_dir=self.tmp.name)
        self.g.refresh(force=True)

    def tearDown(self):
        self.fake.close()
        self.tmp.cleanup()


class TestThinking(RewriteBase):
    config = {"thinking": THINKING}

    def think(self, client, b):
        out, cap = self.g.apply_thinking(b, client, P)
        return json.loads(out), cap

    def test_app_levels(self):
        self.assertEqual(self.think("Agent one", body())[1], 1500)
        self.assertEqual(self.think("My Chat UI", body())[1], 512)
        self.assertEqual(self.think("Script", body())[1], 900)
        self.assertEqual(self.think("Notebook", body())[1], 0)
        self.assertEqual(self.think("someone else", body())[1], 0)

    def test_injected_fields_and_max_tokens(self):
        req, cap = self.think("Agent", body(max_tokens=100))
        self.assertEqual(req["chat_template_kwargs"], {"enable_thinking": True})
        self.assertEqual(req["thinking_budget_tokens"], 1500)
        self.assertEqual(req["max_tokens"], 1600)

    def test_llama_swap_alias_counts(self):
        self.assertEqual(self.think("Agent", body("A"))[1], 1500)

    def test_other_model_untouched(self):
        b = body("big-b")
        self.assertEqual(self.g.apply_thinking(b, "Agent", P), (b, 0))

    def test_thinking_alias_maps_to_target(self):
        req, cap = self.think("Notebook", body("big-a-deep"))
        self.assertEqual((req["model"], cap), ("big-a", 4000))

    def test_app_choice_is_respected(self):
        req, cap = self.think("Agent", body(chat_template_kwargs={"enable_thinking": False}))
        self.assertEqual(cap, 0)
        self.assertNotIn("thinking_budget_tokens", req)

    def test_reasoning_effort_map(self):
        self.assertEqual(self.think("Chat UI", body(reasoning_effort="high"))[1], 4000)
        self.assertEqual(self.think("Notebook", body(reasoning_effort="high"))[1], 0)   # not an effort app

    def test_reasoning_object(self):
        req, cap = self.think("Agent", body(reasoning={"enabled": True, "effort": "high"}))
        self.assertEqual(cap, 4000)
        self.assertNotIn("reasoning", req)
        # "none" is a config default, not a choice: keep the table level
        self.assertEqual(self.think("Agent", body(reasoning_effort="none"))[1], 1500)

    def test_step_aware(self):
        msgs = [{"role": "user", "content": "do it"}, {"role": "assistant", "content": None},
                {"role": "tool", "content": "result"}]
        self.assertEqual(self.think("Agent", body(messages=msgs))[1], 512)
        # an explicit effort wins over step-aware
        self.assertEqual(self.think("Agent", body(messages=msgs, reasoning_effort="high"))[1], 4000)

    def test_off_switch(self):
        self.g._static["thinking"] = dict(THINKING, on=False)
        b = body()
        self.assertEqual(self.g.apply_thinking(b, "Agent", P), (b, 0))

    def test_models_list_gets_aliases(self):
        raw = json.dumps({"data": [{"id": "big-a", "name": "Big A", "meta": {"x": 1}}]}).encode()
        ids = [m["id"] for m in json.loads(self.g.models_with_aliases(raw))["data"]]
        self.assertEqual(ids, ["big-a", "big-a-think", "big-a-deep"])

    def test_think_cap(self):
        self.assertEqual(swap_guard.think_cap("LIGHT", {"light": 5}), 5)
        self.assertEqual(swap_guard.think_cap(-3, {}), 0)
        self.assertEqual(swap_guard.think_cap("weird", {}), 0)
        self.assertEqual(swap_guard.think_cap(True, {}), 0)


class TestModelCaps(RewriteBase):
    config = {"model_caps": {"big-a": {"thinking": 300, "max_tokens": 1000}}}

    def test_caps(self):
        req = json.loads(self.g.apply_model_caps(body(max_tokens=5000), P))
        self.assertEqual((req["max_tokens"], req["thinking_budget_tokens"]), (1000, 300))
        req = json.loads(self.g.apply_model_caps(body("A"), P))
        self.assertEqual(req["max_tokens"], 1000)
        req = json.loads(self.g.apply_model_caps(body(max_tokens=10, thinking_budget_tokens=50), P))
        self.assertEqual((req["max_tokens"], req["thinking_budget_tokens"]), (10, 50))
        b = body("big-b")
        self.assertEqual(self.g.apply_model_caps(b, P), b)


class TestDateNote(RewriteBase):
    config = {"date_note": {"system_apps": ["Chat UI"], "message_apps": ["Agent"]}}

    def test_system_apps(self):
        req = json.loads(self.g.apply_date(body(), "Chat UI", P))
        self.assertEqual(req["messages"][0]["role"], "system")
        self.assertIn("Today's date is", req["messages"][0]["content"])
        b = body(messages=[{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}])
        req = json.loads(self.g.apply_date(b, "Chat UI", P))
        self.assertTrue(req["messages"][0]["content"].endswith("\n\nBe brief."))
        self.assertEqual(len(req["messages"]), 2)

    def test_untouched_for_others(self):
        b = body()
        self.assertEqual(self.g.apply_date(b, "Notebook", P), b)
        self.assertEqual(self.g.apply_date(b, "Agent", "/v1/embeddings"), b)

    def test_message_apps_newest_user_message(self):
        msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "q1"}]
        req = json.loads(self.g.apply_date(body(messages=msgs), "Agent", P, now=0))
        self.assertEqual(req["messages"][0]["content"], "S")
        self.assertTrue(req["messages"][1]["content"].startswith("[clock: Today's date is"))
        self.assertTrue(req["messages"][1]["content"].endswith("]\nq1"))

    def test_sticky_tags_keep_old_text(self):
        msgs = [{"role": "user", "content": "q1"}]
        first = json.loads(self.g.apply_date(body(messages=msgs), "Agent", P, now=0))["messages"][0]["content"]
        # next turn, much later: q1 keeps its original tag, q2 gets a fresh one
        msgs2 = [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"},
                 {"role": "user", "content": "q2"}]
        req = json.loads(self.g.apply_date(body(messages=msgs2), "Agent", P, now=86400 * 3))
        self.assertEqual(req["messages"][0]["content"], first)
        self.assertNotEqual(req["messages"][2]["content"][:60], first[:60])

    def test_non_sticky_only_tags_newest(self):
        self.g._static["date_note"] = {"message_apps": ["Agent"], "sticky": False}
        msgs = [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a"},
                {"role": "user", "content": [{"type": "text", "text": "q2"}]}]
        req = json.loads(self.g.apply_date(body(messages=msgs), "Agent", P))
        self.assertEqual(req["messages"][0]["content"], "q1")
        self.assertTrue(req["messages"][2]["content"][0]["text"].startswith("[clock:"))

    def test_template(self):
        self.g._static["date_note"] = {"system_apps": ["X"], "template": "Date: {date}"}
        req = json.loads(self.g.apply_date(body(), "X", P))
        self.assertTrue(req["messages"][0]["content"].startswith("Date: "))


class TestPriority(RewriteBase):
    config = {"priority": {"on": True, "models": ["big-a"], "first": ["Agent"], "background": ["Batch"],
                           "background_max": 1, "max_wait_s": 5}}

    def test_roles(self):
        self.assertEqual(self.g.prio_role("Agent", "big-a"), "first")
        self.assertEqual(self.g.prio_role("Nightly Batch", "big-a"), "bg")
        self.assertIsNone(self.g.prio_role("Other", "big-a"))
        self.assertIsNone(self.g.prio_role("Agent", "big-b"))

    def test_background_waits_for_priority(self):
        self.g.prio_enter("first", "big-a")
        entered = threading.Event()

        def bg():
            self.g.prio_enter("bg", "big-a")
            entered.set()
        threading.Thread(target=bg, daemon=True).start()
        self.assertFalse(entered.wait(0.3))
        self.g.prio_leave("first", "big-a")
        self.assertTrue(entered.wait(3))
        self.assertEqual(self.g.bg_n["big-a"], 1)
        self.assertEqual(self.g.prio_stats["waited"], 1)

    def test_background_slot_limit_and_timeout(self):
        self.g._static["priority"]["max_wait_s"] = 0.2
        self.g.prio_enter("bg", "big-a")
        t = time.time()
        self.g.prio_enter("bg", "big-a")          # second bg waits, times out, then proceeds
        self.assertGreaterEqual(time.time() - t, 0.15)
        self.assertEqual(self.g.prio_stats["timeouts"], 1)


class TestIdleUnload(RewriteBase):
    config = {"idle_unload": {"big-a": 1}}

    def test_unloads_after_idle(self):
        c = self.g.refresh(force=True)
        self.g.idle_unload(c)                      # first sight: starts the clock
        self.assertEqual(self.fake.unloaded, [])
        self.g.lastuse["big-a"] = time.time() - 120
        self.g.inflight["big-a"] = 1
        self.g.idle_unload(c)                      # busy: never unloaded
        self.assertEqual(self.fake.unloaded, [])
        self.g.inflight.clear()
        self.g.idle_unload(c)
        self.assertEqual(self.fake.unloaded, ["big-a"])


if __name__ == "__main__":
    unittest.main()
