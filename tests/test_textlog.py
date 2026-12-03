"""Text log: what is written, masking, permissions, exclusions, retention."""
import glob
import json
import os
import stat
import time
import unittest

from fakes import chat
from test_proxy import ProxyBase

P = "/v1/chat/completions"
PERSONA = "You are Journal Buddy, a private diary companion."


def sysmsg(model, system, user):
    return {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}


class TestTextLog(ProxyBase):
    config = {"text_log": {"on": True, "keep_days": 30, "exclude_clients": ["Secret App"],
                           "exclude_persona": [PERSONA[:20]]}}

    def records(self, wait=1.0):
        self.g.flush_text(10)               # the single writer has written everything queued so far
        end = time.time() + wait
        while True:
            files = glob.glob(os.path.join(self.g.text_dir(), "*.jsonl"))
            recs = []
            for fn in files:
                with open(fn) as f:
                    recs += [json.loads(x) for x in f]
            if recs or time.time() > end:
                return recs, files
            time.sleep(0.05)

    def settle(self):
        time.sleep(0.1)                     # let the request finish handing its record to the writer
        self.assertTrue(self.g.flush_text(10))

    def test_records_newest_message_and_reply_masked(self):
        secret = "sk-" + "Z9" * 12
        self.fake.reply_text = "your key " + secret + " is safe"
        st, _, _ = self.srv.request("POST", P, sysmsg("big-a", "Be brief.", "my key is " + secret), {"X-Client": "cli"})
        self.assertEqual(st, 200)
        recs, files = self.records()
        self.assertEqual(len(recs), 1)
        r = recs[0]
        self.assertEqual((r["client"], r["model"], r["in_role"], r["system"]), ("cli", "big-a", "user", "Be brief."))
        self.assertNotIn(secret, json.dumps(r))
        self.assertIn("sk-***", r["in"])
        self.assertIn("sk-***", r["out"])
        self.assertEqual(stat.S_IMODE(os.stat(files[0]).st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(os.stat(self.g.text_dir()).st_mode), 0o700)
        # usage record links to the text record
        u = self.g.usage[-1]
        self.assertEqual(u["tid"], r["tid"])

    def test_system_prompt_only_when_changed(self):
        for user in ("one", "two"):
            self.srv.request("POST", P, sysmsg("big-a", "Same system", user), {"X-Client": "cli"})
        self.srv.request("POST", P, sysmsg("big-a", "New system", "three"), {"X-Client": "cli"})
        self.settle()
        recs, _ = self.records()
        recs.sort(key=lambda r: r["in"])
        by_in = {r["in"]: r for r in recs}
        self.assertIn("system", by_in["one"])
        self.assertNotIn("system", by_in["two"])
        self.assertEqual(by_in["three"]["system"], "New system")

    def test_streamed_reply_logged(self):
        self.srv.request("POST", P, chat("big-a", "stream me", stream=True), {"X-Client": "cli"})
        recs, _ = self.records()
        self.assertEqual(recs[0]["out"], "w0 w1 w2 ")

    def test_persona_exclusion_counts_only(self):
        self.srv.request("POST", P, sysmsg("big-a", PERSONA, "dear diary"), {"X-Client": "diary"})
        self.settle()
        recs, _ = self.records(wait=0.1)
        self.assertEqual(recs, [])
        st, raw, _ = self.srv.request("GET", "/swapguard/status")
        skips = json.loads(raw)["text_log_skips"]
        self.assertEqual(list(skips.values()), [1])
        self.assertEqual(len(self.g.usage), 1)                   # numbers are still kept

    def test_client_exclusion(self):
        self.srv.request("POST", P, chat("big-a"), {"X-Client": "Secret App"})
        self.settle()
        self.assertEqual(self.records(wait=0.1)[0], [])

    def test_off_writes_nothing(self):
        self.g._static["text_log"] = {"on": False}
        self.srv.request("POST", P, chat("big-a"), {"X-Client": "cli"})
        self.settle()
        self.assertFalse(os.path.exists(self.g.text_dir()))

    def test_retention(self):
        d = self.g.text_dir()
        os.makedirs(d, mode=0o700)
        old = os.path.join(d, "2000-01-01.jsonl")
        with open(old, "w") as f:
            f.write("{}\n")
        os.utime(old, (time.time() - 40 * 86400,) * 2)
        self.srv.request("POST", P, chat("big-a"), {"X-Client": "cli"})
        self.records()
        self.settle()
        self.assertFalse(os.path.exists(old))

    def test_tool_result_and_tool_calls(self):
        req = {"model": "big-a", "tools": [{"type": "function", "function": {"name": "search"}}],
               "messages": [{"role": "user", "content": "q"}, {"role": "tool", "content": "result text"}]}
        self.srv.request("POST", P, req, {"X-Client": "cli"})
        r = self.records()[0][0]
        self.assertEqual((r["in_role"], r["in"], r["tools_offered"]), ("tool", "result text", ["search"]))


if __name__ == "__main__":
    unittest.main()
