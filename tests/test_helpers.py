"""Pure helpers: client naming, secret masking, reply parsing, config files."""
import json
import os
import tempfile
import unittest

from fakes import swap_guard

RULES = [
    {"header": "Authorization", "prefix": "Bearer agent-", "name": "Agent {suffix}"},
    {"header": "Authorization", "equals": "Bearer chat-ui", "name": "Chat UI"},
    {"contains": ["aiohttp", "Python/3.11"], "name": "Python agent"},
    {"regex": r"^MyBot/(?P<ver>[\d.]+)", "name": "MyBot v{ver}"},
    {"contains": "curl", "name": "curl ({value})"},
]


class TestNaming(unittest.TestCase):
    def name(self, headers, rules=RULES):
        return swap_guard.name_client(headers, rules)

    def test_x_client_wins(self):
        self.assertEqual(self.name({"X-Client": "Notebook", "User-Agent": "curl/8"}), "Notebook")

    def test_custom_client_header(self):
        self.assertEqual(swap_guard.name_client({"X-App": "A", "X-Client": "B"}, [], "X-App"), "A")

    def test_prefix_suffix_is_sanitised(self):
        self.assertEqual(self.name({"Authorization": "Bearer agent-research"}), "Agent research")
        self.assertEqual(self.name({"Authorization": "Bearer agent-<script>x"}), "Agent scriptx")
        self.assertEqual(self.name({"Authorization": "Bearer agent-"}), "Agent ?")

    def test_equals(self):
        self.assertEqual(self.name({"Authorization": "Bearer chat-ui"}), "Chat UI")

    def test_contains_all(self):
        self.assertEqual(self.name({"User-Agent": "Python/3.11 aiohttp/3.9"}), "Python agent")
        self.assertEqual(self.name({"User-Agent": "Python/3.12 aiohttp/3.9"}), "Python/3.12 aiohttp/3.9")

    def test_regex_groups(self):
        self.assertEqual(self.name({"User-Agent": "MyBot/2.1 (linux)"}), "MyBot v2.1")

    def test_value_placeholder(self):
        self.assertEqual(self.name({"User-Agent": "curl/8.5"}), "curl (curl/8.5)")

    def test_first_match_wins(self):
        rules = [{"contains": "x", "name": "first"}, {"contains": "x", "name": "second"}]
        self.assertEqual(self.name({"User-Agent": "x"}, rules), "first")

    def test_fallback_user_agent_and_unknown(self):
        self.assertEqual(self.name({"User-Agent": "u" * 100}), "u" * 60)
        self.assertEqual(self.name({}), "unknown")

    def test_bad_rules_are_ignored(self):
        self.assertEqual(self.name({"User-Agent": "z"}, ["junk", {"name": ""}, {"name": "n"}]), "z")


class TestMasking(unittest.TestCase):
    # secrets are assembled at runtime so the repository's own secret scan stays clean
    def test_known_shapes(self):
        cases = {
            "sk-" + "a1B2" * 6: "sk-***",
            "ghp" + "_" + "x" * 36: "gh-***",
            "hf" + "_" + "Y" * 30: "hf_***",
            "xoxb-" + "1" * 12: "xox-***",
            "AKIA" + "ABCDEFGHIJKLMNOP": "AKIA***",
            "123456789:" + "A" * 35: "<telegram-token>",
        }
        for secret, want in cases.items():
            out = swap_guard.mask_secrets("my key is %s ok" % secret)
            self.assertNotIn(secret, out)
            self.assertIn(want, out)

    def test_bearer_and_assignments(self):
        out = swap_guard.mask_secrets("Authorization: Bearer " + "abcdefghij" * 3)
        self.assertEqual(out, "Authorization: Bearer ***")
        out = swap_guard.mask_secrets('{"password": "hunter22", "api_key": "abcd1234"}')
        self.assertNotIn("hunter22", out)
        self.assertNotIn("abcd1234", out)

    def test_private_key_block(self):
        pem = "-----BEGIN RSA " + "PRIVATE KEY-----\nMIIabc\n-----END RSA " + "PRIVATE KEY-----"
        self.assertEqual(swap_guard.mask_secrets("x " + pem + " y"), "x <private key> y")

    def test_plain_text_untouched(self):
        s = "The skeleton key is a metaphor; a token of thanks."
        self.assertEqual(swap_guard.mask_secrets(s), s)
        self.assertIsNone(swap_guard.mask_secrets(None))


class TestParseReply(unittest.TestCase):
    def test_json_body(self):
        raw = json.dumps({"choices": [{"message": {"content": "hi", "reasoning_content": "hmm"}}]}).encode()
        self.assertEqual(swap_guard.parse_reply(raw), ("hi", "hmm", []))

    def test_sse_stream_with_tool_calls(self):
        evs = [
            {"choices": [{"delta": {"reasoning_content": "think "}}]},
            {"choices": [{"delta": {"content": "Hel"}}]},
            {"choices": [{"delta": {"content": "lo"}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": "search", "arguments": "{\"q\""}}]}}]},
            {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ": 1}"}}]}}]},
        ]
        raw = "".join("data: %s\n\n" % json.dumps(e) for e in evs) + ": keep-alive\ndata: not json\ndata: [DONE]\n\n"
        text, reasoning, tools = swap_guard.parse_reply(raw.encode())
        self.assertEqual(text, "Hello")
        self.assertEqual(reasoning, "think ")
        self.assertEqual(tools, [{"name": "search", "arguments": "{\"q\": 1}"}])

    def test_garbage(self):
        self.assertEqual(swap_guard.parse_reply(b"{broken"), ("", "", []))

    def test_text_of_parts(self):
        parts = [{"type": "text", "text": "a"}, {"type": "image_url"}, {"type": "input_audio"}, "x"]
        self.assertEqual(swap_guard.text_of(parts), "a\n[image]\n[audio]")
        self.assertEqual(swap_guard.text_of(None), "")


class TestConfigFiles(unittest.TestCase):
    def test_json_config_live_reload(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "config.json")
            with open(p, "w") as f:
                json.dump({"mode": "pin"}, f)
            g = swap_guard.Guard(config_path=p, upstream=("127.0.0.1", 1), state_dir=d)
            self.assertEqual(g.settings()["mode"], "pin")
            self.assertEqual(g.settings()["quiet_minutes"], 10)          # default kept
            with open(p, "w") as f:
                json.dump({"mode": "off"}, f)
            os.utime(p, (1, 1))                                         # force a different mtime
            self.assertEqual(g.settings()["mode"], "off")
            with open(p, "w") as f:
                f.write("{ not json")
            os.utime(p, (2, 2))
            self.assertEqual(g.settings()["mode"], "off")               # last good config kept

    def test_yaml_file_holding_json_works_without_pyyaml(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "c.yaml")
            with open(p, "w") as f:
                f.write('{"mode": "pin"}')
            saved, swap_guard.yaml = swap_guard.yaml, None
            try:
                self.assertEqual(swap_guard.load_structured(p), {"mode": "pin"})
                with open(p, "w") as f:
                    f.write("mode: pin\n")
                with self.assertRaises(RuntimeError):
                    swap_guard.load_structured(p)
            finally:
                swap_guard.yaml = saved

    @unittest.skipIf(swap_guard.yaml is None, "PyYAML not installed")
    def test_example_config_parses(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cfg = swap_guard.load_structured(os.path.join(root, "config.example.yaml"))
        self.assertIn(cfg["mode"], ("smart", "pin", "off"))
        self.assertIsInstance(cfg["client_rules"], list)

    def test_example_json_config_parses(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cfg = swap_guard.load_structured(os.path.join(root, "config.example.json"))
        self.assertEqual(cfg["mode"], "smart")

    def test_env_paths(self):
        old = dict(os.environ)
        try:
            os.environ["SWAP_GUARD_STATE_DIR"] = "/tmp/sg-state"
            os.environ["SWAP_GUARD_CONFIG"] = "/tmp/sg.json"
            self.assertEqual(swap_guard.default_state_dir(), "/tmp/sg-state")
            self.assertEqual(swap_guard.default_config_path(), "/tmp/sg.json")
            del os.environ["SWAP_GUARD_STATE_DIR"]
            os.environ["XDG_STATE_HOME"] = "/tmp/xdg"
            self.assertEqual(swap_guard.default_state_dir(), "/tmp/xdg/swap-guard")
        finally:
            os.environ.clear()
            os.environ.update(old)

    def test_parse_upstream(self):
        self.assertEqual(swap_guard.parse_upstream("http://127.0.0.1:8079/"), ("127.0.0.1", 8079))
        self.assertEqual(swap_guard.parse_upstream(":9000"), ("127.0.0.1", 9000))


if __name__ == "__main__":
    unittest.main()
