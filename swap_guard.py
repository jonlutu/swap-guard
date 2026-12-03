#!/usr/bin/env python3
"""swap_guard.py - an OpenAI-compatible gatekeeper in front of llama-swap.

Every LLM client on the box talks to Swap Guard instead of llama-swap. The guard forwards
everything (streaming untouched) EXCEPT:

  * A request for a model that is not loaded, where loading it would evict a resident model
    that is busy (or was used in the last `quiet_minutes`), is refused with HTTP 409 and a
    plain-English message instead of silently breaking whoever is using that model.
    Swap groups are read from llama-swap's config: a non-exclusive swapping group only
    evicts its own members, so only those members are protected against it.
  * The halt switch (/swapguard/halt) refuses generation requests with HTTP 423 - for every
    app or for one app - and cuts the answers that app is producing right now.

On top of that, optional and config-driven: per-app priority on a shared model, per-app
thinking caps and thinking aliases, a date/clock note for apps that need it, idle unload,
per-model token ceilings, usage stats from llama-server `timings`, and a private text log.

Python 3 stdlib only. PyYAML is optional (needed only to read YAML config files).

Fail-open for plumbing (a bug in an optional feature forwards the request untouched) but
fail-SAFE for the swap decision (if the guard cannot see what is loaded, it refuses
anything that is not provably harmless).
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import queue
import re
import secrets
import socket
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    import yaml  # optional
except ImportError:  # pragma: no cover - exercised in the slim container
    yaml = None

__version__ = "1.0.0"

CHAT_PATHS = ("/v1/chat/completions", "/chat/completions")
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te",
       "trailers", "transfer-encoding", "upgrade", "content-length"}
TEXT_CAP = 4 * 1024 * 1024      # bytes of a reply kept for the text log
USAGE_KEEP = 400                # usage records kept in memory
CLOCK_KEEP = 4000               # sticky clock tags kept in memory

DEFAULTS = {
    "mode": "smart",            # smart | pin | off
    "quiet_minutes": 10,
    "group_quiet_minutes": {},
    "llama_swap_config": None,  # path to llama-swap's config.yaml (for swap groups)
    "groups": None,             # or: the same `groups:` mapping inline
    "client_header": "X-Client",
    "client_rules": [],
    "block_hint": "",
    "thinking": {},
    "model_caps": {},
    "idle_unload": {},
    "date_note": {},
    "priority": {},
    "text_log": {},
    "notify": {},
    "admin_token_env": "SWAP_GUARD_ADMIN_TOKEN",
}


# ---------------------------------------------------------------------------------------------
# Paths and config files

def _xdg(var, fallback):
    return os.environ.get(var) or os.path.join(os.path.expanduser("~"), fallback)


def default_config_path():
    if os.environ.get("SWAP_GUARD_CONFIG"):
        return os.environ["SWAP_GUARD_CONFIG"]
    base = os.path.join(_xdg("XDG_CONFIG_HOME", ".config"), "swap-guard")
    for name in ("config.yaml", "config.yml", "config.json"):
        if os.path.exists(os.path.join(base, name)):
            return os.path.join(base, name)
    return os.path.join(base, "config.yaml")


def default_state_dir():
    return os.environ.get("SWAP_GUARD_STATE_DIR") or os.path.join(_xdg("XDG_STATE_HOME", ".local/state"), "swap-guard")


def load_structured(path):
    """Read a YAML or JSON file. YAML needs PyYAML; JSON never does."""
    with open(path) as f:
        text = f.read()
    if path.endswith((".yaml", ".yml")):
        if yaml is not None:
            return yaml.safe_load(text) or {}
        try:
            return json.loads(text)          # JSON is valid YAML: works without PyYAML
        except ValueError:
            raise RuntimeError("%s is YAML but PyYAML is not installed (pip install pyyaml), "
                               "or use a .json config" % path)
    return json.loads(text) if text.strip() else {}


def parse_upstream(value):
    """'127.0.0.1:8079' or 'http://127.0.0.1:8079' -> (host, port)."""
    v = str(value).split("://", 1)[-1].rstrip("/")
    host, _, port = v.rpartition(":")
    return (host or "127.0.0.1"), int(port)


# ---------------------------------------------------------------------------------------------
# Small pure helpers (unit-tested directly)

_SECRET = [(re.compile(p), r) for p, r in (
    (r"sk-[A-Za-z0-9_\-]{16,}", "sk-***"),
    (r"(ghp|gho|ghs|ghu|ghr|github_pat)_[A-Za-z0-9_]{20,}", "gh-***"),
    (r"hf_[A-Za-z0-9]{20,}", "hf_***"),
    (r"xox[abpr]-[A-Za-z0-9\-]{10,}", "xox-***"),
    (r"AKIA[0-9A-Z]{16}", "AKIA***"),
    (r"\b\d{8,10}:[A-Za-z0-9_\-]{35}\b", "<telegram-token>"),
    (r"(?i)(bearer\s+)[A-Za-z0-9._\-]{20,}", r"\1***"),
    (r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----", "<private key>"),
    (r'(?i)("?(?:password|passwd|secret|api[_-]?key|token)"?\s*[:=]\s*"?)[^"\s,}]{4,}', r"\1***"))]


def mask_secrets(text):
    """Best-effort masking of well-known secret shapes. Not a guarantee (see README)."""
    if not isinstance(text, str):
        return text
    for rx, rep in _SECRET:
        text = rx.sub(rep, text)
    return text


def text_of(content):
    """Plain text of an OpenAI message `content` (string or list of parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for p in content:
            if isinstance(p, dict):
                if p.get("type") == "text":
                    out.append(p.get("text") or "")
                elif p.get("type") in ("image_url", "input_image", "image"):
                    out.append("[image]")
                elif p.get("type") in ("input_audio", "audio"):
                    out.append("[audio]")
        return "\n".join(out)
    return "" if content is None else str(content)


def parse_reply(raw):
    """(text, reasoning, tool_calls) from a chat completion JSON body or an SSE stream."""
    content, reasoning, tools = [], [], {}

    def take(msg):
        if not isinstance(msg, dict):
            return
        if msg.get("content"):
            content.append(text_of(msg["content"]))
        if msg.get("reasoning_content"):
            reasoning.append(msg["reasoning_content"])
        for tc in msg.get("tool_calls") or []:
            k = tc.get("index", len(tools))
            cur = tools.setdefault(k, {"name": "", "arguments": ""})
            f = tc.get("function") or {}
            cur["name"] += f.get("name") or ""
            cur["arguments"] += f.get("arguments") or ""

    txt = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
    if txt.lstrip().startswith("{"):
        try:
            for ch in json.loads(txt).get("choices") or []:
                take(ch.get("message"))
        except ValueError:
            pass
    else:
        for line in txt.splitlines():
            if not line.startswith("data:") or line[5:].strip() in ("", "[DONE]"):
                continue
            try:
                for ch in json.loads(line[5:]).get("choices") or []:
                    take(ch.get("delta"))
            except (ValueError, AttributeError):
                continue
    return "".join(content), "".join(reasoning), [tools[k] for k in sorted(tools)]


def think_cap(level, levels):
    """'light' -> levels['light']; a number is a cap in tokens; anything unknown -> 0 (off)."""
    if isinstance(level, bool):
        return 0
    if isinstance(level, (int, float)):
        return max(0, int(level))
    return int(levels.get(str(level).lower(), 0))


def _clean(s, n=30):
    return re.sub(r"[^\w.-]", "", s)[:n]


def name_client(headers, rules, client_header="X-Client"):
    """Name the calling app from its headers.

    1. An explicit `X-Client` header (configurable) always wins.
    2. `client_rules`, first match wins. Each rule: `header` (default User-Agent) plus one of
       `equals`, `prefix`, `contains` (string or list, all must occur) or `regex`; `name` may use
       {value}, {suffix} (text after `prefix`, sanitised) and named regex groups.
    3. Otherwise the first 60 characters of the User-Agent, or "unknown".
    """
    get = headers.get
    if client_header and get(client_header):
        return str(get(client_header))[:80]
    for r in rules or []:
        if not isinstance(r, dict) or not r.get("name"):
            continue
        val = get(r.get("header") or "User-Agent") or ""
        fields = {"value": val[:60], "suffix": ""}
        if "equals" in r:
            ok = val.strip() == str(r["equals"])
        elif "prefix" in r:
            ok = val.startswith(str(r["prefix"]))
            fields["suffix"] = _clean(val[len(str(r["prefix"])):]) or "?"
        elif "contains" in r:
            need = r["contains"] if isinstance(r["contains"], list) else [r["contains"]]
            ok = bool(val) and all(str(x) in val for x in need)
        elif "regex" in r:
            m = re.search(str(r["regex"]), val)
            ok = bool(m)
            if m:
                fields.update({k: _clean(v or "") for k, v in m.groupdict().items()})
        else:
            ok = False
        if ok:
            try:
                return str(r["name"]).format(**fields)
            except (KeyError, IndexError, ValueError):
                return str(r["name"])
    ua = get("User-Agent") or ""
    return ua[:60] or "unknown"


def _matches(client, keys):
    low = client.lower()
    return any(str(k).lower() in low for k in keys or [])


def date_note_text(now=None, template=None):
    t = time.localtime(now if now is not None else time.time())
    date = "%s, %s %d, %d" % (time.strftime("%A", t), time.strftime("%B", t), t.tm_mday, t.tm_year)
    tmpl = template or ("Today's date is {date} (local time {time}, {tz}). Treat this as the present: "
                        "\"today\", \"now\" and \"latest\" mean this date.")
    return tmpl.format(date=date, time=time.strftime("%H:%M", t), tz=time.strftime("%Z", t))


# ---------------------------------------------------------------------------------------------
# The guard: all state lives here so tests can run several in one process.

class Guard:
    def __init__(self, config=None, config_path=None, upstream=None, state_dir=None,
                 notify_fn=None):
        self._static = config                      # a dict (tests) or None (read config_path live)
        self.config_path = config_path or (None if config is not None else default_config_path())
        self._cfg_cache = (None, dict(DEFAULTS))
        env_up = os.environ.get("SWAP_GUARD_UPSTREAM")
        self.up_host, self.up_port = upstream or parse_upstream(
            env_up or self.settings().get("upstream") or "127.0.0.1:8079")
        self.state_dir = state_dir or self.settings().get("state_dir") or default_state_dir()
        self.state_file = os.path.join(self.state_dir, "state.json")
        self.events_file = os.path.join(self.state_dir, "events.jsonl")
        self.halt_file = os.path.join(self.state_dir, "halt.json")
        self.notify_fn = notify_fn or self._notify
        self.alias_ttl, self.running_ttl, self.stale_after = 60.0, 2.0, 30.0

        self.lock = threading.RLock()
        self.cache = {"t": 0.0, "alias": {}, "sidecar": set(), "group_of": {}, "running": [], "rt": 0.0}
        self.busy = {"at": 0.0, "model": None}     # last time a resident (non-sidecar) model was busy
        self.gbusy = {}                            # group -> {"at", "model"}
        self.inflight = {}                         # model -> requests being proxied now
        self.clients = {}                          # client name -> {last, model, n, usage}
        self.usage = []
        self.lastuse = {}                          # model -> last real request (for idle unload)
        self.clock_tags = {}
        self.clock_lock = threading.Lock()
        self.prio = threading.Condition()
        self.first_n, self.bg_n = {}, {}
        self.prio_stats = {"waited": 0, "wait_s": 0.0, "timeouts": 0}
        self.active = {}                           # id -> [client, upstream conn, cut flag]
        self.active_lock = threading.Lock()
        self.sys_seen = {}
        self._text_q = queue.Queue()          # one ordered writer: records land in reply order
        self._text_worker = None
        self.text_skips = {}

    # -- config ---------------------------------------------------------------------------
    def settings(self):
        if self._static is not None:
            s = dict(DEFAULTS)
            s.update(self._static)
            return s
        try:
            mt = os.path.getmtime(self.config_path)
        except OSError:
            return dict(DEFAULTS)
        if self._cfg_cache[0] != mt:
            try:
                s = dict(DEFAULTS)
                s.update(load_structured(self.config_path) or {})
                self._cfg_cache = (mt, s)
            except Exception as e:          # keep the last good config
                print("swap-guard: config not loaded: %s" % e, file=sys.stderr, flush=True)
        return self._cfg_cache[1]

    def log_event(self, ev):
        ev = dict(ev, t=round(time.time(), 2))
        try:
            os.makedirs(self.state_dir, mode=0o700, exist_ok=True)
            with open(self.events_file, "a") as f:
                f.write(json.dumps(ev, default=str) + "\n")
        except OSError:
            pass

    # -- upstream state -------------------------------------------------------------------
    def _up_json(self, path, timeout=5, method="GET"):
        c = http.client.HTTPConnection(self.up_host, self.up_port, timeout=timeout)
        try:
            c.request(method, path)
            r = c.getresponse()
            return json.loads(r.read() or b"null")
        finally:
            c.close()

    def _groups(self):
        s = self.settings()
        if s.get("llama_swap_config"):
            cfg = load_structured(os.path.expanduser(s["llama_swap_config"])) or {}
            return (((cfg.get("routing") or {}).get("router") or {}).get("settings") or {}).get("groups") \
                or cfg.get("groups") or {}
        return s.get("groups") or {}

    def refresh(self, force=False):
        """Alias map + groups (cached alias_ttl s) and the running list (cached running_ttl s)."""
        now = time.time()
        with self.lock:
            if force or now - self.cache["t"] > self.alias_ttl:
                try:
                    alias = {}
                    for m in self._up_json("/v1/models").get("data", []):
                        ls = (m.get("meta") or {}).get("llamaswap") or {}
                        if ls.get("type") == "alias" and ls.get("modelID"):
                            alias[m["id"]] = ls["modelID"]
                            continue
                        alias.setdefault(m["id"], m["id"])
                        for a in ls.get("aliases") or []:
                            alias[a] = m["id"]
                    side, group_of = set(), {}
                    try:
                        groups = self._groups()
                    except Exception as e:
                        groups = {}
                        self.log_event({"event": "groups_unreadable", "error": str(e)})
                    for gname, g in (groups or {}).items():
                        g = g or {}
                        mem = set(g.get("members") or [])
                        if g.get("swap", True) and not g.get("persistent"):
                            if not g.get("exclusive", True):
                                for m in mem:
                                    group_of[m] = gname
                        else:
                            side |= mem               # never evicts anything: always safe
                    self.cache.update(t=now, alias=alias, sidecar=side, group_of=group_of)
                except Exception:
                    pass
            if force or now - self.cache["rt"] > self.running_ttl:
                try:
                    r = self._up_json("/running", 3)
                    self.cache["running"] = [x.get("model") for x in (r.get("running") or [])]
                    self.cache["rt"] = now
                except Exception:
                    pass
            return dict(self.cache)

    def slots_busy(self, model):
        try:
            s = self._up_json("/upstream/%s/slots" % model, 3)
            return isinstance(s, list) and any(x.get("is_processing") for x in s)
        except Exception:
            return False

    def mark_busy(self, model):
        if model in self.cache["sidecar"]:
            return
        now = time.time()
        with self.lock:
            self.busy.update(at=now, model=model)
            g = (self.cache.get("group_of") or {}).get(model)
            if g:
                self.gbusy[g] = {"at": now, "model": model}

    # -- persistence ------------------------------------------------------------------------
    def persist(self):
        try:
            os.makedirs(self.state_dir, mode=0o700, exist_ok=True)
            tmp = self.state_file + ".tmp"
            with self.lock, open(tmp, "w") as f:
                json.dump({"busy": self.busy, "gbusy": self.gbusy, "clients": self.clients}, f)
            os.replace(tmp, self.state_file)
        except OSError:
            pass

    def restore(self):
        """A restart must not open a swap window: keep the last-busy times and client list."""
        try:
            with open(self.state_file) as f:
                d = json.load(f)
            self.busy.update(d.get("busy") or {})
            self.gbusy.update(d.get("gbusy") or {})
            self.clients.update(d.get("clients") or {})
        except (OSError, ValueError):
            pass

    # -- background sampler -----------------------------------------------------------------
    def idle_unload(self, c):
        """`idle_unload: {model: minutes}`: unload a model after N minutes without real requests.
        Only requests through the guard count (status polls of /slots do not)."""
        now = time.time()
        for m, mins in (self.settings().get("idle_unload") or {}).items():
            if m not in c["running"]:
                self.lastuse.pop(m, None)
                continue
            last = self.lastuse.setdefault(m, now)
            if self.inflight.get(m) or now - last < float(mins) * 60:
                continue
            try:
                cn = http.client.HTTPConnection(self.up_host, self.up_port, timeout=60)
                cn.request("POST", "/api/models/unload/%s" % m)
                st = cn.getresponse().status
                cn.close()
            except Exception as e:
                st = str(e)
            self.log_event({"event": "idle_unload", "model": m, "idle_min": int((now - last) // 60), "status": st})
            self.lastuse.pop(m, None)

    def sample_once(self):
        self.persist()
        c = self.refresh()
        self.idle_unload(c)
        for m in c["running"]:
            if m not in c["sidecar"] and (self.inflight.get(m) or self.slots_busy(m)):
                self.mark_busy(m)

    def sampler(self, interval=5.0):
        while True:
            try:
                self.sample_once()
            except Exception:
                pass
            time.sleep(interval)

    # -- the swap decision ------------------------------------------------------------------
    def decide(self, model_req, client, override=False):
        """(allow, info). info.kind is use | load | swap; info.decision explains a swap."""
        s = self.settings()
        c = self.refresh()
        alias, group_of = c["alias"], c.get("group_of") or {}
        model = alias.get(model_req, model_req)
        running = c["running"]
        resident = [m for m in running if m not in c["sidecar"]]
        info = {"requested": model_req, "model": model, "resident": resident, "client": client, "mode": s["mode"]}
        if not alias or not c["rt"] or time.time() - c["rt"] > self.stale_after:
            # FAIL SAFE: cannot verify what is loaded -> only an already-running model is safe
            if model in running:
                return True, dict(info, kind="use")
            return False, dict(info, kind="swap", decision="blocked (guard could not verify llama-swap state)")
        g = group_of.get(model)
        gb = self.gbusy.get(g) if g else None
        if g and not gb and self.busy["model"] and group_of.get(alias.get(self.busy["model"], self.busy["model"])) == g:
            gb = self.busy                         # no per-group record yet: fall back to the global one
        if g and model not in running:
            # a non-exclusive group only unloads its own members; other models are not at risk
            resident = [m for m in resident if group_of.get(m) == g]
            if not resident and gb and gb.get("model") and gb["model"] != model:
                resident = [gb["model"]]
        elif not resident and self.busy["model"] and self.busy["model"] not in c["sidecar"]:
            # nothing loaded right now (e.g. just after a restart): the model that was busy
            # recently still "owns" the slot until the quiet period has passed
            last = alias.get(self.busy["model"], self.busy["model"])
            if model != last:
                resident = [last]
        info["resident"] = resident
        if model in running or model in c["sidecar"] or not resident:
            info["kind"] = "use" if model in running else "load"
            return True, info
        # Anything not provably harmless is treated as an eviction (an unresolved alias, too).
        info["kind"] = "swap"
        if s["mode"] == "off":
            info["decision"] = "allowed (guard off)"
            return True, info
        if override:
            info["decision"] = "allowed (override)"
            return True, info
        if s["mode"] == "pin":
            info["decision"] = "blocked (pinned)"
            return False, info
        quiet = float(s.get("quiet_minutes", 10)) * 60
        gq = (s.get("group_quiet_minutes") or {}).get(g) if g else None
        if gq is not None:
            quiet = float(gq) * 60
            info["group_quiet"] = g
        clock = (gb or {}).get("at") if g else self.busy["at"]
        since = time.time() - clock if clock else None
        busy_now = any(self.inflight.get(m) for m in resident) or any(self.slots_busy(m) for m in resident)
        if busy_now or (since is not None and since < quiet):
            info["decision"] = "blocked (resident model busy)" if busy_now else \
                "blocked (resident model used %d min ago)" % int(since // 60)
            info["quiet_left_s"] = None if busy_now else int(quiet - since)
            return False, info
        info["decision"] = "allowed (quiet)"
        return True, info

    def block_message(self, info):
        res = ", ".join(info["resident"])
        hint = self.settings().get("block_hint") or ""
        if info.get("decision") == "blocked (pinned)":
            return "Swap Guard: '%s' is not loaded and the guard is pinned to %s. %s" % (
                info["requested"], res, hint)
        if info.get("decision", "").startswith("blocked (guard could not verify"):
            return ("Swap Guard: cannot see which models llama-swap has loaded, so it will not load '%s' "
                    "(that might evict a busy model). Try again shortly." % info["requested"])
        if info.get("group_quiet") is not None and info.get("quiet_left_s") is None:
            return ("Swap Guard: '%s' shares its swap group with %s, which is answering a request right now. "
                    "It will switch as soon as that answer finishes - try again in a moment."
                    % (info["requested"], res))
        wait = info.get("quiet_left_s")
        when = "right now" if wait is None else "within the last few minutes"
        return ("Swap Guard: '%s' is not loaded. Loading it would unload %s, which was in use %s - "
                "switching now would interrupt that work. Use %s, try again%s, or resend with header "
                "'X-Swap-Override: yes' if you are sure.%s"
                % (info["requested"], res, when, res,
                   (" in about %d min" % max(1, wait // 60)) if wait else " when it is idle",
                   (" " + hint) if hint else ""))

    # -- request rewriting ----------------------------------------------------------------------
    def apply_model_caps(self, body, path):
        """`model_caps: {model: {thinking: N, max_tokens: M}}` - only lowers/adds limits."""
        caps = self.settings().get("model_caps") or {}
        if not caps or path not in CHAT_PATHS or body[:1] != b"{":
            return body
        req = json.loads(body)
        model = self.cache["alias"].get(req.get("model"), req.get("model"))
        c = caps.get(model)
        if not c:
            return body
        if c.get("thinking") and not req.get("thinking_budget_tokens"):
            req["thinking_budget_tokens"] = int(c["thinking"])
        if c.get("max_tokens"):
            for k in ("max_tokens", "max_completion_tokens"):
                if req.get(k) and req[k] > c["max_tokens"]:
                    req[k] = int(c["max_tokens"])
            if not req.get("max_tokens") and not req.get("max_completion_tokens"):
                req["max_tokens"] = int(c["max_tokens"])
        return json.dumps(req).encode()

    def apply_thinking(self, body, client, path):
        """Per-app thinking on a shared model (config `thinking`). Returns (body, cap)."""
        t = self.settings().get("thinking") or {}
        if not t.get("on") or path not in CHAT_PATHS or body[:1] != b"{":
            return body, 0
        req = json.loads(body)
        levels = t.get("levels") or {}
        model = asked = req.get("model")
        rsn = None
        aliases = t.get("aliases") or {}
        if model in aliases:                       # "the same model with thinking on", no extra RAM
            req["model"] = model = t.get("alias_target") or (t.get("models") or [model])[0]
            cap = think_cap(aliases[asked], levels)
        elif self.refresh()["alias"].get(model, model) in (t.get("models") or []):
            level = t.get("default", "off")
            explicit = False
            for entry in t.get("apps") or []:      # first match wins (case-insensitive substring)
                key, lvl = (entry.get("match"), entry.get("level")) if isinstance(entry, dict) else entry
                if str(key).lower() in client.lower():
                    level = lvl
                    break
            cap = think_cap(level, levels)
            emap = t.get("effort_map") or {}
            # OpenAI-style `reasoning_effort` from apps listed in effort_apps -> a real level
            eff = str(req.get("reasoning_effort") or "").lower()
            if eff and _matches(client, t.get("effort_apps")) and eff in emap:
                cap = think_cap(emap[eff], levels)
                explicit = True
            # Agents that send {"reasoning": {"enabled": true, "effort": ...}} (or reasoning_effort) where
            # "none"/"minimal" is just their config default: treat those as "no explicit choice".
            rsn = req.pop("reasoning", None) if _matches(client, t.get("reasoning_object_apps")) else None
            aeff = str(rsn.get("effort") or "") if isinstance(rsn, dict) and rsn.get("enabled") is True else ""
            aeff = (aeff or str(req.get("reasoning_effort") or "")).lower()
            if aeff and aeff not in ("none", "minimal") and _matches(client, t.get("reasoning_object_apps")) \
                    and aeff in emap:
                cap = think_cap(emap[aeff], levels)
                explicit = True
            # Step-aware: a call whose newest message is a tool result thinks at the "continuation" level
            sa = t.get("step_aware") or {}
            if sa.get("on") and not explicit and _matches(client, sa.get("apps")):
                msgs = req.get("messages") or []
                if msgs and isinstance(msgs[-1], dict) and msgs[-1].get("role") == "tool":
                    cap = min(cap, think_cap(sa.get("continuation", "light"), levels))
        else:
            return body, 0
        kw = req.get("chat_template_kwargs") or {}
        chose = "enable_thinking" in kw or "thinking_budget_tokens" in req or "reasoning_budget_tokens" in req
        if chose or cap <= 0:                      # off, or the app chose for itself: respect it
            return (json.dumps(req).encode() if (model != asked or rsn is not None) else body), 0
        req["chat_template_kwargs"] = dict(kw, enable_thinking=True)
        req["thinking_budget_tokens"] = cap
        for k in ("max_tokens", "max_completion_tokens"):   # thinking counts toward the reply limit
            if isinstance(req.get(k), int):
                req[k] += cap
        return json.dumps(req).encode(), cap

    def _sticky_clock_tags(self, msgs, last_user, now_tag):
        """{message index: tag}. A user message keeps the tag it got when it was new, so earlier text
        never changes and the server's prompt cache survives new turns and minute changes."""
        h = hashlib.sha1()
        keys = {}
        for i, m in enumerate(msgs):
            h.update(json.dumps(m, sort_keys=True, default=str).encode())
            if isinstance(m, dict) and m.get("role") == "user":
                keys[i] = h.hexdigest()
        out = {}
        fresh = last_user == len(msgs) - 1
        with self.clock_lock:
            for i, k in keys.items():
                tag = self.clock_tags.pop(k, None)
                if i == last_user and (fresh or tag is None):
                    tag = now_tag
                if tag is not None:
                    self.clock_tags[k] = tag
                    out[i] = tag
            while len(self.clock_tags) > CLOCK_KEEP:
                self.clock_tags.pop(next(iter(self.clock_tags)))
        return out

    def apply_date(self, body, client, path, now=None):
        """`date_note.system_apps`: one line with today's date at the top of the system prompt.
        `date_note.message_apps`: a [clock: ...] tag in front of the newest user message instead
        (keeps the prompt cache of long agent prompts). `date_note.sticky` (default true)."""
        d = self.settings().get("date_note") or {}
        end = _matches(client, d.get("message_apps"))
        top = _matches(client, d.get("system_apps"))
        if not (end or top) or path not in CHAT_PATHS or body[:1] != b"{":
            return body
        req = json.loads(body)
        msgs = req.get("messages")
        if not isinstance(msgs, list):
            return body
        note = date_note_text(now, d.get("template"))
        if end:
            last_user = max((i for i, m in enumerate(msgs) if isinstance(m, dict) and m.get("role") == "user"),
                            default=None)
            if last_user is None:
                return body
            now_tag = "[clock: %s]\n" % note
            tags = self._sticky_clock_tags(msgs, last_user, now_tag) if d.get("sticky", True) \
                else {last_user: now_tag}
            done = False
            for i, tag in tags.items():
                m = msgs[i]
                if isinstance(m.get("content"), str):
                    m["content"] = tag + m["content"]
                    done = True
                elif isinstance(m.get("content"), list):
                    m["content"] = [{"type": "text", "text": tag}] + m["content"]
                    done = True
            return json.dumps(req).encode() if done else body
        first = msgs[0] if msgs and isinstance(msgs[0], dict) else {}
        if first.get("role") == "system" and isinstance(first.get("content"), str):
            first["content"] = note + "\n\n" + first["content"]
        elif first.get("role") == "system" and isinstance(first.get("content"), list):
            first["content"] = [{"type": "text", "text": note}] + first["content"]
        else:
            msgs.insert(0, {"role": "system", "content": note})
        return json.dumps(req).encode()

    def models_with_aliases(self, raw):
        """/v1/models from llama-swap plus the thinking aliases."""
        t = self.settings().get("thinking") or {}
        aliases = t.get("aliases") or {}
        if not t.get("on") or not aliases:
            return raw
        d = json.loads(raw)
        data = d.get("data") or []
        base_id = t.get("alias_target") or (t.get("models") or [None])[0]
        base = next((m for m in data if m.get("id") == base_id), None)
        if base is None:
            return raw
        have = {m.get("id") for m in data}
        for a, lvl in aliases.items():
            if a in have:
                continue
            e = {k: v for k, v in base.items() if k != "meta"}
            e["id"] = a
            e["name"] = "%s - thinking %s" % (base.get("name") or base_id, lvl)
            e["description"] = "Same loaded %s, thinking on (%s, max %d tokens), no extra RAM" % (
                base_id, lvl, think_cap(lvl, t.get("levels") or {}))
            data.append(e)
        d["data"] = data
        return json.dumps(d).encode()

    # -- priority -------------------------------------------------------------------------------
    def prio_role(self, client, model):
        p = self.settings().get("priority") or {}
        if not p.get("on") or model not in (p.get("models") or []):
            return None
        if _matches(client, p.get("first")):
            return "first"
        if _matches(client, p.get("background")):
            return "bg"
        return None

    def prio_enter(self, role, model):
        """A background request waits while a priority one runs or background slots are full."""
        p = self.settings().get("priority") or {}
        with self.prio:
            if role == "bg":
                start = time.time()
                limit = int(p.get("background_max") or 1)
                deadline = start + float(p.get("max_wait_s") or 120)
                while self.first_n.get(model) or self.bg_n.get(model, 0) >= limit:
                    left = deadline - time.time()
                    if left <= 0:
                        self.prio_stats["timeouts"] += 1
                        break
                    self.prio.wait(min(left, 2.0))
                if time.time() - start > 0.05:
                    self.prio_stats["waited"] += 1
                    self.prio_stats["wait_s"] = round(self.prio_stats["wait_s"] + time.time() - start, 1)
                self.bg_n[model] = self.bg_n.get(model, 0) + 1
            else:
                self.first_n[model] = self.first_n.get(model, 0) + 1

    def prio_leave(self, role, model):
        with self.prio:
            d = self.bg_n if role == "bg" else self.first_n
            d[model] = max(0, d.get(model, 1) - 1)
            self.prio.notify_all()

    # -- halt switch ---------------------------------------------------------------------------
    def halt_state(self):
        try:
            with open(self.halt_file) as f:
                return json.load(f)
        except (OSError, ValueError):
            return {"all": None, "clients": {}}

    def halted(self, client):
        h = self.halt_state()
        if h.get("all"):
            return h["all"]
        return (h.get("clients") or {}).get(client)

    def set_halt(self, action, target, reason, who, everything=False):
        """Halt or resume `target` ('all' or a client name). Halting also cuts live answers."""
        h = self.halt_state()
        h.setdefault("clients", {})
        entry = {"since": time.time(), "reason": reason or "", "by": who}
        if action == "halt":
            if target == "all":
                h["all"] = entry
            else:
                h["clients"][target] = entry
        else:
            if target == "all":
                h["all"] = None
                if everything:
                    h["clients"] = {}
            else:
                h["clients"].pop(target, None)
        os.makedirs(self.state_dir, mode=0o700, exist_ok=True)
        tmp = self.halt_file + ".tmp"
        with open(tmp, "w") as f:
            json.dump(h, f, indent=1)
        os.replace(tmp, self.halt_file)
        cut = 0
        if action == "halt":
            with self.active_lock:
                for rec in list(self.active.values()):
                    if target == "all" or rec[0] == target:
                        try:
                            rec[2] = True
                            rec[1].sock.shutdown(socket.SHUT_RDWR)   # llama-server stops when we hang up
                            cut += 1
                        except (OSError, AttributeError):
                            pass
        self.log_event({"event": action, "target": target, "reason": reason, "by": who, "cut": cut})
        text = "Swap Guard: model calls %s for %s%s%s (by %s)" % (
            "HALTED" if action == "halt" else "resumed", "ALL apps" if target == "all" else target,
            (" - " + reason) if reason else "", (" - cut %d answers in progress" % cut) if cut else "", who)
        threading.Thread(target=self.notify_fn, args=(text, {"event": action, "target": target, "cut": cut}),
                         daemon=True).start()
        return h, cut

    def _notify(self, text, data=None):
        """Optional notifications (config `notify`, off unless on: true): a JSON webhook and/or Telegram.
        Secrets come from environment variables or files, never from the config itself."""
        n = self.settings().get("notify") or {}
        if not n.get("on"):
            return

        def post(url, payload, form=False):
            try:
                if form:
                    body, ctype = urllib.parse.urlencode(payload).encode(), "application/x-www-form-urlencoded"
                else:
                    body, ctype = json.dumps(payload).encode(), "application/json"
                rq = urllib.request.Request(url, body, {"Content-Type": ctype})
                urllib.request.urlopen(rq, timeout=20).read()
            except Exception as e:
                print("swap-guard: notify failed: %s" % type(e).__name__, file=sys.stderr, flush=True)

        url = os.environ.get(n.get("webhook_url_env") or "SWAP_GUARD_WEBHOOK_URL") or n.get("webhook_url")
        if url:
            post(url, dict(data or {}, text=text))
        tg = n.get("telegram") or {}
        tok = os.environ.get(tg.get("token_env") or "SWAP_GUARD_TELEGRAM_TOKEN")
        if not tok and tg.get("token_file"):
            try:
                with open(os.path.expanduser(tg["token_file"])) as f:
                    tok = f.read().strip()
            except OSError:
                tok = None
        chat = os.environ.get(tg.get("chat_id_env") or "SWAP_GUARD_TELEGRAM_CHAT_ID") or tg.get("chat_id")
        if tok and chat:
            post("https://api.telegram.org/bot%s/sendMessage" % tok, {"chat_id": chat, "text": text}, form=True)

    # -- text log & usage ----------------------------------------------------------------------
    def text_dir(self):
        d = (self.settings().get("text_log") or {}).get("dir")
        return os.path.expanduser(d) if d else os.path.join(self.state_dir, "llm-text")

    def enqueue_text(self, args):
        """Hand a finished call to the single text-log writer (keeps order; never blocks the reply)."""
        if self._text_worker is None or not self._text_worker.is_alive():
            self._text_worker = threading.Thread(target=self._text_loop, daemon=True, name="text-log")
            self._text_worker.start()
        self._text_q.put(args)

    def _text_loop(self):
        while True:
            args = self._text_q.get()
            try:
                self.record_text(*args)
            except Exception as ex:
                print("swap-guard: text log failed: %s" % ex, file=sys.stderr, flush=True)
            finally:
                self._text_q.task_done()

    def flush_text(self, timeout=10.0):
        """Wait until every queued record is written (tests, clean shutdown). True when drained."""
        end = time.time() + timeout
        while self._text_q.unfinished_tasks and time.time() < end:
            time.sleep(0.02)
        return not self._text_q.unfinished_tasks

    def record_text(self, tid, client, model, req, raw):
        """Newest message in + reply out per chat call, secrets masked, system prompt only when it
        changes. Files are 0600 in a 0700 dir, one per day, deleted after keep_days."""
        cfg = self.settings().get("text_log") or {}
        if not cfg.get("on") or client in (cfg.get("exclude_clients") or []):
            return
        try:
            body = json.loads(req)
        except ValueError:
            return
        msgs = [m for m in (body.get("messages") or []) if isinstance(m, dict)]
        sys_txt = "\n".join(text_of(m.get("content")) for m in msgs if m.get("role") in ("system", "developer"))
        head = sys_txt[:4000] + "\n" + "\n".join(text_of(m.get("content"))[:600] for m in msgs[:2])
        hit = next((p for p in (cfg.get("exclude_persona") or []) if p and p in head), None)
        if hit:
            k = client + " - " + hit[:40]
            self.text_skips[k] = self.text_skips.get(k, 0) + 1     # counted, never written
            return
        last = next((m for m in reversed(msgs) if m.get("role") in ("user", "tool")), None)
        out, reasoning, tools = parse_reply(raw)
        h = hashlib.sha1(sys_txt.encode()).hexdigest()[:12] if sys_txt else None
        rec = {"tid": tid, "t": round(time.time(), 1), "client": client, "model": model, "turns": len(msgs),
               "system_hash": h, "in_role": (last or {}).get("role"),
               "in": mask_secrets(text_of((last or {}).get("content")))[:60000],
               "out": mask_secrets(out)[:200000], "reasoning": mask_secrets(reasoning)[:100000] or None,
               "tool_calls": [{"name": t["name"], "arguments": mask_secrets(t["arguments"])[:20000]}
                              for t in tools] or None,
               "tools_offered": [((t.get("function") or {}).get("name")) for t in (body.get("tools") or [])
                                 if isinstance(t, dict)][:60] or None}
        if h and self.sys_seen.get(client) != h:
            rec["system"] = mask_secrets(sys_txt)[:120000]
            self.sys_seen[client] = h
        d = self.text_dir()
        os.makedirs(d, mode=0o700, exist_ok=True)
        fn = os.path.join(d, time.strftime("%Y-%m-%d") + ".jsonl")
        fd = os.open(fn, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        with os.fdopen(fd, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        keep = float(cfg.get("keep_days", 30))
        for old in os.listdir(d):
            p = os.path.join(d, old)
            try:
                if old.endswith(".jsonl") and time.time() - os.path.getmtime(p) > keep * 86400:
                    os.remove(p)
            except OSError:
                pass

    def record_usage(self, client, model, tail, think=0, tid=None):
        """Read llama-server's `timings` block from the end of a reply already sent (read-only)."""
        i = tail.rfind(b'"timings":')
        if i < 0:
            return
        tm, _ = json.JSONDecoder().raw_decode(tail[i + 10:].decode("utf-8", "replace").lstrip())
        rec = {"t": round(time.time(), 1), "client": client, "model": model,
               "prompt_new": tm.get("prompt_n", 0), "cached": tm.get("cache_n", 0), "out": tm.get("predicted_n", 0),
               "prompt_tps": round(tm.get("prompt_per_second") or 0, 1),
               "gen_tps": round(tm.get("predicted_per_second") or 0, 1),
               "draft": tm.get("draft_n"), "draft_ok": tm.get("draft_n_accepted"), "think": think}
        rec["ctx"] = rec["prompt_new"] + rec["cached"] + rec["out"]
        if tid:
            rec["tid"] = tid
        with self.lock:
            self.usage.append(rec)
            del self.usage[:-USAGE_KEEP]
            cl = self.clients.get(client)
            if cl is not None:
                cl["usage"] = rec

    def status(self):
        c = self.refresh()
        now = time.time()
        with self.lock:
            return {"ok": True, "version": __version__, "settings": self.settings(), "running": c["running"],
                    "last_busy_s": round(now - self.busy["at"], 1) if self.busy["at"] else None,
                    "busy_model": self.busy["model"], "group_busy": self.gbusy, "inflight": dict(self.inflight),
                    "priority": {"first": dict(self.first_n), "background": dict(self.bg_n), **self.prio_stats},
                    "text_log_skips": dict(self.text_skips), "halt": self.halt_state(),
                    "clients": {k: dict(v, ago_s=round(now - v.get("last", now), 1))
                                for k, v in self.clients.items()}}


# ---------------------------------------------------------------------------------------------
# HTTP proxy

def _public_settings(s):
    """Settings for /swapguard/status without anything secret-looking."""
    out = json.loads(json.dumps(s, default=str))
    n = out.get("notify") or {}
    for k in ("webhook_url",):
        if n.get(k):
            n[k] = "***"
    return out


class Proxy(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "SwapGuard/" + __version__

    @property
    def guard(self) -> Guard:
        return self.server.guard

    def log_message(self, *a):
        pass

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(n) if n else b""

    def _reply(self, code, obj, blocked=True):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        if blocked:
            self.send_header("X-Swap-Guard", "blocked")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(b)

    def _client(self):
        s = self.guard.settings()
        return name_client(self.headers, s.get("client_rules"), s.get("client_header", "X-Client"))

    def _target_model(self, body):
        p = self.path.split("?")[0]
        if p.startswith("/upstream/"):
            return p.split("/")[2] or None
        if self.command == "POST" and body[:1] == b"{":
            try:
                return json.loads(body).get("model")
            except (ValueError, AttributeError):
                return None
        return None

    def _admin_ok(self):
        env = self.guard.settings().get("admin_token_env") or "SWAP_GUARD_ADMIN_TOKEN"
        want = os.environ.get(env)
        if not want:
            return True
        got = self.headers.get("X-Swap-Guard-Token") or ""
        return secrets.compare_digest(got.encode(), want.encode())

    def _handle(self):
        g = self.guard
        self._text_req = None
        self._usage_who = None
        body = self._body() if self.command in ("POST", "PUT", "PATCH") else b""
        p = self.path.split("?")[0]
        client = self._client()

        if p == "/swapguard/status":
            st = g.status()
            st["settings"] = _public_settings(st["settings"])
            return self._reply(200, st, blocked=False)
        if p == "/swapguard/usage":
            with g.lock:
                return self._reply(200, {"ok": True, "usage": list(g.usage)}, blocked=False)
        if p == "/swapguard/halt":
            if self.command == "GET":
                return self._reply(200, {"ok": True, **g.halt_state()}, blocked=False)
            if not self._admin_ok():
                return self._reply(403, {"error": "missing or wrong X-Swap-Guard-Token"})
            try:
                d = json.loads(body or b"{}")
                act, tgt = d.get("action"), str(d.get("target") or "all")
                if act not in ("halt", "resume"):
                    return self._reply(400, {"error": "action must be halt or resume"})
                h, cut = g.set_halt(act, tgt, str(d.get("reason") or "")[:200], client,
                                    everything=bool(d.get("everything")))
                return self._reply(200, {"ok": True, "cut": cut, **h}, blocked=False)
            except Exception as e:
                return self._reply(400, {"error": str(e)})

        model = self._target_model(body)
        if model and self.command == "POST":
            hh = g.halted(client)
            if hh:
                g.log_event({"event": "halt_refused", "client": client, "model": model, "path": p})
                return self._reply(423, {"error": {
                    "message": "Swap Guard: model calls are halted%s. Nothing will run until an operator "
                               "resumes it (POST /swapguard/halt)." % ((": " + hh["reason"]) if hh.get("reason") else ""),
                    "type": "swap_guard", "code": "halted"}})

        if p == "/v1/models" and self.command == "GET":
            try:                                    # add the thinking aliases to the model list
                c = http.client.HTTPConnection(g.up_host, g.up_port, timeout=10)
                c.request("GET", self.path)
                r = c.getresponse()
                raw = r.read()
                c.close()
                if r.status == 200:
                    out = g.models_with_aliases(raw)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                    return
            except Exception:
                pass                                # fail open: plain forward below

        think = 0
        if self.command == "POST" and body:
            for step in ("thinking", "caps", "date"):
                try:                                # each step fails open: forward untouched
                    if step == "thinking":
                        body, think = g.apply_thinking(body, client, p)
                    elif step == "caps":
                        body = g.apply_model_caps(body, p)
                    else:
                        body = g.apply_date(body, client, p)
                except Exception:
                    pass
            model = self._target_model(body)        # a thinking alias maps to its real model

        info = None
        if model:
            try:
                override = self.headers.get("X-Swap-Override", "").lower() in ("yes", "1", "true")
                allow, info = g.decide(model, client, override)
            except Exception as e:                  # a guard bug must not take the LLM down
                allow, info = True, {"error": str(e)}
            if not allow:
                g.log_event(dict(info, event="blocked", path=p))
                return self._reply(409, {"error": {"message": g.block_message(info), "type": "swap_guard",
                                                   "code": "model_swap_blocked"}})
            if info.get("kind") in ("swap", "load"):
                g.log_event(dict(info, event=info["kind"], path=p))

        canon = (info or {}).get("model")
        real = bool(canon) and p not in ("/running", "/v1/models") and not any(
            x in p for x in ("/slots", "/health", "/metrics", "/props"))
        if real:
            with g.lock:
                cl = g.clients.setdefault(client, {"n": 0})
                cl.update(last=time.time(), model=canon, n=cl.get("n", 0) + 1)
                g.lastuse[canon] = time.time()
        if canon:
            with g.lock:
                g.inflight[canon] = g.inflight.get(canon, 0) + 1
            g.mark_busy(canon)
            self._usage_who = (client, canon, think)
        role = None
        if real and p in CHAT_PATHS:
            try:
                role = g.prio_role(client, canon)
                if role:
                    g.prio_enter(role, canon)
            except Exception:
                role = None
        self._text_req = body if (real and p in CHAT_PATHS and body) else None
        try:
            self._forward(body, client)
        finally:
            if role:
                g.prio_leave(role, canon)
            if canon:
                with g.lock:
                    g.inflight[canon] = max(0, g.inflight.get(canon, 1) - 1)
                    if not g.inflight[canon]:
                        g.inflight.pop(canon, None)
                    if real:
                        g.lastuse[canon] = time.time()
                g.mark_busy(canon)

    def _forward(self, body, client):
        g = self.guard
        c = http.client.HTTPConnection(g.up_host, g.up_port, timeout=3600)
        hdrs = {k: v for k, v in self.headers.items() if k.lower() not in HOP and k.lower() != "host"}
        hdrs["Host"] = "%s:%d" % (g.up_host, g.up_port)
        if body:
            hdrs["Content-Length"] = str(len(body))
        key = id(self)
        rec = [client, c, False]
        try:
            c.request(self.command, self.path, body=body or None, headers=hdrs)
            with g.active_lock:
                g.active[key] = rec
            r = c.getresponse()
        except Exception as e:
            with g.active_lock:
                g.active.pop(key, None)
            c.close()
            if rec[2]:
                return self._reply(423, {"error": {"message": "Swap Guard: halted", "type": "swap_guard",
                                                   "code": "halted"}})
            return self._reply(502, {"error": {"message": "upstream unreachable behind Swap Guard: %s" % e}})
        self.send_response(r.status, r.reason)
        chunked = r.getheader("Content-Length") is None
        sse = "text/event-stream" in (r.getheader("Content-Type") or "")
        for k, v in r.getheaders():
            if k.lower() not in HOP:
                self.send_header(k, v)
        if chunked:
            self.send_header("Transfer-Encoding", "chunked")
        else:
            self.send_header("Content-Length", r.getheader("Content-Length"))
        self.end_headers()
        tail = b""
        full = [] if self._text_req else None
        got = 0
        try:
            while True:
                try:
                    chunk = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
                except (OSError, http.client.HTTPException):
                    if not rec[2]:
                        raise
                    chunk = b""
                if not chunk:
                    break
                tail = (tail + chunk)[-16384:]
                if full is not None and got < TEXT_CAP:
                    full.append(chunk)
                    got += len(chunk)
                if chunked:
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                else:
                    self.wfile.write(chunk)
                self.wfile.flush()
            if chunked:
                if rec[2] and sse:              # tell streaming clients why the answer stopped
                    msg = b'data: {"error": {"message": "Swap Guard: halted", "code": "halted"}}\n\n'
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(msg), msg))
                self.wfile.write(b"0\r\n\r\n")
            if rec[2]:
                self.close_connection = True
        except (OSError, http.client.HTTPException):
            self.close_connection = True
        finally:
            with g.active_lock:
                g.active.pop(key, None)
            c.close()
            who = self._usage_who
            if who and r.status == 200 and not rec[2]:
                tid = secrets.token_hex(8) if full is not None else None
                try:
                    g.record_usage(who[0], who[1], tail, who[2], tid)
                except Exception:
                    pass
                if tid:
                    args = (tid, who[0], who[1], self._text_req, b"".join(full))

                    g.enqueue_text(args)

    do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_HEAD = _handle


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 256

    def __init__(self, addr, guard):
        self.guard = guard
        super().__init__(addr, Proxy)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Swap Guard: a gatekeeper in front of llama-swap.")
    ap.add_argument("--config", help="config file (.yaml or .json); env SWAP_GUARD_CONFIG")
    ap.add_argument("--listen", help="host:port to listen on (default 127.0.0.1:8080); env SWAP_GUARD_LISTEN")
    ap.add_argument("--upstream", help="llama-swap host:port (default 127.0.0.1:8079); env SWAP_GUARD_UPSTREAM")
    ap.add_argument("--version", action="version", version=__version__)
    a = ap.parse_args(argv)
    path = a.config or default_config_path()
    if not os.path.exists(path):
        print("swap-guard: no config at %s - running with defaults" % path, file=sys.stderr, flush=True)
    guard = Guard(config_path=path, upstream=parse_upstream(a.upstream) if a.upstream else None)
    listen = a.listen or os.environ.get("SWAP_GUARD_LISTEN") or guard.settings().get("listen") or "127.0.0.1:8080"
    host, port = parse_upstream(listen)
    os.makedirs(guard.state_dir, mode=0o700, exist_ok=True)
    guard.restore()
    threading.Thread(target=guard.sampler, daemon=True).start()
    srv = Server((host, port), guard)
    print("Swap Guard %s on %s:%d -> llama-swap %s:%d" % (__version__, host, port, guard.up_host, guard.up_port),
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        guard.persist()


if __name__ == "__main__":
    main()
