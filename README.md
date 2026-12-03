# swap-guard

[![tests](https://github.com/jonlutu/swap-guard/actions/workflows/tests.yml/badge.svg)](https://github.com/jonlutu/swap-guard/actions/workflows/tests.yml)

Swap Guard is a small OpenAI-compatible gateway that sits in front of [llama-swap](https://github.com/mostlygeek/llama-swap) and stops one app from unloading a model that another app is using right now.

![A busy model protected from eviction (409), then one app halted (423) while others keep working (real run against a fake llama-swap)](docs/demo.png)

*A busy model protected from eviction (409), then one app halted (423) while others keep working (real run against a fake llama-swap)*

## Why it exists

On a single AI box (one GPU, or one pool of unified memory) only one or two large models fit at a time. llama-swap loads whichever model a request names, and unloads whatever is in the way. That is fine with one user. With several apps and agents sharing the box (a chat UI, a coding agent, a few background agents, scripts), any of them can ask for a different model and evict the one the others are halfway through using. The agents then fail in confusing ways: timeouts, half-finished tool loops, lost context.

Swap Guard makes that decision explicit. If loading a model would evict a model that is busy, or was used in the last few minutes, the request is refused with HTTP 409 and a plain message saying who is using what and when to try again. When the box is quiet the swap goes ahead. Everything else is forwarded untouched, streaming included.

Over time it also picked up the other jobs a shared box needs: deciding which app goes first, how hard each app may think, telling models the date, unloading idle models, keeping usage numbers, keeping a private text log, and an emergency stop.

## Features

- **Swap protection**: blocks evictions of a busy or recently used model (`quiet_minutes`), with HTTP 409 and a readable message. Modes `smart`, `pin` (never evict) and `off`. One-off override with header `X-Swap-Override: yes`.
- **Group-aware**: reads llama-swap's `groups`. Persistent groups never evict anything; a non-exclusive swapping group only evicts its own members, so only those are protected against it. Per-group quiet time (`0` = block only while answering).
- **Fail-safe**: if the guard cannot see what llama-swap has loaded, it only allows models that are already running. After a restart, the last busy model keeps "owning" the slot until its quiet time has passed (state is persisted).
- **Client naming**: `X-Client` header, or configurable `client_rules` that match any header (prefix, equals, contains, regex). A rule like `Bearer agent-<name>` gives every agent its own name with no code change.
- **Priority**: on a shared model, "first" clients go first; "background" clients wait while a first client is answering and are limited to N concurrent requests.
- **Thinking caps per app**: turns reasoning on with a hard token budget for chosen apps (`enable_thinking` + `thinking_budget_tokens`), maps `reasoning_effort` to levels, and offers virtual model names like `my-model-think` that reuse the loaded model with no extra memory. Optional step-aware mode lowers the cap for calls that follow a tool result.
- **Per-model ceilings** (`model_caps`): caps thinking and reply tokens.
- **Date / clock note**: tells chosen apps' models today's date, either at the top of the system prompt or as a tag on the newest user message (keeps the prompt cache of long agent prompts; tags are sticky so old messages never change).
- **Idle unload**: unloads chosen models after N minutes without real requests (status polls of `/slots` don't count, unlike llama-swap's own `ttl`).
- **Usage stats** from llama-server's `timings`: context used, prompt/generation speed, cache reuse, draft acceptance, per app.
- **Text log** (off by default): newest message in + reply out per chat call, secrets masked, system prompt only when it changes, 0600 files, retention in days, per-client and per-persona exclusions.
- **Halt switch**: stop all apps, or one app, instantly. New generation requests get HTTP 423, answers in progress are cut, every change is logged, optional webhook/Telegram notification.
- **One file, no dependencies**: Python 3.10+ stdlib. PyYAML is optional (only for YAML config files; JSON works without it).

## Architecture

```
  chat UI ─────┐
  coding agent ┤   OpenAI-compatible HTTP          ┌───────────────────────────┐
  agents ──────┼──────────────────────────────────▶│ Swap Guard 127.0.0.1:8080 │
  scripts ─────┘                                   │                           │
                                                   │ 1. name the client        │
                                                   │ 2. halted? ──▶ 423        │
                                                   │ 3. rewrite: thinking,     │
                                                   │    caps, date note        │
                                                   │ 4. decide: use / load /   │
                                                   │    swap ── busy? ──▶ 409  │
                                                   │ 5. priority queue         │
                                                   │ 6. stream through         │
                                                   │ 7. usage + text log       │
                                                   └────────────┬──────────────┘
          /v1/models, /running, /upstream/<m>/slots             │
          (polled every 5 s and per decision)                   ▼
                                                   ┌───────────────────────────┐
                                                   │ llama-swap 127.0.0.1:8079 │
                                                   └────────────┬──────────────┘
                                                        llama-server processes

  state dir (0700): state.json (busy clocks, clients) · events.jsonl (load/swap/block/halt)
                    halt.json · llm-text/YYYY-MM-DD.jsonl (0600, if text_log.on)
```

The decision for a request naming model M:

| Situation | Result |
|---|---|
| M already running (or an alias of a running model) | `use` - forwarded |
| M is in a persistent/sidecar group | `load` - forwarded |
| nothing would be evicted | `load` - forwarded |
| eviction, mode `off` or `X-Swap-Override: yes` | `swap` - forwarded, logged |
| eviction, mode `pin` | 409 |
| eviction, resident model answering now or used < quiet time ago | 409 |
| eviction, box quiet | `swap` - forwarded, logged |
| guard can't read llama-swap state | 409 unless M is running |

## Quick start

```sh
git clone https://github.com/jonlutu/swap-guard && cd swap-guard
pip install pyyaml          # optional, for YAML config

# 1. move llama-swap off the port your apps use
llama-swap --config ~/.config/llama-swap/config.yaml --listen 127.0.0.1:8079

# 2. configure and start the guard on that port
mkdir -p ~/.config/swap-guard
cp config.example.yaml ~/.config/swap-guard/config.yaml
python3 swap_guard.py --listen 127.0.0.1:8080 --upstream 127.0.0.1:8079

# 3. check it
curl -s 127.0.0.1:8080/swapguard/status | python3 -m json.tool
curl -s 127.0.0.1:8080/v1/chat/completions -H 'X-Client: me' \
  -d '{"model":"some-model","messages":[{"role":"user","content":"hi"}]}'
```

To run it as a service, see [`deploy/swap-guard.service`](deploy/swap-guard.service) (systemd `--user`).

Run the tests: `python3 -m unittest discover -v tests` (no network beyond localhost; a fake llama-swap is started per test).

## Configuration

Config is YAML or JSON, read from `--config`, `$SWAP_GUARD_CONFIG`, or `$XDG_CONFIG_HOME/swap-guard/config.yaml` (then `.yml`, `.json`). It is re-read when the file changes; a broken edit is reported and the last good config stays in use. [`config.example.yaml`](config.example.yaml) documents every key.

| Key | Default | Meaning |
|---|---|---|
| `listen` | `127.0.0.1:8080` | Listen address (also `--listen`, `$SWAP_GUARD_LISTEN`). Restart needed. |
| `upstream` | `127.0.0.1:8079` | llama-swap address (also `--upstream`, `$SWAP_GUARD_UPSTREAM`). Restart needed. |
| `state_dir` | `$SWAP_GUARD_STATE_DIR` or `$XDG_STATE_HOME/swap-guard` | Busy clocks, events, halt state, text log. |
| `mode` | `smart` | `smart`, `pin` or `off`. |
| `quiet_minutes` | `10` | How long a resident model stays protected after its last use. |
| `llama_swap_config` / `groups` | none | Where swap groups come from. Without either, every model counts as one swapping group (safest). |
| `group_quiet_minutes` | `{}` | Per-group override of `quiet_minutes`. |
| `client_header` | `X-Client` | Header that names a client explicitly. |
| `client_rules` | `[]` | `{header, equals\|prefix\|contains\|regex, name}`; `name` may use `{value}`, `{suffix}`, regex groups. First match wins. |
| `block_hint` | `""` | Extra sentence on 409 messages. |
| `priority` | off | `on, models, first, background, background_max, max_wait_s`. |
| `thinking` | off | `on, models, levels, default, apps, alias_target, aliases, effort_apps, reasoning_object_apps, effort_map, step_aware`. |
| `model_caps` | `{}` | `{model: {thinking, max_tokens}}`. |
| `idle_unload` | `{}` | `{model: minutes}`. |
| `date_note` | off | `system_apps, message_apps, sticky (true), template`. |
| `text_log` | off | `on, keep_days (30), dir, exclude_clients, exclude_persona`. |
| `notify` | off | `on, webhook_url_env, webhook_url, telegram.{token_env, token_file, chat_id_env, chat_id}`. |
| `admin_token_env` | `SWAP_GUARD_ADMIN_TOKEN` | If that variable is set, `POST /swapguard/halt` needs `X-Swap-Guard-Token`. |

App matching in `priority`, `thinking`, `date_note` is a case-insensitive substring of the client name; `text_log.exclude_clients` is an exact name.

## HTTP endpoints

Everything not listed here is forwarded to llama-swap.

| Endpoint | Description |
|---|---|
| `GET /swapguard/status` | Settings, running models, last busy model and time, in-flight counts, priority counters, per-client last use and usage, halt state, text-log skip counts. |
| `GET /swapguard/usage` | Last 400 calls: client, model, prompt/cached/output tokens, speeds, draft stats, thinking cap. |
| `GET /swapguard/halt` | Current halt state. |
| `POST /swapguard/halt` | `{"action": "halt"\|"resume", "target": "all"\|"<client name>", "reason": "...", "everything": false}`. Halt cuts answers in progress for that target; `resume` of `all` with `"everything": true` also clears per-client halts. |
| `GET /v1/models` | llama-swap's list plus any thinking aliases. |

Responses from the guard itself carry `X-Swap-Guard: blocked` when they refuse something. Error bodies follow the OpenAI shape: `{"error": {"message", "type": "swap_guard", "code": "model_swap_blocked" | "halted"}}`.

```sh
curl -s -X POST 127.0.0.1:8080/swapguard/halt -d '{"action":"halt","target":"all","reason":"agent misbehaving"}'
curl -s -X POST 127.0.0.1:8080/swapguard/halt -d '{"action":"resume","target":"all"}'
```

## Security notes

- **Bind to 127.0.0.1.** The guard has no authentication for model calls; it is a local traffic cop, not an API gateway. If you expose it beyond localhost, put an authenticating proxy in front of it.
- **The halt switch only covers traffic that goes through the guard.** A client that can reach llama-swap (or llama-server) directly bypasses both the halt and the swap check. Keep llama-swap on 127.0.0.1 and point every client at the guard. Set `SWAP_GUARD_ADMIN_TOKEN` if untrusted local processes could otherwise resume a halt.
- **Client names are self-declared.** Any client can send `X-Client: whatever`. Naming is for fairness and visibility between your own apps, not access control.
- **The text log stores prompts and replies.** It is off by default. When on, files are 0600 in a 0700 directory and deleted after `keep_days`. Masking catches common secret shapes (OpenAI/GitHub/Hugging Face/Slack/AWS keys, Telegram bot tokens, bearer tokens, PEM private keys, `password=`-style assignments), but it is best effort: secrets in other formats, personal data and anything paraphrased by the model are written as-is. Use `exclude_clients` / `exclude_persona` for conversations that should never be stored.
- **Secrets stay out of the config.** Notification tokens come from environment variables or a token file; `/swapguard/status` shows the config, so don't put secrets in it.
- The events log records client names, model names and decisions, not message text.

## Limitations

- Single host, single llama-swap. State is in memory plus a small JSON file; running several guard instances against one llama-swap is not supported.
- Busy detection uses llama-server's `/slots` (`is_processing`) through llama-swap's `/upstream/<model>/slots`, plus requests the guard is proxying. Backends that don't expose slots are only seen as busy through the guard's own traffic.
- The thinking controls target llama-server's `chat_template_kwargs.enable_thinking` and `thinking_budget_tokens`; other servers may ignore them.
- Group handling mirrors llama-swap's `groups` semantics (`swap`, `exclusive`, `persistent`). Other routing features of llama-swap are not modelled; unknown models are treated as evictions (fail-safe).
- The date note uses the guard's local time zone.
- Python's `ThreadingHTTPServer` is fine for a handful of local apps, not for high request rates.

## Stories

- [Why every model call in my lab is logged — and what I deliberately don't log](docs/stories/logging-every-prompt.md)

## How this was built

Designed, reviewed and operated by Jonathan Lutu. Much of the implementation was written with AI coding agents working under rules I set: they propose, I review and approve, every change runs through CI on a clean machine, and repository access is least-privilege (per-repo deploy keys). Commits made with an agent carry a `Co-Authored-By` line.

## License

MIT - see [LICENSE](LICENSE).
