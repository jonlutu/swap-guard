# Why every model call in my lab is logged — and what I deliberately don't log

*Design notes on the text log and stop switch in Swap Guard.*

## The problem

Many apps and agents in my lab talk to the same local models: a personal assistant, coding agents, a news-digest
bot, an image studio, scheduled jobs. I could see **that** they made calls (counts, tokens, speed) but not **what**
went in or came out. When an agent does something odd at night, "it made 53 calls" isn't an explanation.

## What I log

Swap Guard is the one gateway every local model call passes through, so it records — **after** the reply has been
sent, in a background thread, never slowing or changing traffic:

- the **newest message in** (not the whole history every time — one assistant's prompts are ~20,000 tokens, mostly
  the same instructions repeated),
- the **full reply out**, including reasoning and any tool calls the model asked for,
- the app's **system prompt only when it changes**, stored once instead of on every call.

Files are owner-only (0600) and kept **30 days**. Each record has an id that links it to the usage numbers, so a
trace viewer shows text and numbers together, and a plain chat-style reader shows conversations.

## What I deliberately don't log

- **A personal journaling persona is never recorded as text** — only that a call happened. Matching is by the
  persona's own identity line, so it can't be dodged by renaming the app.
- **Known secret shapes are masked before writing** (API keys, tokens, bearer headers, private keys, password
  fields). Masking is pattern-based, so it is a seatbelt, not a guarantee.
- Recording is a **privacy decision**, written down as such: changing what is recorded or excluded requires the
  owner's explicit choice.

## The other half: a stop switch

Logs tell you what happened. The stop switch changes what happens next: halt one app or all of them, cut answers
that are being written right now, refuse new requests with HTTP 423, and send a notification on every halt and
resume. A halted agent can't think, so it can't act.

## Limits I keep in view

- Anything that bypasses the gateway (calling the model server directly, cloud APIs) is neither logged nor stoppable.
- Anyone who can read files as the service user can read the log.
- The log is backed up with the rest of the lab — a conscious choice: full history if the box dies, at the cost of
  conversation text existing in more than one place.
