# Security policy

## Reporting a vulnerability

Swap Guard sits in front of model servers and can see prompts, replies and API keys in transit. Please report anything that could let a client bypass a block or halt, read another client's data, leak secrets into logs, or reach the upstream server directly.

- **Please do not open a public issue for security problems.**
- Use GitHub's private reporting instead: **Security → Report a vulnerability** on this repository.
- Include what you did, what you expected, what happened, and the version or commit.

I will acknowledge a report within 7 days and aim to publish a fix or mitigation within 30 days, crediting you if you wish.

## Supported versions

Only the latest release on `main` is supported.

## Scope and limits

This is a small, single-maintainer project for self-hosted labs. It reduces risk; it does not replace OS-level isolation, least-privilege accounts, or network controls. Known limits are listed in the README.
