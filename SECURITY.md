# Security Policy

## Status

`jepa-telemetry` is a **research prototype**. The HTTP daemon has no authentication or TLS; bind it to
loopback (the default in the examples) or put it behind a reverse proxy. It is single-threaded, so
requests are served one at a time; slow clients are cut off by `--io-timeout-ms` (default 2000 ms) and a
5 s per-request deadline.

## Scope

Reports are welcome for memory-safety, parsing and denial-of-service issues in the C11 runtime: the
`.jepa` model loader, the JSONL window parser, the HTTP request handling in `--serve` mode, and the
Python exporter that writes `.jepa` files.

The C runtime is exercised by libFuzzer (`make fuzz`: JSONL parser, HTTP parser, header scanner, `.jepa`
loader, and scoring with adversarial weights) and by the test-suite under ASan/UBSan (`make asan`).
Passing these is not a proof of safety.

## Reporting a Vulnerability

Please report privately via GitHub Security Advisories ("Report a vulnerability" on the Security tab) or
email `rahadbhuiya2021@gmail.com`. Do not open a public issue with exploit details before a fix is released.
