# Operating the C11 daemon

`jepa_runtime --serve` is a small multi-threaded HTTP scoring service. This page says what it guarantees,
what it does not, how it behaves under overload (measured), and how to run it.

## No system takes unlimited load: what the daemon guarantees instead

| Property | Mechanism |
|---|---|
| Bounded memory | fixed worker count, one scratch arena per worker, 256 KiB request cap, bounded connection queue. RSS stayed flat at ~8 MB over 75,000 requests |
| Bounded latency of accepted requests | bounded queue (`--queue`, default 32 per worker) plus a stale-request limit (`--queue-timeout-ms`, default 250): connections that waited longer are answered `503` instead of being served late |
| Fast, explicit overload signal | when the queue is full the accept thread replies `503` + `Retry-After: 1` immediately (no work done for the request) |
| Slow-client resistance | per-recv/send timeout (`--io-timeout-ms`, 2000) and a total per-request deadline (`--request-deadline-ms`, 5000); a client that holds a worker is cut off with `408` |
| Hostile input | request body <= 256 KiB, strict header parsing, finite-number checks, fuzzed parsers, ASan/UBSan/TSan-clean test-suite |
| Clean restarts | `SIGTERM`/`SIGINT`: `/ready` flips to `503`, the daemon keeps serving for `--drain-delay-ms`, stops accepting, finishes in-flight requests, exits 0 |

Not guaranteed: throughput beyond the CPUs you give it (see capacity), service during a crash of the host,
TLS, authentication beyond a single shared bearer token, HTTP keep-alive (each request is a new TCP
connection, answered with `Connection: close`), hot model reload (roll out by restarting behind a load balancer).

## Capacity: measure it, then add workers

One request costs about 1.8 ms of CPU for a 128x6 window (the model is a scalar C implementation).
Rule of thumb: capacity = `workers x ~550 req/s` on a current x86 core. `--workers` defaults to the number of
online CPUs (note: in containers that is the host's CPU count, not your cgroup limit: set it explicitly).
Run the accept thread and workers on at least 2 cores; on a single core shedding competes with serving.

Measured in the review sandbox (1 vCPU Intel Xeon, **load generator on the same core** at low priority,
`--workers 1`, default queue; run it yourself with `python -m jepa_telemetry.loadgen`):

| clients | accepted req/s | 503 | accepted p50 / p99 / max | errors | RSS |
|---|---|---|---|---|---|
| 4 | 560 | 0 | 7 / 11 / 45 ms | 0 | 8.1 MB |
| 16 | 554 | 0 | 29 / 33 / 37 ms | 0 | 8.2 MB |
| 64 | 366 | 119,652 | 93 / 107 / 152 ms | 0 | 8.2 MB |
| 512 | 217 | 200,433 | 151 / 344 / 533 ms | 0 | 8.2 MB |

Reading it: up to capacity latency is flat; past it the excess is shed and the latency of what is accepted
stays bounded (p99 < 350 ms even with 512 clients hammering one core) with no errors or 5xx other than the
intentional 503s. Goodput drops under heavy overload here because the same core also runs the load
generator and the accept thread that answers the rejected connections: rejecting is cheap but not free, so
overload protection belongs in front too (load balancer rate limits / connection caps), not only in this process.

Soak: 135 s at 16 clients, 74,776 requests, 0 errors, RSS 8.14 -> 8.27 MB, 4 open file descriptors at the end,
exit code 0 on SIGTERM. Run a multi-day soak on your hardware before relying on it.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--workers N` | online CPUs | request-handling threads |
| `--queue N` | 32 x workers | accepted connections allowed to wait; beyond this: immediate 503 |
| `--queue-timeout-ms N` | 250 | waited longer than this -> 503 instead of late service |
| `--request-deadline-ms N` | 5000 | total time a client may take to deliver one request (else 408) |
| `--io-timeout-ms N` | 2000 | per socket read/write timeout |
| `--drain-delay-ms N` | 0 | after SIGTERM keep serving this long while `/ready` returns 503 (set to your LB's probe interval x 2) |
| `--token-file F` / `JEPA_TOKEN` | off | require `Authorization: Bearer <token>` on `/score` and `/metrics` (min 16 chars) |

Use a token whenever the daemon is reachable by anything other than local trusted processes, and put TLS in front
(nginx, Envoy, a cloud LB). Without a token the daemon prints a warning if bound to a non-loopback address.

## Endpoints

`GET /health` liveness (always 200 while the process runs) | `GET /ready` readiness (503 while draining or when
the queue is >90% full) | `GET /metrics` Prometheus text | `POST /score` JSON `{"window": [[..]]}` or `{"values": [..]}`.
Responses: 200 scored, 400 malformed or non-finite input, 401 bad token, 408 slow client, 413 body too large,
422 non-finite score, 501 chunked bodies, **503 overloaded or draining**. Clients must treat 503 as "retry with
backoff and jitter", and honour `Retry-After`.

## Metrics worth alerting on

`jepa_shed_total{reason}`, `jepa_queue_depth`/`jepa_queue_capacity`, `jepa_in_flight`,
`jepa_score_latency_seconds` (histogram), `jepa_request_timeouts_total`, `jepa_rejected_total`,
`jepa_auth_failures_total`, `process_resident_memory_bytes`, `jepa_score_ratio` (histogram of score /
threshold: a drift signal), `jepa_anomalies_total` / `jepa_windows_total`.

```yaml
- alert: JepaShedding            # capacity exhausted: add workers/replicas
  expr: sum(rate(jepa_shed_total[5m])) > 0
  for: 10m
- alert: JepaQueueNearlyFull
  expr: jepa_queue_depth / jepa_queue_capacity > 0.8
  for: 5m
- alert: JepaSlow                # scoring itself got slow (noisy neighbour, throttling)
  expr: histogram_quantile(0.99, sum(rate(jepa_score_latency_seconds_bucket[5m])) by (le)) > 0.01
  for: 10m
- alert: JepaAnomalyRateDrift    # the threshold was calibrated for ~5% alerts on normal data
  expr: rate(jepa_anomalies_total[30m]) / rate(jepa_windows_total[30m]) > 0.20
  for: 30m
- alert: JepaMemoryGrowth
  expr: deriv(process_resident_memory_bytes[1h]) > 1e3
  for: 6h
- alert: JepaDown
  expr: up{job="jepa"} == 0
  for: 2m
```

## Rolling out and rolling back a model

1. Train, calibrate and export (`python -m jepa_telemetry.train ...`); keep `artifacts/telemetry.jepa` with its
   training command, seed and git commit. The file is self-validating: a truncated or tampered-size file is
   rejected at start-up.
2. Start the new daemon next to the old one, check `/health` and a few scored windows, then shift traffic.
3. Roll back by pointing traffic at the old instance. The daemon never reloads a model in place.

Retrain when `JepaAnomalyRateDrift` fires for a sustained period *and* an operator confirms the input
distribution (not an incident) changed; recalibrate the threshold on fresh normal data with the same protocol.

## Capacity test procedure

```sh
./c_runtime/jepa_runtime --model artifacts/telemetry.jepa --serve 0.0.0.0:8080 --workers 4 --token-file token &
# from another machine, step the offered load and watch /metrics:
python -m jepa_telemetry.loadgen --url http://HOST:8080 --token "$(cat token)" --concurrency 32  --duration 60
python -m jepa_telemetry.loadgen --url http://HOST:8080 --token "$(cat token)" --concurrency 512 --duration 60 --max-p99-ms 400
```
`loadgen` exits non-zero on connection errors, unexpected status codes, an unhealthy server afterwards, or an
accepted-request p99 above `--max-p99-ms`; 503s are reported, not failed.

## Known limits

Single process, single host; no TLS; no keep-alive; one shared bearer token; no hot reload; Windows builds fall
back to a single-threaded loop (no worker pool, queue, signals or readiness semantics) and are not tested in CI;
scoring is scalar float32 C (about 1.8 ms per window per core).
