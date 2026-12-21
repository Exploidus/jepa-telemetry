# jepa-telemetry

[![CI](https://github.com/Exploidus/jepa-telemetry/actions/workflows/ci.yml/badge.svg)](https://github.com/Exploidus/jepa-telemetry/actions/workflows/ci.yml)
[![Security & SBOM](https://github.com/Exploidus/jepa-telemetry/actions/workflows/security.yml/badge.svg)](https://github.com/Exploidus/jepa-telemetry/actions/workflows/security.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**Research prototype.** Telemetry anomaly detection with a Joint-Embedding Predictive Architecture
(JEPA). Training is in PyTorch, weights are exported as flat float32 (`.jepa`), and inference runs in C11
on top of [`megh.h`](c_runtime/megh.h).

## Status and limitations

What has been done:

- Tested on Linux (WSL2 and Ubuntu CI); the test-suite also runs against an ASan + UBSan build of the C runtime.
- C11 scores match PyTorch to 1e-4 on exported (random-init and trained) models.
- The daemon is multi-threaded with a bounded queue, load shedding (`503` + `Retry-After`), request
  deadlines, optional bearer-token auth, graceful `SIGTERM` draining, `/ready` and Prometheus metrics; its tests
  also run under ThreadSanitizer.
- The `.jepa` loader, JSONL parser, HTTP parser and header scanner are fuzzed with libFuzzer
  (`make fuzz`); the loader rejects any file whose size does not match its header.

What has **not** been done:

- No evaluation on real production telemetry or a public benchmark (e.g. SMD, SMAP/MSL). All
  detection numbers below are on the built-in synthetic generator.
- Load behaviour has only been measured on a 1-vCPU sandbox with the load generator on the same core
  (stress up to 512 concurrent clients, a 135 s soak; see [docs/OPERATIONS.md](docs/OPERATIONS.md)). No
  multi-core scaling numbers, no multi-day soak, no TLS (put it behind a reverse proxy), one shared bearer token.
- No comparison against published anomaly-detection models (e.g. TranAD, Anomaly Transformer).
- Not validated on Windows/macOS beyond compilation guards.

## Build and test

```sh
pip install -e ".[dev]"
make test          # builds the C runtime, runs pytest
make asan          # ASan+UBSan build; run the suite against it:
JEPA_RUNTIME_BIN=$PWD/c_runtime/jepa_runtime_asan python -m pytest -q
make tsan          # ThreadSanitizer build of the multi-threaded daemon (same pytest invocation)
make fuzz          # 30 s libFuzzer run (needs clang with compiler-rt)
make loadtest      # 30 s stress run against a local daemon
```

## Usage

Train on synthetic data and export weights:

```sh
python -m jepa_telemetry.train --epochs 16 --device cuda --seed 0 --export artifacts/telemetry.jepa
```

Collect host metrics, retrain on real data, or stream to the C11 daemon:

```sh
pip install -e ".[collect]"   # psutil; on Linux /proc is used if psutil is absent
python -m jepa_telemetry.collect --ticks 2000 --interval 0.5 --output artifacts/host_telemetry.jsonl
python -m jepa_telemetry.train --data artifacts/host_telemetry.jsonl --epochs 16 --export artifacts/telemetry.jepa

./c_runtime/jepa_runtime --model artifacts/telemetry.jepa --serve 127.0.0.1:8080
python -m jepa_telemetry.collect --ticks 200 --interval 0.1 --daemon-url http://127.0.0.1:8080/score
```

Collector channels: `cpu_util`, `mem_util`, `disk_iops` and `net_rx_mbps` are computed from counter
deltas and divided by `--iops-max` / `--net-max-mbps`. `p99_latency_ms` and `error_rate` are measured only
with `--probe-url` (rolling HTTP probe); otherwise they are constant 0.0 and the collector warns.
Use the same ceilings for training and serving.

Score a JSONL file offline (`{"window": [[...]]}` or `{"values": [...]}`); non-finite or overflowing
values are rejected, not scored:

```sh
./c_runtime/jepa_runtime --model artifacts/telemetry.jepa --score-jsonl telemetry.jsonl
```

Endpoints in `--serve` mode: `GET /health`, `GET /ready`, `GET /metrics` (Prometheus), `POST /score`.
Responses: `400` malformed/non-finite input, `401` bad token, `408` slow client, `413` body too large,
`422` non-finite score, `501` chunked bodies, `503` overloaded or draining (retry with backoff). Flags,
capacity numbers, alerts and the rollout procedure are in [docs/OPERATIONS.md](docs/OPERATIONS.md);
deployment examples (systemd unit, Dockerfile) are in [`deploy/`](deploy/).

Stress-test a running daemon: `python -m jepa_telemetry.loadgen --url http://127.0.0.1:8080 --concurrency 64 --duration 30`.

## Evaluation protocol

All splits are disjoint, and the alert threshold is **not** derived from the test set:

- Synthetic: train on normal windows, calibrate the threshold (95th percentile) on a separate
  normal-only set, report metrics on a third set with 25 % injected anomalies.
- `--data`: chronological train / calibration / test blocks with a purge gap so overlapping windows never
  straddle a boundary. Anomalous windows are excluded from training and calibration. Without `anomaly`
  labels only the false-alarm rate is reported (ROC-AUC/F1 are NaN).

Scoring looks at the last 32 time steps (4 patches) of a window.

## Results (synthetic data only)

16 epochs, seed 0, CPU, `python -m jepa_telemetry.train --epochs 16 --device cpu --seed 0`:

| Detector | ROC-AUC |
|---|---|
| JEPA (this repo) | 0.9996 (PR-AUC 0.9987, F1 0.9656, FPR 0.023 at the calibrated threshold) |
| Per-channel z-score | 1.0000 |
| VAR(1) residual | 1.0000 |

The synthetic anomalies are large level shifts, so simple baselines are already perfect: **this
benchmark is saturated and cannot rank detectors.** It only shows the pipeline works end to end.

## Public benchmark: Server Machine Dataset (SMD, 38 channels)

`python -m jepa_telemetry.bench_smd --epochs 12 --device cuda --seed 0` (window-level evaluation on the trailing 32 steps without point-adjustment; train on first 80% of `train/`, calibrate on last 20%):

| Machine | Pos rate | JEPA-pred ROC / PR | JEPA-maha ROC / PR | z-score ROC / PR | VAR(1) ROC / PR |
|---|---|---|---|---|---|
| `machine-1-1` | 0.103 | 0.9184 / 0.5216 | **0.9622** / **0.7500** | 0.8098 / 0.4084 | 0.9107 / 0.6925 |
| `machine-1-2` | 0.035 | 0.8962 / 0.5035 | 0.8742 / 0.4423 | **0.9203** / **0.6147** | 0.8830 / 0.4868 |
| `machine-2-1` | 0.066 | 0.7534 / 0.3924 | 0.7740 / **0.5448** | 0.7370 / 0.4114 | **0.8587** / 0.4093 |
| `machine-3-1` | 0.015 | 0.6900 / 0.0311 | **0.9391** / **0.7891** | 0.8365 / 0.6329 | 0.8209 / 0.4297 |
| **Mean (4 machines)** | — | 0.8145 / 0.3621 | **0.8874** / **0.6316** | 0.8259 / 0.5168 | 0.8683 / 0.5045 |

Pure prediction error (`JEPA-pred`) struggles on sustained anomalies where both context and horizon are anomalous (`0.8145` / `0.3621` mean). Scoring max Mahalanobis distance in the target-encoder latent space (`JEPA-maha`, fitted on normal training latents) raises mean performance to **0.8874 ROC-AUC / 0.6316 PR-AUC**, beating both `VAR(1)` (`0.8683` / `0.5045`) and `z-score` (`0.8259` / `0.5168`). Train with `--scoring maha` to export `JEPA0002` binaries so the C11 daemon scores with `JEPA-maha`.

## Latency

Single-thread, batch 1, one-window scoring on Windows 10 (6-thread AMD64 + NVIDIA GeForce RTX 3060, `torch 2.6.0+cu124`, 200–500 calls each):

| Runtime | mean | p50 | p99 | throughput |
|---|---|---|---|---|
| C11 `megh` (`-O3 -march=native -ffast-math`) | 1188.3 µs | 1159.4 µs | 1566.9 µs | 841.5 windows/s |
| PyTorch CPU | 1714.7 µs | 1760.7 µs | 2349.1 µs | 583.2 windows/s |
| PyTorch CUDA (batch 1) | 1871.0 µs | 1842.9 µs | 2133.2 µs | 534.5 windows/s |
| PyTorch CUDA (batch 64) | 2361.0 µs | 2173.2 µs | 3597.9 µs | 27,107.7 windows/s |

In WSL2 (`Linux 6.18.40.1-WSL2`, `--workers 2 --queue 64`, 5s per run via `jepa_telemetry.loadgen`):

| Concurrency | 200 OK | 503 Shed | Errors | Throughput | Accepted p99 | RSS |
|---|---|---|---|---|---|---|
| 16 clients | 4363 | 0 | 0 | 869.6 req/s | 25.1 ms | 8.14 MB |
| 64 clients | 4354 | 0 | 0 | 858.6 req/s | 103.3 ms | 8.14 MB |
| 256 clients | 2923 | 7466 | 0 | 571.1 req/s | 265.3 ms | 8.14 MB |

On 1-vCPU hosts without SIMD headroom, PyTorch MKL (1583 µs) can match or beat the scalar C11 loop (1621 µs); its main value is a small dependency-free binary. Reproduce on your hardware with `make bench`.
