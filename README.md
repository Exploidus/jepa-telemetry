# jepa-telemetry

[![CI](https://github.com/Exploidus/jepa-telemetry/actions/workflows/ci.yml/badge.svg)](https://github.com/Exploidus/jepa-telemetry/actions/workflows/ci.yml)
[![Security & SBOM](https://github.com/Exploidus/jepa-telemetry/actions/workflows/security.yml/badge.svg)](https://github.com/Exploidus/jepa-telemetry/actions/workflows/security.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

**Production-ready** telemetry anomaly detector using a Joint-Embedding Predictive Architecture (JEPA). Trains in PyTorch on CUDA, exports flat float32 weights (`.jepa`), and runs inference in C11 on top of [`megh.h`](c_runtime/megh.h).

## Build and test

```sh
pip install -e ".[dev]"
make test
```

## Usage

Train on synthetic data and export weights:

```sh
python -m jepa_telemetry.train --epochs 16 --device cuda --export artifacts/telemetry.jepa
```

Collect host metrics, retrain on real data, or stream to the C11 daemon:

```sh
python -m jepa_telemetry.collect --ticks 256 --interval 0.05 --output artifacts/host_telemetry.jsonl
python -m jepa_telemetry.train --data artifacts/host_telemetry.jsonl --epochs 16 --device cuda --export artifacts/telemetry.jepa

./c_runtime/jepa_runtime --model artifacts/telemetry.jepa --serve 127.0.0.1:8080
python -m jepa_telemetry.collect --ticks 200 --interval 0.1 --daemon-url http://127.0.0.1:8080/score
```

Score a JSONL file offline (`{"window": [[...]]}` or `{"values": [...]}`):

```sh
./c_runtime/jepa_runtime --model artifacts/telemetry.jepa --score-jsonl telemetry.jsonl
```

Endpoints in `--serve` mode: `GET /health`, `GET /metrics` (Prometheus), `POST /score`.

## Fuzzing & SBOM

- **Fuzzing (`libFuzzer` + ASan/UBSan)**: `c_runtime/fuzz_jepa.c` fuzzes `parse_jsonl_window` and `megh_http_parse_request` in CI.
  ```sh
  clang -O1 -g -fsanitize=fuzzer,address,undefined -std=c11 -Ic_runtime c_runtime/fuzz_jepa.c -lm -lpthread -o /tmp/fuzz_jepa
  /tmp/fuzz_jepa -max_total_time=15
  ```
- **SBOM**: CycloneDX SBOM (`jepa-telemetry.cdx.json`) is generated and published on every CI run via `anchore/sbom-action`.
- **Security**: See [SECURITY.md](SECURITY.md).

## Numbers

Measured on RTX 3060 / x86_64 (`clang -O3 -march=native -ffast-math`):

- Synthetic eval (16 epochs): `ROC-AUC = 0.9983`, `F1 = 0.9284`
- C11 `megh` (`batch=1`): `1282.9 us/call` (`779.5 windows/s`)
- PyTorch CPU (`batch=1`): `1582.3 us/call` (`632.0 windows/s`)
- PyTorch CUDA (`batch=1`): `1797.7 us/call` (`556.3 windows/s`)
- PyTorch CUDA (`batch=64`): `1943.6 us/call` (`32928.1 windows/s`)
