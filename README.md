# jepa-telemetry

Telemetry anomaly detector using a Joint-Embedding Predictive Architecture (JEPA). Trains in PyTorch on CUDA, exports flat float32 weights (`.jepa`), and runs inference in C11 on top of [`megh.h`](c_runtime/megh.h).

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

./c_runtime/jepa_runtime.exe --model artifacts/telemetry.jepa --serve 127.0.0.1:8080
python -m jepa_telemetry.collect --ticks 200 --interval 0.1 --daemon-url http://127.0.0.1:8080/score
```

Score a JSONL file offline (`{"window": [[...]]}` or `{"values": [...]}`):

```sh
./c_runtime/jepa_runtime.exe --model artifacts/telemetry.jepa --score-jsonl telemetry.jsonl
```

Endpoints in `--serve` mode: `GET /health`, `GET /metrics` (Prometheus), `POST /score`.

## Numbers

Measured on RTX 3060 / x86_64 (`clang -O3 -march=native -ffast-math`):

- Synthetic eval (16 epochs): `ROC-AUC = 0.9983`, `F1 = 0.9284`
- C11 `megh` (`batch=1`): `1282.9 us/call` (`779.5 windows/s`)
- PyTorch CPU (`batch=1`): `1582.3 us/call` (`632.0 windows/s`)
- PyTorch CUDA (`batch=1`): `1797.7 us/call` (`556.3 windows/s`)
- PyTorch CUDA (`batch=64`): `1943.6 us/call` (`32928.1 windows/s`)
