"""Latency and throughput benchmark for TelemetryJEPA (PyTorch CPU / CUDA)."""

from __future__ import annotations

import argparse
import time

import torch

from jepa_telemetry.model import JEPAConfig, TelemetryJEPA


def benchmark_pytorch(device_str: str, batch_size: int = 1, iters: int = 200) -> None:
    device = torch.device(device_str)
    cfg = JEPAConfig()
    model = TelemetryJEPA(cfg).to(device).eval()
    x = torch.randn(batch_size, cfg.seq_len, cfg.num_channels, device=device)

    with torch.no_grad():
        for _ in range(20):
            _ = model.score_anomaly(x)
        if device.type == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(iters):
            _ = model.score_anomaly(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

    us_per_call = (elapsed / iters) * 1e6
    windows_per_sec = (iters * batch_size) / elapsed
    print(
        f"PyTorch ({device_str}, batch={batch_size}): "
        f"{us_per_call:.1f} us/call | {windows_per_sec:.1f} windows/s"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()

    benchmark_pytorch("cpu", batch_size=1, iters=args.iters)
    if torch.cuda.is_available():
        benchmark_pytorch("cuda", batch_size=1, iters=args.iters)
        benchmark_pytorch("cuda", batch_size=64, iters=args.iters)


if __name__ == "__main__":
    main()
