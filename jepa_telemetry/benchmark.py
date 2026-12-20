"""Latency and throughput benchmark for TelemetryJEPA (PyTorch CPU / CUDA).

Reports mean and p50/p99 per-call latency. Pair with ``make bench`` for the C runtime so both are
measured on the same machine; always record the hardware line this script prints.
"""

from __future__ import annotations

import argparse
import platform
import time

import numpy as np
import torch

from jepa_telemetry.model import JEPAConfig, TelemetryJEPA


def system_info() -> str:
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU"
    return (
        f"torch {torch.__version__} | {platform.system()} {platform.release()} | "
        f"{platform.machine()} | cpu threads={torch.get_num_threads()} | {gpu}"
    )


def benchmark_pytorch(device_str: str, batch_size: int = 1, iters: int = 200) -> None:
    device = torch.device(device_str)
    cfg = JEPAConfig()
    model = TelemetryJEPA(cfg).to(device).eval()
    x = torch.randn(batch_size, cfg.seq_len, cfg.num_channels, device=device)

    def sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize()

    lat_us = []
    with torch.no_grad():
        for _ in range(20):
            model.score_anomaly(x)
        sync()
        t_all = time.perf_counter()
        for _ in range(iters):
            t0 = time.perf_counter()
            model.score_anomaly(x)
            sync()
            lat_us.append((time.perf_counter() - t0) * 1e6)
        elapsed = time.perf_counter() - t_all

    p50, p99 = np.percentile(lat_us, [50, 99])
    print(
        f"PyTorch ({device_str}, batch={batch_size}): mean={elapsed / iters * 1e6:.1f} us "
        f"p50={p50:.1f} us p99={p99:.1f} us | {iters * batch_size / elapsed:.1f} windows/s"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    print(system_info())
    benchmark_pytorch("cpu", batch_size=1, iters=args.iters)
    if torch.cuda.is_available():
        benchmark_pytorch("cuda", batch_size=1, iters=args.iters)
        benchmark_pytorch("cuda", batch_size=64, iters=args.iters)


if __name__ == "__main__":
    main()
