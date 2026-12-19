"""Unit and C11 parity tests for jepa-telemetry."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import torch

from jepa_telemetry.data import TelemetryDataset, sample_jepa_masks
from jepa_telemetry.export import export_jepa_binary
from jepa_telemetry.model import JEPAConfig, TelemetryJEPA, jepa_loss


def test_forward_and_stop_gradient():
    cfg = JEPAConfig()
    model = TelemetryJEPA(cfg)
    x = torch.randn(8, cfg.seq_len, cfg.num_channels)
    ctx_idx, tgt_idx = sample_jepa_masks(8, cfg.num_patches, num_targets=4)
    pred, tgt, ctx_lat = model(x, ctx_idx, tgt_idx)

    assert pred.shape == (8, 4, cfg.d_model)
    assert tgt.shape == (8, 4, cfg.d_model)
    assert not tgt.requires_grad

    loss, metrics = jepa_loss(pred, tgt, ctx_lat)
    loss.backward()
    assert np.isfinite(metrics["total"])
    assert any(p.grad is not None for p in model.context_encoder.parameters())
    assert all(p.grad is None for p in model.target_encoder.parameters())


def _runtime_bin() -> Path:
    root = Path(__file__).resolve().parents[1] / "c_runtime"
    exe = root / "jepa_runtime.exe"
    return exe if exe.exists() else (root / "jepa_runtime")


def test_c11_megh_runtime_matches_pytorch(tmp_path: Path):
    exe = _runtime_bin()
    if not exe.exists():
        return

    torch.manual_seed(7)
    cfg = JEPAConfig()
    model = TelemetryJEPA(cfg).eval()
    ds = TelemetryDataset(num_samples=1, seq_len=cfg.seq_len, anomaly_ratio=1.0, seed=9)
    x, _ = ds[0]
    x_batch = x.unsqueeze(0)

    with torch.no_grad():
        py_score = float(model.score_anomaly(x_batch, horizon_patches=4).item())

    model_bin = tmp_path / "test.jepa"
    input_bin = tmp_path / "win.bin"
    export_jepa_binary(model, model_bin, threshold=0.1)
    input_bin.write_bytes(np.ascontiguousarray(x.numpy(), dtype=np.float32).tobytes())

    out = subprocess.check_output(
        [str(exe), "--model", str(model_bin), "--verify", str(input_bin)],
        text=True,
    )
    assert out.startswith("score=")
    c_score = float(out.strip().split("=")[1])
    assert abs(c_score - py_score) < 1e-4


def test_c11_jsonl_scoring(tmp_path: Path):
    import json

    exe = _runtime_bin()
    if not exe.exists():
        return

    torch.manual_seed(11)
    cfg = JEPAConfig()
    model = TelemetryJEPA(cfg).eval()
    ds = TelemetryDataset(num_samples=2, seq_len=cfg.seq_len, anomaly_ratio=0.5, seed=12)

    model_bin = tmp_path / "test.jepa"
    jsonl_file = tmp_path / "windows.jsonl"
    export_jepa_binary(model, model_bin, threshold=0.05)

    lines = [
        json.dumps({"window": ds[0][0].tolist()}),
        json.dumps({"values": ds[1][0].reshape(-1).tolist()}),
    ]
    jsonl_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out = subprocess.check_output(
        [str(exe), "--model", str(model_bin), "--score-jsonl", str(jsonl_file)],
        text=True,
    )
    parsed = [json.loads(line) for line in out.strip().splitlines()]
    assert len(parsed) == 2
    assert parsed[0]["window_idx"] == 0 and parsed[1]["window_idx"] == 1
    assert isinstance(parsed[0]["anomaly"], bool)


def test_real_telemetry_dataset_and_http_daemon(tmp_path: Path):
    import json
    import socket
    import time
    import urllib.request

    from jepa_telemetry.collect import sample_host_metrics
    from jepa_telemetry.data import RealTelemetryDataset

    # 1. Tick-level JSONL -> sliding windows
    ticks_file = tmp_path / "ticks.jsonl"
    m = sample_host_metrics()
    ticks_file.write_text("\n".join(json.dumps(m) for _ in range(150)) + "\n", encoding="utf-8")
    ds = RealTelemetryDataset(str(ticks_file), seq_len=128, num_channels=6, stride=8)
    assert len(ds) >= 2
    assert ds[0][0].shape == (128, 6)

    exe = _runtime_bin()
    if not exe.exists():
        return

    cfg = JEPAConfig()
    model = TelemetryJEPA(cfg).eval()
    model_bin = tmp_path / "daemon.jepa"
    export_jepa_binary(model, model_bin, threshold=0.05)

    # Pick an ephemeral free port
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    proc = subprocess.Popen(
        [str(exe), "--model", str(model_bin), "--serve", f"127.0.0.1:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # Wait briefly for daemon startup
        for _ in range(30):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as resp:
                    health = json.loads(resp.read().decode("utf-8"))
                    assert health["status"] == "ok"
                    break
            except Exception:
                time.sleep(0.1)
        else:
            raise AssertionError("C11 daemon did not become healthy in time")

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/score",
            data=json.dumps({"window": ds[0][0].tolist()}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2) as resp:
            scored = json.loads(resp.read().decode("utf-8"))
            assert "score" in scored and isinstance(scored["anomaly"], bool)

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=2) as resp:
            prom = resp.read().decode("utf-8")
            assert "jepa_windows_total 1" in prom
    finally:
        proc.terminate()
        proc.wait(timeout=5)
