"""Unit and C11 parity tests for jepa-telemetry."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest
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
    override = os.environ.get("JEPA_RUNTIME_BIN")  # e.g. the ASan build
    if override:
        return Path(override)
    root = Path(__file__).resolve().parents[1] / "c_runtime"
    if os.name == "nt":
        return root / "jepa_runtime.exe"
    return root / "jepa_runtime"


@pytest.fixture(scope="module")
def runtime() -> Path:
    exe = _runtime_bin()
    if not exe.exists():
        pytest.skip(f"C runtime not built ({exe}); run `make`")
    return exe


def test_c11_megh_runtime_matches_pytorch(tmp_path: Path, runtime: Path):
    exe = runtime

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


def test_c11_jsonl_scoring(tmp_path: Path, runtime: Path):
    exe = runtime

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


def test_real_telemetry_dataset_ticks(tmp_path: Path):
    from jepa_telemetry.collect import sample_host_metrics
    from jepa_telemetry.data import RealTelemetryDataset

    ticks_file = tmp_path / "ticks.jsonl"
    m = sample_host_metrics()
    ticks_file.write_text("\n".join(json.dumps(m) for _ in range(150)) + "\n", encoding="utf-8")
    ds = RealTelemetryDataset(str(ticks_file), seq_len=128, num_channels=6, stride=8)
    assert len(ds) >= 2
    assert ds[0][0].shape == (128, 6)
    assert ds.gap == 16  # ceil(128 / 8)


# ---------------------------------------------------------------- Python-side regressions
def test_target_branch_stays_in_eval_mode():
    model = TelemetryJEPA(JEPAConfig())
    model.train()
    assert model.context_encoder.training
    assert not model.target_encoder.training and not model.target_tokenizer.training
    model.eval()
    model.train(True)
    assert not model.target_encoder.training


def test_roc_auc_matches_bruteforce_and_nan_for_one_class():
    from jepa_telemetry.train import compute_average_precision, compute_roc_auc

    rng = np.random.default_rng(0)
    scores = rng.integers(0, 6, 300).astype(float)  # many ties
    labels = (rng.random(300) < 0.3).astype(float)
    pos, neg = scores[labels == 1], scores[labels == 0]
    brute = ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()) / (
        len(pos) * len(neg)
    )
    assert compute_roc_auc(scores, labels) == pytest.approx(brute)
    assert np.isnan(compute_roc_auc(scores, np.zeros(300)))
    assert np.isnan(compute_average_precision(scores, np.zeros(300)))
    assert compute_average_precision(np.array([0.9, 0.8, 0.1]), np.array([1, 1, 0])) == pytest.approx(1.0)


def test_chronological_split_has_purge_gap():
    from jepa_telemetry.data import chronological_split

    tr, ca, te = chronological_split(100, gap=16)
    assert tr.stop + 16 <= ca.start and ca.stop + 16 <= te.start and te.stop == 100
    with pytest.raises(ValueError):
        chronological_split(10, gap=16)


def test_train_uses_heldout_calibration_and_exports(tmp_path: Path):
    from jepa_telemetry.train import train_jepa

    out = tmp_path / "m.jepa"
    _, metrics = train_jepa(
        epochs=1, batch_size=64, device_str="cpu", export_path=out, seed=1,
        num_train=128, num_calib=128, num_eval=128,
    )
    assert metrics["threshold_source"] == "given"
    assert 0.0 <= metrics["fpr"] <= 1.0 and metrics["n_anomalous"] > 0
    assert out.exists() and out.read_bytes()[:8] == b"JEPA0001"


def test_real_data_loader_rejects_bad_input(tmp_path: Path):
    from jepa_telemetry.data import CHANNEL_NAMES, RealTelemetryDataset

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid JSON"):
        RealTelemetryDataset(str(bad_json))

    missing = tmp_path / "missing.csv"
    missing.write_text("cpu_util,mem_util\n0.1,0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing channel"):
        RealTelemetryDataset(str(missing))

    short = tmp_path / "short.jsonl"
    short.write_text("\n".join(json.dumps({c: 0.1 for c in CHANNEL_NAMES}) for _ in range(5)), encoding="utf-8")
    with pytest.raises(ValueError, match="at least"):
        RealTelemetryDataset(str(short))

    nan = tmp_path / "nan.jsonl"
    row = {c: 0.1 for c in CHANNEL_NAMES}
    row["cpu_util"] = float("nan")
    nan.write_text("\n".join(json.dumps(row) for _ in range(130)), encoding="utf-8")
    with pytest.raises(ValueError, match="NaN"):
        RealTelemetryDataset(str(nan))


def test_export_rejects_nonfinite_weights_and_threshold(tmp_path: Path):
    model = TelemetryJEPA(JEPAConfig())
    with pytest.raises(ValueError, match="threshold"):
        export_jepa_binary(model, tmp_path / "a.jepa", threshold=float("nan"))
    with torch.no_grad():
        model.pred_out.weight[0, 0] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        export_jepa_binary(model, tmp_path / "b.jepa")


def test_collect_proc_parsers():
    from jepa_telemetry.collect import (
        parse_meminfo, parse_proc_diskstats, parse_proc_net_dev, parse_proc_stat_cpu,
    )

    assert parse_proc_stat_cpu("cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 1 1 1 1 1 1 1 1\n") == (150, 1000)
    assert parse_meminfo("MemTotal: 1000 kB\nMemAvailable: 250 kB\n") == pytest.approx(0.75)
    net = "Inter-|   Receive\n face |bytes\n    lo: 999 1 0 0 0 0 0 0 0\n  eth0: 1234 1 0 0 0 0 0 0 0\n"
    assert parse_proc_net_dev(net) == 1234
    disk = (
        "   8       0 sda 10 0 0 0 20 0 0 0 0 0 0\n"
        "   8       1 sda1 99 0 0 0 99 0 0 0 0 0 0\n"
        " 259       0 nvme0n1 5 0 0 0 7 0 0 0 0 0 0\n"
    )
    # reads completed + writes completed of whole disks only: (10 + 20) + (5 + 7); sda1 is skipped
    assert parse_proc_diskstats(disk) == 42


def test_host_sampler_channels_in_range():
    from jepa_telemetry.collect import CHANNELS, HostSampler

    sample = HostSampler().sample()
    assert tuple(sample) == CHANNELS
    assert all(0.0 <= v <= 1.0 for v in sample.values())


# ---------------------------------------------------------------- C runtime hardening
def _model_file(tmp_path: Path, name: str = "m.jepa", seed: int = 3) -> Path:
    torch.manual_seed(seed)
    path = tmp_path / name
    export_jepa_binary(TelemetryJEPA(JEPAConfig()).eval(), path, threshold=0.05)
    return path


def _run(exe: Path, *args: str, timeout: int = 30) -> subprocess.CompletedProcess:
    return subprocess.run([str(exe), *args], capture_output=True, text=True, timeout=timeout)


def test_c11_rejects_malformed_model_files(tmp_path: Path, runtime: Path):
    good = _model_file(tmp_path).read_bytes()
    cases = {
        "truncated": good[: len(good) // 2],
        "trailing": good + b"\x00\x00\x00\x00",
        "bad_magic": b"XXXXXXXX" + good[8:],
        "empty": b"",
        "header_only": good[:44],
    }
    zero_patch = bytearray(good)
    zero_patch[12:16] = (0).to_bytes(4, "little")  # patch_size = 0
    cases["patch_size_zero"] = bytes(zero_patch)
    huge = bytearray(good)
    huge[20:24] = (0xFFFFFFF0).to_bytes(4, "little")  # d_model ~ 4e9
    cases["huge_d_model"] = bytes(huge)
    nan_thr = bytearray(good)
    nan_thr[40:44] = b"\x00\x00\xc0\x7f"  # threshold = NaN
    cases["nan_threshold"] = bytes(nan_thr)

    for name, blob in cases.items():
        f = tmp_path / f"{name}.jepa"
        f.write_bytes(blob)
        r = _run(runtime, "--model", str(f), "--iters", "1")
        assert r.returncode == 1, f"{name}: expected clean rejection, got rc={r.returncode}\n{r.stderr}"


def test_c11_rejects_unknown_arguments(runtime: Path):
    assert _run(runtime, "--bogus").returncode == 2


def test_c11_rejects_nonfinite_and_overflowing_inputs(tmp_path: Path, runtime: Path):
    model = _model_file(tmp_path)
    vals = [0.25] * (128 * 6)
    lines = []
    for bad in ("1e999", "1e300", "-1e39"):
        lines.append('{"values":[' + ",".join([bad] + [str(v) for v in vals[1:]]) + "]}")
    lines.append(json.dumps({"values": vals}))  # one good window at the end
    jsonl = tmp_path / "w.jsonl"
    jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")
    r = _run(runtime, "--model", str(model), "--score-jsonl", str(jsonl))
    assert r.returncode == 0
    out = [json.loads(x) for x in r.stdout.splitlines()]
    assert [o["window_idx"] for o in out] == [3]
    assert np.isfinite(out[0]["score"])
    assert r.stderr.count("Skipping invalid window") == 3 and "rejected=3 of 4" in r.stderr


def test_c11_jsonl_oversized_line_is_skipped(tmp_path: Path, runtime: Path):
    model = _model_file(tmp_path)
    good = json.dumps({"values": [0.25] * (128 * 6)})
    jsonl = tmp_path / "w.jsonl"
    jsonl.write_text("x" * (300 * 1024) + "\n" + good + "\n", encoding="utf-8")
    r = _run(runtime, "--model", str(model), "--score-jsonl", str(jsonl))
    assert r.returncode == 0 and "oversized" in r.stderr
    assert [json.loads(x)["window_idx"] for x in r.stdout.splitlines()] == [1]


class _Daemon:
    def __init__(self, exe: Path, model: Path, extra: tuple[str, ...] = ()):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.proc = subprocess.Popen(
            [str(exe), "--model", str(model), "--serve", f"127.0.0.1:{self.port}", *extra],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        for _ in range(50):
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=1):
                    return
            except Exception:
                time.sleep(0.1)
        self.stop()
        raise AssertionError("C11 daemon did not become healthy in time")

    def raw(self, payload: bytes, timeout: float = 10.0) -> bytes:
        with socket.create_connection(("127.0.0.1", self.port), timeout=timeout) as c:
            c.sendall(payload)
            chunks = []
            while True:
                try:
                    b = c.recv(65536)
                except socket.timeout:
                    break
                if not b:
                    break
                chunks.append(b)
            return b"".join(chunks)

    def stop(self):
        self.proc.terminate()
        self.proc.wait(timeout=10)


@pytest.fixture()
def daemon(tmp_path: Path, runtime: Path):
    d = _Daemon(runtime, _model_file(tmp_path), ("--io-timeout-ms", "300"))
    yield d
    d.stop()


def _post(body: bytes, header: bytes = b"Content-Length") -> bytes:
    return b"POST /score HTTP/1.1\r\nHost: x\r\n" + header + b": " + str(len(body)).encode() + b"\r\n\r\n" + body


def test_daemon_scores_health_and_metrics(daemon: _Daemon):
    body = json.dumps({"window": [[0.25] * 6] * 128}).encode()
    resp = daemon.raw(_post(body))
    assert resp.startswith(b"HTTP/1.1 200") and b'"score"' in resp
    health = urllib.request.urlopen(f"http://127.0.0.1:{daemon.port}/health", timeout=2).read()
    assert json.loads(health)["status"] == "ok"
    prom = urllib.request.urlopen(f"http://127.0.0.1:{daemon.port}/metrics", timeout=2).read().decode()
    assert "jepa_windows_total 1" in prom and "jepa_rejected_total 0" in prom


def test_daemon_content_length_header_is_case_insensitive(daemon: _Daemon):
    body = json.dumps({"values": [0.25] * 768}).encode()
    for header in (b"content-length", b"CONTENT-LENGTH", b"Content-length"):
        assert daemon.raw(_post(body, header)).startswith(b"HTTP/1.1 200"), header


def test_daemon_rejects_bad_requests(daemon: _Daemon):
    nan_body = b'{"values":[' + b",".join([b"1e999"] + [b"0.25"] * 767) + b"]}"
    assert daemon.raw(_post(nan_body)).startswith(b"HTTP/1.1 400")
    assert daemon.raw(_post(b"not json")).startswith(b"HTTP/1.1 400")
    huge = b"POST /score HTTP/1.1\r\nContent-Length: 99999999\r\n\r\n"
    assert daemon.raw(huge).startswith(b"HTTP/1.1 413")
    chunked = b"POST /score HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n"
    assert daemon.raw(chunked).startswith(b"HTTP/1.1 501")
    conflicting = b"POST /score HTTP/1.1\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\nxx"
    assert daemon.raw(conflicting).startswith(b"HTTP/1.1 400")
    assert daemon.raw(b"GET /nope HTTP/1.1\r\nHost: x\r\n\r\n").startswith(b"HTTP/1.1 404")
    prom = urllib.request.urlopen(f"http://127.0.0.1:{daemon.port}/metrics", timeout=2).read().decode()
    assert "jepa_rejected_total 2" in prom  # the non-finite body and the invalid JSON body


# ---------------------------------------------------------------- overload, shutdown, auth
def _metric(text: str, name: str) -> float:
    import re

    m = re.search(rf"^{re.escape(name)} (\S+)$", text, re.M)
    assert m, f"{name} missing from /metrics"
    return float(m.group(1))


def _metrics(port: int, token: str | None = None) -> str:
    from jepa_telemetry.loadgen import fetch

    code, body = fetch("127.0.0.1", port, "/metrics", token)
    assert code == 200, code
    return body


def test_overload_sheds_load_and_stays_healthy(tmp_path: Path, runtime: Path):
    from jepa_telemetry.loadgen import run

    d = _Daemon(runtime, _model_file(tmp_path), ("--workers", "2", "--queue", "8", "--queue-timeout-ms", "400"))
    try:
        r = run(f"http://127.0.0.1:{d.port}", concurrency=96, duration=4.0, timeout=10.0)
        assert r["other_status"] == {}, r  # only 200 or 503, never a 5xx crash/timeouts
        assert r["errors"] == 0, r
        assert r["ok_200"] > 0 and r["shed_503"] > 0, r  # saturated: some served, the excess shed
        assert r["server_healthy_after"]
        # latency of *accepted* requests stays bounded by queue timeout + service time, not by the offered load
        assert r["latency_accepted"]["p99_ms"] < 2500, r
        prom = _metrics(d.port)
        shed = _metric(prom, 'jepa_shed_total{reason="queue_full"}') + _metric(prom, 'jepa_shed_total{reason="stale"}')
        assert shed >= r["shed_503"]  # every 503 the clients saw is accounted for
        assert _metric(prom, "jepa_windows_total") >= r["ok_200"]
        assert _metric(prom, "jepa_queue_depth") <= 8 and _metric(prom, "jepa_queue_capacity") == 8
    finally:
        d.stop()


def test_metrics_histograms_and_rss(tmp_path: Path, runtime: Path):
    d = _Daemon(runtime, _model_file(tmp_path), ("--workers", "2"))
    try:
        body = json.dumps({"values": [0.25] * 768}).encode()
        for _ in range(20):
            assert d.raw(_post(body)).startswith(b"HTTP/1.1 200")
        prom = _metrics(d.port)
        les = [l for l in prom.splitlines() if l.startswith("jepa_score_latency_seconds_bucket")]
        counts = [float(l.rsplit(" ", 1)[1]) for l in les]
        assert counts == sorted(counts) and counts[-1] == 20 == _metric(prom, "jepa_score_latency_seconds_count")
        assert 'jepa_score_ratio_bucket{le="+Inf"} 20' in prom
        assert _metric(prom, "process_resident_memory_bytes") > 0
        assert _metric(prom, "jepa_workers") == 2
    finally:
        d.stop()


def test_ready_and_graceful_shutdown_drains(tmp_path: Path, runtime: Path):
    import signal

    from jepa_telemetry.loadgen import fetch

    d = _Daemon(runtime, _model_file(tmp_path), ("--workers", "2", "--drain-delay-ms", "700"))
    assert fetch("127.0.0.1", d.port, "/ready")[0] == 200
    d.proc.send_signal(signal.SIGTERM)
    time.sleep(0.25)
    assert fetch("127.0.0.1", d.port, "/ready")[0] == 503  # load balancers stop sending traffic...
    body = json.dumps({"values": [0.25] * 768}).encode()
    assert d.raw(_post(body)).startswith(b"HTTP/1.1 200")  # ...while in-flight/late requests are still served
    assert d.proc.wait(timeout=10) == 0
    err = d.proc.stderr.read()
    assert '"event":"shutdown_begin"' in err and '"event":"shutdown_done"' in err
    with pytest.raises(OSError):
        socket.create_connection(("127.0.0.1", d.port), timeout=1)


def test_sigint_also_shuts_down_cleanly(tmp_path: Path, runtime: Path):
    import signal

    d = _Daemon(runtime, _model_file(tmp_path))
    d.proc.send_signal(signal.SIGINT)
    assert d.proc.wait(timeout=10) == 0


def test_bearer_token_auth(tmp_path: Path, runtime: Path):
    from jepa_telemetry.loadgen import fetch

    token = "s3cret-token-0123456789"
    tf = tmp_path / "token"
    tf.write_text(token + "\n")
    d = _Daemon(runtime, _model_file(tmp_path), ("--token-file", str(tf)))
    try:
        body = json.dumps({"values": [0.25] * 768}).encode()
        assert d.raw(_post(body)).startswith(b"HTTP/1.1 401")
        no_auth = d.raw(b"POST /score HTTP/1.1\r\nAuthorization: Bearer wrong-token-0123456789\r\nContent-Length: "
                        + str(len(body)).encode() + b"\r\n\r\n" + body)
        assert no_auth.startswith(b"HTTP/1.1 401")
        good = d.raw(b"POST /score HTTP/1.1\r\nauthorization: bearer " + token.encode() + b"\r\nContent-Length: "
                     + str(len(body)).encode() + b"\r\n\r\n" + body)
        assert good.startswith(b"HTTP/1.1 200")
        assert fetch("127.0.0.1", d.port, "/metrics")[0] == 401
        assert fetch("127.0.0.1", d.port, "/metrics", token)[0] == 200
        assert fetch("127.0.0.1", d.port, "/health")[0] == 200 and fetch("127.0.0.1", d.port, "/ready")[0] == 200
        assert _metric(_metrics(d.port, token), "jepa_auth_failures_total") == 3
    finally:
        d.stop()


def test_token_must_be_long_enough_and_flags_are_validated(tmp_path: Path, runtime: Path):
    model = _model_file(tmp_path)
    r = subprocess.run([str(runtime), "--model", str(model), "--serve", "127.0.0.1:0"],
                       capture_output=True, text=True, timeout=10, env={**os.environ, "JEPA_TOKEN": "short"})
    assert r.returncode == 2 and "at least 16" in r.stderr
    for bad in (["--workers", "-1"], ["--queue", "-1"], ["--queue-timeout-ms", "-5"]):
        r = subprocess.run([str(runtime), "--model", str(model), "--serve", "127.0.0.1:0", *bad],
                           capture_output=True, text=True, timeout=10)
        assert r.returncode == 2, bad


def test_slow_clients_cannot_starve_the_daemon(tmp_path: Path, runtime: Path):
    from jepa_telemetry.loadgen import fetch

    d = _Daemon(runtime, _model_file(tmp_path),
                ("--workers", "2", "--queue", "4", "--request-deadline-ms", "800", "--io-timeout-ms", "300"))
    slow = []
    try:
        for _ in range(10):  # more slow connections than workers + queue
            c = socket.create_connection(("127.0.0.1", d.port), timeout=5)
            c.sendall(b"POST /score HTTP/1.1\r\nContent-Le")
            slow.append(c)
        t0 = time.perf_counter()
        code, _ = fetch("127.0.0.1", d.port, "/health", timeout=5)
        assert code in (200, 503)  # answered or shed immediately, never hung
        assert time.perf_counter() - t0 < 4
        time.sleep(2.5)  # slow clients hit their deadline and are cut off
        assert fetch("127.0.0.1", d.port, "/health")[0] == 200
        assert _metric(_metrics(d.port), "jepa_request_timeouts_total") >= 1
    finally:
        for c in slow:
            c.close()
        d.stop()


def test_burst_of_garbage_connections_is_survivable(tmp_path: Path, runtime: Path):
    import random

    d = _Daemon(runtime, _model_file(tmp_path), ("--workers", "2", "--request-deadline-ms", "500", "--io-timeout-ms", "200"))
    try:
        rng = random.Random(7)
        for i in range(150):
            with socket.create_connection(("127.0.0.1", d.port), timeout=5) as c:
                kind = i % 4
                if kind == 0:
                    c.sendall(bytes(rng.randrange(256) for _ in range(rng.randrange(1, 3000))))
                elif kind == 1:
                    c.sendall(b"POST /score HTTP/1.1\r\nContent-Length: 100000\r\n\r\n" + b"x" * 10)
                elif kind == 2:
                    c.sendall(b"GET /health HTTP/1.1\r\n\r\n")
                else:
                    pass  # connect and hang up without sending anything
                c.shutdown(socket.SHUT_WR)
                try:
                    c.recv(4096)
                except OSError:
                    pass
        assert d.proc.poll() is None
        from jepa_telemetry.loadgen import fetch

        assert fetch("127.0.0.1", d.port, "/health")[0] == 200
    finally:
        d.stop()


def test_smd_windowing_labels_trailing_horizon_only():
    from jepa_telemetry.bench_smd import make_smd_windows

    rng = np.random.default_rng(7)
    series = rng.standard_normal((160, 4)).astype(np.float32)
    labels = np.zeros(160, dtype=np.int64)
    # Anomaly only in the context region (< 128 - 32 = 96) of the first window
    labels[10:20] = 1
    # Anomaly at index 135: outside window 0 trailing (96..128), inside window 1 (112..144) and 2 (128..160)
    labels[135] = 1

    windows, win_labels = make_smd_windows(
        series, labels, seq_len=128, stride=16, horizon=32
    )
    assert windows.shape == (3, 128, 4)
    assert win_labels.tolist() == [0.0, 1.0, 1.0]


def test_latent_mahalanobis_scores_outliers_higher():
    from jepa_telemetry.model import JEPAConfig, TelemetryJEPA, fit_latent_mahalanobis

    torch.manual_seed(0)
    cfg = JEPAConfig(seq_len=128, patch_size=8, num_channels=4)
    model = TelemetryJEPA(cfg).eval()
    normal = torch.randn(32, 128, 4) * 0.2
    outlier = torch.randn(8, 128, 4) * 0.2 + 3.0

    maha = fit_latent_mahalanobis(model.encode_target_latents(normal))
    s_norm = maha.score(model.encode_target_latents(normal[:8]), reduce="max")
    s_out = maha.score(model.encode_target_latents(outlier), reduce="max")
    assert torch.isfinite(s_norm).all() and torch.isfinite(s_out).all()
    assert float(s_out.mean()) > float(s_norm.mean())


def test_c11_jepa0002_mahalanobis_matches_pytorch(tmp_path: Path, runtime: Path):
    from jepa_telemetry.export import export_jepa_binary
    from jepa_telemetry.model import JEPAConfig, TelemetryJEPA, fit_latent_mahalanobis

    torch.manual_seed(3)
    cfg = JEPAConfig(seq_len=128, patch_size=8, num_channels=6, d_model=64, predictor_dim=32)
    model = TelemetryJEPA(cfg).eval()
    normal = torch.randn(32, 128, 6) * 0.25
    maha = fit_latent_mahalanobis(model.encode_target_latents(normal))
    x = torch.randn(2, 128, 6) * 0.5
    with torch.no_grad():
        py_scores = maha.score(model.encode_target_latents(x), reduce="max").tolist()

    jepa_path = tmp_path / "maha.jepa"
    export_jepa_binary(model, jepa_path, threshold=10.0, mahalanobis=maha)
    assert jepa_path.read_bytes()[:8] == b"JEPA0002"

    # Truncated JEPA0002 must be rejected
    bad_path = tmp_path / "bad_maha.jepa"
    bad_path.write_bytes(jepa_path.read_bytes()[:-16])
    jsonl_file = tmp_path / "windows.jsonl"
    jsonl_file.write_text(
        "\n".join(json.dumps({"values": row.reshape(-1).tolist()}) for row in x.numpy()) + "\n"
    )
    bad_res = subprocess.run(
        [str(runtime), "--model", str(bad_path), "--score-jsonl", str(jsonl_file)],
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert bad_res.returncode != 0

    res = subprocess.run(
        [str(runtime), "--model", str(jepa_path), "--score-jsonl", str(jsonl_file)],
        text=True,
        capture_output=True,
        check=True,
        timeout=15,
    )
    c_scores = [json.loads(line)["score"] for line in res.stdout.strip().splitlines()]
    assert len(c_scores) == 2
    for py_s, c_s in zip(py_scores, c_scores):
        assert abs(py_s - c_s) < 1e-2, f"PyTorch={py_s} vs C11={c_s}"

