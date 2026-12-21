"""Load / stress / soak generator for the C11 daemon (standard library only).

    python -m jepa_telemetry.loadgen --url http://127.0.0.1:8080 --concurrency 64 --duration 30

Closed loop by default (each client sends the next request as soon as the previous one completes); add
``--rate N`` for a fixed total request rate. Every request opens a new connection, like the daemon
expects (it answers with ``Connection: close``). Prints one JSON summary and exits non-zero if the
server misbehaved: connection failures, unexpected status codes, or accepted-request p99 above
``--max-p99-ms``. A 503 is *expected* under overload (load shedding) and is reported, not failed.

Run the generator on a different machine (or at least different cores) than the daemon: on one core it
competes with the server and understates capacity.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import socket
import sys
import threading
import time
import urllib.parse
from collections import Counter
from typing import Dict, List, Optional


def make_body(seq_len: int = 128, channels: int = 6) -> bytes:
    values = [round(0.3 + 0.1 * math.sin(i * 0.05), 4) for i in range(seq_len * channels)]
    return json.dumps({"values": values}).encode()


def _percentiles(xs: List[float]) -> Dict[str, float]:
    if not xs:
        return {}
    xs = sorted(xs)

    def q(p: float) -> float:
        return xs[min(len(xs) - 1, int(p * len(xs)))]

    return {"p50_ms": q(0.50) * 1e3, "p90_ms": q(0.90) * 1e3, "p99_ms": q(0.99) * 1e3,
            "p999_ms": q(0.999) * 1e3, "max_ms": xs[-1] * 1e3}


def _request(host: str, port: int, payload: bytes, timeout: float):
    """Returns (status or None, seconds). None means connection error/timeout."""
    t0 = time.perf_counter()
    try:
        with socket.create_connection((host, port), timeout=timeout) as s:
            s.settimeout(timeout)
            s.sendall(payload)
            buf = b""
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
        m = re.match(rb"HTTP/1\.[01] (\d{3})", buf)
        return (int(m.group(1)) if m else None), time.perf_counter() - t0
    except OSError:
        return None, time.perf_counter() - t0


def fetch(host: str, port: int, path: str, token: Optional[str] = None, timeout: float = 5.0) -> tuple[Optional[int], str]:
    auth = f"Authorization: Bearer {token}\r\n" if token else ""
    req = f"GET {path} HTTP/1.1\r\nHost: {host}\r\n{auth}Connection: close\r\n\r\n".encode()
    try:
        with socket.create_connection((host, port), timeout=timeout) as s:
            s.settimeout(timeout)
            s.sendall(req)
            buf = b""
            while True:
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
    except OSError:
        return None, ""
    head, _, body = buf.partition(b"\r\n\r\n")
    m = re.match(rb"HTTP/1\.[01] (\d{3})", head)
    return (int(m.group(1)) if m else None), body.decode(errors="replace")


def run(
    url: str = "http://127.0.0.1:8080",
    concurrency: int = 32,
    duration: float = 10.0,
    rate: float = 0.0,
    token: Optional[str] = None,
    timeout: float = 5.0,
    body: Optional[bytes] = None,
) -> Dict[str, object]:
    u = urllib.parse.urlparse(url)
    host, port = u.hostname or "127.0.0.1", u.port or 80
    body = body or make_body()
    auth = f"Authorization: Bearer {token}\r\n" if token else ""
    payload = (f"POST /score HTTP/1.1\r\nHost: {host}\r\n{auth}Content-Type: application/json\r\n"
               f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n").encode() + body

    ok_lat: List[float] = []
    shed_lat: List[float] = []
    status = Counter()
    lock = threading.Lock()
    t_end = time.perf_counter() + duration
    per_thread_interval = (concurrency / rate) if rate > 0 else 0.0

    def client() -> None:
        next_t = time.perf_counter()
        loc_ok, loc_shed, loc_status = [], [], Counter()
        while time.perf_counter() < t_end:
            if per_thread_interval:
                now = time.perf_counter()
                if now < next_t:
                    time.sleep(next_t - now)
                next_t += per_thread_interval
            code, dt = _request(host, port, payload, timeout)
            loc_status[code if code is not None else "error"] += 1
            if code == 200:
                loc_ok.append(dt)
            elif code == 503:
                loc_shed.append(dt)
        with lock:
            ok_lat.extend(loc_ok)
            shed_lat.extend(loc_shed)
            status.update(loc_status)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=client) for _ in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.perf_counter() - t0

    total = sum(status.values())
    code, metrics = fetch(host, port, "/metrics", token)
    rss = None
    m = re.search(r"process_resident_memory_bytes (\d+)", metrics)
    if m:
        rss = int(m.group(1))
    health_code, _ = fetch(host, port, "/health")
    return {
        "elapsed_s": round(elapsed, 3),
        "requests": total,
        "ok_200": status.get(200, 0),
        "shed_503": status.get(503, 0),
        "errors": status.get("error", 0),
        "other_status": {str(k): v for k, v in status.items() if k not in (200, 503, "error")},
        "throughput_ok_per_s": round(status.get(200, 0) / elapsed, 1),
        "latency_accepted": _percentiles(ok_lat),
        "latency_shed": _percentiles(shed_lat),
        "server_rss_bytes": rss,
        "server_healthy_after": health_code == 200,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--rate", type=float, default=0.0, help="total requests/s (0 = closed loop, as fast as possible)")
    ap.add_argument("--token", default=None)
    ap.add_argument("--timeout", type=float, default=5.0)
    ap.add_argument("--max-p99-ms", type=float, default=0.0, help="fail if accepted-request p99 exceeds this (0 = off)")
    ap.add_argument("--allow-errors", type=int, default=0, help="connection errors tolerated before failing")
    args = ap.parse_args()

    r = run(args.url, args.concurrency, args.duration, args.rate, args.token, args.timeout)
    print(json.dumps(r, indent=2))
    failed = []
    if r["other_status"]:
        failed.append(f"unexpected status codes: {r['other_status']}")
    if r["errors"] > args.allow_errors:  # type: ignore[operator]
        failed.append(f"{r['errors']} connection errors")
    if not r["server_healthy_after"]:
        failed.append("server not healthy after the run")
    p99 = r["latency_accepted"].get("p99_ms") if r["latency_accepted"] else None  # type: ignore[union-attr]
    if args.max_p99_ms and p99 is not None and p99 > args.max_p99_ms:
        failed.append(f"accepted p99 {p99:.1f} ms > {args.max_p99_ms} ms")
    if failed:
        print("FAIL: " + "; ".join(failed), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
