"""Live host telemetry collector (psutil if installed, otherwise Linux /proc).

Channels (all normalised to [0, 1]):

* ``cpu_util``, ``mem_util`` - measured utilisation.
* ``disk_iops`` - disk operations per second (delta of kernel counters) divided by ``--iops-max``.
* ``net_rx_mbps`` - receive throughput (delta of byte counters) divided by ``--net-max-mbps``.
* ``p99_latency_ms``, ``error_rate`` - only measured if ``--probe-url`` is given (rolling p99 of
  HTTP probe latency divided by ``--latency-max-ms``, and the failed-probe fraction). Otherwise they
  are constant 0.0 and the collector says so; a model trained on such data learns nothing from them.

The normalisation ceilings are arbitrary operator choices; use the same values for training and serving.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

CHANNELS = ("cpu_util", "mem_util", "disk_iops", "net_rx_mbps", "p99_latency_ms", "error_rate")
_WHOLE_DISK = re.compile(r"^(sd[a-z]+|vd[a-z]+|xvd[a-z]+|hd[a-z]+|nvme\d+n\d+|mmcblk\d+)$")


def parse_proc_stat_cpu(text: str) -> Tuple[int, int]:
    """Return (busy_jiffies, total_jiffies) from the aggregate ``cpu`` line of /proc/stat."""
    for line in text.splitlines():
        if line.startswith("cpu "):
            vals = [int(v) for v in line.split()[1:]]
            vals += [0] * (8 - len(vals))
            user, nice, system, idle, iowait, irq, softirq, steal = vals[:8]
            total = user + nice + system + idle + iowait + irq + softirq + steal
            return total - idle - iowait, total
    raise ValueError("no aggregate cpu line in /proc/stat")


def parse_meminfo(text: str) -> float:
    fields: Dict[str, float] = {}
    for line in text.splitlines():
        key, _, rest = line.partition(":")
        parts = rest.split()
        if parts:
            fields[key] = float(parts[0])
    total = fields.get("MemTotal", 0.0)
    if total <= 0 or "MemAvailable" not in fields:
        raise ValueError("MemTotal/MemAvailable missing from /proc/meminfo")
    return max(0.0, min(1.0, 1.0 - fields["MemAvailable"] / total))


def parse_proc_net_dev(text: str) -> int:
    """Total received bytes over all interfaces except loopback."""
    total = 0
    for line in text.splitlines():
        name, sep, rest = line.partition(":")
        if not sep or name.strip() == "lo":
            continue
        cols = rest.split()
        if cols:
            total += int(cols[0])
    return total


def parse_proc_diskstats(text: str) -> int:
    """Completed reads + writes summed over whole block devices (partitions are skipped)."""
    total = 0
    for line in text.splitlines():
        cols = line.split()
        if len(cols) >= 8 and _WHOLE_DISK.match(cols[2]):
            total += int(cols[3]) + int(cols[7])
    return total


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


class HostSampler:
    """Stateful sampler: rates come from counter deltas between consecutive calls."""

    def __init__(
        self,
        iops_max: float = 5000.0,
        net_max_mbps: float = 1000.0,
        probe_url: Optional[str] = None,
        latency_max_ms: float = 500.0,
        probe_timeout: float = 1.0,
    ) -> None:
        self.iops_max = iops_max
        self.net_max_mbps = net_max_mbps
        self.probe_url = probe_url
        self.latency_max_ms = latency_max_ms
        self.probe_timeout = probe_timeout
        self._lat: Deque[float] = deque(maxlen=100)
        self._err: Deque[int] = deque(maxlen=100)
        self._prev: Optional[Dict[str, float]] = None
        try:
            import psutil  # type: ignore

            self._psutil = psutil
            psutil.cpu_percent(interval=None)  # prime the internal baseline
        except ImportError:
            self._psutil = None

    @property
    def unmeasured_channels(self) -> Tuple[str, ...]:
        return () if self.probe_url else ("p99_latency_ms", "error_rate")

    def _read(self) -> Dict[str, float]:
        now = time.monotonic()
        if self._psutil is not None:
            ps = self._psutil
            io = ps.disk_io_counters()
            net = ps.net_io_counters()
            return {
                "t": now,
                "cpu": ps.cpu_percent(interval=None) / 100.0,
                "mem": ps.virtual_memory().percent / 100.0,
                "ops": float(io.read_count + io.write_count) if io else 0.0,
                "rx": float(net.bytes_recv) if net else 0.0,
            }
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))

            idle, kern, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
            ctypes.windll.kernel32.GetSystemTimes(
                ctypes.byref(idle), ctypes.byref(kern), ctypes.byref(user)
            )
            to_int = lambda ft: (ft.dwHighDateTime << 32) | ft.dwLowDateTime
            idle_t, kern_t, user_t = to_int(idle), to_int(kern), to_int(user)
            total_t = kern_t + user_t
            busy_t = max(0, total_t - idle_t)
            return {
                "t": now,
                "busy": float(busy_t),
                "total": float(total_t),
                "mem": ms.dwMemoryLoad / 100.0,
                "ops": 0.0,
                "rx": 0.0,
            }
        if not Path("/proc/stat").exists():
            raise RuntimeError(
                "no supported metrics source on this platform: install psutil "
                "(pip install 'jepa-telemetry[collect]')"
            )
        busy, total = parse_proc_stat_cpu(Path("/proc/stat").read_text())
        return {
            "t": now,
            "busy": float(busy),
            "total": float(total),
            "mem": parse_meminfo(Path("/proc/meminfo").read_text()),
            "ops": float(parse_proc_diskstats(Path("/proc/diskstats").read_text())),
            "rx": float(parse_proc_net_dev(Path("/proc/net/dev").read_text())),
        }

    def _probe(self) -> None:
        t0 = time.perf_counter()
        failed = 0
        try:
            with urllib.request.urlopen(self.probe_url, timeout=self.probe_timeout) as resp:  # type: ignore[arg-type]
                resp.read(1)
                failed = int(resp.status >= 500)
        except urllib.error.HTTPError as exc:
            failed = int(exc.code >= 500)
        except (urllib.error.URLError, TimeoutError, OSError):
            failed = 1
        self._lat.append((time.perf_counter() - t0) * 1000.0)
        self._err.append(failed)

    def sample(self) -> Dict[str, float]:
        prev = self._prev
        cur = self._read()
        if prev is None:  # first call: take a second reading so rates are real
            time.sleep(0.1)
            prev, cur = cur, self._read()
        self._prev = cur
        dt = max(cur["t"] - prev["t"], 1e-3)

        if self._psutil is not None:
            cpu = cur["cpu"]
        else:
            d_total = cur["total"] - prev["total"]
            cpu = (cur["busy"] - prev["busy"]) / d_total if d_total > 0 else 0.0
        iops = max(cur["ops"] - prev["ops"], 0.0) / dt
        rx_mbps = max(cur["rx"] - prev["rx"], 0.0) * 8.0 / 1e6 / dt

        p99 = 0.0
        err = 0.0
        if self.probe_url:
            self._probe()
            lat = sorted(self._lat)
            p99 = _clip01(lat[min(int(len(lat) * 0.99), len(lat) - 1)] / self.latency_max_ms)
            err = sum(self._err) / len(self._err)

        return {
            "cpu_util": round(_clip01(cpu), 4),
            "mem_util": round(_clip01(cur["mem"]), 4),
            "disk_iops": round(_clip01(iops / self.iops_max), 4),
            "net_rx_mbps": round(_clip01(rx_mbps / self.net_max_mbps), 4),
            "p99_latency_ms": round(p99, 4),
            "error_rate": round(_clip01(err), 4),
        }


_DEFAULT_SAMPLER: Optional[HostSampler] = None


def sample_host_metrics() -> Dict[str, float]:
    """Sample with a process-wide default sampler (kept for backwards compatibility)."""
    global _DEFAULT_SAMPLER
    if _DEFAULT_SAMPLER is None:
        _DEFAULT_SAMPLER = HostSampler()
    return _DEFAULT_SAMPLER.sample()


def collect_and_stream(
    ticks: int = 160,
    interval: float = 0.05,
    output_path: str | None = "artifacts/host_telemetry.jsonl",
    daemon_url: str | None = None,
    seq_len: int = 128,
    sampler: Optional[HostSampler] = None,
) -> None:
    sampler = sampler or HostSampler()
    if sampler.unmeasured_channels:
        print(
            f"warning: {', '.join(sampler.unmeasured_channels)} are not measured (constant 0.0); "
            "pass --probe-url to measure them",
            file=sys.stderr,
        )
    buf: List[List[float]] = []
    out_file = Path(output_path) if output_path else None
    if out_file:
        out_file.parent.mkdir(parents=True, exist_ok=True)

    f = out_file.open("w", encoding="utf-8") if out_file else None
    try:
        for i in range(ticks):
            m = sampler.sample()
            if f:
                f.write(json.dumps(m) + "\n")
            buf.append([m[ch] for ch in CHANNELS])
            if len(buf) > seq_len:
                buf.pop(0)
            if daemon_url and len(buf) == seq_len and (i % 8 == 0 or i == ticks - 1):
                req = urllib.request.Request(
                    daemon_url,
                    data=json.dumps({"window": buf}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req, timeout=3) as resp:
                        print(resp.read().decode("utf-8"))
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    print(f"warning: daemon request failed: {exc}", file=sys.stderr)
            if interval > 0:
                time.sleep(interval)
    finally:
        if f:
            f.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect host telemetry and optionally stream to JEPA daemon.")
    parser.add_argument("--ticks", type=int, default=160)
    parser.add_argument("--interval", type=float, default=0.05)
    parser.add_argument("--output", type=str, default="artifacts/host_telemetry.jsonl")
    parser.add_argument("--daemon-url", type=str, default=None)
    parser.add_argument("--probe-url", type=str, default=None, help="HTTP endpoint probed each tick for latency/errors")
    parser.add_argument("--iops-max", type=float, default=5000.0, help="disk ops/s mapped to 1.0")
    parser.add_argument("--net-max-mbps", type=float, default=1000.0, help="receive Mbit/s mapped to 1.0")
    parser.add_argument("--latency-max-ms", type=float, default=500.0, help="probe p99 latency mapped to 1.0")
    args = parser.parse_args()
    collect_and_stream(
        ticks=args.ticks,
        interval=args.interval,
        output_path=args.output,
        daemon_url=args.daemon_url,
        sampler=HostSampler(
            iops_max=args.iops_max,
            net_max_mbps=args.net_max_mbps,
            probe_url=args.probe_url,
            latency_max_ms=args.latency_max_ms,
        ),
    )


if __name__ == "__main__":
    main()
