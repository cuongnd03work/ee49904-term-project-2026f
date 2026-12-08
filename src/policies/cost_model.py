"""Unified scenario cost model, trace loader, and timeout/local-finish physics.

Design rules:
  * Trace loader strips row 0 by default (drop_row0=True) to remove TCP slow-start
    artifacts present in 29/40 Belgian 4G/LTE traces.
  * RTT handling: if a trace CSV provides an explicit `rtt_ms` column, per-step RTT
    values are read directly from the trace file; otherwise, the evaluator sweeps the
    configured `--rtts` values (default 5, 20, 50 ms) and provides RTT clearly to the
    policy at each step.
  * Timeout + local finish (Clause 5): when enabled, wire transfers exceeding
    `max(timeout_floor_ms, timeout_ratio * T_all_local)` are aborted at the timeout
    threshold and the device finishes the remaining model layers locally so every
    request yields a valid inference result.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ALL_LOCAL = "all_local"


@dataclass(frozen=True)
class TraceData:
    """In-memory representation of a single bandwidth (and optional RTT) trace."""

    name: str
    mode: str
    bws: list[float]
    rtts: list[float] | None = None  # Per-step RTT in ms if present in CSV, else None

    @property
    def has_rtt_column(self) -> bool:
        return self.rtts is not None


def load_trace_csv(path: Path, drop_row0: bool = True) -> TraceData:
    """Load a trace CSV file.

    Expected columns:
      - `bw_mbps` (required): throughput in Mb/s
      - `rtt_ms` (optional): per-step RTT in ms
    """
    bws: list[float] = []
    rtts: list[float] = []
    has_rtt = False
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "bw_mbps" not in reader.fieldnames:
            raise ValueError(f"Trace {path} is missing required column 'bw_mbps'")
        has_rtt = "rtt_ms" in reader.fieldnames
        for row in reader:
            bws.append(float(row["bw_mbps"]))
            if has_rtt:
                rtts.append(float(row["rtt_ms"]))
    if drop_row0 and len(bws) > 1:
        bws = bws[1:]
        if has_rtt:
            rtts = rtts[1:]
    parts = path.stem.split("_")
    mode = parts[1] if len(parts) >= 2 and parts[0] == "report" else "custom"
    return TraceData(name=path.name, mode=mode, bws=bws, rtts=rtts if has_rtt else None)


def load_belgian_traces(trace_dir: Path, drop_row0: bool = True) -> dict[str, TraceData]:
    """Load all 40 Belgian 4G/LTE traces (`report_*.csv`) sorted by filename."""
    traces: dict[str, TraceData] = {}
    for p in sorted(trace_dir.glob("report_*.csv")):
        traces[p.name] = load_trace_csv(p, drop_row0=drop_row0)
    if not traces:
        raise FileNotFoundError(f"No Belgian traces (report_*.csv) found in {trace_dir}")
    return traces


def load_profile(profile_root: Path, layout: str, model: str) -> dict[str, Any]:
    """Load a frozen monotonic profile JSON from `profiles/<layout>/<model>.json`."""
    path = profile_root / layout.lower() / f"{model}.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Frozen profile not found: {path}. "
            f"Check available layouts under {profile_root} or run src/profiling/build_monotonic_profile.py."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    if "splits" not in data:
        raise ValueError(f"Profile {path} is missing top-level 'splits' dictionary")
    return data


class Scenario:
    """Analytical latency model matching starter/run_trace_eval.py with unified timeout."""

    def __init__(
        self,
        profile: dict[str, dict[str, float]],
        rtt_ms: float = 20.0,
        device_slowdown: float = 25.0,
        tail_speedup: float = 40.0,
        timeout_on: bool = True,
        timeout_local_finish: bool = True,
        timeout_ratio: float = 2.5,
        timeout_floor_ms: float = 250.0,
    ) -> None:
        self.profile = profile
        self.splits = list(profile.keys())
        self.rtt_ms = float(rtt_ms)
        self.ds = float(device_slowdown)
        self.ts = float(tail_speedup)
        self.timeout_on = bool(timeout_on)
        self.timeout_local_finish = bool(timeout_local_finish)
        self.timeout_ratio = float(timeout_ratio)
        self.timeout_floor_ms = float(timeout_floor_ms)

        # Lightweight probe cut: offloading cut with the fewest wire bytes.
        self.probe_cut = min(
            (s for s in self.splits if s != ALL_LOCAL),
            key=lambda s: profile[s]["tx_bytes"],
        )
        self.all_local_ms = float(profile[ALL_LOCAL]["dev_ms"]) * self.ds
        self.timeout_ms = max(self.timeout_floor_ms, self.timeout_ratio * self.all_local_ms)

    def latency(self, split: str, bw_mbps: float, rtt_ms: float | None = None) -> float:
        """Uncapped analytical end-to-end latency (ms) for a split at bandwidth `bw_mbps`."""
        e = self.profile[split]
        dev = e["dev_ms"] * self.ds
        if split == ALL_LOCAL:
            return dev
        r = self.rtt_ms if rtt_ms is None else float(rtt_ms)
        transfer = (e["tx_bytes"] * 8.0) / (max(bw_mbps, 1e-6) * 1e6) * 1000.0
        remote = e["remote_ms"] / max(self.ts, 1e-6)
        return dev + e["ser_ms"] + transfer + r + e["deser_ms"] + remote

    def best(self, bw_mbps: float, rtt_ms: float | None = None) -> str:
        """Return the split minimizing uncapped analytical latency."""
        return min(self.splits, key=lambda s: self.latency(s, bw_mbps, rtt_ms=rtt_ms))

    def realized_parts(
        self,
        split: str,
        bw_mbps: float,
        rtt_ms: float | None = None,
    ) -> dict[str, Any]:
        """Realized latency breakdown (ms) and passive bandwidth observation for one request."""
        e = self.profile[split]
        dev = e["dev_ms"] * self.ds
        if split == ALL_LOCAL:
            return {
                "dev": dev,
                "ser": 0.0,
                "transfer": 0.0,
                "rtt": 0.0,
                "deser": 0.0,
                "remote": 0.0,
                "local_finish": 0.0,
                "bytes": 0,
                "total": dev,
                "obs_bw": None,
                "timed_out": False,
            }

        r = self.rtt_ms if rtt_ms is None else float(rtt_ms)
        tx_bytes = int(e["tx_bytes"])
        transfer_ms = (tx_bytes * 8.0) / (max(bw_mbps, 1e-6) * 1e6) * 1000.0
        remote_ms = e["remote_ms"] / max(self.ts, 1e-6)
        wire_ms = transfer_ms + r + e["deser_ms"] + remote_ms

        if self.timeout_on and wire_ms > self.timeout_ms:
            finish_ms = max(0.0, self.all_local_ms - dev) if self.timeout_local_finish else 0.0
            total_ms = dev + e["ser_ms"] + self.timeout_ms + finish_ms
            # Upper bound on effective bandwidth observed before the timeout abort.
            obs_bw = (tx_bytes * 8.0) / (self.timeout_ms / 1000.0) / 1e6
            return {
                "dev": dev,
                "ser": e["ser_ms"],
                "transfer": self.timeout_ms,
                "rtt": 0.0,
                "deser": 0.0,
                "remote": 0.0,
                "local_finish": finish_ms,
                "bytes": tx_bytes,
                "total": total_ms,
                "obs_bw": obs_bw,
                "timed_out": True,
            }

        total_ms = dev + e["ser_ms"] + wire_ms
        return {
            "dev": dev,
            "ser": e["ser_ms"],
            "transfer": transfer_ms,
            "rtt": r,
            "deser": e["deser_ms"],
            "remote": remote_ms,
            "local_finish": 0.0,
            "bytes": tx_bytes,
            "total": total_ms,
            "obs_bw": float(bw_mbps),
            "timed_out": False,
        }

    def best_realized(self, bw_mbps: float, rtt_ms: float | None = None) -> str:
        """Clairvoyant split minimizing realized latency (including timeout rule)."""
        return min(
            self.splits,
            key=lambda s: self.realized_parts(s, bw_mbps, rtt_ms=rtt_ms)["total"],
        )
