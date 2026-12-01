"""Block 1: Offline Profiler & Q2-Corrected Latency Model (`CostModel`).

Provenance:
  - Additive latency decomposition (`dev + link + remote`) and `min`-based per-stage
    profiling come from Neurosurgeon (Kang et al., ASPLOS 2017) and `starter/splitlib.py`.
  - Runtime device scaling factor `SF` and packing/unpacking tracking are adapted from
    SPINN (Laskaridis et al., MobiCom 2020, Sec. 3.4).
  - Team refinement: combines monotonic cumulative `min` stage timings (preventing the
    non-monotonic `dev_ms(layer4) > dev_ms(all_local)` artifact seen in per-cut median
    profiling) with Q2-measured live serialization, deserialization, and pickle/torch.save
    wire header overhead (`tx_bytes`).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_DIR = REPO_ROOT / "starter"
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

import splitlib as S  # noqa: E402

# Default empirical pickle + torch.save header overhead observed in lab Q2 measurements.
DEFAULT_WIRE_HEADER_BYTES = 1712


@dataclass
class SplitProfileEntry:
    """Hardware and Q2 serialization profile for a single candidate split point."""

    split_point: str
    raw_numel: int
    raw_fp32_bytes: int
    tx_bytes_fp32: int  # Actual wire payload length of pickle.dumps(req) for fp32
    dev_ms_1x: float  # Monotonic cumulative device compute at 1x
    remote_ms_1x: float  # Monotonic suffix remote compute at 1x
    ser_ms: float = 0.0  # Q2 measured client serialization latency (ms)
    deser_ms: float = 0.0  # Q2 measured server deserialization latency (ms)

    @property
    def header_overhead_bytes(self) -> int:
        if self.split_point == "all_local":
            return 0
        return max(0, self.tx_bytes_fp32 - self.raw_fp32_bytes)


class CostModel:
    """Fast O(|S|) Q2-corrected end-to-end latency predictor shared across all policies.

    Sharing a single `CostModel` instance between Oracle, Best Fixed, Ablations, and
    AdaptivePolicy guarantees `Regret >= 0` on ScenarioModelEnv (Decision 1).
    """

    def __init__(
        self,
        model_name: str,
        channels_last: bool,
        entries: dict[str, SplitProfileEntry],
        split_order: list[str],
        dtype: str = "fp32",
        device_slowdown: float = 8.0,
        tail_speedup: float = 20.0,
        include_q2_overhead: bool = True,
        enable_runtime_sf: bool = False,
        sf_beta: float = 0.10,
        enable_server_sf: bool = False,
        server_sf_beta: float = 0.50,
        bw_floor_mbps: float = 0.05,
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        if dtype not in S.DTYPE_BYTES:
            raise ValueError(f"Unsupported dtype '{dtype}'. Expected one of {list(S.DTYPE_BYTES)}")
        self.model_name = model_name
        self.channels_last = channels_last
        self.entries = entries
        self.split_order = list(split_order)
        self.dtype = dtype
        self.device_slowdown = max(float(device_slowdown), 1e-9)
        self.tail_speedup = max(float(tail_speedup), 1e-9)
        self.include_q2_overhead = include_q2_overhead
        self.enable_runtime_sf = enable_runtime_sf
        self.sf_beta = sf_beta
        self.enable_server_sf = enable_server_sf
        self.server_sf_beta = server_sf_beta
        self.bw_floor_mbps = bw_floor_mbps
        self.metadata = metadata or {}

        # Runtime device & server scaling factors (SPINN Sec. 3.4); both start neutral at 1.0.
        self.runtime_sf: float = 1.0
        self.server_sf: float = 1.0

        # Precompute per-split wire bytes for the active dtype for O(1) lookup.
        self._wire_bytes: dict[str, int] = {}
        dtype_b = S.DTYPE_BYTES[self.dtype]
        for sp in self.split_order:
            e = self.entries[sp]
            if sp == "all_local":
                self._wire_bytes[sp] = 0
            else:
                tensor_b = e.raw_numel * dtype_b
                hdr_b = e.header_overhead_bytes if self.include_q2_overhead else 0
                self._wire_bytes[sp] = tensor_b + hdr_b

        # Precompute lightest non-local split point for Clause 5 Forced Sampling probe.
        non_local = [sp for sp in self.split_order if sp != "all_local"]
        self._probe_split: str = min(non_local, key=lambda sp: self._wire_bytes[sp])

    @classmethod
    def from_stage_profile(
        cls,
        model_name: str,
        channels_last: bool = False,
        pretrained: bool = False,
        repeats: int = 20,
        warmup: int = 5,
        threads: int = 4,
        q2_overrides: Optional[dict[str, dict[str, float]]] = None,
        dtype: str = "fp32",
        device_slowdown: float = 8.0,
        tail_speedup: float = 20.0,
        include_q2_overhead: bool = True,
        enable_runtime_sf: bool = False,
        enable_server_sf: bool = False,
        server_sf_beta: float = 0.50,
    ) -> "CostModel":
        """Build a monotonic `CostModel` directly from `starter/splitlib.profile_stages()`.

        Optionally merges Q2 live measurements (`tx_bytes`, `ser_ms`, `deser_ms`) per split.
        """
        import torch

        if threads:
            torch.set_num_threads(threads)
        stage_names, mods = S.build_model(model_name, pretrained=pretrained, channels_last=channels_last)
        S.set_split_index(stage_names)
        stage_s, _shapes, numels, in_numel, spread = S.profile_stages(
            mods, repeats=repeats, warmup=warmup, channels_last=channels_last
        )
        points = S.split_points(stage_names)
        entries: dict[str, SplitProfileEntry] = {}
        n_stages = len(stage_s)
        total_ms = sum(stage_s) * 1000.0

        for sp in points:
            if sp == "all_local":
                raw_numel = 0
                raw_fp32 = 0
                dev_ms = total_ms
                rem_ms = 0.0
            elif sp == "input":
                raw_numel = in_numel
                raw_fp32 = S.payload_bytes(in_numel, "fp32")
                dev_ms = 0.0
                rem_ms = total_ms
            else:
                k = S.SPLIT_INDEX[sp]
                raw_numel = numels[k]
                raw_fp32 = S.payload_bytes(numels[k], "fp32")
                dev_ms = sum(stage_s[: k + 1]) * 1000.0
                rem_ms = sum(stage_s[k + 1 : n_stages]) * 1000.0

            ov = (q2_overrides or {}).get(sp, {})
            if sp == "all_local":
                tx_b = 0
                ser_ms = 0.0
                deser_ms = 0.0
            else:
                tx_b = int(ov.get("tx_bytes", raw_fp32 + DEFAULT_WIRE_HEADER_BYTES))
                ser_ms = float(ov.get("ser_ms", 0.0))
                deser_ms = float(ov.get("deser_ms", 0.0))

            entries[sp] = SplitProfileEntry(
                split_point=sp,
                raw_numel=raw_numel,
                raw_fp32_bytes=raw_fp32,
                tx_bytes_fp32=tx_b,
                dev_ms_1x=dev_ms,
                remote_ms_1x=rem_ms,
                ser_ms=ser_ms,
                deser_ms=deser_ms,
            )

        jitter_ratios = {
            name: round(mx / max(mn, 1e-9), 3)
            for name, (mn, _med, mx) in zip(stage_names, spread)
        }
        meta = {
            "source": "splitlib.profile_stages",
            "threads": threads,
            "repeats": repeats,
            "has_q2_overrides": q2_overrides is not None,
            "stage_jitter_max_over_min": jitter_ratios,
        }
        return cls(
            model_name=model_name,
            channels_last=channels_last,
            entries=entries,
            split_order=points,
            dtype=dtype,
            device_slowdown=device_slowdown,
            tail_speedup=tail_speedup,
            include_q2_overhead=include_q2_overhead,
            enable_runtime_sf=enable_runtime_sf,
            enable_server_sf=enable_server_sf,
            server_sf_beta=server_sf_beta,
            metadata=meta,
        )

    def with_scenario(
        self,
        device_slowdown: Optional[float] = None,
        tail_speedup: Optional[float] = None,
        dtype: Optional[str] = None,
        include_q2_overhead: Optional[bool] = None,
        enable_runtime_sf: Optional[bool] = None,
        enable_server_sf: Optional[bool] = None,
    ) -> "CostModel":
        """Return a shallow-cloned `CostModel` with updated scenario knobs."""
        return CostModel(
            model_name=self.model_name,
            channels_last=self.channels_last,
            entries=self.entries,
            split_order=self.split_order,
            dtype=self.dtype if dtype is None else dtype,
            device_slowdown=self.device_slowdown if device_slowdown is None else device_slowdown,
            tail_speedup=self.tail_speedup if tail_speedup is None else tail_speedup,
            include_q2_overhead=self.include_q2_overhead if include_q2_overhead is None else include_q2_overhead,
            enable_runtime_sf=self.enable_runtime_sf if enable_runtime_sf is None else enable_runtime_sf,
            sf_beta=self.sf_beta,
            enable_server_sf=self.enable_server_sf if enable_server_sf is None else enable_server_sf,
            server_sf_beta=self.server_sf_beta,
            bw_floor_mbps=self.bw_floor_mbps,
            metadata=dict(self.metadata),
        )

    def reset_runtime_state(self) -> None:
        """Reset online runtime scaling factors (`runtime_sf`, `server_sf`) at trace start."""
        self.runtime_sf = 1.0
        self.server_sf = 1.0

    def update_runtime_sf(self, split_point: str, measured_dev_s: float) -> float:
        """Update SPINN-style device scaling factor `SF = T_dev_real / T_dev_base`."""
        if not self.enable_runtime_sf:
            return self.runtime_sf
        base_dev_s = (self.entries[split_point].dev_ms_1x * self.device_slowdown) / 1000.0
        if base_dev_s <= 1e-3 or measured_dev_s <= 0.0:
            return self.runtime_sf
        ratio = max(0.5, min(3.0, measured_dev_s / base_dev_s))
        self.runtime_sf = (1.0 - self.sf_beta) * self.runtime_sf + self.sf_beta * ratio
        return self.runtime_sf

    def update_server_sf(
        self,
        split_point: str,
        measured_remote_s: float,
        snap: bool = False,
    ) -> float:
        """Update SPINN-style white-box edge server scaling factor `server_sf = T_rem_real / T_rem_base`.

        Used exclusively by `Priority-1+ (SPINN Server-Load Scaling)` on the Extended
        Dynamic Edge Contention track when server-side `compute_s` telemetry is available.
        """
        if not self.enable_server_sf or split_point == "all_local":
            return self.server_sf
        base_rem_s = (self.entries[split_point].remote_ms_1x / self.tail_speedup) / 1000.0
        if base_rem_s <= 1e-7 or measured_remote_s <= 0.0:
            return self.server_sf
        ratio = max(0.25, min(200.0, measured_remote_s / base_rem_s))
        if snap:
            self.server_sf = ratio
        else:
            self.server_sf = (1.0 - self.server_sf_beta) * self.server_sf + self.server_sf_beta * ratio
        return self.server_sf

    def wire_bytes(self, split_point: str) -> int:
        """Return payload size on the wire (bytes) for the active dtype."""
        return self._wire_bytes[split_point]

    def probe_split(self) -> str:
        """Return the minimum-payload non-local split point for Clause 5 probing.

        Automatically yields `layer4` for `resnet18` and `features7_13` for `mobilenet_v3_large`.
        """
        return self._probe_split

    def all_local_latency_s(self) -> float:
        """Return predicted end-to-end latency (seconds) for `all_local`."""
        return (self.runtime_sf * self.entries["all_local"].dev_ms_1x * self.device_slowdown) / 1000.0

    def resolve_deadline_ms(
        self,
        deadline_ratio: Optional[float] = 1.0,
        deadline_ms: Optional[float] = None,
    ) -> Optional[float]:
        """Resolve effective SLA deadline (ms) according to Decision 2.

        Priority:
          1. Explicit fixed `deadline_ms` if provided (> 0).
          2. Relative `deadline_ratio * T_all_local_ms` if `deadline_ratio` is provided.
          3. `None` (pure latency minimization without hard SLA filtering).
        """
        if deadline_ms is not None:
            return float(deadline_ms)
        if deadline_ratio is not None:
            return float(deadline_ratio) * (self.all_local_latency_s() * 1000.0)
        return None

    def breakdown_s(
        self,
        split_point: str,
        bw_mbps: float,
        rtt_ms: float,
        tail_speedup_override: Optional[float] = None,
    ) -> dict[str, float]:
        """Return component-wise predicted latency breakdown in seconds."""
        e = self.entries[split_point]
        dev_s = (self.runtime_sf * e.dev_ms_1x * self.device_slowdown) / 1000.0
        if split_point == "all_local":
            return {
                "dev_s": dev_s,
                "ser_s": 0.0,
                "transfer_s": 0.0,
                "rtt_s": 0.0,
                "deser_s": 0.0,
                "remote_s": 0.0,
                "total_s": dev_s,
            }
        nb = self._wire_bytes[split_point]
        bw_eff = max(float(bw_mbps), self.bw_floor_mbps)
        transfer_s = (nb * 8.0) / (bw_eff * 1e6)
        rtt_s = max(float(rtt_ms), 0.0) / 1000.0
        ser_s = (e.ser_ms / 1000.0) if self.include_q2_overhead else 0.0
        deser_s = (e.deser_ms / 1000.0) if self.include_q2_overhead else 0.0
        ts_eff = max(float(tail_speedup_override), 1e-9) if tail_speedup_override is not None else self.tail_speedup
        sf_rem = 1.0 if tail_speedup_override is not None else self.server_sf
        remote_s = (sf_rem * e.remote_ms_1x / ts_eff) / 1000.0
        total_s = dev_s + ser_s + transfer_s + rtt_s + deser_s + remote_s
        return {
            "dev_s": dev_s,
            "ser_s": ser_s,
            "transfer_s": transfer_s,
            "rtt_s": rtt_s,
            "deser_s": deser_s,
            "remote_s": remote_s,
            "total_s": total_s,
        }

    def predict(
        self,
        split_point: str,
        bw_mbps: float,
        rtt_ms: float,
        tail_speedup_override: Optional[float] = None,
    ) -> float:
        """Predict end-to-end latency in seconds for a single split point."""
        e = self.entries[split_point]
        dev_s = (self.runtime_sf * e.dev_ms_1x * self.device_slowdown) / 1000.0
        if split_point == "all_local":
            return dev_s
        nb = self._wire_bytes[split_point]
        bw_eff = max(float(bw_mbps), self.bw_floor_mbps)
        link_s = (nb * 8.0) / (bw_eff * 1e6) + max(float(rtt_ms), 0.0) / 1000.0
        q2_s = ((e.ser_ms + e.deser_ms) / 1000.0) if self.include_q2_overhead else 0.0
        ts_eff = max(float(tail_speedup_override), 1e-9) if tail_speedup_override is not None else self.tail_speedup
        sf_rem = 1.0 if tail_speedup_override is not None else self.server_sf
        rem_s = (sf_rem * e.remote_ms_1x / ts_eff) / 1000.0
        return dev_s + q2_s + link_s + rem_s

    def predict_all(
        self,
        bw_mbps: float,
        rtt_ms: float,
        tail_speedup_override: Optional[float] = None,
    ) -> dict[str, float]:
        """Predict end-to-end latency (seconds) for all candidate split points."""
        return {sp: self.predict(sp, bw_mbps, rtt_ms, tail_speedup_override) for sp in self.split_order}

    def optimal_split(
        self,
        bw_mbps: float,
        rtt_ms: float,
        tail_speedup_override: Optional[float] = None,
    ) -> tuple[str, float]:
        """Return `(best_split, min_latency_s)` at `(bw_mbps, rtt_ms)`."""
        preds = self.predict_all(bw_mbps, rtt_ms, tail_speedup_override)
        best_sp = min(preds, key=lambda sp: preds[sp])
        return best_sp, preds[best_sp]

    def crossover_bw_mbps(self, rtt_ms: float = 20.0) -> Optional[float]:
        """Compute the exact analytical minimum bandwidth (Mbps) where any offload beats `all_local`.

        Returns `None` if no offload split can ever beat `all_local` at the given `rtt_ms`
        (e.g., on 1x/1x live machine where local compute is already faster than RTT + tail).
        """
        t_local = self.all_local_latency_s()
        rtt_s = max(float(rtt_ms), 0.0) / 1000.0
        best_crossover: Optional[float] = None
        for sp in self.split_order:
            if sp == "all_local":
                continue
            e = self.entries[sp]
            dev_s = (self.runtime_sf * e.dev_ms_1x * self.device_slowdown) / 1000.0
            q2_s = ((e.ser_ms + e.deser_ms) / 1000.0) if self.include_q2_overhead else 0.0
            rem_s = (self.server_sf * e.remote_ms_1x / self.tail_speedup) / 1000.0
            budget_s = t_local - (dev_s + q2_s + rtt_s + rem_s)
            if budget_s <= 1e-9:
                continue
            bw_req = (self._wire_bytes[sp] * 8.0) / (budget_s * 1e6)
            if best_crossover is None or bw_req < best_crossover:
                best_crossover = bw_req
        return best_crossover

    def save_json(self, path: str | Path) -> None:
        """Persist profile constants (`1x` timings + Q2 overheads) to a JSON file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_name": self.model_name,
            "channels_last": self.channels_last,
            "split_order": self.split_order,
            "entries": {sp: asdict(self.entries[sp]) for sp in self.split_order},
            "metadata": self.metadata,
        }
        with p.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load_json(
        cls,
        path: str | Path,
        dtype: str = "fp32",
        device_slowdown: float = 8.0,
        tail_speedup: float = 20.0,
        include_q2_overhead: bool = True,
        enable_runtime_sf: bool = False,
        enable_server_sf: bool = False,
        server_sf_beta: float = 0.50,
    ) -> "CostModel":
        """Load a previously saved hardware + Q2 calibration profile from JSON."""
        with Path(path).open("r", encoding="utf-8") as f:
            data = json.load(f)
        entries = {
            sp: SplitProfileEntry(**entry_dict)
            for sp, entry_dict in data["entries"].items()
        }
        return cls(
            model_name=data["model_name"],
            channels_last=bool(data["channels_last"]),
            entries=entries,
            split_order=list(data["split_order"]),
            dtype=dtype,
            device_slowdown=device_slowdown,
            tail_speedup=tail_speedup,
            include_q2_overhead=include_q2_overhead,
            enable_runtime_sf=enable_runtime_sf,
            enable_server_sf=enable_server_sf,
            server_sf_beta=server_sf_beta,
            metadata=data.get("metadata", {}),
        )
