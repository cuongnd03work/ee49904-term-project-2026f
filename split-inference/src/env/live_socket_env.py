"""Backend B: Live Two-Process TCP Execution Environment (`LiveSocketEnv`).

Drives unmodified `starter/split_serve.py --role server` over a persistent loopback TCP
socket, running real PyTorch head/tail inference, real `torch.save`/`torch.load` tensor
serialization, and userspace bandwidth pacing per step.

Key upgrades over `src/teammate_ref/run_trace_eval.py::LiveClientSession`:
  1. Per-step `rtt_ms` read dynamically from `TraceData` (supports `S4`, `S6a`, `Beyond 5G`).
  2. Strict TCP framing safety invariant (Clause 5): enforces `sock.settimeout(timeout_s)`,
     closes any desynchronized socket on timeout/ConnectionError, and reconnects lazily
     on the next offloaded request (`starter/split_serve.py` keeps model cache warm across
     client reconnects).
  3. Dedicated `measure_q2_overheads()` helper measuring exact live `(tx_bytes, ser_ms,
     deser_ms)` for merging into monotonic `CostModel`.
"""

from __future__ import annotations

import io
import os
import pickle
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_DIR = REPO_ROOT / "starter"
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

import splitlib as S  # noqa: E402
from split_serve import PACE_CHUNK, _nodelay, _wait_until, recv_msg, send_msg  # noqa: E402

from ..policy.base import StepFeedback
from .base_env import SplitEnv, TraceData


def _send_msg_with_deadline(
    sock: socket.socket,
    payload: bytes,
    bandwidth_mbps: Optional[float],
    deadline_perf: Optional[float],
) -> None:
    """Timeout-aware userspace pacer matching `starter/split_serve.py::send_msg`.

    Enforces `deadline_perf` during pacing intervals so hard socket timeouts abort
    immediately rather than blocking for the entire paced transfer duration.
    """
    if deadline_perf is None:
        send_msg(sock, payload, bandwidth_mbps=bandwidth_mbps)
        return
    if time.perf_counter() >= deadline_perf:
        raise socket.timeout("Timed out before sending request.")
    sock.sendall(struct.pack("!Q", len(payload)))
    if not bandwidth_mbps:
        sock.sendall(payload)
        return
    bytes_per_s = bandwidth_mbps * 1e6 / 8.0
    total_s = len(payload) / bytes_per_s
    n_points = max(1, min(64, int(total_s / 0.005)))
    chunk = max(PACE_CHUNK, (len(payload) + n_points - 1) // n_points)
    t0 = time.perf_counter()
    sent = 0
    while sent < len(payload):
        end = min(sent + chunk, len(payload))
        target_t = t0 + end / bytes_per_s
        if target_t > deadline_perf:
            # Wait only until the hard deadline, then raise timeout cleanly.
            _wait_until(deadline_perf)
            raise socket.timeout("Hard timeout triggered during paced upload.")
        _wait_until(target_t)
        sock.sendall(payload[sent:end])
        sent = end


class LiveSocketEnv(SplitEnv):
    """Real two-process client-server split inference harness via `starter/split_serve.py`."""

    env_name = "live"

    def __init__(
        self,
        model_name: str,
        channels_last: bool = False,
        pretrained: bool = False,
        host: str = "127.0.0.1",
        port: int = 8473,
        threads: int = 4,
        manage_server: bool = True,
        emulate_device_slowdown: float = 1.0,
    ) -> None:
        """Initialize LiveSocketEnv.

        Args:
            model_name: Model key registered in `starter/splitlib.py`.
            channels_last: Use NHWC (`torch.channels_last`) memory layout when True.
            pretrained: Load torchvision pretrained weights when True.
            host: Server bind/connect host (default loopback).
            port: TCP port for `split_serve.py`.
            threads: PyTorch & BLAS thread cap for both client and server processes.
            manage_server: Automatically spawn/terminate `starter/split_serve.py --role server`.
            emulate_device_slowdown: Keep `1.0` for true physical `1x/1x` measurements.
                Values `> 1.0` are strictly for Workshop Demo emulation (explicitly labeled
                non-physical in reports).
        """
        import torch

        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.model_name = model_name
        self.channels_last = bool(channels_last)
        self.pretrained = bool(pretrained)
        self.host = host
        self.port = int(port)
        self.threads = int(threads)
        self.manage_server = bool(manage_server)
        self.emulate_device_slowdown = max(1.0, float(emulate_device_slowdown))

        self.stage_names, mods = S.build_model(model_name, pretrained=pretrained, channels_last=channels_last)
        S.set_split_index(self.stage_names)
        self.mods = list(mods)
        self.points = S.split_points(self.stage_names)

        self.x = torch.randn(*S.INPUT_SHAPE)
        if channels_last:
            self.x = self.x.to(memory_format=torch.channels_last)

        self._srv_proc: Optional[subprocess.Popen] = None
        self._sock: Optional[socket.socket] = None
        self._need_reconnect: bool = False
        self._trace: Optional[TraceData] = None

    def _spawn_server(self) -> None:
        """Spawn the unmodified `starter/split_serve.py --role server` subprocess."""
        env = dict(os.environ)
        if self.threads:
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                env[k] = str(self.threads)
        serve_script = str(STARTER_DIR / "split_serve.py")
        self._srv_proc = subprocess.Popen(
            [
                sys.executable,
                serve_script,
                "--role",
                "server",
                "--host",
                self.host,
                "--port",
                str(self.port),
                "--threads",
                str(self.threads),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            env=env,
        )

    def start(self) -> None:
        """Spawn the background `starter/split_serve.py` server (if managed) and connect TCP."""
        if self.manage_server and (self._srv_proc is None or self._srv_proc.poll() is not None):
            self._spawn_server()

        self._connect_socket(retries=60, retry_delay_s=0.15)
        # Run one silent warmup request so the server caches the model before timed steps.
        self._warmup()

    def _connect_socket(self, retries: int = 80, retry_delay_s: float = 0.1) -> None:
        self._drop_socket(send_bye=False)
        # Unmodified `starter/split_serve.py` may exit asynchronously on BrokenPipeError
        # 20-100 ms after a client aborts mid-response. Check process liveness inside the
        # retry loop (not only before it) so late exits trigger automatic respawn cleanly.
        respawned = False
        if self.manage_server and (self._srv_proc is None or self._srv_proc.poll() is not None):
            self._spawn_server()
            respawned = True
            retries = max(retries, 80)

        last_err: Optional[Exception] = None
        for attempt in range(retries):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                sock.connect((self.host, self.port))
                _nodelay(sock)
                self._sock = sock
                self._need_reconnect = False
                return
            except OSError as exc:
                sock.close()
                last_err = exc
                if self.manage_server and (
                    self._srv_proc is None or self._srv_proc.poll() is not None
                ):
                    self._spawn_server()
                    respawned = True
                elif self.manage_server and not respawned and attempt >= 15:
                    # Server process is wedged after a partial read; recycle it cleanly.
                    try:
                        self._srv_proc.terminate()
                        self._srv_proc.wait(timeout=2)
                    except Exception:
                        try:
                            self._srv_proc.kill()
                        except Exception:
                            pass
                    self._spawn_server()
                    respawned = True
                time.sleep(retry_delay_s)
        raise RuntimeError(f"Failed to connect to split_serve.py on {self.host}:{self.port}: {last_err}")

    def _drop_socket(self, send_bye: bool = True) -> None:
        if self._sock is not None:
            if send_bye:
                try:
                    self._sock.settimeout(1.0)
                    send_msg(self._sock, pickle.dumps({"op": "bye"}))
                except OSError:
                    pass
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def _warmup(self) -> None:
        """Warm up both local head/full execution and remote server model cache."""
        with self.torch.no_grad():
            h = self.x
            for mod in self.mods:
                h = mod(h)
        # Warm up remote server with lightest non-local split (`layer4` or `features7_13`).
        probe_sp = self.points[-2]
        self.execute_raw(probe_sp, bw_mbps=50.0, rtt_ms=0.0, step_idx=-1, timeout_s=15.0)

    def close(self) -> None:
        """Gracefully close client TCP socket and terminate managed server process."""
        self._drop_socket(send_bye=True)
        if self._srv_proc is not None:
            self._srv_proc.terminate()
            try:
                self._srv_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._srv_proc.kill()
            self._srv_proc = None

    def __enter__(self) -> "LiveSocketEnv":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def reset(self, trace: TraceData) -> None:
        if self._sock is None and not self._need_reconnect:
            self.start()
        self._trace = trace

    def execute_raw(
        self,
        split_point: str,
        bw_mbps: float,
        rtt_ms: float,
        step_idx: int = 0,
        timeout_s: Optional[float] = None,
    ) -> StepFeedback:
        """Execute a single live split inference step at `(bw_mbps, rtt_ms)`."""
        torch = self.torch
        if split_point == "all_local":
            t0 = time.perf_counter()
            with torch.no_grad():
                h = self.x
                for mod in self.mods:
                    h = mod(h)
            t_dev = time.perf_counter() - t0
            if self.emulate_device_slowdown > 1.0:
                extra = (self.emulate_device_slowdown - 1.0) * t_dev
                time.sleep(extra)
                t_dev = time.perf_counter() - t0
            return StepFeedback(
                step_idx=step_idx,
                split_point=split_point,
                nbytes_sent=0,
                t_dev_s=t_dev,
                t_ser_s=0.0,
                t_wire_s=0.0,
                t_deser_s=0.0,
                t_remote_s=0.0,
                t_rtt_s=0.0,
                t_e2e_s=t_dev,
                timed_out=False,
                reconnected=False,
            )

        reconnected = False
        if self._sock is None or self._need_reconnect:
            self._connect_socket(retries=80, retry_delay_s=0.1)
            reconnected = True

        k = -1 if split_point == "input" else S.SPLIT_INDEX[split_point]
        t_start = time.perf_counter()

        # Device-side head execution.
        with torch.no_grad():
            h = self.x
            for mod in self.mods[: k + 1]:
                h = mod(h)
        t_dev_end = time.perf_counter()
        if self.emulate_device_slowdown > 1.0 and k >= 0:
            extra = (self.emulate_device_slowdown - 1.0) * (t_dev_end - t_start)
            time.sleep(extra)
            t_dev_end = time.perf_counter()

        # Client-side tensor serialization (exact match to starter/split_serve.py).
        buf = io.BytesIO()
        torch.save(h.contiguous(), buf)
        payload = buf.getvalue()
        t_ser_end = time.perf_counter()

        req_bytes = pickle.dumps(
            {
                "model": self.model_name,
                "pretrained": self.pretrained,
                "channels_last": self.channels_last,
                "start_index": k + 1,
                "tensor": payload,
                "rtt_ms": float(rtt_ms),
            }
        )

        # Transfer + remote execution + response with TCP framing safety on timeout.
        assert self._sock is not None
        deadline_perf = (time.perf_counter() + float(timeout_s)) if timeout_s is not None else None
        self._sock.settimeout(timeout_s)
        try:
            _send_msg_with_deadline(self._sock, req_bytes, float(bw_mbps), deadline_perf)
            if deadline_perf is not None:
                rem_t = deadline_perf - time.perf_counter()
                if rem_t <= 0.0:
                    raise socket.timeout("Hard timeout expired before response.")
                self._sock.settimeout(rem_t)
            resp = pickle.loads(recv_msg(self._sock))
            t_end = time.perf_counter()
        except (socket.timeout, TimeoutError, ConnectionError, OSError):
            t_end = time.perf_counter()
            # TCP stream framing may now be desynchronized; close and lazily reconnect later.
            self._drop_socket(send_bye=False)
            self._need_reconnect = True
            t_dev_s = t_dev_end - t_start
            t_ser_s = t_ser_end - t_dev_end
            t_wire_s = t_end - t_ser_end
            return StepFeedback(
                step_idx=step_idx,
                split_point=split_point,
                nbytes_sent=len(req_bytes),
                t_dev_s=t_dev_s,
                t_ser_s=t_ser_s,
                t_wire_s=t_wire_s,
                t_deser_s=0.0,
                t_remote_s=0.0,
                t_rtt_s=0.0,
                t_e2e_s=t_end - t_start,
                timed_out=True,
                reconnected=reconnected,
            )

        t_dev_s = t_dev_end - t_start
        t_ser_s = t_ser_end - t_dev_end
        t_wire_s = t_end - t_ser_end
        return StepFeedback(
            step_idx=step_idx,
            split_point=split_point,
            nbytes_sent=len(req_bytes),
            t_dev_s=t_dev_s,
            t_ser_s=t_ser_s,
            t_wire_s=t_wire_s,
            t_deser_s=float(resp.get("deser_s", 0.0)),
            t_remote_s=float(resp.get("compute_s", 0.0)),
            t_rtt_s=float(resp.get("rtt_actual_s", rtt_ms / 1000.0)),
            t_e2e_s=t_end - t_start,
            timed_out=False,
            reconnected=reconnected,
        )

    def step(
        self,
        step_idx: int,
        split_point: str,
        timeout_s: Optional[float] = None,
    ) -> StepFeedback:
        if self._trace is None:
            raise RuntimeError("LiveSocketEnv must be reset(trace) before step().")
        tr = self._trace.steps[step_idx]
        return self.execute_raw(
            split_point=split_point,
            bw_mbps=tr.bw_mbps,
            rtt_ms=tr.rtt_ms,
            step_idx=step_idx,
            timeout_s=timeout_s,
        )

    def measure_q2_overheads(self, repeats: int = 10, bw_mbps: float = 50.0) -> dict[str, dict[str, float]]:
        """Measure median live Q2 overheads (`tx_bytes`, `ser_ms`, `deser_ms`) for every split."""
        if self._sock is None:
            self.start()
        results: dict[str, dict[str, float]] = {}
        for sp in self.points:
            if sp == "all_local":
                results[sp] = {"tx_bytes": 0, "ser_ms": 0.0, "deser_ms": 0.0}
                continue
            samples: list[StepFeedback] = []
            for i in range(repeats + 1):
                fb = self.execute_raw(sp, bw_mbps=bw_mbps, rtt_ms=0.0, step_idx=i, timeout_s=15.0)
                if i > 0 and not fb.timed_out:
                    samples.append(fb)
            if not samples:
                raise RuntimeError(f"Q2 live overhead measurement failed for split '{sp}'.")
            mid = len(samples) // 2
            results[sp] = {
                "tx_bytes": samples[0].nbytes_sent,
                "ser_ms": sorted(s.t_ser_s * 1000.0 for s in samples)[mid],
                "deser_ms": sorted(s.t_deser_s * 1000.0 for s in samples)[mid],
            }
        return results
