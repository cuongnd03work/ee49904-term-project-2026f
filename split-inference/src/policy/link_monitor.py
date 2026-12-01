"""Block 2: Passive Link Telemetry Extractor (`LinkMonitor`).

Provenance:
  - Passive bandwidth extraction from real offload transfers follows SPINN
    (Laskaridis et al., MobiCom 2020, Sec. 3.4) and `starter/split_serve.py` (lines 271-279).
  - Team invariant: `all_local` steps (`nbytes_sent == 0`) are strictly skipped so zero-byte
    steps never corrupt BOCPD or EMA statistics, and degenerate/timed-out transfers are
    cleanly isolated before reaching the estimator.
"""

from __future__ import annotations

from .base import LinkObservation, StepFeedback


class LinkMonitor:
    """Strictly causal extractor mapping `StepFeedback` -> `LinkObservation`."""

    def __init__(
        self,
        bw_min_clip_mbps: float = 0.05,
        bw_max_clip_mbps: float = 500.0,
        min_transfer_s: float = 1e-6,
    ) -> None:
        self.bw_min_clip_mbps = float(bw_min_clip_mbps)
        self.bw_max_clip_mbps = float(bw_max_clip_mbps)
        self.min_transfer_s = float(min_transfer_s)

    def extract(self, feedback: StepFeedback) -> LinkObservation:
        """Infer passive effective bandwidth and RTT purely from measured execution timings."""
        if feedback.split_point == "all_local" or feedback.nbytes_sent <= 0:
            return LinkObservation(
                valid=False,
                bw_obs_mbps=None,
                rtt_obs_ms=None,
                transfer_s=0.0,
                reason="all_local_skip",
            )

        if feedback.timed_out:
            return LinkObservation(
                valid=False,
                bw_obs_mbps=None,
                rtt_obs_ms=None,
                transfer_s=max(0.0, feedback.t_wire_s),
                reason="timeout",
            )

        transfer_s = (
            feedback.t_wire_s
            - feedback.t_rtt_s
            - feedback.t_deser_s
            - feedback.t_remote_s
        )
        if transfer_s <= self.min_transfer_s:
            return LinkObservation(
                valid=False,
                bw_obs_mbps=None,
                rtt_obs_ms=max(0.0, feedback.t_rtt_s * 1000.0),
                transfer_s=max(0.0, transfer_s),
                reason="degenerate_transfer",
            )

        raw_bw_mbps = (feedback.nbytes_sent * 8.0) / (transfer_s * 1e6)
        bw_obs = max(self.bw_min_clip_mbps, min(self.bw_max_clip_mbps, raw_bw_mbps))
        rtt_obs = max(0.0, feedback.t_rtt_s * 1000.0)
        return LinkObservation(
            valid=True,
            bw_obs_mbps=bw_obs,
            rtt_obs_ms=rtt_obs,
            transfer_s=transfer_s,
            reason="ok",
        )
