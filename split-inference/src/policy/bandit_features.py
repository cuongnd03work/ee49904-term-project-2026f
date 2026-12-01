"""Block 1 of Priority 2 (ANS): Static Partition Context & Front-End Feature Builder.

Provenance:
  - Contextualizing each DNN partition by back-end MAC counts, layer counts, and
    intermediate tensor payload size follows Autodidactic Neurosurgeon (Zhang et al.,
    MobiCom 2021, Sec. 2.2 & `external_ref/ANS/muLinUCB.py` lines 3-27).
  - Team refinements:
      1. Automatic PyTorch forward-hook MAC/layer inspection for any model in
         `starter/splitlib.py` (`resnet18`, `mobilenet_v3_large`, `resnet50`) with
         in-memory caching (zero manual hard-coding of VGG16 tables).
      2. Strict per-dimension normalization to `[0, 1]` avoiding the 5e9 condition-number
         explosion observed in raw `muLinUCB.py` (`1.5e10` MACs vs `3` FC layers).
      3. Explicit intercept feature `1.0` for non-local splits so the linear bandit can
         learn constant or time-varying RTT + dispatch overhead online.
      4. Compact 4-D physical feature vector supporting both `tail_proxy="flops"`
         (100% static graph MACs) and `tail_proxy="device_stage_ratio"` (relative stage
         weight from device-side profiling — still 0% edge profiling, while capturing
         memory-bound depthwise convolutions in MobileNetV3-Large).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .cost_model import CostModel

REPO_ROOT = Path(__file__).resolve().parents[2]
STARTER_DIR = REPO_ROOT / "starter"
if str(STARTER_DIR) not in sys.path:
    sys.path.insert(0, str(STARTER_DIR))

import splitlib as S  # noqa: E402

_ACTIVATION_TYPES = (
    nn.ReLU,
    nn.ReLU6,
    nn.Hardswish,
    nn.Hardsigmoid,
    nn.SiLU,
    nn.GELU,
    nn.LeakyReLU,
    nn.Sigmoid,
)

# Cache static per-stage graph metrics per model name so repeated sweeps pay 0 hook cost.
_STAGE_GRAPH_CACHE: dict[str, list[dict[str, float]]] = {}


@dataclass
class BanditContextTable:
    """Immutable feature matrix and device front-end latencies for all candidate cuts."""

    model_name: str
    split_order: list[str]
    dim: int
    feature_mode: str
    tail_proxy: str
    front_delay_s: dict[str, float]
    features: dict[str, np.ndarray]  # split_point -> float64 vector of shape (dim,)
    c_x: float  # max_p ||x_p||_2
    probe_split: str  # Lightest non-local split point (layer4 / features7_13)
    safe_probe_splits: list[str]  # Non-local cuts with wire_bytes <= 0.5 * max_bytes


def inspect_model_stage_stats(model_name: str) -> list[dict[str, float]]:
    """Compute exact per-stage Conv/FC/Activation MACs and layer counts via forward hooks.

    Requires zero edge-server profiling; depends solely on static PyTorch module topology
    at `starter/splitlib.INPUT_SHAPE`.
    """
    if model_name in _STAGE_GRAPH_CACHE:
        return _STAGE_GRAPH_CACHE[model_name]

    _stage_names, mods = S.build_model(model_name, pretrained=False, channels_last=False)
    x = torch.zeros(*S.INPUT_SHAPE)
    stage_stats: list[dict[str, float]] = []

    with torch.no_grad():
        h = x
        for mod in mods:
            counts = {
                "mac_conv": 0.0,
                "mac_fc": 0.0,
                "mac_act": 0.0,
                "n_conv": 0.0,
                "n_fc": 0.0,
                "n_act": 0.0,
            }
            hooks = []

            def _make_hook(acc: dict[str, float]):
                def _hook(layer: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
                    if isinstance(layer, nn.Conv2d) and isinstance(out, torch.Tensor):
                        _, c_out, h_out, w_out = out.shape
                        k_h, k_w = layer.kernel_size
                        c_in_per_group = layer.in_channels / max(layer.groups, 1)
                        acc["mac_conv"] += float(h_out * w_out * c_out * c_in_per_group * k_h * k_w)
                        acc["n_conv"] += 1.0
                    elif isinstance(layer, nn.Linear):
                        acc["mac_fc"] += float(layer.in_features * layer.out_features)
                        acc["n_fc"] += 1.0
                    elif isinstance(layer, _ACTIVATION_TYPES) and isinstance(out, torch.Tensor):
                        acc["mac_act"] += float(out.numel())
                        acc["n_act"] += 1.0

                return _hook

            for sub in mod.modules():
                if isinstance(sub, (nn.Conv2d, nn.Linear) + _ACTIVATION_TYPES):
                    hooks.append(sub.register_forward_hook(_make_hook(counts)))

            h = mod(h)
            for hk in hooks:
                hk.remove()
            stage_stats.append(counts)

    _STAGE_GRAPH_CACHE[model_name] = stage_stats
    return stage_stats


def build_bandit_context(
    cost_model: CostModel,
    feature_mode: str = "compact_4d",
    tail_proxy: str = "flops",
    include_intercept: bool = True,
) -> BanditContextTable:
    """Build normalized contextual bandit feature vectors with strictly zero edge profiling.

    Only reads device-side front-end compute (`dev_ms_1x * device_slowdown`) and static
    wire payload size (`wire_bytes`) from `cost_model`; never touches `remote_ms_1x` or
    `tail_speedup`.
    """
    stage_stats = inspect_model_stage_stats(cost_model.model_name)
    n_stages = len(stage_stats)
    split_order = list(cost_model.split_order)

    # Device-only front-end latencies d_f(p) in seconds.
    front_delay_s = {
        sp: (cost_model.entries[sp].dev_ms_1x * cost_model.device_slowdown) / 1000.0
        for sp in split_order
    }
    total_dev_s = max(front_delay_s["all_local"], 1e-9)

    # Suffix aggregation over back-end stages for every split point.
    suffix: dict[str, dict[str, float]] = {}
    for idx, sp in enumerate(split_order):
        if sp == "all_local":
            start_stage = n_stages
        elif sp == "input":
            start_stage = 0
        else:
            # split_order is ["input", stage_0, ..., stage_{N-2}, "all_local"]
            start_stage = idx  # stage index k = idx - 1, so back-end starts at k + 1 = idx
        acc = {
            "mac_conv": 0.0,
            "mac_fc": 0.0,
            "mac_act": 0.0,
            "n_conv": 0.0,
            "n_fc": 0.0,
            "n_act": 0.0,
            "n_stages": float(max(0, n_stages - start_stage)),
        }
        for s_i in range(start_stage, n_stages):
            for key in ("mac_conv", "mac_fc", "mac_act", "n_conv", "n_fc", "n_act"):
                acc[key] += stage_stats[s_i][key]
        acc["mac_total"] = acc["mac_conv"] + acc["mac_fc"] + acc["mac_act"]
        acc["wire_bytes"] = float(cost_model.wire_bytes(sp))
        acc["dev_tail_ratio"] = max(0.0, (total_dev_s - front_delay_s[sp]) / total_dev_s)
        suffix[sp] = acc

    max_bytes = max((suffix[sp]["wire_bytes"] for sp in split_order), default=1.0) or 1.0
    max_mac_total = max((suffix[sp]["mac_total"] for sp in split_order), default=1.0) or 1.0

    features: dict[str, np.ndarray] = {}

    if feature_mode in ("compact_3d", "compact_4d"):
        for sp in split_order:
            if sp == "all_local":
                base_dim = 2 if feature_mode == "compact_3d" else 3
                vec = [0.0] * (base_dim + (1 if include_intercept else 0))
            else:
                if tail_proxy == "device_stage_ratio":
                    tail_feat = suffix[sp]["dev_tail_ratio"]
                elif tail_proxy == "flops":
                    tail_feat = suffix[sp]["mac_total"] / max_mac_total
                else:
                    raise ValueError(
                        f"Unknown tail_proxy '{tail_proxy}'. Expected 'flops' or 'device_stage_ratio'."
                    )
                if feature_mode == "compact_3d":
                    # Exact 3-DoF orthogonal physical basis: [1 (RTT), wire_bytes (1/BW), tail_work (1/edge_speed)].
                    core = [
                        suffix[sp]["wire_bytes"] / max_bytes,
                        tail_feat,
                    ]
                else:
                    core = [
                        suffix[sp]["wire_bytes"] / max_bytes,
                        tail_feat,
                        suffix[sp]["n_stages"] / max(float(n_stages), 1.0),
                    ]
                vec = ([1.0] + core) if include_intercept else core
            features[sp] = np.asarray(vec, dtype=np.float64)

    elif feature_mode == "ans_7d_norm":
        keys_7 = ["mac_conv", "mac_fc", "mac_act", "n_conv", "n_fc", "n_act", "wire_bytes"]
        scales = {
            k: max((suffix[sp][k] for sp in split_order), default=1.0) or 1.0
            for k in keys_7
        }
        for sp in split_order:
            if sp == "all_local":
                dim_n = 8 if include_intercept else 7
                features[sp] = np.zeros(dim_n, dtype=np.float64)
            else:
                core = [suffix[sp][k] / scales[k] for k in keys_7]
                vec = ([1.0] + core) if include_intercept else core
                features[sp] = np.asarray(vec, dtype=np.float64)
    else:
        raise ValueError(
            f"Unknown feature_mode '{feature_mode}'. Expected 'compact_3d', 'compact_4d', or 'ans_7d_norm'."
        )

    dim = int(next(iter(features.values())).shape[0])
    c_x = max(float(np.linalg.norm(v)) for v in features.values())
    safe_probes = [
        sp
        for sp in split_order
        if sp != "all_local" and suffix[sp]["wire_bytes"] <= 0.50 * max_bytes
    ]
    if not safe_probes:
        safe_probes = [cost_model.probe_split()]

    return BanditContextTable(
        model_name=cost_model.model_name,
        split_order=split_order,
        dim=dim,
        feature_mode=feature_mode,
        tail_proxy=tail_proxy,
        front_delay_s=front_delay_s,
        features=features,
        c_x=c_x,
        probe_split=cost_model.probe_split(),
        safe_probe_splits=safe_probes,
    )
