# Copyright 2026 NanoCad lab, UCLA
# https://nanocad.ee.ucla.edu/
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Project 1: Attention/FFN disaggregation (AFD) for RAPID-LLM.

Three roles serve one request batch:

* **P** (prefill) runs the whole prompt pass exactly as RAPID-LLM always did,
  then ships the prompt KV cache to A once (layer by layer).
* **A** (attention) holds the attention weights, the norms, the embedding and
  the output head, plus the whole KV cache. Per layer it runs
  LN1 -> QKV -> attention -> O-proj -> residual.
* **F** (FFN) holds the expert weights and the router. Per layer it runs
  LN2 -> router -> experts -> activation -> residual.

At every layer the hidden state (B x H values) goes A -> F and back. Each
one-way message costs ``alpha + B*H*s / bandwidth``.

Everything here is switched on from the model YAML::

    project_param:
      afd:
        enabled: true
        link_bandwidth: 100e9   # bytes/s, each direction
        link_latency: 5e-6      # s, per message

With no ``afd`` block (or ``enabled: false``) RAPID-LLM's numbers are
untouched. The side-only decode timings are produced inside RAPID-LLM itself
(``TimeCalculationLLMInference._build_decode_transformer_results`` honours
``_afd_side``); this module only holds the config, the transfer cost and the
schedule arithmetic that combines the two sides.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

AFD_SIDES = ("attention", "ffn")


def _as_float(value: Any, default: float) -> float:
    """YAML reads ``100e9`` (no dot) as a string; accept both."""
    if value is None:
        return float(default)
    return float(value)


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


@dataclass(frozen=True)
class AFDConfig:
    """Parsed ``project_param.afd`` block."""

    enabled: bool = False
    link_bandwidth: float = 100e9          # bytes/s per direction (A<->F)
    link_latency: float = 5e-6             # s per message (alpha)
    full_duplex: bool = True               # A->F and F->A use separate directions
    lm_head_on: str = "attention"          # where embedding + output head live
    activation_bytes: Optional[float] = None  # default: model activation precision
    # P -> A prompt-KV hand-off (once per request batch)
    kv_handoff: bool = True
    kv_link_bandwidth: Optional[float] = None  # default: link_bandwidth
    kv_link_latency: Optional[float] = None    # default: link_latency
    # Largest batch each side can hold
    max_batch_search: bool = True
    max_batch_limit: int = 1 << 16
    # Extras ("next level"): realistic overlap and A:F ratios
    microbatches: int = 1                  # ping-pong micro-batches (MegaScale-Infer)
    attention_gpus: int = 1                # A GPUs that share the F pool
    ffn_gpus: int = 1                      # F GPUs (experts split evenly, EP)

    @classmethod
    def from_project_param(cls, project_param: Optional[Mapping[str, Any]]) -> "AFDConfig":
        block = dict((project_param or {}).get("afd") or {})
        if not block:
            return cls(enabled=False)
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(block) - known)
        if unknown:
            raise ValueError(f"Unknown project_param.afd keys: {unknown}. Known: {sorted(known)}")
        lm_head_on = str(block.get("lm_head_on", "attention")).strip().lower()
        if lm_head_on not in AFD_SIDES:
            raise ValueError(f"project_param.afd.lm_head_on must be one of {AFD_SIDES}, got {lm_head_on!r}")
        act = block.get("activation_bytes")
        kv_bw = block.get("kv_link_bandwidth")
        kv_lat = block.get("kv_link_latency")
        cfg = cls(
            enabled=_as_bool(block.get("enabled"), True),
            link_bandwidth=_as_float(block.get("link_bandwidth"), 100e9),
            link_latency=_as_float(block.get("link_latency"), 5e-6),
            full_duplex=_as_bool(block.get("full_duplex"), True),
            lm_head_on=lm_head_on,
            activation_bytes=None if act is None else float(act),
            kv_handoff=_as_bool(block.get("kv_handoff"), True),
            kv_link_bandwidth=None if kv_bw is None else float(kv_bw),
            kv_link_latency=None if kv_lat is None else float(kv_lat),
            max_batch_search=_as_bool(block.get("max_batch_search"), True),
            max_batch_limit=int(block.get("max_batch_limit", 1 << 16)),
            microbatches=int(block.get("microbatches", 1)),
            attention_gpus=int(block.get("attention_gpus", 1)),
            ffn_gpus=int(block.get("ffn_gpus", 1)),
        )
        if cfg.link_bandwidth <= 0 and not math.isinf(cfg.link_bandwidth):
            raise ValueError("project_param.afd.link_bandwidth must be > 0 (use .inf for a free link)")
        if cfg.link_latency < 0:
            raise ValueError("project_param.afd.link_latency must be >= 0")
        if cfg.microbatches < 1 or cfg.attention_gpus < 1 or cfg.ffn_gpus < 1:
            raise ValueError("project_param.afd.microbatches/attention_gpus/ffn_gpus must be >= 1")
        return cfg


# ---------------------------------------------------------------------------
# Transfer cost
# ---------------------------------------------------------------------------

def message_time(num_bytes: float, bandwidth: float, latency: float) -> float:
    """One message: alpha + bytes / bandwidth (bandwidth=inf -> latency only)."""
    if num_bytes <= 0:
        return 0.0
    if math.isinf(bandwidth):
        return float(latency)
    return float(latency) + float(num_bytes) / float(bandwidth)


def hidden_state_bytes(batch_tokens: int, hidden_dim: int, activation_bytes: float) -> float:
    """Bytes of one hidden-state message: B x H values."""
    return float(batch_tokens) * float(hidden_dim) * float(activation_bytes)


def af_transfer_time(cfg: AFDConfig, batch_tokens: int, hidden_dim: int, activation_bytes: float) -> float:
    """t_c: one-way A->F (or F->A) transfer for one layer."""
    return message_time(
        hidden_state_bytes(batch_tokens, hidden_dim, activation_bytes),
        cfg.link_bandwidth,
        cfg.link_latency,
    )


def kv_handoff_time(cfg: AFDConfig, kv_bytes_total: float, num_layers: int) -> float:
    """P -> A prompt KV, sent once as one message per layer."""
    if not cfg.kv_handoff or kv_bytes_total <= 0:
        return 0.0
    bw = cfg.kv_link_bandwidth if cfg.kv_link_bandwidth is not None else cfg.link_bandwidth
    lat = cfg.kv_link_latency if cfg.kv_link_latency is not None else cfg.link_latency
    per_layer = float(kv_bytes_total) / float(max(1, num_layers))
    return float(num_layers) * message_time(per_layer, bw, lat)


# ---------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------

@dataclass
class AFDStep:
    """One decode step (one new token for every sequence), split by role.

    Per-layer quantities are what the course slides call t_A, t_F, t_c.
    ``head_*`` is the output head + embedding time, charged once per step
    on whichever side holds it.
    """

    step_id: int
    context_len: int
    num_layers: int
    t_attn_layer: float
    t_ffn_layer: float
    t_comm: float
    head_attn: float = 0.0
    head_ffn: float = 0.0
    t_full_step: Optional[float] = None    # unmodified RAPID step (reference)
    t_attn_step: Optional[float] = None    # graph-executed attention-only step
    t_ffn_step: Optional[float] = None     # graph-executed FFN-only step
    comm_directions: int = 2               # 2 if full duplex, 1 if half duplex

    # Busy time per step for each resource
    @property
    def busy_attn(self) -> float:
        if self.t_attn_step is not None:
            return self.t_attn_step
        return self.num_layers * self.t_attn_layer + self.head_attn

    @property
    def busy_ffn(self) -> float:
        if self.t_ffn_step is not None:
            return self.t_ffn_step
        return self.num_layers * self.t_ffn_layer + self.head_ffn

    @property
    def busy_link(self) -> float:
        # Each direction carries L messages per step. Half duplex: both share one wire.
        per_direction = self.num_layers * self.t_comm
        return per_direction if self.comm_directions == 2 else 2.0 * per_direction

    @property
    def no_overlap(self) -> float:
        """A waits for F: L * (t_A + t_c + t_F + t_c) + head."""
        return self.busy_attn + self.busy_ffn + 2.0 * self.num_layers * self.t_comm

    @property
    def perfect_overlap(self) -> float:
        """Both sides always busy: the slowest of A, F and the link."""
        return max(self.busy_attn, self.busy_ffn, self.busy_link)

    @property
    def bottleneck(self) -> str:
        values = {"attention": self.busy_attn, "ffn": self.busy_ffn, "link": self.busy_link}
        return max(values, key=values.get)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d.update(
            busy_attn=self.busy_attn,
            busy_ffn=self.busy_ffn,
            busy_link=self.busy_link,
            no_overlap=self.no_overlap,
            perfect_overlap=self.perfect_overlap,
            bottleneck=self.bottleneck,
        )
        return d


def pingpong_step_time(
    *,
    num_layers: int,
    microbatches: int,
    t_attn_mb: float,
    t_ffn_mb: float,
    t_comm_mb: float,
    head_attn_mb: float = 0.0,
    full_duplex: bool = True,
) -> Dict[str, float]:
    """Ping-pong pipeline of m micro-batches (MegaScale-Infer style).

    Each micro-batch has a dependency cycle per layer of
    C = t_A + t_c + t_F + t_c. With m micro-batches in flight, every resource
    must serve all m of them once per layer, so the per-layer period is
    max(m * R, C) where R is the busiest resource's per-micro-batch time.
    The output head runs on A once per micro-batch per step. The first layer
    pays a pipeline fill of (m - 1) * R on top.

    All ``*_mb`` times are measured at the micro-batch size (B / m), so a
    weight-bound FFN pays its weight read m times per layer: that is the
    real cost of overlap that the "perfect overlap" bound ignores.
    """
    m = max(1, int(microbatches))
    link_busy = t_comm_mb if full_duplex else 2.0 * t_comm_mb
    resource = max(t_attn_mb, t_ffn_mb, link_busy)
    cycle = t_attn_mb + t_ffn_mb + 2.0 * t_comm_mb
    period = max(m * resource, cycle)
    step = num_layers * period + m * head_attn_mb
    if m > 1:
        step += (m - 1) * resource
    return {
        "step_time": step,
        "period": period,
        "cycle": cycle,
        "resource": resource,
        "bound": "throughput" if m * resource >= cycle else "latency",
    }


def integrate_steps(step_ids: Sequence[int], values: Sequence[float], decode_len: int) -> float:
    """Same trapezoid rule RAPID uses in ``_integrate_decode_samples``."""
    if not step_ids:
        return 0.0
    total = float(values[0])
    for idx in range(1, len(step_ids)):
        gap = step_ids[idx] - step_ids[idx - 1]
        if gap <= 0:
            raise ValueError("Sample points must be strictly increasing")
        total += 0.5 * (values[idx - 1] + values[idx]) * gap
    remaining = decode_len - (step_ids[-1] + 1)
    if remaining > 0:
        total += remaining * values[-1]
    return total


def summarize_decode(steps: Sequence[AFDStep], decode_len: int) -> Dict[str, Any]:
    """Integrate per-step AFD times over the whole decode phase."""
    ids = [s.step_id for s in steps]

    def _tot(getter) -> float:
        return integrate_steps(ids, [getter(s) for s in steps], decode_len)

    out = {
        "decode_len": decode_len,
        "num_samples": len(steps),
        "total_no_overlap": _tot(lambda s: s.no_overlap),
        "total_perfect_overlap": _tot(lambda s: s.perfect_overlap),
        "total_attn_busy": _tot(lambda s: s.busy_attn),
        "total_ffn_busy": _tot(lambda s: s.busy_ffn),
        "total_link_busy": _tot(lambda s: s.busy_link),
        "total_comm_serial": _tot(lambda s: 2.0 * s.num_layers * s.t_comm),
    }
    if all(s.t_full_step is not None for s in steps):
        out["total_unified"] = _tot(lambda s: s.t_full_step)
    for key in list(out):
        if key.startswith("total_") and decode_len > 0:
            out[key.replace("total_", "per_token_")] = out[key] / decode_len
    return out


__all__ = [
    "AFDConfig",
    "AFDStep",
    "AFD_SIDES",
    "af_transfer_time",
    "hidden_state_bytes",
    "integrate_steps",
    "kv_handoff_time",
    "message_time",
    "pingpong_step_time",
    "summarize_decode",
]
