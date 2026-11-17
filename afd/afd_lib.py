"""In-process, cached RAPID-LLM evaluator for the AFD case studies.

Every number here comes from RAPID-LLM's own decode path
(``prepare_decode_graphs`` -> ``LLMExecutionDispatcher.run``), the same code
``run_perf.py`` uses; this module only avoids re-parsing configs and caches
results so sweeps over batch / context / link / GPU assignment stay fast.
``afd/validate_harness.py`` checks it against full ``run_perf.py`` runs.
"""

from __future__ import annotations

import contextlib
import copy
import io
import math
import os
import sys
from functools import lru_cache
from typing import Dict, Optional, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)
os.environ.setdefault("RAPID_ALLOW_MOE_EXPERT_PADDING", "1")

import warnings  # noqa: E402

warnings.filterwarnings("ignore")

import config  # noqa: E402
import llm_util  # noqa: E402
from afd_model import AFDConfig, af_transfer_time, message_time, pingpong_step_time  # noqa: E402
from inference_timing import TimeCalculationLLMInference  # noqa: E402
from train_timing import LLMExecutionDispatcher  # noqa: E402

HW_A100 = "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"
HW_H100 = "configs/hardware-config/course_project/H100_SXM5_80GB.yaml"
QWEN = "configs/model-config/course_project/qwen3_30b_a3b_inf.yaml"


@contextlib.contextmanager
def _quiet():
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        yield


class Evaluator:
    """RAPID-LLM decode/prefill/memory queries for one (hardware, model) pair.

    Parameters
    ----------
    moe_kernel : bool
        Turn on the fused-MoE kernel option (grouped GEMM + expected active
        experts) via ``project_param.moe_kernel``.
    hbm_bw_scale, flops_scale : float
        In-memory hardware what-ifs (the YAML files are not touched).
    """

    def __init__(
        self,
        hw_path: str = HW_A100,
        model_path: str = QWEN,
        *,
        moe_kernel: bool = False,
        hbm_bw_scale: float = 1.0,
        hbm_size_gib: Optional[float] = None,
        label: str = "",
    ):
        self.hw_path, self.model_path = hw_path, model_path
        self.moe_kernel = moe_kernel
        self.label = label or os.path.basename(hw_path).replace(".yaml", "")
        with _quiet():
            self.hw = config.parse_config(hw_path, config_type="hardware")
            self.model = config.parse_config(model_path, config_type="LLM")
        if hbm_bw_scale != 1.0:
            dram = self.hw.tech_config.DRAM
            dram.bandwidth = float(dram.bandwidth) * float(hbm_bw_scale)
        if hbm_size_gib is not None:
            self.hw.tech_config.DRAM.size = float(hbm_size_gib) * 1024 ** 3
        pp = dict(self.model.project_param or {})
        pp.pop("afd", None)
        if moe_kernel:
            pp["moe_kernel"] = {"grouped_gemm": True, "expected_active_experts": True}
        self.model.project_param = pp
        self._tc_cache: Dict[Tuple, TimeCalculationLLMInference] = {}
        self._cache: Dict[Tuple, object] = {}

    # ------------------------------------------------------------------
    def _tc(self, seq_len: Optional[int] = None, decode_len: Optional[int] = None, batch: Optional[int] = None):
        key = (seq_len, decode_len, batch)
        if key not in self._tc_cache:
            model = copy.deepcopy(self.model)
            mc = model.model_config
            if seq_len is not None:
                mc.seq_len = int(seq_len)
            if decode_len is not None:
                mc.decode_len = int(decode_len)
            if batch is not None:
                mc.global_batch_size = int(batch)
            with _quiet():
                self._tc_cache[key] = TimeCalculationLLMInference(
                    self.hw, model, "LLM", output_dir=os.path.join(ROOT, "output", "afd_sweeps")
                )
        return self._tc_cache[key]

    @property
    def num_layers(self) -> int:
        return int(self._tc().num_layers)

    @property
    def hidden_dim(self) -> int:
        return int(self._tc().hidden_dim)

    @property
    def act_bytes(self) -> float:
        return float(self._tc().precision.activations)

    def kv_bytes_per_token_per_layer(self) -> float:
        tc = self._tc()
        hd = tc.head_dim or tc.hidden_dim // tc.num_heads
        return 2.0 * tc.kv_heads * hd * float(tc.precision.kv_cache)

    # ------------------------------------------------------------------
    def step(self, batch: int, ctx: int, side: Optional[str], *, ep: int = 1) -> float:
        """Graph-executed decode step time (s) at a context of ``ctx`` tokens.

        side: None (unified), "attention" or "ffn". ``ep`` > 1 prices one GPU of
        an F pool whose experts are split ep ways (EP); the MoE all-to-all that
        RAPID would add is removed because AFD charges its own transfers.
        """
        key = ("step", batch, ctx, side, ep)
        if key in self._cache:
            return self._cache[key]
        tc = self._tc()
        tc._afd_side = side
        tc._afd_head_side = "attention"
        prev_ep = tc.ep
        if ep > 1:
            # One GPU of an EP-split F pool: price the MoE layer with experts split ep
            # ways (RAPID's inference EP path), drop RAPID's all-to-all (AFD charges its
            # own transfers). The executed FFN-side step is exactly L x ffn_layer
            # (checked in validate_harness.py), so no graph/dispatcher is needed.
            if side != "ffn" or any(not m for m in (tc.moe_layer_mask or [])):
                raise ValueError("ep > 1 is only supported for the FFN side of an all-MoE model")
            tc.ep = ep
            try:
                with _quiet():
                    tc._build_decode_transformer_results(batch_size=batch, total_seq_len=ctx, use_moe_layer=True)
                bd = tc._afd_breakdowns["moe"]
                t = tc.num_layers * (bd["ffn_layer"] - bd["moe_comm"])
            finally:
                tc.ep = prev_ep
            self._cache[key] = t
            return t
        try:
            with _quiet():
                shapes = llm_util.process_decode_gemm_shapes(
                    tc,
                    batch_size=batch,
                    current_seq_len=ctx,
                    d_model=tc.hidden_dim,
                    num_heads=tc.num_heads,
                    kv_heads=tc.kv_heads,
                    intermediate_size=tc.moe_intermediate_size if tc.use_moe else tc.intermediate_size,
                    vocab_size=tc.vocab_size,
                    model_type=tc.model_type,
                )
                graphs, _ = tc.prepare_decode_graphs(batch_size=batch, total_seq_len=ctx, gemm_shapes=shapes)
                pg, pr, _, _, tg, tf, tb, mg, mf, mb, ic = graphs
                disp = LLMExecutionDispatcher(
                    time_calc=tc, pipeline_graph=pg, pipeline_root=pr, interconnect_params=ic,
                    transformer_graph=tg, transformer_forward_root=tf, transformer_backward_root=tb,
                    moe_transformer_graph=mg, moe_transformer_forward_root=mf, moe_transformer_backward_root=mb,
                )
                t = disp.run(tc.execution_mode).total_time
            self._cache[("layers", batch, ctx, ep)] = dict(tc._afd_breakdowns)
        finally:
            tc._afd_side = None
        self._cache[key] = t
        return t

    def avg_step(self, batch: int, ctx0: int, decode_len: int, side: Optional[str], **kw) -> float:
        """Mean step time over a decode of ``decode_len`` tokens starting at ctx0.

        Step cost is linear in context, so the mean equals the midpoint of the
        first and last step (exactly RAPID's trapezoid integration)."""
        first = self.step(batch, ctx0 + 1, side, **kw)
        if decode_len <= 1:
            return first
        last = self.step(batch, ctx0 + decode_len, side, **kw)
        return 0.5 * (first + last)

    # ------------------------------------------------------------------
    def max_batch(self, side: Optional[str], total_ctx: int, limit: int = 1 << 16) -> int:
        key = ("maxb", side, total_ctx, limit)
        if key not in self._cache:
            tc = self._tc(seq_len=total_ctx)
            with _quiet():
                self._cache[key] = int(tc.afd_max_batch(side, limit=limit)["max_batch"])
        return self._cache[key]

    def decode_peak(self, side: Optional[str], batch: int, total_ctx: int) -> float:
        key = ("peak", side, batch, total_ctx)
        if key not in self._cache:
            tc = self._tc(seq_len=total_ctx)
            with _quiet():
                self._cache[key] = tc.afd_decode_peak_gb(batch, side)
        return self._cache[key]

    def prefill(self, batch: int, prompt: int) -> Tuple[float, float]:
        """(prefill time s, prefill peak GiB) for ``batch`` prompts of ``prompt`` tokens."""
        key = ("prefill", batch, prompt)
        if key not in self._cache:
            tc = self._tc(seq_len=prompt, decode_len=0, batch=batch)
            with _quiet():
                t, _ = tc.calc_time()
            self._cache[key] = (t, float(tc.memory_peak_gb))
        return self._cache[key]

    def prefill_rate(self, prompt: int, max_chunk_tokens: int = 16384) -> Tuple[float, int]:
        """Prefill throughput (requests/s) of one P GPU and the batch it uses.

        P runs the largest batch whose prefill peak fits, capped at
        ``max_chunk_tokens`` prompt tokens per pass (chunked prefill)."""
        key = ("prate", prompt, max_chunk_tokens)
        if key not in self._cache:
            cap = float(self._tc().DRAM.size) / 1024 ** 3
            b = max(1, max_chunk_tokens // prompt)
            while b > 1 and self.prefill(b, prompt)[1] > cap:
                b = max(1, b // 2)
            # If even one prompt overflows in a single pass, chunked prefill does the same
            # FLOPs; we keep the one-pass time (activation peak is the only difference).
            t, _peak = self.prefill(b, prompt)
            self._cache[key] = (b / t, b)
        return self._cache[key]


# ----------------------------------------------------------------------
# AFD schedule helpers built on an Evaluator
# ----------------------------------------------------------------------

def afd_point(
    ev_attn: Evaluator,
    ev_ffn: Evaluator,
    *,
    batch: int,
    prompt: int,
    decode_len: int,
    bw: float,
    alpha: float,
    n_attn: int = 1,
    n_ffn: int = 1,
    microbatches: int = 1,
    full_duplex: bool = True,
) -> Dict[str, float]:
    """Mean per-token decode time for n_attn A GPUs (batch each) + n_ffn F GPUs.

    F GPUs split the experts n_ffn ways (EP) and each sees every A GPU's
    tokens. Transfers: every A sends its B x H hidden state to each F GPU and
    gets a partial result back; an F GPU receives from all A GPUs. The busier
    endpoint (NIC) sets t_c. Returns no-overlap, perfect-overlap and
    ping-pong (``microbatches``) step times.
    """
    L, H, s = ev_attn.num_layers, ev_attn.hidden_dim, ev_attn.act_bytes
    mb = max(1, microbatches)
    b_mb = max(1, batch // mb)

    def sides(b: int) -> Tuple[float, float, float, float]:
        ta_step = ev_attn.avg_step(b, prompt, decode_len, "attention")
        tf_step = ev_ffn.avg_step(b * n_attn, prompt, decode_len, "ffn", ep=n_ffn)
        bd = ev_attn._cache.get(("layers", b, prompt + decode_len, 1), {})
        head = bd.get("dense", {}).get("head", 0.0)
        ta_layer = (ta_step - head) / L
        tf_layer = tf_step / L
        msg = b * H * s
        t_c = max(
            alpha + n_ffn * msg / bw,       # A egress: one message per F GPU
            alpha + n_attn * msg / bw,      # F ingress: one message per A GPU
        )
        return ta_layer, tf_layer, t_c, head

    ta, tf, tc_, head = sides(batch)
    busy_a = L * ta + head
    busy_f = L * tf
    busy_link = L * tc_ * (1 if full_duplex else 2)
    no_ov = busy_a + busy_f + 2 * L * tc_
    perfect = max(busy_a, busy_f, busy_link)
    out = {
        "t_attn_layer": ta, "t_ffn_layer": tf, "t_comm": tc_, "head": head,
        "busy_attn": busy_a, "busy_ffn": busy_f, "busy_link": busy_link,
        "no_overlap": no_ov, "perfect_overlap": perfect,
        "bottleneck": max((("attention", busy_a), ("ffn", busy_f), ("link", busy_link)), key=lambda x: x[1])[0],
    }
    if mb > 1:
        ta_m, tf_m, tc_m, head_m = sides(b_mb)
        pp = pingpong_step_time(num_layers=L, microbatches=mb, t_attn_mb=ta_m, t_ffn_mb=tf_m,
                                t_comm_mb=tc_m, head_attn_mb=head_m, full_duplex=full_duplex)
        out["pingpong"] = pp["step_time"]
        out["pingpong_bound"] = pp["bound"]
    else:
        out["pingpong"] = no_ov
        out["pingpong_bound"] = "latency"
    return out
