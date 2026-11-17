"""Project 1 (AFD) checks.

* Neutral setting: A and F on one GPU with a free link reproduce RAPID's
  unmodified decode step (per layer and for the graph-executed step).
* Transfer arithmetic matches the worked example on the course slides.
* Memory: A + F hold exactly the unified GPU's weights; only A holds KV.
* With no ``afd`` block nothing changes.
"""

import copy
import math
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # noqa: E402
import llm_util  # noqa: E402
from afd_model import (  # noqa: E402
    AFDConfig,
    AFDStep,
    af_transfer_time,
    hidden_state_bytes,
    integrate_steps,
    pingpong_step_time,
)
from inference_timing import TimeCalculationLLMInference  # noqa: E402
from train_timing import LLMExecutionDispatcher  # noqa: E402

HW = os.path.join(ROOT, "configs", "hardware-config", "course_project", "a100_80GB_1gpu.yaml")
QWEN = os.path.join(ROOT, "configs", "model-config", "course_project", "qwen3_30b_a3b_inf.yaml")
LLAMA = os.path.join(ROOT, "configs", "model-config", "course_project", "Llama3.1-8B_inf.yaml")


def _tc(model_path, batch=8, afd=None, out_dir=None):
    hw = config.parse_config(HW, config_type="hardware")
    model = config.parse_config(model_path, config_type="LLM")
    model.model_config.global_batch_size = batch
    if afd is not None:
        model.project_param = {"afd": afd}
    return TimeCalculationLLMInference(hw, model, "LLM", output_dir=out_dir or os.path.join(ROOT, "output", "test_afd"))


def _step_time(tc, batch, ctx, side):
    tc._afd_side = side
    tc._afd_head_side = "attention"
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
    (pg, pr, _, _, tg, tf, tb, mg, mf, mb, ic) = graphs
    disp = LLMExecutionDispatcher(
        time_calc=tc, pipeline_graph=pg, pipeline_root=pr, interconnect_params=ic,
        transformer_graph=tg, transformer_forward_root=tf, transformer_backward_root=tb,
        moe_transformer_graph=mg, moe_transformer_forward_root=mf, moe_transformer_backward_root=mb,
    )
    t = disp.run(tc.execution_mode).total_time
    tc._afd_side = None
    return t


# --------------------------------------------------------------------------
# Transfer arithmetic (course slide "How much data moves in this split?")
# --------------------------------------------------------------------------

def test_slide_transfer_numbers():
    L, H, s = 48, 2048, 2
    cfg = AFDConfig(enabled=True, link_bandwidth=100e9, link_latency=5e-6)
    # 2 * L * B * H * s bytes per step
    assert 2 * L * hidden_state_bytes(1, H, s) == 384 * 1024
    assert 2 * L * hidden_state_bytes(64, H, s) == 24 * 1024 * 1024
    # latency part: 2L * alpha = 480 us at any B
    assert math.isclose(2 * L * cfg.link_latency, 480e-6)
    # bandwidth part: ~4 us at B=1, ~252 us at B=64
    bw_part = lambda b: 2 * L * (af_transfer_time(cfg, b, H, s) - cfg.link_latency)
    assert abs(bw_part(1) - 3.93e-6) < 0.1e-6
    assert abs(bw_part(64) - 251.7e-6) < 1e-6


def test_config_parsing_accepts_yaml_strings_and_rejects_unknown_keys():
    cfg = AFDConfig.from_project_param({"afd": {"link_bandwidth": "100e9", "link_latency": "5e-6"}})
    assert cfg.enabled and cfg.link_bandwidth == 100e9 and cfg.link_latency == 5e-6
    assert not AFDConfig.from_project_param({}).enabled
    with pytest.raises(ValueError):
        AFDConfig.from_project_param({"afd": {"bandwidth": 1}})


def test_schedule_formulas():
    s = AFDStep(step_id=0, context_len=10, num_layers=4, t_attn_layer=1.0, t_ffn_layer=3.0,
                t_comm=0.5, head_attn=2.0)
    # A waits for F: L(tA + tF + 2tc) + head
    assert s.no_overlap == pytest.approx(4 * (1 + 3 + 1) + 2)
    # perfect overlap: slowest of A (4*1+2), F (4*3), link (4*0.5)
    assert s.perfect_overlap == pytest.approx(12.0)
    assert s.bottleneck == "ffn"
    # ping-pong with one micro-batch degenerates to no overlap (minus head ordering)
    pp = pingpong_step_time(num_layers=4, microbatches=1, t_attn_mb=1, t_ffn_mb=3, t_comm_mb=0.5, head_attn_mb=2)
    assert pp["step_time"] == pytest.approx(s.no_overlap)
    # integration matches RAPID's trapezoid rule
    assert integrate_steps([0, 9], [1.0, 2.0], 10) == pytest.approx(1.0 + 0.5 * 3.0 * 9)


# --------------------------------------------------------------------------
# Neutral check: A and F on one GPU, zero transfer = original timing
# --------------------------------------------------------------------------

@pytest.mark.parametrize("model_path,batch", [(QWEN, 32), (LLAMA, 4)])
def test_neutral_per_layer_split_matches_original(model_path, batch):
    tc = _tc(model_path, batch=batch)
    for use_moe in ([True, False] if tc.use_moe else [False]):
        _, nb = tc._build_decode_transformer_results(batch_size=batch, total_seq_len=2304, use_moe_layer=use_moe)
        bd = tc._afd_breakdowns["moe" if use_moe else "dense"]
        assert bd["attention_layer"] + bd["ffn_layer"] == pytest.approx(nb["transformer_time_f"], rel=1e-12)
        assert bd["full_layer"] == nb["transformer_time_f"]


@pytest.mark.parametrize("model_path,batch", [(QWEN, 32), (LLAMA, 4)])
def test_neutral_executed_steps_sum_to_unified(model_path, batch):
    tc = _tc(model_path, batch=batch)
    full = _step_time(tc, batch, 2100, None)
    attn = _step_time(tc, batch, 2100, "attention")
    ffn = _step_time(tc, batch, 2100, "ffn")
    assert attn + ffn == pytest.approx(full, rel=1e-12)
    # free link -> no-overlap time equals the unified step exactly
    step = AFDStep(step_id=0, context_len=2100, num_layers=tc.num_layers, t_attn_layer=0, t_ffn_layer=0,
                   t_comm=af_transfer_time(AFDConfig(True, float("inf"), 0.0), batch, tc.hidden_dim, 2),
                   t_full_step=full, t_attn_step=attn, t_ffn_step=ffn)
    assert step.no_overlap == pytest.approx(full, rel=1e-12)


def test_afd_off_leaves_breakdown_untouched():
    plain = _tc(QWEN, batch=32)
    tagged = _tc(QWEN, batch=32, afd={"enabled": False})
    _, a = plain._build_decode_transformer_results(batch_size=32, total_seq_len=2304, use_moe_layer=True)
    _, b = tagged._build_decode_transformer_results(batch_size=32, total_seq_len=2304, use_moe_layer=True)
    assert a == b


# --------------------------------------------------------------------------
# Memory split
# --------------------------------------------------------------------------

def test_memory_split_conserves_weights_and_places_kv_on_attention():
    tc = _tc(QWEN, batch=32)
    from memory_estimation import MemoryEstimator

    def data(side):
        tc._afd_side = side
        tc._afd_head_side = "attention"
        d = MemoryEstimator(tc).build_memory_data(mode="inference", batch_size=32, seq_len=1, kv_cache_tokens=2304)
        tc._afd_side = None
        return d

    uni, att, ffn = data(None), data("attention"), data("ffn")
    for key in ("weight_mem_per_layer_moe", "weight_mem_per_layer_dense"):
        assert att[key] + ffn[key] == pytest.approx(uni[key], rel=1e-12)
    assert att["kv_cache_bytes_per_layer"] == uni["kv_cache_bytes_per_layer"] > 0
    assert ffn["kv_cache_bytes_per_layer"] == 0.0
    # embedding + output head live on A only
    assert sum(ffn["extra_static_bytes_per_device"].values()) == 0.0
    assert sum(att["extra_static_bytes_per_device"].values()) == pytest.approx(
        sum(uni["extra_static_bytes_per_device"].values())
    )
    # Qwen3-30B-A3B: experts ~54 GiB on F, attention ~1.7 GiB per 48 layers on A
    assert ffn["weight_mem_per_layer_moe"] * 48 / 2**30 == pytest.approx(54.0, abs=0.1)
    assert att["weight_mem_per_layer_moe"] * 48 / 2**30 == pytest.approx(1.69, abs=0.02)


def test_attention_gpu_holds_more_sequences_than_unified():
    tc = _tc(QWEN, batch=32)
    tc.seq_len = 2304
    a = tc.afd_max_batch("attention")
    u = tc.afd_max_batch(None)
    assert a["max_batch"] > 3 * u["max_batch"] > 0
    # analytic: (80 GiB - static) / KV per sequence
    kv_seq_gib = 48 * 2304 * 2 * 4 * 128 * 2 / 2**30
    assert a["per_seq_gib"] == pytest.approx(kv_seq_gib, rel=0.02)


# --------------------------------------------------------------------------
# Fused-MoE kernel option (project_param.moe_kernel), opt-in
# --------------------------------------------------------------------------

def _moe_ffn1(tc, batch):
    shapes = llm_util.process_decode_gemm_shapes(
        tc, batch_size=batch, current_seq_len=2049, d_model=tc.hidden_dim, num_heads=tc.num_heads,
        kv_heads=tc.kv_heads, intermediate_size=tc.moe_intermediate_size, vocab_size=tc.vocab_size,
        model_type=tc.model_type)
    return tc.get_moe_ffn_f(shapes["ffn1"], "t", batch_size=batch, seq_len=1)


def test_moe_kernel_option_reads_only_active_experts_with_one_launch():
    stock = _tc(QWEN, batch=1)
    fused = _tc(QWEN, batch=1)
    fused.project_param = {"moe_kernel": {"grouped_gemm": True, "expected_active_experts": True}}
    t_stock, _, _, f_stock, _ = _moe_ffn1(stock, 1)
    t_fused, _, _, f_fused, _ = _moe_ffn1(fused, 1)
    # B=1, top-8: stock pads to all 128 experts; fused reads exactly 8 -> 16x fewer FLOPs
    assert f_stock / f_fused == pytest.approx(128 / 8)
    # one launch instead of 8: fused time = 8 * (gemm - O) + O
    only_active = _tc(QWEN, batch=1)
    only_active.project_param = {"moe_kernel": {"expected_active_experts": True}}
    t_active = _moe_ffn1(only_active, 1)[0]
    assert t_active - t_fused == pytest.approx(7 * fused.O)
    # large batch: every expert is active, so only the launch saving remains
    t_s, _, _, f_s, _ = _moe_ffn1(stock, 1024)
    t_f, _, _, f_f, _ = _moe_ffn1(fused, 1024)
    assert f_s == pytest.approx(f_f) and t_s - t_f == pytest.approx(127 * stock.O)
