# Project 1: Attention/FFN disaggregation (AFD)

Decode attention (A) and the MoE FFN (F) priced on separate GPUs, with prefill (P) as usual.

## What changed in RAPID-LLM

| File | Change |
|---|---|
| `afd_model.py` | `project_param.afd` config, transfer cost `α + B·H·s/BW`, schedules (no overlap, perfect overlap, ping-pong), trapezoid integration |
| `inference_timing.py` | per-layer A/F split in `_build_decode_transformer_results` (`_afd_side`), per-role peak memory, max-batch search, AFD report + `output/LLM/afd_results.json` |
| `simulate_inference_graph.py` | every sampled decode step also runs the attention-only and FFN-only graphs (`_execute_afd_step`) |
| `memory_estimation.py` | `_apply_afd_side`: A keeps attention weights + embedding/head + KV; F keeps experts + router |
| `train_timing.py` | opt-in `project_param.moe_kernel` (grouped GEMM, expected active experts) |
| `tests/test_afd.py` | neutral check, slide arithmetic, memory conservation, schedules, MoE option |

With no `afd` / `moe_kernel` block every output is byte-identical to the baseline (`afd/baseline_snapshots/`).

## Reproduce

```bash
# required evaluation (batch 32, prompt 2048, output 128 / 256, 100 GB/s, 5 us)
python run_perf.py --hardware_config configs/hardware-config/course_project/a100_80GB_1gpu.yaml \
  --model_config configs/model-config/course_project/qwen3_30b_a3b_afd_o256.yaml
# same with the fused-MoE kernel option
python run_perf.py ... --model_config configs/model-config/course_project/qwen3_30b_a3b_afd_fused_o256.yaml

pytest -q tests                      # 47 passed
python afd/validate_harness.py       # sweep harness == run_perf (0.0 error)
python afd/validate_qwen_h20.py      # vs Qwen's published H20 numbers
python afd/case_studies.py           # cs1..cs9 -> afd/results/case_studies.json
```

On Windows set `PYTHONUTF8=1`.

## Results files

- `results/eval_o128.json`, `eval_o256.json`, `eval_fused_o*.json`: the required evaluation
- `results/validation_qwen_h20.json`: validation against the Qwen speed benchmark
- `results/case_studies.json`: batch, micro-batch, link, context, A:F ratio, hardware, 8-GPU cluster, output-length sweeps
- `deck/`: presentation generator (`build_deck.js`, `deck_data.json`) and the .pptx
