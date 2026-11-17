"""Validate RAPID-LLM MoE decode pricing against Qwen's official speed benchmark.

Reference: https://qwen.readthedocs.io/en/latest/getting_started/speed_benchmark.html
SGLang 0.4.6, one NVIDIA H20 96 GB, batch 1, 2048 generated tokens,
speed = (prompt + generated) / total time.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from afd.afd_lib import Evaluator, ROOT

HW = "configs/hardware-config/validation/H20_96GB.yaml"
MODELS = {
    "Qwen3-30B-A3B": "configs/model-config/course_project/qwen3_30b_a3b_inf.yaml",
    "Qwen3-8B": "configs/model-config/validation/qwen3_8b_inf.yaml",
}
REF = {  # tokens/s, BF16, SGLang, H20
    "Qwen3-30B-A3B": {1: 137.18, 6144: 490.10, 14336: 849.62},
    "Qwen3-8B": {1: 81.73, 6144: 296.25, 14336: 524.70},
}
OUT = 2048
rows = []
for name, path in MODELS.items():
    variants = [("stock RAPID", False)] + ([("fused-MoE option", True)] if "A3B" in name else [])
    for label, mk in variants:
        ev = Evaluator(HW, path, moe_kernel=mk)
        for prompt, ref in REF[name].items():
            pre = ev.prefill(1, prompt)[0] if prompt > 1 else ev.prefill(1, 1)[0]
            dec = ev.avg_step(1, prompt, OUT, None) * OUT
            speed = (prompt + OUT) / (pre + dec)
            err = (speed - ref) / ref
            rows.append(dict(model=name, pricing=label, prompt=prompt, ref_tok_s=ref, rapid_tok_s=speed,
                             err=err, decode_ms_per_tok=dec / OUT * 1e3, prefill_s=pre))
            print(f"{name:14s} {label:17s} prompt={prompt:6d}  ref={ref:8.2f}  RAPID={speed:8.2f} tok/s  "
                  f"err={err*100:+6.1f}%  (decode {dec/OUT*1e3:6.2f} ms/tok, prefill {pre*1e3:7.1f} ms)")
os.makedirs(os.path.join(ROOT, "afd", "results"), exist_ok=True)
json.dump(rows, open(os.path.join(ROOT, "afd", "results", "validation_qwen_h20.json"), "w"), indent=2)
