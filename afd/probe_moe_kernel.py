"""Decode step time vs batch: stock RAPID MoE pricing vs fused-MoE kernel option."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from afd.afd_lib import Evaluator
HW = "configs/hardware-config/course_project/a100_80GB_1gpu.yaml"
Q = "configs/model-config/course_project/qwen3_30b_a3b_inf.yaml"
L8 = "configs/model-config/course_project/Llama3.1-8B_inf.yaml"
base = Evaluator(HW, Q)
fused = Evaluator(HW, Q, moe_kernel=True)
llama = Evaluator(HW, L8)
for B in (1, 8, 32, 128, 384):
    s = [e.step(B, 1024 + 1, None) * 1e3 for e in (base, fused)]
    print(f"B={B:4d} qwen stock={s[0]:8.2f}ms fused={s[1]:7.2f}ms | llama8b={llama.step(B, 1025, None)*1e3:7.2f}ms")
