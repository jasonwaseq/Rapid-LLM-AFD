"""The sweep harness must reproduce the full run_perf.py AFD evaluation exactly."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from afd.afd_lib import Evaluator, ROOT
ref = json.load(open(os.path.join(ROOT, "afd", "results", "eval_o256.json")))
ev = Evaluator()
worst = 0.0
for s in ref["steps"]:
    ctx, B = s["context_len"], ref["config"]["batch"]
    for key, side in (("t_full_step", None), ("t_attn_step", "attention"), ("t_ffn_step", "ffn")):
        got = ev.step(B, ctx, side)
        worst = max(worst, abs(got - s[key]) / s[key])
mb = ev.max_batch("attention", 2304), ev.max_batch(None, 2304)
print(f"max rel err vs run_perf over {len(ref['steps'])} steps x 3 sides: {worst:.2e}; "
      f"max batch A/unified = {mb} (run_perf: {ref['memory']['attention_max_batch']['max_batch']}/"
      f"{ref['memory']['unified_max_batch']['max_batch']})")
assert worst < 1e-12 and mb == (ref['memory']['attention_max_batch']['max_batch'], ref['memory']['unified_max_batch']['max_batch'])
print("harness OK")
