"""Project 1 case studies ("next level"): where AFD helps, where it stops, and why.

Run:  python afd/case_studies.py  [--only cs2,cs7]
Writes afd/results/case_studies.json. Every timing comes from RAPID-LLM's own
decode/prefill/memory code through afd_lib.Evaluator.

Pricing variants
  stock : RAPID-LLM as shipped (MoE = one GEMM launch per expert, every expert read)
  fused : + project_param.moe_kernel (grouped GEMM, only experts with tokens are read);
          validated against Qwen's published H20 numbers (afd/validate_qwen_h20.py)
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from afd.afd_lib import HW_A100, HW_H100, QWEN, ROOT, Evaluator, afd_point  # noqa: E402

GB = 1e9
US = 1e-6
PROMPT, OUT = 2048, 256
EVAL_BW, EVAL_ALPHA = 100 * GB, 5 * US

EV = {
    "stock": Evaluator(HW_A100, QWEN, moe_kernel=False, label="A100 stock"),
    "fused": Evaluator(HW_A100, QWEN, moe_kernel=True, label="A100 fused"),
}


def unified(ev: Evaluator, batch: int, prompt: int, out: int) -> float:
    return ev.avg_step(batch, prompt, out, None)


# ----------------------------------------------------------------------
def cs1_required_eval():
    """The required evaluation (B=32, S=2048, O=128/256, 100 GB/s, 5 us), both pricings."""
    rows = []
    for pricing, ev in EV.items():
        for out in (128, 256):
            p = afd_point(ev, ev, batch=32, prompt=PROMPT, decode_len=out, bw=EVAL_BW, alpha=EVAL_ALPHA, microbatches=2)
            u = unified(ev, 32, PROMPT, out)
            rows.append(dict(pricing=pricing, out=out, unified=u, **p,
                             max_batch_attn=ev.max_batch("attention", PROMPT + out),
                             max_batch_unified=ev.max_batch(None, PROMPT + out),
                             max_batch_ffn=ev.max_batch("ffn", PROMPT + out)))
    return rows


def cs2_batch_sweep():
    """Throughput vs batch: unified GPU (stops at its KV limit) vs 1A+1F."""
    out = {}
    for pricing, ev in EV.items():
        bu = ev.max_batch(None, PROMPT + OUT)
        ba = ev.max_batch("attention", PROMPT + OUT)
        batches = sorted({1, 8, 16, 32, 64, 96, 128, 192, 256, bu, ba})
        rows = []
        for b in batches:
            p = afd_point(ev, ev, batch=b, prompt=PROMPT, decode_len=OUT, bw=EVAL_BW, alpha=EVAL_ALPHA, microbatches=2)
            r = dict(batch=b, afd_no_overlap=p["no_overlap"], afd_perfect=p["perfect_overlap"],
                     afd_pingpong2=p["pingpong"], busy_attn=p["busy_attn"], busy_ffn=p["busy_ffn"],
                     busy_link=p["busy_link"], bottleneck=p["bottleneck"])
            if b <= bu:
                r["unified"] = unified(ev, b, PROMPT, OUT)
            rows.append(r)
        out[pricing] = dict(max_batch_unified=bu, max_batch_attn=ba, rows=rows)
    return out


def cs3_microbatches():
    """Ping-pong micro-batching: how close to 'perfect overlap' can a real schedule get?"""
    out = {}
    for pricing, ev in EV.items():
        ba = ev.max_batch("attention", PROMPT + OUT)
        res = {}
        for b in (32, 128, ba):
            rows = []
            for m in (1, 2, 3, 4, 6, 8):
                if b // m < 1:
                    continue
                p = afd_point(ev, ev, batch=b, prompt=PROMPT, decode_len=OUT, bw=EVAL_BW, alpha=EVAL_ALPHA, microbatches=m)
                rows.append(dict(m=m, pingpong=p["pingpong"], bound=p["pingpong_bound"],
                                 perfect=p["perfect_overlap"], no_overlap=p["no_overlap"]))
            res[str(b)] = rows
        out[pricing] = res
    return out


def cs4_link():
    """Link bandwidth x latency: where does the transfer cost erase the gain?"""
    ev = EV["fused"]
    ba = ev.max_batch("attention", PROMPT + OUT)
    bu = ev.max_batch(None, PROMPT + OUT)
    tput_unified_gpu = bu / unified(ev, bu, PROMPT, OUT)  # tok/s per GPU, 1 GPU
    rows = []
    for bw_gb, alpha_us in itertools.product((6.25, 12.5, 25, 50, 100, 200, 400, 900), (1, 5, 20, 50)):
        for b in (32, ba):
            p = afd_point(ev, ev, batch=b, prompt=PROMPT, decode_len=OUT, bw=bw_gb * GB, alpha=alpha_us * US, microbatches=1)
            rows.append(dict(bw_gb=bw_gb, alpha_us=alpha_us, batch=b, no_overlap=p["no_overlap"],
                             perfect=p["perfect_overlap"], busy_link=p["busy_link"], bottleneck=p["bottleneck"],
                             tok_s_gpu_no_overlap=b / p["no_overlap"] / 2,
                             tok_s_gpu_perfect=b / p["perfect_overlap"] / 2))
    return dict(max_batch_attn=ba, max_batch_unified=bu, unified_tok_s_gpu=tput_unified_gpu,
                unified_step_at_32=unified(ev, 32, PROMPT, OUT), rows=rows)


def cs5_context():
    """Prompt length: KV grows, the unified batch collapses, A keeps ~4x more sequences."""
    out = {}
    for pricing, ev in EV.items():
        rows = []
        for s in (1024, 2048, 4096, 8192, 16384, 32768):
            bu = ev.max_batch(None, s + OUT)
            ba = ev.max_batch("attention", s + OUT)
            u = unified(ev, bu, s, OUT) if bu > 0 else float("nan")
            p = afd_point(ev, ev, batch=ba, prompt=s, decode_len=OUT, bw=EVAL_BW, alpha=EVAL_ALPHA, microbatches=2)
            rows.append(dict(prompt=s, max_batch_unified=bu, max_batch_attn=ba,
                             unified_step=u, unified_tok_s_gpu=bu / u if bu else 0.0,
                             afd_no_overlap=p["no_overlap"], afd_perfect=p["perfect_overlap"], afd_pingpong2=p["pingpong"],
                             afd_tok_s_gpu_no_overlap=ba / p["no_overlap"] / 2,
                             afd_tok_s_gpu_perfect=ba / p["perfect_overlap"] / 2,
                             afd_tok_s_gpu_pingpong2=ba / p["pingpong"] / 2,
                             busy_attn=p["busy_attn"], busy_ffn=p["busy_ffn"], bottleneck=p["bottleneck"]))
        out[pricing] = rows
    return out


def cs6_af_ratio():
    """n_A attention GPUs share one F GPU: find the balance point (MegaScale-Infer style)."""
    out = {}
    for pricing, ev in EV.items():
        res = {}
        for s in (2048, 8192):
            ba = ev.max_batch("attention", s + OUT)
            bu = ev.max_batch(None, s + OUT)
            uni_gpu = bu / unified(ev, bu, s, OUT)
            rows = []
            for na in range(1, 9):
                p = afd_point(ev, ev, batch=ba, prompt=s, decode_len=OUT, bw=EVAL_BW, alpha=EVAL_ALPHA, n_attn=na, microbatches=2)
                g = na + 1
                rows.append(dict(n_attn=na, gpus=g, busy_attn=p["busy_attn"], busy_ffn=p["busy_ffn"], busy_link=p["busy_link"],
                                 tok_s_gpu_no_overlap=na * ba / p["no_overlap"] / g,
                                 tok_s_gpu_perfect=na * ba / p["perfect_overlap"] / g,
                                 tok_s_gpu_pingpong2=na * ba / p["pingpong"] / g,
                                 bottleneck=p["bottleneck"]))
            res[str(s)] = dict(max_batch_attn=ba, unified_tok_s_gpu=uni_gpu, rows=rows)
        out[pricing] = res
    return out


def cs7_hardware():
    """Hardware what-ifs: faster HBM on the F side, H100 as F, H100 everywhere."""
    base = EV["fused"]
    ba = base.max_batch("attention", PROMPT + OUT)
    variants = {
        "A100 A + A100 F": (base, base),
        "A100 A + F w/ 1.5x HBM BW": (base, Evaluator(HW_A100, QWEN, moe_kernel=True, hbm_bw_scale=1.5)),
        "A100 A + F w/ 2x HBM BW": (base, Evaluator(HW_A100, QWEN, moe_kernel=True, hbm_bw_scale=2.0)),
        "A100 A + F w/ 4x HBM BW": (base, Evaluator(HW_A100, QWEN, moe_kernel=True, hbm_bw_scale=4.0)),
        "A100 A + H100 F": (base, Evaluator(HW_H100, QWEN, moe_kernel=True)),
        "H100 A + A100 F": (Evaluator(HW_H100, QWEN, moe_kernel=True), base),
        "H100 A + H100 F": (Evaluator(HW_H100, QWEN, moe_kernel=True), Evaluator(HW_H100, QWEN, moe_kernel=True)),
    }
    rows = []
    for name, (ea, ef) in variants.items():
        for b in (32, ba):
            p = afd_point(ea, ef, batch=b, prompt=PROMPT, decode_len=OUT, bw=EVAL_BW, alpha=EVAL_ALPHA, microbatches=2)
            rows.append(dict(variant=name, batch=b, **{k: p[k] for k in
                        ("busy_attn", "busy_ffn", "busy_link", "no_overlap", "perfect_overlap", "pingpong", "bottleneck")}))
    return dict(max_batch_attn=ba, rows=rows)


# ----------------------------------------------------------------------
# 8-GPU cluster: Unified vs P/D vs P/A/F (course slide "Which split is worth it?")
# ----------------------------------------------------------------------

def cluster_point(ev: Evaluator, plan: str, n_p: int, n_a: int, n_f: int, s: int, o: int, bw: float, alpha: float):
    """Steady-state serving of identical requests (prompt s, output o) on 8 GPUs.

    plan = "unified": every GPU does P+A+F for its own batch (prefill then decode).
           "pd":      n_p prefill GPUs + n_a unified decode GPUs.
           "pafd":    n_p prefill + n_a attention + n_f FFN GPUs (experts EP-split n_f ways).
    Decode batch = largest that fits. Output tok/s = o * min(prefill rate, decode rate).
    """
    L = ev.num_layers
    kv_req = ev.kv_bytes_per_token_per_layer() * s * L
    p_rate, p_batch = ev.prefill_rate(s)                      # requests/s per P GPU
    t_prefill = p_batch / p_rate
    kv_xfer = L * alpha + p_batch * kv_req / bw              # P -> decode, per prefill batch
    if plan == "unified":
        b = ev.max_batch(None, s + o)
        if b == 0:
            return None
        tpot = unified(ev, b, s, o)
        per_gpu_cycle = b / p_rate + o * tpot                 # prefill its batch, then decode it
        tok_s = 8 * b * o / per_gpu_cycle
        # Batch-synchronous: decode starts once the GPU has prefilled its whole batch.
        return dict(plan=plan, n_p=0, n_a=8, n_f=0, batch=b, concurrent=8 * b, tpot=tpot, tpot_perfect=tpot,
                    ttft=b / p_rate + tpot, tok_s=tok_s, limiter="interleaved")
    p_cap = n_p * min(p_rate, bw / kv_req)                    # P egress can also cap it
    if plan == "pd":
        b = ev.max_batch(None, s + o)
        if b == 0:
            return None
        tpot = unified(ev, b, s, o)
        d_cap = n_a * b / (o * tpot)
        rate = min(p_cap, d_cap)
        return dict(plan=plan, n_p=n_p, n_a=n_a, n_f=0, batch=b, concurrent=n_a * b, tpot=tpot, tpot_perfect=tpot,
                    ttft=t_prefill + kv_xfer + tpot, tok_s=o * rate,
                    limiter="prefill" if p_cap < d_cap else "decode")
    b = ev.max_batch("attention", s + o)
    if b == 0:
        return None
    p = afd_point(ev, ev, batch=b, prompt=s, decode_len=o, bw=bw, alpha=alpha, n_attn=n_a, n_ffn=n_f, microbatches=2)
    res = {}
    for sched in ("no_overlap", "perfect_overlap", "pingpong"):
        d_cap = n_a * b / (o * p[sched])
        res[sched] = (o * min(p_cap, d_cap), "prefill" if p_cap < d_cap else "decode")
    return dict(plan=plan, n_p=n_p, n_a=n_a, n_f=n_f, batch=b, concurrent=n_a * b,
                tpot=p["no_overlap"], tpot_perfect=p["perfect_overlap"], tpot_pingpong=p["pingpong"],
                ttft=t_prefill + kv_xfer + p["no_overlap"],
                tok_s=res["no_overlap"][0], tok_s_perfect=res["perfect_overlap"][0], tok_s_pingpong=res["pingpong"][0],
                limiter=res["no_overlap"][1], bottleneck=p["bottleneck"])


def cs8_cluster():
    ev = EV["fused"]
    rows = []
    for s, o, bw_gb, a_us in itertools.product((1024, 32768), (32, 128), (25, 400), (1, 20)):
        bw, alpha = bw_gb * GB, a_us * US
        named = {
            "Unified 8x(P+A+F)": cluster_point(ev, "unified", 0, 8, 0, s, o, bw, alpha),
            "P/D 2P+6(A+F)": cluster_point(ev, "pd", 2, 6, 0, s, o, bw, alpha),
            "P/A/F 2P+3A+3F": cluster_point(ev, "pafd", 2, 3, 3, s, o, bw, alpha),
        }
        best_pd = max((cluster_point(ev, "pd", p, 8 - p, 0, s, o, bw, alpha) for p in range(1, 8)),
                      key=lambda r: r["tok_s"] if r else -1)
        cands = []
        for n_p in range(1, 7):
            for n_f in range(1, 8 - n_p):
                n_a = 8 - n_p - n_f
                if n_a >= 1:
                    r = cluster_point(ev, "pafd", n_p, n_a, n_f, s, o, bw, alpha)
                    if r:
                        cands.append(r)
        best_pafd = max(cands, key=lambda r: r["tok_s_pingpong"]) if cands else None
        named[f"best P/D ({best_pd['n_p']}P+{best_pd['n_a']}D)"] = best_pd
        if best_pafd:
            named[f"best P/A/F ({best_pafd['n_p']}P+{best_pafd['n_a']}A+{best_pafd['n_f']}F)"] = best_pafd
        for name, r in named.items():
            if r:
                rows.append(dict(prompt=s, out=o, bw_gb=bw_gb, alpha_us=a_us, config=name, **r))
    return rows


def cs9_output_length():
    """Output length decides who wins: prefill-heavy -> Unified, decode-heavy -> P/A/F."""
    ev = EV["fused"]
    bw, alpha = EVAL_BW, EVAL_ALPHA
    rows = []
    for s, o in itertools.product((1024, 8192), (32, 128, 512, 1024, 2048)):
        cands = {"Unified": cluster_point(ev, "unified", 0, 8, 0, s, o, bw, alpha)}
        cands["best P/D"] = max((cluster_point(ev, "pd", p, 8 - p, 0, s, o, bw, alpha) for p in range(1, 8)),
                                key=lambda r: r["tok_s"] if r else -1)
        pafd = [cluster_point(ev, "pafd", n_p, 8 - n_p - n_f, n_f, s, o, bw, alpha)
                for n_p in range(1, 7) for n_f in range(1, 8 - n_p) if 8 - n_p - n_f >= 1]
        cands["best P/A/F (ping-pong)"] = max((r for r in pafd if r), key=lambda r: r["tok_s_pingpong"])
        cands["best P/A/F (no overlap)"] = max((r for r in pafd if r), key=lambda r: r["tok_s"])
        for name, r in cands.items():
            tok = r.get("tok_s_pingpong", r["tok_s"]) if "ping" in name else r["tok_s"]
            rows.append(dict(prompt=s, out=o, config=name, tok_s_eff=tok, **r))
    return rows


CASES = {
    "cs1": cs1_required_eval, "cs2": cs2_batch_sweep, "cs3": cs3_microbatches, "cs4": cs4_link,
    "cs5": cs5_context, "cs6": cs6_af_ratio, "cs7": cs7_hardware, "cs8": cs8_cluster, "cs9": cs9_output_length,
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    path = os.path.join(ROOT, "afd", "results", "case_studies.json")
    results = json.load(open(path)) if os.path.exists(path) else {}
    names = [n for n in CASES if not args.only or n in args.only.split(",")]
    for name in names:
        t0 = time.time()
        results[name] = CASES[name]()
        print(f"{name} done in {time.time() - t0:.1f}s", flush=True)
        json.dump(results, open(path, "w"), indent=1, default=float)
    print("wrote", path)
