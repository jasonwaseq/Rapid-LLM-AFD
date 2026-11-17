// Builds the Project 1 (AFD) presentation from afd/deck/deck_data.json.
// Usage: node build_deck.js <path-to-node_modules/pptxgenjs> <out.pptx>
const path = require("path");
const fs = require("fs");
const pptxgen = require(process.argv[2] || "pptxgenjs");
const OUT = process.argv[3] || path.join(__dirname, "AFD_RAPID-LLM.pptx");
const D = JSON.parse(fs.readFileSync(path.join(__dirname, "deck_data.json"), "utf8"));

// ---------------------------------------------------------------- style
const BG = "FAFAFA", INK = "1F2328", MUTED = "5B616B", RULE = "D9DCE0";
const BLUE = "2A78D6", AQUA = "1BAF7A", DARK = "52514E", GRAY = "7D838B";
const A_TINT = "E3EEFB", F_TINT = "FDE9E0", ORANGE = "EB6834", P_TINT = "ECEDEF";
const FONT = "Arial";
const W = 10, H = 5.625, MX = 0.5;

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";
pres.title = "Attention/FFN Disaggregation in RAPID-LLM";
pres.theme = { headFontFace: FONT, bodyFontFace: FONT };

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: BG },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.28, w: W - 2 * MX, h: 0.95,
        fontFace: FONT, fontSize: 24, bold: true, color: INK, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: W - 0.75, y: H - 0.38, w: 0.4, h: 0.25, fontFace: FONT, fontSize: 10, color: GRAY, align: "right" },
});
pres.defineSlideMaster({ title: "TITLE", background: { color: INK }, objects: [] });

const txt = (slide, text, o) => slide.addText(text, Object.assign({ isTextBox: true, fontFace: FONT, color: INK, fontSize: 14, margin: 0, valign: "top" }, o));
const box = (slide, x, y, w, h, fill, o = {}) => slide.addShape(pres.shapes.ROUNDED_RECTANGLE,
  Object.assign({ x, y, w, h, fill: { color: fill }, line: { color: fill }, rectRadius: 0.08 }, o));
const arrow = (slide, x1, y1, x2, y2, color = INK, both = false) => slide.addShape(pres.shapes.LINE, {
  x: Math.min(x1, x2), y: Math.min(y1, y2), w: Math.max(Math.abs(x2 - x1), 0.001), h: Math.max(Math.abs(y2 - y1), 0.001),
  flipH: x2 < x1, flipV: y2 < y1, line: { color, width: 1.75, endArrowType: "triangle", beginArrowType: both ? "triangle" : undefined } });
const footnote = (slide, text) => txt(slide, text, { x: MX, y: H - 0.42, w: W - 2 * MX - 0.6, h: 0.3, fontSize: 10, color: MUTED, valign: "bottom" });
const bullets = (slide, items, o) => slide.addText(items.map((t, i) => {
  const runs = Array.isArray(t) ? t : [{ text: t }];
  return runs.map((r, j) => ({ text: r.text, options: Object.assign({ bullet: j === 0 ? { indent: 12 } : undefined, breakLine: j === runs.length - 1 && i < items.length - 1, bold: !!r.bold, paraSpaceAfter: 6 }, r.o || {}) }));
}).flat(), Object.assign({ isTextBox: true, fontFace: FONT, fontSize: 14, color: INK, margin: 0, valign: "top" }, o));
const content = (title, notes) => { const s = pres.addSlide({ masterName: "CONTENT" }); s.addText(title, { placeholder: "title" }); if (notes) s.addNotes(notes); return s; };
const chartBase = (o) => Object.assign({
  catAxisLabelColor: MUTED, valAxisLabelColor: MUTED, catAxisLabelFontFace: FONT, valAxisLabelFontFace: FONT,
  catAxisLabelFontSize: 11, valAxisLabelFontSize: 11, valGridLine: { color: "E6E8EB", size: 0.75 }, catGridLine: { style: "none" },
  catAxisLineShow: true, catAxisLineColor: RULE, valAxisLineShow: false, legendFontFace: FONT, legendFontSize: 11, legendColor: INK,
  showLegend: true, legendPos: "t", dataLabelFontFace: FONT, dataLabelFontSize: 10, dataLabelColor: INK,
  valAxisTitleFontFace: FONT, valAxisTitleFontSize: 11, valAxisTitleColor: MUTED, catAxisTitleFontFace: FONT,
  catAxisTitleFontSize: 11, catAxisTitleColor: MUTED,
}, o);
const fmt = (x, d = 1) => x.toFixed(d);
const R0 = (a) => a.map((v) => Math.round(v));
const E = Object.fromEntries(D.eval.map((e) => [e.key, e]));

// ---------------------------------------------------------------- 0. title
{
  const s = pres.addSlide({ masterName: "TITLE" });
  txt(s, "ECE201C · PROJECT 1", { x: MX, y: 1.25, w: 9, h: 0.35, fontSize: 14, bold: true, color: "9CC3F0", charSpacing: 2 });
  txt(s, "Attention/FFN Disaggregation in RAPID-LLM", { x: MX, y: 1.7, w: 9, h: 1.4, fontSize: 36, bold: true, color: "FFFFFF" });
  txt(s, "Pricing decode attention and MoE experts on separate GPUs: Qwen3-30B-A3B on A100 80 GB", { x: MX, y: 3.25, w: 8.5, h: 0.8, fontSize: 18, color: "D0D4DA" });
  s.addNotes("Project 1: attention/FFN disaggregation. I added a model of AFD to RAPID-LLM, validated it, and used it to find when splitting attention and experts onto separate GPUs pays off. 12 minutes: 2 concept slides, 4 on modeling, 4 on results.");
}

// ---------------------------------------------------------------- 1. concept: what AFD is
{
  const s = content("Decode attention and MoE experts stress different resources, so AFD gives each its own GPU",
    "Decode has two halves per layer. Attention reads the KV cache, which grows with batch times context. The MoE FFN reads expert weights, which do not grow with batch. On one A100 the 57 GiB of weights leave about 23 GiB for KV. AFD runs prefill on P as usual, ships the prompt KV to A once, and then every layer sends the hidden state, B by H values, from A to F and back. A keeps attention weights, embedding, output head and all KV. F keeps the 128 experts and the router.");
  // flow
  const y0 = 1.45;
  box(s, MX, y0, 1.6, 1.05, P_TINT); txt(s, [{ text: "P · Prefill", options: { bold: true, breakLine: true } }, { text: "whole prompt, full model", options: { fontSize: 12, color: MUTED } }], { x: MX + 0.12, y: y0 + 0.15, w: 1.4, h: 0.8 });
  box(s, 3.05, y0, 2.15, 1.05, A_TINT); txt(s, [{ text: "A · Attention", options: { bold: true, breakLine: true } }, { text: "QKV, attention, O-proj, KV cache", options: { fontSize: 12, color: MUTED } }], { x: 3.17, y: y0 + 0.15, w: 1.95, h: 0.8 });
  box(s, 6.75, y0, 2.75, 1.05, F_TINT); txt(s, [{ text: "F · FFN (experts)", options: { bold: true, breakLine: true } }, { text: "router + 128 experts, top-8", options: { fontSize: 12, color: MUTED } }], { x: 6.87, y: y0 + 0.15, w: 2.5, h: 0.8 });
  arrow(s, MX + 1.65, y0 + 0.52, 3.0, y0 + 0.52, MUTED);
  txt(s, "prompt KV\nonce", { x: MX + 1.65, y: y0 + 0.6, w: 0.85, h: 0.45, fontSize: 11, color: MUTED, align: "center" });
  arrow(s, 5.25, y0 + 0.35, 6.7, y0 + 0.35, BLUE);
  arrow(s, 6.7, y0 + 0.7, 5.25, y0 + 0.7, ORANGE);
  txt(s, "B × H each way, every layer", { x: 5.1, y: y0 - 0.32, w: 1.75, h: 0.55, fontSize: 11, color: MUTED, align: "center", valign: "bottom" });
  // memory bars to scale (80 GiB = 7.3 in)
  const bx = 2.0, bw = 7.5, sc = bw / 80, by = 3.0, bh = 0.42, gap = 0.62;
  const rows = [
    ["One GPU", [[56.9, "weights 56.9 GiB", "C9CDD3", INK], [23.1, "KV room 23 GiB", A_TINT, INK]]],
    ["A GPU", [[2.9, "", "C9CDD3", INK], [77.1, "KV room 77 GiB (3.3× more sequences)", A_TINT, INK]]],
    ["F GPU", [[54.0, "experts 54.0 GiB", "F6C4AE", INK], [26.0, "unused 26 GiB", "FFFFFF", MUTED]]],
  ];
  rows.forEach(([label, segs], i) => {
    const y = by + i * gap;
    txt(s, label, { x: MX, y: y + 0.08, w: 1.4, h: 0.3, fontSize: 14, bold: true });
    let x = bx;
    segs.forEach(([gib, lab, fill, col]) => {
      const w = gib * sc;
      s.addShape(pres.shapes.RECTANGLE, { x, y, w: w - 0.02, h: bh, fill: { color: fill }, line: { color: fill === "FFFFFF" ? RULE : fill, width: 0.75 } });
      if (lab) txt(s, lab, { x: x + 0.1, y: y + 0.09, w: w - 0.2, h: 0.28, fontSize: 12, color: col });
      x += w;
    });
  });
  txt(s, "2.9 GiB attention + embedding/head", { x: bx, y: by + gap + bh + 0.02, w: 3.2, h: 0.22, fontSize: 10, color: MUTED });
  footnote(s, "Qwen3-30B-A3B, BF16, one A100 80 GB (80 GiB). KV = 2 KiB per token per layer, 48 layers.");
}

// ---------------------------------------------------------------- 2. concept: transfers and schedules
{
  const e = E.o256;
  const s = content("Each token crosses the A–F link 96 times; the schedule decides whether that cost hides",
    "Per layer, the hidden state goes A to F and back. At batch 32 that is 128 KiB per hop: 5 microseconds of latency plus 1.3 of bandwidth at 100 GB/s, 6.3 microseconds. 48 layers times 2 hops is 96 hops, 0.61 ms per token if nothing overlaps. Three schedules: no overlap, where A waits for F; perfect overlap, the slowest of A, F and the link, which is an upper bound; and ping-pong with m micro-batches, which is what MegaScale-Infer actually runs and what I model as the realistic case.");
  // math card
  box(s, MX, 1.4, 3.6, 3.55, "FFFFFF", { line: { color: RULE, width: 0.75 } });
  txt(s, "Per decode step, batch 32", { x: MX + 0.2, y: 1.55, w: 3.2, h: 0.3, fontSize: 14, bold: true });
  const lines = [
    ["One hop", "B·H·s = 32·2048·2 B = 128 KiB"],
    ["t_c", `α + bytes/BW = 5 + 1.3 = ${fmt(e.tc, 1)} µs`],
    ["Hops per token", "2 × 48 layers = 96"],
    ["Serial link time", `${fmt(96 * e.tc / 1000, 2)} ms per token`],
    ["Prompt KV, P→A", `6 GiB once: ${fmt(e.kv, 0)} ms`],
  ];
  lines.forEach(([k, v], i) => {
    txt(s, k, { x: MX + 0.2, y: 2.0 + i * 0.56, w: 3.2, h: 0.25, fontSize: 12, color: MUTED });
    txt(s, v, { x: MX + 0.2, y: 2.22 + i * 0.56, w: 3.25, h: 0.28, fontSize: 14, bold: true });
  });
  // timelines
  const tx = 4.5, tw = 5.0, u = tw / 11.5;
  const lane = (y, label, segs, note) => {
    txt(s, label, { x: tx, y, w: tw, h: 0.3, fontSize: 14, bold: true });
    segs.forEach(([row, start, len, fill, t]) => {
      const yy = y + 0.36 + row * 0.3;
      s.addShape(pres.shapes.RECTANGLE, { x: tx + start * u, y: yy, w: len * u - 0.03, h: 0.25, fill: { color: fill }, line: { color: fill } });
      if (t) txt(s, t, { x: tx + start * u, y: yy + 0.03, w: len * u - 0.03, h: 0.2, fontSize: 10, align: "center", color: INK });
    });
    if (note) txt(s, note, { x: tx, y: y + 0.36 + 2 * 0.3 + 0.02, w: tw, h: 0.24, fontSize: 11, color: MUTED });
  };
  lane(1.4, "No overlap: A waits for F", [[0, 0, 2, "B9D3F2", "A"], [0, 2, 0.6, "DDE0E4", "c"], [1, 2.6, 6, "F6C4AE", "F"], [1, 8.6, 0.6, "DDE0E4", "c"], [0, 9.2, 2, "B9D3F2", "A"]], "L·(t_A + t_F + 2t_c) + head");
  lane(2.62, "Perfect overlap: bound", [[0, 0, 6, "B9D3F2", "A busy"], [1, 0, 6, "F6C4AE", "F busy"]], "max(A, F, link): upper bound, ignores dependencies");
  lane(3.84, "Ping-pong, m = 2 micro-batches", [[0, 0, 2, "B9D3F2", "A₁"], [0, 2, 2, "9CC3F0", "A₂"], [1, 2.3, 3, "F6C4AE", "F₁"], [1, 5.3, 3, "F2A385", "F₂"], [0, 5.6, 2, "B9D3F2", "A₁"]], "L·max(m·R, cycle) + fill; F re-reads weights per micro-batch");
}

// ---------------------------------------------------------------- 3. modeling: code changes
{
  const s = content("We split every decode layer inside RAPID-LLM and price each side with RAPID's own graph executor",
    "The surgery is in _build_decode_transformer_results. The attention side is LN1, QKV, attention, O-proj and residual, plus the output head. The FFN side is LN2, router, experts, SwiGLU and residual. At every sampled decode step the decode loop now executes three graphs: the normal step, attention-only and FFN-only. Then it adds the transfers and integrates over decode with RAPID's own trapezoid rule. The memory estimator keeps only what each GPU holds. Checks: A plus F equals the unmodified step to 1e-15, the feature off is byte-identical on all three course models, and there are 10 new unit tests.");
  const steps = [
    ["Split each layer", "inference_timing.py", "A: norm, QKV, attention, O-proj, head\nF: norm, router, experts"],
    ["Run 3 graphs", "simulate_inference_graph.py", "full, A-only and F-only step at each sampled token"],
    ["Add transfers", "afd_model.py", "t_c = α + B·H·s/BW per hop; 3 schedules"],
    ["Size memory", "memory_estimation.py", "A: attention, head, KV\nF: experts, router"],
  ];
  const cw = 2.05, cg = 0.25, cy = 1.4, ch = 1.95;
  steps.forEach(([h, f, b], i) => {
    const x = MX + i * (cw + cg);
    box(s, x, cy, cw, ch, i === 3 ? F_TINT : A_TINT);
    txt(s, `${i + 1}`, { x: x + 0.15, y: cy + 0.12, w: 0.4, h: 0.35, fontSize: 18, bold: true, color: BLUE });
    txt(s, h, { x: x + 0.15, y: cy + 0.5, w: cw - 0.3, h: 0.3, fontSize: 14, bold: true });
    txt(s, f, { x: x + 0.15, y: cy + 0.85, w: cw - 0.2, h: 0.25, fontSize: 9, color: MUTED });
    txt(s, b, { x: x + 0.15, y: cy + 1.15, w: cw - 0.25, h: 0.7, fontSize: 12 });
    if (i < 3) arrow(s, x + cw + 0.02, cy + ch / 2, x + cw + cg - 0.02, cy + ch / 2, MUTED);
  });
  // checks
  const ky = 3.6;
  const checks = [
    [`${(1.27e-15).toExponential(1)}`, "max relative error: A + F on one GPU, free link, vs unmodified step"],
    ["0 bytes", "changed with AFD off: stdout, results and memory files of 3 course models"],
    ["0.0", "relative error of the sweep harness vs full run_perf runs (27 step timings)"],
  ];
  checks.forEach(([big, lab], i) => {
    const x = MX + i * 3.05;
    txt(s, big, { x, y: ky, w: 2.8, h: 0.5, fontSize: 26, bold: true, color: BLUE });
    txt(s, lab, { x, y: ky + 0.55, w: 2.75, h: 0.6, fontSize: 12, color: MUTED });
  });
  footnote(s, "Switched on by project_param.afd in the model YAML; off by default. 10 new pytest tests pass with the existing suite (47 passed).");
}

// ---------------------------------------------------------------- 4. modeling: memory / max batch
{
  const rows = D.cs5.fused;
  const s = content("Without expert weights, the attention GPU holds 3.3× more sequences at every prompt length",
    "Max batch is the largest batch whose decode peak fits in 80 GiB at the final context, found by bisection on RAPID's memory replay. Peak memory is affine in batch, so two probes give the guess and the replay confirms it. The A GPU holds 3.3 to 3.6 times more sequences than one unified GPU at every prompt length. F holds no KV, so its batch is limited only by activations, above 65 thousand. At 32K prompts even the A GPU holds only 25 sequences: that is where AFD's advantage runs out.");
  const labels = rows.map((r) => (r.prompt >= 1024 ? `${r.prompt / 1024}K` : `${r.prompt}`));
  s.addChart(pres.charts.BAR, [
    { name: "One GPU (unified)", labels, values: R0(rows.map((r) => r.max_batch_unified)) },
    { name: "A GPU (attention only)", labels, values: R0(rows.map((r) => r.max_batch_attn)) },
  ], chartBase({ x: MX, y: 1.35, w: 5.9, h: 3.75, barDir: "col", barGapWidthPct: 60, chartColors: [GRAY, BLUE],
    showValue: true, dataLabelPosition: "outEnd", valAxisLabelFormatCode: "0", valAxisHidden: true, valGridLine: { style: "none" },
    showCatAxisTitle: true, catAxisTitle: "Prompt length (output 256 tokens)" }));
  bullets(s, [
    [{ text: "A GPU: ", bold: true }, { text: "2.9 GiB of weights (attention 1.7, embedding + head 1.2) plus KV" }],
    [{ text: "F GPU: ", bold: true }, { text: "54.0 GiB of experts, no KV; batch limit above 65K" }],
    [{ text: "Unified: ", bold: true }, { text: "56.9 GiB of weights leaves 23 GiB for KV" }],
    [{ text: "At 32K prompts ", bold: true }, { text: "the A GPU still fits only 25 sequences" }],
  ], { x: 6.7, y: 1.55, w: 2.85, h: 3.4 });
  footnote(s, "Largest batch with decode peak ≤ 80 GiB at final context; bisection on RAPID's memory replay.");
}

// ---------------------------------------------------------------- 5. modeling: MoE kernel validation
{
  const V = D.validation.filter((v) => v.model === "Qwen3-30B-A3B");
  const prompts = [1, 6144, 14336];
  const get = (p, pr) => V.find((v) => v.prompt === p && v.pricing === pr);
  const labels = prompts.map((p) => (p === 1 ? "1-token prompt" : `${(p / 1024).toFixed(0)}K prompt`));
  const s = content("Stock RAPID prices this MoE 94% too slow; an opt-in fused-MoE model brings it within 27%",
    "Before trusting any AFD number I checked the F side. Qwen publishes batch-1 speeds for Qwen3-30B-A3B on one H20 with SGLang. Stock RAPID is 94 percent too slow, because it pads every token to all 128 experts and launches 128 separate GEMMs per matrix at 9 microseconds each. I added an opt-in moe_kernel option: one grouped GEMM launch, and only the experts that receive tokens are read, E times 1 minus (1 minus k over E) to the T. Error drops to 20 to 27 percent. Dense Qwen3-8B on the same H20 description is plus 30 percent, so the MoE is now inside RAPID's own error band. I report both pricings in the results.");
  s.addChart(pres.charts.BAR, [
    { name: "Published (Qwen, H20)", labels, values: R0(prompts.map((p) => get(p, "stock RAPID").ref_tok_s)) },
    { name: "Stock RAPID", labels, values: R0(prompts.map((p) => get(p, "stock RAPID").rapid_tok_s)) },
    { name: "With fused-MoE option", labels, values: R0(prompts.map((p) => get(p, "fused-MoE option").rapid_tok_s)) },
  ], chartBase({ x: MX, y: 1.35, w: 5.6, h: 3.7, barDir: "col", barGapWidthPct: 50, chartColors: [DARK, GRAY, BLUE],
    showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0", valAxisHidden: true, valGridLine: { style: "none" },
    showValAxisTitle: false }));
  bullets(s, [
    [{ text: "Stock: −93 to −95%. ", bold: true }, { text: "Pads to all 128 experts and launches 128 GEMMs (9 µs each)" }],
    [{ text: "Fused: −20 to −27%. ", bold: true }, { text: "Reads E·(1−(1−k/E)^T) experts in one grouped launch" }],
    [{ text: "Reference band: ", bold: true }, { text: "dense Qwen3-8B on the same H20 model is +29 to +33%" }],
  ], { x: 6.4, y: 1.55, w: 3.1, h: 3.4 });
  footnote(s, "Tokens/s = (prompt + 2,048 generated) / total time, batch 1. Source: Qwen speed benchmark, SGLang 0.4.6, NVIDIA H20 96 GB (qwen.readthedocs.io).");
}

// ---------------------------------------------------------------- 6. modeling: assumptions
{
  const s = content("Six assumptions define the AFD model; five are switches in the model YAML",
    "These are the choices behind every number. The output head sits on A, the router on F, so only B by H crosses the link. The link is full duplex with alpha plus bytes over bandwidth per message. The prompt KV is sent once, layer by layer, after prefill. Perfect overlap is an upper bound; ping-pong is the realistic schedule. A is sized at the final context. The cluster study is a steady-state model with identical requests and experts split evenly across F GPUs; it ignores queueing.");
  const rows = [
    ["Assumption", "Choice", "Setting"],
    ["Placement", "Embedding + output head on A; router on F; only B×H crosses", "lm_head_on"],
    ["A–F link", "Full duplex; α + bytes/BW per message; 100 GB/s, 5 µs", "link_bandwidth, link_latency"],
    ["Prompt KV", "P→A once after prefill, one message per layer, not overlapped", "kv_handoff"],
    ["Overlap", "Perfect = max(A, F, link); ping-pong = L·max(m·R, cycle) + fill", "microbatches"],
    ["Memory", "A sized at final context S+O; F holds no KV", "max_batch_search"],
    ["Cluster", "Steady state, identical requests, experts EP-split over F GPUs, no queueing", "afd/case_studies.py"],
  ];
  s.addTable(rows.map((r, i) => r.map((c, j) => ({ text: c, options: {
    bold: i === 0 || j === 0, fontFace: j === 2 && i > 0 ? "Courier New" : FONT, fontSize: j === 2 && i > 0 ? 12 : 13, color: i === 0 ? MUTED : INK,
    border: [{ type: "none" }, { type: "none" }, { pt: i === 0 ? 1 : 0.5, color: i === 0 ? GRAY : RULE }, { type: "none" }], valign: "middle" } }))),
    { x: MX, y: 1.4, w: W - 2 * MX, colW: [1.4, 5.15, 2.45], rowH: 0.47, margin: [0.03, 0.08, 0.03, 0.08] });
}

// ---------------------------------------------------------------- 7. results: required evaluation
{
  const s = content("At batch 32 AFD barely moves latency: no overlap costs 0.6 ms per token, perfect overlap saves 7–26%",
    "This is the required evaluation: batch 32, 2048-token prompt, 128 and 256 output tokens, 100 GB/s and 5 microseconds. Without overlap AFD adds the 96 transfers, 0.6 ms per token. With perfect overlap the step time is the FFN busy time: at batch 32 the experts dominate, 2,970 microseconds per layer versus 198 for attention in stock RAPID, or 610 with the fused-MoE option. So overlap saves 7 percent stock and 26 percent fused. TTFT grows by the 65 ms KV hand-off. The real benefit is memory: 365 sequences fit on A versus 109 on one GPU.");
  const cols = ["o128", "o256", "fused_o128", "fused_o256"];
  const head = ["ms per token unless noted", "Stock O=128", "Stock O=256", "Fused O=128", "Fused O=256"];
  const r = (label, f, bold) => [label, ...cols.map((c) => f(E[c]))].map((t, j) => ({ text: t, options: { bold: j === 0 || !!bold, align: j === 0 ? "left" : "right" } }));
  const rows = [
    head.map((t, j) => ({ text: t, options: { bold: true, color: MUTED, align: j === 0 ? "left" : "right" } })),
    r("One GPU (unified)", (e) => fmt(e.unified)),
    r("AFD, no overlap", (e) => fmt(e.noov)),
    r("AFD, perfect overlap", (e) => fmt(e.perf), true),
    r("Busy per token: A / F", (e) => `${fmt(e.A)} / ${fmt(e.F)}`),
    r("TTFT, s: unified → AFD", (e) => `${fmt(e.ttft_u / 1000, 2)} → ${fmt(e.ttft_no / 1000, 2)}`),
    r("Max batch: A GPU vs one GPU", (e) => `${e.bA} vs ${e.bU}`),
  ];
  s.addTable(rows.map((row, i) => row.map((c) => ({ text: c.text, options: Object.assign({ fontFace: FONT, fontSize: 13, color: INK, valign: "middle",
    fill: i === 3 ? { color: A_TINT } : undefined,
    border: [{ type: "none" }, { type: "none" }, { pt: i === 0 ? 1 : 0.5, color: i === 0 ? GRAY : RULE }, { type: "none" }] }, c.options) }))),
    { x: MX, y: 1.4, w: W - 2 * MX, colW: [2.9, 1.525, 1.525, 1.525, 1.525], rowH: 0.42, margin: [0.03, 0.08, 0.03, 0.08] });
  txt(s, `Per layer at step 0: t_A = ${fmt(E.o256.tA, 0)} µs, t_F = ${fmt(E.o256.tF, 0)} µs stock / ${fmt(E.fused_o256.tF, 0)} µs fused, t_c = ${fmt(E.o256.tc, 1)} µs. At batch 32 both pricings are FFN-bound.`,
    { x: MX, y: 4.5, w: W - 2 * MX, h: 0.5, fontSize: 13, color: INK });
  footnote(s, "Qwen3-30B-A3B, batch 32, prompt 2,048, link 100 GB/s, α = 5 µs. TTFT includes the 65 ms prompt-KV hand-off. Fused = opt-in fused-MoE kernel model.");
}

// ---------------------------------------------------------------- 8. results: A:F ratio
{
  const c = D.cs6;
  const labels = c.rows.map((r) => `${r.n_attn}`);
  const uni = c.unified_tok_s_gpu;
  const s = content("Five attention GPUs per FFN GPU reach 2.4× the tokens/s per GPU of a unified GPU",
    "Now each A GPU runs its full 365 sequences. With one A per F, A is the bottleneck at 64 ms per step while F needs only 34, so throughput per GPU is 1.44 times unified with perfect overlap. Adding A GPUs spreads the F weight reads over more tokens. At five A GPUs per F, perfect overlap gives 4,750 tokens per second per GPU, 2.4 times the unified 1,980. Ping-pong with 2 micro-batches stays within 15 percent of perfect. No overlap still gains 1.4 times. At six A GPUs the F batch passes 2,190 tokens, each expert crosses a 128-row tile boundary, F time doubles and the gain falls. That is where one F GPU saturates. Past that point ping-pong edges above the full-batch perfect-overlap line because each half-batch stays under the tile boundary.");
  s.addChart(pres.charts.LINE, [
    { name: "Perfect overlap", labels, values: R0(c.rows.map((r) => r.tok_s_gpu_perfect)) },
    { name: "Ping-pong, m = 2", labels, values: R0(c.rows.map((r) => r.tok_s_gpu_pingpong2)) },
    { name: "No overlap", labels, values: R0(c.rows.map((r) => r.tok_s_gpu_no_overlap)) },
    { name: "One GPU (unified)", labels, values: R0(c.rows.map(() => uni)) },
  ], chartBase({ x: MX, y: 1.35, w: 6.0, h: 3.75, chartColors: [BLUE, AQUA, DARK, GRAY], lineSize: 2, lineDataSymbolSize: 7,
    lineDataSymbol: "circle", valAxisLabelFormatCode: "#,##0", showCatAxisTitle: true, catAxisTitle: "Attention GPUs per FFN GPU (each at 365 sequences)",
    showValAxisTitle: true, valAxisTitle: "Output tokens/s per GPU", valAxisMinVal: 0 }));
  txt(s, [{ text: "2.4×", options: { fontSize: 40, bold: true, color: BLUE, breakLine: true } },
    { text: `${Math.round(c.rows[4].tok_s_gpu_perfect).toLocaleString("en-US")} vs ${Math.round(uni).toLocaleString("en-US")} tok/s per GPU at 5A + 1F, perfect overlap`, options: { fontSize: 13, color: MUTED } }],
    { x: 6.85, y: 1.45, w: 2.65, h: 1.5 });
  bullets(s, [
    [{ text: "1A + 1F: ", bold: true }, { text: "1.44× (A-bound, 64 vs 34 ms)" }],
    [{ text: "Ping-pong ", bold: true }, { text: "within 15% of perfect up to 5A" }],
    [{ text: "6+ A GPUs: ", bold: true }, { text: "F passes 2,190 tokens and its time doubles" }],
  ], { x: 6.85, y: 3.15, w: 2.65, h: 1.9, fontSize: 13 });
  footnote(s, "Fused-MoE pricing, prompt 2,048, output 256, 100 GB/s, α = 5 µs. Stock pricing peaks at 3.2× (perfect) because its F side is slower.");
}

// ---------------------------------------------------------------- 9. results: 8-GPU cluster
{
  const rows = D.cs9.filter((r) => r.prompt === 1024);
  const outs = [32, 128, 512, 1024, 2048];
  const pick = (cfg) => outs.map((o) => rows.find((r) => r.out === o && r.config === cfg).tok_s_eff);
  const plan = (o) => { const r = rows.find((x) => x.out === o && x.config === "best P/A/F (ping-pong)"); return `${r.n_p}P+${r.n_a}A+${r.n_f}F`; };
  const labels = outs.map((o) => `O = ${o}`);
  const s = content("On 8 GPUs, a P/A/F split wins once outputs pass 128 tokens and doubles throughput at 2K",
    "This is the slide-8 question on 8 GPUs: unified, prefill/decode split, and three pools, with the best assignment searched for each workload. Here the prompt is 1K and the output length varies. With 32 output tokens the work is mostly prefill, so unified wins because all eight GPUs prefill. From 128 tokens on, the best P/A/F split wins: 1.15 times at 128, 1.56 at 512 and 2.0 at 2,048. The best plan moves from five prefill GPUs to one as outputs grow; at 512 and 1,024 outputs the P/A/F plans are capped by their prefill GPUs, which is why those bars are equal. Disaggregated TTFT is 0.6 to 0.7 s versus 3 to 8 s for batch-synchronous unified serving. Link bandwidth from 25 to 400 GB/s changes throughput by under 1 percent; it only moves TTFT.");
  s.addChart(pres.charts.BAR, [
    { name: "Unified 8×(P+A+F)", labels, values: R0(pick("Unified")) },
    { name: "Best P/D split", labels, values: R0(pick("best P/D")) },
    { name: "Best P/A/F split (ping-pong)", labels, values: R0(pick("best P/A/F (ping-pong)")) },
  ], chartBase({ x: MX, y: 1.35, w: 6.1, h: 3.75, barDir: "col", barGapWidthPct: 45, chartColors: [GRAY, DARK, BLUE],
    valAxisLabelFormatCode: "#,##0", showValAxisTitle: true, valAxisTitle: "Output tokens/s, 8 GPUs", valAxisMinVal: 0 }));
  bullets(s, [
    [{ text: "O = 32: ", bold: true }, { text: "prefill-bound, unified wins (6.0K vs 5.6K)" }],
    [{ text: "O = 2,048: ", bold: true }, { text: `2.0× unified with ${plan(2048)}` }],
    [{ text: "TTFT: ", bold: true }, { text: "0.6–0.7 s split vs 2.9–8.2 s unified" }],
    [{ text: "Link 25 → 400 GB/s: ", bold: true }, { text: "under 1% change in throughput" }],
  ], { x: 6.95, y: 1.55, w: 2.55, h: 3.4, fontSize: 13 });
  footnote(s, "Prompt 1,024, A100 80 GB, fused-MoE pricing, 100 GB/s, α = 5 µs. Best split searched over all 8-GPU assignments; steady state, no queueing.");
}

// ---------------------------------------------------------------- 10. results: ablations / limits
{
  const r5 = D.cs5.fused;
  const labels = r5.map((r) => `${r.prompt / 1024}K`);
  const s = content("The gain shrinks to 1.16× at 32K prompts, and faster F hardware only helps small batches",
    "Ablations. Left: one A plus one F at their largest batch versus one unified GPU, per GPU, as prompts grow. The gain is 1.3 to 1.5 times up to 8K and falls to 1.16 at 32K, because the A GPU then holds only 25 sequences and is KV-bandwidth bound. Right: hardware and link what-ifs. Giving the F GPU four times the HBM bandwidth halves latency at batch 32, from 40 to 22 ms, but does nothing at batch 365 where A is the bottleneck; an H100 on the A side cuts that step from 64 to 45 ms. Sweeping the link from 6 to 900 GB/s and alpha from 1 to 50 microseconds never makes the link the bottleneck: B by H messages are small. So the levers are KV capacity and bandwidth on A, and the A to F ratio.");
  s.addChart(pres.charts.LINE, [
    { name: "1A+1F, perfect overlap", labels, values: R0(r5.map((r) => r.afd_tok_s_gpu_perfect)) },
    { name: "1A+1F, ping-pong m = 2", labels, values: R0(r5.map((r) => r.afd_tok_s_gpu_pingpong2)) },
    { name: "One GPU (unified)", labels, values: R0(r5.map((r) => r.unified_tok_s_gpu)) },
  ], chartBase({ x: MX, y: 1.35, w: 5.0, h: 3.75, chartColors: [BLUE, AQUA, GRAY], lineSize: 2, lineDataSymbol: "circle", lineDataSymbolSize: 7,
    valAxisLabelFormatCode: "#,##0", showCatAxisTitle: true, catAxisTitle: "Prompt length (output 256, max batch)", showValAxisTitle: true,
    valAxisTitle: "Output tokens/s per GPU", valAxisMinVal: 0 }));
  const c7 = D.cs7.rows;
  const g = (v, b, k) => c7.find((r) => r.variant === v && r.batch === b)[k] * 1e3;
  const rows = [
    ["Step time, ms (perfect overlap)", "B = 32", "B = 365"],
    ["A100 A + A100 F", fmt(g("A100 A + A100 F", 32, "perfect_overlap")), fmt(g("A100 A + A100 F", 365, "perfect_overlap"))],
    ["F with 4× HBM bandwidth", fmt(g("A100 A + F w/ 4x HBM BW", 32, "perfect_overlap")), fmt(g("A100 A + F w/ 4x HBM BW", 365, "perfect_overlap"))],
    ["H100 as F", fmt(g("A100 A + H100 F", 32, "perfect_overlap")), fmt(g("A100 A + H100 F", 365, "perfect_overlap"))],
    ["H100 as A", fmt(g("H100 A + A100 F", 32, "perfect_overlap")), fmt(g("H100 A + A100 F", 365, "perfect_overlap"))],
  ];
  s.addTable(rows.map((row, i) => row.map((t, j) => ({ text: t, options: { fontFace: FONT, fontSize: 12, bold: i === 0 || j === 0, color: i === 0 ? MUTED : INK,
    align: j === 0 ? "left" : "right", valign: "middle", border: [{ type: "none" }, { type: "none" }, { pt: i === 0 ? 1 : 0.5, color: i === 0 ? GRAY : RULE }, { type: "none" }] } }))),
    { x: 5.75, y: 1.45, w: 3.75, colW: [2.15, 0.8, 0.8], rowH: 0.38, margin: [0.03, 0.06, 0.03, 0.06] });
  bullets(s, [
    [{ text: "Link 6–900 GB/s, α 1–50 µs: ", bold: true }, { text: "never the bottleneck; no-overlap cost 98–126 ms at B = 365" }],
  ], { x: 5.75, y: 3.65, w: 3.75, h: 0.9, fontSize: 12 });
  footnote(s, "Fused-MoE pricing, prompt 2,048 unless noted, output 256, 100 GB/s, α = 5 µs. HBM what-ifs change only F's DRAM bandwidth.");
}

pres.writeFile({ fileName: OUT }).then((f) => console.log("wrote", f));
