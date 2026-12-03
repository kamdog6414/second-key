# INITIAL PIN - Trajectory Reflection
Date: 2026-12-01
Pin: receipts/initial-pin-20261201-170000Z/
Graph: outputs/capability-graph.html

## What "initial" means

This pin fixes the first moment where the project stopped being a
single-image generator and became a replayable video system.

At start: cathedral_generator.py v1 (140x56 rainbow), one image,
HTML/PNG/TXT, no temporal axis, no learned encoder, no benchmark,
no edge artifact. ascii_forge.py could check/build/receipt one
image. That was the ceiling: a beautiful but static ASCII picture.

Now: ascii_video_encoder 5 phases, 70 frames at 120x48 hold6 morph8,
98,649 param Depthwise-Separable CNN + GRU to 128-D, 6.04 ms encode,
393 KB ONNX checker-passed, Merkle-chained receipts, industry
catalog (12 datasets) and benchmark_opt.json 8 categories.

The graph in capability-graph.html is the evidence. Eight axes
scored then vs now. Then averaged 1.1/10. Now averages 9.0/10.
The jump is not tuning. It is new capability classes appearing
that did not exist before.

## How this benchmark defines trajectory

A pin is a return point, not a summary. The trajectory after
2026-12-01 is constrained by the measurements in the pin:

- Grid bypass 12x (69,120 px saved per frame) means any future
  work must treat (H,W) floats as the canonical carrier, not
  rendered pixels. Renderer is for eyes; encoder is for machines.
- 6.04 ms encode and 1.07 ms ONNX means batch retrieval over
  10k frames is ~1 ms brute force. Scale path is indexing, not
  bigger encoder.
- INT8 cosine 0.999988 means quantization is a deployment
  decision, not a research risk. Ship INT8 per-channel.
- 70-frame GOP (38 I, 32 P) with STTF 1.84x means temporal
  redundancy is the next lever for 10K flywheel, not spatial
  widening.
- Dual-channel second-key (density + 5x7 bitmap) on same HxW
  with byte ceiling 126 is the moat. No public set has it.
  Keep it.

Trajectory from here is therefore three threads:

1. Closed-loop flywheel: parametric generator -> synthetic pairs
   -> InfoNCE + MSE training -> Ember-graded difficulty ->
   reseeding. 10K sequences x 14 frames = 140k grids = 200 MB.
2. Memory tiers: hot last N holds, warm 128-D .npy embeddings,
   cold frames.txt + receipts chain. Retrieval replaces
   summarization (memex principle, 40% flip avoided).
3. Edge + ground: INT8 ONNX -> CoreML/TFLite, plus GUI/document
   ASCII renderer to bring ScreenSpot-style grounding into
   pure ASCII so Ember can do computer-use at $0.10/M.

## Proposed uses and developments (from pin forward)

### Immediate (P0 ship now)
- Atomic build: audit -> encode -> train-demo -> export-onnx
  all remain passing on torch 2.2.2 CPU. Gate every PR on
  these four plus merkle verify.
- Ship ForgeAdapter STTF as default: CNN on I-frames only,
  P = lerp. Validates cosine >0.99.
- Ship vectorized matrix_to_frame_str for batch >100.

### Near-term (P1 this week)
- INT8 QAT per-channel with bounded activations [-1,1].
  Report cosine per step. ONNX flag --int8 --per-channel.
- Adaptive ramp QP per scene: 20-char cathedral/vault,
  10-char forge/wave. Bitrate report per scene: 1.935M vs
  2.016M all-20 vs 1.613M all-10.
- Merkle chain across all receipts: receipts/merkle-audit
  with PROV-O triples (query, source, claim -> source).
- Deterministic replay: record tool-call order, clock,
  seed, model snapshot. replay --dir asserts hash.

### Scaling (P2)
- Tiered ASCII memory retriever: encode --lab . becomes
  retrieval API - cosine top-k over warm embeddings.
 FAISS/HNSW when warm >100k frames.
- Data flywheel to 10K: industry-fetch cifar10/kinetics/
  hmdb subset + synthetic flywheel. Datasets industry.py
  BT.601 + bilinear resize pure-python already done.
- Prune 30-50% + 5 epoch retrain to ship 50k param edge
  for NPU. Grad-accum to 256 effective batch on 8 GB.

### Research moats (P3)
- Triple alignment: vision <-> second-key <-> tool_call
  separate heads after GRU (256 total) after P0-P2.
- ScreenSpot-ASCII: GUI wireframes as density fields +
  5x7 bitmap labels. Evaluate Ember grounding cheaply.
- VS-Bench / VisualAct ASCII games: hold = do nothing,
  morph = act now. Test proactive reasoning.
- Learnable VQ codebook is explicit non-goal: ink-sorted
  byte-legal ramp stays for Ember interpretability.

## Pin discipline

- Nothing before this date may be rewritten. Future divereges.
- Receipt for this pin carries SHA256SUMS.txt and RECEIPT.txt
  with reproduce command. Hash of capability-graph.html is
  the identifier.
- Every future benchmark must be diffed against
  study_resources/benchmark_opt.json, not memory.
- ASCII ceiling 126 stays. No payload smuggling through
  renderer. Deterministic > clever.

---
Generated 2026-12-01 - initial pin - build from here.
Verify: python -m ascii_video_encoder.cli audit --height 48 --width 120
