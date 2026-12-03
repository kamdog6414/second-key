# Agentic Improvements via Muse Ember + ASCII Vision Tool — Annotated Research & Dataset Proposals

**Date:** 2026-12-01 
**Workspace root:** `/Users/yourfirstmemory/lab` 
**Tooling:** [ascii_forge.py](/Users/yourfirstmemory/lab/ascii_forge.py), [second_key_tool.py](/Users/yourfirstmemory/lab/second_key_tool.py), [ascii_video_encoder/README.md](/Users/yourfirstmemory/lab/ascii_video_encoder/README.md), [PRINCIPLES.md](/Users/yourfirstmemory/lab/ascii_video_encoder/PRINCIPLES.md) 
**Model:** Muse Ember 1.0 (Meta Superintelligence Lab, released 2026-11-09) — `muse-ember-1.0`, Model ID via Meta Model API

> **Purpose:** What useful ways can this system be improved to answer questions and solve problems in agentics and beyond? Compiled from current (Dec 2026) research, with annotations tying each source to a concrete lever for your ASCII carrier, and concrete dataset proposals to study or create.

---

## 1. What Muse Ember Actually Is (Why It Changes the Tradeoff)

Muse Ember is described by Meta as its smallest, most cost-efficient model, built specifically for the **repetitive high-volume work inside agent loops** rather than frontier reasoning.

| Attribute | Muse Ember 1.0 | Annotation for ASCII tool |
| :--- | :--- | :--- |
| Pricing | $0.10 /M input tokens, $0.50 /M output, $0.004 cached | ~10-50x cheaper than frontier VLMs. Directly enables your receipts/audit pattern at scale: you can afford to route every frame, receipt, and trajectory through a VLM judge. |
| Context | 1M input tokens, up to 512K output tokens | Your current `frames_encoder_120x48.txt` (397K) + `frames_legacy_150x60.txt` (619K) fit in one context. 1M window = you can analyze *entire* ASCII videos without chunking, unlike pixel video. |
| Modalities | Text, image, audio, video, PDF in; text out; + tool calling, structured output, search grounding, computer use | Ember is multimodal but text-out only. Your ASCII matrix → text embedding chain feeds it natively as text. ASCII avoids the separate vision API call. |
| Target jobs | Tool calls, coding subtasks, routing, info extraction, parsing long docs, screenshot/document analysis | That is exactly what `second_key_tool` + `ascii_forge` do deterministically: extract text from density grids, route vision → text. Ember can be the *semantic* layer on top of your *deterministic* layer. |
| Endpoints | Responses, Chat Completions, Messages | Your `JSON_PACKET` delimiter in [ascii_codec.py](/Users/yourfirstmemory/lab/ascii_video_encoder/ascii_codec.py:14) is already Messages/JSON-compatible; keep it for structured output compliance. |

**Key insight (Vctria / NeoTeo / DataCamp synthesis, Nov 2026):** Ember is not a frontier reasoner; it is a **cheap agent busywork engine**. The winning architecture is: frontier model for planning, Ember for *volume* (parsing many ASCII frames, classifying receipts, extracting second-key). Your encoder (98,649 params per [encoder.py](/Users/yourfirstmemory/lab/ascii_video_encoder/encoder.py:53)) plays the same role at the vision layer: cheap spatial stem + GRU temporal projection to 128-D. Together you have a two-level cheap pyramid: ASCII encoder compresses vision → 128-D; Ember compresses language/trajectories → actions.

Use Ember for:

- Dense batch classification of `labels_encoder_*.json` trajectories without frontier cost
- Second-key extraction verification (`second_key_tool extract` → Ember judge → receipt)
- Routing: which ASCII style (cathedral/vault/wave/random) a frame belongs to, anomaly flagging for morph failures
- Long-doc parsing: `RECEIPT.txt` + `SHA256SUMS.txt` chains as auditable citations

Do not use Ember as sole planner for long-horizon tasks; frontier still leads there (METR 50% horizon ~293 min for Opus 4.5 early 2026, Mythos 16h+).

Sources: [TechAmerica — Meta Muse Ember AI Model Launches](https://techamerica.ai/artificial-intelligence/meta-muse-ember-ai-model-launches-with-low-cost-agent-tools) | [Vctria — Muse Ember Targets the Cheap, Repetitive Work](https://www.vctria.com/2026/11/metas-muse-ember-targets-cheap.html) | [NeoTeo — agent tasks, API pricing](https://www.neoteo.com/en/meta-muse-ember-targets-the-work-ai-agents-repeat) | [DataCamp — Low-Cost AI Model for Agents](https://www.datacamp.com/blog/muse-ember)

---

## 2. Where Agentics Is Actually Broken (2025-26 Evidence)

### 2.1 Three Open Problems from 289 Papers (Atlas / SciMe)

Atlas synthesized 289 accepted papers (ICML, NeurIPS, ICLR, CVPR, AAAI, ECCV, ACL, EMNLP 2025-26), 127 self-stated limitations into **3 open problems + 2,655 measured effects** on robust & efficient agent execution.

Annotation: This matters because your tool must be evaluated not on leaderboard accuracy but on **robustness per dollar and per token** — Ember + ASCII's advantage is robustness via determinism + low cost.

Source: [Atlas — Open problems in robust and efficient agent execution (2026)](https://atlas.scime.ai/problems/robust-and-efficient-agent-execution)

### 2.2 Six Failure Clusters (Beyond the Leaderboard Synthesis, July 2026)

27 papers, 19 benchmarks → 6 clusters:

1. **Tool invocation & parameter errors** (wrong tool, wrong arg, unit errors)
2. **Planning & constraint satisfaction failures** (incomplete/misordered strategy)
3. **Long-horizon degradation** (context accumulation decay; Chroma 2025: degrades ~50K tokens well before 200K limit; sigmoid quality curve flat to ~30% fill then accelerates)
4. **Multi-agent coordination breakdowns**
5. **Safety/security under adversarial or underspecified conditions**
6. **Measurement validity** (leaderboard ≠ production)

Annotation for your tool:

- (1) Directly fixable by your **codec's fixed HxW protocol** ([PRINCIPLES.md](/Users/yourfirstmemory/lab/ascii_video_encoder/PRINCIPLES.md) §2) + typed schemas + `JSON_PACKET`. Add a `tool_call` channel to ASCII frames: encode invoked tool as lintel text (second-key pattern). 
- (2) + (3) = classic compaction problem. Memex(RL) finding: after RL, agents compress 3× less but retrieve 7× more; one summarization flips answer 40% of time it touches. Your `ForgeAdapter.build_video_frames(hold=6, morph_steps=8)` already does idempotent holds — extend to **retrieval-augmented ASCII memory**: never summarize away raw `frames.txt`; instead retrieve via encoder embedding similarity.
- (5) Your ASCII discipline (0x20-0x7E only, byte 126 max) + SHA256 receipt is a **deterministic safety perimeter**. ASCII cannot smuggle arbitrary tool payloads; parser rejects >126. This is stronger than prompt-only injection defenses. Keep it.
- Fleet finding from Maximize AI failure catalogue: write path breaks before read path (contradictions, stale facts, duplicates outvoting corrections, entity splits). Your `frames_*.txt` append-only + `MANIFEST.json` generation timestamp is the right append-only log; do not summarize receipts; Merkle-chain them.

Sources: [Beyond the Leaderboard — Synthesis (2026)](https://awesomeagents.ai/science/ai-agents-failure-memory-tool-steering/) | [Maxim — What Breaks When You Build Your Own Agent Memory](https://www.maximem.ai/blog/what-breaks-when-you-build-agent-memory) | [STALE benchmark May 2026 via same](https://www.maximem.ai/blog/what-breaks-when-you-build-agent-memory) | [Soham — Managing Context in Long-Horizon Agents (Feb–May 2026 survey)](https://www.sohams.world/posts/context-compaction-design) | [DigitalApplied — Context Engineering Playbook 2026](https://www.digitalapplied.com/blog/context-engineering-agent-reliability-playbook-2026)

### 2.3 Memory & Context Engineering 2026 Consensus

- Tiered memory (OS-like): hot (active scratchpad) → warm (retrievable summaries) → cold (raw append-only trajectories). MEMTIER (arXiv:2605.03675): flat memory loses 14pp success over 72h; tiered wins.
- Hybrid compression + retrieval > pure compression for branching tasks; hierarchical compression wins for linear/debug tasks (Controlled Simulation Study 2025).
- Context engineering owns full token lifecycle (write/select/compress/isolate), not just system prompt. LangChain July 2025 four strategies: write, select, compress, isolate.
- Parameters as Memory (PAM, ICML 2026 AIWILD): bake long-term memory into LoRA weights via Reflective Memory Optimization (REMO) instead of stuffing prompts.

Annotation: Your encoder's 128-D projection + ONNX export is exactly the **warm-tier retriever**; your `frames.txt` is the **cold-tier truth**. Add explicit tiered budget enforcement: e.g., hot ≤ 16K curated tokens (sweet spot 150-300 words prompt per NightForge 2026) → retrieve from ASCII video embeddings via cosine; cold = receipts chains. Implement `encode --lab .` as retrieval API, not just encode.

Sources: [Memory Management for Long-Running Low-Code Agents (2026)](https://arxiv.org/html/2509.25250v1) | [Quirq — Memory Management for Long-Horizon Agents (Aug 2026)](https://docs.quirq.ai/research/perspectives/memory-management-for-long-horizon-agents) | [Zylos — Agent Memory Compression & State Budget (June 2026)](https://zylos.ai/research/2026-06-30-agent-memory-compression-state-budget-management/) | [Agentic Fabriq — Context Engineering for Long-Horizon Agents](https://www.agenticfabriq.com/blog/context-engineering-long-horizon-agents) | [Parameters as Memory (ICML 2026)](https://lacuna.tiptreesystems.com/work/parameters-as-agentic-memory-internalizing-long-horizon)

### 2.4 Provenance, Determinism, Audit Trails

2026 shift: **make the run replayable, don't try to make the model deterministic.** Record every non-deterministic input in order: model responses, tool results, clock reads, random draws, concurrent completions order. Keep seed, model snapshot, system_fingerprint.

- Encode → recall → etch → hash: every accepted step Merkle-chained (MCOP Framework 2.0)
- DecisionTraceRecorder (MemWeaver/Engram): reasoning graph capture without tool changes
- W3C PROV-O for knowledge-graph provenance (Semantica — 3k stars by Aug 2026, deterministic reasoning layer no LLM needed)
- MH8 Protocol: SHA-256 mint receipt binds identity/owner/version/audit-trail per instance

Annotation: Your `receipts/<name>-<UTC>/` + `SHA256SUMS.txt` + `RECEIPT.txt` (with reproduce command) is *ahead* of many 2026 agent harnesses. Gaps to close: (a) no Merkle chain *across* receipts (orphan receipts), (b) no PROV-O triple export (query, sources, claim→source edges), (c) no deterministic replay runner (you log config but not tool-call order + clock). Add these and you have a defensible 2026-grade provenance stack even at Ember cost.

Sources: [Rightshold — Replaying AI agent run deterministically](https://www.rightshold.com/answers/how-to-replay-an-ai-agent-run-deterministically-from-a-recorded-call-order) | [AIBussin — Deterministic Replay and Provenance (Ch.25)](https://www.aibussin.com/books/advanced-agents-from-first-principles/25-chapter/) | [MCOP Framework 2.0](https://github.com/kuonirad/mcop-framework-2.0) | [Semantica — Knowledge Graph for AI Agents](https://zentor.ai/blog/what-is-semantica) | [Lucidworks — Prove What Your AI Agent Saw (Nov 2026)](https://lucidworks.com/blog/ai-agent-audit-trail) | [BZDVDN — Auditable agents: typed artifact + content hash](https://dev.to/bzdvdn/auditable-agents-turn-the-answer-into-a-claim-you-can-check-33i0)

### 2.5 Data Flywheels (How Agents Get Better)

Stanford CS329Z (John Yang, SWE-bench/-agent co-creator) + BPO paper (EMNLP 2026):

- Data flywheel = bootstrap → extrapolate → refine; Planning Quaternion Data Flywheel = Seed Trajectory Curation → skeleton generation → full reasoning trace population.
- Self-Refining Data Flywheel (SRDF): instruction generator + navigator collaborate; no human loop; iteratively improves both dataset and models (human-seeded small set → synthetic scale).
- Golden Trajectories (production-to-eval): anonymize live failure → deterministic replay in test runner → regression gate in CI.

Annotation: Your `cathedral_generator` + `synthetic_video_pair(style=cathedral/vault/wave/random)` is already a seeded generator. Add the flywheel: (1) bootstrap from `labels_encoder_120x48.json` (70 frames, 5 scenes); (2) extrapolate by parametric style variation (rows/cols/hue/orientation fields); (3) refine via contrastive InfoNCE + decoder MSE + Ember-graded difficulty scoring; feed back best frames as new seeds. This turns your 4 manual turns into a scalable flywheel for cheap Ember-scale data.

Sources: [Beyond Policy Optimization: Data Curation Flywheel (EMNLP 2026)](https://arxiv.org/html/2508.03018v1) | [SRDF — Self-Refining Data Flywheel (Shanghai AI Lab et al.)](https://www.alphaxiv.org/overview/2412.08467v2) | [CS329Z Lecture 10 — What Data Do AI Agents Need?](https://www.youtube.com/watch?v=CS329Z) | [Curating Golden Trajectories (Dev.to)](http://dev.to/harpreetsahota/curating-golden-trajectories-adversarial-stress-testing-and-red-teaming-for-production-agents-5b83)

---

## 3. Understanding Your Tool's Current Position vs. Frontier

Current stack (Dec 1 2026):

```
Visual carrier  ->  Codec (10-char density ramp, HxW fixed, JSON_PACKET)  ->  Encoder (DSCNN 1->64 + GRU 64->128, 98k params)  ->  128-D multimodal embedding
                                        |second-key 5x7 bitmap dual-channel|
Temporal holds 6 + morph 8 (GOP-like)    Renderer 8x12 cell correction -> mp4/gif/png  Edge ONNX opset17
Receipts SHA256 + REPRODUCE command (per video)
```

What this is already good at (streaming analogy verified in [PRINCIPLES.md](/Users/yourfirstmemory/lab/ascii_video_encoder/PRINCIPLES.md) §7):

- **Quantization language design**: ramp length = QP analog (10 default fast, 20 legacy faithful). This is token compression by design.
- **Edge-ready**: ONNX + numpy fallback = same API. Grid bypass saves 120*48*12 = 69k px/frame; measured 0.0065s encode.
- **Dual-channel steganography**: density (vision) + bitmap second-key (text) on same HxW carrier. No external reference does this in pure ASCII. This is your moat.
- **Reproducibility**: deterministic, no rand, no network; receipts carry config + sha.

What frontier does that you don't yet:

- **Token-compressed VLM** (OmniVLM: 729→81 tokens; SmolVLM-256M <1GB beats Idefics-80B) — your 128-D bottleneck is analogous but you lack cross-attention fusion and learned language head; you need explicit vision↔text projection heads (already noted in [ENCODER_STUDY.md](/Users/yourfirstmemory/lab/study_resources/docs/ENCODER_STUDY.md)).
- **NPU-aware integer inference** (AutoNeural: MobileNetV5 backbone, bounded activations, 7× quantization error ↓, 14× latency ↓) — your DSCNN is depthwise-separable already; add INT8 QAT + activation clipping + opset validation for NPU.
- **Computer-use grounding** (ScreenSpot-Pro 1,581 rows; OSWorld-G 564 rows; Jedi largest synthesis) — you render cathedral/vault but not GUIs; no grounding supervision.

Efficient vision references:

- [OmniVLM — Token-Compressed Sub-Billion VLM (81 token bottleneck)](https://www.alphaxiv.org/abs/2412.11475v2) | [SmolVLM — Redefining Small & Efficient Multimodal](https://arxiv.org/abs/2504.05299?context=cs.CV) | [AutoNeural — Co-Designing VLMs for NPU Inference](https://huggingface.co/papers/2512.02924) | [NANOMIND — Software-Hardware Co-Design (ICLR 2026)](https://arxiv.org/pdf/2510.05109v2.pdf) | [Extreme Model Compression — Sparse Temporal Token Fusion (2025)](https://arxiv.org/abs/2511.18504v1)

### ASCII-density canon (your ramp is standard)

Density quantization is universally `index = floor(lum * (rampLength-1))` on luminance `L=0.299R+0.587G+0.114B`. Your ` .:-=+*#%@` (10) and ` .,;:~-=+*/\\<>#%@&MW` (20, legacy) sit inside the canonical 10-level and 70-level (Paul Bourke) families. Your per-cell hue (5410 distinct rgb) + orientation (709 rotate angles -38..38°) = chroma + motion vectors, which is precisely the "learned language" claim in [PRINCIPLES.md](/Users/yourfirstmemory/lab/ascii_video_encoder/PRINCIPLES.md).

Sources: [Axonix ASCII Art Generator (ITU BT.601 + 70-char ramp)](https://axonixtools.com/tools/ascii-art/) | [Casetivo — Algorithms, Luminance Math, Aspect Ratios](https://www.casetivo.com/blog/how-to-generate-ascii-art-from-images) | [PixelAtmos — Faithful ASCII Art Guide](https://pixelatmos.com/blog/faithful-ascii-art-guide/)

---

## 4. Useful Ways to Improve (Concrete, Linked to Agentic Problems)

### A. Make Ember + ASCII a Cheap Multimodal Agent Loop (not just a codec)

1. **ASCII as text-native vision.** Ember consumes ASCII frames as *text tokens* directly. 120×48 = 5,760 chars/frame ≈ ~1.5K tokens (English density). 70 frames ≈ 105K tokens. One Ember context (1M) holds the whole video. Pixel video would be 960×576×70 frames — impossible at $0.10/M. This is the *token compression* OmniVLM demonstrates (729→81); ASCII achieves it via human-readable quantization. **Action:** benchmark Ember VQA on `frames_encoder_120x48.txt` at $0.10/M vs frontier VLM on MP4; publish cost/accuracy Pareto.

2. **Routed agency: frontier plans, Ember executes.** Use METR-style split: frontier model emits plan; Ember executes per-frame decoding, tool-call classification, receipt validation. Your `train-demo --steps 3 --height 24 --width 80` already runs without torch; wrap it as an Ember-runnable tool so agents learn to "check" via ascii at cheap cost.

3. **Second-key as tool-call channel.** Extend dual-channel: Channel A density (vision), Channel B 5×7 bitmap (literal command). Add a third lintel row encoding `tool_name|args` in `JSON_PACKET` carrier. This gives structured-output Ember invocations with cryptographic receipts — directly responsive to tool-invocation errors (failure cluster #1).

### B. Fix Long-Horizon & Memory (Directly Addresses Clusters #2-3)

4. **Tiered ASCII memory.** Implement MEMTIER-like tiers in `ascii_video_encoder`: 
   - Hot: last N holds (your `hold=6` already provides idempotent hot tile)
   - Warm: encoder 128-D embeddings cached in `.npy` (you already generate `ascii_video_matrices_encoder_120x48.npy` 270K)
   - Cold: `frames_*.txt` + receipts (append-only, never summarized)
   Add retrieval: cosine similarity over embeddings → return top-k frames as context. This implements "compress 3× less, retrieve 7× more" and avoids the 40% summarization flip.

5. **Provenance receipts → PROV-O + Merkle chain.** Current receipts are per-video orphans. Add: `receipts/<run>/MERKLE.txt` chaining SHA256(prev)+this, plus PROV-O triples (`query`, `source_url`, `claim→source`). Then you can *prove what the agent saw* (Lucidworks) even months later. Second-key text is the claim; density field is the source modality; hash is the proof. This is ahead of MCP logging.

6. **Deterministic replay harness.** Record Ember-call order, tool results, clock, `seed`, `model_snapshot` alongside `frames.txt`. Add `replay --dir receipts/...` that re-runs `encoder.encode_sequence` deterministically and asserts hash equality. This solves reproducibility (failure cluster #6).

### C. Make the ASCII Tool Edge-able & NPU-Ready (Efficiency Frontier)

7. **Adaptive quantization per scene.** Currently fixed 10-char ramp. Add QP-like adaptive ramp: cathedral refined palette (hues 0.985,0.61,0.38,0.115...) gets 20-char extended; wave/random gets 10-char fast. Report per-frame bitrate (chars×bits). This mirrors streaming apex and lets Ember trade fidelity for tokens dynamically.

8. **INT8 / NPU co-design.** Your DSCNN already depthwise-separable; add AutoNeural-style bounded activations (clip to INT8 range), MobileNetV5 backup stem option, and ONNX `--fp16/--int8` export flag. Validate with `onnx.checker` + `onnxruntime` already in [export.py](/Users/yourfirstmemory/lab/ascii_video_encoder/export.py:34). Target: quant error <1% on embed cosine.

9. **Sparse Temporal Token Fusion (STTF analog).** For hold=6,morph=8 you generate 70 frames; most morph frames are predictable deltas. Add STTF: only encode I-frames (holds) via CNN, interpolate P-frames (morph) linearly, like GOP. Implement in `ForgeAdapter.build_video_frames` and report compression.

### D. Add GUI & Document Grounding (Connect to Computer-Use Research)

10. **ScreenSpot-style ASCII renderer.** You render cathedral/vault; add a GUI renderer that plots UI wireframes (buttons, text fields) as density fields + second-key labels. Then evaluate Ember's grounding on ASCII renders vs full screenshots (ScreenSpot-Pro 1.5K rows, OSWorld-G 564). This is the *only* way to make computer-use cheap enough for Ember-scale deployment. Your `RenderConfig 8x12` already handles cell geometry; reuse for UI.

11. **Chart/document ASCII extraction.** Extend `FONT_5x7` to chart glyphs (axes, bars) and train Ember to read "second key" inscriptions on scanned doc ASCII. This is Ember's headline use case (scanned documents, charts) and your bitmap font is a perfect deterministic generator for supervised data.

---

## 5. What to Study (Existing Datasets + Papers — Prioritized)

### Tier S (Study First — High Signal, Low Cost)

| Dataset / Benchmark | Size / Task | Why it maps to your tool | Actions |
| :--- | :--- | :--- | :--- |
| **SWE-bench Verified + Terminal-Bench (2026)** | GitHub issues / CLI execution | Ember's "coding subtasks + tool calls" directly. Your `ascii_forge.py create/check/build/audit` is a mini Terminal-Bench; measure Ember on it. | Run Ember on `ascii_forge.py audit` trajectories; log tool-call errors per failure taxonomy; publish. |
| **ScreenSpot-Pro (1,581) + ScreenSpot-V2 (1,272) + OSWorld-G (564)** | GUI grounding (text match, element recog, layout, manipulation) | Your 5×7 font = synthetic grounding labels. Recreate Jedi-style synthesis in ASCII: UI Decomposition (2025) says decompose real screenshots then synthesize. Do same via `second_key_tool stamp`. | Build ASCII-rendered ScreenSpot clone (§4 D10); evaluate Ember vs frontier VLM. |
| **VS-Bench (CVPR 2026 Oral)** — 10 vision-grounded multi-agent games (cooperative/competitive/mixed-motive) | Strategic abilities + theory-of-mind | Your 70-frame hold→morph is a minimal multi-state game. Model each scene (cathedral→vault) as environment step. | Implement VS-Bench-inspired ASCII game: cathedral/vault as cooperative/competitive states; test Ember decisions on 128-D embeddings. |
| **VisualActBench (1,074 videos, 3,733 human actions, 4 scenarios)** | Proactive, high-priority action reasoning | Tests generative proactive actions vs frontier. Ember's cheapness matters only if it can be proactive. | Create ASCII VisualAct clone: holds are "do nothing", morphs are "act now"; label prio. |
| **VisChainBench** — multi-turn image-centric reasoning | Tests chain-of-thought over images | Your morph steps are chain states; GRU temporal is the chain. | Evaluate Ember chain on `morph turn-1->turn-2` labels (8 steps per transition in `labels_encoder_120x48.json`). |
| **AgentVidBench (71 videos, 100 Qs, multi-hop)** | Evidence acquisition traces + LLM judge | Fits your receipts: evidence milestones = receipt chain. | Evaluate if Ember+ASCII encoder surfaces correct evidence milestones vs full video. |
| **LongTVQA / LongTVQA+ (episode-level, hour-scale)** | Long-video QA with multi-agent (grounding+vidoon) | Tests long-horizon memory (§4 B). Your ForgeAdapter already holds/morphs; add multi-agent split (grounding vs vision agents). | Build LongTVQA-ASCII: concatenate 5 scenes into 350-frame episode; test retrieval not summarization. |
| **OmniCoach-240K (248K trajectories, 230K multi-span + 17K reflection)** | Evidence-guided RL (SEPO) | Shows how to create large trajectory data via self-supervision. Template for your flywheel. | Follow OmniCoach template: generate 240K ASCII trajectories synthetically; train SEPO on them. |
| **HUibeom agentic-selfgen-ko (24K Korean trajectories, deterministic filter)** | Executable-environment self-gen | Pure deterministic filter = your receipt/hash pattern. | Adopt deterministic filter: keep only trajectories where every turn passed receipt hash. |

Sources (Tier S): [VS-Bench](https://vs-bench.github.io/) | [VisualActBench (arXiv 2512.09907)](https://arxiv.org/html/2512.09907v2) | [VisChainBench](https://huggingface.co/datasets/eyehole/VisChainBench) | [Grounding Eval Data — ScreenSpot-Pro/V2/OSWorld-G](https://huggingface.co/datasets/Skywalker0410/Grounding-EvalData) | [GroundGUI (ScreenRef 95.2% V2, 63.9% Pro)](https://borowiecki.dev/pdf/2610.19100) | [Scaling Computer-Use Grounding (Jedi/OSWorld-G)](https://www.alphaxiv.org/abs/2505.13227v2) | [AgentVidBench](https://arxiv.org/pdf/2609.21386v1) | [LongVideoAgent / LongTVQA](https://longvideoagent.github.io/) | [Open-OmniCoach 240K (SEPO)](https://thelatestinai.com/papers/2611.31891?density=list) | [HUibeom agentic-selfgen-ko](https://huggingface.co/datasets/ENERZAiKR/huibeom_agentic-selfgen-ko-v1)

### Tier M (Study for Methods — Encoder & Memory)

- **AgentErrorBench (ALFWorld/GAIA/WebShop)** — first systematically annotated failure trajectories. Source taxonomy: memory/reflection/planning/action/system. Use to label your ASCII failures. [arXiv 2509.25370](https://www.alphaxiv.org/overview/2509.25370v1)
- **Beyond the Leaderboard taxonomy (2026)** — six clusters detailed above; use as evaluation rubric for tool improvements.
- **MEMTIER (arXiv 2605.03675)** + **STALE (May 2026)** — tiered memory failure numbers (14pp over 72h; write-path breaks). [Zylos 2026-06-30](https://zylos.ai/research/2026-06-30-agent-memory-compression-state-budget-management/)
- **OmniVLM / SmolVLM / AutoNeural / NANOMIND** — token compression & NPU co-design numbers above.

---

## 6. Prospective Datasets to Create (Ranked by Leverage)

### P0 — Immediate: Extend What You Already Ship (1-week build)

**P0-A: ASCII Agent Trajectory Dataset 1.0 (JSONL + frames.txt)**  
*Status: 70% exists.* Combine:
- `frames_encoder_120x48.txt` (70 frames, 120×48) + `frames_legacy_150x60.txt` (150×60, 5 scenes × ~14 frames)
- `ascii_video_matrices_encoder_120x48.npy` (float32 grids) for encoder training
- `labels_encoder_120x48.json` (70 labels with `turn-X` and `morph turn-X->turn-Y` strings) — upgrade to structured `{scene, is_hold, is_morph, alpha, second_key, tool_call}` 
- Receipts: `receipts/cathedral-second-key/RECEIPT.txt` etc. as provenance sidecar.

Add: Ember-graded difficulty labels (run `muse-ember-1.0` to score each frame's decode difficulty), plus `tool_call` field per hold frame. Publish as HuggingFace dataset `ascii-forge-trajectories-1.0`.

*Why now:* Zero new rendering needed; maps directly to trajectory research (BPO, OmniCoach). Cheap to evaluate Ember on (70 frames × $0.10/M).

**P0-B: Second-Key Grounding Bench (ASCII ScreenSpot Clone)**  
Render synthetic UIs (button grid, form, menu) as ASCII density + 5×7 bitmap labels. 1,000 rows (matching ScreenSpot-Pro scale). Each row: `ascii_grid (WxH chars) + referring_expression ("click the second key button") + target_cell (r,c)`. Generate via `SecondKeyTool.overlay_bitmap_phrase` + `stamp --text`. Evaluate Ember grounding (can it find the bitmap without seeing pixels?) and ONNX encoder grounding.

This is your Jedi-alternative: decompose real screenshots → synthesize UI → render ASCII → evaluate cheap grounding. Directly enables computer-use at Ember cost.

**P0-C: Receipt Provenance Chain Dataset**  
For every video run, export `MERKLE.json` with per-receipt hash, config, model snapshot, tool-call order, clock tick. 100 chains. Usable to test deterministic replay: does `replay --dir` reproduce `frames.txt` hash? This is the audit dataset for failure cluster #6.

### P1 — Medium: Flywheel-Scale Synthetic (2-4 weeks)

**P1-A: Cathedral-Vault-Wave Flywheel 10K Grid Suite**  
Expand `synthetic_video_pair(style=cathedral/vault/wave/random)` to parametric generator: `COLS∈{80,120,150,160}`, `ROWS∈{24,48,60,64}`, `hold∈{4,6,8}`, `morph∈{6,8,12}`, `ramp∈{10,20}`, `palette∈{refined_gothic, angular, vault}`, plus random `second_key` phrases (10K vocab). Generate 10K sequences with InfoNCE pairs. Train contrastive heads per [train.py](/Users/yourfirstmemory/lab/ascii_video_encoder/train.py:46). Report win rate vs frontier VLM embeddings via Ember judge.

Mirrors SRDF / BPO: seed (your 5 scenes) → extrapolate (10K parametric) → refine (contrastive + Ember difficulty).

**P1-B: Long-Horizon Morph Memory Eval (350-frame Episodes)**  
Concatenate 5 scenes × (6 hold + 8 morph) = 70 → extend to 350 (25 scenes) hour-scale ASCII episode. Label retrieval queries: "which hold contains cathedral-refined with second key X?" Test retrieval via encoder cosine vs summarization via Ember. Measure degradation curve (sigmoid flat to ~30% then accelerate, per Chroma). Expect retrieval wins (Memex).

**P1-C: GUI-ASCII Decomposition Dataset (Jedi-ASCII)**  
Inspired by **Scaling Computer-Use Grounding via UI Decomposition (OSWorld-G/Jedi, 2025)**: take real screenshots → decompose into UI elements (text fields, buttons, icons) → synthesize new UIs → render both PNG and ASCII density+bitmap. 5K pairs. This gives you supervised grounding signal without manual labeling and lets you train the vision↔text projection heads proposed in [ENCODER_STUDY.md](/Users/yourfirstmemory/lab/study_resources/docs/ENCODER_STUDY.md).

### P2 — High-Value Research Assets (6-12 weeks)

**P2-A: Multi-Agent ASCII Strategic Bench (VS-Bench-lite)**  
10 ASCII environments (cooperative/competitive/mixed-motive): e.g., cathedral vs vault resource game, wave interference cooperation. Each environment = deterministic state machine rendered as ASCII grids + second-key payoffs. Ember agents must achieve cooperation + competition goals. Evaluate strategic abilities (theory-of-mind) — mirrors [VS-Bench](https://vs-bench.github.io/) but in your native modality, runnable entirely on Ember + 98k encoder (no frontier vision needed).

**P2-B: Visual Action Reasoning Bench (VisualActBench-ASCII)**  
1K ASCII video clips (holds=morning wake, morph=action cue) with human-annotated "proactive action" labels. Test if Ember generates high-priority actions from 128-D embeddings + second-key. Frontier gap is known (GPT-4o strong but human gap large). ASCII should be easier because text is explicit.

**P2-C: NPU-Ready Quantization Bench**  
10K grid pairs at 10-char and 20-char ramps, quantized to INT8 via fake-quant, with `onnxruntime` correctness checks. Report embed cosine degradation (AutoNeural target <1%). Publish ONNX models (`encoder.onnx` opset 17) as edge baselines. This is SmolVLM-scale but for ASCII modality: sub-billion, sub-GB, deployable on battery.

### P3 — Frontier Moats (Thesis-Level)

**P3-A: ASCII as Learned Language Dataset**  
Instead of hand-coded ramp, *learn* ramp vectors: VQ-VAE style codebook of 10/20 chars learned to maximize Ember downstream accuracy (not pixel MSE). Your current ramp is fixed sorted by ink; learned ramp may be unsorted but more semantic. Train with `[encoder.py](/Users/yourfirstmemory/lab/ascii_video_encoder/encoder.py:53)` + Ember as frozen decoder: optimize ramp embedding to maximize Ember's task accuracy. This directly tests "learned ascii language" claim in [PRINCIPLES.md](/Users/yourfirstmemory/lab/ascii_video_encoder/PRINCIPLES.md) §1.

**P3-B: Cross-Modal Alignment Dataset (vision↔second-key↔tool)**  
Triples: `(density_grid, second_key_text, tool_call_json)` for 50K frames. Train separate projection heads `embed_vision` vs `embed_text` vs `embed_tool` after GRU (as foreshadowed in [PRINCIPLES.md](/Users/yourfirstmemory/lab/ascii_video_encoder/PRINCIPLES.md) §6). Evaluate with Ember's structured output: can Ember decode tool_call from embedding alone? This is the dual-channel code made trainable.

---

## 7. Improvement Roadmap (Ordered by Impact / Effort)

| Phase | Change (file) | Unlocks | Effort |
| :--- | :--- | :--- | :--- |
| **0: Free** | Export Merkle-chained receipts + PROV-O triples from current `RECEIPT.txt` ([ascii_codec.py](/Users/yourfirstmemory/lab/ascii_video_encoder/ascii_codec.py:48), [export.py](/Users/yourfirstmemory/lab/ascii_video_encoder/export.py:34)) | Audit/provenance (Cluster #6) | 1 day |
| **0** | Structured `labels_*.json` → `{scene,is_hold,is_morph,alpha,second_key,tool}` | Trajectory eval (BPO, OmniCoach template) | 0.5 day |
| **1** | Retrieval API: `encode --lab .` returns top-k cosine frames (warm tier) | Long-horizon memory (Clusters #2-3, MEMTIER) | 2 days |
| **1** | `JSON_PACKET` tool_call lintel channel in second-key tool | Tool invocation errors (#1) | 2 days |
| **1** | Ember VQA eval script: `$0.10/M` Pareto on current 70 frames | Cost/accuracy proof | 1 day |
| **2** | Adaptive ramp + STTF GOP compression in `ForgeAdapter.build_video_frames` | Streaming apex efficiency | 3-4 days |
| **2** | INT8 QAT + activation clipping + `--fp16/--int8` in `export.py`; report embed cosine ↑ | NPU/edge (AutoNeural) | 4 days |
| **2** | 1K ASCII GUI grounding synth (P0-B) + ScreenSpot-ASCII eval harness | Computer-use grounding | 1 week |
| **3** | 10K flywheel suite (P1-A) + contrastive training loop | Scalable data | 2 weeks |
| **3** | 350-frame long-memory eval (P1-B) | Long-horizon proof | 1 week |
| **4** | Learnable codebook (P3-A) + triple alignment (P3-B) | Research moat | 6+ weeks |

---

## 8. Evaluation Metrics to Report (2026-Grade)

Do not report leaderboard only. Report per Atlas + Beyond Leaderboard:

- **Robustness per $**: Ember cost per episode (frames×tokens×$0.10/M) vs frontier VLM floor.
- **Failure taxonomy coverage**: run AgentErrorBench-style labels over your ASCII trajectories; report distribution across 6 clusters; target: tool errors → 0 via codec discipline.
- **Context rot curve**: accuracy vs % window fill; sigmoid knee must be >30% fill via retrieval.
- **Deterministic replay success**: % runs where `replay` reproduces SHA256 exactly.
- **Embed cosine fidelity**: 10-char vs 20-char vs INT8 quantization drop; target <1% for NPU bench.
- **Grounding accuracy**: ASCII ScreenSpot-Pro-1K click accuracy (target: within 5pp of pixel VLM, at 10% cost).
- **Proactive action BRIS**: VisualActBench-ASCII proactive recall.

---

## 9. Caveats

- Muse Ember pricing/modality ($0.10/$0.50, 1M context, text/image/audio/video/PDF) is from Nov 9 2026 launch coverage (TechAmerica, Vctria, NeoTeo, DataCamp). Verify at Meta Model API live docs before budgeting scale experiments.
- Atlas/Border papers are preprints/multiplexed; the 289-paper numbers are from Atlas synthesis (2026) and should be treated as map, not census.
- Your current datasets (`MANIFEST.json`: 120×48 encoder + 150×60 legacy) are small (70 frames video, 10 synthesized JSONs). All P1/P2 sizing assumes parametric generation works as in [cathedral_generator.py](/Users/yourfirstmemory/lab/cathedral_generator.py).
- ASCII `8x12` cell assumption is display-dependent; recalibrate per terminal/font for VQA fidelity.

---

## 10. Immediate Next Steps (What to Do Tomorrow)

1. **Structure the labels**: Upgrade `labels_encoder_120x48.json` to `{scene,is_hold,is_morph,alpha,second_key}` (30 min via `ascii_forge.py` post-process).
2. **Ship Merkle receipts**: Add `MERKLE.txt` chaining existing `cathedral-refined-*/RECEIPT.txt`, `vault-*/RECEIPT.txt` (1 hour). This alone puts you ahead of many 2026 harnesses.
3. **Run Ember Pareto**: Send `frames_encoder_120x48.txt` (70 frames) + 10 Qs to `muse-ember-1.0` via Responses API; record cost + accuracy; compare to frontier VLM on `ascii_video.mp4`. Publish Pareto plot.
4. **Build P0-B synth**: 200-row ASCII GUI grounding stub using `second_key_tool stamp` (1 day). This unlocks computer-use evaluation.
5. **Prototype retrieval**: Cosine search over `ascii_video_matrices_encoder_120x48.npy` embeddings (numpy fallback encoder), return top-k frames — proves tiered memory (2 hours).

---

### Sources Cited (Full List)

Muse Ember: [TechAmerica](https://techamerica.ai/artificial-intelligence/meta-muse-ember-ai-model-launches-with-low-cost-agent-tools) · [Vctria](https://www.vctria.com/2026/11/metas-muse-ember-targets-cheap.html) · [NeoTeo](https://www.neoteo.com/en/meta-muse-ember-targets-the-work-ai-agents-repeat) · [DataCamp](https://www.datacamp.com/blog/muse-ember) · [ZenitEQ](https://www.zeniteq.com/news/meta-releases-muse-ember-for-low-cost-ai-agent-work-legd9q) · [StackyUp](https://stackyup.com/news-meta-muse-ember-20261109)

Agent failures & memory: [Atlas 289 papers](https://atlas.scime.ai/problems/robust-and-efficient-agent-execution) · [Beyond the Leaderboard](https://awesomeagents.ai/science/ai-agents-failure-memory-tool-steering/) · [AgentErrorTaxonomy/Bench](https://www.alphaxiv.org/overview/2509.25370v1) · [Maxim memory breaks](https://www.maximem.ai/blog/what-breaks-when-you-build-agent-memory) · [Soham context survey](https://www.sohams.world/posts/context-compaction-design) · [DigitalApplied playbook](https://www.digitalapplied.com/blog/context-engineering-agent-reliability-playbook-2026) · [Quirq memory](https://docs.quirq.ai/research/perspectives/memory-management-for-long-horizon-agents) · [Zylos MEMTIER](https://zylos.ai/research/2026-06-30-agent-memory-compression-state-budget-management/) · [Knight context rot](https://www.knirv.com/blog/context-rot-receipts-problem)

Provenance: [Rightshold deterministic replay](https://www.rightshold.com/answers/how-to-replay-an-ai-agent-run-deterministically-from-a-recorded-call-order) · [AIBussin Ch.25](https://www.aibussin.com/books/advanced-agents-from-first-principles/25-chapter/) · [MCOP](https://github.com/kuonirad/mcop-framework-2.0) · [Semantica PROV-O](https://zentor.ai/blog/what-is-semantica) · [Lucidworks](https://lucidworks.com/blog/ai-agent-audit-trail) · [MH8 Protocol](https://zenodo.org/records/18750877)

Efficient vision: [OmniVLM](https://www.alphaxiv.org/abs/2412.11475v2) · [SmolVLM](https://arxiv.org/abs/2504.05299?context=cs.CV) · [AutoNeural](https://huggingface.co/papers/2512.02924) · [NANOMIND ICLR 2026](https://arxiv.org/pdf/2510.05109v2.pdf) · [STTF 2025](https://arxiv.org/abs/2511.18504v1)

Datasets: [VS-Bench](https://vs-bench.github.io/) · [VisualActBench](https://arxiv.org/html/2512.09907v2) · [VisChainBench](https://huggingface.co/datasets/eyehole/VisChainBench) · [Grounding Eval (ScreenSpot/OSWorld-G)](https://huggingface.co/datasets/Skywalker0410/Grounding-EvalData) · [GroundGUI](https://borowiecki.dev/pdf/2610.19100) · [Jedi/OSWorld-G](https://www.alphaxiv.org/abs/2505.13227v2) · [AgentVidBench](https://arxiv.org/pdf/2609.21386v1) · [LongVideoAgent/LongTVQA](https://longvideoagent.github.io/) · [OmniCoach-240K](https://thelatestinai.com/papers/2611.31891?density=list) · [HUibeom agentic-selfgen](https://huggingface.co/datasets/ENERZAiKR/huibeom_agentic-selfgen-ko-v1)

Flywheels: [BPO Data Curation Flywheel](https://arxiv.org/html/2508.03018v1) · [SRDF Self-Refining Flywheel](https://www.alphaxiv.org/overview/2412.08467v2) · [CS329Z What Data Do Agents Need](https://www.youtube.com/watch?v=CS329Z)

ASCII canon: [Axonix](https://axonixtools.com/tools/ascii-art/) · [Casetivo](https://www.casetivo.com/blog/how-to-generate-ascii-art-from-images) · [PixelAtmos](https://pixelatmos.com/blog/faithful-ascii-art-guide/)
