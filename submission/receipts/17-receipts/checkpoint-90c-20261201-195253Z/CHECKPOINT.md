# 90¢ Checkpoint — Compiled Research (2026-12-01 19:52 UTC)

Envelope $0.90 · Live Ember $0.00144 (2 runs) · Remaining $0.89856 · 99.84% of band is local/unspent.
Graph: `outputs/checkpoint-90c-graph.html` (radar, cost anatomy, DAG, timeline, P0, tasks 3–7 here).
Receipt: `receipts/checkpoint-90c-20261201-195253Z/` · Pin: `TRAJECTORY_PIN.md`

## 1 · Return on $0.90 (measured)

- Live: run1 $0.000795 (2,378+1,114 tok, 2,547 ms, 10/10), run2 $0.000648 (2,378+820, 2,008 ms, 10/10). Frontier proxy $0.332125/run → **417–512× saving** at parity accuracy 1.0. Remaining buys **~1,250 evals** at $0.00072/run.
- Build: 17 receipts (16 MB), 4,969 LOC encoder (18 py) + 1,145 root tools = **6,114 LOC**, 1,424 lines research (8 docs), 14 MB study_resources, 5 ONNX (401,943 B each), CIFAR-10 357 MB cached.
- Unit economics: ~1.9 receipts / 10¢ · ~680 LOC / 10¢ · ~158 research lines / 10¢.
- Verdict: dollars were never the constraint; **token budget per call** is (2.4K summary vs 100.9K raw frames = 42×). All P0s enforce Memex: retrieve, never summarize; send summaries, never 70 frames.

## 2 · Capability 1.1 → 9.0 → 8.75 (10-point, 8 categories)

| # | Category | Then | Now | Gap | Note |
|---|---|---|---|---|---|
| 1 | Replayable video | 1 | 10 | 0 | 70f 48×120 hold6/morph8, ONNX checker ✓ |
| 2 | Atomic gates | 1 | 10 | 0 | audit/encode/train/export/bench/sttf/quant/retrieve/ember/grounding/merkle/replay |
| 3 | Speed | 1 | 10 | 0 | bypass 12×, STTF 1.84×, vec 1.35×, ONNX 4.75× vs torch |
| 4 | Edge | 1 | 9 | 1 | INT8 ✓; CoreML/TFLite stubs only |
| 5 | Data pipeline | 1 | 9 | 1 | industry 12 + flywheel-10; tool-join fixed 70/70 |
| 6 | P0-real | 1 | 8 | 2 | v2 gap 0.0756, loss 0.0314 (see §4) |
| 7 | Scaling | 1 | 7 | 3 | FAISS/HNSW paths, prune honest, flywheel-10 |
| 8 | Moats | 1 | 7 | 3 | live Ember 10/10, triple heads, grounding 200 ✓ |

## 3 · Research compiled (8 docs → 6 verdicts)

- COMPILED_STUDY: 98,649 DSCNN 1→64 + GRU 64→128→128-D; 6.04 ms; 402 KB; bypass 12×; INT8 0.999988. → Ship P0.
- OPTIMIZATION_STUDY: ranked ship order bypass → STTF → INT8 per-channel → vec at batch>100. → Locked.
- INDUSTRY_DATASETS: 12 sets, tiers S(CIFAR/ImageNet-50k/Kinetics-10k)/M/N(moat). BT.601 canon. → Fetch S first.
- LOCAL_TRAINING_GUIDE: AdamW+cosine, 0.5 recon+0.3 InfoNCE, frozen-cache 5×, 200-step house. → Run today.
- AGENTIC_IMPROVEMENTS: Ember $0.10/M unlocks ScreenSpot-ASCII/VS-Bench/triples. → Now live (§5).
- REPO_BUILD_BLUEPRINT: 5 planes; freeze `.npy` [70,48,120] + structured labels schema. → Regenerated (§5).
- SECOND_KEY_SPEC: A(density)+B(5×7 bitmap) same H×W, ceiling 126, same codec. → Keep; the moat.
- benchmark_opt.json: master re-runnable gate. → Gate every PR.

## 4 · Benchmark truths (benchmark_opt.json, P0, Ember)

- Encoder: 98,649 params; (1,8,48,120) 6.04 ms; ONNX 401,943 B opset17 checker ✓; torch 5.04 ms vs ONNX 1.06 ms.
- Grid bypass: 5,760 vs 69,120 px/frame (12×); direct 10.58 ms vs expand 106.9 ms/frame.
- STTF: 38 I / 32 P of 70; 1.84×; embed-lerp min cos 0.999998 mean 1.0 PASS.
- Quant: grid 8-bit 1.0; weight-INT8 0.999987 (degradation 1.3e-05); P0 v2 grid 0.999998 weight 0.999898.
- Adaptive ramp: 1,935,360 vs all-20 2,016,000 (save 4%) vs all-10 1,612,800 (spend +20% where needed); 56 frames ramp20, 14 ramp10.
- Prune: dense (frac_small 0.014). Unstructured 40% untrained 0.949, trained 0.897; 30% 0.96; 20% 0.927. NOT >0.99 — honest.
- P0 v1 (200 steps): loss 0.4079→0.1299 (best 0.0859), held-out gap 0.04708 pairwise 0.71086. P0 v2 (800): loss 0.4079→0.0314 (best 0.0297), gap **0.07563 (+60.6%)** pairwise 0.64716, ckpt 467,108 B sha 656c88d9…. Untrained gap 5.07e-06 vacuous; trained gap real.
- Ember live: local 10/10, live 10/10 (2×), grounding 200/200 (bench 1,000), retrieval self 1.0, scaling brute 81 ms @10k, merkle 23, replay 40acd08b….

## 5 · Improvements now that the API is wired (P0/P1/P2/P3)

P0-1 Flywheel+Ember grade: 1,000 seqs, 10/call, ~$0.07; reseed hard. Proves pin loop.
P0-2 Ember as text tower: replace hash CLIP fallback in train_local with Ember summaries → warm .npy. Real vision↔text.
P0-3 Hold-out truth: fresh 20-scene seed, 5×, mean±CI. Ends closed-world limit.
P1-4 Distill not prune: v2 teacher → 50k student target >0.99; ship NPU on INT8.
P1-5 Router ONNX→Ember→frontier + confidence + budget cap + JSONL ledger + Merkle log. The product.
P1-6 Real CoreML .mlpackage (install coremltools), latency vs 1.06 ms baseline. Closes Edge 9→10.
P2-7 Token contract: chat-primary, ≥2,000 completion tokens, ≤3K prompt, $0.01/run cap. 800-token truncation lesson.
P2-8 HNSW p95 @100k + morph-boundary worst-case; self-1.0 is smoke not eval.
P3-9 Triple-head decode eval first; scale only if Ember reads tool_call from embedding alone.
P3-10 Kinetics-10k/CIFAR-100 800 steps; GRU claim vs real motion (gap vs 0.076).

Non-goals (keep): learnable VQ ramp (breaks Ember legibility), >128-D before triple-split, GRU→Transformer at T≤16, raw 70-frame sends.

## 6 · Reproduce (copy-paste)

```
python3 -m ascii_video_encoder.cli audit --height 48 --width 120
python3 -m ascii_video_encoder.cli encode --lab . --height 48 --width 120
python3 -m ascii_video_encoder.cli export-onnx --out outputs/encoder.onnx --height 48 --width 120
python3 -m ascii_video_encoder.cli optimize-bench --height 48 --width 120 --out /tmp/bench.json
python3 -m ascii_video_encoder.cli sttf-validate --lab . --height 48 --width 120
python3 -m ascii_video_encoder.cli quant-report --lab . --height 48 --width 120
python3 -m ascii_video_encoder.cli retrieve
python3 -m ascii_video_encoder.cli ember-eval --lab . --live --out /tmp/live.json
python3 -m ascii_video_encoder.cli grounding --n 200
python3 -m ascii_video_encoder.cli merkle --out receipts/merkle-audit
python3 -m ascii_video_encoder.cli replay --lab . --height 48 --width 120
python3 p0_cifar_real.py train --steps 800 --batch 32 --t 4 --out-dir outputs/p0_real_train_v2
```

Gates this session: audit PASS, encode PASS (6.86 ms direct), export PASS (401,943 checker), bench PASS (12×/1.0/0.999998), sttf PASS (1.84×), quant PASS (1.0), retrieve PASS (self 1.0), foundation steps 1–7 + A–D PASS, merkle 19→23, replay 40acd08b….
