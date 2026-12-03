### FOUNDATION PASS - Steps 1-7 and A-D - 20261201

Receipt: receipts/foundation-20261201-185642Z
All gates PASS on torch 2.2.2 CPU.

**Steps 1-7 validated (logs/logs/):**
- 01_audit: codec ramps 10/20 byte<=126 PASS
- 02_encode: 70-frame ForgeAdapter -> 128-D bypass PASS
- 03_train_demo: 3 steps 24x80 loss drop PASS
- 04_export_fp32: outputs/encoder.onnx 401943 B checker passed PASS
- 05_export_int8: outputs/encoder_int8.onnx per-channel PASS
- 06_sttf: sttf-validate min_cos 0.999998 1.84x PASS
- 07_merkle: 17+ entries verified PASS

**A-D (dispatch parameters):**

**A Model compression:** quant-report grid 1.0 weight 0.999984 PASS (>0.99, degrad 1.6e-05). ONNX 401943 B torch 5.35ms onnx 1.07ms (5x). Prune frac_small 0.0141 suggest 0.5.

**B Inference:** grid-bypass 12x (5760->69120 px) direct 4.99ms vs expand 94.34ms. STTF 38I/32P 1.84x. Adaptive 1.935M vs 2.016M all-20 saves 4%.

**C Data pipeline:** industry catalog 12 fetchers, cifar10 batch preview PASS. Codec vec 6.9ms naive vs 5.64ms vec speedup 1.22x (ship gated batch>100). Canon BT.601 -> bilinear -> ramp.

**D Training/memory:** train-local 5 steps PASS, train-local house recipe frozen-cache 5x AMP CUDA-only grad-accum 256. Memory tiers hot<=16K warm 128-D .npy cold append-only. Retrieval self rank0 1.0. Grounding 50 sampled 1.0. Ember 10/10 $0.011. Provenance Merkle + PROV + replay sha 40acd08b... PASS.

**Dispatch thresholds (do not exceed):**
- Grid 48x120, params 98649, embed 128
- Byte ceiling 126, hold6 morph8
- STTF cos>0.99, INT8 cos>0.99, retrieval self=1.0
- ONNX opset17 dynamic batch
- P0_real trained checkpoint: outputs/p0_real_train/encoder_ckpt.pt gap 0.047 held-out (INT8 still 0.999999 trained) - supersedes vacuous untrained 1.0

Next jobs can dispatch with:
```
python3 -m ascii_video_encoder.cli audit --height 48 --width 120
python3 -m ascii_video_encoder.cli encode --lab . --height 48 --width 120
python3 -m ascii_video_encoder.cli sttf-validate --lab . --height 48 --width 120
python3 -m ascii_video_encoder.cli export-onnx --out outputs/encoder_int8.onnx --height 48 --width 120 --int8 --per-channel
python3 -m ascii_video_encoder.cli quant-report --lab . --height 48 --width 120
python3 -m ascii_video_encoder.cli retrieve
python3 -m ascii_video_encoder.cli ember-eval --lab .
python3 -m ascii_video_encoder.cli grounding --n 50
python3 -m ascii_video_encoder.cli merkle --out receipts/merkle-audit
python3 -m ascii_video_encoder.cli optimize-bench --height 48 --width 120 --out study_resources/benchmark_opt.json
python3 p0_cifar_real.py probe
```
