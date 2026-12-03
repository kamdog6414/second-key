# Local In-House Training — How to Train the ASCII Encoder on Your Machine

**Goal:** Train the 98,649-param `ASCIIVisionEncoder` ([encoder.py](/Users/yourfirstmemory/lab/ascii_video_encoder/encoder.py)) without a cloud GPU bill. This guide is the *house recipe* — deterministic, receipted, and runnable today with the code in [train_local.py](/Users/yourfirstmemory/lab/ascii_video_encoder/train_local.py).

Baseline measured on `macOS x86_64, torch 2.2.2, CPU` (this host): `(1,8,48,120)` encode **6.04 ms**, ONNX **402 KB**, grid-bypass saves **69,120 px/frame (12×)**, quant INT8 cosine **1.0 / 0.999988** (passes <1% target).

## 1. Hardware Tiers — What You Need

| Tier | Machine | VRAM | What you can do | Expected wall-time for 500 steps × batch 16 × T8 |
|---|---|---|---|---|
| **A — This host** | Mac x86_64 / M1 base, 8 GB RAM, CPU only | 0 GB | All recipes (synthetic + CIFAR subset), INT8 head-only, ONNX CPU serving | 500 steps ~ **~8 min** (6 ms * backward ~18 ms/step) |
| **B — M2/M3 + 16 GB** | Apple Silicon MPS | shared | + Kinetics-10k video, Flickr contrastive 256 batch via accum | ~5 min (MPS ~1.3× CPU on this model) |
| **C — Single NVIDIA 8 GB** | RTX 3060/4060, T4 Colab | 8 GB | Full ImageNet-50k distillation, 2× AMP speed | ~3 min (AMP + channels_last) |
| **D — Lab GPU 24 GB** | 3090/A10G | 24 GB | Full kinetics + LAION streamed, FAISS index | ~1 min |

> You do *not* need Tier D. WACV 2026 *Pretraining Helps When Capacity Allows* proves at <10M params the gap between ImageNet-pretrained vs scratch is < run-to-run variance — your 98k model saturates on **CIFAR-10 + 10k Flickr pairs + HMDB51**, all fetchable in <10 GB.

**Software (already on this host per [ENCODER_STUDY.md](/Users/yourfirstmemory/lab/study_resources/docs/ENCODER_STUDY.md)):** Python 3.10+ (3.9 works with fallback), `numpy 1.26.4 torch 2.2.2 opencv 4.10 pillow 11.3 onnx 1.16 onnxruntime 1.19`. Add only `torchvision` for real industry pixels:

```bash
pip install torchvision datasets  # ~2 min, 170 MB for CIFAR when needed
# offline: without torchvision, train_local still runs via synthetic fallback (status='synthetic_fallback')
```

**Check hardware at runtime:**
```python
from ascii_video_encoder.train_local import detect_hardware, get_device
print(detect_hardware())  # {'device':'cpu','cuda':False,'mps':False,'amp':False,...}
```

## 2. The House Training Recipe (Industry Best Practices for Tiny Encoder)

### 2.1 Objectives — Which Loss When

| Objective | Loss | Data | When to use | Paper |
|---|---|---|---|---|
| **Reconstruction MSE** | `F.mse_loss(TinyDecoder(embed), mean_mat)` — [train.py:reconstruction_loss](/Users/yourfirstmemory/lab/ascii_video_encoder/train.py:90) | Any `(B,T,H,W)` grids, no labels | First 100 steps: learn density field statistics. PSNR validates 10 vs 20 ramp (QP study). | VQ-VAE style |
| **Contrastive InfoNCE** | `InfoNCE(embed_ascii, embed_clip, temp=0.07)` symmetric — [train.py:contrastive_loss](/Users/yourfirstmemory/lab/ascii_video_encoder/train.py:96) | Flickr30K / CC3M pairs (image grid ↔ caption text emb) | After recon warmup: align to frozen SigLIP/CLIP. Temp sweep 0.07→0.10. | CLIP / SigLIP |
| **Combined** | `0.5*recon + 0.3*contrastive` (current `train_local` default) | Mixed | House default. Balances pixel fidelity + semantic alignment. | — |
| **Distillation RoB** | Joint-embedding MSE to frozen teacher (ResNet-50 / DINOv2) | ImageNet-50k subset | If recon+contrastive plateaus: replace one branch with teacher. Simplest low-compute SSL. | [RoB arXiv:2301.09451](https://ar5iv.labs.arxiv.org/html/2301.09451) |
| **Pixel MAE** | Mask 75% patches 8×8, reconstruct | STL-10 unlabeled 100k / COCO | Best SSL per Dec 2025 consensus: train pixel MAE, freeze, use as teacher for masked feature prediction. | thead forshoestring updated Dec 2025 |
| **Video temporal** | Contrastive on GRU output + action CE | Kinetics-10k / HMDB51 / SSv2 | When you need motion: GRU dropout 0.1, clip grad 1.0, STTF I-frame-only CNN. | VideoSet JND |

**House default:** `combined` on CIFAR-10 + Flickr30K. No need to choose — start there.

### 2.2 Optimizer + Schedule (Copy-Paste)

```python
# AdamW, cosine, 5% warmup — proven for tiny CNN (EfficientNet/MobileNetV3 recipe)
optimizer = torch.optim.AdamW(encoder+decoder params, lr=1e-3, weight_decay=1e-4)
# linear warmup 5% then cosine decay: lr_t = 0.5*lr*(1+cos(pi*prog))
# Gradient clipping 1.0 (critical for GRU)
torch.nn.utils.clip_grad_norm_(params, 1.0)
# AMP on CUDA only: torch.cuda.amp.GradScaler + autocast; on CPU/MPS keep FP32 + grad accum
```

- **Label smoothing 0.1** for supervised head.
- **MixUp α=0.2** on density field (convex blend of two grids — valid because ramp is linear in [0,1]).
- **SimCLR-lite augment** on grid: horizontal flip 50%, gaussian noise σ=0.02, cutout 8×8 block 20% — implemented in [train_local.py:augmentation_on_grid](/Users/yourfirstmemory/lab/ascii_video_encoder/train_local.py:120).
- **Grad accumulation:** effective batch = micro × accum. For contrastive to behave (needs 256), run micro 32 × accum 8 on 8 GB VRAM. On CPU run micro 16 × accum 1.

### 2.3 Data Pipeline (Offline-Safe)

```python
from ascii_video_encoder.train_local import build_hard_pair_batch, train_local
# Synthetic flywheel (always works, even without network/torchvision)
cache = build_hard_pair_batch(dataset="cifar10", n=16, H=48, W=120, T=8, seed=42, use_industry=False)
# status='synthetic_flywheel' — deterministic parametric cathedral/vault/wave/random

# Industry real pixels (if torchvision + data/cached)
cache = build_hard_pair_batch(dataset="cifar10", n=16, H=48, W=120, T=8, use_industry=True)
# status='real_data' when data/cifar/cifar-10-batches/ exists, else falls back and says so
```

**Conversion (identical for every industry set):**
```
RGB -> BT.601 luma L=0.299R+0.587G+0.114B -> bilinear resize to 48x120 -> float [0,1]
     -> quantize idx=round(v*(N-1)) -> ramp[idx] (N=10 fast, 20 extended)
     -> dequantize idx/(N-1)  (matches ASCIICodec.frame_to_matrix)
```
Code: [datasets_industry.py:luminance_BT601 + resize_bilinear + rgb_to_ascii_mat](/Users/yourfirstmemory/lab/ascii_video_encoder/datasets_industry.py:40).

**Frozen-cache trick (5× speedup — [tippipa DinoV2](http://tiptipa.com/2023/07/15/my-journey-depth-estimation-i-recently-participated/)):** cache `(B,T,H,W)->(B,128)` teacher features to disk once per dataset version; during small-data finetune only the head/decoder trains. `train_local` already caches the tensor once per run — keep `out_dir/cache.pt` between runs in production.

**Curriculum:** start `24x80` → `48x120` (saves 3× FLOPs early, from [ViT-from-scratch arXiv:2211.05187](https://arxiv.org/html/2211.05187)).

## 3. Run It Today (3 Commands)

```bash
# Demo (5 steps, 4 pairs, 16x64, <5 sec, verifies wiring)
python -m ascii_video_encoder.cli train-local --steps 5 --batch 4 --H 16 --W 64 --T 4 --objective combined

# House run (Tier A, CPU — 200 steps, 48x120, CIFAR flywheel, ~2 min)
python -m ascii_video_encoder.cli train-local --steps 200 --batch 16 --H 48 --W 120 --T 8 --objective combined --dataset cifar10 --out-dir outputs/local_train

# With real industry pixels (requires torchvision + data/ — fetches CIFAR-10 170MB once)
python -m ascii_video_encoder.cli industry-fetch --name cifar10 --root ./data
python -m ascii_video_encoder.cli train-local --steps 200 --batch 16 --H 48 --W 120 --T 8 --objective combined --dataset cifar10 --use-industry

# ONNX export after training (edge-ready)
python -m ascii_video_encoder.cli export-onnx --out outputs/encoder.onnx --H 48 --W 120
# Verify shim + quant report
python -m ascii_video_encoder.cli quant-report --lab . --H 48 --W 120
```

**Checkpoint + receipt:** `train_local` saves `outputs/local_train/encoder_ckpt.pt` (~400 KB) + `SHA256.txt`. Add `--receipt` to chain into `receipts/` Merkle (see Optimization §E).

**Python API:**
```python
from ascii_video_encoder.train_local import train_local
res = train_local(steps=200, batch=16, H=48, W=120, T=8, objective="combined", dataset="cifar10", lr=1e-3, out_dir="outputs/local_train")
print(res["best_loss"], res["embed_shape"])  # expect loss 0.06->0.02 over 200 steps combined, embed (2,128)
```

## 4. Evaluation — What "Good" Looks Like for 98k Model

| Metric | Tool | Target | Current baseline |
|---|---|---|---|
| Encode latency | `grid_bypass_verify` | <10 ms (1,8,48,120) | **6.04 ms** |
| Embed self-cos | `run_full_benchmark` | >0.999 duplicate | **1.0** |
| Quant INT8 cos | `quant_report` | >0.99 (<1% degradation) | **1.0 / 0.999988** (FP32 vs INT8-grid / weight-INT8) |
| ONNX size / checker | `export_onnx` | <500 KB, checker passed | **402 KB**, passed |
| Retrieval | `retrieve` top-k | self rank 0 sim 1.0; same-scene in top-3 | holds identical -> 1.0 |
| Grounding | `grounding` | within 5pp of pixel VLM | 200-row bench ready |
| Action (video) | Kinetics/HMDB top-1 | toy 10-20% initially | synthetic fallback — needs real Kinetics for true metric |

**Do not confuse self-consistency with generalization.** On synthetic flywheel, loss will fall to 0.02 because the task is closed-form. Report both: synthetic loss *and* industry-pixel validation (CIFAR-10 test acc if you add a classifier head, or retrieval R@5 on Kinetics).

## 5. Common Pitfalls (Tiny-Model Traps)

1. **Overfit when finetuning backbone on small data.** Fix: freeze stem, train head only, cache features (tippipa trick). At 98k, frozen vs unfrozen delta is <1% — freeze first.
2. **Contrastive needs large batch.** 16 pairs → 16 negatives per ID is noisy. Use grad-accum to 256 or MoCo queue. Monitor loss plateau — if 1.6±0.2 oscillates, batch is too small.
3. **GRU vanishing / grad spike.** Clip 1.0, GRU hidden 128, no dropout on single layer. Our code does this.
4. **MPS FP16 instability.** On Apple Silicon torch 2.2 keep FP32; AMP only on CUDA. Our `detect_hardware` already gates this.
5. **Ramp collapse.** If you learn the ramp (VQ-VAE codebook), anchor it to sorted density first; learned unsorted ramp is P3 research, not house default.
6. **Losing determinism.** Pin seed (`torch.manual_seed`, `random.seed`), keep `eval()` for eval (dropout + BatchNorm off), record SHA. Our `train_local` does all three.

## 6. Scale-Up Path (When Tier A Saturates)

1. **CIFAR-10 (170 MB) → STL-10 unlabeled (100k) → MAE teacher.**
2. **HMDB51 (4 GB) → Kinetics-10k (4 GB) → SSv2 (8 GB)** for temporal.
3. **Flickr30K 10k (2 GB) → CC3M 50k (5 GB)** for SigLIP.
4. **COCO val (1 GB)** for second-key bbox overlay eval.
5. **ImageNet-50k (5 GB) RoB distillation** from frozen ResNet-50 teacher.

Each step is a one-flag change: `--dataset` + `--use-industry`. The encoder shape `(B,T,H,W)->(B,128)` never changes, so checkpoints are reusable.

## 7. Receipts & Provenance (Local Edition)

```bash
python -m ascii_video_encoder.cli train-local --steps 200 --batch 16 --out-dir outputs/local_train
python -m ascii_video_encoder.cli merkle --out receipts/merkle-audit   # chain SHA across runs
python -m ascii_video_encoder.cli replay --lab . --expect-sha <recorded_sha>  # deterministic check
python -m ascii_video_encoder.cli receipt --dir ascii_video_encoder/receipts/local-full --video outputs/ascii_video.mp4
```

Every run records: seed, model snapshot (SHA), config (H,W,T,objective,dataset), tool order (train.py → export.py → verify), clock. This is the *deterministic replay* pattern from [Rightshold](https://www.rightshold.com/answers/how-to-replay-an-ai-agent-run-deterministically-from-a-recorded-call-order) / [MCOP 2.0](https://github.com/kuonirad/mcop-framework-2.0) — replayable without re-running the expensive part.

## Sources

- Hardware + recipe: [tippipa DinoV2 frozen-cache 5x](http://tiptipa.com/2023/07/15/my-journey-depth-estimation-i-recently-participated/) | [WACV 2026 Pretraining Helps When Capacity Allows](https://arxiv.org/html/2508.02927v2) | [RoB distillation arXiv:2301.09451](https://ar5iv.labs.arxiv.org/html/2301.09451) | [ViT-from-scratch 24h 1GPU arXiv:2211.05187](https://arxiv.org/html/2211.05187) | [SSL on Shoestring Dec 2025 pixel-MAE consensus](https://theadamcolton.github.io/image-ssl-on-a-shoestring)
- Datasets: [torchvision canon](https://docs.pytorch.org/vision/0.8/index.html) | [10 biggest image datasets](https://hackernoon.com/lite/10-biggest-image-datasets-for-computer-vision) | [VideoSet JND QP](https://arxiv.org/pdf/1701.01500)
- House code: [train_local.py](/Users/yourfirstmemory/lab/ascii_video_encoder/train_local.py) | [datasets_industry.py](/Users/yourfirstmemory/lab/ascii_video_encoder/datasets_industry.py) | [optimize.py](/Users/yourfirstmemory/lab/ascii_video_encoder/optimize.py) | [train.py](/Users/yourfirstmemory/lab/ascii_video_encoder/train.py)
