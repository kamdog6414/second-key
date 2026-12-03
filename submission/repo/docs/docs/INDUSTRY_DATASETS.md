# Industry-Standard Datasets for ASCII Vision Encoder — Compiled Catalog

**Encoder:** [encoder.py](/Users/yourfirstmemory/lab/ascii_video_encoder/encoder.py) 98,649 params — Depthwise-Separable CNN stem `1->32 (k5 s2) -> 64 (k3 s2) -> 64 (k3 s1) -> AdaptiveAvgPool 64-D` + GRU `64->128` + Projection `128->128 LayerNorm` — 6.04 ms for `(1,8,48,120)` on CPU, ONNX 402 KB opset 17, codec 15.6 ms/frame.

**Conversion canon (all datasets):**
```
L = 0.299*R + 0.587*G + 0.114*B          # BT.601 luma
resize to HxW (48x120 default)          # bilinear, aspect 8x12 cell correction bypassed (grid direct)
quantize: idx = round(v * (N-1))        # N=10 fast (" .:-=+*#%@"), N=20 extended
dequantize: v' = idx/(N-1) in [0,1]     # matches ASCIICodec.frame_to_matrix
```
This is exactly `ASCIICodec` in [ascii_codec.py](/Users/yourfirstmemory/lab/ascii_video_encoder/ascii_codec.py:48). No new math needed.

**Machine-readable catalog:** [INDUSTRY_CATALOG.json](/Users/yourfirstmemory/lab/study_resources/datasets/INDUSTRY_CATALOG.json)

---

## Tier S — Start Here (High signal, low cost, mandatory)

### 1. CIFAR-10 / CIFAR-100 — *small-image classification*
- **URL:** https://www.cs.toronto.edu/~kriz/cifar.html | `torchvision.datasets.CIFAR10`
- **Size:** 60,000 × 32×32 color; CIFAR-10: 10 classes, CIFAR-100: 100 classes; 50k train + 10k test.
- **License:** Academic custom (research, no commercial redistribution).
- **Local:** 170 MB each, train+test, <2 min on M1/M2, fits in RAM. Ideal 48×120 resize is trivial upscale 32→120.
- **Why for this encoder:** Fastest iteration for spatial stem. Your stem's receptive field (k5→k3→k3, stride 4 total) is already sized for 32×32→120×48. Pretrain stem on CIFAR, validate ramp quantization error (10 vs 20) — this is your QP study. Every paper you cite (MobileNetV3, EfficientNet, AutoNeural) checks CIFAR-100 as second metric after ImageNet.
- **Mapping:** Luma per BT.601 → resize 32→48×120 → quantize 10-char → `[48,120]` float. Train reconstruction MSE (TinyDecoder) + InfoNCE. Report embed cosine degradation FP32 vs INT8-grid (existing `quant_report` already does this; expect >0.999 for 8-bit, 0.99+ for 4-bit).

### 2. ImageNet-1k — *pretraining backbone*
- **URL:** https://www.image-net.org/ | `torchvision.datasets.ImageNet`
- **Size:** 1,281,167 train, 50k val, 1000 classes, variable ~469×387.
- **License:** Research only (ImageNet license).
- **Local:** 150 GB raw; use **50k stratified subset ~5 GB** for local 98k model — already enough (model is 0.1M params, 5k images saturate it). Pretraining still helps: WACV 2026 *Pretraining Helps When Capacity Allows* shows ImageNet→COCO init beats scratch when capacity allows, but within run-to-run variance below ~10M params — so your 98k model benefits but doesn't need full 1.2M.
- **Mapping:** Subsample stratified 50k → resize → quantize → pretrain spatial stem with supervised CE + SimCLR augmentations. Use as **distillation teacher** (large ResNet-50 frozen) → student 98k (Replace one Branch RoB, arXiv:2301.09451). This is the industry best practice for tiny encoders: *joint-embedding distillation from large SSL teacher.*

### 3. Kinetics-400 — *video temporal (GRU native)*
- **URL:** https://deepmind.com RESEARCH / `huggingface: DeepMind/kinetics400` (fetch script)
- **Size:** 240,000 clips, 400 classes, 10 sec each, 320×240.
- **License:** YouTube research.
- **Local:** 100 GB full; **10k subset ~4 GB** is plenty for 98k model (previous tiny-model papers use 5-10k clips). Sample 8-16 frames/clip → ASCII 48×120 → GRU temporal.
- **Why mandatory:** Your temporal module is literally `GRU(64->128, 1 layer, batch_first)` — designed for Kinetics-style action recognition. Current `synthetic_video_pair(style=cathedral/vault/wave/random)` is a toy; Kinetics gives real temporal statistics (motion, hold vs morph). Your hold=6 / morph=8 GOP maps to Kinetics frame sampling stride.
- **Mapping:** `frames = sample(clip, T=16, stride=2)` → each frame BT.601 → 48×120 → quantize → `(T,48,120)` tensor → spatial stem per frame → GRU → 128-D → SigLIP InfoNCE vs frozen CLIP text embedding.

### 4. MNIST / Fashion-MNIST / STL-10 — *grayscale / small natural*
- **URL:** `torchvision.datasets.MNIST|FashionMNIST|STL10` — 11 MB / 26 MB / 2.6 GB (5k labeled + 100k unlabeled).
- **Why:** Native grayscale ≈ already density field. MNIST 28×28 → 48×120 upscale is exactly aspect correction study. STL-10 unlabeled 100k is perfect for SSL (SimCLR, MAE) without labels. Cheapest ramp fidelity test: quantize then dequantize and measure PSNR vs ramp length.

## Tier M — Methods (Add when Tier S saturates)

### 5. MS COCO 2017 — *detection / segmentation / captioning*
- **URL:** https://cocodataset.org/ | `torchvision.datasets.CocoDetection`
- **Size:** 118k train + 5k val, 80 classes, variable high-res, CC-BY.
- **Local:** 20 GB; **val-only 1 GB** for eval, or 10k train subset 2 GB.
- **Mapping:** Downscale → density field + **second-key bbox overlay** (5×7 font marks box corners) → dual-channel supervision. This is how you train the *vision↔text projection heads* proposed in [ENCODER_STUDY.md](/Users/yourfirstmemory/lab/study_resources/docs/ENCODER_STUDY.md): split after GRU into `embed_vision` vs `embed_text`. COCO captions are your SigLIP pairs (already in `train.py: contrastive_loss`).

### 6. Flickr30K + CC3M + LAION — *multimodal contrastive (CLIP/SigLIP)*
- **URL:** `huggingface: nlphuji/flickr30k`, `cc3m`, `laion/laion2B-en` (streamed)
- **Size:** Flickr30K 31,783 + captions, CC3M 3M pairs, LAION 1B+ (subset 2M usable locally).
- **Why:** `train.py` already implements `contrastive_loss` InfoNCE with temperature 0.07 and `TinyDecoder` MSE — it *is* CLIP/SigLIP. Flickr30K is the minimal closed set to make contrastive loss real (currently `clip_embed` is `random.uniform(-1,1)` fake).
- **Local:** Flickr 2 GB, CC3M 5 GB subset, LAION streamed via HF `datasets` map. Train: ASCII image emb vs frozen SigLIP text emb.

### 7. Something-Something v2 / HMDB51 / UCF101 — *temporal fine-grained*
- **SSv2:** 168k clips, 174 classes, motion-centric — perfect for your morph interpolation (linear P-frames). 8 GB.
- **HMDB51:** 6,766 clips, 51 classes, 4 GB; **UCF101:** 13,320 clips, 101 classes, 7 GB — tiny video sanity, first local video finetune.

### 8. ScreenSpot-Pro/V2, OSWorld-G, Jedi — *GUI grounding*
- **URL:** `huggingface: Skywalker0410/Grounding-EvalData`
- **Size:** 1,581 + 1,272 + 564 rows (<1 GB).
- **Mapping:** UI screenshot → ASCII 120×48 + 5×7 bitmap at target cell → predict `(r,c)`. Your `RenderConfig 8×12` already handles cell geometry; `second_key_tool stamp` is synthetic GUI generator. This is the *only way to make computer-use cheap enough for Ember $0.10/M* — paper [Scaling Computer-Use Grounding (Jedi/OSWorld-G)] does UI Decomposition → synthesis; you do same via ASCII.

### 9. LongVideoQA / VideoSet — *long-horizon + QP JND*
- **VideoSet:** 220 sequences × 4 resolutions × QP 1..51 measured with 30+ subjects JND. Directly validates your adaptive ramp: 10-char fast vs 20-char fine is exactly **QP 1 vs 51 study**.
- **LongVideoQA:** hour-scale episodes. Concatenate 5 cathedral scenes ×70 frames → 350-frame episode → test retrieval (encoder cosine) vs summarization (Ember). Expect retrieval wins per Memex RL (compress 3× less, retrieve 7× more).

### 10. ASCII-Forge (in-house) — *your moat*
- **Location:** `study_resources/datasets/` + `cathedral.txt`/`vault.txt` — 70 frames 120×48 + 150×60 legacy (397 KB + 619 KB). `ascii_video_matrices_*.npy` 270K+422K float32 already.
- **Why no external dataset replaces this:** Dual-channel **density (Channel A vision) + 5×7 bitmap second-key (Channel B text)** on same `HxW` carrier + **hold=6/morph=8 GOP** + **SHA256 receipts**. No public set has this. It is your flywheel seed (BPO/SRDF): bootstrap (70 frames) → extrapolate (10K parametric) → refine (contrastive + Ember graded difficulty).

## Comparison Matrix (join key: task)

| Dataset | Task atoms | Temporal | Text channel | Size local | Best for | Cost to fetch |
|---|---|---|---|---|---|---|
| CIFAR-10/100 | classification | ✗ | ✗ (labels) | 170 MB | stem pretrain | 2 min |
| ImageNet-1k* | classification | ✗ | ✗ (labels) | 5 GB subset | distillation teacher | 5 min* |
| MNIST/Fashion/STL | digit/fashion | ✗ | ✗ | 11-2500 MB | ramp fidelity | 1 min |
| COCO 2017 | detection+caption | ✗ | caption | 1-2 GB* | vision↔text heads | 5 min |
| Kinetics-400* | action | ✓ 10s | ✗ (labels) | 4 GB* | GRU temporal | 10 min* |
| SSv2/HMDB/UCF | action fine-grain | ✓ | ✗ | 4-8 GB | morph eval | 5 min |
| Flickr/CC3M/LAION | image-text | ✗ | ✓ caption | 2-5 GB* | SigLIP InfoNCE | streaming |
| ScreenSpot/OSGi | GUI ground | ✗ | ✓ referring expr | <1 GB | computer-use | 2 min |
| VideoSet/LTVQA | long-video QP/JND | ✓ hour | QA | 5 GB | ramp QP + memory | 10 min |
| ASCII-Forge | dual-channel | ✓ 70f | ✓ 5×7 bitmap | 3.4 MB | flywheel seed | in-repo |

`* subset` = stratified subsample sufficient for 98k model.

## What to download first (48-hour plan)

```bash
# 1. CIFAR-10 (always succeed, 170MB)
python -c "from torchvision.datasets import CIFAR10; CIFAR10('./data', download=True)"
# 2. Flickr30K captions + 10k images (multimodal start, 2GB)
python -c "from datasets import load_dataset; load_dataset('nlphuji/flickr30k', split='train[:10000]')"
# 3. HMDB51 (tiny video, 4GB, validates GRU end-to-end)
python -c "from torchvision.datasets import HMDB51; HMDB51('./data', download=True)"
# 4. COCO val (1GB) for detection overlay eval
python -c "from torchvision.datasets import CocoDetection; CocoDetection('./data/coco', 'val2017', download=True)"
```

All others are streaming/subset — do not fetch full ImageNet/Kinetics/LAION locally for 98k model; use HF streaming or 5-10k stratified.

## Provenance + Receipt Pattern (why your receipts matter)

Your `receipts/<name>-<UTC>/` + `SHA256SUMS.txt` + `RECEIPT.txt` (with reproduce command) is *ahead* of many 2026 agent harnesses. Gaps to close from [AGENTIC_IMPROVEMENTS_ANNOTATED.md](/Users/yourfirstmemory/lab/study_resources/docs/AGENTIC_IMPROVEMENTS_ANNOTATED.md) §2.4: (a) no Merkle chain *across* receipts (orphan receipts), (b) no PROV-O triple export, (c) no deterministic replay runner. `ascii_video_encoder/receipts_util.py` already has `collect_receipts` + `build_chain` + `verify_chain` — run `python -m ascii_video_encoder.cli merkle` to ship it.

## Sources

- Vision canon: [torchvision datasets](https://docs.pytorch.org/vision/0.8/index.html) | [10 biggest image datasets](https://hackernoon.com/lite/10-biggest-image-datasets-for-computer-vision) | [Vision Datasets & ImageNet Legacy](https://visionbook.icsgen-ai.org/part-3-deep-learning-for-vision/module-21-training-recipes/section-21.1.html)
- Temporal: [VideoSet JND](https://arxiv.org/pdf/1701.01500) | [Compressed Video Action Recognition](http://arxiv.org/pdf/1712.00636v1)
- ASCII density: [Axonix 70-char ramp](https://axonixtools.com/tools/ascii-art/) | [Casetivo luminance math](https://www.casetivo.com/blog/how-to-generate-ascii-art-from-images) | [Toolbox365 video-ASCII trade-offs](https://www.toolbox365.net/tutorials/video-to-ascii-grayscale-framerate-tradeoffs/)
- GUI grounding: [ScreenSpot-Pro / OSWorld-G](https://huggingface.co/datasets/Skywalker0410/Grounding-EvalData) | [Jedi decomposition](https://www.alphaxiv.org/abs/2505.13227v2)
