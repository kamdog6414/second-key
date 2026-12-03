# ASCII Video + Vision Encoder - Start to Finish

Turns last 4 turns + `ascii_forge.py` into a reproducible ASCII video and a lightweight vision encoder, with receipts kept at each phase.

## Runtime (spec)

- Python 3.10+ (tested on 3.9 with fallbacks; 3.10+ recommended)
- Core: `numpy`, `opencv-python`, `torch`
- Edge: `onnx`, `onnxruntime`

## Install

```bash
pip install numpy opencv-python torch onnx onnxruntime
# or minimal (falls back to PIL + numpy):
pip install numpy pillow
```

## Build Order

### Phase 1 - Protocol & Vocabulary (`ascii_codec.py`)

- Locked density ramp: `" .:-=+*#%@"` (10 chars, sorted sparsest->densest, ASCII 0x20-0x7E)
- Extended 20-char ramp `r" .,;:~-=+*/\<>#%@&MW"` kept for backward compat with cathedral generators (same [0,1] normalization)
- Fixed `HxW`, delimiter `\n\n` or JSON packet, clamp/pad enforcement
- Lookup: `index/(len-1)` -> `[0.0,1.0]`, unknown -> `0.0`
- `pack_frames` / `unpack_frames` preserves tensor shape

### Phase 2 - Rendering (`ascii_renderer.py`)

- `grid-to-matrix` parser (`frame_to_matrix` -> `float32 HxW`)
- Aspect scaling `8x12` (default) / `8x16`: pixel `W*cell_w x H*cell_h`
- `color-space`: normalized `[0,1]` -> `uint8 0-255` -> `BGR` gray->3ch
- Writer: `mp4v`/`H.264` at locked FPS, fallback `PIL GIF` if cv2 missing, preview PNG always

### Phase 3 - Encoder (`encoder.py`)

- Spatial: Depthwise-Separable CNN stem (`(B,1,H,W)->(B,64)`)
- Temporal: 1-layer GRU over `(B,T,64)` (or `Conv1d` alt)
- Projection: `(B,hidden)->(B,embed_dim)` L2/LayerNorm ready for multimodal align
- Fallback: `NumpyFallbackEncoder` (hash+pool, no torch) with same API

### Phase 4 - Training (`train.py`)

- Synthetic pairing: `synthetic_video_pair` styles `cathedral/vault/wave/random`
- Objectives: reconstruction `(decoder MSE)` and InfoNCE contrastive `CLIP/SigLIP`
- Train loop works with or without torch (fallback reports cosine gap)

### Phase 5 - Edge (`export.py`)

- Grid bypass: encode directly from `(H,W)`float grids, skip `8x12` upscale (memory saved `W*H*12` px/frame)
- Export: `torch.onnx.export` `opset 17` dynamic axes `batch`, `fp16`/`int8` notes, `onnx.checker` + `onnxruntime` run
- Fallback spec if onnx not installed

### Forge Adapter (`ascii_forge_adapter.py`)

Last 4 turns history:
1. `cathedral.txt` (v1 rainbow) -> `receipts/cathedral-second-key/RECEIPT.txt`
2. `cathedral.txt` (refined gothic 150x60) -> `receipts/cathedral-refined-*/RECEIPT.txt`
3. `cathedral_angular.txt` -> `receipts/cathedral-angular-*/RECEIPT.txt`
4. `vault.txt` + `ascii_forge.py` -> `receipts/vault-*/RECEIPT.txt`

`ForgeAdapter.build_video_frames` extracts each grid, holds `6` frames, morphs `8` steps via float lerp, ends with title card from all labels.

## Usage

```bash
python -m ascii_video_encoder.cli audit --height 48 --width 120
python -m ascii_video_encoder.cli build-video --lab /Users/yourfirstmemory/lab --out ascii_video_encoder/outputs/ascii_video.mp4 --height 48 --width 120 --fps 30
python -m ascii_video_encoder.cli encode --lab . --height 48 --width 120
python -m ascii_video_encoder.cli train-demo --steps 3 --height 24 --width 80
python -m ascii_video_encoder.cli export-onnx --out ascii_video_encoder/outputs/encoder.onnx --height 48 --width 120
python -m ascii_video_encoder.cli receipt --dir ascii_video_encoder/receipts/full-run --video ascii_video_encoder/outputs/ascii_video.mp4
```

## Receipts

Each `build-video` creates `ascii_video_encoder/receipts/<video>-<UTC>/` with:
- `*.mp4` (or fallback `.gif`), preview `.png`, `frames.txt`, `RECEIPT.txt`, `SHA256SUMS.txt`
- Full manual receipt via `receipt` subcommand copies all `*.py` sources for audit

Hashes are `sha256` over binary; `RECEIPT.txt` records config, frame counts, charset, encoder info, and reproduce command.

## Verification

```bash
python -m ascii_video_encoder.cli audit
python -m ascii_video_encoder.cli encode
python -m ascii_video_encoder.cli train-demo
```
