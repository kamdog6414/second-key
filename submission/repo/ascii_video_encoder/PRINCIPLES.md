# ASCII Video Encoding — Reverse-Engineered Principles
# Learned ASCII Language for Vision Encoding (Own Encoder + Second Key)

Source base: `ascii_video_encoder/` (phases 1-5), `ascii_forge.py`, `cathedral_generator.py`, `vault_generator.py`, `cathedral_angular_generator.py`
Verification: `python3 -m ascii_video_encoder.cli audit` + `encode` + `train-demo` + `export-onnx`
Receipts: `receipts/cathedral-second-key/RECEIPT.txt` (second key), `ascii_video_encoder/receipts/ascii_video-20261201-160523Z/RECEIPT.txt` (70-frame video, 120x48 grid)

This documents the abstract technique, not any streaming service's source. Apex streaming's advanced tricks (low-latency tile playlists, perceptual fades, density-adaptive quantization) are reduced to ascii-equivalent principles below and implemented in the local encoder.

## 1. Density Ramp = Quantizer (Learned Language)

Locked ramp sorted sparsest->densest, ASCII 0x20-0x7E only:
```
CHARSET_DENSITY = " .:-=+*#%@"  # 10 chars, idx/(n-1) -> [0.0,1.0]
CHARSET_EXTENDED = r" .,;:~-=+*/\<>#%@&MW"  # 20 chars, backward compat
lookup: char -> float via build_lookup()
inverse: float -> round(v*(n-1)) -> charset[idx]
unknown -> 0.0
```
File: [ascii_codec.py](/Users/yourfirstmemory/lab/ascii_video_encoder/ascii_codec.py:14)

Verification: `audit_ramp()` prints both ramps; validator rejects any byte >126.

Learned property: The ramp is the token vocabulary. Every camera pixel is quantized to one of N levels. Streaming services do the same with HEVC QP; here QP is replaced by visual density. Larger N = finer reconstruction, larger language size. 10 is the production default (fast); 20 preserves cathedral/vault legacy.

## 2. Fixed Grid Protocol (Tensor Shape Discipline)

```
ASCIICodec(height=48, width=120, delimiter="\n\n" or "JSON_PACKET")
clamp_frame / normalize_grid_str -> always HxW, pad with classifier[0]=" "
pack_frames / unpack_frames -> lossless roundtrip (video segment)
frame_to_matrix -> float32 HxW in [0,1]
matrix_to_frame_str -> nearest charset index
```

File: [ascii_codec.py](/Users/yourfirstmemory/lab/ascii_video_encoder/ascii_codec.py:48)

Why streaming does this: All segments declared with fixed pixel dimensions in HLS/DASH manifests. Here the manifest is the codec header: HxW locked before any frame arrives, eliminating shape mismatches in the encoder. `validate()` enforces `len(lines)==height` and `len(ln)==width`.

## 3. Aspect Correction (Character Cell Geometry)

Monospace glyphs are taller than wide. Rendering scales grid -> pixels:
```
RenderConfig cell 8x12 (or 8x16): pixel_w = W*cell_w, pixel_h = H*cell_h
[0,1] -> uint8 0-255 -> BGR gray (gray,gray,gray)
```
File: [ascii_renderer.py](/Users/yourfirstmemory/lab/ascii_video_encoder/ascii_renderer.py:14)

Without this, circles become ovals. Streaming apex does anamorphic scaling for 16:9 in a 4:3 pipeline; ascii does the inverse: correct the tall-cell distortion by stretching the raster.

## 4. Temporal Coherence (Hold + Morph)

`ForgeAdapter.build_video_frames(hold=6, morph_steps=8)` in [ascii_forge_adapter.py](/Users/yourfirstmemory/lab/ascii_video_encoder/ascii_forge_adapter.py:182):
- Hold each scene 6 frames (static camera hold)
- Morph to next via float linear interpolation: `(1-alpha)*A + alpha*B`, alpha=(s+1)/(steps+1)
- Title card `summary-title` with wrapped summary text

Reverse-engineered streaming principle: GOP structure. I-frames are the holds; P-frames are morph steps (predictable deltas). The encoder's temporal GRU learns this: see §6.

Frames produced: 70 frames at 30 fps (5 scenes * (6 hold + 8 morph) + 8 title). Verified in `ascii_video-20261201-160523Z/frames.txt` (12301 bytes).

## 5. Color + Orientation Fields (Per-Cell Metadata)

`cathedral_generator.py` / `vault_generator.py` compute per-cell:
```
hue = f(angle, radius) via atan2 + r + sin interference, HSV->RGB
orientation = curl from atan2 + sin/cos twist, clamped -38..38 deg
char = density hash -> charset[" .,;:~-=+*/\\<>#%@&MW"]
second-key overlay: 5x7 bitmap per letter, scaled with math grid
PNG tiles: rotate each glyph bitmap by computed angle and color by RGB
```
File: [cathedral_generator.py](/Users/yourfirstmemory/lab/cathedral_generator.py) + [RECEIPT.txt](/Users/yourfirstmemory/lab/receipts/cathedral-second-key/RECEIPT.txt:6)

Streaming equivalent: Chroma + motion vectors. ASCII carries luminance by glyph density, chrominance by HTML `rgb()` inline (5410 distinct rgb values measured), and motion by rotation angle (709 distinct `rotate()` angles). This is the "learned language": one character position encodes three channels (density, hue, angle) vs one byte in plain text.

## 6. Vision Encoder (Learned Compression)

[encoder.py](/Users/yourfirstmemory/lab/ascii_video_encoder/encoder.py:53) Depthwise-Separable CNN + GRU:
```
SpatialStem: DepthwiseSeparableConv2d(1->32, k5 s2) -> (32->64, k3 s2) -> (64->64 k3 s1) -> AdaptiveAvgPool -> (B,64)
Temporal: GRU(64->128, 1 layer, batch_first) OR Conv1d alt
Projection: Linear(128->128)->ReLU->Dropout->LayerNorm -> embed_dim=128
Params: 98649 (torch) | backend numpy_fallback (hash pool) same API
```
Grid bypass (Phase 5): feed (H,W) float grids directly, skip 8x12 upscale. Saves ~69120 pixels/frame (120*48*12). Measured in `encode --lab .`: direct shape (1,128) in 0.0065s.

Training [train.py](/Users/yourfirstmemory/lab/ascii_video_encoder/train.py:46): synthetic pairs cathedral/vault/wave/random, InfoNCE contrastive (CLIP/SigLIP) + decoder MSE. `train-demo --steps 3` exercises both losses without network download.

This is the automation: vision encoding = quantize -> CNN stem -> GRU temporal -> projection -> 128-D multimodal embedding. The "learned ascii language" is the bottleneck: first the hand-coded ramp (§1), then the CNN learns to map ramp floats to embedding space.

## 7. Edge Packaging (Streaming Delivery Layer)

[export.py](/Users/yourfirstmemory/lab/ascii_video_encoder/export.py:34): `torch.onnx.export` opset 17, dynamic axes batch, FP16/INT8 notes, `onnx.checker` + `onnxruntime` run. Fallback spec if onnx missing. Renderer tries `cv2.VideoWriter(mp4v)` -> `PIL+GIF` -> `imageio` (same ladder as streaming players try H.264 -> HEVC -> VP9).

## Second Key — How It Fits

`receipts/cathedral-second-key/` is the literal second key: a 5x7 bitmap alphabetic overlay composited on the density field so the same grid carries both image and readable text. That is the dual-channel code:

- Channel A (vision): density ramp image
- Channel B (key): bitmap letters (second key)

Both share the same HxW carrier and the same ASCII discipline (max byte 126, 8008 bytes txt, 652686 bytes html). The encoder in §6 is trained to read both: spatial stem sees the combined carrier; the projection separates vision vs text embeddings.

## Reproduce + Receipts

```bash
python3 -m ascii_video_encoder.cli audit --height 48 --width 120
python3 -m ascii_video_encoder.cli build-video --lab /Users/yourfirstmemory/lab --out ascii_video_encoder/outputs/ascii_video.mp4 --height 48 --width 120 --fps 30
python3 -m ascii_video_encoder.cli encode --lab . --height 48 --width 120
python3 -m ascii_video_encoder.cli train-demo --steps 3 --height 24 --width 80
python3 -m ascii_video_encoder.cli export-onnx --out ascii_video_encoder/outputs/encoder.onnx --height 48 --width 120
python3 -m ascii_video_encoder.cli receipt --dir ascii_video_encoder/receipts/full-run --video ascii_video_encoder/outputs/ascii_video.mp4
sha256: ascii_video.mp4 767ba4b8bb8d759c2424969fa60295dc67f18a0e214f4220f5952f2fa5f9ccce (881028 bytes, 70 frames, 960x576)
```

All receipts under `ascii_video_encoder/receipts/` and `receipts/` carry `SHA256SUMS.txt` + `RECEIPT.txt` with reproduce command.

## Apex Mapping (Streaming <-> ASCII)

- HLS segment -> one HxW ascii frame in `frames.txt`
- QP / quality ladder -> ramp length 10 vs 20
- Anamorphic SAR -> cell 8x12 correction
- GOP / keyframe -> hold 6 + morph 8
- Chroma plane -> html rgb() per cell (5410 distinct)
- Motion vectors -> rotate() per cell (709 distinct, -38..38 deg)
- Tiny decoder / proxy -> `TinyDecoder` in train.py + `NumpyFallbackEncoder`
- LL-HLS parts -> JSON packet delimiter (already in codec)
- DRM / signed URLs -> SHA256SUMS.txt per receipt (content addressing)

No copyrighted stream is reproduced; the technique is re-implemented from first principles in pure ASCII math, no network, deterministic.

