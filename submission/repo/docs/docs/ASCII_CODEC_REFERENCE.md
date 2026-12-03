# ASCII Video Encoder — Study Reference

Phase 1 codec (`ascii_codec.py`):

- `CHARSET_DENSITY=" .:-=+*#%@"` 10 chars, sorted sparsest->densest, index/(n-1) -> [0,1]
- `CHARSET_EXTENDED=r" .,;:~-=+*/\<>#%@&MW"` 20 chars for legacy cathedral/vault
- `ASCIICodec(H,W)` clamp/pad, normalize_grid_str, pack/unpack with delimiter `\n\n` or `JSON_PACKET`, frame_to_matrix float32, matrix_to_frame_str round((v*(n-1))) -> charset.

Phase 2 rendering (`ascii_renderer.py`):

- `RenderConfig(cell 8x12 default, 8x16 alternative)` pixel_w=W*8 pixel_h=H*12 corrects tall monospace.
- color: [0,1]->uint8 0-255->BGR gray (gray,gray,gray) via openCV `VideoWriter(mp4v)` fallback PIL GIF, imageio. Preview png first frame always.

Phase 3 encoder (`encoder.py`):

- Depthwise-Separable CNN stem 1->32 k5 s2, 32->64 k3 s2, 64->64 k3 s1, AdaptiveAvgPool 1x1 -> (B,64)
- Temporal GRU 64->128 1-layer batch_first OR Conv1d alt, Projection Linear 128->128 ReLU Dropout LayerNorm -> embed_dim 128, 98649 params
- `NumpyFallbackEncoder` hash+pool if torch missing, same API, direct shape (1,128) 0.0065s grid bypass saves 120*48*12 pixels.

Phase 4 training (`train.py`):

- synthetic pairs cathedral/vault/wave/random, TinyDecoder, InfoNCE contrastive CLIP/SigLIP + decoder MSE, train-demo works without torch.

Phase 5 export (`export.py`):

- ONNX opset 17 dynamic batch, fp16/int8 notes, check + onnxruntime. Fallback spec if missing.

APEX mapping to streaming:

- HLS segment -> HxW ascii frame in frames.txt
- QP -> ramp length 10 vs 20
- Anamorphic SAR -> cell 8x12
- GOP -> hold 6 morph 8
- Chroma -> rgb() per cell (5410 distinct measured)
- Motion vectors -> rotate() per cell (709 distinct, -38..38 deg)
- TinyDecoder -> NumpyFallback + TinyDecoder
- LL-HLS -> JSON packet delimiter
- DRM -> SHA256SUMS

See PRINCIPLES.md for full coefficients.
