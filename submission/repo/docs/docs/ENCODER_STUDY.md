# Vision Encoder Study — How to Use Locally

## Prerequisites

Python 3.10+ recommended, 3.9 works with fallbacks. Deps: numpy, opencv-python, torch, onnx, onnxruntime, pillow. Already present on this host per audit: numpy 1.26.4 torch 2.2.2 opencv 4.10 pillow 11.3 onnx 1.16 onnxruntime 1.19.

Missing: ffmpeg (brew not present), blender. Fallback: opencv `mp4v` codec -> `PIL GIF` -> `imageio`. Renderer tries ladder identical to streaming players (H.264->HEVC->VP9). For high-quality mp4, install static ffmpeg:

```
# without brew, use static binary (mac arm64):
curl -L https://evermeet.cx/ffmpeg/ | grep -o 'https://.*ffmpeg.*\.zip' | head -1
```
Or rely on cv2 fallback; receipts record what succeeded.

## Core APIs

```
from ascii_video_encoder.ascii_codec import ASCIICodec, CHARSET_DENSITY
codec = ASCIICodec(48,120)
mat = codec.frame_to_matrix(frame_str)  # HxW float [0,1]
inv = codec.matrix_to_frame_str(mat)    # -> charset
blob = codec.pack_frames([f1,f2])       # delimiter \n\n
frames = codec.unpack_frames(blob)

from ascii_video_encoder.encoder import EncoderConfig, get_encoder
enc = get_encoder()  # tries torch, falls back
emb = enc.encode_sequence(mat_list)    # (1,128) or encode single frame

from ascii_video_encoder.train import synthetic_video_pair
pair = synthetic_video_pair(style="cathedral", H=48,W=120)  # dict with frames, contrastive
```

## Training demo

```
python -m ascii_video_encoder.cli train-demo --steps 3 --height 24 --width 80
```

## ONNX export

```
python -m ascii_video_encoder.cli export-onnx --out ascii_video_encoder/outputs/encoder.onnx
```

Dynamic axes batch, opset 17, checker + runtime run.

## Second-key aware training

Provide `second_key` string per frame as text channel. Encoder sees combined density+string. For two-channel embedding, separate projection heads after GRU: `embed_vision` vs `embed_text`. See PRINCIPLES §6.

## Study PDFs (local):

- If you want streaming spec: fetch HLS draft (Apple) + DASH spec; no network needed, principles mapped to ASCII above.
- Vision transformers: use torch docs offline after `pip download`? Keep local copies under study_resources/docs if requested.

