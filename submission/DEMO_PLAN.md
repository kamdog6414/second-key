# Step 3 — Demo Video (shot against finished repo, hold-out in hand)

Planned after hold-out (operator sequence step 3). Shot against finished `submission/repo` with hold-out result.

Commands:
```
python3 -m ascii_video_encoder.cli build-video --lab . --out ascii_video_encoder/outputs/ascii_video.mp4 --height 48 --width 120 --fps 30
python3 -m ascii_video_encoder.cli encode --lab . --height 48 --width 120
python3 -m ascii_video_encoder.cli ember-eval --lab . --live --out /tmp/demo_live.json
ffmpeg -i ascii_video_encoder/outputs/ascii_video.mp4 -frames:v 1 -update 1 ascii_video_encoder/outputs/ascii_video.png -y  # preview if needed
```

Deliverables: 30 fps 70-frame MP4 (960×576, ~867 KB like p0-ship) + preview PNG + `frames.txt` + `RECEIPT.txt` + `SHA256SUMS.txt` — mirroring `receipts/p0-ship` / `ascii_video_encoder/receipts/*` layout. Narration overlays: hold6/morph8 GOP, STTF 1.84×, ONNX 1.06 ms, hold-out mean±CI, frontier saving 417–512×.

