# Step 2 — Fresh 20-Scene Hold-Out (to break closed-world 10/10)

Planned after packaging relay (operator sequence step 2). Cost ~$0.004 at $0.00072/run × 5 reps + 1 calibration.
Seed: fresh (not 42) — e.g. 12345 or 20261202; 20 scenes × (hold+morph) grids; Memex: summaries only, never 70 frames.

Commands (from repo root):
```
python3 -m ascii_video_encoder.cli flywheel --n 200 --out /tmp/holdout_20 --include-mats  # parametric sweep sample
python3 -m ascii_video_encoder.cli ember-eval --lab /tmp/holdout_20 --live --out /tmp/holdout_live.json  # 5 reps
python3 submission/repo/ascii_video_encoder/… evaluate_holdout.py  # mean±CI
```

Hold-out questions must be *open* (scene from unseen seed, second key vocab across 20 themes, hold/morph 4/6/8 variants), not the 10 closed-world Qs in `receipts/wired-and-gaps-*/ember_live_v2.json`. Capture prompt/token trace additively (append to `submission/trace/prompt_token_trace.json` → holdout block) and Merkle-append receipt `receipts/holdout-20scene-*`.

Demo gold: open-world accuracy vs closed-world 10/10, with cost $0.00072/run flat, CI width, and frontier proxy delta ($0.332125 → saving).

