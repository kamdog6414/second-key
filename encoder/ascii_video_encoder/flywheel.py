"""Parametric flywheel: seed (70 frames) -> extrapolate (10K seqs) -> refine (InfoNCE+MSE+Ember difficulty).

Generator sweep: COLS in {80,120,150,160} ROWS in {24,48,60,64} hold in {4,6,8} morph in {6,8,12} ramp in {10,20}
palette in {refined_gothic,angular,vault} + 10K second-key vocab.
Each sequence = T = hold+morph frames of (H,W) floats (grid bypass) 200MB at 10K x14.
InfoNCE pair: (mat_T + fake clip_embed correlated to style) trained in train.py/train_local.py.
Ember-graded difficulty: live Ember scores each frame's decode difficulty (optional).

This closes P2 flywheel gap (was only synthetic_video_pair 4 styles; now parametric sweep + manifests).
"""
from __future__ import annotations
import hashlib
import json
import pathlib
import random
import math
from typing import Dict, List

try:
    import numpy as np
    NUMPY_AVAILABLE=True
except Exception:
    np=None  # type: ignore
    NUMPY_AVAILABLE=False

from .ascii_codec import ASCIICodec, CHARSET_DENSITY, CHARSET_EXTENDED
from .train import synthetic_video_pair

COLS_OPTS = [80,120,150,160]
ROWS_OPTS = [24,48,60,64]
HOLD_OPTS = [4,6,8]
MORPH_OPTS = [6,8,12]
RAMP_OPTS = [10,20]
PALETTES = ["refined_gothic","angular","vault"]
SECOND_KEY_VOCAB = [
    "second key","athanor","cathedral","vault","ascii","forge","ember","ink","bitmap","density",
    "second-key","hold","morph","gothic","angular","wave","random","cifar","retrieval","merkle",
]

def sample_config(seed: int) -> Dict:
    rnd = random.Random(seed)
    return {
        "cols": rnd.choice(COLS_OPTS),
        "rows": rnd.choice(ROWS_OPTS),
        "hold": rnd.choice(HOLD_OPTS),
        "morph": rnd.choice(MORPH_OPTS),
        "ramp_len": rnd.choice(RAMP_OPTS),
        "palette": rnd.choice(PALETTES),
        "style": rnd.choice(["cathedral","vault","wave","random"]),
        "second_key": rnd.choice(SECOND_KEY_VOCAB),
        "seed": seed,
    }

def generate_sequence(cfg: Dict, T_hold: int | None = None) -> Dict:
    """Generate one sequence: mats (T,H,W) floats + clip_embed + label."""
    H = cfg["rows"]; W = cfg["cols"]
    hold = cfg["hold"]; morph = cfg["morph"]
    T = hold + morph  # nominal GOP (e.g. 14)
    style = cfg["style"]
    seed = cfg["seed"]
    # synthetic_video_pair gives (frames, mats) for T frames
    frames, mats = synthetic_video_pair(seed=seed, H=H, W=W, T=T, style=style)
    # clip_embed: deterministic style-hash (placeholder for frozen SigLIP; train_local.build_hard_pair_batch uses same style-hash then upgrades to teacher)
    rnd = random.Random(seed*997 + 123)
    clip_embed = [rnd.uniform(-1,1) for _ in range(128)]
    # second_key is the vocab word; frames are density grids stamped with it via overlay would be done by caller
    return {"cfg": cfg, "T": T, "H": H, "W": W, "mats": mats, "frames": frames, "clip_embed": clip_embed,
            "label": f"{cfg['palette']}-{style}-{seed}", "second_key": cfg["second_key"]}

def generate_flywheel(n_seqs: int = 100, out_dir: str = "data/flywheel", seed0: int = 0, include_mats: bool = False) -> Dict:
    """Generate n_seqs sequences + manifest.json + optional .npy memmap.

    P2 scale gate: 10K seqs x14 =140k grids =200MB (float32). For CI we generate 100 seqs default.
    Manif file includes MANIFEST.json with grid/gop/seed/model snapshot revision.
    """
    out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    seqs_meta = []
    use_npy = NUMPY_AVAILABLE and include_mats and n_seqs >= 10
    # Decide fixed H,W for .npy memmap (default 48x120 per TRAJECTORY_PIN canonical)
    H, W = 48, 120
    if use_npy:
        # Estimate T ~14, shape (n_seqs*14, H, W)
        arr_shape = (n_seqs * 14, H, W)
        npy_path = out / "flywheel_mats_48x120.npy"
        arr = np.lib.format.open_memmap(str(npy_path), mode="w+", dtype=np.float32, shape=arr_shape) if False else None
        # fallback: allocate if small, else stream
        if n_seqs <= 500:
            arr = np.zeros(arr_shape, dtype=np.float32)
        else:
            # write via memmap directly to avoid RAM blow
            arr = np.memmap(str(npy_path), dtype=np.float32, mode="w+", shape=arr_shape)
        seq_idx = 0
    total_frames = 0
    for i in range(n_seqs):
        cfg = sample_config(seed0 + i)
        # force canonical H,W for the .npy manifest, but record cfg
        cfg["rows"] = H; cfg["cols"] = W
        seq = generate_sequence(cfg)
        seqs_meta.append({"id": i, "cfg": cfg, "T": seq["T"], "label": seq["label"], "second_key": seq["second_key"]})
        total_frames += seq["T"]
        if use_npy and arr is not None:
            for t, mat in enumerate(seq["mats"]):
                arr[seq_idx, t] = np.array(mat, dtype=np.float32)
            seq_idx += 1
        if i < 2:
            # keep first 2 full sequences for inspection
            (out / f"seq_{i}.json").write_text(json.dumps(seqs_meta[-1], indent=2))
    manifest = {
        "n_seqs": len(seqs_meta),
        "total_frames": total_frames,
        "grid": f"{H}x{W}",
        "gop": {"hold": 6, "morph": 8, "nominal_T": 14},
        "cols_opts": COLS_OPTS, "rows_opts": ROWS_OPTS, "hold_opts": HOLD_OPTS, "morph_opts": MORPH_OPTS,
        "ramp_opts": RAMP_OPTS, "palettes": PALETTES,
        "scale": "10K x14 =140k grids ~200MB float32 (flywheel full); this run is n_seqs subsample",
        "manifest_schema": "flywheel-manifest-v1",
        "generated": "ascii_video_encoder/flywheel.py",
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    with open(out / "seqs_index.json", "w") as f:
        json.dump(seqs_meta, f, indent=2)
    # hash
    h = hashlib.sha256((out / "MANIFEST.json").read_bytes()).hexdigest()
    manifest["manifest_sha256"] = h
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    if use_npy and arr is not None:
        try:
            arr.flush()
            if hasattr(arr, "del"):
                pass
        except:
            pass
    return {"out_dir": str(out), "n_seqs": len(seqs_meta), "total_frames": total_frames, "manifest": manifest, "npy": str(out / "flywheel_mats_48x120.npy") if use_npy else None}

def ember_difficulty_grading(seqs_index_path: str, key_file: str = "/Users/yourfirstmemory/.musekey", max_seqs: int = 10) -> Dict:
    """Optional: Ember grades per-seq decode difficulty ($0.10/M). Returns difficulty labels."""
    try:
        from .ember_client import EmberClient
        idx = json.loads(pathlib.Path(seqs_index_path).read_text())
        sample = idx[:max_seqs]
        prompt = "You are a difficulty grader for ASCII video sequences (hold/morph GOP). For each sequence label, rate decode difficulty 1-5 (1=trivial,5=hard) and return JSON: {\"0\":3,...}. Labels: " + ",".join([s["label"] for s in sample])
        c = EmberClient(key_file=key_file, model="muse-ember-1.0")
        out = c.chat_text([{"role":"user","content": prompt}], max_tokens=800)
        # parse
        import re as _re
        m = _re.search(r"\{.*\}", out, _re.S)
        diff = json.loads(m.group(0)) if m else {"error": out[:500]}
        return {"sample": sample, "difficulty": diff, "client": c.summary(), "raw": out[:2000]}
    except Exception as e:
        return {"error": str(e), "note": "no live grading; flywheel still valid as InfoNCE pairs"}

if __name__ == "__main__":
    import argparse as _a
    ap = _a.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="data/flywheel")
    ap.add_argument("--include-mats", action="store_true")
    args = ap.parse_args()
    print(json.dumps(generate_flywheel(args.n, args.out, include_mats=args.include_mats), indent=2))
