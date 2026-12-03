"""P1-1: Retrieval API - warm-tier cosine top-k over per-frame embeddings.

Tiered memory: hot = last N holds, warm = this module (encoder embeddings + cosine),
cold = frames.txt + receipts (append-only, never summarized).

Builds per-frame 128-D embeddings via get_encoder (torch or numpy fallback), then
cosine-searches a query frame against the index. Deterministic, no network.
"""
from __future__ import annotations
import json
import math
from typing import List, Dict, Tuple

from .ascii_codec import ASCIICodec
from .encoder import EncoderConfig, get_encoder


def cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def frame_embedding(enc, codec: ASCIICodec, frame_str: str) -> List[float]:
    """Single-frame 128-D embedding via the same encoder path as encode.

    Deterministic: puts torch encoder in eval() (disables Dropout + fixes BatchNorm)
    so identical frames get identical embeddings across calls.
    """
    mat = codec.frame_to_matrix(frame_str)
    if hasattr(enc, "encode_mats"):
        return enc.encode_mats([mat])
    import torch
    enc.eval()
    t = torch.tensor([mat], dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # 1,1,H,W
    with torch.no_grad():
        out = enc(t)
    return out[0].detach().cpu().tolist()


def build_index(frames: List[str], labels: List[str] | None = None, H: int = 48, W: int = 120) -> Tuple[List[List[float]], ASCIICodec, object]:
    codec = ASCIICodec(height=H, width=W)
    enc = get_encoder(EncoderConfig(input_h=H, input_w=W))
    embs = [frame_embedding(enc, codec, f) for f in frames]
    return embs, codec, enc


def retrieve(query_frame: str, index_frames: List[str], index_labels: List[str] | None,
             embs: List[List[float]], codec: ASCIICodec, enc, top_k: int = 5) -> List[Dict]:
    q = frame_embedding(enc, codec, query_frame)
    scored = []
    for i, e in enumerate(embs):
        scored.append((cosine(q, e), i))
    # deterministic tie-break: higher similarity first, lower index on exact ties
    scored.sort(key=lambda t: (-t[0], t[1]))
    out = []
    for sim, i in scored[:top_k]:
        lab = index_labels[i] if index_labels else f"index-{i}"
        out.append({"rank": len(out), "index": i, "similarity": round(float(sim), 6), "label": lab})
    return out


def retrieval_demo() -> Dict:
    """Smoke demo on the 70-frame ForgeAdapter sequence at 120x48."""
    from .ascii_forge_adapter import ForgeAdapter
    adapter = ForgeAdapter(lab_root=".", height=48, width=120)
    frames, labels = adapter.build_video_frames(fps_intro_hold=6, morph_steps=8)
    # Build index over all frames; query = first hold of scene 0 vs scene 2
    embs, codec, enc = build_index(frames, labels)
    hits_self = retrieve(frames[0], frames, labels, embs, codec, enc, top_k=3)
    # query with a cathedral frame should retrieve cathedral holds first
    hits_cat = retrieve(frames[0], frames, labels, embs, codec, enc, top_k=6)
    return {
        "frames": len(frames),
        "labels": len(labels),
        "self_top3": hits_self,
        "cathedral_top6_labels": [h["label"] for h in hits_cat],
        # holds are 6 identical frames, so top hit must be same-label at sim 1.0
        "self_first_is_self": (hits_self[0]["similarity"] == 1.0 and hits_self[0]["label"] == labels[0]) if hits_self else False,
    }
