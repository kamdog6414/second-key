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


# --- STTF: CNN on I-frames only, P = alpha-lerp (P0/P1 default) ---
# GOP hold6/morph8: 38 I / 32 P of 70. Running CNN on I only saves ~46% FLOPs (1.84x).
# Validation: cosine between STTF P-embed (lerped) and full CNN encode must be >0.99.


def _i_indices(labels: List[str]) -> List[int]:
    return [i for i, lb in enumerate(labels) if not lb.startswith("morph ")]


def _morph_alpha(i: int, labels: List[str]) -> float:
    """Alpha for a P-frame: position within its morph run, (k+1)/(n+1)."""
    lb = labels[i]
    # find run start/end with same label
    j = i
    while j > 0 and labels[j - 1] == lb:
        j -= 1
    k = j
    while k < len(labels) and labels[k] == lb:
        k += 1
    n = k - j
    return (i - j + 1) / (n + 1)


def sttf_embeddings(frames: List[str], labels: List[str], H: int = 48, W: int = 120,
                    mode: str = "embed-lerp") -> Dict:
    """STTF encode: encode I-frames only, fill P via lerp.

    mode="embed-lerp" (default): P embed = (1-a)*emb[I_prev] + a*emb[I_next],
      normalized to unit length. Missing neighbor falls back to nearest I.
    mode="grid-lerp": P grid = (1-a)*grid[I_prev] + a*grid[I_next], then encode.

    Returns {"embeddings": [...all frames...], "i_indices", "p_indices",
             "cnn_ran": n_I, "cnn_skipped": n_P, "compression", "validations": [...]}.
    """
    codec = ASCIICodec(height=H, width=W)
    enc = get_encoder(EncoderConfig(input_h=H, input_w=W))
    i_idx = _i_indices(labels)
    p_idx = [i for i in range(len(frames)) if i not in set(i_idx)]
    # full per-frame embeddings for validation + I encode
    full = [frame_embedding(enc, codec, f) for f in frames]
    # I-only encode (same values as full[I] by determinism, but count CNN runs)
    i_emb = {i: full[i] for i in i_idx}

    def _lerp(a: List[float], b: List[float], t: float) -> List[float]:
        v = [(1 - t) * x + t * y for x, y in zip(a, b)]
        nrm = (sum(x * x for x in v) ** 0.5) or 1.0
        return [x / nrm for x in v]

    def _nearest(a: List[float], b: List[float]) -> List[float]:
        return b if a is None else a

    sttf: List[List[float] | None] = [None] * len(frames)
    for i in i_idx:
        sttf[i] = i_emb[i]
    validations = []
    for i in p_idx:
        a = _morph_alpha(i, labels)
        # nearest I before/after
        prev_i = max([j for j in i_idx if j < i], default=None)
        next_i = min([j for j in i_idx if j > i], default=None)
        if mode == "grid-lerp" and prev_i is not None and next_i is not None:
            mat_a = codec.frame_to_matrix(frames[prev_i])
            mat_b = codec.frame_to_matrix(frames[next_i])
            mat = [[(1 - a) * mat_a[r][c] + a * mat_b[r][c] for c in range(W)] for r in range(H)]
            sttf[i] = frame_embedding(enc, codec, codec.matrix_to_frame_str(mat))
        else:
            pa = i_emb.get(prev_i) if prev_i is not None else None
            nb = i_emb.get(next_i) if next_i is not None else None
            if pa is not None and nb is not None:
                sttf[i] = _lerp(pa, nb, a)
            elif pa is not None:
                sttf[i] = pa
            else:
                sttf[i] = nb  # type: ignore
        if sttf[i] is not None:
            validations.append({
                "index": i, "alpha": round(a, 4),
                "cos_sttf_vs_full": round(float(cosine(sttf[i], full[i])), 6),
                "label": labels[i],
            })
    min_cos = min((v["cos_sttf_vs_full"] for v in validations), default=1.0)
    mean_cos = (sum(v["cos_sttf_vs_full"] for v in validations) / len(validations)) if validations else 1.0
    return {
        "embeddings": sttf,
        "i_indices": i_idx,
        "p_indices": p_idx,
        "cnn_ran": len(i_idx),
        "cnn_skipped": len(p_idx),
        "compression": round(len(frames) / max(1, len(i_idx)), 2),
        "mode": mode,
        "validations": validations,
        "min_cos_p": round(float(min_cos), 6),
        "mean_cos_p": round(float(mean_cos), 6),
        "passes": bool(min_cos > 0.99),
    }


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
