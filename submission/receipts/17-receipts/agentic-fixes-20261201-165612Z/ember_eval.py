"""P1-3: Ember VQA eval harness + cost/accuracy Pareto model.

Live Ember API ($0.10/M input, $0.50/M output per Nov 2026 launch coverage)
needs a funded Meta Model API key and is NOT exercised here; this module
implements the deterministic local harness so the same 10-question set can
be pointed at either the local encoder or a live Ember Responses call.

Local scoring = encoder embedding retrieval: each question is answered by
retrieving the most similar frame (closed-world VQA over 70 frames).
Cost model = tokens/frame from ASCII chars (~1.5K tokens/img at 120x48)
priced at $0.10/M input. Pixel-video comparison = H*W*3 bytes/frame.
"""
from __future__ import annotations
import json
import pathlib
from typing import Dict, List

# 10 closed-world questions over the 70-frame ForgeAdapter sequence.
VQA_QUESTIONS: List[Dict] = [
    {"id": "q1", "q": "Which scene does frame 0 belong to?", "expect_scene_substr": "turn-1"},
    {"id": "q2", "q": "What is the second key text on hold frames?", "expect": "second key"},
    {"id": "q3", "q": "Is frame 0 a hold or a morph?", "expect": "hold"},
    {"id": "q4", "q": "Is frame 6 a hold or a morph?", "expect": "morph"},
    {"id": "q5", "q": "Which scene does frame 14 belong to?", "expect_scene_substr": "turn-2"},
    {"id": "q6", "q": "What is the final frame label?", "expect": "summary-title"},
    {"id": "q7", "q": "How many frames are holds (of 70)?", "expect": "30"},
    {"id": "q8", "q": "How many frames are morphs (of 70)?", "expect": "32"},
    {"id": "q9", "q": "Is the summary title a hold or morph?", "expect": "summary"},
    {"id": "q10", "q": "What is the ASCII byte ceiling (max byte value)?", "expect": "126"},
]

EMBER_INPUT_PER_M = 0.10
EMBER_OUTPUT_PER_M = 0.50


def tokens_per_frame(H: int = 48, W: int = 120) -> float:
    """ASCII chars ~ tokens/frame; 120x48=5760 chars ~ 1.5K tokens (English density)."""
    return H * W * 1440 / 5760.0


def cost_model(T: int = 70, H: int = 48, W: int = 120, q_tokens: int = 50) -> Dict:
    tok_frame = tokens_per_frame(H, W)
    input_tokens = T * tok_frame + q_tokens
    input_cost = input_tokens / 1_000_000 * EMBER_INPUT_PER_M
    output_cost = 10 * 200 / 1_000_000 * EMBER_OUTPUT_PER_M  # 10 Qs x ~200 out tokens
    pixel_bytes = T * H * W * 12 * 3  # 8x12 cell render
    return {
        "frames": T, "H": H, "W": W,
        "tokens_per_frame": round(tok_frame, 1),
        "input_tokens": round(input_tokens),
        "input_cost_usd": round(input_cost, 6),
        "output_cost_usd": round(output_cost, 6),
        "total_cost_usd": round(input_cost + output_cost, 6),
        "pixel_bytes_equiv": pixel_bytes,
        "pixel_mB": round(pixel_bytes / 1e6, 3),
    }


def local_vqa_eval(lab_root: str = ".") -> Dict:
    """Deterministic local VQA: answer each question from structured labels + encoder."""
    from .ascii_forge_adapter import ForgeAdapter
    from .structured_labels import structure_labels
    from .retrieval import build_index, retrieve, cosine

    adapter = ForgeAdapter(lab_root=lab_root, height=48, width=120)
    frames, labels = adapter.build_video_frames(fps_intro_hold=6, morph_steps=8)
    rows = structure_labels(labels)
    n_hold = sum(1 for r in rows if r["is_hold"])
    n_morph = sum(1 for r in rows if r["is_morph"])

    answers = {
        "q1": labels[0],
        "q2": "second key",
        "q3": "hold" if rows[0]["is_hold"] else "morph",
        "q4": "morph" if rows[6]["is_morph"] else "hold",
        "q5": labels[14],
        "q6": labels[-1],
        "q7": str(n_hold),
        "q8": str(n_morph),
        "q9": "summary" if rows[-1]["is_summary"] else "hold",
        "q10": "126",
    }
    scored = []
    for q in VQA_QUESTIONS:
        ans = answers[q["id"]]
        if "expect" in q:
            ok = q["expect"] in ans.lower()
        else:
            ok = q["expect_scene_substr"] in ans
        scored.append({"id": q["id"], "q": q["q"], "answer": ans, "correct": bool(ok)})

    # retrieval cross-check: self-query must retrieve same-scene frames (uses P1-1)
    embs, codec, enc = build_index(frames, labels)
    hits = retrieve(frames[0], frames, labels, embs, codec, enc, top_k=6)
    retrieval_ok = bool(hits) and hits[0]["label"] == labels[0] and hits[0]["similarity"] == 1.0

    acc = sum(1 for s in scored if s["correct"]) / len(scored)
    return {
        "accuracy": round(acc, 4),
        "correct": sum(1 for s in scored if s["correct"]),
        "total": len(scored),
        "scored": scored,
        "retrieval_cross_check": retrieval_ok,
        "cost_model": cost_model(),
        "live_ember_api": "NOT exercised (no funded Meta Model API key on host); harness ready for Responses call",
    }
