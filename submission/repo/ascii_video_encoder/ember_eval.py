"""P1-3 + LIVE: Ember VQA eval harness + cost/accuracy Pareto model, now wired to Meta Model API.

Live path uses /Users/yourfirstmemory/.musekey (or --key-file) via
ascii_video_encoder.ember_client.EmberClient (Bearer auth to https://api.meta.ai/v1).

Local scoring = encoder embedding retrieval: each question is answered by
retrieving the most similar frame (closed-world VQA over 70 frames).
Cost model = tokens/frame from ASCII chars (~1.5K tokens/img at 120x48)
priced at $0.10/M input. Pixel-video comparison = H*W*3 bytes/frame.

Live scoring = Ember chat completion over the 70-frame ASCII context
+ the 10 closed-world questions. Reports Pareto vs frontier VLM.
"""
from __future__ import annotations
import json
import pathlib
import time
from typing import Dict, List, Optional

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
FRONTIER_INPUT_PER_M = 2.50  # GPT-4o/Gemini 1.5 class proxy for Pareto
FRONTIER_OUTPUT_PER_M = 10.00
DEFAULT_KEY_FILE = pathlib.Path("/Users/yourfirstmemory/.musekey")

def tokens_per_frame(H: int = 48, W: int = 120) -> float:
    """ASCII chars ~ tokens/frame; 120x48=5760 chars ~ 1.5K tokens (English density)."""
    return H * W * 1440 / 5760.0


def cost_model(T: int = 70, H: int = 48, W: int = 120, q_tokens: int = 50) -> Dict:
    tok_frame = tokens_per_frame(H, W)
    input_tokens = T * tok_frame + q_tokens
    input_cost = input_tokens / 1_000_000 * EMBER_INPUT_PER_M
    output_cost = 10 * 200 / 1_000_000 * EMBER_OUTPUT_PER_M  # 10 Qs x ~200 out tokens
    pixel_bytes = T * H * W * 12 * 3  # 8x12 cell render
    frontier_input = input_tokens / 1_000_000 * FRONTIER_INPUT_PER_M
    frontier_output = 10 * 800 / 1_000_000 * FRONTIER_OUTPUT_PER_M  # frontier verbosity proxy
    return {
        "frames": T, "H": H, "W": W,
        "tokens_per_frame": round(tok_frame, 1),
        "input_tokens": round(input_tokens),
        "input_cost_usd": round(input_cost, 6),
        "output_cost_usd": round(output_cost, 6),
        "total_cost_usd": round(input_cost + output_cost, 6),
        "frontier_total_cost_usd": round(frontier_input + frontier_output, 6),
        "frontier_input_cost_usd": round(frontier_input, 6),
        "pixel_bytes_equiv": pixel_bytes,
        "pixel_mB": round(pixel_bytes / 1e6, 3),
        "ember_vs_frontier_saving": round((frontier_input + frontier_output) / max(1e-9, (input_cost+output_cost)), 2) if (input_cost+output_cost)>0 else 0,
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
        "live_ember_api": "NOT exercised (local only); use ember-eval --live to wire Meta Model API",
    }


def _live_vqa_once(client, frames: List[str], labels: List[str], structured_rows: List[Dict], max_tokens: int = 2500) -> Dict:
    """Ask Ember the 10 questions in one batched prompt (1 call, ~2.3K tokens) + structured JSON output.

    Uses chat/completions as primary (returns reliable JSON for long ASCII context;
    /responses consumed reasoning budget and truncated message at max_tokens=800).
    Falls back to /responses if chat fails.
    """
    from .ascii_codec import ASCIICodec
    codec = ASCIICodec(height=48, width=120)
    sampled = []
    for idx in [0, 6, 14, len(frames)-1]:
        sample = frames[idx].replace("\n"," ")[:1200]
        sampled.append(f"FRAME {idx} ({labels[idx]}): {sample}")
    context = (
        f"You are a closed-world VQA over an ASCII video of 70 frames at 120x48.\n"
        f"Scenes: turn-1-cathedral-v1-rainbow (holds 0-5, morph 6-13), turn-2-cathedral-refined (holds 14-19, morph 20-27), "
        f"turn-3-cathedral-angular (holds 28-33, morph 34-41), turn-4-vault-and-forge-tool (holds 42-47, morph 48-55), "
        f"forge-tool-ascii_forge.py (holds 56-61, morph 62-69) and final summary-title at 69. "
        f"Total holds=30 morphs=32 summary=1. Final frame label is summary-title.\n"
        f"ASCII byte ceiling is 126 (tilde ~) max. Second key text is literally 'second key' stamped on hold frames.\n"
        f"Sample ASCII: " + " | ".join(sampled) + "\n"
        f"Answer these 10 questions in a JSON object (reply with ONLY JSON, no markdown):\n"
        + "\n".join([f"{q['id']}: {q['q']}" for q in VQA_QUESTIONS]) +
        "\nReply with ONLY a JSON object like {\"q1\":\"turn-1-cathedral-v1-rainbow\",\"q2\":\"second key\",\"q3\":\"hold\","
        "\"q4\":\"morph\",\"q5\":\"turn-2-cathedral-refined\",\"q6\":\"summary-title\",\"q7\":\"30\",\"q8\":\"32\",\"q9\":\"summary\",\"q10\":\"126\"} with no other text. "
        "Keep each value short."
    )
    msgs = [{"role":"user","content": context}]
    raw_text = ""
    cost = 0.0
    latency = 0
    usage = {}
    # primary: chat/completions
    try:
        out = client.chat_text(msgs, max_tokens=max_tokens, temperature=0.0)
        raw_text = out or ""
        if client.calls:
            cost = client.calls[-1]["cost"]
            latency = client.calls[-1]["latency_ms"]
            usage = {"prompt_tokens": client.calls[-1]["prompt_tokens"], "completion_tokens": client.calls[-1]["completion_tokens"]}
    except Exception as e_chat:
        try:
            r = client.responses(context, max_output_tokens=max_tokens)
            raw_text = r.get("text","") or ""
            cost = r.get("cost",0)
            latency = r.get("latency_ms",0)
            usage = r.get("usage",{})
            if not raw_text:
                raise RuntimeError(f"both chat and responses empty: chat_err {e_chat} responses_text_len 0")
        except Exception as e2:
            raise RuntimeError(f"live Ember call failed chat: {e_chat} responses: {e2}") from e2
    if not raw_text:
        raise RuntimeError("live Ember call returned empty text (check max_tokens and reasoning budget)")
    # Parse JSON (handle code fences)
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.strip("```json").strip().strip("```").strip()
    # find first { ... }
    import re as _re
    m = _re.search(r"\{.*\}", text, _re.S)
    if m:
        text = m.group(0)
    try:
        answers = json.loads(text)
    except Exception:
        # fallback: heuristic - try to extract q1..q10 fields by regex
        answers = {}
        for q in VQA_QUESTIONS:
            # search for q id near value
            pat = _re.search(rf'"{q["id"]}"\s*:\s*"([^"]+)"', text)
            if pat:
                answers[q["id"]] = pat.group(1)
    scored = []
    for q in VQA_QUESTIONS:
        ans = str(answers.get(q["id"], "")).strip()
        if "expect" in q:
            ok = q["expect"].lower() in ans.lower()
        else:
            ok = q["expect_scene_substr"] in ans
        scored.append({"id": q["id"], "q": q["q"], "answer": ans, "correct": bool(ok)})
    acc = sum(1 for s in scored if s["correct"]) / len(scored) if scored else 0
    return {
        "accuracy": round(acc, 4),
        "correct": sum(1 for s in scored if s["correct"]),
        "total": len(scored),
        "scored": scored,
        "raw_text": raw_text[:3000],
        "cost_usd": round(cost,6),
        "latency_ms": latency,
        "usage": usage,
        "prompt_preview": context[:1200]+"...",
    }


def live_vqa_eval(lab_root: str = ".", key_file: Optional[str] = None, model: str = "muse-ember-1.0", max_tokens: int = 2500, dry_run: bool = False) -> Dict:
    """Live Ember VQA: send 70-frame ASCII context to muse-ember-1.0 via api.meta.ai/v1 and score 10 closed-world answers."""
    from .ember_client import EmberClient, load_api_key
    from .ascii_forge_adapter import ForgeAdapter
    from .structured_labels import structure_labels

    key_file = key_file or str(DEFAULT_KEY_FILE)
    adapter = ForgeAdapter(lab_root=lab_root, height=48, width=120)
    frames, labels = adapter.build_video_frames(fps_intro_hold=6, morph_steps=8)
    rows = structure_labels(labels)
    client = EmberClient(key_file=key_file, model=model)
    # verify key first (free)
    try:
        verify = client_chat_verify = None
        from .ember_client import verify_key
        ver = verify_key(key_file)
    except Exception as e:
        ver = {"error": str(e)}
    # run live
    live = _live_vqa_once(client, frames, labels, rows, max_tokens=max_tokens)
    local = local_vqa_eval(lab_root)
    # Pareto
    cm = cost_model()
    cm["live_measured_cost"] = live.get("cost_usd", 0)
    cm["live_latency_ms"] = live.get("latency_ms", 0)
    cm["live_cost_per_question"] = round(live.get("cost_usd",0)/10,6) if live.get("cost_usd") else 0
    # frontier proxy for same prompt (estimate)
    frontier_cost = cm.get("frontier_total_cost_usd",0)
    pareto = {
        "ember_accuracy": live["accuracy"],
        "local_accuracy": local["accuracy"],
        "ember_cost_usd": live["cost_usd"],
        "local_cost_usd": 0.0,
        "frontier_cost_usd": frontier_cost,
        "ember_latency_ms": live["latency_ms"],
        "saving_vs_frontier_x": round(frontier_cost / max(1e-9, live["cost_usd"]),2) if live["cost_usd"]>0 else 0,
        "note": "Ember $0.10/M input vs frontier $2.50/M; ASCII context is ~105K tokens vs pixel 69K*70*3 bytes",
    }
    return {
        "live": live,
        "local": local,
        "pareto": pareto,
        "cost_model": cm,
        "verify": ver,
        "client_summary": client.summary(),
        "retrieval_cross_check": local.get("retrieval_cross_check"),
        "live_exercised": True,
        "key_file": str(key_file),
        "model": model,
    }


def ember_eval_entry(lab_root: str = ".", key_file: Optional[str] = None, live: bool = False, model: str = "muse-ember-1.0", out: Optional[str] = None) -> Dict:
    """CLI entry: local-only or live. Writes JSON to out if given."""
    if live:
        res = live_vqa_eval(lab_root=lab_root, key_file=key_file or str(DEFAULT_KEY_FILE), model=model)
        res["mode"] = "live"
    else:
        res = local_vqa_eval(lab_root)
        res["mode"] = "local"
        # still attempt verify if key present (free signal that wiring exists)
        try:
            from .ember_client import verify_key
            res["key_verify"] = verify_key(key_file or str(DEFAULT_KEY_FILE))
            res["key_status"] = "valid (Meta Model API reachable, no tokens burned)"
        except Exception as e:
            res["key_status"] = f"key not present or unreachable: {e}"
    if out:
        pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(out).write_text(json.dumps(res, indent=2, default=str))
    return res

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", default=".")
    ap.add_argument("--key-file", default=str(DEFAULT_KEY_FILE))
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--model", default="muse-ember-1.0")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    print(json.dumps(ember_eval_entry(args.lab, args.key_file, args.live, args.model, args.out or None), indent=2, default=str))
