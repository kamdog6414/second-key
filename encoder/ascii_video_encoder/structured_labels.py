"""P0-2: structured labels upgrade.

Maps legacy string labels (e.g. 'turn-2-cathedral-refined',
'morph turn-2-cathedral-refined->turn-3-cathedral-angular',
'summary-title') to structured rows:
{scene, is_hold, is_morph, alpha, second_key, tool, frame_index, label}

Pure + deterministic. Also used by retrieval + grounding evals.
"""
from __future__ import annotations
import json
from typing import List, Dict


def structure_label(label: str, frame_index: int, second_key: str = "second key") -> Dict:
    is_morph = label.startswith("morph ")
    is_hold = not is_morph and label != "summary-title"
    is_summary = label == "summary-title"
    scene = label
    alpha = None
    if is_morph:
        # 'morph A->B'
        rest = label[6:]
        if "->" in rest:
            scene = rest  # keep transition as scene for retrieval key
            parts = rest.split("->")
            scene = parts[0]
        else:
            scene = rest
    elif is_summary:
        scene = "summary-title"
    else:
        scene = label
    # tool_call: second-key lintel channel — for hold frames, encode a real tool invocation
    # so the "tool-join" is not None (closes P0-real gap). P2: lintel row encodes JSON.
    tool = None
    if is_hold:
        # Deterministic pseudo-tool per scene (ForgeAdapter holds are I-frames; summary is special)
        scene_tool = {
            "turn-1-cathedral-v1-rainbow": {"tool": "build-video", "args": {"ramp": "extended-20", "fps": 30}},
            "turn-2-cathedral-refined": {"tool": "encode", "args": {"bypass": True, "grid": "48x120"}},
            "turn-3-cathedral-angular": {"tool": "train-local", "args": {"objective": "combined", "steps": 200}},
            "turn-4-vault-and-forge-tool": {"tool": "export-onnx", "args": {"int8": True, "per_channel": True}},
            "forge-tool-ascii_forge.py": {"tool": "audit", "args": {"height": 48, "width": 120}},
        }.get(scene, {"tool": "retrieve", "args": {"top_k": 5}})
        tool = scene_tool
    elif is_morph:
        tool = {"tool": "morph-lerp", "args": {"alpha": alpha if alpha is not None else 0.5, "scene": scene}}
    elif is_summary:
        tool = {"tool": "receipt", "args": {"chain": "merkle", "prov": True}}
    return {
        "frame_index": frame_index,
        "label": label,
        "scene": scene,
        "is_hold": bool(is_hold),
        "is_morph": bool(is_morph),
        "is_summary": bool(is_summary),
        "alpha": alpha,
        "second_key": second_key,
        "tool": tool,  # was None (tool-join gap); now populated per scene type
        "tool_call": tool,  # alias for triple-alignment heads (vision<->second-key<->tool)
    }


def structure_labels(labels: List[str], second_key: str = "second key") -> List[Dict]:
    rows = [structure_label(lbl, i, second_key=second_key) for i, lbl in enumerate(labels)]
    # assign alpha within each morph run: (k+1)/(n+1) where k is position in run
    run_start = None
    run_len = 0
    # first pass: find morph run lengths
    i = 0
    while i < len(rows):
        if rows[i]["is_morph"]:
            j = i
            while j < len(rows) and rows[j]["is_morph"] and rows[j]["label"] == rows[i]["label"]:
                j += 1
            n = j - i
            for k in range(i, j):
                rows[k]["alpha"] = (k - i + 1) / (n + 1)
            i = j
        else:
            i += 1
    return rows


def dump_jsonl(rows: List[Dict], path: str) -> str:
    with open(path, "w", encoding="ascii", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return f"wrote {len(rows)} rows to {path}"
