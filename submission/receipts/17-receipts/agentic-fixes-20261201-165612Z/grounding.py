"""P2-3 / P0-B: ASCII GUI grounding synth (ScreenSpot-style) + eval.

Each row: ascii_grid (WxH chars) + referring expression + target_cell (r,c).
UIs (button grid, form, menu) are density fields with a 5x7 bitmap label
stamped via SecondKeyTool; the referring expression names the label.
Eval: extract the label via template matching and check text + cell hit.
Deterministic, stdlib + second_key_tool only.
"""
from __future__ import annotations
import json
import math
from typing import Dict, List

from second_key_tool import SecondKeyConfig, SecondKeyTool, BASE_CHARSET

UI_LABELS = ["SAVE", "CANCEL", "OK", "NEXT", "BACK", "SEND", "SEARCH", "PLAY", "STOP", "HELP"]


def _density_bg(cols: int, rows: int, seed: int) -> List[List[str]]:
    bg = []
    for r in range(rows):
        row = []
        for c in range(cols):
            u = (c + 0.5) / cols
            v = (r + 0.5) / rows
            f = (math.sin(3 * u * 10 + 2 * v * 10 + seed) * 0.5 + 0.5) * 0.3 + (math.cos(5 * u + 3 * v + seed) * 0.5 + 0.5) * 0.2
            idx = int(f * len(BASE_CHARSET) * 0.4)
            row.append(BASE_CHARSET[max(0, min(len(BASE_CHARSET) - 1, idx))])
        bg.append(row)
    return bg


GROUND_SCALE = 2  # scale 1 fails 2-glyph labels (ink row < thresh 4); scale 2 robust


def synth_row(i: int, cols: int = 120, rows: int = 48) -> Dict:
    label = UI_LABELS[i % len(UI_LABELS)]
    template = ["button-grid", "form", "menu"][i % 3]
    bg = _density_bg(cols, rows, seed=i)
    tool = SecondKeyTool(SecondKeyConfig(cols=cols, rows=rows, mode="bitmap", scale=GROUND_SCALE))
    # place label band center deterministically per template
    if template == "button-grid":
        cr, cc = rows // 3, cols // 3 + (i % 4) * 8
    elif template == "form":
        cr, cc = rows // 2, cols // 2 + (i % 3) * 10 - 10
    else:
        cr, cc = rows * 2 // 3, cols // 3 + (i % 5) * 6
    overlay = tool.overlay_bitmap(label, center_r=cr, center_c=cc)
    comp = tool.composite(bg, overlay)
    grid = "\n".join("".join(r) for r in comp)
    expr = {"button-grid": f"click the {label} button",
            "form": f"type into the {label} field",
            "menu": f"select the {label} menu item"}[template]
    return {"id": i, "grid": grid, "expr": expr, "target": [cr, cc], "label": label, "template": template}


def synth_bench(n: int = 200, cols: int = 120, rows: int = 48) -> List[Dict]:
    return [synth_row(i, cols=cols, rows=rows) for i in range(n)]


def eval_row(row: Dict, tol: int = 12) -> Dict:
    """Resolve referring expression by extraction; hit if text matches and cell within tol."""
    lines = row["grid"].split("\n")
    chars = [list(l) for l in lines]
    cols = len(chars[0]) if chars else 0
    rows = len(chars)
    tool = SecondKeyTool(SecondKeyConfig(cols=cols, rows=rows, mode="bitmap", scale=GROUND_SCALE))
    res = tool.extract_bitmap(tool.matrix_from_chars(chars))
    text_ok = res.text.strip().upper() == row["label"]
    # predicted cell = region center (r0,c0,r1,c1)
    r0, c0, r1, c1 = res.region
    pr, pc = (r0 + r1) // 2, (c0 + c1) // 2
    tr, tc = row["target"]
    cell_ok = abs(pr - tr) <= tol and abs(pc - tc) <= tol
    return {"id": row["id"], "expr": row["expr"], "expected": row["label"],
            "extracted": res.text, "conf": res.confidence,
            "text_ok": text_ok, "cell_ok": cell_ok, "hit": bool(text_ok and cell_ok),
            "pred_cell": [pr, pc], "target_cell": [tr, tc]}


def eval_bench(rows: List[Dict]) -> Dict:
    scored = [eval_row(r) for r in rows]
    acc = sum(1 for s in scored if s["hit"]) / max(1, len(scored))
    return {"n": len(scored), "hits": sum(1 for s in scored if s["hit"]),
            "accuracy": round(acc, 4), "scored": scored}
