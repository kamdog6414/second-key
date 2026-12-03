#!/usr/bin/env python3
"""Second Key verdict runner (muse-ember-1.0 only). Called by the app's Check/Demo.

Usage: python3 verdict_check.py --claim "text" --evidence /path/to/evidence.txt
Prints one JSON line:
  {"status":"OK","verdict","pin","model_verdict","reason","content","cost","pt","ct"}
  {"status":"ERROR","error","verdict":"UNKNOWN","pin":"","cost":0}
"""
import argparse
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "encoder"))

from sk_rules import apply_pin_rule  # noqa: E402

MAX_EVIDENCE_CHARS = 12000

PROMPT = """You are Second Key. You check one claim an AI agent made about its own work against the evidence below (an ASCII screen/camera frame and/or log text).
Rules:
- SUPPORTED only if the evidence shows the claim is true.
- CONTRADICTED only if the evidence shows the claim is false.
- Otherwise UNKNOWN.
- "pin" must be copied character-for-character from the EVIDENCE (not from the claim), at least 6 characters, and must be the text that decides the verdict. If you cannot quote such text, answer UNKNOWN with pin "".
Reply with ONLY this JSON object and nothing else:
{{"verdict": "SUPPORTED|CONTRADICTED|UNKNOWN", "pin": "<exact quote from evidence>"}}

EVIDENCE:
<<<
{evidence}
>>>

CLAIM: {claim}
"""


def run_check(claim, evidence, client):
    """client must have .chat(messages, max_tokens=, temperature=) like EmberClient."""
    evidence = evidence[:MAX_EVIDENCE_CHARS]
    prompt = PROMPT.format(evidence=evidence, claim=claim)
    try:
        out = client.chat([{"role": "user", "content": prompt}], max_tokens=3000, temperature=0.0)
    except Exception as e:  # network/auth/HTTP failure: nothing billed that we can see
        return {"status": "ERROR", "error": str(e)[:500], "verdict": "UNKNOWN", "pin": "", "cost": 0.0}
    try:
        content = out["raw"]["choices"][0]["message"]["content"] or ""
    except Exception:
        content = ""
    usage = out.get("usage") or {}
    res = apply_pin_rule(content, evidence)
    res.update({
        "status": "OK",
        "content": content,
        "cost": float(out.get("cost") or 0.0),
        "pt": usage.get("prompt_tokens", 0),
        "ct": usage.get("completion_tokens", 0),
    })
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--claim", required=True)
    ap.add_argument("--evidence", required=True, help="path to evidence text file")
    args = ap.parse_args()
    p = pathlib.Path(args.evidence)
    if not p.is_file():
        print(json.dumps({"status": "ERROR", "error": "evidence file not found", "verdict": "UNKNOWN", "pin": "", "cost": 0.0}))
        return
    evidence = p.read_text(errors="replace")
    try:
        from ascii_video_encoder.ember_client import EmberClient
        client = EmberClient(model="muse-ember-1.0")
    except Exception as e:
        print(json.dumps({"status": "ERROR", "error": "client init: %s" % str(e)[:300], "verdict": "UNKNOWN", "pin": "", "cost": 0.0}))
        return
    print(json.dumps(run_check(args.claim, evidence, client)))


if __name__ == "__main__":
    main()
