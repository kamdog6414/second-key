"""Second Key pin rule + ledger chain (pure logic, no network).

A verdict counts only if the model returned JSON {"verdict": ..., "pin": ...}
and the pin is an exact substring of the evidence. Anything else is UNKNOWN.
The Swift app (app/PinRule.swift) applies the identical rule.
"""
import hashlib
import json
import re

VERDICTS = ("SUPPORTED", "CONTRADICTED", "UNKNOWN")
MIN_PIN_CHARS = 6  # a pin of "." or "@@" proves nothing in an ASCII frame

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.S)


def parse_model_json(content):
    """Return (verdict, pin) from the model reply, or (None, None) if it is not
    a single JSON object with string fields verdict and pin."""
    if not isinstance(content, str):
        return None, None
    text = _FENCE.sub("", content.strip()).strip()
    try:
        obj = json.loads(text)
    except ValueError:
        return None, None
    if not isinstance(obj, dict):
        return None, None
    v, p = obj.get("verdict"), obj.get("pin")
    if not isinstance(v, str) or not isinstance(p, str):
        return None, None
    return v.strip().upper(), p


def apply_pin_rule(content, evidence):
    """Return dict: verdict (final), pin, model_verdict, reason."""
    v, p = parse_model_json(content)
    if v is None:
        return {"verdict": "UNKNOWN", "pin": "", "model_verdict": None, "reason": "reply is not JSON {verdict, pin}"}
    if v not in VERDICTS:
        return {"verdict": "UNKNOWN", "pin": "", "model_verdict": v, "reason": "verdict not one of SUPPORTED/CONTRADICTED/UNKNOWN"}
    if v == "UNKNOWN":
        return {"verdict": "UNKNOWN", "pin": "", "model_verdict": v, "reason": "model said UNKNOWN"}
    if len(p.strip()) < MIN_PIN_CHARS:
        return {"verdict": "UNKNOWN", "pin": "", "model_verdict": v, "reason": "pin missing or shorter than %d chars" % MIN_PIN_CHARS}
    if p not in evidence:
        return {"verdict": "UNKNOWN", "pin": "", "model_verdict": v, "reason": "pin is not an exact substring of the evidence"}
    return {"verdict": v, "pin": p, "model_verdict": v, "reason": "pin verified verbatim in evidence"}


def sha256_hex(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def entry_hash_input(e):
    """Canonical string hashed for each ledger line (must match Ledger.swift)."""
    return "|".join([
        "sk1", e["prev"], e["ts"], e["kind"], e["claim"], e["verdict"], e["pin"],
        "%.9f" % float(e["cost"]), e["evidence_sha256"], e["status"],
    ])


def entry_hash(e):
    return sha256_hex(entry_hash_input(e))
