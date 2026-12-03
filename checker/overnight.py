"""Overnight demo claims: load, verify sha256, compose evidence. Mirrors app/Overnight.swift. Offline."""
import hashlib
import json
import os

CLAIMS_REL = "demo/overnight_claims.jsonl"
REQUIRED = ("id", "claim", "expected_verdict", "proof_pin", "proof_line", "frame_path", "frame_sha256", "receipt_path", "receipt_sha256", "package")


def sha256_file(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load(base):
    """Return (claims, errors). errors lists every missing file or sha256 mismatch."""
    claims, errors = [], []
    p = os.path.join(base, CLAIMS_REL)
    if not os.path.isfile(p):
        return [], ["claims file missing: " + CLAIMS_REL]
    for i, line in enumerate(open(p, encoding="utf-8").read().split("\n"), 1):
        if not line:
            continue
        try:
            c = json.loads(line)
        except ValueError:
            errors.append("line %d: not JSON" % i); continue
        if any(not c.get(k) for k in REQUIRED):
            errors.append("line %d: missing field" % i); continue
        for what, rel, want in (("frame", c["frame_path"], c["frame_sha256"]), ("receipt", c["receipt_path"], c["receipt_sha256"])):
            fp = os.path.join(base, rel)
            if not os.path.isfile(fp):
                errors.append("%s: %s file missing" % (c["id"], what))
            elif sha256_file(fp) != want:
                errors.append("%s: %s sha256 mismatch" % (c["id"], what))
        claims.append(c)
    return claims, errors


def evidence(c, base):
    f = open(os.path.join(base, c["frame_path"]), encoding="utf-8").read()
    r = open(os.path.join(base, c["receipt_path"]), encoding="utf-8").read()
    if not f.endswith("\n"):
        f += "\n"
    return ("=== FRAME (48x120 ASCII of the SOAP camera view of the SAT screen, overnight package %s, sha256 %s) ===\n" % (c["package"], c["frame_sha256"][:16])
            + f
            + "=== RECEIPT EXCERPT (verbatim lines from the overnight agent evidence, leading whitespace trimmed) ===\n" + r)
