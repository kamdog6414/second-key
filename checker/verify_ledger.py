#!/usr/bin/env python3
"""Verify the SHA-256 chain of ~/lab/ledger/secondkey_ledger.jsonl and sum spend. Offline."""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from sk_rules import entry_hash  # noqa: E402

path = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parents[1] / "ledger" / "secondkey_ledger.jsonl")
prev, ok, n, spend = "0" * 64, True, 0, 0.0
for i, line in enumerate(path.read_text().splitlines(), 1):
    if not line.strip():
        continue
    e = json.loads(line); n += 1
    if e["prev"] != prev:
        print("BREAK line %d: prev mismatch" % i); ok = False
    if entry_hash(e) != e["hash"]:
        print("BREAK line %d: hash mismatch" % i); ok = False
    prev = e["hash"]; spend += float(e["cost"])
    print("%2d %-7s %-12s $%s %s | %s" % (i, e["kind"], e["verdict"], e["cost"], e["hash"][:12], e["claim"][:70]))
print("lines=%d chain=%s tip=%s ember_spend_in_ledger=$%.6f" % (n, "VERIFIED" if ok else "BROKEN", prev, spend))
sys.exit(0 if ok else 1)
