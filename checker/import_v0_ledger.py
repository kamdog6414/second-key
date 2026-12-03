#!/usr/bin/env python3
"""One-time: start ~/lab/ledger/secondkey_ledger.jsonl by importing the v0 app ledger
(/tmp/meridian_ledger.jsonl, CRC32 chain, written by the v0 app at 01:11 AM PST Dec 2 2026).
The v0 file is first copied verbatim to ~/lab/ledger/imported/. Refuses to run if the new ledger exists."""
import datetime, hashlib, json, pathlib, shutil, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from sk_rules import entry_hash, sha256_hex  # noqa: E402

LEDGER_DIR = pathlib.Path("/Users/yourfirstmemory/lab/ledger")
NEW = LEDGER_DIR / "secondkey_ledger.jsonl"
SRC = pathlib.Path("/tmp/meridian_ledger.jsonl")
if NEW.exists():
    sys.exit("ledger already exists; not importing again: %s" % NEW)
(LEDGER_DIR / "imported").mkdir(parents=True, exist_ok=True)
(LEDGER_DIR / "evidence").mkdir(parents=True, exist_ok=True)
copy = LEDGER_DIR / "imported" / "meridian_ledger_v0_20261202-0111PST.jsonl"
shutil.copy2(SRC, copy)
raw = copy.read_text().splitlines()
print("v0 copy: %s sha256=%s lines=%d" % (copy, hashlib.sha256(copy.read_bytes()).hexdigest(), len([l for l in raw if l.strip()])))
prev, out = "0" * 64, []
for n, line in enumerate([l for l in raw if l.strip()], 1):
    o = json.loads(line)
    ev_sha = sha256_hex(line)
    (LEDGER_DIR / "evidence" / (ev_sha + ".txt")).write_text(line)
    ts = datetime.datetime.fromtimestamp(o["ts"], datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    e = {"v": "sk1", "prev": prev, "ts": ts, "kind": "import-v0", "claim": o["claim"], "verdict": o["verdict"], "pin": o.get("pin", ""),
         "cost": "%.9f" % float(o["cost"]), "evidence_sha256": ev_sha, "status": "OK",
         "reason": "imported from v0 app ledger line %d (v0 crc %s, prev %s); evidence = original v0 line, not the frame" % (n, o.get("hash"), o.get("prev"))}
    e["hash"] = entry_hash(e)
    prev = e["hash"]
    out.append(json.dumps(e, sort_keys=True, separators=(",", ":")))
NEW.write_text("\n".join(out) + "\n")
print("new ledger: %s lines=%d tip=%s" % (NEW, len(out), prev))
