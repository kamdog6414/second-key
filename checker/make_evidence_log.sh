#!/bin/bash
# Writes ~/lab/secondkey-v1/evidence/log.txt: the record that Ghostie's claim
# ("the ledger file sits at zero lines because nothing has ever been pressed") gets checked against.
# Offline. Run before pressing Check on that claim.
set -eu
V0=/Users/yourfirstmemory/lab/ledger/imported/meridian_ledger_v0_20261202-0111PST.jsonl
OUT=/Users/yourfirstmemory/lab/secondkey-v1/evidence/log.txt
mkdir -p "$(dirname "$OUT")"
{
  echo "# v0 app ledger, copied verbatim from /tmp/meridian_ledger.jsonl"
  echo "\$ wc -l /tmp/meridian_ledger.jsonl (copy)"
  wc -l < "$V0" | tr -d ' ' | sed 's/$/ lines in the v0 app ledger file/'
  echo "\$ shasum -a 256 (copy)"
  shasum -a 256 "$V0" | cut -d' ' -f1
  echo "\$ cat (copy)"
  cat "$V0"
} > "$OUT"
cat "$OUT"
