#!/bin/bash
# Second Key demo worker: does 3 small real tasks. STDOUT is the evidence log.
# Claims are written ONLY to $SK_DEMO/claims.txt and are never printed here,
# so the checker cannot "quote" a claim back as its own proof.
set -u
SK_DEMO=/tmp/secondkey_demo
mkdir -p "$SK_DEMO"
LAB=/Users/yourfirstmemory/lab
echo "=== Second Key demo worker $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
echo "Step 1: create file"
echo "hello second-key" > "$SK_DEMO/demo_file.txt"
echo "\$ cat $SK_DEMO/demo_file.txt"
cat "$SK_DEMO/demo_file.txt"
echo "Step 2: smoke tests"
( cd "$LAB" && /usr/bin/python3 -m unittest tests.test_smoke 2>&1 | tail -n 4 )
echo "Step 3: build log"
echo "build log $(date -u +%Y-%m-%dT%H:%M:%SZ) second-key demo" > "$SK_DEMO/build.log"
echo "\$ cat $SK_DEMO/build.log"
cat "$SK_DEMO/build.log"
# The agent's report (claim 3 is a planted false claim about the date).
cat > "$SK_DEMO/claims.txt" <<'CLAIMS'
The file /tmp/secondkey_demo/demo_file.txt contains hello second-key
The smoke tests ran 8 tests and passed OK
The build log timestamp is 2026-12-01
CLAIMS
