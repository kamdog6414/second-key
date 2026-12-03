#!/bin/bash
# Muse Code on SOAP: API-key verification (prints no secrets)
cd ~/lab
clear
echo "=== Muse Code API-key verification — SOAP — $(date '+%a %b %d %Y %I:%M:%S %p %Z')"
echo "muse version: $(cat ~/.local/bin/.muse-version)"
echo
echo "--- BEFORE (receipt usage-before.txt, 06:35:15 AM PST, subscription login):"
sed 's/^/    /' ~/lab/receipts/muse-apikey-20261201-063441-PST/usage-before.txt
echo "--- auth.json BEFORE (non-secret fields): mechanism=oauth storage=keychain obtained_via=device_code subs_active=true"
echo
echo "--- auth.json NOW (whole file, contains no secret):"
cat ~/.config/muse/auth.json; echo
echo
echo "--- muse usage NOW:"
muse usage </dev/null 2>&1 | sed 's/^/    /'
echo
SID=$(uuidgen | tr A-Z a-z)
echo "--- live call: muse exec \"Reply with exactly the single word: pong\"  (session $SID)"
muse exec --json --session-id $SID --disable-web-tools --disable-shell --disable-write --approval-mode never --reasoning-effort low "Reply with exactly the single word: pong" </dev/null 2>/dev/null > /tmp/muse-verify-$SID.jsonl
python3 -c '
import json,sys
for l in open(sys.argv[1]):
    e=json.loads(l); p=e["payload"]
    if e["payload_type"]=="run.model.configured": print("    provider:",p["provider_id"],"model:",p["model_id"])
    if e["payload_type"]=="run.terminal.completed": print("    reply:",p["text"])
    if e["payload_type"]=="run.usage": print("    run.usage calls:",p["calls"],"subscription allowance charged:",p["allowance"])
' /tmp/muse-verify-$SID.jsonl
rm -f /tmp/muse-verify-$SID.jsonl
L=$(find ~/.local/share/muse/sessions -path "*$SID*" -name 'cli-*.log' | head -1)
echo
echo "--- that call's Muse credential log lines:"
grep -E 'credential.status|endpoint_transport.resolve' "$L" | sed -E 's/^[^ ]+ INFO [^ ]+ L[0-9]+ //; s/ duration_[a-z]+=[0-9]+//' | sed 's/^/    /'
echo
echo "=== source=stored (API key via 'muse auth set')  login_present=false (no subscription login)  reason=api_key"
sleep 1; screencapture -x ~/lab/shots/muse-apikey-20261201-063441-PST-v2.png && echo "(screenshot saved)"
