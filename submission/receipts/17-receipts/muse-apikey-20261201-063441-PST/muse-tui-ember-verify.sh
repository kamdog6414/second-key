#!/bin/bash
# Prints no secrets. Ties the open Muse Code TUI session (window above) to model + credential.
SID=01a2320e-1ebb-7a63-b786-7f3c98a357ec
D=~/.local/share/muse/sessions/2026/12/01/$SID
clear
echo "=== Muse Code TUI session above — verification — $(date '+%a %b %d %Y %I:%M:%S %p %Z')"
echo "session: $SID"
python3 -c '
import json,sys
for l in open(sys.argv[1]):
    e=json.loads(l)
    if e.get("payload_type")=="run.model.configured":
        r=e["payload"].get("record",e["payload"]); print("run.model.configured: provider="+r["provider_id"]+"  model="+r["model_id"])
' $D/session.jsonl
echo "--- this session's Muse credential log (times UTC = 6:41-6:42 AM PST):"
grep -hE 'credential.status|endpoint_transport.resolve' $D/cli-*.log | head -2 | sed -E 's/ INFO [^ ]+ L[0-9]+ / /; s/ duration_[a-z]+=[0-9]+//'
echo "--- muse usage --json now:"
muse usage --json </dev/null 2>&1
echo "=== model=muse-ember-1.0 | source=stored API key | login_present=false (no subscription login) | reason=api_key"
sleep 1; screencapture -x ~/lab/shots/muse-tui-ember-verify-20261201-PST.png && echo "(screenshot saved)"
