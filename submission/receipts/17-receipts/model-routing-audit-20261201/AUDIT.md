# MODEL ROUTING AUDIT — 2026-12-01 (desk study, founder entry 058/059)

Method: full read of the console session store (40 sessions, 2026/12/01),
the root-context store (4 sessions), and the ferried live-API response file.
Model attribution from the wire: run.model.configured + run.usage models +
model strings in session.jsonl. Session files for every non-Ember session and
both Ember proof sessions are copied in ./sessions/.

## Console context (the API key) — 40 sessions
- 34 sessions: main model muse-ember-1.0 (1,550 model-string hits).
  same-as-main hits (93) are subagent inheritance markers, not a model.
- 6 sessions: main model muse-spark-1.3-contributor, 2 hits each, every one
  7-9 seconds, zero deliverables:
  1. ffd08868  06:35:40  key-switch window, no --model flag
  2. a16dbcad  06:36:51  key-switch window, no --model flag
  3. 7ffc012b  06:38:01  key-switch window, no --model flag
  4. 01a23321-0c57  11:42:14  inside relay 029 window, causation-chained
     to that run family; test exec during client wiring, no --model flag
  5. 01a23321-35d0  11:42:25  same as 4
  6. e9bc2bec  12:00:02  inside relay 032: the deliberate no-model control
     test that proved the default (disclosed in relay 032's own report)
- Ember proof sessions (relay 032): 7da843e4, 3a099296 — pong runs,
  wire model muse-ember-1.0, allowance null.

## Tool live path
ember_live_final.json (relay 029) carries "model": "muse-ember-1.0" in the
API response bodies (4 mentions). Direct-API attribution confirmed.

## Root context (subscription, pre-entry, NOT the API key)
4 early sessions: one muse-wonder-1.0, two muse-ember-1.0, one unmodelled.
Never touched the 10 USD credit.

## Desk-side (connector call.py, morning record)
3 calls: --help slip hit muse-spark (0.00266 USD, desk-owned, metered);
EMBER-LIVE check and house-lane smoke hit muse-ember-1.0.

## Cause
muse exec without --model resolves to muse-spark-1.3-contributor over the
same API-key credential (proven relay 032, confirmed across the full day).
Every desk relay passes --model muse-ember-1.0 explicitly; the tool's
ember_client.py defaults --model muse-ember-1.0. The six Spark sessions are
setup/verification exhaust. Zero build work ran on a non-Ember model.

## Prevention
Ordered by the founder 2026-12-01 12:07 PST. See PREVENTION.md in this dir
for the applied control and its control-test proof.
