# PREVENTION — applied 2026-12-01 ~12:10 PST (founder order, entry 059)

Root cause: muse exec without --model resolved to muse-spark-1.3-contributor
over the API-key credential (console user context, SOAP).

Fix: the console user's Muse settings now carry an explicit default:
  /Users/yourfirstmemory/.config/muse/settings.json
  added key: "model": "muse-ember-1.0"
Backup of the pre-fix file: settings.json.bak-routingfix-20261201 (same dir).
This is the user-level default: it covers every launcher in this context
(desk relays, Grok Bot, hand runs, interactive TUI), flag or no flag.
Desk relays continue to pass --model muse-ember-1.0 explicitly (second layer).
The tool's ember_client.py already defaults --model muse-ember-1.0.

Control test (the proof): after the fix, a no-flag run
  muse exec --json "Reply with exactly the single word: pong"
created session 01a23339-8017-7302-bf4b-952cda937272 whose wire carries
muse-ember-1.0 only (2 hits, zero Spark). Session file copied into this
bundle as sessions/CONTROL-no-flag-after-fix-01a23339.jsonl.
Before the fix, the identical no-flag shape resolved to Spark (session
e9bc2bec, relay 032). After: Ember. The default is now Ember at the
settings layer.

Scope: console user context (the entry's lane). The root context is
subscription-billed, never used the API key, and is untouched.
Desk-side connector (call.py) defaults its model to muse-spark when no
model is passed; desk rule from 2026-12-01: always pass the model
explicitly on every billed call.

Addendum (desk, same hour): the desk connector's own default_model
(budget.json, with the budget.py fallback) was flipped from muse-spark-1.3
to muse-ember-1.0 by the desk and verified by read-back. The desk lane now
also defaults to Ember at the config layer; the explicit-model rule stands
as the second layer there too.
