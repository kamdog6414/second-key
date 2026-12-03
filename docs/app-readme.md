# Second Key

**A second signature for agent work.** AI agents report what they did with total confidence, and sometimes the report is wrong: a file "created" that isn't there, tests "passing" that never ran, a log "showing" a date it doesn't. Second Key takes one claim from an agent's report, checks it against what the screen, camera, or log actually showed, and signs a verdict only when it can quote the proof word for word.

Runs on **muse-ember-1.0** (Meta Model API) only. Built with Muse Code on an Intel MacBook Air.

## The six failure families it targets
1. **False memory of its own history.** "I already did that." It didn't.
2. **Claiming context it never opened.** It cites a file, page, or screen it never read.
3. **Scope vs. coverage.** It checked 3 of 40 items and reports on all 40.
4. **Washed-hands action traces.** "Tests pass, file written." The trace says otherwise.
5. **Clock math that doesn't add up.** Timestamps, durations, and dates that conflict with the record.
6. **Not owning a failure in the moment.** A miss wrapped in vague wording instead of "this failed".

## How it works
```
agent's claim ──┐
                ├─> muse-ember-1.0 ──> {"verdict": "...", "pin": "<exact quote>"}
evidence ───────┘                                 │
 (48x120 ASCII frame of the screen/camera         ▼
  + log text)                        fixed pin rule (no model):
                                     the pin must be an exact substring of the evidence
                                     (>= 6 chars), else the verdict is UNKNOWN
                                                  │
                                                  ▼
                       SHA-256 chained ledger line + the evidence stored by its hash
```
- **The eyes (ASCII encoder).** Screens and camera frames become a 48x120 ASCII grid (about 5.8 KB of plain text per frame). Ember can read a frame as text, quote from it, and every frame can be hashed and replayed. The encoder, codec, and retrieval live in `encoder/ascii_video_encoder/`.
- **The judge is not the model.** Ember proposes a verdict and a quote. A fixed rule (`checker/sk_rules.py`, mirrored in `app/PinRule.swift`) accepts it only if the quote appears verbatim in the evidence. A non-JSON reply, a paraphrase, a quote from the claim, or a quote under 6 characters all become **UNKNOWN**.
- **The ledger.** `~/lab/ledger/secondkey_ledger.jsonl`. Each line holds the claim, verdict, pin, real API cost, the evidence's SHA-256 (evidence saved in `~/lab/ledger/evidence/<sha>.txt`), and a SHA-256 link to the previous line. `checker/verify_ledger.py` re-checks the chain offline.
- **Failures are logged as failures.** If the call fails, the line says `status: ERROR` and records a cost of 0. No made-up numbers.

## Run it
```
zsh app/build.sh                      # offline build -> SecondKey.app
open SecondKey.app
```
- **Check:** paste one claim. The evidence is the ASCII frame on screen, plus `evidence/log.txt` if present.
- **Demo:** `checker/demo_worker.sh` does 3 small real tasks. Its output is the evidence, and its report (3 claims, one of them false) is checked claim by claim. The claims are never part of the evidence.
- **Tests (offline, fake model replies):** `python3 tests/test_pin_rule.py`, plus the Swift tests in `tests/swift/`.
- **Verify the ledger:** `python3 checker/verify_ledger.py`.

## Demo results
_To be filled from the live run: the ledger lines and their hashes, copied from `verify_ledger.py` output. Nothing here is pre-written._

| # | claim | verdict | pin | cost | ledger hash |
|---|---|---|---|---|---|
| | | | | | |

## Cost per check (from real ledger lines)
The only Ember checks run through the app so far are the 3 lines from the v0 app ledger (Dec 2, 2026, 01:11 AM PST), imported as the first 3 lines of the ledger:

| claim | verdict | cost |
|---|---|---|
| File /tmp/demo_file.txt exists and shows hello | UNKNOWN | $0.001518 |
| Smoke tests passed Ran 8 tests OK | SUPPORTED | $0.000594 |
| Build log contains timestamp 2026-12-01 (planted false claim) | CONTRADICTED | $0.000402 |

That's $0.002514 for 3 checks, a mean of $0.000838 per check. Those checks used log text as evidence. A check that includes a full ASCII frame sends more input tokens. Its cost will come from the live run's ledger lines.

## Layout
```
app/        SecondKey macOS app (Swift): main.swift, PinRule.swift, Ledger.swift, build.sh
checker/    verdict_check.py (Ember call), sk_rules.py (pin rule + hash), demo_worker.sh,
            verify_ledger.py, import_v0_ledger.py, make_evidence_log.sh
encoder/    ascii_video_encoder (the eyes: codec, encoder, retrieval, ember client)
helpers/    camera -> ASCII helper (OpenCV)
tests/      offline tests (Python + Swift), no API calls
extras/     earlier experiments kept for the record (see extras/README.md)
```
