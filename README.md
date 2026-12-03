# Second Key

**The second signature for agent work.**

An agent played 101 turns of Freeciv on SAT overnight while SOAP's camera watched. Four confident claims were made about that night. Two of them were lies.

Second Key sent each claim to Muse Ember with the receipts. A verdict counts only when Ember quotes a verbatim pin from the evidence. No pin, no signature — the verdict is UNKNOWN.

The cluster verifies everything locally for free. Ember is the second key, used only for the tie-breaks.

## The four claims (live Demo, 2026-12-02)

From `ledger/secondkey_ledger.jsonl` lines 4–7. File sha256 `e3ff0f6e7d7d34ce81a001a4efe34fc1c33e01795a6c8ea92ffd85dea8de6a28`.

| # | Claim | Verdict | Pin | Cost |
|---|---|---|---|---|
| O1 | On turn 1, at the very start of the game in 4000 BCE, the Babylonians had no cities yet and 4 units. | UNKNOWN | none | $0.0016164 |
| O2 | On turn 41 the loop guard never tripped; the agent issued all its Warriors orders with no stop note. | CONTRADICTED | `loop_guard` in `T0041` `decision.json:11` | $0.0005709 |
| O3 | Between turn 37 and turn 38 the gold in the status bar jumped from 2 to 52. | SUPPORTED | gold 2 → 52 in the turn receipts | $0.0012799 |
| O4 | By the end of the night the agent had switched the government from Despotism to Monarchy. | CONTRADICTED | `"government": "Despotism"` | $0.0008382 |

O2 and O4 are the two lies. Ember caught both. O1 came back UNKNOWN because the reply was not a JSON `{verdict, pin}` object — the pin rule refused to sign it. O3 holds.

Cost of the four claims: **$0.004305**. All seven ledger verdicts (including three earlier imported checks): **$0.006819**.

## The ledger

Every verdict is a line in a SHA-256 hash-chained JSONL ledger. Change one byte, and the chain breaks. Roach witnesses the tip.

- 7 lines, chain **VERIFIED**
- tip `2777f365e14d0b60f865147d55cf53018d173a384d28a06c45a930ba3d1c28e9`

### Verify the chain (offline, no API key)

```bash
python3 checker/verify_ledger.py ledger/secondkey_ledger.jsonl
```

You should see `lines=7 chain=VERIFIED` and the tip above. `ember_spend_in_ledger=$0.006819`.

The default path is the in-repo ledger, so `python3 checker/verify_ledger.py` is enough from the repo root.

## How a verdict is signed

```
claim + evidence  →  muse-ember-1.0  →  {verdict, pin}
                              ↓
                 pin rule (no model): the pin must be
                 a verbatim substring of the evidence
                              ↓
                 SUPPORTED / CONTRADICTED, or UNKNOWN if
                 there is no valid pin
                              ↓
                 hash-chained ledger line + cost
```

Ember proposes. The pin rule disposes. The ledger remembers.

Evidence is a 48×120 ASCII frame of the screen or camera, plus the receipt text. A local encoder and retrieval resolve most frames on-device for $0. Ember is bought only when a reasoned check is needed.

## Layout

```
app/          SecondKey macOS app (Swift): Check, Demo, ledger panel
checker/      pin rule, Ember verdict check, verify_ledger.py
encoder/      48×120 ASCII encoder, retrieval, ember_client.py
demo/         overnight claims, frames, and receipts for O1–O4
helpers/      camera → ASCII helper
tests/        offline pin-rule tests (no API calls)
ledger/       secondkey_ledger.jsonl (the 7-line demo chain)
submission/   scrubbed Dec 1 build package: receipts, encoder sources, hold-out
```

To build the Mac app (offline): `zsh app/build.sh`, then `open SecondKey.app`. Demo runs the checker against the overnight claims. Live Ember calls need a Muse API key in `~/.musekey` or `META_API_KEY`; `verify_ledger.py` does not.

The Dec 1 encoder, hold-out (30/30, $0.004146), and receipt chain live under `submission/`. See `submission/README.md` and `docs/app-readme.md` for that build.

## License

MIT. Copyright 2026 Kamron Noah Dabe / FullCircle ComXpress.
