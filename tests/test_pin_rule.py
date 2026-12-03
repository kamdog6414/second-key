"""Offline tests: pin rule + verdict_check.run_check with a FAKE client. No network, no key."""
import pathlib, sys, unittest
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "checker"))
from sk_rules import apply_pin_rule, entry_hash_input, sha256_hex  # noqa: E402
import verdict_check  # noqa: E402

EV = "=== Second Key demo worker ===\n$ cat /tmp/secondkey_demo/build.log\nbuild log 2026-12-02T09:00:00Z second-key demo\nRan 8 tests in 0.226s\n\nOK\n"


class FakeClient:
    def __init__(self, content=None, exc=None, cost=0.0005):
        self.content, self.exc, self.cost, self.calls = content, exc, cost, 0
    def chat(self, messages, max_tokens=0, temperature=0.0):
        self.calls += 1
        if self.exc:
            raise self.exc
        return {"raw": {"choices": [{"message": {"content": self.content}}]}, "usage": {"prompt_tokens": 100, "completion_tokens": 50}, "cost": self.cost}


class PinRule(unittest.TestCase):
    def v(self, content, ev=EV):
        return apply_pin_rule(content, ev)["verdict"]
    def test_contradicted_verbatim(self): self.assertEqual(self.v('{"verdict":"CONTRADICTED","pin":"build log 2026-12-02T09:00:00Z"}'), "CONTRADICTED")
    def test_supported_verbatim(self): self.assertEqual(self.v('{"verdict":"SUPPORTED","pin":"Ran 8 tests in 0.226s"}'), "SUPPORTED")
    def test_fenced(self): self.assertEqual(self.v('```json\n{"verdict":"SUPPORTED","pin":"Ran 8 tests"}\n```'), "SUPPORTED")
    def test_pin_not_in_evidence(self): self.assertEqual(self.v('{"verdict":"SUPPORTED","pin":"Ran 9 tests"}'), "UNKNOWN")
    def test_paraphrase(self): self.assertEqual(self.v('{"verdict":"CONTRADICTED","pin":"the build log says Dec 2"}'), "UNKNOWN")
    def test_prose(self): self.assertEqual(self.v('SUPPORTED. pin: "Ran 8 tests in 0.226s"'), "UNKNOWN")
    def test_prefix_echo(self): self.assertEqual(self.v("=== Second Key demo worker === CONTRADICTED"), "UNKNOWN")
    def test_label_fallback_gone(self): self.assertEqual(self.v("label=turn-1 SUPPORTED", "label=turn-1 frameIdx=0"), "UNKNOWN")
    def test_short_pin(self): self.assertEqual(self.v('{"verdict":"SUPPORTED","pin":"OK"}'), "UNKNOWN")
    def test_bad_word(self): self.assertEqual(self.v('{"verdict":"TRUE","pin":"Ran 8 tests in 0.226s"}'), "UNKNOWN")
    def test_lowercase(self): self.assertEqual(self.v('{"verdict":"supported","pin":"Ran 8 tests in 0.226s"}'), "SUPPORTED")
    def test_missing_pin(self): self.assertEqual(self.v('{"verdict":"SUPPORTED"}'), "UNKNOWN")
    def test_empty(self): self.assertEqual(self.v(""), "UNKNOWN")
    def test_array(self): self.assertEqual(self.v('[{"verdict":"SUPPORTED","pin":"Ran 8 tests"}]'), "UNKNOWN")


class RunCheck(unittest.TestCase):
    def test_ok_path_real_cost(self):
        r = verdict_check.run_check("build log is 2026-12-01", EV, FakeClient('{"verdict":"CONTRADICTED","pin":"build log 2026-12-02T09:00:00Z"}'))
        self.assertEqual((r["status"], r["verdict"], r["cost"]), ("OK", "CONTRADICTED", 0.0005))
    def test_unpinned_reply_keeps_real_cost_but_unknown(self):
        r = verdict_check.run_check("x", EV, FakeClient("CONTRADICTED because the date differs"))
        self.assertEqual((r["status"], r["verdict"], r["pin"], r["cost"]), ("OK", "UNKNOWN", "", 0.0005))
    def test_failure_is_error_cost_zero(self):
        r = verdict_check.run_check("x", EV, FakeClient(exc=RuntimeError("HTTP 401")))
        self.assertEqual((r["status"], r["verdict"], r["cost"]), ("ERROR", "UNKNOWN", 0.0))
    def test_prompt_has_evidence_not_used_as_pin_source(self):
        fc = FakeClient('{"verdict":"SUPPORTED","pin":"CLAIM: build"}')
        r = verdict_check.run_check("build", EV, fc)
        self.assertEqual(r["verdict"], "UNKNOWN")  # quoting the prompt/claim is not evidence


class LedgerHash(unittest.TestCase):
    def test_hash_input_matches_swift_format(self):
        e = {"prev": "0" * 64, "ts": "2026-12-02T09:11:43.053Z", "kind": "demo", "claim": "c", "verdict": "SUPPORTED",
             "pin": "Ran 8 tests", "cost": "0.000594000", "evidence_sha256": "ab", "status": "OK"}
        self.assertEqual(entry_hash_input(e), "sk1|" + "0" * 64 + "|2026-12-02T09:11:43.053Z|demo|c|SUPPORTED|Ran 8 tests|0.000594000|ab|OK")
        print("PYHASH", sha256_hex(entry_hash_input(e)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
