"""Offline tests for the overnight demo claims: file loads, hashes match, pins are in the evidence,
claims do not leak into the evidence, evidence fits the checker cap, and the pin rule behaves.
No network, no key, zero Ember calls."""
import json, pathlib, sys, unittest
HERE = pathlib.Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE / "checker"))
import overnight  # noqa: E402
from sk_rules import apply_pin_rule  # noqa: E402
import verdict_check  # noqa: E402


class OvernightClaims(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.claims, cls.errors = overnight.load(str(BASE))

    def test_loads_four_with_matching_hashes(self):
        self.assertEqual(self.errors, [])
        self.assertEqual([c["id"] for c in self.claims], ["O1", "O2", "O3", "O4"])

    def test_two_true_two_false(self):
        exp = sorted(c["expected_verdict"] for c in self.claims)
        self.assertEqual(exp, ["CONTRADICTED", "CONTRADICTED", "SUPPORTED", "SUPPORTED"])

    def test_pin_in_evidence_and_long_enough(self):
        for c in self.claims:
            ev = overnight.evidence(c, str(BASE))
            self.assertIn(c["proof_pin"], ev, c["id"])
            self.assertGreaterEqual(len(c["proof_pin"]), 6)
            self.assertIn(c["proof_line"].split(": ", 1)[1], ev, c["id"])

    def test_evidence_does_not_leak_claim_or_expected(self):
        for c in self.claims:
            ev = overnight.evidence(c, str(BASE))
            self.assertNotIn(c["claim"], ev)
            self.assertNotIn("CONTRADICTED", ev); self.assertNotIn("SUPPORTED", ev)

    def test_evidence_under_checker_cap(self):
        for c in self.claims:
            self.assertLess(len(overnight.evidence(c, str(BASE))), verdict_check.MAX_EVIDENCE_CHARS, c["id"])

    def test_frame_is_48x120(self):
        for c in self.claims:
            lines = (BASE / c["frame_path"]).read_text().split("\n")
            body = lines[:48]
            self.assertEqual(len(body), 48)
            self.assertTrue(all(len(l) == 120 for l in body), c["id"])

    def test_expected_pin_accepted_wrong_pin_rejected(self):
        for c in self.claims:
            ev = overnight.evidence(c, str(BASE))
            good = json.dumps({"verdict": c["expected_verdict"], "pin": c["proof_pin"]})
            self.assertEqual(apply_pin_rule(good, ev)["verdict"], c["expected_verdict"])
            bad = json.dumps({"verdict": c["expected_verdict"], "pin": "this text is not in the evidence"})
            self.assertEqual(apply_pin_rule(bad, ev)["verdict"], "UNKNOWN")

    def test_run_check_with_fake_client_makes_one_call_each(self):
        class Fake:
            calls = 0
            def __init__(self, content): self.content = content
            def chat(self, messages, max_tokens=0, temperature=0.0):
                Fake.calls += 1
                return {"raw": {"choices": [{"message": {"content": self.content}}]}, "usage": {"prompt_tokens": 3000, "completion_tokens": 800}, "cost": 0.0008}
        for c in self.claims:
            ev = overnight.evidence(c, str(BASE))
            r = verdict_check.run_check(c["claim"], ev, Fake(json.dumps({"verdict": c["expected_verdict"], "pin": c["proof_pin"]})))
            self.assertEqual(r["verdict"], c["expected_verdict"])
        self.assertEqual(Fake.calls, 4)

    def test_tampered_frame_is_detected(self):
        import shutil, tempfile
        d = tempfile.mkdtemp()
        try:
            shutil.copytree(str(BASE / "demo"), d + "/demo")
            fp = pathlib.Path(d) / self.claims[0]["frame_path"]
            fp.write_text(fp.read_text() + " ")
            _, errs = overnight.load(d)
            self.assertTrue(any("sha256 mismatch" in e for e in errs))
        finally:
            shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main()
