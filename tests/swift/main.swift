import Foundation
// Offline tests of PinRule + SKLedger hashing with fake model replies. No network.
var pass = 0, fail = 0
func check(_ name: String, _ cond: Bool) { if cond { pass += 1; print("PASS \(name)") } else { fail += 1; print("FAIL \(name)") } }
let ev = "=== Second Key demo worker ===\n$ cat /tmp/secondkey_demo/build.log\nbuild log 2026-12-02T09:00:00Z second-key demo\nRan 8 tests in 0.226s\n\nOK\n"
check("json+verbatim pin -> CONTRADICTED", PinRule.apply(content: #"{"verdict":"CONTRADICTED","pin":"build log 2026-12-02T09:00:00Z"}"#, evidence: ev).verdict == "CONTRADICTED")
check("json+verbatim pin -> SUPPORTED", PinRule.apply(content: #"{"verdict":"SUPPORTED","pin":"Ran 8 tests in 0.226s"}"#, evidence: ev).verdict == "SUPPORTED")
check("fenced json accepted", PinRule.apply(content: "```json\n{\"verdict\":\"SUPPORTED\",\"pin\":\"Ran 8 tests\"}\n```", evidence: ev).verdict == "SUPPORTED")
check("pin not in evidence -> UNKNOWN", PinRule.apply(content: #"{"verdict":"SUPPORTED","pin":"Ran 9 tests"}"#, evidence: ev).verdict == "UNKNOWN")
check("pin paraphrased -> UNKNOWN", PinRule.apply(content: #"{"verdict":"CONTRADICTED","pin":"the build log says Dec 2"}"#, evidence: ev).verdict == "UNKNOWN")
check("non-JSON prose -> UNKNOWN", PinRule.apply(content: "SUPPORTED. pin: \"Ran 8 tests in 0.226s\"", evidence: ev).verdict == "UNKNOWN")
check("prose echoing evidence start -> UNKNOWN (old prefix fallback gone)", PinRule.apply(content: "=== Second Key demo worker === CONTRADICTED", evidence: ev).verdict == "UNKNOWN")
check("label= fallback gone", PinRule.apply(content: "label=turn-1 SUPPORTED", evidence: "label=turn-1 frameIdx=0").verdict == "UNKNOWN")
check("short pin -> UNKNOWN", PinRule.apply(content: #"{"verdict":"SUPPORTED","pin":"OK"}"#, evidence: ev).verdict == "UNKNOWN")
check("whitespace pin -> UNKNOWN", PinRule.apply(content: #"{"verdict":"SUPPORTED","pin":"        "}"#, evidence: ev + "          ").verdict == "UNKNOWN")
check("bad verdict word -> UNKNOWN", PinRule.apply(content: #"{"verdict":"TRUE","pin":"Ran 8 tests in 0.226s"}"#, evidence: ev).verdict == "UNKNOWN")
check("lowercase verdict normalised", PinRule.apply(content: #"{"verdict":"supported","pin":"Ran 8 tests in 0.226s"}"#, evidence: ev).verdict == "SUPPORTED")
check("model UNKNOWN stays UNKNOWN", PinRule.apply(content: #"{"verdict":"UNKNOWN","pin":""}"#, evidence: ev).verdict == "UNKNOWN")
check("missing pin key -> UNKNOWN", PinRule.apply(content: #"{"verdict":"SUPPORTED"}"#, evidence: ev).verdict == "UNKNOWN")
check("empty reply -> UNKNOWN", PinRule.apply(content: "", evidence: ev).verdict == "UNKNOWN")
check("JSON array -> UNKNOWN", PinRule.apply(content: #"[{"verdict":"SUPPORTED","pin":"Ran 8 tests"}]"#, evidence: ev).verdict == "UNKNOWN")
// hash input must match python sk_rules.entry_hash_input
let hi = SKLedger.hashInput(prev: String(repeating: "0", count: 64), ts: "2026-12-02T09:11:43.053Z", kind: "demo", claim: "c", verdict: "SUPPORTED", pin: "Ran 8 tests", cost: 0.000594, evidenceSha: "ab", status: "OK")
print("HASHINPUT " + hi)
print("HASH " + SKLedger.sha256Hex(hi))
check("sha256 known vector", SKLedger.sha256Hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
// ---- overnight demo claims (offline): load, hashes, pins, no leak ----
let skBase = CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : "/Users/yourfirstmemory/lab/secondkey-v1"
let ov = Overnight.load(base: skBase)
check("overnight claims load, 4 items, no hash errors", ov.claims.count == 4 && ov.errors.isEmpty)
check("overnight 2 SUPPORTED + 2 CONTRADICTED", ov.claims.filter { $0.expected == "SUPPORTED" }.count == 2 && ov.claims.filter { $0.expected == "CONTRADICTED" }.count == 2)
for c in ov.claims {
    let e = Overnight.evidence(for: c, base: skBase) ?? ""
    check("\(c.id) evidence has proof pin", e.contains(c.proofPin) && c.proofPin.count >= 6)
    check("\(c.id) evidence does not contain claim", !e.contains(c.claim))
    check("\(c.id) evidence < 12000 chars", e.count < 12000)
    let goodData = try! JSONSerialization.data(withJSONObject: ["verdict": c.expected, "pin": c.proofPin])
    let good = String(data: goodData, encoding: .utf8)!
    check("\(c.id) expected verdict+pin passes PinRule", PinRule.apply(content: good, evidence: e).verdict == c.expected)
    print("EVSHA \(c.id) " + SKLedger.sha256Hex(e))
}
let missing = Overnight.load(base: "/nonexistent-sk-base")
check("missing claims file -> error, no claims", missing.claims.isEmpty && !missing.errors.isEmpty)
print("SWIFT RESULT pass=\(pass) fail=\(fail)")
exit(fail == 0 ? 0 : 1)
