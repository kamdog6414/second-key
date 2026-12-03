import Foundation

// Second Key pin rule — identical to checker/sk_rules.py.
// A verdict counts only if the model reply is JSON {"verdict","pin"} and the pin
// is an exact substring of the evidence (>= 6 non-space chars). Otherwise UNKNOWN.
struct PinResult { let verdict: String; let pin: String; let modelVerdict: String?; let reason: String }

enum PinRule {
    static let verdicts: Set<String> = ["SUPPORTED", "CONTRADICTED", "UNKNOWN"]
    static let minPinChars = 6

    static func stripFence(_ s: String) -> String {
        var t = s.trimmingCharacters(in: .whitespacesAndNewlines)
        if t.hasPrefix("```json") { t = String(t.dropFirst(7)) } else if t.hasPrefix("```") { t = String(t.dropFirst(3)) }
        if t.hasSuffix("```") { t = String(t.dropLast(3)) }
        return t.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    static func parseModelJSON(_ content: String) -> (String, String)? {
        let t = stripFence(content)
        guard let d = t.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: d, options: []) as? [String: Any],
              let v = obj["verdict"] as? String, let p = obj["pin"] as? String else { return nil }
        return (v.trimmingCharacters(in: .whitespacesAndNewlines).uppercased(), p)
    }

    static func apply(content: String, evidence: String) -> PinResult {
        guard let (v, p) = parseModelJSON(content) else {
            return PinResult(verdict: "UNKNOWN", pin: "", modelVerdict: nil, reason: "reply is not JSON {verdict, pin}")
        }
        guard verdicts.contains(v) else {
            return PinResult(verdict: "UNKNOWN", pin: "", modelVerdict: v, reason: "verdict not one of SUPPORTED/CONTRADICTED/UNKNOWN")
        }
        if v == "UNKNOWN" { return PinResult(verdict: "UNKNOWN", pin: "", modelVerdict: v, reason: "model said UNKNOWN") }
        if p.trimmingCharacters(in: .whitespacesAndNewlines).count < minPinChars {
            return PinResult(verdict: "UNKNOWN", pin: "", modelVerdict: v, reason: "pin missing or shorter than \(minPinChars) chars")
        }
        if !evidence.contains(p) {
            return PinResult(verdict: "UNKNOWN", pin: "", modelVerdict: v, reason: "pin is not an exact substring of the evidence")
        }
        return PinResult(verdict: v, pin: p, modelVerdict: v, reason: "pin verified verbatim in evidence")
    }
}
