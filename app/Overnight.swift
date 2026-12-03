import Foundation
import CryptoKit

// Overnight demo claims: loads demo/overnight_claims.jsonl, verifies every frame/receipt sha256,
// and composes the evidence text the checker sees (ASCII frame + verbatim receipt lines).
// The expected verdict is NEVER part of the evidence. Mirrors checker/overnight.py.
struct OvernightClaim {
    var id: String, label: String, package: String, claim: String
    var expected: String, proofPin: String, proofLine: String
    var framePath: String, frameSha: String, receiptPath: String, receiptSha: String
}

enum Overnight {
    static let claimsRel = "demo/overnight_claims.jsonl"

    static func sha256Data(_ d: Data) -> String { SHA256.hash(data: d).map { String(format: "%02x", $0) }.joined() }

    static func load(base: String) -> (claims: [OvernightClaim], errors: [String]) {
        var claims: [OvernightClaim] = []; var errors: [String] = []
        guard let txt = try? String(contentsOfFile: base + "/" + claimsRel, encoding: .utf8) else { return ([], ["claims file missing: " + claimsRel]) }
        for (i, line) in txt.components(separatedBy: "\n").enumerated() where !line.isEmpty {
            guard let d = line.data(using: .utf8), let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { errors.append("line \(i + 1): not JSON"); continue }
            func s(_ k: String) -> String { (o[k] as? String) ?? "" }
            let c = OvernightClaim(id: s("id"), label: s("label"), package: s("package"), claim: s("claim"), expected: s("expected_verdict"),
                                   proofPin: s("proof_pin"), proofLine: s("proof_line"), framePath: s("frame_path"), frameSha: s("frame_sha256"),
                                   receiptPath: s("receipt_path"), receiptSha: s("receipt_sha256"))
            if c.id.isEmpty || c.claim.isEmpty || c.proofPin.isEmpty { errors.append("line \(i + 1): missing field"); continue }
            for (what, rel, want) in [("frame", c.framePath, c.frameSha), ("receipt", c.receiptPath, c.receiptSha)] {
                guard let data = FileManager.default.contents(atPath: base + "/" + rel) else { errors.append("\(c.id): \(what) file missing"); continue }
                if sha256Data(data) != want { errors.append("\(c.id): \(what) sha256 mismatch") }
            }
            claims.append(c)
        }
        return (claims, errors)
    }

    static func evidence(for c: OvernightClaim, base: String) -> String? {
        guard let f = try? String(contentsOfFile: base + "/" + c.framePath, encoding: .utf8),
              let r = try? String(contentsOfFile: base + "/" + c.receiptPath, encoding: .utf8) else { return nil }
        let fr = f.hasSuffix("\n") ? f : f + "\n"
        return "=== FRAME (48x120 ASCII of the SOAP camera view of the SAT screen, overnight package \(c.package), sha256 \(String(c.frameSha.prefix(16)))) ===\n" + fr
            + "=== RECEIPT EXCERPT (verbatim lines from the overnight agent evidence, leading whitespace trimmed) ===\n" + r
    }
}
