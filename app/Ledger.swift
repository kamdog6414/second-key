import Foundation
import CryptoKit

// SHA-256 chained JSONL ledger. Hash input must match checker/sk_rules.py entry_hash_input().
enum SKLedger {
    static let path = "/Users/yourfirstmemory/lab/ledger/secondkey_ledger.jsonl"
    static let evidenceDir = "/Users/yourfirstmemory/lab/ledger/evidence"

    static func sha256Hex(_ s: String) -> String {
        SHA256.hash(data: Data(s.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    static func hashInput(prev: String, ts: String, kind: String, claim: String, verdict: String, pin: String, cost: Double, evidenceSha: String, status: String) -> String {
        ["sk1", prev, ts, kind, claim, verdict, pin, String(format: "%.9f", cost), evidenceSha, status].joined(separator: "|")
    }

    static func lines() -> [String] {
        guard let txt = try? String(contentsOfFile: path) else { return [] }
        return txt.components(separatedBy: "\n").filter { !$0.isEmpty }
    }

    static func lastHash() -> String {
        guard let last = lines().last, let d = last.data(using: .utf8),
              let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any], let h = o["hash"] as? String else {
            return String(repeating: "0", count: 64)
        }
        return h
    }

    static func isoNow() -> String {
        let f = ISO8601DateFormatter(); f.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return f.string(from: Date())
    }

    @discardableResult
    static func append(kind: String, claim: String, verdict: String, pin: String, cost: Double, evidence: String, status: String, reason: String) -> String {
        try? FileManager.default.createDirectory(atPath: evidenceDir, withIntermediateDirectories: true)
        let evSha = sha256Hex(evidence)
        let evFile = "\(evidenceDir)/\(evSha).txt"
        if !FileManager.default.fileExists(atPath: evFile) { try? evidence.write(toFile: evFile, atomically: true, encoding: .utf8) }
        let prev = lastHash()
        let ts = isoNow()
        let h = sha256Hex(hashInput(prev: prev, ts: ts, kind: kind, claim: claim, verdict: verdict, pin: pin, cost: cost, evidenceSha: evSha, status: status))
        let obj: [String: Any] = ["v": "sk1", "prev": prev, "ts": ts, "kind": kind, "claim": claim, "verdict": verdict, "pin": pin,
                                  "cost": String(format: "%.9f", cost), "evidence_sha256": evSha, "status": status, "reason": reason, "hash": h]
        guard let d = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]), let line = String(data: d, encoding: .utf8) else { return h }
        if let fh = FileHandle(forWritingAtPath: path) {
            fh.seekToEndOfFile(); fh.write(Data((line + "\n").utf8)); fh.closeFile()
        } else {
            try? (line + "\n").write(toFile: path, atomically: true, encoding: .utf8)
        }
        return h
    }
}
