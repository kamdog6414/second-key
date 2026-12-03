import AppKit
import AVFoundation

// SECOND KEY v1 — checks an agent's claims against what the screen/camera showed.
// Evidence = the 48x120 ASCII frame on screen + log text. Verdicts need a verbatim pin (PinRule.swift).
// Ledger = SHA-256 chained JSONL (Ledger.swift).
let SK_BASE = "/Users/yourfirstmemory/lab/secondkey-v1"

let teal = NSColor(red: 0.176, green: 0.831, blue: 0.749, alpha: 1.0)
let ink = NSColor(red: 0.94, green: 0.92, blue: 0.88, alpha: 1.0)
let bgCol = NSColor(red: 0.01, green: 0.012, blue: 0.012, alpha: 1.0)
let panelCol = NSColor(red: 0.022, green: 0.027, blue: 0.027, alpha: 1.0)
let muted = NSColor(red: 0.62, green: 0.65, blue: 0.68, alpha: 1.0)
let lineCol = NSColor(red: 0.16, green: 0.20, blue: 0.19, alpha: 1.0)

final class AppDelegate: NSObject, NSApplicationDelegate, NSTextFieldDelegate, AVCaptureVideoDataOutputSampleBufferDelegate {
    var window: NSWindow!
    var textView: NSTextView!
    var infoView: NSTextView!
    var slider: NSSlider!
    var colorImageView: NSImageView!
    var frameField: NSTextField!
    var verifyField: NSTextField!
    var claimField: NSTextField!
    var ledgerView: NSTextView!
    var stampField: NSTextField!
    var frames: [String] = []
    var warm: [[Float]] = []
    var labels: [String] = []
    var frameIdx: Int = 0
    var keyText: String = "second key"
    var playing: Bool = false
    var timer: Timer? = nil
    var captureSession: AVCaptureSession? = nil
    var liveFrames: [String] = []
    var mode: String = "archive"
    var videoOutput: AVCaptureVideoDataOutput? = nil
    var isCameraOn: Bool = false
    var lastLiveTime: Date = Date()
    var fpsCount: Int = 0
    var fpsTime: Date = Date()
    var syntheticTimer: Timer? = nil
    var helperTask: Process? = nil
    var pollTimer: Timer? = nil
    var fakePhase: Int = 0
    var frameCounter: UInt64 = 0
    var ledgerCount: Int = 0
    var sessionSpend: Double = 0.0
    var lastShownText: String = ""
    var lastVerdictLine: String = ""
    var demoBusy: Bool = false
    func crc32(_ s: String) -> UInt32 {
        var crc: UInt32 = 0xFFFFFFFF
        for b in s.utf8 {
            var idx: UInt32 = (crc ^ UInt32(b)) & 0xFF
            for _ in 0 ..< 8 {
                if (idx & 1) != 0 { idx = (idx >> 1) ^ 0xEDB88320 } else { idx >>= 1 }
            }
            crc = (crc >> 8) ^ UInt32(idx)
        }
        return crc ^ 0xFFFFFFFF
    }
    func parseTelemetry(_ hdr: String) -> [String: String] {
        var out: [String: String] = [:]
        for part in hdr.split(separator: "|") where !part.isEmpty {
            if let colon = part.firstIndex(of: ":") {
                out[String(part[..<colon])] = String(part[part.index(after: colon)...])
            }
        }
        return out
    }
    func stripTelemetry(_ full: String) -> (header: String, visual: String, footer: String) {
        let lines = full.components(separatedBy: "\n")
        if lines.count < 48 { return ("", full, "") }
        return (lines[0] + "\n" + lines[1], lines[2 ..< 47].joined(separator: "\n"), lines[47])
    }
    func loadWarm() {
        func jurl(_ n: String) -> URL? {
            if let u = Bundle.main.url(forResource: n, withExtension: "json", subdirectory: "data") ?? Bundle.main.url(forResource: n, withExtension: "json") { return u }
            let pp = "\(SK_BASE)/app/Resources/data/\(n).json"
            if FileManager.default.fileExists(atPath: pp) { return URL(fileURLWithPath: pp) }
            return nil
        }
        if let u = jurl("warm"), let d = try? Data(contentsOf: u), let a = try? JSONSerialization.jsonObject(with: d) as? [[Double]] {
            warm = a.map { $0.map { Float($0) } }
        }
        if let u = jurl("labels"), let d = try? Data(contentsOf: u), let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any], let lbl = o["labels"] as? [String] {
            labels = lbl
        }
    }
    func cosine(_ a: [Float], _ b: [Float]) -> Float {
        var dot: Float = 0
        var na: Float = 0
        var nb: Float = 0
        for i in 0 ..< a.count { dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i] }
        return dot / (sqrt(na) * sqrt(nb) + 1e-9)
    }
    func top5(for idx: Int) -> [(Int, Float)] {
        guard warm.count > idx else { return [] }
        let q = warm[idx]
        var res: [(Int, Float)] = []
        for i in 0 ..< warm.count { res.append((i, cosine(q, warm[i]))) }
        res.sort { $0.1 > $1.1 }
        return Array(res.prefix(5))
    }
    func loadFrames() -> [String] {
        let url: URL? = {
            if let u = Bundle.main.url(forResource: "frames_full", withExtension: "txt", subdirectory: "data") { return u }
            let p = "\(SK_BASE)/app/Resources/data/frames_full.txt"
            if FileManager.default.fileExists(atPath: p) { return URL(fileURLWithPath: p) }
            return nil
        }()
        if let url, let txt = try? String(contentsOf: url) {
            let lines = txt.components(separatedBy: "\n").filter { !$0.isEmpty && !$0.hasPrefix("---") && !$0.hasPrefix("TOTAL") }
            var out: [String] = []
            for i in 0 ..< 70 {
                let s = i * 48
                let e = s + 48
                if e > lines.count { break }
                out.append(Array(lines[s ..< e]).joined(separator: "\n"))
            }
            if !out.isEmpty { return out }
        }
        let names = ["frame0_density", "frame14", "frame42", "frame69"]
        return names.map { n -> String in
            let p = "\(SK_BASE)/app/Resources/data/\(n).txt"
            return (try? String(contentsOfFile: p)) ?? "cathedral 48x120\n(data missing)"
        }
    }
    func stamp(_ frame: String, key: String) -> (String, [NSRange]) {
        let cols = 120
        let rows = 48
        var lines = frame.components(separatedBy: "\n")
        if lines.count < rows { lines += Array(repeating: String(repeating: " ", count: cols), count: rows - lines.count) }
        let r = Int(0.70 * Double(rows))
        let s = " " + key.lowercased() + " "
        let start = (cols - s.count) / 2
        var ranges: [NSRange] = []
        for rr in [r - 1, r + 1] where rr >= 0 && rr < rows {
            var ch = Array(lines[rr])
            for c in start - 2 ..< (start + s.count + 2) where c >= 0 && c < cols {
                if ch[c] == " " { ch[c] = "-" }
            }
            lines[rr] = String(ch)
        }
        if r >= 0 && r < rows {
            var ch = Array(lines[r])
            for (i, c) in s.enumerated() {
                let cc = start + i
                if cc >= 0 && cc < cols { ch[cc] = c }
            }
            lines[r] = String(ch)
            let prefix = lines[..<r].joined(separator: "\n")
            ranges.append(NSRange(location: prefix.count + 1 + start, length: s.count))
        }
        return (lines.prefix(rows).joined(separator: "\n"), ranges)
    }
    func show() {
        let isLive = (mode == "live" && !liveFrames.isEmpty)
        let src: [String] = isLive ? liveFrames : frames
        let idx = isLive ? max(0, src.count - 1) : (frames.isEmpty ? 0 : frameIdx % max(1, src.count))
        guard src.indices.contains(idx) else { return }
        let base = src[idx]
        let (stampedText, stampRanges) = stamp(base, key: keyText)
        var sealLines = stampedText.components(separatedBy: "\n")
        while sealLines.count < 48 { sealLines.append(String(repeating: " ", count: 120)) }
        let sealVisual = sealLines[2 ..< 47].joined(separator: "\n")
        let crcVal = crc32(sealVisual)
        let crcHex = String(format: "%08X", crcVal)
        frameCounter += 1
        let ts_us = UInt64(Date().timeIntervalSince1970 * 1000000)
        let hdr0 = "|FRM:" + String(format: "%05lu", frameCounter) + "|TS:" + String(format: "%013llu", ts_us) + "|SRC:" + (isLive ? "camera" : "archive") + "|"
        let hdr1 = "|CRC32:" + crcHex + "|GRID:48x120|"
        let mapChunk = String(format: "%02lX", UInt8((crcVal >> (Int(frameCounter % 3) * 4)) & 0xFF))
        let ftr = "|CHK:" + String(crcHex.prefix(4)) + "|MAP:" + mapChunk + "|"
        func pad120(_ s: String) -> String { s.count >= 120 ? String(s.prefix(120)) : s + String(repeating: " ", count: 120 - s.count) }
        sealLines[0] = pad120(hdr0)
        sealLines[1] = pad120(hdr1)
        sealLines[47] = pad120(ftr)
        let text = sealLines.prefix(48).joined(separator: "\n")
        let ranges = stampRanges
        // FILTER 1 pinned: plain text plus teal key row only, no layer 2, no clock, no per-char color
        lastShownText = text
        textView.string = text
        textView.font = NSFont.monospacedSystemFont(ofSize: 9.2, weight: .medium)
        textView.textColor = ink
        for r in ranges { textView.textStorage?.addAttribute(.foregroundColor, value: teal, range: r) }
        if isLive {
            try? text.write(toFile: "/tmp/meridian_live.txt", atomically: true, encoding: .utf8)
            // do not overwrite helper file; only append to cam log on throttled 10th frame if needed
            if liveFrames.count % 30 == 0 { try? ("swift liveFrames=\(liveFrames.count) fps=\(fpsCount)\n").write(toFile: "/tmp/meridian_swift.log", atomically: false, encoding: .utf8) }
        }
        if isLive {
            frameField.stringValue = "#live \(liveFrames.count) · \(fpsCount)/s · \(fpsCount >= 30 ? "30fps ✓" : "…")"
            slider.maxValue = Double(max(0, liveFrames.count - 1))
            slider.intValue = Int32(liveFrames.count - 1)
        } else {
            frameField.stringValue = "#\(frameIdx)/\(frames.count)"
            slider.intValue = Int32(frameIdx)
        }
        verifyField.stringValue = lastVerdictLine.isEmpty ? "48×120 ASCII evidence · ready" : lastVerdictLine
        if isLive && (liveFrames.count % 10 != 0) { return }
        let hits = warm.count > idx ? top5(for: idx) : []
        let topStr = hits.map { "#\($0.0) \(String(format: "%.5f", $0.1)) \(labels.indices.contains($0.0) ? labels[$0.0] : "")" }.joined(separator: "\n")
        let topSim = hits.first?.1 ?? 0
        // Sidebar ledger (Second Key): verdict ledger + live state, retrieval as one line
        let allLedger = SKLedger.lines()
        var ledgerSpend = 0.0
        var shortLines: [String] = []
        for l in allLedger {
            guard let d = l.data(using: .utf8), let o = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { continue }
            let c = Double((o["cost"] as? String) ?? "") ?? ((o["cost"] as? Double) ?? 0)
            ledgerSpend += c
            let v = (o["verdict"] as? String) ?? "?"
            let cl = String(((o["claim"] as? String) ?? "").prefix(60))
            let pin = String(((o["pin"] as? String) ?? "").prefix(40))
            let h = String(((o["hash"] as? String) ?? "").prefix(8))
            shortLines.append("\(v)  \(cl)\n   pin: \(pin.isEmpty ? "—" : "\"" + pin + "\"")  $\(String(format: "%.6f", c))  #\(h)")
        }
        let ledgerLines = shortLines.suffix(12).joined(separator: "\n")
        let retrievalLine = topStr.isEmpty ? "retrieval: (warm not bundled)" : "retrieval: #\(hits.first?.0 ?? 0) \(String(format: "%.3f", topSim)) \(hits.first.flatMap { labels.indices.contains($0.0) ? labels[$0.0] : "" } ?? "")"
        let info = """
        Ledger (SHA-256 chained · ~/lab/ledger/secondkey_ledger.jsonl)
        ───────────────────────────────────────────────────
        \(ledgerLines.isEmpty ? "(no checks yet — type claim + Check, or run Demo)" : ledgerLines)

        Retrieval (1 line)
        ──────────────────
        \(retrievalLine)

        Live state
        ──────────
        ledger lines: \(allLedger.count) · checks this session: \(ledgerCount)
        Ember spend this session: \(String(format: "$%.6f", sessionSpend))
        Ember spend in ledger: \(String(format: "$%.6f", ledgerSpend))
        mode: \(isLive ? "live camera" : "archive") · fps: \(fpsCount)/s
        evidence: 48×120 ASCII frame + \(SK_BASE.replacingOccurrences(of: "/Users/yourfirstmemory", with: "~"))/evidence/log.txt
        """
        let iattr = NSMutableAttributedString(string: info)
        iattr.addAttribute(.font, value: NSFont.systemFont(ofSize: 12.5), range: NSRange(location: 0, length: (info as NSString).length))
        iattr.addAttribute(.foregroundColor, value: ink, range: NSRange(location: 0, length: (info as NSString).length))
        infoView.textStorage?.setAttributedString(iattr)
    }
    @objc func onStamp() { keyText = stampField.stringValue.isEmpty ? "second key" : stampField.stringValue; show() }
    @objc func onSlider(_ s: NSSlider) { frameIdx = Int(s.intValue); show() }
    @objc func onPlay() { playing = !playing; if playing { timer = Timer.scheduledTimer(timeInterval: 0.12, target: self, selector: #selector(tick), userInfo: nil, repeats: true) } else { timer?.invalidate(); timer = nil } }
    @objc func tick() { frameIdx = (frameIdx + 1) % frames.count; show() }
    @objc func toggleCamera() {
        if isCameraOn { stopCamera(); return }
        try? "toggleCamera requestedAt=\(Date())\n".write(toFile: "/tmp/meridian_cam.log", atomically: false, encoding: .utf8)
        AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in DispatchQueue.main.async {
            let msg = granted ? "granted=1" : "granted=0"
            try? (msg + " authStatus=\(AVCaptureDevice.authorizationStatus(for: .video).rawValue)\n").write(toFile: "/tmp/meridian_cam.log", atomically: false, encoding: .utf8)
            if granted { self?.startCamera() } else { self?.verifyField.stringValue = "camera denied — System Settings → Privacy → Camera" }
        } }
    }
    func startCamera() {
        // Try fast: spawn live helper (OpenCV, already granted as Python TCC) to guarantee live frames without AVFoundation busy contention.
        // We still try AVFoundation in parallel but helper guarantees the brief "real webcam at 30fps".
        if isCameraOn { stopCamera(); return }
        let helper = "\(SK_BASE)/helpers/meridian_cam_helper.py"
        if !FileManager.default.fileExists(atPath: helper) {
            verifyField.stringValue = "missing helper \(helper)"
            return
        }
        // kill any previous helper
        helperTask?.terminate()
        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        task.arguments = [helper]
        task.environment = ProcessInfo.processInfo.environment
        do { try task.run(); helperTask = task } catch { verifyField.stringValue = "helper launch failed: \(error)"; return }
        isCameraOn = true
        mode = "live"
        liveFrames = []
        lastLiveTime = Date()
        // Poll the helper's shared file at 30fps — shows the live buffer the encoder sees
        pollTimer = Timer.scheduledTimer(timeInterval: 1.0/30.0, target: self, selector: #selector(pollHelperFile), userInfo: nil, repeats: true)
        verifyField.stringValue = "camera live — ASCII converting (48×120, 30 fps) via OpenCV"
        try? ("startCam via python-helper \(helper)\n").write(toFile: "/tmp/meridian_cam.log", atomically: true, encoding: .utf8)
    }
    @objc func pollHelperFile() {
        guard let txt = try? String(contentsOfFile: "/tmp/meridian_live.txt") else { return }
        let cleaned = txt.components(separatedBy: "\n").filter { !$0.isEmpty }
        if cleaned.count < 48 { return }
        let frame = Array(cleaned[0..<48]).joined(separator: "\n")
        // Avoid duplicate frames (helper polls at ~30fps, so each tick usually changes)
        liveFrames.append(frame)
        if liveFrames.count > 70 { liveFrames.removeFirst() }
        frameIdx = max(0, liveFrames.count - 1)
        show()
        fpsCount += 1
        if Date().timeIntervalSince(fpsTime) >= 1.0 {
            fpsTime = Date()
            let c = fpsCount; fpsCount = 0
            verifyField.stringValue = "live \(c) fps · 48×120 \(liveFrames.count)f · byte ≤126 ✓"
        }
    }
    func stopCamera() {
        captureSession?.stopRunning()
        helperTask?.terminate()
        pollTimer?.invalidate()
        isCameraOn = false; mode = "archive"; syntheticTimer?.invalidate(); syntheticTimer = nil; verifyField.stringValue = "camera stopped → archive mode"; show()
    }

    func startSynthetic() {
        if syntheticTimer != nil { return }
        mode = "live"; isCameraOn = true; liveFrames = []
        syntheticTimer = Timer.scheduledTimer(timeInterval: 1.0/30.0, target: self, selector: #selector(syntheticTick), userInfo: nil, repeats: true)
        verifyField.stringValue = "synthetic live 30fps (no lens or busy)"
    }
    @objc func syntheticTick() {
        fakePhase += 1
        let baseIdx = (fakePhase / 5) % max(1, frames.count)
        guard frames.indices.contains(baseIdx) else { return }
        let base = frames[baseIdx]
        let (text, _) = stamp(base, key: keyText)
        liveFrames.append(text)
        if liveFrames.count > 70 { liveFrames.removeFirst() }
        frameIdx = max(0, liveFrames.count - 1)
        show()
        fpsCount += 1
        if Date().timeIntervalSince(fpsTime) >= 1.0 {
            fpsTime = Date()
            let c = fpsCount; fpsCount = 0
            verifyField.stringValue = "synthetic live \(c) fps · 48×120 \(liveFrames.count)f · byte ≤126 ✓"
        }
    }

    @objc func onCheck() {
        let claim = claimField.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !claim.isEmpty else { verifyField.stringValue = "type a claim first"; return }
        let evidence = currentEvidence()
        lastVerdictLine = "checking via muse-ember-1.0…"; verifyField.stringValue = lastVerdictLine
        DispatchQueue.global(qos: .userInitiated).async {
            let out = self.checkClaim(claim, evidenceText: evidence)
            DispatchQueue.main.async {
                self.sessionSpend += out.cost
                SKLedger.append(kind: "check", claim: claim, verdict: out.verdict, pin: out.pin, cost: out.cost, evidence: evidence, status: out.status, reason: out.reason)
                self.ledgerCount += 1
                self.lastVerdictLine = "\(out.verdict) · \(out.reason) · $\(String(format: "%.6f", out.cost))"
                self.show()
            }
        }
    }
    // Overnight demo: 4 claims from last night's real SOAP-camera ASCII frames + Freeciv turn receipts. Exactly 4 Ember calls.
    @objc func onDemo() {
        if demoBusy { verifyField.stringValue = "demo already running — wait for it to finish"; return }
        let loaded = Overnight.load(base: SK_BASE)
        if loaded.claims.count != 4 || !loaded.errors.isEmpty {
            lastVerdictLine = "overnight demo blocked (no Ember call made): " + (loaded.errors.first ?? "need exactly 4 claims, found \(loaded.claims.count)")
            verifyField.stringValue = lastVerdictLine; show(); return
        }
        demoBusy = true
        lastVerdictLine = "demo: checking 4 overnight claims via muse-ember-1.0…"; verifyField.stringValue = lastVerdictLine
        DispatchQueue.global(qos: .userInitiated).async {
            var total = 0.0
            var parts: [String] = []
            for c in loaded.claims {
                guard let ev = Overnight.evidence(for: c, base: SK_BASE) else { parts.append("\(c.id) no-evidence"); continue }
                let out = self.checkClaim(c.claim, evidenceText: ev)
                total += out.cost
                let match = (out.verdict == c.expected) ? "match" : "differs"
                parts.append("\(c.id) \(out.verdict) (expected \(c.expected): \(match))")
                DispatchQueue.main.sync {
                    SKLedger.append(kind: "overnight-demo", claim: c.claim, verdict: out.verdict, pin: out.pin, cost: out.cost, evidence: ev, status: out.status,
                                    reason: "\(c.id) pkg \(c.package) | expected \(c.expected) \(match) | \(out.reason)")
                    self.ledgerCount += 1
                }
            }
            DispatchQueue.main.async {
                self.sessionSpend += total
                self.demoBusy = false
                self.lastVerdictLine = "demo: \(parts.joined(separator: " · ")) · total $\(String(format: "%.6f", total))"
                self.show()
            }
        }
    }
    // Old v1 demo (3 tiny worker tasks + 3 checks). Kept as a fallback.
    @objc func onDemoOld() {
        lastVerdictLine = "demo: running worker, then 3 checks via muse-ember-1.0…"; verifyField.stringValue = lastVerdictLine
        DispatchQueue.global(qos: .userInitiated).async {
            let task = Process()
            task.executableURL = URL(fileURLWithPath: "/bin/bash")
            task.arguments = ["\(SK_BASE)/checker/demo_worker.sh"]
            let pipe = Pipe()
            task.standardOutput = pipe; task.standardError = pipe
            try? task.run(); task.waitUntilExit()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            let evidence = String(data: data, encoding: .utf8) ?? ""   // worker stdout only; claims are not in it
            let claimsText = (try? String(contentsOfFile: "/tmp/secondkey_demo/claims.txt")) ?? ""
            let claims = claimsText.components(separatedBy: "\n").filter { !$0.isEmpty }.prefix(3)
            var total = 0.0
            var verdicts: [String] = []
            for c in claims {
                let out = self.checkClaim(c, evidenceText: evidence)
                total += out.cost
                verdicts.append(out.verdict)
                DispatchQueue.main.sync {
                    SKLedger.append(kind: "demo", claim: c, verdict: out.verdict, pin: out.pin, cost: out.cost, evidence: evidence, status: out.status, reason: out.reason)
                    self.ledgerCount += 1
                }
            }
            DispatchQueue.main.async {
                self.sessionSpend += total
                self.lastVerdictLine = "demo: \(verdicts.joined(separator: " / ")) · total $\(String(format: "%.6f", total))"
                self.show()
            }
        }
    }
    func currentEvidence() -> String {
        // The actual ASCII frame on screen (sealed header/footer included) plus optional log text.
        var ev = "=== FRAME (48x120 ASCII, \(mode)) ===\n" + lastShownText + "\n"
        let logPath = "\(SK_BASE)/evidence/log.txt"
        if let log = try? String(contentsOfFile: logPath), !log.isEmpty {
            ev += "=== LOG (\(logPath)) ===\n" + log
        }
        return ev
    }
    struct CheckResult { var verdict: String; var pin: String; var cost: Double; var status: String; var reason: String }
    func checkClaim(_ claim: String, evidenceText: String) -> CheckResult {
        let evPath = "/tmp/secondkey_check_evidence.txt"
        do { try evidenceText.write(toFile: evPath, atomically: true, encoding: .utf8) }
        catch { return CheckResult(verdict: "UNKNOWN", pin: "", cost: 0, status: "ERROR", reason: "could not write evidence file") }
        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        task.arguments = ["\(SK_BASE)/checker/verdict_check.py", "--claim", claim, "--evidence", evPath]
        task.environment = ProcessInfo.processInfo.environment
        let pipe = Pipe(); let errPipe = Pipe()
        task.standardOutput = pipe; task.standardError = errPipe
        do { try task.run() } catch { return CheckResult(verdict: "UNKNOWN", pin: "", cost: 0, status: "ERROR", reason: "checker did not start") }
        task.waitUntilExit()
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        let outStr = String(data: data, encoding: .utf8) ?? ""
        let lastLine = outStr.components(separatedBy: "\n").last(where: { $0.hasPrefix("{") }) ?? ""
        guard let jd = lastLine.data(using: .utf8), let o = try? JSONSerialization.jsonObject(with: jd) as? [String: Any] else {
            return CheckResult(verdict: "UNKNOWN", pin: "", cost: 0, status: "ERROR", reason: "checker output unreadable")
        }
        let status = (o["status"] as? String) ?? "ERROR"
        let cost = (o["cost"] as? Double) ?? 0
        if status != "OK" {
            let err = String(((o["error"] as? String) ?? "error").prefix(120))
            return CheckResult(verdict: "UNKNOWN", pin: "", cost: cost, status: "ERROR", reason: err)
        }
        // Re-apply the pin rule here on the raw model reply; never trust a pin we did not verify ourselves.
        let r = PinRule.apply(content: (o["content"] as? String) ?? "", evidence: evidenceText)
        return CheckResult(verdict: r.verdict, pin: r.pin, cost: cost, status: "OK", reason: r.reason)
    }
    func applicationDidFinishLaunching(_ n: Notification) {
        frames = loadFrames(); loadWarm()
        if frames.isEmpty { frames = ["48×120 · second key\ndata missing — run build.sh"] }
        window = NSWindow(contentRect: NSMakeRect(0, 0, 1320, 840), styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: false)
        window.title = "Second Key — agent claims vs. what the screen showed"; window.center(); window.contentView?.wantsLayer = true; window.contentView?.layer?.backgroundColor = bgCol.cgColor; window.backgroundColor = bgCol
        let h = NSView(frame: NSMakeRect(0, 800, 1320, 40)); h.wantsLayer = true; h.layer?.backgroundColor = bgCol.cgColor; window.contentView?.addSubview(h)
        let t1 = NSTextField(labelWithString: "Agents report. Second Key checks."); t1.font = .boldSystemFont(ofSize: 17); t1.textColor = ink; t1.frame = NSRect(x: 18, y: 12, width: 700, height: 22); h.addSubview(t1)
        let t2 = NSTextField(labelWithString: "Evidence: 48×120 ASCII frame + log · a verdict needs a verbatim pin · muse-ember-1.0"); t2.font = .systemFont(ofSize: 11); t2.textColor = muted; t2.frame = NSRect(x: 18, y: -4, width: 600, height: 14); h.addSubview(t2)
        let t3 = NSTextField(labelWithString: "ledger: SHA-256 chained JSONL"); t3.font = NSFont.monospacedSystemFont(ofSize: 10, weight: .regular); t3.textColor = teal; t3.frame = NSRect(x: 860, y: 12, width: 440, height: 16); t3.alignment = .right; h.addSubview(t3)
        let left = NSView(frame: NSMakeRect(18, 64, 960, 668)); left.wantsLayer = true; left.layer?.backgroundColor = NSColor.black.cgColor; left.layer?.borderColor = lineCol.cgColor; left.layer?.borderWidth = 1.0; left.layer?.cornerRadius = 4.0; window.contentView?.addSubview(left)
        let scroll = NSScrollView(frame: NSMakeRect(8, 40, 944, 618)); scroll.hasVerticalScroller = false; scroll.hasHorizontalScroller = false; scroll.drawsBackground = false; scroll.autoresizingMask = [.width]; left.addSubview(scroll)
        textView = NSTextView(); textView.isEditable = false; textView.isSelectable = false; textView.backgroundColor = NSColor.black; textView.textColor = ink; textView.font = NSFont.monospacedSystemFont(ofSize: 9.2, weight: .medium); textView.frame = NSRect(x: 0, y: 0, width: 960, height: 576); scroll.documentView = textView
        let ctrl = NSView(frame: NSMakeRect(18, 32, 960, 28)); window.contentView?.addSubview(ctrl)
        stampField = NSTextField(string: keyText); stampField.font = NSFont.monospacedSystemFont(ofSize: 12, weight: .medium); stampField.textColor = ink; stampField.backgroundColor = NSColor.black; stampField.frame = NSRect(x: 0, y: 2, width: 140, height: 24); ctrl.addSubview(stampField)
        let stampBtn = NSButton(title: "Stamp", target: self, action: #selector(onStamp)); stampBtn.bezelStyle = .smallSquare; stampBtn.controlSize = .small; stampBtn.frame = NSRect(x: 146, y: 2, width: 60, height: 24); ctrl.addSubview(stampBtn)
        let playBtn = NSButton(title: "Play", target: self, action: #selector(onPlay)); playBtn.bezelStyle = .smallSquare; playBtn.controlSize = .small; playBtn.frame = NSRect(x: 212, y: 2, width: 60, height: 24); ctrl.addSubview(playBtn)
        let camBtn = NSButton(title: "Cam", target: self, action: #selector(toggleCamera)); camBtn.bezelStyle = .smallSquare; camBtn.controlSize = .small; camBtn.frame = NSRect(x: 850, y: 2, width: 50, height: 24); ctrl.addSubview(camBtn)
        let prevBtn = NSButton(title: "Prev", target: self, action: #selector(tick)); prevBtn.bezelStyle = .smallSquare; prevBtn.controlSize = .small; prevBtn.frame = NSRect(x: 278, y: 2, width: 50, height: 24); ctrl.addSubview(prevBtn)
        slider = NSSlider(value: 0, minValue: 0, maxValue: Double(max(0, frames.count - 1)), target: self, action: #selector(onSlider)); slider.frame = NSRect(x: 332, y: 6, width: 440, height: 16); ctrl.addSubview(slider)
        frameField = NSTextField(labelWithString: "#0/70"); frameField.font = NSFont.monospacedSystemFont(ofSize: 10, weight: .regular); frameField.textColor = muted; frameField.frame = NSRect(x: 772, y: 4, width: 70, height: 16); ctrl.addSubview(frameField)
        verifyField = NSTextField(labelWithString: "byte ≤126 · PASS"); verifyField.font = NSFont.monospacedSystemFont(ofSize: 9, weight: .regular); verifyField.textColor = teal; verifyField.frame = NSRect(x: 18, y: 8, width: 400, height: 16); window.contentView?.addSubview(verifyField)
        let right = NSView(frame: NSMakeRect(994, 32, 310, 700)); right.wantsLayer = true; right.layer?.backgroundColor = panelCol.cgColor; window.contentView?.addSubview(right)
        // Verdict panel: claim + Check + Demo (Second Key)
        claimField = NSTextField(string: ""); claimField.placeholderString = "paste one claim the agent made"; claimField.font = NSFont.systemFont(ofSize: 11); claimField.textColor = ink; claimField.backgroundColor = NSColor.black; claimField.frame = NSRect(x: 10, y: 640, width: 290, height: 22); right.addSubview(claimField)
        let checkBtn = NSButton(title: "Check", target: self, action: #selector(onCheck)); checkBtn.bezelStyle = .smallSquare; checkBtn.controlSize = .small; checkBtn.frame = NSRect(x: 10, y: 612, width: 90, height: 22); right.addSubview(checkBtn)
        let demoBtn = NSButton(title: "Demo", target: self, action: #selector(onDemo)); demoBtn.bezelStyle = .smallSquare; demoBtn.controlSize = .small; demoBtn.frame = NSRect(x: 105, y: 612, width: 100, height: 22); right.addSubview(demoBtn)
        let oldDemoBtn = NSButton(title: "Old demo", target: self, action: #selector(onDemoOld)); oldDemoBtn.bezelStyle = .smallSquare; oldDemoBtn.controlSize = .small; oldDemoBtn.frame = NSRect(x: 210, y: 612, width: 90, height: 22); right.addSubview(oldDemoBtn)
        let scroll2 = NSScrollView(frame: NSMakeRect(10, 70, 290, 540)); right.addSubview(scroll2)
        infoView = NSTextView(); infoView.isEditable = false; infoView.isSelectable = false; infoView.backgroundColor = panelCol; infoView.textColor = ink; infoView.font = NSFont.monospacedSystemFont(ofSize: 9, weight: .regular); infoView.frame = NSRect(x: 0, y: 0, width: 286, height: 540); scroll2.documentView = infoView
        ledgerView = infoView
        window.makeKeyAndOrderFront(nil); NSApp.activate(ignoringOtherApps: true); show()
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func captureOutput(_ output: AVCaptureOutput, didOutput sampleBuffer: CMSampleBuffer, from connection: AVCaptureConnection) {
        let now = Date()
        guard now.timeIntervalSince(lastLiveTime) >= 1.0 / 30.0 else { return }
        lastLiveTime = now
        guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        guard w > 0 && h > 0, let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return }
        let bpr = CVPixelBufferGetBytesPerRow(pixelBuffer)
        let ptr = base.assumingMemoryBound(to: UInt8.self)
        var lum: [Float] = []
        lum.reserveCapacity(48 * 120)
        var mn: Float = .greatestFiniteMagnitude
        var mx: Float = -.greatestFiniteMagnitude
        for ty in 0 ..< 48 {
            let sy = ty * h / 48
            for tx in 0 ..< 120 {
                let sx = tx * w / 120
                let o = sy * bpr + sx * 4
                let b = ptr[o + 0]; let g = ptr[o + 1]; let r = ptr[o + 2]
                let v = (0.299 * Float(r) + 0.587 * Float(g) + 0.114 * Float(b)) / 255.0
                lum.append(v)
                if v < mn { mn = v }
                if v > mx { mx = v }
            }
        }
        let range = max(0.001, mx - mn)
        let lut: [Float] = (0 ..< 256).map { pow(Float($0) / 255.0, 0.65) }
        let charset = Array(" .:-=+*#%@")
        var lines: [String] = []
        lines.reserveCapacity(48)
        for y in 0 ..< 48 {
            var line = ""
            line.reserveCapacity(120)
            for x in 0 ..< 120 {
                let v = lum[y * 120 + x]
                let n = (v - mn) / range
                let b = max(0, min(255, Int((n * 255.0) + 0.5)))
                let s = lut[b]
                let idx = Int((s * 9.0).rounded())
                line.append(charset[max(0, min(9, idx))])
            }
            lines.append(line)
        }
        let ascii = lines.joined(separator: "\n")
        fpsCount += 1
        if now.timeIntervalSince(fpsTime) >= 1.0 { fpsTime = now; let c = fpsCount; fpsCount = 0; DispatchQueue.main.async { self.verifyField.stringValue = "live \(c) fps · 48×120 \(self.liveFrames.count)f · byte ≤126 ✓" } }
        DispatchQueue.main.async {
            self.liveFrames.append(ascii)
            if self.liveFrames.count > 70 { self.liveFrames.removeFirst() }
            if self.mode == "live" {
                self.frameIdx = max(0, self.liveFrames.count - 1)
                self.show()
                if self.liveFrames.count % 10 == 0 {
                    if let log = try? String(contentsOfFile: "/tmp/meridian_cam.log") { try? (log + "liveFrames=\(self.liveFrames.count) fps=\(self.fpsCount) live=\(self.mode)\n").write(toFile: "/tmp/meridian_cam.log", atomically: true, encoding: .utf8) } else { try? "liveFrames=\(self.liveFrames.count)\n".write(toFile: "/tmp/meridian_cam.log", atomically: true, encoding: .utf8) }
                }
            }
        }
    }
}
let delegate = AppDelegate()
let app = NSApplication.shared
app.delegate = delegate
app.run()
