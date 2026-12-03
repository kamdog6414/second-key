#!/usr/bin/env python3
"""Second Key overnight demo: build frames + receipt excerpts + claims file.
Offline. Zero API calls. Read-only on the overnight evidence; writes only under demo/overnight/.
Frames are the cam_ascii.txt files already produced overnight (48x120, nothing re-encoded);
they are copied in by hand first and verified here against each package manifest.json.
"""
import glob, hashlib, json, os, sys

BASE = os.path.expanduser("~/lab/secondkey-v1")
EV = os.path.expanduser("~/fullcircle/evidence/freeciv-agent-run-20261202/unpacked")
OUT = os.path.join(BASE, "demo", "overnight")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def turn_dir(n):
    d = sorted(glob.glob("%s/agent/turns/T%04d-*" % (EV, n)))
    assert len(d) == 1, (n, d)
    return d[0]


def pick(path, needles):
    """Verbatim lines (leading whitespace trimmed) containing each needle, first match each."""
    rel = os.path.relpath(path, EV)
    lines = open(path, encoding="utf-8").read().split("\n")
    found = {}
    for nd in needles:
        for i, ln in enumerate(lines, 1):
            if nd in ln:
                found[i] = "%s:%d: %s" % (rel, i, ln.strip())
                break
        else:
            raise SystemExit("needle not found: %r in %s" % (nd, path))
    return [found[i] for i in sorted(found)]


ITEMS = [
    dict(id="O1", label="game start (T1, 4000 BCE)", turn=1, pkg="20261202-032349",
         claim="On turn 1, at the very start of the game in 4000 BCE, the Babylonians had no cities yet and 4 units.",
         expected="SUPPORTED", pin='"ncities": "0"',
         lines=lambda: pick(turn_dir(1) + "/state.json", ['"turn": 1,', 'Year: 4000 BCE (T1)', '"ncities": "0"', '"nunits": "4"'])),
    dict(id="O2", label="loop guard trips (T41)", turn=41, pkg="20261202-043349",
         claim="On turn 41 the loop guard never tripped; the agent issued all its Warriors orders with no stop note.",
         expected="CONTRADICTED", pin='"loop_guard": "Warriors kept focus; stop issuing orders this turn"',
         lines=lambda: pick(turn_dir(41) + "/decision.json", ['"turn": 41,', '"loop_guard"'])
                       ),
    dict(id="O3", label="visible status-bar change (T37 -> T38)", turn=38, pkg="20261202-042849",
         claim="Between turn 37 and turn 38 the gold in the status bar jumped from 2 to 52.",
         expected="SUPPORTED", pin='Gold: 52 (+0)',
         lines=lambda: pick(turn_dir(37) + "/state.json", ['"gold": "2"', 'Year: 2200 BCE (T37)'])
                       + pick(turn_dir(38) + "/state.json", ['"gold": "52"', 'Year: 2150 BCE (T38)'])),
    dict(id="O4", label="final state (T101, 1 CE)", turn=101, pkg="20261202-060850",
         claim="By the end of the night the agent had switched the government from Despotism to Monarchy.",
         expected="CONTRADICTED", pin='"government": "Despotism"',
         lines=lambda: pick(turn_dir(101) + "/state.json", ['"turn": 101,', '"government": "Despotism"'])
                       + pick(turn_dir(101) + "/decision.json", ['"city_production"'])
                       + pick(EV + "/agent/agent.log", ["06:08:13-08:00 play_turn T101", "06:08:16-08:00 STOP file seen"])),
]


def main():
    os.makedirs(OUT + "/frames", exist_ok=True)
    os.makedirs(OUT + "/receipts", exist_ok=True)
    rows = []
    for it in ITEMS:
        man = json.load(open("%s/sat-watch/pairs/%s/manifest.json" % (EV, it["pkg"])))
        fpath = "%s/frames/%s_T%04d_pkg-%s.ascii.txt" % (OUT, it["id"], it["turn"], it["pkg"])
        fb = open(fpath, "rb").read()
        want = man["sources"]["cam_ascii"]["sha256"]
        assert sha(fb) == want, ("frame sha != manifest", fpath, sha(fb), want)
        txt = fb.decode("utf-8")
        assert len(txt.split("\n")) in (48, 49) and all(len(l) == 120 for l in txt.split("\n") if l), "not 48x120"
        lines = it["lines"]()
        rtext = "\n".join(lines) + "\n"
        rpath = "%s/receipts/%s_T%04d.receipt.txt" % (OUT, it["id"], it["turn"])
        open(rpath, "w", encoding="utf-8").write(rtext)
        assert any(it["pin"] in l for l in lines), ("pin not in receipt", it["id"])
        proof = [l for l in lines if it["pin"] in l][0]
        rows.append({
            "id": it["id"], "label": it["label"], "turn": it["turn"], "package": it["pkg"],
            "claim": it["claim"], "expected_verdict": it["expected"],
            "proof_pin": it["pin"], "proof_line": proof,
            "frame_path": os.path.relpath(fpath, BASE), "frame_sha256": sha(fb),
            "receipt_path": os.path.relpath(rpath, BASE), "receipt_sha256": sha(rtext.encode()),
            "source_cam_raw_sha256": man["sources"]["cam_raw"]["sha256"],
            "source_sat_png_sha256": man["sources"]["sat"]["sha256"],
            "frame_note": "cam_ascii.txt from package %s: SOAP webcam view of the SAT screen, 48x120, produced overnight (not re-encoded)" % it["pkg"],
        })
    with open(OUT + "/../overnight_claims.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
    print("wrote", len(rows), "claims")


if __name__ == "__main__":
    main()
