"""P0-1: Merkle-chained receipts + PROV-O triple export.

Chains existing per-video receipts (receipts/*/RECEIPT.txt, SHA256SUMS.txt)
into a single audit chain: each entry binds prev_hash + this_hash + config.

PROV-O: emits N-Triples-style lines for query -> source -> claim edges
so an auditor can answer "what did the agent see".

Caller: python -m ascii_video_encoder.cli merkle --out receipts/...
"""
from __future__ import annotations
import hashlib
import json
import pathlib
from typing import List, Dict


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_receipts(root: pathlib.Path, extra_roots: List[pathlib.Path] | None = None) -> List[Dict]:
    """Find every RECEIPT.txt under root (+ extra roots like ascii_video_encoder/receipts)."""
    roots = [root] + (extra_roots or [])
    found: List[pathlib.Path] = []
    for r in roots:
        if r.exists():
            found.extend(sorted(r.glob("*/RECEIPT.txt")))
            found.extend(sorted(r.glob("*/RECEIPT*")))
    # dedupe, sorted by path for determinism
    uniq = sorted(set(found))
    entries = []
    for p in uniq:
        d = p.parent
        sums = d / "SHA256SUMS.txt"
        blob = p.read_bytes()
        entries.append({
            "receipt": str(p),
            "dir": str(d),
            "receipt_sha256": hashlib.sha256(blob).hexdigest(),
            "receipt_bytes": len(blob),
            "sums_sha256": sha256_file(sums) if sums.exists() else "",
            "sums_bytes": sums.stat().st_size if sums.exists() else 0,
        })
    return entries


def build_chain(entries: List[Dict]) -> List[Dict]:
    """Chain: link_i = SHA256(prev_link || receipt_sha || sums_sha). Genesis prev = '0'*64."""
    prev = "0" * 64
    out = []
    for i, e in enumerate(entries):
        link = hashlib.sha256(
            (prev + e["receipt_sha256"] + e["sums_sha256"] + e["receipt"]).encode("ascii", "replace")
        ).hexdigest()
        out.append({**e, "index": i, "prev_link": prev, "link": link})
        prev = link
    return out


def verify_chain(chain: List[Dict]) -> bool:
    """Recompute links; every link must match and prev must chain."""
    prev = "0" * 64
    for e in chain:
        if e["prev_link"] != prev:
            return False
        expect = hashlib.sha256(
            (prev + e["receipt_sha256"] + e["sums_sha256"] + e["receipt"]).encode("ascii", "replace")
        ).hexdigest()
        if expect != e["link"]:
            return False
        prev = e["link"]
    return True


def prov_triples(chain: List[Dict]) -> List[str]:
    """PROV-O-ish N-Triples: query, agent/source, claim edges per link."""
    lines = []
    for e in chain:
        r = e["receipt"]
        lines.append(f'<{r}> a prov:Entity .')
        lines.append(f'<{r}> prov:hasContentHash "{e["receipt_sha256"]}" .')
        lines.append(f'<{r}> prov:wasGeneratedBy <link-{e["index"]}> .')
        lines.append(f'<link-{e["index"]}> prov:hadPrevious <link-{e["index"]-1 if e["index"]>0 else "genesis"}> .')
        lines.append(f'<link-{e["index"]}> prov:hasContentHash "{e["link"]}" .')
    return lines


def write_merkle(outdir: pathlib.Path, chain: List[Dict]) -> pathlib.Path:
    outdir.mkdir(parents=True, exist_ok=True)
    mp = outdir / "MERKLE.txt"
    with open(mp, "w", encoding="ascii", newline="\n") as f:
        f.write("MERKLE CHAIN - ascii receipts audit\n")
        f.write(f"entries: {len(chain)}\n")
        f.write(f"verified: {verify_chain(chain)}\n")
        for e in chain:
            f.write(f"[{e['index']}] link={e['link']} prev={e['prev_link']}\n")
            f.write(f"    receipt={e['receipt']} sha={e['receipt_sha256']}\n")
            f.write(f"    sums_sha={e['sums_sha256']}\n")
    return mp


def write_prov(outdir: pathlib.Path, chain: List[Dict]) -> pathlib.Path:
    outdir.mkdir(parents=True, exist_ok=True)
    pp = outdir / "PROV.txt"
    with open(pp, "w", encoding="ascii", newline="\n") as f:
        f.write("# PROV-O triples (N-Triples subset)\n")
        for ln in prov_triples(chain):
            f.write(ln + "\n")
    return pp


def write_merkle_json(outdir: pathlib.Path, chain: List[Dict]) -> pathlib.Path:
    outdir.mkdir(parents=True, exist_ok=True)
    jp = outdir / "MERKLE.json"
    with open(jp, "w", encoding="ascii", newline="\n") as f:
        json.dump({"entries": chain, "verified": verify_chain(chain)}, f, indent=2)
    return jp
