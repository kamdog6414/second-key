"""Adapter: turn last 4 turns + ascii_forge tool into ascii video sequence.

Last 4 turns history (from receipts):
 1. cathedral v1 rainbow (cathedral.txt 140x56) - generator cathedral_generator_v1.py.bak
 2. cathedral v2 refined gothic (cathedral_generator.py)
 3. cathedral_angular (cathedral_angular_generator.py)
 4. vault + ascii_forge.py tool (vault_generator.py + ascii_forge.py)

This adapter loads those TXT grids and RECEIPT.txt streams into a unified
temporal ascii video: each source becomes a contiguous scene with morphing
via numeric interpolation between frames, so the video literally encodes
the history.
"""
from __future__ import annotations
import pathlib
import re
from typing import List, Tuple

from .ascii_codec import ASCIICodec, CHARSET_DENSITY, CHARSET_EXTENDED

# --- P2-1 adaptive ramp (QP analog) + STTF GOP compression ---
def choose_ramp(label: str) -> str:
    """Cathedral/vault scenes get the 20-char extended ramp (QP-fine);
    forge-tool / summary get the 10-char fast ramp (QP-coarse)."""
    low = label.lower()
    if "cathedral" in low or "vault" in low:
        return CHARSET_EXTENDED
    return CHARSET_DENSITY


def ramp_bits(ramp: str) -> int:
    """Bits/char at fixed-length coding: ceil(log2(len(ramp)))."""
    import math as _math
    return int(_math.ceil(_math.log2(len(ramp)))) if len(ramp) > 1 else 1


def bitrate_report(frames: List[str], labels: List[str], ramp_fn=choose_ramp) -> dict:
    """Per-frame bitrate (chars x bits) + totals, grouped by ramp and by scene."""
    by_ramp: dict = {}
    by_scene: dict = {}
    total_bits = 0
    for f, lb in zip(frames, labels):
        ramp = ramp_fn(lb)
        b = len(f.replace("\n", "")) * ramp_bits(ramp)
        total_bits += b
        by_ramp.setdefault(f"ramp{len(ramp)}", {"frames": 0, "bits": 0})
        by_ramp[f"ramp{len(ramp)}"]["frames"] += 1
        by_ramp[f"ramp{len(ramp)}"]["bits"] += b
        # per-scene QP: morph labels carry transition; group under source scene
        scene = lb[6:].split("->")[0] if lb.startswith("morph ") else lb
        by_scene.setdefault(scene, {"frames": 0, "bits": 0, "ramp": f"ramp{len(ramp)}"})
        by_scene[scene]["frames"] += 1
        by_scene[scene]["bits"] += b
    n = len(frames) or 1
    return {
        "frames": len(frames),
        "total_bits": total_bits,
        "bits_per_frame": round(total_bits / n, 1),
        "by_ramp": by_ramp,
        "by_scene": by_scene,
        "note": "fixed-length bits/char; extended=5b (20), fast=4b (10); cathedral/vault=QP-fine(20), forge/summary=QP-coarse(10)",
    }


def sttf_summary(labels: List[str]) -> dict:
    """STTF GOP classification: I-frames (holds+summary) vs P-frames (morph lerp)."""
    i_frames = [i for i, lb in enumerate(labels) if not lb.startswith("morph ")]
    p_frames = [i for i, lb in enumerate(labels) if lb.startswith("morph ")]
    n = len(labels) or 1
    return {
        "total": len(labels),
        "i_frames": len(i_frames),
        "p_frames": len(p_frames),
        "i_indices": i_frames,
        "compression_ratio": round(len(i_frames) / n, 4),
        "note": "P-frames linearly interpolated from I neighbors; CNN runs on I-frames only",
    }

def load_txt_grid(path: str, codec: ASCIICodec) -> str:
    """Load a cathedral-style .txt file and extract the HxW grid block.
    Cathedral files have 3 header lines + blank + ROWS grid + blank + END line.
    We detect grid lines as those with len == codec.width or max length.
    If file is RECEIPT.txt style (variable length), we tile/truncate to fill HxW.
    """
    data = open(path, "r", encoding="ascii", errors="ignore").read()
    lines = data.splitlines()
    # try to find grid block: lines with consistent long length
    # Cathedral grids are exactly COLS length for ROWS lines
    # Find longest run of lines with same len >= 50
    best = []
    cur = []
    for ln in lines:
        if len(ln) >= 40:
            if cur and len(ln) != len(cur[0]):
                # length changed, could be header
                pass
            cur.append(ln)
        else:
            if len(cur) >= 10:
                best = cur[:] if len(cur) > len(best) else best
            cur = []
    if len(cur) >= 10:
        best = cur if len(cur) > len(best) else best
    if best and len(best) >= 5:
        # clamp to codec HxW (tile if smaller)
        # Use first codec.height lines (center crop if larger)
        if len(best) >= codec.height:
            start = (len(best) - codec.height)//2
            grid_lines = best[start:start+codec.height]
        else:
            # tile vertically
            grid_lines = (best * ((codec.height // len(best)) + 1))[:codec.height]
        # each line clamp to codec.width
        out_lines = []
        for ln in grid_lines:
            # pad/truncate
            if len(ln) > codec.width:
                # center crop
                s = (len(ln) - codec.width)//2
                out_lines.append(ln[s:s+codec.width])
            elif len(ln) < codec.width:
                out_lines.append(ln + " "*(codec.width - len(ln)))
            else:
                out_lines.append(ln)
        return "\n".join(out_lines)
    else:
        # fallback: take raw text and pack into HxW by wrapping
        # Remove empty?
        raw = data.replace("\n", "")
        # wrap
        wrapped = []
        for i in range(codec.height):
            chunk = raw[i*codec.width:(i+1)*codec.width]
            if len(chunk) < codec.width:
                chunk = chunk + " "*(codec.width - len(chunk))
            wrapped.append(chunk[:codec.width])
            if len(raw) <= i*codec.width:
                break
        # pad if less
        while len(wrapped) < codec.height:
            wrapped.append(" "*codec.width)
        return "\n".join(wrapped[:codec.height])

def load_receipt_text_as_grid(path: str, codec: ASCIICodec) -> str:
    """Receipt txt -> ascii grid by using its text as art (hash fill)."""
    text = open(path, "r", encoding="ascii", errors="ignore").read()
    # simple: use its bytes to derive density via hash, but we also want literal text visible?
    # For video purpose, we overlay text lines as literal ascii (readable) at top, fill rest with hash pattern
    # We'll produce grid where top 10 rows are literal wrapped receipt text, rest is hashed pattern using text hash
    lines = text.splitlines()
    grid = [" "*codec.width for _ in range(codec.height)]
    # overlay first 10 lines wrap
    y = 0
    for ln in lines[:20]:
        # truncate
        grid[y] = ln[:codec.width].ljust(codec.width)
        y += 1
        if y >= codec.height:
            break
    # if still empty space below, fill with cathedral-like pattern via hash
    if y < codec.height:
        # hash fill remaining
        h = 2166136261
        for b in text.encode("ascii", "ignore")[:2000]:
            h ^= b
            h = (h * 16777619) & 0xFFFFFFFF
            # map to charset
        # fill rest with chars based on h mixing
        charset = CHARSET_DENSITY
        for r in range(y, codec.height):
            row = []
            for c in range(codec.width):
                # pseudo density from sin + hash
                import math
                v = 0.5 + 0.5*math.sin((r*0.3 + c*0.05 + (h%100)/10.0))
                idx = int(v * (len(charset)-1))
                row.append(charset[idx])
            grid[r] = "".join(row)
    return "\n".join(grid)

def morph_frames(frame_a: str, frame_b: str, codec: ASCIICodec, steps: int = 8) -> List[str]:
    """Linear interpolate float grids between two frames."""
    mat_a = codec.frame_to_matrix(frame_a)
    mat_b = codec.frame_to_matrix(frame_b)
    out = []
    for s in range(steps):
        alpha = (s+1)/(steps+1)  # 0<alpha<1, exclude endpoints themselves (they are separate)
        mat = [[0.0]*codec.width for _ in range(codec.height)]
        for r in range(codec.height):
            for c in range(codec.width):
                mat[r][c] = (1-alpha)*mat_a[r][c] + alpha*mat_b[r][c]
        out.append(codec.matrix_to_frame_str(mat))
    return out

class ForgeAdapter:
    """Build ordered video from the 4-turn history + receipts."""

    # Source mapping: turn -> file discovery
    SOURCES = [
        ("turn-1-cathedral-v1-rainbow", "cathedral.txt", "receipts/cathedral-second-key/RECEIPT.txt"),
        ("turn-2-cathedral-refined", "cathedral.txt", "receipts/cathedral-refined-20261201-154229Z/RECEIPT.txt"),
        ("turn-3-cathedral-angular", "cathedral_angular.txt", "receipts/cathedral-angular-refined-20261201-154226Z/RECEIPT.txt"),
        ("turn-4-vault-and-forge-tool", "vault.txt", "receipts/vault-20261201-154229Z/RECEIPT.txt"),
        ("forge-tool-ascii_forge.py", "ascii_forge.py", "ascii_forge.py"),
    ]

    def __init__(self, lab_root: str | pathlib.Path = ".", height: int = 48, width: int = 120):
        self.lab_root = pathlib.Path(lab_root)
        self.height = height
        self.width = width
        self.codec = ASCIICodec(height=height, width=width, charset=CHARSET_DENSITY)

    def discover_files(self) -> List[Tuple[str, str]]:
        """Resolve existing files for each source."""
        resolved = []
        for label, txt_name, receipt_name in self.SOURCES:
            # txt candidate
            txt_path = self.lab_root / txt_name
            if not txt_path.exists():
                # try search alternatives
                alt = list(self.lab_root.glob(f"**/{txt_name}"))
                txt_path = alt[0] if alt else txt_path
            receipt_path = self.lab_root / receipt_name
            if not receipt_path.exists():
                # try glob receipts/*/RECEIPT.txt
                cands = list((self.lab_root/"receipts").glob("*/RECEIPT.txt")) if (self.lab_root/"receipts").exists() else []
                # pick one containing label keyword
                keyword = label.split("-")[0]
                for c in cands:
                    if keyword in str(c):
                        receipt_path = c
                        break
                else:
                    # fallback first
                    if cands:
                        receipt_path = cands[0]
            resolved.append((label, str(txt_path) if txt_path.exists() else "", str(receipt_path) if receipt_path.exists() else ""))
        return resolved

    def build_video_frames(self, fps_intro_hold: int = 6, morph_steps: int = 8,
                           adaptive_ramp: bool = False) -> Tuple[List[str], List[str]]:
        """Returns (frames, scene_labels) - includes morph transitions between scenes.
        Each scene holds briefly, then morphs to next via interpolation.
        Finally shows ascii_forge.py as source code art.

        P2-1: adaptive_ramp=True loads cathedral/vault scenes with the 20-char
        extended codec (finer QP) and normalizes output to self.codec (10-char).
        Default False preserves legacy byte-identical frames.
        """
        discovered = self.discover_files()
        scene_grids: List[str] = []
        labels: List[str] = []
        for label, txt_path, receipt_path in discovered:
            grid = None
            if txt_path and pathlib.Path(txt_path).exists():
                try:
                    txt = open(txt_path, "r", encoding="ascii", errors="ignore").read()
                    if adaptive_ramp:
                        # P2-1: decode with scene codec, re-encode to output codec
                        scene_codec = ASCIICodec(height=self.height, width=self.width,
                                                 charset=choose_ramp(label))
                        raw = load_txt_grid(txt_path, scene_codec)
                        grid = self.codec.matrix_to_frame_str(scene_codec.frame_to_matrix(raw))
                    else:
                        grid = load_txt_grid(txt_path, self.codec)
                except Exception:
                    grid = None
            if grid is None and receipt_path and pathlib.Path(receipt_path).exists():
                try:
                    grid = load_receipt_text_as_grid(receipt_path, self.codec)
                except Exception:
                    grid = None
            if grid is None:
                # synthetic placeholder
                grid = load_receipt_text_as_grid(str(self.lab_root/"ascii_forge.py"), self.codec) if (self.lab_root/"ascii_forge.py").exists() else "\n".join([" "*self.width]*self.height)
            scene_grids.append(grid)
            labels.append(label)

        frames: List[str] = []
        frame_labels: List[str] = []

        # Build: hold each scene, morph to next
        for i, grid in enumerate(scene_grids):
            # hold
            hold = fps_intro_hold
            for _ in range(hold):
                frames.append(grid)
                frame_labels.append(labels[i])
            # morph to next if any
            if i < len(scene_grids)-1:
                morphs = morph_frames(grid, scene_grids[i+1], self.codec, steps=morph_steps)
                for m in morphs:
                    frames.append(m)
                    frame_labels.append(f"morph {labels[i]}->{labels[i+1]}")

        # Final: receipt overlay frame - wrap all labels as text grid
        summary_text = "ASCII VIDEO + VISION ENCODER | " + " | ".join(labels) + " | forge ascii_forge.pyReceipts kept"
        # create summary grid
        summary_grid = "\n".join(
            [ (summary_text[i*self.width:(i+1)*self.width].ljust(self.width) if i*self.width < len(summary_text) else " "*self.width) for i in range(self.height) ]
        )
        # if width small, need wrap via simple lines
        # Actually above may truncate, do proper wrapping
        # Rebuild wrapping
        wrapped = []
        text = summary_text
        while len(text) > 0 and len(wrapped) < self.height:
            wrapped.append(text[:self.width].ljust(self.width))
            text = text[self.width:]
        while len(wrapped) < self.height:
            wrapped.append(" "*self.width)
        summary_grid = "\n".join(wrapped)
        for _ in range(8):
            frames.append(summary_grid)
            frame_labels.append("summary-title")

        return frames, frame_labels

    def build_receipt_text(self) -> str:
        discovered = self.discover_files()
        lines = []
        lines.append("FORGE ADAPTER - last 4 turns into ascii video")
        lines.append(f"codec {self.codec.width}x{self.codec.height} charset {repr(self.codec.charset)}")
        for label, txt, receipt in discovered:
            lines.append(f"  {label}: txt={txt} exists={pathlib.Path(txt).exists() if txt else False} receipt={receipt} exists={pathlib.Path(receipt).exists() if receipt else False}")
            if txt and pathlib.Path(txt).exists():
                import hashlib
                h = hashlib.sha256(open(txt,"rb").read()).hexdigest()[:12]
                lines.append(f"    sha {h} size {pathlib.Path(txt).stat().st_size}")
        return "\n".join(lines)
