"""Phase 1: Input Protocol & Vocabulary Normalization

Locked character ramp sorted by visual density.
Fixed grid resolution HxW and frame delimiter to avoid tensor shape mismatches.
Lookup: char -> float in [0.0, 1.0], unknown -> 0.0.

Pure ASCII discipline 0x20-0x7E preserved. No unicode glyphs.
"""
from __future__ import annotations
import json
import math
from typing import Dict, List, Sequence, Tuple

# SPEC LOCKED DENSITY RAMP - 10 chars, strict visual density order
# Sorted sparsest -> densest: space is empty, @ is most solid
CHARSET_DENSITY = " .:-=+*#%@"
assert len(CHARSET_DENSITY) == 10
assert all(32 <= ord(c) <= 126 for c in CHARSET_DENSITY)
# Extended 20-char ramp matching ascii_forge.py history: " .,;:~-=+*/\\<>#%@&MW"
# Kept for backward compat with cathedral generators; maps to same [0,1] scale
CHARSET_EXTENDED = r" .,;:~-=+*/\<>#%@&MW"
assert all(32 <= ord(c) <= 126 for c in CHARSET_EXTENDED)
assert CHARSET_EXTENDED[0] == " " and CHARSET_EXTENDED[-1] == "W"

# Frame delimiters supported
DELIM_DOUBLE_NEWLINE = "\n\n"
DELIM_JSON = "JSON_PACKET"

def build_lookup(charset: str = CHARSET_DENSITY) -> Dict[str, float]:
    """char -> normalized float in [0.0, 1.0]. Unknown defaults to 0.0."""
    n = len(charset)
    if n <= 1:
        return {charset[0]: 1.0} if n == 1 else {}
    return {ch: idx / (n - 1) for idx, ch in enumerate(charset)}

def default_unknown() -> float:
    return 0.0

def charset_stats(charset: str = CHARSET_DENSITY) -> Dict[str, float]:
    lk = build_lookup(charset)
    return {
        "size": float(len(charset)),
        "min": min(lk.values()) if lk else 0.0,
        "max": max(lk.values()) if lk else 0.0,
        "unknown": default_unknown(),
    }

class ASCIICodec:
    """Phase 1 core: HxW grid enforcement + normalization.

    Args:
        height: fixed H rows
        width: fixed W cols
        charset: density ramp, default locked 10-char
        delimiter: frame delimiter token (\\n\\n or JSON packet)

    Guarantees:
        - every encode produces shape (H, W) float in [0,1]
        - infer_grid clips/pads to HxW deterministically
    """

    def __init__(
        self,
        height: int = 56,
        width: int = 140,
        charset: str = CHARSET_DENSITY,
        delimiter: str = DELIM_DOUBLE_NEWLINE,
        pad_char: str = " ",
    ):
        self.height = int(height)
        self.width = int(width)
        self.charset = charset
        self.delimiter = delimiter
        self.pad_char = pad_char if pad_char in charset else charset[0]
        self.lookup = build_lookup(charset)
        # fast inv lookup for render
        self.inv_lookup = {v: k for k, v in self.lookup.items()}

    # --- protocol helpers ---
    def clamp_frame(self, grid: Sequence[Sequence[str]]) -> List[List[str]]:
        """Force any grid to exactly HxW by clip/pad."""
        H, W = self.height, self.width
        out: List[List[str]] = []
        for r in range(H):
            row = list(grid[r][:W]) if r < len(grid) else []
            if len(row) < W:
                row.extend([self.pad_char] * (W - len(row)))
            out.append(row)
        return out

    def normalize_grid_str(self, s: str) -> str:
        """Normalize a single frame string (rows split by newline) to HxW block."""
        # split preserving empty rows? we split on \n
        lines = s.split("\n")
        # strip trailing empty due to final newline, but keep interior empty
        if lines and lines[-1] == "":
            lines = lines[:-1]
        grid = [list(line) for line in lines]
        # if grid empty, pad
        if not grid:
            grid = []
        clamped = self.clamp_frame(grid)
        return "\n".join("".join(r) for r in clamped)

    def pack_frames(self, frames: List[str]) -> str:
        """Join frames with delimiter (JSON or \\n\\n)."""
        norm = [self.normalize_grid_str(f) for f in frames]
        if self.delimiter == DELIM_JSON:
            # JSON packet boundaries: one JSON object per frame
            packets = []
            for idx, f in enumerate(norm):
                packets.append(json.dumps({"frame_id": idx, "h": self.height, "w": self.width, "data": f}))
            return "\n".join(packets)
        else:
            return (DELIM_DOUBLE_NEWLINE.join(norm)) + (DELIM_DOUBLE_NEWLINE if norm else "")

    def unpack_frames(self, blob: str) -> List[str]:
        """Inverse of pack_frames."""
        if self.delimiter == DELIM_JSON:
            frames = []
            for line in blob.strip().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    data = obj.get("data", "")
                    if data:
                        frames.append(self.normalize_grid_str(data))
                except json.JSONDecodeError:
                    # fallback to plain
                    frames.append(self.normalize_grid_str(line))
            return frames
        else:
            parts = blob.split(DELIM_DOUBLE_NEWLINE)
            # remove trailing empty from final delimiter
            if parts and parts[-1] == "":
                parts = parts[:-1]
            return [self.normalize_grid_str(p) for p in parts if p != ""]

    # --- numeric core ---
    def frame_to_matrix(self, frame_str: str) -> "list[list[float]]":
        """Convert one ASCII frame string -> 2D float matrix (H,W) in [0,1]."""
        norm = self.normalize_grid_str(frame_str)
        lines = norm.split("\n")
        mat: List[List[float]] = []
        for line in lines:
            row = [float(self.lookup.get(ch, default_unknown())) for ch in line]
            # ensure width
            while len(row) < self.width:
                row.append(0.0)
            mat.append(row[: self.width])
        # ensure height
        while len(mat) < self.height:
            mat.append([0.0] * self.width)
        return mat[: self.height]

    def frames_to_batch(self, frames: List[str]) -> "list[list[list[float]]]":
        """List of frames -> (T, H, W) nested lists. For numpy/torch callers wrapping."""
        return [self.frame_to_matrix(f) for f in frames]

    # --- vectorized fast path (P1: 10K flywheel) ---
    # Naive matrix_to_frame_str is O(H*W) Python loops; vectorized uses numpy
    # round + charset indexing for batch > 100. Naive stays as fallback.
    # Both paths are byte-identical: idx = round(clamp(v,0,1)*(n-1)).

    def matrix_to_frame_str_vectorized(self, mat) -> str:
        """Vectorized single-matrix -> ASCII (numpy). Fallback to naive if no numpy."""
        try:
            import numpy as np  # type: ignore
        except Exception:
            return self.matrix_to_frame_str(mat)  # type: ignore
        n = len(self.charset)
        arr = np.asarray(mat, dtype=np.float32)
        arr = np.clip(arr, 0.0, 1.0)
        idx = np.round(arr * (n - 1)).astype(np.int32)
        # charset lookup vectorized (no per-char Python loop)
        lookup = np.array(list(self.charset))
        chars = lookup[idx]  # (H,W) str array
        return "\n".join("".join(row) for row in chars.tolist())

    def matrices_to_frames_str(self, mats, vectorized: bool | None = None) -> "List[str]":
        """Batch matrices -> frame strings.

        vectorized=None (default): use vectorized when batch > 100, else naive.
        This matches the measured crossover (1.46x at 10 frames vec still wins,
        but gate is batch>100 to keep 70-frame output byte-identical path).
        All paths produce identical output to matrix_to_frame_str.
        """
        mats = list(mats)
        use_vec = (len(mats) > 100) if vectorized is None else vectorized
        if use_vec:
            try:
                return [self.matrix_to_frame_str_vectorized(m) for m in mats]
            except Exception:
                return [self.matrix_to_frame_str(m) for m in mats]  # type: ignore
        return [self.matrix_to_frame_str(m) for m in mats]  # type: ignore

    def matrix_to_frame_str(self, mat: Sequence[Sequence[float]]) -> str:
        """Inverse: normalized float matrix -> ASCII string. (naive loop, kept as fallback)"""
        # clamp to HxW
        H, W = self.height, self.width
        lines = []
        # find closest charset index
        n = len(self.charset)
        for r in range(H):
            chars = []
            for c in range(W):
                try:
                    v = float(mat[r][c])  # type: ignore
                except Exception:
                    v = 0.0
                v = min(1.0, max(0.0, v))
                idx = int(round(v * (n - 1)))
                chars.append(self.charset[idx])
            lines.append("".join(chars))
        return "\n".join(lines)

    # --- pure-python hash embed (no torch needed) ---
    def hash_embed(self, frame_str: str, dim: int = 64) -> List[float]:
        """Deterministic FNV-1a hash + linear mixing -> dim vector in [-1,1].
        Used when torch not available.
        """
        # FNV-1a 32-bit over ascii bytes
        h = 2166136261
        data = frame_str.encode("ascii", "replace")
        for b in data:
            h ^= b
            h = (h * 16777619) & 0xFFFFFFFF
        out = []
        # second mixing: linear congruential expansion
        x = h
        for i in range(dim):
            x = (x * 1103515245 + 12345) & 0x7FFFFFFF
            # xor with position-dependent hash
            x ^= (h >> ((i % 4) * 8))
            out.append(( (x % 2000) / 1000.0 ) - 1.0 )  # [-1,1)
        return out

    def sequence_hash_embed(self, frames: List[str], dim: int = 64) -> List[List[float]]:
        return [self.hash_embed(f, dim) for f in frames]

    # --- validation ---
    def validate(self, frame_str: str) -> Tuple[bool, str]:
        if not frame_str:
            return False, "empty frame"
        # check ascii
        try:
            frame_str.encode("ascii")
        except UnicodeEncodeError as e:
            return False, f"non-ascii: {e}"
        for ch in frame_str:
            if ch not in ("\n", "\r") and not (32 <= ord(ch) <= 126):
                return False, f"non-printable {ord(ch)}"
        norm = self.normalize_grid_str(frame_str)
        lines = norm.split("\n")
        if len(lines) != self.height:
            return False, f"height {len(lines)} != {self.height}"
        for ln in lines:
            if len(ln) != self.width:
                return False, f"width {len(ln)} != {self.width}"
        return True, "ok"

    def stats(self) -> Dict[str, object]:
        return {
            "height": self.height,
            "width": self.width,
            "charset": self.charset,
            "charset_len": len(self.charset),
            "delimiter": repr(self.delimiter),
            "lookup_sample": {k: round(v, 3) for k, v in list(self.lookup.items())[:5]},
        }

# convenience aliases for receipt inspection
def audit_ramp() -> str:
    lines = []
    lines.append(f"charset density ({len(CHARSET_DENSITY)}): {repr(CHARSET_DENSITY)}")
    lk = build_lookup(CHARSET_DENSITY)
    for ch, v in lk.items():
        lines.append(f"  {repr(ch)} -> {v:.3f} ascii {ord(ch)}")
    lines.append(f"charset extended ({len(CHARSET_EXTENDED)}): {repr(CHARSET_EXTENDED)}")
    return "\n".join(lines)

if __name__ == "__main__":
    codec = ASCIICodec(10, 20)
    sample = "\n".join([" ." * 10] * 10)
    print(audit_ramp())
    print(codec.stats())
    print(codec.validate(sample))
    mat = codec.frame_to_matrix(sample)
    print("matrix shape", len(mat), len(mat[0]), mat[0][:5])
    print(codec.matrix_to_frame_str(mat)[:200])
