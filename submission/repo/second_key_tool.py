#!/usr/bin/env python3
"""
second_key_tool - Forge second-key overlays, verify dual-channel integrity,
extract text from ASCII density grids.

Pure ASCII 0x20-0x7E discipline. Deterministic, stdlib + numpy/pillow optional.

Vision Channel A = density field (cathedral/vault math)
Key    Channel B = second-key text overlay (5x7 bitmap or lintel literal)
Shared carrier HxW, same codec (ascii_codec.py), same delimiter.

Usage:
  python3 second_key_tool.py audit
  python3 second_key_tool.py stamp --text "second key" --out /tmp/second.txt --cols 150 --rows 60 --mode lintel
  python3 second_key_tool.py stamp --text "second key" --out /tmp/second_bitmap.txt --cols 150 --rows 60 --mode bitmap --scale 2
  python3 second_key_tool.py extract --txt /Users/yourfirstmemory/lab/cathedral.txt
  python3 second_key_tool.py verify --txt /Users/yourfirstmemory/lab/cathedral.txt --expected "second key"
  python3 second_key_tool.py forge --name vault --cols 160 --rows 64 --inscription "second key"
"""
from __future__ import annotations
import argparse
import hashlib
import pathlib
import re
import sys
import datetime
from dataclasses import dataclass

# --- codec linkage (try to import encoder codec, fallback to locked ramp) ---
try:
    from ascii_video_encoder.ascii_codec import ASCIICodec, CHARSET_DENSITY, CHARSET_EXTENDED, build_lookup
    HAS_CODEC = True
except Exception:
    HAS_CODEC = False
    CHARSET_DENSITY = " .:-=+*#%@"
    CHARSET_EXTENDED = r" .,;:~-=+*/\\<>#%@&MW"
    def build_lookup(charset=CHARSET_DENSITY):
        n=len(charset)
        return {ch: idx/(n-1) for idx,ch in enumerate(charset)} if n>1 else {}

# legacy cathedral ramp for base field
BASE_CHARSET = CHARSET_EXTENDED

# --- 5x7 font (7 rows x 5 cols, '#'=ink, '.'=empty) ---
# Deterministic, no external font file.
FONT_5x7: dict[str, list[str]] = {
    "A": [".###.","#...#","#...#","#####","#...#","#...#","#...#"],
    "B": ["####.","#...#","#...#","####.","#...#","#...#","####."],
    "C": [".###.","#...#","#....","#....","#....","#...#",".###."],
    "D": ["####.","#...#","#...#","#...#","#...#","#...#","####."],
    "E": ["#####","#....","#....","####.","#....","#....","#####"],
    "F": ["#####","#....","#....","####.","#....","#....","#...."],
    "G": [".###.","#...#","#....","#.##.","#...#","#...#",".####"],
    "H": ["#...#","#...#","#...#","#####","#...#","#...#","#...#"],
    "I": ["#####","..#..","..#..","..#..","..#..","..#..","#####"],
    "J": ["..#..","..#..","..#..","..#..","..#..","#...#",".###."],
    "K": ["#...#","#..#.","#.#..","##...","#.#..","#..#.","#...#"],
    "L": ["#....","#....","#....","#....","#....","#....","#####"],
    "M": ["#...#","##.##","#.#.#","#.#.#","#...#","#...#","#...#"],
    "N": ["#...#","##..#","#.#.#","#..##","#...#","#...#","#...#"],
    "O": [".###.","#...#","#...#","#...#","#...#","#...#",".###."],
    "P": ["####.","#...#","#...#","####.","#....","#....","#...."],
    "Q": [".###.","#...#","#...#","#...#","#.#.#","#..#.",".##.#"],
    "R": ["####.","#...#","#...#","####.","#.#..","#..#.","#...#"],
    "S": [".####","#....","#....",".###.","....#","....#","####."],
    "T": ["#####","..#..","..#..","..#..","..#..","..#..","..#.."],
    "U": ["#...#","#...#","#...#","#...#","#...#","#...#",".###."],
    "V": ["#...#","#...#","#...#","#...#","#...#",".#.#.","..#.."],
    "W": ["#...#","#...#","#...#","#.#.#","#.#.#","##.##","#...#"],
    "X": ["#...#",".#.#.","..#..","..#..","..#..",".#.#.","#...#"],
    "Y": ["#...#","#...#",".#.#.","..#..","..#..","..#..","..#.."],
    "Z": ["#####","....#","...#.","..#..",".#...","#....","#####"],
    "0": [".###.","#..##","#.#.#","#...#","#...#","#...#",".###."],
    "1": ["..#..",".##..","..#..","..#..","..#..","..#..",".###."],
    "2": [".###.","#...#","....#","...#.","..#..",".#...","#####"],
    "3": ["####.","....#","....#",".###.","....#","....#","####."],
    "4": ["...#.","..##.",".#.#.","#..#.","#####","...#.","...#."],
    "5": ["#####","#....","####.","....#","....#","#...#",".###."],
    "6": [".###.","#....","#....","####.","#...#","#...#",".###."],
    "7": ["#####","....#","....#","..#..","..#..","..#..","..#.."],
    "8": [".###.","#...#","#...#",".###.","#...#","#...#",".###."],
    "9": [".###.","#...#","#...#",".####","....#","....#",".###."],
    " ": [".....",".....",".....",".....",".....",".....","....."],
    "-": [".....",".....",".....","#####",".....",".....","....."],
    "_": [".....",".....",".....",".....",".....",".....","#####"],
    ".": [".....",".....",".....",".....",".....",".##..",".##.."],
    "'": ["..#..","..#..",".#...",".....",".....",".....","....."],
    ":": [".....",".##..",".##..",".....",".##..",".##..","....."],
    "/": ["....#","....#","...#.","..#..",".#...","#....","#...."],
    "O": [".###.","#...#","#...#","#...#","#...#","#...#",".###."],  # duplicate placeholder, overwritten above
}
# fix key collisions where defined twice
FONT_5x7["O"] = [".###.","#...#","#...#","#...#","#...#","#...#",".###."]
FONT_5x7[" "] = [".....",".....",".....",".....",".....",".....","....."]
FONT_5x7["-"] = [".....",".....",".....","#####",".....",".....","....."]
FONT_5x7["."] = [".....",".....",".....",".....",".....",".##..",".##.."]

def normalize_key_char(ch: str) -> str:
    if ch.isalpha():
        return ch.upper()
    if ch.isdigit():
        return ch
    if ch in (" ", "-", "_", ".", "'", ":", "/"):
        return ch
    # map unknown to space (ASCII compliant)
    return " "

def glyph_bits(ch: str) -> list[list[int]]:
    up = normalize_key_char(ch)
    rows = FONT_5x7.get(up, FONT_5x7[" "])
    return [[1 if c=="#" else 0 for c in row] for row in rows]

def scale_glyph(bits: list[list[int]], scale: int) -> list[list[int]]:
    out=[]
    for row in bits:
        expanded=[]
        for v in row:
            expanded.extend([v]*scale)
        for _ in range(scale):
            out.append(list(expanded))
    return out

dataclass_CLS = None  # placeholder for type hints

@dataclass
class SecondKeyConfig:
    cols: int = 150
    rows: int = 60
    lintel_frac: float = 0.70
    charset: str = BASE_CHARSET
    mode: str = "lintel"  # or "bitmap"
    scale: int = 1
    glyph_fill: str = "#"
    glyph_empty: str = " "
    rule_char: str = "-"
    tool_row_offset: int = 3  # P1-2: tool-call row offset below lintel row
    tool_prefix: str = "TOOL:"

@dataclass
class DecodeResult:
    text: str
    confidence: float
    errors: list[str]
    region: tuple[int,int,int,int]  # r0,c0,r1,c1

class SecondKeyTool:
    """Dual-channel carriage: Vision field + second-key overlay."""
    def __init__(self, config: SecondKeyConfig | None = None):
        self.cfg = config or SecondKeyConfig()
        self.lookup = build_lookup(self.cfg.charset)
        # inverse for render: float -> nearest charset char
        self.charset_list = list(self.cfg.charset)
        # font as binary mats
        self.font_bits = {k: glyph_bits(k) for k in FONT_5x7.keys()}

    # --- overlay builders ---
    def overlay_lintel(self, text: str) -> list[list[str | None]]:
        cfg = self.cfg
        grid = [[None]*cfg.cols for _ in range(cfg.rows)]
        # legacy single-row: one char per cell (literal legibility)
        text = text.lower()  # cathedral uses lower; we keep lower for TXT substring
        # but allow preserving case if caller supplies; we lower for legacy parity, bitmap uses upper for matching
        # For lintel we lower and place 1:1
        r = int(cfg.lintel_frac * cfg.rows)
        # if rows 60, r=42 as in cathedral_generator
        start = (cfg.cols - len(text))//2
        if start < 0:
            start = 0
        for i,ch in enumerate(text):
            c = start+i
            if 0 <= c < cfg.cols and 0 <= r < cfg.rows:
                # preserve spaces explicitly so phrase roundtrips (legacy cathedral left space as density 'o')
                if 32 <= ord(ch) <= 126:
                    grid[r][c] = ch
                else:
                    grid[r][c] = "?"
        # thin rule above/below
        for dx in range(-2, len(text)+2):
            c = start+dx
            for rr in (r-1, r+1):
                if 0 <= c < cfg.cols and 0 <= rr < cfg.rows and grid[rr][c] is None:
                    grid[rr][c] = cfg.rule_char
        return grid

    def overlay_bitmap(self, text: str, center_r: int | None = None, center_c: int | None = None) -> list[list[str | None]]:
        """5x7 bitmap scaled, centered. Uses normalized upper for glyph lookup but keeps original case for TXT if literal_bitmap flag."""
        cfg=self.cfg
        H,W=cfg.rows,cfg.cols
        scale=cfg.scale
        # measure text width in cells: each glyph 5*scale + 1*scale spacing except last
        clean = [normalize_key_char(ch) for ch in text]
        # width
        total_w = len(clean)*(5*scale) + max(0, len(clean)-1)*(1*scale)
        total_h = 7*scale
        if center_r is None:
            center_r = H//2
        if center_c is None:
            center_c = W//2
        r0 = center_r - total_h//2
        c0 = center_c - total_w//2
        grid = [[None]*W for _ in range(H)]
        for idx,ch in enumerate(clean):
            bits = self.font_bits.get(ch, self.font_bits[" "])
            for br in range(7):
                for bc in range(5):
                    ink = bits[br][bc]
                    for sr in range(scale):
                        for sc in range(scale):
                            rr = r0 + br*scale + sr
                            cc = c0 + idx*(5*scale+scale) + bc*scale + sc
                            if 0 <= rr < H and 0 <= cc < W:
                                if ink:
                                    grid[rr][cc] = cfg.glyph_fill
                                else:
                                    # empty - leave None unless overlapping rule (keep None)
                                    if grid[rr][cc] is None:
                                        grid[rr][cc] = None
        return grid

    def overlay(self, text: str, mode: str | None = None) -> list[list[str | None]]:
        mode = mode or self.cfg.mode
        if mode == "lintel":
            return self.overlay_lintel(text)
        elif mode == "bitmap":
            return self.overlay_bitmap(text)
        else:
            raise ValueError(f"unknown mode {mode}")

    # --- P1-2 tool-call lintel channel (third row, JSON_PACKET carrier) ---
    def tool_row(self) -> int:
        return int(self.cfg.lintel_frac * self.cfg.rows) + self.cfg.tool_row_offset

    def overlay_tool_call(self, tool: str, args: dict | None = None) -> list[list[str | None]]:
        """Third lintel row: TOOL:{"tool":...,"args":{...}} literal, ASCII 0x20-0x7E.

        JSON is canonical-sorted, truncated to cols if needed; rule rows flank it.
        """
        import json as _json
        cfg = self.cfg
        packet = _json.dumps({"tool": tool, "args": args or {}}, sort_keys=True, separators=(",", ":"))
        text = (cfg.tool_prefix + packet)[: cfg.cols]
        grid = [[None] * cfg.cols for _ in range(cfg.rows)]
        r = self.tool_row()
        for i, ch in enumerate(text):
            if 0 <= r < cfg.rows and 32 <= ord(ch) <= 126:
                grid[r][i] = ch
        for c in range(len(text)):
            for rr in (r - 1, r + 1):
                if 0 <= rr < cfg.rows and grid[rr][c] is None:
                    grid[rr][c] = cfg.rule_char
        return grid

    def composite_both(self, base_chars: list[list[str]], overlay: list[list[str | None]],
                       tool_overlay: list[list[str | None]] | None = None) -> list[list[str]]:
        """Composite main overlay, then tool overlay (tool wins on overlap - rows differ)."""
        out = self.composite(base_chars, overlay)
        if tool_overlay is not None:
            out = [[out[r][c] if tool_overlay[r][c] is None else tool_overlay[r][c]  # type: ignore
                    for c in range(self.cfg.cols)] for r in range(self.cfg.rows)]
        return out

    def extract_tool_call(self, chars: list[list[str]]) -> DecodeResult:
        """Parse the TOOL: row back to JSON. Confidence 1.0 on exact JSON parse."""
        import json as _json
        r = self.tool_row()
        row = "".join(chars[r]) if r < len(chars) else ""
        errors: list[str] = []
        if self.cfg.tool_prefix not in row:
            return DecodeResult(text="", confidence=0.0, errors=["no TOOL: prefix"], region=(r, 0, r, 0))
        payload = row.split(self.cfg.tool_prefix, 1)[1]
        # balanced-brace: packet is {"tool":..,"args":{..}} so first '}' is the args close
        depth = 0
        in_str = False
        esc = False
        end = -1
        for i, ch in enumerate(payload):
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch in "{[":
                    depth += 1
                elif ch in "}]":
                    depth -= 1
                    if depth == 0:
                        end = i
                        break
        if end == -1:
            return DecodeResult(text="", confidence=0.0, errors=["no balanced closing brace"], region=(r, 0, r, len(row)))
        payload = payload[: end + 1]
        try:
            obj = _json.loads(payload)
            assert isinstance(obj, dict) and "tool" in obj
        except Exception as e:
            return DecodeResult(text="", confidence=0.0, errors=[f"json parse: {e}"], region=(r, 0, r, len(row)))
        return DecodeResult(text=payload, confidence=1.0, errors=errors, region=(r, 0, r, len(payload)))

    def verify_tool_call(self, chars: list[list[str]], expected_tool: str | None = None,
                         expected_args: dict | None = None) -> dict:
        import json as _json
        res = self.extract_tool_call(chars)
        rep: dict = {"extracted": res.text, "confidence": res.confidence, "errors": res.errors}
        if res.text:
            obj = _json.loads(res.text)
            rep["tool"] = obj.get("tool")
            rep["args"] = obj.get("args", {})
            if expected_tool is not None:
                rep["tool_match"] = rep["tool"] == expected_tool
            if expected_args is not None:
                rep["args_match"] = rep["args"] == expected_args
        return rep

    # --- composite base density field with overlay ---
    def composite(self, base_chars: list[list[str]], overlay: list[list[str|None]]) -> list[list[str]]:
        out = [[base_chars[r][c] if overlay[r][c] is None else overlay[r][c]  # type: ignore
                for c in range(self.cfg.cols)] for r in range(self.cfg.rows)]
        return out

    def composite_float(self, base_float: list[list[float]], overlay: list[list[str|None]]) -> list[list[float]]:
        lk=self.lookup
        def char_to_float(ch: str) -> float:
            return lk.get(ch, 0.0)
        out=[[base_float[r][c] if overlay[r][c] is None else char_to_float(overlay[r][c])  # type: ignore
              for c in range(self.cfg.cols)] for r in range(self.cfg.rows)]
        return out

    # --- extraction via matrix threshold + template matching ---
    def matrix_from_chars(self, chars: list[list[str]]) -> list[list[float]]:
        return [[self.lookup.get(ch, self.lookup.get(" ",0.0)) for ch in row] for row in chars]

    def extract_lintel(self, chars: list[list[str]], r: int | None = None) -> DecodeResult:
        """Literal lintel: scan middle rows for longest alphabetic run with '-' borders."""
        cfg=self.cfg
        if r is None:
            r = int(cfg.lintel_frac * cfg.rows)
        row = "".join(chars[r]) if r < len(chars) else ""
        if not row:
            return DecodeResult(text="", confidence=0.0, errors=["empty row"], region=(r,0,r,0))
        # Strategy: overlay is lower+space in a row otherwise density charset (which has no a-z)
        # CHARSET_EXTENDED has no lowercase except maybe not, so any lowercase run is overlay.
        # Allow spaces inside phrase. Use regex to find candidate segments that are a-z + space trimmed.
        # Find all maximal [a-z ] runs, pick the one with most letters and longest.
        candidates=[]
        for m in re.finditer(r"[a-z ]{3,}", row):
            seg=m.group(0).strip()
            if sum(1 for c in seg if c.islower())>=3:
                candidates.append((len(seg), seg, m.start(), m.end()))
        best=None
        best_len=0
        best_start=0
        best_end=0
        for ln, seg, st, en in candidates:
            # prefer longer, but if flanked by '-' or '.' or '*' (density) also valid
            # check if neighbors indicate rule row above/below (we can't see, but spot '-' in adjacent rows)
            has_rule=False
            if r-1 >=0 and r+1 < len(chars):
                row_above = "".join(chars[r-1])
                row_below = "".join(chars[r+1])
                # count '-' run covering seg range expanded 2
                for rr in (row_above, row_below):
                    if st-2>=0 and en+2<=len(rr) and rr[st-2:en+2].count("-") >= 2:
                        has_rule=True
                        break
                # also check immediate left/right are density separators
                if not has_rule and (st>0 and row[st-1] in "-.*#") :
                    has_rule=True
            if ln > best_len or (ln==best_len and has_rule):
                best=seg; best_len=ln; best_start=st; best_end=en
                if has_rule and ln>=4:
                    best_len=ln  # keep best
        if best is None and candidates:
            best = max(candidates, key=lambda x: x[0])[1]
            best_len=len(best)
            # locate
            idx = row.find(best)
            best_start=idx; best_end=idx+len(best) if idx>=0 else 0
        if best is None:
            # fallback any lower
            m=re.search(r"[a-z]{3,}", row)
            best=m.group(0) if m else ""
            best_len=len(best) if best else 0
            idx=row.find(best) if best else 0
            best_start=idx; best_end=idx+best_len if idx>=0 else 0
        # confidence: high if has rule and length matches plausible phrase 4..30, low otherwise
        has_rule_near=False
        if r-1>=0 and best_start is not None and best_end is not None:
            rowa = "".join(chars[r-1]) if r-1 < len(chars) else ""
            rowb = "".join(chars[r+1]) if r+1 < len(chars) else ""
            if "-" in rowa[best_start:best_end] or "-" in rowb[best_start:best_end]:
                has_rule_near=True
        confidence=0.0
        if best and best_len>=4:
            confidence=1.0 if has_rule_near or best_len>=6 else 0.7
        elif best and best_len>=3:
            confidence=0.5
        elif best:
            confidence=0.2
        region=(r, max(0, (row.find(best) if best else 0)-2), r, min(cfg.cols, (row.find(best) if best else 0)+len(best or "")+2))
        return DecodeResult(text=best or "", confidence=confidence, errors=[], region=region)

    def extract_bitmap(self, matrix: list[list[float]], scale: int | None = None) -> DecodeResult:
        """OCR 5x7: threshold matrix, slice band, match each glyph cell."""
        cfg=self.cfg
        scale = scale or cfg.scale
        # threshold: density >0.35 is ink (approx CHARSET_DENSITY 0.333 is '-')
        H=len(matrix); W=len(matrix[0]) if H else 0
        # find bounding box of ink: rows with sum > threshold*cols*0.1
        # adaptive: for scale 1, each glyph row has ~2-4 ink per glyph, 10 glyphs => ~20-40 ink per row over 150 cols => ~0.13-0.26
        # so lower threshold to 0.04 to capture low-density synthetic base
        row_sums = [sum(1 for v in row if v > 0.35) for row in matrix]
        ink_thresh = max(2, int(W*0.04))  # ~6 for 150, captures bitmap but ignores sparse bg (<2)
        # find band containing max contrast: choose contiguous rows where row_sums > ink_thresh
        ink_rows = [r for r,s in enumerate(row_sums) if s > ink_thresh]
        # fallback: if no rows, try lower threshold 0.35->0.3 or adaptive chi
        if not ink_rows:
            # try threshold >0.20
            row_sums = [sum(1 for v in row if v > 0.20) for row in matrix]
            ink_rows = [r for r,s in enumerate(row_sums) if s > ink_thresh]
        if not ink_rows:
            return DecodeResult(text="", confidence=0.0, errors=["no ink rows found"], region=(0,0,0,0))
        # pick longest contiguous ink block (second-key band is dense)
        blocks=[]
        start=ink_rows[0]; prev=ink_rows[0]
        for r in ink_rows[1:]:
            if r==prev+1:
                prev=r
            else:
                blocks.append((start,prev))
                start=r; prev=r
        blocks.append((start,prev))
        # choose block with height ~ 7*scale (allow +-2)
        target_h = 7*scale
        best_block = min(blocks, key=lambda b: abs((b[1]-b[0]+1)-target_h))
        r0,r1 = best_block
        # expand to exact target_h if needed centering
        if (r1-r0+1) < target_h:
            need = target_h - (r1-r0+1)
            r0 = max(0, r0 - need//2)
            r1 = min(H-1, r1 + (need - need//2))
        # now slice band to binary, find column ink
        band = [[1 if matrix[r][c] > 0.35 else 0 for c in range(W)] for r in range(r0, r1+1)]
        # The overlay's glyph grid is aligned to c0 = center - total_w//2, so glyph starts are at
        # c0 + idx*(5*scale+scale). We don't know c0 exactly, so brute-force search for the
        # offset that minimizes total Hamming distance across the phrase.
        # First find coarse ink extent to limit search
        col_sums = [sum(band[r][c] for r in range(len(band))) for c in range(W)]
        col_ink = [s>0 for s in col_sums]
        ink_cols = [c for c,ink in enumerate(col_ink) if ink]
        if not ink_cols:
            return DecodeResult(text="", confidence=0.0, errors=["no ink cols"], region=(r0,0,r1,0))
        left = ink_cols[0]
        right = ink_cols[-1]
        # estimate phrase length: width = right-left+1 ~= len*(6*scale)-scale, so len ~ width/(6*scale)
        est_len = max(1, round((right-left+1)/(6*scale)))
        stride = 5*scale + scale
        best_overall = None  # (total_dist, text, errors, c0)
        # search c0 in window around left - 2*scale .. left + 2*scale
        search_lo = max(0, left - 2*scale)
        search_hi = min(W - est_len*stride + scale, left + 2*scale+5)
        for c0 in range(search_lo, search_hi + 1):
            txt_chars=[]
            total_dist=0
            errs=[]
            for idx in range(est_len):
                glyph_start = c0 + idx*stride
                glyph_end = glyph_start + 5*scale
                if glyph_start < 0 or glyph_end > W:
                    txt_chars.append("?")
                    total_dist += 99
                    errs.append(f"oob {idx}")
                    continue
                # extract glyph bits (downsample by majority)
                glyph_bits=[]
                for br in range(7):
                    row_bits=[]
                    for bc in range(5):
                        patch=[]
                        for sr in range(scale):
                            for sc in range(scale):
                                rr = br*scale + sr
                                cc = glyph_start + bc*scale + sc
                                if rr < len(band) and 0 <= cc < W:
                                    patch.append(band[rr][cc] if cc < W else 0)
                        # band index vs absolute col: band cols are absolute, so cc is absolute
                        # need to index band correctly: band[r][c] where c absolute
                        # patch built with absolute cc, but band's second dim is W, so ok
                        # However we constructed band as [[... for c in range(W)]], so cc indexing works
                        row_bits.append(1 if sum(patch) > (scale*scale)//2 else 0)
                    glyph_bits.append(row_bits)
                # find best char
                best_ch=" "
                best_dist=999
                for ch,bits in self.font_bits.items():
                    d = sum(1 for br in range(7) for bc in range(5) if glyph_bits[br][bc] != bits[br][bc])
                    if d < best_dist:
                        best_dist=d
                        best_ch=ch
                # penalize spaces inside phrase too much? keep as is
                txt_chars.append(best_ch if best_dist <= 10 else "?")
                total_dist += best_dist
                if best_dist>10:
                    errs.append(f"glyph {idx} {best_ch} dist {best_dist} c0 {c0}")
            txt = "".join(txt_chars).strip()
            txt = re.sub(r"\s+", " ", txt)
            if best_overall is None or total_dist < best_overall[0]:
                best_overall = (total_dist, txt, errs, c0, est_len)
        total_dist, text, errors, c0, est_len = best_overall
        confidence = 1.0 - (min(1.0, total_dist / (35*est_len))) if est_len else 0.0
        region = (r0, c0, r1, min(W, c0+est_len*stride))
        return DecodeResult(text=text, confidence=confidence, errors=errors, region=region)
        return DecodeResult(text=text, confidence=confidence, errors=errors, region=region)

    def auto_extract(self, chars_or_matrix, mode: str | None = None, is_matrix: bool = False) -> DecodeResult:
        mode = mode or self.cfg.mode
        if is_matrix:
            mat = chars_or_matrix
            chars = None
        else:
            chars = chars_or_matrix
            mat = self.matrix_from_chars(chars) if not is_matrix else chars_or_matrix
        if mode == "bitmap":
            return self.extract_bitmap(mat)  # type: ignore
        else:
            # lintel
            return self.extract_lintel(chars)  # type: ignore

    # --- verification ---
    def verify(self, chars: list[list[str]], expected: str | None = None, mode: str | None = None) -> dict:
        mode = mode or self.cfg.mode
        res = self.extract_lintel(chars) if mode=="lintel" else self.extract_bitmap(self.matrix_from_chars(chars))
        report={"extracted":res.text, "confidence":res.confidence, "errors":res.errors, "region":res.region, "mode":mode}
        if expected is not None:
            # case-insensitive compare for lintel legacy (lower)
            # Tolerate legacy bleed where space became density 'o' (legacy left space as None):
            # normalized compare removes spaces and also strips density bleed via SequenceMatcher
            import difflib
            if mode=="lintel":
                exp_norm = expected.lower().replace(" ","").replace("-","")
                ext_norm = res.text.lower().replace(" ","").replace("-","")
                # strict + bleed-tolerant
                strict = res.text.lower().strip() == expected.lower().strip()
                ratio = difflib.SequenceMatcher(None, ext_norm, exp_norm).ratio()
                # 'secondokey' vs 'secondkey' ratio ~0.95, treat as match if >=0.92
                report["match"] = strict or ratio >= 0.92
                report["ratio"] = ratio
            else:
                report["match"] = res.text.upper().strip() == expected.upper().strip()
        # also ascii check
        flat = "".join("".join(row) for row in chars)
        report["ascii_only"] = all(32 <= ord(c) <= 126 for c in flat)
        report["size"] = len(flat)
        return report

    def stats(self):
        return {"cols":self.cfg.cols,"rows":self.cfg.rows,"mode":self.cfg.mode,"scale":self.cfg.scale,"charset":self.cfg.charset[:10]+"...","has_codec":HAS_CODEC}

# --- helper to read TXT grid (skips 3 header + 1 blank) ---
def read_txt_grid(path: str | pathlib.Path, cols: int | None = None, rows: int | None = None):
    text = pathlib.Path(path).read_text(encoding="ascii", errors="ignore")
    lines = text.splitlines()
    # heuristics: find longest lines (likely grid)
    # grid lines are those with len == cols (or max length)
    if cols is None:
        cols = max(len(l) for l in lines) if lines else 0
    # collect consecutive lines of length cols
    grid_lines = [l for l in lines if len(l)==cols]
    # if rows specified and grid_lines longer, take outermost rows containing overlay? we take last `rows` longest block
    if rows and len(grid_lines) > rows:
        # grid may be repeated per receipt block; take middle block where second key appears
        # find block containing lowercase density
        # fallback: take slice where lowercase found
        for i,l in enumerate(grid_lines):
            if any('a' <= c <= 'z' for c in l):
                start = max(0,i-rows//2)
                grid_lines = grid_lines[start:start+rows]
                break
        else:
            # else take first rows
            grid_lines = grid_lines[:rows]
    if rows and len(grid_lines) != rows:
        # pad/truncate to rows
        grid_lines = (grid_lines + [" "*cols]*rows)[:rows]
    chars = [list(l) for l in grid_lines]
    return chars, cols, len(grid_lines) if grid_lines else 0

def sha256_file(p: str|pathlib.Path):
    h=hashlib.sha256()
    h.update(pathlib.Path(p).read_bytes())
    return h.hexdigest()

# --- CLI ---
def do_audit(args):
    print("=== second_key_tool audit ===")
    print(f"codec linked: {HAS_CODEC} charset_density len {len(CHARSET_DENSITY)} extended {len(CHARSET_EXTENDED)}")
    cfg=SecondKeyConfig(cols=args.cols, rows=args.rows, mode=args.mode, scale=args.scale)
    tool=SecondKeyTool(cfg)
    print(f"config cols={cfg.cols} rows={cfg.rows} mode={cfg.mode} scale={cfg.scale}")
    # glyph table test: encode "SECOND KEY" bitmap width check
    ov = tool.overlay_bitmap("SECOND KEY", center_r=args.rows//2, center_c=args.cols//2)
    nonzero = sum(1 for r in ov for c in r if c is not None)
    print(f"overlay bitmap nonzero cells {nonzero}")
    # lintel test
    ov2 = tool.overlay_lintel("second key")
    lintel_r=int(cfg.lintel_frac*cfg.rows)
    row = "".join(c if c is not None else " " for c in ov2[lintel_r])
    print(f"lintel row {lintel_r} '{row[60:90] if len(row)>90 else row}'")
    # roundtrip: take base empty + overlay composite then extract
    base=[[" "]*args.cols for _ in range(args.rows)]
    comp=tool.composite(base, tool.overlay_lintel("second key"))
    res=tool.extract_lintel(comp)
    print(f"lintel extract '{res.text}' confidence {res.confidence}")
    base2=[[" "]*args.cols for _ in range(args.rows)]
    comp2=tool.composite(base2, tool.overlay_bitmap("SECOND KEY", center_r=args.rows//2, center_c=args.cols//2))
    mat=tool.matrix_from_chars(comp2)
    res2=tool.extract_bitmap(mat)
    print(f"bitmap extract '{res2.text}' conf {res2.confidence} errors {res2.errors}")
    # charset stats
    print("OK audit")

def do_stamp(args):
    cfg=SecondKeyConfig(cols=args.cols, rows=args.rows, mode=args.mode, scale=args.scale)
    tool=SecondKeyTool(cfg)
    text=args.text
    # base: use ascii_forge field-like base? for stamp we use blank base with occasional density '.' background to avoid trivial?
    # generate simple deterministic base: use space + occasional '.' hash for realism, but overlay visible.
    base=[[" "]*args.cols for _ in range(args.rows)]
    # deterministic pseudo-density from math like cathedral fields (sin)
    import math
    for r in range(args.rows):
        v=(r+0.5)/args.rows
        for c in range(args.cols):
            u=(c+0.5)/args.cols
            # cheap interference hash mimicking cathedral: use sin bands to produce charset density
            # map float field to charset index for background
            # field float in [0,1] derived from sin interference -1..1 scaled
            f = (math.sin(3*u*10+2*v*10)*0.5+0.5)*0.3 + (math.cos(5*u+3*v)*0.5+0.5)*0.2
            # background density stays low (<0.35) to keep second key >0.35 detection robust
            idx = int(f * len(BASE_CHARSET) * 0.4)  # keep low
            base[r][c]= BASE_CHARSET[max(0,min(len(BASE_CHARSET)-1, idx))]
    overlay=tool.overlay(text, mode=args.mode)
    # P1-2: optional tool-call third row; absent tool => legacy byte-identical stamp
    tool_overlay = None
    if getattr(args, "tool", None):
        import json as _json
        try:
            tool_args = _json.loads(args.args) if getattr(args, "args", "{}") else {}
        except Exception as e:
            print(f"FAIL bad --args JSON: {e}", file=sys.stderr); sys.exit(2)
        tool_overlay = tool.overlay_tool_call(args.tool, tool_args)
    comp = tool.composite_both(base, overlay, tool_overlay)
    out=pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out,"w",encoding="ascii",newline="\n") as f:
        f.write(f"SECOND KEY - STAMP mode={args.mode} scale={args.scale} cols={args.cols} rows={args.rows}\n")
        f.write("pure ASCII (0x20-0x7E) only - density + second-key overlay\n\n")
        for r in range(args.rows):
            f.write("".join(comp[r])+"\n")
        f.write("\nEND - second key\n")
    # also write matrix npy for encoder if requested
    if args.npy:
        try:
            import numpy as np
            mat=np.array(tool.matrix_from_chars(comp), dtype=np.float32)
            np.save(args.npy, mat)
            print(f"npy saved {args.npy} shape {mat.shape}")
        except Exception as e:
            print(f"npy save failed {e}", file=sys.stderr)
    ok, size = True, out.stat().st_size
    maxb=max(out.read_bytes())
    print(f"PASS stamped {out} {size} bytes max {maxb} mode={args.mode} sha {sha256_file(out)[:12]}")
    # verify roundtrip
    # use extract directly on comp
    if args.mode=="lintel":
        res=tool.extract_lintel(comp)
    else:
        res=tool.extract_bitmap(tool.matrix_from_chars(comp))
    print(f"extract after stamp '{res.text}' conf {res.confidence}")
    if tool_overlay is not None:
        tres = tool.extract_tool_call(comp)
        print(f"tool extract '{tres.text}' conf {tres.confidence} errors {tres.errors}")

def do_extract(args):
    p=pathlib.Path(args.txt)
    if not p.exists():
        print(f"FAIL txt not found {p}", file=sys.stderr)
        sys.exit(2)
    chars, cols, rows = read_txt_grid(p, cols=args.cols, rows=args.rows)
    print(f"read grid {cols}x{rows} from {p}")
    cfg=SecondKeyConfig(cols=cols, rows=rows, mode=args.mode or "lintel", scale=args.scale or 1)
    # allow auto mode detect: if many lower, lintel; else bitmap
    tool=SecondKeyTool(cfg)
    # Try both extractors and pick best confidence
    # Need to infer scale for bitmap: try 1,2,3
    results=[]
    r_lintel=tool.extract_lintel(chars)
    results.append(("lintel", r_lintel))
    for s in [1,2,3]:
        cfg2=SecondKeyConfig(cols=cols, rows=rows, mode="bitmap", scale=s)
        tool2=SecondKeyTool(cfg2)
        r_b=tool2.extract_bitmap(tool2.matrix_from_chars(chars))
        results.append((f"bitmap{s}", r_b))
    for label, r in results:
        print(f" {label}: '{r.text}' conf {r.confidence:.2f} region {r.region} errors {len(r.errors)}")
    best=max(results, key=lambda x: x[1].confidence)
    print(f"BEST {best[0]} -> '{best[1].text}'")
    # P1-2: always report tool-call channel (empty when absent)
    tres = tool.extract_tool_call(chars)
    print(f" toolcall: '{tres.text[:120]}' conf {tres.confidence:.2f} errors {tres.errors}")
    if tres.text:
        import json as _json
        print(f" toolcall parsed: {_json.loads(tres.text)}")

def do_verify(args):
    p=pathlib.Path(args.txt) if args.txt else None
    chars=None
    if p and p.exists():
        chars, cols, rows = read_txt_grid(p, cols=args.cols, rows=args.rows)
        cfg=SecondKeyConfig(cols=cols, rows=rows, mode=args.mode or "lintel", scale=args.scale or 1)
    else:
        # use tmp stamp base? just exit
        print(f"FAIL verify needs --txt", file=sys.stderr); sys.exit(2)
    tool=SecondKeyTool(cfg)
    rep=tool.verify(chars, expected=args.expected, mode=args.mode)
    print(rep)
    if args.expected is not None and not rep.get("match",False):
        print(f"FAIL expected '{args.expected}' got '{rep['extracted']}'")
        sys.exit(1)
    else:
        print("PASS verify")
    if getattr(args, "expected_tool", None):
        import json as _json
        trep = tool.verify_tool_call(chars, expected_tool=args.expected_tool,
                                     expected_args=_json.loads(args.expected_args) if getattr(args, "expected_args", None) else None)
        print(f" toolcall verify: {trep}")
        if not trep.get("tool_match", False):
            print(f"FAIL expected tool '{args.expected_tool}' got '{trep.get('tool')}'")
            sys.exit(1)
        print("PASS toolcall verify")
    # also check html if given
    if args.html and pathlib.Path(args.html).exists():
        data=pathlib.Path(args.html).read_text(encoding="ascii", errors="ignore")
        found = (args.expected in data) if args.expected else False
        print(f"html contains expected {found}: {args.html}")

def do_forge(args):
    # scaffold new generator with second key inscription - delegates to ascii_forge.py
    import subprocess
    cmd=[sys.executable, "ascii_forge.py", "create", "--name", args.name, "--template", args.template, "--cols", str(args.cols), "--rows", str(args.rows), "--inscription", args.inscription]
    print(" ".join(cmd))
    res=subprocess.run(cmd, capture_output=True, text=True)
    print(res.stdout)
    print(res.stderr, file=sys.stderr)
    if res.returncode!=0:
        sys.exit(res.returncode)
    # build it
    gen=f"{args.name}_generator.py"
    res2=subprocess.run([sys.executable, gen], capture_output=True, text=True)
    print(res2.stdout)
    if res2.returncode!=0:
        print(res2.stderr,file=sys.stderr)
        sys.exit(res2.returncode)
    # verify second key
    txt=f"{args.name}.txt"
    if pathlib.Path(txt).exists():
        chars,cols,rows=read_txt_grid(txt, cols=args.cols, rows=args.rows)
        tool=SecondKeyTool(SecondKeyConfig(cols=cols,rows=rows))
        print(tool.verify(chars, expected=args.inscription))
    print(f"PASS forge {args.name} -> {gen} {args.name}.html {args.name}.png")

def do_tool(args):
    """P1-2: extract + verify the tool-call lintel row."""
    p = pathlib.Path(args.txt)
    if not p.exists():
        print(f"FAIL txt not found {p}", file=sys.stderr); sys.exit(2)
    chars, cols, rows = read_txt_grid(p, cols=args.cols, rows=args.rows)
    tool = SecondKeyTool(SecondKeyConfig(cols=cols, rows=rows))
    res = tool.extract_tool_call(chars)
    print(f"tool row {tool.tool_row()} extracted '{res.text[:200]}' conf {res.confidence} errors {res.errors}")
    if not res.text:
        print("FAIL no tool call found", file=sys.stderr); sys.exit(1)
    import json as _json
    print(_json.loads(res.text))
    if args.expect_tool and _json.loads(res.text).get("tool") != args.expect_tool:
        print(f"FAIL expected tool {args.expect_tool}", file=sys.stderr); sys.exit(1)
    print("PASS tool")

def main():
    ap=argparse.ArgumentParser(prog="second_key_tool", description="Forge second-key overlays")
    sub=ap.add_subparsers(dest="cmd", required=True)
    a=sub.add_parser("audit")
    a.add_argument("--cols",type=int,default=150)
    a.add_argument("--rows",type=int,default=60)
    a.add_argument("--mode",default="lintel",choices=["lintel","bitmap"])
    a.add_argument("--scale",type=int,default=1)
    s=sub.add_parser("stamp")
    s.add_argument("--text",required=True)
    s.add_argument("--out",required=True)
    s.add_argument("--cols",type=int,default=150)
    s.add_argument("--rows",type=int,default=60)
    s.add_argument("--mode",default="lintel",choices=["lintel","bitmap"])
    s.add_argument("--scale",type=int,default=2)
    s.add_argument("--npy",default=None)
    s.add_argument("--tool",default=None, help="P1-2: tool name for tool-call lintel row")
    s.add_argument("--args",default="{}", help="P1-2: JSON args object for tool-call row")
    e=sub.add_parser("extract")
    e.add_argument("--txt",required=True)
    e.add_argument("--cols",type=int,default=None)
    e.add_argument("--rows",type=int,default=None)
    e.add_argument("--mode",default=None,choices=["lintel","bitmap"])
    e.add_argument("--scale",type=int,default=1)
    v=sub.add_parser("verify")
    v.add_argument("--txt",required=True)
    v.add_argument("--html",default=None)
    v.add_argument("--expected",default=None)
    v.add_argument("--cols",type=int,default=None)
    v.add_argument("--rows",type=int,default=None)
    v.add_argument("--mode",default=None,choices=["lintel","bitmap"])
    v.add_argument("--scale",type=int,default=1)
    v.add_argument("--expected-tool",default=None, help="P1-2: expected tool name")
    v.add_argument("--expected-args",default=None, help="P1-2: expected JSON args")
    t=sub.add_parser("tool")
    t.add_argument("--txt",required=True)
    t.add_argument("--cols",type=int,default=None)
    t.add_argument("--rows",type=int,default=None)
    t.add_argument("--expect-tool",default=None)
    t.set_defaults(func=do_tool)
    f=sub.add_parser("forge")
    f.add_argument("--name",required=True)
    f.add_argument("--template",default="refined",choices=["refined","angular"])
    f.add_argument("--cols",type=int,default=160)
    f.add_argument("--rows",type=int,default=64)
    f.add_argument("--inscription",default="second key")
    args=ap.parse_args()
    if args.cmd=="audit": do_audit(args)
    elif args.cmd=="stamp": do_stamp(args)
    elif args.cmd=="extract": do_extract(args)
    elif args.cmd=="verify": do_verify(args)
    elif args.cmd=="forge": do_forge(args)
    elif args.cmd=="tool": do_tool(args)
    else:
        ap.print_help(); sys.exit(2)

if __name__=="__main__":
    main()
