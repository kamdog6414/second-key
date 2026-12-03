# SECOND KEY — Spec (lab/second_key)

## Purpose

Dual-channel ASCII carrier: Channel A = vision density field (cathedral/vault math), Channel B = second-key text overlay (readable ASCII inscription) in same HxW grid. Both share ASCII 0x20-0x7E discipline, same delimiter, same codec normalization. Encoder in `ascii_video_encoder/encoder.py` reads combined carrier; projection splits vision vs text embeddings.

## Current implementation (in cathedral_generator.py)

- `second_key_overlay()` returns HxW grid of `None` or char, at lintel r= int(0.70*ROWS), start_c = (COLS - len(phr))//2, phrase literal "second key" (lowercase), overlaid char-for-char, with '-' rule above/below (gold). Visual gold hue 0.125, ro 0.18*field, PNG upright crisp overlay with alpha 28 plinth.

- Verified: `cathedral.txt` line 46 contains `secondokey` (density X-wall bleed but literal substring "second key" findable via text extraction between '.' markers). Receipt: `receipts/cathedral-second-key/RECEIPT.txt`.

## Planned 5x7 bitmap second-key (PRINCIPLES.md §5)

PRINCIPLES describes a 5x7 bitmap per letter, scaled with math grid, per-cell color/rot from fields, not literal characters. The legacy v1 used X-wall overlay (60 cols) causing washed contrast and `ssss/eeee` repetition. Refined fixed to single lintel row. This tool implements full 5x7 for future glyph-accurate crafting:

- Font `FONT_5x7`: 7 rows x 5 cols, bit 1 = stroke, 0 = empty. Covers A-Z, 0-9, space, hyphen '-', apostrophe, period. Values ASCII 0x20-0x7E only when rendered as bitmap '#'/'.' .

- `overlay_text_bitmap()` composites glyph bitmaps into rect band (h=7*scale, w=5*scale per glyph +1 space), at integer lattice, no font file, deterministic.

- `overlay` list -> `None` for pass-through, else glyph char mapped via `CHARSET_DENSITY[ round(v*9) ]` or literal ASCII glyph if `literal=True`.

- For extraction: `extract_bitmap()` thresholds float matrix >0.35, slices glyph cells, template-matches each 5x7 against `FONT_5x7` via Hamming distance, best match wins, errors flagged.

## Grid geometry

- COLS=150 ROWS=60 legacy; encoder default 120x48 (48 height, 120 width). Scale factor adjusts: `scale = max(1, floor(min(COLS/ (5*len+1), ROWS/7)) )` but lintel mode uses scale=1 single-row literal (crisp legibility).

- Temporal: `ForgeAdapter.build_video_frames(hold=6, morph=8)` holds 6 frames, morph 8 via float lerp, title card. Second key band remains flush across holds for stability (GRU reads stable stroke vs varying density).

## ASCII discipline

- All outputs byte <=126, charset `" .,;:~-=+*/\\<>#%@&MW"` (20) or `" .:-=+*#%@` (10) for encoder. Overlay chars must be in allowed set; bitmap uses '#' and ' ' internally but final lattice maps to density ramp for final rendering and retains literal chars for TXT legibility when `literal_mode`.

- Deterministic: no rand, no network, stdlib only + PIL for PNG.

## Interfaces (second_key_tool.py)

```
SecondKeyTool(COLS, ROWS)
  font = FONT_5x7
  overlay_bitmap_phrase(text, center_r, center_c, scale)
  stamp_lintel(text) -> overlay (legacy single-row)
  composite(base_chars, overlay) -> chars
  encode_to_codec(chars, codec) -> float matrix
  extract_from_grid(chars|matrix, region) -> str via matching
  verify(txt_path, html_path, png_path, expected) -> report
```

CLI: `audit-ramp`, `stamp --text "second key"`, `extract --txt cathedral.txt`, `verify --expected "second key"`, `forge --cols 150 --rows 60 --inscription`, `receipt`.

## Verification

- `python3 second_key_tool.py audit`
- `python3 second_key_tool.py stamp --text "second key" --out /tmp/second_key.txt --cols 150 --rows 60`
- `python3 second_key_tool.py extract --txt /Users/yourfirstmemory/lab/cathedral.txt`
- `python3 -m ascii_video_encoder.cli audit --height 48 --width 120`
