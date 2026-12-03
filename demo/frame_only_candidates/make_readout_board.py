#!/usr/bin/env python3
"""Frame-only evidence candidate (offline, zero API calls): a large-print 'readout board' that stays legible at 48x120.
Facts come from the overnight T101 state.json (turn, gold) plus a random NONCE that exists in no receipt, so only the frame can settle it.
Same encoder recipe as the overnight cam_ascii (BT.601, gamma 0.65, min/max, ' .:-=+*#%@')."""
import sys, secrets, numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
CH = " .:-=+*#%@"
def enc(im, rows=48, cols=120, gamma=0.65):
    a = np.asarray(im.convert("RGB").resize((cols, rows), Image.BOX), dtype=np.float32)
    y = 0.299*a[..., 0] + 0.587*a[..., 1] + 0.114*a[..., 2]; n = (y-y.min())/max(y.max()-y.min(), 1e-6); n = np.power(n, gamma)
    idx = np.clip((n*9).round().astype(int), 0, 9); return "\n".join("".join(CH[i] for i in r) for r in idx) + "\n"
def board(lines, font_path, px=150, size=(1366, 768)):
    f = ImageFont.truetype(font_path, px); im = Image.new("RGB", size, (8, 8, 8)); d = ImageDraw.Draw(im)
    for i, t in enumerate(lines): d.text((60, 20 + i*245), t, font=f, fill=(255, 255, 255))
    return im
if __name__ == "__main__":
    font = sys.argv[1]; nonce = sys.argv[2] if len(sys.argv) > 2 else secrets.token_hex(2).upper()
    lines = ["TURN 101", "GOLD 0", "KEY " + nonce]
    scr = board(lines, font); scr.save("board_%s.png" % nonce)
    open("board_%s_direct_48x120.txt" % nonce, "w").write(enc(scr))
    cam = Image.new("RGB", (640, 480), (0, 0, 0)); cam.paste(scr.resize((400, 225), Image.LANCZOS), (120, 125)); cam = cam.filter(ImageFilter.GaussianBlur(1.0))
    cam.save("board_%s_simcam.png" % nonce); open("board_%s_simcam_48x120.txt" % nonce, "w").write(enc(cam))
    print(nonce)
