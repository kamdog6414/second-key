#!/usr/bin/env python3
"""Second Key live helper — real webcam via OpenCV -> 48x120 ASCII (BT.601 + normalize/gamma) at 30fps shared fifo for MeridianApp."""
import cv2, time, sys, pathlib
import numpy as np
W, H = 120, 48
CHARSET = list(" .:-=+*#%@")
LIVE = pathlib.Path("/tmp/meridian_live.txt")
COUNT = pathlib.Path("/tmp/meridian_live_count.txt")
CAMLOG = pathlib.Path("/tmp/meridian_cam.log")
_LUT = np.array([pow(i / 255.0, 0.65) for i in range(256)], dtype=np.float32)
_charset_arr = np.array(CHARSET, dtype="<U1")
RGB = pathlib.Path("/tmp/meridian_live_rgb.txt")
RGBBIN = pathlib.Path("/tmp/meridian_live_rgb.bin")
RGBPNG = pathlib.Path("/tmp/meridian_live_rgb.png")
frame_ctr=0
def ascii_for(color):
    global frame_ctr
    frame_ctr+=1
    # Fast: gray-first (1-channel) then resize — saves 3x vs color resize; overlay disabled keeps 30fps clean
    gray_full = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray_full, (W, H), interpolation=cv2.INTER_LINEAR)
    # Keep small variable for compatibility
    gray = small
    f = gray.astype("float32")
    lo, hi = float(f.min()), float(f.max())
    if hi > lo:
        f = (f - lo) / (hi - lo) * 255.0
    f = _LUT[f.astype("uint8")]
    idx = np.clip((f * 9.0 + 0.5).astype("uint8"), 0, 9)
    grid = _charset_arr[idx]
    lines = ["".join(row) for row in grid]
    # RGB disabled - clean ASCII 30fps path (no overlay, color remains ink/teal)
    return "\n".join(lines)
def stamp(txt, key):
    lines = txt.split("\n")
    r = int(0.70 * H)
    s = f" {key.lower()} "
    start = (W - len(s)) // 2
    if 0 <= r < H:
        lst = list(lines[r][:W].ljust(W))
        for i,ch in enumerate(s):
            if 0 <= start+i < W:
                lst[start+i] = ch
        lines[r] = "".join(lst)
        for rr in (r-1, r+1):
            if 0 <= rr < H:
                rr2 = list(lines[rr])
                for c in range(start-2, start+len(s)+2):
                    if 0 <= c < W and rr2[c] == " ":
                        rr2[c] = "-"
                lines[rr] = "".join(rr2)
    return "\n".join(lines)
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        CAMLOG.write_text("opencv camera not opened\n")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
    cap.set(cv2.CAP_PROP_FPS, 60)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    target = 1.0/60.0
    last = 0.0
    frames = 0
    t0 = time.time()
    try:
        while True:
            now = time.time()
            if now - last < target:
                time.sleep(0.002)
                continue
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.02)
                continue
            txt = stamp(ascii_for(frame), "second key")
            LIVE.write_text(txt)
            frames += 1
            last = now
            if now - t0 >= 1.0:
                fps = int(frames / (now - t0 + 1e-9))
                COUNT.write_text(f"liveFrames={frames} fps={fps} real via OpenCV\n")
                CAMLOG.write_text(f"liveFrames={frames} fps={fps} real via OpenCV\n")
                frames = 0
                t0 = now
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()

if __name__ == "__main__":
    main()
