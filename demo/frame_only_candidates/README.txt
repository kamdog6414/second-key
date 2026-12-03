Frame-only candidates (offline, zero Ember calls, written 2026-12-02 ~3:20 PM PST).
FINDING: Freeciv UI text (status panel: Year / Gold) is NOT legible through the 48x120 ASCII recipe, and not through 216 cols either
(light-on-parchment text, ~11 px tall). Plain BT.601 luminance erases it (status_crop_48x120_plain_luminance.txt, full_screen_T101_48x120.txt).
Large print IS legible: board_7Q4K_direct_48x120.txt (screen capture of a big-font readout board) reads TURN 101 / GOLD 0 / KEY 7Q4K.
board_7Q4K_simcam_48x120.txt (SIMULATED camera view, screen = ~60% of frame width) is marginal; a real camera test is still needed.
The PNGs/ASCII here are synthetic renders, NOT captures of SAT. make_readout_board.py makes more; pass a new nonce at capture time.
