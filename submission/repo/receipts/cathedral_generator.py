#!/usr/bin/env python3
"""
Cathedral generator v2 - REFINED GOTHIC
pure code+math, pure ASCII glyphs 0x20-0x7E only, no fonts.
Color/orientation from math fields, refined gothic (pointed arches, lancets, rose tracery,
 flying buttresses, pinnacles, stone courses, stained glass jewel palette).
Outputs: cathedral.txt, cathedral.html, cathedral.png
Deterministic, no random.
"""
import math, hashlib, datetime, os, sys

OUT_TXT = "cathedral.txt"
OUT_HTML = "cathedral.html"
OUT_PNG = "cathedral.png"

COLS = 150
ROWS = 60

CHARSET = " .,;:~-=+*/\\<>#%@&MW"
assert all(32 <= ord(c) <= 126 for c in CHARSET)

def in_rect(u, v, x0, y0, x1, y1):
    return x0 <= u <= x1 and y0 <= v <= y1

def in_circle(u, v, cx, cy, r):
    return (u - cx)**2 + (v - cy)**2 <= r**2

def in_triangle(u, v, x0, y0, x1, y1, x2, y2):
    def sign(px, py, ax, ay, bx, by):
        return (px - bx)*(ay - by) - (ax - bx)*(py - by)
    d1 = sign(u, v, x0, y0, x1, y1)
    d2 = sign(u, v, x1, y1, x2, y2)
    d3 = sign(u, v, x2, y2, x0, y0)
    has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
    has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
    return not (has_neg and has_pos)

def in_pentagon_point(u,v,cx,cy,w,h):
    # pointed arch shape: rect minus corners + apex triangle
    # simplified: if inside rect width and below springing, plus triangle above
    if not in_rect(u,v,cx-w/2,cy-h/2,cx+w/2,cy+h/2):
        return False
    # springing at cy - h/4
    spring = cy - h/4
    if v >= spring:
        return True
    # pointed top: two lines to apex
    # left and right slopes
    apex_v = cy - h/2
    # width shrinks linearly from w at spring to 0 at apex
    t = (spring - v)/(spring - apex_v) if spring!=apex_v else 0
    allowed_half = (w/2)*(1-t)
    return abs(u-cx) <= allowed_half

def cathedral_mask(u, v):
    # nave body
    if in_rect(u, v, 0.32, 0.42, 0.68, 0.84):
        return True
    # steep gable roof
    if in_triangle(u, v, 0.32, 0.42, 0.68, 0.42, 0.50, 0.20):
        return True
    # twin towers - taller, narrower for verticality
    if in_rect(u, v, 0.09, 0.12, 0.29, 0.84):
        return True
    if in_rect(u, v, 0.71, 0.12, 0.91, 0.84):
        return True
    # main spires - tall pointed
    if in_triangle(u, v, 0.09, 0.12, 0.29, 0.12, 0.19, 0.01):
        return True
    if in_triangle(u, v, 0.71, 0.12, 0.91, 0.12, 0.81, 0.01):
        return True
    # pinnacles at tower corners (small spires)
    for (cx, cy, w, h) in [(0.11,0.08,0.03,0.12),(0.27,0.08,0.03,0.12),(0.73,0.08,0.03,0.12),(0.89,0.08,0.03,0.12)]:
        if in_rect(u, v, cx-w/2, cy, cx+w/2, cy+h):
            return True
        if in_triangle(u, v, cx-w/2, cy, cx+w/2, cy, cx, cy-0.05):
            return True
    # rose window outer
    if in_circle(u, v, 0.50, 0.42, 0.145):
        return True
    # flying buttresses - diagonal links tower to nave (approximated as triangles)
    if in_triangle(u, v, 0.29, 0.34, 0.32, 0.42, 0.29, 0.42):
        return True
    if in_triangle(u, v, 0.68, 0.34, 0.71, 0.42, 0.71, 0.42):
        return True
    if in_rect(u, v, 0.285, 0.30, 0.325, 0.38):
        return True
    if in_rect(u, v, 0.675, 0.30, 0.715, 0.38):
        return True
    return False

# refined feature IDs
FEAT_BG=0
FEAT_STONE=1
FEAT_TRACERY=2  # rose stone lattice
FEAT_ROSE_GLASS=3
FEAT_LANCET_GLASS=4
FEAT_DOOR=5
FEAT_SPIRE=6
FEAT_BUTTRESS=7
FEAT_TRIM=8
FEAT_LANCET_FRAME=9

CX, CY = 0.50, 0.50

def cathedral_feature(u, v):
    # background first
    if not cathedral_mask(u, v):
        # still need to know if near outline for highlight? treat as bg
        return FEAT_BG
    # spires / pinnacles
    if in_triangle(u, v, 0.09, 0.12, 0.29, 0.12, 0.19, 0.01):
        return FEAT_SPIRE
    if in_triangle(u, v, 0.71, 0.12, 0.91, 0.12, 0.81, 0.01):
        return FEAT_SPIRE
    for (cx, cy, w, h) in [(0.11,0.08,0.03,0.12),(0.27,0.08,0.03,0.12),(0.73,0.08,0.03,0.12),(0.89,0.08,0.03,0.12)]:
        if in_rect(u, v, cx-w/2, cy, cx+w/2, cy+h):
            return FEAT_SPIRE
        if in_triangle(u, v, cx-w/2, cy, cx+w/2, cy, cx, cy-0.05):
            return FEAT_SPIRE
    # cross on top of central gable
    if in_rect(u, v, 0.497, 0.0, 0.503, 0.055):
        return FEAT_SPIRE
    if in_rect(u, v, 0.485, 0.02, 0.515, 0.028):
        return FEAT_SPIRE
    # flying buttresses
    if in_triangle(u, v, 0.29, 0.34, 0.32, 0.42, 0.29, 0.42):
        return FEAT_BUTTRESS
    if in_triangle(u, v, 0.68, 0.34, 0.71, 0.42, 0.71, 0.42):
        return FEAT_BUTTRESS
    if in_rect(u, v, 0.285, 0.30, 0.325, 0.38):
        return FEAT_BUTTRESS
    if in_rect(u, v, 0.675, 0.30, 0.715, 0.38):
        return FEAT_BUTTRESS
    # rose window - layered
    dx = u - 0.50
    dy = v - 0.42
    r = math.hypot(dx, dy)
    if r <= 0.145:
        # outer ring stone tracery
        if r > 0.12:
            return FEAT_TRACERY
        # inner glass with lead lattice: 8 petals + oculus
        ang = math.atan2(dy, dx)
        # oculus center
        if r <= 0.042:
            # lead lattice for oculus: cross
            # if near cardinal/ordinal lines, tracery
            # angle sectors: 8 divisions
            petal = (ang % (math.pi/4))  # 0..45 deg modulo
            # thin lead lines: if petal < 0.07 or close to edge
            if petal < 0.06 or petal > (math.pi/4 - 0.06):
                return FEAT_TRACERY
            # also show circular lead at half radius
            if abs(r-0.07) < 0.006:
                return FEAT_TRACERY
            if abs(r-0.095) < 0.005:
                return FEAT_TRACERY
            return FEAT_ROSE_GLASS
        else:
            # annulus 0.042<r<=0.12
            # petal divisions + radial leads + concentric leads
            petal = (ang % (math.pi/4))
            if petal < 0.045 or petal > (math.pi/4 - 0.045):
                return FEAT_TRACERY
            if abs(r-0.07) < 0.005:
                return FEAT_TRACERY
            if abs(r-0.095) < 0.004:
                return FEAT_TRACERY
            return FEAT_ROSE_GLASS
    # lancet windows - triple in nave, twin in towers
    # nave left tall lancet
    if in_pentagon_point(u,v,0.395,0.62,0.038,0.28):
        # inner glass inset 15% narrower
        if in_pentagon_point(u,v,0.395,0.62,0.028,0.24):
            return FEAT_LANCET_GLASS
        else:
            return FEAT_LANCET_FRAME
    if in_pentagon_point(u,v,0.605,0.62,0.038,0.28):
        if in_pentagon_point(u,v,0.605,0.62,0.028,0.24):
            return FEAT_LANCET_GLASS
        else:
            return FEAT_LANCET_FRAME
    # central nave lancet behind rose would be hidden but keep
    if in_pentagon_point(u,v,0.50,0.62,0.038,0.24):
        # but rose overlaps top, keep as glass only if not rose
        if in_circle(u,v,0.50,0.42,0.145):
            pass
        else:
            if in_pentagon_point(u,v,0.50,0.62,0.028,0.20):
                return FEAT_LANCET_GLASS
            else:
                return FEAT_LANCET_FRAME
    # tower lancets - two stacked
    for cx in [0.19, 0.81]:
        if in_pentagon_point(u,v,cx,0.52,0.04,0.18):
            if in_pentagon_point(u,v,cx,0.52,0.03,0.14):
                return FEAT_LANCET_GLASS
            else:
                return FEAT_LANCET_FRAME
        if in_pentagon_point(u,v,cx,0.28,0.036,0.16):
            if in_pentagon_point(u,v,cx,0.28,0.026,0.12):
                return FEAT_LANCET_GLASS
            else:
                return FEAT_LANCET_FRAME
    # doorway with multiple recessed arches (nested)
    if in_pentagon_point(u,v,0.50,0.78,0.10,0.18):
        # outer archivolt trim
        if in_pentagon_point(u,v,0.50,0.78,0.098,0.175):
            pass
        else:
            return FEAT_TRIM
        # inner door panels
        if in_pentagon_point(u,v,0.50,0.78,0.068,0.15):
            # double door split
            if abs(u-0.50) < 0.003:
                return FEAT_TRIM
            return FEAT_DOOR
        else:
            return FEAT_TRIM
    # stone trim horizontal bands (string courses, cornice)
    # cornice at tower mid and nave clerestory
    if in_rect(u,v,0.09,0.30,0.29,0.315) or in_rect(u,v,0.71,0.30,0.91,0.315):
        return FEAT_TRIM
    if in_rect(u,v,0.32,0.52,0.68,0.532):
        return FEAT_TRIM
    if in_rect(u,v,0.32,0.42,0.68,0.43):
        return FEAT_TRIM
    # quoins at corners
    if in_rect(u,v,0.09,0.12,0.105,0.84) or in_rect(u,v,0.275,0.12,0.29,0.84) or in_rect(u,v,0.71,0.12,0.725,0.84) or in_rect(u,v,0.885,0.12,0.91,0.84):
        return FEAT_TRIM
    return FEAT_STONE

def hsv_to_rgb(h, s, v):
    i = int(h * 6)
    f = (h * 6) - i
    p = v * (1 - s)
    q = v * (1 - f * s)
    t = v * (1 - (1 - f) * s)
    i = i % 6
    if i == 0: r, g, b = v, t, p
    elif i == 1: r, g, b = q, v, p
    elif i == 2: r, g, b = p, v, t
    elif i == 3: r, g, b = p, q, v
    elif i == 4: r, g, b = t, p, v
    else: r, g, b = v, p, q
    return (int(round(r*255)), int(round(g*255)), int(round(b*255)))

def field_color(u, v):
    feat = cathedral_feature(u, v)
    # hash for per-cell variation (deterministic)
    hhash = math.sin(u * 271.13 + v * 413.71) * 43758.5453123
    frac = abs(hhash - math.floor(hhash))
    # stone course shading: horizontal ashlar lines
    course = 0.5 + 0.5*math.sin(v * 220.0)  # fine masonry
    course2 = 0.5 + 0.5*math.sin(u * 280.0 + v*90.0)
    # vertical gradient for stone: lighter near top
    vert = 1.0 - v * 0.18
    if feat == FEAT_BG:
        # deep night sky, slightly varied by sin waves to avoid flat noise, but very muted
        # hue 0.62 blue, low value ~0.08-0.13, sparse stars via hash threshold but keep color dark
        hue = 0.62 + 0.03*math.sin(3*u + 2*v)
        s = 0.48
        # value low, with very faint wave modulation
        val = 0.07 + 0.04*math.sin(5*u + 7*v) + 0.02*frac
        # occasional star brightening if hash very high, but still dim - not used for color choice beyond tiny bump
        return hsv_to_rgb(hue, s, val)
    elif feat == FEAT_STONE:
        hue = 0.11 + 0.012*math.sin(20*u + 15*v)
        s = 0.14 + 0.08*frac
        val = (0.58 + 0.14*course*frac + 0.08*vert) # 0.58-0.80 range
        # edge darkening via course line
        if course > 0.92:
            val *= 0.82
        return hsv_to_rgb(hue, s, max(0,min(1,val)))
    elif feat == FEAT_TRIM or feat == FEAT_LANCET_FRAME:
        hue = 0.10
        s = 0.12 + 0.06*frac
        val = 0.82 + 0.10*frac*course
        return hsv_to_rgb(hue, s, max(0,min(1,val)))
    elif feat == FEAT_TRACERY:
        hue = 0.10
        s = 0.18
        val = 0.88
        return hsv_to_rgb(hue, s, val)
    elif feat == FEAT_SPIRE or feat == FEAT_BUTTRESS:
        hue = 0.11 + 0.01*math.sin(30*u)
        s = 0.20
        val = 0.68 + 0.18*(1-v) + 0.06*frac  # lighter toward tip
        # pinnacle highlight near apex
        return hsv_to_rgb(hue, s, max(0,min(1,val)))
    elif feat == FEAT_ROSE_GLASS:
        # jewel palette alternating by sector/ring
        dx = u - 0.50; dy = v - 0.42
        r = math.hypot(dx, dy)
        ang = math.atan2(dy, dx)
        # sector index 0..7
        sector = int((ang + math.pi) / (math.pi/4)) % 8
        # ring index
        if r <= 0.042:
            ring = 0
        elif r <= 0.07:
            ring = 1
        elif r <= 0.095:
            ring = 2
        else:
            ring = 3
        choice = (sector + ring) % 4
        # map 0 ruby,1 sapphire,2 emerald,3 amber but mostly ruby/sapphire for rose
        palette = [
            (0.985, 0.84, 0.62), # ruby
            (0.61, 0.82, 0.68),  # sapphire
            (0.38, 0.78, 0.55),  # emerald
            (0.115, 0.84, 0.86), # amber
        ]
        hue, s, val = palette[choice]
        # add inner glow variation
        val *= 0.92 + 0.16*frac
        # central oculus more amber
        if r <= 0.042:
            hue, s, val = 0.115, 0.86, 0.88
        return hsv_to_rgb(hue, s, max(0,min(1,val)))
    elif feat == FEAT_LANCET_GLASS:
        # tall lancet: vertical gradient amber->ruby with sapphire tips, choose hue by y position and cx
        # use x to pick jewel tone per window: alternate ruby/sapphire/amber
        if u < 0.45:
            base_hue = 0.985
        elif u > 0.55:
            base_hue = 0.61
        else:
            base_hue = 0.115
        # vertical blend: top more sapphire, middle ruby, bottom amber
        t = (v - 0.45)/(0.85-0.45)  # 0 top, 1 bottom approx
        t = max(0,min(1,t))
        # blend factor via sin: offset hue slightly by sin
        hue = base_hue + 0.04*math.sin(8*v + 3*frac)
        # add interlaced diamond lead pattern would be char lattice, color stays jewel
        s = 0.80 + 0.10*frac
        val = 0.68 + 0.22*math.sin(12*v + frac)  # shimmer
        # quarry diamond lightening
        if math.sin(u*340 + v*340) > 0.85:
            val = min(1.0, val+0.12)
        return hsv_to_rgb(hue % 1.0, s, max(0,min(1,val)))
    elif feat == FEAT_DOOR:
        hue = 0.07
        s = 0.52
        val = 0.26 + 0.10*frac*course
        # wood plank vertical: darker grooves
        if math.sin(u*400) > 0.92:
            val *= 0.75
        return hsv_to_rgb(hue, s, max(0,min(1,val)))
    else:
        return hsv_to_rgb(0.11,0.15,0.70)

def field_orientation(u, v):
    feat = cathedral_feature(u, v)
    dx = u - 0.50
    dy = v - 0.42
    ang = math.atan2(dy, dx)
    # degree for radial fields
    ang_deg = math.degrees(ang)
    hhash = math.sin(u*127.1 + v*311.7)*43758.5453123
    frac = abs(hhash - math.floor(hhash)) - 0.5
    if feat == FEAT_BG:
        # near-horizontal star specks, slight jitter
        return 6.0*frac + 3.0*math.sin(6*u+4*v)
    elif feat == FEAT_STONE:
        # upright with subtle ashlar shear
        base = 4.0*frac + 2.0*math.sin(u*28 + v*12)
        # near corners/quoins more upright
        return base
    elif feat == FEAT_TRIM or feat == FEAT_LANCET_FRAME:
        return 2.0*frac  # almost upright for mouldings
    elif feat == FEAT_TRACERY:
        # radial spokes: orientation along radius (for lattice)
        # rotate so glyph strokes follow spoke: ang+90? Map to -80..80 clamped
        # For SVG/PNG the glyph rotation is decorative; use ang*0.3 clamped
        rot = ang_deg * 0.28
        # clamp to keep readable
        if rot > 38: rot = 38 + (rot-38)*0.2
        if rot < -38: rot = -38 + (rot+38)*0.2
        return rot + 3*frac
    elif feat == FEAT_ROSE_GLASS:
        # radial orientation inside glass petals - follow petal direction
        rot = ang_deg * 0.35
        if rot > 42: rot = 42 + (rot-42)*0.15
        if rot < -42: rot = -42 + (rot+42)*0.15
        return rot + frac*4
    elif feat == FEAT_LANCET_GLASS:
        # vertical glass with diamond lead - keep upright
        return 5*frac + 3*math.sin(10*u)
    elif feat == FEAT_DOOR:
        return 1.5*frac  # door panels upright
    elif feat == FEAT_SPIRE or feat == FEAT_BUTTRESS:
        # point upward, buttresses diagonal: shift by -18 deg
        base = 8*frac
        if feat == FEAT_BUTTRESS:
            # slope angle ~ -30 deg for left, +30 for right? use u position
            base += -22 if u < 0.5 else 22
        return base
    else:
        return 5*frac

def field_char(u, v):
    feat = cathedral_feature(u, v)
    hhash = math.sin(u*127.1 + v*311.7)*43758.5453123
    frac = abs(hhash - math.floor(hhash))
    # edge detection for stone outline
    eps = 0.007
    inside = cathedral_mask(u, v)
    edge = False
    for du,dv in [(eps,0),(-eps,0),(0,eps),(0,-eps)]:
        if cathedral_mask(u+du, v+dv) != inside:
            edge = True
            break
    if edge and inside:
        return "#"
    if feat == FEAT_BG:
        # sparse stars: hash threshold, more breathing space
        # only ~12% cells have a dot, rest space/comma faint
        # To keep grid packed but background not overwhelming, map frac
        # every cell still ASCII, but majority dim '.' ',' with spaces interleaved
        # Use deterministic pattern: (col+row*3)%9
        col = int(u*COLS)
        row = int(v*ROWS)
        # star field: few bright stars
        if frac > 0.97:
            return "*"
        elif frac > 0.88:
            return "."
        elif frac > 0.78:
            return ","
        elif frac > 0.68:
            return ":"
        elif frac > 0.60:
            return "~"
        elif frac > 0.55:
            return " "
        else:
            # mostly space for night sky depth
            if (col + row*2) % 3 == 0:
                return " "
            choices = [".", ",", ":", ";", "~"]
            return choices[int(frac*5)%5]
    elif feat == FEAT_STONE:
        # ashlar stone texture: course lines indicated by '.' and '=' faintly
        # Use suites: mostly stone chars but maintain density
        # course line when sin(v*220) near top
        if math.sin(v*220) > 0.92:
            return "=" if frac>0.6 else "-"
        if math.sin(u*280+v*90) > 0.93:
            return "|" if False else "." # keep ASCII; '|' is ASCII but we map to '.' for consistent charset
        # varied stone charset with weighting toward '#','+','-'
        # pick via hash
        if frac < 0.28:
            return "#"
        elif frac < 0.48:
            return "+"
        elif frac < 0.62:
            return "="
        elif frac < 0.74:
            return "-"
        elif frac < 0.86:
            return "."
        else:
            return "/"
    elif feat == FEAT_TRIM:
        # trim lighter, denser
        if frac < 0.45:
            return "#"
        elif frac < 0.70:
            return "@"
        elif frac < 0.85:
            return "%"
        else:
            return "W"
    elif feat == FEAT_TRACERY:
        return "#"
    elif feat == FEAT_ROSE_GLASS:
        # diamond lattice: use 'o','*','x' but avoid random; choose by sector pattern
        dx = u-0.50; dy=v-0.42
        r=math.hypot(dx,dy)
        ang=math.atan2(dy,dx)
        # checker diamond based on sin product >0 gives bright pane
        d = math.sin(ang*8) * math.sin(r*180)
        # accent where diamond crosses
        if abs(d) > 0.88:
            return "o"
        if frac < 0.32:
            return "*"
        elif frac < 0.58:
            return "o"
        elif frac < 0.78:
            return "."
        else:
            return "x"
    elif feat == FEAT_LANCET_GLASS:
        # lancet diamond leading: diagonal lattice
        if math.sin(u*340 + v*340) > 0.90:
            return "o"
        if math.sin(u*340 - v*340) > 0.90:
            return "o"
        choices = ".,:-_*"
        return choices[int(frac*len(choices))%len(choices)]
    elif feat == FEAT_DOOR:
        if frac < 0.55:
            return "#"
        elif frac < 0.80:
            return "%"
        else:
            return "@"
    elif feat == FEAT_SPIRE or feat == FEAT_BUTTRESS:
        # stone with vertical grain
        if frac < 0.42:
            return "#"
        elif frac < 0.62:
            return "/"
        elif frac < 0.78:
            return "\\"
        elif frac < 0.90:
            return "+"
        else:
            return "."
    else:
        return "#"

def second_key_overlay():
    # REFINED: inscription band is a single crisp gold line across the doorway lintel,
    # not a 14-row magnified bitmap wall. The previous bitmap showed ssss/eeee repetition.
    # Now we place only the literal phrase letters (single height) so stone behind shows through.
    grid = [[None]*COLS for _ in range(ROWS)]
    WORD = "second key"
    phr = "second key"
    # inscription sits on doorway lintel: just below door arch springing (~v 0.68-0.70)
    # row index mapping: v = (r+0.5)/ROWS => r ~ v*ROWS
    # lintel row at v ~0.70 => r ~ 41-42 for ROWS=60
    lintel_r = int(0.70 * ROWS)
    start_c = (COLS - len(phr))//2
    for i,ch in enumerate(phr):
        gx = start_c + i
        if 0 <= gx < COLS and 0 <= lintel_r < ROWS:
            if ch!=' ':
                grid[lintel_r][gx] = ch
    # thin gold rule above and below text (1 cell line, pure ASCII '-')
    for dx in range(-2, len(phr)+2):
        gx = start_c+dx
        for rr in [lintel_r-1, lintel_r+1]:
            if 0 <= gx < COLS and 0 <= rr < ROWS and grid[rr][gx] is None:
                grid[rr][gx] = "-"
    return grid

def compute_grid():
    overlay = second_key_overlay()
    chars = [[None]*COLS for _ in range(ROWS)]
    colors = [[None]*COLS for _ in range(ROWS)]
    rots = [[None]*COLS for _ in range(ROWS)]
    for r in range(ROWS):
        v = (r + 0.5) / ROWS
        for c in range(COLS):
            u = (c + 0.5) / COLS
            is_overlay = overlay[r][c] is not None
            ch = overlay[r][c] if is_overlay else field_char(u, v)
            co = field_color(u, v)
            if is_overlay:
                # gothic gold inscription: deep gold, high saturation, bright, math-modulated slightly
                hue_ins = 0.125 + 0.02*math.sin(3*u+2*v)
                # underline dash gets slightly paler gold
                if ch == "-":
                    co = hsv_to_rgb(hue_ins, 0.55, 0.78)
                else:
                    co = hsv_to_rgb(hue_ins, 0.88, 0.90)
                # dash vs letter distinct value already
            ro = field_orientation(u, v)
            if is_overlay:
                # keep inscription upright for legibility (still math field but flattened)
                ro = ro * 0.18
                if ch == "-":
                    ro = 0.0
            chars[r][c] = ch
            colors[r][c] = co
            rots[r][c] = ro
    return chars, colors, rots

def write_txt(chars):
    with open(OUT_TXT, "w", encoding="ascii", newline="\n") as f:
        f.write("CATHEDRAL - SECOND KEY - REFINED GOTHIC\n")
        f.write("pure ASCII (0x20-0x7E) only - every glyph ASCII, color/orient by math\n")
        f.write("refined: pointed arches, rose tracery, lancets, flying buttresses, pinnacles, stone courses\n")
        f.write("\n")
        for r in range(ROWS):
            line = "".join(chars[r][c] for c in range(COLS))
            assert all(32 <= ord(ch) <= 126 for ch in line), f"non-ASCII at row {r}"
            f.write(line + "\n")
        f.write("\nEND - second key\n")

def write_html(chars, colors, rots):
    with open(OUT_HTML, "w", encoding="ascii", newline="\n") as f:
        f.write("<!DOCTYPE html>\n")
        f.write("<html><head><meta charset=\"ascii\">\n")
        f.write("<title>Cathedral - second key - refined gothic pure ASCII</title>\n")
        f.write("<style>body{background:#07090e;color:#fff;font-family:monospace;line-height:1.0;margin:0;padding:12px;}\n")
        f.write(".cell{display:inline-block;width:7.5px;height:12px;text-align:center;font-size:10px;}\n")
        f.write("pre{margin:0;}\n")
        f.write("</style></head><body>\n")
        f.write("<pre style=\"font-size:10px;letter-spacing:0px;\">\n")
        for r in range(ROWS):
            f.write(f"<!-- row {r} -->\n")
            for c in range(COLS):
                ch = chars[r][c]
                if ch == "<":
                    esc = "&lt;"
                elif ch == ">":
                    esc = "&gt;"
                elif ch == "&":
                    esc = "&amp;"
                else:
                    esc = ch
                rr, gg, bb = colors[r][c]
                ro = rots[r][c]
                f.write(f"<span class=\"cell\" style=\"color:rgb({rr},{gg},{bb});transform:rotate({ro:.1f}deg)\">{esc}</span>")
            f.write("\n")
        f.write("</pre>\n")
        f.write("<p style=\"color:#d8c08a;font-family:monospace;\">cathedral refined gothic with <b>second key</b> - pure ASCII glyphs, math fields for color and orientation</p>\n")
        f.write("</body></html>\n")

def write_png(chars, colors, rots):
    from PIL import Image, ImageDraw
    TILE_W, TILE_H = 8, 13
    W = COLS * TILE_W
    H = ROWS * TILE_H
    img = Image.new("RGB", (W, H), (7, 9, 14))
    for r in range(ROWS):
        for c in range(COLS):
            ch = chars[r][c]
            rr, gg, bb = colors[r][c]
            ro = rots[r][c]
            tile = Image.new("RGBA", (TILE_W, TILE_H), (0,0,0,0))
            d = ImageDraw.Draw(tile)
            from PIL import ImageFont
            font = ImageFont.load_default()
            try:
                bbox = d.textbbox((0,0), ch, font=font)
                tw = bbox[2]-bbox[0]
                th = bbox[3]-bbox[1]
            except:
                tw, th = 5, 7
            tx = (TILE_W - tw)//2
            ty = (TILE_H - th)//2
            d.text((tx, ty), ch, fill=(rr, gg, bb, 255), font=font)
            rotated = tile.rotate(ro, resample=Image.BILINEAR, expand=False)
            x0 = c * TILE_W
            y0 = r * TILE_H
            img.paste(rotated, (x0, y0), rotated)
    # subtle gothic inscription plinth highlight: faint lintel panel (alpha 30) behind gold line
    from PIL import ImageDraw as ID2, ImageFont as IF
    WORD = "second key"
    lintel_r = int(0.70 * ROWS)
    start_c = (COLS - len(WORD))//2
    overlay = Image.new("RGBA", (W, H), (0,0,0,0))
    od = ID2.Draw(overlay)
    patch_color = field_color(0.5, 0.70)
    dark = (int(patch_color[0]*0.6), int(patch_color[1]*0.6), int(patch_color[2]*0.6), 28)
    x0 = int((start_c-4)*TILE_W)
    x1 = int((start_c+len(WORD)+4)*TILE_W)
    y0 = int((lintel_r-1)*TILE_H)
    y1 = int((lintel_r+2)*TILE_H)
    od.rectangle([x0, y0, x1, y1], fill=dark)
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    # redraw literal crisp on top with upright gold-white
    font = IF.load_default()
    for i, ch in enumerate(WORD):
        cc = start_c + i
        if 0 <= cc < COLS and 0 <= lintel_r < ROWS:
            if ch==' ':
                continue
            r3,g3,b3 = hsv_to_rgb(0.125, 0.36, 0.99)
            tile2 = Image.new("RGBA", (TILE_W, TILE_H), (0,0,0,0))
            td = ID2.Draw(tile2)
            bbox = td.textbbox((0,0), ch, font=font)
            tw = bbox[2]-bbox[0]
            th = bbox[3]-bbox[1]
            td.text(((TILE_W-tw)//2, (TILE_H-th)//2), ch, fill=(r3,g3,b3,255), font=font)
            img.paste(tile2, (cc*TILE_W, lintel_r*TILE_H), tile2)
    img.save(OUT_PNG, "PNG")

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()

def main():
    chars, colors, rots = compute_grid()
    write_txt(chars)
    write_html(chars, colors, rots)
    write_png(chars, colors, rots)
    for path in [OUT_TXT, OUT_HTML, "cathedral_generator.py"]:
        with open(path, "rb") as f:
            data = f.read()
            non_ascii = [b for b in data if b > 126]
            if non_ascii:
                print(f"WARNING {path} contains non-ASCII bytes: {len(non_ascii)}", file=sys.stderr)
            else:
                print(f"{path}: ASCII-only verified ({len(data)} bytes)")
    txt = open(OUT_TXT, encoding="ascii").read()
    assert "second key" in txt, "second key not in TXT!"
    print("second key present in TXT")
    # extra checks for refined receipt
    # count distinct colors/angles will be printed by receipt script
    for p in [OUT_TXT, OUT_HTML, OUT_PNG]:
        print(f"{sha256(p)}  {p}  {os.path.getsize(p)} bytes")

if __name__ == "__main__":
    main()
