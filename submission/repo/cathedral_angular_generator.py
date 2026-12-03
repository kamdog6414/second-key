#!/usr/bin/env python3
"""
Angular gothic cathedral v3 - DARK AMBIENT REFINED
pure code+math, pure ASCII glyphs 0x20-0x7E only, no fonts.
Angular: razor spires, diagonal flying buttresses, star rose tracery,
vertical ribs, crocket pinnacles, deep night base, jewel glass glow.
Outputs: cathedral_angular.txt, cathedral_angular.html, cathedral_angular.png
Deterministic, no random.
"""
import math, hashlib, os, sys

OUT_TXT = "cathedral_angular.txt"
OUT_HTML = "cathedral_angular.html"
OUT_PNG = "cathedral_angular.png"

COLS = 160
ROWS = 64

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

def dist_to_segment(u, v, x0, y0, x1, y1):
    # squared distance to segment for angular buttress beams
    dx = x1 - x0
    dy = y1 - y0
    if dx == 0 and dy == 0:
        return math.hypot(u - x0, v - y0)
    t = max(0, min(1, ((u - x0)*dx + (v - y0)*dy) / (dx*dx + dy*dy)))
    px = x0 + t*dx
    py = y0 + t*dy
    return math.hypot(u - px, v - py)

def in_pentagon_point(u, v, cx, cy, w, h):
    if not in_rect(u, v, cx-w/2, cy-h/2, cx+w/2, cy+h/2):
        return False
    spring = cy - h/4
    if v >= spring:
        return True
    apex_v = cy - h/2
    t = (spring - v)/(spring - apex_v) if spring != apex_v else 0
    allowed_half = (w/2)*(1-t)
    return abs(u-cx) <= allowed_half

def in_star_rose(u, v, cx, cy):
    # angular star rose: 8-pointed star via max of two squares rotated 45deg
    dx = abs(u - cx); dy = abs(v - cy)
    # outer square
    r = 0.145
    square1 = (dx <= r and dy <= r)
    # rotated diamond
    diamond = (abs(dx + dy) <= r*1.25)
    # pointed star via union of squares + central
    if square1 and diamond:
        # central dense zone always
        if max(dx, dy) <= 0.11:
            return True
        # angular points reach further along diagonal axes
        ang = math.atan2(v-cy, u-cx)
        sector = int(round(ang/(math.pi/4))) % 8
        # alternating longer points
        if sector % 2 == 0:
            return True
        # short cardinals limited
        return r * 0.92 >= max(dx, dy)
    return (u-cx)**2 + (v-cy)**2 <= (r*0.98)**2 and max(dx,dy) <= r

def angular_mask(u, v):
    if in_rect(u, v, 0.32, 0.44, 0.68, 0.86):
        return True
    if in_triangle(u, v, 0.32, 0.44, 0.68, 0.44, 0.50, 0.22):
        return True
    if in_rect(u, v, 0.09, 0.14, 0.29, 0.86):
        return True
    if in_rect(u, v, 0.71, 0.14, 0.91, 0.86):
        return True
    if in_triangle(u, v, 0.09, 0.14, 0.29, 0.14, 0.19, 0.01):
        return True
    if in_triangle(u, v, 0.71, 0.14, 0.91, 0.14, 0.81, 0.01):
        return True
    # crocket pinnacles as angular diamonds + spirelets
    for (cx, cy, w, h) in [(0.11,0.08,0.028,0.13),(0.27,0.08,0.028,0.13),(0.73,0.08,0.028,0.13),(0.89,0.08,0.028,0.13)]:
        if in_rect(u, v, cx-w/2, cy, cx+w/2, cy+h):
            return True
        if in_triangle(u, v, cx-w/2, cy, cx+w/2, cy, cx, cy-0.06):
            return True
        # cross small finial
        if in_rect(u, v, cx-0.004, cy-0.085, cx+0.004, cy-0.05):
            return True
        if in_rect(u, v, cx-0.012, cy-0.075, cx+0.012, cy-0.068):
            return True
    # star rose body (angular replaced circle)
    if in_star_rose(u, v, 0.50, 0.44):
        return True
    # diagonal flying buttresses as thick angular beams (like reference)
    # left lower beam outer to clerestory
    if dist_to_segment(u, v, 0.085, 0.58, 0.335, 0.42) < 0.022:
        return True
    if dist_to_segment(u, v, 0.085, 0.46, 0.335, 0.36) < 0.016:
        return True
    if dist_to_segment(u, v, 0.915, 0.58, 0.665, 0.42) < 0.022:
        return True
    if dist_to_segment(u, v, 0.915, 0.46, 0.665, 0.36) < 0.016:
        return True
    # short links tower to nave
    if in_triangle(u, v, 0.29, 0.36, 0.32, 0.44, 0.29, 0.44):
        return True
    if in_triangle(u, v, 0.68, 0.36, 0.71, 0.44, 0.71, 0.44):
        return True
    return False

FEAT_BG=0
FEAT_STONE=1
FEAT_TRACERY=2
FEAT_ROSE_GLASS=3
FEAT_LANCET_GLASS=4
FEAT_DOOR=5
FEAT_SPIRE=6
FEAT_BUTTRESS=7
FEAT_TRIM=8
FEAT_LANCET_FRAME=9

def angular_feature(u, v):
    if not angular_mask(u, v):
        return FEAT_BG
    if in_triangle(u, v, 0.09, 0.14, 0.29, 0.14, 0.19, 0.01):
        # angular spire with cross bracing: side edges only, interior sparse
        # outer thin line via distance to edge: if near center vs edge
        # mark interior as spire but highlight edges via char choice later
        return FEAT_SPIRE
    if in_triangle(u, v, 0.71, 0.14, 0.91, 0.14, 0.81, 0.01):
        return FEAT_SPIRE
    for (cx, cy, w, h) in [(0.11,0.08,0.028,0.13),(0.27,0.08,0.028,0.13),(0.73,0.08,0.028,0.13),(0.89,0.08,0.028,0.13)]:
        if in_rect(u, v, cx-w/2, cy, cx+w/2, cy+h):
            return FEAT_SPIRE
        if in_triangle(u, v, cx-w/2, cy, cx+w/2, cy, cx, cy-0.06):
            return FEAT_SPIRE
        if in_rect(u, v, cx-0.004, cy-0.085, cx+0.004, cy-0.05):
            return FEAT_SPIRE
        if in_rect(u, v, cx-0.012, cy-0.075, cx+0.012, cy-0.068):
            return FEAT_SPIRE
    if in_rect(u, v, 0.497, 0.0, 0.503, 0.06):
        return FEAT_SPIRE
    if in_rect(u, v, 0.484, 0.02, 0.516, 0.028):
        return FEAT_SPIRE
    # buttress beams take priority after spires but before rose
    if dist_to_segment(u, v, 0.085, 0.58, 0.335, 0.42) < 0.022:
        # edge of beam is trim, center is buttress
        d = dist_to_segment(u, v, 0.085, 0.58, 0.335, 0.42)
        if d > 0.016:
            return FEAT_TRIM
        return FEAT_BUTTRESS
    if dist_to_segment(u, v, 0.085, 0.46, 0.335, 0.36) < 0.016:
        return FEAT_BUTTRESS
    if dist_to_segment(u, v, 0.915, 0.58, 0.665, 0.42) < 0.022:
        d = dist_to_segment(u, v, 0.915, 0.58, 0.665, 0.42)
        if d > 0.016:
            return FEAT_TRIM
        return FEAT_BUTTRESS
    if dist_to_segment(u, v, 0.915, 0.46, 0.665, 0.36) < 0.016:
        return FEAT_BUTTRESS
    if in_triangle(u, v, 0.29, 0.36, 0.32, 0.44, 0.29, 0.44):
        return FEAT_BUTTRESS
    if in_triangle(u, v, 0.68, 0.36, 0.71, 0.44, 0.71, 0.44):
        return FEAT_BUTTRESS
    # angular star rose -> tracery vs glass
    if in_star_rose(u, v, 0.50, 0.44):
        dx = u - 0.50; dy = v - 0.44
        r = math.hypot(dx, dy)
        ang = math.atan2(dy, dx)
        # outer stone ring via r threshold + angular star edge
        cheb = max(abs(dx), abs(dy))
        if r > 0.12 and cheb > 0.105:
            return FEAT_TRACERY
        # central oculus
        if r <= 0.038:
            petal = (ang % (math.pi/4))
            if petal < 0.055 or petal > (math.pi/4 - 0.055):
                return FEAT_TRACERY
            if abs(r-0.062) < 0.005:
                return FEAT_TRACERY
            if abs(r-0.084) < 0.004:
                return FEAT_TRACERY
            # angular inner diamond leads: diagonal intersection
            if abs(abs(dx)-abs(dy)) < 0.004 and r > 0.012:
                return FEAT_TRACERY
            return FEAT_ROSE_GLASS
        else:
            petal = (ang % (math.pi/4))
            if petal < 0.042 or petal > (math.pi/4 - 0.042):
                return FEAT_TRACERY
            if abs(r-0.062) < 0.005:
                return FEAT_TRACERY
            if abs(r-0.084) < 0.004:
                return FEAT_TRACERY
            # angular chevron leads: diamond lattice
            if abs(math.sin(ang*8)) > 0.94:
                return FEAT_TRACERY
            # streaks at 45deg diagonals
            if abs(abs(dx)-abs(dy)) < 0.0035 and r > 0.02:
                return FEAT_TRACERY
            return FEAT_ROSE_GLASS
    # lancets triple nave + twin tower stacks (angular mullions added)
    for cx, w in [(0.395,0.036),(0.605,0.036)]:
        if in_pentagon_point(u, v, cx, 0.64, w, 0.30):
            if in_pentagon_point(u, v, cx, 0.64, 0.026, 0.26):
                # angular mullion vertical line
                if abs(u - cx) < 0.0025:
                    return FEAT_TRACERY
                return FEAT_LANCET_GLASS
            else:
                return FEAT_LANCET_FRAME
    if in_pentagon_point(u, v, 0.50, 0.64, 0.036, 0.26):
        if in_star_rose(u, v, 0.50, 0.44):
            pass
        else:
            if in_pentagon_point(u, v, 0.50, 0.64, 0.026, 0.22):
                if abs(u - 0.50) < 0.0025:
                    return FEAT_TRACERY
                return FEAT_LANCET_GLASS
            else:
                return FEAT_LANCET_FRAME
    for cx in [0.19, 0.81]:
        if in_pentagon_point(u, v, cx, 0.54, 0.038, 0.19):
            if in_pentagon_point(u, v, cx, 0.54, 0.028, 0.15):
                if abs(u - cx) < 0.0022:
                    return FEAT_TRACERY
                return FEAT_LANCET_GLASS
            else:
                return FEAT_LANCET_FRAME
        if in_pentagon_point(u, v, cx, 0.30, 0.034, 0.17):
            if in_pentagon_point(u, v, cx, 0.30, 0.024, 0.13):
                return FEAT_LANCET_GLASS
            else:
                return FEAT_LANCET_FRAME
    if in_pentagon_point(u, v, 0.50, 0.80, 0.10, 0.18):
        if in_pentagon_point(u, v, 0.50, 0.80, 0.098, 0.175):
            pass
        else:
            return FEAT_TRIM
        if in_pentagon_point(u, v, 0.50, 0.80, 0.068, 0.15):
            if abs(u-0.50) < 0.003:
                return FEAT_TRIM
            # angular door studs
            if abs(math.sin(v*340)) > 0.88:
                return FEAT_TRIM
            return FEAT_DOOR
        else:
            return FEAT_TRIM
    if in_rect(u, v, 0.09, 0.32, 0.29, 0.335) or in_rect(u, v, 0.71, 0.32, 0.91, 0.335):
        return FEAT_TRIM
    if in_rect(u, v, 0.32, 0.54, 0.68, 0.552):
        return FEAT_TRIM
    if in_rect(u, v, 0.32, 0.44, 0.68, 0.45):
        return FEAT_TRIM
    # buttress cornice caps
    if in_rect(u, v, 0.075, 0.56, 0.095, 0.60):
        return FEAT_TRIM
    if in_rect(u, v, 0.905, 0.56, 0.925, 0.60):
        return FEAT_TRIM
    if in_rect(u, v, 0.09, 0.14, 0.105, 0.86) or in_rect(u, v, 0.275, 0.14, 0.29, 0.86) or in_rect(u, v, 0.71, 0.14, 0.725, 0.86) or in_rect(u, v, 0.885, 0.14, 0.91, 0.86):
        return FEAT_TRIM
    # vertical angular ribs (thin lines)
    for rx in [0.155, 0.225, 0.775, 0.845]:
        if abs(u - rx) < 0.003 and in_rect(u, v, rx-0.003, 0.14, rx+0.003, 0.86):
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
    feat = angular_feature(u, v)
    hhash = math.sin(u * 271.13 + v * 413.71) * 43758.5453123
    frac = abs(hhash - math.floor(hhash))
    course = 0.5 + 0.5*math.sin(v * 220.0)
    course2 = 0.5 + 0.5*math.sin(u * 280.0 + v*90.0)
    vert = 1.0 - v * 0.18
    if feat == FEAT_BG:
        hue = 0.58 + 0.02*math.sin(3*u + 2*v)
        s = 0.52
        val = 0.04 + 0.03*math.sin(5*u + 7*v) + 0.015*frac
        # dark ambient: even darker than v2, sparse but visible stars
        return hsv_to_rgb(hue, s, val)
    elif feat == FEAT_STONE:
        hue = 0.11 + 0.01*math.sin(22*u + 18*v)
        s = 0.16 + 0.10*frac
        val = (0.38 + 0.12*course*frac + 0.10*vert)
        if course > 0.92:
            val *= 0.78
        # diagonal hatch highlight on buttresses shadows
        if math.sin((u+v)*180) > 0.85:
            val *= 0.88
        return hsv_to_rgb(hue, s, max(0,min(1,val)))
    elif feat == FEAT_TRIM or feat == FEAT_LANCET_FRAME:
        hue = 0.10
        s = 0.14 + 0.08*frac
        val = 0.62 + 0.14*frac*course
        return hsv_to_rgb(hue, s, max(0,min(1,val)))
    elif feat == FEAT_TRACERY:
        hue = 0.10
        s = 0.20
        val = 0.72
        return hsv_to_rgb(hue, s, val)
    elif feat == FEAT_SPIRE or feat == FEAT_BUTTRESS:
        hue = 0.11 + 0.008*math.sin(28*u)
        s = 0.22
        val = 0.48 + 0.22*(1-v) + 0.05*frac
        return hsv_to_rgb(hue, s, max(0,min(1,val)))
    elif feat == FEAT_ROSE_GLASS:
        dx = u - 0.50; dy = v - 0.44
        r = math.hypot(dx, dy)
        ang = math.atan2(dy, dx)
        sector = int((ang + math.pi) / (math.pi/4)) % 8
        if r <= 0.038:
            ring = 0
        elif r <= 0.062:
            ring = 1
        elif r <= 0.084:
            ring = 2
        else:
            ring = 3
        choice = (sector + ring) % 4
        palette = [
            (0.985, 0.86, 0.78),
            (0.61, 0.84, 0.74),
            (0.38, 0.80, 0.62),
            (0.115, 0.86, 0.92),
        ]
        hue, s, val = palette[choice]
        val *= 0.94 + 0.18*frac
        if r <= 0.038:
            hue, s, val = 0.115, 0.88, 0.96
        # angular glow peaks at points
        if sector % 2 == 0 and r > 0.09:
            val = min(1.0, val+0.08)
        return hsv_to_rgb(hue, s, max(0,min(1,val)))
    elif feat == FEAT_LANCET_GLASS:
        if u < 0.45:
            base_hue = 0.985
        elif u > 0.55:
            base_hue = 0.61
        else:
            base_hue = 0.115
        t = (v - 0.45)/(0.85-0.45)
        t = max(0,min(1,t))
        hue = base_hue + 0.05*math.sin(10*v + 4*frac)
        s = 0.84 + 0.08*frac
        val = 0.72 + 0.20*math.sin(14*v + frac)
        if math.sin(u*320 + v*320) > 0.85:
            val = min(1.0, val+0.10)
        # angular mullion glow at top of each lancet (bright tip)
        if v < 0.52 and abs(u - 0.395) < 0.02 or abs(u - 0.605) < 0.02:
            val = min(1.0, val+0.06)
        return hsv_to_rgb(hue % 1.0, s, max(0,min(1,val)))
    elif feat == FEAT_DOOR:
        hue = 0.07
        s = 0.54
        val = 0.18 + 0.08*frac*course
        if math.sin(u*380) > 0.90:
            val *= 0.70
        return hsv_to_rgb(hue, s, max(0,min(1,val)))
    else:
        return hsv_to_rgb(0.11,0.16,0.52)

def field_orientation(u, v):
    feat = angular_feature(u, v)
    dx = u - 0.50
    dy = v - 0.44
    ang = math.atan2(dy, dx)
    ang_deg = math.degrees(ang)
    hhash = math.sin(u*127.1 + v*311.7)*43758.5453123
    frac = abs(hhash - math.floor(hhash)) - 0.5
    if feat == FEAT_BG:
        return 5.0*frac + 2.0*math.sin(6*u+4*v)
    elif feat == FEAT_STONE:
        base = 3.5*frac + 1.8*math.sin(u*30 + v*14)
        return base
    elif feat == FEAT_TRIM or feat == FEAT_LANCET_FRAME:
        return 1.8*frac
    elif feat == FEAT_TRACERY:
        rot = ang_deg * 0.30
        if rot > 40: rot = 40 + (rot-40)*0.18
        if rot < -40: rot = -40 + (rot+40)*0.18
        # angular variant: snap toward 45deg multiples for diagonals
        snap = round(rot/22.5)*22.5
        rot = rot*0.6 + snap*0.4
        return rot + 2.5*frac
    elif feat == FEAT_ROSE_GLASS:
        rot = ang_deg * 0.38
        if rot > 44: rot = 44 + (rot-44)*0.14
        if rot < -44: rot = -44 + (rot+44)*0.14
        return rot + frac*3.5
    elif feat == FEAT_LANCET_GLASS:
        # diagonal emphasis: slight tilt matching buttress angle at edges
        base_tilt = -4 if u < 0.32 or u > 0.68 else 4*frac
        return base_tilt + 4*frac + 2*math.sin(10*u)
    elif feat == FEAT_DOOR:
        return 1.2*frac
    elif feat == FEAT_SPIRE or feat == FEAT_BUTTRESS:
        base = 7*frac
        if feat == FEAT_BUTTRESS:
            # diagonal buttress beams at -35/+35 deg
            # left beam slopes up-right, right beam up-left
            if dist_to_segment(u, v, 0.085, 0.58, 0.335, 0.42) < 0.022 or dist_to_segment(u, v, 0.085, 0.46, 0.335, 0.36) < 0.016:
                base += -32
            elif dist_to_segment(u, v, 0.915, 0.58, 0.665, 0.42) < 0.022 or dist_to_segment(u, v, 0.915, 0.46, 0.665, 0.36) < 0.016:
                base += 32
            else:
                base += -18 if u < 0.5 else 18
        return base
    else:
        return 4*frac

def field_char(u, v):
    feat = angular_feature(u, v)
    hhash = math.sin(u*127.1 + v*311.7)*43758.5453123
    frac = abs(hhash - math.floor(hhash))
    eps = 0.006
    inside = angular_mask(u, v)
    edge = False
    for du,dv in [(eps,0),(-eps,0),(0,eps),(0,-eps)]:
        if angular_mask(u+du, v+dv) != inside:
            edge = True
            break
    if edge and inside:
        return "#"
    if feat == FEAT_BG:
        col = int(u*COLS)
        row = int(v*ROWS)
        if frac > 0.975:
            return "*"
        elif frac > 0.885:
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
            if (col + row*2) % 3 == 0:
                return " "
            choices = [".", ",", ":", ";", "~"]
            return choices[int(frac*5)%5]
    elif feat == FEAT_STONE:
        if math.sin(v*220) > 0.92:
            return "=" if frac>0.6 else "-"
        # angular diagonal strokes in stone
        diag = abs(math.sin((u+v)*220))
        if diag > 0.94 and frac > 0.5:
            return "/"
        if frac < 0.30:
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
            return "\\"
    elif feat == FEAT_TRIM:
        if frac < 0.42:
            return "#"
        elif frac < 0.68:
            return "@"
        elif frac < 0.84:
            return "%"
        else:
            return "W"
    elif feat == FEAT_TRACERY:
        # angular cross-hatch tracery lines
        return "#"
    elif feat == FEAT_ROSE_GLASS:
        dx = u-0.50; dy=v-0.44
        r=math.hypot(dx,dy)
        ang=math.atan2(dy,dx)
        d = math.sin(ang*8) * math.sin(r*170)
        # diamond petal cores
        chev = math.sin((abs(dx)+abs(dy))*180)
        if abs(d) > 0.86:
            return "o"
        if abs(chev) > 0.90 and r<0.11:
            return "/"
        if frac < 0.30:
            return "*"
        elif frac < 0.55:
            return "o"
        elif frac < 0.76:
            return "."
        else:
            return "x"
    elif feat == FEAT_LANCET_GLASS:
        # diagonal leading dominates
        if math.sin(u*330 - v*330) > 0.90:
            return "o"
        if math.sin(u*330 + v*330) > 0.90:
            return "o"
        # vertical mullion line handled as tracery, here glass cells
        if abs(u - 0.395) < 0.002 or abs(u - 0.605) < 0.002 or abs(u-0.19)<0.002 or abs(u-0.81)<0.002:
            return "#"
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
        # angular spire edges get diagonal hatch
        # if near edge of spire triangle, use slash
        if dist_to_segment(u, v, 0.09, 0.14, 0.19, 0.01) < 0.004 or dist_to_segment(u, v, 0.19, 0.01, 0.29, 0.14) < 0.004:
            return "/"
        if dist_to_segment(u, v, 0.71, 0.14, 0.81, 0.01) < 0.004 or dist_to_segment(u, v, 0.81, 0.01, 0.91, 0.14) < 0.004:
            return "\\"
        if frac < 0.40:
            return "#"
        elif frac < 0.60:
            return "/"
        elif frac < 0.76:
            return "\\"
        elif frac < 0.90:
            return "+"
        else:
            return "."
    else:
        return "#"

def second_key_overlay():
    grid = [[None]*COLS for _ in range(ROWS)]
    WORD = "angular"
    phr = "angular"
    lintel_r = int(0.72 * ROWS)
    start_c = (COLS - len(phr))//2
    for i,ch in enumerate(phr):
        gx = start_c + i
        if 0 <= gx < COLS and 0 <= lintel_r < ROWS:
            if ch!=' ':
                grid[lintel_r][gx] = ch
    for dx in range(-3, len(phr)+3):
        gx = start_c+dx
        for rr in [lintel_r-1, lintel_r+1]:
            if 0 <= gx < COLS and 0 <= rr < ROWS and grid[rr][gx] is None:
                grid[rr][gx] = "-"
    return grid, WORD

def compute_grid():
    overlay, _ = second_key_overlay()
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
                hue_ins = 0.125 + 0.02*math.sin(3*u+2*v)
                if ch == "-":
                    co = hsv_to_rgb(hue_ins, 0.58, 0.80)
                else:
                    co = hsv_to_rgb(hue_ins, 0.90, 0.94)
            ro = field_orientation(u, v)
            if is_overlay:
                ro = ro * 0.15
                if ch == "-":
                    ro = 0.0
            chars[r][c] = ch
            colors[r][c] = co
            rots[r][c] = ro
    return chars, colors, rots

def write_txt(chars):
    with open(OUT_TXT, "w", encoding="ascii", newline="\n") as f:
        f.write("CATHEDRAL - ANGULAR - DARK AMBIENT REFINED\n")
        f.write("pure ASCII (0x20-0x7E) only - every glyph ASCII, color/orient by math\n")
        f.write("angular: razor spires, diagonal flying buttresses, star rose, vertical ribs, dark night\n")
        f.write("\n")
        for r in range(ROWS):
            line = "".join(chars[r][c] for c in range(COLS))
            assert all(32 <= ord(ch) <= 126 for ch in line), f"non-ASCII at row {r}"
            f.write(line + "\n")
        f.write("\nEND - angular\n")

def write_html(chars, colors, rots):
    with open(OUT_HTML, "w", encoding="ascii", newline="\n") as f:
        f.write("<!DOCTYPE html>\n")
        f.write("<html><head><meta charset=\"ascii\">\n")
        f.write("<title>Cathedral Angular - dark ambient refined pure ASCII</title>\n")
        f.write("<style>body{background:#05070a;color:#fff;font-family:monospace;line-height:1.0;margin:0;padding:12px;}\n")
        f.write(".cell{display:inline-block;width:6.8px;height:11px;text-align:center;font-size:9px;}\n")
        f.write("pre{margin:0;}\n")
        f.write("</style></head><body>\n")
        f.write("<pre style=\"font-size:9px;letter-spacing:0px;\">\n")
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
                elif ch == "\\":
                    esc = "\\\\"
                else:
                    esc = ch
                rr, gg, bb = colors[r][c]
                ro = rots[r][c]
                f.write(f"<span class=\"cell\" style=\"color:rgb({rr},{gg},{bb});transform:rotate({ro:.1f}deg)\">{esc}</span>")
            f.write("\n")
        f.write("</pre>\n")
        f.write("<p style=\"color:#c8b18a;font-family:monospace;\">cathedral angular refined dark ambient with <b>angular</b> - pure ASCII math fields</p>\n")
        f.write("</body></html>\n")

def write_png(chars, colors, rots):
    from PIL import Image, ImageDraw
    TILE_W, TILE_H = 7, 11
    W = COLS * TILE_W
    H = ROWS * TILE_H
    img = Image.new("RGB", (W, H), (5, 7, 10))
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
    from PIL import ImageDraw as ID2, ImageFont as IF
    WORD = "angular"
    lintel_r = int(0.72 * ROWS)
    start_c = (COLS - len(WORD))//2
    overlay = Image.new("RGBA", (W, H), (0,0,0,0))
    od = ID2.Draw(overlay)
    patch_color = field_color(0.5, 0.72)
    dark = (int(patch_color[0]*0.55), int(patch_color[1]*0.55), int(patch_color[2]*0.55), 28)
    x0 = int((start_c-4)*TILE_W)
    x1 = int((start_c+len(WORD)+4)*TILE_W)
    y0 = int((lintel_r-1)*TILE_H)
    y1 = int((lintel_r+2)*TILE_H)
    od.rectangle([x0, y0, x1, y1], fill=dark)
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    font = IF.load_default()
    for i, ch in enumerate(WORD):
        cc = start_c + i
        if 0 <= cc < COLS and 0 <= lintel_r < ROWS:
            if ch==' ':
                continue
            r3,g3,b3 = hsv_to_rgb(0.125, 0.40, 0.99)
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
    for path in [OUT_TXT, OUT_HTML, "cathedral_angular_generator.py"]:
        with open(path, "rb") as f:
            data = f.read()
            non_ascii = [b for b in data if b > 126]
            if non_ascii:
                print(f"WARNING {path} contains non-ASCII bytes: {len(non_ascii)}", file=sys.stderr)
            else:
                print(f"{path}: ASCII-only verified ({len(data)} bytes)")
    txt = open(OUT_TXT, encoding="ascii").read()
    assert "angular" in txt, "angular not in TXT!"
    print("angular present in TXT")
    for p in [OUT_TXT, OUT_HTML, OUT_PNG]:
        print(f"{sha256(p)}  {p}  {os.path.getsize(p)} bytes")

if __name__ == "__main__":
    main()
