"""Gym equipment modelled from primitives.

Each kind is a function returning a Geo (local geometry grouped by
material).  Local frames: Z up, the user side is +Y unless noted; bars and
handles run along local X.  build() turns a Geo into Blender objects under
one empty; per frame the empty gets a world matrix.
"""
import math

import numpy as np

STEEL = ("steel", (0.62, 0.63, 0.65), 0.28, 1.0)
DARKSTEEL = ("darksteel", (0.16, 0.165, 0.175), 0.35, 0.6)
FRAME = ("frame", (0.055, 0.058, 0.064), 0.42, 0.35)
PAD = ("pad", (0.022, 0.023, 0.026), 0.5, 0.0)
RUBBER = ("rubber", (0.03, 0.031, 0.034), 0.72, 0.0)
WOOD = ("wood", (0.46, 0.31, 0.17), 0.62, 0.0)
BALL = ("ball", (0.42, 0.47, 0.53), 0.45, 0.0)
MEDBALL = ("medball", (0.07, 0.075, 0.085), 0.6, 0.0)
BAND = ("band", (0.09, 0.27, 0.62), 0.55, 0.0)
ROPE = ("rope", (0.19, 0.17, 0.14), 0.85, 0.0)
STRAP = ("strap", (0.035, 0.035, 0.04), 0.7, 0.0)
GREY = ("grey", (0.32, 0.33, 0.35), 0.5, 0.0)
MAT = ("mat", (0.11, 0.14, 0.18), 0.8, 0.0)
PVC = ("pvc", (0.62, 0.45, 0.28), 0.5, 0.0)      # wooden dowel tone: reads against the light floor
WALL = ("wall", (0.78, 0.785, 0.79), 0.9, 0.0)
SCREEN = ("screen", (0.02, 0.025, 0.03), 0.2, 0.0)

PLATE_R = 0.225


class Geo:
    def __init__(self):
        self.parts = {}

    def _add(self, mat, v, f):
        P = self.parts.setdefault(mat, [[], [], 0])
        P[0].append(v)
        P[1].extend([[i + P[2] for i in face] for face in f])
        P[2] += len(v)

    def box(self, mat, c, size, R=None):
        sx, sy, sz = np.asarray(size) / 2
        v = np.array([[x, y, z] for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)])
        if R is not None:
            v = v @ np.asarray(R).T
        v = v + np.asarray(c)
        f = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
        self._add(mat, v, f)

    def cyl(self, mat, p0, p1, r, n=16, cap=True, r1=None):
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        a = p1 - p0
        L = np.linalg.norm(a)
        if L < 1e-6:
            return
        a /= L
        u = np.cross(a, [0, 0, 1] if abs(a[2]) < 0.9 else [1, 0, 0])
        u /= np.linalg.norm(u)
        w = np.cross(a, u)
        r1 = r if r1 is None else r1
        ang = np.linspace(0, 2 * math.pi, n, endpoint=False)
        ring = np.outer(np.cos(ang), u) + np.outer(np.sin(ang), w)
        v = np.concatenate([p0 + r * ring, p1 + r1 * ring])
        f = [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
        if cap:
            f.append(list(range(n))[::-1])
            f.append(list(range(n, 2 * n)))
        self._add(mat, v, f)

    def tube(self, mat, pts, r, n=10):
        for a, b in zip(pts[:-1], pts[1:]):
            self.cyl(mat, a, b, r, n=n, cap=True)
        for p in pts[1:-1]:
            self.sphere(mat, p, r, seg=n, rings=5)

    def sphere(self, mat, c, r, seg=24, rings=12, scale=(1, 1, 1), zmin=-1.0):
        v, f = [], []
        lats = np.linspace(-math.pi / 2, math.pi / 2, rings + 1)
        lats = lats[np.sin(lats) >= zmin - 1e-9] if zmin > -1 else lats
        if zmin > -1:
            lats = np.concatenate([[math.asin(zmin)], lats[lats > math.asin(zmin)]])
        for la in lats:
            for k in range(seg):
                lo = 2 * math.pi * k / seg
                v.append([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
        nr = len(lats)
        for i in range(nr - 1):
            for k in range(seg):
                a, b = i * seg + k, i * seg + (k + 1) % seg
                f.append([a, b, b + seg, a + seg])
        if zmin > -1:
            f.append(list(range(seg))[::-1])
        v = np.array(v) * r * np.asarray(scale) + np.asarray(c)
        self._add(mat, v, f)

    def torus(self, mat, c, R, r, axis=(0, 0, 1), seg=32, sides=10, arc=2 * math.pi, start=0.0):
        axis = np.asarray(axis, float) / np.linalg.norm(axis)
        u = np.cross(axis, [0, 0, 1] if abs(axis[2]) < 0.9 else [1, 0, 0])
        u /= np.linalg.norm(u)
        w = np.cross(axis, u)
        closed = arc >= 2 * math.pi - 1e-6
        ns = seg if closed else seg + 1
        v = []
        for i in range(ns):
            a = start + arc * i / seg
            cdir = math.cos(a) * u + math.sin(a) * w
            for j in range(sides):
                b = 2 * math.pi * j / sides
                v.append(np.asarray(c) + (R + r * math.cos(b)) * cdir + r * math.sin(b) * axis)
        f = []
        for i in range(seg):
            i2 = (i + 1) % ns if closed else i + 1
            for j in range(sides):
                j2 = (j + 1) % sides
                f.append([i * sides + j, i2 * sides + j, i2 * sides + j2, i * sides + j2])
        self._add(mat, np.array(v), f)

    def merge(self, other, M=None):
        for mat, (vs, fs, n) in other.parts.items():
            v = np.concatenate(vs)
            if M is not None:
                v = v @ M[:3, :3].T + M[:3, 3]
            self._add(mat, v, fs)


def Mx(pos=(0, 0, 0), R=None):
    M = np.eye(4)
    if R is not None:
        M[:3, :3] = R
    M[:3, 3] = pos
    return M


def rz(deg):
    t = math.radians(deg)
    return np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])


def rx(deg):
    t = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(t), -math.sin(t)], [0, math.sin(t), math.cos(t)]])


def ry(deg):
    t = math.radians(deg)
    return np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]])


# ---------------------------------------------------------------- free weights
def plate(g, x, r=PLATE_R, th=0.055, axis_sign=1):
    g.cyl(RUBBER, (x, 0, 0), (x + axis_sign * th, 0, 0), r, n=40)
    g.cyl(STEEL, (x - axis_sign * 0.004, 0, 0), (x + axis_sign * (th + 0.004), 0, 0), 0.05, n=20)


def barbell(plates=1, length=2.2, plate_r=PLATE_R, **_):
    g = Geo()
    g.cyl(STEEL, (-0.66, 0, 0), (0.66, 0, 0), 0.0145, n=14)
    for s in (-1, 1):
        g.cyl(STEEL, (s * 0.66, 0, 0), (s * 0.70, 0, 0), 0.04, n=18)
        g.cyl(STEEL, (s * 0.70, 0, 0), (s * length / 2, 0, 0), 0.025, n=18)
        x = 0.705
        for k in range(plates):
            th = 0.06 if plate_r >= 0.2 else 0.035
            g.cyl(RUBBER, (s * x, 0, 0), (s * (x + th), 0, 0), plate_r if k == 0 else plate_r * 0.85, n=40)
            x += th + 0.003
        g.cyl(DARKSTEEL, (s * x, 0, 0), (s * (x + 0.035), 0, 0), 0.034, n=16)
    return g


def ezbar(plates=1, **_):
    g = Geo()
    pts = [(-0.62, 0, 0), (-0.3, 0, 0), (-0.22, 0, 0.025), (-0.14, 0, -0.012), (-0.06, 0, 0.0),
           (0.06, 0, 0.0), (0.14, 0, -0.012), (0.22, 0, 0.025), (0.3, 0, 0), (0.62, 0, 0)]
    g.tube(STEEL, [np.array(p) for p in pts], 0.0145)
    for s in (-1, 1):
        g.cyl(STEEL, (s * 0.38, 0, 0), (s * 0.42, 0, 0), 0.035, n=16)
        g.cyl(RUBBER, (s * 0.425, 0, 0), (s * 0.465, 0, 0), 0.15, n=32)
        g.cyl(DARKSTEEL, (s * 0.47, 0, 0), (s * 0.5, 0, 0), 0.03, n=14)
    return g


def dumbbell(head=0.062, out=0.165, **_):
    """Hex dumbbell, handle along X centred on the origin (the grip point).  out: from the middle of the handle to the end of a head."""
    g = Geo()
    g.cyl(STEEL, (-0.075, 0, 0), (0.075, 0, 0), 0.0155, n=14)
    for s in (-1, 1):
        g.cyl(RUBBER, (s * 0.068, 0, 0), (s * out, 0, 0), head, n=6)
        g.cyl(STEEL, (s * 0.066, 0, 0), (s * 0.072, 0, 0), 0.024, n=14)
    return g


def kettlebell(k=1.0, **_):
    """Handle along X at the origin (grip), bell hangs toward -Z.  k: a smaller bell under the same handle."""
    g = Geo()
    r = 0.105 * k
    g.sphere(RUBBER, (0, 0, -0.06 - r), r, scale=(1, 1, 0.95), zmin=-0.8)
    g.tube(RUBBER, [np.array(p) for p in [(-0.065, 0, -0.1), (-0.07, 0, -0.035), (-0.045, 0, 0.0),
                                           (0.045, 0, 0.0), (0.07, 0, -0.035), (0.065, 0, -0.1)]], 0.0165, n=12)
    return g


def medball(r=0.115, **_):
    g = Geo()
    g.sphere(MEDBALL, (0, 0, 0), r, seg=28, rings=14)
    return g


def plate_held(r=0.17, th=0.04, **_):
    """A single plate, its axis along Y."""
    g = Geo()
    g.cyl(RUBBER, (0, -th / 2, 0), (0, th / 2, 0), r, n=40)
    g.cyl(STEEL, (0, -th / 2 - 0.004, 0), (0, th / 2 + 0.004, 0), 0.03, n=16)
    return g


def slider(r=0.085, **_):
    """A gliding disc for one heel, flat on the floor."""
    g = Geo()
    g.cyl(RUBBER, (0, 0, 0.001), (0, 0, 0.010), r, n=32)
    g.cyl(STEEL, (0, 0, 0.010), (0, 0, 0.012), r * 0.80, n=32)
    return g


def cable_bar(length=0.52, **_):
    """Straight cable attachment: knurled bar, end collars, centre swivel."""
    g = Geo()
    g.cyl(STEEL, (-length / 2, 0, 0), (length / 2, 0, 0), 0.0145, n=14)
    for s in (-1, 1):
        g.cyl(DARKSTEEL, (s * (length / 2 - 0.03), 0, 0), (s * length / 2, 0, 0), 0.022, n=14)
    g.cyl(DARKSTEEL, (0, 0, 0), (0, 0, 0.05), 0.012, n=10)
    return g


def pvc(length=1.5, **_):
    g = Geo()
    g.cyl(PVC, (-length / 2, 0, 0), (length / 2, 0, 0), 0.016, n=12)
    return g


def trapbar(grip=0.29, **_):
    """The six-sided frame a person stands in: 60 cm from the front rail to the rear one, so that neither thighs nor buttocks touch it."""
    g = Geo()
    hexr, deep = 0.42, 0.30
    pts = [np.array(p) for p in ((hexr, 0, 0), (hexr / 2, deep, 0), (-hexr / 2, deep, 0), (-hexr, 0, 0), (-hexr / 2, -deep, 0), (hexr / 2, -deep, 0), (hexr, 0, 0))]
    g.tube(STEEL, pts, 0.016)
    e = deep * (hexr - grip) / (hexr / 2)
    for s in (-1, 1):
        g.cyl(STEEL, (s * grip, -e, 0), (s * grip, e, 0), 0.017, n=12)  # handles along Y, from edge to edge of the frame
        g.cyl(STEEL, (s * hexr, 0, 0), (s * 0.85, 0, 0), 0.025, n=14)
        g.cyl(RUBBER, (s * 0.5, 0, 0), (s * 0.56, 0, 0), PLATE_R, n=40)
    return g


def landmine_bar(length=1.9, tbar=None, **_):
    """Bar from origin (pivot end) along +X; sleeve with plate at the far end.  tbar: distance of the hands from the pivot - a close handle
    there, one grip on either side of the bar, and two plates in front of it (0: the plates alone)."""
    g = Geo()
    g.cyl(STEEL, (0, 0, 0), (length - 0.35, 0, 0), 0.0145, n=12)
    g.cyl(STEEL, (length - 0.35, 0, 0), (length, 0, 0), 0.025, n=14)
    if tbar is not None:
        for s in (-1, 1) if tbar else ():
            g.cyl(STEEL, (tbar - 0.07, s * 0.048, 0), (tbar + 0.07, s * 0.048, 0), 0.0135, n=14)
            for e in (-0.07, 0.07):
                g.cyl(STEEL, (tbar + e, s * 0.048, 0), (tbar + e, 0, 0), 0.008, n=10)
        for x0 in (length - 0.17, length - 0.115):
            g.cyl(RUBBER, (x0, 0, 0), (x0 + 0.05, 0, 0), 0.130 if tbar else 0.105, n=48)
        return g
    g.cyl(RUBBER, (length - 0.33, 0, 0), (length - 0.28, 0, 0), 0.115, n=32)
    return g


def landmine_base(**_):
    g = Geo()
    g.box(FRAME, (0, 0, 0.01), (0.3, 0.3, 0.02))
    g.cyl(FRAME, (0, 0, 0.0), (0, 0, 0.07), 0.04)
    return g


# ------------------------------------------------------------------ benches
def bench(length=1.2, height=0.44, incline=0.0, decline=0.0, seat=True, back=0.82, post=0.75, **_):
    """Flat / incline / decline bench.  Pad top at `height`, long axis along Y.
    The head end is -Y.  incline: back pad angle (deg) raised at the -Y end,
    pivot at y=-0.05.  decline: whole pad tilted head-down."""
    g = Geo()
    th = 0.065
    w = 0.28
    if incline > 0:
        seat_len = 0.36
        if seat:
            g.box(PAD, (0, 0.17, height - th / 2), (w, seat_len, th))
            g.cyl(FRAME, (0, 0.17, height - th), (0, 0.17, 0.06), 0.03)
        else:
            g.cyl(FRAME, (0, 0.02, height - th - 0.03), (0, 0.10, 0.06), 0.03)
        back_len = back
        R = rx(-incline)
        piv = np.array([0, -0.02, height])
        c = piv + R @ np.array([0, -back_len / 2, -th / 2])
        g.box(PAD, c, (w, back_len, th), R)
        top = piv + R @ np.array([0, -back_len * post, -th])
        g.cyl(FRAME, top, (0, top[1], 0.05), 0.025)
        g.box(FRAME, (0, -0.105, 0.03), (0.06, 0.75, 0.06))
        g.box(FRAME, (0, 0.24, 0.03), (0.42, 0.06, 0.06))
        g.box(FRAME, (0, -0.45, 0.03), (0.42, 0.06, 0.06))
    elif decline > 0:
        R = rx(decline)
        c = np.array([0, 0.0, height])
        g.box(PAD, c + R @ np.array([0, -0.022, -th / 2]), (w, length - 0.044, th), R)                  # it ends before the bent knees
        high = c + R @ np.array([0, length / 2, -th])
        low = c + R @ np.array([0, -length / 2, -th])
        g.cyl(FRAME, high, (0, high[1], 0.05), 0.03)
        g.cyl(FRAME, low, (0, low[1], 0.05), 0.03)
        g.box(FRAME, (0, 0, 0.03), (0.06, length, 0.06))
        roll = c + R @ np.array([0, length / 2 + 0.050, 0.044])                                         # under the knees that hang over the end
        g.cyl(FRAME, high, roll + np.array([0, 0, -0.04]), 0.022)
        g.cyl(PAD, roll + np.array([-0.18, 0, 0]), roll + np.array([0.18, 0, 0]), 0.055, n=20)
    else:
        g.box(PAD, (0, 0, height - th / 2), (w, length, th))
        for y in (-length / 2 + 0.12, length / 2 - 0.12):
            g.cyl(FRAME, (0, y, height - th), (0, y, 0.05), 0.03)
            g.box(FRAME, (0, y, 0.025), (0.42, 0.06, 0.05))
        g.box(FRAME, (0, 0, height - th - 0.03), (0.06, length - 0.2, 0.05))
    return g


def preacher(height=0.62, foot=0.0, foot_y=0.3, **_):
    g = Geo()
    g.box(PAD, (0, 0.0, height), (0.32, 0.32, 0.07))  # seat at -Y side
    R = rx(-50)
    c = np.array([0, 0.33, 1.02])
    g.box(PAD, c, (0.44, 0.34, 0.07), R)
    g.cyl(FRAME, (0, 0.0, height - 0.04), (0, 0.0, 0.05), 0.035)
    g.cyl(FRAME, (0, 0.38, 0.95), (0, 0.38, 0.05), 0.035)
    g.box(FRAME, (0, 0.2, 0.03), (0.5, 0.7, 0.05))
    if foot:     # foot bar in front of the seat post
        g.box(DARKSTEEL, (0, foot_y, foot), (0.42, 0.14, 0.03))
        g.cyl(FRAME, (0, foot_y, foot - 0.015), (0, foot_y, 0.05), 0.02)
    return g


def roman_chair(angle=45, leg=0.76, h=0.80, thick=0.085, **_):
    """45-degree back extension bench.  Origin: the middle of the hip pad's face, the user leans on it facing +Y, his legs go down and back
    along the frame.  leg: from there down to the ankles, h: height of the pad over the floor, thick: how far the leg's axis lies off the pad."""
    g = Geo()
    d = np.array([0.0, math.cos(math.radians(angle)), math.sin(math.radians(angle))])     # up along the legs
    n = np.array([0.0, -d[2], d[1]])                                                       # off the pad, towards the user
    R = rx(angle)                                                                          # local Y along the legs, local Z off the pad
    for x in (-0.115, 0.115):
        g.box(PAD, x * np.array([1, 0, 0]) - n * 0.045, (0.17, 0.24, 0.09), R)             # two pads with a gap
    ank = -d * leg + n * thick
    sole = ank - d * 0.092
    g.box(DARKSTEEL, sole - d * 0.012 - n * 0.05, (0.40, 0.022, 0.32), R)                  # plate under the soles, square to the legs
    for s in (-1, 1):
        g.cyl(PAD, ank + d * 0.055 + n * 0.095 + np.array([s * 0.05, 0, 0]), ank + d * 0.055 + n * 0.095 + np.array([s * 0.19, 0, 0]), 0.045, n=20)     # rollers behind the ankles
    g.cyl(STEEL, ank + d * 0.055 + n * 0.095 - np.array([0.19, 0, 0]), ank + d * 0.055 + n * 0.095 + np.array([0.19, 0, 0]), 0.014, n=12)
    low = sole - d * 0.03 - n * 0.10
    g.cyl(FRAME, -n * 0.13 + d * 0.02, low, 0.032)                                         # the beam under the legs
    g.cyl(FRAME, ank + d * 0.055 + n * 0.095, low + d * 0.09, 0.018)
    fl = np.array([0.0, 0.0, -h + 0.03])
    g.cyl(FRAME, -n * 0.13, np.array([0, (-n * 0.13)[1] + 0.10, -h + 0.03]), 0.032)         # front post
    g.cyl(FRAME, low, np.array([0, low[1] - 0.04, -h + 0.03]), 0.030)                      # rear post
    y0, y1 = low[1] - 0.12, 0.30
    g.box(FRAME, np.array([0, (y0 + y1) / 2, -h + 0.03]), (0.07, y1 - y0, 0.05))
    for y in (y0, y1):
        g.box(FRAME, np.array([0, y, -h + 0.03]), (0.52, 0.07, 0.05))
    for s in (-1, 1):                                                                      # grips beside the pad
        g.cyl(FRAME, np.array([s * 0.03, 0, 0]) - n * 0.12, np.array([s * 0.27, 0.02, 0.0]) - n * 0.10, 0.014)
        g.cyl(RUBBER, np.array([s * 0.27, 0.02, 0.0]) - n * 0.10, np.array([s * 0.27, 0.02, 0.0]) - n * 0.10 + d * 0.13, 0.017)
    return g


def plyo_box(size=(0.6, 0.5, 0.5), **_):
    g = Geo()
    g.box(WOOD, (0, 0, size[2] / 2), size)
    return g


def step(height=0.2, **_):
    g = Geo()
    g.box(GREY, (0, 0, height / 2), (0.8, 0.36, height))
    return g


def mat(**_):
    g = Geo()
    g.box(MAT, (0, 0, 0.004), (0.62, 1.85, 0.008))
    return g


def wall(**_):
    g = Geo()
    g.box(WALL, (0, -0.05, 1.3), (2.2, 0.1, 2.6))
    return g


def stability_ball(r=0.33, **_):
    g = Geo()
    g.sphere(BALL, (0, 0, r), r, seg=36, rings=18)
    return g


def bosu(**_):
    g = Geo()
    g.sphere(BALL, (0, 0, 0.03), 0.32, scale=(1, 1, 0.6), zmin=0.0)
    g.cyl(RUBBER, (0, 0, 0), (0, 0, 0.03), 0.325, n=40)
    return g


def foam_roller(length=0.9, **_):
    g = Geo()
    g.cyl(RUBBER, (-length / 2, 0, 0.075), (length / 2, 0, 0.075), 0.075, n=28)
    return g


# ------------------------------------------------------------------- stations
def upright(g, x, y, h, w=0.07):
    g.box(FRAME, (x, y, h / 2), (w, w, h))


def rack(height=2.2, width=1.2, hooks=1.35, safeties=0.6, **_):
    g = Geo()
    for x in (-width / 2, width / 2):
        for y in (-0.3, 0.3):
            upright(g, x, y, height)
        g.box(FRAME, (x, 0, 0.03), (0.08, 0.75, 0.06))
        g.box(FRAME, (x, 0, height - 0.04), (0.08, 0.7, 0.07))
        g.box(DARKSTEEL, (x * 0.94, 0.33, hooks - 0.03), (0.06, 0.08, 0.04))
        if safeties:
            g.box(DARKSTEEL, (x, 0, safeties), (0.05, 0.75, 0.04))
    g.box(FRAME, (0, -0.3, height - 0.04), (width, 0.07, 0.07))
    g.box(FRAME, (0, -0.3, 0.03), (width, 0.08, 0.06))
    return g


def pullup_station(height=2.3, width=1.2, **_):
    g = Geo()
    for x in (-width / 2, width / 2):
        upright(g, x, -0.35, height + 0.1)
        g.box(FRAME, (x, -0.1, 0.03), (0.08, 0.9, 0.06))
        g.cyl(FRAME, (x, -0.35, height), (x, 0.0, height), 0.03)
    g.cyl(STEEL, (-width / 2, 0.0, height), (width / 2, 0.0, height), 0.016)
    return g


def dip_station(height=1.2, gap=0.55, **_):
    g = Geo()
    for x in (-gap / 2, gap / 2):
        g.cyl(STEEL, (x, -0.35, height), (x, 0.35, height), 0.022)
        for y in (-0.3, 0.3):
            g.cyl(FRAME, (x, y, height - 0.02), (x * 1.25, y * 1.3, 0.04), 0.028)
    g.box(FRAME, (0, -0.42, 0.03), (gap * 1.4, 0.08, 0.06))
    return g


def cable_tower(pulley_h=1.0, **_):
    """Single column at local origin, user side +Y; pulley at local (0,0.12,h)."""
    g = Geo()
    upright(g, -0.16, -0.05, 2.25, 0.08)
    upright(g, 0.16, -0.05, 2.25, 0.08)
    g.box(FRAME, (0, -0.05, 2.22), (0.42, 0.12, 0.08))
    g.box(FRAME, (0, -0.2, 0.03), (0.6, 0.6, 0.06))
    g.box(DARKSTEEL, (0, -0.12, 0.45), (0.22, 0.1, 0.5))  # stack
    g.box(FRAME, (0, 0.04, 1.12), (0.08, 0.06, 2.1))  # carriage rail
    g.box(DARKSTEEL, (0, 0.08, pulley_h), (0.1, 0.08, 0.14))
    g.cyl(STEEL, (-0.025, 0.12, pulley_h), (0.025, 0.12, pulley_h), 0.045, n=20)
    return g


def lat_station(pad=0.034, **_):
    """Seat at local origin top z=0.5, user faces +Y... knee pads above thighs."""
    g = Geo()
    g.box(PAD, (0, 0, 0.48), (0.36, 0.38, 0.08))
    g.cyl(FRAME, (0, 0, 0.44), (0, 0, 0.05), 0.04)
    g.box(FRAME, (0, 0.06, 0.03), (0.08, 1.16, 0.06))                       # one beam between the feet, a cross beam at each end
    g.box(FRAME, (0, -0.48, 0.03), (0.60, 0.08, 0.06))
    g.box(FRAME, (0, 0.62, 0.03), (0.60, 0.10, 0.06))
    for x in (-0.13, 0.13):
        g.cyl(PAD, (x - 0.08, 0.2, 0.69 + pad), (x + 0.08, 0.2, 0.69 + pad), 0.05, n=18)
    g.cyl(FRAME, (0, 0.2, 0.69 + pad), (0, 0.5, 0.69 + pad), 0.025)
    upright(g, 0, 0.5, 2.3, 0.09)
    g.cyl(FRAME, (0, 0.5, 2.28), (0, 0.15, 2.28), 0.035)
    g.cyl(STEEL, (-0.025, 0.12, 2.25), (0.025, 0.12, 2.25), 0.05, n=20)
    g.box(DARKSTEEL, (0, 0.62, 0.5), (0.22, 0.1, 0.6))
    return g


def smith(height=2.2, **_):
    """Smith machine with its uprights behind the rails: nothing stands between the athlete and somebody who looks from the front
    or from the side.  Origin: the rails (x = +-0.62, y = 0), the athlete looks along +Y."""
    g = Geo()
    yb, yf, w = -0.46, 0.40, 0.08
    for s in (-1, 1):
        x, xu = s * 0.62, s * 0.67
        g.cyl(STEEL, (x, 0, 0.05), (x, 0, height - 0.06), 0.022)                         # the rail
        upright(g, xu, yb, height, w)
        g.box(FRAME, (xu, (yb + yf) / 2, 0.03), (w, yf - yb + w, 0.06))                  # the foot
        g.box(FRAME, (xu, (yb + 0.05) / 2, height - 0.035), (w, 0.05 - yb + w, 0.07))    # the arm that holds the rail at the top
        g.box(DARKSTEEL, (x, 0, 0.075), (0.07, 0.09, 0.03))
        g.box(DARKSTEEL, (x, 0, height - 0.085), (0.07, 0.09, 0.03))
    g.box(FRAME, (0, yb, height - 0.035), (1.42, 0.07, 0.07))
    g.box(FRAME, (0, yb, 0.006), (1.42, 0.07, 0.012))                                     # flat on the floor: one steps and lies over it
    return g


def smith_bar(plates=1, plate_r=PLATE_R, **_):
    g = barbell(plates=plates, plate_r=plate_r)
    for s in (-1, 1):
        g.box(DARKSTEEL, (s * 0.62, 0, 0), (0.07, 0.07, 0.08))
    return g


def leg_press(rail=0.18, seat_h=0.44, lean=52.0, length=1.62, grip=-0.17, **_):
    """45-degree leg press: a low seat with a leaned back pad, two rails that rise away from it at 45 degrees and stand on the base at both ends.
    rail: how high the rails lie over the 45-degree line through the origin; lean: the back pad from upright (degrees)."""
    g = Geo()
    r45, up = np.array([0.0, math.sqrt(0.5), math.sqrt(0.5)]), np.array([0.0, -math.sqrt(0.5), math.sqrt(0.5)])
    lo = up * rail + r45 * 0.34
    hi = lo + r45 * length
    y0, y1 = -0.86, hi[1] + 0.10
    for x in (-0.36, 0.36):
        o = np.array([x, 0, 0])
        g.box(FRAME, (x, (y0 + y1) / 2, 0.035), (0.08, y1 - y0, 0.07))                                 # the base: two beams ...
        g.cyl(STEEL, lo + o, hi + o, 0.025)
        g.cyl(FRAME, lo + o - r45 * 0.03, np.array([x, lo[1] - 0.05, 0.06]), 0.032)                    # the rails stand on them in front ...
        g.cyl(FRAME, hi + o + r45 * 0.02, np.array([x, hi[1] + 0.03, 0.06]), 0.036)                    # ... and behind
        g.cyl(RUBBER, lo + o + r45 * 0.02, lo + o + r45 * 0.07, 0.042, n=20)                           # buffers
    for y in (y0 + 0.05, 0.0, y1 - 0.05):
        g.box(FRAME, (0, y, 0.035), (0.72, 0.08, 0.07))                                                # ... with cross members
    g.box(DARKSTEEL, (0, 0.34, 0.075), (0.62, 0.44, 0.012))                                            # and a step plate between the rails
    g.cyl(FRAME, hi + np.array([-0.40, 0.015, 0.015]), hi + np.array([0.40, 0.015, 0.015]), 0.034)
    g.box(PAD, (0, -0.17, seat_h - 0.04), (0.5, 0.36, 0.08))                                           # seat
    a = math.radians(lean)
    t, n = np.array([0.0, -math.sin(a), math.cos(a)]), np.array([0.0, math.cos(a), math.sin(a)])       # up the back pad, off it
    j = np.array([0.0, -0.335, seat_h - 0.01])
    g.box(PAD, j + t * 0.40 - n * 0.045, (0.5, 0.80, 0.09), rx(lean - 90.0))                            # back pad
    g.cyl(FRAME, (0, -0.17, seat_h - 0.08), (0, -0.17, 0.06), 0.040)
    b = j + t * 0.52 - n * 0.10
    g.cyl(FRAME, b, (0, b[1], 0.06), 0.040)
    g.box(FRAME, (0, (y0 - 0.17) / 2, 0.035), (0.09, abs(y0) - 0.17, 0.07))
    for s in (-1, 1):                                                                                  # grips beside the seat
        g.cyl(FRAME, (s * 0.12, grip - 0.02, seat_h - 0.09), (s * 0.305, grip - 0.02, seat_h - 0.09), 0.014)
        g.cyl(FRAME, (s * 0.305, grip - 0.02, seat_h - 0.09), (s * 0.305, grip - 0.02, seat_h + 0.03), 0.014)
        g.cyl(RUBBER, (s * 0.305, grip - 0.075, seat_h + 0.03), (s * 0.305, grip + 0.075, seat_h + 0.03), 0.0165)
    return g


def leg_press_sled(tilt=35.0, drop=0.42, **_):
    """The sled of the leg press.  Origin: the middle of the platform's face; the face looks at the user (its normal is tilted `tilt` degrees over
    the horizontal), the carriage behind it runs on the rails `drop` below."""
    g = Geo()
    R, R45 = rx(tilt), rx(45)
    g.box(DARKSTEEL, R @ np.array([0, 0.02, 0]), (0.70, 0.04, 0.55), R)
    for s in (-1, 1):
        g.box(FRAME, R45 @ np.array([s * 0.33, 0.17, (0.14 - drop + 0.02) / 2]), (0.045, 0.24, 0.12 + drop), R45)
        for y in (0.09, 0.25):
            q = R45 @ np.array([s * 0.36, y, -drop + 0.030 + 0.026])
            g.cyl(DARKSTEEL, q - np.array([0.028, 0, 0]), q + np.array([0.028, 0, 0]), 0.030, n=20)     # wheels on the rails
        a = R45 @ np.array([s * 0.35, 0.22, 0.09])                                                     # the weights sit up the rails, clear of the feet
        g.cyl(STEEL, a, a + np.array([s * 0.18, 0, 0]), 0.025)
        g.cyl(RUBBER, a + np.array([s * 0.035, 0, 0]), a + np.array([s * 0.08, 0, 0]), 0.17, n=32)
        g.cyl(RUBBER, a + np.array([s * 0.085, 0, 0]), a + np.array([s * 0.125, 0, 0]), 0.14, n=32)
    for z in (-0.16, 0.12):
        g.cyl(FRAME, R45 @ np.array([-0.33, 0.19, z]), R45 @ np.array([0.33, 0.19, z]), 0.022)
    return g


def leg_machine(front=0.0, **_):
    """Leg extension / seated leg curl frame; user sits facing +Y.
    Local origin: knee axis at (0,0,0.5).  front: how much earlier the seat ends."""
    g = Geo()
    g.box(PAD, (0, -0.255 - front / 2, 0.47), (0.42, 0.43 - front, 0.08))
    g.box(PAD, (0, -0.513, 0.82), (0.42, 0.08, 0.6), rx(-12))
    for x in (-0.32, 0.32):
        g.box(FRAME, (x, -0.32, 0.03), (0.07, 0.76, 0.06))
    g.box(FRAME, (0, -0.28, 0.03), (0.64, 0.09, 0.06))
    g.box(FRAME, (0, -0.66, 0.03), (0.64, 0.08, 0.06))
    g.cyl(FRAME, (0, -0.28, 0.43), (0, -0.28, 0.06), 0.045)
    upright(g, -0.32, -0.05, 1.1, 0.07)
    g.cyl(DARKSTEEL, (-0.33, 0, 0.5), (-0.25, 0, 0.5), 0.07, n=24)
    for s in (-1, 1):                                                       # grips beside the seat
        g.cyl(FRAME, (s * 0.15, -0.19, 0.42), (s * 0.27, -0.19, 0.42), 0.014)
        g.cyl(FRAME, (s * 0.27, -0.19, 0.42), (s * 0.27, -0.19, 0.50), 0.014)
        g.cyl(RUBBER, (s * 0.27, -0.26, 0.50), (s * 0.27, -0.12, 0.50), 0.0165)
    return g


def leg_lever(**_):
    """Lever arm rotating about local X at origin; roller pad at -Z 0.4."""
    g = Geo()
    g.cyl(DARKSTEEL, (-0.28, 0, 0), (-0.28, 0, -0.42), 0.022)
    g.cyl(DARKSTEEL, (-0.28, 0, -0.42), (0.0, 0, -0.42), 0.018)
    g.cyl(PAD, (-0.17, 0, -0.42), (0.17, 0, -0.42), 0.05, n=20)
    return g


def lying_curl(**_):
    """Prone leg curl bench, user lies face down, head toward +Y.  Pad top z=0.62"""
    g = Geo()
    g.box(PAD, (0, 0.15, 0.6), (0.36, 1.2, 0.07), rx(4))
    g.box(FRAME, (0, 0.15, 0.03), (0.6, 1.4, 0.06))
    for y in (-0.3, 0.6):
        g.cyl(FRAME, (0, y, 0.56), (0, y, 0.06), 0.04)
    g.cyl(FRAME, (0, 0.58, 0.50), (0, 0.70, 0.50), 0.022)                   # the grips stick out on both sides under the head of the pad
    g.cyl(FRAME, (-0.21, 0.70, 0.50), (0.21, 0.70, 0.50), 0.016)
    for s in (-1, 1):
        g.cyl(RUBBER, (s * 0.21, 0.70, 0.50), (s * 0.355, 0.70, 0.50), 0.0175)
    return g


def seat_machine(seat_h=0.5, back=True, frame=True, back_y=-0.24, **_):
    """Generic plate-loaded / selectorised upper-body machine frame.  User sits
    facing +Y, seat centre at origin."""
    g = Geo()
    g.box(PAD, (0, 0, seat_h - 0.04), (0.42, 0.42, 0.08))
    if back:
        g.box(PAD, (0, back_y, seat_h + 0.33), (0.42, 0.08, 0.56), rx(-8))
    g.cyl(FRAME, (0, 0, seat_h - 0.08), (0, 0, 0.06), 0.045)
    if not frame:           # only the seat on its foot; the feet stand on the floor beside it
        g.box(FRAME, (0, -0.01, 0.03), (0.44, 0.09, 0.06))
        g.box(FRAME, (0, -0.24, 0.03), (0.08, 0.44, 0.06))
        g.box(FRAME, (0, -0.42, 0.03), (0.44, 0.08, 0.06))
        return g
    for x in (-0.42, 0.42):
        g.box(FRAME, (x, -0.04, 0.03), (0.08, 0.90, 0.06))
    g.box(FRAME, (0, -0.45, 0.03), (0.92, 0.08, 0.06))
    g.box(FRAME, (0, -0.21, 0.03), (0.08, 0.50, 0.06))
    for x in (-0.42, 0.42):
        upright(g, x, -0.3, 1.9, 0.08)
    g.box(FRAME, (0, -0.3, 1.9), (0.92, 0.08, 0.08))
    g.box(DARKSTEEL, (0, -0.42, 0.6), (0.24, 0.1, 0.8))
    return g


def machine_handles(width=0.6, **_):
    g = Geo()
    for s in (-1, 1):
        g.cyl(PAD, (s * width / 2, 0, -0.07), (s * width / 2, 0, 0.07), 0.018)
    return g


def lever_pair(**_):
    g = Geo()
    return g


def calf_block(width=0.6, **_):
    g = Geo()
    g.box(RUBBER, (0, 0, 0.04), (width, 0.22, 0.08))
    return g


def hip_machine(grip_z=0.52, gx=0.27, **_):
    """Seated abductor/adductor: user sits facing +Y on seat at origin."""
    g = Geo()
    g.box(PAD, (0, -0.0175, 0.5), (0.45, 0.385, 0.08))
    g.box(PAD, (0, -0.323, 0.865), (0.45, 0.08, 0.6), rx(19.3))
    g.box(FRAME, (0, -0.19, 0.03), (0.09, 0.50, 0.06))
    g.box(FRAME, (0, -0.42, 0.03), (0.80, 0.08, 0.06))
    g.box(FRAME, (0, 0.03, 0.03), (0.50, 0.08, 0.06))
    g.cyl(FRAME, (0, 0, 0.46), (0, 0, 0.06), 0.045)
    for s in (-1, 1):                                               # the grips beside the seat
        g.cyl(FRAME, (s * 0.20, -0.115, 0.485), (s * gx, -0.125, grip_z), 0.013)
        g.cyl(FRAME, (s * 0.20, 0.035, 0.485), (s * gx, 0.030, grip_z), 0.013)
        g.cyl(RUBBER, (s * gx, -0.13, grip_z), (s * gx, 0.035, grip_z), 0.016)
    return g


def hip_pad(**_):
    g = Geo()
    g.box(PAD, (0, 0, 0), (0.07, 0.3, 0.16))
    return g


def kickback_machine(**_):
    g = Geo()
    g.box(PAD, (0, 0.3, 1.0), (0.32, 0.35, 0.08), rx(-30))  # chest pad
    g.box(PAD, (0, 0.05, 0.62), (0.3, 0.3, 0.07))  # knee/forearm pad
    g.box(FRAME, (0, 0, 0.03), (0.8, 1.2, 0.06))
    g.cyl(FRAME, (0, 0.3, 0.95), (0, 0.3, 0.06), 0.04)
    for x in (-0.15, 0.15):
        g.cyl(PAD, (x, 0.45, 0.9), (x, 0.45, 1.05), 0.016)
    return g


def trx_anchor(h=2.4, **_):
    g = Geo()
    g.box(FRAME, (0, 0, h + 0.05), (0.8, 0.08, 0.08))
    g.cyl(DARKSTEEL, (0, 0, h), (0, 0, h - 0.12), 0.012)
    return g


def battle_rope_anchor(**_):
    g = Geo()
    g.cyl(FRAME, (0, 0, 0), (0, 0, 0.25), 0.05)
    g.box(FRAME, (0, 0, 0.01), (0.3, 0.3, 0.02))
    return g


def sled(**_):
    g = Geo()
    for x in (-0.25, 0.25):
        g.box(DARKSTEEL, (x, 0, 0.02), (0.05, 0.9, 0.04))
        g.cyl(DARKSTEEL, (x, -0.45, 0.02), (x, -0.5, 0.08), 0.02)
    g.box(DARKSTEEL, (0, 0, 0.06), (0.55, 0.6, 0.03))
    for x in (-0.22, 0.22):
        g.cyl(STEEL, (x, 0.0, 0.07), (x, 0.0, 1.05), 0.022)
    g.cyl(STEEL, (0, 0, 0.07), (0, 0, 0.35), 0.025)
    g.cyl(RUBBER, (0, 0, 0.08), (0, 0, 0.14), PLATE_R, n=40)
    return g


def tire(**_):
    g = Geo()
    g.torus(RUBBER, (0, 0, 0.0), 0.5, 0.17, axis=(0, 0, 1), seg=40, sides=14)
    return g


def rower(**_):
    g = Geo()
    g.box(FRAME, (0, 0.1, 0.18), (0.08, 2.4, 0.06))
    g.box(PAD, (0, -0.1, 0.4), (0.3, 0.3, 0.06))  # seat (moves; static approx)
    g.cyl(DARKSTEEL, (-0.12, 1.15, 0.45), (0.12, 1.15, 0.45), 0.22, n=32)
    for x in (-0.12, 0.12):
        g.box(DARKSTEEL, (x, 0.85, 0.2), (0.14, 0.26, 0.03), rx(-50))
    g.cyl(FRAME, (0, -1.0, 0.18), (0, -1.0, 0.04), 0.03)
    g.cyl(FRAME, (0, 1.1, 0.18), (0, 1.1, 0.04), 0.03)
    return g


def treadmill(**_):
    g = Geo()
    g.box(RUBBER, (0, 0.1, 0.1), (0.6, 1.7, 0.08))
    g.box(FRAME, (0, 0.1, 0.05), (0.72, 1.8, 0.1))
    for x in (-0.36, 0.36):
        g.cyl(FRAME, (x, 0.85, 0.12), (x, 1.0, 1.25), 0.03)
        g.cyl(FRAME, (x, 0.95, 1.05), (x, 0.55, 1.05), 0.022)
    g.box(SCREEN, (0, 1.02, 1.3), (0.6, 0.12, 0.25), rx(25))
    return g


def bike(**_):
    g = Geo()
    g.box(FRAME, (0, 0, 0.03), (0.5, 1.0, 0.06))
    g.cyl(FRAME, (0, -0.25, 0.06), (0, -0.2, 0.86), 0.035)  # seat post
    g.box(PAD, (0, -0.265, 0.882), (0.19, 0.15, 0.06))                       # saddle: wide behind, a narrow nose between the thighs
    g.box(PAD, (0, -0.125, 0.880), (0.075, 0.15, 0.052))
    g.cyl(FRAME, (0, 0.38, 0.06), (0, 0.32, 1.05), 0.035)
    g.cyl(FRAME, (-0.22, 0.32, 1.05), (0.22, 0.32, 1.05), 0.02)
    g.cyl(DARKSTEEL, (-0.03, 0.3, 0.42), (0.03, 0.3, 0.42), 0.22, n=32)
    g.cyl(FRAME, (0, -0.2, 0.86), (0, 0.32, 0.42), 0.03)
    return g


def elliptical(**_):
    g = Geo()
    g.box(FRAME, (0, 0.0, 0.05), (0.6, 1.8, 0.1))
    g.cyl(DARKSTEEL, (-0.05, -0.75, 0.35), (0.05, -0.75, 0.35), 0.28, n=32)
    g.box(FRAME, (0, 0.85, 0.75), (0.12, 0.1, 1.5))        # console post (the handle arms move with the hands)
    g.box(SCREEN, (0, 0.8, 1.35), (0.4, 0.1, 0.22), rx(25))
    return g



# ============================================================ v3 additions
CHROME = ("chrome", (0.8, 0.81, 0.83), 0.18, 1.0)
ROPEW = ("ropew", (0.13, 0.13, 0.14), 0.9, 0.0)
CUFF = ("cuff", (0.06, 0.06, 0.07), 0.75, 0.0)


def bench_rack(hooks=1.05, width=1.1, **_):
    """Bench-press uprights with J-hooks, standing behind the head end of a
    bench (local origin on the floor between the uprights, user side +Y)."""
    g = Geo()
    for x in (-width / 2, width / 2):
        g.box(FRAME, (x, 0, (hooks + 0.12) / 2), (0.06, 0.06, hooks + 0.12))
        g.box(FRAME, (x, 0.05, 0.025), (0.08, 0.55, 0.05))
        g.box(DARKSTEEL, (x * 0.96, 0.05, hooks - 0.02), (0.05, 0.09, 0.03))
        g.box(DARKSTEEL, (x * 0.96, 0.085, hooks + 0.015), (0.05, 0.02, 0.05))
    g.box(FRAME, (0, -0.02, 0.025), (width, 0.06, 0.05))
    return g


def lat_bar(length=1.2, **_):
    """Lat pulldown bar: straight middle, ends angled down, ring on top."""
    g = Geo()
    half = length / 2
    g.cyl(STEEL, (-0.34, 0, 0), (0.34, 0, 0), 0.0145, n=14)
    for s in (-1, 1):
        g.cyl(STEEL, (s * 0.34, 0, 0), (s * half, 0, -0.07), 0.0145, n=14)
        g.cyl(RUBBER, (s * (half - 0.13), 0, -0.052), (s * half, 0, -0.07), 0.018, n=14)
    g.cyl(DARKSTEEL, (0, 0, 0), (0, 0, 0.05), 0.01, n=10)
    g.torus(DARKSTEEL, (0, 0, 0.065), 0.016, 0.004, axis=(1, 0, 0), seg=16, sides=6)
    return g


def v_handle(**_):
    """Close neutral-grip (V / double D) row handle.  Local X joins the two
    hands, +Y points toward the cable, handles run along Z."""
    g = Geo()
    for s in (-1, 1):
        g.cyl(RUBBER, (s * 0.05, 0, -0.06), (s * 0.05, 0, 0.06), 0.016, n=14)
        g.cyl(STEEL, (s * 0.05, 0, 0.06), (0, 0.15, 0.0), 0.009, n=10)
        g.cyl(STEEL, (s * 0.05, 0, -0.06), (0, 0.15, 0.0), 0.009, n=10)
    g.torus(DARKSTEEL, (0, 0.165, 0), 0.016, 0.004, axis=(0, 0, 1), seg=16, sides=6)
    return g


def d_handle(w=0.06, **_):
    """Single stirrup handle.  Grip along local X (w: half its length, 0.092 for both hands), +Y toward the cable."""
    g = Geo()
    g.cyl(RUBBER, (-w, 0, 0), (w, 0, 0), 0.016, n=14)
    for s in (-1, 1):
        g.cyl(STRAP, (s * (w + 0.005), 0, 0), (0, 0.12, 0), 0.008, n=8)
    g.torus(DARKSTEEL, (0, 0.135, 0), 0.016, 0.004, axis=(0, 0, 1), seg=16, sides=6)
    return g


def rope_knob(**_):
    g = Geo()
    g.sphere(RUBBER, (0, 0, 0), 0.022, seg=14, rings=8)
    return g


def ankle_cuff(**_):
    """Cuff around the ankle (local Z along the shin) with a D-ring at +Y."""
    g = Geo()
    g.cyl(CUFF, (0, 0, -0.03), (0, 0, 0.03), 0.054, n=20)
    g.torus(DARKSTEEL, (0, 0.07, 0), 0.016, 0.004, axis=(1, 0, 0), seg=16, sides=6)
    return g


def band_anchor(h=1.2, **_):
    """Sturdy post (rack upright) a band is looped around at height h."""
    g = Geo()
    g.box(FRAME, (0, 0, 1.1), (0.07, 0.07, 2.2))
    g.box(FRAME, (0, 0, 0.025), (0.5, 0.5, 0.05))
    g.torus(BAND, (0, 0, h), 0.05, 0.009, axis=(0, 0, 1), seg=20, sides=8)
    return g


def door_anchor(h=1.0, **_):
    g = Geo()
    g.box(WALL, (0, -0.06, 1.05), (0.9, 0.08, 2.1))
    g.box(STRAP, (0, -0.01, h), (0.04, 0.03, 0.06))
    return g


def ab_wheel(**_):
    """Wheel with handles on both sides, handle axis local X at the origin."""
    g = Geo()
    g.cyl(RUBBER, (-0.04, 0, 0), (0.04, 0, 0), 0.09, n=36)
    g.cyl(GREY, (-0.045, 0, 0), (0.045, 0, 0), 0.05, n=24)
    for s in (-1, 1):
        g.cyl(STEEL, (s * 0.045, 0, 0), (s * 0.075, 0, 0), 0.01, n=10)
        g.cyl(RUBBER, (s * 0.075, 0, 0), (s * 0.19, 0, 0), 0.016, n=14)
    return g


def hack_frame(angle=45, **_):
    """Hack squat: footplate and rails.  User stands on the plate (origin at
    the plate centre on the floor), back toward -Y, rails at `angle` from
    the floor rising toward -Y."""
    g = Geo()
    R = rx(-angle)
    up = R @ np.array([0, -1.0, 0])                                                       # up along the rails
    lo = np.array([0, -0.35, 0.2])
    hi = lo + up * 1.9
    y0, y1 = hi[1] - 0.10, 0.36
    for x in (-0.3, 0.3):
        o = np.array([x, 0, 0])
        g.box(FRAME, (x, (y0 + y1) / 2, 0.035), (0.08, y1 - y0, 0.07))                    # the base: two beams with cross members
        g.cyl(STEEL, lo + o, hi + o, 0.028)
        g.cyl(FRAME, lo + o - up * 0.02, np.array([x, -0.31, 0.06]), 0.035)               # the rails stand on it at both ends
        g.cyl(FRAME, hi + o, np.array([x, hi[1], 0.06]), 0.035)
        g.cyl(FRAME, np.array([x * 0.85, 0.20, 0.06]), np.array([x * 0.85, 0.20, 0.235]), 0.026)
    for y in (y0 + 0.05, -0.24, y1 - 0.05):
        g.box(FRAME, (0, y, 0.035), (0.60, 0.08, 0.07))
    g.box(DARKSTEEL, (0, 0.0, 0.185), (0.7, 0.55, 0.04), rx(18))                          # the footplate rises to the front
    g.cyl(FRAME, hi + np.array([-0.33, 0, 0]), hi + np.array([0.33, 0, 0]), 0.032)
    return g


def hack_sled(top=0.05, hx=0.22, hy=0.2, hz=0.1, **_):
    """Back pad, two rollers that lie on the shoulders (their top at `top`) and the grips beside them.  Local origin at the shoulder
    line; pad face normal +Y (toward the user's back), up along +Z."""
    g = Geo()
    g.box(PAD, (0, -0.04, -0.35), (0.4, 0.07, 0.8))
    g.cyl(DARKSTEEL, (-0.2, -0.085, hz), (0.2, -0.085, hz), 0.02)
    for s in (-1, 1):
        g.cyl(PAD, (s * 0.115, -0.03, top + 0.03), (s * 0.115, 0.17, top + 0.03), 0.045, n=24)
        g.cyl(DARKSTEEL, (s * 0.115, -0.085, top + 0.03), (s * 0.115, -0.03, top + 0.03), 0.018)
        g.cyl(DARKSTEEL, (s * 0.115, -0.085, hz), (s * hx, -0.085, hz), 0.016)
        g.cyl(STEEL, (s * hx, -0.1, hz), (s * hx, hy - 0.06, hz), 0.014)
        g.cyl(RUBBER, (s * hx, hy - 0.06, hz), (s * hx, hy + 0.065, hz), 0.0165)
        g.cyl(DARKSTEEL, (s * 0.3, -0.06, 0.0), (s * 0.3, -0.06, -0.5), 0.03)
        g.cyl(STEEL, (s * 0.3, -0.06, -0.3), (s * 0.48, -0.06, -0.3), 0.025)
        g.cyl(RUBBER, (s * 0.4, -0.06, -0.3), (s * 0.45, -0.06, -0.3), PLATE_R, n=40)
    return g


def row_station(pulley_h=0.42, seat_h=0.42, plate_y=0.78, **_):
    """Seated cable row: long low seat (user faces +Y, seat centre at the
    origin), foot plate at +Y (plate_y: as far as the legs reach) and the pulley in front."""
    g = Geo()
    g.box(PAD, (0, -0.23, seat_h - 0.035), (0.32, 0.62, 0.07))                            # ends before the bent knees
    g.box(FRAME, (0, 0.25, 0.04), (0.14, 1.9, 0.08))
    g.cyl(FRAME, (0, -0.2, seat_h - 0.07), (0, -0.2, 0.06), 0.035)
    for y in (-0.62, 0.9):
        g.box(FRAME, (0, y, 0.03), (0.44, 0.08, 0.06))
    fp = np.array([0, plate_y, 0.2])
    g.box(DARKSTEEL, fp, (0.48, 0.03, 0.28), rx(-25))
    g.cyl(FRAME, fp + np.array([0, 0.05, -0.12]), (0, plate_y + 0.07, 0.06), 0.03)
    g.box(FRAME, (0, 1.22, 1.05), (0.12, 0.12, 2.1))
    g.box(DARKSTEEL, (0, 1.36, 0.6), (0.24, 0.12, 0.8))
    g.box(DARKSTEEL, (0, 1.12, pulley_h), (0.1, 0.1, 0.14))
    g.cyl(STEEL, (-0.025, 1.08, pulley_h), (0.025, 1.08, pulley_h), 0.045, n=20)
    return g


def press_machine(seat_h=0.46, back_angle=10, **_):
    """Selectorised seated press frame (chest / shoulder press): seat at the
    origin, user faces +Y, back pad, weight stack and lever pivot posts
    behind.  Moving arms are drawn as segments by the template."""
    g = Geo()
    g.box(PAD, (0, 0.02, seat_h - 0.04), (0.42, 0.4, 0.08))
    g.box(PAD, np.array([0, -0.250, seat_h + 0.42]) + rx(-back_angle) @ np.array([0, 0, -0.07]), (0.42, 0.08, 0.58), rx(-back_angle))      # up to the neck
    g.cyl(FRAME, (0, 0, seat_h - 0.08), (0, 0, 0.06), 0.045)
    for x in (-0.46, 0.46):
        g.box(FRAME, (x, -0.16, 0.03), (0.08, 0.96, 0.06))
        upright(g, x, -0.38, 1.75, 0.08)
    g.box(FRAME, (0, -0.60, 0.03), (1.0, 0.08, 0.06))
    g.box(FRAME, (0, -0.27, 0.03), (0.08, 0.66, 0.06))
    g.box(FRAME, (0, -0.38, 1.75), (1.0, 0.08, 0.08))
    g.box(DARKSTEEL, (0, -0.52, 0.65), (0.26, 0.12, 0.9))
    return g


def assist_frame(height=2.3, dip_h=0.0, dip_gap=0.52, bar_y=-0.05, half=0.45, grips=0.0, **_):
    """Assisted pull-up / dip machine: tall frame with handles at `height`, the weight stack behind, steps; dip handles at dip_h when given.
    The moving knee pad is a separate dynamic part."""
    g = Geo()
    g.cyl(STEEL, (-half, bar_y, height), (half, bar_y, height), 0.0165, n=16)          # the bar; grips: two handles come out of it towards the athlete
    for s in ((-1, 1) if grips else ()):
        g.cyl(RUBBER, (s * grips, bar_y, height), (s * grips, bar_y - 0.20, height), 0.0170)
    for x in (-half, half):
        upright(g, x, -0.3, height + 0.26, 0.08)
        g.cyl(FRAME, (x, -0.3, height), (x, bar_y + 0.015, height), 0.03)
        g.box(FRAME, (x, -0.28, 0.03), (0.09, 1.26, 0.06))                          # floor beams
        if dip_h:
            s = 1 if x > 0 else -1
            a = np.array([s * dip_gap / 2, -0.24, dip_h])
            g.cyl(FRAME, (x, -0.3, dip_h - 0.14), a, 0.026)
            g.cyl(FRAME, a, (s * dip_gap / 2, -0.12, dip_h), 0.022)
            g.cyl(RUBBER, (s * dip_gap / 2, -0.13, dip_h), (s * dip_gap / 2, 0.10, dip_h), 0.0175)
    g.box(FRAME, (0, -0.3, height + 0.26), (2 * half + 0.08, 0.08, 0.08))                 # over the head at the top
    g.box(FRAME, (0, -0.86, 0.03), (2 * half + 0.08, 0.10, 0.06))
    g.box(FRAME, (0, -0.58, height + 0.26), (0.08, 0.56, 0.08))
    g.box(FRAME, (0, -0.76, (height + 0.26) / 2), (0.06, 0.06, height + 0.26))        # the column on which the pad's arms run, behind the feet
    g.box(DARKSTEEL, (0, -0.87, 0.62), (0.26, 0.12, 1.1))                           # the weight stack
    for x in (-0.33, 0.33):
        g.box(DARKSTEEL, (x, 0.05, 0.42), (0.17, 0.26, 0.04))                       # steps, beside the pad's way
        g.cyl(FRAME, (x, -0.04, 0.40), (half if x > 0 else -half, -0.3, 0.30), 0.022)
    return g


def knee_pad(**_):
    """Cushion of the assistance machine: top face through the origin, two arms go back to the column."""
    g = Geo()
    g.box(PAD, (0, 0, -0.035), (0.44, 0.34, 0.07))
    g.box(FRAME, (0, 0.0, -0.085), (0.30, 0.26, 0.03))
    for x in (-0.12, 0.12):
        g.cyl(DARKSTEEL, (x, -0.10, -0.09), (x * 0.35, -0.56, -0.18), 0.020)
    g.box(DARKSTEEL, (0, -0.58, -0.18), (0.13, 0.11, 0.16))                         # the slide on the column
    return g


def pec_frame(seat_h=0.46, **_):
    """Pec deck / rear-delt machine frame: seat, back pad, tall column with the
    arm pivots above the shoulders."""
    g = Geo()
    g.box(PAD, (0, 0.02, seat_h - 0.04), (0.42, 0.4, 0.08))
    g.box(PAD, np.array([0, -0.228, seat_h + 0.42]) + rx(-6) @ np.array([0, 0, -0.08]), (0.36, 0.08, 0.60), rx(-6))
    g.cyl(FRAME, (0, 0, seat_h - 0.08), (0, 0, 0.06), 0.045)
    g.box(FRAME, (0, -0.28, 0.03), (0.10, 0.70, 0.06))
    g.box(FRAME, (0, -0.60, 0.03), (0.90, 0.08, 0.06))
    g.box(FRAME, (0, 0.03, 0.03), (0.46, 0.08, 0.06))
    upright(g, 0, -0.42, 2.0, 0.1)
    g.box(FRAME, (0, -0.25, 1.98), (0.12, 0.42, 0.08))
    g.box(DARKSTEEL, (0, -0.56, 0.7), (0.26, 0.12, 1.0))
    return g


def rear_fly_frame(seat_h=0.46, pad_y=0.16, pad_z=0.92, piv_y=0.0, piv_z=1.40, piv_x=0.17, tilt=0.0, **_):
    """The fly machine used the other way round (rear delts): the athlete sits astride the seat, the chest on the pad, the column with
    the weights in front; two arms from its top hold the pivots above the shoulders.  pad_y: where the face of the pad is."""
    g = Geo()
    yc = pad_y + 0.36
    g.box(PAD, (0, -0.02, seat_h - 0.04), (0.32, 0.36, 0.08))
    g.cyl(FRAME, (0, -0.02, seat_h - 0.08), (0, -0.02, 0.06), 0.045)
    g.box(PAD, (0, pad_y + 0.04, pad_z), (0.24, 0.08, 0.40), rx(tilt))
    g.box(FRAME, (0, (pad_y + 0.08 + yc) / 2, pad_z), (0.06, yc - pad_y - 0.08, 0.06))
    upright(g, 0, yc, piv_z + 0.09, 0.1)
    for s in (-1, 1):
        g.cyl(FRAME, (s * 0.02, yc, piv_z + 0.05), (s * piv_x, piv_y, piv_z + 0.05), 0.026)
        g.cyl(DARKSTEEL, (s * piv_x, piv_y, piv_z - 0.03), (s * piv_x, piv_y, piv_z + 0.085), 0.034)
    g.box(DARKSTEEL, (0, yc + 0.15, 0.68), (0.28, 0.13, 1.0))
    g.box(FRAME, (0, yc / 2, 0.03), (0.1, yc + 0.5, 0.06))
    g.box(FRAME, (0, yc + 0.12, 0.03), (0.62, 0.10, 0.06))
    g.box(FRAME, (0, -0.24, 0.03), (0.44, 0.08, 0.06))
    return g


def leg_curl_seated(**_):
    """Seated leg curl frame (user faces +Y, knee axis at local (0,0,0.5)):
    seat, back pad, thigh hold-down pad above the knees."""
    g = leg_machine(front=0.075)
    g.cyl(PAD, (-0.2, 0.0, 0.692), (0.2, 0.0, 0.692), 0.05, n=20)
    g.cyl(DARKSTEEL, (-0.32, 0.0, 0.692), (-0.2, 0.0, 0.692), 0.02)
    g.cyl(DARKSTEEL, (-0.32, 0.0, 0.692), (-0.32, -0.02, 0.5), 0.022)
    return g


def stair_climber(**_):
    g = Geo()
    g.box(FRAME, (0, 0.0, 0.05), (0.75, 1.3, 0.1))
    for k in range(5):
        g.box(DARKSTEEL, (0, -0.4 + 0.2 * k, 0.15 + 0.2 * k), (0.62, 0.26, 0.04))
    for x in (-0.36, 0.36):
        g.cyl(FRAME, (x, -0.55, 0.1), (x, 0.55, 1.2), 0.03)
        g.cyl(FRAME, (x, 0.3, 1.05), (x, -0.25, 1.05), 0.022)
    g.box(SCREEN, (0, 0.62, 1.35), (0.5, 0.1, 0.24), rx(25))
    return g


def ski_erg(**_):
    g = Geo()
    g.box(FRAME, (0, 0.0, 0.03), (0.9, 0.7, 0.06))
    g.box(FRAME, (0, 0.2, 1.1), (0.16, 0.12, 2.1))
    g.cyl(DARKSTEEL, (-0.03, 0.2, 1.9), (0.03, 0.2, 1.9), 0.22, n=32)
    g.box(SCREEN, (0, 0.13, 1.55), (0.22, 0.04, 0.16))
    return g


def battle_rope_pair(**_):
    g = Geo()
    return g


def gym_rings(**_):
    g = Geo()
    g.torus(WOOD, (0, 0, 0), 0.09, 0.014, axis=(1, 0, 0), seg=28, sides=10)
    return g


def parallettes(**_):
    g = Geo()
    for s in (-1, 1):
        g.cyl(WOOD, (s * 0.0, -0.15, 0.2), (s * 0.0, 0.15, 0.2), 0.017)
    return g


def captain_station(height=1.45, peg=0.22, low=0.040, **_):
    """Vertical knee raise station: back pad, forearm pads with handles at
    `height` (forearm top), foot steps; user faces +Y, back pad at -Y."""
    g = Geo()
    for x in (-0.3, 0.3):
        upright(g, x, -0.25, height + 0.35, 0.07)
        g.box(PAD, (x * 0.95, 0.0, height - low), (0.11, 0.42, 0.06))
        g.cyl(FRAME, (x * 0.95, 0.15, height - 0.03), (x * 0.95, peg, height - 0.03), 0.018)
        g.cyl(RUBBER, (x * 0.95, peg, height - 0.045), (x * 0.95, peg, height + 0.125), 0.0175)
        g.box(DARKSTEEL, (x * 1.1, -0.05, 0.3), (0.14, 0.22, 0.04))     # foot steps beside the legs
        g.cyl(FRAME, (x, -0.25, height - 0.05), (x * 0.95, 0.15, height - 0.05), 0.022)   # pad arms
    g.box(PAD, (0, -0.2, height - 0.05), (0.36, 0.07, 0.62))
    g.box(FRAME, (0, -0.25, height + 0.33), (0.67, 0.07, 0.07))
    g.box(FRAME, (0, -0.2, 0.03), (0.8, 0.7, 0.06))
    return g

CONE = ("cone", (0.95, 0.42, 0.08), 0.5, 0.0)


def cone(h=0.23, **_):
    """Training cone on a square base."""
    g = Geo()
    g.box(CONE, (0, 0, 0.006), (0.2, 0.2, 0.012))
    g.cyl(CONE, (0, 0, 0.012), (0, 0, h), 0.075, n=20, r1=0.012)
    return g


def floor_line(length=1.3, **_):
    """A strip of dark tape on the floor, along X."""
    g = Geo()
    g.box(RUBBER, (0, 0, 0.0015), (length, 0.055, 0.003))
    return g


# ------------------------------------------------------------------ 5.4 (moves that had no picture)
def hurdle(h=0.42, w=0.7, **_):
    """Low training hurdle: two feet, two posts and a crossbar along X at height h."""
    g = Geo()
    for s in (-1, 1):
        g.box(CONE, (s * w / 2, 0, 0.01), (0.04, 0.34, 0.02))
        g.cyl(CONE, (s * w / 2, 0, 0.0), (s * w / 2, 0, h), 0.013, n=10)
    g.cyl(CONE, (-w / 2, 0, h), (w / 2, 0, h), 0.016, n=12)
    return g


def recumbent(lean=24.0, back=(-0.47, 0.85), crank=0.42, **_):
    """Recumbent bike: low seat with a leaned backrest, side handles, the crank in front at hip height.  back: a point (y, z) of the
    backrest's face, lean: its angle from upright, crank: how far in front the crank turns."""
    g = Geo()
    a = math.radians(lean)
    t, n = np.array([0.0, -math.sin(a), math.cos(a)]), np.array([0.0, math.cos(a), math.sin(a)])
    p = np.array([0.0, *back])
    y1 = crank + 0.20
    g.box(FRAME, (0, (y1 - 0.72) / 2, 0.05), (0.09, y1 + 0.72, 0.07))
    for y in (-0.70, y1):
        g.box(FRAME, (0, y, 0.03), (0.52, 0.08, 0.06))
    g.box(PAD, (0, -0.25, 0.52), (0.42, 0.42, 0.08))
    g.box(PAD, p - n * 0.04, (0.42, 0.08, 0.60), rx(lean))
    g.cyl(FRAME, (0, -0.25, 0.06), (0, -0.25, 0.48), 0.035)
    g.cyl(FRAME, p - n * 0.09 - t * 0.22, (0, -0.36, 0.44), 0.026)
    g.cyl(FRAME, p - n * 0.09 + t * 0.16, p - n * 0.09 - t * 0.24, 0.026)
    for s_ in (-1, 1):
        g.cyl(RUBBER, (s_ * 0.3, -0.35, 0.58), (s_ * 0.3, -0.1, 0.58), 0.018, n=12)
        g.cyl(FRAME, (s_ * 0.3, -0.25, 0.50), (s_ * 0.3, -0.25, 0.58), 0.018)
        g.cyl(FRAME, (s_ * 0.10, -0.25, 0.46), (s_ * 0.3, -0.25, 0.50), 0.018)
    g.cyl(FRAME, (0, crank - 0.48, 0.08), (0, crank, 0.45), 0.036)
    g.cyl(DARKSTEEL, (-0.03, crank + 0.02, 0.45), (0.03, crank + 0.02, 0.45), 0.19, n=40)
    g.cyl(FRAME, (0, crank + 0.17, 0.06), (0, crank + 0.17, 1.02), 0.032)
    g.box(SCREEN, (0, crank + 0.15, 1.08), (0.3, 0.06, 0.18), rx(30))
    return g


def kick_base(col=0.62, piv_x=0.34, piv=(0.0, 0.95), **_):
    """Standing kickback machine without its moving arm: base with a foot plate, front column at y = col with two grips, the side column that
    carries the arm's axle at (piv_x, piv)."""
    g = Geo()
    y0, y1 = -0.58, col + 0.12                                                           # (its rear beam lies behind the way of the foot)
    for x in (-0.26, 0.26):
        g.box(FRAME, (x, (y0 + y1) / 2, 0.03), (0.07, y1 - y0, 0.06))
    for y in (y0 + 0.04, y1 - 0.04):
        g.box(FRAME, (0, y, 0.03), (0.52, 0.08, 0.06))
    g.box(DARKSTEEL, (-0.135, 0.02, 0.066), (0.25, 0.56, 0.012))                         # for the standing foot
    g.box(FRAME, (0, col, 0.52), (0.08, 0.08, 0.98))
    g.box(DARKSTEEL, (0, col + 0.12, 0.55), (0.24, 0.12, 0.90))                          # weight stack
    g.cyl(FRAME, (-0.20, col, 0.98), (0.20, col, 0.98), 0.022)
    for s in (-1, 1):
        g.cyl(FRAME, (s * 0.20, col, 0.98), (s * 0.20, col - 0.05, 1.04), 0.018)
        g.cyl(RUBBER, (s * 0.20, col - 0.05, 1.04), (s * 0.20, col - 0.10, 1.18), 0.0175)
    g.box(FRAME, (piv_x, piv[0], (piv[1] + 0.05) / 2), (0.06, 0.09, piv[1] + 0.05))
    g.box(FRAME, (piv_x - 0.04, piv[0], 0.03), (0.12, 0.09, 0.06))
    g.cyl(STEEL, (piv_x - 0.075, piv[0], piv[1]), (piv_x + 0.045, piv[0], piv[1]), 0.045, n=24)
    return g


def stair_frame(rail=1.05, **_):
    """Stair climber without its treads: base, side cheeks, rails, the housing into which the treads run at the top."""
    g = Geo()
    g.box(FRAME, (0, 0.0, 0.05), (0.75, 1.3, 0.1))
    for x in (-0.36, 0.36):
        g.cyl(FRAME, (x, -0.55, 0.1), (x, 0.55, 1.2), 0.03)
        g.box(FRAME, (x, 0.42, 0.55), (0.05, 0.34, 0.95))
        g.cyl(FRAME, (x, 0.50, rail), (x, -0.22, rail), 0.022)
        g.cyl(FRAME, (x, 0.50, rail), (x, 0.50, 1.0), 0.022)
        g.cyl(FRAME, (x, -0.22, rail), (x, -0.22, 0.45), 0.018)
    g.box(FRAME, (0, 0.63, 0.64), (0.70, 0.36, 1.20))
    g.box(SCREEN, (0, 0.62, 1.40), (0.5, 0.1, 0.24), rx(25))
    g.cyl(FRAME, (0, 0.62, 1.22), (0, 0.63, 1.34), 0.04)
    return g


def tread(**_):
    """One step of the stair climber; origin: the middle of its top face."""
    g = Geo()
    g.box(DARKSTEEL, (0, 0, -0.02), (0.62, 0.26, 0.04))
    g.box(RUBBER, (0, -0.118, 0.001), (0.62, 0.024, 0.006))
    return g


def rail(h=1.0, **_):
    """Machine handle post: an upright with a short handle on top running along Y."""
    g = Geo()
    g.box(FRAME, (0, 0, 0.01), (0.2, 0.2, 0.02))
    g.box(FRAME, (0, 0, h / 2), (0.06, 0.06, h))
    g.cyl(RUBBER, (0, -0.16, h), (0, 0.08, h), 0.018, n=12)
    return g


def gripper(**_):
    """Hand gripper: two handles joined by a coil at the top (held upright in one hand, origin at the coil)."""
    g = Geo()
    g.cyl(STEEL, (-0.012, 0, 0), (0.012, 0, 0), 0.012, n=12)
    g.cyl(RUBBER, (0, -0.012, -0.01), (0, -0.03, -0.11), 0.011, n=10)
    g.cyl(RUBBER, (0, 0.012, -0.01), (0, 0.03, -0.11), 0.011, n=10)
    return g


def wrist_roller(length=0.42, drop=0.55, **_):
    """Wrist roller: a bar along X, a cord from its middle down to a small plate."""
    g = Geo()
    g.cyl(WOOD, (-length / 2, 0, 0), (length / 2, 0, 0), 0.018, n=14)
    g.cyl(ROPE, (0, 0, -0.018), (0, 0, -drop), 0.004, n=6)
    g.cyl(RUBBER, (0, -0.012, -drop - 0.11), (0, 0.012, -drop - 0.11), 0.11, n=28)
    return g


def ssb(**_):
    """Safety squat bar: straight bar along X with two handles that come forward over the shoulders and a pad."""
    g = Geo()
    g.cyl(STEEL, (-1.0, 0, 0), (1.0, 0, 0), 0.016, n=12)
    g.cyl(PAD, (-0.25, 0.01, 0.01), (0.25, 0.01, 0.01), 0.05, n=18)
    for s in (-1, 1):
        g.cyl(STEEL, (s * 0.13, 0, 0), (s * 0.13, 0.42, -0.12), 0.015, n=10)
        g.cyl(RUBBER, (s * 0.13, 0.32, -0.09), (s * 0.13, 0.44, -0.13), 0.019, n=10)
        g.cyl(RUBBER, (s * 0.72, 0, 0), (s * 0.78, 0, 0), PLATE_R, n=40)
    return g

def shrug_machine(**_):
    """Standing shrug machine: foot platform, two posts behind the athlete with a top beam, a weight stack
    behind; the lever arms come forward to handles at the sides of the thighs (drawn as segments)."""
    g = Geo()
    g.box(DARKSTEEL, (0, 0.05, 0.006), (0.94, 0.80, 0.012))                 # a thin plate to stand on, a beam on each side
    g.box(FRAME, (0, -0.42, 0.03), (1.08, 0.08, 0.06))
    for x in (-0.5, 0.5):
        g.box(FRAME, (x, 0.03, 0.03), (0.07, 0.86, 0.06))
        g.cyl(FRAME, (x, -0.42, 0.06), (x, -0.42, 1.55), 0.035)
        g.cyl(FRAME, (x, -0.42, 1.2), (x * 0.86, -0.32, 1.2), 0.03)
    g.box(FRAME, (0, -0.42, 1.57), (1.08, 0.08, 0.08))
    g.box(FRAME, (0, -0.62, 0.7), (0.3, 0.16, 1.3))
    g.box(DARKSTEEL, (0, -0.52, 0.45), (0.24, 0.05, 0.5))
    return g


def ghd(d=0.8, h=0.63, **_):
    """Glute-ham developer: long frame along Y, a round hip pad, a foot plate with ankle rollers d in front of it, h high."""
    g = Geo()
    g.box(FRAME, (0, 0.35, 0.05), (0.14, 1.7, 0.1))
    for y in (-0.45, 1.15):
        g.box(FRAME, (0, y, 0.03), (0.7, 0.1, 0.06))
    g.cyl(FRAME, (0, 0.0, 0.1), (0, 0.0, 0.84), 0.04)
    g.cyl(PAD, (-0.2, 0.0, 0.88), (0.2, 0.0, 0.88), 0.11, n=24)
    g.cyl(FRAME, (0, d, 0.1), (0, d, h + 0.07), 0.04)
    g.box(FRAME, (0, d + 0.095, h - 0.03), (0.36, 0.04, 0.28), rx(20))
    g.cyl(FRAME, (0, d, h - 0.03), (0, d + 0.09, h - 0.03), 0.02)
    for z, y in ((h - 0.103, d - 0.02), (h + 0.100, d)):
        g.cyl(PAD, (-0.17, y, z), (0.17, y, z), 0.045, n=18)
    return g


def tbar_chest(**_):
    """Chest-supported T-bar row: foot platform, an inclined chest pad on a post, the lever pivot low in front."""
    g = Geo()
    g.box(FRAME, (0, -0.1, 0.03), (0.6, 1.6, 0.06))
    g.box(FRAME, (0, -0.55, 0.17), (0.55, 0.42, 0.06))                                   # the platform, on two feet
    for x in (-0.2, 0.2):
        g.box(FRAME, (x, -0.55, 0.10), (0.05, 0.30, 0.10))
    g.cyl(FRAME, (0, 0.2, 0.06), (0, 0.2, 1.05), 0.04)
    g.box(PAD, (0, 0.05, 1.06), (0.32, 0.5, 0.08), rx(34))
    g.cyl(FRAME, (0, 0.75, 0.06), (0, 0.75, 0.18), 0.05)
    return g

def bosu_dn(**_):
    """Balance trainer dome-down: origin at the middle of the flat platform (now on top)."""
    g = bosu()
    for mat, P in g.parts.items():
        P[0] = [np.asarray(v) * np.array([1, 1, -1]) for v in P[0]]
        P[1] = [list(f)[::-1] for f in P[1]]
    return g


KINDS = {k: v for k, v in globals().items()
         if callable(v) and not k.startswith("_") and k not in
         ("Geo", "Mx", "rz", "rx", "ry", "plate", "upright")
         and not isinstance(v, type)}


# ---------------------------------------------------------- blender build
_MATS = {}


def _overlap(P, Q):
    """Area that two convex polygons (2D, counter-clockwise) share."""
    for i in range(len(Q)):
        a, b = Q[i], Q[(i + 1) % len(Q)]
        n = len(P)
        if n < 3:
            return 0.0
        h = [(b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) for p in P]
        N = []
        for j in range(n):
            k = (j + 1) % n
            if h[j] >= 0:
                N.append(P[j])
            if (h[j] >= 0) != (h[k] >= 0):
                N.append(P[j] + (P[k] - P[j]) * (h[j] / (h[j] - h[k])))
        P = N
    if len(P) < 3:
        return 0.0
    P = np.asarray(P)
    return 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))


def apart(g, gap=0.0006):
    """Two parts whose faces lie in one plane and look the same way (the corner of a frame, a plate set flush) shade each
    other: the place turns black in the picture.  The larger face of such a pair goes back by half a millimetre."""
    pol = []
    for mat, (vs, fs, _) in g.parts.items():
        start = np.cumsum([0] + [len(v) for v in vs])
        vs[:] = [np.array(v, float) for v in vs]
        for f in fs:
            k = int(np.searchsorted(start, f[0], side="right")) - 1
            pol.append((vs[k], np.asarray(f) - start[k], (mat[0], k)))
    for _ in range(8):
        P = [v[i] for v, i, _ in pol]
        nw = np.array([0.5 * np.cross(q, np.roll(q, -1, axis=0)).sum(0) for q in P])
        A = np.linalg.norm(nw, axis=1)
        big = np.where(A > 5e-5)[0]
        if len(big) < 2:
            return g
        N = nw[big] / A[big][:, None]
        D = np.array([N[n] @ P[i].mean(0) for n, i in enumerate(big)])
        I, J = np.where(np.triu((N @ N.T > 0.9999) & (np.abs(D[:, None] - D[None]) < 0.8 * gap), 1))
        moved = set()
        for a, b in zip(I, J):
            i, j = big[a], big[b]
            if pol[i][2] == pol[j][2] or i in moved or j in moved:
                continue
            w = N[a]
            u = np.cross(w, [0, 0, 1.0] if abs(w[2]) < 0.9 else [1.0, 0, 0])
            u /= np.linalg.norm(u)
            F = np.stack([u, np.cross(w, u)], axis=1)
            if _overlap(list(P[i] @ F), list(P[j] @ F)) < 5e-5:
                continue
            k = i if A[i] > A[j] * 1.001 else j
            pol[k][0][pol[k][1]] -= gap * N[a if k == i else b]
            moved.add(k)
        if not moved:
            break
    return g


def build(kind, name, **shape):
    import bpy
    from .scene import flat_material
    g = apart(KINDS[kind](**shape))
    root = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(root)
    for mat, (vs, fs, n) in g.parts.items():
        v = np.concatenate(vs)
        me = bpy.data.meshes.new(f"{name}_{mat[0]}")
        me.from_pydata(v.tolist(), [], fs)
        me.update()
        try:
            me.set_sharp_from_angle(angle=math.radians(35))
        except Exception:
            me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        ob = bpy.data.objects.new(f"{name}_{mat[0]}", me)
        bpy.context.scene.collection.objects.link(ob)
        ob.parent = root
        me.materials.append(flat_material(mat[0], mat[1], rough=mat[2], metal=mat[3]))
        if shape.get("shadow") is False or kind == "wall":      # a wall beside the athlete would stand in the light and leave him in the dark
            ob.visible_shadow = False
    return root


def cylinder_between(name, p0, p1, r, matdef=ROPE):
    """Dynamic straight segment (cables, bands, straps)."""
    import bpy
    from .scene import flat_material
    ob = bpy.data.objects.get(name)
    if ob is None:
        g = Geo()
        g.cyl(matdef, (0, 0, 0), (0, 0, 1), 1.0, n=10 if r < 0.024 else 20 if r < 0.06 else 40)      # a roller or a plate is round, a cord may be ten-sided
        vs, fs, _ = g.parts[matdef]
        me = bpy.data.meshes.new(name)
        me.from_pydata(np.concatenate(vs).tolist(), [], fs)
        me.polygons.foreach_set("use_smooth", [len(q) <= 4 for q in fs])                            # the round side is smooth, the ends are flat
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        me.materials.append(flat_material(matdef[0], matdef[1], rough=matdef[2], metal=matdef[3]))
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    a = p1 - p0
    L = max(np.linalg.norm(a), 1e-4)
    z = a / L
    x = np.cross(z, [0, 0, 1] if abs(z[2]) < 0.9 else [1, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    from mathutils import Matrix
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x * r, y * r, z * L, p0
    ob.matrix_world = Matrix(M.tolist())
    return ob
