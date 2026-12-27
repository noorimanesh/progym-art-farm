"""6.0, last look: what the written steps say about straight arms, straight legs and straight bodies is what the picture shows.  Same register
as tpl_x54."""
from .templates import E, H, seg, X, Y, Z, np, math, SIDES
from .rig import unit, rot, body_rot
from .poses import SOLE
from . import fam
from .fam import arm_ik, arm_fk
from .tpl_x63 import x
from .tpl_x67 import _hold_rail, _sequence, HANG
from .tpl_x64 import _clasp


@x("sissy-squat")
def sissy_squat(c, t, L, row):
    """On the toes with one hand on a rail: the knees go forward and down while the body from the knees to the head stays one straight line
    that leans back; the other hand is on the hip."""
    u = L(0.0, 1.0)
    heel = 14 + 44 * u
    legs = c.feet(w=c.hw * 1.0, toe=4, heel=(heel, heel))
    f0, d = c.r.foot_rest["R"], c.r.dims["R"]
    an = legs["R"]["ball"] + rot(X, -heel) @ (f0["ankle"] - f0["ball"])
    a, b = math.radians(6 + 54 * u), math.radians(1 + 41 * u)            # the shin forward, the line knee-hip-head backward
    kn = an + Y * d["T2"] * math.sin(a) + Z * d["T2"] * math.cos(a)
    hip = kn - Y * d["T1"] * math.sin(b) + Z * d["T1"] * math.cos(b)
    p = -math.degrees(b)
    off = body_rot(p, 0, 0) @ (c.r.joint("upperleg01.R") - c.r.pc_rest)
    for sd in "LR":
        legs[sd]["pole"] = np.array([SIDES[sd] * 0.05, 1.0, 0.2])
    fr = c.stand(legs, pz=hip[2] - off[2], py=hip[1] - off[1], pel=(p, 0, 0), arms=fam.hand_on_hip(c, sides="LR"), balance=None, reach=False)
    return _hold_rail(c, fr, sd="L", x_=0.42 if c.g == "f" else 0.48, y=-0.17, h=0.94, pole=(0.25, -0.7, -1.0))


@x("stability-ball-back-extension", "weighted-ball-hyperextension")
def ball_back_extension(c, t, L, row):
    """The hips and the belly on the ball, the legs straight to the toes on the floor: the back bends over the ball and lifts until the
    body is one straight line from the heels to the head."""
    u = L(0.0, 1.0)
    plate = row["key"].startswith("weighted")
    d, f0 = c.r.dims["R"], c.r.foot_rest["R"]
    rb = 0.33
    heel = 52.0
    leg = 0.985 * (d["T1"] + d["T2"])
    w = 0.21 * c.S
    v = rot(X, -heel) @ (f0["ankle"] - f0["ball"])
    az = SOLE + v[2]
    gap, s0 = rb + 0.085 * c.S, (0.0 if plate else 0.07) * c.S                               # the line hip-shoulder runs this far from the middle of the ball, which touches it a little above the hip joints
    lh = math.sqrt(leg ** 2 - (w - 0.09) ** 2)
    th = 0.6                                                             # the slope of the straight body
    for _ in range(40):
        f = az + (lh + s0) * math.sin(th) - gap * math.cos(th) - rb
        th -= f / ((lh + s0) * math.cos(th) + gap * math.sin(th))
    e, n = np.array([0.0, math.cos(th), math.sin(th)]), np.array([0.0, -math.sin(th), math.cos(th)])
    hip = -s0 * e + gap * n + Z * rb                                     # the ball lies at the origin
    an = hip - e * lh
    legs = {sd: c.foot(SIDES[sd] * w, an[1] - v[1] - c.ball_y, 0, heel) for sd in "LR"}
    for sd in "LR":
        legs[sd]["pole"] = np.array([SIDES[sd] * 0.1, 0.4, -1.0])
    p = 90.0 - math.degrees(th) + (18.0 if plate else 10.0) * (1 - u)
    off = body_rot(p, 0, 0) @ (c.r.joint("upperleg01.R") - c.r.pc_rest)
    hold = ("plate_chest", dict(r=0.115, u=0.155)) if plate else "head"
    return c.stand(legs, pz=hip[2] - off[2], py=hip[1] - off[1], pel=(p, 0, 0), spine=((16 if plate else 44) * (1 - u), 0, 0), neck=(-14 if plate else -6 * u, 0, 0), hold=hold,
                   balance=None, reach=False, equip=[E("stability_ball", (0, 0.0, 0), eid="sb")], planted=("L", "R"))


@x("chest-and-shoulder-stretch")
def doorway_stretch(c, t, L, row):
    """Beside a wall: the left forearm upright on it with the elbow at shoulder height and bent to a right angle, the left foot in front;
    the body goes forward and turns away from the arm until the chest is stretched."""
    u = L(0.0, 1.0)
    d = c.r.dims["L"]
    wx = -0.62 * c.S                                                     # the face of the wall
    ex_ = wx + 0.040                                                     # the bones of the forearm
    f = math.radians(6 + 26 * u)                                         # how far the shoulder has gone in front of the elbow
    ey = 0.0
    legs = c.feet(w=c.hw * 1.1, toe=8, split=-0.34 * c.S)
    tw = 4 + 20 * u
    S0 = np.array([ex_ + d["L1"] * math.cos(f), ey + d["L1"] * math.sin(f)])

    def arm(D, Hp, c_):
        sh = c.J(D, Hp, "upperarm01.L")
        e = np.array([ex_, ey, sh[2] + 0.004])
        return dict(ua=unit(e - sh), elbow=90, bend=Z, thumb=Y, fing=Z, curl=0.02)
    arms = {"L": arm, "R": arm_fk((0.15, 0.06, -1), elbow=14, sides="R")["R"]}
    x0 = S0[0] + 0.5 * c.sw
    fr = c.stand(legs, hk=0.985, px=x0, py=S0[1], pel=(2, 0, tw * 0.4), spine=(0, 0, tw * 0.6), neck=(0, 0, tw * 0.25), arms=arms, balance=None, reach=False,
                 equip=[E("wall", (wx, 0.1, 0), R=fam.rz(-90), eid="wall")])
    for sd in "LR":                                                      # the feet stay where they are while the body goes past the arm
        legs[sd]["ball"] = legs[sd]["ball"] + np.array([ex_ + d["L1"] * math.cos(math.radians(19)) + 0.5 * c.sw, d["L1"] * math.sin(math.radians(19)), 0.0])
    fr.cons += [("joint", "upperarm01.L", 0, float(S0[0])), ("joint", "upperarm01.L", 1, float(S0[1]))]
    return fr


def _toes_up(c, sd, x, yaw, up):
    """A foot on the back of its heel with the toes up: x, y of the heel stay where they are while the foot turns up on it."""
    f0 = c.r.foot_rest[sd]
    s = SIDES[sd]
    a = math.radians(yaw)
    fw = np.array([s * math.sin(a), math.cos(a), 0.0])
    foot = c.foot(x, 0.0, yaw, -up)
    # the heel: behind the ball by the length of the foot, on the floor
    n = float(c.ball_y - c.heel_y)
    r = 0.030 * math.sin(math.radians(up))                               # the round back of the shoe
    foot["ball"] = np.array([x, c.heel_y, SOLE]) + fw * (n * math.cos(math.radians(up))) + Z * (n * math.sin(math.radians(up)) + r * 0.4)
    foot["surf"] = 0.0
    return foot


def _smooth(u):
    u = min(1.0, max(0.0, float(u)))
    return u * u * (3 - 2 * u)


@x("cossack-squat")
def cossack(c, t, L, row):
    """A very wide stance: the weight goes to the right foot and the hips sit down on that heel; the left leg stays straight and turns on its
    heel until the toes point up; hands clasped in front for the balance."""
    k = L(0.0, 1.0)
    dn = _smooth(k)
    dm = c.r.dims["R"]
    leg = dm["T1"] + dm["T2"]
    h0, h1 = c.r.joint("upperleg01.R"), c.r.joint("upperleg01.L")
    hw = 0.5 * float(abs(h0[0] - h1[0]))
    w = 1.12 * leg                                                       # the distance of the feet
    xr, xl = 0.5 * w, -0.5 * w
    up = 56 * _smooth(min(1.0, max(0.0, (k - 0.20) / 0.80)))
    legs = {"R": c.foot(xr, 0.0, 24 + 14 * dn), "L": _toes_up(c, "L", xl, 24 - 10 * dn, up)}
    legs["R"]["pole"] = np.array([0.62, 1.0, 0.0])
    legs["L"]["pole"] = np.array([-0.30, 0.9, 0.55 * dn])
    an = float(c.r.foot_rest["R"]["ankle"][2])
    top = an + math.sqrt((0.988 * leg) ** 2 - (0.5 * w - hw) ** 2) - float((h0 - c.r.pc_rest)[2])
    # at the bottom the hips are over the right heel, just so high that the left leg is straight
    pit = 6 + 30 * dn
    pz = top + (0.475 * c.pz - top) * dn
    px = (0.66 * xr) * dn
    return c.stand(legs, pz=pz, px=px, py=-0.115 * c.S * dn, pel=(pit, -5 * dn, 0), spine=(6 * dn, 2 * dn, 0), neck=(-24 * dn, 3 * dn, 0), arms=_clasp(c, 0.20 + 0.10 * dn, 0.17 * dn),
                   balance=None, reach=False, planted=("R", "L"), equip=[])


@x("broad-jump")
def broad_jump(c, t, L, row):
    """Standing tall with the arms up, a deep dip with the arms swung back, a long jump off both feet with the whole body stretched, a soft
    landing on bent knees, standing up, and two steps back to the start (cycle)."""
    S, z = c.S, c.pz
    t = t % 1.0
    d, w = 1.02 * S, c.hw * 0.62
    P = lambda q, h, o=0.0: (0.0, d * q + o, h)
    at = lambda q, sd: np.array([SIDES[sd] * w, d * q, 0.0])
    UP, BK, RE = (0.14, 0.40, 1.0, 14.0), (0.16, -0.62, -0.76, 12.0), (0.15, 0.98, -0.10, 12.0)
    segs = {"R": [(0.290, 0.455, at(1.0, "R"), 0.20 * S), (0.700, 0.800, at(0.45, "R"), 0.05 * S), (0.880, 0.960, at(0.0, "R"), 0.05 * S)],
            "L": [(0.290, 0.455, at(1.0, "L"), 0.20 * S), (0.785, 0.890, at(0.0, "L"), 0.05 * S)]}
    start = {sd: at(0.0, sd) for sd in "LR"}
    he = [(0.0, 0.0), (0.18, 4.0), (0.225, 14.0), (0.290, 62.0), (0.345, 40.0), (0.425, -10.0), (0.455, -6.0), (0.485, 0.0)]
    heels = {"R": he + [(0.640, 0.0), (0.720, 22.0), (0.800, 12.0), (0.835, 0.0), (0.850, 0.0), (0.905, 22.0), (0.960, 8.0), (0.990, 0.0), (1.0, 0.0)],
             "L": he + [(0.730, 0.0), (0.810, 22.0), (0.890, 12.0), (0.925, 0.0), (1.0, 0.0)]}
    body = [(0.0, P(0.0, 1.000 * z)), (0.05, P(0.0, 1.000 * z)), (0.185, P(0.0, 0.655 * z, -0.075 * S)), (0.215, P(0.0, 0.660 * z, -0.045 * S)), (0.290, P(0.0, 0.965 * z, 0.30 * S)), (0.365, P(0.52, 1.045 * z, 0.06 * S)),
            (0.455, P(1.0, 0.800 * z, -0.205 * S)), (0.515, P(1.0, 0.640 * z, -0.075 * S)), (0.555, P(1.0, 0.660 * z, -0.06 * S)), (0.660, P(1.0, 1.000 * z)), (0.690, P(0.98, 0.995 * z)), (0.790, P(0.62, 0.955 * z)), (0.890, P(0.24, 0.955 * z)), (0.965, P(0.01, 0.985 * z)), (1.0, P(0.0, 1.000 * z))]
    lean = [(0.0, 0.0), (0.05, 0.0), (0.185, 50.0), (0.215, 50.0), (0.290, 34.0), (0.365, 14.0), (0.455, 30.0), (0.525, 44.0), (0.560, 40.0), (0.660, 2.0), (0.80, 4.0), (1.0, 0.0)]
    arm = [(0.0, UP), (0.04, UP), (0.175, BK), (0.215, BK), (0.290, RE), (0.365, (0.15, 0.95, 0.35, 12.0)), (0.455, (0.15, 1.0, -0.10, 14.0)), (0.530, (0.15, 0.85, -0.45, 20.0)), (0.660, HANG), (0.86, HANG), (1.0, UP)]
    fr = _sequence(c, t, start, segs, body, lean, heels, arm, [])
    return fr
