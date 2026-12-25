"""6.0, fourth look: whole movements.  Moves whose start and end were right but whose way between them was not: feet that change
places in a jump, a bell that is handed over, a guard with real punches, a leg that swings past the floor.  Same register as tpl_x54."""
from .templates import E, H, seg, X, Y, Z, np, math, SIDES, REG
from .rig import unit
from . import fam
from .fam import arm_fk, arm_ik
from .tpl_x61 import _ez, _cyc
from .tpl_x63 import x
from .tpl_x65 import _pch, _turn


# ================================================================== skater jump
@x("skater-jump")
def skater(c, t, L, row):
    """From one leg to the other: a low landing on one foot with the other leg crossed behind and the opposite arm in front, a push to
    the side, both feet off the floor, and the same landing on the other foot (cycle: right, left, right)."""
    t = t % 1.0
    h, m = (t * 2.0, 1.0) if t < 0.5 else (t * 2.0 - 1.0, -1.0)          # h: from the landing on one foot to the landing on the other; m = 1: from right to left
    S, a = c.S, 0.43 * c.S
    P, Q = ("R", "L") if m > 0 else ("L", "R")                           # P pushes off, Q lands
    px = _pch(h, [(0.0, a - 0.05 * S), (0.16, a - 0.07 * S), (0.38, 0.17 * S), (0.55, -0.06 * S), (0.70, -a + 0.13 * S), (1.0, -a + 0.05 * S)])
    pz = _pch(h, [(0.0, 0.725), (0.10, 0.715), (0.36, 0.90), (0.53, 1.03), (0.70, 0.90), (0.90, 0.735), (1.0, 0.725)]) * c.pz
    fp = _pch(h, [(0.0, (a, 0.0, 0.0, 0.0)), (0.30, (a, 0.0, 0.0, 6.0)), (0.40, (a - 0.01, 0.0, 0.012, 42.0)), (0.55, (0.23 * S, -0.10 * S, 0.17, 45.0)), (0.72, (-0.10 * S, -0.27 * S, 0.17, 52.0)),
                  (1.0, (-a + 0.11 * S, -0.40 * S, 0.10, 58.0))])
    fq = _pch(h, [(0.0, (a - 0.11 * S, -0.40 * S, 0.10, 58.0)), (0.14, (a - 0.14 * S, -0.36 * S, 0.12, 54.0)), (0.36, (-0.02 * S, -0.12 * S, 0.14, 34.0)), (0.55, (-0.31 * S, 0.0, 0.11, 14.0)),
                  (0.70, (-a, 0.0, 0.0, 0.0)), (1.0, (-a, 0.0, 0.0, 0.0))])
    legs = {}
    for sd, f in ((P, fp), (Q, fq)):
        legs[sd] = c.foot(m * f[0], f[1], 8, f[3], f[2])
        legs[sd]["pole"] = np.array([SIDES[sd] * 0.12, 1.0, 0.25])
    w = _pch(h, [(0.0, 1.0), (0.12, 1.0), (0.50, 0.0), (0.86, -1.0), (1.0, -1.0)]) * m       # 1: standing low on the right foot, -1: on the left

    def arm(sd):
        k = 0.5 - 0.5 * w * SIDES[sd]                                    # 1: this arm is in front (it is the one opposite to the standing foot)
        ua = _turn((0.38, -0.62, -0.70), (-0.22, 0.72, -0.62), k) if k <= 0.999 else unit(np.array([-0.22, 0.72, -0.62]))
        ua = unit(ua + np.array([0.30, 0.0, -0.10]) * math.sin(math.pi * k))
        return arm_fk(tuple(ua), elbow=26 + 14 * k, bend=(0, 1, 0.2), sides=sd)[sd]
    low = 1.0 - _ez(0.12, 0.45, h) + _ez(0.62, 0.92, h)
    return c.stand(legs, pz=pz, px=m * px, py=-0.10 * S * low, pel=(10 + 26 * low, 5 * w, -8 * w), spine=(4 + 6 * low, 0, -10 * w), neck=(-6 - 14 * low, 0, 12 * w), arms={sd: arm(sd) for sd in "LR"},
                   planted=(), balance=None, reach=False)


# ================================================================== shadow boxing
@x("shadow-boxing")
def boxing(c, t, L, row):
    """A fighting stance with the left foot in front, the knees soft and both fists at the cheeks: a straight left from the front
    shoulder, back to the guard, a straight right with the hips and the back heel turning into it, back to the guard (cycle)."""
    t = t % 1.0
    S = c.S
    jab = float(_cyc(t, (0.0, 0.0), (0.04, 0.0), (0.17, 1.0), (0.22, 1.0), (0.37, 0.0), (1.0, 0.0)))
    cross = float(_cyc(t, (0.0, 0.0), (0.42, 0.0), (0.57, 1.0), (0.63, 1.0), (0.82, 0.0), (1.0, 0.0)))
    b = 0.5 - 0.5 * math.cos(4 * math.pi * t)
    legs = {"L": c.foot(-0.13 * S, 0.22 * S, 8), "R": c.foot(0.16 * S, -0.20 * S, 34 - 26 * cross, 24 + 22 * cross)}
    yaw = 26 + 6 * jab - 36 * cross                                      # + = the chest turned to the right
    turn = 8 + 10 * jab - 28 * cross

    def fist(sd):
        s, k = SIDES[sd], jab if sd == "L" else cross

        def f(D, Hp, c_):
            hd = Hp[c.r.bi("head")]
            sh = fam.shoulder(D, Hp, c, sd)
            Rt = D[c.r.bi("spine01")]
            guard = hd + np.array([s * 0.085, 0.0, -0.005]) + unit(Rt @ Y * 0.45 + Y * 0.55) * (0.235 if sd == "L" else 0.150)
            aim = np.array([0.03 * s, 0.0, hd[2] + 0.015])
            d = unit(np.array([aim[0], sh[1] + 1.0, aim[2] + (sh[2] - aim[2]) * 0.35]) - sh)
            far = sh + d * c.Lh * 0.985
            g = guard * (1 - k) + far * k
            th = _turn((0.0, -0.95, 0.30), (-s, 0.0, 0.12), min(1.0, k * 1.15))
            return dict(grip=g, thumb=th, pole=np.array([s * (0.30 + 0.35 * k), -0.30, -1.0]), curl=1.02, thumb_curl=1.15)
        return f
    return c.stand(legs, hk=0.925 - 0.018 * b - 0.012 * cross, pel=(7 + 3 * cross, 0, yaw), spine=(6, 0, turn), neck=(-2, 0, -(yaw + turn) * 0.86), arms={"L": fist("L"), "R": fist("R")},
                   balance="com", load=0.0)


# ================================================================== kettlebell figure 8
@x("kettlebell-figure-8")
def figure8(c, t, L, row):
    """A wide low stance, back flat.  The bell draws an eight round the legs: the right hand carries it round the outside of the right
    leg to the front and back between the legs, the left hand takes it behind and carries it round the left leg the same way (cycle)."""
    t = t % 1.0
    S = c.S
    A, B = 0.43 * S, 0.185 * S
    legs = c.feet(w=c.hw * 2.75, toe=22)
    y0 = c.ball_y * 0.35 + 0.035 * S

    def bell(q):                                      # q 0..1 from one hand-over (behind the legs) to the same hand-over again
        a = math.radians(156.0 - 360.0 * q)
        back = 0.5 - 0.5 * math.sin(2 * a)            # 1 behind the legs
        return np.array([A * math.sin(a), y0 + B * math.sin(2 * a) + 0.03 * S * (1 - back), (0.455 - 0.035 * back) * S])
    hold = "R" if t < 0.5 else "L"
    sway = math.sin(math.radians(156.0 - 360.0 * t))

    def hand(sd):
        q = t if sd == "R" else (t + 0.5) % 1.0       # the left hand does the same half a turn later, on its own side
        s = SIDES[sd]

        def place(q):
            p = bell(q if q <= 0.5 else 0.0)
            if q <= 0.5:
                return p
            rel, tak = bell(0.5), bell(0.0)
            return _pch(q, [(0.5, rel), (0.60, (rel[0] + 0.16 * S, y0 + 0.23 * S, 0.53 * S)), (0.72, (0.36 * S, y0 + 0.27 * S, 0.56 * S)), (0.85, (0.47 * S, y0 + 0.02 * S, 0.50 * S)), (0.94, (0.36 * S, y0 - 0.17 * S, 0.45 * S)),
                            (1.0, tak)])
        p = place(q) * np.array([s, 1.0, 1.0])
        ot = _pch(q, [(0.0, (1.0, -0.9, 0.35)), (0.12, (1.0, -0.5, 0.2)), (0.25, (0.9, -0.5, 0.2)), (0.5, (0.8, 0.1, 0.5)), (0.62, (0.9, -0.2, 0.4)), (0.80, (1.0, -0.6, 0.3)), (1.0, (1.0, -0.9, 0.35))])
        thumb = _pch(q, [(0.0, (-0.9, 0.35, 0.0)), (0.14, (-0.1, 1.0, 0.0)), (0.30, (-0.85, 0.5, 0.0)), (0.5, (-0.9, 0.35, 0.0)), (0.75, (-0.4, 0.9, 0.0)), (1.0, (-0.9, 0.35, 0.0))])
        cl = 0.88 if q <= 0.5 else 0.88 - 0.6 * math.sin(math.pi * (q - 0.5) / 0.5)

        def f(D, Hp, c_):
            sh = fam.shoulder(D, Hp, c, sd)
            v = p - sh
            g = sh + v * min(1.0, c.Lh * 0.985 / max(float(np.linalg.norm(v)), 1e-6))
            return dict(grip=g, thumb=unit(np.array([thumb[0] * s, thumb[1], thumb[2]])), pole=np.array([ot[0] * s, ot[1], ot[2]]), curl=float(cl))
        return f
    fr = c.stand(legs, hk=0.70, pel=(56, 0, 0), spine=(12, 0, 0), neck=(-26, 0, 0), arms={"L": hand("L"), "R": hand("R")}, balance="com", load=0.0, equip=[H("kettlebell", hold, "kb_hang", eid="kb")])
    return fr


# ================================================================== leg swings
@x("leg-swings")
def leg_swings(c, t, L, row):
    """Standing tall on the right leg with a hand on the wall: the left leg swings from behind to the front and back like a pendulum;
    the hip lifts it and the knee is soft where the foot passes the floor."""
    a = math.radians(L(-30, 60))
    low = math.exp(-((math.degrees(a) - 4) / 19.0) ** 2)
    kn = 10 + 27 * low
    sh = a - math.radians(kn)
    leg = dict(thigh=np.array([-0.06, math.sin(a), -math.cos(a)]), knee=kn, kbend=np.array([0, -math.cos(a), -math.sin(a)]), fdir=np.array([0.0, math.cos(sh - 0.10), math.sin(sh - 0.10) + 0.10]))
    return REG["leg_swing"].fn.__globals__["one_leg_stand"](c, t, L, row, leg, hold="hips", pel=(3 - 5 * L(0, 1), 3 + 3 * low, 0))


# ================================================================== jump rope
@x("jump-rope")
def jump_rope(c, t, L, row):
    """Small hops on the balls of the feet, elbows beside the ribs, the wrists turn the rope: once over the head, down in front and
    under the feet while they are off the floor (one hop per turn, cycle)."""
    u = t % 1.0
    S = c.S
    air = (u - 0.06) / 0.50
    hop = 0.088 * S * math.sin(math.pi * air) if 0.0 < air < 1.0 else 0.0
    soft = _pch(u, [(0.0, 1.0), (0.06, 0.25), (0.30, 0.0), (0.56, 0.25), (0.72, 1.0), (0.86, 1.0), (1.0, 1.0)])          # the knees give a little on the landing
    legs = c.feet(w=c.hw * 0.72, toe=6)
    for sd in legs:
        legs[sd]["ball"] = legs[sd]["ball"] + np.array([0, 0, hop])
        legs[sd]["heel"] = 13 + 22 * min(1.0, hop / 0.05)
    ph = -2 * math.pi * (u - 0.31)                                       # 0: the rope is under the feet; it comes down in front of the body
    axis = np.array([0.0, 0.15 * S, 1.01 * S])

    def grip(D, Hp, c_, sd):
        return axis + np.array([SIDES[sd] * 0.345 * S, 0.0, 0.35 * hop]) + 0.022 * np.array([0.0, math.sin(ph), -math.cos(ph)])
    arms = arm_ik(grip, (1.0, 0.45, -0.10), (0.35, -1.0, -0.25), curl=0.95)
    fr = c.stand(legs, pz=c.pz * (0.992 - 0.020 * soft) + hop + 0.92 * c.ankle_rise(legs["R"]["heel"]), pel=(3, 0, 0), spine=(2, 0, 0), arms=arms, planted=(), balance=None, reach=False)
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        ends = {}
        for sd in "LR":
            A = spec["arm"][sd]
            ends[sd] = np.asarray(A["grip"], float) + unit(np.asarray(A["thumb"], float)) * 0.105
        R = axis[2] + 0.004
        n = 26
        pts = []
        for k in range(n + 1):
            q = k / n
            p = ends["L"] * (1 - q) + ends["R"] * q
            r = R * math.sin(math.pi * q) ** 0.62
            lag = -0.16 * math.sin(math.pi * q)                          # the middle of the rope trails a little
            p = p + np.array([(q - 0.5) * 0.34 * math.sin(math.pi * q), r * math.sin(ph - lag), -r * math.cos(ph - lag)])
            p[2] = max(p[2], 0.007)
            pts.append(p)
        out = list(eq) + [seg(f"jr{k}", pts[k], pts[k + 1], 0.0055, "strap") for k in range(n)]
        for sd in "LR":
            out.append(H("rope_knob", sd, "db", eid=f"jh{sd}", off=(0, 0, 0)))
        return spec, out, ex
    fr.build = build
    return fr
