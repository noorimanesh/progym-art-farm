"""6.0, fourth look: whole movements.  Moves whose start and end were right but whose way between them was not: feet that change
places in a jump, a bell that is handed over, a guard with real punches, a leg that swings past the floor.  Same register as tpl_x54."""
from .templates import E, H, seg, X, Y, Z, np, math, SIDES, REG
from .rig import unit
from . import fam
from .fam import arm_fk, arm_ik
from .tpl_x61 import _ez, _cyc, on_straps
from .poses import frame3
from .equipment import rz
from .tpl_x63 import x
from .tpl_x65 import _pch, _turn
from .tpl_v3 import keyed_stand
from .tpl_x54 import DOME
from .tpl_floor import MAT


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
@x("shadow-boxing", "dumbbell-punches")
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
            if bells:                                                    # the dumbbells stay clear of the face: upright in front of the shoulders
                guard = sh + Rt @ (np.array([-s * 0.030, 0.235, -0.030]) * S)
            g = guard * (1 - k) + far * k
            th = _turn(Rt @ np.array([-s * 0.10, -0.25, 1.0]) if bells else (0.0, -0.95, 0.30), (-s, 0.0, 0.12), min(1.0, k * 1.15))
            return dict(grip=g, thumb=th, pole=np.array([s * (0.30 + 0.35 * k), -0.30, -1.0]), curl=1.02, thumb_curl=1.15, free=1.0)
        return f
    bells = row["key"] == "dumbbell-punches"
    return c.stand(legs, hk=0.925 - 0.018 * b - 0.012 * cross, pel=(7 + 3 * cross, 0, yaw), spine=(6, 0, turn), neck=(-2, 0, -(yaw + turn) * 0.86), arms={"L": fist("L"), "R": fist("R")},
                   balance="com", load=0.0, equip=[H("dumbbell", sd, eid=f"pdb{sd}", head=0.045) for sd in "LR"] if bells else [])


# ================================================================== kettlebell figure 8
@x("kettlebell-figure-8")
def figure8(c, t, L, row):
    """Wide feet, soft knees, the flat back nearly level.  The bell draws an eight round the legs: a hand brings it between the legs to the
    back of the other knee, where the other hand, which reaches round that leg from outside, takes it and carries it round to the front
    (cycle)."""
    t = t % 1.0
    S, f_ = c.S, c.g == "f"
    legs = c.feet(w=c.hw * 2.75, toe=22)
    kb = 0.85
    lx, ly, R0 = (0.222, 0.015, 0.160) if f_ else (0.262, 0.020, 0.176)          # a shin at the height of the bell; as near as the bell may come to its middle
    x0 = 0.100 * S                                                               # the hand-over: behind the inside of the knee of the leg it goes round next
    half = [(0.0, (x0, ly - R0 + 0.022, 0.390 * S)), (0.070, (lx + 0.004, ly - R0 - 0.012, 0.385 * S)), (0.178, (lx + R0 * 0.99, ly - 0.01, 0.400 * S)),
            (0.300, (lx - 0.01, ly + R0 + 0.035, 0.430 * S)), (0.425, (-0.010, ly + 0.025, 0.400 * S))]
    way = half + [(q + 0.5, np.array(p_) * [-1.0, 1.0, 1.0]) for q, p_ in half]

    def bell(q):                                      # q 0..1 from one hand-over (behind the legs) to the same hand-over again
        return fam.loop_spline(way, q)
    hold = "R" if t < 0.5 else "L"

    def hand(sd):
        q = t if sd == "R" else (t + 0.5) % 1.0       # the left hand does the same half a turn later, on its own side
        s = SIDES[sd]

        def place(q):
            if q <= 0.5:
                return bell(q)
            rel, tak = bell(0.5), bell(0.0)           # back between the legs, up in front of the knee, out and down behind the own leg
            return _pch(q, [(0.5, rel), (0.60, (0.00, ly + 0.05, 0.47 * S)), (0.72, (lx - 0.02, ly + 0.27 * S, 0.56 * S)), (0.85, (lx + 0.23 * S, ly + 0.05, 0.50 * S)), (0.94, (lx + 0.09 * S, ly - 0.20 * S, 0.42 * S)),
                            (1.0, tak)])
        p = place(q) * np.array([s, 1.0, 1.0])
        ot = _pch(q, [(0.0, (1.0, -0.35, 0.25)), (0.12, (1.0, -0.4, 0.2)), (0.25, (0.9, -0.5, 0.2)), (0.5, (0.35, 0.8, 0.4)), (0.62, (0.7, 0.3, 0.5)), (0.80, (1.0, -0.4, 0.3)), (1.0, (1.0, -0.35, 0.25))])
        thumb = _pch(q, [(0.0, (-0.9, 0.35, 0.0)), (0.14, (-0.1, 1.0, 0.0)), (0.30, (-0.85, 0.5, 0.0)), (0.5, (-0.9, 0.35, 0.0)), (0.75, (-0.4, 0.9, 0.0)), (1.0, (-0.9, 0.35, 0.0))])
        cl = 0.88 if q <= 0.5 else 0.88 - 0.6 * math.sin(math.pi * (q - 0.5) / 0.5)

        def f(D, Hp, c_):
            sh = fam.shoulder(D, Hp, c, sd)
            v = p - sh
            g = sh + v * min(1.0, c.Lh * 0.992 / max(float(np.linalg.norm(v)), 1e-6))
            return dict(grip=g, thumb=unit(np.array([thumb[0] * s, thumb[1], thumb[2]])), pole=np.array([ot[0] * s, ot[1], ot[2]]), curl=float(cl))
        return f
    q = t if hold == "R" else t - 0.5                 # both hands take the handle the same way round when it goes from one to the other
    w = max(0.0, 1.0 - min(q, 0.5 - q) / 0.15)
    sway = math.cos(2 * math.pi * t)                  # the shoulder of the hand that takes the bell goes down and back a little
    return c.stand(legs, hk=0.72, pel=(82 if f_ else 78, 0, 0), spine=(6, 0, -3 * sway), neck=(-44, 0, 4 * sway), arms={"L": hand("L"), "R": hand("R")}, balance="com", load=0.0,
                   equip=[dict(H("kettlebell", hold, "kb_hang", eid="kb", k=kb), keep=True, turn_to=(1.0 if hold == "R" else -1.0, 180.0, w * w * (3 - 2 * w)))])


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
    n, memo = 26, {}

    def rope(D, Hp):
        """The points of the rope between the tips of both handles, where the hands really are."""
        ends = {}
        for sd in "LR":
            g, F = c.grip_frame(D, Hp, sd)
            ends[sd] = g + F[:, 1] * 0.105
        k_ = tuple(np.round(np.concatenate([ends["L"], ends["R"]]), 5))
        if memo.get("k") != k_:
            R = axis[2] + 0.004
            pts = []
            for k in range(n + 1):
                q = k / n
                p = ends["L"] * (1 - q) + ends["R"] * q
                r = R * math.sin(math.pi * q) ** 0.62
                lag = -0.16 * math.sin(math.pi * q)                      # the middle of the rope trails a little
                p = p + np.array([(q - 0.5) * 0.34 * math.sin(math.pi * q), r * math.sin(ph - lag), -r * math.cos(ph - lag)])
                p[2] = max(p[2], 0.007)
                pts.append(p)
            memo.update(k=k_, pts=pts)
        return memo["pts"]

    def build():
        spec, eq, ex = b0()
        out = list(eq) + [seg(f"jr{k}", lambda p_, D, Hp, cx, k=k: rope(D, Hp)[k], lambda p_, D, Hp, cx, k=k: rope(D, Hp)[k + 1], 0.0055, "strap") for k in range(n)]
        for sd in "LR":                                                  # the handle: from the heel of the fist to where the rope comes out
            def at(p_, D, Hp, cx, sd=sd, w=0.0):
                g, F = c.grip_frame(D, Hp, sd)
                return g + F[:, 1] * w
            out.append(seg(f"jh{sd}", lambda p_, D, Hp, cx, at=at: at(p_, D, Hp, cx, w=-0.05), lambda p_, D, Hp, cx, at=at: at(p_, D, Hp, cx, w=0.107), 0.0115, "rubber"))
        return spec, out, ex
    fr.build = build
    return fr


# ================================================================== muscle-up
@x("muscle-up")
def muscle_up(c, t, L, row):
    """From a dead hang the bar is pulled to the chest, the chest leans over it while the elbows turn from below the bar to behind it,
    and the arms press to a straight support above the bar."""
    u = L(0.0, 1.0)
    S = c.S
    gw = c.sw * 1.35
    bar_h = fam.hang_bar_h(c)
    bar = np.array([0.0, 0.0, bar_h])
    hang = math.sqrt(max(c.Lh ** 2 - max(gw / 2 - c.sw / 2, 0) ** 2, 0.01)) * 0.985
    d = _pch(u, [(0.0, hang), (0.30, 0.27 * S), (0.41, 0.09 * S), (0.50, -0.09 * S), (0.60, -0.215 * S), (0.72, -0.27 * S), (1.0, -c.Lh * 0.80)])       # how far the shoulders are below the bar
    y = _pch(u, [(0.0, -0.02), (0.30, -0.17 * S), (0.41, -0.245 * S), (0.50, -0.225 * S), (0.60, -0.09 * S), (0.72, 0.05 * S), (1.0, 0.03 * S)])      # and in front of (+) or behind it: they go round the hands
    lean = _pch(u, [(0.0, 0.0), (0.30, -16.0), (0.41, -12.0), (0.50, 12.0), (0.62, 40.0), (0.74, 34.0), (1.0, 5.0)])
    turn = math.radians(_pch(u, [(0.0, 0.0), (0.30, 8.0), (0.41, 48.0), (0.50, 78.0), (0.62, 112.0), (1.0, 118.0)]))
    pole = _pch(u, [(0.0, (0.75, 0.15, -0.6)), (0.30, (0.65, 0.05, -0.8)), (0.41, (0.60, 0.0, -1.0)), (0.50, (0.60, -0.45, -0.75)), (0.60, (0.50, -1.0, -0.15)), (0.72, (0.45, -1.0, 0.25)), (1.0, (0.45, -1.0, 0.1))])
    arms = arm_ik(lambda D, Hp, c_, sd: bar + X * SIDES[sd] * gw / 2, lambda D, Hp, c_, sd: -SIDES[sd] * X, tuple(pole), curl=0.9,
                  fing=lambda D, Hp, c_, sd: Z * math.cos(turn) + Y * math.sin(turn))
    swing = _pch(u, [(0.0, 0.0), (0.35, 0.30), (0.58, 0.12), (1.0, -0.04)])
    knee = _pch(u, [(0.0, 12.0), (0.40, 24.0), (0.62, 40.0), (1.0, 14.0)])
    legs = fam.legs_fk((0.05, 0.03 + swing, -1), knee=knee, kbend=(0, -1, 0), fdir=(0, 0.35, -1))
    fr = c.stand(legs, pz=bar_h - d - 0.45, py=0.0, pel=(lean, 0, 0), spine=(6 * (1 - u), 0, 0), arms=arms, balance=None, reach=False, planted=(),
                 equip=[dict(E("pullup_station", (0, 0, 0), eid="station", height=bar_h, width=1.3), fit=True)], neck=(-12 * (1 - u), 0, 0))
    b0 = fr.build

    def build():                                      # the pelvis goes where it brings the shoulders to their place
        spec, eq, ex = b0()
        for _ in range(3):
            D, Hp = c.torso(spec)
            m = 0.5 * (Hp[c.r.bi("upperarm01.L")] + Hp[c.r.bi("upperarm01.R")])
            spec["pelvis"] = np.asarray(spec["pelvis"], float) + np.array([0.0, y - m[1], bar_h - d - m[2]])
        D, Hp = c.torso(spec)
        for sd in "LR":
            spec["arm"][sd] = arms[sd](D, Hp, c)
        return spec, eq, ex
    fr.build = build
    return fr


# ================================================================== swings from hand to hand
@x("alternating-single-arm-kettlebell-swing")
def alt_swing(c, t, L, row):
    """One swing with the right hand, one with the left: the hips throw the bell to the height of the chest, where it floats for a
    moment and the other hand takes the handle; the free arm swings beside the body (cycle of two swings)."""
    t = t % 1.0
    h, P = (t * 2.0) % 1.0, "R" if t < 0.5 else "L"                      # h: from one hand-over (top) to the next
    w = 0.5 + 0.5 * math.cos(2 * math.pi * h)                            # 1: standing tall, the bell in front of the chest; 0: hinged, the bell behind the knees
    th = math.radians(-28 + 116 * w)
    d = np.array([0.0, math.sin(th), -math.cos(th)])
    off = _ez(0.02, 0.24, h) - _ez(0.76, 0.98, h)                        # how far the free hand is away from the handle
    e = 0.045 * (1.0 - _ez(0.03, 0.18, h) + _ez(0.82, 0.97, h))          # both hands share the handle at the top

    def grip(D, Hp):
        return fam.sh_mid(D, Hp, c) + d * c.Lh * 0.935

    def hand(sd):
        s = SIDES[sd]

        def f(D, Hp, c_):
            g = grip(D, Hp)
            if sd == P:
                return dict(grip=g + X * s * e, thumb=np.array([-s, 0.0, 0.0]), pole=np.array([s * (1 - 1.25 * (1 - w)), -0.2 + 0.75 * (1 - w), 0.3]), curl=0.9)
            sh, R0 = fam.shoulder(D, Hp, c, sd), D[c.r.bi("spine01")]
            free = sh + R0 @ unit(np.array([s * 0.52, -0.34, -1.0])) * c.Lh * 0.93
            p = (g + X * s * 0.045) * (1 - off) + free * off + X * s * 0.07 * math.sin(math.pi * off)
            v = p - sh
            p = sh + v * min(1.0, c.Lh * 0.965 / max(float(np.linalg.norm(v)), 1e-6))
            return dict(grip=p, thumb=unit(np.array([-s, 0.0, 0.0]) * (1 - off) + (R0 @ np.array([-s * 0.35, 1.0, 0.0])) * off), pole=unit(np.array([s, -0.4, 0.2])), curl=0.9 - 0.55 * off)
        return f

    def bell(D, Hp, c_, ex):
        z = -d
        return E("kettlebell", grip(D, Hp), np.stack([X, np.cross(z, X), z], axis=1), eid="kb", dyn=True)
    return c.stand(c.feet(w=c.hw * 1.85, toe=20), hk=0.80 + 0.19 * w, pel=(62 - 64 * w, 0, 0), spine=(4 - 4 * w, 0, 0), neck=(-30 + 30 * w, 0, 0), arms={"L": hand("L"), "R": hand("R")}, equip=[bell], balance="com", load=0.1)


# ================================================================== jumps from place to place
def _jumps(c, t, st, low=0.80, apex=0.10, t0=0.36, t1=0.80, lean=(24, 6), ua=((0.15, -0.45, -0.85), (0.15, 0.60, 0.25)), el=(20, 30), clear=0.09, equip=(), arms=None, glide=0.5, edge=False):
    """Jumps from station to station and round again (cycle).  A station is the lowest point of a crouch: fL, fR (feet), p (pelvis x, y),
    hL, hR (heels up), z (pelvis height).  The legs stretch, both feet leave the floor at t0 and land at t1 on the toes; what flies
    keeps its speed over the ground and follows a throw in height.  edge: a foot that goes up on to a box rises before it moves in over it
    (and comes out before it drops)."""
    n = len(st)
    v = (t % 1.0) * n
    i = min(int(v), n - 1)
    h, A, B = v - i, st[i], st[(i + 1) % n]
    base = lambda q: min(q["fL"][2], q["fR"][2])
    zl = lambda q: q.get("z", c.pz * low + base(q))
    up = lambda q: c.pz * 0.965 + base(q) + 0.055 * c.S
    zt = [(0.0, zl(A)), (t0, max(up(A), zl(A))), (0.5 * (t0 + t1), max(up(A), up(B)) + apex), (t1, max(up(B), zl(B)) - 0.03 * c.S), (1.0, zl(B))]
    pa, pb = np.asarray(A["p"], float), np.asarray(B["p"], float)
    pxy = _pch(h, [(0.0, pa), (t0, pa + 0.16 * (pb - pa)), (t1, pb - 0.08 * (pb - pa)), (1.0, pb)])
    f = min(1.0, max(0.0, (h - t0) / (t1 - t0)))
    fs = glide * f + (1 - glide) * f * f * (3 - 2 * f)
    kv = dict(pz=_pch(h, zt), px=float(pxy[0]), py=float(pxy[1]), pitch=_pch(h, [(0.0, lean[0]), (t0, lean[1]), (t1, lean[1] + 5.0), (1.0, lean[0])]))
    for sd in "LR":
        a, b = np.asarray(A["f" + sd], float), np.asarray(B["f" + sd], float)
        ha, hb = A.get("h" + sd, 0.0), B.get("h" + sd, 0.0)
        kv["f" + sd] = a + (b - a) * fs + Z * (clear * 4 * f * (1 - f))
        dz = float(b[2] - a[2])
        if edge and abs(dz) > 0.05 and 0.0 < f < 1.0:
            q = f if dz > 0 else 1.0 - f
            if edge == "soft":                                           # there is room in front of the edge
                go = _pch(q, [(0.0, 0.0), (0.30, 0.17), (0.62, 0.62), (1.0, 1.0)])
                up_ = _pch(q, [(0.0, 0.0), (0.28, 0.42), (0.60, 1.0 + 0.8 * clear / abs(dz)), (0.80, 1.0 + 0.55 * clear / abs(dz)), (1.0, 1.0)])
            else:
                go = _pch(q, [(0.0, 0.0), (0.34, 0.09), (0.60, 0.50), (1.0, 1.0)])
                up_ = _pch(q, [(0.0, 0.0), (0.30, 0.66), (0.54, 1.0 + clear / abs(dz)), (0.80, 1.0 + 0.45 * clear / abs(dz)), (1.0, 1.0)])
            lo_, hi_ = (a, b) if dz > 0 else (b, a)
            kv["f" + sd] = np.array([*(lo_ + (hi_ - lo_) * go)[:2], lo_[2] + abs(dz) * up_])
        kv["h" + sd] = _pch(h, [(0.0, ha), (0.5 * t0, ha + 3.0), (t0, max(ha, 44.0)), (0.5 * (t0 + t1), max(30.0, 0.5 * (ha + hb))), (t1, max(hb, 20.0)), (t1 + 0.45 * (1 - t1), hb), (1.0, hb)]) if edge != "soft" else \
            _pch(h, [(0.0, ha), (0.5 * t0, ha + 0.40 * max(0.0, 26.0 - ha)), (t0, max(ha, 26.0)), (0.5 * (t0 + t1), 30.0), (t1, max(hb, 18.0)), (1.0, hb)])      # light on the toes all the time
        kv["g" + sd] = 1.0 if h <= t0 or h >= t1 else 0.0
    far = min(float(kv["f" + sd][2]) + c.ankle_rise(kv["h" + sd]) for sd in "LR") + 0.998 * c.pz          # the legs never lock in the air
    q = (kv["pz"] - (far - 0.025)) / 0.025
    if q > 0:
        kv["pz"] = far - 0.025 + 0.025 * q / (1.0 + q)
    k = _pch(h, [(0.0, 0.0), (t0, 0.72), (0.5 * (t0 + t1), 1.0), (t1, 0.62), (1.0, 0.0)])
    kv["ua"], kv["el"] = _turn(ua[0], ua[1], k), el[0] + (el[1] - el[0]) * k
    return keyed_stand(c, kv, equip=list(equip), arms=arms)


@x("box-shuffle", "lateral-box-shuffle", "balance-trainer-lateral-cross-over-jump")
def box_shuffle(c, t, L, row):
    """One foot on top of the box (or dome), the other on the floor beside it; a hop sideways over it switches the feet (cycle)."""
    dome = "balance" in row["key"]
    h = DOME if dome else 0.3 * c.S
    w = (0.45 if dome else 0.30) * c.S                                   # foot on the floor this far from the middle of the box (dome)
    m = 0.05
    A = dict(fL=(-w, 0, 0), fR=(m, 0, h), p=(-0.42 * w, 0.0), z=c.pz * 0.86 + 0.25 * h)
    B = dict(fL=(-m, 0, h), fR=(w, 0, 0), p=(0.42 * w, 0.0), z=c.pz * 0.86 + 0.25 * h)
    eq = [E("bosu", (0, 0.05, 0), eid="bosu")] if dome else [E("plyo_box", (0, 0.05, 0), eid="box", size=(0.36, 0.62, h))]
    return _jumps(c, t, [A, B] if dome else [A, B, A, B], apex=0.10 if dome else 0.05, lean=(18, 8), ua=((0.18, -0.25, -0.95), (0.35, 0.35, -0.75)), el=(70, 75), clear=0.10 if dome else 0.05, equip=eq, edge=not dome)


@x("balance-trainer-lateral-jump")
def bt_lateral_jump(c, t, L, row):
    """Both feet jump sideways onto the dome, off it to the other side and back the same way (cycle)."""
    d, w = 0.52 * c.S, c.hw * 0.55
    st = [dict(fL=(x_ - w, 0, z_), fR=(x_ + w, 0, z_), p=(x_, 0.0)) for x_, z_ in ((-d, 0.0), (0.0, DOME), (d, 0.0), (0.0, DOME))]
    return _jumps(c, t, st, apex=0.09, ua=((0.15, -0.25, -0.95), (0.15, 0.75, -0.50)), equip=[E("bosu", (0, 0.05, 0), eid="bosu")])


@x("balance-trainer-front-back-cross-jump")
def bt_front_back(c, t, L, row):
    """Both feet jump forward onto the dome, on over it to the floor and back the same way (cycle, side view)."""
    d, w = 0.50 * c.S, c.hw * 0.55
    st = [dict(fL=(-w, y_, z_), fR=(w, y_, z_), p=(0.0, y_ - 0.01)) for y_, z_ in ((-d, 0.0), (0.0, DOME), (d, 0.0), (0.0, DOME))]
    return _jumps(c, t, st, apex=0.09, ua=((0.15, -0.25, -0.95), (0.15, 0.75, -0.50)), equip=[E("bosu", (0, 0.05, 0), eid="bosu")])


@x("balance-trainer-toe-tap")
def bt_toe_tap(c, t, L, row):
    """Facing the dome, the toes of one foot tap its top; a quick skip changes the feet (cycle)."""
    w, y, z = c.hw * 0.55, 0.43 * c.S, c.pz
    A = dict(fL=(-w, 0, 0), fR=(w * 0.7, y, DOME + 0.032), hR=26, p=(-0.3 * w, 0.03), z=z * 0.95)
    B = dict(fL=(-w * 0.7, y, DOME + 0.032), fR=(w, 0, 0), hL=26, p=(0.3 * w, 0.03), z=z * 0.95)
    n = 4
    a = (t % 1.0) * n % 2.0
    k = 0.5 - 0.5 * math.cos(math.pi * a)                                # 0: right foot on the dome, 1: left foot
    arms = {sd: arm_fk(tuple(_turn((0.15, 0.40, -0.85), (0.15, -0.45, -0.85), k if sd == "L" else 1 - k)), elbow=85, thumb="neutral", curl=0.45, sides=sd)[sd] for sd in "LR"}
    return _jumps(c, t, [A, B, A, B], apex=0.02, t0=0.24, t1=0.82, lean=(6, 5), clear=0.115, arms=arms, equip=[E("bosu", (0, y + 0.05, 0), eid="bosu")])


@x("balance-trainer-alternating-lunge-jump")
def bt_lunge_jump(c, t, L, row):
    """Split stance with the front foot on the dome: a jump, the legs change places in the air and the other foot lands on the dome
    (cycle, side view)."""
    w, fy, by = c.hw * 0.5, 0.36 * c.S, -0.52 * c.S
    z = c.pz * 0.62 + DOME * 0.5
    A = dict(fL=(-w, fy, DOME), fR=(w, by, 0.0), hR=68, p=(0.0, 0.0), z=z)
    B = dict(fL=(-w, by, 0.0), fR=(w, fy, DOME), hL=68, p=(0.0, 0.0), z=z)
    k = 0.5 - 0.5 * math.cos(2 * math.pi * t)                            # the arm opposite to the front foot is in front
    arms = {sd: arm_fk(tuple(_turn((0.12, 0.55, -0.65), (0.12, -0.60, -0.75), k if sd == "R" else 1 - k)), elbow=75, thumb="neutral", curl=0.45, sides=sd)[sd] for sd in "LR"}
    return _jumps(c, t, [A, B], apex=0.12, lean=(8, 4), clear=0.13, arms=arms, equip=[E("bosu", (0, fy + 0.05, 0), eid="bosu")])


# ================================================================== suspension skater
@x("suspension-ice-skater")
def susp_skater(c, t, L, row):
    """Facing the anchor with both hands on the handles: the skater jump from one bent leg to the other, the straps help to land softly
    (cycle)."""
    return on_straps(c, skater(c, t, L, row), reach=0.80, anchor=np.array([0.0, 1.35 * c.S, 2.4]), wide=0.10)


# ================================================================== landmine from hand to hand
@x("landmine-press-and-catch")
def landmine_catch(c, t, L, row):
    """Facing the landmine: one hand presses the end of the bar up and forward, over the middle the other hand catches it and brings it
    down to its own shoulder; press and pass back (cycle)."""
    t = t % 1.0
    h, P = (t * 2.0) % 1.0, "R" if t < 0.5 else "L"                      # h: from one catch (top) to the next
    s = SIDES[P]
    w = _pch(h, [(0.0, 1.0), (0.10, 0.94), (0.44, 0.0), (0.58, 0.0), (0.90, 0.95), (1.0, 1.0)])          # 1: arm straight, the bar over the middle
    dip = _pch(h, [(0.0, 0.0), (0.40, 0.6), (0.56, 1.0), (0.80, 0.0), (1.0, 0.0)])
    off = _ez(0.02, 0.26, h) - _ez(0.72, 0.97, h)                        # how far the free hand is away from the bar
    piv = np.array([0.0, 1.75 * c.S, 0.06])

    def end(D, Hp):
        top = fam.sh_mid(D, Hp, c) + unit(np.array([0.0, 1.0, 0.85])) * c.Lh * 0.93
        low = fam.shoulder(D, Hp, c, P) + D[c.r.bi("spine01")] @ (np.array([-s * 0.035, 0.150, -0.035]) * c.S)
        return low * (1 - w) + top * w

    def hand(sd):
        q = SIDES[sd]

        def f(D, Hp, c_):
            g = end(D, Hp)
            both = 0.030 * (1.0 - _ez(0.02, 0.18, h) + _ez(0.80, 0.97, h))
            if sd == P:
                return dict(grip=g + X * q * both, thumb=unit(np.array([-q * 0.35, 0.0, 1.0])), pole=np.array([q, -0.4, -0.6]), curl=0.85)
            sh, R0 = fam.shoulder(D, Hp, c, sd), D[c.r.bi("spine01")]
            p = (g + X * q * 0.030) * (1 - off) + (sh + R0 @ (np.array([q * 0.02, 0.30, -0.27]) * c.S)) * off
            return dict(grip=p, thumb=unit(np.array([-q * 0.35, 0.0, 1.0])), pole=np.array([q, -0.4, -0.6]), curl=0.85 - 0.45 * off)
        return f

    def bar(D, Hp, c_, ex):
        d = end(D, Hp) - piv
        return E("landmine_bar", piv, frame3(d, Z), eid="lm", dyn=True, length=float(np.linalg.norm(d)) + 0.065)
    return c.stand(c.feet(w=c.hw * 1.7, toe=10), hk=0.975 - 0.035 * dip, pel=(11 + 4 * dip, 0, -s * 5 * (1 - w)), spine=(2, 0, -s * 5 * (1 - w)), neck=(-8, 0, s * 8 * (1 - w)), arms={"L": hand("L"), "R": hand("R")},
                   equip=[bar, E("landmine_base", piv * np.array([1, 1, 0]), eid="lbase")], balance="com", load=0.2)


# ================================================================== bow and arrow with a band
@x("band-single-arm-archer-pull")
def archer_pull(c, t, L, row):
    """The band in both hands, arms straight in front of the chest: one arm stays, the other elbow draws back at shoulder height like
    a bow and the chest turns a little with it (sides alternate)."""
    k = L(0.0, 1.0)

    def far(D, Hp, c_, sd):
        return fam.shoulder(D, Hp, c, sd) + unit(np.array([0.10 + 0.06 * k, 1.0, -0.02])) * c.Lh * 0.96

    def near(D, Hp, c_, sd):
        R0, sh = D[c.r.bi("spine01")], fam.shoulder(D, Hp, c, "R")
        a = sh + unit(np.array([-0.10, 1.0, -0.02])) * c.Lh * 0.96
        b = sh + R0 @ (np.array([0.005, 0.13, -0.005]) * c.S)
        return a + (b - a) * k
    arms = dict(arm_ik(far, (0, 0, 1), (1, -0.3, -0.8), curl=0.9, sides="L"),
                **arm_ik(near, (0, 0, 1), lambda D, Hp, c_, sd: unit(np.array([1.0, -0.3, -0.8]) * (1 - k) + D[c.r.bi("spine01")] @ np.array([1.0, -1.0, 0.05]) * k), curl=0.9, sides="R"))
    return c.stand(c.feet(w=c.hw * 1.3, toe=8), hk=0.985, pel=(3, 0, 0), spine=(0, 0, 18 * k), neck=(0, 0, -16 * k), arms=arms, balance="com", equip=[seg("band", "gripL", "gripR", 0.009, "band")])


# ================================================================== kicks
@x("squat-side-kick")
def squat_side_kick(c, t, L, row):
    """Hands in front of the chest: a squat, up on one leg while the other kicks out to the side, down into the next squat and a kick to
    the other side (cycle, front view)."""
    t = t % 1.0
    h, sd = (t * 2.0) % 1.0, "R" if t < 0.5 else "L"                     # h: from the bottom of one squat to the bottom of the next
    s, w = SIDES[sd], c.hw * 1.15
    dn = _pch(h, [(0.0, 1.0), (0.08, 0.97), (0.34, 0.03), (0.42, 0.0), (0.66, 0.0), (0.92, 0.97), (1.0, 1.0)])
    k = _ez(0.26, 0.48, h) - _ez(0.54, 0.76, h)
    q = _ez(0.14, 0.32, h) - _ez(0.72, 0.88, h)                          # the weight over the standing foot
    legs = c.feet(w=w, toe=14)
    fr = c.stand(legs, pz=c.pz * (0.975 - 0.335 * dn), px=-s * 0.93 * w * q, py=-0.015 - 0.115 * c.S * dn, pel=(5 + 27 * dn, -s * 11 * k, 0), spine=(4 * dn, -s * 5 * k, 0), neck=(-3 - 17 * dn, s * 9 * k, 0),
                 arms=arm_fk((0.16, 0.62, -0.62), elbow=112, bend=(-0.25, 1, 1), curl=0.95), balance=None, reach=False, planted=("L" if sd == "R" else "R",))

    def kick(R0, v):
        return dict(thigh=unit(np.array([s * (0.12 + 1.02 * v), 0.04, -1.0 + 0.62 * v])), knee=10 + 34 * math.sin(math.pi * v) ** 2 - 4 * v, kbend=np.array([0.0, -1.0, -0.35 * v]), fdir=np.array([s * 0.10, 1.0, -0.10 + 0.25 * v]))
    return fam.leaving(c, fr, k, kick, sd, over=0.35)


@x("walking-front-kick")
def walking_front_kick(c, t, L, row):
    """Standing tall with the arms in front: a straight leg swings up and the opposite hand reaches for its toes, the foot comes down
    and the other leg follows (sides alternate)."""
    sd = row.get("_side", "R")
    s, k = SIDES[sd], L(0.0, 1.0)
    o = "L" if sd == "R" else "R"
    w = c.hw * 0.55
    q = _ez(0.0, 0.35, k)

    def leg(R0, v):
        a = math.radians(2 + 88 * v)
        return dict(thigh=np.array([s * 0.03, math.sin(a), -math.cos(a)]), knee=5 + 6 * v, kbend=np.array([0, -1, 0]), fdir=unit(np.array([0, math.cos(a) + 0.35, math.sin(a)])))

    def reach_(side):
        z = SIDES[side]
        v = k if side == o else 0.0

        def f(D, Hp, c_, sd_):
            sh = fam.shoulder(D, Hp, c, side)
            a = sh + unit(np.array([z * 0.10, 1.0, -0.12 - 0.25 * (k if side != o else 0.0)])) * c.Lh * 0.95
            a1 = math.radians(2 + 88 * k)
            toe = c.J(D, Hp, f"upperleg01.{sd}") + np.array([s * 0.03, math.sin(a1), -math.cos(a1)]) * (c.leg + 0.06) + np.array([-s * 0.03, -0.02, 0.10])
            p = a * (1 - v) + toe * v
            d = p - sh
            return sh + d * min(1.0, c.Lh * 0.965 / max(float(np.linalg.norm(d)), 1e-6))
        return arm_ik(f, (0, 0.1, 1), (0.6, -0.3, -1), curl=0.25, sides=side)[side]
    fr = c.stand({x_: c.foot(SIDES[x_] * w, 0.0, 6) for x_ in "LR"}, pz=c.pz * 0.985, px=-s * 0.9 * w * q, pel=(3 - 2 * k, 0, 0), spine=(12 * k, 0, s * 12 * k), neck=(-2, 0, -s * 8 * k),
                 arms={x_: reach_(x_) for x_ in "LR"}, balance=None, reach=False, planted=(o,))
    return fam.leaving(c, fr, k, leg, sd, over=0.4)


@x("single-leg-cycles")
def sl_cycles(c, t, L, row):
    """Beside a wall with one hand on it: the free leg runs in a circle - knee up in front, the foot reaches out, claws back under the
    body, the heel comes to the glutes (cycle)."""
    t = t % 1.0
    th, kn = _pch(t, [(0.0, (82.0, 96.0)), (0.15, (76.0, 40.0)), (0.30, (40.0, 17.0)), (0.44, (5.0, 25.0)), (0.58, (-22.0, 40.0)), (0.72, (-14.0, 104.0)), (0.86, (36.0, 122.0)), (1.0, (82.0, 96.0))])
    a = math.radians(float(th))
    sh = a - math.radians(float(kn))                                     # the way the shin points
    leg = dict(thigh=np.array([0.04, math.sin(a), -math.cos(a)]), knee=float(kn), kbend=np.array([0, -math.cos(a), -math.sin(a)]), fdir=np.array([0.0, math.cos(sh - 0.12), math.sin(sh - 0.12)]))
    wx = -0.56 * c.S
    armL = arm_ik(lambda D, Hp, c_, sd: np.array([wx + 0.004, 0.09 * c.S, 1.24 * c.S]), (0, 1, -0.2), (0.2, -0.6, -1.0), key="palm", curl=0.05, fing=(0, 0.2, 1), sides="L")
    v = 0.5 - 0.5 * math.cos(2 * math.pi * (t + 0.08))                   # the free arm runs against the leg
    armR = arm_fk(tuple(_turn((0.14, -0.62, -0.80), (0.12, 0.42, -0.90), v)), elbow=82, thumb="neutral", curl=0.45, sides="R")
    return c.stand({"L": c.foot(-c.hw * 0.3, 0, 6), "R": leg}, hk=0.99, pel=(4, 0, 0), arms=dict(armL, **armR), planted=("L",), balance="com", equip=[E("wall", (wx, 0, 0), R=rz(-90), eid="wall")])


# ================================================================== skipping for height
@x("power-skip")
def power_skip(c, t, L, row):
    """A skip for height: from one foot the body flies up while the other knee and the opposite arm drive up, it lands on the same foot,
    steps over to the other one and the next skip follows (cycle, side view)."""
    t = t % 1.0
    h, Q = (t * 2.0) % 1.0, "R" if t < 0.5 else "L"                      # Q: the knee that drives up; P: the foot that jumps and lands
    P = "L" if Q == "R" else "R"
    S, w = c.S, c.hw * 0.45
    T0, T1 = 0.30, 0.70
    f = min(1.0, max(0.0, (h - T0) / (T1 - T0)))
    fly = 0.17 * S * 4 * f * (1 - f)
    heel = _pch(h, [(0.0, 6.0), (0.14, 4.0), (T0, 46.0), (0.5, 38.0), (T1, 24.0), (0.80, 2.0), (1.0, 6.0)])
    pz = _pch(h, [(0.0, 0.965), (0.13, 0.930), (T0, 0.985), (T1, 0.975), (0.84, 0.930), (1.0, 0.965)]) * c.pz + fly + c.ankle_rise(heel) * 0.85
    legs = {P: c.foot(SIDES[P] * w, 0.0, 6, heel, fly), Q: c.foot(SIDES[Q] * w, 0.0, 6, 6.0)}
    k = _ez(0.02, 0.36, h) - _ez(0.60, 0.98, h)
    a = 0.5 + 0.5 * math.cos(2 * math.pi * (t - 0.215))                  # 1: the left arm in front (right knee up)
    arms = {sd: arm_fk(tuple(_turn((0.16, -0.66, -0.76), (0.12, 0.86, -0.12), a if sd == "L" else 1 - a)), elbow=78, thumb="neutral", curl=0.45, sides=sd)[sd] for sd in "LR"}
    fr = c.stand(legs, pz=pz, px=SIDES[P] * w * 0.35 * math.sin(math.pi * h), py=0.01, pel=(4, 0, 0), spine=(2, 0, SIDES[Q] * -8 * k), neck=(0, 0, SIDES[Q] * 6 * k), arms=arms, balance=None, reach=False, planted=(P,) if h <= T0 or h >= T1 else ())

    def knee(R0, v):
        b = math.radians(2 + 90 * v)
        return dict(thigh=np.array([SIDES[Q] * 0.03, math.sin(b), -math.cos(b)]), knee=6 + 94 * v, fdir=np.array([0, 1.0, 0.12 * v]))
    pl = fr.planted
    fr = fam.leaving(c, fr, k, knee, Q, over=0.45)
    fr.planted = pl
    return fr


# ================================================================== carioca
@x("high-knee-carioca")
def carioca(c, t, L, row):
    """Moving sideways: the trailing leg drives its knee up and crosses over in front, the other leg steps out behind it; then the same
    way back with the other leg (cycle, front view)."""
    t = t % 1.0
    h, m = (t * 2.0) % 1.0, 1.0 if t < 0.5 else -1.0                     # m = 1: to his right, the left knee crosses over
    S, w = c.S, c.hw * 0.95
    cr, D_ = 0.23 * S, 0.23 * S + 2 * w                                  # the crossing foot lands this far past the other one; the way of one crossing
    P, Q = ("R", "L") if m > 0 else ("L", "R")                           # Q crosses over, P stands and then steps out
    x0 = -D_ / 2                                                         # middle of the stance at the start (in the direction of the way)
    xp, xq = x0 + w, x0 - w
    T1, T2 = 0.52, 0.94
    legs = {}
    sole = c.foot(0.0, 0.0, 4)
    an, _ = fam.planted_ankle(c, sole, "R")
    za, ya = float(an[2]), float(an[1])
    up = lambda a, b, v: a + (b - a) * v
    if h < T1:                                                           # the knee goes up and over
        v = h / T1
        xx = _pch(v, [(0.0, xq), (0.22, xq + 0.10 * (xp - xq)), (0.55, xp + 0.02 * S), (1.0, xp + cr)])
        yy = _pch(v, [(0.0, 0.0), (0.48, 0.34 * S), (0.72, 0.27 * S), (1.0, 0.10 * S)])
        zz = _pch(v, [(0.0, 0.0), (0.50, 0.455 * S), (1.0, 0.0)])
        legs[Q] = dict(ankle=np.array([m * xx, ya + yy, za + zz]), fdir=unit(np.array([0.0, 1.0, -0.25 * math.sin(math.pi * v)])), fup=Z, pole=np.array([m * 0.45, 1.0, 0.25]))
        legs[P] = c.foot(m * xp, 0.0, 4)
        pl = (P,)
    else:
        v = min(1.0, (h - T1) / (T2 - T1))
        legs[Q] = c.foot(m * (xp + cr), 0.10 * S, 4)
        xx, zz = up(xp, xp + D_, v * v * (3 - 2 * v)), 0.10 * S * math.sin(math.pi * v)
        yy = -0.07 * S * math.sin(math.pi * v)
        legs[P] = dict(ankle=np.array([m * xx, ya + yy, za + zz]), fdir=unit(np.array([0.0, 1.0, -0.45 * math.sin(math.pi * v)])), fup=Z, pole=np.array([m * 0.10, 1.0, 0.0])) if 0.0 < v < 1.0 else c.foot(m * xx, 0.0, 4)
        pl = (Q,)
    # the crossing foot walks back from its place in front to the line of the feet while the other one steps
    if h >= T1:
        legs[Q] = c.foot(m * (xp + cr), 0.10 * S * (1 - _ez(T1 + 0.30, 1.0, h)), 4)
    k = _ez(0.0, 0.26, h) - _ez(0.30, T1, h)
    px = _pch(h, [(0.0, x0), (0.16, x0 + 0.70 * w), (0.40, xp + 0.25 * cr), (T1, xp + 0.55 * cr), (0.74, xp + 0.95 * cr), (1.0, x0 + D_)])
    pz = c.pz * _pch(h, [(0.0, 0.955), (0.25, 0.985), (T1, 0.950), (0.72, 0.965), (1.0, 0.955)])
    a = 0.30 * math.sin(math.pi * h)
    arms = {sd: arm_fk((0.75, 0.25 + a * (1 if sd == P else -1), -0.55), elbow=48, thumb="neutral", curl=0.45, sides=sd)[sd] for sd in "LR"}
    return c.stand(legs, pz=pz, px=m * px, py=0.0, pel=(4, 0, m * 24 * k), spine=(2, 0, -m * 22 * k), neck=(0, 0, 0), arms=arms, balance=None, reach=False, planted=pl)


# ================================================================== running drills
def _angles(D, s, th, kn, fdir=None, wide=0.03):
    """A leg from the angle of the thigh (0 = straight down, 90 = level in front) and of the knee."""
    a = math.radians(th)
    sh = a - math.radians(kn)
    f = np.array([0.0, math.cos(sh - 0.10), math.sin(sh - 0.10)]) if fdir is None else np.asarray(fdir, float)
    return dict(thigh=np.array([s * wide, math.sin(a), -math.cos(a)]), knee=kn, kbend=np.array([0.0, -math.cos(a), -math.sin(a)]), fdir=f)


@x("bounds")
def bounds(c, t, L, row):
    """Long running jumps from one leg to the other: a powerful push from behind with the other knee driven high, a long flight with the
    legs apart, landing on the other foot; running arms.  Shown on the spot: the standing foot travels back under the body (cycle)."""
    t = t % 1.0
    S, ST = c.S, 0.27                                                    # ST: the share of the clip that a foot stands
    legs, stand, pl = {}, {}, []

    def foot(sd, u):                                                     # u 0..1 over the time on the floor
        return c.foot(SIDES[sd] * c.hw * 0.42, (0.27 - 0.60 * u) * S, 6, _pch(u, [(0.0, 6.0), (0.18, 0.0), (0.50, 4.0), (1.0, 52.0)]), 0.0)
    ph = {"R": t, "L": (t - 0.5) % 1.0}
    for sd in "LR":
        p = ph[sd]
        stand[sd] = p < ST
        legs[sd] = foot(sd, min(1.0, p / ST)) if stand[sd] else foot(sd, 1.0)
        if stand[sd]:
            pl.append(sd)
    q = (t % 0.5) / 0.5                                                  # one bound: landing 0, push off 0.54, flight to 1
    up = 0.030 * S / c.pz
    pz = c.pz * _pch(q if q >= 0.2 else q + 1.0, [(0.2, 0.895), (2 * ST, 0.978 + up), (0.5 + ST, 0.985 + up + 0.115 * S / c.pz), (1.0, 0.955), (1.2, 0.895)])       # lowest point, push off, top of the flight, landing
    sw = math.cos(2 * math.pi * (t + 0.03))
    arms = {"R": arm_fk((0.12, 0.75 * sw, -0.7), elbow=80, thumb="up", sides="R")["R"], "L": arm_fk((0.12, -0.75 * sw, -0.7), elbow=80, thumb="up", sides="L")["L"]}
    fr = c.stand(legs, pz=pz, pel=(13, 0, 9 * sw), spine=(0, 0, -16 * sw), neck=(-6, 0, 7 * sw), arms=arms, balance=None, reach=False, planted=pl)
    b0 = fr.build

    def fk(sd):
        def f(v):
            th, kn = _pch(v, [(0.0, (-30.0, 10.0)), (0.22, (-27.0, 62.0)), (0.42, (14.0, 118.0)), (0.62, (76.0, 104.0)), (0.74, (84.0, 88.0)), (0.88, (58.0, 34.0)), (1.0, (30.0, 10.0))])
            return _angles(None, SIDES[sd], float(th), float(kn))
        return f

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        for sd in "LR":
            if not stand[sd]:
                spec["leg"][sd] = fam.swing(c, D, Hp, foot(sd, 1.0), foot(sd, 0.0), sd, fk(sd), (ph[sd] - ST) / (1 - ST), 0.22, 0.20)
        return spec, eq, ex
    fr.build = build
    return fr


@x("b-skip")
def b_skip(c, t, L, row):
    """The knee rises to hip height, the lower leg reaches forward and the foot claws back down under the body, then the other side with
    a small skip on the standing foot (cycle)."""
    t = t % 1.0
    w = c.hw * 0.42
    ph = {"R": t, "L": (t + 0.5) % 1.0}                                  # 0 .. 0.5 in the air, 0.5 .. 1 standing (with the skip)

    def hop(p):
        u = min(1.0, max(0.0, (p - 0.60) / 0.24))
        return 0.050 * c.S * 4 * u * (1 - u)
    hz = hop(ph["L"]) + hop(ph["R"])

    def foot(sd, p=None):
        h = 0.0 if p is None else hop(p)
        return c.foot(SIDES[sd] * w, 0.0, 6, 0.0 if p is None else _pch(p, [(0.5, 0.0), (0.56, 0.0), (0.60, 24.0), (0.84, 16.0), (0.90, 0.0), (1.0, 0.0)]), h)
    legs = {sd: foot(sd, ph[sd] if ph[sd] >= 0.5 else None) for sd in "LR"}
    s_ = math.cos(2 * math.pi * (t - 0.02))
    arms = dict(arm_fk((0.12, -0.55 * s_, -1), elbow=88, thumb="neutral", bend=(0, 1, 0.3), curl=0.6, sides="R"), **arm_fk((0.12, 0.55 * s_, -1), elbow=88, thumb="neutral", bend=(0, 1, 0.3), curl=0.6, sides="L"))
    fr = c.stand(legs, pz=c.pz * 0.98 + hz, px=-w * 0.45 * math.sin(2 * math.pi * t), py=0.0, pel=(3, 0, 0), arms=arms, balance=None, reach=False, planted=())
    b0 = fr.build

    def fk(sd):
        def f(v):
            th, kn = _pch(v, [(0.0, (2.0, 8.0)), (0.20, (32.0, 84.0)), (0.44, (86.0, 98.0)), (0.56, (84.0, 72.0)), (0.72, (66.0, 14.0)), (0.86, (34.0, 7.0)), (1.0, (2.0, 8.0))])
            return _angles(None, SIDES[sd], float(th), float(kn))
        return f

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        for sd in "LR":
            if ph[sd] < 0.5:
                spec["leg"][sd] = fam.swing(c, D, Hp, foot(sd), foot(sd), sd, fk(sd), ph[sd] / 0.5, 0.25, 0.25)
        return spec, eq, ex
    fr.build = build
    return fr


# ================================================================== curl to press
@x("biceps-curl-to-shoulder-press")
def curl_to_press(c, t, L, row):
    """Dumbbells beside the thighs, palms forward: a full curl to the front of the shoulders, then the palms turn round while the arms
    press overhead; the same way back."""
    u = L(0.0, 1.0)
    v, p = _ez(0.0, 0.48, u), _ez(0.50, 1.0, u)
    press, eq = fam.press_db(c, p, "oh", w0=c.sw * 0.80, w1=c.sw * 1.05, thumb_mode="arnold")
    start, _ = fam.press_db(c, 0.0, "oh", w0=c.sw * 0.80, w1=c.sw * 1.05, thumb_mode="arnold")

    def arm(sd):
        s = SIDES[sd]

        def f(D, Hp, c_):
            if p > 0.0:
                return press[sd](D, Hp, c)
            a = start[sd](D, Hp, c)
            sh, R0 = fam.shoulder(D, Hp, c, sd), D[c.r.bi("spine01")]
            el = fam.elbow_at(c, sh, a["grip"], a["pole"], sd)
            l1, l2 = float(np.linalg.norm(el - sh)), float(np.linalg.norm(a["grip"] - el))
            ua = _turn(R0 @ np.array([s * 0.13, -0.02, -1.0]), el - sh, v)
            f0, f1, f2 = R0 @ np.array([s * 0.10, 0.14, -1.0]), R0 @ np.array([s * 0.02, 1.0, 0.0]), a["grip"] - el
            fa = _turn(f0, f1, v / 0.46) if v < 0.46 else _turn(f1, f2, (v - 0.46) / 0.54)
            e = sh + ua * l1
            g = e + fa * l2
            out = e - 0.5 * (sh + g)
            low = unit(R0 @ np.array([s * 0.3, -1.0, 0.0]))                 # nearly straight: the elbow points back
            w = min(1.0, float(np.linalg.norm(out)) / 0.06)
            return dict(grip=g, thumb=R0 @ np.array([s, 0.0, 0.0]), pole=unit(out / max(float(np.linalg.norm(out)), 1e-6) * w + low * (1 - w)), curl=0.85)
        return f
    return c.stand(c.feet(w=c.hw * 1.15, toe=8), hk=0.99, pel=(1, 0, 0), spine=(-3 * p, 0, 0), arms={"L": arm("L"), "R": arm("R")}, equip=eq, balance="com", load=0.05)


# ================================================================== lunges that end on one leg
def _step(c, D, Hp, leg0, leg1, sd, v, lift):
    """A foot on its way from leg0 to leg1 (both on the floor), lifted by `lift` in the middle."""
    if v <= 0.0:
        return leg0
    if v >= 1.0:
        return leg1
    (a0, F0), (a1, F1) = fam.planted_ankle(c, leg0, sd), fam.planted_ankle(c, leg1, sd)
    k = v * v * (3 - 2 * v)
    f = _turn(F0 @ Y, F1 @ Y, k)
    R0 = D[c.r.bi("root")]
    return dict(ankle=a0 + (a1 - a0) * k + Z * lift * math.sin(math.pi * v) ** 2, fdir=f, fup=np.cross(R0 @ X, f), pole=np.array([0.0, 1.0, -0.1 + 0.1 * k]))


@x("suspension-crossing-balance-lunge")
def susp_cross_lunge(c, t, L, row):
    """Facing the anchor with both hands on the handles: one foot steps diagonally behind the other and the body lowers; back up, and the
    same knee drives up in front while the standing leg balances (cycle)."""
    t = t % 1.0
    S, w = c.S, c.hw * 0.55
    low = _pch(t, [(0.0, 0.0), (0.14, 0.12), (0.36, 1.0), (0.42, 1.0), (0.62, 0.05), (0.70, 0.0), (1.0, 0.0)])
    side = _pch(t, [(0.0, 0.0), (0.12, 0.85), (0.36, 1.0), (0.66, 1.0), (0.84, 0.95), (1.0, 0.0)])                  # the weight over the left foot
    st, back = c.foot(w, 0.0, 6), c.foot(-w - 0.30 * S, -0.52 * S, 12, 66.0)
    fr = c.stand({"L": c.foot(-w, 0.0, 6), "R": st}, pz=c.pz * (0.982 - 0.285 * low), px=-w * 0.9 * side - 0.035 * S * low, py=-0.135 * S * low, pel=(4 + 6 * low, 0, 0), balance=None, reach=False, planted=("L",))
    b0 = fr.build

    def fk(v):
        th, kn = _pch(v, [(0.0, (-26.0, 70.0)), (0.22, (4.0, 84.0)), (0.46, (86.0, 98.0)), (0.62, (86.0, 98.0)), (1.0, (3.0, 8.0))])
        return _angles(None, 1.0, float(th), float(kn), fdir=(0, 1.0, -0.25))

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        spec["leg"]["R"] = _step(c, D, Hp, st, back, "R", min(1.0, max(0.0, (t - 0.03) / 0.27)), 0.10) if t < 0.44 else fam.swing(c, D, Hp, back, st, "R", fk, (t - 0.44) / 0.54, 0.35, 0.35)
        return spec, eq, ex
    fr.build = build
    return on_straps(c, fr, reach=0.90 - 0.06 * low, anchor=np.array([0.0, 1.35 * S, 2.4]), wide=0.06)


@x("mini-band-lunge-kickback")
def mb_lunge_kick(c, t, L, row):
    """A mini band round the ankles: a step back into a lunge, then up onto the front leg while the back leg stays straight and lifts
    behind the body against the band; the foot comes back beside the other one (cycle)."""
    t = t % 1.0
    S, w = c.S, c.hw * 0.55
    low = _pch(t, [(0.0, 0.0), (0.12, 0.10), (0.36, 1.0), (0.42, 1.0), (0.62, 0.03), (0.70, 0.0), (1.0, 0.0)])
    side = _pch(t, [(0.0, 0.0), (0.12, 0.80), (0.36, 0.55), (0.60, 1.0), (0.84, 0.95), (1.0, 0.0)])
    st, back = c.foot(w, 0.0, 6), c.foot(w, -0.70 * S, 6, 68.0)
    kick = _ez(0.46, 0.66, t) - _ez(0.76, 0.96, t)
    v_ = 0.5 - 0.5 * math.cos(2 * math.pi * t)
    arms = {"R": arm_fk(tuple(_turn((0.14, 0.45, -0.85), (0.14, 0.62, -0.60), v_)), elbow=82, thumb="neutral", curl=0.45, sides="R")["R"], "L": arm_fk(tuple(_turn((0.14, 0.45, -0.85), (0.14, 0.62, -0.60), v_)), elbow=82, thumb="neutral", curl=0.45, sides="L")["L"]}
    fr = c.stand({"L": c.foot(-w, 0.0, 6), "R": st}, pz=c.pz * (0.982 - 0.285 * low), px=-w * 0.9 * side, py=-0.205 * S * low, pel=(4 + 5 * low + 13 * kick, 0, 0), neck=(-8 * kick, 0, 0), arms=arms, balance=None, reach=False, planted=("L",))
    b0 = fr.build

    def fk(v):
        th, kn = _pch(v, [(0.0, (-30.0, 60.0)), (0.36, (-27.0, 6.0)), (0.58, (-27.0, 6.0)), (0.82, (-6.0, 18.0)), (1.0, (3.0, 6.0))])
        a = math.radians(float(th))
        return dict(thigh=np.array([0.03, math.sin(a), -math.cos(a)]), knee=float(kn), kbend=np.array([0.0, -math.cos(a), -math.sin(a)]), fdir=np.array([0.0, 0.75, -0.75]))

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        spec["leg"]["R"] = _step(c, D, Hp, st, back, "R", min(1.0, max(0.0, (t - 0.03) / 0.27)), 0.07) if t < 0.44 else fam.swing(c, D, Hp, back, st, "R", fk, (t - 0.44) / 0.54, 0.35, 0.30)
        return spec, eq, ex
    fr.build = build
    return fr


# ================================================================== walks shown on the spot
@x("duck-walk")
def duck_walk(c, t, L, row):
    """Deep squat on the balls of the feet, chest up, arms in front: short steps without rising, shown on the spot (cycle)."""
    t = t % 1.0
    S, w = c.S, c.hw * 0.72
    legs, pl = {}, []
    for sd, o in (("R", 0.0), ("L", 0.5)):
        y, z, q = fam.walk_foot(t + o, 0.64, 0.155 * S, 0.075 * S)
        legs[sd] = c.foot(SIDES[sd] * w, y, 10, 30.0 + 14.0 * math.sin(math.pi * q) ** 2, z)
        if z == 0.0:
            pl.append(sd)
    a = 2 * math.pi * (t + 0.07)
    return c.stand(legs, pz=c.pz * 0.505 + 0.008 * S * math.cos(2 * a), px=-0.028 * S * math.sin(a), py=-0.035 * S, pel=(20, 2.0 * math.sin(a), 5 * math.cos(a)), spine=(-4, 0, -7 * math.cos(a)), neck=(-8, 0, 2 * math.cos(a)),
                   arms=arm_fk((0.12, 0.95, -0.18), elbow=14, thumb="up"), balance=None, reach=False, planted=pl)


# ================================================================== 90/90
@x("shin-box-hip-flexor")
def shin_box_hip(c, t, L, row):
    """From a 90/90 seat the hips rise off the floor over both shins and drive forward, glutes tight, chest tall; the shins stay where
    they are; then sit back down."""
    k = L(0.0, 1.0)
    S, dm = c.S, c.r.dims["R"]
    T1, T2, kz = dm["T1"], dm["T2"], 0.062
    hx = float(c.r.joint("upperleg01.R")[0])
    pc = c.r.pc_rest
    hipo = {sd: np.array([SIDES[sd] * hx, 0.0, float(c.r.joint("upperleg01.R")[2] - pc[2])]) for sd in "LR"}

    def hips(p, pitch):
        from .rig import body_rot
        R = body_rot(pitch, 0, 0)
        return {sd: p + R @ hipo[sd] for sd in "LR"}
    p0, pit0 = np.array([0.0, 0.0, 0.135 * S]), 2.0
    h0 = hips(p0, pit0)

    def knee(sd, d):                                                     # the knee on the floor, in the direction d from the sitting hip
        dz = kz - h0[sd][2]
        r = math.sqrt(T1 ** 2 - dz ** 2)
        d = unit(np.array([d[0], d[1], 0.0]))
        return h0[sd] + np.array([d[0] * r, d[1] * r, dz])
    KR, KL = knee("R", (0.34, 1.0)), knee("L", (-1.0, 0.30))
    AR, AL = KR + T2 * unit(np.array([-1.0, -0.10, 0.0])), KL + T2 * unit(np.array([0.10, -1.0, 0.0]))
    pit = pit0 - 5 * k
    o1 = hips(np.zeros(3), pit0 - 5)
    far = float(np.linalg.norm(((KR - o1["R"]) - (KL - o1["L"]))[:2]))       # as high as both thighs allow
    z = p0[2] + min(0.60 * T1, kz + math.sqrt(T1 ** 2 - (0.53 * far) ** 2) - o1["R"][2] - p0[2]) * k
    p = np.array([p0[0], p0[1], z])
    for _ in range(12):                                                  # both hips stay one thigh away from their knees
        h = hips(p, pit)
        e = np.array([np.linalg.norm(h["R"] - KR) - T1, np.linalg.norm(h["L"] - KL) - T1])
        J = np.array([unit(h["R"] - KR)[:2], unit(h["L"] - KL)[:2]])
        p[:2] -= np.linalg.solve(J, e)
    legs = {"R": dict(ankle=AR, pole=unit(KR - 0.5 * (AR + hips(p, pit)["R"])), fdir=np.array([-1.0, 0.25, -0.05]), fup=np.array([0.0, 1.0, 0.25])),
            "L": dict(ankle=AL, pole=unit(KL - 0.5 * (AL + hips(p, pit)["L"])), fdir=np.array([-0.35, -1.0, -0.05]), fup=np.array([-1.0, 0.25, 0.25]))}

    def hand(sd):
        s = SIDES[sd]

        def f(D, Hp, c_):
            sh = fam.shoulder(D, Hp, c, sd)
            tip = np.array([s * 0.27 * S, -0.06 * S, 0.003]) if sd == "R" else np.array([-0.235 * S, -0.165 * S, 0.003])      # the fingertips on the floor beside the hips (left: behind the thigh that points to the side)
            f0 = unit(np.array([s * 0.10, -0.10, -1.0]))
            flo = tip - f0 * (fam.hand_length(c, sd) * 0.985 - 0.004)
            Rp, i = D[c.r.bi("root")], c.r.bi("root")                    # and from there up to the hips
            top = Hp[i] + Rp @ (np.array([s * 0.199, 0.055, 0.075]) * S)
            v = _ez(0.05, 0.80, k)
            fg = unit(f0 * (1 - v) + Rp @ np.array([-s * 0.2, 0.8, -0.55]) * v)
            tb = np.array([-s * 0.35, 1.0, 0.0]) * (1 - v) + Rp @ np.array([0.0, 0.3, 1.0]) * v
            arc = X * s * 0.07 * S if sd == "R" else np.array([-0.06, -0.08, 0.05]) * S
            return dict(palm=flo * (1 - v) + top * v + arc * math.sin(math.pi * v), thumb=unit(tb - fg * float(tb @ fg)), pole=unit(np.array([s * 0.5, -1.0, 0.1]) * (1 - v) + Rp @ np.array([s, -0.55, 0.0]) * v), fing=fg, curl=0.10 + 0.20 * v)
        return f
    return c.stand(legs, pz=float(p[2]), px=float(p[0]), py=float(p[1]), pel=(pit, 0, 0), spine=(6 - 8 * k, 0, 0), neck=(-3, 0, 0), arms={"L": hand("L"), "R": hand("R")}, balance=None, reach=False, planted=(), equip=[MAT(0.0)])


# ================================================================== tuck jump
@x("tuck-jump")
def tuck_jump(c, t, L, row):
    """From a quick half squat with the arms back: a jump as high as possible, the knees come up to the chest and the hands to the
    shins, the legs reach down again and land softly in the next half squat (cycle)."""
    t = t % 1.0
    S, w, T0, T1 = c.S, c.hw * 0.72, 0.30, 0.70
    rise = c.ankle_rise(46.0) * 0.9
    pz = _pch(t, [(0.0, 0.72 * c.pz), (T0, 0.975 * c.pz + rise), (0.5, 0.985 * c.pz + rise + 0.33 * S), (T1, 0.955 * c.pz + 0.5 * rise), (1.0, 0.72 * c.pz)])
    lean = _pch(t, [(0.0, 34.0), (T0, 5.0), (0.5, 14.0), (T1, 8.0), (1.0, 34.0)])
    heel = _pch(t, [(0.0, 0.0), (0.16, 6.0), (T0, 48.0), (T1, 26.0), (0.80, 2.0), (1.0, 0.0)])
    air = T0 < t < T1
    foot = lambda sd, h: c.foot(SIDES[sd] * w, 0.0, 8, h)
    k = _pch(t, [(0.0, 0.0), (T0, 0.66), (0.5, 1.0), (T1, 0.60), (1.0, 0.0)])

    def arm(sd):
        ua = _turn((0.16, -0.62, -0.72), (0.16, 0.90, -0.16), min(1.0, 1.15 * k))
        return arm_fk(tuple(ua), elbow=18 + 34 * k, thumb="up", curl=0.35, sides=sd)[sd]
    fr = c.stand({sd: foot(sd, heel) for sd in "LR"}, pz=pz, py=-0.03 * S * (1 - k), pel=(lean, 0, 0), spine=(6 * k, 0, 0), neck=(-12 * (1 - k), 0, 0), arms={sd: arm(sd) for sd in "LR"}, balance=None, reach=False,
                 planted=() if air else ("L", "R"))
    if not air:
        return fr
    b0 = fr.build

    def fk(sd):
        def f(v):
            th, kn = _pch(v, [(0.0, (4.0, 5.0)), (0.5, (106.0, 116.0)), (1.0, (12.0, 20.0))])
            return _angles(None, SIDES[sd], float(th), float(kn), wide=0.10)
        return f

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        for sd in "LR":
            spec["leg"][sd] = fam.swing(c, D, Hp, foot(sd, 48.0), foot(sd, 26.0), sd, fk(sd), (t - T0) / (T1 - T0), 0.34, 0.34)
        return spec, eq, ex
    fr.build = build
    return fr


@x("star-jump")
def star_jump(c, t, L, row):
    """From a half squat with the hands down in front: a high jump that opens arms and legs to a star in the air, both close again and
    the feet land under the hips in the next half squat (cycle)."""
    t = t % 1.0
    S, w, T0, T1 = c.S, c.hw * 0.72, 0.30, 0.70
    rise = c.ankle_rise(46.0) * 0.9
    pz = _pch(t, [(0.0, 0.70 * c.pz), (T0, 0.975 * c.pz + rise), (0.5, 0.985 * c.pz + rise + 0.27 * S), (T1, 0.955 * c.pz + 0.5 * rise), (1.0, 0.70 * c.pz)])
    lean = _pch(t, [(0.0, 34.0), (T0, 4.0), (0.5, -2.0), (T1, 6.0), (1.0, 34.0)])
    heel = _pch(t, [(0.0, 0.0), (0.16, 6.0), (T0, 48.0), (T1, 26.0), (0.80, 2.0), (1.0, 0.0)])
    air = T0 < t < T1
    foot = lambda sd, h: c.foot(SIDES[sd] * w, 0.0, 10, h)
    k = _pch(t, [(0.0, 0.0), (0.18, 0.12), (T0, 0.48), (0.5, 1.0), (T1, 0.48), (0.86, 0.10), (1.0, 0.0)])

    def arm(sd):
        lo, side, hi = (0.05, 0.55, -0.85), (0.95, 0.18, -0.25), (0.78, 0.02, 0.66)
        ua = _turn(lo, side, k / 0.5) if k < 0.5 else _turn(side, hi, (k - 0.5) / 0.5)
        return arm_fk(tuple(ua), elbow=22 - 14 * k, thumb="up", curl=0.12, sides=sd)[sd]
    fr = c.stand({sd: foot(sd, heel) for sd in "LR"}, pz=pz, py=-0.035 * S * (1 - k), pel=(lean, 0, 0), neck=(-14 * (1 - k), 0, 0), arms={sd: arm(sd) for sd in "LR"}, balance=None, reach=False,
                 planted=() if air else ("L", "R"))
    if not air:
        return fr
    b0 = fr.build

    def fk(sd):
        def f(v):
            a, kn = _pch(v, [(0.0, (5.0, 5.0)), (0.5, (36.0, 6.0)), (1.0, (6.0, 16.0))])
            a = math.radians(float(a))
            return dict(thigh=np.array([SIDES[sd] * math.sin(a), 0.03, -math.cos(a)]), knee=float(kn), kbend=np.array([0.0, -1.0, 0.0]), fdir=unit(np.array([SIDES[sd] * 0.35, 0.70, -0.75])))
        return f

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        for sd in "LR":
            spec["leg"][sd] = fam.swing(c, D, Hp, foot(sd, 48.0), foot(sd, 26.0), sd, fk(sd), (t - T0) / (T1 - T0), 0.34, 0.34)
        return spec, eq, ex
    fr.build = build
    return fr


@x("pogo-hops")
def pogo(c, t, L, row):
    """Quick hops on the balls of the feet with nearly straight knees: the ankles do the work and the heels never touch the floor
    (three hops per clip, cycle)."""
    h = (t % 1.0) * 3.0 % 1.0
    S, w, T0, T1 = c.S, c.hw * 0.62, 0.24, 0.80
    f = min(1.0, max(0.0, (h - T0) / (T1 - T0)))
    fly = 0.105 * S * 4 * f * (1 - f)
    heel = _pch(h, [(0.0, 17.0), (T0, 48.0), (0.52, 40.0), (T1, 32.0), (1.0, 17.0)])
    kn = _pch(h, [(0.0, 0.987), (T0, 1.006), (0.52, 1.009), (T1, 1.005), (1.0, 0.987)])                  # (over the raised heels)
    a = 0.5 - 0.5 * math.cos(2 * math.pi * h)
    arms = arm_fk((0.20, 0.10 + 0.12 * a, -0.95), elbow=74 + 10 * a, thumb="up", curl=0.5)
    return c.stand({sd: c.foot(SIDES[sd] * w, 0.0, 6, heel, fly) for sd in "LR"}, pz=c.pz * kn + c.ankle_rise(heel) + fly, py=0.055 * S, pel=(4, 0, 0), arms=arms, balance=None, reach=False, planted=() if T0 < h < T1 else ("L", "R"))
