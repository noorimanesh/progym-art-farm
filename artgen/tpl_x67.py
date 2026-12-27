"""6.0, fifth look: the picture has to say what the text says.  Every move was laid beside its own steps; what showed another movement (a
roll-out that sat back, a carry that hung at the side, walks that stepped forward and back again) is drawn anew.  Same register as tpl_x54."""
from .templates import E, H, seg, X, Y, Z, np, math, SIDES, REG
from .rig import unit, rot
from . import fam
from .fam import arm_fk, arm_ik, legs_fk, BENCH_H
from .poses import SOLE, PAD_SINK, SKIN_FLOOR, body_rot
from .equipment import PLATE_R, rz
from .tpl_x61 import _ez, _cyc
from .tpl_x63 import x
from .tpl_x65 import _pch, _turn
from .tpl_x54 import side_plank_x, _with_eq, DOME, X54
from .tpl_x54b import _seq_defaults, _seq_arms, _mirror_u, _plank_key
from .tpl_v3 import keyed_stand, key_of, _interp, swing_of, swing_dir
from .tpl_floor import MAT, palms_floor, bridge_palms, supine_legs


def _hip_of(c, pitch, P):
    """Middle of the hip joints for a pelvis at P with this pitch."""
    h = 0.5 * (c.r.joint("upperleg01.L") + c.r.joint("upperleg01.R"))
    return P + body_rot(pitch, 0, 0) @ (h - c.r.pc_rest)


def _real_shoulder(c, spec, sd):
    """Where the shoulder joint really is once the shoulder girdle has followed the arm."""
    D, Hp, _ = c.r.solve(spec)
    return np.asarray(Hp[c.r.bi(f"upperarm01.{sd}")], float)


def _elbow_flesh(c):
    """Height of the elbow joint over the floor when the bent arm rests on its point (upper arm upright, forearm level); measured once."""
    if not hasattr(c, "_elbow_h"):
        spec = dict(pelvis=c.P(0.0, 0.0, 2.0), pel=(90, 0, 0), leg={}, arm={"R": _forearm(-Z, Y, thumb=Z, curl=0.3)})
        D, Hp, _ = c.r.solve(spec)
        v = c.r.skin(D, Hp)[c._arm_mask("R")]
        e = np.asarray(Hp[c.r.bi("lowerarm01.R")], float)
        near = np.linalg.norm(v[:, :2] - e[:2], axis=1) < 0.09
        c._elbow_h = float(e[2] - v[near, 2].min()) - 0.004
    return c._elbow_h


def _forearm(ua, fd, **kw):
    """An arm whose upper part points along ua and whose forearm points along fd."""
    ua, fd = unit(np.asarray(ua, float)), unit(np.asarray(fd, float))
    return dict(ua=ua, elbow=math.degrees(math.acos(float(np.clip(ua @ fd, -1, 1)))), bend=unit(fd - ua * float(fd @ ua)), **kw)


# ================================================================== roll-outs on the knees
@x("ab-wheel-rollout", "barbell-ab-rollout")
def rollout(c, t, L, row):
    """On the knees with straight arms on the wheel: the hips open and the body gets long and low while the wheel rolls away, the arms end up
    beside the ears.  The knees stay where they are."""
    bar = "barbell" in row["key"]
    k = L(0.0, 1.0)
    wz = PLATE_R if bar else 0.09
    lh = c.Lh * 0.985
    al = math.radians(9.0 + (60.0 - 9.0) * k)                            # the thigh leans forward from the knee
    be = math.radians((12.0 if bar else 16.0) + ((66.0 if bar else 63.0) - 16.0) * k)      # the arm from straight down
    zs = wz + lh * math.cos(be)
    T1 = c.r.dims["R"]["T1"]
    knee = np.array([0.0, -0.30 * c.S, 0.058 * c.S])
    th = np.array([0.0, -math.sin(al), -math.cos(al)])
    sp = (16.0 * (1 - k) + 2.0 * k, 0, 0)
    nk = (-2.0 - 10.0 * k, 0, 0)

    def frame(pitch):
        P = knee - T1 * th
        P = P - (_hip_of(c, pitch, P) - P)
        D, Hp = c.torso(dict(pelvis=P, pel=(pitch, 0, 0), spine=sp, neck=nk, leg={}))
        return P, fam.sh_mid(D, Hp, c)
    a, b = 40.0, 112.0                                                   # the lean that brings the shoulders to their height
    for _ in range(22):
        m = 0.5 * (a + b)
        if frame(m)[1][2] > zs:
            a = m
        else:
            b = m
    pitch = 0.5 * (a + b)
    for _ in range(3):                                                   # the arms are as long as they are with the shoulders that go with them
        P, _s = frame(pitch)
        lh = fam.long(c, c.torso(dict(pelvis=P, pel=(pitch, 0, 0), spine=sp, neck=nk, leg={}))[0], np.array([0.0, math.sin(be), -math.cos(be)]))
        zs = wz + lh * math.cos(be)
        a, b = 40.0, 112.0
        for _ in range(20):
            m = 0.5 * (a + b)
            if frame(m)[1][2] > zs:
                a = m
            else:
                b = m
        pitch = 0.5 * (a + b)
    P, _s = frame(pitch)
    gw = 0.20 if bar else 0.125

    def grip(D, Hp, c_, sd):
        m = fam.sh_mid(D, Hp, c)
        dz = min(m[2] - wz, lh * 0.999)
        return np.array([SIDES[sd] * gw, m[1] + math.sqrt(max(lh ** 2 - dz ** 2, 1e-6)), m[2] - dz])
    arms = arm_ik(grip, (-1, 0, 0), (0.35, -0.5, 0.6), curl=0.9, fing=(0, 1, -0.2))
    legs = {sd: dict(thigh=th + np.array([SIDES[sd] * 0.07, 0, 0]), knee=90 - math.degrees(al) + 1.0, kbend=np.array([0, -1, 0.0]), fdir=np.array([0, -1, -0.12]), fup=np.array([0, 0.15, 1])) for sd in "LR"}
    eq = [H("barbell", "C", "bar", eid="w")] if bar else [H("ab_wheel", "C", "bar", eid="w")]
    return c.stand(legs, pz=P[2], py=P[1], pel=(pitch, 0, 0), spine=sp, neck=nk, arms=arms, balance=None, reach=False, equip=[MAT(0.1)] + eq,
                   settle=[("floor_part", c.r.verts[:, 2] < 0.6, SKIN_FLOOR)], planted=())


# ================================================================== walks with a load, on the spot
def _gait(c, sd, p, duty, step, lift=0.055, toe=6, w=None, strike=12.0, push=36.0, lead=0.0, back=False):
    """A foot of a walk that stays on the spot: heel down first, the floor carries it back under the body, off over the toes, forward again.
    back: the same walk backwards (toes first, off over the heel).  Returns (leg, stands)."""
    p = (1.0 - p) % 1.0 if back else p % 1.0
    if back:
        p = (p + duty) % 1.0
    y, z, q = fam.walk_foot(p, duty, step / 2, lift * c.S)
    if p < duty:
        u = p / duty
        heel = -strike * (1 - _ez(0.0, 0.17, u)) + push * _ez(0.60, 1.0, u) ** 1.2
    else:
        heel = _pch(q, [(0.0, push), (0.30, 0.62 * push), (0.72, -0.35 * strike), (1.0, -strike)])
    up = 0.19 * c.S * math.sin(math.radians(max(0.0, -heel)))
    g = c.foot(SIDES[sd] * (c.hw * 0.50 if w is None else w), y + lead, toe, heel, z + up)
    g["surf"] = z
    return g, p < duty


def _walk(c, t, strides=2, duty=0.62, step=0.50, z=0.976, bob=0.010, sway=0.018, pel=(3, 0, 0), spine=(0, 0, 0), neck=(0, 0, 0), arms=None, hold="none", equip=(), yaw=4.0, roll=1.5, back=False, lead=0.0, py=0.0, **kw):
    """Walking on the spot (cycle): both legs, the pelvis over the standing foot, a little turn of the hips against the shoulders."""
    t = (t % 1.0) * strides % 1.0
    legs, pl = {}, []
    for sd, o in (("R", 0.0), ("L", 0.5)):
        legs[sd], down = _gait(c, sd, t + o, duty, step * c.S, back=back, lead=lead * c.S, **kw)
        if down:
            pl.append(sd)
    mid = duty / 2                                                       # the middle of the stance of the right foot
    a = 2 * math.pi * (t - mid)
    b = -1.0 if back else 1.0
    tall = 0.0
    if z > 0.94:                                                         # on a leg that is straight but not locked in the middle of its stance
        tall = c._upright({"R": c.foot(c.hw * 0.4, 0.0, 6)}, 0.985, (pel[0], 0, 0), 0.0, ("R",)) - 0.985 * c.pz
    return c.stand(legs, pz=c.pz * z + tall + bob * c.S * math.cos(2 * a), px=sway * c.S * math.cos(a), py=py * c.S, pel=(pel[0], pel[1] - roll * math.cos(a), pel[2] + b * yaw * math.sin(a)),
                   spine=(spine[0], spine[1] + roll * math.cos(a), spine[2] - 1.7 * b * yaw * math.sin(a)), neck=(neck[0], neck[1], neck[2] + 0.7 * b * yaw * math.sin(a)), arms=arms, hold=hold, equip=list(equip), balance=None, reach=False, planted=pl)


@x("farmers-walk")
def farmers_walk(c, t, L, row):
    """Tall, a heavy dumbbell in each hand, short steps (cycle, on the spot)."""
    return _walk(c, t, step=0.42, hold="db_side", yaw=2.5)


@x("suitcase-carry")
def suitcase(c, t, L, row):
    """One heavy dumbbell at the right side, level shoulders, short steps; the free arm swings a little (cycle, on the spot)."""
    s = math.cos(2 * math.pi * (2 * t - 0.31))
    arms = dict(arm_fk((0.17, 0.0, -1), elbow=6, thumb="fwd", curl=0.9, sides="R"), **arm_fk((0.16, 0.16 * s, -1), elbow=16, thumb="fwd", curl=0.45, sides="L"))
    return _walk(c, t, step=0.42, arms=arms, equip=[H("dumbbell", "R")], yaw=2.5)


@x("overhead-carry")
def overhead_carry(c, t, L, row):
    """One dumbbell locked out over the shoulder, ribs down, short steps; the free arm hangs (cycle, on the spot)."""
    s = math.cos(2 * math.pi * (2 * t - 0.31))
    arms = dict(arm_ik(lambda D, Hp, c_, sd: fam.shoulder(D, Hp, c, sd) + np.array([0.035, 0.0, 1.0]) * c.Lh * 0.975, (-0.75, -0.65, 0), (0.8, -0.3, 0), curl=0.85, fing=(0, 0, 1), sides="R"),
                **arm_fk((0.16, 0.13 * s, -1), elbow=14, thumb="fwd", curl=0.45, sides="L"))
    return _walk(c, t, step=0.38, arms=arms, equip=[H("dumbbell", "R")], pel=(1, 0, 0), yaw=2.0, roll=1.0)


# ================================================================== quick side steps
@x("lateral-shuffle")
def shuffle(c, t, L, row):
    """In a half squat with the hands ready: two quick side steps to one side, the feet never touch, and two back (cycle, front view)."""
    t = t % 1.0
    h, m = (t * 2.0) % 1.0, 1.0 if t < 0.5 else -1.0                     # m = 1: to his right
    S = c.S
    w0, s = 0.42 * S, 0.30 * S                                           # the narrow stance, one side step
    P, Q = ("R", "L") if m > 0 else ("L", "R")                           # P leads, Q follows
    x0 = -s                                                              # the middle of the stance at the start; the way is 2 s
    lead = [(0.0, 0.0), (0.04, 0.0), (0.24, 1.0), (0.46, 1.0), (0.66, 2.0), (1.0, 2.0)]
    trail = [(0.0, 0.0), (0.18, 0.0), (0.40, 1.0), (0.60, 1.0), (0.82, 2.0), (1.0, 2.0)]

    def lift(keys):
        for (a, u), (b, v) in zip(keys[:-1], keys[1:]):
            if a <= h <= b and v > u:
                q = (h - a) / (b - a)
                return 0.050 * S * math.sin(math.pi * q) ** 1.5, math.sin(math.pi * q)
        return 0.0, 0.0
    legs, pl = {}, []
    for sd, keys, side in ((P, lead, 0.5), (Q, trail, -0.5)):
        z, q = lift(keys)
        legs[sd] = c.foot(m * (x0 + side * w0 + s * _pch(h, keys)), 0.0, 8, 10 + 16 * q, z)
        if z == 0.0:
            pl.append(sd)
    px = x0 + s * _pch(h, [(0.0, 0.0), (0.10, 0.16), (0.30, 0.72), (0.50, 1.10), (0.72, 1.72), (0.90, 1.99), (1.0, 2.0)])
    pz = c.pz * _pch(h, [(0.0, 0.775), (0.22, 0.800), (0.42, 0.782), (0.64, 0.802), (0.84, 0.780), (1.0, 0.775)])
    k = _pch(h, [(0.0, 0.0), (0.16, 1.0), (0.70, 0.8), (1.0, 0.0)])
    arms = arm_fk((0.32, 0.42, -0.72), elbow=78, bend=(-0.15, 1, 0.25), thumb="up", curl=0.35)
    return c.stand(legs, pz=pz, px=m * px, py=-0.10 * S, pel=(30, m * 3.0 * k, 0), spine=(4, -m * 1.5 * k, 0), neck=(-26, 0, 0), arms=arms, balance=None, reach=False, planted=pl)


# ================================================================== on a step
@x("deficit-calf-stretch")
def deficit_calf(c, t, L, row):
    """Balls of the feet on the edge of a step, one hand on a rail, both knees straight: the weight goes to the right foot and its heel sinks
    below the edge; the other foot only keeps the balance."""
    k = L(0.0, 1.0)
    sh = 0.18
    y = c.ball_y + 0.05
    legs = {"L": dict(ball=np.array([-c.hw * 0.45, y, sh + SOLE]), yaw=6, heel=6 * k, surf=sh), "R": dict(ball=np.array([c.hw * 0.45, y, sh + SOLE]), yaw=6, heel=4 - 34 * k, surf=sh)}
    arms = dict(arm_ik(lambda D, Hp, c_, sd: np.array([0.45, 0.16, 1.0 + sh * 0.5]), (0, 0, 1), (1, -0.3, -0.5), curl=0.9, sides="R"), **arm_fk((0.12, 0.05, -1), elbow=12, sides="L"))
    return c.stand(legs, pz=c.pz * 1.02 + sh, px=0.045 * k, py=0.05 + 0.012 * k, pel=(2, 0, 0), arms=arms, balance=None, reach=True, planted=("R",),
                   equip=[E("plyo_box", (0, y - 0.035 + 0.15, 0), eid="step", size=(0.60, 0.30, sh)), E("rail", (0.47, 0.30, 0), eid="rail", h=1.0 + sh * 0.5)])


# ================================================================== on and beside a bench
@x("copenhagen-plank")
def copenhagen(c, t, L, row):
    """Side plank on the right forearm with the inside of the top foot on a bench: the hips come up from below until the body is straight,
    the lower leg stays under the bench."""
    bh, r = 0.44, c.r
    leg_l = (r.dims["L"]["T1"] + r.dims["L"]["T2"]) * 0.997
    fh = bh - 0.20
    for _ in range(4):
        f0 = side_plank_x(c, 0.0, lambda a, b: a, feet_h=fh)
        an = f0.sp_S + f0.sp_R @ (r.joint("foot.L") - r.joint("upperarm01.R"))
        fh += bh + (0.066 if c.g == "f" else 0.076) - an[2]
    an = an + np.array([0.0, 0.03, 0.0])
    fr = side_plank_x(c, t, L, feet_h=fh, drop=L(12.0, 0.0), elev=0.0, equip=[E("bench", (an[0] + 0.02, 0.02, 0), eid="bench", height=bh, length=0.9)])
    el = np.array([0.0, 0.0, _elbow_flesh(c)])
    L1 = r.dims["R"]["L1"]
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        P = np.asarray(spec["pelvis"], float)
        fd = unit(np.array([0.0, 1.0, 0.12]))
        hand = dict(thumb=Z, curl=0.55, fing=np.array([0.05, 1, 0.10]), thumb_curl=0.2)
        spec["arm"]["R"] = _forearm(-Z, fd, **hand)
        for _ in range(4):                                               # the foot stays on the bench and the elbow on the floor: the body rocks over the elbow
            D, Hp = c.torso(spec)
            w = an - c.J(D, Hp, "upperleg01.L")
            P = P + np.array([w[0] + math.sqrt(max(leg_l ** 2 - w[1] ** 2 - w[2] ** 2, 1e-6)), 0.0, 0.0])
            spec["pelvis"] = P
            g = el - _real_shoulder(c, spec, "R")
            dz = g[2] + math.sqrt(max(L1 ** 2 - g[0] ** 2 - g[1] ** 2, 1e-6))
            P = P + np.array([0.0, 0.0, dz])
            spec["pelvis"] = P
            spec["arm"]["R"] = _forearm(g - Z * dz, fd, **hand)
        D, Hp = c.torso(spec)
        R0 = D[r.bi("root")]
        spec["leg"]["L"] = dict(ankle=an, pole=R0 @ Y, fdir=unit(R0 @ (Y * 0.75 - Z * 0.65)), fup=unit(R0 @ (Z * 0.75 + Y * 0.65)))
        h = c.J(D, Hp, "upperleg01.R")
        low = np.array([0.0, 0.05, 0.085])
        q = (leg_l * 0.985) ** 2 - (h[2] - low[2]) ** 2 - (h[1] - low[1]) ** 2
        low[0] = h[0] - math.sqrt(max(q, 1e-6))
        spec["leg"]["R"] = dict(ankle=low, pole=R0 @ Y, fdir=unit(R0 @ (Y * 0.75 - Z * 0.65)), fup=unit(R0 @ (Z * 0.75 + Y * 0.65)))
        return spec, eq, ex
    fr.build = build
    fr.settle = []
    return fr


@x("bird-dog-row")
def bird_dog_row(c, t, L, row):
    """On a bench on the left hand and the right knee, the left leg straight back at the height of the body: the right hand rows a dumbbell from
    the straight arm to the side of the ribs; the hips stay level."""
    B = BENCH_H
    pz = c.r.dims["R"]["T1"] + 0.06
    sh_r = c.r.joint("upperarm01.R")
    d = np.linalg.norm((sh_r - c.r.pc_rest)[[1, 2]])
    pitch = 90 - math.degrees(math.asin(max(-0.9, min(0.9, (c.straight(k=0.96) - pz) / d))))
    hy = (body_rot(pitch, 0, 0) @ (sh_r - c.r.pc_rest))[1] + 0.03
    arms, eq = fam.row_db(c, L(0, 1), sides="R")
    arms.update(arm_ik(lambda D, Hp, c_, sd: np.array([-0.085, hy, B + 0.005]), (-1, 0.1, 0), (-0.3, -1, 0.2), key="palm", curl=0.08, fing=(0, 1, 0), sides="L"))
    legs = {"R": dict(thigh=np.array([-0.05, 0.0, -1]), knee=92, kbend=np.array([0, -1, 0]), fdir=np.array([0, -1, -0.2]), fup=np.array([0, 0.2, 1])),
            "L": dict(thigh=np.array([-0.05, -1.0, 0.03]), knee=4, kbend=np.array([0, 0, 1]), fdir=np.array([0, -0.45, -1.0]))}
    return c.stand(legs, pz=pz + B, py=0.0, px=0.0, pel=(pitch, 0, 0), spine=(0, 0, 2.0 * L(0, 1)), neck=(-14, 0, 0), arms=arms, balance=None, reach=False, planted=(),
                   equip=eq + [E("bench", (0.0, 0.17, 0), eid="bench")], settle=[("plane", np.array([0.0, 0.17, B]), Z, X, 0.14, Y, 0.6, -0.003)])


# ================================================================== on the floor
@x("dumbbell-v-sit-cross-jab")
def vsit_jab(c, t, L, row):
    """Leaned back in a V with the knees bent and the feet up, light dumbbells upright in front of the shoulders: one arm punches across the
    body until it is nearly straight, the chest turns with it, then the other (alternating)."""
    k = L(0.0, 1.0)

    def fist(sd):
        s, q = SIDES[sd], k if sd == "R" else 0.0

        def f(D, Hp, c_):
            sh = fam.shoulder(D, Hp, c, sd)
            Rt = D[c.r.bi("spine01")]
            guard = sh + Rt @ (np.array([-s * 0.015, 0.215, -0.045]) * c.S)
            fv = Rt @ np.array([-s * 0.42, 1.0, 0.02])
            far = sh + unit(fv) * fam.long(c, D, fv, 0.98)
            g = guard * (1 - q) + far * q + Rt @ np.array([s * 0.05, 0.0, 0.0]) * math.sin(math.pi * q)
            fdir = unit((g - sh) * q + Rt @ np.array([-s * 0.1, 0.55, 0.85]) * (1 - q))
            th = _turn(Rt @ np.array([-s * 0.45, -0.75, 0.35]), Rt @ np.array([-s * 1.0, -0.25, 0.25]), q)
            return dict(grip=g, fing=fdir, thumb=np.asarray(th), pole=Rt @ unit(np.array([s * (0.45 + 0.35 * q), -0.35 * (1 - q), -1.0 + 0.45 * q])), curl=0.95)
        return f
    legs = legs_fk((0.06, 0.62, 0.52), knee=74, kbend=(0, 1, -1))
    return fam.floor_body(c, pitch=-34, legs=legs, arms={sd: fist(sd) for sd in "LR"}, spine=(10, 0, -26 * k), neck=(6, 0, 18 * k), py=0.0, pz=0.12, equip=[MAT(0.1), H("dumbbell", "L"), H("dumbbell", "R")])


@x("scissor-crossover-kick")
def scissor_cross(c, t, L, row):
    """On the back, straight legs just off the floor: they open to the sides and cross over each other, the leg on top changes every time (cycle)."""
    a = 2 * math.pi * t
    op = 0.5 + 0.5 * math.cos(2 * a)
    an = math.radians(-11.0 + 36.0 * op)
    legs = {}
    for sd in "LR":
        s = SIDES[sd]
        el = math.radians(14.0 + s * 5.5 * math.sin(a))
        legs[sd] = legs_fk((math.sin(an), math.cos(an) * math.cos(el), math.sin(el)), knee=4, kbend=(0, 0, -1), sides=sd, fdir=(0.0, 0.75, 0.55))[sd]
    return supine_legs(c, legs, arms=palms_floor(c, -0.12, w=0.24), spine=(9, 0, 0), neck=(14, 0, 0))


@x("flutter-kicks")
def flutter(c, t, L, row):
    """On the back, straight legs about 15 cm off the floor, small quick kicks one against the other (cycle of three)."""
    u = math.sin(6 * math.pi * t)
    legs = {sd: legs_fk((0.06, 0.96, 0.20 + 0.11 * u * SIDES[sd]), knee=5 - 4 * u * SIDES[sd], kbend=(0, 0, -1), sides=sd, fdir=(0.0, 0.85, 0.5))[sd] for sd in "LR"}
    fr = supine_legs(c, legs, arms=palms_floor(c, -0.12, w=0.26), spine=(10, 0, 0), neck=(15, 0, 0))
    fr.legs_free = True                                                   # (they never touch the floor)
    return fr


@x("extended-plank")
def extended_plank(c, t, L, row):
    """A forearm plank with the elbows a hand's length in front of the shoulders, the body one straight line."""
    L1 = c.r.dims["R"]["L1"]
    off = 0.56 * L1
    drop = L1 - math.sqrt(L1 ** 2 - off ** 2)
    eh = _elbow_flesh(c)
    fr = fam.plank(c, elbows=True, hands_h=eh - 0.075 - drop, equip=[MAT(-0.3)])
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        kw = {sd: dict(thumb=Z, curl=0.55, fing=np.array([-SIDES[sd] * 0.20, 1, 0.10]), thumb_curl=0.2) for sd in "LR"}
        fd = {sd: np.array([-SIDES[sd] * 0.10, 1.0, 0.12]) for sd in "LR"}
        ua = {sd: np.array([0.0, 0.56, -0.83]) for sd in "LR"}
        for _ in range(4):
            for sd in "LR":
                spec["arm"][sd] = _forearm(ua[sd], fd[sd], **kw[sd])
            for sd in "LR":
                sh = _real_shoulder(c, spec, sd)
                h = max(sh[2] - eh, 0.05)
                ua[sd] = np.array([-0.03 * sh[0], math.sqrt(max(L1 ** 2 - h ** 2, 1e-4)), -h])
        return spec, eq, ex
    fr.build = build
    return fr


# ================================================================== on the back
@x("mini-band-hip-flexor")
def mb_hip_flexor(c, t, L, row):
    """On the back with a mini band round both feet, hips and knees at right angles: one knee pulls toward the chest while the other leg
    presses away against the band (alternating)."""
    k = L(0.0, 1.0)
    a = math.radians(88.0 + 32.0 * k)                                    # the thigh over the floor: pulled toward the chest
    b = math.radians(88.0 - 62.0 * k)
    legs = {"R": legs_fk((0.05, math.cos(a), math.sin(a)), knee=92 + 16 * k, kbend=(0, 1, -0.3), sides="R", fdir=(0, 0.25, 1.0))["R"],
            "L": legs_fk((0.05, math.cos(b), math.sin(b)), knee=92 - 84 * k, kbend=(0, 1, -0.3), sides="L", fdir=(0, 0.25, 1.0))["L"]}
    return supine_legs(c, legs, arms=palms_floor(c, -0.12))


@x("suspension-hamstring-runner")
def ham_runner(c, t, L, row):
    """On the back with the heels in the straps and the hips held up in one line: one heel pulls in toward the glutes, the other leg stays
    straight, then the other (alternating)."""
    k = L(0.0, 1.0)
    fh = 0.36
    anchor = np.array([0.0, 1.55 * c.S, 2.45])
    r = c.r
    leg_l = (r.dims["R"]["T1"] + r.dims["R"]["T2"]) * 0.994
    fr = fam.floor_body(c, pitch=-103.0, legs={}, arms=palms_floor(c, -0.10), py=0.0, pz=0.26, equip=[MAT(0.2)], cons=[("joint", "upperarm01.R", 1, -0.42 * c.S)],
                        settle=[("floor_part", c._region("noarms"), SKIN_FLOOR)])
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        feet = {}
        for sd in "LR":
            q = k if sd == "R" else 0.0
            h = c.J(D, Hp, f"upperleg01.{sd}")
            y = h[1] + math.sqrt(max(leg_l ** 2 - (fh - h[2]) ** 2, 1e-4))
            an = np.array([SIDES[sd] * 0.095 * c.S, y - 0.44 * c.S * q, fh + 0.05 * math.sin(math.pi * 0.5 * q)])
            spec["leg"][sd] = dict(ankle=an, pole=np.array([SIDES[sd] * 0.08, 0.15, 1.0]), fdir=np.array([0, 0.10 + 0.25 * q, 1.0]), fup=np.array([0, -1.0, 0.2]))
            feet[sd] = an + np.array([0.0, 0.0, -0.045])
        more = [dict(E("trx_anchor", anchor * np.array([1, 1, 0]), eid="trx", h=2.45), fit=False)] + [seg(f"strap{sd}", anchor, feet[sd], 0.012, "strap") for sd in "LR"]
        return spec, list(eq) + more, ex
    fr.build = build
    return fr


# ================================================================== arms
@x("dumbbell-cuban-shoulder-rotation")
def cuban_rotation(c, t, L, row):
    """Light dumbbells in front of the thighs: the elbows are pulled out to shoulder height, then the forearms turn up without the elbows
    moving; back the same way."""
    u = min(1.0, max(0.0, L(0.0, 1.0)))
    r = _ez(0.0, 0.52, u)
    e = _ez(0.46, 1.0, u)

    def arm(sd):
        def f(D, Hp, c_):
            Rb = D[c.r.bi("spine01")]
            s = SIDES[sd]
            ua = _turn(np.array([s * 0.13, 0.10, -1.0]), np.array([s * 1.0, 0.10, -0.02]), r)
            up = math.radians(-90.0 + 172.0 * e)                         # the forearm: hanging down, forward, up
            bend = np.array([0.0, math.cos(up), math.sin(up)])
            return dict(ua=Rb @ ua, elbow=10 + 80 * r, bend=Rb @ unit(bend * r + np.array([0.0, 0.35, -0.9]) * (1 - r)), thumb=Rb @ (-X * s), curl=0.85)
        return f
    return c.stand(c.feet(w=c.hw * 0.95, toe=8), hk=0.995, pel=(2, 0, 0), arms={"L": arm("L"), "R": arm("R")}, balance="com", equip=[H("dumbbell", "L"), H("dumbbell", "R")])


# ================================================================== a hand on a support
def _hold_rail(c, fr, sd="R", x_=0.45, y=0.13, h=1.0, pole=(1.0, -0.6, -0.5)):
    """The hand on the side of the standing leg holds a rail beside the body."""
    h = h * c.S
    A = arm_ik(lambda D, Hp, c_, s: np.array([SIDES[sd] * x_, y, h]), (0, 1, 0), pole, curl=0.9, fing=(0.65, 0, -0.75), sides=sd)[sd]          # the heel of the hand on the rail, the fingers over its far side
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        spec["arm"][sd] = dict(A(D, Hp, c), wrist_to=28.0)               # the fist turns round the rail with the forearm
        return spec, list(eq) + [E("rail", (SIDES[sd] * (x_ + 0.01), y + 0.04, 0), eid="rail", h=h)], ex
    fr.build = build
    return fr


def _one_leg(c, t, L, row, leg, **kw):
    from .tpl_lower import one_leg_stand
    return one_leg_stand(c, t, L, row, leg, **kw)


@x("leg-swings")
def leg_swings(c, t, L, row):
    """Standing tall on the right leg with the right hand on a rail: the left leg swings from behind to the front and back like a pendulum;
    the knee is soft where the foot passes the floor."""
    a = math.radians(L(-30, 60))
    low = math.exp(-((math.degrees(a) - 4) / 19.0) ** 2)
    kn = 10 + 27 * low
    sh = a - math.radians(kn)
    leg = dict(thigh=np.array([-0.06, math.sin(a), -math.cos(a)]), knee=kn, kbend=np.array([0, -math.cos(a), -math.sin(a)]), fdir=np.array([0.0, math.cos(sh - 0.10), math.sin(sh - 0.10) + 0.10]))
    return _hold_rail(c, _one_leg(c, t, L, row, leg, hold="hips", pel=(3 - 5 * L(0, 1), 3 + 3 * low, 0)), x_=0.43 if c.g == "f" else 0.45)


def _round_trip(t, keys):
    """A smooth closed way through (time, vector) keys (Catmull-Rom; the last key is followed by the first)."""
    n = len(keys)
    t = t % 1.0
    T = [k[0] for k in keys]
    V = [np.asarray(k[1], float) for k in keys]
    i = max(j for j in range(n) if T[j] <= t + 1e-12)
    tt = lambda j: T[j % n] + (j // n)
    v = lambda j: V[j % n]
    m = lambda j: (v(j + 1) - v(j - 1)) / (tt(j + 1) - tt(j - 1))
    h = tt(i + 1) - tt(i)
    q = (t - tt(i)) / h
    return (2 * q ** 3 - 3 * q ** 2 + 1) * v(i) + (q ** 3 - 2 * q ** 2 + q) * h * m(i) + (-2 * q ** 3 + 3 * q ** 2) * v(i + 1) + (q ** 3 - q ** 2) * h * m(i + 1)


@x("hip-cars")
def hip_cars(c, t, L, row):
    """One hand on a rail: the knee rises in front to hip height, opens out to the side, the shin turns back, the leg lowers behind and comes
    through again; the trunk stays still (cycle: one big circle of the hip)."""
    K = [(0.00, (-0.05, 0.10, -1.00)), (0.14, (-0.06, 0.62, -0.78)), (0.28, (-0.12, 1.00, 0.06)), (0.42, (-0.68, 0.73, 0.06)), (0.55, (-0.97, 0.12, -0.10)), (0.68, (-0.78, -0.30, -0.52)), (0.82, (-0.36, -0.42, -0.84)), (0.92, (-0.12, -0.16, -0.98))]
    B = [(0.00, (0.0, -1.0, 0.05)), (0.14, (0.0, -0.9, -0.5)), (0.28, (0.0, -0.25, -1.0)), (0.42, (0.05, -0.35, -1.0)), (0.55, (0.05, -0.75, -0.70)), (0.68, (0.10, -1.0, -0.10)), (0.82, (0.05, -1.0, 0.25)), (0.92, (0.0, -1.0, 0.15))]
    N = [(0.00, (34.0,)), (0.14, (72.0,)), (0.28, (96.0,)), (0.42, (98.0,)), (0.55, (98.0,)), (0.68, (96.0,)), (0.82, (86.0,)), (0.92, (58.0,))]
    th = unit(_round_trip(t, K))
    leg = dict(thigh=th, knee=float(_round_trip(t, N)[0]), kbend=unit(_round_trip(t, B)))
    side = max(0.0, -float(th[0]))
    fr = _one_leg(c, t, L, row, leg, hold=("hips", dict(waist=True)), pel=(1.0, 4.0 * side, 0), spine=(0, -3.0 * side, 0))
    return _hold_rail(c, fr, x_=0.41 if c.g == "f" else 0.45)


_BESIDE = {"bodyweight-calf-raise": ("calf_raise", "R", 1.15), "single-leg-standing-calf-raise": ("calf_raise", "R", 1.15), "standing-quad-stretch": ("quad_stretch_standing", "R", 1.06),
           "standing-side-leg-raise": ("hip_abduction_standing", "R", 1.0), "band-standing-hip-abduction": ("hip_abduction_standing", "R", 1.0), "mini-band-standing-hip-extension": ("standing_kickback", "R", 1.0),
           "standing-hip-adduction": ("hip_adduction_standing", "R", 1.0), "band-standing-hip-adduction": ("hip_adduction_standing", "R", 1.0), "mini-band-standing-hip-flexion": ("standing_knee_raise", "R", 1.0)}


@x(*_BESIDE)
def beside_rail(c, t, L, row):
    """The movement of its family; the steps ask for a hand on a support, so the free side holds a rail."""
    name, sd, h = _BESIDE[row["key"]]
    if name == "quad_stretch_standing":                                  # (the last few degrees would turn the wrist over)
        L = lambda a, b, L0=L: L0(a, a + 0.94 * (b - a))
    near = {"hip_abduction_standing": 0.375, "hip_adduction_standing": 0.39, "standing_knee_raise": 0.41}.get(name, 0.45) if c.g == "f" else 0.45      # (the body leans a little away from it)
    return _hold_rail(c, REG[name].fn(c, t, L, row), sd, x_=near, h=h)


_ham_curl = X54["standing-band-hamstring-curl"]


@x("standing-band-hamstring-curl")
def band_ham_curl(c, t, L, row):
    """Facing the low anchor on the left leg with the left hand on a rail: the right heel curls to the glutes against the band, the thigh stays still."""
    return _hold_rail(c, _ham_curl(c, t, L, row), "L")


# ================================================================== bridge
@x("bridge-walk")
def bridge_walk(c, t, L, row):
    """In a glute bridge on the heels: small steps carry the feet away from the body until the legs are nearly straight, then back in again;
    the hips stay up (cycle)."""
    t = t % 1.0
    S = c.S
    st = [(0.03, 0.12, "R", 0, 1), (0.13, 0.22, "L", 0, 1), (0.24, 0.33, "R", 1, 2), (0.34, 0.43, "L", 1, 2), (0.53, 0.62, "R", 2, 1), (0.63, 0.72, "L", 2, 1), (0.74, 0.83, "R", 1, 0), (0.84, 0.93, "L", 1, 0)]
    Y3 = (0.56 * S, 0.68 * S, 0.80 * S)
    legs, pl, ym = {}, [], 0.0
    for sd in "LR":
        y, z = Y3[0], 0.0
        for a, b, s, i, j in st:
            if s != sd or t < a:
                continue
            q = min(1.0, (t - a) / (b - a))
            e = q * q * (3 - 2 * q)
            y, z = Y3[i] + (Y3[j] - Y3[i]) * e, 0.050 * S * math.sin(math.pi * q) ** 1.3
        legs[sd] = dict(ball=np.array([SIDES[sd] * 0.105 * S, y, SOLE + 0.19 * S * math.sin(math.radians(24.0)) + z]), yaw=5, heel=-24, surf=z, pole=np.array([SIDES[sd] * 0.10, 0.2, 1.0]))
        ym += 0.5 * y
        if z < 1e-6:
            pl.append(sd)
    k = (ym - Y3[0]) / (Y3[2] - Y3[0])
    return fam.floor_body(c, pitch=-118.0 + 11.0 * k, legs=legs, arms=bridge_palms(c, -0.36 * S, 0.02, 0.27), py=0.0, equip=[MAT(0.1)], cons=[("joint", "upperarm01.R", 1, -0.36 * S)], planted=pl)


# ================================================================== crawls
@x("bear-crawl", "reverse-bear-crawl")
def bear_crawl(c, t, L, row):
    """Hands and feet, the knees a few centimetres over the floor, the back flat: one hand and the opposite foot step together, then the other
    two (cycle, on the spot; the reverse crawl steps backwards)."""
    from .tpl_floor import quadruped
    t = t % 1.0
    S = c.S
    d = 0.095 * S * (-1.0 if row["key"].startswith("reverse") else 1.0)

    def ph(p):
        p = p % 1.0
        if p < 0.46:
            q = p / 0.46
            return -d + 2 * d * (q * q * (3 - 2 * q)), math.sin(math.pi * q) ** 1.4
        return d - 2 * d * (p - 0.46) / 0.54, 0.0
    A, B = ph(t), ph(t + 0.5)
    H_, F_ = {"R": A, "L": B}, {"L": A, "R": B}
    pz = c.r.dims["R"]["T1"] + 0.14
    sh_r = c.r.joint("upperarm01.R")
    dd = np.linalg.norm((sh_r - c.r.pc_rest)[[1, 2]])
    pitch = 90 - math.degrees(math.asin(max(-0.9, min(0.9, (c.straight(k=0.95) - pz) / dd))))
    hy = (body_rot(pitch, 0, 0) @ (sh_r - c.r.pc_rest))[1] + 0.01
    arms = {}
    for sd in "LR":
        arms.update(arm_ik(lambda D, Hp, c_, s, o=H_[sd]: np.array([SIDES[s] * c.sw * 0.55, hy + o[0], 0.004 + 0.055 * S * o[1]]), (-1, 0.2, 0), (0.25, -1, 0.3), key="palm", curl=0.05, fing=(0, 1, 0), sides=sd))
    legs = {sd: dict(ball=np.array([SIDES[sd] * 0.105 * S, -0.42 * S + F_[sd][0], SOLE + 0.060 * S * F_[sd][1]]), yaw=0, heel=70 + 8 * F_[sd][1], pole=np.array([SIDES[sd] * 0.05, 1, -0.2])) for sd in "LR"}
    fr = quadruped(c, t, L, row, hover=True, arms_over=fam.palm_stays(arms), legs_over=legs, drop=0.017 * S)      # (a little lower: the hands also reach in front and behind)
    fr.planted = [sd for sd in "LR" if F_[sd][1] == 0.0]
    b0 = fr.build
    a = 2 * math.pi * (t - 0.02)

    def build():
        spec, eq, ex = b0()
        spec["pelvis"] = np.asarray(spec["pelvis"], float) + np.array([0.012 * S * math.sin(a), 0.0, 0.004 * S * math.cos(2 * a)])
        p = spec["pel"]
        spec["pel"] = (p[0], p[1] + 2.2 * math.sin(a), p[2])
        return spec, eq, ex
    fr.build = build
    return fr


# ================================================================== the sled
def _push_foot(c, sd, p, duty, y0, y1, h0, h1, lift):
    """A foot that lands under the body on its ball, drives back along the floor and comes forward low over it."""
    p = p % 1.0
    if p < duty:
        u = p / duty
        return c.foot(SIDES[sd] * c.hw * 0.52, y0 + (y1 - y0) * u, 6, h0 + (h1 - h0) * _ez(0.35, 1.0, u), 0.0), True
    q = (p - duty) / (1 - duty)
    m = (y1 - y0) / duty * (1 - duty)
    y = (2 * q ** 3 - 3 * q ** 2 + 1) * y1 + (q ** 3 - 2 * q ** 2 + q) * m + (-2 * q ** 3 + 3 * q ** 2) * y0 + (q ** 3 - q ** 2) * m
    return c.foot(SIDES[sd] * c.hw * 0.52, y, 6, _pch(q, [(0.0, h1), (0.45, 0.62 * h1 + 0.2 * h0), (1.0, h0)]), lift * math.sin(math.pi * q) ** 1.6), False


@x("sled-push")
def sled_push(c, t, L, row):
    """Leaning in with long arms on the posts: short powerful steps, every leg drives from under the body until it is straight behind
    (cycle; the floor moves back under him)."""
    S = c.S
    u = (t % 1.0) * 2 % 1.0
    legs, pl = {}, []
    for sd, o in (("R", 0.0), ("L", 0.5)):
        legs[sd], dn = _push_foot(c, sd, u + o, 0.58, 0.17 * S, -0.44 * S, 16.0, 62.0, 0.085 * S)
        if dn:
            pl.append(sd)
    a = 2 * math.pi * (u - 0.29)
    ys = 1.06 * S
    arms = arm_ik(lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.22, ys, 1.0]), (-1, 0, 0), (0.4, -0.3, -1), curl=0.85, fing=(0, 0, 1))
    return c.stand(legs, pz=c.pz * 0.765 + 0.010 * S * math.cos(2 * a), px=0.012 * S * math.cos(a), py=0.10, pel=(49, 0, -4 * math.sin(a)), spine=(0, 0, 4 * math.sin(a)), arms=arms, planted=pl, reach=False,
                   equip=[E("sled", (0, ys, 0), eid="sled")], balance=None, neck=(-30, 0, 0))


@x("sled-drag")
def sled_drag(c, t, L, row):
    """Facing the sled on straight arms, leaning back: short steps backwards, toes first, off over the heel (cycle)."""
    S = c.S
    sled = np.array([0, 1.55, 0])
    arms = arm_fk((0.1, 0.55, -0.85), elbow=5, thumb="in", world=True)
    eq = [E("sled", sled, eid="sled", dyn=True), seg("ropeL", "gripL", sled + np.array([-0.25, -0.49, 0.075]), 0.012, "rope"), seg("ropeR", "gripR", sled + np.array([0.25, -0.49, 0.075]), 0.012, "rope")]
    return _walk(c, t, step=0.36, duty=0.62, z=0.80, bob=0.006, sway=0.012, pel=(-12, 0, 0), neck=(10, 0, 0), arms=arms, equip=eq, yaw=3.0, roll=1.0, back=True, lead=0.17, strike=10.0, push=30.0, lift=0.05)


@x("sled-pull")
def sled_pull(c, t, L, row):
    """The harness round the hips, the sled behind: leaning forward, long steps with running arms (cycle)."""
    S = c.S
    u = (t % 1.0) * 2 % 1.0
    legs, pl = {}, []
    for sd, o in (("R", 0.0), ("L", 0.5)):
        legs[sd], dn = _push_foot(c, sd, u + o, 0.58, 0.26 * S, -0.36 * S, 4.0, 56.0, 0.085 * S)
        if dn:
            pl.append(sd)
    a = 2 * math.pi * (u - 0.29)
    sw = math.sin(a)                                                     # the left arm goes with the right leg
    arms = {sd: arm_fk((0.12, 0.55 * sw * SIDES[sd] - 0.05, -0.8), elbow=82, thumb="up", sides=sd)[sd] for sd in "LR"}
    sled = np.array([0, -1.75, 0])

    def belt(sd):
        def f(pts, D, Hp, c_):
            r = c_.r
            i = r.bi("root")
            return Hp[i] + D[i] @ (r.joint("root") + np.array([SIDES[sd] * 0.15, -0.1, 0.05]) - r.H[i])
        return f
    eq = [E("sled", sled, R=rz(180), eid="sled", dyn=True)] + [seg(f"hs{sd}", belt(sd), sled + np.array([SIDES[sd] * 0.25, 0.49, 0.075]), 0.014, "strap") for sd in "LR"] + [seg("hbelt", belt("L"), belt("R"), 0.02, "strap")]
    return c.stand(legs, pz=c.pz * 0.845 + 0.012 * S * math.cos(2 * a), px=0.012 * S * math.cos(a), pel=(26, 0, -5 * sw), spine=(0, 0, 9 * sw), neck=(-17, 0, -4 * sw), arms=arms, equip=eq, planted=pl, reach=False, balance=None)


# ================================================================== lunges that travel
@x("walking-lunge", "dumbbell-walking-lunge")
def walking_lunge(c, t, L, row):
    """Long steps forward, one after the other: the foot lands, both knees bend until the back knee is just over the floor, the front leg
    pushes up and the back leg comes straight through into the next step (cycle, on the spot: the floor moves back)."""
    S = c.S
    D_ = 0.88 * S
    u = (t % 1.0) * 2.0                                                  # half cycles; at a whole number the body stands over one foot
    way = lambda v: D_ * (v + 0.72 * math.sin(2 * math.pi * v) / (2 * math.pi))
    P = way(u)
    LV, LD = 0.68, 1.30                                                  # after its own upright: the foot leaves the floor, and lands again
    h = u % 1.0
    pz = c.pz * _pch(h, [(0.0, 0.985), (0.12, 0.965), (0.30, 0.800), (0.50, 0.560), (0.70, 0.800), (0.88, 0.965), (1.0, 0.985)])
    st, legs, pl, swing = {}, {}, [], {}

    def foot(sd, wy, heel):
        g = c.foot(SIDES[sd] * c.hw * 0.52, wy - P, 7, heel, 0.19 * S * math.sin(math.radians(max(0.0, -heel))))
        g["surf"] = 0.0
        return g
    for sd, u0 in (("R", 0.0), ("L", 1.0)):
        n = math.floor((u - u0) / 2.0)
        v = u - u0 - 2.0 * n                                             # 0..2 after the body stood over this foot
        w0 = D_ * (u0 + 2 * n)
        rear = lambda v: 58.0 * _ez(0.08, 0.46, v) + 8.0 * _ez(0.5, LV, v)
        front = lambda v: -9.0 * (1 - _ez(LD, LD + 0.09, v))
        if v <= LV:
            legs[sd] = foot(sd, w0, rear(v))
            pl.append(sd)
        elif v >= LD:
            legs[sd] = foot(sd, w0 + 2 * D_, front(v))
            pl.append(sd)
        else:
            legs[sd] = foot(sd, w0, rear(LV))
            swing[sd] = ((v - LV) / (LD - LV), foot(sd, w0, rear(LV)), foot(sd, w0 + 2 * D_, front(LD)))
    hold = "hips" if row["key"] == "walking-lunge" else "db_side"
    lean = 5.0 + 5.0 * math.sin(math.pi * h) ** 2
    fr = c.stand(legs, pz=pz, py=0.0, pel=(lean, 0, 0), neck=(-3, 0, 0), hold=hold, balance=None, reach=False, planted=pl)
    b0 = fr.build

    def fk(sd):
        def f(q):
            a, k = _pch(q, [(0.0, (-14.0, 62.0)), (0.28, (14.0, 90.0)), (0.52, (50.0, 92.0)), (0.78, (62.0, 56.0)), (1.0, (42.0, 14.0))])
            a = math.radians(a)
            sh = a - math.radians(k)
            return dict(thigh=np.array([SIDES[sd] * 0.03, math.sin(a), -math.cos(a)]), knee=float(k), kbend=np.array([0.0, -math.cos(a), -math.sin(a)]), fdir=np.array([0.0, math.cos(sh - 0.08), math.sin(sh - 0.08)]))
        return f

    def build():
        spec, eq, ex = b0()
        if swing:
            D, Hp = c.torso(spec)
            for sd, (q, a, b) in swing.items():
                spec["leg"][sd] = fam.swing(c, D, Hp, a, b, sd, fk(sd), q, 0.26, 0.24)
        return spec, eq, ex
    fr.build = build
    return fr


# ================================================================== running drills
def _flow(u, keys):
    """Like _pch, but it enters and leaves with the speed of its first and last piece (no stop at the ends)."""
    n = len(keys)
    xs, ys = [k[0] for k in keys], [np.atleast_1d(np.asarray(k[1], float)) for k in keys]
    h0, h1 = xs[1] - xs[0], xs[-1] - xs[-2]
    pre = (xs[0] - h0, 2 * ys[0] - ys[1])
    post = (xs[-1] + h1, 2 * ys[-1] - ys[-2])
    return _pch(min(max(u, xs[0]), xs[-1]), [pre] + [(xs[i], ys[i]) for i in range(n)] + [post])


def _angles_of(c, D, Hp, leg, sd):
    """Thigh and knee angle (degrees, in the plane of the run) of a leg whose foot is planted as in leg."""
    an = fam.planted_ankle(c, leg, sd)[0]
    w = an - c.J(D, Hp, f"upperleg01.{sd}")
    dm = c.r.dims[sd]
    d = min(float(np.linalg.norm(w)), (dm["T1"] + dm["T2"]) * 0.9995)
    ck = (dm["T1"] ** 2 + dm["T2"] ** 2 - d * d) / (2 * dm["T1"] * dm["T2"])
    ca = (dm["T1"] ** 2 + d * d - dm["T2"] ** 2) / (2 * dm["T1"] * d)
    line = math.degrees(math.atan2(w[1], -w[2]))
    return line + math.degrees(math.acos(float(np.clip(ca, -1, 1)))), 180.0 - math.degrees(math.acos(float(np.clip(ck, -1, 1))))


def _drill(c, t, strides, ST, foot, fk, pz, arms, a=0.24, b=0.22, **kw):
    """A drill on the spot: every foot stands for the share ST of a stride (foot(sd, u): its place on the floor), in between the leg follows
    fk(sd) (angles of thigh and knee over the time in the air; the first and the last pair are taken from the standing leg itself)."""
    u = (t % 1.0) * strides % 1.0
    ph = {"R": u, "L": (u - 0.5) % 1.0}
    legs = {sd: foot(sd, min(1.0, ph[sd] / ST)) if ph[sd] < ST else foot(sd, 1.0) for sd in "LR"}
    pl = [sd for sd in "LR" if ph[sd] < ST]
    fr = c.stand(legs, pz=pz(u), arms=arms(u), balance=None, reach=False, planted=pl, **{k: (v(u) if callable(v) else v) for k, v in kw.items()})
    b0 = fr.build

    def way(sd, D, Hp):
        K = list(fk(sd))
        K[0] = (0.0, _angles_of(c, D, Hp, foot(sd, 1.0), sd))
        K[-1] = (1.0, _angles_of(c, D, Hp, foot(sd, 0.0), sd))

        def f(v):
            th, kn = _flow(v, K)
            th = math.radians(float(th))
            kn = max(2.0, float(kn))
            sh = th - math.radians(kn)
            return dict(thigh=np.array([SIDES[sd] * 0.03, math.sin(th), -math.cos(th)]), knee=kn, kbend=np.array([0.0, -math.cos(th), -math.sin(th)]), fdir=np.array([0.0, math.cos(sh - 0.10), math.sin(sh - 0.10)]))
        return f

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        for sd in "LR":
            if ph[sd] >= ST:
                spec["leg"][sd] = fam.swing(c, D, Hp, foot(sd, 1.0), foot(sd, 0.0), sd, way(sd, D, Hp), (ph[sd] - ST) / (1 - ST), a, b)
        return spec, eq, ex
    fr.build = build
    return fr


def _run_arms(amp=0.62, el=86, lag=0.0):
    """Arms that swing against the legs (u 0: the right foot lands, so the left leg is behind)."""
    def f(u):
        s = math.cos(2 * math.pi * (u - 0.22 - lag))                     # 1: the left arm in front
        return dict(arm_fk((0.12, 0.05 - amp * s, -0.8), elbow=el, thumb="up", curl=0.5, sides="R"), **arm_fk((0.12, 0.05 + amp * s, -0.8), elbow=el, thumb="up", curl=0.5, sides="L"))
    return f


@x("butt-kicks", "runners-butt-kick", "single-leg-butt-kick")
def butt_kick(c, t, L, row):
    """Short quick steps on the balls of the feet: the heel flicks up to the glutes while the knee keeps pointing down (cycle; in the
    one-leg drill only the right heel flicks up, the left leg takes low normal steps)."""
    S = c.S
    one = row["key"].startswith("single")
    ST = 0.42
    foot = lambda sd, u: c.foot(SIDES[sd] * c.hw * 0.44, (0.075 - 0.15 * u) * S, 6, _pch(u, [(0.0, 20.0), (0.35, 12.0), (0.65, 16.0), (1.0, 40.0)]))
    hi = [(0.0, (-8.0, 22.0)), (0.20, (-9.0, 74.0)), (0.44, (-2.0, 131.0)), (0.58, (6.0, 126.0)), (0.80, (14.0, 58.0)), (1.0, (6.0, 12.0))]
    lo = [(0.0, (-8.0, 20.0)), (0.40, (10.0, 52.0)), (0.70, (17.0, 38.0)), (1.0, (6.0, 12.0))]
    bob = 0.018 if one else 0.024
    pz = lambda u: c.pz * 0.985 + S * bob * (-math.cos(4 * math.pi * (u - ST / 2)))
    return _drill(c, t, 2, ST, foot, lambda sd: lo if one and sd == "L" else hi, pz, _run_arms(0.50), pel=(5, 0, 0), spine=lambda u: (0, 0, -7 * math.cos(2 * math.pi * (u - 0.22))), neck=(-4, 0, 0))


@x("a-skip")
def a_skip(c, t, L, row):
    """One knee drives up to hip height with the toes pulled up, the foot goes straight down under the body, a small skip on the standing foot,
    then the other knee (cycle)."""
    t = t % 1.0
    w = c.hw * 0.42
    ph = {"R": t, "L": (t + 0.5) % 1.0}                                  # 0 .. 0.5 in the air, 0.5 .. 1 standing (with the skip)

    def hop(p):
        u = min(1.0, max(0.0, (p - 0.60) / 0.24))
        return 0.055 * c.S * 4 * u * (1 - u)
    hz = hop(ph["L"]) + hop(ph["R"])

    def foot(sd, p=None):
        return c.foot(SIDES[sd] * w, 0.0, 6, 0.0 if p is None else _pch(p, [(0.5, 0.0), (0.56, 0.0), (0.60, 24.0), (0.84, 16.0), (0.90, 0.0), (1.0, 0.0)]), 0.0 if p is None else hop(p))
    legs = {sd: foot(sd, ph[sd] if ph[sd] >= 0.5 else None) for sd in "LR"}
    s_ = math.cos(2 * math.pi * (t - 0.02))
    arms = dict(arm_fk((0.12, -0.60 * s_, -1), elbow=88, thumb="neutral", bend=(0, 1, 0.3), curl=0.6, sides="R"), **arm_fk((0.12, 0.60 * s_, -1), elbow=88, thumb="neutral", bend=(0, 1, 0.3), curl=0.6, sides="L"))
    fr = c.stand(legs, pz=c.pz * 0.98 + hz, px=-w * 0.45 * math.sin(2 * math.pi * t), py=0.0, pel=(2, 0, 0), arms=arms, balance=None, reach=False, planted=[sd for sd in "LR" if ph[sd] >= 0.5 and hop(ph[sd]) == 0.0])
    b0 = fr.build

    def fk(sd):
        def f(v):
            th, kn = _pch(v, [(0.0, (2.0, 8.0)), (0.22, (34.0, 84.0)), (0.46, (88.0, 104.0)), (0.58, (84.0, 100.0)), (0.80, (34.0, 62.0)), (1.0, (2.0, 8.0))])
            a = math.radians(float(th))
            sh = a - math.radians(float(kn))
            return dict(thigh=np.array([SIDES[sd] * 0.03, math.sin(a), -math.cos(a)]), knee=float(kn), kbend=np.array([0.0, -math.cos(a), -math.sin(a)]), fdir=np.array([0.0, math.cos(sh), math.sin(sh) + 0.05]))
        return f

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        for sd in "LR":
            if ph[sd] < 0.5:
                spec["leg"][sd] = fam.swing(c, D, Hp, foot(sd), foot(sd), sd, fk(sd), ph[sd] / 0.5, 0.24, 0.24)
        return spec, eq, ex
    fr.build = build
    return fr


@x("carioca")
def carioca(c, t, L, row):
    """Moving to his right, shown on the spot: the left foot crosses in front, the right one steps out, the left crosses behind, the right steps
    out; the hips turn with every crossing while the shoulders stay square (cycle, front view)."""
    t = t % 1.0
    S, w = c.S, 0.115 * c.S
    A = 0.19 * S + 2 * w                                                 # the way of one step (the crossing foot lands 0.19 past the other)
    x_l = lambda n: -w + A * n                                           # places in the room after n steps
    x_r = lambda n: w + A * n

    def go(p, a, b):
        q = min(1.0, max(0.0, (p - a) / (b - a)))
        return q * q * (3 - 2 * q), math.sin(math.pi * q) if 0.0 < q < 1.0 else 0.0
    l1, m1 = go(t, 0.00, 0.23)
    l2, m2 = go(t, 0.50, 0.73)
    r1, k1 = go(t, 0.25, 0.48)
    r2, k2 = go(t, 0.75, 0.98)
    xl, xr = x_l(l1 + l2), x_r(r1 + r2)
    V = 2 * A * t + 0.018 * S * math.sin(4 * math.pi * (t - 0.05)) - 0.10 * S
    yl = (0.10 * _pch(t, [(0.0, 0.0), (0.16, 1.0), (0.27, 0.72), (0.49, 0.0), (0.66, -1.0), (0.77, -0.72), (0.99, 0.0), (1.0, 0.0)]) + 0.09 * m1 - 0.09 * m2) * S
    zl, zr = (0.115 * m1 ** 1.4 + 0.075 * m2 ** 1.4) * S, 0.055 * S * (k1 ** 1.4 + k2 ** 1.4)
    legs = {"L": c.foot(xl - V, yl, 6, 12 + 26 * (m1 + m2), zl), "R": c.foot(xr - V, 0.0, 6, 12 + 22 * (k1 + k2), zr)}
    pl = [sd for sd, z in (("L", zl), ("R", zr)) if z == 0.0]
    f = _pch(t, [(0.0, -0.1), (0.17, 1.0), (0.30, 0.55), (0.48, 0.1), (0.67, -1.0), (0.80, -0.55), (1.0, -0.1)])
    arms = arm_fk((0.92, 0.16, -0.30), elbow=24, thumb="up", curl=0.35)
    return c.stand(legs, pz=c.pz * (0.950 + 0.012 * math.cos(8 * math.pi * (t - 0.12))), px=0.0, py=0.02 * S * f, pel=(4, 0, 27 * f), spine=(2, 0, -25 * f), arms=arms, balance=None, reach=False, planted=pl)


# ================================================================== hops over a line
def _hops(c, t, st, one=False, **kw):
    """Quick hops on the balls of the feet between the stations (cycle); one: on the right foot, the left one is held up behind."""
    from .tpl_x66 import _jumps
    fr = _jumps(c, t, st, **kw)
    if one:
        b0 = fr.build

        def build():
            spec, eq, ex = b0()
            spec["leg"]["L"] = dict(thigh=np.array([-0.04, 0.10, -1.0]), knee=82, kbend=np.array([0, -1, 0]), fdir=np.array([0, -0.35, -1.0]))
            return spec, eq, ex
        fr.build = build
        fr.planted = [sd for sd in fr.planted if sd == "R"]
        fr.free_legs = ["L"]
    return fr


@x("forward-line-hop", "forward-1-foot-line-hop", "lateral-line-hop", "lateral-1-foot-line-hop")
def line_hop(c, t, L, row):
    """Light quick hops over a line on the floor and back, on the balls of the feet, the knees soft (cycle)."""
    S = c.S
    one, side = "1-foot" in row["key"], row["key"].startswith("lateral")
    d, w = (0.16 if side else 0.17) * S, (0.0 if one else c.hw * 0.42)
    cy = c.ball_y
    st = []
    for m in (-1, 1):
        x_, y_ = (m * d, 0.0) if side else (0.0, m * d)
        st.append(dict(fL=(x_ - w - (0.02 if one else 0.0), y_, 0), fR=(x_ + w, y_, 0), hL=22, hR=22, p=(x_ - (0.045 * S if one else 0.0), y_ - 0.02), z=c.pz * 0.905))
    line = E("floor_line", (0, 0 if side else cy, 0), R=rz(90) if side else None, eid="line", length=1.1)
    return _hops(c, t, st * 2, one, apex=0.035, t0=0.34, t1=0.72, lean=(13, 9), ua=((0.20, 0.10, -0.95), (0.24, 0.28, -0.88)), el=(66, 74), clear=0.055, equip=[line])


@x("lateral-cone-hop")
def cone_hop(c, t, L, row):
    """Both feet jump sideways over a cone, land softly on bent knees and jump back (cycle)."""
    S = c.S
    d, w = 0.27 * S, c.hw * 0.42
    st = [dict(fL=(m * d - w, 0, 0), fR=(m * d + w, 0, 0), p=(m * d, -0.03), z=c.pz * 0.80) for m in (-1, 1)]
    return _hops(c, t, st, apex=0.20, t0=0.34, t1=0.76, lean=(26, 9), ua=((0.16, -0.40, -0.86), (0.20, 0.55, -0.25)), el=(40, 62), clear=0.275, equip=[E("cone", (0, c.ball_y - 0.02, 0), eid="cone", h=0.23)])


# ================================================================== face down
@x("australian-crawl")
def australian_crawl(c, t, L, row):
    """Face down, chest and legs held just off the floor: the right arm and the left leg rise a little while the other two dip, and the other
    way round, like swimming (cycle of two)."""
    s = math.sin(4 * math.pi * t)
    up = {"R": 0.5 + 0.5 * s, "L": 0.5 - 0.5 * s}
    legs = {sd: dict(thigh=np.array([SIDES[sd] * 0.06, -1, 0.07 + 0.20 * up["L" if sd == "R" else "R"]]), knee=4, kbend=np.array([0, 0, 1]), fdir=np.array([0, -1, -0.45])) for sd in "LR"}
    arms = {}
    for sd in "LR":
        arms.update(arm_fk((0.24, 1.0, 0.05 + 0.34 * up[sd]), elbow=6, thumb="up", world=True, sides=sd))
    return fam.floor_body(c, pitch=90, legs=legs, arms=arms, spine=(-17, 0, 3.0 * s), neck=(-10, 0, 0), equip=[MAT(0.2)])


# ================================================================== against the wall
@x("wall-triple-knee-drive")
def wall_triple(c, t, L, row):
    """Leaning into the wall on straight arms with one knee up: three quick switches of the legs, the last knee stays up, then three again from
    the other side (cycle)."""
    t = t % 1.0
    S = c.S
    a, w = 0.100, 0.105                                                  # one switch, the hold before the first one
    ups = []                                                             # times at which the switches start
    for h in (0.0, 0.5):
        ups += [h + w + i * a for i in range(3)]
    k = 1.0
    for i, s in enumerate(ups):
        q = min(1.0, max(0.0, (t - s) / a))
        e = q * q * (3 - 2 * q)
        k = k + (1 - 2 * k) * e if i % 2 == 0 or i % 2 == 1 else k
        if t < s + a:
            break
    up = {"R": k, "L": 1.0 - k}
    return wall_drill(c, up, 0.030 * S * 4 * k * (1 - k))


def wall_drill(c, up, hop=0.0, lean=53.0):
    """Hands on the wall at shoulder height, arms and body straight, the body leaning `lean` degrees from the floor on the ball of the foot; up: how
    far each knee is driven up (0 the foot stands, 1 the knee in front of the hip, the shin along the line of the body)."""
    from .poses import rz as _rz
    S, r = c.S, c.r
    a0 = math.radians(lean)
    foot = lambda sd: c.foot(SIDES[sd] * c.hw * 0.40, -0.62 * S, 8, 38)
    ank = 0.5 * (fam.planted_ankle(c, foot("L"), "L")[0] + fam.planted_ankle(c, foot("R"), "R")[0])
    R0 = body_rot(90.0 - lean, 0, 0)
    hip_r = 0.5 * (r.joint("upperleg01.L") + r.joint("upperleg01.R")) - r.pc_rest
    sh_r = 0.5 * (r.joint("upperarm01.L") + r.joint("upperarm01.R")) - r.pc_rest
    dm = r.dims["R"]
    hip = np.array([0.0, ank[1], ank[2]]) + (dm["T1"] + dm["T2"]) * 0.984 * np.array([0.0, math.cos(a0), math.sin(a0)])
    pel = hip - R0 @ (hip_r * [0, 1, 1])
    sh = pel + R0 @ (sh_r * [0, 1, 1])
    zh = float(sh[2]) + 0.03 * S
    wall_y = float(sh[1]) + math.sqrt((c.Lpf * 0.985 + c.girdle(R0.T @ np.array([0.0, 1.0, 0.0]))) ** 2 - (0.03 * S) ** 2) + 0.012
    arms = arm_ik(lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.21, wall_y - 0.004, zh]), (-1, 0, 0), (0.4, -1, -0.5), key="palm", curl=0.0, fing=(0, 0.1, 1))
    fr = c.stand({sd: foot(sd) for sd in "LR"}, pz=float(pel[2]) + hop, py=float(pel[1]), pel=(90.0 - lean, 0, 0), neck=(-14, 0, 0), arms=arms, balance=None, reach=False,
                 planted=[sd for sd in "LR" if up[sd] < 1e-6], equip=[E("wall", (0, wall_y, 0), R=_rz(180), eid="wall", shadow=False)])
    b0 = fr.build

    def fk(sd):
        def f(q):
            th, kn = _pch(q, [(0.0, (-26.0, 20.0)), (0.45, (14.0, 80.0)), (1.0, (72.0, 106.0))])
            a_ = math.radians(float(th))
            sh_ = a_ - math.radians(float(kn))
            return dict(thigh=np.array([SIDES[sd] * 0.04, math.sin(a_), -math.cos(a_)]), knee=float(kn), kbend=np.array([0.0, -math.cos(a_), -math.sin(a_)]), fdir=np.array([0.0, math.cos(sh_ - 0.05), math.sin(sh_ - 0.05)]))
        return f

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        for sd in "LR":
            if up[sd] > 1e-6:
                spec["leg"][sd] = fam.leave_floor(c, D, Hp, foot(sd), sd, fk(sd), up[sd], 0.45)
        return spec, eq, ex
    fr.build = build
    return fr


# ================================================================== seated hip machines
@x("hip-adduction-machine", "hip-abduction-machine")
def hip_machine(c, t, L, row):
    """Upright in the seat with the hands on the grips: the thighs press the pads together from wide open (adduction) or push them apart from
    closed (abduction); the pads travel with the knees."""
    add = "adduction" in row["key"]
    k = L(0.0, 1.0)
    an = math.radians(40.0 - 31.0 * k if add else 3.0 + 35.0 * k)

    def lg(sd):
        s = SIDES[sd]
        d = np.array([s * math.sin(an), math.cos(an), -0.05])
        return dict(thigh=d, knee=88, kbend=np.array([0, 0, -1]), fdir=np.array([s * math.sin(an) * 0.8, 1.0, 0.15]))

    gz, gx = (0.545, 0.345) if c.g == "m" else (0.615, 0.30)              # the grips where the hands reach them, beside the thighs

    def handle(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, sd)
        return fam.within(c, sh, np.array([SIDES[sd] * gx, -0.05, gz]) - sh, 0.98)
    fr = fam.seated(c, seat_h=0.54, seat_y=0.0, legs={sd: lg(sd) for sd in "LR"}, arms=arm_ik(handle, (0, 1, 0), (1, -0.3, 0), curl=0.85), equip=[E("hip_machine", (0, 0, 0), eid="hm", grip_z=gz, gx=gx)], planted=(), pitch=-12,
                    back=(np.array([0, -0.28, 0.85]), np.array([0, 1, 0.35])))

    def pads(spec, eq, ex):
        D, Hp = c.torso(spec)
        o = []
        for sd in "LR":
            s = SIDES[sd]
            d = unit(lg(sd)["thigh"] * np.array([1, 1, 0]))
            n = np.array([s * d[1], -s * d[0], 0.0]) * (-1.0 if add else 1.0)      # towards the pad: the inner side (adduction) or the outer side of the thigh
            p = c.J(D, Hp, f"upperleg01.{sd}") + d * 0.345 * c.S + n * ((0.090 if c.g == "m" else 0.080) * c.S + 0.035)
            o.append(E("hip_pad", (p[0], p[1], p[2] + 0.01), R=rz(-s * math.degrees(an)), eid=f"pad{sd}", dyn=True))
            q = np.array([p[0], p[1], 0.435])                              # the arm of the pad: it turns under the hip, runs under the seat and comes up to the pad
            o += [seg(f"ha{sd}", np.array([s * 0.10, 0.0, 0.435]), q, 0.021, "frame"), seg(f"hb{sd}", q, np.array([p[0], p[1], p[2] - 0.04]), 0.021, "frame"),
                  seg(f"hx{sd}", np.array([s * 0.10, 0.0, 0.40]), np.array([s * 0.10, 0.0, 0.47]), 0.032, "darksteel")]
        return o
    return _with_eq(fr, pads)


@x("mini-band-scissor-kick")
def band_scissor(c, t, L, row):
    """On the back with a mini band round the ankles, both straight legs just off the floor: one leg rises against the band while the other one
    stays low, then the other (alternating)."""
    k = L(0.0, 1.0)
    a, b = math.radians(9.0 + 40.0 * k), math.radians(9.0 - 2.0 * k)
    legs = {"R": legs_fk((0.06, math.cos(a), math.sin(a)), knee=5, kbend=(0, 0, -1), sides="R", fdir=(0.0, 0.75, 0.6))["R"], "L": legs_fk((0.06, math.cos(b), math.sin(b)), knee=5, kbend=(0, 0, -1), sides="L", fdir=(0.0, 0.8, 0.55))["L"]}
    return supine_legs(c, legs, arms=palms_floor(c, -0.12, w=0.24), spine=(9, 0, 0), neck=(14, 0, 0))


# ================================================================== running, jumping, walking
@x("running", "sprint-intervals")
def running(c, t, L, row):
    """Running outdoors, shown on the spot: the foot lands under the body, drives back and leaves over the toes, the heel folds up, the knee
    comes through; the sprint has longer strides, higher knees and more lean (cycle)."""
    S = c.S
    fast = row["key"] != "running"
    n, ST = (3, 0.30) if fast else (2, 0.36)
    y0, y1 = (0.27, -0.38) if fast else (0.25, -0.30)
    foot = lambda sd, u: c.foot(SIDES[sd] * c.hw * 0.40, (y0 + (y1 - y0) * u) * S, 6, _pch(u, [(0.0, 10.0 if fast else 3.0), (0.25, 6.0 if fast else 0.0), (0.55, 14.0 if fast else 8.0), (1.0, 60.0 if fast else 54.0)]))
    way = [(0.0, None), (0.18, (-24.0, 62.0)), (0.38, (10.0, 118.0)), (0.56, (60.0, 112.0)), (0.70, (74.0, 86.0)), (0.84, (50.0, 45.0)), (1.0, None)] if fast else \
          [(0.0, None), (0.16, (-20.0, 66.0)), (0.36, (8.0, 106.0)), (0.56, (42.0, 100.0)), (0.72, (50.0, 74.0)), (0.86, (38.0, 38.0)), (1.0, None)]
    A = 0.030 if fast else 0.034
    pz = lambda u: c.pz * (0.982 if fast else 0.990) - A * S * math.cos(4 * math.pi * (u - ST / 2))
    tw = lambda u: math.cos(2 * math.pi * (u - 0.22))
    return _drill(c, t, n, ST, foot, lambda sd: way, pz, _run_arms(0.95 if fast else 0.68, 92 if fast else 86), a=0.26, b=0.26, pel=lambda u: (15 if fast else 9, 0, 6 * tw(u)), spine=lambda u: (0, 0, -15 * tw(u)), neck=lambda u: (-9 if fast else -5, 0, 8 * tw(u)))


@x("high-knees")
def high_knees(c, t, L, row):
    """Running on the spot: one knee after the other drives up to hip height, the foot comes straight down on its ball under the body, the
    arms pump in time (cycle)."""
    S = c.S
    ST = 0.44
    foot = lambda sd, u: c.foot(SIDES[sd] * c.hw * 0.44, (0.03 - 0.06 * u) * S, 6, _pch(u, [(0.0, 22.0), (0.35, 12.0), (0.65, 14.0), (1.0, 38.0)]))
    way = [(0.0, (-4.0, 14.0)), (0.22, (32.0, 88.0)), (0.48, (90.0, 108.0)), (0.62, (86.0, 100.0)), (0.82, (40.0, 62.0)), (1.0, (4.0, 12.0))]
    pz = lambda u: c.pz * 0.985 - 0.024 * S * math.cos(4 * math.pi * (u - ST / 2))
    return _drill(c, t, 2, ST, foot, lambda sd: way, pz, _run_arms(0.62), pel=(2, 0, 0), spine=lambda u: (0, 0, -8 * math.cos(2 * math.pi * (u - 0.22))), neck=(-2, 0, 0))


@x("brisk-walking")
def brisk_walking(c, t, L, row):
    """Walking tall and fast: heel first, off over the toes, bent arms swinging against the legs (cycle, on the spot)."""
    u = (t % 1.0) * 2 % 1.0
    s = math.cos(2 * math.pi * (u - 0.02))                               # 1: the right foot is in front, so is the left arm
    arms = dict(arm_fk((0.12, 0.10 - 0.60 * s, -0.85), elbow=82 - 6 * s, thumb="up", curl=0.5, sides="R"), **arm_fk((0.12, 0.10 + 0.60 * s, -0.85), elbow=82 + 6 * s, thumb="up", curl=0.5, sides="L"))
    return _walk(c, t, strides=2, duty=0.60, step=0.64, z=0.958, bob=0.014, sway=0.016, pel=(4, 0, 0), arms=arms, yaw=5.5, roll=2.0, strike=16.0, push=46.0, lift=0.065)


@x("jumping-lunge")
def jumping_lunge(c, t, L, row):
    """From a lunge a jump straight up, the legs change places in the air, a soft landing in the lunge on the other side (cycle)."""
    from .tpl_x66 import _jumps
    S = c.S
    w, fy, by = c.hw * 0.5, 0.40 * S, -0.46 * S
    A = dict(fL=(-w, by, 0), fR=(w, fy, 0), hL=60, p=(0.0, 0.0), z=c.pz * 0.585)
    B = dict(fL=(-w, fy, 0), fR=(w, by, 0), hR=60, p=(0.0, 0.0), z=c.pz * 0.585)
    k = 0.5 - 0.5 * math.cos(2 * math.pi * t)                            # the arm opposite to the front foot is in front
    arms = {sd: arm_fk(tuple(_turn((0.12, 0.60, -0.62), (0.12, -0.60, -0.75), k if sd == "L" else 1 - k)), elbow=80, thumb="neutral", curl=0.45, sides=sd)[sd] for sd in "LR"}
    return _jumps(c, t, [A, B], apex=0.13, t0=0.34, t1=0.80, lean=(9, 4), clear=0.15, arms=arms, glide=0.1)


@x("jumping-jack")
def jumping_jack(c, t, L, row):
    """A small jump opens the feet wider than the shoulders while the arms rise out to the sides and overhead, the next one closes them again;
    soft knees at every landing (cycle)."""
    from .tpl_x66 import _jumps
    S = c.S
    a, b = 0.055 * S, 0.34 * S
    A = dict(fL=(-a, 0, 0), fR=(a, 0, 0), hL=3, hR=3, p=(0.0, -0.01), z=c.pz * 0.935)
    B = dict(fL=(-b, 0, 0), fR=(b, 0, 0), hL=6, hR=6, p=(0.0, -0.01), z=c.pz * 0.875)
    t = t % 1.0
    k = _ez(0.08, 0.42, t) - _ez(0.58, 0.92, t)
    an = math.radians(9.0 + 170.0 * k)
    arms = {}
    for sd in "LR":
        arms[sd] = arm_fk((math.sin(an) + 0.02, 0.04 + 0.10 * math.sin(math.pi * k), -math.cos(an)), elbow=9 + 14 * k, bend=(-0.7 * k, 0.6, 0.4), thumb="fwd", curl=0.25, sides=sd)[sd]
    fr = _jumps(c, t, [A, B], apex=0.030, t0=0.24, t1=0.66, lean=(5, 2), clear=0.045, arms=arms)
    return fr


def _walk_out(c, t, push=False, feet_in=False):
    """Stand, fold until the hands reach the floor, walk them out hand by hand to a plank (one push-up), then the hands walk back or the feet
    follow in small steps, and stand up."""
    from .tpl_floor import pike
    S, w = c.S, c.hw * 0.55
    t = t % 1.0
    p0 = _plank_key(c, 0.0, w=c.sw * 1.2, fw=1.6 * w)
    hy = -p0["fR"][1]
    feet = dict(fL=(-w, 0, 0), fR=(w, 0, 0))

    def vee(d, soft=0.0):                                                # soft: that much lower, so that the hand that is far out reaches the floor without a dip of the hips
        k = key_of(c, pike(c, 0.0, lambda a, b: a, {"name_en": "", "equipment": ""}, walk=True, dist=d * S, heel=max(0.0, 60 * (d - 0.8))))
        return dict(k, py=k["py"] - k["fR"][1], pz=k["pz"] - soft * S, fL=(-w, 0, 0), fR=(w, 0, 0))
    off = c.ball_y
    plank = _plank_key(c, hy, 0.0, w=c.sw * 1.2, fw=1.6 * w)
    P_ = [(0.72 * S + off, dict(vee(0.72, 0.012), neck=15.0)), (0.90 * S + off, dict(vee(0.90, 0.028), neck=9.0)), (1.12 * S + off, dict(vee(1.12, 0.028), neck=2.0)), (hy, dict(plank, neck=-15.0))]      # (0.72: the shoulders are over the hands, so the wrists are not bent back too far)
    d0 = P_[0][0]

    def pose(d):                                                         # the body for the hands d in front of the feet
        o = dict(feet)
        for f in ("py", "pz", "pitch", "hL", "hR", "neck"):
            o[f] = float(_pch(d, [(x_, k.get(f, 0.0)) for x_, k in P_]))
        return o

    def steps(t, seq):                                                   # (start, end, from, to) ... -> place, lift
        y, z = seq[0][2], 0.0
        for a, b, u, v in seq:
            if t >= a:
                q = min(1.0, (t - a) / (b - a))
                y, z = u + (v - u) * q * q * (3 - 2 * q), math.sin(math.pi * q) ** 1.4
        return y, z

    def glide(t, sq, a, b, w):                                           # the middle of both, without the stops of the single steps
        w = min(w, t - a, b - t)
        if w <= 1e-6:
            return 0.5 * (steps(t, sq["L"])[0] + steps(t, sq["R"])[0])
        g_ = [(1 + math.cos(math.pi * x), t + w * x) for x in np.linspace(-0.9, 0.9, 11)]
        return sum(k * 0.5 * (steps(x, sq["L"])[0] + steps(x, sq["R"])[0]) for k, x in g_) / sum(k for k, _ in g_)
    A0, A1 = (0.18, 0.40) if push else (0.18, 0.45)                      # the walk out
    n = (A1 - A0) / 6.0
    g = [d0, d0 + 0.30 * (hy - d0), d0 + 0.66 * (hy - d0), hy]
    out = {"R": [(A0 + 2 * i * n, A0 + 2 * i * n + 1.25 * n, g[i], g[i + 1]) for i in range(3)], "L": [(A0 + (2 * i + 1) * n, A0 + (2 * i + 1) * n + 1.25 * n - 0.25 * n * (i == 2), g[i], g[i + 1]) for i in range(3)]}
    B0, B1 = (0.60, 0.82) if push else (0.51, 0.82)                      # the walk back
    m = (B1 - B0) / 6.0
    down = 0.0
    stand = dict(feet, pz=c.pz * 0.97, py=0.0, pitch=3)
    fold = dict(P_[0][1], pL=(-c.sw * 0.6, d0, 0.004), pR=(c.sw * 0.6, d0, 0.004), mL=1.0, mR=1.0, palm=1.0)
    up = dict(fold, palm=0.0, mL=0.6, mR=0.6)
    F = hy - d0
    track = 0.0
    if t <= A0 or t >= B1:
        touch = dict(fold, palm=0.45)                                    # the open hands reach the floor with the fingers, then the palms lie down (and the other way round)
        K = [(0.0, stand), (0.012, stand), (A0 - 0.070, up), (A0 - 0.042, touch), (A0 - 0.015, fold), (B1 + 0.015, fold), (B1 + 0.042, touch), (B1 + 0.070, up), (0.988, stand), (1.0, stand)]
        kv = _interp(_mirror_u(_seq_defaults(K, c)), t)
        if feet_in and t >= B1:
            track = F
            kv["pz"] -= 0.030 * S * (1.0 - _ez(B1 - 0.03, B1 + 0.03, t))
    else:
        h = {sd: steps(t, out[sd]) for sd in "LR"}
        f = {"L": (0.0, 0.0), "R": (0.0, 0.0)}
        mh, mf = glide(t, out, A0, A1, 1.6 * n), 0.0
        if t >= B0 and not feet_in:
            r = [hy, d0 + 0.66 * (hy - d0), d0 + 0.30 * (hy - d0), d0]
            back = {"R": [(B0 + 2 * i * m, B0 + 2 * i * m + 1.25 * m, r[i], r[i + 1]) for i in range(3)], "L": [(B0 + (2 * i + 1) * m, B0 + (2 * i + 1) * m + m, r[i], r[i + 1]) for i in range(3)]}
            h = {sd: steps(t, back[sd]) for sd in "LR"}
            mh = glide(t, back, B0, B1, 1.6 * m)
        if t >= B0 and feet_in:
            q = [F * i / 3.0 for i in range(4)]
            go = {"R": [(B0 + 2 * i * m, B0 + 2 * i * m + 1.2 * m, q[i], q[i + 1]) for i in range(3)], "L": [(B0 + (2 * i + 1) * m, B0 + (2 * i + 1) * m + m, q[i], q[i + 1]) for i in range(3)]}
            f = {sd: steps(t, go[sd]) for sd in "LR"}
            mf = glide(t, go, B0, B1, 1.6 * m)
        kv = pose(mh - mf)
        if push:                                                         # the push-up between the walks
            down = _ez(0.41, 0.50, t) - _ez(0.50, 0.59, t)
            if down > 0:
                lo = _plank_key(c, hy, 0.95, w=c.sw * 1.2, fw=1.6 * w)
                top = _plank_key(c, hy, 0.0, w=c.sw * 1.2, fw=1.6 * w)
                for k in ("py", "pz", "pitch"):
                    kv[k] = top[k] + (lo[k] - top[k]) * down
        kv["py"] += mf
        if feet_in and t >= B0:                                          # soft knees while the feet step in
            kv["pz"] -= 0.030 * S * _ez(B0 - 0.02, B0 + 0.05, t) * (1.0 - _ez(B1 - 0.03, B1 + 0.03, t))
        kv = _seq_defaults([(0.0, kv)], c)[0][1]
        for sd in "LR":
            s_ = SIDES[sd]
            kv["p" + sd] = (s_ * c.sw * 0.6, h[sd][0], 0.004 + 0.055 * S * h[sd][1])
            kv["f" + sd] = (s_ * w, f[sd][0], 0.040 * S * f[sd][1])
            kv["s" + sd] = 0.0
            kv["g" + sd] = 1.0 if f[sd][1] == 0.0 else 0.0
        kv.update(mL=1.0, mR=1.0, palm=1.0)
    if feet_in:                                                          # the picture goes with him: he moves forward by F in every round
        drift = F * _ez(A0 - 0.03, B1 + 0.03, t)
        sh = track - drift
        kv["py"] = float(kv["py"]) + sh
        for k in ("pL", "pR", "fL", "fR"):
            kv[k] = tuple(np.asarray(kv[k], float) + np.array([0.0, sh, 0.0]))
    fr = keyed_stand(c, kv, arms=_seq_arms(c, kv), equip=[] if feet_in else [E("mat", (0, 0.4, 0), eid="mat")])
    if kv["mL"] > 0.9:
        fr.cons.append(("reach_arms", -Z, ["L", "R"]))
    return fr


@x("inchworm")
def inchworm(c, t, L, row):
    """Stand, fold, walk the hands out to a plank, then the feet follow in small steps to the hands and he stands up (cycle; the picture
    travels with him)."""
    return _walk_out(c, t, feet_in=True)


@x("walkout-to-push-up")
def walkout_push(c, t, L, row):
    """Stand, fold, walk the hands out hand by hand to a plank, one push-up, walk them back to the feet and stand (cycle)."""
    return _walk_out(c, t, push=True)


# ================================================================== on to a box and off it
BOX = 0.25                                                               # half its depth


def _up_way(q, cl):
    """Share of the way over the ground and of the height for a foot that goes up over the edge of a box (cl: how far over the top)."""
    return _pch(q, [(0.0, 0.0), (0.34, 0.09), (0.60, 0.50), (1.0, 1.0)]), _pch(q, [(0.0, 0.0), (0.30, 0.66), (0.54, 1.0 + cl), (0.80, 1.0 + 0.45 * cl), (1.0, 1.0)])


def _foot_way(t, segs, start):
    """segs: (from, to, place, clearance): the foot goes from where it is to the next place; up or down over the edge of a box, or a hop on the
    level.  -> place, on its way."""
    p, busy = np.asarray(start, float), False
    for a, b, to, cl in segs:
        if t <= a:
            break
        q = min(1.0, (t - a) / (b - a))
        to = np.asarray(to, float)
        dz = float(to[2] - p[2])
        if abs(dz) < 0.05:
            h, z = q * q * (3 - 2 * q), p[2] + dz * q + cl * 4 * q * (1 - q)
        elif dz > 0:
            h, v = _up_way(q, cl / dz)
            z = p[2] + dz * v
        else:
            h, v = _up_way(1 - q, -cl / dz)
            h, z = 1 - h, to[2] - dz * v
        n = np.array([p[0] + (to[0] - p[0]) * h, p[1] + (to[1] - p[1]) * h, z])
        busy = q < 1.0
        p = to if q >= 1.0 else n
    return p, busy


def _sequence(c, t, start, segs, P, pitch, heels, arm, equip, neck=0.6):
    """A sequence of jumps and steps (cycle): feet along their ways, the pelvis P (x, y, height), the lean, the heels and the arms (direction
    and elbow) through smooth keys."""
    kv = {}
    for sd in "LR":
        f, busy = _foot_way(t, segs[sd], start[sd])
        kv["f" + sd], kv["g" + sd], kv["s" + sd] = f, 0.0 if busy else 1.0, f[2] if not busy else 0.0
        kv["h" + sd] = _pch(t, heels[sd])
    p = _pch(t, P)
    kv["px"], kv["py"], kv["pz"] = float(p[0]), float(p[1]), float(p[2])
    kv["pitch"] = _pch(t, pitch)
    kv["neck"] = -neck * max(0.0, kv["pitch"] - 4.0)
    a = _pch(t, [(u, (*swing_of(v[:3]), v[3])) for u, v in arm])            # the arms swing round the shoulders
    return keyed_stand(c, dict(kv, ua=tuple(unit(swing_dir(*a[:3]))), el=float(a[3])), equip=equip)


HANG, BACK, FWD, REACH = (0.14, 0.05, -1.0, 14.0), (0.16, -0.62, -0.74, 14.0), (0.15, 0.95, 0.15, 26.0), (0.16, 0.82, -0.42, 34.0)
DRAWN = (0.16, -0.48, -0.87, 14.0)                                       # the arms drawn back for a swing


@x("box-jump", "reverse-box-jump", "lateral-box-jump", "1-step-box-jump")
def box_jump(c, t, L, row):
    """A dip with the arms back, a jump with both feet up over the edge on to the box, a soft landing, standing tall on it, and down again one
    foot after the other (cycle).  From one step back, backwards or sideways as the name says."""
    k = row["key"]
    S, z = c.S, c.pz
    t = t % 1.0
    lat, back, step = k.startswith("lateral"), k.startswith("reverse"), k.startswith("1-step")
    bh = (0.34 if back else 0.40 if lat else 0.46) * S
    d = (0.60 if lat else -0.58 if back else 0.62) * S
    w = c.hw * (0.55 if lat else 0.62)
    at = lambda s, q, h=0.0, sd=0: np.array([sd * w + (d * q if lat else 0.0), 0.0 if lat else d * q, h])
    P = lambda q, h, o=0.0: (d * q + o if lat else 0.0, 0.0 if lat else d * q + o, h)
    ds = 1.0 if not back else -1.0
    # the parts of the round: stand, dip, off, on, lowest, tall, right foot down, left foot down
    T = dict(dip=0.13, off=0.20, on=0.355, low=0.415, tall=0.55, r0=0.585, r1=0.735, l0=0.715, l1=0.865) if not step else dict(dip=0.245, off=0.300, on=0.415, low=0.460, tall=0.560, r0=0.585, r1=0.695, l0=0.680, l1=0.785)
    y1 = -0.44 * S                                                       # one step back
    segs, start, heels = {}, {}, {}
    for sd in "LR":
        s = SIDES[sd]
        a, b = (T["r0"], T["r1"]) if sd == "R" else (T["l0"], T["l1"])
        fl, top = at(0, 0.0, 0.0, s), at(0, 1.0, bh, s)
        jump = [(T["off"], T["on"], top, 0.115 * S), (a, b, fl, 0.045 * S)]
        he = [(T["dip"], 8.0), (T["off"], 52.0), (0.5 * (T["off"] + T["on"]), 34.0 if not back else 16.0), (T["on"], 10.0 if not back else 24.0), (T["low"], 0.0), (a - 0.03, 0.0), (a + 0.02, 30.0), (b, 26.0 if not back else 4.0), (b + 0.045, 0.0)]
        if step:
            o = np.array([0.0, y1, 0.0])
            u, v = ((0.035, 0.125), (0.815, 0.900)) if sd == "R" else ((0.110, 0.200), (0.885, 0.970))
            segs[sd] = [(u[0], u[1], fl, 0.05 * S)] + jump + [(v[0], v[1], fl + o, 0.045 * S)]
            start[sd] = fl + o
            heels[sd] = [(0.0, 0.0), (u[0], 6.0), (0.5 * (u[0] + u[1]), 24.0), (u[1], 0.0)] + he + [(v[0], 2.0), (0.5 * (v[0] + v[1]), 26.0), (v[1], 6.0), (1.0, 0.0)]
        else:
            segs[sd], start[sd], heels[sd] = jump, fl, [(0.0, 0.0)] + he + [(1.0, 0.0)]
    m = 0.5 * (T["off"] + T["on"])
    lo = -0.045 * S
    body = [(T["dip"], P(0.0, 0.69 * z, lo)), (T["off"], P(0.08, 1.03 * z, 0.02 * ds)), (m, P(0.52, 1.0 * z + 0.80 * bh, -0.02)), (T["on"], P(0.97, 0.76 * z + bh, lo)), (T["low"], P(1.0, 0.67 * z + bh, lo)), (T["tall"], P(1.0, 0.985 * z + bh)),
            (T["r0"] + 0.02, P(0.97, 0.965 * z + bh)), (0.5 * (T["r0"] + T["r1"]) + 0.02, P(0.66, 0.90 * z + 0.62 * bh)), (T["r1"] + 0.01, P(0.24, 0.945 * z)), (T["l1"], P(0.03, 0.965 * z))]
    lean = [(T["dip"], 40.0 if not lat else 30.0), (T["off"], 12.0 if not back else 2.0), (m, 14.0 if not back else 20.0), (T["on"], 32.0 if not lat else 26.0), (T["low"], 38.0 if not lat else 30.0), (T["tall"], 3.0), (T["r1"], 13.0 if not back else 6.0), (T["l1"], 5.0)]
    a0 = DRAWN if not back else REACH
    arm = [(T["dip"], a0), (m, FWD if not lat else (0.40, 0.70, -0.10, 40.0)), (T["low"], REACH), (T["tall"], HANG), (T["l1"], HANG)]
    if step:
        body = [(0.0, P(0.0, 0.985 * z, y1)), (0.03, P(0.0, 0.985 * z, y1)), (0.17, P(0.0, 0.93 * z, -0.06 * S))] + body + [(0.80, P(0.0, 0.970 * z)), (0.93, P(0.0, 0.965 * z, 0.7 * y1)), (1.0, P(0.0, 0.985 * z, y1))]
        lean = [(0.0, 3.0), (0.16, 14.0)] + lean + [(0.90, 4.0), (1.0, 3.0)]
        arm = [(0.0, HANG), (0.10, (0.14, -0.20, -1.0, 16.0))] + arm + [(1.0, HANG)]
    else:
        body = [(0.0, P(0.0, 0.985 * z))] + body + [(1.0, P(0.0, 0.985 * z))]
        lean, arm = [(0.0, 3.0)] + lean + [(1.0, 3.0)], [(0.0, HANG)] + arm + [(1.0, HANG)]
    box = E("plyo_box", (d + 0.02, 0, 0) if lat else (0, d + (0.04 if not back else -0.02), 0), R=rz(90) if lat else None, eid="box", size=(0.6, 0.5, bh))
    return _sequence(c, t, start, segs, body, lean, heels, arm, [box])


@x("high-depth-jump")
def depth_jump(c, t, L, row):
    """Standing on a box: one foot steps off, a drop on to the balls of both feet and at once a jump as high as possible, a soft landing, and a
    step back up on to the box (cycle)."""
    S, z = c.S, c.pz
    t = t % 1.0
    bh, d, w = 0.42 * S, -0.62 * S, c.hw * 0.62
    P = lambda q, h, o=0.0: (0.0, d * q + o, h)
    segs, start, heels = {}, {}, {}
    for sd in "LR":
        s = SIDES[sd]
        fl, top = np.array([s * w, 0.0, 0.0]), np.array([s * w, d, bh])
        a = 0.055 if sd == "R" else 0.115
        u = (0.72, 0.835) if sd == "R" else (0.825, 0.945)
        start[sd] = top
        segs[sd] = [(a, 0.235, fl, 0.030 * S), (0.320, 0.520, fl, 0.30 * S), (u[0], u[1], top, 0.060 * S)]
        heels[sd] = [(0.0, 0.0), (a, 4.0), (a + 0.05, 14.0), (0.225, 34.0), (0.275, 12.0), (0.320, 54.0), (0.42, 46.0), (0.515, 36.0), (0.575, 0.0), (u[0], 0.0), (u[0] + 0.05, 30.0), (u[1], 2.0), (1.0, 0.0)]
    body = [(0.0, P(1.0, 0.985 * z + bh)), (0.07, P(0.98, 0.975 * z + bh)), (0.15, P(0.60, 0.95 * z + 0.72 * bh)), (0.235, P(0.10, 0.88 * z, -0.02)), (0.278, P(0.02, 0.74 * z, -0.03)), (0.322, P(0.0, 1.03 * z)), (0.420, P(0.0, 1.0 * z + 0.33 * S)), (0.518, P(0.0, 0.93 * z)), (0.585, P(0.0, 0.72 * z, -0.045)),
            (0.695, P(0.0, 0.975 * z)), (0.79, P(0.20, 0.955 * z)), (0.875, P(0.72, 0.90 * z + 0.60 * bh)), (0.955, P(0.98, 0.965 * z + bh)), (1.0, P(1.0, 0.985 * z + bh))]
    lean = [(0.0, 3.0), (0.10, 5.0), (0.235, 16.0), (0.278, 32.0), (0.325, 4.0), (0.42, 0.0), (0.52, 10.0), (0.585, 34.0), (0.695, 4.0), (0.84, 18.0), (0.955, 6.0), (1.0, 3.0)]
    arm = [(0.0, HANG), (0.12, HANG), (0.25, DRAWN), (0.325, (0.15, 0.97, -0.26, 18.0)), (0.42, (0.16, 0.34, 0.94, 10.0)), (0.52, FWD), (0.59, REACH), (0.70, HANG), (0.84, (0.14, 0.30, -0.95, 24.0)), (1.0, HANG)]
    return _sequence(c, t, start, segs, body, lean, heels, arm, [E("plyo_box", (0, d - 0.02, 0), eid="box", size=(0.6, 0.5, bh))])


@x("box-drop")
def box_drop(c, t, L, row):
    """Standing on the box: one foot steps out over the edge, the body drops off without a jump, both feet land together and the bent hips and
    knees take the landing, which is held for a moment; then a step back up (cycle)."""
    S, z = c.S, c.pz
    t = t % 1.0
    bh, d, w = 0.40 * S, -0.62 * S, c.hw * 0.62
    P = lambda q, h, o=0.0: (0.0, d * q + o, h)
    segs, start, heels = {}, {}, {}
    for sd in "LR":
        s = SIDES[sd]
        fl, top = np.array([s * w, 0.0, 0.0]), np.array([s * w, d, bh])
        a = 0.060 if sd == "R" else 0.130
        u = (0.625, 0.785) if sd == "R" else (0.785, 0.950)
        start[sd] = top
        segs[sd] = [(a, 0.270, fl, 0.030 * S), (u[0], u[1], top, 0.060 * S)]
        heels[sd] = [(0.0, 0.0), (a, 4.0), (a + 0.05, 14.0), (0.255, 32.0), (0.335, 0.0), (u[0], 0.0), (u[0] + 0.05, 30.0), (u[1], 2.0), (1.0, 0.0)]
    lo = -0.045 * S
    body = [(0.0, P(1.0, 0.985 * z + bh)), (0.08, P(0.98, 0.975 * z + bh)), (0.17, P(0.60, 0.95 * z + 0.72 * bh)), (0.270, P(0.08, 0.89 * z, -0.02)), (0.360, P(0.0, 0.685 * z, lo)), (0.450, P(0.0, 0.680 * z, lo)),
            (0.600, P(0.0, 0.975 * z)), (0.71, P(0.20, 0.955 * z)), (0.840, P(0.72, 0.90 * z + 0.60 * bh)), (0.955, P(0.98, 0.965 * z + bh)), (1.0, P(1.0, 0.985 * z + bh))]
    lean = [(0.0, 3.0), (0.11, 5.0), (0.270, 14.0), (0.360, 36.0), (0.450, 37.0), (0.600, 4.0), (0.79, 18.0), (0.955, 6.0), (1.0, 3.0)]
    arm = [(0.0, HANG), (0.13, HANG), (0.27, (0.17, 0.45, -0.85, 22.0)), (0.36, REACH), (0.45, REACH), (0.605, HANG), (0.79, (0.14, 0.30, -0.95, 24.0)), (1.0, HANG)]
    return _sequence(c, t, start, segs, body, lean, heels, arm, [E("plyo_box", (0, d - 0.02, 0), eid="box", size=(0.6, 0.5, bh))])


@x("step-up", "dumbbell-step-up", "barbell-step-up")
def step_up(c, t, L, row):
    """The right foot whole on the box, the left one on the floor behind its edge: the right leg stands the body up, the left foot rises clear of
    the edge and lands beside the other one; the same way down."""
    from .tpl_lower import squat_hold
    S = c.S
    u = min(1.0, max(0.0, L(0.0, 1.0)))
    bh, w = 0.37 * S, c.hw * 0.52
    edge = 0.115 * S                                                     # the front edge of the box
    fl, top = np.array([-w, edge - 0.21 * S - c.ball_y, 0.0]), np.array([-w, edge + 0.185 * S - c.ball_y, bh])
    f, busy = _foot_way(u, [(0.20, 0.96, top, 0.085 * S)], fl)
    heel = _pch(u, [(0.0, 10.0), (0.20, 50.0), (0.55, 34.0), (0.96, 2.0), (1.0, 0.0)])
    legs = {"R": c.foot(w, top[1], 8, 0, z=bh), "L": c.foot(f[0], f[1], 8, heel, z=f[2])}
    if busy:
        legs["L"]["surf"] = 0.0
        legs["L"]["pole"] = np.array([-0.06, 1.0, 0.25])
    y1 = top[1] + 0.012
    pz = _pch(u, [(0.0, 0.930 * c.pz), (0.18, 0.950 * c.pz), (0.55, 0.960 * c.pz + 0.52 * bh), (0.92, 0.998 * c.pz + bh), (1.0, 1.003 * c.pz + bh)])
    py = _pch(u, [(0.0, 0.42 * y1 + 0.58 * fl[1]), (0.22, 0.72 * y1 + 0.28 * fl[1]), (0.55, y1 - 0.02), (1.0, y1 - 0.005)])
    px = _pch(u, [(0.0, 0.012), (0.25, 0.30 * w), (0.70, 0.45 * w), (1.0, 0.0)])
    lean = _pch(u, [(0.0, 14.0), (0.25, 22.0), (0.62, 13.0), (1.0, 2.0)])
    h, load = squat_hold(c, row, default="none")
    arms = None
    if row["key"] == "step-up":
        h = "none"
        k = math.sin(math.pi * u) ** 1.2
        arms = {sd: arm_fk((0.14, (0.55 if sd == "L" else -0.35) * (1 - u) * 0.4 + (-0.45 if sd == "L" else 0.55) * k, -0.95), elbow=18 + 52 * k, thumb="neutral", sides=sd, curl=0.4)[sd] for sd in "LR"}
    return c.stand(legs, pz=pz, px=px, py=py, pel=(lean, 0, 0), hold=h, arms=arms, balance=None, reach=False, planted=["R"] if busy else ["L", "R"], neck=(-0.6 * lean, 0, 0),
                   equip=[E("plyo_box", (0.0, edge + 0.21, 0), eid="box", size=(0.6, 0.42, bh))])


# ================================================================== on the dome
@x("balance-trainer-suspension-front-to-back-lunge")
def dome_front_back(c, t, L, row):
    """Holding the straps on top of the dome: the right foot steps forward down to the floor into a lunge, back up on to the dome, back down behind
    it into a reverse lunge and up again; the left foot stays on the dome (cycle, side view)."""
    from .tpl_x61 import on_straps
    S, z = c.S, c.pz
    t = t % 1.0
    w = 0.075 * S
    top, fr_, bk = np.array([w, 0.0, DOME]), np.array([w, 0.66 * S, 0.0]), np.array([w, -0.62 * S, 0.0])

    def way(q, to):                                                      # from the top of the dome over its rim to the floor
        h = _pch(q, [(0.0, 0.0), (0.30, 0.22), (0.66, 0.84), (1.0, 1.0)])
        v = _pch(q, [(0.0, 0.0), (0.28, -0.42), (0.66, 0.22), (1.0, 1.0)])
        return np.array([w, top[1] + (to[1] - top[1]) * h, DOME * (1 - v)])
    f = _pch(t, [(0.0, 0.0), (0.015, 0.0), (0.215, 1.0), (0.285, 1.0), (0.485, 0.0), (0.515, 0.0), (0.715, 1.0), (0.785, 1.0), (0.985, 0.0), (1.0, 0.0)])
    go = fr_ if t < 0.5 else bk
    p = way(f, go)
    low = _pch(t, [(0.0, 0.0), (0.10, 0.12), (0.25, 1.0), (0.40, 0.12), (0.5, 0.0), (0.60, 0.12), (0.75, 1.0), (0.90, 0.12), (1.0, 0.0)])
    m = 1.0 if t < 0.5 else -1.0
    hR = (_pch(f, [(0.0, 0.0), (0.35, 16.0), (0.75, 0.0), (1.0, 0.0)]) if m > 0 else _pch(f, [(0.0, 0.0), (0.35, 26.0), (0.80, 48.0), (1.0, 56.0)]))
    legs = {"L": c.foot(-w, 0.0, 6, 34.0 * low if m > 0 else 0.0, z=DOME), "R": c.foot(p[0], p[1], 6, hR, z=p[2])}
    if 0.0 < f < 1.0:
        legs["R"]["surf"] = 0.0
    pz = z * (0.985 - 0.375 * low) + DOME * (1.0 - 0.38 * low)
    fr = c.stand(legs, pz=pz, py=m * (0.27 if m > 0 else 0.20) * S * low + 0.0, px=-0.35 * w * (1 - low), pel=(4 + 6 * low, 0, 0), balance=None, reach=False, planted=["L"] + (["R"] if f in (0.0, 1.0) else []), equip=[E("bosu", (0, 0.05, 0), eid="bosu")])
    return on_straps(c, fr, reach=0.86, anchor=np.array([0.0, 1.75 * S, 2.45]))


@x("balance-trainer-single-leg-glute-drop")
def dome_glute_drop(c, t, L, row):
    """Standing on the right foot on the middle of the dome, the left leg held in front clear of it: the hips sit back and a little down and come
    up again; the arms reach forward for balance."""
    k = L(0.0, 1.0)
    a = math.radians(38.0 + 20.0 * k)
    kn = 16.0 + 6.0 * k
    leg = dict(thigh=np.array([-0.05, math.sin(a), -math.cos(a)]), knee=kn, kbend=np.array([0.0, -math.cos(a), -math.sin(a)]), fdir=np.array([0.0, 0.55, 0.85]))
    arms = arm_fk((0.22, 0.55 + 0.40 * k, -0.55 + 0.30 * k), elbow=26 - 8 * k, thumb="up", curl=0.2)
    return c.stand({"R": c.foot(0.02, 0.0, 6, 0, z=DOME), "L": leg}, pz=c.pz * (0.980 - 0.205 * k) + DOME, pel=(5 + 25 * k, 0, 0), neck=(-3 - 13 * k, 0, 0), arms=arms, balance="com", planted=["R"], equip=[E("bosu", (0, 0.05, 0), eid="bosu")])


@x("balance-trainer-wide-push-up")
def dome_wide_push_up(c, t, L, row):
    """The dome up, a hand on each side of it with the palms on the slope: the chest lowers close to the dome and presses up."""
    R_, h = (0.31 ** 2 + DOME ** 2) / (2 * DOME), 0.232
    zs = math.sqrt(R_ ** 2 - h ** 2) - (R_ - DOME)
    sl = math.asin(h / R_)

    def palm(D, Hp, c_, sd):
        return np.array([SIDES[sd] * h, 0.0, zs + 0.006])
    arms = arm_ik(palm, (-math.cos(sl), 0.10, math.sin(sl)), (0.55, -1.0, 0.25), curl=0.10, key="palm", fing=(0.05, 1, 0))
    return fam.plank(c, down=L(0, 0.72), hand_w=2 * h, hands_h=zs, feet_w=0.24 * c.S, arms_over=arms, hands_on=True, neck=(-10, 0, 0), equip=[E("mat", (0, -0.4, 0), eid="mat"), E("bosu", (0, 0.0, 0), eid="bosu")])


@x("2-box-depth-jump")
def two_box(c, t, L, row):
    """Standing on the first box: one foot steps off, a drop on to the balls of both feet and at once a jump on to the second box; standing tall,
    then down and back up on to the first one (cycle)."""
    S, z = c.S, c.pz
    t = t % 1.0
    bh, d, w = 0.38 * S, 0.62 * S, c.hw * 0.62
    P = lambda y, h, o=0.0: (0.0, y + o, h)
    segs, start, heels = {}, {}, {}
    for sd in "LR":
        s = SIDES[sd]
        fl, a1, a2 = np.array([s * w, 0.0, 0.0]), np.array([s * w, -d, bh]), np.array([s * w, d, bh])
        a = 0.040 if sd == "R" else 0.085
        u, v = ((0.505, 0.605), (0.715, 0.820)) if sd == "R" else ((0.590, 0.690), (0.810, 0.915))
        start[sd] = a1
        segs[sd] = [(a, 0.180, fl, 0.030 * S), (0.250, 0.355, a2, 0.110 * S), (u[0], u[1], fl, 0.045 * S), (v[0], v[1], a1, 0.060 * S)]
        heels[sd] = [(0.0, 0.0), (a, 4.0), (0.170, 34.0), (0.212, 12.0), (0.250, 54.0), (0.302, 32.0), (0.355, 8.0), (0.40, 0.0), (u[0], 0.0), (u[0] + 0.03, 30.0), (u[1], 26.0), (u[1] + 0.03, 0.0), (v[0], 4.0), (v[0] + 0.05, 14.0), (v[1], 6.0), (0.95, 0.0), (1.0, 0.0)]
    body = [(0.0, P(-d, 0.985 * z + bh)), (0.05, P(-0.98 * d, 0.975 * z + bh)), (0.115, P(-0.60 * d, 0.95 * z + 0.72 * bh)), (0.180, P(-0.08 * d, 0.87 * z)), (0.214, P(0.0, 0.755 * z, -0.03)), (0.253, P(0.07 * d, 1.02 * z)), (0.303, P(0.52 * d, 1.0 * z + 0.80 * bh)), (0.355, P(0.97 * d, 0.77 * z + bh, -0.04 * S)),
            (0.395, P(d, 0.69 * z + bh, -0.045 * S)), (0.480, P(d, 0.985 * z + bh)), (0.525, P(0.97 * d, 0.965 * z + bh)), (0.565, P(0.66 * d, 0.90 * z + 0.62 * bh)), (0.610, P(0.24 * d, 0.945 * z)), (0.700, P(0.0, 0.970 * z)), (0.770, P(-0.16 * d, 0.955 * z)), (0.850, P(-0.68 * d, 0.90 * z + 0.62 * bh)), (0.925, P(-0.98 * d, 0.97 * z + bh)), (1.0, P(-d, 0.985 * z + bh))]
    lean = [(0.0, 3.0), (0.08, 5.0), (0.180, 16.0), (0.216, 27.0), (0.256, 10.0), (0.303, 14.0), (0.355, 32.0), (0.395, 36.0), (0.480, 3.0), (0.610, 13.0), (0.700, 5.0), (0.820, 12.0), (0.925, 6.0), (1.0, 3.0)]
    arm = [(0.0, HANG), (0.09, HANG), (0.196, DRAWN), (0.256, (0.15, 0.87, -0.50, 22.0)), (0.310, FWD), (0.395, REACH), (0.480, HANG), (0.70, HANG), (0.85, (0.14, 0.20, -0.98, 20.0)), (1.0, HANG)]
    return _sequence(c, t, start, segs, body, lean, heels, arm, [E("plyo_box", (0, y_, 0), eid=f"box{i}", size=(0.6, 0.5, bh)) for i, y_ in enumerate((-d - 0.02, d + 0.04))])


@x("lateral-step-up-with-knee-drive")
def lateral_step_up_drive(c, t, L, row):
    """Beside the box with the right foot whole on it: the right leg stands the body up over the box, the left foot rises clear of the edge and the
    knee drives on up in front to hip height; the same way down."""
    S = c.S
    u = min(1.0, max(0.0, L(0.0, 1.0)))
    bh, xr = 0.40 * S, 0.46 * S
    x0 = xr - 0.17 * S - 0.17 * S                                        # the left foot on the floor, clear of the side of the box
    legs = {"R": c.foot(xr, 0.0, 6, 0, z=bh)}
    pz = _pch(u, [(0.0, 0.945 * c.pz), (0.16, 0.955 * c.pz), (0.55, 0.965 * c.pz + 0.62 * bh), (0.90, 0.985 * c.pz + bh), (1.0, 0.988 * c.pz + bh)])
    px = _pch(u, [(0.0, x0 + 0.40 * (xr - x0)), (0.20, x0 + 0.66 * (xr - x0)), (0.60, xr - 0.05 * S), (1.0, xr - 0.035 * S)])
    lean = _pch(u, [(0.0, 16.0), (0.25, 22.0), (0.65, 10.0), (1.0, 2.0)])
    stand = u <= 0.18
    heel = 48.0 * _ez(0.0, 0.18, u)
    legs["L"] = c.foot(x0, -0.02 * S, 6, heel)
    arms = {sd: arm_fk((0.14, (-0.55 if sd == "L" else 0.60) * _ez(0.15, 1.0, u) + (0.25 if sd == "L" else -0.20) * (1 - u), -0.90), elbow=30 + 52 * u, thumb="neutral", sides=sd, curl=0.45)[sd] for sd in "LR"}
    fr = c.stand(legs, pz=pz, px=px, py=-0.01, pel=(lean, 0, 0), neck=(-0.6 * lean, 0, 0), arms=arms, balance=None, reach=False, planted=["L", "R"] if stand else ["R"], equip=[E("plyo_box", (xr + 0.02, 0.0, 0), eid="box", size=(0.40, 0.50, bh))])
    if not stand:
        q = (u - 0.18) / 0.82
        b0 = fr.build

        def fk(v):
            th, kn = _pch(v, [(0.0, (-4.0, 22.0)), (0.30, (12.0, 74.0)), (0.62, (52.0, 104.0)), (1.0, (90.0, 98.0))])
            a = math.radians(float(th))
            sh = a - math.radians(float(kn))
            return dict(thigh=np.array([-0.04 - 0.16 * (1 - v), math.sin(a), -math.cos(a)]), knee=float(kn), kbend=np.array([0.0, -math.cos(a), -math.sin(a)]), fdir=np.array([0.0, math.cos(sh - 0.05), math.sin(sh - 0.05)]))

        def build():
            spec, eq, ex = b0()
            D, Hp = c.torso(spec)
            spec["leg"]["L"] = fam.leave_floor(c, D, Hp, spec["leg"]["L"], "L", fk, q, 0.42)
            return spec, eq, ex
        fr.build = build
    return fr


# ================================================================== machines where the body has to touch the right places
@x("back-extension", "45-degree-glute-hyperextension")
def back_extension(c, t, L, row):
    """On the 45-degree bench: the top edge of the pad just under the hip bones, the ankles under the rollers, legs straight along the frame; the
    trunk hinges down over the pad and comes up until head, hips and heels are in one line (for the glutes: toes out, chin in, back a little round)."""
    glute = row["key"].startswith("45")
    k = L(0.0, 1.0)                                                      # 0 hanging, 1 in line
    r, S = c.r, c.S
    h0 = 0.80
    d, n = np.array([0.0, 0.70711, 0.70711]), np.array([0.0, -0.70711, 0.70711])
    th = (0.126 if c.g == "m" else 0.118) * S
    pad = np.array([0.0, 0.0, h0])
    H_ = pad + d * 0.185 * S + n * th                                    # the hip joints, a hand over the middle of the pad
    leg = (r.dims["R"]["T1"] + r.dims["R"]["T2"]) * 0.996
    down = leg - 0.185 * S                                               # from the middle of the pad to the ankles
    pitch = 114.0 + (45.0 - 114.0) * k
    rd = (20.0 - 8.0 * k) if glute else (13.0 * (1 - k) - 2.0 * k)
    hip = 0.5 * (r.joint("upperleg01.L") + r.joint("upperleg01.R"))
    P = H_ - body_rot(pitch, 0, 0) @ (hip - r.pc_rest)
    out = 0.34 if glute else 0.06
    legs = {}
    for sd in "LR":
        s = SIDES[sd]
        an = pad - d * down + n * th + X * s * 0.095 * S
        legs[sd] = dict(ankle=an, pole=-n * 0.6 + X * s * 0.05, fdir=unit(-n + X * s * out), fup=d)
    return c.stand(legs, pz=P[2], py=P[1], pel=(pitch, 0, 0), spine=(rd, 0, 0), neck=(-4 + (18 if glute else 0) - 6 * (1 - k), 0, 0), hold="cross", balance=None, reach=False, planted=(),
                   equip=[E("roman_chair", pad, eid="rc", leg=down, h=h0, thick=th)])


@x("rowing-machine")
def rowing(c, t, L, row):
    """One stroke: the legs drive first with straight arms, then the back opens, then the hands pull to the lower ribs; on the way back the arms go
    out first, the body leans over and the knees bend last.  The feet stay strapped on the plates (cycle)."""
    r, S = c.r, c.S
    t = t % 1.0
    leg = r.dims["R"]["T1"] + r.dims["R"]["T2"]
    pn, pu = np.array([0.0, -math.cos(math.radians(40)), math.sin(math.radians(40))]), np.array([0.0, math.sin(math.radians(40)), math.cos(math.radians(40))])
    foot = {sd: fam.sole_on(c, sd, np.array([SIDES[sd] * 0.12, 0.83, 0.31]) + pn * 0.015 + pu * 0.075, pn, pu) for sd in "LR"}      # flat on the foot plates
    ank = foot["R"]["ankle"] * [0, 1, 1]
    zh = 0.535
    dz = zh - ank[2]
    near, far = 0.50 * leg, 0.985 * leg
    e = _ez(0.02, 0.31, t) - _ez(0.62, 0.99, t)
    back = _ez(0.15, 0.40, t) - _ez(0.55, 0.74, t)
    pull = _ez(0.25, 0.43, t) - _ez(0.48, 0.60, t)
    d = near + (far - near) * e
    yh = ank[1] - math.sqrt(max(d * d - dz * dz, 0.01))
    pitch = 27.0 - 47.0 * back
    hip = 0.5 * (r.joint("upperleg01.L") + r.joint("upperleg01.R"))
    P = np.array([0.0, yh, zh]) - body_rot(pitch, 0, 0) @ (hip - r.pc_rest)
    a = 0.22
    out = np.array([0.0, 0.98 + a, 0.47])

    def hand(D, Hp, c_, sd):
        m = fam.sh_mid(D, Hp, c)
        aim = np.array([0.0, out[1], 0.63])
        w = aim - m
        long = c.out(abs(0.165 - 0.5 * c.sw), D[c.r.bi("spine01")].T @ unit(w))
        lng = min(float(np.linalg.norm(w)) - 0.10, long)
        long_ = m + unit(w) * lng
        ribs = c.lmk(D, Hp, "chest") - Z * 0.155 * S + Y * 0.055
        p = long_ * (1 - pull) + ribs * pull + X * SIDES[sd] * 0.165
        sh = fam.shoulder(D, Hp, c, sd)
        return sh + unit(p - sh) * min(float(np.linalg.norm(p - sh)), long + 0.02)
    arms = arm_ik(hand, (-1, 0, 0), (0.45, -0.55 * pull - 0.15, -1.0 + 0.35 * pull), curl=0.92, fing=(0, 1, 0.1), free=False)
    legs = {sd: dict(foot[sd], pole=np.array([SIDES[sd] * 0.12, 0.25, 1])) for sd in "LR"}
    seat = E("rower_seat", (0, yh - 0.02, 0.43), eid="rws", dyn=True)
    return c.stand(legs, pz=P[2], py=P[1], pel=(pitch, 0, 0), spine=(5.0 - 4.0 * back, 0, 0), neck=(-0.45 * pitch, 0, 0), arms=arms, balance=None, reach=False, planted=(),
                   equip=[E("rower_frame", (0, 0, 0), eid="rwf", dyn=True, ahead=a), seat, H("row_handle", "C", "bar", eid="rwh"), seg("rwchain", out + np.array([0, 0, 0.0]), "gripC", 0.005, "darksteel")],
                   settle=[("plane", np.array([0, yh - 0.02, 0.43]), Z, X, 0.15, Y, 0.15, -0.012)])


@x("box-shuffle")
def box_toe_tap(c, t, L, row):
    """Facing a low box, the toes of one foot tap the top of its front edge; a quick skip changes the feet, as if running on the spot (cycle)."""
    from .tpl_x66 import _jumps, _turn
    S, w, z = c.S, c.hw * 0.62, c.pz
    h, ye = 0.24 * S, 0.215 * S                                          # height of the box, its front edge
    y = ye + 0.035 * S
    A = dict(fL=(-w, 0, 0), fR=(w * 0.85, y, h + 0.006), hL=11, hR=24, p=(-0.32 * w, 0.015), z=z * 0.96)
    B = dict(fL=(-w * 0.85, y, h + 0.006), fR=(w, 0, 0), hL=24, hR=11, p=(0.32 * w, 0.015), z=z * 0.96)
    a = (t % 1.0) * 4 % 2.0
    k = 0.5 - 0.5 * math.cos(math.pi * a)                                # 0: right foot on the box, 1: left foot
    arms = {sd: arm_fk(tuple(_turn((0.15, 0.40, -0.85), (0.15, -0.45, -0.85), k if sd == "L" else 1 - k)), elbow=85, thumb="neutral", curl=0.45, sides=sd)[sd] for sd in "LR"}
    return _jumps(c, t, [A, B, A, B], apex=0.02, t0=0.20, t1=0.88, lean=(6, 5), clear=0.05, arms=arms, edge="soft",
                  equip=[E("plyo_box", (0, ye + 0.21, 0), eid="box", size=(0.62, 0.42, h))])


@x("shoulder-dislocates")
def dislocates(c, t, L, row):
    """A light stick in a very wide overhand grip, the arms straight all the way: from the thighs up over the head, on behind the back down to the
    glutes, and the same way back (cycle)."""
    from .tpl_x54 import _stand
    k = _cyc(t, (0.0, 0.0), (0.46, 1.0), (0.54, 1.0), (1.0, 0.0))
    a = math.radians(14.0 + 308.0 * k)                                   # 0 hanging, 90 in front, 180 overhead, 270 behind at shoulder height
    top = max(0.0, 1.0 - abs(math.degrees(a) - 215.0) / 95.0)            # the hard part, just behind the head
    A = c.Lh * 0.998
    half = 0.19 * c.S + 0.70 * A                                         # the hands do not slide on the stick
    q = a - math.pi / 2

    def arm(sh, sd):
        w = min(0.95, max(0.45, (half - abs(float(sh[0]))) / A))
        h = math.sqrt(1.0 - w * w)
        d = np.array([SIDES[sd] * w, h * math.sin(a), -h * math.cos(a)])
        return dict(grip=sh + d * A, thumb=-X * SIDES[sd], fing=d, pole=np.array([SIDES[sd] * 0.35, 0.9 * math.sin(q), -0.9 * math.cos(q)]), curl=0.85)
    fr = _stand(c, t, L, arms={sd: (lambda D, Hp, c_, sd=sd: arm(fam.shoulder(D, Hp, c, sd), sd)) for sd in "LR"}, pel=(2.0 + 2.0 * top, 0, 0), spine=(4.0 * top, 0, 0),
                neck=(6.0 * top, 0, 0))
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        for _ in range(3):
            sh = {sd: _real_shoulder(c, spec, sd) for sd in "LR"}
            spec["arm"] = {sd: arm(sh[sd], sd) for sd in "LR"}
        end = lambda s: (lambda pts, D, Hp, cx: 0.5 * (np.asarray(pts["gripL"], float) + np.asarray(pts["gripR"], float))
                         + s * unit(np.asarray(pts["gripR"], float) - np.asarray(pts["gripL"], float)) * (half + 0.09))
        return spec, list(eq) + [seg("dowel", end(1.0), end(-1.0), 0.014, "pvc")], ex
    fr.build = build
    return fr


@x("wrist-roller")
def wrist_roller(c, t, L, row):
    """Arms straight out in front at shoulder height: the wrists turn one after the other and wind the cord on to the bar until the plate is close
    under it, a short stop, and the other way round the plate comes down again (cycle)."""
    from .tpl_x54 import _stand, _dowel
    s_ = _cyc(t, (0.0, 0.0), (0.44, 1.0), (0.52, 1.0), (0.96, 0.0), (1.0, 0.0))
    a = 2 * math.pi * 4.0 * s_

    def g(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, sd)
        v = np.array([-SIDES[sd] * 0.05, c.Lh * 0.950, -0.035])
        return sh + unit(v) * fam.long(c, D, v, 0.97)
    arms = arm_ik(g, lambda D, Hp, c_, sd: -SIDES[sd] * X, lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.4, -0.2, -1]), curl=0.88,
                  fing=lambda D, Hp, c_, sd: np.array([0, 1, 0.1 + 0.55 * math.cos(a + (0 if sd == "R" else math.pi))]), free=False)      # only the wrists work, the arms are still
    fr = _stand(c, t, L, arms=arms)
    drop = 0.62 - 0.44 * s_
    mid = lambda pts: 0.5 * (np.asarray(pts["gripL"], float) + np.asarray(pts["gripR"], float))
    low = lambda pts: mid(pts) - np.array([0, 0, drop])
    r = 0.017 + 0.010 * s_                                               # the cord on the bar
    return _with_eq(fr, lambda spec, eq, ex: [_dowel(da=0.05, db=0.05), seg("wound", lambda p, D, Hp, cx: mid(p) - X * 0.035, lambda p, D, Hp, cx: mid(p) + X * 0.035, r, "rope"),
                                              seg("cord", lambda p, D, Hp, cx: mid(p) + Y * r, lambda p, D, Hp, cx: low(p) + Y * r, 0.005, "rope"),
                                              seg("plate", lambda p, D, Hp, cx: low(p) + np.array([0, r - 0.013, -0.095]), lambda p, D, Hp, cx: low(p) + np.array([0, r + 0.013, -0.095]), 0.105, "rubber"),
                                              seg("hub", lambda p, D, Hp, cx: low(p) + np.array([0, r - 0.017, -0.095]), lambda p, D, Hp, cx: low(p) + np.array([0, r + 0.017, -0.095]), 0.026, "steel")])


@x("leg-press", "single-leg-leg-press", "leg-press-calf-raise")
def leg_press(c, t, L, row):
    """The 45-degree leg press: hips and back stay on the pads, the soles lie flat on the platform and the sled runs along its rails until the knees
    are bent to a right angle (never quite straight at the top).  One leg: the other foot stands on the step plate.  Calf raise: straight legs,
    only the balls of the feet on the lower edge of the platform."""
    S, r = c.S, c.r
    key = row["key"]
    one, calf = key.startswith("single"), key.endswith("calf-raise")
    lean, seat_h, tilt, drop = 52.0, 0.44, 35.0, 0.42
    gy = -0.17 if c.g == "m" else -0.225                                # the grips, where the hands reach them
    r45, u45 = np.array([0.0, math.sqrt(0.5), math.sqrt(0.5)]), np.array([0.0, -math.sqrt(0.5), math.sqrt(0.5)])
    ti, al = math.radians(tilt), math.radians(lean)
    n, f = np.array([0.0, -math.cos(ti), -math.sin(ti)]), np.array([0.0, -math.sin(ti), math.cos(ti)])      # off the platform, up along it
    q = r.foot_rest["R"]
    l, h = float(q["ball"][1] - q["ankle"][1]), float(q["ankle"][2]) + 0.003
    leg = r.dims["R"]["T1"] + r.dims["R"]["T2"]
    k = L(0.0, 1.0)
    w = 0.135 * S
    jn = np.array([0.0, -0.335, seat_h - 0.01])
    tr, nb = np.array([0.0, -math.sin(al), math.cos(al)]), np.array([0.0, math.cos(al), math.sin(al)])
    arms = arm_ik(lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.305, gy, seat_h + 0.03]), (0, 1, 0), (0.8, -0.6, 0.2), curl=0.88)
    legs = {sd: dict(thigh=np.array([SIDES[sd] * 0.1, 0.5, 0.8]), knee=60, kbend=np.array([0, 0.5, -0.8])) for sd in "LR"}
    fr = fam.seated(c, seat_h=seat_h, seat_y=-0.17, pitch=-lean, legs=legs, back=(jn + tr * 0.40, nb), arms=arms, equip=[], neck=(26, 0, 0), planted=())
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        H_ = 0.5 * (np.asarray(Hp[r.bi("upperleg01.L")], float) + np.asarray(Hp[r.bi("upperleg01.R")], float))
        low = H_ + np.array([0.0, 0.412, 0.472]) * leg / 0.87            # the ankles with the knees at a right angle
        P0 = low + f * (l - 0.055) - n * h                               # the middle of the platform there
        far = lambda A: float(np.linalg.norm((A - H_) * [0, 1, 1]))

        def along(at, reach):                                            # how far up the rails the ankles are `reach` from the hips
            a, b = 0.0, 0.9
            for _ in range(30):
                m = 0.5 * (a + b)
                a, b = (m, b) if far(at(m)) < reach else (a, m)
            return 0.5 * (a + b)
        if calf:
            th = math.radians(-17.0 + 51.0 * k)                          # heels sunk ... heels lifted
            fs, ns = f * math.cos(th) - n * math.sin(th), n * math.cos(th) + f * math.sin(th)
            edge = -0.275 + 0.042                                        # the balls of the feet on the platform
            at = lambda d: P0 + r45 * d + f * edge - fs * l + ns * h
            d = along(at, 0.985 * leg)
            for sd in "LR":
                spec["leg"][sd] = dict(ankle=at(d) + X * SIDES[sd] * 0.11 * S, fdir=fs, fup=ns, pole=np.array([SIDES[sd] * 0.12, -0.2, 1.0]))
        else:
            d = (1.0 - k) * along(lambda m: low + r45 * m, 0.965 * leg)
            for sd in "LR":
                x_ = SIDES[sd] * w if not one else 0.045
                spec["leg"][sd] = dict(fam.sole_on(c, sd, P0 + r45 * d + f * 0.055 + X * x_, n, f, turn=8), pole=np.array([SIDES[sd] * (0.22 if not one else 0.10), -0.2, 1.0]))
            if one:
                spec["leg"]["L"] = dict(fam.sole_on(c, "L", np.array([-0.20, 0.40, 0.082]), Z, Y, turn=8), pole=np.array([-0.15, 0.6, 1.0]))
        P = P0 + r45 * d
        rail = float(P0 @ u45) - drop
        eq = list(eq) + [E("leg_press", (0, 0, 0), eid="lp", rail=round(rail, 3), seat_h=seat_h, lean=lean, grip=gy), E("leg_press_sled", P, eid="sled", dyn=True, tilt=tilt, drop=drop)]
        return spec, eq, ex
    fr.build = build
    fr.planted = []
    return fr


@x("recumbent-bike")
def recumbent_bike(c, t, L, row):
    """Leaned back against the backrest, hands on the side grips, pedalling in front (cycle)."""
    lean = 24.0
    leg = c.r.dims["R"]["T1"] + c.r.dims["R"]["T2"]
    crank = np.array([0, -0.405 + 0.955 * leg, 0.45])                    # so that the knee stays a little bent at the far end
    a, al = 2 * math.pi * t, math.radians(lean)
    legs = {}
    for sd, ph in (("R", a), ("L", a + math.pi)):
        p = crank + np.array([SIDES[sd] * 0.13, 0.155 * math.cos(ph), 0.155 * math.sin(ph)])
        legs[sd] = dict(ankle=p + np.array([0, -0.09, 0.05]), fdir=np.array([0, 0.3, 1.0]), fup=np.array([0, -1, 0.3]), pole=np.array([SIDES[sd] * 0.1, 0.3, 1.0]))
    arms = arm_ik(lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.3, -0.2, 0.6]), (0, 1, 0), (0.6, -0.6, 0.2), curl=0.9)
    back = np.array([0.0, -0.47, 0.85])
    n = np.array([0.0, math.cos(al), math.sin(al)])
    eq = [E("recumbent", (0, 0, 0), eid="rb", lean=lean, back=(float(back[1]), float(back[2])), crank=round(float(crank[1]), 3))]
    for sd, s in SIDES.items():
        eq += [seg(f"crank{sd}", crank + X * s * 0.045, legs[sd]["ankle"] - np.array([s * 0.055, -0.09, 0.05]), 0.014, "steel"),
               E("pedal", legs[sd]["ankle"] - np.array([0, -0.095, 0.05]), fam.rx(72), eid=f"ped{sd}")]
    return c.stand(legs, pz=0.66, py=-0.27, pel=(-lean, 0, 0), spine=(4, 0, 0), neck=(14, 0, 0), arms=arms, balance=None, reach=False, planted=(), equip=eq,
                   settle=[("plane", np.array([0, -0.25, 0.56]), Z, X, 0.15, Y, 0.16, PAD_SINK, "pelvis"),
                           ("plane", back, n, X, 0.18, unit(np.cross(X, n)), 0.28, PAD_SINK)])


@x("glute-kickback-machine")
def kickback_machine(c, t, L, row):
    """Chest on the pad, hands on the grips, the left foot on the plate: the right leg swings from the hip, the roller of the machine's arm behind
    its ankle, back and up until the thigh is in line with the body."""
    S, r = c.S, c.r
    k = L(0.0, 1.0)
    lean = 46.0
    a = math.radians(-16.0 + 60.0 * k)                                   # the thigh: 0 hanging, forward negative
    th, kb = np.array([0.03, -math.sin(a), -math.cos(a)]), np.array([0.0, -math.cos(a), math.sin(a)])
    knee = 30.0 - 10.0 * k
    col = 0.62 * S + 0.02
    up = 0.072                                                           # the foot plate
    legs = {"L": c.foot(-c.hw * 0.62, -0.02, 6, 0, z=up), "R": dict(thigh=th, knee=knee, kbend=kb, **fam.foot_of(th, kb, knee, 6))}
    legs["L"]["surf"] = up
    arms = arm_ik(lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.20, col - 0.085, 1.13]), (0, -0.3, 1), (0.75, -0.65, -0.6), curl=0.9)
    fr = c.stand(legs, pz=c.pz * 0.945 + up, py=-0.07 * S, pel=(lean, 0, 0), spine=(-3, 0, 0), neck=(-24, 0, 0), arms=arms, balance=None, reach=False, planted=("L",))
    b0 = fr.build
    bone, pt = c.lm["chest"]
    J = lambda Hp, n: np.asarray(Hp[r.bi(n)], float)

    def roller(Hp):
        A, K, H_ = J(Hp, "foot.R"), J(Hp, "lowerleg01.R"), J(Hp, "upperleg01.R")
        u = unit(K - A)
        b = np.array([0.0, -u[2], u[1]])                                 # behind the shin
        b = b if float(b @ kb) > 0 else -b
        return A + u * 0.085 * S + b * (0.050 * S + 0.045), H_

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        H_ = J(Hp, "upperleg01.R")
        px = 0.30
        q = lambda pts, D, Hp, cx: roller(Hp)[0]
        out = [E("kick_base", (0, 0, 0), eid="kb", col=round(col, 3), piv_x=px + 0.03, piv=(round(float(H_[1]), 3), round(float(H_[2]), 3))),
               dict(kind="chest_pad", M=np.eye(4), id="cpad", shape=dict(h=0.34), bone=bone, bone_pt=pt + np.array([0, 0.006, -0.05])),
               seg("cstem", lambda pts, D, Hp, cx: c.lmk(D, Hp, "chest") + D[r.bi(bone)] @ np.array([0, 0.075, -0.06]), np.array([0, col, 0.92]), 0.030, "frame"),
               seg("arm", lambda pts, D, Hp, cx: np.array([px, *roller(Hp)[1][1:]]), lambda pts, D, Hp, cx: np.array([px, *roller(Hp)[0][1:]]), 0.022, "frame"),
               seg("axle", lambda pts, D, Hp, cx: np.array([px, *roller(Hp)[0][1:]]), lambda pts, D, Hp, cx: q(pts, D, Hp, cx) - X * 0.09, 0.013, "steel"),
               seg("roll", lambda pts, D, Hp, cx: q(pts, D, Hp, cx) + X * 0.10, lambda pts, D, Hp, cx: q(pts, D, Hp, cx) - X * 0.09, 0.045, "pad")]
        return spec, list(eq) + out, ex
    fr.build = build
    return fr


@x("stair-climber")
def stair_climber(c, t, L, row):
    """On the stair climber, hands light on the rails: the steps run down and back, each foot rides down on its step while the other one climbs
    over it on to the next but one (cycle)."""
    t = t % 1.0
    w = c.hw * 0.52
    at = lambda s: np.array([-0.40 + 0.20 * s, 0.17 + 0.20 * s])          # middle of the top of step s (y, height)
    off = -0.035                                                         # the ball of the foot on it

    def foot(sd):
        q = (t - (0.0 if sd == "R" else 0.5)) % 1.0
        s = SIDES[sd] * w
        if q <= 0.5:                                                     # riding down from step 2 to step 1
            y, z = at(2.0 - 2.0 * q)
            return np.array([s, y + off, z]), 1.0, z, 0.0
        u = (q - 0.5) / 0.5
        a, b = at(1.0 - 0.0 * u), at(2.0)
        go = _pch(u, [(0.0, 0.0), (0.18, -0.10), (0.42, 0.05), (0.70, 0.62), (1.0, 1.0)])
        up = _pch(u, [(0.0, -0.10), (0.10, 0.06), (0.50, 1.38), (0.70, 1.62), (1.0, 1.0)])
        up = up if u > 0.0 else 0.0
        y, z = a[0] + (b[0] - a[0]) * go, a[1] + (b[1] - a[1]) * up
        return np.array([s, y + off, z]), 0.0, 0.0, _pch(u, [(0.0, 8.0), (0.12, 34.0), (0.50, 18.0), (0.85, 2.0), (1.0, 0.0)])
    kv = {}
    for sd in "LR":
        kv["f" + sd], kv["g" + sd], kv["s" + sd], kv["h" + sd] = foot(sd)
    y1, z1 = at(1.0)
    kv.update(pz=c.pz * 0.955 + z1 + 0.018 * math.cos(4 * math.pi * t), py=y1 + 0.075, px=0.020 * math.cos(2 * math.pi * (t - 0.22)), pitch=9.0, neck=-6.0, ua=(0.1, 0.1, -1), el=20)
    rail = round(kv["pz"] - 0.018 * math.cos(4 * math.pi * t) - 0.02 * c.S, 3)       # at the hips of somebody who stands on the second step
    arms = arm_ik(lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.36, 0.12, rail + 0.004]), (0, 1, 0), (0.7, -0.8, -0.3), curl=0.86, fing=(0.15, 0.2, -1))
    eq = [E("stair_frame", (0, 0, 0), eid="sc", rail=rail)]
    ph = (2.0 * t) % 1.0
    for i in range(6):
        y, z = at(i - ph)
        if z > 0.075:
            eq.append(E("tread", (0, float(y), float(z)), eid=f"tread{i}", dyn=False))
    return keyed_stand(c, kv, arms=arms, equip=eq)


@x("zottman-curl")
def zottman(c, t, L, row):
    """Both dumbbells up with the palms up; at the top the wrists turn over, palms down on the slow way back, and they turn again at the bottom
    (cycle)."""
    from .tpl_x54 import _stand
    e = float(_cyc(t, (0.0, 0.0), (0.30, 1.0), (0.44, 1.0), (0.86, 0.0), (1.0, 0.0)))
    w = math.radians(170.0 * float(_cyc(t, (0.0, 0.0), (0.29, 0.0), (0.45, 1.0), (0.86, 1.0), (1.0, 0.0))))
    fr = _stand(c, t, L, pel=(2, 0, 0), equip=[H("dumbbell", "L"), H("dumbbell", "R")])
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        R0 = D[c.r.bi("spine01")]
        a = math.radians(9.0 + 119.0 * e)
        spec["arm"] = {}
        for sd in "LR":
            s = SIDES[sd]
            u0 = unit(R0 @ np.array([s * 0.10, 0.05 + 0.10 * e, -1.0]))
            n = unit(R0 @ np.array([s * 0.05, 1.0, 0.0]))
            n = unit(n - u0 * float(n @ u0))
            f = unit(u0 * math.cos(a) + n * math.sin(a))                 # the forearm
            out = R0 @ X * s
            out = unit(out - f * float(out @ f))                         # the thumb with the palm up
            fore = unit(-u0 * math.sin(a) + n * math.cos(a))             # over the forearm: that is the way the thumb goes round
            th = unit(out * math.cos(w) + fore * math.sin(w))
            spec["arm"][sd] = _forearm(u0, f, thumb=th, curl=0.88)
        return spec, eq, ex
    fr.build = build
    return fr


# ================================================================== a ball from the hands to the feet
@x("stability-ball-v-pass")
def ball_v_pass(c, t, L, row):
    """On the back, the ball in both hands on the floor behind the head: arms and legs rise together into a V, the ball goes between the
    ankles, and the legs lower with it while the arms go back overhead (the next rep brings it back the same way)."""
    t = min(max(t, 0.0), 1.0)
    S, r = c.S, 0.235 * c.S
    k = math.sin(math.pi * t) ** 1.15
    own = t < 0.5                                                        # the ball is in the hands
    sp = _ez(0.10, 0.42, t)                                              # the legs open for the ball and hold it from then on
    leg_ = c.r.dims["R"]["T1"] + c.r.dims["R"]["T2"]
    a = math.radians((3.0 + 14.5 * _ez(0.5, 1.0, t)) * (1 - k) + 63.0 * k)
    hipx = 0.5 * c.r.hip_w
    side = (0.055 * (1 - sp) + (r * 0.985 + 0.046 - hipx) / leg_ * sp)
    th = unit(np.array([side, math.cos(a), math.sin(a)]))
    legs = legs_fk(tuple(th), knee=3, kbend=(0, 0, -1), fdir=(0, 0.35 - 1.0 * math.sin(a), 0.35 + 1.0 * math.cos(a)))

    def feet(D, Hp):                                                     # middle of the ball between the ankles
        hip = 0.5 * (c.J(D, Hp, "upperleg01.L") + c.J(D, Hp, "upperleg01.R"))
        return hip + np.array([0.0, th[1], th[2]]) * (leg_ - 0.035)

    grip = lambda q: 0.80 + (1.12 - 0.80) * _ez(0.45, 0.95, q)           # how far the hands are on the near side of the ball

    def way(D, Hp):                                                      # middle of the ball on its way in the hands
        sh = fam.sh_mid(D, Hp, c)
        P = feet(D, Hp)
        far = fam.long(c, D, np.array([0.0, -1.0, 0.1]) * (1 - k) + np.array([0.0, 0.2, 1.0]) * k, 0.975, "palm")      # (over the head the shoulders go with the arms)
        r1 = math.sqrt(max(far ** 2 - (r * math.cos(grip(k)) - 0.5 * c.sw) ** 2, 0.01)) + r * math.sin(grip(k)) * (1.0 - _ez(0.45, 0.95, k))
        lo = math.asin(max(-1.0, min(1.0, (r - sh[2]) / r1)))            # on the floor behind the head
        d = P - sh
        a0, a1 = math.pi - lo, math.atan2(d[2], d[1])
        q = k if own else k
        an = a0 + (a1 - a0) * q
        R1 = r1 + (float(np.linalg.norm(d[1:])) - r1) * _ez(0.55, 1.0, q)
        return sh + np.array([0.0, math.cos(an), math.sin(an)]) * R1, sh

    def hand(D, Hp, sd):
        m, sh = way(D, Hp)
        back = unit(sh - m)
        w = grip(k)
        h = unit(np.array([math.cos(w), 0.0, 0.0]) + back * math.sin(w))
        wide = r if own else r * (0.60 + 0.40 * _ez(0.62, 1.0, k))
        p = m + h * (wide + 0.004)
        y = unit(m - sh)
        y = unit(y - h * float(y @ h))
        tt = np.cross(y, -h)
        if sd == "L":
            p, y, tt = (q * np.array([-1.0, 1, 1]) for q in (p, y, tt))
        return p, y, tt
    arms = arm_ik(lambda D, Hp, c_, sd: hand(D, Hp, sd)[0], lambda D, Hp, c_, sd: hand(D, Hp, sd)[2], lambda D, Hp, c_, sd: np.array([SIDES[sd] * 1.0, 0.0, -0.35]),
                  key="palm", curl=0.12, fing=lambda D, Hp, c_, sd: hand(D, Hp, sd)[1])
    ball = lambda D, Hp, c_, ex: E("stability_ball", (way(D, Hp)[0] if own else feet(D, Hp)) - np.array([0, 0, r * 0.95]), eid="sb", dyn=True, r=r)
    return supine_legs(c, legs, arms=arms, pitch=-90 + 44 * k, spine=(34 * k, 0, 0), neck=(4 + 6 * k, 0, 0), equip=[ball])


# ================================================================== reverse lunges on the straps with the knee up
@x("suspension-balance-lunge", "suspension-reverse-lunge-to-knee-drive", "suspension-reverse-lunge-to-jump")
def strap_lunge(c, t, L, row):
    """Facing the anchor with the handles: up out of the reverse lunge over the front foot, the back knee rises to hip height, a moment of
    balance (or a jump off the front foot), and the same foot goes back into the lunge (cycle)."""
    from .tpl_x54 import _strap_arms, _handles
    S, w = c.S, c.hw * 0.5
    jump = "jump" in row["key"]
    calm = "balance" in row["key"]
    t = t % 1.0
    t0, t1, t2, t3 = (0.08, 0.46, 0.62, 0.94) if not jump else (0.08, 0.42, 0.62, 0.94)
    if calm:
        t0, t1, t2, t3 = 0.08, 0.42, 0.66, 0.95
    up = _ez(t0, t1, t) - _ez(t2, t3, t)                                 # the body: 0 in the lunge, 1 tall over the front foot
    v = 0.5 * _pch(t, [(0.0, 0.0), (t0, 0.0), (t1, 1.0), (t2, 1.0), (t3, 2.0), (1.0, 2.0)])      # the way of the back foot: off the floor, up, and down again
    f = min(1.0, max(0.0, (t - (t1 - 0.06)) / (t2 - t1 + 0.10))) if jump else 0.0
    fly = 0.16 * S * 4 * f * (1 - f)
    heel = 42.0 * (_ez(t1 - 0.14, t1 - 0.04, t) - _ez(t2 + 0.04, t2 + 0.12, t)) if jump else 0.0
    back = -0.72 * S
    pz = c.pz * (0.706 + 0.274 * up) + fly + c.ankle_rise(heel) * 0.8 * (1.0 if jump else 0.0)
    legs = {"L": c.foot(-w, 0.0, 6, heel, fly), "R": c.foot(w, back, 4, 68.0)}
    way = [(0.0, (-14.0, 78.0)), (0.22, (22.0, 98.0)), (0.5, (88.0, 94.0)), (0.80, (14.0, 72.0)), (1.0, (-14.0, 78.0))]

    def fk(q):
        a, kn = (float(z) for z in _pch(q, way))
        a = math.radians(a)
        th, kb = np.array([0.05, math.sin(a), -math.cos(a)]), np.array([0.0, -math.cos(a), -math.sin(a)])
        return dict(thigh=unit(th), knee=kn, kbend=kb, **fam.foot_of(th, kb, kn, point=14.0))
    fr = c.stand(legs, pz=pz, py=0.32 * back * (1 - up) + 0.01, px=-0.5 * w * up, pel=(8 - 5 * up, 0, 0), arms=_strap_arms(c, np.array([0.0, 1.35, 2.45])), balance=None, reach=False,
                 planted=("L",) if not (0.0 < f < 1.0) else (), equip=_handles(c, np.array([0.0, 1.35, 2.45])))
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        spec["leg"]["R"] = fam.swing(c, D, Hp, legs["R"], legs["R"], "R", fk, v, 0.20, 0.20)
        return spec, eq, ex
    fr.build = build
    return fr


# ================================================================== from the forearm plank down to the knees
@x("plank-surrender")
def plank_surrender(c, t, L, row):
    """Forearm plank: one knee goes down to the floor, then the other one; the first one presses back up, then the other, into the plank
    (cycle)."""
    t = t % 1.0
    k = {"R": _ez(0.05, 0.24, t) - _ez(0.52, 0.71, t), "L": _ez(0.24, 0.43, t) - _ez(0.72, 0.92, t)}
    m = 0.5 * (k["L"] + k["R"])
    kw = dict(elbows=True, feet_w=0.18 * c.S, hands_on=True)
    fr, low = fam.plank(c, equip=[E("mat", (0, -0.4, 0), eid="mat")], **kw), fam.plank(c, knees=True, **kw)
    a, c.adj = c.adj, np.zeros(3)
    s1 = low.build()[0]
    c.adj = a
    b0 = fr.build
    fr.cons = [q for q in fr.cons if q[0] != "reach_legs"]

    def build():
        spec, eq, ex = b0()
        spec["pelvis"] = np.asarray(spec["pelvis"], float) * (1 - m) + np.asarray(s1["pelvis"], float) * m
        spec["pel"] = tuple(np.asarray(spec["pel"], float) * (1 - m) + np.asarray(s1["pel"], float) * m)
        D, Hp = c.torso(spec)
        for sd in "LR":
            G = dict(spec["leg"][sd])
            H0 = c.J(D, Hp, f"upperleg01.{sd}")
            T1, T2 = c.r.dims[sd]["T1"], c.r.dims[sd]["T2"]

            def knee(dy):
                A = fam.planted_ankle(c, dict(G, ball=np.asarray(G["ball"], float) + Y * dy), sd)[0]
                v = A - H0
                n = min(float(np.linalg.norm(v)), (T1 + T2) * 0.9995)
                e = (T1 * T1 - T2 * T2 + n * n) / (2 * n)
                u = v / float(np.linalg.norm(v))
                dn = unit(-Z - u * float(-Z @ u))
                return float((H0 + u * e + dn * math.sqrt(max(T1 * T1 - e * e, 0.0)))[2])
            want = knee(0.0) * (1 - k[sd]) + 0.062 * k[sd]                # how high the knee is now
            lo, hi = 0.0, 0.16
            if want < knee(0.0) - 1e-4:
                for _ in range(24):
                    q = 0.5 * (lo + hi)
                    lo, hi = (q, hi) if knee(q) > want else (lo, q)
            G["ball"] = np.asarray(G["ball"], float) + Y * (0.5 * (lo + hi) if want < knee(0.0) - 1e-4 else 0.0)
            G["pole"] = np.array([0.0, 0.0, -1.0])
            spec["leg"][sd] = G
        return spec, eq, ex
    fr.build = build
    return fr


# ================================================================== a band over the back
@x("band-push-up")
def band_push_up(c, t, L, row):
    """A band across the upper back and over the outside of both shoulders, its ends pinned under the palms: a full push-up against it."""
    r = c.r
    if not hasattr(c, "_strap_pts"):
        v, J = r.verts, r.joint
        z = c.z_neck - 0.105 * c.S
        m = (np.abs(v[:, 2] - z) < 0.012) & (np.abs(np.abs(v[:, 0]) - 0.115 * c.S) < 0.016)
        blade = np.array([0.115 * c.S, float(v[m, 1].min()) - 0.013, z])
        out = {}
        for sd in "LR":
            j, d = J(f"upperarm01.{sd}"), unit(np.array([SIDES[sd] * 0.80, -0.62, 0.10]))
            near = np.linalg.norm(v - j, axis=1) < 0.085 * c.S
            q = v[near]
            out[sd] = q[int(np.argmax((q - j) @ d))] + d * 0.012
        j = J("upperarm01.R")
        q = v[np.linalg.norm(v - j, axis=1) < 0.10 * c.S] - j
        wide = max(float((q @ unit(np.array([math.cos(a), 0.0, math.sin(a)]))).max()) for a in (0.2, 0.5, 0.8))      # from the joint to the outside of the shoulder
        c._strap_pts = (blade, out, wide + 0.024)
    blade, out, wide = c._strap_pts
    fr = fam.plank(c, down=L(0.0, 1.0), equip=[E("mat", (0, -0.4, 0), eid="mat")], neck=(-10, 0, 0), hands_on=True)

    def band(spec, eq, ex):
        back = lambda sd: (lambda pts, D, Hp, cx: c.bp(D, Hp, "spine01", blade * np.array([SIDES[sd], 1, 1])))
        over = lambda sd: (lambda pts, D, Hp, cx: c.bp(D, Hp, f"upperarm01.{sd}", out[sd]))
        palm = lambda sd: (lambda pts, D, Hp, cx: np.asarray(pts["grip" + sd], float) + np.array([SIDES[sd] * 0.030, -0.01, -0.02]))
        s = []
        edge = lambda sd: (lambda pts, D, Hp, cx: np.asarray(Hp[r.bi(f"upperarm01.{sd}")], float) + np.array([SIDES[sd] * wide, -0.012, -0.004]))
        for sd in "LR":
            s += [seg(f"bandA{sd}", palm(sd), edge(sd), 0.009, "band"), seg(f"bandE{sd}", edge(sd), over(sd), 0.009, "band"), seg(f"bandB{sd}", over(sd), back(sd), 0.009, "band")]
        return s + [seg("bandC", back("L"), back("R"), 0.009, "band")]
    return _with_eq(fr, band)
