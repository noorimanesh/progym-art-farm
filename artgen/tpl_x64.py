"""6.0, third look, standing moves: the start, the end or the support of the steps (which leg carries the strap, a step up before
the lunge, a knee that rises, arms that hang with the weight ...).  Same register as tpl_x54."""
from .templates import E, H, seg, X, Y, Z, np, math, SIDES, REG
from .poses import SOLE, SKIN_FLOOR, body_rot
from .rig import unit
from . import fam, kit
from .fam import arm_fk, arm_ik, legs_fk, BENCH_H
from .tpl_v3 import keyed_stand, _interp, key_of, kv_over
from .tpl_x54 import _with_eq, _stand, _keys, _lunge_keys, _keyed_free, DOME
from .tpl_x54b import _seq_defaults, _seq_arms, _mirror_u
from .tpl_x61 import _ez, _cyc
from .tpl_x63 import x, _run, _swap_arms, _elbow_of, _knee
from .tpl_floor import MAT

DOWN = dict(ua=(0.12, 0.1, -1), el=14)


def _side_L(a, b):
    """A L function frozen at u."""
    return a


def _at(u):
    """The blend function of a template at a fixed place u (0 = start pose, 1 = end pose)."""
    def L(a, b):
        if isinstance(a, (tuple, list)):
            return tuple(np.asarray(a, float) * (1 - u) + np.asarray(b, float) * u)
        return a * (1 - u) + b * u
    return L


def _clasp(c, y=0.20, z=0.0):
    """Hands joined in front of the chest."""
    def tgt(D, Hp, c_, sd):
        return c.lmk(D, Hp, "chest") + D[c.r.bi("spine01")] @ np.array([SIDES[sd] * 0.018, y * c.S, z * c.S])
    return arm_ik(tgt, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ Z, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([SIDES[sd] * 1.0, -0.2, -0.75]), key="palm", curl=0.35,
                  fing=lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([-SIDES[sd] * 0.2, 1.0, 0.35]))


# ================================================================== jumps and skips
@x("box-drop")
def box_drop(c, t, L, row):
    """Standing on the box: one foot steps out, the body drops off without a jump and both feet land softly with bent knees; then a
    step back up (cycle)."""
    bh, by, w = 0.38 * c.S, -0.52 * c.S, c.hw * 0.6
    P0 = lambda k: c.pz * k
    top = dict(fL=(-w, by, bh), fR=(w, by, bh), sL=bh, sR=bh, pz=P0(0.975) + bh, py=by, pitch=3, **DOWN)
    K = _keys([(0.0, top), (0.12, dict(top, fR=(w, by + 0.42, bh * 0.92), gR=0, pz=P0(0.97) + bh, py=by + 0.06, pitch=2)),
               (0.24, dict(fL=(-w, by * 0.25, 0.20), fR=(w, 0.0, 0.16), gL=0, gR=0, hL=25, hR=25, pz=P0(0.98) + 0.17, py=by * 0.2, pitch=5, ua=(0.18, 0.25, -0.9), el=22)),
               (0.34, dict(fL=(-w, 0, 0), fR=(w, 0, 0), pz=P0(0.66), py=-0.05, pitch=36, ua=(0.15, 0.75, -0.45), el=22, neck=-18)),
               (0.50, dict(fL=(-w, 0, 0), fR=(w, 0, 0), pz=P0(0.68), py=-0.05, pitch=34, ua=(0.15, 0.7, -0.5), el=22, neck=-16)),
               (0.64, dict(fL=(-w, 0, 0), fR=(w, 0, 0), pz=P0(0.975), py=0.0, pitch=3, **DOWN)),
               (0.80, dict(fL=(-w, 0, 0), fR=(w, by, bh), gR=1, sR=bh, pz=P0(0.88) + bh * 0.55, py=by * 0.55, pitch=14, **DOWN)), (1.0, top)])
    kv = _interp(K, min(t, 0.9999))
    if 0.64 < t < 0.80:
        kv["fR"] = kv["fR"] + np.array([0, 0, 0.09 * math.sin(math.pi * (t - 0.64) / 0.16)])
        kv["gR"] = 0
    if t > 0.80:
        kv["fL"] = kv["fL"] + np.array([0, 0, 0.09 * math.sin(math.pi * (t - 0.80) / 0.20)])
        kv["gL"] = 0
    return keyed_stand(c, kv, equip=[E("plyo_box", (0, by - 0.02, 0), eid="box", size=(0.6, 0.5, bh))])


@x("broad-depth-jump")
def broad_depth(c, t, L, row):
    """A step off the box, a short landing on the balls of the feet and at once a long jump forward with an arm swing; then the
    walk back (cycle)."""
    bh, by, w, far = 0.38 * c.S, -0.62 * c.S, c.hw * 0.6, 1.05 * c.S
    P0 = lambda k: c.pz * k
    top = dict(fL=(-w, by, bh), fR=(w, by, bh), sL=bh, sR=bh, pz=P0(0.975) + bh, py=by, pitch=3, **DOWN)
    K = _keys([(0.0, top), (0.10, dict(top, fR=(w, by + 0.40, bh * 0.9), gR=0, py=by + 0.06)),
               (0.22, dict(fL=(-w, 0, 0), fR=(w, 0, 0), hL=12, hR=12, pz=P0(0.72), py=0.0, pitch=36, ua=(0.15, -0.55, -0.8), el=10, neck=-18)),
               (0.36, dict(fL=(-w, far * 0.45, 0.26), fR=(w, far * 0.45, 0.26), hL=35, hR=35, gL=0, gR=0, pz=P0(0.92) + 0.27, py=far * 0.42, pitch=16, ua=(0.12, 0.9, 0.55), el=12)),
               (0.50, dict(fL=(-w, far, 0), fR=(w, far, 0), pz=P0(0.64), py=far - 0.08, pitch=38, ua=(0.15, 0.85, -0.25), el=20, neck=-20)),
               (0.62, dict(fL=(-w, far, 0), fR=(w, far, 0), pz=P0(0.975), py=far, pitch=3, **DOWN)),
               (0.82, dict(fL=(-w, 0.0, 0), fR=(w, by * 0.35, 0.12), gR=0, pz=P0(0.96), py=0.05, pitch=2, **DOWN)), (1.0, top)])
    kv = _interp(K, min(t, 0.9999))
    if 0.62 < t < 0.82:
        s = math.sin(math.pi * (t - 0.62) / 0.20 * 2)
        kv["fL"] = kv["fL"] + np.array([0, 0, 0.08 * max(0, s)])
        kv["fR"] = kv["fR"] + np.array([0, 0, 0.08 * max(0, -s)])
        kv["gL"], kv["gR"] = float(s <= 0), float(s > 0)
    kv_over(c, kv, by - 0.27, by + 0.23, bh)
    return keyed_stand(c, kv, equip=[E("plyo_box", (0, by - 0.02, 0), eid="box", size=(0.6, 0.5, bh))])


@x("b-skip")
def b_skip(c, t, L, row):
    """The knee rises to hip height, the lower leg reaches forward and the foot claws back down under the body, then the other
    side with a small skip (cycle)."""
    def leg(p):
        p = p % 1.0
        th = float(_cyc(p, (0.0, 2.0), (0.22, 84.0), (0.34, 82.0), (0.50, 0.0), (0.75, -6.0), (1.0, 2.0)))
        kn = float(_cyc(p, (0.0, 26.0), (0.18, 96.0), (0.24, 92.0), (0.36, 14.0), (0.50, 10.0), (0.75, 10.0), (1.0, 26.0)))
        return th, kn
    hop = 0.045 * max(0.0, math.sin(4 * math.pi * (t - 0.02)))
    legs = {}
    for sd, o in (("R", 0.0), ("L", 0.5)):
        th, kn = leg(t + o)
        a = math.radians(th)
        if 0.48 <= (t + o) % 1.0 <= 0.985:      # standing leg
            legs[sd] = c.foot(SIDES[sd] * c.hw * 0.42, 0.0, 6, 22 * min(1.0, hop / 0.03))
            legs[sd]["ball"] = legs[sd]["ball"] + np.array([0, 0, hop])
        else:
            legs[sd] = dict(thigh=np.array([SIDES[sd] * 0.03, math.sin(a), -math.cos(a)]), knee=kn, kbend=np.array([0, -1, 0]), fdir=np.array([0, 0.75, 0.35]) if kn < 60 else np.array([0, 1.0, 0.0]))
    s = math.cos(2 * math.pi * t)
    arms = dict(arm_fk((0.12, 0.55 * -s, -1), elbow=88, thumb="neutral", bend=(0, 1, 0.3), curl=0.6, sides="R"), **arm_fk((0.12, 0.55 * s, -1), elbow=88, thumb="neutral", bend=(0, 1, 0.3), curl=0.6, sides="L"))
    return c.stand(legs, pz=c.pz * 0.985 + hop, py=0.0, pel=(3, 0, 0), arms=arms, balance=None, reach=False, planted=())


@x("shoulder-cars")
def shoulder_cars(c, t, L, row):
    """One straight arm draws the largest circle it can: forward, overhead, palm turning out, back and down (cycle)."""
    a = 2 * math.pi * t
    side = 0.10 + 0.34 * max(0.0, -math.sin(a)) ** 0.8           # behind the body the arm swings a little out
    d = np.array([side, math.sin(a), -math.cos(a)])
    w = 0.5 - 0.5 * math.cos(a)
    th = lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ unit(np.array([-0.35 + 0.35 * w + 0.9 * max(0.0, -math.sin(a)), math.cos(a), math.sin(a)]))
    R = arm_ik(lambda D, Hp, c_, sd: fam.shoulder(D, Hp, c, "R") + D[c.r.bi("spine01")] @ unit(d) * c.Lp * 0.965, th, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([1.0, -0.25, 0.0]), key="palm", curl=0.12,
               fing=lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ unit(d), sides="R")
    Lh = arm_fk((0.16, 0.04, -1), elbow=16, curl=0.95, sides="L")
    return _stand(c, t, L, arms=dict(R, **Lh))


@x("plyo-push-up")
def plyo_push(c, t, L, row):
    """Down until the elbows are at a right angle, then a push so hard that the palms leave the floor; a soft landing into the next
    rep (cycle)."""
    down = float(_cyc(t, (0.0, 0.12), (0.34, 0.88), (0.40, 0.88), (0.58, -0.02), (0.76, -0.02), (1.0, 0.12)))
    air = float(_cyc(t, (0.0, 0.0), (0.56, 0.0), (0.68, 1.0), (0.82, 0.0), (1.0, 0.0)))
    fr = fam.plank(c, down=max(0.0, down), hand_w=c.sw * 1.2, equip=[MAT(-0.4)], neck=(-8, 0, 0))
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        spec["pelvis"] = np.asarray(spec["pelvis"], float) + Z * 0.045 * air
        spec["pel"] = (spec["pel"][0] - 5.5 * air, spec["pel"][1], spec["pel"][2])
        D, Hp = c.torso(spec)
        for sd in "LR":
            A = dict(spec["arm"][sd])
            if "palm" in A and air > 1e-3:
                p = np.asarray(A["palm"], float)
                sh = fam.shoulder(D, Hp, c, sd)
                q = np.array([p[0], p[1], max(p[2], sh[2] - c.straight(k=0.955))])
                A["palm"] = q
                spec["arm"][sd] = A
        return spec, eq, ex
    fr.build = build
    return fr


# ================================================================== squats and holds
@x("balance-trainer-knee-up-squat")
def bt_knee_up_squat(c, t, L, row):
    """On the dome: a squat, and with every rise the weight shifts onto one leg while the other knee comes up (alternating)."""
    sd = row.get("_side", "R")
    k = L(0.0, 1.0)
    dn = 1.0 - k
    up = _ez(0.45, 1.0, k)
    s = SIDES[sd]
    w = c.hw * 0.62
    legs = {q: dict(c.foot(SIDES[q] * w, 0.0, 10), surf=DOME) for q in "LR"}
    for q in "LR":
        legs[q]["ball"] = legs[q]["ball"] + np.array([0, 0, DOME])
    if up > 1e-3:
        a = math.radians(84 * up)
        legs[sd] = dict(ankle=np.array([s * w, 0.0, DOME + 0.075]) * (1 - up) + np.array([s * 0.10, 0.36 * c.S, DOME + c.pz - 0.50 * c.S]) * up, fdir=unit(np.array([0, 1.0, -0.25 * up])), fup=unit(np.array([0, 0.25 * up, 1.0])), pole=np.array([s * 0.15, 1.0, 0.6]))
    arms = _clasp(c, 0.20)
    fr = c.stand(legs, pz=c.pz * (0.985 - 0.40 * dn) + DOME, px=-s * w * 0.8 * up, py=-0.02 - 0.05 * dn, pel=(3 + 34 * dn, 0, 0), neck=(-14 * dn, 0, 0), arms=arms, balance=None, reach=False, planted=(), equip=[E("bosu", (0, 0, 0), eid="bosu")])
    return fr


@x("deep-squat-hold")
def deep_hold(c, t, L, row):
    """Sitting as low as the heels allow, the elbows inside the knees press them gently apart, palms together."""
    k = L(0.0, 1.0)
    w = c.hw * (1.55 + 0.12 * k)

    def tgt(D, Hp, c_, sd):
        return c.lmk(D, Hp, "chest") + D[c.r.bi("spine01")] @ (np.array([SIDES[sd] * 0.016, 0.235, 0.0]) * c.S)
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([0.0, -1.0, 0.25]), lambda D, Hp, c_, sd: np.array([SIDES[sd] * 1.0, 0.25, -0.75]), key="palm", curl=0.05, fing=lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([0.0, 0.25, 1.0]))
    return c.stand(c.feet(w=w, toe=26), hk=0.425 - 0.012 * k, pel=(31, 0, 0), neck=(-16, 0, 0), arms=arms, balance="com")


@x("heel-elevated-goblet-squat")
def heel_goblet(c, t, L, row):
    """Heels on a plate, a dumbbell upright at the chest: straight down with the knees travelling past the toes."""
    k = L(0.0, 1.0)
    legs = c.feet(w=c.hw * 1.05, toe=8, heel=(14, 14))
    fr = c.stand(legs, hk=0.985 - 0.50 * k, pel=(3 + 17 * k, 0, 0), neck=(-6 * k, 0, 0), hold="goblet", balance="com")
    return _with_eq(fr, [E("plate_held", (SIDES[sd] * (c.hw * 1.05 + 0.005), -0.012 * c.S, 0.014), fam.rx(90), eid=f"plate{sd}", r=0.105, th=0.028) for sd in "LR"])


@x("box-front-squat")
def box_front(c, t, L, row):
    """A front squat onto a box: sit back and down until the hips rest lightly on it, elbows high."""
    k = L(0.0, 1.0)
    fr = _run("front_squat", c, t, L, row, name_en="Front Squat", equipment="barbell ; standing ; front rack")
    h = 0.42 * c.S
    fr.cons = list(fr.cons)
    return _with_eq(fr, [E("plyo_box", (0, -0.50 * c.S, 0), eid="box", size=(0.55, 0.42, h))])


@x("band-good-morning")
def band_gm(c, t, L, row):
    """The band from under both feet over the shoulders and round the back of the neck: the flat back hinges forward from the hips
    and stands up again."""
    k = L(0.0, 1.0)
    legs = c.feet(w=c.hw * 1.15, toe=8)

    def hand(D, Hp, c_, sd):
        return fam.shoulder(D, Hp, c, sd) + D[c.r.bi("spine01")] @ (np.array([-SIDES[sd] * 0.035, 0.145, -0.035]) * c.S)
    arms = arm_ik(hand, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([-SIDES[sd] * 0.3, 0.0, 1.0]), lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([SIDES[sd] * 0.5, 0.1, -1.0]), curl=0.9)
    fr = c.stand(legs, hk=0.985 - 0.09 * k, pel=(3 + 66 * k, 0, 0), neck=(-20 * k, 0, 0), arms=arms, balance="com")

    def over(sd, f, u, y):
        def g(p, D, Hp, cx):
            sh = fam.shoulder(D, Hp, c, sd)
            nk = c.J(D, Hp, "neck01")
            R0 = D[c.r.bi("spine01")]
            return sh * (1 - f) + nk * f + R0 @ (np.array([0.0, y, u]) * c.S)
        return g
    eq = []
    for sd in "LR":
        ft = np.asarray(legs[sd]["ball"], float) * np.array([1, 1, 0]) + np.array([0, -0.05, 0.012])
        eq += [seg(f"b{sd}1", ft, f"grip{sd}", 0.008, "band"), seg(f"b{sd}2", f"grip{sd}", over(sd, 0.40, 0.085, 0.035), 0.008, "band"), seg(f"b{sd}3", over(sd, 0.40, 0.085, 0.035), over(sd, 0.62, 0.060, -0.075), 0.008, "band")]
    eq.append(seg("bM", over("L", 0.62, 0.060, -0.075), over("R", 0.62, 0.060, -0.075), 0.008, "band"))
    return _with_eq(fr, eq)


@x("mini-band-squat", "mini-band-jump-squat", "mini-band-lunge", "banded-curtsy-lunge")
def mb_family(c, t, L, row):
    """The plain move with a mini band above the knees and the hands joined in front of the chest."""
    name, words = {"mini-band-squat": ("squat", "Squat"), "mini-band-jump-squat": ("jump_squat", "Jump Squat"), "mini-band-lunge": ("forward_lunge", "Bodyweight Lunge"), "banded-curtsy-lunge": ("curtsy_lunge", "Curtsy Lunge")}[row["key"]]
    fr = _run(name, c, t, L, row, name_en=words, equipment="standing")
    return _swap_arms(c, fr, _clasp(c, 0.19))


# ================================================================== calf raises
def _toes(c, w=None, heel=0.0, z=0.0, y=0.0, toe=6):
    legs = c.feet(w=w or c.hw * 0.9, toe=toe, y=y)
    for sd in legs:
        legs[sd]["heel"] = heel
        legs[sd]["ball"] = legs[sd]["ball"] + np.array([0, 0, z])
        legs[sd]["surf"] = z
    return legs


@x("deadlift-to-calf-raise")
def dl_calf(c, t, L, row):
    """The deadlift from the floor, then at the top up onto the toes; heels and bar go down again (cycle)."""
    up = float(_cyc(t, (0.0, 0.0), (0.34, 1.0), (0.66, 1.0), (1.0, 0.0)))
    h = 30 * float(_cyc(t, (0.0, 0.0), (0.34, 0.0), (0.46, 1.0), (0.54, 1.0), (0.66, 0.0), (1.0, 0.0)))
    fr = REG["deadlift"].fn(c, up, _at(up), dict(row, name_en="Deadlift", equipment="barbell ; standing ; pronated"))
    return _heels_up(c, fr, h)


def _heels_up(c, fr, h):
    """The same standing frame on the balls of the feet."""
    if h < 0.01:
        return fr
    b0 = fr.build
    dz = c.ankle_rise(h)

    def build():
        spec, eq, ex = b0()
        for sd in "LR":
            if "ball" in spec["leg"][sd]:
                spec["leg"][sd] = dict(spec["leg"][sd], heel=h)
        return spec, eq, ex
    fr.build = build
    fr.cons = [(k[0], k[1], k[2], k[3] + dz) if k[0] == "joint" and len(k) >= 4 and k[2] == 2 else k for k in fr.cons]
    return fr


@x("dumbbell-romanian-deadlift-to-calf-raise")
def rdl_calf(c, t, L, row):
    dn = float(_cyc(t, (0.0, 0.0), (0.30, 1.0), (0.60, 0.0), (1.0, 0.0)))
    h = 30 * float(_cyc(t, (0.0, 0.0), (0.58, 0.0), (0.74, 1.0), (0.84, 1.0), (1.0, 0.0)))
    fr = REG["romanian_deadlift"].fn(c, dn, _at(dn), dict(row, name_en="Dumbbell Romanian Deadlift", equipment="dumbbell pair ; standing ; pronated"))
    return _heels_up(c, fr, h)


@x("dumbbell-calf-raise-to-high-pull")
def calf_high_pull(c, t, L, row):
    """Up onto the toes while the dumbbells rise close to the body to chest height, elbows high and out."""
    k = L(0.0, 1.0)

    def tgt(D, Hp, c_, sd):
        R0 = D[c.r.bi("spine01")]
        s = SIDES[sd]
        sh = fam.shoulder(D, Hp, c, sd)
        a = sh + R0 @ unit(np.array([-s * 0.02, 0.17, -1.0])) * c.Lh * 0.985
        b = c.lmk(D, Hp, "chest") + R0 @ (np.array([s * 0.165, 0.075, 0.015]) * c.S)
        p = a + (b - a) * k
        return p + R0 @ Y * 0.03 * math.sin(math.pi * k)
    arms = arm_ik(tgt, (-1, 0, 0), lambda D, Hp, c_, sd: np.array([SIDES[sd] * 1.0, -0.25 + 0.15 * k, -0.5 + 1.0 * k]), curl=0.9, fing=(0, 0.08, -1))
    return c.stand(_toes(c, heel=28 * k), hk=0.985, pz=c._upright(_toes(c, heel=0.0), 0.985, (3, 0, 0), 0.0, ("L", "R")) + c.ankle_rise(28 * k), pel=(3, 0, 0), arms=arms, equip=[H("dumbbell", "L"), H("dumbbell", "R")], balance=None, reach=False)


@x("dumbbell-toe-walk")
def toe_walk(c, t, L, row):
    """Dumbbells at the sides, tall on the balls of the feet: short steps (cycle, on the spot)."""
    d, h = 0.13 * c.S, 30.0
    rise = c.ankle_rise(h)

    def foot(p, sd):
        p = p % 1.0
        if p < 0.42:
            u = _ez(0, 0.42, p)
            y, z = -d + 2 * d * u, 0.07 * math.sin(math.pi * p / 0.42)
        else:
            y, z = d - 2 * d * (p - 0.42) / 0.58, 0.0
        f = c.foot(SIDES[sd] * c.hw * 0.45, y, 4, h)
        f["ball"] = f["ball"] + np.array([0, 0, z])
        return f
    legs = {"R": foot(t, "R"), "L": foot(t + 0.5, "L")}
    return c.stand(legs, pz=c.pz * 0.972 + rise, py=0.0, pel=(3, 0, 0), hold="db_side", balance=None, reach=False, planted=())


@x("standing-calf-raise")
def machine_calf(c, t, L, row):
    """Shoulders under the pads, the balls of the feet on the block: the heels sink below it, then rise as high as they can."""
    k = L(0.0, 1.0)
    h = -14 + 46 * k
    z = 0.12
    legs = _toes(c, c.hw * 0.85, h, z)

    def hand(D, Hp, c_, sd):
        return fam.shoulder(D, Hp, c, sd) + D[c.r.bi("spine01")] @ (np.array([SIDES[sd] * 0.085, 0.235, 0.045]) * c.S)
    arms = arm_ik(hand, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([0.0, -0.2, 1.0]), (0.55, -0.2, -1.0), curl=0.9)
    dz = (c.ankle_rise(h) if h > 0 else -c.ankle_rise(-h) * 0.9)
    pz = c.pz * 0.988 + z + dz
    fr = c.stand(legs, pz=pz, py=-0.01, pel=(1, 0, 0), arms=arms, balance=None, reach=False)

    def rig(spec, eq, ex):
        D, Hp = c.torso(spec)
        out = [E("calf_block", (0, c.ball_y + 0.05, 0), eid="block")] if False else [E("plyo_box", (0, c.ball_y + 0.115, 0), eid="block", size=(0.55, 0.26, z))]
        top = 0.0
        for sd in "LR":
            s = SIDES[sd]
            sh = fam.shoulder(D, Hp, c, sd)
            a = sh + np.array([s * -0.020, -0.035, 0.105]) * c.S
            b = a + np.array([0, 0.175, 0.0]) * c.S
            out.append(seg(f"pad{sd}", a, b, 0.045, "pad"))
            top = b[2]
            hp = hand(D, Hp, c, sd)
            out.append(seg(f"grip{sd}", b, np.array([hp[0], hp[1], b[2]]), 0.016, "frame"))
            out.append(seg(f"hand{sd}", np.array([hp[0], hp[1], b[2]]), hp - Z * 0.05, 0.015, "frame"))
            out.append(seg(f"arm{sd}", b, np.array([s * 0.16, 0.52 * c.S, top]), 0.022, "frame"))
        out.append(seg("cross", np.array([-0.16, 0.52 * c.S, top]), np.array([0.16, 0.52 * c.S, top]), 0.026, "frame"))
        out.append(seg("mast", np.array([0, 0.60 * c.S, 0.03]), np.array([0, 0.60 * c.S, 2.02 * c.S]), 0.045, "frame"))
        out.append(seg("slide", np.array([0, 0.52 * c.S, top]), np.array([0, 0.60 * c.S, top]), 0.040, "darksteel"))
        out.append(seg("base", np.array([0, -0.30 * c.S, 0.03]), np.array([0, 0.62 * c.S, 0.03]), 0.035, "frame"))
        return out
    return _with_eq(fr, rig)


@x("smith-machine-reverse-calf-raise")
def smith_tib(c, t, L, row):
    """Heels on the edge of a step under a light bar, the front of the feet free: the toes pull up towards the shins and lower."""
    k = L(0.0, 1.0)
    z, tilt = 0.10, 20 - 42 * k            # + toes down, - toes up
    a = math.radians(tilt)
    legs = {}
    for sd in "LR":
        s = SIDES[sd]
        ank = np.array([s * c.hw * 0.55, 0.0, z + 0.082])
        legs[sd] = dict(ankle=ank, fdir=unit(np.array([s * 0.10, math.cos(a), -math.sin(a)])), fup=unit(np.array([0, math.sin(a), math.cos(a)])), pole=np.array([s * 0.1, 1.0, 0.0]))
    fr = c.stand(legs, pz=c.pz * 0.985 + z, py=-0.005, pel=(2, 0, 0), hold="smith_bar", balance=None, reach=False, planted=())
    return _with_eq(fr, [E("smith", (0, 0.02, 0), eid="smith"), E("plyo_box", (0, -0.105 * c.S, 0), eid="step", size=(0.55, 0.24, z))])


# ================================================================== deadlifts with bells
def _bell_deadlift(c, t, L, row, w, toe, sides, x0, both=False, _up=None):
    k = L(0.0, 1.0)        # 0 = bell on the floor, 1 = standing
    legs = c.feet(w=w, toe=toe)
    d = 1 - k

    def tgt(D, Hp, c_, sd):
        s = SIDES[sd]
        sh = fam.shoulder(D, Hp, c, sd)
        lo = np.array([s * x0, (0.085 if both and w <= c.hw * 2.3 else 0.055) * c.S, 0.2455])
        hi = sh + unit(np.array([s * (x0 - c.sw / 2) / (c.Lh), (0.27 if both else 0.22) if x0 < 0.2 else 0.03, -1.0])) * c.Lh * 0.985
        p = lo * d + hi * k
        v = p - sh
        return sh + unit(v) * (min(float(np.linalg.norm(v)), fam.long(c, D, v, 0.985 + 0.012 * d)) * (1 - k * k) + fam.long(c, D, v) * k * k)
    th = (-1, 0, 0) if both or x0 < 0.2 else (0, 1, 0)
    arms = arm_ik(tgt, th, (0.7, -1.0, 0.1) if not both and sides != "R" else (0.7 * k - 0.25 * d, -1.0, 0.1 * k) if both else (0.9 * k - 0.35 * d, 0.45 * k - 1.0 * d, 0.0), curl=0.9, sides=sides)
    if sides == "R":
        arms.update(arm_fk((0.30, 0.10, -1), elbow=14, sides="L"))
    eq = [H("kettlebell", "C", "kb_hang", eid="kb")] if both else [H("kettlebell", q, "kb_hang") for q in sides]
    wide = w > c.hw * 2.3
    hinge = (both or sides == "R") and not wide      # the hips go far back, the arms hang straight between the knees
    deep = (0.250 if c.g == "f" else 0.235) if hinge else 0.40 if not wide else 0.45 if c.g == "f" or not both else 0.41

    def body(q, d, a):
        return c.stand(legs, hk=(0.985 if not wide else 0.955) - (deep - q) * d, pel=(2 + (69 if hinge else 52 if not wide else 39) * d, 0, 0), spine=(4 * d, 0, 0), neck=(-24 * d, 0, 0), arms=a, equip=eq, balance="com", load=0.2)
    if _up is None:                                   # as low as the straight arms reach the handle
        _up = fam.tune(c, ("bell", sides, both, round(w, 3), round(x0, 3)), lambda x: _bell_deadlift(c, 0.0, lambda a, b: a, row, w, toe, sides, x0, both, _up=x), -0.02, 0.12, target=0.978, measure=lambda p: fam.arm_share(p, c, "R"))
    return body(_up, d, arms)


@x("kettlebell-suitcase-deadlift")
def kb_suitcase2(c, t, L, row):
    """Two bells beside the feet: hips back, knees bent, both handles, then stand tall."""
    return _bell_deadlift(c, t, L, row, c.hw * 1.0, 6, "LR", c.hw * 1.0 + 0.145)


@x("kettlebell-deadlift")
def kb_dead(c, t, L, row):
    """One bell between the feet, feet a little wider than the hips, both hands on the handle: the hips go back, then the body stands up."""
    return _bell_deadlift(c, t, L, row, c.hw * (2.0 if c.g == "f" else 2.2), 20, "LR", 0.032, both=True)


@x("kettlebell-sumo-deadlift")
def kb_sumo(c, t, L, row):
    """Wide stance, toes turned out, the bell in the middle, both hands on the handle: an upright trunk, knees pushed out."""
    return _bell_deadlift(c, t, L, row, c.hw * 2.5, 38, "LR", 0.032, both=True)


@x("single-arm-kettlebell-deadlift")
def kb_one_mid(c, t, L, row):
    """The bell between the feet, one hand on the handle, the other free: stand with level shoulders."""
    return _bell_deadlift(c, t, L, row, c.hw * (1.6 if c.g == "f" else 1.95), 18, "R", 0.015)


# ================================================================== lunges
@x("balance-trainer-alternating-lunge", "balance-trainer-hesitation-lunge")
def bt_front_lunge(c, t, L, row):
    """From a step behind the trainer one foot steps onto the middle of the dome, both knees bend, and the front foot pushes back
    (the hesitation version stops half way)."""
    if "hesitation" in row["key"]:
        k = float(_cyc(t, (0.0, 0.0), (0.20, 0.45), (0.32, 0.45), (0.50, 1.0), (0.64, 1.0), (0.98, 0.0), (1.0, 0.0)))
        sd = "R"
    else:
        k, sd = L(0.0, 1.0), row.get("_side", "R")
    s, o = SIDES[sd], "L" if sd == "R" else "R"
    st = _ez(0.0, 0.45, k)             # the step
    dn = _ez(0.22, 1.0, k)             # the bend
    w = c.hw * 0.5
    fy = 0.92 * c.S
    front = np.array([s * w * (1 - 0.35 * st), fy * st, DOME * st + 0.10 * math.sin(math.pi * st)])
    legs = {o: c.foot(-s * w, 0.0, 6, 62 * _ez(0.3, 1.0, k))}
    f = c.foot(float(front[0]), float(front[1]), 6)
    f["ball"] = f["ball"] + np.array([0, 0, float(front[2])])
    f["surf"] = DOME * st
    legs[sd] = f
    pz = c.pz * 0.985 * (1 - dn) + (0.60 * c.pz + 0.045) * dn + 0.02 * st * (1 - dn)
    fr = c.stand(legs, pz=pz, py=fy * (0.36 * st + 0.10 * dn), pel=(3 + 6 * dn, 0, 0), hold="hips", balance=None, reach=False, planted=(), equip=[E("bosu", (0, fy + 0.02, 0), eid="bosu")])
    return fr


@x("kettlebell-lunge-with-rotation", "lunge-twist")
def lunge_rot(c, t, L, row):
    """A long step forward and down; at the bottom the chest turns towards the front leg and back (cycle)."""
    k = float(_cyc(t, (0.0, 0.0), (0.30, 1.0), (0.70, 1.0), (1.0, 0.0)))
    tw = float(_cyc(t, (0.0, 0.0), (0.28, 0.0), (0.44, 1.0), (0.54, 1.0), (0.70, 0.0), (1.0, 0.0)))
    kb = "kettlebell" in row["key"]
    fr = REG["forward_lunge"].fn(c, k, _at(k), dict(row, name_en="Bodyweight Lunge", equipment="standing"))
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        sp = list(spec.get("spine", (0, 0, 0)))
        sp[2] = 44 * tw
        spec["spine"] = tuple(sp)
        return spec, eq, ex
    fr.build = build
    return _swap_arms(c, fr, {}, hold="kb_goblet") if kb else _swap_arms(c, fr, _clasp(c, 0.36, 0.03))


@x("lunge-to-lateral-reach")
def lunge_side_reach(c, t, L, row):
    """A long step forward and down; the arm of the back-leg side rises overhead and the trunk leans towards the front leg."""
    k = float(_cyc(t, (0.0, 0.0), (0.30, 1.0), (0.74, 1.0), (1.0, 0.0)))
    q = float(_cyc(t, (0.0, 0.0), (0.22, 0.0), (0.46, 1.0), (0.60, 1.0), (0.80, 0.0), (1.0, 0.0)))
    fr = REG["forward_lunge"].fn(c, k, _at(k), dict(row, name_en="Bodyweight Lunge", equipment="standing"))
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        spec["spine"] = (0, 24 * q, 0)
        spec["neck"] = (0, 6 * q, 0)
        D, Hp = c.torso(spec)
        a = math.radians(178 * q)
        R0 = D[c.r.bi("spine01")]
        d = R0 @ unit(np.array([-0.10 - 0.55 * math.sin(a) + 0.22 * q, 0.10, -math.cos(a)]))
        spec["arm"] = dict(spec["arm"])
        spec["arm"]["L"] = dict(palm=fam.shoulder(D, Hp, c, "L") + d * c.Lp * 0.955, thumb=R0 @ unit(np.array([0.2, 1.0, 0.0])), fing=d, pole=R0 @ np.array([-1.0, -0.2, 0.0]), curl=0.12)
        h, _, _ = c.hold("hips", D, Hp)
        spec["arm"]["R"] = h["R"]
        return spec, eq, ex
    fr.build = build
    return fr


@x("lateral-lunge", "medicine-ball-side-lunge")
def side_lunge(c, t, L, row):
    """From standing with the feet together: a big step to the side, hips back over the bent leg, the other leg stays straight; push
    back to the middle."""
    k = L(0.0, 1.0)
    st, dn = _ez(0.0, 0.62, k), _ez(0.18, 1.0, k)
    x0 = c.hw * 0.42
    dm = c.r.dims["L"]
    h0 = c.r.joint("upperleg01.L")
    low = c.pz * 0.590                                                   # the hips at the bottom
    # so wide that the leg that stays is straight when the hips are down
    dz = low + float((h0 - c.r.pc_rest)[2]) - float(c.r.foot_rest["L"]["ankle"][2])
    side = math.sqrt(max(0.05, (0.985 * (dm["T1"] + dm["T2"])) ** 2 - dz ** 2 - (0.10 * c.S) ** 2))
    pb = -x0 + side + float(abs(h0[0])) - 0.02                           # the middle of the hips at the bottom
    w = (pb + x0) / 0.70 + 0.02
    legs = {"L": c.foot(-x0, 0, 10), "R": c.foot(-x0 + 2 * x0 + (w - 2 * x0) * st, 0, 10 + 8 * st, z=0.09 * math.sin(math.pi * st))}
    px = pb * (0.12 * st + 0.88 * dn)
    fr = c.stand(legs, pz=c.pz * 0.985 + (low - c.pz * 0.985) * dn, level=True, px=px, py=-0.10 * dn, pel=(3 + 30 * dn, -3 * dn, 0), neck=(-14 * dn, 0, 0), arms=None if "ball" in row["key"] else _clasp(c, 0.20), hold="medball" if "ball" in row["key"] else "none", balance=None, reach=False,
                 planted=("L",) if 0.02 < st < 0.98 else ("L", "R"))
    return fr


@x("balance-trainer-rear-lunge-kick")
def bt_rear_kick(c, t, L, row):
    """On the dome: one foot steps back to the floor into a lunge, then the dome leg pushes up and the back leg kicks forward
    (cycle)."""
    w = c.hw * 0.25
    k = float(_cyc(t, (0.0, 0.0), (0.36, 1.0), (0.44, 1.0), (0.72, 0.0), (1.0, 0.0)))
    kick = float(_cyc(t, (0.0, 0.0), (0.60, 0.0), (0.80, 1.0), (1.0, 0.0)))
    R_ = c.foot(w, 0.0, 6)
    R_["ball"] = R_["ball"] + np.array([0, 0, DOME])
    R_["surf"] = DOME
    p0 = np.array([-c.hw * 0.5, -0.02, DOME + 0.10])
    p1 = np.array([-c.hw * 0.55, -0.66 * c.S, 0.082 + c.ankle_rise(56)])
    p2 = np.array([-c.hw * 0.35, 0.74 * c.S, DOME + 0.60 * c.S])
    p = p0 * (1 - k) + p1 * k + Z * math.sin(math.pi * k) * (0.07 if t < 0.36 else 0.13)              # (over the edge of the dome on the way back to it)
    p = p * (1 - kick) + p2 * kick
    ft = 56 * (k if t < 0.40 else k ** 2.5)
    f1 = unit(np.array([0, math.cos(math.radians(ft)), -math.sin(math.radians(ft))])) if kick < 1e-3 else unit(np.array([0, 1 - 0.55 * kick, 0.85 * kick]))
    legs = {"R": R_, "L": dict(ankle=p, fdir=f1, pole=np.array([-0.05, 1.0, 0.15 + 0.4 * kick]))}
    arms = dict(arm_fk((0.16, 0.10 + 0.55 * kick, -1), elbow=30, curl=0.5, sides="R"), **arm_fk((0.16, 0.10 - 0.4 * kick, -1), elbow=30, curl=0.5, sides="L"))
    return c.stand(legs, pz=c.pz * (0.985 - 0.35 * k) + DOME, py=-0.19 * k * c.S, px=w * 0.5 * (1 - k), pel=(3 + 10 * k - 8 * kick, 0, 0), arms=arms, balance=None, reach=False, planted=(), equip=[E("bosu", (w * 0.4, 0, 0), eid="bosu")])


@x("deficit-reverse-lunge")
def deficit_rev(c, t, L, row):
    """Dumbbells at the sides on a low step: one foot steps back off it to the floor, both knees bend, the front leg brings the body
    back onto the step."""
    k = L(0.0, 1.0)
    z = 0.10
    fr = REG["reverse_lunge"].fn(c, t, L, dict(row, name_en="Dumbbell Reverse Lunge", equipment="dumbbell pair ; standing ; neutral"))
    b0 = fr.build

    def build():
        c.adj = c.adj + np.array([0, 0, z * (1 - 0.45 * k)])
        try:
            spec, eq, ex = b0()
        finally:
            c.adj = c.adj - np.array([0, 0, z * (1 - 0.45 * k)])
        for sd, q in (("R", 1.0), ("L", 1.0 - _ez(0.15, 0.55, k))):
            l = dict(spec["leg"][sd])
            l["ball"] = np.asarray(l["ball"], float) + np.array([0, 0, z * q])
            l["surf"] = z if q > 0.99 else 0.0
            spec["leg"][sd] = l
        y = float(spec["leg"]["R"]["ball"][1])
        return spec, list(eq) + [E("plyo_box", (0, y - 0.06, 0), eid="step", size=(0.62, 0.42, z))], ex
    fr.build = build
    return fr


@x("kneel-to-stand", "dumbbell-kneel-to-stand", "dumbbell-overhead-kneel-to-stand")
def kneel_stand(c, t, L, row):
    """Kneeling tall on both knees: one foot steps forward, the front leg pushes the body up and the other foot comes beside it;
    then one knee after the other goes back down (cycle)."""
    T1, T2 = c.r.dims["R"]["T1"], c.r.dims["R"]["T2"]
    w = c.hw * 0.85
    ky = -0.42 * c.S                                   # the knees on the floor behind the place where the feet stand
    a_kn = {sd: np.array([SIDES[sd] * w, ky - T2 * 0.985, 0.085]) for sd in "LR"}
    st = lambda sd: np.array([SIDES[sd] * w * 0.75, 0.0, 0.075])
    pk = T1 + 0.055
    #        time  pelvis z            pelvis y      R foot (0 kneel, 1 stand)  L foot
    K = [(0.0, (pk, ky, 0.0, 0.0)), (0.08, (pk, ky, 0.0, 0.0)), (0.24, (pk - 0.005, ky + 0.02, 1.0, 0.0)), (0.46, (c.pz * 0.975, -0.01, 1.0, 1.0)), (0.56, (c.pz * 0.985, 0.0, 1.0, 1.0)), (0.80, (pk - 0.005, ky + 0.02, 1.0, 0.0)), (0.96, (pk, ky, 0.0, 0.0)), (1.0, (pk, ky, 0.0, 0.0))]
    pz, py, r, l = [float(v) for v in _cyc(t, *K)]
    legs = {}
    for sd, u in (("R", r), ("L", l)):
        p = a_kn[sd] * (1 - u) + st(sd) * u + Z * (0.16 if sd == "R" else 0.05) * math.sin(math.pi * u)
        f = unit(np.array([0, -1.0 + 2.0 * u, -0.25 * (1 - u) - 1.1 * math.sin(math.pi * u) * (1 - 0.35 * u)]))
        up = unit(np.array([0, 0.25 * (1 - u) + (-0.9 if False else 0.9) * math.sin(math.pi * u), 1.0 - 0.6 * math.sin(math.pi * u)]))
        legs[sd] = dict(ankle=p, fdir=f, fup=up, pole=np.array([SIDES[sd] * 0.05, 1.0, -0.15 * (1 - u)]))
    lean = 4 + 26 * math.sin(math.pi * min(1.0, max(0.0, (pz - pk) / (c.pz * 0.985 - pk))))
    hold, arms = "none", None
    if "overhead" in row["key"]:
        hold = "db_oh1"
    elif "dumbbell" in row["key"]:
        hold = "db_side"
    else:
        arms = _clasp(c, 0.20)
    return c.stand(legs, pz=pz, py=py, pel=(lean if "overhead" not in row["key"] else lean * 0.55, 0, 0), neck=(-lean * 0.4, 0, 0), hold=hold, arms=arms, balance=None, reach=False, planted=(), equip=[MAT(-0.35 * c.S)])


# ================================================================== hinges with a weight that hangs
def _hang_arms(c, fr, y=0.02, x=0.05, reach=0.985, sides="LR", th=(-1, 0, 0), key="grip", curl=0.9, fing=None):
    """Straight arms hanging from the shoulders (straight down in the room), hands x from the middle."""
    def tgt(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, sd)
        dx = SIDES[sd] * x - sh[0]
        q = c.Lh if key == "grip" else c.Lp
        return sh + np.array([dx, y, -math.sqrt(max((q * reach) ** 2 - dx * dx - y * y, 0.01))])
    return tgt, arm_ik(tgt, th, (0.8, -1.0, 0.2), curl=curl, key=key, fing=fing, sides=sides)


def _landmine(c, hand, y_far=1.75):
    """The bar from the floor in front to the end in the hands (its plate just before the hands)."""
    def f(spec, eq, ex):
        D, Hp = c.torso(spec)
        h = hand(D, Hp)
        piv = np.array([0.0, h[1] * 0 + y_far * c.S, 0.05])
        u = unit(piv - h)
        r = np.cross(Z, u)
        M = np.stack([unit(np.cross(u, Z)), u, np.cross(unit(np.cross(u, Z)), u)], axis=1)
        return [seg("lbar", h - u * 0.06, piv, 0.0145, "steel"), seg("sleeve", h - u * 0.05, h + u * 0.16, 0.025, "steel"), E("plate_held", h + u * 0.20, M, eid="lpl", dyn=True, r=0.165, th=0.05), E("landmine_base", (0, float(piv[1]), 0), eid="lbase")]
    return f


@x("landmine-romanian-deadlift")
def landmine_rdl(c, t, L, row):
    """Facing the free end of the bar, both hands on it, arms straight: the hips go back and the end of the bar lowers close to the
    legs."""
    fr = _run("romanian_deadlift", c, t, L, row, name_en="Dowel Romanian Deadlift", equipment="standing")
    tgt, arms = _hang_arms(c, fr, y=0.17 * c.S, x=0.03, th=(0, 0.2, 1))
    k = L(0.0, 1.0)

    def hold_pt(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, sd)
        p = fam.sh_mid(D, Hp, c) + np.array([SIDES[sd] * 0.03, (0.21 - 0.09 * k) * c.S, 0.0])
        v = p - sh
        p[2] = sh[2] - math.sqrt(max((c.Lh * 0.985) ** 2 - v[0] ** 2 - v[1] ** 2, 0.01))
        return p
    arms = arm_ik(hold_pt, (0, 0.35, 1), (0.9, -0.8, -0.2), curl=0.9)
    fr = _swap_arms(c, _drop_gear(fr), arms)
    return _with_eq(fr, _landmine(c, lambda D, Hp: 0.5 * (hold_pt(D, Hp, c, "L") + hold_pt(D, Hp, c, "R"))))


def _drop_gear(fr, *keep):
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        return spec, [e for e in eq if e.get("kind") in keep], ex
    fr.build = build
    return fr


@x("kettlebell-single-leg-deadlift")
def kb_sl_dead(c, t, L, row):
    """Standing on the right leg, the bell in the left hand: the hips go back while the other leg extends behind, the bell sinks beside
    the standing foot."""
    k = L(0.0, 1.0)
    fr = _run("single_leg_rdl", c, t, L, row, name_en="Single Leg Romanian Deadlift", equipment="standing")

    def pt(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, "L")
        d = np.array([0.04 * k, 0.10 - 0.06 * k, 0.0]) * c.S
        return sh + d - Z * math.sqrt((c.Lh * 0.985) ** 2 - float(d @ d))
    arms = dict(arm_ik(pt, (-1, 0.15, 0), (0.8, -0.8, -0.2), curl=0.9, sides="L"), **arm_fk((0.35, 0.05, -1), elbow=10, sides="R"))
    return _with_eq(_swap_arms(c, _drop_gear(fr), arms), [H("kettlebell", "L", "kb_hang", eid="kb")])


@x("landmine-single-leg-romanian-deadlift")
def landmine_sl_rdl(c, t, L, row):
    """Standing on the right leg, the end of the bar in the left hand: the hips go back while the other leg extends behind."""
    k = L(0.0, 1.0)
    fr = _run("single_leg_rdl", c, t, L, row, name_en="Single Leg Romanian Deadlift", equipment="standing")

    def pt(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, "L")
        d = np.array([0.05, 0.20 - 0.08 * k, 0.0]) * c.S
        return sh + d - Z * math.sqrt((c.Lh * 0.985) ** 2 - float(d @ d))
    arms = dict(arm_ik(pt, (0, 0.35, 1), (0.8, -0.8, -0.2), curl=0.9, sides="L"), **arm_fk((0.35, 0.05, -1), elbow=10, sides="R"))
    fr = _swap_arms(c, _drop_gear(fr), arms)
    return _with_eq(fr, _landmine(c, lambda D, Hp: pt(D, Hp, c, "L")))


@x("medicine-ball-romanian-deadlift", "medicine-ball-single-leg-romanian-deadlift")
def mb_rdl(c, t, L, row):
    """The ball in both hands on straight arms: from in front of the thighs it lowers close to the leg while the hips go back."""
    one = "single" in row["key"]
    k = L(0.0, 1.0)
    fr = _run("single_leg_rdl" if one else "romanian_deadlift", c, t, L, row, name_en="Single Leg Romanian Deadlift" if one else "Dowel Romanian Deadlift", equipment="standing")

    def mid(D, Hp):
        m = fam.sh_mid(D, Hp, c) + np.array([0.0, (0.235 - 0.13 * k) * c.S, 0.0])
        d = np.array([c.sw / 2 - 0.115, m[1] - fam.sh_mid(D, Hp, c)[1]])
        m[2] -= math.sqrt(max((c.Lp * 0.975) ** 2 - float(d @ d), 0.01))
        return m
    arms = arm_ik(lambda D, Hp, c_, sd: mid(D, Hp) + X * SIDES[sd] * 0.118, (0, 1, 0.1), (0.9, -0.9, 0.0), key="palm", curl=0.3, fing=(0, 0.25, -1))
    fr = _swap_arms(c, _drop_gear(fr), arms)

    def ball(spec, eq, ex):
        D, Hp = c.torso(spec)
        return [E("medball", mid(D, Hp) - Z * 0.02, eid="mb", dyn=True)]
    return _with_eq(fr, ball)


@x("elevated-platform-barbell-romanian-deadlift")
def platform_rdl(c, t, L, row):
    """The same on a low platform: the bar can travel deeper."""
    k = L(0.0, 1.0)
    z = 0.085
    fr = _run("romanian_deadlift", c, t, L, row, name_en="Romanian Deadlift", equipment="barbell ; standing ; pronated")
    b0 = fr.build

    def build():
        c.adj = c.adj + np.array([0, 0, z])
        try:
            spec, eq, ex = b0()
        finally:
            c.adj = c.adj - np.array([0, 0, z])
        for sd in "LR":
            l = dict(spec["leg"][sd])
            l["ball"] = np.asarray(l["ball"], float) + np.array([0, 0, z])
            l["surf"] = z
            spec["leg"][sd] = l
        return spec, list(eq) + [E("plyo_box", (0, 0.07, 0), eid="step", size=(0.70, 0.46, z))], ex
    fr.build = build
    return fr


@x("mini-band-single-leg-romanian-deadlift-with-row")
def mb_sl_rdl_row(c, t, L, row):
    """One end of the band under the standing foot, the other in the opposite hand: hinge on that leg, row at the bottom until the
    hand is at the hip, lower it and stand (cycle)."""
    dn = float(_cyc(t, (0.0, 0.0), (0.34, 1.0), (0.70, 1.0), (1.0, 0.0)))
    rw = float(_cyc(t, (0.0, 0.0), (0.34, 0.0), (0.50, 1.0), (0.56, 1.0), (0.70, 0.0), (1.0, 0.0)))
    fr = REG["single_leg_rdl"].fn(c, dn, _at(dn), dict(row, name_en="Single Leg Romanian Deadlift", equipment="standing"))

    def pt(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, "L")
        R0 = D[c.r.bi("spine01")]
        d = np.array([0.02 + 0.04 * dn, 0.165 - 0.095 * dn, 0.0]) * c.S         # in front of the thigh while he stands
        lo = sh + d - Z * math.sqrt((c.Lh * 0.985) ** 2 - float(d @ d))
        hi = sh + R0 @ (np.array([-0.045, 0.02, -0.30]) * c.S)
        return lo + (hi - lo) * rw
    arms = dict(arm_ik(pt, (0, 1, 0), lambda D, Hp, c_, sd: np.array([-0.35, -0.8, 0.9]), curl=0.9, sides="L"), **arm_fk((0.35, 0.05, -1), elbow=10, sides="R"))
    fr = _swap_arms(c, _drop_gear(fr), arms)
    ft = np.array([c.hw * 0.22, c.ball_y * 0.5, 0.012])
    return _with_eq(fr, [seg("mbA", ft + X * 0.045, "gripL", 0.008, "band"), seg("mbB", ft - X * 0.045, "gripL", 0.008, "band")])


@x("single-leg-straight-forward-bend")
def heel_bend(c, t, L, row):
    """One foot half a step forward on its heel, toes up; the back knee bends, the hands rest on the back thigh: the flat back leans
    forward as the hips go back."""
    k = L(0.0, 1.0)
    fy = 0.30 * c.S
    legs = {"L": c.foot(-c.hw * 0.55, -0.12 * c.S, 8)}
    legs["R"] = dict(ankle=np.array([c.hw * 0.45, fy, 0.088]), fdir=unit(np.array([0.05, 0.75, 0.62])), fup=unit(np.array([0, -0.62, 0.75])), pole=np.array([0.05, 0.8, 0.8]))
    fr = c.stand(legs, pz=c.pz * (0.90 - 0.13 * k), py=(-0.125 - 0.145 * k) * c.S, pel=((42 if c.g == "f" else 49) + (20 if c.g == "f" else 14) * k, 0, 0), neck=(-16 - 4 * k, 0, 0), balance=None, reach=False, planted=("L",))
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        hip = c.J(D, Hp, "upperleg01.L")
        f = np.asarray(spec["leg"]["L"]["ball"], float)
        kn = _knee(c, hip, f + np.array([0, -c.ball_y, 0.07]), np.array([-0.05, 1.0, 0.2]), "L")
        th = unit(kn - hip)
        up = unit(np.cross(X, th)) if np.cross(X, th)[1] > 0 or np.cross(X, th)[2] > 0 else -unit(np.cross(X, th))
        def at(w, sd):
            return fam.on_limb(hip + (kn - hip) * w + th * (0.012 if sd == "R" else -0.012), th, up, (0.088 - 0.016 * w) * c.S, sd, th * 0.9 - X * SIDES[sd] * 0.30, lean=26)
        lo, hi = 0.25, 0.66                                              # the hands slide towards the knee as far as the arms reach
        for _ in range(12):
            w = 0.5 * (lo + hi)
            far = max(float(np.linalg.norm(at(w, sd)["palm"] - fam.shoulder(D, Hp, c, sd))) for sd in "LR") > c.Lpf * 0.985
            lo, hi = (lo, w) if far else (w, hi)
        spec["arm"] = {sd: dict(at(lo, sd), pole=np.array([SIDES[sd] * 0.9, -0.6 if sd == "L" else 0.25, 0.1]), curl=0.22) for sd in "LR"}
        return spec, eq, ex
    fr.build = build
    return fr


@x("crossover-standing-forward-bend")
def cross_bend(c, t, L, row):
    """The right foot crossed in front of the left, knees straight: the body folds from the hips and the hands reach for the
    floor."""
    k = L(0.0, 1.0)
    legs = {"L": c.foot(0.055 * c.S, -0.055 * c.S, 4), "R": c.foot(-0.060 * c.S, 0.105 * c.S, 4)}

    def tgt(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, sd)
        rest = sh + np.array([SIDES[sd] * 0.03, 0.06, -1.0]) * c.Lp * 0.96
        down = sh + unit(np.array([-SIDES[sd] * 0.13, 0.16, -1.0])) * c.Lp * 0.97
        return rest + (down - rest) * k
    arms = arm_ik(tgt, (-0.5, 0.8, 0), (0.8, -1.0, 0.2), key="palm", curl=0.12, fing=(0, 0.12, -1))
    return c.stand(legs, pz=c.pz * 0.985, py=(0.02 - 0.16 * k) * c.S, pel=(2 + 86 * k, 0, 0), spine=(34 * k, 0, 0), neck=(18 * k, 0, 0), arms=arms, balance=None, reach=True, planted=("L", "R"))


@x("airplane")
def airplane(c, t, L, row):
    """On one leg in a single-leg deadlift with the arms out like wings: the pelvis and chest open to the side and turn back to face
    the floor (cycle)."""
    k = L(0.0, 1.0)
    fr = REG["single_leg_rdl"].fn(c, 1.0, _at(0.94), dict(row, name_en="Single Leg Romanian Deadlift", equipment="standing"))
    b0 = fr.build
    roll = -26 + 62 * k if False else -6 - 44 * k

    def build():
        spec, eq, ex = b0()
        p = spec["pel"]
        spec["pel"] = (p[0], p[1], p[2])
        spec["spine"] = (spec["spine"][0], 0, -roll * 0.55)
        spec["pel"] = (p[0], 0, 0)
        D, Hp = c.torso(spec)
        spec["arm"] = {}
        for sd in "LR":
            A = arm_fk((1.0, 0.03, 0.05), elbow=5, thumb="fwd", bend=(0, 1, 0), curl=0.12)[sd]
            spec["arm"][sd] = A(D, Hp, c)
        return spec, eq, ex
    fr.build = build
    return fr


# ================================================================== knees, kicks and curls on one leg
def _two_feet(c, k, sd, w=0.55, over=0.4, **kw):
    """Standing on both feet; while the leg sd gets ready to leave the floor (k from 0) the weight goes over the other foot."""
    w = c.hw * w
    q = min(1.0, max(0.0, k / over))
    return c.stand({x_: c.foot(SIDES[x_] * w, 0.0, 6) for x_ in "LR"}, px=-SIDES[sd] * 0.9 * w * q * q * (3 - 2 * q), balance=None, reach=False, planted=("L" if sd == "R" else "R",), **kw)


def _one_leg(c, legL, hk=0.99, side="R"):
    s = SIDES[side]
    return {side: c.foot(s * c.hw * 0.25, 0.0, 6), ("L" if side == "R" else "R"): legL}


@x("side-leg-kick")
def side_kick(c, t, L, row):
    """Hands up in front of the chest: the knee lifts up and slightly across, the leg shoots out to the side heel first, the knee
    folds back and the foot comes down (cycle)."""
    up = float(_cyc(t, (0.0, 0.0), (0.24, 1.0), (0.66, 1.0), (0.94, 0.0), (1.0, 0.0)))
    ex_ = float(_cyc(t, (0.0, 0.0), (0.24, 0.0), (0.42, 1.0), (0.48, 1.0), (0.66, 0.0), (1.0, 0.0)))
    a, b = 82 * up, 0.0
    chamber = np.array([-0.16, math.sin(math.radians(a)), -math.cos(math.radians(a))])
    kick = unit(np.array([1.0, 0.10, 0.02]))
    th = unit(unit(chamber) * (1 - ex_) + kick * ex_)
    kn = (18 + 88 * up) * (1 - ex_) + 5 * ex_
    legR = dict(thigh=th, knee=kn, kbend=unit(np.array([-0.55 * ex_ + 0.0, -1.0 * (1 - ex_) - 0.2, -0.45 * ex_ - 0.02])), fdir=unit(np.array([0.05 + 0.1 * ex_, 0.9, -0.15 * (1 - ex_)])), fup=unit(np.array([-0.95 * ex_, 0.1, 1.0 - 0.9 * ex_])))
    legs = {"L": c.foot(-c.hw * 0.22, 0.0, -18 * ex_ + 4), "R": legR}

    def guard(D, Hp, c_, sd):
        R0 = D[c.r.bi("spine01")]
        return c.lmk(D, Hp, "chest") + R0 @ (np.array([SIDES[sd] * 0.085, 0.225, 0.155 if sd == "L" else 0.115]) * c.S)
    arms = arm_ik(guard, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ unit(np.array([-SIDES[sd] * 0.3, -0.9, 0.45])), lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([SIDES[sd] * 0.35, 0.0, -1.0]), curl=0.95)
    return c.stand(legs, pz=c.pz * 0.975, px=-c.hw * 0.25 * up - 0.05 * ex_, pel=(4 * (1 - ex_), -30 * ex_, 0), spine=(4, 4 * ex_, 0), neck=(0, 20 * ex_, -30 * ex_), arms=arms, balance=None, reach=False, planted=("L",))


@x("mini-band-alternating-leg-raise")
def mb_knee_up(c, t, L, row):
    """Standing tall with a mini band round the feet: one knee lifts against the band to hip height, then the other."""
    sd = row.get("_side", "R")
    s = SIDES[sd]
    k = L(0.0, 1.0)
    fr = _two_feet(c, k, sd, pz=c.pz * 0.988, pel=(2, 0, 0), hold="hips")

    def knee_up(R0, q):
        a = math.radians(4 + 84 * q)
        return dict(thigh=np.array([s * 0.05, math.sin(a), -math.cos(a)]), knee=6 + 86 * q, fdir=np.array([0, 1.0, 0.1]))
    return fam.leaving(c, fr, k, knee_up, sd)


@x("standing-elbow-to-knee-crunch")
def st_elbow_knee(c, t, L, row):
    """Hands behind the head: the right knee lifts while the trunk turns so that the left elbow comes to it, then the other side."""
    sd = row.get("_side", "R")
    s = SIDES[sd]
    k = L(0.0, 1.0)
    fr = _two_feet(c, k, sd, pz=c.pz * 0.985, pel=(3 + 8 * k, 0, 0), spine=(30 * k, 0, s * 44 * k), neck=(8 * k, 0, 0), hold="head")

    def knee_up(R0, q):
        a = math.radians(3 + 95 * q)
        return dict(thigh=np.array([-s * 0.22 * q + s * 0.03, math.sin(a), -math.cos(a)]), knee=8 + 92 * q, fdir=np.array([0, 1.0, -0.3]))
    return fam.leaving(c, fr, k, knee_up, sd)


@x("standing-oblique-crunch")
def st_oblique(c, t, L, row):
    """Hands behind the head: the knee lifts out to the side and the trunk bends towards it until elbow and knee meet, then the
    other side."""
    sd = row.get("_side", "R")
    s = SIDES[sd]
    k = L(0.0, 1.0)
    fr = _two_feet(c, k, sd, pz=c.pz * 0.985, pel=(3, s * 6 * k, 0), spine=(4, s * 34 * k, 0), neck=(0, s * 6 * k, 0), hold="head")

    def knee_out(R0, q):
        a = math.radians(3 + 88 * q)
        return dict(thigh=unit(np.array([s * (0.05 + 1.0 * math.sin(a)), 0.30 * math.sin(a), -math.cos(a)])), knee=8 + 92 * q, kbend=unit(np.array([0, -1.0 + 0.5 * q, -1.05 * q])),
                    fdir=np.array([s * 0.55 * q, 0.9, -0.35 * q]))
    return fam.leaving(c, fr, k, knee_out, sd)


@x("standing-band-hamstring-curl")
def band_ham_curl(c, t, L, row):
    """Facing a low anchor with the band round the right ankle, the thigh still: the knee bends and the heel comes to the glute."""
    k = L(0.0, 1.0)
    an = np.array([c.hw * 0.4, 0.95 * c.S, 0.14])
    legs = _one_leg(c, dict(thigh=np.array([0.05, -0.04, -1.0]), knee=8 + 96 * k, kbend=np.array([0, -1, 0]), fdir=np.array([0, 1.0 - 1.2 * k, -0.25 - 0.8 * k])), side="L")
    arms = dict(fam.hand_on_hip(c, sides="LR"))
    fr = c.stand(legs, pz=c.pz * 0.985, px=-c.hw * 0.35, pel=(3, 0, 0), arms=arms, balance=None, reach=False, planted=("L",))

    def ank(dx):
        def f(p, D, Hp, cx):
            i = c.r.bi("foot.R")
            sh = unit(Hp[c.r.bi("lowerleg01.R")] - Hp[i])
            return Hp[i] + sh * 0.055 + X * dx
        return f
    return _with_eq(fr, [E("band_anchor", an * np.array([1, 1, 0]) + np.array([0, 0.04, 0]), eid="post", h=float(an[2])), seg("bandA", an, ank(0.045), 0.007, "band"), seg("bandB", an, ank(-0.045), 0.007, "band"), seg("bandC", ank(-0.045), ank(0.045), 0.007, "band")])


@x("standing-leg-curl")
def stand_curl_machine(c, t, L, row):
    """At the standing curl machine: hands on the handles, the thigh against the front pad, the roller behind the ankle: the heel
    curls up to the glute."""
    k = L(0.0, 1.0)
    x0 = c.hw * 0.55
    legs = _one_leg(c, dict(thigh=np.array([0.02, 0.05, -1.0]), knee=8 + 92 * k, kbend=np.array([0, -1, 0]), fdir=np.array([0, 1.0 - 1.2 * k, -0.25 - 0.8 * k])), side="L")
    hz = 1.02 * c.S
    arms = arm_ik(lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.20 * c.S - 0.03, 0.40 * c.S, hz]), (0, 0, 1), (0.8, -0.8, -0.6), curl=0.9)
    fr = c.stand(legs, pz=c.pz * 0.985, px=-c.hw * 0.30, py=0.0, pel=(11, 0, 0), neck=(-6, 0, 0), arms=arms, balance=None, reach=False, planted=("L",))

    def rig(spec, eq, ex):
        q = _legpts(c, spec)["R"]
        hip, kn, an = q
        sh = unit(an - kn)
        out = unit(np.cross(sh, X))
        if out[1] > 0 and k < 0.5 or (k >= 0.5 and out[2] < 0):
            out = -out
        pad = an - sh * 0.045 + out * 0.095
        piv = kn + X * 0.165
        e = [seg("roller", pad - X * 0.10, pad + X * 0.13, 0.045, "pad"), seg("lever", piv, np.array([piv[0], pad[1], pad[2]]), 0.020, "darksteel"), seg("axis", piv, piv + X * 0.10, 0.028, "frame"),
             seg("thpad", np.array([kn[0] - 0.13, kn[1] + 0.115, kn[2] + 0.12]), np.array([kn[0] + 0.13, kn[1] + 0.115, kn[2] + 0.12]), 0.050, "pad"),
             seg("mast", np.array([0.0, 0.46 * c.S, 0.03]), np.array([0.0, 0.46 * c.S, hz + 0.02]), 0.040, "frame"),
             seg("side", np.array([piv[0] + 0.10, piv[1], 0.03]), np.array([piv[0] + 0.10, piv[1], piv[2] + 0.02]), 0.032, "frame"),
             seg("foot", np.array([piv[0] + 0.10, piv[1] - 0.15, 0.03]), np.array([piv[0] + 0.10, 0.50 * c.S, 0.03]), 0.030, "frame"),
             seg("base", np.array([-0.30, 0.46 * c.S, 0.03]), np.array([piv[0] + 0.10, 0.46 * c.S, 0.03]), 0.032, "frame"),
             seg("arm2", np.array([0.0, 0.46 * c.S, kn[2] + 0.12]), np.array([kn[0], kn[1] + 0.115, kn[2] + 0.12]), 0.022, "frame"),
             seg("hbar", np.array([-0.26 * c.S - 0.03, 0.42 * c.S, hz - 0.055]), np.array([0.26 * c.S - 0.03, 0.42 * c.S, hz - 0.055]), 0.018, "frame")]
        for sd in "LR":
            gx = SIDES[sd] * 0.20 * c.S - 0.03
            e.append(seg(f"hd{sd}", np.array([gx, 0.40 * c.S, hz - 0.07]), np.array([gx, 0.40 * c.S, hz + 0.075]), 0.016, "frame"))
        return e
    return _with_eq(fr, rig)


def _legpts(c, spec):
    from .tpl_x63 import _leg_points
    return _leg_points(c, spec)


# ================================================================== steps, circles and jumps
def _side_walk(c, t, d, fwd, wide, hk, pitch, hold="clasp"):
    """Small steps in a slight squat, on the spot: one foot steps out, the other follows, then back (t is a cycle)."""
    # x of the right foot, x of the left foot, body
    w0, w1 = wide
    a = _cyc(t, (0.0, (w0, -w0, 0.0)), (0.22, (w0 + d, -w0, 0.45 * d)), (0.46, (w0 + d, -w0 + d, d)), (0.72, (w0 + d, -w0, 0.55 * d)), (0.96, (w0, -w0, 0.0)), (1.0, (w0, -w0, 0.0)))
    y = _cyc(t, (0.0, (0.0, 0.0)), (0.22, (fwd, 0.0)), (0.46, (fwd, fwd)), (0.72, (fwd, 0.0)), (0.96, (0.0, 0.0)), (1.0, (0.0, 0.0)))
    lift = lambda a0, a1: 0.055 * math.sin(math.pi * (t - a0) / (a1 - a0)) if a0 < t < a1 else 0.0
    zr, zl = lift(0.0, 0.22) + lift(0.72, 0.96), lift(0.22, 0.46) + lift(0.46, 0.72)
    legs = {"R": c.foot(float(a[0]) - d / 2, float(y[0]) - fwd / 2, 6, z=zr), "L": c.foot(float(a[1]) - d / 2, float(y[1]) - fwd / 2, 6, z=zl)}
    for sd in "LR":
        legs[sd]["surf"] = 0.0
    return c.stand(legs, pz=c.pz * hk, px=float(a[2]) - d / 2, py=0.5 * float(y[0] + y[1]) - fwd / 2 - 0.09 * (1 - hk) / 0.12, pel=(pitch, 0, 0), neck=(-pitch * 0.45, 0, 0), arms=_clasp(c, 0.19) if hold == "clasp" else None, hold="none" if hold == "clasp" else hold, balance=None, reach=False, planted=())


@x("band-monster-walk")
def monster_walk(c, t, L, row):
    """A quarter squat with the band round the ankles: short steps forward and outward, feet never closer than the shoulders
    (cycle)."""
    w, d, f = c.hw * 1.15, 0.12 * c.S, 0.17 * c.S

    def ft(p, s):
        p = p % 1.0
        if p < 0.45:
            u = _ez(0, 0.45, p)
            return f * (u - 0.5), s * d * 0.5 * math.sin(math.pi * u), 0.06 * math.sin(math.pi * p / 0.45)
        return f * (0.5 - (p - 0.45) / 0.55), 0.0, 0.0
    legs = {}
    for sd, o in (("R", 0.0), ("L", 0.5)):
        yy, xx, zz = ft(t + o, SIDES[sd])
        legs[sd] = c.foot(SIDES[sd] * w + xx, yy, 6, z=zz)
        legs[sd]["surf"] = 0.0
    sway = 0.045 * c.S * math.cos(2 * math.pi * (t - 0.72))
    return c.stand(legs, pz=c.pz * 0.865, px=sway, py=-0.09, pel=(24, 0, 0), neck=(-10, 0, 0), arms=_clasp(c, 0.19), balance=None, reach=False, planted=())


@x("mini-band-lateral-walk")
def lateral_walk(c, t, L, row):
    """A slight squat with the mini band above the knees: a step to the side with one foot, the other follows without letting the
    band go slack, then the same back (cycle)."""
    return _side_walk(c, t, 0.26 * c.S, 0.0, (c.hw * 0.95, 0), 0.875, 22)


@x("standing-leg-side-circle")
def leg_circle(c, t, L, row):
    """One hand on the wall, the outside leg straight and a little out to the side: it draws small circles (cycle)."""
    a = 2 * math.pi * t
    th = np.array([0.53 + 0.11 * math.cos(a), 0.11 * math.sin(a) + 0.02, -1.0])
    legs = _one_leg(c, dict(thigh=th, knee=3, kbend=np.array([0, -1, 0]), fdir=np.array([0.12, 1.0, -0.15])), side="L")
    return _wall_hand(c, legs, px=-0.05, roll=0.0)


def _wall_hand(c, legs, px=0.0, roll=0.0, hk=0.985):
    wx = -0.56 * c.S
    arms = arm_ik(lambda D, Hp, c_, sd: np.array([wx + 0.004, fam.shoulder(D, Hp, c, "L")[1] + 0.10 * c.S, 1.26 * c.S]), (0, 1, -0.25), (0.2, -0.6, -1.0), key="palm", curl=0.05, fing=(0, 0.25, 1), sides="L")
    arms.update(fam.hand_on_hip(c, sides="R"))
    return c.stand(legs, pz=c.pz * hk, px=px, pel=(2, roll, 0), arms=arms, balance=None, reach=False, planted=("L",), equip=[dict(E("wall", (wx, 0, 0), R=fam.rz(-90), eid="wall", shadow=False), fit=False)])


@x("standing-hip-circles")
def hip_circles(c, t, L, row):
    """Feet wider than the shoulders, hands on the hips, soft knees: the hips draw a large slow circle while the head stays still
    (cycle)."""
    a = 2 * math.pi * t
    rx_, ry_ = 0.105 * c.S, 0.095 * c.S
    dx, dy = rx_ * math.sin(a), ry_ * math.cos(a)
    legs = c.feet(w=c.hw * 1.55, toe=10)
    n = 0.50 * c.S
    pitch, roll = -math.degrees(math.asin(dy / n)) * 1.0, -math.degrees(math.asin(dx / n)) * 1.0
    return c.stand(legs, pz=c.pz * 0.972, px=dx, py=dy - 0.01, pel=(pitch * 0.62 + 2, roll * 0.62, 0), spine=(pitch * 0.34, roll * 0.34, 0), neck=(-pitch * 0.8, -roll * 0.8, 0), hold="hips", balance=None, reach=False)


@x("balance-trainer-sumo-squat-jump")
def bt_sumo_jump(c, t, L, row):
    """The near foot on the dome, the other wide on the floor: a sumo squat, then a jump across so that the other foot lands on the
    dome, and back (cycle)."""
    h, w = DOME, 0.62 * c.S
    P0 = lambda k: c.pz * k
    low = dict(pz=P0(0.66) + h * 0.45, pitch=26, ua=(0.15, 0.65, -0.55), el=60, neck=-12)
    air = dict(pz=P0(0.97) + h * 0.5 + 0.13, pitch=6, ua=(0.35, -0.15, -0.9), el=25, neck=0)
    K = _keys([(0.00, dict(fL=(-w, 0, 0), fR=(0.03, 0, h), sR=h, px=-w * 0.46, **low)), (0.10, dict(fL=(-w, 0, 0), fR=(0.03, 0, h), sR=h, px=-w * 0.46, **low)),
               (0.27, dict(fL=(-w * 0.42, 0, 0.17), fR=(w * 0.42, 0, h + 0.10), gL=0, gR=0, hL=30, hR=30, px=0.0, **air)),
               (0.46, dict(fL=(-0.03, 0, h), fR=(w, 0, 0), sL=h, px=w * 0.46, **low)), (0.56, dict(fL=(-0.03, 0, h), fR=(w, 0, 0), sL=h, px=w * 0.46, **low)),
               (0.77, dict(fL=(-w * 0.42, 0, h + 0.10), fR=(w * 0.42, 0, 0.17), gL=0, gR=0, hL=30, hR=30, px=0.0, **air)), (1.00, dict(fL=(-w, 0, 0), fR=(0.03, 0, h), sR=h, px=-w * 0.46, **low))])
    fr = keyed_stand(c, _interp(K, min(t, 0.9999)), equip=[E("bosu", (0, -0.03, 0), eid="bosu")])
    for sd in "LR":
        pass
    fr.planted = []
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        for sd in "LR":
            if "ball" in spec["leg"][sd]:
                spec["leg"][sd] = dict(spec["leg"][sd], yaw=30, pole=np.array([SIDES[sd] * 0.75, 1.0, 0.1]))
        return spec, eq, ex
    fr.build = build
    return fr


@x("stance-jack")
def stance_jack(c, t, L, row):
    """Hands in front of the chest: the feet jump out wide into a half squat and back together to standing."""
    k = L(0.0, 1.0)
    hop = 0.055 * math.sin(math.pi * k)
    legs = {sd: c.foot(SIDES[sd] * (c.hw * 0.35 + 0.34 * c.S * k), 0.0, 8 + 16 * k, 22 * math.sin(math.pi * k), z=hop) for sd in "LR"}
    for sd in "LR":
        legs[sd]["pole"] = np.array([SIDES[sd] * (0.15 + 0.5 * k), 1.0, 0.1])
    return c.stand(legs, pz=c.pz * (0.985 - 0.275 * k) + hop, py=-0.055 * k, pel=(3 + 20 * k, 0, 0), neck=(-8 * k, 0, 0), arms=_clasp(c, 0.20), balance=None, reach=False, planted=() if 0.02 < k < 0.98 else ("L", "R"))


@x("cable-row-with-squat")
def row_squat(c, t, L, row):
    """Handle in straight arms: the squat goes down with straight arms, and on the way up the elbows drive back until the handle is
    at the stomach."""
    k = L(0.0, 1.0)                     # 0 = bottom of the squat, 1 = standing with the handle at the stomach
    pul = np.array([0.0, 1.30 * c.S, 1.02 * c.S])
    st, pull = _ez(0.0, 0.85, k), _ez(0.35, 1.0, k)

    def tgt(D, Hp, c_, sd):
        s = SIDES[sd]
        sh = fam.shoulder(D, Hp, c, sd)
        w = unit(pul + X * s * 0.05 - sh)
        a = sh + w * c.out(0.0, D[c.r.bi("spine01")].T @ w)
        b = c.lmk(D, Hp, "chest") + np.array([s * 0.045, 0.085, -0.150]) * c.S
        return a + (b - a) * pull
    arms = arm_ik(tgt, (0, 0, 1), (0.45, -0.7, -0.9), curl=0.9, free=False)
    fr = c.stand(c.feet(w=c.hw * 1.25, toe=12), hk=0.56 + 0.425 * st, pel=(30 - 28 * st, 0, 0), neck=(-14 * (1 - st), 0, 0), arms=arms, balance="com")
    return _with_eq(fr, kit.cable_kit(pul, "v", eid="c"))


@x("box-step-down")
def step_down(c, t, L, row):
    """Standing on one leg at the edge of the box, the other foot beside it: the knee bends, the hips sit back and the free heel
    touches the floor; push back up."""
    k = L(0.0, 1.0)
    h = 0.31 * c.S
    R_ = c.foot(c.hw * 0.15, 0.0, 6)
    R_["ball"] = R_["ball"] + np.array([0, 0, h])
    R_["surf"] = h
    a0 = np.array([-c.hw * 1.35, 0.03, h + 0.10])
    a1 = np.array([-c.hw * 1.45, 0.16 * c.S, 0.098])
    legs = {"R": R_, "L": dict(ankle=a0 + (a1 - a0) * k, fdir=unit(np.array([0, 1.0, -0.12 + 0.40 * k])), fup=unit(np.array([0, 0.12 - 0.4 * k, 1.0])), pole=np.array([-0.1, 1.0, 0.2]))}
    arms = arm_ik(lambda D, Hp, c_, sd: fam.shoulder(D, Hp, c, sd) + unit(np.array([-SIDES[sd] * 0.08, 0.25 + 0.75 * k, -0.95 + 0.80 * k])) * c.Lp * 0.93, (0, 0.1, 1), (0.8, -0.6, -0.5), key="palm", curl=0.2, fing=(0, 1, -0.3))
    fr = c.stand(legs, pz=c.pz * (0.985 - 0.372 * k) + h, px=c.hw * 0.05 - 0.02 * k, py=(-0.01 - 0.175 * k) * c.S, pel=(3 + 33 * k, 3 * k, 0), neck=(-14 * k, 0, 0), arms=arms, balance=None, reach=False, planted=("R",),
                 equip=[E("plyo_box", (0.115 * c.S, 0.02, 0), eid="box", size=(0.36, 0.52, h))])
    return fr


@x("lateral-step-up")
def side_step_up(c, t, L, row):
    """Side-on to the box with the near foot on it: that leg drives the body up until it stands on the box, the other foot comes up
    beside it."""
    k = L(0.0, 1.0)
    h, bx = 0.42 * c.S, 0.40 * c.S
    up, st = _ez(0.0, 0.92, k), _ez(0.25, 1.0, k)
    R_ = c.foot(bx, 0.0, 8)
    R_["ball"] = R_["ball"] + np.array([0, 0, h])
    R_["surf"] = h
    p0, p1 = np.array([-c.hw * 0.4, 0.0, 0.0]), np.array([bx - 2 * c.hw * 0.62, 0.0, h])
    p = p0 + (p1 - p0) * st + Z * 0.10 * math.sin(math.pi * st)
    L_ = c.foot(float(p[0]), 0.0, 6, 30 * math.sin(math.pi * st))
    L_["ball"] = L_["ball"] + np.array([0, 0, float(p[2])])
    L_["surf"] = 0.0 if st < 0.02 else h
    return c.stand({"L": L_, "R": R_}, pz=c.pz * 0.985 * (1 - up) + (c.pz * 0.985 + h) * up - 0.02 * (1 - up), px=(0.06 + (bx - c.hw * 0.62 - 0.06) * up), py=-0.03, pel=(6 + 14 * math.sin(math.pi * min(1, k * 1.2)) * (1 - k), 4 * math.sin(math.pi * k), 0), hold="hips", balance=None, reach=False,
                   planted=("R",) if st > 0.01 else ("L", "R"), equip=[E("plyo_box", (bx + 0.02, 0.02, 0), eid="box", size=(0.50, 0.56, h))])


@x("step-up-with-knee-raise")
def step_up_knee(c, t, L, row):
    """The whole foot on the box: its heel drives the body up until that leg is straight, while the other knee rises to hip height."""
    k = L(0.0, 1.0)
    h, by = 0.42 * c.S, 0.40 * c.S
    up, st = _ez(0.0, 0.85, k), _ez(0.10, 1.0, k)
    R_ = c.foot(c.hw * 0.40, by, 6)
    R_["ball"] = R_["ball"] + np.array([0, 0, h])
    R_["surf"] = h
    a0 = np.array([-c.hw * 0.45, -0.06, 0.085])
    pz1 = c.pz * 0.985 + h
    a1 = np.array([-c.hw * 0.40, by + 0.36 * c.S, pz1 - 0.47 * c.S])
    a = a0 * (1 - st) + a1 * st + np.array([0, -0.13, 0.19]) * c.S * math.sin(math.pi * st)
    if st < 1e-3:
        L_ = c.foot(-c.hw * 0.45, -0.06, 6, 10)
    else:
        L_ = dict(ankle=a, fdir=unit(np.array([0, 1.0, -0.9 * math.sin(math.pi * st) - 0.12])), fup=unit(np.array([0, 0.9 * math.sin(math.pi * st) + 0.12, 1.0])), pole=np.array([-0.05, 1.0, 0.45]))
    arms = dict(arm_fk((0.12, -0.45 * k + 0.25 * (1 - k), -1), elbow=30 + 50 * k, curl=0.5, thumb="neutral", bend=(0, 1, 0.2), sides="L"), **arm_fk((0.12, 0.60 * k - 0.15 * (1 - k), -1), elbow=30 + 55 * k, curl=0.5, thumb="neutral", bend=(0, 1, 0.2), sides="R"))
    return c.stand({"L": L_, "R": R_}, pz=(c.pz * 0.955) * (1 - up) + pz1 * up, px=c.hw * 0.18 * up, py=0.10 * c.S + (by - 0.10 * c.S) * up, pel=(14 - 12 * up, 0, 0), arms=arms, balance=None, reach=False, planted=("R",), equip=[E("plyo_box", (0, by + 0.10, 0), eid="box", size=(0.6, 0.5, h))])


@x("landmine-sumo-squat")
def landmine_sumo(c, t, L, row):
    """Wide stance over the end of the bar, both hands on it, arms straight between the legs: down with a flat back and up."""
    k = L(0.0, 1.0)

    def pt(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, sd)
        p = fam.sh_mid(D, Hp, c) + np.array([SIDES[sd] * 0.03, (0.13 + 0.02 * k) * c.S, 0.0])
        v = p - sh
        p[2] = sh[2] - math.sqrt(max((c.Lh * 0.985) ** 2 - v[0] ** 2 - v[1] ** 2, 0.01))
        return p
    arms = arm_ik(pt, (0, 0.35, 1), (0.9, -0.8, -0.2), curl=0.9)
    legs = c.feet(w=c.hw * 2.6, toe=38)
    fr = c.stand(legs, hk=0.955 - 0.335 * k, pel=(6 + 20 * k, 0, 0), neck=(-8 * k, 0, 0), arms=arms, balance="com")
    return _with_eq(fr, _landmine(c, lambda D, Hp: 0.5 * (pt(D, Hp, c, "L") + pt(D, Hp, c, "R"))))


@x("landmine-squat-to-press")
def landmine_thruster(c, t, L, row):
    """The end of the bar at the chest in both hands: squat, then drive up and press the bar up and forward until the arms are
    straight."""
    k = L(0.0, 1.0)
    st, pr = _ez(0.0, 0.70, k), _ez(0.42, 1.0, k)

    def pt(D, Hp, c_, sd):
        a = c.lmk(D, Hp, "chest_hi") + D[c.r.bi("spine01")] @ (np.array([SIDES[sd] * 0.03, 0.135, 0.02]) * c.S)
        b = fam.sh_mid(D, Hp, c) + unit(np.array([0.0, 0.72, 0.80])) * c.Lh * 0.90 + X * SIDES[sd] * 0.03
        return a + (b - a) * pr
    arms = arm_ik(pt, (0, 0.5, 1), lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.7, -0.3, -1.0]), curl=0.9)
    fr = c.stand(c.feet(w=c.hw * 1.45, toe=18), hk=0.56 + 0.43 * st, pel=(30 - 20 * st, 0, 0), neck=(-10 * (1 - st) - 6 * pr, 0, 0), arms=arms, balance="com")
    return _with_eq(fr, _landmine(c, lambda D, Hp: 0.5 * (pt(D, Hp, c, "L") + pt(D, Hp, c, "R"))))


@x("treadmill")
def treadmill_walk(c, t, L, row):
    """A brisk walk on the raised belt, tall, arms swinging, from heel to toe (cycle)."""
    from .tpl_x67 import brisk_walking
    fr = brisk_walking(c, t, L, row)
    b0 = fr.build
    z = 0.1405                                                           # the belt

    def build():
        c.adj = c.adj + np.array([0, 0, z])
        try:
            spec, eq, ex = b0()
        finally:
            c.adj = c.adj - np.array([0, 0, z])
        for sd in "LR":
            l = dict(spec["leg"][sd])
            for q in ("ball", "ankle"):
                if q in l:
                    l[q] = np.asarray(l[q], float) + np.array([0, 0, z])
            if "surf" in l:
                l["surf"] = l["surf"] + z
            spec["leg"][sd] = l
        return spec, list(eq) + [E("treadmill", (0, 0.0, 0), eid="tm")], ex
    fr.build = build
    fr.settle = []
    return fr


@x("weighted-wall-sit")
def plate_wall_sit(c, t, L, row):
    """Back against the wall, thighs level, a plate lying on the thighs near the hips, the hands resting on it."""
    fr = _run("wall_sit", c, t, L, row, name_en="Wall Sit", equipment="wall ; wall ; seated")
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        q = _legpts(c, spec)
        D, Hp = c.torso(spec)
        hip, kn = 0.5 * (q["L"][0] + q["R"][0]), 0.5 * (q["L"][1] + q["R"][1])
        u = unit(kn - hip)
        n = unit(np.cross(X, u))
        n = n if n[2] > 0 else -n
        m = hip + u * 0.235 * c.S + n * 0.105 * c.S
        M = np.stack([X, n, np.cross(X, n)], axis=1)
        spec["arm"] = {sd: dict(palm=m + X * SIDES[sd] * 0.105 + n * 0.022 + u * 0.01, thumb=-X * SIDES[sd], fing=unit(u + n * 0.02), pole=np.array([SIDES[sd] * 0.7, -0.7, 0.1]), curl=0.08) for sd in "LR"}
        return spec, list(eq) + [E("plate_held", m, M, eid="pl", dyn=True, r=0.165, th=0.036)], ex
    fr.build = build
    return fr
