"""6.0, third look: moves whose line of pull or whose arm path was not the one of their own steps (which side the cable
comes from, hands that meet, a band held behind the shoulder blades).  Same register as tpl_x54."""
from .templates import E, H, seg, X, Y, Z, np, math, SIDES, REG
from .poses import SOLE, SKIN_FLOOR, body_rot
from .rig import unit
from . import fam, kit
from .fam import arm_fk, arm_ik, legs_fk, BENCH_H
from .tpl_x54 import x as _x, _with_eq, _stand, side_plank_x
from .tpl_x61 import _ez, _cyc, _prone
from .tpl_floor import MAT, kneeling, supine_knees, supine_legs, palms_floor, bridge_palms, side_lying, side_arms


def x(*keys):
    """Registers a drawing; a body on the floor rests on its trunk and legs, never on the hands (a hand has a fixed place on the
    floor, so it must not push the body up)."""
    def deco(fn):
        def f(c, t, L, row):
            fr = fn(c, t, L, row)
            if not getattr(fr, "arms_rest", False):
                fr.settle = [("floor_part", c._region("noarms"), s[1]) if s[0] == "floor" else s for s in fr.settle]
            return fr
        f.__name__, f.__doc__ = fn.__name__, fn.__doc__
        return _x(*keys)(f)
    return deco


def _around(c, a, sd, out=0.105, back=-0.02, down=-0.03):
    """A line from a point behind to the hand that is led round the outside of the shoulder instead of through the body."""
    s = SIDES[sd]
    a = np.asarray(a, float)

    def f(p, D, Hp, cx):
        q = fam.shoulder(D, Hp, c, sd) + np.array([s * out, back, down]) * c.S
        g = np.asarray(p[f"grip{sd}"], float)
        u = min(0.97, max(0.05, (q[1] - a[1]) / max(g[1] - a[1], 1e-6)))
        m = a + (g - a) * u
        return m if m[0] * s >= q[0] * s else np.array([q[0], q[1], 0.5 * (q[2] + m[2])])
    return f


def _fly_arms(c, b, drop=0.05, reach=0.93, sides="LR", rise=0.0):
    """Nearly straight arms, thumbs up, turned `b` degrees out from straight ahead (negative: past the midline)."""
    b = math.radians(b)

    def tgt(D, Hp, c_, sd):
        R0 = D[c.r.bi("spine01")]
        return fam.shoulder(D, Hp, c, sd) + R0 @ (np.array([SIDES[sd] * math.sin(b), math.cos(b), 0.0]) * c.Lh * reach) + Z * (-drop + (rise if sd == "R" else 0.0)) * c.S
    return arm_ik(tgt, (0, 0, 1), lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.7, -1.0, -0.35]), curl=0.88, sides=sides)


@x("band-pec-fly")
def band_pec_fly(c, t, L, row):
    """The band is fixed behind at chest height: from wide open arms the hands meet in an arc in front of the chest."""
    b = L(80, 0) - L(0, 1) * math.degrees(math.asin(min(0.6, (c.sw * 0.5 - 0.045) / (c.Lh * 0.93))))
    an = np.array([0.0, -1.25 * c.S, c.z_sh - 0.09])
    eq = [E("band_anchor", an * np.array([1, 1, 0]) - np.array([0, 0.04, 0]), eid="post", h=float(an[2]))]
    for sd in "LR":
        w = _around(c, an, sd)
        eq += [seg(f"band{sd}a", an, w, 0.008, "band"), seg(f"band{sd}b", w, f"grip{sd}", 0.008, "band")]
    return c.stand(c.feet(w=c.hw * 1.15, toe=8, split=0.34 * c.S), hk=0.965, pel=(5, 0, 0), arms=_fly_arms(c, b), equip=eq, balance="com")


@x("band-single-arm-fly")
def band_one_fly(c, t, L, row):
    """Side-on to the anchor, the end in the near hand: the arm sweeps across to the midline."""
    b = L(78, 0) - L(0, 1) * math.degrees(math.asin(min(0.6, (c.sw * 0.5) / (c.Lh * 0.93))))
    an = np.array([1.30 * c.S, -0.12, c.z_sh - 0.09])
    arms = dict(fam.hand_on_hip(c, sides="L"))
    arms.update(_fly_arms(c, b, sides="R"))
    eq = [E("band_anchor", an * np.array([1, 1, 0]) + np.array([0.04, 0, 0]), eid="post", h=float(an[2])), seg("band", an, "gripR", 0.008, "band")]
    return c.stand(c.feet(w=c.hw * 1.35, toe=8), hk=0.975, pel=(2, 0, 0), arms=arms, equip=eq, balance="com")


@x("cable-rear-delt-fly")
def cable_rear_fly(c, t, L, row):
    """Between two pulleys at shoulder height with the cables crossed (left cable in the right hand): the arms open out and
    back until they are in line with the body."""
    k = L(0.0, 1.0)
    arms = _fly_arms(c, -22 + 112 * k, drop=0.03, reach=0.95, rise=0.075)
    pul = {sd: np.array([-SIDES[sd] * 1.12 * c.S, 0.80 * c.S, c.z_sh + 0.09 + (0.06 if sd == "R" else -0.06)]) for sd in "LR"}
    eq = []
    for sd in "LR":
        eq += kit.cable_kit(None, "d", sides=sd, tower=True, pulleys={sd: pul[sd]}, eid=f"x{sd}", face=np.array([SIDES[sd], -0.35, 0.0]))
    return c.stand(c.feet(w=c.hw * 1.25, toe=8, split=0.10 * c.S), hk=0.975, pel=(3, 0, 0), arms=arms, equip=eq, balance="com")


@x("band-superman-press")
def band_superman(c, t, L, row):
    """Face down, chest and legs held just off the mat, a light band behind the shoulder blades: the hands press from beside
    the shoulders straight forward and come back."""
    k = L(0.0, 1.0)
    legs = {sd: dict(thigh=np.array([SIDES[sd] * 0.06, -1, 0.15]), knee=4, kbend=np.array([0, 0, 1]), fdir=np.array([0, -1, -0.45])) for sd in "LR"}

    def tgt(D, Hp, c_, sd):
        R0 = D[c.r.bi("spine01")]
        up = R0 @ Z            # towards the head
        s = SIDES[sd]
        sh = fam.shoulder(D, Hp, c, sd)
        a = sh + X * s * 0.2 * c.S + up * 0.05 * c.S + Z * 0.005          # beside the shoulders, the elbows by the ribs
        b = sh + X * s * 0.02 * c.S + up * c.Lh * 0.95 + Z * 0.02
        return a + (b - a) * k
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: -SIDES[sd] * X, lambda D, Hp, c_, sd: np.array([SIDES[sd] * (0.25 + 0.75 * k), -1.0 + 0.25 * k, 0.12]), curl=0.9, fing=lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ Z)      # (the fist goes on where the forearm points)

    def blade(sd):
        s = SIDES[sd]

        def f(p, D, Hp, cx):
            R0 = D[c.r.bi("spine01")]
            return fam.shoulder(D, Hp, c, sd) - X * s * 0.035 * c.S - (R0 @ Y) * 0.095 * c.S - (R0 @ Z) * 0.05 * c.S
        return f

    def over(sd):                                  # with the arm folded the band lies over the sleeve on its way to the hand
        def f(p, D, Hp, cx):
            a, g = blade(sd)(p, D, Hp, cx), np.asarray(p[f"grip{sd}"], float)
            return a + (g - a) * 0.3 + Z * 0.03 * c.S * max(0.0, 1 - k / 0.5) ** 2
        return f
    eq = [seg("bandM", blade("L"), blade("R"), 0.008, "band")]
    eq += [seg(f"bandO{sd}", blade(sd), over(sd), 0.008, "band") for sd in "LR"] + [seg(f"band{sd}", over(sd), f"grip{sd}", 0.008, "band") for sd in "LR"]
    return _with_eq(_prone(c, arms, legs=legs, chest=16, neck=-12), eq)


# ================================================================== arms and shoulders
def _elbow_of(c, sh, hand, pole, sd="R"):
    """Where the elbow of a bent arm is (two bones, hand point at the wrist side of the fist)."""
    dm = c.r.dims[sd]
    a, b = dm["L1"], float(np.linalg.norm(c.r.joint(f"wrist.{sd}") - c.r.joint(f"lowerarm01.{sd}")))
    d = hand - sh
    n = min(max(float(np.linalg.norm(d)), abs(a - b) + 1e-3), a + b - 1e-3)
    u = unit(d)
    al = (a * a - b * b + n * n) / (2 * n)
    h = math.sqrt(max(a * a - al * al, 0.0))
    p = pole - u * float(pole @ u)
    return sh + u * al + unit(p) * h


@x("dynamic-chest-stretch")
def dyn_chest(c, t, L, row):
    """Straight arms at shoulder height swing from crossed in front of the chest out to the sides and a little back."""
    return _stand(c, t, L, arms=_fly_arms(c, L(-34, 104), drop=0.03, reach=0.97, rise=0.07 * L(1.0, 0.0)), legs=c.feet(w=c.hw * 1.35, toe=8), spine=(L(4, -7), 0, 0))


@x("standing-biceps-stretch")
def biceps_stretch(c, t, L, row):
    """Hands joined behind the back, elbows straight: the arms rise back until the front of the shoulders stretches."""
    a = math.radians(L(16, 46))

    def tgt(D, Hp, c_, sd):
        R0 = D[c.r.bi("spine01")]
        m = fam.sh_mid(D, Hp, c) + R0 @ np.array([0.0, -math.sin(a), -math.cos(a)]) * c.Lh * 0.955
        return m + X * SIDES[sd] * 0.035
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: np.array([0.0, -math.cos(a), math.sin(a)]) * -1.0, lambda D, Hp, c_, sd: np.array([SIDES[sd] * 1.0, -0.4, 0.0]), curl=0.75)
    return _stand(c, t, L, arms=arms, legs=c.feet(w=c.hw * 1.0, toe=6), pel=(0, 0, 0), spine=(L(0, -8), 0, 0), neck=(L(0, 4), 0, 0))


@x("triceps-stretch")
def triceps_stretch(c, t, L, row):
    """The right arm overhead with the elbow bent and the palm behind the neck; the left hand holds that elbow and draws it
    gently towards the head."""
    k = L(0.0, 1.0)

    def back(D, Hp):
        R0 = D[c.r.bi("spine01")]
        return c.J(D, Hp, "neck01") + R0 @ (np.array([0.045 - 0.02 * k, -0.112, -0.035 - 0.03 * k]) * c.S)

    def pole(D):
        return D[c.r.bi("spine01")] @ np.array([0.55 - 0.42 * k, 0.12, 1.0])
    R = arm_ik(lambda D, Hp, c_, sd: back(D, Hp), lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([-0.2, 0.0, -1.0]), lambda D, Hp, c_, sd: pole(D), key="palm", curl=0.2,
               fing=lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([-0.55, 0.0, -1.0]), sides="R")

    def onelbow(D, Hp, c_, sd):
        e = _elbow_of(c, fam.shoulder(D, Hp, c, "R"), back(D, Hp), pole(D))
        return e + D[c.r.bi("spine01")] @ (np.array([-0.012, 0.0, 0.055]) * c.S)
    Lh = arm_ik(onelbow, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([0.0, 1.0, 0.0]), lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([-1.0, -0.8, 0.2]), key="palm", curl=0.45,
                fing=lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([1.0, 0.0, -0.1]), sides="L")
    return _stand(c, t, L, arms=dict(R, **Lh), legs=c.feet(w=c.hw * 1.25, toe=8), neck=(6, 0, 0))


@x("wrist-extension-stretch")
def wrist_ext_stretch(c, t, L, row):
    """The right arm straight in front, palm down, the hand hanging down: the left hand presses its back towards the body."""
    return _wrist_stretch(c, t, L, down=True)


@x("wrist-flexor-stretch")
def wrist_flex_stretch(c, t, L, row):
    """The right arm straight in front, palm away and fingers up: the left hand draws the fingers back."""
    return _wrist_stretch(c, t, L, down=False)


def _wrist_stretch(c, t, L, down):
    k = L(0.0, 1.0)
    a = math.radians(52 + 26 * k)

    reach = (c.r.dims["R"]["L1"] + float(np.linalg.norm(c.r.joint("wrist.R") - c.r.joint("lowerarm01.R")))) * 0.985

    def wrist(D, Hp):
        return fam.shoulder(D, Hp, c, "R") + unit(np.array([-0.24, 1.0, -0.05])) * reach
    s = -1.0 if down else 1.0
    f = np.array([0.0, math.cos(a), s * math.sin(a)])
    R = arm_ik(lambda D, Hp, c_, sd: wrist(D, Hp) + f * 0.085 * c.S, (-1, 0, 0), (0.5, -0.4, -1.0), key="palm", curl=0.06, fing=tuple(f), sides="R")
    n = np.array([0.0, s * math.sin(a), -math.cos(a)]) * (1.0 if not down else -1.0)      # out of the side the other hand lies on

    def press(D, Hp, c_, sd):
        return wrist(D, Hp) + f * 0.112 * c.S + unit(n) * 0.030 * c.S + X * -0.012
    Lh = arm_ik(press, (0, 0, 1), (0.9, 0.1, -0.7), key="palm", curl=0.35, fing=(-1, 0.1, 0.0), sides="L")
    return _stand(c, t, L, arms=dict(R, **Lh), pel=(2, 0, 5), spine=(0, 0, 20), neck=(0, 0, -14))


@x("bayesian-cable-curl")
def bayesian_curl(c, t, L, row):
    """Facing away from a low pulley, one foot forward, the upper arm a little behind the body: the right hand curls the
    handle to the shoulder without moving the elbow."""
    pul = np.array([0.22 * c.S, -1.05 * c.S, 0.15])
    arms = dict(arm_fk((0.10, -0.42, -1.0), elbow=L(12, 136), bend=(0, 1, 0.1), thumb="sup", curl=0.9, sides="R"), **arm_fk((0.14, 0.06, -1), elbow=14, sides="L"))
    return c.stand(c.feet(w=c.hw * 1.1, toe=8, split=0.34 * c.S), hk=0.975, pel=(5, 0, 0), arms=arms, balance="com",
                   equip=kit.cable_kit(pul, "d", sides="R", pulleys={"R": pul}, eid="c"))


@x("single-arm-cable-biceps-curl")
def one_cable_curl(c, t, L, row):
    """Facing the low pulley: the right hand curls a single handle to the shoulder, palm up."""
    pul = np.array([0.20 * c.S, 0.95 * c.S, 0.15])
    arms = dict(arm_fk((0.10, 0.02, -1.0), elbow=L(10, 134), bend=(0, 1, 0), thumb="sup", curl=0.9, sides="R"), **fam.hand_on_hip(c, sides="L"))
    return _stand(c, t, L, arms=arms, legs=c.feet(w=c.hw * 1.15, toe=8), equip=kit.cable_kit(pul, "d", sides="R", pulleys={"R": pul}, eid="c"))


@x("cable-rope-hammer-curl")
def rope_hammer(c, t, L, row):
    """Facing the low pulley with a rope, palms facing each other: the elbows stay by the sides while the rope ends come up."""
    pul = np.array([0.0, 0.95 * c.S, 0.15])
    k = L(0.0, 1.0)
    a = math.radians(29 + 103 * k)

    def tgt(D, Hp, c_, sd):
        R0 = D[c.r.bi("spine01")]
        s = SIDES[sd]
        e = fam.shoulder(D, Hp, c, sd) + R0 @ unit(np.array([s * 0.04, 0.07, -1.0])) * c.r.dims[sd]["L1"]
        g = e + R0 @ (np.array([0.0, math.sin(a), -math.cos(a)])) * (c.Lh - c.r.dims[sd]["L1"]) * 0.99
        g[0] = s * (0.085 + 0.05 * k) * c.S
        return g
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: np.array([0.0, math.cos(a), math.sin(a)]), (0.15, -1.0, -0.4), curl=0.9)
    return _stand(c, t, L, arms=arms, legs=c.feet(w=c.hw * 1.15, toe=8), equip=kit.cable_kit(pul, "rope", eid="c"))


@x("dumbbell-drag-pause-curl")
def db_drag_pause(c, t, L, row):
    return REG["barbell_curl"].fn(c, t, L, dict(row, key="dumbbell-drag-curl", name_en="Dumbbell Drag Curl", equipment="dumbbell pair ; standing ; supinated"))


@x("dumbbell-no-money-curl")
def no_money(c, t, L, row):
    """Elbows bent 90 degrees at the sides, palms up: the forearms turn out to the sides and the shoulder blades squeeze."""
    a = math.radians(L(2, 68))
    arms = arm_fk((0.05, 0.02, -1), elbow=90, bend=(math.sin(a), math.cos(a), 0), thumb=(math.cos(a), -math.sin(a), 0), curl=0.88)
    return _stand(c, t, L, arms=arms, equip=[H("dumbbell", "L"), H("dumbbell", "R")])


@x("waiter-curl")
def waiter_curl(c, t, L, row):
    """One dumbbell upright, its top plate on both open palms: from in front of the thighs up to the chest."""
    k = L(0.0, 1.0)
    a = math.radians(36 + 88 * k)

    def mid(D, Hp):
        R0 = D[c.r.bi("spine01")]
        e = fam.sh_mid(D, Hp, c) + R0 @ np.array([0.0, 0.05, -1.0]) * c.r.dims["R"]["L1"]
        return e + R0 @ np.array([0.0, math.sin(a), -math.cos(a)]) * (c.Lp - c.r.dims["R"]["L1"]) * 0.96
    arms = arm_ik(lambda D, Hp, c_, sd: mid(D, Hp) + X * SIDES[sd] * 0.045 * c.S, lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.35, 1.0, 0.0]), (1.0, 0.1, -0.3), key="palm", curl=0.12,
                  fing=lambda D, Hp, c_, sd: np.array([-SIDES[sd] * 1.0, 0.45, 0.02]))
    fr = _stand(c, t, L, arms=arms)

    def bell(spec, eq, ex):
        D, Hp = c.torso(spec)
        return [E("dumbbell", mid(D, Hp) - Z * (0.055 * c.S), R=fam.ry(90), eid="db", dyn=True)]
    return _with_eq(fr, bell)


@x("around-the-worlds")
def around_worlds(c, t, L, row):
    """Flat on the bench, palms up: light dumbbells travel from beside the thighs in a wide arc out to the sides and up past
    the head, and back the same way."""
    a = math.radians(L(14, 160))

    def tgt(D, Hp, c_, sd):
        s = SIDES[sd]
        sh = fam.shoulder(D, Hp, c, sd)
        return sh + np.array([s * math.sin(a), math.cos(a), 0.0]) * c.Lh * 0.945 + Z * (0.035 + 0.05 * abs(math.cos(a))) * c.S
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: np.array([SIDES[sd] * math.cos(a), -math.sin(a), 0.0]), lambda D, Hp, c_, sd: np.array([-0.0, 0.0, -1.0]) + np.array([SIDES[sd] * math.sin(a), math.cos(a), 0]) * 0.1, curl=0.88)
    return fam.supine_on_bench(c, "flat", arms=arms, hold_eq=[H("dumbbell", "L"), H("dumbbell", "R")])


# ================================================================== cables and bands
def _band_press(c, t, L, zpost, up, one=False):
    """Facing away from the anchor in a split stance: from beside the chest the hands press forward (up: slope of the press)."""
    k = L(0.0, 1.0)

    def tgt(D, Hp, c_, sd):
        R0 = D[c.r.bi("spine01")]
        s = SIDES[sd]
        sh = fam.shoulder(D, Hp, c, sd)
        a = sh + R0 @ (np.array([s * 0.085, 0.10, -0.125]) * c.S)
        b = sh + unit(np.array([-s * (0.17 if not one else 0.10), 1.0, up])) * c.Lh * 0.985
        return a + (b - a) * k + Z * 0.0
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: np.array([-SIDES[sd] * 1.0, 0.0, 0.25]), lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.9, -0.8, -0.55]), curl=0.88, sides="R" if one else "LR")
    if one:
        arms.update(fam.hand_on_hip(c, sides="L"))
    an = np.array([0.0, -1.30 * c.S, zpost])
    eq = [E("band_anchor", an * np.array([1, 1, 0]) - np.array([0, 0.04, 0]), eid="post", h=float(an[2]))]
    for sd in ("R" if one else "LR"):
        w = _around(c, an, sd, out=0.135, down=-0.09)
        eq += [seg(f"band{sd}a", an, w, 0.008, "band"), seg(f"band{sd}b", w, f"grip{sd}", 0.008, "band")]
    return c.stand(c.feet(w=c.hw * 1.15, toe=8, split=(-0.36 if one else 0.36) * c.S), hk=0.965, pel=(7, 0, 0), arms=arms, equip=eq, balance="com")      # (one hand: the other foot in front)


@x("band-chest-press")
def band_press_mid(c, t, L, row):
    return _band_press(c, t, L, c.z_sh - 0.16, -0.05)


@x("band-standing-incline-chest-press")
def band_press_up(c, t, L, row):
    return _band_press(c, t, L, 0.14, 0.48)


@x("band-single-arm-incline-chest-press")
def band_press_up1(c, t, L, row):
    return _band_press(c, t, L, 0.14, 0.48, one=True)


@x("band-standing-decline-chest-press")
def band_press_down(c, t, L, row):
    return _band_press(c, t, L, c.z_sh + 0.28, -0.34)


@x("incline-cable-chest-press")
def incline_cable_press(c, t, L, row):
    """On an incline bench between two low pulleys: the handles press from beside the upper chest up and slightly together."""
    arms, _ = fam.press_db(c, L(0, 1), "bench", thumb_mode="pro")
    pul = {sd: np.array([SIDES[sd] * 0.98 * c.S, -0.30, 0.16]) for sd in "LR"}
    eq = []
    for sd in "LR":
        eq += kit.cable_kit(None, "d", sides=sd, tower=True, pulleys={sd: pul[sd]}, eid=f"x{sd}", face=np.array([-SIDES[sd], 0.0, 0.0]))
    return fam.supine_on_bench(c, "incline", 32, arms=arms, extra_eq=eq)


@x("cable-crossover-lat-pulldown")
def kneel_pulldown(c, t, L, row):
    """Kneeling tall between two high pulleys with the arms up in a V: the elbows drive down to the sides until the handles
    are beside the shoulders."""
    k = L(0.0, 1.0)

    def tgt(D, Hp, c_, sd):
        s = SIDES[sd]
        sh = fam.shoulder(D, Hp, c, sd)
        a = sh + unit(np.array([s * 0.62, 0.06, 1.0])) * c.Lh * 0.965
        b = sh + np.array([s * 0.16, 0.10, 0.045]) * c.S
        m = np.array([s * 0.10, 0.03, 0.0]) * math.sin(math.pi * k)
        return a + (b - a) * k + m
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: np.array([-SIDES[sd] * (1.0 - 0.5 * k), -0.8 * k, 0.15]), lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.75, 0.10, -1.0]), curl=0.9)
    pul = {sd: np.array([SIDES[sd] * 1.02 * c.S, 0.16, 2.10]) for sd in "LR"}
    eq = []
    for sd in "LR":
        eq += kit.cable_kit(None, "d", sides=sd, tower=True, pulleys={sd: pul[sd]}, eid=f"x{sd}", face=np.array([-SIDES[sd], 0.0, 0.0]))
    return kneeling(c, t, L, row, arms=arms, equip=eq, pitch=2, spine=(L(0, -4), 0, 0))


@x("plate-loaded-lat-pulldown")
def lever_pulldown(c, t, L, row):
    """Thighs locked under the pad: two loaded levers come down from above until the handles are at chin height."""
    k = L(0.0, 1.0)

    def tgt(D, Hp, c_, sd):
        s = SIDES[sd]
        sh = fam.shoulder(D, Hp, c, sd)
        a = sh + unit(np.array([s * 0.22, 0.24, 1.0])) * c.Lh * 0.965
        b = sh + np.array([s * 0.10, 0.20, 0.06]) * c.S
        return a + (b - a) * k + Y * 0.07 * math.sin(math.pi * k)
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: np.array([-SIDES[sd], -0.35 * k, 0.0]), lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.6, 0.15, -1.0]), curl=0.9)
    lg = {sd: dict(ball=np.array([SIDES[sd] * 0.18 * c.S, 0.48 * c.S, SOLE]), yaw=10, heel=0, pole=np.array([SIDES[sd] * 0.2, 1, 0.6])) for sd in "LR"}
    piv = {sd: np.array([SIDES[sd] * 0.36, 1.02, 1.86]) for sd in "LR"}
    eq = [E("lat_station", (0, 0, 0), eid="lat")]
    for sd in "LR":
        s = SIDES[sd]
        eq.append(seg(f"lever{sd}", piv[sd], f"grip{sd}", 0.022, "frame"))

        def back(p, D, Hp, cx, sd=sd):
            return piv[sd] + unit(piv[sd] - np.asarray(p[f"grip{sd}"], float)) * 0.34
        eq.append(seg(f"tail{sd}", piv[sd], back, 0.022, "frame"))
        eq.append(lambda D, Hp, cx, ex, sd=sd, b=back: E("plate_held", b({f"grip{sd}": tgt(D, Hp, cx, sd)}, D, Hp, cx) + X * SIDES[sd] * 0.045, fam.rz(90), eid=f"plate{sd}", dyn=True, r=0.20, th=0.05))
    eq += [seg("beam", piv["L"], piv["R"], 0.026, "frame"), seg("post", np.array([0, 1.02, 1.86]), np.array([0, 1.02, 0.02]), 0.035, "frame"), seg("pfoot", np.array([-0.32, 1.02, 0.03]), np.array([0.32, 1.02, 0.03]), 0.03, "frame"),
           seg("prail", np.array([0, 0.50, 0.03]), np.array([0, 1.02, 0.03]), 0.03, "frame")]
    return fam.seated(c, seat_h=0.52, seat_y=0.0, pitch=L(-3, -10), arms=arms, legs=lg, equip=eq)


@x("cable-y-raise")
def cable_y(c, t, L, row):
    """Between two low pulleys, each hand holds the handle of the other side: from crossed in front of the thighs the arms sweep
    out and up into a Y."""
    k = L(0.0, 1.0)
    a, w = math.radians(10 + 140 * k), -0.20 + 0.78 * k

    def tgt(D, Hp, c_, sd):
        s = SIDES[sd]
        d = np.array([s * w, 0.18 + 0.75 * math.sin(a), -math.cos(a)])
        return fam.shoulder(D, Hp, c, sd) + unit(d) * c.Lh * 0.96 + Y * (0.05 if sd == "R" else 0.0) * (1 - k)
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: np.array([SIDES[sd] * (0.25 * k), math.cos(a) * 0.9 + 0.1, math.sin(a) + 0.35]), lambda D, Hp, c_, sd: np.array([SIDES[sd], -0.6, -0.15]), curl=0.9)
    pul = {sd: np.array([-SIDES[sd] * 1.02 * c.S, (0.40 if sd == "R" else 0.34) * c.S, 0.15]) for sd in "LR"}
    eq = []
    for sd in "LR":
        eq += kit.cable_kit(None, "d", sides=sd, tower=True, pulleys={sd: pul[sd]}, eid=f"x{sd}", face=np.array([SIDES[sd], 0.0, 0.0]))
    return _stand(c, t, L, arms=arms, legs=c.feet(w=c.hw * 1.25, toe=8), equip=eq)


@x("dowel-shoulder-external-rotation")
def dowel_er(c, t, L, row):
    """The right elbow bent at the side with one end of the stick in the hand; the left hand holds the other end and pushes, so
    that the right forearm turns outward."""
    a = math.radians(L(-6, 52))
    R = arm_fk((0.05, 0.0, -1), elbow=88, bend=(math.sin(a), math.cos(a), 0), thumb=(-math.cos(a) * 0.3, math.sin(a) * 0.3, 1.0), curl=0.85, sides="R")

    def left(D, Hp, c_, sd):
        e = fam.shoulder(D, Hp, c, "R") - Z * c.r.dims["R"]["L1"]
        h = e + np.array([math.sin(a), math.cos(a), 0.0]) * (c.Lh - c.r.dims["R"]["L1"])
        return h + unit(np.array([-1.0, -0.10 - 0.35 * math.sin(max(a, 0)), 0.02])) * 0.50 * c.S
    Lh = arm_ik(left, (0, 0, 1), (0.9, -0.6, -0.8), curl=0.85, sides="L")
    return _stand(c, t, L, arms=dict(R, **Lh), equip=[seg("stick", lambda p, D, Hp, cx: np.asarray(p["gripL"], float) + unit(np.asarray(p["gripL"], float) - np.asarray(p["gripR"], float)) * 0.05,
                                                          lambda p, D, Hp, cx: np.asarray(p["gripR"], float) + unit(np.asarray(p["gripR"], float) - np.asarray(p["gripL"], float)) * 0.035, 0.013, "wood")])


@x("cable-hip-abduction")
def cable_abduct(c, t, L, row):
    """Side-on to the low pulley, the near hand on the frame, the strap on the far ankle: that straight leg moves out to the side
    away from the machine."""
    k = L(0.0, 1.0)
    a = math.radians(-3 + 33 * k)
    pul = np.array([-0.74 * c.S, 0.10, 0.16])
    legs = {"L": c.foot(-c.hw * 0.55, 0.0, 8), "R": dict(thigh=np.array([math.sin(a), 0.10 - 0.06 * k, -math.cos(a)]), knee=3, kbend=np.array([0, -1, 0]), fdir=np.array([0.15, 0.9, -0.25]))}
    gp = np.array([-0.70 * c.S, 0.10, 1.10 * c.S])                        # an upright grip on the column
    hold = arm_ik(lambda D, Hp, c_, sd: gp, (0, 0, 1), (-0.4, -1.0, -0.6), curl=0.9, sides="L")
    arms = dict(hold, **fam.hand_on_hip(c, sides="R"))
    base, R = kit.tower_at(pul, np.array([1.0, 0.0, 0.0]))
    grab = [seg("tg", gp - Z * 0.11, gp + Z * 0.11, 0.0165, "rubber")] + [seg(f"tb{q}", gp + Z * z_, gp + Z * z_ - X * 0.13 * c.S, 0.013, "frame") for q, z_ in enumerate((-0.10, 0.10))]
    fr = c.stand(legs, hk=0.99, px=-0.05, pel=(2, 3.5 + 1.5 * k, 0), arms=arms, balance=None, planted=("L",), equip=grab + [E("cable_tower", base, R=R, eid="tower", pulley_h=float(pul[2]))] + kit.ankle_cable(pul, "R"))
    q = min(1.0, max(0.0, k / 0.2))                                      # the hip is hitched a little, so that the straight leg clears the floor
    fr.free_clear = 0.014 * q * q * (3 - 2 * q)
    return fr


# ================================================================== on the floor
def _run(name, c, t, L, row, **kw):
    """Another template with other words."""
    return REG[name].fn(c, t, L, dict(row, **kw))


def _swap_arms(c, fr, arms, hold=None):
    """The same frame with other arms (specs, functions or the name of a hold)."""
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        a = dict(spec.get("arm") or {})
        if hold:
            h, e, _ = c.hold(hold, D, Hp)
            a.update(h)
            eq = list(eq) + list(e)
        for sd, A in (arms or {}).items():
            a[sd] = A(D, Hp, c) if callable(A) else A
        spec["arm"] = a
        return spec, eq, ex
    fr.build = build
    return fr


def _ball(y=0.0, r=0.33, x=0.0):
    return E("stability_ball", (x, y, 0), eid="sb", dyn=True, r=r) if r != 0.33 else E("stability_ball", (x, y, 0), eid="sb", dyn=True)


@x("stability-ball-roll-out")
def ball_rollout(c, t, L, row):
    """Kneeling, straight from the knees to the head, fists on the ball: it rolls away while the body leans and the arms open."""
    k = L(0.0, 1.0)
    a = math.radians(27 + 27 * k)
    r = c.r
    d = r.pc_rest - 0.5 * (r.joint("lowerleg01.R") + r.joint("lowerleg01.L"))
    ax = np.array([0.0, math.sin(a), math.cos(a)])
    pel = np.array([0.0, 0.0, 0.055]) + ax * float(np.linalg.norm(d[1:]))
    legs = {sd: dict(thigh=-ax + X * SIDES[sd] * 0.09, knee=90 - math.degrees(a), kbend=np.array([0, -1, 0.0]), fdir=np.array([0, -1, -0.25]), fup=np.array([0, 0.25, 1])) for sd in "LR"}
    by = (0.80 + 0.42 * k) * c.S

    def tgt(D, Hp, c_, sd):
        b = math.radians(-4 + 10 * k)
        return np.array([SIDES[sd] * 0.085 * c.S, by + 0.33 * math.sin(b), 0.33 + 0.33 * math.cos(b) + 0.045])
    arms = arm_ik(tgt, (0.15, 0.25, 1), lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.55, -0.35, -1.0]), curl=0.95)
    return c.stand(legs, pz=float(pel[2]), py=float(pel[1]), pel=(math.degrees(a), 0, 0), neck=(-10 - 14 * k, 0, 0), arms=arms, balance=None, reach=False, planted=(),
                   equip=[MAT(0.25), _ball(by)], settle=[("floor_part", c._region("noarms"), SKIN_FLOOR)])


@x("high-butt-bear-crawl")
def high_crawl(c, t, L, row):
    dp = fam.tune(c, ("high_crawl",), lambda x: _high_crawl(c, 0.0, L, row, x), 0.0, 30.0, target=0.985, measure=lambda p: max(fam.arm_share(p, c, "L"), fam.arm_share(p, c, "R")))
    return _high_crawl(c, t, L, row, dp)                                 # (dp: degrees less head-down, until the arms are straight)


def _high_crawl(c, t, L, row, _dp):
    """Hands and feet on the floor, hips high like an upside-down V, knees nearly straight: the right hand and the left foot step
    together, then the other two (cycle, on the spot)."""
    d = 0.085 * c.S

    def ph(p):
        p = p % 1.0
        if p < 0.5:
            u = _ez(0, 0.5, p)
            return -d + 2 * d * u, 0.075 * math.sin(math.pi * p / 0.5)
        return d - 2 * d * (p - 0.5) / 0.5, 0.0
    hy, fy = 0.30 * c.S, -0.44 * c.S
    a, b = ph(t), ph(t + 0.5)
    H_, F_ = {"R": a, "L": b}, {"L": a, "R": b}
    arms = {}
    for sd in "LR":
        arms.update(arm_ik(lambda D, Hp, c_, s, o=H_[sd]: np.array([SIDES[s] * c.sw * 0.55, hy + o[0], 0.004 + o[1]]), (-1, 0.1, 0), (0.5, -1, 0.3), key="palm", curl=0.05, fing=(0, 1, 0), sides=sd))
    legs = {sd: dict(ball=np.array([SIDES[sd] * 0.11 * c.S, fy + F_[sd][0], SOLE + F_[sd][1]]), yaw=0, heel=30, pole=np.array([0, 1, -0.1])) for sd in "LR"}
    return c.stand(legs, pz=0.872 * c.S, py=-0.17 * c.S, pel=(134 - _dp, 0, 0), neck=(-4, 0, 0), arms=arms, balance=None, reach=False, equip=[MAT(0.1)], planted=())


@x("quadruped-plank-with-leg-extensions")
def hover_leg_ext(c, t, L, row):
    """All fours with the knees a hand's width off the floor: one leg slowly reaches straight back and returns."""
    from .tpl_floor import quadruped
    k = L(0.0, 1.0)
    p0 = np.array([0.1 * c.S, -0.42 * c.S - 0.045, 0.215])

    def leg(D, Hp):
        hip = c.J(D, Hp, "upperleg01.R")
        p1 = hip + np.array([0.02, -1.0, 0.02]) * c.leg * 0.985
        return dict(ankle=p0 + (p1 - p0) * k + Z * 0.05 * math.sin(math.pi * k), fdir=unit(np.array([0, 0.25 - 0.35 * k, -1.0])), fup=unit(np.array([0, -1.0, -0.2 - 0.1 * k])), pole=np.array([0.05, 0.25, -1.0]))
    fr = quadruped(c, t, L, row, hover=True)
    fr.planted = ["L"]
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        spec["leg"] = dict(spec["leg"], R=leg(D, Hp))
        return spec, eq, ex
    fr.build = build
    return fr


@x("balance-trainer-bird-dog")
def dome_birddog(c, t, L, row):
    return _dome_birddog(c, t, L, row, fam.tune(c, ("dome_birddog",), lambda x: _dome_birddog(c, 0.0, lambda a, b: a, row, x), -0.02, 0.16, target=0.98))


def _dome_birddog(c, t, L, row, _up):
    """Kneeling on the dome with the hands on the floor: the right arm and the left leg reach out in one line."""
    r, k, top = c.r, L(0.0, 1.0), 0.215
    pz = r.dims["R"]["T1"] + top + 0.05
    sh_r = r.joint("upperarm01.R")
    d = float(np.linalg.norm((sh_r - r.pc_rest)[[1, 2]]))
    sz = c.straight(k=0.97) + _up
    pitch = 90 - math.degrees(math.asin(max(-0.9, min(0.9, (sz - pz) / d))))
    hy = float((body_rot(pitch, 0, 0) @ (sh_r - r.pc_rest))[1]) + 0.02

    def reach(D, Hp, c_):
        sh = fam.shoulder(D, Hp, c, "R")
        far = sh + unit(np.array([0.06, 1.0, 0.12])) * c.Lp * 0.95
        p = np.array([c.sw * 0.55, hy, 0.004]) * (1 - k) + far * k + Z * 0.10 * math.sin(math.pi * min(1.0, k * 1.5))
        return dict(palm=p, thumb=np.array([-1, 0.2, 0]) * (1 - k) + Z * k + 1e-3 * Y, fing=Y, pole=np.array([0.2, -1, 0.3]) * (1 - k) + np.array([0.4, 0, -1]) * k, curl=0.05 + 0.2 * k)
    arms = dict(arm_ik(lambda D, Hp, c_, sd: np.array([SIDES[sd] * c.sw * 0.55, hy, 0.004]), (-1, 0.2, 0), (0.2, -1, 0.3), key="palm", curl=0.05, fing=(0, 1, 0), sides="L"), R=reach)
    kn = lambda sd: dict(thigh=np.array([SIDES[sd] * 0.07, 0.0, -1]), knee=80, kbend=np.array([0, -1, 0.0]), fdir=np.array([0, -1, -0.35]), fup=np.array([0, -0.35, 1]))
    legs = {"R": kn("R"), "L": dict(thigh=np.array([-0.06, L(0.0, -1.0), L(-1, 0.10)]), knee=L(80, 4), kbend=np.array([0, -1, 0]), fdir=np.array([0, -0.4 + 0.2 * k, -1.0 * k - 0.1]))}
    legs["L"] = dict(thigh=np.array([-0.06, -k, -1 + 1.10 * k]), knee=80 - 76 * k, kbend=np.array([0, -1, 0]), fdir=np.array([0, -1 + 0.8 * k, -0.35 - 0.65 * k]))
    return c.stand(legs, pz=pz, py=0.0, pel=(pitch, 0, 0), neck=(-14, 0, 0), arms=arms, balance=None, reach=False, planted=(), equip=[E("bosu", (0, -0.04, 0), eid="bosu")])


@x("up-dog")
def up_dog(c, t, L, row):
    """Hands beside the lower ribs, tops of the feet on the floor: the arms straighten, the chest opens and the thighs leave the
    floor."""
    k = L(0.0, 1.0)
    fy = -0.055 - math.sqrt((c.r.dims["R"]["T1"] + c.r.dims["R"]["T2"]) ** 2 - (0.12 * c.S) ** 2) * 0.995
    legs = {sd: dict(ankle=np.array([SIDES[sd] * 0.09 * c.S, fy, 0.055]), fdir=np.array([0, -1.0, -0.12]), fup=np.array([0, 0.12, -1.0]), pole=np.array([0, 0.2, -1.0])) for sd in "LR"}
    spot = {sd: np.array([SIDES[sd] * c.sw * 0.58, 0.325 * c.S, 0.004]) for sd in "LR"}
    arms = arm_ik(lambda D, Hp, c_, sd: spot[sd], (-1, 0, 0), (0.25, -1, 0.1), key="palm", curl=0.05, fing=(0, 1, 0))
    up = lambda a: dict(pelvis=np.array([0.0, -0.055, (0.160 + 0.070 * k) * c.S - a]), pel=(90 - 21 * k, 0, 0), spine=(-46 * k, 0, 0), neck=(-6 - 10 * k, 0, 0))
    low = fam.reach_by(c, up, lambda D, Hp, sd: spot[sd], 0.0, 0.07) if k > 0.5 else 0.0                # straight arms carry the chest: no higher than they are long
    fr = c.stand(legs, pz=(0.160 + 0.070 * k) * c.S - low, py=-0.055, pel=(90 - 21 * k, 0, 0), spine=(-46 * k, 0, 0), neck=(-6 - 10 * k, 0, 0), arms=arms, balance=None, reach=False, planted=(),
                 equip=[MAT(0.0)])
    return fr


def _raised_calves(c, y=0.60, h=0.44):
    """Lower legs on a bench, hips and knees at 90 degrees."""
    legs = {sd: dict(ankle=np.array([SIDES[sd] * 0.10 * c.S, y * c.S + 0.22, h + 0.075]), fdir=np.array([0, 0.25, 1]), fup=np.array([0, -1, 0.1]), pole=np.array([SIDES[sd] * 0.05, -0.1, 1.0])) for sd in "LR"}
    return legs, [E("bench", (0, y * c.S + 0.16, 0), R=fam.rz(90), eid="bench", length=0.9)]


@x("oblique-crunch")
def obl_crunch(c, t, L, row):
    """Lower legs up on a bench, the right hand beside the head and the left arm on the floor: the right shoulder lifts and turns
    towards the left knee."""
    k = L(0.0, 1.0)
    legs, eq = _raised_calves(c, 0.42)
    fr = supine_legs(c, legs, spine=(30 * k, 0, -32 * k), neck=(8 * k, 0, 0), hold="head", equip=eq)
    return _swap_arms(c, fr, arm_ik(lambda D, Hp, c_, sd: np.array([-0.52 * c.S, fam.shoulder(D, Hp, c, "L")[1] + 0.12, 0.012]), (0, 1, 0), (0.2, -0.3, 1.0), key="palm", curl=0.1, fing=(1, 0.15, 0), sides="L"))


@x("decline-oblique-crunch")
def decline_obl(c, t, L, row):
    """Feet locked on a decline bench, hands beside the head: the shoulders curl up and one elbow turns towards the other knee."""
    fr = _run("crunch", c, t, L, row, name_en="Decline Crunch", equipment="decline bench ; supine")
    b0 = fr.build
    k = L(0.0, 1.0)

    def build():
        spec, eq, ex = b0()
        spec["spine"] = (42 * k, 0, -36 * k)
        D, Hp = c.torso(spec)
        spec["arm"], _, _ = c.hold("head", D, Hp)
        return spec, eq, ex
    fr.build = build
    return fr


@x("elbow-to-knee-crunch")
def elbow_knee(c, t, L, row):
    """The right ankle rests across the left knee, the left hand behind the head, the right arm on the floor: the left elbow turns
    towards the right knee."""
    k = L(0.0, 1.0)
    fr = supine_knees(c, t, L, row, hold="head", spine=(32 * k, 0, 34 * k), neck=(8 * k, 0, 0))
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        hipL, hipR = c.J(D, Hp, "upperleg01.L"), c.J(D, Hp, "upperleg01.R")
        ankL = spec["leg"]["L"]["ball"] + np.array([0, -c.ball_y + 0.0, 0.07])
        kn = _knee(c, hipL, ankL, np.array([0.0, 0.2, 1.0]), "L")
        th = unit(kn - hipL)
        spec["leg"]["R"] = dict(ankle=kn - th * 0.06 * c.S + unit(np.cross(X, th)) * 0.085 * c.S + X * 0.02, fdir=unit(np.array([-1.0, 0.1, 0.35])), fup=unit(np.array([-0.1, -0.7, 0.8])), pole=np.array([1.0, 0.15, 0.55]))
        spec["arm"]["R"] = dict(palm=np.array([0.50 * c.S, fam.shoulder(D, Hp, c, "R")[1] + 0.14, 0.012]), thumb=Y, fing=X + Y * 0.15, pole=np.array([0.2, -0.3, 1.0]), curl=0.1)
        return spec, eq, ex
    fr.build = build
    fr.planted = ["L"]
    return fr


def _knee(c, hip, ank, pole, sd):
    dm = c.r.dims[sd]
    d = ank - hip
    n = min(float(np.linalg.norm(d)), dm["T1"] + dm["T2"] - 1e-3)
    u = unit(d)
    al = (dm["T1"] ** 2 - dm["T2"] ** 2 + n * n) / (2 * n)
    h = math.sqrt(max(dm["T1"] ** 2 - al * al, 0.0))
    p = pole - u * float(pole @ u)
    return hip + u * al + unit(p) * h


def _legs_up(c, deg=88, spread=0.05, knee=5, sides="LR"):
    a = math.radians(deg)
    return legs_fk((spread, math.cos(a), math.sin(a)), knee=knee, kbend=(0, 0.2, -1), sides=sides)


@x("toe-touch-crunch", "mini-band-toe-touch")
def toe_touch(c, t, L, row):
    """Straight legs to the ceiling: the shoulders curl off the floor and the hands reach for the toes."""
    k = L(0.0, 1.0)
    legs = _legs_up(c, 86, spread=0.17 if "band" in row["key"] else 0.05)

    def tgt(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, sd)
        toe = c.J(D, Hp, "root") + np.array([0.0, 0.10, 0.80]) * c.S
        d = unit(toe + X * SIDES[sd] * 0.06 - sh)
        rest = unit(np.array([SIDES[sd] * 0.05, 0.28, 1.0]))
        return sh + unit(rest * (1 - k) + d * k) * c.Lp * 0.96
    arms = arm_ik(tgt, (0, -0.6, 1), (1, -0.4, 0.0), key="palm", curl=0.15, fing=(0, 0.6, 1))
    return supine_legs(c, legs, arms=arms, spine=(44 * k, 0, 0), neck=(12 * k, 0, 0))


@x("opposite-leg-toe-touch")
def opp_toe_touch(c, t, L, row):
    """Flat on the back, legs straight, arms overhead: the straight right leg rises, the shoulders lift and the left hand reaches
    the right toes."""
    k = L(0.0, 1.0)
    a = math.radians(2 + 78 * k)
    legs = dict(legs_fk((0.06, 1.0, 0.03), knee=3, kbend=(0, 0, -1), sides="L"), **legs_fk((0.03, math.cos(a), math.sin(a)), knee=4, kbend=(0, 0.2, -1), sides="R"))

    def left(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, "L")
        toe = c.J(D, Hp, "upperleg01.R") + np.array([0.03, math.cos(a), math.sin(a)]) * (c.leg + 0.10)
        b = math.pi * (0.5 - 0.5 * math.cos(math.pi * k))
        over = np.array([-0.06, -math.cos(b * 0.5), math.sin(b * 0.5) + 0.06])
        d = unit(over * (1 - k * k) + unit(toe - sh) * k * k)
        return sh + d * c.Lp * 0.975
    # the thumb goes round with the arm: to the floor while it lies overhead, to the head when it points up
    turn = lambda D, Hp, c_, sd: unit(np.cross(X, unit(left(D, Hp, c_, sd) - fam.shoulder(D, Hp, c, "L"))) + X * 0.35)
    armL = arm_ik(left, turn, (1, 0.0, 0.2), key="palm", curl=0.15, fing=lambda D, Hp, c_, sd: unit(left(D, Hp, c_, sd) - fam.shoulder(D, Hp, c, "L")), sides="L")
    armR = arm_ik(lambda D, Hp, c_, sd: fam.shoulder(D, Hp, c, "R") + unit(np.array([0.45 + 0.35 * k, -1.0 + 0.7 * k, 0.0])) * c.Lp * 0.95 - Z * (fam.shoulder(D, Hp, c, "R")[2] - 0.02),
                  (1, 0.4, 0), (1, 0.0, 0.4), key="palm", curl=0.1, fing=(0.4, -1, 0), sides="R")
    return supine_legs(c, legs, arms=dict(armR, **armL), spine=(36 * k, 0, 26 * k), neck=(10 * k, 0, 0))


@x("stability-ball-bicycle-crunch")
def ball_bicycle(c, t, L, row):
    """Lower back on the ball, hands beside the head: the shoulders curl up and turn one elbow towards the other knee as that leg
    lifts."""
    k = L(0.0, 1.0)
    s = 1.0 if row.get("_side", "R") == "R" else -1.0
    sd = "R" if s > 0 else "L"
    fr = _run("crunch", c, t, L, row, name_en="Stability Ball Crunch", equipment="stability ball ; supine")
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        f0, Rf = fam.planted_ankle(c, spec["leg"][sd], sd)
        up = np.array([0.0, 0.42 * c.S, 0.62 * c.S]) + np.array([s * 0.10, 0.18, 0.18]) * c.S
        tw = lambda v0, v1: unit(v0 * (1 - k) + v1 * k)
        spec["leg"][sd] = dict(ankle=f0 + (up - f0) * k, fdir=tw(Rf @ Y, unit(np.array([0, 0.83, -0.55]))), fup=tw(Rf @ Z, unit(np.array([0, 0.1, 1.0]))),
                               pole=tw(np.asarray(spec["leg"][sd].get("pole", Rf @ Y), float), np.array([0, -0.1, 1.0])))
        spec["spine"] = (-6 + 34 * k, 0, s * 34 * k)
        D, Hp = c.torso(spec)
        spec["arm"], _, _ = c.hold("head", D, Hp)
        return spec, eq, ex
    fr.build = build
    fr.planted = ["L" if sd == "R" else "R"]
    return fr


@x("stability-ball-oblique-crunch")
def ball_side_crunch(c, t, L, row):
    """Sideways over the ball with the right hip on it, feet split on the floor, hands beside the head: the trunk bends up to the
    free side."""
    k = L(0.0, 1.0)
    roll = 54.0
    a = math.radians(roll)
    pel = np.array([-math.cos(a) * 0.475, 0.0, 0.33 + math.sin(a) * 0.475])
    legs = {"L": c.foot((-0.86 if c.g == "m" else -0.79) * c.S, (0.24 if c.g == "m" else 0.20) * c.S, 12), "R": c.foot((-0.82 if c.g == "m" else -0.80) * c.S, -0.20 * c.S, -4)}
    return c.stand(legs, px=float(pel[0]), py=0.0, pz=float(pel[2]), pel=(0, roll, 0), spine=(4, 30 - 58 * k, 0), neck=(0, -8, 0), hold="head", balance=None, reach=False, equip=[_ball()])


@x("straight-leg-kickback")
def straight_kick(c, t, L, row):
    """All fours, one leg straight back with the toes on the floor: it lifts to the level of the body."""
    from .tpl_floor import quadruped
    k = L(0.0, 1.0)
    hz = c.r.dims["R"]["T1"] + 0.06
    a0 = math.degrees(math.asin(min(0.9, (hz - 0.09) / (c.leg + 0.02))))
    a = math.radians(-a0 + (a0 + 6) * k)
    return quadruped(c, t, L, row, legs_over={"R": dict(thigh=np.array([0.05, -math.cos(a), math.sin(a)]), knee=3, kbend=np.array([0, -0.2, 1.0]), fdir=np.array([0, -0.35 * k, -1.0]))})


@x("prone-calf-stretch")
def prone_calf(c, t, L, row):
    """A straight-arm plank with the right foot resting on the left heel: that heel pushes back and down."""
    k = L(0.0, 1.0)
    fr = fam.plank(c, down=0.0, hand_y=0.02, equip=[MAT(-0.4)], hip_raise=0.10 + 0.05 * k, foot_heel=64 - 26 * k, feet_w=0.02, neck=(-8, 0, 0), hands_on=True)
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        L0 = spec["leg"]["L"]
        ball = np.asarray(L0["ball"], float) if "ball" in L0 else None
        h = math.radians(L0.get("heel", 60)) if ball is not None else 1.0
        heel = ball + np.array([0.0, -math.cos(h) * (c.ball_y + 0.05), math.sin(h) * (c.ball_y + 0.05)])
        hip = c.J(D, Hp, "upperleg01.R")
        ank = heel + np.array([0.035, -0.005, 0.105])
        spec["leg"]["R"] = dict(ankle=ank, fdir=unit(np.array([-0.12, 0.35, -1.0])), fup=unit(np.array([0.0, -1.0, -0.3])), pole=np.array([0.4, 0.4, -1.0]))
        return spec, eq, ex
    fr.build = build
    fr.planted = ["L"]
    return fr


@x("dumbbell-fire-hydrant-circle")
def db_hydrant(c, t, L, row):
    """All fours with a light dumbbell squeezed behind the right knee: the knee lifts to the side and draws circles."""
    a = 2 * math.pi * t
    th = np.array([0.62 + 0.20 * math.cos(a), 0.22 * math.sin(a), -0.72 + 0.20 * math.cos(a)])
    from .tpl_floor import quadruped
    fr = quadruped(c, t, L, row, legs_over={"R": fam.trailing(dict(thigh=th, knee=112, kbend=np.array([0, -1, 0.0])))})

    def bell(spec, eq, ex):
        D, Hp = c.torso(spec)
        dm = c.r.dims["R"]
        hip = c.J(D, Hp, "upperleg01.R")
        u = unit(th)
        kn = hip + u * dm["T1"]
        b = unit(np.array([0, -1, 0]) - u * float(np.array([0, -1, 0]) @ u))
        ang = math.radians(112)
        sh = u * math.cos(ang) + b * math.sin(ang)
        p = kn + unit(-u + sh) * 0.105 * c.S
        ax = unit(np.cross(u, sh))
        M = np.stack([ax, unit(-u + sh), np.cross(ax, unit(-u + sh))], axis=1)
        return [E("dumbbell", p, M, eid="db", dyn=True)]
    return _with_eq(fr, bell)


def _held_plate(p, n, up=None):
    """A plate held by its rim: p its middle, n the direction of its axis."""
    n = unit(np.asarray(n, float))
    a = unit(np.cross(n, X)) if abs(float(n @ X)) < 0.9 else unit(np.cross(n, Z))
    return a, n


def _plate_overhead(c, fr, reach=0.95):
    """Straight arms beside the ears with a light plate held flat between the hands."""
    def mid(D, Hp):
        R0 = D[c.r.bi("spine01")]
        return fam.sh_mid(D, Hp, c) + R0 @ unit(np.array([0.0, 0.16, 1.0])) * c.Lp * reach

    arms = arm_ik(lambda D, Hp, c_, sd: mid(D, Hp) + X * SIDES[sd] * 0.118, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([0.0, -1.0, 0.2]), lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([SIDES[sd], 0.5, 0.0]),
                  key="palm", curl=0.35, fing=lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([-SIDES[sd] * 0.25, 0.1, 1.0]))
    fr = _swap_arms(c, fr, arms)

    def plate(spec, eq, ex):
        D, Hp = c.torso(spec)
        R0 = D[c.r.bi("spine01")]
        n = R0 @ unit(np.array([0.0, 1.0, -0.1]))
        return [E("plate_held", mid(D, Hp) + R0 @ Z * 0.03, np.stack([X, n, np.cross(X, n)], axis=1), eid="pl", dyn=True, r=0.115, th=0.032)]
    return _with_eq(fr, plate)


@x("overhead-weighted-sit-up")
def oh_situp(c, t, L, row):
    """A light plate in straight arms overhead from the floor to sitting."""
    return _plate_overhead(c, supine_knees(c, t, L, row, pitch=L(-90, -20), spine=(L(0, 14), 0, 0), feet_d=0.6))


@x("decline-overhead-weighted-sit-up")
def decline_oh_situp(c, t, L, row):
    """The same on a decline bench with the feet locked."""
    fr = _run("sit_up", c, t, L, row, name_en="Decline Sit-up", equipment="decline bench ; supine to seated")
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        spec["spine"] = (L(0, 10), 0, 0)
        return spec, eq, ex
    fr.build = build
    return _plate_overhead(c, fr)


@x("kettlebell-sit-up-and-press")
def kb_situp_press(c, t, L, row):
    """A light kettlebell on the chest in both hands: sit up, press it overhead at the top, back to the chest and down (cycle)."""
    up = float(_cyc(t, (0.0, 0.0), (0.06, 0.0), (0.38, 1.0), (0.74, 1.0), (1.0, 0.0)))
    pr = float(_cyc(t, (0.0, 0.0), (0.36, 0.0), (0.52, 1.0), (0.58, 1.0), (0.74, 0.0), (1.0, 0.0)))
    fr = supine_knees(c, t, L, row, pitch=-90 + 74 * up, spine=(24 * up - 14 * up * pr, 0, 0), feet_d=0.68)

    def mid(D, Hp):
        R0 = D[c.r.bi("spine01")]
        a = c.lmk(D, Hp, "goblet") + R0 @ np.array([0.0, 0.092, 0.095 if c.g == "m" else 0.118])
        b = fam.sh_mid(D, Hp, c) + R0 @ unit(np.array([0.0, 0.14, 1.0])) * c.Lh * 0.945
        return a + (b - a) * pr + R0 @ Y * 0.10 * math.sin(math.pi * pr)
    arms = arm_ik(lambda D, Hp, c_, sd: mid(D, Hp) + X * SIDES[sd] * 0.055, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ unit(np.array([0.0, -0.6 * pr, 1.0 - 0.6 * pr])), lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([SIDES[sd] * (0.9 - 0.2 * pr), 0.35 * pr, -1.0 + 0.4 * pr]), curl=0.9)
    fr = _swap_arms(c, fr, arms)

    def bell(spec, eq, ex):
        D, Hp = c.torso(spec)
        R0 = D[c.r.bi("spine01")]
        M = np.stack([X, R0 @ Y, R0 @ Z], axis=1)
        return [E("kettlebell", mid(D, Hp) + R0 @ Z * 0.02, M, eid="kb", dyn=True, k=0.86)]
    return _with_eq(fr, bell)


@x("medicine-ball-leg-crunch")
def mb_leg_crunch(c, t, L, row):
    """A light ball between the knees, hands on the floor: the knees come to the chest and the hips lift a little."""
    fr = _run("reverse_crunch", c, t, L, row, name_en="Reverse Crunch", equipment="mat ; supine")
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        for sd in "LR":
            if "thigh" in spec["leg"][sd]:
                th = np.array(spec["leg"][sd]["thigh"], float)
                th[0] = SIDES[sd] * 0.12
                spec["leg"][sd]["thigh"] = th
        return spec, eq, ex
    fr.build = build
    return _with_eq(fr, _ball_between(c, "knee"))


def _leg_points(c, spec):
    """Hips, knees and ankles from the leg entries of a frame before it is solved."""
    D, Hp = c.torso(spec)
    out = {}
    for sd in "LR":
        l, dm = spec["leg"][sd], c.r.dims[sd]
        hip = c.J(D, Hp, f"upperleg01.{sd}")
        if "thigh" in l:
            u = unit(np.asarray(l["thigh"], float))
            b = np.asarray(l["kbend"], float)
            b = unit(b - u * float(b @ u))
            a = math.radians(l["knee"])
            kn = hip + u * dm["T1"]
            an = kn + (u * math.cos(a) + b * math.sin(a)) * dm["T2"]
        else:
            if "ankle" in l:
                an = np.asarray(l["ankle"], float)
            else:
                y = math.radians(l.get("yaw", 0)) * SIDES[sd]
                an = np.asarray(l["ball"], float) + np.array([-math.sin(y), -math.cos(y), 0.0]) * c.ball_y + Z * 0.07
            kn = _knee(c, hip, an, np.asarray(l.get("pole", Y), float), sd)
        out[sd] = (hip, kn, an)
    return out


def _ball_between(c, where="knee", back=0.045, r=None):
    """A light ball squeezed between the knees or the ankles."""
    def f(spec, eq, ex):
        q = _leg_points(c, spec)
        i = 1 if where == "knee" else 2
        m, h = 0.5 * (q["L"][i] + q["R"][i]), 0.5 * (q["L"][i - 1] + q["R"][i - 1])
        return [E("medball", m - unit(m - h) * back, eid="mb", dyn=True, r=r) if r else E("medball", m - unit(m - h) * back, eid="mb", dyn=True)]
    return f


@x("seated-knee-tuck")
def seated_tuck(c, t, L, row):
    """Sitting with the hands behind the hips and the feet off the floor: the legs stretch forward while the body leans back, then
    the knees come to the chest."""
    k = L(0.0, 1.0)
    el = math.radians(18.0 + 48.0 * k)                             # the thighs rise as the knees bend: the shins stay nearly level, the feet off the floor
    legs = legs_fk((0.05, math.cos(el), math.sin(el)), knee=24 + 72 * k, kbend=(0, math.sin(el), -math.cos(el)), fdir=(0, 0.6, 0.6))
    a0, ys = fam.lean_on_hands(c, back=0.08)                    # as far up as straight arms on the floor let the body come
    back = ys - 0.08 - c.r.pc_rest[1] * 0.0
    hy = back - (0.043 if c.g == "m" else 0.048)                # the hands stay where they are
    arms = fam.palm_stays(arm_ik(lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.27 * c.S, hy, 0.012]), (-1, 0.2, 0), (0.35, -1.0, 0.15), key="palm", curl=0.05, fing=(0.25, 1, 0)), 108.0)
    fr = fam.floor_body(c, pitch=-46 + (46 - a0 - 6) * k, legs=legs, arms=arms, spine=(4 + 12 * k, 0, 0), neck=(8, 0, 0), equip=[MAT(0.1)], pz=0.14)
    return fr


@x("tuck-crunch")
def tuck_crunch(c, t, L, row):
    """Knees bent and off the floor, hands beside the head: the shoulders lift and the knees come to the chest together."""
    k = L(0.0, 1.0)
    a = math.radians(66 + 50 * k)
    legs = legs_fk((0.05, math.cos(a), math.sin(a)), knee=96 + 22 * k, kbend=(0, 0, -1), fdir=(0, 0.8, 0.4))
    return supine_legs(c, legs, hold="head", spine=(40 * k, 0, 0), neck=(10 * k, 0, 0), pitch=-90 - 8 * k)


@x("v-sit")
def v_sit(c, t, L, row):
    """Leaning back with a straight spine, straight legs raised, arms reaching forward: the V is held."""
    k = L(0.0, 1.0)
    a = math.radians(32 + 4 * k)
    legs = legs_fk((0.04, math.cos(a), math.sin(a)), knee=5, kbend=(0, 0, -1), fdir=(0, 0.5, 0.85))

    def tgt(D, Hp, c_, sd):
        return fam.shoulder(D, Hp, c, sd) + unit(np.array([SIDES[sd] * 0.05, 1.0, 0.03])) * c.Lp * 0.96
    arms = arm_ik(tgt, (0, 0, 1), (1, -0.4, -0.5), key="palm", curl=0.12, fing=(0, 1, 0))
    return fam.floor_body(c, pitch=-40 - 2 * k, legs=legs, arms=arms, spine=(4, 0, 0), neck=(16, 0, 0), equip=[MAT(0.1)], pz=0.14)


@x("mini-band-leg-raise")
def mb_leg_raise(c, t, L, row):
    """Flat on the back with a mini band round the ankles, both straight legs just off the floor: one rises to vertical while the
    other stays low."""
    a = math.radians(6 + 78 * L(0.0, 1.0))
    legs = dict(legs_fk((0.05, 1.0, 0.10), knee=3, kbend=(0, 0, -1), sides="L"), **legs_fk((0.05, math.cos(a), math.sin(a)), knee=4, kbend=(0, 0.2, -1), sides="R"))
    return supine_legs(c, legs, arms=palms_floor(c, 0.02, w=0.25))


@x("weighted-torture-twist")
def weighted_torture(c, t, L, row):
    """On a flat bench, hands on its edges beside the head, a light ball between the ankles: the raised legs lower to one side
    and to the other."""
    fr = _run("russian_twist", c, t, L, row, name_en="Torture Twist")
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        out = D[c.r.bi("root")] @ X
        for sd in "LR":
            th = unit(np.array(spec["leg"][sd]["thigh"], float))
            spec["leg"][sd]["thigh"] = unit(th + out * SIDES[sd] * 0.075)
        return spec, eq, ex
    fr.build = build
    return _with_eq(fr, _ball_between(c, "ankle", back=0.03))


@x("stability-ball-abdominal-twist")
def ball_ab_twist(c, t, L, row):
    """Flat on the back, arms out to the sides, calves and heels on the ball: the hips roll the legs and the ball from side to
    side while the shoulders stay down."""
    s = L(-1.0, 1.0)
    a = math.radians(26 * s)
    rb = 0.26
    kx, kz = math.sin(a), math.cos(a)
    legs = {sd: dict(thigh=unit(np.array([kx + SIDES[sd] * 0.10, 0.06, kz])), knee=90, kbend=np.array([0, -0.1, -1.0]) + X * 0.0, fdir=unit(np.array([0.35 * s, 0.35, 1.0]))) for sd in "LR"}
    for sd in "LR":
        legs[sd]["kbend"] = np.array([0.0, 1.0, 0.0])
    arms = arm_ik(lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.68 * c.S, fam.shoulder(D, Hp, c, sd)[1] + 0.10, 0.012]), (0, 1, 0), (0.1, -0.3, 1.0), key="palm", curl=0.08, fing=(1, 0.1, 0))
    T1 = c.r.dims["R"]["T1"]
    ball = np.array([kx * T1 * 1.22, 0.30 * c.S, 0.0])
    return supine_legs(c, legs, arms=arms, spine=(0, 0, -14 * s), equip=[_ball(float(ball[1]), rb, float(ball[0]))])


@x("stability-ball-russian-twist")
def ball_russian(c, t, L, row):
    """Head and shoulders on the ball, hips level with the knees, joined hands to the ceiling: the trunk rolls onto one shoulder,
    then onto the other."""
    s = L(-1.0, 1.0)
    fr = REG["hip_thrust"].fn(c, 1.0, lambda a, b: (tuple(b) if isinstance(b, (tuple, list)) else b), dict(row, name_en="Stability Ball Hip Thrust", equipment="stability ball ; supine"))
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        spec["spine"] = (0, 0, 46 * s)
        spec["neck"] = (12, 0, -10 * s)
        D, Hp = c.torso(spec)
        n = D[c.r.bi("spine01")] @ Y
        m = fam.sh_mid(D, Hp, c) + n * c.Lp * 0.985
        r0 = D[c.r.bi("spine01")] @ X
        up = D[c.r.bi("spine01")] @ Z
        spec["arm"] = {sd: dict(palm=m + r0 * SIDES[sd] * 0.018, thumb=up, fing=n, pole=r0 * SIDES[sd] - up * 0.4, curl=0.25) for sd in "LR"}
        return spec, eq, ex
    fr.build = build
    return fr


@x("stability-ball-seated-twist")
def ball_seated_twist(c, t, L, row):
    """Sitting tall in the middle of the ball, hands joined in front of the chest: the trunk turns to one side and to the other
    while the hips stay still."""
    s = L(-1.0, 1.0)

    def tgt(D, Hp, c_, sd):
        R0 = D[c.r.bi("spine01")]
        return c.lmk(D, Hp, "chest") + R0 @ np.array([SIDES[sd] * 0.018, 0.20 * c.S, 0.02])
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: Z, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([SIDES[sd] * 1.0, -0.2, -0.7]), key="palm", curl=0.35, fing=lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([-SIDES[sd] * 0.2, 1.0, 0.3]))
    return fam.seated(c, seat_h=0.505 if c.g == "f" else 0.538, seat_y=0.0, pitch=-3, arms=arms, spine=(2, 0, 42 * s), neck=(0, 0, -8 * s), feet_y=0.52 * c.S, feet_w=0.44 * c.S, equip=[_ball(0.0, 0.28)])


@x("hand-release-push-up")
def hand_release(c, t, L, row):
    """The whole body lowers to the floor, the hands lift for a moment beside the chest, then press the body up again (cycle)."""
    down = float(_cyc(t, (0.0, 0.0), (0.05, 0.0), (0.38, 1.0), (0.66, 1.0), (0.96, 0.0), (1.0, 0.0)))
    lift = float(_cyc(t, (0.0, 0.0), (0.40, 0.0), (0.48, 1.0), (0.56, 1.0), (0.64, 0.0), (1.0, 0.0)))
    fr = fam.plank(c, down=1.18 * down, hand_w=c.sw * 1.25, equip=[MAT(-0.4)], neck=(-8, 0, 0))
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        for sd in "LR":
            A = dict(spec["arm"][sd])
            if "palm" in A:
                A["palm"] = np.asarray(A["palm"], float) + Z * 0.085 * lift + Y * -0.02 * lift
                spec["arm"][sd] = A
        return spec, eq, ex
    fr.build = build
    w = _ez(0.72, 0.98, down)                                            # at the bottom the chest, the hips and the thighs lie on the mat
    if w > 0:
        from .poses import SKIN_FLOOR
        legs = np.zeros(len(c.r.verts), bool)
        for sd in "LR":
            legs[c._shin_mask(sd)] = True
        fr.settle = [("floor_part", c._region("noarms") & ~legs, SKIN_FLOOR)]
        fr.settle_w, fr.flat = w, True
    return fr


@x("balance-trainer-dome-push-up", "medicine-ball-push-up", "alternating-medicine-ball-push-up")
def dome_one_push(c, t, L, row):
    """The right hand on the dome (or on a medicine ball), the left on the floor: the straight body lowers between them and presses up."""
    ball = "ball" in row["key"]
    up = E("medball", (c.sw * 0.68, 0.0, 0.115), eid="mb") if ball else E("bosu", (c.sw * 0.68 + 0.05, 0.0, 0), eid="bosu")
    fr = fam.plank(c, down=L(0, 0.72 if ball else 0.80), hand_w=c.sw * 1.35, hands_h=0.035, equip=[MAT(-0.4), up], neck=(-8, 0, 0), hands_on=True, feet_w=(0.30 if ball else 0.20) * c.S)
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        for sd, h in (("R", 0.234 if ball else 0.222), ("L", 0.004)):
            A = dict(spec["arm"][sd])
            if "palm" in A:
                p = np.asarray(A["palm"], float).copy()
                p[2] = h
                A["palm"] = p
                spec["arm"][sd] = A
        spec["pel"] = (spec["pel"][0], spec["pel"][1] - 7.0, spec["pel"][2])
        return spec, eq, ex
    fr.build = build
    return fr


@x("balance-trainer-stability-ball-push-up")
def dome_ball_push(c, t, L, row):
    """Hands on the edges of the trainer (dome down), shins on the ball: the straight body lowers and presses up."""
    fr = _run("push_up", c, t, L, row, name_en="Balance Trainer Push-up", equipment="bosu ; plank_hands ; pronated")
    fr2 = _run("push_up", c, t, L, row, name_en="Exercise Ball Push-up", equipment="stability ball ; plank_hands ; pronated")
    return _merge_ball(c, fr, fr2, t, L)


def _merge_ball(c, fr, fr2, t, L):
    H0 = 0.222
    k = L(0.0, 1.0)
    fr = fam.plank(c, down=0.92 * k, hand_w=0.58, hands_h=H0, feet_h=0.60, equip=[MAT(-0.4), E("bosu", (0, 0.0, H0), R=rx180(), eid="bosu")], neck=(-10, 0, 0), hands_on=True, foot_heel=100.0)

    def ball(p, D, Hp, cx):
        return None
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        ank = {}
        for sd in "LR":
            hip = c.J(D, Hp, f"upperleg01.{sd}")
            d = D[c.r.bi("root")] @ -Z
            ank[sd] = hip + d * c.leg * 0.995
            spec["leg"][sd] = dict(thigh=d, knee=2, kbend=np.array([0, -0.2, 1.0]), fdir=unit(np.array([0, -1.0, -0.45])))
        m = 0.5 * (ank["L"] + ank["R"]) + (D[c.r.bi("root")] @ Z) * 0.16 * c.S
        n = D[c.r.bi("root")] @ Y
        ctr = m + n * (0.33 + 0.045)
        return spec, [e for e in eq] + [E("stability_ball", (0.0, float(ctr[1]), float(ctr[2]) - 0.33), eid="sb", dyn=True)], ex
    fr.build = build
    fr.planted = []
    return fr


def rx180():
    return fam.rx(180)


@x("reverse-plank-on-elbows")
def rev_plank_elbows(c, t, L, row):
    """Face up on the forearms, elbows under the shoulders and hands towards the feet, palms flat, legs straight: the hips lift until the body
    is one line."""
    fr = _run("reverse_plank", c, t, L, row, name_en="Reverse Plank On Elbows", equipment="mat ; reverse plank ; elbows")
    l2 = c.r.dims["R"]["L2"]

    def tgt(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, sd)
        return np.array([sh[0], sh[1] + l2 + 0.062 * c.S, 0.004])
    return _swap_arms(c, fr, arm_ik(tgt, (-1, 0, 0), (0, -1.0, -0.8), curl=0.05, key="palm", fing=(0, 1, 0)))


@x("prone-is")
def prone_i(c, t, L, row):
    """Face down, straight arms overhead beside the ears, thumbs up: they lift a few centimetres."""
    k = L(0.0, 1.0)
    return _prone(c, arm_fk((0.02, 1.0, 0.03 + 0.17 * k), elbow=4, thumb=(0, 0, 1), world=True), chest=5 * k, neck=-5)


@x("dumbbell-superman")
def db_superman(c, t, L, row):
    fr = _run("superman", c, t, L, row, name_en="Superman", equipment="mat ; prone")
    return _with_eq(fr, [H("dumbbell", "L"), H("dumbbell", "R")])


@x("seated-hamstring-stretch")
def seated_ham(c, t, L, row):
    """One leg straight, toes up, the sole of the other foot against the inside of that thigh: tall spine, then the body folds
    over the straight leg and the hands reach for the foot."""
    k = L(0.0, 1.0)
    fr = _run("seated_forward_bend", c, t, L, row, name_en="Seated Forward Bend", equipment="mat ; seated")
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        hip = c.J(D, Hp, "upperleg01.L")
        spec["leg"]["L"] = dict(ankle=np.array([0.035 * c.S, hip[1] + 0.40 * c.S, 0.075]), fdir=unit(np.array([0.75, 0.65, 0.05])), fup=unit(np.array([-0.35, 0.3, 0.9])), pole=np.array([-1.0, 0.25, 0.12]))
        h, a = c.J(D, Hp, "upperleg01.R"), c.J(D, Hp, "foot.R")
        for sd in "LR":
            s, sh = SIDES[sd], fam.shoulder(D, Hp, c, sd)

            def on(w):                                                   # from the middle of the thigh to the foot, on top of the leg
                up = 0.088 * (1 - w) + 0.052 * w
                return h + (a - h) * (0.30 + 0.72 * w) + np.array([s * 0.034, 0.0, up * c.S])
            lo, hi = 0.0, 0.10 + 0.90 * k
            for _ in range(12):
                m = 0.5 * (lo + hi)
                lo, hi = (lo, m) if float(np.linalg.norm(on(m) - sh)) > c.Lpf * 0.985 else (m, hi)
            tb, fg = fam.lay(np.array([s * 0.55, 0.0, 1.0]), np.array([-s * 0.10, 1.0, -0.10]), sd)
            spec["arm"][sd] = dict(palm=on(lo), thumb=tb, fing=fg, pole=np.array([s, -0.4, 0.5]), curl=0.28)
        return spec, eq, ex
    fr.build = build
    return fr


@x("kipping-handstand-push-up")
def kipping_hspu(c, t, L, row):
    """Heels on the wall: the head lowers to the floor and the knees tuck to the chest, then the legs kick up while the arms press."""
    fr = _run("handstand", c, t, L, row, name_en="Handstand Push-up")
    k = L(0.0, 1.0)
    b0 = fr.build
    q = max(0.0, (k - 0.45) / 0.55)
    q = q * q * (3 - 2 * q)

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        R0 = D[c.r.bi("root")]
        a = math.radians(104 * q)
        d = R0 @ unit(np.array([0.0, math.sin(a), -math.cos(a)]))
        for sd in "LR":
            spec["leg"][sd] = dict(thigh=d + X * SIDES[sd] * 0.05, knee=2 + 118 * q, kbend=R0 @ np.array([0.0, -1.0, -0.2]), fdir=unit(R0 @ np.array([0, 0.25, -1.0])) if q < 0.02 else unit(R0 @ np.array([0, 0.5, -0.8])))
        return spec, eq, ex
    fr.build = build
    return fr


# ================================================================== foam roller
def _roller(pos, R=None):
    return E("foam_roller", pos, R=R, eid="fr", dyn=True)


@x("foam-roll-chest")
def roll_chest(c, t, L, row):
    """Lying along the roller (head, spine and pelvis on it), feet flat: the open arms sink to the sides, palms up."""
    k = L(0.0, 1.0)
    legs = {sd: dict(ball=np.array([SIDES[sd] * 0.15 * c.S, 0.62 * c.S, SOLE]), yaw=6, heel=0, pole=np.array([SIDES[sd] * 0.1, 0.2, 1.0])) for sd in "LR"}

    def tgt(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, sd)
        return np.array([SIDES[sd] * 0.70 * c.S, sh[1] + 0.06, sh[2] + 0.11 - 0.17 * k])
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: np.array([0.0, -1.0, 0.0]), lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.1, -0.2, -1.0]), key="palm", curl=0.2, fing=(1, 0.05, 0.0))
    top = 0.15
    return c.stand(legs, pz=top + 0.11, py=0.10, pel=(-90, 0, 0), arms=arms, balance=None, reach=False, equip=[MAT(0.1), _roller((0, -0.22 * c.S, 0), fam.rz(90))],
                   settle=[("plane", np.array([0, -0.2, top]), Z, X, 0.07, Y, 0.6, -0.012)], planted=("L", "R"))


def _forearms(c, D, Hp, y, z=0.0, w=0.20):
    """Both forearms on the floor, elbows under the shoulders."""
    out = {}
    for sd in "LR":
        out[sd] = dict(ua=unit(np.array([0.0, 0.02, -1.0])), elbow=90, bend=Y, thumb=Z, curl=0.3, fing=Y)
    return out


def _prone_roll(c, roll, legs, eq, pz, pitch, roll_z=0.0):
    sz = c.r.dims["R"]["L1"] + 0.055          # shoulders over the elbows
    sh = c.r.joint("upperarm01.R") - c.r.pc_rest
    pitch = 90 - math.degrees(math.asin(max(-0.5, min(0.5, (sz - pz) / float(np.linalg.norm(sh[1:]))))))
    fr = c.stand(legs, pz=pz, py=roll, pel=(pitch, roll_z, 0), neck=(-14, 0, 0), arms=None, balance=None, reach=False, equip=[MAT(0.1)] + eq, planted=())
    fr.cons.append(("joint", "upperarm01.R", 2, sz))
    b0 = fr.build

    def build():
        spec, eq_, ex = b0()
        D, Hp = c.torso(spec)
        spec["arm"] = _forearms(c, D, Hp, 0)
        return spec, eq_, ex
    fr.build = build
    return fr


@x("foam-roll-hip-adductors")
def roll_adductor(c, t, L, row):
    """Face down on the forearms, the right leg bent out to the side with the roller under its inner thigh: it rolls between the
    knee and the groin."""
    r = L(-0.09, 0.09)
    legs = {"L": dict(thigh=np.array([-0.05, -1, -0.02]), knee=6, kbend=np.array([0, 0, 1]), fdir=np.array([0, -0.35, -1])),
            "R": dict(thigh=unit(np.array([1.0, 0.16, -0.05])), knee=88, kbend=np.array([0.0, -1.0, 0.0]), fdir=unit(np.array([0.5, -0.5, -0.25])))}
    eq = [_roller((0.36 * c.S, -0.06, 0), fam.rz(90))]
    return _prone_roll(c, 0.0, legs, eq, 0.215, 82) if False else _shift_x(c, _prone_roll(c, 0.0, legs, eq, 0.215, 82), r)


def _shift_x(c, fr, dx):
    """The whole body slides sideways over what lies on the floor."""
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        spec["pelvis"] = np.asarray(spec["pelvis"], float) + np.array([dx, 0.0, 0.0])
        return spec, eq, ex
    fr.build = build
    return fr


@x("foam-roll-hip-flexors")
def roll_flexor(c, t, L, row):
    """Face down on the forearms with the roller under the front of the right hip, the left leg out to the side to carry some
    weight: small rolls up and down."""
    r = L(-0.05, 0.05)
    legs = {"R": dict(thigh=np.array([0.05, -1, -0.10]), knee=6, kbend=np.array([0, 0, 1]), fdir=np.array([0, -0.35, -1])),
            "L": dict(thigh=unit(np.array([-0.85, -0.42, -0.24])), knee=78, kbend=np.array([0.2, -1.0, 0.0]), fdir=unit(np.array([-0.3, -0.6, -0.5])))}
    eq = [_roller((0.12, -0.03, 0))]
    return _prone_roll(c, r, legs, eq, 0.265, 80)


@x("foam-roll-hip-abductors")
def roll_abductor(c, t, L, row):
    """On the side on the forearm with the roller under the outer hip; the top foot stands in front and carries some weight: short
    rolls along the outside of the hip."""
    r = L(-0.05, 0.05)
    fr = side_plank_x(c, t, L, drop=0.0, elev=0.0, top_arm="hip")
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        spec["pelvis"] = np.asarray(spec["pelvis"], float) + np.array([r, 0.0, 0.0])
        D, Hp = c.torso(spec)
        R0 = D[c.r.bi("root")]
        hipR, hipL = c.J(D, Hp, "upperleg01.R"), c.J(D, Hp, "upperleg01.L")
        down = R0 @ -Z
        spec["leg"] = dict(spec["leg"])
        spec["leg"]["L"] = dict(ball=np.array([hipR[0] + down[0] * 0.44 * c.S - r, 0.34 * c.S, SOLE]), yaw=8, heel=0, pole=unit(np.array([down[0] * 0.4, 0.6, 1.0])))
        out = R0 @ X
        q = hipR + out * 0.12 * c.S + down * 0.05 * c.S
        eq = [e for e in eq if e.get("kind") != "foam_roller"] + [_roller((float(q[0]) - r, 0.0, 0), fam.rz(90))]
        return spec, eq, ex
    fr.build = build
    return fr


@x("foam-roll-thoracic-spine")
def roll_thoracic(c, t, L, row):
    """The roller across the shoulder blades, hands behind the head, hips a little off the floor: small rolls between the
    shoulders and the middle of the back."""
    fr = _run("foam_roll", c, t, L, row, name_en="Foam Roll Upper Back")
    return _swap_arms(c, fr, {}, hold="head")


@x("foam-roll-lower-back")
def roll_low_back(c, t, L, row):
    """The roller behind the lower back, just above the seat; leaning back on straight arms, hands on the floor behind, knees bent, the
    hips just off the floor: the legs push the body a few centimetres over the roller and back."""
    s_, lean, r = L(-0.05, 0.05), math.radians(52), 0.075
    a, n = np.array([0.0, -math.sin(lean), math.cos(lean)]), np.array([0.0, math.cos(lean), math.sin(lean)])      # along the back, out of the chest
    legs = {sd: dict(ball=np.array([SIDES[sd] * 0.15 * c.S, 0.71 * c.S, SOLE]), yaw=8, heel=0, pole=np.array([SIDES[sd] * 0.08, 0.3, 1.0])) for sd in "LR"}
    ry = 0.5 * s_ * a[1]                                                # the roller goes half as far as the body
    on = np.array([0.0, ry, r]) + n * r                                 # where the back lies on it
    root = on + n * 0.115 * c.S + a * (-0.085 * c.S + 0.5 * s_)

    def hand(D, Hp, c_, sd):
        k = SIDES[sd]
        return np.array([k * (0.215 if c.g == "f" else 0.285), (-0.425 if c.g == "f" else -0.565), 0.004])
    arms = arm_ik(hand, (1, 0.25, 0), (0.35, -1, 0.3), key="palm", curl=0.05, fing=(0.45, -1, 0))
    return c.stand(legs, pz=float(root[2]), py=float(root[1]), pel=(-math.degrees(lean), 0, 0), spine=(8, 0, 0), neck=(20, 0, 0), arms=arms, balance=None, reach=False, planted=("L", "R"),
                   equip=[E("foam_roller", (0, ry, 0), eid="fr", dyn=True), MAT(0.0)], settle=[("plane", on, n, X, 0.3, a, 0.07, -0.008)])


@x("foam-roll-hip-thrust")
def roll_thrust(c, t, L, row):
    """Shoulder blades on the edge of a bench, both soles on a foam roller: the hips lift until the body is level."""
    fr = _run("hip_thrust", c, t, L, row, name_en="Hip Thrust", equipment="bench ; supine")
    b0 = fr.build
    fy = 0.5 + 0.74 * c.S

    def build():
        spec, eq, ex = b0()
        for sd in "LR":
            spec["leg"][sd] = dict(ball=np.array([SIDES[sd] * 0.12 * c.S, fy + 0.02, 0.15 + SOLE]), yaw=4, heel=0, pole=np.array([SIDES[sd] * 0.1, 0.3, 1]))
        return spec, list(eq) + [_roller((0, fy - 0.03, 0))], ex
    fr.build = build
    return fr


# ================================================================== bridges and hip thrusts
@x("medicine-ball-glute-bridge")
def mb_bridge(c, t, L, row):
    """Knees bent with a ball squeezed between them, arms on the floor: the hips lift until the body is straight."""
    fr = _run("glute_bridge", c, t, L, row, name_en="Glute Bridge", equipment="mat ; supine")
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        for sd in "LR":
            b = np.array(spec["leg"][sd]["ball"], float)
            b[0] = SIDES[sd] * 0.15 * c.S
            spec["leg"][sd] = dict(spec["leg"][sd], ball=b, pole=np.array([SIDES[sd] * 0.06, 0.2, 1.0]))
        return spec, eq, ex
    fr.build = build
    return _with_eq(fr, _ball_between(c, "knee", back=0.05))


@x("stability-ball-hip-bridge")
def ball_hip_bridge(c, t, L, row):
    return REG["x54"].fn(c, t, L, dict(row, key="stability-ball-hip-thrust", name_en="Stability Ball Hip Thrust"))


@x("suspension-glute-bridge")
def susp_glute_bridge(c, t, L, row):
    """Heels in the cradles, knees at 90 degrees: the heels press down and the hips lift until the body is straight from the
    knees to the shoulders."""
    k = L(0.0, 1.0)
    a = np.array([0, 0.98 * c.S, 2.4])
    hz = 0.34
    legs = {sd: dict(ankle=np.array([SIDES[sd] * 0.10, 0.66 * c.S, hz + 0.05]), fdir=np.array([0, 0.45, 1]), fup=np.array([0, -1, 0.4]), pole=np.array([0, -0.05, 1])) for sd in "LR"}
    st = []
    for sd in "LR":
        s = SIDES[sd]

        def heel(p, D, Hp, cx, sd=sd):
            return Hp[c.r.bi(f"foot.{sd}")] + np.array([0.0, -0.03, -0.055])
        st.append(seg(f"strap{sd}", a, heel, 0.012, "strap"))
    return fam.floor_body(c, pitch=-90 - 32 * k, legs=legs, arms=bridge_palms(c, -0.36 * c.S, -0.3, 0.3), equip=[MAT(0.1), E("trx_anchor", a * [1, 1, 0], eid="trx", h=a[2])] + st,
                          cons=[("joint", "upperarm01.R", 1, -0.36 * c.S)])


def _dome_thrust(c, t, L, row, one=False, bar=False):
    """Shoulder blades on the dome, feet on the floor."""
    k = L(0.0, 1.0)
    top = 0.225
    legs = {sd: dict(ball=np.array([SIDES[sd] * 0.13 * c.S, 0.80 * c.S, SOLE]), yaw=8, heel=0, pole=np.array([0, 0.3, 1])) for sd in "LR"}
    if one:
        legs["L"] = legs_fk((0.05, 0.62, 0.62), knee=72, kbend=(0, 0, -1), sides="L")["L"]
    eq = [E("bosu", (0, -0.02, 0), eid="bosu")]
    if bar:
        arms = arm_ik(lambda D, Hp, c_, sd: fam.hip_crease(c, D, Hp, 0.036)[0] + X * SIDES[sd] * 0.3, (-1, 0, 0), (1, 0, 0.3), curl=0.9)
        eq.append(H("barbell", "C", "bar", eid="bar", plates=0))
    else:
        arms = arm_ik(lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.44 * c.S, 0.18 * c.S, 0.006]), (0, 1, 0), (0.6, -0.8, 0.6), key="palm", curl=0.08, fing=(1, 0.25, 0))
    sup = [("plane", np.array([0, 0.0, top]), Z, X, 0.15, Y, 0.12, -0.02)]
    fr = c.stand(legs, pz=0.16 + 0.30 * k, py=0.42, pel=(-66 - 26 * k, 0, 0), spine=(8 - 8 * k, 0, 0), neck=(8 + 18 * k, 0, 0), arms=arms, balance=None, reach=False, equip=eq, settle=sup,
                 planted=[s for s in legs if "ball" in legs[s]])
    fr.cons.append(("joint", "upperarm01.R", 1, -0.02))
    return fr


@x("balance-trainer-balance-bar-hip-thruster")
def dome_bar_thrust(c, t, L, row):
    return _dome_thrust(c, t, L, row, bar=True)


@x("balance-trainer-single-leg-hip-thruster")
def dome_one_thrust(c, t, L, row):
    return _dome_thrust(c, t, L, row, one=True)


@x("kettlebell-floor-press", "single-arm-floor-press")
def floor_press_one(c, t, L, row):
    """On the floor with knees bent: one hand presses the weight over the chest, the other arm rests on the floor."""
    fr = REG["db_bench_press"].fn(c, t, L, row)
    free = arm_ik(lambda D, Hp, c_, sd: np.array([-0.50 * c.S, fam.shoulder(D, Hp, c, "L")[1] + 0.26 * c.S, 0.006]), (0, 1, 0), (0.2, -0.3, 1.0), key="palm", curl=0.02, fing=(0.85, 0.5, 0.02), sides="L")
    fr = _swap_arms(c, fr, free)
    fr.arms_rest = True          # the working elbow rests on the floor at the bottom
    return fr
