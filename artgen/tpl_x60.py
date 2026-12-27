"""6.0 more forearm and neck moves: one drawing per exercise key (templates "x54" / "x54f", like tpl_x54).
Forearms: gripping, wrist flexion / extension, tilting the hand to the thumb or the little finger, opening the fingers.
Neck: slow flexion, extension, side bending and turning, against a band, the hands or the head's own weight."""
from .templates import E, H, seg, X, Y, Z, np, math, SIDES
from .rig import unit
from . import fam
from .fam import arm_fk, arm_ik, legs_fk
from .tpl_x54 import x, _stand, _with_eq
from .tpl_floor import MAT, side_lying, quadruped


def _w(deg):
    a = math.radians(deg)
    return math.sin(a), math.cos(a)


# ================================================================== forearms
@x("behind-the-back-barbell-wrist-curl")
def behind_wrist(c, t, L, row):
    """Standing tall with a barbell behind the hips, palms facing back: only the wrists curl, lifting the bar up and
    back (view from behind)."""
    s, k = _w(L(-14.0, 48.0))
    arms = arm_fk((0.16, -0.22, -1), elbow=7, bend=(0, 1, 0), thumb=(-1, 0, 0), curl=L(0.72, 0.95), fing=(0, -s, -k))
    return _stand(c, t, L, arms=arms, equip=[H("barbell", "C", "bar", eid="bar")], load=0.2)


def _deviation(c, t, L, a, b):
    """Arms by the sides, a dumbbell in each hand with the thumbs in front: only the wrists tilt, a to b degrees forward."""
    s, k = _w(L(a, b))
    arms = arm_fk((0.13, 0.05, -1), elbow=8, thumb=(0, k, s), curl=0.93, fing=(0, s, -k))
    return _stand(c, t, L, arms=arms, equip=[H("dumbbell", "L"), H("dumbbell", "R")])


@x("dumbbell-radial-deviation")
def radial_dev(c, t, L, row):
    return _deviation(c, t, L, -22.0, 34.0)


@x("dumbbell-ulnar-deviation")
def ulnar_dev(c, t, L, row):
    return _deviation(c, t, L, 24.0, -34.0)


@x("towel-hang")
def towel_hang(c, t, L, row):
    """Hanging still with straight arms from two towels thrown over the pull-up bar, one in each hand."""
    bh = fam.hang_bar_h(c) + 0.2
    drop = 0.34

    def g(D, Hp, c_, sd):
        return np.array([SIDES[sd] * 0.2 * c.S, 0.0, bh - drop])
    arms = arm_ik(g, lambda D, Hp, c_, sd: Y, lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.8, 0, -0.5]), curl=0.95,
                  fing=lambda D, Hp, c_, sd: Z)
    k = L(0.0, 1.0)
    fr = fam.hang(c, pull=0.0, gw=0.4 * c.S, bar_h=bh, arms=arms, d=c.Lh * 0.985 + drop,
                  legs=legs_fk((0.05, 0.08 + 0.03 * k, -1), 15 + 3 * k, kbend=(0, -1, 0), fdir=(0, 0.5, -1)), neck=(-2 * k, 0, 0))

    def towels(spec, eq, ex):
        out = []
        for sd in "LR":
            px = SIDES[sd] * 0.2 * c.S
            for i, dy in enumerate((-0.02, 0.02)):
                out.append(seg(f"tw{sd}{i}", np.array([px, dy, bh + 0.012]), np.array([px, dy * 0.5, bh - drop - 0.2]), 0.018, "ropew"))
            out.append(seg(f"tw{sd}t", np.array([px, -0.026, bh + 0.022]), np.array([px, 0.026, bh + 0.022]), 0.018, "ropew"))
        return out
    return _with_eq(fr, towels)


@x("barbell-static-hold")
def bar_hold(c, t, L, row):
    """Standing tall and holding a loaded barbell at arm's length in front of the thighs without moving."""
    k = L(0.0, 1.0)
    return _stand(c, t, L, hold=("bar_hang", dict(arm_ang=0)), spine=(-1.5 * k, 0, 0), load=0.3)


@x("suitcase-hold")
def suitcase_hold(c, t, L, row):
    """Standing tall with one heavy dumbbell in the right hand, the shoulders level and the trunk upright."""
    k = L(0.0, 1.0)
    arms = dict(arm_fk((0.14, 0.02, -1), elbow=4, thumb="fwd", curl=0.95, sides="R"), **arm_fk((0.14, 0.03, -1), elbow=14, sides="L"))
    return _stand(c, t, L, arms=arms, equip=[H("dumbbell", "R")], spine=(-1.5 * k, 0, 0))


@x("bottoms-up-kettlebell-hold")
def bottoms_up_hold(c, t, L, row):
    """The forearm upright in front of the right shoulder and a kettlebell balanced upside down above the fist."""
    k = L(0.0, 1.0)

    def g(D, Hp, c_, sd):
        return fam.shoulder(D, Hp, c, sd) + np.array([0.05 + 0.006 * k, 0.27 * c.S, 0.03 * c.S + 0.004 * k])
    arms = dict(arm_ik(g, lambda D, Hp, c_, sd: np.array([-0.35, -1.0, 0]), lambda D, Hp, c_, sd: np.array([0.35, -0.1, -1]), curl=0.95,
                       fing=lambda D, Hp, c_, sd: Z, sides="R"), **arm_fk((0.18, 0.05, -1), elbow=16, sides="L"))
    return _stand(c, t, L, arms=arms, equip=[H("kettlebell", "R", "kb")])


@x("band-finger-extension")
def finger_ext(c, t, L, row):
    """A small rubber band round the fingertips and the thumb of the right hand: the hand opens against it."""
    u = L(0.0, 1.0)
    arms = dict(arm_fk((0.12, 0.3, -1), elbow=100, bend=(-0.25, 1, 0.3), thumb=(-0.2, 0, 1), curl=0.42 - 0.4 * u, sides="R"),
                **arm_fk((0.1, 0.05, -1), elbow=12, sides="L"))
    fr = _stand(c, t, L, arms=arms)

    def band(spec, eq, ex):
        def tip(n):
            return lambda p, D, Hp, cx: np.asarray(Hp[c.r.bi(f"finger{n}-3.R")], float)
        ring = ["1", "2", "3", "4", "5", "1"]
        return [seg(f"rb{i}", tip(a), tip(b), 0.0045, "band") for i, (a, b) in enumerate(zip(ring, ring[1:]))]
    return _with_eq(fr, band)


@x("fingertip-push-up")
def fingertip_pu(c, t, L, row):
    """A push-up on spread, slightly bent fingertips, the palms off the floor."""
    fr = fam.plank(c, down=L(0.0, 0.86), hand_w=c.sw * 1.25, hands_h=0.075, feet_h=0.0)
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        for sd, A in spec.get("arm", {}).items():
            if isinstance(A, dict):
                A["curl"] = 0.36
        return spec, eq, ex
    fr.build = build
    return fr


@x("towel-wring")
def towel_wring(c, t, L, row):
    """A rolled towel held in front of the chest: the hands twist it opposite ways, then back (cycle)."""
    a = 2 * math.pi * t

    def g(D, Hp, c_, sd):
        return fam.shoulder(D, Hp, c, sd) * np.array([0, 1, 1]) + np.array([SIDES[sd] * 0.13 * c.S, 0.36 * c.S, -0.24 * c.S])
    arms = arm_ik(g, lambda D, Hp, c_, sd: -SIDES[sd] * X, lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.8, -0.2, -1]), curl=0.92,
                  fing=lambda D, Hp, c_, sd: np.array([0, 1, 0.1 + 0.75 * math.sin(a) * (1 if sd == "R" else -1)]))
    fr = _stand(c, t, L, arms=arms)

    def towel(spec, eq, ex):
        def end(sd):
            return lambda p, D, Hp, cx: np.asarray(p[f"grip{sd}"], float) + np.array([SIDES[sd] * 0.13, 0, -0.012])
        return [seg("towel", end("L"), end("R"), 0.021, "ropew")]
    return _with_eq(fr, towel)


# ================================================================== neck
def _on_head(c, v):
    """A point on the head: v = (right, forward, up) in metres from the middle of the skull, turning with the head."""
    def f(p, D, Hp, cx):
        return c.lmk(D, Hp, "forehead") + D[c.r.bi("head")] @ (np.array(v, float) * c.S + np.array([0, -0.105 * c.S, 0]))
    return f


def _head_loop(c, fr, anchor, front):
    """A light band from the anchor round the far side of the head (front = the forehead, else the back of the head)."""
    d = 0.1 if front else -0.1
    a, b, m1, m2 = _on_head(c, (-0.083, 0.0, 0.0)), _on_head(c, (0.083, 0.0, 0.0)), _on_head(c, (-0.05, d, 0.01)), _on_head(c, (0.05, d, 0.01))
    return _with_eq(fr, [E("band_anchor", anchor * np.array([1, 1, 0]), eid="post", h=float(anchor[2])), seg("bL", anchor, a, 0.008, "band"), seg("bR", anchor, b, 0.008, "band"),
                         seg("b1", a, m1, 0.009, "band"), seg("b2", m1, m2, 0.009, "band"), seg("b3", m2, b, 0.009, "band")])


def _hips(c):
    """Hands on the hips: the body stays still and only the head moves."""
    return fam.hand_on_hip(c, sides="LR")


@x("standing-band-neck-flexion")
def band_neck_flex(c, t, L, row):
    """The band is anchored behind at head height and loops over the forehead: the chin moves toward the chest."""
    z = c.lm["forehead"][1][2] if isinstance(c.lm["forehead"], tuple) else 1.6
    fr = _stand(c, t, L, arms=_hips(c), neck=(L(-12, 30), 0, 0), w=1.2)
    return _head_loop(c, fr, np.array([0, -1.15 * c.S, float(z)]), True)


@x("standing-band-neck-extension")
def band_neck_ext(c, t, L, row):
    """Facing the anchor, the band loops behind the head: the head moves back from the chest to level."""
    z = c.lm["forehead"][1][2] if isinstance(c.lm["forehead"], tuple) else 1.6
    fr = _stand(c, t, L, arms=_hips(c), neck=(L(34, -8), 0, 0), w=1.2)
    return _head_loop(c, fr, np.array([0, 1.15 * c.S, float(z)]), False)


@x("band-lateral-neck-flexion")
def band_neck_side(c, t, L, row):
    """The band comes from the left at head height and loops over the right side of the head: the ear moves toward
    the right shoulder (front view)."""
    z = c.lm["forehead"][1][2] if isinstance(c.lm["forehead"], tuple) else 1.6
    fr = _stand(c, t, L, arms=_hips(c), neck=(0, L(-10, 28), 0), w=1.2)
    an = np.array([-1.15 * c.S, 0.0, float(z)])
    f, b, m1, m2 = _on_head(c, (0.0, 0.092, 0.02)), _on_head(c, (0.0, -0.098, 0.02)), _on_head(c, (0.08, 0.05, 0.02)), _on_head(c, (0.08, -0.05, 0.02))
    return _with_eq(fr, [E("band_anchor", an * np.array([1, 1, 0]), eid="post", h=float(an[2])), seg("bF", an, f, 0.008, "band"), seg("bB", an, b, 0.008, "band"),
                         seg("b1", f, m1, 0.009, "band"), seg("b2", m1, m2, 0.009, "band"), seg("b3", m2, b, 0.009, "band")])


@x("side-lying-neck-raise")
def side_neck(c, t, L, row):
    """Lying on the left side, the lower arm out in front: the head lifts sideways from the floor to a little above level."""
    from .side6 import on_mat, stacked, bend
    fr = side_lying(c, {}, arms=None, kind="flat")
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        R0 = D[c.r.bi("root")]
        low_leg = on_mat(c, spec, fam.legs_rel(c, D, {"L": dict(thigh=np.array([0.0, 0.42, -1.0]), knee=48, kbend=np.array([0, -1, 0]), fdir=np.array([0, 1, -0.3]))})["L"])
        spec["leg"] = {"L": low_leg, "R": stacked(c, D, Hp, low_leg)}
        low = c.J(D, Hp, "upperarm01.L")
        ahead = unit((R0 @ Y) * np.array([1.0, 1.0, 0.0]))
        up_ = unit((R0 @ Z) * np.array([1.0, 1.0, 0.0]))                       # towards the head, along the floor
        spec["arm"] = {"L": dict(palm=low * np.array([1, 1, 0]) + ahead * 0.50 * c.S + up_ * 0.14 * c.S + Z * 0.048, thumb=up_, fing=unit(ahead + up_ * 0.35), pole=unit(-ahead * 0.2 - up_ + Z * 0.4), curl=0.25),
                       "R": dict(palm=c.J(D, Hp, "upperarm01.R") * np.array([1, 1, 0]) + np.array([0.10, 0.37 * c.S, 0.004]), thumb=-X, fing=Y,
                                 pole=np.array([0.1, 1.0, 0.5]), curl=0.1)}
        q = abs(bend(c, "flat"))                                              # the trunk already rises towards the shoulder: seen from the mat the head goes from low to a little above level
        spec["neck"] = (0, L(-26 - 0.7 * q, 16 - 0.5 * q), 0)
        return spec, eq, ex
    fr.build = build
    return fr


def _palms_on_head(c, pt, fing, sides="R", thumb=None):
    return arm_ik(lambda D, Hp, c_, sd: _on_head(c, (pt[0] * SIDES[sd], pt[1], pt[2]))(None, D, Hp, None),
                  lambda D, Hp, c_, sd: D[c.r.bi("head")] @ (thumb(sd) if thumb else Z), lambda D, Hp, c_, sd: np.array([SIDES[sd], -0.1, -0.35]), key="palm", curl=0.12,
                  fing=lambda D, Hp, c_, sd: D[c.r.bi("head")] @ np.array([fing[0] * SIDES[sd], fing[1], fing[2]]), sides=sides)


@x("isometric-neck-extension")
def iso_neck_ext(c, t, L, row):
    """Both hands behind the head, elbows out: the head presses back into the hands without moving."""
    arms = _palms_on_head(c, (0.035, -0.135, 0.0), (-1.0, 0.0, 0.15), sides="LR", thumb=lambda sd: -Z)
    return _stand(c, t, L, arms=arms, neck=(L(3, -2), 0, 0))


@x("isometric-lateral-neck-hold")
def iso_neck_side(c, t, L, row):
    """The right palm against the right side of the head: the head presses sideways into it without moving."""
    arms = dict(_palms_on_head(c, (0.112, 0.0, 0.0), (0.0, 0.1, 1.0), thumb=lambda sd: -Y), **arm_fk((0.1, 0.05, -1), elbow=12, sides="L"))
    return _stand(c, t, L, arms=arms, neck=(0, L(-2, 3), 0))


@x("supine-chin-tuck-head-lift")
def tuck_lift(c, t, L, row):
    """On the back with the knees bent: the chin tucks in and the head lifts a few centimetres off the mat."""
    legs = legs_fk((0.1, 0.62, 0.78), knee=112, kbend=(0, 0.3, -1), fdir=(0, 1, -0.05))
    arms = arm_fk((0.3, 0.02, -1), elbow=8, thumb="up")
    return fam.floor_body(c, pitch=-90, legs=legs, arms=arms, neck=(L(2, 34), 0, 0), equip=[MAT(0)])


@x("lying-neck-flexion")
def lying_neck_flex(c, t, L, row):
    """On the back on a flat bench with the head past its end, arms crossed on the chest: the head lowers a little and the
    chin then curls toward the chest; the trunk stays on the bench (side view)."""
    from .fam import BENCH_H, SOLE, PAD_SINK
    py = -0.03
    legs = {sd: dict(ball=np.array([SIDES[sd] * 0.27 * c.S, py + 0.5 * c.S ** 2, SOLE]), yaw=18, heel=0,
                     pole=np.array([SIDES[sd] * 0.3, 0.6, 1.0])) for sd in "LR"}
    return c.stand(legs, pz=BENCH_H + 0.11, py=py, pel=(-90, 0, 0), neck=(L(-26, 34), 0, 0), hold="cross", balance=None, reach=False,
                   equip=[fam.bench_eq("flat", 0.0, 0.0)], settle=[("plane", np.array([0, 0.0, BENCH_H]), Z, X, 0.14, Y, 0.6, PAD_SINK)], planted=("L", "R"))


@x("quadruped-neck-extension")
def quad_neck(c, t, L, row):
    """On hands and knees with a flat back: the head lowers toward the chest and lifts back to level, slowly."""
    return quadruped(c, t, L, row, neck=(L(44, -22), 0, 0))


@x("neck-rotation")
def neck_rot(c, t, L, row):
    """Sitting or standing tall: the head turns slowly to one side and then to the other (cycle)."""
    a = 58.0 * math.sin(2 * math.pi * t)
    return _stand(c, t, L, arms=_hips(c), neck=(0, 0, a))
