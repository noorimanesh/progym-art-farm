"""6.0, partner exercises with both people in the picture, and a few moves on their real machine.
Same registers as tpl_x54 (the athlete) and tpl_x54b (the second person)."""
from .templates import E, H, seg, X, Y, Z, np, math, SIDES, REG
from .poses import SOLE, SKIN_FLOOR, body_rot
from .rig import unit
from . import fam
from .fam import arm_fk, arm_ik, legs_fk
from .tpl_v3 import turn_dir
from .tpl_x54 import x, _with_eq
from .tpl_x54b import partner, local, joint
from .tpl_x61 import _ez, _cyc
from .tpl_floor import MAT, supine_knees, supine_legs, palms_floor


def _hand(main, c, sd):
    """Middle of the closed hand."""
    return 0.5 * (joint(main, c, f"finger3-1.{sd}") + joint(main, c, f"finger3-2.{sd}"))


def _kneel(c, pitch, arms, w=0.18, neck=0.0, half=None, equip=(), spine=0.0):
    """Tall kneeling without a mat (the second person); half: that foot is set forward."""
    legs = {sd: dict(thigh=np.array([SIDES[sd] * w, 0.0, -1.0]), knee=92, kbend=np.array([0, -1, 0.0]), fdir=np.array([0, -1, -0.25])) for sd in "LR"}
    if half:
        legs[half] = c.foot(SIDES[half] * c.hw * 0.7, 0.45 * c.S, 8)
    return c.stand(legs, pz=c.r.dims["R"]["T1"] + 0.07, pel=(pitch, 0, 0), spine=(spine, 0, 0), neck=(neck, 0, 0), arms=arms, balance=None,
                   reach=False, equip=list(equip), settle=[("floor", SKIN_FLOOR)], planted=(half,) if half else ())


def _no(fr, *names):
    """The frame without the equipment of these kinds."""
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        return spec, [e for e in eq if e.get("kind") not in names], ex
    fr.build = build
    return fr


# ================================================================== single moves
@x("machine-hip-thrust")
def machine_thrust(c, t, L, row):
    """Upper back on the pad of the machine, the padded bar of the lever across the hips, hands on its ends: the hips drive
    up until the body is straight from the shoulders to the knees."""
    fr = REG["hip_thrust"].fn(c, t, L, dict(row, equipment="bench ; supine", name_en="Hip Thrust"))
    b0 = fr.build
    bone, p = c.lm["hip_front"]
    q = np.asarray(p, float) + np.array([0.0, 0.028, 0.0])
    lie = lambda D, Hp: fam.hip_crease(c, D, Hp, 0.05)[0]
    arms = arm_ik(lambda D, Hp, c_, sd: lie(D, Hp) + X * SIDES[sd] * 0.31, (-1, 0, 0), (1, 0, 0.3), curl=0.9)

    def end(sd, k=1.0):
        return lambda pts, D, Hp, cx: lie(D, Hp) + X * SIDES[sd] * 0.37 * k

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        spec["arm"] = {sd: A(D, Hp, c) for sd, A in arms.items()}
        out = list(eq) + [seg("ht_pad", end("L", 0.62), end("R", 0.62), 0.05, "pad"), seg("ht_bar", end("L"), end("R"), 0.016, "steel")]
        for sd in "LR":
            s = SIDES[sd]
            piv = np.array([s * 0.40, 0.18, 0.44])
            out += [seg(f"ht_lev{sd}", piv, end(sd, 1.06), 0.022, "frame"), seg(f"ht_post{sd}", piv, piv * np.array([1, 1, 0]) + Z * 0.03, 0.03, "frame"),
                    seg(f"ht_rail{sd}", np.array([s * 0.40, -0.55, 0.03]), np.array([s * 0.40, 1.75 * c.S, 0.03]), 0.028, "frame")]
        out.append(seg("ht_cross", np.array([-0.40, 1.75 * c.S, 0.03]), np.array([0.40, 1.75 * c.S, 0.03]), 0.028, "frame"))
        return spec, out, ex
    fr.build = build
    return fr


@x("spider-crawl")
def spider(c, t, L, row):
    """Push-up position with the elbows bent: one foot leaves the floor, the knee turns out and comes up to the elbow of the
    same side, and goes back (alternating)."""
    k = L(0.0, 1.0)
    a, q = math.radians(116 * k), _ez(0.0, 0.4, k)                       # (the hip turns out first, so that the foot stays low)

    def knee(R0, v):
        out = unit(np.array([1.0, 0.10, 0.0]))
        th = -Z * math.cos(a) + out * math.sin(a) + X * 0.05 * (1 - k)
        return dict(thigh=unit(R0 @ th), knee=6 + 92 * _ez(0.0, 0.8, k), kbend=R0 @ np.array([0.0, -0.9 * (1 - q) - 0.12, -q]),
                    fdir=R0 @ np.array([0.5 * k, 0.35 + 0.2 * k, -1.0]))
    fr = fam.plank(c, down=0.55, hand_w=c.sw * 1.25, equip=[E("mat", (0, -0.4, 0), eid="mat")], neck=(-12, 0, 0), hands_on=True)
    return fam.leaving(c, fr, k, knee, "R", over=0.45)


# ================================================================== the second person holds or pushes
@x("partner-hamstring-stretch")
def p_ham(c, t, L, row):
    """On the back, one straight leg raised by the partner, the other straight on the mat, arms resting at the sides."""
    a = math.radians(L(56, 82))
    legs = {"R": dict(thigh=np.array([0.03, math.cos(a), math.sin(a)]), knee=3, kbend=np.array([0, 1, 0]), fdir=np.array([0, -math.sin(a), math.cos(a)])),
            "L": dict(thigh=np.array([-0.06, 1.0, -0.02]), knee=3, kbend=np.array([0, 0, 1]), fdir=np.array([0, 0.2, 1]))}
    return supine_legs(c, legs, arms=palms_floor(c, -0.05, w=0.30))


@partner("partner-hamstring-stretch")
def _p_ham(c, t, L, row):
    """Kneeling over the lower leg, one hand under the heel, the other above the knee: leans in slowly."""
    main = row["_main"]
    yaw, off = 180.0, np.array([-0.05, 0.86 * c.S, 0.0])
    an, kn = joint(main, c, "foot.R"), joint(main, c, "lowerleg01.R")
    ax = unit(an - kn)
    back = unit(Y - ax * float(Y @ ax))            # the calf side of the raised leg, towards the partner
    heel = local(an + back * 0.055 - ax * 0.01, yaw, off)
    knee = local(kn - back * 0.060 + ax * 0.05 - X * 0.02, yaw, off)

    def tgt(D, Hp, c_, sd):
        return heel if sd == "L" else knee
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: Z if sd == "L" else Y * 0.2 + Z, lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.9, -0.4, -0.5]),
                  key="palm", curl=0.35, fing=lambda D, Hp, c_, sd: np.array([0.5, 0.6, 0.6]) if sd == "L" else np.array([1.0, 0.25, 0.0]))
    return _kneel(c, L(6, 26), arms, w=0.30, neck=L(4, -6)), yaw, off


def _hold_ankles(c):
    """Arms bent beside the head, the hands round the ankles of the person who stands behind it."""
    return arm_ik(lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.215, fam.shoulder(D, Hp, c, sd)[1] - 0.29 * c.S, 0.105]), lambda D, Hp, c_, sd: Z,
                  lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.7, 0.2, 0.9]), curl=0.8, fing=lambda D, Hp, c_, sd: np.array([-SIDES[sd] * 0.6, -1.0, 0.1]))


def _behind_head(c, main):
    """Place of the partner whose ankles are in the athlete's hands."""
    h = 0.5 * (_hand(main, c, "L") + _hand(main, c, "R"))
    return 0.0, np.array([0.0, float(h[1]) - float(c.r.foot_rest["R"]["ankle"][1]) - 0.03, 0.0])


@x("partner-lying-leg-throw-down")
def p_throw(c, t, L, row):
    """On the back holding the ankles of the partner who stands behind the head: straight legs rise to vertical, are pushed
    down and stopped before the floor."""
    a = math.radians(L(14, 92))
    legs = legs_fk((0.045, math.cos(a), math.sin(a)), knee=5, kbend=(0, 0, -1), fdir=(0, -math.sin(a), math.cos(a)))
    return supine_legs(c, legs, arms=_hold_ankles(c))


def _push_feet(c, main, yaw, off, w, rest):
    """Both palms on the instep of the raised feet (w = 1) or held ready in front of the chest (w = 0)."""
    feet = {sd: local(joint(main, c, f"foot.{sd}") + np.array([0.0, -0.075, 0.03]), yaw, off) for sd in "LR"}

    def tgt(D, Hp, c_, sd):
        r = fam.sh_mid(D, Hp, c) + rest + X * SIDES[sd] * 0.12
        p = r * (1 - w) + feet[sd] * w
        s = fam.shoulder(D, Hp, c, sd)
        d = p - s
        n = float(np.linalg.norm(d))
        return s + d * min(1.0, c.Lpf * 0.96 / max(n, 1e-6))
    return arm_ik(tgt, lambda D, Hp, c_, sd: -X * SIDES[sd] + Z * 0.2, lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.8, -0.3, -0.6]), key="palm", curl=0.12,
                  fing=(0, 0.35, 1))


@partner("partner-lying-leg-throw-down")
def _p_throw(c, t, L, row):
    main = row["_main"]
    yaw, off = _behind_head(c, main)
    w = _ez(0.5, 0.9, L(0.0, 1.0))
    arms = _push_feet(c, main, yaw, off, w, np.array([0.0, 0.40, -0.22]))
    legs = c.feet(w=0.33, toe=4)
    return c.stand(legs, hk=0.985, pel=(L(12, 36), 0, 0), spine=(L(2, 8), 0, 0), neck=(L(10, -8), 0, 0), arms=arms, balance=None), yaw, off


@x("partner-leg-toss-windshields")
def p_wind(c, t, L, row):
    """The same hold: the straight legs are pushed down diagonally to one side, stopped before the floor and brought back up
    to the middle (alternating)."""
    k = L(0.0, 1.0)
    legs = legs_fk((0.0, 0.0, 1.0), knee=5, kbend=(0, 0, -1))
    for sd in legs:
        th = unit(np.array([0.80 * k, 0.03 + 0.62 * k, 1.0 - 0.66 * k]))
        side = unit(np.cross(np.array([0.0, 1.0, 0.35]), th))
        legs[sd] = dict(thigh=unit(th + side * SIDES[sd] * 0.045), knee=5, kbend=np.array([0, 0.3, -1.0]), fdir=unit(np.array([-0.25 * k, -1.0, 0.7 * k])))
    return supine_legs(c, legs, arms=_hold_ankles(c), spine=(0, 0, 8 * k))


@partner("partner-leg-toss-windshields")
def _p_wind(c, t, L, row):
    main = row["_main"]
    yaw, off = _behind_head(c, main)
    k = L(0.0, 1.0)
    s = 1.0 if row.get("_side", "R") == "R" else -1.0
    w = 1.0 - _ez(0.05, 0.45, k)
    arms = _push_feet(c, main, yaw, off, w, np.array([s * 0.12 * k, 0.52, -0.05 - 0.1 * k]))
    legs = c.feet(w=0.33, toe=4)
    return c.stand(legs, hk=0.985, pel=(L(35, 20), 0, 0), spine=(8, 0, s * 12 * k), neck=(-6, 0, s * 8 * k), arms=arms, balance=None), yaw, off


@x("partner-handstand")
def p_handstand(c, t, L, row):
    """Straight handstand, the partner standing behind it holds the shins."""
    return REG["handstand"].fn(c, t, L, dict(row, name_en="Handstand", equipment="mat ; handstand"))


@partner("partner-handstand")
def _p_handstand(c, t, L, row):
    main = row["_main"]
    yaw, off = 180.0, np.array([0.0, 0.62 * c.S, 0.0])
    pts = {}
    for sd in "LR":
        o = "R" if sd == "L" else "L"                              # face to face: his left hand is on the athlete's right side
        kn, an = joint(main, c, f"lowerleg01.{o}"), joint(main, c, f"foot.{o}")
        q = kn * 0.62 + an * 0.38
        pts[sd] = local(q + X * (0.075 if q[0] > 0 else -0.075), yaw, off)
    arms = arm_ik(lambda D, Hp, c_, sd: pts[sd], lambda D, Hp, c_, sd: Y * 0.3 + Z, lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.8, -0.2, -0.8]), key="palm", curl=0.45,
                  fing=lambda D, Hp, c_, sd: np.array([-SIDES[sd] * 0.15, 1.0, 0.35]))
    return c.stand(c.feet(w=c.hw * 1.5, toe=10, split=0.12), hk=0.975, pel=(7, 0, 0), neck=(-16, 0, 0), arms=arms, balance=None), yaw, off


@x("partner-band-jump")
def p_band_jump(c, t, L, row):
    """A band round the waist, held by the partner behind: a dip with the arms back, then a jump forward and up."""
    from .tpl_x65 import _pch
    k = L(0.0, 1.0)
    air = max(0.0, (k - 0.55) / 0.45)
    jz, fy = 0.17 * (1 - (1 - air) ** 2), 0.16 * air                     # (the body keeps the speed of the take-off, then slows down)
    heel = _pch(k, [(0.0, 0.0), (0.34, 3.0), (0.58, 45.0), (1.0, 40.0)])
    legs = c.feet(w=c.hw * 1.2, toe=10, y=fy)
    for sd in legs:
        legs[sd]["ball"] = legs[sd]["ball"] + Z * jz
        legs[sd]["heel"] = heel
        legs[sd]["surf"] = jz
    leg = _pch(k, [(0.0, 0.60), (0.30, 0.79), (0.56, 0.985), (1.0, 0.985)])
    arms = arm_fk(tuple(turn_dir((0.18, -0.62, -0.78), (0.18, 0.80, 0.25), k)), elbow=L(15, 25), thumb="neutral")
    return c.stand(legs, pz=c.pz * leg + c.ankle_rise(heel) + jz, py=fy * 1.1, pel=(L(42, 8), 0, 0), neck=(L(-26, -4), 0, 0), arms=arms, balance=None, reach=False,
                   planted=() if jz > 0 else ("L", "R"))


@partner("partner-band-jump")
def _p_band_jump(c, t, L, row):
    main = row["_main"]
    yaw, off = 0.0, np.array([0.0, -1.25 * c.S, 0.0])
    hips = [local(joint(main, c, f"upperleg01.{sd}") + np.array([SIDES[sd] * 0.05, 0.02, 0.09]), yaw, off) for sd in "LR"]
    front = local(0.5 * (joint(main, c, "upperleg01.L") + joint(main, c, "upperleg01.R")) + np.array([0.0, 0.13 * c.S, 0.09]), yaw, off)

    def tgt(D, Hp, c_, sd):
        return fam.sh_mid(D, Hp, c) + Y * 0.40 - Z * 0.34 + X * SIDES[sd] * 0.13
    arms = arm_ik(tgt, (0, 0.3, 1), (1, -0.6, -0.6), curl=0.9)
    eq = [seg(f"band{sd}", (f"grip{sd}", (0, 0, 0)), hips[i], 0.008, "band") for i, sd in enumerate("LR")]
    eq += [seg(f"bandF{sd}", hips[i], front + X * SIDES[sd] * 0.06, 0.008, "band") for i, sd in enumerate("LR")]
    eq.append(seg("bandM", front - X * 0.06, front + X * 0.06, 0.008, "band"))
    legs = c.feet(w=c.hw * 1.3, toe=12, split=0.42 * c.S)
    return c.stand(legs, hk=0.92, pel=(-9, 0, 0), neck=(6, 0, 0), arms=arms, balance=None, equip=eq), yaw, off


@x("partner-standing-chest-press")
def p_band_press(c, t, L, row):
    """Band handles beside the chest, the partner behind holds the middle of the band: the handles are pressed forward."""
    fr = REG["chest_press_standing"].fn(c, t, L, dict(row, name_en="Standing Chest Press", equipment="split_stance ; neutral"))
    m = np.array([0.0, -0.80 * c.S, 1.21 * c.S])
    return _with_eq(fr, lambda spec, eq, ex: [seg(f"band{sd}", m + X * SIDES[sd] * 0.055, (f"grip{sd}", (0, 0, 0)), 0.008, "band") for sd in "LR"])


@partner("partner-standing-chest-press")
def _p_band_press(c, t, L, row):
    yaw, off = 0.0, np.array([0.0, -1.32 * c.S, 0.0])
    m = local(np.array([0.0, -0.80 * c.S, 1.21 * c.S]), yaw, off)
    arms = arm_ik(lambda D, Hp, c_, sd: m + X * SIDES[sd] * 0.05, (0, 0, 1), (1, -0.5, -0.7), curl=0.9)
    return c.stand(c.feet(w=c.hw * 1.3, toe=12, split=0.40 * c.S), hk=0.93, pel=(-7, 0, 0), neck=(4, 0, 0), arms=arms, balance=None,
                   equip=[seg("bandM", m - X * 0.055, m + X * 0.055, 0.008, "band")]), yaw, off


@x("partner-banded-reverse-leg-raise")
def p_leg_raise(c, t, L, row):
    """Prone, the forehead on the hands, a band round one ankle: the straight leg lifts against it."""
    fr = REG["superman"].fn(c, t, L, dict(row, name_en="Reverse Leg Raise", equipment="band;mat ; prone"))
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        return spec, [e for e in eq if e.get("id") not in ("rl_post", "rl_band")], ex
    fr.build = build
    return fr


@partner("partner-banded-reverse-leg-raise")
def _p_leg_raise(c, t, L, row):
    """Kneeling behind the feet with the ends of the band in both hands."""
    main = row["_main"]
    yaw, off = 0.0, np.array([0.10, -1.72 * c.S, 0.0])
    an = local(joint(main, c, "foot.R") + np.array([0.0, 0.0, 0.0]), yaw, off)
    arms = arm_ik(lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.05, 0.36 * c.S, 0.34 * c.S]), (0, 0.4, 1), (1, -0.5, -0.4), curl=0.9)
    eq = [seg(f"band{sd}", (f"grip{sd}", (0, 0, 0)), an + np.array([SIDES[sd] * 0.045, 0.0, 0.0]), 0.008, "band") for sd in "LR"]
    eq.append(seg("bandT", an + np.array([-0.045, 0.0, 0.0]), an + np.array([0.0, 0.05, 0.0]), 0.009, "band"))
    eq.append(seg("bandU", an + np.array([0.045, 0.0, 0.0]), an + np.array([0.0, 0.05, 0.0]), 0.009, "band"))
    return _kneel(c, 20, arms, w=0.16, neck=8, equip=eq, spine=8), yaw, off


# ================================================================== both do the same, face to face or back to back
@x("partner-back-to-back-wall-sit")
def p_wall(c, t, L, row):
    """Back against back, feet a step forward, thighs level: both hold."""
    return _no(REG["wall_sit"].fn(c, t, L, dict(row, name_en="Wall Sit", equipment="wall")), "wall")


@partner("partner-back-to-back-wall-sit")
def _p_wall(c, t, L, row):
    return p_wall(c, t, L, row), 180.0, np.array([0.0, -0.165, 0.0])


GAP_HOOK = 1.02


@x("partner-hook-squat")
def p_hook(c, t, L, row):
    """Face to face, each other's wrists in the hands: both lean back on straight arms, squat deep and stand up together."""
    legs = c.feet(w=c.hw * 1.5 + 0.05, toe=20, y=0.10 * c.S)
    mid = 0.5 * GAP_HOOK * c.S
    arms = arm_ik(lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.15, mid + 0.055, fam.shoulder(D, Hp, c, sd)[2] - 0.03 - 0.10 * c.S]), lambda D, Hp, c_, sd: Z,
                  lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.5, -0.4, -0.8]), curl=0.85, fing=(0, 1, 0))
    fr = c.stand(legs, hk=L(0.975, 0.52), pel=(L(-4, 20), 0, 0), spine=(L(0, 4), 0, 0), neck=(L(4, -14), 0, 0), arms=arms, balance="shoulder")
    dz = 0.13
    fr.cons = [cn for cn in fr.cons if cn[0] != "joint"] + [("joint", "upperarm01.R", 1, mid + 0.055 - math.sqrt(max((c.Lh * 0.965) ** 2 - dz ** 2, 0.05)))]
    return fr


@partner("partner-hook-squat")
def _p_hook(c, t, L, row):
    return p_hook(c, t, L, row), 180.0, np.array([0.0, GAP_HOOK * c.S, 0.0])


GAP_SIT = 1.30


@x("partner-sit-up-hi-five")
def p_five(c, t, L, row):
    """Feet hooked together, knees bent: both lie back at the same time, sit up together and clap hands at the top."""
    up = L(0.0, 1.0)
    clap = _ez(0.45, 1.0, up)
    mid = 0.5 * GAP_SIT * c.S

    def tgt(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, sd)
        Rt = D[c.r.bi("spine01")]
        rest = c.lmk(D, Hp, "chest") + Rt @ (Y * 0.05 + X * SIDES[sd] * 0.09)
        top = np.array([SIDES[sd] * 0.16, mid - 0.012, sh[2] + 0.10 * c.S])
        d = top - sh
        n = float(np.linalg.norm(d))
        return rest * (1 - clap) + (sh + d * min(1.0, c.Lpf * 0.97 / n)) * clap
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: -X * SIDES[sd] * clap + (D[c.r.bi("spine01")] @ Z) * (1 - clap) + Z * 0.05,
                  lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.8, -0.3, -0.7]), key="palm", curl=0.1,
                  fing=lambda D, Hp, c_, sd: np.array([-SIDES[sd], 0.0, 0.2]) * (1 - clap) + np.array([0.0, 0.15, 1.0]) * clap)
    return supine_knees(c, t, L, row, arms=arms, pitch=L(-90, 3), spine=(L(0, 24), 0, 0), neck=(L(0, -16), 0, 0), feet_d=0.5 * GAP_SIT - 0.05, feet_w=0.24)


@partner("partner-sit-up-hi-five")
def _p_five(c, t, L, row):
    return _no(p_five(c, t, L, row), "mat"), 180.0, np.array([0.03, GAP_SIT * c.S, 0.0])


GAP_PLANK = 1.02


def _clap(c, u, down, gap):
    """Push-up position; the right hand (u: 0 on the floor, 1 against the partner's) reaches to the middle between both."""
    hw = c.sw * 1.15

    def reach(D, Hp, c_, sd):
        base = np.array([hw / 2, 0.0, 0.004])
        top = np.array([0.0, 0.5 * gap * c.S - 0.012, 0.33 * c.S])
        return base * (1 - u) + top * u + np.array([0.05, 0.0, 0.05]) * math.sin(math.pi * u)
    k = _ez(0.0, 0.7, u)
    over = arm_ik(reach, tuple(unit(np.array([-1.0, 0.15, 0.0]))), (0.25 + 0.3 * k, -1.0 + 0.7 * k, 0.25 - 1.0 * k), key="palm", curl=0.05, sides="R",
                  fing=tuple(unit(np.array([0.0, 1.0 - 0.75 * k, 1.0 * k]))))
    return fam.plank(c, down=down, hand_w=hw, arms_over=over if u > 1e-4 else None, feet_w=0.42 * c.S, equip=[E("mat", (0, -0.4, 0), eid="mat")], neck=(-14, 0, 0),
                     hands_on=True)


@x("partner-plank-and-reach")
def p_plank_reach(c, t, L, row):
    """Face to face in straight-arm planks: both lift one hand, clap in the middle and put it down (alternating)."""
    return _clap(c, L(0.0, 1.0), 0.0, GAP_PLANK)


@partner("partner-plank-and-reach")
def _p_plank_reach(c, t, L, row):
    return _twin(_no(p_plank_reach(c, t, L, row), "mat"), c, row), 180.0, np.array([0.0, GAP_PLANK * c.S, 0.0])


def _twin(fr, c, row):
    """In the left-hand reps of an alternating move the second person uses the other hand as well."""
    if row.get("_side", "R") != "L":
        return fr
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        F = np.array([-1.0, 1.0, 1.0])
        flip = lambda v: {k: (np.asarray(q, float) * F if isinstance(q, (np.ndarray, tuple, list)) and np.size(q) == 3 else q) for k, q in v.items()}
        D, Hp = c.torso(spec)
        arm = {sd: (A(D, Hp, c) if callable(A) else A) for sd, A in spec["arm"].items()}
        spec["arm"] = {"L": flip(arm["R"]), "R": flip(arm["L"])}
        return spec, eq, ex
    fr.build = build
    return fr


@x("partner-push-up-reach")
def p_push_reach(c, t, L, row):
    """Face to face: a push-up together, then one hand each comes up to clap in the middle (one hand, then the other)."""
    s = (2.0 * t) % 1.0
    down = float(_cyc(s, (0.0, 0.0), (0.24, 1.0), (0.50, 0.0), (1.0, 0.0)))
    u = float(_cyc(s, (0.0, 0.0), (0.50, 0.0), (0.72, 1.0), (0.80, 1.0), (1.0, 0.0)))
    fr = _clap(c, u, down, GAP_PLANK)
    return fr if t % 1.0 < 0.5 else _twin(fr, c, {"_side": "L"})


@partner("partner-push-up-reach")
def _p_push_reach(c, t, L, row):
    return _no(p_push_reach(c, t, L, row), "mat"), 180.0, np.array([0.0, GAP_PLANK * c.S, 0.0])


# ================================================================== a ball that changes hands
def _flight(c, gap, t0, t1, t, own, pt, arc=0.10):
    """The ball for the person who throws at t0: in the hands, or on its way to the other one (who catches it at t1)."""
    if own:
        return [H("medball", "C", "ball", eid="mb")]
    if not t0 < t < t1:
        return []
    u = (t - t0) / (t1 - t0)

    def ball(D, Hp, c_, ex):
        a = pt(D, Hp)
        return H("medball", "C", "ball", eid="mb", off=(-2 * a[0] * u, (gap - 2 * a[1]) * u, arc * 4 * u * (1 - u)))
    return [ball]


def _pass_arms(c, ext, low=0.0):
    """Both palms on the sides of a ball: at the chest (ext 0) or pushed away on long arms (ext 1)."""
    def mid(D, Hp):
        a = c.lmk(D, Hp, "goblet") + Y * 0.035 + Z * 0.02
        b = fam.sh_mid(D, Hp, c) + Y * c.Lp * 0.88 - Z * (0.06 + low)
        return a * (1 - ext) + b * ext

    def tgt(D, Hp, c_, sd):
        return mid(D, Hp) + X * SIDES[sd] * 0.118
    return arm_ik(tgt, (0, 0, 1), lambda D, Hp, c_, sd: np.array([SIDES[sd], -0.5, -0.7]), key="palm", curl=0.2, fing=(0, 0.5, 0.9)), mid


GAP_PASS = 1.75


def _chest_pass(c, t, gap, squat):
    """One person's half of a pass game: catch at 0, load, throw at .36, then wait with open hands; the ball flies until .5."""
    t = t % 1.0
    ext = float(_cyc(t, (0.0, 1.0), (0.11, 0.0), (0.24, 0.0), (0.36, 1.0), (0.44, 1.0), (0.62, 0.45), (0.86, 0.45), (1.0, 1.0)))
    arms, mid = _pass_arms(c, ext)
    own = t < 0.36 or t > 0.9999
    eq = _flight(c, gap, 0.3599, 0.5, t, own, mid, arc=0.10 if not squat else 0.12)
    if squat:
        k = float(_cyc(t, (0.0, 0.0), (0.05, 0.1), (0.20, 1.0), (0.34, 0.0), (1.0, 0.0)))
        legs = c.feet(w=c.hw * 1.4, toe=16)
        return c.stand(legs, hk=0.985 - 0.40 * k, pel=(3 + 30 * k, 0, 0), spine=(4 * k, 0, 0), neck=(-20 * k, 0, 0), arms=arms, equip=eq, balance="com")
    k = float(_cyc(t, (0.0, 0.0), (0.16, -1.0), (0.24, -1.0), (0.36, 1.0), (0.60, 0.0), (1.0, 0.0)))
    return c.stand(c.feet(w=c.hw * 1.2, toe=8, split=0.36 * c.S), hk=0.945, py=0.0, pel=(6 + 5 * k, 0, 0), neck=(-4 - 3 * k, 0, 0), arms=arms, equip=eq, balance="com")


@x("partner-medicine-ball-chest-pass")
def p_pass(c, t, L, row):
    """Face to face with one foot forward: chest pass, the partner catches with soft elbows and passes back (cycle)."""
    return _chest_pass(c, t, GAP_PASS * c.S, False)


@partner("partner-medicine-ball-chest-pass")
def _p_pass(c, t, L, row):
    return _chest_pass(c, t + 0.5, GAP_PASS * c.S, False), 180.0, np.array([0.0, GAP_PASS * c.S, 0.0])


@x("partner-squat-and-throw")
def p_sq_throw(c, t, L, row):
    """Squat with the ball at the chest, stand up fast and pass it; the partner catches, squats and sends it back (cycle)."""
    return _chest_pass(c, t, GAP_PASS * c.S, True)


@partner("partner-squat-and-throw")
def _p_sq_throw(c, t, L, row):
    return _chest_pass(c, t + 0.5, GAP_PASS * c.S, True), 180.0, np.array([0.0, GAP_PASS * c.S, 0.0])


def _toss(c, t, gap, mat=True):
    """One half of the sit-up toss: catch sitting, lie back with the ball on the chest, sit up and pass it (0 to .5), then
    wait upright with open hands."""
    t = t % 1.0
    up = float(_cyc(t, (0.0, 1.0), (0.22, 0.0), (0.44, 1.0), (1.0, 1.0)))
    ext = float(_cyc(t, (0.0, 1.0), (0.10, 0.0), (0.33, 0.0), (0.44, 1.0), (0.52, 1.0), (0.66, 0.4), (0.88, 0.4), (1.0, 1.0)))
    arms, mid = _pass_arms(c, ext, low=0.02)
    eq = _flight(c, gap, 0.4399, 0.5, t, t < 0.44 or t > 0.9999, mid, arc=0.03)
    legs = {sd: dict(ball=np.array([SIDES[sd] * 0.12 * c.S, 0.5 * gap - 0.05 * c.S, SOLE]), yaw=4, heel=0, pole=np.array([SIDES[sd] * 0.1, 0.2, 1.0])) for sd in "LR"}
    return fam.floor_body(c, pitch=-88 + 76 * up, legs=legs, arms=arms, spine=(18 * up, 0, 0), neck=(-6 * up, 0, 0), equip=([MAT(0.35)] if mat else []) + eq)


GAP_TOSS = 1.42


@x("partner-sit-up-toss")
def p_toss(c, t, L, row):
    """Feet together, knees bent: one lies back with the ball on the chest, sits up and passes it; the partner does the same
    (cycle)."""
    return _toss(c, t, GAP_TOSS * c.S)


@partner("partner-sit-up-toss")
def _p_toss(c, t, L, row):
    return _toss(c, t + 0.5, GAP_TOSS * c.S, mat=False), 180.0, np.array([0.03, GAP_TOSS * c.S, 0.0])


BACK = 0.52


def _full_twist(c, t):
    """Back to back: the ball comes in on the left at 0, travels round in front and is handed over on the right at .5; then
    the empty hands go back to the left."""
    t = t % 1.0
    tw = float(_cyc(t, (0.0, -1.0), (0.5, 1.0), (1.0, -1.0)))
    a = math.radians(125 * tw)
    r = 0.50 * c.S
    b = np.array([r * math.sin(a), 0.03 + r * math.cos(a), 1.13 * c.S])
    own = t < 0.5
    side = np.array([math.cos(a), -math.sin(a), 0.0])
    out = np.array([math.sin(a), math.cos(a), 0.0])

    def hand(sd):                                     # the near arm is bent, its forearm comes from below: that hand is turned up along the side of the ball
        q = math.radians(14 + 50 * min(1.0, max(0.0, SIDES[sd] * tw * 1.15)))
        return out * math.cos(q) + Z * math.sin(q), Z * math.cos(q) - out * math.sin(q)
    arms = arm_ik(lambda D, Hp, c_, sd: b + side * SIDES[sd] * 0.118, lambda D, Hp, c_, sd: hand(sd)[1],
                  lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([SIDES[sd] * 0.55, -0.7, -0.8]),          # the elbows go round with the chest
                  key="palm", curl=0.25, fing=lambda D, Hp, c_, sd: hand(sd)[0])
    return c.stand(c.feet(w=c.hw * 1.5, toe=10), hk=0.965, pel=(3, 0, 30 * tw), spine=(2, 0, 44 * tw), neck=(0, 0, 14 * tw), arms=arms, balance=None,
                   equip=[H("medball", "C", "ball", eid="mb")] if own else [])


@x("partner-medicine-ball-full-twist")
def p_full(c, t, L, row):
    """Back to back about a step apart: the ball goes round both people, handed over at the side (cycle)."""
    return _full_twist(c, t)


@partner("partner-medicine-ball-full-twist")
def _p_full(c, t, L, row):
    return _full_twist(c, t + 0.5), 180.0, np.array([0.0, -BACK * c.S, 0.0])


SIDE = {"f": 0.930, "m": 1.034}                                          # so far apart that both pairs of hands meet at the ball


def _rt(c, tw, ball=None, mat=True, reach=0.34):
    """Sitting with bent knees, leaning back, arms long; tw: how far the trunk is turned (degrees, + to the right)."""
    legs = {sd: dict(ball=np.array([SIDES[sd] * 0.1 * c.S, 0.60 * c.S, SOLE]), yaw=0, heel=0, pole=np.array([0, 0.3, 1])) for sd in "LR"}

    def tgt(D, Hp, c_, sd):
        Rt = D[c.r.bi("spine01")]
        return c.lmk(D, Hp, "goblet") + Rt @ Y * reach * c.S - Z * 0.16 + Rt @ X * SIDES[sd] * 0.118
    at = lambda v: (lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([SIDES[sd] * v[0], v[1], v[2]]))      # the hands turn with the chest
    arms = arm_ik(tgt, at((0, 0, 1)), at((1, -0.4, -0.6)), key="palm", curl=0.20, fing=at((0, 1, 0.12)))
    return fam.floor_body(c, pitch=-40, yaw=tw * 0.22, legs=legs, arms=arms, spine=(8, 0, tw * 0.78), neck=(0, 0, tw * 0.1), equip=([MAT(0.1)] if mat else []) + (ball or []))


@x("partner-russian-twist")
def p_rt(c, t, L, row):
    """Side by side on the mat: turn away with the ball, then turn to the partner and hand it over; it comes back the same way."""
    t = t % 1.0
    tw = float(_cyc(t, (0.0, 62.0), (0.25, -56.0), (0.5, 62.0), (0.62, 40.0), (0.88, 40.0), (1.0, 62.0)))
    return _rt(c, tw, ball=[H("medball", "C", "ball", eid="mb")] if t < 0.5 else [])


@partner("partner-russian-twist")
def _p_rt(c, t, L, row):
    t = (t + 0.5) % 1.0
    tw = float(_cyc(t, (0.0, -62.0), (0.25, 56.0), (0.5, -62.0), (0.62, -40.0), (0.88, -40.0), (1.0, -62.0)))
    return _rt(c, tw, ball=[H("medball", "C", "ball", eid="mb")] if t < 0.5 else []), 0.0, np.array([SIDE[c.g] * c.S, 0.0, 0.0])
