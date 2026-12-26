"""6.0, second look at every move against its own instructions: the ones whose picture showed another exercise, a start or
an end that the steps do not have, or straps, bars and hands in the wrong place.  Same register as tpl_x54."""
from .templates import E, H, seg, X, Y, Z, np, math, SIDES, REG
from .equipment import rx
from .poses import SOLE, frame3, SKIN_FLOOR
from .rig import unit
from . import fam
from .fam import arm_fk, arm_ik, legs_fk, BENCH_H
from .tpl_v3 import keyed_stand, _interp
from .tpl_x54 import x, X54, DOME, _with_eq, _keys, _handles, _strap_arms, side_plank_x
from .tpl_floor import MAT, supine_knees, supine_legs, palms_floor, kneeling, side_arms
from . import tpl_lower


def _ez(a, b, u):
    """0..1 eased between a and b."""
    k = min(1.0, max(0.0, (u - a) / max(b - a, 1e-9)))
    return 0.5 - 0.5 * math.cos(math.pi * k)


def _cyc(t, *keys):
    """keys: (time, value) ... eased between neighbours; the last time is 1."""
    for (t0, a), (t1, b) in zip(keys[:-1], keys[1:]):
        if t <= t1:
            k = _ez(t0, t1, t)
            return np.asarray(a, float) * (1 - k) + np.asarray(b, float) * k
    return np.asarray(keys[-1][1], float)


# ================================================================== suspension straps
def on_straps(c, fr, reach=0.84, anchor=None, wide=0.0):
    """Any standing frame facing the anchor with both hands on the handles in front of the chest."""
    anchor = np.array([0.0, 1.35 * c.S, 2.4]) if anchor is None else anchor
    arms = arm_ik(lambda D, Hp, c_, sd: fam.shoulder(D, Hp, c, sd) + unit(np.array([SIDES[sd] * wide, 1.0, 0.12])) * c.Lh * reach,
                  (-0.2, 0, 1), (0.5, -0.5, -1), curl=0.85)
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        spec["arm"] = {sd: A(D, Hp, c) for sd, A in arms.items()}
        eq = [e for e in eq if e.get("kind") != "trx_anchor" and not str(e.get("id", "")).startswith("strap")]
        return spec, eq + tpl_lower.trx_straps(c, anchor), ex
    fr.build = build
    return fr


def _bare(row, name):
    return dict(row, equipment="standing", name_en=name)


@x("suspension-squat")
def susp_squat(c, t, L, row):
    """Facing the anchor, straight arms in front of the chest on taut straps: the hips sit back into a deep squat."""
    return on_straps(c, REG["squat"].fn(c, t, L, _bare(row, "Squat")), reach=0.97)


@x("suspension-cossack-squat")
def susp_cossack(c, t, L, row):
    """Very wide stance facing the anchor, hands on the handles: the weight shifts over one bent leg, the other stays
    straight with the toes up."""
    return on_straps(c, REG["cossack_squat"].fn(c, t, L, _bare(row, "Cossack Squat")), reach=0.86)


@x("suspension-lateral-lunge")
def susp_lateral(c, t, L, row):
    """Facing the anchor on the handles: a big step to the side, the hips sit back over the bent leg."""
    return on_straps(c, REG["lateral_lunge"].fn(c, t, L, _bare(row, "Lateral Lunge")), reach=0.86)


@x("suspension-calf-raise")
def susp_calf(c, t, L, row):
    """Leaning back a little on straight arms and taut straps, body straight: up onto the toes and slowly down."""
    k = L(0.0, 1.0)
    legs = c.feet(w=c.hw * 0.95, toe=6)
    for sd in legs:
        legs[sd]["heel"] = 28 * k
    fr = c.stand(legs, pz=c.pz * 0.985 + c.ankle_rise(28 * k), py=-0.12, pel=(-8, 0, 0), balance=None, reach=False)
    return on_straps(c, fr, reach=0.99)


@x("suspension-ice-skater")
def susp_skater(c, t, L, row):
    """Facing the anchor on the handles: from one bent leg a leap sideways onto the other, the free leg crossing behind."""
    return on_straps(c, REG["skater_jump"].fn(c, t, L, _bare(row, "Skater Jump")), reach=0.8)


X54["suspension-balance-lunge"] = X54["suspension-reverse-lunge-to-knee-drive"]


@x("suspension-lunge", "suspension-split-squat", "suspension-pulse-lunge", "balance-trainer-single-leg-suspension-lunge")
def rear_foot_cradle(c, t, L, row):
    """Facing away from the anchor, the top of the back foot in a cradle at shin height: the front leg bends until the thigh
    is about level while the back leg slides back (the pulse version stays low; the trainer version stands on the dome)."""
    dome = DOME if "balance" in row["key"] else 0.0
    pulse = "pulse" in row["key"]
    k = L(0.62, 1.0) if pulse else L(0.0, 1.0)
    fy = 0.2 * c.S
    legs = {"R": c.foot(c.hw * 0.45, fy, 8)}
    if dome:
        legs["R"]["ball"] = legs["R"]["ball"] + np.array([0, 0, dome])
        legs["R"]["surf"] = dome
    a = np.array([-c.hw * 0.42, fy - (0.50 + 0.40 * k) * c.S, 0.42 + dome * 0.6 - 0.03 * k])
    legs["L"] = dict(ankle=a, fdir=np.array([0, -0.85, -0.5]), fup=np.array([0, 0.5, -0.85]), pole=np.array([0, 0.45, -1]))
    fr = c.stand(legs, pz=c.pz * (0.965 - 0.36 * k) + dome * 0.97, py=0.10 * c.S - 0.10 * k, pel=(4 + 9 * k, 0, 0), neck=(-6 * k, 0, 0), hold="hips",
                 balance=None, reach=False, planted=("R",), equip=[E("bosu", (c.hw * 0.45, fy, 0), eid="bosu")] if dome else [])
    anchor = np.array([-c.hw * 0.42, fy - 0.95 * c.S, 2.45])

    def toe(dx):
        def f(p, D, Hp, cx):
            i = c.r.bi("foot.L")
            m = 0.45 * Hp[i] + 0.55 * Hp[c.r.bi("toe3-1.L")]
            return m + X * dx - Z * 0.02
        return f
    return _with_eq(fr, [E("trx_anchor", anchor * np.array([1, 1, 0]), eid="trx", h=float(anchor[2])), seg("strapA", anchor, toe(-0.065), 0.011, "strap"),
                         seg("strapB", anchor, toe(0.065), 0.011, "strap"), seg("cradle", toe(-0.065), toe(0.065), 0.02, "strap")])


@x("suspension-forward-lunge-with-chest-stretch")
def susp_chest_stretch(c, t, L, row):
    """Facing away from the anchor, handles held with the arms out at shoulder height: a long step forward, and the arms
    drift back a little so that the chest opens."""
    k = L(0.0, 1.0)
    fr = tpl_lower.forward_lunge(c, t, L, _bare(row, "Lunge"))
    arms = arm_fk((1.0, 0.22 - 0.42 * k, 0.04), elbow=9, thumb="up", bend=(0, 1, 0), curl=0.85)
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        spec["arm"] = {sd: A(D, Hp, c) if callable(A) else A for sd, A in arms.items()}
        return spec, eq, ex
    fr.build = build
    return _with_eq(fr, _handles(c, np.array([0.0, -1.15 * c.S, 2.45])))


def lean_body(c, lean, arms, anchor, knees=False, heel=48.0, foot_y=0.0, neck=(0, 0, 0), equip=(), fit=True, side="LR"):
    """The body as one straight line from the toes (or the knees) leaning forward by `lean` degrees, hands on handles whose
    straps come from an anchor behind."""
    a = math.radians(lean)
    ax = np.array([0.0, math.sin(a), math.cos(a)])
    if knees:
        r = c.r
        d = r.pc_rest - 0.5 * (r.joint("lowerleg01.R") + r.joint("lowerleg01.L"))
        n = float(np.linalg.norm(d[1:]))
        pel = np.array([0.0, foot_y, 0.055]) + ax * n
        legs = {sd: dict(thigh=-ax + X * SIDES[sd] * 0.07, knee=90 - lean, kbend=np.array([0, -1, 0.0]), fdir=np.array([0, -1, -0.25]), fup=np.array([0, 0.25, 1])) for sd in "LR"}
        fr = c.stand(legs, pz=float(pel[2]), py=float(pel[1]), pel=(lean, 0, 0), neck=neck, arms=arms, balance=None, reach=False, planted=(),
                     equip=[MAT(0.35)] + list(equip), settle=[("floor", SKIN_FLOOR)])
    else:
        legs = c.feet(w=0.24 * c.S, toe=2)
        for sd in legs:
            legs[sd]["ball"] = legs[sd]["ball"] + np.array([0, foot_y, 0])
            legs[sd]["heel"] = heel
        base = np.array([0.0, foot_y - 0.02, 0.0])
        rise = c.ankle_rise(heel)
        pel = base + np.array([0, 0, rise * 0.8]) + ax * c.pz * 0.985
        fr = c.stand(legs, pz=float(pel[2]), py=float(pel[1]), pel=(lean, 0, 0), neck=neck, arms=arms, balance=None, reach=False, equip=list(equip))
        fr.cons.append(("reach_legs", -ax, ["L", "R"]))
    return _with_eq(fr, [dict(E("trx_anchor", anchor * np.array([1, 1, 0]), eid="trx", h=float(anchor[2])), fit=fit)] +
                    [seg(f"strap{sd}", anchor, (f"grip{sd}", (0, 0, 0)), 0.012, "strap") for sd in side])


def _reach(c, ang, side=0.05, k=0.97):
    """Straight arms: `ang` degrees from hanging down (0) over the front (90) to overhead (180), in the frame of the chest."""
    a = math.radians(ang)

    def f(D, Hp, c_, sd):
        Rt = D[c.r.bi("spine01")]
        return fam.shoulder(D, Hp, c, sd) + Rt @ unit(np.array([SIDES[sd] * side, math.sin(a), -math.cos(a)])) * c.Lh * k
    return f


@x("suspension-chest-press")
def susp_press(c, t, L, row):
    """Facing away from the anchor, handles in front of the chest, body straight and leaning on them: the chest lowers between
    the handles and presses back."""
    k = L(0.0, 1.0)

    def tgt(D, Hp, c_, sd):
        Rt = D[c.r.bi("spine01")]
        sh = fam.shoulder(D, Hp, c, sd)
        return sh + Rt @ (np.array([SIDES[sd] * (0.02 + 0.10 * k), 0.0, -0.05 - 0.10 * k]) * c.S) + (Rt @ Y) * c.Lh * (0.965 - 0.66 * k)
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: -SIDES[sd] * X, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([SIDES[sd] * 0.9, -0.7, -0.35]), curl=0.88)
    return lean_body(c, 36 + 14 * k, arms, np.array([0.0, -0.95 * c.S, 2.45]), neck=(-10, 0, 0))


@x("suspension-chest-fly")
def susp_fly(c, t, L, row):
    """Leaning on the handles with straight arms in front of the chest: the arms open to the sides so that the body lowers,
    then come together again."""
    k = L(0.0, 1.0)
    b = math.radians(8 + 64 * k)

    def tgt(D, Hp, c_, sd):
        Rt = D[c.r.bi("spine01")]
        return fam.shoulder(D, Hp, c, sd) + Rt @ np.array([SIDES[sd] * math.sin(b), math.cos(b), -0.06]) * c.Lh * 0.955
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ Z, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([SIDES[sd] * 0.6, -1.0, -0.2]), curl=0.88)
    return lean_body(c, 32 + 20 * k, arms, np.array([0.0, -0.95 * c.S, 2.45]), neck=(-10, 0, 0))


@x("suspension-triceps-extension")
def susp_triceps(c, t, L, row):
    """Facing away from the anchor, leaning forward with straight arms above the head: the elbows bend until the hands are at
    the forehead and the body moves forward, then straighten."""
    k = L(0.0, 1.0)

    def tgt(D, Hp, c_, sd):
        Rt = D[c.r.bi("spine01")]
        sh = fam.shoulder(D, Hp, c, sd)
        far = sh + Rt @ unit(np.array([SIDES[sd] * 0.02, 0.62, 0.78])) * c.Lh * 0.97
        near = c.lmk(D, Hp, "forehead") + Rt @ np.array([SIDES[sd] * 0.085, 0.10, 0.05])
        return far * (1 - k) + near * k
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: -SIDES[sd] * X, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([SIDES[sd] * 0.12, 1.0, -0.25]), curl=0.9)
    return lean_body(c, 30 + 17 * k, arms, np.array([0.0, -0.95 * c.S, 2.45]), neck=(-4, 0, 0))


@x("suspension-fallout")
def susp_fallout(c, t, L, row):
    """Back to the anchor, up on the toes, handles in straight arms in front of the thighs: the arms rise overhead and the
    straight body falls forward; the arms press down to come back."""
    k = L(0.0, 1.0)
    arms = arm_ik(_reach(c, 42 + 118 * k), lambda D, Hp, c_, sd: -SIDES[sd] * X, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([SIDES[sd], -0.3, -0.2]), curl=0.88)
    return lean_body(c, 12 + 38 * k, arms, np.array([0.0, -0.75 * c.S, 2.45]), neck=(-8, 0, 0))


@x("suspension-ab-rollout")
def susp_rollout(c, t, L, row):
    """Kneeling with the back to the anchor, straight arms in front of the thighs: the arms reach forward and up while the body
    leans forward in one line from the knees to the head."""
    k = L(0.0, 1.0)
    arms = arm_ik(_reach(c, 46 + 116 * k), lambda D, Hp, c_, sd: -SIDES[sd] * X, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([SIDES[sd], -0.3, -0.2]), curl=0.88)
    return lean_body(c, 8 + 44 * k, arms, np.array([0.0, -0.8 * c.S, 2.3]), knees=True, neck=(-8, 0, 0))


@x("suspension-hamstring-curl")
def susp_ham_curl(c, t, L, row):
    """On the back with the heels in the cradles, hips up and the body straight: the knees bend and pull the heels toward the
    hips while the hips stay up."""
    k = L(0.0, 1.0)
    ay, az = (0.98 - 0.36 * k) * c.S, 0.42
    a = np.array([0, 1.05 * c.S, 2.4])
    legs = {sd: dict(ankle=np.array([SIDES[sd] * 0.09, ay, az]), fdir=np.array([0, 0.3, 1]), fup=np.array([0, -1, 0.3]), pole=np.array([0, 0.1, 1])) for sd in "LR"}

    def strap(sd):
        def f(p, D, Hp, cx):
            return Hp[c.r.bi(f"foot.{sd}")] + np.array([0.0, 0.03, -0.03])
        return f
    eq = [E("trx_anchor", a * [1, 1, 0], eid="trx", h=a[2]), seg("strapL", a, strap("L"), 0.012, "strap"), seg("strapR", a, strap("R"), 0.012, "strap")]
    return fam.floor_body(c, pitch=-112 - 7 * k, legs=legs, arms=palms_floor(c, -0.3), equip=[MAT(0.1)] + eq, cons=[("joint", "upperarm01.R", 1, -0.36 * c.S)])


@x("suspension-atomic-push-up")
def susp_atomic(c, t, L, row):
    """Toes in the cradles, a plank on the hands: one push-up, then the knees tuck to the chest and straighten (cycle)."""
    fh = 0.45
    if t <= 0.5:
        fr = fam.plank(c, down=0.95 * math.sin(math.pi * t / 0.5) ** 2 if False else 0.95 * (0.5 - 0.5 * math.cos(2 * math.pi * t / 0.5)), feet_h=fh, equip=[MAT(-0.1)],
                       neck=(-8, 0, 0), hands_on=True)
        k = 0.0
    else:
        k = 0.5 - 0.5 * math.cos(2 * math.pi * (t - 0.5) / 0.5)
        memo = c.__dict__.setdefault("_cache", {})
        if "susp_atomic" not in memo:                         # where the straight plank settles: the tuck starts and ends there
            sec, c.r.sec_offsets = getattr(c.r, "sec_offsets", None), None
            memo["susp_atomic"] = c.run(fam.plank(c, down=0.0, feet_h=fh, equip=[MAT(-0.1)], neck=(-8, 0, 0), hands_on=True)).info["adj"].copy()
            c.adj, c.r.sec_offsets = np.zeros(3), sec
        fr = fam.plank(c, down=0.0, feet_h=fh, equip=[MAT(-0.1)], neck=(-8 + 10 * k, 0, 0), hands_on=True, spine=(26 * k, 0, 0))
        b0 = fr.build

        q = k ** 1.7                                          # straight legs begin to bend softly

        def build():
            spec, eq, ex = b0()
            start = {sd: fam.planted_ankle(c, spec["leg"][sd], sd) for sd in "LR"}      # where the straight legs of the plank have the feet
            base = np.asarray(spec["pelvis"], float) + (memo["susp_atomic"] if k > 0.02 else 0.0)
            spec["pelvis"] = base + np.array([0.0, 0.10 * c.S, 0.14 * c.S]) * q
            spec["pel"] = (spec["pel"][0] - 4 * q, 0, 0)
            D, Hp = c.torso(spec)
            lg = {}
            for sd in "LR":
                hip = Hp[c.r.bi(f"upperleg01.{sd}")]
                a0, Rf = start[sd]
                a1 = np.array([SIDES[sd] * 0.09, hip[1] - 0.12 * c.S, fh + 0.06])
                tw = lambda v0, v1: unit(np.asarray(v0, float) * (1 - q) + unit(np.asarray(v1, float)) * q)
                lg[sd] = dict(ankle=a0 * (1 - q) + a1 * q, fdir=tw(Rf @ Y, (0, -0.5, -1)), fup=tw(Rf @ Z, (0, -1, 0.5)), pole=tw((0, 0.4, -1.0), (0, 1.0, -0.6)))
            if k > 0.02:
                spec["leg"] = lg
            return spec, eq, ex
        fr.build = build
        if k > 0.02:
            fr.planted = []
            fr.cons = [cn for cn in fr.cons if cn[0] != "reach_legs"]
    a = np.array([0.0, -1.05 * c.S, 2.45])

    def ank(sd):
        def f(p, D, Hp, cx):
            return 0.6 * Hp[c.r.bi(f"foot.{sd}")] + 0.4 * Hp[c.r.bi(f"toe3-1.{sd}")]
        return f
    return _with_eq(fr, [E("trx_anchor", a * [1, 1, 0], eid="trx", h=a[2]), seg("strapL", a, ank("L"), 0.012, "strap"), seg("strapR", a, ank("R"), 0.012, "strap")])


# ================================================================== barbell
@x("barbell-hack-squat")
def hack_squat_bar(c, t, L, row):
    """The bar behind the legs, arms straight, chest up: the legs drive until the body stands, the bar close to the back of
    the legs all the way."""
    k = L(0.0, 1.0)
    legs = c.feet(w=c.hw * 1.15, toe=12)
    for sd in legs:
        legs[sd]["heel"] = 14 * (1 - k)

    def tgt(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, sd)
        y = c.heel_y - 0.085 * c.S + 0.02 * k
        z = 0.235 + (c.pz * 0.985 - 0.10 * c.S - 0.235) * k
        p = np.array([SIDES[sd] * c.sw * 0.66, y, z])
        d = p - sh
        return sh + d * min(1.0, c.Lh * 0.985 / np.linalg.norm(d))
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: SIDES[sd] * X * -1.0, (0.6, -1, 0.1), curl=0.9)
    return c.stand(legs, pz=c.pz * (0.52 + 0.465 * k), py=-0.03 * (1 - k), pel=(24 * (1 - k) - 2 * k, 0, 0), neck=(-14 * (1 - k), 0, 0), arms=arms,
                   equip=[H("barbell", "C", "bar", eid="bar")], balance=None, load=0.4)


def _bar_hold(c, a, b, m, gw):
    """Arms and bar between two named bar holds (0 = the first, 1 = the second)."""
    return dict(hold=(a, dict(gw=gw)), hold2=(b, dict(gw=gw)), mix=m)


@x("snatch-balance")
def snatch_balance(c, t, L, row):
    """The bar on the back with a wide grip: a small dip, then the body drops into a full squat under the bar while the arms
    punch straight; it stands up and the bar comes back to the back (cycle)."""
    kv = dict(z=float(_cyc(t, (0.0, 0.985), (0.12, 0.90), (0.20, 0.975), (0.42, 0.50), (0.56, 0.50), (0.80, 0.985), (1.0, 0.985))),
              m=float(_cyc(t, (0.0, 0.0), (0.20, 0.0), (0.38, 1.0), (0.82, 1.0), (1.0, 0.0))))
    q = (0.985 - kv["z"]) / 0.485
    legs = c.feet(w=c.hw * 1.35 + 0.08, toe=24)
    gw = c.sw * 2.25
    return c.stand(legs, hk=kv["z"], pel=(3 + 25 * q, 0, 0), neck=(-22 * q, 0, 0), balance="com", load=0.3, **_bar_hold(c, "back_bar", "oh_bar", kv["m"], gw))


@x("front-squat-to-jerk")
def front_squat_jerk(c, t, L, row):
    """The bar in the front rack: one full front squat, up, a short dip and a hard drive, and the bar is locked overhead; it
    comes back to the shoulders (cycle)."""
    z = float(_cyc(t, (0.0, 0.985), (0.20, 0.52), (0.42, 0.985), (0.50, 0.90), (0.58, 1.0), (0.66, 0.93), (0.76, 0.985), (1.0, 0.985)))
    m = float(_cyc(t, (0.0, 0.0), (0.52, 0.0), (0.66, 1.0), (0.84, 1.0), (1.0, 0.0)))
    q = max(0.0, (0.985 - z) / 0.465)
    legs = c.feet(w=c.hw * 1.3 + 0.06, toe=20)
    return c.stand(legs, hk=z, pel=(2 + 22 * q, 0, 0), neck=(-18 * q, 0, 0), balance="com", load=0.3, **_bar_hold(c, "front_bar", "oh_bar_n", m, c.rack_gw))


@x("kettlebell-jerk")
def kb_jerk(c, t, L, row):
    """The bell in the rack with the elbow at the ribs: dip, drive up hard, dip again under it with a locked arm, and stand."""
    z = float(_cyc(t, (0.0, 0.985), (0.18, 0.87), (0.30, 1.0), (0.42, 0.88), (0.58, 0.985), (1.0, 0.985)))
    m = float(_cyc(t, (0.0, 0.0), (0.22, 0.0), (0.42, 1.0), (0.72, 1.0), (1.0, 0.0)))
    legs = c.feet(w=c.hw * 1.25, toe=12)

    def tgt(D, Hp, c_, sd):
        Rt = D[c.r.bi("spine01")]
        sh = fam.shoulder(D, Hp, c, sd)
        rack = sh + Rt @ (np.array([-0.055, 0.135, -0.025]) * c.S)
        top = sh + Rt @ np.array([0.0, 0.0, 1.0]) * c.Lh * 0.97
        side = Rt @ np.array([0.09, 0.10, 0.0]) * math.sin(math.pi * m)
        return rack * (1 - m) + top * m + side
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: unit((-X) * (1 - m) + (-Y - 0.3 * X) * m), lambda D, Hp, c_, sd: np.array([0.45, 0.25, -1.0]) * (1 - m) + np.array([0.9, -0.2, -0.2]) * m, curl=0.9,
                  sides="R", fing=lambda D, Hp, c_, sd: unit(np.array([-0.35, 0.1, 1.0])))
    arms.update(arm_fk((0.42, 0.05, -1.0), elbow=14, sides="L"))
    return c.stand(legs, hk=z, pel=(2, 0, 0), arms=arms, equip=[H("kettlebell", "R", "kb_up")], balance="com", load=0.1)


# ================================================================== lying on the back
@x("figure-4-glute-stretch")
def figure_four(c, t, L, row):
    """On the back, the right ankle across the left thigh just above the knee, both hands behind the left thigh: they pull that
    thigh toward the chest."""
    k = L(0.0, 1.0)
    a = math.radians(106 + 14 * k + (7 if c.g == "f" else 0))
    th = np.array([-0.05, math.cos(a), math.sin(a)])
    fr = supine_legs(c, legs_fk((0.05, math.cos(a), math.sin(a)), knee=92, kbend=(0, 1, -0.4), sides="LR"), spine=(11 + 4 * k, 0, 0), neck=(4, 0, 0))
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        dm = c.r.dims["L"]
        hipL = Hp[c.r.bi("upperleg01.L")]
        thL = unit(th)
        knL = hipL + thL * dm["T1"]
        front = unit(np.cross(X, thL))                       # out of the front of the raised thigh (toward the head)
        if front @ Y > 0:
            front = -front
        shin = -front * 0.35 + np.array([0, 0.9, 0.05])
        spec["leg"]["L"] = dict(thigh=thL, knee=84, kbend=unit(shin), fdir=np.array([0, 0.5, 0.8]))
        on = knL - thL * 0.10 * c.S + front * 0.085 * c.S - X * 0.045 * c.S       # the ankle rests above the left knee
        spec["leg"]["R"] = dict(ankle=on, fdir=unit(np.array([-0.35, 0.25, 0.8])), fup=unit(np.array([-1.0, 0.0, -0.2])), pole=np.array([1.0, 0.05, 0.25]))
        back = hipL + thL * dm["T1"] * 0.60 - front * 0.085 * c.S
        spec["arm"] = {sd: dict(palm=back + X * SIDES[sd] * 0.028 + thL * 0.01, thumb=thL, fing=unit(np.array([-SIDES[sd] * 1.0, 0.25, 0.1])),
                                pole=np.array([SIDES[sd] * 1.0, 0.2, -0.5]) if sd == "L" else np.array([0.55, -0.15, 1.0]), curl=0.35) for sd in "LR"}      # the right arm comes over the right thigh, through the gap
        return spec, eq, ex
    fr.build = build
    return fr


def _stick(c, sag=0.0):
    """A wooden stick through both hands."""
    return H("pvc", "C", "bar", eid="bar")


@x("dowel-shoulder-flexion")
def dowel_flexion(c, t, L, row):
    """On the back with bent knees, a stick at shoulder width on the thighs in straight arms: it rises in an arc over the head."""
    a = math.radians(L(34, 172))
    arms = arm_fk((0.05, math.sin(a), -math.cos(a)), elbow=4, thumb="in", curl=0.9, world=False)
    return supine_knees(c, t, L, row, arms=arms, equip=[_stick(c)])


@x("hamstring-slide")
def ham_slide(c, t, L, row):
    """On the back, heels on sliders and hips up in a bridge: the feet slide away until the legs are nearly straight, then the
    heels pull back; the hips stay up."""
    k = L(0.0, 1.0)
    fy = (0.52 + 0.42 * k) * c.S
    legs = {sd: dict(ankle=np.array([SIDES[sd] * 0.11 * c.S, fy, 0.095]), fdir=np.array([0, 0.75 - 0.4 * k, 0.45 + 0.4 * k]), fup=np.array([0, -0.5, 1]), pole=np.array([0, 0.2, 1])) for sd in "LR"}
    pads = [E("slider", (SIDES[sd] * 0.11 * c.S, fy + 0.0, 0), eid=f"sl{sd}", dyn=True) for sd in "LR"] if "slider" in _kinds() else []
    return fam.floor_body(c, pitch=-119 + 12 * k, legs=legs, arms=palms_floor(c, 0.02, w=0.25), equip=[MAT(0.0)] + pads, cons=[("joint", "upperarm01.R", 1, -0.36 * c.S)])


def _kinds():
    from . import equipment as EQ
    return EQ.KINDS


@x("leg-raise-with-dumbbell-pull-over")
def leg_raise_pullover(c, t, L, row):
    """On the back, a dumbbell in both hands over the chest and the legs up: the dumbbell goes behind the head and the legs
    toward the floor at the same time, then both come back."""
    k = L(0.0, 1.0)
    a = math.radians(86 - 70 * k)
    legs = legs_fk((0.05, math.cos(a), math.sin(a)), knee=8, kbend=(0, 0, -1), fdir=(0, -math.sin(a), math.cos(a)))
    b = math.radians(92 + 74 * k)

    def tgt(D, Hp, c_, sd):
        Rt = D[c.r.bi("spine01")]
        return fam.sh_mid(D, Hp, c) + Rt @ np.array([0.0, math.sin(b), -math.cos(b)]) * c.Lh * 0.95 + X * SIDES[sd] * 0.035
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([0.0, math.cos(b) * -1.0, -math.sin(b)]) * -1.0, (1, -0.4, 0.2), curl=0.8)
    return supine_legs(c, legs, arms=arms, equip=[H("dumbbell", "C", "vert", eid="db")])


@x("decline-reverse-crunch")
def decline_rev_crunch(c, t, L, row):
    """On a sloped bench with the head at the high end, hands on the edge behind the head, knees bent: the knees come to the chest
    and the hips roll off the bench."""
    k = L(0.0, 1.0)
    ang = 22.0
    Rb = rx(-ang)
    th = unit(np.array([0.05, 0.62 - 0.72 * k, 0.78 + 0.22 * k]))
    legs = {sd: dict(thigh=np.array([SIDES[sd] * th[0], th[1], th[2]]), knee=92 + 14 * k, kbend=np.array([0, 1, -0.35]), fdir=np.array([0, 0.8, 0.5])) for sd in "LR"}
    piv = np.array([0, 0.0, BENCH_H])
    n, along = Rb @ Z, Rb @ Y
    sup = [("plane", piv + along * -0.15, n, X, 0.14, along, 0.62, 0.006)]

    def edge(D, Hp, c_, sd):
        return c.lmk(D, Hp, "head_top") + X * SIDES[sd] * 0.13 + along * -0.02 - n * 0.09
    arms = arm_ik(edge, lambda D, Hp, c_, sd: -SIDES[sd] * X, lambda D, Hp, c_, sd: np.array([SIDES[sd] * 1.0, -0.2, 0.9]), curl=0.85)
    return c.stand(legs, pz=BENCH_H + 0.10, py=0.28, pel=(-(90 - ang) - 26 * k, 0, 0), spine=(24 * k, 0, 0), neck=(6, 0, 0), arms=arms, balance=None, reach=False,
                   planted=(), equip=[E("bench", (0, 0.0, 0), R=fam.rz(180), eid="bench", decline=ang)], settle=sup)


# ================================================================== lying face down
def _prone(c, arms, legs=None, chest=0.0, neck=-12.0):
    legs = legs or {sd: dict(thigh=np.array([SIDES[sd] * 0.06, -1, 0.02]), knee=4, kbend=np.array([0, 0, 1]), fdir=np.array([0, -1, -0.45])) for sd in "LR"}
    return fam.floor_body(c, pitch=90, legs=legs, arms=arms, spine=(-chest, 0, 0), neck=(neck, 0, 0), equip=[MAT(0.2)])


def _prone_arm(a_deg, lift, elbow=4.0):
    """Arms just above the floor at a_deg from overhead (0) over the sides (90) to the thighs (180), palms down."""
    a = math.radians(a_deg)
    out = {}
    for sd in "LR":
        s = SIDES[sd]
        d = np.array([s * math.sin(a), math.cos(a), lift])
        th = np.array([s * -math.cos(a), math.sin(a), 0.0])
        out.update(arm_fk(tuple(d * np.array([s, 1, 1])), elbow=elbow, thumb=tuple(th * np.array([s, 1, 1])) if False else "fwd", world=True, sides=sd))
        f = out[sd]

        def g(D, Hp, c_, f=f, th=th):
            A = dict(f(D, Hp, c_) if callable(f) else f)
            A["thumb"] = th
            return A
        out[sd] = g
    return out


@x("reverse-snow-angel")
def reverse_angel(c, t, L, row):
    """Face down with the forehead near the mat, arms lifted beside the thighs, palms down: they sweep in a wide arc to overhead
    and back without touching the floor."""
    return _prone(c, _prone_arm(L(168, 16), 0.10), chest=7, neck=-8)


@x("prone-y-t-w-raise")
def prone_ytw(c, t, L, row):
    """Face down: the arms lift in a Y, open to a T, then the elbows bend into a W and pull back (cycle)."""
    ang, el, lift = _cyc(t, (0.0, (34, 4, 0.03)), (0.10, (34, 4, 0.24)), (0.34, (90, 4, 0.20)), (0.44, (90, 4, 0.24)), (0.68, (116, 98, 0.20)), (0.80, (122, 104, 0.26)), (1.0, (34, 4, 0.03)))
    a = math.radians(float(ang))
    arms = arm_fk((math.sin(a), math.cos(a), float(lift)), elbow=float(el), bend=(0, 1, 0.12), thumb="up", world=True)
    return _prone(c, arms, chest=7, neck=-8)


@x("prone-flutter-kick")
def prone_flutter(c, t, L, row):
    """Face down with the forehead on the hands: both straight legs are held just off the floor and flutter up and down, one against the other (cycle)."""
    u = math.sin(4 * math.pi * t)                        # two flutters per clip
    legs = {sd: dict(thigh=np.array([SIDES[sd] * 0.05, -1, 0.10 + 0.10 * (u if sd == "R" else -u)]), knee=4, kbend=np.array([0, 0, 1]), fdir=np.array([0, -1.0, -0.1]), fup=np.array([0, 0.1, -1.0])) for sd in "LR"}
    arms = fam.under_brow(c)
    return c.stand(legs, pz=0.15, pel=(90, 0, 0), arms=arms, neck=(-24, 0, 0), balance=None, reach=False, equip=[MAT(0.2)], settle=[("floor_part", c._region("noarms"), -0.002)], planted=())


# ================================================================== standing
@x("side-bend-stretch")
def side_bend_stretch(c, t, L, row):
    """The right arm overhead, the left hand on the hip: the body leans slowly to the left until the right side stretches."""
    k = L(0.0, 1.0)
    legs = c.feet(w=c.hw * 1.35, toe=8)
    arms = dict(fam.hand_on_hip(c, sides="L"))
    arms.update(arm_fk((-0.10 - 0.26 * k, 0.03, 1.0), elbow=14, bend=(-1, 0, 0), thumb="fwd", curl=0.15, sides="R"))
    return c.stand(legs, hk=0.99, px=0.05 * k, pel=(0, -5 * k, 0), spine=(0, -30 * k, 0), neck=(0, -10 * k, 0), arms=arms, balance="com")


@x("band-y-raise")
def band_y(c, t, L, row):
    """Facing a low anchor, crossed band ends in straight arms in front of the thighs: the arms rise and open into a Y beside the
    ears."""
    k = L(0.0, 1.0)
    a = math.radians(18 + 150 * k)
    arms = arm_fk((0.10 + 0.42 * k, math.sin(a) + 0.12, -math.cos(a)), elbow=6, thumb="up" if k > 0.5 else "fwd", curl=0.9)
    arms = arm_ik(lambda D, Hp, c_, sd: fam.shoulder(D, Hp, c, sd) + D[c.r.bi("spine01")] @ unit(np.array([SIDES[sd] * (0.06 + 0.46 * k), math.sin(a) + 0.10, -math.cos(a)])) * c.Lh * 0.97,
                  lambda D, Hp, c_, sd: unit(np.array([-SIDES[sd] * 0.6, math.cos(a) * 0.9 + 0.2, math.sin(a) + 0.4])), lambda D, Hp, c_, sd: np.array([SIDES[sd], -0.5, -0.2]), curl=0.9)
    an = np.array([0.0, 1.15 * c.S, 0.10])
    return c.stand(c.feet(w=c.hw * 1.25, toe=8), hk=0.985, pel=(3, 0, 0), arms=arms, balance="com",
                   equip=[E("band_anchor", an * np.array([1, 1, 0]) + np.array([0, 0.04, 0]), eid="post", h=0.35), seg("bandL", an, "gripL", 0.008, "band"), seg("bandR", an, "gripR", 0.008, "band")])


@x("jefferson-curl")
def jefferson(c, t, L, row):
    """On a box with a light dumbbell in both hands in front of the thighs: the spine rolls down from the head, one segment at a
    time, the dumbbell close to the shins, and rolls back up."""
    k = L(0.0, 1.0)
    bh = 0.32
    legs = {sd: dict(ball=np.array([SIDES[sd] * c.hw * 0.5, c.ball_y, bh + SOLE]), yaw=5, heel=0, surf=bh) for sd in "LR"}

    def tgt(D, Hp, c_, sd):
        m = fam.sh_mid(D, Hp, c)
        low = np.array([0.0, c.ball_y + 0.02, max(0.10, m[2] - c.Lh * 0.97)])
        hi = m + unit(np.array([0.0, 0.33, -0.945])) * c.Lh * 0.96
        return hi * (1 - k) + low * k + X * SIDES[sd] * 0.035 + Y * 0.05 * math.sin(math.pi * k)
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: -X * SIDES[sd], (1, -0.4, 0.1), curl=0.88)
    return c.stand(legs, pz=c.pz * 0.985 + bh, pel=(62 * _ez(0.45, 1.0, k), 0, 0), spine=(74 * _ez(0.12, 0.85, k), 0, 0), neck=(34 * _ez(0.0, 0.35, k), 0, 0), arms=arms,
                   balance="com", equip=[E("plyo_box", (0, 0.05, 0), eid="box", size=(0.55, 0.5, bh)), H("dumbbell", "C", "db", eid="db")])


@x("windmill", "kettlebell-windmill", "dowel-windmill")
def windmill(c, t, L, row):
    """The right arm straight up (empty, with a kettlebell or with the middle of a stick), feet turned to the left: the hip shifts
    right and the body hinges sideways while the left hand slides down the leg."""
    k = L(0.0, 1.0)
    legs = c.feet(w=c.hw * 1.8, toe=0)
    legs["L"]["yaw"] = 45
    legs["R"]["yaw"] = -12

    def up(D, Hp, c_, sd):
        return fam.shoulder(D, Hp, c, "R") + Z * c.Lh * 0.97

    def down(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, "L")
        hip = Hp[c.r.bi("upperleg01.L")]
        ank = legs["L"]["ball"] + np.array([0.0, -0.06, 0.12])
        q = 0.42 + 0.50 * k                                   # how far down the leg
        p = hip * (1 - q) + ank * q + np.array([-0.03 - 0.115 * (1 - k), 0.115, 0.0]) * c.S
        d = p - sh
        return sh + d * min(1.0, c.Lp * 0.985 / np.linalg.norm(d))
    arms = arm_ik(up, (-0.92, -0.40, 0), (0, 0.2, -1), curl=0.9, sides="R", fing=(0, 0, 1))
    arms.update(arm_ik(down, (0, 0.8, 0.6), (-0.8, -0.6, 0.0), curl=0.25, sides="L", key="palm", fing=lambda D, Hp, c_, sd: unit(np.array([-0.10, 0.12, -1.0]))))
    eq = []
    if "kettlebell" in row["key"]:
        eq = [H("kettlebell", "R", "kb_up")]
    elif "dowel" in row["key"]:
        eq = [lambda D, Hp, c_, ex: None]
    fr = c.stand(legs, hk=0.97, px=0.08 * k, pel=(2 + 28 * k, -25 * k, -40 * k), spine=(20 * k, -25 * k, 0), arms=arms, equip=[e for e in eq if not callable(e)], balance="com")
    if "dowel" in row["key"]:
        def stick(spec, eq_, ex):
            return [seg("stick", ("gripR", (-0.55, 0.0, 0.0)), ("gripR", (0.55, 0.0, 0.0)), 0.013, "pvc")]
        fr = _with_eq(fr, stick)
    return fr


@x("squat-with-rotation")
def squat_rotation(c, t, L, row):
    """Hands in front of the chest: a squat, and on the way up the torso and the arms turn to one side with the back foot
    pivoting (cycle of one side)."""
    q = float(_cyc(t, (0.0, 0.0), (0.30, 1.0), (0.62, 0.0), (1.0, 0.0)))
    w = float(_cyc(t, (0.0, 0.0), (0.42, 0.0), (0.72, 1.0), (0.80, 1.0), (1.0, 0.0)))
    legs = c.feet(w=c.hw * 1.35 + 0.06, toe=16)
    legs["R"]["heel"] = 34 * w               # turning to the left the right foot is the back one
    legs["R"]["yaw"] = 16 - 62 * w

    def tgt(D, Hp, c_, sd):
        Rt = D[c.r.bi("spine01")]
        return fam.sh_mid(D, Hp, c) + Rt @ (np.array([SIDES[sd] * 0.035, 0.40 + 0.10 * w, -0.13]) * c.S)
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ Z, lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.8, -0.2, -1]), key="palm", curl=0.3, fing=lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ Y)
    return c.stand(legs, pz=c.pz * (0.985 - 0.40 * q - 0.02 * w), pel=(3 + 27 * q, 0, -34 * w), spine=(0, 0, -38 * w), neck=(-14 * q, 0, -8 * w), arms=arms, balance="com")


@x("mini-band-overhead-fly")
def mb_overhead_fly(c, t, L, row):
    """A mini band round the wrists and straight arms overhead: the hands pull apart into a Y and come back slowly."""
    k = L(0.0, 1.0)
    arms = arm_fk((0.10 + 0.52 * k, 0.05, 1.0), elbow=5, thumb="back", curl=0.4)
    return c.stand(c.feet(w=c.hw * 1.2, toe=8), hk=0.99, pel=(2, 0, 0), arms=arms, balance="com")


@x("banded-leg-drive")
def banded_drive(c, t, L, row):
    """A band from a low anchor behind loops round the ankle: the knee drives forward and up to hip height and returns."""
    fr = REG["standing_knee_raise"].fn(c, t, L, _bare(row, "Knee Drive"))
    an = np.array([-c.hw * 0.4, -1.05 * c.S, 0.12])

    def ank(p, D, Hp, cx):
        return Hp[c.r.bi("foot.L")] + D[c.r.bi("foot.L")] @ np.array([0, -0.03, 0.05])
    return _with_eq(fr, [E("band_anchor", an * np.array([1, 1, 0]) - np.array([0, 0.04, 0]), eid="post", h=0.35), seg("bandA", an, ank, 0.009, "band")])


@x("reverse-lunge-with-half-kneeling-pallof-press")
def lunge_pallof(c, t, L, row):
    """Side-on to a cable at chest height, the handle at the chest: the near leg steps back into a lunge, at the bottom the handle
    presses straight out, comes back, and the front leg stands up (cycle)."""
    k = float(_cyc(t, (0.0, 0.0), (0.28, 1.0), (0.72, 1.0), (1.0, 0.0)))
    m = float(_cyc(t, (0.0, 0.0), (0.30, 0.0), (0.44, 1.0), (0.56, 1.0), (0.70, 0.0), (1.0, 0.0)))
    w = c.hw * 0.55
    back = 0.80 * c.S * k
    legs = {"R": c.foot(w, 0.22 * c.S, 6), "L": c.foot(-w, 0.22 * c.S - back, 6, 58 * k)}
    if 0.02 < k < 0.98:
        legs["L"]["ball"] = legs["L"]["ball"] + np.array([0, 0, 0.06 * math.sin(math.pi * k)])

    def tgt(D, Hp, c_, sd):
        Rt = D[c.r.bi("spine01")]
        near = c.lmk(D, Hp, "chest") + Rt @ (np.array([SIDES[sd] * 0.028, 0.10, -0.04]) * c.S)
        far = fam.sh_mid(D, Hp, c) + Rt @ np.array([SIDES[sd] * 0.028, c.Lh * 0.93, -0.05])
        return near * (1 - m) + far * m
    arms = arm_ik(tgt, (0, 0, 1), lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.9, -0.3, -0.7]), curl=0.88)
    pul = np.array([-1.25 * c.S, 0.12, 1.02 * c.S])
    return c.stand(legs, pz=c.pz * (0.985 - 0.40 * k), py=0.22 * c.S - 0.40 * c.S * k * 0.72, pel=(3 + 3 * k, 0, 0), arms=arms, balance=None, reach=False, planted=("R", "L") if k < 0.02 or k > 0.98 else ("R",),
                   equip=[E("cable_tower", pul * np.array([1, 1, 0]) - np.array([0.12, 0, 0]), R=fam.rz(-90), eid="tower", pulley_h=float(pul[2])), seg("cable", pul, "gripC", 0.006, "darksteel")])


# ================================================================== on the floor
@x("side-plank-clam-lift")
def side_plank_clam(c, t, L, row):
    """On the forearm and the knees (bent 90 degrees and stacked): the hips lift until the body is straight from the knees to the head,
    then the top knee opens while the feet stay together."""
    u = L(0.0, 1.0)
    up, op = _ez(0.0, 0.55, u), _ez(0.55, 1.0, u)

    def leg(sd, D, lift):
        R0 = D[c.r.bi("root")]
        if sd == "R":
            return None
        a = 0.75 * op
        return dict(thigh=unit(R0 @ np.array([-lift - a * 0.55, 0.62 * a, -1.0])), knee=90, kbend=unit(R0 @ np.array([0.55 * a, -1.0, 0.0])), fdir=R0 @ (Y * 0.6 - Z * 0.8))
    return side_plank_x(c, t, L, drop=20.0 * (1 - up), elev=0.05 * up, knees=True, leg_fn=leg)


@x("seated-toe-tap")
def seated_toe_tap(c, t, L, row):
    """Sitting and leaning back on the hands, knees bent and feet lifted: one foot taps the floor and lifts again (sides alternate)."""
    k = L(0.0, 1.0)
    hi, lo = unit(np.array([0.05, 0.55, 0.84])), unit(np.array([0.05, 0.80, 0.52]))
    legs = {}
    for sd in "LR":
        q = k if sd == "R" else 0.0
        d = unit(hi * (1 - q) + lo * q)
        legs[sd] = dict(thigh=np.array([SIDES[sd] * d[0], d[1], d[2]]), knee=86 + 14 * q, kbend=np.array([0, 0.3, -1]), fdir=np.array([0, 1.0, -0.1]))

    def palm(D, Hp, c_, sd):
        return np.array([SIDES[sd] * 0.23 * c.S, Hp[c.r.bi("root")][1] - 0.30 * c.S, 0.004])
    arms = arm_ik(palm, (1, 0, 0), (0.2, -1, 0.3), key="palm", curl=0.05, fing=(0.35, -1, 0))
    return c.stand(legs, pz=0.13, py=0.0, pel=(-36, 0, 0), spine=(14, 0, 0), neck=(8, 0, 0), arms=arms, balance=None, reach=False, planted=(), equip=[MAT(0.1)],
                   settle=[("floor_part", c._region("hips"), SKIN_FLOOR)])


@x("worlds-greatest-stretch")
def greatest(c, t, L, row):
    """A long lunge with both hands on the floor inside the front foot, the back leg straight; then the chest turns to the front leg
    and that arm opens to the ceiling."""
    u = L(0.0, 1.0)
    k = _ez(0.12, 1.0, u)
    legs = {"R": c.foot(0.21 * c.S, 0.42 * c.S, 10), "L": c.foot(-0.10 * c.S, -0.92 * c.S, 4, 66)}
    legs["R"]["pole"] = np.array([0.30, 1.0, 0.35])

    def left(D, Hp, c_, sd):
        return fam.floor_palm(c, D, Hp, "L", -0.13 * c.S, 0.46 * c.S)

    def right(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, "R")
        base = fam.floor_palm(c, D, Hp, "R", 0.055 * c.S, 0.46 * c.S)
        d0, l0 = unit(base - sh), float(np.linalg.norm(base - sh))
        d1 = unit(np.array([0.28, -0.05, 1.0]))
        a = math.pi * k
        d = unit(d0 * (0.5 + 0.5 * math.cos(a)) + d1 * (0.5 - 0.5 * math.cos(a)) + np.array([0.75, 0.55, 0.0]) * math.sin(a))
        return sh + d * (l0 * (1 - k) + c.Lpf * 0.93 * k)
    arms = arm_ik(left, (1, 0.2, 0), (0.3, -1, 0.3), key="palm", curl=0.05, fing=(0, 1, 0), sides="L")
    fg, th = unit(np.array([0.0, 1.0, 0.0]) * (1 - k) + np.array([0.25, 0.0, 1.0]) * k), unit(np.array([-1.0, 0.2, 0.0]) * (1 - k) + np.array([0.0, 1.0, 0.0]) * k)
    arms.update(arm_ik(right, tuple(th), (0.6, -1, 0.1), key="palm", curl=0.05 + 0.1 * k, fing=tuple(fg), sides="R"))
    return c.stand(legs, pz=0.50 * c.S, py=-0.05 * c.S, px=-0.03 * c.S, pel=(64, 0, 14 * k), spine=(6, 0, 50 * k), neck=(-14, 0, 30 * k), arms=arms, balance=None, reach=False)


@x("plate-front-raise")
def plate_raise(c, t, L, row):
    """A plate held at its sides in front of the thighs: straight arms raise it to shoulder height and lower it slowly."""
    k = L(0.0, 1.0)
    a = math.radians(24 + 68 * k)
    rad = 0.165

    def mid(D, Hp):
        return fam.sh_mid(D, Hp, c) + np.array([0, math.sin(a), -math.cos(a)]) * c.Lp * 0.955

    def palm(D, Hp, c_, sd):
        return mid(D, Hp) + X * SIDES[sd] * (rad + 0.004)
    along = np.array([0, math.sin(a), -math.cos(a)])
    arms = arm_ik(palm, lambda D, Hp, c_, sd: np.array([0, math.cos(a), math.sin(a)]), (1, -0.5, -0.2), key="palm", curl=0.4, fing=lambda D, Hp, c_, sd: along)

    def plate(D, Hp, c_, ex):
        n = np.array([0, math.cos(a), math.sin(a)])
        M = np.stack([X, along, np.cross(X, along)], axis=1)
        return E("plate_held", mid(D, Hp) + n * 0.0, frame3(X, n), eid="pl", dyn=True)
    return c.stand(c.feet(w=c.hw * 1.2, toe=8), hk=0.99, pel=(2, 0, 0), arms=arms, equip=[plate], balance="com", load=0.1)


@x("incline-svend-press")
def incline_svend(c, t, L, row):
    """Sitting back on a 40 degree bench, two light plates squeezed between the palms at the chest: the arms press up and slightly
    forward while the hands keep squeezing."""
    k = L(0.0, 1.0)

    def tgt(D, Hp, c_, sd):
        Rt = D[c.r.bi("spine01")]
        near = c.lmk(D, Hp, "chest") + Rt @ (np.array([0.0, 0.13, 0.02]) * c.S)
        far = fam.sh_mid(D, Hp, c) + Rt @ unit(np.array([0.0, 1.0, 0.10])) * c.Lp * 0.95
        return near * (1 - k) + far * k + X * SIDES[sd] * 0.030
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ Z, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([SIDES[sd] * 1.0, -0.2, -0.7]), key="palm", curl=0.06,
                  fing=lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ unit(np.array([0.0, 1.0, 0.35])))

    def plates(spec, eq, ex):
        def at(sd):
            return None
        return []

    def plate(D, Hp, c_, ex):
        m = 0.5 * (tgt(D, Hp, c_, "L") + tgt(D, Hp, c_, "R"))
        Rt = D[c.r.bi("spine01")]
        return E("plate_held", m + Rt @ np.array([0, 0.02, 0.03]), frame3(Rt @ Y, X), eid="pl", dyn=True)
    return fam.supine_on_bench(c, kind="incline", angle=40.0, arms=arms, hold_eq=[plate])


@x("dumbbell-larson-press")
def larson_press(c, t, L, row):
    """On a flat bench with the legs held straight out off the floor: the dumbbells lower to the sides of the chest and press up."""
    arms, eq = fam.press_db(c, L(0, 1), "bench")
    fr = fam.supine_on_bench(c, kind="flat", arms=arms, hold_eq=eq, legs="tucked")
    b0 = fr.build

    def build():
        spec, eq_, ex = b0()
        spec["leg"] = {sd: dict(thigh=np.array([SIDES[sd] * 0.08, 1.0, 0.10]), knee=6, kbend=np.array([0, 0, -1]), fdir=np.array([0, 0.45, 1.0])) for sd in "LR"}
        return spec, eq_, ex
    fr.build = build
    return fr


@x("stability-ball-hip-thrust", "single-leg-stability-ball-hip-thrust")
def ball_thrust(c, t, L, row):
    """Head and shoulders on the ball, arms crossed on the chest, knees at 90 degrees: the hips lower toward the floor and drive up
    until the body is level from the knees to the shoulders."""
    fr = REG["hip_thrust"].fn(c, t, L, row)
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        spec["arm"], _, _ = c.hold("cross", D, Hp)
        return spec, eq, ex
    fr.build = build
    return fr


@x("knee-across-the-body-stretch")
def knee_across(c, t, L, row):
    """On the back, one leg straight; the opposite hand draws the bent knee across the body while both shoulders and the other arm stay
    on the floor."""
    k = L(0.0, 1.0)
    a = math.radians(74 + 8 * k)
    side = 0.12 - 0.95 * k                                      # the right knee goes over to the left
    legs = {"L": legs_fk((0.04, 1.0, 0.02), knee=4, kbend=(0, 0, -1), fdir=(0, -0.05, 1), sides="L")["L"],
            "R": dict(thigh=unit(np.array([side, math.cos(a), math.sin(a) * (1 - 0.25 * k)])), knee=96, kbend=np.array([-0.25 * k, 1.0, -0.35]), fdir=np.array([0, 0.9, 0.3]))}
    fr = fam.floor_body(c, pitch=-90, legs=legs, neck=(4, 0, 18 * k), equip=[dict(MAT(0.0), fixed=True)])
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        spec["pel"] = (-90, 0, 0)
        spec["spine"] = (0, 0, 26 * k)
        R = c.r
        spec["twist"] = 26 * k
        D, Hp = c.torso(spec)
        hip = Hp[R.bi("upperleg01.R")]
        th = unit(np.asarray(legs["R"]["thigh"], float))
        kn = hip + th * R.dims["R"]["T1"]
        spec["arm"] = {"L": dict(palm=kn + np.array([0.02, -0.015, 0.075]) * c.S - X * 0.02, thumb=np.array([0, -1.0, 0.1]), fing=np.array([0.9, 0.25, -0.2]), pole=np.array([-1.0, 0.0, 0.2]), curl=0.35),
                       "R": arm_fk((1.0, 0.0, 0.0), elbow=6, thumb="up", bend=(0, 1, 0), sides="R")["R"](D, Hp, c)}
        return spec, eq, ex
    fr.build = build
    return fr
