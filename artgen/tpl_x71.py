"""6.0, what stands on the floor stays where it stands: rollers that roll half as far as the body moves over them, elbows, hands, knees and
feet that keep their places while the body moves over them.  Same register as tpl_x54."""
from .templates import E, H, seg, X, Y, Z, np, math, SIDES
from .rig import unit, rot, body_rot
from .poses import SOLE, SKIN_FLOOR
from . import fam
from .fam import arm_ik, arm_fk, legs_fk
from .tpl_floor import MAT, palms_floor, supine_legs
from .tpl_x61 import _ez, _cyc
from .tpl_x63 import x
from .tpl_x69 import _toes_up
from .tpl_x70 import SAW_ELBOW
from .tpl_x54 import _with_eq, side_plank_x

RR = 0.075                                                               # the roller lies on the floor: its radius is the height of its axis
ROLL_SINK = -0.006                                                       # the flesh gives a little


def roller(y=0.0, x_=0.0, turn=0.0, **k):
    return E("foam_roller", (x_, y, 0), R=fam.rz(turn) if turn else None, eid="fr", dyn=True, **k)


def roll_gap(c, D, Hp, at, axis=X, region="noarms", half=0.45):
    """How far the body is from a roller whose middle is at `at` (x, y); negative: in it."""
    V = c.r.skin(D, Hp)[c._region(region)] - np.array([at[0], at[1], RR])
    u = V @ axis
    k = np.abs(u) < half
    if not k.any():
        return 1.0
    return float(np.linalg.norm(V[k] - np.outer(u[k], axis), axis=1).min()) - RR


def _memo(c, key, f):
    """The search for one picture is done once (a frame is built many times)."""
    m = c.__dict__.setdefault("_x71", {})
    if key not in m:
        m[key] = f()
    return m[key]


def _rest_on(c, spec, at, axis=X, half=0.45, name=""):
    """The whole body goes up or down until it lies on the roller."""
    P = np.asarray(spec["pelvis"], float)

    def g(z):
        spec["pelvis"] = P + Z * z
        D, Hp, _ = c.r.solve(spec)
        return roll_gap(c, D, Hp, at, axis, half=half) - ROLL_SINK
    dz = _memo(c, ("rest", name) + tuple(np.round(P, 5)) + tuple(np.round(at, 5)), lambda: _find(g, -0.08, 0.10, 9))
    spec["pelvis"] = P + Z * dz


def _find(f, lo, hi, n=9):
    """The place between lo and hi where f, which grows, is 0."""
    if f(lo) > 0:
        return lo
    if f(hi) < 0:
        return hi
    for _ in range(n):
        m = 0.5 * (lo + hi)
        lo, hi = (lo, m) if f(m) > 0 else (m, hi)
    return 0.5 * (lo + hi)


# ================================================================== face down on the forearms, the legs over the roller
def prone_roll(c, s, legs, at, axis=X, sx=0.0, neck=-14.0, equip=(), lo=70.0, hi=104.0, half=0.45):
    """The elbows stay on the floor (y = 0) and the shoulders swing round them, s forward and sx to the side; the body lies on the roller at
    `at`.  legs: a function of (hips of both sides, turn of the pelvis) -> leg specs."""
    r = c.r
    L1, ze, pc = r.dims["R"]["L1"], SAW_ELBOW[c.g], r.pc_rest
    shv = np.asarray(r.joint("upperarm01.R"), float)
    S = np.array([sx, s, ze + math.sqrt(L1 * L1 - s * s - sx * sx)])
    w = float(shv[0]) * 0.95

    def arm(sd, sh):
        k = SIDES[sd]
        ua = unit(np.array([k * w, 0.0, ze]) - sh)
        fa = unit(np.array([-k * 0.15, 1.0, 0.045]))
        return dict(ua=ua, elbow=math.degrees(math.acos(max(-1.0, min(1.0, float(ua @ fa))))), bend=fa, thumb=Z, curl=0.55, fing=np.array([-k * 0.25, 1, 0.12]), thumb_curl=0.2)
    fr = c.stand({}, pz=0.25, py=s, pel=(84.0, 0, 0), neck=(neck, 0, 0), arms={sd: arm(sd, S + X * SIDES[sd] * shv[0]) for sd in "LR"}, balance=None, reach=False,
                 equip=[MAT(-0.1)] + list(equip), planted=())
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        a = shv.copy()

        def put(p):
            R = body_rot(p, 0, 0)
            spec["pel"], spec["pelvis"] = (p, 0, 0), S - R @ ((a - pc) * np.array([0.0, 1.0, 1.0]))
            D, Hp = c.torso(spec)
            spec["leg"] = legs({sd: c.J(D, Hp, f"upperleg01.{sd}") for sd in "LR"}, D[c.r.bi("root")])
            return R

        def g(p):
            put(p)
            D, Hp, _ = r.solve(spec)
            return roll_gap(c, D, Hp, at, axis, half=half) - ROLL_SINK

        def search():
            nonlocal a
            shs, w_ = None, (lo, hi)
            for _ in range(3):
                p = _find(g, *w_)
                w_ = (p - 2.5, p + 2.5)
                R = put(p)
                shs = shs or {sd: S + R @ X * SIDES[sd] * shv[0] for sd in "LR"}
                for _ in range(2):
                    spec["arm"] = {sd: arm(sd, shs[sd]) for sd in "LR"}
                    _, Hp, _ = r.solve(spec)
                    shs = {sd: np.asarray(Hp[r.bi(f"upperarm01.{sd}")], float) for sd in "LR"}
                a = pc + R.T @ (0.5 * (shs["L"] + shs["R"]) - spec["pelvis"])     # where the shoulders are in the body with these arms
            return _find(g, *w_), a, spec["arm"]
        p, a, spec["arm"] = _memo(c, ("prone", tuple(np.round(at, 5)), round(s, 5), round(sx, 5)), search)
        put(p)
        return spec, eq, ex
    fr.build = build
    return fr


def _trunk(c):
    """From the shoulders to the hips along the body."""
    r = c.r
    return float(np.linalg.norm((r.joint("upperarm01.R") - r.joint("upperleg01.R"))[[1, 2]]))


@x("foam-roll-quads")
def roll_quads(c, t, L, row):
    """Face down on the forearms with the roller under both thighs: the forearms pull the body forward and push it back, and the roller goes
    from just above the knees up towards the hips."""
    s = L(0.12, -0.15) * c.S
    y = -_trunk(c) - 0.215 * c.S + 0.5 * s

    def legs(hip, R0):
        d = R0 @ unit(np.array([0.0, 0.0, -1.0]))
        return {sd: dict(thigh=unit(d + X * SIDES[sd] * 0.05), knee=8, kbend=R0 @ -Y, fdir=unit(R0 @ np.array([0.0, 0.25, -1.0]))) for sd in "LR"}
    return prone_roll(c, s, legs, (0.0, y), equip=[roller(y)])


@x("foam-roll-hip-flexors")
def roll_flexor(c, t, L, row):
    """Face down on the forearms with the roller under the front of the right hip, the left leg out to the side with its knee on the floor to
    carry some weight: small rolls up and down."""
    s = L(-0.07, 0.07) * c.S
    y = -_trunk(c) - 0.045 * c.S + 0.5 * s
    T1 = c.r.dims["L"]["T1"]
    k0 = np.array([-c.r.dims["L"]["T1"] * 0.86 - 0.08, -_trunk(c) - 0.40 * T1, 0.062])

    def legs(hip, R0):
        th = unit(k0 - hip["L"])
        fall = -(float(hip["R"][2]) - (0.118 if c.g == "m" else 0.108)) / (c.r.dims["R"]["T1"] + c.r.dims["R"]["T2"])          # the toes of the straight leg rest on the floor
        return {"R": dict(thigh=unit(np.array([0.05, -1.0, fall])), knee=5, kbend=Z, fdir=np.array([0, -0.62, -0.78])),
                "L": dict(thigh=th, knee=80, kbend=np.array([0.2, -1.0, 0.0]), fdir=unit(np.array([-0.3, -0.6, -0.5])))}
    return prone_roll(c, s, legs, (0.15, y), equip=[roller(y, 0.15, length=0.36)], half=0.18)          # (a short roller: the other thigh goes past it)


@x("foam-roll-hip-adductors")
def roll_adductor(c, t, L, row):
    """Face down on the forearms, the right leg bent out to the side with the roller under its inner thigh: the body shifts from side to side
    and the roller goes from near the knee to near the groin."""
    s = L(-0.09, 0.09) * c.S
    hy = -_trunk(c)
    rx_ = 0.335 * c.S + 0.5 * s
    foot = np.array([-0.13 * c.S, hy - 0.88 * c.S, 0.075])

    def legs(hip, R0):
        return {"L": dict(thigh=unit(foot - hip["L"]), knee=3, kbend=Z, fdir=np.array([0, -0.35, -1])),
                "R": dict(thigh=unit(np.array([1.0, 0.16, -0.05])), knee=88, kbend=np.array([0.0, -1.0, 0.0]), fdir=unit(np.array([0.5, -0.5, -0.25])))}
    return prone_roll(c, 0.02 * c.S, legs, (rx_, hy - 0.07), axis=Y, sx=s, equip=[roller(hy - 0.07, rx_, 90)], half=0.42)


@x("foam-roll-hip-abductors")
def roll_abductor(c, t, L, row):
    """On the side on the forearm with the roller under the outer hip; the top foot stands in front and carries some weight: short rolls
    along the outside of the hip over an elbow that stays."""
    r = L(-0.06, 0.06)
    fr = side_plank_x(c, t, L, drop=0.0, elev=0.0, top_arm="hip")
    b0 = fr.build
    memo = c.__dict__.setdefault("_cache", {})
    ze, L1 = SAW_ELBOW[c.g], c.r.dims["R"]["L1"]

    def at(dx, spec):
        spec["pelvis"] = np.asarray(spec["pelvis"], float) + np.array([dx, 0.0, 0.0])
        return c.torso(spec)

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        R0 = D[c.r.bi("root")]
        out, down = R0 @ X, R0 @ -Z
        if "roll_abd" not in memo:                                        # where things lie when the body is in the middle
            q = c.J(D, Hp, "upperleg01.R") + out * 0.12 * c.S + down * 0.05 * c.S
            sh = c.J(D, Hp, "upperarm01.R")
            memo["roll_abd"] = (float(q[0]), np.array([sh[0], sh[1], ze]), np.array([c.J(D, Hp, "upperleg01.R")[0] + down[0] * 0.44 * c.S, 0.34 * c.S, SOLE]))
        rx0, elbow, ball = memo["roll_abd"]
        D, Hp = at(r, spec)
        sh = c.J(D, Hp, "upperarm01.R")
        ua = unit(elbow - sh)
        fa = unit(np.array([0.12, 1.0, 0.075]))
        spec["arm"] = dict(spec["arm"], R=dict(ua=ua, elbow=math.degrees(math.acos(max(-1.0, min(1.0, float(ua @ fa))))), bend=fa, thumb=Z, curl=0.3, fing=Y + X * 0.3))
        spec["leg"] = dict(spec["leg"])
        spec["leg"]["L"] = dict(ball=ball, yaw=8, heel=0, pole=unit(np.array([down[0] * 0.4, 0.6, 1.0])))
        eq = [e for e in eq if e.get("kind") != "foam_roller"] + [roller(0.0, rx0 + 0.5 * r, 90)]
        return spec, eq, ex
    fr.build = build
    return fr


@x("foam-roll-lats")
def roll_lats(c, t, L, row):
    """Lying on the right side with the roller under the armpit and the bottom arm straight overhead, the feet on the floor: the legs push the
    body along its own length and the roller goes from the armpit down the side and back."""
    s = L(0.0, 0.18) * c.S
    arm_up = dict(arm_fk((0.0, 0.05, 1.0), elbow=8, thumb="fwd", world=False, sides="R"), **arm_fk((0.27, -0.10, -1.0), elbow=12, thumb="fwd", world=False, sides="L"))      # (the top arm lies along the side)
    fr = side_plank_x(c, t, L, hand_h=-0.13, drop=18.0 if c.g == "m" else 12.0, elev=0.0, top_arm="hip", arms_extra=arm_up)
    S_ = fr.sp_S
    b0 = fr.build
    memo = c.__dict__.setdefault("_cache", {})
    up = float(np.sign((fr.sp_R @ Z)[0]))                                 # which way the head lies

    def build():
        spec, eq, ex = b0()
        if "roll_lat" not in memo:                                        # the feet: on the floor where the straight legs reach when the body is far up
            D, Hp = c.torso(spec)
            hp = {sd: c.J(D, Hp, f"upperleg01.{sd}") for sd in "LR"}
            leg = c.r.dims["R"]["T1"] + c.r.dims["R"]["T2"]
            memo["roll_lat"] = {"R": np.array([hp["R"][0] - up * (leg * 0.93 - 0.18 * c.S), -0.06 * c.S, 0.060]), "L": np.array([hp["L"][0] - up * (leg * 0.78 - 0.18 * c.S), 0.26 * c.S, 0.075])}
        an = memo["roll_lat"]
        spec["pelvis"] = np.asarray(spec["pelvis"], float) + np.array([up * s, 0.0, 0.0])
        spec["leg"] = {"R": dict(ankle=an["R"], fdir=unit(np.array([-up * 0.55, 0.85, -0.05])), fup=np.array([0.0, 0.1, 1.0]) * 0 + unit(np.array([0.1 * up, 0.2, 1.0])), pole=np.array([0.0, 1.0, 0.12])),
                       "L": dict(ball=np.array([an["L"][0], an["L"][1] + 0.10 * c.S, SOLE]), yaw=0, heel=0, pole=np.array([0.0, 0.8, 1.0]))}
        rx_ = S_[0] - 0.05 + 0.5 * up * s
        _rest_on(c, spec, (rx_, 0.0), Y, name="lat")
        return spec, list(eq) + [roller(0.0, rx_, 90)], ex
    fr.build = build
    return fr


# ================================================================== sitting with the legs over the roller, the hands on the floor behind
def seated_roll(c, s, y0, equip=(), hand_x=0.24, hand_y=-0.63, z_lo=0.12, z_hi=0.40, legs=None, roll=0.0, neck=32.0, region="noarms", reach=0.965):
    """The hips lifted, the hands on the floor where they stay; the body goes s forward and the roller (at y0 when s = 0) half as far."""
    r = c.r
    at = (0.0, y0 + 0.5 * s)
    legs = legs or (lambda hip, R0: legs_fk((0.06, 1.0, 0.0), knee=4, kbend=(0, 0, -1), fdir=(0, 0.2, 1)))
    hands = {sd: np.array([SIDES[sd] * hand_x * c.S, hand_y * c.S, 0.004]) for sd in "LR"}
    arms = fam.palm_stays(arm_ik(lambda D, Hp, c_, sd: hands[sd], (1, 0.2, 0), (0.25, -1, 0.3), key="palm", curl=0.05, fing=(0.35, -1, 0)), 108.0)
    fr = c.stand({}, pz=0.24, py=s, pel=(-52.0, roll, 0), spine=(6, 0, 0), neck=(neck, 0, 0), arms=arms, balance=None, reach=False, equip=[roller(at[1])] + list(equip), planted=())
    b0 = fr.build

    def build():
        spec, eq, ex = b0()

        def put(a, z):
            spec["pel"], spec["pelvis"] = (-a, roll, 0), np.array([0.0, s, z])
            D, Hp = c.torso(spec)
            spec["leg"] = legs({sd: c.J(D, Hp, f"upperleg01.{sd}") for sd in "LR"}, D[r.bi("root")])
            return D, Hp

        def g(z):                                                         # the legs (or the seat) lie on the roller
            put(a, z)
            D, Hp, _ = r.solve(spec)
            return roll_gap(c, D, Hp, at, region=region) - ROLL_SINK

        def far(q):                                                       # how much too far the hands are with this lean (less lean: further)
            D, Hp = put(q, z)
            return max(float(np.linalg.norm(hands[sd] - fam.shoulder(D, Hp, c, sd))) for sd in "LR") - c.Lpf * reach
        a, z = 52.0, 0.24

        def search():
            nonlocal a, z
            w_ = (z_lo, z_hi)
            for _ in range(3):
                z = _find(g, *w_)
                w_ = (z - 0.02, z + 0.02)
                a = -_find(lambda q: far(-q), -74.0, -30.0)
            return a, z
        a, z = _memo(c, ("seated", round(y0, 5), round(s, 5), roll), search)
        put(a, z)
        return spec, eq, ex
    fr.build = build
    return fr


@x("foam-roll-calves")
def roll_calves(c, t, L, row):
    """The calves on the roller, the hips off the floor on straight arms: the body goes back and forth and the roller travels from the ankles
    to just below the knees."""
    s = L(-0.13, 0.15) * c.S
    T1, T2 = c.r.dims["R"]["T1"], c.r.dims["R"]["T2"]
    return seated_roll(c, s, T1 + 0.47 * T2)


@x("foam-roll-hamstrings")
def roll_hams(c, t, L, row):
    """The backs of the thighs on the roller, the hips off the floor on straight arms: the roller travels from above the knees to below the
    seat."""
    s = L(-0.13, 0.13) * c.S
    return seated_roll(c, s, 0.58 * c.r.dims["R"]["T1"])


@x("foam-roll-glutes")
def roll_glutes(c, t, L, row):
    """Sitting on the roller with the right ankle across the left knee, leaning on the right side of the seat, the hands on the floor behind:
    short rolls back and forth; hands and the left foot stay."""
    from .tpl_misc import _knee_of
    s = L(-0.055, 0.055) * c.S
    ballL, poleL = np.array([-0.13 * c.S, 0.47 * c.S, SOLE]), np.array([-0.15, 0.4, 1.0])
    dm = c.r.dims["L"]

    def legs(hip, R0):
        kL = _knee_of(hip["L"], ballL + np.array([0.0, -0.12 * c.S, 0.09]), poleL, dm["T1"], dm["T2"])
        return {"L": dict(ball=ballL, yaw=8, heel=0, pole=poleL),
                "R": dict(ankle=kL + np.array([0.02, 0.0, 0.085]), fdir=np.array([-0.5, 0.6, 0.6]), fup=np.array([0.3, -0.3, 1.0]), pole=np.array([1.0, 0.3, 0.5]))}
    return seated_roll(c, s, 0.02 * c.S, hand_x=0.25, hand_y=-0.56, legs=legs, roll=12.0, z_lo=0.16, z_hi=0.42, region="noarms")


@x("foam-roll-thoracic-spine")
def roll_thoracic(c, t, L, row):
    """The roller across the shoulder blades, hands behind the head, the hips a little off the floor, the feet planted: the legs push the body
    over the roller, which travels between the shoulders and the middle of the back."""
    s = L(-0.10, 0.10) * c.S
    y = -0.10 + 0.5 * s
    legs = {sd: dict(ball=np.array([SIDES[sd] * 0.15 * c.S, 0.68 * c.S, SOLE]), yaw=8, heel=0, pole=np.array([0, 0.3, 1])) for sd in "LR"}
    fr = c.stand(legs, pz=0.4, py=0.25 + s, pel=(-80, 0, 0), hold="head", balance=None, reach=False, equip=[roller(y)], planted=("L", "R"),
                 settle=[("plane", np.array([0, y, 2 * RR]), Z, X, 0.3, Y, 0.05, ROLL_SINK)])
    return fr


# ================================================================== planks: elbows, hands and feet keep their places
def _rolled(pitch, a):
    """The (pitch, roll, yaw) of a body that leans by pitch and is then turned by a about the direction it faces along the floor (the length
    of a body that lies): its right side goes down."""
    R = rot(Y, a) @ body_rot(pitch, 0, 0)
    p = math.asin(max(-1.0, min(1.0, -float(R[2, 1]))))
    return (math.degrees(p), math.degrees(math.atan2(-float(R[2, 0]), float(R[2, 2]))), math.degrees(math.atan2(float(R[0, 1]), float(R[1, 1]))))


def _shoulders(c, Hp):
    b = c.r.bi
    return np.asarray(Hp[b("upperarm01.L")], float), np.asarray(Hp[b("upperarm01.R")], float)


def _forearm(c, sd, sh, E, turn=0.15):
    """An arm whose elbow is at E on the floor (or a ball), the forearm lying forward: the FK spec for a shoulder at sh."""
    s = SIDES[sd]
    ua = unit(np.asarray(E, float) - sh)
    fa = unit(np.array([-s * turn, 1.0, 0.045]))
    return dict(ua=ua, elbow=math.degrees(math.acos(max(-1.0, min(1.0, float(ua @ fa))))), bend=fa, thumb=Z, curl=0.55, fing=np.array([-s * 0.25, 1, 0.12]), thumb_curl=0.2)


def _over_elbows(c, spec, E, want=None, n=4):
    """The arms of a body propped on elbows that stay at E: the shoulders come to rest an upper arm's length from them.  want: where the
    middle of the shoulders has to be (x, y; the height follows)."""
    L1 = c.r.dims["R"]["L1"]
    D, Hp = c.torso(spec)
    shs = dict(zip("LR", _shoulders(c, Hp)))
    for _ in range(n):
        spec["arm"] = {sd: _forearm(c, sd, shs[sd], E[sd]) for sd in "LR"}
        _, Hp, _ = c.r.solve(spec)
        shs = dict(zip("LR", _shoulders(c, Hp)))
        d = np.zeros(3)
        if want is not None:
            m = 0.5 * (shs["L"] + shs["R"])
            d[:2] = np.asarray(want, float) - m[:2]
        h = [math.sqrt(max(L1 * L1 - float(((shs[sd] + d - E[sd])[:2] ** 2).sum()), 0.01)) + E[sd][2] - shs[sd][2] for sd in "LR"]
        d[2] = 0.5 * (h[0] + h[1])
        spec["pelvis"] = np.asarray(spec["pelvis"], float) + d
        shs = {sd: v + d for sd, v in shs.items()}
    spec["arm"] = {sd: _forearm(c, sd, shs[sd], E[sd]) for sd in "LR"}
    return spec


@x("plank-hip-dip")
def plank_hip_dip(c, t, L, row):
    """Forearm plank: the hips turn and dip until one of them is just off the floor, while the elbows stay and the shoulders hardly move
    (alternating sides)."""
    k = L(0.0, 1.0)
    fr = fam.plank(c, elbows=True, feet_w=0.12 * c.S, equip=[MAT(-0.4)], hands_on=True)
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        a, b = _shoulders(c, Hp)
        m = 0.5 * (a + b)
        E = {sd: np.array([v[0] * 0.95, m[1], SAW_ELBOW[c.g]]) for sd, v in (("L", a), ("R", b))}
        p, q = spec["pel"], 40.0 * k
        spec["pel"], spec["spine"] = _rolled(p[0] - 10.0 * k, q), (0, 0, q)  # the hips turn about the length of the body, the trunk twists: the shoulders stay level
        spec["leg"] = {sd: dict(G, pole=rot(Y, 0.8 * q) @ np.asarray(G["pole"], float)) for sd, G in spec["leg"].items()}
        return _over_elbows(c, spec, E, want=m[:2]), eq, ex
    fr.build = build
    return fr


@x("stir-the-pot")
def stir_pot(c, t, L, row):
    """Forearms on a stability ball, toes on the floor, body straight: the forearms draw circles, the ball rolls under them and the body
    goes a little with them over feet that stay (cycle)."""
    a = 2 * math.pi * t
    amp = 0.075 * c.S
    dx, dy = amp * math.sin(a), amp * math.cos(a)
    bh, fw, share = 0.588 if c.g == "m" else 0.606, 0.32 * c.S, 0.5
    r = c.r
    sh, an = np.asarray(r.joint("upperarm01.R"), float), np.asarray(r.joint("foot.R"), float)
    v0 = (sh - an)[[1, 2]]
    bl, L1 = float(np.linalg.norm(v0)), r.dims["R"]["L1"]
    foot = lambda heel: {sd: dict(ball=np.array([SIDES[sd] * fw / 2, 0.0, SOLE]), surf=0.0, yaw=0, heel=heel, pole=np.array([0, -0.2, -1.0])) for sd in "LR"}
    ze = bh + 0.040
    top = ze + L1 - 0.004

    def place(heel):
        A = fam.planted_ankle(c, foot(heel)["R"], "R")[0]
        return float(A[1]) + math.sqrt(bl * bl - (top - float(A[2])) ** 2), A
    y0 = place(70.0)[0]
    heel = _find(lambda q: -(place(-q)[0] - y0 - share * dy), -95.0, -40.0, 16) * -1.0      # the feet roll over the toes, back and forth
    y1, A = place(heel)
    pitch = math.degrees(math.atan2(v0[1], v0[0]) - math.atan2(top - float(A[2]), y1 - float(A[1])))
    yaw = math.degrees(math.atan2(share * dx, y1))
    P = np.array([share * dx, y1, top])
    pel = P - rot(Z, -yaw) @ body_rot(pitch, 0, 0) @ ((sh - r.pc_rest) * np.array([0.0, 1.0, 1.0]))
    E = {sd: np.array([SIDES[sd] * sh[0] * 0.92 + dx, y0 + dy, ze]) for sd in "LR"}
    fr = c.stand(foot(heel), pz=float(pel[2]), py=float(pel[1]), px=float(pel[0]), pel=(pitch, 0, yaw), balance=None, reach=False, planted=(),
                 equip=[E_("mat", (0, 0.5, 0), "mat"), E_("stability_ball", (0.5 * dx, y0 + 0.5 * dy - 0.01, 0), "ball", dyn=True)])
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        return _over_elbows(c, spec, E, want=P[:2]), eq, ex
    fr.build = build
    return fr


def E_(kind, at, eid, **kw):
    return E(kind, at, eid=eid, **kw)


def _hop(fr, h, sides="LR"):
    """The feet leave the floor by h on their way."""
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        for sd in sides:
            G = spec["leg"][sd]
            if "ball" in G and h > 0:
                spec["leg"][sd] = dict(G, ball=np.asarray(G["ball"], float) + Z * h, surf=float(G.get("surf", 0.0)) + h)
        return spec, eq, ex
    fr.build = build
    return fr


@x("plank-jack", "plank-jack-on-elbows")
def plank_jack(c, t, L, row):
    """A plank on the hands (or the forearms): the feet hop apart and together, a hand's breadth off the floor on the way."""
    k = L(0.0, 1.0)
    fr = fam.plank(c, down=0.0, elbows="elbows" in row["key"], feet_w=(0.12 + 0.83 * k) * c.S, equip=[MAT(-0.4)])
    fr.planted = []
    return _hop(fr, 0.060 * c.S * math.sin(math.pi * k) ** 0.8)


@x("plank-up-down")
def plank_up_down(c, t, L, row):
    """From the forearms to the hands and back, one arm after the other, the right one first: the hand is set down where the elbow was, then
    the arm presses; on the way down the elbow comes back to its place (cycle).  The hips hardly rock."""
    t, r = t % 1.0, c.r
    L1, L2, ze = r.dims["R"]["L1"], r.dims["R"]["L2"], SAW_ELBOW[c.g]
    sh, an = np.asarray(r.joint("upperarm01.R"), float), np.asarray(r.joint("foot.R"), float)
    v0 = (sh - an)[[1, 2]]
    bl = float(np.linalg.norm(v0))
    foot = {sd: dict(ball=np.array([SIDES[sd] * 0.14 * c.S, 0.0, SOLE]), surf=0.0, yaw=0, heel=72.0, pole=np.array([0, -0.2, -1.0])) for sd in "LR"}
    A = fam.planted_ankle(c, foot["R"], "R")[0]
    lo, hi = ze + L1 - 0.002, c.Lpf * 0.985
    up = lambda a, b, d, e: _ez(a, b, t) - _ez(d, e, t)
    u = {"R": up(0.03, 0.15, 0.55, 0.70), "L": up(0.24, 0.36, 0.76, 0.88)}                 # 0: on the forearm, 1: on the hand
    h = {"R": lo + (hi - lo) * up(0.15, 0.34, 0.52, 0.70), "L": lo + (hi - lo) * up(0.18, 0.38, 0.57, 0.76)}
    mz = 0.5 * (h["R"] + h["L"])
    Y_ = lambda z: float(A[1]) + math.sqrt(bl * bl - (z - float(A[2])) ** 2)
    pitch = math.degrees(math.atan2(v0[1], v0[0]) - math.atan2(mz - float(A[2]), Y_(mz) - float(A[1])))
    tilt = math.degrees(math.asin(max(-0.3, min(0.3, (h["L"] - h["R"]) / (2 * sh[0])))))    # the right shoulder lower: +
    P = np.array([0.0, Y_(mz), mz])
    pel = P - body_rot(pitch, 0, 0) @ ((sh - r.pc_rest) * np.array([0.0, 1.0, 1.0]))
    yE, yH = Y_(lo), Y_(hi) + 0.01
    w = float(sh[0])

    def arm(sd):
        s, k = SIDES[sd], u[sd]
        F, Hn = np.array([s * w * 0.90, yE + L2 + 0.070 * c.S, 0.004]), np.array([s * w * 1.05, yH, 0.004])
        q = F * (1 - k) + Hn * k + Z * 0.070 * c.S * math.sin(math.pi * k) ** 0.7 + X * s * 0.03 * math.sin(math.pi * k)
        return dict(palm=q, thumb=unit(np.array([-s, 0.15, 0.0])), fing=Y, pole=unit(np.array([s * 0.05, 0.0, -1.0]) * (1 - k) ** 2 + np.array([s * 0.35, -1.0, 0.20]) * k), curl=0.05, wrist_max=114.0)
    fr = c.stand(foot, pz=float(pel[2]), py=float(pel[1]), pel=(pitch, 0.35 * tilt, 0), spine=(0, 0, -0.65 * tilt), neck=(-10, 0, 0), arms={sd: arm(sd) for sd in "LR"},
                 balance=None, reach=False, planted=(), equip=[MAT(0.80)])
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        for _ in range(3):                                                # until the shoulders are where the arms want them
            _, Hp, _ = r.solve(spec)
            a, b = _shoulders(c, Hp)
            spec["pelvis"] = np.asarray(spec["pelvis"], float) + (P - 0.5 * (a + b))
        return spec, eq, ex
    fr.build = build
    return fr


# ================================================================== kneeling
@x("frog-stretch")
def frog_stretch(c, t, L, row):
    """On the forearms, the knees wide on the mat, the shins parallel behind them and the feet turned out: the hips sink back between the
    knees and come forward again; knees, feet and elbows stay."""
    u, r = L(0.0, 1.0), c.r
    kx, T1, T2, L1, ze = 0.49 * c.S, r.dims["R"]["T1"], r.dims["R"]["T2"], r.dims["R"]["L1"], SAW_ELBOW[c.g]
    kz = 0.050
    hx = 0.5 * r.hip_w if hasattr(r, "hip_w") else 0.09
    hy = (0.045 - 0.170 * u) * c.S
    hz = kz + math.sqrt(max(T1 * T1 - (kx - hx) ** 2 - hy * hy, 0.0025))    # the thighs turn about the knees
    legs = {sd: dict(ankle=np.array([SIDES[sd] * (kx + 0.01), -T2 * 0.998, 0.070]), fdir=np.array([SIDES[sd] * 1.0, -0.15, 0.0]), fup=np.array([0.0, 1.0, 0.3]),
                     pole=np.array([SIDES[sd] * 1.0, 0.9, -0.5])) for sd in "LR"}
    shr, hpr, pc = np.asarray(r.joint("upperarm01.R"), float), np.asarray(r.joint("upperleg01.R"), float), r.pc_rest
    sl = float(np.linalg.norm((shr - hpr)[[1, 2]]))
    ye = (0.045 - 0.085) * c.S + sl * 0.985                               # the elbows: under the shoulders half-way
    fr = c.stand(legs, pz=hz, py=hy, pel=(80.0, 0, 0), spine=(6 * u, 0, 0), neck=(-12, 0, 0), balance=None, reach=False, equip=[MAT(0.0)], planted=())
    b0 = fr.build
    E = {sd: np.array([SIDES[sd] * shr[0] * 0.95, ye, ze]) for sd in "LR"}

    def build():
        spec, eq, ex = b0()

        def put(p):
            spec["pel"] = (p, 0, 0)
            spec["pelvis"] = np.array([0.0, hy, hz]) - body_rot(p, 0, 0) @ ((hpr - pc) * np.array([0.0, 1.0, 1.0]))

        def search():
            put(80.0)
            _, Hp = c.torso(spec)
            shs = dict(zip("LR", _shoulders(c, Hp)))
            for _ in range(3):
                spec["arm"] = {sd: _forearm(c, sd, shs[sd], E[sd]) for sd in "LR"}

                def f(p):                                                 # the shoulders an upper arm away from the elbows
                    put(p)
                    _, Hp, _ = r.solve(spec)
                    q = _shoulders(c, Hp)[1]
                    return -(q[2] - ze - math.sqrt(max(L1 * L1 - (q[1] - ye) ** 2, 0.01)))
                p = _find(f, 60.0, 100.0, 11)
                put(p)
                _, Hp, _ = r.solve(spec)
                shs = dict(zip("LR", _shoulders(c, Hp)))
            return p, {sd: _forearm(c, sd, shs[sd], E[sd]) for sd in "LR"}
        p, spec["arm"] = _memo(c, ("frog", round(u, 5)), search)
        put(p)
        D, Hp = c.torso(spec)
        for sd in "LR":                                                   # the knee stays on the mat: the leg bends towards that place
            K = np.array([SIDES[sd] * kx, 0.0, kz])
            h_, an = c.J(D, Hp, f"upperleg01.{sd}"), np.asarray(spec["leg"][sd]["ankle"], float)
            n_ = unit(an - h_)
            spec["leg"][sd] = dict(spec["leg"][sd], pole=unit((K - h_) - n_ * float((K - h_) @ n_)))
        return spec, eq, ex
    fr.build = build
    return fr


# ================================================================== straps
@x("suspension-figure-four-squat")
def susp_fig4(c, t, L, row):
    """Facing the anchor holding the handles, the right ankle lies across the left thigh just above the knee (figure four) and stays there: sit
    back and down on the left leg, arms long to the straps."""
    from .tpl_x54 import susp_fig4 as old
    from .tpl_misc import _knee_of
    fr = old(c, t, L, row)
    b0 = fr.build
    dm = c.r.dims["L"]

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        G = spec["leg"]["L"]
        hip = c.J(D, Hp, "upperleg01.L")
        pole = np.asarray(G.get("pole", (0, 1.0, 0.1)), float)
        kn = _knee_of(hip, fam.planted_ankle(c, G, "L")[0], pole if np.linalg.norm(pole) > 0 else Y, dm["T1"], dm["T2"])
        th = unit(kn - hip)
        n = unit(np.array([0.0, 1.0, 0.55]) - th * float(np.array([0.0, 1.0, 0.55]) @ th))
        spec["leg"]["R"] = dict(ankle=kn - th * 0.065 * c.S + n * 0.100 * c.S - X * 0.035, fdir=unit(np.array([-0.25, 0.75, 0.45])), fup=unit(np.array([0.9, 0.1, 0.35])),
                                pole=np.array([1.0, 0.35, 0.25]))
        return spec, eq, ex
    fr.build = build
    fr.planted = ["L"]
    return fr


# ================================================================== balls that are thrown: they leave the hands, fly and come back
BALL = 0.115


def _pose_of(c, name, f, t):
    """The solved picture of another moment of the same move (where the hands let go of a ball, where they catch it)."""
    def go():
        sec, adj = c.r.__dict__.get("sec_offsets"), c.adj
        c.r.sec_offsets = None
        try:
            return c.run(f(t))
        finally:
            c.r.sec_offsets, c.adj = sec, adj
    return _memo(c, ("pose", name, round(t, 5)), go)


def _keys(t, *k):
    """Places on the way of something: (time, point) ..., eased between neighbours."""
    for (t0, a), (t1, b) in zip(k[:-1], k[1:]):
        if t <= t1:
            q = _ez(t0, t1, t)
            return np.asarray(a, float) * (1 - q) + np.asarray(b, float) * q
    return np.asarray(k[-1][1], float)


def _ball_hands(c, mid, wide=0.0, frame=None):
    """Both palms on the sides of a ball whose middle is mid(D, Hp); wide: how far they are open around the place where it will be."""
    def tgt(D, Hp, c_, sd):
        return mid(D, Hp) + X * SIDES[sd] * (BALL + 0.003 + wide)
    ax = frame or (lambda D: np.eye(3))
    return arm_ik(tgt, lambda D, Hp, c_, sd: ax(D) @ Z, lambda D, Hp, c_, sd: ax(D) @ np.array([SIDES[sd], -0.5, -0.7]), key="palm", curl=0.2 + (0.05 if wide else 0.0), fing=lambda D, Hp, c_, sd: ax(D) @ np.array([0.0, 0.5, 0.9]))


@x("wall-ball")
def wall_ball(c, t, L, row):
    """The ball at the chest, a full squat, a hard drive up: the ball flies to a target high on the wall, comes back and is caught in front of
    the face on the way into the next squat (cycle)."""
    WALL, REL, HIT, HIGH = 0.95, 0.71, 0.845, 2.62 * (0.97 if c.g == "f" else 1.0)

    def body(t):
        t = t % 1.0 if t < 0.99999 or t > 1.00001 else 1.0
        k = float(_cyc(t, (0.0, 0.10), (0.29, 1.0), (0.35, 1.0), (0.60, 0.0), (0.90, 0.0), (1.0, 0.10)))
        legs = c.feet(w=c.hw * 1.45, toe=20)

        def mid(D, Hp):
            chest = c.lmk(D, Hp, "goblet") + Y * 0.045 + Z * 0.03
            sm = fam.sh_mid(D, Hp, c)
            face = sm + np.array([0.0, 0.40 * c.S, 0.20 * c.S])
            top = sm + unit(np.array([0.0, 0.30, 1.0])) * c.Lp * 0.93
            p = _keys(t, (0.0, face), (0.15, chest), (0.49, chest), (REL, top), (0.80, top), (1.0, face))
            return p + Y * 0.15 * c.S * math.sin(math.pi * min(1.0, max(0.0, (t - 0.49) / (REL - 0.49)))) ** 1.5
        gone = 0.0 if t <= REL else 0.045 * math.sin(math.pi * (t - REL) / (1.0 - REL)) ** 0.5
        fr = c.stand(legs, hk=0.985 - 0.46 * k, pel=(2 + 29 * k, 0, 0), neck=(-6 - 14 * k - 20 * _ez(0.60, 0.74, t) * (1 - _ez(0.88, 1.0, t)), 0, 0), arms=_ball_hands(c, mid, gone), balance="com", load=0.1)
        fr.mid = mid
        return fr
    fr = body(t)
    wall = E("wall", (0, WALL, 0), R=fam.rz(180), eid="wall")
    if t <= REL or t > 0.99999:
        return _with_eq(fr, [H("medball", "C", "ball", eid="mb"), wall])
    pa, pb = _pose_of(c, "wall-ball", body, REL), _pose_of(c, "wall-ball", body, 1.0)
    a, b = _held(c, pa), _held(c, pb)
    w = np.array([0.0, WALL - BALL - 0.004, HIGH])
    if t < HIT:
        u = (t - REL) / (HIT - REL)
        p = np.array([0.0, a[1] + (w[1] - a[1]) * u, a[2] + (w[2] - a[2]) * (1 - (1 - u) ** 2)])
    else:
        u = (t - HIT) / (1.0 - HIT)
        p = np.array([0.0, w[1] + (b[1] - w[1]) * u, w[2] + (b[2] - w[2]) * u ** 2])
    return _with_eq(fr, [E("medball", p, eid="mb", dyn=True), wall])


def _held(c, p):
    """Where a ball is that both hands of a solved picture hold."""
    return 0.5 * (np.asarray(c.grip_frame(p.D, p.Hp, "L")[0], float) + np.asarray(c.grip_frame(p.D, p.Hp, "R")[0], float))


def _along(c, mid, bent=0.0, wide=0.0, off=(0.0, 0.0)):
    """Both palms on the sides of a ball, the hands turned with the arms: they point from the shoulders to the ball, up by `bent` degrees.
    off: where the ball lies in the hands (along the fingers, towards the thumbs), so that its middle is really at mid."""
    def way(D, Hp):
        d = mid(D, Hp) - fam.sh_mid(D, Hp, c)
        d = unit(np.array([0.0, d[1], d[2]]))
        return rot(X, bent) @ d
    return arm_ik(lambda D, Hp, c_, sd: mid(D, Hp) + X * SIDES[sd] * (BALL + 0.003 + wide) - way(D, Hp) * off[0] - rot(X, 90.0) @ way(D, Hp) * off[1], lambda D, Hp, c_, sd: rot(X, 90.0) @ way(D, Hp),
                  lambda D, Hp, c_, sd: X * SIDES[sd] + rot(X, -60.0) @ way(D, Hp) * 0.7, key="palm", curl=0.2, fing=lambda D, Hp, c_, sd: way(D, Hp))


@x("medicine-ball-slam")
def ball_slam(c, t, L, row):
    """The ball goes overhead on long arms, up on the toes; then it is slammed into the floor in front of the feet with the whole body, picked up
    out of a squat and brought back to the chest (cycle)."""
    REL, HIT, GRIP = 0.415, 0.440, 0.60
    spot = np.array([0.0, 0.40 * c.S, BALL + 0.002])

    def body(t, deep, off=(0.0, 0.0)):
        q = float(_cyc(t, (0.0, 0.0), (0.24, 0.0), (0.30, 0.0), (0.45, 0.84), (0.56, 1.0), (0.63, 1.0), (0.88, 0.0), (1.0, 0.0)))         # how far the hips are down
        up = _ez(0.10, 0.24, t) * (1 - _ez(0.30, 0.38, t))                # on the toes
        legs = {sd: c.foot(SIDES[sd] * c.hw * 0.72, 0.0, 12, 24.0 * up) for sd in "LR"}

        def mid(D, Hp):
            sm = fam.sh_mid(D, Hp, c)
            chest = c.lmk(D, Hp, "goblet") + Y * 0.06
            ring = lambda deg, r: sm + np.array([0.0, math.cos(math.radians(deg)), math.sin(math.radians(deg))]) * r
            v = chest - sm
            d0, r0, r1 = math.degrees(math.atan2(v[2], v[1])), float(np.linalg.norm(v[1:])), c.Lp * 0.92
            if t < 0.30:                                                  # out in front, then up in a wide arc
                e = _ez(0.0, 0.26, t)
                return ring(d0 + (97 - d0) * e, r0 + (r1 - r0) * math.sin(0.5 * math.pi * min(1.0, e * 2.6)))
            if t < 0.47:                                                  # round in front of the body on long arms
                return ring(97 - 170 * _ez(0.30, 0.47, t), r1)
            if t < 0.63:
                return _keys(t, (0.47, ring(-73, r1)), (0.565, spot), (0.63, spot))
            e = _ez(0.70, 0.90, t)                                        # hanging from the arms, then to the chest
            hang = ring(-64 + (d0 + 64) * e, r1 + (r0 - r1) * e)
            q_ = _ez(0.63, 0.74, t)
            return spot * (1 - q_) + hang * q_
        wide = 0.05 * _ez(REL, HIT, t) * (1 - _ez(0.54, GRIP, t))
        bent = 48.0 * ((1 - _ez(0.02, 0.16, t)) + _ez(0.74, 0.90, t))
        fr = c.stand(legs, hk=0.985 - deep * q, pel=(3 - 8 * up + 47 * q, 0, 0), spine=(-6 * up + 12 * q, 0, 0), neck=(6 * up - 22 * q, 0, 0), arms=_along(c, mid, 6.0 + bent, wide, off), balance="com", load=0.05)
        fr.mid = mid
        return fr

    def lies():                                                           # how the ball lies in the hands
        t0 = 0.27
        p = _pose_of(c, "slam-hands", lambda u: body(u, 0.46), t0)
        m = body(t0, 0.46).mid(p.D, p.Hp)
        d = m - fam.sh_mid(p.D, p.Hp, c)
        w = rot(X, 6.0) @ unit(np.array([0.0, d[1], d[2]]))
        v = _held(c, p) - m
        return float(v @ w), float(v @ (rot(X, 90.0) @ w))
    off = _memo(c, ("slam-hands-off",), lies)

    def depth():                                                          # the squat in which the straight arms just reach the ball on the floor
        def far(d):
            p = _pose_of(c, "slam-deep%.4f" % d, lambda u: body(u, d, off), 0.60)
            return 0.012 - float(np.linalg.norm(_held(c, p) - spot))
        return _find(far, 0.36, 0.64, 6)
    deep = _memo(c, ("slam-depth",), depth)
    fr = body(t, deep, off)
    if t <= REL or t >= GRIP:
        return _with_eq(fr, [H("medball", "C", "ball", eid="mb")])
    a = _held(c, _pose_of(c, "slam", lambda u: body(u, deep, off), REL))
    u = min(1.0, (t - REL) / (HIT - REL))
    p = a * (1 - u) + spot * u
    if t > HIT:
        v = min(1.0, (t - HIT) / 0.05)
        e = _ez(0.55, GRIP, t)                                            # (the hands close on it)
        p = (spot + Z * 0.035 * 4 * v * (1 - v)) * (1 - e) + _held(c, _pose_of(c, "slam", lambda u: body(u, deep, off), GRIP)) * e      # a ball that hardly bounces
    return _with_eq(fr, [E("medball", p, eid="mb", dyn=True)])


@x("decline-sit-up-with-medicine-ball-toss")
def decline_toss(c, t, L, row):
    """Feet locked on a decline bench, the ball on the chest: lie back, sit up quickly and chest-pass the ball against the wall in front, catch
    it with long arms and bring it back to the chest (cycle)."""
    from .tpl_floor import decline_situp
    WALL, REL, HIT, GET = 1.72 * c.S + 0.05, 0.60, 0.665, 0.765

    def body(t):
        k = float(_cyc(t, (0.0, 1.0), (0.30, 0.0), (0.36, 0.0), (0.57, 1.0), (1.0, 1.0)))
        ext = float(_cyc(t, (0.0, 0.0), (0.48, 0.0), (REL, 1.0), (GET, 0.94), (0.90, 0.0), (1.0, 0.0)))
        fr = decline_situp(c, t, lambda a, b: a + (b - a) * k, dict(row, equipment="decline bench ; supine"))
        b0 = fr.build

        def mid(D, Hp):
            Rt = D[c.r.bi("spine01")]
            chest = c.lmk(D, Hp, "goblet") + Rt @ Y * 0.045
            far = fam.sh_mid(D, Hp, c) + np.array([0.0, 1.0, 0.02]) * c.Lp * 0.865
            return chest * (1 - ext) + far * ext
        wide = 0.045 * math.sin(math.pi * min(1.0, max(0.0, (t - REL) / (GET - REL)))) ** 0.5
        arms = _ball_hands(c, mid, wide, frame=lambda D: D[c.r.bi("spine01")])

        def build():
            spec, eq, ex = b0()
            D, Hp = c.torso(spec)
            spec["arm"] = {sd: arms[sd](D, Hp, c) for sd in "LR"}
            return spec, [e for e in eq if e.get("kind") != "medball"], ex       # (the ball comes from here)
        fr.build = build
        fr.mid = mid
        return fr
    fr = body(t)
    wall = E("wall", (0, WALL, 0), R=fam.rz(180), eid="wall")
    if t <= REL or t >= GET:
        return _with_eq(fr, [H("medball", "C", "ball", eid="mb"), wall])
    pa, pb = _pose_of(c, "decline-toss", body, REL), _pose_of(c, "decline-toss", body, GET)
    a, b = _held(c, pa), _held(c, pb)
    w = np.array([0.0, WALL - BALL - 0.004, a[2] + 0.10])
    if t < HIT:
        u = (t - REL) / (HIT - REL)
        p = a * (1 - u) + w * u + Z * 0.03 * 4 * u * (1 - u)
    else:
        u = (t - HIT) / (GET - HIT)
        p = w * (1 - u) + b * u + Z * 0.05 * 4 * u * (1 - u)
    return _with_eq(fr, [E("medball", p, eid="mb", dyn=True), wall])


# ================================================================== a plank that travels over the dome
@x("balance-trainer-traveling-dome-plank")
def travel_dome(c, t, L, row):
    """A straight-arm plank beside the dome, which stays where it is: the near hand steps onto the dome, the other one next to it, the first one
    steps down on the far side and the other follows, the feet shuffle along in small steps; then back the same way (cycle)."""
    from .tpl_x54b import _dome_z
    S = c.S
    s = 1.0 - abs(2.0 * (t % 1.0) - 1.0)                                  # there and back
    hw, D_, on = 0.55 * c.sw, 0.62 * S, 0.105

    def go(a, b):
        q = min(1.0, max(0.0, (s - a) / (b - a)))
        return q * q * (3 - 2 * q), math.sin(math.pi * q)
    (r1, ur1), (l1, ul1), (r2, ur2), (l2, ul2) = go(0.05, 0.21), go(0.27, 0.46), go(0.54, 0.73), go(0.79, 0.95)
    hx = {"R": hw - D_ + (on + D_ - hw) * r1 + (D_ + hw - on) * r2, "L": -hw - D_ + (D_ + hw - on) * l1 + (on + D_ - hw) * l2}
    top = _dome_z(on)
    hz = {"R": 0.004 + (top - 0.004) * (r1 - r2) + 0.085 * max(ur1, ur2), "L": 0.004 + (top - 0.004) * (l1 - l2) + 0.085 * max(ul1, ul2)}
    way = lambda q: -D_ * math.cos(math.pi * min(1.0, q))                 # the body
    b = way(s)
    foot, up = {}, {}
    for sd, s0 in (("R", 0.04), ("L", 0.16)):                             # four steps each
        at = [-D_] + [way(s0 + 0.24 * (k + 1)) for k in range(4)]
        x_, u_ = at[0], 0.0
        for k in range(4):
            e, h = go(s0 + 0.24 * k, s0 + 0.24 * k + 0.10)
            x_ += (at[k + 1] - at[k]) * e
            u_ = max(u_, h)
        foot[sd], up[sd] = x_ + SIDES[sd] * 0.14 * S, 0.040 * S * u_
    rise = 0.80 * (top - 0.004) * (go(0.24, 0.46)[0] - go(0.54, 0.76)[0])      # the shoulders go up when the second hand comes onto the dome
    arms = fam.palm_stays(arm_ik(lambda D, Hp, c_, sd: np.array([hx[sd], 0.0, hz[sd]]), (-1, 0.15, 0), (0.25, -1.0, 0.25), curl=0.05, key="palm", fing=(0, 1, 0)), 110.0)
    fr = fam.plank(c, down=0.0, hand_w=2 * hw, hands_h=round(rise, 3), feet_w=0.28 * S, arms_over=arms, hands_on=True, lock=-1.0, equip=[E("bosu", (0, 0, 0), eid="bt")], neck=(-10, 0, 0))
    fr.cons = [q for q in fr.cons if q[0] != "reach_arms"]
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        spec["pelvis"] = np.asarray(spec["pelvis"], float) + X * b
        for sd in "LR":
            l = spec["leg"][sd]
            p = np.array(l["ball"], float)
            spec["leg"][sd] = dict(l, ball=np.array([foot[sd], p[1] + 0.035 * S, p[2] + up[sd]]), surf=float(l.get("surf") or 0.0) + up[sd])
        return spec, eq, ex
    fr.build = build
    fr.planted = [sd for sd in "LR" if up[sd] < 1e-6]
    return fr
