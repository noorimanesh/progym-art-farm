"""6.0, what touches what: the body lies on a ball, a bench or a pad and never in it, and nothing runs through the athlete.  Same register as
tpl_x54."""
from .templates import E, H, seg, X, Y, Z, np, math, SIDES
from .rig import unit, rot, body_rot
from .poses import SOLE, SKIN_FLOOR
from . import fam
from .fam import arm_ik, arm_fk, legs_fk
from .tpl_floor import MAT, palms_floor, supine_legs
from .tpl_x61 import _ez, _cyc
from .tpl_x63 import x

RB = 0.33                # the big ball


def ball_eq(y=0.0, x_=0.0, z=0.0, r=RB):
    return E("stability_ball", (x_, y, z), eid="sb", dyn=True, **({} if r == RB else dict(r=r)))


# ================================================================== the shins on the ball, the hands under the shoulders
def shins_on_ball(c, u=0.0, down=0.0, hh=0.0, hw=None, s0=0.18, roll=0.86, slant=24.0, equip=(), neck=-10.0, _up=None):
    """A straight body from the head to the heels with the shins on top of the ball.  down: the elbows bend and the chest comes down between
    the hands while the body turns over the ball; u: the knees come in under the hips and the ball rolls along the shins to the insteps
    (roll: how far down the shin the ball ends, slant: the slope of the shins there, degrees).  The ball rolls on the floor and never slips."""
    r, S = c.r, c.S
    hw = c.sw * 1.15 if hw is None else hw
    if _up is None:
        _up = fam.tune(c, ("shins_on_ball", round(hh, 3), round(hw, 3), round(s0, 3)), lambda q: shins_on_ball(c, 0.0, 0.0, hh, hw, s0, roll, slant, equip, neck, q), -0.03, 0.16)
    yz = lambda a, b: (r.joint(b + ".R") - r.joint(a + ".R")) * np.array([0.0, 1.0, 1.0])
    trunk, thigh, shin = yz("upperarm01", "upperleg01"), yz("upperleg01", "lowerleg01"), yz("lowerleg01", "foot")
    sx = 0.5 * c.r.hip_w                                                 # each shin this far beside the middle
    rho = 0.027 * S - 0.012                                              # from the bone to the skin of the shin, and the ball gives a little
    Q = math.sqrt((RB + rho) ** 2 - sx ** 2)
    top = hh + c.straight() * math.sqrt(max(1 - ((hw - c.sw) / 2 / c.Lpf) ** 2, 0.5)) + _up
    turn = lambda p, v: body_rot(p, 0, 0) @ v
    slope = lambda w: math.atan2(w[2], -w[1])

    def straight(sz, s):                                                 # the pitch of a straight body whose shins touch the ball at s below the knee
        a, b = 70.0, 135.0
        def f(p):
            w = unit(turn(p, shin))
            return sz + turn(p, trunk + thigh)[2] + s * w[2] - RB - math.cos(slope(w)) * Q
        for _ in range(50):
            m = 0.5 * (a + b)
            if f(m) < 0:
                a = m
            else:
                b = m
        return 0.5 * (a + b)
    P0 = straight(top, s0)
    w0 = unit(turn(P0, shin))
    ph0 = slope(w0)
    Sh0 = np.array([0.0, 0.02, top])
    K0 = Sh0 + turn(P0, trunk + thigh)
    Cy0 = float((K0 + w0 * s0)[1]) - math.sin(ph0) * Q
    if u <= 0.0:                                                         # one straight line that turns over the ball
        sz = top + (hh + 0.235 * S - top) * down
        Sh = np.array([0.0, 0.02 + 0.03 * S * down, sz])
        D, s = 0.0, s0
        for _ in range(60):
            P = straight(sz, s)
            w = unit(turn(P, shin))
            ph = slope(w)
            K = Sh + turn(P, trunk + thigh)
            D = 0.5 * (D + float((K + w * s)[1]) - math.sin(ph) * Q - Cy0)
            s = s0 + D - RB * (ph - ph0)
        th = unit(turn(P, thigh))
    else:                                                                # the ball rolls along the shins, the knees come in, the hips go where thigh and trunk meet
        v = u ** 1.8
        s = s0 + (roll * r.dims["R"]["T2"] - s0) * v
        ph = ph0 + (math.radians(slant) - ph0) * v
        D = s - s0 + RB * (ph - ph0)
        w = np.array([0.0, -math.cos(ph), math.sin(ph)])
        Sh = Sh0
        K = np.array([0.0, Cy0 + D + math.sin(ph) * Q, RB + math.cos(ph) * Q]) - w * s
        d = K - Sh
        n = float(np.linalg.norm(d))
        l1, l2 = float(np.linalg.norm(trunk)), float(np.linalg.norm(thigh))
        a = (l1 ** 2 + n ** 2 - l2 ** 2) / (2 * n)
        e = d / n
        up = np.array([0.0, e[2], -e[1]])                                # across the line from the shoulder to the knee, upward
        hip = Sh + e * a + up * math.sqrt(max(l1 ** 2 - a ** 2, 0.0))
        g = hip - Sh
        P = (math.degrees(math.atan2(trunk[2], trunk[1]) - math.atan2(g[2], g[1])) + 90.0) % 360.0 - 90.0
        th = unit(K - hip)
    hip_r = r.joint("upperleg01.R")
    pel = Sh + turn(P, trunk) - turn(P, (hip_r - r.pc_rest) * np.array([0, 1.0, 1.0]))
    kn = math.degrees(math.acos(max(-1.0, min(1.0, float(th @ w)))))
    kb = w - th * float(w @ th)
    kb = unit(kb) if np.linalg.norm(kb) > 0.02 else unit(turn(P, -Y))
    toes = min(1.0, max(0.0, (s / r.dims["R"]["T2"] - 0.55) / 0.35))    # the insteps on the ball: the feet long; before that they hang behind it
    fd = unit(w + np.array([0.0, 0.0, -0.55 * (1.0 - toes)]))
    legs = {sd: dict(thigh=th.copy(), knee=max(kn, 2.0), kbend=kb, fdir=fd) for sd in "LR"}
    arms = fam.palm_stays(arm_ik(lambda D_, Hp, c_, sd: np.array([SIDES[sd] * hw / 2, 0.0, hh + 0.004]), (-1, 0.15, 0), (0.25, -1.0, 0.25), curl=0.05, key="palm", fing=(0, 1, 0)), 110.0)
    fr = c.stand({}, pz=float(pel[2]), py=float(pel[1]), pel=(P, 0, 0), neck=(neck, 0, 0), arms=arms, balance=None, reach=False, equip=list(equip) + [ball_eq(Cy0 + D)], planted=())
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        spec["leg"] = {sd: dict(q) for sd, q in legs.items()}
        return spec, eq, ex
    fr.build = build
    return fr


def _trainer(hz):
    return E("bosu", (0, 0.0, hz), R=fam.rx(180), eid="bosu")


@x("exercise-ball-push-up", "balance-trainer-stability-ball-push-up")
def ball_push_up(c, t, L, row):
    """Shins on the ball, hands on the floor (or on the edges of the upturned trainer): the straight body lowers between the hands and presses up."""
    k = L(0.0, 1.0)
    if row["key"].startswith("balance"):
        return shins_on_ball(c, down=0.86 * k, hh=0.222, hw=0.58, equip=[MAT(-0.4), _trainer(0.222)])
    return shins_on_ball(c, down=k, hw=c.sw * 1.28, equip=[MAT(-0.4)])


@x("stability-ball-plank", "stability-ball-plank-on-balance-trainer")
def ball_plank(c, t, L, row):
    """Shins on the ball, straight arms: the body is one line and holds still."""
    k = L(0.0, 1.0)
    if row["key"].endswith("trainer"):
        return shins_on_ball(c, down=0.02 * k, hh=0.222, hw=0.58, equip=[MAT(-0.4), _trainer(0.222)], neck=-8)
    return shins_on_ball(c, down=0.02 * k, equip=[MAT(-0.4)], neck=-8)


@x("exercise-ball-pull-in", "balance-trainer-stability-ball-knee-tuck")
def ball_tuck(c, t, L, row):
    """From the plank with the shins on the ball the knees come in toward the chest, the hips rise a little and the ball rolls under the insteps."""
    u = L(0.0, 1.0)
    if row["key"].startswith("balance"):
        return shins_on_ball(c, u=u, hh=0.222, hw=0.58, equip=[MAT(-0.4), _trainer(0.222)], neck=-10 + 4 * u, roll=0.70, slant=15.0)
    return shins_on_ball(c, u=u, equip=[MAT(-0.4)], neck=-10 + 4 * u)


# ================================================================== a ball held between the legs
INNER = dict(knee=0.060, shin=0.046, ankle=0.024)                        # from the bone to the skin on the inner side of the leg (m, athlete of 1.0)


def hold_between(c, fr, where="ankle", r=0.115, back=0.0, kind="medball", sink=0.008):
    """The legs of a frame open at the hips until a ball of radius r fits between the knees (or the shins, the ankles), and the ball is put
    there.  back: this far from that joint up the leg."""
    b0 = fr.build

    def build():
        from .tpl_x63 import _leg_points
        spec, eq, ex = b0()
        D, _ = c.torso(spec)
        side = D[c.r.bi("root")] @ X
        was = {sd: dict(spec["leg"][sd]) for sd in "LR"}
        i = 1 if where == "knee" else 2
        q0 = _leg_points(c, spec)
        way = unit((q0["L"][i] + q0["R"][i]) - (q0["L"][0] + q0["R"][0]))
        front = unit(np.cross(side, way))                                # the legs open in their own plane

        def legs(a):
            out = {}
            for sd in "LR":
                R = rot(front, -SIDES[sd] * a)
                out[sd] = dict(was[sd], **{k: R @ np.asarray(was[sd][k], float) for k in ("thigh", "kbend", "fdir", "fup") if k in was[sd]})
            return out

        def at(a):
            q = _leg_points(c, dict(spec, leg=legs(a)))
            p = {sd: q[sd][i] + unit(q[sd][i - 1] - q[sd][i]) * back for sd in "LR"}
            return p, 0.5 * float(np.linalg.norm(p["L"] - p["R"])) - r - INNER[where] * c.S + sink
        lo, hi = -25.0, 55.0
        if at(5.0)[1] < at(-5.0)[1]:
            lo, hi = hi, lo
        for _ in range(40):
            m = 0.5 * (lo + hi)
            if at(m)[1] < 0:
                lo = m
            else:
                hi = m
        a = 0.5 * (lo + hi)
        spec["leg"] = legs(a)
        p = at(a)[0]
        m = 0.5 * (p["L"] + p["R"])
        if kind == "medball":
            b = E("medball", m, eid="mb", dyn=True) if r == 0.115 else E("medball", m, eid="mb", dyn=True, r=r)
        else:
            b = E("stability_ball", m - Z * r, eid="sb", dyn=True, r=r)
        return spec, list(eq) + [b], ex
    fr.build = build
    return fr


@x("leg-raises-with-stability-ball")
def leg_raise_ball(c, t, L, row):
    """On the back, a ball gripped between the shins: the legs rise with soft knees to vertical and come down slowly,
    the arms stay beside the body."""
    a = math.radians(L(13, 84))
    legs = legs_fk((0.06, math.cos(a), math.sin(a)), knee=9, kbend=(0, 0, -1), fdir=(0, 0.35 * math.cos(a) - math.sin(a), 0.35 * math.sin(a) + math.cos(a)))
    return hold_between(c, supine_legs(c, legs, arms=palms_floor(c, -0.12)), "shin", r=0.23, back=0.15 * c.S, kind="stability")


# ================================================================== lying on the back, the heels on the ball
@x("stability-ball-leg-curl")
def ball_leg_curl(c, t, L, row):
    """One straight line from the shoulders to the heels on the ball; the knees bend and the ball rolls toward the hips, which stay up."""
    u = L(0.0, 1.0)
    r, S, d = c.r, c.S, c.r.dims["R"]
    yz = lambda a, b: (r.joint(b + ".R") - r.joint(a + ".R")) * np.array([0.0, 1.0, 1.0])
    l1 = float(np.linalg.norm(yz("upperarm01", "upperleg01")))
    leg = (d["T1"] + d["T2"]) * 0.9985
    zs, ys = 0.092 * S, -0.36 * S
    rho = 0.030 * S                                                      # the back of the heel and the ball gives a little
    s0 = l1 + leg - 0.055 * S                                            # the ball touches just above the heels
    a, b = 0.1, 1.2                                                      # the slope of the straight body
    for _ in range(50):
        m = 0.5 * (a + b)
        if zs + s0 * math.sin(m) < RB + math.cos(m) * (RB + rho):
            a = m
        else:
            b = m
    th = 0.5 * (a + b)
    e, n = np.array([0.0, math.cos(th), math.sin(th)]), np.array([0.0, -math.sin(th), math.cos(th)])
    Sh = np.array([0.0, ys, zs])
    C0 = Sh + e * s0 - n * (RB + rho)
    A0 = Sh + e * (l1 + leg)
    C1 = C0 - Y * 0.375 * S
    v = A0 - C0
    r0, a0 = float(np.linalg.norm(v)), math.atan2(v[1], v[2])
    r1, a1 = RB + 0.058 * S, math.radians(-13.0)                         # at the end the heels stand on top of the ball
    ra, aa = r0 + (r1 - r0) * u, a0 + (a1 - a0) * u
    C = C0 + (C1 - C0) * u
    A = C + np.array([0.0, math.sin(aa), math.cos(aa)]) * ra
    q = th + math.radians(7.0) * u                                       # the hips stay up, a little higher as the knees come
    tr = math.degrees(math.atan2(yz("upperarm01", "upperleg01")[1], -yz("upperarm01", "upperleg01")[2]))
    f0, f1 = unit(-e * 0.0 + np.array([0.0, -math.sin(th), math.cos(th)]) + 0.30 * e), unit(np.array([0.0, 0.42, 1.0]))
    fd = unit(f0 * (1 - u) + f1 * u)
    legs = {sd: dict(ankle=np.array([SIDES[sd] * 0.085 * S, A[1], A[2]]), fdir=fd, fup=np.cross(X, fd), pole=np.array([0.0, -0.25, 1.0])) for sd in "LR"}
    P = -90.0 - math.degrees(q) + tr
    pel = Sh + np.array([0.0, math.cos(q), math.sin(q)]) * l1
    off = body_rot(P, 0, 0) @ ((r.joint("upperleg01.R") - r.pc_rest) * np.array([0, 1.0, 1.0]))
    pel = pel - off
    return c.stand(legs, pz=float(pel[2]), py=float(pel[1]), pel=(P, 0, 0), neck=(math.degrees(q) * 0.75, 0, 0), arms=palms_floor(c, -0.35, w=0.3), balance=None, reach=False, planted=(),
                   equip=[MAT(0.1), ball_eq(float(C[1]))])


# ================================================================== the ball in the arms
@x("hug-a-ball")
def hug_ball(c, t, L, row):
    """Standing tall with a ball hugged in front of the chest: the elbows out at chest height, the forearms round its sides, a firm squeeze."""
    q = L(0.0, 1.0)
    rb = 0.215 * c.S

    def mid(D, Hp):
        Rt = D[c.r.bi("spine01")]
        return c.lmk(D, Hp, "chest") + Rt @ Y * (rb + 0.012) - Rt @ Z * 0.03 * c.S

    def hand(D, Hp, sd):
        Rt = D[c.r.bi("spine01")]
        a = math.radians(24.0 + 5.0 * q)
        n = Rt @ np.array([SIDES[sd] * math.cos(a), math.sin(a), 0.10])
        f = unit(Rt @ np.array([-SIDES[sd] * math.sin(a), math.cos(a), 0.0]))
        return mid(D, Hp) + unit(n) * (rb + 0.006 - 0.005 * q), n, f
    arms = arm_ik(lambda D, Hp, c_, sd: hand(D, Hp, sd)[0], lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ Z, lambda D, Hp, c_, sd: np.array([SIDES[sd] * 1.0, -0.25, 0.05]),
                  key="palm", curl=0.16, fing=lambda D, Hp, c_, sd: hand(D, Hp, sd)[2])
    ball = lambda D, Hp, c_, ex: E("stability_ball", mid(D, Hp) - Z * rb, eid="hug_ball", r=rb)
    return c.stand(c.feet(w=c.hw * 1.1, toe=6), hk=0.99, pel=(2, 0, 0), arms=arms, balance="com", equip=[ball])


def on_the_side(a):
    """(pitch, roll, yaw) of a body flat on its back and turned a degrees about its own length (+ = the right hip goes down)."""
    M = rot(Y, a) @ rot(X, 90)
    ph = math.degrees(math.asin(max(-1.0, min(1.0, float(M[2, 1])))))
    return -ph, math.degrees(math.atan2(-M[2, 0], M[2, 2])), -math.degrees(math.atan2(-M[0, 1], M[1, 1]))


@x("stability-ball-abdominal-twist")
def ball_ab_twist(c, t, L, row):
    """Flat on the back, the arms out to the sides, the calves on top of the ball: the hips roll the legs and the ball to one side and to the
    other while the shoulders stay down."""
    v = L(-1.0, 1.0)
    a = 24.0 * v
    if abs(a) < 0.05:
        a = 0.05
    ca = math.cos(math.radians(a))
    S, d, rb = c.S, c.r.dims["R"], 0.245 * c.S
    sx = 0.5 * c.r.hip_w
    Q = math.sqrt((rb + 0.054 * S) ** 2 - sx ** 2)                       # from the middle of the ball to the plane of the shins
    hz = 0.100 * S + 0.030 * S * (1.0 - ca) / (1.0 - math.cos(math.radians(24.0)))
    # seen from the side: the thighs up, the calves on the ball; how far the shins rise follows from the height of the ball
    al = math.radians(80.0)
    kn = np.array([0.0, d["T1"] * math.cos(al), d["T1"] * math.sin(al)])
    s = (0.50 if c.g == "f" else 0.62) * d["T2"]
    lo, hi = -0.6, 1.2
    for _ in range(50):
        m = 0.5 * (lo + hi)
        if kn[2] + s * math.sin(m) - math.cos(m) * Q < (rb - hz) / ca:
            lo = m
        else:
            hi = m
    ph = 0.5 * (lo + hi)
    sh, n = np.array([0.0, math.cos(ph), math.sin(ph)]), np.array([0.0, -math.sin(ph), math.cos(ph)])
    R = rot(Y, a)                                                        # the whole leans over to the side about the hips
    C = R @ (kn + sh * s - n * Q)
    th, sn = R @ unit(kn), R @ sh
    ft = R @ unit(n + sh * 0.35)
    legs = {sd: dict(thigh=th.copy(), knee=math.degrees(math.acos(max(-1.0, min(1.0, float(th @ sn))))), kbend=unit(sn - th * float(sn @ th)), fdir=ft.copy()) for sd in "LR"}
    arms = arm_ik(lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.68 * S, fam.shoulder(D, Hp, c, sd)[1] + 0.10, 0.012]), (0, 1, 0), (0.1, -0.3, 1.0), key="palm", curl=0.08, fing=(1, 0.1, 0))
    p, r_, y = on_the_side(a)
    fr = fam.floor_body(c, pitch=p, roll=r_, yaw=y, legs=legs, arms=arms, spine=(0, 0, -a), equip=[MAT(0.1)], pz=hz,
                        settle=[])
    fr.cons.append(("call", lambda spec, D, Hp, info, ex: np.array([-0.5 * (Hp[c.r.bi("upperleg01.L")] + Hp[c.r.bi("upperleg01.R")])[0] + 0.0,
                                                                    -0.5 * (Hp[c.r.bi("upperarm01.L")] + Hp[c.r.bi("upperarm01.R")])[1] - 0.42 * S,
                                                                    hz - 0.5 * (Hp[c.r.bi("upperleg01.L")] + Hp[c.r.bi("upperleg01.R")])[2]])))
    b0 = fr.build

    def build():                                                         # the ball stays on the floor under the calves
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        m = 0.5 * (c.J(D, Hp, "upperleg01.L") + c.J(D, Hp, "upperleg01.R")) + C
        return spec, list(eq) + [ball_eq(float(m[1]), float(m[0]), r=rb)], ex
    fr.build = build
    return fr


@x("stability-ball-back-extension", "weighted-ball-hyperextension")
def ball_back_extension(c, t, L, row):
    return _ball_back_extension(c, t, L, row)


def _ball_back_extension(c, t, L, row, lean=None, curve=None):
    """The hips and the belly on the ball, the legs straight to the toes on the floor: the trunk lies over the ball and lifts until the body is
    one straight line from the heels to the head."""
    u = L(0.0, 1.0)
    plate = row["key"].startswith("weighted")
    d, f0, S = c.r.dims["R"], c.r.foot_rest["R"], c.S
    heel = 52.0
    leg = 0.985 * (d["T1"] + d["T2"])
    w = 0.21 * S
    v = rot(X, -heel) @ (f0["ankle"] - f0["ball"])
    az = SOLE + v[2]
    gap, s0 = RB + (0.088 if c.g == "f" else 0.116) * S, (-0.10 if plate else 0.05) * S                                   # the line hip-shoulder runs this far from the middle of the ball, which touches it a little above the hip joints
    lh = math.sqrt(leg ** 2 - (w - 0.09) ** 2)
    th = 0.6                                                             # the slope of the straight body
    for _ in range(40):
        f = az + (lh + s0) * math.sin(th) - gap * math.cos(th) - RB
        th -= f / ((lh + s0) * math.cos(th) + gap * math.sin(th))
    e, n = np.array([0.0, math.cos(th), math.sin(th)]), np.array([0.0, -math.sin(th), math.cos(th)])
    hip = -s0 * e + gap * n + Z * RB                                     # the ball lies at the origin
    an = hip - e * lh
    legs = {sd: c.foot(SIDES[sd] * w, an[1] - v[1] - c.ball_y, 0, heel) for sd in "LR"}
    for sd in "LR":
        legs[sd]["pole"] = np.array([SIDES[sd] * 0.1, 0.4, -1.0])
    lean = (11.0 if plate else 2.0) if lean is None else lean
    curve = (14.0 if plate else 20.0) if curve is None else curve
    p = 90.0 - math.degrees(th) + lean * (1 - u)
    off = body_rot(p, 0, 0) @ (c.r.joint("upperleg01.R") - c.r.pc_rest)
    kw = dict(hold="head")
    eq = [ball_eq()]
    if plate:                                                            # the plate lies on the upper chest, the elbows point out to the sides
        pr = 0.095

        def spot(D, Hp):
            Rt = D[c.r.bi("spine01")]
            return c.lmk(D, Hp, "chest") + Rt @ np.array([0.0, 0.040, 0.125]) * S, Rt

        def hand(D, Hp, c_, sd):
            q, Rt = spot(D, Hp)
            return q + Rt @ np.array([SIDES[sd] * (pr + 0.004), 0.004, 0.0])
        kw = dict(arms=arm_ik(hand, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([0.0, -0.55, 1.0]), lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([SIDES[sd] * 1.0, -0.12, 0.10]),
                              key="palm", curl=0.42, fing=lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([0.0, 1.0, 0.5])))
        eq.append(lambda D, Hp, c_, ex: E("plate_held", spot(D, Hp)[0], spot(D, Hp)[1] @ np.eye(3), eid="pl", dyn=True, r=pr))
    return c.stand(legs, pz=hip[2] - off[2], py=hip[1] - off[1], pel=(p, 0, 0), spine=(curve * (1 - u), 0, 0), neck=(-14 if plate else -6 * u, 0, 0),
                   balance=None, reach=False, equip=eq, planted=("L", "R"), **kw)


# ================================================================== a light ball between the knees or the ankles
@x("medicine-ball-leg-crunch")
def mb_leg_crunch(c, t, L, row):
    """A light ball between the knees, hands on the floor: the knees come to the chest and the hips lift a little."""
    from .tpl_x63 import _run
    return hold_between(c, _run("reverse_crunch", c, t, L, row, name_en="Reverse Crunch", equipment="mat ; supine"), "knee", back=0.02 * c.S)


@x("weighted-torture-twist")
def weighted_torture(c, t, L, row):
    """On a flat bench, the hands on its edges beside the head, a light ball between the shins: the raised legs lower to one side and to the other."""
    from .tpl_x63 import _run
    return hold_between(c, _run("russian_twist", c, t, L, row, name_en="Torture Twist"), "shin", back=0.15 * c.S, sink=-0.012)


@x("medicine-ball-glute-bridge")
def mb_bridge(c, t, L, row):
    """Knees bent with a ball squeezed between them, the arms on the floor: the hips lift until the body is straight."""
    from .tpl_x63 import _run, _knee
    fr = _run("glute_bridge", c, t, L, row, name_en="Glute Bridge", equipment="mat ; supine")
    b0 = fr.build
    xk = 0.115 + INNER["knee"] * c.S - 0.006

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        kn = {}
        for sd in "LR":
            s = SIDES[sd]
            b = np.array(spec["leg"][sd]["ball"], float)
            b[0] = s * xk
            l = dict(spec["leg"][sd], ball=b)
            y = math.radians(l.get("yaw", 0)) * s
            an = b + np.array([-math.sin(y), -math.cos(y), 0.0]) * c.ball_y + Z * 0.07
            hip = c.J(D, Hp, f"upperleg01.{sd}")
            lo, hi = -0.8, 1.6                                           # how far the knees point out, until the ball fits between them
            for _ in range(40):
                m = 0.5 * (lo + hi)
                k = _knee(c, hip, an, np.array([s * m, 0.2, 1.0]), sd)
                if s * float(k[0]) < xk:
                    lo = m
                else:
                    hi = m
            spec["leg"][sd] = dict(l, pole=np.array([s * 0.5 * (lo + hi), 0.2, 1.0]))
            kn[sd] = k
        m = 0.5 * (kn["L"] + kn["R"])
        return spec, list(eq) + [E("medball", m, eid="mb", dyn=True)], ex
    fr.build = build
    return fr


@x("stability-ball-roll-out")
def ball_rollout(c, t, L, row):
    """On the knees, straight from the knees to the head, the fists on the ball: it rolls away while the body leans and the arms open; the
    forearms lie on the ball and never in it."""
    k = L(0.0, 1.0)
    r, S = c.r, c.S
    a = math.radians(27 + 27 * k)
    d = r.pc_rest - 0.5 * (r.joint("lowerleg01.R") + r.joint("lowerleg01.L"))
    ax = np.array([0.0, math.sin(a), math.cos(a)])
    pel = np.array([0.0, 0.0, 0.055]) + ax * float(np.linalg.norm(d[1:]))
    legs = {sd: dict(thigh=-ax + X * SIDES[sd] * 0.09, knee=90 - math.degrees(a), kbend=np.array([0, -1, 0.0]), fdir=np.array([0, -1, -0.25]), fup=np.array([0, 0.25, 1])) for sd in "LR"}
    sh = pel + body_rot(math.degrees(a), 0, 0) @ ((r.joint("upperarm01.R") - r.pc_rest) * np.array([0, 1.0, 1.0]))
    fr_ = 0.040 * S + 0.005                                              # the forearm's half thickness
    q = RB + fr_
    far = c.Lh * (0.70 + 0.27 * k)                                       # how far the fists are from the shoulders
    # the place of the ball: the line from the shoulders to the fists touches it (or passes above it)
    lo, hi = 0.30, 1.7
    al0 = math.radians(6.0 * (1 - k))

    def fist(by):                                                        # the fists on top of the ball, further back when the shoulders are low
        v = np.array([by - sh[1], RB - sh[2]])                           # from the shoulders to the middle of the ball
        n = float(np.linalg.norm(v))
        tan = math.atan2(v[1], v[0]) + math.asin(min(1.0, q / n))        # the direction of the line that just touches the ball on top
        b = tan + math.pi / 2                                            # where it touches, seen from the middle of the ball
        b = min(b, math.pi / 2 + math.radians(4)) if k < 0.0 else b
        b = max(b, math.pi / 2 - math.radians(12))
        return np.array([0.0, by + math.cos(b) * (RB + 0.045), RB + math.sin(b) * (RB + 0.045)])
    for _ in range(50):
        m = 0.5 * (lo + hi)
        if float(np.linalg.norm((fist(m) - sh)[1:])) < far:
            lo = m
        else:
            hi = m
    by = 0.5 * (lo + hi)
    g = fist(by)
    arms = arm_ik(lambda D, Hp, c_, sd: g + X * SIDES[sd] * 0.085 * S, (0.15, 0.25, 1), lambda D, Hp, c_, sd: np.array([SIDES[sd] * (1.0 - 0.3 * k), -0.35, -0.55 + 0.25 * k]), curl=0.95)
    return c.stand(legs, pz=float(pel[2]), py=float(pel[1]), pel=(math.degrees(a), 0, 0), neck=(-10 - 14 * k, 0, 0), arms=arms, balance=None, reach=False, planted=(),
                   equip=[MAT(0.25), ball_eq(by)], settle=[("floor_part", c._region("noarms"), SKIN_FLOOR)])


# ================================================================== elbows on a bench
@x("kneeling-lat-stretch")
def kneeling_lat(c, t, L, row):
    """On the knees in front of a bench, the elbows on its edge and the palms together behind the head: the hips go back and the chest sinks
    until the upper arms lie beside the ears."""
    u = L(0.0, 1.0)
    r, S, d = c.r, c.S, c.r.dims["R"]
    yz = lambda a, b: (r.joint(b + ".R") - r.joint(a + ".R")) * np.array([0.0, 1.0, 1.0])
    trunk = yz("upperarm01", "upperleg01")
    l1, T1, A = float(np.linalg.norm(trunk)), d["T1"], d["L1"]
    bh, ex_ = 0.44, 0.132 * S + 0.02
    E0 = np.array([0.0, 0.0, bh + 0.047])                                # the elbows stay where they are
    side = 0.5 * c.sw * 0.875 - ex_
    reach = math.sqrt(A * A - side * side)
    sh = lambda q: E0 + reach * np.array([0.0, -math.cos(math.radians(q)), math.sin(math.radians(q))])
    kz = 0.052
    S0 = sh(28.0)
    # the knees: at the start the thighs are upright
    dz = S0[2] - (kz + T1)
    ky = S0[1] - math.sqrt(max(l1 ** 2 - dz ** 2, 0.01))
    Sh = sh(28.0 - (22.0 if c.g == "f" else 13.0) * u)

    def hip(b):
        return np.array([0.0, ky - T1 * math.sin(b), kz + T1 * math.cos(b)])
    lo, hi = -0.5, 1.2
    for _ in range(50):
        m = 0.5 * (lo + hi)
        if float(np.linalg.norm(Sh - hip(m))) < l1:
            lo = m
        else:
            hi = m
    b = 0.5 * (lo + hi)
    H_ = hip(b)
    g = H_ - Sh
    P = (math.degrees(math.atan2(trunk[2], trunk[1]) - math.atan2(g[2], g[1])) + 90.0) % 360.0 - 90.0
    pel = H_ - body_rot(P, 0, 0) @ ((r.joint("upperleg01.R") - r.pc_rest) * np.array([0, 1.0, 1.0]))
    legs = {sd: dict(thigh=np.array([SIDES[sd] * 0.05, math.sin(b), -math.cos(b)]), knee=90 + math.degrees(b), kbend=np.array([0, -1, 0]), fdir=np.array([0, -1, -0.12]), fup=np.array([0, 0.12, 1])) for sd in "LR"}

    def arm(sd):
        s = SIDES[sd]

        def f(D, Hp, c_):
            q = fam.shoulder(D, Hp, c, sd)
            ua = unit(np.array([s * ex_, 0.0, E0[2]]) - q)
            hd = c.r.bi("head")
            to = Hp[hd] + D[hd] @ np.array([0.0, -0.17, 0.10]) * S               # behind the back of the head, past the ears
            fo = to - np.array([s * ex_, 0.0, E0[2]])
            fo = unit(np.array([-s * 0.092 * S, max(-0.10, min(0.02, float(fo[1]))), 0.27 * S]))
            return dict(ua=ua, elbow=math.degrees(math.acos(max(-1.0, min(1.0, float(ua @ fo))))), bend=unit(fo - ua * float(fo @ ua)), thumb=np.array([0.0, -1.0, 0.15]), fing=fo, curl=0.12)
        return f
    return c.stand(legs, pz=float(pel[2]), py=float(pel[1]), pel=(P, 0, 0), neck=(4 - 14 * u, 0, 0), arms={sd: arm(sd) for sd in "LR"}, balance=None, reach=False, planted=(),
                   equip=[MAT(float(ky)), E("bench", (0, 0.105, 0), R=fam.rz(90), eid="bench", height=bh)])
