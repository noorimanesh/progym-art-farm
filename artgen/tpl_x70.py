"""6.0, what touches what: the body lies on a ball, a bench or a pad and never in it, and nothing runs through the athlete.  Same register as
tpl_x54."""
from .templates import E, H, seg, X, Y, Z, np, math, SIDES
from .rig import unit, rot, body_rot
from .poses import SOLE, SKIN_FLOOR
from . import fam
from .fam import arm_ik, arm_fk, legs_fk
from .tpl_floor import MAT, palms_floor, supine_legs
from .tpl_x61 import _ez, _cyc, lean_body
from .tpl_x63 import x
from .tpl_x54 import _with_eq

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
    round_ = 15.0                                                        # the upper back lies on the mat: it is a little rounded
    H0 = c.torso(dict(pelvis=np.zeros(3), pel=(0, 0, 0), spine=(round_, 0, 0)))[1]
    at0 = lambda b: np.asarray(H0[r.bi(b + ".R")], float)
    yz = lambda a, b: (at0(b) - at0(a)) * np.array([0.0, 1.0, 1.0])
    l1 = float(np.linalg.norm(yz("upperarm01", "upperleg01")))
    leg = (d["T1"] + d["T2"]) * 0.9985
    zs, ys = 0.099 * S, -0.36 * S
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
    off = body_rot(P, 0, 0) @ (at0("upperleg01") * np.array([0, 1.0, 1.0]))
    pel = pel - off
    fr = c.stand(legs, pz=float(pel[2]), py=float(pel[1]), pel=(P, 0, 0), spine=(round_, 0, 0), neck=(0, 0, 0), arms=palms_floor(c, -0.35, w=0.3), balance=None, reach=False, planted=(),
                   equip=[MAT(0.1), ball_eq(float(C[1]))])
    fr.lies = SKIN_FLOOR                                                 # the head lies on the mat with the shoulders
    return fr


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


def _on_handles(c, lean, bend, blades):
    """The body in one line on its toes, leaning on two strap handles in front of the chest.  bend: 0 straight arms … 1 the chest between the
    handles; blades: 1 the shoulder blades spread (the handles pushed away, the upper back round), -1 drawn together (the chest sinks)."""
    v = c.r.joint("upperarm01.R") - c.r.joint("clavicle.R")
    p = 15.0 * blades
    dy = abs(float(v[0])) * math.sin(math.radians(p))                    # so far the shoulders come forward with the blades

    def tgt(D, Hp, c_, sd):
        Rt = D[c.r.bi("spine01")]
        return (fam.shoulder(D, Hp, c, sd) + Rt @ (np.array([SIDES[sd] * (0.02 + 0.10 * bend), 0.0, -0.05 - 0.10 * bend]) * c.S)
                + (Rt @ Y) * (c.Lh * (0.965 - 0.66 * bend) + dy))
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: -SIDES[sd] * X, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([SIDES[sd] * 0.9, -0.7, -0.35]), curl=0.88)
    return lean_body(c, lean, arms, np.array([0.0, -0.95 * c.S, 2.45]), neck=(-10 - 4 * blades, 0, 0), spine=(5.0 * blades, 0, 0), clav={sd: (0, p) for sd in "LR"})


@x("suspension-push-up-plus")
def susp_plus(c, t, L, row):
    """A push-up on the handles, the body leaning forward: the chest goes down between the handles and comes up again, and at the top the arms push on
    until the shoulder blades spread and the upper back rounds."""
    k = L(0.0, 1.0)
    b, on = _ez(0.10, 1.0, k), 1.0 - _ez(0.0, 0.18, k)
    return _on_handles(c, 42 - 2 * on + 13 * b, b, on)


@x("suspension-scapular-push-up")
def susp_scapular(c, t, L, row):
    """Leaning on the handles with straight arms: only the shoulder blades move; the chest sinks a little between them, then the handles are pushed away."""
    k = L(0.0, 1.0)
    return _on_handles(c, 41 + 4.0 * k, 0.0, 1.0 - 2.0 * k)


# ================================================================== what the text says touches, touches
@x("toe-touch-crunch", "mini-band-toe-touch")
def toe_touch(c, t, L, row):
    """Straight legs to the ceiling: the shoulders curl off the floor until the finger tips touch the toes."""
    from .tpl_x63 import _legs_up
    k = L(0.0, 1.0)
    band = "band" in row["key"]
    legs = _legs_up(c, 86 + (15 if c.g == "f" else 13) * k, spread=0.17 if band else 0.05)

    def tgt(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, sd)
        toe = c.J(D, Hp, f"toe3-1.{sd}") + np.array([0.0, -0.035, 0.010]) * c.S
        v = toe - sh
        n = float(np.linalg.norm(v))
        rest = unit(np.array([SIDES[sd] * 0.05, 0.28, 1.0]))
        d = unit(rest * (1 - k) + v / n * k)
        far = fam.long(c, D, d, 0.985, "palm")
        return sh + d * (far * 0.975 * (1 - k) + min(n - 0.088 * c.S, far) * k)
    arms = arm_ik(tgt, (0, -0.6, 1), (1, -0.4, 0.0), key="palm", curl=0.10, fing=(0, 0.45 - 0.05 * k, 1))
    return supine_legs(c, legs, arms=arms, pitch=-90 + 6 * k, spine=(52 * k, 0, 0), neck=(12 * k, 0, 0))


@x("standing-oblique-crunch")
def st_oblique(c, t, L, row):
    """Hands behind the head: the knee lifts out to the side and the trunk bends towards it until elbow and knee meet, then the other side."""
    from .tpl_x64 import _two_feet
    sd = row.get("_side", "R")
    s = SIDES[sd]
    k = L(0.0, 1.0)
    fr = _two_feet(c, k, sd, pz=c.pz * 0.985, pel=(3, s * 8 * k, 0), spine=(4 + 4 * k, s * 40 * k, 0), neck=(0, s * 4 * k, 0), hold="head")
    b1 = fr.build

    def build():                                                         # that elbow points down to the knee
        spec, eq, ex = b1()
        D, Hp = c.torso(spec)
        Rt = D[c.r.bi("spine01")]
        A = spec["arm"][sd]
        spec["arm"][sd] = dict(A, pole=unit(unit(np.asarray(A["pole"], float)) * (1 - k) + Rt @ unit(np.array([s * 0.75, 0.35, -0.75])) * k))
        return spec, eq, ex
    fr.build = build

    def knee_out(R0, q):
        a = math.radians(3 + (112 if c.g == "f" else 110) * q)
        return dict(thigh=unit(np.array([s * (0.05 + 1.0 * math.sin(a)), 0.34 * math.sin(a), -math.cos(a)])), knee=8 + 104 * q, kbend=unit(np.array([0, -1.0 + 0.5 * q, -1.05 * q])),
                    fdir=np.array([s * 0.55 * q, 0.9, -0.35 * q]))
    return fam.leaving(c, fr, k, knee_out, sd)


@x("balance-trainer-star-plank-knee-to-elbow")
def bt_star_knee(c, t, L, row):
    """Side plank with the lower hand on the flat side of the trainer: from a star (top arm up, top leg lifted) the top knee and the top elbow come
    together above the hips, then open again."""
    from .equipment import rx
    from .tpl_x54 import side_plank_x
    hh, k = 0.25, L(0.0, 1.0)

    def arm(D, Hp, c_):
        Rb = D[c.r.bi("spine01")]
        up = Rb @ unit(np.array([-0.05, 0.0, 1.0]))
        dn = Rb @ unit(np.array([-0.42, 0.50, -0.76]))
        md = Rb @ unit(np.array([-0.80, 0.60, 0.10]))                    # past the front of the shoulder
        ua = unit(up * (1 - k) ** 2 + md * 2 * k * (1 - k) + dn * k ** 2)
        return dict(ua=ua, elbow=5 + 118 * k, bend=unit(Rb @ (np.array([0.0, 1.0, 0.0]) * (1 - k) + np.array([0.25, 0.55, 0.80]) * k)), thumb="fwd", curl=0.3 + 0.35 * k)

    def leg(sd, D, lift):
        if sd != "L":
            return None
        R0 = D[c.r.bi("root")]
        a, b, m = np.array([-0.55, 0.0, -1.0]), np.array([-0.55, 0.47, 0.42]), np.array([-0.75, 0.55, -0.35])
        th = unit(a / np.linalg.norm(a) * (1 - k) ** 2 + unit(m) * 2 * k * (1 - k) + unit(b) * k ** 2)
        return dict(thigh=R0 @ th, knee=4 + 118 * k, kbend=R0 @ unit(np.array([0.10 * k, -1.0 + 0.45 * k, -1.0 * k])), fdir=R0 @ unit(Y * 0.6 - Z * 0.8))
    return side_plank_x(c, t, L, hand="hand", hand_h=hh, top_arm=arm, leg_fn=leg, equip=[E("bosu", (0, 0.02, hh), R=rx(180), eid="bosu")])



def _lead(c, fr, sd, k, to=(0.45, 1.0, -0.35)):
    """Hands behind the head: the elbow of side sd leads, it points forward and down to the knee the more the trunk has turned (k)."""
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        Rt = D[c.r.bi("spine01")]
        A = spec["arm"][sd]
        spec["arm"][sd] = dict(A, pole=unit(unit(np.asarray(A["pole"], float)) * (1 - k) + Rt @ unit(np.array([SIDES[sd] * to[0], to[1], to[2]])) * k))
        return spec, eq, ex
    fr.build = build
    return fr


@x("standing-elbow-to-knee-crunch")
def st_elbow_knee(c, t, L, row):
    """Hands behind the head: the knee lifts while the trunk bends and turns so that the opposite elbow comes to it, then the other side."""
    from .tpl_x64 import _two_feet
    sd = row.get("_side", "R")
    s = SIDES[sd]
    k = L(0.0, 1.0)
    fr = _lead(c, _two_feet(c, k, sd, pz=c.pz * 0.985, pel=(3 + 9 * k, 0, 0), spine=(36 * k, 0, s * 46 * k), neck=(6 * k, 0, 0), hold="head"), "L" if sd == "R" else "R", k)

    def knee_up(R0, q):
        a = math.radians(3 + 107 * q)
        return dict(thigh=np.array([-s * 0.26 * q + s * 0.03, math.sin(a), -math.cos(a)]), knee=8 + 100 * q, fdir=np.array([0, 1.0, -0.3]))
    return fam.leaving(c, fr, k, knee_up, sd)


@x("stability-ball-bicycle-crunch")
def ball_bicycle(c, t, L, row):
    """Lower back on the ball, hands beside the head: the shoulders curl up and turn one elbow to the other knee as that leg lifts."""
    from .tpl_x63 import _run
    k = L(0.0, 1.0)
    s = 1.0 if row.get("_side", "R") == "R" else -1.0
    sd = "R" if s > 0 else "L"
    fr = _run("crunch", c, t, L, row, name_en="Stability Ball Crunch", equipment="stability ball ; supine")
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        f0, Rf = fam.planted_ankle(c, spec["leg"][sd], sd)
        spec["spine"] = (-6 + 46 * k, 0, s * 42 * k)
        D, Hp = c.torso(spec)
        hip = c.J(D, Hp, f"upperleg01.{sd}")
        d_ = c.r.dims[sd]
        a = math.radians(100.0)                                             # the thigh a little past upright, across to the other side; the shin level
        th = unit(np.array([-s * 0.16, math.cos(a), math.sin(a)]))
        up = hip + th * d_["T1"] + unit(np.array([s * 0.05, 1.0, 0.04])) * d_["T2"]
        mid = 0.5 * (f0 + up) + np.array([0.0, 0.10, 0.02]) * c.S
        tw = lambda v0, v1: unit(v0 * (1 - k) + v1 * k)
        spec["leg"][sd] = dict(ankle=f0 * (1 - k) ** 2 + mid * 2 * k * (1 - k) + up * k ** 2, fdir=tw(Rf @ Y, unit(np.array([0, 0.45, 0.9]))), fup=tw(Rf @ Z, unit(np.array([0, -0.9, 0.45]))),
                               pole=tw(np.asarray(spec["leg"][sd].get("pole", Rf @ Y), float), np.array([-s * 0.1, -0.25, 1.0])))
        spec["arm"], _, _ = c.hold("head", D, Hp)
        return spec, eq, ex
    fr.build = build
    fr.planted = ["L" if sd == "R" else "R"]
    return _lead(c, fr, "L" if sd == "R" else "R", k)


@x("elbow-to-knee-crunch")
def elbow_knee(c, t, L, row):
    """The right ankle rests across the left knee, the left hand behind the head, the right arm on the floor: the left elbow turns to the right knee."""
    from .tpl_floor import supine_knees
    from .tpl_x63 import _knee
    k = L(0.0, 1.0)
    fr = supine_knees(c, t, L, row, hold="head", spine=(46 * k, 0, 42 * k), neck=(8 * k, 0, 0), feet_d=0.56)
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        hipL = c.J(D, Hp, "upperleg01.L")
        ankL = spec["leg"]["L"]["ball"] + np.array([0, -c.ball_y + 0.0, 0.07])
        kn = _knee(c, hipL, ankL, np.array([0.0, 0.2, 1.0]), "L")
        th = unit(kn - hipL)
        spec["leg"]["R"] = dict(ankle=kn - th * 0.06 * c.S + unit(np.cross(X, th)) * 0.085 * c.S + X * 0.02, fdir=unit(np.array([-1.0, 0.1, 0.35])), fup=unit(np.array([-0.1, -0.7, 0.8])), pole=np.array([1.0, -0.25, 0.75]))
        spec["arm"]["R"] = dict(palm=np.array([0.50 * c.S, fam.shoulder(D, Hp, c, "R")[1] + 0.14, 0.012]), thumb=Y, fing=X + Y * 0.15, pole=np.array([0.2, -0.3, 1.0]), curl=0.1)
        return spec, eq, ex
    fr.build = build
    fr.planted = ["L"]
    return _lead(c, fr, "L", k)


@x("opposite-leg-toe-touch")
def opp_toe_touch(c, t, L, row):
    """Flat on the back, legs straight, arms overhead: the straight right leg rises, the shoulders lift and the left hand comes to the right toes."""
    k = L(0.0, 1.0)
    a = math.radians(2 + (92 if c.g == "f" else 89) * k)
    legs = dict(legs_fk((0.06, 1.0, 0.03), knee=3, kbend=(0, 0, -1), sides="L"), **legs_fk((0.03 - 0.09 * k, math.cos(a), math.sin(a)), knee=4, kbend=(0, 0.2, -1), sides="R"))

    def left(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, "L")
        toe = c.J(D, Hp, "toe3-1.R") + np.array([-0.012, -0.030, 0.010]) * c.S
        v = toe - sh
        n = float(np.linalg.norm(v))
        b = math.pi * (0.5 - 0.5 * math.cos(math.pi * k))
        over = np.array([-0.06, -math.cos(b * 0.5), math.sin(b * 0.5) + 0.06])
        d = unit(over * (1 - k * k) + v / n * k * k)
        return sh + d * (c.Lp * 0.975 * (1 - k * k) + min(n - 0.088 * c.S, c.Lp * 0.985) * k * k)
    turn = lambda D, Hp, c_, sd: unit(np.cross(X, unit(left(D, Hp, c_, sd) - fam.shoulder(D, Hp, c, "L"))) + X * 0.35)
    armL = arm_ik(left, turn, (1, 0.0, 0.2), key="palm", curl=0.12, fing=lambda D, Hp, c_, sd: unit(left(D, Hp, c_, sd) - fam.shoulder(D, Hp, c, "L")), sides="L")
    armR = arm_ik(lambda D, Hp, c_, sd: fam.shoulder(D, Hp, c, "R") + unit(np.array([0.45 + 0.35 * k, -1.0 + 0.7 * k, 0.0])) * c.Lp * 0.95 - Z * (fam.shoulder(D, Hp, c, "R")[2] - 0.02),
                  (1, 0.4, 0), (1, 0.0, 0.4), key="palm", curl=0.1, fing=(0.4, -1, 0), sides="R")
    return supine_legs(c, legs, arms=dict(armR, **armL), spine=(46 * k, 0, 30 * k), neck=(10 * k, 0, 0))


# ================================================================== body saws: the elbows stay where they are, the body moves over them
def elbow_saw(c, y_a, z_a, feet, equip, ye=0.0):
    """A straight body held between the ankles (y_a, z_a: the place and height of the ankle joints) and the elbows, which stay on the floor at ye:
    the shoulders swing round the elbows.  feet: per side a leg, or a function of the torso.  Returns the frame."""
    r = c.r
    an_r, pc = r.joint("foot.R"), r.pc_rest
    ze = SAW_ELBOW[c.g]

    def body(shv):                                     # shv: where the shoulders are in the body at rest
        v0 = (shv - an_r)[[1, 2]]
        bl, l1 = float(np.linalg.norm(v0)), r.dims["R"]["L1"]
        A, E0 = np.array([y_a, z_a]), np.array([ye, ze])
        d = float(np.linalg.norm(E0 - A))
        a = (bl * bl - l1 * l1 + d * d) / (2 * d)
        w = (E0 - A) / d
        P = A + w * a + np.array([-w[1], w[0]]) * math.sqrt(max(bl * bl - a * a, 1e-6))          # (the crossing above the line)
        pitch = math.degrees(math.atan2(v0[1], v0[0]) - math.atan2(P[1] - A[1], P[0] - A[0]))
        return pitch, np.array([0.0, P[0], P[1]]) - body_rot(pitch, 0, 0) @ ((shv - pc) * np.array([0.0, 1.0, 1.0]))

    def arm(sd, sh):
        s = SIDES[sd]
        ua = unit(np.array([sh[0] * 0.95, ye, ze]) - sh)
        fa = unit(np.array([-s * 0.15, 1.0, 0.045]))
        return dict(ua=ua, elbow=math.degrees(math.acos(max(-1.0, min(1.0, float(ua @ fa))))), bend=fa, thumb=Z, curl=0.55, fing=np.array([-s * 0.25, 1, 0.12]), thumb_curl=0.2)
    shv = np.asarray(r.joint("upperarm01.R"), float)
    pitch, pel = body(shv)
    fr = c.stand({}, pz=float(pel[2]), py=float(pel[1]), pel=(pitch, 0, 0), arms={sd: arm(sd, pel + body_rot(pitch, 0, 0) @ ((shv - pc) * np.array([SIDES[sd], 1.0, 1.0]))) for sd in "LR"},
                 balance=None, reach=False, equip=list(equip), planted=())
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        at = shv
        shs = None
        for _ in range(4):                             # the shoulder girdle goes with the arms: until the shoulders are where the elbows want them
            pitch, pel = body(at)
            R = body_rot(pitch, 0, 0)
            spec["pel"], spec["pelvis"] = (pitch, 0, 0), pel
            D, _ = c.torso(spec)
            spec["leg"] = {sd: (feet[sd](D) if callable(feet[sd]) else feet[sd]) for sd in "LR"}
            shs = shs or {sd: pel + R @ ((at - pc) * np.array([SIDES[sd], 1.0, 1.0])) for sd in "LR"}
            spec["arm"] = {sd: arm(sd, shs[sd]) for sd in "LR"}
            _, Hp, _ = r.solve(spec)
            shs = {sd: np.asarray(Hp[r.bi(f"upperarm01.{sd}")], float) for sd in "LR"}
            at = pc + R.T @ (0.5 * (shs["R"] * np.array([1.0, 1.0, 1.0]) + shs["L"] * np.array([-1.0, 1.0, 1.0])) - pel)
        return spec, eq, ex
    fr.build = build
    fr.planted = []
    return fr


SAW_ELBOW = {"m": 0.051, "f": 0.040}                 # how high the elbow joint of a forearm on the floor is


def plank_saw(c, u):
    """Forearm plank on the floor: the feet roll over the toes, the body slides back a hand's breadth and forward again (u 0..1)."""
    fw = 0.2 * c.S
    foot = lambda heel, y: {sd: dict(ball=np.array([SIDES[sd] * fw / 2, y, SOLE]), surf=0.0, yaw=0, heel=heel, pole=np.array([0, -0.2, -1.0])) for sd in "LR"}
    a0 = fam.planted_ankle(c, foot(80.0, 0.0)["R"], "R")[0]
    r = c.r
    bl = float(np.linalg.norm((r.joint("upperarm01.R") - r.joint("foot.R"))[[1, 2]]))
    top = r.dims["R"]["L1"] + SAW_ELBOW[c.g]
    by = 0.028 * c.S - math.sqrt(bl * bl - (top - float(a0[2])) ** 2) - float(a0[1])           # at the start the shoulders are just in front of the elbows
    legs = foot(80.0 - 54.0 * u, by)
    an = fam.planted_ankle(c, legs["R"], "R")[0]
    return elbow_saw(c, float(an[1]), float(an[2]), legs, [MAT(-0.4)])


@x("suspension-bodysaw")
def susp_bodysaw(c, t, L, row):
    """Toes in the suspension cradles about 30 cm off the floor, forearm plank: the forearms push the body back
    and forth (the shoulders move behind the elbows and back over them)."""
    S, u = c.S, L(0.0, 1.0)
    r = c.r
    bl = float(np.linalg.norm((r.joint("upperarm01.R") - r.joint("foot.R"))[[1, 2]]))
    top, za = r.dims["R"]["L1"] + SAW_ELBOW[c.g], 0.36
    y0 = 0.02 * S - math.sqrt(bl * bl - (top - za) ** 2)
    anchor = np.array([0, y0 + 0.02, 2.4])

    def straight(sd):
        def f(D):
            R0 = D[r.bi("root")]
            return dict(thigh=unit(R0 @ np.array([SIDES[sd] * 0.02, 0.0, -1.0])), knee=2, kbend=R0 @ np.array([0, -1, 0]), fdir=np.array([0, -0.25, -1.0]))
        return f
    d = 0.165 * S * u
    fr = elbow_saw(c, y0 - d, za + 2.05 - math.sqrt(2.05 ** 2 - d * d), {sd: straight(sd) for sd in "LR"}, [E("mat", (0, -0.4, 0), eid="mat")])

    def straps(spec, eq, ex):
        def foot(sd):
            return lambda pts, D, Hp, cx: np.asarray(Hp[r.bi(f"foot.{sd}")], float) + np.array([0, -0.04, 0.03])
        return [dict(E("trx_anchor", anchor * np.array([1, 1, 0]), eid="trx", h=2.4), fit=False),
                seg("strapL", anchor, foot("L"), 0.012, "strap"), seg("strapR", anchor, foot("R"), 0.012, "strap")]
    return _with_eq(fr, straps)


# ================================================================== the push-up that turns into a side plank
@x("rotation-push-up")
def rotation_push_up(c, t, L, row):
    """A push-up; at the top the body turns onto one straight arm into a side plank, the feet roll onto their edges and the other arm opens to the
    ceiling, then back down; the next push-up turns the other way (cycle)."""
    r, S = c.r, c.S
    t = t % 1.0
    h, up_sd = (t * 2.0) % 1.0, "L" if t < 0.5 else "R"                  # up_sd: the arm that goes to the ceiling
    wave = lambda a, b: 0.5 - 0.5 * math.cos(2 * math.pi * min(1.0, max(0.0, (h - a) / (b - a))))
    dn = 0.9 * wave(0.0, 0.44)
    ez = lambda a, b: (lambda q: q * q * (3 - 2 * q))(min(1.0, max(0.0, (h - a) / (b - a))))
    k = ez(0.44, 0.66) * (1.0 - ez(0.78, 1.0))                           # a short stop in the side plank
    hw, s, on = c.sw * 1.15, SIDES[up_sd], "R" if up_sd == "L" else "L"
    way = math.pi * k                                                    # the arm sweeps past the front of the chest, nearly straight, up to the ceiling
    d_ = unit(np.array([s * math.sin(way), 0.0, -math.cos(way)]))
    open_ = min(1.0, max(0.0, k - 0.05) / 0.32)                          # the hand leaves the floor and then comes in line with the forearm
    open_ = open_ * open_ * (3 - 2 * open_)

    def arm_up(D, Hp, c_, sd):
        flo = np.array([s * hw / 2, 0.0, 0.004])
        sh = fam.shoulder(D, Hp, c, up_sd)
        w = min(1.0, k / 0.24)
        w = w * w * (3 - 2 * w)
        v = flo - sh
        r0 = float(np.linalg.norm(v))
        return sh + unit(unit(v) * (1 - w) + d_ * w) * (r0 * (1 - w) + c.Lpf * 0.965 * w - 0.05 * math.sin(math.pi * w))
    f_, t_ = fam.hand_between(c, up_sd, (Y, np.array([-s, 0.15, 0.0])), (d_, Y), open_)
    free = arm_ik(arm_up, lambda D, Hp, c_, sd: t_, lambda D, Hp, c_, sd: np.array([s * 0.3, -1.0, 0.3 - 0.5 * k]),
                  curl=0.05 + 0.15 * k, key="palm", sides=up_sd, fing=lambda D, Hp, c_, sd: f_)
    fr = fam.plank(c, down=dn, hand_w=hw, feet_w=0.3 * S, equip=[MAT(-0.4)], neck=(-10, 0, -s * -22.0 * k), hands_on=True)
    if k < 1e-6:
        return fr
    fr.cons = []
    b0 = fr.build
    joint = lambda b: np.asarray(r.joint(b), float)

    def build():
        spec, eq, ex = b0()
        _, Hp0 = c.torso(spec)
        s0 = fam.shoulder(None, Hp0, c, on)
        tw = 72.0 * k * -s                                               # (the side of the free arm goes up)
        q = rot(Y, tw)
        ank, legs = {}, {}
        for sd in "LR":                                                  # the feet roll over from the balls onto their edges where they stand
            l = spec["leg"][sd]
            a0, Rf = fam.planted_ankle(c, l, sd)
            b = np.asarray(l["ball"], float)
            ank[sd] = b + q @ (a0 - b) + Z * 0.040 * S * abs(math.sin(math.radians(tw)))
            legs[sd] = dict(ankle=ank[sd], fdir=q @ Rf @ Y, fup=q @ Rf @ Z, toe=float(l.get("heel", 0.0)) * max(0.0, 1.0 - 1.15 * k))
        A = 0.5 * (ank["L"] + ank["R"])
        va = 0.5 * (joint("foot.L") + joint("foot.R")) - r.pc_rest
        vs = joint(f"upperarm01.{on}") - r.pc_rest
        hand = np.array([-s * hw / 2, 0.0, 0.004])
        r0 = float(np.linalg.norm(s0 - hand))
        w = rot(Z, tw) @ (vs - va)
        n = float(np.linalg.norm(w)) + 0.0045 * S                        # (the knees stay locked)
        p, y, R = float(spec["pel"][0]), 0.0, body_rot(float(spec["pel"][0]), 0, 0) @ rot(Z, tw)
        P = np.array([s0[0] * (1 - k) + hand[0] * 0.80 * k, s0[1], s0[2]])
        for _ in range(12):                                              # the pitch and the turn on the floor with which the body lies between the feet and that shoulder
            d = R.T @ np.array([0.0, 0.0, -1.0]) * np.array([-s, 1.0, 1.0])
            reach = r0 * (1 - k) + (c.Lpf * 0.985 + c.girdle(d)) * k     # the shoulder stands above the hand on a straight arm
            P[2] = hand[2] + math.sqrt(max(reach ** 2 - (P[0] - hand[0]) ** 2 - (P[1] - hand[1]) ** 2, 0.01))
            P[1] = A[1] + math.sqrt(max(n * n - (P[0] - A[0]) ** 2 - (P[2] - A[2]) ** 2, 0.01))
            goal = unit(P - A)
            f = lambda p_, y_: unit(body_rot(p_, 0, y_) @ w) - goal
            e = f(p, y)
            J = np.stack([(f(p + 0.5, y) - e) / 0.5, (f(p, y + 0.5) - e) / 0.5], axis=1)
            dx = np.linalg.lstsq(J, -e, rcond=None)[0]
            p, y = p + float(dx[0]), y + float(dx[1])
            R = body_rot(p, 0, y) @ rot(Z, tw)
            if float(np.abs(dx).max()) < 1e-3:
                break
        spec["pel"], spec["twist"] = (p, 0, y), tw
        spec["pelvis"] = P - body_rot(p, 0, y) @ rot(Z, tw) @ vs
        D, Hp = c.torso(spec)
        front = D[r.bi("root")] @ Y
        for sd in "LR":
            legs[sd]["pole"] = front + np.array([0.0, -0.1, 0.0])
        spec["leg"] = legs
        spec["arm"][up_sd] = free[up_sd](D, Hp, c)
        return spec, eq, ex
    fr.build = build
    fr.planted = []
    return fr
