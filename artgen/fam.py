"""Higher-level body set-ups built on Ctx.stand (the generic builder):
benches, floor lying, planks, hanging, seated machines.  All positions in
metres, character facing +Y, right = +X."""
import math

import numpy as np

from .poses import E, H, seg, frame3, SOLE, PAD_SINK, SKIN_FLOOR, _bar_R, _landmine
from .rig import X, Y, Z, SIDES, unit, orth, rot, body_rot, slerp_rot
from .equipment import PLATE_R, rx, ry, rz

BENCH_H = 0.44


# --------------------------------------------------------------- arm helpers
def arm_fk(v, elbow=10, thumb="fwd", bend=(0, 1, 0), curl=0.3, bone="spine01", world=False, fing=None,
           sides="LR"):
    """FK arms; v/bend/thumb are given for the right arm (x = out) and mirrored
    for the left.  world=True uses world axes instead of the torso frame."""
    def mk(sd):
        def f(D, Hp, c):
            def m(vec):
                vec = np.array(vec, float)
                if world:
                    if sd == "L":
                        vec[0] = -vec[0]
                    return unit(vec)
                return c.arm_dir(D, vec, sd, bone)
            a = dict(ua=m(v), elbow=elbow, bend=m(bend), curl=curl,
                     thumb=thumb if isinstance(thumb, str) else m(thumb))
            if fing is not None:
                a["fing"] = m(fing)
            return a
        return f
    return {sd: mk(sd) for sd in sides}


def hand_between(c, sd, a, b, w):
    """(fingers, thumb) of a hand on its way from a to b (each: fingers, thumb), turned evenly.  w 0..1."""
    A, B = (c.r.hand_axes(np.asarray(q[0], float), np.asarray(q[1], float), sd) for q in (a, b))
    M = slerp_rot(B @ A.T, float(w)) @ A
    return M[:, 0], M[:, 1]


def turning(k, arms):
    """FK arms whose forearms turn from thumbs in front (k 0, the palms face the body) to palms up (k 1)."""
    def mk(f, sd):
        def g(D, Hp, c):
            A = dict(f(D, Hp, c))
            ua = unit(A["ua"])
            n = np.cross(ua, A["bend"])
            fa = rot(n, A["elbow"]) @ ua
            a = math.radians(90.0 * k)
            A["thumb"] = unit(np.cross(n, fa)) * math.cos(a) + D[c.r.bi("spine01")] @ (SIDES[sd] * X) * math.sin(a)
            return A
        return g
    return {sd: mk(f, sd) for sd, f in arms.items()}


_UPPER = {}
_STEP = np.array([0.013, 0.017, 0.011])


def _with_the_shoulders(c, fn, p, D, Hp, sd):
    """1: the hand is told where to be from the shoulders and the chest (it goes with them); 0: from something that stands in the room,
    or from the legs."""
    up = _UPPER.get(c.g)
    if up is None:
        up = _UPPER[c.g] = np.array([n.startswith(("spine", "neck", "head", "clavicle", "shoulder", "upperarm", "lowerarm", "wrist", "breast", "finger", "metacarpal", "jaw", "eye")) for n in c.r.names])
    H2 = np.array(Hp, float, copy=True)
    H2[up] += _STEP
    try:
        q = np.asarray(fn(D, H2, c, sd), float)
    except Exception:
        return 0.0
    m = q - np.asarray(p, float)
    f = float(m @ _STEP) / float(_STEP @ _STEP)
    off = float(np.linalg.norm(m - _STEP * f)) / float(np.linalg.norm(_STEP))
    if f >= 1.5:
        return 0.0
    # a hand on the floor or on a wall stays at that height, or in that plane, whatever the body does: it is not free
    q = float(np.clip((min(m[1] / _STEP[1], m[2] / _STEP[2]) - 0.25) / 0.5, 0.0, 1.0))
    return float(np.clip(f - off, 0.0, 1.0)) * q * q * (3 - 2 * q)


def arm_ik(target_fn, thumb, pole, curl=0.85, key="grip", fing=None, sides="LR", free=None):
    """IK arms; target_fn(D, Hp, c, sd) -> point; thumb/pole: callables or
    vectors in the right-arm convention (x mirrored for the left).
    free=False: the hand stays exactly where it is told to be (something else is drawn from the same point)."""
    def mk(sd):
        s = SIDES[sd]

        def f(D, Hp, c):
            def m(vec):
                if callable(vec):
                    return np.asarray(vec(D, Hp, c, sd), float)
                vec = np.array(vec, float)
                vec[0] *= s
                return vec
            a = {key: target_fn(D, Hp, c, sd), "thumb": m(thumb), "pole": m(pole), "curl": curl}
            if fing is not None:
                a["fing"] = m(fing)
            if key in ("grip", "palm") and free is not False:
                w = _with_the_shoulders(c, target_fn, a[key], D, Hp, sd)
                if w > 0.02:
                    a["free"] = w                      # (a hand that is only held out from the body: Rig._lockout gives it a straight arm)
            return a
        return f
    return {sd: mk(sd) for sd in sides}


def stacked(arms, pul, gap=0.043):
    """Both hands on one handle whose cable (or band) comes from the point `pul`: the grip stands across the line, in both
    fists, the left one above the right one."""
    pul = np.asarray(pul, float)

    def mk(sd):
        def f(D, Hp, c):
            A = {s: arms[s](D, Hp, c) for s in "LR"}
            m = 0.5 * (np.asarray(A["L"]["grip"], float) + np.asarray(A["R"]["grip"], float))
            t = unit(np.asarray(A["R"]["thumb"], float)) if not isinstance(A["R"]["thumb"], str) else np.array([0.0, 0.0, 1.0])
            u = unit(pul - m)
            a = t - u * float(t @ u)
            a = unit(a) if np.linalg.norm(a) > 0.25 else t
            return dict(A[sd], grip=m - a * SIDES[sd] * gap, thumb=a)
        return f
    return {sd: mk(sd) for sd in "LR"}


def elbow_at(c, sh, hand, pole, sd="R"):
    """Where the elbow of an arm is (two bones, hand point at the wrist side of the fist)."""
    dm = c.r.dims[sd]
    a, b = dm["L1"], float(np.linalg.norm(c.r.joint(f"wrist.{sd}") - c.r.joint(f"lowerarm01.{sd}")))
    d = np.asarray(hand, float) - sh
    n = min(max(float(np.linalg.norm(d)), abs(a - b) + 1e-3), a + b - 1e-3)
    u = unit(d)
    al = (a * a - b * b + n * n) / (2 * n)
    p = np.asarray(pole, float) - u * float(np.asarray(pole, float) @ u)
    return sh + u * al + unit(p) * math.sqrt(max(a * a - al * al, 0.0))


def easy_thumb(c, D, Hp, sd, hand, pole, w=1.0):
    """The thumb of a forearm that is not turned: palms face each other (w 1) or, with w 0, the palm of a pulling hand
    (backwards when the arm hangs, forward when it is up); in the frame of the chest, so it holds for any position of the body."""
    s = SIDES[sd]
    R0 = D[c.r.bi("spine01")]
    sh = shoulder(D, Hp, c, sd)
    f = R0.T @ unit(np.asarray(hand, float) - elbow_at(c, sh, hand, pole, sd))
    q = (1 - w) * np.array([0.0, f[2], -f[1]]) + w * np.array([-s, 0.0, 0.0])
    q = q - f * float(q @ f)
    if np.linalg.norm(q) < 1e-3:
        q = np.array([0.0, -0.3, 1.0]) - f * float(np.array([0.0, -0.3, 1.0]) @ f)
    return R0 @ unit(s * np.cross(f, unit(q)))


def hand_on_hip(c, sides="L"):
    """The hand lies on the side of the hip, fingers forward and down, and the elbow points away from the body, however
    the body lies: everything is given in the frame of the pelvis (a pole in world directions sends the elbow of a body
    that lies on its side into the back).  The palm is on the shirt, not under it."""
    def fr(D):
        return D[c.r.bi("root")]

    def g(D, Hp, c_, sd):
        return Hp[c.r.bi("root")] + fr(D) @ (np.array([SIDES[sd] * 0.199, 0.055, 0.075]) * c.S)
    return arm_ik(g, lambda D, Hp, c_, sd: fr(D) @ np.array([0.0, 0.3, 1.0]), lambda D, Hp, c_, sd: fr(D) @ np.array([SIDES[sd], -0.55, 0.0]),
                  key="palm", curl=0.3, fing=lambda D, Hp, c_, sd: fr(D) @ np.array([-SIDES[sd] * 0.2, 0.8, -0.55]), sides=sides)


def under_brow(c):
    """Face down, the hands on top of each other under the forehead, elbows out to the sides (the body lies along +Y)."""
    def tgt(D, Hp, c_, sd):
        f = c.lmk(D, Hp, "forehead")
        return np.array([SIDES[sd] * 0.060, f[1] - 0.004, 0.006 if sd == "L" else 0.030])
    return arm_ik(tgt, (0, -1, 0), (1, 0.1, 0.12), key="palm", curl=0.05, fing=(-1, 0.12, 0))


def hip_crease(c, D, Hp, r, sink=0.022):
    """Where a round thing of radius r (a bar pad, a dumbbell) lies across the hips: on the front of the straight body, and in the
    fold between the belly and the thighs when the hips are bent.  Returns its middle and the way out of the body."""
    R0 = D[c.r.bi("root")]
    th = unit(sum(Hp[c.r.bi(f"lowerleg01.{sd}")] - Hp[c.r.bi(f"upperleg01.{sd}")] for sd in "LR") * np.array([0.0, 1.0, 1.0]))
    n1, n2 = R0 @ Y, unit(np.cross(X, th))
    b = unit(n1 + n2) if float(n1 @ n2) > -0.8 else n1
    ph = math.acos(float(np.clip(n1 @ n2, -1, 1)))
    h = math.cos(min(1.1, 0.5 * ph))
    q = math.degrees(ph) - 20.0                     # the belly and the thighs fill the fold (measured on both athletes)
    fill = (0.0 if q < -8 else (q + 8) ** 2 / 32.0 if q < 8 else q) * (0.0023 if c.g == "f" else 0.0029) * float(np.clip(1.0 - (r - 0.055) / 0.14, 0.4, 1.0))
    return c.lmk(D, Hp, "hip_front") + b * ((r + 0.030 * c.S * (1 - h) / 0.4) / h - sink + fill) + R0 @ Z * 0.012, b


def tf(D, c, vec, bone="spine01", sd="R"):
    """torso-frame vector (right-arm convention) -> world."""
    v = np.array(vec, float)
    if sd == "L":
        v[0] = -v[0]
    return D[c.r.bi(bone)] @ v


def shoulder(D, Hp, c, sd):
    return c.J(D, Hp, f"upperarm01.{sd}")


def within(c, base, off, k=0.85):
    """base + off, the offset shortened to at most k arm lengths."""
    off = np.asarray(off, float)
    n = np.linalg.norm(off)
    lim = c.Lpf * k
    return base + (off * lim / n if n > lim else off)


def out_front(c, D, Hp, drop=0.12, x=0.03, k=0.975, bone="spine01"):
    """Middle point between two hands that hold one thing straight out in front of the chest, so far that both arms are straight
    (drop: below the shoulders, x: each hand from the middle)."""
    Rt = D[c.r.bi(bone)]
    a, b = shoulder(D, Hp, c, "L"), shoulder(D, Hp, c, "R")
    m = 0.5 * (a + b)
    w = 0.5 * float(np.linalg.norm(b - a)) - x
    return m + Rt @ Y * math.sqrt(max((c.Lh * k) ** 2 - drop ** 2 - w ** 2, 0.04)) - Rt @ Z * drop


def floor_palm(c, D, Hp, sd, x, y, z=0.004, k=0.97):
    """Palm point on a surface at height z near (x, y), pulled toward the
    shoulder just enough to stay within the arm's reach."""
    sh = shoulder(D, Hp, c, sd)
    p = np.array([x, y, z], float)
    R = c.Lpf * k
    if np.linalg.norm(p - sh) <= R:
        return p
    h = sh[2] - z
    v = p[:2] - sh[:2]
    nv = np.linalg.norm(v)
    if h >= R or nv < 1e-6:
        return np.array([sh[0], sh[1], z])
    v = v / nv * math.sqrt(R * R - h * h)
    return np.array([sh[0] + v[0], sh[1] + v[1], z])


def on_limb(p, axis, out, r, sd, fingers, lean=0.0, **kw):
    """A flat hand on a round limb: p on its middle line, `out` the side the hand lies on (turned round the limb by `lean` degrees
    towards the hand's own side), r the thickness there."""
    ax = unit(np.asarray(axis, float))
    o = np.asarray(out, float)
    o = unit(o - ax * float(o @ ax))
    if lean:
        x = np.cross(ax, o)
        x = x if x[0] * SIDES[sd] > 0 else -x
        o = o * math.cos(math.radians(lean)) + x * math.sin(math.radians(lean))
    tb, fg = lay(o, np.asarray(fingers, float), sd)
    return dict(palm=np.asarray(p, float) + o * r, thumb=tb, fing=fg, **kw)


def dome_palm(x, y, sd, cy=0.0, f=(0.0, 1.0, 0.0)):
    """A flat hand on the dome of a balance trainer whose middle is at (0, cy): where the palm lies, thumb and fingers."""
    q = np.array([x, y - cy]) / 0.32
    z = 0.03 + 0.192 * math.sqrt(max(0.05, 1.0 - float(q @ q)))
    n = np.array([q[0] / 0.32, q[1] / 0.32, (z - 0.03) / 0.192 ** 2])
    tb, fg = lay(n, np.asarray(f, float), sd)
    return np.array([x, y, z]) + unit(n) * 0.004, tb, fg


def hand_length(c, sd="R"):
    """From the middle of the palm to the tips of straight fingers."""
    ch = c.__dict__.setdefault("_hand_len", {})
    if sd not in ch:
        hr, v = c.r.hand_rest[sd], np.asarray(c.r.verts)
        w = c.r.joint(f"wrist.{sd}")
        q = (v - w) @ hr["F"]
        near = np.linalg.norm(v - w, axis=1) < 0.30
        ch[sd] = float((q[near, 0]).max() - hr["palm"] @ hr["F"][:, 0])
    return ch[sd]


def lay(n, f, sd):
    """(thumb, fingers) of a flat hand on a surface whose outside is n, the fingers along f."""
    n = unit(np.asarray(n, float))
    f = np.asarray(f, float)
    f = unit(f - n * float(f @ n))
    return SIDES[sd] * np.cross(n, f), f


def tented(c, x, y, to=(0.12, -0.42), sides="LR", z=0.002, curl=0.10, pole=(0.55, -1.0, 0.1)):
    """Fingertips on the floor at (x, y) (right side; mirrored for the left): the hand stands on them, a little inclined towards
    `to`.  So somebody who sits tall reaches the floor."""
    def mk(sd):
        s = SIDES[sd]

        def f(D, Hp, c_):
            q = np.array([x * s, y, z]) if not callable(x) else np.asarray(x(D, Hp, c, sd), float)
            fg = unit(np.array([to[0] * s, to[1], -0.88]))
            th = np.array([-0.55 * s, 0.85, 0.0])
            th = unit(th - fg * float(th @ fg))
            return dict(palm=q - fg * (hand_length(c, sd) * (1 - 0.12 * curl) - 0.004), thumb=th, fing=fg, pole=np.array([pole[0] * s, pole[1], pole[2]]), curl=curl)
        return f
    return {sd: mk(sd) for sd in sides}


def lean_on_hands(c, z0=0.105, back=0.10, spine=0.0):
    """How far (degrees) somebody who sits on the floor leans back until the palms of straight arms lie on it, `back` behind the
    shoulders.  Returns (lean, where the shoulders are then: y seen from the hips)."""
    v = c.r.joint("upperarm01.R") - c.r.pc_rest
    d = math.hypot(float(v[1]), float(v[2]))
    top = math.sqrt((c.Lpf * 0.985 + 0.012) ** 2 - back ** 2) + 0.004
    a = math.degrees(math.acos(max(-1.0, min(1.0, (top - z0) / d)))) - 0.45 * spine
    return a, -d * math.sin(math.radians(a + 0.45 * spine))


def trailing(L, point=60.0):
    """An FK leg whose foot simply follows its shin, the toes pointed by `point` degrees: it never turns about the ankle."""
    u = unit(np.asarray(L["thigh"], float))
    b = np.asarray(L["kbend"], float)
    b = unit(b - u * float(b @ u))
    a, p = math.radians(L.get("knee", 0.0)), math.radians(point)
    q, f = u * math.cos(a) + b * math.sin(a), u * math.sin(a) - b * math.cos(a)      # the shin, and the way its front looks
    return dict(L, fdir=f * math.cos(p) + q * math.sin(p), fup=f * math.sin(p) - q * math.cos(p))


def loop_spline(K, t):
    """A smooth closed way through the points K = [(t, xyz), ...] with 0 <= t < 1."""
    n, t = len(K), t % 1.0
    T = [k[0] for k in K]
    P = [np.asarray(k[1], float) for k in K]
    i = max(j for j in range(n) if T[j] <= t)
    at = lambda j: (T[j % n] + j // n, P[j % n])
    (ta, a), (t0, p0), (t1, p1), (tb, b) = at(i - 1), at(i), at(i + 1), at(i + 2)
    h = t1 - t0
    m0, m1 = (p1 - a) / (t1 - ta) * h, (b - p0) / (tb - t0) * h
    u = (t - t0) / h
    return (2 * u ** 3 - 3 * u ** 2 + 1) * p0 + (u ** 3 - 2 * u ** 2 + u) * m0 + (-2 * u ** 3 + 3 * u ** 2) * p1 + (u ** 3 - u ** 2) * m1


def reach_by(c, body, target, lo, hi, sides="LR", k=0.985):
    """The smallest a in lo..hi (a lean, a fold, a height) with which straight arms reach their places: body(a) is the spec of the
    trunk, target(D, Hp, side) where the palm goes."""
    def short(a):
        D, Hp = c.torso(body(a))
        R, e = D[c.r.bi("spine01")], []
        for sd in sides:
            d = np.asarray(target(D, Hp, sd), float) - shoulder(D, Hp, c, sd)
            e.append(float(np.linalg.norm(d)) - c.straight(R, k, d if sd == "R" else d * np.array([-1.0, 1.0, 1.0])))
        return max(e)
    if short(lo) <= 0:
        return lo
    if short(hi) > 0:
        return hi
    for _ in range(14):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if short(m) > 0 else (lo, m)
    return hi


def palm_stays(arms, most=114.0, **kw):
    """Hands that stay as they lie on the floor: the wrist bends up to `most` degrees before the hand would turn on the floor.
    swing=0: the elbows stay where they are asked to be as well."""
    return {sd: (lambda f: lambda D, Hp, c: dict(f(D, Hp, c), wrist_max=most, **kw))(f) for sd, f in arms.items()}


def long(c, D, v, k=0.985, key="grip"):
    """How far a hand is from its shoulder, as the drawing knows it, on a straight arm that points along v in the room: the shoulder girdle goes with
    the arm (forward, up), so it is a little more than the arm itself.  key: "grip" a fist, "palm" an open hand in line with the arm, "flat" a palm on
    the floor under the arm."""
    v = np.asarray(v, float)
    return (c.Lh if key == "grip" else c.Lp if key == "palm" else c.Lpf) * k + c.girdle(D[c.r.bi("spine01")].T @ (v / max(float(np.linalg.norm(v)), 1e-9)))


def arm_share(p, c, sd="L"):
    """How long an arm of a solved pose is: shoulder to wrist as a share of the straight arm (0.985: the elbow at about 160 degrees)."""
    b = c.r.bi
    return float(np.linalg.norm(p.Hp[b(f"wrist.{sd}")] - p.Hp[b(f"upperarm01.{sd}")])) / c.arm


def tune(c, key, make, lo, hi, target=0.985, measure=None, n=16):
    """The number x between lo and hi with which the pose of make(x) has the wanted measure (it grows with x), found by solving the pose a
    few times; kept for the same key.  What the solver remembers of the move it is in the middle of is put aside meanwhile, so that the number
    does not depend on where it is asked for."""
    cache = c.__dict__.setdefault("_tuned", {})
    ck = (c.g,) + tuple(sorted((k, repr(v)) for k, v in c.said.items())) + tuple(key)
    if ck in cache:
        return cache[ck]
    r = c.r
    MR = ("_twist", "_swing", "_laid", "_phase_el", "_held_el", "_phase_lim", "_force_el", "_force_hand", "_force_foot", "_force_lay", "_last", "sec_offsets")
    MC = ("_cache", "adj", "_settle_w", "_hold_spec")
    kr, kc = {k: r.__dict__[k] for k in MR if k in r.__dict__}, {k: c.__dict__[k] for k in MC if k in c.__dict__}
    measure = measure or (lambda p: arm_share(p, c))

    def f(x):
        for k in MR:
            r.__dict__.pop(k, None)
        r.sec_offsets = None
        c._cache = {}
        c.adj = np.zeros(3)
        return measure(c.run(make(x))) - target
    try:
        a, b = lo, hi
        fa, fb = f(a), f(b)
        if fa >= 0:
            x = a
        elif fb <= 0:
            x = b
        else:
            for i in range(n):
                x = a - fa * (b - a) / (fb - fa) if i % 3 < 2 else 0.5 * (a + b)
                x = min(max(x, a + 0.02 * (b - a)), b - 0.02 * (b - a))
                v = f(x)
                if abs(v) < 2e-4:
                    break
                if v < 0:
                    a, fa = x, v
                else:
                    b, fb = x, v
    finally:
        for k in MR:
            r.__dict__.pop(k, None)
        for k in MC:
            c.__dict__.pop(k, None)
        r.__dict__.update(kr)
        c.__dict__.update(kc)
    cache[ck] = float(x)
    return cache[ck]


def sh_mid(D, Hp, c):
    return 0.5 * (c.J(D, Hp, "upperarm01.L") + c.J(D, Hp, "upperarm01.R"))


# -------------------------------------------------------------------- legs
def legs_fk(thigh, knee, kbend=(0, -1, 0), fdir=None, fup=None, world=True, sides="LR", toe=0.0):
    """FK legs, thigh/kbend in the right-leg convention (x mirrored)."""
    out = {}
    for sd in sides:
        s = SIDES[sd]
        th = np.array(thigh, float); th[0] *= s
        kb = np.array(kbend, float); kb[0] *= s
        L = dict(thigh=th, knee=knee, kbend=kb, toe=toe)
        if fdir is not None:
            fd = np.array(fdir, float); fd[0] *= s
            L["fdir"] = fd
        if fup is not None:
            fu = np.array(fup, float); fu[0] *= s
            L["fup"] = fu
        out[sd] = L
    return out


def legs_rel(c, D, legs):
    """Map FK leg vectors given in the pelvis frame to world."""
    R0 = D[c.r.bi("root")]
    out = {}
    for sd, L in legs.items():
        L = dict(L)
        for k in ("thigh", "kbend", "fdir", "fup"):
            if k in L:
                L[k] = R0 @ L[k]
        out[sd] = L
    return out


# ------------------------------------------------------------- holds (IK)
def press_bar(c, press, kind="bench", gw=None, plates=1, bar="barbell", grip="pro", lockz=None):
    """Barbell pressed from the chest (or front rack) to lockout along the
    torso front ('bench') or up ('oh').  press 0 = bottom, 1 = lockout."""
    gw = c.sw * 1.55 if gw is None else gw

    def center(D, Hp):
        Rt = D[c.r.bi("spine01")]
        if kind == "bench":
            bot = c.lmk(D, Hp, "chest")
            if gw < 1.3 * c.sw:                      # elbows tucked: the bar meets the lower chest
                bot = bot - Rt @ Z * 0.075 * c.S
            dirv = Rt @ Y
        else:
            bot = c.lmk(D, Hp, "front_rack") + Rt @ Y * 0.035 + Rt @ Z * 0.068 * c.S
            dirv = Rt @ Z
        mid = sh_mid(D, Hp, c)
        h = c.out(max(gw / 2 - c.sw / 2, 0), (0, 1, 0) if kind == "bench" else None)
        top = mid + dirv * h
        if kind == "oh":
            top = top - Rt @ Y * 0.03
        return bot * (1 - press) + top * press, Rt

    def tgt(D, Hp, c_, sd):
        p, Rt = center(D, Hp)
        return p + Rt @ X * SIDES[sd] * gw / 2

    def thumb(D, Hp, c_, sd):
        Rt = D[c.r.bi("spine01")]
        return -SIDES[sd] * (Rt @ X) * (1 if grip == "pro" else -1)

    def pole(D, Hp, c_, sd):
        Rt = D[c.r.bi("spine01")]
        s = SIDES[sd]
        if kind == "bench":
            if grip != "pro":                        # palms towards the head: the elbows stay by the ribs
                return -(Rt @ Y) * 0.8 + Rt @ X * s * (0.15 if c.g == "m" else 0.42) - Rt @ Z * 0.9
            return -(Rt @ Y) * 0.8 + Rt @ X * s * 0.7 - Rt @ Z * 0.25
        return -(Rt @ Z) * 0.7 + Rt @ Y * 0.5 + Rt @ X * s * 0.45

    def fing(D, Hp, c_, sd):
        Rt = D[c.r.bi("spine01")]
        return Rt @ Y if kind == "bench" else Rt @ Z

    arms = arm_ik(tgt, thumb, pole, curl=0.85, fing=fing)
    eq = [H(bar, "C", "bar", eid="bar", plates=plates)]
    return arms, eq


def press_db(c, press, kind="bench", w0=None, w1=None, thumb_mode="pro", rot_end=None, tucked=False):
    """Dumbbells pressed from beside the chest/shoulders to lockout."""
    w0 = c.sw * 1.45 if w0 is None else w0
    w1 = c.sw * 0.95 if w1 is None else w1

    def tgt(D, Hp, c_, sd):
        Rt = D[c.r.bi("spine01")]
        s = SIDES[sd]
        mid = sh_mid(D, Hp, c)
        if kind == "bench":
            bot = c.lmk(D, Hp, "chest") + Rt @ Y * 0.03 - Rt @ Z * (0.075 if tucked else 0.045) * c.S
            dirv = Rt @ Y
        else:
            bot = c.lmk(D, Hp, "front_rack") + Rt @ Z * 0.14 * c.S          # beside the ears, elbows under the hands
            dirv = Rt @ Z
        w = w0 * (1 - press) + w1 * press
        h = c.out(max(w / 2 - c.sw / 2, 0), (0, 1, 0) if kind == "bench" else None)
        top = mid + dirv * h
        p = bot * (1 - press) + top * press
        return p + Rt @ X * s * (w / 2) - (Rt @ X * s) @ (p - mid) * 0 * Rt @ X

    def thumb(D, Hp, c_, sd):
        Rt = D[c.r.bi("spine01")]
        s = SIDES[sd]
        pro = -s * (Rt @ X)
        head = Rt @ Z if kind == "bench" else Rt @ Y
        if thumb_mode == "neutral":
            return head
        if thumb_mode == "arnold":                    # palms toward the face, then each other, then forward: the thumbs go round past the shoulders
            a = math.pi * press
            return unit(Rt @ (X * s * math.cos(a) - Y * math.sin(a)))
        return pro

    def pole(D, Hp, c_, sd):
        Rt = D[c.r.bi("spine01")]
        s = SIDES[sd]
        if kind == "bench":                          # the elbows point down and out, about 50 degrees from the trunk (tucked: along the ribs)
            return -(Rt @ Y) * 0.8 + Rt @ X * s * (0.22 if tucked else 0.72) - Rt @ Z * (0.9 if tucked else 0.60)
        if thumb_mode == "arnold":                    # the elbows start in front of the ribs and open to the sides
            q = min(1.0, press * 1.6)
            q = q * q * (3 - 2 * q)
            return -(Rt @ Z) * 0.8 + Rt @ X * s * (0.12 + 0.48 * q) + Rt @ Y * (0.95 - 0.80 * q)
        return -(Rt @ Z) * 0.8 + Rt @ X * s * 0.6 + Rt @ Y * 0.15

    arms = arm_ik(tgt, thumb, pole, curl=0.85)
    eq = [H("dumbbell", "L"), H("dumbbell", "R")]
    return arms, eq


def over_elbows(c, arms, low):
    """A press lying on the floor stops when the upper arms lie on it: the hands stay above the elbows, no lower than the forearms are
    long.  low: 1 at the bottom of the press."""
    dm = c.r.dims["R"]
    zf = 0.050 * c.S + (c.Lh - dm["L1"]) * 0.985

    def wrap(f):
        def g(D, Hp, c_):
            a = dict(f(D, Hp, c_)) if callable(f) else dict(f)
            if "grip" not in a:
                return a
            p = np.asarray(a["grip"], float) - D[c.r.bi("spine01")] @ Z * 0.085 * c.S * low
            p[2] = 0.5 * (p[2] + zf + math.sqrt((p[2] - zf) ** 2 + 0.03 ** 2))
            return dict(a, grip=p)
        return g
    return {sd: wrap(f) for sd, f in arms.items()}


def row_bar(c, pull, gw=None, kind="barbell", grip="pro", touch="belly"):
    """Barbell from hanging (gravity) to touching the torso."""
    gw = c.sw * 1.3 if gw is None else gw

    def center(D, Hp):
        Rt = D[c.r.bi("spine01")]
        mid = sh_mid(D, Hp, c)
        hang = mid - Z * c.out(max(gw / 2 - c.sw / 2, 0), Rt.T @ -Z)
        lm = "hip_front" if touch == "belly" else "chest"
        top = c.lmk(D, Hp, lm) - Z * 0.02
        if touch == "belly":
            top = top + (c.lmk(D, Hp, "chest") - top) * 0.45
        return hang * (1 - pull) + top * pull

    def tgt(D, Hp, c_, sd):
        return center(D, Hp) + X * SIDES[sd] * gw / 2

    arms = arm_ik(tgt, lambda D, Hp, c_, sd: -SIDES[sd] * X * (1 if grip == "pro" else -1),
                  lambda D, Hp, c_, sd: Z * 0.8 - (D[c.r.bi("spine01")] @ Z) * 0.6 + X * SIDES[sd] * 0.25,
                  curl=0.85, fing=lambda D, Hp, c_, sd: -Z)
    return arms, [H(kind, "C", "bar", eid="bar")]


def row_db(c, pull, sides="LR", spread=0.0, thumb="neutral", elbow_out=0.15, bell="dumbbell"):
    """Dumbbell(s) from hanging to beside the ribs."""
    def tgt(D, Hp, c_, sd):
        s = SIDES[sd]
        Rt = D[c.r.bi("spine01")]
        sh = shoulder(D, Hp, c, sd)
        hang = sh - Z * c.out(abs(spread), Rt.T @ -Z) + X * s * spread
        top = c.bp(D, Hp, "spine02", np.array([s * (0.185 if bell == "kettlebell" or thumb != "neutral" else 0.14) * c.S, c.r.joint("spine02")[1] + 0.06, c.z_nip - (0.18 if c.said.get("trunk") else 0.08)]))
        top = top - Z * 0.03
        return hang * (1 - pull) + top * pull

    def th(D, Hp, c_, sd):
        Rt = D[c.r.bi("spine01")]
        if thumb == "neutral":
            return Rt @ Z * 0.2 + Y * 1.0
        return -SIDES[sd] * X

    arms = arm_ik(tgt, th, lambda D, Hp, c_, sd: Z + X * SIDES[sd] * elbow_out - Y * 0.3, curl=0.85,
                  fing=lambda D, Hp, c_, sd: -Z, sides=sides)
    return arms, [H("dumbbell", sd) for sd in sides]


# ------------------------------------------------------------------ benches
def bench_eq(kind="flat", y=0.0, angle=0.0):
    if kind == "flat":
        return E("bench", (0, y, 0), eid="bench")
    if kind == "incline":
        return E("bench", (0, y, 0), eid="bench", incline=angle)
    if kind == "decline":
        return E("bench", (0, y, 0), eid="bench", decline=angle)
    return None


def shin_rest(c):
    """The cushion of an assistance machine: level under the shins of somebody who kneels on it, and it goes up and down with them."""
    k = c.r.joint("lowerleg01.R")
    return dict(kind="knee_pad", M=np.eye(4), id="kpad", shape={}, bone="lowerleg01.R", bone_level=True,
                bone_pt=k * np.array([0, 1, 1]) + np.array([0, 0.050 * c.S, -0.12 * c.S]))


def foot_of(thigh, kbend, knee, point=20.0):
    """How the foot of a bent leg stands to its own shin: ankle about square, toes `point` degrees down.  A fixed direction in the room would run
    through the line of the shin on the way and turn the foot over.  -> fdir, fup."""
    th = unit(np.asarray(thigh, float))
    b = np.asarray(kbend, float)
    b = unit(b - th * float(b @ th))
    a, p = math.radians(knee), math.radians(point)
    s, n = th * math.cos(a) + b * math.sin(a), th * math.sin(a) - b * math.cos(a)      # the shin, and what its front looks at
    return dict(fdir=unit(n * math.cos(p) + s * math.sin(p)), fup=unit(-s * math.cos(p) + n * math.sin(p)))


def sole_on(c, sd, spot, n, f, turn=0.0):
    """The foot flat on a plate: `spot` = where the ball of the foot stands on the surface, n = the way off the surface, f = the way of the
    toes along it; turn = toes out (degrees).  -> the leg entries ankle, fdir, fup."""
    n = unit(np.asarray(n, float))
    f = np.asarray(f, float)
    f = unit(f - n * float(f @ n))
    if turn:
        f = rot(n, -turn * SIDES[sd]) @ f
    q = c.r.foot_rest[sd]
    return dict(ankle=np.asarray(spot, float) - f * float(q["ball"][1] - q["ankle"][1]) + n * float(q["ankle"][2] + 0.003), fdir=f, fup=n)


def shin_pads(angle, by=0.0, length=1.2):
    """What holds the feet on a decline bench: a roller over each shin just above the foot, on an axle that an arm carries from the high end of
    the bench."""
    from .poses import seg

    def mid(D, Hp, cx, sd):
        a, k, h = (np.asarray(cx.J(D, Hp, f"{j}.{sd}"), float) for j in ("foot", "lowerleg01", "upperleg01"))
        u = unit((k - a) * [0, 1, 1])
        n = (h - k) * [0, 1, 1]
        n = -unit(n - u * float(n @ u))
        return a + u * 0.070 * cx.S + n * (0.036 * cx.S + 0.043)
    end = lambda sd, o: (lambda pts, D, Hp, cx: mid(D, Hp, cx, sd) + X * SIDES[sd] * o)
    high = np.array([0, by, 0.44]) + rx(angle) @ np.array([0, length / 2 + 0.02, -0.085])
    return [seg("shinL", end("L", -0.075), end("L", 0.085), 0.043, "pad"), seg("shinR", end("R", -0.075), end("R", 0.085), 0.043, "pad"),
            seg("shinaxle", end("L", 0.095), end("R", 0.095), 0.013, "frame"),
            seg("shinarm", lambda pts, D, Hp, cx: (mid(D, Hp, cx, "L") + mid(D, Hp, cx, "R")) * 0.5, high, 0.021, "frame")]


def supine_on_bench(c, kind="flat", angle=0.0, arms=None, hold_eq=(), legs="floor", extra_eq=(),
                    spine=(0, 0, 0), neck=(0, 0, 0), by=0.0, pel_extra=0.0, feet_y=None):
    """Lying on a bench (head toward -Y).  Flat / incline (back pad raised
    by `angle`) / decline (head down by `angle`) / floor (no bench)."""
    if kind == "flat":
        pitch = -90 + pel_extra
        sup = [("plane", np.array([0, by, BENCH_H]), Z, X, 0.14, Y, 0.6, PAD_SINK)]
        pz = BENCH_H + 0.11
        py = by + 0.22
    elif kind == "incline":
        pitch = -(90 - angle) + pel_extra
        Rb = rx(-angle)
        piv = np.array([0, by - 0.02, BENCH_H])
        n = Rb @ Z
        sup = [("plane", piv + Rb @ np.array([0, -0.4, 0]), n, X, 0.14, Rb @ Y, 0.42, PAD_SINK),
               ("plane", np.array([0, by + 0.17, BENCH_H]), Z, X, 0.15, Y, 0.17, PAD_SINK)]
        pz = BENCH_H + 0.12
        py = by + 0.1
    elif kind == "decline":
        pitch = -90 - angle + pel_extra
        Rb = rx(angle)
        sup = [("plane", np.array([0, by, BENCH_H]), Rb @ Z, X, 0.14, Rb @ Y, 0.6, PAD_SINK)]
        pz = BENCH_H + 0.11 + 0.15
        py = by + 0.32
    else:  # floor
        pitch = -90 + pel_extra
        sup = [("floor", SKIN_FLOOR)]
        pz = 0.12
        py = by + 0.15
    if legs == "floor":
        fy = (py + 0.5 * c.S ** 2) if feet_y is None else feet_y
        if kind == "incline":
            fy = py + 0.62 * c.S ** 2 if feet_y is None else feet_y
        lg = {sd: dict(ball=np.array([SIDES[sd] * 0.27 * c.S, fy, SOLE]), yaw=18, heel=0,
                       pole=np.array([SIDES[sd] * 0.3, 0.6, 1.0])) for sd in "LR"}
        if kind == "floor":
            lg = {sd: dict(ball=np.array([SIDES[sd] * 0.16 * c.S, py + 0.62 * c.S, SOLE]), yaw=8, heel=0,
                           pole=np.array([SIDES[sd] * 0.1, 0.2, 1.0])) for sd in "LR"}
    elif legs == "decline":
        lg = {sd: dict(thigh=np.array([SIDES[sd] * 0.12, 0.75, 0.65]), knee=95, kbend=np.array([0, -0.3, -1]))
              for sd in "LR"}
    else:  # tucked up on the bench
        lg = {sd: dict(thigh=np.array([SIDES[sd] * 0.1, 0.35, 0.95]), knee=85, kbend=np.array([0, 1, -0.4]))
              for sd in "LR"}
    eqs = [bench_eq(kind, by, angle)] if kind != "floor" else []
    eqs += list(hold_eq) + list(extra_eq) + (shin_pads(angle, by) if legs == "decline" else [])
    return c.stand(lg, pz=pz, py=py, pel=(pitch, 0, 0), spine=spine, neck=neck, arms=arms, balance=None,
                   equip=eqs, reach=False, settle=sup, planted=("L", "R") if legs == "floor" else ())


# -------------------------------------------------------------------- plank
def plank(c, down=0.0, hand_w=None, hand_y=0.0, hands_h=0.0, feet_h=0.0, feet_w=None, knees=False,
          elbows=False, legs_over=None, arms_over=None, equip=(), hands_on=None, spine=(0, 0, 0),
          hip_raise=0.0, foot_heel=72.0, top_down=0.0, neck=(0, 0, 0), fingers="fwd", _up=None, lock=True, behind=0.0):
    """Prone plank / push-up: hands (palms) at hand_y on a surface of height
    hands_h, toes on a surface of height feet_h; the body stays a straight
    line pivoting about the toes (or knees).  down: 0 = arms straight,
    1 = chest just above the hands.  behind: at the top the shoulders are so far behind the hands (m).  lock: the knees locked; 0 = as straight as in standing, less = a little soft (for legs that set off from here)."""
    hand_w = c.sw * 1.15 if hand_w is None else hand_w
    feet_w = 0.2 * c.S if feet_w is None else feet_w
    if elbows:
        _up = 0.0
    if _up is None:                     # the shoulders are as high as straight arms (and the bend of the trunk) want it
        q = lambda v: tuple(round(float(x), 3) for x in v)
        _up = tune(c, ("plank",) + q((hand_w, hand_y, hands_h, feet_h, feet_w, foot_heel, hip_raise, behind)) + (knees, bool(hands_on), fingers) + q(spine),
                   lambda x: plank(c, down=0.0, hand_w=hand_w, hand_y=hand_y, hands_h=hands_h, feet_h=feet_h, feet_w=feet_w, knees=knees, hands_on=hands_on, spine=spine,
                                   hip_raise=hip_raise, foot_heel=foot_heel, top_down=top_down, neck=neck, fingers=fingers, _up=x, behind=behind), -0.03, 0.16)
    r = c.r
    sh_r = r.joint("upperarm01.R")
    an_r = r.joint("foot.R")
    kn_r = r.joint("lowerleg01.R")
    pc = r.pc_rest

    def shoulder_h(dn):
        if elbows:
            return hands_h + c.r.dims["R"]["L1"] + 0.09
        top = hands_h + c.straight() * math.sqrt(max(1 - ((hand_w - c.sw) / 2 / c.Lpf) ** 2 - (behind / c.Lpf) ** 2, 0.5)) + _up
        bottom = hands_h + 0.235 * c.S
        return top * (1 - dn) + bottom * dn

    piv_rest = kn_r if knees else an_r
    blen = np.linalg.norm((sh_r - piv_rest)[[1, 2]])
    if knees:
        piv_z = feet_h + 0.055
    else:                               # the ankle of a foot on its toes: the legs and the trunk are one straight line from it
        heel = math.radians(foot_heel)
        toe0 = dict(ball=np.array([0.5 * feet_w, 0.0, feet_h + SOLE]), surf=feet_h, yaw=0, heel=foot_heel)
        ank0 = planted_ankle(c, toe0, "R")[0]
        piv_z = float(ank0[2])
    # pivot fixed from the top pose
    s_top = shoulder_h(top_down)
    sy = hand_y + (0.02 if not elbows else 0.0) - behind
    py_piv = sy - math.sqrt(max(blen ** 2 - (s_top - piv_z) ** 2, 0.01))

    def solve_body(dn):
        sz = shoulder_h(dn)
        dz = sz - piv_z
        dy = math.sqrt(max(blen ** 2 - dz ** 2, 0.01))
        S = np.array([0.0, py_piv + dy, sz])
        v0 = (sh_r - piv_rest)[[1, 2]]
        a0 = math.atan2(v0[1], v0[0])
        a1 = math.atan2(dz, dy)
        pitch = math.degrees(a0 - a1)
        R = body_rot(pitch, 0, 0)
        pel = S - R @ (sh_r - pc)
        return pel, pitch

    pel, pitch = solve_body(down)
    if hip_raise:                       # the hips rise, the shoulders stay over the hands: the trunk turns about the shoulders
        S = np.array([0.0, py_piv + math.sqrt(max(blen ** 2 - (shoulder_h(down) - piv_z) ** 2, 0.01)), shoulder_h(down)])
        v = pel - S
        r0, z0 = float(np.linalg.norm(v[1:])), float(v[2])
        a0 = math.asin(max(-1.0, min(1.0, z0 / r0)))
        a1 = math.asin(max(-1.0, min(0.95, (z0 + hip_raise) / r0)))
        pel = S + np.array([0.0, -r0 * math.cos(a1), r0 * math.sin(a1)])
        pitch += math.degrees(a1 - a0)
    # hands
    def hand_tgt(D, Hp, c_, sd):
        return np.array([SIDES[sd] * hand_w / 2, hand_y, hands_h + 0.004])

    if elbows:
        arms = {}
        for sd in "LR":
            s = SIDES[sd]

            def f(D, Hp, c_, sd=sd, s=s):
                sh = shoulder(D, Hp, c, sd)
                el = np.array([sh[0] * 0.95, hand_y, hands_h + 0.05])
                ua = unit(el - sh)
                fa = unit(np.array([-s * 0.15, 1.0, 0.045]))                 # the forearm lies on the floor wherever the shoulder is (the fist is thicker than the elbow)
                return dict(ua=ua, elbow=math.degrees(math.acos(max(-1.0, min(1.0, float(ua @ fa))))), bend=fa, thumb=Z, curl=0.55,
                            fing=np.array([-s * 0.25, 1, 0.12]), thumb_curl=0.2)
            arms[sd] = f
    else:
        fing_v = (0, 1, 0) if fingers == "fwd" else (-0.6, 0.6, 0)
        arms = palm_stays(arm_ik(hand_tgt, (-1, 0.15, 0), (c.said.get("flare", 0.25), -1.0, 0.25), curl=0.05, key="palm", fing=fing_v), 110.0)
    if arms_over:
        arms.update(arms_over)
    lg = {}
    for sd in "LR":
        s = SIDES[sd]
        if knees:
            lg[sd] = dict(thigh=None, knee=None)
        else:
            ball_y = py_piv - float(ank0[1]) - 0.0045 * float(lock) * c.S          # (the knees locked, a little straighter than in standing)
            lg[sd] = dict(ball=np.array([s * feet_w / 2, ball_y, feet_h + SOLE]), surf=feet_h, yaw=0, heel=foot_heel,
                          pole=np.array([0, -0.2, -1.0]))
    if knees:
        def kn(sd):
            def f(D):
                R0 = D[c.r.bi("root")]
                th = unit(R0 @ (kn_r - r.joint("upperleg01.R")))
                return dict(thigh=th, knee=100, kbend=R0 @ np.array([0, -1, 0.2]), fdir=-Y + Z * 0.3, fup=Z)
            return f
        lg = {sd: kn(sd) for sd in "LR"}
    if legs_over:
        lg.update(legs_over)

    def build_legs(D):
        return {sd: (L(D) if callable(L) else L) for sd, L in lg.items()}

    settle = [("floor", SKIN_FLOOR)] if (hands_h == 0 and feet_h == 0 and not hands_on) else []
    fr = c.stand({}, pz=pel[2], py=pel[1], px=0.0, pel=(pitch, 0, 0), spine=spine, neck=neck, arms=arms,
                 balance=None, reach=False, equip=list(equip), planted=())
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        spec["leg"] = build_legs(D)
        return spec, eq, ex
    fr.build = build
    fr.planted = [sd for sd, L in lg.items() if isinstance(L, dict) and "ball" in L]
    if fr.planted:   # straight legs: slide the body along its axis until the toes are reached exactly
        fr.cons.append(("reach_legs", unit(np.array([0, -1.0, -0.2])), list(fr.planted)))
    return fr


def face_up_line(c, u, hand_y, ank_z, sit=True, arm_k=0.985, p0=-30.0):
    """Face up on straight arms with the heels resting: at u 1 the trunk and the legs are one straight line from the heels to the shoulders, at
    0 (sit) the hips are on the floor, the legs straight on it and the trunk leans back.  The heels stay where they are.
    -> (pelvis point, pitch, y of the ankles)."""
    r = c.r
    mid = lambda a: 0.5 * (r.joint(a + ".L") + r.joint(a + ".R")) * np.array([0, 1, 1])
    pc = r.pc_rest * np.array([0, 1, 1])
    sh_r, hip_r = mid("upperarm01") - pc, mid("upperleg01") - pc
    leg = (r.dims["R"]["T1"] + r.dims["R"]["T2"]) * 0.9985
    S = np.array([0.0, hand_y + 0.03 * c.S, c.Lpf * arm_k])

    def at(pitch):
        R = body_rot(pitch, 0, 0)
        pel = S - R @ sh_r
        return pel, pel + R @ hip_r

    def off(pitch):                      # the trunk's slope from the hips to the shoulders minus the legs' slope from the heels to the hips
        pel, h = at(pitch)
        t = math.atan2(S[2] - h[2], abs(S[1] - h[1]))
        return t - math.asin(max(-1.0, min(1.0, (h[2] - ank_z) / leg)))
    a, b = -89.0, -40.0
    fa = off(a)
    for _ in range(40):
        m = 0.5 * (a + b)
        if (off(m) > 0) == (fa > 0):
            a = m
        else:
            b = m
    p1 = 0.5 * (a + b)
    pel1, h1 = at(p1)
    ay = float(h1[1]) + math.sqrt(leg ** 2 - (float(h1[2]) - ank_z) ** 2)
    if u >= 1.0 or not sit:
        return pel1, p1, ay
    z0 = 0.105 * c.S                     # sitting: the hips on the floor, the trunk leans back by p0
    pitch = p0 * (1 - u) + p1 * u
    hz = z0 * (1 - u) + float(h1[2]) * u
    hy = ay - math.sqrt(leg ** 2 - (hz - ank_z) ** 2)
    return np.array([0.0, hy, hz]) - body_rot(pitch, 0, 0) @ hip_r, pitch, ay


# ------------------------------------------------------------------ hanging
HANG_CLEAR = 0.55    # feet above the floor in a dead hang (m, scaled with the athlete)


def planted_ankle(c, leg, sd):
    """Where the ankle is and how the foot is turned when a leg spec holds the ball of the foot on the floor (see Rig._solve_leg)."""
    r, h = c.r, leg.get("heel", 0.0)
    Rf = rot(Z, leg.get("turn", 0.0)) @ rot(Z, -leg.get("yaw", 0.0) * SIDES[sd]) @ rot(X, -h)
    toe = r.joint(f"toe3-1.{sd}")
    return np.asarray(leg["ball"], float) - Rf @ (rot(X, h) @ (r.foot_rest[sd]["ball"] - toe) + toe - r.joint(f"foot.{sd}")), Rf


def spider_leg(R0, s, k, low=0.12):
    """In a plank the knee drives out to the elbow of its own side: the thigh swings out to the side at the height of the hips (low: or
    below them, where the elbow is while the arms are long), the shin trails it (k 0..1)."""
    a, q = math.radians(118 * k), min(1.0, k / 0.4)
    q = q * q * (3 - 2 * q)                                              # the hip turns out first, so that the foot stays low
    th = np.array([s * (0.03 + 0.95 * math.sin(a)), low * math.sin(a), -math.cos(a)])
    return dict(thigh=R0 @ unit(th), knee=4 + 100 * k, kbend=R0 @ unit(np.array([s * 0.35 * k, -1.0 + 0.75 * q, -0.9 * q])), fdir=R0 @ unit(np.array([s * 0.5 * k, 0.35, -1.0])))


def leave_floor(c, D, Hp, leg0, sd, fk, k, over=0.5):
    """A leg that stands on the floor or on its toes (leg0: the ball target) and leaves it: at 0 exactly the planted leg, from
    `over` on the leg fk(k) = dict(thigh, knee, fdir[, kbend]).  The other leg can take its place without a jump."""
    r, R0 = c.r, D[c.r.bi("root")]
    dm = r.dims[sd]
    hip = c.J(D, Hp, f"upperleg01.{sd}")

    def ankle(L):
        th = unit(np.asarray(L["thigh"], float))
        anat = unit(np.cross(th, R0 @ X))                                    # the shin folds behind the thigh (see Rig._solve_leg)
        kb = np.asarray(L["kbend"], float) if L.get("kbend") is not None else anat
        raw = kb - th * (kb @ th)
        rn = unit(raw) if np.linalg.norm(raw) > 1e-6 else anat
        w = min(1.0, np.linalg.norm(raw) / np.linalg.norm(kb) / 0.4) * min(1.0, max(0.0, (float(rn @ anat) + 0.4) / 0.4))
        kb = unit(rn * w + anat * (1 - w))
        kn = hip + dm["T1"] * th
        return kn, kn + dm["T2"] * (rot(np.cross(th, kb), L.get("knee", 0.0)) @ th), kb
    (kn, a1, kb), a00 = ankle(fk(k)), ankle(fk(0.0))[1]
    a0, Rf = planted_ankle(c, leg0, sd)
    foot0 = Rf @ Y
    q = min(1.0, max(0.0, k / over))
    w = 1.0 - q * q * (3 - 2 * q)
    out = kn - 0.5 * (hip + a1)
    out = unit(out) if np.linalg.norm(out) > 1e-3 else -kb
    f1 = unit(np.asarray(fk(k)["fdir"], float))
    ang = math.acos(float(np.clip(foot0 @ f1, -1, 1)))
    fdir = f1 if ang < 1e-4 else unit((foot0 * math.sin(w * ang) + f1 * math.sin((1 - w) * ang)) / math.sin(ang))
    return dict(ankle=a1 + (a0 - a00) * w, pole=unit(out * (1 - w) + unit(np.asarray(leg0.get("pole", rot(Z, -leg0.get("yaw", 0.0) * SIDES[sd]) @ Y), float)) * w), fdir=fdir, fup=np.cross(R0 @ X, fdir))


def swing(c, D, Hp, leg0, leg1, sd, fk, v, a=0.25, b=0.25):
    """A leg between two places on the floor: at 0 exactly the planted leg leg0, at 1 exactly leg1 (ball targets), in between the
    leg fk(v) = dict(thigh, knee, fdir[, kbend]) of a run or a skip."""
    if v <= 0.0:
        return leg0
    if v >= 1.0:
        return leg1
    up = leave_floor(c, D, Hp, leg0, sd, lambda q: fk(q), v, a)
    if v <= 1.0 - b:
        return up
    down = leave_floor(c, D, Hp, leg1, sd, lambda q: fk(1.0 - q), 1.0 - v, b)
    return down


def leaving(c, fr, k, fk, sd="R", over=0.5):
    """One leg of a frame that stands on both feet leaves the floor: fk(R0, k) says where it goes (see leave_floor)."""
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        R0 = D[c.r.bi("root")]
        spec["leg"][sd] = leave_floor(c, D, Hp, spec["leg"][sd], sd, lambda q: fk(R0, q), k, over)
        return spec, eq, ex
    fr.build = build
    fr.planted = ["L" if sd == "R" else "R"]
    return fr


def walk_foot(p, duty, d, lift):
    """Way of a foot in a walk that stays on the spot: on the floor (p < duty) it slides back from +d to -d with the ground, then it
    swings forward without a jerk.  Returns (y, z, share of the swing)."""
    p = p % 1.0
    if p < duty:
        return d - 2 * d * p / duty, 0.0, 0.0
    q = (p - duty) / (1 - duty)
    m = -2 * d / duty * (1 - duty)
    y = (2 * q ** 3 - 3 * q ** 2 + 1) * -d + (q ** 3 - 2 * q ** 2 + q) * m + (-2 * q ** 3 + 3 * q ** 2) * d + (q ** 3 - q ** 2) * m
    return y, lift * math.sin(math.pi * q) ** 2, q


def hang_bar_h(c, clear=HANG_CLEAR):
    """Bar height for a hanging athlete: overhead reach (shoulder height plus
    the straight arm to the grip) plus a clearance, so the feet hang clearly
    off the floor for every body size and gender."""
    return c.z_sh + c.Lh + clear * c.S


def shoulder_level(c, z_fn):
    """Constraint: move the pelvis vertically until the mean shoulder joint
    sits at z_fn() (the real shoulder, including the shrug of overhead arms),
    so a dead hang is on straight arms instead of bent ones."""
    def f(spec, D, Hp, info, extra):
        z = 0.5 * (Hp[c.r.bi("upperarm01.L")][2] + Hp[c.r.bi("upperarm01.R")][2])
        e = z_fn() - z
        return np.array([0.0, 0.0, 0.9 * e]) if abs(e) > 3e-4 else np.zeros(3)
    return ("call", f)


def hang(c, pull=0.0, gw=None, grip="pro", bar_h=None, legs=None, eq=True, rings=False, spine=(0, 0, 0),
         neck=(0, 0, 0), pel=(0, 0, 0), extra_eq=(), arms=None, hang_k=0.985, px=0.0, py=-0.03, d=None, fit=True):
    """Hanging from a bar at bar_h; pull 0 = dead hang, 1 = chin over bar."""
    gw = c.sw * 1.45 if gw is None else gw
    bar_h = hang_bar_h(c) if bar_h is None else bar_h
    bar = np.array([0, 0.0, bar_h])
    if arms is None:
        arms = arm_ik(lambda D, Hp, c_, sd: bar + X * SIDES[sd] * gw / 2,
                      lambda D, Hp, c_, sd: -SIDES[sd] * X * (1 if grip == "pro" else -1) if grip != "neutral" else -Y,       # palms facing each other
                      lambda D, Hp, c_, sd: (-Z * 0.5 + Y * 0.8 + X * SIDES[sd] * 0.2) if grip == "neutral" else
                      ((-Z * 0.9 + Y * 0.6 + X * SIDES[sd] * 0.2) if grip == "sup" else (-Z * 0.8 + X * SIDES[sd] * 0.8 + Y * 0.12)),
                      curl=0.9, fing=lambda D, Hp, c_, sd: Z)
    # shoulder height below bar (straight arms at pull 0)
    hang_d = math.sqrt(max((c.Lh * hang_k) ** 2 - max(gw / 2 - c.sw / 2, 0) ** 2, 0.01))
    top_d = 0.21 * c.S
    if d is None:
        d = hang_d * (1 - pull) + top_d * pull
    sh_rest = c.r.joint("upperarm01.R")
    pz0 = bar_h - d - (sh_rest[2] - c.pz)
    lg = legs if legs is not None else legs_fk((0.05, 0.08, -1), 15, kbend=(0, -1, 0), fdir=(0, 0.5, -1))
    eqs = []
    if eq:
        eqs.append(dict(E("pullup_station", (0, 0, 0), eid="station", height=bar_h, width=1.3), fit=fit))
    eqs += list(extra_eq)
    if eq:          # at the top the shoulders are a hand's breadth behind the bar, the elbows under it
        py = py - ((0.12 if grip != "pro" else 0.095) + (0.03 if c.g == "m" and grip == "pro" else 0.0)) * c.S * pull
    fr = c.stand(lg, pz=pz0, py=py, px=px, pel=pel, spine=spine, neck=neck, arms=arms, balance=None, reach=False,
                 equip=eqs, planted=())
    fr.cons.append(shoulder_level(c, lambda: bar_h - d))
    fr.cons.append(("reach_arms", Z, ["L", "R"]))
    fr.bar_h = bar_h
    return fr


# ------------------------------------------------------------------ seated
def seated(c, seat_h=0.47, seat_y=0.0, pitch=0.0, arms=None, hold=None, hold2=None, mix=0.0, legs=None,
           feet_y=None, feet_w=None, back=None, equip=(), spine=(0, 0, 0), neck=(0, 0, 0), toe=12,
           planted=("L", "R"), seat_x=0.0, seat_w=0.2, seat_d=0.2):
    """Sitting on a seat of height seat_h (top surface) centred at seat_y."""
    fy = seat_y + 0.5 * c.S if feet_y is None else feet_y
    fw = 0.34 * c.S if feet_w is None else feet_w
    lg = legs if legs is not None else {
        sd: dict(ball=np.array([seat_x + SIDES[sd] * fw / 2, fy, SOLE]), yaw=toe, heel=0,
                 pole=np.array([SIDES[sd] * 0.15, 1.0, 0.6])) for sd in "LR"}
    sup = [("plane", np.array([seat_x, seat_y, seat_h]), Z, X, seat_w, Y, seat_d, PAD_SINK, "hips")]
    if back is not None:
        p0, n = back
        sup.append(("plane", np.asarray(p0), unit(n), X, 0.2, unit(np.cross(X, n)), 0.35, PAD_SINK))
    return c.stand(lg, pz=seat_h + 0.12, py=seat_y - 0.02, px=seat_x, pel=(pitch, 0, 0), spine=spine, neck=neck,
                   hold=hold or "none", hold2=hold2, mix=mix, arms=arms, balance=None, reach=False,
                   equip=list(equip), settle=sup, planted=[s for s in planted if s in lg and "ball" in lg[s]])


# ------------------------------------------------------------- floor lying
def floor_body(c, pitch=-90, roll=0.0, yaw=0.0, legs=None, arms=None, spine=(0, 0, 0), neck=(0, 0, 0),
               py=0.0, px=0.0, equip=(), hold="none", hold2=None, mix=0.0, settle=None, planted=None, pz=0.15,
               cons=()):
    """Body resting on the floor (supine pitch -90, prone +90, seated ~0)."""
    lg = legs or {}
    pl = [sd for sd, L in lg.items() if isinstance(L, dict) and "ball" in L] if planted is None else planted
    fr = c.stand(lg, pz=pz, py=py, px=px, pel=(pitch, roll, yaw), spine=spine, neck=neck, arms=arms, hold=hold,
                 hold2=hold2, mix=mix, balance=None, reach=False, equip=list(equip),
                 settle=[("floor", SKIN_FLOOR)] if settle is None else settle, planted=pl)
    fr.cons += list(cons)
    return fr


def knee_down(c, fr, sd="R", level=-0.002):
    """The body comes down (or up) until the knee or the shin of that side lies on the floor."""
    r = c.r
    memo = c.__dict__.setdefault("_kd", {})
    if sd not in memo:
        W = np.asarray(r.W.todense() if hasattr(r.W, "todense") else r.W)
        near = np.linalg.norm(np.asarray(r.verts, float) - r.joint(f"lowerleg01.{sd}"), axis=1) < 0.10
        cols = [i for i, n in enumerate(r.names) if n.startswith("lowerleg") and n.endswith("." + sd)]
        side = [i for i, n in enumerate(r.names) if n.startswith("upperleg02") and n.endswith("." + sd)]
        memo[sd] = np.where((W[:, cols].sum(1) > 0.5) | (near & (W[:, side].sum(1) > 0.5)))[0]
    ix = memo[sd]

    def f(spec, D, Hp, info, extra):
        e = level - float(r.skin(D, Hp)[ix, 2].min())
        return np.array([0.0, 0.0, e]) if abs(e) > 4e-4 else np.zeros(3)
    fr.cons.append(("call", f))
    return fr


def knees_floor(c, D, sides="LR", spread=0.1, shin_back=True):
    """Kneeling leg spec: thighs straight down from the hips, shins back on
    the floor (evaluated with the pelvis frame)."""
    out = {}
    R0 = D[c.r.bi("root")]
    for sd in sides:
        s = SIDES[sd]
        out[sd] = dict(thigh=unit(np.array([s * spread, 0.0, -1.0])), knee=92,
                       kbend=np.array([0, -1, 0.05]), fdir=np.array([0, -1, -0.15]), fup=np.array([0, 0.1, 1]))
    return out
