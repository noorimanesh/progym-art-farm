"""Bells that travel from the floor to the shoulder or overhead, and arm work redrawn to its own steps."""
from .templates import tpl, E, H, seg, X, Y, Z, np, math, SIDES, REG
from .poses import SOLE, SKIN_FLOOR, body_rot
from .rig import unit
from . import fam, kit
from .fam import arm_fk, arm_ik, legs_fk, BENCH_H
from .tpl_lower import eqw
from .tpl_x54 import _with_eq, _stand
from .tpl_x61 import _ez, _cyc
from .tpl_x63 import x, _run, _swap_arms, _elbow_of, _knee
from .tpl_x64 import _drop_gear, _at, _clasp, _legpts
from .tpl_floor import MAT

RACK = 110.0        # degrees a bell turns over the hand until it lies on the back of the forearm


def _pch(u, keys):
    """A smooth way through (time, value) keys that never overshoots a key; values are numbers or vectors."""
    xs = [float(k[0]) for k in keys]
    ys = np.array([np.atleast_1d(np.asarray(k[1], float)) for k in keys])
    n = len(xs)
    u = min(max(u, xs[0]), xs[-1])
    i = max(0, min(n - 2, next((j for j in range(n - 1) if u <= xs[j + 1]), n - 2)))
    hh = [xs[j + 1] - xs[j] for j in range(n - 1)]
    dl = [(ys[j + 1] - ys[j]) / hh[j] for j in range(n - 1)]

    def slope(j):
        if j == 0 or j == n - 1:
            return np.zeros_like(ys[0])
        a, b = dl[j - 1], dl[j]
        w1, w2 = 2 * hh[j] + hh[j - 1], hh[j] + 2 * hh[j - 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            m = (w1 + w2) / (w1 / a + w2 / b)
        return np.where(a * b > 0, np.nan_to_num(m), 0.0)
    q = (u - xs[i]) / hh[i]
    m0, m1 = slope(i), slope(i + 1)
    r = (2 * q ** 3 - 3 * q ** 2 + 1) * ys[i] + (q ** 3 - 2 * q ** 2 + q) * hh[i] * m0 + (-2 * q ** 3 + 3 * q ** 2) * ys[i + 1] + (q ** 3 - q ** 2) * hh[i] * m1
    return r if r.size > 1 else float(r[0])


def _thumb_of(f, s, w):
    """The thumb of a straight wrist whose fingers point along f.  w 0: the palm of a pulling hand (backwards when it hangs, down
    when the forearm is level, forward overhead); w 1: the palm towards the middle of the body."""
    f = unit(f)
    q = (1 - w) * np.array([0.0, f[2], -f[1]]) + w * np.array([-s, 0.0, 0.0])
    q = q - f * float(q @ f)
    if np.linalg.norm(q) < 1e-3:
        q = np.array([0.0, -0.3, 1.0]) - f * float(np.array([0.0, -0.3, 1.0]) @ f)
    return unit(s * np.cross(f, unit(q)))


def _way(c, u, rel, pole, palm, sides, lo=None, blend=0.22, curl=0.9, lies=False):
    """Arms whose hands follow keys given from the shoulders (right-arm convention, times the size of the body); lo(D, Hp, sd): where
    the hand starts in the room; lies: the bell lies flat on the floor there."""
    def mk(sd):
        s = SIDES[sd]
        m3 = np.array([s, 1.0, 1.0])

        def f(D, Hp, c_):
            sh = fam.shoulder(D, Hp, c, sd)
            p = _pch(u, rel) * m3 * c.S
            if lo is not None:
                b = _ez(0.0, blend, u)
                if b < 1.0:
                    p = (np.asarray(lo(D, Hp, sd), float) - sh) * (1 - b) + p * b
            n = float(np.linalg.norm(p))
            p = p * min(1.0, c.Lh * (0.985 + 0.013 * (1 - _ez(0.0, 0.3, u)) * (lo is not None)) / max(n, 1e-6))
            po = _pch(u, pole) * m3
            el = _elbow_of(c, sh, sh + p, po, sd)
            f_ = unit(sh + p - el)
            th = _thumb_of(f_, s, _pch(u, palm))
            if lies and u < 0.6 * blend:                 # level on the floor, then it turns into the line of the arm
                th = unit(th * np.array([1.0, 1.0, _ez(0.0, 0.6 * blend, u)]))
                f_ = unit(f_ - th * float(f_ @ th))
            return dict(grip=sh + p, thumb=th, fing=f_, pole=po, curl=curl)
        return f
    return {sd: mk(sd) for sd in sides}


@tpl("kb_clean", (55, 8))
def kb_clean(c, t, L, row):
    """Clean and snatch with dumbbells or kettlebells: the hips open and the bells rise close to the body; a clean ends on the
    shoulders (a kettlebell turns over the hand onto the forearm, elbow by the ribs), a snatch overhead on a straight arm."""
    n = eqw(row)
    kb, up_, snatch, hang = "kettlebell" in n, "bottoms" in n, "snatch" in n, "hang" in n
    jerk = "jerk" in n or "and press" in n or "to press" in n
    single = "single" in n or (kb and "double" not in n and "dual" not in n)
    sides = "R" if single else "LR"
    u = L(0.0, 1.0)
    R_ = c.Lh / c.S
    xh = -(c.sw / 2 / c.S) * (0.86 if single else -0.42)          # one bell hangs in the middle, two beside the thighs
    # where the bells start
    if kb:
        lo = lambda D, Hp, sd: 0.5 * (c.J(D, Hp, "upperleg01.L") + c.J(D, Hp, "upperleg01.R")) + np.array([0.0, 0.015, -0.27]) * c.S
    elif hang:
        lo = None
    elif single:
        lo = lambda D, Hp, sd: np.array([0.0, c.ball_y * 0.55, 0.066])
    else:
        lo = lambda D, Hp, sd: np.array([SIDES[sd] * (c.hw * 1.30 + 0.15), c.ball_y * 0.35 if not snatch else c.ball_y + 0.085, 0.066])
    w0 = 1.0 if (not single and not snatch) or "neutral" in (row.get("equipment") or "") and not single else 0.0
    bell = [(0.0, 0.0), (1.0, 0.0)]
    P0 = 52 if kb else (40 if hang else 70)                              # from the floor: the hips as low as the knees, so that the hand reaches the bell
    H0 = 0.80 if kb else (0.88 if hang else ((0.510, 0.555) if single else (0.490, 0.550))[c.g == "m"])
    low = ((-0.25, 0.75, 0.3) if kb else (-0.35, -1.0, 0.0)) if single else (0.7, -0.7, 0.0)            # between the legs the elbow stays inside the knee
    mid = (0.9, 0.35, 0.0) if single else (0.7, -0.7, 0.0)              # and passes in front of the hip
    ft = (xh, 0.10, -0.96 * R_)                                         # at full stretch: one dumbbell passes in front of the thighs
    if single or snatch:
        yf = 0.175 if kb else 0.225
        ft = (xh, yf, -math.sqrt((0.975 * R_) ** 2 - xh * xh - yf ** 2))
    if jerk:
        rel = [(0.0, (xh, 0.05, -0.97 * R_)), (0.20, ft), (0.31, (xh * 0.6, 0.25, -0.34)), (0.42, ((-0.03, 0.165, -0.005) if kb else (0.030, 0.212, 0.056))), (0.60, ((-0.03, 0.165, -0.005) if kb else (0.030, 0.212, 0.056))), (0.70, (0.02, 0.12, 0.26)), (0.80, (0.02, 0.0, 0.97 * R_)), (1.0, (0.02, 0.0, 0.975 * R_))]
        pole = [(0.0, low), (0.20, mid), (0.31, (0.9, -0.5, -0.1)), (0.42, (0.22, 0.20, -1.0)), (0.60, (0.22, 0.20, -1.0)), (0.74, (0.75, 0.2, -0.5)), (1.0, (0.8, -0.3, 0.0))]
        palm = [(0.0, w0), (0.20, w0), (0.42, 0.95), (0.62, 0.95), (0.80, 0.5), (1.0, 0.5)]
        bell = [(0.0, 0.0), (0.33, 0.0), (0.44, RACK), (1.0, RACK)]
        body = [(0.0, (P0, H0, 0)), (0.10, (P0 - 8, H0 + 0.55 * (0.985 - H0), 0)), (0.20, (-2, 1.0, 14)), (0.34, (6, 0.93, 0)), (0.46, (1, 0.985, 0)), (0.57, (2, 0.905, 0)), (0.67, (0, 1.0, 20)), (0.79, (2, 0.89, 0)), (0.95, (1, 0.985, 0)), (1.0, (1, 0.985, 0))]
    elif snatch:
        rel = [(0.0, (xh, 0.05, -0.97 * R_)), (0.42, ft), (0.58, (xh * 0.55 + 0.02, 0.24, -0.20)), (0.70, (0.045, 0.30, 0.12)), (0.84, (0.03, 0.03, 0.965 * R_)), (1.0, (0.02, 0.0, 0.975 * R_))]
        pole = [(0.0, low), (0.40, mid), (0.58, (1.0, -0.25, 0.45)), (0.72, (1.0, -0.1, 0.05)), (0.86, (0.8, -0.3, -0.2)), (1.0, (0.8, -0.3, 0.0))]
        palm = [(0.0, w0), (0.42, w0), (0.62, 0.15), (0.84, 0.5), (1.0, 0.5)]
        bell = [(0.0, 0.0), (0.66, 0.0), (0.88, RACK), (1.0, RACK)]
        body = [(0.0, (P0, H0, 0)), (0.21, (P0 - 9, H0 + 0.55 * (0.985 - H0), 0)), (0.42, (-3, 1.0, 18)), (0.60, (4, 0.95, 0)), (0.82, (5, 0.90 if not kb else 0.95, 0)), (1.0, (1, 0.985, 0))]
    else:
        end = (-0.030, 0.165, -0.005) if kb and not up_ else ((0.0, 0.205, 0.035) if up_ else (0.030, 0.212, 0.056))
        rel = [(0.0, (xh, 0.05, -0.97 * R_)), (0.42, ft), (0.62, (xh * 0.5 + 0.01, 0.255, -0.33)), (0.84, (end[0], end[1] + 0.03, end[2] - 0.02)), (1.0, end)]
        hi = (0.9, -0.4, 0.1) if not kb else (0.7, -0.6, -0.4)
        pole = [(0.0, low), (0.40, mid), (0.62, hi), (0.84, (0.30, 0.10, -1.0)), (1.0, (0.22, 0.20, -1.0))]
        palm = [(0.0, w0), (0.42, w0), (0.80, 0.95), (1.0, 0.95)]
        if not up_:
            bell = [(0.0, 0.0), (0.64, 0.0), (0.88, RACK), (1.0, RACK)]
        body = [(0.0, (P0, H0, 0)), (0.21, (P0 - 9, H0 + 0.55 * (0.985 - H0), 0)), (0.42, (-3, 1.0, 14 if not kb else 0)), (0.62, (4, 0.95, 0)), (0.80, (7 if not kb else 3, 0.875 if not kb else 0.96, 0)), (1.0, (1, 0.985, 0))]
    pitch, hk, heel = _pch(u, body)
    arms = _way(c, u, rel, pole, palm, sides, lo=lo, blend=0.42 if not jerk else 0.20, lies=not kb and not hang)
    if single:
        arms.update(arm_fk((0.30 + 0.14 * (1 - _ez(0.0, 0.42, u)), 0.10 + 0.25 * _ez(0.0, 0.4, 1 - u), -1), elbow=14, sides="L"))
    a = _pch(u, bell)
    eq = [H("kettlebell", sd, ("kbr", a)) if kb else H("dumbbell", sd) for sd in sides]
    w = c.hw * (1.80 if single else 1.15)
    legs = {sd: c.foot(SIDES[sd] * w, 0.0, 22 if single else 8, heel) for sd in "LR"}
    return c.stand(legs, hk=hk, pel=(pitch, 0, 0), spine=(4 * pitch / 50, 0, 0), neck=(-0.45 * max(pitch, 0), 0, 0), arms=arms, equip=eq, balance="com", load=0.15)


@x("kettlebell-jerk")
def kb_jerk(c, t, L, row):
    """The bell in the rack, elbow by the hip: a short dip, a hard drive, a second dip under the locked arm, stand tall, and back to
    the rack (cycle)."""
    R_ = c.Lh / c.S
    rk, oh = (-0.03, 0.165, -0.005), (0.02, 0.0, 0.975 * R_)
    rel = [(0.0, rk), (0.26, rk), (0.36, (0.02, 0.12, 0.30)), (0.45, oh), (0.68, oh), (0.84, (0.0, 0.17, 0.18)), (0.94, rk), (1.0, rk)]
    pole = [(0.0, (0.22, 0.20, -1.0)), (0.26, (0.22, 0.20, -1.0)), (0.38, (0.75, 0.2, -0.5)), (0.45, (0.8, -0.3, 0.0)), (0.68, (0.8, -0.3, 0.0)), (0.82, (0.6, 0.25, -0.8)), (0.94, (0.22, 0.20, -1.0)), (1.0, (0.22, 0.20, -1.0))]
    palm = [(0.0, 0.95), (0.26, 0.95), (0.45, 0.5), (0.68, 0.5), (0.92, 0.95), (1.0, 0.95)]
    body = [(0.0, (1, 0.985, 0)), (0.04, (1, 0.985, 0)), (0.18, (2, 0.90, 0)), (0.30, (0, 1.0, 22)), (0.44, (2, 0.88, 0)), (0.58, (1, 0.985, 0)), (0.80, (1, 0.985, 0)), (0.93, (2, 0.955, 0)), (1.0, (1, 0.985, 0))]
    pitch, hk, heel = _pch(t, body)
    arms = _way(c, t, rel, pole, palm, "R")
    arms.update(arm_fk((0.30, 0.10, -1), elbow=14, sides="L"))
    legs = {sd: c.foot(SIDES[sd] * c.hw * 1.35, 0.0, 14, heel) for sd in "LR"}
    return c.stand(legs, hk=hk, pel=(pitch, 0, 0), arms=arms, equip=[H("kettlebell", "R", ("kbr", RACK))], balance="com", load=0.1)


# ================================================================== one joint at a time
def _bend(c, D, Hp, sd, u0, f, th, curl=0.9, up=None):
    """An arm from the direction of its upper arm and of its forearm (room directions, wrist straight)."""
    sh = fam.shoulder(D, Hp, c, sd)
    u0, f = unit(np.asarray(u0, float)), unit(np.asarray(f, float))
    L1 = c.r.dims[sd]["L1"]
    el = sh + u0 * L1
    g = el + f * (c.Lh - L1)
    d = unit(g - sh)
    po = (el - sh) - d * float((el - sh) @ d)
    if np.linalg.norm(po) < 0.03:
        q = u0 - f if up is None else np.asarray(up, float)
        po = q - d * float(q @ d) + np.array([0.0, -1e-3, 0.0])
    return dict(grip=g, thumb=np.asarray(th, float), fing=f, pole=unit(po), curl=curl)


def _turn(a, b, k):
    """The direction k of the way from a to b, on the great circle between them."""
    a, b = unit(np.asarray(a, float)), unit(np.asarray(b, float))
    w = math.acos(float(np.clip(a @ b, -1, 1)))
    if w < 1e-4:
        return a
    return unit((a * math.sin((1 - k) * w) + b * math.sin(k * w)) / math.sin(w))


def _cable_one(c, t, L, row, pul, u0, f0, f1, palm, face=None, pitch=8, legs=None, yaw=0.0):
    """One hand on a single handle: the upper arm keeps still, the forearm turns from f0 to f1."""
    k = L(0.0, 1.0)

    def A(D, Hp, c_):
        f = _turn(f0, f1, k)
        return _bend(c, D, Hp, "R", u0, f, _thumb_of(f, 1.0, 0.0) * palm)
    arms = {"R": A}
    arms.update(fam.hand_on_hip(c, sides="L"))
    fr = c.stand(legs or c.feet(w=c.hw * 1.2, toe=8), hk=0.97, pel=(pitch, 0, yaw), neck=(-pitch * 0.4, 0, 0), arms=arms, balance="com")
    return _with_eq(fr, kit.cable_kit(pul, "d", sides="R", face=face, eid="c"))


@x("one-arm-cable-triceps-extension", "cable-one-arm-underhand-triceps-extension")
def cable_one_tri(c, t, L, row):
    """Facing a high pulley, the elbow pinned to the side, one single handle (palm down, or palm up): the forearm goes down until
    the elbow is straight."""
    under = "underhand" in row["key"]
    return _cable_one(c, t, L, row, np.array([0.10, 0.58 * c.S, 2.02 * c.S]), (0.10, 0.06, -1.0), (-0.06, 0.86, 0.52), (0.05, 0.14, -1.0), -1.0 if under else 1.0, pitch=9)


@x("cable-one-arm-triceps-side-extension")
def cable_side_tri(c, t, L, row):
    """Side-on to a high pulley, the handle in the far hand with the forearm across the chest: the upper arm keeps still, the
    forearm opens out and down."""
    return _cable_one(c, t, L, row, np.array([-0.98 * c.S, 0.12, 1.95 * c.S]), (0.30, 0.34, -0.90), (-0.80, 0.52, 0.42), (0.50, 0.22, -0.84), 1.0, face=np.array([1.0, 0, 0]), pitch=4)


# ================================================================== lying on the bench
def _on_bench(c, arms, eq, row, rack=False):
    return fam.supine_on_bench(c, "flat", 0.0, arms=arms, hold_eq=eq, extra_eq=[kit.bench_rack_for("flat", 0.0, 0.0, c)] if rack else [])


@x("jm-press")
def jm_press(c, t, L, row):
    """Between a close-grip press and a skull crusher: the elbows bend forward and down, the bar comes down towards the chin."""
    k = L(0.0, 1.0)            # 0 = low, 1 = locked out

    def mk(sd):
        s = SIDES[sd]

        def f(D, Hp, c_):
            sh, m = fam.shoulder(D, Hp, c, sd), fam.sh_mid(D, Hp, c)
            lo = m + np.array([s * c.sw * 0.36, -0.085 * c.S, 0.335 * c.S])
            hi = m + np.array([s * c.sw * 0.36, 0.03, 0.0]) + Z * c.Lh * 0.955
            p = lo + (hi - lo) * k + Y * 0.02 * math.sin(math.pi * k)
            po = np.array([s * 0.30, 1.0, -0.10])
            fo = unit(p - _elbow_of(c, sh, p, po, sd))
            return dict(grip=p, thumb=np.array([-s, 0.0, 0.0]), fing=fo, pole=po, curl=0.9)
        return f
    return _on_bench(c, {sd: mk(sd) for sd in "LR"}, [H("barbell", "C", "bar", eid="bar")], row, rack=True)


@x("tate-press")
def tate_press(c, t, L, row):
    """Palms towards the feet, the inner ends of the dumbbells together above the chest: the elbows bend out to the sides until the
    inner ends stand on the chest, and the triceps press them up the same way."""
    d = L(0.0, 1.0)            # 1 = on the chest

    def mk(sd):
        s = SIDES[sd]

        def f(D, Hp, c_):
            sh, m = fam.shoulder(D, Hp, c, sd), fam.sh_mid(D, Hp, c)
            ch = c.lmk(D, Hp, "chest")
            hi = m + np.array([s * 0.172, 0.02, 0.0]) + Z * c.out(abs(0.172 - 0.5 * c.sw), (0, 1, 0), k=0.975)
            lo = np.array([s * 0.078, ch[1] - 0.02, ch[2] + 0.170])
            p = lo * d + hi * (1 - d) + X * s * 0.03 * math.sin(math.pi * d)
            po = np.array([s, 0.10, 0.15])
            fo = unit(p - _elbow_of(c, sh, p, po, sd))
            q = Y - fo * float(fo @ Y)
            return dict(grip=p, thumb=unit(s * np.cross(fo, unit(q))), fing=fo, pole=po, curl=0.9)
        return f
    return _on_bench(c, {sd: mk(sd) for sd in "LR"}, [H("dumbbell", "L"), H("dumbbell", "R")], row)


@x("ez-bar-pjr-pull-over")
def pjr(c, t, L, row):
    """From the lower chest with bent elbows the bar goes close over the face to behind the head; there the elbows straighten while
    the upper arms come back over the chest, and they bend again to the chest (cycle)."""
    w = 0.105
    pth = [(0.0, (w, 0.20, 0.165)), (0.17, (w, -0.09, 0.300)), (0.34, (w, -0.36, 0.110)), (0.56, (w, -0.44, 0.43)), (0.74, (w, 0.02, 0.952 * c.Lh / c.S)), (0.96, (w, 0.20, 0.165)), (1.0, (w, 0.20, 0.165))]
    pol = [(0.0, (0.75, 0.55, -0.1)), (0.17, (0.45, 0.45, 0.9)), (0.34, (0.30, -0.10, 1.0)), (0.56, (0.35, 0.35, 0.9)), (0.74, (0.6, 0.8, 0.0)), (0.96, (0.75, 0.55, -0.1)), (1.0, (0.75, 0.55, -0.1))]

    def mk(sd):
        s = SIDES[sd]
        m3 = np.array([s, 1.0, 1.0])

        def f(D, Hp, c_):
            sh, m = fam.shoulder(D, Hp, c, sd), fam.sh_mid(D, Hp, c)
            p = m + _pch(t, pth) * m3 * c.S
            v = p - sh
            p = sh + v * min(1.0, c.Lh * 0.985 / max(float(np.linalg.norm(v)), 1e-6))
            po = _pch(t, pol) * m3
            fo = unit(p - _elbow_of(c, sh, p, po, sd))
            return dict(grip=p, thumb=np.array([-s, 0.0, 0.0]), fing=fo, pole=po, curl=0.9)
        return f
    return _on_bench(c, {sd: mk(sd) for sd in "LR"}, [H("ezbar", "C", "bar", eid="bar")], row)


# ================================================================== standing with dumbbells
@x("dumbbell-hammer-curl-to-front-press")
def hammer_press(c, t, L, row):
    """Palms facing the body all the way: curl to the front of the shoulders, then press overhead."""
    u = L(0.0, 1.0)
    a = math.radians(4 + 134 * _ez(0.0, 0.48, u))
    pr = _ez(0.46, 1.0, u)

    def mk(sd):
        s = SIDES[sd]

        def f(D, Hp, c_):
            sh = fam.shoulder(D, Hp, c, sd)
            u0 = unit(np.array([s * 0.10, 0.02 + 0.22 * _ez(0.30, 0.50, u), -1.0]))
            f_ = unit(np.array([s * 0.05, math.sin(a), -math.cos(a)]))
            A = _bend(c, D, Hp, sd, u0, f_, _thumb_of(f_, s, 1.0))
            if pr > 1e-4:
                p0 = A["grip"] - sh
                p1 = np.array([s * 0.0, 0.0, c.Lh * 0.975])
                q = p0 * (1 - pr) + p1 * pr + np.array([s * 0.05, 0.07, 0.0]) * math.sin(math.pi * pr)
                q = q * min(1.0, c.Lh * 0.985 / float(np.linalg.norm(q)))
                po = A["pole"] * (1 - pr) + np.array([s * 0.75, 0.35, -0.25]) * pr
                fo = unit(q - (_elbow_of(c, sh, sh + q, po, sd) - sh))
                A = dict(grip=sh + q, thumb=_thumb_of(fo, s, 1.0 - 0.35 * pr), fing=fo, pole=po, curl=0.9)
            return A
        return f
    return c.stand(c.feet(w=c.hw * 1.15, toe=8), hk=0.985, pel=(1, 0, 0), arms={sd: mk(sd) for sd in "LR"}, equip=[H("dumbbell", "L"), H("dumbbell", "R")], balance="com", load=0.15)


@x("dumbbell-lateral-raise-to-front-raise")
def lat_front(c, t, L, row):
    """Straight arms out to the sides to shoulder height and down, then in front to shoulder height and down (cycle)."""
    a1 = 6 + 80 * float(_cyc(t, (0.0, 0.0), (0.20, 1.0), (0.26, 1.0), (0.48, 0.0), (1.0, 0.0)))
    a2 = 84 * float(_cyc(t, (0.0, 0.0), (0.50, 0.0), (0.70, 1.0), (0.76, 1.0), (0.98, 0.0), (1.0, 0.0)))

    def mk(sd):
        s = SIDES[sd]

        def f(D, Hp, c_):
            A1, A2 = math.radians(a1), math.radians(a2)
            d = unit(np.array([s * math.sin(A1) * math.cos(A2), 0.05 + 0.10 * math.sin(A1) + math.sin(A2), -math.cos(A1) * math.cos(A2)]))
            f_ = unit(d + np.array([0.0, 0.10, 0.0]))
            th = _thumb_of(f_, s, 1.0) if a2 < 1 else _thumb_of(f_, s, 1.0 - _ez(0.0, 60.0, a2))
            if a1 > 7 and a2 < 1:
                th = Y - f_ * float(f_[1])
            return _bend(c, D, Hp, sd, d - np.array([0.0, 0.10, 0.0]), f_, unit(th))
        return f
    return c.stand(c.feet(w=c.hw * 1.15, toe=8), hk=0.985, pel=(1, 0, 0), arms={sd: mk(sd) for sd in "LR"}, equip=[H("dumbbell", "L"), H("dumbbell", "R")], balance="com", load=0.15)


@x("kettlebell-overhead-press")
def kb_press(c, t, L, row):
    """From the rack (bell on the forearm, elbow by the ribs) straight up to a locked arm."""
    u = L(0.0, 1.0)
    R_ = c.Lh / c.S
    rel = [(0.0, (-0.03, 0.165, -0.005)), (0.45, (0.045, 0.115, 0.27)), (1.0, (0.02, 0.0, 0.975 * R_))]
    pole = [(0.0, (0.22, 0.20, -1.0)), (0.45, (0.85, 0.25, -0.45)), (1.0, (0.8, -0.3, 0.0))]
    palm = [(0.0, 0.95), (0.6, 0.6), (1.0, 0.5)]
    arms = _way(c, u, rel, pole, palm, "R")
    arms.update(arm_fk((0.30, 0.08, -1), elbow=12, sides="L"))
    return c.stand(c.feet(w=c.hw * 1.25, toe=10), hk=0.988, pel=(0, 0, 0), arms=arms, equip=[H("kettlebell", "R", ("kbr", RACK))], balance="com", load=0.1)


@x("zottman-preacher-curl")
def zottman_pad(c, t, L, row):
    """The upper arm on the pad: up with the palm up, the wrist turns at the top, down slowly with the palm down, and it turns
    again at the bottom (cycle)."""
    e = float(_cyc(t, (0.0, 0.0), (0.30, 1.0), (0.42, 1.0), (0.88, 0.0), (1.0, 0.0)))
    tw = 180 * float(_cyc(t, (0.0, 0.0), (0.30, 0.0), (0.42, 1.0), (0.88, 1.0), (1.0, 0.0)))
    fr = REG["preacher_curl"].fn(c, e, _at(e), dict(row, name_en="Dumbbell Preacher Curl"))
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        a = math.radians(14 + 82 * e)
        u0 = unit(np.array([0.07, 0.70, -0.71]))
        n = unit(np.cross(X, u0))
        n = n if n[2] > 0 else -n
        f = unit(u0 * math.cos(a) + n * math.sin(a))
        nf = unit(np.cross(np.cross(f, n), f)) if abs(float(f @ n)) < 0.99 else -u0
        up = unit(-u0 * math.sin(a) + n * math.cos(a))
        w = math.radians(tw)
        th = unit((X - f * float(f[0])) * math.cos(w) + up * math.sin(w))
        spec["arm"]["R"] = dict(ua=u0, elbow=math.degrees(a), bend=n, thumb=th, fing=f, curl=0.9)       # the upper arm stays on the pad
        return spec, eq, ex
    fr.build = build
    return fr


# ================================================================== rows, twists, shrugs
@x("dumbbell-row", "one-arm-kettlebell-row")
def bench_row(c, t, L, row):
    """The left knee and the left hand on a flat bench, the right foot on the floor, the back level: the bell hangs below the right
    shoulder and the elbow drives it back and up to the hip."""
    k = L(0.0, 1.0)
    kb = "kettlebell" in row["key"]
    bx = -0.155 * c.S
    hj = float(c.r.joint("upperleg01.L")[2])
    T1 = c.r.dims["L"]["T1"] if "T1" in c.r.dims["L"] else 0.43 * c.S
    up = 0.074 * c.S                                                     # the knee joint over the pad
    H_ = min(hj * 0.975, BENCH_H + up + T1 * 0.985)
    ca = min(0.985, (H_ - BENCH_H - up) / T1)
    a = math.acos(ca)
    legs = {"R": c.foot(0.175 * c.S, -0.10 * c.S, 14), "L": dict(thigh=np.array([-0.02, math.sin(a), -math.cos(a)]), knee=90 + math.degrees(a) - 2.5, kbend=np.array([0, -1, 0]), fdir=np.array([0.0, -1.0, -0.12]))}
    legs["R"]["pole"] = np.array([0.35, 1.0, 0.0])

    def pull(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, "R")
        R0 = D[c.r.bi("spine01")]
        lo = sh + np.array([0.0, 0.045, 0.0]) - Z * math.sqrt((c.Lh * 0.985) ** 2 - 0.045 ** 2)
        hi = sh + R0 @ (np.array([0.055, 0.02, -0.335] if not kb else [0.135 if c.g == "f" else 0.095, 0.03, -0.300]) * c.S)       # a kettlebell hangs under the hand: beside the thigh
        return lo + (hi - lo) * k + np.array([0.0, 0.05 * math.sin(math.pi * k), 0.0])
    arms = arm_ik(pull, (0, 1, 0), lambda D, Hp, c_, sd: np.array([0.28, -0.9, 0.9]), curl=0.9, sides="R")
    arms.update(fam.palm_stays(arm_ik(lambda D, Hp, c_, sd: np.array([bx - 0.005, fam.shoulder(D, Hp, c, "L")[1] + 0.055 * c.S, BENCH_H + 0.014]), (1, 0.12, 0), (-0.9, -0.5, 0.2), curl=0.05, sides="L", key="palm", fing=(0.05, 1, 0)), 110.0))
    fr = c.stand(legs, pz=c.pz * 0.94, px=0.03 * c.S, py=-0.16 * c.S, pel=(80, 0, 0), spine=(2, 0, 0), neck=(-26, 0, 0), arms=arms, balance=None, reach=False, planted=("R",),
                 equip=[H("kettlebell", "R", "kb_hang") if kb else H("dumbbell", "R"), E("bench", (bx, 0.20 * c.S, 0), eid="bench", length=1.15)])
    fr.cons.append(("joint", "upperleg01.L", 2, H_))
    return fr


@x("meadows-row")
def meadows(c, t, L, row):
    """Side-on to a bar that is fixed at its far end: the front foot near the plates, the free forearm on the front thigh, the far
    hand over the thick end; the elbow drives up and back."""
    k = L(0.0, 1.0)
    piv = np.array([-1.55, 0.50, 0.05]) * np.array([c.S, c.S, 1.0])
    legs = {"L": c.foot(-0.13 * c.S, 0.17 * c.S, 6), "R": c.foot(0.12 * c.S, -0.48 * c.S, 18, 24)}

    def pull(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, "R")
        lo = np.array([sh[0] + 0.02, 0.48 * c.S, 0.0])
        v = lo - sh
        lo[2] = sh[2] - math.sqrt(max((c.Lh * 0.985) ** 2 - v[0] ** 2 - v[1] ** 2, 0.02))
        R0 = D[c.r.bi("spine01")]
        hi = sh + R0 @ (np.array([0.120, 0.215, -0.215]) * c.S)
        return lo + (hi - lo) * k
    arms = arm_ik(pull, (-1, 0, 0.05), lambda D, Hp, c_, sd: np.array([0.75, -0.55, 0.9]), curl=0.9, sides="R")
    fr = c.stand(legs, pz=c.pz * 0.85, px=0.0, py=-0.13 * c.S, pel=(66, 0, -8 + 8 * k), spine=(5, 0, -6 + 12 * k), neck=(-26, 0, 0), arms=arms, balance=None, reach=False, planted=("L", "R"))
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        q = _legpts(c, spec)["L"]
        D, Hp = c.torso(spec)
        u = unit(q[1] - q[0])
        n = unit(np.cross(X, u))
        n = n if n[2] > 0 else -n
        m = q[0] + (q[1] - q[0]) * 0.80 + n * 0.112 * c.S
        spec["arm"]["L"] = dict(palm=m + X * 0.055, thumb=unit(u + X * 0.2), fing=unit(X * 0.95 - u * 0.15), pole=np.array([-1.0, 0.2, 0.35]), curl=0.3)
        h = pull(D, Hp, c, "R")
        u_ = unit(piv - h)
        v = unit(np.cross(Z, u_))
        M = np.stack([np.cross(u_, np.cross(v, u_)) if False else v, u_, np.cross(v, u_)], axis=1)
        eq = list(eq) + [seg("sleeve", h - u_ * 0.15, h + u_ * 0.16, 0.025, "steel"), seg("lbar", h + u_ * 0.16, piv, 0.0145, "steel"), E("plate_held", h + u_ * 0.185, M, eid="lpl", dyn=True, r=0.115, th=0.045),
                         E("landmine_base", (float(piv[0]), float(piv[1]), 0), R=fam.rz(90), eid="lbase")]
        return spec, eq, ex
    fr.build = build
    return fr


@x("band-standing-ab-twist", "standing-cable-core-twist")
def core_twist(c, t, L, row):
    """Side-on to the anchor at chest height, both hands on the handle in front of the chest: the trunk and hips turn away from it,
    the near heel turns with them."""
    k = L(0.0, 1.0)
    band = "band" in row["key"]
    tw = -14 + 62 * k
    z = 1.20 * c.S
    an = np.array([-1.05 * c.S, 0.24 * c.S, z])
    legs = c.feet(w=c.hw * 1.65, toe=8)
    legs["L"] = c.foot(-c.hw * 1.65, 0.0, 8 - 30 * k, 26 * k)
    q = c.Lh * (0.95 if band else 0.86)

    def tgt(D, Hp, c_, sd):
        R0 = D[c.r.bi("spine01")]
        sh = fam.shoulder(D, Hp, c, sd)
        m = fam.sh_mid(D, Hp, c) + R0 @ np.array([SIDES[sd] * 0.028, 0.0, -0.12 * c.S])
        dx = float(np.linalg.norm(np.cross(R0 @ Y, m - sh)))
        return m + R0 @ Y * math.sqrt(max(q * q - dx * dx, 0.02))
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ Z, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([SIDES[sd] * 0.8, -0.2, -1.0]), curl=0.9)
    arms = fam.stacked(arms, an)
    fr = c.stand(legs, hk=0.955, pel=(4, 0, tw * 0.45), spine=(2, 0, tw * 0.55), neck=(0, 0, 0), arms=arms, balance=None)
    if band:
        return _with_eq(fr, [E("band_anchor", an * np.array([1, 1, 0]), eid="post", h=z), seg("band", an, "gripC", 0.009, "band")])
    from .tpl_c import column, one_handle
    return _with_eq(fr, column(an, np.array([1.0, 0, 0]), eid="t") + one_handle(an, eid="t"))


@x("cable-shrug")
def cable_shrug(c, t, L, row):
    """Facing a low pulley with a straight bar in both hands, arms straight: the shoulders rise towards the ears and come down."""
    e = L(-2, 22)

    def tgt(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, sd)
        d = np.array([SIDES[sd] * 0.02, 0.215 * c.S, 0.0])
        return sh + d - Z * math.sqrt((c.Lh * 0.993) ** 2 - float(d @ d))
    arms = arm_ik(tgt, (-1, 0, 0), (0.9, -0.8, 0), curl=0.9)
    fr = c.stand(c.feet(w=c.hw * 1.1, toe=8), hk=0.985, pel=(2, 0, 0), arms=arms, clav={"L": (e, -3), "R": (e, -3)}, balance="com")
    return _with_eq(fr, kit.cable_kit(np.array([0, 0.80 * c.S, 0.16]), "bar", eid="c"))


# ================================================================== machines with their levers
def _seat(c, arms, back=True, pitch=-6, spine=(0, 0, 0), neck=(0, 0, 0), legs=None, equip=(), R=None):
    kw = dict(back=(np.array([0, -0.2, 0.88]), np.array([0, 1, 0.14]))) if back else {}
    return fam.seated(c, seat_h=0.47 * c.S, seat_y=0.0, pitch=pitch, arms=arms, legs=legs, spine=spine, neck=neck, equip=[E("seat_machine", (0, 0, 0), eid="mach", seat_h=round(0.47 * c.S, 3), back=back, back_y=-0.248 if c.g == "f" else -0.268)] + list(equip), **kw)


@x("machine-dip")
def machine_dip(c, t, L, row):
    """Back against the pad, hands on the handles beside the ribs, elbows behind: press the handles down beside the hips."""
    k = L(0.0, 1.0)

    def tgt(D, Hp, c_, sd):
        s = SIDES[sd]
        sh = fam.shoulder(D, Hp, c, sd)
        a = np.array([s * 0.075, 0.135, -0.352]) * c.S                  # a right angle at the elbow
        b = unit(np.array([s * 0.13, 0.11, -0.95])) * c.Lh * 0.984
        return sh + a + (b - a) * k
    arms = arm_ik(tgt, (0, 1, 0.05), (0.30, -1.0, 0.1), curl=0.9, fing=lambda D, Hp, c_, sd: unit(np.array([0.0, 0.55 * (1 - k), -1.0])))
    fr = _seat(c, arms)

    def rig(spec, eq, ex):
        out = []
        for sd in "LR":
            s = SIDES[sd]
            piv = np.array([s * 0.42, -0.30, 0.86 * c.S])
            tip = lambda p, D, Hp, cx, sd=sd, s=s: np.array([s * 0.42, p[f"grip{sd}"][1] - 0.02, p[f"grip{sd}"][2]])
            out += [seg(f"lv{sd}", piv, tip, 0.024, "frame"), seg(f"lx{sd}", tip, lambda p, D, Hp, cx, sd=sd: p[f"grip{sd}"] - Y * 0.07, 0.016, "frame"),
                    seg(f"hd{sd}", lambda p, D, Hp, cx, sd=sd: p[f"grip{sd}"] - Y * 0.075, lambda p, D, Hp, cx, sd=sd: p[f"grip{sd}"] + Y * 0.075, 0.017, "pad"), seg(f"ax{sd}", piv - X * s * 0.05, piv + X * s * 0.04, 0.036, "darksteel")]
        return out
    return _with_eq(fr, rig)


@x("machine-triceps-extension")
def machine_tri(c, t, L, row):
    """The backs of the upper arms on the pad, elbows in line with the pivot: the handles go forward and down until the arms are
    nearly straight."""
    fr = _run("preacher_curl", c, t, L, row, equipment="triceps machine ; preacher bench ; seated", name_en="Machine Preacher Curl")
    a = L(112, 12)
    u0 = np.array([0.07, 0.70, -0.71])

    def mk(sd):
        s = SIDES[sd]

        def f(D, Hp, c_):
            u = unit(u0 * np.array([s, 1, 1]))
            n = unit(np.cross(X, unit(u0 * np.array([0, 1, 1]))))
            n = n if n[2] > 0 else -n
            r = math.radians(a)
            f_ = unit(u * math.cos(r) + n * math.sin(r))
            return _bend(c, D, Hp, sd, u, f_, unit(-u * math.sin(r) + n * math.cos(r)), up=-n)
        return f
    return _swap_arms(c, fr, {sd: mk(sd) for sd in "LR"})


@x("machine-lateral-raise")
def machine_lateral(c, t, L, row):
    """Facing the machine, chest on the pad, elbows bent, the forearms against the pads of the levers: the arms rise out to the
    sides to shoulder height."""
    a = math.radians(L(14, 86))

    def mk(sd):
        s = SIDES[sd]

        def f(D, Hp, c_):
            u = unit(np.array([s * math.sin(a), 0.10, -math.cos(a)]))
            f_ = unit(np.array([s * 0.05, 1.0, 0.05]))
            q = np.array([-s * math.cos(a), 0.0, -math.sin(a)])
            return _bend(c, D, Hp, sd, u, f_, unit(s * np.cross(f_, q)))
        return f
    fr = fam.seated(c, seat_h=0.47 * c.S, seat_y=0.0, pitch=3, arms={sd: mk(sd) for sd in "LR"}, equip=[E("seat_machine", (0, 0, 0), eid="mach", seat_h=round(0.47 * c.S, 3), back=False, frame=False)])

    def rig(spec, eq, ex):
        D, Hp = c.torso(spec)
        z = fam.sh_mid(D, Hp, c)[2]
        ch = c.lmk(D, Hp, "chest")
        y = ch[1] + 0.50 * c.S
        out = [seg("mast", np.array([0, y + 0.06, 0.05]), np.array([0, y + 0.06, z + 0.06]), 0.045, "frame"), seg("bs", np.array([0, 0.40, 0.03]), np.array([0, y + 0.16, 0.03]), 0.040, "frame"), seg("head", np.array([-0.20 * c.S, y + 0.03, z]), np.array([0.20 * c.S, y + 0.03, z]), 0.040, "frame"),
               seg("cpad", np.array([0, ch[1] + 0.052, ch[2] - 0.12]), np.array([0, ch[1] + 0.052, ch[2] + 0.06]), 0.055, "pad"), seg("carm", np.array([0, ch[1] + 0.09, ch[2] - 0.06]), np.array([0, y + 0.04, ch[2] - 0.06]), 0.022, "frame")]
        for sd in "LR":
            s = SIDES[sd]
            piv = np.array([s * 0.185 * c.S, y, z])
            u = np.array([s * math.sin(a), 0.0, -math.cos(a)])
            o = np.array([s * math.cos(a), 0.0, math.sin(a)])            # outside of the arm
            tip = piv + u * 0.275 * c.S + o * 0.075
            out += [seg(f"lv{sd}", piv, tip, 0.021, "frame"), seg(f"pd{sd}", tip - Y * 0.10, tip - Y * 0.40 * c.S, 0.040, "pad"), seg(f"pr{sd}", tip, tip - Y * 0.12, 0.018, "frame"), seg(f"ax{sd}", piv - Y * 0.03, piv + Y * 0.06, 0.034, "darksteel"),
                    seg(f"hs{sd}", lambda p, D, Hp, cx, sd=sd, u=u: p[f"grip{sd}"] + u * 0.075, lambda p, D, Hp, cx, sd=sd, u=u: p[f"grip{sd}"] - u * 0.065, 0.0165, "rubber"),      # the grip turns with the lever, in line with the upper arm
                    seg(f"hl{sd}", tip, lambda p, D, Hp, cx, sd=sd, u=u: p[f"grip{sd}"] + u * 0.07, 0.013, "frame")]
        return out
    return _with_eq(fr, rig)


@x("ab-crunch-machine")
def ab_machine(c, t, L, row):
    """Feet behind the rollers, hands on the handles beside the head, elbows bent: the trunk curls down and forward."""
    k = L(0.0, 1.0)
    legs = {sd: dict(ball=np.array([SIDES[sd] * 0.115 * c.S, 0.40 * c.S, SOLE]), yaw=4, heel=0, pole=np.array([SIDES[sd] * 0.15, 1.0, 0.6])) for sd in "LR"}

    def tgt(D, Hp, c_, sd):
        R0 = D[c.r.bi("spine01")]
        return fam.shoulder(D, Hp, c, sd) + R0 @ (np.array([SIDES[sd] * 0.02, 0.235, 0.300]) * c.S)
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([-SIDES[sd], 0.0, 0.0]), lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([SIDES[sd] * 0.5, 0.8, -0.8]), curl=0.9)
    fr = fam.seated(c, seat_h=0.47 * c.S, seat_y=0.0, pitch=-5 + 9 * k, spine=(46 * k, 0, 0), neck=(4 + 8 * k, 0, 0), arms=arms, legs=legs, equip=[E("seat_machine", (0, 0, 0), eid="mach", seat_h=round(0.47 * c.S, 3), back=True)])

    def rig(spec, eq, ex):
        out = []
        q = _legpts(c, spec)
        an = 0.5 * (q["L"][2] + q["R"][2])
        ry_, rz_ = float(an[1]) + 0.085, float(an[2]) + 0.075
        out += [seg("roll", np.array([-0.24 * c.S, ry_, rz_]), np.array([0.24 * c.S, ry_, rz_]), 0.045, "pad"), seg("rpost", np.array([0, ry_, 0.05]), np.array([0, ry_, rz_]), 0.022, "frame")]
        for sd in "LR":
            s = SIDES[sd]
            piv = np.array([s * 0.40, -0.02, 0.70 * c.S])
            out.append(seg(f"br{sd}", piv + X * s * 0.02, np.array([s * 0.42, -0.30, 0.70 * c.S]), 0.026, "frame"))
            tip = lambda p, D, Hp, cx, sd=sd, s=s: np.array([s * 0.40, p[f"grip{sd}"][1] + 0.02, p[f"grip{sd}"][2]])
            out += [seg(f"lv{sd}", piv, tip, 0.022, "frame"), seg(f"hd{sd}", tip, lambda p, D, Hp, cx, sd=sd, s=s: p[f"grip{sd}"] - X * s * 0.06, 0.016, "pad"), seg(f"ax{sd}", piv - X * s * 0.06, piv + X * s * 0.04, 0.036, "darksteel")]
        return out
    return _with_eq(fr, rig)


@x("seated-calf-raise")
def calf_machine(c, t, L, row):
    """The balls of the feet on the platform, the pad on the lower thighs near the knees: the heels sink, then rise as high as they
    can and lift the pad."""
    fr = _run("seated_calf_raise", c, t, L, row, equipment="machine ; seated")
    fr = _swap_arms(c, fr, arm_ik(lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.155 * c.S, 0.0, 0.0]), (-1, 0, 0), (0.7, -1, 0), curl=0.9))
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        q = _legpts(c, spec)
        hip, kn = 0.5 * (q["L"][0] + q["R"][0]), 0.5 * (q["L"][1] + q["R"][1])
        u = unit(kn - hip)
        n = unit(np.cross(X, u))
        n = n if n[2] > 0 else -n
        pad = kn - u * 0.075 * c.S + n * (0.075 * c.S + 0.050)
        pad = np.array([0.0, pad[1], pad[2]])
        piv = np.array([0.0, 0.86 * c.S, 0.52 * c.S])
        tip = pad + np.array([0.0, 0.03, 0.075])
        hb = tip + np.array([0.0, 0.05, 0.12])
        for sd in "LR":
            s = SIDES[sd]
            spec["arm"][sd] = dict(grip=hb + X * s * 0.13 * c.S, thumb=np.array([-s, 0.0, 0.0]), fing=unit(np.array([0.0, 1.0, -0.15])), pole=np.array([s * 0.8, -0.6, -0.6]), curl=0.9)
        w = 0.215 * c.S
        eq = list(eq) + [seg("kpad", pad - X * w, pad + X * w, 0.052, "pad"), seg("kbar", tip - X * 0.02, tip + X * 0.02, 0.02, "frame"), seg("krise", pad + np.array([0, 0.03, 0.03]), hb, 0.018, "frame"), seg("hbar", hb - X * 0.20 * c.S, hb + X * 0.20 * c.S, 0.0155, "steel"),
                         seg("lever", tip, piv, 0.024, "frame"), seg("post", np.array([0, float(piv[1]), 0.03]), piv + Z * 0.03, 0.036, "frame"), seg("horn", piv * 0.55 + tip * 0.45 - X * 0.20, piv * 0.55 + tip * 0.45 + X * 0.20, 0.022, "steel")]
        for s in (-1, 1):
            eq.append(E("plate_held", piv * 0.55 + tip * 0.45 + X * s * 0.11, fam.rz(90), eid=f"pl{s}", dyn=True, r=0.135, th=0.045))
        return spec, eq, ex
    fr.build = build
    return fr


@x("seated-back-extension")
def back_machine(c, t, L, row):
    """Arms crossed, feet fixed on the platform, the roller on the upper back: the trunk pushes it back until it is upright."""
    k = L(0.0, 1.0)

    def tgt(D, Hp, c_, sd):
        o = "L" if sd == "R" else "R"
        R0 = D[c.r.bi("spine01")]
        return fam.shoulder(D, Hp, c, o) + R0 @ (np.array([SIDES[sd] * 0.045, 0.152 + (0.035 if sd == "R" else 0.0), -0.070]) * c.S)
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([0.0, 0.2, 1.0]), lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([SIDES[sd] * 0.7, 0.8, -1.0]), curl=0.15, key="palm", fing=lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ unit(np.array([-SIDES[sd], 0.15, 0.35])))
    legs = {sd: dict(ball=np.array([SIDES[sd] * 0.13 * c.S, 0.56 * c.S, 0.055 + SOLE]), yaw=6, heel=0, surf=0.055, pole=np.array([SIDES[sd] * 0.15, 1.0, 0.6])) for sd in "LR"}
    fr = fam.seated(c, seat_h=0.47 * c.S, seat_y=0.0, pitch=27 - 33 * k, spine=(21 - 23 * k, 0, 0), neck=(-8 * (1 - k), 0, 0), arms=arms, legs=legs, equip=[E("seat_machine", (0, 0, 0), eid="mach", seat_h=round(0.47 * c.S, 3), back=False), E("plyo_box", (0, 0.60 * c.S, 0), eid="fp", size=(0.52, 0.30, 0.055))])

    def rig(spec, eq, ex):
        D, Hp = c.torso(spec)
        R0 = D[c.r.bi("spine01")]
        ch = c.lmk(D, Hp, "chest")
        m = ch + R0 @ np.array([0.0, -0.245 * c.S - 0.045, 0.055 * c.S])
        out = [seg("bpad", m - X * 0.19 * c.S, m + X * 0.19 * c.S, 0.055, "pad"), seg("bbar", m - X * 0.40, m + X * 0.40, 0.018, "frame")]
        for s in (-1, 1):
            piv = np.array([s * 0.40, -0.02, 0.56 * c.S])
            out.append(seg(f"br{s}", piv + X * s * 0.02, np.array([s * 0.42, -0.30, 0.56 * c.S]), 0.026, "frame"))
            out += [seg(f"lv{s}", piv, m + X * s * 0.40, 0.024, "frame"), seg(f"ax{s}", piv - X * s * 0.05, piv + X * s * 0.04, 0.036, "darksteel")]
        return out
    return _with_eq(fr, rig)


# ================================================================== parts of a repetition
def _pattern(name, words=None):
    """The plain move, its depth following a pattern (a cycle)."""
    def mk(keys):
        def f(c, t, L, row):
            u = float(_cyc(t, *keys))
            r = dict(row, **(words or {}))
            return REG[name].fn(c, u, _at(u), r)
        return f
    return mk


x("pulse-back-squat")(_pattern("back_squat")(((0.0, 0.0), (0.28, 0.92), (0.37, 0.74), (0.46, 0.92), (0.55, 0.74), (0.64, 0.92), (0.96, 0.0), (1.0, 0.0))))
x("barbell-back-squat-with-deep-partial-squat")(_pattern("back_squat")(((0.0, 0.0), (0.27, 1.0), (0.45, 0.48), (0.63, 1.0), (0.97, 0.0), (1.0, 0.0))))
x("barbell-21s")(_pattern("barbell_curl")(((0.0, 0.0), (0.13, 0.50), (0.26, 0.0), (0.44, 1.0), (0.56, 0.50), (0.68, 1.0), (0.96, 0.0), (1.0, 0.0))))


# ================================================================== small ones that did not match their steps
@x("dumbbell-scaption")
def scaption(c, t, L, row):
    """Straight arms rise in a V, 30 degrees in front of the side line, thumbs up, to shoulder height."""
    a = math.radians(L(8, 94))
    k = _ez(0.0, 0.75, L(0.0, 1.0))

    def mk(sd):
        s = SIDES[sd]

        def f(D, Hp, c_):
            o = np.array([s * math.cos(math.radians(32)), math.sin(math.radians(32)), 0.0])
            d = unit(o * math.sin(a) - Z * math.cos(a) + Y * 0.03)
            th = Y * (1 - k) + Z * k
            return _bend(c, D, Hp, sd, d, unit(d + Y * 0.06), unit(th - d * float(th @ d)))
        return f
    return c.stand(c.feet(w=c.hw * 1.15, toe=8), hk=0.985, pel=(1, 0, 0), arms={sd: mk(sd) for sd in "LR"}, equip=[H("dumbbell", "L"), H("dumbbell", "R")], balance="com", load=0.12)


@x("supine-pallof-press")
def supine_pallof(c, t, L, row):
    """On the back beside a low anchor, knees bent: both hands take the band from the chest straight up and do not let it pull them
    over."""
    k = L(0.0, 1.0)
    an = np.array([-1.15 * c.S, 0.0, 0.16])

    def tgt(D, Hp, c_, sd):
        m, ch = fam.sh_mid(D, Hp, c), c.lmk(D, Hp, "chest")
        sh = fam.shoulder(D, Hp, c, sd)
        lo = np.array([SIDES[sd] * 0.028, ch[1] + 0.02, ch[2] + 0.085])
        hi = m + np.array([SIDES[sd] * 0.028, 0.06, 0.0])
        dx = float(np.linalg.norm((hi - sh)[:2]))
        hi[2] = sh[2] + math.sqrt((c.Lh * 0.98) ** 2 - dx * dx)
        return lo + (hi - lo) * k
    arms = fam.stacked(arm_ik(tgt, (0, -1, 0), (0.9, 0.55, -0.35), curl=0.9), an)
    from .tpl_floor import supine_knees
    fr = supine_knees(c, t, L, row, arms=arms)

    def rig(spec, eq, ex):
        D, Hp = c.torso(spec)
        a = np.array([an[0], fam.sh_mid(D, Hp, c)[1] + 0.10, an[2]])
        return [E("band_anchor", a * np.array([1, 1, 0]), eid="post", h=float(an[2])), seg("bandA", a + Y * 0.012, "gripC", 0.007, "band"), seg("bandB", a - Y * 0.012, "gripC", 0.007, "band")]
    return _with_eq(fr, rig)


@x("band-overhead-pull-apart")
def oh_apart(c, t, L, row):
    """Straight arms overhead with the band: the hands pull it apart and come down to shoulder height behind the head, until it
    touches the back of the neck."""
    k = L(0.0, 1.0)
    a = math.radians(172 - 80 * k)            # from straight up to out at the sides

    def mk(sd):
        s = SIDES[sd]

        def f(D, Hp, c_):
            d = unit(np.array([s * math.sin(a), -0.02 - 0.20 * _ez(0.0, 0.8, k), -math.cos(a)]))
            f_ = d
            q = np.array([0.0, 1.0, 0.0])
            q = unit(q - f_ * float(q @ f_))
            return _bend(c, D, Hp, sd, unit(d + Y * 0.04), f_, unit(s * np.cross(f_, q)))
        return f
    fr = c.stand(c.feet(w=c.hw * 1.2, toe=8), hk=0.985, pel=(0, 0, 0), arms={sd: mk(sd) for sd in "LR"}, balance="com")
    return _with_eq(fr, [seg("bandA", "gripL", "gripR", 0.0065, "band"), seg("bandB", lambda p, D, Hp, cx: p["gripL"] - Z * 0.022, lambda p, D, Hp, cx: p["gripR"] - Z * 0.022, 0.0065, "band")])


@x("barbell-wrist-curl")
def wrist_curl_kneel(c, t, L, row):
    """Kneeling in front of a bench, the forearms across it palms up, the hands over the far edge: the wrists sink and curl the bar
    up."""
    wf = L(-42, 46)
    top = 0.42
    yb = 0.38 * c.S
    legs = {sd: dict(ankle=np.array([SIDES[sd] * 0.13 * c.S, -0.44 * c.S, 0.097]), fdir=np.array([0, -1, -0.15]), fup=np.array([0, 0.15, 1]), pole=np.array([SIDES[sd] * 0.04, 1, -0.05])) for sd in "LR"}

    def mk(sd):
        s = SIDES[sd]

        def f(D, Hp, c_):
            sh = fam.shoulder(D, Hp, c, sd)
            z = top + 0.047
            L1 = c.r.dims[sd]["L1"]
            wr = np.array([s * 0.135 * c.S, yb + 0.15 + 0.045, z + 0.004])
            L2 = float(np.linalg.norm(c.r.joint(f"wrist.{sd}") - c.r.joint(f"lowerarm01.{sd}")))
            el = np.array([s * 0.150 * c.S, wr[1] - math.sqrt(max(L2 ** 2 - (0.015 * c.S) ** 2, 0.01)), z + 0.008])
            ua = unit(el - sh)
            fa = unit(wr - el)
            r = math.radians(wf)
            ang = math.degrees(math.acos(float(np.clip(ua @ fa, -1, 1))))
            return dict(ua=ua, elbow=ang, bend=unit(fa - ua * float(fa @ ua)), thumb=X * s, curl=0.88, fing=unit(Y * math.cos(r) + Z * math.sin(r)))
        return f
    T1 = c.r.dims["R"]["T1"]
    a = math.radians(26)
    fr = c.stand(legs, pz=0.074 + T1 * math.cos(a) + 0.02, py=-T1 * math.sin(a) + 0.01, pel=(40, 0, 0), spine=(18, 0, 0), neck=(4, 0, 0), arms={sd: mk(sd) for sd in "LR"}, balance=None, reach=False, planted=(),
                 equip=[MAT(0.0), H("barbell", "C", "bar", eid="bar", plate_r=0.13), E("bench", (0, yb, 0), R=fam.rz(90), eid="bench", length=1.05, height=top)], settle=[("floor_part", c._region("noarms"), SKIN_FLOOR)])

    def down(spec, D, Hp):
        return spec
    b0 = fr.build

    def build():                       # the elbows lie on the bench: the trunk leans until the upper arms reach it
        spec, eq, ex = b0()
        L1 = c.r.dims["R"]["L1"]
        for _ in range(12):
            D, Hp = c.torso(spec)
            sh = fam.shoulder(D, Hp, c, "R")
            wr_y = yb + 0.15 + 0.045
            L2 = float(np.linalg.norm(c.r.joint("wrist.R") - c.r.joint("lowerarm01.R")))
            el = np.array([0.150 * c.S, wr_y - L2, top + 0.055])
            e = float(np.linalg.norm(el - sh)) - L1
            if abs(e) < 0.004:
                break
            p = spec["pel"]
            spec["pel"] = (p[0] + float(np.clip(e * 95, -6, 6)), 0, 0)
        D, Hp = c.torso(spec)
        for sd in "LR":
            spec["arm"][sd] = mk(sd)(D, Hp, c)
        return spec, eq, ex
    fr.build = build
    return fr


# ---- the same moves with their pause or their pulses
_SQ = ((0.0, 0.0), (0.30, 1.0), (0.60, 1.0), (0.96, 0.0), (1.0, 0.0))
_CU = ((0.0, 0.0), (0.20, 0.60), (0.46, 0.60), (0.60, 1.0), (0.66, 1.0), (0.97, 0.0), (1.0, 0.0))
_BP = ((0.0, 1.0), (0.32, 0.0), (0.60, 0.0), (0.92, 1.0), (1.0, 1.0))
_PU = ((0.0, 0.0), (0.22, 1.0), (0.33, 0.74), (0.44, 1.0), (0.55, 0.74), (0.66, 1.0), (0.96, 0.0), (1.0, 0.0))
x("pause-squat")(_pattern("back_squat")(_SQ))
x("pause-front-squat")(_pattern("front_squat")(_SQ))
x("pause-barbell-lunge")(_pattern("forward_lunge")(_SQ))
x("barbell-pause-curl", "ez-bar-pause-curl")(_pattern("barbell_curl")(_CU))
x("dumbbell-pause-curl", "dumbbell-hammer-pause-curl")(_pattern("db_curl")(_CU))
x("pause-bench-press", "pause-barbell-incline-bench-press", "pause-barbell-decline-bench-press")(_pattern("bench_press")(_BP))
x("pulse-lunge", "band-pulse-lunge")(_pattern("split_squat")(_PU))


# ================================================================== Turkish get-up, all of it
def _angles(R):
    """(pitch, roll, yaw) of a body rotation (see rig.body_rot)."""
    b = math.asin(float(np.clip(R[2, 1], -1, 1)))
    if abs(R[2, 1]) > 0.99995:
        return (-math.degrees(b), 0.0, -math.degrees(math.atan2(R[1, 0], R[0, 0])))
    return (-math.degrees(b), math.degrees(math.atan2(-R[2, 0], R[2, 2])), -math.degrees(math.atan2(-R[0, 1], R[1, 1])))


def _axes(up, right):
    z = unit(np.asarray(up, float))
    r = np.asarray(right, float)
    r = unit(r - z * float(r @ z))
    return np.stack([r, np.cross(z, r), z], axis=1)


def _between(A, B, k):
    from .rig import slerp_rot
    return slerp_rot(B @ A.T, k) @ A


@x("turkish-get-up")
def get_up(c, t, L, row):
    """The bell stays above the right shoulder on a straight arm all the way: up on the left elbow, on the left hand, hips up, the
    left leg sweeps under the body to the knee, the trunk straightens, and the legs stand up; then the same way down (cycle)."""
    u = float(_cyc(t, (0.0, 0.0), (0.02, 0.0), (0.49, 1.0), (0.55, 1.0), (0.98, 0.0), (1.0, 0.0)))
    S = c.S
    T = (0.0, 0.15, 0.27, 0.38, 0.60, 0.745, 0.96)
    hand = np.array([-0.585, -0.115, 0.004]) * np.array([S, S, 1.0])
    P = [(0.0, 0.0, 0.060), (0.0, 0.0, 0.085), (0.0, 0.0, 0.070), (-0.10, 0.01, 0.37), (-0.12, 0.02, 0.525), (-0.10, 0.04, 0.490), (0.02, 0.50, c.pz * 1.004 / S)]
    A = [_axes((0, -1, 0.0), (1, 0, 0)), _axes((-0.45, -0.60, 0.64), (0.80, 0.05, 0.60)), _axes((-0.12, -0.42, 0.90), (0.92, 0.05, 0.38)), _axes((-0.42, -0.55, 0.72), (0.80, -0.05, 0.60)),
         _axes((-0.62, -0.42, 0.62), (0.35, -0.15, 0.92)), _axes((0, 0.02, 1), (1, 0, 0)), _axes((0, 0.02, 1), (1, 0, 0))]
    i = max(0, min(5, next((j for j in range(6) if u <= T[j + 1]), 5)))
    k = _ez(T[i], T[i + 1], u)
    pel = _angles(_between(A[i], A[i + 1], k))
    p = _pch(u, list(zip(T, P))) * S
    sp = _pch(u, list(zip(T, [(0, 0, 0), (12, -6, 0), (8, -4, 0), (0, -4, 0), (6, -12, 0), (0, 0, 0), (0, 0, 0)])))
    nk = _pch(u, list(zip(T, [(6, 0, 0), (10, 0, 16), (-14, 0, 14), (-10, 0, 18), (-6, 0, 30), (-4, 0, 0), (0, 0, 0)])))
    # the left leg: out on the floor, swept under the body to the knee with the toes tucked under, then the foot comes up beside the right one
    zt = float(fam.planted_ankle(c, dict(ball=np.array([0.0, 0.0, SOLE]), surf=0.0, yaw=0, heel=83.0), "L")[0][2])
    an = _pch(u, [(0.0, (-0.34, 0.80, 0.070)), (T[2], (-0.32, 0.80, 0.070)), (T[3], (-0.30, 0.72, 0.085)), (0.48, (-0.17, 0.20, 0.180)), (0.54, (-0.12, -0.12, zt + 0.030)), (T[4], (-0.08, -0.37, zt)), (T[5], (-0.16, -0.40, zt)), (0.79, (-0.165, -0.25, max(0.225, zt + 0.045))), (0.85, (-0.15, 0.04, 0.255)), (T[6], (-0.13, 0.50, 0.086))])
    an = an * np.array([S, S, 1.0])
    F = [(0.0, (-0.1, 0.25, 1.0)), (T[3], (-0.15, 0.45, 0.9)), (0.48, (-0.5, 0.35, 0.10)), (T[4], (0.0, 0.12, -0.99)), (T[5], (0.0, 0.12, -0.99)), (0.80, (0.0, 0.05, -1.0)), (0.88, (0.0, 0.55, -0.80)), (T[6], (0.0, 1.0, 0.0))]
    q = max(0, min(len(F) - 2, next((j for j in range(len(F) - 1) if u <= F[j + 1][0]), len(F) - 2)))
    fd = _turn(F[q][1], F[q + 1][1], _ez(F[q][0], F[q + 1][0], u))
    po = _pch(u, [(0.0, (-0.25, 0.1, 1.0)), (T[3], (-0.3, 0.2, 1.0)), (0.48, (-0.6, 0.6, 0.35)), (0.54, (-0.6, 0.8, 0.0)), (T[4], (-0.25, 1.0, -0.25)), (T[5], (0.0, 1.0, -0.2)), (T[6], (0.0, 1.0, 0.1))])
    up_ = unit(np.cross(X, fd)) if abs(fd[0]) < 0.9 else Z
    legs = {"R": c.foot(0.165 * S, 0.615 * S - c.ball_y, 8), "L": dict(ankle=an, fdir=fd, fup=up_ if u > 0.55 else unit(np.array([0.0, -fd[2], fd[1]]) + 1e-6), pole=po,
                                                       toe=83.0 * _ez(T[4] - 0.05, T[4], u) * (1.0 - _ez(T[5], 0.83, u)))}
    legs["R"]["pole"] = _turn((0.15, 0.5, 1.0), (0.15, 1.0, 0.3), _ez(0.56, 0.84, u))
    free = _ez(0.60, 0.74, u)

    def left(D, Hp, c_):
        sh = fam.shoulder(D, Hp, c, "L")
        if free > 0.999:
            return arm_fk((0.34, 0.05, -1), elbow=12, sides="L")["L"](D, Hp, c)
        h = hand.copy()
        b = _ez(0.0, 0.10, u)
        h = np.array([-0.62 * S, -0.10 * S, 0.004]) * (1 - b) + h * b
        rest = sh + unit(np.array([-0.32, 0.05, -1.0])) * c.Lp * 0.96
        h = h * (1 - free) + rest * free + np.array([0.0, 0.06, 0.05]) * math.sin(math.pi * free)
        v = h - sh
        h = sh + v * min(1.0, c.Lp * 0.99 / max(float(np.linalg.norm(v)), 1e-6))
        fg = unit(np.array([-0.85, 0.55, 0.0]) * (1 - free) + np.array([-0.1, 0.1, -1.0]) * free)
        return dict(palm=h, thumb=unit(np.array([0.35, 1.0, 0.0])), fing=fg, pole=_pch(u, [(0.0, (-0.2, -0.6, 0.4)), (0.08, (0.0, -0.6, -0.8)), (T[1], (0.25, -0.55, -0.9)), (T[2], (-0.4, -1.0, 0.0)), (0.7, (-0.6, -0.8, 0.0)), (1.0, (-0.6, -0.8, 0.0))]), curl=0.06 + 0.2 * free)

    def right(D, Hp, c_):
        return dict(grip=fam.shoulder(D, Hp, c, "R") + Z * c.Lh * 0.975, thumb=unit(-X * 0.70 - Y * 0.70), fing=Z, pole=np.array([0.8, -0.3, -0.2]), curl=0.9)
    fr = c.stand(legs, pz=float(p[2]), px=float(p[0]), py=float(p[1]), pel=pel, spine=tuple(sp), neck=tuple(nk), arms={"R": right, "L": left}, balance=None, reach=False, planted=("R",),
                 equip=[MAT(0.1), H("kettlebell", "R", ("kbr", RACK))], settle=[("floor_part", c._region("noarms"), SKIN_FLOOR)])
    b0 = fr.build

    def build():                                          # while the leg sweeps under the body the foot stays square to its shin
        spec, eq, ex = b0()
        w = _ez(T[3], T[3] + 0.03, u) * (1.0 - _ez(T[4] - 0.03, T[4], u))
        if w > 0:
            D, Hp = c.torso(spec)
            hip, d = c.J(D, Hp, "upperleg01.L"), c.r.dims["L"]
            v = an - hip
            n = min(float(np.linalg.norm(v)), d["T1"] + d["T2"] - 1e-4)
            v = unit(v)
            al = (d["T1"] ** 2 - d["T2"] ** 2 + n * n) / (2 * n)
            side = unit(np.asarray(po, float) - v * float(np.asarray(po, float) @ v))
            kn = hip + v * al + side * math.sqrt(max(d["T1"] ** 2 - al * al, 1e-6))
            sh = unit(an - kn)
            fs = unit(side - sh * float(side @ sh))
            p = math.radians(-10.0 + 8.0 * _ez(T[3], T[4], u))
            l = spec["leg"]["L"]
            l["fdir"] = unit(unit(np.asarray(l["fdir"], float)) * (1 - w) + (fs * math.cos(p) + sh * math.sin(p)) * w)
            l["fup"] = unit(unit(np.asarray(l["fup"], float)) * (1 - w) + (fs * math.sin(p) - sh * math.cos(p)) * w)
        return spec, eq, ex
    fr.build = build
    fr.free_feet_ok = True
    fr.settle_w = float(_pch(u, [(0.0, 1.0), (0.27, 1.0), (0.35, 0.0), (0.56, 0.0), (0.61, 1.0), (0.735, 1.0), (0.80, 0.0), (1.0, 0.0)]))     # lying, sitting and kneeling on the mat; free in between
    return fr


# ================================================================== rows from two standing bells
@x("kettlebell-gorilla-row")
def gorilla_row(c, t, L, row):
    """A wide stance over two bells that stand between the feet, back flat: one bell is rowed to the side of the ribs while the other
    hand presses its bell into the floor."""
    k = L(0.0, 1.0)
    legs = c.feet(w=c.hw * 2.85, toe=30)
    x0, y0, z0 = 0.128, 0.150 * c.S, 0.2455

    def elbow(s, q):                                # back when the arm hangs, then out over the knee and up beside the ribs
        out = (s * 1.0, -0.35, 0.55)
        return _turn((s * 0.35, -1.0, 0.3), out, min(1.0, q / 0.35)) if q < 0.35 else _turn(out, (s * 0.35, -0.6, 1.0), (q - 0.35) / 0.65)

    def tgt(D, Hp, c_, sd):
        s = SIDES[sd]
        lo = np.array([s * x0, y0, z0])
        if sd == "L":
            return lo
        top = c.bp(D, Hp, "spine02", np.array([s * 0.120 * c.S, c.r.joint("spine02")[1] + (0.192 if c.g == "f" else 0.232), c.z_nip - 0.030]))
        return lo * (1 - k) + top * k + np.array([-0.012, 0.03, 0.0]) * math.sin(math.pi * k)
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: unit(np.array([0.0, 1.0, 0.0]) + (D[c.r.bi("spine01")] @ Z * 0.25 if sd == "R" else 0) * k),
                  lambda D, Hp, c_, sd: elbow(SIDES[sd], k if sd == "R" else 0.0), curl=0.88)
    eq = [H("kettlebell", "R", "kb_hang"), E("kettlebell", (-x0, y0, z0), R=fam.rz(90), eid="kbL")]
    return c.stand(legs, hk=0.735 if c.g == "f" else 0.755, pel=(62, 0, -4 * k), spine=(5, 0, 7 * k), neck=(-32, 0, 0), arms=arms, equip=eq, balance="com", load=0.12)


@x("smith-machine-reverse-lunge")
def smith_rev_lunge(c, t, L, row):
    """The bar only goes straight down: both feet stand a little in front of it, one foot steps back and the body sinks between the
    rails until the back knee is just above the floor."""
    k = L(0.0, 1.0)
    fy = 0.15 * c.S
    s = 0.5 - 0.5 * math.cos(math.pi * min(1.0, k / 0.62))                  # the step is done before the knee is down
    legs = {"R": c.foot(c.hw * 0.52, fy, 8), "L": c.foot(-c.hw * 0.52, fy, 8, 56 * s, z=0.085 * math.sin(math.pi * min(1.0, k / 0.62)))}
    legs["L"]["ball"][1] = legs["R"]["ball"][1] * (1 - s) + (-0.485 * c.S) * s
    fr = c.stand(legs, hk=0.975 + (0.555 - 0.975) * k, pel=(2 + 7 * k, 0, 0), neck=(-6 * k, 0, 0), hold="smith_bar", load=0.5, balance=None, planted=("R",),
                 equip=[E("smith", (0, 0, 0), eid="smith")])
    fr.cons.append(("joint", "bar", 1, 0.0))
    return fr


@x("smith-machine-one-arm-upright-row")
def smith_one_arm_row(c, t, L, row):
    """Side-on to the machine: the bar runs past the right hip from front to back, one hand holds its middle; the elbow leads up and
    out and the bar climbs its rails to the height of the chest."""
    u = L(0.0, 1.0)
    xb = 0.285 * c.S
    dx = xb - c.sw / 2
    z0 = c.z_sh - math.sqrt(max((0.985 * c.Lh) ** 2 - dx ** 2, 0.01))
    z1 = c.z_clav - 0.235 * c.S
    g = np.array([xb, 0.015, z0 + (z1 - z0) * u])
    arms = arm_ik(lambda D, Hp, c_, sd: g, (0, 1, 0), lambda D, Hp, c_, sd: np.array([1.0, -0.25 + 0.15 * u, 0.15 + 0.75 * u]), curl=0.9, fing=(0, 0, -1), sides="R")
    arms.update(arm_fk((0.16, 0.02, -1), elbow=12, thumb="neutral", curl=0.35, sides="L"))
    Q = fam.rz(90)
    return c.stand(c.feet(w=c.hw * 1.2, toe=8), pel=(2, 0, 0), spine=(0, -3 * u, 0), arms=arms, balance=None,
                   equip=[E("smith", (xb, 0.0, 0), R=Q, eid="smith"), E("smith_bar", g, R=Q, eid="sbar", dyn=True)])
