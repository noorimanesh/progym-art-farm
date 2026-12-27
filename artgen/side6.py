"""A body that lies on its side (the left one, facing +Y): the hip and the lower leg lie on the mat, the spine bends softly to the side up to
the shoulder, which is held by the propped arm or lies on the mat itself; the upper leg rests on the lower one."""
import math
import numpy as np
from .rig import unit, rot, body_rot
from .poses import SIDES

X, Y, Z = np.eye(3)
KNEES = {"m": 0.112, "f": 0.098}                     # from the middle of one knee to the other when they lie on each other
ANKLES = {"m": 0.092, "f": 0.082}


def _sets(c):
    if "_side_sets" not in c.__dict__:
        r = c.r
        dom = np.asarray(r.W.todense() if hasattr(r.W, "todense") else r.W).argmax(1)
        of = lambda pre, end: np.where(np.isin(dom, [i for i, n in enumerate(r.names) if n.startswith(pre) and n.endswith(end)]))[0]
        c._side_sets = dict(hip=np.concatenate([of(("root", "pelvis"), ""), of(("upperleg01",), ".L")]),
                            thigh=of(("upperleg02",), ".L"), shin=of(("lowerleg", "foot", "toe"), ".L"),
                            arm=of(("upperarm", "lowerarm", "wrist", "metacarpal", "finger", "shoulder"), ".L"))
    return c._side_sets


def _low(c, spec, *names):
    D, Hp, _ = c.r.solve(spec)
    V = c.r.skin(D, Hp)
    return [float(V[_sets(c)[n], 2].min()) for n in names]


def reach_forward(D, c):
    """The lower arm out in front on the mat."""
    R0 = D[c.r.bi("root")]
    return dict(ua=unit(R0 @ np.array([0.0, 1.0, 0.12])), elbow=5, bend=R0 @ Z, thumb=R0 @ X, curl=0.3)


CLAV = {"hand": (0.0, 0.0), "flat": (0.0, 24.0)}       # lying on the shoulder it goes forward, out from under the ribs


def bend(c, kind="hand"):
    """How far (degrees) the spine bends to the side until the hip and the lower arm both lie on the mat.
    kind: "hand" the head in the palm of the lower arm, "flat" the lower arm out in front."""
    memo = c.__dict__.setdefault("_side_bend", {})
    if kind not in memo:
        from .tpl_floor import side_arms
        keep = {k: c.r.__dict__.get(k) for k in ("sec_offsets", "lay")}
        twist = {k: dict(c.r.__dict__.get(k) or {}) for k in ("_twist", "_laid")}
        c.r.sec_offsets = c.r.lay = None

        def f(s):
            spec = dict(pelvis=np.array([0.0, 0.0, 0.5]), pel=(0, -90, 0), spine=(0, s, 0), neck=(0, 0, 0), clav={"L": CLAV[kind]})
            D, Hp, _ = c.r.solve(spec)
            spec["arm"] = {"L": side_arms(c, D, Hp, top=None)["L"] if kind == "hand" else reach_forward(D, c)}
            a, h = _low(c, spec, "arm", "hip")
            return a - h
        sg = 1.0 if f(10.0) > f(-10.0) else -1.0
        lo, hi = 0.0, 40.0
        for _ in range(16):
            m = 0.5 * (lo + hi)
            lo, hi = (m, hi) if f(sg * m) < 0 else (lo, m)
        memo[kind] = sg * 0.5 * (lo + hi)
        c.r.__dict__.update(keep)
        c.r.__dict__.update(twist)
    return memo[kind]


def on_mat(c, spec, leg):
    """The lower leg turned about the hip (up or down only) until the knee or the foot lies on the mat together with the hip."""
    base = {k: spec[k] for k in ("pelvis", "pel", "spine") if k in spec}
    turned = lambda a: {k: (rot(Y, a) @ np.asarray(v, float) if k in ("thigh", "kbend", "fdir", "fup") and not isinstance(v, str) else v) for k, v in leg.items()}
    memo = c.__dict__.setdefault("_side_leg", {})
    key = tuple(tuple(np.round(np.asarray(leg[k], float), 2).tolist()) for k in ("thigh", "kbend", "fdir") if k in leg) + (round(float(leg.get("knee", 0.0)), 1),)
    if key not in memo:
        sec, c.r.sec_offsets = c.r.__dict__.get("sec_offsets"), None

        def f(a):
            g, h, k = _low(c, dict(base, leg={"L": turned(a)}), "shin", "hip", "thigh")
            return g - min(h, k)
        lo, hi = -35.0, 35.0
        for _ in range(16):
            m = 0.5 * (lo + hi)
            lo, hi = (m, hi) if f(m) > 0 else (lo, m)
        memo[key] = 0.5 * (lo + hi)
        c.r.sec_offsets = sec
    return turned(memo[key])


def ends(c, D, Hp, leg):
    """Knee and ankle of the lower leg."""
    d = c.r.dims["L"]
    hip = np.asarray(Hp[c.r.bi("upperleg01.L")], float)
    th = unit(np.asarray(leg["thigh"], float))
    b = np.asarray(leg["kbend"], float)
    b = unit(b - th * float(b @ th))
    k = math.radians(leg.get("knee", 0.0))
    kn = hip + th * d["T1"]
    return kn, kn + (th * math.cos(k) + b * math.sin(k)) * d["T2"]


def stacked(c, D, Hp, leg, over=0.0):
    """The upper leg resting on the lower one (over: that much further apart at the ankles, m)."""
    r, d = c.r, c.r.dims["R"]
    up = D[r.bi("root")] @ X
    kn, an = ends(c, D, Hp, leg)
    hip = np.asarray(Hp[r.bi("upperleg01.R")], float)
    th = unit(kn + up * KNEES[c.g] - hip)
    k2 = hip + th * d["T1"]
    sh = unit(an + up * (ANKLES[c.g] + over) - k2)
    a = math.degrees(math.acos(max(-1.0, min(1.0, float(th @ sh)))))
    out = dict(thigh=th, knee=a, kbend=sh, fdir=np.asarray(leg["fdir"], float))
    if "fup" in leg:
        out["fup"] = np.asarray(leg["fup"], float)
    return out
