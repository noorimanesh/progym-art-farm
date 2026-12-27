"""5.4 moves that had no picture (data/v3/excluded.csv): one function per exercise key, reached through the
templates "x54" (ordinary) and "x54f" (explosive: fast limb whips are part of the move).  Each one draws what
the steps describe, with the equipment the earlier archetype left out.  Registered after tpl_v3."""
from .templates import tpl, E, H, seg, X, Y, Z, np, math, SIDES, rz, REG
from .equipment import rx, ry
from .poses import SOLE, SKIN_FLOOR
from .rig import unit, rot
from . import fam, kit
from .fam import arm_fk, arm_ik
from .tpl_v3 import keyed_stand, _interp

X54 = {}
DOME = 0.21          # top of a balance trainer (dome up) above the floor


def smoother(q):
    """0 before 0, 1 after 1, without a corner between them."""
    q = min(1.0, max(0.0, q))
    return q * q * (3.0 - 2.0 * q)


def x(*keys):
    def deco(fn):
        for k in keys:
            X54[k] = fn
        return fn
    return deco


def _run(c, t, L, row):
    fn = X54.get(row.get("key") or "")
    if fn is None:
        raise KeyError(f"x54: no drawing for {row.get('key')}")
    return fn(c, t, L, row)


@tpl("x54", (80, 8))
def x54(c, t, L, row):
    return _run(c, t, L, row)


@tpl("x54f", (80, 8), fast=True)
def x54f(c, t, L, row):
    return _run(c, t, L, row)


def _keys(K, defaults=None):
    """Fill the optional key values of keyed_stand (heel lifts, planted flags, surfaces)."""
    d0 = {"hL": 0.0, "hR": 0.0, "gL": 1.0, "gR": 1.0, "sL": 0.0, "sR": 0.0}
    d0.update(defaults or {})
    for _, d in K:
        for k, v in d0.items():
            d.setdefault(k, v)
    return K


def _toes(k, far=1.0):
    """Which way a foot points (in the pelvis frame) that leaves the floor out of a plank: on its toes at 0, stretched at 1."""
    q = min(1.0, max(0.0, k / 0.6))
    a = math.radians(14 + (93 * far) * q * q * (3 - 2 * q))
    return np.array([0.0, math.cos(a), -math.sin(a)])


def _with_eq(fr, extra):
    """Frame with more equipment (a list, or a function (spec, eq, ex) -> list)."""
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        more = extra(spec, eq, ex) if callable(extra) else extra
        return spec, list(eq) + list(more), ex
    fr.build = build
    return fr


ARMS_RUN = dict(ua=(0.15, 0.35, -0.9), el=80)
ARMS_DOWN = dict(ua=(0.12, 0.1, -1), el=15)


# ================================================================== side to side over a box / a balance trainer
# ================================================================== hurdle
@x("hurdle-step-over")
def hurdle_step_over(c, t, L, row):
    """Standing beside a low hurdle: the right knee lifts high, the leg steps over and lands far enough on the other side, the left leg
    follows and lands next to it; then back the same way (cycle, front view).  A foot that carries never slides."""
    hh = 0.42 * c.S
    w = c.hw * 0.6
    d, e = 0.20 * c.S, 1.5 * w        # the near foot stands this far from the hurdle, the other one that much farther
    z = c.pz * 0.97
    up = dict(pitch=4, ua=(0.25, 0.0, -0.9), el=60)
    over = (0.05, hh + 0.12)
    A = dict(fL=(-d - e, 0, 0), fR=(-d, 0, 0), pz=z, px=-d - e / 2, **up)
    B = dict(fL=(d, 0, 0), fR=(d + e, 0, 0), pz=z, px=d + e / 2, **up)
    K = _keys([
        (0.00, A), (0.02, A),
        (0.14, dict(A, fR=(-0.02, *over), gR=0, pz=z - 0.025, px=-d - e * 0.75)),
        (0.26, dict(A, fR=(d + e, 0, 0), pz=z - 0.05, px=0.0)),
        (0.375, dict(B, fL=(0.02, *over), gL=0, pz=z - 0.025, px=d + e * 0.75)),
        (0.485, B), (0.52, B),
        (0.635, dict(B, fL=(0.02, *over), gL=0, pz=z - 0.025, px=d + e * 0.75)),
        (0.755, dict(B, fL=(-d - e, 0, 0), pz=z - 0.05, px=0.0)),
        (0.87, dict(A, fR=(-0.02, *over), gR=0, pz=z - 0.025, px=-d - e * 0.75)),
        (0.985, A), (1.00, A),
    ])
    kv = _interp(K, min(t, 0.9999))
    return keyed_stand(c, kv, equip=[E("hurdle", (0, 0.02, 0), R=rz(90), eid="hurdle", h=hh)])


# ================================================================== step / boxes
@x("step-up-to-deficit-reverse-lunge", "bodyweight-step-up-to-deficit-reverse-lunge")
def step_deficit_lunge(c, t, L, row):
    """Standing tall on a low step, the right foot steps back down to the floor into a deep reverse lunge (the
    front foot stays on the step), then drives back up onto the step."""
    sh = 0.18 * c.S
    w = c.hw * 0.5
    db = "dumbbell" in (row.get("equipment") or "")
    K = _keys([
        (0.00, dict(fL=(-w, 0, sh), fR=(w, 0.0, sh), sL=sh, sR=sh, pz=c.pz * 0.99 + sh, py=0.0, pitch=2, **ARMS_DOWN)),
        (0.30, dict(fL=(-w, 0, sh), fR=(w, -0.45 * c.S, 0.08), gR=0, sL=sh, pz=c.pz * 0.9 + sh * 0.6, py=-0.12, pitch=6, **ARMS_DOWN)),
        (1.00, dict(fL=(-w, 0, sh), fR=(w, -0.78 * c.S, 0), hR=70, sL=sh, pz=c.pz * 0.55 + sh * 0.35, py=-0.3 * c.S, pitch=10, **ARMS_DOWN)),
    ])
    kv = _interp(K, min(t, 0.9999))
    from .tpl_v3 import kv_over
    kv_over(c, kv, -0.18, 0.18, sh)
    legs = {}
    for sd in "LR":
        b = np.asarray(kv["f" + sd], float)
        legs[sd] = dict(ball=b + np.array([0, c.ball_y, SOLE]), yaw=6, heel=float(kv["h" + sd]), surf=float(kv["s" + sd]))
    planted = [sd for sd in "LR" if kv["g" + sd] > 0.5]
    eq = [E("step", (0, 0.0, 0), eid="step", height=sh)]
    return c.stand(legs, pz=float(kv["pz"]), py=float(kv["py"]), pel=(float(kv["pitch"]), 0, 0), hold="db_side" if db else "none",
                   arms=None if db else arm_fk((0.15, 0.1, -1), elbow=15), balance=None, reach=False, planted=planted, equip=eq)


@x("2-box-depth-jump")
def two_box_depth_jump(c, t, L, row):
    """Step off the first box, land between the boxes and rebound at once onto the second box; step down
    behind it and walk back (cycle, side view)."""
    bh = 0.4 * c.S
    b1, b2 = -0.6 * c.S, 0.62 * c.S
    w = c.hw * 0.6
    sq = lambda k: c.pz * k
    std = dict(ua=(0.12, 0.1, -1), el=15, neck=0)
    K = _keys([
        (0.00, dict(fL=(-w, b1, bh), fR=(w, b1, bh), sL=bh, sR=bh, pz=sq(0.97) + bh, py=b1, pitch=3, **std)),
        (0.14, dict(fL=(-w, b1, bh), fR=(w, b1 * 0.5, bh * 0.4), gR=0, sL=bh, pz=sq(0.95) + bh * 0.8, py=b1 * 0.78, pitch=6, **std)),
        (0.28, dict(fL=(-w, 0, 0), fR=(w, 0, 0), pz=sq(0.68), py=-0.04, pitch=36, ua=(0.15, -0.5, -0.8), el=12, neck=-18)),
        (0.42, dict(fL=(-w, b2 * 0.45, bh + 0.16), fR=(w, b2 * 0.45, bh + 0.16), gL=0, gR=0, hL=40, hR=40, pz=sq(0.99) + bh + 0.18,
                    py=b2 * 0.5, pitch=8, ua=(0.12, 0.9, 0.35), el=20, neck=-5)),
        (0.56, dict(fL=(-w, b2, bh), fR=(w, b2, bh), sL=bh, sR=bh, pz=sq(0.72) + bh, py=b2 - 0.04, pitch=32, ua=(0.15, 0.8, -0.2), el=25, neck=-15)),
        (0.70, dict(fL=(-w, b2, bh), fR=(w, b2, bh), sL=bh, sR=bh, pz=sq(0.97) + bh, py=b2, pitch=3, **std)),
        (0.85, dict(fL=(-w, b2 * 0.5, bh), fR=(w, b1 * 0.5, bh), sL=bh, sR=bh, pz=sq(0.97) + bh, py=0.0, pitch=3, **std)),
        (1.00, dict(fL=(-w, b1, bh), fR=(w, b1, bh), sL=bh, sR=bh, pz=sq(0.97) + bh, py=b1, pitch=3, **std)),
    ])
    # 0.70 -> 1.00 is the walk back on top of a bridge of the two boxes? no: the athlete steps down and walks
    # back on the floor; drawn as a short stride on the floor between the boxes
    K[6] = (0.85, dict(fL=(-w, 0.05, 0), fR=(w, -0.05, 0), sL=0, sR=0, gL=1, gR=1, hL=0, hR=0, pz=sq(0.97), py=0.0, pitch=3, **std))
    kv = _interp(K, min(t, 0.9999))
    return keyed_stand(c, kv, equip=[E("plyo_box", (0, b1 - 0.02, 0), eid="box1", size=(0.6, 0.5, bh)),
                                     E("plyo_box", (0, b2 + 0.04, 0), eid="box2", size=(0.6, 0.5, bh))])


# ================================================================== dowel moves
def _ext(a, b, d):
    """End point beyond grip a, away from grip b, by d (resolved after solving)."""
    def f(pts, D, Hp, ctx):
        pa, pb = np.asarray(pts[a], float), np.asarray(pts[b], float)
        return pa + unit(pa - pb) * d
    return f


def _dowel(a="gripL", b="gripR", da=0.15, db=0.15):
    """A PVC dowel through both grips, a little longer on each side."""
    return seg("dowel", _ext(a, b, da), _ext(b, a, db), 0.014, "pvc")


@x("dowel-helicopter")
def dowel_helicopter(c, t, L, row):
    """Dowel across the upper back, hands wide on it; the torso turns from side to side (cycle) with the
    hips facing forward."""
    yaw = 45 * math.sin(2 * math.pi * t)
    legs = c.feet(w=c.hw * 1.1, toe=8)
    gw = c.sw * 1.05

    def bar(D, Hp, c_, sd):
        Rb = D[c.r.bi("spine01")]
        return c.lmk(D, Hp, "back_bar") + Rb @ (X * SIDES[sd] * gw - Y * 0.01)
    arms = arm_ik(bar, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([-SIDES[sd], 0.0, 0.0]), lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([SIDES[sd] * 0.2, -0.3, -1]),
                  curl=0.9, fing=lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([SIDES[sd] * 0.35, 0.0, 1.0]))
    return c.stand(legs, hk=0.99, pel=(4, 0, yaw * 0.2), spine=(0, 0, yaw * 0.8), neck=(0, 0, yaw * 0.1), arms=arms,
                   balance="com", equip=[_dowel(da=0.12, db=0.12)])


@x("hip-hinge")
def hip_hinge(c, t, L, row):
    """Dowel held vertically along the spine (right hand behind the neck, left hand at the low back); the hips
    push back with soft knees until the torso is near horizontal, the dowel touching head, upper back and
    sacrum the whole way."""
    hinge = L(4, 70)
    legs = c.feet(w=c.hw * 0.9, toe=6)
    J = c.r.joint
    nape = c.lm["nape"][1]
    sac = np.array([0.0, J("root")[1] - 0.13, c.z_hip + 0.07])

    def top(D, Hp, c_, sd):
        return c.bp(D, Hp, "neck01", nape + np.array([0.0, -0.06, -0.02]))

    def low(D, Hp, c_, sd):
        return c.bp(D, Hp, "root", sac + np.array([0.0, -0.05, 0.0]))
    armR = arm_ik(top, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ Z, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([1, 0.2, 0.3]), curl=0.9, sides="R")
    armL = arm_ik(low, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ Z, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([-1, -0.2, -0.4]), curl=0.9, sides="L")
    arms = dict(armR, **armL)
    fr = c.stand(legs, hk=L(0.995, 0.94), pel=(hinge, 0, 0), spine=(L(0, -4), 0, 0), neck=(L(0, -8), 0, 0), arms=arms,
                 balance="com")
    return _with_eq(fr, [_dowel("gripR", "gripL", 0.22, 0.2)])


@x("dowel-triceps-stretch")
def dowel_triceps(c, t, L, row):
    """Right hand behind the head holding the top of a dowel that hangs down the back; the left hand behind the
    back pulls the bottom end down, so the right elbow points up and the triceps stretches."""
    legs = c.feet(w=c.hw * 0.9, toe=8)
    pull = L(0.0, 1.0)
    J = c.r.joint
    nape = c.lm["nape"][1]
    mid = np.array([0.0, J("spine03")[1] - 0.14, J("spine03")[2] - 0.02])

    def topg(D, Hp, c_, sd):
        return c.bp(D, Hp, "neck01", nape + np.array([0.035, -0.08, -0.06 - 0.03 * pull]))

    def lowg(D, Hp, c_, sd):
        return c.bp(D, Hp, "spine03", mid + np.array([0.03, -0.02, -0.05 - 0.05 * pull]))
    armR = arm_ik(topg, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ -Z, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([0.3, 0.3, 1]), curl=0.9, sides="R")
    armL = arm_ik(lowg, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ Z, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([-0.8, -0.1, -0.8]), curl=0.9, sides="L")
    fr = c.stand(legs, hk=0.995, pel=(2, 0, 0), neck=(-6, 0, 0), arms=dict(armR, **armL), balance="com")
    return _with_eq(fr, [_dowel("gripR", "gripL", 0.1, 0.12)])


@x("overhead-dowel-shoulder-stretch")
def oh_dowel_stretch(c, t, L, row):
    """Dowel in a very wide overhand grip, arms straight overhead; the arms ease back behind the head while
    the ribs stay down (front-quarter view)."""
    legs = c.feet(w=c.hw * 0.9, toe=8)
    back = L(0.0, 1.0)

    def g(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, sd)
        d = unit(np.array([SIDES[sd] * 0.55, -0.45 * back, 1.0]))
        return sh + d * c.Lh * 0.97
    arms = arm_ik(g, lambda D, Hp, c_, sd: -Y, (0, -1, 0.2), curl=0.85, fing=(0, 0, 1))
    fr = c.stand(legs, hk=0.995, pel=(1, 0, 0), arms=arms, balance="com")
    return _with_eq(fr, [_dowel(da=0.12, db=0.12)])


@x("dowel-forearm-stretch")
def dowel_forearm(c, t, L, row):
    """Right hand holds a dowel by its middle, upright beside the body, forearm forward; the hand turns the
    dowel forward (and back) so the forearm rotates and stretches."""
    legs = c.feet(w=c.hw * 0.9, toe=8)
    rot = L(0.0, 1.0)

    def g(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, "R")
        return sh + np.array([0.12, 0.28, -0.3])
    # the fist points forward; the dowel tilts forward with the forearm's turn (radius over ulna)
    a = math.radians(-80 * rot)
    th = np.array([0.0, math.sin(-a) * 0.0, 1.0])
    thumb = unit(np.array([0.0, -math.sin(a), math.cos(a)]))
    armR = arm_ik(g, lambda D, Hp, c_, sd, thumb=thumb: thumb, (0.6, -0.2, -1), curl=0.9, sides="R")
    armL = arm_fk((0.08, 0.05, -1), elbow=12, sides="L")
    fr = c.stand(legs, hk=0.995, pel=(2, 0, 0), arms=dict(armR, **armL), balance="com")

    def stick(pts, D, Hp, ctx, k):
        g0 = np.asarray(pts["gripR"], float)
        return g0 + thumb * 0.42 * k
    return _with_eq(fr, [seg("dowel", lambda p, D, Hp, cx: stick(p, D, Hp, cx, 1.0), lambda p, D, Hp, cx: stick(p, D, Hp, cx, -1.0), 0.014, "pvc")])


# ================================================================== side planks
from .rig import body_rot  # noqa: E402
from .poses import SKIN_FLOOR  # noqa: E402

SP_TILT = {"m": 5.7, "f": 3.6}
SP_LEG = {"m": 1.58, "f": 1.5}


def side_plank_x(c, t, L, drop=0.0, elev=0.06, knees=False, top_arm="hip", top_leg=0.0, hand_h=0.0, feet_h=0.0,
                 equip=(), hand="forearm", leg_fn=None, arms_extra=None):
    """Side plank on the right forearm (or hand), left side up, facing +Y.
    drop: degrees the hips sink toward the floor (the torso tips about the propped shoulder, the legs turn back up);
    hand_h: the forearm on a support this high; feet_h: the top foot on a support this high (bench, straps);
    top_arm: 'hip' | 'up' | callable arm spec; top_leg: lift of the top leg (0..0.6)."""
    sh_r = c.r.joint("upperarm01.R")
    an_r = c.r.joint("foot.R")
    kn_r = c.r.joint("lowerleg01.R")
    straight_arm = hand == "hand"
    sz = (c.Lpf * 0.97 if straight_arm else c.r.dims["R"]["L1"] + 0.05) + hand_h
    if knees:
        blen, az = abs(sh_r[2] - kn_r[2]), 0.06
    else:
        blen, az = abs(sh_r[2] - an_r[2]), 0.07 + feet_h
    ang = math.degrees(math.asin(max(-0.99, min(0.99, (sz - az) / blen))))
    roll = 90 - ang - SP_TILT.get(c.g, 5.0) - drop
    R = body_rot(0, roll, 0)
    S = np.array([0.0, 0.0, sz])
    pel = S - R @ (sh_r - c.r.pc_rest) + np.array([0, 0, elev])
    if straight_arm:
        arms = {"R": lambda D, Hp, c_: dict(ua=-Z, elbow=4, bend=Y, thumb=Y, curl=0.1, fing=Y * 0.3 + X)}
    else:
        arms = {"R": lambda D, Hp, c_: dict(ua=-Z, elbow=94.5, bend=Y, thumb=Z, curl=0.3, fing=Y + X * 0.3)}
    if top_arm == "up":
        arms.update(arm_fk((0.05, 0.0, 1.0), elbow=5, thumb="fwd", world=False, sides="L"))
    elif callable(top_arm):
        arms["L"] = top_arm
    else:
        arms.update(fam.hand_on_hip(c))
    if arms_extra:
        arms.update(arms_extra)

    def lfk(sd, D):
        R0 = D[c.r.bi("root")]
        lift = top_leg if sd == "L" else 0.0
        lift += math.tan(math.radians(drop * SP_LEG[c.g]))
        if leg_fn:
            out = leg_fn(sd, D, lift)
            if out is not None:
                return out
        d = R0 @ -Z
        return dict(thigh=unit(R0 @ np.array([0.0 - lift, 0.0, -1])), knee=90 if knees else 3, kbend=R0 @ -Y,
                    fdir=unit(np.array([d[0], d[1], 0.0]) * 0.75 - Y * 0.65) if knees else R0 @ (Y * 0.6 - Z * 0.8))       # (knees bent: the foot lies level behind the shin)
    fr = c.stand({}, pz=pel[2], py=pel[1], px=pel[0], pel=(0, roll, 0), arms=arms, balance=None, reach=False,
                 equip=[SP_MAT(c) if hand_h == 0 and feet_h == 0 else E("mat", (0, 0.0, 0), eid="mat")] + list(equip), planted=())
    b0 = fr.build
    down = {}

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        spec["leg"] = {sd: lfk(sd, D) for sd in "LR"}
        if hand_h == 0 and feet_h == 0:
            if "a" not in down:
                down["a"] = _leg_down(c, spec, knees)
            for sd in "LR":
                spec["leg"][sd] = _turned_y(spec["leg"][sd], down["a"])
        return spec, eq, ex
    fr.build = build
    fr.settle = [("floor", SKIN_FLOOR)]
    fr.sp_R, fr.sp_S = R, S            # for placing a support under the feet
    return fr


def SP_MAT(c):
    """The mat of a side plank lies along the body."""
    return dict(E("mat", (-0.50 * c.S, 0.10, 0), R=rz(90), eid="mat"), fixed=True)


def _turned_y(L, a):
    """An FK leg turned about its hip in the plane of the body (a side plank seen from the front), degrees."""
    q = rot(Y, a)
    return {k: (q @ np.asarray(v, float) if k in ("thigh", "kbend", "fdir", "fup") and v is not None and not isinstance(v, str) else v) for k, v in L.items()}


def _leg_down(c, spec, knees):
    """The turn with which the lower (right) leg reaches the floor the propped arm lies on: the foot, or the knee and the shin."""
    r = c.r
    memo = c.__dict__.setdefault("_sp_sets", {})
    if not memo:
        dom = np.asarray(r.W.todense() if hasattr(r.W, "todense") else r.W).argmax(1)
        of = lambda *pre: np.where(np.isin(dom, [i for i, n in enumerate(r.names) if n.startswith(pre) and n.endswith(".R")]))[0]
        near = np.where(np.linalg.norm(np.asarray(r.verts, float) - r.joint("lowerleg01.R"), axis=1) < 0.09)[0]
        memo.update(arm=of("lowerarm", "wrist", "metacarpal", "finger"), foot=of("foot", "toe", "lowerleg02"), knee=np.union1d(near, of("lowerleg", "foot", "toe")))
    ix = memo["knee" if knees else "foot"]

    def f(a):
        q = dict(spec, leg={"R": _turned_y(spec["leg"]["R"], a)}, arm={"R": spec["arm"]["R"]})
        D, Hp, _ = r.solve(q)
        z = r.skin(D, Hp)[:, 2]
        return float(z[ix].min() - z[memo["arm"]].min())
    sg = 1.0 if f(-12.0) > f(12.0) else -1.0               # (which way turns the leg down)
    lo, hi = -25.0, 25.0
    if f(sg * hi) > 0:
        return sg * hi
    if f(sg * lo) < 0:
        return sg * lo
    for _ in range(14):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if f(sg * m) > 0 else (lo, m)
    return sg * 0.5 * (lo + hi)


def _sp_ankle(c, R, S, sd="L"):
    """Where the ankle of a straight-leg side plank is (before solving)."""
    return S + R @ (c.r.joint(f"foot.{sd}") - c.r.joint("upperarm01.R"))


@x("side-plank-hip-dip")
def sp_hip_dip(c, t, L, row):
    """Side plank on the forearm, feet stacked: the hips lower slowly toward the floor and lift back up."""
    return side_plank_x(c, t, L, drop=L(0.0, 30.0), elev=L(0.06, 0.0))


@x("side-plank-with-knees-bent")
def sp_knees(c, t, L, row):
    """Side plank on the forearm with both knees bent 90 degrees and resting on the floor, hips lifting from the
    floor until the body is straight from head to knees."""
    return side_plank_x(c, t, L, drop=L(20.0, 0.0), elev=L(0.0, 0.05), knees=True)


@x("balance-trainer-side-star-plank")
def bt_side_star(c, t, L, row):
    """Lower hand in the middle of the flat side of an upturned balance trainer, arm straight; the top arm
    reaches to the ceiling and the top leg lifts (star)."""
    hh = 0.25
    fr = side_plank_x(c, t, L, hand="hand", hand_h=hh, top_arm="up", top_leg=L(0.0, 0.55),
                      equip=[E("bosu", (0, 0.02, hh), R=rx(180), eid="bosu")])
    return fr


@x("copenhagen-plank")
def copenhagen(c, t, L, row):
    """Side plank on the forearm with the top leg resting on a bench at the ankle; the hips lift until the body
    is straight, the bottom leg hangs under the bench."""
    bh = 0.44
    fr0 = side_plank_x(c, 0.0, lambda a, b: a, feet_h=bh - 0.07)
    ank = _sp_ankle(c, fr0.sp_R, fr0.sp_S, "L")

    def leg(sd, D, lift):
        if sd != "R":
            return None
        R0 = D[c.r.bi("root")]
        return dict(thigh=unit(R0 @ np.array([0.45, 0.05, -1])), knee=12, kbend=R0 @ -Y, fdir=R0 @ (Y * 0.6 - Z * 0.8))
    return side_plank_x(c, t, L, feet_h=bh - 0.07, drop=0.0, elev=L(0.0, 0.04), leg_fn=leg,
                        equip=[E("bench", (ank[0] - 0.05, 0.0, 0), eid="bench", height=bh, length=0.9)])


@x("suspension-hip-drop")
def susp_hip_drop(c, t, L, row):
    """Feet stacked in the suspension cradles about 30 cm off the floor, side plank on the forearm: the hips
    sink a few centimetres toward the floor and lift back."""
    fh = 0.32
    fr0 = side_plank_x(c, 0.0, lambda a, b: a, feet_h=fh)
    ank = _sp_ankle(c, fr0.sp_R, fr0.sp_S, "L")
    anchor = np.array([ank[0] - 0.35, 0.0, 2.4])
    fr = side_plank_x(c, t, L, feet_h=fh, drop=L(0.0, 14.0), elev=L(0.05, 0.0))

    def foot(sd):
        return lambda pts, D, Hp, cx: np.asarray(Hp[c.r.bi(f"foot.{sd}")], float)
    return _with_eq(fr, lambda spec, eq, ex: [dict(E("trx_anchor", anchor * np.array([1, 1, 0]), eid="trx", h=2.4), fit=False),
                                              seg("strapL", anchor, foot("L"), 0.012, "strap"), seg("strapR", anchor, foot("R"), 0.012, "strap")])


@x("band-side-plank-row")
def band_sp_row(c, t, L, row):
    """Side plank on the forearm facing a low band anchor in front; the top hand rows the band, elbow driving
    back until the hand reaches the chest."""
    u = L(0.0, 1.0)
    anchor = np.array([0.0, 1.1, 0.12])

    def arm(D, Hp, c_):
        sh = fam.shoulder(D, Hp, c, "L")
        Rb = D[c.r.bi("spine01")]
        reach = sh + unit(anchor - sh) * c.out(0.0, Rb.T @ unit(anchor - sh))
        rowed = sh + Rb @ np.array([-0.07, 0.03, -0.27]) * c.S          # beside the ribs, not in them
        g = reach * (1 - u) + rowed * u + Rb @ np.array([-0.05, 0.05, 0.0]) * math.sin(math.pi * u)
        return dict(grip=g, thumb=Rb @ Z, pole=Rb @ np.array([-0.35, -1.0, -0.2]), curl=0.9)
    fr = side_plank_x(c, t, L, top_arm=arm)
    return _with_eq(fr, [E("band_anchor", anchor * np.array([1, 1, 0]) + np.array([0, 0.05, 0]), eid="post", h=anchor[2]),
                         seg("band", anchor, ("gripL", (0, 0, 0)), 0.008, "band")])


@x("balance-trainer-star-plank-knee-to-elbow")
def bt_star_knee(c, t, L, row):
    """Side plank with the lower hand on the flat side of an upturned balance trainer: from a star (top arm up,
    top leg lifted) the top knee and top elbow come together over the hips, then open again."""
    hh = 0.25
    k = L(0.0, 1.0)

    def arm(D, Hp, c_):
        Rb = D[c.r.bi("spine01")]
        up = dict(ua=Rb @ unit(np.array([-0.05, 0.0, 1.0])), elbow=5, bend=Rb @ Y, thumb="fwd", curl=0.3)
        if k < 1e-3:
            return up
        return dict(ua=Rb @ unit(np.array([-0.35 * k, 0.15 * k, 1.0 - 1.2 * k])), elbow=5 + 110 * k, bend=Rb @ Y, thumb="fwd", curl=0.5)

    def leg(sd, D, lift):
        if sd != "L":
            return None
        R0 = D[c.r.bi("root")]
        return dict(thigh=unit(R0 @ np.array([-0.55 * (1 - k) - 0.2 * k, 0.75 * k, -1.0 + 0.5 * k])), knee=4 + 100 * k, kbend=R0 @ -Y,
                    fdir=R0 @ (Y * 0.6 - Z * 0.8))
    return side_plank_x(c, t, L, hand="hand", hand_h=hh, top_arm=arm, leg_fn=leg,
                        equip=[E("bosu", (0, 0.02, hh), R=rx(180), eid="bosu")])


# ================================================================== front planks
def _roll_body(fr, roll, spine_k=0.7):
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        p = spec.get("pel", (0, 0, 0))
        spec["pel"] = (p[0], p[1] + roll, p[2])
        s = spec.get("spine", (0, 0, 0))
        spec["spine"] = (s[0], s[1] - roll * spine_k, s[2])
        return spec, eq, ex
    fr.build = build
    return fr


@x("plank-hip-dip")
def plank_hip_dip(c, t, L, row):
    """Forearm plank, feet together: the hips turn so one hip moves toward the floor while the shoulders stay
    still (alternating sides)."""
    fr = fam.plank(c, elbows=True, feet_w=0.1 * c.S, equip=[E("mat", (0, -0.4, 0), eid="mat")], hands_on=True)
    return _roll_body(fr, L(0.0, 24.0), 0.8)


@x("plank-surrender")
def plank_surrender(c, t, L, row):
    """Forearm plank: one knee lowers gently to the floor, then presses back up (alternating lead leg)."""
    k = L(0.0, 1.0)
    fr = fam.plank(c, elbows=True, feet_w=0.16 * c.S, equip=[E("mat", (0, -0.4, 0), eid="mat")], hands_on=True, hip_raise=-0.012 * k)
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        R = dict(spec["leg"]["R"])
        q = "ball" if "ball" in R else "ankle"
        R[q] = np.asarray(R[q], float) + Y * 0.050 * c.S * k              # the toes stay on the floor, the knee sinks to it
        R["pole"] = np.array([0.02, -0.05, -1.0])
        spec["leg"]["R"] = R
        return spec, eq, ex
    fr.build = build
    fr.planted = ["L"]
    return fr


@x("mini-band-around-the-world-plank")
def miniband_atw(c, t, L, row):
    """Forearm plank with a mini band round the ankles: one foot steps out wide to the side and comes back,
    then the other (alternating)."""
    k = L(0.0, 1.0)

    def out(R0, q):
        return dict(thigh=R0 @ unit(np.array([0.03 + 0.45 * q, 0.0, -1.0])), knee=4 + 10 * math.sin(math.pi * q), kbend=R0 @ np.array([0, -1, 0]), fdir=R0 @ _toes(q, 0.55))
    fr = fam.leaving(c, fam.plank(c, elbows=True, feet_w=0.14 * c.S, equip=[E("mat", (0, -0.4, 0), eid="mat")], hands_on=True), k, out)

    def band(spec, eq, ex):
        def ank(sd):
            return lambda pts, D, Hp, cx: np.asarray(Hp[c.r.bi(f"foot.{sd}")], float) + np.array([0, 0.0, 0.02])
        return [seg("mbA", ank("L"), ank("R"), 0.012, "band")]
    return _with_eq(fr, band)


@x("stir-the-pot")
def stir_pot(c, t, L, row):
    """Forearms on a stability ball, toes on the floor, body straight: the forearms draw small circles on the
    ball (cycle)."""
    a = 2 * math.pi * t
    hy = 0.07 * math.cos(a)
    bh = 0.58
    fr = fam.plank(c, elbows=True, hands_h=bh, hand_y=hy, feet_w=0.3 * c.S, equip=[E("mat", (0, -0.6, 0), eid="mat"),
                   E("stability_ball", (0.0, -0.02, 0), eid="ball")], hands_on=True)
    return _roll_body(fr, 6 * math.sin(a), 0.3)


@x("suspension-bodysaw")
def susp_bodysaw(c, t, L, row):
    """Toes in the suspension cradles about 30 cm off the floor, forearm plank: the forearms push the body back
    and forth (the shoulders move behind the elbows and back over them)."""
    d = L(0.0, 0.19 * c.S)
    fh = 0.3
    up = c.r.dims["R"]["L1"]
    dz = up - math.sqrt(max(up * up - d * d, 0.0))              # the elbows stay where they are: the shoulders sink a little on the way back

    def straight(sd):
        def f(D):
            R0 = D[c.r.bi("root")]
            return dict(thigh=unit(R0 @ np.array([SIDES[sd] * 0.02, 0.0, -1.0])), knee=2, kbend=R0 @ np.array([0, -1, 0]), fdir=np.array([0, -0.25, -1.0]))
        return f
    fr = fam.plank(c, elbows=True, feet_h=fh, equip=[E("mat", (0, -0.4, 0), eid="mat")], hands_on=True, legs_over={sd: straight(sd) for sd in "LR"})
    b0 = fr.build

    def build():
        lean = math.degrees(math.asin(dz / (1.3 * c.S)))
        spec, eq, ex = b0()
        spec["pelvis"] = np.asarray(spec["pelvis"], float) + np.array([0, -d, -0.62 * dz])
        spec["pel"] = (spec["pel"][0] + lean, 0, 0)
        D, _ = c.torso(spec)
        spec["leg"] = {sd: straight(sd)(D) for sd in "LR"}
        return spec, eq, ex
    fr.build = build
    fr.cons.append(("joint", "upperarm01.R", 2, up - dz + 0.09))
    anchor = np.array([0, -1.0 * c.S - 0.2, 2.4])

    def straps(spec, eq, ex):
        def foot(sd):
            return lambda pts, D, Hp, cx: np.asarray(Hp[c.r.bi(f"foot.{sd}")], float) + np.array([0, -0.04, 0.03])
        return [dict(E("trx_anchor", anchor * np.array([1, 1, 0]), eid="trx", h=2.4), fit=False),
                seg("strapL", anchor, foot("L"), 0.012, "strap"), seg("strapR", anchor, foot("R"), 0.012, "strap")]
    return _with_eq(fr, straps)


@x("balance-trainer-leg-crossover-plank")
def bt_leg_crossover(c, t, L, row):
    """Straight-arm plank with the hands on the edges of an upturned balance trainer: one leg crosses under the
    body and the toes tap the floor past the other foot (alternating)."""
    hh = 0.25
    k = L(0.0, 1.0)

    def cross(R0, q):
        return dict(thigh=R0 @ unit(np.array([-0.45 * q, 0.32 * q, -1.0])), knee=4 + 18 * q, kbend=R0 @ np.array([0, -1, 0]), fdir=R0 @ _toes(q))
    fr = fam.plank(c, down=0.0, lock=-1.2, hand_w=0.5, hands_h=hh, feet_w=0.24 * c.S, hands_on=True, hip_raise=0.03 * k,
                   equip=[E("mat", (0, -0.4, 0), eid="mat"), E("bosu", (0, 0.0, hh), R=rx(180), eid="bosu")])
    fr.cons.append(("reach_arms", -Z, ["L", "R"]))
    return fam.leaving(c, fr, k, cross)


# ================================================================== push-ups
MATP = lambda: E("mat", (0, -0.4, 0), eid="mat")


@x("deficit-push-up")
def deficit_push_up(c, t, L, row):
    """Hands on two blocks a little wider than the shoulders: the chest lowers a little below the level of the
    hands."""
    hh = 0.12
    hw = c.sw * 1.3
    eq = [E("plyo_box", (SIDES[sd] * hw / 2, 0.0, 0), eid=f"blk{sd}", size=(0.13, 0.22, hh)) for sd in "LR"]
    return fam.plank(c, down=L(0.0, 1.32), hand_w=hw, hands_h=hh, equip=[MATP()] + eq, neck=(-10, 0, 0), hands_on=True)


@x("alternating-medicine-ball-push-up")
def alt_medball_push_up(c, t, L, row):
    """One hand on a medicine ball, the other on the floor: a push-up with the uneven hands (the next rep rolls
    the ball to the other hand; alternating)."""
    br = 0.115
    top = 2 * br + 0.004

    def hand_ball(D, Hp, c_, sd):
        return np.array([c.sw * 0.62, 0.0, top])
    arms_over = arm_ik(hand_ball, (-1, 0.15, 0), (0.25, -1.0, 0.25), curl=0.3, key="palm", fing=(0, 1, 0), sides="R")
    fr = fam.plank(c, down=L(0.0, 0.8), hands_h=top * 0.5, equip=[MATP(), E("medball", (c.sw * 0.62, 0.0, br), eid="mb")],
                   neck=(-10, 0, 0), hands_on=True, arms_over=arms_over, feet_w=0.3 * c.S)
    return _roll_body(fr, -6.0, 0.5)


@x("band-push-up")
def band_push_up(c, t, L, row):
    """A band across the upper back, its ends pinned under the palms: a full push-up against it."""
    fr = fam.plank(c, down=L(0.0, 1.0), equip=[MATP()], neck=(-10, 0, 0), hands_on=True)

    def band(spec, eq, ex):
        def back(sd):
            def f(pts, D, Hp, cx):
                Rb = D[c.r.bi("spine01")]
                return np.asarray(c.lmk(D, Hp, "back_bar"), float) + Rb @ (X * SIDES[sd] * 0.17 - Y * 0.03)
            return f

        def palm(sd):
            return lambda pts, D, Hp, cx: np.asarray(pts["grip" + sd], float) + np.array([0, 0, -0.02])
        return [seg("bandL", palm("L"), back("L"), 0.01, "band"), seg("bandR", palm("R"), back("R"), 0.01, "band"),
                seg("bandC", back("L"), back("R"), 0.01, "band")]
    return _with_eq(fr, band)


def _strap_lean(c, t, L, down, hands_h=0.95):
    """Leaning push-up in suspension straps: feet on the floor, hands in the handles held about hip height."""
    fr = fam.plank(c, down=down, hands_h=hands_h, feet_w=0.24 * c.S, equip=[], neck=(-6, 0, 0), hands_on=True,
                   fingers="fwd")
    anchor = np.array([0.0, -0.75, 2.45])          # behind the athlete: the straps come over the shoulders
    b0 = fr.build

    def build():                                   # fists on the handles, in line with the forearms
        spec, eq, ex = b0()
        for sd in "LR":
            a = spec["arm"][sd]
            if "palm" in a:
                D, Hp = c.torso(spec)
                p = np.asarray(a["palm"], float)
                spec["arm"][sd] = dict(grip=p + unit(p - fam.shoulder(D, Hp, c, sd)) * (c.Lh - c.Lpf - 0.002), thumb=np.array([-SIDES[sd], 0.0, 0.0]), pole=a["pole"], curl=0.9)
        return spec, eq, ex
    fr.build = build
    return _with_eq(fr, [dict(E("trx_anchor", anchor * np.array([1, 1, 0]), eid="trx", h=2.45), fit=True),
                         seg("strapL", anchor, ("gripL", (0, 0, 0)), 0.012, "strap"),
                         seg("strapR", anchor, ("gripR", (0, 0, 0)), 0.012, "strap")])


@x("suspension-push-up-plus")
def susp_push_up_plus(c, t, L, row):
    """Body leaning forward on the straps, arms straight: the chest lowers between the handles and pushes back
    up, and at the top the handles push further away (shoulder blades spread)."""
    return _strap_lean(c, t, L, L(0.0, 0.85), hands_h=0.72)


@x("suspension-scapular-push-up")
def susp_scap_push_up(c, t, L, row):
    """Leaning on the straps with straight arms: only the shoulder blades move (the chest sinks a little, then
    the handles push away)."""
    return _strap_lean(c, t, L, L(0.0, 0.14), hands_h=0.72)


# ================================================================== squats
@x("balance-trainer-lateral-dome-squat")
def bt_lateral_dome_squat(c, t, L, row):
    """Side-on to the trainer, the near (right) foot on the middle of the dome and the left foot on the floor:
    a squat to near-parallel thighs (front view)."""
    w = 0.3 * c.S
    legs = {"L": c.foot(-w, 0, 12), "R": dict(c.foot(w, 0, 12), ball=np.array([w, c.ball_y, DOME + SOLE]), surf=DOME)}
    return c.stand(legs, pz=L(c.pz * 0.98, c.pz * 0.66) + DOME * 0.5, px=w * 0.12, pel=(L(4, 30), L(-6, -3), 0), hold="clasp",
                   balance="com", equip=[E("bosu", (w, -0.04, 0), eid="bosu")])


@x("machine-squat", "pendulum-squat")
def machine_squat(c, t, L, row):
    """Back against the pad, shoulders under the top pads, feet on the platform: the body travels down the
    machine's path (the hack-squat drawing)."""
    return REG["hack_squat_machine"].fn(c, t, L, row)


@x("belt-squat")
def belt_squat(c, t, L, row):
    """Belt round the hips, the plates hang from it on a chain between two platforms and go down and up with the hips; one foot on each
    platform, hands on the handles in front all the way: an upright squat."""
    from .tpl_v3 import _bone_pt
    S, r = c.S, c.r
    ph = 0.30
    w = max(c.hw * 1.35, 0.285)
    legs = {sd: dict(ball=np.array([SIDES[sd] * w, c.ball_y, ph + SOLE]), yaw=16, heel=0, surf=ph) for sd in "LR"}
    rail_h, ry = ph + 0.99 * S, 0.40 * S

    def rail(D, Hp, c_, sd):
        return np.array([SIDES[sd] * 0.30 * S, ry, rail_h + 0.012])
    arms = arm_ik(rail, lambda D, Hp, c_, sd: -SIDES[sd] * X, (0.55, -0.55, -1), curl=0.9, fing=(0, 1, 0.1))
    fr = c.stand(legs, pz=L(c.pz * 0.985, c.pz * 0.62) + ph, py=L(-0.01, -0.10 * S), pel=(L(3, 20), 0, 0), neck=(L(0, -8), 0, 0), arms=arms,
                 balance=None, reach=True, equip=[E("plyo_box", (SIDES[sd] * (0.17 + 0.15), 0.03, 0), eid=f"plat{sd}", size=(0.30, 0.46, ph)) for sd in "LR"] +
                 [seg(f"post{sd}", np.array([SIDES[sd] * 0.50 * S, ry, 0.03]), np.array([SIDES[sd] * 0.50 * S, ry, rail_h]), 0.024, "frame") for sd in "LR"] +
                 [seg(f"rail{sd}", np.array([SIDES[sd] * 0.515 * S, ry, rail_h]), np.array([SIDES[sd] * 0.20 * S, ry, rail_h]), 0.016, "rubber") for sd in "LR"] +
                 [seg("foot0", np.array([-0.55 * S, ry, 0.03]), np.array([0.55 * S, ry, 0.03]), 0.03, "frame")])
    zb = c.z_hip + 0.075 * S                                              # the belt lies round the hips, low in front
    v = r.verts
    m = (np.abs(v[:, 2] - zb) < 0.015) & (np.abs(v[:, 0]) < 0.25)
    xr = float(np.abs(v[m, 0]).max()) + 0.014
    y0, y1 = float(v[m, 1].min()) - 0.014, float(v[m, 1].max()) + 0.014
    yc, yr = 0.5 * (y0 + y1), 0.5 * (y1 - y0)
    ring = [np.array([xr * math.cos(a), yc + yr * math.sin(a), zb]) for a in np.linspace(math.radians(140), math.radians(400), 15)]      # open in front

    def hang(pts, D, Hp, cx):                                             # the ring under the front of the belt: the load hangs straight down
        a = 0.5 * (_bone_pt(c, "root", ring[0])(pts, D, Hp, cx) + _bone_pt(c, "root", ring[-1])(pts, D, Hp, cx))
        return a + np.array([0.0, 0.055, -0.15 * S])
    drop = (c.pz * 0.985 + 0.075 * S - 0.15 * S + ph) - 0.44               # at the top the plates hang between the ankles

    def chain(spec, eq, ex):
        at = lambda z: (lambda pts, D, Hp, cx: hang(pts, D, Hp, cx) - Z * z)      # noqa: E731
        out = [dict(seg(f"belt{i}", _bone_pt(c, "root", ring[i]), _bone_pt(c, "root", ring[i + 1]), 0.024, "strap"), lay=True) for i in range(14)]
        out += [dict(seg(f"chain{sd}", _bone_pt(c, "root", ring[j]), hang, 0.007, "darksteel"), lay="p0") for sd, j in (("L", 0), ("R", -1))]
        out += [dict(seg("chain", hang, at(drop - 0.05), 0.008, "darksteel"), stiff=True), dict(seg("pin", at(drop - 0.06), at(drop + 0.085), 0.013, "steel"), stiff=True),
                seg("disc1", at(drop - 0.012), at(drop + 0.026), 0.150, "rubber"), seg("disc2", at(drop + 0.030), at(drop + 0.068), 0.150, "rubber")]
        return out
    return _with_eq(fr, chain)


@x("spanish-squat")
def spanish_squat(c, t, L, row):
    """A heavy band round a post at knee height and behind both knees: the hips sit back and down while the
    shins stay vertical (side view)."""
    w = c.hw * 0.62
    legs = {sd: dict(c.foot(SIDES[sd] * w, 0, 8)) for sd in "LR"}
    post = np.array([0.0, 0.75 * c.S, 0.0])
    kz = 0.5 * c.S
    fr = c.stand(legs, pz=L(c.pz * 0.98, c.pz * 0.6), py=L(0.0, -0.2 * c.S), pel=(L(3, 22), 0, 0),
                 arms=arm_fk((0.12, 1.0, -0.05), elbow=8, thumb="up"), balance=None, reach=True,
                 equip=[E("band_anchor", post, eid="post", h=kz)])

    def band(spec, eq, ex):
        def knee(sd):
            return lambda pts, D, Hp, cx: np.asarray(Hp[c.r.bi(f"lowerleg01.{sd}")], float) + np.array([0, -0.06, 0.02])
        a = post + np.array([0, 0, kz])
        return [seg("bandL", a, knee("L"), 0.012, "band"), seg("bandR", a, knee("R"), 0.012, "band"),
                seg("bandB", knee("L"), knee("R"), 0.012, "band")]
    return _with_eq(fr, band)


def _handles(c, anchor, sides="LR"):
    return [dict(E("trx_anchor", anchor * np.array([1, 1, 0]), eid="trx", h=float(anchor[2])), fit=True)] + \
        [seg(f"strap{sd}", anchor, (f"grip{sd}", (0, 0, 0)), 0.012, "strap") for sd in sides]


@x("suspension-squat-and-row")
def susp_squat_row(c, t, L, row):
    """Facing the anchor with straight arms: squat until the thighs are near parallel, then stand and row the
    handles to the chest; arms straight again for the next squat (cycle)."""
    anchor = np.array([0.0, 1.4, 2.45])
    K = [(0.0, dict(sq=0.0, rw=0.0)), (0.35, dict(sq=1.0, rw=0.0)), (0.7, dict(sq=0.0, rw=1.0)), (1.0, dict(sq=0.0, rw=0.0))]
    kv = _interp(K, min(t, 0.9999))
    sq, rw = kv["sq"], kv["rw"]
    legs = c.feet(w=c.hw * 1.0, toe=10)

    def tgt(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, sd)
        straight = sh + unit(anchor + X * SIDES[sd] * 0.12 - sh) * c.Lh * 1.02
        Rb = D[c.r.bi("spine01")]
        rowed = sh + Rb @ np.array([SIDES[sd] * 0.08, 0.14, -0.1])
        return straight * (1 - rw) + rowed * rw
    arms = arm_ik(tgt, (0, 0, 1), lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.6, -0.3, -0.6]), curl=0.9)
    return c.stand(legs, pz=c.pz * (0.985 - 0.405 * sq), level=True, py=-0.185 * sq - 0.05 * rw, pel=(4 + 25 * sq - 6 * rw, 0, 0), arms=arms,
                   balance=None, reach=True, equip=_handles(c, anchor))


@x("suspension-figure-four-squat")
def susp_fig4(c, t, L, row):
    """Facing the anchor holding the handles, the right ankle crossed over the left knee (figure four): sit back
    and down on the left leg, arms long to the straps."""
    anchor = np.array([0.0, 1.35, 2.45])
    legs = {"L": c.foot(-c.hw * 0.35, 0, 8)}

    def fig4(D):
        R0 = D[c.r.bi("root")]
        return dict(thigh=unit(R0 @ np.array([0.9, 0.55, -0.25])), knee=110, kbend=R0 @ np.array([-1, 0.1, -0.3]),
                    fdir=R0 @ np.array([-0.3, 0.6, 0.2]))

    def tgt(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, sd)
        return sh + unit(anchor + X * SIDES[sd] * 0.12 - sh) * c.Lh * 1.02
    arms = arm_ik(tgt, (0, 0, 1), lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.6, -0.3, -0.6]), curl=0.9)
    fr = c.stand(legs, pz=L(c.pz * 0.97, c.pz * 0.62), px=-c.hw * 0.2, py=L(0.0, -0.22 * c.S), pel=(L(6, 34), 0, 0), arms=arms,
                 balance=None, reach=True, planted=("L",), equip=_handles(c, anchor))
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        spec["leg"]["R"] = fig4(D)
        return spec, eq, ex
    fr.build = build
    return fr


# ================================================================== standing: neck, shoulders, straps, bands
from .tpl_v3 import _lean_body, _anchor_for, _strap_eq  # noqa: E402


def _stand(c, t, L, arms=None, hold="sides", neck=(0, 0, 0), spine=(0, 0, 0), pel=(2, 0, 0), equip=(), w=0.9, hk=0.995, legs=None, **kw):
    legs = legs or c.feet(w=c.hw * w, toe=8)
    return c.stand(legs, hk=hk, pel=pel, spine=spine, neck=neck, hold=hold if arms is None else "none", arms=arms,
                   balance="com", equip=list(equip), **kw)


@x("chin-tuck")
def chin_tuck(c, t, L, row):
    """Standing tall, eyes level: the chin draws straight back (a double chin), then relaxes (side view)."""
    fr = _stand(c, t, L, neck=(L(0, 20), 0, 0))
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        h = spec.get("head", None)
        return spec, eq, ex
    fr.build = build
    return fr


@x("neck-isometric-hold")
def neck_iso(c, t, L, row):
    """Standing tall, the right palm on the forehead: the head presses into the hand without moving."""
    def palm(D, Hp, c_, sd):
        Rh = D[c.r.bi("head")]
        return c.lmk(D, Hp, "forehead") + Rh @ np.array([0.012, 0.02, 0.012])
    arm = arm_ik(palm, lambda D, Hp, c_, sd: D[c.r.bi("head")] @ Z, lambda D, Hp, c_, sd: np.array([1, 0.25, -0.55]), key="palm", curl=0.1,
                 fing=lambda D, Hp, c_, sd: D[c.r.bi("head")] @ np.array([-1, 0, 0.22]), sides="R")
    arm.update(arm_fk((0.08, 0.05, -1), elbow=12, sides="L"))
    return _stand(c, t, L, arms=arm, neck=(L(-2, 4), 0, 0))


@x("shoulder-squeeze")
def shoulder_squeeze(c, t, L, row):
    """Standing tall, arms by the sides: the shoulder blades draw back and down toward each other (back view)."""
    k = L(0.0, 1.0)
    arms = arm_fk((0.12 + 0.06 * k, -0.08 - 0.22 * k, -1), elbow=12 + 8 * k, thumb="fwd", curl=0.3)
    return _stand(c, t, L, arms=arms, clav=(0, -14 * k, -6 * k) if False else None, spine=(-4 * k, 0, 0), neck=(-2 * k, 0, 0))


def _strap_fly(c, t, L, shape):
    """Facing the anchor, leaning back on the straps with straight arms in front: the arms open into a T, a Y
    (overhead) or a W (elbows pulled down to the ribs) and the body rises."""
    lean0 = 34.0
    anchor = _anchor_for(c, lean0, above=25.0)
    u = L(0.0, 1.0)
    lean = lean0 - 16 * u
    pel, legs = _lean_body(c, lean)
    reach = c.Lh * 1.04

    def tgt(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, sd)
        d0 = unit(anchor + X * SIDES[sd] * 0.12 - sh)
        Rb = D[c.r.bi("spine01")]
        side, up, fwd = Rb @ (X * SIDES[sd]), Rb @ Z, Rb @ Y
        if shape == "t":
            w = unit(d0 * (1 - u) + side * u * 1.1 + up * 0.05 * u)
            return sh + w * reach
        if shape == "y":
            w = unit(d0 * (1 - u) + (side * 0.55 + up * 0.85) * u)
            return sh + w * reach
        # W: elbows down beside the ribs, hands up beside the head
        straight = sh + d0 * reach
        wpos = sh + side * 0.2 + up * 0.12 + fwd * 0.05
        return straight * (1 - u) + wpos * u
    pole = (lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([SIDES[sd] * 0.4, -0.2, -1])) if shape == "w" else \
        (lambda D, Hp, c_, sd: -Z * 0.6 - Y * 0.4)
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ Z if shape != "y" else -Y, pole, curl=0.9)
    return c.stand(legs, pz=pel[2], py=pel[1], pel=(-lean, 0, 0), neck=(lean * 0.5, 0, 0), arms=arms,
                   equip=_strap_eq(anchor), balance=None, reach=False, planted=())


@x("suspension-t-deltoid-fly")
def susp_t(c, t, L, row):
    return _strap_fly(c, t, L, "t")


@x("suspension-y-deltoid-fly")
def susp_y(c, t, L, row):
    return _strap_fly(c, t, L, "y")


@x("suspension-w-deltoid-fly")
def susp_w(c, t, L, row):
    return _strap_fly(c, t, L, "w")


@x("suspension-resisted-rotation")
def susp_rot(c, t, L, row):
    """Side-on to the anchor (on the right), both hands together on the handles with straight arms in front of
    the chest, leaning away on the straps: the torso turns toward the anchor and back."""
    lean = 22.0
    a = math.radians(lean)
    anchor = np.array([1.6 * c.S, 0.15, 2.4])
    yaw = L(25.0, -55.0)
    legs = {sd: dict(ball=np.array([SIDES[sd] * c.hw * 0.75, c.ball_y, SOLE]), yaw=4, heel=0) for sd in "LR"}

    def tgt(D, Hp, c_, sd):
        Rb = D[c.r.bi("spine01")]
        mid = (fam.shoulder(D, Hp, c, "L") + fam.shoulder(D, Hp, c, "R")) / 2
        return mid + Rb @ np.array([SIDES[sd] * 0.03, c.Lh * 0.95, -0.06])
    arms = arm_ik(tgt, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ Z, lambda D, Hp, c_, sd: np.array([SIDES[sd], -0.3, -0.5]), curl=0.9)
    fr = c.stand(legs, hk=0.99, px=-0.12, pel=(2, -lean, yaw * 0.3), spine=(0, lean * 0.3, yaw * 0.7), arms=arms, balance=None,
                 reach=True)
    return _with_eq(fr, [dict(E("trx_anchor", anchor * np.array([1, 1, 0]), eid="trx", h=2.4), fit=True),
                         seg("strapC", anchor, ("gripR", (0, 0, 0)), 0.012, "strap")])


@x("lean-away-lateral-raise")
def lean_away_raise(c, t, L, row):
    """Standing beside a post, the left hand holding it and the body leaning away to the right; the right hand
    raises a dumbbell out to the side until the upper arm is level."""
    lean = 13.0
    D0, H0 = c.torso(dict(pelvis=np.array([0.06, 0.0, c.pz * 0.995]), pel=(1, lean, 0), spine=(0, -lean * 0.2, 0)))
    sh0 = fam.shoulder(D0, H0, c, "L")                                   # the post stands where the straight arm holds it while the body leans away
    post = np.array([0.0, 0.04, 0.0])
    post[0] = min(sh0[0] - math.sqrt((c.Lh * 0.985) ** 2 - (sh0[2] - 1.05 * c.S) ** 2 - (sh0[1] - post[1]) ** 2), -0.48 * c.S)

    def hold_post(D, Hp, c_, sd):
        return post + np.array([0.0, 0.0, 1.05 * c.S])
    armL = arm_ik(hold_post, (0, 0, 1), (0.3, -0.8, -0.6), curl=0.9, sides="L")
    up = L(0.0, 1.0)
    armR = arm_fk((math.cos(math.radians(96 * up)) * 0.15 + math.sin(math.radians(96 * up)), 0.12, -math.cos(math.radians(96 * up))),
                  elbow=12, thumb="fwd", sides="R")
    legs = {sd: dict(c.foot(SIDES[sd] * c.hw * 0.4 - 0.08, 0, 8)) for sd in "LR"}
    return c.stand(legs, hk=0.995, px=0.06, pel=(1, lean, 0), spine=(0, -lean * 0.2, 0), arms=dict(armL, **armR), balance=None,
                   reach=True, equip=[E("band_anchor", post, eid="post", h=1.6), H("dumbbell", "R")])


@x("band-calf-raise")
def band_calf_raise(c, t, L, row):
    """The band under the balls of both feet, its handles held at the shoulders: rise onto the toes."""
    heel = L(0.0, 55.0)
    legs = {sd: dict(c.foot(SIDES[sd] * c.hw * 0.45, 0, 6), heel=heel) for sd in "LR"}

    def hand(D, Hp, c_, sd):
        return fam.shoulder(D, Hp, c, sd) + np.array([SIDES[sd] * 0.04, 0.155, 0.075]) * c.S
    arms = arm_ik(hand, (-1, 0, 0), lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.35, 0.25, -1]), curl=0.9, fing=(0, 0, 1))
    fr = c.stand(legs, hk=0.995, pel=(1, 0, 0), arms=arms, balance="com")

    def band(spec, eq, ex):
        def foot(sd):
            return lambda pts, D, Hp, cx: np.asarray(Hp[c.r.bi(f"toe1-1.{sd}")], float) + np.array([0, -0.02, -0.03])
        return [seg("bandL", foot("L"), ("gripL", (0, 0, 0)), 0.01, "band"), seg("bandR", foot("R"), ("gripR", (0, 0, 0)), 0.01, "band"),
                seg("bandF", foot("L"), foot("R"), 0.01, "band")]
    return _with_eq(fr, band)


@x("donkey-calf-raise")
def donkey_calf(c, t, L, row):
    """Balls of the feet on the edge of a step, hinged forward until the torso is nearly level with the hands on a bench in front of the
    step: the heels sink and rise with straight legs, the hands stay where they are (side view)."""
    sh = 0.12
    heel = L(-20.0, 45.0)
    y0 = 0.06
    legs = {sd: dict(ball=np.array([SIDES[sd] * c.hw * 0.45, c.ball_y + y0, sh + SOLE]), yaw=4, heel=heel, surf=sh) for sd in "LR"}
    edge = c.ball_y + y0 - 0.035                                          # the ball of the foot on the edge, the heel free
    far = edge + 0.24
    hy = far + 0.02 + 0.13
    trunk = c.z_sh - c.pz
    spot = {sd: np.array([SIDES[sd] * c.sw * 0.55, hy, 0.452]) for sd in "LR"}
    pz = c.pz * 0.965 + sh + c.ankle_rise(heel)

    def body(a):
        return dict(pelvis=np.array([0.0, hy - 0.03 - trunk * math.sin(math.radians(a)), pz]), pel=(a, 0, 0), spine=(4, 0, 0), neck=(0, 0, 0))
    a = fam.reach_by(c, body, lambda D, Hp, sd: spot[sd], 78.0, 118.0)
    q = body(a)["pelvis"]
    arms = arm_ik(lambda D, Hp, c_, sd: spot[sd], (-1, 0.1, 0), (0.3, -1, 0.2), key="palm", curl=0.08, fing=(0, 1, 0))
    return c.stand(legs, pz=float(q[2]), py=float(q[1]), pel=(a, 0, 0), spine=(4, 0, 0), neck=(-22, 0, 0), arms=arms, balance=None, reach=True,
                   equip=[E("plyo_box", (0, edge + 0.12, 0), eid="step", size=(0.55, 0.24, sh)), E("bench", (0, hy + 0.01, 0), R=rz(90), eid="bench")])


@x("shoulder-dislocates")
def dislocates(c, t, L, row):
    """A light stick in a very wide overhand grip, arms straight: it travels from the thighs up over the head
    to behind the back and returns (cycle)."""
    a = math.radians(13 + 192 * (0.5 - 0.5 * math.cos(2 * math.pi * t)))

    def g(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, sd)
        d = unit(np.array([SIDES[sd] * 0.75, math.sin(a), -math.cos(a)]))
        return sh + d * c.Lh * 0.97
    arms = arm_ik(g, lambda D, Hp, c_, sd: -X * SIDES[sd], lambda D, Hp, c_, sd: np.array([SIDES[sd], 0, 0]), curl=0.85)
    return _stand(c, t, L, arms=arms, equip=[_dowel(da=0.1, db=0.1)])


@x("band-overhead-shoulder-stretch")
def band_oh_stretch(c, t, L, row):
    """A band anchored above head height in the right hand: stepped back, the hips sit back and the torso
    lowers so the band draws the straight arm overhead."""
    anchor = np.array([0.0, 1.15 * c.S, 2.1])
    k = L(0.0, 1.0)

    def g(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, "R")
        return sh + unit(anchor - sh) * c.Lh * 0.97
    armR = arm_ik(g, (0, 0, 1), (1, -0.3, 0), curl=0.9, sides="R")
    armL = arm_fk((0.15, 0.25, -1), elbow=20, sides="L")
    legs = c.feet(w=c.hw * 0.9, toe=8)
    fr = c.stand(legs, hk=L(0.995, 0.86), py=L(0.0, -0.08), pel=(L(5, 52), 0, 0), neck=(L(0, -20), 0, 0), arms=dict(armR, **armL),
                 balance="com", equip=[E("band_anchor", anchor * np.array([1, 1, 0]), eid="post", h=float(anchor[2]))])
    return _with_eq(fr, [seg("band", anchor, ("gripR", (0, 0, 0)), 0.009, "band")])


@x("wall-angel")
def wall_angel(c, t, L, row):
    """Back, hips and head against a wall, arms on the wall in a 'hands up' position with the elbows at 90
    degrees: the arms slide up overhead and back down (front-quarter view)."""
    u = L(0.0, 1.0)
    wall = np.array([0.0, -0.14 * c.S, 0.0])

    def g(D, Hp, c_, sd):                                                # palms forward, the backs of the hands slide up the wall
        sh = fam.shoulder(D, Hp, c, sd)
        lo = np.array([sh[0] + SIDES[sd] * 0.285 * c.S, 0.0, sh[2] + 0.27 * c.S])
        hi = np.array([sh[0] + SIDES[sd] * 0.16 * c.S, 0.0, sh[2] + c.Lpf * 0.93])
        q = lo * (1 - u) + hi * u + X * SIDES[sd] * 0.05 * c.S * math.sin(math.pi * u)
        q[1] = wall[1] + 0.046
        return q

    def out(D, Hp, c_, sd):                                              # the elbows slide on the wall as well
        sh, q, s = fam.shoulder(D, Hp, c, sd), g(D, Hp, c_, sd) - Z * 0.06, SIDES[sd]
        lo, hi = -3.0, 0.5
        for _ in range(16):
            m = 0.5 * (lo + hi)
            lo, hi = (m, hi) if fam.elbow_at(c, sh, q, np.array([s, m, -0.7]), sd)[1] < wall[1] + 0.068 else (lo, m)
        return np.array([s, hi, -0.7])
    arms = arm_ik(g, (-1, 0, 0), out, key="palm", curl=0.08, fing=(0, 0, 1))
    arms = {sd: (lambda f, s: lambda D, Hp, c_: dict(f(D, Hp, c_), thumb=X * -s, fing=Z))(arms[sd], SIDES[sd]) for sd in "LR"}
    legs = c.feet(w=c.hw * 0.9, toe=8, y=0.13)
    return c.stand(legs, hk=0.985, py=0.0, pel=(-1, 0, 0), neck=(-2, 0, 0), arms=arms, balance=None, reach=True, equip=[E("wall", wall, eid="wall")],
                   settle=[("plane", wall + np.array([0, 0, 1.2]), Y, X, 0.25, Z, 0.45, -0.002)])


@x("mini-band-triceps-press")
def mb_triceps_press(c, t, L, row):
    """A mini band looped between the hands in front of the chest, elbows bent: the hands press down and apart
    until the arms are straight."""
    u = L(0.0, 1.0)

    def g(D, Hp, c_, sd):
        Rb = D[c.r.bi("spine01")]
        sh = fam.shoulder(D, Hp, c, sd)
        a = sh + Rb @ np.array([-SIDES[sd] * 0.06, 0.32, -0.2])
        b = sh + Rb @ np.array([SIDES[sd] * 0.1, 0.3, -0.55])
        return a * (1 - u) + b * u
    arms = arm_ik(g, (0, 0, 1), lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.3, -1, -0.3]), curl=0.85)
    return _stand(c, t, L, arms=arms, equip=[seg("mbH", ("gripL", (0, 0, 0)), ("gripR", (0, 0, 0)), 0.012, "band")])


@x("band-single-arm-triceps-extension")
def band_oh_ext(c, t, L, row):
    """Standing on one end of a band, the other end in the right hand behind the head, elbow up by the ear: the
    forearm extends until the arm is straight overhead."""
    u = L(0.0, 1.0)
    armR = arm_fk((0.12, 0.05, 1.0), elbow=140 * (1 - u) + 4, bend=(0, -1, 0), thumb="fwd", curl=0.9, sides="R")
    armL = arm_fk((0.1, 0.05, -1), elbow=12, sides="L")
    legs = {"L": c.foot(-c.hw * 0.45, 0, 8), "R": c.foot(c.hw * 0.45, -0.05, 8)}
    fr = c.stand(legs, hk=0.995, pel=(2, 0, 0), arms=dict(armR, **armL), balance="com")

    def band(spec, eq, ex):
        foot = lambda pts, D, Hp, cx: np.asarray(Hp[c.r.bi("foot.R")], float) + np.array([0, -0.06, -0.06])
        return [seg("band", foot, ("gripR", (0, 0, 0)), 0.009, "band")]
    return _with_eq(fr, band)


@x("cuban-press", "dumbbell-cuban-shoulder-rotation")
def cuban(c, t, L, row):
    """Light dumbbells: an upright row to chest height (elbows high), the forearms rotate up so the weights sit
    above the elbows, then press overhead (cuban press); the rotation version stops after the turn."""
    press = row["key"] == "cuban-press"
    if press:
        K = [(0.0, dict(r=0.0, e=0.0, p=0.0)), (0.33, dict(r=1.0, e=0.0, p=0.0)), (0.66, dict(r=1.0, e=1.0, p=0.0)), (1.0, dict(r=1.0, e=1.0, p=1.0))]
    else:
        K = [(0.0, dict(r=1.0, e=0.0, p=0.0)), (1.0, dict(r=1.0, e=1.0, p=0.0))]
    kv = _interp(K, min(t, 0.9999))
    r, e, p = kv["r"], kv["e"], kv["p"]

    def arm(sd):
        def f(D, Hp, c_):
            Rb = D[c.r.bi("spine01")]
            s = SIDES[sd]
            if p > 0:                                                    # the forearms stay upright while the elbows go up and straighten
                ua = unit(np.array([s * (0.9 - 0.6 * p), 0.05 * (1 - p), p]))
                return dict(ua=Rb @ ua, elbow=90 - 82 * p, bend=Rb @ unit(np.array([-s * 0.25 * p, 0, 1])), thumb=Rb @ -X * s, curl=0.85)
            ua = unit(np.array([s * (0.15 + 0.75 * r), 0.05, -1 + 1.0 * r]))
            # forearm: hanging down (rows), turned up round the upper arm past the front
            a = math.radians(-73 + 163 * e)
            bend = np.array([0, math.cos(a), math.sin(a)])
            return dict(ua=Rb @ ua, elbow=8 + 82 * r, bend=Rb @ bend, thumb=Rb @ (-X * s), curl=0.85)
        return f
    return _stand(c, t, L, arms={"L": arm("L"), "R": arm("R")}, equip=[H("dumbbell", "L"), H("dumbbell", "R")])


# ================================================================== lying and kneeling
from .tpl_floor import supine_legs, supine_knees, palms_floor, quadruped, MAT  # noqa: E402
from .fam import legs_fk  # noqa: E402


@x("hug-knees-to-chest")
def hug_knees(c, t, L, row):
    """On the back, both knees drawn to the chest and hugged with the arms round the shins."""
    k = L(0.0, 1.0)
    q = 0.0 if c.g == "m" else 0.12 * (1 - k)                            # (her arms are shorter)
    legs = legs_fk((0.06, -0.25 - 0.45 * k - q, 0.95 - 0.25 * k - 0.3 * q), knee=125 + 20 * k, kbend=(0, 1, -1))
    arms = arm_ik(lambda D, Hp, c_, sd: c.J(D, Hp, f"lowerleg01.{sd}") + Z * 0.05 + Y * 0.06 + X * SIDES[sd] * (0.04 + 0.028 * (1 - k)),
                  (0, 1, 0), (1, 0, 0.5), curl=0.85)
    return supine_legs(c, legs, arms=arms, spine=(6 * k, 0, 0), neck=(6 * k, 0, 0))


@x("supine-spinal-twist")
def supine_twist(c, t, L, row):
    """On the back with the arms out to the sides, knees bent: both knees fall to one side toward the floor and
    the head turns the other way."""
    k = L(0.0, 1.0)
    a = math.radians(78 * k)                     # both knees go to the same side (the athlete's right, the camera's side)
    legs = {}
    for sd in "LR":                              # the feet stay where they are and roll onto their sides
        top = sd == "L"
        an0 = np.array([SIDES[sd] * 0.075, 0.40 * c.S, c.ankle_h + 0.004])
        an1 = np.array([0.13 if top else 0.21, (0.44 if top else 0.40) * c.S, 0.135 if top else 0.062])
        legs[sd] = dict(ankle=an0 * (1 - k) + an1 * k, fdir=np.array([0.35 * k, 1.0, 0.0]), fup=np.array([math.sin(a), 0.0, math.cos(a)]),
                        pole=np.array([math.sin(a), 0.15, math.cos(a) + 0.03]))
    arms = arm_fk((1.0, 0.0, 0.02), elbow=6, thumb="up", world=True)
    return fam.floor_body(c, pitch=-90, roll=0, yaw=0, legs=legs, arms=arms, spine=(0, 0, 0), neck=(0, 0, 52 * k), equip=[MAT(0.1)])


@x("leg-raises-with-stability-ball")
def leg_raise_ball(c, t, L, row):
    """On the back, a stability ball held between the ankles: the legs rise with soft knees to vertical and
    lower slowly."""
    a = math.radians(L(8, 86))
    legs = legs_fk((0.06, math.cos(a), math.sin(a)), knee=10, kbend=(0, 0, -1), fdir=(0, -math.sin(a), math.cos(a)))
    fr = supine_legs(c, legs, arms=palms_floor(c, -0.12))

    def ball(spec, eq, ex):
        return []
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        return spec, eq, ex
    fr.build = build
    # the ball sits between the feet (resolved after solving)
    return _with_eq(fr, [dict(kind="_ball_feet", id="sb")]) if False else _ball_between_feet(c, fr)


def _ball_between_feet(c, fr, r=0.3):
    """A stability ball held between the feet: placed after solving from both ankles."""
    def place(spec, D, Hp, ex, eqs):
        pass
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        # torso solve does not place the legs; estimate the ankles from the leg spec (FK legs: hip + thigh*T1 + shin*T2)
        dm = c.r.dims["R"]
        pts = []
        for sd in "LR":
            Lg = spec["leg"][sd]
            if "thigh" in Lg and Lg.get("thigh") is not None:
                hip = Hp[c.r.bi(f"upperleg01.{sd}")]
                th = unit(np.asarray(Lg["thigh"], float))
                pts.append(hip + th * (dm["T1"] + dm["T2"] * 0.95))
        if pts:
            m = np.mean(pts, axis=0)
            th = unit(np.asarray(spec["leg"]["L"]["thigh"], float))
            m = m + th * 0.08
            eq = list(eq) + [E("stability_ball", m - np.array([0, 0, r * 0.95]), eid="sb", dyn=True, r=r)]
        return spec, eq, ex
    fr.build = build
    return fr


@x("dragon-flag")
def dragon_flag(c, t, L, row):
    """Lying on a bench gripping its edge behind the head: the body, straight and rigid from the shoulders,
    lowers from nearly vertical to just above the bench."""
    bh = 0.44
    a = math.radians(L(80, 12))
    # pivot on the upper back at the head end of the bench; the whole body rotates as one line
    legs = legs_fk((0.04, math.cos(a), math.sin(a)), knee=4, kbend=(0, 0, -1), fdir=(0, -math.sin(a), math.cos(a)))

    def grip(D, Hp, c_, sd):
        return np.array([SIDES[sd] * 0.12, -0.62, bh - 0.02])
    arms = arm_ik(grip, (0, 0, 1), (SIDES["R"], 0.3, 1), curl=0.9)
    d = 0.5 * c.S
    S0 = np.array([0.0, -0.42, bh + 0.11])
    fr = fam.floor_body(c, pitch=-90 - math.degrees(a), legs=legs, arms=arms, py=S0[1] + d * math.cos(a), pz=S0[2] + d * math.sin(a),
                        equip=[E("bench", (0, -0.2, 0), eid="bench", height=bh)], settle=[("plane", np.array([0, -0.45, bh]), Z, X, 0.2, Y, 0.18, 0.01)])
    return fr


@x("band-leg-press")
def band_leg_press(c, t, L, row):
    """On the back, a band under both feet with the ends held at the chest: from knees to the chest the legs
    press out and up against it."""
    u = L(0.0, 1.0)
    a = math.radians(102 - 62 * u)                                       # the thigh from over the belly to 40 degrees over the floor
    legs = legs_fk((0.06, math.cos(a), math.sin(a)), knee=130 - 120 * u, kbend=(0, math.sin(a), -math.cos(a)), fdir=(0, 0.2, 1))
    arms = arm_ik(lambda D, Hp, c_, sd: c.lmk(D, Hp, "chest") + Z * 0.08 + X * SIDES[sd] * 0.12, (0, 1, 0), (1, 0, 0.3), curl=0.9)
    fr = supine_legs(c, legs, arms=arms)

    def band(spec, eq, ex):
        def foot(sd):
            return lambda pts, D, Hp, cx: np.asarray(Hp[c.r.bi(f"toe1-1.{sd}")], float) + np.array([0, 0.02, 0.0])
        return [seg("bandL", foot("L"), ("gripL", (0, 0, 0)), 0.009, "band"), seg("bandR", foot("R"), ("gripR", (0, 0, 0)), 0.009, "band"),
                seg("bandF", foot("L"), foot("R"), 0.009, "band")]
    return _with_eq(fr, band)


@x("lying-neck-extension")
def lying_neck_ext(c, t, L, row):
    """Face down along a bench with the head past its end: the head lowers gently and lifts back in line with the
    body (side view)."""
    bh = 0.44
    legs = legs_fk((0.06, -1.0, 0.0), knee=5, kbend=(0, 0, 1), fdir=(0, 0, -1))
    arms = arm_fk((0.35, 0.0, -1.0), elbow=20 if c.g == "m" else 38, thumb="fwd", world=True)          # (the hands hang free of the floor)
    fr = fam.floor_body(c, pitch=90, legs=legs, arms=arms, py=0.0, pz=bh + 0.12, neck=(L(40, -6), 0, 0),
                        equip=[E("bench", (0, -0.5, 0), eid="bench", height=bh)],
                        settle=[("plane", np.array([0, -0.5, bh]), Z, X, 0.2, Y, 0.55, 0.01)])
    return fr


@x("seated-spinal-twist")
def seated_twist(c, t, L, row):
    """Sitting tall with the left leg straight, the right foot outside the left knee: the torso turns right with
    the left elbow outside the right knee and the right hand behind on the floor."""
    k = L(0.0, 1.0)
    legs = {"L": legs_fk((-0.04, 1.0, -0.02), knee=3, kbend=(0, 0, -1), fdir=(0, -0.1, 1), sides="L")["L"],
            "R": dict(ankle=np.array([-0.235, 0.385, 0.080]) * np.array([c.S, c.S, 1.0]), pole=np.array([0.35, 0.1, 1.0]), fdir=np.array([-0.1, 1.0, 0.0]), fup=np.array([0.0, 0.0, 1.0]))}      # the foot stands outside the left knee

    def on_knee(D, Hp, c_):                                    # the left arm goes round the raised knee from the front and holds its outer side
        kn = c.J(D, Hp, "lowerleg01.R")
        tb, fg = fam.lay(np.array([1.0, 0.22, 0.05]), np.array([0.05, -1.0, 0.10]), "L")
        return dict(palm=kn + np.array([0.066, 0.030, -0.050]) * c.S, thumb=tb, fing=fg, pole=np.array([-0.75, 1.0, -0.25]), curl=0.30)
    armL = {"L": on_knee}

    armR = fam.tented(c, 0.16 if c.g == "f" else 0.21, -0.27 if c.g == "f" else -0.35, to=(0.10, -0.50), sides="R", z=0.012)
    return fam.floor_body(c, pitch=-4, legs=legs, arms=dict(armL, **armR), spine=(0, 0, 45 * k), neck=(0, 0, 25 * k), py=0.0, pz=0.12,
                          equip=[MAT(0.1)])


@x("kneeling-lat-stretch")
def kneeling_lat(c, t, L, row):
    """Kneeling in front of a bench, elbows on its edge and palms together behind the head: the hips push back
    and the chest sinks toward the floor."""
    k = L(0.0, 1.0)
    bh = 0.44
    bench_y = 0.75 * c.S

    def elb(D, Hp, c_, sd):
        return c.bp(D, Hp, "head", c.lm["nape"][1]) + np.array([SIDES[sd] * 0.04, -0.04, 0.02])
    arms = arm_ik(elb, lambda D, Hp, c_, sd: -Y, lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.3, 1, 0.2]), curl=0.2,
                  fing=lambda D, Hp, c_, sd: np.array([0, 0, 1]))
    fr = quadruped(c, t, L, row, arms_over=arms, sit_back=0.15 + 0.2 * k, neck=(10, 0, 0),
                   equip=[E("bench", (0, bench_y, 0), R=rz(90), eid="bench", height=bh)])
    return fr


@x("reach-behind-and-open")
def reach_open(c, t, L, row):
    """On all fours, the right hand behind the head: the elbow turns open toward the ceiling, the eyes following
    it, and back toward the left hand."""
    k = L(0.0, 1.0)

    def hand(D, Hp, c_):
        return dict(c.hold("head", D, Hp)[0]["R"], pole=D[c.r.bi("spine01")] @ np.array([1, 0, 0.3]))
    return quadruped(c, t, L, row, arms_over={"R": hand}, spine=(0, 0, L(-15, 55)), neck=(-5, 0, L(-10, 35)))


@x("front-rack-stretch")
def front_rack_stretch(c, t, L, row):
    """Facing a wall, the right elbow high on the wall with that palm behind the shoulder, the left palm on
    the wall: the chest leans gently toward the wall."""
    k = L(0.0, 1.0)
    wy = 0.3 * c.S
    armR = {"R": lambda D, Hp, c_: dict(ua=unit(np.array([0.15, 0.35, 1.0])), elbow=150, bend=unit(np.array([-0.2, -1, -0.2])), thumb="up", curl=0.3)}

    armL = arm_ik(lambda D, Hp, c_, sd: np.array([-0.24 * c.S, wy - 0.02 - 0.012, fam.shoulder(D, Hp, c, "L")[2] - 0.03]), (-1.0, 0.0, 0.1), (0.75, -0.35, -0.9), key="palm", curl=0.08, fing=(0.1, 0.12, 1.0), sides="L")
    legs = c.feet(w=c.hw * 0.9, toe=8, y=-0.17)
    fr = c.stand(legs, hk=0.985, pel=(L(5, 9), 0, 0), spine=(L(0, 4), 0, 0), neck=(L(-6, -17), 0, 0), arms=dict(armR, **armL), balance=None,
                 equip=[E("wall", (0, wy - 0.02, 0), R=rz(180), eid="wall")])
    fr.cons.append(("joint", "lowerarm01.R", 1, wy - 0.02 - 0.075))            # the elbow stays on the wall
    return fr


@x("band-crunch")
def band_crunch(c, t, L, row):
    """Kneeling facing a band anchored high on a door, handles held beside the head: the torso curls down with
    the abs until the elbows near the thighs."""
    k = L(0.0, 1.0)
    anchor = np.array([0.0, 0.78 * c.S, 2.0])

    def g(D, Hp, c_, sd):
        return c.lmk(D, Hp, "forehead") + D[c.r.bi("head")] @ np.array([SIDES[sd] * 0.11, 0.0, -0.06])
    arms = arm_ik(g, lambda D, Hp, c_, sd: D[c.r.bi("head")] @ -Y, lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.4, 0.3, -1]), curl=0.9)
    T1 = c.r.dims["R"]["T1"]
    legs = {sd: dict(thigh=np.array([SIDES[sd] * 0.07, 0.15 * k, -1]), knee=math.degrees(math.acos(float(unit(np.array([SIDES[sd] * 0.07, 0.15 * k, -1.0])) @ unit(np.array([0.0, -1.0, 0.02]))))),
                     kbend=np.array([0, -1, 0.0]), fdir=np.array([0, -1, -0.2]), fup=np.array([0, 0.2, 1])) for sd in "LR"}          # (the shins stay on the floor)
    fr = c.stand(legs, pz=T1 + 0.08, pel=(10 + 25 * k, 0, 0), spine=(40 * k, 0, 0), neck=(15 * k, 0, 0), arms=arms, balance=None,
                 reach=False, planted=(), equip=[MAT(0.0), E("wall", (0, anchor[1] + 0.1, 0), R=rz(180), eid="door")])
    fr.settle = [("floor", SKIN_FLOOR)]
    fr.cons.append(("joint", "lowerleg01.R", 1, 0.0))                    # the knees stay
    return _with_eq(fr, [seg("bandL", anchor, ("gripL", (0, 0, 0)), 0.009, "band"), seg("bandR", anchor, ("gripR", (0, 0, 0)), 0.009, "band")])


@x("bodyweight-kneeling-banded-deadlift")
def kneeling_banded_dl(c, t, L, row):
    """Kneeling on a mat with a band from a low anchor in front looped round the hips: the hips sit back toward
    the heels with the torso tipping forward, then drive forward to tall kneeling."""
    k = L(0.0, 1.0)
    T1 = c.r.dims["R"]["T1"]
    pz, py = T1 + 0.08 - 0.24 * k, -0.28 * k
    legs = {}
    for sd in "LR":
        hip = np.array([SIDES[sd] * 0.09, py, pz + 0.05])
        kn = np.array([SIDES[sd] * 0.1, 0.02, 0.07])
        d = unit(kn - hip)
        shin = np.array([0.0, -1.0, -0.02])
        flex = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(d, shin))))))
        legs[sd] = dict(thigh=d, knee=flex, kbend=shin, fdir=np.array([0, -1, -0.2]), fup=np.array([0, 0.2, 1]))
    anchor = np.array([0.0, 0.95 * c.S, 0.15])
    fr = c.stand(legs, pz=pz, py=py, pel=(8 + 35 * k, 0, 0), arms=arm_fk((0.15, 0.25, -1), elbow=25), balance=None,
                 reach=False, planted=(), equip=[MAT(0.0), E("band_anchor", anchor * np.array([1, 1, 0]), eid="post", h=anchor[2])])
    fr.settle = [("floor", SKIN_FLOOR)]
    fr.cons.append(("joint", "lowerleg01.R", 1, 0.018))                   # the knees stay where they are

    from .tpl_v3 import _bone_pt
    zb = c.z_hip + 0.02 * c.S                                             # low on the hips, over the seat
    v = c.r.verts
    m = (np.abs(v[:, 2] - zb) < 0.015) & (np.abs(v[:, 0]) < 0.25)
    xr = float(np.abs(v[m, 0]).max()) + 0.012
    y0, y1 = float(v[m, 1].min()) - 0.012, float(v[m, 1].max()) + 0.012
    yc, yr = 0.5 * (y0 + y1), 0.5 * (y1 - y0)
    ring = [_bone_pt(c, "root", np.array([xr * math.cos(a), yc + yr * math.sin(a), zb])) for a in np.linspace(math.radians(180), math.radians(360), 11)]
    return _with_eq(fr, lambda spec, eq, ex: [dict(seg("bandL", ring[0], anchor, 0.0115, "band"), lay="p0"), dict(seg("bandR", ring[-1], anchor, 0.0115, "band"), lay="p0")] +
                    [dict(seg(f"band{i}", ring[i], ring[i + 1], 0.0115, "band"), lay=True) for i in range(10)])


# ================================================================== lunges, standing legs (keyframes)
def _strap_arms(c, anchor, bent=0.15):
    def tgt(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, sd)
        return sh + unit(anchor + X * SIDES[sd] * 0.12 - sh) * c.Lh * (1.0 - bent * 0.4)
    return arm_ik(tgt, (0, 0, 1), lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.6, -0.3, -0.6]), curl=0.9)


def _knee_up(sd, k):
    """Free leg spec with the knee driven up (0 = hanging, 1 = thigh level)."""
    return dict(thigh=unit(np.array([SIDES[sd] * 0.05, 0.05 + 0.95 * k, -1 + 1.0 * k])), knee=10 + 85 * k, kbend=np.array([0, -1, 0.0]),
                fdir=np.array([0, 1, -0.4]))


def _lunge_keys(c, depth=0.7, back=-0.72):
    w = c.hw * 0.5
    up = dict(fL=(-w, 0, 0), fR=(w, 0, 0), pz=c.pz * 0.98, py=0.0, pitch=4)
    bottom = dict(fL=(-w, 0, 0), fR=(w, back * c.S, 0), hR=70, pz=c.pz * (1 - 0.42 * depth), py=back * 0.32 * c.S, pitch=8)
    return up, bottom


def _keyed_free(c, kv, arms, equip, free=None):
    """keyed_stand with a free (FK) leg replacing a foot."""
    fr = keyed_stand(c, kv, equip=equip, arms=arms)
    if free:
        sd, spec_fn = free
        b0 = fr.build

        def build():
            spec, eq, ex = b0()
            spec["leg"][sd] = spec_fn
            return spec, eq, ex
        fr.build = build
        fr.planted = [s for s in fr.planted if s != sd]
    return fr


@x("suspension-reverse-lunge-to-knee-drive", "suspension-reverse-lunge-to-jump")
def susp_lunge_knee(c, t, L, row):
    """Facing the anchor holding the handles: the right foot steps back into a reverse lunge, then the body stands
    fast and drives the right knee up (the jump version leaves the floor off the front foot)."""
    jump = "jump" in row["key"]
    anchor = np.array([0.0, 1.35, 2.45])
    up, bottom = _lunge_keys(c)
    arms_d = dict(ua=(0.1, 0.6, 0.5), el=10)
    K = _keys([(0.0, dict(up, **arms_d)), (0.4, dict(bottom, **arms_d)), (0.7, dict(up, gR=0, **arms_d)),
               (0.85, dict(up, gR=0, gL=0 if jump else 1, pz=c.pz * 0.98 + (0.16 if jump else 0.0), hL=40 if jump else 0,
                           fL=(-c.hw * 0.5, 0, 0.14 if jump else 0), **arms_d)),
               (1.0, dict(up, gR=0, **arms_d))])
    kv = _interp(K, min(t, 0.9999))
    kup = 0.0
    if t > 0.45:
        kup = min(1.0, max(0.0, (t - 0.45) / 0.35)) if t < 0.95 else max(0.0, 1 - (t - 0.95) / 0.05)
    fr = _keyed_free(c, kv, _strap_arms(c, anchor), _handles(c, anchor), free=("R", _knee_up("R", kup)) if kup > 0.02 else None)
    return fr


@x("lunge-to-hamstring-stretch")
def lunge_ham(c, t, L, row):
    """Low lunge with the back knee down and the hands beside the front foot: the hips shift forward (hip flexor), then back over the knee
    while the front leg straightens on its heel with the toes up (hamstring) (cycle).  The back knee and the front heel never move."""
    from .tpl_x69 import _toes_up
    T1 = c.r.dims["R"]["T1"]
    f = _interp([(0.0, dict(f=0.0)), (0.30, dict(f=1.0)), (0.40, dict(f=1.0)), (0.72, dict(f=-1.0)), (0.84, dict(f=-1.0)), (1.0, dict(f=0.0))], min(t, 0.9999))["f"]
    fwd, back = max(0.0, f), max(0.0, -f)
    yk = -0.16 * c.S                                                      # the back knee
    a = math.radians(50 + 7 * fwd - 66 * back)                            # the back thigh, from upright over the knee: forward +
    d = np.array([-c.hw * 0.05, -math.sin(a), -math.cos(a)])
    hy, hz = yk + T1 * math.sin(a), 0.05 + T1 * math.cos(a)
    front = _toes_up(c, "L", -c.hw * 0.45, 4, 34 * back)
    front["ball"] = np.asarray(front["ball"], float) + np.array([0.0, yk + (0.675 if c.g == "m" else 0.665) * c.S - c.heel_y, 0.0])
    front["pole"] = np.array([-0.05, 0.6, 1.0])
    shin = np.array([0.0, -1.0, -0.03])
    flex = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(unit(d), unit(shin)))))))
    legs = {"L": front, "R": dict(thigh=d, knee=flex, kbend=shin, fdir=np.array([0, -1, -0.2]), fup=np.array([0, 0.2, 1]))}
    hx = np.array([SIDES["R"] * 0.0, 0.0, 0.0])
    fy = yk + 0.675 * c.S + 0.10 * c.S                                    # the hands beside the middle of the front foot
    arms = fam.tented(c, lambda D, Hp, c_, sd: np.array([-c.hw * 0.45 + SIDES[sd] * 0.20, fy - 0.10 * c.S * back, 0.002]), None, to=(0.05, 0.42), pole=(0.5, -1.0, 0.2))
    lean = fam.reach_by(c, lambda q: dict(pelvis=np.array([0.0, hy, hz]), pel=(q, 0, 0), spine=(14 * back, 0, 0)), lambda D, Hp, sd: arms[sd](D, Hp, c)["palm"], 30.0 + 16 * back, 100.0)
    fr = c.stand(legs, pz=hz, py=hy, pel=(lean, 0, 0), spine=(14 * back, 0, 0), neck=(-25 + 15 * back, 0, 0), arms=arms, balance=None, reach=False, planted=("L",), equip=[MAT(0.2)])
    fr.cons.append(("joint", "lowerleg01.R", 1, yk))
    return fam.knee_down(c, fr, "R")


@x("lunge-with-ankle-grab", "couch-stretch")
def lunge_ankle(c, t, L, row):
    """Half kneeling on the right knee: the right hand holds the back ankle (couch stretch: the back shin rests up
    against a wall) and the torso rises upright, hips pressing forward."""
    couch = row["key"] == "couch-stretch"
    k = L(0.0, 1.0)
    T1 = c.r.dims["R"]["T1"]
    fy = (0.66 if couch else 0.55) * c.S                                 # (couch stretch: the front knee at a right angle)
    py = 0.1 * c.S + 0.06 * k
    pz = T1 * 0.95 + 0.05
    knee_r = np.array([c.hw * 0.4, py - 0.18, 0.07])
    knee_r[1] = 0.1 * c.S - 0.18                                          # the knee stays where it is, the hip comes forward over it
    pz = knee_r[2] + math.sqrt(T1 ** 2 - (py - knee_r[1]) ** 2) - 0.004
    hipR = np.array([c.hw * 0.45, py, pz])
    d = unit(knee_r - hipR)
    shin = unit(np.array([0.0, -0.02 if couch else -0.25, 1.0]))        # the shin rises behind (foot toward the glutes); against a wall it stands upright
    flex = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(d, shin))))))
    legs = {"L": dict(ball=np.array([-c.hw * 0.45, fy + c.ball_y, SOLE]), yaw=4, heel=0, surf=0.0),
            "R": dict(thigh=d, knee=flex, kbend=shin, fdir=np.array([0, 0.0 if couch else -0.3, 1]), fup=np.array([0, -1, 0.0 if couch else 0.2]))}
    # the hand takes the ankle from outside: the fingers go round behind it, the thumb round in front of it
    armR = arm_ik(lambda D, Hp, c_, sd: c.J(D, Hp, "foot.R") - shin * 0.045 * c.S + np.array([0.050 * c.S, -0.012, 0.0]), (0.0, 0.62, -0.78), (0.8, -0.2, 0.3), key="palm", curl=0.72,
                  fing=(-0.10, -0.80, -0.60), sides="R")
    def on_thigh(k_, dx=0.0):        # the palm lies on the front thigh, k_ of the way from the knee to the hip
        def f(D, Hp, c_, sd):
            kn, hp = np.array([-c.hw * 0.45, fy - 0.02, 0.0]), c.J(D, Hp, "upperleg01.L")
            T, S_ = c.r.dims["L"]["T1"], c.r.dims["L"]["T2"]
            an = np.array([-c.hw * 0.45, fy, c.ankle_h])
            v = an - hp                                       # the knee of the planted leg (it points forward)
            d_ = float(np.linalg.norm(v))
            a_ = (T * T - S_ * S_ + d_ * d_) / (2 * d_)
            h_ = math.sqrt(max(T * T - a_ * a_, 0.0))
            u_ = v / d_
            w_ = unit(Y - u_ * float(Y @ u_))
            kn = hp + u_ * a_ + w_ * h_
            along = unit(kn - hp)
            up = unit(Z - along * float(along[2]))
            return kn * (1 - k_) + hp * k_ + X * dx + up * 0.072 * c.S
        return f

    def lie(tilt):                   # the fingers point along that thigh to the knee and a little down over it
        def f(D, Hp, c_, sd):
            kn, hp = on_thigh(0.0)(D, Hp, c_, sd), on_thigh(1.0)(D, Hp, c_, sd)
            return unit(unit(kn - hp) - Z * 0.12 + X * tilt)
        return f
    armL = arm_ik(on_thigh(0.10), (1, 0.2, 0), (0.9, -0.5, 0.1), key="palm", curl=0.12, fing=lie(0.0), sides="L")
    eq = [MAT(0.1)]
    if couch:
        eq.append(E("wall", (0, 0.1 * c.S - 0.18 - 0.062, 0), eid="wall"))
        # both hands on the front knee: the left one a little higher on the thigh, the right one at the knee
        armL = arm_ik(on_thigh(0.17, -0.040), (1, 0.2, 0), (-0.5, -1, 0.1), key="palm", curl=0.10, fing=lie(0.1), sides="L")
        armR = arm_ik(on_thigh(0.05, 0.036), (-1, 0.1, 0), (0.7, -1, 0.1), key="palm", curl=0.12, fing=lie(-0.15), sides="R")
    fr = c.stand(legs, pz=pz, py=py, pel=(L(22 if couch else 18, 2), 0, 0), spine=(L(8 if couch else 4, -6), 0, 0), arms=dict(armR, **armL), balance=None, reach=False,
                 planted=("L",), equip=eq)
    return fam.knee_down(c, fr, "R")


@x("knee-to-wall-ankle-mobilization")
def knee_wall(c, t, L, row):
    """Half kneeling facing a wall, the front toes about 10 cm from it and the hands on it: the front knee drives forward until it touches
    the wall while the heel stays down; the back knee stays where it is (side view)."""
    k = L(0.0, 1.0)
    dm = c.r.dims["R"]
    T1, T2 = dm["T1"], dm["T2"]
    fy = 0.45 * c.S
    face = fy + c.ball_y + 0.155
    kr = np.array([c.hw * 0.40, 0.0, 0.065])                             # the back knee on the mat
    kf = face - 0.056                                                    # the front knee touches the wall
    kz = 0.085 + math.sqrt(T2 ** 2 - (kf - fy) ** 2)
    hz = lambda y: kr[2] + math.sqrt(T1 ** 2 - y * y) - 0.004
    lo, hi = 0.0, 0.8 * T1
    for _ in range(24):
        m = 0.5 * (lo + hi)
        lo, hi = (m, hi) if math.hypot(kf - m, kz - hz(m)) > T1 else (lo, m)
    py = -0.02 + (lo + 0.02) * k
    pz = hz(py)
    d = unit(kr - np.array([c.hw * 0.45, py, pz]))
    shin = np.array([0.0, -1.0, -0.03])
    flex = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(d, shin))))))
    legs = {"L": dict(ball=np.array([-c.hw * 0.45, fy + c.ball_y, SOLE]), yaw=0, heel=0, surf=0.0, pole=np.array([0.0, 1.0, 0.4])),
            "R": dict(thigh=d, knee=flex, kbend=shin, fdir=np.array([0, -1, -0.2]), fup=np.array([0, 0.2, 1]))}
    hand = {sd: np.array([SIDES[sd] * c.sw * 0.56, face - 0.004, 1.0 * c.S]) for sd in "LR"}
    arms = arm_ik(lambda D, Hp, c_, sd: hand[sd], (-1, 0, 0), (0.7, -0.5, -0.8), key="palm", curl=0.05, fing=(0, 0, 1))
    lean = fam.reach_by(c, lambda a: dict(pelvis=np.array([0.0, py, pz]), pel=(a, 0, 0)), lambda D, Hp, sd: hand[sd], 4.0, 40.0, k=0.975)      # in the back position the chest leans to the wall
    return c.stand(legs, pz=pz, py=py, pel=(lean, 0, 0), neck=(-0.5 * lean, 0, 0), arms=arms, balance=None, reach=False, planted=("L",),
                   equip=[MAT(0.0), E("wall", (0, face, 0), R=rz(180), eid="wall")])


@x("deficit-calf-stretch")
def deficit_calf(c, t, L, row):
    """Balls of the feet on the edge of a step, hand on a rail: the weight shifts to the right foot and its heel
    sinks below the step."""
    sh = 0.18
    heel = L(0.0, -32.0)
    legs = {"L": dict(ball=np.array([-c.hw * 0.45, c.ball_y + 0.05, sh + SOLE]), yaw=6, heel=0, surf=sh),
            "R": dict(ball=np.array([c.hw * 0.45, c.ball_y + 0.05, sh + SOLE]), yaw=6, heel=heel, surf=sh)}
    armR = arm_ik(lambda D, Hp, c_, sd: np.array([0.45, 0.15, 1.0]), (0, 0, 1), (1, -0.3, -0.5), curl=0.9, sides="R")
    armL = arm_fk((0.12, 0.05, -1), elbow=12, sides="L")
    return c.stand(legs, hk=0.99, px=0.03, pel=(2, 0, 0), arms=dict(armR, **armL), balance=None, reach=True,
                   equip=[E("plyo_box", (0, c.ball_y + 0.05 - 0.035 + 0.15, 0), eid="step", size=(0.60, 0.30, sh)), E("rail", (0.47, 0.30, 0), eid="rail", h=1.0)])


# ================================================================== cardio machines
@x("stair-climber")
def stair_climber_m(c, t, L, row):
    """On the stair climber, hands light on the rails: the feet climb the moving steps one after the other (cycle)."""
    w = c.hw * 0.5
    st = lambda k: (-0.4 + 0.2 * k, 0.15 + 0.2 * k + 0.02)
    y1, z1 = st(1)
    y2, z2 = st(2)
    base = c.pz * 0.97
    rails = lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.36, 0.05, 1.05])
    arms = arm_ik(rails, (0, 0, 1), (0.6, -0.3, -1), curl=0.6)
    K = _keys([(0.0, dict(fL=(-w, y1, z1), sL=z1, fR=(w, y2, z2), sR=z2, pz=base + z1 + 0.08, py=y1 + 0.08, pitch=10)),
               (0.5, dict(fL=(-w, y2, z2), sL=z2, fR=(w, y1, z1), sR=z1, pz=base + z1 + 0.08, py=y1 + 0.08, pitch=10)),
               (1.0, dict(fL=(-w, y1, z1), sL=z1, fR=(w, y2, z2), sR=z2, pz=base + z1 + 0.08, py=y1 + 0.08, pitch=10))])
    kv = _interp(K, min(t, 0.9999))
    for sd, ph in (("L", 0.0), ("R", 0.5)):     # the stepping foot lifts over the step edge
        q = (t - ph) % 1.0
        if q < 0.5:
            kv["f" + sd] = np.asarray(kv["f" + sd], float) + np.array([0, 0, 0.07 * math.sin(math.pi * q / 0.5)])
            kv["g" + sd] = 0.0
    kv.update(ua=(0.1, 0.1, -1), el=20)
    return keyed_stand(c, kv, arms=arms, equip=[E("stair_climber", (0, 0, 0), eid="sc")])


@x("ski-ergometer")
def ski_erg_m(c, t, L, row):
    """Facing the ski erg, both handles held overhead: the arms pull down while the hips hinge and the knees bend,
    hands finishing by the thighs; then back up (rep)."""
    u = L(0.0, 1.0)
    legs = c.feet(w=c.hw * 0.8, toe=6, y=-0.55)
    top = lambda sd: np.array([SIDES[sd] * 0.09, -0.12, 1.95])

    def g(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, sd)
        up = sh + unit(np.array([SIDES[sd] * 0.1, 0.45, 1.0])) * c.Lh * 0.96
        Rb = D[c.r.bi("spine01")]
        low = c.lmk(D, Hp, "hip_front") + Rb @ np.array([SIDES[sd] * 0.225, 0.20, -0.1])
        return up * (1 - u) + low * u + Rb @ Y * 0.30 * c.S * math.sin(math.pi * u)      # the handles pass well in front of the face
    def thumb(D, Hp, c_, sd):                                             # the palms face each other, the cords come out on the thumb side
        v = g(D, Hp, c_, sd) - fam.shoulder(D, Hp, c, sd)
        return unit(np.array([-SIDES[sd] * 0.12, -v[2], v[1]]))
    arms = arm_ik(g, thumb, lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.7, -0.3, -0.6]), curl=0.9)
    fr = c.stand(legs, hk=0.99 - 0.12 * u, py=-0.55 - 0.05 * u, pel=(4 + 42 * u, 0, 0), arms=arms, balance=None, reach=True,
                 equip=[E("ski_erg", (0, -0.0, 0), eid="erg")])
    return _with_eq(fr, [seg("cordL", np.array([-0.04, 0.0, 1.9]), ("gripL", (0, 0, 0)), 0.006, "darksteel"),
                         seg("cordR", np.array([0.04, 0.0, 1.9]), ("gripR", (0, 0, 0)), 0.006, "darksteel")])


@x("recumbent-bike", "air-bike")
def bikes(c, t, L, row):
    """Recumbent: reclined against the backrest, hands on the side handles, pedalling in front (cycle).
    Air bike: upright, the moving arm handles pushed and pulled in time with the pedals (cycle)."""
    if row["key"] == "air-bike":
        fr = REG["bike"].fn(c, t, L, row)
        a = 2 * math.pi * t

        def handle(sd, ph):
            return np.array([SIDES[sd] * 0.24, 0.3 + 0.12 * math.cos(ph), 1.12])
        hands = {"R": handle("R", a), "L": handle("L", a + math.pi)}
        arms = arm_ik(lambda D, Hp, c_, sd: hands[sd], (0, 0, 1), (0.4, -1, -0.5), curl=0.9)
        b0 = fr.build

        def build():
            spec, eq, ex = b0()
            D, Hp = c.torso(spec)
            for sd in "LR":
                spec["arm"][sd] = arms[sd](D, Hp, c)
            eq = list(eq) + [seg(f"lever{sd}", np.array([SIDES[sd] * 0.22, 0.32, 0.42]), hands[sd] + np.array([0, 0, -0.075]), 0.02, "frame") for sd in "LR"]
            eq += [seg("laxle", np.array([-0.245, 0.32, 0.42]), np.array([0.245, 0.32, 0.42]), 0.022, "darksteel")]
            eq += [seg(f"ph{sd}", hands[sd] - Z * 0.085, hands[sd] + Z * 0.075, 0.0185, "rubber") for sd in "LR"]
            return spec, eq, ex
        fr.build = build
        return fr
    crank = np.array([0, 0.62, 0.45])
    a = 2 * math.pi * t
    seat = np.array([0, -0.25, 0.56])
    legs = {}
    for sd, ph in (("R", a), ("L", a + math.pi)):
        p = crank + np.array([SIDES[sd] * 0.13, 0.17 * math.cos(ph), 0.17 * math.sin(ph)])
        legs[sd] = dict(ankle=p + np.array([0, -0.09, 0.05]), fdir=np.array([0, 0.3, 1.0]), fup=np.array([0, -1, 0.3]),
                        pole=np.array([SIDES[sd] * 0.1, 0.3, 1.0]))
    arms = arm_ik(lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.3, -0.2, 0.6]), (0, 1, 0), (0.6, 0, 1), curl=0.9)
    return c.stand(legs, pz=seat[2] + 0.1, py=seat[1], pel=(-24, 0, 0), arms=arms, balance=None, reach=False, planted=(),
                   equip=[E("recumbent", (0, 0, 0), eid="rb")],
                   settle=[("plane", seat + np.array([0, 0, 0.04]), Z, X, 0.1, Y, 0.14, 0.01, "pelvis")])


# ================================================================== one-arm rows and the cable kickback
def _row_one(c, t, L, stance, src, palm_up=False, kneel=False):
    """One-arm row of a handle from a point in front (src): the right elbow drives back to the hip."""
    u = L(0.0, 1.0)

    def g(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, "R")
        reach = sh + unit(src - sh) * fam.long(c, D, src - sh)
        Rb = D[c.r.bi("spine01")]
        rowed = sh + Rb @ (np.array([0.075, 0.075, -0.315]) * c.S)
        return reach * (1 - u) + rowed * u
    thumb = (lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ unit(np.array([0, 0.2, 1]) * (1 - u) + np.array([1, 0, 0]) * u)) if palm_up else (0, 0, 1)
    armR = arm_ik(g, thumb, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ np.array([0.45 - 0.15 * u, -0.4 - 0.6 * u, -1.0 + 1.0 * u]), curl=0.9, sides="R")
    armL = arm_fk((0.15, 0.3, -1), elbow=40, sides="L")
    if kneel:
        T1 = c.r.dims["R"]["T1"]
        legs = {"R": dict(ball=np.array([-c.hw * 0.4, 0.42 * c.S + c.ball_y, SOLE]), yaw=4, heel=0),
                "L": dict(thigh=unit(np.array([0.08, -0.2, -1])), knee=92, kbend=np.array([0, -1, 0]), fdir=np.array([0, -1, -0.2]), fup=np.array([0, 0.2, 1]))}
        # left knee down, right foot forward (opposite foot forward to the rowing arm)
        legs = {"L": dict(ball=np.array([-c.hw * 0.45, 0.42 * c.S + c.ball_y, SOLE]), yaw=4, heel=0),
                "R": dict(thigh=unit(np.array([0.06, -0.2, -1])), knee=92, kbend=np.array([0, -1, 0]), fdir=np.array([0, -1, -0.2]), fup=np.array([0, 0.2, 1]))}
        fr = c.stand(legs, pz=T1 + 0.1, py=0.05, pel=(8 + 4 * u, 0, L(0, 14)), spine=(0, 0, L(-12, 10)), arms=dict(armR, **armL), balance=None,
                     reach=False, planted=("L",), equip=[MAT(0.1)])
        return fam.knee_down(c, fr, "R")
    legs = stance
    return c.stand(legs, hk=0.96, pel=(L(28, 18), 0, L(-6, 12)), spine=(0, 0, L(-14, 10)), arms=dict(armR, **armL), balance="com")


@x("single-arm-band-row")
def sa_band_row(c, t, L, row):
    """A band anchored at waist height in front, the end in the right hand: the elbow drives back until the hand
    reaches the side."""
    anchor = np.array([0.0, 1.25 * c.S, 1.0])
    fr = _row_one(c, t, L, c.feet(w=c.hw * 0.9, toe=8), anchor)
    return _with_eq(fr, [E("band_anchor", anchor * np.array([1, 1, 0]), eid="post", h=float(anchor[2])),
                         seg("band", anchor, ("gripR", (0, 0, 0)), 0.009, "band")])


@x("shotgun-row", "half-kneeling-shotgun-row")
def shotgun_row(c, t, L, row):
    """A low cable handle in the right hand with the left foot forward (or half kneeling on the right knee): reach
    forward to stretch the lat, then drive the elbow back to the hip turning the palm up."""
    kneel = "kneeling" in row["key"]
    pul = np.array([0.0, 1.35 * c.S, 0.35 if not kneel else 0.5])
    stance = {"L": c.foot(-c.hw * 0.45, 0.25 * c.S, 6), "R": dict(c.foot(c.hw * 0.45, -0.3 * c.S, 10), heel=45)}
    fr = _row_one(c, t, L, stance, pul, palm_up=True, kneel=kneel)
    return _with_eq(fr, [E("cable_tower", np.array([0.0, pul[1] + 0.12, 0.0]), R=rz(180), eid="tower", pulley_h=float(pul[2])),
                         seg("cable", pul, ("gripR", (0, 0, 0)), 0.005, "darksteel")])


@x("cable-glute-kickback")
def cable_kickback(c, t, L, row):
    """Facing the cable machine holding its frame with both hands, an ankle strap on the right ankle from the low
    pulley: hinged slightly forward, the right leg drives back and up."""
    u = L(0.0, 1.0)
    tower_y = 0.65 * c.S
    leg = dict(thigh=unit(np.array([0.05, -0.75 * u + 0.05, -1])), knee=8 + 6 * u, kbend=np.array([0, -1, 0]), fdir=np.array([0, 0.3, -1]))
    gy, gz = tower_y - 0.10, 1.13 * c.S                                   # two upright grips on the uprights of the column
    arms = arm_ik(lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.16, gy, gz]), (0, 0, 1), (0.5, -0.4, -1), curl=0.9)
    legs = {"L": c.foot(-c.hw * 0.3, 0, 6), "R": leg}
    pul = np.array([0.0, tower_y - 0.02, 0.12])
    fr = c.stand(legs, hk=0.97, pel=(L(14, 22), 0, 0), arms=arms, planted=("L",), balance="com",
                 equip=[E("cable_tower", np.array([0.0, tower_y + 0.1, 0.0]), R=rz(180), eid="tower", pulley_h=0.12)])
    more = kit.ankle_cable(pul, "R", "k")
    for sd in "LR":
        x_ = SIDES[sd] * 0.16
        more += [seg(f"tg{sd}", np.array([x_, gy, gz - 0.11]), np.array([x_, gy, gz + 0.11]), 0.0165, "rubber")]
        more += [seg(f"tb{sd}{q}", np.array([x_, gy, gz + z_]), np.array([x_, tower_y + 0.12, gz + z_]), 0.013, "frame") for q, z_ in enumerate((-0.10, 0.10))]
    return _with_eq(fr, more)


# ================================================================== small implements, machines
@x("wrist-roller")
def wrist_roller_m(c, t, L, row):
    """Arms straight out in front at shoulder height holding the roller bar overhand: the wrists turn one after the
    other, winding the cord until the plate rises (cycle)."""
    a = 2 * math.pi * t

    def g(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, sd)
        return sh + np.array([-SIDES[sd] * 0.06, c.Lh * 0.95, -0.04])
    curls = {sd: 0.85 for sd in "LR"}
    armsik = arm_ik(g, lambda D, Hp, c_, sd: -SIDES[sd] * X, lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.4, -0.2, -1]), curl=0.88,
                    fing=lambda D, Hp, c_, sd: np.array([0, 1, 0.1 + 0.6 * math.cos(a + (0 if sd == "R" else math.pi))]))
    fr = _stand(c, t, L, arms=armsik)
    drop = 0.55 - 0.25 * t

    def roller(spec, eq, ex):
        mid = lambda pts, D, Hp, cx: 0.5 * (np.asarray(pts["gripL"], float) + np.asarray(pts["gripR"], float))
        low = lambda pts, D, Hp, cx: mid(pts, D, Hp, cx) - np.array([0, 0, drop])
        return [_dowel(da=0.04, db=0.04), seg("cord", mid, low, 0.004, "rope"),
                seg("plate", lambda p, D, Hp, cx: low(p, D, Hp, cx) + np.array([0, -0.012, -0.1]), lambda p, D, Hp, cx: low(p, D, Hp, cx) + np.array([0, 0.012, -0.1]), 0.1, "rubber")]
    return _with_eq(fr, roller)


@x("finger-curl")
def finger_curl(c, t, L, row):
    """Standing, a barbell held palms up at the thighs: the bar rolls down to the fingertips and the fingers curl
    it back into the palms, then the wrists curl up."""
    u = L(0.0, 1.0)
    fr = _stand(c, t, L, hold="bar_hang_sup")
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        for sd, A in spec.get("arm", {}).items():
            if isinstance(A, dict):
                A["curl"] = 0.95 * u + 0.25
        return spec, eq, ex
    fr.build = build
    return fr


@x("hand-gripper")
def hand_gripper(c, t, L, row):
    """Standing, the forearm bent in front with a hand gripper in the right hand: the hand squeezes the handles
    together and opens slowly."""
    u = L(0.0, 1.0)
    armR = arm_fk((0.15, 0.25, -1), elbow=95, bend=(0, 1, 0.2), thumb="up", curl=0.4 + 0.55 * u, sides="R")
    armL = arm_fk((0.1, 0.05, -1), elbow=12, sides="L")
    return _stand(c, t, L, arms=dict(armR, **armL), equip=[H("gripper", "R", off=(0, 0, 0.04))])


@x("plate-flips")
def plate_flips(c, t, L, row):
    """A light plate pinched by its top rim in front of the thigh: a small toss turns it half a rotation and the
    hand catches it by the rim again (cycle)."""
    a = math.pi * t
    hop = 0.12 * math.sin(math.pi * t)
    armR = arm_fk((0.08, 0.35 + 0.2 * math.sin(math.pi * t), -1), elbow=25 + 25 * math.sin(math.pi * t), thumb="fwd", curl=0.5, sides="R")
    armL = arm_fk((0.1, 0.05, -1), elbow=12, sides="L")
    fr = _stand(c, t, L, arms=dict(armR, **armL))

    def plate(spec, eq, ex):
        def ctr(pts, D, Hp, cx, s):
            g = np.asarray(pts["gripR"], float)
            c0 = g + np.array([0, 0.0, -0.14 + hop])
            ax = np.array([0, math.cos(a), math.sin(a)]) * 0.03 * s
            return c0 + ax
        return [seg("plate", lambda p, D, Hp, cx: ctr(p, D, Hp, cx, 0.7), lambda p, D, Hp, cx: ctr(p, D, Hp, cx, -0.7), 0.14, "rubber"),
                seg("hub", lambda p, D, Hp, cx: ctr(p, D, Hp, cx, 0.86), lambda p, D, Hp, cx: ctr(p, D, Hp, cx, -0.86), 0.030, "steel")]
    return _with_eq(fr, plate)


@x("single-leg-leg-press")
def sl_leg_press(c, t, L, row):
    """The 45-degree leg press with only the right foot on the middle of the platform; the left foot rests down on
    the frame."""
    fr = REG["leg_press"].fn(c, t, L, row)
    b0 = fr.build

    def build():
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        R0 = D[c.r.bi("root")]
        spec["leg"]["L"] = dict(thigh=unit(R0 @ np.array([-0.15, 0.85, -0.32])), knee=95, kbend=R0 @ np.array([0, -0.2, -1]),
                               fdir=R0 @ np.array([0, 0.4, -1]))
        if "ball" in spec["leg"].get("R", {}):
            spec["leg"]["R"]["ball"] = np.asarray(spec["leg"]["R"]["ball"], float) + np.array([-0.12, 0, 0])
        if "ankle" in spec["leg"].get("R", {}):
            spec["leg"]["R"]["ankle"] = np.asarray(spec["leg"]["R"]["ankle"], float) + np.array([-0.13, 0, 0])
        return spec, eq, ex
    fr.build = build
    fr.planted = []
    return fr


@x("dumbbell-v-sit-cross-jab")
def vsit_jab(c, t, L, row):
    """Sitting leaned back in a V with the knees bent and the feet up, light dumbbells by the face: the right hand
    punches across the body with a small turn (alternating)."""
    k = L(0.0, 1.0)
    legs = legs_fk((0.06, 0.55, 0.55), knee=80, kbend=(0, 1, -1))

    def gR(D, Hp, c_, sd):
        sh = fam.shoulder(D, Hp, c, "R")
        Rb = D[c.r.bi("spine01")]
        guard = c.lmk(D, Hp, "forehead") + Rb @ np.array([0.12, 0.13, -0.16]) * c.S
        punch = sh + Rb @ unit(np.array([-0.35, 1.0, 0.05])) * c.Lh * 0.95
        return guard * (1 - k) + punch * k
    armR = arm_ik(gR, lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ unit(np.array([-0.35 - 0.65 * k, -1.0 + k, 0.1])), (0.6, -0.2, -1.0), curl=0.9, sides="R")
    armL = arm_ik(lambda D, Hp, c_, sd: c.lmk(D, Hp, "forehead") + D[c.r.bi("spine01")] @ np.array([-0.12, 0.13, -0.16]) * c.S,
                  lambda D, Hp, c_, sd: D[c.r.bi("spine01")] @ unit(np.array([0.35, -1.0, 0.1])), (0.6, -0.2, -1.0), curl=0.9, sides="L")
    return fam.floor_body(c, pitch=-35, legs=legs, arms=dict(armR, **armL), spine=(10, 0, -22 * k), py=0.0, pz=0.12,
                          equip=[MAT(0.1), H("dumbbell", "L"), H("dumbbell", "R")])


# ================================================================== more floor moves (part I)
@x("mini-band-plank-with-straight-leg-kickback")
def mb_plank_kick(c, t, L, row):
    """Forearm plank with a mini band round the ankles: one straight leg lifts back and up against the band and
    lowers (alternating)."""
    k = L(0.0, 1.0)

    def kick(R0, q):
        return dict(thigh=R0 @ unit(np.array([0.03, -0.42 * q, -1.0])), knee=4, kbend=R0 @ np.array([0, -1, 0]), fdir=R0 @ _toes(q))
    return fam.leaving(c, fam.plank(c, elbows=True, feet_w=0.14 * c.S, equip=[MATP()], hands_on=True), k, kick)


@x("seated-point-and-flex")
def seated_point_flex(c, t, L, row):
    """Sitting tall on the mat with straight legs, a band round the balls of the feet held in both hands: the feet
    point away and pull back (flex)."""
    p = L(-0.45, 0.85)                          # foot direction: -: pulled back (flex), +: pointed
    legs = legs_fk((0.0, 1.0, -0.02), knee=3, kbend=(0, 0, -1), fdir=(0, p, 1 - abs(p) * 0.6))
    arms = arm_ik(lambda D, Hp, c_, sd: c.lmk(D, Hp, "chest") + np.array([SIDES[sd] * 0.16, 0.22, -0.18]), (0, 0, 1), (1, -0.3, -0.6), curl=0.9)
    fr = fam.floor_body(c, pitch=-8, legs=legs, arms=arms, py=0.0, pz=0.12, equip=[MAT(0.2)])

    def band(spec, eq, ex):
        def foot(sd):
            return lambda pts, D, Hp, cx: np.asarray(Hp[c.r.bi(f"toe1-1.{sd}")], float) + np.array([0, 0.03, 0.0])
        return [seg("bandL", foot("L"), ("gripL", (0, 0, 0)), 0.009, "band"), seg("bandR", foot("R"), ("gripR", (0, 0, 0)), 0.009, "band"),
                seg("bandF", foot("L"), foot("R"), 0.009, "band")]
    return _with_eq(fr, band)


@x("mini-band-hip-flexor")
def mb_hip_flexor(c, t, L, row):
    """On the back with a mini band round both feet: one knee drives toward the chest against the band while the
    other leg stays long (alternating)."""
    k = L(0.0, 1.0)
    legs = {"L": legs_fk((0.04, 1.0, 0.08), knee=4, kbend=(0, 0, -1), sides="L")["L"],
            "R": legs_fk((0.06, 1.0 - 1.25 * k, 0.08 + 0.92 * k), knee=4 + 100 * k, kbend=(0, 1, -0.3), sides="R")["R"]}
    return supine_legs(c, legs, arms=palms_floor(c, -0.12))


def _ninety(front_sd, lift=0.0, lean=0.0):
    """90/90 seat: the front leg's thigh forward with the shin across, the back leg's thigh out to the side with the
    shin behind (world FK specs)."""
    s = SIDES[front_sd]
    other = "L" if front_sd == "R" else "R"
    front = dict(thigh=unit(np.array([s * 0.35, 1.0, -0.05 - lift])), knee=92, kbend=np.array([-s, 0.0, -0.05]), fdir=np.array([-s, 0.2, -0.1]),
                 fup=np.array([0, 0, 1]))
    back = dict(thigh=unit(np.array([-s * 1.0, 0.25, -0.05 - lift])), knee=92, kbend=np.array([0.0, -1.0, -0.05]), fdir=np.array([-s * 0.9, -0.55, -0.02]),
                fup=np.array([-s * 0.45, 0.85, 0.35]))                                                             # (on its inner edge)
    return {front_sd: front, other: back}


@x("shin-box-quad-stretch")
def shin_box_quad(c, t, L, row):
    """Sitting in a 90/90, hands on the floor behind: the hips push forward and the torso leans back a little so the
    front of the back hip stretches."""
    k = L(0.0, 1.0)
    a0, ys = fam.lean_on_hands(c, back=0.17)
    a0 += 4.0 if c.g == "m" else 0.0                                     # (with the fingers turned out the arm is a little shorter)
    arms = arm_ik(lambda D, Hp, c_, sd: np.array([SIDES[sd] * c.sw * 0.56, ys - 0.17, 0.012]), (0.55, 1, 0), lambda D, Hp, c_, sd: np.array([SIDES[sd], -0.6, 0.2]),
                  key="palm", curl=0.05, fing=(1, -0.55, 0))          # fingers out and back: as far as a straight arm can turn them
    arms = fam.palm_stays(arms)
    return fam.floor_body(c, pitch=-a0 - 5 * k, legs=_ninety("R"), arms=arms, spine=(-11 * k, 0, 0), neck=(6 * k, 0, 0), py=0.0, pz=0.12, equip=[MAT(0.1)])


@x("hip-flow")
def hip_flow(c, t, L, row):
    """The 90/90 switch: the feet stay wide on the floor and only turn on their heels.  With the hands on the floor behind both knees
    tip over to one side; then the chest turns to the front shin and leans over it with a long back, the hands on that shin
    (alternating sides)."""
    from .rig import body_rot
    k = L(0.0, 1.0)
    S, dm = c.S, c.r.dims["R"]
    T1, T2 = dm["T1"], dm["T2"]
    u, v = smoother(k / 0.60), smoother((k - 0.42) / 0.58)
    a0, ys = fam.lean_on_hands(c, back=0.13)
    yaw = 34.0 * u + 32.0 * v
    y_ = math.radians(yaw)
    pel = (-a0 * math.cos(y_) * (1 - v) + 27.0 * v, a0 * math.sin(y_) * (1 - v), yaw)
    turn = np.array([[math.cos(y_), math.sin(y_), 0.0], [-math.sin(y_), math.cos(y_), 0.0], [0.0, 0.0, 1.0]])      # the frame that turns with the body
    p = np.array([0.0, 0.0, 0.105 * S])
    R0 = body_rot(*pel)
    hipo = c.r.joint("upperleg01.R") - c.r.pc_rest
    legs, knee = {}, {}
    for sd in "LR":
        s = SIDES[sd]
        hip = p + R0 @ (hipo * np.array([s, 1.0, 1.0]))
        an = np.array([s * 0.47 * S, 0.37 * S, 0.088 * (1 - u) + 0.062 * u])
        d = an - hip
        n = float(np.linalg.norm(d))
        w = d / n
        al = (T1 * T1 - T2 * T2 + n * n) / (2 * n)
        rho = math.sqrt(max(T1 * T1 - al * al, 1e-6))
        C = hip + w * al
        e1 = unit(Z - w * float(w[2]))
        e2 = np.cross(w, e1)
        e2 = e2 if e2[0] > 0 else -e2
        th = u * math.acos(float(np.clip((0.064 - C[2]) / (rho * e1[2]), -1.0, 1.0)))           # from knees up to the knee on the floor
        out = e1 * math.cos(th) + e2 * math.sin(th)
        kn = knee[sd] = C + out * rho
        q = unit(an - kn)
        front = kn - hip
        front = unit(front - q * float(front @ q))
        flat = unit(np.array([s * 0.55, 1.0, 0.0]))
        fd = unit(flat * (1 - u) + (front * 0.86 + q * 0.5) * u)
        up = Z * (1 - u) - q * u
        legs[sd] = dict(ankle=an, pole=out, fdir=fd, fup=unit(up - fd * float(up @ fd)))
    an = np.array([0.47 * S, 0.37 * S, 0.062])

    def hand(sd):
        s = SIDES[sd]

        def f(D, Hp, c_):
            p0 = np.array([s * c.sw * 0.56, ys - 0.13, 0.012])
            p2 = knee["R"] + (an - knee["R"]) * (0.10 if sd == "R" else 0.72) + Z * 0.066
            p1 = np.array([0.52, -0.28, 0.34]) * S if sd == "R" else np.array([-0.56, 0.26, 0.50]) * S
            q = p0 * (1 - v) ** 2 + p1 * 2 * v * (1 - v) + p2 * v * v
            a = 1.07 + (math.pi - 1.07) * v                              # the fingers point out and back at first
            fg = turn @ np.array([s * math.sin(a), -math.cos(a), 0.10 * math.sin(math.pi * v) - 0.12 * v])
            tb, fg = fam.lay(Z, fg, sd)
            return dict(palm=q, thumb=tb, fing=fg, pole=turn @ np.array([s, -0.6, 0.2 + 0.2 * v]), curl=0.05 + 0.18 * v, wrist_max=114.0)
        return f
    return c.stand(legs, pz=float(p[2]), pel=pel, spine=(4 * v, 0, -22 * u * (1 - v)), neck=(-4 * v, 0, 12 * u * (1 - v)), arms={sd: hand(sd) for sd in "LR"},
                   balance=None, reach=False, planted=(), equip=[MAT(0.1)], settle=[("floor_part", c._region("hips"), SKIN_FLOOR)])


# ================================================================== balance trainer seated, straps (part J)
def _dome_seat(c, legs, k_lean=0.0):
    """Sitting on the top of a balance trainer, leaning back on straight arms, the hands on the dome behind the hips."""
    def hand(sd):
        s = SIDES[sd]
        P = np.array([s * 0.155, -0.205, 0.0])
        q = np.array([P[0], P[1] + 0.04]) / 0.32
        P[2] = 0.03 + 0.192 * math.sqrt(1.0 - float(q @ q)) + 0.004
        n = np.array([q[0] / 0.32, q[1] / 0.32, (P[2] - 0.034) / 0.192 ** 2])
        t, f = fam.lay(n, np.array([s * 0.35, -1.0, -0.4]), sd)

        def g(D, Hp, c_):
            return dict(palm=P, thumb=t, fing=f, pole=np.array([s * 0.8, -0.7, 0.2]), curl=0.12)
        return g
    lean = 31.0 if c.g == "m" else 42.0
    return fam.floor_body(c, pitch=-lean - 5 * k_lean, legs=legs, arms={sd: hand(sd) for sd in "LR"}, py=0.0, pz=DOME + 0.1,
                          equip=[E("bosu", (0, -0.04, 0), eid="bosu")],
                          settle=[("plane", np.array([0, -0.02, DOME]), Z, X, 0.15, Y, 0.15, 0.01, "pelvis")])


@x("balance-trainer-braced-bicycle-kick")
def bt_bicycle(c, t, L, row):
    """Sitting on the dome, hands on its edge behind, feet off the floor: one knee draws to the chest while the other
    leg straightens forward, pedalling (cycle)."""
    a = 2 * math.pi * t
    legs = {}
    for sd, ph in (("R", a), ("L", a + math.pi)):
        k = 0.5 + 0.5 * math.cos(ph)       # 1: knee in, 0: leg long
        legs[sd] = dict(thigh=unit(np.array([SIDES[sd] * 0.08, 0.9 - 0.4 * k, 0.15 + 0.75 * k])), knee=8 + 105 * k, kbend=np.array([0, 0.3, -1]),
                        fdir=np.array([0, 0.5, 1]))
    return _dome_seat(c, legs)


@x("balance-trainer-braced-frog-kick")
def bt_frog(c, t, L, row):
    """Sitting on the dome, hands behind, heels together: the knees draw in toward the chest, then both legs kick
    out straight together."""
    k = L(1.0, 0.0)
    legs = {sd: dict(thigh=unit(np.array([SIDES[sd] * (0.06 + 0.25 * k), 0.9 - 0.4 * k, 0.2 + 0.75 * k])), knee=6 + 105 * k,
                     kbend=np.array([-SIDES[sd] * 0.3 * k, 0.3, -1]), fdir=np.array([0, 0.5, 1])) for sd in "LR"}
    fr = _dome_seat(c, legs)
    b0 = fr.build

    def build():                         # the soles side by side the whole way, the knees fall a little open
        spec, eq, ex = b0()
        D, Hp = c.torso(spec)
        for sd in "LR":
            q = spec["leg"][sd]
            th = unit(D[c.r.bi("root")] @ np.zeros(3) + np.asarray(q["thigh"], float))
            dm, hip = c.r.dims[sd], c.J(D, Hp, f"upperleg01.{sd}")
            kb = np.asarray(q["kbend"], float)
            kb = unit(kb - th * float(kb @ th))
            a = math.radians(q["knee"])
            ank = hip + th * dm["T1"] + (th * math.cos(a) + kb * math.sin(a)) * dm["T2"]
            ank[0] = SIDES[sd] * 0.052
            spec["leg"][sd] = dict(ankle=ank, fdir=np.array([SIDES[sd] * 0.12, 0.5, 1.0]), fup=np.array([0.0, -1.0, 0.5]), pole=np.array([SIDES[sd] * 0.55, 0.1, 1.0]))
        return spec, eq, ex
    fr.build = build
    return fr


@x("balance-trainer-single-leg-lift")
def bt_sl_lift(c, t, L, row):
    """Sitting on the dome leaning back, hands on its edge: one straight leg lifts and lowers while the other foot
    rests on the floor (alternating)."""
    k = L(0.0, 1.0)
    legs = {"L": dict(thigh=unit(np.array([-0.1, 0.85, -0.25])), knee=85, kbend=np.array([0, 0.1, -1]), fdir=np.array([0, 1, -0.2])),
            "R": dict(thigh=unit(np.array([0.08, 0.9, 0.0 + 0.6 * k])), knee=5, kbend=np.array([0, 0, -1]), fdir=np.array([0, 0.3, 1]))}
    return _dome_seat(c, legs)


@x("balance-trainer-reverse-hyperextension")
def bt_rev_hyper(c, t, L, row):
    """Face down over the dome with the hips on top and the forearms on the floor: the straight legs lift to body level
    and lower."""
    k = L(0.0, 1.0)
    legs = legs_fk((0.0, -0.95, -0.36 + 0.54 * k), knee=4, kbend=(0, 0, 1), fdir=(0, -0.3 - 0.4 * k, -1))
    arms = arm_ik(lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.2, 0.66, 0.004]), (-1, 0.2, 0), (0.3, -1, 0.3), key="palm", curl=0.1, fing=(0, 1, 0))
    return fam.floor_body(c, pitch=72, legs=legs, arms=arms, py=0.0, pz=DOME + 0.12, equip=[MAT(0.0), E("bosu", (0, 0.17, 0), eid="bosu")],
                          settle=[("plane", np.array([0, 0.17, DOME]), Z, X, 0.12, Y, 0.11, 0.012)])


@x("suspension-sprinter-start")
def susp_sprinter(c, t, L, row):
    """Facing away from the anchor with the handles at the chest, leaning forward on the taut straps in a sprint
    start: the back knee drives forward and up, then steps back."""
    anchor = np.array([0.0, -1.2, 2.45])
    k = L(0.0, 1.0)

    def chest(D, Hp, c_, sd):
        return c.lmk(D, Hp, "chest") + D[c.r.bi("spine01")] @ np.array([SIDES[sd] * 0.16, 0.1, 0.05])
    arms = arm_ik(chest, (0, 0, 1), lambda D, Hp, c_, sd: np.array([SIDES[sd] * 0.8, -0.6, -0.4]), curl=0.9)
    knee = dict(thigh=unit(np.array([0.05, -0.55 + 1.5 * k, -1 + 0.95 * k])), knee=30 + 60 * k, kbend=np.array([0, -1, 0]), fdir=np.array([0, 1, -0.4]))
    legs = {"L": dict(c.foot(-c.hw * 0.4, 0.15, 6), heel=20), "R": knee}
    fr = c.stand(legs, hk=0.95, py=0.12, pel=(28, 0, 0), spine=(4, 0, 0), arms=arms, balance=None, reach=True, planted=("L",),
                 equip=[dict(E("trx_anchor", anchor * np.array([1, 1, 0]), eid="trx", h=2.45), fit=False)])
    return _with_eq(fr, [seg("strapL", anchor, ("gripL", (0, 0, 0)), 0.012, "strap"), seg("strapR", anchor, ("gripR", (0, 0, 0)), 0.012, "strap")])


@x("balance-trainer-suspension-squat-jump")
def bt_susp_squat_jump(c, t, L, row):
    """Standing on the flat side of an upturned balance trainer facing the anchor, holding the handles: squat, a small
    jump, a soft landing on the platform (cycle)."""
    anchor = np.array([0.0, 1.35, 2.45])
    hh = 0.25
    w = c.hw * 0.55
    K = _keys([(0.0, dict(fL=(-w, 0, hh), fR=(w, 0, hh), sL=hh, sR=hh, pz=c.pz * 0.97 + hh, pitch=4)),
               (0.35, dict(fL=(-w, 0, hh), fR=(w, 0, hh), sL=hh, sR=hh, pz=c.pz * 0.68 + hh, pitch=26)),
               (0.55, dict(fL=(-w, 0, hh + 0.14), fR=(w, 0, hh + 0.14), gL=0, gR=0, hL=35, hR=35, pz=c.pz * 0.99 + hh + 0.15, pitch=2)),
               (0.75, dict(fL=(-w, 0, hh), fR=(w, 0, hh), sL=hh, sR=hh, pz=c.pz * 0.74 + hh, pitch=22)),
               (1.0, dict(fL=(-w, 0, hh), fR=(w, 0, hh), sL=hh, sR=hh, pz=c.pz * 0.97 + hh, pitch=4))])
    kv = _interp(K, min(t, 0.9999))
    kv.update(ua=(0.1, 0.6, 0.4), el=10)
    return keyed_stand(c, kv, arms=_strap_arms(c, anchor), equip=_handles(c, anchor) + [E("bosu", (0, 0.0, hh), R=rx(180), eid="bosu")])


@x("suspension-hamstring-runner")
def susp_ham_runner(c, t, L, row):
    """On the back with the heels in the straps and the hips lifted: one heel pulls in toward the glutes while the
    other leg stays straight (alternating)."""
    k = L(0.0, 1.0)
    fh = 0.45
    anchor = np.array([0.0, 1.6, 2.45])
    legs = {"L": legs_fk((0.05, 0.96, 0.1), knee=4, kbend=(0, 0, -1), fdir=(0, -0.2, 1), sides="L")["L"],
            "R": legs_fk((0.06, 0.96 - 0.55 * k, 0.1 + 0.6 * k), knee=4 + 110 * k, kbend=(0, 0.2, -1), fdir=(0, -0.2, 1), sides="R")["R"]}
    fr = fam.floor_body(c, pitch=-72, legs=legs, arms=palms_floor(c, -0.12), py=0.0, pz=0.32, equip=[MAT(0.2)],
                        settle=[("floor", SKIN_FLOOR)])

    def straps(spec, eq, ex):
        def heel(sd):
            return lambda pts, D, Hp, cx: np.asarray(Hp[c.r.bi(f"foot.{sd}")], float) + np.array([0, -0.03, -0.02])
        return [dict(E("trx_anchor", anchor * np.array([1, 1, 0]), eid="trx", h=2.45), fit=False),
                seg("strapL", anchor, heel("L"), 0.012, "strap"), seg("strapR", anchor, heel("R"), 0.012, "strap")]
    return _with_eq(fr, straps)
