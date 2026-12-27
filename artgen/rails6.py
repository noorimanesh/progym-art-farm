"""A Smith bar only travels straight up and down.

The archetypes move a bar the way a free bar moves (back over the shoulders in a press, over the middle of the foot in a squat).  On
the machine it stays on its rails: either the hands follow the rails and the body stays where it is, or the body stands under the bar."""
import math

import numpy as np

# how much the start pose decides where the rails stand (the rest: the end pose)
HANDS = {"smith-machine-bench-press": 0.75, "smith-machine-incline-press": 0.75, "smith-machine-close-grip-bench-press": 0.95, "smith-machine-decline-press": 0.6,
         "smith-machine-shoulder-press": 1.0, "smith-machine-bent-over-row": 0.0, "smith-machine-upright-row": 0.5, "smith-machine-stiff-leg-deadlift": 1.0,
         "smith-machine-hip-thrust": 0.5, "smith-machine-glute-bridge": 0.5, "smith-machine-shrug": 0.5, "smith-machine-behind-the-back-shrug": 0.5,
         "smith-machine-hang-power-clean": 0.0}
# and how much further forward they stand, so that the bar passes in front of the legs
AHEAD = {"smith-machine-stiff-leg-deadlift": 0.010, "smith-machine-hang-power-clean": 0.026}
BODY = {"smith-machine-squat": 1.0, "smith-machine-calf-raise": 1.0, "smith-machine-split-squat": 0.5, "smith-machine-reverse-calf-raise": 1.0}


def _bar_y(pose, axis=1):
    for e in pose.equip:
        if e["kind"] in ("smith_bar", "barbell") and e.get("M") is not None:
            return float(np.asarray(e["M"], float)[axis, 3])
    return None


def rail(ctx, tpl, row):
    """Where the rails stand for this move and this athlete (one place for the whole loop)."""
    key = row["key"]
    memo = ctx.__dict__.setdefault("_rail", {})
    if key not in memo:
        keep = {k: dict(ctx.r.__dict__.get(k) or {}) for k in ("_twist", "_laid")}
        sec, ctx.r.sec_offsets = getattr(ctx.r, "sec_offsets", None), None
        ys, zs, shin, face = [], [], [], -9.0
        for t in (0.0, 1.0):
            L = (lambda a, b: tuple(b) if isinstance(b, (tuple, list)) else b) if t else (lambda a, b: tuple(a) if isinstance(a, (tuple, list)) else a)
            p = ctx.run(tpl.fn(ctx, t, L, row))
            ys.append(_bar_y(p))
            zs.append(_bar_y(p, 2))
            shin.append(p.verts[np.concatenate([ctx._leg_mask("L"), ctx._leg_mask("R")])])
            i = ctx.r.bi("head")
            hd = np.asarray(ctx.r.W[:, i].todense()).ravel() > 0.5 if hasattr(ctx.r.W, "todense") else np.asarray(ctx.r.W[:, i]).ravel() > 0.5
            face = max(face, float(p.verts[hd][:, 1].max()))
        ctx.r.sec_offsets = sec
        ctx.r.__dict__.update(keep)
        w = {**HANDS, **BODY}[key]
        y = None if None in ys else w * ys[0] + (1 - w) * ys[1]
        if y is not None and key == "smith-machine-shoulder-press":
            y = max(y, face + 0.022)                       # in front of the face all the way up
        if y is not None and key == "smith-machine-bent-over-row":
            q = np.concatenate(shin)
            q = q[(q[:, 2] > min(zs) - 0.02) & (q[:, 2] < max(zs) + 0.02)]
            y = max(y, float(q[:, 1].max()) + 0.022)       # just in front of the shins and knees all the way up
        memo[key] = None if y is None else y + AHEAD.get(key, 0.0) * ctx.S
    return memo[key]


def _held(ctx, spec):
    """Arms given by their angles become arms that hold the same place."""
    arms = spec.get("arm", {})
    free = [sd for sd, A in arms.items() if "ua" in A]
    if not free:
        return
    D, Hp, _ = ctx.r.solve(dict(spec))
    bi = ctx.r.bi
    for sd in free:
        g, F = ctx.grip_frame(D, Hp, sd)
        S, E, W = (Hp[bi(f"{n}.{sd}")] for n in ("upperarm01", "lowerarm01", "wrist"))
        out = E - 0.5 * (S + W)
        n = float(np.linalg.norm(out))
        arms[sd] = dict(grip=np.asarray(g, float), thumb=F[:, 1], fing=F[:, 0], pole=out / n if n > 0.004 else np.array([0.0, -1.0, 0.0]), curl=arms[sd].get("curl", 0.88))


def on_rails(ctx, tpl, fr, row, t=0.0):
    key = row.get("key")
    if key not in HANDS and key not in BODY:
        return fr
    y = rail(ctx, tpl, row)
    if y is None:
        return fr
    b = fr.build

    def build():
        spec, eq, ex = b()
        eq = [dict(e, M=_moved(e, y)) if e["kind"] == "smith" and e.get("M") is not None else e for e in eq]
        if key == "smith-machine-hang-power-clean":           # the hips stay behind the rails until the bar has passed them
            w = min(1.0, max(0.0, (t - 0.36) / 0.24))
            spec["pelvis"] = np.asarray(spec["pelvis"], float) - np.array([0.0, 0.062 * ctx.S * (1.0 - w * w * (3 - 2 * w)), 0.0])
        if key in HANDS:
            _held(ctx, spec)
            D, Hp = ctx.torso(spec)
            move = []
            for sd, A in list(spec.get("arm", {}).items()):
                if "grip" not in A:
                    continue
                g = np.asarray(A["grip"], float).copy()
                sh = Hp[ctx.r.bi(f"upperarm01.{sd}")]
                up = 1.0 if g[2] >= sh[2] else -1.0
                if key == "smith-machine-bent-over-row":      # pulled straight up it meets the trunk higher, at the lower ribs
                    a = D[ctx.r.bi("spine01")] @ np.array([0.0, 0.0, 1.0])
                    g[2] += t * (y - g[1]) / max(a[1], 0.3) * a[2]
                g[1] = y
                full = ctx.Lh * 0.991
                if up < 0:                                   # (a hanging weight takes the shoulders along)
                    v = np.array([0.0, y - sh[1], -math.sqrt(max(full ** 2 - (y - sh[1]) ** 2, 0.01))])
                    full = ctx.Lh * 0.985 + ctx.girdle(D[ctx.r.bi("spine01")].T @ v)
                R2 = full ** 2 - (g[0] - sh[0]) ** 2 - (y - sh[1]) ** 2
                far = math.sqrt(max(R2, 0.0004))
                if key == "smith-machine-stiff-leg-deadlift":      # straight arms all the way down
                    g[2] = sh[2] - far
                if key == "smith-machine-bent-over-row":      # and it hangs on straight arms at the bottom
                    q = 1.0 - min(1.0, max(0.0, t))
                    g[2] += (sh[2] - far - g[2]) * q * q
                if (g[2] - sh[2]) * up > far:                # no further than the arm reaches along the rail
                    g[2] = sh[2] + up * far
                spec["arm"][sd] = dict(A, grip=g)
                move.append(g - np.asarray(A["grip"], float))
            if move:                                          # a bar that is not hung on the hands goes with them (the balance stays that of the free bar)
                d = np.mean(move, axis=0)
                eq = [dict(e, M=_shift(e, d)) if e["kind"] in ("barbell", "smith_bar") and not e.get("hand") and e.get("M") is not None else e for e in eq]
        return spec, eq, ex
    fr.build = build
    if key in BODY:
        fr.cons = [k for k in fr.cons if k[0] != "com"] + [("joint", "bar", 1, y)]
    return fr


def _moved(e, y):
    M = np.asarray(e["M"], float).copy()
    M[1, 3] = y
    return M


def _shift(e, d):
    M = np.asarray(e["M"], float).copy()
    M[:3, 3] += d
    return M
