"""A bar that travels up or down in front of the head goes round the face, never through it."""
import math

import numpy as np

from .rig import unit

BARS = ("barbell", "ezbar", "pvc", "cable_bar", "smith_bar")
CLEAR = 0.027            # half the bar and a finger's breadth


def _profile(ctx):
    """How far the face stands out at each height above the head joint (rest pose), from the neck to the crown."""
    if "_face" not in ctx.__dict__:
        r = ctx.r
        i = r.bi("head")
        own = {i}                                       # the head with the jaw, the lips and all the small bones of the face
        for _ in range(12):
            own |= {j for j, q in enumerate(r.P) if int(q) in own}
        w = np.asarray(r.W[:, sorted(own)].sum(1)).ravel()
        v = np.asarray(r.verts)[:len(w)][w > 0.3] - r.H[i]
        z = np.linspace(-0.075, 0.105, 19)
        got = [(q, float(v[k][:, 1].max())) for q in z for k in [(np.abs(v[:, 2] - q) < 0.012) & (np.abs(v[:, 0]) < 0.085)] if k.any()]
        y = np.interp(z, [a for a, _ in got], [b for _, b in got])
        y = np.maximum(y, 0.5 * (np.roll(y, 1) + np.roll(y, -1)))
        ctx.__dict__["_face"] = (z, np.convolve(np.pad(y, 2, mode="edge"), [0.1, 0.2, 0.4, 0.2, 0.1], "valid"))
    return ctx.__dict__["_face"]


def _least(ctx, z):
    zs, ys = _profile(ctx)
    if z > zs[-1]:                                     # once past the forehead it may come back over the head
        return ys[-1] - 0.7 * (z - zs[-1])
    if z < zs[0]:                                      # under the chin it rests on the collar bones
        return ys[0] - 1.6 * (zs[0] - z)
    return float(np.interp(z, zs, ys))


def round_the_face(ctx, fr, row):
    if (row.get("key") or "").startswith("smith-machine"):
        return fr
    b = fr.build

    def build():
        ctx.__dict__["_clear"] = ctx.__dict__["_front"] = False
        spec, eq, ex = b()
        if ctx.__dict__.get("_clear"):
            return spec, eq, ex
        A = spec.get("arm", {})
        if not all("grip" in A.get(sd, {}) for sd in "LR"):
            return spec, eq, ex
        bars = [e for e in eq if e.get("kind") in BARS and "pivot" not in e and (e.get("hand") == "C" or (not e.get("hand") and e.get("M") is not None and e.get("dyn")))]
        if not bars:
            return spec, eq, ex
        gl, gr = np.asarray(A["L"]["grip"], float), np.asarray(A["R"]["grip"], float)
        m = 0.5 * (gl + gr)
        if not bars[0].get("hand") and np.linalg.norm(np.asarray(bars[0]["M"], float)[:3, 3] - m) > 0.12:
            return spec, eq, ex                        # (a bar on the back)
        D, Hp = ctx.torso(spec)
        i = ctx.r.bi("head")
        q = D[i].T @ (m - Hp[i])
        front = bool(ctx.__dict__.get("_front"))
        if abs(q[0]) > 0.12 or q[2] < -0.17 or q[2] > 0.62 or q[1] < (-0.30 if front else -0.10):
            return spec, eq, ex
        lo = _least(ctx, float(q[2])) + CLEAR
        new = 0.5 * (q[1] + lo + math.sqrt((q[1] - lo) ** 2 + 0.02 ** 2))
        d = new - q[1]
        if d < 0.0015:
            return spec, eq, ex
        f = 1.0 if front else min(1.0, (q[1] + 0.10) / 0.04)      # (nothing for a bar that is behind the head already)
        d = D[i] @ np.array([0.0, d * f, 0.0])
        for sd in "LR":
            A[sd] = dict(A[sd], grip=np.asarray(A[sd]["grip"], float) + d)
        out = []
        for e in eq:
            if e.get("kind") in BARS and not e.get("hand") and e.get("dyn") and e.get("M") is not None:
                M = np.asarray(e["M"], float).copy()
                M[:3, 3] += d
                e = dict(e, M=M)
            out.append(e)
        return spec, out, ex
    fr.build = build
    return fr
