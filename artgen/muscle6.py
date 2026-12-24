"""Anatomical muscle areas for the 6.0 look: the 22 regions drawn as the muscles really lie (fans, wings, spindles and
heads with the thin gaps between them), on any set of rest-pose points.

Torso muscles are outlines in front / back view, in units of the body itself: x = distance from the spine over the
shoulder joint's distance, z = 0 at the hip joints and 1 at the shoulder joints.  Limb muscles are drawn along the
bone (0..1) and around it (angle: 0 front, +90 outside, 180 back, -90 inside)."""
import math

import numpy as np

from .paint import ss


def smooth_poly(P, n=12):
    """Closed Catmull-Rom curve through the corner points: muscle outlines have no corners."""
    P = np.asarray(P, float)
    out = []
    m = len(P)
    for i in range(m):
        p0, p1, p2, p3 = P[i - 1], P[i], P[(i + 1) % m], P[(i + 2) % m]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    return np.array(out)


def sdf(q, P):
    """Signed distance (inside > 0) of points q (n, 2) to a polygon."""
    a = P
    b = np.roll(P, -1, axis=0)
    d = np.full(len(q), 1e9)
    ins = np.zeros(len(q), bool)
    for (ax, ay), (bx, by) in zip(a, b):
        ex, ey = bx - ax, by - ay
        px, py = q[:, 0] - ax, q[:, 1] - ay
        t = np.clip((px * ex + py * ey) / max(ex * ex + ey * ey, 1e-12), 0, 1)
        d = np.minimum(d, (px - t * ex) ** 2 + (py - t * ey) ** 2)
        c = (ay > q[:, 1]) != (by > q[:, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            ins ^= c & (q[:, 0] < (bx - ax) * (q[:, 1] - ay) / (by - ay if abs(by - ay) > 1e-12 else 1e-12) + ax)
    return np.where(ins, 1, -1) * np.sqrt(d)


def fields(p, n, w, names, J, S):
    """p, n: rest points and normals; w: bone weights (points x bones); J(name): rest joint.  -> {key: 0..1}"""
    wn = lambda *pre: w[:, [j for j, nm in enumerate(names) if nm.startswith(pre)]].sum(1)
    arm = wn("upperarm", "lowerarm", "wrist", "finger", "metacarpal")
    leg = wn("upperleg", "lowerleg", "foot", "toe")
    x_sh = abs(J("upperarm01.R")[0])
    z0, z1 = J("upperleg01.R")[2], J("upperarm01.R")[2]
    X, Z = np.abs(p[:, 0]) / x_sh, (p[:, 2] - z0) / (z1 - z0)
    q = np.stack([X, Z * (z1 - z0) / x_sh], 1)                      # equal units both ways (shoulder widths)
    zk = (z1 - z0) / x_sh
    front = ss(n[:, 1], -0.15, 0.15)
    back = ss(-n[:, 1], -0.15, 0.15)
    soft = 0.030 * S / x_sh * 0.55                                   # half width of the edge

    def area(pts, side, s=soft, zmul=True):
        P = np.array(pts, float)
        P[:, 1] *= zk
        return ss(sdf(q, smooth_poly(P)), -s, s) * side

    def gap(v, at, width):
        """A thin line left between two bellies."""
        return 1 - 0.75 * np.exp(-((v - at) / width) ** 2)
    out = {}
    not_arm = 1 - ss(arm, 0.45, 0.85)
    stern = gap(X, 0.0, 0.045)
    # ---- chest: one fan per side, in three parts that run into the arm
    pec = area([(-0.02, 0.985), (0.20, 1.015), (0.55, 1.02), (0.86, 0.985), (1.00, 0.90), (1.00, 0.80), (0.86, 0.715), (0.66, 0.655), (0.40, 0.632), (0.15, 0.645), (-0.02, 0.675)], front) * stern
    yy = Z + 0.05 * X                                                # the parts are fanned, not level
    out["upper_chest"] = pec * ss(yy, 0.845, 0.905)
    out["mid_chest"] = pec * ss(yy, 0.735, 0.775) * ss(yy, 0.925, 0.875)
    out["lower_chest"] = pec * ss(yy, 0.795, 0.745)
    # ---- abdomen
    rect = area([(-0.03, 0.62), (0.16, 0.635), (0.27, 0.60), (0.285, 0.42), (0.275, 0.25), (0.23, 0.13), (0.12, 0.075), (-0.03, 0.065)], front)
    rows = gap(X, 0.0, 0.030)
    for zz in (0.475, 0.345, 0.215):
        rows = rows * gap(Z + 0.02 * np.cos(X * 9), zz + 0.02, 0.0115)
    out["abs"] = rect * rows
    az = np.degrees(np.arctan2(np.abs(p[:, 0]), p[:, 1] - J("spine03")[1]))        # 0 front, 90 side, 180 back
    ob = ss(az, 24, 34) * ss(az, 128, 112) * ss(Z, 0.03, 0.09) * ss(Z - 0.0016 * (az - 30), 0.585, 0.535) * not_arm * (1 - ss(leg, 0.5, 0.9))
    out["obliques"] = ob * (1 - rect) * (1 - 0.35 * (0.5 + 0.5 * np.sin((Z * 60 + az * 0.11))) * ss(az, 45, 70))
    # ---- back
    out["traps"] = area([(-0.03, 1.42), (0.20, 1.40), (0.30, 1.22), (0.52, 1.125), (0.86, 1.10), (0.94, 1.045), (0.78, 0.995), (0.42, 0.955), (0.16, 0.86), (-0.03, 0.72)],
                        np.maximum(back, ss(n[:, 2], 0.45, 0.75))) * not_arm * ss(-(p[:, 1] - J("neck01")[1]), -0.045, -0.015) * gap(X, 0.0, 0.03)
    out["upper_back"] = area([(0.0, 0.985), (0.30, 0.985), (0.62, 0.965), (0.86, 0.90), (0.88, 0.80), (0.62, 0.745), (0.34, 0.66), (0.10, 0.54), (0.0, 0.53)], back) * not_arm * gap(X, 0.0, 0.035)
    lat = area([(0.09, 0.50), (0.30, 0.60), (0.56, 0.715), (0.84, 0.80), (1.00, 0.84), (1.04, 0.74), (0.95, 0.60), (0.80, 0.45), (0.60, 0.30), (0.36, 0.17), (0.14, 0.10), (0.09, 0.28)],
               np.maximum(back, ss(np.abs(n[:, 0]), 0.6, 0.85) * ss(-n[:, 1], -0.75, -0.35)))
    out["lats"] = lat * not_arm
    out["lower_back"] = area([(0.02, 0.56), (0.14, 0.56), (0.25, 0.40), (0.29, 0.20), (0.24, 0.05), (0.10, 0.0), (0.02, 0.02)], back) * gap(X, 0.0, 0.04)

    # ---- limbs: along the bone and around it
    def limb(a, b, lat_dir):
        t = np.zeros(len(p))
        phi = np.zeros(len(p))
        for sd, s in (("R", 1), ("L", -1)):
            m = p[:, 0] * s >= 0
            A, B = J(f"{a}.{sd}"), J(f"{b}.{sd}")
            L = np.linalg.norm(B - A)
            u = (B - A) / L
            f = np.array([0, 1.0, 0]) - u * u[1]
            f /= np.linalg.norm(f)
            o = np.array(lat_dir, float) * [s, 1, 1]
            o = o - u * (o @ u) - f * (o @ f)
            o /= np.linalg.norm(o)
            d = p[m] - A
            t[m] = d @ u / L
            phi[m] = np.degrees(np.arctan2(d @ o, d @ f))
        return t, phi

    def wrap(a):
        return (a + 180) % 360 - 180

    def belly(t, phi, t0, t1, c, half, peak=0.45, k=0.55, soft_a=11):
        """A spindle: widest near `peak` of its length, thin at both tendons."""
        x = np.clip((t - t0) / (t1 - t0), 0, 1)
        prof = np.where(x < peak, np.sin(0.5 * math.pi * x / peak), np.cos(0.5 * math.pi * (x - peak) / (1 - peak))) ** k
        d = np.abs(wrap(phi - c))
        h = half * prof
        e = soft_a
        return ss(h - d, -e * 0.5, e * 0.8) * ss(t, t0 - 0.005, t0 + 0.05) * ss(t, t1 + 0.005, t1 - 0.05)
    ta, fa = limb("upperarm01", "lowerarm01", (1, 0, 1))              # outside of the arm = up and out in the rest pose
    A = ss(arm, 0.12, 0.42)
    near = ss(np.abs(p[:, 0]) / x_sh, 0.70, 0.86)
    cap = 0.52 - 0.30 * (np.abs(wrap(fa - 90)) / 105) ** 2            # the deltoid runs to a point on the outside of the arm
    delt = ss(cap - ta, -0.03, 0.05) * ss(ta, -0.42, -0.30) * near * ss(Z, 0.80, 0.86) * ss(np.abs(wrap(fa - 90)), 118, 100)
    delt = delt * ss(n[:, 2], -0.55, -0.2)
    out["front_delts"] = delt * ss(wrap(fa), 60, 44) * ss(wrap(fa), -30, -14)
    out["side_delts"] = delt * ss(wrap(fa), 40, 56) * ss(wrap(fa), 140, 124)
    out["rear_delts"] = delt * ss(np.abs(wrap(fa - 180)), 58, 42)
    out["biceps"] = belly(ta, fa, 0.24, 0.98, -8, 50, 0.55) * A
    out["triceps"] = np.maximum(belly(ta, fa, 0.16, 0.90, 158, 36, 0.50), belly(ta, fa, 0.10, 0.93, -142, 40, 0.50)) * A
    tf, ff = limb("lowerarm01", "wrist", (1, 0, 1))
    F = ss(wn("lowerarm", "wrist") + 0.4 * wn("upperarm02"), 0.25, 0.6)
    out["forearms"] = np.maximum(belly(tf, ff, -0.13, 0.86, 65, 74, 0.30, 0.7), belly(tf, ff, -0.04, 0.86, -105, 80, 0.32, 0.7)) * F
    tl, fl = limb("upperleg01", "lowerleg01", (1, 0, 0))
    G = ss(leg, 0.25, 0.6)
    out["quads"] = np.maximum.reduce([belly(tl, fl, 0.06, 0.84, 2, 27, 0.50, 0.55, 8), belly(tl, fl, 0.12, 0.90, 58, 30, 0.55, 0.55, 8),
                                      belly(tl, fl, 0.36, 0.99, -47, 27, 0.72, 0.6, 8)]) * G
    out["hamstrings"] = np.maximum(belly(tl, fl, 0.22, 1.02, 156, 27, 0.45, 0.45, 8), belly(tl, fl, 0.22, 1.04, -153, 30, 0.45, 0.45, 8)) * G
    out["adductors"] = belly(tl, fl, 0.10, 0.74, -88, 40, 0.32, 0.8) * G
    hip = np.array([0.0, 0.0, 0.0])
    # glutes: a round per side; glute medius and TFL: a fan on the side of the hip
    gx, gz = X / 0.50, Z
    out["glutes"] = area([(0.04, 0.06), (0.26, 0.13), (0.55, 0.115), (0.80, 0.03), (0.86, -0.10), (0.74, -0.225), (0.48, -0.275), (0.22, -0.265), (0.05, -0.20)],
                         np.maximum(back, ss(np.abs(n[:, 0]), 0.75, 0.95) * ss(-n[:, 1], -0.35, 0.0))) * gap(X, 0.0, 0.05) * (1 - ss(arm, 0.2, 0.5))
    az2 = np.degrees(np.arctan2(np.abs(p[:, 0]), p[:, 1] - J("upperleg01.R")[1]))
    fan = ss(az2, 50, 66) * ss(az2, 142, 124)
    out["abductors"] = fan * ss(Z, -0.13 - 0.0, -0.05) * ss(Z + 0.0009 * np.abs(az2 - 92), 0.205, 0.165) * (1 - ss(arm, 0.1, 0.4))
    tk, fk = limb("lowerleg01", "foot", (1, 0, 0))
    K = ss(wn("lowerleg", "foot"), 0.35, 0.7)
    out["calves"] = np.maximum.reduce([belly(tk, fk, 0.03, 0.56, 151, 34, 0.45, 0.5, 9), belly(tk, fk, 0.03, 0.61, -148, 36, 0.48, 0.5, 9),
                                       0.62 * belly(tk, fk, 0.30, 0.88, 180, 62, 0.30, 0.8)]) * K
    neck = wn("neck01", "neck02", "neck03") + 0.6 * wn("head")
    N = ss(neck, 0.35, 0.7) * ss(p[:, 2], J("neck01")[2] - 0.035 * S, J("neck01")[2] + 0.005 * S)
    top = J("head")[2] + 0.018 * S - 0.030 * S * ss(p[:, 1] - J("head")[1], 0.0, 0.05)                  # under the jaw, up to the skull behind
    N = N * ss(p[:, 2], top + 0.012 * S, top - 0.012 * S)
    an = np.degrees(np.arctan2(np.abs(p[:, 0]), p[:, 1] - J("neck02")[1]))
    out["neck"] = N * (1 - 0.8 * np.exp(-(an / 14) ** 2))
    return {k: np.clip(v, 0, 1) for k, v in out.items()}
