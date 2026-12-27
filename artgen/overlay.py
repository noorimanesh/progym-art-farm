"""Implements the spec names but an archetype does not draw itself: added to
a solved pose from the body's posed joints, so they touch the body exactly.

  mini band (knees / ankles / wrists / feet / thighs)  loop around both limbs
  suspension straps                                    anchor overhead, straps to the hands (or feet)
  band low / mid / high / under feet                   band from its anchor to the hands
  cable low / mid / high                               column + cable to the hands
  Smith machine                                        guided frame around a held barbell
  one dumbbell / kettlebell                            drop the left one when the spec holds a single bell
"""
import numpy as np

from .rig import unit
from .equipment import Mx, rz
from .poses import tie_rings


def _seg(eid, p0, p1, r, mat):
    return dict(kind="_seg", id=eid, p0=np.asarray(p0, float), p1=np.asarray(p1, float), r=r, mat=mat)


def _has(eq, pred):
    return any(pred(e) for e in eq)


def _grip(ctx, p, sd):
    return ctx.grip_frame(p.D, p.Hp, sd)[0]


def _J(ctx, p, name):
    return p.Hp[ctx.r.bi(name)]


def _orth(v, n):
    v = np.asarray(v, float)
    return v - n * float(v @ n)


# part: (from, to, how far from "from" towards "to", widest radius of the part, thickness of the cloth or shoe over the skin)
BAND_AT = {"knees": ("lowerleg01", "upperleg01", 0.165, 0.125, 0.007), "thighs": ("lowerleg01", "upperleg01", 0.45, 0.165, 0.020),
           "ankles": ("foot", "lowerleg01", 0.165, 0.085, 0.006), "feet": ("foot", "toe3-1", 0.55, 0.090, 0.016), "wrists": ("wrist", "lowerarm01", 0.10, 0.060, 0.005)}


def _limb(ctx, sd, arm):
    """The skin points of one arm or one leg (the same ones every time)."""
    ch = ctx.__dict__.setdefault("_cache", {})
    if ("limb", sd, arm) not in ch:
        v = np.asarray(ctx.r.verts)
        x = v[:, 0] * (1 if sd == "R" else -1)
        hip = float(ctx.r.joint("upperleg01.R")[2])
        ch[("limb", sd, arm)] = np.where(x > 0.30 if arm else (x > 0.0) & (x < 0.40) & (v[:, 2] < hip - 0.02))[0]
    return ch[("limb", sd, arm)]


def _round(ctx, p, sd, where, other):
    """Half of a loop round the outside of a limb: the outline of the limb in the plane across it, seen away from the other limb."""
    a_, b_, k, rmax, off = BAND_AT[where]
    A, B = _J(ctx, p, f"{a_}.{sd}"), _J(ctx, p, f"{b_}.{sd}")
    c, ax = A + (B - A) * k, unit(B - A)
    V = np.asarray(p.verts)[_limb(ctx, sd, where == "wrists")] - c
    h = V @ ax
    for w in (0.012, 0.025, 0.05):
        P = V[(np.abs(h) < w) & (np.linalg.norm(V, axis=1) < rmax)]
        if len(P) >= 8:
            break
    P = P - np.outer(P @ ax, ax)
    o = _orth(c - other, ax)
    if np.linalg.norm(o) < 0.02:
        o = _orth(np.array([1.0 if sd == "R" else -1.0, 0, 0]), ax)
    o = unit(o)
    f = np.cross(ax, o)
    pts = []
    for th in np.radians(np.arange(-90, 91, 15)):
        d = o * np.cos(th) + f * np.sin(th)
        pts.append(c + (P[np.argmax(P @ d)] if len(P) else d * 0.05) + d * off)
    q = np.array(pts)
    q[1:-1] = 0.25 * q[:-2] + 0.5 * q[1:-1] + 0.25 * q[2:] + 0.004 * np.array([unit(x - c) for x in q[1:-1]])
    return c, ax, f, q


def mini_band(ctx, p, where):
    """A real loop: it lies on the outside of both limbs and runs straight between them, in front and behind."""
    ca, cb = [(_J(ctx, p, f"{BAND_AT[where][0]}.{sd}") + (_J(ctx, p, f"{BAND_AT[where][1]}.{sd}") - _J(ctx, p, f"{BAND_AT[where][0]}.{sd}")) * BAND_AT[where][2]) for sd in "LR"]
    _, xa, fa, A = _round(ctx, p, "L", where, cb)
    _, xb, fb, B = _round(ctx, p, "R", where, ca)
    if float(fa @ fb) < 0:              # both halves counted from the same strand
        B = B[::-1]
    out = []
    for m, w in enumerate((-0.0065, 0.0065)):       # two cords side by side: a flat band
        loop = [q + xa * w for q in A] + [q + xb * w * (1 if float(xa @ xb) > 0 else -1) for q in B[::-1]]
        loop = [np.array([q[0], q[1], max(q[2], 0.007)]) for q in loop]
        loop.append(loop[0])
        out += [_seg(f"mb{m}_{i}", loop[i], loop[i + 1], 0.0068, "band") for i in range(len(loop) - 1)]
    return out


def _cradle(ctx, p, sd, anchor, q, k):
    """A foot in a suspension strap: the strap ends in a grip, and the webbing below the grip goes round the foot.  Gives the end
    of the strap and the parts of the cradle."""
    u = unit(np.asarray(anchor, float) - q)
    A, T, K = (_J(ctx, p, f"{b}.{sd}") for b in ("foot", "toe3-1", "lowerleg01"))
    f, s = unit(T - A), unit(A - K)
    n = _orth(s, u)
    if np.linalg.norm(n) < 0.35:
        n = _orth(f, u)
    n = unit(n)
    m = np.cross(u, n)
    up = float(f @ u)
    c = A if up > 0.5 else (0.45 * A + 0.55 * T if up < -0.5 else A + s * 0.012)       # under the heel, under the instep, or round the ankle
    V = np.asarray(p.verts)[_limb(ctx, sd, False)] - c
    h = V @ n
    P = V[(np.abs(h) < 0.022) & (np.linalg.norm(V, axis=1) < 0.20)]
    if len(P) < 8:
        return None, []
    P = P - np.outer(P @ n, n)
    line = []
    for th in np.radians(np.arange(-90, 91, 15)):
        d = -u * np.cos(th) + m * np.sin(th)
        line.append(P[np.argmax(P @ d)] + d * 0.015)
    line = np.array(line)
    line[1:-1] = 0.25 * line[:-2] + 0.5 * line[1:-1] + 0.25 * line[2:]
    mid = 0.5 * float(line[0] @ m + line[-1] @ m)
    half = max(0.058, 0.5 * abs(float((line[-1] - line[0]) @ m)) - 0.004)
    G = m * mid + u * max(float((P @ u).max()) + 0.045, 0.10)
    ends = [G - m * half, G + m * half]
    out = []
    for j, w in enumerate((-0.0085, 0.0085)):                                     # two cords side by side: a flat web
        loop = [ends[0]] + list(line) + [ends[1]]
        loop = [c + x + n * w for x in loop]
        out += [_seg(f"cr{k}{j}_{i}", loop[i], loop[i + 1], 0.0085, "strap") for i in range(len(loop) - 1)]
    top = c + G + u * 0.085
    out += [_seg(f"crg{k}", c + G - m * (half + 0.012), c + G + m * (half + 0.012), 0.0165, "rubber")]
    out += [_seg(f"crw{k}{j}", c + e, top, 0.0085, "strap") for j, e in enumerate(ends)]
    return top, out


def cradles(ctx, pose):
    """Every suspension strap that ends at a foot gets a real cradle."""
    eq = list(pose.equip)
    hung = []
    for i, e in enumerate(eq):
        if e["kind"] != "_seg" or e.get("mat") != "strap":
            continue
        a, b = np.asarray(e["p0"], float), np.asarray(e["p1"], float)
        lo, hi, key = (b, a, "p1") if b[2] < a[2] else (a, b, "p0")
        if hi[2] < 1.7 or np.linalg.norm(a - b) < 0.8:
            continue
        best = None
        for sd in "LR":
            A, T = _J(ctx, pose, f"foot.{sd}"), _J(ctx, pose, f"toe3-1.{sd}")
            t = float(np.clip((lo - A) @ (T - A) / max(float((T - A) @ (T - A)), 1e-9), 0, 1))
            d = float(np.linalg.norm(lo - A - (T - A) * t))
            if d < 0.13 and (best is None or d < best[0]):
                best = (d, sd)
        if best:
            hung.append((i, key, best[1], hi, lo))
    if not hung:
        return pose
    drop, add = {i for i, e in enumerate(eq) if e["kind"] == "_seg" and e["id"].startswith("cradle")}, []
    for k, (i, key, sd, hi, lo) in enumerate(hung):
        top, parts = _cradle(ctx, pose, sd, hi, lo, k)
        if top is None:
            continue
        eq[i] = dict(eq[i], **{key: top})
        add += parts
    pose.equip = [e for i, e in enumerate(eq) if i not in drop] + add
    return pose


ROPE_SIDE = {"face-pull": -1.0, "cable-rope-hammer-curl": -1.0}      # the rope comes in at the little finger (else at the thumb)


def _closed(ctx, p, sd):
    """The hand is a fist (it holds something)."""
    R = p.D[ctx.r.bi(f"wrist.{sd}")].T @ p.D[ctx.r.bi(f"finger3-2.{sd}")]
    return (np.trace(R) - 1) / 2 < 0.05


def in_fists(ctx, pose, row):
    """Nothing goes into a fist as a bare line: straps end in a handle, cables in a stirrup, bands in a loop round the hand, ropes run
    along the fist to their knob, and the lever of a machine carries a grip that lies in the hand."""
    eq = list(pose.equip)
    G, T, shut = {}, {}, {}
    for sd in "LR":
        g, F = ctx.grip_frame(pose.D, pose.Hp, sd)
        G[sd], T[sd], shut[sd] = g, F[:, 1], _closed(ctx, pose, sd)
    if not any(shut.values()):
        return pose
    add, drop = [], set()
    has = {sd for e in eq if e.get("kind") in ("d_handle", "v_handle") for sd in ("LR" if e.get("hand") == "C" else e.get("hand") or "")}
    tube = lambda e, sd: e["kind"] == "_seg" and e.get("mat") in ("rubber", "pad") and 0.008 < e["r"] < 0.03 and \
        np.linalg.norm(0.5 * (np.asarray(e["p0"]) + np.asarray(e["p1"])) - G[sd]) < 0.12      # noqa: E731
    held = {sd for sd in "LR" if any(tube(e, sd) for e in eq)}
    hung = "suspension" in (row.get("equipment") or "").lower() or "trx" in (row.get("equipment") or "").lower()
    for i, e in enumerate(eq):
        if e["kind"] != "_seg" or e["id"].startswith(("mb", "jr", "nh", "ph", "cr")):
            continue
        ends = {k: np.asarray(e[k], float) for k in ("p0", "p1")}
        at = [(k, sd) for k in ends for sd in "LR" if shut[sd] and np.linalg.norm(ends[k] - G[sd]) < 0.022]
        if len(at) != 1:                                                  # not in a hand, or from one hand to the other
            continue
        (k, sd), o = at[0], None
        o = ends["p1" if k == "p0" else "p0"]
        g, t, mat = G[sd], T[sd], e.get("mat")
        u = unit(o - g)
        out = unit(u - 0.5 * t * float(u @ t))                            # where the triangle over the handle points: along the line, off the fist
        ln = float(np.linalg.norm(o - g))
        if mat == "strap" and not hung and ln > 0.12:                      # a strap or a towel round the foot: it runs through the fist and its end hangs down
            s = 1.0 if float(u @ t) >= 0 else -1.0
            eq[i] = dict(e, **{k: g + t * s * 0.048})
            add += [_seg(f"rg{sd}{i}", g + t * s * 0.048, g - t * s * 0.050, float(e["r"]), mat),
                    _seg(f"rt{sd}{i}", g - t * s * 0.050, g - t * s * 0.062 + np.array([0, 0, -0.11]), float(e["r"]), mat)]
        elif mat == "strap" and ln > 0.12:
            top = g + out * min(0.125, 0.6 * ln)
            add += [_seg(f"hg{sd}", g - t * 0.066, g + t * 0.066, 0.0165, "rubber")]
            add += [_seg(f"hw{sd}{j}", g + t * w, top, 0.0075, "strap") for j, w in enumerate((-0.060, 0.060))]
            eq[i] = dict(e, **{k: top})
        elif mat == "band" and ln > 0.08:
            top = g + out * min(0.115, 0.6 * ln)
            r = float(e["r"])
            add += [_seg(f"bg{sd}{i}", g - t * 0.047, g + t * 0.047, r, "band")]
            add += [_seg(f"bw{sd}{i}{j}", g + t * w, top, 0.8 * r, "band") for j, w in enumerate((-0.047, 0.047))]
            eq[i] = dict(e, **{k: top})
        elif mat == "darksteel" and e["r"] < 0.01 and sd not in has:
            y = _orth(u, t)
            y = unit(y) if np.linalg.norm(y) > 0.05 else unit(np.cross(t, np.array([1.0, 0, 0])))
            add += [dict(kind="d_handle", M=Mx(g, np.stack([t, y, np.cross(t, y)], axis=1)), id=f"gd{sd}", shape={}, hand=sd)]
            eq[i] = dict(e, **{k: g + y * 0.135})
        elif mat in ("rope", "ropew") and e["r"] < 0.02:
            s = ROPE_SIDE.get(row.get("key"), 1.0)
            eq[i] = dict(e, **{k: g + t * s * 0.05})
            add += [_seg(f"rg{sd}{i}", g + t * s * 0.05, g - t * s * 0.060, float(e["r"]), mat)]
            knob = [j for j, x in enumerate(eq) if x["kind"] == "rope_knob" and x.get("hand") == sd]
            for j in knob:
                eq[j] = dict(eq[j], M=Mx(g - t * s * 0.068))
        elif mat in ("frame", "darksteel", "steel") and 0.012 < e["r"] < 0.035 and sd not in held:
            add += [_seg(f"hg{sd}", g - t * 0.066, g + t * 0.066, 0.0175, "rubber")]
            held.add(sd)
    # both hands on one cable: a stirrup across both fists
    if shut["L"] and shut["R"] and not has and 0.03 < np.linalg.norm(G["R"] - G["L"]) < 0.17:
        c = 0.5 * (G["L"] + G["R"])
        for i, e in enumerate(eq):
            loop = e["kind"] == "_seg" and e.get("mat") == "band" and abs(float(unit(G["R"] - G["L"]) @ T["R"])) > 0.76      # a band round both fists, one above the other
            if not loop and (e["kind"] != "_seg" or e.get("mat") != "darksteel" or e["r"] >= 0.01 or any(x["kind"] in ("cable_bar", "lat_bar") for x in eq)):
                continue
            for k, q in (("p0", "p1"), ("p1", "p0")):
                if np.linalg.norm(np.asarray(e[k], float) - c) < 0.06:
                    x, u = unit(G["R"] - G["L"]), unit(np.asarray(e[q], float) - c)
                    if abs(float(u @ x)) > 0.72:              # the cable comes from the side: the grip stands across it, in the fists that lie over each other
                        x = unit(T["R"] + T["L"] * (1.0 if float(T["L"] @ T["R"]) >= 0 else -1.0))
                    y = _orth(u, x)
                    if loop:
                        h, r = 0.5 * float(np.linalg.norm(G["R"] - G["L"])) + 0.047, float(e["r"])
                        n = sum(a["id"].startswith("bC") for a in add)
                        if not n:
                            add += [_seg("bC", c - x * h, c + x * h, r, "band")]
                        if any(a["id"] == "bCw0" for a in add):                      # the second strand of a doubled band
                            eq[i] = dict(e, **{k: c - x * h})
                        else:
                            top = c + u * 0.17
                            add += [_seg(f"bCw{j}", c + x * w_, top, r, "band") for j, w_ in enumerate((-h, h))]
                            eq[i] = dict(e, **{k: top})
                        continue
                    if np.linalg.norm(y) > 0.05:
                        y = unit(y)
                        add += [dict(kind="d_handle", M=Mx(c, np.stack([x, y, np.cross(x, y)], axis=1)), id="gdC", shape=dict(w=round(0.5 * float(np.linalg.norm(G["R"] - G["L"])) + 0.049, 3)), hand="C")]
                        eq[i] = dict(e, **{k: c + y * 0.135})
    pose.equip = [e for i, e in enumerate(eq) if i not in drop] + add
    return pose


def apply(ctx, pose, row):
    w = (row.get("equipment") or "").lower()
    name = (row.get("name_en") or "").lower()
    eq = pose.equip
    add = []
    segs = [e for e in eq if e["kind"] == "_seg"]
    # ---- mini bands
    if "mini band" in w or "mini_band" in w or "mini band" in name:
        where = "knees"
        for k in ("ankles", "wrists", "feet", "thigh"):
            if k in w:
                where = "thighs" if k == "thigh" else k
                break
        # a mini band is a small loop: drop long bands / band posts an archetype drew for "band"
        eq = [e for e in eq if not (e["kind"] == "band_anchor" or
                                    (e["kind"] == "_seg" and e.get("mat") == "band" and not e["id"].startswith("mb")))]
        pose.equip = eq
        segs = [e for e in eq if e["kind"] == "_seg"]
        if not _has(eq, lambda e: e["id"].startswith("mb")):
            add += mini_band(ctx, pose, where)
    # ---- suspension straps
    if ("suspension" in w or "trx" in w) and not _has(eq, lambda e: e.get("mat") == "strap" or e["kind"] == "trx_anchor"):
        feet = any(k in w for k in ("straps (feet", "straps (toes", "(toes)", "straps (shins", "strap (rear foot",
                                    "+ straps (feet", "feet in straps", "cradle"))
        if row.get("template") in ("pike", "push_up", "mountain_climber", "plank", "side_plank") and \
                not any(k in w for k in ("floor (feet)", "straps (hands)", "standing", "on handles")):
            feet = True        # prone / side planks on straps: the feet are in the cradles
        pts = []
        if feet:
            for sd in "LR":
                pts.append(_J(ctx, pose, f"foot.{sd}") + np.array([0, 0, 0.02]))
        else:
            for sd in "LR":
                pts.append(_grip(ctx, pose, sd))
        c = np.mean(pts, axis=0)
        anchor = np.array([c[0], c[1] + (0.0 if feet else 0.0), 2.45])
        if feet and row.get("template") in ("pike", "mountain_climber"):      # the anchor stays where it is, the straps swing with the feet
            anchor = np.array([0.0, (-1.19 if row["template"] == "pike" else -1.26) * ctx.S, 2.45])
        if not feet and c[2] < 1.6:
            # straps lean toward the anchor in front / behind of the body's line
            anchor = np.array([c[0], c[1], 2.45])
        add.append(dict(kind="trx_anchor", M=Mx(anchor * np.array([1, 1, 0])), id="ov_trx", shape=dict(h=2.45)))
        for i, q in enumerate(pts):
            add.append(_seg(f"ov_strap{i}", anchor, q, 0.012, "strap"))
    # ---- assistance band looped on a pull-up bar under the knees
    has_band = _has(segs, lambda e: e.get("mat") == "band")
    if row.get("template") == "pull_up" and "band" in w and not has_band:
        bar = np.mean([_grip(ctx, pose, sd) for sd in "LR"], axis=0)
        kn = np.mean([_J(ctx, pose, f"lowerleg01.{sd}") for sd in "LR"], axis=0) + np.array([0, -0.06, -0.03])
        add.append(_seg("ov_bandA", bar + np.array([-0.04, 0, 0]), kn + np.array([-0.06, 0, 0]), 0.008, "band"))
        add.append(_seg("ov_bandB", bar + np.array([0.04, 0, 0]), kn + np.array([0.06, 0, 0]), 0.008, "band"))
        add.append(_seg("ov_bandC", kn + np.array([-0.07, 0, 0]), kn + np.array([0.07, 0, 0]), 0.008, "band"))
        has_band = True
    # ---- band looped around the ankles and the seat's rear leg (seated leg extension)
    if row.get("template") == "leg_extension" and "band" in w and not has_band:
        for sd in "LR":
            a = _J(ctx, pose, f"foot.{sd}") + np.array([0, 0.02, 0.03])
            add.append(_seg(f"ov_lext{sd}", np.array([a[0] * 0.6, -0.5, 0.06]), a, 0.007, "band"))
        has_band = True
    # ---- long bands with an anchor or under the feet
    has_strap = _has(segs, lambda e: e.get("mat") == "strap")
    if not has_band and not has_strap and ("band" in w and "mini band" not in w) and not name.startswith("partner"):      # (the partner holds it)
        grips = [_grip(ctx, pose, sd) for sd in "LR"]
        if "under feet" in w or "band_feet" in w or "band under" in w:
            for i, sd in enumerate("LR"):
                foot = 0.5 * (_J(ctx, pose, f"foot.{sd}") + _J(ctx, pose, f"toe3-1.{sd}"))
                foot[2] = 0.012
                add.append(_seg(f"ov_band{sd}", foot, grips[i], 0.007, "band"))
        else:
            z = 0.25 if "band_low" in w or "band low" in w else (2.0 if "band_high" in w or "band high" in w else 1.15)
            behind = "behind" in w
            c = np.mean(grips, axis=0)
            anchor = np.array([0.0, c[1] + (-0.9 if behind else 0.9), z])
            if row.get("template") == "plank":                            # (the post does not follow the hand that rows)
                anchor[1] = 0.94 * ctx.S
            add.append(dict(kind="band_anchor", M=Mx(anchor * np.array([1, 1, 0]) + np.array([0, 0.04 if not behind else -0.04, 0])),
                            id="ov_post", shape=dict(h=z)))
            one_arm = any(k in name for k in ("single-arm", "one-arm", "single arm", "one arm"))
            for i, sd in enumerate("LR"):
                if one_arm and sd == "L":
                    continue
                add.append(_seg(f"ov_band{sd}", anchor, grips[i], 0.007, "band"))
    # ---- cable to an ankle cuff (kickbacks, abductions, knee drives)
    if ("ankle strap" in w or "ankle_strap" in w) and not _has(eq, lambda e: e["kind"] == "ankle_cuff"):
        r = ctx.r
        sd = "R"
        i = r.bi(f"lowerleg02.{sd}")
        bp = r.joint(f"foot.{sd}") + np.array([0, 0, 0.07])
        ring = pose.Hp[i] + pose.D[i] @ (bp - r.H[i])
        M = np.eye(4)
        M[:3, :3] = pose.D[i]
        M[:3, 3] = ring
        add.append(dict(kind="ankle_cuff", M=M, id="ov_cuff", shape={}))
        name_l = name
        if "kickback" in name_l or "extension" in name_l:
            pul = np.array([ring[0], ring[1] + 0.9, 0.15])            # pulley in front, leg pulls back
        elif "abduction" in name_l:
            pul = np.array([ring[0] - 1.0, ring[1], 0.15])           # pulley on the other side
        elif "adduction" in name_l:
            pul = np.array([ring[0] + 1.0, ring[1], 0.15])
        else:
            pul = np.array([ring[0], ring[1] - 0.9, 0.15])           # knee drive: pulley behind
        f = unit(np.array([ring[0] - pul[0], ring[1] - pul[1], 0]))
        ang = np.degrees(np.arctan2(-f[0], f[1]))
        add.append(dict(kind="cable_tower", M=Mx(pul * np.array([1, 1, 0]) - f * 0.12, rz(ang)), id="ov_ctower",
                        shape=dict(pulley_h=0.15)))
        add.append(_seg("ov_acable", pul, ring + np.array([0, 0, -0.0]), 0.0045, "darksteel"))
        w = w.replace("cable", "")      # handled
    # ---- cables
    if "cable" in w and not _has(segs, lambda e: e.get("mat") == "darksteel") and \
            not _has(eq, lambda e: e["kind"] in ("cable_tower", "lat_station", "row_station")):
        z = 0.15 if "low" in w else (2.1 if "high" in w else 1.2)
        grips = [_grip(ctx, pose, sd) for sd in "LR"]
        c = np.mean(grips, axis=0)
        one = "one_side" in w or "single" in w or "one-arm" in name or "single-arm" in name
        # a kickback pulls in line with the working arm, past the outside of the leg
        px = 0.30 * ctx.S if "triceps kickback" in name.replace("-", " ") else 0.0
        pul = np.array([px, (c[1] + 0.95) if not px else 0.86 * ctx.S, z])
        add.append(dict(kind="cable_tower", M=Mx(np.array([px, pul[1] + 0.12, 0]), rz(180)), id="ov_tower",
                        shape=dict(pulley_h=z)))
        add.append(_seg("ov_cable", pul, grips[1] if one or px else c, 0.0045, "darksteel"))
    # ---- Smith machine
    if ("smith" in w or "smith" in name) and not _has(eq, lambda e: e["kind"] == "smith"):
        bar = [e for e in eq if e["kind"] in ("barbell", "smith_bar")]
        if bar:
            b = bar[0]["M"][:3, 3]
            bar[0]["kind"] = "smith_bar"
            add.append(dict(kind="smith", M=Mx(np.array([0, b[1], 0])), id="ov_smith", shape={}))
    # ---- one bell instead of two
    single = ("dumbbell single" in w or "kettlebell single" in w) and "both hands" not in w
    if single:
        held = [e for e in eq if e.get("hand") in ("L", "R") and e["kind"] in ("dumbbell", "kettlebell")]
        if len(held) == 2:
            pose.equip = [e for e in eq if not (e.get("hand") == "L" and e["kind"] in ("dumbbell", "kettlebell"))]
    pose.equip = tie_rings(pose.equip + add) if add else pose.equip
    if "suspension" in w or "trx" in w:
        pose = cradles(ctx, pose)
    return in_fists(ctx, pose, row)
