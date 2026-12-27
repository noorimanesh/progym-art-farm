"""6.0 look: the same solved poses, a new athlete and studio.

- body: the CC0 MakeHuman base mesh, real eyes, brows and lips, strand hair (men: a short crop, women: hair pulled
  back into a bun), skin with fine pores;
- clothes: real garments cut from the base mesh's smooth suit (helper-tights): an off-white t-shirt with a hem, navy
  shorts (men) or full-length navy leggings (women), socks and trainers with a sole;
- the working muscles glow through the clothes: red for the target, orange for the helpers;
- studio: a navy gym room (wall, rubber floor, a soft lime light strip) that turns with the camera, so every exercise
  has the same light.
Everything here is geometry and procedural shading; no picture or texture file is used.
"""
import json
import math
import os

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

from . import body_model as BM
from .paint import srgb, ss, vertex_normals

RED = srgb("#ff3a2f")
ORANGE = srgb("#ff9a2e")
C = {
    "tee": srgb("#dcd7cd"), "tee2": srgb("#4a5a6c"), "m_bottom": srgb("#1f3558"), "f_bottom": srgb("#1d3254"), "sock": srgb("#17191d"),
    "shoe": srgb("#1c1e23"), "sole": srgb("#4b525c"), "midsole": srgb("#2a2d33"), "lace": srgb("#3a3e46"),
    "skin_m": srgb("#bd8767"), "skin_f": srgb("#cb9676"), "hair_m": srgb("#16100d"), "hair_f": srgb("#1f1410"),
}
# the faces: the races' mix of the head alone (caucasian, african, asian) and the free MakeHuman face targets; the body
# and its poses stay exactly those of 5.x, only the head's surface changes
FACE = {
    "m": ((0.80, 0.10, 0.10), {
        "chin/chin-bones-incr": 0.30, "chin/chin-width-incr": 0.18, "chin/chin-prominent-incr": 0.22, "head/head-oval": 0.30,
        "eyebrows/eyebrows-trans-forward": 0.35, "nose/nose-hump-incr": 0.16, "nose/nose-width2-decr": 0.25,
        "nose/nose-point-width-decr": 0.25, "{s}-eye-height2-incr@eyes": 0.25, "{s}-eye-scale-incr@eyes": 0.22,
        "{s}-cheek-bones-incr@cheek": 0.30, "{s}-cheek-volume-decr@cheek": 0.25, "mouth/mouth-lowerlip-volume-incr": 0.25,
        "mouth/mouth-upperlip-volume-incr": 0.18, "mouth/mouth-angles-up": 0.18}),
    "f": ((0.82, 0.08, 0.10), {
        "head/head-oval": 0.45, "chin/chin-width-decr": 0.25, "chin/chin-triangle": 0.15, "nose/nose-width2-decr": 0.30,
        "nose/nose-point-width-decr": 0.35, "nose/nose-width3-decr": 0.2, "{s}-eye-height2-incr@eyes": 0.28,
        "{s}-eye-scale-incr@eyes": 0.26, "{s}-eye-corner2-up@eyes": 0.22, "{s}-cheek-bones-incr@cheek": 0.35,
        "mouth/mouth-lowerlip-volume-incr": 0.45, "mouth/mouth-upperlip-volume-incr": 0.45, "mouth/mouth-angles-up": 0.25,
        "mouth/mouth-cupidsbow-incr": 0.3}),
}
# equipment tones that read on the navy room (the v3 ones were made for a light background)
EQ_TONES = {
    "steel": ((0.66, 0.68, 0.71), 0.24, 1.0), "darksteel": ((0.20, 0.215, 0.235), 0.30, 0.85),
    "frame": ((0.042, 0.049, 0.060), 0.34, 0.30), "pad": ((0.030, 0.036, 0.046), 0.44, 0.0),
    "rubber": ((0.026, 0.029, 0.034), 0.46, 0.0), "wood": ((0.40, 0.25, 0.13), 0.5, 0.0),
    "ball": ((0.10, 0.19, 0.33), 0.38, 0.0), "medball": ((0.060, 0.072, 0.090), 0.5, 0.0),
    "band": ((0.52, 0.72, 0.07), 0.5, 0.0), "rope": ((0.27, 0.23, 0.17), 0.85, 0.0),
    "strap": ((0.48, 0.66, 0.08), 0.7, 0.0), "grey": ((0.15, 0.165, 0.185), 0.45, 0.0),
    "mat": ((0.019, 0.045, 0.090), 0.72, 0.0), "pvc": ((0.60, 0.43, 0.26), 0.5, 0.0),
    "wall": ((0.050, 0.075, 0.105), 0.9, 0.0), "screen": ((0.02, 0.035, 0.05), 0.2, 0.0),
}


# ------------------------------------------------------------------------------------------------ mesh tools
def catmull(faces, nv):
    """One Catmull-Clark step of a quad mesh: (sparse matrix new_verts = S @ verts, new faces)."""
    F = np.asarray(faces)
    nf = len(F)
    e = np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2)
    key = np.sort(e, axis=1)
    E, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    ne = len(E)
    fi = np.repeat(np.arange(nf), 4)
    Fp = sparse.csr_matrix((np.full(4 * nf, 0.25), (fi, F.reshape(-1))), shape=(nf, nv))
    mid = sparse.csr_matrix((np.full(2 * ne, 0.5), (np.repeat(np.arange(ne), 2), E.reshape(-1))), shape=(ne, nv))
    EF = sparse.csr_matrix((np.ones(4 * nf), (inv, fi)), shape=(ne, nf))
    inner = (cnt == 2).astype(float)
    Ep = sparse.diags(1 - 0.5 * inner) @ mid + sparse.diags(0.25 * inner) @ (EF @ Fp)
    bnd = np.zeros(nv, bool)
    bnd[E[cnt == 1].reshape(-1)] = True
    VF = sparse.csr_matrix((np.ones(4 * nf), (F.reshape(-1), fi)), shape=(nv, nf))
    n = np.maximum(np.asarray(VF.sum(1)).ravel(), 1)
    VE = sparse.csr_matrix((np.ones(2 * ne), (E.reshape(-1), np.repeat(np.arange(ne), 2))), shape=(nv, ne))
    ve = np.maximum(np.asarray(VE.sum(1)).ravel(), 1)
    Q = sparse.diags(1 / n) @ VF @ Fp
    R = sparse.diags(1 / ve) @ VE @ mid
    V_in = sparse.diags(1 / n) @ Q + sparse.diags(2 / n) @ R + sparse.diags((n - 3) / n) @ sparse.identity(nv)
    BE = sparse.csr_matrix((np.ones(2 * int((cnt == 1).sum())), (E[cnt == 1].reshape(-1), np.repeat(np.where(cnt == 1)[0], 2))), shape=(nv, ne))
    V_b = 0.5 * sparse.identity(nv) + 0.25 * (BE @ mid)
    Vp = sparse.diags((~bnd).astype(float)) @ V_in + sparse.diags(bnd.astype(float)) @ V_b
    S = sparse.vstack([Vp, Ep, Fp]).tocsr()
    ei = inv.reshape(nf, 4)
    a, b, c, d = F.T
    e0, e1, e2, e3 = ei.T
    fpt = nv + ne + np.arange(nf)
    E_ = nv
    N = np.concatenate([np.stack([a, E_ + e0, fpt, E_ + e3], 1), np.stack([b, E_ + e1, fpt, E_ + e0], 1),
                        np.stack([c, E_ + e2, fpt, E_ + e1], 1), np.stack([d, E_ + e3, fpt, E_ + e2], 1)])
    return S, N


def clip(quads, field, nv):
    """Cuts a quad mesh along field = 0 and keeps the positive side: (sparse C with new = C @ verts, triangles,
    ordered boundary edges made by the cut)."""
    q = np.asarray(quads)
    T = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    f = field
    pos = f > 0
    k = pos[T].sum(1)
    keep = T[k == 3]
    rows, cols, vals = [], [], []
    cuts = {}

    def cut(a, b):
        key = (min(a, b), max(a, b))
        if key not in cuts:
            t = f[key[0]] / (f[key[0]] - f[key[1]])
            cuts[key] = (nv + len(cuts), key[0], key[1], float(t))
        return cuts[key][0]
    new, edges = [], []
    for tri in T[(k == 1) | (k == 2)]:
        p = pos[tri]
        if p.sum() == 1:
            i = int(np.argmax(p))
            a, b, c = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]
            u, w = cut(a, b), cut(a, c)
            new.append((a, u, w))
            edges.append((u, w))
        else:
            i = int(np.argmin(p))
            a, b, c = tri[i], tri[(i + 1) % 3], tri[(i + 2) % 3]
            u, w = cut(a, b), cut(a, c)
            new.append((u, b, c))
            new.append((u, c, w))
            edges.append((w, u))
    tris = np.concatenate([keep, np.array(new, int).reshape(-1, 3)])
    n2 = nv + len(cuts)
    r = list(range(nv))
    cc = list(range(nv))
    vv = [1.0] * nv
    for idx, a, b, t in cuts.values():
        r += [idx, idx]
        cc += [a, b]
        vv += [1 - t, t]
    M = sparse.csr_matrix((vv, (r, cc)), shape=(n2, nv))
    used = np.unique(tris)
    remap = -np.ones(n2, int)
    remap[used] = np.arange(len(used))
    ed = np.array([(remap[a], remap[b]) for a, b in edges if remap[a] >= 0 and remap[b] >= 0], int).reshape(-1, 2)
    return M[used], remap[tris], ed


def tri_normals(v, tris):
    fn = np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]])
    n = np.empty_like(v)
    for k in range(3):
        n[:, k] = np.bincount(tris.reshape(-1), weights=np.repeat(fn[:, k], 3), minlength=len(v))
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def quad_normals(v, q):
    fn = np.cross(v[q[:, 2]] - v[q[:, 0]], v[q[:, 3]] - v[q[:, 1]])
    n = np.empty_like(v)
    for k in range(3):
        n[:, k] = np.bincount(q.reshape(-1), weights=np.repeat(fn[:, k], 4), minlength=len(v))
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def laplacian(faces, nv, k):
    e = np.concatenate([faces[:, [i, (i + 1) % faces.shape[1]]] for i in range(faces.shape[1])])
    A = sparse.csr_matrix((np.ones(2 * len(e)), (np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([e[:, 1], e[:, 0]]))), shape=(nv, nv))
    A.data[:] = 1
    d = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    return (1 - k) * sparse.identity(nv) + k * (sparse.diags(1 / d) @ A)


# ------------------------------------------------------------------------------------------------ rest data
_FULL = {}


def full(gender):
    """Every base mesh vertex (body, then helpers) in the rig's frame, its weights, and the helper faces."""
    if gender in _FULL:
        return _FULL[gender]
    prof = BM.PROFILES[gender]
    v, groups = BM.load_obj(os.path.join(BM.ASSETS, "3dobjs", "base.obj"))
    n = len(v)
    tg = os.path.join(BM.ASSETS, "targets")
    gname = "male" if gender == "m" else "female"
    mw, ww = BM._split(prof["muscle"]), BM._split(prof["weight"])
    for m in ("average", "max"):
        for w in ("min", "average"):
            k = mw[m] * ww[w]
            if k <= 0:
                continue
            v += k * BM.load_target(os.path.join(tg, "macrodetails", f"universal-{gname}-young-{m}muscle-{w}weight.target"), n)
            v += k * BM.load_target(os.path.join(tg, "macrodetails", "proportions",
                                                 f"{gname}-young-{m}muscle-{w}weight-idealproportions.target"), n)
    for r in ("african", "asian", "caucasian"):
        v += (1 / 3) * BM.load_target(os.path.join(tg, "macrodetails", f"{r}-{gname}-young.target"), n)
    for key, k in prof["local"].items():
        for s in (("l", "r") if "{s}" in key else (None,)):
            v += k * BM.load_target(os.path.join(tg, (key.format(s=s) if s else key) + ".target"), n)
    v = np.stack([-v[:, 0], v[:, 2], v[:, 1]], axis=1) * 0.1
    nb = int(np.max(np.array(groups["body"]))) + 1
    v[:, 2] -= v[:nb, 2].min()
    scale = prof["height_m"] / v[:nb, 2].max()
    v *= scale
    v[:, 0] -= 0.5 * (v[:nb, 0].min() + v[:nb, 0].max())
    low = v[:nb][v[:nb, 2] < 0.12]
    v[:, 1] -= 0.5 * (low[:, 1].min() + low[:, 1].max())
    names = [str(x) for x in BM.load(gender)["names"]]
    wj = json.load(open(os.path.join(BM.ASSETS, "rigs", "default_weights.mhw")))["weights"]
    W = np.zeros((n, len(names)), np.float32)
    for b, lst in wj.items():
        if b in names and lst:
            a = np.array(lst)
            np.add.at(W, (a[:, 0].astype(int), names.index(b)), a[:, 1])
    s = W.sum(1, keepdims=True)
    s[s == 0] = 1
    W /= s
    # the face: head vertices only, carried by the head bone (see Athlete.update)
    race, tset = FACE[gender]
    dv = np.zeros_like(v)
    for r, k in zip(("caucasian", "african", "asian"), race):
        dv += (k - 1 / 3) * BM.load_target(os.path.join(tg, "macrodetails", f"{r}-{gname}-young.target"), n)
    for key, k in tset.items():
        for s_ in (("l", "r") if "{s}" in key else (None,)):
            q = key
            if s_:
                f_, d_ = key.split("@")
                q = d_ + "/" + f_.format(s=s_)
            dv += k * BM.load_target(os.path.join(tg, q + ".target"), n)
    dv = np.stack([-dv[:, 0], dv[:, 2], dv[:, 1]], axis=1) * 0.1 * scale
    par = BM.load(gender)["parents"]
    hs = names.index("head")
    sub = np.zeros(len(names), bool)
    for i in range(len(names)):                       # the head bone and all its children (jaw, eyes, face)
        sub[i] = i == hs or (par[i] >= 0 and sub[par[i]])
    hw = W[:, sub].sum(1)
    dv *= ss(hw, 0.35, 0.95)[:, None]
    ears = np.zeros(n, bool)
    for s_ in "lr":
        d = np.abs(BM.load_target(os.path.join(tg, "ears", f"{s_}-ear-trans-up.target"), n)).max(1)
        ears |= d > 0.72 * d.max()
    _FULL[gender] = (v, W, {k: np.array(f) for k, f in groups.items() if not k.startswith("joint")}, nb, names, dv, hw, ears)
    return _FULL[gender]


class Garment:
    """A piece of clothing: posed suit vertices -> subdivided -> pushed out along the normals -> cut along its hems,
    with a turned-in edge so the cloth has a visible thickness."""

    def __init__(self, S, quads, nsub, field, offset, lip=0.0035, smooth=0, wattr=None):
        self.S, self.q, self.off = S, quads, offset.astype(np.float64)
        self.field = field
        self.lap = laplacian(quads, nsub, 0.5) if smooth else None
        self.smooth = smooth
        self.M, self.tris, self.ed = clip(quads, field, nsub)
        self.nv = self.M.shape[0]
        b = np.unique(self.ed)
        self.lipi = b
        re = -np.ones(self.nv, int)
        re[b] = self.nv + np.arange(len(b))
        self.lip = lip
        quad = np.stack([self.ed[:, 0], self.ed[:, 1], re[self.ed[:, 1]], re[self.ed[:, 0]]], 1)
        self.faces = np.concatenate([self.tris, quad[:, [0, 2, 1]], quad[:, [0, 3, 2]]])

    def attr(self, a):
        """A per-suit-vertex value carried to the finished garment."""
        x = self.M @ a
        return np.concatenate([x, x[self.lipi]])

    def pose(self, suit, settle=None):
        """settle(s, n, p): a last word on where the cloth lies (s, n: the body's surface and its normals, p: the cloth)."""
        s = self.S @ suit
        n = quad_normals(s, self.q)
        p = s + n * self.off[:, None]
        for _ in range(self.smooth):
            p = self.lap @ p
        if settle is not None:
            p = settle(s, n, p)
        v = self.M @ p
        nn = tri_normals(v, self.tris)
        # the inner lip: in and a little back from the hem
        return np.concatenate([v, v[self.lipi] - nn[self.lipi] * self.lip])


def _mid(b, a, t):
    return a + (b - a) * t


class Athlete:
    """All meshes of one athlete (rest data once, posed per frame)."""

    def __init__(self, rig, gender, muscles=None, partner=False):
        import bpy
        self.partner = partner            # the second person of a partner exercise wears a dark t-shirt
        self.bpy = bpy
        self.rig, self.g = rig, gender
        v, W, gr, nb, names, dv, hw, ears = full(gender)
        v = v + dv
        self.v, self.W, self.nb, self.names, self.dv, self.hw, self.ears = v, W, nb, names, dv[:nb], hw, ears[:nb]
        J = self.J = lambda b: rig.H[rig.bi(b)]
        self.S = rig.height / 1.79
        S = self.S
        tf = gr["helper-tights"]
        ti = np.unique(tf)
        re = -np.ones(len(v), int)
        re[ti] = np.arange(len(ti))
        self.ti = ti
        F0 = re[tf]
        S1, F1 = catmull(F0, len(ti))
        S2, F2 = catmull(F1, S1.shape[0])
        self.S2, self.F2 = (S2 @ S1).tocsr(), F2
        r = self.S2 @ v[ti]
        self.r2 = r
        w2 = self.S2 @ W[ti]
        n2 = quad_normals(r, F2)
        ns = len(r)
        # muscle areas, drawn on the suit and on the skin (muscle6.py)
        from . import muscle6
        self.mus = muscle6.fields(r, n2, w2, names, J, S)
        self.mus_body = muscle6.fields(v[:nb], vertex_normals(v[:nb], rig.faces), W[:nb], names, J, S)

        def lims(pts, w):
            """Coordinates along the limbs and simple region values of points (rest pose)."""
            o = {}
            wn = lambda *pre: w[:, [j for j, nm in enumerate(names) if nm.startswith(pre)]].sum(1)
            o["arm"] = wn("upperarm", "lowerarm", "wrist", "finger", "metacarpal")
            o["leg"] = wn("upperleg", "lowerleg", "foot", "toe")
            o["head"] = wn("head", "neck02", "neck03")
            sx = np.where(pts[:, 0] >= 0, 1, -1)
            ta = np.zeros(len(pts))
            tl = np.zeros(len(pts))
            for sd, s in (("R", 1), ("L", -1)):
                m = sx == s
                a, b = J(f"upperarm01.{sd}"), J(f"lowerarm01.{sd}")
                u = (b - a) / np.linalg.norm(b - a)
                ta[m] = ((pts[m] - a) @ u) / np.linalg.norm(b - a)
                a, b = J(f"upperleg01.{sd}"), J(f"lowerleg01.{sd}")
                tl[m] = (a[2] - pts[m, 2]) / (a[2] - b[2])
            o["ta"], o["tl"] = ta, tl
            return o
        z_hip, z_clav, z_neck = J("upperleg01.R")[2], J("clavicle.R")[2], J("neck01")[2]
        L1 = np.linalg.norm(J("lowerarm01.R") - J("upperarm01.R"))
        LT = J("upperleg01.R")[2] - J("lowerleg01.R")[2]
        z_ank = J("foot.R")[2]
        self.z_ank = z_ank
        m_ = gender == "m"
        front_y = float(r[(np.abs(r[:, 0]) < 0.02) & (np.abs(r[:, 2] - z_clav) < 0.02), 1].max())
        back_y = float(r[(np.abs(r[:, 0]) < 0.02) & (np.abs(r[:, 2] - z_neck) < 0.03), 1].min())
        pf = np.array([0, front_y, z_clav - (0.012 if m_ else 0.024) * S])      # collar: front point, back point
        pb = np.array([0, back_y, z_neck + (0.012 if m_ else 0.004) * S])
        cn = np.array([0, -(pb[2] - pf[2]), (pb[1] - pf[1])])
        cn = -cn if cn[2] < 0 else cn
        cn = cn / np.linalg.norm(cn)
        tcut = 0.60 if m_ else 0.56
        hem = z_hip + (0.022 if m_ else 0.030) * S
        neck_c = 0.5 * (pf + pb)
        neck_w = (pf - pb) / np.linalg.norm(pf - pb)
        neck_d = 0.5 * np.linalg.norm(pf - pb)
        neck_r = (0.077 if m_ else 0.076) * S           # half width of the neck hole at the shoulders

        def f_tee(p, o):
            sl = np.where(o["arm"] > 0.35, (tcut - o["ta"]) * L1, 0.5)
            # outside an ellipse around the neck, or below the collar line; the two run into each other in a round curve
            k = 0.014 * S
            t_ = np.maximum((p - neck_c) @ neck_w, 0)       # an ellipse in front, straight over the shoulders behind
            a, b_ = -(p - pf) @ cn, (np.sqrt((p[:, 0] / neck_r) ** 2 + (t_ / neck_d) ** 2) - 1) * neck_r
            h_ = np.clip(0.5 + 0.5 * (a - b_) / k, 0, 1)
            col = b_ + (a - b_) * h_ + k * h_ * (1 - h_)
            return np.where(o["head"] > 0.5, -0.5, np.minimum(np.minimum(p[:, 2] - hem, sl), col))

        waist = z_hip + 0.085 * S
        yh = J("upperleg01.R")[1]

        def mid(p):
            """The front, between the legs (1) and everywhere else (0)."""
            return ss(p[:, 1], yh - 0.01 * S, yh + 0.03 * S) * (1 - ss(np.abs(p[:, 0]), 0.09 * S, 0.13 * S))
        rise = 0.11 * S                 # the shorts reach that much higher there, unseen below the t-shirt (see _settle)
        lcut = 0.70 if m_ else None

        def f_bot(p, o):
            low = (lcut - o["tl"]) * LT if m_ else (p[:, 2] - (z_ank + 0.035 * S))
            a = np.where(o["arm"] > 0.35, -0.5, 0.5)
            return np.minimum(np.minimum(waist + rise * mid(p) - p[:, 2], low), a)
        ankle = z_ank + 0.022 * S

        def f_shoe(p, o):
            """Shoe upper: up to the ankle bone, a little higher at the heel."""
            fy = ss(p[:, 1], 0.02, -0.06)
            return np.where(o["arm"] > 0.35, -0.5, ankle + 0.012 * S * fy - p[:, 2])

        def f_sock(p, o):
            return np.minimum(np.where(o["arm"] > 0.35, -0.5, 0.5), np.minimum((z_ank + (0.10 if m_ else 0.045) * S) - p[:, 2], p[:, 2] - (ankle - 0.03)))
        o2 = lims(r, w2)
        ob = lims(v[:nb], W[:nb])
        # ---- how far the cloth stands off the body
        zc = J("spine01")[2]
        drape = ss(r[:, 2], zc - 0.02, hem)                      # 0 at the chest, 1 at the hem
        slv = np.where(o2["arm"] > 0.2, ss(o2["ta"], 0.05, tcut), 0)
        sx = np.where(r[:, 0] >= 0, 1.0, -1.0)
        inner = ss(-n2[:, 2] * 0.7 - n2[:, 0] * sx * 0.3, -0.1, 0.6)         # the armpit side of a sleeve stays close
        tee_off = (0.0062 + (0.010 if m_ else 0.0070) * drape + (0.0070 if m_ else 0.0045) * slv * (1 - 0.8 * inner)) * S
        if m_:
            loose = ss(o2["tl"], 0.12, lcut)
            bot_off = (0.0042 + 0.021 * loose) * S
        else:
            bot_off = np.full(ns, 0.0032 * S)
        bot_off = bot_off - (bot_off + 0.004 * S) * ss(r[:, 2], waist, waist + 0.02 * S)       # (the hidden part lies closer than the t-shirt ever does)
        tee_off = tee_off + self._hang(r, o2, hem, 0.85 if m_ else 0.45) * (1 - ss(o2["arm"], 0.02, 0.22))
        Wt = self.S2
        self.gar = {
            "tee": Garment(Wt, F2, ns, f_tee(r, o2), tee_off, lip=0.004, smooth=11),
            "bottom": Garment(Wt, F2, ns, f_bot(r, o2), bot_off, lip=0.004 if m_ else 0.002, smooth=3 if m_ else 1),
            "sock": Garment(Wt, F2, ns, f_sock(r, o2), np.full(ns, 0.0024 * S), lip=0.0015, smooth=0),
        }
        if not m_:
            del self.gar["sock"]
        # what the t-shirt needs to know about thighs that come up against the belly (see _settle)
        front = mid(r)
        self._front = (front, r[:, 2], hem, waist + 0.02 * S - hem, rise - 0.02 * S)
        self._bare = 1 - front * ss(r[:, 2], hem - 0.002 * S, hem + 0.03 * S)       # (no colour on the part that the t-shirt hides)
        zs = r[(np.abs(r[:, 0]) < 0.006 * S) & (r[:, 2] < z_hip) & (o2["arm"] < 0.05), 2].min()              # the seam between the legs
        q = np.where((np.abs(r[:, 0]) < 0.012 * S) & (r[:, 2] < zs + 0.02 * S) & (o2["arm"] < 0.05))[0]
        self._seam = (self.gar["bottom"].lap, ss(cKDTree(r[q]).query(r)[0], 0.09 * S, 0.03 * S), 40)
        trunk = (o2["arm"] < 0.05) & (r[:, 2] > hem - 0.03 * S) & (r[:, 2] < waist + 0.24 * S)
        self._belly = np.where(trunk & (r[:, 1] > yh - 0.03 * S))[0]
        ring = np.where(trunk & (o2["leg"] < 0.05) & (r[:, 1] < yh + 0.02 * S))[0]        # the back of every height: a point inside the body
        d = np.abs(r[self._belly, 2][:, None] - np.maximum(r[ring, 2], r[ring, 2].min() + 0.01 * S)[None])
        w = np.where(d < 0.02 * S, 1.0, 0.0) + np.where(d <= d.min(1, keepdims=True) + 0.004 * S, 1.0, 0.0)
        self._core = (ring, w / w.sum(1, keepdims=True))
        self._thigh = [float(np.median(np.hypot(r[q, 0] - r[q, 0].mean(), r[q, 1] - r[q, 1].mean()))) for q in
                       (np.where((o2["leg"] > 0.5) & (r[:, 0] > 0) & (np.abs(o2["tl"] - t_) < 0.03))[0] for t_ in (0.25, 0.85))]
        # ---- the skin: body faces that no garment hides
        bf = rig.faces
        ft, fb, fs = f_tee(v[:nb], ob), f_bot(v[:nb], ob), f_shoe(v[:nb], ob)
        hide = (ft > 0.022) | (fb > 0.022) | (fs > 0.012)
        if m_:
            hide |= f_sock(v[:nb], ob) > 0.012
        keep = ~hide[bf].all(1)
        bu = np.unique(bf[keep])
        rb = -np.ones(nb, int)
        rb[bu] = np.arange(len(bu))
        self.bu = bu
        self.skin_faces = rb[bf[keep]]
        self._shoes(f_shoe, r, o2, F2, n2)
        self._make(ob)

    def _dress(self, k, suit, D, Hp):
        """One piece of clothing on the body of this frame."""
        f = {"tee": self._settle, "bottom": self._seat}.get(k)
        return self.gar[k].pose(suit, f and (lambda s, n, p: f(s, n, p, D, Hp)))

    def _thighs(self, D, Hp):
        """Both thighs: hip, knee, how far they are up (0 standing) and how far out to the side, in degrees."""
        rg = self.rig
        up, side = D[rg.bi("root")] @ np.array([0.0, 0, 1]), D[rg.bi("root")] @ np.array([1.0, 0, 0])
        o = []
        for q, sg in (("L", -1), ("R", 1)):
            h, kn = np.asarray(Hp[rg.bi(f"upperleg01.{q}")], float), np.asarray(Hp[rg.bi(f"lowerleg01.{q}")], float)
            u = (kn - h) / np.linalg.norm(kn - h)
            o.append((h, kn, math.degrees(math.acos(max(-1.0, min(1.0, -float(u @ up))))), math.degrees(math.asin(max(-1.0, min(1.0, sg * float(u @ side)))))))
        return o

    def _seat(self, s, n, p, D, Hp):
        """The shorts between the legs: with a thigh up, the seam that stays with the pelvis would hang down as a point."""
        a = max(x[2] for x in self._thighs(D, Hp))
        if a > 45:
            lap, m, k = self._seam
            if self.g == "m":            # (wide shorts; tights follow the body)
                p = p + (0.034 * self.S * float(ss(a, 60, 125)) * m)[:, None] * (D[self.rig.bi("root")] @ np.array([0.0, 0, 1]))
            m = m[:, None] * float(ss(a, 45, 85))
            for _ in range(k):
                p = p + (lap @ p - p) * m
        return p

    def _settle(self, s, n, p, D, Hp):
        """The t-shirt when a thigh closes on the belly; cloth that only follows the bones would come out on the far side of the
        thigh or between the legs.  The belly gives way to the thigh, and with both thighs up its edge goes under the shorts."""
        S, legs = self.S, self._thighs(D, Hp)
        if max(a for _, _, a, _ in legs) < 88:
            return p
        p = p.copy()
        a = min(x[2] for x in legs)
        w = 1 - float(ss(max(x[3] for x in legs), 8, 20))                        # (thighs that fall apart leave the shirt where it is)
        k = w * (self._front[3] * float(ss(a, 88, 112)) + self._front[4] * float(ss(a, 106, 132)))
        if k > 0:
            f = self._front[0] * ss(self._front[2] + k - self._front[1], 0, 0.012 * S)
            p += (s - n * 0.012 - p) * f[:, None]
        # the way from inside the body to the cloth ends in the first thigh that it meets
        p0 = p.copy()
        i = self._belly
        c = self._core[1] @ s[self._core[0]]
        e, m = np.linspace(0, 1, 17), 0.014 * S
        for h, kn, a, b in legs:
            w = float(ss(a, 88, 100)) * (1 - float(ss(b, 22, 38)))
            if w <= 0:
                continue
            o, ax = h + 0.22 * (kn - h), 0.66 * (kn - h)
            L2 = float(ax @ ax)
            v = p[i] - c
            q = c[:, None] + v[:, None] * e[None, :, None] - o
            t = np.clip(q @ ax / L2, 0, 1)
            d = np.linalg.norm(q - t[..., None] * ax, axis=2) - (self._thigh[0] + (self._thigh[1] - self._thigh[0]) * t) + m
            hit = d < 0
            j = np.where(hit.any(1), hit.argmax(1), 0)
            z = np.where(hit.any(1))[0]
            z = z[j[z] > 0]
            d0, d1 = d[z, j[z] - 1], d[z, j[z]]
            g = w * ss(-d[z].min(1), 0, 0.03 * S)                                 # (a way that only grazes the thigh: a little)
            p[i[z]] += (c[z] + v[z] * (e[j[z] - 1] + e[1] * d0 / (d0 - d1))[:, None] - p[i[z]]) * g[:, None]
        m = np.linalg.norm(p - p0, axis=1)
        if m.max() > 0.004:
            lap = self.gar["tee"].lap
            m = np.minimum(1.0, m / 0.01)
            for _ in range(4):
                m = np.maximum(m, lap @ m)
            for _ in range(10):
                p += (lap @ p - p) * m[:, None]
        return p

    def _hang(self, r, o, hem, k):
        """How far the t-shirt hangs off the waist: around the body, cloth spans from the chest to the hips instead of
        following the waist in (the upper envelope of the body's outline in every direction)."""
        zt = self.J("spine01")[2] + 0.02 * self.S
        m = (o["arm"] < 0.35) & (r[:, 2] > hem - 0.03) & (r[:, 2] < zt + 0.06)
        yc = 0.5 * (r[m][:, 1].min() + r[m][:, 1].max())
        az = np.arctan2(r[:, 1] - yc, r[:, 0])
        rad = np.hypot(r[:, 0], r[:, 1] - yc)
        na, nz = 40, 26
        zs = np.linspace(hem - 0.02, zt, nz)
        T = np.zeros((na, nz))
        for i in range(na):
            a0 = -math.pi + 2 * math.pi * (i + 0.5) / na
            d = np.abs((az - a0 + math.pi) % (2 * math.pi) - math.pi)
            mm = m & (d < 2 * math.pi / na * 1.3)
            for j, z in enumerate(zs):
                q = mm & (np.abs(r[:, 2] - z) < 0.026)
                T[i, j] = rad[q].max() if q.any() else 0
        for _ in range(2):
            T = 0.5 * T + 0.25 * (np.roll(T, 1, 0) + np.roll(T, -1, 0))
        E = T.copy()
        for i in range(na):                                  # upper concave envelope over the height
            hull = []
            for j in range(nz):
                while len(hull) >= 2:
                    (x1, y1), (x2, y2) = hull[-2], hull[-1]
                    if (y2 - y1) * (zs[j] - x1) <= (T[i, j] - y1) * (x2 - x1):
                        hull.pop()
                    else:
                        break
                hull.append((zs[j], T[i, j]))
            E[i] = np.interp(zs, [h[0] for h in hull], [h[1] for h in hull])
        G = np.clip(E - T, 0, 0.09)
        for _ in range(3):                                   # no visible fold where the cloth leaves the body
            G = 0.5 * G + 0.25 * (np.roll(G, 1, 0) + np.roll(G, -1, 0))
            G[:, 1:-1] = 0.5 * G[:, 1:-1] + 0.25 * (G[:, 2:] + G[:, :-2])
        ia = (az + math.pi) / (2 * math.pi) * na - 0.5
        i0 = np.floor(ia).astype(int)
        f = ia - i0
        jz = np.clip((r[:, 2] - zs[0]) / (zs[1] - zs[0]), 0, nz - 1.001)
        j0 = jz.astype(int)
        h = jz - j0
        g = lambda a, b: G[a % na, b]
        out = (g(i0, j0) * (1 - f) + g(i0 + 1, j0) * f) * (1 - h) + (g(i0, j0 + 1) * (1 - f) + g(i0 + 1, j0 + 1) * f) * h
        return k * out * ss(r[:, 2], zt + 0.02, zt - 0.06)

    # -------------------------------------------------------------------------------------------- shoes
    def _shoes(self, f_shoe, r, o2, F2, n2):
        """Trainers: the suit's foot, smoothed and pushed out, on a moulded sole; the toe part bends with the toes."""
        S = self.S
        lap = laplacian(F2, len(r), 0.5)
        p = r.copy()
        sole_h = 0.026 * S
        # upper: raised so its lower edge disappears in the sole
        off = 0.0055 * S * np.ones(len(r))
        toe = ss(r[:, 1], self.J("toe3-1.R")[1] - 0.01, self.J("toe3-1.R")[1] + 0.05)
        q = p + n2 * (off + 0.004 * S * toe)[:, None]
        q[:, 2] = np.maximum(q[:, 2], 0) * 0.94 + 0.008 * S + 0.007 * S * toe
        for _ in range(8):
            q = lap @ q
        M, tris, ed = clip(F2, np.where(np.abs(r[:, 2]) < 9, f_shoe(r, o2), -1), len(r))
        up = M @ q
        b = np.unique(ed)
        nn = tri_normals(up, tris)
        re = -np.ones(len(up), int)
        re[b] = len(up) + np.arange(len(b))
        # padded collar: a small roll at the opening
        col = up[b] - nn[b] * 0.006 * S + np.array([0, 0, 0.001])
        quad = np.stack([ed[:, 0], ed[:, 1], re[ed[:, 1]], re[ed[:, 0]]], 1)
        parts = [(np.concatenate([up, col]), np.concatenate([tris, quad[:, [0, 2, 1]], quad[:, [0, 3, 2]]]), 0)]
        fy = (r @ np.array([0, 1.0, 0]))
        for sd, sg in (("R", 1), ("L", -1)):
            m = (np.sign(r[:, 0]) == sg) & (r[:, 2] < 0.05) & (o2["arm"] < 0.3)
            xy = q[m][:, :2]
            c = xy.mean(0)
            th = np.linspace(0, 2 * math.pi, 72, endpoint=False)
            dirs = np.stack([np.cos(th), np.sin(th)], 1)
            from scipy.spatial import ConvexHull
            h = xy[ConvexHull(xy).vertices] - c
            rad = np.empty(len(th))
            for k, d in enumerate(dirs):                       # radius of the hull in each direction
                a, e = h, np.roll(h, -1, axis=0) - h
                den = d[0] * e[:, 1] - d[1] * e[:, 0]
                t = (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / np.where(np.abs(den) < 1e-9, 1e-9, den)
                s_ = (a[:, 0] * d[1] - a[:, 1] * d[0]) / np.where(np.abs(den) < 1e-9, 1e-9, den)
                ok = (t > 0) & (s_ >= -1e-6) & (s_ <= 1 + 1e-6)
                rad[k] = t[ok].max() if ok.any() else 0.03
            for _ in range(3):
                rad = 0.5 * rad + 0.25 * (np.roll(rad, 1) + np.roll(rad, -1))
            # waist of the sole on the inner side
            ring = lambda dr, z: np.concatenate([c + dirs * (rad + dr)[:, None], np.zeros((len(th), 1))], 1) + z
            yy = (dirs[:, 1] * rad)
            lift = 0.010 * S * ss(yy, 0.085 * S, 0.135 * S)     # toe spring
            def R(dr, z):
                a = np.concatenate([c + dirs * (rad + dr)[:, None], np.full((len(th), 1), z)], 1)
                a[:, 2] += lift
                return a
            heel = 1 + 0.25 * ss(-yy, 0.02, 0.10)
            rings = [R(-0.012 * S, 0.0005), R(0.0015 * S, 0.0015), R(0.0045 * S, 0.006 * S), R(0.0045 * S, sole_h * 0.62), R(0.0030 * S, sole_h), R(-0.004 * S, sole_h + 0.002)]
            for i in (3, 4, 5):
                rings[i][:, 2] = (rings[i][:, 2] - lift) * heel + lift
            n = len(th)
            V = np.concatenate(rings + [np.array([[c[0], c[1], 0.0005]])])
            f = []
            for i in range(len(rings) - 1):
                for k in range(n):
                    a, b_ = i * n + k, i * n + (k + 1) % n
                    f += [(a, b_, b_ + n), (a, b_ + n, a + n)]
            f += [((k + 1) % n, k, len(V) - 1) for k in range(n)]
            band = np.concatenate([np.full(n, 0.0)] * 3 + [np.full(n, 1.0)] * 3 + [np.zeros(1)])
            parts.append((V, np.array(f), 1, band))
            # laces: four bars across the instep
            xs = c[0]
            top = q[m | ((np.sign(r[:, 0]) == sg) & (r[:, 2] < 0.13) & (r[:, 1] > -0.02) & (o2["arm"] < 0.3))]
            tr = cKDTree(top[:, :2])
            for t in np.linspace(0.36, 0.74, 5):
                y = _mid(self.J(f"toe3-1.{sd}")[1], self.J(f"foot.{sd}")[1], t)
                pts = []
                for dx in np.linspace(-0.021, 0.021, 7) * S:
                    j = tr.query_ball_point([xs + dx - sg * 0.004, y], 0.012)
                    zt = top[j, 2].max() if j else 0.06
                    pts.append([xs + dx - sg * 0.004, y, zt + 0.0022])
                pts = np.array(pts)
                pts[:, 2] = np.convolve(np.pad(pts[:, 2], 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
                parts.append(_tube(pts, 0.0021 * S, 6) + (2,))
        self.shoe_v, self.shoe_f, kind, band = [], [], [], []
        n = 0
        for pt in parts:
            self.shoe_v.append(pt[0])
            self.shoe_f.append(np.asarray(pt[1]) + n)
            kind.append(np.full(len(pt[0]), pt[2]))
            band.append(pt[3] if len(pt) > 3 else np.zeros(len(pt[0])))
            n += len(pt[0])
        self.shoe_v = np.concatenate(self.shoe_v)
        self.shoe_f = np.concatenate(self.shoe_f)
        kind, band = np.concatenate(kind), np.concatenate(band)
        col = np.where((kind == 0)[:, None], C["shoe"], np.where((kind == 2)[:, None], C["lace"], np.where((band > 0.5)[:, None], C["sole"], C["midsole"])))
        self.shoe_col = col
        y_t = self.J("toe3-1.R")[1]
        self.shoe_toe = ss(self.shoe_v[:, 1], y_t - 0.012, y_t + 0.018)
        self.shoe_side = np.where(self.shoe_v[:, 0] > 0, 1, -1)

    def _pose_shoes(self, D, Hp):
        rg = self.rig
        out = np.empty_like(self.shoe_v)
        for sd, sg in (("R", 1), ("L", -1)):
            m = self.shoe_side == sg
            p = self.shoe_v[m]
            a, b = rg.bi(f"foot.{sd}"), rg.bi(f"toe3-1.{sd}")
            pa = Hp[a] + (p - rg.H[a]) @ D[a].T
            pb = Hp[b] + (p - rg.H[b]) @ D[b].T
            w = self.shoe_toe[m][:, None]
            out[m] = pa * (1 - w) + pb * w
        return out

    # -------------------------------------------------------------------------------------------- blender objects
    def _mesh(self, name, v, faces, mat, sub=0):
        bpy = self.bpy
        me = bpy.data.meshes.new(name)
        me.from_pydata(np.asarray(v).tolist(), [], np.asarray(faces).tolist())
        me.update()
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
        ob = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(ob)
        me.materials.append(mat)
        if sub:
            m = ob.modifiers.new("sub", "SUBSURF")
            m.levels, m.render_levels = 0, sub
        return ob

    @staticmethod
    def attr(ob, name, data, kind="FLOAT"):
        me = ob.data
        if name in me.attributes:
            me.attributes.remove(me.attributes[name])
        a = me.attributes.new(name, kind, "POINT")
        data = np.asarray(data, np.float32)
        if kind == "FLOAT_COLOR":
            rgba = np.ones((len(data), 4), np.float32)
            rgba[:, :3] = data
            a.data.foreach_set("color", rgba.ravel())
        elif kind == "FLOAT_VECTOR":
            a.data.foreach_set("vector", data.ravel())
        else:
            a.data.foreach_set("value", data.ravel())

    def _make(self, ob_):
        from . import mat6
        g, v, nb = self.g, self.v, self.nb
        self.obs = {}
        bu = self.bu
        col = self._skin_colour(ob_)
        o = self._mesh("skin", v[bu], self.skin_faces, mat6.skin(), sub=1)
        self.attr(o, "paint", col[bu], "FLOAT_COLOR")
        self.attr(o, "rest", v[bu], "FLOAT_VECTOR")
        self.obs["skin"] = o
        for k, gm in self.gar.items():
            rest = gm.attr(self.r2)
            c = {"tee": C["tee2"] if self.partner else C["tee"], "bottom": C[f"{g}_bottom"], "sock": C["sock"]}[k]
            fld = gm.attr(gm.field)
            o = self._mesh(k, rest, gm.faces, mat6.cloth(k, c, wrinkle={"tee": 1.0, "bottom": 0.8 if g == "m" else 0.2, "sock": 0.0}[k], sign=self._sign(k)))
            self.attr(o, "rest", rest, "FLOAT_VECTOR")
            self.attr(o, "hem", fld)
            self.obs[k] = o
        o = self._mesh("shoes", self.shoe_v, self.shoe_f, mat6.shoe())
        self.attr(o, "paint", self.shoe_col, "FLOAT_COLOR")
        self.attr(o, "rest", self.shoe_v, "FLOAT_VECTOR")
        self.obs["shoes"] = o
        self.set_highlight([], None)
        self._head(mat6)

    def _sign(self, k):
        """Where the ProGym sign sits on a garment: (centre x, centre z, metres per unit of the sign, colour, colour of
        the inner arc) - on the left chest of the t-shirt, and small on the left leg of the shorts / leggings."""
        S, J = self.S, self.J
        if k == "tee":
            z = J("upperarm01.L")[2] - (0.088 if self.g == "m" else 0.080) * S
            return (-0.082 * S if self.g == "m" else -0.070 * S, z, 0.000150 * S, *((srgb("#cfef45"), srgb("#5aa6ee")) if self.partner else (srgb("#16304e"), srgb("#2f7fd0"))))
        if k == "bottom":
            a, b = J("upperleg01.L"), J("lowerleg01.L")
            t = 0.50 if self.g == "m" else 0.34
            p = a + (b - a) * t
            return (p[0] - (0.030 if self.g == "m" else 0.022) * S, p[2], 0.000125 * S, srgb("#cfef45"), srgb("#5aa6ee"))
        return None

    def _skin_colour(self, o):
        """Skin tone with lips, a little warmth on cheeks, ears, knuckles and elbows, and stubble (men)."""
        v = self.v[:self.nb]
        g, S = self.g, self.S
        base = C[f"skin_{g}"]
        col = np.tile(base, (len(v), 1))
        n = vertex_normals(v, self.rig.faces)
        e = 0.5 * (self.J("eye.L") + self.J("eye.R"))
        ex = abs(self.J("eye.R")[0])
        x, y, z = v.T
        ax = np.abs(x)
        head = o["head"]
        face = ss(head, 0.4, 0.9) * ss(n[:, 1], 0.0, 0.5)

        def mix(c, w):
            nonlocal col
            w = np.clip(w, 0, 1)[:, None]
            col = col * (1 - w) + c * w
        warm = base * np.array([1.12, 0.80, 0.74])
        mix(warm, 0.55 * face * np.exp(-((ax - 0.040 * S) / (0.018 * S)) ** 2 - ((z - (e[2] - 0.040 * S)) / (0.016 * S)) ** 2))
        mix(warm, 0.35 * face * np.exp(-(ax / (0.012 * S)) ** 2 - ((z - (e[2] - 0.038 * S)) / (0.012 * S)) ** 2))
        if g == "m":
            jaw = ss(head, 0.4, 0.9) * ss(z, e[2] - 0.045 * S, e[2] - 0.066 * S) * ss(z, e[2] - 0.150 * S, e[2] - 0.120 * S) * ss(y, -0.005, 0.03)
            mix(base * np.array([0.50, 0.47, 0.48]), 0.55 * jaw)
        mz = e[2] - (0.0735 if g == "m" else 0.0725) * S
        hw = (0.0245 if g == "m" else 0.0235) * S
        up = ss(ax, hw, hw * 0.75)
        lh = (0.0060 if g == "m" else 0.0078) * S * np.sqrt(np.clip(1 - (ax / hw) ** 2, 0, 1)) + 1e-6
        lip = face * up * ss(np.abs(z - mz), lh * 1.25, lh * 0.75)
        mix(srgb("#a5604f") if g == "m" else srgb("#b5585a"), (0.55 if g == "m" else 0.8) * lip)
        # the brow's soft base under its strands
        for sx in (-1, 1):
            c0 = sx * self.J("eye.R")[0] if self.J("eye.R")[0] > 0 else -sx * self.J("eye.R")[0]
            u = (sx * (x - c0) / S - 0.003) / 0.0235
            zb = e[2] + ((0.0205 if g == "m" else 0.0225) + 0.0050 * np.sin((np.clip(u, -1, 1) + 0.9) * 1.35) - 0.004 * np.clip(u, 0, 1) ** 2) * S
            w = ss(np.abs(u), 1.12, 0.75) * ss(np.abs(z - zb), (0.0075 if g == "m" else 0.0058) * S, 0.0015 * S)
            mix(C[f"hair_{g}"] * 1.6, (0.72 if g == "m" else 0.62) * w * ss(n[:, 1], 0.0, 0.3) * ss(head, 0.4, 0.9))
        self.lm = dict(eye=e, ex=ex, mz=mz)
        self.nrest = n
        return np.clip(col, 0, 1)

    # -------------------------------------------------------------------------------------------- head
    def _head(self, mat6):
        """Parts that move rigidly with the head: eyes, lashes, brows, hair."""
        bpy = self.bpy
        v, S, g = self.v, self.S, self.g
        gr = full(g)[2]
        rng = np.random.default_rng(6)
        self.rigid = []
        eye_c = {}
        for sd, s in (("l", -1), ("r", 1)):
            f = gr[f"helper-{sd}-eye"]
            idx = np.unique(f)
            c = v[idx].mean(0)
            c[1] = 0.5 * (v[idx, 1].min() + v[idx, 1].max())
            eye_c[s] = (c, 0.5 * (v[idx, 0].max() - v[idx, 0].min()))
            re = -np.ones(len(v), int)
            re[idx] = np.arange(len(idx))
            o = self._mesh(f"eye_{sd}", (v[idx] - c) * 0.985, re[f], mat6.eye(), sub=2)
            self.rigid.append((o, c))
            # the lash line: the helper strips pulled close to the lid
            for part, keep in (("1", 0.10), ("2", 0.26 if g == "f" else 0.14)):
                lf = gr.get(f"helper-{sd}-eyelashes-{part}")
                if lf is None:
                    continue
                li = np.unique(lf)
                p = v[li]
                r = np.linalg.norm(p - c, axis=1)
                inner = p[r <= np.percentile(r, 50)]
                j = cKDTree(inner).query(p)[1]
                q = inner[j] + (p - inner[j]) * keep
                re = -np.ones(len(v), int)
                re[li] = np.arange(len(li))
                o = self._mesh(f"lash_{sd}{part}", q, re[lf], mat6.hair_mat("lash", C["hair_m"] * 0.4), sub=1)
                self.rigid.append((o, np.zeros(3)))
        self.eye_c = eye_c
        hv = v[:self.nb]
        hm = self.hw[:self.nb]
        surf = np.where(hm > 0.5)[0]
        tree = cKDTree(hv[surf])
        nr = self.nrest

        def on(p, lift):
            d, j = tree.query(p, k=3)
            w = 1 / np.maximum(d, 1e-5)
            w /= w.sum(1, keepdims=True)
            q = (hv[surf[j]] * w[:, :, None]).sum(1)
            n = (nr[surf[j]] * w[:, :, None]).sum(1)
            n /= np.linalg.norm(n, axis=1, keepdims=True)
            return q + n * np.asarray(lift)[..., None], n
        # ---- brows
        st = []
        for s in (-1, 1):
            c = eye_c[s][0]
            m = 520 if g == "m" else 420
            u = rng.uniform(-1, 1, m)
            w = (0.0033 if g == "m" else 0.0024) * S * np.clip(1.05 - 0.55 * np.clip(u, 0, 1) ** 1.5 - 0.25 * np.clip(-u, 0, 1) ** 4, 0.2, 1)
            px = c[0] + s * (0.003 + 0.0235 * u) * S
            pz = c[2] + ((0.0205 if g == "m" else 0.0225) + 0.0050 * np.sin((u + 0.9) * 1.35) - 0.004 * np.clip(u, 0, 1) ** 2) * S + rng.uniform(-1, 1, m) * w
            p0, n0 = on(np.stack([px, np.full(m, c[1] + 0.03), pz], 1), np.full(m, 0.0004))
            d = np.stack([s * np.ones(m) * 0.95, np.zeros(m), np.interp(u, [-1, -0.4, 0.3, 1], [0.55, 0.28, 0.0, -0.42]) + rng.normal(0, 0.10, m)], 1)
            d -= n0 * (d * n0).sum(1, keepdims=True)
            L = (0.0068 if g == "m" else 0.0058) * S
            st.append(np.stack([p0 + d * L * t + n0 * 0.0011 * math.sin(math.pi * min(t * 1.2, 1)) for t in (0, 0.5, 1)], 1))
        self._curves("brows", np.concatenate(st), 0.00020, 0.00008, mat6.hair_mat("brow", C[f"hair_{g}"]))
        self._hair(on, hv, surf, rng, mat6)

    def _hairline(self, p):
        """> 0 inside the hair area (metres above the hairline), by the angle around the head."""
        e, S = self.lm["eye"], self.S
        c = np.array([0, self.J("head")[1] + 0.012, 0])
        az = np.degrees(np.arctan2(np.abs(p[:, 0]), p[:, 1] - c[1]))
        if self.g == "m":
            z0 = np.interp(az, [0, 22, 38, 52, 66, 78, 88, 100, 116, 135, 180], [.070, .069, .066, .050, .030, -.012, .004, .012, -.018, -.052, -.058])
        else:
            z0 = np.interp(az, [0, 22, 40, 55, 68, 80, 90, 102, 118, 140, 180], [.070, .068, .058, .040, .016, -.012, .004, .012, -.012, -.042, -.048])
        return p[:, 2] - (e[2] + z0 * S)

    def _hair(self, on, hv, surf, rng, mat6):
        g, S = self.g, self.S
        bf = self.rig.faces
        ms = np.zeros(self.nb, bool)
        ms[surf] = True
        ear = self.ears
        f = bf[ms[bf].all(1) & ~ear[bf].any(1)]
        cen = hv[f].mean(1)
        fl = self._hairline(cen)
        f = f[fl > -0.004]
        a = np.linalg.norm(np.cross(hv[f[:, 1]] - hv[f[:, 0]], hv[f[:, 3]] - hv[f[:, 0]]), axis=1)
        N = 9000 if g == "m" else 7000
        pick = rng.choice(len(f), N, p=a / a.sum())
        u, w = rng.random((2, N, 1))
        q = f[pick]
        p = (hv[q[:, 0]] * (1 - u) + hv[q[:, 1]] * u) * (1 - w) + (hv[q[:, 3]] * (1 - u) + hv[q[:, 2]] * u) * w
        h = self._hairline(p) + rng.normal(0, 0.0022 if g == "m" else 0.0045, N)
        p = p[h > 0]
        h = h[h > 0]
        N = len(p)
        p0, n0 = on(p, np.zeros(N))
        e = self.lm["eye"]
        ztop = hv[surf][:, 2].max()
        if g == "m":
            top = ss(p0[:, 2], e[2] + 0.052 * S, e[2] + 0.088 * S)
            fr = ss(p0[:, 1], 0.0, 0.07)
            L = (0.0070 + 0.017 * top + 0.012 * top * fr) * S * (0.82 + 0.36 * rng.random(N)) * (0.55 + 0.45 * ss(h, 0.0, 0.012))
            side = np.where(p0[:, 0] >= 0, 1.0, -1.0)
            comb = np.stack([0.55 * top + 0.05 * side * (1 - top), 0.42 * top * fr - 0.30 * (1 - top) - 0.35 * top * (1 - fr), 0.30 * top - 0.75 * (1 - top)], 1)
            clump = np.sin(p0[:, 0] * 260 + 3 * np.sin(p0[:, 1] * 120)) * 0.18
            comb[:, 0] += clump * top
            comb += rng.normal(0, 0.16, (N, 3))
            comb -= n0 * (comb * n0).sum(1, keepdims=True) * 0.6
            st = []
            for t in np.linspace(0, 1, 6):
                st.append(p0 + n0 * (L * (t * (0.78 - 0.42 * t)))[:, None] + comb * (L * t ** 1.5 * 0.95)[:, None])
            self._curves("hair", np.stack(st, 1), 0.00062, 0.00022, mat6.hair_mat("hair", C["hair_m"]))
            # a darker scalp under the strands
            self._cap(hv, bf, ms, ear, 0.0012, mat6, C["hair_m"])
            return
        # women: strands follow the scalp back to the bun
        from .scene import bun_frame
        hi, bc, br = bun_frame(self.rig)
        cc = np.array([0, self.J("head")[1] + 0.005, e[2] + 0.012 * S])
        tie = bc - (bc - cc) / np.linalg.norm(bc - cc) * br[0] * 0.55
        ud = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
        ds = ud(hv[surf] - cc)
        rs = np.linalg.norm(hv[surf] - cc, axis=1)
        dt = cKDTree(ds)
        T = 11
        d0 = ud(p0 - cc)
        d1 = ud((tie - cc)[None])
        ang = np.arccos(np.clip((d0 * d1).sum(1), -1, 1))[:, None]
        wave = 0.5 + 0.5 * np.sin(p0[:, 0] / S * 95 + 1.3 * np.sin(p0[:, 1] / S * 40))        # locks, not one smooth shell
        crown = ss(p0[:, 2], self.lm["eye"][2] + 0.02 * S, self.lm["eye"][2] + 0.09 * S)
        lift = (0.0030 + 0.0040 * rng.random(N) + (0.0035 + 0.0065 * wave) * crown) * S
        st = []
        rad_tie = np.linalg.norm(tie - cc)
        for t in np.linspace(0, 1, T):
            d = ud(np.where(ang > 1e-3, (np.sin((1 - t) * ang) * d0 + np.sin(t * ang) * d1) / np.maximum(np.sin(ang), 1e-4), d0))
            _, j = dt.query(d, k=3)
            r_ = rs[j].mean(1)
            r_ = r_ + lift * min(1, 0.10 + 2.6 * t) + 0.004 * S * math.sin(math.pi * t)
            r_ = r_ * (1 - ss(np.array(t), 0.8, 1)) + rad_tie * ss(np.array(t), 0.8, 1)
            st.append(cc + d * r_[:, None])
        self._curves("hair", np.stack(st, 1), 0.00060, 0.00045, mat6.hair_mat("hair", C["hair_f"]))
        self._cap(hv, bf, ms, ear, 0.0026, mat6, C["hair_f"])
        # the bun: coiled strands around the tie axis
        ax = (bc - cc) / np.linalg.norm(bc - cc)
        u1 = np.cross(ax, [1, 0, 0]); u1 /= np.linalg.norm(u1)
        u2 = np.cross(ax, u1)
        nbun = 1500
        st = []
        ph = rng.uniform(0, 2 * math.pi, nbun)
        lat = rng.uniform(-0.95, 1.25, nbun)
        tilt = rng.normal(0.32, 0.12, nbun)
        rr = rng.uniform(0.93, 1.03, nbun)
        for t in np.linspace(0, 1, 14):
            a_ = ph + t * 2.6
            la = lat + tilt * np.sin(a_ - ph) * 0.8
            d = (np.cos(la) * np.cos(a_))[:, None] * u1 + (np.cos(la) * np.sin(a_))[:, None] * u2 + np.sin(la)[:, None] * ax
            st.append(bc + d * br * rr[:, None])
        self._curves("bun", np.stack(st, 1), 0.00065, 0.0005, mat6.hair_mat("hair", C["hair_f"]))
        sv, sf = _ball(bc, br * 0.93)
        o = self._mesh("bun_core", sv, sf, mat6.hair_mat("cap", C["hair_f"] * 0.8))
        self.rigid.append((o, np.zeros(3)))

    def _cap(self, hv, bf, ms, ear, lift, mat6, col):
        """The scalp under the hair, tinted like the hair, cut along the hairline."""
        idx = np.where(ms)[0]
        re = -np.ones(self.nb, int)
        re[idx] = np.arange(len(idx))
        f = re[bf[ms[bf].all(1) & ~ear[bf].any(1)]]
        p = hv[idx]
        S1, F1 = catmull(f, len(idx))
        q = S1 @ p
        S2, F2 = catmull(F1, len(q))
        q = S2 @ q
        n = quad_normals(q, F2)
        used = np.zeros(len(q), bool)
        used[np.unique(F2)] = True
        fld = np.where(used, self._hairline(q) - 0.001, -1)
        M, tris, ed = clip(F2, fld, len(q))
        h = np.clip(self._hairline(q), 0, 0.02) / 0.02
        o = self._mesh("cap", M @ (q + n * (0.0002 + lift * h)[:, None]), tris, mat6.hair_mat("cap", col * 0.85))
        self.rigid.append((o, np.zeros(3)))

    def _curves(self, name, pts, r0, r1, mat):
        """Strands (n, k, 3) as Cycles hair curves, tapering from r0 to r1."""
        bpy = self.bpy
        n, k, _ = pts.shape
        cu = bpy.data.hair_curves.new(name)
        cu.add_curves([k] * n)
        cu.attributes["position"].data.foreach_set("vector", pts.astype(np.float32).ravel())
        r = cu.attributes.new("radius", "FLOAT", "POINT")
        r.data.foreach_set("value", np.tile(np.linspace(r0, r1, k), n).astype(np.float32) * self.S)
        cu.materials.append(mat)
        ob = bpy.data.objects.new(name, cu)
        bpy.context.scene.collection.objects.link(ob)
        self.rigid.append((ob, np.zeros(3)))
        return ob

    # -------------------------------------------------------------------------------------------- per frame
    def set_highlight(self, keys, weights=None, k=1.0):
        a = {}
        for lay in ("hl", "hs"):
            a[lay] = (np.zeros(self.nb), np.zeros(len(self.r2)), np.zeros(len(self.r2)))       # skin, clothes, shorts
        for i, key in enumerate(keys):
            w = 1.0 if weights is None else weights[i]
            t = a["hs" if w < 0.99 else "hl"]
            np.maximum(t[0], self.mus_body[key], out=t[0])
            np.maximum(t[1], self.mus[key], out=t[1])
            if key not in ("abs", "obliques"):           # (the belly ends at the waistband)
                np.maximum(t[2], self.mus[key] * self._bare, out=t[2])
        for j in (0, 1, 2):
            a["hs"][j][a["hl"][j] > 0.3] = 0
        for lay in ("hl", "hs"):
            b, s, q = a[lay]
            self.attr(self.obs["skin"], lay, b[self.bu] * k)
            for nm, gm in self.gar.items():
                self.attr(self.obs[nm], lay, gm.attr(q if nm == "bottom" else s) * k)

    def scale_highlight(self, k):
        """The effort of a frame, without touching the maps (a value node of every material)."""
        from . import mat6
        mat6.set_effort(k)

    def objects(self):
        return list(self.obs.values()) + [o for o, _ in self.rigid]

    def show(self, on=True):
        for o in self.objects():
            o.hide_render = not on

    def update(self, verts, D, Hp):
        from mathutils import Matrix
        rg = self.rig
        M = np.zeros((rg.nb, 3, 4))
        M[:, :, :3] = D
        M[:, :, 3] = Hp - np.einsum("bij,bj->bi", D, rg.H)
        ti = self.ti
        Mv = (self.W[ti] @ M.reshape(rg.nb, 12)).reshape(-1, 3, 4)
        suit = np.einsum("vij,vj->vi", Mv[:, :, :3], self.v[ti]) + Mv[:, :, 3]     # (the suit has no head vertices)
        hd = rg.bi("head")
        co = {"skin": (np.asarray(verts) + self.dv @ D[hd].T)[self.bu], "shoes": self._pose_shoes(D, Hp)}
        for k, gm in self.gar.items():
            co[k] = self._dress(k, suit, D, Hp)
        for k, p in co.items():
            me = self.obs[k].data
            me.vertices.foreach_set("co", p.astype(np.float32).ravel())
            me.update()
        hi = rg.bi("head")
        for o, c in self.rigid:
            X = np.eye(4)
            X[:3, :3] = D[hi]
            X[:3, 3] = Hp[hi] + D[hi] @ (c - rg.H[hi])
            o.matrix_world = Matrix(X.tolist())


def _tube(pts, r, n):
    """A closed thin tube along points: (vertices, triangles)."""
    v, f = [], []
    k = len(pts)
    for i, p in enumerate(pts):
        d = pts[min(i + 1, k - 1)] - pts[max(i - 1, 0)]
        d /= np.linalg.norm(d)
        u = np.cross(d, [0, 1, 0]); u /= np.linalg.norm(u)
        w = np.cross(d, u)
        for j in range(n):
            a = 2 * math.pi * j / n
            v.append(p + r * (math.cos(a) * u + math.sin(a) * w))
    for i in range(k - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            f += [(a, b, b + n), (a, b + n, a + n)]
    return np.array(v), np.array(f)


def _ball(c, r, seg=28, rings=16):
    v, f = [], []
    for i in range(rings + 1):
        la = -math.pi / 2 + math.pi * i / rings
        for k in range(seg):
            lo = 2 * math.pi * k / seg
            v.append([math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)])
    for i in range(rings):
        for k in range(seg):
            a, b = i * seg + k, i * seg + (k + 1) % seg
            f.append([a, b, b + seg, a + seg])
    return np.array(v) * r + c, np.array(f)
