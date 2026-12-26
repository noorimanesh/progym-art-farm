"""6.0: nothing the hands hold cuts into the athlete.  Where a bar in both hands would lie inside the shorts, the shirt or
the legs, both arms turn a little about the shoulders until it lies on the cloth; a dumbbell or a kettlebell in one hand
turns with that arm the shortest way out.  The turns are worked out for the whole loop and smoothed, so nothing jumps."""
import math

import numpy as np

BARS = {"barbell": 0.0145, "ezbar": 0.0145, "pvc": 0.0135, "cable_bar": 0.0145, "smith_bar": 0.0145}
BELLS = ("dumbbell", "kettlebell")
ARM = ("upperarm", "lowerarm", "wrist", "metacarpal", "finger")
GAP = 0.002          # clear of the cloth by this much
MOST = 0.27          # a deeper cut is not a bar held against the body


def _soft(a, m):
    """A turn over the loop: a little early, a little late, then soft; m = how many unique poses the loop has."""
    h = max(1, round(m / 14))
    wide = np.max([np.roll(a, k) for k in range(-h, h + 1)], axis=0)
    ker = np.exp(-0.5 * (np.arange(-2 * h, 2 * h + 1) / (0.75 * h)) ** 2)
    return sum(w * np.roll(wide, k) for w, k in zip(ker / ker.sum(), range(-2 * h, 2 * h + 1)))


def _back(x, seq, n):
    """A value per video frame -> the mean per unique pose."""
    o, c = np.zeros(n), np.zeros(n)
    np.add.at(o, seq, x)
    np.add.at(c, seq, 1)
    return o / np.maximum(c, 1)


def held(e):
    """In the hands: hung on one or both of them, or a bar placed in the room that both hands are led to."""
    return e.get("hand") in ("L", "R", "C") or bool(e.get("kind") in BARS and e.get("dyn") and e.get("id") == "bar")


def _rot(axis, a):
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


class Clear:
    def __init__(self, ath):
        self.a, rg = ath, ath.rig
        self.rg = rg
        self.arm = {sd: [i for i, n in enumerate(rg.names) if n.startswith(ARM) and n.endswith("." + sd)] for sd in "LR"}
        cols = self.arm["L"] + self.arm["R"]
        w = ath.W[:, cols].sum(1)
        w = np.asarray(w).ravel()
        hd = [i for i, n in enumerate(rg.names) if n.startswith(("head", "neck", "jaw", "eye", "tongue"))]
        self.keep = {k: np.where(gm.attr(gm.S @ w[ath.ti]) < 0.25)[0] for k, gm in ath.gar.items() if k != "sock"}
        ws = np.asarray(rg.W[:, cols].sum(1)).ravel() + np.asarray(rg.W[:, hd].sum(1)).ravel()
        bu = np.zeros(len(rg.verts), bool)
        bu[ath.bu] = True
        self.skin = np.where((ws < 0.2) & bu[:len(ws)])[0]

    def surface(self, p):
        """Everything of the athlete a bar must not cut: shirt (without sleeves), shorts, legs."""
        a, rg = self.a, self.rg
        M = np.zeros((rg.nb, 3, 4))
        M[:, :, :3] = p.D
        M[:, :, 3] = p.Hp - np.einsum("bij,bj->bi", p.D, rg.H)
        Mv = (a.W[a.ti] @ M.reshape(rg.nb, 12)).reshape(-1, 3, 4)
        suit = np.einsum("vij,vj->vi", Mv[:, :, :3], a.v[a.ti]) + Mv[:, :, 3]
        return np.concatenate([a.gar[k].pose(suit)[i] for k, i in self.keep.items()] + [np.asarray(p.verts)[self.skin]])

    def frame(self, p, e):
        """(bar's axis, where it is pushed to, middle of the shoulders, distance of the bar from them)"""
        M = np.asarray(e["M"], float)
        ax = M[:3, 0] / np.linalg.norm(M[:3, 0])
        if ax[0] < 0:
            ax = -ax
        sh = 0.5 * (p.Hp[self.rg.bi("upperarm01.L")] + p.Hp[self.rg.bi("upperarm01.R")])
        d = M[:3, 3] - sh
        d = d - ax * (d @ ax)
        n = float(np.linalg.norm(d))
        w = d / max(n, 1e-6)
        return ax, np.cross(ax, w), w, sh, n

    def near(self, p, e, V=None):
        """The clothes across the bar: their places along the way the bar can go (0 = the bar's middle)."""
        r = BARS[e["kind"]]
        ax, u, w, sh, n = self.frame(p, e)
        S = self.a.S
        if n < 0.2 * S:
            return None
        V = self.surface(p) if V is None else V
        q = V - np.asarray(e["M"], float)[:3, 3]
        be = q @ u
        m = (np.abs(q @ ax) < 0.33 * S) & (np.abs(q @ w) < r + 0.012) & (np.abs(be) < 0.34)
        return be[m] if m.sum() >= 6 else None

    def cut(self, p, e, side=None, V=None):
        """How far the bar has to move to lie on the clothes (side 1 = to the front, -1 = to the back)."""
        be = self.near(p, e, V)
        if be is None:
            return 0.0
        if side is None:
            side = 1.0 if be.mean() < 0 else -1.0
        need = float((be * side).max()) + BARS[e["kind"]] + GAP
        k = np.clip((self.frame(p, e)[4] / self.a.S - 0.2) / 0.12, 0, 1)
        return min(max(need, 0.0), MOST) * float(k * k * (3 - 2 * k))

    # -------------------------------------------------------------------------------------------- the whole loop
    def bars(self, p):
        return [e for e in p.equip if e.get("kind") in BARS and e.get("hand") not in ("L", "R") and held(e)
                and e.get("M") is not None and "pivot" not in e]

    def turn(self, p, e, a, ax, sh):
        """Both arms and what they hold turned by a (radians) about the line through the shoulders along the bar."""
        rg = self.rg
        R = _rot(ax, a)
        go = lambda x: sh + (np.asarray(x, float) - sh) @ R.T
        old = np.asarray(e["M"], float)[:3, 3]
        D, Hp = p.D.copy(), p.Hp.copy()
        for i in self.arm["L"] + self.arm["R"]:
            D[i] = R @ D[i]
            Hp[i] = go(Hp[i])
        eq = []
        for x in p.equip:
            if x["kind"] == "_seg":
                y = dict(x)
                for k in ("p0", "p1"):
                    q = np.asarray(x[k], float)
                    if np.linalg.norm((q - old) - ((q - old) @ ax) * ax) < 0.07 and abs((q - old) @ ax) < 0.45:
                        y[k] = go(q)            # a cable or band that ends at the bar
                eq.append(y)
            elif held(x) and x.get("M") is not None and "pivot" not in x:
                M = np.asarray(x["M"], float).copy()
                M[:3, :3] = R @ M[:3, :3]
                M[:3, 3] = go(M[:3, 3])
                eq.append(dict(x, M=M))
            else:
                eq.append(x)
        p.D, p.Hp, p.equip = D, Hp, eq
        p.verts = rg.skin(D, Hp)

    def loop_bar(self, poses, seq):
        """poses: the unique poses of an exercise; seq: their order in the video.  Returns the largest move in millimetres."""
        if not any(self.bars(p) for p in poses):
            return 0.0
        fr, side, lift = {}, 0.0, 0.0
        for i, p in enumerate(poses):
            b = self.bars(p)
            if b:
                be = self.near(p, b[0])
                fr[i] = self.frame(p, b[0]) + (be,)
                if be is not None:                      # in front of the body or behind it: over the whole loop
                    side -= float(np.clip(be.mean(), -0.1, 0.1))
                    if b[0].get("hand") != "C":         # a bar pulled up from the floor always passes in front of the legs
                        lift += float(fr[i][1] @ (p.D[self.rg.bi("root")] @ np.array([0.0, 1.0, 0.0])))
        side = (1.0 if side >= 0 else -1.0) if abs(lift) < 1e-6 else (1.0 if lift > 0 else -1.0)
        ang = np.array([self.cut(p, self.bars(p)[0], side) / max(fr[i][4], 0.2) if i in fr else 0.0 for i, p in enumerate(poses)])
        if ang.max() < 0.004:
            return 0.0
        seq = np.array(seq)
        out = _back(_soft(ang[seq], len(poses)), seq, len(poses))
        big = 0.0
        for i, p in enumerate(poses):
            if i in fr:                                  # over the shoulders the same turn would bring the bar back into the face
                ax_ = np.asarray(p.D[self.rg.bi("spine01")], float)[:, 2]
                up = (float((np.asarray(self.bars(p)[0]["M"], float)[:3, 3] - fr[i][3]) @ ax_) - 0.05) / 0.08
                up = min(1.0, max(0.0, up))
                out[i] *= 1.0 - up * up * (3 - 2 * up)
            if i in fr and out[i] > 1e-4:
                ax, _, _, sh, d, _ = fr[i]
                self.turn(p, self.bars(p)[0], side * out[i], ax, sh)
                big = max(big, out[i] * d)
        return round(big * 1000, 1)

    # -------------------------------------------------------------------------------------------- one bell in one hand
    def grain(self, e, n=600):
        """Points spread over the surface of a dumbbell or kettlebell, in its own frame (the same ones every time)."""
        from .render import equip_mesh
        if not hasattr(self, "_gr"):
            self._gr = {}
        key = (e["kind"], n, repr(sorted((e.get("shape") or {}).items())))
        if key not in self._gr:
            m = equip_mesh(dict(e, M=np.eye(4)))
            V = np.asarray(m[0], float)
            T = np.array([(f[0], f[i], f[i + 1]) for f in m[1] for i in range(1, len(f) - 1)])
            A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
            ar = np.linalg.norm(np.cross(B - A, C - A), axis=1)
            rng = np.random.default_rng(5)
            i = rng.choice(len(T), n, p=ar / ar.sum())
            u, v = rng.random((2, n))
            f = u + v > 1
            u[f], v[f] = 1 - u[f], 1 - v[f]
            self._gr[key] = A[i] + u[:, None] * (B[i] - A[i]) + v[:, None] * (C[i] - A[i])
        return self._gr[key]

    @staticmethod
    def apart(V, Q, a, phi, bw=0.016):
        """How far Q has to move along phi to come out of V (both as points; compared cell by cell across phi)."""
        b = np.cross(a, phi)
        c0 = Q.mean(0)
        q, v = Q - c0, V - c0
        v = v[(np.abs(v @ phi) < 0.32) & (np.abs(v @ a) < 0.3) & (np.abs(v @ b) < 0.3)]
        if len(v) < 5:
            return 0.0
        key = lambda x: (np.floor((x @ a) / bw).astype(int) + 40) * 100 + np.floor((x @ b) / bw).astype(int) + 50
        kq, kv, N, big = key(q), key(v), 10000, 9.0
        qmin, qmax = np.full(N, big), np.full(N, -big)
        vmin, vmax = np.full(N, big), np.full(N, -big)
        np.minimum.at(qmin, kq, q @ phi)
        np.maximum.at(qmax, kq, q @ phi)
        np.minimum.at(vmin, kv, v @ phi)
        np.maximum.at(vmax, kv, v @ phi)
        m = (qmin < big) & (vmax > -big) & (vmin < qmax) & (vmax > qmin)
        return float((vmax - qmin)[m].max()) if m.any() else 0.0

    def ways(self, p, sd, Q, t):
        """The way out number t (radians from straight outward, over the front) for the arm of this side."""
        rg = self.rg
        j = rg.bi("upperarm01." + sd)
        d = Q.mean(0) - p.Hp[j]
        n = float(np.linalg.norm(d))
        a = d / max(n, 1e-6)
        R = p.D[rg.bi("spine01")]
        o = R @ np.array([1.0 if sd == "R" else -1.0, 0, 0]) * math.cos(t) + R @ np.array([0, 1.0, 0]) * math.sin(t)
        o = o - a * (o @ a)
        k = float(np.linalg.norm(o))
        return a, o / max(k, 1e-6), k, n, p.Hp[j]

    def swing(self, p, sd, e, a, ax, J):
        """One arm and what it holds turned by a (radians) about its shoulder."""
        R = _rot(ax, a)
        go = lambda x: J + (np.asarray(x, float) - J) @ R.T
        old = np.asarray(e["M"], float)[:3, 3]
        D, Hp = p.D.copy(), p.Hp.copy()
        for i in self.arm[sd]:
            D[i] = R @ D[i]
            Hp[i] = go(Hp[i])
        eq = []
        for x in p.equip:
            if x["kind"] == "_seg":
                y = dict(x)
                for k in ("p0", "p1"):
                    if np.linalg.norm(np.asarray(x[k], float) - old) < 0.09:
                        y[k] = go(x[k])
                eq.append(y)
            elif x.get("hand") == sd and x.get("M") is not None and "pivot" not in x:
                M = np.asarray(x["M"], float).copy()
                M[:3, :3] = R @ M[:3, :3]
                M[:3, 3] = go(M[:3, 3])
                eq.append(dict(x, M=M))
            else:
                eq.append(x)
        p.D, p.Hp, p.equip = D, Hp, eq
        p.verts = self.rg.skin(D, Hp)

    def bell(self, p, sd):
        for e in p.equip:
            if e.get("kind") in BELLS and e.get("hand") == sd and e.get("M") is not None and "pivot" not in e and not e.get("keep"):      # (keep: its way is drawn round the legs)
                return e
        return None

    def loop_bells(self, poses, seq, front=False):
        it = [(i, sd, self.bell(p, sd)) for i, p in enumerate(poses) for sd in "LR"]
        it = [x for x in it if x[2] is not None]
        if not it:
            return 0.0
        V = {}
        at = lambda e: self.grain(e) @ np.asarray(e["M"], float)[:3, :3].T + np.asarray(e["M"], float)[:3, 3]
        pads = lambda p: np.concatenate([self.surface(p)] + [self.grain(e, 15000) @ np.asarray(e["M"], float)[:3, :3].T + np.asarray(e["M"], float)[:3, 3]
                                                             for e in p.equip if e.get("kind") == "bench" and e.get("M") is not None])        # the athlete and the bench he is on
        # an arm that crosses the body keeps its way across it and only goes further out in front
        ts = [math.radians(d) for d in ((80, 95, 110) if front else (0, 25, 50, 75, 100, 130, 180, -25, -50, -90))]
        cost, hit = np.zeros(len(ts)), 0.0
        few = it[:: max(1, len(it) // 24)]
        for i, sd, e in few:                             # the way that costs least over the whole loop, the same for both arms
            if i not in V:
                V[i] = pads(poses[i])
            Q = at(e)
            for j, t in enumerate(ts):
                a, o, k, n, J = self.ways(poses[i], sd, Q, t)
                x = 0.4 if k < 0.35 else self.apart(V[i], Q, a, o) * max(1.0, 0.3 / max(n, 0.05))
                cost[j] += x * x + 0.02 * x
        t = ts[int(np.argmin(cost))]
        ang, info = {"L": np.zeros(len(poses)), "R": np.zeros(len(poses))}, {}
        for i, sd, e in it:
            if i not in V:
                V[i] = pads(poses[i])
            Q = at(e)
            a, o, k, n, J = self.ways(poses[i], sd, Q, t)
            x = self.apart(V[i], Q, a, o)
            info[(i, sd)] = (e, np.cross(a, o), J, n)
            if x > 0.006 and n > 0.12 and k > 0.35:
                x = min(x + 0.003, 0.22)
                ang[sd][i] = min(math.asin(min(1.0, x / max(n, 0.16))), 0.75)
        seq = np.array(seq)
        big = 0.0
        for sd in "LR":
            if ang[sd].max() < 0.012:
                continue
            out = _back(_soft(ang[sd][seq], len(poses)), seq, len(poses))
            for i, p in enumerate(poses):
                if (i, sd) in info and out[i] > 1e-4:
                    e, ax, J, n = info[(i, sd)]
                    self.swing(p, sd, self.bell(p, sd), float(out[i]), ax / np.linalg.norm(ax), J)
                    big = max(big, float(out[i]) * n)
        return round(big * 1000, 1)

    # -------------------------------------------------------------------------------------------- two bells, one in each hand
    def loop_pair(self, poses, seq):
        """Two bells that would run into each other: both arms open a little about the shoulders until the bells just touch."""
        at = lambda e: self.grain(e) @ np.asarray(e["M"], float)[:3, :3].T + np.asarray(e["M"], float)[:3, 3]
        ang = {sd: np.zeros(len(poses)) for sd in "LR"}
        for i, p in enumerate(poses):
            e = {sd: self.bell(p, sd) for sd in "LR"}
            if e["L"] is None or e["R"] is None:
                return 0.0
            J = {sd: p.Hp[self.rg.bi("upperarm01." + sd)] for sd in "LR"}
            o = (J["R"] - J["L"]) / np.linalg.norm(J["R"] - J["L"])
            Q = {sd: at(e[sd]) for sd in "LR"}
            up = np.array([0.0, 0.0, 1.0]) if abs(o[2]) < 0.8 else np.array([0.0, 1.0, 0.0])
            a = np.cross(o, up)
            x = self.apart(Q["L"], Q["R"], a / np.linalg.norm(a), o)
            if x < 0.006:
                continue
            for sd in "LR":
                d = np.asarray(e[sd]["M"], float)[:3, 3] - J[sd]
                n = float(np.linalg.norm(d))
                k = math.sqrt(max(0.0, 1.0 - float(d @ o / max(n, 1e-6)) ** 2))
                if n > 0.12 and k > 0.35:
                    ang[sd][i] = min(math.asin(min(1.0, (0.5 * x + 0.002) / max(n * k, 0.16))), 0.5)
        big, seq = 0.0, np.array(seq)
        for sd in "LR":
            if ang[sd].max() < 0.008:
                continue
            out = _back(_soft(ang[sd][seq], len(poses)), seq, len(poses))
            for i, p in enumerate(poses):
                if out[i] > 1e-4:
                    e, J = self.bell(p, sd), p.Hp[self.rg.bi("upperarm01." + sd)].copy()
                    o = p.Hp[self.rg.bi("upperarm01.R")] - p.Hp[self.rg.bi("upperarm01.L")]
                    d = np.asarray(e["M"], float)[:3, 3] - J
                    ax = np.cross(d, o if sd == "R" else -o)
                    self.swing(p, sd, e, float(out[i]), ax / np.linalg.norm(ax), J)
                    big = max(big, float(out[i]) * float(np.linalg.norm(d)))
        return round(big * 1000, 1)

    def loop(self, poses, seq, front=False):
        """poses: the unique poses of an exercise; seq: their order in the video.  The largest move in millimetres."""
        return max(self.loop_bar(poses, seq), self.loop_bells(poses, seq, front), self.loop_pair(poses, seq))


# ------------------------------------------------------------------------------------------------ bands, straps, ropes and cables
SOFT = ("band", "strap", "rope", "ropew", "darksteel")


class Taut:
    """A band or a cable that would run through the athlete lies on him instead: the straight line is pulled tight over the
    shirt, the trousers and the skin.  The ends stay where they are."""

    def __init__(self, clear):
        self.c = clear
        a, rg = clear.a, clear.rg
        self.parts = [k for k in clear.keep]
        f = np.asarray(rg.faces)
        f = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]]) if f.shape[1] == 4 else f
        cols = clear.arm["L"] + clear.arm["R"]
        wa = np.asarray(rg.W[:, cols].sum(1)).ravel()
        bu = np.zeros(len(rg.verts), bool)
        bu[a.bu] = True
        ok = (wa < 0.2) & bu[:len(wa)]
        self.sf = f[ok[f].all(1)]
        self.sv = np.unique(self.sf)

    def surface(self, p):
        from .look6 import tri_normals
        c, a, rg = self.c, self.c.a, self.c.rg
        M = np.zeros((rg.nb, 3, 4))
        M[:, :, :3] = p.D
        M[:, :, 3] = p.Hp - np.einsum("bij,bj->bi", p.D, rg.H)
        Mv = (a.W[a.ti] @ M.reshape(rg.nb, 12)).reshape(-1, 3, 4)
        suit = np.einsum("vij,vj->vi", Mv[:, :, :3], a.v[a.ti]) + Mv[:, :, 3]
        P, N = [], []
        for k in self.parts:
            gm = a.gar[k]
            v = gm.pose(suit)
            n = tri_normals(v[:gm.nv], gm.tris)
            i = c.keep[k]
            i = i[i < gm.nv]
            P.append(v[i])
            N.append(n[i])
        v = np.asarray(p.verts)
        n = tri_normals(v, self.sf)
        P.append(v[self.sv])
        N.append(n[self.sv])
        return np.concatenate(P), np.concatenate(N)

    @staticmethod
    def _out(tree, V, N, Q, m):
        """How far each point has to come out of the body, and which way."""
        d, i = tree.query(Q, k=4)
        n = N[i].mean(1)
        n /= np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
        s = np.einsum("ij,ij->i", Q - V[i].mean(1), n)
        near = d[:, 0] < 0.16
        return np.where(near, np.maximum(0.0, m - s), 0.0), n

    def _over(self, V, p, q, m, most=0.045):
        """A point of a belt, moved out from the middle of the body until it lies m over everything that is worn there."""
        if m is None:
            return q
        i = self.c.rg.bi("root")
        C, ax = np.asarray(p.Hp[i], float), np.asarray(p.D[i], float) @ np.array([0.0, 0.0, 1.0])
        d = q - C
        h = float(d @ ax)
        d = d - ax * h
        l = max(float(np.linalg.norm(d)), 1e-6)
        d = d / l
        R = V - C
        z = R @ ax
        R = R - np.outer(z, ax)
        n = np.linalg.norm(R, axis=1)
        near = (np.abs(z - h) < 0.028) & (R @ d > 0.984 * n) & (n < l + most)
        return q + d * max(0.0, min(most, float(n[near].max()) + m - l)) if near.any() else q

    def tight(self, e, tree, V, N, start):
        a, b = np.asarray(e["p0"], float), np.asarray(e["p1"], float)
        ln = float(np.linalg.norm(b - a))
        n = int(np.clip(round(ln / 0.018), 8, 90))
        u = np.linspace(0, 1, n + 2)[:, None]
        L = a + (b - a) * u
        free = 0.045 if ln > 0.3 else 0.012             # the fist, the foot or the post at the ends
        mid = np.where((np.arange(n + 2) > 0) & (np.arange(n + 2) < n + 1) & (np.minimum(u[:, 0], 1 - u[:, 0]) * ln > free))[0]
        if not len(mid):
            return None, None
        m = float(e["r"]) + 0.0025
        push, _ = self._out(tree, V, N, L[mid], m)
        side = e.get("side")
        if push.max() < 0.007 + m and start is None and side is None:
            return None, None
        Q = L.copy()
        if side is not None:                            # laid over the body from this side: from its far surface back to the line
            t = np.linspace(0.0, 1.0, 70)[:, None, None] * np.asarray(side, float)
            P = L[mid][None] + t
            x, _ = self._out(tree, V, N, P.reshape(-1, 3), m)
            hit = x.reshape(len(t), len(mid)) > 0
            far = np.where(hit.any(0), len(t) - 1 - hit[::-1].argmax(0), 0)
            Q[mid] += t[far, 0]
        elif start is not None:
            Q += np.stack([np.interp(u[:, 0], np.linspace(0, 1, len(start)), start[:, k]) for k in range(3)], 1)
        for it in range(140):
            Q[1:-1] += 0.5 * (0.5 * (Q[:-2] + Q[2:]) - Q[1:-1]) * 0.98
            x, w = self._out(tree, V, N, Q[mid], m)
            Q[mid] += w * np.minimum(x, 0.02)[:, None]
        # what does not touch the body runs straight: a corner stays only where the straight line would cut into the body
        x, w = self._out(tree, V, N, Q[mid], m + 0.0015)
        on = [0] + [int(k) for k, v in zip(mid, x) if v > 0] + [n + 1]
        for _ in range(6):
            gone = False
            j = 1
            while j < len(on) - 1:
                i0, i1 = on[j - 1], on[j + 1]
                t = np.arange(i0 + 1, i1)
                z = np.linalg.norm(np.diff(Q[i0:i1 + 1], axis=0), axis=1)
                z = np.concatenate([[0], np.cumsum(z)])
                c = Q[i0] + (Q[i1] - Q[i0]) * (z[t - i0] / max(z[-1], 1e-9))[:, None]
                if self._out(tree, V, N, c, m - 0.0012)[0].max() <= 0:
                    on.pop(j)
                    gone = True
                else:
                    j += 1
            if not gone:
                break
        for i0, i1 in zip(on[:-1], on[1:]):
            if i1 > i0 + 1:
                z = np.linalg.norm(np.diff(Q[i0:i1 + 1], axis=0), axis=1)
                z = np.concatenate([[0], np.cumsum(z)])
                Q[i0 + 1:i1] = Q[i0] + (Q[i1] - Q[i0]) * (z[1:-1] / max(z[-1], 1e-9))[:, None]
        off = Q - L
        if np.abs(off).max() < 0.004:
            return None, None
        return Q, off

    @staticmethod
    def few(Q, tol=0.0012):
        """The corners that matter of a many-cornered line."""
        keep = [0, len(Q) - 1]
        todo = [(0, len(Q) - 1)]
        while todo:
            i, j = todo.pop()
            if j <= i + 1:
                continue
            d = Q[j] - Q[i]
            l = max(float(np.linalg.norm(d)), 1e-9)
            h = np.linalg.norm(np.cross(Q[i + 1:j] - Q[i], d / l), axis=1)
            k = int(np.argmax(h))
            if h[k] > tol:
                k += i + 1
                keep.append(k)
                todo += [(i, k), (k, j)]
        return Q[sorted(keep)]

    def loop(self, poses):
        """Returns the largest way a line was moved, in millimetres."""
        from scipy.spatial import cKDTree
        want = lambda e: e["kind"] == "_seg" and e.get("mat") in SOFT and float(e["r"]) <= 0.0142 and not e.get("stiff") and \
            float(np.linalg.norm(np.asarray(e["p1"], float) - np.asarray(e["p0"], float))) > (0.09 if e["id"].startswith("mb") else 0.18)
        if not any(want(e) or e.get("lay") for p in poses for e in p.equip):
            return 0.0
        last, big = {}, 0.0
        for p in poses:
            V, N = self.surface(p)
            tree = cKDTree(V)
            out = []
            for e in p.equip:
                if e.get("lay"):                                  # a piece of a belt: its ends ("p0": only this one) come out to the cloth
                    q = [self._over(V, p, np.asarray(e[k], float), (0.35 * float(e["r"]) if e["lay"] is True else 0.005) if k == "p0" or e["lay"] is True else None) for k in ("p0", "p1")]
                    out.append(dict(e, p0=q[0], p1=q[1]))
                    continue
                if not want(e):
                    out.append(e)
                    continue
                Q, off = self.tight(e, tree, V, N, last.get(e["id"]))
                if Q is None:
                    last.pop(e["id"], None)
                    out.append(e)
                    continue
                last[e["id"]] = off
                big = max(big, float(np.linalg.norm(off, axis=1).max()))
                q = self.few(Q)
                out += [dict(e, id=f"{e['id']}~{k}", p0=q[k], p1=q[k + 1]) for k in range(len(q) - 1)]
            p.equip = out
        return round(big * 1000, 1)
