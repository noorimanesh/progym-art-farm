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
        key = (e["kind"], repr(sorted((e.get("shape") or {}).items())))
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
            if e.get("kind") in BELLS and e.get("hand") == sd and e.get("M") is not None and "pivot" not in e:
                return e
        return None

    def loop_bells(self, poses, seq, front=False):
        it = [(i, sd, self.bell(p, sd)) for i, p in enumerate(poses) for sd in "LR"]
        it = [x for x in it if x[2] is not None]
        if not it:
            return 0.0
        V = {}
        at = lambda e: self.grain(e) @ np.asarray(e["M"], float)[:3, :3].T + np.asarray(e["M"], float)[:3, 3]
        # an arm that crosses the body keeps its way across it and only goes further out in front
        ts = [math.radians(d) for d in ((80, 95, 110) if front else (0, 25, 50, 75, 100, 130, 180, -25, -50, -90))]
        cost, hit = np.zeros(len(ts)), 0.0
        few = it[:: max(1, len(it) // 24)]
        for i, sd, e in few:                             # the way that costs least over the whole loop, the same for both arms
            V.setdefault(i, self.surface(poses[i]))
            Q = at(e)
            for j, t in enumerate(ts):
                a, o, k, n, J = self.ways(poses[i], sd, Q, t)
                x = 0.4 if k < 0.35 else self.apart(V[i], Q, a, o) * max(1.0, 0.3 / max(n, 0.05))
                cost[j] += x * x + 0.02 * x
        t = ts[int(np.argmin(cost))]
        ang, info = {"L": np.zeros(len(poses)), "R": np.zeros(len(poses))}, {}
        for i, sd, e in it:
            V.setdefault(i, self.surface(poses[i]))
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

    def loop(self, poses, seq, front=False):
        """poses: the unique poses of an exercise; seq: their order in the video.  The largest move in millimetres."""
        return max(self.loop_bar(poses, seq), self.loop_bells(poses, seq, front))
