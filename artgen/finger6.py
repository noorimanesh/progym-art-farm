"""6.0: fingers that lie on the body lie on it.  A hand on the hip or on the thigh keeps its place, but fingers that would sink into the shirt, the
trousers or the skin are stretched until they lie on the cloth, and the hand is tipped up a little at the wrist when straight fingers are not enough.
The angles are worked out for the whole loop and smoothed, so nothing jumps.  Hands that hold something and hands that are nowhere near the body are
left alone."""
import math

import numpy as np
from scipy.spatial import cKDTree

from .clear6 import _back
from .rig import rot

REACH = 0.045                                   # a hand further from the body than this is not looked at
DEEP = 0.0025                                   # so far a finger may press into the cloth
JOINT = (62.0, 150.0, 208.0)                    # degrees at the three joints for a curl of 1 (as in Rig._curl)
THUMB = (25.0, 55.0, 90.0)
LEAST, TLEAST = -0.13, -1.3
TIPS = (0.0, 6.0, 12.0, 18.0, 24.0, 30.0)


class Fingers:
    def __init__(self, clear):
        from .rest6 import Rest
        self.cl, self.rg, self.rest = clear, clear.rg, Rest(clear)
        rg = self.rg
        dom = np.asarray(rg.W.argmax(1)).ravel()
        self.seg, self.hand, self.low = {}, {}, {}
        for sd in "LR":
            for f in range(1, 6):
                self.seg[sd, f] = [(rg.bi(f"finger{f}-{j}.{sd}"), np.where(dom == rg.bi(f"finger{f}-{j}.{sd}"))[0]) for j in (1, 2, 3)]
            self.hand[sd] = np.concatenate([i[::2] for f in range(1, 6) for _, i in self.seg[sd, f]])
            wr = rg.bi(f"wrist.{sd}")
            kn = rg.H[[rg.bi(f"finger{f}-1.{sd}") for f in (2, 3, 4, 5)]].mean(0)
            palm = [i for i, n in enumerate(rg.names) if n.startswith(("wrist", "metacarpal")) and n.endswith("." + sd)]
            v = rg.verts[:len(dom)]
            far = float(np.linalg.norm(kn - rg.H[wr]))
            self.low[sd] = np.where(np.isin(dom, palm) & (np.linalg.norm(v - rg.H[wr], axis=1) > 0.55 * far))[0][::2]      # the knuckles
        arms = [i for i, n in enumerate(rg.names) if n.startswith(("upperarm", "lowerarm", "wrist", "metacarpal", "finger", "head", "neck", "jaw"))]
        self.core = np.where(np.asarray(rg.W[:, arms].sum(1)).ravel() < 0.2)[0][::3]

    def free(self, p, sd):
        """This hand holds nothing."""
        w = p.Hp[self.rg.bi(f"finger3-1.{sd}")]
        for e in p.equip:
            if e.get("hand") in (sd, "C"):
                return False
            if e["kind"] == "_seg":
                if min([np.linalg.norm(np.asarray(e[k], float) - w) for k in ("p0", "p1") if e.get(k) is not None] or [9.0]) < 0.10:
                    return False
            elif e.get("M") is not None and e.get("dyn") and np.linalg.norm(np.asarray(e["M"], float)[:3, 3] - w) < 0.22:
                return False
        return True

    @staticmethod
    def depth(S, q):
        V, N, T = S
        d, j = T.query(q, k=6)
        g = np.median(np.einsum("vki,vki->vk", q[:, None] - V[j], N[j]), 1)
        return np.where(d[:, 0] < 0.05, -g, -1.0)

    # ------------------------------------------------------------------------------------ one hand put together
    def frame(self, sd, Rh):
        F = Rh @ self.rg.hand_rest[sd]["F"]
        return F[:, 0], np.cross(F[:, 0], F[:, 2])

    def bones(self, sd, f, c, Rh, Hw):
        """[(bone, D, Hp)] of one finger for a curl of c on a hand Rh whose wrist is at Hw."""
        rg, (y, k) = self.rg, self.frame(sd, Rh)
        out, wr, prev = [], rg.bi(f"wrist.{sd}"), None
        s = 1.0 if sd == "R" else -1.0
        for j, (b, _) in enumerate(self.seg[sd, f]):
            D = rot(k, JOINT[j] * c) @ Rh if f > 1 else rot(y, -s * THUMB[j] * c * 0.6) @ rot(k, THUMB[j] * c * 0.5) @ Rh
            if prev is None:
                H = Hw + Rh @ (rg.H[b] - rg.H[wr])
            else:
                H = prev[2] + prev[1] @ (rg.H[b] - rg.H[prev[0]])
            prev = (b, D, H)
            out.append(prev)
        return out

    def points(self, sd, f, B):
        rg = self.rg
        return np.concatenate([H + (rg.verts[i[::2]] - rg.H[b]) @ D.T for (b, D, H), (_, i) in zip(B, self.seg[sd, f])])

    def now(self, p, sd):
        """The curl of each finger as it is, and how well one number describes it."""
        rg, wr = self.rg, self.rg.bi(f"wrist.{sd}")
        Rh = p.D[wr]
        y, k = self.frame(sd, Rh)
        out = {}
        for f in range(1, 6):
            b = self.seg[sd, f][1][0]
            R = p.D[b] @ Rh.T
            if f > 1:
                a = math.degrees(math.atan2(0.5 * float((R[2, 1] - R[1, 2]) * k[0] + (R[0, 2] - R[2, 0]) * k[1] + (R[1, 0] - R[0, 1]) * k[2]), 0.5 * (float(np.trace(R)) - 1)))
                c = a / JOINT[1]
            else:
                c = min(np.linspace(-1.3, 1.3, 53), key=lambda q: float(np.abs(rot(y, -(1.0 if sd == "R" else -1.0) * THUMB[1] * q * 0.6) @ rot(k, THUMB[1] * q * 0.5) - R).sum()))
            out[f] = float(c)
        return out

    def fit(self, S, p, sd):
        """(tip of the hand in degrees, {finger: curl}) with which this hand lies on the cloth, or None when it does so already."""
        rg, wr = self.rg, self.rg.bi(f"wrist.{sd}")
        v = np.asarray(p.verts)
        d0 = self.depth(S, v[self.hand[sd]]).max()
        dk = self.depth(S, v[self.low[sd]]).max()
        self.was = max(self.was, round(1000 * float(d0), 1))
        if max(d0, dk - 0.004) < DEEP + 0.0015:
            return None
        Hw, Rh0 = p.Hp[wr], p.D[wr]
        y, k = self.frame(sd, Rh0)
        cur, best = self.now(p, sd), None
        kn = Hw + 0.0
        K0 = (v[self.low[sd]] - kn)
        for a in TIPS:
            Rh = rot(k, -a) @ Rh0
            cost = 0.012 * a + 9.0 * max(0.0, 100 * (self.depth(S, kn + K0 @ rot(k, -a).T).max() - 0.006))
            curl = {}
            for f in range(1, 6):
                lo, st = (LEAST, 0.055) if f > 1 else (TLEAST, 0.2)
                c, got = cur[f], None
                while True:
                    dd = float(self.depth(S, self.points(sd, f, self.bones(sd, f, c, Rh, Hw))).max())
                    if got is None or dd < got[1] - 0.0004:
                        got = (c, dd)
                    if dd <= DEEP or c <= lo + 1e-6:
                        break
                    c = max(lo, c - st)
                curl[f] = got[0]
                cost += 100 * max(0.0, got[1] - DEEP) * (1.0 if f > 1 else 0.5) + 0.12 * (cur[f] - got[0])
            if best is None or cost < best[0] - 1e-9:
                best = (cost, a, curl)
            if cost < 0.012 * a + 0.35:
                break
        return best[1], best[2], cur

    # ------------------------------------------------------------------------------------ the whole loop
    def loop(self, poses, seq):
        """poses: the unique poses of an exercise; seq: their order in the video.  Returns the largest move of a finger in millimetres."""
        rg, m, seq, S, big = self.rg, len(poses), np.array(seq), {}, 0.0
        self.was = 0.0                                                                      # how deep the deepest finger was
        near = {}
        h = max(1, round(m / 14))
        ker = np.exp(-0.5 * (np.arange(-2 * h, 2 * h + 1) / (0.8 * h)) ** 2)
        ker /= ker.sum()

        def soft(x, wide):
            """x per picture -> per picture, widened to its largest (smallest) neighbour in time, then softened."""
            a = x[seq]
            a = wide([np.roll(a, j) for j in range(-h, h + 1)], axis=0)
            return _back(sum(w * np.roll(a, j) for w, j in zip(ker, range(-2 * h, 2 * h + 1))), seq, m)
        for sd in "LR":
            sol = {}
            for i, p in enumerate(poses):
                if not self.free(p, sd):
                    continue
                v = np.asarray(p.verts)
                if i not in near:
                    near[i] = cKDTree(v[self.core])
                if near[i].query(v[self.hand[sd]][::3], distance_upper_bound=REACH)[0].min() >= REACH:
                    continue
                if i not in S:
                    V, N = self.rest.surface(p)
                    S[i] = (V, N, cKDTree(V))
                x = self.fit(S[i], p, sd)
                if x is not None:
                    sol[i] = x
            if not sol:
                continue
            tip = soft(np.array([sol[i][0] if i in sol else 0.0 for i in range(m)]), np.max)
            cur = {i: sol[i][2] if i in sol else self.now(poses[i], sd) for i in range(m)}
            off = {f: soft(np.array([sol[i][1][f] - cur[i][f] if i in sol else 0.0 for i in range(m)]), np.min) for f in range(1, 6)}
            wr = rg.bi(f"wrist.{sd}")
            kids = [i for i, n in enumerate(rg.names) if n.startswith(("metacarpal", "wrist")) and n.endswith("." + sd)]
            for i, p in enumerate(poses):
                if tip[i] < 0.3 and all(abs(off[f][i]) < 0.006 for f in off):
                    continue
                D, Hp = p.D.copy(), p.Hp.copy()
                y, k = self.frame(sd, D[wr])
                R, Hw = rot(k, -tip[i]), Hp[wr].copy()
                for b in kids:
                    D[b] = R @ D[b]
                    Hp[b] = Hw + R @ (Hp[b] - Hw)
                for f in range(1, 6):
                    if abs(off[f][i]) < 0.006:                                    # this finger goes with the hand
                        for b, _ in self.seg[sd, f]:
                            D[b] = R @ D[b]
                            Hp[b] = Hw + R @ (Hp[b] - Hw)
                        continue
                    for b, d, q in self.bones(sd, f, cur[i][f] + off[f][i], D[wr], Hw):
                        D[b], Hp[b] = d, q
                old = np.asarray(p.verts)
                p.D, p.Hp = D, Hp
                p.verts = rg.skin(D, Hp)
                big = max(big, float(np.linalg.norm(np.asarray(p.verts)[self.hand[sd]] - old[self.hand[sd]], axis=1).max()))
        return round(big * 1000, 1)
