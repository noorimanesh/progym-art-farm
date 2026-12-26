"""6.0: a hand that rests on the body lies on it.  Poses are solved with bones, and a hand that is told to go to the thigh or
to the hip ends inside the leg or under the shirt.  For the moves in HANDS the palm is laid on the clothes (or the skin):
it faces the surface, the fingers follow it, and the elbow turns a little about the line from the shoulder to the wrist when
the forearm would run through the body.  Everything is worked out for the whole loop and smoothed, so nothing jumps."""
import math

import numpy as np
from scipy.spatial import cKDTree

from .clear6 import _back, _rot
from .look6 import tri_normals
from .rig import slerp_rot

# key -> which hands.  Only hands that hold nothing and carry no weight.
HANDS = {
    "one-arm-seated-cable-row": "L", "seated-hamstring-stretch": "LR", "side-lying-groin-stretch": "R", "kneeling-hip-flexor-stretch": "LR",
    "curtsy-lunge": "LR", "dumbbell-side-bend": "L", "cross-body-shoulder-stretch": "L", "standing-hip-circles": "LR",
    "leg-swings": "LR", "sissy-squat": "L", "single-arm-push-up": "L", "couch-stretch": "LR",
        "seated-forward-bend": "LR", "kneeling-hamstring-stretch": "LR", "knee-across-the-body-stretch": "L",
    "windmill": "L", "kettlebell-windmill": "L", "dowel-windmill": "L", "foam-roll-hip-abductors": "L", "seated-figure-four": "LR", "single-leg-straight-forward-bend": "LR",
    "one-arm-lat-pulldown": "L", "single-arm-landmine-row": "L", "seated-spinal-twist": "L", "seated-back-extension": "LR", "standing-side-leg-raise": "LR",
    "bodyweight-lunge": "LR", "reverse-lunge": "LR", "pulse-lunge": "LR", "balance-trainer-alternating-lunge": "LR", "balance-trainer-hesitation-lunge": "LR", "balance-trainer-curtsy-lunge": "LR",
    "suspension-lunge": "LR", "suspension-pulse-lunge": "LR", "lunge-to-lateral-reach": "R", "cable-knee-drive": "L", "banded-leg-drive": "L", "mini-band-standing-hip-flexion": "L",
    "mini-band-alternating-leg-raise": "LR", "bulgarian-split-jump": "R",
    "split-squat": "R", "suspension-split-squat": "R", 
    "shin-box-hip-flexor": "R", "lunge-with-ankle-grab": "L", "lateral-step-up-with-knee-drive": "R",
}
LIFT = 0.007            # the palm's distance from the cloth


def _u(v):
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _ss(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _chain(seq, m):
    """The pictures of a loop in the order in which they follow each other, each once; True when the last meets the first."""
    nb = {i: [] for i in range(m)}
    s = [int(i) for i in seq]
    for a, b in zip(s, s[1:] + s[:1]):
        if a != b and b not in nb[a]:
            nb[a].append(b)
            nb[b].append(a)
    if any(len(v) > 2 for v in nb.values()):
        return list(range(m)), False
    ends = [i for i in nb if len(nb[i]) == 1]
    at, out, seen = (ends[0] if ends else 0), [], set()
    while at is not None:
        out.append(at)
        seen.add(at)
        at = next((j for j in nb[at] if j not in seen), None)
    out += [i for i in range(m) if i not in seen]
    return out, not ends


def _track(C, G, lam, cyc):
    """One value of G per picture: as cheap as possible (C: pictures x values) without swinging from one side to the other
    (lam: the price of one step of G between two pictures); a cycle ends where it began."""
    m, n = C.shape
    G = np.asarray(G, float)
    step = lam * np.abs(G[:, None] - G[None])
    best, way = np.inf, np.zeros(m, int)
    for first in (range(n) if cyc and m > 2 else (None,)):
        a = C[0].copy()
        if first is not None:
            a = np.where(np.arange(n) == first, a, np.inf)
        back = np.zeros((m, n), int)
        for i in range(1, m):
            q = a[:, None] + step
            back[i] = np.argmin(q, axis=0)
            a = q[back[i], np.arange(n)] + C[i]
        if first is not None:
            a = a + step[:, first]
        j = int(np.argmin(a))
        if a[j] < best - 1e-12:
            best = float(a[j])
            w = np.zeros(m, int)
            w[-1] = j
            for i in range(m - 1, 0, -1):
                w[i - 1] = back[i][w[i]]
            way = w
    return G[way]


class Rest:
    def __init__(self, clear):
        self.cl, self.a, rg = clear, clear.a, clear.rg
        self.rg = rg
        f = np.asarray(rg.faces)
        self.tris = np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]]) if f.shape[1] == 4 else f
        self.chain = {sd: [i for i in clear.arm[sd]] for sd in "LR"}
        self.fore = {}
        for sd in "LR":
            cols = [i for i, n in enumerate(rg.names) if n.startswith(("lowerarm", "wrist", "metacarpal", "finger")) and n.endswith("." + sd)]
            self.fore[sd] = np.where(np.asarray(rg.W[:, cols].sum(1)).ravel() > 0.5)[0][::4]
            cols = [i for i, n in enumerate(rg.names) if n.startswith("lowerarm") and n.endswith("." + sd)]
            w = np.asarray(rg.W[:, cols].sum(1)).ravel()
            setattr(self, "low" + sd, np.where(w > 0.6)[0][::3])
            cols = [i for i, n in enumerate(rg.names) if n.startswith(("wrist", "metacarpal", "finger")) and n.endswith("." + sd)]
            setattr(self, "hand" + sd, np.where(np.asarray(rg.W[:, cols].sum(1)).ravel() > 0.7)[0][::4])

    # -------------------------------------------------------------------------------------------- the clothed body
    def surface(self, p):
        """Points and outward normals of the shirt (without sleeves), the shorts and the bare skin of legs."""
        a, rg = self.a, self.rg
        M = np.zeros((rg.nb, 3, 4))
        M[:, :, :3] = p.D
        M[:, :, 3] = p.Hp - np.einsum("bij,bj->bi", p.D, rg.H)
        Mv = (a.W[a.ti] @ M.reshape(rg.nb, 12)).reshape(-1, 3, 4)
        suit = np.einsum("vij,vj->vi", Mv[:, :, :3], a.v[a.ti]) + Mv[:, :, 3]
        V, N = [], []
        for k, i in self.cl.keep.items():
            gm = a.gar[k]
            v = gm.pose(suit)
            n = tri_normals(v[:gm.nv], gm.tris)
            i = i[i < gm.nv]
            i = i[gm.attr(gm.field)[i] > 0.006]          # not the hem itself: its normals look anywhere
            V.append(v[i])
            N.append(n[i])
        v = np.asarray(p.verts)[:len(rg.verts)]
        n = tri_normals(v, self.tris)
        V.append(v[self.cl.skin])
        N.append(n[self.cl.skin])
        return np.concatenate(V), np.concatenate(N)

    @staticmethod
    def signed(T, N, V, q, reach=0.11):
        """Distance of points from the surface, negative inside (the middle of the nearest eight)."""
        d, j = T.query(q, k=8, distance_upper_bound=reach)
        ok = np.isfinite(d).all(1)
        s = np.full(len(q), 1.0)
        jj = np.where(ok[:, None], j, 0)
        g = np.einsum("vki,vki->vk", q[:, None] - V[jj], N[jj])
        s[ok] = np.median(g, 1)[ok]
        return s

    # -------------------------------------------------------------------------------------------- one arm solved again
    def rearm(self, p, sd, A):
        rg = self.rg
        D, Hp, old = p.D.copy(), p.Hp.copy(), p.D
        ic = rg.bi(f"clavicle.{sd}")
        Dl = {ic: D[ic]}
        A = dict({"swing": 0.0}, **A)                    # the elbow goes where it is told to (loop() has looked for its place)
        rg.__dict__.setdefault("_twist", {})[sd] = self.wound(p, sd)       # the forearm stays wound the way it was
        rg._solve_arm(sd, A, D, Hp, Dl, p.D[rg.bi("spine01")], {"ik_err": 0.0})
        arm = set(Dl)
        if A.get("curl") is not None:
            rg._curl(sd, A["curl"], D, Dl, -0.25)
        w = float(A.get("part", 1.0))                    # the fingers open or close as the hand comes to rest
        for i in sorted(self.chain[sd]):
            q = rg.P[i]
            Hp[i] = Hp[q] + D[q] @ (rg.H[i] - rg.H[q])
            was = old[q].T @ old[i]
            if i in Dl and (i in arm or w > 0.999):
                D[i] = Dl[i]
            elif i in Dl:
                D[i] = D[q] @ slerp_rot(D[q].T @ Dl[i] @ was.T, w) @ was
            else:
                D[i] = D[q] @ was
        p.D, p.Hp = D, Hp
        p.verts = rg.skin(D, Hp)

    def wound(self, p, sd):
        """How far the forearm of a solved pose is turned about itself (degrees, with its sign and past half a turn)."""
        rg = self.rg
        a, b = p.D[rg.bi(f"lowerarm01.{sd}")], p.D[rg.bi(f"lowerarm02.{sd}")]
        f = _u(p.Hp[rg.bi(f"wrist.{sd}")] - p.Hp[rg.bi(f"lowerarm01.{sd}")])
        M = b @ a.T
        w = 0.5 * np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]])
        return 2.0 * math.degrees(math.atan2(float(w @ f), (float(np.trace(M)) - 1) / 2))      # (the two halves lie 0.3 and 0.8 of the way)

    def fresh(self):
        """The arms forget what they did in the picture before."""
        for k in ("_twist", "_laid", "_swing", "_phase_el"):
            self.rg.__dict__.pop(k, None)

    def state(self, p, sd):
        """Where this arm is: palm, frame of the hand (fingers, thumb side, out of the palm), shoulder, elbow, wrist."""
        rg, hr = self.rg, self.rg.hand_rest[sd]
        Rh = p.D[rg.bi(f"wrist.{sd}")]
        w = p.Hp[rg.bi(f"wrist.{sd}")]
        return w + Rh @ hr["palm"], Rh @ hr["F"], p.Hp[rg.bi(f"upperarm01.{sd}")], p.Hp[rg.bi(f"lowerarm01.{sd}")], w

    def spot(self, V, N, P, el, sh):
        """The place on the clothes where this palm rests: near, and on the side that the elbow comes from."""
        d = V - P
        r = np.linalg.norm(d, axis=1)
        m = np.where(r < 0.19)[0]
        if len(m) < 12:
            return None
        e = _u(0.7 * _u(el - P) + 0.3 * _u(sh - P))
        c = r[m] + 0.085 * (1 - N[m] @ e)
        w = np.exp(-(c - c.min()) / 0.006)
        q, n = (V[m] * w[:, None]).sum(0) / w.sum(), _u((N[m] * w[:, None]).sum(0))
        near = np.linalg.norm(V[m] - q, axis=1) < 0.045       # as flat as the hand: the mean over a palm's size
        if near.sum() > 8:
            n = _u(N[m][near].mean(0) * 0.7 + n * 0.3)
            q = q + n * float(np.percentile((V[m][near] - q) @ n, 85))
        return q, n

    # -------------------------------------------------------------------------------------------- the whole loop
    def loop(self, poses, seq, sides):
        """Returns the largest move of a palm in millimetres."""
        big = 0.0
        S = [self.surface(p) for p in poses]
        T = [cKDTree(v) for v, _ in S]
        seq = np.array(seq)
        m = len(poses)
        for sd in sides:
            info, w = [], np.zeros(m)
            for i, p in enumerate(poses):
                P, F, sh, el, wr = self.state(p, sd)
                V, N = S[i]
                s = self.signed(T[i], N, V, np.asarray(p.verts)[self.fore[sd]])
                w[i] = 1.0 if (s < -0.004).mean() > 0.01 else 0.0
                sp = self.spot(V, N, P, el, sh)
                info.append((P, F, sh, el, wr, sp))
                if sp is None:
                    w[i] = 0.0
            if w.max() == 0:
                continue
            h = max(1, round(m / 16))
            wide = np.max([np.roll(w[seq], k) for k in range(-h, h + 1)], axis=0)
            ker = np.exp(-0.5 * (np.arange(-2 * h, 2 * h + 1) / (0.8 * h)) ** 2)
            wide = sum(a * np.roll(wide, k) for a, k in zip(ker / ker.sum(), range(-2 * h, 2 * h + 1)))
            w = _back(wide, seq, m)
            # the resting place and its normal, softened over the loop in the frame of what it moves with (the pelvis)
            root = self.rg.bi("root")
            Q = np.array([p.D[root].T @ (x[5][0] - p.Hp[root]) if x[5] is not None else np.full(3, np.nan) for p, x in zip(poses, info)])
            Nn = np.array([p.D[root].T @ x[5][1] if x[5] is not None else np.full(3, np.nan) for p, x in zip(poses, info)])
            off = np.array([p.D[root].T @ (x[0] - p.Hp[root]) for p, x in zip(poses, info)])
            dq = Q - off
            good = np.isfinite(dq[:, 0])
            for arr in (dq, Nn):
                arr[~good] = arr[good].mean(0)
                a = arr[seq]
                a = sum(b * np.roll(a, k, axis=0) for b, k in zip(ker / ker.sum(), range(-2 * h, 2 * h + 1)))
                for c in range(3):
                    arr[:, c] = _back(a[:, c], seq, m)
            tw = []
            goal = []
            for i, p in enumerate(poses):
                P, F, sh, el, wr, sp = info[i]
                R = p.D[root]
                n = _u(R @ Nn[i])
                q = P + R @ dq[i] + n * LIFT
                y = F[:, 0] - n * (F[:, 0] @ n)
                if np.linalg.norm(y) < 0.35:
                    f = _u(wr - el)
                    y = y + 0.8 * (f - n * (f @ n))
                y = _u(y)
                t = np.cross(y, -n) if sd == "R" else np.cross(-n, y)
                k = w[i]
                y2, t2 = _u(F[:, 0] * (1 - k) + y * k), _u(F[:, 1] * (1 - k) + t * k)
                pole = el - 0.5 * (sh + wr)
                goal.append((P * (1 - k) + q * k, y2, t2, pole, k))
            # the hand itself: tipped up or down about the palm until neither fingers nor heel go into the surface
            keep = [(p.D.copy(), p.Hp.copy(), p.verts) for p in poses]
            hand = getattr(self, "hand" + sd)
            line, cyc = _chain(seq, m)
            tip = np.zeros(m)
            TIP = (0, 8, 16, 26, 38, 52, -8, -16, -26)
            C = np.tile(np.abs(np.array(TIP, float)) / 900.0, (m, 1))
            for i, p in enumerate(poses):
                q, y, t, pole, k = goal[i]
                if k < 0.02:
                    continue
                ax = np.cross(y, t)                      # out of the back of the hand or of the palm, by side
                ax = _u(np.cross(ax, y))                 # across the hand
                nn = _u(p.D[root] @ Nn[i])
                for j, dg in enumerate(TIP):
                    rot_ = _rot(ax, math.radians(dg) * (1.0 if np.cross(ax, y) @ nn > 0 else -1.0))
                    self.fresh()
                    p.D, p.Hp, p.verts = keep[i]
                    self.rearm(p, sd, dict(palm=q, thumb=rot_ @ t, fing=rot_ @ y, pole=pole, curl=0.12 if k > 0.6 else None))
                    s = self.signed(T[i], S[i][1], S[i][0], np.asarray(p.verts)[hand])
                    c = float(np.clip(-s - 0.004, 0, None).mean()) * 60 + float(np.clip(-s, 0, None).max()) * 4 + abs(dg) / 900.0
                    C[i, j] = c
                    if dg == 0 and c < 0.03:             # lies well as it is: the others need no look
                        C[i, 1:] = c + np.abs(np.array(TIP[1:], float)) / 300.0
                        break
                p.D, p.Hp, p.verts = keep[i]
            tip[line] = _track(C[line], TIP, 1 / 500.0, cyc)
            a = tip[seq]
            a = sum(b * np.roll(a, k) for b, k in zip(ker / ker.sum(), range(-2 * h, 2 * h + 1)))
            tip = _back(a, seq, m)
            for i, p in enumerate(poses):
                q, y, t, pole, k = goal[i]
                ax = _u(np.cross(np.cross(y, t), y))
                nn = _u(p.D[root] @ Nn[i])
                rot_ = _rot(ax, math.radians(tip[i]) * (1.0 if np.cross(ax, y) @ nn > 0 else -1.0))
                goal[i] = (q, rot_ @ y, rot_ @ t, pole, k)
            # the elbow: the least turn about the line shoulder - wrist that keeps the forearm out of the body
            TURN = (0, 12, -12, 24, -24, 38, -38, 54, -54, 72, -72, 90, -90)
            C = np.tile(np.abs(np.array(TURN, float)) / 400.0, (m, 1))
            low = getattr(self, "low" + sd)
            for i, p in enumerate(poses):
                q, y, t, pole, k = goal[i]
                if k < 0.02:
                    continue
                ax = _u(q - info[i][2])
                for j, dg in enumerate(TURN):
                    self.fresh()
                    p.D, p.Hp, p.verts = keep[i]
                    self.rearm(p, sd, dict(palm=q, thumb=t, fing=y, pole=_rot(ax, math.radians(dg)) @ pole, curl=None))
                    s = self.signed(T[i], S[i][1], S[i][0], np.asarray(p.verts)[low])
                    c = float(np.clip(-s, 0, None).max()) * 10 + abs(dg) / 400.0
                    C[i, j] = c
                    if dg == 0 and c < 0.05:
                        C[i, 1:] = c + np.abs(np.array(TURN[1:], float)) / 150.0
                        break
                p.D, p.Hp, p.verts = keep[i]
            turn = np.zeros(m)
            turn[line] = _track(C[line], TURN, 1 / 250.0, cyc)
            a = turn[seq]
            a = sum(b * np.roll(a, k) for b, k in zip(ker / ker.sum(), range(-2 * h, 2 * h + 1)))
            turn = _back(a, seq, m)
            self.fresh()
            for i in (line + line if cyc else line):     # one after the other, as they are played: each arm remembers the one before
                p = poses[i]
                p.D, p.Hp, p.verts = keep[i]
                q, y, t, pole, k = goal[i]
                if k < 0.02:
                    continue
                ax = _u(q - info[i][2])
                self.rearm(p, sd, dict(palm=q, thumb=t, fing=y, pole=_rot(ax, math.radians(turn[i])) @ pole, curl=0.12, part=float(k)))
                big = max(big, float(np.linalg.norm(q - info[i][0])))
        return round(big * 1000, 1)
