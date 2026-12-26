"""A weight once round the head (halo).  The far forearm has to change from the front of the head to the back of it, and it can only
do that above the crown: the hands go past the ear at the height of the crown, that elbow and that shoulder lift, the head leans a
little away, and behind the head the weight sinks to the neck.  halo6.json holds this way for the first half of the circle, every
7.5 degrees, for both bodies and for a kettlebell (by its horns) and a dumbbell (a palm on each end); found by a search in which no
arm comes closer to the skull than its own thickness.  The second half is the mirror image."""
import json
import math
import os

import numpy as np

from . import fam
from .poses import E
from .rig import SIDES, unit

TAB = {k: np.array(v, float) for k, v in json.load(open(os.path.join(os.path.dirname(__file__), "halo6.json"))).items()}
MIR, SGN = [0, 1, 2, 3, 4, 6, 5, 7, 8, 10, 9, 11], np.array([-1, 1, 1, -1, -1, 1, 1, 1, -1, 1, 1, 1.0])
OUT, HEAD = 0.135, 0.050                                                  # a light dumbbell: half its length, half the width of its ends


def _row(kind, g, a):
    """x y z of the weight from the top of the head (in body sizes), turn and lean of its axis, lift of both shoulders, neck
    forward and to the side, where both elbows are (round the line from the shoulder to the hand), turn of the weight: at angle a."""
    T = TAB[f"{kind}.{g}"]
    n = len(T) - 1
    full = np.vstack([T, (T[1:-1][::-1])[:, MIR] * SGN])                  # 2 n rows for the whole circle
    q = (a / (2 * math.pi) % 1.0) * 2 * n
    i = int(q)
    f = q - i
    p = [full[(i + j) % (2 * n)] for j in (-1, 0, 1, 2)]
    return p[1] + 0.5 * f * (p[2] - p[0] + f * (2 * p[0] - 5 * p[1] + 4 * p[2] - p[3] + f * (3 * (p[1] - p[2]) + p[3] - p[0])))


def _top(c):
    """The top of the head from the chest, with the neck straight."""
    k = c.__dict__.setdefault("_cache", {})
    if "halo_top" not in k:
        D, Hp = c.torso(dict(pelvis=c.P(0, 0, c.pz), pel=(0, 0, 0), spine=(0, 0, 0), neck=(0, 0, 0), leg={}))
        i = c.r.bi("spine01")
        k["halo_top"] = D[i].T @ (c.lmk(D, Hp, "head_top") - Hp[i])
    return k["halo_top"]


def halo(c, u, kind="kb"):
    """u: 0 … 1 once round, past the right ear first.  Returns arms, what is held, neck and shoulders for Ctx.stand."""
    a = 2 * math.pi * u
    x, y, z, q, rz, e0, e1, nP, nR, p0, p1, tl = _row(kind, c.g, a)
    sa, back = math.sin(a), 0.5 - 0.5 * math.cos(a)
    bell = kind == "kb"
    wh = 0.042 if bell else OUT - 0.001
    ax = np.array([math.cos(q) * math.cos(rz), math.sin(q) * math.cos(rz), -math.sin(rz)])            # from the left hand to the right one
    if bell:                                                              # where the bell points: up, over the back of the head, down
        w = min(1.0, max(0.0, (back - 0.40) / 0.60))
        ti = math.radians(26 + 168 * w * w * (3 - 2 * w)) + tl
        d = unit(np.array([0.30 * sa, -math.sin(ti), math.cos(ti)]))
        d = unit(d - ax * float(d @ ax))
    else:                                                                 # the palms on its ends turn with the forearms: fingers up in front, down behind
        th = math.radians(52 + 172 * back * back * (3 - 2 * back)) + tl
        h = unit(np.array([-ax[1], ax[0], 0.0]))
        v = unit(np.cross(ax, h))
        fi, tu = h * math.cos(th) + v * math.sin(th), -h * math.sin(th) + v * math.cos(th)

    def R(D):
        return D[c.r.bi("spine01")]

    def mid(D, Hp):
        i = c.r.bi("spine01")
        return Hp[i] + D[i] @ (_top(c) + np.array([x, y, z]) * c.S)

    def tgt(D, Hp, c_, sd):
        return mid(D, Hp) + R(D) @ ax * SIDES[sd] * wh

    def pole(D, Hp, c_, sd):
        s = SIDES[sd]
        g = R(D).T @ (tgt(D, Hp, c_, sd) - fam.shoulder(D, Hp, c, sd)) - np.array([0, 0, 0.035])
        w = unit(g)
        r = np.array([0.35 * s, 0.55, 1.0])
        a1 = unit(r - w * float(r @ w))
        ph = p0 if sd == "L" else p1
        return R(D) @ (math.cos(ph) * a1 + math.sin(ph) * np.cross(w, a1) * s)

    def thumb(D, Hp, c_, sd):                                             # round the horn, as far as the wrist lets the fist lean
        if not bell:
            return R(D) @ tu
        dd = R(D) @ d
        g, sh, p = tgt(D, Hp, c_, sd), fam.shoulder(D, Hp, c, sd), pole(D, Hp, c_, sd)
        L1, L2 = c.r.dims[sd]["L1"], c.r.dims[sd]["L2"] + 0.09 * c.S
        v_ = g - sh
        n = float(np.linalg.norm(v_))
        w = v_ / n
        m = min(n, 0.999 * (L1 + L2))
        e = (L1 * L1 - L2 * L2 + m * m) / (2 * m)
        el = sh + w * e + unit(p - w * float(p @ w)) * math.sqrt(max(L1 * L1 - e * e, 0.0))
        f = unit(g - el)
        k = float(dd @ f)
        return dd if abs(k) < 0.45 else unit(unit(dd - f * k) * math.sqrt(1 - 0.45 ** 2) + f * math.copysign(0.45, k))

    if bell:
        arms = fam.arm_ik(tgt, thumb, pole, curl=0.9, free=False)
        M = np.stack([ax, np.cross(-d, ax), -d], axis=1)
        eq = lambda D, Hp, c_, ex: E("kettlebell", mid(D, Hp), R(D) @ M, eid="kb", dyn=True, k=0.84)
    else:
        arms = fam.arm_ik(tgt, thumb, pole, curl=0.2, key="palm", fing=lambda D, Hp, c_, sd: R(D) @ fi, free=False)
        M = np.stack([ax, fi, np.cross(ax, fi)], axis=1)
        eq = lambda D, Hp, c_, ex: E("dumbbell", mid(D, Hp), R(D) @ M, eid="db", dyn=True, head=HEAD, out=OUT)
    arms = {sd: (lambda D, Hp, c_, f=f: dict(f(D, Hp, c_), swing=0.0)) for sd, f in arms.items()}
    return dict(arms=arms, equip=[eq], neck=(nP, nR, 0), clav={"L": (e0, 0), "R": (e1, 0)})
