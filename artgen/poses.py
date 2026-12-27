"""Pose families and the constraint pipeline.

A template (templates.py) calls a family builder on Ctx with values already
interpolated for the current phase.  A builder returns a Frame: a closure that
produces a rig spec + equipment for a given pelvis adjustment, plus the
constraints the pipeline must satisfy (balance over the feet, limb reach,
support contact with floor / pads, bar height, ...).  The pipeline iterates
until the constraints hold, then skins the mesh.
"""
import math

import numpy as np

from .rig import Rig, X, Y, Z, SIDES, unit, orth, rot, body_rot, frame
from .equipment import Mx, rx, ry, rz, PLATE_R

STAND = 0.9925     # a straight leg that is not locked (share of its full length: the knee at about 166 degrees)


def _fall(x, a, b):
    """1 up to a, 0 from b on, smooth between."""
    q = min(1.0, max(0.0, (x - a) / (b - a)))
    return 1.0 - q * q * (3 - 2 * q)

SOLE = 0.008      # shoe sole thickness: foot targets sit this far above the floor
PAD_SINK = -0.004 # bodies sink this much into padded supports
SKIN_FLOOR = -0.002
REST = {"m": 0.0, "f": 0.003}                 # the skull over the back of the shirt when both lie on the mat (her hair is thicker)


def E(kind, pos=(0, 0, 0), R=None, eid=None, dyn=False, **shape):
    return dict(kind=kind, M=Mx(pos, R), id=eid or kind, shape=shape, dyn=dyn)


def seg(eid, p0, p1, r, mat="rope"):
    """Straight dynamic segment; an end may be 'gripL'/'gripR'/'gripC' (resolved
    after solving) optionally as a (name, offset) tuple."""
    d = dict(kind="_seg", id=eid, r=r, mat=mat)
    for k, v in (("p0", p0), ("p1", p1)):
        if callable(v):                       # f(points, D, Hp, ctx) -> xyz, resolved after solving
            d[k + "f"] = v
            d[k] = np.zeros(3)
        elif isinstance(v, tuple) and v and v[0] == "toward":
            d[k + "t"] = (v[1], float(v[2]))
            d[k] = np.zeros(3)
        elif isinstance(v, tuple) and isinstance(v[0], str):
            d[k + "s"], d[k + "o"] = v[0], np.asarray(v[1], float)
            d[k] = np.zeros(3)
        elif isinstance(v, str):
            d[k + "s"] = v
            d[k] = np.zeros(3)
        else:
            d[k] = np.asarray(v, float)
    return d


RING = {"d_handle": 0.135, "v_handle": 0.165}      # handle: from the grip to the ring the cable hangs on


def tie_rings(equip):
    """The ring of a stirrup handle looks along its cable, and the cable ends in the ring."""
    out = list(equip)
    for i, e in enumerate(out):
        if e["kind"] not in RING:
            continue
        o, x, n = e["M"][:3, 3], e["M"][:3, 0], RING[e["kind"]]
        near = [(float(np.linalg.norm(s[a] - o)), j, a, b) for j, s in enumerate(out)
                if s["kind"] == "_seg" and s.get("mat") == "darksteel" and s["r"] < 0.01
                for a, b in (("p0", "p1"), ("p1", "p0"))]
        mine = [q for q in near if e.get("hand") and (out[q[1]].get(q[2] + "t") or ("",))[0] == f"grip{e['hand']}"]      # (crossed cables: its own one, not the nearest)
        near = min(mine or near, default=None)
        if near is None or near[0] > n + 0.05:
            continue
        _, j, a, b = near
        y = orth(out[j][b] - o, x)
        if np.linalg.norm(y) < 1e-6:
            continue
        out[i] = dict(e, M=Mx(o, np.stack([x, y, np.cross(x, y)], axis=1)))
        out[j] = dict(out[j], **{a: o + y * n})
    return out


def H(kind, sd, R="db", eid=None, off=(0, 0, 0), **shape):
    """Implement held in a hand (sd = 'L', 'R' or 'C' for both)."""
    return dict(kind=kind, M=np.eye(4), id=eid or f"{kind}{sd}", shape=shape, hand=sd, hand_R=R, off=off)


class Frame:
    def __init__(self, build, cons=(), settle=(), planted=()):
        self.build = build
        self.cons = list(cons)
        self.settle = list(settle)
        self.planted = list(planted)


class Pose:
    def __init__(self, D, Hp, verts, equip, info):
        self.D, self.Hp, self.verts, self.equip, self.info = D, Hp, verts, equip, info


OVERHEAD = ("oh_bar", "oh_pvc", "oh_bar_n")


class Ctx:
    def __init__(self, gender):
        self.g = gender
        r = self.r = Rig(gender)
        J = r.joint
        self.S = r.height / 1.79
        self.said = {}                      # what the written steps of the move ask for (see said.py)
        self.pz = r.pc_rest[2]
        self.hw = r.hip_w
        self.sw = r.shoulder_w
        self.rack_gw = r.shoulder_w + 0.195      # hands in a front rack: beside the shoulders (from the measured reach of both athletes)
        fr = r.foot_rest["R"]
        self.ball_y = fr["ball"][1]
        self.heel_y = fr["heel"][1]
        self.foot_len = self.ball_y - self.heel_y + fr["toe_len"]
        self.mid_off = 0.5 * (self.heel_y + self.ball_y) - self.ball_y  # midfoot rel. ball
        self.ankle_h = fr["ankle"][2]
        d = r.dims["R"]
        self.arm = d["L1"] + d["L2"]
        self.leg = d["T1"] + d["T2"]
        # straight-arm shoulder->grip length
        hr = r.hand_rest["R"]
        F = r.hand_axes(-Z, Y, "R")
        Rh = F @ hr["F"].T
        self.Lh = np.linalg.norm(np.array([0, 0, -self.arm]) + Rh @ hr["grip"])
        self.Lpf = self.arm + 0.024   # straight arm, hand flat on a surface (wrist extended)
        self.Lp = np.linalg.norm(np.array([0, 0, -self.arm]) + r.hand_axes(-Z, -X, "R") @ hr["F"].T @ hr["palm"])
        v = r.verts
        self.v = v

        def surf_y(z, xlo, xhi, front=True, dz=0.012):
            m = (np.abs(v[:, 2] - z) < dz) & (np.abs(v[:, 0]) >= xlo) & (np.abs(v[:, 0]) <= xhi)
            return v[m, 1].max() if front else v[m, 1].min()

        self.z_neck = J("neck01")[2]
        self.z_clav = J("clavicle.R")[2]
        self.z_sh = J("upperarm01.R")[2]
        self.z_nip = r.T[r.bi("breast.R")][2]
        self.z_hip = J("upperleg01.R")[2]
        self.z_head = J("head")[2]
        zb = self.z_neck - 0.055 * self.S
        self.lm = {
            "back_bar": ("spine01", np.array([0, surf_y(zb, 0, 0.05, False) - 0.02, zb])),
            "front_rack": ("spine01", np.array([0, surf_y(self.z_clav - 0.03, 0.06, 0.14) + 0.03, self.z_clav - 0.025])),
            "rack_shelf": ("spine01", np.array([0, surf_y(self.z_clav + 0.03, 0.0, 0.03) + 0.021, self.z_clav + 0.019])),      # on the front of the shoulders, at the throat
            "chest": ("spine02", np.array([0, surf_y(self.z_nip - 0.01, 0, 0.05) + 0.017, self.z_nip - 0.01])),
            "chest_hi": ("spine01", np.array([0, surf_y(self.z_clav - 0.07, 0, 0.05) + 0.017, self.z_clav - 0.07])),
            "hip_front": ("root", np.array([0, surf_y(self.z_hip - 0.04, 0, 0.12) + 0.035, self.z_hip - 0.04])),
            "goblet": ("spine02", np.array([0, surf_y(self.z_nip + 0.03, 0, 0.05) + 0.09, self.z_nip + 0.0])),
            "head_top": ("head", np.array([0, J("head")[1], r.height])),
            "nape": ("head", np.array([0, surf_y(self.z_head + 0.05, 0, 0.03, False) - 0.02, self.z_head + 0.05])),
            "forehead": ("head", np.array([0, surf_y(self.z_head + 0.09 * self.S, 0, 0.03) + 0.02, self.z_head + 0.09 * self.S])),
            "thigh_front": ("upperleg02.R", np.array([0, 0, 0])),
        }
        self.adj = np.zeros(3)

    # ------------------------------------------------------------ helpers
    def P(self, x=0.0, y=0.0, z=None):
        return np.array([x, y, self.pz if z is None else z]) + self.adj

    def lmk(self, D, Hp, name):
        bone, p = self.lm[name]
        return self.r.bone_point(D, Hp, bone, p)

    def bp(self, D, Hp, bone, rest_point):
        return self.r.bone_point(D, Hp, bone, rest_point)

    def J(self, D, Hp, name):
        return Hp[self.r.bi(name)].copy()

    def torso(self, spec):
        s = {k: v for k, v in spec.items() if k != "arm"}
        D, Hp, _ = self.r.solve(s)
        return D, Hp

    def girdle(self, d):
        """How far the shoulder joint moves along a straight arm that points in direction d (frame of the chest, right side) when
        the shoulder girdle goes with it (Rig.solve): a body on straight arms stands that much further from its hands."""
        d = unit(np.asarray(d, float))
        e = float(np.clip(0.3 * (math.degrees(math.asin(np.clip(d[2], -1, 1))) + 15), 0, 22))
        p = float(np.clip(12 * d[1], -6, 10))
        v = self.r.joint("upperarm01.R") - self.r.joint("clavicle.R")
        return float((rot(Y, -e) @ rot(Z, p) @ v - v) @ d)

    def straight(self, R=None, k=0.985, to=(0.0, 0.0, -1.0)):
        """Distance from the shoulders to the hands when a body with chest frame R stands on straight arms, palms on the floor
        (to: where the arms point in the room; straight down unless told otherwise)."""
        d = (0, 1, 0) if R is None else np.asarray(R, float).T @ unit(np.asarray(to, float))
        return self.Lpf * k + self.girdle(d)

    def out(self, dx=0.0, d=None, k=0.985):
        """Distance from the shoulders to what straight arms hold.  dx: how far each hand is out to the side of its shoulder; d: the way of
        the arms in the frame of the chest, when the shoulder girdle goes with them (forward, hanging); None: overhead."""
        return math.sqrt(max((self.Lh * k) ** 2 - dx ** 2, 0.01)) + (0.0 if d is None else self.girdle(d))

    def hang_z(self, name="bar_hang", hk=0.996, pitch=1, **k):
        """Height of a bar that hangs in both hands when the body has stood up straight, knees locked."""
        k = {a: b for a, b in k.items() if b is not None}
        ck = ("hang_z", name, hk, pitch, tuple(sorted(k.items())))
        cache = self.__dict__.setdefault("_cache", {})
        if ck not in cache:
            D, Hp = self.torso(dict(pelvis=np.array([0.0, 0.0, self.pz * hk]), pel=(pitch, 0, 0), leg={
                sd: dict(thigh=np.array([0.0, 0.0, -1.0]), knee=2) for sd in "LR"}))
            cache[ck] = float(self.hold(name, D, Hp, k)[2]["bar"][2])
        return cache[ck]

    def ankle_rise(self, heel):
        fr = self.r.foot_rest["R"]
        v = fr["ankle"] - fr["ball"]
        return (rot(X, -heel) @ v)[2] - v[2]

    def foot(self, x, y, yaw=0.0, heel=0.0, z=0.0, pole=None, turn=0.0):
        # on the toes the skinned toe crease dips below the ball joint: lift
        # the ball target so the shoe tip rests on the surface instead of in it
        L = dict(ball=np.array([x, y + self.ball_y, z + SOLE]), yaw=yaw, heel=heel, turn=turn, surf=z)
        if pole is not None:
            L["pole"] = pole
        return L

    def feet(self, w=None, toe=10.0, y=0.0, split=0.0, heel=(0, 0), z=(0, 0), dx=0.0):
        """Both feet: w = distance between ball centres, split = front/back
        distance (right foot forward if > 0)."""
        w = self.hw * 1.05 if w is None else w
        st = self.said.get("stance")
        if st:                              # the written steps ask for another stance than the family of the move has
            w, toe = st[0] * (self.hw * 1.3 + 0.06), toe if st[1] is None else st[1]
        return {"L": self.foot(-w / 2 + dx, y - split / 2, toe, heel[0], z[0]),
                "R": self.foot(w / 2 + dx, y + split / 2, toe, heel[1], z[1])}

    def midfoot(self, legs, weights=None):
        pts = []
        for sd, L in legs.items():
            if "ball" in L:
                yaw = math.radians(L.get("yaw", 0) * SIDES[sd] + L.get("turn", 0) * 0)
                d = np.array([-math.sin(-yaw), math.cos(-yaw), 0])
                pts.append(L["ball"] + d * self.mid_off * (1 - L.get("heel", 0) / 90))
        if not pts:
            return None
        w = np.ones(len(pts)) if weights is None else np.asarray(weights, float)
        return (np.array(pts) * w[:, None]).sum(0) / w.sum()

    def arm_dir(self, D, v, sd, bone="spine01"):
        """Body-frame direction for the RIGHT arm (x out, y fwd, z up),
        mirrored for the left, mapped by the given torso bone."""
        v = np.array(v, float)
        if sd == "L":
            v[0] = -v[0]
        return unit(D[self.r.bi(bone)] @ v)

    # ------------------------------------------------------------ pipeline
    def _parts(self):
        """The vertices of the upper back, of the lower back with the buttocks, and of the skull."""
        if "_pt" not in self.__dict__:
            r = self.r
            dom = np.asarray(r.W.todense() if hasattr(r.W, "todense") else r.W).argmax(1)
            of = lambda *pre: np.where(np.isin(dom, [i for i, n in enumerate(r.names) if n.startswith(pre)]))[0]
            self._pt = (of("spine01", "spine02", "spine03", "clavicle", "shoulder"), of("spine04", "spine05", "root", "pelvis"), of("head", "jaw", "eye", "temporalis", "oculi", "special", "levator", "oris", "tongue"))
        return self._pt

    def _lie(self, fr):
        """How a body that lies on its back or on its front comes to rest: ((neck, trunk) in degrees, {side: turn of a leg}).
        On the back (floor, bench, or with the hips lifted off them) the upper back is on the mat, not only the seat; the head rests on it as
        well.  With the hips up the neck bends (neck > 0) until head and shoulders are down together - nobody stands on the back of the head;
        lying flat the head slides back (neck < 0) onto the mat.  Face down the hips are on the mat with the chest and the head is held just
        clear of it.  Straight legs that the drawing does not lift lie on the floor too."""
        sup = next((s for s in fr.settle if s[0] in ("floor", "floor_part", "plane")), None)
        fixed = getattr(fr, "lies", None)                     # (a drawing without a support tells how high its floor is)
        if sup is None and fixed is None:
            return None, {}
        n = unit(np.asarray(sup[2], float)) if sup is not None and sup[0] == "plane" else Z.copy()
        if n[2] < 0.6:
            return None, {}
        r = self.r
        self.adj = np.zeros(3)
        self._drop, self._soft = {}, {}
        spec, _, _ = fr.build()
        base = {k: spec[k] for k in ("pelvis", "pel", "spine", "neck", "clav", "twist") if k in spec}

        def at(q, d, legs=None):
            r.lay = (q, d)
            D, Hp, _ = r.solve(dict(base, leg=legs) if legs else base)
            return D, Hp
        D, Hp = at(0.0, 0.0)
        up1, up2 = float((D[r.bi("spine01")] @ Y) @ n), float((D[r.bi("root")] @ Y) @ n)
        back = up1 >= (-0.35 if getattr(fr, "curl", False) else 0.0) and up2 >= 0.40
        front = up1 <= 0.35 and up2 <= -0.70 and sup is not None and sup[0] != "plane"          # (the hips face down; the chest may be up: a cobra)
        if not back and not front:
            return None, {}
        i = r.bi("head")
        if sup is not None and sup[0] == "plane" and fixed is None and not getattr(fr, "curl", False):
            v = Hp[i] + D[i] @ np.array([0.0, 0.0, 0.06]) - np.asarray(sup[1], float)
            if abs(float(v @ unit(np.asarray(sup[5], float)))) > sup[6] + 0.05 or abs(float(v @ unit(np.asarray(sup[3], float)))) > sup[4]:
                return None, {}                               # the head is not over the pad
        up_, lo_, hd_ = self._parts()

        def low(D, Hp):
            h = r.skin(D, Hp) @ n
            return float(h[up_].min()), float(h[lo_].min()), float(h[hd_].min())
        s0, k0 = float(spec.get("spine", (0, 0, 0))[0]), float(spec.get("neck", (0, 0, 0))[0])
        tilt = abs(math.degrees(math.asin(max(-1.0, min(1.0, float((D[r.bi("root")] @ Z) @ n))))))
        hu, hl, hh = low(D, Hp)
        d = 0.0
        sg = -1.0 if back else 1.0                            # (which end of the trunk has to come down: the shoulders, the hips)
        fade = float(getattr(fr, "settle_w", 1.0))
        if front:                                             # on the knees with the chest low: the hips are up on the thighs, not on the mat
            for L in (spec.get("leg") or {}).values():
                if isinstance(L, dict) and L.get("thigh") is not None:
                    fade = min(fade, _fall(max(0.0, -float(unit(np.asarray(L["thigh"], float)) @ n)), 0.10, 0.30))
            if fade <= 0:
                return None, {}
        w = fade * (1.0 if getattr(fr, "flat", False) else _fall(tilt, 1.5, 18.0)) * (_fall(max(0.0, s0), 2.0, 24.0) * _fall(max(0.0, -s0), 4.0, 12.0) if back else 1.0)
        gap = lambda: (hu - hl) if back else (hl - hu)
        if w > 0 and gap() > 0.002 and fixed is None:
            span, lax = 0.42 * self.S, 0.0 if back else 0.002         # (face down: nothing jumps when the chest starts to rise)
            for _ in range(4):
                d = max(-9.0, min(9.0, d + sg * math.degrees((gap() - lax) / span) * (1.0 if back else -1.0)))
                d = min(0.0, d)
                D, Hp = at(0.0, d)
                hu, hl, hh = low(D, Hp)
            d *= w
            D, Hp = at(0.0, d)
            hu, hl, hh = low(D, Hp)
        if back and s0 > 0.5 and fixed is None and (sup[0] != "plane" or getattr(fr, "curl", False)):
            # curling up the pelvis rolls back and the loins stay on the mat: the body rests on them, not on the tail bone alone
            most, b, h_ = 0.52 * min(s0, 46.0), 0.0, (hu, hl)
            for _ in range(5):
                if h_[0] - h_[1] < 0.0015 and b == 0.0:
                    break
                b = min(most, max(0.0, b + math.degrees((h_[0] - h_[1]) / (0.30 * self.S))))
                h_ = low(*at(0.0, d - b))[:2]
                if abs(h_[0] - h_[1]) < 0.0015 or b >= most and h_[0] > h_[1]:
                    break
            d -= b * fade * _fall(tilt, 2.0, 34.0)
            D, Hp = at(0.0, d)
            hu, hl, hh = low(D, Hp)
        trunk = min(hu, hl)
        goal = (trunk if fixed is None else float(fixed)) + REST[self.g]
        hands = max(self._behind_head(A, D, Hp) for A in spec["arm"].values()) if back and spec.get("arm") else 0.0
        goal += 0.036 * self.S * hands                        # (the hands lie between the head and the mat)
        q, e = 0.0, hh - goal
        if back:
            w = _fall(max(0.0, s0), 1.0, 24.0) * _fall(max(0.0, k0), 2.0, 14.0) * _fall(e, 0.055, 0.13) * (1.0 - hands) if e > 0 else 1.0        # (a head that is lifted on purpose stays up)
        else:
            w = 1.0 if e < 0 else 0.0                         # (the face is not in the mat)
        if w > 0 and abs(e) >= 0.0008:
            a, fa = 0.0, e
            b = max(-20.0, min(50.0, -e / 0.0031 if back else e / 0.0031))
            for _ in range(6):
                fb = low(*at(b, d))[2] - goal
                if abs(fb) < 0.0008 or abs(fb - fa) < 1e-6 or b == a:
                    break
                a, fa, b = b, fb, max(-20.0, min(50.0 if back else 0.0, b - fb * (b - a) / (fb - fa)))
            q = b * w * fade
        # straight legs that lie down with the body
        drop = {}
        if fixed is None and sup[0] != "plane" and tilt < 12.0 and not getattr(fr, "legs_free", False):
            for sd, L in (spec.get("leg") or {}).items():
                if not isinstance(L, dict) or L.get("thigh") is None or (back and float(L.get("knee") or 0.0) > 12.0):
                    continue                                  # (face down a bent leg lies on its thigh and knee all the same)
                th = unit(np.asarray(L["thigh"], float))
                al = math.degrees(math.asin(max(-1.0, min(1.0, float(th[2])))))
                w = fade * _fall(tilt, 2.0, 12.0) * (_fall(abs(float(th[2])), 0.02, 0.32) if back else _fall(abs(al), 14.0, 24.0))
                w *= (1.0 if abs(float(th[0])) <= 0.5 else 0.0) if back else _fall(abs(float(th[0])), 0.30, 0.62)
                if w <= 0:
                    continue
                L0 = L if back else self._leg_turned(L, -al)  # (face down a leg lifts by a few degrees only: measured from where it lies)
                ix, ih = self._shin_mask(sd), self._leg_mask(sd)
                m, (lo, hi) = 0.0, (-12.0, 12.0)              # (turned about the hip: + lifts it)
                for _ in range(13):
                    m = 0.5 * (lo + hi)
                    D, Hp = at(q, d, {sd: self._leg_turned(L0, m)})
                    h = r.skin(D, Hp) @ n
                    if min(float(h[ix].min()), float(h[ih].min()) + (0.012 if back else 0.050)) < trunk:          # knee or foot on the floor (the thigh gives a little; face down the whole front of it)
                        lo = m
                    else:
                        hi = m
                m = 0.5 * (lo + hi)
                drop[sd] = (m if back else m - al * _fall(al, 2.0, 6.0)) * w
                if not back:
                    self._soft[sd] = 0.050 * w                # (the hips and the chest lie on the mat, the thighs press into it)
        return ((q, d) if q or d else None), drop

    def _behind_head(self, A, D, Hp):
        """How much (0..1) this is the arm of a hand that lies behind the head."""
        p = A.get("palm", A.get("grip")) if isinstance(A, dict) else None
        if p is None:
            return 0.0
        i = self.r.bi("head")
        v = D[i].T @ (np.asarray(p, float) - Hp[i])
        return _fall(float(np.linalg.norm(v)), 0.15, 0.20) * _fall(float(v[1]), -0.05, -0.01)

    @staticmethod
    def _leg_turned(L, a):
        """An FK leg turned about its hip in its own upright plane (degrees, + = up)."""
        th = np.asarray(L["thigh"], float)
        ax = unit(np.cross(np.array([th[0], th[1], 0.0]), Z))
        return {k: (rot(ax, a) @ np.asarray(v, float) if k in ("thigh", "kbend", "fdir", "fup") and v is not None and not isinstance(v, str) else v) for k, v in L.items()}

    def _built(self, fr):
        spec, equip, extra = fr.build()
        for sd, a in (self.__dict__.get("_drop") or {}).items():
            L = (spec.get("leg") or {}).get(sd)
            if isinstance(L, dict) and L.get("thigh") is not None:
                spec["leg"][sd] = self._leg_turned(L, a)
        return spec, equip, extra

    def run(self, fr, iters=7, warm=None):
        """One pose of a frame."""
        r = self.r
        kept, drop, soft = r.__dict__.get("lay"), self.__dict__.get("_drop"), self.__dict__.get("_soft")
        r.lay, self._drop, self._soft = None, {}, {}
        try:
            known = r.__dict__.get("_force_lay")                          # how the body lies through the clip is already known (render3._calm_lay)
            if known is None:
                r.lay, self._drop = self._lie(fr)
            else:
                r.lay, self._drop, self._soft = known[0], dict(known[1]), dict(known[2])
            p = self._run(fr, iters, warm)
            p.info["spec"]["lay"] = p.info["lay"] = r.lay
            p.info["laid"] = (r.lay, dict(self._drop), dict(self._soft))
            return p
        finally:
            r.lay, self._drop, self._soft = kept, drop, soft

    def _run(self, fr, iters=7, warm=None):
        r = self.r
        self.adj = np.zeros(3) if warm is None else np.asarray(warm, float) * self._steered(fr)
        if warm is not None:
            iters = max(iters, 10)
        floor = [s_[0] in ("floor", "floor_part") for s_ in fr.settle]
        if any(floor) and not any(cn[0] in ("com", "joint", "call") and (cn[0] == "call" or 2 in np.atleast_1d(cn[2])) for cn in fr.cons):
            self.adj[2] = 0.0             # the height over the floor is found anew in every phase: nothing adds up over a long clip
        D = Hp = None
        rest, tried = {}, []
        self._settle_w = float(getattr(fr, "settle_w", 1.0))          # (a drawing may fade the contact with the floor in and out)
        lock = getattr(fr, "lock", not any(cn[0] == "reach_arms" for cn in fr.cons))      # (hands on a fixed bar stay where they are)
        for outer in range(10 if fr.settle else 1):
            for it in range(iters):
                spec, equip, extra = self._built(fr)
                spec["lock"] = lock
                D, Hp, info = r.solve(spec)
                delta = np.zeros(3)
                for c in fr.cons:
                    delta += self._cons(c, spec, D, Hp, info, extra)
                if np.linalg.norm(delta) < 5e-4:
                    break
                self.adj = self.adj + delta
            if not fr.settle:
                break
            verts = r.skin(D, Hp)
            # all supports at once: smallest pelvis move that makes every
            # contact gap exact (least squares over the support normals)
            rows_n, rows_g = [], []
            for j, s_ in enumerate(fr.settle):
                ng = self._floor_gap(s_, verts, spec, rest, j) if floor[j] else self._settle_ng(s_, verts, extra)
                if ng is not None:
                    rows_n.append(ng[0])
                    rows_g.append(ng[1])
            if not rows_n:
                break
            A = np.array(rows_n)
            b = np.array(rows_g)
            delta = A.T @ np.linalg.solve(A @ A.T + 1e-6 * np.eye(len(b)), b)
            worst = np.abs(b).max()
            if worst < 6e-4:
                break
            if all(floor):
                tried.append((worst, self.adj.copy()))
                if len(tried) > 2 and min(v for v, _ in tried[-2:]) > 0.93 * min(v for v, _ in tried[:-2]):
                    v, a = min(tried, key=lambda q: q[0])                     # it gets no nearer: the best try, or nothing if this contact does not follow the pelvis
                    self.adj = (a if v < 0.6 * tried[0][0] else tried[0][1]).copy()
                    break
            self.adj = self.adj + delta
        spec, equip, extra = self._built(fr)
        spec["lock"] = lock
        D, Hp, info = r.solve(spec)
        verts = r.skin(D, Hp)
        # a free (FK) leg must not dig its foot into the floor: bend the knee
        # by the smallest angle that clears it (bisection, so the correction
        # changes continuously from frame to frame instead of in steps)
        free = getattr(fr, "free_legs", None)
        for sd, Lg in list(spec.get("leg", {}).items()):
            if "thigh" not in Lg or getattr(fr, "free_feet_ok", False):
                continue
            if free is not None:
                if sd not in free:
                    continue
            elif not any(sd2 in fr.planted for sd2 in spec["leg"]) and fr.settle:
                continue
            m = self._foot_mask(sd)
            clr = max(0.004, float(getattr(fr, "free_clear", 0.0)))          # (a drawing may ask for more room under a foot that swings through)
            if verts[m, 2].min() >= clr or verts[:, 2].min() < -0.5:
                continue
            k0 = Lg.get("knee", 0)
            lo, hi = 0.0, 70.0
            for _ in range(12):
                mid = 0.5 * (lo + hi)
                Lg["knee"] = k0 + mid
                D, Hp, info = r.solve(spec)
                verts = r.skin(D, Hp)
                if verts[m, 2].min() < clr:
                    lo = mid
                else:
                    hi = mid
            Lg["knee"] = k0 + hi
            D, Hp, info = r.solve(spec)
            verts = r.skin(D, Hp)
        if self._heights(verts).min() < -0.008 and verts[:, 2].min() > -0.6 and not getattr(fr, "free_feet_ok", False):
            D, Hp, info, verts = self._over_floor(spec, D, Hp, info, verts)
        equip = self._attach(self._follow(equip, spec, info), D, Hp)
        info["spec"] = spec
        info["extra"] = extra
        info["planted"] = fr.planted
        info["settle"] = list(fr.settle)
        info["adj"] = self.adj.copy()
        info["contacts"] = list(getattr(fr, "contacts", []))
        return Pose(D, Hp, verts, equip, info)

    def _over_floor(self, spec, D, Hp, info, verts):
        """A foot, a knee, a hand or an elbow that would sink into the floor rests on it."""
        r = self.r
        low = lambda v, m: float(self._heights(v)[m].min())
        for sd, L in list(spec.get("leg", {}).items()):
            m = self._foot_mask(sd) if "thigh" not in L else self._leg_mask(sd)
            if low(verts, m) >= -0.008:
                continue
            if "thigh" in L:                               # the straight or bent leg is lifted in the hip
                d = unit(np.asarray(L["thigh"], float))
                ax = np.cross(d, Z)
                if np.linalg.norm(ax) < 0.05:
                    continue
                ax = unit(ax)
                old = {k: np.asarray(L[k], float) for k in ("thigh", "kbend", "fdir", "fup") if L.get(k) is not None}
                lo, hi = 0.0, 50.0
                for _ in range(11):
                    a = 0.5 * (lo + hi)
                    for k, v in old.items():
                        L[k] = rot(ax, a) @ v
                    D, Hp, info = r.solve(spec)
                    verts = r.skin(D, Hp)
                    if low(verts, m) < -0.002:
                        lo = a
                    else:
                        hi = a
            else:
                k = "ankle" if "ankle" in L else "ball"
                for _ in range(4):
                    e = -0.002 - low(verts, m)
                    if e < 0.001:
                        break
                    L[k] = np.asarray(L[k], float) + np.array([0.0, 0.0, e])
                    D, Hp, info = r.solve(spec)
                    verts = r.skin(D, Hp)
        for sd, A in list(spec.get("arm", {}).items()):
            m = self._arm_mask(sd)
            if low(verts, m) >= -0.012:
                continue
            S = Hp[r.bi(f"upperarm01.{sd}")]
            if "ua" in A:
                d = unit(np.asarray(A["ua"], float))
                ax = np.cross(d, Z)
            else:
                d = np.asarray(A.get("grip", A.get("palm", A.get("wrist"))), float) - S
                p = np.asarray(A.get("pole", -Y), float)
                ax = np.cross(orth(p, unit(d)), Z)
                ax = unit(d) * (1.0 if float(ax @ d) >= 0 else -1.0)       # the elbow swings up about the line from the shoulder to the hand
            if np.linalg.norm(ax) < 0.05:
                continue
            ax = unit(ax)
            old = {k: np.asarray(A[k], float) for k in (("ua", "bend") if "ua" in A else ("pole",)) if A.get(k) is not None and not isinstance(A[k], str)}
            if not old:
                continue
            lo, hi = 0.0, 75.0
            for _ in range(9):
                a = 0.5 * (lo + hi)
                for k, v in old.items():
                    A[k] = rot(ax, a) @ v
                D, Hp, info = r.solve(spec)
                verts = r.skin(D, Hp)
                if low(verts, m) < -0.004:
                    lo = a
                else:
                    hi = a
        return D, Hp, info, verts

    def _heights(self, verts):
        """How high every point of the body is; the front of a thigh that lies on the mat gives a little."""
        soft = self.__dict__.get("_soft")
        if not soft:
            return verts[:, 2]
        z = verts[:, 2].copy()
        for sd, e in soft.items():
            z[self._thigh_mask(sd)] += e
        return z

    def _thigh_mask(self, sd):
        k = f"_tm{sd}"
        if k not in self.__dict__:
            r = self.r
            cols = [i for i, n in enumerate(r.names) if n.startswith("upperleg") and n.endswith("." + sd)]
            self.__dict__[k] = np.where(np.asarray(r.W[:, cols].sum(1)).ravel() > 0.5)[0]
        return self.__dict__[k]

    def _leg_mask(self, sd):
        k = f"_lm{sd}"
        if k not in self.__dict__:
            r = self.r
            cols = [i for i, n in enumerate(r.names) if n.startswith(("upperleg02", "lowerleg", "foot", "toe")) and n.endswith("." + sd)]
            self.__dict__[k] = np.where(np.asarray(r.W[:, cols].sum(1)).ravel() > 0.5)[0]
        return self.__dict__[k]

    def _shin_mask(self, sd):
        k = f"_sm{sd}"
        if k not in self.__dict__:
            r = self.r
            cols = [i for i, n in enumerate(r.names) if n.startswith(("lowerleg", "foot", "toe")) and n.endswith("." + sd)]
            self.__dict__[k] = np.where(np.asarray(r.W[:, cols].sum(1)).ravel() > 0.5)[0]
        return self.__dict__[k]

    def _arm_mask(self, sd):
        k = f"_am{sd}"
        if k not in self.__dict__:
            r = self.r
            cols = [i for i, n in enumerate(r.names) if n.startswith(("upperarm02", "lowerarm", "wrist", "metacarpal", "finger")) and n.endswith("." + sd)]
            self.__dict__[k] = np.where(np.asarray(r.W[:, cols].sum(1)).ravel() > 0.5)[0]
        return self.__dict__[k]

    @staticmethod
    def _steered(fr):
        """The directions (x, y, z) in which this frame itself decides where the pelvis goes.  Only there may the solution of
        the phase before serve as a start: anywhere else the pelvis would stay pushed where that phase had needed it."""
        ax = np.zeros(3)
        for c in fr.cons:
            if c[0] == "com":
                ax[list(c[2])] = 1
            elif c[0] == "joint":
                ax[c[2]] = 1
            elif c[0] == "call":
                ax[:] = 1
        for s in fr.settle:
            n = np.abs(unit(np.asarray(s[2], float))) if s[0] == "plane" else np.array([0, 0, 1.0])
            ax[n > 0.02] = 1
        return ax

    def _region(self, name):
        if not hasattr(self, "_rg"):
            self._rg = {}
        if name not in self._rg:
            r = self.r
            pre = {"noarms": ("upperarm", "lowerarm", "wrist", "finger", "metacarpal"),
                   "seat": ("upperarm", "lowerarm", "wrist", "finger", "metacarpal", "lowerleg", "foot", "toe",
                            "spine02", "spine01", "neck", "head", "clavicle", "shoulder", "breast")}[name] \
                if name in ("noarms", "seat") else None
            if name == "pelvis":     # buttocks only (saddles: the thighs move past the seat)
                cols = [i for i, n in enumerate(r.names) if n.startswith(("root", "pelvis"))]
                self._rg[name] = r.W[:, cols].sum(1) > 0.5
            elif name == "hips":
                cols = [i for i, n in enumerate(r.names) if n.startswith(("root", "pelvis", "upperleg", "spine05"))]
                self._rg[name] = r.W[:, cols].sum(1) > 0.5
            else:
                cols = [i for i, n in enumerate(r.names) if n.startswith(pre)]
                self._rg[name] = r.W[:, cols].sum(1) < 0.5
        return self._rg[name]

    def _foot_mask(self, sd):
        if not hasattr(self, "_fm"):
            self._fm = {}
        if sd not in self._fm:
            r = self.r
            cols = [i for i, n in enumerate(r.names) if n.endswith("." + sd) and n.startswith(("foot", "toe", "lowerleg02"))]
            self._fm[sd] = r.W[:, cols].sum(1) > 0.5
        return self._fm[sd]

    def grip_frame(self, D, Hp, sd):
        """Posed grip point and hand axes (fingers, thumb, palm normal)."""
        r = self.r
        hr = r.hand_rest[sd]
        i = r.bi(f"wrist.{sd}")
        return Hp[i] + D[i] @ hr["grip"], D[i] @ hr["F"]

    @staticmethod
    def _follow(equip, spec, info):
        """A bar or ball that is placed by itself between both hands goes up with them (see Rig._lockout)."""
        sh = info.get("arm_shift") or {}
        a = spec.get("arm", {})
        at = {sd: a[sd].get("grip", a[sd].get("palm")) for sd in sh if isinstance(a.get(sd), dict)}
        at = {sd: np.asarray(p, float) for sd, p in at.items() if p is not None}
        if not at:
            return equip
        two = len(at) == 2
        out = []
        for e in equip:
            if e.get("kind") != "_seg" and e.get("M") is not None and not e.get("hand") and not e.get("bone") and e.get("pivot") is None:
                p = np.asarray(e["M"], float)[:3, 3]
                near = min(at, key=lambda sd: np.linalg.norm(p - at[sd]))
                d = None
                if two and np.linalg.norm(p - 0.5 * (at["L"] + at["R"])) < 0.13:
                    d = 0.5 * (sh["L"] + sh["R"])
                elif np.linalg.norm(p - at[near]) < 0.09:
                    d = sh[near]
                if d is not None:
                    M = np.asarray(e["M"], float).copy()
                    M[:3, 3] += d
                    e = dict(e, M=M)
            out.append(e)
        return out

    def _attach(self, equip, D, Hp):
        out = []
        grips = {sd: self.grip_frame(D, Hp, sd) for sd in "LR"}
        pts = {f"grip{sd}": g[0] for sd, g in grips.items()}
        pts["gripC"] = 0.5 * (pts["gripL"] + pts["gripR"])
        for e in equip:
            if e["kind"] == "_seg":
                e = dict(e)
                for k in ("p0", "p1"):
                    if isinstance(e.get(k + "s"), str):
                        e[k] = pts[e[k + "s"]] + e.get(k + "o", 0)
                for k in ("p0", "p1"):
                    if e.get(k + "f") is not None:
                        e[k] = np.asarray(e[k + "f"](pts, D, Hp, self), float)
                for k in ("p0", "p1"):   # ("toward", grip, dist): from the grip toward the other end
                    tw = e.get(k + "t")
                    if tw is not None:
                        g0 = pts[tw[0]]
                        other = e["p1" if k == "p0" else "p0"]
                        e[k] = g0 + unit(np.asarray(other) - g0) * tw[1]
                out.append(e)
                continue
            if e["kind"] == "dumbbell" and self.g == "f":              # lighter, shorter dumbbells: two of them fit side by side at shoulder width
                e = dict(e, shape=dict({"out": 0.135}, **(e.get("shape") or {})))
            if e.get("bone"):          # attached to a body part (ankle cuff, ...)
                i = self.r.bi(e["bone"])
                Rb = D[i] @ np.asarray(e.get("bone_R", np.eye(3))) if not e.get("bone_level") else np.eye(3)      # level: carried by the body, square to the room
                bp = e.get("bone_pt")
                if bp is None and e.get("_ankle"):
                    bp = self.r.joint(f"foot.{e['_ankle']}") + np.array([0, 0, 0.07])
                pos = Hp[i] + D[i] @ (np.asarray(bp) - self.r.H[i])
                if e.get("bone_level"):
                    pos = pos * np.array([0.0, 1.0, 1.0])
                out.append(dict(e, M=Mx(pos, Rb)))
                continue
            if e.get("pivot") is not None:  # landmine: bar from the floor pivot through the hands
                h = e.get("hand") or "C"
                g = pts["gripC"] if h == "C" else grips[h][0]
                piv = np.asarray(e["pivot"])
                d = g - piv
                Ld = np.linalg.norm(d)
                R = frame3(d, Z)
                e = dict(e, M=Mx(piv, R), shape=dict(length=Ld + 0.065))                    # the hands hold the very end of the sleeve, the plate is in front of them
                out.append(e)
                out.append(dict(kind="landmine_base", M=Mx(piv * np.array([1, 1, 0])), id="lmbase", shape={}))
                continue
            h = e.get("hand")
            if h:
                g, F = (grips[h] if h in "LR" else (pts["gripC"], grips["R"][1]))
                y, t, n = F[:, 0], F[:, 1], F[:, 2]
                loc = e.get("hand_R", "db")
                if h == "C" and loc in ("db", "kb"):        # both hands carry it: it points where the two hands point together
                    G = grips["L"][1]
                    y = unit(y + G[:, 0])
                    t = unit(orth(t + G[:, 1] * (1.0 if float(t @ G[:, 1]) > 0 else -1.0), y))
                if loc == "db":      # handle along thumb axis
                    R = np.stack([t, y, np.cross(t, y)], axis=1)
                elif loc == "kb":    # handle along thumb axis, bell beyond the fist
                    R = np.stack([t, np.cross(-y, t), -y], axis=1)
                elif h in "LR" and isinstance(loc, (str, tuple)) and (loc == "kb_up" or loc[0] == "kbr"):
                    # one bell by its handle: it hangs from the fist as its weight wants, until it lies on the back of the forearm
                    # ("kbr", angle): turned that far from "in line with the arm" (0) to "on the forearm" (110 degrees)
                    back = SIDES[h] * np.cross(y, t)
                    if isinstance(loc, tuple):
                        a = float(loc[1])
                    else:
                        gp = -Z + t * float(Z @ t)
                        a = math.degrees(math.atan2(float(gp @ back), float(gp @ y))) if np.linalg.norm(gp) > 0.15 else 110.0
                        a = 110.0 if a > 110.0 or a < -90.0 else a
                    d = y * math.cos(math.radians(a)) + back * math.sin(math.radians(a))
                    R = np.stack([t, np.cross(-d, t), -d], axis=1)
                elif loc == "kb_up":  # held by the horns upside down
                    R = np.stack([t, np.cross(y, t), y], axis=1)
                elif loc == "kb_hang":  # the bell hangs straight down, whatever the slant of the hands
                    xa = t if h in "LR" else unit(pts["gripR"] - pts["gripL"])
                    xa = unit(xa - Z * float(xa @ Z))
                    if e.get("turn_to"):     # (half, angle, w): the bell turns in the grip towards a direction of the room, when one hand hands it over to the other
                        half, to, w = e["turn_to"]
                        xa = xa * half
                        a = (math.radians(to) - math.atan2(float(xa[1]), float(xa[0])) + math.pi) % (2 * math.pi) - math.pi
                        xa = xa * math.cos(a * w) + np.cross(Z, xa) * math.sin(a * w)
                    R = np.stack([xa, np.cross(Z, xa), Z], axis=1)
                elif loc == "ball":
                    R = np.eye(3)
                elif loc == "bar":    # bar through both fists
                    xa = unit(pts["gripR"] - pts["gripL"])
                    za = orth(Z, xa)
                    if np.linalg.norm(za) < 1e-6:
                        za = orth(Y, xa)
                    R = np.stack([xa, np.cross(za, xa), za], axis=1)
                elif loc == "aim":    # handle across the hands (C) or along the thumb, +Y toward e["aim"]
                    xa = unit(pts["gripR"] - pts["gripL"]) if h == "C" else t
                    ya = orth(np.asarray(e["aim"]) - g, xa)
                    if np.linalg.norm(ya) < 1e-6:
                        ya = orth(Y, xa)
                    R = np.stack([xa, ya, np.cross(xa, ya)], axis=1)
                elif loc == "away":   # something wide held by its edges: its flat side faces the shoulders, its -Z points away from them (and down, as far as e["down"])
                    xa = unit(pts["gripR"] - pts["gripL"])
                    d = unit(g - 0.5 * (Hp[self.r.bi("upperarm01.L")] + Hp[self.r.bi("upperarm01.R")]))
                    q = float(e.get("down", 0.0))
                    za = -unit(orth(unit(d * (1 - q) - Z * q), xa))
                    R = np.stack([xa, np.cross(za, xa), za], axis=1)
                elif loc == "vert":   # one implement held upright by both hands
                    za = unit(grips["R"][1][:, 0] + grips["L"][1][:, 0]) * -1
                    xa = orth(X, za)
                    R = np.stack([xa, np.cross(za, xa), za], axis=1)
                else:
                    R = np.asarray(loc)
                e = dict(e)
                e["M"] = Mx(g + R @ np.asarray(e.get("off", (0, 0, 0))), R)
            out.append(e)
        return tie_rings(out)

    def _cons(self, c, spec, D, Hp, info, extra):
        kind = c[0]
        if kind == "reach_legs":
            e = max(info.get("leg_err", {}).get(sd, 0) for sd in c[2]) if info.get("leg_err") else 0
            return np.asarray(c[1]) * e * 1.02 if e > 2e-4 else np.zeros(3)
        if kind == "reach_arms":
            e = max(info.get("arm_err", {}).get(sd, 0) for sd in c[2]) if info.get("arm_err") else 0
            return np.asarray(c[1]) * e * 1.02 if e > 2e-4 else np.zeros(3)
        if kind == "com":
            target, axes, loads = c[1], c[2], c[3]
            com = info["com"]
            tot, acc = 1.0, com.copy()
            for p, m in loads:
                p = extra.get(p) if isinstance(p, str) else p
                if p is None:
                    continue
                acc = acc + m * np.asarray(p)
                tot += m
            com = acc / tot
            d = np.zeros(3)
            for a in axes:
                d[a] = (target[a] - com[a]) * 0.9
            return d
        if kind == "call":   # a frame adjusts its own targets (returns a pelvis delta, usually zero)
            return np.asarray(c[1](spec, D, Hp, info, extra), float)
        if kind == "joint":  # move pelvis so a joint coordinate hits a value
            name, axis, val = c[1], c[2], c[3]
            p = Hp[self.r.bi(name)] if name in self.r.idx else extra[name]
            d = np.zeros(3)
            d[axis] = val - p[axis]
            return d * 0.95
        return np.zeros(3)

    def _floor_gap(self, s, verts, spec, rest, j):
        """(up, signed distance to go) for a body that lies, sits or kneels on the floor.  Feet that a target holds in place do not
        count: they do not go up and down with the pelvis.  What the drawing itself lifts off the floor (a knee on the way up, the
        hips of a bridge) stays up; `rest` keeps that height for the whole solve of this phase."""
        level = (s[1] if len(s) > 1 else SKIN_FLOOR) if s[0] == "floor" else s[2]
        m = np.ones(len(verts), bool) if s[0] == "floor" else np.asarray(s[1]).copy()
        held = [sd for sd, L in (spec.get("leg") or {}).items() if isinstance(L, dict) and ("ball" in L or "ankle" in L)]
        for sd in held:
            m &= ~self._foot_mask(sd)
        for sd, A in (spec.get("arm") or {}).items():                         # (nor does an arm whose hand has its own place)
            if isinstance(A, dict) and "ua" not in A:
                m[self._arm_mask(sd)] = False
        ix = np.where(m)[0]
        h = float(self._heights(verts)[ix].min()) - level
        if j not in rest:
            pull = max(0.0, h)
            if held and h > 0:
                if not hasattr(self, "_knee_v"):
                    cols = [q for q, n in enumerate(self.r.names) if n.startswith(("lowerleg", "upperleg02", "foot", "toe"))]
                    self._knee_v = np.asarray(self.r.W[:, cols].sum(1)).ravel() > 0.5
                pull = 0.0
                for part, a, b in ((ix[self._knee_v[ix]], 0.035, 0.11), (ix[~self._knee_v[ix]], 0.10, 0.18)):
                    if len(part):
                        hp = float(verts[part, 2].min()) - level
                        q = min(1.0, max(0.0, (hp - a) / (b - a)))
                        pull = max(pull, hp * (1.0 - q * q * (3 - 2 * q)))
                pull = min(pull, h)
            rest[j] = h + self._settle_w * (max(0.0, h) - pull - h)
        return Z.copy(), rest[j] - h

    def _settle_ng(self, s, verts, extra):
        """(normal, signed distance to move along it) for one support."""
        kind = s[0]
        if kind == "floor":
            gap = s[1] if len(s) > 1 else SKIN_FLOOR
            return Z.copy(), gap - verts[:, 2].min()
        if kind == "floor_part":
            return Z.copy(), s[2] - verts[s[1], 2].min()
        if kind == "plane":
            _, p0, n, u, hu, w, hw, gap = s[:8]
            vm = self._region(s[8] if len(s) > 8 else "noarms")
            n, u, w = unit(n), unit(u), unit(w)
            rel = verts - p0
            m = (np.abs(rel @ u) < hu) & (np.abs(rel @ w) < hw) & (rel @ n > -0.25) & vm
            if not m.any():
                return None
            return n, gap - (rel[m] @ n).min()
        return None

    def _settle(self, s, verts, extra):
        kind = s[0]
        if kind == "floor":
            gap = s[1] if len(s) > 1 else SKIN_FLOOR
            return np.array([0, 0, gap - verts[:, 2].min()])
        if kind == "floor_part":  # only the given vertex mask may touch
            return np.array([0, 0, s[2] - verts[s[1], 2].min()])
        if kind == "plane":
            _, p0, n, u, hu, w, hw, gap = s[:8]
            vm = self._region(s[8] if len(s) > 8 else "noarms")
            n, u, w = unit(n), unit(u), unit(w)
            rel = verts - p0
            m = (np.abs(rel @ u) < hu) & (np.abs(rel @ w) < hw) & (rel @ n > -0.25) & vm
            if not m.any():
                return np.zeros(3)
            dmin = (rel[m] @ n).min()
            return n * (gap - dmin)
        return np.zeros(3)

    # ================================================================ HOLDS
    def hold(self, name, D, Hp, k=None):
        """Return (arm specs, equipment list, extra points) for a named hold.
        k: dict of options (grip width 'gw', implement, ...)."""
        k = k or {}
        r = self.r
        Rt = D[r.bi("spine01")]
        lat = Rt @ X
        fwd = Rt @ Y
        up = Rt @ Z
        sh = {sd: self.J(D, Hp, f"upperarm01.{sd}") for sd in "LR"}
        arms, eq, ex = {}, [], {}
        gw = k.get("gw", self.sw * 1.35)
        curl = 0.85

        def bar_grips(center, axis, width, grip="pro", pole=None, fing=None):
            for sd in "LR":
                s = SIDES[sd]
                g = center + axis * s * width / 2
                th = -s * axis if grip == "pro" else s * axis
                a = dict(grip=g, thumb=th, curl=curl)
                if pole is not None:
                    a["pole"] = pole(sd) if callable(pole) else pole
                if fing is not None:
                    a["fing"] = fing
                arms[sd] = a

        if name in ("none", "sides"):
            for sd in "LR":
                arms[sd] = dict(ua=self.arm_dir(D, (0.12, 0.02, -1), sd), elbow=k.get("elbow", 12),
                                bend=fwd, thumb="fwd", curl=0.3)
        elif name == "hips":
            for sd in "LR":
                s = SIDES[sd]
                # on the side of the hip, on the clothes: fingers forward and down, elbow out (frame of the pelvis)
                Rp, i = D[r.bi("root")], r.bi("root")
                p = Hp[i] + Rp @ (np.array([s * 0.199, 0.055, 0.075]) * self.S if not k.get("waist") else np.array([s * (0.150 if self.g == "f" else 0.168), 0.050, 0.205]) * self.S)      # waist: above the hip, out of the way of a leg that opens to the side
                arms[sd] = dict(palm=p, thumb=Rp @ np.array([0.0, 0.3, 1.0]), fing=Rp @ np.array([-s * 0.2, 0.8, -0.55]),
                                pole=Rp @ np.array([s, -0.55, 0.0]), curl=0.3)
        elif name == "fwd":
            for sd in "LR":
                arms[sd] = dict(ua=self.arm_dir(D, (0.05, 1, 0.05), sd), elbow=5, bend=up, thumb="up", curl=0.1)
        elif name == "clasp":
            c = self.lmk(D, Hp, "goblet") + fwd * 0.02
            for sd in "LR":
                s = SIDES[sd]
                arms[sd] = dict(palm=c + lat * s * 0.02, thumb=up, fing=fwd + up * 0.5,
                                pole=-up + lat * s * 0.6, curl=0.4)
        elif name == "cross":
            for sd in "LR":
                s = SIDES[sd]
                p = self.lmk(D, Hp, "chest_hi") - lat * s * 0.1 + fwd * 0.03
                arms[sd] = dict(palm=p, thumb=up, fing=-lat * s, pole=-up + fwd * 0.2, curl=0.2)
        elif name == "head":
            for sd in "LR":
                s = SIDES[sd]
                # behind the ear, the fingers cupped round the back of the head and never in it (fitted to both heads)
                Rh, m, ph = D[r.bi("head")], np.array([s, 1.0, 1.0]), 1.1
                n = np.array([-math.sin(ph), math.cos(ph), 0.0])
                f = unit(np.array([-math.cos(ph), -math.sin(ph), 0.42]))
                q = np.array([0.0875 * math.sin(ph), -0.050 - 0.0875 * math.cos(ph), self.z_head + 0.033]) + n * 0.0085
                p = self.bp(D, Hp, "head", q * m)
                arms[sd] = dict(palm=p, thumb=Rh @ (s * np.cross(f * m, n * m)), fing=Rh @ (f * m), pole=lat * s + fwd * 0.2 + up * 0.05, curl=0.64)
        elif name in ("back_bar", "smith_bar"):
            c = self.lmk(D, Hp, "back_bar")
            bar_grips(c, lat, k.get("gw", self.sw * 1.7), "pro", pole=-up * 0.9 - fwd * 0.4)
            eq.append(E("barbell" if name == "back_bar" else "smith_bar", c, Rt @ rz(0) * 0 + _bar_R(lat),
                        eid="bar", dyn=True, plates=k.get("plates", 1)))
            ex["bar"] = c
        elif name == "front_bar":
            # the bar lies on the shoulders, the fingers are hooked under it beside them, the elbows point straight ahead
            c = self.lmk(D, Hp, "rack_shelf")
            level = unit(fwd * np.array([1.0, 1.0, 0.0]))
            for sd in "LR":
                s = SIDES[sd]
                g = c + lat * s * self.rack_gw / 2
                arms[sd] = dict(grip=g, thumb=-s * lat, fing=up * 0.94 - fwd * 0.25 - lat * s * 0.28, pole=fwd * 0.5 + level * 0.5 - up * 0.22,
                                curl=0.50, wrist_to=100.0, swing=0.0)
            eq.append(E("barbell", c, _bar_R(lat), eid="bar", dyn=True, plates=k.get("plates", 1)))
            ex["bar"] = c
        elif name in ("oh_bar", "oh_pvc", "oh_bar_n"):
            mid = 0.5 * (sh["L"] + sh["R"])
            w = k.get("gw", self.sw * 2.3 if name != "oh_bar_n" else self.rack_gw)
            h = self.out(max(w / 2 - self.sw / 2, 0))
            c = mid + Z * h - fwd * 0.02 + Z * 0.0
            bar_grips(c, lat, w, "pro", pole=lambda sd: -fwd + lat * SIDES[sd] * 0.4 - Z * 0.3)
            eq.append(E("pvc" if name == "oh_pvc" else "barbell", c, _bar_R(lat), eid="bar", dyn=True,
                        plates=k.get("plates", 1)))
            ex["bar"] = c
        elif name in ("goblet", "kb_goblet"):
            c = self.lmk(D, Hp, "goblet") + (fwd * k.get("f", 0.0) + up * k.get("u", 0.0)) * self.S
            for sd in "LR":
                s = SIDES[sd]
                arms[sd] = dict(palm=c + lat * s * 0.055 + up * 0.04, thumb=up, fing=fwd * 0.6 - lat * s,
                                pole=-up + lat * s * 0.35, curl=0.35)
            if name == "goblet":
                eq.append(E("dumbbell", c, frame3(up, fwd), eid="db", dyn=True))
            else:
                eq.append(E("kettlebell", c + up * 0.05, frame3(lat, fwd), eid="kb", dyn=True))
            ex["load"] = c
        elif name == "mb_oh":            # a medicine ball held overhead in straight arms, palms on its sides
            mid = 0.5 * (sh["L"] + sh["R"])
            c = mid + Z * (math.sqrt((self.Lp * 0.985) ** 2 - (0.5 * self.sw - 0.112) ** 2) + self.girdle((0.0, 0.05, 1.0))) + fwd * 0.03      # (the shoulders go up with the arms)
            for sd in "LR":
                s = SIDES[sd]
                arms[sd] = dict(palm=c + lat * s * 0.112, thumb=-fwd, fing=Z, pole=lat * s * 0.6 + fwd * 0.8, curl=0.25)
            eq.append(E("medball", c, frame3(lat, fwd), eid="mb", dyn=True))
            ex["load"] = c
        elif name in ("medball", "plate_chest"):
            c = self.lmk(D, Hp, "goblet") + fwd * (0.04 if name == "medball" else -0.05) + up * k.get("u", 0.0) * self.S
            for sd in "LR":
                s = SIDES[sd]
                arms[sd] = dict(palm=c + lat * s * (0.114 if name == "medball" else k.get("r", 0.17) + 0.002), thumb=up, fing=fwd,     # palms on the sides of the ball (on the rim of the plate)
                                pole=-up + lat * s * 0.5, curl=0.25 if name != "medball" else 0.17)
            eq.append(E("medball", c, frame3(lat, fwd), eid="mb", dyn=True) if name == "medball" else E("plate_held", c, frame3(lat, fwd), eid="mb", dyn=True, r=k.get("r", 0.17)))
            ex["load"] = c
        elif name in ("db_side", "kb_side", "trap", "suitcase"):
            for sd in "LR":
                s = SIDES[sd]
                if name == "suitcase" and sd == "L":
                    arms[sd] = dict(ua=self.arm_dir(D, (0.12, 0.0, -1), sd), elbow=10, bend=fwd, thumb="fwd", curl=0.3)
                    continue
                spread = k.get("spread", 0.16)
                p = sh[sd] + lat * s * spread * self.S - Z * self.Lh * 0.985 + fwd * k.get("fy", 0.0)
                v = unit(p - sh[sd])
                p = sh[sd] + v * (self.Lh * 0.985 + self.girdle((Rt.T @ v) * np.array([s, 1.0, 1.0])))
                th = fwd if name != "trap" else fwd
                arms[sd] = dict(grip=p, thumb=th, pole=-fwd * 0.6 + lat * s * 0.4, curl=0.85, fing=-Z)
                kind = {"db_side": "dumbbell", "kb_side": "kettlebell", "suitcase": "kettlebell", "trap": None}[name]
                if kind:
                    eq.append(H(kind, sd, "db" if kind == "dumbbell" else "kb"))
                ex[f"grip{sd}"] = p
            if name == "trap":
                c = 0.5 * (ex["gripL"] + ex["gripR"])
                eq.append(E("trapbar", c, _bar_R(lat), eid="trap", dyn=True))
                ex["bar"] = c
        elif name in ("bar_hang", "db_front", "bar_hang_sup", "bar_hang_wide", "pvc_hang"):
            w = {"bar_hang_wide": self.sw * 2.0}.get(name, k.get("gw", self.sw * 1.15))
            mid = 0.5 * (sh["L"] + sh["R"])
            arm_ang = math.radians(k.get("arm_ang", 0.0))  # + = bar in front of shoulders
            horiz = Y * 1.0
            hd = math.sqrt(max(self.Lh ** 2 - max(w / 2 - self.sw / 2, 0) ** 2, 0.01)) * 0.99
            hd += self.girdle(Rt.T @ (horiz * math.sin(arm_ang) - Z * math.cos(arm_ang)))      # (the weight pulls the shoulders along: long arms, no bent elbows)
            c = mid - Z * hd * math.cos(arm_ang) + horiz * hd * math.sin(arm_ang)
            c = c + k.get("bar_off", np.zeros(3))
            gtype = "sup" if name == "bar_hang_sup" else "pro"
            inn = float(k.get("inner") or 0.0)           # 1: the arms hang between the knees, the elbows point back and not out
            bar_grips(c, X if k.get("world_axis", True) else lat, w, gtype,
                      pole=lambda sd: (-fwd * 0.3 + lat * SIDES[sd] * 0.6 + Z * 0.2) * (1 - inn) + (-fwd * 0.9 - lat * SIDES[sd] * 0.15) * inn)
            if name == "db_front":
                arms.clear()
                for sd in "LR":
                    s = SIDES[sd]
                    g = c + X * s * self.sw * 0.42
                    arms[sd] = dict(grip=g, thumb=-s * X, curl=0.85, pole=lat * s - fwd * 0.2)
                    eq.append(H("dumbbell", sd))
            elif not k.get("noeq"):     # noeq: same hand path, nothing held (band handles)
                eq.append(E("pvc" if name == "pvc_hang" else ("ezbar" if k.get("ez") else "barbell"), c,
                            _bar_R(X), eid="bar", dyn=True, plates=k.get("plates", 1)))
            ex["bar"] = c
        elif name == "high_pull":   # bar pulled to the lower chest, elbows high and out
            c = self.lmk(D, Hp, "chest_hi") + fwd * 0.05 - up * 0.04
            bar_grips(c, lat, k.get("gw", self.sw * 1.3), "pro", pole=lambda sd: up * 0.9 + lat * SIDES[sd] * 0.6 - fwd * 0.2)
            eq.append(E("barbell", c, _bar_R(lat), eid="bar", dyn=True, plates=k.get("plates", 1)))
            ex["bar"] = c
        elif name == "zercher":
            c = self.lmk(D, Hp, "goblet") + fwd * 0.05 - up * 0.12
            for sd in "LR":
                s = SIDES[sd]
                arms[sd] = dict(ua=self.arm_dir(D, (0.25, 0.55, -0.8), sd), elbow=125, bend=up + fwd, thumb="up", curl=0.6)
            eq.append(E("barbell", c, _bar_R(lat), eid="bar", dyn=True))
            ex["bar"] = c
        elif name in ("db_shoulder", "kb_rack"):
            for sd in "LR":
                s = SIDES[sd]
                p = sh[sd] + (fwd * 0.188 + up * 0.056 + lat * s * 0.055 if name == "db_shoulder" else fwd * 0.155 - up * 0.01 - lat * s * 0.03)     # elbow not folded past ~155 deg
                arms[sd] = dict(grip=p, thumb=-lat * s * 0.35 - fwd * 1.0, fing=up, pole=-up + fwd * 0.6 + lat * s * 0.2,      # palms in
                                curl=0.85)
                eq.append(H("dumbbell", sd) if name == "db_shoulder" else H("kettlebell", sd, "kb_up"))
        elif name in ("db_oh", "kb_oh", "db_oh1", "kb_oh1"):
            for sd in "LR":
                s = SIDES[sd]
                if name.endswith("1") and sd == "L":
                    arms[sd] = dict(ua=self.arm_dir(D, (0.9, 0.1, 0.1), sd), elbow=10, bend=fwd, thumb="fwd", curl=0.1)
                    continue
                p = sh[sd] + up * self.out(0.07) + lat * s * 0.07
                arms[sd] = dict(grip=p, thumb=-lat * s * 0.75 - fwd * 0.65, fing=up, pole=lat * s * 0.8 - fwd * 0.3, curl=0.85)      # palms half forward, half in
                kind = "dumbbell" if name.startswith("db") else "kettlebell"
                eq.append(H(kind, sd, "db" if kind == "dumbbell" else "kb_up"))
        elif name == "landmine":
            c = self.lmk(D, Hp, "goblet") + fwd * 0.03
            for sd in "LR":
                s = SIDES[sd]
                arms[sd] = dict(grip=c + lat * s * 0.02, thumb=up, fing=fwd, pole=-up + lat * s * 0.4, curl=0.85)
            ex["bar"] = c
            eq.append(_landmine(c, k.get("pivot")))
        elif name == "band_sh":
            for sd in "LR":
                s = SIDES[sd]
                p = sh[sd] + (fwd * 0.155 + up * 0.075 + lat * s * 0.035) * self.S      # handles in front of the shoulders, elbows down
                arms[sd] = dict(grip=p, thumb=-lat * s, fing=up, pole=-up + fwd * 0.25 + lat * s * 0.35, curl=0.85)
                ex[f"grip{sd}"] = p
        return arms, eq, ex

    # ================================================================ FAMILIES
    def stand(self, legs, pz=None, py=0.0, px=0.0, pel=(0, 0, 0), spine=(0, 0, 0), neck=(0, 0, 0),
              hold="none", hold2=None, mix=0.0, hk=None, arms=None, clav=None, balance="com", load=0.0, com_y=0.0,
              bar_z=None, shoulder_y=None, equip=(), planted=("L", "R"), reach=True, settle=(), wsupport=None,
              free_legs=None, post=None, level=False):
        """Generic standing family.  legs: per-side foot specs (planted) or
        FK leg specs.  pz: pelvis height (default from hk*standing).
        hold/hold2/mix: arm holds blended in hand space.  balance: 'com' keeps
        the centre of mass (with load) over the feet, 'shoulder' puts the
        shoulders over mid-foot (bar path for pulls).  level: how much a given
        height follows the law of standing (0..1)."""
        hk = 0.995 if hk is None and pz is None else hk
        z = pz if pz is not None else self._upright(legs, hk, pel, px, planted)
        if level and pz is not None and all(sd in legs and "ball" in legs[sd] and "ankle" not in legs[sd] for sd in "LR"):
            # a given height over both feet side by side (standing, landing, in the air) follows the same law, seen from the feet
            f = [np.asarray(legs[sd]["ball"], float) for sd in "LR"]
            w = _fall(abs(f[0][2] - f[1][2]), 0.0, 0.24) * _fall(abs(f[0][1] - f[1][1]), 0.03, 0.34) * _fall(abs(float(pel[0])), 25.0, 50.0) * _fall(max(abs(float(legs[sd].get("heel", 0.0))) for sd in "LR"), 4.0, 24.0)
            if w > 0:
                h0 = min(f[0][2], f[1][2]) - SOLE                        # seen from the foot that carries
                up = self._upright(legs, (z - h0) / self.pz, pel, px, ("L", "R"), z=z) - z
                z = z + up * w * float(level) * (1.0 if up > 0 else _fall(abs(f[0][2] - f[1][2]), 0.0, 0.05))

        def build():
            spec = dict(pelvis=self.P(px, py, z), pel=pel, spine=spine, neck=neck,
                        leg={k: dict(v) for k, v in legs.items()})
            if clav:
                spec["clav"] = clav
            D, Hp = self.torso(spec)
            self._hold_spec = spec
            a, eq, ex = self._holds(hold, hold2, mix, D, Hp)
            if arms:
                for sd, A in arms.items():
                    a[sd] = A(D, Hp, self) if callable(A) else A
            spec["arm"] = a
            eqs = list(eq)
            for e in equip:
                eqs.append(e(D, Hp, self, ex) if callable(e) else e)
            if post:
                post(spec, D, Hp, ex, eqs)
            return spec, [e for e in eqs if e is not None], ex

        cons = []
        planted_sides = [sd for sd in legs if "ball" in legs[sd] and sd in planted]
        if reach and planted_sides:
            cons.append(("reach_legs", -Z, planted_sides))
        if bar_z is not None:
            cons.append(("joint", "bar", 2, bar_z))
        mf = self.midfoot({k: v for k, v in legs.items() if "ball" in v}, wsupport)
        if balance == "com" and mf is not None:
            loads = [("bar", load), ("load", load), ("gripL", load / 2), ("gripR", load / 2)] if load else []
            cons.append(("com", mf + np.array([0.0, com_y, 0.0]), [1], loads))
        elif balance == "bar" and mf is not None:
            cons.append(("joint", "bar", 1, mf[1] + (shoulder_y or 0.0)))
        elif balance == "shoulder" and mf is not None:
            cons.append(("joint", "upperarm01.R", 1, mf[1] + (shoulder_y or 0.0)))
        return Frame(build, cons, settle=list(settle), planted=planted_sides)

    def _upright(self, legs, hk, pel, px, planted, z=None):
        """Height of the pelvis for a share hk of the standing height.  The height of standing on legs that are straight but not locked is what
        these legs, feet and shoes make of it, whatever the width of the stance is; the drawing's own height (0.985 stands for that) is moved by
        the difference, all of it from 0.95 on, none below 0.80.  So 0.97 are soft knees."""
        given = z is not None
        z = z if given else self.pz * hk
        q = min(1.0, max(0.0, (hk - 0.80) / 0.15))
        on = [sd for sd in legs if "ball" in legs[sd] and "ankle" not in legs[sd]]
        if q <= 0 or not on or any(callable(legs[sd]) for sd in legs if sd in planted):
            return z
        from .fam import planted_ankle
        r = self.r
        R0 = body_rot(*[float(v) for v in pel])
        an = {sd: planted_ankle(self, legs[sd], sd)[0] for sd in on}
        # the lowest part of each foot: the ball, or the heel when the toes are up
        bz = {sd: min(float(np.asarray(legs[sd]["ball"], float)[2]), float(an[sd][2]) - float(r.foot_rest[sd]["ankle"][2]) + SOLE) for sd in on}
        low = min(bz.values())
        # a foot counts as long as it is on the ground of the other one; while it is lifted it counts less and less (no sudden change)
        on_ = {sd: _fall(bz[sd] - low, 0.0, 0.07) for sd in on}
        ym = sum(on_[sd] * float(an[sd][1]) for sd in on) / sum(on_.values())
        best = None
        for sd in on:
            if on_[sd] <= 0:
                continue
            off = R0 @ (r.joint(f"upperleg01.{sd}") - r.pc_rest)
            d = r.dims[sd]
            both = min([on_[o] for o in on if o != sd], default=0.0)
            dx = (px + float(off[0]) - float(an[sd][0])) * both
            h = float(an[sd][2]) + math.sqrt(max((STAND * (d["T1"] + d["T2"])) ** 2 - dx ** 2 - (ym - float(an[sd][1])) ** 2, 0.05)) - float(off[2])
            h += 0.30 * (1.0 - on_[sd])
            best = h if best is None else min(best, h)
        e = best - z - max(0.0, 0.985 - hk) * self.pz
        # a foot on a step, a long split, a jump: the drawing knows better, the more the two differ
        # (the height of a low plate under both feet is not part of a height given as a share)
        w = _fall(abs(e - (0.0 if given or low - SOLE > 0.125 else low - SOLE)), 0.075, 0.13)
        return z + e * w * q * q * (3 - 2 * q)

    def _holds(self, h1, h2, mix, D, Hp):
        def one(h):
            if isinstance(h, tuple):
                return self.hold(h[0], D, Hp, h[1])
            return self.hold(h, D, Hp)
        a1, e1, x1 = one(h1)
        n1, n2 = [h[0] if isinstance(h, tuple) else h for h in (h1, h2)]
        self.__dict__["_clear"] = n1 in OVERHEAD and (n2 is None or n2 in OVERHEAD) or n1 in ("back_bar", "high_pull") and n2 in OVERHEAD   # (this path keeps clear of the head by itself)
        self.__dict__["_front"] = str(n1).startswith("front_")            # (it goes up from the front rack: never through the head)
        if h2 is None or mix <= 1e-6:
            return a1, e1, x1
        a2, e2, x2 = one(h2)
        # (no shortcut at mix == 1: the blended form is used up to the end so the
        # hand does not jump between the two arm descriptions on the last frame)
        # blend in hand space: resolve FK arms to positions first
        out = {}
        loop = np.zeros(3)
        if n1 == "high_pull" and n2 in OVERHEAD and mix < 1 - 1e-6:       # a snatch: the bar loops in front of the face on its way up
            u = 0.5 - math.sin(math.asin(max(-1.0, min(1.0, 1.0 - 2.0 * mix))) / 3.0)
            loop = Y * 0.17 * self.S * math.sin(math.pi * min(1.0, max(0.0, u))) ** 1.5
        if n1 == "back_bar" and n2 in OVERHEAD and mix < 1 - 1e-6:       # from the back of the neck: up behind the head
            loop = -Y * 0.11 * self.S * math.sin(math.pi * mix) ** 0.8
        for sd in set(a1) | set(a2):
            A, B = a1.get(sd), a2.get(sd)
            if A is None or B is None:
                out[sd] = A or B
                continue
            pa, pb = self._hand_point(A, D, Hp, sd), self._hand_point(B, D, Hp, sd)
            ta, tb = self._thumb_vec(A, D, sd), self._thumb_vec(B, D, sd)
            g = pa[0] * (1 - mix) + pb[0] * mix
            sh = self.J(D, Hp, f"upperarm01.{sd}")
            dg = g + loop - sh
            v, far = unit(dg), self.Lh * 0.985                             # blended paths stay within reach
            more = float(np.linalg.norm(pa[0] - sh)) * (1 - mix) + float(np.linalg.norm(pb[0] - sh)) * mix - far
            if more > 0:                                                   # (long arms take the shoulders along in both holds: here too)
                far += min(more, 0.02 + self.girdle((D[self.r.bi("spine01")].T @ v) * np.array([SIDES[sd], 1.0, 1.0])))
            g = sh + v * min(float(np.linalg.norm(dg)), far)
            o = dict(grip=g)
            o["thumb"] = unit(ta * (1 - mix) + tb * mix + 1e-6 * Y)
            o["pole"] = unit(np.asarray(A.get("pole", pa[1])) * (1 - mix) + np.asarray(B.get("pole", pb[1])) * mix)
            o["curl"] = A.get("curl", 0.5) * (1 - mix) + B.get("curl", 0.5) * mix
            if "wrist_to" in A or "wrist_to" in B:
                o["wrist_to"] = A.get("wrist_to", 60.0) * (1 - mix) + B.get("wrist_to", 60.0) * mix
                o["swing"] = A.get("swing", 1.0) * (1 - mix) + B.get("swing", 1.0) * mix
            if "fing" in A or "fing" in B:
                fa = np.asarray(A.get("fing", pa[2])); fb = np.asarray(B.get("fing", pb[2]))
                o["fing"] = _over(fa, fb, mix)
            out[sd] = o
        rack = 1e-6 < mix < 1 - 1e-6 and all("wrist_to" in a2.get(sd, {}) and "wrist_to" not in a1.get(sd, {}) for sd in "LR")
        if rack:
            u = 0.5 - math.sin(math.asin(max(-1.0, min(1.0, 1.0 - 2.0 * mix))) / 3.0)      # (the pace without the ease)
            out = self._turnover(a1, a2, 0.4 * mix + 0.6 * u)
        ex = {}
        for k in set(x1) | set(x2):
            if k in x1 and k in x2:
                ex[k] = x1[k] * (1 - mix) + x2[k] * mix
            else:
                ex[k] = x1.get(k, x2.get(k))
        # equipment: take from the hold that has it, moved with the hands
        eqs = []
        byid = {e["id"]: e for e in e1}
        for e in e2:
            byid.setdefault(e["id"], e)
        for eid, e in byid.items():
            ea = next((q for q in e1 if q["id"] == eid), None)
            eb = next((q for q in e2 if q["id"] == eid), None)
            if ea is not None and eb is not None:
                M = ea["M"].copy()
                M[:3, 3] = ea["M"][:3, 3] * (1 - mix) + eb["M"][:3, 3] * mix + loop
                Ra, Rb = ea["M"][:3, :3], eb["M"][:3, :3]
                M[:3, :3] = _blend_R(Ra, Rb, mix)
                e = dict(ea, M=M)
                if rack and eid == "bar":                                # the bar stays in the hands
                    e = H(ea["kind"], "C", "bar", eid="bar", **(ea.get("shape") or {}))
            eqs.append(e)
        return out, eqs, ex

    def _turnover(self, a1, a2, t):
        """Into the front rack (a clean): the elbows go round under the bar.  Both holds are solved; the bar goes from one place to the other, a
        little in front, while the forearms and the hands turn about it - down, forward, up, back - evenly.  -> arms by joints."""
        r = self.r
        keep = {k: dict(r.__dict__.get(k) or {}) for k in ("_twist", "_swing", "_laid")}
        sol = [r.solve(dict(self._hold_spec, arm=a))[:2] for a in (a1, a2)]
        for k, v in keep.items():
            r.__dict__[k] = v
        out = {}
        fwd = self._fwd_of(sol[0][0])
        for sd in "LR":
            hr, S, E_, W, G, F = r.hand_rest[sd], [], [], [], [], []
            for D, Hp in sol:
                Rh = np.asarray(D[r.bi(f"wrist.{sd}")], float)
                S.append(np.asarray(Hp[r.bi(f"upperarm01.{sd}")], float))
                E_.append(np.asarray(Hp[r.bi(f"lowerarm01.{sd}")], float))
                W.append(np.asarray(Hp[r.bi(f"wrist.{sd}")], float))
                G.append(W[-1] + Rh @ hr["grip"])
                F.append(Rh @ hr["F"])
            sh = S[0] * (1 - t) + S[1] * t
            fing, thumb = _over(F[0][:, 0], F[1][:, 0], t, True), unit(F[0][:, 1] * (1 - t) + F[1][:, 1] * t)
            Rh = r.hand_axes(fing, thumb, sd) @ hr["F"].T
            g = G[0] * (1 - t) + G[1] * t + fwd * 0.050 * self.S * math.sin(math.pi * t)
            fa = _over(W[0] - E_[0], W[1] - E_[1], t, True)
            L1, L2 = r.dims[sd]["L1"], r.dims[sd]["L2"]
            d = g - Rh @ hr["grip"] - sh                                      # the wrist stays where the bar wants it; the elbow comes as near to its way round as the arm allows
            n = min(max(float(np.linalg.norm(d)), abs(L1 - L2) + 0.03), (L1 + L2) * 0.996)
            u = unit(d)
            a0 = (L1 * L1 - L2 * L2 + n * n) / (2 * n)
            v = d - fa * L2
            v = v - u * float(v @ u)
            e = u * a0 + unit(v) * math.sqrt(max(L1 * L1 - a0 * a0, 0.0)) if np.linalg.norm(v) > 1e-4 else u * a0
            ua, fa = unit(e), unit(u * n - e)
            q = float(np.clip(ua @ fa, -1, 1))
            c = a1[sd].get("curl", 0.8) * (1 - t) + a2[sd].get("curl", 0.5) * t
            out[sd] = dict(ua=ua, elbow=math.degrees(math.acos(q)), bend=unit(fa - ua * q), fing=fing, thumb=thumb, curl=c)
        return out

    def _fwd_of(self, D):
        f = np.asarray(D[self.r.bi("spine01")], float) @ Y
        return unit(f * np.array([1.0, 1.0, 0.0]))

    def _hand_point(self, A, D, Hp, sd):
        """Grip point, pole and finger hint for an arm spec (resolving FK)."""
        if "grip" in A or "palm" in A:
            # no finger hint: fingers continue the reach direction (as the IK does on its own)
            g = np.asarray(A["grip"] if "grip" in A else A["palm"])
            reach = unit(g - self.J(D, Hp, f"upperarm01.{sd}"))
            return g, A.get("pole", -Y), A.get("fing", reach)
        sh = self.J(D, Hp, f"upperarm01.{sd}")
        d = self.r.dims[sd]
        ua = unit(A["ua"])
        bend = orth(A.get("bend", Y), ua)
        E_ = sh + d["L1"] * ua
        fa = rot(np.cross(ua, bend), A.get("elbow", 10)) @ ua
        return E_ + fa * (d["L2"] + 0.075), -bend, fa

    def _thumb_vec(self, A, D, sd):
        t = A.get("thumb", "fwd")
        if isinstance(t, str):
            Rt = D[self.r.bi("spine01")]
            s = SIDES[sd]
            words = {"fwd": Rt @ Y, "back": -(Rt @ Y), "up": Rt @ Z, "down": -(Rt @ Z), "out": Rt @ X * s,
                     "in": -(Rt @ X) * s, "sup": Rt @ X * s, "pro": -(Rt @ X) * s, "neutral": Rt @ Y}
            return words[t]
        return np.asarray(t, float)


def frame3(xaxis, yhint):
    x = unit(xaxis)
    y = orth(yhint, x)
    return np.stack([x, y, np.cross(x, y)], axis=1)


def _over(a, b, t, always=False):
    """From one direction of the hand to another; when they are nearly opposite (a clean: from hanging under the bar to lying on the shoulders)
    the hand goes round the bar: down, forward, up and back, instead of turning over in one picture."""
    a, b = unit(np.asarray(a, float)), unit(np.asarray(b, float))
    if float(a @ b) > -0.2 and not always:
        return unit(a * (1 - t) + b * t)
    pa, pb = math.atan2(a[2], a[1]), math.atan2(b[2], b[1])
    while pb < pa:
        pb += 2 * math.pi
    p, x = pa + (pb - pa) * t, float(a[0]) * (1 - t) + float(b[0]) * t
    m = math.sqrt(max(1.0 - x * x, 0.05))
    return unit(np.array([x, m * math.cos(p), m * math.sin(p)]))


def _bar_R(axis):
    """Rotation whose local X is the given bar axis, local Z roughly up."""
    x = unit(axis)
    z = orth(Z, x)
    if np.linalg.norm(z) < 1e-6:
        z = orth(Y, x)
    return np.stack([x, np.cross(z, x), z], axis=1)


def _blend_R(Ra, Rb, t):
    from .rig import slerp_rot
    return slerp_rot(Rb @ Ra.T, t) @ Ra


def _landmine(c, pivot=None):
    pivot = np.array([0, 1.6, 0.06]) if pivot is None else np.asarray(pivot)
    d = c - pivot
    L = np.linalg.norm(d)
    x = d / L
    R = frame3(x, Z)
    # bar from the pivot through the hands; sleeve end beyond the hands
    return E("landmine_bar", pivot, R, eid="lm", dyn=True, length=L + 0.065)
