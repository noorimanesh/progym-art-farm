"""Pure-numpy posing and skinning of the MakeHuman default skeleton.

Coordinates: metres, Z up, the character faces +Y, its right side is +X.
Side sign s: right = +1, left = -1.

A pose spec is a dict (see Rig.solve).  Limbs are solved with analytic
two-bone IK and pole vectors; hands and feet get full orientation frames.
Skinning is linear blend skinning with the MakeHuman default weights.
"""
import math

import numpy as np

from . import body_model

X = np.array([1.0, 0, 0])
Y = np.array([0, 1.0, 0])
Z = np.array([0, 0, 1.0])
SIDES = {"L": -1, "R": 1}


TWIST = 100.0       # a forearm turns this far from the neutral grip either way (degrees)
WRIST = 86.0        # and a wrist bends this far


def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v * 0


def orth(v, axis):
    v = np.asarray(v, dtype=float)
    a = unit(axis)
    return unit(v - a * np.dot(v, a))


def rot(axis, deg):
    a = unit(axis)
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    x, y, z = a
    C = 1 - c
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def rot_between(a, b):
    a, b = unit(a), unit(b)
    c = np.cross(a, b)
    s = np.linalg.norm(c)
    d = float(np.dot(a, b))
    if s < 1e-8:
        if d > 0:
            return np.eye(3)
        p = orth(X if abs(a[0]) < 0.9 else Y, a)
        return rot(p, 180)
    return rot(c, math.degrees(math.atan2(s, d)))


def frame(a, b):
    """Orthonormal frame with first axis a and second axis in the a-b plane."""
    a = unit(a)
    b = orth(b, a)
    return np.stack([a, b, np.cross(a, b)], axis=1)


def body_rot(pitch=0.0, roll=0.0, yaw=0.0):
    """pitch + = top tips forward (+Y); roll + = top tips to the right (+X);
    yaw + = turn to the right (front toward +X)."""
    return rot(Z, -yaw) @ rot(X, -pitch) @ rot(Y, roll)


def slerp_rot(R, t):
    """Fraction t of rotation R (axis-angle scaling)."""
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1) / 2))))
    if ang < 1e-6:
        return np.eye(3)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.linalg.norm(axis) < 1e-9:
        w, V = np.linalg.eig(R)
        axis = np.real(V[:, np.argmin(abs(w - 1))])
    return rot(axis, ang * t)


SEG_MASS = {  # fraction of body mass, approximate
    "head": 0.081, "trunk": 0.497, "ua": 0.028, "fa": 0.016, "hand": 0.006,
    "thigh": 0.1, "shin": 0.0465, "foot": 0.0145,
}


ARM_OUT = 0.982         # what counts as a straight arm that holds something (share of its full length)


class Rig:
    def __init__(self, gender):
        d = body_model.load(gender)
        self.gender = gender
        self.verts = d["verts"].astype(np.float64)
        self.faces = d["faces"]
        self.H = d["heads"].astype(np.float64)
        self.T = d["tails"].astype(np.float64)
        self.P = d["parents"]
        self.names = [str(n) for n in d["names"]]
        self.W = d["W"].astype(np.float32)
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.nb = len(self.names)
        J = self.joint
        self.pc_rest = 0.5 * (J("upperleg01.L") + J("upperleg01.R"))
        self.dims = {}
        for sd in "LR":
            S, E, Wr = J(f"upperarm01.{sd}"), J(f"lowerarm01.{sd}"), J(f"wrist.{sd}")
            Hp, K, A = J(f"upperleg01.{sd}"), J(f"lowerleg01.{sd}"), J(f"foot.{sd}")
            self.dims[sd] = dict(L1=np.linalg.norm(E - S), L2=np.linalg.norm(Wr - E),
                                 T1=np.linalg.norm(K - Hp), T2=np.linalg.norm(A - K))
        self.hand_rest = {sd: self._hand_frame_rest(sd) for sd in "LR"}
        self.foot_rest = {sd: self._foot_rest(sd) for sd in "LR"}
        v = self.verts
        self.height = v[:, 2].max()
        self.shoulder_w = abs(J("upperarm01.R")[0] - J("upperarm01.L")[0])
        self.hip_w = abs(J("upperleg01.R")[0] - J("upperleg01.L")[0])
        self.pelvis_h = self.pc_rest[2]
        # children lists for FK
        self.order = list(range(self.nb))  # names are stored topologically

    # ------------------------------------------------------------------ rest
    def joint(self, name):
        return self.H[self.idx[name]].copy()

    def _hand_frame_rest(self, sd):
        J = self.joint
        s = SIDES[sd]
        w = J(f"wrist.{sd}")
        k2, k5 = J(f"finger2-1.{sd}"), J(f"finger5-1.{sd}")
        km = J(f"finger3-1.{sd}")
        y = unit(km - w)
        t = orth(k2 - k5, y)
        F = self.hand_axes(y, t, sd)
        kmid = 0.5 * (k2 + k5)
        n = F[:, 2]
        # grip centre (where a bar sits in a closed fist) and palm contact
        grip = kmid + 0.034 * n - 0.004 * y
        palm = w + 0.55 * (kmid - w) + 0.028 * n
        return dict(F=F, grip=grip - w, palm=palm - w, wrist=w)

    @staticmethod
    def hand_axes(y, t, sd):
        """Hand frame: y fingers, t thumb side, n palm normal (out of palm)."""
        y = unit(y)
        k = np.linalg.norm(np.asarray(t, float) - y * (np.asarray(t, float) @ y)) / max(np.linalg.norm(t), 1e-9)
        if not k > 0.02:        # thumb along the fingers: the frame would be flat and the hand would vanish; thumb in instead
            t = np.array([-1.0 if sd == "R" else 1.0, 0.0, 0.15])
            if abs(unit(t) @ y) > 0.98:
                t = np.array([0.0, 0.0, 1.0])
        t = orth(t, y)
        n = np.cross(y, t) * (1 if sd == "L" else -1)
        return np.stack([y, t, n], axis=1)

    def _foot_rest(self, sd):
        J = self.joint
        a = J(f"foot.{sd}")
        ball = 0.5 * (J(f"toe1-1.{sd}") + J(f"toe5-1.{sd}"))
        ball[2] = 0.0
        heel_idx = np.where((np.abs(self.verts[:, 0] - a[0]) < 0.05) & (self.verts[:, 2] < 0.05))[0]
        heel_y = self.verts[heel_idx, 1].min()
        heel = np.array([a[0], heel_y, 0.0])
        fwd = unit(np.array([ball[0] - a[0], ball[1] - a[1], 0]))
        F = np.stack([fwd, np.cross(Z, fwd), Z], axis=1)  # fwd, left-ish, up
        toe_tip = self.verts[np.abs(self.verts[:, 0] - ball[0]) < 0.05][:, 1].max()
        return dict(F=F, ankle=a, ball=ball, heel=heel, toe_len=toe_tip - ball[1])

    # ------------------------------------------------------------ helpers
    def bi(self, name):
        return self.idx[name]

    # ---------------------------------------------------------------- solve
    def solve(self, spec):
        """spec keys (all optional except pelvis):
        pelvis: xyz of pelvis centre (midpoint of hip joints)
        pel: (pitch, roll, yaw) of pelvis, degrees
        spine: (flex, side, twist) total over the lumbar/thoracic chain
        neck: (flex, side, twist)
        clav: {'L': (elev, protract)}  added to automatic shoulder girdle motion
        arm: {'L': dict(grip=xyz | palm=xyz | wrist=xyz, thumb=dir, fing=dir,
                        pole=dir, curl=0..1, ua=dir, elbow=deg, bend=dir)}
        leg: {'L': dict(ball=xyz, yaw=deg, heel=deg, pole=dir) or
                   dict(ankle=xyz, fdir=dir, fup=dir, pole=dir) or
                   dict(thigh=dir, knee=deg, kbend=dir, fdir=dir, fup=dir),
                   toe=deg}
        """
        nb = self.nb
        Dloc = {}  # explicit world-rotation overrides by bone index
        lay = spec.get("lay", self.__dict__.get("lay"))          # somebody who lies on the back comes to rest on it: (neck, trunk), see Ctx._lie
        pel_ = spec.get("pel", (0, 0, 0))
        R0 = body_rot(pel_[0] + (lay[1] if lay else 0.0), pel_[1], pel_[2])
        if spec.get("twist"):           # turn about the body's own long axis (rotation push-up, T push-up)
            R0 = R0 @ rot(Z, float(spec["twist"]))
        D = np.repeat(np.eye(3)[None], nb, axis=0)
        Hp = np.zeros((nb, 3))
        pelvis = np.asarray(spec["pelvis"], dtype=float)
        info = {"ik_err": 0.0}

        sp = spec.get("spine", (0, 0, 0))
        nk = spec.get("neck", (0, 0, 0))
        sec = getattr(self, "sec_offsets", None)       # v4 secondary motion (templates._secondary)
        if sec is not None:
            sp = tuple(float(a) + b for a, b in zip(sp, sec[0]))
            nk = tuple(float(a) + b for a, b in zip(nk, sec[1]))
        spine_frac = {"spine05": 0.16, "spine04": 0.2, "spine03": 0.22, "spine02": 0.22, "spine01": 0.2}
        twist_frac = {"spine05": 0.1, "spine04": 0.15, "spine03": 0.2, "spine02": 0.25, "spine01": 0.3}
        neck_frac = {"neck01": 0.3, "neck02": 0.3, "neck03": 0.2, "head": 0.2}
        local = {}
        for b, f in spine_frac.items():
            local[b] = body_rot(sp[0] * f, sp[1] * f, sp[2] * twist_frac[b])
        bow, tuck = (max(0.0, lay[0]), max(0.0, -lay[0])) if lay else (0.0, 0.0)      # the neck bends forward / the head slides back and the face stays level
        tuck_frac = {"neck01": -0.6, "neck02": -0.4, "neck03": 0.0, "head": 0.85}
        for b, f in neck_frac.items():
            local[b] = body_rot((nk[0] + bow) * f + tuck * tuck_frac[b], nk[1] * f, nk[2] * f)

        def fk(upto=None):
            for i in range(nb):
                p = self.P[i]
                name = self.names[i]
                if p < 0:
                    D[i] = R0
                    Hp[i] = pelvis + R0 @ (self.H[i] - self.pc_rest)
                    continue
                Hp[i] = Hp[p] + D[p] @ (self.H[i] - self.H[p])
                if i in Dloc:
                    D[i] = Dloc[i]
                elif name in local:
                    D[i] = D[p] @ local[name]
                else:
                    D[i] = D[p]

        fk()
        arms = spec.get("arm", {})
        legs = spec.get("leg", {})
        clav = spec.get("clav", {})
        torso_R = D[self.bi("spine01")].copy()
        pelvis_R = R0

        # ---------------- legs
        for sd, L in legs.items():
            self._solve_leg(sd, L, D, Hp, Dloc, pelvis_R, info)
        # ---------------- arms (two passes: girdle depends on arm direction)
        for sd, A in arms.items():
            s = SIDES[sd]
            ce, cp = clav.get(sd, (0.0, 0.0))
            auto_e, auto_p = 0.0, 0.0
            for it in range(2):
                ic = self.bi(f"clavicle.{sd}")
                Rc = body_rot(0, 0, 0)
                # elevation: rotate about the torso forward axis; protraction about up
                e, pr = ce + auto_e, cp + auto_p
                Rc = rot(torso_R @ Y, -s * e) @ rot(torso_R @ Z, s * pr)
                Dloc[ic] = Rc @ torso_R
                Dloc[self.bi(f"shoulder01.{sd}")] = Dloc[ic]
                fk()
                S_now = Hp[self.bi(f"upperarm01.{sd}")].copy()
                if it == 0:
                    S_low, B = S_now, A
                elif spec.get("lock", True):
                    B = self._lockout(sd, A, S_low, S_now, auto_e, info)
                ua_dir = self._solve_arm(sd, B, D, Hp, Dloc, torso_R, info)
                fk()
                loc = torso_R.T @ ua_dir
                elev = math.degrees(math.asin(max(-1, min(1, loc[2]))))
                auto_e = float(np.clip(0.3 * (elev + 15), 0, 22))
                auto_p = float(np.clip(12 * loc[1], -6, 10))
        fk()
        # fingers / toes
        for sd, A in arms.items():
            cu = A.get("curl", 0.0)
            if "palm" in A and cu < 0.15:
                q = min(1.0, max(0.0, (cu - 0.12) / 0.03))          # (a hand that comes off its surface: the fingers bend without a snap)
                cu = -0.14 + 0.29 * q * q * (3 - 2 * q)             # flat hand on a surface: fingers straight, not curled into it
            self._curl(sd, cu, D, Dloc, A.get("thumb_curl", -0.7 if "palm" in A else None))
        for sd, L in legs.items():
            pass
        fk()
        self._last = (D.copy(), Hp.copy())
        info["com"] = self.com(D, Hp)
        return D.copy(), Hp.copy(), info

    def _lockout(self, sd, A, S0, S1, e, info):
        """A straight arm overhead stays straight: raising the arm lifts the shoulder by some centimetres, and a grip that was
        meant at arm's length goes up with it (instead of leaving the elbow bent).  A hand that is only held out from the body
        ("free", see fam.arm_ik) and is nearly at arm's length goes out until the arm is straight."""
        ss = lambda x, a, b: (lambda q: q * q * (3 - 2 * q))(min(1.0, max(0.0, (x - a) / (b - a))))
        hr, dm = self.hand_rest[sd], self.dims[sd]
        key = "grip" if "grip" in A else "palm"
        if A.get("free") and key in A and "ua" not in A:
            full = dm["L1"] + dm["L2"] + float(hr[key] @ hr["F"][:, 0])
            T = np.asarray(A[key], float)
            v = T - S0
            d = float(np.linalg.norm(v))
            # (a flat hand at three quarters of the arm lies on the body: crossed arms, a hand on the other shoulder)
            w = (ss(d / full, 0.70, 0.93) if key == "grip" else ss(d / full, 0.79, 0.96)) * float(A["free"])
            if w > 0:
                go = (S1 + v / d * min(max(d, ARM_OUT * full), 0.99 * full) - T) * w
                info.setdefault("arm_shift", {})[sd] = go
                return dict(A, **{key: T + go})
        if "grip" not in A or "ua" in A or e < 9:
            return A
        full = dm["L1"] + dm["L2"] + float(hr["grip"] @ hr["F"][:, 0])
        T = np.asarray(A["grip"], float)
        w = ss(np.linalg.norm(T - S0) / full, 0.86, 0.94) * ss(e, 9, 17)
        if w <= 0:
            return A
        d = (S1 - S0) * w
        info.setdefault("arm_shift", {})[sd] = d
        return dict(A, grip=T + d)

    # ------------------------------------------------------------- limbs
    def _ik(self, S, T, L1, L2, pole):
        d_vec = T - S
        d = np.linalg.norm(d_vec)
        dmax, dmin = (L1 + L2) * 0.9995, abs(L1 - L2) + 1e-3
        err = max(0.0, d - dmax)
        dc = min(max(d, dmin), dmax)
        u = unit(d_vec)
        a = (L1 * L1 - L2 * L2 + dc * dc) / (2 * dc)
        h = math.sqrt(max(0.0, L1 * L1 - a * a))
        q = orth(pole, u)
        if np.linalg.norm(q) < 1e-6:
            q = orth(Z if abs(u[2]) < 0.9 else Y, u)
        E = S + a * u + h * q
        Tc = S + dc * u
        return E, Tc, err

    def _solve_arm(self, sd, A, D, Hp, Dloc, torso_R, info):
        s = SIDES[sd]
        dm = self.dims[sd]
        S = Hp[self.bi(f"upperarm01.{sd}")]
        hr = self.hand_rest[sd]
        Sr, Er, Wr = self.joint(f"upperarm01.{sd}"), self.joint(f"lowerarm01.{sd}"), self.joint(f"wrist.{sd}")
        turned = (self.__dict__.get("_force_hand") or {}).get(sd)              # how the hand turns through the clip is already known (render3._calm_turns)
        if "ua" in A:  # forward kinematic spec
            ua = unit(A["ua"])
            bend = orth(A.get("bend", torso_R @ Y), ua)
            if np.linalg.norm(bend) < 1e-6:
                bend = orth(torso_R @ Y, ua)
            E = S + dm["L1"] * ua
            fa = rot(np.cross(ua, bend), A.get("elbow", 10)) @ ua
            Wt = E + dm["L2"] * fa
            pole = -bend
            fing = A.get("fing", fa)
            thumb = self._thumb(A.get("thumb", "neutral"), sd, fa, ua, bend, torso_R)
            Fh = self.hand_axes(fing, thumb, sd) if turned is None else self.hand_from(sd, S, E, Wt, pole, *turned)
        else:
            pole = A.get("pole", torso_R @ (-Y))
            target0 = A.get("grip", A.get("palm", A.get("wrist")))
            thumb = self._thumb(A.get("thumb", torso_R @ Y), sd, unit(target0 - S), None, None, torso_R)
            fing = A.get("fing")
            target = A.get("grip", A.get("palm", A.get("wrist")))
            key = "grip" if "grip" in A else ("palm" if "palm" in A else "wrist")
            fa_guess = unit(target - S)
            for turn in range(2):
                for step in range(16):
                    if turned is not None:
                        E, Wc, err = self._ik(S, target if step == 0 and turn == 0 else Wt, dm["L1"], dm["L2"], pole)
                        Fh = self.hand_from(sd, S, E, Wc, pole, *turned)
                    else:
                        Fh = self.hand_axes(fing if fing is not None else fa_guess, thumb, sd)
                        if fing is not None:
                            Fh = self._wrist(Fh, fa_guess, key, sd, A.get("wrist_to", 60.0), A.get("wrist_max", WRIST + 6))
                    Rh = Fh @ hr["F"].T
                    Wt = target - (Rh @ hr[key] if key != "wrist" else 0) - (Rh @ (hr["palm"] - hr["grip"]) * A["flat"] if "flat" in A else 0)     # flat: a fist that opens to a palm
                    if A.get("free", 0.0) > 0.5:         # held out from the body: straight, but the elbow is not locked
                        dw = float(np.linalg.norm(Wt - S))
                        if dw > 0.990 * (dm["L1"] + dm["L2"]):
                            Wt = S + (Wt - S) * (0.990 * (dm["L1"] + dm["L2"]) / dw)
                    E, Wc, err = self._ik(S, Wt, dm["L1"], dm["L2"], pole)
                    fa_new = unit(Wc - E)
                    off = float(fa_new @ fa_guess)
                    if step < 3:
                        fa_guess = fa_new
                    else:                       # an arm folded in front of the body jumps between two answers: go half way
                        fa_guess = unit(fa_new + fa_guess) if off > -0.9 else fa_new
                    if step >= 2 and off > 0.9995:
                        break
                if turn == 0:
                    new = self._elbow(sd, S, Wt, Fh, pole, dm, torso_R, fing is not None, A.get("swing", 1.0))
                    if new is None:
                        break
                    pole = new
            if key == "palm" and fing is not None and turned is None:
                Fh, Wt = self._lay(sd, S, target, Fh, pole, dm, hr)
        E, Wc, err = self._ik(S, Wt, dm["L1"], dm["L2"], pole)
        info["ik_err"] = max(info["ik_err"], err)
        info.setdefault("arm_err", {})[sd] = err
        Rh = Fh @ hr["F"].T
        # upper arm
        a1, f1, Rua, Rh_hinge, ang = self._hinge(sd, S, E, Wc, pole, Fh)
        if "ua" in A and abs(ang) > TWIST:           # a free hand turns no further than the forearm can take it
            Rb = rot(f1, math.copysign(TWIST, ang) - ang)
            Fh, Rh, ang = Rb @ Fh, Rb @ Rh, math.copysign(TWIST, ang)
        for b in ("upperarm01", "upperarm02"):
            Dloc[self.bi(f"{b}.{sd}")] = Rua
        # shoulder01 bone: half-way between clavicle and arm for smoother deltoid
        ic = self.bi(f"clavicle.{sd}")
        Dloc[self.bi(f"shoulder01.{sd}")] = Dloc.get(ic, torso_R)
        # forearm twist near +-180 degrees: keep the branch closest to the
        # previous solve so the forearm does not spin round between frames
        last = getattr(self, "_twist", {}).get(sd)
        if last is not None:
            for alt in (ang + 360.0, ang - 360.0):
                if abs(alt) <= 200 and abs(alt - last) < abs(ang - last):
                    ang = alt
        self.__dict__.setdefault("_twist", {})[sd] = ang
        Dloc[self.bi(f"lowerarm01.{sd}")] = rot(f1, ang * 0.3) @ Rh_hinge
        Dloc[self.bi(f"lowerarm02.{sd}")] = rot(f1, ang * 0.8) @ Rh_hinge
        Dloc[self.bi(f"wrist.{sd}")] = Rh
        return a1

    def _wrist(self, Fh, fa, key, sd, to=60.0, most=WRIST + 6):
        """The hand as asked for, within the reach of the wrist.  A fist round a handle may turn about the handle: at most 60
        degrees away from the line of the forearm.  A flat palm may turn on its surface: until the wrist bends no more than it can."""
        y, t, n = Fh[:, 0], Fh[:, 1], Fh[:, 2]
        if key == "grip":
            q = fa - t * float(fa @ t)
            m = float(np.linalg.norm(q))
            if m < 0.25:
                return Fh
            q = q / m
            a = math.degrees(math.atan2(float(np.dot(np.cross(q, y), t)), float(q @ y)))
            lim = to + (180.0 - to) * min(1.0, max(0.0, (0.5 - m) / 0.25))          # (a forearm along the handle: any way round)
            if abs(a) <= lim:
                return Fh
            return self.hand_axes(rot(t, math.copysign(lim, a)) @ q, t, sd)
        if key == "palm":
            be = math.degrees(math.acos(max(-1.0, min(1.0, float(fa @ y)))))
            if be <= most:
                return Fh
            q = fa - n * float(fa @ n)
            m = float(np.linalg.norm(q))
            if m < 0.12:
                return Fh
            q = q / m
            a = math.degrees(math.atan2(float(np.dot(np.cross(y, q), n)), float(y @ q)))
            c = math.cos(math.radians(most)) / m                      # the turn at which the bend is just allowed
            lim = math.degrees(math.acos(max(-1.0, min(1.0, c))))
            w = min(1.0, max(0.0, (m - 0.12) / 0.22))                      # (hardly any turn while the forearm stands upright on the hand, all of it when it leans)
            turn = max(0.0, abs(a) - lim) * w * w * (3 - 2 * w)
            R = rot(n, math.copysign(turn, a))
            return np.stack([R @ y, R @ t, n], axis=1)
        return Fh

    def _lay(self, sd, S, target, Fh, pole, dm, hr):
        """A flat palm keeps its place and its surface; when the forearm would be wrung, the hand turns on the surface until the
        forearm can take it."""
        n = Fh[:, 2]

        def at(d):
            F = rot(n, d) @ Fh
            Wt = target - F @ hr["F"].T @ hr["palm"]
            E, Wc, _ = self._ik(S, Wt, dm["L1"], dm["L2"], pole)
            _, f1, _, _, tw = self._hinge(sd, S, E, Wc, pole, F)
            be = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(f1, F[:, 0]))))))
            return F, Wt, (max(0.0, abs(tw) - TWIST - 8) / 14.0) ** 2 + (max(0.0, be - max(WRIST, be0)) / 10.0) ** 2, abs(tw)
        be0 = 0.0
        F0, W0, c0, tw0 = at(0.0)
        be0 = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(unit(self._ik(S, W0, dm["L1"], dm["L2"], pole)[1] - self._ik(S, W0, dm["L1"], dm["L2"], pole)[0]), F0[:, 0]))))))
        mem = self.__dict__.setdefault("_laid", {})
        if tw0 <= TWIST + 8:
            mem[sd] = 0.0
            return F0, W0
        last = mem.get(sd, 0.0)
        cost = lambda d: at(d)[2] + (d / 75.0) ** 2 + ((d - last) / 80.0) ** 2
        _, d = min((cost(float(q)), float(q)) for q in range(-170, 171, 10))
        st = 5.0
        while st > 0.4:
            _, d = min((cost(q), q) for q in (d - st, d, d + st))
            st *= 0.5
        mem[sd] = d
        return at(d)[:2]

    def _hinge(self, sd, S, E, Wc, pole, Fh):
        """(upper arm direction, forearm direction, rotation of the upper arm, of the forearm as a hinge, and how far the
        forearm then has to twist to bring the hand to Fh)."""
        hr = self.hand_rest[sd]
        Sr, Er, Wr = self.joint(f"upperarm01.{sd}"), self.joint(f"lowerarm01.{sd}"), self.joint(f"wrist.{sd}")
        a0, b0 = unit(Er - Sr), orth(Wr - Er, unit(Er - Sr))
        a1 = unit(E - S)
        b1 = orth(Wc - E, a1)
        if np.linalg.norm(b1) < 1e-6:
            b1 = orth(-np.asarray(pole, float), a1)
        n0, n1 = np.cross(a0, b0), np.cross(a1, b1)
        f0, f1 = unit(Wr - Er), unit(Wc - E)
        R = frame(f1, np.cross(n1, f1)) @ frame(f0, np.cross(n0, f0)).T
        t_hinge = orth(R @ orth(hr["F"][:, 1], f0), f1)
        t_goal = orth(Fh[:, 1], f1)
        ang = math.degrees(math.atan2(np.dot(np.cross(t_hinge, t_goal), f1), np.dot(t_hinge, t_goal)))
        return a1, f1, frame(a1, b1) @ frame(a0, b0).T, R, ang

    def hand_rel(self, sd, S, E, Wc, pole, Fh):
        """How a hand is held against its own forearm: the twist of the forearm (degrees, 0 = thumb in line with the bend of the elbow)
        and the bend of the wrist (rotation vector in the axes of the straight hand)."""
        _, f1, _, _, ang = self._hinge(sd, S, E, Wc, pole, Fh)
        F0 = self.hand_axes(f1, orth(Fh[:, 1], f1), sd)
        M = F0.T @ Fh
        w = np.array([M[2, 1] - M[1, 2], M[0, 2] - M[2, 0], M[1, 0] - M[0, 1]]) * 0.5
        sn, cs = float(np.linalg.norm(w)), (float(np.trace(M)) - 1) / 2
        return ang, (w / sn * math.atan2(sn, cs) if sn > 1e-6 else np.zeros(3))

    def hand_from(self, sd, S, E, Wc, pole, tw, bend):
        """The other way round: the axes of the hand from the twist of the forearm and the bend of the wrist."""
        f1 = unit(Wc - E)
        F1 = self.hand_axes(f1, orth(Y if abs(f1[1]) < 0.9 else Z, f1), sd)
        ang = self._hinge(sd, S, E, Wc, pole, F1)[4]
        F0 = self.hand_axes(f1, rot(f1, tw - ang) @ F1[:, 1], sd)
        a = float(np.linalg.norm(bend))
        return F0 @ rot(bend, math.degrees(a)) if a > 1e-6 else F0

    def _elbow(self, sd, S, Wt, Fh, pole, dm, torso_R, bent, part=1.0):
        """The elbow swings about the line from the shoulder to the wrist, away from where it was asked to be, as far as the
        forearm needs to hold the hand like this without being wrung (or the wrist without being broken).  None = fine."""
        ax = np.asarray(Wt, float) - S
        n = float(np.linalg.norm(ax))
        if n < 1e-6:
            return None
        ax = ax / n
        held = (self.__dict__.get("_force_el") or {}).get(sd)
        if held is not None and np.linalg.norm(orth(held, ax)) > 0.05:      # the way of this elbow through the clip is already known (render3._calm_elbows)
            return unit(orth(held, ax))
        if part < 1e-3 or not getattr(self, "swing", True):
            return None
        p0 = orth(pole, ax)
        if np.linalg.norm(p0) < 1e-6:
            return None
        s = SIDES[sd]
        inner = 0.06 + max(0.0, -s * float((torso_R.T @ (np.asarray(Wt, float) - S))[0]))

        def bad(d):
            p = rot(ax, d) @ p0
            E, Wc, _ = self._ik(S, Wt, dm["L1"], dm["L2"], p)
            _, f1, _, _, tw = self._hinge(sd, S, E, Wc, p, Fh)
            be = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(f1, Fh[:, 0])))))) if bent else 0.0
            c = (max(0.0, abs(tw) - TWIST) / 14.0) ** 2 + (max(0.0, be - WRIST) / 10.0) ** 2
            q = torso_R.T @ (E - S)                       # an elbow inside the trunk is no way out
            c += (max(0.0, -s * q[0] - 0.05) / 0.03) ** 2 * (1.0 if -0.14 < q[1] < 0.13 and q[2] < 0.05 else 0.0)
            c += (max(0.0, -s * q[0] - inner) / 0.04) ** 2       # nor one that crosses to the other side while the hand does not
            c += (max(0.0, min(0.045, S[2] - 0.02, Wt[2]) - E[2]) / 0.03) ** 2     # nor one in the floor
            return c
        was = (self.__dict__.get("_phase_el") or {}).get(sd)
        was = orth(was, ax) if was is not None else None
        if was is not None and np.linalg.norm(was) > 0.25:              # between two phases of a clip an elbow never jumps to the other side of the arm
            was, lim = unit(was), float(self.__dict__.get("_phase_lim", 180.0))

            def leap(d):
                v = unit(rot(ax, d) @ p0)
                return max(0.0, math.degrees(math.acos(max(-1.0, min(1.0, float(v @ was))))) - lim)
        else:
            leap = lambda d: 0.0
        l0 = leap(0.0)
        if bad(0.0) < 0.02 and l0 <= 0.0:
            self.__dict__.setdefault("_swing", {})[sd] = 0.0
            return None
        last = self.__dict__.setdefault("_swing", {}).get(sd, 0.0)
        cost = lambda d: bad(d) + (d / 55.0) ** 2 + ((d - last) / 70.0) ** 2 + (leap(d) / 6.0) ** 2
        g = [(cost(d), d) for d in range(-150, 151, 10)]
        _, d = min(g)
        st = 5.0
        while st > 0.3:
            _, d = min((cost(x), x) for x in (d - st, d, d + st))
            st *= 0.5
        self._swing[sd] = d
        if l0 > 0.0 or leap(d) > 0.0:
            self.__dict__.setdefault("_held_el", set()).add(sd)
        return rot(ax, d * part) @ p0

    def note_elbows(self, pose, dt, fast=False):
        """After a phase of a clip: where the elbows are now (see _elbow), and that this pose keeps them when it is solved again."""
        el = {}
        for sd in "LR":
            S, E, W = (pose.Hp[self.bi(f"{n}.{sd}")] for n in ("upperarm01", "lowerarm01", "wrist"))
            v = orth(E - S, unit(W - S)) if np.linalg.norm(W - S) > 1e-6 else np.zeros(3)
            el[sd] = v / max(float(np.linalg.norm(v)), 1e-9) if np.linalg.norm(v) > 0.02 else None
            A = (pose.info.get("spec") or {}).get("arm", {}).get(sd)
            if el[sd] is not None and sd in self.__dict__.get("_held_el", ()) and isinstance(A, dict) and "ua" not in A:
                A["pole"], A["swing"] = el[sd].copy(), 0.0
        self._phase_el, self._held_el = el, set()
        self._phase_lim = min(180.0, max(34.0, 46.0 * dt / 0.05) * (1.5 if fast else 1.0))

    @staticmethod
    def _thumb(spec, sd, fa, ua, bend, torso_R):
        """Thumb direction from a vector or a name: neutral (hammer), sup
        (palm forward/up, thumb lateral), pro (thumb medial), or a body
        direction word fwd/back/up/down/in/out."""
        s = SIDES[sd]
        if not isinstance(spec, str):
            return np.asarray(spec, dtype=float)
        lat = torso_R @ (s * X)
        words = {"fwd": torso_R @ Y, "back": torso_R @ -Y, "up": torso_R @ Z, "down": torso_R @ -Z,
                 "out": lat, "in": -lat, "sup": lat, "pro": -lat}
        if spec == "neutral":
            if ua is not None and bend is not None:
                n = np.cross(ua, bend)
                v = np.cross(n, fa)
                if np.linalg.norm(v) > 1e-6:
                    return unit(v)
            return torso_R @ Y
        return words[spec]

    def _curl(self, sd, c, D, Dloc, thumb_c=None):
        s = SIDES[sd]
        Rh = Dloc.get(self.bi(f"wrist.{sd}"))
        if Rh is None:
            return
        F = Rh @ self.hand_rest[sd]["F"]
        y, t, n = F[:, 0], F[:, 1], F[:, 2]
        k = np.cross(y, n)
        angs = (62 * c, 88 * c, 58 * c)
        for f in (2, 3, 4, 5):
            acc = 0
            for j in (1, 2, 3):
                acc += angs[j - 1]
                Dloc[self.bi(f"finger{f}-{j}.{sd}")] = rot(k, acc) @ Rh
        tc = c if thumb_c is None else thumb_c
        acc = 0
        for j, a in zip((1, 2, 3), (25 * tc, 30 * tc, 35 * tc)):
            acc += a
            Dloc[self.bi(f"finger1-{j}.{sd}")] = rot(y, -s * acc * 0.6) @ rot(k, acc * 0.5) @ Rh

    def _solve_leg(self, sd, L, D, Hp, Dloc, pelvis_R, info):
        dm = self.dims[sd]
        fr = self.foot_rest[sd]
        Hj = Hp[self.bi(f"upperleg01.{sd}")]
        Hr, Kr, Ar = self.joint(f"upperleg01.{sd}"), self.joint(f"lowerleg01.{sd}"), self.joint(f"foot.{sd}")
        toe_local = None
        if "ball" in L:
            yaw = L.get("yaw", 0.0) * SIDES[sd]  # positive = toes out
            Rf = rot(Z, -yaw) @ rot(X, -L.get("heel", 0.0))
            Rf = rot(Z, L.get("turn", 0.0)) @ Rf
            ball = np.asarray(L["ball"], dtype=float).copy()
            # on the toes the skinned toe crease dips below the ball joint:
            # lift the ball so the shoe tip rests on the surface, not in it
            ball[2] += 0.0 * math.sin(math.radians(max(0.0, L.get("heel", 0.0)))) ** 2
            toe_local = rot(X, L.get("heel", 0.0))
            # the ball contact rides on the (flat) toes: toe joint above it,
            # ankle placed from the toe joint through the tilted foot
            Th = self.joint(f"toe3-1.{sd}")
            At = ball - (Rf @ toe_local) @ (fr["ball"] - Th) - Rf @ (Th - Ar)
            pole = L.get("pole", rot(Z, -yaw) @ Y + np.array([0, 0, 0.0]))
        elif "ankle" in L:
            fdir, fup = unit(L["fdir"]), L.get("fup", Z)
            Rf = frame(fdir, np.cross(orth(fup, fdir), fdir)) @ frame(fr["F"][:, 0], fr["F"][:, 1]).T
            At = np.asarray(L["ankle"], dtype=float)
            pole = L.get("pole", pelvis_R @ Y)
        else:  # FK: thigh direction + knee angle
            th = unit(L["thigh"])
            kb_in = np.asarray(L.get("kbend", pelvis_R @ -Y), float)
            raw = kb_in - th * np.dot(kb_in, th)
            # anatomical bend direction (shin folds behind the thigh); blended in
            # when the requested direction runs along the thigh (no flip there)
            anat = unit(np.cross(th, pelvis_R @ X))
            rn = unit(raw) if np.linalg.norm(raw) > 1e-6 else anat
            # degenerate (requested bend along the thigh) or bending the knee the wrong
            # way (shin up in front): fall back to the anatomical direction, continuously
            w = min(1.0, np.linalg.norm(raw) / max(np.linalg.norm(kb_in), 1e-9) / 0.4)
            w *= min(1.0, max(0.0, (float(np.dot(rn, anat)) + 0.4) / 0.4))
            kb = unit(rn * w + anat * (1 - w)) if w < 1 else rn
            K = Hj + dm["T1"] * th
            sh = rot(np.cross(th, kb), L.get("knee", 0)) @ th
            At = K + dm["T2"] * sh
            pole = K - 0.5 * (Hj + At)              # the knee stays on its own side, also when the heel is up at the hip
            if np.linalg.norm(pole) < 1e-3:
                pole = -kb
            fdir = L.get("fdir")
            if fdir is None:
                # toes keep pointing forward-ish; fall back to the knee direction only
                # where forward runs along the shin
                fwd = pelvis_R @ Y
                cand = fwd - sh * np.dot(fwd, sh)
                fdir = unit(cand) if np.linalg.norm(cand) > 0.35 else orth(-kb if L.get("knee", 0) > 1 else fwd, sh)
            fdir = unit(fdir)
            fup = L.get("fup", -sh)
            Rf = frame(fdir, np.cross(orth(fup, fdir), fdir)) @ frame(fr["F"][:, 0], fr["F"][:, 1]).T
        K, Ac, err = self._ik(Hj, At, dm["T1"], dm["T2"], pole)
        info["ik_err"] = max(info["ik_err"], err)
        info.setdefault("leg_err", {})[sd] = err
        a0, b0 = unit(Kr - Hr), orth(-Y, unit(Kr - Hr))
        a1 = unit(K - Hj)
        b1 = orth(Ac - K, a1)
        if np.linalg.norm(b1) < 1e-6:
            b1 = orth(-np.asarray(pole), a1)
        Rth = frame(a1, b1) @ frame(a0, b0).T
        Dloc[self.bi(f"upperleg01.{sd}")] = Rth
        Dloc[self.bi(f"upperleg02.{sd}")] = Rth
        n0, n1 = np.cross(a0, b0), np.cross(a1, b1)
        s0, s1 = unit(Ar - Kr), unit(Ac - K)
        Rsh = frame(s1, np.cross(n1, s1)) @ frame(s0, np.cross(n0, s0)).T
        if "ball" not in L:                 # a foot in the air, on its instep or under a pad
            Rf = Rsh @ self._ankle(Rsh.T @ Rf, fr["F"][:, 0])
        turned = (self.__dict__.get("_force_foot") or {}).get(sd)
        if turned is not None:
            Rf = turned
        fx_rest = orth(fr["F"][:, 0], s0)
        fx_h = orth(Rsh @ fx_rest, s1)
        fx_goal = orth(Rf @ fr["F"][:, 0], s1)
        ang = 0.0
        if np.linalg.norm(fx_h) > 1e-6 and np.linalg.norm(fx_goal) > 1e-6:
            ang = math.degrees(math.atan2(np.dot(np.cross(fx_h, fx_goal), s1), np.dot(fx_h, fx_goal)))
        Dloc[self.bi(f"lowerleg01.{sd}")] = rot(s1, ang * 0.35) @ Rsh
        Dloc[self.bi(f"lowerleg02.{sd}")] = rot(s1, ang * 0.75) @ Rsh
        Dloc[self.bi(f"foot.{sd}")] = Rf
        tl = toe_local if toe_local is not None else rot(X, L.get("toe", 0.0))
        for i, nm in enumerate(self.names):
            if nm.startswith("toe") and nm.endswith("." + sd) and self.names[self.P[i]] == f"foot.{sd}":
                Dloc[i] = Rf @ tl
        for i, nm in enumerate(self.names):
            if nm.startswith("toe") and nm.endswith("." + sd) and self.names[self.P[i]] != f"foot.{sd}":
                Dloc[i] = Rf @ tl

    @staticmethod
    def _ankle(R, toe):
        """The nearest position a real ankle can take.  R: how the foot is turned against the shin (standing = identity).
        The toes stay on the front side of the shin (pointed at most 65 degrees, pulled up at most 35), they turn in or out
        by 40 degrees at most, and the sole never faces the front of the leg - so a foot behind a kneeling or prone body lies
        on its instep."""
        d, u = R @ toe, R @ Z
        side, front, down = float(d[0]), abs(float(d[1])), -float(d[2])
        flat = math.hypot(side, front)
        th = math.radians(min(65.0, max(-35.0, math.degrees(math.atan2(down, flat)))))
        ph = math.degrees(math.atan2(side, max(front, 1e-6))) * min(1.0, flat / 0.35)
        ph = math.radians(min(40.0, max(-40.0, ph)))
        h = np.array([math.sin(ph), math.cos(ph), 0.0])
        d1 = math.cos(th) * h - math.sin(th) * Z
        u1 = math.cos(th) * Z + math.sin(th) * h
        v = orth(u, d1)
        ps = math.degrees(math.atan2(float(np.dot(np.cross(u1, v), d1)), float(np.dot(u1, v)))) if np.linalg.norm(v) > 1e-6 else 0.0
        if abs(ps) > 90.0:
            ps -= math.copysign(180.0, ps)
        u2 = rot(d1, min(25.0, max(-25.0, ps))) @ u1
        t0 = unit(np.asarray(toe, float) * np.array([1.0, 1.0, 0.0]))
        return frame(d1, u2) @ frame(t0, Z).T

    # ------------------------------------------------------------ outputs
    def com(self, D, Hp):
        segs = {
            "head": ["head"], "trunk": ["spine05", "spine03", "spine01"],
        }
        tot, acc = 0.0, np.zeros(3)
        mid = lambda b: Hp[self.bi(b)] + D[self.bi(b)] @ (self.T[self.bi(b)] - self.H[self.bi(b)]) * 0.5
        acc += SEG_MASS["head"] * mid("head"); tot += SEG_MASS["head"]
        for b in ("spine05", "spine04", "spine03", "spine02", "spine01"):
            acc += SEG_MASS["trunk"] / 5 * mid(b); tot += SEG_MASS["trunk"] / 5
        for sd in "LR":
            for b, m in (("upperarm02", "ua"), ("lowerarm01", "fa"), ("wrist", "hand"),
                         ("upperleg02", "thigh"), ("lowerleg01", "shin"), ("foot", "foot")):
                acc += SEG_MASS[m] * mid(f"{b}.{sd}"); tot += SEG_MASS[m]
        return acc / tot

    def skin(self, D, Hp):
        nb = self.nb
        M = np.zeros((nb, 3, 4))
        M[:, :, :3] = D
        M[:, :, 3] = Hp - np.einsum("bij,bj->bi", D, self.H)
        Mv = (self.W @ M.reshape(nb, 12).astype(np.float32)).reshape(-1, 3, 4)
        v = self.verts.astype(np.float32)
        return np.einsum("vij,vj->vi", Mv[:, :, :3], v) + Mv[:, :, 3]

    def joints_posed(self, D, Hp):
        return {n: Hp[i] for i, n in enumerate(self.names)}

    def bone_point(self, D, Hp, bone, rest_point):
        i = self.bi(bone)
        return Hp[i] + D[i] @ (np.asarray(rest_point) - self.H[i])
