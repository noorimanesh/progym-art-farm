"""6.0, sixth look: nothing hangs in the air.  Every cable, strap, rope and belt ends where it is fastened.  Same register as tpl_x54."""
from .templates import E, H, seg, X, Y, Z, np, math, SIDES, REG
from .rig import unit
from .fam import arm_ik, shoulder
from .tpl_x63 import x


@x("rope-climb")
def rope_climb(c, t, L, row):
    """Hand over hand on a hanging rope with the feet locked round it: the knees come up, the feet clamp the rope and the legs push while
    the hands reach up one after the other (cycle, on the spot: the rope runs down past the athlete)."""
    S = c.S
    u = t % 1.0
    ry = 0.19 * S
    duty, top, low = 0.60, 0.50 * S, 0.02 * S                            # a hand holds from high over the shoulder down to the collarbone
    V = (top - low) / duty                                               # how fast the rope runs down
    base = 1.42 * S
    lift = 0.030 * S * math.sin(2 * math.pi * (u - 0.30))
    sh0 = base + float(c.r.joint("upperarm01.R")[2]) - c.pz

    def back(p, d, z1, z0):                                              # let go below, grip again above; the speed is right at both ends
        q = (p - d) / (1 - d)
        m = -V * (1 - d)
        return (2 * q ** 3 - 3 * q ** 2 + 1) * z1 + (q ** 3 - 2 * q ** 2 + q) * m + (-2 * q ** 3 + 3 * q ** 2) * z0 + (q ** 3 - q ** 2) * m, q

    hand = {}
    for sd, o in (("R", 0.0), ("L", 0.5)):
        p = (u + o) % 1.0
        if p < duty:
            hand[sd] = (sh0 + top - V * p, 0.0)
        else:
            z, q = back(p, duty, low, top)
            hand[sd] = (sh0 + z, math.sin(math.pi * q) ** 0.8)
    dm = c.r.dims["R"]

    def across(sd, P, most=40.0):
        """The fingers go round an upright rope: the hand bends in the wrist from the line of the forearm towards the level."""
        pole = np.array([SIDES[sd] * 0.75, -0.35, -1.0])

        def f(D, Hp, c_, s_):
            Sh = shoulder(D, Hp, c, sd)
            E_, _, _ = c.r._ik(Sh, P, dm["L1"], dm["L2"] + 0.075, pole)
            fa = unit(P - E_)
            lv = fa * np.array([1.0, 1.0, 0.0])
            lv = unit(lv if np.linalg.norm(lv) > 0.05 else (P - Sh) * np.array([1.0, 1.0, 0.0]))
            a = math.degrees(math.acos(float(np.clip(fa @ lv, -1, 1))))
            b = math.radians(min(a, most))
            return unit(fa * math.cos(b) + unit(lv - fa * float(lv @ fa)) * math.sin(b)) if a > 1.0 else fa
        return f

    arms = {}
    for sd in "LR":
        z, free = hand[sd]
        P = np.array([SIDES[sd] * 0.115 * free, ry - 0.05 * free, z])
        arms[sd] = arm_ik(lambda D, Hp, c_, s_, P=P: P, (0.0, 0.0, 1.0), (0.75, -0.35, -1.0), curl=0.95 - 0.40 * free, fing=across(sd, P), sides=sd)[sd]
    dl, up_, dn_ = 0.42, base - 0.42 * S, base - 0.42 * S - V * 0.42     # the feet: locked and pushing, then free and coming up
    p = (u + 0.02) % 1.0
    if p < dl:
        zf, free = up_ - V * p, 0.0
    else:
        zf, q = back(p, dl, dn_, up_)
        free = math.sin(math.pi * q) ** 0.8
    legs = {}
    for sd in "LR":
        s = SIDES[sd]
        legs[sd] = dict(ankle=np.array([s * (0.072 + 0.045 * free), ry - 0.085 * S - 0.05 * free, zf]), fdir=np.array([s * 0.05, 1.0, -0.42]), fup=np.array([0.0, 0.4, 1.0]),
                        pole=np.array([s * 0.55, 1.0, 0.25]))
    rope = [dict(seg("rope", np.array([0.0, ry, 0.35]), np.array([0.0, ry, 3.7 * S]), 0.019, "rope"), fit=False)]
    lean = math.sin(2 * math.pi * (u + 0.05))
    return c.stand(legs, hk=None, pz=base + lift, px=0.0, py=0.0, pel=(4, 2.0 * lean, 0), spine=(-6, -4.0 * lean, 4.0 * lean), neck=(-16, 0, 0), arms=arms, balance=None, reach=False,
                   equip=rope, planted=())
