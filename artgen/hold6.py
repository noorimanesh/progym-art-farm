"""Both hands on one bar stay where they took it: the distance between the fists is the same all through the movement (arms that are drawn
by their angles would slide along the bar).  Widths in shoulder widths."""
import numpy as np

from .rig import unit

BARS = ("barbell", "ezbar", "smith_bar", "cable_bar", "pvc")
TPL = {"barbell_curl": 1.05, "preacher_curl": 1.06, "skull_crusher": 0.95, "overhead_triceps_extension": 0.95, "triceps_pushdown": 0.86,
       "straight_arm_pulldown": 1.20, "front_raise": 1.20}
KEY = {"wide-grip-barbell-curl": 1.50, "drag-curl": 1.10, "ez-bar-pause-curl": 1.05, "barbell-pause-curl": 1.05, "barbell-21s": 1.05, "spider-curl": 1.05,
       "behind-the-neck-push-press": 1.52, "palms-down-barbell-wrist-curl": 0.46, "cable-reverse-wrist-curl": 0.46}


def hold_bar(ctx, fr, row):
    k = KEY.get(row.get("key"), TPL.get(row.get("template")))
    if not k:
        return fr
    W, r, b0 = k * ctx.sw, ctx.r, fr.build
    _, eq, _ = b0()
    if not any(e.get("hand") == "C" and e.get("hand_R") == "bar" and e["kind"] in BARS for e in eq):
        return fr

    def build():
        spec, eq, ex = b0()
        a = spec.get("arm") or {}
        if not ("L" in a and "R" in a):
            return spec, eq, ex
        D, Hp, _ = r.solve(spec)
        G, F = {}, {}
        for sd in "LR":
            G[sd], F[sd] = ctx.grip_frame(D, Hp, sd)
        v = G["R"] - G["L"]
        d = float(np.linalg.norm(v))
        if d < 0.05:
            return spec, eq, ex
        m, x, arm = 0.5 * (G["L"] + G["R"]), v / d, dict(a)
        for sd, s in (("L", -1.0), ("R", 1.0)):
            S, E = Hp[r.bi(f"upperarm01.{sd}")], Hp[r.bi(f"lowerarm01.{sd}")]
            g = m + x * s * W / 2
            n = unit(g - S)
            pole = (E - S) - n * float((E - S) @ n)
            if np.linalg.norm(pole) < 0.004:                              # a straight arm: the elbow would bend where the drawing says
                pole = np.asarray(a[sd].get("pole", -np.asarray(a[sd].get("bend", (0, 1, 0)), float)), float)
            A = dict(grip=g, thumb=F[sd][:, 1], pole=unit(pole), curl=a[sd].get("curl", 0.9))
            if a[sd].get("fing") is not None:
                A["fing"] = F[sd][:, 0]
            arm[sd] = A
        return dict(spec, arm=arm), eq, ex
    fr.build = build
    fr.lock = False                                                       # the places of the hands are final
    return fr
