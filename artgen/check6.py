"""Checks the whole library without rendering it.

Every loop is solved exactly as render3 does it (body, clothes, partner, both cameras) and one line per exercise is written:
  * how smoothly everything moves: jumps of the joints and of the implements from picture to picture, sudden turns of hands, arms,
    feet and head, implements that vanish on the way;
  * hands and feet that do not reach their place;
  * what is inside what (inside6): bars, bells, cables and arms in the body, the body in benches and machines;
  * a compact record of the loop (joints, implements, cameras, timing), so that two versions of the drawings can be compared and
    only the clips in which something visibly changed are rendered again.

python -m artgen.check6 --moves data/v5/all-moves.csv --gender m --out chk [--start 0 --end 30] [--only a,b]
"""
import argparse
import base64
import csv
import gzip
import hashlib
import json
import os
import sys
import time
import zlib

import numpy as np

TURN = ("wrist.L", "wrist.R", "lowerarm02.L", "lowerarm02.R", "upperarm01.L", "upperarm01.R", "foot.L", "foot.R", "head", "upperleg01.L", "upperleg01.R", "root")
JUMP = ("root", "head", "lowerleg01.L", "lowerleg01.R", "foot.L", "foot.R", "wrist.L", "wrist.R", "lowerarm01.L", "lowerarm01.R", "toe1-1.L", "toe1-1.R", "finger3-3.L", "finger3-3.R")


def pack(a, unit=0.001):
    """Array in steps of `unit` as text."""
    q = np.round(np.asarray(a, float) / unit).clip(-32000, 32000).astype(np.int16)
    return [list(q.shape), base64.b64encode(zlib.compress(q.tobytes(), 6)).decode()]


def unpack(x, unit=0.001):
    return np.frombuffer(zlib.decompress(base64.b64decode(x[1])), np.int16).reshape(x[0]) * unit


_SIG = {}


def shape_of(e):
    """Short sign of an implement's own shape (its mesh and its materials)."""
    from . import equipment as EQ
    k = (e["kind"], repr(sorted((a, repr(b)) for a, b in (e.get("shape") or {}).items())))
    if k not in _SIG:
        h = hashlib.sha1()
        for mat, (vs, _, n) in EQ.KINDS[e["kind"]](**(e.get("shape") or {})).parts.items():
            h.update(mat[0].encode())
            h.update(np.round(np.concatenate(vs) / 0.001).astype(np.int32).tobytes())
        _SIG[k] = h.hexdigest()[:8]
    return _SIG[k]


def implements(equip):
    """Implements of one picture: [id, kind or material, shape, points in mm]."""
    out = []
    for e in equip:
        if e["kind"] == "_seg":
            q, k, s = np.array([e["p0"], e["p1"]], float), "_seg:" + str(e.get("mat")), str(int(round(1e4 * float(e["r"]))))
        else:
            M = np.asarray(e["M"], float)
            q, k, s = np.array([M[:3, 3], M[:3, 3] + 0.3 * M[:3, 0], M[:3, 3] + 0.3 * M[:3, 1]]), e["kind"], shape_of(e)
        out.append([str(e["id"]), k, s, np.round(q * 1000).astype(int).ravel().tolist()])
    return out


def steps(X, cyc, k=1.8):
    """Largest step that stands out from its two neighbours: X (pictures, things); returns (excess, picture, thing, step)."""
    m, best = len(X), (0.0, None, None, 0.0)
    for i in range(m):
        a = X[i - 1] if i or cyc else X[1]
        b = X[(i + 1) % m] if i < m - 1 or cyc else X[m - 2]
        e = X[i] - k * np.maximum(a, b)
        j = int(np.argmax(e))
        if e[j] > best[0]:
            best = (float(e[j]), i, j, float(X[i][j]))
    return best


def spike(P, js, at, least=0.030):
    """A joint that leaves its way for one picture and comes back at once (both steps are long, so neither stands out from the other):
    [mm, when, joint] of the worst, or 0."""
    v = np.roll(P, -1, axis=0) - P
    n = np.linalg.norm(v, axis=2)
    a, b = np.roll(v, 1, axis=0), v
    q = np.minimum(np.roll(n, 1, axis=0), n)
    q = np.where((a * b).sum(2) < -0.35 * np.roll(n, 1, axis=0) * n, q, 0.0)
    i, j = np.unravel_index(int(np.argmax(q)), q.shape)
    return [round(1000 * float(q[i, j])), at(int(i)), js[j]] if q[i, j] >= least else 0


_PART = {}


def ground_of(poses, tl, rig):
    """Soles that hang over what they are meant to stand on, palms that hang over the floor they are meant to lie on (mm, when), and the
    deepest part of the body below the floor."""
    k = (rig.gender,)
    if k not in _PART:
        W = np.asarray(rig.W.todense()) if hasattr(rig.W, "todense") else np.asarray(rig.W)
        g = {}
        for sd in "LR":
            g["foot" + sd] = np.where(W[:, [i for i, n in enumerate(rig.names) if n.startswith(("foot", "toe")) and n.endswith("." + sd)]].sum(1) > 0.6)[0]
            g["hand" + sd] = np.where(W[:, [i for i, n in enumerate(rig.names) if n.startswith(("metacarpal", "finger")) and n.endswith("." + sd)]].sum(1) > 0.6)[0]
        _PART[k] = (g, np.asarray(W.argmax(1)).ravel())
    g, top = _PART[k]
    air, under = {}, None
    for i, p in enumerate(poses):
        V, sp, t = np.asarray(p.verts, float), p.info.get("spec") or {}, round(float(tl.unique[i][1]), 3)
        j = int(np.argmin(V[:, 2]))
        if V[j, 2] < -0.012 and (under is None or V[j, 2] * 1000 < under[0]):
            under = [round(1000 * float(V[j, 2])), t, rig.names[top[j]] if j < len(top) else "?"]
        for sd in "LR":
            L = (sp.get("leg") or {}).get(sd) or {}
            if "ball" in L:
                su = float(L.get("surf") or 0.0)
                if abs(float(np.asarray(L["ball"], float)[2]) - su) < 0.045:                       # the ball of the foot is meant to be down
                    e = float(V[g["foot" + sd], 2].min()) - su
                    if e > 0.016 and 1000 * e > air.get("foot" + sd, (0,))[0]:
                        air["foot" + sd] = [round(1000 * e), t]
            A = (sp.get("arm") or {}).get(sd) or {}
            if "palm" in A and -0.02 < float(np.asarray(A["palm"], float)[2]) < 0.022:
                e = float(V[g["hand" + sd], 2].min())
                if e > 0.016 and 1000 * e > air.get("hand" + sd, (0,))[0]:
                    air["hand" + sd] = [round(1000 * e), t]
    return air, under or 0


_POST = {}


def posture_of(poses, tl, rig):
    """How the body rests, at five moments of the repetition: which side is up (U upright, S on the back, P face down, L on the side, I head down),
    the height of its parts over the floor (mm: head, chest, seat, elbows, hands, thighs, knees, shins, feet) and how far (mm) its weight
    lies outside of what touches the floor."""
    if rig.gender not in _POST:
        W = np.asarray(rig.W.todense()) if hasattr(rig.W, "todense") else np.asarray(rig.W)
        top, V0 = W.argmax(1), np.asarray(rig.verts, float)
        of = lambda *pre: np.where(np.isin(top, [i for i, n in enumerate(rig.names) if n.startswith(pre)]))[0]
        near = lambda b, r: np.where(np.minimum(*[np.linalg.norm(V0 - rig.joint(f"{b}.{sd}"), axis=1) for sd in "LR"]) < r)[0]
        _POST[rig.gender] = [of("head", "jaw", "neck03"), of("spine01", "spine02", "spine03", "clavicle", "shoulder", "breast"), of("spine04", "spine05", "root", "pelvis"),
                             near("lowerarm01", 0.075), of("wrist", "metacarpal", "finger"), of("upperleg"), near("lowerleg01", 0.085), of("lowerleg"), of("foot", "toe")]
    g, out = _POST[rig.gender], []
    ph = np.array([float(u[1]) for u in tl.unique])
    ang = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    U = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    for i in sorted({int(np.argmin(np.abs(ph - t))) for t in (0.0, 0.25, 0.5, 0.75, 1.0)}, key=lambda j: ph[j]):
        p = poses[i]
        V, R0 = np.asarray(p.verts, float), np.asarray(p.D[rig.bi("root")], float)
        a, f = R0[:, 2], R0[:, 1]
        c = ("U" if a[2] > 0 else "I") if abs(a[2]) > 0.64 else "S" if f[2] > 0.6 else "P" if f[2] < -0.6 else "L"
        down = V[V[:, 2] < 0.015][:, :2]
        off = None
        if len(down):
            com = np.asarray(rig.com(p.D, p.Hp), float).ravel()[:2]
            off = round(1000 * float((com @ U.T - (down @ U.T).max(0)).max()))
        out.append([round(float(ph[i]), 2), c, [round(1000 * float(V[ix, 2].min())) for ix in g], off])
    return out


def motion_of(both, tl, bi, names):
    """Jumps, turns and lost things of a solved loop in the order in which the clip is played."""
    from .render import equip_mesh
    from scipy.spatial import cKDTree
    seq = []
    for u, _ in tl.frames:
        if not seq or u != seq[-1]:
            seq.append(u)
    if len(seq) > 1 and seq[0] == seq[-1]:
        seq = seq[:-1]
    at = lambda i: round(float(tl.unique[seq[(i + 1) % len(seq)]][1]), 3)
    out = {}
    if len(seq) < 3:
        return dict(pop=0, rot=0, ej=0, lost=[], amp=0)
    js = [j for j in JUMP if j in names]
    P = np.array([np.asarray(p.Hp)[[bi(j) for j in js]] for p in both], float)[seq]
    d = np.linalg.norm(np.roll(P, -1, axis=0) - P, axis=2)
    x, i, j, s = steps(d, True)
    out["pop"] = [round(1000 * x), at(i), js[j], round(1000 * s)] if i is not None else 0
    out["spike"] = spike(P, js, lambda i: round(float(tl.unique[seq[i % len(seq)]][1]), 3))
    out["amp"] = round(float(np.linalg.norm(P - P[0], axis=2).max()), 3)
    jr = [j for j in TURN if j in names]
    D = np.array([np.asarray(p.D)[[bi(j) for j in jr]] for p in both], float)[seq]
    tr = np.einsum("ijkl,ijkl->ij", D, np.roll(D, -1, axis=0))
    x, i, j, s = steps(np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1))), True)
    out["rot"] = [round(x), at(i), jr[j], round(s)] if i is not None else 0
    base = lambda e: str(e.get("id")).split("~")[0]                    # a line laid over the body is cut in pieces a~0, a~1 ...
    sets = [set((e["kind"], base(e)) for e in p.equip) for p in both]
    al = set().union(*sets)
    out["lost"] = [[a, b, round(sum((a, b) not in q for q in sets) / len(sets), 2)] for a, b in sorted(al) if any((a, b) not in q for q in sets)][:8]
    # the implements: points of the same mesh, a line as a row of points along its pieces; a thing may take over the name of its
    # twin (mirrored sides)
    EQ = []
    for i in seq:
        m, line = {}, {}
        for n, e in enumerate(both[i].equip):
            if e["kind"] == "_seg":
                line.setdefault(("_seg:" + str(e.get("mat")), base(e)), []).append((np.asarray(e["p0"], float), np.asarray(e["p1"], float)))
            else:
                v = np.asarray(equip_mesh(e)[0], float)
                m[(e["kind"], str(e.get("id") or n))] = v[::max(1, len(v) // 160)]
        for k, q in line.items():
            m[k] = np.concatenate([a + (b - a) * np.linspace(0, 1, max(2, int(np.linalg.norm(b - a) / 0.015) + 1))[:, None] for a, b in q])
        EQ.append(m)

    def far(a, b):
        if a.shape == b.shape:
            q = np.linalg.norm(a - b, axis=1).max()
            if q < 0.02:
                return float(q)
        return max(float(cKDTree(b).query(a)[0].max()), float(cKDTree(a).query(b)[0].max()))
    N, W = len(seq), []
    for i in range(N):
        A, B = EQ[i], EQ[(i + 1) % N]
        w = {}
        for k, v in A.items():
            own = far(v, B[k]) if k in B else 9.0
            if own > 0.03:
                own = min([own] + [far(v, u) for q, u in B.items() if q[0] == k[0] and q != k])
            w[k] = own
        W.append(w)
    ej, ea = 0.0, 0
    for i in range(N):
        for k, q in W[i].items():
            if q < 0.02:
                continue
            x = q - 1.8 * max(W[i - 1].get(k, 0.0), W[(i + 1) % N].get(k, 0.0))
            if x > ej:
                ej, ea = x, [round(1000 * x), at(i), k[0], k[1], round(1000 * q)]
    out["ej"] = ea
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moves", required=True)
    ap.add_argument("--gender", required=True, choices=["m", "f"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=10 ** 9)
    ap.add_argument("--only", default="")
    ap.add_argument("--phases", type=int, default=16, help="pictures of a loop that go into the record")
    a = ap.parse_args()
    from . import scene, templates, motion, spec3, paint, muscles, look6, rest6
    from . import render3 as R
    from .clear6 import Clear, Taut
    from .finger6 import Fingers
    from .inside6 import Inside
    from .mirror import Mirror
    from .poses import Ctx
    rows = list(csv.DictReader(open(a.moves, encoding="utf-8")))[a.start:a.end]
    if a.only:
        keep = set(a.only.split(","))
        rows = [r for r in rows if r["key"] in keep]
    paint.set_style("v4")
    scene.STYLE = "v6"
    templates.SECONDARY = True
    motion.set_frames(48)
    scene.init(threads=1, samples=1, res=(1080, 720))
    ctx = Ctx(a.gender)
    body = look6.Athlete(ctx.r, a.gender, partner=False)
    mirror = Mirror(ctx.r)
    clear, taut, rest, fingers = Clear(body), None, None, Fingers(Clear(body))
    within = Inside(ctx.r)
    bi, names = ctx.r.bi, set(ctx.r.names)
    os.makedirs(a.out, exist_ok=True)
    f = gzip.open(os.path.join(a.out, f"{a.gender}-{a.start:04d}.jsonl.gz"), "wt", encoding="utf-8")
    t_all = time.time()
    for r in rows:
        t0 = time.time()
        rec = dict(key=r["key"], g=a.gender)
        try:
            row = spec3.expand(r)
            tpl = templates.get(row["template"])
            tl = motion.timeline(**row["_tempo"], linear=tpl.linear)
            poses = R.solve_loop(tpl, ctx, tl, row, mirror)
            R.align_mats(poses)
            key = row["key"]
            order = [u for u, _ in tl.frames]
            if row["template"] not in ("wrist_curl",):
                clear.loop(poses, order, front="cross-body" in key or "clean" in key or "snatch" in key)
                if key in rest6.HANDS:
                    rest = rest or rest6.Rest(clear)
                    rest.loop(poses, order, rest6.HANDS[key])
                taut = taut or Taut(clear)
                taut.loop(poses)
            rec["fing"] = [fingers.loop(poses, order), fingers.was]              # how far the finger tips moved, how deep they were (mm)
            c2, pp = R.solve_partner(row, poses, tl, a.gender)
            both = [R._Both(p, pp[i] if pp else None) for i, p in enumerate(poses)]
            hk, hw = muscles.highlight(row)
            body.set_highlight(hk, hw)
            view = row["_view"] or tpl.view_angles()
            _, cam, tgt, lens = R.fit_view(both, row, tpl, ctx.r, a.gender)
            rec["cam"] = [np.round(np.concatenate([cam, tgt, [lens]]), 3).tolist()]
            rec["hash"] = [R.pose_hash(poses, cam)]
            view = R.second_view(both, view, body, hk, hw, row)
            row["_view"] = view
            _, cam, tgt, lens = R.fit_view(both, row, tpl, ctx.r, a.gender)
            rec["cam"].append(np.round(np.concatenate([cam, tgt, [lens]]), 3).tolist())
            rec["hash"].append(R.pose_hash(poses, cam))
            rec["tl"] = [[u[0], round(float(u[1]), 4), u[2]] for u in tl.unique]
            rec["fr"] = [[int(u), int(d)] for u, d in tl.frames]
            rec["thumb"] = int(spec3.thumb_index(row, tl))
            rec["hl"] = [list(map(str, hk)), [round(float(x), 2) for x in hw]]
            sub = sorted(set(int(round(x)) for x in np.linspace(0, len(poses) - 1, min(a.phases, len(poses)))))
            rec["sub"] = sub
            rec["J"] = pack([np.asarray(poses[i].Hp, float) for i in sub])
            if pp:
                rec["J2"] = pack([np.asarray(pp[i].Hp, float) for i in sub])
            rec["E"] = [implements(both[i].equip) for i in sub]
            rec["mo"] = motion_of(both, tl, bi, names)
            rec["in"] = within.loop(poses, tl)
            far = {}                                                              # hands and feet that do not come to where they are meant to be (mm, when)
            for i, p in enumerate(poses):
                for what, q in (("hand", p.info.get("arm_err") or {}), ("foot", p.info.get("leg_err") or {})):
                    for sd, e in q.items():
                        if float(e) >= 0.012 and float(e) * 1000 > far.get(what + sd, (0,))[0]:
                            far[what + sd] = [round(1000 * float(e)), round(float(tl.unique[i][1]), 3)]
            rec["mo"]["far"] = far
            rec["mo"]["air"], rec["mo"]["under"] = ground_of(poses, tl, ctx.r)
            rec["post"] = posture_of(poses, tl, ctx.r)
        except Exception as e:                      # one bad drawing never stops the rest
            import traceback
            traceback.print_exc()
            rec["err"] = f"{type(e).__name__}: {e}"[:300]
        rec["s"] = round(time.time() - t0, 1)
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        f.flush()
        print(f"[{a.gender}] {r['key']} {rec['s']}s {rec.get('err', '')} {json.dumps(rec.get('mo', {}))}", flush=True)
        print(f"<{a.gender}> {r['key']} {json.dumps(rec.get('in', {}))}", flush=True)
        print(f"~{a.gender}~ {r['key']} {json.dumps(rec.get('post', []))}", flush=True)
    f.close()
    print(f"done {len(rows)} in {time.time() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
