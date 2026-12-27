"""v3 render worker: one gender, a slice of the v3 move list.

  python -m artgen.render3 --moves data/v3/moves.csv --gender m --out out_v3 \
         [--only key1,key2] [--start 0 --end 50] [--threads 2] [--samples 8]

Per move it solves the unique phases of the loop (motion.timeline) in order
with warm starts, fits one camera over the whole loop, renders each unique
pose once, encodes a 24-frame animated WebP with per-frame durations, a
160x107 JPEG thumbnail of the most telling pose, and writes
  <out>/<key><sfx>.webp, <key><sfx>.thumb.webp (480x320 still of the most telling pose)
  <out>/_sheet/<key><sfx>.<i>.png     start / middle / end frames (contact sheets)
  <out>/_qa/<key><sfx>.json            automatic checks (qa3)
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

MAX_KB = 90


ENC = dict(max_kb=MAX_KB, target_kb=MAX_KB, q0=86, q_floor=30, sharpen=False, thumb_size=None)


def encode(imgs, frames, out_webp, out_thumb, thumb_idx, max_kb=None):
    """Animated WebP (per-frame durations) + still WebP thumbnail, both with the
    corner mark and copyright metadata.  v3: <= 90 KB at 480x320.  v4: quality
    lowered only until ~target_kb (120), never above max_kb (220), frames lightly
    sharpened after the denoiser."""
    from PIL import Image, ImageFilter
    from .scene import background
    from . import mark
    max_kb = ENC["max_kb"] if max_kb is None else max_kb
    used = [im for im in imgs if im is not None]
    au = np.zeros((used[0].size[1], used[0].size[0]), np.float32)
    for im in used:
        au = np.maximum(au, np.asarray(im)[:, :, 3] / 255.0)
    ov = mark.make_overlay(used[0].size, au)
    def compose(sharpen):
        out = []
        for im in imgs:
            if im is None:
                out.append(None)
                continue
            base = background(im.size)
            base.alpha_composite(im)
            if sharpen:          # crisp edges after the denoiser (the mark is added after, unsharpened)
                base = base.filter(ImageFilter.UnsharpMask(radius=0.9, percent=45, threshold=2))
            base.alpha_composite(ov)
            out.append(base.convert("RGB"))
        return out
    rgb = compose(ENC["sharpen"])
    def build_seq(src):
        seq, durs = [], []
        for j, (u, ms) in enumerate(frames):
            im = src[u].copy()
            # libwebp merges identical consecutive frames; a faint per-frame code in
            # the top-left corner keeps the frame count stable for players
            px = im.load()
            for k in range(5):
                r_, g_, b_ = px[k, 0]
                px[k, 0] = (max(r_ - (8 if (j + 1) >> k & 1 else 0), 0), g_, b_)
            seq.append(im)
            durs.append(int(ms))
        return seq, durs
    seq, durs = build_seq(rgb)
    meta = dict(exif=mark.exif_bytes(), xmp=mark.xmp_bytes())
    q = ENC["q0"]
    soft = False
    while True:          # WebP method 5: as fast as 4, a little smaller (method 6 is 25x slower)
        seq[0].save(out_webp, save_all=True, append_images=seq[1:], duration=durs, loop=0,
                    quality=q, method=5, **meta)
        size = os.path.getsize(out_webp)
        if size <= ENC["target_kb"] * 1024 or q <= 30:
            break
        if q - 3 < ENC["q_floor"] and size <= max_kb * 1024:
            break                  # keep the quality floor while within the hard maximum
        if q - 3 < ENC["q_floor"] and not soft and ENC["sharpen"]:
            # over the hard maximum at the quality floor: drop the sharpening (its
            # extra fine detail costs ~10-15 % of the file) and start again before
            # giving up quality - below the floor the floor shadows turn blocky
            rgb = compose(False)
            seq, durs = build_seq(rgb)
            soft = True
            q = ENC["q0"]
            continue
        q -= 3
    th = rgb[thumb_idx]
    if ENC["thumb_size"] and th.size != tuple(ENC["thumb_size"]):
        th = th.resize(tuple(ENC["thumb_size"]), Image.LANCZOS)
    th.save(out_thumb, "WEBP", quality=82, method=6, **meta)
    return q, os.path.getsize(out_webp), rgb


def effort(kind, ph):
    """5.5: how hard the target muscles work in a frame (0.3..1): rises toward the end pose of a rep (the
    contracted / loaded position), steady in holds, pulsing in cycles."""
    from .motion import ease
    ph = min(max(float(ph), 0.0), 1.0)
    if kind == "hold":
        return 1.0
    if kind == "cycle":
        return 0.7 + 0.3 * math.sin(math.pi * ph * 2) ** 2
    return 0.3 + 0.7 * ease(ph)


def encode_video(imgs, frames, out_mp4, out_thumb, thumb_idx, fps=24, crf=24, thumb_size=None):
    """5.5: H.264 MP4 at a constant 24 fps (each unique frame repeated for its duration), with the corner mark,
    no audio, fast start; plus the still WebP thumbnail. Returns (crf, bytes, frames with the mark)."""
    import shutil
    import subprocess
    import tempfile
    from PIL import Image, ImageFilter
    from .scene import background, STYLE
    from . import mark
    used = [im for im in imgs if im is not None]
    au = np.zeros((used[0].size[1], used[0].size[0]), np.float32)
    for im in used:
        au = np.maximum(au, np.asarray(im)[:, :, 3] / 255.0)
    ov = mark.make_overlay(used[0].size, au)
    rgb = []
    for im in imgs:
        if im is None:
            rgb.append(None)
            continue
        b = background(im.size)
        b.alpha_composite(im)
        if STYLE != "v6":
            b = b.filter(ImageFilter.UnsharpMask(radius=0.9, percent=40, threshold=2))
        b.alpha_composite(ov)
        rgb.append(b.convert("RGB"))
    tmp = tempfile.mkdtemp(prefix="v5enc")
    try:
        n, carry = 0, 0.0
        for u, ms in frames:
            carry += ms * fps / 1000.0
            reps = int(round(carry))
            carry -= reps
            for _ in range(max(0, reps)):
                rgb[u].save(os.path.join(tmp, f"{n:05d}.png"), compress_level=1)
                n += 1
        ff = os.environ.get("FFMPEG", "ffmpeg")
        cmd = [ff, "-v", "error", "-y", "-framerate", str(fps), "-i", os.path.join(tmp, "%05d.png"), "-c:v", "libx264",
               "-preset", "slow", "-crf", str(crf), "-pix_fmt", "yuv420p", "-profile:v", "high", "-movflags", "+faststart",
               "-metadata", "copyright=ProGym", "-an", out_mp4]
        subprocess.run(cmd, check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if out_thumb:
        th = rgb[thumb_idx]
        if thumb_size:
            th = th.resize(tuple(thumb_size), Image.LANCZOS)
        th.save(out_thumb, "WEBP", quality=84, method=6, exif=mark.exif_bytes(), xmp=mark.xmp_bytes())
    return crf, os.path.getsize(out_mp4), rgb


def feather(im, rs, px=28):
    """Fade the alpha out toward the edges of the rendered border region so
    the faint floor shading inside it does not show as a rectangle."""
    if not rs.use_border:
        return im
    W, H = im.size
    x0, x1 = rs.border_min_x * W, rs.border_max_x * W
    y0, y1 = (1 - rs.border_max_y) * H, (1 - rs.border_min_y) * H
    xs = np.arange(W) + 0.5
    ys = np.arange(H) + 0.5
    fx = np.clip(np.minimum(xs - x0, x1 - xs) / px, 0, 1)
    fy = np.clip(np.minimum(ys - y0, y1 - ys) / px, 0, 1)
    if x0 <= 0.5:
        fx = np.where(xs < W / 2, 1.0, fx)
    if x1 >= W - 0.5:
        fx = np.where(xs > W / 2, 1.0, fx)
    if y0 <= 0.5:
        fy = np.where(ys < H / 2, 1.0, fy)
    if y1 >= H - 0.5:
        fy = np.where(ys > H / 2, 1.0, fy)
    m = np.outer(fy, fx)
    m = m * m * (3 - 2 * m)
    a = np.asarray(im, dtype=np.float32)
    al = a[:, :, 3] / 255.0
    w = np.clip((0.75 - al) / 0.35, 0, 1)      # only faint (shadow) pixels fade, never the subject
    a[:, :, 3] *= 1 - w * (1 - m)
    from PIL import Image
    return Image.fromarray(a.clip(0, 255).astype(np.uint8), "RGBA")


def _border_points(poses, pts, whole=False):
    """Everything that may show in the frame (all equipment too), so the
    render region never cuts an object that is inside the picture.
    whole: a close view was fitted to a part of the athlete, the rest of the body is drawn as far as the picture goes."""
    from .render import equip_points
    extra = [p.verts[::3] for p in poses[:: max(1, len(poses) // 8)]] if whole else []
    for p in poses[:: max(1, len(poses) // 4)]:
        for e in p.equip:
            if e["kind"] == "_seg":
                extra.append(np.array([e["p0"], e["p1"]]))
            else:
                extra.append(equip_points(e))
    return np.concatenate([pts] + extra) if extra else pts


def set_border_np(bpy, pts, cam, tgt, lens, aspect=1.5):
    """Render region around every point (and its floor shadow), projected
    exactly (all points, no subsampling, so implement extremes stay in)."""
    d = (np.asarray(cam) - np.asarray(tgt))
    d = d / np.linalg.norm(d)
    right = np.cross(-d, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, -d)
    allp = np.concatenate([pts, pts * np.array([1, 1, 0])])
    rel = allp - cam
    z = rel @ (-d)
    th = 18.0 / lens
    u = (rel @ right) / z / th          # -1..1 across the width
    v = (rel @ up) / z / (th / aspect)
    x0, x1 = (u.min() + 1) / 2, (u.max() + 1) / 2
    y0, y1 = (v.min() + 1) / 2, (v.max() + 1) / 2
    sc = bpy.context.scene
    sc.render.use_border = True
    sc.render.use_crop_to_border = False
    sc.render.border_min_x = float(max(0.0, x0 - 0.1))
    sc.render.border_max_x = float(min(1.0, x1 + 0.1))
    sc.render.border_min_y = float(max(0.0, y0 - 0.08))
    sc.render.border_max_y = float(min(1.0, y1 + 0.06))


def camera_points(poses, rig=None, gender="m", fit_equip=()):
    """The camera is fitted to the athlete over the whole loop (with the hair)
    plus what the hands hold and moving parts attached to the body (bar,
    dumbbells, sled, handles).  Benches, machines, towers, straps, cables and
    bands are not part of the fit: they may run out of the frame, the athlete
    stays large, unless the row names them in params "fit_equip" (ids or
    kinds), for a support the picture must show whole (feet on a bench).
    Equipment marked "fit" (a hanging athlete's bar station) is fitted whole."""
    from .render import equip_points
    body = [p.verts[::2] for p in poses]
    if rig is not None:
        from .scene import bun_points, crown_points
        hair = bun_points if gender == "f" else crown_points
        body += [hair(rig, D, Hp) for p in poses for D, Hp in getattr(p, "heads", [(p.D, p.Hp)]) if D is not None]
    body = np.concatenate(body)
    held = []
    for p in poses:
        for e in p.equip:
            if e.get("fit") == "far" and e["kind"] != "_seg":     # only the far end (a landmine sleeve with its plate)
                q = equip_points(e)
                r = np.linalg.norm(q - np.asarray(e["M"])[:3, 3], axis=1)
                held.append(q[r > 0.75 * r.max()])
                continue
            if e["kind"] in ("_seg", "landmine_bar"):    # the landmine sleeve is in the hands; its pivot may leave the frame
                continue
            if e.get("hand") or e.get("bone") or e.get("dyn") or e.get("fit") or e["id"] in fit_equip or e["kind"] in fit_equip:
                held.append(equip_points(e))
    return np.concatenate([body] + held) if held else body


GROUND_MAX = 1.30
SUPPORT_MAX = 1.22      # so much further away may the camera go to show a small support whole
SUPPORTS = ("plyo_box", "step", "calf_block", "foam_roller", "stability_ball", "bosu", "bosu_dn", "dip_station", "hurdle", "cone", "parallettes",
            "knee_pad", "ghd", "roman_chair", "bench", "preacher", "ab_wheel", "tire")


def support_points(poses):
    """The small things the athlete stands, sits, lies or leans on, each as the points of its whole shape over the loop."""
    from .render import equip_points
    out = {}
    for p in poses[:: max(1, len(poses) // 8)]:
        for e in p.equip:
            if e["kind"] in SUPPORTS and not (e.get("hand") or e.get("bone") or e.get("fit") is False):
                out.setdefault(str(e.get("id")) + e["kind"], []).append(equip_points(e))
    return [np.concatenate(v) for v in out.values()]


def ground_points(poses, body):
    """Where the support of an athlete who never touches the floor stands on it: the feet of the bench or machine under the body (or the spot
    below the body); empty when the athlete is on the floor."""
    from .render import equip_mesh
    if float(body[:, 2].min()) < 0.075:
        return np.zeros((0, 3))
    lo, hi = body.min(0) - 0.05, body.max(0) + 0.05
    out = [np.array([[*(0.5 * (lo + hi))[:2], 0.0]])]
    for e in poses[0].equip:
        if e["kind"] in ("_seg", "mat") or e.get("hand") or e.get("bone"):
            continue
        q = equip_mesh(e)
        if q is None:
            continue
        v = np.asarray(q[0], float)
        m = (v[:, 2] < 0.07) & (v[:, 0] > lo[0]) & (v[:, 0] < hi[0]) & (v[:, 1] > lo[1]) & (v[:, 1] < hi[1])
        if m.any():
            out.append(v[m] * [1, 1, 0])
    return np.concatenate(out)


def project(pts, cam, tgt, lens, aspect=1.5):
    d = (np.asarray(cam) - np.asarray(tgt))
    d = d / np.linalg.norm(d)
    right = np.cross(-d, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, -d)
    rel = pts - cam
    z = rel @ (-d)
    th = 18.0 / lens
    return (rel @ right) / z / th, (rel @ up) / z / (th / aspect)


def pose_hash(poses, cam=None):
    """Fingerprint of a solved loop (body at 2 mm, implements at 2 mm, camera):
    a later run with changed code re-renders only moves whose loop changed."""
    import hashlib
    h = hashlib.sha1()
    for p in poses:
        h.update(np.round(p.verts[::11] / 0.002).astype(np.int32).tobytes())
        for e in p.equip:
            if e["kind"] == "_seg":
                h.update(np.round(np.concatenate([e["p0"], e["p1"]]) / 0.002).astype(np.int32).tobytes())
            else:
                h.update(e["kind"].encode())
                h.update(np.round(np.asarray(e["M"])[:3, :] / 0.002).astype(np.int32).tobytes())
    if cam is not None:
        h.update(np.round(np.asarray(cam) / 0.005).astype(np.int32).tobytes())
    return h.hexdigest()[:16]


def athlete_fraction(poses, cam, tgt, lens):
    """Largest share of the frame height or width the athlete's bounding box
    (over the whole loop) covers."""
    B = np.concatenate([p.verts[::3] for p in poses])
    u, v = project(B, cam, tgt, lens)
    return float(max((v.max() - v.min()) / 2.0, (u.max() - u.min()) / 2.0))


FIT_MARGIN = 0.05      # share of the half frame kept free above / below the athlete ...
FIT_MARGIN_H = 0.08    # ... and left / right (long floor bodies reached the side edges)
DEPTH_TRIGGER = 1.52   # farthest / nearest body depth above which the near end balloons ...
DEPTH_TARGET = 1.42    # ... and the camera backs off (longer lens) until about this
LENS_MAX = 135.0
DEEP_MARGIN = 0.08     # those deep views also keep a wider free border (near hands / feet at the edge)


def depth_ratio(pts, cam, tgt):
    d = np.asarray(cam) - np.asarray(tgt)
    d = d / np.linalg.norm(d)
    z = (pts - cam) @ (-d)
    return float(z.max() / max(z.min(), 1e-3))


def focus_points(foc, poses, rig, pts, body):
    """6.0: small movements are shown closer.  params "focus": "upper" (from the hips up), "head:0.6", "hands:0.45" or
    "handR:0.4" (what lies within that many metres of it, over the whole loop); the rest may run out of the frame."""
    what, _, r = foc.partition(":")
    if what == "upper":
        z = min(p.Hp[rig.bi("root")][2] for p in poses) - 0.16
        return pts[pts[:, 2] > z], body[body[:, 2] > z]
    r = float(r or 0.5)
    c = []
    for p in poses:
        if what == "head":
            c.append(p.verts[rig.vert_bone("head")].mean(0) if hasattr(rig, "vert_bone") else np.asarray(p.Hp[rig.bi("head")]) + p.D[rig.bi("head")] @ np.array([0, 0.03, 0.1]))
        else:
            c += [np.asarray(p.Hp[rig.bi(f"wrist.{sd}")]) for sd in ("LR" if what == "hands" else what[-1])]
    c = np.array(c)
    near = lambda q: np.min(np.linalg.norm(q[:, None, :] - c[None, ::3, :], axis=2), axis=1) < r
    a, b = pts[near(pts)], body[near(body)]
    return (a, b) if len(a) > 50 and len(b) > 10 else (pts, body)


def fit_view(poses, row, tpl, rig=None, gender="m"):
    """Camera over the whole loop.  When the body is deep along the view (lying
    toward the camera, legs reaching at it) a close camera makes the near end
    (head or feet) huge and soft: the camera then backs off with a longer lens
    (same frame fill) until the body's depth ratio is about DEPTH_TARGET.
    Views with a body depth ratio up to DEPTH_TRIGGER keep the row's /
    template's lens exactly."""
    from .render import fit_camera
    pts = camera_points(poses, rig, gender, tuple((row.get("_p") or {}).get("fit_equip") or ()))
    body = np.concatenate([p.verts[::9] for p in poses])
    ground = ground_points(poses, body)
    foc = (row.get("_p") or {}).get("focus")
    if foc and rig is not None:
        pts, body = focus_points(foc, poses, rig, pts, body)
    view = row["_view"] or tpl.view_angles()
    lens = float(row.get("lens") or tpl.lens)
    m_row = float((row.get("_p") or {}).get("fit_margin") or 0.0)      # a row may ask for a wider free border
    cam, tgt = fit_camera(pts, *view, lens=lens, margin=max(FIT_MARGIN_H, m_row), margin_v=max(FIT_MARGIN, m_row))
    if foc and rig is not None:
        # when the face is in a close view the whole person is shown, up to the hair; a head that is outside stays outside
        from .scene import bun_points, crown_points
        hair = np.concatenate([(bun_points if gender == "f" else crown_points)(rig, p.D, p.Hp) for p in poses])
        face = np.array([np.asarray(p.Hp[rig.bi("head")]) + p.D[rig.bi("head")] @ np.array([0, 0.09, 0.07]) for p in poses])
        if project(face, cam, tgt, lens)[1].max() < 1.0 < project(hair, cam, tgt, lens)[1].max():
            pts = np.concatenate([pts, hair] + [p.verts[::3] for p in poses])      # then the feet are not cut by a hand's breadth either
            cam, tgt = fit_camera(pts, *view, lens=lens, margin=max(FIT_MARGIN_H, m_row), margin_v=max(FIT_MARGIN, m_row))
    if not foc:
        far = SUPPORT_MAX * float(np.linalg.norm(cam - tgt))
        for q in sorted(support_points(poses), key=len):
            more = np.concatenate([pts, q])
            c2, t2 = fit_camera(more, *view, lens=lens, margin=max(FIT_MARGIN_H, m_row), margin_v=max(FIT_MARGIN, m_row))
            if float(np.linalg.norm(c2 - t2)) <= far:
                pts, cam, tgt = more, c2, t2
    if len(ground) and not foc:
        # an athlete who is on a machine or a bench all the time: the picture goes down to where it stands on the floor, as long as
        # the athlete does not get much smaller by that
        d0 = float(np.linalg.norm(cam - tgt))
        for k in (0.0, 0.25, 0.5, 0.75):
            more = np.concatenate([pts, ground * [1, 1, 0] + [0, 0, k * float(body[:, 2].min())]])
            c2, t2 = fit_camera(more, *view, lens=lens, margin=max(FIT_MARGIN_H, m_row), margin_v=max(FIT_MARGIN, m_row))
            if float(np.linalg.norm(c2 - t2)) <= GROUND_MAX * d0:
                pts, cam, tgt = more, c2, t2
                break
    if depth_ratio(body, cam, tgt) > DEPTH_TRIGGER:
        for _ in range(16):
            if depth_ratio(body, cam, tgt) <= DEPTH_TARGET or lens >= LENS_MAX:
                break
            lens = min(LENS_MAX, lens * 1.08)
            cam, tgt = fit_camera(pts, *view, lens=lens, margin=max(DEEP_MARGIN, FIT_MARGIN_H, m_row),
                                  margin_v=max(DEEP_MARGIN, m_row))
    return pts, cam, tgt, lens


MAT_LEN, MAT_W = 1.85, 0.62


def align_mats(poses, min_deg=25.0):
    """Exercise mats are laid out by the templates along +Y; side-lying and
    sideways bodies lie along X, so the mat ran across the body, away from
    the camera, and looked like a slab standing up behind the athlete.  When
    a low (floor) body is clearly elongated in plan (over the whole loop) and
    the mat is more than min_deg off its long axis, the mat is turned to that
    axis and centred under the body (one placement for the whole loop)."""
    mats = [e for p in poses for e in p.equip if e["kind"] == "mat"]
    if not mats or any(e.get("fixed") for e in mats):
        return False
    v = np.concatenate([p.verts[::7] for p in poses[:: max(1, len(poses) // 6)]])
    if np.percentile(v[:, 2], 90) > 0.95:          # standing / kneeling tall: the mat stays as placed
        return False
    xy = v[:, :2]
    c = xy.mean(0)
    w, vec = np.linalg.eigh(np.cov((xy - c).T))
    a = vec[:, 1]
    b = np.array([-a[1], a[0]])
    s = (xy - c) @ a
    t = (xy - c) @ b
    if (s.max() - s.min()) < 1.4 * (t.max() - t.min()):
        return False
    M0 = np.asarray(mats[0]["M"], float)
    ay = M0[:2, 1] / max(np.linalg.norm(M0[:2, 1]), 1e-9)
    ang = math.degrees(math.acos(min(1.0, abs(float(ay @ a)))))
    if ang < min_deg:
        return False
    ctr = c + a * 0.5 * (s.max() + s.min()) + b * 0.5 * (t.max() + t.min())
    if a[1] < 0:
        a = -a
    M = np.eye(4)
    M[:2, 0] = (a[1], -a[0])
    M[:2, 1] = a
    M[:3, 3] = (ctr[0], ctr[1], M0[2, 3])
    for e in mats:
        e["M"] = M.copy()
    return True


def solve_loop(tpl, ctx, tl, row, mirror):
    """Solve the unique phases; alternating sides reuse the right-side
    solution mirrored (exactly symmetric reps)."""
    poses = [None] * len(tl.unique)
    warm = None
    ctx.r._swing = {}
    ctx.r._laid = {}
    ctx.r._twist = {}            # forearm-twist continuity starts fresh for every move (deterministic)
    ctx.__dict__.pop("_cache", None)
    order = sorted(range(len(tl.unique)), key=lambda i: (tl.unique[i][2] == "L", tl.unique[i][1]))
    solved = {}
    # settle the starting pose once before the loop so the first two frames
    # come from the same (converged) solution
    r0 = dict(row)
    r0["_side"], r0["_phase"] = "R", tl.unique[order[0]][1]
    ctx.r._phase_el, ctx.r._held_el = None, set()
    warm = tpl.pose(ctx, tl.unique[order[0]][1], r0).info.get("adj")
    phs = [tl.unique[i][1] for i in order if tl.unique[i][2] != "L"]
    step = [(b - a) for a, b in zip(phs, phs[1:])] + [0.05]
    fast = bool(getattr(tpl, "fast", False))
    if tl.kind == "cycle" and len(phs) >= 12:                  # a loop: come in from its end, so that the last and the first picture fit together
        for q in phs[-max(4, len(phs) // 9):]:
            ctx.r.note_elbows(tpl.pose(ctx, q, dict(r0, _phase=q), warm=warm), step[0], fast)
    memo = {}                                                  # what the arms remembered before each picture
    lays = {}
    for again in (False, True):
        done = 0
        for i in order:
            key, ph, side = tl.unique[i]
            if side == "L":
                src = solved.get(("R", round(ph, 6)))
                if src is not None:
                    poses[i] = mirror.pose(src)
                    continue
            r = dict(row)
            r["_side"] = side or "R"
            r["_phase"] = ph
            memo[i] = {k: dict(ctx.r.__dict__.get(k) or {}) for k in ("_swing", "_laid", "_twist")}
            p = _posed(tpl, ctx, ph, r, warm, lays.get(i))
            warm = p.info.get("adj")
            ctx.r.note_elbows(p, step[done], fast)
            done += 1
            poses[i] = p
            solved[(side or "R", round(ph, 6))] = p
        if not again:
            lays = _calm_lay(ctx, tl, order, poses)
            if lays:                                           # the body leaves the mat little by little: once more with that
                warm = _posed(tpl, ctx, tl.unique[order[0]][1], r0, None, lays.get(order[0])).info.get("adj")
                if tl.kind != "cycle":
                    ctx.r._swing, ctx.r._laid, ctx.r._twist = {}, {}, {}
                    ctx.r._phase_el, ctx.r._held_el = None, set()
                continue
        if again or tl.kind != "cycle" or len(order) < 12:
            break
        # the elbows went round and came back on another side: once more, from where they ended
        J = [ctx.r.bi(f"{n}.{sd}") for n in ("lowerarm01", "wrist") for sd in "LR"]
        at = lambda k: np.array([np.asarray(poses[order[k]].Hp[j], float) for j in J])
        gap = np.linalg.norm(at(0) - at(-1), axis=1)
        near = np.maximum(np.linalg.norm(at(-1) - at(-2), axis=1), np.linalg.norm(at(1) - at(0), axis=1))
        if float((gap - 1.6 * near).max()) < 0.03:
            break
    ctx.r._phase_el, ctx.r._held_el = None, set()
    _calm_elbows(tpl, ctx, tl, row, mirror, order, poses, fast, memo)
    _calm_turns(tpl, ctx, tl, row, mirror, order, poses, memo)
    if (row.get("_p") or {}).get("mirror"):                    # drawn with the other side than the written steps begin with: seen in the mirror, camera too
        v = row.get("_view") or tpl.view_angles()
        row["_view"] = (-float(v[0]),) + tuple(v[1:])
        poses = [mirror.pose(p) for p in poses]
    return poses


def _posed(tpl, ctx, ph, row, warm, lay=None):
    """A picture of the clip; lay: how the body lies in it, when that is already known."""
    ctx.r._force_lay = lay
    try:
        return tpl.pose(ctx, ph, row, warm=warm)
    finally:
        ctx.r._force_lay = None


def _calm_lay(ctx, tl, order, poses):
    """A head, a back or a leg that lies on the mat and is drawn on its way up leaves the mat over several pictures, not all at once when it
    is clear of it: how much of the lying is left goes down evenly.  -> {picture: ((neck, trunk), turns of the legs, how soft they lie)}"""
    r = ctx.r
    ks = [i for i in order if tl.unique[i][2] != "L"]
    n, cyc = len(ks), tl.kind == "cycle"
    L = [poses[i].info.get("laid") for i in ks]
    if n < 12 or any(x is None for x in L) or not any(x[0] or x[1] for x in L):
        return {}
    X = np.array([[*(x[0] or (0.0, 0.0)), *(float(x[1].get(sd, 0.0)) for sd in "LR"), *(float(x[2].get(sd, 0.0)) for sd in "LR")] for x in L], float)
    at = (lambda j: j % n) if cyc else (lambda j: -j if j < 0 else (2 * (n - 1) - j if j > n - 1 else j))
    J = [r.bi(q) for q in ("head", "spine01", "foot.L", "foot.R")]
    H = np.array([[float(np.asarray(poses[i].Hp[j], float)[2]) for j in J] for i in ks])
    hard = False
    for k in range(n):
        jerk = np.abs(H[at(k + 1)] - 2 * H[k] + H[at(k - 1)])
        Y = X[[at(j) for j in range(k - 2, k + 3)]]
        moved = (Y.max(axis=0) - Y.min(axis=0))[:4]
        hard = hard or (jerk[0] > 0.028 and moved[:2].max() > 3.0) or (jerk[1] > 0.022 and moved[:2].max() > 2.0) or (jerk[2:].max() > 0.040 and moved[2:4].max() > 2.0)
    if not hard:
        return {}
    sig = 2.3 * max(1.0, (n - 1) / (24.0 if not cyc else 48.0))
    w = np.array([math.exp(-0.5 * (d / sig) ** 2) for d in range(-int(3 * sig), int(3 * sig) + 1)])
    w /= w.sum()
    m = len(w) // 2
    S = np.array([sum(w[d + m] * X[at(k + d)] for d in range(-m, m + 1)) for k in range(n)])
    if not cyc:                                                # at the ends the body lies as it is drawn to lie
        for k in range(n):
            e = min(1.0, min(k, n - 1 - k) / (1.5 * sig))
            S[k] = X[k] + (S[k] - X[k]) * e
    out = {}
    for k, i in enumerate(ks):
        q, d, a, b, sa, sb = (float(v) for v in S[k])
        out[i] = ((q, d) if abs(q) > 1e-3 or abs(d) > 1e-3 else None, {sd: v for sd, v in (("L", a), ("R", b)) if abs(v) > 1e-3}, {sd: v for sd, v in (("L", sa), ("R", sb)) if v > 1e-4})
    return out


def _calm_elbows(tpl, ctx, tl, row, mirror, order, poses, fast, memo):
    """An elbow that has to change from one side of the arm to the other does it over a few pictures instead of one: the turn of
    each elbow about the line from the shoulder to the wrist is smoothed along the clip and those pictures are solved again."""
    r = ctx.r
    ks = [i for i in order if tl.unique[i][2] != "L"]
    n, cyc = len(ks), tl.kind == "cycle"
    if n < 5:
        return
    force, keep = {}, {}
    unit = lambda v: v / max(float(np.linalg.norm(v)), 1e-9)
    for sd in "LR":
        jj = [r.bi(f"{q}.{sd}") for q in ("upperarm01", "lowerarm01", "wrist")]
        P = np.array([[np.asarray(poses[i].Hp[j], float) for j in jj] for i in ks])
        if any("ua" in ((poses[i].info.get("spec") or {}).get("arm", {}).get(sd) or {"ua": 1}) for i in ks):
            continue                                       # an arm that is drawn joint by joint
        ax = np.array([unit(p[2] - p[0]) for p in P])
        v = P[:, 1] - P[:, 0]
        v = v - ax * np.sum(v * ax, axis=1)[:, None]
        rad = np.linalg.norm(v, axis=1)
        v = np.array([unit(q) for q in v])
        for k in range(n):
            if rad[k] > 0.004:
                keep.setdefault(k, {})[sd] = v[k]
        dl = np.zeros(n + 1)                               # turn from one picture to the next (the last one: back to the first)
        for k in range(1, n + (1 if cyc else 0)):
            a, b = k - 1, k % n
            c, w = float(np.clip(ax[a] @ ax[b], -1, 1)), np.cross(ax[a], ax[b])
            t = v[a] * c + np.cross(w, v[a]) + w * float(w @ v[a]) / (1 + c) if c > -0.999 else v[a]
            dl[k] = math.atan2(float(np.cross(t, v[b]) @ ax[b]), float(t @ v[b]))
        hop = max((min(rad[k - 1], rad[k % n]) * abs(dl[k]) for k in range(1, n + (1 if cyc else 0)) if abs(dl[k]) > math.radians(18)), default=0.0)
        if hop < 0.028:
            continue
        al = np.cumsum(dl[:n])
        full = float(al[-1] + dl[n])
        wt = np.clip(rad / 0.05, 0.05, 1.0)
        sig = 1.35 if fast else 1.8
        out = np.zeros(n)
        for k in range(n):
            num = den = 0.0
            for d in range(-7, 8):
                j = k + d
                if cyc:
                    x, i = al[j % n] + full * (j // n), j % n
                else:                                      # a repetition turns round at its ends
                    i = -j if j < 0 else 2 * (n - 1) - j if j > n - 1 else j
                    i = min(max(i, 0), n - 1)
                    x = al[i]
                g = math.exp(-0.5 * (d / sig) ** 2) * wt[i]
                num, den = num + g * x, den + g
            out[k] = num / den
        for k in range(n):
            a = float(out[k] - al[k])
            if abs(a) > math.radians(1.5):
                force.setdefault(k, {})[sd] = v[k] * math.cos(a) + np.cross(ax[k], v[k]) * math.sin(a)
    if not force:
        return
    warm = None
    for k, i in enumerate(ks):
        warm = poses[i].info.get("adj")
        if k in force:
            q = dict(row)
            q["_side"], q["_phase"] = tl.unique[i][2] or "R", tl.unique[i][1]
            r._force_el = {**keep.get(k, {}), **force[k]}        # the other arm stays as it was
            for name, was in memo[i].items():
                setattr(r, name, dict(was))
            try:
                poses[i] = _posed(tpl, ctx, tl.unique[i][1], q, warm, poses[i].info.get("laid"))
            finally:
                r._force_el = None
    done = {round(tl.unique[i][1], 6): poses[i] for i in ks}
    for i in order:
        if tl.unique[i][2] == "L" and round(tl.unique[i][1], 6) in done:
            poses[i] = mirror.pose(done[round(tl.unique[i][1], 6)])


def _quat(R):
    """Unit quaternion (w, x, y, z) of a rotation."""
    R = np.asarray(R, float)
    K = np.array([[R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
                  [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
                  [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0],
                  [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], R[0, 0] + R[1, 1] + R[2, 2]]]) / 3.0
    w, V = np.linalg.eigh(K)
    q = V[[3, 0, 1, 2], int(np.argmax(w))]
    return q if q[0] >= 0 else -q


def _rotm(q):
    w, x, y, z = np.asarray(q, float) / max(float(np.linalg.norm(q)), 1e-9)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


CALM = 40.0        # a hand or a foot that turns further than this from one picture to the next ...
CALM_STEP = 26.0   # ... turns over several pictures, about this far in each
IN_GRIP = ("kettlebell-halo", "dumbbell-halo-to-oblique-crunch")      # here the fists turn on what they hold


def _spread(X, st, held, cyc, near):
    """X: how a hand (or a foot) is held in each picture of a clip (rows of numbers that may be mixed), st: how far it turns from each
    picture to the next.  A turn made in one picture is spread over the pictures around it in which the hand is free (held: it stands
    or lies on something there).  near(a, b): b written so that it follows on a.  -> {picture: new row}"""
    n = len(X)
    m = n if cyc else n - 1
    out = {}
    hot = [k for k in range(m) if st[k] > CALM and st[k] > 1.8 * max(st[(k - 1) % m] if cyc or k else 0.0, st[(k + 1) % m] if cyc or k < m - 1 else 0.0) + 14.0]
    pos = (lambda j: j % n) if cyc else (lambda j: -j if j < 0 else (2 * (n - 1) - j if j > n - 1 else j))
    for k in hot:
        best = None
        for h in range(1, 11):
            lo, hi = k + 1 - h, k + h                       # pictures lo .. hi may change
            if not cyc:
                lo, hi = max(lo, 0), min(hi, n - 1)
            keep = []                                       # only the pictures that hang together with the turn
            for j, d in ((k, -1), (k + 1, 1)):
                while lo <= j <= hi and not held[j % n]:
                    keep.append(j)
                    j += d
            if not keep or len(keep) >= n - 2:
                break
            seq = list(range(min(keep) - 2, max(keep) + 3))
            q = [X[pos(seq[0])]]
            for j in seq[1:]:
                q.append(near(q[-1], X[pos(j)]) if j not in keep else q[-1])
            q = np.array(q)
            free = [i for i, j in enumerate(seq) if j in keep]
            N = len(seq)
            rows = []
            for i in range(1, N - 1):
                e = np.zeros(N)
                e[i - 1], e[i], e[i + 1] = 1, -2, 1
                rows.append(e)
            for i in range(N - 1):
                e = np.zeros(N)
                e[i], e[i + 1] = -0.5, 0.5
                rows.append(e)
            A = np.array(rows)
            fix = [i for i in range(N) if i not in free]
            z = q.copy()
            z[free] = np.linalg.lstsq(A[:, free], -A[:, fix] @ q[fix], rcond=None)[0]
            big = max(float(np.abs(z[i + 1] - z[i]).max()) for i in range(N - 1))
            if best is None or big < best[0] - 0.5:
                best = (big, {pos(seq[i]): z[i] for i in free})
            if big <= CALM_STEP:
                break
        if best is not None and best[0] < 0.85 * st[k]:
            out.update(best[1])
    return out


def _calm_turns(tpl, ctx, tl, row, mirror, order, poses, memo):
    """Hands on their way from one place to another turn over evenly instead of all at once in the middle, and always the way a
    forearm can turn (counted from the forearm, not from the room); feet too."""
    if row["key"] in getattr(tpl, "as_drawn", ()):
        return
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from .render import equip_mesh
    r = ctx.r
    ks = [i for i in order if tl.unique[i][2] != "L"]
    n, cyc = len(ks), tl.kind == "cycle"
    if n < 6:
        return
    force = {}
    trees = {}

    def tree(i):
        if i not in trees:
            V, F, m = [], [], 0
            for e in poses[i].equip:
                q = equip_mesh(e)
                if q is None:
                    continue
                V += [list(map(float, v)) for v in q[0]]
                F += [[a + m for a in f] for f in q[1]]
                m += len(q[0])
            trees[i] = BVHTree.FromPolygons(V, F) if F else None
        return trees[i]

    ang = lambda a, b: math.degrees(math.acos(max(-1.0, min(1.0, (float(np.sum(a * b)) - 1) / 2))))
    nxt = [(k, (k + 1) % n) for k in range(n if cyc else n - 1)]
    at = lambda i, nm: np.asarray(poses[i].Hp[r.bi(nm)], float)

    def pole(i, sd):
        S, E, W = (at(i, f"{nm}.{sd}") for nm in ("upperarm01", "lowerarm01", "wrist"))
        v = np.cross(np.cross(W - S, E - S), W - S)
        q = float(np.linalg.norm(v))
        return v / q if q > 1e-6 else None

    for sd in "LR":
        w = r.bi(f"wrist.{sd}")
        R = [np.asarray(poses[i].D[w], float) for i in ks]
        P = [pole(i, sd) for i in ks]
        if all(p is not None for p in P):
            X = []
            for i, Rh, p in zip(ks, R, P):
                tw, be = r.hand_rel(sd, at(i, f"upperarm01.{sd}"), at(i, f"lowerarm01.{sd}"), at(i, f"wrist.{sd}"), p, Rh @ r.hand_rest[sd]["F"])
                X.append(np.concatenate([[tw], np.degrees(be)]))
            X = np.array(X)
            hinge = [np.asarray(poses[i].D[r.bi(f"upperarm01.{sd}")], float) for i in ks]
            st = []
            for a, b in nxt:
                d = abs(X[a][0] - X[b][0])
                # (a straight arm may take its elbow round: the forearm does not turn then)
                st.append(max(ang(R[a], R[b]), d if ang(hinge[a], hinge[b]) < 30.0 else 0.0))
            if max(st) > CALM:
                cols = [j for j, nm in enumerate(r.names) if nm.startswith(("wrist", "metacarpal", "finger")) and nm.endswith("." + sd)]
                mask = np.where(np.asarray(r.W[:, cols].sum(1)).ravel() > 0.6)[0]
                held = []
                for i in ks:
                    on = float(poses[i].verts[mask, 2].min()) < 0.010
                    if not on and row["key"] not in IN_GRIP and tree(i) is not None:
                        for nm in ("grip", "palm"):
                            p = at(i, f"wrist.{sd}") + np.asarray(poses[i].D[w], float) @ r.hand_rest[sd][nm]
                            hit = tree(i).find_nearest(Vector(p))
                            on = on or (hit[0] is not None and hit[3] < 0.024)
                    held.append(on)
                for k, x in _spread(X, st, held, cyc, lambda a, b: b).items():
                    force.setdefault(k, {}).setdefault("hand", {})[sd] = (float(x[0]), np.radians(x[1:]))
        f = r.bi(f"foot.{sd}")
        R = [np.asarray(poses[i].D[f], float) for i in ks]
        st = [ang(R[a], R[b]) for a, b in nxt]
        if max(st) > CALM:
            cols = [j for j, nm in enumerate(r.names) if nm.startswith(("foot", "toe")) and nm.endswith("." + sd)]
            mask = np.where(np.asarray(r.W[:, cols].sum(1)).ravel() > 0.6)[0]
            held = [float(poses[i].verts[mask, 2].min()) < 0.010 for i in ks]
            Q = np.array([_quat(q) for q in R]) * 114.6                # (counted like degrees)
            for k, x in _spread(Q, st, held, cyc, lambda a, b: b if float(a @ b) >= 0 else -b).items():
                force.setdefault(k, {}).setdefault("foot", {})[sd] = _rotm(x)
    if not force:
        return
    for k, i in enumerate(ks):
        if k not in force:
            continue
        q = dict(row)
        q["_side"], q["_phase"] = tl.unique[i][2] or "R", tl.unique[i][1]
        el = {sd: v for sd, v in ((sd, pole(i, sd)) for sd in "LR") if v is not None}      # both elbows stay on their side
        r._force_el, r._force_hand, r._force_foot = el, force[k].get("hand"), force[k].get("foot")
        for name, was in memo[i].items():
            setattr(r, name, dict(was))
        try:
            poses[i] = _posed(tpl, ctx, tl.unique[i][1], q, poses[i].info.get("adj"), poses[i].info.get("laid"))
        finally:
            r._force_el = r._force_hand = r._force_foot = None
    done = {round(tl.unique[i][1], 6): poses[i] for i in ks}
    for i in order:
        if tl.unique[i][2] == "L" and round(tl.unique[i][1], 6) in done:
            poses[i] = mirror.pose(done[round(tl.unique[i][1], 6)])


def view_dir(az, el):
    """Unit vector from the athlete toward the camera (azimuth from +Y toward +X, as in fit_camera)."""
    a, e = math.radians(az), math.radians(el)
    return np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])


def second_view(poses, view, body, keys, weights, row=None):
    """6.0: the second camera of an exercise.  Among cameras 60-180 degrees round from the first one it takes the one
    that sees most of the working muscles and of the athlete, past benches, racks and towers, over the whole loop.
    A move can name its own second camera in the data (params: second = [yaw, pitch])."""
    own = ((row or {}).get("_p") or {}).get("second")
    if own:
        return (float(own[0]), float(own[1])) + tuple(view[2:])
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from .render import equip_mesh
    yaw, pitch = float(view[0]), float(view[1])
    rg = body.rig
    m = np.zeros(len(rg.verts))
    for k, w in zip(keys, weights):
        m = np.maximum(m, body.mus_body[k] * (1.0 if w > 0.99 else 0.5))
    rng = np.random.default_rng(3)
    mi = np.where(m > 0.45)[0]
    mi = rng.choice(mi, min(140, len(mi)), replace=False) if len(mi) else mi
    bi = rng.choice(len(rg.verts), 120, replace=False)
    sel = [poses[0], poses[len(poses) // 2], poses[-1]]
    score = {}
    for p in sel:
        v = p.verts[:len(rg.verts)]
        V, F, n = [v], [rg.faces.tolist()], len(v)
        mate = p.verts[len(rg.verts):]                                      # a partner in front hides the athlete as well
        if len(mate) == len(rg.verts):
            V.append(mate)
            F.append([[i + n for i in f] for f in rg.faces.tolist()])
            n += len(mate)
        for e in p.equip:
            q = equip_mesh(e)
            if q is None:
                continue
            V.append(q[0])
            F.append([[i + n for i in f] for f in q[1]])
            n += len(q[0])
        tree = BVHTree.FromPolygons(np.concatenate(V).tolist(), [f for fs in F for f in fs])
        c = v.mean(0)
        pel = p.D[0] if p.D is not None else np.eye(3)
        fwd, dwn = pel @ np.array([0, 1.0, 0]), pel @ np.array([0, 0, -1.0])
        for da in (60, 80, 100, 120, 150, 180, -60, -80, -100, -120, -150):
            for pt in (8.0, 22.0):
                a = view_dir(yaw + da, pt)
                cam = c + a * 4.2
                s = 0.0
                for idx, k in ((mi, 1.0), (bi, 0.45)):
                    if not len(idx):
                        continue
                    see = 0
                    for j in idx:
                        d = v[j] - cam
                        L = np.linalg.norm(d)
                        h = tree.ray_cast(Vector(cam), Vector(d / L))
                        see += h[0] is not None and h[3] > L - 0.02
                    s += k * see / len(idx)
                # never up between the legs, and rather a three-quarter back view than one straight from behind
                s -= 1.1 * float(np.clip((a @ dwn - 0.30) / 0.35, 0, 1)) + 0.30 * float(np.clip((-(a @ fwd) - 0.74) / 0.18, 0, 1))
                # a view well away from the first one tells more; a level camera is calmer than a high one
                s += 0.16 * math.sin(math.radians(min(abs(da), 120)) * 0.75) - 0.02 * (pt > 10)
                score[(da, pt)] = score.get((da, pt), 0) + s
    (da, pt), _ = max(score.items(), key=lambda x: x[1])
    return (yaw + da, pt) + tuple(view[2:])


_CTX2 = {}


class _Both:
    """Main pose with the partner's body and equipment added (camera fit and render border)."""
    def __init__(self, p, q):
        self.verts = np.concatenate([p.verts, q.verts]) if q is not None else p.verts
        self.D, self.Hp, self.info = p.D, p.Hp, p.info
        self.heads = [(x.D, x.Hp) for x in (p, q) if x is not None]
        self.equip = list(p.equip) + (list(q.equip) if q is not None else [])


def solve_partner(row, poses, tl, gender):
    """Second person of a partner exercise (tpl_x54.PARTNER): one pose per unique phase, solved on its own
    rig after the athlete (the partner may hold the athlete's ankles or a band from the athlete's hands)."""
    from . import tpl_x54b as tpl_x54
    from .poses import Ctx
    if row["key"] not in tpl_x54.PARTNER:
        return None, None
    if gender not in _CTX2:
        _CTX2[gender] = Ctx(gender)
    c2 = _CTX2[gender]
    c2.r._twist = {}
    c2.r._swing = {}
    c2.r._laid = {}
    c2.__dict__.pop("_cache", None)
    out, warm = [], None
    for i, (_, ph, side) in enumerate(tl.unique):
        q = tpl_x54.partner_pose(c2, ph, row, poses[i], side or "R", warm)
        warm = q.info.get("adj")
        out.append(q)
    return c2, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--moves", required=True)
    ap.add_argument("--gender", required=True, choices=["m", "f"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--keys", action="store_true", help="--only holds keys alone, not template names")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=10 ** 9)
    ap.add_argument("--only", default="")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--samples", type=int, default=2)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--res", default="")
    ap.add_argument("--style", default="v3", choices=["v3", "v4", "v5", "v6"],
                    help="v4: 600x400, 36 frames, sportswear, studio light, secondary motion, 120-220 KB")
    ap.add_argument("--angle", type=int, default=1, choices=[1, 2],
                    help="v6: 1 = the exercise's own camera, 2 = the second camera (files <key>.b<sfx>.*)")
    ap.add_argument("--preview", action="store_true", help="render only the start / middle / end poses (sheets, no WebP)")
    args = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import bpy
    from PIL import Image
    from . import scene, equipment as EQ, templates, muscles, motion, qa3, spec3
    from .poses import Ctx
    from .render import fit_camera, place_equipment
    from .mirror import Mirror

    rows = list(csv.DictReader(open(args.moves, encoding="utf-8")))
    rows = rows[args.start:args.end]
    if args.only:
        keep = set(args.only.split(","))
        rows = [r for r in rows if r["key"] in keep or (not args.keys and (r["name_en"] in keep or r["template"] in keep))]
    os.makedirs(args.out, exist_ok=True)
    frames_dir = os.path.join(args.out, "_frames")
    sheet_dir = os.path.join(args.out, "_sheet")
    qa_dir = os.path.join(args.out, "_qa")
    for d in (frames_dir, sheet_dir, qa_dir):
        os.makedirs(d, exist_ok=True)
    sfx = "" if args.gender == "m" else ".f"

    from . import paint
    v6 = args.style == "v6"        # 6.0: new athletes, clothes and navy gym (look6, mat6, room6, muscle6)
    v5 = args.style in ("v5", "v6")
    if v6:
        paint.set_style("v4")
        scene.STYLE = "v6"
        templates.SECONDARY = True
        motion.set_frames(48)
        ENC.update(max_kb=200, target_kb=110, q0=84, q_floor=66, sharpen=False, thumb_size=None)
        if args.samples == 2:
            args.samples = 4
        if args.angle == 2:
            sfx = ".b" + sfx
    elif v5:                     # 5.5: the v4 look, larger, 48 frames, red effort highlight, MP4 video
        args.style = "v4"
        scene.HL5 = True
    if args.style == "v4":
        paint.set_style("v4")
        scene.STYLE = "v4"
        templates.SECONDARY = True
        motion.set_frames(48 if v5 else 36)
        ENC.update(max_kb=220, target_kb=120, q0=90, q_floor=72, sharpen=True, thumb_size=None)
    res = tuple(int(v) for v in (args.res or ("1080x720" if v6 else "900x600" if v5 else ("600x400" if args.style == "v4" else "480x320"))).split("x"))
    if args.style == "v4" and args.samples == 2:
        args.samples = 4          # 2 samples leave stair-stepped hair / limb edges at 600x400
    scene.init(threads=args.threads, samples=args.samples, res=res)
    cy = bpy.context.scene.cycles
    try:  # albedo + normal guided denoising: crisp edges at few samples
        cy.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        v4 = args.style in ("v4", "v6")     # v4: accurate prefilter keeps cloth / hair / face detail (no smearing)
        cy.denoising_prefilter = os.environ.get("ARTGEN_PREFILTER", "ACCURATE" if v4 else "FAST")
        cy.denoising_quality = os.environ.get("ARTGEN_DNQ", "BALANCED" if v4 else "FAST")
    except Exception:
        pass
    bpy.data.objects["floor"].scale = (9.0, 9.0, 1.0)   # floor edge far beyond the horizon of any camera
    ctx = Ctx(args.gender)
    if v6:
        from . import look6, rest6, room6
        from .clear6 import Clear, Taut
        from .finger6 import Fingers
        make_body = lambda r_, second=False: look6.Athlete(r_, args.gender, partner=second)
    else:
        make_body = lambda r_, second=False: scene.BodyObjects(r_, args.gender)
    body = make_body(ctx.r)
    body2 = None
    mirror = Mirror(ctx.r)
    t_all = time.time()
    n_done = 0
    left = {"made": {}}
    clear = rest = taut = fingers = None

    def work(row):
        nonlocal body2, n_done, clear, rest, taut, fingers
        key = row["key"]
        webp = os.path.join(args.out, f"{key}{sfx}.webp")
        mp4 = os.path.join(args.out, f"{key}{sfx}.mp4")
        thumb = os.path.join(args.out, f"{key}{sfx}.thumb.webp")
        if args.skip_existing and (v6 or os.path.exists(webp)) and os.path.exists(thumb) and (not v5 or os.path.exists(mp4)):
            return
        t0 = time.time()
        row = spec3.expand(row)
        try:
            tpl = templates.get(row["template"])
        except KeyError as e:
            print(f"[{args.gender}] {key} ERROR {e}", flush=True)
            return
        tl = motion.timeline(**row["_tempo"], linear=tpl.linear)
        poses = solve_loop(tpl, ctx, tl, row, mirror)
        align_mats(poses)
        moved = laid = 0.0
        if v6 and row["template"] not in ("wrist_curl",) and os.environ.get("ARTGEN_CLEAR", "1") == "1":
            clear = clear or Clear(body)        # a bar in both hands lies on the clothes, not in them
            moved = clear.loop(poses, [u for u, _ in tl.frames], front="cross-body" in key or "clean" in key or "snatch" in key)
            if key in rest6.HANDS:              # a hand that rests on the body lies on it
                rest = rest or rest6.Rest(clear)
                moved = max(moved, rest.loop(poses, [u for u, _ in tl.frames], rest6.HANDS[key]))
            taut = taut or Taut(clear)          # bands, straps and cables lie on the body, not in it
            laid = taut.loop(poses)
        if v6 and os.environ.get("ARTGEN_CLEAR", "1") == "1":
            clear = clear or Clear(body)
            fingers = fingers or Fingers(clear)      # fingers that would sink into the clothes lie on them
            moved = max(moved, fingers.loop(poses, [u for u, _ in tl.frames]))
        c2, pposes = solve_partner(row, poses, tl, args.gender)
        if pposes and body2 is None:
            body2 = make_body(c2.r, True)
            body2.set_highlight([])
        if body2 is not None:
            body2.show(bool(pposes))
        both = [_Both(p, pposes[i] if pposes else None) for i, p in enumerate(poses)]
        t_pose = time.time() - t0
        hl_keys, hl_w = muscles.highlight(row)
        body.set_highlight(hl_keys, hl_w)
        kind = (row.get("_tempo") or {}).get("kind", "rep")
        view = row["_view"] or tpl.view_angles()
        if args.angle == 2:
            view = second_view(both, view, body, hl_keys, hl_w, row)
            row["_view"] = view
        pts, cam, tgt, lens = fit_view(both, row, tpl, ctx.r, args.gender)
        scene.set_camera(cam, tgt, lens)
        set_border_np(bpy, _border_points(both, pts, bool((row.get("_p") or {}).get("focus"))), cam, tgt, lens)
        bpy.data.objects["floor"].location = (float(pts[:, 0].mean()), float(pts[:, 1].mean()), 0.0)
        made = left["made"] = {}
        imgs = []
        scene_bg = None
        sheet_idx = tl.sheet_indices()
        if args.preview and os.environ.get("ARTGEN_PREV_N"):
            nprev = int(os.environ["ARTGEN_PREV_N"])
            sheet_idx = sorted(set(int(round(v)) for v in np.linspace(0, len(poses) - 1, nprev)))
        for i, p in enumerate(poses):
            if args.preview and i not in sheet_idx:
                imgs.append(None)
                continue
            body.update(p.verts, p.D, p.Hp)
            if v6:
                body.scale_highlight(effort(kind, tl.unique[i][1]))
            elif v5:
                body.set_highlight(hl_keys, hl_w, effort(kind, tl.unique[i][1]))
            if pposes:
                body2.update(pposes[i].verts, pposes[i].D, pposes[i].Hp)
            seen = set()
            for e in both[i].equip:
                seen.add(e["id"])
                place_equipment(e, made, EQ)
            for eid, ob in made.items():
                hide = eid not in seen
                for o in [ob] + list(ob.children):
                    o.hide_render = hide
            fp = os.path.join(frames_dir, f"{key}{sfx}_{i}.png")
            if v6:
                room6.hold_materials()
            if v6 and scene_bg is None:
                hide = [o for b_ in (body, body2) if b_ is not None for o in b_.objects()]
                hide += [o for ob in made.values() for o in [ob] + list(ob.children)]
                room6.background(fp, hide)
                scene_bg = scene.BG6 = Image.open(fp).convert("RGBA").resize(res, Image.LANCZOS)
            scene.render_png(fp)
            imgs.append(feather(Image.open(fp).convert("RGBA"), bpy.context.scene.render))
        thumb_idx = spec3.thumb_index(row, tl)
        marked = None
        if args.preview:
            q, size = 0, 0
        elif v6:
            # 1080x720 MP4 and a 600x400 still; the animated pictures of 5.x stay for older apps
            q, size, marked = encode_video(imgs, tl.frames, mp4, thumb, thumb_idx, crf=int(os.environ.get("ARTGEN_CRF", "27")), thumb_size=(600, 400))
            marked = [im.resize((540, 360), Image.LANCZOS) if im is not None else None for im in marked]
        elif v5:
            # 900x600 MP4 for the new site and app, plus the 600x400 animated WebP and still for older apps
            _, vsize, _ = encode_video(imgs, tl.frames, mp4, None, thumb_idx)
            small = [im.resize((600, 400), Image.LANCZOS) if im is not None else None for im in imgs]
            q, size, marked = encode(small, tl.frames, webp, thumb, thumb_idx)
            size += vsize
        else:
            q, size, marked = encode(imgs, tl.frames, webp, thumb, thumb_idx)
        for j, u in enumerate(sheet_idx if args.preview else tl.sheet_indices()):
            if marked is not None:
                marked[u].save(os.path.join(sheet_dir, f"{key}{sfx}.{j}.png"))
                continue
            b = scene.background(imgs[u].size)
            b.alpha_composite(imgs[u])
            b.convert("RGB").save(os.path.join(sheet_dir, f"{key}{sfx}.{j}.png"))
        for i in range(len(poses)):
            if imgs[i] is None:
                continue
            try:
                os.remove(os.path.join(frames_dir, f"{key}{sfx}_{i}.png"))
            except OSError:
                pass
        for ob in made.values():
            for o in list(ob.children) + [ob]:
                bpy.data.objects.remove(o, do_unlink=True)
        for m in list(bpy.data.meshes):
            if m.users == 0:
                bpy.data.meshes.remove(m)
        rep = qa3.check(ctx, poses, tl, tpl, row)
        frac = athlete_fraction(poses, cam, tgt, lens)
        rep["athlete_frac"] = round(frac, 2)
        if frac < qa3.MIN_FRAME:
            rep["issues"].append(f"frame:{frac:.2f}")
        rep["thumb"] = f"{row.get('thumb') or 'end'}@{tl.unique[thumb_idx][1]:.2f}"
        rep["pose_hash"] = pose_hash(poses, cam)
        if moved:
            rep["bar_moved_mm"] = moved
        if laid:
            rep["line_moved_mm"] = laid
        rep["view"] = list(view) if not isinstance(view, str) else view
        dt = time.time() - t0
        rep.update(key=key, name_en=row["name_en"], template=row["template"], gender=args.gender,
                   seconds=round(dt, 1), pose_seconds=round(t_pose, 1), quality=q, bytes=size,
                   frames=len(tl.frames), unique=len(tl.unique))
        json.dump(rep, open(os.path.join(qa_dir, f"{key}{sfx}.json"), "w"), indent=1)
        n_done += 1
        print(f"[{args.gender}] {key} {row['template']} {dt:.1f}s q={q} {size // 1024}KB "
              f"{' '.join(rep['issues'])}", flush=True)

    for row in rows:
        try:
            work(row)
        except Exception as e:          # one bad drawing never stops the rest of the slice
            import traceback
            traceback.print_exc()
            print(f"[{args.gender}] {row['key']} ERROR {type(e).__name__}: {e}", flush=True)
            for ob in left["made"].values():
                try:
                    for o in list(ob.children) + [ob]:
                        bpy.data.objects.remove(o, do_unlink=True)
                except ReferenceError:      # already removed
                    pass
    print(f"done {n_done} in {time.time() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
