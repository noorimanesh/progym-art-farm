"""The 6.0 studio: a navy gym with a dark rubber floor, high windows on the left and a lime light line on the right.

The room and the lamps turn with the camera, so every exercise is lit and framed the same way.  The room itself is
rendered once per camera (with a real depth of field) and the athlete's frames are laid over it with their shadows:
the background is then exactly still, which keeps the videos small and free of flicker."""
import math

import bpy
import numpy as np

from . import mat6
from .paint import srgb

ROOM = []
LAMPS = {}
# lamp: angle from the camera (degrees, + = camera right side of the athlete), distance, height, size, power, colour
RIG = {
    "key": (42, 4.6, 3.9, 1.9, 560, (1.0, 0.955, 0.90)),
    "fill": (-62, 5.0, 1.7, 5.0, 85, (0.70, 0.83, 1.0)),
    "rim": (-148, 4.4, 3.3, 1.5, 560, (0.80, 0.90, 1.0)),
    "rim2": (150, 4.4, 2.6, 1.3, 330, (0.93, 1.0, 0.74)),
    "top": (180, 0.6, 5.2, 2.4, 190, (0.90, 0.95, 1.0)),
}


def _link(ob):
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _box(name, c, s, mat, parent):
    x, y, z = np.asarray(s, float) / 2
    v = [(sx * x, sy * y, sz * z) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    me = bpy.data.meshes.new(name)
    me.from_pydata(v, [], f)
    me.materials.append(mat)
    ob = _link(bpy.data.objects.new(name, me))
    ob.location = c
    ob.parent = parent
    ROOM.append(ob)
    return ob


def _cyl(name, c, r, h, mat, parent, axis="X", n=20):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ring = np.stack([np.zeros(n), np.cos(a) * r, np.sin(a) * r], 1)
    v = np.concatenate([ring - [h / 2, 0, 0], ring + [h / 2, 0, 0]])
    f = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(range(n))[::-1], tuple(range(n, 2 * n))]
    me = bpy.data.meshes.new(name)
    me.from_pydata(v.tolist(), [], f)
    me.materials.append(mat)
    ob = _link(bpy.data.objects.new(name, me))
    ob.location = c
    if axis == "Y":
        ob.rotation_euler = (0, 0, math.pi / 2)
    ob.parent = parent
    ROOM.append(ob)
    return ob


def _floor_mat():
    """Rubber tiles: near black blue, faint flecks, and two soft patches of window light on the left."""
    t = mat6.T("floor6")
    tc = t.n("TexCoord").outputs["Object"]
    fl = t.noise(tc, 95.0, 2.0, 0.7)
    big = t.noise(tc, 0.55, 2.0)
    c = t.mix(t.rng(fl, 0.60, 0.74, smooth=True), (*srgb("#1d232c"), 1), (*srgb("#3a434f"), 1))
    c = t.mix(t.rng(big, 0.3, 0.7, 0.0, 0.35), c, (*srgb("#141a22"), 1))
    s = t.n("SeparateXYZ")
    t.l(tc, s.inputs[0])
    x, y = s.outputs[0], s.outputs[1]
    # skewed panes: u across, v along the light's direction
    u = t.math("SUBTRACT", x, t.math("MULTIPLY", y, 1.15))
    m = None
    for u0, u1, y0, y1 in ((-4.10, -3.45, 0.75, 1.25), (-3.30, -2.65, 0.75, 1.25), (-4.10, -3.45, 1.38, 1.88), (-3.30, -2.65, 1.38, 1.88)):
        a = t.math("MULTIPLY", t.rng(u, u0, u0 + 0.10, smooth=True), t.rng(u, u1 - 0.10, u1, 1.0, 0.0, smooth=True))
        b = t.math("MULTIPLY", t.rng(y, y0, y0 + 0.07, smooth=True), t.rng(y, y1 - 0.07, y1, 1.0, 0.0, smooth=True))
        k = t.math("MULTIPLY", a, b)
        m = k if m is None else t.math("MAXIMUM", m, k)
    t.set(Base_Color=c, Roughness=0.52, Specular_IOR_Level=0.45, Emission_Color=(*srgb("#a9bccf"), 1),
          Emission_Strength=t.math("MULTIPLY", m, 0.085))
    return t.m


def build():
    """Room pieces in the camera's frame: x to its right, y away from it, z up; the origin is the athlete's spot."""
    ROOM.clear()
    root = _link(bpy.data.objects.new("room", None))
    me = bpy.data.meshes.new("room_floor")
    me.from_pydata([(-16, -9, -0.002), (16, -9, -0.002), (16, 9, -0.002), (-16, 9, -0.002)], [], [(0, 1, 2, 3)])
    me.materials.append(_floor_mat())
    fl = _link(bpy.data.objects.new("room_floor", me))
    fl.parent = root
    ROOM.append(fl)
    wall = mat6.plain("wall6", srgb("#16293d"), 0.86)
    pil = mat6.plain("pil6", srgb("#101f30"), 0.8)
    dark = mat6.plain("dark6", srgb("#1b222b"), 0.55)
    iron = mat6.plain("iron6", srgb("#4a545f"), 0.4, 0.6)
    lime = mat6.plain("lime6", srgb("#c4f035"), 0.5, emit=5.5)
    lime.cycles.emission_sampling = "AUTO"
    win = mat6.plain("win6", srgb("#c3d6ea"), 0.5, emit=1.15)
    Y = 5.4
    _box("wall", (0, Y + 0.1, 2.5), (32, 0.2, 5.4), wall, root)
    for x in (-1.75, 0.95, 5.9):
        _box("pil", (x, Y - 0.06, 2.5), (0.34, 0.14, 5.4), pil, root)
    _box("skirt", (0, Y - 0.02, 0.09), (32, 0.05, 0.18), pil, root)
    _box("lime", (4.0, Y - 0.05, 1.86), (6.2, 0.05, 0.055), lime, root)
    # windows, upper left
    for i in range(3):
        _box("win", (-4.75 + 1.02 * i, Y - 0.03, 3.05), (0.92, 0.04, 1.5), win, root)
        _box("bar", (-4.75 + 1.02 * i, Y - 0.06, 2.95), (0.98, 0.05, 0.06), dark, root)
    # a dumbbell rack under the light line
    for z in (0.32, 0.72, 1.12):
        _box("shelf", (3.6, Y - 0.55, z), (2.7, 0.36, 0.05), dark, root)
        for k in range(9):
            x = 2.42 + 0.295 * k
            for dy in (-0.10, 0.10):
                _cyl("db", (x, Y - 0.55 + dy, z + 0.115), 0.083, 0.10, dark, root, "Y")
            _cyl("dh", (x, Y - 0.55, z + 0.115), 0.018, 0.12, iron, root, "Y", 10)
    for x in (2.22, 4.98):
        _box("post", (x, Y - 0.55, 0.65), (0.07, 0.42, 1.3), dark, root)
    # a rack on the left
    for x in (-4.3, -3.0):
        for dy in (-0.35, 0.75):
            _box("rk", (x, Y - 1.3 + dy, 1.15), (0.08, 0.08, 2.3), dark, root)
        _box("rk", (x, Y - 1.1, 2.26), (0.08, 1.18, 0.08), dark, root)
    _box("rk", (-3.65, Y - 1.65, 2.26), (1.38, 0.08, 0.08), dark, root)
    _cyl("bar", (-3.65, Y - 1.72, 1.28), 0.016, 2.2, iron, root)
    for x in (-4.6, -2.7):
        _cyl("pl", (x, Y - 1.72, 1.28), 0.225, 0.07, dark, root, n=32)
    show(False)
    return root


def show(on):
    for o in ROOM:
        o.hide_render = not on


def lamps():
    sc = bpy.context.scene
    LAMPS.clear()
    for n, (a, d, h, size, p, c) in RIG.items():
        ld = bpy.data.lights.new(n, "AREA")
        ld.size, ld.energy, ld.color = size, p, c
        LAMPS[n] = _link(bpy.data.objects.new(n, ld))
    bg = sc.world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (*srgb("#6f8fb0"), 1)
    bg.inputs[1].default_value = 0.13


def place(loc, target):
    """Turn the lamps and the room with the camera."""
    from .scene import _look_euler
    loc, t = np.asarray(loc, float), np.asarray(target, float)
    az = math.atan2(loc[1] - t[1], loc[0] - t[0])
    for n, (a, d, h, *_r) in RIG.items():
        b = az + math.radians(a)
        p = np.array([t[0] + d * math.cos(b), t[1] + d * math.sin(b), h])
        ob = LAMPS[n]
        ob.location = p
        ob.rotation_euler = _look_euler(np.array([t[0], t[1], 0.95]) - p)
    root = bpy.data.objects["room"]
    # the room's +y runs away from the camera
    root.rotation_euler = (0, 0, az + math.pi / 2)
    root.location = (t[0], t[1], 0)


_HELD = {}


def hold_materials(n=48):
    """Keep every material in use.  Cycles compiles a material that nothing uses as an empty one, which renders pure
    black, and its count of users can slip by one while many meshes are read in parallel: now and then a shirt, a floor
    or a wall turned black for some frames.  A tiny mesh that no ray can hit holds every material n times over."""
    todo = [m for m in bpy.data.materials if m.name not in _HELD and m.users]
    if not todo:
        return
    me = bpy.data.meshes.new("hold")
    me.from_pydata([(0, 0, -2.0), (0.001, 0, -2.0), (0, 0.001, -2.0)], [], [(0, 1, 2)])
    me.materials.append(bpy.data.materials.get("hold0") or mat6.plain("hold0", (0.2, 0.2, 0.2)))
    for m in todo:
        _HELD[m.name] = True
        for _ in range(n):
            me.materials.append(m)
    ob = _link(bpy.data.objects.new("hold", me))
    for k in ("camera", "diffuse", "glossy", "transmission", "shadow"):
        setattr(ob, f"visible_{k}", False)          # only "volume scatter" stays on, so it is part of the scene


# the athlete's lamps only graze the room, like flagged studio lamps; the room has its own dim blue light
ROOM_LIGHT = {"key": 0.20, "fill": 0.5, "rim": 0.10, "rim2": 0.03, "top": 0.3}
ROOM_AMBIENT = 1.05


def background(path, hide, samples=32, fstop=1.6, scale=0.6):
    """Render the empty room to `path` (PNG); `hide` are the athlete's and the equipment's objects."""
    sc = bpy.context.scene
    cam = sc.camera
    keep = [(o, o.hide_render) for o in hide]
    for o in hide:
        o.hide_render = True
    sh = bpy.data.objects["floor"]
    sh.hide_render = True
    show(True)
    ub = sc.render.use_border
    sc.render.use_border = False
    st = (sc.render.film_transparent, sc.cycles.samples, sc.cycles.adaptive_threshold, sc.cycles.max_bounces, sc.cycles.diffuse_bounces)
    sc.render.film_transparent = False
    sc.cycles.samples, sc.cycles.adaptive_threshold = samples, 0.02
    sc.cycles.max_bounces, sc.cycles.diffuse_bounces = 4, 2
    cam.data.dof.use_dof = True
    cam.data.dof.aperture_fstop = fstop
    amb = sc.world.node_tree.nodes["Background"].inputs[1]
    a0, amb.default_value = amb.default_value, ROOM_AMBIENT
    for n, o in LAMPS.items():
        o.data.energy *= ROOM_LIGHT[n]
    pct = sc.render.resolution_percentage
    sc.render.resolution_percentage = int(100 * scale)
    root = bpy.data.objects["room"].location
    cam.data.dof.focus_distance = float(np.linalg.norm(np.array(cam.location) - np.array([root[0], root[1], 0.6])))
    old = sc.render.filepath
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    sc.render.filepath = old
    sc.render.resolution_percentage = pct
    sc.render.use_border = ub
    amb.default_value = a0
    for n, o in LAMPS.items():
        o.data.energy = RIG[n][4]
    cam.data.dof.use_dof = False
    (sc.render.film_transparent, sc.cycles.samples, sc.cycles.adaptive_threshold, sc.cycles.max_bounces, sc.cycles.diffuse_bounces) = st
    show(False)
    sh.hide_render = False
    for o, h in keep:
        o.hide_render = h
