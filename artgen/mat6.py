"""Materials of the 6.0 look (see look6.py).  Everything is procedural; no texture file is used.

The effort of a frame (0..1) is one value node in every material, so a frame changes a number and not the mesh data."""
import bpy

from .paint import srgb

RED = (*srgb("#e8170f"), 1)
ORANGE = (*srgb("#ff7a05"), 1)
_EFFORT = []


def reset():
    _EFFORT.clear()


def set_effort(k):
    for n in _EFFORT:
        n.outputs[0].default_value = float(k)


class T:
    """A small helper to write node trees briefly."""

    def __init__(self, name):
        self.m = bpy.data.materials.new(name)
        self.m.use_nodes = True
        self.nt = self.m.node_tree
        self.b = self.nt.nodes["Principled BSDF"]
        self.m.cycles.emission_sampling = "NONE"        # the glow is a look, not a lamp

    def n(self, kind, **props):
        x = self.nt.nodes.new("ShaderNode" + kind)
        for k, v in props.items():
            setattr(x, k, v)
        return x

    def l(self, a, b):
        if isinstance(a, bpy.types.NodeSocket):
            self.nt.links.new(a, b)
        else:
            b.default_value = a
        return b

    def attr(self, name, out="Fac"):
        return self.n("Attribute", attribute_name=name).outputs[out]

    def math(self, op, a, b=0.0, clamp=False):
        x = self.n("Math", operation=op, use_clamp=clamp)
        self.l(a, x.inputs[0])
        self.l(b, x.inputs[1])
        return x.outputs[0]

    def rng(self, v, a, b, c=0.0, d=1.0, smooth=False):
        x = self.n("MapRange", interpolation_type="SMOOTHSTEP" if smooth else "LINEAR")
        self.l(v, x.inputs["Value"])
        for k, w in (("From Min", a), ("From Max", b), ("To Min", c), ("To Max", d)):
            self.l(w, x.inputs[k])
        return x.outputs[0]

    def mix(self, f, a, b, blend="MIX"):
        x = self.n("Mix", data_type="RGBA", blend_type=blend)
        self.l(f, x.inputs["Factor"])
        self.l(a, x.inputs[6])
        self.l(b, x.inputs[7])
        return x.outputs[2]

    def noise(self, vec, scale, detail=2.0, rough=0.5, dist=0.0):
        x = self.n("TexNoise")
        self.l(vec, x.inputs["Vector"])
        for k, w in (("Scale", scale), ("Detail", detail), ("Roughness", rough), ("Distortion", dist)):
            x.inputs[k].default_value = w
        return x.outputs["Fac"]

    def bump(self, h, strength, dist, normal=None):
        x = self.n("Bump")
        self.l(h, x.inputs["Height"])
        self.l(strength, x.inputs["Strength"])
        x.inputs["Distance"].default_value = dist
        if normal is not None:
            self.l(normal, x.inputs["Normal"])
        return x.outputs["Normal"]

    def scaled(self, vec, s):
        x = self.n("VectorMath", operation="MULTIPLY")
        self.l(vec, x.inputs[0])
        x.inputs[1].default_value = s
        return x.outputs[0]

    def set(self, **kv):
        for k, v in kv.items():
            self.l(v, self.b.inputs[k.replace("_", " ")])

    def effort(self):
        v = self.n("Value")
        v.outputs[0].default_value = 1.0
        _EFFORT.append(v)
        return v.outputs[0]


def _glow(t, base, k_hl=0.94, k_hs=0.88, e_hl=0.62, e_hs=0.26):
    """Red target and orange helper muscles over a base colour: the colour stays readable at low effort and the glow
    grows with it; the middle of the muscle is hotter than its edge."""
    ef = t.effort()
    hl, hs = t.attr("hl"), t.attr("hs")
    a = t.rng(hl, 0.10, 0.75, smooth=True)
    b = t.rng(hs, 0.12, 0.80, smooth=True)
    lev = t.rng(ef, 0.0, 1.0, 0.66, 1.0)
    c = t.mix(t.math("MULTIPLY", t.math("MULTIPLY", b, k_hs), lev), base, ORANGE)
    c = t.mix(t.math("MULTIPLY", t.math("MULTIPLY", a, k_hl), lev), c, RED)
    el = t.rng(ef, 0.0, 1.0, 0.16, 1.0)
    core = t.math("ADD", t.math("MULTIPLY", t.rng(hl, 0.35, 1.0, smooth=True), e_hl), t.math("MULTIPLY", t.rng(hs, 0.35, 1.0, smooth=True), e_hs))
    e = t.math("MULTIPLY", core, el)
    ec = t.mix(t.rng(t.math("SUBTRACT", hs, hl), 0.0, 0.2), RED, ORANGE)
    t.set(Emission_Color=ec, Emission_Strength=e)
    return c


def skin():
    t = T("skin6")
    rest = t.attr("rest", "Vector")
    col = t.attr("paint", "Color")
    blot = t.noise(rest, 34.0, 3.0)
    col = t.mix(t.rng(blot, 0.30, 0.75, 0.0, 0.16), col, (*srgb("#a8604a"), 1))
    fine = t.noise(rest, 420.0, 2.0)
    col = _glow(t, col, k_hl=0.88)
    t.set(Base_Color=col, Roughness=t.rng(fine, 0.25, 0.75, 0.40, 0.56), Subsurface_Weight=0.20,
          Subsurface_Radius=(1.0, 0.36, 0.20), Subsurface_Scale=0.010, Specular_IOR_Level=0.45,
          Coat_Weight=0.05, Coat_Roughness=0.35)
    t.set(Normal=t.bump(fine, 0.10, 0.0010))
    return t.m


def _sign_masks(t, rest, cx, cz, u):
    """The ProGym sign (ring with an open quarter, stem, inner arc) from the rest position, on the front only."""
    s = t.n("SeparateXYZ")
    t.l(rest, s.inputs[0])
    x = t.math("DIVIDE", t.math("SUBTRACT", s.outputs[0], cx), -u)      # mirrored: read from the front
    z = t.math("DIVIDE", t.math("SUBTRACT", s.outputs[2], cz), u)
    front = t.math("GREATER_THAN", s.outputs[1], 0.0)
    r = t.math("SQRT", t.math("ADD", t.math("MULTIPLY", x, x), t.math("MULTIPLY", z, z)))
    aa = 3.0

    def band(v, w):
        return t.rng(t.math("ABSOLUTE", v), w - aa, w + aa, 1.0, 0.0)
    ring = band(t.math("SUBTRACT", r, 88.0), 20.0)
    gap = t.math("MULTIPLY", t.math("LESS_THAN", x, 0.0), t.math("GREATER_THAN", z, 0.0))
    ring = t.math("MULTIPLY", ring, t.math("SUBTRACT", 1.0, gap))
    stem = t.math("MULTIPLY", band(t.math("ADD", x, 88.0), 20.0), band(t.math("ADD", z, 93.0), 100.0))
    inner = band(t.math("SUBTRACT", r, 44.0), 11.0)
    inner = t.math("MULTIPLY", inner, t.math("SUBTRACT", 1.0, gap))
    return t.math("MULTIPLY", t.math("MAXIMUM", ring, stem), front), t.math("MULTIPLY", inner, front)


def cloth(name, col, wrinkle=1.0, sign=None):
    """Knit cloth: soft matte with a light rim, long soft folds that run down the body, a fine knit."""
    t = T("cloth_" + name)
    rest = t.attr("rest", "Vector")
    base = (*[float(x) for x in col], 1)
    nrm = None
    c = base
    if wrinkle > 0:
        f1 = t.noise(t.scaled(rest, (8.0, 8.0, 3.0)), 1.0, 1.0, 0.45, 0.7)
        h = t.rng(f1, 0.30, 0.72, smooth=True)
        nrm = t.bump(h, 0.30 * wrinkle, 0.022)
        c = t.mix(t.rng(f1, 0.30, 0.52, 0.12 * wrinkle, 0.0), base, (*[float(x) * 0.6 for x in col], 1))
    if sign:
        cx, cz, u, c1, c2 = sign
        a, b = _sign_masks(t, rest, cx, cz, u)
        c = t.mix(a, c, (*[float(x) for x in c1], 1))
        c = t.mix(b, c, (*[float(x) for x in c2], 1))
    hem = t.attr("hem")                                  # a stitch line and a turned edge along every hem
    st = t.math("MULTIPLY", t.rng(hem, 0.0135, 0.0150, smooth=True), t.rng(hem, 0.0160, 0.0175, 1.0, 0.0, smooth=True))
    c = t.mix(t.math("MULTIPLY", st, 0.34), c, (*[float(x) * 0.45 for x in col], 1))
    knit = t.noise(rest, 1500.0, 1.0)
    nrm = t.bump(knit, 0.07, 0.0010, nrm)
    c = _glow(t, c)
    t.set(Base_Color=c, Roughness=0.86, Specular_IOR_Level=0.25, Sheen_Weight=0.16, Sheen_Roughness=0.45, Normal=nrm)
    return t.m


def shoe():
    t = T("shoe6")
    rest = t.attr("rest", "Vector")
    mesh = t.noise(rest, 1100.0, 1.0)
    t.set(Base_Color=t.attr("paint", "Color"), Roughness=0.80, Specular_IOR_Level=0.22, Normal=t.bump(mesh, 0.10, 0.0010))
    return t.m


def eye():
    """Eyeball around its own centre, looking along +Y: iris with fibres, pupil, darker rim, wet coat."""
    t = T("eye6")
    tc = t.n("TexCoord").outputs["Object"]
    s = t.n("SeparateXYZ")
    t.l(tc, s.inputs[0])
    rad = t.math("SQRT", t.math("ADD", t.math("MULTIPLY", s.outputs[0], s.outputs[0]), t.math("MULTIPLY", s.outputs[2], s.outputs[2])))
    ang = t.math("DEGREES", t.math("ARCTAN2", rad, s.outputs[1]))
    fib = t.noise(t.scaled(tc, (900.0, 0.0, 900.0)), 1.0, 2.0)
    iris = t.mix(fib, (*srgb("#3a2112"), 1), (*srgb("#7a4a24"), 1))
    iris = t.mix(t.rng(ang, 20.0, 25.5, smooth=True), iris, (*srgb("#1d1009"), 1))
    c = t.mix(t.rng(ang, 25.0, 28.0, smooth=True), iris, (*srgb("#d9d2cb"), 1))
    c = t.mix(t.rng(ang, 9.0, 11.5, smooth=True), (0.004, 0.003, 0.003, 1), c)
    t.set(Base_Color=c, Roughness=0.30, Coat_Weight=1.0, Coat_Roughness=0.03, Specular_IOR_Level=0.5)
    return t.m


_HAIR = {}


def hair_mat(name, col):
    t = T(name + "6")
    c = tuple(float(x) for x in col)
    if name in ("hair", "brow"):
        i = t.n("HairInfo")
        lo, hi = tuple(x * 0.70 for x in c) + (1,), tuple(min(1, x * 1.75 + 0.004) for x in c) + (1,)
        t.set(Base_Color=t.mix(i.outputs["Random"], lo, hi), Roughness=0.48, Specular_IOR_Level=0.38)
    else:
        t.set(Base_Color=(*c, 1), Roughness=0.72, Specular_IOR_Level=0.2)
    return t.m


def plain(name, col, rough=0.5, metal=0.0, emit=0.0, coat=0.0):
    t = T(name)
    t.set(Base_Color=(*[float(x) for x in col], 1), Roughness=rough, Metallic=metal)
    if coat:
        t.set(Coat_Weight=coat, Coat_Roughness=0.15)
    if emit:
        t.set(Emission_Color=(*[float(x) for x in col], 1), Emission_Strength=emit)
    return t.m
