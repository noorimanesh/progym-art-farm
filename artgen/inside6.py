"""What is inside what: bars, bells, cables and arms that run through the athlete, and the athlete inside benches, boxes and machines.

Solid angles decide (a point is inside when the surface is seen all around it), so nothing depends on the direction of the faces.
Everything is measured on the solved poses, without rendering.  Used by check6; one short record per loop:
  arm   {side: [share of the forearm and hand inside the body, depth mm, phase]}
  line  [[mm of the line inside, depth mm, phase, material]]
  bar   [[mm of the bar's middle line inside, depth mm, phase, kind]]
  solid [[depth mm, points, phase, kind, part of the body]]
"""
import ctypes
import os
import subprocess
import tempfile

import numpy as np
from scipy.spatial import cKDTree

BARS = ("barbell", "ezbar", "pvc", "cable_bar", "smith_bar", "lat_bar", "landmine_bar")          # (the trap bar is a frame: open in the middle)
SOFT = ("mat",)
_C = r"""
#include <math.h>
void wn(const float*q,int n,const float*t,int m,float*o){
  for(int i=0;i<n;i++){ double s=0; float px=q[3*i],py=q[3*i+1],pz=q[3*i+2];
    for(int j=0;j<m;j++){ const float*k=t+9*j; float ax=k[0]-px,ay=k[1]-py,az=k[2]-pz,bx=k[3]-px,by=k[4]-py,bz=k[5]-pz,cx=k[6]-px,cy=k[7]-py,cz=k[8]-pz;
      float la=sqrtf(ax*ax+ay*ay+az*az),lb=sqrtf(bx*bx+by*by+bz*bz),lc=sqrtf(cx*cx+cy*cy+cz*cz);
      float num=ax*(by*cz-bz*cy)+ay*(bz*cx-bx*cz)+az*(bx*cy-by*cx);
      float den=la*lb*lc+(ax*bx+ay*by+az*bz)*lc+(bx*cx+by*cy+bz*cz)*la+(cx*ax+cy*ay+cz*az)*lb;
      if(den>4.f*fabsf(num)) { float x=num/den; s+=x*(1.f-x*x*(0.3333333f-0.2f*x*x)); } else s+=atan2f(num,den); }
    o[i]=(float)(2*s/(4*M_PI)); } }
"""
_D = r"""
#include <math.h>
static inline float d3(const float*a,const float*b){ return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
/* distance from each point to the nearest triangle (exact) */
void pt(const float*q,int n,const float*t,int m,float*o){
  for(int i=0;i<n;i++){ float best=1e30f; const float*p=q+3*i;
    for(int j=0;j<m;j++){ const float*a=t+9*j,*b=a+3,*c=a+6; float ab[3],ac[3],ap[3],bp[3],cp[3],r[3];
      for(int k=0;k<3;k++){ ab[k]=b[k]-a[k]; ac[k]=c[k]-a[k]; ap[k]=p[k]-a[k]; bp[k]=p[k]-b[k]; cp[k]=p[k]-c[k]; }
      float g=d3(ab,ac),ar=d3(ab,ab)*d3(ac,ac)-g*g;
      if(!(ar>1e-13f)){ float e=fminf(d3(ap,ap),fminf(d3(bp,bp),d3(cp,cp))); if(e<best) best=e; continue; }   /* a sliver: its corners */
      float d1=d3(ab,ap),d2=d3(ac,ap),d3_=d3(ab,bp),d4=d3(ac,bp),d5=d3(ab,cp),d6=d3(ac,cp); float v,w;
      float vc=d1*d4-d3_*d2,vb=d5*d2-d1*d6,va=d3_*d6-d5*d4;
      if(d1<=0&&d2<=0){v=0;w=0;} else if(d3_>=0&&d4<=d3_){v=1;w=0;} else if(vc<=0&&d1>=0&&d3_<=0){v=d1/(d1-d3_);w=0;}
      else if(d6>=0&&d5<=d6){v=0;w=1;} else if(vb<=0&&d2>=0&&d6<=0){v=0;w=d2/(d2-d6);}
      else if(va<=0&&(d4-d3_)>=0&&(d5-d6)>=0){w=(d4-d3_)/((d4-d3_)+(d5-d6));v=1-w;}
      else { float s=va+vb+vc; if(fabsf(s)<1e-20f) continue; v=vb/s; w=vc/s; }
      for(int k=0;k<3;k++) r[k]=ap[k]-v*ab[k]-w*ac[k];
      float d=d3(r,r); if(d<best) best=d; }
    o[i]=sqrtf(best); } }
"""
_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        d = tempfile.mkdtemp()
        for n, code, how in (("wn", _C, ["-ffast-math"]), ("pt", _D, [])):
            with open(os.path.join(d, n + ".c"), "w") as f:
                f.write(code)
            subprocess.run(["gcc", "-O3", "-march=native", *how, "-c", "-fPIC", "-o", os.path.join(d, n + ".o"), os.path.join(d, n + ".c")], check=True)
        subprocess.run(["gcc", "-shared", "-o", os.path.join(d, "wn.so"), os.path.join(d, "wn.o"), os.path.join(d, "pt.o"), "-lm"], check=True)
        _LIB = ctypes.CDLL(os.path.join(d, "wn.so"))
        F = np.ctypeslib.ndpointer(np.float32, flags="C")
        _LIB.wn.argtypes = _LIB.pt.argtypes = [F, ctypes.c_int, F, ctypes.c_int, F]
    return _LIB


def inside(q, tri):
    """Which of the points q lie inside the closed surface tri (n, 3, 3)."""
    if not len(q):
        return np.zeros(0, bool)
    o = np.zeros(len(q), np.float32)
    _lib().wn(np.ascontiguousarray(q, np.float32), len(q), np.ascontiguousarray(np.asarray(tri).reshape(-1, 9), np.float32), len(tri), o)
    return np.abs(o) > 0.5


def _depth(q, tri):
    """How far the points q are from the surface tri."""
    o = np.zeros(len(q), np.float32)
    _lib().pt(np.ascontiguousarray(q, np.float32), len(q), np.ascontiguousarray(np.asarray(tri).reshape(-1, 9), np.float32), len(tri), o)
    return o


def _tris(F):
    return np.array([(f[0], f[i], f[i + 1]) for f in F for i in range(1, len(f) - 1)])


def _spread(tri, gap=0.008, most=9000):
    """Points all over the triangles."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ar = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    n = int(min(most, max(60, ar.sum() / gap ** 2)))
    rng = np.random.default_rng(3)
    i = rng.choice(len(tri), n, p=ar / max(ar.sum(), 1e-12))
    u, v = rng.random((2, n))
    f = u + v > 1
    u[f], v[f] = 1 - u[f], 1 - v[f]
    return np.concatenate([a[i] + u[:, None] * (b - a)[i] + v[:, None] * (c - a)[i], tri.reshape(-1, 3)])


class Inside:
    def __init__(self, rig):
        self.rg = rig
        names = rig.names
        arms = [i for i, n in enumerate(names) if n.startswith(("upperarm", "lowerarm", "wrist", "metacarpal", "finger"))]
        wa = np.asarray(rig.W[:, arms].sum(1)).ravel()
        hands = [i for i, n in enumerate(names) if n.startswith(("wrist", "metacarpal", "finger"))]
        wh = np.asarray(rig.W[:, hands].sum(1)).ravel()
        F = np.asarray(rig.faces)
        self.all = np.concatenate([F[:, [0, 1, 2]], F[:, [0, 2, 3]]]) if F.shape[1] == 4 else F
        self.T = self.all[(wa[self.all] < 0.3).all(1)]                  # the body without the arms
        self.tv = np.unique(self.T)
        self.dom = np.asarray(rig.W.argmax(1)).ravel()
        self.low = {}
        for sd in "LR":
            cols = [i for i, n in enumerate(names) if n.startswith(("lowerarm", "wrist", "metacarpal", "finger")) and n.endswith("." + sd)]
            self.low[sd] = np.where(np.asarray(rig.W[:, cols].sum(1)).ravel() > 0.5)[0][::4]
        used = np.zeros(len(rig.verts), bool)
        used[np.unique(self.all)] = True
        self.free = np.where(used & (wh[:len(used)] < 0.25))[0][::2]       # everything but the hands
        W = rig.W[self.free]
        self.part = np.asarray(W.argmax(1)).ravel()
        self.parts = {}

    def pieces(self, e):
        """The closed pieces of an implement in its own frame: [(triangles, low corner, high corner, points of the surface)]."""
        from .render import equip_mesh
        key = (e["kind"], repr(sorted((a, repr(b)) for a, b in (e.get("shape") or {}).items())))
        if key not in self.parts:
            V, F = equip_mesh(dict(e, M=np.eye(4)))
            V = np.asarray(V, float)
            up = np.arange(len(V))

            def root(i):
                while up[i] != i:
                    up[i] = up[up[i]]
                    i = up[i]
                return i
            for f in F:
                r0 = root(f[0])
                for i in f[1:]:
                    up[root(i)] = r0
            T = _tris(F)
            r = np.array([root(i) for i in T[:, 0]])
            out = []
            for k in np.unique(r):
                t = V[T[r == k]]
                out.append((t, t.reshape(-1, 3).min(0), t.reshape(-1, 3).max(0), cKDTree(_spread(t))))
            self.parts[key] = out
        return self.parts[key]

    def loop(self, poses, tl, most=48):
        rg = self.rg
        ids = np.unique(np.linspace(0, len(poses) - 1, min(most, len(poses))).astype(int))
        ph = lambda i: round(float(tl.unique[i][1]), 2)
        arm, line, bar, solid = {}, {}, {}, {}
        for i in ids:
            p = poses[i]
            v = np.asarray(p.verts, float)
            tree, tri = cKDTree(v[self.tv]), v[self.T]

            def deep(q, near):
                d = tree.query(q)[0]
                c = np.where(d < near)[0]
                hit = np.zeros(len(q), bool)
                hit[c] = inside(q[c], tri)
                return hit, d
            for sd, ix in self.low.items():
                h, d = deep(v[ix], 0.12)
                if h.any():
                    d = _depth(v[ix][h], tri)
                    j = int(d.argmax())
                    a = self.dom[ix[h][j]]
                    b = self.dom[self.tv[tree.query(v[ix][h][j])[1]]]
                    x = [round(float(h.mean()), 3), round(1000 * float(d[j])), ph(i), rg.names[a], rg.names[b]]
                    if x[0] * x[1] > np.prod(arm.get(sd, [0, 0])[:2]):
                        arm[sd] = x
            hands = [p.Hp[rg.bi(f"{b}.{sd}")] for sd in "LR" for b in ("finger3-1", "wrist")]
            for e in p.equip:
                k = e["kind"]
                if k == "_seg":
                    a, b = np.asarray(e["p0"], float), np.asarray(e["p1"], float)
                    ln = np.linalg.norm(b - a)
                    if ln < 0.02:
                        continue
                    q = a + (b - a) * np.linspace(0, 1, int(max(3, ln / 0.02)))[:, None]
                    q = q[np.min([np.linalg.norm(q - h, axis=1) for h in hands], axis=0) > 0.09]
                    if not len(q):
                        continue
                    h, d = deep(q, 0.16)
                    if h.any() and d[h].max() > 0.010:
                        n = str(e.get("mat"))
                        x = [round(1000 * float(h.sum()) * ln / max(3, ln / 0.02)), round(1000 * float(d[h].max())), ph(i), n]
                        if x[0] * x[1] > np.prod(line.get(n, [0, 0])[:2]):
                            line[n] = x
                    continue
                if e.get("M") is None or k in SOFT:
                    continue
                M = np.asarray(e["M"], float)
                if k in BARS and np.linalg.norm(M[:3, 0]) > 0:
                    q = M[:3, 3] + np.outer(np.linspace(-0.62, 0.62, 83), M[:3, 0])
                    h, d = deep(q, 0.16)
                    if h.any() and d[h].max() > 0.010:
                        x = [round(15 * float(h.sum())), round(1000 * float(d[h].max())), ph(i), k]
                        if x[0] * x[1] > np.prod(bar.get(k, [0, 0])[:2]):
                            bar[k] = x
                R, t = M[:3, :3], M[:3, 3]
                w = (v[self.free] - t) @ np.linalg.inv(R).T
                for tr, lo, hi, near in self.pieces(e):
                    c = np.where(((w > lo) & (w < hi)).all(1))[0]
                    if not len(c):
                        continue
                    h = inside(w[c], tr)
                    if not h.any():
                        continue
                    d = _depth(w[c[h]], tr)
                    for j in np.unique(self.part[c[h]]):
                        u = self.part[c[h]] == j
                        if d[u].max() < 0.006:
                            continue
                        n = (k, rg.names[j])
                        x = [round(1000 * float(d[u].max())), int(u.sum()), ph(i), k, rg.names[j]]
                        if x[0] > solid.get(n, [0])[0]:
                            solid[n] = x
        return dict(arm=arm, line=sorted(line.values(), key=lambda x: -x[1]), bar=sorted(bar.values(), key=lambda x: -x[1]),
                    solid=sorted(solid.values(), key=lambda x: -x[0])[:10])
