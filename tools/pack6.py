"""6.0 release pack: rendered files (a folder) -> tar parts, index.json (parts with sizes and SHA-256, the exercise list)
for the site's command progym:art.

  python tools/pack6.py <rendered folder> <moves.csv> <out folder> <version>

Every exercise needs both athletes from the first camera (video and still); the second camera counts only when every
exercise has it.  Exercises that never had an animated picture get a small one made from the video (older apps)."""
import csv
import hashlib
import json
import os
import subprocess
import sys
import tarfile

src, moves, out, ver = sys.argv[1:5]
PART = 150 * 1024 * 1024
os.makedirs(out, exist_ok=True)
rows = list(csv.DictReader(open(moves, encoding="utf-8")))
have = {f: os.path.getsize(os.path.join(src, f)) for f in os.listdir(src) if os.path.getsize(os.path.join(src, f)) > 2000}
names, missing, files, no2 = {}, [], [], []
for r in rows:
    k = r["key"]
    need = [f"{k}.mp4", f"{k}.f.mp4", f"{k}.thumb.webp", f"{k}.f.thumb.webp"]
    gone = [f for f in need if f not in have]
    if gone:
        missing.append((k, gone))
        continue
    names[r["name_en"]] = k
    files += need
    if r.get("status") == "new60":
        for g in ("", ".f"):
            w = f"{k}{g}.webp"
            if w not in have:
                subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", os.path.join(src, f"{k}{g}.mp4"), "-vf", "fps=8,scale=480:-2", "-loop", "0",
                                "-c:v", "libwebp", "-quality", "60", "-an", os.path.join(src, w)], check=True)
                have[w] = os.path.getsize(os.path.join(src, w))
            files.append(w)
    two = [f"{k}.b.mp4", f"{k}.b.f.mp4"]
    if all(f in have for f in two):
        files += two
    else:
        no2.append(k)
angles = 2 if not no2 else 1
if angles == 1:
    files = [f for f in files if ".b." not in f]
print(f"{len(rows)} exercises, {len(names)} complete, {len(missing)} missing, second camera missing on {len(no2)}")
for k, g in missing[:40]:
    print("  missing", k, " ".join(g))
if no2 and len(no2) < 60:
    print("  no second camera:", ",".join(no2))
parts, cur, size = [], [], 0
for f in sorted(files):
    if cur and size + have[f] > PART:
        parts.append(cur)
        cur, size = [], 0
    cur.append(f)
    size += have[f] + 1024
parts.append(cur)
idx = []
for i, p in enumerate(parts, 1):
    n = f"art-{ver}-{i:02d}.tar"
    path = os.path.join(out, n)
    with tarfile.open(path, "w", format=tarfile.USTAR_FORMAT) as t:
        for f in p:
            ti = tarfile.TarInfo(f)
            ti.size, ti.mode, ti.mtime = have[f], 0o644, 0
            with open(os.path.join(src, f), "rb") as h:
                t.addfile(ti, h)
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    idx.append(dict(name=n, size=os.path.getsize(path), sha256=h.hexdigest(), files=len(p)))
    print(n, idx[-1]["size"] // 1048576, "MB", len(p), "files")
manifest = dict(v=2, made=ver, look="v6", thumb="webp", video=1, angles=angles, names=names)
with open(os.path.join(out, "index.json"), "w", encoding="utf-8") as f:
    json.dump(dict(v=ver, parts=idx, manifest=manifest), f, ensure_ascii=True, separators=(",", ":"))
s = hashlib.sha256(open(os.path.join(out, "index.json"), "rb").read()).hexdigest()
print("angles", angles, "total", sum(p["size"] for p in idx) // 1048576, "MB")
print("INDEX_SHA256", s)
