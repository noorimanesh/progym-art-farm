"""Collects the files of a release exactly as a map says: {"<farm run id>": ["<clip>", ...], ...}, clip = key[.b][.f].

  python tools/collect6.py <map.json> <out folder> [<repository url> | <folder with run/slice-N>]

A clip can exist in several runs (a move drawn again later); only the run named in the map is taken.  Ends with an error
when a clip of the map is missing or stands twice in it."""
import glob
import json
import os
import shutil
import subprocess
import sys

plan, out = json.load(open(sys.argv[1], encoding="utf-8")), sys.argv[2]
src = sys.argv[3] if len(sys.argv) > 3 else "https://github.com/noorimanesh/progym-art-farm.git"
os.makedirs(out, exist_ok=True)
seen = {}
for run, clips in plan.items():
    for c in clips:
        if c in seen:
            sys.exit(f"{c} stands twice in the map: {seen[c]} and {run}")
        seen[c] = run


def git(*a, **k):
    return subprocess.run(["git", *a], check=True, capture_output=True, text=True, **k).stdout


def take(folder, want, got):
    for f in glob.glob(os.path.join(glob.escape(folder), "*.mp4")):
        n = os.path.basename(f)[:-4]
        if n in want:
            for e in (".mp4", ".thumb.webp", ".webp"):
                p = os.path.join(folder, n + e)
                if os.path.exists(p):
                    shutil.copy(p, out)
            got.add(n)


gone = []
for run, clips in plan.items():
    want, got = set(clips), set()
    if os.path.isdir(src):
        for d in sorted(glob.glob(os.path.join(src, run, "slice-*"))):
            take(d, want, got)
    else:
        for line in git("ls-remote", "--heads", src, f"out/{run}/*").splitlines():
            b = line.split()[1]
            shutil.rmtree("one", ignore_errors=True)
            git("init", "-q", "one")
            git("-C", "one", "fetch", "-q", "--depth", "1", src, b)
            git("-C", "one", "checkout", "-q", "FETCH_HEAD")
            take("one", want, got)
            shutil.rmtree("one", ignore_errors=True)
    gone += [f"{c} (run {run})" for c in sorted(want - got)]
    print(f"run {run}: {len(got)} of {len(want)} clips", flush=True)
print(f"{len(seen)} clips in the map, {len(gone)} missing")
if gone:
    sys.exit("missing: " + ", ".join(gone[:60]))
