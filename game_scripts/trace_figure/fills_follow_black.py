#!/usr/bin/env python3
"""Make a traced figure's colour fills follow its black line art (after Doug edits the black by hand).

  python3 game_scripts/trace_figure/fills_follow_black.py "stencils/CR red girl.svg" [out.svg] [--check out.png]

The black layer is never changed. For every colour path (each path in a layer named after a
palette colour other than black):
  - where the black now covers the colour, the colour is trimmed to run 0.013in under the black;
  - where the black moved away and left bare slivers inside the figure, the sliver goes to the
    colour beside it (nearest through the bare area), and that colour runs 0.013in under the black;
  - colour poking out beyond the black outline as a thin sliver is removed;
  - colour that sits under a black shape on all sides (e.g. tan under a thick eyebrow) is kept.
Colour/colour borders that don't touch the black are not moved. Only stretches that actually
change are redrawn; every other curve is kept exactly (splice from monkeys/hands_splice.py).
Large bare areas (sand between the arms) and anything outside the figure stay open.
Writes in place unless out.svg is given. Run it once (a second pass only nudges edges by
sub-pixel amounts). Changed paths lose their sodipodi:nodetypes (Inkscape recomputes them). Needs numpy, opencv, scipy, shapely, svgpathtools,
potracer and rsvg-convert. Run from anywhere; paths are taken from the arguments.
"""
import os, re, sys, subprocess, tempfile, json
import numpy as np, cv2
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from splice_keep import splice
from shapely.geometry import Polygon
from shapely.ops import unary_union

S = 2                 # raster pixels per SVG unit (300 units = 1in)
TRAP = 3.9 * S        # 0.013in under the black
GAP_MAX = 4.0 * S     # bare areas thinner than ~0.027in (half-width 0.013in) inside the figure are slivers
SPILL_MAX = 2.5 * S   # colour slivers outside the black thinner than this are removed
NOISE = 1             # px: differences smaller than this are rasterisation noise

args = [a for a in sys.argv[1:] if not a.startswith("--")]
check = sys.argv[sys.argv.index("--check") + 1] if "--check" in sys.argv else None
if check in args: args.remove(check)
src = args[0]; dst = args[1] if len(args) > 1 else src
txt = open(src).read()
m = re.search(r'viewBox="([\d.\s-]+)"', txt); vb = [float(v) for v in m.group(1).split()]
W, H = int(round(vb[2])), int(round(vb[3]))

pal_file = os.path.join(os.path.dirname(os.path.abspath(src)), "..", "palette.json")
COLS = list(json.load(open(pal_file))["colors"]) if os.path.exists(pal_file) else \
    ["white", "cream", "tan", "yellow", "brown", "red", "blue", "green", "black"]

# ---- layers and their paths
layers = []
for lm in re.finditer(r'<g\b[^>]*?inkscape:groupmode="layer"[^>]*>', txt, re.S):
    lab = re.search(r'inkscape:label="([^"]*)"', lm.group(0))
    layers.append((lm.start(), lab.group(1) if lab else ""))
layers.append((len(txt), None))
paths = {}   # pid -> (layer, d, fillrule)
for (a, lab), (b, _) in zip(layers[:-1], layers[1:]):
    if lab not in COLS: continue
    for pm in re.finditer(r'<path\b[^>]*>', txt[a:b], re.S):
        t = pm.group(0); pid = re.search(r'\bid="([^"]*)"', t).group(1)
        d = re.search(r'\sd="([^"]*)"', t, re.S).group(1)
        fr = "evenodd" if "evenodd" in t else "nonzero"
        paths[pid] = (lab, d, fr)

def raster(d, fr):
    with tempfile.TemporaryDirectory() as td:
        open(td + "/l.svg", "w").write(
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W*S}" height="{H*S}" viewBox="{vb[0]} {vb[1]} {vb[2]} {vb[3]}">'
            f'<rect x="{vb[0]}" y="{vb[1]}" width="{vb[2]}" height="{vb[3]}" fill="#fff"/><path d="{d}" fill="#000" fill-rule="{fr}"/></svg>')
        subprocess.run(["rsvg-convert", td + "/l.svg", "-o", td + "/l.png"], check=True)
        return cv2.imread(td + "/l.png", 0) < 128

u8 = lambda x: x.astype(np.uint8)
disk = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*int(r)+1, 2*int(r)+1))
dil = lambda x, r: cv2.dilate(u8(x), disk(r)).astype(bool)

R = {pid: raster(d, fr) for pid, (lab, d, fr) in paths.items()}
K = np.zeros((H*S, W*S), bool)
for pid, (lab, d, fr) in paths.items():
    if lab == "black": K |= R[pid]
cpids = [p for p in paths if paths[p][0] != "black"]
cpids.sort(key=lambda p: [l for _, l in layers].index(paths[p][0]) if paths[p][0] in [l for _, l in layers] else 0)

# ---- visible colour (not under black); drop thin slivers outside the outline
V = {p: R[p] & ~K for p in cpids}
cov = np.zeros_like(K)
for p in cpids: cov |= V[p]
bare = ~K & ~cov
nb, lb, st, _ = cv2.connectedComponentsWithStats(u8(bare), connectivity=4)
dtb = cv2.distanceTransform(u8(bare), cv2.DIST_L2, 5)
mxb = ndi.maximum(dtb, lb, np.arange(nb)) if nb > 1 else np.zeros(1)
edge = np.zeros(nb, bool)
for arr in (lb[0], lb[-1], lb[:, 0], lb[:, -1]): edge[np.unique(arr)] = True
openc = edge | (mxb > GAP_MAX); openc[0] = False
OPEN = openc[lb]                  # outside / large bare areas: stay open
GAP = bare & ~OPEN                # slivers: to be filled
report = {"slivers filled px": int(GAP.sum())}
spill_px = 0
for p in cpids:
    n, lab, st, _ = cv2.connectedComponentsWithStats(u8(V[p]), connectivity=4)
    if n < 2: continue
    dt = cv2.distanceTransform(u8(V[p]), cv2.DIST_L2, 5)
    mx = ndi.maximum(dt, lab, np.arange(n))
    near_open = ndi.maximum(u8(dil(OPEN, 2)), lab, np.arange(n))
    near_other = np.zeros(n)
    others = np.zeros_like(K)
    for q in cpids:
        if q != p: others |= V[q]
    near_other = ndi.maximum(u8(dil(others, 2)), lab, np.arange(n))
    kill = (mx <= SPILL_MAX) & (near_open > 0) & (near_other == 0); kill[0] = False
    km = kill[lab]; spill_px += int(km.sum()); V[p] &= ~km
    OPEN |= km
report["spill removed px"] = spill_px

# ---- assign slivers to the nearest colour through the bare area (topmost colour wins)
lab = np.zeros(K.shape, np.int32)
for i, p in enumerate(cpids): lab[V[p]] = i + 1
todo = GAP.copy(); it = 0
while todo.any() and it < 200:
    grown = cv2.dilate(lab.astype(np.float32), np.ones((3, 3), np.uint8)).astype(np.int32)  # max label wins
    newpx = todo & (grown > 0)
    if not newpx.any(): break
    lab[newpx] = grown[newpx]; todo &= ~newpx; it += 1

# ---- new masks
NEW = {}
for i, p in enumerate(cpids):
    A = V[p] | (GAP & (lab == i + 1))
    n = A | (K & dil(A, TRAP))
    holes = ndi.binary_fill_holes(n) & ~n
    n |= R[p] & K & holes          # colour that sits under a black shape on all sides is kept
    NEW[p] = n

# ---- splice changed stretches into the paths
for p in cpids:
    old = R[p]; n = NEW[p]
    ch = old ^ n
    ch = cv2.morphologyEx(u8(ch), cv2.MORPH_OPEN, disk(NOISE)).astype(bool)
    # hairline bare slivers given to this colour count even when only ~1px wide
    gf = (n & GAP & ~old).astype(np.uint8)
    k, gl, gs, _ = cv2.connectedComponentsWithStats(gf, connectivity=8)
    ch |= np.isin(gl, [i for i in range(1, k) if gs[i, 4] >= 12])
    if ch.sum() < 4:
        report[p] = "unchanged"; continue
    zone = dil(ch, 4 * S)
    cs, _ = cv2.findContours(u8(zone), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    zp = unary_union([Polygon(c[:, 0, :] / S).buffer(0) for c in cs if len(c) >= 3])
    m2 = np.where(zone, n, old)
    pt = re.search(r'<path\b[^>]*\bid="%s"[^>]*>' % re.escape(p), txt, re.S)
    dm = re.search(r'\sd="([^"]*)"', pt.group(0), re.S)
    d2, nn = splice(dm.group(1), m2, zp, S)
    if nn is None: report[p] = "unchanged"; continue
    t2 = pt.group(0)[:dm.start(1)] + d2 + pt.group(0)[dm.end(1):]
    t2 = re.sub(r'\s*sodipodi:nodetypes="[^"]*"', '', t2)   # node types no longer match
    if "fill-rule" not in t2: t2 = t2.replace("<path", '<path fill-rule="evenodd"', 1)
    txt = txt[:pt.start()] + t2 + txt[pt.end():]
    report[p] = {"changed px": int(ch.sum()), "segments": nn}
    print(p, report[p], flush=True)
open(dst, "w").write(txt)
print(json.dumps(report))
if check:
    np.savez_compressed(check, K=K, **{p.replace("-", "_"): NEW[p] for p in cpids})
