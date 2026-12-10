"""LC sand background: the tan strands in the yellow sand under the girls.

    python3 game_scripts/sand_strands/build.py      (run in the game folder, after build_playfield.py)

The yellow sand between the grass and the lagoon (under the girls, round the ON panels and the
SPECIAL WHEN LIT flames) has thin tan strands through it; no other yellow area has them. They are
faded in the middle of the board, clearer at the left and right.

  * Shapes: the internet rendition (Playfield Tropic Isle.jpg) draws them cleanly. It is registered
    onto playfield-rectified.png (SIFT homography over the sand area), the strands are taken where
    it shows tan inside the visible sand (the sand not covered by any other piece or background),
    then each strand is nudged (up to 0.05in) onto the strand on the board where the board shows one.
    Slivers that only hug another piece's edge (registration seams) are dropped; strands that touch
    a piece run 0.03in on under it. Only strands above the lagoon (y < 27.38in) are kept.
  * Written into stencils/LC sand background.svg:
      - a "tan" layer: the strands, run 0.01in wider (paint them first, like the cream in the water)
      - the yellow path gets the strands as holes (marked data-strand-holes), so the yellow is not
        sprayed over them. Holes go before the lagoon's cream holes, so
        `game_scripts/lagoon/build.py --sand-only` keeps them.
    Rerun after game_scripts/backgrounds/build.py rewrites the sand (then lagoon --sand-only, then this).
Paint order (as the colour order): tan, then sand yellow.
"""
import os, sys, re
HERE = os.path.dirname(os.path.abspath(__file__)); GAME = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(GAME, 'scripts')); import use_venv  # noqa
import numpy as np, cv2, json

import subprocess
def _svg2png(svg, w, h):
    """render SVG text to PNG bytes at w x h px with rsvg-convert (same tool as the other game scripts)"""
    r = subprocess.run(['rsvg-convert', '-w', str(int(w)), '-h', str(int(h))], input=svg if isinstance(svg, bytes) else svg.encode(), capture_output=True)
    if r.returncode: raise SystemExit('rsvg-convert failed: ' + r.stderr.decode()[:300])
    return r.stdout
import xml.etree.ElementTree as ET
import curvefit as CF
from shapely.geometry import Polygon
from shapely.ops import unary_union
os.chdir(GAME)

SAND = 'stencils/LC sand background.svg'
OX, OY = -0.050, 20.550          # sand page origin on the board, inches from the top-left
W, H = 5484, 3420
U = 300.0
YMAX = (27.38 - OY) * U          # only strands above the lagoon
UNDER = 0.03 * U                 # strands run this far on under a piece they touch
TAN_OVER = 0.01 * U              # tan runs past the hole in the yellow
SNAP = int(0.05 * U)             # max nudge onto the board's strand
EDGE = 0.03 * U                  # a strand must reach further than this from any piece edge
MINAREA = 150                    # px at 300 dpi
PAL = {k: v['hex'] for k, v in json.load(open('palette.json'))['colors'].items()}
INK = '{http://www.inkscape.org/namespaces/inkscape}label'

# ---------------------------------------------------------------- rendition -> sand page
pf = cv2.imread('playfield-rectified.png'); rd = cv2.imread('Playfield Tropic Isle.jpg')
s = rd.shape[1] / 20.25                                   # rendition px per inch
y0, y1 = 19.5, 28.5
A = cv2.cvtColor(pf[int(y0 * 100):int(y1 * 100)], cv2.COLOR_BGR2GRAY)
small = cv2.resize(rd[int(y0 * s):int(y1 * s)], None, fx=100 / s, fy=100 / s, interpolation=cv2.INTER_AREA)
B = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
sift = cv2.SIFT_create(8000)
ka, da = sift.detectAndCompute(A, None); kb, db = sift.detectAndCompute(B, None)
mt = [a for a, b in cv2.BFMatcher().knnMatch(db, da, k=2) if a.distance < 0.8 * b.distance]
P = np.float32([kb[a.queryIdx].pt for a in mt]); Q = np.float32([ka[a.trainIdx].pt for a in mt])
Hm, inl = cv2.findHomography(P, Q, cv2.RANSAC, 3.0)
e = np.linalg.norm(cv2.perspectiveTransform(P[inl.ravel() == 1][None], Hm)[0] - Q[inl.ravel() == 1], axis=1)
print('rendition registration: %d inliers, median %.3fin, 90%% %.3fin' % (inl.sum(), np.median(e) / 100, np.percentile(e, 90) / 100))
S1 = np.array([[100 / s, 0, 0], [0, 100 / s, -y0 * 100], [0, 0, 1]])
S2 = np.array([[U / 100, 0, -OX * U], [0, U / 100, (y0 - OY) * U], [0, 0, 1]])
R = cv2.warpPerspective(rd, S2 @ Hm @ S1, (W, H), flags=cv2.INTER_CUBIC)
ref = cv2.warpAffine(pf, np.float32([[3, 0, -OX * U], [0, 3, -OY * U]]), (W, H), flags=cv2.INTER_CUBIC)

# ---------------------------------------------------------------- what is visible of the sand
def render(keep):
    r = ET.parse('Tropic Isle playfield.svg').getroot()
    for g in list(r):
        if not keep(g.get('id', ''), g.get(INK) or ''): r.remove(g)
    r.set('viewBox', '%.2f %.2f %d %d' % (OX * U, OY * U, W, H)); r.set('width', str(W)); r.set('height', str(H))
    png = _svg2png(ET.tostring(r), W, H)
    return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)[..., 3] > 100
ref_ = lambda i, l: i in ('photo', 'grid') or 'registration' in l or 'reference' in l
FG = render(lambda i, l: not (ref_(i, l) or i.startswith('bg-')))
YEL = render(lambda i, l: i == 'bg-yellow')
OTH = render(lambda i, l: i.startswith('bg-') and i != 'bg-yellow')
V = YEL & ~OTH & ~FG                                      # visible sand
D = cv2.distanceTransform(V.astype(np.uint8), cv2.DIST_L2, 5)

# ---------------------------------------------------------------- strands in the rendition
lab = cv2.cvtColor(cv2.GaussianBlur(R, (0, 0), 1.2), cv2.COLOR_BGR2LAB).astype(int)
tan = (lab[..., 1] > 134) & (lab[..., 2] < 168) & (lab[..., 0] > 150) & V
tan = cv2.morphologyEx(tan.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
# board strand signal: less yellow than the sand round it
bl = cv2.cvtColor(cv2.GaussianBlur(ref, (0, 0), 3), cv2.COLOR_BGR2LAB).astype(np.float32)[..., 2]
w = V.astype(np.float32)
bg = cv2.GaussianBlur(bl * w, (0, 0), 40) / np.maximum(cv2.GaussianBlur(w, (0, 0), 40), 1e-3)
sig = np.where(V & (D > 6), np.clip(bg - bl, 0, 30), 0).astype(np.float32)

n, lbl, st, cen = cv2.connectedComponentsWithStats(tan, 8)
strands = np.zeros((H, W), bool); moved = []
for i in range(1, n):
    if st[i, 4] < MINAREA or cen[i, 1] > YMAX: continue
    p = lbl == i
    if (p & (D > EDGE)).sum() < MINAREA: continue          # only a seam along another piece
    x, y, ww, hh = st[i, :4]
    xa, ya, xb, yb = max(x - SNAP, 0), max(y - SNAP, 0), min(x + ww + SNAP, W), min(y + hh + SNAP, H)
    pm = p[ya:yb, xa:xb].astype(np.float32); sg = sig[ya:yb, xa:xb]
    best, bd = (sg * pm).sum(), (0, 0)
    base = best
    for dy in range(-SNAP, SNAP + 1, 3):
        for dx in range(-SNAP, SNAP + 1, 3):
            sh = np.roll(np.roll(pm, dy, 0), dx, 1)
            v = (sg * sh).sum()
            if v > best: best, bd = v, (dx, dy)
    if best < base * 1.3 + 2 * pm.sum(): bd = (0, 0)         # no clear strand on the board: keep the rendition's place
    q = np.roll(np.roll(p, bd[1], 0), bd[0], 1) & V
    moved.append(np.hypot(*bd) / U)
    strands |= q
print('%d strands, %d nudged (max %.3fin)' % (len(moved), sum(m > 0 for m in moved), max(moved)))

# run on under the pieces they touch
grow = cv2.dilate(strands.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2 * UNDER) | 1,) * 2)) > 0
strands = strands | (grow & ~V & YEL)

def geom(m):
    cs, hier = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    ps = []
    for i, c in enumerate(cs):
        if hier[0][i][3] != -1 or len(c) < 4: continue
        holes = []; j = hier[0][i][2]
        while j != -1:
            if len(cs[j]) >= 4: holes.append(cs[j][:, 0, :] + 0.5)
            j = hier[0][j][0]
        ps.append(Polygon(cs[i][:, 0, :] + 0.5, holes).buffer(0))
    return unary_union(ps)
g = geom(cv2.GaussianBlur(strands.astype(np.float32), (0, 0), 1.5) > 0.5).simplify(0.6)
g = g.buffer(0)

def geom_d(g, tol=1.0):
    ds, nodes = [], 0
    for pg in (g.geoms if g.geom_type == 'MultiPolygon' else [g]):
        if pg.is_empty or pg.area < 40: continue
        for r_ in [pg.exterior] + list(pg.interiors):
            Pt = np.array(r_.coords)[:-1]
            if len(Pt) < 6 or r_.length < 12: continue
            s_ = CF.fit_closed(CF._resample(Pt, 2.0), tol=tol)
            if len(s_) < 2: continue
            nodes += len(s_); ds.append(CF.to_d(s_))
    return ds, nodes

holes_d, nh = geom_d(g)
tan_d, nt = geom_d(g.buffer(TAN_OVER, join_style=1))

# ---------------------------------------------------------------- write into the sand
ss = open(SAND).read()
tag = re.search(r'<path [^>]*id="lc-sand-background"[^>]*>', ss).group(0)
d_s = re.search(r'\sd="([^"]*)"', tag).group(1)
kL = int((re.search(r'data-lagoon-holes="(\d+)"', tag) or [0, 0])[1])
kS = int((re.search(r'data-strand-holes="(\d+)"', tag) or [0, 0])[1])
parts = [p.strip() for p in re.findall(r'M[^M]*', d_s)]
lag = parts[len(parts) - kL:] if kL else []
base = parts[:len(parts) - kL - kS]
tag2 = re.sub(r'\sd="[^"]*"', ' d="%s"' % ' '.join(base + holes_d + lag), tag)
tag2 = re.sub(r'\s*data-strand-holes="\d+"', '', tag2).replace('<path ', '<path data-strand-holes="%d" ' % len(holes_d), 1)
ss = ss.replace(tag, tag2)
ss = re.sub(r'\s*<g inkscape:groupmode="layer" id="tan".*?</g>', '', ss, flags=re.S)
layer = ('\n<g inkscape:groupmode="layer" id="tan" inkscape:label="tan">\n'
         '<path id="lc-sand-strands" inkscape:label="sand strands - tan" fill="%s" fill-rule="evenodd" d="%s"/>\n</g>'
         % (PAL['tan'], ' '.join(tan_d)))
i = ss.index('<g inkscape:groupmode="layer" id="yellow"')
ss = ss[:i] + layer.lstrip('\n') + '\n' + ss[i:]
NOTE = 'Tan strands in the sand under the girls (tan layer; open in the yellow) from game_scripts/sand_strands/build.py - rerun it after this file is rebuilt. '
if NOTE not in ss: ss = ss.replace('Page origin', NOTE + 'Page origin', 1)
open(SAND, 'w').write(ss)
print('tan: %d shapes, %d segments; yellow: %d strand holes, %d segments' % (len(tan_d), nt, len(holes_d), nh))
