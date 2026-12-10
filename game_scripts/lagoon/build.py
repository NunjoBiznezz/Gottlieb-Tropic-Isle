"""LC lagoon background: rebuild the water round the bottom monkeys (blue + cream ripples/splashes).

    python3 game_scripts/lagoon/build.py      (run in the game folder, after build_playfield.py)
    python3 game_scripts/lagoon/build.py --sand-only   (only re-open the sand under the cream, e.g. after
                                                        game_scripts/backgrounds/build.py rewrote the sand)

Starts from Doug's hand-edited `stencils/LC lagoon background.svg` and changes only:
  * middle lagoon: the top edge becomes the shoreline (the black line on the board, fitted as one
    smooth curve and continued straight on behind the leg, coconuts and monkey arms that cross it -
    the blue no longer runs up or dips round them). The rest of Doug's outline is kept as he drew it.
  * the water outside the slings (left and right, under the SPECIAL WHEN LIT flames): rebuilt -
    shoreline at the top (continued behind the flame cloud), the sling 0.025in in under its
    outline (cream inside left open), down 0.03in under the 50 points band, out to the board edge
    (left) / the yellow edge strip at x 18.157in (right). The outlane slot and its ring are left open.
  * cream layer: ripples, waves and splashes traced from the photos (images/LC monkeys.jpg at
    300 dpi in the middle, playfield-rectified.png elsewhere); spray dots under 0.04in dropped.
    The blue has the cream as islands (film); the cream runs 0.01in past them.
  * LC sand background: the yellow is left open under the cream shapes (the cream islands are added
    to its path as holes, marked data-lagoon-holes), so the cream is painted on the wood like the
    cream in the upper blue. Rerun this after game_scripts/backgrounds/build.py, which rewrites the sand.
Paint order (as the colour order): cream, then sand yellow, then blue.
"""
import os, sys, re, io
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
from svgpathtools import parse_path
from scipy.interpolate import PchipInterpolator, LSQUnivariateSpline
from shapely.geometry import Polygon, MultiPolygon, Point, box as sbox
from shapely.ops import unary_union
os.chdir(GAME)

SVG = 'stencils/LC lagoon background.svg'
OX, OY = -0.050, 26.800          # page origin on the board, inches from the top-left
W, H = 5496, 1551                 # page, 300 units = 1 in
U = 300.0
PAL = {k: v['hex'] for k, v in json.load(open('palette.json'))['colors'].items()}
INK = '{http://www.inkscape.org/namespaces/inkscape}label'
SVGNS = 'http://www.w3.org/2000/svg'
TRAP_SLING = 0.025 * U            # backgrounds stop this far inside a hollow piece's outline
UNDER_BAND = 0.03 * U             # blue runs this far in under the 50 points band
CREAM_OVER = 0.01 * U             # cream runs past the blue island edge
MIN_DOT = 0.04 * U                # spray dots smaller than this across are dropped
ART_EDGE = (18.157 - OX) * U      # right edge of the water: blue meets the yellow edge strip at x 18.157in (photo; the band's art edge is 18.18in)
BOARD_EDGE = (0.0 - OX) * U

SAND = 'stencils/LC sand background.svg'
SAND_OY = 20.550                  # sand page origin y (x is the same, -0.050in)
# ---------------------------------------------------------------- sand: open under the cream
def open_sand(lagoon_svg, sand_svg, out=None):
    """add the lagoon's cream islands (the holes in its blue path, without the 3 outlines and the
    2 slot holes) to the sand path as holes; earlier ones (data-lagoon-holes) are replaced"""
    import re as _re
    ls = open(lagoon_svg).read()
    d_b = _re.search(r'id="lc-lagoon-background".*?\sd="([^"]*)"', ls, _re.S).group(1)
    sub = [p.strip() for p in _re.findall(r'[Mm][^Mm]*', d_b)]
    def bb(p):
        v = [float(x) for x in _re.findall(r'-?\d+\.?\d*', p)]; xs, ys = v[0::2], v[1::2]
        return (max(xs) - min(xs)) * (max(ys) - min(ys))
    big = sorted(range(len(sub)), key=lambda i: -bb(sub[i]))[:3]
    holes = [p for i, p in enumerate(sub) if i not in big and 'L' not in p and 'l' not in p and not p.startswith('m')]
    ss = open(sand_svg).read()
    tag = _re.search(r'<path [^>]*id="lc-sand-background"[^>]*>', ss).group(0)
    d_s = _re.search(r'\sd="([^"]*)"', tag).group(1)
    k = int((_re.search(r'data-lagoon-holes="(\d+)"', tag) or [0, 0])[1])
    parts = [p.strip() for p in _re.findall(r'M[^M]*', d_s)]
    base = parts[:len(parts) - k] if k else parts
    dy = (OY - SAND_OY) * U
    sh = [_re.sub(r'(-?\d+\.?\d*),(-?\d+\.?\d*)', lambda q: '%.2f,%.2f' % (float(q.group(1)), float(q.group(2)) + dy), p) for p in holes]
    tag2 = _re.sub(r'\sd="[^"]*"', ' d="%s"' % ' '.join(base + sh), tag)
    tag2 = _re.sub(r'\s*data-lagoon-holes="\d+"', '', tag2).replace('<path ', '<path data-lagoon-holes="%d" ' % len(sh), 1)
    ss = ss.replace(tag, tag2)
    NOTE = 'Open under the lagoon cream shapes (added by game_scripts/lagoon/build.py - rerun it after this file is rebuilt). '
    if NOTE not in ss: ss = ss.replace('Page origin', NOTE + 'Page origin', 1)
    open(out or sand_svg, 'w').write(ss)
    print('sand: %d base subpaths kept, %d lagoon cream holes' % (len(base), len(sh)))

if '--sand-only' in sys.argv:          # just redo the sand's holes from the lagoon file as it is (after a backgrounds rebuild)
    open_sand(SVG, SAND); sys.exit()

# ---------------------------------------------------------------- reference image at 300 dpi
pf = cv2.imread('playfield-rectified.png')
ref = cv2.warpAffine(pf, np.float32([[3, 0, -OX * U], [0, 3, -OY * U]]), (W, H), flags=cv2.INTER_CUBIC)
hi = np.zeros((H, W), bool)
def put(img, bx, by):
    im = cv2.imread(img); h, w = im.shape[:2]; x, y = int(round((bx - OX) * U)), int(round((by - OY) * U))
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    sub = im[y0 - y:y1 - y, x0 - x:x1 - x]; m = sub.sum(2) > 30
    ref[y0:y1, x0:x1][m] = sub[m]; hi[y0:y1, x0:x1][m] = True
put('images/LC monkeys.jpg', 4.46, 26.49)
blur = np.where(hi[..., None], cv2.GaussianBlur(ref, (0, 0), 2.0), cv2.GaussianBlur(ref, (0, 0), 3.5))
lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
Lc, Ac, Bc = lab[..., 0], lab[..., 1], lab[..., 2]
BLUE = (Bc < 128) & (Ac < 124) & (Lc > 60)
LIGHT = (Bc > 134) & (Lc > 140)
LUM = cv2.cvtColor(cv2.GaussianBlur(ref, (0, 0), 1.5), cv2.COLOR_BGR2LAB)[..., 0]
DARK = LUM < 95

# ---------------------------------------------------------------- the pieces on top (from the assembled file)
def render_pieces(names=None):
    t = ET.parse('Tropic Isle playfield.svg'); r = t.getroot()
    for g in list(r):
        i = g.get('id', ''); lab_ = g.get(INK) or ''
        if i in ('photo', 'grid') or i.startswith('bg-') or 'registration' in lab_: r.remove(g); continue
        for sub in list(g):
            if names is not None and (sub.get(INK) or '') not in names: g.remove(sub)
    r.set('viewBox', '%.2f %.2f %d %d' % (OX * U, OY * U, W, H)); r.set('width', str(W)); r.set('height', str(H))
    png = _svg2png(ET.tostring(r), W, H)
    a = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
    return a[..., 3] > 100
def filled(m):
    """fill a piece's outline; where the page bottom cuts it off, close it along the bottom row"""
    m = m.copy(); b = np.nonzero(m[-1])[0]
    if len(b): m[-1, b.min():b.max() + 1] = True
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    o = np.zeros(m.shape, np.uint8); cv2.drawContours(o, cs, -1, 1, -1); return o.astype(bool)
FG = render_pieces()
SLING = filled(render_pieces(['LL sling'])) | filled(render_pieces(['LR sling']))
BAND = filled(render_pieces(['LL 50 points'])) | filled(render_pieces(['LR 50 points']))

def mask_geom(m, sigma=0.0, minarea=0):
    if sigma: m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), sigma) > 0.5
    cs, hier = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None: return Polygon()
    polys = []
    for i, c in enumerate(cs):
        if hier[0][i][3] != -1 or len(c) < 4: continue
        holes = []; j = hier[0][i][2]
        while j != -1:
            if len(cs[j]) >= 4: holes.append(cs[j][:, 0, :] + 0.5)
            j = hier[0][j][0]
        p = Polygon(cs[i][:, 0, :] + 0.5, holes).buffer(0)
        if p.area >= minarea: polys.append(p)
    return unary_union(polys)
sling_inner = mask_geom(cv2.erode(SLING.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))))
band_g = mask_geom(np.vstack([BAND, np.repeat(BAND[-1:], 40, 0)])).buffer(-UNDER_BAND)   # (bands run on past the page bottom)

# ---------------------------------------------------------------- shorelines
bl = cv2.morphologyEx(BLUE.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
def blue_top(x, y0, y1):
    run = 0
    for i, v in enumerate(bl[y0:y1, x]):
        run = run + 1 if v else 0
        if run >= 15: return y0 + i - 14
    return None
# middle: centre of the black line above the blue, columns where nothing crosses it
xs, ys = [], []
for x in range(900, 4600, 3):
    y = blue_top(x, 0, 500)
    if y is None or FG[max(0, y - 40):y + 25, max(0, x - 6):x + 7].any() or SLING[max(0, y - 40):y + 25, x].any(): continue
    d = np.nonzero(DARK[max(0, y - 20):y + 3, x])[0]
    xs.append(x); ys.append(max(0, y - 20) + d.mean() if len(d) else y - 4)
xs, ys = np.array(xs, float), np.array(ys)
def robust_fit(xs, ys, step=450):
    k = np.arange(xs.min() + step / 2, xs.max() - step / 2, step); x, y = xs, ys
    for _ in range(4):
        sp = LSQUnivariateSpline(x, y, k, k=3); r = y - sp(x); m = np.abs(r) < max(3, 2.5 * np.std(r)); x, y = x[m], y[m]
    return sp, x, y
spl, xs, ys = robust_fit(xs, ys)
# then follow the black line itself (the blue under it is pale with glare in places): track it
#   column by column out from the well-found stretches, staying within 4px of the previous column
def track(x0, y0, step):
    pts = []; y = y0; x = x0; miss = 0
    while 900 <= x <= 4600 and miss < 60:
        free = not (FG[int(y) - 30:int(y) + 20, max(0, x - 6):x + 7].any() or SLING[int(y) - 30:int(y) + 20, x].any())
        ok = False
        if free:
            yi = int(round(y)); col = LUM[yi - 20:yi + 21, x].astype(float); win = col[14:27]      # +-6px
            j = int(np.argmin(win))
            if win[j] < np.median(col) - 25:
                k = np.nonzero(win < win[j] + 12)[0]; k = k[np.abs(k - j) <= 4]
                y = yi - 6 + float(np.mean(k)); pts.append((x, y)); miss = 0; ok = True
        if ok: pass
        else:
            miss += 1
            if not free: y = float(spl(min(max(x, xs.min()), xs.max())))   # behind a figure: carry on along the fit
        x += step
    return pts
seeds = [int(v) for v in xs[::40]]
P2 = {}
for sx in seeds:
    sy = float(spl(sx))
    for step in (3, -3):
        for x, y in track(sx, sy, step): P2.setdefault(x, []).append(y)
xs2 = np.array(sorted(P2), float); ys2 = np.array([np.median(P2[int(x)]) for x in xs2])
spl, xs, ys = robust_fit(xs2, ys2)
print('middle shoreline: %d columns, rms %.2fpx, x %.0f-%.0f' % (len(xs), np.sqrt(np.mean((spl(xs) - ys) ** 2)), xs.min(), xs.max()))
gaps = np.nonzero(np.diff(xs) > 30)[0]
print('  bridged behind:', ', '.join('x %.0f-%.0f (%.2fin)' % (xs[i], xs[i + 1], (xs[i + 1] - xs[i]) / U) for i in gaps))
# sides: the shore shows on both sides of the flame cloud; bridged behind it (blue top -5px = line centre)
def side_pts(cols):
    out = []
    for x in cols:
        y = blue_top(x, 300, 1000)
        if y is not None: out.append((x, y - 5))
    return out
L_pts = side_pts(range(30, 181, 15)) + side_pts(range(585, 646, 15))
R_pts = side_pts(range(4930, 4946, 15)) + side_pts(range(5320, 5456, 15))
def side_curve(pts, x0, x1):
    p = np.array(pts, float)
    f = PchipInterpolator(p[:, 0], p[:, 1], extrapolate=True)
    xx = np.arange(x0, x1 + 1, 2.0); return xx, f(xx)
print('left shore points', [(int(a), int(b)) for a, b in L_pts]); print('right shore points', [(int(a), int(b)) for a, b in R_pts])

def below(xx, yy, ybot=H + 50):
    return Polygon(list(zip(xx, yy)) + [(xx[-1], ybot), (xx[0], ybot)]).buffer(0)

# ---------------------------------------------------------------- Doug's middle outline, top replaced
src = open(SVG).read()
d0 = re.search(r'id="lc-lagoon-background".*?\sd="([^"]*)"', src, re.S).group(1)
subs = parse_path(d0).continuous_subpaths()
mid = max(subs, key=lambda sp: (sp.bbox()[0] > 700 and sp.bbox()[1] < 4800) * (sp.bbox()[1] - sp.bbox()[0]) * (sp.bbox()[3] - sp.bbox()[2]))   # the big middle outline
def sample(sp, n=20):
    return np.array([[p.real, p.imag] for seg in sp for p in [seg.point(t) for t in np.linspace(0, 1, n, endpoint=False)]])
D = Polygon(sample(mid)).buffer(0)
xx = np.arange(700, 4801, 2.0); sm = spl(np.clip(xx, xs.min(), xs.max()))
# outside the measured span the shore keeps its end slope
for side, x_end in ((xx < xs.min(), xs.min()), (xx > xs.max(), xs.max())):
    sm[side] = spl(x_end) + spl.derivative()(x_end) * (xx[side] - x_end)
shore = lambda q: np.interp(q, xx, sm)
S = below(xx, sm)
# between the slings, all the way up to the shore (the blue runs in under each sling's outline)
rows = []
for y in range(120, 560, 4):
    l = np.nonzero(SLING[y, :2700])[0]; r = np.nonzero(SLING[y, 2700:])[0]
    if len(l) and len(r): rows.append((y, l.max() - 30, 2700 + r.min() + 30))
rows = np.array(rows, float)
T = Polygon([(rows[0, 1], 0.0)] + list(zip(rows[:, 1], rows[:, 0])) + list(zip(rows[::-1, 2], rows[::-1, 0])) + [(rows[0, 2], 0.0)]).buffer(0)
near_sling = mask_geom(cv2.dilate(SLING.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))))
new_mid = D.union(T).union(D.buffer(30).intersection(near_sling)).intersection(S).difference(sling_inner)   # (closes the hairline gaps along the slings)
new_mid = max(new_mid.geoms, key=lambda g: g.area) if new_mid.geom_type != 'Polygon' else new_mid

# splice: keep Doug's curves that still lie on the new edge, refit only the replaced stretch
ring = np.array(new_mid.exterior.coords)
segs = list(mid)
def on_edge(seg):
    pts = [seg.point(t) for t in np.linspace(0, 1, 12)]
    return all(new_mid.exterior.distance(Point(p.real, p.imag)) < 1.0 for p in pts)
keep = [on_edge(s) for s in segs]
n = len(segs)
bad = [i for i in range(n) if not keep[i]]
print('middle: %d of %d of Doug\'s curves kept' % (n - len(bad), n))
# the replaced run(s): contiguous (cyclic) runs of not-kept curves
runs = []
for i in bad:
    if runs and (i - runs[-1][-1]) == 1: runs[-1].append(i)
    else: runs.append([i])
if len(runs) > 1 and runs[0][0] == 0 and runs[-1][-1] == n - 1: runs[0] = runs.pop() + runs[0]
def ring_between(A, B, old):
    """the part of the new ring from point A to point B, going the way that stays nearest the old curves"""
    R = ring[:-1]; ia = int(np.argmin(np.hypot(*(R - A).T))); ib = int(np.argmin(np.hypot(*(R - B).T)))
    f = np.r_[R[ia:], R[:ia]][: (ib - ia) % len(R) + 1]; b = np.r_[R[ib:], R[:ib]][: (ia - ib) % len(R) + 1][::-1]
    from shapely.geometry import LineString as LS
    o = LS(old)
    df = np.mean([o.distance(Point(p)) for p in f[::5]]); db = np.mean([o.distance(Point(p)) for p in b[::5]])
    return f if df < db else b
out = []                      # list of ('old', seg) / ('new', bezier tuple)
for i in range(n):
    if keep[i]: out.append(('old', segs[i])); continue
    run = next(r for r in runs if i in r)
    if run[0] != i: continue
    A = segs[run[0]].start; B = segs[run[-1]].end
    A, B = np.array([A.real, A.imag]), np.array([B.real, B.imag])
    old = np.array([[p.real, p.imag] for k in run for p in [segs[k].point(t) for t in np.linspace(0, 1, 10)]])
    P = ring_between(A, B, old)
    print('  A %.1f,%.1f (%.1fpx off the shore)  B %.1f,%.1f (%.1fpx off)' % (A[0], A[1], A[1] - shore(A[0]), B[0], B[1], B[1] - shore(B[0])))
    d_ = np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; t_ = np.r_[np.arange(0, d_[-1], 2.0), d_[-1]]
    P = np.c_[np.interp(t_, d_, P[:, 0]), np.interp(t_, d_, P[:, 1])]; P[0] = A; P[-1] = B
    for c in CF.fit_open(P, tol=1.5): out.append(('new', c))
    print('  replaced curves %s by %d new' % (run, sum(1 for o in out if o[0] == 'new')))
def seg_d(o):
    if o[0] == 'old':
        s = o[1]; pts = [s.control1, s.control2, s.end] if hasattr(s, 'control1') else [s.start + (s.end - s.start) / 3, s.start + 2 * (s.end - s.start) / 3, s.end]
        return 'C%.2f,%.2f %.2f,%.2f %.2f,%.2f' % tuple(v for p in pts for v in (p.real, p.imag))
    c = o[1]; return 'C%.2f,%.2f %.2f,%.2f %.2f,%.2f' % (c[1][0], c[1][1], c[2][0], c[2][1], c[3][0], c[3][1])
st = out[0][1].start if out[0][0] == 'old' else complex(*out[0][1][0])
mid_d = 'M%.2f,%.2f' % (st.real, st.imag) + ''.join(seg_d(o) for o in out) + 'Z'
mid_nodes = len(out)
mid_geom = Polygon(sample(parse_path(mid_d))).buffer(0)

# ---------------------------------------------------------------- the water outside the slings
# outlane slot rings (brown ring round the slot, left open): outer edge read off the photo, page px
#   centre x, top, bottom of the ring (its pointed tail below runs into the 50 points band)
SLOTS = {'left': (321.0, 871.0, 1367.0, 142.0), 'right': (5173.0, 854.0, 1333.0, 146.0)}
from shapely.geometry import LineString
def slot(name):
    cx, top, bot, w = SLOTS[name]; r = w / 2
    c = np.array([cx, (top + bot) / 2]); u = np.array([0.0, 1.0]); half = (bot - top) / 2 - r
    print('  %s slot ring: %.3f x %.3fin' % (name, w / U, (bot - top) / U))
    return LineString([c - u * half, c + u * half]).buffer(r, 64), (c, u, half, r)
sides = []
for name, pts, (x0, x1) in (('left', L_pts, (BOARD_EDGE, 760)), ('right', R_pts, (4800, ART_EDGE))):
    xx_, yy_ = side_curve(pts, x0 - 2, x1 + 2)
    g = below(xx_, yy_).intersection(sbox(x0, 0, x1, H))
    g = g.difference(sling_inner).difference(band_g)
    sg, sp_ = slot(name)
    g = g.difference(sg)
    g = max(g.geoms, key=lambda q: q.area) if g.geom_type != 'Polygon' else g
    sides.append((name, g, sp_))
water = unary_union([mid_geom] + [g for _, g, _ in sides])

# ---------------------------------------------------------------- cream: ripples, waves, splashes
wm = np.zeros((H, W), np.uint8)
for pg in (water.geoms if water.geom_type == 'MultiPolygon' else [water]):
    cv2.fillPoly(wm, [np.int32(np.array(pg.exterior.coords))], 1)
    for h in pg.interiors: cv2.fillPoly(wm, [np.int32(np.array(h.coords))], 0)
inside = cv2.erode(wm, np.ones((7, 7), np.uint8)).astype(bool)
nearfg = cv2.dilate(FG.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
# hi-res photo: ripples are lighter and yellower than the water; 100 dpi photo (with glare on the
#   right): thin light strokes found as local brightness peaks (top-hat), which ignores the glare
lab1 = cv2.cvtColor(cv2.GaussianBlur(ref, (0, 0), 1.2), cv2.COLOR_BGR2LAB).astype(np.float32)
peak = cv2.morphologyEx(lab1[..., 0], cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 17
lo_res = peak | (lab1[..., 2] > 150)
lo_res = cv2.morphologyEx(cv2.morphologyEx(lo_res.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))),
                          cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)
cream = np.where(hi, (Bc > 148) & (Lc > 165), lo_res) & inside & ~nearfg
slot_m = np.zeros((H, W), np.uint8)
for _, _, (c_, u_, half_, r_) in sides:
    pg = LineString([c_ - u_ * half_, c_ + u_ * half_]).buffer(r_ + 10, 32); cv2.fillPoly(slot_m, [np.int32(np.array(pg.exterior.coords))], 1)
cream &= ~slot_m.astype(bool) & ~cv2.dilate(SLING.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))).astype(bool)
cream[:, :int(BOARD_EDGE + 20)] = False; cream[:, int(ART_EDGE - 20):] = False      # the board / art edge is not spray
cream = cream.astype(np.uint8)
cv2.circle(cream, (15, 850), 140, 0, -1)      # light rim of the hole at the left board edge (page 15, 850) - not spray
cream = cv2.morphologyEx(cream, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
cream = cv2.morphologyEx(cream, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
# grow back under the pieces on top (the ripples run under the leg / hands), and to the water edge
cream = (cream.astype(bool) | (cv2.dilate(cream, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(bool) & (FG | ~inside))) & wm.astype(bool)
nl, lb, stt, _ = cv2.connectedComponentsWithStats(cream.astype(np.uint8), 8)
keepc = np.zeros(nl, bool)
for i in range(1, nl):
    x, y, w_, h_, a_ = stt[i]
    if a_ >= np.pi * (MIN_DOT / 2) ** 2 and max(w_, h_) >= MIN_DOT: keepc[i] = True
near_piece = cv2.dilate(FG.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))).astype(bool)
for i in np.nonzero(keepc)[0]:        # photo paint peeking out round a piece (e.g. the flame cloud's last puff) is not a ripple
    sel = lb == i
    if near_piece[sel].mean() > 0.8 and stt[i, 4] < 4000: keepc[i] = False
cream = keepc[lb]
cream_g = mask_geom(cream, sigma=2.0, minarea=np.pi * (MIN_DOT / 2) ** 2 * 0.8).buffer(0)
cream_g = cream_g.intersection(water)
blue_g = water.difference(cream_g)
cream_paint = cream_g.buffer(CREAM_OVER, join_style=1).intersection(water.buffer(CREAM_OVER))

# ---------------------------------------------------------------- write
def geom_d(g, tol=1.0):
    ds, nodes = [], 0
    for pg in (g.geoms if g.geom_type == 'MultiPolygon' else [g]):
        if pg.is_empty or pg.area < 20: continue
        for r_ in [pg.exterior] + list(pg.interiors):
            P = np.array(r_.coords)[:-1]
            if len(P) < 6 or r_.length < 12: continue
            s_ = CF.fit_closed(CF._resample(P, 2.0), tol=tol)
            if len(s_) < 2: continue
            nodes += len(s_); ds.append(CF.to_d(s_))
    return ' '.join(ds), nodes
def stadium_d(c, u, half, r):
    """slot hole as exact geometry: 2 lines + 2 half circles (2 curves each)"""
    v = np.array([u[1], -u[0]]); k = 0.5523 * r
    A, B = c - u * half, c + u * half
    p = lambda q: '%.2f,%.2f' % tuple(q)
    return ('M' + p(A + v * r) + 'L' + p(B + v * r) +
            'C' + p(B + v * r + u * k) + ' ' + p(B + u * r + v * k) + ' ' + p(B + u * r) +
            'C' + p(B + u * r - v * k) + ' ' + p(B - v * r + u * k) + ' ' + p(B - v * r) +
            'L' + p(A - v * r) +
            'C' + p(A - v * r - u * k) + ' ' + p(A - u * r - v * k) + ' ' + p(A - u * r) +
            'C' + p(A - u * r + v * k) + ' ' + p(A + v * r - u * k) + ' ' + p(A + v * r) + 'Z')
# blue: middle = Doug's curves + new top; sides = fitted outlines; holes = cream islands (+ the slots)
side_ds, side_nodes = [], 0
for name, g, sp_ in sides:
    # outline = the water outside the sling less the cream that cuts its edge (splashes at the band);
    #   the slot is drawn as exact geometry, the islands are added below with the middle's
    c, u, half, r = sp_
    sg = LineString([c - u * half, c + u * half]).buffer(r, 64)
    comp = max([q for q in (blue_g.geoms if blue_g.geom_type == 'MultiPolygon' else [blue_g])], key=lambda q: q.intersection(g).area)
    outline = Polygon(comp.exterior)
    if not sg.within(outline.buffer(-1)): print('  %s slot touches the edge!' % name)
    d_, nn = geom_d(outline, tol=1.5); side_ds.append(d_ + ' ' + stadium_d(c, u, half, r)); side_nodes += nn + 6
# islands = the cream shapes wholly inside the water; those that cut the edge are cut from the outline
slot_g = unary_union([LineString([c - u * half, c + u * half]).buffer(r, 64) for _, _, (c, u, half, r) in sides])
isl = [Polygon(h) for pg in (blue_g.geoms if blue_g.geom_type == 'MultiPolygon' else [blue_g]) for h in pg.interiors]
isl = [p for p in isl if p.area > np.pi * (MIN_DOT / 2) ** 2 * 0.5 and not p.intersects(slot_g.buffer(-2))]
isl_d, isl_nodes = geom_d(MultiPolygon(isl) if isl else Polygon(), tol=1.2)
main = [g for g in (blue_g.geoms if blue_g.geom_type == 'MultiPolygon' else [blue_g])]
main.sort(key=lambda g: -g.area); inner_blue = [g for g in main[3:] if g.area > np.pi * (MIN_DOT / 2) ** 2 * 0.5]
ib_d, ib_nodes = geom_d(MultiPolygon(inner_blue) if inner_blue else Polygon(), tol=1.2); isl_d += ' ' + ib_d; isl_nodes += ib_nodes
cream_d, cream_nodes = geom_d(cream_paint, tol=1.2)
print('blue nodes: middle %d, sides %d, islands %d; cream %d (%d shapes)' % (mid_nodes, side_nodes, isl_nodes, cream_nodes,
      len(cream_paint.geoms) if cream_paint.geom_type == 'MultiPolygon' else 1))
blue_full_d = ' '.join([mid_d] + side_ds + [isl_d])

# keep Doug's file: replace the blue path's d, add a cream layer under it, drop the stray subpath
new = re.sub(r'(id="lc-lagoon-background".*?\sd=")[^"]*(")', lambda m: m.group(1) + blue_full_d + m.group(2), src, count=1, flags=re.S)
new = re.sub(r'(<path[^>]*?)\s+sodipodi:nodetypes="[^"]*"', r'\1', new)      # Doug's node types no longer match
cream_layer = ('<g inkscape:groupmode="layer" id="cream" inkscape:label="cream">'
               '<path id="lc-lagoon-cream" inkscape:label="LC lagoon - cream" fill="%s" fill-rule="evenodd" d="%s"/></g>' % (PAL['cream'], cream_d))
new = new.replace('<g\n     inkscape:groupmode="layer"\n     id="blue"', cream_layer + '<g\n     inkscape:groupmode="layer"\n     id="blue"', 1)
assert 'id="lc-lagoon-cream"' in new
new = re.sub(r'<!-- LC lagoon background:.*?-->', '<!-- LC lagoon background: the water round the bottom monkeys and outside the slings: blue, with the cream ripples, waves and splashes. Page origin on the board x -0.050in, y 26.800in (from the board top). 300 units = 1 in. Paint the sand yellow first, then the cream, then the blue (the cream lines are islands of film in the blue cut). Top edge = the shoreline, continued behind the figures that cross it. Middle outline hand-edited by Doug; game_scripts/lagoon/build.py made the shoreline, sides and cream - see the project notes. -->', new, flags=re.S)
OUT = sys.argv[1] if len(sys.argv) > 1 else SVG
open(OUT, 'w').write(new)
print('written')
open_sand(OUT, SAND, sys.argv[2] if len(sys.argv) > 2 else None)

