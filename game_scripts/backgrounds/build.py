"""Tropic Isle background pieces: the areas between the drawn pieces.

    python3 scripts/build_playfield.py                 (first - this reads the assembled file)
    python3 game_scripts/backgrounds/build.py          (run in the game folder)
    python3 scripts/build_playfield.py                 (again, to put them on the board)

Writes into stencils/ (names end in "background", so build_playfield.py puts them under
every other piece):
  CC pop discs background.svg   brown: the four discs round the pops (true circles, R 2.09in,
                                 measured) joined by the brown behind the CC monkeys
  LC brown dome background.svg  brown: the dome round the Gottlieb logo (circle from the notes,
                                 sides = inner edges of the LL/LR 50 points bands)
  CC grass background.svg       green: the grass behind the girls
  (LC lagoon background.svg     no longer written here - see game_scripts/lagoon/build.py)
  LC sand background.svg        yellow: the yellow under the lower half, from the grass down
                                 (then run game_scripts/lagoon/build.py --sand-only to open it under the lagoon cream)
Traced pieces follow the paint edge in playfield-rectified.png where it shows and run under
any piece drawn on top of them, so nothing is left open between pieces. Placement rows are
added to (or updated in) playfield placements.csv.
"""
import os, sys, re, io, csv, json
HERE = os.path.dirname(os.path.abspath(__file__)); GAME = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(GAME, 'scripts')); import use_venv  # noqa
if '--force' not in sys.argv:
    sys.exit("This rewrites CC grass, LC sand and their placements rows from scratch - Doug's hand edits\n"
             "and the sand strands / lagoon openings are lost. The background SVGs are now edited by hand.\n"
             "Only if a neighbouring piece has moved a lot:  python3 game_scripts/backgrounds/build.py --force")

import numpy as np, cv2

import subprocess
def _svg2png(svg, w, h):
    """render SVG text to PNG bytes at w x h px with rsvg-convert (same tool as the other game scripts)"""
    r = subprocess.run(['rsvg-convert', '-w', str(int(w)), '-h', str(int(h))], input=svg if isinstance(svg, bytes) else svg.encode(), capture_output=True)
    if r.returncode: raise SystemExit('rsvg-convert failed: ' + r.stderr.decode()[:300])
    return r.stdout
import xml.etree.ElementTree as ET
import curvefit as CF
from PIL import Image
from shapely.geometry import Polygon, Point, MultiPolygon
from shapely.ops import unary_union

os.chdir(GAME)
CFG = json.load(open('playfield.json')); CFG.setdefault('placements', 'playfield placements.csv'); BH = CFG['board_h_in']
PAL = {k: v['hex'] for k, v in json.load(open('palette.json'))['colors'].items()}
SAMPLED = {k: v['sampled'] for k, v in json.load(open('palette.json'))['colors'].items()}
MASTER = CFG.get('master_svg', 'Tropic Isle playfield.svg')
SVGNS = 'http://www.w3.org/2000/svg'; INK = 'http://www.inkscape.org/namespaces/inkscape'
ET.register_namespace('', SVGNS); ET.register_namespace('inkscape', INK)
ET.register_namespace('sodipodi', 'http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd'); ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
DPI = 100; U = 300.0
NEW = ['CC diamonds', 'CC pop discs background', 'LC brown dome background',
       'CC grass background', 'LC lagoon background', 'LC sand background']

# ---------------------------------------------------------------- the board photo, classified
photo = cv2.imread('playfield-rectified.png'); PH, PW = photo.shape[:2]
lab = cv2.cvtColor(cv2.GaussianBlur(photo, (0, 0), 2), cv2.COLOR_BGR2LAB).astype(np.float32)
def lab_of(hexs): return cv2.cvtColor(np.uint8([[[int(hexs[5:7], 16), int(hexs[3:5], 16), int(hexs[1:3], 16)]]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
CLS = ['yellow', 'cream', 'brown', 'blue', 'green', 'white', 'red']
ref = np.stack([lab_of(SAMPLED[c]) for c in CLS])
cls = ((lab[:, :, None, :] - ref[None, None]) ** 2).sum(-1).argmin(-1)
def is_(c): return cls == CLS.index(c)

# ---------------------------------------------------------------- what the other pieces already cover
def render_cover(keep):
    """alpha mask (PH x PW) of the assembled file with only the layers keep(label) shows"""
    r = ET.parse(MASTER).getroot()
    for g in r:
        lab_ = g.get('{%s}label' % INK) or ''
        if not keep(lab_, g): g.set('style', 'display:none')
        else:
            for sub in list(g):   # skip the new pieces themselves if they are already placed
                if (sub.get('{%s}label' % INK) or '') in NEW: g.remove(sub)
    png = _svg2png(ET.tostring(r), int(CFG['board_w_in'] * DPI), int(BH * DPI))
    a = np.asarray(Image.open(io.BytesIO(png)).convert('RGBA'))[:PH, :PW, 3]
    return a > 100
PAINT = set(CFG['colour_order'])
fg = render_cover(lambda l, g: l in PAINT)                              # every piece on top of the backgrounds
bg_blue = render_cover(lambda l, g: l == 'background blue')             # CL / CR blue background
def piece_layer_cover(piece, colour):
    r = ET.parse(MASTER).getroot()
    for g in r:
        if (g.get('{%s}label' % INK) or '') != colour: g.set('style', 'display:none'); continue
        for sub in g:
            if (sub.get('{%s}label' % INK) or '') != piece: sub.set('style', 'display:none')
    png = _svg2png(ET.tostring(r), int(CFG['board_w_in'] * DPI), int(BH * DPI))
    return np.asarray(Image.open(io.BytesIO(png)).convert('RGBA'))[:PH, :PW, 3] > 100

def disk(r_in): r = max(1, int(round(r_in * DPI))); return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
def box(x0, y0, x1, y1):
    m = np.zeros((PH, PW), bool); m[int(y0 * DPI):int(y1 * DPI), int(x0 * DPI):int(x1 * DPI)] = True; return m
def clean(m, open_in=0.03, min_area_in2=0.15, fill_holes_in2=0.5):
    m = m.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, disk(open_in)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, disk(open_in))
    n, lb, st, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if st[i, 4] >= min_area_in2 * DPI * DPI: keep[lb == i] = 1
    inv = (1 - keep).astype(np.uint8); n, lb, st, _ = cv2.connectedComponentsWithStats(inv, 4)
    for i in range(1, n):
        if st[i, 4] < fill_holes_in2 * DPI * DPI: keep[lb == i] = 1
    return keep.astype(bool)
def grow_under_fg(seed, reach_in, limit):
    """seed + the covered (fg) pixels within reach_in of it, inside limit"""
    near = cv2.dilate(seed.astype(np.uint8), disk(reach_in)).astype(bool)
    return (seed | (fg & near)) & limit
def to_geom(mask, sigma=1.0):
    """mask (100 dpi) -> shapely geometry in board inches (edge smoothed by sigma px)"""
    m = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma) > 0.5
    cs, hier = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    polys = []
    if hier is None: return Polygon()
    for i, c in enumerate(cs):
        if hier[0][i][3] != -1 or len(c) < 8: continue
        holes = []; j = hier[0][i][2]
        while j != -1:
            if len(cs[j]) >= 8: holes.append(cs[j][:, 0, :] / DPI)
            j = hier[0][j][0]
        polys.append(Polygon(cs[i][:, 0, :] / DPI, holes).buffer(0))
    return unary_union(polys)

# ---------------------------------------------------------------- writing a piece
def holes_in(x0, y0, x1, y1):
    """registration marks of the placed pieces that fall inside the page, moved to page coords"""
    r = ET.parse(MASTER).getroot(); out = []
    for g in r:
        if (g.get('{%s}label' % INK) or '') != 'holes (registration)': continue
        for e in [e for sub in g if (sub.get('{%s}label' % INK) or '') not in NEW for e in sub.iter('{%s}path' % SVGNS)]:
            nums = [float(v) for v in re.findall(r'-?\d+\.?\d*', e.get('d', ''))]
            xs, ys = nums[0::2], nums[1::2]
            if not xs: continue
            cx, cy = (min(xs) + max(xs)) / 2 / U, (min(ys) + max(ys)) / 2 / U
            if x0 + 0.1 < cx < x1 - 0.1 and y0 + 0.1 < cy < y1 - 0.1:
                d = re.sub(r'(-?\d+\.?\d*),(-?\d+\.?\d*)', lambda m: '%.2f,%.2f' % (float(m.group(1)) - x0 * U, float(m.group(2)) - y0 * U), e.get('d'))
                out.append((e.get('id', ''), e.get('{%s}label' % INK) or e.get('id', ''), d))
    return out
def geom_d(geom, x0, y0, tol=1.5, sharpen=False):
    polys = [geom] if geom.geom_type == 'Polygon' else list(geom.geoms)
    ds, nodes = [], 0
    for pg in polys:
        if pg.is_empty or pg.area < 0.01: continue
        for ring in [pg.exterior] + list(pg.interiors):
            P = (np.array(ring.coords)[:-1] - [x0, y0]) * U
            if len(P) < 4: continue
            P = CF._resample(P, 2.0)
            segs = CF.fit_closed(P, tol=tol, sharpen=sharpen); nodes += len(segs); ds.append(CF.to_d(segs))
    return ' '.join(ds), nodes
def write_piece(name, colour, geom, note, sharpen=False, tol=1.5):
    geom = geom.difference(LAMPS)
    gx0, gy0, gx1, gy1 = geom.bounds
    x0, y0 = np.floor(gx0 * 100) / 100 - 0.05, np.floor(gy0 * 100) / 100 - 0.05
    x1, y1 = np.ceil(gx1 * 100) / 100 + 0.05, np.ceil(gy1 * 100) / 100 + 0.05
    x0 = max(x0, -0.1)
    d, nodes = geom_d(geom, x0, y0, tol=tol, sharpen=sharpen)
    W, H = x1 - x0, y1 - y0
    hl = holes_in(x0, y0, x1, y1)
    s = ['<?xml version="1.0" encoding="UTF-8"?>',
         '<!-- %s: %s Page origin on the board x %.3fin, y %.3fin (from the board top). 300 units = 1 in. Made by game_scripts/backgrounds/build.py - rerun it rather than editing. -->' % (name, note, x0, y0),
         '<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="%.3fin" height="%.3fin" viewBox="0 0 %.1f %.1f">' % (W, H, W * U, H * U),
         '<g inkscape:groupmode="layer" id="%s" inkscape:label="%s">' % (colour, colour),
         '<path id="%s" inkscape:label="%s - %s" fill="%s" fill-rule="evenodd" d="%s"/>' % (re.sub(r'\W+', '-', name.lower()), name.replace(' background', ''), colour, PAL[colour], d),
         '</g>', '<g inkscape:groupmode="layer" id="holes" inkscape:label="holes (registration)">']
    for i, (hid, hlab, hd) in enumerate(hl):
        s.append('<path id="mark-%d" inkscape:label="%s" fill="none" stroke="#0077ff" stroke-width="1.5" d="%s"/>' % (i + 1, hlab.split('_')[-1], hd))
    s += ['</g>', '</svg>', '']
    open(os.path.join('stencils', name + '.svg'), 'w').write('\n'.join(s))
    print('  %-26s %-6s %5.2f x %5.2fin  origin %.2f, %.2f  nodes %d  marks %d' % (name, colour, W, H, x0, y0, nodes, len(hl)))
    return name + '.svg', x0, y0

# pieces whose inside is cream (left unpainted): the backgrounds stop just inside their outline
HOLLOW = ['UL A 10 points', 'UR B 10 points', 'CL C 10 points', 'CR D 10 points', 'LL sling', 'LR sling',
          'CL On purple', 'CR On green']
INSET = 0.025        # how far a background runs in under the outline of a hollow piece, inches
def silhouette(piece, dpi=200):
    """filled outline of a placed piece (all its paint layers), board inches"""
    r = ET.parse(MASTER).getroot()
    for g in r:
        if (g.get('{%s}label' % INK) or '') not in PAINT: g.set('style', 'display:none'); continue
        for sub in g:
            if (sub.get('{%s}label' % INK) or '') != piece: sub.set('style', 'display:none')
    png = _svg2png(ET.tostring(r), int(CFG['board_w_in'] * dpi), int(BH * dpi))
    a = (np.asarray(Image.open(io.BytesIO(png)).convert('RGBA'))[:, :, 3] > 100).astype(np.uint8)
    cs, _ = cv2.findContours(a, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return unary_union([Polygon(c[:, 0, :] / dpi).buffer(0) for c in cs if len(c) > 8])
inner = unary_union([silhouette(p).buffer(-INSET) for p in HOLLOW]).simplify(0.004)
def open_cream(g): return g.difference(inner)

uncovered = ~fg & ~bg_blue
def sliver_fill(g, reach=0.05):
    """g + the uncovered pixels within `reach` of it: closes hairline gaps to the pieces next to it"""
    m = np.zeros((PH, PW), np.uint8)
    for pg in ([g] if g.geom_type == 'Polygon' else list(g.geoms)):
        if pg.is_empty: continue
        cv2.fillPoly(m, [np.int32(np.array(pg.exterior.coords) * DPI)], 1)
        for h in pg.interiors: cv2.fillPoly(m, [np.int32(np.array(h.coords) * DPI)], 0)
    near = cv2.dilate(m, disk(reach)).astype(bool) & uncovered & ~m.astype(bool)
    return unary_union([g, to_geom(near | m.astype(bool), sigma=1.0)]).buffer(0.01).buffer(-0.01)

placed = []
# 1 pop discs: NOT painted - the discs round the pops, the pop centres and the area round the CC
#   monkeys are all stained wood (Doug, 2026-12-02), so they are left open. Their circles (R 2.09in
#   round each pop, measured) are still worked out: the backgrounds next to them stop on them.
POPS = [(7.01, 12.667), (11.235, 12.665), (4.215, 16.28), (14.005, 16.23)]
R_DISC = 2.09 + 0.03     # measured 2.09in; +0.03in so it runs under the blue next to it
R_POP = 1.36             # pop outer ring: centreline R 1.368in, 0.042in wide -> brown runs under it
circles = unary_union([Point(c).buffer(R_DISC, 256) for c in POPS])
exact = unary_union([Point(c).buffer(2.09, 256) for c in POPS])
pops = unary_union([Point(c).buffer(R_POP, 256) for c in POPS])
hull = Polygon([POPS[2], POPS[0], (9.12, 10.9), POPS[1], POPS[3], (12.6, 18.0), (5.7, 18.0)])   # pop centres, under the inlanes' red point, down beside the 50 points circle
wood = hull.difference(exact)            # the stained wood between the discs (monkeys) - kept open
mid = grow_under_fg(is_('brown'), 0.3, box(2, 10.5, 16.3, 18.6))
mid_g = to_geom(clean(mid)).intersection(hull)     # (only used to keep the CC blue out of the wood)
discs_edge = exact

# 2 dome round the Gottlieb logo: NOT painted - stained wood (Doug, 2026-12-02). Its shape (circle
#   centre 9.132, 34.860, R 3.905 + straight sides along the 50 points bands) is kept open in the others.
CXD, CYD, RD = 9.132, 34.860, 3.905
band = piece_layer_cover('LL 50 points', 'yellow') | piece_layer_cover('LR 50 points', 'yellow')
ys, xl, xr = [], [], []
for yy in np.arange(CYD + 0.1, 37.6, 0.05):
    row = band[int(yy * DPI)]; c = int(CXD * DPI)
    L = np.nonzero(row[:c])[0]; Rr = np.nonzero(row[c:])[0]
    if len(L) and len(Rr): ys.append(yy); xl.append(L.max() / DPI); xr.append((c + Rr.min()) / DPI)
ys = np.array(ys); aL = np.polyfit(ys, xl, 1); aR = np.polyfit(ys, xr, 1)
Y0, Y1, OUT = CYD, 38.5, 0.10          # sides pushed 0.10in out so they run under the bands
Y0 = 32.9   # sides start above the sling corners, so the brown reaches the band edge there too
side = Polygon([(np.polyval(aL, Y0) - OUT, Y0), (np.polyval(aR, Y0) + OUT, Y0), (np.polyval(aR, Y1) + OUT, Y1), (np.polyval(aL, Y1) - OUT, Y1)])
top = CYD - RD - 0.1
strip = Polygon([(np.polyval(aL, top) - OUT, top), (np.polyval(aR, top) + OUT, top), (np.polyval(aR, Y1) + OUT, Y1), (np.polyval(aL, Y1) - OUT, Y1)])
dome = open_cream(sliver_fill(unary_union([Point(CXD, CYD).buffer(RD, 256), side]).intersection(strip), reach=0.10))
# bottom: the brown stops on the straight line between the two band ends (below it is stained wood)
bandg = to_geom(band)
def band_end(sign):
    """lowest band pixel next to the brown (within 0.25in of the fitted side line)"""
    a = aL if sign < 0 else aR
    yy, xx = np.nonzero(band); xs_line = np.polyval(a, yy / DPI)
    k = (np.abs(xx / DPI - xs_line) < 0.25) & ((xx / DPI - CXD) * sign > 0)
    i = np.argmax(yy[k]); return xx[k][i] / DPI, yy[k][i] / DPI
(xL, yL), (xR, yR) = band_end(-1), band_end(1)
below = Polygon([(-1, yL), (xL, yL), (xR, yR), (22, yR), (22, 43), (-1, 43)]).difference(bandg.buffer(-0.01))
dome = dome.difference(below)
print('  dome bottom: line %.3f,%.3f - %.3f,%.3f (the band ends)' % (xL, yL, xR, yR))
print('  dome sides: left x = %.3f*y %+.3f, right x = %.3f*y %+.3f (fitted on the bands, rows %.2f-%.2f)' % (aL[0], aL[1], aR[0], aR[1], ys[0], ys[-1]))
WOOD = unary_union([exact, dome, wood])     # stained wood: no background runs into it
# lamp insert holes (Doug, 2026-12-08): no paint over them. Board inches, centre x, y and diameter,
#   the same circles as the registration holes in the pieces named.
LAMPS = unary_union([Point(x, y).buffer(d / 2, 256) for x, y, d in [
    (6.6107, 29.7514, 1.216), (11.6317, 29.7266, 1.200),    # LC monkeys holes 1 / 2 (under the coconuts)
    (1.7406, 25.7014, 1.057), (16.4983, 25.6902, 1.040),    # LL / LR special when lit, hole 1
    (7.6230, 16.8720, 1.009), (10.6333, 16.8597, 1.009),    # CC 50 points holes 1 / 2
]])

# 3 CC blue: dropped (Doug, 2026-12-09) - the colour trace was poor (cut straight at its box, ran
#   onto the 50 points rim and the blonde girl's hair). To be redrawn.

# 4 grass
lim = box(0, 18.0, 20.25, 24.8)
seed = is_('green') & lim & ~fg
grass = open_cream(sliver_fill(to_geom(clean(grow_under_fg(seed, 0.3, lim), open_in=0.04), sigma=2.0))).difference(WOOD).simplify(0.01)
placed.append(write_piece('CC grass background', 'green', grass, 'the green grass behind the girls, edge as on the board, running under the pieces on top.', tol=4.0))

# 5 lagoon
lim = box(0, 24.6, 18.3, 32.0)
seed = (is_('blue') | is_('white')) & lim & ~fg
seed = clean(seed & ~is_('white') | (is_('white') & cv2.dilate(is_('blue').astype(np.uint8), disk(0.08)).astype(bool) & lim & ~fg), min_area_in2=0.1)
lagoon = to_geom(clean(grow_under_fg(seed, 0.3, lim), open_in=0.04, min_area_in2=0.1, fill_holes_in2=3.0), sigma=2.0)
lagoon = open_cream(sliver_fill(lagoon)).difference(WOOD).simplify(0.01)
# LC lagoon background is no longer written here (2026-12-09): Doug hand-edited it, and
#   game_scripts/lagoon/build.py now makes its shoreline, the water outside the slings and the cream.
#   Its placement row is kept as it is.
# placed.append(write_piece('LC lagoon background', 'blue', lagoon, '...', tol=4.0))

# 6 sand / yellow: lower half from under the grass to under the bands, board edge to the art edge
sand = open_cream(Polygon([(0, 20.6), (18.18, 20.6), (18.18, 31.9), (0, 31.9)])).difference(WOOD).simplify(0.005)
placed.append(write_piece('LC sand background', 'yellow', sand, 'the yellow under the lower half: from under the grass to under the 50 points bands, board edge (x 0) to the art edge (x 18.18in). Every piece on top covers its edges; open (cream) inside the panels and slings, and open over the wood dome round the logo.', tol=2.0))

# 7 CC diamonds (not a background): the yellow + red stripes that close the blue where two pop
#   discs nearly touch, beside the CC monkeys (UL-CL pops on the left, UR-CR on the right). Each
#   stripe pair sits in the throat between the two discs: its long sides are the disc edges (true
#   circles, R 2.09in - the black there lies just outside it, 2.09-2.12in), its ends and the yellow/red divider are straight lines parallel to the line
#   through the two pop centres. Where the lines are comes from the paint in the photo (each
#   colour's extent across the throat). Black outline 0.030in outside, divider 0.030in, colour runs
#   0.013in under the black.
from shapely.geometry import box as sbox, LineString
from shapely import affinity
def fit_square(colour, cx, cy, w=0.45):
    m = is_(colour) & box(cx - w, cy - w, cx + w, cy + w) & ~fg
    m = clean(m, open_in=0.02, min_area_in2=0.02, fill_holes_in2=0.05).astype(np.uint8)
    n, lb, st, cen = cv2.connectedComponentsWithStats(m, 8)
    i = 1 + int(np.argmax(st[1:, 4])); ys, xs = np.nonzero(lb == i)
    return np.c_[xs, ys] / DPI
KEY, TRAP = 0.030, 0.013
squares, blacks = [], []
for (cx, cy), (i1, i2) in [((5.42, 14.34), (0, 2)), ((12.78, 14.33), (1, 3))]:
    c1, c2 = np.array(POPS[i1]), np.array(POPS[i2]); u = (c2 - c1) / np.linalg.norm(c2 - c1); nv = np.array([-u[1], u[0]])
    M = (c1 + c2) / 2
    if nv @ (np.array([cx, cy]) - M) < 0: nv = -nv          # n points from the blue towards the monkeys? decided below
    ext = {}
    for col in ('yellow', 'red'):
        s_ = (fit_square(col, cx, cy) - M) @ nv; ext[col] = (np.percentile(s_, 2), np.percentile(s_, 98))
    if ext['yellow'][0] > ext['red'][0]: nv = -nv; ext = {k: (-v[1], -v[0]) for k, v in ext.items()}
    s0, s2 = ext['yellow'][0] + KEY, ext['red'][1] - KEY; s1 = (ext['yellow'][1] + ext['red'][0]) / 2   # ends pulled in by the black width (the photo's blurred colour reaches into the black)
    def slab(a, b, L=1.0):
        P = [M + a * nv - L * u, M + a * nv + L * u, M + b * nv + L * u, M + b * nv - L * u]; return Polygon(P)
    gap = slab(-3, 3).difference(unary_union([Point(c).buffer(2.09 + KEY, 256) for c in (c1, c2)]))   # the black sides sit on the disc edge (R 2.09-2.12in)
    whole = slab(s0, s2).intersection(gap)
    whole = max(whole.geoms, key=lambda g: g.area) if whole.geom_type != 'Polygon' else whole
    side = 'left' if cx < 9.1 else 'right'
    for col, (a_, b_) in (('yellow', (s0 - TRAP, s1 + KEY / 2 - TRAP)), ('red', (s1 - KEY / 2 + TRAP, s2 + TRAP))):
        part = slab(a_, b_).intersection(whole.buffer(TRAP, join_style=2))
        squares.append((col, part, side))
    outline = whole.buffer(KEY, join_style=2).difference(whole)
    divider = slab(s1 - KEY / 2, s1 + KEY / 2).intersection(whole.buffer(KEY / 2, join_style=2))
    blacks.append((side, unary_union([outline, divider])))
    w_ = [whole.intersection(slab(s0, s1)), whole.intersection(slab(s1, s2))]
    print('  diamond %s: yellow %.3fin, red %.3fin across, throat %.3f-%.3fin wide' % (side, s1 - s0, s2 - s1,
          *sorted([2 * 0 + np.linalg.norm(c2 - c1) - 2 * np.sqrt(max(0, 2.09 ** 2 - v ** 2)) for v in (s0, s2)])))
allsq = unary_union([sq for _, sq, _ in squares] + [b for _, b in blacks])
gx0, gy0, gx1, gy1 = allsq.buffer(0.3).bounds
dx0, dy0 = np.floor(gx0 * 100) / 100, np.floor(gy0 * 100) / 100
def poly_d(g, x0, y0):
    """straight ends and divider stay single lines, disc sides become arcs (curve fit, sharp corners kept)"""
    return geom_d(g, x0, y0, tol=0.5, sharpen=True)[0]
W, H = np.ceil(gx1 * 100) / 100 - dx0, np.ceil(gy1 * 100) / 100 - dy0
s = ['<?xml version="1.0" encoding="UTF-8"?>',
     '<!-- CC diamonds: the yellow and red stripes in the throats where the pop discs meet, left and right of the CC monkeys. Page origin on the board x %.3fin, y %.3fin (from the board top). 300 units = 1 in. Made by game_scripts/backgrounds/build.py. -->' % (dx0, dy0),
     '<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="%.3fin" height="%.3fin" viewBox="0 0 %.1f %.1f">' % (W, H, W * U, H * U)]
for col in ('yellow', 'red'):
    s.append('<g inkscape:groupmode="layer" id="%s" inkscape:label="%s">' % (col, col))
    for c2, sq, nm in squares:
        if c2 == col:
            s.append('<path id="%s-%s" inkscape:label="%s stripe - %s" fill="%s" d="%s"/>' % (col, nm, nm, col, PAL[col], poly_d(sq, dx0, dy0)))
    s.append('</g>')
s.append('<g inkscape:groupmode="layer" id="black" inkscape:label="black">')
for nm, part in blacks:
    s.append('<path id="black-%s" inkscape:label="%s outline - black" fill="%s" fill-rule="evenodd" d="%s"/>' % (nm, nm, PAL['black'], poly_d(part, dx0, dy0)))
s += ['</g>', '<g inkscape:groupmode="layer" id="holes" inkscape:label="holes (registration)">']
for i, (hid, hlab, hd) in enumerate(holes_in(dx0, dy0, dx0 + W, dy0 + H)):
    s.append('<path id="mark-%d" inkscape:label="%s" fill="none" stroke="#0077ff" stroke-width="1.5" d="%s"/>' % (i + 1, hlab.split('_')[-1], hd))
s += ['</g>', '</svg>', '']
open('stencils/CC diamonds.svg', 'w').write('\n'.join(s))
print('  CC diamonds  %.2f x %.2fin  origin %.2f, %.2f' % (W, H, dx0, dy0))
diamonds_row = ('CC diamonds.svg', dx0, dy0)

# ---------------------------------------------------------------- placement rows (backgrounds first = bottom)
rows = list(csv.DictReader(open(CFG['placements'], newline='')))
fields = list(rows[0].keys())
DROPPED = ['CC pop discs background.svg', 'LC brown dome background.svg',   # wood, no longer pieces
           'CC blue background.svg']   # poor trace, to be redrawn
rows = [r for r in rows if r['file'] not in [p[0] for p in placed] + [diamonds_row[0]] + DROPPED]
f, x, y = diamonds_row
rows.append(dict({k: '' for k in fields}, file=f, origin_x_in='%.3f' % x, origin_y_in='%.3f' % (BH - y), rotation_deg='0', include='yes',
                 notes='game_scripts/backgrounds/build.py; top-left %.3f, %.3fin from the board top' % (x, y)))
new = [dict({k: '' for k in fields}, file=f, origin_x_in='%.3f' % x, origin_y_in='%.3f' % (BH - y), rotation_deg='0', include='yes',
            notes='game_scripts/backgrounds/build.py; top-left %.3f, %.3fin from the board top' % (x, y)) for f, x, y in placed]
with open(CFG['placements'], 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(new + rows)
print('placements updated')
