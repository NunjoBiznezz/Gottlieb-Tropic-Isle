#!/usr/bin/env python3
"""Turn a figure drawn as cut-out colours into stacked colours: each colour runs on under the
colours drawn above it, so a colour's shape no longer has to follow the shapes on top of it.

    python3 game_scripts/layered/stack_fills.py "stencils/CL dark haired girl.svg"            (in place)
    python3 game_scripts/layered/stack_fills.py "stencils/CR red girl.svg" out.svg
    python3 game_scripts/layered/stack_fills.py <svg> --order tan,yellow,red,blue,white,black (restack layers first)
    python3 game_scripts/layered/stack_fills.py <svg> --try-orders                            (score orders, write nothing)

Once a piece is stacked it is listed under "stacked" in layered.json, and layered_stencils.py cuts
each colour only where it shows (minus what is on top, plus the trap). This script is only for
converting an old cut-out piece once (or after a big change); new art is simply drawn stacked.

What it does, for every colour path (paint layers in document order = bottom to top; black stays as is):
  - what shows today is kept exactly (the picture does not change), except hairline seams: bare
    slits up to 0.01in wide inside the figure go to the colour beside them;
  - a colour runs on under the paint above it: up to half way to the next colour (or bare base)
    that is not under that paint, and at most REACH (0.06in) beyond what shows - except that an
    area it surrounds is filled whole. So tan runs on under the eyes, the lips and the red top,
    and to the middle of the outline;
  - those hidden edges are smoothed (they never show), but keep 0.005in back from anything that
    does show, so the colour never peeks out; bits that don't touch what shows are dropped;
  - with --order the layers are restacked first (e.g. white highlights on top of the tan, so the
    tan needs no holes for them); the picture is the same, because what shows is kept.
Only stretches that change are redrawn; curves of edges that show are kept node for node
(splice from trace_figure/splice_keep.py). Needs numpy, opencv, scipy, shapely, svgpathtools, potracer.
"""
import os, re, sys, json, argparse, itertools
import numpy as np, cv2
from scipy import ndimage as ndi
HERE = os.path.dirname(os.path.abspath(__file__)); GAME = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(GAME, 'scripts')); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(GAME, 'game_scripts', 'trace_figure'))
from shapely.geometry import Polygon
from shapely.ops import unary_union
from layered_stencils import path_geom
import splice_keep
from splice_keep import splice
from hands_splice import fit_poly as _fit_poly
FIT_TOL = 1.3            # units: curve fit tolerance for redrawn stretches (0.004in)
splice_keep.fit_poly = lambda Q: _fit_poly(Q, E=FIT_TOL)   # looser than the default 0.9: these edges are hidden

S = 2                    # raster px per unit (300 units = 1in)
U = 300.0
KEEP_BACK = 0.005 * U * S  # hidden edges stay this far from colour that shows (px)
SMOOTH = 6.0             # px: blur per smoothing step of the hidden edges
SMOOTH_STEPS = 8
REACH = 0.06 * U * S      # px: how far a colour runs on under the paint above it (beyond holes it surrounds)
CLOSE = 12               # px: gaps up to twice this under the paint above are bridged
NOISE = 1
SEAM = 3.0               # px half-width: bare slits up to 0.01in wide inside a figure are seams, not gaps

def rast(g, H, W):
    m = np.zeros((H, W), np.uint8)
    for p in getattr(g, 'geoms', [g]):
        if p.is_empty or p.geom_type != 'Polygon': continue
        rings = [np.round((np.asarray(r.coords) * S - 0.5) * 16).astype(np.int32) for r in [p.exterior] + list(p.interiors)]
        t = np.zeros_like(m); cv2.fillPoly(t, rings, 1, lineType=cv2.LINE_8, shift=4); m |= t
    return m.astype(bool)

def layer_spans(txt):
    """[(start, end, label)] of the top-level Inkscape layers, by matching <g> nesting"""
    out = []
    for lm in re.finditer(r'<g\b[^>]*?inkscape:groupmode="layer"[^>]*>', txt, re.S):
        depth, i = 1, lm.end()
        for tm in re.finditer(r'<g\b[^>]*?(/?)>|</g>', txt[lm.end():], re.S):
            if tm.group(0).startswith('</'): depth -= 1
            elif not tm.group(1): depth += 1
            if depth == 0: i = lm.end() + tm.end(); break
        lab = re.search(r'inkscape:label="([^"]*)"', lm.group(0))
        out.append((lm.start(), i, lab.group(1) if lab else ''))
    return [s for s in out if not any(o[0] < s[0] < o[1] for o in out)]   # top level only

def restack(txt, order, cols):
    """put the paint layers in the given order (other layers keep their places)"""
    sp = [s for s in layer_spans(txt) if s[2] in cols]
    labs = [s[2] for s in sp]
    want = [l for l in order if l in labs] + [l for l in labs if l not in order]
    if want == labs: return txt
    blocks = {s[2]: txt[s[0]:s[1]] for s in sp}
    out, last = [], 0
    for s, lab in zip(sp, want):
        out.append(txt[last:s[0]]); out.append(blocks[lab]); last = s[1]
    return ''.join(out) + txt[last:]

def read(txt, cols):
    """[(layer, path id, d, fill-rule)] for the paint layers in document order"""
    out = []
    for a, b, lab in layer_spans(txt):
        if lab not in cols: continue
        for pm in re.finditer(r'<path\b[^>]*>', txt[a:b], re.S):
            t = pm.group(0)
            if re.search(r'display\s*:\s*none', t): continue
            pid = re.search(r'\bid="([^"]*)"', t).group(1)
            d = re.search(r'\sd="([^"]*)"', t, re.S).group(1)
            out.append((lab, pid, d, 'evenodd' if 'evenodd' in t else 'nonzero'))
    return out

def plan(paths, R, vis_label, H, W, top_fixed):
    """new masks. paths: [(layer, pid, ...)] in NEW order; vis_label: index (into paths) of the colour
    showing at each pixel (-1 = bare), from the old picture."""
    layers = []
    for lab, *_ in paths:
        if lab not in layers: layers.append(lab)
    rank = {l: i for i, l in enumerate(layers)}
    prank = np.array([rank[p[0]] for p in paths] + [-1])          # last entry: bare
    vl = prank[vis_label]                                          # layer rank showing at each px (-1 bare)
    u8 = lambda x: x.astype(np.uint8)
    disk = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r) + 1, 2 * int(r) + 1))
    dist = lambda m: cv2.distanceTransform(u8(~m), cv2.DIST_L2, 5)
    NEW = {}
    for L in layers:
        idx = [i for i, p in enumerate(paths) if p[0] == L]
        if L in top_fixed:
            for i in idx: NEW[i] = R[paths[i][1]]
            continue
        r = rank[L]
        visL = vl == r
        above = vl > r                                             # covered by paint drawn above
        others = ~visL & ~above                                    # lower colours and bare: L must not show there
        dL, dO = dist(visL), dist(others)
        allowed = above & (dO > KEEP_BACK)
        blob = visL | (above & (dL < dO) & (dL < REACH))
        # an area under the paint above that this colour surrounds is filled whole (no hole to keep)
        holes = ndi.binary_fill_holes(blob) & ~blob
        n, lb = cv2.connectedComponents(u8(holes), connectivity=4)
        if n > 1:
            bad = np.unique(lb[holes & ~allowed]); fill = holes & ~np.isin(lb, bad)
            blob |= fill
        # make the hidden edges as short and smooth as they can be: close gaps, then shrink the
        # outline like a rubber band (repeated blur), always keeping what shows and staying clear
        # of what must not show
        new = visL | (cv2.morphologyEx(u8(blob), cv2.MORPH_CLOSE, disk(CLOSE)).astype(bool) & allowed)
        for _ in range(SMOOTH_STEPS):
            new = visL | ((cv2.GaussianBlur(new.astype(np.float32), (0, 0), SMOOTH) > 0.5) & allowed)
        # drop parts that don't touch anything of this colour that shows
        n, lb = cv2.connectedComponents(u8(new), connectivity=8)
        good = np.unique(lb[visL]); new = np.isin(lb, good[good > 0])
        # share it out between this layer's paths: nearest path that shows
        if len(idx) == 1:
            NEW[idx[0]] = new
        else:
            ds = np.stack([dist(vis_label == i) for i in idx])
            own = np.argmin(ds, 0)
            for k, i in enumerate(idx): NEW[i] = new & (own == k)
    return NEW

def score(NEW):
    """outline length in inches (fewer, smoother outlines = simpler art)"""
    tot = 0.0
    for m in NEW.values():
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        tot += sum(cv2.arcLength(c, True) for c in cs)
    return tot / S / U

def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('svg'); ap.add_argument('out', nargs='?')
    ap.add_argument('--order', help='paint layers bottom to top, comma separated (default: as in the file)')
    ap.add_argument('--try-orders', action='store_true', help='score every order of the colour layers under the top one')
    ap.add_argument('--fixed', default='black', help='layers left exactly as drawn (comma separated; default black)')
    a = ap.parse_args()
    txt = open(a.svg).read()
    m = re.search(r'viewBox="([\d.\s-]+)"', txt); vb = [float(v) for v in m.group(1).split()]
    W, H = int(round(vb[2] * S)), int(round(vb[3] * S))
    pal = os.path.join(GAME, 'palette.json')
    cols = list(json.load(open(pal))['colors'])
    fixed = set(a.fixed.split(','))
    old = read(txt, cols)
    R = {pid: rast(path_geom(d, fr), H, W) for lab, pid, d, fr in old}
    # what shows now: top-most path wins (old order)
    vis_old = np.full((H, W), -1, np.int32)
    for i, (lab, pid, d, fr) in enumerate(old): vis_old[R[pid]] = i
    # hairline seams: bare slits inside the figure no wider than SEAM (left over from tracing, e.g.
    # round the red streaks on the skirt) are not meant to show - give them to the colour beside
    # them, so the colours under can run across them
    bare = (vis_old == -1).astype(np.uint8)
    n, lb = cv2.connectedComponents(bare, connectivity=4)
    if n > 1:
        dtb = cv2.distanceTransform(bare, cv2.DIST_L2, 5)
        mx = ndi.maximum(dtb, lb, np.arange(n))
        edge = np.zeros(n, bool)
        for arr in (lb[0], lb[-1], lb[:, 0], lb[:, -1]): edge[np.unique(arr)] = True
        seam = (mx <= SEAM) & ~edge; seam[0] = False
        sm = seam[lb]
        if sm.any():
            _, near = cv2.distanceTransformWithLabels(1 - (vis_old >= 0).astype(np.uint8), cv2.DIST_L2, 5,
                                                      labelType=cv2.DIST_LABEL_PIXEL)
            ys, xs = np.nonzero(vis_old >= 0)
            lab_of = np.zeros(near.max() + 1, np.int32); lab_of[near[ys, xs]] = vis_old[ys, xs]
            vis_old[sm] = lab_of[near[sm]]
            print(f'  {int(seam.sum())} hairline seams filled ({sm.sum() / S / S / U / U:.4f} in2)')
    pid_ix = {p[1]: i for i, p in enumerate(old)}

    def with_order(order):
        paths = sorted(old, key=lambda p: (order.index(p[0]), pid_ix[p[1]]))
        remap = np.array([paths.index(old[i]) for i in range(len(old))] + [-1])
        return paths, remap[vis_old]

    layers = []
    for p in old:
        if p[0] not in layers: layers.append(p[0])
    if a.try_orders:
        top = [l for l in layers if l in fixed]; rest = [l for l in layers if l not in fixed]
        res = []
        for perm in itertools.permutations(rest):
            order = list(perm) + top
            paths, vl = with_order(order)
            res.append((score(plan(paths, R, vl, H, W, fixed)), order))
        res.sort()
        cur = next(s for s, o in res if o == [l for l in layers if l not in fixed] + top)
        print(f'as drawn now ({", ".join(layers)}): {cur:.1f}in of outline')
        for s, o in res[:8]: print(f'  {s:7.1f}in  {", ".join(o)}')
        return
    order = a.order.split(',') if a.order else layers
    paths, vl = with_order(order)
    NEW = plan(paths, R, vl, H, W, fixed)
    txt = restack(txt, order, cols)
    report = {}
    disk = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r) + 1, 2 * int(r) + 1))
    for i, (lab, pid, d, fr) in enumerate(paths):
        if lab in fixed: continue
        o, n = R[pid], NEW[i]
        ch = cv2.morphologyEx((o ^ n).astype(np.uint8), cv2.MORPH_OPEN, disk(NOISE)).astype(bool)
        if ch.sum() < 4: report[pid] = 'unchanged'; continue
        zone = cv2.dilate(ch.astype(np.uint8), disk(4 * S)).astype(bool)
        cs, _ = cv2.findContours(zone.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        zp = unary_union([Polygon(c[:, 0, :] / S).buffer(0) for c in cs if len(c) >= 3])
        m2 = np.where(zone, n, o)
        pt = re.search(r'<path\b[^>]*\bid="%s"[^>]*>' % re.escape(pid), txt, re.S)
        dm = re.search(r'\sd="([^"]*)"', pt.group(0), re.S)
        d2, nn = splice(dm.group(1), m2, zp, S)
        if nn is None: report[pid] = 'unchanged'; continue
        t2 = pt.group(0)[:dm.start(1)] + d2 + pt.group(0)[dm.end(1):]
        t2 = re.sub(r'\s*sodipodi:nodetypes="[^"]*"', '', t2)
        if 'fill-rule' not in t2: t2 = t2.replace('<path', '<path fill-rule="evenodd"', 1)
        txt = txt[:pt.start()] + t2 + txt[pt.end():]
        report[pid] = f'{lab}: {o.sum() / S / S / U / U:.2f} -> {n.sum() / S / S / U / U:.2f} in2, {nn} segments'
        print(f'  {pid}: {report[pid]}', flush=True)
    open(a.out or a.svg, 'w').write(txt)
    print(f'written {a.out or a.svg} (layers bottom to top: {", ".join(order)})')

if __name__ == '__main__':
    main()
