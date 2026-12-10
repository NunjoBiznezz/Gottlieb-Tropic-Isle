# Replace an SVG path's shape inside a zone with a traced raster mask, keeping every original
# segment that still lies on the new outline (whole subpaths outside the zone are kept verbatim).
# Used by fills_follow_black.py.
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "monkeys"))
from hands_splice import trace_mask, polys, xor_all, fit_poly, seg_d
from svgpathtools import parse_path
from shapely.geometry import Polygon, LineString
from shapely.ops import unary_union

STEP = 0.5

def _samples(sub):
    pts, idx, start = [], [], []
    for k, seg in enumerate(sub):
        n = max(2, int(seg.length() / STEP) + 1)
        start.append(len(pts))
        for j in range(n):
            z = seg.point(j / n); pts.append((z.real, z.imag))
    return pts, start

def _fmt(segs):
    s = 'M %.2f %.2f' % (segs[0][1][0].real, segs[0][1][0].imag); last = segs[0][1][0]
    for t, p in segs:
        if abs(p[0] - last) > 0.05: s += ' L %.2f %.2f' % (p[0].real, p[0].imag)
        if t == 'L': s += ' L %.2f %.2f' % (p[1].real, p[1].imag)
        else: s += ' C %.2f %.2f %.2f %.2f %.2f %.2f' % (p[1].real, p[1].imag, p[2].real, p[2].imag, p[3].real, p[3].imag)
        last = p[-1]
    return s + ' Z'

def _ring(C, lut, subs, info):
    n = len(C)
    tag = [lut.get(c) for c in C]   # (sid, g)
    # full original segments contained in the ring, as (ring pos a, ring pos b, sid, k, reversed)
    full = []
    def seglen(sid, k):
        pts, start = info[sid]; ns = len(subs[sid])
        return (start[k+1] if k+1 < ns else len(pts)) - start[k]
    for a in range(n):
        t = tag[a]
        if t is None: continue
        sid, g = t; pts, start = info[sid]; M = len(pts); ns = len(subs[sid])
        if g not in start: continue
        k = start.index(g)
        for kk, dirn, rev in ((k, 1, False), ((k - 1) % ns, -1, True)):
            L = seglen(sid, kk)
            if L >= n: continue
            if all(tag[(a + x) % n] == (sid, (g + dirn * x) % M) for x in range(1, L + 1)):
                full.append((a, (a + L) % n, sid, kk, rev))
    if not full:
        # closed traced ring: start at its sharpest turn (or anywhere) and fit in two halves
        P = np.array(C, float); m = len(P)
        if m < 4: return []
        a = (np.roll(P, -3, 0) - P); b = (P - np.roll(P, 3, 0))
        ang = np.abs(np.angle((a[:, 0] + 1j*a[:, 1]) / (b[:, 0] + 1j*b[:, 1] + 1e-12)))
        i0 = int(np.argmax(ang)); C = C[i0:] + C[:i0]; h = m // 2
        return fit_poly(C[:h + 1]) + fit_poly(C[h:] + [C[0]])
    # choose non-overlapping segments greedily in ring order, starting at the first one
    full.sort()
    a0 = full[0][0]
    rot = lambda p: (p - a0) % n
    chosen, pos = [], 0
    for f in sorted(full, key=lambda f: rot(f[0])):
        ra, rb = rot(f[0]), rot(f[1])
        if rb == 0: rb = n
        if ra >= pos and rb > ra:
            chosen.append((ra, rb, f)); pos = rb
    segs = []; Cr = C[a0:] + C[:a0] + [C[a0]]
    cur = 0
    for ra, rb, f in chosen:
        if ra > cur:
            segs += fit_poly(Cr[cur:ra + 1])
        sid, k, rev = f[2], f[3], f[4]
        segs.append(seg_d(subs[sid][k], rev)); cur = rb
    if cur < n:
        segs += fit_poly(Cr[cur:n + 1])
    return segs

def splice(d_old, newmask, zone, S=2):
    """newmask: raster (S px per unit) of the wanted fill; only used inside zone (shapely polygon)."""
    subs = [list(s) for s in parse_path(d_old).continuous_subpaths()]
    lut, info, keep, touched = {}, {}, [], []
    for sid, sub in enumerate(subs):
        pts, start = _samples(sub); info[sid] = (pts, start)
        for g, p in enumerate(pts): lut[p] = (sid, g)
        hit = LineString(pts + pts[:1]).intersects(zone) or Polygon(pts).buffer(0).intersects(zone)
        (touched if hit else keep).append(sid)
    if not touched: return d_old, None
    Gold = xor_all([info[s][0] for s in touched])
    Gnew = trace_mask(newmask, S)
    G = unary_union(polys(Gold.difference(zone)) + polys(Gnew.intersection(zone)))
    ds = []; nn = 0
    for sid in keep:
        segs = [seg_d(sg, False) for sg in subs[sid]]; ds.append(_fmt(segs)); nn += len(segs)
    for pg in polys(G):
        if pg.area < 3: continue
        for r in [pg.exterior] + list(pg.interiors):
            if Polygon(r).area < 3: continue
            segs = _ring([tuple(c) for c in r.coords[:-1]], lut, subs, info)
            if segs: ds.append(_fmt(segs)); nn += len(segs)
    return ' '.join(ds), nn
