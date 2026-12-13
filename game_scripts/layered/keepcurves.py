"""keepcurves.py - cut an SVG path with shapely and write the result back keeping the drawn curves.

A path is sampled densely (every 0.5 units) and every sample remembers which curve of the path it
came from. After the area is cut (difference, intersection ...) each outline of the result is
written back: stretches that are still whole original curves are copied as those curves (same
nodes as drawn), only the new stretches are curve-fitted. No extra packages (uses curvefit.py).

    subs = parse(d)                      # [(segments, closed)] per subpath
    g, lut = geom(d, rule)               # shapely area + sample lookup
    d2, kept, fitted = write(g2, lut)    # path data of the cut area g2
"""
import math, re
import numpy as np
from shapely.geometry import Polygon, LinearRing
from shapely.ops import unary_union
import curvefit as CF

STEP = 0.5
TOK = re.compile(r'[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?')

def _arc(p0, rx, ry, phi, fa, fs, p1, n=24):
    """an SVG arc as points (endpoint form), for straight pieces"""
    x1, y1 = p0; x2, y2 = p1
    if rx == 0 or ry == 0: return [p1]
    phi = math.radians(phi); c, s = math.cos(phi), math.sin(phi)
    dx, dy = (x1 - x2) / 2, (y1 - y2) / 2
    xp, yp = c * dx + s * dy, -s * dx + c * dy
    rx, ry = abs(rx), abs(ry); lam = xp * xp / rx / rx + yp * yp / ry / ry
    if lam > 1: rx *= math.sqrt(lam); ry *= math.sqrt(lam)
    num = rx * rx * ry * ry - rx * rx * yp * yp - ry * ry * xp * xp
    co = math.sqrt(max(0, num / (rx * rx * yp * yp + ry * ry * xp * xp))) * (-1 if fa == fs else 1)
    cxp, cyp = co * rx * yp / ry, -co * ry * xp / rx
    cx, cy = c * cxp - s * cyp + (x1 + x2) / 2, s * cxp + c * cyp + (y1 + y2) / 2
    ang = lambda u, v: math.atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1])
    t1 = ang((1, 0), ((xp - cxp) / rx, (yp - cyp) / ry))
    dt = ang(((xp - cxp) / rx, (yp - cyp) / ry), ((-xp - cxp) / rx, (-yp - cyp) / ry))
    if not fs and dt > 0: dt -= 2 * math.pi
    elif fs and dt < 0: dt += 2 * math.pi
    out = []
    for k in range(1, n + 1):
        t = t1 + dt * k / n
        out.append((cx + rx * math.cos(t) * c - ry * math.sin(t) * s, cy + rx * math.cos(t) * s + ry * math.sin(t) * c))
    out[-1] = p1
    return out

def parse(d):
    """SVG path data -> [(segments, closed)]; a segment is ('L', p0, p1) or ('C', p0, c1, c2, p1)
    in absolute coordinates (Q/T become cubics, arcs straight pieces)"""
    tok = TOK.findall(d); i = 0; cmd = None
    subs = []; cur = []; pos = start = (0.0, 0.0); lastc = lastq = None
    def nxt():
        nonlocal i; v = float(tok[i]); i += 1; return v
    def finish(closed):
        nonlocal cur
        if cur:
            if math.dist(cur[-1][-1], cur[0][1]) > 1e-6: cur.append(('L', cur[-1][-1], cur[0][1]))
            subs.append((cur, closed))
        cur = []
    while i < len(tok):
        if re.match(r'[A-Za-z]', tok[i]): cmd = tok[i]; i += 1
        rel = cmd.islower(); C = cmd.upper(); ox, oy = pos if rel else (0.0, 0.0)
        if C == 'Z':
            finish(True); pos = start; lastc = lastq = None; continue
        if C == 'M':
            finish(False); pos = start = (ox + nxt(), oy + nxt()); cmd = 'l' if rel else 'L'; lastc = lastq = None; continue
        p0 = pos
        if C == 'L': pos = (ox + nxt(), oy + nxt()); cur.append(('L', p0, pos)); lastc = lastq = None
        elif C == 'H': pos = ((pos[0] if rel else 0) + nxt(), pos[1]); cur.append(('L', p0, pos)); lastc = lastq = None
        elif C == 'V': pos = (pos[0], (pos[1] if rel else 0) + nxt()); cur.append(('L', p0, pos)); lastc = lastq = None
        elif C in 'CS':
            c1 = (ox + nxt(), oy + nxt()) if C == 'C' else ((2 * pos[0] - lastc[0], 2 * pos[1] - lastc[1]) if lastc else pos)
            c2 = (ox + nxt(), oy + nxt()); pos = (ox + nxt(), oy + nxt())
            cur.append(('C', p0, c1, c2, pos)); lastc = c2; lastq = None
        elif C in 'QT':
            q = (ox + nxt(), oy + nxt()) if C == 'Q' else ((2 * pos[0] - lastq[0], 2 * pos[1] - lastq[1]) if lastq else pos)
            pos = (ox + nxt(), oy + nxt())
            c1 = (p0[0] + 2 / 3 * (q[0] - p0[0]), p0[1] + 2 / 3 * (q[1] - p0[1]))
            c2 = (pos[0] + 2 / 3 * (q[0] - pos[0]), pos[1] + 2 / 3 * (q[1] - pos[1]))
            cur.append(('C', p0, c1, c2, pos)); lastq = q; lastc = None
        elif C == 'A':
            rx, ry, phi, fa, fs = nxt(), nxt(), nxt(), int(nxt()), int(nxt()); p = (ox + nxt(), oy + nxt())
            for q in _arc(pos, rx, ry, phi, fa, fs, p): cur.append(('L', pos, q)); pos = q
            lastc = lastq = None
    finish(False)
    return [(s, z) for s, z in subs if s]

def _seglen(s):
    return sum(math.dist(s[k], s[k + 1]) for k in range(1, len(s) - 1))

def _pt(s, t):
    if s[0] == 'L': return (s[1][0] + (s[2][0] - s[1][0]) * t, s[1][1] + (s[2][1] - s[1][1]) * t)
    a, b, c, e = s[1:]; m = 1 - t
    return tuple(m**3 * a[k] + 3 * m * m * t * b[k] + 3 * m * t * t * c[k] + t**3 * e[k] for k in (0, 1))

def _key(p): return (round(p[0], 4), round(p[1], 4))

def geom(d, rule='nonzero', lut=None, tag=0):
    """path data -> (shapely area, lut). lut maps each sample point to (tag, subpath, index); pass
    one lut for several paths (different tags) to write a cut that mixes them. Holes: evenodd =
    every nested subpath toggles; nonzero = subpaths turning the other way from the biggest one."""
    lut = {} if lut is None else lut
    lut.setdefault('_subs', {})
    rings = []
    for sid, (segs, closed) in enumerate(parse(d)):
        pts, starts = [], []
        for s in segs:
            n = max(1, int(math.dist(s[1], s[2]) / STEP)) if s[0] == 'L' else max(2, int(_seglen(s) / STEP))
            starts.append(len(pts))
            pts += [_pt(s, j / n) for j in range(n)]
        lut['_subs'][(tag, sid)] = (segs, starts, len(pts))
        for g, p in enumerate(pts): lut.setdefault(_key(p), (tag, sid, g))
        if len(pts) > 2: rings.append(pts)
    if rule == 'evenodd':
        acc = Polygon()
        for r in rings: acc = acc.symmetric_difference(Polygon(r).buffer(0))
        return acc, lut
    pos, neg = [], []
    for r in rings: (pos if LinearRing(r).is_ccw else neg).append(Polygon(r).buffer(0))
    if sum(p.area for p in neg) > sum(p.area for p in pos): pos, neg = neg, pos
    return (unary_union(pos).difference(unary_union(neg)) if neg else unary_union(pos)), lut

def _sd(s, rev):
    if rev: s = ('L', s[2], s[1]) if s[0] == 'L' else ('C', s[4], s[3], s[2], s[1])
    if s[0] == 'L': return f' L {s[2][0]:.2f} {s[2][1]:.2f}'
    return ' C %.2f %.2f %.2f %.2f %.2f %.2f' % (s[2][0], s[2][1], s[3][0], s[3][1], s[4][0], s[4][1])

def _ring(C, lut, tol):
    """one outline (closed list of points) -> (path data, curves kept, curves fitted)"""
    n = len(C); tags = [lut.get(_key(c)) for c in C]
    full = []
    for a in range(n):
        t = tags[a]
        if t is None: continue
        tg, sid, g = t; segs, starts, M = lut['_subs'][(tg, sid)]; ns = len(segs)
        if g not in starts: continue
        k = starts.index(g)
        for kk, dirn, rev in ((k, 1, False), ((k - 1) % ns, -1, True)):
            L = (starts[kk + 1] if kk + 1 < ns else M) - starts[kk]
            if L >= n: continue
            if all(tags[(a + x) % n] == (tg, sid, (g + dirn * x) % M) for x in range(1, L + 1)):
                full.append((a, L, segs[kk], rev))
    if not full:
        # a wholly new outline: start at its sharpest turn and fit it as two open halves (curvefit's
        # fit_closed is made for big traced outlines and drops curves shorter than 40 units)
        P = np.asarray(C, float); m = len(P)
        if m < 3: return '', 0, 0
        a = np.roll(P, -2, 0) - P; b = P - np.roll(P, 2, 0)
        ang = np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1)))
        i0 = int(np.argmax(ang)); P = np.vstack([P[i0:], P[:i0]]); h = m // 2
        d = 'M %.2f %.2f' % tuple(P[0]); nseg = 0
        for Q in (P[:h + 1], np.vstack([P[h:], P[:1]])):
            for c in CF.fit_open(Q, tol=tol):
                d += ' C %.2f %.2f %.2f %.2f %.2f %.2f' % (c[1][0], c[1][1], c[2][0], c[2][1], c[3][0], c[3][1]); nseg += 1
        return d + ' Z', 0, nseg
    full.sort(key=lambda f: f[0]); a0 = full[0][0]
    chosen, pos = [], 0
    for a, L, s, rev in full:
        ra = (a - a0) % n
        if ra >= pos and ra + L <= n: chosen.append((ra, L, s, rev)); pos = ra + L
    Cr = C[a0:] + C[:a0] + [C[a0]]
    d = 'M %.2f %.2f' % Cr[0]; cur = 0; kept = fitted = 0
    def gap(i, j):
        nonlocal d, fitted
        P = np.asarray(Cr[i:j + 1], float)
        if len(P) == 2 or np.hypot(*(P[-1] - P[0])) < 1.0 and len(P) < 4:
            d += ' L %.2f %.2f' % tuple(P[-1]); fitted += 1; return
        for c in CF.fit_open(P, tol=tol):
            d += ' C %.2f %.2f %.2f %.2f %.2f %.2f' % (c[1][0], c[1][1], c[2][0], c[2][1], c[3][0], c[3][1]); fitted += 1
    for ra, L, s, rev in chosen:
        if ra > cur: gap(cur, ra)
        d += _sd(s, rev); kept += 1; cur = ra + L
    if cur < n: gap(cur, n)
    return d + ' Z', kept, fitted

def write(g, lut, tol=1.0, min_area=3.0):
    """shapely area -> (path data, curves copied, curves fitted)"""
    parts, kept, fitted = [], 0, 0
    for p in getattr(g, 'geoms', [g]):
        if p.is_empty or p.geom_type != 'Polygon' or p.area < min_area: continue
        for r in [p.exterior] + list(p.interiors):
            if Polygon(r).area < min_area: continue
            d, k, f = _ring([tuple(c) for c in r.coords[:-1]], lut, tol)
            if d: parts.append(d); kept += k; fitted += f
    return ' '.join(parts), kept, fitted
