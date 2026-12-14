"""Layered backgrounds (experiment): cut each background colour only where it shows.

    bash scripts/stencils.sh                                   (whole folder: runs this as a game step)
    python3 game_scripts/layered/layered_stencils.py           (just the backgrounds; run in the game folder)
    python3 game_scripts/layered/layered_stencils.py --check   (report only, write nothing)

The background pieces (layered.json "backgrounds", bottom to top) are drawn as big simple shapes
that run on under everything stacked above them: the grass is one green area, the sand one yellow
area, the lagoon cream sits on its own layer above the blue instead of being cut out of it. This
script works out what is visible, so the sources never have to describe where pieces meet:

  stacking   backgrounds in the listed order, then every other placed piece above them
             (positions from the placements CSV). Inside a piece, its layers stack in
             document order (first layer = bottom).
  visible    a background colour minus everything stacked above it (openings that only
             exist because of the trap, or are narrower than min_open_in, are left out):
               - a piece on top cuts it with its outline (all its paint layers together,
                 filled solid for a "hollow" piece), pulled in by trap_in, so the background
                 runs trap_in in under the piece's edge
               - another background colour on top: if that colour is painted later, it cuts
                 pulled in by trap_in (this colour runs under it); if it is painted earlier, it
                 cuts exactly and instead grows trap_in in under this one
               - paint_last colours (black) never cut anything: they are painted over it all
               - parts of a cutter narrower than min_film_in are ignored (no film that thin)
  primed     a background listed under "primed" (piece -> primer colour, e.g. white) is sprayed
             with the primer over its whole area first: the primer layer is cut as the union of
             all that piece's colour layers as cut (paint_last colours left out - their lines run
             onto the neighbours; holes inside and gaps under min_film_in filled unless a piece on top sits there), so its sheet is one opening the shape of the area and the
             piece that drops out is the area mask. Its own primer shapes (e.g. the clouds) only
             matter for how the board looks.
  writes     _generated/layered/<piece>.svg   the background with each colour layer replaced by
                                              what is cut for it (subpaths that came through
                                              unchanged are copied node for node, cut edges are
                                              curve-fitted), holes layer as it was
             _generated/<piece> - N <colour> stencil.svg   the cut sheets, made from that file
                                              by the shared make_layer_stencils.py, as for any piece
             _generated/layered/<game> playfield (layered).svg   the whole board stacked in order
                                              (backgrounds as cut, pieces as drawn) - for checking

Paint order = colour_order in playfield.json. Background files are listed under "not_sources" in
playfield.json, so make_all_stencils.py leaves them to this step.
"""
import os, sys, re, csv, json, glob, copy, argparse, warnings, fnmatch
HERE = os.path.dirname(os.path.abspath(__file__)); GAME = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(GAME, 'scripts')); import use_venv  # noqa  (shared Python environment)
import numpy as np
import xml.etree.ElementTree as ET
from shapely.geometry import Polygon, MultiPolygon, LinearRing
from shapely.ops import unary_union
from shapely import affinity
import strokes, curvefit as CF, playfield_config
sys.path.insert(0, HERE); import board, keepcurves as KC

def is_background(f): return 'background' in f.lower()
from make_stencils import path_to_rings
warnings.filterwarnings('ignore', category=RuntimeWarning, module='curvefit')   # harmless divide warnings while fitting

U = 300.0
SVG = 'http://www.w3.org/2000/svg'; INK = 'http://www.inkscape.org/namespaces/inkscape'
for _p, _u in (('', SVG), ('inkscape', INK), ('sodipodi', 'http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd'),
               ('xlink', 'http://www.w3.org/1999/xlink')):
    ET.register_namespace(_p, _u)
LABEL = '{%s}label' % INK; MODE = '{%s}groupmode' % INK

# ---------------------------------------------------------------- reading pieces
def _mat(t):
    """SVG transform attribute -> 3x3 matrix (translate, scale, matrix, rotate)"""
    M = np.eye(3)
    for fn, args in re.findall(r'(\w+)\s*\(([^)]*)\)', t or ''):
        v = [float(x) for x in re.findall(r'[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?', args)]
        if fn == 'translate': m = np.array([[1, 0, v[0]], [0, 1, v[1] if len(v) > 1 else 0], [0, 0, 1]])
        elif fn == 'scale': m = np.diag([v[0], v[1] if len(v) > 1 else v[0], 1])
        elif fn == 'matrix': m = np.array([[v[0], v[2], v[4]], [v[1], v[3], v[5]], [0, 0, 1]])
        elif fn == 'rotate':
            a = np.radians(v[0]); c, s = np.cos(a), np.sin(a); m = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            if len(v) == 3: m = np.array([[1, 0, v[1]], [0, 1, v[2]], [0, 0, 1]]) @ m @ np.array([[1, 0, -v[1]], [0, 1, -v[2]], [0, 0, 1]])
        else: raise SystemExit(f'transform {fn}() not handled - apply it in Inkscape first')
        M = M @ m
    return M

def path_geom(d, rule='nonzero'):
    """SVG path data -> shapely area. evenodd: every nested subpath toggles. nonzero: subpaths
    turning the other way from the biggest one are holes (how Inkscape draws holes)."""
    rings = [r for r in path_to_rings(d) if len(r) > 2]
    if rule == 'evenodd':
        acc = Polygon()
        for r in rings: acc = acc.symmetric_difference(Polygon(r).buffer(0))
        return acc
    pos, neg = [], []
    for r in rings:
        a = LinearRing(r).is_ccw if len(r) > 2 else True
        (pos if a else neg).append(Polygon(r).buffer(0))
    if sum(p.area for p in neg) > sum(p.area for p in pos): pos, neg = neg, pos
    return unary_union(pos).difference(unary_union(neg)) if neg else unary_union(pos)

def paint_layers(root, palette):
    """[(layer element, colour, [(path element, matrix)])] for the top-level layers named after a
    palette colour, in document order; hidden paths left out"""
    out = []
    for g in root:
        if g.get(MODE) != 'layer': continue
        lab = (g.get(LABEL) or '').strip()
        if lab not in palette: continue
        items = []
        def walk(e, M):
            M = M @ _mat(e.get('transform'))
            if strokes._prop(e, 'display') == 'none': return
            if e.tag == '{%s}path' % SVG: items.append((e, M))
            for c in e: walk(c, M)
        walk(g, np.eye(3))
        out.append((g, lab, items))
    return out

def layer_geom(items):
    gs = []
    for e, M in items:
        g = path_geom(e.get('d', ''), strokes._prop(e, 'fill-rule') or 'nonzero')
        if not np.allclose(M, np.eye(3)):
            g = affinity.affine_transform(g, [M[0, 0], M[0, 1], M[1, 0], M[1, 1], M[0, 2], M[1, 2]])
        gs.append(g)
    return unary_union(gs).buffer(0) if gs else Polygon()

def fill_holes(g):
    return unary_union([Polygon(p.exterior) for p in getattr(g, 'geoms', [g]) if not p.is_empty])

def opened(g, w):
    """g without the parts narrower than w"""
    return g.buffer(-w / 2, join_style=2).buffer(w / 2, join_style=2) if w > 0 else g

# ---------------------------------------------------------------- writing geometry back as paths
def ring_pts(r): return np.asarray(r.coords)[:-1]

def source_rings(items):
    """[(subpath d, its ring polygon)] for the subpaths of a layer's untransformed paths, to copy
    unchanged ones node for node"""
    out = []
    for e, M in items:
        if not np.allclose(M, np.eye(3)): continue
        d = e.get('d', '')
        if re.search(r'[a-y]', re.sub(r'e-?\d', '', d)): continue        # only absolute paths can be split
        for sp in ['M' + x for x in re.split(r'M', d) if x.strip()]:
            rs = [r for r in path_to_rings(sp) if len(r) > 2]
            if rs: out.append((sp.strip(), LinearRing(rs[0])))
    return out

def geom_d(g, src, tol=1.0):
    """area -> path data: rings matching a source subpath (within 0.5 units) are that subpath,
    the rest curve-fitted (tol units). Returns (d, copied, fitted, nodes)."""
    parts, copied, fitted, nodes = [], 0, 0, 0
    for p in getattr(g, 'geoms', [g]):
        if p.is_empty: continue
        for r in [p.exterior] + list(p.interiors):
            ln = LinearRing(r)
            hit = None
            for sp, sr in src:
                if abs(sr.length - ln.length) > 2 or not sr.envelope.buffer(1).contains(ln.envelope): continue
                if sr.hausdorff_distance(ln) < 0.5: hit = sp; break
            if hit:
                parts.append(hit); copied += 1; nodes += len(re.findall(r'[LC]|(?<=\d)\s+(?=-?\d+\.?\d*,)', hit)); continue
            P = CF._resample(ring_pts(r), 2.0)
            if len(P) < 4: continue
            segs = CF.fit_closed(P, tol=tol, sharpen=True); fitted += 1; nodes += len(segs)
            parts.append(CF.to_d(segs))
    return ' '.join(parts), copied, fitted, nodes

# ---------------------------------------------------------------- the model
def cut_stack(L, rank, trap, mfilm, mopen, last, under=None, hide=None, min_area=0.0005, keep_vertices=False):
    """The z-order rule, for a list of colour layers stacked bottom first (dicts with 'colour' and
    'geom'): each layer is cut only where it shows. Sets a['cut'], a['dropped'], a['left_out'].
      - a layer above that is painted later cuts it pulled in by trap (this colour runs under it);
        parts of that cutter narrower than mfilm are ignored (no film strip that thin - the paint
        on top covers them)
      - a layer above that is painted earlier cuts it exactly and instead grows trap in under it
      - colours in `last` never cut anything (painted over it all)
      - under / hide: extra cutter (already pulled in) and what it really covers, e.g. the pieces
        on top of the backgrounds
      - openings that only run under later paint, or show less than mopen wide, are left out
        (bits under min_area square inches count as nothing); keep_vertices: the cut keeps the
        drawn outline's own points wherever it did not move (so its curves can be copied)
      - a layer that nothing cuts is left exactly as drawn"""
    for k, a in enumerate(L):
        cut = a['geom'].difference(under) if under is not None else a['geom']
        for b in L[k + 1:]:
            if b['colour'] in last or b['colour'] == a['colour']: continue
            if rank[b['colour']] > rank[a['colour']]: cut = cut.difference(opened(b['geom'].buffer(-trap, join_style=2), mfilm))
            else: cut = cut.difference(b['geom'])
        a['cut'] = cut
    # a colour painted earlier than one under it grows trap in under it
    for k, a in enumerate(L):
        if a['colour'] in last: continue
        later_below = unary_union([b['cut'] for b in L[:k] if rank[b['colour']] > rank[a['colour']] and b['colour'] not in last])
        if not later_below.is_empty:
            a['cut'] = a['cut'].union(a['cut'].buffer(trap).intersection(later_below.buffer(0.01)))
    for k, a in enumerate(L):
        # what really shows (no trap): an opening that only runs under paint put on later is not
        # needed, and a visible gap narrower than mopen is left out (listed: pieces that nearly touch)
        shows = a['geom'].difference(hide) if hide is not None else a['geom']
        for b in L[k + 1:]:
            if b['colour'] not in last and b['colour'] != a['colour']: shows = shows.difference(b['geom'])
        wide = opened(shows, mopen) if a['colour'] not in last else shows
        c = a['cut'].buffer(-0.3).buffer(0.3)
        ps = [p for p in getattr(c, 'geoms', [c]) if p.area > min_area * U * U]
        out = [p for p in ps if p.intersection(wide).area < min_area * U * U]
        narrow = [p for p in out if p.intersection(shows).area >= min_area * U * U]
        kept = unary_union([p for p in ps if p not in out])
        a['cut'] = a['cut'].intersection(kept.buffer(0.05)) if keep_vertices else kept
        narrow = [p.intersection(shows) for p in narrow]; a['dropped'] = narrow   # report the part that shows
        a['left_out'] = len(out) - len(narrow)
    for k, a in enumerate(L):
        if under is None and not any(b['colour'] not in last and b['colour'] != a['colour'] for b in L[k + 1:]) \
                and not any(rank[b['colour']] > rank[a['colour']] and b['colour'] not in last for b in L[:k]):
            a['cut'], a['dropped'], a['left_out'] = a['geom'], [], 0
    return L

def build(cfg, lcfg, palette, quiet=False):
    BH = cfg['board_h_in']; order = list(cfg['colour_order'])
    rank = {c: order.index(c) if c in order else -1 for c in palette}
    trap, mfilm = lcfg['trap_in'] * U, lcfg['min_film_in'] * U
    last = set(lcfg.get('paint_last', []))
    pieces = board.read()                     # stacking order, bottom first
    bgs = [p for p in pieces if is_background(p['file'])]
    def origin(p): return p['x'] * U, p['y'] * U

    # pieces on top: one outline per placement
    tops = []
    for r in pieces:
        if is_background(r['file']): continue
        root = strokes.parse(os.path.join('stencils', r['file'])).getroot()
        rec = dict(x.split(':') for x in (r['recolour'] or '').split(',') if ':' in x)
        ox, oy = origin(r)
        by_colour = [(rec.get(c, c), affinity.translate(layer_geom(items), ox, oy).buffer(0)) for _, c, items in paint_layers(root, palette)]
        fp = unary_union([g for _, g in by_colour])
        if r['file'] in lcfg.get('hollow', []): fp = fill_holes(fp)
        tops.append((r['file'], fp, by_colour))
    top_all = unary_union([g for _, g, _ in tops])
    top_cut = opened(top_all.buffer(-trap, join_style=2), mfilm)

    # background layers, bottom to top
    L = []
    for p in bgs:
        b = p['file']; path = os.path.join('stencils', b); ox, oy = origin(p)
        root = strokes.parse(path).getroot()
        for g, colour, items in paint_layers(root, palette):
            L.append(dict(piece=b, colour=colour, items=items, ox=ox, oy=oy,
                          geom=affinity.translate(layer_geom(items), ox, oy)))
    cut_stack(L, rank, trap, mfilm, lcfg.get('min_open_in', 0) * U, last, under=top_cut, hide=top_all)
    prime(L, lcfg, last, top_cut, mfilm)
    return L, tops, bgs

def prime(L, lcfg, last, top_cut, mfilm):
    """primed backgrounds: the primer layer becomes the whole area (the union of the piece's
    colour layers as cut), and may copy any of the piece's own subpaths (e.g. the blue outline)"""
    for piece, colour in lcfg.get('primed', {}).items():
        mine = [a for a in L if a['piece'] == piece]
        if not mine: continue
        p = [a for a in mine if a['colour'] == colour]
        if not p: raise SystemExit(f'{piece}: primed with {colour}, but it has no {colour} layer - add an empty one (bottom)')
        # holes inside the area are filled (e.g. gaps in the blue that the primer layer has no
        # shape behind - they come out primer colour), except where a piece on top sits
        # gaps narrower than min_film_in between its parts (e.g. under the black crossbars between
        # the stripes) are closed too: no film that thin, and primer under black does no harm
        area = unary_union([a['cut'] for a in mine if a['colour'] not in last])
        area = fill_holes(area.buffer(mfilm / 2, join_style=2).buffer(-mfilm / 2, join_style=2)).difference(top_cut)
        p[0].update(cut=area, dropped=[], left_out=0, primer=True,
                    src_items=[it for a in mine for it in a['items']])

# ---------------------------------------------------------------- stacked pieces (figures)
def stacked_files(lcfg):
    return [f for f in sorted(os.listdir('stencils')) if any(fnmatch.fnmatch(f, pat) for pat in lcfg.get('stacked', []))]

def build_stacked(f, cfg, lcfg, palette):
    """one stacked piece: its colour layers cut by the layers above them in the same file"""
    order = list(cfg['colour_order'])
    rank = {c: order.index(c) if c in order else -1 for c in palette}
    root = strokes.parse(os.path.join('stencils', f)).getroot()
    lut = {}; L = []
    for g, c, items in paint_layers(root, palette):
        for e, M in items:
            if not np.allclose(M, np.eye(3)): raise SystemExit(f"{f}: path {e.get('id')} in layer {c} has a transform - apply it in Inkscape first")
        gs = [KC.geom(e.get('d', ''), strokes._prop(e, 'fill-rule') or 'nonzero', lut, e.get('id'))[0] for e, M in items]
        L.append(dict(piece=f, colour=c, items=items, path_geoms=gs, ox=0.0, oy=0.0,
                      geom=unary_union(gs).buffer(0) if gs else Polygon()))
    cut_stack(L, rank, lcfg['trap_in'] * U, lcfg['min_film_in'] * U, lcfg.get('min_open_in', 0) * U,
              set(lcfg.get('stacked_paint_last', [])), min_area=lcfg.get('stacked_min_area_in2', 0.0001), keep_vertices=True)
    return L, rank, lut

def build_report(L, lcfg):
    """print what each background colour covers as drawn and as cut, and the gaps left out"""
    for a in L:
        narrow = a['dropped']; out_n = a['left_out']
        print(f"  {a['piece'][:-4]:26s} {a['colour']:7s}{' (primer)' if a.get('primer') else ''} drawn {a['geom'].area / U / U:7.2f} in2   cut {a['cut'].area / U / U:7.2f} in2"
              + (f"   ({out_n} trap-only bits left out)" if out_n else '')
              + (f"\n      {len(narrow)} gap(s) under {lcfg['min_open_in']}in wide left out (hairline gaps in or between pieces; check any outside a figure on the board):" if narrow else ''))
        for p in sorted(narrow, key=lambda p: -p.length)[:12]:
            q = p.representative_point()
            print(f"      {p.length / 2 / U:.2f}in long, {2 * p.area / p.length / U:.4f}in wide, at x {q.x / U:.2f}, y {q.y / U:.2f}in from the board top")


def write_piece(src, layers, outdir):
    """the background as cut: each colour layer's paths replaced by one path of its cut area"""
    tree = ET.parse(src); root = tree.getroot()
    pal_layers = {(g.get(LABEL) or '').strip(): g for g in root if g.get(MODE) == 'layer'}
    report = []
    for a in layers:
        g = pal_layers[a['colour']]
        first = next((e for e, _ in a['items']), None)
        fill = strokes._prop(first, 'fill') if first is not None else ''
        if not fill or fill == 'none': fill = strokes._prop(first, 'stroke') if first is not None else '#000'
        d, cp, ft, n = geom_d(affinity.translate(a['cut'], -a['ox'], -a['oy']), source_rings(a.get('src_items', a['items'])))
        for c in list(g): g.remove(c)
        g.attrib.pop('transform', None)       # the cut is in page coordinates (the layer's transform is already in it)
        if d:
            ET.SubElement(g, '{%s}path' % SVG, {'id': f"{a['colour']}-cut", LABEL: f"{a['colour']} - as cut (layered{', primer: whole area' if a.get('primer') else ''})",
                                                 'fill': fill, 'fill-rule': 'evenodd', 'd': d})
        report.append(('primer ' if a.get('primer') else '') + f"{a['colour']} {cp} subpaths copied + {ft} fitted ({n} nodes)")
    out = os.path.join(outdir, os.path.basename(src))
    root.insert(0, ET.Comment(' Made by game_scripts/layered/layered_stencils.py from stencils/%s - the background as cut '
                              '(only where it shows). Do not edit: edit the source and rerun. ' % os.path.basename(src)))
    tree.write(out, encoding='utf-8', xml_declaration=True)
    return out, report

def write_stacked(src, layers, outdir, rank, lut, trap):
    """a stacked piece as cut. Each path keeps its id, label and style (parts stay separate in
    Silhouette Studio) and is cut to its share of its colour's cut area; a path nothing cuts (e.g.
    the black on top) is copied exactly, and a cut path keeps its drawn curves wherever its edge
    did not move (keepcurves.py). Colour layers go in paint order (the sheets are numbered in
    layer order)."""
    tree = ET.parse(src); root = tree.getroot()
    pal_layers = {(g.get(LABEL) or '').strip(): g for g in root if g.get(MODE) == 'layer'}
    parent = {c: p for p in root.iter() for c in p}
    by_id = {e.get('id'): e for e in root.iter('{%s}path' % SVG)}
    report = []
    for a in layers:
        cut = a['cut']; kept = ncut = ck = cf = 0
        if cut is a['geom']:                                             # nothing cuts this colour (e.g. black on top)
            report.append(f"{a['colour']}: {len(a['items'])} path(s) as drawn"); continue
        for (e0, M), g0 in zip(a['items'], a['path_geoms']):
            e = by_id[e0.get('id')]                                      # the same path in the tree being written
            g1 = cut.intersection(g0.buffer(trap + 1.0))                  # its own area, plus any trap it grows under others
            if g0.symmetric_difference(g1).buffer(-0.4).is_empty:       # unchanged (nothing over 0.003in): keep the drawing
                kept += 1; continue
            d, k, fi = KC.write(g1, lut); ncut += 1; ck += k; cf += fi
            if d:
                e.set('d', d); e.set('fill-rule', 'evenodd')
                e.attrib.pop('{http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd}nodetypes', None)
                st = e.get('style')
                if st: e.set('style', re.sub(r'fill-rule\s*:\s*[a-z]+;?', '', st))
            else:
                parent[e].remove(e)
        report.append(f"{a['colour']}: " + (f"{kept} path(s) as drawn" if kept else '') + (', ' if kept and ncut else '')
                      + (f"{ncut} cut ({ck} curves kept, {cf} new)" if ncut else ''))
    kids = list(root); pos = [i for i, e in enumerate(kids) if e in pal_layers.values()]
    srt = sorted([kids[i] for i in pos], key=lambda e: rank.get((e.get(LABEL) or '').strip(), 99))
    for i in sorted(pos, reverse=True): root.remove(kids[i])
    for i, e in zip(pos, srt): root.insert(i, e)
    out = os.path.join(outdir, os.path.basename(src))
    root.insert(0, ET.Comment(' Made by game_scripts/layered/layered_stencils.py from stencils/%s - each colour as cut '
                              '(only where it shows). Do not edit: edit the source and rerun. ' % os.path.basename(src)))
    tree.write(out, encoding='utf-8', xml_declaration=True)
    return out, report

def cut_stacked(files, cfg, lcfg, palette, outdir, work, check=False):
    import make_layer_stencils
    for f in files:
        L, rank, lut = build_stacked(f, cfg, lcfg, palette)
        print(f'\n== {f[:-4]} (stacked: ' + ' < '.join(a['colour'] for a in L) + ')')
        build_report(L, lcfg)
        if check: continue
        out, rep = write_stacked(os.path.join('stencils', f), L, work, rank, lut, lcfg['trap_in'] * U)
        print('  ' + '; '.join(rep))
        for old in glob.glob(os.path.join(glob.escape(outdir), glob.escape(f[:-4]) + ' - *.svg')): os.remove(old)
        make_layer_stencils.main([out, '--outdir', outdir])

def main(argv=None):
    ap = argparse.ArgumentParser(description='Cut the background pieces and the stacked pieces only where they show (layered experiment).')
    ap.add_argument('--outdir', help='where the cut sheets go (default: _generated in the game folder)')
    ap.add_argument('--check', action='store_true', help='report only, write nothing')
    ap.add_argument('--piece', action='append', help='only this stacked piece (file name in stencils/; may repeat) - no board, no backgrounds')
    a = ap.parse_args([] if argv is None else argv)
    os.chdir(GAME)
    cfg = playfield_config.load(); lcfg = json.load(open(os.path.join(HERE, 'layered.json')))
    palette = json.load(open('palette.json'))['colors']
    outdir = os.path.abspath(a.outdir or '_generated'); work = os.path.join(outdir, 'layered')
    if not a.check: os.makedirs(work, exist_ok=True)
    if a.piece:
        bad = [p for p in a.piece if p not in stacked_files(lcfg)]
        if bad: raise SystemExit('not listed under "stacked" in layered.json: ' + ', '.join(bad))
        cut_stacked(a.piece, cfg, lcfg, palette, outdir, work, a.check); return
    board.make_copies(lcfg, palette)
    L, tops, bgs = build(cfg, lcfg, palette, quiet=True)
    print(f"Board {board.settings()[2]}: " + ' < '.join(p['file'][:-4] for p in bgs) + f' < the other {len(tops)} pieces')
    build_report(L, lcfg)
    if not a.check:
        board.write_csv(board.read(), cfg)
        print(f"{cfg['placements']} written from the board")
        import make_layer_stencils
        for b in [p['file'] for p in bgs]:
            out, rep = write_piece(os.path.join('stencils', b), [x for x in L if x['piece'] == b], work)
            print(f'\n== {b[:-4]}: ' + '; '.join(rep))
            for old in glob.glob(os.path.join(glob.escape(outdir), glob.escape(b[:-4]) + ' - *.svg')): os.remove(old)
            make_layer_stencils.main([out, '--outdir', outdir])
    cut_stacked(stacked_files(lcfg), cfg, lcfg, palette, outdir, work, a.check)

if __name__ == '__main__':
    main(sys.argv[1:])
