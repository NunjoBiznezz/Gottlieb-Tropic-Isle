"""The master board: where every piece sits, and what is stacked on what.

    python3 game_scripts/layered/board.py              check the board, write the placements CSV from it
    python3 game_scripts/layered/board.py --from-csv   make a new board from the placements CSV (once)

The board (layered.json "board", in the game folder) is an Inkscape file of the whole playfield
at true scale (300 units = 1 in, 0,0 = top-left corner of the wood). Every piece is a LINKED
image of its file in stencils/ (Inkscape: File > Import, "Link"), so the board holds only each
piece's name, position and stacking - the art stays in the piece files and can't be changed here.

  position   where the linked image sits (its top-left = the piece's 0,0). Move it in Inkscape.
             Only moves: a scaled or rotated piece is refused (by name).
  stacking   the order in the Objects panel: lower = painted under. Backgrounds ("... background")
             must be below every other piece.
  repeats    link the same file again (the four pop bumpers are one file).
  recolour   put "[white:yellow]" (from:to colour) at the end of the image's label.
  left out   a hidden image (eye closed) is not on the board.
  notes      the image's description (Object Properties) - copied into the CSV notes column.
  copies     recoloured copies of a piece (layered.json "copies", e.g. the yellow pop bumper) are
             remade from their source every run, so the board shows the right colour.

The placements CSV (playfield.json "placements") is written from the board each time this runs
(and by the layered stencil step), for the shared build_playfield.py. Don't edit it by hand.
"""
import os, sys, re, csv, json, math
from urllib.parse import quote, unquote
HERE = os.path.dirname(os.path.abspath(__file__)); GAME = os.path.abspath(os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(GAME, 'scripts'))
import xml.etree.ElementTree as ET
import playfield_config

U = 300.0
SVG = 'http://www.w3.org/2000/svg'; INK = 'http://www.inkscape.org/namespaces/inkscape'
SODI = 'http://sodipodi.sourceforge.net/DTD/sodipodi-0.dtd'; XL = 'http://www.w3.org/1999/xlink'
for _p, _u in (('', SVG), ('inkscape', INK), ('sodipodi', SODI), ('xlink', XL)):
    ET.register_namespace(_p, _u)
LABEL = '{%s}label' % INK; MODE = '{%s}groupmode' % INK
FIELDS = ['file', 'origin_x_in', 'origin_y_in', 'rotation_deg', 'include', 'recolour', 'notes']

def settings():
    os.chdir(GAME)
    cfg = playfield_config.load(); lcfg = json.load(open(os.path.join(HERE, 'layered.json')))
    return cfg, lcfg, lcfg.get('board', f"{cfg['name']} playfield.svg")

def _mat(t):
    M = [[1, 0, 0], [0, 1, 0]]
    for fn, args in re.findall(r'(\w+)\s*\(([^)]*)\)', t or ''):
        v = [float(x) for x in re.findall(r'[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?', args)]
        if fn == 'translate': m = [[1, 0, v[0]], [0, 1, v[1] if len(v) > 1 else 0]]
        elif fn == 'matrix': m = [[v[0], v[2], v[4]], [v[1], v[3], v[5]]]
        elif fn == 'scale': m = [[v[0], 0, 0], [0, v[1] if len(v) > 1 else v[0], 0]]
        elif fn == 'rotate':
            a = math.radians(v[0]); m = [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0]]
        else: m = [[1, 0, 0], [0, 1, 0]]
        M = [[M[i][0] * m[0][j] + M[i][1] * m[1][j] + (M[i][2] if j == 2 else 0) for j in range(3)] for i in range(2)]
    return M

def _size_in(path):
    r = ET.parse(path).getroot()
    def inch(v):
        n = float(re.match(r'[\d.]+', v).group())
        return n if v.endswith('in') else n / 96.0 if v.endswith('px') or re.fullmatch(r'[\d.]+', v) else n / 25.4 if v.endswith('mm') else n
    return inch(r.get('width')), inch(r.get('height'))

def read(path=None, quiet=False):
    """the board's pieces in stacking order (bottom first):
    [dict(file, x, y (inches from the board's top-left), recolour, label, notes)]
    Problems (not linked from stencils/, scaled, rotated, wrong size) stop with a list."""
    cfg, lcfg, board = settings()
    path = path or board
    if not os.path.exists(path): raise SystemExit(f'no board: {path} - make it with  python3 game_scripts/layered/board.py --from-csv')
    root = ET.parse(path).getroot()
    out, bad = [], []
    def walk(e, M, hidden):
        st = (e.get('style') or '') + ';display:' + (e.get('display') or '')
        hidden = hidden or 'display:none' in st.replace(' ', '')
        M2 = _mat(e.get('transform'))
        M = [[M[i][0] * M2[0][j] + M[i][1] * M2[1][j] + (M[i][2] if j == 2 else 0) for j in range(3)] for i in range(2)]
        if e.tag == '{%s}image' % SVG:
            href = unquote(e.get('{%s}href' % XL) or e.get('href') or '')
            lab = (e.get(LABEL) or e.get('id') or '')
            if not href.startswith('stencils/') or not href.endswith('.svg'):
                if (e.get(LABEL) or '').startswith('board photo'): return
                return
            f = href[len('stencils/'):]
            if hidden: return
            name = f'{lab} ({f})'
            if not os.path.exists(href): bad.append(f'{name}: stencils/{f} not found'); return
            if abs(M[0][1]) > 1e-6 or abs(M[1][0]) > 1e-6: bad.append(f'{name}: rotated - pieces may only be moved'); return
            w, h = _size_in(href)
            ew, eh = float(e.get('width')) * M[0][0] / U, float(e.get('height')) * M[1][1] / U
            if abs(ew - w) > 0.002 or abs(eh - h) > 0.002:
                bad.append(f'{name}: shown {ew:.3f} x {eh:.3f}in, the file is {w:.3f} x {h:.3f}in - it was resized; '
                           f'set W/H back to {w * U:.1f} x {h * U:.1f} (Inkscape: px = units here)'); return
            x = (M[0][0] * float(e.get('x', 0)) + M[0][2]) / U; y = (M[1][1] * float(e.get('y', 0)) + M[1][2]) / U
            m = re.search(r'\[(\w+:\w+(?:,\w+:\w+)*)\]\s*$', lab)
            desc = e.find('{%s}desc' % SVG)
            out.append(dict(file=f, x=x, y=y, recolour=m.group(1) if m else '', label=lab,
                            notes=(desc.text or '').strip() if desc is not None else ''))
            return
        for c in e: walk(c, M, hidden)
    walk(root, [[1, 0, 0], [0, 1, 0]], False)
    if bad: raise SystemExit(f'{path}: fix these pieces in Inkscape:\n  ' + '\n  '.join(bad))
    seen = False
    for p in out:
        if 'background' in p['file'].lower():
            if seen: raise SystemExit(f"{path}: {p['label']} is a background but sits above other pieces - "
                                      'move it down in the Objects panel, below every piece that is not a background')
        else: seen = True
    return out

def strip_absolute(path):
    """remove the full file paths Inkscape stores beside the links (sodipodi:absref) - they would put
    folder names in the repository; the relative link is all that is needed"""
    s = open(path, encoding='utf-8').read()
    n = re.sub(r'\s+sodipodi:absref="[^"]*"', '', s)
    if n != s: open(path, 'w', encoding='utf-8').write(n)
    return s.count('sodipodi:absref=')

def make_copies(lcfg, palette):
    """recoloured copies of pieces (layered.json "copies": {"<new file>": ["<source file>", "from:to", ...]}),
    rewritten from their source every run so they never go stale - edit the source, not the copy"""
    made = []
    for new, spec in lcfg.get('copies', {}).items():
        src, maps = spec[0], [m.split(':') for m in spec[1:]]
        s = open(os.path.join('stencils', src), encoding='utf-8').read()
        for a, b in maps:
            s = s.replace(palette[a]['hex'], palette[b]['hex'])
            s = re.sub(r'(<g\b[^>]*inkscape:label=")%s(")' % re.escape(a), r'\g<1>%s\2' % b, s)
            s = re.sub(r'(<g\b[^>]*\bid=")%s(")' % re.escape(a), r'\g<1>%s\2' % b, s)
        note = (f'<!-- Made from stencils/{src} ({", ".join(":".join(m) for m in maps)}) by game_scripts/layered/board.py, '
                'every run - do not edit this copy, edit the source. -->')
        s = re.sub(r'(<svg\b[^>]*>)', lambda m: m.group(1) + '\n' + note, s, count=1)
        path = os.path.join('stencils', new)
        if not os.path.exists(path) or open(path, encoding='utf-8').read() != s:
            open(path, 'w', encoding='utf-8').write(s); made.append(new)
    return made

def write_csv(pieces, cfg):
    BH = cfg['board_h_in']
    with open(cfg['placements'], 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS); w.writeheader()
        for p in pieces:
            w.writerow(dict(file=p['file'], origin_x_in='%.3f' % p['x'], origin_y_in='%.3f' % (BH - p['y']), rotation_deg='0',
                            include='yes', recolour=p['recolour'],
                            notes=(f"{p['label']}: top-left {p['x']:.3f}, {p['y']:.3f}in from the board top (from {settings()[2]})"
                                   + (f" - {p['notes']}" if p['notes'] else ''))))

def from_csv(cfg, lcfg, board):
    """a new board from the placements CSV: backgrounds first, then the other pieces, each in CSV
    order (check the stacking in the Objects panel afterwards)"""
    rows = [r for r in csv.DictReader(open(cfg['placements'], newline='')) if r.get('include', 'yes').strip().lower() != 'no']
    BH, W = cfg['board_h_in'], cfg['board_w_in']
    bgs = [r for r in rows if 'background' in r['file'].lower()]
    rows = bgs + [r for r in rows if 'background' not in r['file'].lower()]
    svg = ET.Element('{%s}svg' % SVG, {'width': f'{W}in', 'height': f'{BH}in', 'viewBox': f'0 0 {W * U:g} {BH * U:g}'})
    ET.SubElement(svg, '{%s}namedview' % SODI, {'{%s}document-units' % INK: 'in', 'units': 'in'})
    svg.insert(0, ET.Comment(f" {cfg['name']} - the master board. Every piece is a linked image of its file in stencils/: move "
                             "pieces here, edit their art in their own files. Stacking = order in the Objects panel (lowest = "
                             "painted under). See game_scripts/layered/README.md. 300 units = 1 in, 0,0 = top-left of the wood. "))
    und = cfg.get('underlay')
    if und:
        g = ET.SubElement(svg, '{%s}g' % SVG, {MODE: 'layer', 'id': 'board-photo', LABEL: 'board photo (reference)', '{%s}insensitive' % SODI: 'true'})
        ET.SubElement(g, '{%s}image' % SVG, {'id': 'board-photo-image', LABEL: 'board photo', '{%s}href' % XL: quote(und),
                      'x': '0', 'y': '0', 'width': f'{W * U:g}', 'height': f'{BH * U:g}', 'preserveAspectRatio': 'none', 'opacity': '0.6'})
    g = ET.SubElement(svg, '{%s}g' % SVG, {MODE: 'layer', 'id': 'pieces', LABEL: 'pieces'})
    count = {}
    for r in rows:
        f = r['file']; count[f] = count.get(f, 0) + 1
        w, h = _size_in(os.path.join('stencils', f))
        lab = f[:-4] + (f' {count[f]}' if sum(1 for x in rows if x['file'] == f) > 1 else '') + (f" [{r['recolour']}]" if r.get('recolour') else '')
        im = ET.SubElement(g, '{%s}image' % SVG, {'id': re.sub(r'\W+', '-', lab.lower()).strip('-'), LABEL: lab,
                           '{%s}href' % XL: 'stencils/' + quote(f), 'x': '%.2f' % (float(r['origin_x_in']) * U),
                           'y': '%.2f' % ((BH - float(r['origin_y_in'])) * U), 'width': f'{w * U:.2f}', 'height': f'{h * U:.2f}',
                           'preserveAspectRatio': 'none'})
        note = re.sub(r';?\s*top-left [-\d.]+, [-\d.]+in from the board top', '', r.get('notes') or '').strip(' ;')
        if note: ET.SubElement(im, '{%s}desc' % SVG).text = note
    ET.indent(svg)
    ET.ElementTree(svg).write(board, encoding='utf-8', xml_declaration=True)
    print(f'{board}: {len(rows)} pieces linked')

def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    cfg, lcfg, board = settings()
    if '--from-csv' in argv:
        if os.path.exists(board) and '--force' not in argv and not _is_old_assembly(board):
            raise SystemExit(f'{board} exists - add --force to replace it')
        from_csv(cfg, lcfg, board)
    palette = json.load(open('palette.json'))['colors']
    for f in make_copies(lcfg, palette): print(f'stencils/{f}: remade from its source')
    n = strip_absolute(board)
    if n: print(f'{board}: removed {n} full file path(s) Inkscape stored beside the links')
    pieces = read(board)
    write_csv(pieces, cfg)
    print(f"{board}: {len(pieces)} pieces ({sum(1 for p in pieces if 'background' in p['file'].lower())} backgrounds) "
          f"-> {cfg['placements']} written")

def _is_old_assembly(path):
    """the board path still holds the old build_playfield.py output (no linked pieces)"""
    return 'stencils/' not in open(path, encoding='utf-8').read()[:200000]

if __name__ == '__main__':
    main()
