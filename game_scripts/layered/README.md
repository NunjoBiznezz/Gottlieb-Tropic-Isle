# Tropic Isle - the layered process (experiment)

Branch `1-layered-approach`. If it works out, it moves into playfield-tools for every game.
The shared scripts are not changed: the scripts here only import some of them.

## The idea in one paragraph

The whole playfield is one Inkscape file, **`Tropic Isle playfield.svg`** (the *board*). It
doesn't hold any art. Each piece in it is a **link** to that piece's own file in `stencils/`, so
the board only says *where* each piece sits and *what is on top of what*. You place pieces by
dragging them on the board, over the board photo. You draw a piece in its own file, where a
mistake can only affect that piece. The big background areas (sand, lagoon, sky and sea, grass)
are drawn as simple shapes that run on under the pieces on top. A script works out what actually
shows and cuts only that.

## Where things are

| | What it is | Who edits it |
|---|---|---|
| `stencils/*.svg` | One file per piece: its art, one layer per paint colour, its holes layer, its reference photo. **The source of everything.** | You, in Inkscape |
| `Tropic Isle playfield.svg` | The board: every piece linked from `stencils/` at its place, stacked in order, with the board photo underneath. | You, in Inkscape (only moving and stacking) |
| `playfield placements.csv` | Each piece's position, written from the board. | Nobody: it is rewritten every run (the shared `build_playfield.py` and Lady Luck's tools still read this format) |
| `game_scripts/layered/layered.json` | Settings: trap width, which pieces are hollow, etc. (below) | Rarely |
| `_generated/` | The cut sheets, plus `_generated/layered/` (each background as cut). | Nobody: remade every run, not in git |

## Day to day

### Change a piece's art
1. Open the piece's file in `stencils/` (or right-click it on the board, then **Edit externally**).
2. Edit it as before. Save it with its photo layer **hidden**; otherwise the photo shows on the board too.
3. Reopen the board (or File > Revert) to see the change in place.

### Move a piece
1. Open `Tropic Isle playfield.svg`. The board photo is the bottom layer (locked, 60% opacity).
2. Click the piece and drag it, or nudge it with the arrow keys (Alt+arrow moves one screen pixel).
3. **Only move.** Don't resize or rotate. The scripts refuse a resized or rotated piece and say which one.
4. Save, then run the stencils (below). That also rewrites the placements CSV.

### Stacking (what is on top)
- The order in the **Objects panel** is the stacking: lower = underneath. It is the same as how the
  board looks.
- The backgrounds (any file with "background" in its name) must be below every other piece.
  Their order among themselves matters (now: sand, lagoon, CL blue, CR blue, grass).
- Inside a piece, its own layers stack in document order (first layer = bottom), so a cream
  layer *above* the blue in the lagoon file means the ripples lie on the water.

### Add a piece
1. Draw it in its own file in `stencils/` (name starts with its grid code, as before).
2. On the board: File > Import, choose the file, pick **Link** (not Embed), and keep its size.
3. Drag it into place and move it to the right level in the Objects panel.

### Same piece several times, other colours, leaving one out
- **Several times**: import the same file again (the four pop bumpers are one `pop bumper.svg`).
- **Other colour**: make a recoloured copy. List it under `copies` in `layered.json` (now:
  `"pop bumper yellow.svg": ["pop bumper.svg", "white:yellow"]`) and link the copy. The scripts
  remake the copy from its source every run, so **edit the source** (`pop bumper.svg`) and the
  yellow pops follow. A copy has the same cut as its source, so it isn't cut again (it's under
  `not_sources` in `playfield.json`): paint the source's white sheet yellow. A label ending in
  `[white:yellow]` still works for the cuts, but the board won't show the colour.
- **Leave one out**: hide it (eye closed in the Objects panel).
- **Notes** (how a position was measured): the image's Description in Object Properties. It is
  copied into the CSV.

### Make the cut files
```
bash scripts/stencils.sh
```
As before, this makes every piece's sheets. As its last step it runs
`game_scripts/layered/layered_stencils.py`, which does three things:
1. Checks the board: every piece linked from `stencils/`, not resized or rotated, backgrounds at
   the bottom. It also removes any full file paths Inkscape stores next to the links
   (`sodipodi:absref`), so no folder names end up in the repo.
2. Writes `playfield placements.csv` from the board.
3. Cuts the backgrounds (rules below) into the usual numbered sheets in `_generated/`. Each
   background as cut is also saved in `_generated/layered/` for checking in Inkscape.

Shortcuts:
```
python3 game_scripts/layered/board.py                      # only check the board and write the CSV
python3 game_scripts/layered/layered_stencils.py --check   # only report the background cuts
```

## How the backgrounds are cut

A background colour is cut where it shows, and runs a little under whatever meets it:

- **A piece on top** cuts it with its whole outline (all its paint layers together), pulled in by
  `trap_in` (0.013in), so the background runs 0.013in under the piece's edge. A `hollow` piece
  (the A-D panels, slings and ON panels, unpainted inside) cuts with its outline filled solid.
- **Another background colour on top**: if it is painted later, it cuts pulled in by `trap_in`
  (this colour runs under it). If it is painted earlier (cream before blue, tan before yellow), it
  cuts exactly and instead grows `trap_in` under this colour. Either way, the colour painted first
  goes under. Paint order is `colour_order` in `playfield.json`.
- **Black** (`paint_last`) never cuts anything: it goes on over everything at the end.
- Parts of a piece on top narrower than `min_film_in` (0.03in) don't cut, because there would be
  no film that thin. The piece's own paint covers them.
- Openings that only exist because of the trap (entirely under paint put on later) are left out.
  So are gaps narrower than `min_open_in` (0.01in). The gaps are listed with board positions:
  most are hairlines inside the figures, so check any that lie outside one.

### Drawing a background
- Draw it big and simple: let it run on under every piece that sits on it. Don't follow their
  outlines. (The fewer edges you draw, the fewer there are to get wrong.)
- Lines and spots on it (ripples, clouds, strands) go on their own colour layer **above** it,
  as the shapes you see. Don't cut them out of the colour underneath.
- Its black lines can run on behind pieces: they are cut where the pieces cover them.

## Stacked pieces (figures, 2026-12-12)

The same idea inside one piece. In a **stacked** piece (listed under `stacked` in `layered.json`;
now the two girls) every colour layer runs on under the layers above it. You draw what you see:
the tan is the whole body, running under the hair, eyes, lips and top; the red top is one solid
shape with the white pattern lying on it. Nothing has to follow the shapes on top of it, so when
you move a black line, nothing under it needs fixing.

- **Layer order in the file = what lies on top** (Objects / Layers panel, bottom = underneath).
  It is the picture, not the paint order: the girls are stacked tan < yellow < red < blue <
  white < black, so the white highlights and patterns sit on top of the tan and red.
- **Paint order** is still `colour_order` in playfield.json (white first). The script works out
  each cut from both: a colour drawn on top but painted earlier (the white) cuts the colours
  under it exactly and grows `trap_in` under them; a colour painted later cuts what is under it
  pulled in by `trap_in`. The sheets are numbered in paint order (`1 white`, `2 tan` ...).
- **Black cuts too** (`stacked_paint_last` is empty), but only where it is wide: anything
  narrower than 2 x `trap_in` + `min_film_in` (0.056in) is simply painted over the colour under
  it. So the outlines and linework don't cut the tan; the hair does.
- What a colour shows narrower than `min_open_in` is listed and left out, as for the backgrounds.
  Bits under `stacked_min_area_in2` (default 0.0001in2) count as nothing.
- Paths stay separate: each path is cut to its share, keeping its id and label (the red girl's
  `submerged foot`, `left flower` ...), and a path nothing cuts (the black) is copied exactly.
  Cut edges keep the drawn curves wherever they did not move (`keepcurves.py`).
- Each piece as cut is saved in `_generated/layered/` (layers in paint order) for checking.

```
python3 game_scripts/layered/layered_stencils.py --piece "CR red girl.svg"   # only this stacked piece
```
`bash scripts/stencils.sh` cuts them as part of the layered step; given just the girl's file it
skips it and says to use `--piece` (it is under `not_sources` in playfield.json).

### Drawing a stacked piece
- A colour only has to be right where it shows. Under the paint above it, let it run on in a
  simple shape (roughly to the middle of an outline).
- At the outside of the figure the colour still stops inside the outline: if you move the outer
  black outward by more than about 0.007in, widen the colour under it too.
- Something lighter lying on something darker (highlights, patterns, eye whites) goes on a layer
  above it. Don't cut it out of the darker colour.
- `game_scripts/layered/stack_fills.py <svg> --order tan,yellow,red,blue,white,black` converts an
  old cut-out piece once (what shows stays exactly as it was, except bare hairline seams up to
  0.01in wide inside the figure, which go to the colour beside them; `--try-orders` scores orders). It
  needs svgpathtools and potracer besides the usual packages. New art doesn't need it.

## What stays the same

- Every piece that isn't a background or stacked is drawn and cut exactly as before (shared generators,
  same sheets), and all the rules in the playfield-stencil-svg skill still hold.
- `scripts/build_playfield.py` still works from the CSV. It now writes to
  `_generated/Tropic Isle playfield (built).svg` (`master_svg` in playfield.json), so it can never
  overwrite the board. It isn't needed any more: the board shows the same thing.

## Known limits

- Inkscape may not notice that a linked piece changed until you reopen the board.
- Silhouette Studio can't open the board (linked files). Nothing is cut from it.
- The sand yellow sheet has many small openings where the sand shows through gaps in a figure
  (the red girl's sarong pattern). Before, it was one 139in² opening sprayed under everything;
  now it is 30in² that shows.
- The grass stops short of the girls in places, which leaves thin sand slivers along their
  outlines. Running the grass on under the girls removes them.

## Changes made on this branch (2026-12-10 / 11)

- **Board**: `Tropic Isle playfield.svg` was the assembled copy from `build_playfield.py`. It is
  now the master board: 33 linked pieces at the positions the CSV had (unchanged to 0.001in).
- **Backgrounds converted** (no edges moved): the sand yellow lost its 31 strand and 68
  lagoon-cream holes (106 -> 7 subpaths); the lagoon / CL / CR blue lost their cream islands
  (73 -> 5, 38 -> 4, 27 -> 2). The cream and tan are now the exact shapes, on layers above. Where
  the board shows, the new cuts equal the old sources apart from the trap bands.
- **Photo layers hidden** in the 13 piece files that had them showing, so they don't cover the board.
- **Yellow pops** (2026-12-11): `pop bumper yellow.svg`, a copy remade from `pop bumper.svg`, is
  linked for the UL and CR pops.
- **New piece `CC disc edge`** (2026-12-11): the black keyline round the wood discs at the pops,
  which was missing.
- **Removed**: `game_scripts/backgrounds/`, `lagoon/` and `sand_strands/` (they wrote the old
  cut-out style; a rerun would undo this). They are still on `main` and in git history.
