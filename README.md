# Gottlieb Tropic Isle (1962) - playfield restoration

Artwork, measurements and reference material for repainting the playfield of a
Gottlieb **Tropic Isle** electromechanical pinball machine (April 1962, design by
Wayne Neyens, art by Roy Parker).

The playfield art was silkscreened in a handful of flat colours. It is being redrawn
piece by piece as clean, true-scale vector files. Those files are used to cut
paint-mask stencils on a Silhouette Cameo, so each colour can be airbrushed back onto
the wood.

## What's in here

| Folder / file | What it is |
|---|---|
| `stencils/` | **The source artwork.** One SVG per playfield element (inlanes, A/B 10-point panels, pop bumpers, the 50-points circle, the hula girls ...). This is the heart of the project. |
| `images/` | Photos of the original playfield: the raw photos, close-ups of each element, and straightened, true-scale (300 dpi) reference images that line up with the matching stencil. |
| `playfield-whole.png` | The whole board, stitched from the photos. |
| `playfield-rectified.png` | The whole board straightened to a true rectangle at 100 dpi (1 px = 0.01 in from the top-left corner). Used to measure where each piece sits. |
| `Playfield Tropic Isle.jpg` | An internet rendition of the playfield, used as a reference where the original art is worn away. |
| `palette.json` | **The one palette for every stencil** - see "Colours" below. |
| `Tropic Isle.gpl` | The same palette as an Inkscape / GIMP swatch file. |
| `Tropic Isle playfield.svg` | **The board**: the whole playfield, with every piece *linked* from `stencils/`. Move and stack pieces here; edit their art in their own files. Not cut. See `game_scripts/layered/README.md`. |
| `playfield placements.csv` | Where each piece sits, written from the board by the scripts. Don't edit it. |
| `playfield controls.csv` | Tape-measured control points used to line everything up. |
| `playfield.json` | Game settings read by the scripts (board size, special cases). |
| `game_scripts/` | Scripts that only apply to Tropic Isle: `apply_palette.py`, the `trace_figure/` scripts used to trace the girls, and `layered/`, which cuts the backgrounds (see "Layered backgrounds" below). |
| `Photogrids/` | Printable grids to photograph the art over. |
| `Tropic Isle project notes.md` | The detailed working log: every piece, sizes, line widths, board positions, decisions and lessons learned. |
| `scripts` | A link to the shared scripts - see "Scripts" below. |

## How the artwork is organised

The playfield is divided into a 3 x 3 grid, and each file name starts with the cell it
belongs to:

|  | Left | Center | Right |
|---|---|---|---|
| **Upper** | UL | UC | UR |
| **Center** | CL | CC | CR |
| **Lower** | LL | LC | LR |

So `UC inlanes.svg` is the top lanes in the upper centre, and `CR red girl.svg` is
the girl in the red sarong in the centre right. Parts used in several places
(`pop bumper.svg`, one stencil for all four pops) have no grid code.

Every source SVG follows the same rules:

- **True scale:** 300 units = 1 inch.
- **One layer per paint colour, named after a colour in `palette.json`.** The base is
  bare wood, so wood areas are simply left open.
- **Few nodes.** Geometric parts (lanes, rings, panels) are rebuilt from measured
  lines, arcs and circles. Only the freehand art (lettering, the girls) is traced.
  Colours run about 0.013 in under the black keylines.
- **A `holes` layer** with the playfield's posts, holes and slots, used to register
  each stencil on the board. It is not cut.
- **A reference photo** in `images/` at the same scale and origin, so it lines up when
  imported at 0,0 in Inkscape.

## Colours

All stencils share one palette, kept in `palette.json`: red, yellow, black, cream,
white, brown, blue, green and tan. For each colour it records:

- `hex` - the colour drawn in the SVGs,
- `sampled` - what the (faded) photos show, for reference,
- `paint` - the paint chosen to match it (to be filled in).

After changing a colour, update every stencil at once:

```bash
python3 game_scripts/apply_palette.py           # rewrite the colours in stencils/
python3 game_scripts/apply_palette.py --check   # just report
```

Copy `Tropic Isle.gpl` into Inkscape's palettes folder to get the same colours as
swatches.

## From source file to painted playfield

1. Photograph the original art over graph paper, then straighten and scale the photo
   against `playfield-rectified.png`.
2. Redraw the element as a layered SVG in `stencils/`, link it into the board and drag it into place.
3. Generate the cut files: a stencil for each colour.
4. Cut them on the Silhouette Cameo and airbrush each colour, black keylines last.

### The board and the layered backgrounds (experiment)

`Tropic Isle playfield.svg` is the master board. It links every piece file at its place, and the
order in Inkscape's Objects panel is what is painted over what. Pieces are placed by dragging
them over the board photo. The big background areas (sand, lagoon, the blue sky and sea, the
grass) are drawn as simple shapes that run on under the pieces on top.
`game_scripts/layered/layered_stencils.py` works out what shows and cuts only that, and writes
the placements CSV from the board. `bash scripts/stencils.sh` runs it along with everything
else. **The whole process: `game_scripts/layered/README.md`.**

Cut files are **not stored in this repository**. They are written to a `_generated/`
folder (ignored by git) and can always be remade from the sources.

## Scripts

The scripts are shared with Williams Lady Luck and live in their own repository,
[playfield-tools](https://github.com/NunjoBiznezz/playfield-tools). The `scripts`
entry here is a link to `../playfield-tools/scripts`, so clone the two side by side:

```
NunjoBiznezz/
  playfield-tools/          the shared scripts
  Gottlieb-Tropic-Isle/     this repository
  Williams-Lady-Luck/       the other playfield
```

The drawing rules Claude follows for every game are in `playfield-tools/skills/playfield-stencil-svg/SKILL.md`.

See the playfield-tools README for setup and for what each script does. Scripts that
only make sense for this game are in `game_scripts/`.

You don't need the scripts to use the artwork: the SVGs in `stencils/` open directly
in Inkscape or Silhouette Studio.

## Tools used

Inkscape and GIMP for drawing, Silhouette Studio with a Silhouette Cameo 5 for
cutting, Python for the scripts, and an airbrush for the paint.

## Status

A work in progress. Drawn so far: the upper lanes (`UC inlanes`, `UC yellow arch`),
the A, B, C and D 10-point panels, the pop bumpers (`pop bumper`, with `pop bumper yellow` remade from it for the two yellow ones) and the black keyline round their wood discs (`CC disc edge`), the 50-points circle, the dark-haired
and red girls, the three monkeys (`CC monkeys`), the two bottom monkeys with their arrows and 10 POINTS WHEN LIT captions (`LC monkeys`; the captions with their yellow fields also on their own in `LC 10 points when lit`), the ON PURPLE / ON GREEN pop-bumper panels, the two bottom slingshots (`LL sling`, `LR sling`), the two SPECIAL WHEN LIT bursts (`LL` / `LR special when lit`), the bottom-centre rollover (`LC 20 points except 200 when lit`), the Gottlieb logo banner with TROPIC ISLE (`LC Gottlieb logo`), and the two bottom yellow bands below the slings with their 50 POINTS captions and arrows (`LL` / `LR 50 points`). The blue sky and sea in the middle, with clouds, horizon and waves, split left and right (`CL` / `CR blue background`). `Tropic Isle project notes.md` has the current state of each piece.
