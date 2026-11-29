# LC 10 points when lit

Builds `stencils/LC 10 points when lit.svg`: the two "10 POINTS WHEN LIT" captions under the
bottom monkeys plus the yellow field each one sits on. The lettering is copied unchanged from
`stencils/LC monkeys.svg`; the yellow fields are new.

Run in a scratch folder with `REPO` pointing at the repository (needs opencv, shapely,
svgpathtools; copy in `../fifty_points/band.py` and `../trace_figure/smooth/fit.py`):

    export REPO=/path/to/Gottlieb-Tropic-Isle
    python3 band.py $REPO     # sling-side brown edges (same fit as the 50 points band) -> band_lines.json
    python3 dome.py           # brown dome top: circle fitted to the yellow/brown edge -> dome.json
    python3 water.py          # short yellow/water edge between each arrowhead and the sling -> water.json
    python3 field.py          # yellow fields (shapely) -> field.pkl
    python3 write.py          # writes "LC 10 points when lit.svg"

Field boundaries: arrows above (yellow runs 0.013in under their black; the gap in the right
arrow under the red monkey's feet is bridged), sling centre lines at the sides (from band2.py's
sling paths), brown dome below (fitted arc + the two straight side edges, yellow runs 0.03in
under), water edge beside each arrowhead (yellow runs 0.03in under the blue).
