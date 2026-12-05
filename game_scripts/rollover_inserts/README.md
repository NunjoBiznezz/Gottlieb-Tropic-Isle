# Rollover inserts (purple / green)

3D-printed replacements for the two rollover button inserts in the ON PURPLE / ON GREEN
POP BUMPERS panels (Gottlieb rollover playfield insert for the 16509 5/8in beveled button).
Both are the same shape; print one in purple and one in green.

`python3 build.py` writes `inserts/rollover insert - purple.stl` and `... - green.stl`
(millimetres). `--parts` writes the cup and disc separately to glue up like the original.
`python3 build.py -h` lists the options.

Sizes from an unbroken original Doug measured (2026-12-04). It is a standard 1-3/16in round
insert - a cup, open underneath - with a hole in the face and a disc glued under it:
- OD 1-3/16in (30 mm), overall 23/64in (9 mm), face 3/64in, skirt wall 1/16in
- face lip 7/32in wide (outside edge to face hole) - face hole about 0.744in
- disc 3/64in thick, overlapping the face hole 1/16in all round (about 0.869in across),
  its hole 11/32in in from the outside edge (about 0.494in)

Print a test one and try it in the hole and with the button before the final pair.

Printing: translucent PETG (or resin) in purple and green, 100% infill, 0.12mm layers. The
one-piece STL sits face down on the bed (smoothest face, no supports). Glue in flush (or `--proud 0.005` and sand flush), then
clear over it with the playfield.
