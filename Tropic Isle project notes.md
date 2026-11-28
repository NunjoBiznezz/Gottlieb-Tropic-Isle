# Tropic Isle project notes

## Palette
- Silkscreen, a few flat colours. One project palette: `palette.json` (red, yellow, black, cream, white, brown, blue, green; base is wood).
- Every stencil layer is named after a palette colour (registration layers excepted). After changing a colour in `palette.json`, run `python3 game_scripts/apply_palette.py` to update all SVGs in `stencils/` (`--check` reports only).
- `hex` = colour drawn in the files, `sampled` = what the photos show (aged), `paint` = the paint chosen to match (fill in).
- `Tropic Isle.gpl` is the same palette for Inkscape's swatches (copy into Inkscape's palettes folder).

## Stencils
### UC outlanes (`stencils/UC outlanes.svg`)
- Built from `images/UC outlanes top.jpg` + `images/UC outlanes bottom.jpg`, merged and rectified to true scale using `playfield-whole.png` (board 20.25in wide). Reference photo at the same scale: `images/UC outlanes merged.jpg` (300 dpi, same origin as the SVG, so it lines up when imported at 0,0).
- True scale, 300 units = 1 in. Size 12.80 x 8.28 in. Piece origin sits at about x 2.88in, y 4.16in on the board (from the left/top edges); lane 3 cap centre at about x 9.29in, y 5.24in. Check against the wood before cutting.
- Scale check: ball holes measure ~1.06in (1-1/16), hole 1 to hole 5 centre-to-centre ~10.58in.
- Geometry rebuilt, not traced: the five lane caps are circles on a 15.0in radius from a common fan centre, 10.31deg apart; lane sides are straight tangents between the caps and the yellow-tongue fillets; outer sides of lanes 1/5 run at 60deg down to the two pop-bumper circles; red ends in a sharp point between the bumpers. Made left/right symmetric about lane 3 (this completes the clipped loops 1 and 5).
- Lamp holes above the numbers: five identical 1.000in circles centred in the loops (registration "lamp 1-5", each with a 0.045in black ring outside the hole; red window runs under the ring). Photo paint edge ~1.06-1.10in = 1in hole + worn ring; check the drilled size.
- Layers: red (runs 0.013in under black), black (fan keyline 0.045in, slot rings 0.08in, lamp rings 0.045in, outlines on numbers 0.043in / arrows and "10" 0.036in), holes (registration: lamp 1-5, slot 1-5 = through-slots, post 1-8 = the two post screw holes in each yellow strip between lanes, numbered left to right, top then bottom; 11/32in outline + 0.070in screw circle centred on the screw hole, dowel repairs ignored).
- Inside the slot rings is bare wood; cream lettering and "POINTS" are the base colour (cut out of red).
- Numbers, arrows, "10" and "POINTS" are hand lettering, traced from the photo and smoothed (worn spots filled).
