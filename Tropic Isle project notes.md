# Tropic Isle project notes

## Palette
- Silkscreen, a few flat colours. One project palette: `palette.json` (red, yellow, black, cream, white, brown, blue, green, skin; base is wood).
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

### UL A / UR B 10 points (`stencils/UL A 10 points.svg`, `stencils/UR B 10 points.svg`)
- The cream panel beside each kickout saucer. The two are mirror images: panel keyline, saucer, post positions are the same geometry mirrored; only the lettering differs (traced separately from each photo, never mirrored).
- Reference photos at 300 dpi, same origin as the SVGs: `images/UL A 10 points rectified.jpg`, `images/UR B 10 points rectified.jpg` (import at 0,0 to check). The B photo was registered to the mirrored A photo on the posts and holes (its own fit to the whole-board photo was distorted near the top post).
- True scale, 300 units = 1 in. Size 4.333 x 5.400 in each. Frame origin (from the board's left/top edges, per `playfield-rectified.png`): A about x 0.73in, y 7.40in; B about x 13.11in, y 7.39in (art mirror axis measured ~9.06-9.12in, not the board centre). Check against the wood before cutting.
- Panel keyline 0.030in, rebuilt from lines and arcs: straight left/right edge and diagonal, one fillet round each corner post (r ~0.36in top, ~0.41in bottom), cloud = big bottom arc + tangent outer lobe, small lobe + tangent arc over the letter, arc round the middle post; sharp cusps between lobes and at the notch.
- Saucer: rounded triangle (3 lines + 3 fillets, r 0.64/0.40/0.38in at the black edge). Black ring 0.040in; brown band 0.113in inside it (runs 0.013in under the black); "saucer (through-hole)" registration 0.153in in from the black edge. The band colour matches palette brown - if it turns out to be bare wood, hide the brown layer.
- Layers: brown, red (letter, small arrow), green ("10", big arrow), black (keyline, saucer ring, outlines, POINTS), holes (registration: saucer, post 1 top, post 2 by the cloud, post 3 bottom; 11/32in outline + 0.070in screw circle).
- Lettering is hand lettering traced and refitted (worn spots/glare filled). Outlines are the traced outer black shape; red/green run 0.013in under them. B's "0" counter was refitted as an ellipse (glare in the photo).

### Pop bumpers (`stencils/pop bumper.svg`)
- One stencil for all four pops (2 white, 2 yellow, same size). Built from `images/UL white pop.jpg` (the only undamaged one) with the size measured on the pops in `playfield-rectified.png` (they agree within ~0.01in).
- True scale, 300 units = 1 in, 2.80in square, pop centre at the page centre. Plain concentric rings, all 4-node circles.
- Black keylines: outer centreline dia 2.736in, 0.042in wide; inner centreline dia 1.233in, 0.038in wide. Band layer runs 0.013in under both. Inside the inner ring is bare wood.
- The band layer is labelled `white`; use the same cut for the yellow pops.
- Registration: hole 1/2 = the two mounting holes, 0.224in, 1.375in apart on the horizontal line through the centre (they cut through the inner keyline). hole 3/4 (screw) = the two base screw holes inside the centre, 0.080in, at (+0.325, -0.335)in and (-0.278, +0.290)in from the pop centre (x right, y down; upper-right one sits a bit farther out, same on all four pops). `centre` = cross on the pop centre, since the big centre hole is too damaged to measure. Check against the wood before cutting.
- The brown disc around each pop isn't in this stencil (it merges between the pops).

### CC 50 points circle (`stencils/CC 50 points.svg`)
- Heavily worn, so built from two sources: `images/CC 50 point circle.jpg` (Doug's close-up) and the internet rendition `Playfield Tropic Isle.jpg`. Both are saved at true scale, 300 dpi, same origin as the SVG: `images/CC 50 points rectified.jpg` (close-up, fitted to the board photo on the 4 post screws + disc edge, ~0.02in) and `images/CC 50 points rendition.jpg` (rendition scaled so its white disc matches the board's).
- True scale, 300 units = 1 in, 6.60in square, circle centre at the page centre = about x 9.13in, y 18.31in on the board (per `playfield-rectified.png`). Check against the wood before cutting.
- Rings (radii from centre, measured on the photo): white disc to 2.740; black 2.740-2.790; red 2.790-2.955; black 2.955-3.005; yellow 3.005-3.170; black 3.170-3.220in. All 4-node circles; white/red/yellow run 0.013in under the blacks. On the board the red/yellow keyline shows as two thin black lines with a red sliver between in places (looks like misregistration) - drawn as one 0.05in line.
- Art (50, POINTS, WHEN LIT, 4 arrows, 5, POINTS EXCEPT WHEN LIT) traced from the rendition, which matches the board closely, then each word/arrow shifted onto the real one in the photo (0.01-0.04in, mostly down). "5", upper-right and right arrows are almost gone on the board, so they got the average shift. Rendition arrowheads have slightly longer barbs than the originals (most visible on the upper-left head). Red/blue fills run 0.013in under the black outlines; outlines refitted to few nodes, sharp tips kept.
- Layers: white (disc), yellow, red (band, 50, POINTS), blue (arrows, 5), black (3 rings, outlines, black lettering), holes (registration): hole 1/2 big holes 1.009in, hole 3 top 0.357in, hole 4/5 small pair below centre 0.357in (sizes from the rendition - measure the drilled holes), post 1 top, post 2 lower left, post 3 lower right, post 4 centre (11/32in outline + 0.070in screw circle; positions from the board photo).

### CL dark haired girl (`stencils/CL dark haired girl.svg`)
- The sitting hula girl left of the 50-points circle. Built from `images/CL dark haired girl.jpg`, registered to `playfield-rectified.png` (feature match; the 50-points post 2 screw lands within ~0.02in of where `CC 50 points.svg` puts it). Reference photo at 300 dpi, same origin as the SVG: `images/CL dark haired girl rectified.jpg`.
- True scale, 300 units = 1 in. Size 5.827 x 5.333in. Page origin about x 3.29in, y 18.14in on the board. Check against the wood before cutting.
- Her extended foot is covered by the red girl's hand: the figure stops at the hand's outline (leg edge cut along the thumb side of the hand). The hand itself belongs to the red girl's stencil; both are skin, so a little overlap there does no harm.
- Head (hair, flower, face, earring) traced from the internet rendition `Playfield Tropic Isle.jpg` instead: the face is too worn in the photo. The rendition was registered onto the close-up (overlays sharply, no shift needed) and swapped in above the neck; the lei and everything below come from the photo.
- Layers: skin (new palette colour, `skin` #e3b47e, sampled #dcae73), white (rendition's cheek highlight and teeth - faint on the board; hide if not wanted), yellow (skirt, lei, flower), red (top, belt, lei dots, skirt streaks, lips, earring, leg shadow line), blue (hair sheen, eyeshadow), black (outline, hair, linework), holes (registration: post 2 = the 50-points circle's lower-left post, 11/32in outline + 0.070in screw circle).
- Traced from the photo by colour, not rebuilt: colours run 0.013in under the black. Outer outline redrawn at a constant 0.020in all round (old uneven outline replaced); silhouette smoothed, arms strongly (bumps on the board were wear). The whole hair shape comes from the rendition; notches in the back of the hair (blue sheen that matched the water) filled as blue. Node counts are high (figure art). The left hand ends at the white pop ring.
- Scripts: `game_scripts/trace_figure/` (reg, seg, build, then rend + head + merge for the head, fix for outline/smoothing/hair, then vec < palette.json - run in a scratch folder). The masks in build.py (disc, C panel, pop, hand cut, face/hair zones) are specific to this girl; reuse as a starting point for the red girl.

### CR red girl (`stencils/CR red girl.svg`)
- The blonde girl in the red sarong sitting right of the dark-haired girl. Traced from the internet rendition `Playfield Tropic Isle.jpg` (clean flat colours; the board photo's hair, skin and sand are too close in colour to separate). The rendition was registered onto `images/CR red girl.jpg`, which was registered to `playfield-rectified.png`; the two overlay with no visible shift, and the post check below agrees.
- Reference images at 300 dpi, same origin as the SVG: `images/CR red girl rectified.jpg` (board photo) and `images/CR red girl rendition.jpg`.
- True scale, 300 units = 1 in. Size 7.597 x 10.423in. Page origin about x 7.18in, y 18.08in on the board. Check against the wood before cutting.
- Where she meets other art: her hand covers the dark-haired girl's foot (figure includes the whole hand; the dark girl's stencil stops along the same cut). The green monkey's head covers her raised foot's toes - figure stops at his head. Her lower foot stops at the water line. The ON GREEN POP BUMPERS panel and the D 10 points panel sit in front of her skirt and right hand; she is cut along their outlines. Her left flower petals touch the 50-points disc's outer ring.
- Layers: skin, white (lei flowers and the skin highlight streaks - the streaks show faintly on the board; hide if not wanted), cream (pattern on the top and sarong - it reads cream on the board, white in the rendition; rename the layer to white if you'd rather), yellow (hair), red (top, sarong, flowers, lips, nails, earring), blue (lei shading, eyes), black (outline, linework), holes (registration: post 3 = the 50-points circle's lower-right post, 11/32in outline + 0.070in screw circle).
- Outer outline a constant 0.020in; colours run 0.013in under the black.
- Scripts: `game_scripts/trace_figure/red_girl/` (reg, rend, build, layers, vec < palette.json; run in a scratch folder). Exclusion shapes in build.py are specific to her.

## Rectified reference photo (`playfield-rectified.png`)
- `playfield-whole.png` straightened to a true 20-3/16 x 42 in rectangle, 100 dpi (2019 x 4200 px), so 1 px = 0.01 in measured from the top-left corner of the full board. About the photo's native resolution; scale it up in Inkscape, don't expect more detail.
- Fit from the left, right and top board edges plus the two bottom holes (3/8 in above the bottom edge). The bottom corners are extrapolated (cut-off area shows background).
- Checks: bottom-right hole lands ~1.2 in from the right cut edge (measured 1-9/32), bottom-left ~0.65 in from the left cut edge (measured 3/4). The top-right hole lands 0.96 in from the right edge (measured 11/16); the top-left hole doesn't show in the photo.
