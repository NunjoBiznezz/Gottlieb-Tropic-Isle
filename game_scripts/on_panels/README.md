# ON PURPLE / ON GREEN POP BUMPERS panels

Builds `stencils/CL On purple.svg` and `stencils/CR On green.svg` from the close-ups.
Uses `trace.py` and `refit.py` from `../cd_panels` (needs opencv, scikit-image, scipy, potracer).

Run in a scratch folder containing copies of:
`board.png` (= playfield-rectified.png), `purple.jpg` (= images/CL On purple.jpg),
`green.jpg` (= images/CR ON green bumpers.jpg), `palette.json`.

    python3 reg.py     # photos -> board, 300 dpi (P_reg.png, G_reg.png)
    python3 seg1.py    # cream area inside each keyline
    python3 seg2.py    # colour / black masks, rough hole
    python3 hole.py    # insert hole circle fit
    python3 rreg.py    # internet rendition -> each page (needs P_page.json/G_page.json from a first build.py run)
    python3 rseg.py    # rendition colour / black masks
    python3 build.py   # writes the two SVGs

Settings at the top of build.py: keyline width (KW_IN 0.025in), letter outline (WOUT 6 = 0.020in),
colour under black (UNDER 4 = 0.013in), insert hole (1.1875in), DARK (darkness split between
paint and black per panel), REND (letters taken from the rendition: both ON's and PURPLE's E - the O is then fitted as an ellipse) and REND_U (the BUMPERS U on the purple panel).
Also needs a copy of `Playfield Tropic Isle.jpg` (path set at the top of rreg.py).
