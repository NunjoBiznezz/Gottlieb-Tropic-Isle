# blue_background - CL / CR blue background (sky and sea)

Builds `stencils/CL blue background.svg` and `stencils/CR blue background.svg`.
Board-coordinate canvas: 300 dpi, x 0-18.6in, y 5-23in (origin 0, 5in).

On the Mac (needs opencv), in a scratch folder:
1. `python3 reg.py <repo> 5785 5786 5787 5793 5794 5797 5798 5799 5800 5801 5802 5803 5806 5807 5808 5809 5810 5811 5812 5815`
   - SIFT-registers each close-up to `playfield-rectified.png` -> reg.json
2. `python3 comp.py <repo>` - 300 dpi composite comp300.png + src.npy (which photo each pixel came from)
3. `python3 linesrc.py <repo>` - per-photo cream-line votes in the cloud/sea areas -> votes.npy, cover.npy

Then (needs opencv, scipy, svgpathtools; `fit.py` from ../trace_figure/smooth):
4. `rreg.py`, `rwarp.py` - register the internet rendition onto the board (homography + smoothed residual field) -> rend300.png
5. `cls.py` - blue mask: per-photo kNN colour classifier trained from the rendition's blue -> photo_blue.png
6. `masks.py` (M.png), then `snap.py` - rendition blue outline snapped to the photo's blue edge (+/-0.067in, median-filtered so washers/glare are ignored) -> S.png
7. `lines.py` - green removed, left edge, holes filled -> Ffinal.png (left edge then squared to x 0.06in by hand-run snippet, see notes)
8. `lines4.py` - cream lines from votes.npy -> cream4.png; `horizon.py` - straight horizon edges
9. `holes2.py` - the 6 registration holes; `build.py` - layer masks; `make_svg.py` - SVGs (uses vec.py)

The IMG_xxxx photos were removed from images/ after this was built. To rerun steps 1-3, restore them from git first, e.g. `git checkout 68afb98 -- images/IMG_5785.png ...`.
