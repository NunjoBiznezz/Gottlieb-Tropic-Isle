# LL / LR 50 points (bottom yellow band, "50 POINTS" + arrow, one each side)

Builds `stencils/LL 50 points.svg` and `stencils/LR 50 points.svg`. Needs opencv, scipy, scikit-image,
potracer, svgpathtools, shapely, rsvg-convert, plus `../trace_figure/smooth/fit.py` and `palette.json`
copied into the scratch folder. Run in a scratch folder (inside the repo, or pass the repo path), once per side:

    python3 reg.py <repo> LL        # photo -> board (SIFT homography), 300 dpi page: LL_ph.png, LL_info.json
    python3 seg.py LL               # red / dark masks of the photo
    python3 masks.py LL             # POINTS letters from the photo (keyline removed)
    python3 build.py LL             # photo glyph silhouettes (used only as fitting targets): LL_geoms.pkl
    python3 rend.py LL <repo>       # rendition -> page (ECC affine on the art)
    python3 arrow.py LL             # the arrow's silhouette from the photo (+ 7-point polygon)
    python3 regmarks.py LL          # hole (photo) + posts (board photo) -> LL_reg.json
    python3 build2.py LL <repo>     # final parts -> LL_parts.pkl
    python3 write.py LL             # writes "LL 50 points.svg"
    python3 check.py LL             # render + overlay check

geom.py = rounded-polygon helpers. Hand-picked page windows / boxes / hole and post guesses are in
reg.py, masks.py, build.py (WIN), build2.py (WIN) and regmarks.py.

Yellow band (added after): run from the same scratch folder after the steps above

    python3 band.py <repo>          # straight edges of the yellow (water edge, bottom edge, brown edge, LR outer edge) fitted on playfield-rectified.png
    python3 brownedge.py <repo>     # LL brown edge from the brown itself: straight + one curve into the post (offset 0.02in under the brown)
    python3 band2.py LL             # band outline: those lines + the sling's own centre line (from LL/LR sling.svg) -> LL_band.json
    python3 write2.py LL            # writes "LL 50 points.svg" (yellow + red + black + holes; page sized to fit)
    python3 check2.py LL <repo>     # overlay on the board photo

write.py / check.py are the older art-only versions.
