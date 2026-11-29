# LC 20 points except 200 when lit (bottom-centre rollover)

Builds `stencils/LC 20 points except 200 when lit.svg`. Needs opencv, scipy, scikit-image, potracer, svgpathtools, shapely, plus `../trace_figure/smooth/fit.py`.
Run in a scratch folder with copies of `playfield-rectified.png`, `Playfield Tropic Isle.jpg`, `palette.json`, `fit.py`:

    python3 reg.py <repo>   # photo -> board, 300 dpi page (ph.png, board.png, info.json)
    python3 rendfit.py      # rendition -> page (affine from the red 200 digits + arrow): rc.png
    python3 seg.py          # red / green / dark / light masks of the photo
    python3 rfit.py         # each word of the rendition fitted onto the photo (ECC affine): wordA.json
    python3 lfit.py         # (only its POINTS bbox start transform is used)
    python3 geo.py          # 200 from the photo: the 2's silhouette, ellipse fits of both 0's
    python3 hole.py         # rollover hole circle (copy into HC in build.py)
    python3 build.py        # all parts -> parts.pkl
    python3 write.py        # writes the SVG

Hand-picked boxes (page px, 300 dpi from board x 5.6in / y 33.2in) are in seg/rfit/geo/build.
