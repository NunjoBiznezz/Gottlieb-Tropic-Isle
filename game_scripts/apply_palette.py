#!/usr/bin/env python3
"""Apply the project palette (palette.json) to stencil SVGs.

Each Inkscape layer whose label is a palette colour name (e.g. "red", "black")
gets every filled shape in it set to that colour. Other layers (such as
"holes (registration)") are left alone. Standard library only.

  python3 game_scripts/apply_palette.py            # all SVGs in stencils/
  python3 game_scripts/apply_palette.py FILE.svg   # just these files
  python3 game_scripts/apply_palette.py --check    # report only, change nothing
"""
import json, re, sys
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parent.parent
SVG = "{http://www.w3.org/2000/svg}"
INK = "{http://www.inkscape.org/namespaces/inkscape}"
SHAPES = {SVG + t for t in ("path", "rect", "circle", "ellipse", "polygon", "polyline")}

def load_palette():
    data = json.loads((ROOT / "palette.json").read_text())
    return {k.lower(): v["hex"].lower() for k, v in data["colors"].items()}

def register_namespaces(path):
    for _, (prefix, uri) in ET.iterparse(path, events=("start-ns",)):
        ET.register_namespace(prefix, uri)

def set_fill(el, hexcol):
    changed = False
    style = el.get("style")
    if style and re.search(r"(^|;)\s*fill\s*:", style):
        new = re.sub(r"((?:^|;)\s*fill\s*:\s*)([^;]+)", lambda m: m.group(1) + (m.group(2) if m.group(2).strip() == "none" else hexcol), style)
        if new != style: el.set("style", new); changed = True
    fill = el.get("fill")
    if fill is not None and fill != "none" and fill.lower() != hexcol:
        el.set("fill", hexcol); changed = True
    if fill is None and not (style and "fill" in style):
        el.set("fill", hexcol); changed = True
    return changed

def process(path, pal, check):
    register_namespaces(path)
    tree = ET.parse(path)
    report, n_changed = [], 0
    for g in tree.iter(SVG + "g"):
        if g.get(INK + "groupmode") != "layer": continue
        label = (g.get(INK + "label") or "").strip()
        key = label.lower()
        if key not in pal:
            if "registration" not in key: report.append(f"  layer '{label}': not a palette colour, left alone")
            continue
        for el in g.iter():
            if el.tag in SHAPES and not check:
                n_changed += set_fill(el, pal[key])
        report.append(f"  layer '{label}' -> {pal[key]}")
    if n_changed and not check:
        tree.write(path, encoding="UTF-8", xml_declaration=True)
    print(f"{path.name}: {n_changed} shape(s) updated" if not check else path.name)
    print("\n".join(report))

def main():
    args = [a for a in sys.argv[1:] if a != "--check"]
    check = "--check" in sys.argv
    pal = load_palette()
    files = [Path(a) for a in args] or sorted((ROOT / "stencils").glob("*.svg"))
    for f in files: process(f, pal, check)

if __name__ == "__main__":
    main()
